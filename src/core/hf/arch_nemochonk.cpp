// Mistral NemoChonk (Nano 95B-A7B & Flash 422B-A24B) native Hugging Face folder loader.
// Opens both Mistral consolidated folders (params.json + tekken.json + MXFP4/BF16 safetensors) and
// HF/EXL3 folders (config.json MistralLarge5ForCausalLM + EXL3 trellis safetensors) in place as a
// canonical llama.cpp-compatible `nemochonk` GgufFile: no conversion, no second copy on disk.
// Routed MXFP4 or EXL3 experts stay compressed and are read/repacked lazily per expert.
#include "hf_arch.hpp"
#include "nemochonk_pattern.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace tqllm {
namespace {

constexpr const char * kNemoChonkJinjaTemplate = R"JINJA({%- macro content(message, state) -%}
    {%- set state.sep = '\n\n' if state.text else '' -%}
    {%- if message.content is string and message.content -%}
        {{- state.sep + message.content -}}
        {%- set state.text = true -%}
    {%- elif message.content -%}
        {%- for part in message.content -%}
            {%- if part.type == 'text' -%}
                {%- if part.text -%}
                    {{- state.sep + part.text -}}
                    {%- set state.sep = '' -%}
                    {%- set state.text = true -%}
                {%- endif -%}
            {%- elif part.type in ['image', 'image_url'] and message.role in ['user', 'tool'] -%}
                {{- '[IMG]' -}}
                {%- set state.sep = '' -%}
                {%- set state.text = false -%}
            {%- elif part.type == 'thinking' and message.role == 'assistant' -%}
                {{- '[THINK]' + part.thinking -}}
                {%- set state.sep = '' -%}
                {%- set state.text = false -%}
                {%- if part.closed is not defined or part.closed -%}
                    {{- '[/THINK]' -}}
                {%- endif -%}
            {%- else -%}
                {{- raise_exception('Unsupported content for ' + message.role) -}}
            {%- endif -%}
        {%- endfor -%}
    {%- endif -%}
{%- endmacro -%}

{{- bos_token -}}
{%- set ns = namespace(first_user=true, calls=[], results=[], text=false) -%}
{%- for message in messages -%}
    {%- set first = loop.first or messages[loop.index0 - 1].role != message.role -%}
    {%- set last = loop.last or messages[loop.index].role != message.role -%}
    {%- if first or message.role == 'system' -%}
        {%- set ns.text = false -%}
    {%- endif -%}
    {%- if message.role == 'system' -%}
        {{- '[SYSTEM_PROMPT]' + content(message, ns) + '[/SYSTEM_PROMPT]' -}}
    {%- elif message.role == 'user' -%}
        {%- if ns.first_user -%}
            {%- set ns.first_user = false -%}
            {%- if tools -%}
                {{- '[AVAILABLE_TOOLS][' -}}
                {%- for tool in tools -%}
                    {%- set fn = tool.function -%}
                    {%- set spec = {'name': fn.name, 'description': fn.description or '', 'parameters': fn.parameters or {}} -%}
                    {{- {'type': 'function', 'function': spec} | tojson -}}
                    {%- if not loop.last %}{{ ', ' }}{% endif -%}
                {%- endfor -%}
                {{- '][/AVAILABLE_TOOLS]' -}}
            {%- endif -%}
            {%- set effort = reasoning_effort | default('high', true) -%}
            {%- if effort not in ['low', 'high', 'max'] -%}
                {{- raise_exception('reasoning_effort must be low, high or max') -}}
            {%- endif -%}
            {%- set settings = {'reasoning_effort': effort} -%}
            {%- if json_schema is defined and json_schema is not none -%}
                {%- set settings = {'json_schema': json_schema, 'reasoning_effort': effort} -%}
            {%- endif -%}
            {{- '[MODEL_SETTINGS]' + (settings | tojson) + '[/MODEL_SETTINGS]' -}}
        {%- endif -%}
        {%- if first %}{{ '[INST]' }}{% endif -%}
        {{- content(message, ns) -}}
        {%- if last %}{{ '[/INST]' }}{% endif -%}
    {%- elif message.role == 'assistant' -%}
        {%- if message.reasoning_content -%}
            {{- '[THINK]' + message.reasoning_content + '[/THINK]' -}}
            {%- set ns.text = false -%}
        {%- endif -%}
        {{- content(message, ns) -}}
        {%- if first %}{% set ns.calls = [] %}{% endif -%}
        {%- set ns.calls = ns.calls + (message.tool_calls or []) -%}
        {%- if last -%}
            {%- for call in ns.calls -%}
                {%- set args = call.function.arguments or {} -%}
                {{- '[TOOL_CALLS]' + call.function.name + '[ARGS]' -}}
                {{- args if args is string else args | tojson -}}
            {%- endfor -%}
            {%- if not message.prefix %}{{ eos_token }}{% endif -%}
        {%- endif -%}
    {%- elif message.role == 'tool' -%}
        {%- set ns.results = ns.results + [message] -%}
        {%- if last -%}
            {%- set ids = ns.calls | map(attribute='id') | list -%}
            {%- for id in ids if id -%}
                {%- for result in ns.results if result.tool_call_id == id -%}
                    {{- '[TOOL_RESULTS]' + content(result, namespace(text=false)) + '[/TOOL_RESULTS]' -}}
                {%- endfor -%}
            {%- endfor -%}
            {%- for result in ns.results if not result.tool_call_id or result.tool_call_id not in ids -%}
                {{- '[TOOL_RESULTS]' + content(result, namespace(text=false)) + '[/TOOL_RESULTS]' -}}
            {%- endfor -%}
            {%- set ns.results = [] -%}
            {%- set ns.calls = [] -%}
        {%- endif -%}
    {%- else -%}
        {{- raise_exception('Unsupported role: ' + message.role) -}}
    {%- endif -%}
{%- endfor -%})JINJA";

const Json * opt_obj(const Json & parent, const char * key) {
    const Json * v = parent.get(key);
    return (v && v->kind == Json::Object) ? v : nullptr;
}

// Dual-schema JSON accessor: when `sub` is a distinct nested object (Mistral params.json), reads only `ks`
// from `*sub`; when `sub == nullptr` (flat HF config.json), reads only `kf` from `flat`; when `sub == &flat`
// (top-level alias), tries `ks` then `kf` on `flat`. Prevents nested/flat key collisions (e.g. dsa.head_dim).
struct CfgView {
    const Json * sub;
    const Json & flat;

    const Json * find(const char * ks, const char * kf, const char *& key) const {
        if (sub && sub != &flat) {
            key = ks;
            const Json * v = sub->get(ks);
            return (v && v->kind != Json::Null) ? v : nullptr;
        }
        if (sub == &flat) {
            if (const Json * v = flat.get(ks); v && v->kind != Json::Null) {
                key = ks;
                return v;
            }
        }
        if (kf) {
            key = kf;
            const Json * v = flat.get(kf);
            return (v && v->kind != Json::Null) ? v : nullptr;
        }
        key = ks;
        return nullptr;
    }

    double req_num(const char * ks, const char * kf, const char *& key) const {
        const Json * v = find(ks, kf, key);
        if (!v || v->kind != Json::Number || !std::isfinite(v->num))
            throw std::runtime_error(std::string("nemochonk hf: missing/invalid number ") + key);
        return v->num;
    }

    int req_int(const char * ks, const char * kf, int min_v, int max_v) const {
        const char * key = ks;
        const double d = req_num(ks, kf, key);
        if (std::floor(d) != d || d < double(min_v) || d > double(max_v))
            throw std::runtime_error(std::string("nemochonk hf: integer out of range for ") + key);
        return int(d);
    }

    uint64_t req_u64(const char * ks, const char * kf, uint64_t min_v, uint64_t max_v) const {
        const char * key = ks;
        const double d = req_num(ks, kf, key);
        if (std::floor(d) != d || d < double(min_v) || d > double(max_v))
            throw std::runtime_error(std::string("nemochonk hf: unsigned integer out of range for ") + key);
        return uint64_t(d);
    }

    float req_f32(const char * ks, const char * kf = nullptr) const {
        const char * key = ks;
        const double d = req_num(ks, kf, key);
        if (std::fabs(d) > double(std::numeric_limits<float>::max()))
            throw std::runtime_error(std::string("nemochonk hf: float out of range for ") + key);
        return float(d);
    }

    float opt_f32(const char * ks, const char * kf, float def_v, bool * present = nullptr) const {
        const char * key = ks;
        const Json * v = find(ks, kf, key);
        if (!v) {
            if (present) *present = false;
            return def_v;
        }
        if (v->kind != Json::Number || !std::isfinite(v->num) ||
            std::fabs(v->num) > double(std::numeric_limits<float>::max()))
            throw std::runtime_error(std::string("nemochonk hf: invalid float ") + key);
        if (present) *present = true;
        return float(v->num);
    }

    std::string req_str(const char * ks, const char * kf = nullptr) const {
        const char * key = ks;
        const Json * v = find(ks, kf, key);
        if (!v || v->kind != Json::String)
            throw std::runtime_error(std::string("nemochonk hf: missing string ") + key);
        return v->str;
    }

    std::string opt_str(const char * ks, const char * kf, const char * def_v) const {
        const char * key = ks;
        const Json * v = find(ks, kf, key);
        if (!v) return def_v;
        if (v->kind != Json::String)
            throw std::runtime_error(std::string("nemochonk hf: invalid string ") + key);
        return v->str;
    }
};

float fn_sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }
float fn_two_sigmoid(float x) { return 2.0f / (1.0f + std::exp(-x)); }
float fn_neg_exp(float x) { return -std::exp(x); }

// Diagonal wide-residual retention matrix: diag(1 - max_forget * sigmoid(-r)) as F32 [n_stream, n_stream].
GgufTensor make_hc_mix(const HfFolder & h, const std::string & name, int n_stream, float max_forget) {
    const GgufTensor src = h.values(name, GGML_F32, {uint64_t(n_stream)});
    GgufTensor t;
    t.type = GGML_F32;
    t.ne = {uint64_t(n_stream), uint64_t(n_stream)};
    t.bytes = uint64_t(n_stream) * uint64_t(n_stream) * sizeof(float);
    t.make = [src, n_stream, max_forget] {
        const auto raw = src.make();
        std::vector<float> mat(size_t(n_stream) * size_t(n_stream), 0.0f);
        for (int s = 0; s < n_stream; ++s) {
            float v = 0.0f;
            std::memcpy(&v, raw.data() + size_t(s) * sizeof(float), sizeof(float));
            mat[size_t(s) * size_t(n_stream) + size_t(s)] = 1.0f - max_forget * fn_sigmoid(-v);
        }
        std::vector<char> out(mat.size() * sizeof(float));
        std::memcpy(out.data(), mat.data(), out.size());
        return out;
    };
    return t;
}

// Reorder (H, R, block) -> (R, H, block) row order: result group (r * H + h) reads source group (h * R + r).
HfBlockOrder householder_order(int H, int R, uint64_t block) {
    if (H <= 0 || R <= 0 || uint64_t(H) > (std::numeric_limits<uint32_t>::max() / uint64_t(R)))
        throw std::runtime_error("nemochonk hf: invalid householder_order dimensions");
    HfBlockOrder o;
    o.block = block;
    o.offset = 0;
    o.order.resize(size_t(H) * size_t(R));
    for (int r = 0; r < R; ++r) {
        for (int h = 0; h < H; ++h) {
            o.order[size_t(r) * size_t(H) + size_t(h)] = uint32_t(size_t(h) * size_t(R) + size_t(r));
        }
    }
    return o;
}

// Pearson correlation of log|a| and log|b| over the rows where both are finite and non-zero. 0 when it would mean nothing:
// too few such rows (two always correlate at 1 or -1), or sizes that are all the same but for rounding.
double log_correlation(const std::vector<float> & a, const std::vector<float> & b) {
    constexpr size_t kMinRows = 64;
    constexpr double kMinSpread = 1e-3;  // of the logs, so relative to the size; the step of an F16 scale is up to 1e-3
    std::vector<double> x, y;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
        const double u = std::log(std::fabs(double(a[i]))), v = std::log(std::fabs(double(b[i])));
        if (std::isfinite(u) && std::isfinite(v)) { x.push_back(u); y.push_back(v); }
    }
    if (x.size() < kMinRows) return 0.0;
    const double n = double(x.size());
    double mx = 0, my = 0, va = 0, vb = 0, ab = 0;
    for (size_t i = 0; i < x.size(); ++i) { mx += x[i] / n; my += y[i] / n; }
    for (size_t i = 0; i < x.size(); ++i) {
        va += (x[i] - mx) * (x[i] - mx); vb += (y[i] - my) * (y[i] - my); ab += (x[i] - mx) * (y[i] - my);
    }
    if (std::min(va, vb) < n * kMinSpread * kMinSpread) return 0.0;
    return std::clamp(ab / std::sqrt(va * vb), -1.0, 1.0);
}

// "nemochonk_gdp_reordered": the whole GDP part (convolutions and w_beta too) is stored in (householder, head) order. A
// multimodal config.json can say so at its top level or in text_config; true or 1.
bool gdp_reordered_flag(const Json & top, const Json & text) {
    const auto read = [](const Json & c) {
        const Json * f = c.get("nemochonk_gdp_reordered");
        if (!f || f->kind == Json::Null) return -1;
        if ((f->kind != Json::Bool && f->kind != Json::Number) || (f->num != 0 && f->num != 1))
            throw std::runtime_error("nemochonk hf: nemochonk_gdp_reordered must be true, false, 1 or 0");
        return int(f->num);
    };
    const int a = read(top), b = read(text);
    if (a >= 0 && b >= 0 && a != b)
        throw std::runtime_error("nemochonk hf: config.json says nemochonk_gdp_reordered twice, with different values (top level and text_config)");
    return a == 1 || b == 1;
}

// EXL3 folders store the GDP projections wk / wv in one of two row orders: Mistral's (head, householder), or already in
// the engine's (householder, head) order while the convolutions and w_beta keep Mistral's. No metadata says which.
// The weights do: EXL3's output scale of a row (svh) follows the size of that row, and so does the unquantised
// convolution of the same channel. In the right order the two correlate (0.59 to 0.90 per layer in the published Nano
// and Flash folders), in the wrong one they do not (at most 0.18). Returns true for (householder, head).
bool exl3_gdp_rows_reordered(const HfFolder & h, const std::string & module, const std::string & conv,
                             int H, int R, int d, int conv_k) {
    if (H <= 1 || R <= 1) return false;  // both orders are the same
    const uint64_t rows = uint64_t(H) * uint64_t(R) * uint64_t(d);
    const auto svh_raw = h.values(module + ".svh", GGML_F32, {rows}).make();
    const auto conv_raw = h.values(conv, GGML_F32, {rows, uint64_t(conv_k)}).make();
    std::vector<float> svh(rows), taps(rows * uint64_t(conv_k)), size(rows), size_rh(rows);
    std::memcpy(svh.data(), svh_raw.data(), svh_raw.size());
    std::memcpy(taps.data(), conv_raw.data(), conv_raw.size());
    for (uint64_t i = 0; i < rows; ++i) {
        float ss = 0.0f;
        for (int k = 0; k < conv_k; ++k) {
            const float v = taps[i * uint64_t(conv_k) + uint64_t(k)];
            ss += v * v;
        }
        size[i] = std::sqrt(ss);
    }
    const HfBlockOrder o = householder_order(H, R, uint64_t(d));
    for (uint64_t i = 0; i < rows; ++i) size_rh[i] = size[uint64_t(o.order[i / o.block]) * o.block + i % o.block];
    const double hr = log_correlation(svh, size), rh = log_correlation(svh, size_rh);
    constexpr double kMinRight = 0.4, kMinGap = 0.3;
    if (hr >= kMinRight && hr - rh >= kMinGap) return false;
    if (rh >= kMinRight && rh - hr >= kMinGap) return true;
    char num[96];
    std::snprintf(num, sizeof(num), "%.2f as (head, householder), %.2f as (householder, head)", hr, rh);
    throw std::runtime_error("nemochonk hf: cannot tell the row order of " + module + ": its EXL3 scales match " + conv +
                             " in neither order (correlation " + num + "). Not loaded: a wrong order gives garbage text");
}

// Merge q_conv1d [H*d, k], k_conv1d [H*R*d, k], and v_conv1d [H*R*v, k] with their chosen block orders
// -> F32 [k, total_channels].
GgufTensor make_merged_conv1d(const HfFolder & h, const std::string & q_name, const std::string & k_name,
                              const std::string & v_name, int H, int d, int v_dim, int R, int conv_k,
                              const HfBlockOrder & k_order, const HfBlockOrder & v_order) {
    const uint64_t ch_q = uint64_t(H) * uint64_t(d);
    const uint64_t ch_k = uint64_t(H) * uint64_t(R) * uint64_t(d);
    const uint64_t ch_v = uint64_t(H) * uint64_t(R) * uint64_t(v_dim);
    const uint64_t total_ch = ch_q + ch_k + ch_v;
    const GgufTensor qt = h.values(q_name, GGML_F32, {ch_q, uint64_t(conv_k)});
    const GgufTensor kt = h.values(k_name, GGML_F32, {ch_k, uint64_t(conv_k)}, nullptr, k_order);
    const GgufTensor vt = h.values(v_name, GGML_F32, {ch_v, uint64_t(conv_k)}, nullptr, v_order);
    GgufTensor t;
    t.type = GGML_F32;
    t.ne = {uint64_t(conv_k), total_ch};
    t.bytes = total_ch * uint64_t(conv_k) * sizeof(float);
    t.make = [qt, kt, vt] {
        const auto qb = qt.make(), kb = kt.make(), vb = vt.make();
        std::vector<char> out;
        out.reserve(qb.size() + kb.size() + vb.size());
        out.insert(out.end(), qb.begin(), qb.end());
        out.insert(out.end(), kb.begin(), kb.end());
        out.insert(out.end(), vb.begin(), vb.end());
        return out;
    };
    return t;
}

GgufTensor map_routed_experts(const HfFolder & h, const std::string & prefix, int n_expert, const char * suffix,
                              std::vector<char> * shared_in = nullptr) {
    std::vector<std::string> mods;
    mods.reserve(size_t(n_expert));
    for (int e = 0; e < n_expert; ++e) mods.push_back(prefix + "experts." + std::to_string(e) + "." + suffix);
    if (!mods.empty() && h.has_fitq2_packed(mods[0])) return h.fitq2_stack(mods, shared_in);
    if (!mods.empty() && h.has(mods[0] + ".trellis")) {
        return h.stack(mods, /*require_uniform=*/false, /*pad_mixed=*/true);
    }
    return h.mxfp4_expert_list(mods);
}

}  // namespace

void hf_map_nemochonk(const HfFolder & h, GgufFile & f) {
    const Json & root = h.config();
    const CfgView top{&root, root};
    const std::string pattern = top.req_str("hybrid_layer_pattern");
    int n_megatron = int(pattern.size());
    if (const Json * nl = root.get("n_layers"); nl && nl->kind != Json::Null) {
        n_megatron = top.req_int("n_layers", nullptr, 1, 4096);
        if (int(pattern.size()) != n_megatron)
            throw std::runtime_error("nemochonk hf: hybrid_layer_pattern length does not match n_layers");
    } else if (n_megatron < 1 || n_megatron > 4096) {
        throw std::runtime_error("nemochonk hf: hybrid_layer_pattern length out of range");
    }

    const auto blocks = parse_nemochonk_hybrid_pattern(pattern, "nemochonk hf");
    const int n_blocks = int(blocks.size());
    const uint64_t vocab = top.req_u64("vocab_size", nullptr, 1, uint64_t(1) << 24);
    const int dim = top.req_int("dim", "hidden_size", 1, 65536);
    const int head_dim = top.req_int("head_dim", nullptr, 1, 512);
    const int n_heads = top.req_int("n_heads", "num_attention_heads", 1, 1024);
    const int n_kv_heads = top.req_int("n_kv_heads", "num_key_value_heads", 1, 1);
    const int hidden_dim = top.req_int("hidden_dim", "intermediate_size", 1, 262144);
    const float norm_eps = top.req_f32("norm_eps", "rms_norm_eps");
    const float rope_theta = top.opt_f32("rope_theta", nullptr, 0.0f);
    const uint64_t ctx_len = top.req_u64("max_position_embeddings", nullptr, 1, uint64_t(1) << 24);
    const float relu_clamp = top.opt_f32("squared_relu_tanh_clamp_scale", "activation_tanh_clamp_scale", 16.0f);

    const CfgView dsa{opt_obj(root, "dsa"), root};
    const int idx_heads = dsa.req_int("n_heads", "index_n_heads", 1, 256);
    const int idx_head_dim = dsa.req_int("head_dim", "index_head_dim", 1, 512);
    const int idx_topk = dsa.req_int("topk", "index_topk", 1, 1 << 20);
    const float idx_norm_eps = dsa.req_f32("norm_eps", "indexer_norm_eps");

    const CfgView moe{opt_obj(root, "moe"), root};
    const int n_expert = moe.req_int("num_experts", "n_routed_experts", 1, 2048);
    const int n_expert_used = moe.req_int("num_experts_per_tok", "num_experts_per_tok", 1, std::min(n_expert, 64));
    const int n_expert_shared = moe.req_int("num_shared_experts", "n_shared_experts", 0, 1);
    const int exp_ff = moe.req_int("expert_hidden_dim", "moe_intermediate_size", 1, 262144);
    const int latent_dim = moe.req_int("expert_latent_dim", "moe_latent_size", 1, 65536);
    const float routed_scale = moe.req_f32("routed_scale", "routed_scaling_factor");
    const std::string renorm = moe.opt_str("renorm_strategy", "renorm_strategy", "NORMALIZED_SIGMOID");
    if (renorm != "NORMALIZED_SIGMOID" && renorm != "NONE" && renorm != "SIGMOID")
        throw std::runtime_error("nemochonk hf: unsupported moe.renorm_strategy '" + renorm + "'");
    const std::string bias_space = moe.req_str("router_bias_space", "router_bias_space");

    const Json * gdp_obj = opt_obj(root, "gdp");
    const CfgView gdp{gdp_obj, root};
    const int gdp_h = gdp.req_int("n_qk_heads", "linear_num_key_heads", 1, 1024);
    const int gdp_vh = gdp.req_int("n_v_heads", "linear_num_value_heads", 1, 1024);
    const int gdp_dk = gdp.req_int("qk_head_dim", "linear_key_head_dim", 1, 4096);
    const int gdp_dv = gdp.req_int("v_head_dim", "linear_value_head_dim", 1, 4096);
    const int gdp_conv = gdp.req_int("conv_kernel_size", "linear_conv_kernel_dim", 4, 4);
    const int gdp_r = gdp.req_int("num_householder", "linear_num_householder", 3, 3);
    if (gdp_h != gdp_vh)
        throw std::runtime_error("nemochonk hf: unsupported GDP configuration (n_qk_heads != n_v_heads)");
    bool has_decay_min = false;
    const CfgView dec{gdp_obj ? opt_obj(*gdp_obj, "decay") : nullptr, root};
    const float decay_min = dec.opt_f32("lower_bound", "linear_decay_lower_bound", 0.0f, &has_decay_min);

    const Json * res_obj = opt_obj(root, "residual");
    const Json * wr_obj = res_obj ? opt_obj(*res_obj, "wide_residual") : nullptr;
    const CfgView wr{wr_obj, root};
    const int n_stream = wr.req_int("num_residuals", "num_residual_streams", 3, 3);
    const CfgView ret{wr_obj ? opt_obj(*wr_obj, "retention") : nullptr, root};
    const float max_forget = ret.req_f32("max_forget", "wide_residual_max_forget");

    // Detect model-wide GDP (H, R) layout when quantized projections cannot be row-permuted offline by 128-blocks.
    bool v_hr_order = false;
    bool beta_hr_order = false;
    if (gdp_reordered_flag(h.root(), root))
        throw std::runtime_error("nemochonk hf: nemochonk_gdp_reordered = true (GDP convolutions and w_beta already in "
                                 "(householder, head) order) is not supported");
    int k_rh = -1, v_rh = -1;  // EXL3 wk / wv stored in (householder, head) order: -1 no EXL3 matrix, else 0 / 1
    auto same_order = [](int & model, bool layer, const std::string & name) {
        if (model >= 0 && model != int(layer))
            throw std::runtime_error("nemochonk hf: " + name + " has another row order than the GDP layers before it");
        model = int(layer);
    };
    for (int b = 0; b < n_blocks; ++b) {
        if (!blocks[size_t(b)].is_gdp) continue;
        const std::string sm = "layers." + std::to_string(blocks[size_t(b)].mixer_megatron) + ".";
        const bool wk_blk128 = h.has(sm + "attention.wk.trellis") || h.has_fitq2_packed(sm + "attention.wk");
        const bool wv_blk128 = h.has(sm + "attention.wv.trellis") || h.has_fitq2_packed(sm + "attention.wv");
        const bool wb_blk128 = h.has(sm + "attention.w_beta.trellis") || h.has_fitq2_packed(sm + "attention.w_beta");
        if (wk_blk128 && (gdp_dk % 128) != 0)
            throw std::runtime_error("nemochonk hf: quantized attention.wk requires qk_head_dim multiple of 128");
        if (h.has(sm + "attention.wk.trellis"))
            same_order(k_rh, exl3_gdp_rows_reordered(h, sm + "attention.wk", sm + "attention.k_conv1d.weight",
                                                     gdp_h, gdp_r, gdp_dk, gdp_conv), sm + "attention.wk");
        if (h.has(sm + "attention.wv.trellis"))
            same_order(v_rh, exl3_gdp_rows_reordered(h, sm + "attention.wv", sm + "attention.v_conv1d.weight",
                                                     gdp_h, gdp_r, gdp_dv, gdp_conv), sm + "attention.wv");
        else if (wv_blk128 && (gdp_dv % 128) != 0)
            same_order(v_rh, false, sm + "attention.wv");  // FITQ 2.0 keeps Mistral's order
        if (wv_blk128 && (gdp_dv % 128) != 0 && v_rh != 1) v_hr_order = true;
        if (wb_blk128) beta_hr_order = true;
    }

    const std::string A = "nemochonk.";
    f.kv["general.name"].str = "NemoChonk";
    f.kv[A + "block_count"].num = double(n_blocks);
    f.kv[A + "context_length"].num = double(ctx_len);
    f.kv[A + "embedding_length"].num = double(dim);
    f.kv[A + "vocab_size"].num = double(vocab);
    f.kv[A + "attention.head_count"].num = double(n_heads);
    f.kv[A + "attention.key_length"].num = double(head_dim);
    f.kv[A + "attention.value_length"].num = double(head_dim);
    f.kv[A + "attention.layer_norm_rms_epsilon"].num = double(norm_eps);
    f.kv[A + "attention.layer_norm_epsilon"].num = double(idx_norm_eps);
    f.kv[A + "attention.indexer.head_count"].num = double(idx_heads);
    f.kv[A + "attention.indexer.key_length"].num = double(idx_head_dim);
    f.kv[A + "attention.indexer.top_k"].num = double(idx_topk);
    f.kv[A + "rope.freq_base"].num = double(rope_theta);
    f.kv[A + "ssm.conv_kernel"].num = double(gdp_conv);
    f.kv[A + "ssm.group_count"].num = double(gdp_h);
    f.kv[A + "ssm.state_size"].num = double(gdp_dk);
    f.kv[A + "ssm.time_step_rank"].num = double(gdp_vh);
    f.kv[A + "ssm.inner_size"].num = double(gdp_vh * gdp_dv);
    if (has_decay_min) f.kv[A + "ssm.decay_min"].num = double(decay_min);
    if (v_hr_order) f.kv[A + "ssm.v_hr_order"].num = 1.0;
    if (beta_hr_order) f.kv[A + "ssm.beta_hr_order"].num = 1.0;
    f.kv[A + "hyper_connection.count"].num = double(n_stream);
    f.kv[A + "moe_latent_size"].num = double(latent_dim);
    f.kv[A + "expert_count"].num = double(n_expert);
    f.kv[A + "expert_used_count"].num = double(n_expert_used);
    f.kv[A + "expert_shared_count"].num = double(n_expert_shared);
    f.kv[A + "expert_weights_scale"].num = double(routed_scale);
    f.kv[A + "expert_weights_norm"].num = (renorm == "NORMALIZED_SIGMOID") ? 1.0 : 0.0;
    f.kv[A + "router_bias_space"].str = bias_space;
    f.kv[A + "squared_relu_tanh_clamp_scale"].num = double(relu_clamp);
    f.kv[A + "hybrid_layer_pattern"].str = pattern;

    const Json * moe_ff_raw = root.get("moe_intermediate_size_per_layer");
    if (moe_ff_raw && moe_ff_raw->kind != Json::Null && moe_ff_raw->kind != Json::Object)
        throw std::runtime_error("nemochonk hf: moe_intermediate_size_per_layer must be an object or null");
    std::map<std::string, int> moe_ff_map;
    if (moe_ff_raw && moe_ff_raw->kind == Json::Object) {
        std::map<std::string, bool> valid_moe_keys;
        for (int b = 0; b < n_blocks; ++b) {
            if (blocks[size_t(b)].has_moe) valid_moe_keys[std::to_string(blocks[size_t(b)].mixer_megatron)] = true;
        }
        for (const auto & [k, v] : moe_ff_raw->obj) {
            if (v.kind == Json::Null) continue;
            if (!valid_moe_keys.count(k))
                throw std::runtime_error("nemochonk hf: moe_intermediate_size_per_layer key '" + k + "' is not an MoE layer");
            if (v.kind != Json::Number || !std::isfinite(v.num) || std::floor(v.num) != v.num ||
                v.num < 1.0 || v.num > 262144.0)
                throw std::runtime_error("nemochonk hf: invalid moe_intermediate_size_per_layer[" + k + "]");
            moe_ff_map[k] = int(v.num);
        }
    }
    std::vector<double> kv_arr(size_t(n_blocks), 0.0);
    std::vector<double> ff_arr(size_t(n_blocks), 0.0);
    std::vector<double> exp_ff_arr(size_t(n_blocks), 0.0);
    for (int b = 0; b < n_blocks; ++b) {
        kv_arr[size_t(b)] = blocks[size_t(b)].is_gdp ? 0.0 : double(n_kv_heads);
        ff_arr[size_t(b)] = blocks[size_t(b)].has_dense ? double(hidden_dim) : 0.0;
        int blk_exp_ff = exp_ff;
        if (blocks[size_t(b)].has_moe) {
            if (const auto it = moe_ff_map.find(std::to_string(blocks[size_t(b)].mixer_megatron)); it != moe_ff_map.end())
                blk_exp_ff = it->second;
        }
        exp_ff_arr[size_t(b)] = blocks[size_t(b)].has_moe ? double(blk_exp_ff) : 0.0;
    }
    f.kv[A + "attention.head_count_kv"].arr = std::move(kv_arr);
    f.kv[A + "feed_forward_length"].arr = std::move(ff_arr);
    f.kv[A + "expert_feed_forward_length"].arr = std::move(exp_ff_arr);
    f.kv[A + "expert_shared_feed_forward_length"].num = double(exp_ff);

    auto & T = f.tensors;
    T["token_embd.weight"] = h.plain("tok_embeddings.weight");
    T["output.weight"] = h.matrix("output");
    T["output_norm.weight"] = h.norm("norm.weight", false);
    T["hc_head_read.weight"] = h.values("wide_residual_readout.read_logit", GGML_F32, {uint64_t(n_stream)}, fn_sigmoid);

    const HfBlockOrder k_order = householder_order(gdp_h, gdp_r, uint64_t(gdp_dk));
    const HfBlockOrder v_order = v_hr_order ? HfBlockOrder{} : householder_order(gdp_h, gdp_r, uint64_t(gdp_dv));
    const HfBlockOrder beta_order = beta_hr_order ? HfBlockOrder{} : householder_order(gdp_h, gdp_r, 1u);

    auto map_dsa = [&](const std::string & sm, const std::string & d) {
        T[d + "attn_q.weight"] = h.matrix(sm + "attention.wq");
        T[d + "attn_k.weight"] = h.matrix(sm + "attention.wk");
        T[d + "attn_v.weight"] = h.matrix(sm + "attention.wv");
        T[d + "attn_output.weight"] = h.matrix(sm + "attention.wo");
        T[d + "indexer.q_norm.weight"] = h.norm(sm + "attention.indexer.q_input_norm.weight", false);
        T[d + "indexer.q_norm.bias"] = h.norm(sm + "attention.indexer.q_input_norm.bias", false);
        T[d + "indexer.k_norm.weight"] = h.norm(sm + "attention.indexer.k_norm.weight", false);
        T[d + "indexer.k_norm.bias"] = h.norm(sm + "attention.indexer.k_norm.bias", false);
        T[d + "indexer.attn_q_b.weight"] = h.matrix(sm + "attention.indexer.wq_b");
        T[d + "indexer.attn_k.weight"] = h.matrix(sm + "attention.indexer.wk");
        T[d + "indexer.proj.weight"] = h.matrix(sm + "attention.indexer.weights_proj");
    };
    auto map_moe = [&](const std::string & sm, const std::string & d, bool require_pre_norm) {
        if (require_pre_norm || h.has(sm + "shortcut_moe_pre_norm.weight")) {
            T[d + "ffn_pre_exp_norm.weight"] = h.norm(sm + "shortcut_moe_pre_norm.weight", false);
        }
        T[d + "ffn_gate_inp.weight"] = h.matrix(sm + "gate");
        T[d + "exp_probs_b.bias"] = h.norm(sm + "router_biases", false);
        T[d + "ffn_latent_down.weight"] = h.matrix(sm + "routed_expert_down_proj");
        T[d + "ffn_latent_up.weight"] = h.matrix(sm + "routed_expert_up_proj");
        T[d + "ffn_routed_norm.weight"] = h.norm(sm + "routed_expert_norm.weight", false);
        if (n_expert_shared > 0) {
            T[d + "ffn_up_shexp.weight"] = h.matrix(sm + "shared_experts.w1");
            T[d + "ffn_down_shexp.weight"] = h.matrix(sm + "shared_experts.w2");
        }
        const bool fitq2_exp = h.has_fitq2_packed(sm + "experts.0.gate_up");
        std::vector<char> shared_in;
        T[d + "ffn_up_exps.weight"] = map_routed_experts(h, sm, n_expert, fitq2_exp ? "gate_up" : "w1",
                                                         fitq2_exp ? &shared_in : nullptr);
        T[d + "ffn_down_exps.weight"] = map_routed_experts(h, sm, n_expert, fitq2_exp ? "down" : "w2");
        if (!shared_in.empty()) {
            GgufValue & sign = f.kv["tqllm.a8." + d + "gate_input"];
            sign.num = 7.0;
            sign.str.assign(shared_in.data(), shared_in.size());
        }
    };

    for (int b = 0; b < n_blocks; ++b) {
        const auto & blk = blocks[size_t(b)];
        const std::string sm = "layers." + std::to_string(blk.mixer_megatron) + ".";
        const std::string d = "blk." + std::to_string(b) + ".";

        T[d + "attn_norm.weight"] = h.norm(sm + "attention_norm.weight", false);
        T[d + "hc_attn_read.weight"] = h.values(sm + "attention_connection.reader.read_logit", GGML_F32, {uint64_t(n_stream)}, fn_sigmoid);
        T[d + "hc_attn_write.weight"] = h.values(sm + "attention_connection.writer.write_logit", GGML_F32, {uint64_t(n_stream)}, fn_two_sigmoid);
        T[d + "hc_attn_mix.weight"] = make_hc_mix(h, sm + "attention_connection.writer.discount.retention_logit", n_stream, max_forget);

        if (blk.is_gdp) {
            T[d + "attn_q.weight"] = h.matrix(sm + "attention.wq");
            const bool k_done = k_rh == 1 && h.has(sm + "attention.wk.trellis");
            const bool v_done = v_rh == 1 && h.has(sm + "attention.wv.trellis");
            T[d + "attn_k.weight"] = h.matrix(sm + "attention.wk", k_done ? HfBlockOrder{} : k_order, {});
            T[d + "attn_v.weight"] = h.matrix(sm + "attention.wv", v_done ? HfBlockOrder{} : v_order, {});
            T[d + "attn_output.weight"] = h.matrix(sm + "attention.wo");
            T[d + "attn_gate.weight"] = h.matrix(sm + "attention.wo_gate");
            T[d + "ssm_alpha.weight"] = h.matrix(sm + "attention.w_decay");
            T[d + "ssm_beta.weight"] = h.matrix(sm + "attention.w_beta", beta_order, {});
            T[d + "ssm_a.weight"] = h.values(sm + "attention.decay.A_log", GGML_F32, {uint64_t(gdp_h)}, fn_neg_exp);
            T[d + "ssm_dt.bias"] = h.norm(sm + "attention.decay.dt_bias", false);
            T[d + "ssm_norm.weight"] = h.norm(sm + "attention.o_norm.weight", false);
            T[d + "ssm_conv1d.weight"] = make_merged_conv1d(
                h, sm + "attention.q_conv1d.weight", sm + "attention.k_conv1d.weight",
                sm + "attention.v_conv1d.weight", gdp_h, gdp_dk, gdp_dv, gdp_r, gdp_conv, k_order, v_order);
        } else {
            map_dsa(sm, d);
        }

        if (blk.has_dense || blk.has_moe) {
            const std::string sf = blk.has_dense ? ("layers." + std::to_string(blk.ffn_megatron) + ".") : sm;
            T[d + "ffn_norm.weight"] = h.norm(sf + "ffn_norm.weight", false);
            T[d + "hc_ffn_read.weight"] = h.values(sf + "ffn_connection.reader.read_logit", GGML_F32, {uint64_t(n_stream)}, fn_sigmoid);
            T[d + "hc_ffn_write.weight"] = h.values(sf + "ffn_connection.writer.write_logit", GGML_F32, {uint64_t(n_stream)}, fn_two_sigmoid);
            T[d + "hc_ffn_mix.weight"] = make_hc_mix(h, sf + "ffn_connection.writer.discount.retention_logit", n_stream, max_forget);
            if (blk.has_dense) {
                T[d + "ffn_up.weight"] = h.matrix(sf + "ffn.ffn.w1");
                T[d + "ffn_down.weight"] = h.matrix(sf + "ffn.ffn.w2");
            } else {
                T[d + "hc_moe_read.weight"] = h.values(sm + "shortcut_moe_reader.read_logit", GGML_F32, {uint64_t(n_stream)}, fn_sigmoid);
                map_moe(sm, d, /*require_pre_norm=*/true);
            }
        }
    }

    const Json * mtp = root.get("mtp");
    if (mtp && mtp->kind != Json::Null && mtp->kind != Json::Object)
        throw std::runtime_error("nemochonk hf: 'mtp' must be an object or null");
    if (h.has("mtp_linear.weight") || h.has("mtp_linear.trellis") || h.has_fitq2_packed("mtp_linear") ||
        h.has("mtp_layers.0.attention_norm.weight")) {
        const CfgView mtp_v{mtp && mtp->kind == Json::Object ? mtp : nullptr, root};
        const Json * nl = (mtp && mtp->kind == Json::Object) ? mtp->get("n_layers") : nullptr;
        const Json * dp = (mtp && mtp->kind == Json::Object) ? mtp->get("depth") : nullptr;
        const int mtp_layers = (nl && nl->kind != Json::Null) ? mtp_v.req_int("n_layers", nullptr, 1, 1) : 1;
        const int mtp_depth = (dp && dp->kind != Json::Null) ? mtp_v.req_int("depth", nullptr, 1, 8) : 3;
        f.kv[A + "mtp.layer_count"].num = double(mtp_layers);
        f.kv[A + "mtp.depth"].num = double(mtp_depth);
        f.kv[A + "mtp.expert_feed_forward_length"].num = double(exp_ff);

        T["mtp.enorm.weight"] = h.norm("mtp_norm_e.weight", false);
        T["mtp.hnorm.weight"] = h.norm("mtp_norm_h.weight", false);
        T["mtp.eh_proj.weight"] = h.matrix("mtp_linear");
        T["mtp.final_norm.weight"] = h.norm("mtp_norm.weight", false);

        const std::string sm = "mtp_layers.0.";
        const std::string d = "mtp.0.";
        T[d + "attn_norm.weight"] = h.norm(sm + "attention_norm.weight", false);
        map_dsa(sm, d);
        T[d + "ffn_norm.weight"] = h.norm(sm + "ffn_norm.weight", false);
        map_moe(sm, d, /*require_pre_norm=*/false);
    }

    if (std::filesystem::exists(h.dir() / "tekken.json")) {
        h.tekken_tokenizer(f, vocab);
    } else if (std::filesystem::exists(h.dir() / "tokenizer.json") &&
               std::filesystem::exists(h.dir() / "tokenizer_config.json")) {
        h.tokenizer(f, "tekken", vocab);
    }
    if (!f.has("tokenizer.chat_template")) {
        f.kv["tokenizer.chat_template"].str = kNemoChonkJinjaTemplate;
    }
}

}  // namespace tqllm
