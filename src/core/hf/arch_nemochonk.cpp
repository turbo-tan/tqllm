// Mistral NemoChonk (Nano 95B-A7B & Flash 422B-A24B) native Hugging Face folder loader.
// Opens both Mistral consolidated folders (params.json + tekken.json + MXFP4/BF16 safetensors) and
// HF/EXL3 folders (config.json MistralLarge5ForCausalLM + EXL3 trellis safetensors) in place as a
// canonical llama.cpp-compatible `nemochonk` GgufFile: no conversion, no second copy on disk.
// Routed MXFP4 or EXL3 experts stay compressed and are read/repacked lazily per expert.
#include "hf_arch.hpp"
#include "nemochonk_pattern.hpp"

#include <cmath>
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

double req_num(const Json & parent, const char * key) {
    const Json * v = parent.get(key);
    if (!v || v->kind != Json::Number || !std::isfinite(v->num))
        throw std::runtime_error(std::string("nemochonk hf: missing/invalid number ") + key);
    return v->num;
}

double req_num_any(const Json & a, const char * ka, const Json & b, const char * kb) {
    if (const Json * v = a.get(ka); v && v->kind == Json::Number && std::isfinite(v->num)) return v->num;
    if (const Json * v = b.get(kb); v && v->kind == Json::Number && std::isfinite(v->num)) return v->num;
    throw std::runtime_error(std::string("nemochonk hf: missing/invalid number ") + ka + " / " + kb);
}

float req_f32(const Json & parent, const char * key) {
    const double d = req_num(parent, key);
    if (std::fabs(d) > double(std::numeric_limits<float>::max()))
        throw std::runtime_error(std::string("nemochonk hf: float out of range for ") + key);
    return float(d);
}

float req_f32_any(const Json & a, const char * ka, const Json & b, const char * kb) {
    const double d = req_num_any(a, ka, b, kb);
    if (std::fabs(d) > double(std::numeric_limits<float>::max()))
        throw std::runtime_error(std::string("nemochonk hf: float out of range for ") + ka);
    return float(d);
}

float opt_f32(const Json & parent, const char * key, float def_v) {
    const Json * v = parent.get(key);
    if (!v || v->kind == Json::Null) return def_v;
    if (v->kind != Json::Number || !std::isfinite(v->num) || std::fabs(v->num) > double(std::numeric_limits<float>::max()))
        throw std::runtime_error(std::string("nemochonk hf: invalid float ") + key);
    return float(v->num);
}

float opt_f32_any(const Json & a, const char * ka, const Json & b, const char * kb, float def_v) {
    if (const Json * v = a.get(ka); v && v->kind != Json::Null) return opt_f32(a, ka, def_v);
    if (const Json * v = b.get(kb); v && v->kind != Json::Null) return opt_f32(b, kb, def_v);
    return def_v;
}

int checked_int(double d, const char * key, int min_v, int max_v) {
    if (std::floor(d) != d || d < double(min_v) || d > double(max_v))
        throw std::runtime_error(std::string("nemochonk hf: integer out of range for ") + key);
    return int(d);
}

int req_int(const Json & parent, const char * key, int min_v, int max_v) {
    return checked_int(req_num(parent, key), key, min_v, max_v);
}

int req_int_any(const Json & a, const char * ka, const Json & b, const char * kb, int min_v, int max_v) {
    return checked_int(req_num_any(a, ka, b, kb), ka, min_v, max_v);
}

uint64_t req_u64(const Json & parent, const char * key, uint64_t min_v, uint64_t max_v) {
    const double d = req_num(parent, key);
    if (std::floor(d) != d || d < double(min_v) || d > double(max_v))
        throw std::runtime_error(std::string("nemochonk hf: unsigned integer out of range for ") + key);
    return uint64_t(d);
}

std::string req_str(const Json & parent, const char * key) {
    const Json * v = parent.get(key);
    if (!v || v->kind != Json::String) throw std::runtime_error(std::string("nemochonk hf: missing string ") + key);
    return v->str;
}

std::string opt_str(const Json & parent, const char * key, const char * def_v) {
    const Json * v = parent.get(key);
    if (!v || v->kind == Json::Null) return def_v;
    if (v->kind != Json::String) throw std::runtime_error(std::string("nemochonk hf: invalid string ") + key);
    return v->str;
}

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

// Merge q_conv1d [H*d, k], reordered k_conv1d [H*R*d, k], and v_conv1d [H*R*v, k] (reordered iff reorder_v)
// -> F32 [k, total_channels].
GgufTensor make_merged_conv1d(const HfFolder & h, const std::string & q_name, const std::string & k_name,
                              const std::string & v_name, int H, int d, int v_dim, int R, int conv_k,
                              bool reorder_v) {
    const uint64_t ch_q = uint64_t(H) * uint64_t(d);
    const uint64_t ch_k = uint64_t(H) * uint64_t(R) * uint64_t(d);
    const uint64_t ch_v = uint64_t(H) * uint64_t(R) * uint64_t(v_dim);
    const uint64_t total_ch = ch_q + ch_k + ch_v;
    const GgufTensor qt = h.values(q_name, GGML_F32, {ch_q, uint64_t(conv_k)});
    const GgufTensor kt = h.values(k_name, GGML_F32, {ch_k, uint64_t(conv_k)}, nullptr, householder_order(H, R, uint64_t(d)));
    const GgufTensor vt = reorder_v
                              ? h.values(v_name, GGML_F32, {ch_v, uint64_t(conv_k)}, nullptr, householder_order(H, R, uint64_t(v_dim)))
                              : h.values(v_name, GGML_F32, {ch_v, uint64_t(conv_k)});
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

GgufTensor map_routed_experts(const HfFolder & h, const std::vector<std::string> & mods) {
    if (!mods.empty() && h.has(mods[0] + ".trellis")) {
        return h.stack(mods, /*require_uniform=*/true);
    }
    return h.mxfp4_expert_list(mods);
}

}  // namespace

void hf_map_nemochonk(const HfFolder & h, GgufFile & f) {
    const Json & root = h.config();
    const std::string pattern = req_str(root, "hybrid_layer_pattern");
    int n_megatron = int(pattern.size());
    if (const Json * nl = root.get("n_layers"); nl && nl->kind != Json::Null) {
        n_megatron = req_int(root, "n_layers", 1, 4096);
        if (int(pattern.size()) != n_megatron)
            throw std::runtime_error("nemochonk hf: hybrid_layer_pattern length does not match n_layers");
    } else if (n_megatron < 1 || n_megatron > 4096) {
        throw std::runtime_error("nemochonk hf: hybrid_layer_pattern length out of range");
    }

    const auto blocks = parse_nemochonk_hybrid_pattern(pattern, "nemochonk hf");
    const int n_blocks = int(blocks.size());
    const uint64_t vocab = req_u64(root, "vocab_size", 1, uint64_t(1) << 24);
    const int dim = req_int_any(root, "dim", root, "hidden_size", 1, 65536);
    const int head_dim = req_int(root, "head_dim", 1, 512);
    const int n_heads = req_int_any(root, "n_heads", root, "num_attention_heads", 1, 1024);
    const int n_kv_heads = req_int_any(root, "n_kv_heads", root, "num_key_value_heads", 1, 1);
    const int hidden_dim = req_int_any(root, "hidden_dim", root, "intermediate_size", 1, 262144);
    const float norm_eps = req_f32_any(root, "norm_eps", root, "rms_norm_eps");
    const float rope_theta = opt_f32(root, "rope_theta", 0.0f);
    const uint64_t ctx_len = req_u64(root, "max_position_embeddings", 1, uint64_t(1) << 24);
    const float relu_clamp = opt_f32_any(root, "squared_relu_tanh_clamp_scale", root, "activation_tanh_clamp_scale", 16.0f);

    const Json * dsa_obj = opt_obj(root, "dsa");
    const int idx_heads = dsa_obj ? req_int(*dsa_obj, "n_heads", 1, 256)
                                  : req_int(root, "index_n_heads", 1, 256);
    const int idx_head_dim = dsa_obj ? req_int(*dsa_obj, "head_dim", 1, 512)
                                     : req_int(root, "index_head_dim", 1, 512);
    const int idx_topk = dsa_obj ? req_int(*dsa_obj, "topk", 1, 1 << 20)
                                 : req_int(root, "index_topk", 1, 1 << 20);
    const float idx_norm_eps = dsa_obj ? req_f32(*dsa_obj, "norm_eps")
                                       : req_f32(root, "indexer_norm_eps");

    const Json * moe_obj = opt_obj(root, "moe");
    const int n_expert = moe_obj ? req_int(*moe_obj, "num_experts", 1, 2048)
                                 : req_int(root, "n_routed_experts", 1, 2048);
    const int n_expert_used = moe_obj ? req_int(*moe_obj, "num_experts_per_tok", 1, std::min(n_expert, 64))
                                      : req_int(root, "num_experts_per_tok", 1, std::min(n_expert, 64));
    const int n_expert_shared = moe_obj ? req_int(*moe_obj, "num_shared_experts", 0, 1)
                                        : req_int(root, "n_shared_experts", 0, 1);
    const int exp_ff = moe_obj ? req_int(*moe_obj, "expert_hidden_dim", 1, 262144)
                               : req_int(root, "moe_intermediate_size", 1, 262144);
    const int latent_dim = moe_obj ? req_int(*moe_obj, "expert_latent_dim", 1, 65536)
                                   : req_int(root, "moe_latent_size", 1, 65536);
    const float routed_scale = moe_obj ? req_f32(*moe_obj, "routed_scale")
                                       : req_f32(root, "routed_scaling_factor");
    const std::string renorm = moe_obj ? opt_str(*moe_obj, "renorm_strategy", "NORMALIZED_SIGMOID")
                                       : opt_str(root, "renorm_strategy", "NORMALIZED_SIGMOID");
    if (renorm != "NORMALIZED_SIGMOID" && renorm != "NONE" && renorm != "SIGMOID")
        throw std::runtime_error("nemochonk hf: unsupported moe.renorm_strategy '" + renorm + "'");
    const std::string bias_space = moe_obj ? req_str(*moe_obj, "router_bias_space")
                                           : req_str(root, "router_bias_space");

    const Json * gdp_obj = opt_obj(root, "gdp");
    const int gdp_h = gdp_obj ? req_int(*gdp_obj, "n_qk_heads", 1, 1024)
                              : req_int(root, "linear_num_key_heads", 1, 1024);
    const int gdp_vh = gdp_obj ? req_int(*gdp_obj, "n_v_heads", 1, 1024)
                               : req_int(root, "linear_num_value_heads", 1, 1024);
    const int gdp_dk = gdp_obj ? req_int(*gdp_obj, "qk_head_dim", 1, 4096)
                               : req_int(root, "linear_key_head_dim", 1, 4096);
    const int gdp_dv = gdp_obj ? req_int(*gdp_obj, "v_head_dim", 1, 4096)
                               : req_int(root, "linear_value_head_dim", 1, 4096);
    const int gdp_conv = gdp_obj ? req_int(*gdp_obj, "conv_kernel_size", 4, 4)
                                 : req_int(root, "linear_conv_kernel_dim", 4, 4);
    const int gdp_r = gdp_obj ? req_int(*gdp_obj, "num_householder", 3, 3)
                              : req_int(root, "linear_num_householder", 3, 3);
    if (gdp_h != gdp_vh)
        throw std::runtime_error("nemochonk hf: unsupported GDP configuration (n_qk_heads != n_v_heads)");
    float decay_min = 0.0f;
    bool has_decay_min = false;
    if (const Json * dec = gdp_obj ? opt_obj(*gdp_obj, "decay") : nullptr) {
        if (const Json * lb = dec->get("lower_bound"); lb && lb->kind != Json::Null) {
            decay_min = opt_f32(*dec, "lower_bound", 0.0f);
            has_decay_min = true;
        }
    } else if (const Json * lb = root.get("linear_decay_lower_bound"); lb && lb->kind != Json::Null) {
        decay_min = opt_f32(root, "linear_decay_lower_bound", 0.0f);
        has_decay_min = true;
    }

    const Json * res_obj = opt_obj(root, "residual");
    const Json * wr_obj = res_obj ? opt_obj(*res_obj, "wide_residual") : nullptr;
    const int n_stream = wr_obj ? req_int(*wr_obj, "num_residuals", 3, 3)
                                : req_int(root, "num_residual_streams", 3, 3);
    const Json * ret_obj = wr_obj ? opt_obj(*wr_obj, "retention") : nullptr;
    const float max_forget = ret_obj ? req_f32(*ret_obj, "max_forget")
                                     : req_f32(root, "wide_residual_max_forget");

    // Detect model-wide GDP (H, R) layout when EXL3 projections cannot be row-permuted offline by 128-blocks.
    bool v_hr_order = false;
    bool beta_hr_order = false;
    for (int b = 0; b < n_blocks; ++b) {
        if (!blocks[size_t(b)].is_gdp) continue;
        const std::string sm = "layers." + std::to_string(blocks[size_t(b)].mixer_megatron) + ".";
        if (h.has(sm + "attention.wk.trellis") && (gdp_dk % 128) != 0)
            throw std::runtime_error("nemochonk hf: EXL3 attention.wk requires qk_head_dim multiple of 128");
        if (h.has(sm + "attention.wv.trellis") && (gdp_dv % 128) != 0) v_hr_order = true;
        if (h.has(sm + "attention.w_beta.trellis")) beta_hr_order = true;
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

    std::vector<double> kv_arr(size_t(n_blocks), 0.0);
    std::vector<double> ff_arr(size_t(n_blocks), 0.0);
    std::vector<double> exp_ff_arr(size_t(n_blocks), 0.0);
    for (int b = 0; b < n_blocks; ++b) {
        kv_arr[size_t(b)] = blocks[size_t(b)].is_gdp ? 0.0 : double(n_kv_heads);
        ff_arr[size_t(b)] = blocks[size_t(b)].has_dense ? double(hidden_dim) : 0.0;
        exp_ff_arr[size_t(b)] = blocks[size_t(b)].has_moe ? double(exp_ff) : 0.0;
    }
    f.kv[A + "attention.head_count_kv"].arr = std::move(kv_arr);
    f.kv[A + "feed_forward_length"].arr = std::move(ff_arr);
    f.kv[A + "expert_feed_forward_length"].arr = std::move(exp_ff_arr);

    auto & T = f.tensors;
    T["token_embd.weight"] = h.plain("tok_embeddings.weight");
    T["output.weight"] = h.matrix("output");
    T["output_norm.weight"] = h.norm("norm.weight", false);
    T["hc_head_read.weight"] = h.values("wide_residual_readout.read_logit", GGML_F32, {uint64_t(n_stream)}, fn_sigmoid);

    const HfBlockOrder k_order = householder_order(gdp_h, gdp_r, uint64_t(gdp_dk));
    const HfBlockOrder v_order = householder_order(gdp_h, gdp_r, uint64_t(gdp_dv));
    const HfBlockOrder beta_order = householder_order(gdp_h, gdp_r, 1u);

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
            T[d + "attn_k.weight"] = h.matrix(sm + "attention.wk", k_order, {});
            T[d + "attn_v.weight"] = v_hr_order ? h.matrix(sm + "attention.wv")
                                                : h.matrix(sm + "attention.wv", v_order, {});
            T[d + "attn_output.weight"] = h.matrix(sm + "attention.wo");
            T[d + "attn_gate.weight"] = h.matrix(sm + "attention.wo_gate");
            T[d + "ssm_alpha.weight"] = h.matrix(sm + "attention.w_decay");
            T[d + "ssm_beta.weight"] = beta_hr_order ? h.matrix(sm + "attention.w_beta")
                                                     : h.matrix(sm + "attention.w_beta", beta_order, {});
            T[d + "ssm_a.weight"] = h.values(sm + "attention.decay.A_log", GGML_F32, {uint64_t(gdp_h)}, fn_neg_exp);
            T[d + "ssm_dt.bias"] = h.norm(sm + "attention.decay.dt_bias", false);
            T[d + "ssm_norm.weight"] = h.norm(sm + "attention.o_norm.weight", false);
            T[d + "ssm_conv1d.weight"] = make_merged_conv1d(
                h, sm + "attention.q_conv1d.weight", sm + "attention.k_conv1d.weight",
                sm + "attention.v_conv1d.weight", gdp_h, gdp_dk, gdp_dv, gdp_r, gdp_conv,
                /*reorder_v=*/!v_hr_order);
        } else {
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
                T[d + "ffn_pre_exp_norm.weight"] = h.norm(sm + "shortcut_moe_pre_norm.weight", false);
                T[d + "ffn_gate_inp.weight"] = h.matrix(sm + "gate");
                T[d + "exp_probs_b.bias"] = h.norm(sm + "router_biases", false);
                T[d + "ffn_latent_down.weight"] = h.matrix(sm + "routed_expert_down_proj");
                T[d + "ffn_latent_up.weight"] = h.matrix(sm + "routed_expert_up_proj");
                T[d + "ffn_routed_norm.weight"] = h.norm(sm + "routed_expert_norm.weight", false);
                if (n_expert_shared > 0) {
                    T[d + "ffn_up_shexp.weight"] = h.matrix(sm + "shared_experts.w1");
                    T[d + "ffn_down_shexp.weight"] = h.matrix(sm + "shared_experts.w2");
                }

                std::vector<std::string> w1_mods, w2_mods;
                w1_mods.reserve(size_t(n_expert));
                w2_mods.reserve(size_t(n_expert));
                for (int e = 0; e < n_expert; ++e) {
                    const std::string ep = sm + "experts." + std::to_string(e) + ".";
                    w1_mods.push_back(ep + "w1");
                    w2_mods.push_back(ep + "w2");
                }
                T[d + "ffn_up_exps.weight"] = map_routed_experts(h, w1_mods);
                T[d + "ffn_down_exps.weight"] = map_routed_experts(h, w2_mods);
            }
        }
    }

    const Json * mtp = root.get("mtp");
    if (mtp && mtp->kind != Json::Null && mtp->kind != Json::Object)
        throw std::runtime_error("nemochonk hf: 'mtp' must be an object or null");
    if (h.has("mtp_linear.weight") || h.has("mtp_linear.trellis") || h.has("mtp_layers.0.attention_norm.weight")) {
        const Json * nl = (mtp && mtp->kind == Json::Object) ? mtp->get("n_layers") : nullptr;
        const Json * dp = (mtp && mtp->kind == Json::Object) ? mtp->get("depth") : nullptr;
        const int mtp_layers = (nl && nl->kind != Json::Null) ? req_int(*mtp, "n_layers", 1, 1) : 1;
        const int mtp_depth = (dp && dp->kind != Json::Null) ? req_int(*mtp, "depth", 1, 8) : 3;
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

        T[d + "ffn_norm.weight"] = h.norm(sm + "ffn_norm.weight", false);
        if (h.has(sm + "shortcut_moe_pre_norm.weight")) {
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
        std::vector<std::string> w1_mods, w2_mods;
        w1_mods.reserve(size_t(n_expert));
        w2_mods.reserve(size_t(n_expert));
        for (int e = 0; e < n_expert; ++e) {
            const std::string ep = sm + "experts." + std::to_string(e) + ".";
            w1_mods.push_back(ep + "w1");
            w2_mods.push_back(ep + "w2");
        }
        T[d + "ffn_up_exps.weight"] = map_routed_experts(h, w1_mods);
        T[d + "ffn_down_exps.weight"] = map_routed_experts(h, w2_mods);
    }

    if (std::filesystem::exists(h.dir() / "tekken.json")) {
        h.tekken_tokenizer(f, vocab);
    } else if (std::filesystem::exists(h.dir() / "tokenizer.json")) {
        h.tokenizer(f, "tekken", vocab);
    }
    if (!f.has("tokenizer.chat_template")) {
        f.kv["tokenizer.chat_template"].str = kNemoChonkJinjaTemplate;
    }
}

}  // namespace tqllm
