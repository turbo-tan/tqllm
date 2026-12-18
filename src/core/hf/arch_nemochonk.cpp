// Mistral NemoChonk (Nano 95B-A7B & Flash 422B-A24B) native Hugging Face consolidated folder loader.
// Opens `mistralai/NemoChonk-Nano-95B-A7B-Preview` (params.json + tekken.json + consolidated-*.safetensors)
// in place as a canonical llama.cpp-compatible `nemochonk` GgufFile: no conversion, no second copy on disk.
// Routed MXFP4 experts stay compressed and are repacked lazily per expert (interleaved -> split-half GGML_MXFP4).
#include "hf_arch.hpp"
#include "safetensors.hpp"

#include <cmath>
#include <cstring>
#include <filesystem>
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

const Json & req_obj(const Json & parent, const char * key) {
    const Json * v = parent.get(key);
    if (!v || v->kind != Json::Object) throw std::runtime_error(std::string("nemochonk hf: missing object ") + key);
    return *v;
}

double req_num(const Json & parent, const char * key) {
    const Json * v = parent.get(key);
    if (!v || v->kind != Json::Number) throw std::runtime_error(std::string("nemochonk hf: missing number ") + key);
    return v->num;
}

std::string req_str(const Json & parent, const char * key) {
    const Json * v = parent.get(key);
    if (!v || v->kind != Json::String) throw std::runtime_error(std::string("nemochonk hf: missing string ") + key);
    return v->str;
}

float bf16_to_f32(uint16_t v) {
    const uint32_t u = uint32_t(v) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

float f16_to_f32(uint16_t h) {
    const uint32_t s = uint32_t(h >> 15) << 31, e = (h >> 10) & 31, m = h & 1023;
    uint32_t u;
    if (e == 0) {
        if (!m) u = s;
        else { float f = std::ldexp(float(m), -24); std::memcpy(&u, &f, 4); u |= s; }
    } else if (e == 31) {
        u = s | 0x7f800000u | (m << 13);
    } else {
        u = s | ((e + 112) << 23) | (m << 13);
    }
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

std::vector<float> read_floats(const SafeTensor & s) {
    const auto raw = safetensors_read(s);
    const size_t n = (s.dtype == "F32") ? (raw.size() / 4) : (raw.size() / 2);
    std::vector<float> out(n);
    for (size_t i = 0; i < n; ++i) {
        if (s.dtype == "F32") {
            std::memcpy(&out[i], raw.data() + 4 * i, 4);
        } else {
            uint16_t v = 0;
            std::memcpy(&v, raw.data() + 2 * i, 2);
            out[i] = (s.dtype == "BF16") ? bf16_to_f32(v) : f16_to_f32(v);
        }
    }
    return out;
}

float fn_sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }
float fn_two_sigmoid(float x) { return 2.0f / (1.0f + std::exp(-x)); }
float fn_neg_exp(float x) { return -std::exp(x); }

// Diagonal wide-residual retention matrix: diag(1 - max_forget * sigmoid(-r)) as F32 [n_stream, n_stream].
GgufTensor make_hc_mix(const SafeTensor & ret_logit, int n_stream, float max_forget) {
    GgufTensor t;
    t.type = GGML_F32;
    t.ne = {uint64_t(n_stream), uint64_t(n_stream)};
    t.bytes = uint64_t(n_stream) * uint64_t(n_stream) * sizeof(float);
    t.make = [ret_logit, n_stream, max_forget] {
        const auto v = read_floats(ret_logit);
        if (int(v.size()) != n_stream) throw std::runtime_error("nemochonk hf: retention_logit size mismatch");
        std::vector<float> mat(size_t(n_stream * n_stream), 0.0f);
        for (int s = 0; s < n_stream; ++s) {
            mat[size_t(s * n_stream + s)] = 1.0f - max_forget * fn_sigmoid(-v[size_t(s)]);
        }
        std::vector<char> out(mat.size() * sizeof(float));
        std::memcpy(out.data(), mat.data(), out.size());
        return out;
    };
    return t;
}

// Reorder (H, R, block) -> (R, H, block) row order: result group (r * H + h) reads source group (h * R + r).
HfBlockOrder householder_order(int H, int R, uint64_t block) {
    HfBlockOrder o;
    o.block = block;
    o.offset = 0;
    o.order.resize(size_t(H * R));
    for (int r = 0; r < R; ++r) {
        for (int h = 0; h < H; ++h) {
            o.order[size_t(r * H + h)] = uint32_t(h * R + r);
        }
    }
    return o;
}

// Merge q_conv1d [H*d, k], reordered k_conv1d [H*R*d, k], reordered v_conv1d [H*R*v, k] -> F32 [k, total_channels].
GgufTensor make_merged_conv1d(const SafeTensor & q_st, const SafeTensor & k_st, const SafeTensor & v_st,
                              int H, int d, int v_dim, int R, int conv_k) {
    const uint64_t ch_q = uint64_t(H) * uint64_t(d);
    const uint64_t ch_k = uint64_t(H) * uint64_t(R) * uint64_t(d);
    const uint64_t ch_v = uint64_t(H) * uint64_t(R) * uint64_t(v_dim);
    const uint64_t total_ch = ch_q + ch_k + ch_v;
    GgufTensor t;
    t.type = GGML_F32;
    t.ne = {uint64_t(conv_k), total_ch};
    t.bytes = total_ch * uint64_t(conv_k) * sizeof(float);
    t.make = [q_st, k_st, v_st, H, d, v_dim, R, conv_k, ch_q, ch_k, ch_v, total_ch] {
        const auto q = read_floats(q_st);
        const auto k = read_floats(k_st);
        const auto v = read_floats(v_st);
        if (q.size() != ch_q * uint64_t(conv_k) || k.size() != ch_k * uint64_t(conv_k) ||
            v.size() != ch_v * uint64_t(conv_k)) {
            throw std::runtime_error("nemochonk hf: conv1d tensor shape mismatch");
        }
        std::vector<float> merged(size_t(total_ch * uint64_t(conv_k)));
        size_t dst_ch = 0;
        std::memcpy(merged.data(), q.data(), q.size() * sizeof(float));
        dst_ch += size_t(ch_q);
        for (int r = 0; r < R; ++r) {
            for (int h = 0; h < H; ++h) {
                const size_t src_ch = size_t((h * R + r) * d);
                std::memcpy(merged.data() + dst_ch * size_t(conv_k),
                            k.data() + src_ch * size_t(conv_k),
                            size_t(d * conv_k) * sizeof(float));
                dst_ch += size_t(d);
            }
        }
        for (int r = 0; r < R; ++r) {
            for (int h = 0; h < H; ++h) {
                const size_t src_ch = size_t((h * R + r) * v_dim);
                std::memcpy(merged.data() + dst_ch * size_t(conv_k),
                            v.data() + src_ch * size_t(conv_k),
                            size_t(v_dim * conv_k) * sizeof(float));
                dst_ch += size_t(v_dim);
            }
        }
        std::vector<char> out(merged.size() * sizeof(float));
        std::memcpy(out.data(), merged.data(), out.size());
        return out;
    };
    return t;
}

struct PairedBlock {
    bool is_gdp = false;   // true: 'M', false: '*'
    bool has_dense = false;  // '-'
    bool has_moe = false;    // 'E'
    int mixer_megatron = 0;
    int dense_megatron = -1;
};

std::vector<PairedBlock> parse_pattern(const std::string & pattern) {
    std::vector<PairedBlock> blocks;
    size_t i = 0;
    while (i < pattern.size()) {
        const char c = pattern[i];
        if (c != 'M' && c != '*')
            throw std::runtime_error("nemochonk hf: invalid hybrid_layer_pattern at " + std::to_string(i));
        PairedBlock b;
        b.is_gdp = (c == 'M');
        b.mixer_megatron = int(i);
        ++i;
        if (i < pattern.size() && (pattern[i] == '-' || pattern[i] == 'E')) {
            if (pattern[i] == '-') {
                b.has_dense = true;
                b.dense_megatron = int(i);
            } else {
                b.has_moe = true;
            }
            ++i;
        }
        blocks.push_back(b);
    }
    return blocks;
}

}  // namespace

void hf_map_nemochonk(const HfFolder & h, GgufFile & f) {
    const Json & root = h.config();
    const std::string pattern = req_str(root, "hybrid_layer_pattern");
    const int n_megatron = int(req_num(root, "n_layers"));
    if (int(pattern.size()) != n_megatron)
        throw std::runtime_error("nemochonk hf: hybrid_layer_pattern length does not match n_layers");

    const auto blocks = parse_pattern(pattern);
    const int n_blocks = int(blocks.size());
    const uint64_t vocab = uint64_t(req_num(root, "vocab_size"));
    const int dim = int(req_num(root, "dim"));
    const int head_dim = int(req_num(root, "head_dim"));
    const int n_heads = int(req_num(root, "n_heads"));
    const int n_kv_heads = int(req_num(root, "n_kv_heads"));
    const int hidden_dim = int(req_num(root, "hidden_dim"));
    const float norm_eps = float(req_num(root, "norm_eps"));
    const float rope_theta = float(req_num(root, "rope_theta"));
    const uint64_t ctx_len = uint64_t(req_num(root, "max_position_embeddings"));
    const float relu_clamp = root.get("squared_relu_tanh_clamp_scale") ? float(root.get("squared_relu_tanh_clamp_scale")->num) : 16.0f;

    const Json & dsa = req_obj(root, "dsa");
    const int idx_heads = int(req_num(dsa, "n_heads"));
    const int idx_head_dim = int(req_num(dsa, "head_dim"));
    const int idx_topk = int(req_num(dsa, "topk"));
    const float idx_norm_eps = float(req_num(dsa, "norm_eps"));

    const Json & moe = req_obj(root, "moe");
    const int n_expert = int(req_num(moe, "num_experts"));
    const int n_expert_used = int(req_num(moe, "num_experts_per_tok"));
    const int n_expert_shared = int(req_num(moe, "num_shared_experts"));
    const int exp_ff = int(req_num(moe, "expert_hidden_dim"));
    const int latent_dim = int(req_num(moe, "expert_latent_dim"));
    const float routed_scale = float(req_num(moe, "routed_scale"));
    const std::string renorm = req_str(moe, "renorm_strategy");
    const std::string bias_space = req_str(moe, "router_bias_space");

    const Json & gdp = req_obj(root, "gdp");
    const int gdp_h = int(req_num(gdp, "n_qk_heads"));
    const int gdp_vh = int(req_num(gdp, "n_v_heads"));
    const int gdp_dk = int(req_num(gdp, "qk_head_dim"));
    const int gdp_dv = int(req_num(gdp, "v_head_dim"));
    const int gdp_conv = int(req_num(gdp, "conv_kernel_size"));
    const int gdp_r = int(req_num(gdp, "num_householder"));
    if (gdp_h != gdp_vh || gdp_r != 3 || gdp_conv != 4)
        throw std::runtime_error("nemochonk hf: unsupported GDP configuration");
    float decay_min = 0.0f;
    bool has_decay_min = false;
    if (const Json * dec = gdp.get("decay"); dec && dec->kind == Json::Object) {
        if (const Json * lb = dec->get("lower_bound"); lb && lb->kind == Json::Number) {
            decay_min = float(lb->num);
            has_decay_min = true;
        }
    }

    const Json & res = req_obj(root, "residual");
    const Json & wr = req_obj(res, "wide_residual");
    const int n_stream = int(req_num(wr, "num_residuals"));
    const Json & ret = req_obj(wr, "retention");
    const float max_forget = float(req_num(ret, "max_forget"));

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
    f.kv[A + "hyper_connection.count"].num = double(n_stream);
    f.kv[A + "moe_latent_size"].num = double(latent_dim);
    f.kv[A + "expert_count"].num = double(n_expert);
    f.kv[A + "expert_used_count"].num = double(n_expert_used);
    f.kv[A + "expert_shared_count"].num = double(n_expert_shared);
    f.kv[A + "expert_weights_scale"].num = double(routed_scale);
    f.kv[A + "expert_weights_norm"].num = (renorm == "NORMALIZED_SIGMOID") ? 1.0 : 0.0;
    f.kv[A + "expert_gating_func"].num = 2.0;  // SIGMOID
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
    T["output.weight"] = h.plain("output.weight");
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
        T[d + "hc_attn_mix.weight"] = make_hc_mix(h.at(sm + "attention_connection.writer.discount.retention_logit"), n_stream, max_forget);

        if (blk.is_gdp) {
            T[d + "attn_q.weight"] = h.matrix(sm + "attention.wq");
            T[d + "attn_k.weight"] = h.matrix(sm + "attention.wk", k_order, {});
            T[d + "attn_v.weight"] = h.matrix(sm + "attention.wv", v_order, {});
            T[d + "attn_output.weight"] = h.matrix(sm + "attention.wo");
            T[d + "attn_gate.weight"] = h.matrix(sm + "attention.wo_gate");
            T[d + "ssm_alpha.weight"] = h.matrix(sm + "attention.w_decay");
            T[d + "ssm_beta.weight"] = h.matrix(sm + "attention.w_beta", beta_order, {});
            T[d + "ssm_a.weight"] = h.values(sm + "attention.decay.A_log", GGML_F32, {uint64_t(gdp_h)}, fn_neg_exp);
            T[d + "ssm_dt.bias"] = h.norm(sm + "attention.decay.dt_bias", false);
            T[d + "ssm_norm.weight"] = h.norm(sm + "attention.o_norm.weight", false);
            T[d + "ssm_conv1d.weight"] = make_merged_conv1d(
                h.at(sm + "attention.q_conv1d.weight"),
                h.at(sm + "attention.k_conv1d.weight"),
                h.at(sm + "attention.v_conv1d.weight"),
                gdp_h, gdp_dk, gdp_dv, gdp_r, gdp_conv);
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

        if (blk.has_dense) {
            const std::string sf = "layers." + std::to_string(blk.dense_megatron) + ".";
            T[d + "ffn_norm.weight"] = h.norm(sf + "ffn_norm.weight", false);
            T[d + "hc_ffn_read.weight"] = h.values(sf + "ffn_connection.reader.read_logit", GGML_F32, {uint64_t(n_stream)}, fn_sigmoid);
            T[d + "hc_ffn_write.weight"] = h.values(sf + "ffn_connection.writer.write_logit", GGML_F32, {uint64_t(n_stream)}, fn_two_sigmoid);
            T[d + "hc_ffn_mix.weight"] = make_hc_mix(h.at(sf + "ffn_connection.writer.discount.retention_logit"), n_stream, max_forget);
            T[d + "ffn_up.weight"] = h.matrix(sf + "ffn.ffn.w1");
            T[d + "ffn_down.weight"] = h.matrix(sf + "ffn.ffn.w2");
        } else if (blk.has_moe) {
            T[d + "ffn_norm.weight"] = h.norm(sm + "ffn_norm.weight", false);
            T[d + "hc_ffn_read.weight"] = h.values(sm + "ffn_connection.reader.read_logit", GGML_F32, {uint64_t(n_stream)}, fn_sigmoid);
            T[d + "hc_ffn_write.weight"] = h.values(sm + "ffn_connection.writer.write_logit", GGML_F32, {uint64_t(n_stream)}, fn_two_sigmoid);
            T[d + "hc_ffn_mix.weight"] = make_hc_mix(h.at(sm + "ffn_connection.writer.discount.retention_logit"), n_stream, max_forget);
            T[d + "hc_moe_read.weight"] = h.values(sm + "shortcut_moe_reader.read_logit", GGML_F32, {uint64_t(n_stream)}, fn_sigmoid);
            T[d + "ffn_pre_exp_norm.weight"] = h.norm(sm + "shortcut_moe_pre_norm.weight", false);
            T[d + "ffn_gate_inp.weight"] = h.matrix(sm + "gate");
            T[d + "exp_probs_b.bias"] = h.norm(sm + "router_biases", false);
            T[d + "ffn_latent_down.weight"] = h.matrix(sm + "routed_expert_down_proj");
            T[d + "ffn_latent_up.weight"] = h.matrix(sm + "routed_expert_up_proj");
            T[d + "ffn_routed_norm.weight"] = h.norm(sm + "routed_expert_norm.weight", false);
            T[d + "ffn_up_shexp.weight"] = h.matrix(sm + "shared_experts.w1");
            T[d + "ffn_down_shexp.weight"] = h.matrix(sm + "shared_experts.w2");

            std::vector<std::string> w1_mods, w2_mods;
            w1_mods.reserve(size_t(n_expert));
            w2_mods.reserve(size_t(n_expert));
            for (int e = 0; e < n_expert; ++e) {
                const std::string ep = sm + "experts." + std::to_string(e) + ".";
                w1_mods.push_back(ep + "w1");
                w2_mods.push_back(ep + "w2");
            }
            T[d + "ffn_up_exps.weight"] = h.mxfp4_expert_list(w1_mods);
            T[d + "ffn_down_exps.weight"] = h.mxfp4_expert_list(w2_mods);
        }
    }

    if (std::filesystem::exists(h.dir() / "tekken.json")) {
        h.tekken_tokenizer(f, vocab);
    }
    if (!f.has("tokenizer.chat_template")) {
        f.kv["tokenizer.chat_template"].str = kNemoChonkJinjaTemplate;
    }
}

}  // namespace tqllm
