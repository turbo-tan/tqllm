#pragma once
// Nanbeige4.x (NanbeigeForCausalLM, GGUF arch `nanbeige`): a dense pre-norm decoder (GQA, NeoX RoPE, SwiGLU, untied head)
// whose `layers` blocks run `loops` times on one hidden state, the final RMSNorm after every pass; the head reads the last
// pass. The passes share their weights and each pass keeps its own K/V (vLLM's reading of the checkpoint).
// Pure: the config and the tensor schema of a GgufFile, no CUDA, so ctest nanbeige-schema pins them.
#include "gguf.hpp"

#include <stdexcept>
#include <string>

namespace tqllm {

struct NanbeigeConfig {
    int layers = 0, hidden = 0, ff = 0, heads = 0, kv_heads = 0, head_dim = 0, vocab = 0, loops = 1;
    uint32_t context = 0;
    float eps = 1e-5f, rope_base = 1e4f;
    bool norm_each_loop = true;  // false: the final norm only after the last pass (config skip_loop_final_norm)
};

inline NanbeigeConfig nanbeige_config(const GgufFile & f) {
    if (f.str("general.architecture") != "nanbeige") throw std::runtime_error("nanbeige: wrong architecture " + f.str("general.architecture"));
    const std::string A = "nanbeige.";
    NanbeigeConfig c;
    c.layers = int(f.num(A + "block_count"));
    c.hidden = int(f.num(A + "embedding_length"));
    c.ff = int(f.num(A + "feed_forward_length"));
    c.heads = int(f.num(A + "attention.head_count"));
    c.kv_heads = int(f.num(A + "attention.head_count_kv"));
    c.head_dim = int(f.num(A + "attention.key_length"));
    c.vocab = int(f.num(A + "vocab_size"));
    c.loops = int(f.num(A + "loop.num_passes", 1));
    c.context = uint32_t(f.num(A + "context_length"));
    c.eps = float(f.num(A + "attention.layer_norm_rms_epsilon"));
    c.rope_base = float(f.num(A + "rope.freq_base"));
    c.norm_each_loop = f.num(A + "loop.norm_each_pass", 1) != 0;
    for (int v : {c.layers, c.hidden, c.ff, c.heads, c.kv_heads, c.head_dim, c.vocab, c.loops})
        if (v < 1) throw std::runtime_error("nanbeige: a dimension in the metadata is missing or not positive");
    if (c.heads % c.kv_heads != 0) throw std::runtime_error("nanbeige: head_count is not a multiple of head_count_kv");
    if (c.head_dim % 2 != 0) throw std::runtime_error("nanbeige: odd head dimension (RoPE rotates pairs)");
    if (!(c.eps > 0) || !(c.rope_base > 1)) throw std::runtime_error("nanbeige: rms epsilon or rope base out of range");
    return c;
}

// Every tensor of the model by name and shape (ne[0] = the contiguous input dimension), and no other tensor: nothing is
// allocated before this passes.
inline void check_nanbeige_schema(const GgufFile & f, const NanbeigeConfig & c) {
    const uint64_t H = uint64_t(c.hidden), Q = uint64_t(c.heads) * uint64_t(c.head_dim), K = uint64_t(c.kv_heads) * uint64_t(c.head_dim);
    const uint64_t F = uint64_t(c.ff), V = uint64_t(c.vocab);
    size_t seen = 0;
    auto need = [&](const std::string & name, std::vector<uint64_t> ne) {
        auto it = f.tensors.find(name);
        if (it == f.tensors.end()) throw std::runtime_error("nanbeige: missing tensor " + name);
        if (it->second.ne != ne) throw std::runtime_error("nanbeige: tensor " + name + " has another shape");
        ++seen;
    };
    need("token_embd.weight", {H, V});
    need("output_norm.weight", {H});
    need("output.weight", {H, V});
    for (int l = 0; l < c.layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        need(p + "attn_norm.weight", {H});
        need(p + "attn_q.weight", {H, Q});
        need(p + "attn_k.weight", {H, K});
        need(p + "attn_v.weight", {H, K});
        need(p + "attn_output.weight", {Q, H});
        need(p + "ffn_norm.weight", {H});
        need(p + "ffn_gate.weight", {H, F});
        need(p + "ffn_up.weight", {H, F});
        need(p + "ffn_down.weight", {F, H});
    }
    if (seen != f.tensors.size()) throw std::runtime_error("nanbeige: the file has " + std::to_string(f.tensors.size() - seen) + " tensor(s) the model does not use");
}

}  // namespace tqllm
