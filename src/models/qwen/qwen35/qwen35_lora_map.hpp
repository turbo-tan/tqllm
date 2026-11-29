#pragma once
// Qwen3.5 / 3.8 runtime LoRA (--lora): which loaded matrix an adapter tensor "blk.N.<kind>.weight" lives in, and its rows
// there. The load stacks ffn_gate + ffn_up into one matrix (w_gu) and, on full-attention layers, attn_q + attn_k + attn_v
// into one (w_mix), in that order, when the formats allow; then an adapter covers its part's rows of the stack.
#include <string>

namespace tqllm {

struct LoraTarget {
    enum Which { None, AttnOutput, SsmOut, FfnDown, FfnGate, FfnUp, AttnQ, AttnK, AttnV } which = None;
    bool fused = false;  // in the stacked matrix (w_gu / w_mix): rows [row0, row0 + rows) of it
    int row0 = 0, rows = 0;  // rows == 0: the whole matrix
};
// full: the layer has full attention (attn_q / k / v / output), else linear attention (ssm_out); gated: attn_q carries the
// output gate (2 x heads x head_dim rows); gu_fused / mix_fused: the load stacked those parts
inline LoraTarget lora_target(const std::string & kind, bool full, bool gated, int heads, int kvheads, int head_dim, int ffn,
                              bool gu_fused, bool mix_fused) {
    LoraTarget t;
    const int qr = (gated ? 2 : 1) * heads * head_dim, kvr = kvheads * head_dim;
    auto part = [&](LoraTarget::Which w, bool fused, int r0, int nr) {
        t.which = w; t.fused = fused;
        if (fused) { t.row0 = r0; t.rows = nr; }
    };
    if (kind == "attn_output" && full) t.which = LoraTarget::AttnOutput;
    else if (kind == "ssm_out" && !full) t.which = LoraTarget::SsmOut;
    else if (kind == "ffn_down") t.which = LoraTarget::FfnDown;
    else if (kind == "ffn_gate") part(LoraTarget::FfnGate, gu_fused, 0, ffn);
    else if (kind == "ffn_up") part(LoraTarget::FfnUp, gu_fused, ffn, ffn);
    else if (kind == "attn_q" && full) part(LoraTarget::AttnQ, mix_fused, 0, qr);
    else if (kind == "attn_k" && full) part(LoraTarget::AttnK, mix_fused, qr, kvr);
    else if (kind == "attn_v" && full) part(LoraTarget::AttnV, mix_fused, qr + kvr, kvr);
    return t;
}

}  // namespace tqllm
