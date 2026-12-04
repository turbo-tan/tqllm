#pragma once
// Qwen3.5 / 3.8 runtime LoRA (--lora, tqSense modes): which loaded matrix an adapter tensor "blk.N.<kind>.weight" lives in,
// and its rows there. The load stacks ffn_gate + ffn_up into one matrix (w_gu) and, on full-attention layers, attn_q + attn_k
// + attn_v into one (w_mix), in that order, when the formats allow; then an adapter covers its part's rows of the stack.
// Linear-attention (Gated DeltaNet) layers stack their input projections in the order [qkv | z | beta | alpha]: all four in
// w_mix (GdnStack::all), or [qkv | z] in w_mix and [beta | alpha] in w_ba (GdnStack::split, BF16 beta / alpha), or none.
#include <string>

namespace tqllm {

struct LoraTarget {
    enum Which { None, AttnOutput, SsmOut, FfnDown, FfnGate, FfnUp, AttnQ, AttnK, AttnV, GdnQkv, GdnZ, GdnBeta, GdnAlpha } which = None;
    bool fused = false;  // in the stacked matrix (w_gu / w_mix, or w_ba with in_ba): rows [row0, row0 + rows) of it
    bool in_ba = false;  // GdnStack::split: beta / alpha rows of w_ba
    int row0 = 0, rows = 0;  // rows == 0: the whole matrix
};
// A linear-attention layer's input projections: qkv rows (2 key heads x dk + value heads x dv), z rows (value heads x dv),
// value heads (the rows of beta and of alpha), and how the load stacked them
struct GdnRows {
    enum Stack { none, all, split } stack = none;
    int qkv = 0, z = 0, vheads = 0;
};
// full: the layer has full attention (attn_q / k / v / output), else linear attention (ssm_out); gated: attn_q carries the
// output gate (2 x heads x head_dim rows); gu_fused / mix_fused: the load stacked those parts
inline LoraTarget lora_target(const std::string & kind, bool full, bool gated, int heads, int kvheads, int head_dim, int ffn,
                              bool gu_fused, bool mix_fused, const GdnRows & gdn = {}) {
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
    else if (!full && (kind == "attn_qkv" || kind == "attn_gate" || kind == "ssm_beta" || kind == "ssm_alpha")) {
        const bool stacked = gdn.stack != GdnRows::none;
        if (kind == "attn_qkv") part(LoraTarget::GdnQkv, stacked, 0, gdn.qkv);
        else if (kind == "attn_gate") part(LoraTarget::GdnZ, stacked, gdn.qkv, gdn.z);
        else {
            const bool beta = kind == "ssm_beta";
            const int r0 = (gdn.stack == GdnRows::split ? 0 : gdn.qkv + gdn.z) + (beta ? 0 : gdn.vheads);
            part(beta ? LoraTarget::GdnBeta : LoraTarget::GdnAlpha, stacked, r0, gdn.vheads);
            t.in_ba = gdn.stack == GdnRows::split;
        }
    }
    return t;
}

}  // namespace tqllm
