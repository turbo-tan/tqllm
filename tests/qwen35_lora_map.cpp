// Qwen3.5 / 3.8 --lora targets (src/models/qwen/qwen35/qwen35_lora_map.hpp): each adapter tensor kind maps to its matrix
// and, when the load stacked gate + up or q + k + v, to its rows of the stack (Qwen3.8-27B shapes: 24 heads x 256, 4 KV
// heads, gated attention, FFN 17408), and the linear-attention input projections in their [qkv | z | beta | alpha] stack. Wrong
// offsets would add an adapter to another projection's rows (#81).
#include "qwen35_lora_map.hpp"

#include <cstdio>

int main() {
    using tqllm::LoraTarget; using tqllm::lora_target;
    bool ok = true;
    auto check = [&](bool c, const char * what) { if (!c) { std::printf("FAIL: %s\n", what); ok = false; } };
    const int H = 24, KV = 4, HD = 256, F = 17408, QR = 2 * H * HD, KVR = KV * HD;
    auto t = [&](const char * k, bool full, bool gu, bool mix) { return lora_target(k, full, true, H, KV, HD, F, gu, mix); };

    LoraTarget g = t("ffn_gate", true, true, true), u = t("ffn_up", true, true, true);
    check(g.which == LoraTarget::FfnGate && g.fused && g.row0 == 0 && g.rows == F, "ffn_gate: rows [0, F) of gate|up");
    check(u.which == LoraTarget::FfnUp && u.fused && u.row0 == F && u.rows == F, "ffn_up: rows [F, 2F) of gate|up");
    LoraTarget q = t("attn_q", true, true, true), k = t("attn_k", true, true, true), v = t("attn_v", true, true, true);
    check(q.fused && q.row0 == 0 && q.rows == QR, "attn_q: rows [0, 2 heads hd) of q|k|v (gated: q and gate)");
    check(k.fused && k.row0 == QR && k.rows == KVR, "attn_k: after q");
    check(v.fused && v.row0 == QR + KVR && v.rows == KVR, "attn_v: after k");
    check(lora_target("attn_q", true, false, H, KV, HD, F, true, true).rows == H * HD, "ungated attn_q: heads x hd rows");
    LoraTarget gs = t("ffn_gate", true, false, false), qs = t("attn_q", true, true, false);
    check(gs.which == LoraTarget::FfnGate && !gs.fused && gs.rows == 0, "unstacked gate: its own matrix, whole");
    check(qs.which == LoraTarget::AttnQ && !qs.fused && qs.rows == 0, "unstacked q: its own matrix, whole");
    check(t("attn_output", true, true, true).which == LoraTarget::AttnOutput && t("attn_output", true, true, true).rows == 0, "attn_output");
    check(t("ffn_down", false, true, false).which == LoraTarget::FfnDown, "ffn_down on any layer");
    check(t("ssm_out", false, true, false).which == LoraTarget::SsmOut, "ssm_out on a linear-attention layer");
    check(t("attn_q", false, true, false).which == LoraTarget::None, "attn_q on a linear-attention layer: refused");
    check(t("ssm_out", true, true, true).which == LoraTarget::None, "ssm_out on a full-attention layer: refused");
    // linear-attention input projections (Qwen3.5-9B shapes: 16 key heads x 128, 32 value heads x 128): [qkv | z | beta | alpha]
    const tqllm::GdnRows all{tqllm::GdnRows::all, 2 * 16 * 128 + 32 * 128, 32 * 128, 32}, split{tqllm::GdnRows::split, all.qkv, all.z, 32},
                         sep{tqllm::GdnRows::none, all.qkv, all.z, 32};
    auto gd = [&](const char * k, const tqllm::GdnRows & g) { return lora_target(k, false, true, H, KV, HD, F, true, false, g); };
    LoraTarget qkv = gd("attn_qkv", all), z = gd("attn_gate", all), be = gd("ssm_beta", all), al = gd("ssm_alpha", all);
    check(qkv.which == LoraTarget::GdnQkv && qkv.fused && qkv.row0 == 0 && qkv.rows == all.qkv, "attn_qkv: rows [0, qkv) of the stack");
    check(z.which == LoraTarget::GdnZ && z.fused && z.row0 == all.qkv && z.rows == all.z, "attn_gate (z): after qkv");
    check(be.which == LoraTarget::GdnBeta && be.fused && !be.in_ba && be.row0 == all.qkv + all.z && be.rows == 32, "ssm_beta: after z");
    check(al.which == LoraTarget::GdnAlpha && al.row0 == all.qkv + all.z + 32 && al.rows == 32, "ssm_alpha: after beta (engine order b | a)");
    LoraTarget be2 = gd("ssm_beta", split), al2 = gd("ssm_alpha", split), z2 = gd("attn_gate", split);
    check(be2.in_ba && be2.fused && be2.row0 == 0 && al2.in_ba && al2.row0 == 32, "split stack: beta / alpha rows of w_ba");
    check(!z2.in_ba && z2.row0 == all.qkv, "split stack: z in w_mix after qkv");
    LoraTarget qkv3 = gd("attn_qkv", sep), al3 = gd("ssm_alpha", sep);
    check(!qkv3.fused && qkv3.rows == 0 && qkv3.which == LoraTarget::GdnQkv && !al3.fused && al3.which == LoraTarget::GdnAlpha,
          "unstacked: own matrices, whole");
    check(t("attn_qkv", true, true, true).which == LoraTarget::None, "attn_qkv on a full-attention layer: refused");
    check(t("token_embd", true, true, true).which == LoraTarget::None, "not a layer matrix: refused");
    std::printf(ok ? "qwen35-lora-map: PASS\n" : "qwen35-lora-map: FAIL\n");
    return ok ? 0 : 1;
}
