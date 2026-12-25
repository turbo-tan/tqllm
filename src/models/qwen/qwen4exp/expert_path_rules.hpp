#pragma once
// Flash-Next expert kernel selection (ExpertFmtCaps, select_expert_path) as pure functions (no CUDA), so
// tests/decode_rules.cpp can check them on any machine. Moved out of decode_rules.hpp, which includes it.

namespace tqllm::flashnext {

// Pure per-layer expert kernel selection rule shared across full_slots, cache.split, fallback, and prefill waves.
// Weight formats expose their capabilities once via ExpertFmtCaps; fn_layer_forward.cpp asks select_expert_path()
// instead of duplicating branching across paths.
enum class ExpertFormatKind {
    U4h, K4, K3, Iq3, Iq3x, K5, K6, Udq10, UdqLow, Udq11, Iq4n, Iq4l, I8h, Nvf4, Q8e,
    Fnt, FntMix, Tqt, GsqQ2, Tq3_4s, X3, Mxfp8,
};
enum class ExpertDispatchMode { FullSlots, CacheSplit, Fallback, Waves };
enum class GateUpKernel { Dedup2Swiglu, Matvec2Swiglu, Dedup2Rot, Dedup2, Dedup, Matvec2Rot, Matvec2, Matvec, Gemm, Sliced };
enum class SwigluKernel { Fused, Plain, Rot128 };
enum class DownKernel { DedupRot, MatvecRot, Dedup, Matvec, Gemm, Sliced };

struct ExpertFmtCaps {
    int u4h_id = -1;
    bool is_gsq_q2 = false;
    bool has_matvec = false;
    bool has_dedup = false;
    bool has_matvec2 = false;
    bool has_matvec2_swiglu = false;
    bool has_dedup2_swiglu = false;
    bool has_split_swiglu = false;
    bool has_matvec_rot = false;

    bool has_u4h_gemm(int cols) const {
        const int id = u4h_id;
        return (id == 1 || id == 4 || id == 5 || id == 6 || id == 7 || id == 10 || id == 13 || id == 14 || id == 15 || id == 16 || id == 18) &&
               cols % (id == 14 || id == 15 || id == 16 || id == 18 ? 128 : 256) == 0;
    }
    bool has_gemm(int cols) const {
        if (is_gsq_q2) return cols % 64 == 0;
        return has_u4h_gemm(cols);
    }
};

inline ExpertFmtCaps expert_fmt_caps(ExpertFormatKind fmt, int cc) {
    const bool mma = cc >= 80;
    ExpertFmtCaps c{};
    switch (fmt) {
        case ExpertFormatKind::U4h:   c.u4h_id = 0;  c.has_matvec = c.has_dedup = c.has_matvec2 = true; c.has_matvec2_swiglu = c.has_dedup2_swiglu = c.has_split_swiglu = !mma; break;
        case ExpertFormatKind::K4:    c.u4h_id = 1;  c.has_matvec = c.has_dedup = c.has_matvec2 = true; c.has_matvec2_swiglu = c.has_dedup2_swiglu = c.has_split_swiglu = !mma; break;
        case ExpertFormatKind::K3:    c.u4h_id = -1; c.has_matvec = c.has_dedup = true; break;
        case ExpertFormatKind::Iq3:   c.u4h_id = 4;  c.has_matvec = c.has_dedup = c.has_matvec2 = true; c.has_matvec2_swiglu = c.has_dedup2_swiglu = c.has_split_swiglu = !mma; break;
        case ExpertFormatKind::Iq3x:  c.u4h_id = 5;  c.has_matvec = c.has_dedup = c.has_matvec2 = true; c.has_matvec2_swiglu = c.has_dedup2_swiglu = c.has_split_swiglu = !mma; break;
        case ExpertFormatKind::K5:    c.u4h_id = 6;  c.has_matvec = c.has_dedup = c.has_matvec2 = true; c.has_matvec2_swiglu = c.has_dedup2_swiglu = c.has_split_swiglu = !mma; break;
        case ExpertFormatKind::K6:    c.u4h_id = 7;  c.has_matvec = c.has_dedup = c.has_matvec2 = true; c.has_matvec2_swiglu = c.has_dedup2_swiglu = c.has_split_swiglu = !mma; break;
        case ExpertFormatKind::Udq10: c.u4h_id = 10; c.has_matvec = c.has_dedup = c.has_matvec2 = true; c.has_matvec2_swiglu = c.has_dedup2_swiglu = c.has_split_swiglu = !mma; break;
        case ExpertFormatKind::UdqLow:c.u4h_id = -1; c.has_matvec = c.has_dedup = true; break;
        case ExpertFormatKind::Udq11: c.u4h_id = -1; c.has_matvec = true; break;
        case ExpertFormatKind::Iq4n:  c.u4h_id = 13; c.has_matvec = c.has_dedup = c.has_matvec2 = true; c.has_matvec2_swiglu = c.has_split_swiglu = !mma; c.has_dedup2_swiglu = true; break;
        case ExpertFormatKind::Iq4l:  c.u4h_id = 14; c.has_matvec = c.has_dedup = c.has_matvec2 = true; c.has_matvec2_swiglu = c.has_dedup2_swiglu = c.has_split_swiglu = !mma; break;
        case ExpertFormatKind::I8h:   c.u4h_id = 15; c.has_matvec = c.has_dedup = c.has_matvec2 = true; c.has_matvec2_swiglu = c.has_dedup2_swiglu = c.has_split_swiglu = !mma; break;
        case ExpertFormatKind::Nvf4:  c.u4h_id = 16; c.has_matvec = c.has_dedup = c.has_matvec2 = true; break;
        case ExpertFormatKind::Q8e:   c.u4h_id = 18; c.has_matvec = c.has_dedup = c.has_matvec2 = true; c.has_matvec2_swiglu = c.has_dedup2_swiglu = c.has_split_swiglu = !mma; break;
        case ExpertFormatKind::Fnt:
            c.has_matvec = c.has_dedup = c.has_matvec2 = true;
            c.has_matvec2_swiglu = c.has_split_swiglu = !mma;
            c.has_matvec_rot = mma;
            break;
        case ExpertFormatKind::FntMix:
            c.has_matvec = c.has_dedup = c.has_matvec2 = true;
            break;
        case ExpertFormatKind::Tqt:
            c.has_matvec = c.has_dedup = c.has_matvec2 = true;
            c.has_matvec_rot = mma;
            break;
        case ExpertFormatKind::GsqQ2:
            c.is_gsq_q2 = true;
            c.has_matvec = c.has_dedup = true;
            break;
        case ExpertFormatKind::X3:
            c.has_matvec = c.has_dedup = mma;
            break;
        case ExpertFormatKind::Tq3_4s:
        case ExpertFormatKind::Mxfp8:
            c.has_matvec = true;
            break;
    }
    return c;
}

constexpr int kMaxDedupAssignments = 1024;  // matches moe_dedup_maps assignment cap

inline bool full_slots_dedup_allowed(bool use_grouped_gemm, bool use_fp16_grouped, int n, int topk) {
    return !use_grouped_gemm && !use_fp16_grouped && n > 0 && topk > 0 &&
           static_cast<long long>(n) * static_cast<long long>(topk) <= kMaxDedupAssignments;
}

struct ExpertPathQuery {
    ExpertDispatchMode mode = ExpertDispatchMode::FullSlots;
    ExpertFmtCaps gate;
    ExpertFmtCaps up;
    ExpertFmtCaps down;
    bool same_gate_up = true;
    int rows = 1;
    int hidden = 0;
    int expert_ff = 0;
    bool dedup_allowed = true;
    bool wave_gemm = false;
};

struct ExpertPathPlan {
    bool dedup_gu = false;
    bool dedup_dn = false;
    GateUpKernel gate = GateUpKernel::Matvec;
    GateUpKernel up = GateUpKernel::Matvec;
    SwigluKernel swiglu = SwigluKernel::Plain;
    DownKernel down = DownKernel::Matvec;
};

inline ExpertPathPlan select_expert_path(const ExpertPathQuery & q) {
    ExpertPathPlan p{};
    const int n = q.rows;
    if (q.mode == ExpertDispatchMode::Waves) {
        auto wave_dedup = [&](const ExpertFmtCaps & c, int cols) {
            return c.u4h_id >= 0 && !(q.wave_gemm && c.has_u4h_gemm(cols));
        };
        const bool dg = wave_dedup(q.gate, q.hidden), du = wave_dedup(q.up, q.hidden), dd = wave_dedup(q.down, q.expert_ff);
        if (q.same_gate_up && dg) {
            p.gate = p.up = GateUpKernel::Dedup2;
        } else {
            p.gate = dg ? GateUpKernel::Dedup : GateUpKernel::Gemm;
            p.up = du ? GateUpKernel::Dedup : GateUpKernel::Gemm;
        }
        p.swiglu = SwigluKernel::Plain;
        p.down = dd ? DownKernel::Dedup : DownKernel::Gemm;
        p.dedup_gu = dg || du;
        p.dedup_dn = dd;
        return p;
    }
    if (q.mode == ExpertDispatchMode::Fallback) {
        constexpr int kGroupedMinRows = 65;
        const bool gav = n >= kGroupedMinRows;
        auto mode_of = [&](const ExpertFmtCaps & c, int cols) {
            if (gav && c.has_gemm(cols)) return 0;
            if (q.dedup_allowed && n > 1 && c.has_dedup) return 1;
            return c.has_matvec ? 2 : 3;
        };
        auto gu_of = [](int m) {
            return m == 0 ? GateUpKernel::Gemm : m == 1 ? GateUpKernel::Dedup : m == 2 ? GateUpKernel::Matvec : GateUpKernel::Sliced;
        };
        const int kg = mode_of(q.gate, q.hidden), ku = mode_of(q.up, q.hidden), kd = mode_of(q.down, q.expert_ff);
        p.dedup_gu = (kg == 1) || (ku == 1);
        p.dedup_dn = (kd == 1);
        if (kg == 1 && ku == 1 && q.same_gate_up) {
            p.gate = p.up = (q.gate.has_matvec_rot && (q.hidden % 128 == 0)) ? GateUpKernel::Dedup2Rot : GateUpKernel::Dedup2;
        } else {
            p.gate = gu_of(kg);
            p.up = gu_of(ku);
        }
        const bool dn_rot = (kd == 1 || kd == 2) && q.down.has_matvec_rot && (q.expert_ff % 128 == 0);
        p.swiglu = dn_rot ? SwigluKernel::Rot128 : SwigluKernel::Plain;
        if (dn_rot) {
            p.down = (kd == 1) ? DownKernel::DedupRot : DownKernel::MatvecRot;
        } else {
            p.down = kd == 0 ? DownKernel::Gemm : kd == 1 ? DownKernel::Dedup : kd == 2 ? DownKernel::Matvec : DownKernel::Sliced;
        }
        return p;
    }

    // FullSlots runs fused SwiGLU on every arch; CacheSplit runs it when the format enables has_split_swiglu (Volta).
    const bool dedup_gu = q.dedup_allowed && n > 1 && q.gate.has_dedup && q.up.has_dedup;
    const bool dedup_dn = q.dedup_allowed && n > 1 && q.down.has_dedup;
    p.dedup_gu = dedup_gu;
    p.dedup_dn = dedup_dn;
    const bool allow_swiglu = q.mode == ExpertDispatchMode::FullSlots ||
                              (q.mode == ExpertDispatchMode::CacheSplit && q.gate.has_split_swiglu);
    bool ax_rot = false;
    if (allow_swiglu && dedup_gu && q.same_gate_up && q.gate.has_dedup2_swiglu) {
        p.gate = p.up = GateUpKernel::Dedup2Swiglu;
        p.swiglu = SwigluKernel::Fused;
    } else if (allow_swiglu && !dedup_gu && n == 1 && q.same_gate_up && q.gate.has_matvec2_swiglu) {
        p.gate = p.up = GateUpKernel::Matvec2Swiglu;
        p.swiglu = SwigluKernel::Fused;
    } else {
        if (dedup_gu && q.same_gate_up && q.gate.has_matvec_rot && (q.hidden % 128 == 0)) p.gate = p.up = GateUpKernel::Dedup2Rot;
        else if (dedup_gu && q.same_gate_up) p.gate = p.up = GateUpKernel::Dedup2;
        else if (dedup_gu) p.gate = p.up = GateUpKernel::Dedup;
        else if (q.same_gate_up && q.gate.has_matvec_rot && (q.hidden % 128 == 0)) p.gate = p.up = GateUpKernel::Matvec2Rot;
        else if (q.same_gate_up && q.gate.has_matvec2) p.gate = p.up = GateUpKernel::Matvec2;
        else p.gate = p.up = GateUpKernel::Matvec;
        ax_rot = q.down.has_matvec_rot && (q.expert_ff % 128 == 0);
        p.swiglu = ax_rot ? SwigluKernel::Rot128 : SwigluKernel::Plain;
    }
    p.down = ax_rot ? (dedup_dn ? DownKernel::DedupRot : DownKernel::MatvecRot)
                    : (dedup_dn ? DownKernel::Dedup : DownKernel::Matvec);
    return p;
}

}  // namespace tqllm::flashnext
