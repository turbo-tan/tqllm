// split from inkling2_kernels.cu (build parallelism): the per-assignment expert kernels and the tensor-core expert path
#define INKLING2_TEMPLATES_ONLY
#include "inkling2_kernels.cuh"
#include "inkling2_kernels_dev.cuh"

#include <stdexcept>

namespace tqllm_cuda::inkling2 {
template <int FMT, int NC>
void gate_up_launch(const ExpertMat & g, const ExpertMat & u, int rows, int cols, const __nv_bfloat16 * x, const int * ids, __nv_bfloat16 * act, int n,
                    int topk, float gc, float uc, cudaStream_t s) {
    if constexpr (FMT == 2 && NC > 0) {
        constexpr int R = 2;
        expert_gate_up_nvf4_k<NC, R><<<dim3((rows + 8 * R - 1) / (8 * R), n * topk), 256, 0, s>>>(g, u, rows, cols, x, ids, act, topk, gc, uc);
    } else {
        expert_gate_up_k<FMT, NC><<<dim3((rows + 7) / 8, n * topk), 256, 0, s>>>(g, u, rows, cols, x, ids, act, topk, gc, uc);
    }
}
template <int FMT, int NC>
void down_launch(const ExpertMat & d, int rows, int cols, const __nv_bfloat16 * act, const int * ids, const float * wts, __nv_bfloat16 * out, int n,
                 int topk, cudaStream_t s) {
    if constexpr (FMT == 2 && NC > 0) {
        constexpr int R = 2;
        expert_down_nvf4_k<NC, R><<<dim3((rows + R - 1) / R, n), topk * 32, 0, s>>>(d, rows, cols, act, ids, wts, out, topk);
    } else {
        expert_down_k<FMT, NC><<<dim3((rows + 7) / 8, n), 256, 0, s>>>(d, rows, cols, act, ids, wts, out, topk);
    }
}
void expert_gate_up(const ExpertMat & g, const ExpertMat & u, int rows, int cols, const __nv_bfloat16 * x, const int * ids, __nv_bfloat16 * act, int n,
                    int topk, float gc, float uc, cudaStream_t s, const __half * xh) {
    if (n <= 0) return;
    if (cols % 128 || g.fmt != u.fmt) throw std::runtime_error("inkling2 experts: cols % 128 or mixed formats");
    if (fmt_tqt(g.fmt)) {
        if (!xh) throw std::runtime_error("inkling2 experts: TQT needs the rotated activation");
        if (g.fmt == 5) expert_gate_up_tqt_k<5><<<dim3((rows + 7) / 8, n * topk), 256, 0, s>>>(g, u, rows, cols, xh, ids, act, topk, gc, uc);
        else if (g.fmt == 4) expert_gate_up_tqt_k<4><<<dim3((rows + 7) / 8, n * topk), 256, 0, s>>>(g, u, rows, cols, xh, ids, act, topk, gc, uc);
        else expert_gate_up_tqt_k<3><<<dim3((rows + 7) / 8, n * topk), 256, 0, s>>>(g, u, rows, cols, xh, ids, act, topk, gc, uc);
    } else if (g.fmt == 2) {
        if (cols == 2304) gate_up_launch<2, 72>(g, u, rows, cols, x, ids, act, n, topk, gc, uc, s);
        else gate_up_launch<2, 0>(g, u, rows, cols, x, ids, act, n, topk, gc, uc, s);
    } else if (g.fmt == 1) {
        if (cols == 2304) gate_up_launch<1, 18>(g, u, rows, cols, x, ids, act, n, topk, gc, uc, s);
        else gate_up_launch<1, 0>(g, u, rows, cols, x, ids, act, n, topk, gc, uc, s);
    } else if (g.fmt == 6) {
        if (cols == 2304) gate_up_launch<6, 18>(g, u, rows, cols, x, ids, act, n, topk, gc, uc, s);
        else gate_up_launch<6, 0>(g, u, rows, cols, x, ids, act, n, topk, gc, uc, s);
    } else {
        throw std::runtime_error("inkling2 experts: format");
    }
}
void expert_down(const ExpertMat & d, int rows, int cols, const __nv_bfloat16 * act, const int * ids, const float * wts, __nv_bfloat16 * out, int n,
                 int topk, cudaStream_t s, const __half * acth) {
    if (n <= 0) return;
    if (topk > 16 || cols % 128) throw std::runtime_error("inkling2 expert_down: topk > 16 or cols % 128");
    if (fmt_tqt(d.fmt)) {
        if (!acth) throw std::runtime_error("inkling2 experts: TQT needs the rotated activation");
        if (d.fmt == 5) expert_down_tqt_k<5><<<dim3((rows + 7) / 8, n), 256, 0, s>>>(d, rows, cols, acth, ids, wts, out, topk);
        else if (d.fmt == 4) expert_down_tqt_k<4><<<dim3((rows + 7) / 8, n), 256, 0, s>>>(d, rows, cols, acth, ids, wts, out, topk);
        else expert_down_tqt_k<3><<<dim3((rows + 7) / 8, n), 256, 0, s>>>(d, rows, cols, acth, ids, wts, out, topk);
    } else if (d.fmt == 2) {
        if (cols == 1152) down_launch<2, 36>(d, rows, cols, act, ids, wts, out, n, topk, s);
        else down_launch<2, 0>(d, rows, cols, act, ids, wts, out, n, topk, s);
    } else if (d.fmt == 1) {
        if (cols == 1152) down_launch<1, 9>(d, rows, cols, act, ids, wts, out, n, topk, s);
        else down_launch<1, 0>(d, rows, cols, act, ids, wts, out, n, topk, s);
    } else if (d.fmt == 6) {
        if (cols == 1152) down_launch<6, 9>(d, rows, cols, act, ids, wts, out, n, topk, s);
        else down_launch<6, 0>(d, rows, cols, act, ids, wts, out, n, topk, s);
    } else {
        throw std::runtime_error("inkling2 experts: format");
    }
}

template <class F> void by_fmt(int fmt, F && f) {
    switch (fmt) {
        case 1: f(std::integral_constant<int, 1>{}); break;
        case 2: f(std::integral_constant<int, 2>{}); break;
        case 3: f(std::integral_constant<int, 3>{}); break;
        case 4: f(std::integral_constant<int, 4>{}); break;
        case 5: f(std::integral_constant<int, 5>{}); break;
        default: throw std::runtime_error("inkling2 expert_mma: format");
    }
}
// x / act: BF16, or for TQT (fmt >= 3) the rotated FP16 copies (same element size)
void expert_mma_gate_up(const ExpertMat & g, const ExpertMat & u, int I, int D, const __nv_bfloat16 * x, const int * ids, const int * groups,
                        __nv_bfloat16 * act, int A, int topk, float gc, float uc, cudaStream_t s) {
    const dim3 grid(I / 16, A);
    by_fmt(g.fmt, [&](auto F) { mma_gate_up_k<decltype(F)::value><<<grid, 32 * kMmaGuWarps, 0, s>>>(g, u, I, D, x, ids, groups, act, topk, gc, uc); });
}
void expert_mma_down(const ExpertMat & d, int D, int I, const __nv_bfloat16 * act, const int * ids, const int * groups, __nv_bfloat16 * yd, int A,
                     cudaStream_t s) {
    const dim3 grid(D / 16, A);
    by_fmt(d.fmt, [&](auto F) { mma_down_k<decltype(F)::value><<<grid, 32 * kMmaDnWarps, 0, s>>>(d, D, I, act, ids, groups, yd); });
}
void expert_mma(const ExpertMat & g, const ExpertMat & u, const ExpertMat & d, int I, int D, const __nv_bfloat16 * x, const int * ids, const float * wts,
                int * groups, __nv_bfloat16 * act, __nv_bfloat16 * yd, __nv_bfloat16 * out, int n, int topk, float gc, float uc, cudaStream_t s,
                __half * xh, __half * acth) {
    if (!expert_mma_ok(g, d, I, D) || n > kMaxMembers) throw std::runtime_error("inkling2 expert_mma: format / shape / block");
    const bool tqt = fmt_tqt(g.fmt);
    if (tqt && (!xh || !acth)) throw std::runtime_error("inkling2 expert_mma: TQT needs the rotated activation scratch");
    const int A = n * topk;
    const __nv_bfloat16 * xin = x, * ain = act;
    if (tqt) {  // TQT weights live in TQ4's rotated basis: the activations rotate per 128 (FP16)
        rotate_h(x, xh, D, n, s);
        xin = reinterpret_cast<const __nv_bfloat16 *>(xh);
        ain = reinterpret_cast<const __nv_bfloat16 *>(acth);
    }
    if (n == 1) {  // the same bits without the groups kernel, the yd round trip and the combine launch
        if (topk > 8) throw std::runtime_error("inkling2 expert_mma: topk > 8");
        expert_mma_gate_up(g, u, I, D, xin, ids, nullptr, act, A, topk, gc, uc, s);
        if (tqt) rotate_h(act, acth, I, A, s);
        by_fmt(d.fmt, [&](auto F) { mma_down_combine1_k<decltype(F)::value><<<D / 16, 32 * kMmaDnWarps * 8, 0, s>>>(d, D, I, ain, ids, wts, out, topk); });
        return;
    }
    expert_mma_groups(ids, A, groups, s);
    expert_mma_gate_up(g, u, I, D, xin, ids, groups, act, A, topk, gc, uc, s);
    if (tqt) rotate_h(act, acth, I, A, s);
    expert_mma_down(d, D, I, ain, ids, groups, yd, A, s);
    moe_combine(yd, wts, out, n, D, topk, s);
}
}  // namespace tqllm_cuda::inkling2
