// split from inkling2_kernels.cu (build parallelism): the deduplicated few-token expert paths (NVF4 / MXFP8 / BF16 and TQT)
#define INKLING2_TEMPLATES_ONLY
#include "inkling2_kernels.cuh"
#include "inkling2_kernels_dev.cuh"

#include <stdexcept>

namespace tqllm_cuda::inkling2 {
void expert_dedup(const ExpertMat & g, const ExpertMat & u, const ExpertMat & d, int I, int D, const __nv_bfloat16 * x, const int * ids, const float * wts,
                  int * groups, __nv_bfloat16 * act, __nv_bfloat16 * yd, __nv_bfloat16 * out, int n, int topk, float gc, float uc, cudaStream_t s) {
    const int A = n * topk;
    if (fmt_tqt(g.fmt)) throw std::runtime_error("inkling2 expert_dedup: TQT experts take the per-assignment kernels");
    if (A > kMaxAssign || n > kMaxMembers || g.fmt != d.fmt) throw std::runtime_error("inkling2 expert_dedup: block too wide");
    expert_mma_groups(ids, A, groups, s);  // the dedup_groups_k launch (inkling2_kernels.cu)
    if (g.fmt == 2 && D == 72 * 32 && I == 36 * 32) {  // Inkling-2-Mini's shapes: the one-token kernels' arithmetic, weights read once per group
        constexpr int RG = 1, RD = 1;  // rows per warp: the member accumulators stay within ~100 registers (2 blocks / SM)
        dedup_gate_up_nvf4_k<72, RG><<<dim3((I + 8 * RG - 1) / (8 * RG), A), 256, 0, s>>>(g, u, I, D, x, ids, groups, act, topk, gc, uc);
        dedup_down_nvf4_k<36, RD><<<dim3((D + 8 * RD - 1) / (8 * RD), A), 256, 0, s>>>(d, D, I, act, ids, groups, yd);
    } else if (g.fmt == 2) {
        dedup_gate_up_k<2><<<dim3((I + 7) / 8, A), 256, 0, s>>>(g, u, I, D, x, ids, groups, act, topk, gc, uc);
        dedup_down_k<2><<<dim3((D + 7) / 8, A), 256, 0, s>>>(d, D, I, act, ids, groups, yd);
    } else if (g.fmt == 6) {
        dedup_gate_up_k<6><<<dim3((I + 7) / 8, A), 256, 0, s>>>(g, u, I, D, x, ids, groups, act, topk, gc, uc);
        dedup_down_k<6><<<dim3((D + 7) / 8, A), 256, 0, s>>>(d, D, I, act, ids, groups, yd);
    } else if (g.fmt == 1) {
        dedup_gate_up_k<1><<<dim3((I + 7) / 8, A), 256, 0, s>>>(g, u, I, D, x, ids, groups, act, topk, gc, uc);
        dedup_down_k<1><<<dim3((D + 7) / 8, A), 256, 0, s>>>(d, D, I, act, ids, groups, yd);
    } else {
        throw std::runtime_error("inkling2 expert_dedup: format");
    }
    moe_combine(yd, wts, out, n, D, topk, s);
}

void expert_dedup_tqt(const ExpertMat & g, const ExpertMat & u, const ExpertMat & d, int I, int D, const __half * xh, const int * ids, const float * wts,
                      int * groups, __nv_bfloat16 * act, __half * acth, __nv_bfloat16 * yd, __nv_bfloat16 * out, int n, int topk, float gc, float uc,
                      cudaStream_t s) {
    const int A = n * topk;
    if (!fmt_tqt(g.fmt) || g.fmt != u.fmt) throw std::runtime_error("inkling2 expert_dedup_tqt: format");
    if (A > kMaxAssign || n > kMaxMembers) throw std::runtime_error("inkling2 expert_dedup_tqt: block too wide");
    if (D % 128 || I % 128) throw std::runtime_error("inkling2 expert_dedup_tqt: cols % 128");
    expert_mma_groups(ids, A, groups, s);  // the dedup_groups_k launch (inkling2_kernels.cu)
    const dim3 gg((I + 7) / 8, A);
    if (g.fmt == 5) dedup_gate_up_tqt_k<5><<<gg, 256, 0, s>>>(g, u, I, D, xh, ids, groups, act, topk, gc, uc);
    else if (g.fmt == 4) dedup_gate_up_tqt_k<4><<<gg, 256, 0, s>>>(g, u, I, D, xh, ids, groups, act, topk, gc, uc);
    else dedup_gate_up_tqt_k<3><<<gg, 256, 0, s>>>(g, u, I, D, xh, ids, groups, act, topk, gc, uc);
    rotate_h(act, acth, I, A, s);
    const dim3 gd((D + 7) / 8, A);
    if (d.fmt == 5) dedup_down_tqt_k<5><<<gd, 256, 0, s>>>(d, D, I, acth, ids, groups, yd);
    else if (d.fmt == 4) dedup_down_tqt_k<4><<<gd, 256, 0, s>>>(d, D, I, acth, ids, groups, yd);
    else if (d.fmt == 3) dedup_down_tqt_k<3><<<gd, 256, 0, s>>>(d, D, I, acth, ids, groups, yd);
    else throw std::runtime_error("inkling2 expert_dedup_tqt: down format");
    moe_combine(yd, wts, out, n, D, topk, s);
}
}  // namespace tqllm_cuda::inkling2
