// Decode kernels over expert slots that carry their own rate (fnt_slots.hpp): the kernels of fnt_kernels.cuh with the code
// chosen per expert, so one launch serves the experts of every rate; each expert's numbers are those of its own rate's
// kernel (tests/fnt_slots.cu).
#include "fnt_kernels.cuh"

namespace tqllm_cuda {
void trellis_run_slots(const TrellisCall & k) {
    using C = fntk::FntAnyRate;
    switch (k.op) {
        case TrellisOp::MatvecBf16: fntk::launch_mma<C, 0, __nv_bfloat16, false>(k); break;
        case TrellisOp::MatvecBf16Pair: fntk::launch_mma2<C, 0, false>(k); break;
        case TrellisOp::Dedup: fntk::launch_mma<C, 1, __nv_bfloat16, false>(k); break;
        case TrellisOp::DedupPair: fntk::launch_mma2<C, 1, false>(k); break;
        case TrellisOp::MatvecBf16PairSwiglu:
            if (tqllm::has_mma_m16n8()) throw std::runtime_error("trellis: MatvecBf16PairSwiglu is Volta-only");
            volta_trellis::launch_mv2_swiglu<C, false>(fntk::bank_of<C>(k), fntk::bank_of<C>(k, true), k.x, static_cast<__half *>(k.y),
                                                         k.rows, k.cols, k.experts, k.ids, int(k.gy) / k.topk, k.topk, k.s); break;
        case TrellisOp::Grouped:
        case TrellisOp::GroupedGateUp: trellis_run_slots_grouped(k); break;
        default: throw std::invalid_argument("FNT expert slots: no kernel for this call");
    }
}
}  // namespace tqllm_cuda
