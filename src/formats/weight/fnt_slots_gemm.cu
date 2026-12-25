// Prefill kernels over expert slots that carry their own rate (see fnt_slots.cu).
#include "fnt_kernels.cuh"

namespace tqllm_cuda {
void trellis_run_slots_grouped(const TrellisCall & k) {
    if (k.op == TrellisOp::GroupedGateUp) fntk::launch_grouped_gateup<fntk::FntAnyRate, false>(k);
    else fntk::launch_grouped<fntk::FntAnyRate, false>(k);
}
}  // namespace tqllm_cuda
