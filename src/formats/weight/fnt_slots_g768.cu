// Kernels over expert slots that carry their own rate (see fnt_slots.cu) with 768-weight groups
#include "fnt_kernels.cuh"

namespace tqllm_cuda {
void trellis_run_slots768(const TrellisCall & k) {
    if (k.op == TrellisOp::Grouped || k.op == TrellisOp::GroupedGateUp) fntk::run_slots_grouped<6>(k);
    else fntk::run_slots<6>(k);
}
}  // namespace tqllm_cuda
