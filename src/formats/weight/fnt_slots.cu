// Decode kernels over expert slots that carry their own rate (fnt_slots.hpp): the kernels of fnt_kernels.cuh with the code
// chosen per expert, so one launch serves the experts of every rate; each expert's numbers are those of its own rate's
// kernel (tests/fnt_slots.cu). 512-weight groups; 768: fnt_slots_g768.cu.
#include "fnt_kernels.cuh"

namespace tqllm_cuda {
void trellis_run_slots(const TrellisCall & k) {
    if (k.op == TrellisOp::Grouped || k.op == TrellisOp::GroupedGateUp) trellis_run_slots_grouped(k);
    else fntk::run_slots<4>(k);
}
}  // namespace tqllm_cuda
