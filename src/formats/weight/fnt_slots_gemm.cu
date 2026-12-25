// Prefill kernels over expert slots that carry their own rate (see fnt_slots.cu).
#include "fnt_kernels.cuh"

namespace tqllm_cuda {
void trellis_run_slots_grouped(const TrellisCall & k) { fntk::run_slots_grouped<4>(k); }
}  // namespace tqllm_cuda
