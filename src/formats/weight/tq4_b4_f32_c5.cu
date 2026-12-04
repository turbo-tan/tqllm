#include "tq4_matvec.cuh"  // split from tq4_b4_f32.cu: TQ4 matvec, float output, 5-32 columns (build parallelism)

namespace tqllm_cuda {
TQ4_NCOL_HIGH(, float, 4);
}  // namespace tqllm_cuda
