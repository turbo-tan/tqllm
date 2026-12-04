#include "tq4_matvec.cuh"  // split from tq4_b4_bf16.cu: TQ4 matvec, __nv_bfloat16 output, 5-32 columns (build parallelism)

namespace tqllm_cuda {
TQ4_NCOL_HIGH(, __nv_bfloat16, 4);
}  // namespace tqllm_cuda
