#include "qwen4exp_gemv.cuh"  // split from qwen4exp.cu: the R = 16 row-block launchers for 5-7 tokens

#include <algorithm>
#include <stdexcept>

namespace tqllm_cuda {
TQ_GEMV_FEW_SEG_T(16, 5);
TQ_GEMV_FEW_SEG_T(16, 6);
TQ_GEMV_FEW_SEG_T(16, 7);
}  // namespace tqllm_cuda
