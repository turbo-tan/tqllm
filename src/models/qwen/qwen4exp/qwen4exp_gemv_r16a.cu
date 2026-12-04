#include "qwen4exp_gemv.cuh"  // split from qwen4exp.cu: the R = 16 row-block launchers for 1-3 tokens

#include <algorithm>
#include <stdexcept>

namespace tqllm_cuda {
TQ_GEMV_FEW_SEG_T(16, 1);
TQ_GEMV_FEW_SEG_T(16, 2);
TQ_GEMV_FEW_SEG_T(16, 3);
}  // namespace tqllm_cuda
