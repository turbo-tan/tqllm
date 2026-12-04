#include "qwen4exp_gemv.cuh"  // split from qwen4exp.cu: the R = 4 block-per-row, bf16-input and down / inject launchers

#include <algorithm>
#include <stdexcept>

namespace tqllm_cuda {
TQ_GEMV_FEW_T(4, 1);
TQ_GEMV_FEW_T(4, 2);
TQ_GEMV_FEW_T(4, 3);
TQ_GEMV_FEW_T(4, 4);
TQ_GEMV_FEW_T(4, 5);
TQ_GEMV_FEW_T(4, 6);
TQ_GEMV_FEW_T(4, 7);
TQ_GEMV_FEW_T(4, 8);
TQ_GEMV_BX(4);
TQ_GEMV_INJ(4);
}  // namespace tqllm_cuda
