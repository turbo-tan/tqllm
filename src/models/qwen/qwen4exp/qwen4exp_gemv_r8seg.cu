#include "qwen4exp_gemv.cuh"  // split from qwen4exp.cu: the R = 8 segmented and down / inject launchers

#include <algorithm>
#include <stdexcept>

namespace tqllm_cuda {
TQ_GEMV_SEG_T(8, 1);
TQ_GEMV_SEG_T(8, 2);
TQ_GEMV_SEG_T(8, 3);
TQ_GEMV_SEG_T(8, 4);
TQ_GEMV_SEG_T(8, 5);
TQ_GEMV_SEG_T(8, 6);
TQ_GEMV_SEG_T(8, 7);
TQ_GEMV_SEG_T(8, 8);
TQ_GEMV_INJ(8);
}  // namespace tqllm_cuda
