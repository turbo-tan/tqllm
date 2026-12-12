#include "quant_u4h_launch.cuh"  // split from quant.cu: dense u4h_launch for u4h, Q4_K, Q3_K, Q5_K (also stored tiled)

namespace tqllm_cuda {
TQ_U4H_BOTH(0);
TQ_U4H_BOTH(1);
TQ_U4H_BOTH(2);
TQ_U4H_BOTH(6);
TQ_U4H_BOTH(19);
TQ_U4H_LAUNCH(float, 19, true);
TQ_U4H_LAUNCH(__nv_bfloat16, 19, true);
TQ_U4H_LAUNCH(float, 6, true);
TQ_U4H_LAUNCH(__nv_bfloat16, 6, true);
} // namespace tqllm_cuda
