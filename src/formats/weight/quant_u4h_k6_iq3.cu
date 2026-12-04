#include "quant_u4h_launch.cuh"  // split from quant.cu: dense u4h_launch for Q6_K (also stored tiled), IQ3_S, IQ3_XXS

namespace tqllm_cuda {
TQ_U4H_BOTH(7);
TQ_U4H_LAUNCH(float, 7, true);
TQ_U4H_LAUNCH(__nv_bfloat16, 7, true);
TQ_U4H_BOTH(4);
TQ_U4H_BOTH(5);
} // namespace tqllm_cuda
