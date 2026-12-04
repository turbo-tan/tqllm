#include "quant_u4h_launch.cuh"  // split from quant.cu: dense u4h_launch for UD type 12, IQ4_NL / IQ4_XS family (13, 14), i8h (15), 16

namespace tqllm_cuda {
TQ_U4H_BOTH(12);
TQ_U4H_BOTH(13);
TQ_U4H_BOTH(14);
TQ_U4H_BOTH(15);
TQ_U4H_BOTH(16);
} // namespace tqllm_cuda
