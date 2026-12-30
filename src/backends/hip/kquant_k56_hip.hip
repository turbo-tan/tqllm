// Native AMD ROCm/HIP wave32 K5 (Q5_K) and K6 (Q6_K) dense matvec / dequant instantiations.
#include "kquant_hip.cuh"

TQLLM_HIP_INSTANTIATE_KQUANT_DENSE(KqFmt::K5)
TQLLM_HIP_INSTANTIATE_KQUANT_DENSE(KqFmt::K6)
