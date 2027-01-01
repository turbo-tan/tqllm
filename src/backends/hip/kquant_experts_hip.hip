// Native AMD ROCm/HIP wave32 routed-expert K4 (Q4_K), K5 (Q5_K), and K6 (Q6_K) kernel instantiations.
#include "kquant_experts_hip.cuh"

TQLLM_HIP_INSTANTIATE_KQUANT_EXPERTS(KqFmt::K4)
TQLLM_HIP_INSTANTIATE_KQUANT_EXPERTS(KqFmt::K5)
TQLLM_HIP_INSTANTIATE_KQUANT_EXPERTS(KqFmt::K6)
