// Native AMD ROCm/HIP wave32 routed-expert IQ4N (IQ4_XS) and IQ4L (IQ4_NL) kernel instantiations.
#include "kquant_experts_hip.cuh"

TQLLM_HIP_INSTANTIATE_KQUANT_EXPERTS(KqFmt::Iq4n)
TQLLM_HIP_INSTANTIATE_KQUANT_EXPERTS(KqFmt::Iq4l)
