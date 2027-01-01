// Native AMD ROCm/HIP wave32 IQ4N (IQ4_XS) and IQ4L (IQ4_NL) dense matvec / dequant instantiations.
#include "kquant_hip.cuh"

TQLLM_HIP_INSTANTIATE_KQUANT_DENSE(KqFmt::Iq4n)
TQLLM_HIP_INSTANTIATE_KQUANT_DENSE(KqFmt::Iq4l)
