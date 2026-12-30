#pragma once
// Isolated BEFORE PRIVATE CUDA math constants header alias for AMD ROCm/HIP targets.
#ifndef CUDART_INF_F
#define CUDART_INF_F __builtin_huge_valf()
#endif
