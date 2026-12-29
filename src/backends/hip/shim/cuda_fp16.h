#pragma once
// Isolated BEFORE PRIVATE CUDA FP16 header alias for AMD ROCm/HIP targets.
#ifndef __HIP_PLATFORM_AMD__
#define __HIP_PLATFORM_AMD__ 1
#endif

#include <hip/hip_fp16.h>
