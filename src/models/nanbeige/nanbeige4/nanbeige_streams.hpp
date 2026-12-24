#pragma once
// Which stream a matrix product of the Nanbeige step runs on.
#include <cuda_runtime.h>

namespace tqllm {

// A captured decode step forks k, v and up onto side streams. Only a product that a format's own matvec kernel computes can go
// there: it reads the shared input and writes its own output. cuBLAS runs on the one stream it was set to, and the FP16 and
// dequantized paths go through buffers all products share, so their conversions must stay on that stream too. On a side stream
// they had no order against the cuBLAS call between them.
inline cudaStream_t nanbeige_product_stream(bool own_kernel, cudaStream_t blas_stream, cudaStream_t side) {
    return own_kernel && side ? side : blas_stream;
}

}  // namespace tqllm
