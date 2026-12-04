#pragma once
#include <cuda_runtime.h>
#include <cstdint>

namespace tqllm_cuda {
// tqSense readouts: for column c of logits [cols][ld] (FP32, `vocab` valid entries), out[k] = logits[c][ids[k]] - lse(c)
// for k in [off[c], off[c + 1]), the log-softmax over the full vocabulary (max and sum of exp in double, as the host
// logprobs path). ids / off / out are device arrays; one block per column.
void readout_logprobs(const float * logits, size_t ld, int vocab, int cols, const uint32_t * ids, const int * off, double * out,
                      cudaStream_t s);
}
