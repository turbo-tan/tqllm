#include "kv_tq3_attn.cuh"  // split from kv_tq3.cu: attention with Tcq3 keys, every V codec

namespace tqllm_cuda {
TQ_KV_K(kvc::Tcq3);
}  // namespace tqllm_cuda
