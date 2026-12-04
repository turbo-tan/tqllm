// Prefill inputs: the normalised / rotated FP16 input of a matrix product.
#include "qwen35_engine.hpp"

namespace tqllm {
namespace qwen35_detail {

void Qwen35Engine::nrot_h(const bf16 * x, const float * w, const float * partial, __half * xh, int k, int n) {
    switch (basis_) {
        case Basis::Tq4Rot128: tqllm_cuda::tq4_norm_rotate_h(x, w, partial, cfg.eps, xh, k, n, stream); break;
        case Basis::Tq3Rot32: tqllm_cuda::norm_rotate_h(x, w, partial, cfg.eps, xh, k, n, stream); break;
        case Basis::Plain: tqllm_cuda::norm_h(x, w, partial, cfg.eps, xh, k, n, stream); break;
    }
}

void Qwen35Engine::prep_input(Basis b, const bf16 * x, __half * xh, int k, int n) {
    switch (b) {
        case Basis::Tq4Rot128: tqllm_cuda::tq4_rotate_h(x, xh, k, n, stream); break;
        case Basis::Tq3Rot32: tqllm_cuda::tq3_rotate_h(x, xh, k, n, stream); break;
        case Basis::Plain: tqllm_cuda::bf16_to_h(x, xh, int64_t(n) * k, stream); break;
    }
}

}  // namespace qwen35_detail
}  // namespace tqllm
