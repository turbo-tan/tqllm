#include "tuning.hpp"
#include "weights.hpp"
#include <cstring>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace tqllm::mlx_backend {
namespace mx = mlx::core;
namespace {
mx::Shape checked_shape(const GgufTensor& tensor) {
    if (tensor.ne.empty()) throw std::invalid_argument("empty GGUF tensor dimensions");
    mx::Shape shape;
    for (auto it = tensor.ne.rbegin(); it != tensor.ne.rend(); ++it) {
        if (*it == 0 || *it > uint64_t(std::numeric_limits<int>::max()))
            throw std::invalid_argument("GGUF tensor dimension exceeds MLX shape range");
        shape.push_back(int(*it));
    }
    return shape;
}
uint64_t elements(const mx::Shape& shape) {
    uint64_t n = 1;
    for (int d : shape) {
        if (n > std::numeric_limits<uint64_t>::max() / uint64_t(d))
            throw std::invalid_argument("GGUF tensor element count overflow");
        n *= uint64_t(d);
    }
    return n;
}
}
mx::array load_plain_tensor(const GgufTensor& tensor, std::span<const uint8_t> payload) {
    auto shape = checked_shape(tensor);
    const auto n = elements(shape);
    const uint64_t width = tensor.type == GGML_F32 ? 4 : 2;
    if (n > std::numeric_limits<uint64_t>::max() / width || payload.size() != n * width)
        throw std::invalid_argument("plain tensor payload length mismatch");
    if (tensor.type == GGML_F32) {
        std::vector<float> data(static_cast<size_t>(n));
        std::memcpy(data.data(), payload.data(), payload.size());
        return mx::array(data.data(), shape);
    }
    if (tensor.type != GGML_F16 && tensor.type != GGML_BF16)
        throw std::invalid_argument("unsupported plain tensor type");
    std::vector<uint16_t> data(static_cast<size_t>(n));
    std::memcpy(data.data(), payload.data(), payload.size());
    return mx::view(mx::array(data.data(), shape, mx::uint16),
                    tensor.type == GGML_F16 ? mx::float16 : mx::bfloat16);
}
Matrix load_matrix(const GgufTensor& tensor, std::span<const uint8_t> payload) {
    auto shape = checked_shape(tensor);
    // llama.cpp writes one-row projections (Qwen4 ffn_gate_inp_shexp) as 1-D vectors: a [1, n] matrix
    if (shape.size() == 1 && (tensor.type == GGML_F32 || tensor.type == GGML_F16 || tensor.type == GGML_BF16))
        return mx::reshape(load_plain_tensor(tensor, payload), {1, shape[0]});
    if (shape.size() != 2) throw std::invalid_argument("linear weights must be a matrix");
    switch (tensor.type) {
        case GGML_F32: case GGML_F16: case GGML_BF16: return load_plain_tensor(tensor, payload);
        case GGML_TQ3: return load_tq3_blocks(payload, shape[0], shape[1]);
        case GGML_TQ4: return load_tq4_blocks(payload, shape[0], shape[1]);
        case GGML_Q6_K: return load_q6_blocks(payload, shape[0], shape[1]);
        case GGML_Q8_0: return load_q8_blocks(payload, shape[0], shape[1]);
        case GGML_Q2_K: case GGML_Q3_K: case GGML_Q4_K: case GGML_Q5_K: case GGML_IQ3_S: case GGML_IQ4_XS: case GGML_IQ4_NL:
            return load_kquant_blocks(payload, tensor.type, shape[0], shape[1]);
        default: throw std::invalid_argument("unsupported MLX linear weight type " + std::to_string(tensor.type));
    }
}
Matrix load_matrix(const GgufFile& file, const std::string& name) {
    const auto& tensor = file.tensors.at(name);
    auto payload = file.read(tensor);
    return load_matrix(tensor, {reinterpret_cast<const uint8_t*>(payload.data()), payload.size()});
}
mx::array linear(const Matrix& weights, const mx::array& in) {
    // FP16 / BF16 rows (callers written for the matrix-unit kernels, which take them; M1-M4 route those here: #38)
    const auto input = in.dtype() == mx::float16 || in.dtype() == mx::bfloat16 ? mx::astype(in, mx::float32) : in;
    if (input.ndim() != 2 || input.dtype() != mx::float32 || input.shape(0) <= 0)
        throw std::invalid_argument("linear input must be a nonempty FP32 matrix");
    return std::visit([&](const auto& w) -> mx::array {
        using T = std::decay_t<decltype(w)>;
        if constexpr (std::is_same_v<T, mx::array>) {
            if (w.ndim() != 2 || w.shape(1) != input.shape(1))
                throw std::invalid_argument("incompatible dense linear dimensions");
            return mx::matmul(input, mx::transpose(mx::astype(w, mx::float32)));
        } else if constexpr (std::is_same_v<T, Tq3Weights>) {
            return tq3_matmul(w, tq4_rotate(input));
        } else if constexpr (std::is_same_v<T, Tq4Weights>) {
            const int cols=matmul_columns(input.shape(0));
            return tq4_matmul(w, tq4_rotate(input),1,cols,matmul_simds());
        } else if constexpr (std::is_same_v<T, Q6Weights>) {
            return q6_matmul(w, input);
        } else if constexpr (std::is_same_v<T, KQuantWeights>) {
            return kquant_matmul(w, input);
        } else if constexpr (std::is_same_v<T, AffineWeights>) {
            if (w.blocks.ndim() != 2 || w.blocks.shape(1) * 32 / w.bits != input.shape(1))
                throw std::invalid_argument("incompatible affine linear dimensions");
            return mx::astype(mx::quantized_matmul(mx::astype(w.rotated ? tq4_rotate(input) : input, mx::float16), w.blocks, w.scales, w.biases, true, w.group,
                                                   w.bits, "affine"), mx::float32);
        } else {
            return q8_matmul(w, input);
        }
    }, weights);
}
mx::array basis_input(const Matrix& weights, const mx::array& input, bool tq4_basis) {
    return tq4_basis && std::holds_alternative<mx::array>(weights) ? tq4_rotate(input) : input;
}
mx::array linear(const Matrix& weights, const mx::array& input, bool tq4_basis) {
    return linear(weights, basis_input(weights, input, tq4_basis));
}
}
