#pragma once
#include "weights.hpp"
#include "safetensors.hpp"
#include "hf_folder.hpp"
#include <mlx/mlx.h>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace tqllm::mlx_backend {

inline std::vector<uint32_t> qwen4_read_draft_vocab(const std::string& path, int vocab_size) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("qwen4 MLX: cannot open draft vocab " + path);
    std::string magic;
    size_t v = 0, k = 0;
    in >> magic >> v >> k;
    if (!in || magic != "llama-mtp-vocab-v1" || k == 0)
        throw std::runtime_error("qwen4 MLX: invalid draft vocab header in " + path);
    if (vocab_size > 0 && v > size_t(vocab_size))
        throw std::runtime_error("qwen4 MLX: draft vocab size exceeds model vocabulary");
    std::vector<uint32_t> ids(k);
    for (size_t i = 0; i < k; ++i) {
        uint64_t id = 0;
        in >> id;
        if (!in || (vocab_size > 0 && id >= uint64_t(vocab_size)))
            throw std::runtime_error("qwen4 MLX: draft vocab token id out of range in " + path);
        ids[i] = uint32_t(id);
    }
    return ids;
}

inline std::optional<Qwen4Matrix> qwen4_slice_rows(const Qwen4Matrix& src, const mlx::core::array& row_ids) {
    namespace mx = mlx::core;
    if (!src.gguf) {
        if (src.weight.size() <= 1) return std::nullopt;
        auto w = mx::take(src.weight, row_ids, 0);
        std::optional<mx::array> s, b;
        if (src.scales) s = mx::take(*src.scales, row_ids, 0);
        if (src.biases) b = mx::take(*src.biases, row_ids, 0);
        return Qwen4Matrix{std::move(w), std::move(s), std::move(b), src.group, src.bits, src.mode, std::nullopt, std::nullopt};
    }
    std::optional<Matrix> gm;
    std::visit([&](const auto& v) {
        using T = std::decay_t<decltype(v)>;
        if constexpr (std::is_same_v<T, mx::array>) {
            gm = Matrix(mx::take(v, row_ids, 0));
        } else if constexpr (std::is_same_v<T, Q6Weights>) {
            gm = Matrix(Q6Weights{mx::take(v.blocks, row_ids, 0)});
        } else if constexpr (std::is_same_v<T, Q8Weights>) {
            gm = Matrix(Q8Weights{mx::take(v.blocks, row_ids, 0)});
        } else if constexpr (std::is_same_v<T, KQuantWeights>) {
            gm = Matrix(KQuantWeights{mx::take(v.blocks, row_ids, 0), v.type});
        } else if constexpr (std::is_same_v<T, AffineWeights>) {
            gm = Matrix(AffineWeights{mx::take(v.blocks, row_ids, 0), mx::take(v.scales, row_ids, 0),
                                      mx::take(v.biases, row_ids, 0), v.group, v.bits, v.rotated});
        } else if constexpr (std::is_same_v<T, Tq4Weights>) {
            gm = Matrix(Tq4Weights{mx::take(v.codes, row_ids, 0), mx::take(v.scales, row_ids, 0), v.integer_levels});
        }
    }, *src.gguf);
    if (!gm) return std::nullopt;
    return Qwen4Matrix{mx::array(0.0f), std::nullopt, std::nullopt, 0, 0, "", std::move(gm), std::nullopt};
}

// Zero-copy contiguous prefix [0, count) of lm_head: shares the underlying NAX/weight buffers (0 extra weight bytes).
inline std::optional<Qwen4Matrix> qwen4_slice_prefix(const Qwen4Matrix& src, int count) {
    namespace mx = mlx::core;
    if (count <= 0) return std::nullopt;
    auto sl0 = [](const mx::array& a, int n) -> mx::array {
        if (a.ndim() < 1 || a.shape(0) < n) return a;
        mx::Shape lo(a.ndim(), 0), hi = a.shape();
        hi[0] = n;
        return mx::slice(a, lo, hi);
    };
    if (src.nax && count % 128 == 0 && count <= src.nax->rows) {
        const auto& n = *src.nax;
        const int nb = count / 32, full_nb = n.rows / 32;
        auto sl_nax = [&](const mx::array& a) -> mx::array {
            return (a.ndim() >= 2 && a.shape(0) == full_nb) ? sl0(a, nb) : a;
        };
        NaxAffine pn{sl_nax(n.words), sl_nax(n.high), sl_nax(n.scales), sl_nax(n.biases),
                     count, n.columns, n.bits, n.group, n.tq4, n.q6, n.mxfp4, n.split};
        return Qwen4Matrix{mx::array(0.0f), std::nullopt, std::nullopt,
                           src.group, src.bits, src.mode, std::nullopt, std::move(pn)};
    }
    if (!src.gguf && src.weight.size() > 1 && count <= src.weight.shape(0)) {
        auto w = sl0(src.weight, count);
        std::optional<mx::array> s, b;
        if (src.scales) s = sl0(*src.scales, count);
        if (src.biases) b = sl0(*src.biases, count);
        return Qwen4Matrix{std::move(w), std::move(s), std::move(b),
                           src.group, src.bits, src.mode, std::nullopt, std::nullopt};
    }
    return qwen4_slice_rows(src, mx::arange(0, count, mx::uint32));
}

inline void qwen4_eval_matrix(Qwen4Matrix& m) {
    namespace mx = mlx::core;
    if (m.weight.size() > 1) mx::eval(m.weight);
    if (m.scales) mx::eval(*m.scales);
    if (m.biases) mx::eval(*m.biases);
    if (m.nax) mx::eval(m.nax->words, m.nax->high, m.nax->scales, m.nax->biases);
    if (m.gguf) {
        std::visit([](const auto& v) {
            using T = std::decay_t<decltype(v)>;
            if constexpr (std::is_same_v<T, mx::array>) mx::eval(v);
            else if constexpr (std::is_same_v<T, Tq4Weights>) mx::eval(v.codes, v.scales);
            else if constexpr (std::is_same_v<T, AffineWeights>) mx::eval(v.blocks, v.scales, v.biases);
            else if constexpr (std::is_same_v<T, KQuantWeights> || std::is_same_v<T, Q8Weights> || std::is_same_v<T, Q6Weights>)
                mx::eval(v.blocks);
        }, *m.gguf);
    }
}

inline Qwen4Matrix qwen4_concat_cols(const Qwen4Matrix& a, const Qwen4Matrix& b) {
    namespace mx = mlx::core;
    if (a.gguf || b.gguf) throw std::runtime_error("qwen4 MLX: qwen4_concat_cols requires MLX/BF16 matrices");
    if (a.bits == b.bits && a.group == b.group && a.mode == b.mode) {
        auto w = mx::concatenate({a.weight, b.weight}, 1);
        std::optional<mx::array> s, bi;
        if (a.scales && b.scales) s = mx::concatenate({*a.scales, *b.scales}, 1);
        if (a.biases && b.biases) bi = mx::concatenate({*a.biases, *b.biases}, 1);
        return Qwen4Matrix{std::move(w), std::move(s), std::move(bi), a.group, a.bits, a.mode, std::nullopt, std::nullopt};
    }
    auto da = a.bits == 0 ? mx::astype(a.weight, mx::bfloat16)
                          : mx::astype(mx::dequantize(a.weight, *a.scales, a.biases, a.group, a.bits, a.mode), mx::bfloat16);
    auto db = b.bits == 0 ? mx::astype(b.weight, mx::bfloat16)
                          : mx::astype(mx::dequantize(b.weight, *b.scales, b.biases, b.group, b.bits, b.mode), mx::bfloat16);
    return Qwen4Matrix{mx::concatenate({da, db}, 1), std::nullopt, std::nullopt, 0, 0, "", std::nullopt, std::nullopt};
}

inline mlx::core::array read_st_tensor(const SafeTensor& t) {
    namespace mx = mlx::core;
    mx::Shape shape;
    for (auto d : t.shape) {
        if (!d || d > uint64_t(std::numeric_limits<int>::max()))
            throw std::runtime_error("qwen4 MLX: oversized tensor shape");
        shape.push_back(int(d));
    }
    if (t.bytes > uint64_t(std::numeric_limits<int>::max()))
        throw std::runtime_error("qwen4 MLX: tensor exceeds 2 GB");
    auto bytes = safetensors_read(t);
    mx::array raw(reinterpret_cast<const uint8_t*>(bytes.data()), {int(bytes.size())}, mx::uint8);
    if (t.dtype == "U32") return mx::reshape(mx::view(raw, mx::uint32), shape);
    if (t.dtype == "U8" || t.dtype == "F8_E4M3" || t.dtype == "F8_E4M3FN") return mx::reshape(raw, shape);
    if (t.dtype == "BF16") return mx::reshape(mx::view(raw, mx::bfloat16), shape);
    if (t.dtype == "F16") return mx::reshape(mx::view(raw, mx::float16), shape);
    if (t.dtype == "F32") return mx::reshape(mx::view(raw, mx::float32), shape);
    if (t.dtype == "I64") return mx::reshape(mx::view(raw, mx::int64), shape);
    if (t.dtype == "I32") return mx::reshape(mx::view(raw, mx::int32), shape);
    throw std::runtime_error("qwen4 MLX: unsupported safetensors dtype " + t.dtype);
}

inline std::vector<uint64_t> read_i64_vec(const SafeTensor& t) {
    if (t.dtype != "I64") throw std::runtime_error("qwen4 MLX: expected I64 array");
    const auto bytes = safetensors_read(t);
    std::vector<uint64_t> out(bytes.size() / 8);
    for (size_t i = 0; i < out.size(); ++i) {
        int64_t v = 0;
        std::memcpy(&v, bytes.data() + 8 * i, 8);
        if (v < 0) throw std::runtime_error("qwen4 MLX: negative PLE metadata entry");
        out[i] = uint64_t(v);
    }
    return out;
}

inline std::vector<uint64_t> gguf_u64_arr(const GgufFile& f, const std::string& key) {
    const auto it = f.kv.find(key);
    if (it == f.kv.end()) throw std::runtime_error("qwen4 MLX: missing GGUF key " + key);
    std::vector<uint64_t> out;
    out.reserve(it->second.arr.size());
    for (double x : it->second.arr) out.push_back(uint64_t(x));
    return out;
}

struct QuantSpec {
    int bits = 4;
    int group = 32;
    std::string mode = "mxfp4";
};

inline QuantSpec quant_spec_for(const Json* qroot, const std::string& module, const SafeTensor& w) {
    QuantSpec s;
    if (w.dtype != "U32") {
        s.bits = 0;
        s.group = 0;
        s.mode.clear();
        return s;
    }
    auto apply = [&](const Json* obj) {
        if (!obj || obj->kind != Json::Object) return;
        if (const auto* b = obj->get("bits")) s.bits = int(b->num);
        if (const auto* g = obj->get("group_size")) s.group = int(g->num);
        if (const auto* m = obj->get("mode")) s.mode = m->str;
    };
    apply(qroot);
    if (qroot) apply(qroot->get(module.c_str()));
    return s;
}

inline mlx::core::array st_read(const std::map<std::string, SafeTensor>& index, const std::string& name) {
    auto it = index.find(name);
    if (it == index.end()) throw std::runtime_error("qwen4 MLX: missing tensor " + name);
    auto a = read_st_tensor(it->second);
    mlx::core::eval(a);
    return a;
}

inline Qwen4Matrix st_mat(const std::map<std::string, SafeTensor>& index, const Json* qroot, const std::string& module) {
    namespace mx = mlx::core;
    const auto it = index.find(module + ".weight");
    if (it == index.end()) throw std::runtime_error("qwen4 MLX: missing matrix " + module + ".weight");
    const QuantSpec qs = quant_spec_for(qroot, module, it->second);
    auto w = read_st_tensor(it->second);
    if (qs.bits == 0) {
        mx::eval(w);
        return Qwen4Matrix{std::move(w), std::nullopt, std::nullopt, 0, 0, "", std::nullopt, std::nullopt};
    }
    auto s = st_read(index, module + ".scales");
    std::optional<mx::array> b;
    if (index.count(module + ".biases")) b = st_read(index, module + ".biases");
    mx::eval(w, s);
    if (b) mx::eval(*b);
    return Qwen4Matrix{std::move(w), std::move(s), std::move(b), qs.group, qs.bits, qs.mode, std::nullopt, std::nullopt};
}

inline mlx::core::array st_vec(const std::map<std::string, SafeTensor>& index, const std::string& name) {
    auto a = mlx::core::astype(st_read(index, name), mlx::core::float32);
    mlx::core::eval(a);
    return a;
}

inline mlx::core::array st_norm(const std::map<std::string, SafeTensor>& index, const std::string& name) {
    auto a = mlx::core::add(st_vec(index, name), mlx::core::array(1.0f));
    mlx::core::eval(a);
    return a;
}

inline mlx::core::array st_conv(const std::map<std::string, SafeTensor>& index, const std::string& name, int width, int k) {
    namespace mx = mlx::core;
    auto a = st_vec(index, name);
    if (a.ndim() == 3) {
        if ((a.shape(1) == 1 || a.shape(2) == 1) && a.shape(0) == width) a = mx::reshape(a, {width, k});
        else if (a.shape(0) == 1) a = mx::transpose(mx::reshape(a, {k, width}));
    } else if (a.ndim() == 2 && a.shape(0) == k && a.shape(1) == width) {
        a = mx::transpose(a);
    }
    if (a.shape() != mx::Shape{width, k})
        throw std::runtime_error("qwen4 MLX: unexpected conv1d shape for " + name);
    mx::eval(a);
    return a;
}

}  // namespace tqllm::mlx_backend
