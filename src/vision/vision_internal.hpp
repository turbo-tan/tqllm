#pragma once
// Internal factory declarations and shared CUDA/host helpers for vision projector backends in src/vision/.
#include "dequant.hpp"
#include "gguf.hpp"
#include "vision.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace tqllm {

namespace vision_detail {

inline void ck(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("vision: ") + cudaGetErrorString(e));
}

inline void cb(cublasStatus_t s) {
    if (s != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("vision: cuBLAS error " + std::to_string(int(s)));
}

struct DeviceOutOfMemory : std::runtime_error {
    size_t requested = 0;
    size_t free_at_fail = 0;
    DeviceOutOfMemory(const std::string & msg, size_t req, size_t free_b)
        : std::runtime_error(msg), requested(req), free_at_fail(free_b) {}
};

struct Dev {
    void * p = nullptr;
    Dev() = default;
    explicit Dev(size_t bytes) {
        if (!bytes) return;
        const auto error = cudaMalloc(&p, bytes);
        if (error == cudaErrorMemoryAllocation) {
            size_t free_b = 0, total_b = 0;
            const auto info = cudaMemGetInfo(&free_b, &total_b);
            throw DeviceOutOfMemory(std::string("vision: ") + cudaGetErrorString(error) + " allocating " +
                                    std::to_string(bytes) + " bytes" +
                                    (info == cudaSuccess ? " (" + std::to_string(free_b) + " bytes free)" : ""),
                                    bytes, info == cudaSuccess ? free_b : 0u);
        }
        ck(error);
    }
    Dev(Dev && o) noexcept : p(std::exchange(o.p, nullptr)) {}
    Dev & operator=(Dev && o) noexcept {
        if (this != &o) {
            if (p) cudaFree(p);
            p = std::exchange(o.p, nullptr);
        }
        return *this;
    }
    Dev(const Dev &) = delete;
    Dev & operator=(const Dev &) = delete;
    ~Dev() noexcept {
        if (p) cudaFree(p);
    }
    template <class T> T * as() const { return static_cast<T *>(p); }
};

struct CublasHandle {
    cublasHandle_t h = nullptr;
    CublasHandle() = default;
    ~CublasHandle() noexcept {
        if (h) cublasDestroy(h);
    }
    CublasHandle(const CublasHandle &) = delete;
    CublasHandle & operator=(const CublasHandle &) = delete;
    operator cublasHandle_t() const noexcept { return h; }
};

inline Dev upload_f32(const std::vector<float> & v) {
    Dev d(v.size() * sizeof(float));
    if (!v.empty()) ck(cudaMemcpy(d.p, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice));
    return d;
}

inline uint16_t f32_to_bf16_bits(float v) {
    uint32_t u;
    std::memcpy(&u, &v, 4);
    if ((u & 0x7F800000u) == 0x7F800000u) return uint16_t((u >> 16) | ((u & 0xFFFFu) ? 0x40u : 0u));
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

inline float bf16_bits_to_f32(uint16_t b) {
    const uint32_t u = uint32_t(b) << 16;
    float out;
    std::memcpy(&out, &u, 4);
    return out;
}

// Internal linkage avoids ODR violations when calling CUDA's static host __float2half_rn / __half2float helpers.
static inline uint16_t f32_to_f16_bits(float f) {
    const __half h = __float2half_rn(f);
    uint16_t b;
    std::memcpy(&b, &h, 2);
    return b;
}

static inline float f16_bits_to_f32(uint16_t b) {
    __half_raw r;
    r.x = b;
    return __half2float(__half(r));
}

static inline std::vector<float> decode_f32_bytes(uint32_t type, const char * raw, size_t raw_bytes, size_t elems) {
    std::vector<float> out(elems);
    if (type == GGML_F32) {
        if (raw_bytes < elems * 4u) throw std::runtime_error("vision: short F32 tensor buffer");
        if (elems) std::memcpy(out.data(), raw, elems * 4u);
    } else if (type == GGML_BF16) {
        if (raw_bytes < elems * 2u) throw std::runtime_error("vision: short BF16 tensor buffer");
        for (size_t i = 0; i < elems; ++i) {
            uint16_t b = 0;
            std::memcpy(&b, raw + 2u * i, 2);
            out[i] = bf16_bits_to_f32(b);
        }
    } else if (type == GGML_F16) {
        if (raw_bytes < elems * 2u) throw std::runtime_error("vision: short F16 tensor buffer");
        for (size_t i = 0; i < elems; ++i) {
            uint16_t b = 0;
            std::memcpy(&b, raw + 2u * i, 2);
            out[i] = f16_bits_to_f32(b);
        }
    } else {
        uint64_t blk_elems = 0, blk_bytes = 0;
        if (!gguf_block_layout(type, blk_elems, blk_bytes) || blk_elems == 0 || blk_bytes == 0)
            throw std::runtime_error("vision: unsupported tensor type " + std::to_string(type));
        if (uint64_t(elems) % blk_elems != 0)
            throw std::runtime_error("vision: tensor element count not a multiple of block size");
        if (uint64_t(raw_bytes) / blk_bytes < uint64_t(elems) / blk_elems)
            throw std::runtime_error("vision: short quantized tensor buffer");
        if (elems) dequantize_host(type, raw, out.data(), int64_t(elems));
    }
    return out;
}

inline std::string slurp_file(const std::filesystem::path & p) {
    constexpr uint64_t kMaxJsonBytes = uint64_t(64) << 20;
    std::error_code ec;
    const auto sz = std::filesystem::file_size(p, ec);
    if (!ec && sz > kMaxJsonBytes) throw std::runtime_error("vision: config file too large: " + p.string());
    std::ifstream in(p, std::ios::binary);
    if (!in) throw std::runtime_error("vision: cannot read " + p.string());
    std::ostringstream ss;
    ss << in.rdbuf();
    if (in.bad()) throw std::runtime_error("vision: failed reading " + p.string());
    return ss.str();
}

inline uint32_t st_dtype_to_ggml(const std::string & dt, const std::string & name) {
    if (dt == "BF16") return GGML_BF16;
    if (dt == "F16") return GGML_F16;
    if (dt == "F32") return GGML_F32;
    throw std::runtime_error("vision: unsupported dtype '" + dt + "' for " + name);
}

struct TensorSlice {
    std::string name;
    std::string file;
    uint64_t offset = 0;
    uint64_t bytes = 0;
    uint32_t type = GGML_BF16;
    size_t elems = 0;
    std::vector<char> inline_raw;  // optional synthetic/in-memory GGUF payload
};

}  // namespace vision_detail

// Shared separable Pillow bicubic resampling (a = -0.5, 22-bit fixed-point weights, downscale antialiasing).
std::vector<uint8_t> vis_resize_pil_bicubic(const uint8_t * rgb, int in_w, int in_h, int out_w, int out_h);

std::unique_ptr<VisionEncoder> make_deepseek41_vision(const GgufFile & f, cudaStream_t stream);
std::unique_ptr<VisionEncoder> make_nemochonk_vision_hf(const std::string & dir, cudaStream_t stream);
std::unique_ptr<VisionEncoder> make_nemochonk_vision_gguf(const GgufFile & f, cudaStream_t stream);
std::unique_ptr<VisionEncoder> make_muse_vision_hf(const std::string & dir, cudaStream_t stream);
std::unique_ptr<VisionEncoder> make_muse_vision_gguf(const GgufFile & f, cudaStream_t stream);

}  // namespace tqllm
