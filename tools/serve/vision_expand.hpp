#pragma once
// Server-wide vision encoder state, host-RAM LRU embedding cache (sized from post-load RAM or --vision-cache-mb), and prompt image expansion.
#include "tqllm/model.hpp"
#include "image_cache_key.hpp"
#if TQLLM_WITH_CUDA || TQLLM_WITH_VISION
#include <src/vision/vision.hpp>
#include <src/vision/image_format.hpp>
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <vector>

namespace tqserve {

// Server-wide vision encoder (--mmproj); requests encode under the mutex (the encoder reuses its buffers).
struct Vision {
#if TQLLM_WITH_CUDA || TQLLM_WITH_VISION
    std::unique_ptr<tqllm::VisionEncoder> enc;
    cudaStream_t stream = nullptr;
#endif
    struct CachedImage {
        tqllm::ImageBytesDigest raw;  // SHA-256 + length of the decoded raw image bytes (#264)
        int nx = 0, ny = 0;
        uint64_t key = 0;
        uint64_t last_use = 0;
        std::vector<float> host_emb;
    };
    size_t max_cache_bytes = 0;  // sized after model load by vision_cache_budget_bytes() (0 = off)
    std::vector<CachedImage> cache;
    size_t cache_bytes = 0;
    uint64_t cache_tick = 0;
    std::mutex mu;
    uint32_t pad_id = 0;       // <|image_pad|> / <|patch|> / [IMG]
    uint32_t start_id = ~0u;   // optional <|image_start|>
    uint32_t end_id = ~0u;     // optional <|image_end|> / [IMG_END]
};
inline Vision *& vision() {
    static Vision * v = nullptr;
    return v;
}

// Image embeddings of one request: transient device memory released once attached to the engine (or on error/cancel).
struct PreparedImages {
    std::vector<tqllm::Model::PromptImage> spans;
    std::shared_ptr<void> mem;
};

// Releases any unreleased PreparedImages and refills deferred vision memory loans on scope exit.
struct PromptImagesGuard {
    tqllm::Model * model = nullptr;
    PreparedImages * images = nullptr;
    ~PromptImagesGuard() noexcept {
        if (!images || (images->spans.empty() && !images->mem)) return;
        *images = {};
        if (model) model->return_device_memory();
    }
};

// Copy prepared image embeddings into the engine and immediately release the transient device buffers
// (every CUDA engine copies synchronously inside set_prompt_images), then refill any deferred vision loans.
inline void attach_and_release_prompt_images(tqllm::Model & model, PreparedImages & images) {
    if (images.spans.empty() && !images.mem) return;
    PromptImagesGuard release{&model, &images};
    if (!images.spans.empty()) model.set_prompt_images(images.spans);
}

inline bool base64_decode(const std::string & in, size_t from, std::vector<uint8_t> & out) {
    auto val = [](char c) -> int {
        if (c >= 'A' && c <= 'Z') return c - 'A';
        if (c >= 'a' && c <= 'z') return c - 'a' + 26;
        if (c >= '0' && c <= '9') return c - '0' + 52;
        if (c == '+' || c == '-') return 62;
        if (c == '/' || c == '_') return 63;
        return -1;
    };
    uint32_t acc = 0;
    int bits = 0;
    for (size_t i = from; i < in.size(); ++i) {
        const char c = in[i];
        if (c == '=' || c == '\n' || c == '\r' || c == ' ') continue;
        const int v = val(c);
        if (v < 0) return false;
        acc = (acc << 6) | uint32_t(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(uint8_t(acc >> bits));
        }
    }
    return true;
}

// Each <|image_pad|> of the prompt becomes the image's nx * ny placeholders; embeddings land in `images`.
// room: the engine lends device memory for each encode (expert banks, given back once the images are encoded, also when
// one fails). Callers pass it only while no step runs: np 1 holds the generation lock, the scheduler (np > 1) prepares
// image requests on its engine thread. nullptr: the encode takes what is free.
inline std::string expand_image_urls(const std::vector<std::string> & urls, std::vector<uint32_t> & prompt,
                                     PreparedImages & images, tqllm::Model * room = nullptr) {
#if !(TQLLM_WITH_CUDA || TQLLM_WITH_VISION)
    (void) urls; (void) prompt; (void) images; (void) room;
    return "image input is not enabled in this build of tqserve";
#else
    auto * v = vision();
    if (!v || !v->enc) return "this server has no vision encoder (start tqserve with --mmproj)";
    std::vector<size_t> pads;
    for (size_t i = 0; i < prompt.size(); ++i)
        if (prompt[i] == v->pad_id) pads.push_back(i);
    if (pads.size() != urls.size()) return "image placeholders in the text do not match the images";
    struct Enc { int nx, ny; float * d; uint64_t key; };
    std::vector<Enc> enc;
    std::shared_ptr<void> committed_mem;
    {
        std::lock_guard<std::mutex> lock(v->mu);
        struct Lent {  // declared after the lock: the banks come back before another request may encode
            tqllm::Model * m;
            int n = 0;
            ~Lent() { if (n) m->return_device_memory(); }
        } lent{room};
        // Declared after `lent`: on any partial failure, earlier image allocations are freed BEFORE ~Lent() refills banks.
        auto owned = std::make_shared<std::vector<float *>>();
        owned->reserve(urls.size());
        std::shared_ptr<void> mem_guard(owned.get(), [owned](void *) {
            for (float * p : *owned) cudaFree(p);
        });
        for (const auto & url : urls) {
            const auto comma = url.find(',');
            if (url.rfind("data:", 0) != 0 || comma == std::string::npos || url.find(";base64") > comma)
                return "image_url must be a base64 data: URI";
            std::vector<uint8_t> bytes;
            if (!base64_decode(url, comma + 1, bytes))
                return "cannot decode image: the data: URI is not valid base64";

            const tqllm::ImageBytesDigest raw = tqllm::image_bytes_digest(bytes.data(), bytes.size());
            tqllm::VisionEncoder::MakeRoom make_room;
            if (room) {
                make_room = [&lent](size_t need, size_t extra) {
                    const size_t total = (extra > std::numeric_limits<size_t>::max() - need)
                        ? std::numeric_limits<size_t>::max() : (need + extra);
                    lent.n += lent.m->lend_device_memory(total);
                };
            }

            auto alloc_dev_emb = [&](size_t emb_bytes, std::string & err_out) -> float * {
                float * d = nullptr;
                cudaError_t err = cudaMalloc(&d, emb_bytes);
                if (err == cudaSuccess) return d;
                (void)cudaGetLastError();
                if (err == cudaErrorMemoryAllocation && make_room) {
                    make_room(emb_bytes, size_t(16) << 20);
                    err = cudaMalloc(&d, emb_bytes);
                    if (err == cudaSuccess) return d;
                    (void)cudaGetLastError();
                }
                err_out = (err == cudaErrorMemoryAllocation)
                    ? "out of device memory for image embeddings"
                    : (std::string("vision encoder failed: ") + cudaGetErrorString(err));
                return nullptr;
            };

            Vision::CachedImage * hit = nullptr;
            if (v->max_cache_bytes > 0) {
                for (auto & c : v->cache) {
                    if (c.raw == raw) {
                        hit = &c;
                        break;
                    }
                }
            }
            if (hit) {
                hit->last_use = ++v->cache_tick;
                const size_t emb_bytes = hit->host_emb.size() * sizeof(float);
                std::string alloc_err;
                float * d = alloc_dev_emb(emb_bytes, alloc_err);
                if (!d) return alloc_err;
                owned->push_back(d);
                if (cudaMemcpyAsync(d, hit->host_emb.data(), emb_bytes, cudaMemcpyHostToDevice, v->stream) != cudaSuccess ||
                    cudaStreamSynchronize(v->stream) != cudaSuccess) {
                    (void)cudaGetLastError();
                    return "vision encoder failed";
                }
                enc.push_back({hit->nx, hit->ny, d, hit->key});
                continue;
            }

            std::vector<uint8_t> rgb;
            int w = 0, h = 0, nx = 0, ny = 0;
            if (!tqllm::decode_image(bytes.data(), bytes.size(), rgb, w, h)) {
                // Name what the bytes are, so a WebP or HEIC says so instead of failing silently.
                const auto format = tqllm::sniff_image_format(bytes.data(), bytes.size());
                std::string why = std::string("cannot decode image (") + tqllm::image_format_name(format) + ")";
                if (format == tqllm::ImageFormat::webp || format == tqllm::ImageFormat::heic ||
                    format == tqllm::ImageFormat::avif)
                    why += ": this build reads PNG, JPEG, GIF, BMP and TGA; convert the picture first";
                return why;
            }
            const float * e = v->enc->encode(v->enc->preprocess(rgb.data(), w, h), nx, ny, make_room);
            const int embd = v->enc->embd();
            if (nx <= 0 || ny <= 0 || embd <= 0) return "vision encoder failed";
            const size_t max_sz = std::numeric_limits<size_t>::max();
            if (size_t(nx) > max_sz / size_t(ny)) return "out of device memory for image embeddings";
            const size_t grid = size_t(nx) * size_t(ny);
            if (grid > max_sz / (size_t(embd) * sizeof(float))) return "out of device memory for image embeddings";
            const size_t n = grid * size_t(embd);
            const size_t emb_bytes = n * sizeof(float);
            std::string alloc_err;
            float * d = alloc_dev_emb(emb_bytes, alloc_err);
            if (!d) return alloc_err;
            owned->push_back(d);
            if (!e || cudaMemcpyAsync(d, e, emb_bytes, cudaMemcpyDeviceToDevice, v->stream) != cudaSuccess ||
                cudaStreamSynchronize(v->stream) != cudaSuccess) {
                (void)cudaGetLastError();
                return "vision encoder failed";
            }
            const uint64_t key = tqllm::hash_image_rgb(w, h, nx, ny, rgb.data(), rgb.size());
            if (emb_bytes > 0 && emb_bytes <= v->max_cache_bytes) {
                try {
                    std::vector<float> host_emb(n);
                    const cudaError_t cp = cudaMemcpyAsync(host_emb.data(), d, emb_bytes, cudaMemcpyDeviceToHost, v->stream);
                    const cudaError_t sy = (cp == cudaSuccess) ? cudaStreamSynchronize(v->stream) : cp;
                    if (sy == cudaSuccess) {
                        while (!v->cache.empty() && v->cache_bytes > v->max_cache_bytes - emb_bytes) {
                            auto oldest = std::min_element(v->cache.begin(), v->cache.end(),
                                [](const Vision::CachedImage & a, const Vision::CachedImage & b) { return a.last_use < b.last_use; });
                            v->cache_bytes -= oldest->host_emb.size() * sizeof(float);
                            v->cache.erase(oldest);
                        }
                        v->cache.push_back({raw, nx, ny, key, ++v->cache_tick, std::move(host_emb)});
                        v->cache_bytes += emb_bytes;
                    } else {
                        (void)cudaGetLastError();
                        if (cudaPeekAtLastError() != cudaSuccess) return "vision encoder failed";
                    }
                } catch (const std::bad_alloc &) {
                    // Optional host-RAM cache: skip caching under host RAM pressure without failing the request.
                }
            }
            enc.push_back({nx, ny, d, key});
        }
        committed_mem = std::move(mem_guard);
    }
    images.mem = std::move(committed_mem);
    std::vector<uint32_t> out;
    out.reserve(prompt.size());
    size_t k = 0;
    for (size_t i = 0; i < prompt.size(); ++i) {
        if (k < pads.size() && i == pads[k]) {
            const auto & e = enc[k++];
            const bool has_start = (v->start_id != ~0u);
            const bool has_end = (v->end_id != ~0u);
            const bool already_has_start = has_start && i > 0 && prompt[i - 1] == v->start_id;
            const bool already_has_end = has_end && i + 1 < prompt.size() && prompt[i + 1] == v->end_id;
            if (has_start && !already_has_start) out.push_back(v->start_id);
            images.spans.push_back({uint32_t(out.size()), e.nx, e.ny, e.d, e.key});
            out.insert(out.end(), size_t(e.nx) * size_t(e.ny), v->pad_id);
            if (has_end && !already_has_end) out.push_back(v->end_id);
        } else {
            out.push_back(prompt[i]);
        }
    }
    prompt = std::move(out);
    return {};
#endif
}

}  // namespace tqserve
