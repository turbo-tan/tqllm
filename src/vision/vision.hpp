#pragma once
// Vision encoder for mmproj GGUFs (llama.cpp clip format). Supported: projector qwen3vl_merger (Qwen3-VL ViT + 2x2
// patch merger, as Qwen3.5 / 3.8). Preprocessing and math follow llama.cpp tools/mtmd.
#include <cuda_runtime.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace tqllm {

// Resized, padded, normalised input: CHW FP32, w and h multiples of patch * merge.
struct VisionImage {
    int w = 0, h = 0;
    std::vector<float> chw;
};

class VisionEncoder {
public:
    static std::unique_ptr<VisionEncoder> load(const std::string & mmproj, cudaStream_t stream);
    virtual ~VisionEncoder() = default;
    virtual int embd() const = 0;  // output width (the text model's hidden size)
    virtual int align() const = 0;  // patch * merge: input pixels per output token along each axis
    // Placeholder special token emitted by the model's chat template (single token ID in the tokenizer).
    virtual const char * pad_token() const { return "<|image_pad|>"; }
    // Optional wrapper tokens inserted around the expanded pad_token() run when not already present
    // (e.g. "<|image_start|>"/"<|image_end|>" for Muse, or trailing "[IMG_END]" for llama.cpp Pixtral mmproj).
    virtual const char * image_start_token() const { return nullptr; }
    virtual const char * image_end_token() const { return nullptr; }
    virtual int min_tokens() const { return 0; }
    virtual int max_tokens() const { return 0; }
    // token budget per image (llama.cpp image_min_tokens / image_max_tokens; <= 0 keeps the current/model default)
    virtual void set_token_limits(int min_tokens, int max_tokens) = 0;
    virtual VisionImage preprocess(const uint8_t * rgb, int w, int h) const = 0;
    // device bytes encode() needs free for this image (vision_plan.hpp: its buffers, output copies, a margin)
    virtual size_t encode_bytes(const VisionImage &) const = 0;
    virtual size_t largest_encode_bytes() const { return 0; }  // of an image of max_tokens(); 0: not known
    // embeddings [nx * ny][embd()] FP32 on the device, row-major over the nx x ny output grid; valid until the next call.
    // The per-image buffers are freed before it returns, also when it throws (out of memory included).
    // make_room(need, extra): called with encode_bytes() before the buffers are allocated (extra 0), and once more with
    // extra headroom after a failed allocation, before the single retry.
    using MakeRoom = std::function<void(size_t need_bytes, size_t extra_headroom)>;
    virtual const float * encode(const VisionImage &, int & nx, int & ny, const MakeRoom & make_room = {}) = 0;
};

// JPEG / PNG / BMP / GIF (first frame) / ... -> RGB8; false if the bytes are not an image
bool decode_image(const void * data, size_t bytes, std::vector<uint8_t> & rgb, int & w, int & h);

// True when `path` is a NemoChonk HF checkpoint directory containing embedded Pixtral vision weights.
bool has_nemochonk_embedded_vision(const std::string & path);

// True when `path` is a Muse-Glimmer-1.5 HF checkpoint directory containing embedded vision weights.
bool has_muse_embedded_vision(const std::string & path);

}  // namespace tqllm
