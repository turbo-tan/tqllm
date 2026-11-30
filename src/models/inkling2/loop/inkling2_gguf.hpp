#pragma once
// llama.cpp's Inkling-2-Mini GGUF (general.architecture inkling2_loop: convert_hf_to_gguf.py, then llama-quantize; the
// community files: ggml-org, unsloth, bartowski, fine-tunes) as the engine's inkling2-loop view, the names and layouts
// hf_map_inkling2_loop gives the checkpoint folder. CPU only: the CUDA engine adapts the file before it uploads anything.
//
// Experts, per layer:
//   NVFP4 (ggml type 40, + the per-expert F32 .scale)   -> GGML_NVFP4G records, the same E2M1 codes and E4M3 scales (lossless)
//   Q8_0 (the checkpoint's MXFP8 layers in every file)   -> GGML_Q8_0 as stored (the engine's Q8 rows kernels, fmt 6)
//   any other type the host can dequantise (Q4_K, Q5_0, IQ4_XS, BF16, ...) -> NVFP4G requantised at load (lossy: not
//   id-exact against llama.cpp; inkling2_gguf_adapt reports it)
// Dense matrices stay BF16 / Q8_0 as stored (the engine reads Q8_0 into BF16); every other type is dequantised and rounded
// to BF16 at load. Gates / clips / loop controls / the router become BF16 (the folder's own type).
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace tqllm {

struct GgufFile;

// true for llama.cpp's architecture name (underscore; the engine's own view is "inkling2-loop")
bool inkling2_gguf_is(const GgufFile & f);
// rewrite f in place into the inkling2-loop view; returns one line per lossy conversion (empty: every tensor as stored
// or repacked bit for bit). Throws, naming the tensor and its type, on what the engine cannot consume.
enum class InklingExpertLayout { engine_records, gguf_rows };
std::vector<std::string> inkling2_gguf_adapt(GgufFile & f, InklingExpertLayout layout = InklingExpertLayout::engine_records);

// ---- pure helpers (tests/inkling2_gguf.cpp) ----
// one row of ggml NVFP4 (cols / 64 blocks of 36 B: 4 UE4M3 scales, 32 B of E2M1; byte j of group g = values 16 g + j
// (low nibble) and 16 g + j + 8 (high)) -> the row's cols / 128 NVFP4G records (F32 global, 8 E4M3 scales, 64 B of E2M1,
// low nibble = even value). Scale bytes keep 7 bits; 0x7F (ggml: zero) becomes 0.
void inkling2_nvfp4_row_to_nvfp4g(const uint8_t * src, float global, uint8_t * dst, size_t cols);
// F32 row -> NVFP4G records with one global per row (amax / (6 x 448)) and the nearest E4M3 scale per 16 (best of the
// neighbouring scale codes by squared error), codes rounded to the nearest E2M1 value
void inkling2_f32_row_to_nvfp4g(const float * src, uint8_t * dst, size_t cols);
// the converter stored a full layer's static K / V taps as flip(0).T of static_w [4][C]: back from [C][4] (tap 3 = the
// current token) to [4][C] (row 0 = the current token)
void inkling2_unflip_static_taps(const float * gguf_ck, float * static_kc, size_t channels, size_t taps);

}  // namespace tqllm
