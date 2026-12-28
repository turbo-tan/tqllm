#pragma once
// Minimal GGUF v3 reader: metadata (scalars and arrays) and tensor directory.
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace tqllm {

// Numeric GGUF type ids follow ggml exactly. Keep entries in id order so a new format is easy to
// add and to diff. TQLLM-only formats start at 300, clear of ggml's ids.
enum GgmlType : uint32_t {
    GGML_F32 = 0, GGML_F16 = 1, GGML_Q4_0 = 2, GGML_Q4_1 = 3, GGML_Q8_0 = 8,
    GGML_Q5_0 = 6, GGML_Q5_1 = 7,  // vision projectors (Q5_K-MIX mmproj files mix Q5_0 into the ViT)
    GGML_Q2_K = 10,      // MoE expert tensors (GLM-5.3-Flash ffn_down_exps)
    GGML_Q3_K = 11,
    GGML_Q4_K = 12,
    GGML_Q5_K = 13,
    GGML_Q6_K = 14,
    GGML_IQ2_XXS = 16,
    GGML_IQ2_XS = 17,
    GGML_IQ3_XXS = 18,
    GGML_IQ1_S = 19,
    GGML_IQ4_NL = 20,
    GGML_IQ3_S = 21,
    GGML_IQ2_S = 22,     // MoE expert tensors (GLM-5.3-Flash ffn_gate_exps / ffn_up_exps)
    GGML_IQ4_XS = 23,
    GGML_IQ1_M = 29,
    GGML_BF16 = 30,
    GGML_MXFP4 = 39,     // ggml MXFP4 per 32: 1 B E8M0 scale, 16 B of E2M1 nibbles (low = 0..15, high = 16..31)
    GGML_NVFP4 = 40,     // ggml NVFP4 per 64: 4 UE4M3 scales (one per 16), 32 B of E2M1 (low nibble = j, high = j + 8)
    GGML_F8_E4M3 = 43,   // upstream ggml FP8 E4M3 (1 B / elem); unsloth GGUFs reuse 43 for block-32 MXFP8 (resolved on open)
    GGML_TQ3_4S = 46,
    GGML_MXFP8_BLK = 67, // block-interleaved OCP MXFP8 (unsloth / ggml fork): 1 B E8M0 scale + 32 B E4M3 per 32 weights
    GGML_TQ4 = 300, GGML_TQ3 = 301,  // TQLLM-only ids
    GGML_TQMLX_TILED3 = 310, GGML_TQMLX_TILED4 = 311, GGML_TQMLX_MMA8_3 = 312, GGML_TQMLX_MMA8_4 = 313,  // tq_mlx kernel-ready layouts
    GGML_NAX_A4_G128 = 314, GGML_NAX_A6_G64 = 315, GGML_AFF8_G64 = 316, GGML_NAX_A4_G64 = 317,  // affine, M5 matrix-unit lane order (8-bit: row-major)
    GGML_GSQ_Q2_0 = 302,  // explicit GSQ-RCO dialect: external id42, not fork Q1_0
    GGML_I8 = 24,         // the group of each expert (GgufRateGroups), 1 elem / 1 B
    GGML_I16 = 25,        // EXL3 trellis words, 1 elem / 2 B
    GGML_NVFP4G = 323,    // NVFP4 (modelopt) per 128 weights: F32 global (weight_scale_2), 8 E4M3 group scales, 64 B E2M1 (low = even)
    GGML_FP8T = 324,      // FP8 E4M3 per 128 weights: the matrix's F32 scale (modelopt weight_scale), then 128 E4M3 bytes
    GGML_FQ4 = 325,       // Fractional Q4 per 256 weights: FP16 scale, FP16 offset, 128 B packed uint4 (low = even col)
    GGML_MXFP8 = 321,     // OCP MXFP8: per row cols E4M3, then the row's cols / 32 E8M0 scales (32 weights in 33 B)
    GGML_X3 = 320,        // X3 (EXL3 mul1 trellis): X3Record row groups of trellis / suh / svh (303 / 304 are TQ4S / TQ3S)
    GGML_TQV12 = 305,     // TQV-12 (rotated 4-D vector codebook, 66 B per 128, docs/reference/formats.md); valid only with the
                          // key tqllm.tqv.codebook = "tqv12-v1" (gguf_open_shard)
    // TQT (tail-biting bitshift-trellis code c2, 66 B per 128, docs/reference/formats.md): file type 306, only together with
    // the key tqllm.tqt.code = "tqt-c2-v1" (gguf_open_shard refuses 306 without it and any other code tag).
    GGML_TQT = 306,
    // TQT2 (the 2-bit trellis code tqt2-c1-v1, 34 B per 128: FP16 scale + 32 stream bytes, tools/convert/inkling2/tqt2.py): file type 307,
    // only together with the key tqllm.tqt2.code = "tqt2-c1-v1"; read by the Inkling expert loader.
    GGML_TQT2 = 307,
    // TQT3 (the 3-bit trellis code tqt3-c1-v1, 50 B per 128: FP16 scale + 48 stream bytes, tools/convert/inkling2/tqt3.py): file type 308,
    // only together with the key tqllm.tqt3.code = "tqt3-c1-v1"; read by the Inkling expert loader.
    GGML_TQT3 = 308,
    // FNT-k (k = 4..7 stream bits per weight pair; tail-biting bitshift trellis, 16-bit window, code c2, 128-block
    // Hadamard basis, one FP16 scale per 640 weights; docs/reference/formats.md "FNT"): 640 weights = FP16 scale + 5 x k * 8
    // stream bytes. Only together with the key tqllm.fnt.code = "fnt-c2w16-v1".
    GGML_FNT4 = 330, GGML_FNT5 = 331, GGML_FNT6 = 332, GGML_FNT7 = 333,
    // FNT-kX: the same streams and scales in a basis that also mixes the 5 blocks of each 640-group (5-point Hartley
    // transform after the 128-block Hadamard; docs/reference/formats.md "FNT"), same code tag
    GGML_FNT4X = 338, GGML_FNT5X = 339, GGML_FNT6X = 340, GGML_FNT7X = 341,
    // FNT-k with 512-weight groups (Qwen4 MoE rows of 2048 / 512): FP16 scale + 4 x k * 8 stream bytes per 512 weights,
    // the same code, basis and tag; no group-mixed variant. k = 8 (4 bits per weight, 64-byte streams) exists only with
    // 512-weight groups: type 342 (334-337 were taken by k = 4..7 in 2.0.0, 338-341 by FNT-kX)
    GGML_FNT4G512 = 334, GGML_FNT5G512 = 335, GGML_FNT6G512 = 336, GGML_FNT7G512 = 337, GGML_FNT8G512 = 342,
    // k = 2 and 3 (1.0 and 1.5 bits per weight): the same code, window, basis and tag, 512- and 640-weight groups
    GGML_FNT2G512 = 343, GGML_FNT3G512 = 344, GGML_FNT2 = 345, GGML_FNT3 = 346,
    // k = 2 .. 8 with 768-weight groups (NemoChonk's up matrices have rows of 768): FP16 scale + 6 x k * 8 stream bytes per
    // 768 weights, the same code, basis and tag; no group-mixed variant
    GGML_FNT2G768 = 380, GGML_FNT3G768 = 381, GGML_FNT4G768 = 382, GGML_FNT5G768 = 383,
    GGML_FNT6G768 = 384, GGML_FNT7G768 = 385, GGML_FNT8G768 = 386,
    // engine-internal, never in a file: expert slots that carry their own rate (fnt_slots.hpp), 512- and 768-weight groups
    GGML_FNT_SLOTS = 1023, GGML_FNT_SLOTS768 = 1024,
    // FITQ 1.0 weight formats (350 for expert banks, 351-358 for dense matrices, 359-360 for row tables).
    GGML_FITQ_EXPS = 350,
    GGML_FITQ_T2 = 351, GGML_FITQ_T2P5 = 352, GGML_FITQ_T3 = 353, GGML_FITQ_T3P5 = 354,
    GGML_FITQ_T4 = 355, GGML_FITQ_T5 = 356, GGML_FITQ_T6 = 357, GGML_FITQ_PLAIN8 = 358,
    GGML_FITQ_INT8ROW = 359, GGML_FITQ_PACKEDROW = 360,
    // FITQ 2.0 weight formats (361 for expert banks, 362-377 for dense matrices: input-major packed fq0p5..fq6
    // and row-major plain8, F32 s_row, Block-128 A8).
    GGML_FITQ2_EXPS = 361,
    GGML_FITQ2_FQ3P5 = 362, GGML_FITQ2_FQ5 = 363, GGML_FITQ2_FQ6 = 364,
    GGML_FITQ2_PLAIN8 = 365,
    GGML_FITQ2_FQ0P5 = 366, GGML_FITQ2_FQ0P75 = 367, GGML_FITQ2_FQ1 = 368,
    GGML_FITQ2_FQ1P25 = 369, GGML_FITQ2_FQ1P5 = 370, GGML_FITQ2_FQ1P75 = 371,
    GGML_FITQ2_FQ2 = 372, GGML_FITQ2_FQ2P5 = 373, GGML_FITQ2_FQ3 = 374,
    GGML_FITQ2_FQ4 = 375, GGML_FITQ2_FQ4P5 = 376, GGML_FITQ2_FQ5P5 = 377,
};
inline bool gguf_is_fitq2(uint32_t t) { return t >= GGML_FITQ2_EXPS && t <= GGML_FITQ2_FQ5P5; }
inline bool gguf_is_fitq2_dense(uint32_t t) { return t >= GGML_FITQ2_FQ3P5 && t <= GGML_FITQ2_FQ5P5; }
inline bool gguf_is_fitq_internal(uint32_t t) { return t >= GGML_FITQ_EXPS && t <= GGML_FITQ2_FQ5P5; }
inline bool gguf_fnt_mix(uint32_t t) { return t >= GGML_FNT4X && t <= GGML_FNT7X; }
inline bool gguf_fnt_g512(uint32_t t) { return (t >= GGML_FNT4G512 && t <= GGML_FNT7G512) || (t >= GGML_FNT8G512 && t <= GGML_FNT3G512); }
inline bool gguf_fnt_g768(uint32_t t) { return t >= GGML_FNT2G768 && t <= GGML_FNT8G768; }
inline bool gguf_is_fnt(uint32_t t) { return (t >= GGML_FNT4 && t <= GGML_FNT3) || gguf_fnt_g768(t); }  // 330 .. 346, 380 .. 386
inline int gguf_fnt_kb(uint32_t t) {  // stream bits per weight pair
    if (t == GGML_FNT8G512) return 8;
    if (gguf_fnt_g768(t)) return 2 + int(t - GGML_FNT2G768);
    if (t >= GGML_FNT2G512) return 2 + int(t - GGML_FNT2G512) % 2;
    return 4 + int(t - GGML_FNT4) % 4;  // 330-333, 334-337, 338-341
}
inline int gguf_fnt_group(uint32_t t) { return gguf_fnt_g768(t) ? 768 : gguf_fnt_g512(t) ? 512 : 640; }  // weights per FP16 scale
// trellis-coded types (FNT, TQT, TQT2, TQT3): no fast CPU decoder (the CPU expert pool leaves them on the GPU)
inline bool gguf_is_trellis(uint32_t t) { return gguf_is_fnt(t) || t == GGML_TQT || t == GGML_TQT2 || t == GGML_TQT3; }


struct GgufRateGroups;
struct GgufTensor {
    uint32_t type = 0;
    std::vector<uint64_t> ne;  // ne[0] is the contiguous (column) dimension
    uint64_t offset = 0;       // absolute file offset
    std::string file;          // shard holding the bytes (split GGUFs); empty = GgufFile::path
    uint64_t bytes = 0;
    uint64_t type_header_offset = 0; // original type field, for explicit dialect reader adapters
    // Virtual tensors (the PAW adapter's GGML_X3 view): the payload is `header` followed by every part's bytes,
    // which may live at unrelated file offsets; read() concatenates exactly that. Empty for an ordinary tensor.
    std::vector<char> header;
    std::vector<GgufTensor> parts;  // each part: its own header (if any), then `bytes` at `offset` of its file
    std::function<std::vector<char>()> make;  // a tensor built on read (EXL3 folders: norms 1 + w, MXFP8 -> BF16)
    // Hugging Face folders whose tensors are built on read, where reading the whole tensor would cost too much:
    // one slice of the last dimension (an expert of a routed bank), rows dequantised to F32 (a per-layer token
    // embedding read 16 rows a token), and one read of the stored bytes so the page cache holds them (bytes read).
    std::function<std::vector<char>(uint64_t)> make_slice;
    // Direct zero-copy slice body read into caller buffer: writes runtime slot layout for single-plane formats
    // without aux (e.g. X3 trellis+suh+svh, FITQ 2.0 slots) or raw GGML slice bytes for split formats (GGML_MXFP4),
    // optionally dropping OS page-cache pages after reading.
    std::function<void(uint64_t, char *, size_t, bool)> read_slice_body;
    // Optional multi-part parallel slice reader: writes disjoint byte range for sub-part `part` of `parts`
    // directly into the full slice buffer `dst` (e.g. FITQ 2.0 O_DIRECT stream striping across NVMe readers).
    std::function<void(uint64_t, int, int, char *, size_t, bool)> read_slice_part;
    // Optional fused dual-projection parallel slice reader (e.g. FITQ 2.0 fused gate_up.streams):
    // reads disjoint sub-part `part` of `parts` once from disk and scatters into `(dst0, dst0_bytes)` and `(dst1, dst1_bytes)`.
    std::function<void(uint64_t, int, int, char *, size_t, char *, size_t, bool)> read_pair_slice_part;
    // Optional parallel row-range slice reader: writes raw GGML bytes for rows [row0, row0 + nrows) of slice `e`
    // into `dst` (size `dst_bytes`), optionally bypassing/dropping OS page cache (e.g. HF MXFP4 multi-part reads).
    std::function<void(uint64_t e, uint64_t row0, uint64_t nrows, char * dst, size_t dst_bytes, bool drop_pages)> read_slice_rows;
    // Optional monotonic physical disk sort keys per expert slice (enables sequential prefill sweeps).
    std::shared_ptr<const std::vector<uint64_t>> slice_disk_order;
    bool uniform_slices = false;  // true when every slice has identical layout/codec (e.g. uniform X3 mul1 stack)
    // Slices of one shape that differ in stored width (an EXL3 stack mixing bit widths): read_slice_body writes each into
    // a padded slot of slot_bytes (x3_record.hpp), and slice_layouts names each slice's layout (X3: trellis words / 8).
    // `bytes` stays the stored size. 0 / null: every slice is its own size.
    uint64_t slot_bytes = 0;
    std::shared_ptr<const std::vector<uint8_t>> slice_layouts;
    std::function<void(const std::vector<uint64_t> &, float *)> gather;
    // Optional thread-safe raw compressed row gather (packed `gather_raw_type` rows whose byte stride matches
    // `gguf_block_layout(gather_raw_type, ...)`, e.g. GGML_MXFP8 = cols E4M3 + cols/32 E8M0) so bounded host row
    // caches can store compact rows (~3.5-4x higher capacity) without FP32 expansion. When populated, `gather`
    // must also be populated and `gather_raw_type != 0` (0 = unset / GGML_F32).
    std::function<void(const std::vector<uint64_t> &, uint8_t *)> gather_raw;
    uint32_t gather_raw_type = 0;
    std::function<size_t(int)> warm;
    std::function<void()> release;  // drop the stored ranges behind a built tensor
    // An expert stack whose experts are stored at different rates: null for every other tensor. ne[2] then counts all
    // experts, while type / offset / bytes describe group 0 only: address experts with gguf_expert_slice.
    std::shared_ptr<const GgufRateGroups> rate_groups;
    bool built() const { return make || make_slice || gather || gather_raw || !parts.empty() || !header.empty(); }
};
// Rate groups of an expert stack `<name>` (docs/reference/formats.md "Rate groups"): group 0 is the tensor `<name>`,
// group g > 0 the tensor `<name>.g`, each an ordinary stack [cols, rows, experts of the group] of one type, widest first.
// The I8 tensor `<name>.group` names the group of every expert; experts of one group are stored in ascending id order.
struct GgufRateGroups {
    static constexpr size_t kMax = 3;
    std::vector<GgufTensor> parts;
    std::vector<uint8_t> group;    // by expert id
    std::vector<uint32_t> index;   // by expert id: its place in parts[group]
};
// A 2-D matrix: rank 2, or a higher rank whose extra dims are all 1 (some writers pad every tensor to 4 dims, e.g. the
// ISTA-DASLab GSQ-RCO DFlash-2 drafters: fc.weight (33280, 6656, 1, 1)).
inline bool gguf_is_matrix(const GgufTensor & t) {
    if (t.ne.size() < 2) return false;
    for (size_t i = 2; i < t.ne.size(); ++i) if (t.ne[i] != 1) return false;
    return true;
}

// Block layout of a quantised GGUF type: `elems` weights per block, `bytes` per block.
// Returns false for types this reader cannot size. Single source of truth for every byte-count
// computation in the loader (tensor_bytes and the MoE expert slicer both use it) so a block
// size can never disagree between the two.
bool gguf_block_layout(uint32_t type, uint64_t & elems, uint64_t & bytes);
// a plugin format's block (include/tqllm/plugin.h ABI 2): elems values in bytes bytes; built-in types cannot be redefined
void register_tensor_type(uint32_t type, uint64_t elems, uint64_t bytes);

// One expert slice of a 3-D MoE expert tensor [cols, rows, n_experts].
//
// MoE checkpoints store every expert of a projection in ONE tensor with the expert index as
// ne[2] (GLM-5.3-Flash: ffn_gate_exps [4096,2048,288], 774 MB). Routing picks ~8 of 288
// experts per token, so a loader must be able to address one expert's bytes without reading or
// uploading all of them.
//
// Returns a tensor descriptor whose offset/bytes cover exactly expert `idx`, and whose ne is
// reduced to the 2-D [cols, rows] matrix that expert holds. Throws on any inconsistency rather
// than returning something plausible: a wrong slice silently reads a neighbouring expert's
// weights and still produces fluent text.
GgufTensor gguf_expert_slice(const GgufTensor & t, uint64_t idx, const std::string & name);

// The stored type of expert `idx`: its group's type for a stack with rate groups, else t.type.
uint32_t gguf_expert_type(const GgufTensor & t, uint64_t idx);

// Number of experts in a tensor, or 0 if it is not a 3-D expert tensor.
uint64_t gguf_expert_count(const GgufTensor & t);

// Human-readable shape "[d0,d1,...]" for error messages. Kept next to the reader so loaders and
// validators report a tensor's declared dims identically instead of each hand-rolling the format.
std::string gguf_shape_string(const GgufTensor & t);

struct GgufValue {
    std::string str;
    double num = 0;
    std::vector<double> arr;     // numeric arrays
    std::vector<int64_t> iarr;   // exact signed 64-bit integer arrays (GGUF type 11)
    std::vector<uint64_t> uarr;  // exact unsigned 64-bit integer arrays (GGUF type 10)
    std::vector<std::string> strs;  // string arrays
    bool number = true;             // false: the file holds a text or an array under the key, an empty one too
};

// The engines multiply sizes of a file as int (heads x head size, routed experts x width): refuses factors whose product
// does not fit one. `what` names the numbers in the message.
void check_int_product(const std::string & what, std::initializer_list<int64_t> factors);
constexpr int kMostLayers = 65536, kMostExperts = 65536;  // of any model: tables are sized by these before a tensor is read

struct GgufFile {
    std::string path;
    std::map<std::string, GgufValue> kv;
    std::map<std::string, GgufTensor> tensors;
    uint64_t n_kv = 0, kv_end = 0, alignment = 32;  // kv_end: byte offset just after the metadata block

    double num(const std::string & key) const;
    double num(const std::string & key, double fallback) const;
    uint64_t count(const std::string & key, uint64_t fallback, uint64_t most = uint64_t(1) << 53) const;  // a whole number from 0 to `most`
    int whole(const std::string & key, int least = 0) const;     // a size or count that must be there: a whole number from `least` up to INT_MAX
    int whole_or(const std::string & key, int fallback, int least = 0) const;  // the same, `fallback` when the key is absent
    // a token id; -1, also as an unsigned 4294967295, is how files say that there is none, and is no token of a vocabulary
    uint32_t token_id(const std::string & key, uint32_t fallback) const;
    uint32_t token_in(const std::string & key, uint64_t vocab) const;  // a token id that must be there and be one of `vocab` tokens
    double real(const std::string & key) const;  // num() that refuses a text, an array, NaN and infinity under the key
    // String KV (e.g. general.architecture). Throws when the key is absent or is not a string;
    // `has` lets a caller branch on presence instead of catching.
    std::string str(const std::string & key) const;
    bool has(const std::string & key) const;
    std::vector<char> read(const GgufTensor & t) const;
};

// Metadata: the header's key/values only, no tensor table (readers that never touch weights, e.g. the tokenizer and the
// architecture probe: they then open any tensor type, such as RCO's type 42, #225). gguf_open in Metadata reads the first shard.
enum class GgufDialect { Native, GsqRco, Metadata };
// Opens a GGUF. A split GGUF (`split.count` > 1, files `<prefix>-00001-of-0000N.gguf`) opens as one file from any of
// its shards: metadata from the first shard, tensors from all of them (each tensor's `file` names its shard).
// general.architecture of a GGUF file (its first shard's header only) or of a Hugging Face checkpoint folder; "" if none.
std::string gguf_architecture(const std::string & path);
GgufFile gguf_open(const std::string & path, GgufDialect dialect = GgufDialect::Native);
// Ordered shard paths for a single or split GGUF (checks canonical -NNNNN-of-NNNNN.gguf then sibling / ngram/*.gguf).
std::vector<std::string> gguf_split_paths(const std::string & path, GgufDialect dialect = GgufDialect::Native);
// One file only, split or not (its own tensors and metadata): for callers that map each shard themselves.
GgufFile gguf_open_shard(const std::string & path, GgufDialect dialect = GgufDialect::Native);
uint64_t gguf_tensor_bytes(uint32_t type, const std::vector<uint64_t> & ne, const std::string & name);

} // namespace tqllm
