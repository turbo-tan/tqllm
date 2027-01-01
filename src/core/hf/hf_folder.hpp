#pragma once
// Hugging Face checkpoint folders (config.json + safetensors shards) opened in place as a GgufFile in the engine's own
// tensor names, so tqserve --model FOLDER serves a checkpoint as published: no conversion, no second copy on disk.
//
// Three layers, so a new architecture or a new quantisation is one small addition:
//   HfFolder      the folder: config (text_config when the model is multimodal), the safetensors index, and the
//                 tensor builders below; it knows the storage encodings, not the models
//   builders      matrix() picks the encoding from the keys a module has (exl3 trellis / suh / svh -> GGML_X3 parts read
//                 from the shards; MXFP8 weight + weight_scale_inv -> BF16; BF16 / F16 / F32 weights as stored), stack()
//                 makes an expert bank, norm() a plain RMSNorm weight (plus_one for Gemma-style 1 + w)
//   HfArch        one row per architecture (hf_arch.cpp): the HF `architectures` name, the engine arch, and a map
//                 function in its own file (arch_<name>.cpp) that only names tensors and metadata keys
#include "gguf.hpp"
#include "safetensors.hpp"
#include "nlohmann/json.hpp"

#include <filesystem>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace tqllm {

namespace fitq {
class File;
struct V2Manifest;
struct V2Packed;
struct V2Plain8;
struct V2Int8Row;
struct V2PackedRow;
struct V2TableParts;
}

// blocks of `block` rows (or columns) after `offset` in a new order: block j of the result is the stored block order[j]
struct HfBlockOrder { std::vector<uint32_t> order; uint64_t block = 0, offset = 0; };

// A size, count or index of a config file as an integer; anything but a whole number from `least` to 2^24 is refused.
int hf_whole(double v, const std::string & key, int least = 0);
// The value of a config key that must be a JSON number: a string, null, true or a list is refused, not read as 0 or 1.
double hf_number(const Json & v, const std::string & key);
// Dimension i of a stored tensor; a tensor with fewer dimensions is refused.
uint64_t hf_dim(const SafeTensor & t, size_t i);

class HfFolder {
public:
    explicit HfFolder(const std::string & path, const fitq::File * fitq = nullptr);
    ~HfFolder();
    HfFolder(const HfFolder &) = delete;  // cfg_ points into root_
    HfFolder & operator=(const HfFolder &) = delete;
    const std::filesystem::path & dir() const { return dir_; }
    const Json & root() const { return root_; }
    const Json & config() const { return *cfg_; }  // text_config of a multimodal checkpoint, else the root
    std::string architecture() const;              // architectures[0]
    double num(const char * key) const;            // a number of config(); throws when missing or another kind
    int count(const char * key, int least = 0) const { return hf_whole(num(key), key, least); }  // a size or count of config()
    const Json * section(const char * key) const;  // an object of config(), or nullptr
    bool has(const std::string & tensor) const { return index_.count(tensor) != 0; }
    bool has_fitq2_packed(const std::string & module) const;
    bool has_fitq2_plain8(const std::string & module) const;
    bool has_fitq2_int8row(const std::string & module) const;
    bool has_fitq2_packedrow(const std::string & module) const;
    fitq::V2TableParts fitq2_packedrow_parts(const std::string & module) const;
    const SafeTensor & at(const std::string & tensor) const;

    // A matrix of `module` (the tensor names without .weight / .trellis), in the encoding it is stored in.
    GgufTensor matrix(const std::string & module) const;
    // The same with blocks of rows (or columns) in a new order (an exl3 matrix: blocks of 128 rows / columns, the Hadamard
    // blocks, so the reordered matrix is exact; a stored BF16 / F16 / F32 matrix: any block).
    GgufTensor matrix(const std::string & module, const HfBlockOrder & rows, const HfBlockOrder & cols) const;
    // Routed experts: one tensor [cols, rows, experts] with one part per module (every module the same shape;
    // when require_uniform is true, every expert must also share the same trellis width / byte size for uniform banks).
    // pad_mixed: experts that differ in trellis width are read into padded slots of one size (GgufTensor::slot_bytes).
    GgufTensor stack(const std::vector<std::string> & modules, bool require_uniform = false, bool pad_mixed = false) const;
    // FITQ 2.0 routed experts: uniform 64-byte aligned FitqMat slots [cols, rows, experts] with direct read_slice_body.
    // Supports mixed per-expert FITQ 2.0 codes (padded to the widest slot in the bank) and optional 128-aligned row
    // slicing [row_start, row_start + row_count) out of fused gate_up experts.
    // When every expert shares the same sign_in, writes the FitqSlot + in_signs descriptor into shared_in_out (if non-null).
    GgufTensor fitq2_stack(const std::vector<std::string> & modules, std::vector<char> * shared_in_out = nullptr,
                           uint32_t row_start = 0, uint32_t row_count = 0) const;
    // Fused FITQ 2.0 gate+up expert pair sliced from [2*row_count, cols] gate_up modules:
    // populates both gate_out [0, row_count) and up_out [row_count, 2*row_count) and attaches
    // gate_out.read_pair_slice_part so O_DIRECT readers scan gate_up.streams once instead of twice.
    void fitq2_gate_up_pair(const std::vector<std::string> & modules, uint32_t row_count,
                            GgufTensor & gate_out, GgufTensor & up_out,
                            std::vector<char> * shared_in_out = nullptr) const;
    // FITQ 2.0 int8row embedding table (`module` / `module.weight`) gathered lazily by row into F32.
    GgufTensor fitq2_int8row(const std::string & module) const;
    // Plain BF16 / F16 / F32 per-expert matrices (`module`.weight [rows, cols]) stacked lazily into [cols, rows, experts].
    GgufTensor plain_stack(const std::vector<std::string> & modules) const;
    // An exl3 matrix of any width decoded to `type` (F16 / BF16 / F32), rows [row0, row0 + nrows) (0: all), blocks reordered.
    GgufTensor trellis_values(const std::string & module, uint32_t type, const HfBlockOrder & rows = {}, const HfBlockOrder & cols = {},
                              uint64_t row0 = 0, uint64_t nrows = 0) const;
    // A token table stored rotated at K in 1..8 bits (`module`.trellis I16 [rows][groups * (1 + 16 * K)],
    // .signs F16 [groups][256] or [groups * 256]), read by row as F32; cols > 0 trims a padded last group.
    GgufTensor rotated_table(const std::string & module, uint64_t cols = 0) const;
    // ngram_embedding.safetensors (exl3 ng8: `prefix`shard_N.trellis [rows][65], head_bias [heads][128], head_offsets) read by row.
    GgufTensor ng8_table(const std::string & file, const std::string & prefix) const;
    // A 1-D weight as F32; plus_one stores 1 + w (the engine's norms are plain x * w).
    GgufTensor norm(const std::string & tensor, bool plus_one) const;
    // A tensor stored as is (BF16 / F16 / F32), the engine type from its dtype.
    GgufTensor plain(const std::string & tensor) const;
    // MLX affine 4-bit (`module`.weight U32 [rows][cols / 8], .scales / .biases BF16 [rows][cols / 32]) as GGML_Q4_1, the
    // same values: d = scale, m = bias per 32 weights (each BF16 is checked exact in FP16). A BlockOrder puts blocks of
    // `block` rows (or columns) after `offset` in a new order: block j of the result is the stored block order[j].
    using BlockOrder = HfBlockOrder;
    bool affine4(const std::string & module) const;
    GgufTensor q4(const std::string & module, const BlockOrder & rows = {}, const BlockOrder & cols = {}) const;
    GgufTensor q4_cols(const std::vector<std::string> & modules) const;  // the modules side by side (same rows)
    GgufTensor q4_experts(const std::string & module) const;  // [experts][rows][cols / 8]: built one expert at a time
    // Expert stacks stored quantised as one tensor [experts][rows][..] (Inkling 2), rows row0, row0 + stride, .. (nrows,
    // 0 = to the end), one expert built per slice. ModelOpt NVFP4: `tensor` U8 E2M1 pairs (low nibble = even column),
    // `tensor`_scale E4M3 per 16, per-expert `tensor`_amax / `tensor`_outer_scale_denominator -> GGML_NVFP4G. MXFP8:
    // `tensor` E4M3, `tensor`_scale E8M0 per 32 along a row -> GGML_MXFP8 rows. The same values, no requantisation.
    GgufTensor nvfp4_experts(const std::string & tensor, uint64_t row0 = 0, uint64_t stride = 1, uint64_t nrows = 0) const;
    GgufTensor mxfp8_experts(const std::string & tensor, uint64_t row0 = 0, uint64_t stride = 1, uint64_t nrows = 0) const;
    // Per-expert Mistral/compressed-tensors MXFP4 matrices (`module`.weight U8 [rows, cols/2] interleaved nibbles +
    // `module`.weight_scale U8 [rows, cols/32] E8M0) stacked into one lazy [cols, rows, experts] GGML_MXFP4 tensor.
    GgufTensor mxfp4_expert_list(const std::vector<std::string> & modules) const;
    // The modules stacked along the rows (a sharded per-layer token embedding): built on read, gathered by row, warmed.
    GgufTensor q4_rows(const std::vector<std::string> & modules) const;
    // An affine 4-bit or stored matrix dequantised to `type` (BF16 / F32 / F16), rows [row0, row0 + nrows) (0: all).
    GgufTensor dequant(const std::string & module, uint32_t type, const BlockOrder & rows = {}, uint64_t row0 = 0, uint64_t nrows = 0) const;
    // A stored tensor as `type` with `ne` (row-major, last dimension contiguous), each value through `f`, rows reordered.
    GgufTensor values(const std::string & tensor, uint32_t type, std::vector<uint64_t> ne, float (*f)(float) = nullptr,
                      const BlockOrder & rows = {}) const;
    // tokenizer.json (or tiktoken.model fallback) + tokenizer_config.json (+ chat_template.jinja): GGUF tokenizer keys.
    void tokenizer(GgufFile & f, const std::string & pre, uint64_t vocab, const fitq::File * fitq = nullptr) const;
    // Mistral tekken.json (v15 / Tekken BPE ranks + reserved special tokens): GGUF tokenizer keys (tiktoken_ranks=1).
    void tekken_tokenizer(GgufFile & f, uint64_t vocab) const;

private:
    struct ShardMaps;
    std::shared_ptr<ShardMaps> shard_maps() const;
    const std::pair<const std::string, fitq::V2Packed> * find_fitq2(const std::string & module) const;
    const std::pair<const std::string, fitq::V2Plain8> * find_fitq2_plain8(const std::string & module) const;
    const std::pair<const std::string, fitq::V2Int8Row> * find_fitq2_int8row(const std::string & module) const;
    const std::pair<const std::string, fitq::V2PackedRow> * find_fitq2_packedrow(const std::string & module) const;
    GgufTensor fitq2_stack_impl(const std::vector<std::string> & modules, std::vector<char> * shared_in_out,
                                uint32_t row_start, uint32_t row_count, GgufTensor * pair_up_out) const;
    std::filesystem::path dir_;
    std::string config_text_;
    Json root_;
    const Json * cfg_ = nullptr;
    std::map<std::string, SafeTensor> index_;
    std::unique_ptr<fitq::V2Manifest> fitq2_;
    mutable std::shared_ptr<ShardMaps> shard_maps_;
};

// Nearest BF16 / FP16 of a decoded value (ties to even).
uint16_t hf_to_bf16(float v);
uint16_t hf_to_f16(float v);
// The bytes of `make` (rows of n values of es bytes) with blocks of columns in a new order: block j is stored block order[j].
// An order that leaves the matrix is refused: blocks of 0, past `extent` rows (or columns), an index past the blocks.
void hf_check_order(const HfBlockOrder & o, uint64_t extent, const std::string & what);
// Reads the stored tensors once so that their pages are cached; the bytes read.
size_t hf_warm(const std::vector<SafeTensor> & parts, int threads);
std::function<std::vector<char>()> hf_reorder_columns(std::function<std::vector<char>()> make, HfBlockOrder cols, uint64_t n, uint64_t es);
// The HF value conversion also applies to exact FITQ tensors stored as byte ranges.
GgufTensor hf_tensor_values(const SafeTensor & tensor, const std::string & name, uint32_t type, std::vector<uint64_t> shape,
                            float (*transform)(float) = nullptr, const HfBlockOrder & order = {});

// The engine architecture of a checkpoint folder hf_arch.cpp maps ("" for any other path).
std::string hf_folder_arch(const std::string & path);
// True when `path` is a folder whose config names the exl3 quantisation.
bool hf_folder_exl3(const std::string & path);
// Where a Qwen4-MoE folder keeps its text tensors ("model.language_model." and the like).
std::string hf_qwen4_exp_prefix(const HfFolder & h);
uint64_t hf_qwen4_exp_vocab(const HfFolder & h, const std::string & prefix);  // vocab_size, else the token table's rows
// True when `path` is a checkpoint folder of an architecture hf_arch.cpp maps.
inline bool hf_folder(const std::string & path) { return !hf_folder_arch(path).empty(); }

// The folder as a GgufFile; throws for an architecture with no map.
GgufFile hf_open(const std::string & path);
// Vision tower of a FITQ checkpoint (folder or .fitq file) as a clip/qwen3vl_merger GgufFile.
GgufFile fitq_open_vision(const std::string & path);

// DeepSeek-V4.1 DSpark MTP layers (`mtp.0..2`) inside a HF/EXL3 checkpoint folder as a GGUF "dflash" file.
GgufFile hf_open_ds41_dspark(const std::string & path);

}  // namespace tqllm
