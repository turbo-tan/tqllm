#pragma once
#include "gguf.hpp"
#include "platform/os_file.hpp"
#include <cstddef>
#include <map>
#include <set>
#include <memory>
#include <utility>
#include <string>
#include <vector>

namespace tqllm {
struct GgufBytes { const char * data = nullptr; size_t size = 0; };

// Views remain valid until their owning mapping is destroyed. The tensor bytes are immutable.
// A gather's per-row MADV_WILLNEED hints (a table of 1 GB or more gathered on one thread): only for a table that was not read
// into the page cache at start. A warmed table's rows are cached, and the hints cost a syscall per row on the decode step's
// critical path (3090, Qwen4-35B-A3B per-layer embedding: 42 per step, 127-185 us of GPU idle before each verify).
inline bool gather_row_hints(bool large_table, bool warmed, size_t threads, size_t rows) {
    return large_table && !warmed && threads <= 1 && rows > 1;
}

class MappedGguf {
    struct Mapping;
    struct Folder;
    std::unique_ptr<Mapping> mapping_;
    std::unique_ptr<Folder> folder_;  // a Hugging Face checkpoint folder: its shards' mappings, the tensors built on read
    GgufFile file_;
    std::map<std::string, std::vector<char>> replaced_;  // replace_tensor: bytes built in memory
    mutable std::set<std::string> on_demand_;  // advise_random: a gather asks for all its rows' pages at once
    mutable std::set<std::string> warmed_;  // warm_tensor read it whole: its rows are cached
    GgufBytes checked(const GgufTensor &) const;
    bool row_stack(const std::string & name) const { return !folder_ && !file_.tensors.at(name).parts.empty(); }
    struct Raw {};
    MappedGguf(const std::string & path, Raw);
public:
    explicit MappedGguf(const std::string & path, GgufDialect dialect = GgufDialect::Native);
    // A file mapped without a GGUF header (an EXL3 folder's safetensors shard): only view() is meaningful.
    static std::unique_ptr<MappedGguf> raw(const std::string & path);
    // The bytes of a tensor whose offset / size are given by the caller's GgufFile (any file layout).
    GgufBytes view(const GgufTensor & t) const { return checked(t); }
    ~MappedGguf();
    MappedGguf(const MappedGguf &) = delete;
    MappedGguf & operator=(const MappedGguf &) = delete;
    const GgufFile & file() const { return file_; }
    GgufBytes tensor(const std::string & name) const;
    // An engine's in-memory replacement of a whole tensor (e.g. a requantised copy): tensor() returns `bytes` and file()
    // reports `type`; the file's own bytes are no longer read. Not for expert tensors or folders.
    void replace_tensor(const std::string & name, uint32_t type, std::vector<char> bytes);
    // A tensor `name` that is rows [row0, row0 + rows) of the 2-D tensor `of` (row-major, so contiguous bytes; zero-copy):
    // llama.cpp's merged shared-input tensors (attn_qkv_gate = attn_qkv rows then attn_gate rows) seen under the split names.
    void add_row_view(const std::string & name, const std::string & of, uint64_t row0, uint64_t rows);
    // The inverse: a tensor `name` whose rows are those of the matrix `a`, then those of `b` (one type, same columns). Its bytes
    // lie in two places of the file: read() joins them, tensor() refuses it.
    void add_row_stack(const std::string & name, const std::string & a, const std::string & b);
    // A tensor's bytes as a buffer of its own: every tensor, a row stack too.
    std::vector<char> read(const std::string & name) const;
    GgufBytes expert(const std::string & name, uint64_t index) const;
    // One expert's bytes; for a folder's expert built on read (MLX 4-bit -> Q4_1), also the buffer that owns them.
    std::pair<GgufBytes, std::shared_ptr<const void>> expert_owned(const std::string & name, uint64_t index) const;
    bool folder() const { return bool(folder_); }
    // Where one expert slice sits in its file (to read it with pread instead of the mapping); false for a folder's tensor
    // or an in-memory replacement.
    bool expert_range(const std::string & name, uint64_t index, std::string & path, uint64_t & offset, size_t & bytes) const;
    // Drop this file's pages from memory; views stay valid and fault back in on access.
    void release_pages() const;
    // Drop one tensor's pages (whole pages inside it); its view stays valid and faults back in on access.
    // Nothing for a name this file does not hold: a model in several files releases a layer's tensors in all of them.
    void release_tensor(const std::string & name) const;
    // Start asynchronous OS read-ahead for one tensor (MADV_WILLNEED; no-op on folders or replaced tensors).
    void prefetch_tensor(const std::string & name) const noexcept;
    // A tensor read row by row (a table larger than the page cache): no read-ahead around each fault.
    void advise_random(const std::string & name) const;
    // Read one tensor once so its pages are cached; returns the bytes read.
    size_t warm_tensor(const std::string & name, int threads) const;
    bool is_warmed(const std::string & name) const { return warmed_.count(name) > 0; }
    // One tensor's pages for pinning (MappedFile::shared_pages); empty for a folder's or a replaced tensor.
    os::MappedFile::SharedPages shared_pages(const std::string & name) const;
    // Reclaim clean file-backed pages after upload; existing views remain readable.
    bool discard_pages(GgufBytes bytes) const noexcept;
    bool discard_pages() const noexcept;
    // Gather only requested rows into a small F32 buffer, preserving order and duplicates.
    std::vector<float> gather_rows(const std::string & name, const std::vector<uint64_t> & rows) const;
};
} // namespace tqllm
