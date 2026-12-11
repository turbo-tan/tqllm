#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace tqllm::os { class MappedFile; }

namespace tqllm::fitq {

using Bytes = std::span<const uint8_t>;

// Classification only: an ambiguous folder is still a FITQ source.
bool is_fitq_source(const std::filesystem::path & path);
// The sidecar folder; validates the file or the folder's unique FITQ entry.
std::filesystem::path fitq_folder(const std::filesystem::path & path);

// Borrows the path and read-only mapping from the owning File.
class Part {
public:
    Part(const std::filesystem::path & path, uint64_t offset, Bytes bytes)
        : path_(&path), offset_(offset), bytes_(bytes) {}
    const std::filesystem::path & path() const { return *path_; }
    uint64_t offset() const { return offset_; } // absolute, from byte zero of path()
    size_t size() const { return bytes_.size(); }
    Bytes view() const { return bytes_; }

private:
    const std::filesystem::path * path_;
    uint64_t offset_;
    Bytes bytes_;
};

struct Record {
    std::string name, kind, code, role, dtype, effort;
    std::vector<size_t> shape;
    int64_t layer = -1;
    // These are also the identity defaults for kinds without rotation.
    size_t rot_in = 1, rot_out = 1;
    std::optional<std::string> sign_in;
    float unit = 1, centre = 128;
    size_t block = 1; // signs only; shape[0] is n
    std::map<std::string, Part, std::less<>> parts;

    // Immutable views into the file mapping; valid for the lifetime of the File.
    Bytes part(std::string_view key) const;
};

struct SourceFile {
    uint64_t bytes;
    std::string sha256;
};

struct DrafterTarget {
    std::string model_type, config_sha256;
    std::optional<std::string> weights_sha256;
};

struct OpenOptions {
    // Full scan: compare every tensor SHA-256 and validate encoded payload values.
    // Cheap open checks header integrity and layout; row and sign decoders check values they use.
    bool verify_payload = false;
    // By default every record is needed. Return false to skip an unknown record by name.
    // The layout and hash index still include skipped records; a referenced sign vector is needed.
    std::function<bool(std::string_view)> needs_record = {};
};

// FITQ 1.0 header form and record definitions; enforce the spec's canonical JSON spelling.
// Refuse meta.sizes and meta.stats in every 1.0 header, regardless of the informative snapshot.
// Opens a .fitq file or finds exactly one in the given folder (case-sensitive).
// Concurrent reads are safe: metadata and the read-only mapping are immutable after open,
// and sidecar reads use independent handles. Keep the mapped file unchanged while open.
// Borrowed records, paths and views are valid until this File is destroyed.
// Errors name the offending field. JSON nesting is bounded to 512 levels.
class File {
public:
    explicit File(const std::filesystem::path & path, OpenOptions options = {});
    ~File();
    File(const File &) = delete;
    File & operator=(const File &) = delete;

    const std::filesystem::path & path() const { return path_; }
    size_t size() const;
    const auto & records() const { return records_; } // includes signs
    const Record & record(std::string_view name) const;
    const auto & skipped_records() const { return skipped_; } // unknown names and refusal reasons
    const auto & names() const { return names_; } // explicit meta.names fields
    const std::string & weights_sha256() const { return weights_sha256_; }
    const auto & source_files() const { return source_files_; }

    // View the stored canonical JSON value of any meta key (e.g. snapshot, partial, model, drafter).
    // A missing key returns nullopt; an explicit JSON null returns the text "null".
    std::optional<std::string_view> meta_json(std::string_view key) const;
    // Owning pairing fields; absent on a non-drafter. Malformed pairing metadata throws here,
    // while opening the file and accessing the raw metadata still work.
    std::optional<DrafterTarget> drafter_target() const;

    // Read a listed sidecar and return the very bytes checked against its size and SHA-256.
    std::string read_source_file(std::string_view name) const;

private:
    std::filesystem::path path_;
    std::unique_ptr<os::MappedFile> mapping_;
    std::map<std::string, Record, std::less<>> records_;
    std::map<std::string, std::string, std::less<>> names_, skipped_;
    std::map<std::string, SourceFile, std::less<>> source_files_;
    std::string weights_sha256_;
    std::map<std::string, std::string_view, std::less<>> meta_;
    std::optional<DrafterTarget> drafter_target_;
    std::string drafter_error_;
};

} // namespace tqllm::fitq
