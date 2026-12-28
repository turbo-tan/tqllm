#pragma once
// Operating-system file and library primitives, one implementation per OS: os_posix.cpp (Linux, macOS) and
// os_win32.cpp (native Windows). Code outside src/core/platform never includes <sys/mman.h>, <unistd.h>, <fcntl.h>,
// <dlfcn.h> or <windows.h> for these.
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace tqllm::os {

size_t page_size();
size_t physical_ram_bytes();
size_t available_ram_bytes();

// A whole file mapped read-only (copy-on-write private mapping on POSIX, a read-only view on Windows).
class MappedFile {
public:
    explicit MappedFile(const std::string & path);  // throws std::runtime_error with the OS reason
    ~MappedFile();
    MappedFile(const MappedFile &) = delete;
    MappedFile & operator=(const MappedFile &) = delete;
    const char * data() const { return data_; }
    size_t size() const { return size_; }
    const std::string & path() const { return path_; }
    // Ask the OS to drop the cached pages of [offset, offset + bytes) (page-aligned inward). Advisory: false when
    // the OS refused or cannot do it; the mapping stays valid either way and reads fault the pages back in.
    bool drop(size_t offset, size_t bytes) const noexcept;
    // Random-access hint for the whole mapping (no-op where unsupported).
    void advise_random() const noexcept;
    // The same hint for [offset, offset + bytes) only (pages touched by the range; no-op where unsupported).
    void advise_random(size_t offset, size_t bytes) const noexcept;
    // Start reading [offset, offset + bytes) into the page cache without waiting (MADV_WILLNEED; no-op where unsupported):
    // several scattered rows then fault in together instead of one disk wait after another.
    void prefetch(size_t offset, size_t bytes) const noexcept;
    void advise_willneed(size_t offset, size_t bytes) const noexcept;  // = prefetch()
    // The whole pages around [offset, offset + bytes) mapped a second time, shared with the page cache, for pinning them for a
    // device (cudaHostRegister). Pinning data() itself makes Linux copy every page first (a private mapping: 21.8 GB more
    // RAM for a 21.8 GB table). Empty when the file system refuses a shared mapping.
    struct SharedPages {
        std::shared_ptr<const char> base;  // the first page; the mapping lives as long as this
        size_t size = 0;                   // whole pages
        const char * data = nullptr;       // the byte at `offset`
    };
    SharedPages shared_pages(size_t offset, size_t bytes) const noexcept;

private:
    std::string path_;
    const char * data_ = nullptr;
    size_t size_ = 0;
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Alignment (bytes) required on offset, length, and destination pointer to hit the zero-copy O_DIRECT / io_uring
// fast path; unaligned ops remain valid and fall back transparently to ReadFile::read_direct_at().
inline constexpr size_t kDirectIoAlign = 4096;

struct DirectReadOp;

// A file opened read-only for positioned reads (pread / overlapped ReadFile); safe from several threads at once.
class ReadFile {
public:
    explicit ReadFile(const std::string & path);  // check ok()
    ~ReadFile();
    ReadFile(const ReadFile &) = delete;
    ReadFile & operator=(const ReadFile &) = delete;
    bool ok() const;
    // True when this handle can perform OS direct I/O (Linux O_DIRECT on a supporting filesystem).
    bool direct_io_available() const noexcept;
    // bytes read (short at end of file), or -1 on error
    int64_t read_at(void * dst, size_t bytes, uint64_t offset) const;
    // Positioned read bypassing the OS page cache (O_DIRECT on Linux with aligned bounce fallback);
    // falls back to read_at() + inward drop_cache() where direct I/O is unavailable.
    // Set `nontemporal = true` only when writing directly into cold destination slots (e.g., pinned HostTier)
    // to avoid evicting reused thread_local scratch buffers that are read immediately on CPU.
    int64_t read_direct_at(void * dst, size_t bytes, uint64_t offset, bool nontemporal = false) const;
    // Disable sequential read-ahead for this handle where supported.
    void advise_random() const noexcept;
    // drop the OS page cache for [offset, offset + bytes) (0 bytes: the whole file); false where unsupported
    bool drop_cache(uint64_t offset, uint64_t bytes) const noexcept;

private:
    friend bool read_direct_batch(const DirectReadOp * ops, size_t count, int64_t * got, bool * used_async);
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Positioned direct read descriptor for batched high-queue-depth scattered I/O.
struct DirectReadOp {
    const ReadFile * file = nullptr;
    void * dst = nullptr;
    size_t bytes = 0;
    uint64_t offset = 0;
};

// True when the OS supports asynchronous batched direct I/O (Linux io_uring) and it is permitted.
bool read_direct_batch_available() noexcept;

// Execute `count` positioned direct reads (bypassing OS page cache where supported) with high queue depth
// on Linux via thread-local io_uring when offset, bytes, and dst are kDirectIoAlign-aligned and the file
// supports O_DIRECT, falling back to ReadFile::read_direct_at() otherwise or on short/interrupted reads.
// Writes per-op byte count (short at EOF, or -1 on error) to `got[i]` when non-null. On a short read
// (including EOF), bytes in `ops[i].dst` beyond `got[i]` are undefined (filesystems such as ext4 may zero
// the remainder of an O_DIRECT block). When `used_async` is non-null, writes true iff at least one op
// completed on the asynchronous ring without aborting. Returns true iff every op completed without error
// (got[i] >= 0); callers that require exact byte counts must pass `got` and check it.
bool read_direct_batch(const DirectReadOp * ops, size_t count, int64_t * got = nullptr, bool * used_async = nullptr);

// Shared libraries (plugins, optional runtimes).
void * load_library(const std::string & path);  // nullptr on failure, reason in library_error()
void * library_symbol(void * library, const char * name);
void close_library(void * library);
std::string library_error();

int process_id();
// the process environment as NAME=value strings (environ / _NSGetEnviron / _environ)
char ** environment();

// Atomically write `content` to `dir + "/" + filename`: creates `dir` (and parents) with mode 0700 on POSIX,
// opens a unique temp file with O_CREAT | O_EXCL | O_WRONLY mode 0600, fsyncs, and renames into place.
void write_user_only_atomic(const std::string & dir, const std::string & filename, const std::string & content);

// Unlink a regular file if present; returns true when removed.
bool unlink_file(const std::string & path) noexcept;

// Copy that uses non-temporal streaming stores on large (>= 64 KiB) non-overlapping payloads where supported
// (x86-64 AVX2) to avoid DDR write-allocate (RFO) and L3 cache pollution during concurrent O_DIRECT I/O.
// Guarantees global store visibility (sfence) before returning; ignores null/zero/self-copy, and falls back
// to std::memmove if ranges overlap.
void copy_nontemporal(void * dst, const void * src, size_t bytes) noexcept;

}  // namespace tqllm::os
