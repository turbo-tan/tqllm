#include "os_file.hpp"
#include "std_fds.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>
#include <vector>
#if defined(__linux__) && defined(O_DIRECT) && __has_include(<linux/io_uring.h>) && __has_include(<sys/syscall.h>)
#include <linux/io_uring.h>
#include <sched.h>
#include <sys/syscall.h>
#if defined(__NR_io_uring_setup) && defined(__NR_io_uring_enter) && \
    defined(IORING_FEAT_SINGLE_MMAP) && defined(IORING_FEAT_NODROP) && defined(IORING_FEAT_RW_CUR_POS)
#define TQLLM_HAS_IO_URING 1
#endif
#endif
#if defined(__APPLE__)
#include <crt_externs.h>
#endif
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <cpuid.h>
#include <immintrin.h>
#endif

namespace tqllm::os {

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
namespace {
__attribute__((target("xsave")))
uint64_t read_xcr0() noexcept {
    uint32_t lo = 0, hi = 0;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    return (uint64_t(hi) << 32) | lo;
}

bool detect_avx2() noexcept {
    unsigned eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (!__get_cpuid(0, &eax, &ebx, &ecx, &edx) || eax < 7u) return false;
    if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx)) return false;
    constexpr unsigned kOsxsaveAvx = (1u << 27) | (1u << 28);
    if ((ecx & kOsxsaveAvx) != kOsxsaveAvx) return false;
    if ((read_xcr0() & 6u) != 6u) return false;
    if (!__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx)) return false;
    return (ebx & (1u << 5)) != 0;
}

__attribute__((target("avx2")))
void copy_nt_avx2(char * dst, const char * src, size_t n) noexcept {
    if (n < 64u) {
        std::memcpy(dst, src, n);
        return;
    }
    const size_t head = (64u - (reinterpret_cast<std::uintptr_t>(dst) & 63u)) & 63u;
    if (head > 0) {
        std::memcpy(dst, src, head);
        dst += head;
        src += head;
        n -= head;
    }
    while (n >= 128u) {
        const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i_u *>(src));
        const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i_u *>(src + 32));
        const __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i_u *>(src + 64));
        const __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i_u *>(src + 96));
        _mm256_stream_si256(reinterpret_cast<__m256i *>(dst), v0);
        _mm256_stream_si256(reinterpret_cast<__m256i *>(dst + 32), v1);
        _mm256_stream_si256(reinterpret_cast<__m256i *>(dst + 64), v2);
        _mm256_stream_si256(reinterpret_cast<__m256i *>(dst + 96), v3);
        src += 128u;
        dst += 128u;
        n -= 128u;
    }
    if (n >= 64u) {
        const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i_u *>(src));
        const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i_u *>(src + 32));
        _mm256_stream_si256(reinterpret_cast<__m256i *>(dst), v0);
        _mm256_stream_si256(reinterpret_cast<__m256i *>(dst + 32), v1);
        src += 64u;
        dst += 64u;
        n -= 64u;
    }
    _mm_sfence();
    if (n > 0) std::memcpy(dst, src, n);
}
}  // namespace
#endif

void copy_nontemporal(void * dst, const void * src, size_t bytes) noexcept {
    if (!dst || !src || bytes == 0 || dst == src) return;
    const auto d = reinterpret_cast<std::uintptr_t>(dst);
    const auto s = reinterpret_cast<std::uintptr_t>(src);
    if ((d < s ? (s - d) : (d - s)) < bytes) {
        std::memmove(dst, src, bytes);
        return;
    }
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (bytes >= 65536u) {
        static const bool has_avx2 = detect_avx2();
        if (has_avx2) {
            copy_nt_avx2(static_cast<char *>(dst), static_cast<const char *>(src), bytes);
            return;
        }
    }
#endif
    std::memcpy(dst, src, bytes);
}

size_t page_size() {
    const long p = sysconf(_SC_PAGESIZE);
    return p > 0 ? size_t(p) : 4096;
}
size_t physical_ram_bytes() { return size_t(sysconf(_SC_PHYS_PAGES)) * page_size(); }
size_t available_ram_bytes() { return 0; }  // Linux reads MemAvailable + cgroup limits in device_free.hpp

struct MappedFile::Impl { int fd = -1; };

MappedFile::MappedFile(const std::string & path) : path_(path), impl_(std::make_unique<Impl>()) {
    impl_->fd = off_std_fds(open(path.c_str(), O_RDONLY | O_CLOEXEC));
    if (impl_->fd < 0) throw std::runtime_error("map open " + path + ": " + std::string(std::strerror(errno)));
    struct stat info{};
    if (fstat(impl_->fd, &info) || info.st_size <= 0 || uint64_t(info.st_size) > std::numeric_limits<size_t>::max()) {
        close(impl_->fd);
        throw std::runtime_error("map " + path + ": invalid file size");
    }
    size_ = size_t(info.st_size);
    void * base = mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, impl_->fd, 0);
    const int error = errno;
    if (base == MAP_FAILED) {
        close(impl_->fd);
        throw std::runtime_error("mmap " + path + ": " + std::string(std::strerror(error)));
    }
    data_ = static_cast<const char *>(base);
}
MappedFile::~MappedFile() {
    if (data_) munmap(const_cast<char *>(data_), size_);
    if (impl_ && impl_->fd >= 0) close(impl_->fd);
}
bool MappedFile::drop(size_t offset, size_t bytes) const noexcept {
    if (offset > size_ || bytes > size_ - offset) return false;
    if (!bytes) return true;
    const size_t page = page_size();
    const size_t start = (offset + page - 1) / page * page, stop = (offset + bytes) / page * page;
    if (stop <= start) return true;
    if (madvise(const_cast<char *>(data_) + start, stop - start, MADV_DONTNEED)) return false;
#if defined(__linux__)
    return posix_fadvise(impl_->fd, off_t(start), off_t(stop - start), POSIX_FADV_DONTNEED) == 0;
#else
    return true;  // macOS: no posix_fadvise; madvise above already drops the mapped pages
#endif
}
void MappedFile::advise_random() const noexcept { madvise(const_cast<char *>(data_), size_, MADV_RANDOM); }
static void advise_range(const char * data, size_t size, size_t offset, size_t bytes, int advice) noexcept {
    if (offset >= size || !bytes) return;
    bytes = std::min(bytes, size - offset);
    const size_t page = page_size(), start = offset / page * page, stop = (offset + bytes + page - 1) / page * page;
    madvise(const_cast<char *>(data) + start, std::min(stop, (size + page - 1) / page * page) - start, advice);
}
void MappedFile::advise_random(size_t offset, size_t bytes) const noexcept { advise_range(data_, size_, offset, bytes, MADV_RANDOM); }
void MappedFile::prefetch(size_t offset, size_t bytes) const noexcept { advise_range(data_, size_, offset, bytes, MADV_WILLNEED); }
void MappedFile::advise_willneed(size_t offset, size_t bytes) const noexcept { prefetch(offset, bytes); }
MappedFile::SharedPages MappedFile::shared_pages(size_t offset, size_t bytes) const noexcept {
    if (!bytes || offset > size_ || bytes > size_ - offset) return {};
    const size_t page = page_size(), start = offset / page * page, len = (offset - start + bytes + page - 1) / page * page;
    void * p = mmap(nullptr, len, PROT_READ, MAP_SHARED, impl_->fd, off_t(start));
    if (p == MAP_FAILED) return {};
    try {
        const char * base = static_cast<const char *>(p);
        return {std::shared_ptr<const char>(base, [len](const char * b) { munmap(const_cast<char *>(b), len); }), len, base + (offset - start)};
    } catch (...) { return {}; }  // shared_ptr has unmapped it
}

struct ReadFile::Impl {
    int fd = -1;
#if defined(__linux__) && defined(O_DIRECT)
    std::string path;
    mutable std::once_flag direct_once;
    mutable std::atomic<int> direct_fd{-1};

    int open_direct() const noexcept {
        std::call_once(direct_once, [&] {
            const int dfd = off_std_fds(open(path.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT));
            if (dfd < 0) return;
            struct stat st0{}, st1{};
            if (fstat(fd, &st0) == 0 && fstat(dfd, &st1) == 0 &&
                st0.st_dev == st1.st_dev && st0.st_ino == st1.st_ino) {
                direct_fd.store(dfd, std::memory_order_release);
            } else {
                close(dfd);
            }
        });
        return direct_fd.load(std::memory_order_acquire);
    }
#endif
};
ReadFile::ReadFile(const std::string & path) : impl_(std::make_unique<Impl>()) {
    impl_->fd = off_std_fds(open(path.c_str(), O_RDONLY | O_CLOEXEC));
#if defined(__linux__) && defined(O_DIRECT)
    impl_->path = path;
#endif
}
ReadFile::~ReadFile() {
#if defined(__linux__) && defined(O_DIRECT)
    const int dfd = impl_->direct_fd.load(std::memory_order_relaxed);
    if (dfd >= 0) close(dfd);
#endif
    if (impl_->fd >= 0) close(impl_->fd);
}
bool ReadFile::ok() const { return impl_->fd >= 0; }
bool ReadFile::direct_io_available() const noexcept {
#if defined(__linux__) && defined(O_DIRECT)
    return ok() && impl_->open_direct() >= 0;
#else
    return false;
#endif
}
int64_t ReadFile::read_at(void * dst, size_t bytes, uint64_t offset) const {
    auto * out = static_cast<char *>(dst);
    size_t done = 0;
    while (done < bytes) {
        const ssize_t r = pread(impl_->fd, out + done, bytes - done, off_t(offset + done));
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (r == 0) break;
        done += size_t(r);
    }
    return int64_t(done);
}
int64_t ReadFile::read_direct_at(void * dst, size_t bytes, uint64_t offset, bool nontemporal) const {
    if (!ok()) return -1;
    if (!bytes) return 0;
    auto fallback = [&](char * out, size_t rem, uint64_t off) -> int64_t {
        const int64_t got = read_at(out, rem, off);
        if (got > 0) {
            const uint64_t page = uint64_t(page_size());
            const uint64_t start = (off + page - 1) / page * page;
            const uint64_t stop = (off + uint64_t(got)) / page * page;
            if (stop > start) (void) drop_cache(start, stop - start);
        }
        return got;
    };
#if defined(__linux__) && defined(O_DIRECT)
    const int dfd = impl_->open_direct();
    if (dfd >= 0) {
        constexpr size_t kAlign = 4096;
        constexpr size_t kChunk = size_t(8) << 20;
        auto * out = static_cast<char *>(dst);
        // Zero-copy fast path when file offset, length, and destination pointer are 4 KiB-aligned.
        if ((offset & (kAlign - 1)) == 0 && (bytes & (kAlign - 1)) == 0 &&
            (reinterpret_cast<uintptr_t>(out) & (kAlign - 1)) == 0) {
            size_t done = 0;
            bool need_fallback = false;
            while (done < bytes) {
                const ssize_t r = pread(dfd, out + done, bytes - done, off_t(offset + done));
                if (r < 0) {
                    if (errno == EINTR) continue;
                    if (errno == EINVAL) { need_fallback = true; break; }
                    return -1;
                }
                if (r == 0) break;
                done += size_t(r);
                if ((done & (kAlign - 1)) != 0) break;  // short read at EOF
            }
            if (!need_fallback) return int64_t(done);
            const int64_t tail = fallback(out + done, bytes - done, offset + done);
            return tail < 0 ? -1 : int64_t(done) + tail;
        }
        struct DirectBounce {
            char * buf = nullptr;
            size_t cap = 0;
            ~DirectBounce() noexcept { std::free(buf); }
            char * ensure(size_t need) {
                if (need <= cap) return buf;
                void * p = nullptr;
                if (posix_memalign(&p, kAlign, need) != 0) return nullptr;
                std::free(buf);
                buf = static_cast<char *>(p);
                cap = need;
                return buf;
            }
        };
        thread_local DirectBounce bounce;
        size_t done = 0;
        while (done < bytes) {
            const uint64_t cur = offset + done;
            const uint64_t a_off = cur & ~uint64_t(kAlign - 1);
            const size_t head = size_t(cur - a_off);
            const size_t step = std::min(bytes - done, kChunk - head);
            const size_t a_len = (head + step + kAlign - 1) & ~(kAlign - 1);
            char * b = bounce.ensure(a_len);
            if (!b) {
                const int64_t tail = fallback(out + done, bytes - done, cur);
                return tail < 0 ? -1 : int64_t(done) + tail;
            }
            size_t got = 0;
            while (got < a_len) {
                const ssize_t r = pread(dfd, b + got, a_len - got, off_t(a_off + got));
                if (r < 0) {
                    if (errno == EINTR) continue;
                    if (errno == EINVAL) {
                        const int64_t tail = fallback(out + done, bytes - done, cur);
                        return tail < 0 ? -1 : int64_t(done) + tail;
                    }
                    return -1;
                }
                if (r == 0) break;
                got += size_t(r);
                if ((got & (kAlign - 1)) != 0) break;  // short read at EOF
            }
            if (got <= head) break;
            const size_t avail = std::min(step, got - head);
            if (nontemporal) copy_nontemporal(out + done, b + head, avail);
            else std::memcpy(out + done, b + head, avail);
            done += avail;
            if (got < a_len) break;
        }
        return int64_t(done);
    }
#else
    (void) nontemporal;
#endif
    return fallback(static_cast<char *>(dst), bytes, offset);
}
void ReadFile::advise_random() const noexcept {
#if defined(__linux__)
    if (ok()) posix_fadvise(impl_->fd, 0, 0, POSIX_FADV_RANDOM);
#endif
}
bool ReadFile::drop_cache(uint64_t offset, uint64_t bytes) const noexcept {
#ifdef POSIX_FADV_DONTNEED
    return impl_->fd >= 0 && posix_fadvise(impl_->fd, off_t(offset), off_t(bytes), POSIX_FADV_DONTNEED) == 0;
#else
    (void) offset; (void) bytes; return false;
#endif
}

namespace {
#if defined(TQLLM_HAS_IO_URING)
constexpr unsigned kUringEntries = 128;
constexpr int kUringMaxQd = 64;
constexpr size_t kDirectAlign = kDirectIoAlign;
constexpr size_t kMaxUringOpBytes = size_t(1) << 30;
constexpr uint32_t kRequiredUringFeatures = IORING_FEAT_NODROP | IORING_FEAT_RW_CUR_POS;
static_assert(kMaxUringOpBytes <= size_t(std::numeric_limits<int32_t>::max()));
static_assert(std::atomic_ref<uint32_t>::is_always_lock_free);

inline uint32_t ring_load_rlx(uint32_t * p) noexcept {
    return std::atomic_ref<uint32_t>(*p).load(std::memory_order_relaxed);
}
inline uint32_t ring_load_acq(uint32_t * p) noexcept {
    return std::atomic_ref<uint32_t>(*p).load(std::memory_order_acquire);
}
inline void ring_store_rel(uint32_t * p, uint32_t v) noexcept {
    std::atomic_ref<uint32_t>(*p).store(v, std::memory_order_release);
}
inline bool is_pow2_u32(uint32_t v) noexcept { return v > 0 && (v & (v - 1u)) == 0; }

// 0 = untested, 1 = available (Linux >= 5.6 with IORING_OP_READ), -1 = permanently disabled.
std::atomic<int> g_uring_state{0};
thread_local bool g_uring_destroyed = false;

bool probe_uring_available() noexcept {
    struct io_uring_params p{};
    const int fd = int(syscall(__NR_io_uring_setup, kUringEntries, &p));
    if (fd < 0) {
        const int err = errno;
        if (err == ENOSYS || err == EPERM || err == EACCES) {
            g_uring_state.store(-1, std::memory_order_release);
        }
        return false;
    }
    const bool ok = (p.features & kRequiredUringFeatures) == kRequiredUringFeatures;
    close(fd);
    g_uring_state.store(ok ? 1 : -1, std::memory_order_release);
    return ok;
}

struct DirectUring {
    int ring_fd = -1;
    pid_t owner_pid = 0;
    bool dontfork = false;
    char * sq_ptr = nullptr;
    char * cq_ptr = nullptr;
    size_t sq_sz = 0;
    size_t cq_sz = 0;
    struct io_uring_sqe * sqes = nullptr;
    size_t sqes_sz = 0;
    uint32_t * sq_head = nullptr;
    uint32_t * sq_tail = nullptr;
    uint32_t * sq_mask = nullptr;
    uint32_t * sq_array = nullptr;
    uint32_t * sq_dropped = nullptr;
    uint32_t * cq_head = nullptr;
    uint32_t * cq_tail = nullptr;
    uint32_t * cq_mask = nullptr;
    struct io_uring_cqe * cqes = nullptr;
    uint32_t sq_entries = 0;
    uint32_t cq_entries = 0;
    int max_qd = 0;
    struct Queued {
        size_t idx = 0;
        int dfd = -1;
    };
    std::vector<Queued> queued;
    std::vector<size_t> fallback_idx;
    std::vector<int64_t> local_res;
    std::vector<uint8_t> op_state;  // 0=pending, 1=done, 2=fallback, 3=tail, 4=hard_err
    std::vector<size_t> tail_got;
    bool failed_local = false;

    void reset(bool skip_unmap = false) noexcept {
        if (!skip_unmap) {
            if (sqes && sqes != MAP_FAILED) munmap(sqes, sqes_sz);
            if (cq_ptr && cq_ptr != sq_ptr && cq_ptr != MAP_FAILED) munmap(cq_ptr, cq_sz);
            if (sq_ptr && sq_ptr != MAP_FAILED) munmap(sq_ptr, sq_sz);
        }
        if (ring_fd >= 0) close(ring_fd);
        ring_fd = -1;
        owner_pid = 0;
        dontfork = false;
        sq_ptr = cq_ptr = nullptr;
        sq_sz = cq_sz = sqes_sz = 0;
        sqes = nullptr;
        sq_head = sq_tail = sq_mask = sq_array = sq_dropped = nullptr;
        cq_head = cq_tail = cq_mask = nullptr;
        cqes = nullptr;
        sq_entries = cq_entries = 0;
        max_qd = 0;
    }

    ~DirectUring() noexcept {
        reset();
        g_uring_destroyed = true;
    }

    void shrink_scratch_if_large() noexcept {
        auto trim = [](auto & v) {
            if (v.capacity() > 4096) {
                v.clear();
                v.shrink_to_fit();
            }
        };
        trim(queued);
        trim(fallback_idx);
        trim(local_res);
        trim(op_state);
        trim(tail_got);
    }

    bool ensure() noexcept {
        const pid_t pid = getpid();
        if (ring_fd >= 0) {
            if (owner_pid == pid) return true;
            // Child after fork(): never touch parent's ring mmaps (already unmapped when MADV_DONTFORK succeeded).
            reset(/*skip_unmap=*/dontfork);
            failed_local = false;
        }
        if (failed_local || g_uring_state.load(std::memory_order_acquire) < 0) return false;
        struct io_uring_params p{};
        const int fd = off_std_fds(int(syscall(__NR_io_uring_setup, kUringEntries, &p)));
        if (fd < 0) {
            const int err = errno;
            if (err == ENOSYS || err == EPERM || err == EACCES) {
                g_uring_state.store(-1, std::memory_order_release);
            }
            failed_local = true;
            return false;
        }
        (void) fcntl(fd, F_SETFD, FD_CLOEXEC);
        if ((p.features & kRequiredUringFeatures) != kRequiredUringFeatures) {
            close(fd);
            g_uring_state.store(-1, std::memory_order_release);
            failed_local = true;
            return false;
        }
        if (!is_pow2_u32(p.sq_entries) || !is_pow2_u32(p.cq_entries)) {
            close(fd);
            failed_local = true;
            return false;
        }
        const size_t s_sz = size_t(p.sq_off.array) + size_t(p.sq_entries) * sizeof(uint32_t);
        const size_t c_sz = size_t(p.cq_off.cqes) + size_t(p.cq_entries) * sizeof(struct io_uring_cqe);
        const bool single_mmap = (p.features & IORING_FEAT_SINGLE_MMAP) != 0;
        const size_t map_sq = single_mmap ? std::max(s_sz, c_sz) : s_sz;
        const size_t map_sqes = size_t(p.sq_entries) * sizeof(struct io_uring_sqe);
        void * sq_m = mmap(nullptr, map_sq, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQ_RING);
        void * cq_m = single_mmap
            ? sq_m
            : mmap(nullptr, c_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_CQ_RING);
        void * sqe_m = mmap(nullptr, map_sqes, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQES);
        if (sq_m == MAP_FAILED || cq_m == MAP_FAILED || sqe_m == MAP_FAILED) {
            if (sqe_m != MAP_FAILED) munmap(sqe_m, map_sqes);
            if (!single_mmap && cq_m != MAP_FAILED) munmap(cq_m, c_sz);
            if (sq_m != MAP_FAILED) munmap(sq_m, map_sq);
            close(fd);
            failed_local = true;
            return false;
        }
        bool df = false;
#if defined(MADV_DONTFORK)
        df = (madvise(sq_m, map_sq, MADV_DONTFORK) == 0) &&
             (single_mmap || madvise(cq_m, c_sz, MADV_DONTFORK) == 0) &&
             (madvise(sqe_m, map_sqes, MADV_DONTFORK) == 0);
#endif
        ring_fd = fd;
        owner_pid = pid;
        dontfork = df;
        sq_ptr = static_cast<char *>(sq_m);
        cq_ptr = static_cast<char *>(cq_m);
        sq_sz = map_sq;
        cq_sz = c_sz;
        sqes = static_cast<struct io_uring_sqe *>(sqe_m);
        sqes_sz = map_sqes;
        sq_head = reinterpret_cast<uint32_t *>(sq_ptr + p.sq_off.head);
        sq_tail = reinterpret_cast<uint32_t *>(sq_ptr + p.sq_off.tail);
        sq_mask = reinterpret_cast<uint32_t *>(sq_ptr + p.sq_off.ring_mask);
        sq_array = reinterpret_cast<uint32_t *>(sq_ptr + p.sq_off.array);
        sq_dropped = reinterpret_cast<uint32_t *>(sq_ptr + p.sq_off.dropped);
        cq_head = reinterpret_cast<uint32_t *>(cq_ptr + p.cq_off.head);
        cq_tail = reinterpret_cast<uint32_t *>(cq_ptr + p.cq_off.tail);
        cq_mask = reinterpret_cast<uint32_t *>(cq_ptr + p.cq_off.ring_mask);
        cqes = reinterpret_cast<struct io_uring_cqe *>(cq_ptr + p.cq_off.cqes);
        sq_entries = p.sq_entries;
        cq_entries = p.cq_entries;
        if ((*sq_mask + 1u) != sq_entries || (*cq_mask + 1u) != cq_entries) {
            reset();
            failed_local = true;
            return false;
        }
        const uint32_t qd_cap = std::min<uint32_t>(uint32_t(kUringMaxQd), std::min<uint32_t>(sq_entries, cq_entries));
        max_qd = int(qd_cap);
        g_uring_state.store(1, std::memory_order_release);
        return true;
    }
};

DirectUring * thread_uring() noexcept {
    if (g_uring_destroyed) return nullptr;
    thread_local DirectUring ring;
    return &ring;
}
#endif
}  // namespace

bool read_direct_batch_available() noexcept {
#if defined(TQLLM_HAS_IO_URING)
    const int st = g_uring_state.load(std::memory_order_acquire);
    if (st != 0) return st > 0;
    return probe_uring_available();
#else
    return false;
#endif
}

bool read_direct_batch(const DirectReadOp * ops, size_t count, int64_t * got, bool * used_async) {
    if (used_async) *used_async = false;
    if (count == 0) return true;
    if (!ops) return false;
    constexpr uint64_t kOffMax = uint64_t(std::numeric_limits<off_t>::max());
    auto valid_range = [](const DirectReadOp & op) noexcept -> bool {
        return op.offset <= kOffMax && uint64_t(op.bytes) <= kOffMax - op.offset;
    };
    auto run_fallback_op = [&](size_t i) -> int64_t {
        const DirectReadOp & op = ops[i];
        if (!op.file || !op.file->ok()) return -1;
        if (!op.bytes) return 0;
        if (!op.dst || !valid_range(op)) return -1;
        return op.file->read_direct_at(op.dst, op.bytes, op.offset);
    };
#if defined(TQLLM_HAS_IO_URING)
    DirectUring * ring_ptr = thread_uring();
    if (ring_ptr && ring_ptr->ensure() && ring_ptr->max_qd > 0) {
        DirectUring & ring = *ring_ptr;
        auto & queued = ring.queued;
        auto & fallback_idx = ring.fallback_idx;
        auto & local_res = ring.local_res;
        queued.clear();
        fallback_idx.clear();
        int64_t * res = got;
        if (!res) {
            local_res.assign(count, 0);
            res = local_res.data();
        } else {
            std::fill_n(res, count, int64_t(0));
        }
        if (queued.capacity() < count) queued.reserve(count);
        if (fallback_idx.capacity() < count) fallback_idx.reserve(count);
        bool all_ok = true;
        for (size_t i = 0; i < count; ++i) {
            const DirectReadOp & op = ops[i];
            if (!op.file || !op.file->ok()) {
                res[i] = -1;
                all_ok = false;
                continue;
            }
            if (!op.bytes) {
                res[i] = 0;
                continue;
            }
            if (!op.dst || !valid_range(op)) {
                res[i] = -1;
                all_ok = false;
                continue;
            }
            const bool aligned = (op.offset & (kDirectAlign - 1)) == 0 &&
                                 (op.bytes & (kDirectAlign - 1)) == 0 &&
                                 (reinterpret_cast<uintptr_t>(op.dst) & (kDirectAlign - 1)) == 0 &&
                                 op.bytes <= kMaxUringOpBytes;
            const int dfd = aligned ? op.file->impl_->open_direct() : -1;
            if (dfd >= 0) {
                queued.push_back({i, dfd});
            } else {
                fallback_idx.push_back(i);
            }
        }

        if (!queued.empty()) {
            // Pre-allocate all per-queued-op completion state BEFORE submitting any SQE so reap_cqes() is
            // strictly noexcept and cannot unwind while kernel O_DIRECT DMA is in flight into caller buffers.
            const size_t n_q = queued.size();
            auto & op_state = ring.op_state;
            auto & tail_got = ring.tail_got;
            op_state.assign(n_q, 0u);
            tail_got.assign(n_q, 0u);

            size_t next_sub = 0;
            int inflight = 0;
            const int max_qd = ring.max_qd;
            const uint32_t sq_entries = ring.sq_entries;
            const uint32_t sq_mask = *ring.sq_mask;
            const uint32_t cq_mask = *ring.cq_mask;
            uint32_t tail = ring_load_rlx(ring.sq_tail);
            const uint32_t dropped_before = ring_load_acq(ring.sq_dropped);
            bool ring_aborted = false;
            bool any_ring_cqe = false;
            int abort_err = 0;
            int busy_retries = 0;

            auto reap_cqes = [&]() noexcept -> int {
                int reaped = 0;
                uint32_t chead = ring_load_rlx(ring.cq_head);
                const uint32_t ctail = ring_load_acq(ring.cq_tail);
                while (chead != ctail) {
                    const struct io_uring_cqe & cqe = ring.cqes[chead & cq_mask];
                    const uint64_t udata = cqe.user_data;
                    const int32_t c_res = cqe.res;
                    ++chead;
                    if (udata >= uint64_t(n_q)) continue;
                    const size_t qidx = size_t(udata);
                    if (op_state[qidx] != 0u) continue;
                    if (inflight > 0) --inflight;
                    ++reaped;
                    const size_t op_i = queued[qidx].idx;
                    const DirectReadOp & op = ops[op_i];
                    if (c_res == int32_t(op.bytes) || c_res == 0) {
                        res[op_i] = int64_t(c_res);
                        op_state[qidx] = 1u;
                        any_ring_cqe = true;
                    } else if (c_res > 0) {
                        const size_t got_b = size_t(c_res);
                        if (got_b >= op.bytes || (got_b & (kDirectAlign - 1)) != 0) {
                            res[op_i] = int64_t(std::min(got_b, op.bytes));
                            op_state[qidx] = 1u;
                        } else {
                            // Rare page-aligned short read before EOF: finish tail via read_direct_at after drain.
                            tail_got[qidx] = got_b;
                            op_state[qidx] = 3u;
                        }
                        any_ring_cqe = true;
                    } else if (c_res == -EINTR || c_res == -EAGAIN || c_res == -EINVAL ||
                               c_res == -EOPNOTSUPP || c_res == -ECANCELED) {
                        if (c_res == -EOPNOTSUPP) g_uring_state.store(-1, std::memory_order_release);
                        op_state[qidx] = 2u;
                    } else {
                        res[op_i] = -1;
                        op_state[qidx] = 4u;
                        any_ring_cqe = true;
                        all_ok = false;
                    }
                }
                ring_store_rel(ring.cq_head, chead);
                return reaped;
            };

            auto kernel_inflight_now = [&]() noexcept -> int {
                const uint32_t unsub = tail - ring_load_acq(ring.sq_head);
                const uint32_t dropped = ring_load_acq(ring.sq_dropped) - dropped_before;
                const int sub_in = inflight - int(unsub) - int(dropped);
                return sub_in > 0 ? sub_in : 0;
            };

            while (next_sub < n_q || inflight > 0) {
                int pushed = 0;
                const uint32_t sq_head_v = ring_load_acq(ring.sq_head);
                while (next_sub < n_q && inflight < max_qd && (tail - sq_head_v) < sq_entries) {
                    const DirectUring::Queued & q = queued[next_sub];
                    const DirectReadOp & op = ops[q.idx];
                    const uint32_t slot = tail & sq_mask;
                    struct io_uring_sqe & sqe = ring.sqes[slot];
                    std::memset(&sqe, 0, sizeof(sqe));
                    sqe.opcode = IORING_OP_READ;
                    sqe.fd = q.dfd;
                    sqe.off = op.offset;
                    sqe.addr = uint64_t(reinterpret_cast<uintptr_t>(op.dst));
                    sqe.len = uint32_t(op.bytes);
                    sqe.user_data = uint64_t(next_sub);
                    ring.sq_array[slot] = slot;
                    ++tail;
                    ++pushed;
                    ++inflight;
                    ++next_sub;
                }
                if (pushed > 0) ring_store_rel(ring.sq_tail, tail);
                const uint32_t to_sub = tail - ring_load_acq(ring.sq_head);
                // Wait for a 25% completion watermark while more ops remain to amortize io_uring_enter syscalls
                // and let Linux blk_start_plug coalesce NVMe doorbells without stalling on stragglers.
                const size_t rem = n_q - next_sub;
                const unsigned watermark = std::max(1u, unsigned(max_qd / 4));
                const unsigned min_c = (rem == 0)
                    ? unsigned(inflight)
                    : std::min<unsigned>(unsigned(inflight), std::min<unsigned>(watermark, unsigned(rem)));
                const int ret = int(syscall(__NR_io_uring_enter, ring.ring_fd, unsigned(to_sub), min_c,
                                            unsigned(IORING_ENTER_GETEVENTS), static_cast<const void *>(nullptr),
                                            size_t(0)));
                const uint32_t dropped_now = ring_load_acq(ring.sq_dropped);
                if (ret < 0) {
                    const int err = errno;
                    const int reaped = reap_cqes();
                    if (dropped_now != dropped_before) {
                        abort_err = err;
                        ring_aborted = true;
                        break;
                    }
                    if (err == EINTR) continue;
                    if (err == EAGAIN || err == EBUSY) {
                        if (reaped > 0) {
                            busy_retries = 0;
                            continue;
                        }
                        const int k_in = kernel_inflight_now();
                        if (k_in > 0) {
                            // EAGAIN/EBUSY aborts submission before GETEVENTS; wait for 1 completion separately.
                            const int wret = int(syscall(__NR_io_uring_enter, ring.ring_fd, 0u, 1u,
                                                         unsigned(IORING_ENTER_GETEVENTS),
                                                         static_cast<const void *>(nullptr), size_t(0)));
                            if (reap_cqes() > 0) {
                                busy_retries = 0;
                                continue;
                            }
                            if (wret < 0 && errno != EINTR && errno != EAGAIN && errno != EBUSY) {
                                abort_err = errno;
                                ring_aborted = true;
                                break;
                            }
                        }
                        if (++busy_retries <= 32) {
                            sched_yield();
                            continue;
                        }
                    }
                    abort_err = err;
                    ring_aborted = true;
                    break;
                }
                busy_retries = 0;
                (void) reap_cqes();
                if (dropped_now != dropped_before) {
                    ring_aborted = true;
                    break;
                }
            }

            if (ring_aborted) {
                // Synchronously drain every request already consumed by the kernel BEFORE closing the ring or
                // touching caller buffers: close(ring_fd) tears down asynchronously on Linux (< 6.13) and cannot
                // stop active block-layer O_DIRECT DMA into op.dst.
                int k_in = kernel_inflight_now();
                while (k_in > 0) {
                    const int dret = int(syscall(__NR_io_uring_enter, ring.ring_fd, 0u, unsigned(k_in),
                                                 unsigned(IORING_ENTER_GETEVENTS),
                                                 static_cast<const void *>(nullptr), size_t(0)));
                    (void) reap_cqes();
                    k_in = kernel_inflight_now();
                    if (dret < 0) {
                        const int derr = errno;
                        if (derr == EINTR) continue;
                        if (derr == EAGAIN || derr == EBUSY) {
                            sched_yield();
                            continue;
                        }
#if defined(__NR_io_uring_register)
                        // Linux 6.0+ UAPI: IORING_REGISTER_SYNC_CANCEL is an enum member (not a macro), so define
                        // the fixed ABI locally so older headers compile and 6.0+ kernels execute sync cancel.
                        constexpr unsigned kIoringRegisterSyncCancel = 24u;
                        constexpr uint32_t kIoringAsyncCancelAll = 1u << 0;
                        constexpr uint32_t kIoringAsyncCancelAny = 1u << 2;
                        struct SyncCancelReg {
                            uint64_t addr;
                            int32_t fd;
                            uint32_t flags;
                            int64_t tv_sec;
                            int64_t tv_nsec;
                            uint8_t opcode;
                            uint8_t pad[7];
                            uint64_t pad2[3];
                        };
                        static_assert(sizeof(SyncCancelReg) == 64);
                        SyncCancelReg reg{};
                        reg.flags = kIoringAsyncCancelAny | kIoringAsyncCancelAll;
                        reg.tv_sec = 30;
                        (void) syscall(__NR_io_uring_register, ring.ring_fd, kIoringRegisterSyncCancel, &reg, 1u);
                        (void) reap_cqes();
                        k_in = kernel_inflight_now();
#endif
                        break;
                    }
                }
                if (k_in > 0) std::abort();  // Never return/free buffers with live kernel DMA in flight.
                ring.reset();
                ring.failed_local = true;
                if (abort_err == ENOSYS || abort_err == EPERM || abort_err == EACCES) {
                    g_uring_state.store(-1, std::memory_order_release);
                }
                for (size_t qidx = 0; qidx < n_q; ++qidx) {
                    if (op_state[qidx] == 0u) op_state[qidx] = 2u;
                }
            } else if (used_async && any_ring_cqe) {
                *used_async = true;
            }

            for (size_t qidx = 0; qidx < n_q; ++qidx) {
                const size_t op_i = queued[qidx].idx;
                if (op_state[qidx] == 3u) {
                    const DirectReadOp & op = ops[op_i];
                    const size_t got_b = tail_got[qidx];
                    const int64_t rem = op.file->read_direct_at(static_cast<char *>(op.dst) + got_b,
                                                                op.bytes - got_b, op.offset + got_b);
                    if (rem < 0) {
                        res[op_i] = -1;
                        all_ok = false;
                    } else {
                        res[op_i] = int64_t(got_b) + rem;
                    }
                } else if (op_state[qidx] == 2u) {
                    const int64_t r = run_fallback_op(op_i);
                    res[op_i] = r;
                    if (r < 0) all_ok = false;
                }
            }
        }

        for (size_t op_i : fallback_idx) {
            const int64_t r = run_fallback_op(op_i);
            res[op_i] = r;
            if (r < 0) all_ok = false;
        }
        ring.shrink_scratch_if_large();
        return all_ok;
    }
#endif
    bool all_ok = true;
    for (size_t i = 0; i < count; ++i) {
        const int64_t r = run_fallback_op(i);
        if (got) got[i] = r;
        if (r < 0) all_ok = false;
    }
    return all_ok;
}

void * load_library(const std::string & path) { return dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL); }
void * library_symbol(void * library, const char * name) { return dlsym(library, name); }
void close_library(void * library) { if (library) dlclose(library); }
std::string library_error() { const char * e = dlerror(); return e ? e : "unknown error"; }

int process_id() { return int(getpid()); }
char ** environment() {
#if defined(__APPLE__)
    return *_NSGetEnviron();
#else
    return environ;
#endif
}

static void mkdirs_0700(const std::string & dir) {
    if (dir.empty()) throw std::runtime_error("write_user_only_atomic: empty directory");
    size_t pos = (dir[0] == '/') ? 1 : 0;
    while (pos <= dir.size()) {
        const size_t slash = dir.find('/', pos);
        const std::string sub = (slash == std::string::npos) ? dir : dir.substr(0, slash);
        if (!sub.empty()) {
            struct stat pst{};
            if (stat(sub.c_str(), &pst) != 0 || !S_ISDIR(pst.st_mode)) {
                if (mkdir(sub.c_str(), 0700) != 0 && errno != EEXIST) {
                    throw std::runtime_error("mkdir " + sub + ": " + std::string(std::strerror(errno)));
                }
            }
        }
        if (slash == std::string::npos) break;
        pos = slash + 1;
    }
    struct stat st{};
    if (lstat(dir.c_str(), &st) != 0 || !S_ISDIR(st.st_mode)) {
        throw std::runtime_error("not a directory (or symlink): " + dir);
    }
    if (chmod(dir.c_str(), 0700) != 0) {
        throw std::runtime_error("chmod 0700 " + dir + ": " + std::string(std::strerror(errno)));
    }
}

void write_user_only_atomic(const std::string & dir, const std::string & filename, const std::string & content) {
    if (filename.empty() || filename.find('/') != std::string::npos) {
        throw std::runtime_error("write_user_only_atomic: invalid filename " + filename);
    }
    mkdirs_0700(dir);
    static std::atomic<uint64_t> seq{0};
    const std::string target = dir + "/" + filename;
    const std::string tmp = dir + "/." + filename + ".tmp." + std::to_string(getpid()) + "." +
                            std::to_string(seq.fetch_add(1, std::memory_order_relaxed));
    int flags = O_CREAT | O_EXCL | O_WRONLY | O_CLOEXEC;
#ifdef O_NOFOLLOW
    flags |= O_NOFOLLOW;
#endif
    const int fd = off_std_fds(open(tmp.c_str(), flags, 0600));
    if (fd < 0) {
        throw std::runtime_error("open temp " + tmp + ": " + std::string(std::strerror(errno)));
    }
    if (fchmod(fd, 0600) != 0) {
        const int err = errno;
        close(fd);
        unlink(tmp.c_str());
        throw std::runtime_error("fchmod 0600 " + tmp + ": " + std::string(std::strerror(err)));
    }
    size_t done = 0;
    while (done < content.size()) {
        const ssize_t w = write(fd, content.data() + done, content.size() - done);
        if (w < 0) {
            if (errno == EINTR) continue;
            const int err = errno;
            close(fd);
            unlink(tmp.c_str());
            throw std::runtime_error("write " + tmp + ": " + std::string(std::strerror(err)));
        }
        done += size_t(w);
    }
    if (fsync(fd) != 0) {
        const int err = errno;
        close(fd);
        unlink(tmp.c_str());
        throw std::runtime_error("fsync " + tmp + ": " + std::string(std::strerror(err)));
    }
    if (close(fd) != 0) {
        const int err = errno;
        unlink(tmp.c_str());
        throw std::runtime_error("close " + tmp + ": " + std::string(std::strerror(err)));
    }
    if (std::rename(tmp.c_str(), target.c_str()) != 0) {
        const int err = errno;
        unlink(tmp.c_str());
        throw std::runtime_error("rename " + tmp + " -> " + target + ": " + std::string(std::strerror(err)));
    }
    const int dfd = open(dir.c_str(), O_RDONLY | O_CLOEXEC);
    if (dfd >= 0) {
        (void) fsync(dfd);
        close(dfd);
    }
}

bool unlink_file(const std::string & path) noexcept {
    return !path.empty() && unlink(path.c_str()) == 0;
}

}  // namespace tqllm::os
