#include "os_file.hpp"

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
    impl_->fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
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

struct ReadFile::Impl {
    int fd = -1;
#if defined(__linux__) && defined(O_DIRECT)
    std::string path;
    mutable std::once_flag direct_once;
    mutable std::atomic<int> direct_fd{-1};
#endif
};
ReadFile::ReadFile(const std::string & path) : impl_(std::make_unique<Impl>()) {
    impl_->fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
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
    std::call_once(impl_->direct_once, [&] {
        const int dfd = open(impl_->path.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
        if (dfd < 0) return;
        struct stat st0{}, st1{};
        if (fstat(impl_->fd, &st0) == 0 && fstat(dfd, &st1) == 0 &&
            st0.st_dev == st1.st_dev && st0.st_ino == st1.st_ino) {
            impl_->direct_fd.store(dfd, std::memory_order_release);
        } else {
            close(dfd);
        }
    });
    const int dfd = impl_->direct_fd.load(std::memory_order_acquire);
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
    const int fd = open(tmp.c_str(), flags, 0600);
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
