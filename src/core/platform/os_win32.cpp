#include "os_file.hpp"

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <process.h>
#include <stdlib.h>
#include <stdexcept>

namespace tqllm::os {
namespace {
std::wstring wide(const std::string & s) {
    if (s.empty()) return {};
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), int(s.size()), nullptr, 0);
    std::wstring w(size_t(n), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), int(s.size()), w.data(), n);
    return w;
}
std::string message(DWORD code) {
    char * text = nullptr;
    const DWORD n = FormatMessageA(FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS,
                                   nullptr, code, 0, reinterpret_cast<char *>(&text), 0, nullptr);
    std::string r = n ? std::string(text, n) : "error " + std::to_string(code);
    if (text) LocalFree(text);
    while (!r.empty() && (r.back() == '\n' || r.back() == '\r' || r.back() == ' ')) r.pop_back();
    return r;
}
HANDLE open_read(const std::string & path) {
    return CreateFileW(wide(path).c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
                       FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS, nullptr);
}
DWORD g_library_error = 0;
}  // namespace

size_t page_size() {
    SYSTEM_INFO info{};
    GetSystemInfo(&info);
    return size_t(info.dwPageSize);
}
size_t physical_ram_bytes() {
    MEMORYSTATUSEX m{};
    m.dwLength = sizeof(m);
    return GlobalMemoryStatusEx(&m) ? size_t(m.ullTotalPhys) : 0;
}
size_t available_ram_bytes() {
    MEMORYSTATUSEX m{};
    m.dwLength = sizeof(m);
    return GlobalMemoryStatusEx(&m) ? size_t(m.ullAvailPhys) : 0;
}

struct MappedFile::Impl { HANDLE file = INVALID_HANDLE_VALUE, mapping = nullptr; };

MappedFile::MappedFile(const std::string & path) : path_(path), impl_(std::make_unique<Impl>()) {
    impl_->file = open_read(path);
    if (impl_->file == INVALID_HANDLE_VALUE) throw std::runtime_error("map open " + path + ": " + message(GetLastError()));
    LARGE_INTEGER bytes{};
    if (!GetFileSizeEx(impl_->file, &bytes) || bytes.QuadPart <= 0) {
        CloseHandle(impl_->file);
        throw std::runtime_error("map " + path + ": invalid file size");
    }
    size_ = size_t(bytes.QuadPart);
    impl_->mapping = CreateFileMappingW(impl_->file, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!impl_->mapping) {
        const DWORD e = GetLastError();
        CloseHandle(impl_->file);
        throw std::runtime_error("map " + path + ": " + message(e));
    }
    data_ = static_cast<const char *>(MapViewOfFile(impl_->mapping, FILE_MAP_READ, 0, 0, 0));
    if (!data_) {
        const DWORD e = GetLastError();
        CloseHandle(impl_->mapping);
        CloseHandle(impl_->file);
        throw std::runtime_error("map view " + path + ": " + message(e));
    }
}
MappedFile::~MappedFile() {
    if (data_) UnmapViewOfFile(data_);
    if (impl_ && impl_->mapping) CloseHandle(impl_->mapping);
    if (impl_ && impl_->file != INVALID_HANDLE_VALUE) CloseHandle(impl_->file);
}
bool MappedFile::drop(size_t offset, size_t bytes) const noexcept {
    if (offset > size_ || bytes > size_ - offset) return false;
    if (!bytes) return true;
    const size_t page = page_size();
    const size_t start = (offset + page - 1) / page * page, stop = (offset + bytes) / page * page;
    if (stop <= start) return true;
    // a read-only file view: unlocking drops the pages from this process's working set (the standby list keeps them
    // cached until the memory is needed, like Linux's page cache after MADV_DONTNEED)
    VirtualUnlock(const_cast<char *>(data_) + start, stop - start);
    return true;
}
void MappedFile::advise_random() const noexcept {}
void MappedFile::advise_random(size_t, size_t) const noexcept {}
void MappedFile::prefetch(size_t, size_t) const noexcept {}
void MappedFile::advise_willneed(size_t, size_t) const noexcept {}
MappedFile::SharedPages MappedFile::shared_pages(size_t offset, size_t bytes) const noexcept {
    if (!bytes || offset > size_ || bytes > size_ - offset) return {};
    const size_t page = page_size(), start = offset / page * page, len = (offset - start + bytes + page - 1) / page * page;
    // a view of its own, which outlives this MappedFile and its handles; views start on the allocation granularity (64 KB),
    // which is coarser than a page, and must not reach past the end of the file
    SYSTEM_INFO info{};
    GetSystemInfo(&info);
    const size_t from = start / info.dwAllocationGranularity * info.dwAllocationGranularity;
    const void * view = MapViewOfFile(impl_->mapping, FILE_MAP_READ, DWORD(uint64_t(from) >> 32), DWORD(from & 0xffffffffu), std::min(start + len, size_) - from);
    if (!view) return {};
    try {
        const std::shared_ptr<const void> owner(view, [](const void * v) { UnmapViewOfFile(v); });
        const char * base = static_cast<const char *>(view) + (start - from);
        return {std::shared_ptr<const char>(owner, base), len, base + (offset - start)};
    } catch (...) { return {}; }  // shared_ptr has unmapped it
}

struct ReadFile::Impl { HANDLE file = INVALID_HANDLE_VALUE; };
ReadFile::ReadFile(const std::string & path) : impl_(std::make_unique<Impl>()) { impl_->file = open_read(path); }
ReadFile::~ReadFile() { if (impl_->file != INVALID_HANDLE_VALUE) CloseHandle(impl_->file); }
bool ReadFile::ok() const { return impl_->file != INVALID_HANDLE_VALUE; }
bool ReadFile::direct_io_available() const noexcept { return false; }
void ReadFile::advise_random() const noexcept {}  // open_read already requests random access
int64_t ReadFile::read_at(void * dst, size_t bytes, uint64_t offset) const {
    char * out = static_cast<char *>(dst);
    int64_t total = 0;
    while (bytes) {  // ReadFile takes a DWORD count: read in chunks; OVERLAPPED carries the offset (thread-safe)
        const DWORD want = DWORD(bytes > (size_t(1) << 30) ? (size_t(1) << 30) : bytes);
        OVERLAPPED at{};
        at.Offset = DWORD(offset & 0xffffffffu);
        at.OffsetHigh = DWORD(offset >> 32);
        DWORD got = 0;
        if (!::ReadFile(impl_->file, out, want, &got, &at)) return GetLastError() == ERROR_HANDLE_EOF ? total : -1;
        if (!got) break;
        total += got; out += got; bytes -= got; offset += got;
    }
    return total;
}
int64_t ReadFile::read_direct_at(void * dst, size_t bytes, uint64_t offset, bool) const {
    return read_at(dst, bytes, offset);
}
bool ReadFile::drop_cache(uint64_t, uint64_t) const noexcept { return false; }

bool read_direct_batch_available() noexcept { return false; }

bool read_direct_batch(const DirectReadOp * ops, size_t count, int64_t * got, bool * used_async) {
    if (used_async) *used_async = false;
    if (count == 0) return true;
    if (!ops) return false;
    bool all_ok = true;
    for (size_t i = 0; i < count; ++i) {
        const DirectReadOp & op = ops[i];
        int64_t r = -1;
        if (op.file && op.file->ok()) {
            r = (op.bytes == 0) ? 0 : (op.dst ? op.file->read_direct_at(op.dst, op.bytes, op.offset) : -1);
        }
        if (got) got[i] = r;
        if (r < 0) all_ok = false;
    }
    return all_ok;
}

void * load_library(const std::string & path) {
    HMODULE h = LoadLibraryW(wide(path).c_str());
    g_library_error = h ? 0 : GetLastError();
    return reinterpret_cast<void *>(h);
}
void * library_symbol(void * library, const char * name) {
    FARPROC f = GetProcAddress(reinterpret_cast<HMODULE>(library), name);
    g_library_error = f ? 0 : GetLastError();
    return reinterpret_cast<void *>(f);
}
void close_library(void * library) { if (library) FreeLibrary(reinterpret_cast<HMODULE>(library)); }
std::string library_error() { return g_library_error ? message(g_library_error) : "unknown error"; }

int process_id() { return _getpid(); }
char ** environment() { return _environ; }

void write_user_only_atomic(const std::string & dir, const std::string & filename, const std::string & content) {
    if (dir.empty() || filename.empty() || filename.find('/') != std::string::npos || filename.find('\\') != std::string::npos) {
        throw std::runtime_error("write_user_only_atomic: invalid path");
    }
    for (size_t i = 0; i <= dir.size(); ++i) {
        if (i == dir.size() || dir[i] == '/' || dir[i] == '\\') {
            const std::string sub = dir.substr(0, i);
            if (sub.empty() || (sub.size() == 2 && sub[1] == ':')) continue;
            const std::wstring wsub = wide(sub);
            const DWORD attr = GetFileAttributesW(wsub.c_str());
            if (attr != INVALID_FILE_ATTRIBUTES && (attr & FILE_ATTRIBUTE_DIRECTORY) != 0) continue;
            if (!CreateDirectoryW(wsub.c_str(), nullptr)) {
                const DWORD e = GetLastError();
                if (e != ERROR_ALREADY_EXISTS) throw std::runtime_error("mkdir " + sub + ": " + message(e));
            }
        }
    }
    static std::atomic<uint64_t> seq{0};
    const std::string target = dir + "/" + filename;
    const std::string tmp = dir + "/." + filename + ".tmp." + std::to_string(_getpid()) + "." +
                            std::to_string(seq.fetch_add(1, std::memory_order_relaxed));
    HANDLE h = CreateFileW(wide(tmp).c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) throw std::runtime_error("open temp " + tmp + ": " + message(GetLastError()));
    size_t done = 0;
    while (done < content.size()) {
        const DWORD want = DWORD(content.size() - done > (1u << 28) ? (1u << 28) : (content.size() - done));
        DWORD wrote = 0;
        if (!WriteFile(h, content.data() + done, want, &wrote, nullptr)) {
            const DWORD e = GetLastError();
            CloseHandle(h);
            DeleteFileW(wide(tmp).c_str());
            throw std::runtime_error("write " + tmp + ": " + message(e));
        }
        done += size_t(wrote);
    }
    if (!FlushFileBuffers(h)) {
        const DWORD e = GetLastError();
        CloseHandle(h);
        DeleteFileW(wide(tmp).c_str());
        throw std::runtime_error("flush " + tmp + ": " + message(e));
    }
    CloseHandle(h);
    if (!MoveFileExW(wide(tmp).c_str(), wide(target).c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        const DWORD e = GetLastError();
        DeleteFileW(wide(tmp).c_str());
        throw std::runtime_error("rename " + tmp + " -> " + target + ": " + message(e));
    }
}

bool unlink_file(const std::string & path) noexcept {
    try {
        return !path.empty() && DeleteFileW(wide(path).c_str()) != 0;
    } catch (...) {
        return false;
    }
}

void copy_nontemporal(void * dst, const void * src, size_t bytes) noexcept {
    if (dst && src && bytes > 0 && dst != src) std::memmove(dst, src, bytes);
}

}  // namespace tqllm::os
