// MappedFile::shared_pages: the pages a device pins stay mapped after the MappedFile is gone, on every system (os_file.hpp).
#include "core/platform/os_file.hpp"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <utility>
#include <vector>

int main() {
    using namespace tqllm;
    int fails = 0;
    const auto expect = [&](bool ok, const char * what) { if (!ok) { std::printf("FAIL %s\n", what); std::fflush(stdout); ++fails; } };
    // 300,000 bytes: the last page is cut, and offsets lie on both sides of Windows' 64 KB view boundary
    const std::string path = "shared_pages_test.bin";
    std::vector<unsigned char> want(300000);
    for (size_t i = 0; i < want.size(); ++i) want[i] = (unsigned char) ((i * 131) >> 3);
    if (std::FILE * f = std::fopen(path.c_str(), "wb")) {
        const bool ok = std::fwrite(want.data(), 1, want.size(), f) == want.size();
        std::fclose(f);
        if (!ok) return 1;
    } else return 1;
    const size_t page = os::page_size();
    for (const auto & [offset, bytes] : {std::pair<size_t, size_t>{0, 300000}, {5, 100}, {70001, 9000}, {131072, 65536}, {299000, 1000}}) {
        os::MappedFile::SharedPages p;
        {
            const auto file = std::make_unique<os::MappedFile>(path);
            p = file->shared_pages(offset, bytes);
            expect(p.base && p.base.get() != file->data() + offset / page * page, "a mapping of its own");
            expect(!file->shared_pages(offset, want.size() - offset + 1).base, "past the end: none");
        }
        if (!p.base) continue;
        expect(uintptr_t(p.base.get()) % page == 0 && p.size % page == 0 && p.data == p.base.get() + offset % page &&
                   p.data + bytes <= p.base.get() + p.size && p.size < offset % page + bytes + page, "whole pages around the bytes");
        expect(std::equal(want.begin() + ptrdiff_t(offset), want.begin() + ptrdiff_t(offset + bytes), (const unsigned char *) p.data),
               "the bytes are read after the file object is gone");
    }
    expect(std::remove(path.c_str()) == 0, "nothing holds the file once the pages are released");
    std::printf("shared pages: %s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
