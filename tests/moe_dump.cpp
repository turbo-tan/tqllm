// The expert capture file layout (TQLLM_DEBUG=moe_dump:A-B:DIR), as the expert quantisers read it. No CUDA.
#include "src/experts/moe_dump.hpp"

#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <thread>
#include <vector>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

static bool refused(const char * text) {
    try { tqllm::parse_moe_dump(text); } catch (const std::invalid_argument &) { return true; }
    return false;
}
static std::vector<char> read(const std::filesystem::path & p) {
    std::ifstream f(p, std::ios::binary);
    return {std::istreambuf_iterator<char>(f), {}};
}
template <typename T> static void append(std::vector<char> & out, const std::vector<T> & v) {
    const char * p = reinterpret_cast<const char *>(v.data());
    out.insert(out.end(), p, p + v.size() * sizeof(T));
}

int main() {
    const auto range = tqllm::parse_moe_dump("3-5:/a/b"), one = tqllm::parse_moe_dump("0:/c:d");
    CHECK(range.first == 3 && range.last == 5 && range.dir == "/a/b");
    CHECK(one.first == 0 && one.last == 0 && one.dir == "/c:d");
    CHECK(refused("/dir") && refused("5-3:/dir") && refused("1-2:"));
    CHECK(!tqllm::MoeDump(tqllm::parse_moe_dump("")).on());

    const auto dir = std::filesystem::temp_directory_path() / ("tqllm-moe-dump-" + std::to_string(std::hash<const void *>{}(&fails)));
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    const std::vector<uint16_t> x = {1, 2, 3, 4, 5, 6}, x2 = {7, 8, 9};
    const std::vector<int32_t> ids = {4, 1, 0, 2}, ids2 = {3, 5};
    const std::vector<float> w = {0.5f, 0.25f, 0.75f, 0.125f}, w2 = {1.5f, 2.5f}, shared = {0.1f, 0.2f};
    {
        tqllm::MoeDump d({3, 5, dir.string()});
        CHECK(d.on() && !d.wants(2) && d.wants(3) && d.wants(5) && !d.wants(6) && !d.wants(-1));
        d.write(4, 2, 3, 2, x.data(), ids.data(), w.data(), shared.data());
        d.write(4, 1, 3, 2, x2.data(), ids2.data(), w2.data(), nullptr);
    }
    std::vector<char> rows, routes;
    append(rows, x);
    append(rows, x2);
    append(routes, std::vector<int32_t>{2});
    append(routes, ids);
    append(routes, w);
    append(routes, shared);
    append(routes, std::vector<int32_t>{1});
    append(routes, ids2);
    append(routes, w2);
    append(routes, std::vector<float>{1.0f});
    CHECK(read(dir / "L4.x16") == rows);
    CHECK(read(dir / "L4.rt") == routes);

    // Retry after .rt open failure: L3.rt is a directory so .rt fails after .x16 opens; no null handle is cached.
    {
        const auto rt_dir = dir / "L3.rt";
        std::filesystem::create_directories(rt_dir);
        tqllm::MoeDump d({3, 5, dir.string()});
        bool threw = false;
        try {
            d.write(3, 2, 3, 2, x.data(), ids.data(), w.data(), shared.data());
        } catch (const std::runtime_error &) {
            threw = true;
        }
        CHECK(threw);
        std::filesystem::remove_all(rt_dir);
        d.write(3, 2, 3, 2, x.data(), ids.data(), w.data(), shared.data());
        d.write(3, 1, 3, 2, x2.data(), ids2.data(), w2.data(), nullptr);
    }
    CHECK(read(dir / "L3.x16") == rows);
    CHECK(read(dir / "L3.rt") == routes);

    // Concurrent disjoint-layer writers (including a pre-warmed first range) share only the immutable spec.
    {
        const auto tdir = dir / "split";
        std::filesystem::create_directories(tdir);
        const tqllm::MoeDumpSpec shared_spec = tqllm::parse_moe_dump("0-5:" + tdir.string());
        tqllm::MoeDump d0(shared_spec), d1(shared_spec), d2(shared_spec);
        // Warm layer 0 on d0 before concurrent writes begin.
        d0.write(0, 2, 3, 2, x.data(), ids.data(), w.data(), shared.data());
        std::vector<const tqllm::MoeDumpSpec *> specs(3, nullptr);
        auto run_rank = [&](size_t idx, tqllm::MoeDump & writer, int l_a, int l_b) {
            specs[idx] = &tqllm::moe_dump_spec();
            for (int iter = 0; iter < 8; ++iter) {
                writer.write(l_a, 1, 3, 2, x2.data(), ids2.data(), w2.data(), nullptr);
                writer.write(l_b, 2, 3, 2, x.data(), ids.data(), w.data(), shared.data());
            }
        };
        std::thread t0(run_rank, 0, std::ref(d0), 0, 1);
        std::thread t1(run_rank, 1, std::ref(d1), 2, 3);
        std::thread t2(run_rank, 2, std::ref(d2), 4, 5);
        t0.join();
        t1.join();
        t2.join();
        const tqllm::MoeDumpSpec * expected_spec = &tqllm::moe_dump_spec();
        for (const tqllm::MoeDumpSpec * sp : specs) CHECK(sp == expected_spec);
        CHECK(read(tdir / "L0.x16").size() == 2 * 3 * 2 + 8 * 1 * 3 * 2);
        CHECK(read(tdir / "L1.x16").size() == 8 * 2 * 3 * 2);
        CHECK(read(tdir / "L2.x16").size() == 8 * 1 * 3 * 2);
        CHECK(read(tdir / "L3.x16").size() == 8 * 2 * 3 * 2);
        CHECK(read(tdir / "L4.x16").size() == 8 * 1 * 3 * 2);
        CHECK(read(tdir / "L5.x16").size() == 8 * 2 * 3 * 2);
    }

    std::filesystem::remove_all(dir);
    if (fails) return 1;
    std::puts("moe_dump: ok");
    return 0;
}
