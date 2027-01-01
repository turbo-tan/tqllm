// The parts of an EXL3 folder no kernel reads as stored, decoded on the host: a trellis matrix as plain values, and the two
// kinds of 8-bit row tables (x3_decode.hpp has the format).
#include "hf_folder.hpp"
#include "os_file.hpp"
#include "x3_decode.hpp"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <thread>

namespace tqllm {

uint16_t hf_to_bf16(float f) { uint32_t u; std::memcpy(&u, &f, 4); return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16); }
uint16_t hf_to_f16(float f) {  // round to nearest even (dequantised values; not on the exact path)
    uint32_t u; std::memcpy(&u, &f, 4);
    const uint32_t sign = (u >> 16) & 0x8000u; int e = int((u >> 23) & 0xff) - 127; uint32_t m = u & 0x7fffffu;
    if (e > 15) return uint16_t(sign | 0x7c00u);
    if (e < -24) return uint16_t(sign);
    if (e < -14) { m |= 0x800000u; const int sh = -1 - e; uint32_t r = m >> sh; if ((m >> (sh - 1)) & 1u && ((m & ((1u << (sh - 1)) - 1)) || (r & 1u))) ++r; return uint16_t(sign | r); }
    uint32_t r = uint32_t(e + 15) << 10 | m >> 13; const uint32_t rem = m & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (r & 1u))) ++r;
    return uint16_t(sign | r);
}

void hf_check_order(const HfBlockOrder & o, uint64_t extent, const std::string & what) {
    if (o.order.empty()) return;
    if (!o.block || o.offset > extent || o.order.size() > (extent - o.offset) / o.block) throw std::runtime_error("hf: " + what + " blocks beyond the matrix");
    for (uint32_t b : o.order) if (b >= o.order.size()) throw std::runtime_error("hf: " + what + " block out of range");
}

size_t hf_warm(const std::vector<SafeTensor> & parts, int threads) {
    constexpr uint64_t kStep = uint64_t(1) << 24;
    std::vector<std::pair<size_t, uint64_t>> steps;  // one large tensor is shared by the threads too
    for (size_t i = 0; i < parts.size(); ++i) for (uint64_t at = 0; at < parts[i].bytes; at += kStep) steps.emplace_back(i, at);
    std::atomic<size_t> next{0}, done{0}; std::vector<std::thread> pool;
    for (int i = 0; i < std::max(1, threads); ++i) pool.emplace_back([&] {
        std::vector<char> buf(static_cast<size_t>(kStep));
        std::unique_ptr<os::ReadFile> file; std::string open;
        for (size_t j; (j = next++) < steps.size();) {
            const SafeTensor & p = parts[steps[j].first];
            if (!file || open != p.file) { file = std::make_unique<os::ReadFile>(p.file); open = p.file; }
            if (!file->ok()) continue;
            const int64_t r = file->read_at(buf.data(), size_t(std::min(kStep, p.bytes - steps[j].second)), p.begin + steps[j].second);
            if (r > 0) done += size_t(r);
        }
    });
    for (auto & t : pool) t.join();
    return done;
}

std::function<std::vector<char>()> hf_reorder_columns(std::function<std::vector<char>()> make, HfBlockOrder cols, uint64_t n, uint64_t es) {
    hf_check_order(cols, n, "column");
    return [make = std::move(make), cols = std::move(cols), n, es] {
        auto v = make();
        const size_t row = size_t(n * es), at = size_t(cols.offset * es), block = size_t(cols.block * es);
        std::vector<char> old(row);
        for (size_t r = 0; r + row <= v.size(); r += row) {
            std::memcpy(old.data(), v.data() + r, row);
            for (size_t b = 0; b < cols.order.size(); ++b) std::memcpy(v.data() + r + at + b * block, old.data() + at + cols.order[b] * block, block);
        }
        return v;
    };
}

GgufTensor HfFolder::trellis_values(const std::string & m, uint32_t type, const HfBlockOrder & row_order, const HfBlockOrder & col_order,
                                    uint64_t row0, uint64_t nrows) const {
    if (!has(m + ".mul1")) throw std::runtime_error("hf: " + m + " is a trellis matrix without the mul1 codebook marker");
    const SafeTensor tr = at(m + ".trellis"), suh = at(m + ".suh"), svh = at(m + ".svh");
    if (tr.dtype != "I16" || tr.shape.size() != 3 || suh.dtype != "F16" || svh.dtype != "F16")
        throw std::runtime_error("hf: " + m + " trellis / suh / svh dtype");
    const uint64_t cols = tr.shape[0] * 16, rows = tr.shape[1] * 16, words = tr.shape[2], n = nrows ? nrows : rows - row0;
    if (!cols || !rows || cols % 128 || rows % 128 || words % 8 || words < 16 || words > 128 || suh.bytes != cols * 2 ||
        svh.bytes != rows * 2 || tr.bytes != cols / 16 * (rows / 16) * words * 2 || row0 > rows || n > rows - row0)
        throw std::runtime_error("hf: " + m + " trellis shape");
    hf_check_order(row_order, rows, m + " row"); hf_check_order(col_order, cols, m + " column");
    const uint64_t es = type == GGML_F32 ? 4 : 2;
    GgufTensor t; t.type = type; t.ne = {cols, n}; t.bytes = cols * n * es;
    t.make = [=] {
        const auto T = safetensors_read(tr), U = safetensors_read(suh), V = safetensors_read(svh);
        auto source = [](const HfBlockOrder & o, uint64_t i) -> uint64_t {  // element i of the result is stored element ..
            if (o.order.empty() || i < o.offset || (i - o.offset) / o.block >= o.order.size()) return i;
            return o.offset + uint64_t(o.order[(i - o.offset) / o.block]) * o.block + (i - o.offset) % o.block;
        };
        std::vector<uint64_t> from(cols); for (uint64_t c = 0; c < cols; ++c) from[c] = source(col_order, c);
        std::vector<std::vector<uint64_t>> to(rows / 128);  // stored 128-row block -> result rows it holds
        for (uint64_t r = 0; r < n; ++r) to[source(row_order, row0 + r) / 128].push_back(r);
        std::vector<char> out(size_t(cols * n * es));
        std::atomic<size_t> next{0}; std::vector<std::thread> pool;
        for (unsigned i = 0; i < std::max(1u, std::min(16u, std::thread::hardware_concurrency())); ++i) pool.emplace_back([&] {
            std::vector<float> f(128 * cols);
            for (size_t b; (b = next++) < to.size();) {
                if (to[b].empty()) continue;
                x3dec::rows128(reinterpret_cast<const uint16_t *>(T.data()), reinterpret_cast<const uint16_t *>(U.data()),
                               reinterpret_cast<const uint16_t *>(V.data()), int(rows), int(cols), int(words), int(b), f.data());
                for (uint64_t r : to[b]) {
                    const float * src = f.data() + (source(row_order, row0 + r) % 128) * cols; char * dst = out.data() + r * cols * es;
                    for (uint64_t c = 0; c < cols; ++c) {
                        const float v = src[from[c]];
                        if (type == GGML_F32) std::memcpy(dst + 4 * c, &v, 4);
                        else { const uint16_t h = type == GGML_BF16 ? hf_to_bf16(v) : hf_to_f16(v); std::memcpy(dst + 2 * c, &h, 2); }
                    }
                }
            }
        });
        for (auto & th : pool) th.join();
        return out;
    };
    return t;
}

GgufTensor HfFolder::rotated_table(const std::string & m, uint64_t cols) const {
    const SafeTensor tr = at(m + ".trellis"), sg = at(m + ".signs");
    constexpr uint64_t kGroup = 256;
    if (sg.dtype != "F16" || !sg.bytes || sg.bytes % (kGroup * 2))
        throw std::runtime_error("hf: " + m + ".signs is not F16 groups of 256");
    const uint64_t groups = sg.bytes / (kGroup * 2);
    const bool sg_2d = sg.shape.size() == 2 && sg.shape[0] == groups && sg.shape[1] == kGroup;
    const bool sg_1d = sg.shape.size() == 1 && sg.shape[0] == groups * kGroup;
    if ((!sg_2d && !sg_1d) || groups > std::numeric_limits<uint64_t>::max() / kGroup)
        throw std::runtime_error("hf: " + m + ".signs shape mismatch");
    if (tr.dtype != "I16" || tr.shape.size() != 2 || !tr.shape[0] || !tr.shape[1] || tr.shape[1] % groups)
        throw std::runtime_error("hf: " + m + ".trellis is not a rotated EXL3 table");
    if (tr.shape[1] > std::numeric_limits<uint64_t>::max() / 2)
        throw std::runtime_error("hf: " + m + " trellis row width overflow");
    const uint64_t rows = tr.shape[0], words = tr.shape[1] / groups, stride = tr.shape[1] * 2;
    if (words < 17 || words > 129 || (words - 1) % 16 != 0)
        throw std::runtime_error("hf: " + m + ".trellis width is not a K 1..8 rotated table");
    const int k = int((words - 1) / 16);
    const uint64_t full_cols = groups * kGroup;
    if (tr.bytes / stride != rows || tr.bytes % stride)
        throw std::runtime_error("hf: " + m + " trellis size mismatch");
    if (cols && (cols > full_cols || (groups - 1) * kGroup >= cols))
        throw std::runtime_error("hf: " + m + " requested cols does not match rotated table groups");
    const uint64_t out_cols = cols ? cols : full_cols;
    if (rows > std::numeric_limits<uint64_t>::max() / out_cols / 4)
        throw std::runtime_error("hf: " + m + " decoded table byte size overflow");
    auto file = std::make_shared<os::MappedFile>(tr.file);
    if (tr.begin > file->size() || tr.bytes > file->size() - tr.begin)
        throw std::runtime_error("hf: " + m + " ends before its data");
    file->advise_random();  // read row by row: a fault must not pull the read-ahead around it
    auto signs = std::make_shared<std::vector<char>>(safetensors_read(sg));
    GgufTensor t; t.type = GGML_F32; t.ne = {out_cols, rows}; t.bytes = rows * out_cols * 4; t.file = tr.file;
    t.gather = [=, begin = tr.begin](const std::vector<uint64_t> & want, float * out) {
        std::vector<uint16_t> row(stride / 2);
        float grp[kGroup];
        for (size_t i = 0; i < want.size(); ++i) {
            if (want[i] >= rows) throw std::runtime_error("hf: token table row out of range");
            std::memcpy(row.data(), file->data() + begin + want[i] * stride, size_t(stride));
            for (uint64_t g = 0; g < groups; ++g) {
                x3dec::rotated_row(row.data() + g * words,
                                   reinterpret_cast<const uint16_t *>(signs->data()) + g * kGroup,
                                   grp, k);
                const uint64_t off = g * kGroup;
                const uint64_t take = std::min<uint64_t>(kGroup, out_cols - off);
                std::memcpy(out + i * out_cols + off, grp, size_t(take * sizeof(float)));
            }
        }
    };
    t.make = [gather = t.gather, rows, out_cols] {
        std::vector<uint64_t> all(static_cast<size_t>(rows)); for (uint64_t r = 0; r < rows; ++r) all[size_t(r)] = r;
        std::vector<char> out(size_t(rows * out_cols * 4)); gather(all, reinterpret_cast<float *>(out.data()));
        return out;
    };
    return t;
}

GgufTensor HfFolder::ng8_table(const std::string & file, const std::string & prefix) const {
    const auto index = [&] {
        try { return safetensors_index_file(dir_ / file); }
        catch (const std::exception & e) { throw std::runtime_error("hf: " + file + ": " + e.what()); }
    }();
    auto get = [&](const std::string & n) -> const SafeTensor & {
        const auto it = index.find(prefix + n);
        if (it == index.end()) throw std::runtime_error("hf: " + file + " has no " + prefix + n);
        return it->second;
    };
    const SafeTensor & hb = get("head_bias"), & ho = get("head_offsets");
    if (hb.dtype != "F16" || hb.shape.size() != 2 || hb.shape[1] != 128 || !hb.shape[0] || hb.bytes != hb.shape[0] * 256 || ho.dtype != "I64" || ho.bytes != hb.shape[0] * 8)
        throw std::runtime_error("hf: " + file + " head_bias / head_offsets");
    auto shards = std::make_shared<std::vector<SafeTensor>>();
    uint64_t rows = 0;
    for (int i = 0; index.count(prefix + "shard_" + std::to_string(i) + ".trellis"); ++i) {
        const SafeTensor & s = get("shard_" + std::to_string(i) + ".trellis");
        if (s.dtype != "I16" || s.shape.size() != 2 || s.shape[1] != 65 || !s.shape[0] || s.bytes / 130 != s.shape[0] || s.bytes % 130 || (i && s.shape != shards->front().shape))
            throw std::runtime_error("hf: " + file + " is not a K8 row table");
        shards->push_back(s); rows += s.shape[0];
    }
    if (shards->empty()) throw std::runtime_error("hf: " + file + " holds no shard");
    auto bias = std::make_shared<std::vector<char>>(safetensors_read(hb));
    const auto raw = safetensors_read(ho);
    auto offsets = std::make_shared<std::vector<uint64_t>>(raw.size() / 8); std::memcpy(offsets->data(), raw.data(), raw.size());
    if (offsets->front() || offsets->back() >= rows || std::adjacent_find(offsets->begin(), offsets->end(), std::greater_equal<>()) != offsets->end())
        throw std::runtime_error("hf: " + file + " head_offsets do not rise from 0 to a row of the table");
    auto map = std::make_shared<os::MappedFile>((dir_ / file).string());
    for (const SafeTensor & s : *shards)
        if (s.begin > map->size() || s.bytes > map->size() - s.begin) throw std::runtime_error("hf: " + file + " ends before its data");
    map->advise_random();
    GgufTensor t; t.type = GGML_F16; t.ne = {128, rows}; t.bytes = rows * 130;  // the stored size
    t.gather = [=](const std::vector<uint64_t> & want, float * out) {
        const uint64_t per = shards->front().shape[0];
        for (size_t i = 0; i < want.size(); ++i) {
            if (want[i] >= rows) throw std::runtime_error("hf: " + file + " row out of range");
            const size_t head = size_t(std::upper_bound(offsets->begin(), offsets->end(), want[i]) - offsets->begin()) - 1;
            uint16_t row[65]; std::memcpy(row, map->data() + (*shards)[want[i] / per].begin + want[i] % per * 130, 130);
            x3dec::ng8_row(row, reinterpret_cast<const uint16_t *>(bias->data()) + head * 128, out + i * 128);
        }
    };
    t.warm = [shards](int threads) { return hf_warm(*shards, threads); };
    t.make = []() -> std::vector<char> { throw std::runtime_error("hf: a row-gathered table is read by row (gather_rows), not whole"); };
    return t;
}

}  // namespace tqllm
