#include "hf_folder.hpp"
#include "hf_mxfp4.hpp"
#include "os_file.hpp"
#include "hf_arch.hpp"
#include "fitq_codec.hpp"
#include "fitq_file.hpp"
#include "fitq_v2.hpp"
#include "x3_record.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <cstring>
#if defined(_WIN32)
#include <malloc.h>
#endif
#include <limits>
#include <memory>
#include <mutex>
#include <thread>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace tqllm {

namespace {

namespace fs = std::filesystem;

std::string slurp(const fs::path & p) {
    std::error_code ec;
    if (!fs::is_regular_file(p, ec)) throw std::runtime_error("hf: cannot read " + p.string());
    std::ifstream in(p, std::ios::binary);
    if (!in) throw std::runtime_error("hf: cannot read " + p.string());
    std::stringstream ss;
    ss << in.rdbuf();
    if (in.bad()) throw std::runtime_error("hf: cannot read " + p.string());
    return ss.str();
}

inline uint64_t pack_disk_key(uint32_t shard_rank, uint64_t begin) noexcept {
    return (uint64_t(shard_rank) << 40) | ((begin >> 8) & ((uint64_t(1) << 40) - 1u));
}

template <class Range, class FileFn, class BeginFn>
std::shared_ptr<const std::vector<uint64_t>> make_slice_disk_order(const Range & items, FileFn && file_of,
                                                                   BeginFn && begin_of) {
    std::map<std::string, uint32_t> file_rank;
    for (const auto & item : items) file_rank.emplace(file_of(item), 0u);
    uint32_t rk = 0;
    for (auto & kv : file_rank) kv.second = rk++;
    auto keys = std::make_shared<std::vector<uint64_t>>(items.size(), 0u);
    for (size_t e = 0; e < items.size(); ++e) {
        (*keys)[e] = pack_disk_key(file_rank[file_of(items[e])], begin_of(items[e]));
    }
    return keys;
}

const Json & need(const Json & o, const std::string & k) {
    const Json * v = o.get(k);
    if (!v) throw std::runtime_error("hf: no '" + k + "'");
    return *v;
}

GgufTensor range(const SafeTensor & s, uint32_t type, std::vector<uint64_t> ne) {
    uint64_t blk_e = 0, blk_b = 0;
    if (gguf_block_layout(type, blk_e, blk_b)) {
        uint64_t elems = 1;
        for (uint64_t d : ne) {
            if (d > 0 && elems > std::numeric_limits<uint64_t>::max() / d)
                throw std::runtime_error("hf: tensor element count overflow in " + s.file);
            elems *= d;
        }
        if ((elems % blk_e) != 0 || (elems / blk_e) > std::numeric_limits<uint64_t>::max() / blk_b ||
            (elems / blk_e) * blk_b != s.bytes) {
            throw std::runtime_error("hf: tensor payload size mismatch in " + s.file);
        }
    }
    GgufTensor t;
    t.type = type;
    t.ne = std::move(ne);
    t.file = s.file;
    t.offset = s.begin;
    t.bytes = s.bytes;
    return t;
}

uint32_t type_of(const SafeTensor & s) {
    if (s.dtype == "BF16") return GGML_BF16;
    if (s.dtype == "F16") return GGML_F16;
    if (s.dtype == "F32") return GGML_F32;
    throw std::runtime_error("hf: tensor dtype " + s.dtype + " is stored in an encoding the loader does not read as is");
}

float bf16_value(uint16_t v) { uint32_t u = uint32_t(v) << 16; float f; std::memcpy(&f, &u, 4); return f; }
float f16_value(uint16_t h) {
    const uint32_t s = uint32_t(h >> 15) << 31, e = (h >> 10) & 31, m = h & 1023;
    uint32_t u;
    if (e == 0) { if (!m) u = s; else { float f = std::ldexp(float(m), -24); std::memcpy(&u, &f, 4); u |= s; } }
    else if (e == 31) u = s | 0x7f800000u | (m << 13);
    else u = s | ((e + 112) << 23) | (m << 13);
    float f; std::memcpy(&f, &u, 4); return f;
}
float e4m3_value(uint8_t b) {
    const int s = b >> 7, e = (b >> 3) & 15, m = b & 7;
    const float v = e == 15 && m == 7 ? NAN : e == 0 ? m / 8.0f * std::ldexp(1.0f, -6) : (1 + m / 8.0f) * std::ldexp(1.0f, e - 7);
    return s ? -v : v;
}

struct X3SliceMeta {
    SafeTensor tr, suh, svh;
    X3Record rec;
    uint64_t bytes = 0;
};

X3SliceMeta make_x3_slice_meta(const HfFolder & h, const std::string & m) {
    const auto & tr = h.at(m + ".trellis");
    if (!h.has(m + ".mul1")) throw std::runtime_error("hf: " + m + " is a trellis matrix without the mul1 codebook marker");
    if (tr.dtype != "I16" || tr.shape.size() != 3 || tr.shape[0] == 0 || tr.shape[1] == 0 || tr.shape[2] == 0)
        throw std::runtime_error("hf: " + m + ".trellis is not non-empty I16 [k/16][n/16][16K]");
    constexpr uint64_t kMaxTiles = std::numeric_limits<uint32_t>::max() / 16u;
    if (tr.shape[0] > kMaxTiles || tr.shape[1] > kMaxTiles || tr.shape[2] > std::numeric_limits<uint32_t>::max())
        throw std::runtime_error("hf: " + m + ".trellis dimensions exceed 32-bit X3 limits");
    if (tr.shape[0] > std::numeric_limits<uint64_t>::max() / tr.shape[1] ||
        tr.shape[0] * tr.shape[1] > (std::numeric_limits<uint64_t>::max() / 2u) / tr.shape[2] ||
        tr.bytes != tr.shape[0] * tr.shape[1] * tr.shape[2] * 2u)
        throw std::runtime_error("hf: " + m + ".trellis byte size does not match shape");
    const uint32_t cols = uint32_t(tr.shape[0] * 16), rows = uint32_t(tr.shape[1] * 16), words = uint32_t(tr.shape[2]);
    const auto & suh = h.at(m + ".suh");
    const auto & svh = h.at(m + ".svh");
    if (suh.dtype != "F16" || svh.dtype != "F16" ||
        suh.bytes != uint64_t(cols) * 2u || svh.bytes != uint64_t(rows) * 2u)
        throw std::runtime_error("hf: " + m + " suh / svh dtype or size");
    const X3Record r = x3_record_make(rows, cols, words, X3_CODEC_MUL1);
    const uint64_t aux_b = sizeof r + suh.bytes + svh.bytes;
    if (tr.bytes > std::numeric_limits<uint64_t>::max() - aux_b)
        throw std::runtime_error("hf: " + m + " X3 slice byte size overflow");
    return {tr, suh, svh, r, aux_b + tr.bytes};
}

// exl3 (exllamav3, mul1 codebook): trellis int16 [in/16][out/16][16 K] (the X3 tile order), suh [in], svh [out]
void add_trellis(GgufTensor & t, const X3SliceMeta & s) {
    GgufTensor rec;
    rec.header.assign(reinterpret_cast<const char *>(&s.rec), reinterpret_cast<const char *>(&s.rec) + sizeof s.rec);
    t.parts.push_back(std::move(rec));
    for (const SafeTensor * p : {&s.tr, &s.suh, &s.svh}) t.parts.push_back(range(*p, GGML_I16, {p->bytes / 2}));
    t.bytes += s.bytes;
}

bool valid_mxfp8_scales(const SafeTensor & w, const SafeTensor & sc, uint64_t elems) {
    if (w.bytes != elems || sc.bytes != elems / 32) return false;
    if (sc.dtype != "U8" && sc.dtype != "F8_E8M0") return false;
    return sc.shape.size() == 2 && sc.shape[0] == w.shape[0] && sc.shape[1] == w.shape[1] / 32;
}

// [rows][cols] BF16 of an MXFP8 matrix (E4M3 values, one E8M0 scale per 32 along a row): exact in BF16
GgufTensor mxfp8(const SafeTensor & w, const SafeTensor & sc) {
    if (w.shape.size() != 2 || w.shape[0] == 0 || w.shape[1] == 0 || (w.shape[1] % 32) != 0)
        throw std::runtime_error("hf: MXFP8 weight shape");
    const uint64_t rows = w.shape[0], cols = w.shape[1];
    if (rows > std::numeric_limits<uint64_t>::max() / cols)
        throw std::runtime_error("hf: MXFP8 element count overflow");
    const uint64_t elems = rows * cols;
    if (!valid_mxfp8_scales(w, sc, elems) || elems > std::numeric_limits<uint64_t>::max() / 2)
        throw std::runtime_error("hf: MXFP8 weight/scale layout mismatch");
    GgufTensor t;
    t.type = GGML_BF16;
    t.ne = {cols, rows};
    t.bytes = elems * 2;
    t.make = [w, sc, elems] {
        const auto q = safetensors_read(w), s = safetensors_read(sc);
        if (q.size() != size_t(elems) || s.size() != size_t(elems / 32))
            throw std::runtime_error("hf: MXFP8 payload read size mismatch");
        std::vector<char> out(size_t(elems) * 2);
        for (size_t i = 0; i < size_t(elems); ++i) {
            const float f = e4m3_value(uint8_t(q[i])) * std::ldexp(1.0f, int(uint8_t(s[i / 32])) - 127);
            uint32_t u; std::memcpy(&u, &f, 4);
            const uint16_t b = uint16_t(u >> 16);
            std::memcpy(out.data() + 2 * i, &b, 2);
        }
        return out;
    };
    return t;
}

}  // namespace

bool hf_has_sidecar(const fs::path & dir, const fitq::File * fitq, const char * name) {
    if (fitq && fitq->source_files().contains(name)) return true;
    std::error_code ec;
    return fs::is_regular_file(dir / name, ec);
}

std::string hf_read_sidecar(const fs::path & dir, const fitq::File * fitq, const char * name) {
    return fitq && fitq->source_files().contains(name) ? fitq->read_source_file(name) : slurp(dir / name);
}

// Read-only shard handles shared across stacked expert tensors and row tables of one HfFolder:
// - `maps` / `at()` serves small random row/block gathers (q4_rows, q4_experts, nvfp4_experts, mxfp8_experts).
// - `files` / `read_into()` / `read_file_range()` serve multi-megabyte contiguous expert slices via positioned pread(),
//   issuing large sequential NVMe I/O instead of faulting 4 KiB at a time under MADV_RANDOM mmap.
struct HfFolder::ShardMaps {
    std::mutex lock;  // protects `maps` / `files` tables only; concurrent read_at() runs outside the lock
    std::map<std::string, std::unique_ptr<tqllm::os::MappedFile>> maps;
    std::map<std::string, std::shared_ptr<tqllm::os::ReadFile>> files;
    bool no_readahead = false;  // FITQ 2.0 only: its parts are scattered; other formats keep the system's readahead

    const char * at(const SafeTensor & t) {
        std::lock_guard<std::mutex> hold(lock);
        auto & m = maps[t.file];
        if (!m) { m = std::make_unique<tqllm::os::MappedFile>(t.file); m->advise_random(); }
        return m->data() + t.begin;
    }

    std::shared_ptr<tqllm::os::ReadFile> open(const std::string & path) {
        std::lock_guard<std::mutex> hold(lock);
        auto & f = files[path];
        if (!f) {
            auto opened = std::make_shared<tqllm::os::ReadFile>(path);
            if (!opened->ok()) throw std::runtime_error("hf: cannot open " + path);
            if (no_readahead) opened->advise_random();
            f = std::move(opened);
        }
        return f;
    }

    void read_into(const SafeTensor & t, char * dst, bool drop_pages = false, bool nontemporal = false) {
        if (!t.bytes) return;
        auto f = open(t.file);
        // Bypass OS page cache via O_DIRECT for large (>64 KiB) expert trellis slices under partial-RAM,
        // keeping tiny (<64 KiB) per-expert scale vectors (suh/svh) hot in page cache to cut NVMe IOPS by 3x.
        const bool direct = drop_pages && t.bytes >= 65536u;
        const int64_t got = direct ? f->read_direct_at(dst, size_t(t.bytes), t.begin, nontemporal)
                                   : f->read_at(dst, size_t(t.bytes), t.begin);
        if (got < 0 || uint64_t(got) != t.bytes)
            throw std::runtime_error("hf: short read from " + t.file);
    }

    struct AlignedScratch {
        static constexpr size_t kAlign = 4096;
        char * buf = nullptr;
        size_t cap = 0;
        ~AlignedScratch() noexcept {
#if defined(_WIN32)
            _aligned_free(buf);
#else
            std::free(buf);
#endif
        }
        char * ensure(size_t need) {
            if (need <= cap) return buf;
            void * p = nullptr;
#if defined(_WIN32)
            p = _aligned_malloc(need, kAlign);
#else
            if (posix_memalign(&p, kAlign, need) != 0) p = nullptr;
#endif
            if (!p) return nullptr;
#if defined(_WIN32)
            _aligned_free(buf);
#else
            std::free(buf);
#endif
            buf = static_cast<char *>(p);
            cap = need;
            return buf;
        }
    };

    struct ShardTable {
        explicit ShardTable(std::shared_ptr<ShardMaps> m) : maps(std::move(m)) {}
        std::shared_ptr<ShardMaps> maps;
        std::shared_ptr<std::vector<std::shared_ptr<tqllm::os::ReadFile>>> files =
            std::make_shared<std::vector<std::shared_ptr<tqllm::os::ReadFile>>>();
        std::map<std::string, uint16_t> ids;
        uint16_t intern(const std::string & path, const char * kind) {
            if (const auto it = ids.find(path); it != ids.end()) return it->second;
            if (files->size() >= std::numeric_limits<uint16_t>::max())
                throw std::runtime_error(std::string("hf: too many safetensors shards in ") + kind);
            const uint16_t id = uint16_t(files->size());
            files->push_back(maps->open(path));
            ids.emplace(path, id);
            return id;
        }
        std::vector<uint16_t> shard_ranks() const {
            std::vector<uint16_t> ranks(files->size(), 0u);
            uint16_t rk = 0;
            for (const auto & kv : ids) ranks[kv.second] = rk++;
            return ranks;
        }
    };

    static void drop_pages_inward(const tqllm::os::ReadFile & f, uint64_t begin, uint64_t bytes) noexcept {
        const uint64_t page = uint64_t(tqllm::os::page_size());
        if (!page || bytes < page) return;
        const uint64_t p0 = ((begin + page - 1u) / page) * page;
        const uint64_t p1 = ((begin + bytes) / page) * page;
        if (p1 > p0) (void) f.drop_cache(p0, p1 - p0);
    }

    static bool read_coalesced_direct(const std::shared_ptr<tqllm::os::ReadFile> & f, uint64_t lo, uint64_t hi,
                                      const char *& base_out) {
        if (!f || hi <= lo || (hi - lo) > std::numeric_limits<size_t>::max()) return false;
        constexpr size_t kAlign = AlignedScratch::kAlign;
        const uint64_t a_off = lo & ~uint64_t(kAlign - 1);
        const size_t head = size_t(lo - a_off);
        const size_t span = size_t(hi - lo);
        if (span > std::numeric_limits<size_t>::max() - head - kAlign) return false;
        const size_t a_len = (head + span + kAlign - 1) & ~(kAlign - 1);
        thread_local AlignedScratch scratch;
        char * buf = scratch.ensure(a_len);
        if (!buf) return false;
        const int64_t got = f->read_direct_at(buf, a_len, a_off);
        if (got < 0 || size_t(got) < head + span) return false;
        base_out = buf + head;
        return true;
    }

    static void read_file_range(const std::shared_ptr<tqllm::os::ReadFile> & f, uint64_t begin, uint64_t bytes,
                                char * dst, bool drop_pages, const char * label) {
        if (!bytes) return;
        const bool direct = drop_pages && bytes >= 65536u;
        const int64_t got = direct ? f->read_direct_at(dst, size_t(bytes), begin, /*nontemporal=*/true)
                                   : f->read_at(dst, size_t(bytes), begin);
        if (got < 0 || uint64_t(got) != bytes)
            throw std::runtime_error(std::string("hf: short read from ") + label);
    }

    struct DirectSlice {
        uint64_t begin = 0;
        uint64_t bytes = 0;
        char * dst = nullptr;
    };

    static bool try_coalesced_direct(const std::shared_ptr<tqllm::os::ReadFile> & f, const DirectSlice * parts, size_t count) {
        if (!f || count == 0) return false;
        uint64_t lo = UINT64_MAX, hi = 0, payload = 0;
        for (size_t i = 0; i < count; ++i) {
            if (!parts[i].bytes) continue;
            lo = std::min(lo, parts[i].begin);
            hi = std::max(hi, parts[i].begin + parts[i].bytes);
            payload += parts[i].bytes;
        }
        if (hi <= lo || (hi - lo) > payload + 65536u) return false;
        const char * base = nullptr;
        if (!read_coalesced_direct(f, lo, hi, base)) return false;
        for (size_t i = 0; i < count; ++i) {
            if (parts[i].bytes)
                tqllm::os::copy_nontemporal(parts[i].dst, base + size_t(parts[i].begin - lo), size_t(parts[i].bytes));
        }
        return true;
    }

    // Compute the 4 KiB file-aligned byte range [s0, s0 + slen) for `part_idx` of `n_parts`.
    // Tiny streams (< n_parts * (64 KiB + 4 KiB)) collapse onto part 0 (returns false for part_idx > 0).
    static bool aligned_part_range(uint64_t file_begin, uint64_t total_bytes, int part_idx, int & n_parts,
                                   uint64_t & s0, uint64_t & slen) noexcept {
        constexpr uint64_t kAlign = AlignedScratch::kAlign;
        if (n_parts > 1 && total_bytes < uint64_t(n_parts) * (65536u + kAlign)) {
            if (part_idx > 0) return false;
            n_parts = 1;
        }
        auto split = [&](int k) -> uint64_t {
            if (k <= 0) return 0u;
            if (k >= n_parts) return total_bytes;
            const uint64_t np = uint64_t(n_parts), ku = uint64_t(k);
            const uint64_t raw = (total_bytes / np) * ku + ((total_bytes % np) * ku) / np;
            const uint64_t aligned_file = (file_begin + raw) & ~(kAlign - 1u);
            if (aligned_file <= file_begin) return 0u;
            return std::min<uint64_t>(aligned_file - file_begin, total_bytes);
        };
        s0 = split(part_idx);
        const uint64_t s1 = split(part_idx + 1);
        slen = s1 > s0 ? (s1 - s0) : 0u;
        return true;
    }

    struct Fitq2PartLoc {
        uint64_t begin = 0;
        uint32_t bytes = 0;
        uint16_t shard = 0;
    };

    struct Fitq2Slice {
        uint8_t code = 0;
        float unit = 0.0f;
        float centre = 0.0f;
        uint32_t stream_bytes = 0;
        uint32_t full_nt = 0;
        uint32_t nt0 = 0;
        uint32_t sub_nt = 0;
        uint32_t tile_bytes = 0;
        Fitq2PartLoc in_signs, s_row, out_signs, streams;
    };

    struct CoalescedRead {
        Fitq2PartLoc loc;
        char * dst = nullptr;
    };

    // Batch-read many small sign tensors across shards by sorting on (shard, begin) and coalescing spans
    // within 64 KiB into single sequential preads, then dropping page cache for large spans.
    static void read_coalesced_spans(const std::vector<std::shared_ptr<tqllm::os::ReadFile>> & shards,
                                     std::vector<CoalescedRead> & items) {
        if (items.empty()) return;
        constexpr uint64_t kMaxGap = 65536u;
        constexpr uint64_t kMaxSpan = uint64_t(8) << 20;
        std::sort(items.begin(), items.end(), [](const CoalescedRead & a, const CoalescedRead & b) {
            if (a.loc.shard != b.loc.shard) return a.loc.shard < b.loc.shard;
            return a.loc.begin < b.loc.begin;
        });
        std::vector<char> buf;
        size_t i = 0;
        while (i < items.size()) {
            if (items[i].loc.bytes == 0) { ++i; continue; }
            const uint16_t sh = items[i].loc.shard;
            if (sh >= shards.size() || !shards[sh])
                throw std::runtime_error("hf: invalid shard index in coalesced read");
            const auto & f = *shards[sh];
            uint64_t lo = items[i].loc.begin;
            uint64_t hi = lo + items[i].loc.bytes;
            size_t j = i + 1u;
            while (j < items.size() && items[j].loc.shard == sh) {
                if (items[j].loc.bytes == 0) { ++j; continue; }
                const uint64_t nb = items[j].loc.begin;
                const uint64_t next_hi = std::max(hi, nb + items[j].loc.bytes);
                if ((nb > hi && nb - hi > kMaxGap) || (next_hi - lo) > kMaxSpan) break;
                hi = next_hi;
                ++j;
            }
            const size_t span = size_t(hi - lo);
            if (j == i + 1u) {
                const int64_t got = f.read_at(items[i].dst, span, lo);
                if (got < 0 || size_t(got) != span)
                    throw std::runtime_error("hf: short coalesced read from FITQ 2.0 shard");
            } else {
                if (buf.size() < span) buf.resize(span);
                const int64_t got = f.read_at(buf.data(), span, lo);
                if (got < 0 || size_t(got) != span)
                    throw std::runtime_error("hf: short coalesced read from FITQ 2.0 shard");
                for (size_t k = i; k < j; ++k) {
                    if (items[k].loc.bytes)
                        std::memcpy(items[k].dst, buf.data() + size_t(items[k].loc.begin - lo), items[k].loc.bytes);
                }
            }
            if (span >= kMaxGap) drop_pages_inward(f, lo, span);
            i = j;
        }
    }

    // Lock-free FITQ 2.0 slot assembly from pre-opened shard ReadFile handles.
    // Supports multi-part disjoint O_DIRECT stream striping (`part_idx in [0, n_parts)`):
    // - Part 0 writes header, pads, signs (copied from RAM cache when available), s_row, and stream slice 0
    //   (coalescing s_row + stream slice 0 into one aligned O_DIRECT pread when co-located).
    // - Parts 1..n_parts-1 read strictly disjoint 4 KiB-aligned stream slices directly into dst.
    static void write_fitq2_slice_part(const FitqMat & base_hdr, const Fitq2Slice & sl,
                                       const std::vector<std::shared_ptr<tqllm::os::ReadFile>> & shards,
                                       char * dst, size_t dst_bytes, bool drop_pages,
                                       const char * cached_in_ptr, const char * cached_out_ptr,
                                       int part_idx, int n_parts,
                                       const Fitq2Slice * sl1 = nullptr, char * dst1 = nullptr,
                                       size_t dst1_bytes = 0, const char * cached_out1 = nullptr) {
        if (n_parts <= 0 || part_idx < 0 || part_idx >= n_parts)
            throw std::invalid_argument("hf: FITQ2 invalid part index");
        const bool paired = (sl1 != nullptr);
        FitqMat hdr = base_hdr;
        hdr.code = sl.code;
        hdr.unit = sl.unit;
        hdr.centre = sl.centre;
        hdr.stream_bytes = sl.stream_bytes;
        const bool aligned = base_hdr.slot_bytes != 0;
        const uint32_t own_slot = aligned ? fitq::fitq2_slot_bytes(hdr) : 0u;
        if (aligned) hdr.slot_bytes = own_slot;
        const uint64_t in_off = sizeof(FitqMat);
        const uint64_t sr_off = in_off + hdr.sign_bytes;
        const uint64_t out_off = sr_off + hdr.row_scale_bytes;
        const uint64_t st_off = fitq_stream_offset(hdr, aligned);
        const uint64_t st_end = st_off + hdr.stream_bytes;
        const size_t total = aligned ? size_t(own_slot) : size_t(st_end);
        auto check_dst = [&](char * p, size_t b) {
            const bool ok = aligned
                ? (b == size_t(own_slot) || (b == size_t(base_hdr.slot_bytes) && size_t(own_slot) <= b))
                : (b == total);
            return p && ok && st_end <= total;
        };
        if (!check_dst(dst, dst_bytes) || (paired && !check_dst(dst1, dst1_bytes)))
            throw std::invalid_argument("hf: FITQ2 destination buffer size mismatch");

        const bool row_sliced = sl.full_nt > sl.sub_nt && sl.sub_nt > 0;
        if (paired && (!row_sliced || sl.nt0 != 0 || sl1->nt0 != sl.sub_nt || sl1->sub_nt != sl.sub_nt ||
                       sl.full_nt != 2u * sl.sub_nt || sl1->streams.shard != sl.streams.shard ||
                       sl1->streams.begin != sl.streams.begin))
            throw std::invalid_argument("hf: FITQ2 invalid fused gate_up pair slice");
        if (row_sliced) {
            const uint64_t read_b = paired ? (uint64_t(hdr.stream_bytes) * 2u) : uint64_t(hdr.stream_bytes);
            int eff_parts = n_parts;
            if (eff_parts > 1 && read_b < uint64_t(eff_parts) * 65536u) {
                if (part_idx > 0) return;
                eff_parts = 1;
            }
            const uint64_t kt = uint64_t(hdr.cols) / 16u;
            const uint64_t k_lo = (kt * uint64_t(part_idx)) / uint64_t(eff_parts);
            const uint64_t k_hi = (kt * uint64_t(part_idx + 1)) / uint64_t(eff_parts);
            bool done_srow = false;
            auto copy_k_range = [&]() {
                if (k_hi <= k_lo) return;
                const uint64_t full_col_b = uint64_t(sl.full_nt) * uint64_t(sl.tile_bytes);
                const uint64_t sub_col_b = uint64_t(sl.sub_nt) * uint64_t(sl.tile_bytes);
                const uint64_t nt0_b = uint64_t(sl.nt0) * uint64_t(sl.tile_bytes);
                const uint64_t src_lo = sl.streams.begin + k_lo * full_col_b + (paired ? 0u : nt0_b);
                const uint64_t src_hi = paired
                    ? (sl.streams.begin + k_hi * full_col_b)
                    : (sl.streams.begin + (k_hi - 1u) * full_col_b + nt0_b + sub_col_b);
                uint64_t read_lo = src_lo;
                const uint64_t pair_sr_b = uint64_t(hdr.row_scale_bytes) * 2u;
                const bool coal_sr = paired && part_idx == 0 && drop_pages &&
                                     sl.s_row.shard == sl.streams.shard && sl1->s_row.shard == sl.streams.shard &&
                                     sl1->s_row.begin == sl.s_row.begin + sl.s_row.bytes &&
                                     sl.s_row.begin <= src_lo && (src_lo - sl.s_row.begin) <= pair_sr_b + 65536u;
                if (coal_sr) read_lo = sl.s_row.begin;
                const size_t span = size_t(src_hi - read_lo);
                const char * base = nullptr;
                std::vector<char> buf;
                if (!(drop_pages && span >= 65536u && read_coalesced_direct(shards[sl.streams.shard], read_lo, src_hi, base))) {
                    buf.resize(span);
                    const int64_t got = shards[sl.streams.shard]->read_at(buf.data(), span, read_lo);
                    if (got < 0 || size_t(got) != span)
                        throw std::runtime_error("hf: short read from fitq2 sliced streams");
                    base = buf.data();
                }
                if (coal_sr) {
                    std::memcpy(dst + sr_off, base, hdr.row_scale_bytes);
                    std::memcpy(dst1 + sr_off, base + hdr.row_scale_bytes, hdr.row_scale_bytes);
                    done_srow = true;
                }
                const char * st_base = base + size_t(src_lo - read_lo);
                char * dst_st = dst + st_off;
                char * dst1_st = paired ? (dst1 + st_off) : nullptr;
                for (uint64_t k = k_lo; k < k_hi; ++k) {
                    const char * src_k = st_base + size_t((k - k_lo) * full_col_b);
                    char * dst_k = dst_st + size_t(k * sub_col_b);
                    if (drop_pages) {
                        tqllm::os::copy_nontemporal(dst_k, src_k, size_t(sub_col_b));
                        if (paired) tqllm::os::copy_nontemporal(dst1_st + size_t(k * sub_col_b), src_k + sub_col_b, size_t(sub_col_b));
                    } else {
                        std::memcpy(dst_k, src_k, size_t(sub_col_b));
                        if (paired) std::memcpy(dst1_st + size_t(k * sub_col_b), src_k + sub_col_b, size_t(sub_col_b));
                    }
                }
            };
            if (part_idx > 0) {
                copy_k_range();
                return;
            }
            const uint64_t pre_pad = st_off - (out_off + hdr.out_sign_bytes);
            auto init_meta = [&](char * d, size_t db, const Fitq2Slice & s, const char * out_p) {
                std::memset(d, 0, sizeof(FitqMat));
                if (pre_pad) std::memset(d + out_off + hdr.out_sign_bytes, 0, size_t(pre_pad));
                if (total > st_end) std::memset(d + st_end, 0, total - size_t(st_end));
                if (hdr.sign_bytes > 0) {
                    if (cached_in_ptr) std::memcpy(d + in_off, cached_in_ptr, hdr.sign_bytes);
                    else read_file_range(shards[s.in_signs.shard], s.in_signs.begin, s.in_signs.bytes, d + in_off, false, "fitq2 in_signs");
                }
                if (hdr.out_sign_bytes > 0) {
                    if (out_p) std::memcpy(d + out_off, out_p, hdr.out_sign_bytes);
                    else read_file_range(shards[s.out_signs.shard], s.out_signs.begin, s.out_signs.bytes, d + out_off, false, "fitq2 out_signs");
                }
                (void)db;
            };
            init_meta(dst, dst_bytes, sl, cached_out_ptr);
            if (paired) init_meta(dst1, dst1_bytes, *sl1, cached_out1);
            copy_k_range();
            if (!done_srow) {
                read_file_range(shards[sl.s_row.shard], sl.s_row.begin, sl.s_row.bytes, dst + sr_off, false, "fitq2 s_row");
                if (paired) read_file_range(shards[sl1->s_row.shard], sl1->s_row.begin, sl1->s_row.bytes, dst1 + sr_off, false, "fitq2 s_row");
            }
            fitq::validate_fitq2_f32_scales({dst, dst_bytes}, hdr, "hf: FITQ2");
            std::memcpy(dst, &hdr, sizeof(hdr));
            if (paired) {
                fitq::validate_fitq2_f32_scales({dst1, dst1_bytes}, hdr, "hf: FITQ2");
                std::memcpy(dst1, &hdr, sizeof(hdr));
            }
            return;
        }

        uint64_t s0 = 0, slen = 0;
        if (!aligned_part_range(sl.streams.begin, hdr.stream_bytes, part_idx, n_parts, s0, slen)) return;

        if (part_idx > 0) {
            if (slen > 0) {
                read_file_range(shards[sl.streams.shard], sl.streams.begin + s0, slen,
                                dst + st_off + s0, drop_pages, "fitq2 streams part");
            }
            return;
        }

        std::memset(dst, 0, sizeof(FitqMat));
        const uint64_t pre_pad = st_off - (out_off + hdr.out_sign_bytes);
        if (pre_pad) std::memset(dst + out_off + hdr.out_sign_bytes, 0, size_t(pre_pad));
        if (total > st_end) std::memset(dst + st_end, 0, total - size_t(st_end));

        bool done_in = (hdr.sign_bytes == 0), done_out = (hdr.out_sign_bytes == 0), coal_ok = false;
        if (cached_in_ptr && hdr.sign_bytes > 0) {
            std::memcpy(dst + in_off, cached_in_ptr, hdr.sign_bytes);
            done_in = true;
        }
        if (cached_out_ptr && hdr.out_sign_bytes > 0) {
            std::memcpy(dst + out_off, cached_out_ptr, hdr.out_sign_bytes);
            done_out = true;
        }

        // Under partial-RAM (O_DIRECT), coalesce (s_row, stream slice 0) plus any co-located uncached
        // sign parts within 64 KiB of the same shard into one aligned direct pread.
        if (drop_pages && slen >= 65536u && sl.streams.shard == sl.s_row.shard) {
            DirectSlice coal[4];
            size_t nc = 0;
            const uint64_t st0_end = sl.streams.begin + slen;
            uint64_t lo = std::min(sl.s_row.begin, sl.streams.begin);
            uint64_t hi = std::max(sl.s_row.begin + sl.s_row.bytes, st0_end);
            uint64_t pay = uint64_t(sl.s_row.bytes) + slen;
            if (hi > lo && (hi - lo) <= pay + 65536u) {
                coal[nc++] = {sl.s_row.begin, sl.s_row.bytes, dst + sr_off};
                coal[nc++] = {sl.streams.begin, slen, dst + st_off};
                bool inc_in = false, inc_out = false;
                auto maybe_add = [&](const Fitq2PartLoc & loc, char * d, bool & flag) {
                    if (loc.bytes == 0 || loc.shard != sl.streams.shard) return;
                    const uint64_t nlo = std::min(lo, loc.begin);
                    const uint64_t nhi = std::max(hi, loc.begin + loc.bytes);
                    const uint64_t npay = pay + loc.bytes;
                    if (nhi > nlo && (nhi - nlo) <= npay + 65536u) {
                        lo = nlo; hi = nhi; pay = npay;
                        coal[nc++] = {loc.begin, loc.bytes, d};
                        flag = true;
                    }
                };
                if (!done_in) maybe_add(sl.in_signs, dst + in_off, inc_in);
                if (!done_out) maybe_add(sl.out_signs, dst + out_off, inc_out);
                if (try_coalesced_direct(shards[sl.streams.shard], coal, nc)) {
                    coal_ok = true;
                    if (inc_in) done_in = true;
                    if (inc_out) done_out = true;
                }
            }
        }
        if (!done_in) read_file_range(shards[sl.in_signs.shard], sl.in_signs.begin, sl.in_signs.bytes, dst + in_off, false, "fitq2 in_signs");
        if (!done_out) read_file_range(shards[sl.out_signs.shard], sl.out_signs.begin, sl.out_signs.bytes, dst + out_off, false, "fitq2 out_signs");
        if (!coal_ok) {
            read_file_range(shards[sl.s_row.shard], sl.s_row.begin, sl.s_row.bytes, dst + sr_off, false, "fitq2 s_row");
            read_file_range(shards[sl.streams.shard], sl.streams.begin, slen, dst + st_off, drop_pages, "fitq2 streams");
        }
        fitq::validate_fitq2_f32_scales({dst, dst_bytes}, hdr, "hf: FITQ2");
        std::memcpy(dst, &hdr, sizeof(hdr));
    }

    void write_fitq2_parts(const fitq::V2MatParts & p, char * dst, size_t dst_bytes) {
        std::vector<std::shared_ptr<tqllm::os::ReadFile>> shards;
        auto add_shard = [&](const SafeTensor & t) -> Fitq2PartLoc {
            if (!t.bytes) return {};
            const auto f = open(t.file);
            for (size_t i = 0; i < shards.size(); ++i) {
                if (shards[i].get() == f.get()) return {t.begin, uint32_t(t.bytes), uint16_t(i)};
            }
            const uint16_t idx = uint16_t(shards.size());
            shards.push_back(f);
            return {t.begin, uint32_t(t.bytes), idx};
        };
        const Fitq2Slice sl{p.hdr.code, p.hdr.unit, p.hdr.centre, p.hdr.stream_bytes, 0, 0, 0, 0,
                            add_shard(p.in_signs), add_shard(p.s_row), add_shard(p.out_signs), add_shard(p.streams)};
        write_fitq2_slice_part(p.hdr, sl, shards, dst, dst_bytes, false, nullptr, nullptr, 0, 1);
    }

    // Lock-free X3 (EXL3) expert slice assembly from pre-opened shard ReadFile handles.
    // Supports multi-part disjoint O_DIRECT trellis striping (`part_idx in [0, n_parts)`):
    // - Part 0 writes the padded slot header (if `slot != 0`) and trellis slice 0.
    // - `scale_part` (part 0 by default, or part `n_parts - 1` when both `suh` and `svh` trail `trellis`)
    //   writes `suh`, `svh`, and its trellis slice, coalescing co-located scales + trellis into one O_DIRECT pread.
    // - Other parts read strictly disjoint 4 KiB-aligned trellis slices directly into dst.
    static void write_x3_slice_part(const X3SliceMeta & s,
                                    const std::shared_ptr<tqllm::os::ReadFile> & tr_f,
                                    const std::shared_ptr<tqllm::os::ReadFile> & suh_f,
                                    const std::shared_ptr<tqllm::os::ReadFile> & svh_f,
                                    uint64_t slot, char * dst, size_t dst_bytes, bool drop_pages,
                                    int part_idx, int n_parts) {
        if (n_parts <= 0 || part_idx < 0 || part_idx >= n_parts)
            throw std::invalid_argument("hf: X3 invalid part index");
        if (slot) {
            const size_t own_slot = x3_padded_slot_bytes(int(s.rec.rows), int(s.rec.cols), s.rec.words);
            if (!dst || (dst_bytes != size_t(slot) && !(own_slot && dst_bytes == own_slot)))
                throw std::invalid_argument("hf: X3 slice destination is not the padded slot size");
        } else {
            if (!dst || s.bytes <= sizeof(X3Record) || dst_bytes != size_t(s.bytes - sizeof(X3Record)))
                throw std::invalid_argument("hf: X3 slice destination size mismatch");
        }
        char * dst_tr = slot ? (dst + x3_slot_trellis_offset(int(s.rec.rows), int(s.rec.cols))) : dst;
        char * dst_suh = slot ? (dst + x3_slot_suh_offset()) : (dst + s.tr.bytes);
        char * dst_svh = slot ? (dst + x3_slot_svh_offset(int(s.rec.cols))) : (dst + s.tr.bytes + s.suh.bytes);

        uint64_t s0 = 0, slen = 0;
        if (!aligned_part_range(s.tr.begin, s.tr.bytes, part_idx, n_parts, s0, slen)) return;
        const bool trailing_scales =
            (n_parts > 1 && tr_f && suh_f.get() == tr_f.get() && svh_f.get() == tr_f.get() &&
             s.suh.begin >= s.tr.begin + s.tr.bytes && s.svh.begin >= s.tr.begin + s.tr.bytes);
        const int scale_part = trailing_scales ? (n_parts - 1) : 0;

        if (part_idx == 0 && slot) std::memset(dst, 0, X3_SLOT_HEADER);
        const bool do_scales = (part_idx == scale_part);
        bool done_suh = !do_scales || (s.suh.bytes == 0);
        bool done_svh = !do_scales || (s.svh.bytes == 0);
        bool done_tr = (slen == 0);
        if (drop_pages && slen >= 65536u && tr_f && (!done_suh || !done_svh)) {
            DirectSlice coal[3];
            size_t nc = 0;
            uint64_t lo = s.tr.begin + s0;
            uint64_t hi = lo + slen;
            uint64_t pay = slen;
            coal[nc++] = {lo, slen, dst_tr + s0};
            bool inc_suh = false, inc_svh = false;
            auto maybe_add = [&](const SafeTensor & st, const std::shared_ptr<tqllm::os::ReadFile> & sf,
                                 char * d, bool & flag) {
                if (st.bytes == 0 || sf.get() != tr_f.get()) return;
                const uint64_t nlo = std::min(lo, st.begin);
                const uint64_t nhi = std::max(hi, st.begin + st.bytes);
                const uint64_t npay = pay + st.bytes;
                if (nhi > nlo && (nhi - nlo) <= npay + 65536u) {
                    lo = nlo; hi = nhi; pay = npay;
                    coal[nc++] = {st.begin, st.bytes, d};
                    flag = true;
                }
            };
            if (!done_suh) maybe_add(s.suh, suh_f, dst_suh, inc_suh);
            if (!done_svh) maybe_add(s.svh, svh_f, dst_svh, inc_svh);
            if (nc > 1 && try_coalesced_direct(tr_f, coal, nc)) {
                done_tr = true;
                if (inc_suh) done_suh = true;
                if (inc_svh) done_svh = true;
            }
        }
        if (!done_tr) read_file_range(tr_f, s.tr.begin + s0, slen, dst_tr + s0, drop_pages, "x3 trellis");
        if (!done_suh) read_file_range(suh_f, s.suh.begin, s.suh.bytes, dst_suh, drop_pages, "x3 suh");
        if (!done_svh) read_file_range(svh_f, s.svh.begin, s.svh.bytes, dst_svh, drop_pages, "x3 svh");
        if (part_idx == 0 && slot) std::memcpy(dst, &s.rec, sizeof s.rec);
    }
};

std::shared_ptr<HfFolder::ShardMaps> HfFolder::shard_maps() const {
    if (!shard_maps_) {
        shard_maps_ = std::make_shared<ShardMaps>();
        shard_maps_->no_readahead = fitq2_ != nullptr;
    }
    return shard_maps_;
}

namespace {
std::string hf_root_arch(const Json & root) {
    const Json * a = root.get("architectures");
    if (a && a->kind == Json::Array && !a->arr.empty() && a->arr[0].kind == Json::String) return a->arr[0].str;
    if (root.get("gdp") && root.get("hybrid_layer_pattern") && root.get("moe")) return "NemoChonkMistral";
    return {};
}
bool load_hf_sidecar(const fs::path & dir, const fitq::File * fitq, std::string & text_out, Json & root_out,
                     std::string * err_out = nullptr) {
    const bool has_cfg = hf_has_sidecar(dir, fitq, "config.json");
    const bool has_params = hf_has_sidecar(dir, fitq, "params.json");
    std::string first_err;
    if (has_cfg) {
        try {
            std::string txt = hf_read_sidecar(dir, fitq, "config.json");
            Json root = Parser(txt).parse();
            const std::string a = hf_root_arch(root);
            if ((!a.empty() && hf_arch(a)) || !has_params) {
                text_out = std::move(txt);
                root_out = std::move(root);
                return true;
            }
        } catch (const std::exception & e) {
            first_err = e.what();
            if (!has_params) {
                if (err_out) *err_out = first_err;
                return false;
            }
        }
    }
    if (has_params) {
        try {
            text_out = hf_read_sidecar(dir, fitq, "params.json");
            root_out = Parser(text_out).parse();
            return true;
        } catch (const std::exception & e) {
            if (err_out) *err_out = e.what();
            return false;
        }
    }
    if (err_out) *err_out = first_err.empty() ? ("hf: cannot read " + (dir / "config.json").string()) : first_err;
    return false;
}

// block j of the result = block order[j] (blocks of `block` units of `unit` bytes, after `offset` units)
std::vector<char> reorder(std::vector<char> src, const HfFolder::BlockOrder & o, uint64_t units, uint64_t unit, uint64_t lines = 1) {
    if (o.order.empty()) return src;
    if (o.block == 0 || o.offset > units || o.order.size() > (units - o.offset) / o.block)
        throw std::runtime_error("hf: block order exceeds the tensor");
    const uint64_t max_blk = (units - o.offset) / o.block;
    for (uint32_t idx : o.order) {
        if (uint64_t(idx) >= max_blk)
            throw std::runtime_error("hf: block order index out of range");
    }
    if (unit > 0 && (units > std::numeric_limits<uint64_t>::max() / unit ||
                     (lines > 0 && units * unit > std::numeric_limits<uint64_t>::max() / lines) ||
                     src.size() < size_t(lines * units * unit)))
        throw std::runtime_error("hf: block order source buffer too small");
    std::vector<char> out(src);
    const uint64_t line = units * unit, run = o.block * unit;
    for (uint64_t l = 0; l < lines; ++l)
        for (size_t j = 0; j < o.order.size(); ++j)
            std::memcpy(out.data() + l * line + (o.offset + j * o.block) * unit,
                        src.data() + l * line + (o.offset + uint64_t(o.order[j]) * o.block) * unit, run);
    return out;
}
}  // namespace

HfFolder::HfFolder(const std::string & path, const fitq::File * fitq) : dir_(path) {
    std::string err;
    if (!load_hf_sidecar(dir_, fitq, config_text_, root_, &err))
        throw std::runtime_error(err);
    const Json * tc = root_.get("text_config");
    cfg_ = tc && tc->kind == Json::Object ? tc : &root_;
    if (!fitq) {
        index_ = safetensors_index(dir_);
        if (fitq::is_fitq2_folder(dir_)) {
            fitq2_ = std::make_unique<fitq::V2Manifest>(fitq::parse_fitq2_manifest(dir_));
        }
    }
}

HfFolder::~HfFolder() = default;

const std::pair<const std::string, fitq::V2Packed> * HfFolder::find_fitq2(const std::string & module) const {
    if (!fitq2_) return nullptr;
    if (const auto it = fitq2_->packed.find(module + ".weight"); it != fitq2_->packed.end()) return &*it;
    if (const auto it = fitq2_->packed.find(module); it != fitq2_->packed.end()) return &*it;
    return nullptr;
}

const std::pair<const std::string, fitq::V2Plain8> * HfFolder::find_fitq2_plain8(const std::string & module) const {
    if (!fitq2_) return nullptr;
    if (const auto it = fitq2_->plain8.find(module + ".weight"); it != fitq2_->plain8.end()) return &*it;
    if (const auto it = fitq2_->plain8.find(module); it != fitq2_->plain8.end()) return &*it;
    return nullptr;
}

const std::pair<const std::string, fitq::V2Int8Row> * HfFolder::find_fitq2_int8row(const std::string & module) const {
    if (!fitq2_) return nullptr;
    if (const auto it = fitq2_->int8row.find(module + ".weight"); it != fitq2_->int8row.end()) return &*it;
    if (const auto it = fitq2_->int8row.find(module); it != fitq2_->int8row.end()) return &*it;
    return nullptr;
}

const std::pair<const std::string, fitq::V2PackedRow> * HfFolder::find_fitq2_packedrow(const std::string & module) const {
    if (!fitq2_) return nullptr;
    if (const auto it = fitq2_->packedrow.find(module + ".weight"); it != fitq2_->packedrow.end()) return &*it;
    if (const auto it = fitq2_->packedrow.find(module); it != fitq2_->packedrow.end()) return &*it;
    return nullptr;
}

bool HfFolder::has_fitq2_packed(const std::string & module) const {
    return find_fitq2(module) != nullptr;
}

bool HfFolder::has_fitq2_plain8(const std::string & module) const {
    return find_fitq2_plain8(module) != nullptr;
}

bool HfFolder::has_fitq2_int8row(const std::string & module) const {
    return find_fitq2_int8row(module) != nullptr;
}

bool HfFolder::has_fitq2_packedrow(const std::string & module) const {
    return find_fitq2_packedrow(module) != nullptr;
}

fitq::V2TableParts HfFolder::fitq2_packedrow_parts(const std::string & module) const {
    const auto * entry = find_fitq2_packedrow(module);
    if (!entry) throw std::runtime_error("hf: missing FITQ 2.0 packedrow table " + module);
    return fitq::resolve_fitq2_packedrow_parts(entry->first, entry->second, index_);
}

std::string HfFolder::architecture() const {
    return hf_root_arch(root_);
}
int hf_whole(double v, const std::string & key, int least) {
    if (!(v >= least && v <= 16777216.0) || v != std::floor(v))
        throw std::runtime_error("hf: config '" + key + "' must be a whole number from " + std::to_string(least) + " to 16777216");
    return int(v);
}
double hf_number(const Json & v, const std::string & key) {
    if (v.kind != Json::Number || !std::isfinite(v.num)) throw std::runtime_error("hf: config '" + key + "' must be a number");
    return v.num;
}
uint64_t hf_dim(const SafeTensor & t, size_t i) {
    if (i >= t.shape.size()) throw std::runtime_error("hf: a tensor in " + t.file + " has " + std::to_string(t.shape.size()) + " dimensions, expected at least " + std::to_string(i + 1));
    return t.shape[i];
}
double HfFolder::num(const char * key) const { return hf_number(need(*cfg_, key), key); }
const Json * HfFolder::section(const char * key) const {
    const Json * v = cfg_->get(key);
    return v && v->kind == Json::Object ? v : nullptr;
}
const SafeTensor & HfFolder::at(const std::string & n) const {
    auto it = index_.find(n);
    if (it == index_.end()) throw std::runtime_error("hf: missing tensor " + n + " in " + dir_.string());
    return it->second;
}

// exl3 matrix with blocks of 128-aligned rows (outputs: n tiles + svh) or columns (inputs: k tiles + suh) moved: the trellis
// is [k/16][n/16][words] after the record, then suh [k], svh [n]; y = svh H128(W H128(suh x)) keeps whole 128-blocks apart
GgufTensor HfFolder::matrix(const std::string & m, const HfBlockOrder & rows, const HfBlockOrder & cols) const {
    GgufTensor base = matrix(m);
    if (rows.order.empty() && cols.order.empty()) return base;
    if (gguf_is_fitq2(base.type) || base.type == GGML_X3) {  // whole 128-blocks (the Hadamard blocks) inside the matrix
        const std::string what = (base.type == GGML_X3 ? "hf: exl3 " : "hf: fitq2 ") + m;
        auto check_order = [&](const HfBlockOrder & o, uint64_t extent) {
            if (o.order.empty()) return;
            if (o.block == 0 || (o.block % 128u) != 0 || (o.offset % 128u) != 0)
                throw std::runtime_error(what + ": reordered blocks must align to 128");
            if (o.offset > extent || o.order.size() > (extent - o.offset) / o.block)
                throw std::runtime_error(what + ": block order exceeds tensor extent");
            const uint64_t nblk = (extent - o.offset) / o.block;
            for (uint32_t idx : o.order) {
                if (uint64_t(idx) >= nblk)
                    throw std::runtime_error(what + ": block order index out of range");
            }
        };
        check_order(rows, base.ne[1]);
        check_order(cols, base.ne[0]);
    }
    if (gguf_is_fitq2(base.type)) {
        auto make_base = std::move(base.make);
        base.make = [make_base = std::move(make_base), rows, cols] {
            return fitq::reorder_fitq2_payload(make_base(), rows.order, rows.block, rows.offset,
                                               cols.order, cols.block, cols.offset);
        };
        return base;
    }
    if (base.type != GGML_X3) {
        if (!cols.order.empty()) {  // stored values: the rows as below, then each row's blocks of columns
            const uint64_t es = base.type == GGML_F32 ? 4 : base.type == GGML_BF16 || base.type == GGML_F16 ? 2 : 0, n = base.ne[0];
            if (!es || !has(m + ".weight")) throw std::runtime_error("hf: column order on a packed matrix is not supported: " + m);
            GgufTensor t = matrix(m, rows, {});
            if (!t.make) t = values(m + ".weight", base.type, {base.ne[1], n});  // rows first, as stored
            t.make = hf_reorder_columns(std::move(t.make), cols, n, es);
            return t;
        }
        if (base.make) {
            // Reorder materialized rows directly (handles packed GGML_MXFP8 and BF16-fallback MXFP8 matrices).
            const uint64_t rows_n = base.ne[1];
            if (rows_n == 0 || (base.bytes % rows_n) != 0)
                throw std::runtime_error("hf: non-uniform row stride for reordered matrix: " + m);
            const uint64_t row_bytes = base.bytes / rows_n;
            auto make_base = std::move(base.make);
            base.make = [make_base = std::move(make_base), rows, rows_n, row_bytes] {
                return reorder(make_base(), rows, rows_n, row_bytes);
            };
            return base;
        }
        const auto & w = at(m + ".weight");
        return values(m + ".weight", type_of(w), {hf_dim(w, 0), hf_dim(w, 1)}, nullptr, rows);
    }
    const uint64_t cols_n = base.ne[0], rows_n = base.ne[1];
    const auto & tr = at(m + ".trellis");
    const uint64_t kt = cols_n / 16, nt = rows_n / 16, words = tr.shape[2], tile = words * 2;
    GgufTensor t = base;
    t.parts.clear(); t.header.clear();
    const GgufTensor parts = base;
    t.make = [parts, rows, cols, kt, nt, tile, cols_n, rows_n] {
        std::vector<char> buf(parts.header);
        for (const GgufTensor & p : parts.parts) {
            buf.insert(buf.end(), p.header.begin(), p.header.end());
            if (!p.bytes) continue;
            std::ifstream in(p.file, std::ios::binary);
            const size_t at = buf.size(); buf.resize(at + p.bytes);
            in.seekg(std::streamoff(p.offset)); in.read(buf.data() + at, std::streamsize(p.bytes));
            if (!in) throw std::runtime_error("hf: exl3 read failed");
        }
        const size_t hdr = sizeof(X3Record), trb = size_t(kt * nt * tile);
        std::vector<char> out(buf);
        char * T = out.data() + hdr, * U = T + trb, * V = U + cols_n * 2;
        const char * t0 = buf.data() + hdr, * u0 = t0 + trb, * v0 = u0 + cols_n * 2;
        auto src_index = [](const HfBlockOrder & o, uint64_t i) -> uint64_t {  // element i of the result reads stored element
            if (o.order.empty() || i < o.offset) return i;
            const uint64_t j = (i - o.offset) / o.block, r = (i - o.offset) % o.block;
            return j < o.order.size() ? o.offset + uint64_t(o.order[j]) * o.block + r : i;
        };
        for (uint64_t k = 0; k < kt; ++k) {
            const uint64_t ks = src_index(cols, k * 16) / 16;
            for (uint64_t n = 0; n < nt; ++n) {
                const uint64_t ns = src_index(rows, n * 16) / 16;
                std::memcpy(T + (k * nt + n) * tile, t0 + (ks * nt + ns) * tile, tile);
            }
        }
        for (uint64_t c = 0; c < cols_n; ++c) std::memcpy(U + c * 2, u0 + src_index(cols, c) * 2, 2);
        for (uint64_t r = 0; r < rows_n; ++r) std::memcpy(V + r * 2, v0 + src_index(rows, r) * 2, 2);
        return out;
    };
    return t;
}

GgufTensor HfFolder::matrix(const std::string & m) const {
    auto make_fitq2_mat = [&](const fitq::V2MatParts & parts) {
        GgufTensor t;
        t.type = fitq::fitq2_dense_gguf_type(parts.hdr.code);
        t.ne = {parts.hdr.cols, parts.hdr.rows};
        t.bytes = parts.payload_bytes;
        t.file = parts.streams.file;
        auto maps = shard_maps();
        t.make = [parts, maps] {
            std::vector<char> out(static_cast<size_t>(parts.payload_bytes));
            maps->write_fitq2_parts(parts, out.data(), out.size());
            return out;
        };
        t.release = [st = parts.streams, sr = parts.s_row, maps] {
            auto drop_part = [&](const SafeTensor & p) {
                if (p.file.empty()) return;
                try { ShardMaps::drop_pages_inward(*maps->open(p.file), p.begin, p.bytes); } catch (...) {}
            };
            drop_part(st);
            drop_part(sr);
        };
        return t;
    };
    if (const auto * entry = find_fitq2(m)) {
        return make_fitq2_mat(fitq::resolve_fitq2_parts(*fitq2_, entry->first, entry->second, index_));
    }
    if (const auto * entry = find_fitq2_plain8(m)) {
        return make_fitq2_mat(fitq::resolve_fitq2_plain8_parts(*fitq2_, entry->first, entry->second, index_));
    }
    if (has(m + ".weight_packed")) {
        const auto & wp = at(m + ".weight_packed");
        const auto & ws = at(m + ".weight_scale");
        const auto & wo = at(m + ".weight_offset");
        if (wp.dtype != "U8" || wp.shape.size() != 2 || wp.shape[0] == 0 || wp.shape[1] == 0 ||
            (wp.shape[1] % 128u) != 0)
            throw std::runtime_error("hf: " + m + ": invalid fractional_q4 weight_packed shape/dtype");
        const uint64_t rows = wp.shape[0], cols = wp.shape[1] * 2u, ng = cols / 256u;
        if (ws.dtype != "F16" || wo.dtype != "F16" ||
            ws.shape.size() != 2 || ws.shape[0] != rows || ws.shape[1] != ng ||
            wo.shape != ws.shape ||
            wp.bytes != rows * (cols / 2u) || ws.bytes != rows * ng * 2u || wo.bytes != ws.bytes)
            throw std::runtime_error("hf: " + m + ": fractional_q4 scale/offset shape mismatch");
        GgufTensor t;
        t.type = GGML_FQ4;
        t.ne = {cols, rows};
        t.bytes = rows * ng * 132u;
        t.make = [wp, ws, wo, rows, ng] {
            const auto qp = safetensors_read(wp);
            const auto sc = safetensors_read(ws);
            const auto of = safetensors_read(wo);
            if (qp.size() != size_t(rows * ng * 128u) ||
                sc.size() != size_t(rows * ng * 2u) ||
                of.size() != size_t(rows * ng * 2u))
                throw std::runtime_error("hf: fractional_q4 payload read size mismatch");
            std::vector<char> out(size_t(rows * ng * 132u));
            for (size_t r = 0; r < size_t(rows); ++r) {
                for (size_t g = 0; g < size_t(ng); ++g) {
                    const size_t bi = r * size_t(ng) + g;
                    char * dst = out.data() + bi * 132u;
                    std::memcpy(dst, sc.data() + bi * 2u, 2);
                    std::memcpy(dst + 2u, of.data() + bi * 2u, 2);
                    std::memcpy(dst + 4u, qp.data() + bi * 128u, 128);
                }
            }
            return out;
        };
        return t;
    }
    if (has(m + ".trellis")) {
        const X3SliceMeta s = make_x3_slice_meta(*this, m);
        GgufTensor t;
        t.type = GGML_X3;
        t.ne = {s.rec.cols, s.rec.rows};
        add_trellis(t, s);
        return t;
    }
    const auto & w = at(m + ".weight");
    if (w.shape.size() != 2) throw std::runtime_error("hf: " + m + ".weight is not a matrix");
    if (w.dtype == "U8" && has(m + ".weight_scale") && has(m + ".weight_scale_2")) {
        const auto & sc = at(m + ".weight_scale");
        const auto & g2 = at(m + ".weight_scale_2");
        if (w.shape[0] == 0 || w.shape[1] == 0 || (w.shape[1] % 64u) != 0 ||
            w.shape[1] > (std::numeric_limits<uint64_t>::max() / 2u))
            throw std::runtime_error("hf: " + m + ": invalid NVFP4 matrix shape");
        const uint64_t rows = w.shape[0], cols = w.shape[1] * 2u, nb = cols / 128u;
        if (sc.dtype != "F8_E4M3" || sc.shape.size() != 2 || sc.shape[0] != rows || sc.shape[1] != cols / 16u ||
            g2.dtype != "F32" || g2.bytes != 4u ||
            w.bytes != rows * (cols / 2u) || sc.bytes != rows * (cols / 16u))
            throw std::runtime_error("hf: " + m + ": NVFP4 scale shape/dtype mismatch");
        GgufTensor t;
        t.type = GGML_NVFP4G;
        t.ne = {cols, rows};
        t.bytes = rows * nb * 76u;
        t.make = [w, sc, g2, rows, cols, nb, m] {
            const auto qw = safetensors_read(w);
            const auto qs = safetensors_read(sc);
            const auto qg = safetensors_read(g2);
            if (qw.size() != size_t(rows * (cols / 2u)) ||
                qs.size() != size_t(rows * (cols / 16u)) ||
                qg.size() != 4u)
                throw std::runtime_error("hf: " + m + ": NVFP4 payload read size mismatch");
            float g = 0.0f;
            std::memcpy(&g, qg.data(), 4);
            if (!std::isfinite(g))
                throw std::runtime_error("hf: " + m + ": NVFP4 weight_scale_2 is not finite");
            std::vector<char> out(size_t(rows * nb * 76u));
            for (size_t r = 0; r < size_t(rows); ++r) {
                const char * wr = qw.data() + r * size_t(cols / 2u);
                const char * sr = qs.data() + r * size_t(cols / 16u);
                for (size_t b = 0; b < size_t(nb); ++b) {
                    char * dst = out.data() + (r * size_t(nb) + b) * 76u;
                    std::memcpy(dst, &g, 4);
                    std::memcpy(dst + 4u, sr + b * 8u, 8);
                    std::memcpy(dst + 12u, wr + b * 64u, 64);
                }
            }
            return out;
        };
        return t;
    }
    if (has(m + ".weight_scale_inv") && w.dtype == "F8_E4M3") {
        const auto & sc = at(m + ".weight_scale_inv");
        if (w.shape[0] == 0 || w.shape[1] == 0 || (w.shape[1] % 32) != 0)
            throw std::runtime_error("hf: " + m + ": invalid MXFP8 matrix shape");
        if (w.shape[0] > std::numeric_limits<uint64_t>::max() / w.shape[1])
            throw std::runtime_error("hf: " + m + ": MXFP8 element count overflow");
        const uint64_t elems = w.shape[0] * w.shape[1];
        if (!valid_mxfp8_scales(w, sc, elems))
            throw std::runtime_error("hf: " + m + ": MXFP8 weight/scale layout mismatch");
        if (w.shape[1] % 512) return mxfp8(w, sc);  // BF16, exact
        GgufTensor t;  // MXFP8 as stored, in GGML_MXFP8 rows: each row's E4M3 bytes, then its scales (stackable)
        t.type = GGML_MXFP8;
        t.ne = {w.shape[1], w.shape[0]};
        t.bytes = w.bytes + sc.bytes;
        t.make = [w, sc, elems] {
            const auto q = safetensors_read(w), s = safetensors_read(sc);
            const size_t rows = size_t(w.shape[0]), cols = size_t(w.shape[1]);
            if (q.size() != size_t(elems) || s.size() != size_t(elems / 32))
                throw std::runtime_error("hf: MXFP8 payload read size mismatch");
            std::vector<char> out(q.size() + s.size());
            for (size_t r = 0; r < rows; ++r) {
                std::memcpy(out.data() + r * (cols + cols / 32), q.data() + r * cols, cols);
                std::memcpy(out.data() + r * (cols + cols / 32) + cols, s.data() + r * (cols / 32), cols / 32);
            }
            return out;
        };
        return t;
    }
    return range(w, type_of(w), {w.shape[1], w.shape[0]});
}

GgufTensor HfFolder::stack(const std::vector<std::string> & modules, bool require_uniform, bool pad_mixed) const {
    if (modules.empty()) throw std::runtime_error("hf: empty expert stack");
    auto slices = std::make_shared<std::vector<X3SliceMeta>>();
    slices->reserve(modules.size());
    uint64_t total_bytes = 0;
    bool uniform = true;
    for (const auto & m : modules) {
        slices->push_back(make_x3_slice_meta(*this, m));
        const X3SliceMeta & s = slices->back();
        const X3SliceMeta & s0 = slices->front();
        if (s.rec.cols != s0.rec.cols || s.rec.rows != s0.rec.rows)
            throw std::runtime_error("hf: expert " + m + " shape differs");
        if (s.rec.words != s0.rec.words || s.rec.codec != s0.rec.codec || s.bytes != s0.bytes) {
            if (require_uniform)
                throw std::runtime_error("hf: expert " + m + " quantization differs in uniform bank");
            uniform = false;
        }
        if (s.bytes > std::numeric_limits<uint64_t>::max() - total_bytes)
            throw std::runtime_error("hf: expert stack byte size overflow");
        total_bytes += s.bytes;
    }
    const X3SliceMeta & s0 = slices->front();
    GgufTensor t;
    t.type = GGML_X3;
    t.ne = {s0.rec.cols, s0.rec.rows, modules.size()};
    t.bytes = total_bytes;
    t.file = s0.tr.file;
    t.uniform_slices = uniform && s0.rec.codec == X3_CODEC_MUL1;
    const bool padded = pad_mixed && !uniform;
    if (padded) {
        const int rows = int(s0.rec.rows), cols = int(s0.rec.cols);
        auto layouts = std::make_shared<std::vector<uint8_t>>();
        uint32_t most = 0;
        for (const X3SliceMeta & s : *slices) {
            most = std::max(most, s.rec.words);
            layouts->push_back(uint8_t(std::min<uint32_t>(s.rec.words / 8, 255)));
        }
        t.slot_bytes = x3_padded_slot_bytes(rows, cols, most);
        for (size_t e = 0; e < slices->size(); ++e)
            if (x3_padded_slot_words(rows, cols, t.slot_bytes) != most || !x3_mul1_words_ok((*slices)[e].rec.words))
                throw std::runtime_error("hf: expert " + modules[e] + " has no padded slot (" + std::to_string(rows) + " x " +
                                         std::to_string(cols) + ", " + std::to_string((*slices)[e].rec.words) +
                                         " trellis words; needs 128-aligned dims and 1.0 to 6.0 or 8.0 bpw)");
        t.slice_layouts = std::move(layouts);
    }
    ShardMaps::ShardTable st(shard_maps());
    struct X3ShardRefs { uint16_t tr = 0, suh = 0, svh = 0; };
    auto refs = std::make_shared<std::vector<X3ShardRefs>>();
    refs->reserve(slices->size());
    for (const X3SliceMeta & s : *slices) {
        refs->push_back({st.intern(s.tr.file, "X3 stack"), st.intern(s.suh.file, "X3 stack"),
                         st.intern(s.svh.file, "X3 stack")});
    }
    auto shards = std::move(st.files);
    auto read_part = [slices, shards, refs, slot = t.slot_bytes](uint64_t e, int part_idx, int n_parts,
                                                                 char * dst, size_t dst_bytes, bool drop_pages) {
        if (e >= slices->size()) throw std::runtime_error("hf: expert index");
        const X3SliceMeta & s = (*slices)[size_t(e)];
        const X3ShardRefs & r = (*refs)[size_t(e)];
        ShardMaps::write_x3_slice_part(s, (*shards)[r.tr], (*shards)[r.suh], (*shards)[r.svh],
                                       slot, dst, dst_bytes, drop_pages, part_idx, n_parts);
    };
    auto write_compact = [slices, shards, refs](size_t idx, char * dst) {
        const X3SliceMeta & s = (*slices)[idx];
        const X3ShardRefs & r = (*refs)[idx];
        std::memcpy(dst, &s.rec, sizeof s.rec);
        ShardMaps::write_x3_slice_part(s, (*shards)[r.tr], (*shards)[r.suh], (*shards)[r.svh],
                                       /*slot=*/0, dst + sizeof(X3Record), size_t(s.bytes - sizeof(X3Record)),
                                       false, 0, 1);
    };
    t.make_slice = [slices, write_compact](uint64_t e) {
        if (e >= slices->size()) throw std::runtime_error("hf: expert index");
        std::vector<char> out(size_t((*slices)[size_t(e)].bytes));
        write_compact(size_t(e), out.data());
        return out;
    };
    t.read_slice_body = [read_part](uint64_t e, char * dst, size_t dst_bytes, bool drop_pages) {
        read_part(e, 0, 1, dst, dst_bytes, drop_pages);
    };
    t.read_slice_part = std::move(read_part);
    t.slice_disk_order = make_slice_disk_order(
        *slices,
        [](const X3SliceMeta & s) -> const std::string & { return s.tr.file; },
        [](const X3SliceMeta & s) { return s.tr.begin; });
    t.make = [slices, write_compact, total_bytes] {
        std::vector<char> out(static_cast<size_t>(total_bytes));
        size_t off = 0;
        for (size_t i = 0; i < slices->size(); ++i) {
            write_compact(i, out.data() + off);
            off += size_t((*slices)[i].bytes);
        }
        return out;
    };
    return t;
}

GgufTensor HfFolder::fitq2_stack_impl(const std::vector<std::string> & modules, std::vector<char> * shared_in_out,
                                      uint32_t row_start, uint32_t row_count, GgufTensor * pair_up_out) const {
    if (shared_in_out) shared_in_out->clear();
    if (!fitq2_) throw std::runtime_error("hf: fitq2_stack called without a FITQ 2.0 manifest");
    if (modules.empty()) throw std::runtime_error("hf: empty FITQ 2.0 expert stack");
    if ((row_start % 128u) != 0 || (row_count % 128u) != 0)
        throw std::runtime_error("hf: FITQ 2.0 expert row slice must align to 128");
    ShardMaps::ShardTable st(shard_maps());
    auto intern_shard = [&](const SafeTensor & s) -> ShardMaps::Fitq2PartLoc {
        return s.bytes ? ShardMaps::Fitq2PartLoc{s.begin, uint32_t(s.bytes), st.intern(s.file, "FITQ 2.0 stack")}
                       : ShardMaps::Fitq2PartLoc{};
    };
    auto slices = std::make_shared<std::vector<ShardMaps::Fitq2Slice>>();
    slices->reserve(modules.size());
    auto layouts = std::make_shared<std::vector<uint8_t>>();
    layouts->reserve(modules.size());
    FitqMat base_hdr{};
    SafeTensor first_in_signs{};
    std::string first_stream_file, shared_sign_name;
    bool all_shared_sign = true, mixed_layouts = false;
    bool all_pair_2x = (row_start == 0 && row_count > 0);
    uint32_t max_slot = 0;

    for (size_t e = 0; e < modules.size(); ++e) {
        const auto * entry = find_fitq2(modules[e]);
        if (!entry) throw std::runtime_error("hf: missing FITQ 2.0 expert " + modules[e]);
        if (e == 0) shared_sign_name = entry->second.sign_in;
        else if (entry->second.sign_in != shared_sign_name) all_shared_sign = false;
        const fitq::V2MatParts p = fitq::resolve_fitq2_parts(*fitq2_, entry->first, entry->second, index_);
        const uint32_t eff_rows = (row_count > 0) ? row_count : p.hdr.rows;
        if (eff_rows == 0 || uint64_t(row_start) + uint64_t(eff_rows) > uint64_t(p.hdr.rows))
            throw std::runtime_error("hf: FITQ 2.0 expert " + modules[e] + " row slice out of bounds");
        const uint32_t tb = fitq_tile_bytes(p.hdr.code), kt = p.hdr.cols / 16u;
        const uint32_t full_nt = p.hdr.rows / 16u, sub_nt = eff_rows / 16u, nt0 = row_start / 16u;
        const uint64_t sub_stream_b = uint64_t(kt) * uint64_t(sub_nt) * uint64_t(tb);
        if (sub_stream_b > std::numeric_limits<uint32_t>::max())
            throw std::runtime_error("hf: FITQ 2.0 expert " + modules[e] + " stream bytes overflow");
        if (full_nt != 2u * sub_nt) all_pair_2x = false;
        FitqMat sl_hdr = p.hdr;
        sl_hdr.rows = eff_rows;
        sl_hdr.row_scale_bytes = eff_rows * 4u;
        sl_hdr.out_sign_bytes = p.hdr.rot_out_log2 ? (eff_rows / 8u) : 0u;
        sl_hdr.stream_bytes = uint32_t(sub_stream_b);
        if (e == 0) {
            base_hdr = sl_hdr;
            first_in_signs = p.in_signs;
            first_stream_file = p.streams.file;
        } else if (sl_hdr.rows != base_hdr.rows || sl_hdr.cols != base_hdr.cols ||
                   sl_hdr.rot_in_log2 != base_hdr.rot_in_log2 || sl_hdr.rot_out_log2 != base_hdr.rot_out_log2 ||
                   sl_hdr.flags != base_hdr.flags ||
                   sl_hdr.sign_bytes != base_hdr.sign_bytes || sl_hdr.out_sign_bytes != base_hdr.out_sign_bytes) {
            throw std::runtime_error("hf: FITQ 2.0 expert " + modules[e] + " shape or rotation differs in bank");
        }
        max_slot = std::max(max_slot, fitq::fitq2_slot_bytes(sl_hdr));
        const uint8_t lay = fitq2_pack_layout(sl_hdr.code, sl_hdr.rot_out_log2 == 7);
        if (e > 0 && lay != (*layouts)[0]) mixed_layouts = true;
        layouts->push_back(lay);
        ShardMaps::Fitq2PartLoc sr_loc = intern_shard(p.s_row);
        sr_loc.begin += uint64_t(row_start) * 4u;
        sr_loc.bytes = sl_hdr.row_scale_bytes;
        ShardMaps::Fitq2PartLoc out_loc = intern_shard(p.out_signs);
        if (out_loc.bytes > 0) { out_loc.begin += uint64_t(row_start) / 8u; out_loc.bytes = sl_hdr.out_sign_bytes; }
        slices->push_back({sl_hdr.code, sl_hdr.unit, sl_hdr.centre, sl_hdr.stream_bytes,
                           full_nt, nt0, sub_nt, tb,
                           intern_shard(p.in_signs), sr_loc, out_loc, intern_shard(p.streams)});
    }
    const uint32_t slot = max_slot;
    if (slot == 0 || modules.size() > std::numeric_limits<size_t>::max() / size_t(slot))
        throw std::runtime_error("hf: FITQ 2.0 expert stack byte size overflow");
    base_hdr.slot_bytes = slot;

    constexpr size_t kMaxSignCacheBytes = size_t(64) << 20;
    const bool pair_mode = (pair_up_out != nullptr) && all_pair_2x;
    const size_t n_exp = modules.size();
    const size_t in_cache_b = all_shared_sign ? size_t(base_hdr.sign_bytes) : (n_exp * size_t(base_hdr.sign_bytes));
    const size_t out_stride_b = pair_mode ? (2u * size_t(base_hdr.out_sign_bytes)) : size_t(base_hdr.out_sign_bytes);
    const bool cache_in = base_hdr.sign_bytes > 0 && in_cache_b <= kMaxSignCacheBytes;
    const bool cache_out = base_hdr.out_sign_bytes > 0 && (n_exp * out_stride_b) <= kMaxSignCacheBytes;
    std::shared_ptr<std::vector<char>> cached_in, cached_out;
    std::vector<ShardMaps::CoalescedRead> sign_reads;
    sign_reads.reserve((cache_in ? (all_shared_sign ? 1u : n_exp) : 0u) + (cache_out ? n_exp : 0u));
    if (cache_in) {
        cached_in = std::make_shared<std::vector<char>>(in_cache_b);
        const size_t in_cnt = all_shared_sign ? 1u : n_exp;
        for (size_t e = 0; e < in_cnt; ++e)
            sign_reads.push_back({(*slices)[e].in_signs, cached_in->data() + e * size_t(base_hdr.sign_bytes)});
    }
    if (cache_out) {
        cached_out = std::make_shared<std::vector<char>>(n_exp * out_stride_b);
        for (size_t e = 0; e < n_exp; ++e) {
            ShardMaps::Fitq2PartLoc ol = (*slices)[e].out_signs;
            if (pair_mode) ol.bytes = uint32_t(out_stride_b);
            sign_reads.push_back({ol, cached_out->data() + e * out_stride_b});
        }
    }
    ShardMaps::read_coalesced_spans(*st.files, sign_reads);
    if (all_shared_sign && shared_in_out) {
        FitqSlot hdr{};
        hdr.cols = base_hdr.cols; hdr.rot_in_log2 = base_hdr.rot_in_log2;
        hdr.flags = uint8_t(kFitqV2Flags | kFitqFlagInSign); hdr.sign_bytes = base_hdr.sign_bytes;
        shared_in_out->resize(sizeof hdr + size_t(base_hdr.sign_bytes));
        std::memcpy(shared_in_out->data(), &hdr, sizeof hdr);
        if (base_hdr.sign_bytes > 0) {
            if (cached_in) std::memcpy(shared_in_out->data() + sizeof hdr, cached_in->data(), base_hdr.sign_bytes);
            else st.maps->read_into(first_in_signs, shared_in_out->data() + sizeof hdr, false);
        }
    }
    auto disk_keys = std::make_shared<std::vector<uint64_t>>(n_exp, 0u);
    const auto shard_rank = st.shard_ranks();
    for (size_t e = 0; e < n_exp; ++e)
        (*disk_keys)[e] = pack_disk_key(shard_rank[(*slices)[e].streams.shard], (*slices)[e].streams.begin);
    auto shards = std::move(st.files);

    auto build_tensor = [&](bool second_half) {
        const uint64_t total_bytes = uint64_t(slot) * n_exp;
        GgufTensor t;
        t.type = GGML_FITQ2_EXPS;
        t.ne = {base_hdr.cols, base_hdr.rows, n_exp};
        t.bytes = total_bytes;
        t.file = first_stream_file;
        t.uniform_slices = !mixed_layouts;
        if (mixed_layouts) { t.slot_bytes = slot; t.slice_layouts = layouts; }
        t.slice_disk_order = disk_keys;
        t.read_slice_part = [slices, shards, cached_in, cached_out, all_shared_sign, base_hdr, out_stride_b, second_half](
                                uint64_t e, int part_idx, int n_parts, char * dst, size_t dst_bytes, bool drop_pages) {
            if (e >= slices->size()) throw std::runtime_error("hf: FITQ 2.0 expert index out of range");
            ShardMaps::Fitq2Slice sl = (*slices)[size_t(e)];
            if (second_half) {
                sl.nt0 = sl.sub_nt;
                sl.s_row.begin += sl.s_row.bytes;
                if (sl.out_signs.bytes) sl.out_signs.begin += sl.out_signs.bytes;
            }
            const char * in_p = cached_in
                ? (cached_in->data() + (all_shared_sign ? size_t(0) : (size_t(e) * size_t(base_hdr.sign_bytes))))
                : nullptr;
            const char * out_p = cached_out
                ? (cached_out->data() + size_t(e) * out_stride_b + (second_half ? size_t(base_hdr.out_sign_bytes) : 0u))
                : nullptr;
            ShardMaps::write_fitq2_slice_part(base_hdr, sl, *shards, dst, dst_bytes, drop_pages, in_p, out_p, part_idx, n_parts);
        };
        if (!second_half && pair_mode) {
            t.read_pair_slice_part = [slices, shards, cached_in, cached_out, all_shared_sign, base_hdr, out_stride_b](
                                         uint64_t e, int part_idx, int n_parts,
                                         char * dst0, size_t dst0_bytes, char * dst1, size_t dst1_bytes, bool drop_pages) {
                if (e >= slices->size()) throw std::runtime_error("hf: FITQ 2.0 expert index out of range");
                const auto & sl0 = (*slices)[size_t(e)];
                ShardMaps::Fitq2Slice sl1 = sl0;
                sl1.nt0 = sl0.sub_nt;
                sl1.s_row.begin += sl0.s_row.bytes;
                if (sl1.out_signs.bytes) sl1.out_signs.begin += sl0.out_signs.bytes;
                const char * in_p = cached_in
                    ? (cached_in->data() + (all_shared_sign ? size_t(0) : (size_t(e) * size_t(base_hdr.sign_bytes))))
                    : nullptr;
                const char * out0_p = cached_out ? (cached_out->data() + size_t(e) * out_stride_b) : nullptr;
                const char * out1_p = out0_p ? (out0_p + size_t(base_hdr.out_sign_bytes)) : nullptr;
                ShardMaps::write_fitq2_slice_part(base_hdr, sl0, *shards, dst0, dst0_bytes, drop_pages,
                                                  in_p, out0_p, part_idx, n_parts, &sl1, dst1, dst1_bytes, out1_p);
            };
        }
        const auto read_part = t.read_slice_part;
        t.read_slice_body = [read_part](uint64_t e, char * dst, size_t dst_bytes, bool drop_pages) {
            read_part(e, 0, 1, dst, dst_bytes, drop_pages);
        };
        const auto read_body = t.read_slice_body;
        t.make_slice = [read_body, slot](uint64_t e) {
            std::vector<char> out(static_cast<size_t>(slot));
            read_body(e, out.data(), out.size(), false);
            return out;
        };
        t.make = [read_body, n_exp, slot, total_bytes] {
            std::vector<char> out(static_cast<size_t>(total_bytes));
            for (size_t e = 0; e < n_exp; ++e) read_body(e, out.data() + e * size_t(slot), size_t(slot), false);
            return out;
        };
        return t;
    };
    if (pair_up_out) {
        if (!pair_mode) throw std::runtime_error("hf: FITQ 2.0 gate_up pair requires 2*row_count rows");
        *pair_up_out = build_tensor(true);
    }
    return build_tensor(false);
}

GgufTensor HfFolder::fitq2_stack(const std::vector<std::string> & modules, std::vector<char> * shared_in_out,
                                 uint32_t row_start, uint32_t row_count) const {
    return fitq2_stack_impl(modules, shared_in_out, row_start, row_count, nullptr);
}

void HfFolder::fitq2_gate_up_pair(const std::vector<std::string> & modules, uint32_t row_count,
                                  GgufTensor & gate_out, GgufTensor & up_out,
                                  std::vector<char> * shared_in_out) const {
    gate_out = fitq2_stack_impl(modules, shared_in_out, 0u, row_count, &up_out);
}

GgufTensor HfFolder::fitq2_int8row(const std::string & module) const {
    const auto * entry = find_fitq2_int8row(module);
    if (!entry) throw std::runtime_error("hf: missing FITQ 2.0 int8row table " + module);
    const fitq::V2TableParts parts = fitq::resolve_fitq2_int8row_parts(entry->first, entry->second, index_);
    const uint64_t rows = parts.rows, cols = parts.cols;
    if (rows > std::numeric_limits<uint64_t>::max() / (cols * 4u))
        throw std::runtime_error("hf: FITQ 2.0 int8row table byte size overflow");
    auto maps = shard_maps();
    auto scale_f = maps->open(parts.scale.file);
    auto data_f = maps->open(parts.data.file);
    const uint64_t scale_begin = parts.scale.begin;
    const uint64_t data_begin = parts.data.begin;

    GgufTensor t;
    t.type = GGML_F32;
    t.ne = {cols, rows};
    t.bytes = rows * cols * 4u;
    t.file = parts.data.file;
    t.gather = [scale_f, data_f, scale_begin, data_begin, rows, cols](const std::vector<uint64_t> & want, float * out) {
        if (want.empty()) return;
        std::vector<uint8_t> u8_buf(static_cast<size_t>(cols));
        uint8_t sc_buf[2];
        for (size_t i = 0; i < want.size(); ++i) {
            const uint64_t r = want[i];
            if (r >= rows) throw std::runtime_error("hf: FITQ 2.0 int8row index out of range");
            const int64_t gs = scale_f->read_at(sc_buf, 2u, scale_begin + r * 2u);
            const int64_t gu = data_f->read_at(u8_buf.data(), static_cast<size_t>(cols), data_begin + r * cols);
            if (gs != 2 || gu != int64_t(cols))
                throw std::runtime_error("hf: short read from FITQ 2.0 int8row table");
            fitq::decode_int8row_v2({sc_buf, 2u}, {u8_buf.data(), static_cast<size_t>(cols)}, {out + i * static_cast<size_t>(cols), static_cast<size_t>(cols)});
        }
    };
    const auto gather_fn = t.gather;
    t.make = [gather_fn, rows, cols] {
        std::vector<uint64_t> all(static_cast<size_t>(rows));
        for (uint64_t r = 0; r < rows; ++r) all[static_cast<size_t>(r)] = r;
        std::vector<char> out(static_cast<size_t>(rows * cols * 4u));
        gather_fn(all, reinterpret_cast<float *>(out.data()));
        return out;
    };
    return t;
}

GgufTensor HfFolder::plain_stack(const std::vector<std::string> & modules) const {
    if (modules.empty()) throw std::runtime_error("hf: empty plain expert stack");
    ShardMaps::ShardTable st(shard_maps());
    struct PlainSlice { uint64_t begin = 0; uint16_t shard = 0; };
    auto slices = std::make_shared<std::vector<PlainSlice>>();
    slices->reserve(modules.size());
    const SafeTensor & w0 = at(modules[0] + ".weight");
    if (w0.shape.size() != 2 || w0.shape[0] == 0 || w0.shape[1] == 0)
        throw std::runtime_error("hf: expert " + modules[0] + ".weight is not a 2D matrix");
    const uint32_t ty = type_of(w0);
    const uint64_t rows = w0.shape[0], cols = w0.shape[1], elem_b = (ty == GGML_F32) ? 4u : 2u;
    if (rows > std::numeric_limits<uint64_t>::max() / cols || rows * cols > std::numeric_limits<uint64_t>::max() / elem_b)
        throw std::runtime_error("hf: plain expert stack slice overflow");
    const uint64_t slice_bytes = rows * cols * elem_b;
    if (modules.size() > std::numeric_limits<uint64_t>::max() / slice_bytes)
        throw std::runtime_error("hf: plain expert stack byte size overflow");
    for (const std::string & m : modules) {
        const SafeTensor & w = at(m + ".weight");
        if (w.shape != w0.shape || w.dtype != w0.dtype || w.bytes != slice_bytes)
            throw std::runtime_error("hf: plain expert " + m + ".weight shape/dtype/size differs in stack");
        slices->push_back({w.begin, st.intern(w.file, "plain expert stack")});
    }
    auto disk_keys = std::make_shared<std::vector<uint64_t>>(modules.size(), 0u);
    const auto shard_rank = st.shard_ranks();
    for (size_t e = 0; e < modules.size(); ++e)
        (*disk_keys)[e] = pack_disk_key(shard_rank[(*slices)[e].shard], (*slices)[e].begin);
    auto shards = std::move(st.files);
    GgufTensor t;
    t.type = ty; t.ne = {cols, rows, modules.size()}; t.bytes = slice_bytes * modules.size();
    t.file = w0.file; t.uniform_slices = true; t.slice_disk_order = std::move(disk_keys);
    t.read_slice_body = [slices, shards, slice_bytes](uint64_t e, char * dst, size_t dst_bytes, bool drop_pages) {
        if (e >= slices->size()) throw std::runtime_error("hf: plain expert index out of range");
        if (!dst || dst_bytes != size_t(slice_bytes))
            throw std::invalid_argument("hf: plain expert destination size mismatch");
        const auto & sl = (*slices)[size_t(e)];
        ShardMaps::read_file_range((*shards)[sl.shard], sl.begin, slice_bytes, dst, drop_pages, "plain expert");
    };
    const auto read_body = t.read_slice_body;
    t.make_slice = [read_body, slice_bytes](uint64_t e) {
        std::vector<char> out(static_cast<size_t>(slice_bytes));
        read_body(e, out.data(), out.size(), false);
        return out;
    };
    t.make = [read_body, count = modules.size(), slice_bytes] {
        std::vector<char> out(static_cast<size_t>(slice_bytes * count));
        for (size_t e = 0; e < count; ++e) read_body(e, out.data() + e * size_t(slice_bytes), size_t(slice_bytes), false);
        return out;
    };
    return t;
}

GgufTensor HfFolder::norm(const std::string & n, bool plus_one) const {
    const SafeTensor s = at(n);
    if (s.shape.size() != 1 || s.shape[0] == 0)
        throw std::runtime_error("hf: " + n + " is not a non-empty 1D norm vector");
    if (s.dtype != "F32" && s.dtype != "BF16" && s.dtype != "F16")
        throw std::runtime_error("hf: " + n + " unsupported norm dtype " + s.dtype);
    const uint64_t in_es = (s.dtype == "F32") ? 4u : 2u;
    if (s.shape[0] > std::numeric_limits<uint64_t>::max() / 4u || s.bytes != s.shape[0] * in_es)
        throw std::runtime_error("hf: " + n + " norm payload size mismatch");
    GgufTensor t;
    t.type = GGML_F32;
    t.ne = {s.shape[0]};
    t.bytes = s.shape[0] * 4;
    t.make = [s, plus_one] {
        const auto raw = safetensors_read(s);
        const size_t n = size_t(s.shape[0]);
        std::vector<char> out(n * 4);
        for (size_t i = 0; i < n; ++i) {
            float f;
            if (s.dtype == "F32") std::memcpy(&f, raw.data() + 4 * i, 4);
            else { uint16_t v; std::memcpy(&v, raw.data() + 2 * i, 2); f = s.dtype == "BF16" ? bf16_value(v) : f16_value(v); }
            if (plus_one) f += 1.0f;
            std::memcpy(out.data() + 4 * i, &f, 4);
        }
        return out;
    };
    return t;
}

GgufTensor HfFolder::plain(const std::string & n) const {
    const auto & s = at(n);
    std::vector<uint64_t> ne(s.shape.rbegin(), s.shape.rend());  // GGUF order: the contiguous dimension first
    return range(s, type_of(s), std::move(ne));
}

// ---- MLX affine 4-bit (group 32) ----
namespace {

// BF16 bits -> FP16 bits. Exact for every normal FP16 value; a value in FP16's subnormal range rounds to the nearest
// subnormal (TensorFold's Flash-Next folder: 2,501 of 11.2 billion scales / biases, all below 7.3e-6, moved by at most
// 3e-8). Out of FP16 range is an error (the repack would change the weights).
uint16_t bf16_to_f16_exact(uint16_t b, const std::string & what) {
    const uint32_t u = uint32_t(b) << 16, sign = (u >> 16) & 0x8000u;
    const int exp = int((u >> 23) & 0xff) - 127;
    const uint32_t mant = u & 0x7fffffu;  // BF16: the low 16 bits are zero
    if (((u >> 23) & 0xff) == 0 && mant == 0) return uint16_t(sign);
    if (((u >> 23) & 0xff) == 0xff || exp > 15) throw std::runtime_error("hf: " + what + ": a BF16 scale / bias is outside FP16");
    if (exp >= -14) return uint16_t(sign | uint32_t(exp + 15) << 10 | mant >> 13);
    // FP16 subnormal: value = m 2^-24 needs an integer m
    const int shift = -14 - exp;                         // 1 .. : the implicit bit moves into the mantissa
    const uint32_t full = (mant | 0x800000u) >> 13;      // 11 bits: 1.mmmmmmm0000
    if (shift > 11) return uint16_t(sign);  // below half the smallest FP16 subnormal
    uint32_t r = full >> shift; const uint32_t rem = full & ((1u << shift) - 1), half = 1u << (shift - 1);
    if (rem > half || (rem == half && (r & 1u))) ++r;
    return uint16_t(sign | r);
}
float bf16_f(uint16_t v) { uint32_t u = uint32_t(v) << 16; float f; std::memcpy(&f, &u, 4); return f; }
struct Affine {  // one MLX affine 4-bit matrix (or a bank: [experts][rows][cols / 8])
    SafeTensor w, s, b; uint64_t experts = 1, rows = 0, cols = 0;
};
Affine affine_of(const HfFolder & h, const std::string & m) {
    Affine a{h.at(m + ".weight"), h.at(m + ".scales"), h.at(m + ".biases")};
    if (a.w.dtype != "U32" || a.s.dtype != "BF16" || a.b.dtype != "BF16") throw std::runtime_error("hf: " + m + " is not MLX affine 4-bit");
    const auto & ws = a.w.shape;
    if (ws.size() == 3) { a.experts = ws[0]; a.rows = ws[1]; a.cols = ws[2] * 8; }
    else if (ws.size() == 2) { a.rows = ws[0]; a.cols = ws[1] * 8; }
    else throw std::runtime_error("hf: " + m + ".weight rank");
    uint64_t words = a.w.bytes / 4;  // the shape is checked against the stored bytes by division: a product could wrap
    for (const uint64_t d : ws) { if (d == 0 || words % d) throw std::runtime_error("hf: " + m + ".weight: shape and size differ"); words /= d; }
    if (words != 1 || a.w.bytes % 4 || a.cols % 32) throw std::runtime_error("hf: " + m + ".weight: shape and size differ, or a column group is cut");
    if (a.s.bytes != a.experts * a.rows * (a.cols / 32) * 2 || a.b.bytes != a.s.bytes)
        throw std::runtime_error("hf: " + m + ": only group 32 is read as Q4_1 (scales " + std::to_string(a.s.bytes) + " bytes)");
    return a;
}
constexpr uint64_t kQ41 = 20;  // bytes per 32 weights: d, m (FP16), 16 bytes of nibbles

// rows [r0, r0 + n) of slice `e` (every row: words, scales, biases) from the three byte arrays
void q4_1_rows(const Affine & a, const char * w, const char * s, const char * b, uint64_t r0, uint64_t n, char * out, const std::string & what) {
    const uint64_t words = a.cols / 8, groups = a.cols / 32;
    for (uint64_t r = r0; r < r0 + n; ++r) {
        const auto * wr = reinterpret_cast<const uint32_t *>(w) + r * words;
        const auto * sr = reinterpret_cast<const uint16_t *>(s) + r * groups;
        const auto * br = reinterpret_cast<const uint16_t *>(b) + r * groups;
        char * o = out + (r - r0) * groups * kQ41;
        for (uint64_t g = 0; g < groups; ++g) {
            const uint16_t d = bf16_to_f16_exact(sr[g], what), mn = bf16_to_f16_exact(br[g], what);
            std::memcpy(o + g * kQ41, &d, 2); std::memcpy(o + g * kQ41 + 2, &mn, 2);
            auto q = [&](uint64_t e) { return uint8_t((wr[g * 4 + e / 8] >> (4 * (e % 8))) & 15u); };
            for (int i = 0; i < 16; ++i) o[g * kQ41 + 4 + i] = char(q(i) | q(i + 16) << 4);
        }
    }
}
void affine_rows_f32(const Affine & a, const char * w, const char * s, const char * b, uint64_t r0, uint64_t n, float * out) {
    const uint64_t words = a.cols / 8, groups = a.cols / 32;
    for (uint64_t r = r0; r < r0 + n; ++r) {
        const auto * wr = reinterpret_cast<const uint32_t *>(w) + r * words;
        const auto * sr = reinterpret_cast<const uint16_t *>(s) + r * groups;
        const auto * br = reinterpret_cast<const uint16_t *>(b) + r * groups;
        for (uint64_t c = 0; c < a.cols; ++c)
            out[(r - r0) * a.cols + c] = float((wr[c / 8] >> (4 * (c % 8))) & 15u) * bf16_f(sr[c / 32]) + bf16_f(br[c / 32]);
    }
}

// (reorder() moved above HfFolder::matrix so reordered MXFP8/BF16 matrices share it)

// (ShardMaps moved above for shared use by stack() and expert/row builders)

}  // namespace

bool HfFolder::affine4(const std::string & m) const {
    return has(m + ".weight") && has(m + ".scales") && has(m + ".biases") && at(m + ".weight").dtype == "U32";
}

GgufTensor HfFolder::q4(const std::string & m, const BlockOrder & rows, const BlockOrder & cols) const {
    const Affine a = affine_of(*this, m);
    if (a.experts != 1) throw std::runtime_error("hf: " + m + " is a bank (q4_experts)");
    if (!cols.order.empty() && (cols.block % 32 || cols.offset % 32)) throw std::runtime_error("hf: column blocks of " + m + " split a group");
    GgufTensor t; t.type = GGML_Q4_1; t.ne = {a.cols, a.rows}; t.bytes = a.rows * (a.cols / 32) * kQ41;
    t.make = [a, rows, cols, m] {
        const auto w = safetensors_read(a.w), s = safetensors_read(a.s), b = safetensors_read(a.b);
        std::vector<char> out(a.rows * (a.cols / 32) * kQ41);
        q4_1_rows(a, w.data(), s.data(), b.data(), 0, a.rows, out.data(), m);
        BlockOrder c = cols; c.block /= 32; c.offset /= 32;
        out = reorder(std::move(out), c, a.cols / 32, kQ41, a.rows);
        return reorder(std::move(out), rows, a.rows, (a.cols / 32) * kQ41);
    };
    return t;
}

GgufTensor HfFolder::q4_cols(const std::vector<std::string> & ms) const {
    std::vector<Affine> as; for (const auto & m : ms) as.push_back(affine_of(*this, m));
    uint64_t cols = 0; for (const auto & a : as) { if (a.rows != as[0].rows || a.experts != 1) throw std::runtime_error("hf: column concat shapes"); cols += a.cols; }
    GgufTensor t; t.type = GGML_Q4_1; t.ne = {cols, as[0].rows}; t.bytes = as[0].rows * (cols / 32) * kQ41;
    t.make = [as, cols, ms] {
        const uint64_t rows = as[0].rows, line = (cols / 32) * kQ41;
        std::vector<char> out(rows * line); uint64_t at = 0;
        for (size_t i = 0; i < as.size(); ++i) {
            const auto w = safetensors_read(as[i].w), s = safetensors_read(as[i].s), b = safetensors_read(as[i].b);
            const uint64_t part = (as[i].cols / 32) * kQ41; std::vector<char> one(rows * part);
            q4_1_rows(as[i], w.data(), s.data(), b.data(), 0, rows, one.data(), ms[i]);
            for (uint64_t r = 0; r < rows; ++r) std::memcpy(out.data() + r * line + at, one.data() + r * part, part);
            at += part;
        }
        return out;
    };
    return t;
}

GgufTensor HfFolder::q4_experts(const std::string & m) const {
    const Affine a = affine_of(*this, m);
    const uint64_t per = a.rows * (a.cols / 32) * kQ41;
    GgufTensor t; t.type = GGML_Q4_1; t.ne = {a.cols, a.rows, a.experts}; t.bytes = a.experts * per;
    auto maps = shard_maps();
    t.make_slice = [a, per, m, maps](uint64_t e) {
        if (e >= a.experts) throw std::runtime_error("hf: expert index");
        std::vector<char> out(per);
        const uint64_t wb = a.rows * (a.cols / 8) * 4, sb = a.rows * (a.cols / 32) * 2;
        q4_1_rows(a, maps->at(a.w) + e * wb, maps->at(a.s) + e * sb, maps->at(a.b) + e * sb, 0, a.rows, out.data(), m);
        return out;
    };
    t.make = [t] { std::vector<char> out; for (uint64_t e = 0; e < t.ne[2]; ++e) { const auto s = t.make_slice(e); out.insert(out.end(), s.begin(), s.end()); } return out; };
    return t;
}

namespace {
struct ExpertRows { uint64_t experts = 0, rows = 0, cols = 0, row0 = 0, stride = 1, nrows = 0; };
ExpertRows expert_rows(const SafeTensor & w, uint64_t cols, uint64_t row0, uint64_t stride, uint64_t nrows, const std::string & m) {
    if (w.shape.size() != 3) throw std::runtime_error("hf: " + m + " is not an expert stack [experts][rows][..]");
    ExpertRows r{w.shape[0], w.shape[1], cols, row0, stride, nrows ? nrows : (w.shape[1] - row0 + stride - 1) / stride};
    if (!stride || row0 + (r.nrows - 1) * stride >= r.rows) throw std::runtime_error("hf: " + m + " row selection out of range");
    return r;
}
}  // namespace

GgufTensor HfFolder::nvfp4_experts(const std::string & m, uint64_t row0, uint64_t stride, uint64_t nrows) const {
    const SafeTensor w = at(m), sc = at(m + "_scale"), amax = at(m + "_amax"), den = at(m + "_outer_scale_denominator");
    if (w.dtype != "U8" || sc.dtype != "F8_E4M3" || amax.dtype != "F32" || den.dtype != "F32" || den.bytes != 4)
        throw std::runtime_error("hf: " + m + " is not a modelopt NVFP4 expert stack");
    const ExpertRows r = expert_rows(w, hf_dim(w, 2) * 2, row0, stride, nrows, m);
    if (r.cols % 128 || sc.shape.size() != 3 || sc.shape[2] * 16 != r.cols || sc.shape[1] != r.rows || amax.bytes != r.experts * 4)
        throw std::runtime_error("hf: " + m + " NVFP4 scale shapes");
    const uint64_t nb = r.cols / 128, per = r.nrows * nb * 76;
    GgufTensor t; t.type = GGML_NVFP4G; t.ne = {r.cols, r.nrows, r.experts}; t.bytes = r.experts * per;
    auto maps = shard_maps();
    t.make_slice = [r, w, sc, amax, den, per, nb, maps](uint64_t e) {
        if (e >= r.experts) throw std::runtime_error("hf: expert index");
        float a, d;
        std::memcpy(&a, maps->at(amax) + e * 4, 4);
        std::memcpy(&d, maps->at(den), 4);
        const float g = a / d;  // the expert's global scale: amax / (6 x 448)
        const char * wq = maps->at(w) + e * r.rows * (r.cols / 2), * ws = maps->at(sc) + e * r.rows * (r.cols / 16);
        std::vector<char> out(per);
        for (uint64_t i = 0; i < r.nrows; ++i) {
            const uint64_t row = r.row0 + i * r.stride;
            for (uint64_t b = 0; b < nb; ++b) {
                char * o = out.data() + (i * nb + b) * 76;
                std::memcpy(o, &g, 4);
                std::memcpy(o + 4, ws + row * (r.cols / 16) + b * 8, 8);
                std::memcpy(o + 12, wq + row * (r.cols / 2) + b * 64, 64);
            }
        }
        return out;
    };
    t.make = [t] { std::vector<char> out; for (uint64_t e = 0; e < t.ne[2]; ++e) { const auto s = t.make_slice(e); out.insert(out.end(), s.begin(), s.end()); } return out; };
    return t;
}

GgufTensor HfFolder::mxfp8_experts(const std::string & m, uint64_t row0, uint64_t stride, uint64_t nrows) const {
    const SafeTensor w = at(m), sc = at(m + "_scale");
    if (w.dtype != "F8_E4M3" || sc.dtype != "U8") throw std::runtime_error("hf: " + m + " is not an MXFP8 expert stack");
    const ExpertRows r = expert_rows(w, hf_dim(w, 2), row0, stride, nrows, m);
    if (r.cols % 32 || sc.shape.size() != 3 || sc.shape[1] != r.rows || sc.shape[2] * 32 != r.cols)
        throw std::runtime_error("hf: " + m + " MXFP8 scale shapes (one E8M0 per 32 along a row)");
    const uint64_t rb = r.cols + r.cols / 32, per = r.nrows * rb;
    GgufTensor t; t.type = GGML_MXFP8; t.ne = {r.cols, r.nrows, r.experts}; t.bytes = r.experts * per;
    auto maps = shard_maps();
    t.make_slice = [r, w, sc, rb, per, maps](uint64_t e) {
        if (e >= r.experts) throw std::runtime_error("hf: expert index");
        const char * wq = maps->at(w) + e * r.rows * r.cols, * ws = maps->at(sc) + e * r.rows * (r.cols / 32);
        std::vector<char> out(per);
        for (uint64_t i = 0; i < r.nrows; ++i) {
            const uint64_t row = r.row0 + i * r.stride;
            std::memcpy(out.data() + i * rb, wq + row * r.cols, r.cols);
            std::memcpy(out.data() + i * rb + r.cols, ws + row * (r.cols / 32), r.cols / 32);
        }
        return out;
    };
    t.make = [t] { std::vector<char> out; for (uint64_t e = 0; e < t.ne[2]; ++e) { const auto s = t.make_slice(e); out.insert(out.end(), s.begin(), s.end()); } return out; };
    return t;
}

GgufTensor HfFolder::mxfp4_expert_list(const std::vector<std::string> & modules) const {
    if (modules.empty()) throw std::runtime_error("hf: empty MXFP4 expert list");
    struct Mxfp4Slice { uint64_t w_begin = 0, sc_begin = 0; uint16_t w_shard = 0, sc_shard = 0; };
    ShardMaps::ShardTable st(shard_maps());
    auto slices = std::make_shared<std::vector<Mxfp4Slice>>();
    slices->reserve(modules.size());
    std::string first_w_file;
    uint64_t rows = 0, cols = 0;
    for (size_t i = 0; i < modules.size(); ++i) {
        const SafeTensor w = at(modules[i] + ".weight"), sc = at(modules[i] + ".weight_scale");
        if (w.dtype != "U8" || sc.dtype != "U8" || w.shape.size() != 2 || sc.shape.size() != 2)
            throw std::runtime_error("hf: " + modules[i] + " is not an MXFP4 U8 weight + U8 weight_scale matrix");
        const uint64_t r = w.shape[0];
        if (r == 0 || w.shape[1] == 0 || w.shape[1] > (std::numeric_limits<uint64_t>::max() / 2u))
            throw std::runtime_error("hf: " + modules[i] + " invalid MXFP4 weight shape");
        const uint64_t c = w.shape[1] * 2u, nb_i = c / 32u;
        if ((c % 32u) != 0 || sc.shape[0] != r || sc.shape[1] != nb_i)
            throw std::runtime_error("hf: " + modules[i] + " MXFP4 scale shape mismatch");
        if (r > std::numeric_limits<uint64_t>::max() / (nb_i * 17u))
            throw std::runtime_error("hf: " + modules[i] + " MXFP4 tensor size overflow");
        if (w.bytes != r * w.shape[1] || sc.bytes != r * nb_i)
            throw std::runtime_error("hf: " + modules[i] + " MXFP4 payload size mismatch (truncated safetensors)");
        if (i == 0) { rows = r; cols = c; first_w_file = w.file; }
        else if (r != rows || c != cols) throw std::runtime_error("hf: " + modules[i] + " MXFP4 expert shape differs");
        slices->push_back({w.begin, sc.begin, st.intern(w.file, "MXFP4 stack"), st.intern(sc.file, "MXFP4 stack")});
    }
    const uint64_t nb = cols / 32u, per = rows * nb * 17u, total_w_bytes = rows * nb * 16u;
    if (modules.size() > std::numeric_limits<uint64_t>::max() / per)
        throw std::runtime_error("hf: MXFP4 expert list byte size overflow");

    auto disk_keys = std::make_shared<std::vector<uint64_t>>(slices->size(), 0u);
    const auto shard_rank = st.shard_ranks();
    for (size_t e = 0; e < slices->size(); ++e)
        (*disk_keys)[e] = pack_disk_key(shard_rank[(*slices)[e].w_shard], (*slices)[e].w_begin);
    auto shards = std::move(st.files);

    GgufTensor t;
    t.type = GGML_MXFP4;
    t.ne = {cols, rows, modules.size()};
    t.bytes = modules.size() * per;
    t.file = std::move(first_w_file);
    t.uniform_slices = true;
    t.slice_disk_order = std::move(disk_keys);
    t.read_slice_rows = [slices, shards, rows, nb, total_w_bytes](
                            uint64_t e, uint64_t row0, uint64_t nrows,
                            char * dst_raw, size_t dst_bytes, bool drop_pages) {
        if (e >= slices->size()) throw std::runtime_error("hf: MXFP4 expert index");
        if (row0 > rows || nrows > rows - row0)
            throw std::invalid_argument("hf: MXFP4 read_slice_rows row range out of bounds");
        if (uint64_t(dst_bytes) != nrows * nb * 17u || (nrows > 0 && !dst_raw))
            throw std::invalid_argument("hf: MXFP4 read_slice_rows destination size mismatch");
        if (nrows == 0) return;
        const Mxfp4Slice & sl = (*slices)[size_t(e)];
        const auto & wf = (*shards)[sl.w_shard], & sf = (*shards)[sl.sc_shard];
        const uint64_t nblk = nrows * nb, w_off = sl.w_begin + row0 * nb * 16u, w_bytes = nblk * 16u;
        const uint64_t s_off = sl.sc_begin + row0 * nb, s_bytes = nblk;
        const char * w_ptr = nullptr;
        thread_local std::vector<char> wbuf, sbuf;
        if (drop_pages && w_bytes >= 65536u && wf->direct_io_available())
            (void)ShardMaps::read_coalesced_direct(wf, w_off, w_off + w_bytes, w_ptr);
        if (!w_ptr) {
            if (wbuf.size() < size_t(w_bytes)) wbuf.resize(size_t(w_bytes));
            ShardMaps::read_file_range(wf, w_off, w_bytes, wbuf.data(), false, "mxfp4 weights");
            if (drop_pages && total_w_bytes >= 65536u) ShardMaps::drop_pages_inward(*wf, w_off, w_bytes);
            w_ptr = wbuf.data();
        }
        if (sbuf.size() < size_t(s_bytes)) sbuf.resize(size_t(s_bytes));
        ShardMaps::read_file_range(sf, s_off, s_bytes, sbuf.data(), false, "mxfp4 scales");
        hf_repack_mxfp4_blocks(reinterpret_cast<const uint8_t *>(w_ptr),
                               reinterpret_cast<const uint8_t *>(sbuf.data()),
                               reinterpret_cast<uint8_t *>(dst_raw), nblk);
    };
    const auto read_rows = t.read_slice_rows;
    t.read_slice_body = [read_rows, rows](uint64_t e, char * dst_raw, size_t dst_bytes, bool drop_pages) {
        read_rows(e, 0, rows, dst_raw, dst_bytes, drop_pages);
    };
    const auto read_body = t.read_slice_body;
    t.make_slice = [read_body, per](uint64_t e) {
        std::vector<char> out(static_cast<size_t>(per));
        read_body(e, out.data(), out.size(), true);
        return out;
    };
    t.make = [read_body, count = modules.size(), per, total = t.bytes] {
        std::vector<char> out(static_cast<size_t>(total));
        for (size_t e = 0; e < count; ++e) read_body(e, out.data() + e * size_t(per), size_t(per), true);
        return out;
    };
    return t;
}

GgufTensor HfFolder::q4_rows(const std::vector<std::string> & ms) const {
    auto as = std::make_shared<std::vector<Affine>>(); auto starts = std::make_shared<std::vector<uint64_t>>();
    uint64_t rows = 0;
    if (ms.empty()) throw std::runtime_error("hf: a row-gathered table without parts");
    for (const auto & m : ms) {
        as->push_back(affine_of(*this, m));
        if (as->back().cols != as->front().cols || as->back().experts != 1) throw std::runtime_error("hf: row concat shapes");
        starts->push_back(rows); rows += as->back().rows;
    }
    const uint64_t cols = as->front().cols;
    GgufTensor t; t.type = GGML_Q4_1; t.ne = {cols, rows}; t.bytes = rows * (cols / 32) * kQ41;
    auto maps = shard_maps();
    t.gather = [as, starts, maps, cols, rows](const std::vector<uint64_t> & want, float * out) {
        for (size_t i = 0; i < want.size(); ++i) {
            if (want[i] >= rows) throw std::runtime_error("hf: row " + std::to_string(want[i]) + " of a table with " + std::to_string(rows) + " rows");
            const size_t k = size_t(std::upper_bound(starts->begin(), starts->end(), want[i]) - starts->begin()) - 1;
            const Affine & a = (*as)[k];
            affine_rows_f32(a, maps->at(a.w), maps->at(a.s), maps->at(a.b), want[i] - (*starts)[k], 1, out + i * cols);
        }
    };
    t.warm = [as](int threads) {
        std::vector<const SafeTensor *> parts; for (const auto & a : *as) for (const SafeTensor * p : {&a.w, &a.s, &a.b}) parts.push_back(p);
        std::atomic<size_t> next{0}, done{0}; std::vector<std::thread> pool;
        for (int i = 0; i < std::max(1, threads); ++i) pool.emplace_back([&] {
            std::vector<char> buf(size_t(1) << 24);
            for (size_t j; (j = next++) < parts.size();) {
                const SafeTensor & p = *parts[j]; const tqllm::os::ReadFile f(p.file); if (!f.ok()) continue;
                for (uint64_t at = 0; at < p.bytes; at += buf.size()) {
                    const int64_t r = f.read_at(buf.data(), size_t(std::min<uint64_t>(buf.size(), p.bytes - at)), p.begin + at);
                    if (r <= 0) break;
                    done += size_t(r);
                }
            }
        });
        for (auto & th : pool) th.join();
        return size_t(done);
    };
    t.make = []() -> std::vector<char> { throw std::runtime_error("hf: a row-gathered table is read by row (gather_rows), not whole"); };
    return t;
}

GgufTensor HfFolder::dequant(const std::string & m, uint32_t type, const BlockOrder & rows, uint64_t row0, uint64_t nrows) const {
    const uint64_t es = type == GGML_F32 ? 4 : 2;
    GgufTensor t; t.type = type;
    if (affine4(m)) {
        const Affine a = affine_of(*this, m);
        if (row0 >= a.rows || nrows > a.rows - row0)  // the config names the rows
            throw std::runtime_error("hf: " + m + ".weight has " + std::to_string(a.rows) + " rows, asked for " + std::to_string(nrows) + " from " + std::to_string(row0));
        const uint64_t n = nrows ? nrows : a.rows - row0;  // the size of the result cannot wrap: at most 8 times the stored bytes
        t.ne = {a.cols, n}; t.bytes = a.cols * n * es;
        t.make = [a, rows, row0, n, type, es] {
            const auto w = safetensors_read(a.w), s = safetensors_read(a.s), b = safetensors_read(a.b);
            std::vector<float> f(a.cols * n); affine_rows_f32(a, w.data(), s.data(), b.data(), row0, n, f.data());
            std::vector<char> out(f.size() * es);
            for (size_t i = 0; i < f.size(); ++i) {
                if (type == GGML_F32) std::memcpy(out.data() + 4 * i, &f[i], 4);
                else { const uint16_t v = type == GGML_BF16 ? hf_to_bf16(f[i]) : hf_to_f16(f[i]); std::memcpy(out.data() + 2 * i, &v, 2); }
            }
            return reorder(std::move(out), rows, n, a.cols * es);
        };
        return t;
    }
    const auto & s = at(m + ".weight");
    if (s.shape.size() != 2) throw std::runtime_error("hf: " + m + ".weight is not a matrix");
    if (row0 >= s.shape[0] || nrows > s.shape[0] - row0)
        throw std::runtime_error("hf: " + m + ".weight has " + std::to_string(s.shape[0]) + " rows, asked for " + std::to_string(nrows) + " from " + std::to_string(row0));
    const uint64_t n = nrows ? nrows : s.shape[0] - row0;
    if (n == s.shape[0]) return values(m + ".weight", type, {s.shape[0], s.shape[1]}, nullptr, rows);
    SafeTensor part = s;  // the rows are contiguous in the file
    const uint64_t row = s.bytes / s.shape[0];
    part.begin += row0 * row; part.bytes = n * row; part.shape[0] = n;
    return hf_tensor_values(part, m + ".weight", type, {n, s.shape[1]}, nullptr, rows);
}

GgufTensor HfFolder::values(const std::string & n, uint32_t type, std::vector<uint64_t> ne, float (*f)(float), const BlockOrder & rows) const {
    return hf_tensor_values(at(n), n, type, std::move(ne), f, rows);
}

GgufTensor hf_tensor_values(const SafeTensor & s, const std::string & n, uint32_t type, std::vector<uint64_t> ne,
                            float (*f)(float), const HfBlockOrder & rows) {
    if (ne.empty()) throw std::runtime_error("hf: " + n + ": empty tensor shape");
    uint64_t count = 1;
    for (auto d : ne) {
        if (d == 0) throw std::runtime_error("hf: " + n + ": zero tensor dimension");
        if (count > std::numeric_limits<uint64_t>::max() / d)
            throw std::runtime_error("hf: " + n + ": shape element count overflow");
        count *= d;
    }
    const uint64_t in_es = s.dtype == "F32" ? 4 : 2;
    if (s.dtype != "BF16" && s.dtype != "F16" && s.dtype != "F32") throw std::runtime_error("hf: " + n + " dtype " + s.dtype);
    if (count > std::numeric_limits<uint64_t>::max() / 4u || count * in_es != s.bytes)
        throw std::runtime_error("hf: " + n + ": shape does not match the stored size");
    const uint64_t es = type == GGML_F32 ? 4 : 2;
    GgufTensor t; t.type = type; t.ne.assign(ne.rbegin(), ne.rend()); t.bytes = count * es;
    const uint64_t line = ne.size() > 1 ? count / ne[0] : 1, lines = ne.size() > 1 ? ne[0] : count;
    t.make = [s, type, f, rows, count, es, line, lines] {
        const auto raw = safetensors_read(s);
        std::vector<char> out(count * es);
        for (uint64_t i = 0; i < count; ++i) {
            float v;
            if (s.dtype == "F32") std::memcpy(&v, raw.data() + 4 * i, 4);
            else { uint16_t h; std::memcpy(&h, raw.data() + 2 * i, 2); v = s.dtype == "BF16" ? bf16_f(h) : f16_value(h); }
            if (f) v = f(v);
            if (type == GGML_F32) std::memcpy(out.data() + 4 * i, &v, 4);
            else { const uint16_t o = type == GGML_BF16 ? hf_to_bf16(v) : hf_to_f16(v); std::memcpy(out.data() + 2 * i, &o, 2); }
        }
        return reorder(std::move(out), rows, lines, line * es);
    };
    return t;
}

std::string hf_folder_arch(const std::string & path) {
    std::error_code ec;
    if (!fs::is_directory(path, ec)) return {};
    std::string txt;
    Json root;
    if (!load_hf_sidecar(fs::path(path), nullptr, txt, root)) return {};
    const std::string a = hf_root_arch(root);
    const HfArch * h = a.empty() ? nullptr : hf_arch(a);
    return h ? h->arch : std::string();
}

bool hf_folder_exl3(const std::string & path) {
    std::error_code ec;
    if (!fs::is_directory(path, ec)) return false;
    std::string txt;
    Json root;
    if (!load_hf_sidecar(fs::path(path), nullptr, txt, root)) return false;
    const Json * q = root.get("quantization_config");
    const Json * m = q ? q->get("quant_method") : nullptr;
    return m && m->str == "exl3";
}

}  // namespace tqllm
