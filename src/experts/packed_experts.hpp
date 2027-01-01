#pragma once
// Packed expert file (`TQFNEXP1`): the header, then every expert of every layer as one contiguous block in the decode
// cache's row layout (gate data / gate aux / up data / up aux / down data / down aux), so a MixedExpertCache miss is a
// copy instead of a loader repack. Written from any model's expert payloads (Flash-Next, GLM-5.3-Flash); `TQFNEXPT` is the
// same file with the code parts permuted into the grouped kernels' lane-contiguous tiles (values unchanged).
#include "cpu_pool.hpp"
#include "fnt_slots.hpp"
#include "gguf.hpp"
#include "quant_kernels.cuh"
#include "tq3_expert_cache.hpp"
#include "packed_span.hpp"
#include "../core/platform/std_fds.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace tqllm {

namespace packed_detail {
inline void need(bool ok, const std::string & why) { if (!ok) throw std::runtime_error("packed experts: " + why); }
}  // namespace packed_detail

struct PackedExperts {
    int layers = 0, experts = 0; std::vector<std::array<uint64_t, 6>> sizes; std::vector<uint64_t> base, block;
    const char * map = nullptr; size_t bytes = 0; bool tiled = false;
    int lo = 0, hi = 1 << 30;  // layers held in memory (--split layer: this rank's); `map + base[l]` is valid for these only
    bool has(int layer) const { return layer >= lo && layer < hi && layer < layers; }
    const char * at(int layer, int id) const { return map + base[layer] + uint64_t(id) * block[layer]; }
};

// Maps the whole file read-only; the caller unmaps `map` (as the engines do: they may replace it with a pinned copy).
inline PackedExperts open_packed(const std::string & path) {
    PackedExperts pe;
    const auto close_file = [](FILE * f) { std::fclose(f); };
    const std::unique_ptr<FILE, decltype(close_file)> file(std::fopen(path.c_str(), "rb"), close_file);
    FILE * f = file.get();
    packed_detail::need(f != nullptr, "cannot open " + path);
    packed_detail::need(std::fseek(f, 0, SEEK_END) == 0, "cannot seek " + path);
    const auto size = std::ftell(f);
    packed_detail::need(size >= 16 && std::fseek(f, 0, SEEK_SET) == 0, "invalid packed file size");
    pe.bytes = size_t(size);
    char magic[8];
    int32_t dims[2];
    packed_detail::need(std::fread(magic, 1, 8, f) == 8 &&
                            (std::memcmp(magic, "TQFNEXP1", 8) == 0 || std::memcmp(magic, "TQFNEXPT", 8) == 0) &&
                            std::fread(dims, 4, 2, f) == 2, "not a TQFNEXP1 / TQFNEXPT file");
    pe.tiled = std::memcmp(magic, "TQFNEXPT", 8) == 0;
    pe.layers = dims[0];
    pe.experts = dims[1];
    packed_detail::need(pe.layers > 0 && pe.experts > 0 && size_t(pe.layers) <= (pe.bytes - 16) / 48, "invalid packed dimensions");
    pe.sizes.resize(size_t(pe.layers));
    for (auto & z : pe.sizes) packed_detail::need(std::fread(z.data(), 8, 6, f) == 6, "packed header truncated");
    uint64_t off = 16 + uint64_t(pe.layers) * 48;
    for (int l = 0; l < pe.layers; ++l) {
        uint64_t b = 0;
        for (auto v : pe.sizes[size_t(l)]) {
            packed_detail::need(v <= pe.bytes - off - b, "piece stride outside packed file");
            b += v;
        }
        packed_detail::need(b <= (pe.bytes - off) / uint64_t(pe.experts), "layer stride outside packed file");
        pe.base.push_back(off);
        pe.block.push_back(b);
        off += b * uint64_t(pe.experts);
    }
    packed_detail::need(pe.bytes == off, "packed file size differs from its header");
    const int fd = off_std_fds(::open(path.c_str(), O_RDONLY));
    packed_detail::need(fd >= 0, "cannot open " + path);
    void * m = ::mmap(nullptr, pe.bytes, PROT_READ, MAP_SHARED, fd, 0);
    ::close(fd);
    packed_detail::need(m != MAP_FAILED, "cannot map " + path);
    pe.map = static_cast<const char *>(m);
    return pe;
}

// A packed layer must hold the row layout this device's loader makes (`parts`: the piece sizes of one repack_expert). The layout
// can depend on the card and the version that wrote the file, and a bank would read another one as wrong numbers without an error.
inline void check_packed_layout(const PackedExperts & pe, int layer, const std::array<size_t, 6> & parts) {
    const auto & have = pe.sizes.at(size_t(layer));
    for (size_t k = 0; k < parts.size(); ++k)
        packed_detail::need(have[k] == parts[k], "layer " + std::to_string(layer) + " was written for another card or version (piece " +
                                                     std::to_string(k) + ": " + std::to_string(have[k]) + " bytes, this card's bank needs " +
                                                     std::to_string(parts[k]) + "); write the file again on this machine");
}

namespace packed_detail {

struct ProjectionParts {
    std::vector<char> data;
    std::vector<char> aux;
    const WeightFormat * fmt = nullptr;
};

// Bytes of an X3 expert's bank slot (0: another format). Its slot goes into the bank as stored; load() would build a dense
// matrix with a descriptor, and refuses a padded slot.
inline size_t x3_bank_slot(const ExpertPayload & ep, int rows, int cols) {
    size_t slot = 0;
    return ep.type == GGML_X3 && expert_weight_format(ep.type)->expert_slot_layout(ep.type, rows, cols, ep.bytes.size, slot) ? slot : 0;
}

// Load one expert projection into host buffers and match the format's data/aux pointers.
inline ProjectionParts load_projection_parts(const ExpertPayload & ep, int rows, int cols) {
    const WeightFormat * fmt = expert_weight_format(ep.type);
    need(fmt != nullptr, "missing expert format");
    need(ep.bytes.data != nullptr || ep.bytes.size == 0, "null expert payload");
    if (const size_t slot = x3_bank_slot(ep, rows, cols)) {
        ProjectionParts out;
        out.fmt = fmt;
        out.data.resize(slot);
        Mat m;
        need(fmt->load_into(ep.bytes.data, ep.bytes.size, rows, cols, out.data.data(), slot, nullptr, 0, m), "x3: expert does not fit its slot");
        return out;
    }
    std::vector<std::vector<char>> pieces;
    std::vector<const void *> where;
    pieces.reserve(4);
    Upload keep = [&](const void * data, size_t bytes) {
        if (!bytes) {
            pieces.emplace_back();
        } else {
            need(data != nullptr, "null upload buffer");
            const auto * src = static_cast<const char *>(data);
            pieces.emplace_back(src, src + bytes);
        }
        where.push_back(pieces.back().data());
        return pieces.back().data();
    };
    const auto m = fmt->load(std::vector<char>(ep.bytes.data, ep.bytes.data + ep.bytes.size), rows, cols, keep, nullptr);
    ProjectionParts out;
    out.fmt = m.fmt;
    for (size_t k = 0; k < pieces.size(); ++k) {
        if (m.p && where[k] == m.p) out.data = std::move(pieces[k]);
        else if (m.aux && where[k] == m.aux) out.aux = std::move(pieces[k]);
    }
    need(!out.data.empty(), std::string(fmt->name()) + ": loader produced no row data");
    return out;
}

}  // namespace packed_detail

// Piece byte sizes (gate/up/down data and aux) expected by MixedExpertCache's bank layout probe on this device.
inline std::array<size_t, 6> packed_layer_parts(const std::array<ExpertPayload, 3> & payload, int hidden, int ff) {
    std::array<size_t, 6> parts{};
    for (int p = 0; p < 3; ++p) {
        const auto & ep = payload[size_t(p)];
        if (p == 0 && !ep.bytes.data && ep.bytes.size == 0) continue;  // optional empty gate (2-matrix MoE)
        const int cols = p == 2 ? ff : hidden, rows = p == 2 ? hidden : ff;
        Mat pm{};
        size_t stride = 0, aux_stride = 0;
        packed_detail::need(probe_expert_bank_projection(ep.type, rows, cols, ep.bytes.size,
                                                         /*allow_slot_layout=*/true, /*allow_full_load=*/true,
                                                         pm, stride, aux_stride),
                            "expert bank layout unavailable for projection " + std::to_string(p));
        parts[size_t(2 * p)] = stride;
        parts[size_t(2 * p + 1)] = aux_stride;
    }
    return parts;
}

inline void check_packed_layouts(const PackedExperts & pe, int hidden, int ff, const MixedExpertCache::Source & source) {
    packed_detail::need(pe.layers >= 0 && pe.sizes.size() >= size_t(pe.layers), "invalid pack metadata");
    for (int l = std::max(0, pe.lo); l < std::min(pe.hi, pe.layers); ++l)
        check_packed_layout(pe, l, packed_layer_parts(source(l, 0), hidden, ff));
}

// Each projection's device format (what the grouped kernels see), from one expert's payload
inline std::array<const WeightFormat *, 3> expert_device_formats(const std::array<ExpertPayload, 3> & payload, int hidden, int ff) {
    std::array<const WeightFormat *, 3> f{};
    for (int p = 0; p < 3; ++p) {
        const int cols = p == 2 ? ff : hidden, rows = p == 2 ? hidden : ff;
        if (packed_detail::x3_bank_slot(payload[size_t(p)], rows, cols)) { f[size_t(p)] = expert_weight_format(GGML_X3); continue; }
        std::vector<std::vector<char>> keep_bytes;
        Upload keep = [&](const void * data, size_t bytes) {
            keep_bytes.emplace_back(static_cast<const char *>(data), static_cast<const char *>(data) + bytes);
            return keep_bytes.back().data();
        };
        f[p] = expert_weight_format(payload[p].type)
                   ->load(std::vector<char>(payload[p].bytes.data, payload[p].bytes.data + payload[p].bytes.size), rows, cols, keep, nullptr)
                   .fmt;
    }
    return f;
}
// u4h kernel id of each projection's device format
inline std::array<int, 3> expert_u4h_ids(const std::array<ExpertPayload, 3> & payload, int hidden, int ff) {
    const auto f = expert_device_formats(payload, hidden, ff);
    return {f[0]->u4h_id(), f[1]->u4h_id(), f[2]->u4h_id()};
}

// Code bytes per 32 weights of a format's expert banks in the TQFN_TILED layout (0: kept plain). The grouped expert kernels
// read a bank as tiles whenever their kernel format has a tiled layout and set_tiled_experts is on, so every place that
// tiles a pack or a bank must decide with the same id the kernels run (expert_kernel_id), not u4h_id: the UD types
// IQ2_XXS / IQ2_XS / IQ1_S / Q2_K have no u4h_id but run the grouped kernels as fmt 8..12 (tiled reads).
inline int expert_tile_bpb(const WeightFormat * f) { return f ? tqllm_cuda::tiled_block_bytes(f->expert_kernel_id()) : 0; }

// Expert `id` of a stack with rate groups (GgufRateGroups) as the banks take it: its slot (fnt_slots.hpp), of the size of the
// stack's widest rate, built from its stored bytes `raw`.
inline ExpertPayload rate_group_payload(const GgufTensor & t, int id, GgufBytes raw) {
    const uint32_t type = gguf_expert_type(t, uint64_t(id)), widest = t.rate_groups->parts.front().type;
    const uint32_t bank = fnt_slots_type(type);
    packed_detail::need(bank && bank == fnt_slots_type(widest), "rate groups: no slot for experts of GGUF type " + std::to_string(type));
    const int rows = int(t.ne[1]), cols = int(t.ne[0]);
    auto slot = std::make_shared<const std::vector<char>>(
        fnt_slot(raw.data, raw.size, type, rows, cols, fnt_slot_bytes(rows, cols, gguf_fnt_kb(widest), gguf_fnt_group(widest))));
    return {bank, {slot->data(), slot->size()}, slot};
}

// Slots of the experts' own size for a layer whose three stacks all have rate groups (`at_once`, `block`: SizedSlots). Before the
// layer's first bank. A layer with one plain stack keeps slots of one size.
inline void size_rate_group_slots(MixedExpertCache & cache, int layer, const std::array<const GgufTensor *, 3> & t, int at_once, int block) {
    if (!t[0]->rate_groups || !t[1]->rate_groups || !t[2]->rate_groups) return;
    const size_t experts = t[0]->rate_groups->group.size();
    std::vector<SizedSlots::Size> size(experts);
    for (size_t p = 0; p < 3; ++p) {
        auto k = std::make_shared<std::vector<uint8_t>>(experts);
        for (size_t e = 0; e < experts; ++e) {
            (*k)[e] = uint8_t(gguf_fnt_kb(gguf_expert_type(*t[p], e)));
            size[e][p] = uint32_t(fnt_slot_bytes(int(t[p]->ne[1]), int(t[p]->ne[0]), (*k)[e], gguf_fnt_group(gguf_expert_type(*t[p], e))));
        }
        cache.set_expert_layouts(layer, int(p), std::move(k));
    }
    cache.set_sized_slots(layer, std::make_shared<const SizedSlots>(std::move(size), std::min(at_once, int(experts)), block));
}

// expert_tile_bpb of each projection's device format, from one expert's payload
inline std::array<int, 3> expert_tile_bpbs(const std::array<ExpertPayload, 3> & payload, int hidden, int ff) {
    const auto f = expert_device_formats(payload, hidden, ff);
    return {expert_tile_bpb(f[0]), expert_tile_bpb(f[1]), expert_tile_bpb(f[2])};
}

// What one projection's loaded device format can do, reported by repack_expert: the grouped-kernel id, the widest matvec
// it takes (and the widest a batched verify may take), and whether an expert bank can hold its row layout at all
// (row-sliceable, plain basis, grouped kernel).
struct ExpertFormat {
    int u4h_id = -1;
    int max_matvec_cols = 0;
    int max_batch_cols = 0;
    bool bank_row_layout = false;
};

// One expert in the device layout (data, aux per projection), as the packed file and an MTP prepack store it.
// `tile`: permute the code parts into the grouped kernels' lane-contiguous tiles (TQFNEXPT).
inline std::array<std::vector<char>, 6> repack_expert(const std::array<ExpertPayload, 3> & payload, int hidden, int ff, bool tile,
                                                      std::array<ExpertFormat, 3> * fmt = nullptr) {
    std::array<std::vector<char>, 6> parts;
    for (int p = 0; p < 3; ++p) {
        const int cols = p == 2 ? ff : hidden, rows = p == 2 ? hidden : ff;
        auto part = packed_detail::load_projection_parts(payload[size_t(p)], rows, cols);
        parts[size_t(2 * p)] = std::move(part.data);
        parts[size_t(2 * p + 1)] = std::move(part.aux);
        if (fmt) {
            (*fmt)[p].u4h_id = part.fmt->u4h_id();
            (*fmt)[p].max_matvec_cols = part.fmt->max_matvec_cols();
            (*fmt)[p].max_batch_cols = part.fmt->max_batch_cols();
            (*fmt)[p].bank_row_layout = part.fmt->has_expert_matvec() && part.fmt->basis() == Basis::Plain && part.fmt->row_bytes(cols);
        }
        const int bpb = tile ? expert_tile_bpb(part.fmt) : 0;
        if (bpb && rows % 16 == 0 && (cols / 32) % 4 == 0 && parts[size_t(2 * p)].size() == size_t(rows) * (cols / 32) * bpb) {
            std::vector<char> t(parts[size_t(2 * p)].size());
            tqllm_cuda::tile_expert_rows(parts[size_t(2 * p)].data(), t.data(), rows, cols, bpb);
            parts[size_t(2 * p)] = std::move(t);
        }
    }
    return parts;
}

// Fills a prepack of one layer: `experts` blocks of `block` bytes, the six parts of repack(expert) back to back. An error in
// a worker (a host out of memory) reaches the caller.
inline void fill_expert_prepack(char * pack, size_t block, int experts, int threads,
                                const std::function<std::array<std::vector<char>, 6>(int)> & repack) {
    CpuPool(threads).run(experts, [&](int e) {
        const auto parts = repack(e); size_t off = 0;
        for (const auto & p : parts) {
            packed_detail::need(off + p.size() <= block, "expert prepack: an expert is larger than its block");
            std::memcpy(pack + size_t(e) * block + off, p.data(), p.size()); off += p.size();
        }
    });
}

// Writes the file: `repack(layer, expert)` returns that expert's six parts (the bytes the cache banks hold). Every expert
// of a layer must have the same layout, which the header records once per layer.
inline void write_packed_experts(const std::string & path, int layers, int experts, bool tiled,
                                 const std::function<std::array<std::vector<char>, 6>(int, int)> & repack) {
    packed_detail::need(layers > 0 && experts > 0, "no layers or no experts");
    FILE * f = std::fopen(path.c_str(), "wb");
    packed_detail::need(f != nullptr, "cannot create " + path);
    std::fwrite(tiled ? "TQFNEXPT" : "TQFNEXP1", 1, 8, f);
    const int32_t dims[2] = {layers, experts};
    std::fwrite(dims, 4, 2, f);
    std::vector<std::array<uint64_t, 6>> sizes;
    sizes.resize(size_t(layers));
    for (int l = 0; l < layers; ++l) {
        const auto parts = repack(l, 0);
        for (int k = 0; k < 6; ++k) sizes[size_t(l)][size_t(k)] = parts[size_t(k)].size();
        std::fwrite(sizes[size_t(l)].data(), 8, 6, f);
    }
    for (int l = 0; l < layers; ++l) {
        for (int e = 0; e < experts; ++e) {
            const auto parts = repack(l, e);
            for (int k = 0; k < 6; ++k) {
                packed_detail::need(parts[size_t(k)].size() == sizes[size_t(l)][size_t(k)], "expert layout varies within a layer");
                std::fwrite(parts[size_t(k)].data(), 1, parts[size_t(k)].size(), f);
            }
        }
        std::printf("packed layer %d\n", l);
        std::fflush(stdout);
    }
    packed_detail::need(std::fclose(f) == 0, "write failed: " + path);
}

// Validate slot-based expert projections in an external prepacked snapshot through WeightFormat hooks before cache admission.
inline void validate_slot_pack(const PackedExperts & pack, GgufBytes snapshot, uint64_t start,
                               int hidden, int ff, const MixedExpertCache::Source & source) {
    constexpr const char * names[] = {"gate", "up", "down"};
    packed_detail::need(snapshot.data != nullptr || snapshot.size == 0, "slot pack: null snapshot");
    packed_detail::need(pack.layers >= 0 && pack.experts > 0 &&
                        pack.sizes.size() >= size_t(pack.layers) &&
                        pack.base.size() >= size_t(pack.layers) &&
                        pack.block.size() >= size_t(pack.layers),
                        "slot pack: invalid pack metadata");
    for (int l = std::max(0, pack.lo); l < std::min(pack.hi, pack.layers); ++l) {
        const auto expected = source(l, 0);
        const auto & sizes = pack.sizes[size_t(l)];
        const auto where = "slot pack layer " + std::to_string(l);
        std::array<const WeightFormat *, 3> formats{};
        std::array<size_t, 3> slot_sizes{};
        bool any_slot = false;
        for (int p = 0; p < 3; ++p) {
            const int rows = p == 2 ? hidden : ff, cols = p == 2 ? ff : hidden;
            formats[size_t(p)] = expert_weight_format(expected[size_t(p)].type);
            if (formats[size_t(p)] &&
                formats[size_t(p)]->expert_slot_layout(expected[size_t(p)].type, rows, cols, expected[size_t(p)].bytes.size, slot_sizes[size_t(p)])) {
                any_slot = true;
            }
        }
        if (!any_slot) continue;

        // Verify all six piece sizes against the trusted bank layout before trusting any slot offset.
        uint64_t expected_block = 0;
        std::array<size_t, 3> projection_offsets{};
        for (int p = 0; p < 3; ++p) {
            const int rows = p == 2 ? hidden : ff, cols = p == 2 ? ff : hidden;
            projection_offsets[size_t(p)] = size_t(expected_block);
            size_t exp_stride = 0, exp_aux = 0;
            if (slot_sizes[size_t(p)] > 0) {
                exp_stride = slot_sizes[size_t(p)];
                exp_aux = 0;
            } else {
                packed_detail::need(formats[size_t(p)] != nullptr, where + " " + names[p] + ": missing expert format");
                std::vector<std::vector<char>> keep_bytes;
                Upload keep = [&](const void * data, size_t bytes) {
                    keep_bytes.emplace_back(static_cast<const char *>(data), static_cast<const char *>(data) + bytes);
                    return keep_bytes.back().data();
                };
                const auto & ep = expected[size_t(p)];
                packed_detail::need(ep.bytes.data != nullptr || ep.bytes.size == 0, where + " " + names[p] + ": null expert payload");
                const auto m = formats[size_t(p)]->load(
                    std::vector<char>(ep.bytes.data, ep.bytes.data + ep.bytes.size), rows, cols, keep, nullptr);
                packed_detail::need(m.fmt && m.fmt->basis() == Basis::Plain && m.fmt->row_bytes(cols),
                                    where + " " + names[p] + ": native grouped row layout unavailable");
                exp_stride = m.fmt->row_bytes(cols) * size_t(rows);
                exp_aux = m.fmt->aux_row_bytes(cols) * size_t(rows);
            }
            packed_detail::need(sizes[size_t(2 * p)] == exp_stride && sizes[size_t(2 * p + 1)] == exp_aux,
                                where + " " + names[p] + ": projection stride differs from bank layout");
            expected_block += uint64_t(exp_stride) + uint64_t(exp_aux);
        }
        packed_detail::need(pack.block[size_t(l)] == expected_block, where + ": layer block size differs from sum of pieces");
        packed_detail::need(pack.base[size_t(l)] >= start, where + ": layer precedes copied pack");
        const uint64_t base = pack.base[size_t(l)] - start;
        packed_detail::need(base <= snapshot.size && pack.block[size_t(l)] <= (snapshot.size - base) / uint64_t(pack.experts),
                            where + ": layer outside copied pack");

        for (int p = 0; p < 3; ++p) {
            const size_t slot = slot_sizes[size_t(p)];
            if (!slot) continue;
            const int rows = p == 2 ? hidden : ff, cols = p == 2 ? ff : hidden;
            const size_t projection_offset = projection_offsets[size_t(p)];
            packed_detail::need(projection_offset % 64 == 0 && pack.block[size_t(l)] % 64 == 0,
                                where + " " + names[p] + ": invalid projection stride/alignment");
            for (int e = 0; e < pack.experts; ++e) {
                const size_t offset = size_t(base + uint64_t(e) * pack.block[size_t(l)] + projection_offset);
                try {
                    formats[size_t(p)]->validate_expert_slot(snapshot.data + offset, slot, rows, cols);
                } catch (const std::exception & err) {
                    throw std::runtime_error(where + " expert " + std::to_string(e) + " " + names[p] + ": " + err.what());
                }
            }
        }
    }
}

}  // namespace tqllm
