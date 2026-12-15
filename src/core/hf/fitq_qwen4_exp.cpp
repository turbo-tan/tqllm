#include "hf_arch.hpp"

#include "fitq_bits.hpp"
#include "fitq_codec.hpp"
#include "fitq_mat.hpp"
#include "platform/os_file.hpp"

#include <algorithm>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstring>
#include <exception>
#include <limits>
#include <mutex>
#include <optional>
#include <thread>

namespace tqllm {
namespace {

using fitq::Bytes;
using fitq::File;
using fitq::Record;

[[noreturn]] void bad(const std::string & name, const char * why) {
    throw std::runtime_error("fitq: " + name + ": " + why);
}

// FITQ keeps the checkpoint's zero-centred RMSNorm weights; the engine takes gamma.
float norm_gamma(float w) { return 1.f + w; }

uint32_t u32(size_t n, const std::string & name) {
    if (n > std::numeric_limits<uint32_t>::max()) bad(name, "matrix exceeds FITQ payload limits");
    return uint32_t(n);
}

size_t dimension(const Json & cfg, const char * key, std::optional<size_t> fallback = std::nullopt) {
    const Json * v = cfg.get(key);
    if (!v) {
        if (fallback) return *fallback;
        bad(key, "missing config dimension");
    }
    if (v->kind != Json::Number || !(v->num >= 1 && v->num <= std::numeric_limits<int>::max()) || v->num != std::trunc(v->num))
        bad(key, "expected a positive integral config dimension");
    return size_t(v->num);
}

size_t dimension(const HfFolder & h, const char * key) { return dimension(h.config(), key); }

size_t dim_mul(size_t a, size_t b, const char * key) {
    if (b && a > std::numeric_limits<size_t>::max() / b) bad(key, "config dimension overflow");
    return a * b;
}

std::string u8_path(const std::filesystem::path & p) {
    const auto u8 = p.u8string();
    return std::string(reinterpret_cast<const char *>(u8.data()), u8.size());
}

struct Source {
    std::filesystem::path path;
    os::MappedFile map;
    explicit Source(const File & file) : path(file.path()), map(u8_path(path)) {}

    Bytes range(uint64_t offset, size_t size) const {
        if (offset > map.size() || size > map.size() - offset) bad(map.path(), "stored range exceeds the file");
        return {reinterpret_cast<const uint8_t *>(map.data()) + offset, size};
    }

    Record row_table(const Record & r, bool advise) const {
        Record table = r;
        for (auto & [_, p] : table.parts) {
            p = fitq::Part(path, p.offset(), range(p.offset(), p.size()));
            if (advise) map.advise_random(p.offset(), p.size());
        }
        return table;
    }
};

struct Matrix {
    FitqMat hdr;
    // These views refer to the builders' shared Source, not to the temporary File.
    Bytes signs, scales, out_signs, streams;
    size_t first_row = 0;

    size_t size() const { return sizeof hdr + signs.size() + scales.size() + hdr.out_sign_bytes + streams.size(); }

    std::vector<char> build() const {
        static_assert(std::endian::native == std::endian::little);
        std::vector<char> out(hdr.slot_bytes ? hdr.slot_bytes : size());
        std::memcpy(out.data(), &hdr, sizeof hdr);
        char * dest = out.data() + sizeof hdr;
        auto copy = [&](Bytes part) {
            if (!part.empty()) std::memcpy(dest, part.data(), part.size());
            dest += part.size();
        };
        copy(signs);
        copy(scales);
        if (!out_signs.empty()) {
            if (first_row % 32 == 0 && hdr.rows % 32 == 0) {
                copy(out_signs.subspan(first_row / 8, hdr.out_sign_bytes));
            } else {
                for (size_t r = 0; r < hdr.rows; ++r) {
                    const size_t src = first_row + r;
                    dest[r / 8] |= char(((out_signs[src / 8] >> (src % 8)) & 1u) << (r % 8));
                }
                dest += hdr.out_sign_bytes;
            }
        }
        copy(streams);
        return out;
    }
};

uint8_t matrix_code(const Record & r) {
    constexpr std::string_view codes[] = {"t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6"};
    if (r.kind == "plain8") return 7;
    if (r.kind == "packed") {
        for (uint8_t i = 0; i < std::size(codes); ++i) if (r.code == codes[i]) return i;
    }
    bad(r.name, "expected a packed or plain8 matrix");
}

struct GatherTable {
    struct Shard {
        Record rec;
        uint64_t scale_off = 0, payload_off = 0;
        size_t stride = 0;
    };
    std::shared_ptr<const Source> source;
    std::vector<Shard> shards;
    std::vector<uint64_t> starts;
};

class FitqView {
public:
    FitqView(const File & file, GgufFile & out) : file_(file), source_(std::make_shared<Source>(file)), out_(out) {}

    void map(const HfFolder & h);
    void map_vision(const HfFolder & h);

private:
    const File & file_;
    std::shared_ptr<const Source> source_;
    GgufFile & out_;

    bool has(const std::string & name) const { return file_.records().contains(name); }
    const Record & at(const std::string & name) const { return file_.record(name); }
    void expect_shape(const std::string & name, std::initializer_list<size_t> expected) const {
        if (!std::ranges::equal(at(name).shape, expected)) bad(name, "tensor shape differs from config");
    }
    Bytes part(const Record & r, const char * key) const {
        const auto it = r.parts.find(key);
        return it == r.parts.end() ? Bytes{} : source_->range(it->second.offset(), it->second.size());
    }
    Matrix matrix(const Record & r, size_t row0, size_t rows) const;
    GgufTensor weight(const std::string & name, size_t row0 = 0, size_t rows = 0) const;
    GgufTensor values(const std::string & name, uint32_t type, float (*transform)(float) = nullptr,
                      bool conv = false, bool flatten = false) const;
    GgufTensor vision_f32(const std::string & name, std::initializer_list<size_t> expected) const;
    GgufTensor bank(std::vector<Matrix> slices, const std::string & name) const;
    GgufTensor gather(const std::vector<const Record *> & records, bool positioned) const;
    void block(const HfFolder & h, const std::string & src, const std::string & dest, bool attention, bool mtp);
    void ple(const HfFolder & h, const std::string & src, const std::string & dest);
};

Matrix FitqView::matrix(const Record & r, size_t row0, size_t rows) const {
    Matrix m;
    m.hdr.code = matrix_code(r);
    const size_t full_rows = r.shape[0], cols = r.shape[1];
    if (!rows || row0 > full_rows || rows > full_rows - row0 ||
        row0 % r.rot_out || rows % r.rot_out || (r.kind == "packed" && (row0 % 16 || rows % 16)))
        bad(r.name, "matrix row range splits a tile or output rotation block");
    m.hdr.rows = u32(rows, r.name);
    m.hdr.cols = u32(cols, r.name);
    m.hdr.rot_in_log2 = uint8_t(std::countr_zero(r.rot_in));
    m.hdr.rot_out_log2 = uint8_t(std::countr_zero(r.rot_out));
    m.hdr.unit = r.unit;
    m.hdr.centre = r.centre;
    if (r.sign_in) m.signs = part(at(*r.sign_in), "bits");
    m.scales = part(r, "s_row").subspan(row0 * 2, rows * 2);
    m.out_signs = part(r, "out_signs");
    m.hdr.flags = uint8_t((m.out_signs.empty() ? 0 : 1) | (m.signs.empty() ? 0 : 2));
    m.hdr.sign_bytes = u32(m.signs.size(), r.name);
    m.hdr.row_scale_bytes = u32(m.scales.size(), r.name);
    m.hdr.out_sign_bytes = m.out_signs.empty() ? 0 : u32(fitq::detail::sign_bytes(rows), r.name);
    const bool packed = r.kind == "packed";
    const size_t tile_rows = packed ? 16 : 1;
    const Bytes stream = part(r, packed ? "streams" : "u8");
    const size_t stride = stream.size() / (full_rows / tile_rows);
    m.streams = stream.subspan(row0 / tile_rows * stride, rows / tile_rows * stride);
    m.hdr.stream_bytes = u32(m.streams.size(), r.name);
    m.first_row = row0;
    return m;
}

// A FITQ matrix decoded on the host to its original basis when the tensor is read, as F32 or BF16 (round to nearest
// even): for consumers that want plain values (the MTP router, #223) and for matrices wider than the A8 kernels take.
constexpr size_t kFitqA8MaxCols = size_t(1) << kFitqMaxRotInLog2;
GgufTensor host_decoded(const Matrix & m, size_t rows, size_t cols, uint32_t type, std::shared_ptr<const void> keep) {
    GgufTensor t;
    t.type = type;
    t.ne = {cols, rows};
    t.bytes = rows * cols * (type == GGML_F32 ? 4 : 2);
    t.make = [m, rows, cols, type, keep] {
        const std::vector<char> raw = m.build();
        std::vector<float> f(rows * cols);
        fitq::decode_mat_original(m.hdr.code, raw, int64_t(rows), int64_t(cols), f.data());
        std::vector<char> out(rows * cols * (type == GGML_F32 ? 4 : 2));
        if (type == GGML_F32) { std::memcpy(out.data(), f.data(), out.size()); return out; }
        for (size_t i = 0; i < f.size(); ++i) {
            uint32_t b; std::memcpy(&b, &f[i], 4);
            const uint16_t h = std::isnan(f[i]) ? uint16_t(0x7fc0) : uint16_t((b + 0x7fffu + ((b >> 16) & 1u)) >> 16);
            std::memcpy(out.data() + 2 * i, &h, 2);
        }
        return out;
    };
    return t;
}

GgufTensor FitqView::weight(const std::string & name, size_t row0, size_t rows) const {
    const Record & r = at(name);
    if (r.shape.size() != 2) bad(name, "expected a 2-D weight");
    const size_t full_rows = r.shape[0], cols = r.shape[1];
    if (row0 >= full_rows || rows > full_rows - row0) bad(name, "weight row range out of bounds");
    if (!rows) rows = full_rows - row0;
    GgufTensor t;
    t.ne = {cols, rows};
    if (r.kind == "exact") {
        if (r.dtype != "BF16" && r.dtype != "F32") bad(name, "expected BF16 or F32");
        const auto & p = r.parts.at("data");
        const size_t stride = p.size() / full_rows;
        t.type = r.dtype == "BF16" ? GGML_BF16 : GGML_F32;
        t.file = u8_path(p.path());
        t.offset = p.offset() + row0 * stride;
        t.bytes = rows * stride;
    } else if (cols > kFitqA8MaxCols) {  // wider than the A8 kernels (Flash-Next 125B HC down-mixers, 4 x 2560): BF16 (#223)
        return host_decoded(matrix(r, row0, rows), rows, cols, GGML_BF16, source_);
    } else {
        const Matrix m = matrix(r, row0, rows);
        t.type = GGML_FITQ_T2 + m.hdr.code;
        t.bytes = m.size();
        t.make = [m, source = source_] { (void)source; return m.build(); };
    }
    return t;
}

GgufTensor FitqView::values(const std::string & name, uint32_t type, float (*transform)(float), bool conv, bool flatten) const {
    const Record & r = at(name);
    // A quantized 2-D matrix asked for as F32 values (the MTP router: plain8 in community FITQ files, #223) is decoded on
    // the host to its original basis, once, when the tensor is read.
    if ((r.kind == "plain8" || r.kind == "packed") && type == GGML_F32 && !transform && !conv && !flatten && r.shape.size() == 2)
        return host_decoded(matrix(r, 0, r.shape[0]), r.shape[0], r.shape[1], GGML_F32, source_);
    if (r.kind != "exact" || (r.dtype != "BF16" && r.dtype != "F16" && r.dtype != "F32"))
        bad(name, "expected exact BF16, F16, or F32 values");
    std::vector<uint64_t> shape(r.shape.begin(), r.shape.end());
    if (conv) {
        if (shape.size() != 3 || shape[1] != 1) bad(name, "expected a depthwise convolution");
        shape.erase(shape.begin() + 1);
    } else if (flatten) {
        if (shape.size() != 2 || shape[0] != 1) bad(name, "expected a one-row matrix");
        shape.erase(shape.begin());
    } else if (shape.size() != 1 && type != GGML_F32) {
        bad(name, "unexpected value rank");
    }
    const auto & p = r.parts.at("data");
    const bool same_type = (r.dtype == "F32" && type == GGML_F32) || (r.dtype == "BF16" && type == GGML_BF16) ||
                           (r.dtype == "F16" && type == GGML_F16);
    if (!transform && same_type) {
        GgufTensor t;
        t.type = type;
        t.ne.assign(shape.rbegin(), shape.rend());
        t.file = u8_path(p.path());
        t.offset = p.offset();
        t.bytes = p.size();
        return t;
    }
    const SafeTensor range{u8_path(p.path()), r.dtype, {r.shape.begin(), r.shape.end()}, p.offset(), p.size()};
    return hf_tensor_values(range, name, type, std::move(shape), transform);
}

GgufTensor FitqView::bank(std::vector<Matrix> slices, const std::string & name) const {
    if (slices.empty()) bad(name, "missing expert slices");
    const auto & shape = slices.front().hdr;
    size_t slot = 0;
    for (const auto & m : slices) {
        if (m.hdr.rows != shape.rows || m.hdr.cols != shape.cols) bad(name, "expert shapes differ");
        slot = std::max(slot, size_t(fitq_stream_offset(m.hdr, true)) + m.streams.size());
    }
    // Uniform, aligned slots allow each device header and stream to be read independently.
    slot = (slot + 63) & ~size_t(63);
    for (auto & m : slices) m.hdr.slot_bytes = u32(slot, name);
    GgufTensor t;
    t.type = GGML_FITQ_EXPS;
    t.ne = {shape.cols, shape.rows, slices.size()};
    t.bytes = uint64_t(slot) * slices.size();
    std::vector<std::pair<size_t, size_t>> ranges;
    for (const auto & m : slices)
        ranges.emplace_back(m.streams.data() - reinterpret_cast<const uint8_t *>(source_->map.data()), m.streams.size());
    t.release = [source = source_, ranges = std::move(ranges)] {
        for (const auto & [offset, bytes] : ranges) source->map.drop(offset, bytes);
    };
    t.make_slice = [slices = std::move(slices), source = source_, name](uint64_t e) {
        (void)source;
        if (e >= slices.size()) bad(name, "expert index out of range");
        return slices[e].build();
    };
    t.make = [name]() -> std::vector<char> { bad(name, "read the expert bank by slice"); };
    return t;
}

GgufTensor FitqView::gather(const std::vector<const Record *> & records, bool positioned) const {
    if (records.empty()) bad("row table", "missing shards");
    const std::string & kind = records.front()->kind;
    const std::string & dtype = records.front()->dtype;
    uint32_t type = 0;
    if (kind == "int8row") type = GGML_FITQ_INT8ROW;
    else if (kind == "packedrow") type = GGML_FITQ_PACKEDROW;
    else if (kind == "exact" && dtype == "BF16") type = GGML_BF16;
    else if (kind == "exact" && dtype == "F16") type = GGML_F16;
    else if (kind == "exact" && dtype == "F32") type = GGML_F32;
    else bad(records.front()->name, "unsupported row table kind or dtype");

    auto table = std::make_shared<GatherTable>();
    table->source = source_;
    uint64_t rows = 0, cols = 0;
    GgufTensor t;
    t.type = type;
    for (const auto * r : records) {
        if (r->shape.size() != 2 || !r->shape[0] || !r->shape[1] || r->kind != kind ||
            (kind == "exact" && r->dtype != dtype) || (cols && cols != r->shape[1]))
            bad(r->name, "inconsistent row table kind or width");
        cols = r->shape[1];
        table->starts.push_back(rows);
        rows += r->shape[0];
        GatherTable::Shard shard{source_->row_table(*r, !positioned)};
        const auto & payload = shard.rec.parts.at(kind == "exact" ? "data" : kind == "packedrow" ? "streams" : "u8");
        shard.payload_off = payload.offset();
        shard.stride = payload.size() / shard.rec.shape[0];
        if (kind != "exact") shard.scale_off = shard.rec.parts.at("scale").offset();
        table->shards.push_back(std::move(shard));
        for (const auto & [_, p] : r->parts) t.bytes += p.size();
    }
    t.ne = {cols, rows};
    const auto reader = positioned ? std::make_shared<os::ReadFile>(u8_path(source_->path)) : nullptr;
    if (reader) {
        if (!reader->ok()) bad(u8_path(source_->path), "cannot open row table for positioned reads");
        reader->advise_random();
    }
    t.gather = [table, reader, kind, cols, rows](const std::vector<uint64_t> & want, float * out) {
        auto run_range = [&](size_t begin, size_t end) {
            std::vector<uint8_t> buf;
            for (size_t i = begin; i < end; ++i) {
                const auto row = want[i];
                if (row >= rows) bad("row table", "row out of range");
                const auto k = size_t(std::upper_bound(table->starts.begin(), table->starts.end(), row) - table->starts.begin() - 1);
                const auto & shard = table->shards[k];
                const auto local = row - table->starts[k];
                const std::span<float> output(out + i * cols, size_t(cols));
                if (!reader) {
                    if (kind == "exact") {
                        fitq::decode_exact_row(shard.rec, shard.rec.part("data").subspan(local * shard.stride, shard.stride), output);
                    } else {
                        fitq::decode_row(shard.rec, local, output);
                    }
                    continue;
                }
                buf.resize(shard.stride);
                if (kind == "exact") {
                    if (reader->read_at(buf.data(), shard.stride, shard.payload_off + local * shard.stride) != int64_t(shard.stride))
                        bad(shard.rec.name, "short read of exact row");
                    fitq::decode_exact_row(shard.rec, buf, output);
                    continue;
                }
                uint8_t scale[2];
                if (reader->read_at(scale, sizeof scale, shard.scale_off + local * sizeof scale) != sizeof scale)
                    bad(shard.rec.name, "short read of row table scale");
                if (reader->read_at(buf.data(), shard.stride, shard.payload_off + local * shard.stride) != int64_t(shard.stride))
                    bad(shard.rec.name, "short read of row table payload");
                if (kind == "packedrow") fitq::decode_packed_row(shard.rec, scale, buf, output);
                else fitq::decode_int8_row(shard.rec, scale, buf, output);
            }
        };
        const size_t n = want.size();
        const unsigned hw = std::thread::hardware_concurrency();
        const size_t nthreads = n >= 256 ? std::min<size_t>(8, std::max<size_t>(1, hw ? hw / 2 : 4)) : 1;
        if (nthreads <= 1) {
            run_range(0, n);
            return;
        }
        std::exception_ptr err;
        std::mutex err_mu;
        struct AutoJoin {
            std::vector<std::thread> threads;
            ~AutoJoin() { for (auto & w : threads) if (w.joinable()) w.join(); }
        } workers;
        workers.threads.reserve(nthreads - 1);
        for (size_t t_idx = 0; t_idx < nthreads; ++t_idx) {
            const size_t b = (n * t_idx) / nthreads;
            const size_t e = (n * (t_idx + 1)) / nthreads;
            auto work = [&, b, e] {
                try {
                    run_range(b, e);
                } catch (...) {
                    std::lock_guard<std::mutex> lk(err_mu);
                    if (!err) err = std::current_exception();
                }
            };
            if (t_idx + 1 == nthreads) work();
            else workers.threads.emplace_back(std::move(work));
        }
        for (auto & w : workers.threads) w.join();
        if (err) std::rethrow_exception(err);
    };
    t.make = []() -> std::vector<char> { bad("row table", "read the table with gather_rows"); };
    return t;
}

void FitqView::block(const HfFolder & h, const std::string & s, const std::string & d, bool attention, bool mtp) {
    auto & t = out_.tensors;
    const size_t hidden = dimension(h, "hidden_size");
    const size_t hc = dimension(h, "hc_count");
    const size_t hc_lr = dimension(h, "hc_lowrank");
    const size_t width = dim_mul(hc, hidden, "hc_count");
    auto w = [&](const std::string & to, const std::string & from, std::initializer_list<size_t> shape) {
        const std::string name = s + from + ".weight";
        expect_shape(name, shape);
        t[d + to] = weight(name);
    };
    auto v = [&](const std::string & to, const std::string & from, std::initializer_list<size_t> shape,
                 float (*transform)(float) = norm_gamma) {
        const std::string name = s + from + ".weight";
        expect_shape(name, shape);
        t[d + to] = values(name, GGML_F32, transform);
    };
    for (const std::string part : {"attn", "mlp"}) {
        const std::string src = part + "_hyper_connection.", dest = part == "attn" ? "hc_attn_" : "hc_ffn_";
        w(dest + "down.weight", src + "input_mix_weight_down", {hc_lr, width});
        w(dest + "up.weight", src + "input_mix_weight_up", {width, hc_lr});
        w(dest + "inject.weight", src + "block_inject_weight", {hc, width});
        v(dest + "norm.weight", src + "hc_norm", {width});
    }
    if (attention) {
        const size_t ah = dimension(h, "num_attention_heads");
        const size_t akv = dimension(h, "num_key_value_heads");
        const size_t hd = dimension(h, "head_dim");
        const size_t q_dim = dim_mul(ah, hd, "num_attention_heads");
        const size_t kv_dim = dim_mul(akv, hd, "num_key_value_heads");
        w("attn_q.weight", "self_attn.q_proj", {dim_mul(2, q_dim, "num_attention_heads"), hidden});
        w("attn_k.weight", "self_attn.k_proj", {kv_dim, hidden});
        w("attn_v.weight", "self_attn.v_proj", {kv_dim, hidden});
        w("attn_output.weight", "self_attn.o_proj", {hidden, q_dim});
        v("attn_q_norm.weight", "self_attn.q_norm", {hd});
        v("attn_k_norm.weight", "self_attn.k_norm", {hd});
        const auto qk = s + "self_attn.indexer.index_qk_proj.weight";
        const auto ik = dimension(h, "indexer_head_dim");
        const auto heads = dimension(h, "indexer_n_heads");
        expect_shape(qk, {dim_mul(heads + 1, ik, "indexer_n_heads"), hidden});
        const auto iq = dim_mul(heads, ik, "indexer_n_heads");
        t[d + "indexer.q_proj.weight"] = weight(qk, 0, iq);
        t[d + "indexer.k_proj.weight"] = weight(qk, iq, ik);
        v("indexer.q_norm.weight", "self_attn.indexer.q_layernorm", {ik});
        v("indexer.k_norm.weight", "self_attn.indexer.k_layernorm", {ik});
    } else {
        const size_t kh = dimension(h, "linear_num_key_heads");
        const size_t vh = dimension(h, "linear_num_value_heads");
        const size_t kd = dimension(h, "linear_key_head_dim");
        const size_t vd = dimension(h, "linear_value_head_dim");
        const size_t conv_k = dimension(h, "linear_conv_kernel_dim");
        if (kd != vd || vh % kh != 0) bad(s + "linear_attn", "unsupported GDN head layout");
        const size_t v_dim = dim_mul(vh, vd, "linear_num_value_heads");
        const size_t channels = dim_mul(2 * kh + vh, vd, "linear_num_value_heads");
        // Keep the checkpoint's grouped value heads. GDN selects the matching
        // key head at runtime, leaving the FITQ rotations in file order.
        w("attn_qkv.weight", "linear_attn.in_proj_qkv", {channels, hidden});
        w("attn_gate.weight", "linear_attn.in_proj_z", {v_dim, hidden});
        w("ssm_alpha.weight", "linear_attn.in_proj_a", {vh, hidden});
        w("ssm_beta.weight", "linear_attn.in_proj_b", {vh, hidden});
        w("ssm_out.weight", "linear_attn.out_proj", {hidden, v_dim});
        expect_shape(s + "linear_attn.A_log", {vh});
        expect_shape(s + "linear_attn.dt_bias", {vh});
        expect_shape(s + "linear_attn.conv1d.weight", {channels, 1, conv_k});
        t[d + "ssm_a"] = values(s + "linear_attn.A_log", GGML_F32, [](float x) { return -std::exp(x); });
        t[d + "ssm_dt.bias"] = values(s + "linear_attn.dt_bias", GGML_F32);
        t[d + "ssm_conv1d.weight"] = values(s + "linear_attn.conv1d.weight", GGML_F32, nullptr, true);
        v("ssm_norm.weight", "linear_attn.norm", {vd}, nullptr);  // gated RMSNorm already stores gamma
    }
    const size_t count = dimension(h, "num_experts"), ff = dimension(h, "moe_intermediate_size");
    const size_t sh_ff = dimension(h, "shared_expert_intermediate_size");
    const uint32_t router = mtp ? GGML_F32 : GGML_BF16;
    expect_shape(s + "mlp.gate.weight", {count, hidden});
    expect_shape(s + "mlp.shared_expert_gate.weight", {1, hidden});
    t[d + "ffn_gate_inp.weight"] = mtp ? values(s + "mlp.gate.weight", router) : weight(s + "mlp.gate.weight");
    t[d + "ffn_gate_inp_shexp.weight"] = values(s + "mlp.shared_expert_gate.weight", router, nullptr, false, true);
    w("ffn_gate_shexp.weight", "mlp.shared_expert.gate_proj", {sh_ff, hidden});
    w("ffn_up_shexp.weight", "mlp.shared_expert.up_proj", {sh_ff, hidden});
    w("ffn_down_shexp.weight", "mlp.shared_expert.down_proj", {hidden, sh_ff});

    std::vector<Matrix> gate, up, down;
    for (size_t e = 0; e < count; ++e) {
        const auto p = s + file_.names().at("experts") + "." + std::to_string(e) + ".";
        const auto & gu = at(p + "gate_up"), & dw = at(p + "down");
        if (gu.shape != std::vector<size_t>{2 * ff, hidden} || dw.shape != std::vector<size_t>{hidden, ff})
            bad(p, "wrong routed expert shape");
        gate.push_back(matrix(gu, 0, ff));
        up.push_back(matrix(gu, ff, ff));
        down.push_back(matrix(dw, 0, hidden));
    }
    // The source gate_up record gives both halves the same input rotation.
    // Publish it once per layer only when every routed expert shares it.
    const auto & first = gate.front();
    if (first.hdr.rot_in_log2 > 0 && std::all_of(gate.begin(), gate.end(), [&](const Matrix & m) {
            return m.hdr.rot_in_log2 == first.hdr.rot_in_log2 && std::ranges::equal(m.signs, first.signs);
        })) {
        GgufValue & sign = out_.kv["tqllm.a8." + d + "gate_input"];
        sign.num = first.hdr.rot_in_log2;
        FitqSlot hdr{};
        hdr.cols = first.hdr.cols;
        hdr.rot_in_log2 = first.hdr.rot_in_log2;
        hdr.sign_bytes = u32(first.signs.size(), d + "gate_input");
        sign.str.resize(sizeof hdr + hdr.sign_bytes);
        std::memcpy(sign.str.data(), &hdr, sizeof hdr);
        if (!first.signs.empty())
            std::memcpy(sign.str.data() + sizeof hdr, first.signs.data(), first.signs.size());
    }
    for (auto [proj, slices] : {std::pair{"gate", &gate}, {"up", &up}, {"down", &down}}) {
        const std::string name = d + "ffn_" + proj + "_exps.weight";
        t[name] = bank(std::move(*slices), name);
    }
}

void FitqView::ple(const HfFolder & h, const std::string & s, const std::string & d) {
    auto & t = out_.tensors;
    const size_t hidden = dimension(h, "hidden_size");
    const size_t hc = dimension(h, "hc_count");
    const size_t width = dim_mul(hc, hidden, "hc_count");
    const size_t ple_k = dimension(h, "ple_conv_kernel_size");
    expect_shape(s + "conv1d.weight", {width, 1, ple_k});
    expect_shape(s + "key_proj.weight", {width, hidden});
    expect_shape(s + "value_proj.weight", {hidden, hidden});
    t[d + "ple_conv1d.weight"] = values(s + "conv1d.weight", GGML_F16, nullptr, true);
    t[d + "ple_key.weight"] = weight(s + "key_proj.weight");
    t[d + "ple_value.weight"] = weight(s + "value_proj.weight");
    for (const std::string n : {"conv", "key", "query"}) {
        expect_shape(s + "norm_" + n + ".weight", {width});
        t[d + "ple_norm_" + n + ".weight"] = values(s + "norm_" + n + ".weight", GGML_F32, norm_gamma);
    }

    const auto p = s + "ple_embedding.";
    const auto & records = file_.records();
    std::map<size_t, const Record *> indexed;
    for (const char * form : {"ngram_embedding.shard_", "ngram_embedding.shards."}) {
        const auto prefix = p + form;
        for (auto it = records.lower_bound(prefix); it != records.end() && it->first.starts_with(prefix); ++it) {
            std::string_view suffix(it->first);
            suffix.remove_prefix(prefix.size());
            size_t index = 0;
            const auto [end, ec] = std::from_chars(suffix.data(), suffix.data() + suffix.size(), index);
            if (ec != std::errc{} || std::string_view(end, suffix.data() + suffix.size()) != ".weight" ||
                !indexed.emplace(index, &it->second).second)
                bad(it->first, "invalid or duplicate n-gram shard");
        }
    }
    std::vector<const Record *> shards;
    for (auto [index, record] : indexed) {
        if (index != shards.size()) bad(record->name, "non-contiguous n-gram shards");
        shards.push_back(record);
    }
    if (const auto * count = h.config().get("split_ngram_parts"); count && count->num != double(shards.size()))
        bad(p, "n-gram shard count differs from config");
    auto table = gather(shards, true);
    out_.kv["qwen4exp.embedding_length_per_layer_input"].num = double(table.ne[0]);
    t["per_layer_token_embd.weight"] = std::move(table);
    for (const auto & [from, to] : {std::pair{"layer_multipliers", "layer_multipliers"},
                                {"ngram_heads_offsets", "head_offsets"}, {"ngram_heads_vocab_sizes", "head_vocab_sizes"}}) {
        const auto & r = at(p + from);
        if (r.kind != "exact" || r.dtype != "I64" || r.shape.size() != 1) bad(r.name, "expected an I64 vector");
        const auto data = r.part("data");
        auto & arr = out_.kv[std::string("qwen4exp.ple.") + to].arr;
        for (size_t i = 0; i < r.shape[0]; ++i)
            arr.push_back(double(std::bit_cast<int64_t>(fitq::detail::load_le<uint64_t>(data.data() + 8 * i))));
    }
}

void FitqView::map(const HfFolder & h) {
    const auto * arch = hf_arch(h.architecture());
    if (!arch || std::string_view(arch->arch) != "qwen4exp") bad(h.architecture(), "no FITQ tensor map for this architecture");
    out_.kv["general.architecture"].str = arch->arch;
    const size_t hidden = dimension(h, "hidden_size");
    const size_t hc = dimension(h, "hc_count");
    const size_t hc_lr = dimension(h, "hc_lowrank");
    const size_t width = dim_mul(hc, hidden, "hc_count");
    const auto & names = file_.names();
    const auto & embedding = at(names.at("embedding"));
    if (embedding.shape.size() != 2 || embedding.shape[1] != hidden)
        bad(embedding.name, "embedding width differs from hidden_size");
    const uint64_t vocab = h.config().get("vocab_size") ? dimension(h, "vocab_size") : embedding.shape[0];
    if (vocab > embedding.shape[0]) bad(embedding.name, "vocabulary exceeds embedding rows");
    const auto & head_rec = at(names.at("head"));
    if (head_rec.shape.size() != 2 || head_rec.shape[1] != hidden || head_rec.shape[0] < vocab)
        bad(head_rec.name, "head shape differs from config");
    auto & t = out_.tensors;
    t["token_embd.weight"] = gather({&embedding}, false);
    t["output.weight"] = weight(names.at("head"));
    const std::string & prefix = names.at("layers");
    if (!prefix.ends_with("layers.")) bad(prefix, "expected a layers prefix");
    auto hc_mixer = [&](const std::string & s, const std::string & dst) {
        expect_shape(s + "input_mix_weight_down.weight", {hc_lr, width});
        expect_shape(s + "input_mix_weight_up.weight", {width, hc_lr});
        expect_shape(s + "hc_norm.weight", {width});
        t[dst + "_down.weight"] = weight(s + "input_mix_weight_down.weight");
        t[dst + "_up.weight"] = weight(s + "input_mix_weight_up.weight");
        t[dst + "_norm.weight"] = values(s + "hc_norm.weight", GGML_F32, norm_gamma);
    };
    const std::string head = prefix.substr(0, prefix.size() - 7) + "hyper_connection_mixer.";
    hc_mixer(head, "output_hc");

    const int layers = int(dimension(h, "num_hidden_layers"));
    if (size_t(layers) > file_.records().size()) bad(prefix, "trunk layer count exceeds available records");
    auto src = [&](int l) { return prefix + std::to_string(l) + "."; };
    auto dest = [](int l) { return "blk." + std::to_string(l) + "."; };
    std::vector<double> ple_layers;
    for (int l = 0; l < layers; ++l) if (has(src(l) + "ple.key_proj.weight")) ple_layers.push_back(l);
    if (ple_layers.size() > 1) bad(prefix, "only one PLE layer is supported");
    const auto full = qwen4_exp_metadata(h, out_, ple_layers);
    out_.kv["qwen4exp.gdn_grouped_heads"].num = 1;
    for (int l = 0; l < layers; ++l) block(h, src(l), dest(l), full[size_t(l)], false);
    if (!ple_layers.empty()) {
        const int l = int(ple_layers.front());
        ple(h, src(l) + "ple.", dest(l));
    }
    h.tokenizer(out_, h.architecture() == "Qwen4MoeForConditionalGeneration" ? "qwen4" : "qwen35", vocab, &file_);

    const std::string mtp = has("language_model.mtp.fc_hidden.weight") ? "language_model.mtp." : "mtp.";
    if (has(mtp + "fc_hidden.weight")) {
        const auto d = dest(layers);
        block(h, mtp + "layers.0.", d, true, true);
        // The two halves have independent input signs; concatenating them as
        // one ordinary matrix would lose the separate activation rotations.
        expect_shape(mtp + "fc_embedding.weight", {hidden, hidden});
        expect_shape(mtp + "fc_hidden.weight", {hidden, hidden});
        expect_shape(mtp + "pre_fc_norm_embedding.weight", {hidden});
        expect_shape(mtp + "pre_fc_norm_hidden.weight", {width});
        t[d + "nextn.eh_proj_embd.weight"] = weight(mtp + "fc_embedding.weight");
        t[d + "nextn.eh_proj_hidden.weight"] = weight(mtp + "fc_hidden.weight");
        t[d + "nextn.enorm.weight"] = values(mtp + "pre_fc_norm_embedding.weight", GGML_F32, norm_gamma);
        t[d + "nextn.hnorm.weight"] = values(mtp + "pre_fc_norm_hidden.weight", GGML_F32, norm_gamma);
        hc_mixer(mtp + "hyper_connection_mixer.", d + "nextn.hc_head");
    }
}

GgufTensor FitqView::vision_f32(const std::string & name, std::initializer_list<size_t> expected) const {
    expect_shape(name, expected);
    const Record & r = at(name);
    if (r.kind == "exact") return values(name, GGML_F32);
    if (r.kind != "int8row" || r.shape.size() != 2) bad(name, "unsupported vision tensor kind");
    const size_t rows = r.shape[0], cols = r.shape[1];
    const size_t elems = dim_mul(rows, cols, name.c_str());
    const size_t bytes = dim_mul(elems, sizeof(float), name.c_str());
    GgufTensor t;
    t.type = GGML_F32;
    t.ne = {cols, rows};
    t.bytes = bytes;
    Record table = source_->row_table(r, false);
    t.make = [table = std::move(table), source = source_, rows, cols, elems, bytes] {
        (void)source;
        std::vector<float> tmp(elems);
        for (size_t row = 0; row < rows; ++row)
            fitq::decode_row(table, row, {tmp.data() + row * cols, cols});
        std::vector<char> out(bytes);
        std::memcpy(out.data(), tmp.data(), bytes);
        return out;
    };
    return t;
}

void FitqView::map_vision(const HfFolder & h) {
    const Json * vc = h.root().get("vision_config");
    if (!vc || vc->kind != Json::Object) bad("vision_config", "missing vision_config in config.json");
    const size_t depth = dimension(*vc, "depth");
    const size_t n_embd = dimension(*vc, "hidden_size");
    const size_t n_ff = dimension(*vc, "intermediate_size");
    const size_t n_head = dimension(*vc, "num_heads");
    const size_t patch = dimension(*vc, "patch_size");
    const size_t proj = dimension(*vc, "out_hidden_size");
    const size_t merge = dimension(*vc, "spatial_merge_size", 2);
    const size_t t_patch = dimension(*vc, "temporal_patch_size", 2);
    const size_t in_ch = dimension(*vc, "in_channels", 3);
    constexpr size_t max_int = size_t(std::numeric_limits<int>::max());
    const size_t pp = dim_mul(patch, patch, "patch_size");
    const size_t patch_ch = dim_mul(3, pp, "patch_size");
    const size_t merge_area = dim_mul(pp, dim_mul(merge, merge, "spatial_merge_size"), "patch_size");
    const size_t qkv_out = dim_mul(3, n_embd, "hidden_size");
    const size_t merge_in = dim_mul(4, n_embd, "hidden_size");
    if (merge != 2 || t_patch != 2 || in_ch != 3 || n_embd % n_head || (n_embd / n_head) % 4 ||
        qkv_out > max_int || merge_in > max_int || patch_ch > max_int ||
        dim_mul(size_t(4096), merge_area, "patch_size") > max_int)
        bad("vision_config", "unsupported Qwen3-VL vision shape");
    if (const Json * act = vc->get("hidden_act");
        act && (act->kind != Json::String || act->str != "gelu_pytorch_tanh"))
        bad("hidden_act", "only gelu_pytorch_tanh vision activation is supported");
    if (const Json * ds = vc->get("deepstack_visual_indexes"); ds) {
        if (ds->kind != Json::Array || !ds->arr.empty()) bad("deepstack_visual_indexes", "deepstack layers are not supported");
    }
    auto checked_f32 = [](const Json & v, const char * key, bool positive) -> float {
        if (v.kind != Json::Number || !std::isfinite(v.num) ||
            std::abs(v.num) > double(std::numeric_limits<float>::max()))
            bad(key, "invalid float32 value");
        const float f = float(v.num);
        if (!std::isfinite(f) || (positive && f <= 0.f)) bad(key, "invalid float32 value");
        return f;
    };
    double eps = 1e-6;
    if (const Json * eps_j = vc->get("layer_norm_eps")) eps = double(checked_f32(*eps_j, "layer_norm_eps", true));
    if (depth > file_.records().size()) bad("depth", "vision block count exceeds available records");

    const std::string vp = has("model.visual.patch_embed.proj.weight") ? "model.visual."
                         : has("visual.patch_embed.proj.weight")       ? "visual."
                                                                       : "";
    if (vp.empty()) bad(u8_path(file_.path()), "no vision tower tensors in FITQ file");

    out_.kv["general.architecture"].str = "clip";
    out_.kv["clip.has_vision_encoder"].num = 1;
    out_.kv["clip.projector_type"].str = "qwen3vl_merger";
    out_.kv["clip.vision.embedding_length"].num = double(n_embd);
    out_.kv["clip.vision.feed_forward_length"].num = double(n_ff);
    out_.kv["clip.vision.block_count"].num = double(depth);
    out_.kv["clip.vision.attention.head_count"].num = double(n_head);
    out_.kv["clip.vision.patch_size"].num = double(patch);
    out_.kv["clip.vision.projection_dim"].num = double(proj);
    out_.kv["clip.vision.spatial_merge_size"].num = double(merge);
    out_.kv["clip.vision.attention.layer_norm_epsilon"].num = eps;

    if (hf_has_sidecar(h.dir(), &file_, "preprocessor_config.json")) {
        const std::string text = hf_read_sidecar(h.dir(), &file_, "preprocessor_config.json");
        const Json pp_json = Parser(text).parse();
        if (pp_json.kind != Json::Object) bad("preprocessor_config.json", "expected a JSON object");
        auto load_rgb3 = [&](const char * key, const char * dst, bool positive) {
            const Json * arr = pp_json.get(key);
            if (!arr) return;
            if (arr->kind != Json::Array || arr->arr.size() != 3) bad(key, "expected a 3-element array");
            std::vector<double> vals;
            vals.reserve(3);
            for (const auto & e : arr->arr) vals.push_back(double(checked_f32(e, key, positive)));
            out_.kv[dst].arr = std::move(vals);
        };
        load_rgb3("image_mean", "clip.vision.image_mean", false);
        load_rgb3("image_std", "clip.vision.image_std", true);
    }

    auto & t = out_.tensors;
    const size_t patch_elems = dim_mul(n_embd, patch_ch, "patch_size");
    const size_t patch_bytes = dim_mul(patch_elems, sizeof(float), "patch_size");
    const std::string pw_name = vp + "patch_embed.proj.weight";
    expect_shape(pw_name, {n_embd, 3, 2, patch, patch});
    const GgufTensor pw_full = values(pw_name, GGML_F32);
    auto patch_slice = [&](size_t t_idx) {
        GgufTensor s;
        s.type = GGML_F32;
        s.ne = {patch, patch, 3, n_embd};
        s.bytes = patch_bytes;
        s.make = [pw_full, n_embd, pp, patch_bytes, t_idx] {
            const auto all = GgufFile{}.read(pw_full);
            std::vector<char> out(patch_bytes);
            const size_t chunk = pp * sizeof(float);
            for (size_t oc = 0; oc < 3 * n_embd; ++oc)
                std::memcpy(out.data() + oc * chunk, all.data() + (oc * 2 + t_idx) * chunk, chunk);
            return out;
        };
        return s;
    };
    t["v.patch_embd.weight"] = patch_slice(0);
    t["v.patch_embd.weight.1"] = patch_slice(1);
    t["v.patch_embd.bias"] = vision_f32(vp + "patch_embed.proj.bias", {n_embd});

    const std::string pos_name = vp + "pos_embed.weight";
    const Record & pos_rec = at(pos_name);
    if (pos_rec.shape.size() != 2 || pos_rec.shape[1] != n_embd) bad(pos_name, "position embedding shape differs from config");
    const size_t num_pos = pos_rec.shape[0];
    if (vc->get("num_position_embeddings") && dimension(*vc, "num_position_embeddings") != num_pos)
        bad(pos_name, "position embedding count differs from config");
    const size_t pos_side = size_t(std::llround(std::sqrt(double(num_pos))));
    if (!pos_side || pos_side * pos_side != num_pos) bad(pos_name, "position embedding count must be a non-zero square");
    t["v.position_embd.weight"] = vision_f32(pos_name, {num_pos, n_embd});

    auto affine = [&](const std::string & dst, const std::string & src, size_t out, size_t in = 0) {
        t[dst + ".weight"] = in ? vision_f32(src + ".weight", {out, in}) : vision_f32(src + ".weight", {out});
        t[dst + ".bias"] = vision_f32(src + ".bias", {out});
    };
    for (size_t l = 0; l < depth; ++l) {
        const std::string s = vp + "blocks." + std::to_string(l) + ".";
        const std::string d = "v.blk." + std::to_string(l) + ".";
        affine(d + "ln1", s + "norm1", n_embd);
        affine(d + "ln2", s + "norm2", n_embd);
        affine(d + "attn_qkv", s + "attn.qkv", qkv_out, n_embd);
        affine(d + "attn_out", s + "attn.proj", n_embd, n_embd);
        affine(d + "ffn_up", s + "mlp.linear_fc1", n_ff, n_embd);
        affine(d + "ffn_down", s + "mlp.linear_fc2", n_embd, n_ff);
    }
    affine("v.post_ln", vp + "merger.norm", n_embd);
    affine("mm.0", vp + "merger.linear_fc1", merge_in, merge_in);
    affine("mm.2", vp + "merger.linear_fc2", proj, merge_in);
}

} // namespace

void fitq_map_qwen4_exp(const fitq::File & source, const HfFolder & h, GgufFile & f) {
    FitqView(source, f).map(h);
}

GgufFile fitq_open_vision(const std::string & path) {
    const fitq::File source(path);
    const HfFolder h(u8_path(source.path().parent_path()), &source);
    GgufFile f;
    f.path = u8_path(h.dir());
    FitqView(source, f).map_vision(h);
    return f;
}

} // namespace tqllm
