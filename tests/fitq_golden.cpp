#include "fitq_reference.hpp"
#include "nlohmann/json.hpp"

#include <cstdlib>
#include <iostream>

namespace {
using namespace fitq_reference;

const Json & key(const Json & j, const std::string & name) {
    const auto * v = j.get(name);
    check(v != nullptr, "missing oracle key " + name);
    return *v;
}

void equal_bytes(fitq::Bytes a, fitq::Bytes b, const std::string & name) {
    check(std::ranges::equal(a, b), name + ": bytes differ");
}

std::vector<size_t> rows_for(const Json & t, const Json & file, size_t count) {
    std::vector<size_t> rows;
    const auto & range = key(file, "row_range").arr;
    if (range.empty()) {
        const auto & selection = key(t, "rows");
        if (selection.str == "all") {
            rows.resize(count);
            std::iota(rows.begin(), rows.end(), 0);
        } else {
            for (auto & j : selection.arr) rows.push_back(size_t(j.num));
        }
    } else {
        for (size_t r = size_t(range.at(0).num); r <= size_t(range.at(1).num); ++r) rows.push_back(r);
    }
    return rows;
}

std::vector<uint8_t> sample_bytes(fitq::Bytes src, size_t stride, const std::vector<size_t> & rows) {
    std::vector<uint8_t> out;
    for (auto r : rows) {
        const auto row = src.subspan(r * stride, stride);
        out.insert(out.end(), row.begin(), row.end());
    }
    return out;
}

std::vector<uint8_t> sample_q(const fitq::Record & r, fitq::Bytes streams, const std::vector<size_t> & rows) {
    std::vector<uint8_t> q;
    for (size_t begin = 0; begin < rows.size();) {
        size_t end = begin + 1;
        while (end < rows.size() && rows[end] == rows[end - 1] + 1) ++end;
        auto part = stored_rows(r, streams, rows[begin], end - begin);
        q.insert(q.end(), part.begin(), part.end());
        begin = end;
    }
    return q;
}

void check_payload(const Payload & p, const fitq::File & reader, const fitq::Record & r, size_t start, size_t rows) {
    const std::string & name = r.name;
    const auto streams = r.part(r.kind == "plain8" ? "u8" : "streams");
    const size_t stride = streams.size() / (r.kind == "plain8" ? r.shape[0] : r.shape[0] / 16);
    const size_t tile = r.kind == "plain8" ? 1 : 16;
    check(p.hdr.rows == rows && p.hdr.cols == r.shape[1], name + ": view header shape");
    check(p.hdr.rot_in_log2 == std::countr_zero(r.rot_in) && p.hdr.rot_out_log2 == std::countr_zero(r.rot_out) &&
          p.hdr.centre == r.centre && p.hdr.unit == r.unit && p.hdr.flags == (2 * bool(r.sign_in) + (r.rot_out > 1)),
          name + ": view header constants");
    equal_bytes(p.scales, r.part("s_row").subspan(2 * start, 2 * rows), name + " scales");
    equal_bytes(p.streams, streams.subspan(start / tile * stride, rows / tile * stride), name + " streams");
    if (r.sign_in) equal_bytes(p.signs, reader.record(*r.sign_in).part("bits"), name + " input signs");
    if (r.rot_out > 1)
        equal_bytes(p.outputs, r.part("out_signs").subspan(start / 8, p.outputs.size()), name + " output signs");
}

size_t check_packed(const fitq::File & reader, const fitq::Record & r,
                    const fs::path & oracle, const Json & manifest) {
    const auto streams = r.part(r.kind == "plain8" ? "u8" : "streams");
    const auto scales = r.part("s_row");
    const auto outs = r.rot_out > 1 ? r.part("out_signs") : fitq::Bytes{};
    const auto & tensor = key(key(manifest, "tensors"), r.name);
    size_t files = 0;
    for (const auto & item : key(tensor, "files").arr) {
        const auto & n = item.str;
        const auto path = oracle / "golden" / n;
        const auto & entry = key(key(manifest, "files"), n);
        auto has = [&](std::string_view part) { return n.find(part) != n.npos; };
        const auto rows = rows_for(tensor, entry, r.shape[0]);
        if (has(".streams.")) {
            std::vector<uint8_t> selected;
            const size_t stride = streams.size() / (r.shape[0] / 16);
            for (auto row : rows) {
                if (row % 16) continue;
                const auto tiles = streams.subspan(row / 16 * stride, stride);
                selected.insert(selected.end(), tiles.begin(), tiles.end());
            }
            equal_bytes(selected, read<uint8_t>(path), n);
        } else if (has(".out_signs.")) {
            equal_bytes(outs, read<uint8_t>(path), n);
        } else {
            if (has(".q.") || has(".u8.")) {
                equal_bytes(sample_q(r, streams, rows), read<uint8_t>(path), n);
            } else if (has(".s_row.")) {
                equal_bytes(sample_bytes(scales, 2, rows), read<uint8_t>(path), n);
            } else if (has(".s_row32.")) {
                const auto ref = read<float>(path);
                check(ref.size() == rows.size(), n + ": scale shape");
                for (size_t i = 0; i < ref.size(); ++i) check(ref[i] == f16(scales, rows[i]), n + ": scales");
            } else if (has(".sign_out.")) {
                const auto ref = read<uint8_t>(path);
                check(ref.size() == rows.size(), n + ": signs shape");
                for (size_t i = 0; i < ref.size(); ++i)
                    check(ref[i] == (((outs[rows[i] / 8] >> (rows[i] % 8)) & 1) ? 255 : 1), n + ": output signs");
            } else if (has(".orig.") || has(".rotated.")) {
                const size_t cols = r.shape[1], block = r.rot_out;
                const auto q = sample_q(r, streams, rows);
                std::vector<float> got(q.size());
                for (size_t i = 0; i < got.size(); ++i)
                    got[i] = ((q[i] - r.centre) * r.unit) * f16(scales, rows[i / cols]);
                if (has(".orig.")) {
                    check(rows.size() % block == 0, n + ": output block count");
                    for (size_t i = 0; i < rows.size(); i += block)
                        fitq::reconstruct_original(reader, r.name, rows[i], std::span(got).subspan(i * cols, block * cols));
                }
                const auto ref = read<float>(path);
                check(got.size() == ref.size(), n + ": reference shape");
                if (has(".rotated.")) {
                    check(got == ref, n + ": rotated values");
                } else {
                    for (size_t i = 0; i < rows.size(); ++i)
                        require_relative(std::span(got).subspan(i * cols, cols), std::span(ref).subspan(i * cols, cols),
                                         0x1p-22, n);
                }
            } else {
                throw std::runtime_error(n + ": unhandled dense oracle part");
            }
        }
        ++files;
    }
    return files;
}

size_t check_other(const MappedGguf & view, const fitq::Record & r, const fs::path & oracle, const Json & manifest) {
    const auto & t = key(key(manifest, "tensors"), r.name);
    for (const auto & item : key(t, "files").arr) {
        const auto & n = item.str;
        const auto path = oracle / "golden" / n;
        auto has = [&](std::string_view part) { return n.find(part) != n.npos; };
        const auto rows = rows_for(t, key(key(manifest, "files"), n), r.shape[0]);
        if (r.kind == "signs") {
            const auto bits = r.part("bits");
            if (has(".bits.")) equal_bytes(bits, read<uint8_t>(path), n);
            else {
                std::vector<uint8_t> unpacked(r.shape[0]);
                fitq::unpack_signs(bits, unpacked);
                for (auto & s : unpacked) s = s ? 255 : 1;
                equal_bytes(unpacked, read<uint8_t>(path), n);
            }
        } else if (r.kind == "exact") {
            const auto b = r.part("data");
            const auto selected = sample_bytes(b, b.size() / r.shape[0], rows);
            if (has(".data.")) equal_bytes(selected, read<uint8_t>(path), n);
            else {
                const auto ref = read<float>(path);
                const bool integer = r.shape.size() == 1;
                check(ref.size() * (integer ? 8 : 2) == selected.size(), n + ": exact shape");
                for (size_t i = 0; i < ref.size(); ++i) {
                    if (integer) {
                        int64_t value;
                        std::memcpy(&value, selected.data() + 8 * i, 8);
                        check(float(value) == ref[i], n + ": exact integer");
                    } else {
                        uint16_t bits;
                        std::memcpy(&bits, selected.data() + 2 * i, 2);
                        if (bf16(bits) != ref[i]) throw std::runtime_error(n + ": exact BF16");
                    }
                }
            }
        } else {
            const bool packed = r.kind == "packedrow";
            check(packed || r.kind == "int8row", r.name + ": unexpected lookup kind");
            const size_t cols = r.shape[1];
            const auto scales = r.part("scale");
            const auto stored = r.part(packed ? "streams" : "u8");
            const auto selected = sample_bytes(stored, stored.size() / r.shape[0], rows);
            if (has(".scale.")) equal_bytes(sample_bytes(scales, 2, rows), read<uint8_t>(path), n);
            else if (has(".scale32.")) {
                std::vector<float> out;
                for (auto row : rows) out.push_back(f16(scales, row));
                check(out == read<float>(path), n + ": lookup row scales");
            } else if (has(".values.")) {
                const size_t offset = r.name.ends_with("shard_127.weight") ? 127 * r.shape[0] : 0;
                std::vector<uint64_t> ids;
                for (auto row : rows) ids.push_back(offset + row);
                const auto actual = view.gather_rows(packed ? "per_layer_token_embd.weight" : "token_embd.weight", ids);
                check(actual == read<float>(path), n + ": gathered lookup values");
            } else if (has(".q.")) {
                const size_t stride = selected.size() / rows.size();
                std::vector<uint8_t> q(rows.size() * cols);
                for (size_t i = 0; i < rows.size(); ++i)
                    fitq::decode_ring(r.code, std::span(selected).subspan(i * stride, stride),
                                      std::span(q).subspan(i * cols, cols));
                equal_bytes(q, read<uint8_t>(path), n);
            } else {
                check(has(".row_streams.") || has(".u8."), n + ": unhandled lookup part");
                equal_bytes(selected, read<uint8_t>(path), n);
            }
        }
    }
    return key(t, "files").arr.size();
}

} // namespace

int main() try {
    const char * golden_dir = std::getenv("FITQ_GOLDEN_DIR");
    if (!golden_dir || !*golden_dir) {
        std::puts("FITQ_GOLDEN_DIR unset or empty: real golden checks skipped");
        return 77;
    }
    const char * dir = std::getenv("FITQ_MODEL_DIR");
    if (!dir || !*dir) {
        std::puts("FITQ_MODEL_DIR unset: real golden checks skipped");
        return 77;
    }
    const fitq::File reader(dir);
    const MappedGguf view(dir);
    const std::string trunk = reader.names().at("layers");
    const fs::path oracle = golden_dir;
    const auto json = read<char>(oracle / "manifest.json");
    const auto manifest = parse_json({json.begin(), json.end()});
    const auto & records = key(manifest, "tensors").obj;
    check(records.size() >= 30 && records.size() == size_t(key(key(manifest, "totals"), "tensors").num),
          "incomplete FITQ golden tensor list");
    for (const auto & [n, r] : records) check(reader.record(n).kind == key(r, "kind").str, n + ": oracle kind");
    check(reader.weights_sha256() == key(key(manifest, "model"), "weights_sha256").str, "oracle checkpoint digest differs");
    std::cout << records.size() << " golden tensor names and kinds checked\n";

    const std::pair<std::string, std::string> matrices[] = {
        {reader.names().at("head"), "output.weight"},
        {trunk + "0.linear_attn.in_proj_qkv.weight", "blk.0.attn_qkv.weight"},
        {trunk + "0.linear_attn.out_proj.weight", "blk.0.ssm_out.weight"},
        {trunk + "11.self_attn.q_proj.weight", "blk.11.attn_q.weight"},
        {trunk + "11.self_attn.o_proj.weight", "blk.11.attn_output.weight"},
        {trunk + "20.linear_attn.out_proj.weight", "blk.20.ssm_out.weight"},
    };
    for (const auto & [src, dst] : matrices) {
        const auto & r = reader.record(src);
        const auto & t = view.file().tensors.at(dst);
        const Payload p(view.tensor(dst));
        check(t.ne == std::vector<uint64_t>{r.shape[1], r.shape[0]} &&
              p.hdr.code == t.type - GGML_FITQ_T2 && !p.hdr.slot_bytes, dst + ": view type and shape");
        check_payload(p, reader, r, 0, r.shape[0]);
    }

    const std::pair<std::string, std::string> ranges[] = {
        {"0.mlp.shared_expert.down_proj", "blk.0.ffn_down_shexp"},
        {"0.mlp.shared_expert.gate_proj", "blk.0.ffn_gate_shexp"},
        {"0.mlp.shared_expert.up_proj", "blk.0.ffn_up_shexp"},
        {"11.self_attn.k_proj", "blk.11.attn_k"}, {"11.self_attn.v_proj", "blk.11.attn_v"},
        {"11.self_attn.indexer.index_qk_proj", ""},
    };
    for (const auto & [src, dst] : ranges) {
        const auto & r = reader.record(trunk + src + ".weight");
        const auto bytes = r.part("data");
        if (dst.empty()) {
            const auto q = as_bytes(view.tensor("blk.11.indexer.q_proj.weight"));
            const auto k = as_bytes(view.tensor("blk.11.indexer.k_proj.weight"));
            equal_bytes(q, bytes.first(q.size()), r.name);
            equal_bytes(k, bytes.subspan(q.size()), r.name);
        } else {
            equal_bytes(as_bytes(view.tensor(dst + ".weight")), bytes, r.name);
        }
    }
    size_t files = 0;
    for (const auto & [name, t] : records) {
        const auto & r = reader.record(name);
        if (r.kind != "plain8" && r.kind != "packed") {
            files += check_other(view, r, oracle, manifest);
            continue;
        }
        if (key(t, "role").str == "experts") {
            const size_t suffix = name.rfind('.');
            const size_t id = std::stoul(name.substr(name.rfind('.', suffix - 1) + 1));
            const auto prefix = "blk." + std::to_string(int(key(t, "layer").num)) + ".ffn_";
            const bool stacked = name.ends_with(".gate_up");
            const size_t rows = stacked ? r.shape[0] / 2 : r.shape[0];
            const auto [b, owner] = view.expert_owned(prefix + (stacked ? "gate_exps.weight" : "down_exps.weight"), id);
            check_payload(Payload(b), reader, r, 0, rows);
            if (stacked) {
                const auto [up, up_owner] = view.expert_owned(prefix + "up_exps.weight", id);
                check_payload(Payload(up), reader, r, rows, rows);
            }
        }
        files += check_packed(reader, r, oracle, manifest);
    }
    check(files > 0, "FITQ golden checked zero oracle files");
    std::cout << "FITQ golden: " << std::size(matrices) << " dense payloads, " << std::size(ranges)
              << " exact matrices, " << files << " oracle files checked\n";
} catch (const std::exception & e) {
    std::cerr << "fitq-golden: " << e.what() << '\n';
    return 1;
}
