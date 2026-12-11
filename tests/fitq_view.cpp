#include "fitq_fixture.hpp"
#include "fitq_mat.hpp"
#include "gguf_mapped.hpp"
#include "hf_arch.hpp"
#include "qwen4exp.hpp"
#include "tokenizer_path.hpp"
#include "tqllm/tokenizer.hpp"

#include <algorithm>
#include <bit>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <span>

namespace {

using namespace fitq_test;
using namespace tqllm;

const std::string trunk = "model.language_model.layers.";

fitq::Bytes bytes(GgufBytes data) { return {reinterpret_cast<const uint8_t *>(data.data), data.size}; }

bool same(fitq::Bytes a, fitq::Bytes b) { return std::ranges::equal(a, b); }

void payload(GgufBytes data, const fitq::File & reader, const std::string & name, size_t row0,
             size_t rows, uint8_t code, size_t slot = 0) {
    const auto & record = reader.record(name);
    auto content = bytes(data);
    check(content.size() >= sizeof(FitqMat), name + ": payload has no header");
    FitqMat hdr;
    std::memcpy(&hdr, content.data(), sizeof hdr);
    content = content.subspan(sizeof hdr);
    check(hdr.magic == 0x51544946 && hdr.code == code, name + ": magic/code");
    check(hdr.rows == rows && hdr.cols == record.shape[1], name + ": header dimensions");
    check(hdr.unit == record.unit && hdr.centre == record.centre, name + ": stored unit/centre");
    check(hdr.rot_in_log2 == std::countr_zero(record.rot_in) && hdr.rot_out_log2 == std::countr_zero(record.rot_out),
          name + ": rotation");
    const auto sign = record.sign_in ? reader.record(*record.sign_in).part("bits") : fitq::Bytes{};
    const auto out_sign = record.rot_out > 1 ? record.part("out_signs") : fitq::Bytes{};
    check(hdr.flags == ((sign.empty() ? 0 : 2) | (out_sign.empty() ? 0 : 1)), name + ": sign flags");
    auto part = [&](size_t n, fitq::Bytes expected, const char * key) {
        check(n == expected.size() && n <= content.size() && same(content.first(n), expected), name + ": " + key);
        content = content.subspan(n);
    };
    part(hdr.sign_bytes, sign, "input signs");
    part(hdr.row_scale_bytes, record.part("s_row").subspan(2 * row0, 2 * rows), "scales");
    part(hdr.out_sign_bytes, out_sign.empty() ? out_sign : out_sign.subspan(row0 / 8, rows / 8), "output signs");
    const auto stream = record.part(code == 7 ? "u8" : "streams");
    const auto stride = stream.size() / record.shape[0];
    part(hdr.stream_bytes, stream.subspan(row0 * stride, rows * stride), "streams");
    check(hdr.slot_bytes == slot && (slot ? data.size == slot : content.empty()), name + ": slot size");
    check(std::ranges::all_of(hdr.reserved, [](auto b) { return b == 0; }) &&
          std::ranges::all_of(content, [](auto b) { return b == 0; }), name + ": zero padding");
}

uint32_t expected_type(std::string_view name, const GgufTensor & ref) {
    if (name == "token_embd.weight") return GGML_FITQ_INT8ROW;
    if (name == "per_layer_token_embd.weight") return GGML_FITQ_PACKEDROW;
    if (name.ends_with("_exps.weight")) return GGML_FITQ_EXPS;
    if (name == "output.weight" || name == "blk.0.ssm_out.weight" || name == "blk.1.attn_output.weight")
        return GGML_FITQ_PLAIN8;
    if (name == "blk.0.attn_qkv.weight" || name == "blk.0.attn_gate.weight" || name == "blk.1.attn_q.weight")
        return GGML_FITQ_T6;
    if (name.starts_with("blk.2.")) {
        const auto tensor = name.substr(6);
        if (tensor == "indexer.q_proj.weight" || tensor == "indexer.k_proj.weight") return GGML_FITQ_T4;
        if (ref.type == GGML_Q4_1 && (tensor.starts_with("attn_") || tensor.ends_with("_shexp.weight"))) return GGML_FITQ_T4;
    }
    if (ref.type == GGML_Q4_1) return GGML_BF16;
    return ref.type;
}

void compare_views(const MappedGguf & model, const MappedGguf & hf_view) {
    const auto & f = model.file();
    const auto & hf = hf_view.file();
    check(qwen4exp_config(f) == qwen4exp_config(hf), "FITQ config differs from HF");
    check(f.kv.size() == hf.kv.size() + 1 && f.kv.at("qwen4exp.gdn_grouped_heads").num == 1,
          "FITQ metadata count differs from HF + gdn_grouped_heads");
    for (const auto & [key, a] : hf.kv) {
        const auto & b = f.kv.at(key);
        check(a.num == b.num && a.str == b.str && a.arr == b.arr && a.strs == b.strs, key + ": metadata differs");
    }

    check(f.tensors.size() == hf.tensors.size() + 1, "FITQ tensor count differs from HF + split MTP half");
    for (const auto & [name, ref] : hf.tensors) {
        if (name == "blk.2.nextn.eh_proj.weight") {
            for (const auto half : {"blk.2.nextn.eh_proj_embd.weight", "blk.2.nextn.eh_proj_hidden.weight"}) {
                const auto & t = f.tensors.at(half);
                check(t.type == GGML_FITQ_T4 && t.ne == Shape{ref.ne.at(0) / 2, ref.ne.at(1)} && t.make,
                      std::string(half) + ": MTP half");
            }
            continue;
        }
        const auto & t = f.tensors.at(name);
        check(t.ne == ref.ne, name + ": shape differs from HF");
        check(t.type == expected_type(name, ref), name + ": unexpected FITQ type");
        check(bool(t.make_slice) == bool(ref.make_slice), name + ": expert builder differs from HF");
        const bool lookup = t.type == GGML_FITQ_INT8ROW || t.type == GGML_FITQ_PACKEDROW;
        check(bool(t.gather) == lookup, name + ": gather hook");
        if (lookup) {
            const std::vector<uint64_t> rows{t.ne[1] - 1, 0, 2, t.ne[1] - 1};
            check(model.gather_rows(name, rows) == hf_view.gather_rows(name, rows), name + ": gathered values");
            refuses("out of range", [&] { model.gather_rows(name, {t.ne[1]}); });
        } else if (t.type != GGML_FITQ_EXPS) {
            const auto view = model.tensor(name);
            check(view.size == t.bytes, name + ": built or stored byte count");
            const bool exact = t.type == GGML_F32 || t.type == GGML_F16 || t.type == GGML_BF16;
            if (exact && t.type == ref.type && name != "blk.0.ssm_alpha.weight") {
                const auto raw = hf_view.tensor(name);
                const bool offset_norm = (name.ends_with("_norm.weight") && name != "blk.0.ssm_norm.weight")
                                         || name.find(".ple_norm_") != std::string::npos
                                         || name.ends_with(".enorm.weight")
                                         || name.ends_with(".hnorm.weight");
                if (!offset_norm) check(same(bytes(view), bytes(raw)), name + ": exact or transformed values differ");
                else {
                    check(t.type == GGML_F32 && raw.size == view.size, name + ": RMSNorm size");
                    for (size_t i = 0; i < view.size; i += sizeof(float)) {
                        float delta, gamma;
                        std::memcpy(&delta, raw.data + i, sizeof delta);
                        std::memcpy(&gamma, view.data + i, sizeof gamma);
                        check(gamma == 1.f + delta, name + ": RMSNorm gamma must include the unit offset");
                    }
                }
            }
        }
    }
}

void check_payloads(const MappedGguf & model, const fitq::File & reader) {
    const auto head_raw = model.tensor("output.weight");
    payload(head_raw, reader, "lm_head.weight", 0, 512, 7);
    {
        const std::vector<uint32_t> ids{511, 0, 17, 3, 255};
        const auto sliced = fitq::slice_plain8_rows({head_raw.data, head_raw.size}, ids);
        FitqMat hdr{};
        std::memcpy(&hdr, sliced.data(), sizeof hdr);
        check(hdr.magic == 0x51544946 && hdr.code == kFitqCodePlain8 && hdr.rows == ids.size() && hdr.cols == 256 &&
              hdr.rot_out_log2 == 0 && hdr.row_scale_bytes == ids.size() * 2 && hdr.stream_bytes == ids.size() * 256,
              "slice_plain8_rows header");
        const auto & head_rec = reader.record("lm_head.weight");
        const auto sign = reader.record(*head_rec.sign_in).part("bits");
        const auto scales = head_rec.part("s_row");
        const auto streams = head_rec.part("u8");
        const size_t scale_off = sizeof hdr + hdr.sign_bytes;
        const size_t stream_off = size_t(fitq_stream_offset(hdr, false));
        check(sliced.size() == stream_off + hdr.stream_bytes, "slice_plain8_rows total size");
        check(same({reinterpret_cast<const uint8_t *>(sliced.data() + sizeof hdr), hdr.sign_bytes}, sign),
              "slice_plain8_rows preserves input signs");
        for (size_t i = 0; i < ids.size(); ++i) {
            const size_t row = ids[i];
            check(same({reinterpret_cast<const uint8_t *>(sliced.data() + scale_off + i * 2), 2},
                       scales.subspan(row * 2, 2)), "slice_plain8_rows row scale");
            check(same({reinterpret_cast<const uint8_t *>(sliced.data() + stream_off + i * 256), 256},
                       streams.subspan(row * 256, 256)), "slice_plain8_rows row stream");
        }
        refuses("empty row list", [&] { (void)fitq::slice_plain8_rows({head_raw.data, head_raw.size}, {}); });
        refuses("out of range", [&] {
            const uint32_t bad[] = {512};
            (void)fitq::slice_plain8_rows({head_raw.data, head_raw.size}, bad);
        });
        const auto packed_raw = model.tensor("blk.0.attn_qkv.weight");
        refuses("unrotated-output plain8", [&] { (void)fitq::slice_plain8_rows({packed_raw.data, packed_raw.size}, ids); });
        refuses("truncated header", [&] { (void)fitq::slice_plain8_rows({head_raw.data, 16}, ids); });
        refuses("payload length mismatch", [&] { (void)fitq::slice_plain8_rows({head_raw.data, head_raw.size - 1}, ids); });
    }
    payload(model.tensor("blk.0.attn_qkv.weight"), reader, trunk + "0.linear_attn.in_proj_qkv.weight", 0, 256, 6);
    payload(model.tensor("blk.2.indexer.q_proj.weight"), reader, "mtp.layers.0.self_attn.indexer.index_qk_proj.weight", 0, 128, 4);
    payload(model.tensor("blk.2.indexer.k_proj.weight"), reader, "mtp.layers.0.self_attn.indexer.index_qk_proj.weight", 128, 64, 4);
    payload(model.tensor("blk.2.nextn.eh_proj_embd.weight"), reader, "mtp.fc_embedding.weight", 0, 256, 4);
    payload(model.tensor("blk.2.nextn.eh_proj_hidden.weight"), reader, "mtp.fc_hidden.weight", 0, 256, 4);
    const auto & qk = reader.record(trunk + "1.self_attn.indexer.index_qk_proj.weight").parts.at("data");
    const auto & k = model.file().tensors.at("blk.1.indexer.k_proj.weight");
    check(!k.built() && k.offset == qk.offset() + 128 * 256 * 2 && k.file == reader.path().string(), "stored indexer K range");
    const auto alpha = trunk + "0.linear_attn.in_proj_a.weight";
    check(same(bytes(model.tensor("blk.0.ssm_alpha.weight")), reader.record(alpha).part("data")), "GDN alpha stays in source order");
    check(!model.file().tensors.at("blk.0.ssm_dt.bias").built(), "exact F32 remains a stored range");

    constexpr uint8_t code[] = {2, 3, 4, 5};
    for (int l = 0; l < 3; ++l) {
        const auto d = "blk." + std::to_string(l) + ".ffn_";
        const auto s = (l == 2 ? "mtp.layers.0." : trunk + std::to_string(l) + ".") + std::string("mlp.experts.");
        for (const std::string proj : {"gate", "up", "down"}) {
            const bool down = proj == "down";
            const auto name = d + proj + "_exps.weight";
            const size_t slot = model.file().tensors.at(name).bytes / 4;
            const size_t count = down ? 256 : 64, cols = down ? 64 : 256;
            const size_t max_stream = count * cols / 256 * (l == 2 ? 128 : 160);
            const size_t minimum = ((64 + cols / 8 + count * 2 + count / 8 + max_stream) + 63) & ~size_t(63);
            check(slot == minimum, name + ": slot sized for widest code");
            for (size_t e = 0; e < 4; ++e) {
                const auto [b, owner] = model.expert_owned(name, e);
                check(bool(owner), name + ": slice lifetime");
                payload(b, reader, s + std::to_string(e) + (down ? ".down" : ".gate_up"),
                        proj == "up" ? 64 : 0, count, l == 2 ? 4 : code[down ? 3 - e : e], slot);
            }
            refuses("expert index", [&] { model.expert_owned(name, 4); });
        }
    }
}

void check_paths(const fs::path & dir) {
    const auto file = dir / "model.fitq", second = dir / "second.fitq";
    const auto empty = dir / "empty";
    fs::create_directory(empty);
    write(empty / "ignored.FITQ", "");
    fs::create_directory(empty / "ignored.fitq");
    check(!fitq::is_fitq_source(empty) && !fitq::is_fitq_source(empty / "ignored.FITQ") &&
          !fitq::is_fitq_source(empty / "missing.fitq"), "zero regular lowercase FITQ files");
    refuses("no .fitq file", [&] { fitq::fitq_folder(empty); });
    check(fitq::is_fitq_source(dir) && fitq::is_fitq_source(file), "detect both source forms");
    check(fitq::fitq_folder(dir) == dir && fitq::fitq_folder(file) == dir, "resolve the sidecar folder");
    fs::copy_file(file, second);
    check(fitq::is_fitq_source(dir), "ambiguous folder stays a FITQ source");
    refuses("multiple .fitq files", [&] { fitq::fitq_folder(dir); });
    refuses(dir.string(), [&] { MappedGguf model(dir.string()); });
    const MappedGguf explicit_file(file.string());
    check(explicit_file.folder() && explicit_file.file().tensors.contains("output.weight"), "open an explicit FITQ file");
    fs::remove(second);
}

void check_sidecars(const fs::path & dir) {
    for (const std::string name : {"config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"}) {
        const auto path = dir / name;
        const auto content = read(path);
        auto modified = content;
        modified[0] ^= 1;
        write(path, modified);
        refuses("meta.source_files." + name + ".sha256", [&] { MappedGguf model(dir.string()); });
        write(path, content);
    }
}

void check_default_tokenizer(const fs::path & dir, const fs::path & broken) {
    Tokenizer tokenizer;
    for (const auto & source : {dir, dir / "model.fitq"}) {
        tokenizer.load(tokenizer_for(source.string(), ""));
        check(tokenizer.encode("a") == std::vector<uint32_t>{0}, "default FITQ tokenizer");
    }
    const auto second = dir / "second.fitq";
    fs::copy_file(dir / "model.fitq", second);
    refuses("multiple .fitq files", [&] { tokenizer.load(tokenizer_for(dir.string(), "")); });
    tokenizer.load(tokenizer_for((dir / "model.fitq").string(), ""));
    check(tokenizer.encode("a") == std::vector<uint32_t>{0}, "explicit .fitq tokenizer in multi-file folder");
    fs::remove(second);

    fs::copy(dir, broken, fs::copy_options::recursive);
    check(fs::remove(broken / "config.json"), "remove FITQ config for tokenizer refusal");
    for (const auto & source : {broken, broken / "model.fitq"}) {
        refuses("meta.source_files.config.json: missing or not a regular file",
                [&] { tokenizer.load(tokenizer_for(source.string(), "")); });
    }
}

void check_config_shapes(const fs::path & root) {
    struct Case {
        const char * tag;
        Qwen4FixtureOptions opt;
        const char * tensor;
    };
    const Case cases[] = {
        {"narrow-embed", {.embed_width = 128}, "embed_tokens.weight"},
        {"narrow-head", {.head_width = 128}, "lm_head.weight"},
        {"short-alog", {.a_log_len = 3}, "linear_attn.A_log"},
        {"short-dtbias", {.dt_bias_len = 3}, "linear_attn.dt_bias"},
        {"short-ssmnorm", {.ssm_norm_len = 16}, "linear_attn.norm.weight"},
    };
    for (const auto & c : cases) {
        const auto fdir = root / (std::string("fitq-") + c.tag);
        const auto hdir = root / (std::string("hf-") + c.tag);
        const Qwen4Fixture broken(fdir, hdir, c.opt);
        refuses(c.tensor, [&] { MappedGguf model(fdir.string()); });
    }
}

void check_real_payloads(const MappedGguf & model, const fitq::File & reader) {
    const auto & head = reader.record(reader.names().at("head"));
    payload(model.tensor("output.weight"), reader, head.name, 0, head.shape[0], 7);

    const auto prefix = trunk + "0." + reader.names().at("experts") + ".";
    const std::string bank = "blk.0.ffn_gate_exps.weight";
    size_t max_bytes = 0;
    for (size_t e = 0; e < 256; ++e) {
        const auto & r = reader.record(prefix + std::to_string(e) + ".gate_up");
        size_t bytes = sizeof(FitqMat) + reader.record(r.sign_in.value()).part("bits").size();
        for (const auto & [_, part] : r.parts) bytes += part.size() / 2;
        max_bytes = std::max(max_bytes, bytes);
    }
    const auto slot = (max_bytes + 63) & ~size_t(63);
    check(model.file().tensors.at(bank).bytes == 256 * slot, "real gate bank stride");
    const auto & gate_up = reader.record(prefix + "0.gate_up");
    const auto [gate, owner] = model.expert_owned(bank, 0);
    check(bool(owner), "real gate slice ownership");
    payload(gate, reader, gate_up.name, 0, gate_up.shape[0] / 2, 4, slot);
}

void check_real_ple_rows(const MappedGguf & model, const fitq::File & reader) {
    constexpr size_t width = 128, shard_rows = 1250028, high_row = 1250024;
    constexpr std::pair<size_t, size_t> samples[] = {
        {0, 0}, {0, 1}, {0, shard_rows - 1}, {1, 0}, {127, 0}, {127, shard_rows - 1}, {127, high_row},
    };
    auto shard = [&](size_t i) -> const fitq::Record & {
        return reader.record(trunk + "1.ple.ple_embedding.ngram_embedding.shard_" + std::to_string(i) + ".weight");
    };
    std::vector<uint64_t> rows;
    for (const auto & [i, row] : samples) rows.push_back(i * shard_rows + row);
    const auto values = model.gather_rows("per_layer_token_embd.weight", rows);
    check(values.size() == rows.size() * width, "real n-gram gather size");
    const std::span<const float> gathered(values);
    std::vector<float> expected(width);
    for (size_t i = 0; i < std::size(samples); ++i) {
        const auto [index, row] = samples[i];
        const auto & r = shard(index);
        check(r.shape == std::vector<size_t>{shard_rows, width}, r.name + ": real n-gram shard shape");
        fitq::decode_row(r, row, expected);
        check(std::ranges::equal(gathered.subspan(i * width, width), expected),
              r.name + ": real n-gram row " + std::to_string(row) + " differs from source");
    }
    fitq::decode_row(shard(0), high_row, expected);
    check(!std::ranges::equal(gathered.last(width), expected), "real n-gram high row must reject shard zero");
}

void real_check(const char * dir) {
    const MappedGguf model(dir);
    const fitq::File reader(dir);
    const auto & f = model.file();
    const auto cfg = qwen4exp_config(f);
    check(cfg.layers == 40 && cfg.experts == 256 && cfg.ple_layers == std::vector<int>{1}, "real checkpoint config");
    check(f.tensors.size() == 1055, "real tensor count: " + std::to_string(f.tensors.size()));
    uint64_t bank_bytes = 0, largest = 0;
    int largest_layer = -1;
    for (int l = 0; l <= cfg.layers; ++l) {
        const auto block = "blk." + std::to_string(l) + ".";
        uint64_t layer_bytes = 0;
        for (const std::string proj : {"gate", "up", "down"}) {
            const auto name = block + "ffn_" + proj + "_exps.weight";
            const auto & t = f.tensors.at(name);
            check(t.type == GGML_FITQ_EXPS && t.ne.at(2) == 256 && bool(t.make_slice), name + ": expert bank");
            layer_bytes += t.bytes;
        }
        if (l < cfg.layers) {
            const auto & input = f.kv.at("tqllm.a8." + block + "gate_input");
            check(input.num == 11 && input.str.size() == sizeof(FitqSlot) + 256, block + " shared gate/up input signs");
            bank_bytes += layer_bytes;
            if (layer_bytes > largest) {
                largest = layer_bytes;
                largest_layer = l;
            }
        }
    }
    // Independent container accounting (bank_plan_check.py) counts gate_up
    // as one record; the view has two aligned slots, each with its own header.
    const double gib = double(bank_bytes) / (uint64_t(1) << 30);
    check(std::abs(gib - 16.5665) < 0.165665 && largest_layer == 2 &&
          std::abs(double(largest) / (1 << 20) - 577.7) < 5.777, "FITQ padded bank header accounting");
    std::printf("FITQ expert headers: %.4f GiB padded, layer %d largest (%.1f MiB)\n",
                gib, largest_layer, double(largest) / (1 << 20));
    for (const auto name : {"blk.0.attn_qkv.weight", "blk.3.attn_output.weight", "blk.1.ple_key.weight",
                            "blk.1.ple_value.weight", "blk.40.nextn.eh_proj_embd.weight"})
        check(f.tensors.contains(name), std::string("real folder missing ") + name);
    check(f.tensors.at("output.weight").ne == Shape{2048, 248320}, "real LM head shape");
    check(f.tensors.at("token_embd.weight").ne == Shape{2048, 248320}, "real token embedding shape");
    const auto & table = f.tensors.at("per_layer_token_embd.weight");
    check(table.ne == Shape{128, 160003584} && table.gather, "real n-gram table shape");
    check_real_payloads(model, reader);
    check_real_ple_rows(model, reader);
    std::cout << "real FITQ: " << f.tensors.size()
              << " tensors; 123 gate/up/down banks; dense, PLE layer 1, embeddings, LM head and MTP names checked\n";
}

} // namespace

int main() try {
    const TempFolder temp;
    const auto fitq_dir = temp.path / "fitq", hf_dir = temp.path / "hf";
    const Qwen4Fixture fixture(fitq_dir, hf_dir);
    const fitq::File reader(fitq_dir, {.verify_payload = true});
    const MappedGguf model(fitq_dir.string()), hf(hf_dir.string());
    compare_views(model, hf);
    check_payloads(model, reader);
    check_default_tokenizer(fitq_dir, temp.path / "missing-config");
    check_paths(fitq_dir);
    check_sidecars(fitq_dir);
    check_config_shapes(temp.path);
    if (const char * dir = std::getenv("FITQ_MODEL_DIR"); dir && *dir) real_check(dir);
    else std::cout << "FITQ_MODEL_DIR unset: real folder check skipped\n";
    std::cout << "fitq-view: " << model.file().tensors.size() << " synthetic tensors OK\n";
} catch (const std::exception & e) {
    std::cerr << "fitq-view: " << e.what() << '\n';
    return 1;
}
