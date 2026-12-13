#include "fitq_fixture.hpp"
#include "fitq_mat.hpp"
#include "gguf_mapped.hpp"
#include "hf_arch.hpp"
#include "qwen4exp.hpp"
#include "tokenizer_path.hpp"
#include "tqllm/tokenizer.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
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
    // A case-insensitive volume (macOS default) already has this name from the file above.
    if (!fs::exists(empty / "ignored.fitq")) fs::create_directory(empty / "ignored.fitq");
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
    // Container accounting counts gate_up as one record; the view has two
    // aligned slots, each with its own header.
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
    const GgufFile vis = fitq_open_vision(dir);
    check(vis.kv.at("clip.projector_type").str == "qwen3vl_merger" &&
          vis.kv.at("clip.vision.block_count").num == 27 &&
          vis.kv.at("clip.vision.embedding_length").num == 1152 &&
          vis.kv.at("clip.vision.projection_dim").num == 2048, "real FITQ vision metadata");
    check(vis.tensors.size() == 334, "real FITQ vision tensor count: " + std::to_string(vis.tensors.size()));
    check(vis.tensors.at("v.patch_embd.weight").ne == Shape{16, 16, 3, 1152} &&
          vis.tensors.at("v.patch_embd.weight.1").ne == Shape{16, 16, 3, 1152} &&
          vis.tensors.at("mm.2.weight").ne == Shape{4608, 2048}, "real FITQ vision tensor shapes");
    std::cout << "real FITQ: " << f.tensors.size()
              << " tensors; 123 gate/up/down banks; dense, PLE layer 1, embeddings, LM head, MTP and vision ("
              << vis.tensors.size() << " tensors) checked\n";
}

void check_vision(const fs::path & root, const fs::path & text_only_dir) {
    // Text-only FITQ folder must be refused cleanly.
    refuses("vision_config", [&] { (void)fitq_open_vision(text_only_dir.string()); });

    static constexpr size_t D = 16, FF = 32, H = 2, P = 4, PROJ = 24;
    auto build_vision_dir = [&](const fs::path & dir, std::string_view vision_cfg,
                                std::string_view preproc = R"({"image_mean":[0.25,0.5,0.75],"image_std":[0.125,0.25,0.5]})",
                                size_t pos_rows = 4, bool include_tensors = true, bool list_preproc = true) {
        fs::create_directory(dir);
        const std::string cfg = "{\"architectures\":[\"Qwen4MoeForConditionalGeneration\"],\"vision_config\":" +
                                std::string(vision_cfg) + "}";
        write(dir / "config.json", cfg);
        Fields source_files{{"config.json", object({{"bytes", std::to_string(cfg.size())}, {"sha256", quote(sha256(cfg))}})}};
        if (!preproc.empty()) {
            write(dir / "preprocessor_config.json", preproc);
            if (list_preproc) {
                source_files["preprocessor_config.json"] =
                    object({{"bytes", std::to_string(preproc.size())}, {"sha256", quote(sha256(preproc))}});
            }
        }
        struct Pending { Fields fields, parts; };
        std::map<std::string, Pending> pending;
        auto add = [&](const std::string & name, std::string_view kind, const Shape & shape, Fields parts, Fields fields = {}) {
            fields["kind"] = quote(kind);
            fields["layer"] = "-1";
            fields["role"] = quote("vision");
            fields["shape"] = dimensions(shape);
            pending[name] = {std::move(fields), std::move(parts)};
        };
        auto add_bf16 = [&](const std::string & name, const Shape & shape, const std::vector<uint16_t> & vals) {
            add(name, "exact", shape, {{"data", raw(vals)}}, {{"dtype", quote("BF16")}});
        };
        auto add_vec = [&](const std::string & name, size_t n, uint16_t fill = 0) {
            add_bf16(name, {n}, std::vector<uint16_t>(n, fill));
        };
        auto add_int8 = [&](const std::string & name, size_t rows, size_t cols, uint8_t seed) {
            std::vector<uint16_t> scales(rows, 0x3c00);  // 1.0 in fp16
            std::vector<uint8_t> u8(rows * cols);
            for (size_t i = 0; i < u8.size(); ++i) u8[i] = uint8_t((i + seed) % 256);
            add(name, "int8row", {rows, cols}, {{"scale", raw(scales)}, {"u8", raw(u8)}});
        };
        auto add_norm = [&](const std::string & p) { add_vec(p + ".weight", D, 0x3f80); add_vec(p + ".bias", D); };
        auto add_lin = [&](const std::string & p, size_t out, size_t in, uint8_t seed) {
            add_int8(p + ".weight", out, in, seed);
            add_vec(p + ".bias", out);
        };
        if (include_tensors) {
            const std::string vp = "model.visual.";
            // Encode distinct values in t=0 (1.0 = 0x3f80) and t=1 (2.0 = 0x4000) to verify temporal slicing.
            std::vector<uint16_t> pw(D * 3 * 2 * P * P, 0);
            for (size_t oc = 0; oc < D * 3; ++oc)
                for (size_t k = 0; k < P * P; ++k) {
                    pw[(oc * 2 + 0) * P * P + k] = 0x3f80;  // 1.0f
                    pw[(oc * 2 + 1) * P * P + k] = 0x4000;  // 2.0f
                }
            add_bf16(vp + "patch_embed.proj.weight", {D, 3, 2, P, P}, pw);
            add_vec(vp + "patch_embed.proj.bias", D, 0x3f00);  // 0.5f
            add_int8(vp + "pos_embed.weight", pos_rows, D, 7);
            const std::string b = vp + "blocks.0.";
            add_norm(b + "norm1");
            add_norm(b + "norm2");
            add_lin(b + "attn.qkv", 3 * D, D, 11);
            add_lin(b + "attn.proj", D, D, 13);
            add_lin(b + "mlp.linear_fc1", FF, D, 17);
            add_lin(b + "mlp.linear_fc2", D, FF, 19);
            add_norm(vp + "merger.norm");
            add_lin(vp + "merger.linear_fc1", 4 * D, 4 * D, 23);
            add_lin(vp + "merger.linear_fc2", PROJ, 4 * D, 29);
        } else {
            add_vec("dummy.weight", D, 0x3f80);
        }
        std::string payload;
        Fields records, hashes;
        for (auto & [name, rec] : pending) {
            Sha256 hash;
            Fields stored;
            for (const auto & [k, v] : rec.parts) {
                const size_t off = (payload.size() + 63) & ~size_t(63);
                payload.resize(off, '\0');
                payload += v;
                hash.update(v);
                stored[k] = dimensions({off, v.size()});
            }
            rec.fields["parts"] = object(stored);
            records[name] = object(rec.fields);
            hashes[name] = quote(hash.hex());
        }
        const std::string zeros = quote(std::string(64, '0'));
        const Fields meta{
            {"model", object({{"architecture", quote("Qwen4MoeForConditionalGeneration")}})},
            {"names", object({{"embedding", quote("embed")}, {"experts", quote("experts")},
                              {"head", quote("head")}, {"layers", quote("layers.")}})},
            {"signature", zeros}, {"snapshot", quote("1.0")}, {"source_files", object(source_files)},
            {"tensor_sha256", object(hashes)}, {"weights_sha256", zeros},
        };
        Fixture f(object({{"format", quote("FITQ")}, {"meta", object(meta)}, {"tensors", object(records)}, {"version", "1"}}),
                  std::move(payload));
        f.resign();
        f.save(dir / "model.fitq");
    };

    const std::string ok_cfg =
        R"({"depth":1,"hidden_size":16,"intermediate_size":32,"num_heads":2,"patch_size":4,"out_hidden_size":24,"spatial_merge_size":2,"temporal_patch_size":2,"in_channels":3,"num_position_embeddings":4,"hidden_act":"gelu_pytorch_tanh","deepstack_visual_indexes":[]})";
    const auto vis_dir = root / "fitq-vision-ok";
    build_vision_dir(vis_dir, ok_cfg);

    for (const auto & src : {vis_dir.string(), (vis_dir / "model.fitq").string()}) {
        const GgufFile f = fitq_open_vision(src);
        check(f.kv.at("clip.projector_type").str == "qwen3vl_merger" &&
              f.kv.at("clip.vision.block_count").num == 1 &&
              f.kv.at("clip.vision.embedding_length").num == D &&
              f.kv.at("clip.vision.feed_forward_length").num == FF &&
              f.kv.at("clip.vision.attention.head_count").num == H &&
              f.kv.at("clip.vision.patch_size").num == P &&
              f.kv.at("clip.vision.projection_dim").num == PROJ, "vision metadata");
        check(f.kv.at("clip.vision.image_mean").arr == std::vector<double>({0.25, 0.5, 0.75}) &&
              f.kv.at("clip.vision.image_std").arr == std::vector<double>({0.125, 0.25, 0.5}), "vision preprocessor mean/std");
        check(f.tensors.size() == 22, "synthetic 1-block vision tensor count");

        auto as_f32 = [&](const std::string & name) {
            const auto raw_bytes = f.read(f.tensors.at(name));
            check(raw_bytes.size() % 4 == 0, name + ": aligned f32");
            std::vector<float> out(raw_bytes.size() / 4);
            std::memcpy(out.data(), raw_bytes.data(), raw_bytes.size());
            return out;
        };
        const auto p0 = as_f32("v.patch_embd.weight"), p1 = as_f32("v.patch_embd.weight.1");
        check(p0.size() == D * 3 * P * P && std::ranges::all_of(p0, [](float v) { return v == 1.0f; }), "patch t=0 slice");
        check(p1.size() == D * 3 * P * P && std::ranges::all_of(p1, [](float v) { return v == 2.0f; }), "patch t=1 slice");
        const auto pb = as_f32("v.patch_embd.bias");
        check(pb.size() == D && std::ranges::all_of(pb, [](float v) { return v == 0.5f; }), "patch bias");
        const auto qkv = as_f32("v.blk.0.attn_qkv.weight");
        check(qkv.size() == 3 * D * D, "qkv size");
        for (size_t i = 0; i < qkv.size(); ++i) {
            const float expect = float(int((i + 11) % 256) - 128);
            check(qkv[i] == expect, "int8row vision decode mismatch");
        }
    }

    // Hostile / unsupported vision_config and preprocessor_config cases must be refused cleanly.
    auto bad_case = [&](const char * subdir, std::string_view vcfg, std::string_view preproc,
                        size_t pos_rows, bool tensors, std::string_view err) {
        const auto d = root / subdir;
        build_vision_dir(d, vcfg, preproc, pos_rows, tensors);
        refuses(err, [&] { (void)fitq_open_vision(d.string()); });
    };
    bad_case("fitq-vis-deep", R"({"depth":1,"hidden_size":16,"intermediate_size":32,"num_heads":2,"patch_size":4,"out_hidden_size":24,"deepstack_visual_indexes":[0]})",
             "", 4, false, "deepstack");
    bad_case("fitq-vis-nonsq", R"({"depth":1,"hidden_size":16,"intermediate_size":32,"num_heads":2,"patch_size":4,"out_hidden_size":24,"num_position_embeddings":3})",
             "", 3, true, "square");
    bad_case("fitq-vis-empty", ok_cfg, "", 4, false, "no vision tower");
    bad_case("fitq-vis-patch-ovf", R"({"depth":1,"hidden_size":16,"intermediate_size":32,"num_heads":2,"patch_size":512,"out_hidden_size":24})",
             "", 4, false, "vision_config");
    bad_case("fitq-vis-act", R"({"depth":1,"hidden_size":16,"intermediate_size":32,"num_heads":2,"patch_size":4,"out_hidden_size":24,"hidden_act":"gelu"})",
             "", 4, false, "hidden_act");
    bad_case("fitq-vis-eps-uf", R"({"depth":1,"hidden_size":16,"intermediate_size":32,"num_heads":2,"patch_size":4,"out_hidden_size":24,"layer_norm_eps":1e-50})",
             "", 4, false, "layer_norm_eps");
    bad_case("fitq-vis-pp-arr", ok_cfg, "[]", 4, true, "preprocessor_config.json");
    bad_case("fitq-vis-std-uf", ok_cfg, R"({"image_mean":[0.5,0.5,0.5],"image_std":[1e-50,0.5,0.5]})", 4, true, "image_std");
    bad_case("fitq-vis-mean-ovf", ok_cfg, R"({"image_mean":[1e300,0.5,0.5],"image_std":[0.5,0.5,0.5]})", 4, true, "image_mean");

    // Unlisted preprocessor_config.json falls back to folder file; listed & tampered one is refused by SHA-256.
    const auto vis_unlisted = root / "fitq-vision-unlisted-pp";
    build_vision_dir(vis_unlisted, ok_cfg, R"({"image_mean":[0.125,0.25,0.375],"image_std":[0.25,0.5,0.75]})", 4, true, false);
    const GgufFile fu = fitq_open_vision(vis_unlisted.string());
    check(fu.kv.at("clip.vision.image_mean").arr == std::vector<double>({0.125, 0.25, 0.375}) &&
          fu.kv.at("clip.vision.image_std").arr == std::vector<double>({0.25, 0.5, 0.75}), "unlisted vision preprocessor");
    auto bad_pp = read(vis_dir / "preprocessor_config.json");
    bad_pp[bad_pp.find('7')] = '6';
    write(vis_dir / "preprocessor_config.json", bad_pp);
    refuses("meta.source_files.preprocessor_config.json.sha256", [&] { (void)fitq_open_vision(vis_dir.string()); });
}

void check_table_encodings(const fs::path & root) {
    // 1. int8row sharded PLE + unlisted tokenizer.json / chat_template.jinja (aktor-lab v1.0.3 layout).
    {
        const auto fdir = root / "fitq-int8ple", hdir = root / "hf-int8ple";
        const Qwen4Fixture fx(fdir, hdir, {.ple_kind = "int8row", .ple_shards = 2, .list_tokenizer_sidecars = false});
        const MappedGguf model(fdir.string());
        const auto & f = model.file();
        check(f.kv.at("tokenizer.chat_template").str == "{{ messages }}", "unlisted chat_template.jinja loaded");
        check(f.kv.at("tokenizer.ggml.tokens").strs.size() == 512, "unlisted tokenizer.json loaded");
        const auto & ple = f.tensors.at("per_layer_token_embd.weight");
        check(ple.type == GGML_FITQ_INT8ROW && ple.ne == Shape{64, 16}, "int8row sharded PLE metadata");
        check(model.gather_rows("per_layer_token_embd.weight", {}).empty(), "empty PLE gather");
        const auto got = model.gather_rows("per_layer_token_embd.weight", {0, 3, 7, 8, 11, 15});
        check(got.size() == 6 * 64, "int8row PLE gather size");
        const size_t expect[] = {0, 3, 7, 3, 6, 10};
        for (size_t i = 0; i < 6; ++i) {
            const float scale = (expect[i] % 2) ? 2.0f : 1.0f;
            for (size_t c = 0; c < 64; ++c)
                check(got[i * 64 + c] == scale * float((expect[i] + c) % 16), "int8row PLE gather value");
        }
        // Multi-threaded gather path (>= 256 rows) across both positioned shards.
        std::vector<uint64_t> many(300);
        for (size_t i = 0; i < many.size(); ++i) many[i] = i % 16;
        const auto mt = model.gather_rows("per_layer_token_embd.weight", many);
        check(mt.size() == many.size() * 64, "multithreaded PLE gather size");
        for (size_t i = 0; i < many.size(); ++i) {
            const size_t row = size_t(many[i]);
            const size_t idx = row < 8 ? row : (row - 8) + 3;
            const float scale = (idx % 2) ? 2.0f : 1.0f;
            for (size_t c = 0; c < 64; ++c)
                check(mt[i * 64 + c] == scale * float((idx + c) % 16), "multithreaded PLE gather value");
        }
        refuses("out of range", [&] { (void)model.gather_rows("per_layer_token_embd.weight", {16}); });
        // Listed sidecars remain SHA-256 verified.
        auto broken = read(fdir / "tokenizer_config.json");
        broken[broken.find('b')] = 'a';
        write(fdir / "tokenizer_config.json", broken);
        refuses("meta.source_files.tokenizer_config.json.sha256", [&] { MappedGguf bad(fdir.string()); });
    }

    // 2. packedrow token_embd.weight (fitq --table t4).
    {
        const auto fdir = root / "fitq-packedemb", hdir = root / "hf-packedemb";
        const Qwen4Fixture fx(fdir, hdir, {.embed_kind = "packedrow"});
        const fitq::File reader(fdir);
        const MappedGguf model(fdir.string());
        check(model.file().tensors.at("token_embd.weight").type == GGML_FITQ_PACKEDROW, "packedrow embed type");
        const auto got = model.gather_rows("token_embd.weight", {0, 1, 7});
        const auto & rec = reader.record(reader.names().at("embedding"));
        std::vector<float> ref(256);
        const uint64_t rows[] = {0, 1, 7};
        for (size_t i = 0; i < 3; ++i) {
            fitq::decode_row(rec, rows[i], ref);
            check(std::ranges::equal(std::span<const float>(got).subspan(i * 256, 256), ref), "packedrow embed gather");
        }
    }

    // 3. exact BF16, F16 (incl. negative and subnormal), and F32 for both embed_tokens and sharded PLE.
    struct ExactCase {
        const char * tag;
        const char * dtype;
        uint32_t ggml;
        float (*expected)(size_t idx);
    };
    const ExactCase exact_cases[] = {
        {"bf16", "BF16", GGML_BF16, [](size_t idx) { return float(int(idx % 16) - 4) * 0.5f; }},
        {"f16", "F16", GGML_F16, [](size_t idx) {
            static constexpr float kVals[] = {0.f, 0.5f, -0.5f, 1.f, -1.f, 1.f / 16777216.f, 1.5f, 2.f};
            return kVals[idx % std::size(kVals)];
        }},
        {"f32", "F32", GGML_F32, [](size_t idx) { return float(int(idx % 16) - 4) * 0.25f; }},
    };
    for (const auto & c : exact_cases) {
        const auto fdir = root / (std::string("fitq-exact-") + c.tag);
        const auto hdir = root / (std::string("hf-exact-") + c.tag);
        const Qwen4Fixture fx(fdir, hdir, {.embed_kind = "exact", .ple_kind = "exact", .table_dtype = c.dtype, .ple_shards = 2});
        const MappedGguf model(fdir.string());
        check(model.file().tensors.at("token_embd.weight").type == c.ggml, std::string("exact embed type ") + c.tag);
        check(model.file().tensors.at("per_layer_token_embd.weight").type == c.ggml, std::string("exact PLE type ") + c.tag);
        const auto eg = model.gather_rows("token_embd.weight", {0, 5, 7});
        const size_t erows[] = {0, 5, 7};
        for (size_t i = 0; i < 3; ++i)
            for (size_t col = 0; col < 256; ++col)
                check(eg[i * 256 + col] == c.expected(erows[i] + col), std::string("exact embed gather ") + c.tag);
        const auto pg = model.gather_rows("per_layer_token_embd.weight", {0, 5, 8, 13});
        const size_t pidx[] = {0, 5, 3, 8};
        for (size_t i = 0; i < 4; ++i)
            for (size_t col = 0; col < 64; ++col)
                check(pg[i * 64 + col] == c.expected(pidx[i] + col), std::string("exact PLE gather ") + c.tag);
    }

    // 4. Direct decode_exact_row F16 edge bits (-0.0, -2^-24, +Inf, -Inf, NaN) and decoder refusals.
    {
        fitq::Record f16_rec;
        f16_rec.name = "edge_f16";
        f16_rec.kind = "exact";
        f16_rec.dtype = "F16";
        f16_rec.shape = {1, 5};
        const uint16_t bits[5] = {0x8000, 0x8001, 0x7c00, 0xfc00, 0x7e00};
        uint8_t bytes[10];
        std::memcpy(bytes, bits, sizeof bytes);
        float out[5] = {};
        fitq::decode_exact_row(f16_rec, bytes, out);
        check(out[0] == 0.f && std::signbit(out[0]), "F16 -0.0");
        check(out[1] == -1.f / 16777216.f, "F16 -2^-24 subnormal");
        check(std::isinf(out[2]) && !std::signbit(out[2]), "F16 +Inf");
        check(std::isinf(out[3]) && std::signbit(out[3]), "F16 -Inf");
        check(std::isnan(out[4]), "F16 NaN");
        refuses("wrong F16 row byte count", [&] { fitq::decode_exact_row(f16_rec, std::span<const uint8_t>(bytes, 9), out); });
        f16_rec.dtype = "I64";
        refuses("expected exact BF16, F16, or F32", [&] { fitq::decode_exact_row(f16_rec, bytes, out); });
        f16_rec.kind = "int8row";
        refuses("expected a 2-D exact table", [&] { fitq::decode_exact_row(f16_rec, bytes, out); });
        refuses("wrong int8row byte count", [&] {
            fitq::decode_int8_row(f16_rec, std::span<const uint8_t>(bytes, 1), std::span<const uint8_t>(bytes, 5), out);
        });
    }

    // 5. Mixed-kind and mixed-dtype PLE shards must be refused cleanly.
    {
        const auto fdir = root / "fitq-mixed-kind", hdir = root / "hf-mixed-kind";
        const Qwen4Fixture fx(fdir, hdir, {.ple_kind = "int8row", .ple_shard1_kind = "packedrow", .ple_shards = 2});
        refuses("inconsistent row table kind or width", [&] { MappedGguf bad(fdir.string()); });
    }
    {
        const auto fdir = root / "fitq-mixed-dtype", hdir = root / "hf-mixed-dtype";
        const Qwen4Fixture fx(fdir, hdir, {.ple_kind = "exact", .table_dtype = "BF16", .ple_shard1_dtype = "F32", .ple_shards = 2});
        refuses("inconsistent row table kind or width", [&] { MappedGguf bad(fdir.string()); });
    }
}

void check_tiktoken_tokenizer(const fs::path & root) {
    // 1. Synthetic tiktoken.model-only FITQ folder (no tokenizer.json, no chat_template.jinja).
    const auto fdir = root / "fitq-tiktoken", hdir = root / "hf-tiktoken";
    const Qwen4Fixture fx(fdir, hdir, {.use_tiktoken = true});
    const MappedGguf model(fdir.string());
    const auto & f = model.file();
    check(f.kv.at("tqllm.tokenizer.tiktoken_ranks").num == 1, "tiktoken_ranks metadata flag");
    check(f.kv.at("tokenizer.ggml.merges").strs.empty(), "tiktoken merges empty");
    check(!f.kv.contains("tokenizer.chat_template"), "no chat_template when absent");

    Tokenizer tok;
    tok.load(tokenizer_for(fdir.string(), ""));
    check(tok.eos_id() == 501, "tiktoken eos_id");
    check(tok.special_id("<|endoftext|>") == 500 && tok.special_id("<|im_end|>") == 501 &&
          tok.special_id("<tool>") == 502, "tiktoken added_tokens_decoder specials");

    // Multi-step rank-ordered BPE: "abcd" merges "ab"(10) before "bc"(12), then "abc"(15) + "d"(3);
    // "aaa" breaks ties leftmost: "aa"(8) + "a"(0).
    check(tok.encode("abcd") == std::vector<uint32_t>({15, 3}), "tiktoken rank-ordered BPE");
    check(tok.encode("aaa") == std::vector<uint32_t>({8, 0}), "tiktoken leftmost tie-break");
    // Space prefix (0x20 -> GPT-2 byte-to-unicode) + multi-byte UTF-8 ("\xc3\xa9").
    check(tok.encode(" cd") == std::vector<uint32_t>({20}), "tiktoken space piece");
    check(tok.encode("\xc3\xa9") == std::vector<uint32_t>({25}), "tiktoken utf-8 piece");
    check(tok.encode("<|im_end|>abcd<tool>") == std::vector<uint32_t>({501, 15, 3, 502}), "tiktoken specials + BPE");
    check(tok.warm_cache(1) >= 13, "tiktoken warm_cache");

    std::vector<std::pair<uint32_t, uint32_t>> offsets;
    const auto with_off = tok.encode("abcd cd\xc3\xa9<|im_end|>", Tokenizer::Specials::all, &offsets);
    check(with_off == std::vector<uint32_t>({15, 3, 20, 25, 501}), "tiktoken encode with offsets");
    const std::vector<std::pair<uint32_t, uint32_t>> expect_off = {{0, 3}, {3, 4}, {4, 7}, {7, 9}, {9, 19}};
    check(offsets == expect_off, "tiktoken byte offsets");
    check(tok.decode({15, 3, 20, 25, 501}) == "abcd cd\xc3\xa9", "tiktoken decode");

    // Reusing the same Tokenizer instance on a tokenizer.json folder resets tiktoken_ranks_.
    tok.load(tokenizer_for((root / "fitq").string(), ""));
    check(tok.encode("ab") == std::vector<uint32_t>({0, 1}), "reload resets tiktoken_ranks_");

    // 2. Listed tiktoken.model remains SHA-256 verified.
    auto broken = read(fdir / "tiktoken.model");
    broken[0] = broken[0] == 'Y' ? 'Z' : 'Y';
    write(fdir / "tiktoken.model", broken);
    refuses("meta.source_files.tiktoken.model.sha256", [&] { MappedGguf bad(fdir.string()); });

    // 3. Malformed tiktoken.model refusals.
    const std::pair<const char *, std::pair<const char *, const char *>> bad_tt[] = {
        {"bad-b64", {"!!!! 0\n", "invalid base64"}},
        {"bad-pad", {"YQ=A 0\n", "invalid base64"}},
        {"pad-bits1", {"YR== 0\n", "invalid base64"}},
        {"pad-bits2", {"YWB= 0\n", "invalid base64"}},
        {"mid-pad", {"YQ==YQ== 0\n", "invalid base64"}},
        {"bad-line", {"YQ==\n", "malformed line"}},
        {"extra-sp", {"YQ==  0\n", "malformed line"}},
        {"neg-rank", {"YQ== -1\n", "invalid token rank"}},
        {"ovf-rank", {"YQ== 99999999999999999999999999\n", "invalid token rank"}},
        {"dup-rank", {"YQ== 0\nYg== 0\n", "duplicate token rank"}},
        {"oob-rank", {"YQ== 512\n", "invalid token rank"}},
        {"empty-tt", {"\n\r\n", "empty tiktoken.model"}},
    };
    for (const auto & [tag, spec] : bad_tt) {
        const auto bf = root / (std::string("fitq-tt-") + tag), bh = root / (std::string("hf-tt-") + tag);
        const Qwen4Fixture bfx(bf, bh, {.use_tiktoken = true, .tiktoken_override = spec.first});
        refuses(spec.second, [&] { MappedGguf bad(bf.string()); });
    }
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
    check_vision(temp.path, fitq_dir);
    check_table_encodings(temp.path);
    check_tiktoken_tokenizer(temp.path);
    if (const char * dir = std::getenv("FITQ_MODEL_DIR"); dir && *dir) real_check(dir);
    else std::cout << "FITQ_MODEL_DIR unset: real folder check skipped\n";
    std::cout << "fitq-view: " << model.file().tensors.size() << " synthetic tensors OK\n";
} catch (const std::exception & e) {
    std::cerr << "fitq-view: " << e.what() << '\n';
    return 1;
}
