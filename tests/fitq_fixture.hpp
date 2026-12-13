#pragma once

#include "fitq_codec.hpp"
#include "fitq_sha256.hpp"
#include "nlohmann/json.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>

namespace fitq_test {

namespace fs = std::filesystem;
using tqllm::fitq::Sha256;

inline void check(bool ok, const std::string & message) {
    if (!ok) throw std::runtime_error(message);
}

template<class Open>
void refuses(std::string_view field, Open open) {
    try {
        open();
    } catch (const std::runtime_error & e) {
        check(std::string_view(e.what()).find(field) != std::string_view::npos,
              "expected refusal naming " + std::string(field) + ", got: " + e.what());
        return;
    }
    throw std::runtime_error("accepted invalid " + std::string(field));
}

struct TempFolder {
    fs::path path = fs::temp_directory_path() /
        ("tqllm-fitq-format-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    TempFolder() { check(fs::create_directory(path), "cannot create test directory"); }
    ~TempFolder() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

inline std::string read(const fs::path & path) {
    std::ifstream in(path, std::ios::binary);
    check(in.is_open(), "cannot read " + path.string());
    return {std::istreambuf_iterator<char>(in), {}};
}

inline void write(const fs::path & path, std::string_view bytes) {
    std::ofstream out(path, std::ios::binary);
    check(bool(out.write(bytes.data(), bytes.size())), "cannot write " + path.string());
}

template<class Data>
std::string sha256(const Data & data) {
    Sha256 sha;
    sha.update(data);
    return sha.hex();
}

struct Fixture {
    std::string prefix, text, payload;

    Fixture(std::string header, std::string bytes)
        : prefix(16, '\0'), text(std::move(header)), payload(std::move(bytes)) {
        prefix.replace(0, 5, "FITQ\1");
    }

    explicit Fixture(const fs::path & path) {
        const auto bytes = read(path);
        prefix = bytes.substr(0, 16);
        uint64_t header_size = 0;
        for (int i = 0; i < 8; ++i) header_size |= uint64_t(uint8_t(prefix[8 + i])) << (8 * i);
        text = bytes.substr(16, header_size);
        text.resize(text.find_last_not_of(' ') + 1);
        payload = bytes.substr(16 + header_size);
    }

    void save(const fs::path & path) const {
        const uint64_t header_size = ((16 + text.size() + 63) & ~uint64_t(63)) - 16;
        auto pre = prefix;
        for (int i = 0; i < 8; ++i) pre[8 + i] = char(header_size >> (8 * i));
        write(path, pre + text + std::string(header_size - text.size(), ' ') + payload);
    }

    size_t at(std::string_view marker) const {
        const auto pos = text.find(marker);
        check(pos != std::string::npos, "mutation fixture missing " + std::string(marker));
        return pos;
    }

    size_t after(std::string_view marker) const { return at(marker) + marker.size(); }

    void replace(std::string_view from, std::string_view to) {
        text.replace(at(from), from.size(), to);
    }

    void resign(bool refresh_weights = true) {
        if (refresh_weights) {
            const auto begin = after(R"("tensor_sha256":)");
            const auto tensors = after(R"(},"tensors":)");
            constexpr std::string_view weights_prefix = R"(,"weights_sha256":")";
            const auto hash_end = text.find(weights_prefix, begin);
            const auto records_end = text.rfind(R"(,"version":)");
            Sha256 weights;
            weights.update(R"({"tensor_sha256":)");
            weights.update(std::string_view(text).substr(begin, hash_end - begin));
            weights.update(R"(,"tensors":)");
            weights.update(std::string_view(text).substr(tensors, records_end - tensors));
            weights.update("}");
            text.replace(hash_end + weights_prefix.size(), 64, weights.hex());
        }
        const auto signature = after(R"("signature":")");
        text.replace(signature, 64, 64, '0');
        text.replace(signature, 64, sha256(text));
    }

    void rehash_tensor(const std::string & name) {
        const auto header = tqllm::parse_json(text);
        Sha256 hash;
        for (const auto & [_, range] : header.get("tensors")->get(name)->get("parts")->obj) {
            hash.update(std::string_view(payload).substr(size_t(range.arr[0].num), size_t(range.arr[1].num)));
        }
        text.replace(after("\"" + name + "\":\""), 64, hash.hex());
        resign();
    }

    size_t part_offset(const std::string & name, const std::string & part) const {
        const auto header = tqllm::parse_json(text);
        return size_t(header.get("tensors")->get(name)->get("parts")->get(part)->arr[0].num);
    }
};

using Fields = std::map<std::string, std::string>;
using Shape = std::vector<uint64_t>;

inline std::string quote(std::string_view s) { return "\"" + std::string(s) + "\""; }

inline std::string object(const Fields & fields) {
    std::string out = "{";
    for (const auto & [k, v] : fields) out += (out.size() == 1 ? "" : ",") + quote(k) + ":" + v;
    return out + "}";
}

inline std::string dimensions(const Shape & shape) {
    std::string out = "[";
    for (auto dim : shape) out += (out.size() == 1 ? "" : ",") + std::to_string(dim);
    return out + "]";
}

template<class T>
std::string raw(const std::vector<T> & values) {
    return {reinterpret_cast<const char *>(values.data()), values.size() * sizeof(T)};
}

struct Qwen4FixtureOptions {
    size_t head_width = 256;
    size_t embed_width = 256;
    size_t a_log_len = 4;
    size_t dt_bias_len = 4;
    size_t ssm_norm_len = 32;
    std::string_view embed_kind = "int8row";
    std::string_view ple_kind = "packedrow";
    std::string_view ple_shard1_kind = "";
    std::string_view table_dtype = "BF16";
    std::string_view ple_shard1_dtype = "";
    size_t ple_shards = 1;
    bool list_tokenizer_sidecars = true;
    bool use_tiktoken = false;
    std::string tiktoken_override;
};

// Emit both storage encodings from the same shapes. Dense weights are synthetic
// in each encoding; the two row tables and all exact tensors have shared values.
class Qwen4Fixture {
public:
    Qwen4Fixture(const fs::path & fitq, const fs::path & hf, Qwen4FixtureOptions opt = {}) : opt_(opt) {
        fs::create_directory(fitq);
        fs::create_directory(hf);
        constexpr std::string_view config = R"({
          "architectures":["Qwen4MoeForConditionalGeneration"],"image_token_id":3,
          "text_config":{
            "num_hidden_layers":2,"hidden_size":256,"vocab_size":512,"max_position_embeddings":4096,
            "num_attention_heads":4,"num_key_value_heads":1,"head_dim":64,"rms_norm_eps":0.000001,
            "num_experts":4,"num_experts_per_tok":2,"moe_intermediate_size":64,"shared_expert_intermediate_size":64,
            "linear_conv_kernel_dim":4,"linear_num_key_heads":2,"linear_num_value_heads":4,
            "linear_key_head_dim":32,"linear_value_head_dim":32,"full_attention_interval":2,
            "hc_count":2,"hc_lowrank":32,"indexer_n_heads":2,"indexer_head_dim":64,
            "indexer_budget":128,"indexer_compress_ratio":4,"layer_types":["linear_attention","full_attention"],
            "ngram_size":3,"heads_per_ngram":1,"ple_conv_kernel_size":4,"ple_layer_ids":[1],"eos_token_id":1,
            "rope_parameters":{"rope_theta":10000000,"partial_rotary_factor":0.25,"mrope_section":[3,3,2]}
          }
        })";
        std::map<std::string, std::string> sidecars{
            {"config.json", std::string(config)},
        };
        if (opt_.use_tiktoken) {
            // Single bytes ('a'=0,'b'=1,'c'=2,'d'=3,' '=4,0xc3=5,0xa9=6) + multi-byte merges with CRLF endings:
            // "aa"=8, "ab"=10, "bc"=12, "abc"=15, " c"=18, " cd"=20, "\xc3\xa9"=25.
            const std::string default_tt =
                "YQ== 0\r\nYg== 1\r\nYw== 2\r\nZA== 3\r\nIA== 4\r\nww== 5\r\nqQ== 6\r\n"
                "YWE= 8\r\nYWI= 10\r\nYmM= 12\r\nYWJj 15\r\nIGM= 18\r\nIGNk 20\r\nw6k= 25\r\n";
            sidecars["tiktoken.model"] = opt_.tiktoken_override.empty() ? default_tt : opt_.tiktoken_override;
            sidecars["tokenizer_config.json"] =
                R"({"eos_token":"<|im_end|>","pad_token":"<|endoftext|>","added_tokens_decoder":{)"
                R"("500":{"content":"<|endoftext|>","special":true},)"
                R"("501":{"content":"<|im_end|>","special":true},)"
                R"("502":{"content":"<tool>","special":false}}})";
        } else {
            sidecars["tokenizer.json"] = R"({"model":{"vocab":{"a":0,"b":1},"merges":[]},"added_tokens":[]})";
            sidecars["tokenizer_config.json"] = R"({"eos_token":"b"})";
            sidecars["chat_template.jinja"] = "{{ messages }}";
        }
        Fields source_files;
        for (const auto & [name, text] : sidecars) {
            write(fitq / name, text);
            write(hf / name, text);
            if (!opt_.list_tokenizer_sidecars && (name == "tokenizer.json" || name == "chat_template.jinja")) continue;
            source_files[name] = object({{"bytes", std::to_string(text.size())}, {"sha256", quote(sha256(text))}});
        }

        const std::string p = "model.language_model.";
        table(p + "embed_tokens.weight", 512, opt_.embed_width, opt_.embed_kind, opt_.table_dtype, -1);
        matrix("lm_head.weight", 512, opt_.head_width, "", -1, 1);
        const std::string trunk = p + "hyper_connection_mixer.";
        exact(trunk + "input_mix_weight_down.weight", {32, 512}, -1);
        exact(trunk + "input_mix_weight_up.weight", {512, 32}, -1);
        exact(trunk + "hc_norm.weight", {512}, -1);
        block(p + "layers.0.", 0, false);
        block(p + "layers.1.", 1, true);
        ple(p + "layers.0.ple.");
        block("mtp.layers.0.", 2, true);
        matrix("mtp.fc_embedding.weight", 256, 256, "t4", 2);
        matrix("mtp.fc_hidden.weight", 256, 256, "t4", 2, 64, true, 13);
        exact("mtp.pre_fc_norm_embedding.weight", {256}, 2);
        exact("mtp.pre_fc_norm_hidden.weight", {512}, 2);
        for (const char * name : {"input_mix_weight_down", "input_mix_weight_up"}) {
            const std::string n = std::string("mtp.hyper_connection_mixer.") + name + ".weight";
            const bool down = std::string_view(name).ends_with("down");
            exact(n, down ? Shape{32, 512} : Shape{512, 32}, 2, "BF16", true);
        }
        exact("mtp.hyper_connection_mixer.hc_norm.weight", {512}, 2);

        std::string payload;
        Fields records, hashes;
        for (auto & [name, rec] : records_) {
            Fields ranges;
            Sha256 hash;
            for (const auto & [key, data] : rec.parts) {
                payload.resize((payload.size() + 63) & ~size_t(63), '\0');
                ranges[key] = dimensions({payload.size(), data.size()});
                payload += data;
                hash.update(data);
            }
            rec.fields["parts"] = object(ranges);
            records[name] = object(rec.fields);
            hashes[name] = quote(hash.hex());
        }
        const std::string zeros = quote(std::string(64, '0'));
        const Fields meta{
            {"names", object({{"embedding", quote(p + "embed_tokens.weight")}, {"experts", quote("mlp.experts")},
                              {"head", quote("lm_head.weight")}, {"layers", quote(p + "layers.")}})},
            {"signature", zeros}, {"snapshot", quote("1.0")}, {"source_files", object(source_files)},
            {"tensor_sha256", object(hashes)}, {"weights_sha256", zeros},
        };
        Fixture f(object({{"format", quote("FITQ")}, {"meta", object(meta)}, {"tensors", object(records)}, {"version", "1"}}),
                  std::move(payload));
        f.resign();
        f.save(fitq / "model.fitq");

        auto header = object(hf_header_);
        header.resize((header.size() + 7) & ~size_t(7), ' ');
        write(hf / "model.safetensors", raw(std::vector<uint64_t>{header.size()}) + header + hf_data_);
    }

private:
    Qwen4FixtureOptions opt_;
    struct Record { Fields fields, parts; };
    std::map<std::string, Record> records_;
    Fields hf_header_;
    std::string hf_data_;

    void record(const std::string & name, std::string_view kind, const Shape & shape, int layer,
                Fields parts, Fields fields = {}) {
        fields["kind"] = quote(kind);
        fields["layer"] = std::to_string(layer);
        fields["role"] = quote("fixture");
        fields["shape"] = dimensions(shape);
        records_[name] = {std::move(fields), std::move(parts)};
    }

    void hf(const std::string & name, std::string_view dtype, const Shape & shape, const std::string & data) {
        hf_header_[name] = object({{"dtype", quote(dtype)}, {"shape", dimensions(shape)},
                                  {"data_offsets", dimensions({hf_data_.size(), hf_data_.size() + data.size()})}});
        hf_data_ += data;
    }

    void affine(const std::string & name, Shape shape, const std::vector<uint32_t> & codes = {},
                const std::vector<uint16_t> & biases = {}) {
        size_t count = 1;
        for (auto dim : shape) count *= dim;
        shape.back() /= 8;
        hf(name + ".weight", "U32", shape, codes.empty() ? std::string(count / 2, '\0') : raw(codes));
        shape.back() /= 4;
        hf(name + ".scales", "BF16", shape, raw(std::vector<uint16_t>(count / 32, 0x3f80)));
        hf(name + ".biases", "BF16", shape, biases.empty() ? std::string(count / 16, '\0') : raw(biases));
    }

    void exact(const std::string & name, const Shape & shape, int layer,
               std::string_view dtype = "BF16", bool hf_affine = false) {
        size_t count = 1;
        for (auto dim : shape) count *= dim;
        std::string data;
        std::vector<uint16_t> bias;
        if (dtype == "BF16") {
            std::vector<uint16_t> values(count, 0x3f80);
            const bool indexer = name.ends_with("index_qk_proj.weight");
            if (indexer) bias.resize(count / 32);
            if (indexer || name.ends_with("in_proj_a.weight")) {
                for (size_t r = 0; r < shape[0]; ++r) {
                    const auto value = uint16_t(0x3f80 + r);
                    std::fill_n(values.begin() + r * shape[1], shape[1], value);
                    if (indexer) std::fill_n(bias.begin() + r * shape[1] / 32, shape[1] / 32, value);
                }
            }
            data = raw(values);
        } else {
            data = raw(std::vector<float>(count, 1.0f));
        }
        record(name, "exact", shape, layer, {{"data", data}}, {{"dtype", quote(dtype)}});
        if (hf_affine || !bias.empty()) affine(name.substr(0, name.size() - 7), shape, {}, bias);
        else if (shape.size() == 3 && name.ends_with("conv1d.weight")) hf(name, dtype, {shape[0], shape[2]}, data);
        else hf(name, dtype, shape, data);
    }

    static Fields code_fields(std::string_view code) {
        const auto & c = *tqllm::fitq::find_code(code);
        char decimal[32];
        const auto result = std::to_chars(decimal, decimal + sizeof decimal, double(c.centre));
        std::string centre(decimal, result.ptr);
        if (centre.find('.') == std::string::npos) centre += ".0";
        return {{"L", std::to_string(c.state_bits)}, {"V", "4"}, {"centre", centre},
                {"code", quote(code)}, {"effort", quote("1x")}, {"kS", std::to_string(c.step_bits)}, {"unit", "0.5"}};
    }

    void matrix(const std::string & name, size_t rows, size_t cols, std::string_view code,
                int layer, size_t rot_out = 64, bool hf_dense = true, unsigned seed = 0) {
        // A malformed head width can use identity rotation so alignment is the only shape error.
        const size_t rot_in = cols % 64 == 0 ? 64 : 1;
        auto fields = code.empty() ? Fields{} : code_fields(code);
        fields["rot_in"] = std::to_string(rot_in);
        fields["rot_out"] = std::to_string(rot_out);
        fields["sign_in"] = "null";
        if (rot_in > 1) {
            const std::string sign = name + ".in_signs";
            record(sign, "signs", {cols}, layer, {{"bits", std::string(cols / 8, char(1 + seed))}},
                   {{"block", "64"}, {"n", std::to_string(cols)}});
            fields["sign_in"] = quote(sign);
        }
        std::vector<uint16_t> scales(rows);
        for (size_t r = 0; r < rows; ++r) scales[r] = uint16_t(0x3c00 + r);
        Fields parts{{"s_row", raw(scales)}};
        if (rot_out > 1) {
            auto & bits = parts["out_signs"];
            bits.resize(rows / 8);
            for (size_t i = 0; i < bits.size(); ++i) bits[i] = char(seed + i);
        }
        const size_t tile_bytes = code.empty() ? 256 : tqllm::fitq::ring_bytes(*tqllm::fitq::find_code(code), 256);
        auto & stream = parts[code.empty() ? "u8" : "streams"];
        stream.resize(rows * cols / 256 * tile_bytes);
        for (size_t i = 0; i < stream.size(); ++i) stream[i] = char((i / tile_bytes + seed) % 251);
        record(name, code.empty() ? "plain8" : "packed", {rows, cols}, layer, parts, std::move(fields));
        if (hf_dense && cols % 32 == 0) affine(name.substr(0, name.size() - 7), {rows, cols});
    }

    void table(const std::string & name, size_t rows, size_t cols, std::string_view kind, std::string_view dtype,
               int layer, size_t row_bias = 0) {
        const bool default_hf = opt_.ple_shards == 1 && opt_.embed_kind == "int8row" && opt_.ple_kind == "packedrow";
        if (kind == "exact") {
            std::string data;
            if (dtype == "BF16") {
                std::vector<uint16_t> vals(rows * cols);
                for (size_t r = 0; r < rows; ++r) {
                    for (size_t c = 0; c < cols; ++c) {
                        const float f = float(int((r + row_bias + c) % 16) - 4) * 0.5f;
                        uint32_t u; std::memcpy(&u, &f, 4);
                        vals[r * cols + c] = uint16_t(u >> 16);
                    }
                }
                data = raw(vals);
            } else if (dtype == "F16") {
                // Exact IEEE binary16 values: 0, 0.5, -0.5, 1.0, -1.0, smallest subnormal (2^-24), 1.5, 2.0.
                static constexpr uint16_t kF16[] = {0x0000, 0x3800, 0xb800, 0x3c00, 0xbc00, 0x0001, 0x3e00, 0x4000};
                std::vector<uint16_t> vals(rows * cols);
                for (size_t r = 0; r < rows; ++r)
                    for (size_t c = 0; c < cols; ++c)
                        vals[r * cols + c] = kF16[(r + row_bias + c) % std::size(kF16)];
                data = raw(vals);
            } else {
                std::vector<float> vals(rows * cols);
                for (size_t r = 0; r < rows; ++r)
                    for (size_t c = 0; c < cols; ++c)
                        vals[r * cols + c] = float(int((r + row_bias + c) % 16) - 4) * 0.25f;
                data = raw(vals);
            }
            record(name, "exact", {rows, cols}, layer, {{"data", std::move(data)}}, {{"dtype", quote(dtype)}});
            return;
        }
        const bool packed = kind == "packedrow";
        std::vector<uint16_t> scales(rows, 0x3c00), bias(rows * cols / 32);
        std::vector<uint32_t> codes(rows * cols / 8);
        std::string stream;
        Fields fields;
        if (packed) {
            fields = code_fields("t4");
            stream.resize(rows * tqllm::fitq::row_stream_bytes(*tqllm::fitq::find_code("t4"), cols));
            for (size_t r = 0; r < rows; ++r) {
                if ((r + row_bias) % 2) scales[r] = 0x4000;
                for (size_t g = 0; g < cols / 32; ++g) bias[r * cols / 32 + g] = (r + row_bias) % 2 ? 0xc1e4 : 0xc164;
            }
        } else if (default_hf) {
            for (size_t r = 0; r < rows; ++r) {
                stream.append(cols, char(128 + (r + row_bias) % 16));
                for (size_t g = 0; g < cols / 8; ++g) codes[r * cols / 8 + g] = uint32_t((r + row_bias) % 16) * 0x11111111u;
            }
        } else {
            stream.resize(rows * cols);
            for (size_t r = 0; r < rows; ++r) {
                if ((r + row_bias) % 2) scales[r] = 0x4000;  // 2.0 in fp16
                for (size_t c = 0; c < cols; ++c) stream[r * cols + c] = char(128 + (r + row_bias + c) % 16);
            }
        }
        record(name, packed ? "packedrow" : "int8row", {rows, cols}, layer,
               {{"scale", raw(scales)}, {packed ? "streams" : "u8", std::move(stream)}}, std::move(fields));
        if (default_hf) affine(name.substr(0, name.size() - 7), {rows, cols}, codes, bias);
    }

    void ple(const std::string & s) {
        exact(s + "conv1d.weight", {512, 1, 4}, 0);
        exact(s + "key_proj.weight", {512, 256}, 0);
        exact(s + "value_proj.weight", {256, 256}, 0);
        for (const char * n : {"conv", "key", "query"}) exact(s + "norm_" + n + ".weight", {512}, 0);
        const auto p = s + "ple_embedding.";
        for (size_t i = 0; i < opt_.ple_shards; ++i) {
            const auto kind = (i == 1 && !opt_.ple_shard1_kind.empty()) ? opt_.ple_shard1_kind : opt_.ple_kind;
            const auto dtype = (i == 1 && !opt_.ple_shard1_dtype.empty()) ? opt_.ple_shard1_dtype : opt_.table_dtype;
            table(p + "ngram_embedding.shard_" + std::to_string(i) + ".weight", 8, 64, kind, dtype, 0, i * 3);
        }
        const auto ints = [&](const char * name, const std::vector<int64_t> & v) {
            record(p + name, "exact", {v.size()}, 0, {{"data", raw(v)}}, {{"dtype", quote("I64")}});
            hf(p + name, "I64", {v.size()}, raw(v));
        };
        ints("layer_multipliers", {11, 17, 23});
        ints("ngram_heads_offsets", {0, 4});
        ints("ngram_heads_vocab_sizes", {4, 4});
    }

    void block(const std::string & s, int layer, bool full) {
        const bool mtp = layer == 2;
        for (const char * part : {"attn", "mlp"}) {
            const std::string p = s + part + "_hyper_connection.";
            exact(p + "input_mix_weight_down.weight", {32, 512}, layer, "BF16", mtp);
            exact(p + "input_mix_weight_up.weight", {512, 32}, layer, "BF16", mtp);
            exact(p + "block_inject_weight.weight", {2, 512}, layer, "BF16", mtp);
            exact(p + "hc_norm.weight", {512}, layer);
        }
        if (full) {
            const auto p = s + "self_attn.";
            matrix(p + "q_proj.weight", 512, 256, mtp ? "t4" : "t6", layer);
            matrix(p + "o_proj.weight", 256, 256, mtp ? "t4" : "", layer);
            for (const char * kv : {"k", "v"}) {
                const auto n = p + kv + "_proj.weight";
                if (mtp) matrix(n, 64, 256, "t4", layer);
                else exact(n, {64, 256}, layer, "BF16", true);
            }
            exact(p + "q_norm.weight", {64}, layer);
            exact(p + "k_norm.weight", {64}, layer);
            const auto qk = p + "indexer.index_qk_proj.weight";
            if (mtp) matrix(qk, 192, 256, "t4", layer);
            else exact(qk, {192, 256}, layer);
            exact(p + "indexer.q_layernorm.weight", {64}, layer);
            exact(p + "indexer.k_layernorm.weight", {64}, layer);
        } else {
            const auto p = s + "linear_attn.";
            matrix(p + "in_proj_qkv.weight", 256, 256, "t6", layer);
            matrix(p + "in_proj_z.weight", 128, 256, "t6", layer);
            matrix(p + "out_proj.weight", 256, 128, "", layer);
            exact(p + "in_proj_a.weight", {4, 256}, layer);
            exact(p + "in_proj_b.weight", {4, 256}, layer);
            exact(p + "A_log", {opt_.a_log_len}, layer);
            exact(p + "dt_bias", {opt_.dt_bias_len}, layer, "F32");
            exact(p + "conv1d.weight", {256, 1, 4}, layer);
            exact(p + "norm.weight", {opt_.ssm_norm_len}, layer);
        }
        exact(s + "mlp.gate.weight", {4, 256}, layer);
        exact(s + "mlp.shared_expert_gate.weight", {1, 256}, layer);
        for (const std::string proj : {"gate_proj", "up_proj", "down_proj"}) {
            const auto n = s + "mlp.shared_expert." + proj + ".weight";
            const size_t rows = proj == "down_proj" ? 256 : 64, cols = proj == "down_proj" ? 64 : 256;
            if (mtp) matrix(n, rows, cols, "t4", layer);
            else exact(n, {rows, cols}, layer, "BF16", true);
            affine(s + "mlp.switch_mlp." + proj, {4, rows, cols});
        }
        constexpr std::string_view codes[] = {"t3", "t3p5", "t4", "t5"};
        for (unsigned e = 0; e < 4; ++e) {
            const auto p = s + "mlp.experts." + std::to_string(e) + ".";
            matrix(p + "gate_up", 128, 256, mtp ? "t4" : codes[e], layer, 64, false, e);
            matrix(p + "down", 256, 64, mtp ? "t4" : codes[3 - e], layer, 64, false, e);
        }
    }
};

} // namespace fitq_test
