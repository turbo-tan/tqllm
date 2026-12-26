// Damaged model, tokenizer and state files: each is refused with an exception or read, never a crash and never a large
// allocation for a small file. Named cases first, then random damage to small valid files (fixed seeds). No GPU.
// An argument multiplies the random rounds (a long run under the address checker).
#include "fitq_codec.hpp"
#include "fitq_file.hpp"
#include "fitq_mat.hpp"
#include "gguf.hpp"
#include "hf/hf_folder.hpp"
#include "hf_test_util.hpp"
#include "kv/conversation_state.hpp"
#include "os_file.hpp"
#include "safetensors.hpp"
#include "tqllm/tokenizer.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <new>
#include <random>
#include <string>
#include <utility>

namespace { size_t largest = 0; constexpr size_t kLimit = size_t(128) << 20; }
void * operator new(size_t n) {  // every file here is below 16 MB; the largest table of an accepted file takes 64 to 80 MB
    if (n > largest) largest = n;
    void * p = n > kLimit ? nullptr : std::malloc(n ? n : 1);
    if (!p) throw std::bad_alloc();
    return p;
}
void operator delete(void * p) noexcept { std::free(p); }
void operator delete(void * p, size_t) noexcept { std::free(p); }

namespace {
namespace fs = std::filesystem;
using S = std::string;
int failures = 0;
void check(bool ok, const S & what) { if (!ok) { std::printf("FAIL: %s\n", what.c_str()); ++failures; } }
template <class T> void put(S & o, T v) { o.append(reinterpret_cast<const char *>(&v), sizeof v); }
void str(S & o, const S & s) { put<uint64_t>(o, s.size()); o += s; }

fs::path dir;
void write(const fs::path & p, const S & bytes) { std::ofstream(p, std::ios::binary | std::ios::trunc) << bytes; }
S slurp(const fs::path & p) { std::ifstream in(p, std::ios::binary); return {std::istreambuf_iterator<char>(in), {}}; }
S file(const S & bytes, const char * name = "damaged.bin") { const auto p = dir / name; write(p, bytes); return p.string(); }

S gguf_head(uint64_t tensors, uint64_t keys) { S o = "GGUF"; put<uint32_t>(o, 3); put(o, tensors); put(o, keys); return o; }
S gguf_file() {
    S o = gguf_head(3, 8);
    auto text = [&](const S & k, const S & v) { str(o, k); put<uint32_t>(o, 8); str(o, v); };
    auto num = [&](const S & k, uint32_t v) { str(o, k); put<uint32_t>(o, 4); put(o, v); };
    auto list = [&](const S & k, uint32_t type, uint64_t n) { str(o, k); put<uint32_t>(o, 9); put(o, type); put(o, n); };
    text("general.architecture", "qwen4_exp"); text("tokenizer.ggml.model", "gpt2"); text("tokenizer.ggml.pre", "qwen35");
    num("general.alignment", 32); num("tokenizer.ggml.eos_token_id", 5);
    list("tokenizer.ggml.tokens", 8, 8); for (const char * s : {"a", "b", "c", "ab", "abc", "<|im_end|>", "<0x41>", ""}) str(o, s);
    list("tokenizer.ggml.token_type", 5, 8); for (int32_t t : {1, 1, 1, 1, 1, 3, 1, 4}) put(o, t);
    list("tokenizer.ggml.merges", 8, 2); str(o, "a b"); str(o, "ab c");
    uint64_t at = 0;
    for (int i = 0; i < 3; ++i) {  // F32, Q8_0, Q4_0
        str(o, "blk." + std::to_string(i) + ".weight"); put<uint32_t>(o, 3);
        for (uint64_t d : {32, 2, 2}) put(o, d);
        put<uint32_t>(o, i == 0 ? 0 : i == 1 ? 8 : 2); put(o, at); at += i == 0 ? 512 : i == 1 ? 160 : 96;
    }
    o.resize((o.size() + 31) / 32 * 32 + 1024);
    return o;
}
S tokenizer_file(uint32_t vocab_id = 1, uint32_t special_id = 3, uint32_t merges = 1, uint32_t ranges = 1, uint32_t regex = 3) {
    S o = "TQTOK001";
    auto s = [&](const S & x) { put<uint16_t>(o, uint16_t(x.size())); o += x; };
    for (uint32_t v : {4u, merges, 1u, 3u}) put(o, v);
    uint32_t id = 0;
    for (const char * x : {"a", "b", "ab", "<e>"}) { put(o, id == 1 ? vocab_id : id); s(x); ++id; }
    s("a"); s("b"); put(o, special_id); s("<e>");
    put(o, ranges); put<uint32_t>(o, 65); put<uint32_t>(o, 90); put<uint8_t>(o, 1); put(o, regex); o += "abc";
    return o;
}
S safetensors_file() {
    const S h = R"({"__metadata__":{"a":"b"},"x":{"dtype":"F16","shape":[2,4],"data_offsets":[0,16]},"y":{"dtype":"I8","shape":[4],"data_offsets":[16,20]}})";
    S o; put<uint64_t>(o, h.size()); o += h; o.resize(o.size() + 20);
    return o;
}
S state_file() {
    tqllm::StateBlob b;
    b.meta.tokens = {1, 2, 3}; b.meta.layout = "a=1|b=2"; b.meta.images.resize(1);
    tqllm::StatePart p; p.data = std::shared_ptr<char>(new char[8]{}, std::default_delete<char[]>()); p.bytes = 8;
    b.parts = {p, p};
    S o;
    tqllm::encode_state_blob(b, [&](const void * q, size_t n) { o.append(static_cast<const char *>(q), n); return true; });
    return o;
}
S fitq2_payload() {  // one dense FITQ 2.0 matrix, 128 x 256
    using namespace tqllm;
    FitqMat h{};
    h.code = 5; h.rot_in_log2 = h.rot_out_log2 = 7; h.flags = uint8_t(kFitqV2Flags | kFitqFlagInSign | kFitqFlagOutSign);
    h.rows = 128; h.cols = 256; h.sign_bytes = 32; h.row_scale_bytes = 512; h.out_sign_bytes = 16;
    h.stream_bytes = 16 * 8 * fitq_tile_bytes(5); h.unit = 0.033f; h.centre = fitq_code_centre(5);
    S o; put(o, h); o.resize(sizeof h + 32);
    for (int i = 0; i < 128; ++i) put(o, 0.02f);
    o.resize(size_t(fitq_stream_offset(h, false)) + h.stream_bytes, '\x35');
    return o;
}
void exl3_folder() {  // a one-layer MiniMax-M3 EXL3 checkpoint
    using namespace tqllm_test;
    write(dir / "config.json", R"({"architectures":["MiniMaxM3SparseForConditionalGeneration"],
"quantization_config":{"quant_method":"exl3","version":"0.0.2"},
"text_config":{"num_hidden_layers":1,"num_local_experts":4,"vocab_size":128,"max_position_embeddings":4096,"hidden_size":128,
"dense_intermediate_size":128,"intermediate_size":128,"shared_intermediate_size":128,"num_attention_heads":1,"num_key_value_heads":1,
"head_dim":128,"rms_norm_eps":1e-6,"rotary_dim":64,"rope_theta":10000,"num_experts_per_tok":2,"n_shared_experts":1,
"routed_scaling_factor":1.0,"swiglu_alpha":1.702,"swiglu_limit":7.0}})");
    write(dir / "tokenizer.json", R"({"model":{"vocab":{"a":0,"b":1,"ab":2},"merges":["a b"]},"added_tokens":[{"id":3,"content":"<eos>","special":true}]})");
    write(dir / "tokenizer_config.json", R"({"eos_token":"<eos>"})");
    std::map<S, SafetensorEntry> ts;
    const S p = "language_model.model.", s = p + "layers.0.";
    const auto norm = bf16_bytes(std::vector<float>(128, 0.25f));
    ts[p + "embed_tokens.weight"] = {"BF16", {128, 128}, pattern_bytes(128 * 128 * 2, 9)};
    for (const S & n : {p + "norm", s + "input_layernorm", s + "post_attention_layernorm", s + "self_attn.q_norm", s + "self_attn.k_norm"})
        ts[n + ".weight"] = {"BF16", {128}, norm};
    uint8_t seed = 1;
    for (const S & n : {S("language_model.lm_head"), s + "self_attn.q_proj", s + "self_attn.k_proj", s + "self_attn.v_proj",
                        s + "self_attn.o_proj", s + "mlp.gate_proj", s + "mlp.up_proj", s + "mlp.down_proj"})
        add_pattern_trellis(ts, n, 128, 128, seed += 10);
    write_safetensors(dir / "model.safetensors", ts);
}

void qwen35_folder(const S & interval, const S & head_dim) {  // the tensors outside the layers
    using namespace tqllm_test;
    write(dir / "config.json", R"({"architectures":["Qwen3_5ForConditionalGeneration"],"text_config":{"num_hidden_layers":0,"layer_types":[],
"vocab_size":4,"max_position_embeddings":64,"hidden_size":128,"intermediate_size":128,"num_attention_heads":1,"num_key_value_heads":1,"head_dim":128,
"rms_norm_eps":1e-6,"linear_conv_kernel_dim":4,"linear_num_key_heads":1,"linear_num_value_heads":1,"linear_key_head_dim":128,
"rope_parameters":{"rope_theta":10000,"partial_rotary_factor":0.25,"mrope_section":[8,4,4]},"linear_value_head_dim":)" + head_dim +
        ",\"full_attention_interval\":" + interval + "}}");
    std::map<S, SafetensorEntry> ts;
    const S p = "model.language_model.";
    for (const S & n : {p + "embed_tokens", S("lm_head")}) ts[n + ".weight"] = {"BF16", {4, 128}, pattern_bytes(4 * 128 * 2, 9)};
    ts[p + "norm.weight"] = {"BF16", {128}, bf16_bytes(std::vector<float>(128, 0.25f))};
    write_safetensors(dir / "model.safetensors", ts);
}
void affine_folder(uint64_t columns, size_t bytes) {  // one 4-bit matrix "m" of two rows
    std::map<S, tqllm_test::SafetensorEntry> ts;
    ts["m.weight"] = {"U32", {2, columns / 8}, tqllm_test::pattern_bytes(bytes, 3)};
    for (const char * n : {"m.scales", "m.biases"}) ts[n] = {"BF16", {2, 1}, tqllm_test::bf16_bytes({0.5f, 0.25f})};
    tqllm_test::write_safetensors(dir / "model.safetensors", ts);
}

using Read = std::function<void(const S &)>;
void read_all(const S & path) { const auto f = tqllm::gguf_open(path); for (const auto & [n, t] : f.tensors) f.read(t); }
void read_gguf(const S & bytes) { read_all(file(bytes)); }
void use_tokenizer(const S & path) {
    tqllm::Tokenizer t; t.load(path);
    t.decode(t.encode("abab")); t.decode({0, 1, 4000000000u});
}
void read_tokenizer(const S & bytes) { use_tokenizer(file(bytes)); }
void read_safetensors(const S & bytes) { for (const auto & [n, t] : tqllm::safetensors_index_file(file(bytes))) tqllm::safetensors_read(t); }
void read_state(const S & bytes) { tqllm::read_state_blob(file(bytes)); }
void read_fitq(const S & bytes) { const tqllm::fitq::File f(file(bytes, "damaged.fitq")); if (f.records().empty()) throw std::runtime_error("no records"); }
void read_fitq2(const S & bytes) { std::vector<float> w(128 * 256); tqllm::fitq::decode_mat_original(5, {bytes.data(), bytes.size()}, 128, 256, w.data()); }
Read in_folder(const char * name, bool tokenizer) {  // the folder with one of its files replaced
    return [=](const S & bytes) { write(dir / name, bytes); tokenizer ? use_tokenizer(dir.string()) : read_all(dir.string()); };
}

void refuse(const S & what, const Read & read, const S & bytes, size_t most = kLimit) {
    largest = 0;
    try { read(bytes); check(false, what + " was read"); }
    catch (const std::bad_alloc &) { check(false, what + ": asks for " + std::to_string(largest >> 20) + " MB"); }
    catch (const std::exception &) { check(largest <= most, what + ": asks for " + std::to_string(largest) + " bytes"); }
}
void refuse_call(const S & what, const std::function<void()> & call) { refuse(what, [&](const S &) { call(); }, {}); }

void damage(S & s, std::mt19937_64 & rng) {
    static const uint64_t odd[] = {0, 1, 9, 300000, 0x7fffffff, 0x80000000, 0xffffffff, 1ull << 32, 1ull << 62, 1ull << 63, ~0ull};
    static const char * const json[] = {"-1", "1e300", "null", "[]", "{}", "\"x\"", "4294967296", "0.5", "18446744073709551616"};
    for (int k = 1 + int(rng() % 4); k > 0 && !s.empty(); --k) {
        const size_t at = rng() % (rng() & 1 ? s.size() : std::min<size_t>(s.size(), 1024));  // headers more often than data
        switch (rng() % 7) {
            case 0: s[at] = char(s[at] ^ (1 << (rng() % 8))); break;
            case 1: s[at] = char(rng()); break;
            case 2: { const uint64_t v = odd[rng() % 11]; std::memcpy(&s[at], &v, std::min<size_t>(rng() & 1 ? 8 : 4, s.size() - at)); break; }
            case 3: s.resize(at); break;
            case 4: s.insert(at, s.substr(at, rng() % 40)); break;
            case 5: s.erase(at, rng() % 12); break;
            default: if (const size_t c = s.find(':', at); c != S::npos) s.replace(c + 1, s.find_first_of(",}]", c) - c - 1, json[rng() % 9]);
        }
    }
}
int scale = 1;
void random_damage(const S & what, const Read & read, const S & good, int rounds) {
    try { read(good); } catch (const std::exception & e) { check(false, what + ": the undamaged file is refused: " + e.what()); }
    rounds *= scale;
    int refused = 0;
    for (int i = 0; i < rounds; ++i) {
        std::mt19937_64 rng(uint64_t(i) + 1);
        S s = good; damage(s, rng);
        largest = 0;
        try { read(s); } catch (const std::exception &) { ++refused; }
        if (largest > kLimit) { check(false, what + ", round " + std::to_string(i) + ": asks for " + std::to_string(largest >> 20) + " MB"); break; }
    }
    read(good);
    if (scale > 1) std::printf("%s: %d of %d refused\n", what.c_str(), refused, rounds);
    check(refused > rounds / 20, what + ": the damage does something");
}

void folder_cases() {  // sizes of the config that divide or place rows, and orders and shapes that do not fit the matrix
    using tqllm::HfFolder;
    const auto trellis = [](uint64_t block, uint32_t index) { HfFolder(dir.string()).matrix("language_model.lm_head", {{index}, block, 0}, {}); };
    trellis(128, 0);
    refuse_call("blocks of 0 rows", [&] { trellis(0, 0); });
    refuse_call("a block past the matrix", [&] { trellis(128, 1); });
    affine_folder(32, 32);
    const auto rows = [](uint64_t first, uint64_t n) { const HfFolder h(dir.string()); h.dequant("m", tqllm::GGML_BF16, {}, first, n).make(); };
    rows(0, 0); rows(0, 2); rows(1, 1);
    for (const auto & [first, n] : {std::pair<uint64_t, uint64_t>{0, 3}, {2, 0}, {2, 1}, {1, 2}, {1, ~uint64_t(0)}, {uint64_t(1) << 60, 1}})
        refuse_call("rows " + std::to_string(first) + " + " + std::to_string(n) + " of 2", [&] { const HfFolder h(dir.string()); h.dequant("m", tqllm::GGML_BF16, {}, first, n); });
    affine_folder(40, 40);
    refuse_call("4-bit matrix with a cut column group", [&] { const HfFolder h(dir.string()); h.dequant("m", tqllm::GGML_BF16); });
    affine_folder(32, 16);
    refuse_call("4-bit matrix smaller than its shape", [&] { const HfFolder h(dir.string()); h.dequant("m", tqllm::GGML_BF16); });
    qwen35_folder("4", "128");
    read_all(dir.string());
    for (const auto & [interval, head_dim] : {std::pair<const char *, const char *>{"0", "128"}, {"4", "0"}}) {
        qwen35_folder(interval, head_dim);
        refuse_call(S("full_attention_interval ") + interval + ", linear_value_head_dim " + head_dim, [] { read_all(dir.string()); });
    }
}
}

int main(int argc, char ** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc > 1) scale = std::max(1, std::atoi(argv[1]));
    dir = fs::temp_directory_path() / ("tqllm_damaged_" + std::to_string(tqllm::os::process_id()));
    fs::create_directories(dir);
    // counts and ids just large enough to pass the limit above when they are believed
    const uint32_t many = 1u << 28;
    use_tokenizer(file(tokenizer_file((1u << 21) - 1, (1u << 21) - 2)));  // the largest ids
    refuse("tokenizer file with a token id out of range", read_tokenizer, tokenizer_file(1u << 21));
    refuse("tokenizer file with a special id out of range", read_tokenizer, tokenizer_file(1, 1u << 21));
    {
        S o = tokenizer_file(); const uint32_t end = 1u << 21;
        std::memcpy(&o[8 + 3 * 4], &end, 4);
        refuse("tokenizer file with an end token id out of range", read_tokenizer, o);
    }
    refuse("tokenizer file with too many merges", read_tokenizer, tokenizer_file(1, 3, many));
    refuse("tokenizer file with too many ranges", read_tokenizer, tokenizer_file(1, 3, 1, many));
    refuse("tokenizer file with a long pattern", read_tokenizer, tokenizer_file(1, 3, 1, 1, many));
    {   // GGUF metadata: lengths and counts past the end of the file, and arrays in arrays
        S o = gguf_head(0, 1); str(o, "x"); put<uint32_t>(o, 8); put<uint64_t>(o, many);
        refuse("GGUF with a string past its end", read_gguf, o);
        o = gguf_head(0, 1); str(o, "x"); put<uint32_t>(o, 9); put<uint32_t>(o, 4); put<uint64_t>(o, many);
        refuse("GGUF with an array past its end", read_gguf, o);
        for (const uint32_t type : {10u, 11u, 12u}) {  // 2^20 numbers of 8 bytes in 1 MB
            o = gguf_head(0, 1); str(o, "x"); put<uint32_t>(o, 9); put(o, type); put<uint64_t>(o, 1u << 20);
            o.resize(o.size() + (1u << 20));
            refuse("GGUF with an array of 8-byte numbers past its end", read_gguf, o, size_t(2) << 20);
        }
        o = gguf_head(0, 1); str(o, "split.count"); put<uint32_t>(o, 8); str(o, "1");
        refuse("GGUF with split.count as text", read_gguf, o);
        o = gguf_head(0, 1); str(o, "split.count"); put<uint32_t>(o, 8); str(o, "");
        refuse("GGUF with split.count as an empty text", read_gguf, o);
        o = gguf_head(0, 1); str(o, "split.count"); put<uint32_t>(o, 9); put<uint32_t>(o, 4); put<uint64_t>(o, 0);
        refuse("GGUF with split.count as an empty array", read_gguf, o);
        auto nested = [](int levels) {
            S n = gguf_head(0, 1); str(n, "x"); put<uint32_t>(n, 9);
            for (int i = 1; i < levels; ++i) { put<uint32_t>(n, 9); put<uint64_t>(n, 1); }
            put<uint32_t>(n, 4); put<uint64_t>(n, 1); put<uint32_t>(n, 1);
            return n;
        };
        read_gguf(nested(9));
        refuse("GGUF with arrays nested too deep", read_gguf, nested(10));
    }
    for (const double v : {-1.0, 0.5, 1e300, 65536.0}) {  // the number of files a model is split into
        S o = gguf_head(0, 1); str(o, "split.count"); put<uint32_t>(o, 12); put(o, v);
        refuse("GGUF with split.count " + std::to_string(v), read_gguf, o);
    }
    {   // a state from a file or from a sender that names a large total: tokens that do not follow
        S o = state_file();
        const uint64_t n = many;
        const Read sent = [](const S & b) {
            size_t at = 0;
            tqllm::decode_state_blob([&](void * p, size_t k) { if (k > b.size() - at) return false; std::memcpy(p, b.data() + at, k); at += k; return true; }, size_t(4) << 30, "sender");
        };
        sent(o);
        std::memcpy(&o[8 + 4 + 8 + 4 + 4], &n, 8);  // after magic, version, conversation, turn, positions
        refuse("state file with too many tokens", read_state, o);
        refuse("sent state without its tokens", sent, o);
        o = state_file();
        std::memcpy(&o[o.size() - 16], &n, 8);  // the size of the last part, before its 8 bytes
        refuse("state file with a part past its end", read_state, o);
        refuse("sent state without its last part", sent, o);
    }
    exl3_folder();
    for (const char * bad : {"134217728", "-1", "0.5", "1e300", "\"128\"", "null", "true", "[]"})
        refuse(S("config with vocab_size ") + bad, in_folder("config.json", false), [&] {
            S c = slurp(dir / "config.json"); const S v = "\"vocab_size\":"; const size_t at = c.find(v) + v.size();
            return c.replace(at, c.find(',', at) - at, bad); }());
    exl3_folder();
    const S ids = slurp(dir / "tokenizer.json");
    for (const char * bad : {"\"1\"", "0.5", "null", "-1"})
        for (const char * where : {"\"b\":", "\"id\":"}) {
            S c = ids; const size_t at = c.find(where) + S(where).size();
            refuse(S("tokenizer.json with the id ") + bad, in_folder("tokenizer.json", true), c.replace(at, 1, bad));
        }
    exl3_folder();
    folder_cases();
    exl3_folder();
    random_damage("GGUF", read_gguf, gguf_file(), 800);
    random_damage("GGUF tokenizer", read_tokenizer, gguf_file(), 25);  // 300,000 empty entries per load
    random_damage("tokenizer file", read_tokenizer, tokenizer_file(), 25);
    random_damage("tokenizer.json", in_folder("tokenizer.json", true), slurp(dir / "tokenizer.json"), 25);
    random_damage("config.json", in_folder("config.json", false), slurp(dir / "config.json"), 100);
    random_damage("EXL3 shard", in_folder("model.safetensors", false), slurp(dir / "model.safetensors"), 100);
    random_damage("safetensors", read_safetensors, safetensors_file(), 800);
    random_damage("state file", read_state, state_file(), 800);
    random_damage("FITQ file", read_fitq, slurp(fs::path(TQLLM_FITQ_VECTORS) / "rows.fitq"), 100);
    random_damage("FITQ 2.0 matrix", read_fitq2, fitq2_payload(), 100);
    fs::remove_all(dir);
    if (failures) return 1;
    std::puts("damaged_files: all refused or read");
}
