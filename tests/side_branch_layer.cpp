// The recurrent layer's side stream: alpha and beta (before its mark) and the gate (behind it) run beside qkv and the convolution. Here the
// stream is held back (TQLLM_DEBUG=side_delay), so a read without its wait takes the values of the block before, which had other input.
#include "models/qwen/qwen4exp/fn_layers.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <unistd.h>

using namespace tqllm;
namespace {
constexpr int H = 256, KH = 2, VH = 2, DIM = 128, CH = (2 * KH + VH) * DIM;
template<class T> void put(std::vector<char> & b, T v) { const auto * p = reinterpret_cast<const char *>(&v); b.insert(b.end(), p, p + sizeof v); }
void text(std::vector<char> & b, const std::string & v) { put<uint64_t>(b, v.size()); b.insert(b.end(), v.begin(), v.end()); }
struct T { const char * name; std::vector<uint64_t> ne; bool bf16; float scale; };

void write_layer(const std::string & path) {
    const std::pair<const char *, uint32_t> meta[] = {
        {"block_count", 1}, {"embedding_length", H}, {"expert_count", 2}, {"expert_used_count", 1}, {"expert_feed_forward_length", 32},
        {"expert_shared_feed_forward_length", 32}, {"hyper_connection.count", 2}, {"hyper_connection.low_rank", 16},
        {"attention.layer_norm_rms_epsilon", 1}, {"ssm.group_count", KH}, {"ssm.time_step_rank", VH}, {"ssm.state_size", DIM}, {"ssm.conv_kernel", 4},
        {"attention.head_count", 2}, {"attention.head_count_kv", 1}, {"attention.key_length", 32}, {"rope.dimension_count", 32}, {"rope.freq_base", 10000}};
    const std::vector<T> tensors = {
        {"blk.0.attn_qkv.weight", {H, CH}, true, .06f}, {"blk.0.attn_gate.weight", {H, VH * DIM}, true, .06f}, {"blk.0.ssm_alpha.weight", {H, VH}, true, .06f},
        {"blk.0.ssm_beta.weight", {H, VH}, true, .06f}, {"blk.0.ssm_conv1d.weight", {4, CH}, false, .5f}, {"blk.0.ssm_a", {VH}, false, .5f},
        {"blk.0.ssm_dt.bias", {VH}, false, .5f}, {"blk.0.ssm_norm.weight", {DIM}, false, 1.f}, {"blk.0.ssm_out.weight", {VH * DIM, H}, true, .06f}};
    std::vector<char> b = {'G', 'G', 'U', 'F'}, data; std::mt19937 g(3); std::normal_distribution<float> nd;
    put<uint32_t>(b, 3); put<uint64_t>(b, tensors.size()); put<uint64_t>(b, std::size(meta) + 1);
    text(b, "general.architecture"); put<uint32_t>(b, 8); text(b, "qwen4exp");
    for (const auto & [k, v] : meta) { text(b, std::string("qwen4exp.") + k); put<uint32_t>(b, 4); put<uint32_t>(b, v); }
    for (const auto & t : tensors) {
        text(b, t.name); put<uint32_t>(b, uint32_t(t.ne.size())); size_t n = 1; for (uint64_t d : t.ne) { put<uint64_t>(b, d); n *= d; }
        put<uint32_t>(b, t.bf16 ? GGML_BF16 : GGML_F32); data.resize((data.size() + 31) / 32 * 32); put<uint64_t>(b, data.size());
        for (size_t i = 0; i < n; ++i) { const float v = nd(g) * t.scale; uint32_t u; std::memcpy(&u, &v, 4); if (t.bf16) put<uint16_t>(data, uint16_t(u >> 16)); else put<float>(data, v); }
    }
    b.resize((b.size() + 31) / 32 * 32); b.insert(b.end(), data.begin(), data.end());
    std::ofstream out(path, std::ios::binary); require(bool(out.write(b.data(), std::streamsize(b.size()))), "could not write the layer file");
}

// one block from an empty state
std::vector<float> block(const Checkpoint & cp, RecurrentState & st, const std::vector<float> & x, int n, bool side) {
    for (auto * d : {st.history.get(), st.state.get()}) if (d) ck(cudaMemset(d->p, 0, d->count * sizeof(float)));
    st.spec = true;
    Device<float> in(x.size()), out(size_t(n) * H); in.put(x);
    tl_side = side; recurrent_core(cp, in.p, out.p, n, 0, nullptr, &st, nullptr, nullptr, nullptr, nullptr); tl_side = false;
    ck(cudaDeviceSynchronize()); return out.get();
}
}  // namespace

int main(int, char ** argv) {
    // The debug keys are read once, by a global before main: the delay has to be in the environment when the program starts.
    if (debug_int("side_delay") <= 0) {
        if (getenv("TQLLM_SIDE_TEST_AGAIN")) { std::printf("side branch layer: FAIL, no delay\n"); return 1; }
        setenv("TQLLM_SIDE_TEST_AGAIN", "1", 1); setenv("TQLLM_DEBUG", "side_delay:20", 1);
        execv("/proc/self/exe", argv); std::perror("side branch layer: FAIL, exec"); return 1;
    }
    const std::string path = (std::filesystem::temp_directory_path() / ("tqllm-side-" + std::to_string(getpid()) + ".gguf")).string();
    write_layer(path);
    int bad = 0;
    {
        char program[] = "test", unused[] = "-"; std::string p = path; char * args[] = {program, unused, p.data()};
        Checkpoint cp(3, args); cp.resident = true;
        std::mt19937 g(9); std::normal_distribution<float> nd;
        for (int n : {1, 2, 4, 8}) {
            std::vector<float> x(size_t(n) * H), y(x.size()); for (float & v : x) v = nd(g); for (float & v : y) v = nd(g);
            RecurrentState plain, forked;
            (void) block(cp, forked, x, n, true); (void) block(cp, forked, x, n, true);  // leaves its alpha, beta and gate in the buffers
            const auto a = block(cp, plain, y, n, false), b = block(cp, forked, y, n, true), other = block(cp, plain, x, n, false);
            double e = 0, d = 0, s = 0; for (size_t i = 0; i < a.size(); ++i) { e += std::pow(a[i] - b[i], 2); d += std::pow(a[i] - other[i], 2); s += std::pow(double(a[i]), 2); }
            const bool ok = std::isfinite(e) && s > 0 && d > .01 * s && e < 1e-8 * s;
            std::printf("%d rows: side stream against one stream %.2e, another input %.2e%s\n", n, std::sqrt(e / s), std::sqrt(d / s), ok ? "" : "  FAIL"); bad += !ok;
        }
    }
    std::filesystem::remove(path);
    std::printf("side branch layer: %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
