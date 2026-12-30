// The recurrent layer's side stream: alpha and beta (before its mark) and the gate (behind it) run beside qkv and the convolution. Here the
// stream is held back (TQLLM_DEBUG=side_delay), so a read without its wait takes the values of the block before, which had other input.
// Weights uploaded on their first use behind the fork land late as well (upload()): without its wait the first block reads zeros.
#include "models/qwen/qwen4exp/fn_layers.hpp"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <thread>
#include <unistd.h>

using namespace tqllm;
namespace {
constexpr int H = 256, KH = 2, VH = 2, DIM = 128, CH = (2 * KH + VH) * DIM;
template<class T> void put(std::vector<char> & b, T v) { const auto * p = reinterpret_cast<const char *>(&v); b.insert(b.end(), p, p + sizeof v); }
void text(std::vector<char> & b, const std::string & v) { put<uint64_t>(b, v.size()); b.insert(b.end(), v.begin(), v.end()); }
struct T { const char * name; std::vector<uint64_t> ne; bool bf16; float scale; };

void write_layer(const std::string & path, bool f32) {  // f32: every weight as F32
    const std::pair<const char *, uint32_t> meta[] = {
        {"block_count", 1}, {"embedding_length", H}, {"expert_count", 2}, {"expert_used_count", 1}, {"expert_feed_forward_length", 32},
        {"expert_shared_feed_forward_length", 32}, {"hyper_connection.count", 2}, {"hyper_connection.low_rank", 16},
        {"attention.layer_norm_rms_epsilon", 1}, {"ssm.group_count", KH}, {"ssm.time_step_rank", VH}, {"ssm.state_size", DIM}, {"ssm.conv_kernel", 4},
        {"attention.head_count", 2}, {"attention.head_count_kv", 1}, {"attention.key_length", 32}, {"rope.dimension_count", 32}, {"rope.freq_base", 10000}};
    const std::vector<T> tensors = {
        {"blk.0.attn_qkv.weight", {H, CH}, true, .06f}, {"blk.0.attn_gate.weight", {H, VH * DIM}, true, .06f}, {"blk.0.ssm_alpha.weight", {H, VH}, true, .06f},
        {"blk.0.ssm_beta.weight", {H, VH}, true, .06f}, {"blk.0.ssm_conv1d.weight", {4, CH}, false, .5f}, {"blk.0.ssm_a", {VH}, false, .5f},
        {"blk.0.ssm_dt.bias", {VH}, false, .5f}, {"blk.0.ssm_norm.weight", {DIM}, false, 1.f}, {"blk.0.ssm_out.weight", {VH * DIM, H}, true, .06f}};
    const auto bf16 = [&](const T & t) { return t.bf16 && !f32; };
    std::vector<char> b = {'G', 'G', 'U', 'F'}, data; std::mt19937 g(3); std::normal_distribution<float> nd;
    put<uint32_t>(b, 3); put<uint64_t>(b, tensors.size()); put<uint64_t>(b, std::size(meta) + 1);
    text(b, "general.architecture"); put<uint32_t>(b, 8); text(b, "qwen4exp");
    for (const auto & [k, v] : meta) { text(b, std::string("qwen4exp.") + k); put<uint32_t>(b, 4); put<uint32_t>(b, v); }
    for (const auto & t : tensors) {
        text(b, t.name); put<uint32_t>(b, uint32_t(t.ne.size())); size_t n = 1; for (uint64_t d : t.ne) { put<uint64_t>(b, d); n *= d; }
        put<uint32_t>(b, bf16(t) ? GGML_BF16 : GGML_F32); data.resize((data.size() + 31) / 32 * 32); put<uint64_t>(b, data.size());
        for (size_t i = 0; i < n; ++i) { const float v = nd(g) * t.scale; uint32_t u; std::memcpy(&u, &v, 4); if (bf16(t)) put<uint16_t>(data, uint16_t(u >> 16)); else put<float>(data, v); }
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
// A projection on the side stream has to run there: a reader queued behind it on that stream, while the calling stream is held up, sees its rows
bool stays_on_stream(const Checkpoint & cp, const std::vector<float> & x, int n) {
    Device<float> in(x.size()), out(size_t(n) * VH * DIM), seen(out.count), plain(out.count); in.put(x);
    cp.project("blk.0.attn_gate.weight", in.p, plain.p, H, VH * DIM, n);
    ck(cudaMemset(out.p, 0, out.count * sizeof(float))); ck(cudaDeviceSynchronize());
    SideBranch & br = SideBranch::get(); const cudaStream_t s = br.fork();
    ck(cudaLaunchHostFunc(cudaStreamPerThread, [](void *) { std::this_thread::sleep_for(std::chrono::milliseconds(100)); }, nullptr));
    { const Checkpoint::OnStream on(cp, s); cp.project("blk.0.attn_gate.weight", in.p, out.p, H, VH * DIM, n); }
    ck(cudaMemcpyAsync(seen.p, out.p, out.count * sizeof(float), cudaMemcpyDeviceToDevice, s));
    br.join(); ck(cudaDeviceSynchronize());
    return seen.get() == plain.get();
}
// An error between fork and join must not leave the branch open: here a tree block on grouped heads, refused behind the fork
bool closes_after_error(Checkpoint & cp, const std::vector<float> & x, int n) {
    RecurrentState st; (void) block(cp, st, x, n, true);
    Device<int> par(static_cast<size_t>(n)); std::vector<int> p(static_cast<size_t>(n)); for (int i = 0; i < n; ++i) p[size_t(i)] = i - 1;
    par.put(p);
    Device<float> in(x.size()), out(size_t(n) * H); in.put(x);
    bool thrown = false; cp.gdn_grouped_heads = true; tl_side = true;
    try { recurrent_core(cp, in.p, out.p, n, 0, nullptr, &st, nullptr, nullptr, nullptr, nullptr, par.p); }
    catch (const std::runtime_error & e) { thrown = std::strstr(e.what(), "grouped value heads") != nullptr; }
    cp.gdn_grouped_heads = false; tl_side = false;
    SideBranch & br = SideBranch::get();
    const bool ok = thrown && !br.open && !tl_branch_frees && br.frees.empty() && cudaStreamQuery(br.s) == cudaSuccess;
    if (!ok) { std::printf("error behind the fork: thrown %d, branch open %d\n", int(thrown), int(br.open)); br.join(); ck(cudaDeviceSynchronize()); }
    return ok;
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
    int bad = 0;
    for (const bool f32 : {false, true}) {
        write_layer(path, f32);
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
            std::printf("%s, %d rows: side stream against one stream %.2e, another input %.2e%s\n", f32 ? "F32" : "BF16", n, std::sqrt(e / s), std::sqrt(d / s), ok ? "" : "  FAIL"); bad += !ok;
            if (!stays_on_stream(cp, x, n)) { std::printf("%s, %d rows: a projection left the side stream  FAIL\n", f32 ? "F32" : "BF16", n); ++bad; }
        }
        for (int n : {1, 4}) {  // a new checkpoint each: its alpha, beta and gate weights are first used on the side stream
            std::string q = path; char * again[] = {program, unused, q.data()};
            Checkpoint fresh(3, again); fresh.resident = true;
            std::vector<float> x(size_t(n) * H); for (float & v : x) v = nd(g);
            RecurrentState plain, forked;
            const auto first = block(fresh, forked, x, n, true), want = block(cp, plain, x, n, false);
            double e = 0, s = 0; for (size_t i = 0; i < want.size(); ++i) { e += std::pow(first[i] - want[i], 2); s += std::pow(double(want[i]), 2); }
            const bool ok = std::isfinite(e) && s > 0 && e < 1e-8 * s;
            std::printf("%s, %d rows: first use of the weights behind the fork %.2e%s\n", f32 ? "F32" : "BF16", n, std::sqrt(e / s), ok ? "" : "  FAIL"); bad += !ok;
        }
        std::vector<float> x(4 * H, 1.f);
        if (!closes_after_error(cp, x, 4)) { std::printf("%s: an error left the side stream open  FAIL\n", f32 ? "F32" : "BF16"); ++bad; }
    }
    std::filesystem::remove(path);
    std::printf("side branch layer: %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
