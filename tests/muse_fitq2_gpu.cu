// Muse Glimmer from a FITQ 2.0 folder on the GPU: the steps that run as recorded graphs (one token, and a verify block) get a
// prepared work buffer, and the logits are those of the same weights stored as BF16, up to the 8-bit inputs of FITQ 2.0.
#include "dequant_host.hpp"
#include "gguf.hpp"
#include "graph_capture.hpp"
#include "muse_engine.hpp"
#include "muse_fitq2_folder.hpp"
#include "weight_format.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>

#include <unistd.h>

using namespace tqllm;
namespace fs = std::filesystem;
namespace mf = muse_fitq2_folder;

static std::vector<char> to_bf16(const std::vector<float> & v) {
    std::vector<char> out(v.size() * 2u);
    for (size_t i = 0; i < v.size(); ++i) {
        uint32_t u = 0;
        std::memcpy(&u, &v[i], 4);
        const uint16_t b = uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
        std::memcpy(out.data() + i * 2u, &b, 2);
    }
    return out;
}

// The folder `from` with its three FITQ 2.0 tensors written out as BF16; the other tensors are the same.
static void write_plain(const fs::path & from, const fs::path & to) {
    weight_format(GGML_FITQ2_PLAIN8);  // registers the decoders of the formats for the CPU
    const GgufFile f = gguf_open(from.string());
    std::string unused;
    auto ts = mf::tensors(unused);
    const std::string table = "model.language_model.embed_tokens.weight", down = "model.language_model.layers.0.mlp.down_proj.weight";
    for (auto it = ts.begin(); it != ts.end();) {
        const std::string & n = it->first;
        const bool packed = n.rfind("HEAD.", 0) == 0 || n.rfind("L0.", 0) == 0 || n.rfind("lm_head.", 0) == 0 ||
                            n.rfind(table, 0) == 0 || n.rfind(down, 0) == 0;
        it = packed ? ts.erase(it) : std::next(it);
    }
    auto put = [&](const char * gguf, const std::string & hf) {
        const auto & t = f.tensors.at(gguf);
        const uint64_t cols = t.ne[0], rows = t.ne[1];
        std::vector<float> v(size_t(rows * cols));
        if (t.gather) {
            std::vector<uint64_t> ids(rows);
            for (uint64_t i = 0; i < rows; ++i) ids[i] = i;
            t.gather(ids, v.data());
        } else {
            const auto raw = f.read(t);
            dequantize_host_rows(t.type, raw.data(), raw.size(), v.data(), int64_t(rows), int64_t(cols));
        }
        ts[hf] = {"BF16", {rows, cols}, to_bf16(v)};
    };
    put("token_embd.weight", table);
    put("output.weight", "lm_head.weight");
    put("blk.0.ffn_down.weight", down);
    mf::write_config(to);
    tqllm_test::write_safetensors(to / "model.safetensors", ts);
}

static std::vector<float> host(const float * d, size_t n) {
    std::vector<float> v(n);
    if (cudaMemcpy(v.data(), d, n * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) throw std::runtime_error("cudaMemcpy failed");
    return v;
}

// Device memory with a plain pattern: BF16 inputs or float outputs.
struct DeviceRows {
    void * p = nullptr;
    explicit DeviceRows(size_t n) {
        std::vector<float> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = float(int(i * 37u % 101u) - 50) / 50.0f;
        const auto b = to_bf16(v);
        if (cudaMalloc(&p, n * 4u) != cudaSuccess || cudaMemcpy(p, b.data(), b.size(), cudaMemcpyHostToDevice) != cudaSuccess)
            throw std::runtime_error("no device memory");
    }
    ~DeviceRows() { cudaFree(p); }
    const __nv_bfloat16 * in() const { return static_cast<const __nv_bfloat16 *>(p); }
    float * out() const { return static_cast<float *>(p); }
};

// A prompt read in one block, then single tokens: each is a recorded graph, run again from the second one on.
static std::vector<std::vector<float>> logits_of(const fs::path & dir) {
    auto eng = make_muse_engine_gguf(gguf_open(dir.string()), "", 512u, "", "bf16", false, {}, {}, false, 1, 0);
    auto & me = static_cast<muse_detail::MuseEngine &>(*eng);
    std::vector<uint32_t> prompt(70);
    for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = uint32_t(1 + (i * 7 + i / 5) % 180);
    if (!me.prefill_state(prompt, 0u)) throw std::runtime_error("prefill_state failed");
    std::vector<std::vector<float>> out;
    for (uint32_t s = 0; s < 4; ++s) {
        me.step(3u + 11u * s, uint32_t(prompt.size()) + s, true, nullptr);
        out.push_back(host(me.logits(), mf::V));
    }
    if (me.devs_[0].graph_runner.plan().live_count() == 0) throw std::runtime_error("the one-token step was not recorded as a graph");
    // The drafter calls the head inside its own graph: recording it must work too, and give the head's own numbers.
    DeviceRows x(8u * mf::H), y(8u * mf::V), z(8u * mf::V);
    const auto head = me.dfl_head();
    const cudaStream_t s = me.devs_[0].stream;
    head(x.in(), 8, y.out(), s);
    cudaGraph_t g = capture_graph(s, [&] { head(x.in(), 8, z.out(), s); });
    cudaGraphExec_t ex = nullptr;
    if (cudaGraphInstantiate(&ex, g, nullptr, nullptr, 0) != cudaSuccess || cudaGraphLaunch(ex, s) != cudaSuccess ||
        cudaStreamSynchronize(s) != cudaSuccess) throw std::runtime_error("the head's graph did not run");
    if (host(y.out(), 8u * mf::V) != host(z.out(), 8u * mf::V)) throw std::runtime_error("the head's graph gives other numbers");
    cudaGraphExecDestroy(ex);
    cudaGraphDestroy(g);
    return out;
}

static double correlation(const std::vector<float> & a, const std::vector<float> & b) {
    double ma = 0, mb = 0, ab = 0, aa = 0, bb = 0;
    for (size_t i = 0; i < a.size(); ++i) ma += a[i], mb += b[i];
    ma /= double(a.size()), mb /= double(b.size());
    for (size_t i = 0; i < a.size(); ++i) ab += (a[i] - ma) * (b[i] - mb), aa += (a[i] - ma) * (a[i] - ma), bb += (b[i] - mb) * (b[i] - mb);
    return ab / std::sqrt(aa * bb);
}

int main() {
    int devs = 0;
    if (cudaGetDeviceCount(&devs) != cudaSuccess || devs == 0) {
        std::puts("SKIP: no CUDA device");
        return 77;
    }
    const fs::path base = fs::temp_directory_path() / ("tqllm_muse_fitq2_gpu_" + std::to_string(::getpid()));
    fs::remove_all(base);
    int failures = 0;
    try {
        fs::create_directories(base / "fitq2");
        fs::create_directories(base / "plain");
        mf::write(base / "fitq2");
        write_plain(base / "fitq2", base / "plain");
        const auto got = logits_of(base / "fitq2"), want = logits_of(base / "plain");
        for (size_t s = 0; s < got.size(); ++s) {
            const double c = correlation(got[s], want[s]);
            std::printf("step %zu: correlation with the BF16 weights %.5f\n", s, c);
            if (!(c > 0.995)) std::printf("FAIL: step %zu\n", s), ++failures;
        }
    } catch (const std::exception & e) {
        std::printf("FAIL: %s\n", e.what());
        ++failures;
    }
    std::error_code ec;
    fs::remove_all(base, ec);
    if (!failures) std::puts("muse-fitq2-gpu: ok");
    return failures ? 1 : 0;
}
