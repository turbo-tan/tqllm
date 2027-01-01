// Decode check of an EXL3 Qwen4 folder against the BF16 GGUF of the same model:  kfc_check FOLDER BF16.gguf OUT.tsv [layers]
// Every tensor the folder map makes is compared with the original by name (value order, norms, shapes). Each matrix is
// decoded twice (cpu_x3 and the separate x3_decode.hpp) and run once through the GPU kernels that score it.
// Rows: name, expert (-1 dense), K, relative error against BF16, slope, decoder disagreement, GPU disagreement.
#include "gguf_mapped.hpp"
#include "x3_record.hpp"
#include "hf/x3_decode.hpp"
#include "experts/cpu_x3.hpp"
#include "formats/weight/weight_format.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <functional>
#include <mutex>
#include <random>
#include <stdexcept>
#include <thread>

using namespace tqllm;

static void ck(cudaError_t e) { if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
static float bf(uint16_t v) { const uint32_t u = uint32_t(v) << 16; float f; std::memcpy(&f, &u, 4); return f; }
static void parallel(int n, const std::function<void(int)> & f) {
    std::atomic<int> next{0}; std::vector<std::thread> pool; std::exception_ptr err; std::mutex m;
    for (int t = 0; t < 16; ++t) pool.emplace_back([&] {
        try { for (int i; (i = next++) < n;) f(i); } catch (...) { std::lock_guard<std::mutex> h(m); err = std::current_exception(); } });
    for (auto & t : pool) t.join();
    if (err) std::rethrow_exception(err);
}
static std::vector<float> read_f32(const std::string & path, const GgufTensor & t, uint64_t at, uint64_t count) {
    const int es = t.type == GGML_F32 ? 4 : 2;
    if (t.type != GGML_F32 && t.type != GGML_BF16 && t.type != GGML_F16) throw std::runtime_error("reference type");
    std::vector<char> raw(count * es); std::ifstream in(path, std::ios::binary);
    in.seekg(std::streamoff(t.offset + at * es)); in.read(raw.data(), std::streamsize(raw.size()));
    if (!in) throw std::runtime_error("reference read");
    std::vector<float> v(count);
    for (uint64_t i = 0; i < count; ++i) {
        if (es == 4) std::memcpy(&v[i], raw.data() + 4 * i, 4);
        else { uint16_t h; std::memcpy(&h, raw.data() + 2 * i, 2); v[i] = t.type == GGML_BF16 ? bf(h) : x3dec::half(h); }
    }
    return v;
}
struct Err { double rel, slope; };
static Err error(const float * a, const float * o, size_t n) {
    double d = 0, oo = 0, ao = 0; for (size_t i = 0; i < n; ++i) { d += double(a[i] - o[i]) * (a[i] - o[i]); oo += double(o[i]) * o[i]; ao += double(a[i]) * o[i]; }
    return {std::sqrt(d / std::max(oo, 1e-300)), ao / std::max(oo, 1e-300)};
}
static double differ(const float * a, const float * b, size_t n) { return error(a, b, n).rel; }

int main(int argc, char ** argv) {
    if (argc < 4) return 2;
    const MappedGguf kfc(argv[1]); const std::string ref_path = argv[2]; const GgufFile ref = gguf_open(ref_path);
    std::FILE * out = std::fopen(argv[3], "w"); const int max_layer = argc > 4 ? std::atoi(argv[4]) : 1000;
    std::mt19937 rng(1); std::normal_distribution<float> gauss;
    int bad = 0; size_t seen = 0;
    for (const char * k : {"block_count", "embedding_length", "attention.head_count", "attention.head_count_kv", "attention.key_length", "attention.layer_norm_rms_epsilon",
                           "expert_count", "expert_used_count", "ssm.conv_kernel", "ssm.state_size", "ssm.group_count", "ssm.time_step_rank", "ssm.inner_size", "full_attention_interval",
                           "hyper_connection.count", "hyper_connection.low_rank", "attention.indexer.head_count", "attention.indexer.key_length", "attention.indexer.top_k",
                           "ple.ngram_size", "ple.heads_per_ngram", "ple.conv_kernel", "ple.eos_token_id", "ple.image_token_id", "embedding_length_per_layer_input", "rope.freq_base", "rope.dimension_count"}) {
        const std::string n = std::string("qwen4exp.") + k; const double a = kfc.file().kv.at(n).num, b = ref.kv.at(n).num;
        if (std::fabs(a - b) > 1e-6 * std::fabs(b)) { std::printf("KEY %s %g against %g\n", k, a, b); ++bad; }
    }
    for (const char * k : {"ple.layers", "ple.layer_multipliers", "ple.head_offsets", "ple.head_vocab_sizes", "attention.compress_ratios", "rope.dimension_sections"})
        if (kfc.file().kv.at(std::string("qwen4exp.") + k).arr != ref.kv.at(std::string("qwen4exp.") + k).arr) { std::printf("KEY %s differs\n", k); ++bad; }
    for (const auto & [name, t] : ref.tensors) if (!kfc.file().tensors.count(name) && name.rfind("blk.40.", 0) != 0) { std::printf("MISSING %s\n", name.c_str()); ++bad; }
    for (const auto & [name, t] : kfc.file().tensors) {
        if (name.rfind("blk.", 0) == 0 && std::atoi(name.c_str() + 4) >= max_layer) continue;
        const auto it = ref.tensors.find(name);
        if (it == ref.tensors.end()) { std::printf("EXTRA %s\n", name.c_str()); ++bad; continue; }
        const GgufTensor & o = it->second;
        std::vector<uint64_t> a = t.ne, b = o.ne; while (a.size() > 1 && a.back() == 1) a.pop_back(); while (b.size() > 1 && b.back() == 1) b.pop_back();
        if (a != b) { std::printf("SHAPE %s %s against %s\n", name.c_str(), gguf_shape_string(t).c_str(), gguf_shape_string(o).c_str()); ++bad; continue; }
        ++seen;
        if (name == "per_layer_token_embd.weight") {
            std::vector<uint64_t> rows; for (int i = 0; i < 20000; ++i) rows.push_back(std::uniform_int_distribution<uint64_t>(0, t.ne[1] - 1)(rng));
            std::sort(rows.begin(), rows.end());
            const auto v = kfc.gather_rows(name, rows); std::vector<double> rel(rows.size()); std::vector<float> all(v.size());
            parallel(int(rows.size()), [&](int i) { const auto r = read_f32(ref_path, o, rows[size_t(i)] * 128, 128); std::copy(r.begin(), r.end(), all.begin() + size_t(i) * 128); rel[size_t(i)] = error(&v[size_t(i) * 128], r.data(), 128).rel; });
            const Err e = error(v.data(), all.data(), v.size());
            std::fprintf(out, "%s\t-1\t8\t%.6f\t%.6f\t0\t0\n", name.c_str(), e.rel, e.slope);
            std::printf("ngram table: 20000 random rows, relative error %.5f, worst row %.5f\n", e.rel, *std::max_element(rel.begin(), rel.end()));
            continue;
        }
        const int cols = int(t.ne[0]);
        if (t.ne.size() == 3) {  // experts, in padded slots; of one width: bodies without a record
            const int rows = int(t.ne[1]), E = int(t.ne[2]); const size_t n = size_t(rows) * cols;
            if (!t.slot_bytes && !t.uniform_slices) { std::printf("WIDTHS %s\n", name.c_str()); ++bad; continue; }
            const size_t slot = t.slot_bytes ? size_t(t.slot_bytes) : size_t(t.bytes) / E - sizeof(X3Record);
            std::vector<char> bank(slot * E); std::vector<float> W(n * E); std::vector<Err> err(E); std::vector<double> dis(E), gpu(E); std::vector<float> K(E);
            parallel(E, [&](int e) {
                char * s = bank.data() + slot * e; t.read_slice_body(uint64_t(e), s, slot, false);
                cpu::X3BodyView v; if (!cpu::x3_body_parse(s, slot, rows, cols, v)) throw std::runtime_error("slot " + name);
                K[e] = float(v.kh) / 2;
                float * w = W.data() + n * e; cpu::x3_dequant_f32(v, w);
                std::vector<float> w2(n); for (int k = 0; k < rows / 128; ++k) x3dec::rows128(v.trellis, v.suh, v.svh, rows, cols, 8 * v.kh, k, w2.data() + size_t(k) * 128 * cols);
                dis[e] = differ(w, w2.data(), n); err[e] = error(w, read_f32(ref_path, o, n * e, n).data(), n);
            });
            const auto * fmt = expert_weight_format(GGML_X3); const int T = E / 8;
            std::vector<float> x(size_t(T) * cols); for (float & f : x) f = gauss(rng);
            std::vector<__half> xh(x.size()); for (size_t i = 0; i < x.size(); ++i) { xh[i] = __float2half_rn(x[i]); x[i] = __half2float(xh[i]); }
            std::vector<int> ids(E); for (int e = 0; e < E; ++e) ids[e] = e; std::shuffle(ids.begin(), ids.end(), rng);
            void * db, * dx, * dy, * di; ck(cudaMalloc(&db, bank.size())); ck(cudaMalloc(&dx, xh.size() * 2)); ck(cudaMalloc(&dy, size_t(E) * rows * 2)); ck(cudaMalloc(&di, E * 4));
            ck(cudaMemcpy(db, bank.data(), bank.size(), cudaMemcpyHostToDevice)); ck(cudaMemcpy(dx, xh.data(), xh.size() * 2, cudaMemcpyHostToDevice)); ck(cudaMemcpy(di, ids.data(), E * 4, cudaMemcpyHostToDevice));
            Mat m; m.p = db; m.type = GGML_X3; m.rows = rows * E; m.cols = cols; m.fmt = fmt; m.layout = uint32_t(slot); if (t.slice_layouts) m.slot_layouts = t.slice_layouts->data();
            fmt->warm_expert_bank(rows, cols, slot);
            fmt->expert_matvec(m, static_cast<__half *>(dx), static_cast<__nv_bfloat16 *>(dy), rows, static_cast<int *>(di), T, 8, false, nullptr);
            std::vector<uint16_t> y(size_t(E) * rows); ck(cudaDeviceSynchronize()); ck(cudaMemcpy(y.data(), dy, y.size() * 2, cudaMemcpyDeviceToHost)); fmt->check_expert_slots();
            for (void * p : {db, dx, dy, di}) cudaFree(p);
            parallel(E, [&](int i) {
                const int e = ids[i]; const float * w = W.data() + n * e, * in = x.data() + size_t(i / 8) * cols; std::vector<float> want(rows), got(rows);
                for (int r = 0; r < rows; ++r) { double s = 0; for (int c = 0; c < cols; ++c) s += double(w[size_t(r) * cols + c]) * in[c]; want[r] = float(s); got[r] = bf(y[size_t(i) * rows + r]); }
                gpu[e] = differ(got.data(), want.data(), rows);
            });
            for (int e = 0; e < E; ++e) std::fprintf(out, "%s\t%d\t%g\t%.6f\t%.6f\t%.2e\t%.2e\n", name.c_str(), e, K[e], err[e].rel, err[e].slope, dis[e], gpu[e]);
            std::printf("%s worst error %.4f decoders %.1e gpu %.1e\n", name.c_str(), std::max_element(err.begin(), err.end(), [](Err p, Err q) { return p.rel < q.rel; })->rel,
                        *std::max_element(dis.begin(), dis.end()), *std::max_element(gpu.begin(), gpu.end()));
            std::fflush(stdout); continue;
        }
        uint64_t n = 1; for (auto d : t.ne) n *= d;
        const auto want = read_f32(ref_path, o, 0, n); std::vector<float> v(n); double K = 0, dis = 0, gpu = 0;
        const GgufBytes raw = kfc.tensor(name);
        if (t.type == GGML_X3) {
            const int rows = int(t.ne[1]); X3Record r; std::memcpy(&r, raw.data, sizeof r); K = double(r.words) / 16;
            cpu::x3_dequant_records_f32(raw.data, raw.size, v.data(), rows, cols, name);
            std::vector<float> w2(n); const auto * tr = reinterpret_cast<const uint16_t *>(raw.data + sizeof r); const auto * su = tr + size_t(rows / 16) * (cols / 16) * r.words;
            parallel(rows / 128, [&](int k) { x3dec::rows128(tr, su, su + cols, rows, cols, int(r.words), k, w2.data() + size_t(k) * 128 * cols); });
            dis = differ(v.data(), w2.data(), n);
            const auto * fmt = weight_format(GGML_X3); std::vector<void *> mem;
            const Mat m = fmt->load(std::vector<char>(raw.data, raw.data + raw.size), rows, cols, [&](const void * p, size_t b) -> const void * { void * d; ck(cudaMalloc(&d, b)); ck(cudaMemcpy(d, p, b, cudaMemcpyHostToDevice)); mem.push_back(d); return d; }, nullptr);
            const int N = 8; std::vector<__half> xh(size_t(N) * cols); for (auto & h : xh) h = __float2half_rn(gauss(rng));
            void * dx, * dy; ck(cudaMalloc(&dx, xh.size() * 2)); ck(cudaMalloc(&dy, size_t(N) * rows * 4)); ck(cudaMemcpy(dx, xh.data(), xh.size() * 2, cudaMemcpyHostToDevice));
            const int step = std::min(N, fmt->max_exact_cols());
            for (int b = 0; b < N; b += step) fmt->matvec_f32(m, static_cast<__half *>(dx) + size_t(b) * cols, static_cast<float *>(dy) + size_t(b) * rows, std::min(step, N - b), nullptr);
            std::vector<float> y(size_t(N) * rows), z(y.size()); ck(cudaDeviceSynchronize()); ck(cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost));
            parallel(N, [&](int i) { for (int q = 0; q < rows; ++q) { double s = 0; for (int c = 0; c < cols; ++c) s += double(v[size_t(q) * cols + c]) * __half2float(xh[size_t(i) * cols + c]); z[size_t(i) * rows + q] = float(s); } });
            gpu = differ(y.data(), z.data(), y.size());
            cudaFree(dx); cudaFree(dy); for (void * p : mem) cudaFree(p);
        } else {
            for (uint64_t i = 0; i < n; ++i) {
                if (t.type == GGML_F32) std::memcpy(&v[i], raw.data + 4 * i, 4);
                else { uint16_t h; std::memcpy(&h, raw.data + 2 * i, 2); v[i] = t.type == GGML_BF16 ? bf(h) : x3dec::half(h); }
            }
        }
        const Err e = error(v.data(), want.data(), n);
        std::fprintf(out, "%s\t-1\t%g\t%.6f\t%.6f\t%.2e\t%.2e\n", name.c_str(), K, e.rel, e.slope, dis, gpu);
    }
    std::fclose(out);
    std::printf("CHECK_DONE tensors %zu problems %d\n", seen, bad);
    return bad != 0;
}
