// Unit test for exact whole-vocabulary GPU Gumbel-max sampling against CPU sample_reference().
#include "gumbel_gpu.hpp"

#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace tqllm;

namespace {

void check(cudaError_t e, const char * what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("gumbel_gpu test: ") + what + ": " + cudaGetErrorString(e));
}

void require(bool cond, const std::string & msg) {
    if (!cond) throw std::runtime_error("gumbel_gpu test FAIL: " + msg);
}

void run_parity(int vocab, int rows, const SamplingParams & sp, const std::vector<uint32_t> & recent,
                const std::vector<uint32_t> & verify_ids, const std::vector<float> & h_logits,
                GumbelGpuSampler & sampler, const std::string & label) {
    float * d_logits = nullptr;
    int * d_out = nullptr;
    check(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)), "alloc logits");
    check(cudaMalloc(&d_out, size_t(rows) * sizeof(int)), "alloc out");
    check(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice), "upload logits");

    std::vector<uint32_t> pos(static_cast<size_t>(rows));
    for (int r = 0; r < rows; ++r) pos[size_t(r)] = uint32_t(100 + r);

    sampler.sample_rows(d_logits, vocab, rows, sp, pos.data(), recent,
                        verify_ids.empty() ? nullptr : verify_ids.data(), d_out, nullptr);
    std::vector<int> gpu_out(static_cast<size_t>(rows), -99);
    check(cudaMemcpy(gpu_out.data(), d_out, size_t(rows) * sizeof(int), cudaMemcpyDeviceToHost), "download out");
    cudaFree(d_logits);
    cudaFree(d_out);

    std::vector<uint32_t> cur_recent = recent;
    for (int r = 0; r < rows; ++r) {
        if (r > 0 && !verify_ids.empty()) cur_recent.push_back(verify_ids[size_t(r)]);
        std::vector<float> row(h_logits.begin() + ptrdiff_t(size_t(r) * size_t(vocab)),
                               h_logits.begin() + ptrdiff_t(size_t(r + 1) * size_t(vocab)));
        const bool has_fin = mask_nonfinite_logits(row.data(), vocab);
        if (!has_fin) {
            require(gpu_out[size_t(r)] == -1, label + " row " + std::to_string(r) + " expected -1 for all-nonfinite");
        } else {
            const uint32_t ref = sample_reference(row.data(), vocab, sp, cur_recent, gumbel_key(sp.seed, pos[size_t(r)]));
            require(gpu_out[size_t(r)] == int(ref),
                    label + " row " + std::to_string(r) + ": gpu=" + std::to_string(gpu_out[size_t(r)]) +
                    " != ref=" + std::to_string(ref));
        }
    }
}

}  // namespace

int main() try {
    GumbelGpuSampler sampler;
    std::mt19937 rng(20261215u);
    std::normal_distribution<float> nd(0.f, 2.5f);

    // 1. Realistic DS41 vocab size (129280), n=1 and n=6, unpenalized (default temp=1.0, top_p=1.0, top_k=0).
    constexpr int V = 129280;
    {
        std::vector<float> lg(size_t(6) * size_t(V));
        for (float & x : lg) x = nd(rng);
        // Inject sharp peaks and non-finite entries in some rows.
        lg[12345] = 14.2f;
        lg[size_t(V) + 99999] = std::numeric_limits<float>::quiet_NaN();
        lg[size_t(V) + 7] = std::numeric_limits<float>::infinity();
        lg[size_t(2) * size_t(V) + 42] = -std::numeric_limits<float>::infinity();
        SamplingParams sp{};
        sp.temperature = 1.0f;
        sp.top_p = 1.0f;
        sp.top_k = 0;
        sp.seed = 0xdeadbeef12345678ull;
        run_parity(V, 1, sp, {}, {}, std::vector<float>(lg.begin(), lg.begin() + V), sampler, "V129k n=1");
        run_parity(V, 6, sp, {}, {}, lg, sampler, "V129k n=6");
    }

    // 2. Penalized sampling (repeat + frequency + presence) with sliding recent window across verify_ids.
    {
        constexpr int V2 = 32000;
        constexpr int N2 = 18;  // > kMaxRows (16) to test chunking
        std::vector<float> lg(size_t(N2) * size_t(V2));
        for (float & x : lg) x = nd(rng);
        // Boost tokens in recent so penalties decisively alter the winner.
        std::vector<uint32_t> recent(80);
        for (size_t i = 0; i < recent.size(); ++i) recent[i] = uint32_t((i * 17) % 100);
        std::vector<uint32_t> vids(static_cast<size_t>(N2));
        for (int r = 0; r < N2; ++r) {
            vids[size_t(r)] = uint32_t(50 + r);
            lg[size_t(r) * size_t(V2) + vids[size_t(r)]] = 9.0f;
            lg[size_t(r) * size_t(V2) + 17] = 8.5f;
        }
        SamplingParams sp{};
        sp.temperature = 0.7f;
        sp.top_p = 1.0f;
        sp.top_k = 0;
        sp.repeat = 1.25f;
        sp.frequency = 0.4f;
        sp.presence = 0.6f;
        sp.seed = 42ull;
        run_parity(V2, N2, sp, recent, vids, lg, sampler, "penalized chunked N=18");
    }

    // 3. All-nonfinite row returns -1 sentinel while sibling finite row still samples cleanly.
    {
        constexpr int V3 = 4096;
        std::vector<float> lg(size_t(2) * size_t(V3), std::numeric_limits<float>::quiet_NaN());
        for (int i = 0; i < V3; ++i) lg[size_t(V3) + size_t(i)] = float(i % 7) - 3.0f;
        SamplingParams sp{};
        sp.temperature = 0.8f;
        sp.top_p = 1.0f;
        sp.top_k = 0;
        sp.seed = 999ull;
        run_parity(V3, 2, sp, {}, {}, lg, sampler, "all-nonfinite row 0");
    }

    // 4. NemoChonk vocab (262144) across flat + peaked logits, wide temperatures, near-ties, and near-1 u.
    {
        constexpr int V4 = 262144;
        constexpr int kStride = GumbelGpuSampler::kBlocksPerRow * 256;
        SamplingParams sp_base{};
        sp_base.temperature = 1.0f;
        sp_base.top_p = 1.0f;
        sp_base.top_k = 0;
        sp_base.seed = 0x55aa55aaull;

        std::vector<float> lg(size_t(4) * size_t(V4));
        for (float & x : lg) x = nd(rng);
        // Row 1: flat zero logits (exercises tightest near-tie margins & Taylor near u -> 1).
        std::fill(lg.begin() + V4, lg.begin() + 2 * V4, 0.f);
        // Row 2: engineered sub-1e-5 near-tie within the same thread stride to trigger exact rescan.
        const uint64_t k2 = gumbel_key(sp_base.seed, 102u);
        const int i_a = 123;
        const int i_b = i_a + kStride;
        const double ga = gumbel(k2, uint32_t(i_a));
        const double gb = gumbel(k2, uint32_t(i_b));
        std::fill(lg.begin() + 2 * V4, lg.begin() + 3 * V4, -50.f);
        lg[size_t(2) * V4 + size_t(i_a)] = 20.0f;
        lg[size_t(2) * V4 + size_t(i_b)] = float(20.0 + (ga - gb));  // within 1 FP32 ULP of exact tie
        // Row 3: boost the exact token with largest gumbel_bits (closest to u = 1 - 2^-24).
        uint32_t max_bits = 0u;
        int max_id = 0;
        const uint64_t k3 = gumbel_key(sp_base.seed, 103u);
        for (int i = 0; i < V4; ++i) {
            const uint32_t b = gumbel_bits(k3, uint32_t(i));
            if (b > max_bits) { max_bits = b; max_id = i; }
        }
        lg[size_t(3) * V4 + size_t(max_id)] = 15.0f;
        for (float T : {1e-25f, 1e-6f, 0.05f, 1.0f, 10.0f, 1e4f, 1e25f}) {
            SamplingParams sp = sp_base;
            sp.temperature = T;
            run_parity(V4, 4, sp, {}, {}, lg, sampler, "V262k T=" + std::to_string(T));
        }

        // Extreme magnitude logits (>= 1e30f) triggering force_exact fallback + tiny vocabs (< kStride).
        lg[size_t(3) * V4 + 7] = 1e32f;
        lg[size_t(3) * V4 + 9] = -1e32f;
        run_parity(V4, 4, sp_base, {}, {}, lg, sampler, "V262k extreme-1e32");

        for (int small_v : {1, 7, 33, 257}) {
            std::vector<float> slg(size_t(small_v), 0.25f);
            run_parity(small_v, 1, sp_base, {}, {}, slg, sampler, "small_v=" + std::to_string(small_v));
        }
    }

    // 5. Edge-case exactness: penalty NaN/overflow, exact FP64 tie-breaking, stage-2 warp-1 winners,
    //    cross-thread/cross-warp near-ties, and block-wide has_fin_cand == false with force_exact + NaN.
    {
        constexpr int kStride = GumbelGpuSampler::kBlocksPerRow * 256;
        constexpr int kWarp1Base = 32 * 256;
        const float kNan = std::numeric_limits<float>::quiet_NaN();
        const float kFltMax = std::numeric_limits<float>::max();
        SamplingParams sp{};
        sp.temperature = 1.0f;
        sp.top_p = 1.0f;
        sp.top_k = 0;
        sp.seed = 0x13579bdf2468ace0ull;

        // 5a. Penalty-generated NaN (+Inf - +Inf) must sanitize to -Inf and not defeat finite winner.
        {
            std::vector<float> lg(17, 0.f);
            lg[8] = 100.f;
            lg[16] = kFltMax;
            SamplingParams sp_nan = sp;
            sp_nan.repeat = 0.5f;
            sp_nan.frequency = kFltMax;
            run_parity(17, 1, sp_nan, {16u, 16u}, {}, lg, sampler, "penalty-nan-sanitized");
        }

        // 5b. Deterministic exact FP64 tie-breaking (va == vb && ia < ib), including stage-2 warp-0 vs warp-1.
        {
            constexpr int V_tie = kStride + 1;
            std::vector<float> lg(size_t(V_tie), 0.f);
            lg[kWarp1Base] = 0x1p60f;
            lg[kStride] = 0x1p60f;
            run_parity(V_tie, 1, sp, {}, {}, lg, sampler, "exact-tie-0x1p60-cross-warp");

            constexpr int V5 = 32768;
            std::vector<float> lg3(size_t(3) * size_t(V5), 0.f);
            lg3[123] = 1e8f;
            lg3[123 + kStride] = 1e8f;                        // same-thread exact tie
            lg3[size_t(V5) + 123] = 1e8f;
            lg3[size_t(V5) + 124] = 1e8f;                     // cross-thread same-block exact tie
            lg3[size_t(2) * V5 + kWarp1Base + 123] = 1e8f;
            lg3[size_t(2) * V5 + 123] = 1e8f;                 // stage-2 warp-0 vs warp-1 exact tie
            SamplingParams sp_tiny = sp;
            sp_tiny.temperature = 1e-10f;
            run_parity(V5, 3, sp_tiny, {}, {}, lg3, sampler, "exact-tie-1e8-tinyT");
        }

        // 5c. Sole finite logit in stage-2 warp 1 (blocks 32..63) + cross-thread / cross-warp near-ties.
        {
            constexpr int V5 = 32768;
            std::vector<float> lg(size_t(3) * size_t(V5), -50.f);
            // Row 0: sole finite logit in stage-2 warp 1, all others NaN.
            std::fill(lg.begin(), lg.begin() + V5, kNan);
            lg[kWarp1Base + 77] = -2.5f;
            // Row 1: cross-thread same-block near-tie (keeps both threads alive for FP64 without rescan).
            const uint64_t k1 = gumbel_key(sp.seed, 101u);
            lg[size_t(V5) + 123] = 20.0f;
            lg[size_t(V5) + 124] = float(20.0 + (gumbel(k1, 123u) - gumbel(k1, 124u)));
            // Row 2: cross-warp stage-2 near-tie (block 0 vs block 32).
            const uint64_t k2 = gumbel_key(sp.seed, 102u);
            lg[size_t(2) * V5 + 123] = 20.0f;
            lg[size_t(2) * V5 + kWarp1Base + 123] =
                float(20.0 + (gumbel(k2, 123u) - gumbel(k2, uint32_t(kWarp1Base + 123))));
            run_parity(V5, 3, sp, {}, {}, lg, sampler, "warp1-sole-and-cross-near-ties");
        }

        // 5d. Penalty-triggered force_exact (magnitude >= 1e30, -Inf, +Inf), penalized same-thread near-tie,
        //     and block-wide has_fin_cand == false with force_exact + NaN (-Inf tie to token 0).
        {
            constexpr int V5 = 32768;
            // Penalized |pl| >= 1e30 via repeat = 0.01f.
            {
                std::vector<float> lg(size_t(V5), -5.f);
                lg[kWarp1Base + 5] = 1e29f;
                SamplingParams sp_p = sp;
                sp_p.repeat = 0.01f;
                run_parity(V5, 1, sp_p, {uint32_t(kWarp1Base + 5)}, {}, lg, sampler, "penalty-force-exact-1e31");
            }
            // Penalized -Inf overflow + NaN at token 0 (row 0 has finite -10f winner; row 1 all NaN except
            // -1e38f -> -Inf so lowest-ID token 0 wins the -Inf tie; row 2 all NaN except -1e32f finite).
            {
                std::vector<float> lg(size_t(3) * size_t(V5), kNan);
                lg[100] = -10.f;
                lg[kWarp1Base + 9] = -1e38f;
                lg[size_t(V5) + kWarp1Base + 9] = -1e38f;
                lg[size_t(2) * V5 + kWarp1Base + 5] = -1e32f;
                SamplingParams sp_p = sp;
                sp_p.repeat = 4.0f;
                run_parity(V5, 3, sp_p, {uint32_t(kWarp1Base + 9)}, {}, lg, sampler, "penalty-neginf-and-force-exact-nan");
            }
            // Penalized +Inf via repeat = 0.0f.
            {
                std::vector<float> lg(size_t(V5), 0.f);
                lg[kWarp1Base + 3] = 1.0f;
                SamplingParams sp_p = sp;
                sp_p.repeat = 0.0f;
                run_parity(V5, 1, sp_p, {uint32_t(kWarp1Base + 3)}, {}, lg, sampler, "penalty-posinf-repeat0");
            }
            // Penalized same-thread near-tie exercising lookup_penalty inside the exact rescan.
            {
                std::vector<float> lg(size_t(V5), -50.f);
                const uint64_t k0 = gumbel_key(sp.seed, 100u);
                const uint32_t ia = 123u;
                const uint32_t ib = ia + uint32_t(kStride);
                // Token ia is penalized with repeat = 1.25f and presence = 1.0f: pl(ia) = 25.0 / 1.25 - 1.0 = 19.0f.
                lg[ia] = 25.0f;
                lg[ib] = float(19.0 + (gumbel(k0, ia) - gumbel(k0, ib)));
                SamplingParams sp_p = sp;
                sp_p.repeat = 1.25f;
                sp_p.presence = 1.0f;
                run_parity(V5, 1, sp_p, {ia}, {}, lg, sampler, "penalty-same-thread-near-tie");
            }
        }
    }

    std::puts("gumbel_gpu: ok");
    return 0;
} catch (const std::exception & e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
