#include "ds41_dspark.hpp"
#include "ds41_kernels.cuh"

#include "common_kernels.cuh"
#include "dequant.hpp"
#include "moe_common.cuh"
#include "moe_kernels.cuh"
#include "quant_kernels.cuh"
#include "x3_record.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <thread>
#if defined(__linux__)
#include <sys/mman.h>
#endif

namespace tqllm {
namespace {
using namespace tqllm_cuda;

inline float dspark_bf16_to_f32(uint16_t b) noexcept {
    const uint32_t u = uint32_t(b) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline float dspark_f16_to_f32(uint16_t h) noexcept {
    const uint32_t s = uint32_t(h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1Fu;
    const uint32_t m = h & 0x3FFu;
    uint32_t f;
    if (e == 0) {
        if (m == 0) {
            f = s;
        } else {
            int ee = -1;
            uint32_t mm = m;
            do { ++ee; mm <<= 1; } while (!(mm & 0x400u));
            f = s | (uint32_t(127 - 15 - ee) << 23) | ((mm & 0x3FFu) << 13);
        }
    } else if (e == 31) {
        f = s | 0x7F800000u | (m << 13);
    } else {
        f = s | ((e + 112u) << 23) | (m << 13);
    }
    float out;
    std::memcpy(&out, &f, sizeof(out));
    return out;
}

inline uint16_t dspark_f32_to_f16(float v) noexcept {
    uint32_t u;
    std::memcpy(&u, &v, sizeof(u));
    const uint32_t sign = (u >> 16) & 0x8000u;
    const int exp = int((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x7FFFFFu;
    if (exp >= 31) return uint16_t(sign | 0x7BFFu);  // clamp finite overflow to max FP16
    if (exp <= 0) {
        if (exp < -10) return uint16_t(sign);
        mant |= 0x800000u;
        const int shift = 14 - exp;
        const uint32_t half_bit = uint32_t(1) << (shift - 1);
        uint32_t r = (mant + half_bit - 1u + ((mant >> shift) & 1u)) >> shift;
        return uint16_t(sign | r);
    }
    const uint32_t r = mant + 0xFFFu + ((mant >> 13) & 1u);
    if (r & 0x800000u) {
        if (exp + 1 >= 31) return uint16_t(sign | 0x7BFFu);
        return uint16_t(sign | (uint32_t(exp + 1) << 10));
    }
    return uint16_t(sign | (uint32_t(exp) << 10) | (r >> 13));
}

// Quantize one BF16/F16 expert matrix [rows, cols] (cols % 32 == 0) into GGML_Q8_0 blocks (34 bytes per 32 weights).
void dspark_quantize_fp_to_q8_0(const uint16_t * src, bool src_bf16, int rows, int cols, uint8_t * dst) {
    if (rows < 0 || cols < 0 || (cols % 32) != 0)
        throw std::invalid_argument("deepseek41 dspark: Q8_0 quantization requires cols % 32 == 0");
    const int nb = cols / 32;
    for (int r = 0; r < rows; ++r) {
        const uint16_t * srow = src + size_t(r) * size_t(cols);
        uint8_t * drow = dst + size_t(r) * size_t(nb) * 34u;
        for (int b = 0; b < nb; ++b) {
            float vals[32];
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) {
                const uint16_t raw = srow[b * 32 + i];
                const float fv = src_bf16 ? dspark_bf16_to_f32(raw) : dspark_f16_to_f32(raw);
                vals[i] = fv;
                amax = std::max(amax, std::fabs(fv));
            }
            const uint16_t dh = dspark_f32_to_f16(amax / 127.0f);
            const float d = dspark_f16_to_f32(dh);
            const float inv = d > 0.0f ? (1.0f / d) : 0.0f;
            uint8_t * blk = drow + size_t(b) * 34u;
            std::memcpy(blk, &dh, 2);
            for (int i = 0; i < 32; ++i) {
                int q = int(std::lrintf(vals[i] * inv));
                q = std::clamp(q, -127, 127);
                blk[2 + i] = uint8_t(int8_t(q));
            }
        }
    }
}

// Quantize one BF16/F16 expert matrix [rows, cols] (cols % 256 == 0) into GGML_Q4_K blocks (144 bytes per 256 weights).
// Matches cpu::q4k_block / cpu::q45k_rows_mm_avx2 layout (d, dmin, 12B packed 6-bit scales/mins, 128B nibbles).
void dspark_quantize_fp_to_q4_k(const uint16_t * src, bool src_bf16, int rows, int cols, uint8_t * dst) {
    if (rows < 0 || cols < 0 || (cols % 256) != 0)
        throw std::invalid_argument("deepseek41 dspark: Q4_K quantization requires cols % 256 == 0");
    const int nb = cols / 256;
    for (int r = 0; r < rows; ++r) {
        const uint16_t * srow = src + size_t(r) * size_t(cols);
        uint8_t * drow = dst + size_t(r) * size_t(nb) * 144u;
        for (int b = 0; b < nb; ++b) {
            float x[256];
            float sub_scale[8], sub_min[8];
            float max_scale = 0.0f, max_min = 0.0f;
            for (int j = 0; j < 8; ++j) {
                float xmin = 0.0f, xmax = 0.0f;
                const uint16_t * sb = srow + b * 256 + j * 32;
                float * xb = x + j * 32;
                for (int i = 0; i < 32; ++i) {
                    const float fv = src_bf16 ? dspark_bf16_to_f32(sb[i]) : dspark_f16_to_f32(sb[i]);
                    xb[i] = fv;
                    xmin = std::min(xmin, fv);
                    xmax = std::max(xmax, fv);
                }
                sub_scale[j] = (xmax - xmin) / 15.0f;
                sub_min[j] = -xmin;
                max_scale = std::max(max_scale, sub_scale[j]);
                max_min = std::max(max_min, sub_min[j]);
            }
            const uint16_t d_h = dspark_f32_to_f16(max_scale / 63.0f);
            const uint16_t dm_h = dspark_f32_to_f16(max_min / 63.0f);
            const float d = dspark_f16_to_f32(d_h);
            const float dm = dspark_f16_to_f32(dm_h);
            const float inv_d = d > 0.0f ? (1.0f / d) : 0.0f;
            const float inv_dm = dm > 0.0f ? (1.0f / dm) : 0.0f;
            uint8_t Ls[8], Lm[8];
            for (int j = 0; j < 8; ++j) {
                Ls[j] = uint8_t(std::clamp<int>(int(std::lrintf(sub_scale[j] * inv_d)), 0, 63));
                Lm[j] = uint8_t(std::clamp<int>(int(std::lrintf(sub_min[j] * inv_dm)), 0, 63));
            }
            uint8_t * blk = drow + size_t(b) * 144u;
            std::memcpy(blk, &d_h, 2);
            std::memcpy(blk + 2, &dm_h, 2);
            uint8_t * sc = blk + 4;
            for (int j = 0; j < 4; ++j) {
                sc[j] = uint8_t(Ls[j] | ((Ls[j + 4] >> 4) << 6));
                sc[j + 4] = uint8_t(Lm[j] | ((Lm[j + 4] >> 4) << 6));
                sc[j + 8] = uint8_t((Ls[j + 4] & 0xFu) | ((Lm[j + 4] & 0xFu) << 4));
            }
            uint8_t * qs = blk + 16;
            for (int jj = 0; jj < 4; ++jj) {
                const float s0 = d * float(Ls[2 * jj]), m0 = dm * float(Lm[2 * jj]);
                const float s1 = d * float(Ls[2 * jj + 1]), m1 = dm * float(Lm[2 * jj + 1]);
                const float inv0 = s0 > 0.0f ? (1.0f / s0) : 0.0f;
                const float inv1 = s1 > 0.0f ? (1.0f / s1) : 0.0f;
                const float * x0 = x + 64 * jj;
                const float * x1 = x0 + 32;
                uint8_t * qout = qs + 32 * jj;
                for (int l = 0; l < 32; ++l) {
                    const int q0 = std::clamp<int>(int(std::lrintf((x0[l] + m0) * inv0)), 0, 15);
                    const int q1 = std::clamp<int>(int(std::lrintf((x1[l] + m1) * inv1)), 0, 15);
                    qout[l] = uint8_t(q0 | (q1 << 4));
                }
            }
        }
    }
}
}  // namespace

void Ds41Dspark::ensure_a8_ws(size_t bytes) {
    if (bytes <= a8_ws_bytes_) return;
    if (a8_ws_ && stream_) ds41_check(cudaStreamSynchronize(stream_), "syncing before resizing DSpark FITQ A8 workspace");
    void * ptr = nullptr;
    ds41_check(cudaMalloc(&ptr, bytes), "allocating DSpark FITQ A8 workspace");
    const size_t old = a8_ws_bytes_;
    a8_ws_alloc_.reset(ptr);
    a8_ws_ = ptr;
    a8_ws_bytes_ = bytes;
    total_device_bytes_ = total_device_bytes_ - old + bytes;
}

void * Ds41Dspark::alloc(size_t bytes) {
    if (!bytes) return nullptr;
    void * ptr = nullptr;
    ds41_check(cudaMalloc(&ptr, bytes), "allocating DSpark CUDA memory");
    memory_.emplace_back(ptr);
    total_device_bytes_ += bytes;
    return ptr;
}

const void * Ds41Dspark::upload(const void * src, size_t bytes) {
    void * ptr = alloc(bytes);
    ds41_check(cudaMemcpyAsync(ptr, src, bytes, cudaMemcpyHostToDevice, stream_), "uploading DSpark weights");
    ds41_check(cudaStreamSynchronize(stream_), "syncing DSpark weight upload");
    return ptr;
}

Ds41Dspark::Ds41Dspark(const GgufFile & g, Ds41DsparkConfig dcfg, const Ds41Config & target_cfg,
                       Ds41RowReader & embed_reader, KvMemory & kv_memory, bool reference_quant, cudaStream_t stream,
                       bool cpu_offload_experts, const Mat * target_lm_head)
    : cfg_(std::move(dcfg)), embed_reader_(embed_reader), reference_quant_(reference_quant),
      stream_(stream) {
    ds41_validate_dspark_schema(g, cfg_);

    // Single-source-of-truth CPU offload predicate shared with ds41_dspark_split_info() (clean GPU fallback).
    const bool use_cpu_x3 = cpu_offload_experts && ds41_dspark_cpu_x3_supported(g);
    if (!use_cpu_x3 && cpu_offload_experts && ds41_dspark_cpu_offload_supported(g))
        cpu_pool_ = std::make_unique<MoeCpuPool>(cfg_.hidden, cfg_.ff_exp, cfg_.n_layer);
    if (use_cpu_x3) cpu_x3_layers_.resize(size_t(cfg_.n_layer));

    const auto put = [this](const void * data, size_t bytes) { return upload(data, bytes); };
    auto load_vec = [&](const std::string & name) { return ds41_load_vec_f32(g, name, put); };
    auto load_mat = [&](const std::string & name, int groups = 1) {
        return ds41_load_matrix(g, name, groups, /*allow_tile_dense=*/true, put, stream_, "deepseek41 dspark");
    };
    auto load_exp_stack = [&](const std::string & name) {
        const auto & t = g.tensors.at(name);
        auto raw = g.read(t);
        const int cols = int(t.ne[0]);
        const int rows_total = int(t.ne[1] * t.ne[2]);
        const auto * fmt = expert_weight_format(t.type);
        if (!fmt) throw std::runtime_error("deepseek41 dspark: no CUDA WeightFormat for experts " + name);
        Mat m = fmt->load(raw, rows_total, cols, put, stream_);
        if (!m.fmt || !m.fmt->has_expert_matvec())
            throw std::runtime_error("deepseek41 dspark: format lacks expert_matvec for " + name);
        return m;
    };

    fc_ = load_mat("fc.weight");
    enc_norm_ = load_vec("enc.output_norm.weight");
    output_norm_ = load_vec("output_norm.weight");
    {
        const auto & mw1 = g.tensors.at("markov_w1.weight");
        if (mw1.type == GGML_BF16) markov_w1_type_ = DsparkRowType::BF16;
        else if (mw1.type == GGML_F16) markov_w1_type_ = DsparkRowType::F16;
        else if (mw1.type == GGML_F32) markov_w1_type_ = DsparkRowType::F32;
        else throw std::runtime_error("deepseek41 dspark: markov_w1.weight must be BF16, F16, or F32");
        const auto raw = g.read(mw1);
        markov_w1_ = upload(raw.data(), raw.size());
    }
    markov_w2_ = load_mat("markov_w2.weight");
    if (cfg_.has_confidence_head) {
        conf_proj_ = load_vec("conf_proj.weight");
        if (const auto bit = g.tensors.find("conf_proj.bias"); bit != g.tensors.end()) {
            const uint32_t bt = bit->second.type;
            if (bt != GGML_F32 && bt != GGML_F16 && bt != GGML_BF16)
                throw std::runtime_error("deepseek41 dspark: conf_proj.bias must be F32, F16, or BF16");
            const size_t need_b = (bt == GGML_F32) ? 4u : 2u;
            const auto raw = g.read(bit->second);
            if (raw.size() < need_b)
                throw std::runtime_error("deepseek41 dspark: truncated conf_proj.bias tensor");
            float bias = 0.0f;
            dequantize_host(bt, raw.data(), &bias, 1);
            if (!std::isfinite(bias))
                throw std::runtime_error("deepseek41 dspark: non-finite conf_proj.bias");
            conf_bias_ = bias;
        }
    }

    // Precompute window RoPE frequencies matching target window RoPE.
    Ds41Config rope_cfg = target_cfg;
    rope_cfg.rope_dim = cfg_.rope_dim;
    rope_cfg.rope_theta = cfg_.rope_theta;
    const auto freqs = ds41_rope_freqs(rope_cfg, false);
    rope_freqs_ = static_cast<const float *>(upload(freqs.data(), freqs.size() * sizeof(float)));

    const auto * gmode = debug_value("graphs");
    disable_graphs_ = (gmode && *gmode == "eager");
    {
        GraphCachePolicy tpol{};
        tpol.max_slots = 2;
        tpol.warmup_hits = 1;
        GraphRunnerHooks hooks{};
        hooks.tag = "deepseek41 dspark";
        graph_trunk_.configure(tpol, hooks);
        GraphCachePolicy hpol = tpol;
        hpol.max_slots = 16;
        graph_heads_.configure(hpol, std::move(hooks));
    }

    layers_.resize(size_t(cfg_.n_layer));
    for (int l = 0; l < cfg_.n_layer; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        auto & w = layers_[size_t(l)];
        w.attn = {load_mat(p + "hc_attn_fn.weight"), load_vec(p + "attn_norm.weight"),
                  load_vec(p + "hc_attn_scale.weight"), load_vec(p + "hc_attn_base.weight")};
        w.ffn = {load_mat(p + "hc_ffn_fn.weight"), load_vec(p + "ffn_norm.weight"),
                 load_vec(p + "hc_ffn_scale.weight"), load_vec(p + "hc_ffn_base.weight")};
        w.qa = load_mat(p + "attn_q_a.weight");
        w.qa_norm = load_vec(p + "attn_q_a_norm.weight");
        w.qb = load_mat(p + "attn_q_b.weight");
        w.kv = load_mat(p + "attn_kv.weight");
        ds41_warm_pair(w.qa.mat, w.kv.mat);
        w.kv_norm = load_vec(p + "attn_kv_a_norm.weight");
        w.sinks = load_vec(p + "attn_sinks.weight");
        w.oa = ds41_load_grouped_matrix(g, p + "attn_output_a", cfg_.o_groups, /*allow_tile_dense=*/true,
                                        put, stream_, "deepseek41 dspark");
        w.ob = load_mat(p + "attn_output_b.weight");
        w.router = load_mat(p + "ffn_gate_inp.weight");
        w.router_bias = load_vec(p + "exp_probs_b.bias");
        if (cfg_.n_expert_shared) {
            w.shared_gate = load_mat(p + "ffn_gate_shexp.weight");
            w.shared_up = load_mat(p + "ffn_up_shexp.weight");
            w.shared_down = load_mat(p + "ffn_down_shexp.weight");
            ds41_warm_pair(w.shared_gate.mat, w.shared_up.mat);
        }
        if (use_cpu_x3) {
            const auto & tg = g.tensors.at(p + "ffn_gate_exps.weight");
            const auto & tu = g.tensors.at(p + "ffn_up_exps.weight");
            const auto & td = g.tensors.at(p + "ffn_down_exps.weight");
            const size_t gb = size_t(tg.bytes / uint64_t(cfg_.n_experts) - sizeof(X3Record));
            const size_t ub = size_t(tu.bytes / uint64_t(cfg_.n_experts) - sizeof(X3Record));
            const size_t db = size_t(td.bytes / uint64_t(cfg_.n_experts) - sizeof(X3Record));
            auto & cl = cpu_x3_layers_[size_t(l)];
            cl.desc = {GGML_X3, GGML_X3, GGML_X3, {gb, 0, ub, 0, db, 0}, cfg_.swiglu_clamp_exp[size_t(l)]};
            cl.stride = gb + ub + db;
            cl.blocks.resize(size_t(cfg_.n_experts) * cl.stride);
            const int n_thr = std::max(1, std::min(8, int(std::thread::hardware_concurrency())));
            std::atomic<int> next_e{0};
            std::mutex err_mu;
            std::exception_ptr err;
            auto worker = [&] {
                for (int e; (e = next_e.fetch_add(1, std::memory_order_relaxed)) < cfg_.n_experts;) {
                    try {
                        char * base = cl.blocks.data() + size_t(e) * cl.stride;
                        tg.read_slice_body(uint64_t(e), base, gb, false);
                        tu.read_slice_body(uint64_t(e), base + gb, ub, false);
                        td.read_slice_body(uint64_t(e), base + gb + ub, db, false);
                    } catch (...) {
                        std::lock_guard<std::mutex> lk(err_mu);
                        if (!err) err = std::current_exception();
                    }
                }
            };
            std::vector<std::thread> threads;
            threads.reserve(size_t(n_thr - 1));
            try {
                for (int t = 1; t < n_thr; ++t) threads.emplace_back(worker);
            } catch (...) {
                next_e.store(cfg_.n_experts, std::memory_order_relaxed);
                for (auto & t : threads) if (t.joinable()) t.join();
                throw;
            }
            worker();
            for (auto & t : threads) t.join();
            if (err) std::rethrow_exception(err);
#if defined(__linux__)
            if (!cl.blocks.empty()) {
                (void) ::madvise(cl.blocks.data(), cl.blocks.size(), MADV_WILLNEED);
                if (::mlock(cl.blocks.data(), cl.blocks.size()) == 0) cl.mlocked = true;
            }
#endif
        } else if (cpu_pool_) {
            const auto & tg = g.tensors.at(p + "ffn_gate_exps.weight");
            const auto & tu = g.tensors.at(p + "ffn_up_exps.weight");
            const auto & td = g.tensors.at(p + "ffn_down_exps.weight");
            if (tg.type == GGML_BF16 || tg.type == GGML_F16) {
                const bool src_bf16 = (tg.type == GGML_BF16);
                const bool use_q4k = (cfg_.hidden % 256) == 0 && (cfg_.ff_exp % 256) == 0;
                const uint32_t q_type = use_q4k ? GGML_Q4_K : GGML_Q8_0;
                const size_t q_gu_e = use_q4k
                    ? (size_t(cfg_.ff_exp) * size_t(cfg_.hidden / 256) * 144u)
                    : (size_t(cfg_.ff_exp) * size_t(cfg_.hidden / 32) * 34u);
                const size_t q_dn_e = use_q4k
                    ? (size_t(cfg_.hidden) * size_t(cfg_.ff_exp / 256) * 144u)
                    : (size_t(cfg_.hidden) * size_t(cfg_.ff_exp / 32) * 34u);
                std::vector<uint8_t> q_g(size_t(cfg_.n_experts) * q_gu_e);
                std::vector<uint8_t> q_u(size_t(cfg_.n_experts) * q_gu_e);
                std::vector<uint8_t> q_d(size_t(cfg_.n_experts) * q_dn_e);
                const size_t fp_gu_e = size_t(cfg_.ff_exp) * size_t(cfg_.hidden) * 2u;
                const size_t fp_dn_e = size_t(cfg_.hidden) * size_t(cfg_.ff_exp) * 2u;
                const bool streamed = tg.read_slice_body && tu.read_slice_body && td.read_slice_body;
                std::vector<char> raw_g, raw_u, raw_d;
                if (!streamed) {
                    raw_g = g.read(tg);
                    raw_u = g.read(tu);
                    raw_d = g.read(td);
                }
                const int n_thr = std::max(1, std::min(16, int(std::thread::hardware_concurrency())));
                std::atomic<int> next_e{0};
                std::mutex err_mu;
                std::exception_ptr err;
                auto quant_mat = [&](const uint16_t * src, int rows, int cols, uint8_t * dst) {
                    if (use_q4k) dspark_quantize_fp_to_q4_k(src, src_bf16, rows, cols, dst);
                    else dspark_quantize_fp_to_q8_0(src, src_bf16, rows, cols, dst);
                };
                auto worker = [&] {
                    std::vector<uint16_t> tmp(streamed ? (std::max(fp_gu_e, fp_dn_e) / 2u) : 0u);
                    for (int e; (e = next_e.fetch_add(1, std::memory_order_relaxed)) < cfg_.n_experts;) {
                        try {
                            if (streamed) {
                                tg.read_slice_body(uint64_t(e), reinterpret_cast<char *>(tmp.data()), fp_gu_e, false);
                                quant_mat(tmp.data(), cfg_.ff_exp, cfg_.hidden, q_g.data() + size_t(e) * q_gu_e);
                                tu.read_slice_body(uint64_t(e), reinterpret_cast<char *>(tmp.data()), fp_gu_e, false);
                                quant_mat(tmp.data(), cfg_.ff_exp, cfg_.hidden, q_u.data() + size_t(e) * q_gu_e);
                                td.read_slice_body(uint64_t(e), reinterpret_cast<char *>(tmp.data()), fp_dn_e, false);
                                quant_mat(tmp.data(), cfg_.hidden, cfg_.ff_exp, q_d.data() + size_t(e) * q_dn_e);
                            } else {
                                quant_mat(reinterpret_cast<const uint16_t *>(raw_g.data() + size_t(e) * fp_gu_e),
                                          cfg_.ff_exp, cfg_.hidden, q_g.data() + size_t(e) * q_gu_e);
                                quant_mat(reinterpret_cast<const uint16_t *>(raw_u.data() + size_t(e) * fp_gu_e),
                                          cfg_.ff_exp, cfg_.hidden, q_u.data() + size_t(e) * q_gu_e);
                                quant_mat(reinterpret_cast<const uint16_t *>(raw_d.data() + size_t(e) * fp_dn_e),
                                          cfg_.hidden, cfg_.ff_exp, q_d.data() + size_t(e) * q_dn_e);
                            }
                        } catch (...) {
                            std::lock_guard<std::mutex> lk(err_mu);
                            if (!err) err = std::current_exception();
                        }
                    }
                };
                std::vector<std::thread> threads;
                threads.reserve(size_t(n_thr - 1));
                try {
                    for (int t = 1; t < n_thr; ++t) threads.emplace_back(worker);
                } catch (...) {
                    next_e.store(cfg_.n_experts, std::memory_order_relaxed);
                    for (auto & t : threads) if (t.joinable()) t.join();
                    throw;
                }
                worker();
                for (auto & t : threads) t.join();
                if (err) std::rethrow_exception(err);
                cpu_pool_->set_layer_bytes(l, q_type, q_type, q_type,
                                           q_g.data(), q_g.size(),
                                           q_u.data(), q_u.size(),
                                           q_d.data(), q_d.size(),
                                           cfg_.n_experts);
            } else {
                const auto raw_g = g.read(tg);
                const auto raw_u = g.read(tu);
                const auto raw_d = g.read(td);
                cpu_pool_->set_layer_bytes(l, tg.type, tu.type, td.type,
                                           raw_g.data(), raw_g.size(),
                                           raw_u.data(), raw_u.size(),
                                           raw_d.data(), raw_d.size(),
                                           cfg_.n_experts);
            }
            cpu_pool_->set_swiglu_limit(l, cfg_.swiglu_clamp_exp[size_t(l)]);
        } else {
            w.exp_gate = load_exp_stack(p + "ffn_gate_exps.weight");
            w.exp_up = load_exp_stack(p + "ffn_up_exps.weight");
            w.exp_down = load_exp_stack(p + "ffn_down_exps.weight");
            // Dispatch dedup through WeightFormat capability (MXFP4, X3, K-quants, etc.).
            w.exp_use_dedup = w.exp_gate.fmt->has_expert_dedup() &&
                              w.exp_gate.fmt == w.exp_up.fmt && w.exp_up.fmt == w.exp_down.fmt;
        }
    }

    // Context KV ring matches the target SWA ring retention so prefix reuse stays valid (allocated through KvMemory).
    ring_cap_ = ds41_dspark_ring_cap(cfg_.sliding_window);
    ctx_kv_.init(kv_memory, cfg_.n_layer, ring_cap_, size_t(cfg_.head_dim) * sizeof(float), 0);
    total_device_bytes_ += ctx_kv_.pool->bytes(KvTier::device);

    const int B = cfg_.block_size;
    const int H = cfg_.hidden, F = cfg_.ff_exp, D = cfg_.head_dim, nh = cfg_.n_heads;
    const int K = cfg_.n_experts_used, E = cfg_.n_experts, hc = cfg_.hc_mult;
    const int og = cfg_.o_groups, orank = cfg_.o_lora_rank;
    const int n_taps = int(cfg_.target_layers.size());

    auto fbuf = [&](size_t n) { return static_cast<float *>(alloc(n * sizeof(float))); };
    auto ibuf = [&](size_t n) { return static_cast<int *>(alloc(n * sizeof(int))); };

    taps_ = fbuf(size_t(ring_cap_) * size_t(n_taps) * size_t(H));
    tap_scales_ = fbuf(size_t(std::max(kIngestTile, B)));
    fused_ = fbuf(size_t(kIngestTile) * size_t(H));
    kv_tmp_ = fbuf(size_t(kIngestTile) * size_t(D));
    proj_half_elems_ = std::max<size_t>({
        size_t(kIngestTile) * size_t(n_taps) * size_t(H),
        size_t(B) * size_t(nh) * size_t(D),
        size_t(B) * size_t(hc) * size_t(H),
        size_t(B) * size_t(cfg_.q_lora_rank),
        size_t(B) * size_t(og) * size_t(orank),
        size_t(B) * size_t(F) * size_t(std::max(1, cfg_.n_expert_shared)),
    });
    x_in_half_ = static_cast<__half *>(alloc(size_t(B) * size_t(H) * sizeof(__half)));
    proj_half_ = static_cast<__half *>(alloc(proj_half_elems_ * sizeof(__half)));
    {
        size_t need_a8 = 0;
        auto track_a8 = [&](const Mat & m, int max_n) {
            if (m.fmt && m.fmt->has_a8())
                need_a8 = std::max(need_a8, m.fmt->a8_workspace_bytes(m, max_n, false));
        };
        track_a8(fc_.mat, std::max(kIngestTile, B));
        track_a8(markov_w2_.mat, 1);
        if (target_lm_head) track_a8(*target_lm_head, max_draft_slots());
        for (const auto & w : layers_) {
            track_a8(w.attn.fn.mat, B);
            track_a8(w.ffn.fn.mat, B);
            track_a8(w.qa.mat, B);
            track_a8(w.qb.mat, B);
            track_a8(w.kv.mat, std::max(kIngestTile, B));
            track_a8(w.oa.mat, B);
            for (const auto & gm : w.oa.groups) track_a8(gm, B);
            track_a8(w.ob.mat, B);
            track_a8(w.router.mat, B);
            if (cfg_.n_expert_shared) {
                track_a8(w.shared_gate.mat, B);
                track_a8(w.shared_up.mat, B);
                track_a8(w.shared_down.mat, B);
            }
        }
        if (need_a8) ensure_a8_ws(need_a8);
    }

    // Single coalesced pinned host slab for zero-stall draft() H2D/D2H transfers.
    auto align64 = [](size_t b) { return (b + 63u) & ~size_t(63u); };
    const size_t emb_off = 0;
    const size_t pos_off = align64(emb_off + size_t(H) * sizeof(float));
    const size_t anc_off = align64(pos_off + sizeof(int));
    const size_t tok_off = align64(anc_off + sizeof(int));
    const size_t cnf_off = align64(tok_off + size_t(B + 1) * sizeof(int));
    const size_t noise_off = align64(cnf_off + size_t(B) * sizeof(float));
    const size_t pinned_total = align64(noise_off + sizeof(DsparkDraftNoise));
    void * pinned_slab = nullptr;
    ds41_check(cudaMallocHost(&pinned_slab, pinned_total), "allocating pinned DSpark host slab");
    host_memory_.emplace_back(pinned_slab);
    auto * slab_bytes = static_cast<uint8_t *>(pinned_slab);
    pinned_emb_ = reinterpret_cast<float *>(slab_bytes + emb_off);
    pinned_pos_ = reinterpret_cast<int *>(slab_bytes + pos_off);
    pinned_anchor_ = reinterpret_cast<int *>(slab_bytes + anc_off);
    pinned_toks_ = reinterpret_cast<int *>(slab_bytes + tok_off);
    pinned_confs_ = reinterpret_cast<float *>(slab_bytes + cnf_off);
    pinned_noise_ = reinterpret_cast<DsparkDraftNoise *>(slab_bytes + noise_off);

    blk_emb_ = fbuf(size_t(B) * size_t(H));
    // Rows 1..B-1 of blk_emb_ are immutable noise/mask embeddings: populate once at construction.
    {
        const int64_t noise_row = int64_t(cfg_.noise_token_id);
        embed_reader_.gather_f32(&noise_row, 1, pinned_emb_, reference_quant_);
        for (int t = 1; t < B; ++t) {
            ds41_check(cudaMemcpyAsync(blk_emb_ + size_t(t) * size_t(H), pinned_emb_, size_t(H) * sizeof(float),
                                       cudaMemcpyHostToDevice, stream_), "uploading DSpark noise embed");
        }
    }
    h_ = fbuf(size_t(B) * size_t(hc) * size_t(H));
    pre_ = fbuf(size_t(B) * size_t(hc));
    post_ = fbuf(size_t(B) * size_t(hc));
    comb_ = fbuf(size_t(B) * size_t(hc) * size_t(hc));
    mix_ = fbuf(size_t(B) * size_t((2 + hc) * hc));
    x_ = fbuf(size_t(B) * size_t(H));
    y_ = fbuf(size_t(B) * size_t(H));
    qr_ = fbuf(size_t(B) * size_t(cfg_.q_lora_rank));
    q_ = fbuf(size_t(B) * size_t(nh) * size_t(D));
    kv_blk_ = fbuf(size_t(B) * size_t(D));
    att_ = fbuf(size_t(B) * size_t(nh) * size_t(D));
    o_mid_ = fbuf(size_t(B) * size_t(og) * size_t(orank));
    gin_ = fbuf(size_t(B) * size_t((nh * D) / og));
    gout_ = fbuf(size_t(B) * size_t(orank));
    if (B <= kDs41VerifyDedupCols) {
        const auto host_oa_dmap = ds41_build_oa_group_dmap(og, B);
        if (!host_oa_dmap.empty()) {
            oa_dmap_ = ibuf(host_oa_dmap.size());
            ds41_check(cudaMemcpyAsync(oa_dmap_, host_oa_dmap.data(), host_oa_dmap.size() * sizeof(int),
                                       cudaMemcpyHostToDevice, stream_), "uploading DSpark OA dedup map");
        }
    }
    for (auto & w : layers_) {
        w.oa_use_grouped = oa_dmap_ != nullptr && w.oa.groups.size() == size_t(og) && w.oa.mat.fmt != nullptr &&
                           size_t(B) * size_t(nh) * size_t(D) <= proj_half_elems_ &&
                           w.oa.mat.fmt->grouped_matvec_f32_supported(w.oa.mat, og, orank, proj_half_, o_mid_, oa_dmap_);
        w.oa_use_grouped_slices = !w.oa_use_grouped && og > 1 && w.oa.groups.size() == size_t(og) &&
                                  w.oa.groups[0].fmt != nullptr && B <= w.oa.groups[0].fmt->max_matvec_cols() &&
                                  size_t(B) * size_t(nh) * size_t(D) <= proj_half_elems_ &&
                                  w.oa.groups[0].fmt->grouped_slices_matvec_f32_supported(w.oa.groups.data(), og);
    }

    route_scores_ = fbuf(size_t(B) * size_t(E));
    exp_ids_ = ibuf(size_t(B) * size_t(K));
    route_w_ = fbuf(size_t(B) * size_t(K));
    if (!use_cpu_x3) {
        id_slot_of_ = ibuf(size_t(E));
        std::vector<int> ident(static_cast<size_t>(E));
        std::iota(ident.begin(), ident.end(), 0);
        ds41_check(cudaMemcpyAsync(id_slot_of_, ident.data(), size_t(E) * sizeof(int),
                                   cudaMemcpyHostToDevice, stream_), "uploading DSpark identity slots");
    }
    if (use_cpu_x3) {
        const size_t exp_id_b = align64(size_t(B) * size_t(K) * sizeof(int));
        const size_t x_b = align64(size_t(B) * size_t(H) * sizeof(__half));
        const size_t out_b = align64(size_t(B) * size_t(K) * size_t(H) * sizeof(uint16_t));
        void * cpu_slab = nullptr;
        ds41_check(cudaMallocHost(&cpu_slab, exp_id_b + x_b + out_b), "allocating pinned DSpark CPU-X3 staging");
        host_memory_.emplace_back(cpu_slab);
        auto * cb = static_cast<uint8_t *>(cpu_slab);
        pinned_cpu_exp_ids_ = reinterpret_cast<int *>(cb);
        pinned_cpu_x_ = reinterpret_cast<__half *>(cb + exp_id_b);
        pinned_cpu_out_ = reinterpret_cast<uint16_t *>(cb + exp_id_b + x_b);
        cpu_x_f32_.resize(size_t(B) * size_t(H));
        cudaEvent_t ev = nullptr;
        ds41_check(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming),
                   "creating DSpark CPU-X3 router event");
        cpu_route_ev_.reset(ev);
    } else if (cpu_pool_) {
        const size_t link_ints = 3u + size_t(MoeCpuReq::kMaxAssign);
        cpu_dev_ = ibuf(link_ints);
        ds41_check(cudaMemsetAsync(cpu_dev_, 0, link_ints * sizeof(int), stream_), "clearing DSpark CPU MoE link");
        cpu_link_ = {cpu_pool_->req_dev(), static_cast<__half *>(cpu_pool_->x_dev()),
                     static_cast<const __nv_bfloat16 *>(cpu_pool_->out_dev()),
                     reinterpret_cast<const unsigned *>(cpu_pool_->done_dev()),
                     reinterpret_cast<unsigned *>(cpu_dev_),
                     reinterpret_cast<unsigned *>(cpu_dev_ + 1),
                     cpu_dev_ + 3, cpu_dev_ + 2};
        const unsigned hw = std::max(2u, std::thread::hardware_concurrency());
        const int threads = debug_on("moe_cpu_threads") ? debug_int("moe_cpu_threads") : int(std::max(1u, hw / 2));
        if (debug_on("moe_cpu_stats")) cpu_pool_->stats_every(1000);
        cpu_pool_->start(threads);
    } else {
        exp_slots_ = ibuf(size_t(B) * size_t(K));
        dmap_gu_ = ibuf(size_t(B) * size_t(K) * size_t(kDedupStride));
        dmap_dn_ = ibuf(size_t(B) * size_t(K) * size_t(kDedupStride));
        // Contiguous gate+up staging allocation.
        exp_gate_b_ = static_cast<__nv_bfloat16 *>(alloc(size_t(2) * size_t(B) * size_t(K) * size_t(F) * sizeof(__nv_bfloat16)));
        exp_up_b_ = exp_gate_b_ + size_t(B) * size_t(K) * size_t(F);
        exp_act_h_ = static_cast<__half *>(alloc(size_t(B) * size_t(K) * size_t(F) * sizeof(__half)));
    }
    if (cfg_.n_expert_shared) {
        const size_t sh_w = size_t(F) * size_t(cfg_.n_expert_shared);
        sh_gate_ = fbuf(size_t(B) * sh_w);
        sh_up_ = fbuf(size_t(B) * sh_w);
        sh_act_ = fbuf(size_t(B) * sh_w);
        sh_out_ = fbuf(size_t(B) * size_t(H));
    }
    exp_down_b_ = static_cast<__nv_bfloat16 *>(alloc(size_t(B) * size_t(K) * size_t(H) * sizeof(__nv_bfloat16)));

    h_final_ = fbuf(size_t(B) * size_t(H));
    logits_ = fbuf(size_t(B) * size_t(cfg_.vocab));
    markov_lat_ = fbuf(size_t(cfg_.markov_rank));
    markov_lat_h_ = static_cast<__half *>(alloc(size_t(cfg_.markov_rank) * sizeof(__half)));
    markov_bias_ = fbuf(size_t(cfg_.vocab));
    argmax_vals_ = fbuf(size_t(kDsparkArgmaxBlocks + 1));
    argmax_idx_ = ibuf(size_t(kDsparkArgmaxBlocks));
    dev_toks_ = ibuf(size_t(B + 1));
    dev_confs_ = fbuf(size_t(B));
    d_pos_ = ibuf(1);
    d_noise_ = static_cast<DsparkDraftNoise *>(alloc(sizeof(DsparkDraftNoise)));

    ds41_check(cudaStreamSynchronize(stream_), "finishing DSpark initialization");
    if (use_cpu_x3) {
        std::fprintf(stderr,
                     "deepseek41: DSpark drafter loaded (%d layers, B=%d, %d experts K=%d, %.2f GiB VRAM, exp=x3/CPU %.2f GiB)\n",
                     cfg_.n_layer, cfg_.block_size, cfg_.n_experts, cfg_.n_experts_used,
                     double(total_device_bytes_) / double(size_t(1) << 30),
                     double(cpu_experts_bytes()) / double(size_t(1) << 30));
    } else if (cpu_pool_) {
        const auto & tg0 = g.tensors.at("blk.0.ffn_gate_exps.weight");
        const auto * fmt0 = weight_format(tg0.type);
        std::string fmt_name = fmt0 ? fmt0->name() : ("type" + std::to_string(tg0.type));
        if (tg0.type == GGML_BF16 || tg0.type == GGML_F16)
            fmt_name += ((cfg_.hidden % 256) == 0 && (cfg_.ff_exp % 256) == 0) ? "->Q4_K" : "->Q8_0";
        std::fprintf(stderr,
                     "deepseek41: DSpark drafter loaded (%d layers, B=%d, %d experts K=%d, %.2f GiB VRAM, exp=%s/CPU %.2f GiB, %d threads)\n",
                     cfg_.n_layer, cfg_.block_size, cfg_.n_experts, cfg_.n_experts_used,
                     double(total_device_bytes_) / double(size_t(1) << 30),
                     fmt_name.c_str(), double(cpu_pool_->bytes()) / double(size_t(1) << 30),
                     cpu_pool_->threads());
    } else {
        std::fprintf(stderr, "deepseek41: DSpark drafter loaded (%d layers, B=%d, %d experts K=%d, %.2f GiB VRAM, exp=%s)\n",
                     cfg_.n_layer, cfg_.block_size, cfg_.n_experts, cfg_.n_experts_used,
                     double(total_device_bytes_) / double(size_t(1) << 30),
                     layers_.front().exp_gate.fmt->name());
    }
}

void Ds41Dspark::CpuX3Layer::unlock() noexcept {
#if defined(__linux__)
    if (mlocked && !blocks.empty()) {
        (void) ::munlock(blocks.data(), blocks.size());
        mlocked = false;
    }
#endif
}

Ds41Dspark::~Ds41Dspark() noexcept {
    // Drain stream before destroying graphs and joining CPU worker threads.
    if (stream_) (void) cudaStreamSynchronize(stream_);
    graph_heads_.clear();
    graph_trunk_.clear();
    cpu_route_ev_.reset();
    shared_cpu_exec_ = nullptr;
    owned_cpu_exec_.reset();
    cpu_pool_.reset();
}

bool Ds41Dspark::has_tileable_gpu_experts() const {
    if (cpu_experts_enabled()) return false;
    auto is_tileable = [](const Mat & m) {
        return m.fmt && tqllm_cuda::tiled_block_bytes(m.fmt->expert_kernel_id()) > 0;
    };
    for (const auto & w : layers_) {
        if (is_tileable(w.exp_gate) || is_tileable(w.exp_up) || is_tileable(w.exp_down)) return true;
    }
    return false;
}

size_t Ds41Dspark::cpu_experts_bytes() const {
    if (cpu_pool_) return cpu_pool_->bytes();
    size_t b = 0;
    for (const auto & cl : cpu_x3_layers_) b += cl.blocks.size();
    return b;
}

HostTierCpuExec * Ds41Dspark::active_cpu_exec() {
    if (shared_cpu_exec_) return shared_cpu_exec_;
    if (!owned_cpu_exec_) {
        const int thr = std::max(1, HostTierCpuExec::default_threads());
        owned_cpu_exec_ = std::make_unique<HostTierCpuExec>(cfg_.hidden, cfg_.ff_exp, thr);
    }
    return owned_cpu_exec_.get();
}

void Ds41Dspark::reset() {
    ctx_pos_ = 0;
    ctx_valid_from_ = 0;
}

void Ds41Dspark::rewind(int pos) {
    if (pos < 0) pos = 0;
    ctx_pos_ = std::min(ctx_pos_, pos);
    if (ctx_pos_ < ctx_valid_from_) ctx_valid_from_ = ctx_pos_;
}

int Ds41Dspark::tap_index(int layer) const {
    for (size_t i = 0; i < cfg_.target_layers.size(); ++i)
        if (cfg_.target_layers[i] == layer) return int(i);
    return -1;
}

void Ds41Dspark::project(const Mat & w, const float * x_f32, const __half * x_h, float * y_f32, int n) {
    if (n <= 0) return;
    if (!w.fmt) {
        if (w.type != GGML_F32) throw std::runtime_error("deepseek41 dspark: unformatted non-F32 matrix");
        common::mv_f32(static_cast<const float *>(w.p), x_f32, y_f32, w.rows, w.cols, n, stream_);
        return;
    }
    if (w.fmt->has_a8()) {
        if (!x_f32) throw std::logic_error("deepseek41 dspark: FITQ A8 projection requires FP32 input");
        const size_t need = w.fmt->a8_workspace_bytes(w, n, false);
        if (need <= a8_ws_bytes_) {
            w.fmt->project_a8(w, x_f32, y_f32, A8OutMode::F32, n, stream_, a8_ws_);
            return;
        }
        int step = n;
        while (step > 1 && w.fmt->a8_workspace_bytes(w, step, false) > a8_ws_bytes_) step /= 2;
        const size_t step_need = w.fmt->a8_workspace_bytes(w, step, false);
        void * ws = tqllm::a8_ws_or_null(a8_ws_, a8_ws_bytes_, step_need, stream_, "deepseek41 dspark");
        for (int d = 0; d < n; d += step) {
            const int nd = std::min(step, n - d);
            w.fmt->project_a8(w, x_f32 + size_t(d) * size_t(w.cols),
                              y_f32 + size_t(d) * size_t(w.rows), A8OutMode::F32, nd, stream_, ws);
        }
        return;
    }
    // Prefer fused GEMM for multi-row tiles when half input is already prepared.
    if (x_h && (w.cols % 64) == 0 && w.fmt->has_gemm() &&
        n > w.fmt->max_matvec_cols() && n <= w.fmt->fused_gemm_cols() &&
        w.fmt->gemm_f32(w, x_h, y_f32, n, stream_)) {
        return;
    }
    // Use widest exact matvec width (e.g. 64 for I8H/DenseTiled, 16 for X3) bounded by proj_half_ capacity.
    const int fmt_step = std::max(1, std::max(w.fmt->max_matvec_cols(), w.fmt->max_exact_cols()));
    const int cap_step = x_h ? n : std::max(1, int(proj_half_elems_ / size_t(std::max(1, w.cols))));
    const int step = std::min(fmt_step, cap_step);
    for (int d = 0; d < n; d += step) {
        const int nd = std::min(step, n - d);
        const __half * xin_h = x_h ? (x_h + size_t(d) * size_t(w.cols)) : proj_half_;
        if (!x_h) common::f32_to_half(x_f32 + size_t(d) * size_t(w.cols), proj_half_, nd * w.cols, stream_);
        w.fmt->matvec_f32(w, xin_h, y_f32 + size_t(d) * size_t(w.rows), nd, stream_);
    }
}

void Ds41Dspark::project_pair(const Mat & a, const Mat & b, const float * x_f32, const __half * x_h,
                              float * ya, float * yb, int n) {
    if (n <= 0) return;
    if (x_h && a.fmt && a.fmt == b.fmt && a.cols == b.cols && n <= a.fmt->max_matvec_cols() &&
        a.fmt->pair_matvec_f32(a, b, x_h, ya, yb, n, stream_)) {
        return;
    }
    project(a, x_f32, x_h, ya, n);
    project(b, x_f32, x_h, yb, n);
}

void Ds41Dspark::mhc_prepare(const Ds41Mhc & w) {
    const int B = cfg_.block_size;
    auto project_hc_fn = [&](const Mat & fn) {
        if (fn.fmt && !fn.fmt->has_a8()) {
            // Guard unnormalized residual `h_` against FP16 saturation (> 65504 -> Inf -> NaN in Sinkhorn).
            ds41_dspark_f32_to_half_rowscale(h_, proj_half_, tap_scales_, B, fn.cols, stream_);
            project(fn, h_, proj_half_, mix_, B);
            ds41_dspark_scale_rows(mix_, tap_scales_, B, fn.rows, stream_);
        } else {
            project(fn, h_, nullptr, mix_, B);
        }
    };
    if (cfg_.hc_single_pass) {
        // DeepSeek-V4.1 single-pass lagged mHC (matches Ds41Cuda::prepare_into / Ds41CpuRef::prep_mhc_sublayer):
        // consume incoming lagged `pre_` first, then compute next sublayer's `pre_` + current `post_`/`comb_`.
        ds41_hc_pre(h_, pre_, x_, cfg_.hc_mult, cfg_.hidden, B, stream_);
        common::rmsnorm(x_, w.norm, x_, x_in_half_, cfg_.hidden, cfg_.rms_eps, stream_, B);
        project_hc_fn(w.fn.mat);
        ds41_hc_mixes(h_, mix_, w.scale, w.base, pre_, post_, comb_,
                      cfg_.hc_mult, cfg_.hidden, cfg_.hc_sinkhorn_iters, cfg_.rms_eps, cfg_.hc_eps, B, stream_);
    } else {
        project_hc_fn(w.fn.mat);
        ds41_hc_mixes(h_, mix_, w.scale, w.base, pre_, post_, comb_,
                      cfg_.hc_mult, cfg_.hidden, cfg_.hc_sinkhorn_iters, cfg_.rms_eps, cfg_.hc_eps, B, stream_);
        ds41_hc_pre(h_, pre_, x_, cfg_.hc_mult, cfg_.hidden, B, stream_);
        common::rmsnorm(x_, w.norm, x_, x_in_half_, cfg_.hidden, cfg_.rms_eps, stream_, B);
    }
}

void Ds41Dspark::capture_tap(int layer, const float * h_hc, const float * pre, int keep_offset, int keep_n) {
    const int k = tap_index(layer);
    if (k < 0 || keep_n <= 0) return;
    const int H = cfg_.hidden, hc = cfg_.hc_mult;
    const int stride = int(cfg_.target_layers.size()) * H;
    const float * h_src = h_hc + size_t(keep_offset) * size_t(hc) * size_t(H);
    const float * pre_src = pre ? (pre + size_t(keep_offset) * size_t(hc)) : nullptr;
    ds41_hc_collapse_into(h_src, pre_src, taps_, k * H, stride, hc, H, keep_n, stream_);
}

void Ds41Dspark::ingest_context(int pos, int n, const Ds41DsparkIngestScratch * scratch) {
    if (n <= 0) return;
    const int H = cfg_.hidden, D = cfg_.head_dim, rd = cfg_.rope_dim;
    const int tap_w = int(cfg_.target_layers.size()) * H;
    if (n > ring_cap_)
        throw std::invalid_argument("deepseek41 dspark: ingest_context batch exceeds buffer");

    // Bulk cuBLAS FP16 GEMM fast path for long-context prefill (reuses caller's dead prefill workspace:
    // dequantizes fc_ and each layer's w.kv ONCE for all n rows instead of repeated matvec passes).
    bool use_bulk = scratch && scratch->blas && scratch->w_buf && scratch->x_buf && scratch->y_buf && scratch->scales_buf &&
                    n > kIngestTile && fc_.mat.fmt && !fc_.mat.fmt->has_a8() &&
                    size_t(fc_.mat.rows) * size_t(fc_.mat.cols) <= scratch->w_halfs &&
                    size_t(n) * size_t(std::max(tap_w, H)) <= scratch->x_halfs &&
                    size_t(n) * size_t(std::max(H, D)) <= scratch->y_floats &&
                    size_t(n) <= scratch->scales_floats;
    if (use_bulk) {
        for (const auto & w : layers_) {
            if (!w.kv.mat.fmt || w.kv.mat.fmt->has_a8() ||
                size_t(w.kv.mat.rows) * size_t(w.kv.mat.cols) > scratch->w_halfs) {
                use_bulk = false;
                break;
            }
        }
    }
    if (use_bulk && cublasSetStream(scratch->blas, stream_) != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("deepseek41 dspark: binding ingest cuBLAS stream failed");

    const float one = 1.0f, zero = 0.0f;
    auto run_ingest = [&](int off, int nt, __half * x_buf, float * y_fc, float * y_kv, float * sc_buf, bool cublas_gemm) {
        auto proj = [&](const Mat & w, const float * x_f32, const __half * x_h, float * out) {
            if (cublas_gemm) {
                w.fmt->dequant_h(w, scratch->w_buf, stream_);
                const cublasStatus_t st = cublasGemmEx(
                    scratch->blas, CUBLAS_OP_T, CUBLAS_OP_N, w.rows, nt, w.cols, &one,
                    scratch->w_buf, CUDA_R_16F, w.cols, x_h, CUDA_R_16F, w.cols,
                    &zero, out, CUDA_R_32F, w.rows, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
                if (st != CUBLAS_STATUS_SUCCESS)
                    throw std::runtime_error("deepseek41 dspark: ingest_context cuBLAS GEMM failed (" +
                                             std::to_string(int(st)) + ")");
                return;
            }
            project(w, x_f32, x_h, out, nt);
        };
        const float * taps_tile = taps_ + size_t(off) * size_t(tap_w);
        if (fc_.mat.fmt && !fc_.mat.fmt->has_a8()) {
            ds41_dspark_f32_to_half_rowscale(taps_tile, x_buf, sc_buf, nt, tap_w, stream_);
            proj(fc_.mat, taps_tile, x_buf, y_fc);
            ds41_dspark_scale_rows(y_fc, sc_buf, nt, H, stream_);
        } else {
            proj(fc_.mat, taps_tile, nullptr, y_fc);
        }
        common::rmsnorm(y_fc, enc_norm_, y_fc, x_buf, H, cfg_.rms_eps, stream_, nt);
        for (int l = 0; l < cfg_.n_layer; ++l) {
            const auto & w = layers_[size_t(l)];
            proj(w.kv.mat, y_fc, x_buf, y_kv);
            common::rmsnorm(y_kv, w.kv_norm, y_kv, nullptr, D, cfg_.rms_eps, stream_, nt);
            ds41_rope_tail(y_kv, 1, D, rd, rope_freqs_, pos + off, 1, false, nt, stream_);
            ds41_swa_write_ring(y_kv, ctx_kv_.row(l, true, 0), D, ring_cap_, pos + off, nt, stream_);
        }
    };

    if (use_bulk) {
        run_ingest(0, n, scratch->x_buf, scratch->y_buf, scratch->y_buf, scratch->scales_buf, /*cublas_gemm=*/true);
    } else {
        for (int off = 0; off < n; off += kIngestTile) {
            const int nt = std::min(kIngestTile, n - off);
            run_ingest(off, nt, proj_half_, fused_, kv_tmp_, tap_scales_, /*cublas_gemm=*/false);
        }
    }
    if (pos == 0 || pos > ctx_pos_) ctx_valid_from_ = pos;
    ctx_pos_ = pos + n;
    if (ctx_pos_ > ring_cap_) ctx_valid_from_ = std::max(ctx_valid_from_, ctx_pos_ - ring_cap_);
}

void Ds41Dspark::run_trunk_ops(const int * pos_dev, bool need_conf) {
    const int B = cfg_.block_size;
    const int H = cfg_.hidden, F = cfg_.ff_exp, D = cfg_.head_dim, nh = cfg_.n_heads;
    const int rd = cfg_.rope_dim, K = cfg_.n_experts_used, E = cfg_.n_experts, hc = cfg_.hc_mult;
    const int og = cfg_.o_groups, orank = cfg_.o_lora_rank, gwidth = (nh * D) / og;
    const int V = cfg_.vocab, R = cfg_.markov_rank;
    const int slot0 = cfg_.sample_from_anchor ? 0 : 1;

    ds41_broadcast_embed(blk_emb_, h_, hc, H, B, stream_);
    if (cfg_.hc_single_pass) ds41_init_pre(pre_, hc, B, stream_);

    const float attn_scale = 1.0f / std::sqrt(float(D));
    for (int l = 0; l < cfg_.n_layer; ++l) {
        const auto & w = layers_[size_t(l)];

        // Attention sublayer (mHC -> paired qa/kv -> qb -> bidirectional SWA+block MQA -> inv RoPE -> grouped oa -> ob -> mHC post)
        mhc_prepare(w.attn);
        project_pair(w.qa.mat, w.kv.mat, x_, x_in_half_, qr_, kv_blk_, B);
        common::rmsnorm(qr_, w.qa_norm, qr_, proj_half_, cfg_.q_lora_rank, cfg_.rms_eps, stream_, B);
        project(w.qb.mat, qr_, proj_half_, q_, B);
        ds41_rope_tail(q_, nh, D, rd, rope_freqs_, 0, 1, false, B, stream_, pos_dev);

        common::rmsnorm(kv_blk_, w.kv_norm, kv_blk_, nullptr, D, cfg_.rms_eps, stream_, B);
        ds41_rope_tail(kv_blk_, 1, D, rd, rope_freqs_, 0, 1, false, B, stream_, pos_dev);

        ds41_dspark_swa_attn(q_, w.sinks, ctx_kv_.row(l, true, 0), kv_blk_, att_,
                             nh, D, cfg_.sliding_window, ring_cap_, 0, B, attn_scale, stream_, pos_dev);
        ds41_rope_tail(att_, nh, D, rd, rope_freqs_, 0, 1, true, B, stream_, pos_dev);

        if (w.oa_use_grouped) {
            common::f32_to_half(att_, proj_half_, B * nh * D, stream_);
            if (!w.oa.mat.fmt->grouped_matvec_f32_dedup(w.oa.mat, proj_half_, o_mid_, og, orank, oa_dmap_, stream_))
                throw std::runtime_error("deepseek41 dspark: grouped OA dispatch failed unexpectedly");
        } else {
            bool fused_oa = false;
            if (w.oa_use_grouped_slices) {
                common::f32_to_half(att_, proj_half_, B * nh * D, stream_);
                fused_oa = w.oa.groups[0].fmt->grouped_slices_matvec_f32(w.oa.groups.data(), og, proj_half_, o_mid_, B, stream_);
            }
            if (!fused_oa) {
                for (int gr = 0; gr < og; ++gr) {
                    common::gather_cols(att_, nh * D, gr * gwidth, gwidth, B, gin_, stream_);
                    project(w.oa.groups[size_t(gr)], gin_, nullptr, gout_, B);
                    ds41_scatter_cols(gout_, orank, og * orank, gr * orank, B, o_mid_, stream_);
                }
            }
        }
        project(w.ob.mat, o_mid_, nullptr, y_, B);
        ds41_hc_post(y_, h_, post_, comb_, h_, hc, H, B, stream_);

        // FFN sublayer (mHC -> router -> [optional async CPU routed post] -> shared expert -> routed experts -> moe_sum -> mHC post)
        mhc_prepare(w.ffn);
        project(w.router.mat, x_, x_in_half_, route_scores_, B);
        moe_common::route_sqrt_softplus(route_scores_, w.router_bias, exp_ids_, route_w_, E, K,
                                        cfg_.expert_weights_norm, cfg_.expert_weights_scale, stream_, B);
        // If an eager shared-expert call throws after moe_cpu_post, still pair moe_cpu_wait so CPU/GPU seq stays synced.
        struct CpuWaitGuard {
            bool armed = false;
            tqllm_cuda::MoeCpuLink link{};
            __nv_bfloat16 * out = nullptr;
            int hidden = 0;
            cudaStream_t st = nullptr;
            ~CpuWaitGuard() {
                if (!armed) return;
                cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
                if (cudaStreamIsCapturing(st, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) return;
                try { moe_cpu_wait(link, out, hidden, st); } catch (...) {}
            }
        } cpu_guard;
        const bool cpu_x3 = !cpu_x3_layers_.empty();
        if (cpu_x3) {
            ds41_check(cudaMemcpyAsync(pinned_cpu_exp_ids_, exp_ids_, size_t(B) * size_t(K) * sizeof(int),
                                       cudaMemcpyDeviceToHost, stream_), "reading DSpark CPU-X3 expert IDs");
            ds41_check(cudaMemcpyAsync(pinned_cpu_x_, x_in_half_, size_t(B) * size_t(H) * sizeof(__half),
                                       cudaMemcpyDeviceToHost, stream_), "reading DSpark CPU-X3 expert inputs");
            ds41_check(cudaEventRecord(cpu_route_ev_.get(), stream_), "recording DSpark CPU-X3 router event");
        } else if (cpu_pool_) {
            // Post CPU routed experts BEFORE GPU shared expert so both execute in parallel inside the CUDA graph.
            moe_cpu_post(exp_ids_, B, K, K, id_slot_of_, l, x_in_half_, H, cpu_link_, stream_);
            cpu_guard = {true, cpu_link_, exp_down_b_, H, stream_};
        }
        const float * shared_ptr = nullptr;
        if (cfg_.n_expert_shared) {
            const int sh_w = F * cfg_.n_expert_shared;
            project_pair(w.shared_gate.mat, w.shared_up.mat, x_, x_in_half_, sh_gate_, sh_up_, B);
            if (w.shared_down.mat.fmt && !w.shared_down.mat.fmt->has_a8() &&
                size_t(B) * size_t(sh_w) <= proj_half_elems_) {
                ds41_swiglu_clamp_f32_to_half(sh_gate_, sh_up_, proj_half_, B * sh_w,
                                              cfg_.swiglu_clamp_shexp[size_t(l)], stream_);
                project(w.shared_down.mat, nullptr, proj_half_, sh_out_, B);
            } else {
                ds41_swiglu_clamp_f32_to_f32(sh_gate_, sh_up_, sh_act_, B * sh_w,
                                             cfg_.swiglu_clamp_shexp[size_t(l)], stream_);
                project(w.shared_down.mat, sh_act_, nullptr, sh_out_, B);
            }
            shared_ptr = sh_out_;
        }
        const int total_asg = B * K;
        if (cpu_x3) {
            if (total_asg > HostTierCpuExec::kMaxAssign)
                throw std::logic_error("deepseek41 dspark: CPU-X3 assignments exceed HostTierCpuExec::kMaxAssign");
            (void) cudaStreamQuery(stream_);
            ds41_check(cudaEventSynchronize(cpu_route_ev_.get()), "waiting for DSpark CPU-X3 router event");
            HostTierCpuExec::f16_to_f32(reinterpret_cast<const uint16_t *>(pinned_cpu_x_),
                                        cpu_x_f32_.data(), size_t(B) * size_t(H));
            const auto & cl = cpu_x3_layers_[size_t(l)];
            HostTierCpuAssignment asgs[HostTierCpuExec::kMaxAssign];
            for (int a = 0; a < total_asg; ++a) {
                const int eid = pinned_cpu_exp_ids_[a];
                if (eid < 0 || eid >= E)
                    throw std::runtime_error("deepseek41 dspark: routed expert id out of range");
                asgs[a] = {a / K, a, eid, cl.blocks.data() + size_t(eid) * cl.stride};
            }
            active_cpu_exec()->run(cl.desc, cpu_x_f32_.data(), B, asgs, total_asg, pinned_cpu_out_);
            ds41_check(cudaMemcpyAsync(exp_down_b_, pinned_cpu_out_,
                                       size_t(total_asg) * size_t(H) * sizeof(uint16_t),
                                       cudaMemcpyHostToDevice, stream_), "uploading DSpark CPU-X3 expert outputs");
        } else if (cpu_pool_) {
            cpu_guard.armed = false;
            moe_cpu_wait(cpu_link_, exp_down_b_, H, stream_);
        } else if (w.exp_use_dedup) {
            moe_dedup_maps(exp_ids_, id_slot_of_, total_asg, K, exp_slots_, dmap_gu_, dmap_dn_, total_asg, stream_);
            w.exp_gate.fmt->expert_matvec_dedup2(w.exp_gate, w.exp_up, x_in_half_, exp_gate_b_, exp_up_b_,
                                                 F, dmap_gu_, total_asg, stream_);
            moe_common::swiglu_clamp_bf16(exp_gate_b_, exp_up_b_, exp_act_h_, total_asg * F,
                                          cfg_.swiglu_clamp_exp[size_t(l)], stream_);
            w.exp_down.fmt->expert_matvec_dedup(w.exp_down, exp_act_h_, exp_down_b_, H, dmap_dn_, total_asg, stream_);
        } else {
            if (w.exp_gate.fmt->can_expert_matvec2(w.exp_gate, w.exp_up, F)) {
                w.exp_gate.fmt->expert_matvec2(w.exp_gate, w.exp_up, x_in_half_, exp_gate_b_, exp_up_b_,
                                               F, exp_ids_, B, K, stream_);
            } else {
                w.exp_gate.fmt->expert_matvec(w.exp_gate, x_in_half_, exp_gate_b_, F, exp_ids_, B, K, false, stream_);
                w.exp_up.fmt->expert_matvec(w.exp_up, x_in_half_, exp_up_b_, F, exp_ids_, B, K, false, stream_);
            }
            moe_common::swiglu_clamp_bf16(exp_gate_b_, exp_up_b_, exp_act_h_, total_asg * F,
                                          cfg_.swiglu_clamp_exp[size_t(l)], stream_);
            w.exp_down.fmt->expert_matvec(w.exp_down, exp_act_h_, exp_down_b_, H, exp_ids_, B, K, true, stream_);
        }
        moe_common::moe_sum(exp_down_b_, route_w_, shared_ptr, y_, K, H, stream_, B);
        ds41_hc_post(y_, h_, post_, comb_, h_, hc, H, B, stream_);
    }
    if (!cpu_x3_layers_.empty()) active_cpu_exec()->park();

    // Final collapse + output_norm + slot-0 Markov latent & confidence (ready before target LM head).
    // Keep `h_final_` unnormalized (pre-norm collapsed state) for `conf_proj_`, and write the
    // RMS-normalized hidden state for the target LM head into `x_` / `x_in_half_`.
    ds41_hc_collapse_into(h_, cfg_.hc_single_pass ? pre_ : nullptr, h_final_, 0, H, hc, H, B, stream_);
    common::rmsnorm(h_final_, output_norm_, x_, x_in_half_, H, cfg_.rms_eps, stream_, B);
    ds41_dspark_gather_row(markov_w1_, markov_w1_type_, dev_toks_, markov_lat_, markov_lat_h_, V, R, stream_);
    if (need_conf) {
        ds41_dspark_conf_dot(conf_proj_, h_final_ + size_t(slot0) * size_t(H), markov_lat_,
                             H, R, dev_confs_, stream_, conf_bias_);
    }
}

Ds41Dspark::DraftSampleMode Ds41Dspark::build_draft_noise(const SamplingParams * samp, int anchor_pos, int vocab,
                                                          tqllm_cuda::DsparkDraftNoise & out) {
    if (!samp || !(samp->temperature > 0.0f) || !std::isfinite(samp->temperature) || samp->top_k == 1)
        return DraftSampleMode::Greedy;
    const float temp = samp->temperature;
    const float inv_temp = 1.0f / temp;
    const bool full = full_vocab_draw(*samp, vocab);
    out = {samp->seed, uint32_t(anchor_pos) + 1u, temp, inv_temp,
           full ? -std::numeric_limits<float>::infinity() : std::log(tqllm_cuda::kDsparkCoupledDraftShare)};
    return full ? DraftSampleMode::FullVocab : DraftSampleMode::LogCut;
}

void Ds41Dspark::run_head_ops(const Mat & lm_head, int mk, bool need_conf, DraftSampleMode sample_mode) {
    const int H = cfg_.hidden, V = cfg_.vocab, R = cfg_.markov_rank;
    const int slot0 = cfg_.sample_from_anchor ? 0 : 1;
    const bool use_log_cut = (sample_mode == DraftSampleMode::LogCut);
    float * row_max_buf = use_log_cut ? (argmax_vals_ + kDsparkArgmaxBlocks) : nullptr;
    project(lm_head, x_ + size_t(slot0) * size_t(H), x_in_half_ + size_t(slot0) * size_t(H),
            logits_, mk);
    for (int k = 0; k < mk; ++k) {
        if (k > 0) {
            ds41_dspark_gather_row(markov_w1_, markov_w1_type_, dev_toks_ + k, markov_lat_, markov_lat_h_, V, R, stream_);
            if (need_conf) {
                ds41_dspark_conf_dot(conf_proj_, h_final_ + size_t(slot0 + k) * size_t(H), markov_lat_,
                                     H, R, dev_confs_ + k, stream_, conf_bias_);
            }
        }
        project(markov_w2_.mat, markov_lat_, markov_lat_h_, markov_bias_, 1);
        const float * row_logits = logits_ + size_t(k) * size_t(V);
        if (sample_mode == DraftSampleMode::Greedy) {
            ds41_dspark_add_argmax(row_logits, markov_bias_, V, argmax_vals_, argmax_idx_, dev_toks_ + k + 1, stream_);
        } else {
            ds41_dspark_add_argmax_coupled(row_logits, markov_bias_, V, d_noise_, k, use_log_cut, row_max_buf,
                                           argmax_vals_, argmax_idx_, dev_toks_ + k + 1, stream_);
        }
    }
}

std::vector<uint32_t> Ds41Dspark::draft(uint32_t anchor, int anchor_pos, int max_draft, const Mat & lm_head,
                                        std::vector<float> * confs_out, const SamplingParams * samp) {
    const int max_slots = max_draft_slots();
    const int mk = std::min(max_draft, max_slots);
    const int need_from = std::max(0, anchor_pos - cfg_.sliding_window);
    if (mk <= 0 || anchor_pos < 0 || ctx_pos_ < anchor_pos || need_from < ctx_valid_from_) return {};

    const int H = cfg_.hidden;
    const bool need_conf = conf_proj_ && (policy_.needs_confidence() || confs_out != nullptr);
    const bool check_early_exit = conf_proj_ && policy_.slot0_threshold() > 0.0f;

    DsparkDraftNoise noise_val{};
    const DraftSampleMode sample_mode = build_draft_noise(samp, anchor_pos, cfg_.vocab, noise_val);

    // 1. Pinned H2D upload of anchor embedding, dynamic anchor_pos scalar, and anchor token ID.
    const int64_t anchor_row = int64_t(anchor);
    embed_reader_.gather_f32(&anchor_row, 1, pinned_emb_, reference_quant_);
    *pinned_pos_ = anchor_pos;
    *pinned_anchor_ = int(anchor);
    ds41_check(cudaMemcpyAsync(blk_emb_, pinned_emb_, size_t(H) * sizeof(float),
                               cudaMemcpyHostToDevice, stream_), "uploading DSpark anchor embed");
    ds41_check(cudaMemcpyAsync(d_pos_, pinned_pos_, sizeof(int), cudaMemcpyHostToDevice, stream_),
               "uploading DSpark anchor pos");
    ds41_check(cudaMemcpyAsync(dev_toks_, pinned_anchor_, sizeof(int), cudaMemcpyHostToDevice, stream_),
               "uploading DSpark anchor token");

    // 2. Stage A: 3 DSpark layers + collapse + rmsnorm + slot-0 Markov latent & conf[0].
    //    CUDA-graphed on GPU/MoeCpuPool paths; eager when HostTierCpuExec runs host-side X3 experts.
    if (!cpu_x3_layers_.empty()) {
        run_trunk_ops(d_pos_, need_conf);
    } else {
        auto trunk_body = [&] { run_trunk_ops(d_pos_, need_conf); };
        graph_trunk_.run(stream_, need_conf, uint64_t(0), trunk_body, trunk_body, !disable_graphs_);
    }

    // 3. Pre-LM-head slot-0 early-exit: skips ~834 MiB (target lm_head + 5x markov_w2) on rejected steps.
    if (check_early_exit) {
        ds41_check(cudaMemcpyAsync(pinned_confs_, dev_confs_, sizeof(float), cudaMemcpyDeviceToHost, stream_),
                   "reading DSpark slot-0 confidence");
        ds41_check(cudaStreamSynchronize(stream_), "syncing DSpark slot-0 confidence");
        const float c0 = pinned_confs_[0];
        if (!policy_.admit_slot0(c0, mk)) {
            if (confs_out) *confs_out = {c0};
            return {};
        }
    }

    // 4. Stage B (CUDA-graphed): target LM head + sequential Markov chain with 128-CTA fused add+argmax/Gumbel.
    if (lm_head.fmt && lm_head.fmt->has_a8()) {
        const size_t need_ws = lm_head.fmt->a8_workspace_bytes(lm_head, max_slots, false);
        if (need_ws > a8_ws_bytes_) {
            graph_heads_.clear();
            ensure_a8_ws(need_ws);
        }
    }
    if (sample_mode != DraftSampleMode::Greedy) {
        *pinned_noise_ = noise_val;
        ds41_check(cudaMemcpyAsync(d_noise_, pinned_noise_, sizeof(*pinned_noise_),
                                   cudaMemcpyHostToDevice, stream_), "uploading DSpark draft noise");
    }
    const HeadGraphKey hkey{lm_head.p, lm_head.aux, lm_head.fmt, lm_head.rows, lm_head.cols, mk, need_conf, sample_mode};
    auto head_body = [&] { run_head_ops(lm_head, mk, need_conf, sample_mode); };
    graph_heads_.run(stream_, hkey, uint64_t(0), head_body, head_body, !disable_graphs_);

    ds41_check(cudaMemcpyAsync(pinned_toks_, dev_toks_, size_t(mk + 1) * sizeof(int),
                               cudaMemcpyDeviceToHost, stream_), "reading DSpark draft tokens");
    if (need_conf) {
        ds41_check(cudaMemcpyAsync(pinned_confs_, dev_confs_, size_t(mk) * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream_), "reading DSpark confidences");
    }
    ds41_check(cudaStreamSynchronize(stream_), "syncing DSpark draft output");

    const int keep_n = (conf_proj_ && policy_.needs_confidence())
                           ? policy_.choose_depth(pinned_confs_, mk)
                           : mk;
    std::vector<uint32_t> out;
    out.reserve(size_t(keep_n));
    for (int k = 0; k < keep_n; ++k) out.push_back(uint32_t(pinned_toks_[k + 1]));
    if (confs_out) {
        if (need_conf) confs_out->assign(pinned_confs_, pinned_confs_ + mk);
        else confs_out->assign(size_t(mk), 1.0f);
    }
    return out;
}

}  // namespace tqllm
