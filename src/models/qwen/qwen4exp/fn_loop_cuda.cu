#include "fn_loop_cuda.cuh"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace tqllm::flashnext {
namespace {

inline void cb_loop(cublasStatus_t e, const char * what) {
    if (e != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string("fn_loop cuBLAS ") + what + " " + std::to_string(int(e)));
}

int clamp_pass_slot(int idx, int cap_size, int max_slot) {
    int cap = cap_size - 1;
    if (max_slot >= 0) cap = std::min(cap, std::max(0, max_slot));
    return std::max(0, std::min(idx, cap));
}

__inline__ __device__ float block_reduce_sum(float val) {
    __shared__ float shared[32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    for (int offset = 16; offset > 0; offset >>= 1) val += __shfl_down_sync(0xffffffffu, val, offset);
    if (lane == 0) shared[warp] = val;
    __syncthreads();
    val = (threadIdx.x < (blockDim.x >> 5)) ? shared[lane] : 0.0f;
    if (warp == 0) {
        for (int offset = 16; offset > 0; offset >>= 1) val += __shfl_down_sync(0xffffffffu, val, offset);
        if (lane == 0) shared[0] = val;
    }
    __syncthreads();
    return shared[0];
}

__global__ void grouped_rms_norm_k(const float * __restrict__ x, const float * __restrict__ w,
                                   float * __restrict__ out, float * __restrict__ rms_out,
                                   int d, int hc, float eps) {
    const int block = blockIdx.x;
    const int t = block / hc;
    const int s = block % hc;
    const int base = (t * hc + s) * d;
    const int wbase = s * d;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        const float v = x[base + i];
        ss += v * v;
    }
    ss = block_reduce_sum(ss);
    const float rms = sqrtf(ss / float(d) + eps);
    const float inv = 1.0f / rms;
    if (rms_out && threadIdx.x == 0) rms_out[block] = rms;
    for (int i = threadIdx.x; i < d; i += blockDim.x)
        out[base + i] = (x[base + i] * inv) * w[wbase + i];
}

__global__ void workspace_entry_combine_k(const float * __restrict__ anchor, const float * __restrict__ ns,
                                          const float * __restrict__ delta, const float * __restrict__ rms_a,
                                          const float * __restrict__ gs_eff, const float * __restrict__ gm_eff,
                                          float * __restrict__ out, int d, int hc, float eps, bool delta_rms_match) {
    const int block = blockIdx.x;
    const int t = block / hc;
    const int s = block % hc;
    const int base = (t * hc + s) * d;
    const int wbase = s * d;
    const float ra = rms_a[block];
    float scale = 1.0f;
    if (delta_rms_match) {
        float ss = 0.0f;
        for (int i = threadIdx.x; i < d; i += blockDim.x) {
            const float dv = delta[base + i];
            ss += dv * dv;
        }
        ss = block_reduce_sum(ss);
        scale = ra / sqrtf(ss / float(d) + eps);
    }
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        const float af = anchor[base + i];
        const float s_hat = ns[base + i] * ra;
        out[base + i] = af + gs_eff[wbase + i] * (s_hat - af) + gm_eff[wbase + i] * (delta[base + i] * scale);
    }
}

__global__ void cross_pass_mixer_combine_k(const float * __restrict__ x, const float * __restrict__ delta,
                                           const float * __restrict__ dk_eff, const float * __restrict__ g_eff,
                                           float * __restrict__ out, int d, int hc, float eps, bool delta_rms_match) {
    const int block = blockIdx.x;
    const int t = block / hc;
    const int s = block % hc;
    const int base = (t * hc + s) * d;
    const int wbase = s * d;
    float scale = 1.0f;
    if (delta_rms_match) {
        float sx = 0.0f, sd = 0.0f;
        for (int i = threadIdx.x; i < d; i += blockDim.x) {
            const float xv = x[base + i];
            const float dv = delta[base + i];
            sx += xv * xv;
            sd += dv * dv;
        }
        sx = block_reduce_sum(sx);
        sd = block_reduce_sum(sd);
        scale = sqrtf(sx / float(d) + eps) / sqrtf(sd / float(d) + eps);
    }
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        const float xf = x[base + i];
        out[base + i] = xf + dk_eff[wbase + i] * xf + g_eff[wbase + i] * (delta[base + i] * scale);
    }
}

__global__ void loop_cd_per_stream_k(const float * __restrict__ m_final, const float * __restrict__ m_ref,
                                     const uint8_t * __restrict__ think_mask, float * __restrict__ out,
                                     float omega, int d, int hc, float eps, bool rms_match) {
    const int block = blockIdx.x;
    const int t = block / hc;
    const int s = block % hc;
    const int base = (t * hc + s) * d;
    if (think_mask && !think_mask[t]) {
        for (int i = threadIdx.x; i < d; i += blockDim.x) out[base + i] = m_final[base + i];
        return;
    }
    float scale = 1.0f;
    if (rms_match) {
        float sm = 0.0f, sc = 0.0f;
        for (int i = threadIdx.x; i < d; i += blockDim.x) {
            const float mf = m_final[base + i];
            const float cd = mf + omega * (mf - m_ref[base + i]);
            sm += mf * mf;
            sc += cd * cd;
        }
        sm = block_reduce_sum(sm);
        sc = block_reduce_sum(sc);
        scale = sqrtf(sm / float(d) + eps) / sqrtf(sc / float(d) + eps);
    }
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        const float mf = m_final[base + i];
        const float cd = mf + omega * (mf - m_ref[base + i]);
        out[base + i] = cd * scale;
    }
}

__global__ void loop_cd_whole_k(const float * __restrict__ m_final, const float * __restrict__ m_ref,
                                const uint8_t * __restrict__ think_mask, float * __restrict__ out,
                                float omega, int w, float eps, bool rms_match) {
    const int t = blockIdx.x;
    const int base = t * w;
    if (think_mask && !think_mask[t]) {
        for (int i = threadIdx.x; i < w; i += blockDim.x) out[base + i] = m_final[base + i];
        return;
    }
    float scale = 1.0f;
    if (rms_match) {
        float sm = 0.0f, sc = 0.0f;
        for (int i = threadIdx.x; i < w; i += blockDim.x) {
            const float mf = m_final[base + i];
            const float cd = mf + omega * (mf - m_ref[base + i]);
            sm += mf * mf;
            sc += cd * cd;
        }
        sm = block_reduce_sum(sm);
        sc = block_reduce_sum(sc);
        scale = sqrtf(sm / float(w) + eps) / sqrtf(sc / float(w) + eps);
    }
    for (int i = threadIdx.x; i < w; i += blockDim.x) {
        const float mf = m_final[base + i];
        const float cd = mf + omega * (mf - m_ref[base + i]);
        out[base + i] = cd * scale;
    }
}

__global__ void mul_gate_k(float * __restrict__ h, const float * __restrict__ gate, int n, int r) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n * r) h[idx] *= gate[idx % r];
}

std::unique_ptr<Device<float>> upload_vec(const std::vector<float> & v) {
    auto d = std::make_unique<Device<float>>(v.size());
    d->put(v);
    return d;
}

}  // namespace

void LoopScratch::ensure(int n, int width, int hc, int max_rank) {
    if (n <= cap_n) return;
    PersistentAlloc keep;
    const int alloc_n = std::max(n, 16);
    ns = std::make_unique<Device<float>>(size_t(alloc_n) * size_t(width));
    na = std::make_unique<Device<float>>(size_t(alloc_n) * size_t(width));
    rms_a = std::make_unique<Device<float>>(size_t(alloc_n) * size_t(hc));
    h_low = std::make_unique<Device<float>>(size_t(alloc_n) * size_t(std::max(1, max_rank)));
    delta = std::make_unique<Device<float>>(size_t(alloc_n) * size_t(width));
    anchor = std::make_unique<Device<float>>(size_t(alloc_n) * size_t(width));
    mfirst = std::make_unique<Device<float>>(size_t(alloc_n) * size_t(width));
    mprev = std::make_unique<Device<float>>(size_t(alloc_n) * size_t(width));
    think_mask = std::make_unique<Device<uint8_t>>(size_t(alloc_n));
    cap_n = alloc_n;
}

int LoopAdapter::max_rank() const {
    int mr = std::max(cfg.entry_rank, cfg.mixer_rank);
    for (const auto & lr : loras) mr = std::max(mr, lr.rank);
    return mr;
}

std::shared_ptr<LoopAdapter> LoopAdapter::load(const std::string & path, int model_layers, int hidden, int hc,
                                               const std::vector<int> & ple_layers, int pass_override,
                                               float cd_omega_override) {
    auto out = std::make_shared<LoopAdapter>();
    out->host = load_loop_adapter_host(path, model_layers, hidden, hc, ple_layers, pass_override, cd_omega_override);
    out->cfg = out->host.cfg;
    const auto & cfg = out->cfg;
    const int width = cfg.width();
    const int T = cfg.num_passes;

    PersistentAlloc keep;
    if (out->host.entry.present) {
        const auto & src = out->host.entry;
        auto & dst = out->entry;
        dst.present = true;
        dst.hc = cfg.hc_count;
        dst.d = cfg.hidden_size;
        dst.rank = src.rank;
        dst.norm_s_w = upload_vec(src.norm_s_w);
        dst.norm_a_w = upload_vec(src.norm_a_w);
        dst.entry_a = upload_vec(src.entry_a);
        dst.entry_b = upload_vec(src.entry_b);
        for (int p = 1; p < T; ++p) {
            std::vector<float> gs = src.g_state_base, gm = src.g_mix_base;
            if (src.has_pass_gates) {
                const int pi = clamp_pass_slot(p - 1, src.max_extra_passes, cfg.max_trained_slot());
                const int ri = clamp_pass_slot(T - 1 - p, src.max_extra_passes, cfg.max_trained_slot());
                for (int j = 0; j < width; ++j) {
                    gs[j] += src.g_state_pass[size_t(pi) * width + j] + src.g_state_rem[size_t(ri) * width + j];
                    gm[j] += src.g_mix_pass[size_t(pi) * width + j] + src.g_mix_rem[size_t(ri) * width + j];
                }
            }
            for (int j = 0; j < width; ++j) {
                gs[j] = std::tanh(gs[j]);
                if (cfg.delta_rms_match) gm[j] = std::tanh(gm[j]);
            }
            dst.gs_eff.push_back(upload_vec(gs));
            dst.gm_eff.push_back(upload_vec(gm));
        }
    }

    out->mixers.resize(out->host.mixers.size());
    for (size_t i = 0; i < out->host.mixers.size(); ++i) {
        const auto & src = out->host.mixers[i];
        auto & dst = out->mixers[i];
        dst.present = src.present;
        dst.identity = src.identity;
        if (!src.present || src.identity) continue;
        dst.hc = cfg.hc_count;
        dst.d = cfg.hidden_size;
        dst.rank = src.rank;
        dst.norm_w = upload_vec(src.norm_w);
        dst.mix_a = upload_vec(src.mix_a);
        dst.mix_b = upload_vec(src.mix_b);
        for (int p = 1; p < T; ++p) {
            std::vector<float> dk = src.delta_kappa, g = src.gamma;
            if (src.has_pass_gates) {
                const int pi = clamp_pass_slot(p - 1, src.max_extra_passes, cfg.max_trained_slot());
                const int ri = clamp_pass_slot(T - 1 - p, src.max_extra_passes, cfg.max_trained_slot());
                for (int j = 0; j < width; ++j) {
                    dk[j] += src.dkappa_pass[size_t(pi) * width + j] + src.dkappa_rem[size_t(ri) * width + j];
                    g[j] += src.gamma_pass[size_t(pi) * width + j] + src.gamma_rem[size_t(ri) * width + j];
                }
            }
            if (cfg.delta_rms_match) {
                for (int j = 0; j < width; ++j) {
                    dk[j] = std::tanh(dk[j]);
                    g[j] = std::tanh(g[j]);
                }
            }
            dst.dk_eff.push_back(upload_vec(dk));
            dst.g_eff.push_back(upload_vec(g));
        }
    }

    for (const auto & src : out->host.loras) {
        LoraPairDev dst;
        dst.layer = src.layer;
        dst.proj = src.proj;
        dst.rank = src.rank;
        dst.in_dim = src.in_dim;
        dst.out_dim = src.out_dim;
        dst.scale = src.scale;
        dst.is_coda = src.is_coda;
        dst.lora_a = upload_vec(src.lora_a);
        dst.lora_b = upload_vec(src.lora_b);
        if (src.has_pass_gates && !src.is_coda) {
            for (int p = 1; p < T; ++p) {
                std::vector<float> g(size_t(src.rank), 1.0f);
                const int pi = clamp_pass_slot(p - 1, src.max_extra_passes, cfg.max_trained_slot());
                const int ri = clamp_pass_slot(T - 1 - p, src.max_extra_passes, cfg.max_trained_slot());
                for (int k = 0; k < src.rank; ++k)
                    g[k] += src.pass_delta[size_t(pi) * src.rank + k] + src.rem_delta[size_t(ri) * src.rank + k];
                dst.gates.push_back(upload_vec(g));
            }
        }
        out->loras.push_back(std::move(dst));
    }
    return out;
}

void LoopAdapter::run_workspace_entry(cublasHandle_t blas, const float * anchor, const float * s_prev, float * out,
                                      int n, int pass, LoopScratch & sc, cudaStream_t stream) const {
    const int width = cfg.width(), hc = cfg.hc_count, d = cfg.hidden_size;
    if (!entry.present || pass < 1 || pass - 1 >= int(entry.gs_eff.size())) {
        if (out != anchor) ck(cudaMemcpyAsync(out, anchor, size_t(n) * size_t(width) * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        return;
    }
    grouped_rms_norm_k<<<n * hc, 256, 0, stream>>>(s_prev, entry.norm_s_w->p, sc.ns->p, nullptr, d, hc, cfg.eps);
    grouped_rms_norm_k<<<n * hc, 256, 0, stream>>>(anchor, entry.norm_a_w->p, sc.na->p, sc.rms_a->p, d, hc, cfg.eps);

    const float one = 1.0f, zero = 0.0f;
    cb_loop(cublasSetStream(blas, stream), "set stream");
    // Keep n <= 16 decode/verify steps bit-identical to n == 1 (GEMV vs tiled SGEMM accumulation).
    if (n > 1 && n <= 16) {
        for (int t = 0; t < n; ++t) {
            cb_loop(cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, entry.rank, 1, width, &one,
                                entry.entry_a->p, 2 * width, sc.ns->p + size_t(t) * width, width, &zero,
                                sc.h_low->p + size_t(t) * entry.rank, entry.rank), "entry_a_s");
            cb_loop(cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, entry.rank, 1, width, &one,
                                entry.entry_a->p + width, 2 * width, sc.na->p + size_t(t) * width, width, &one,
                                sc.h_low->p + size_t(t) * entry.rank, entry.rank), "entry_a_a");
            cb_loop(cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, width, 1, entry.rank, &one,
                                entry.entry_b->p, entry.rank, sc.h_low->p + size_t(t) * entry.rank, entry.rank, &zero,
                                sc.delta->p + size_t(t) * width, width), "entry_b");
        }
    } else {
        cb_loop(cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, entry.rank, n, width, &one,
                            entry.entry_a->p, 2 * width, sc.ns->p, width, &zero, sc.h_low->p, entry.rank), "entry_a_s");
        cb_loop(cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, entry.rank, n, width, &one,
                            entry.entry_a->p + width, 2 * width, sc.na->p, width, &one, sc.h_low->p, entry.rank), "entry_a_a");
        cb_loop(cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, width, n, entry.rank, &one,
                            entry.entry_b->p, entry.rank, sc.h_low->p, entry.rank, &zero, sc.delta->p, width), "entry_b");
    }

    workspace_entry_combine_k<<<n * hc, 256, 0, stream>>>(
        anchor, sc.ns->p, sc.delta->p, sc.rms_a->p,
        entry.gs_eff[size_t(pass - 1)]->p, entry.gm_eff[size_t(pass - 1)]->p,
        out, d, hc, cfg.eps, cfg.delta_rms_match);
}

void LoopAdapter::run_cross_pass_mixer(cublasHandle_t blas, int core_step, const float * x, const float * m_prev, float * out,
                                       int n, int pass, LoopScratch & sc, cudaStream_t stream) const {
    if (core_step < 0 || core_step >= int(mixers.size())) {
        if (out != x) ck(cudaMemcpyAsync(out, x, size_t(n) * size_t(cfg.width()) * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        return;
    }
    const auto & mx = mixers[size_t(core_step)];
    if (!mx.present || mx.identity || pass < 1 || pass - 1 >= int(mx.dk_eff.size())) {
        if (out != x) ck(cudaMemcpyAsync(out, x, size_t(n) * size_t(cfg.width()) * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        return;
    }
    const int width = cfg.width(), hc = cfg.hc_count, d = cfg.hidden_size;
    grouped_rms_norm_k<<<n * hc, 256, 0, stream>>>(m_prev, mx.norm_w->p, sc.ns->p, nullptr, d, hc, cfg.eps);

    const float one = 1.0f, zero = 0.0f;
    cb_loop(cublasSetStream(blas, stream), "set stream");
    if (n > 1 && n <= 16) {
        for (int t = 0; t < n; ++t) {
            cb_loop(cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, mx.rank, 1, width, &one,
                                mx.mix_a->p, width, sc.ns->p + size_t(t) * width, width, &zero,
                                sc.h_low->p + size_t(t) * mx.rank, mx.rank), "mix_a");
            cb_loop(cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, width, 1, mx.rank, &one,
                                mx.mix_b->p, mx.rank, sc.h_low->p + size_t(t) * mx.rank, mx.rank, &zero,
                                sc.delta->p + size_t(t) * width, width), "mix_b");
        }
    } else {
        cb_loop(cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, mx.rank, n, width, &one,
                            mx.mix_a->p, width, sc.ns->p, width, &zero, sc.h_low->p, mx.rank), "mix_a");
        cb_loop(cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, width, n, mx.rank, &one,
                            mx.mix_b->p, mx.rank, sc.h_low->p, mx.rank, &zero, sc.delta->p, width), "mix_b");
    }

    cross_pass_mixer_combine_k<<<n * hc, 256, 0, stream>>>(
        x, sc.delta->p, mx.dk_eff[size_t(pass - 1)]->p, mx.g_eff[size_t(pass - 1)]->p,
        out, d, hc, cfg.eps, cfg.delta_rms_match);
}

void LoopAdapter::run_loop_cd(const float * m_final, const float * m_ref, const uint8_t * d_think_mask, float * out,
                              int n, int run_passes, cudaStream_t stream) const {
    if (run_passes < 2 || cfg.loop_cd_omega == 0.0f || !cfg.loop_cd_thinking) {
        if (out != m_final)
            ck(cudaMemcpyAsync(out, m_final, size_t(n) * size_t(cfg.width()) * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        return;
    }
    if (cfg.loop_cd_per_stream) {
        loop_cd_per_stream_k<<<n * cfg.hc_count, 256, 0, stream>>>(
            m_final, m_ref, d_think_mask, out, cfg.loop_cd_omega, cfg.hidden_size, cfg.hc_count, cfg.eps, cfg.loop_cd_rms_match);
    } else {
        loop_cd_whole_k<<<n, 256, 0, stream>>>(
            m_final, m_ref, d_think_mask, out, cfg.loop_cd_omega, cfg.width(), cfg.eps, cfg.loop_cd_rms_match);
    }
}

bool LoopAdapter::has_loras(int layer, int pass) const {
    for (const auto & lr : loras) {
        if (lr.layer != layer) continue;
        if (!lr.is_coda && pass <= 0) continue;
        return true;
    }
    return false;
}

void LoopAdapter::apply_loras(cublasHandle_t blas, int layer, int pass, const std::string & proj,
                              const float * x, float * y, int n, LoopScratch & sc, cudaStream_t stream) const {
    for (const auto & lr : loras) {
        if (lr.layer != layer || lr.proj != proj) continue;
        if (!lr.is_coda && pass <= 0) continue;
        const float one = 1.0f, zero = 0.0f;
        cb_loop(cublasSetStream(blas, stream), "set stream");
        cb_loop(cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, lr.rank, n, lr.in_dim, &one,
                            lr.lora_a->p, lr.in_dim, x, lr.in_dim, &zero, sc.h_low->p, lr.rank), "lora_a");
        if (!lr.gates.empty() && pass >= 1 && pass - 1 < int(lr.gates.size())) {
            const int cnt = n * lr.rank;
            mul_gate_k<<<(cnt + 255) / 256, 256, 0, stream>>>(sc.h_low->p, lr.gates[size_t(pass - 1)]->p, n, lr.rank);
        }
        cb_loop(cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, lr.out_dim, n, lr.rank, &lr.scale,
                            lr.lora_b->p, lr.rank, sc.h_low->p, lr.rank, &one, y, lr.out_dim), "lora_b");
    }
}

}  // namespace tqllm::flashnext
