#pragma once
// Native CPU SIMD kernel suite for tqLLM (src/backends/cpu):
// - Zero-syscall spin-hybrid worker pool (CpuFastPool)
// - 64-byte-aligned pre-bound workspaces (AlignedBuf, tqVrm / Bitloom zero-alloc pattern)
// - tqVrm 4-row x 32-col Q4Tile4 AVX2 INT8 repack + 4-chain split-accumulator FMA kernels
// - Multi-column kq_matmul / Q4Tile4 / BF16 / F32 GEMM and sparse candidate-row LM head
// - Vectorized Pade tanh, softcap, GeGLU, SwiGLU, RMSNorm/L2Norm, RoPE, FP16-KV causal/SWA
//   attention, GatedDeltaNet causal conv1d + dual-accumulator state sweep, and zero-RAM
//   prompt+output N-gram suffix self-speculation drafter.

#include "cpu_kquant.hpp"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <mutex>
#include <new>
#include <string>
#include <thread>
#include <vector>

namespace tqllm::cpu_backend {

// Returns optimal worker thread count (TQLLM_THREADS env, else active CPU affinity count).
int default_cpu_threads();

// 64-byte cache-line-aligned buffer allocated once at load/construction time.
struct AlignedBuf {
    void * p = nullptr;
    size_t bytes = 0;

    AlignedBuf() = default;
    explicit AlignedBuf(size_t n_bytes) { resize(n_bytes); }
    ~AlignedBuf() { reset(); }

    AlignedBuf(AlignedBuf && o) noexcept : p(o.p), bytes(o.bytes) {
        o.p = nullptr;
        o.bytes = 0;
    }
    AlignedBuf & operator=(AlignedBuf && o) noexcept {
        if (this != &o) {
            reset();
            p = o.p;
            bytes = o.bytes;
            o.p = nullptr;
            o.bytes = 0;
        }
        return *this;
    }
    AlignedBuf(const AlignedBuf &) = delete;
    AlignedBuf & operator=(const AlignedBuf &) = delete;

    void reset() noexcept {
        if (p) {
#if defined(_WIN32)
            _aligned_free(p);
#else
            std::free(p);
#endif
            p = nullptr;
            bytes = 0;
        }
    }

    void resize(size_t n_bytes) {
        if (n_bytes <= bytes && p) return;
        reset();
        if (!n_bytes) return;
        const size_t rounded = (n_bytes + 63u) & ~size_t(63u);
#if defined(_WIN32)
        p = _aligned_malloc(rounded, 64);
        if (!p) throw std::bad_alloc();
#else
        if (posix_memalign(&p, 64, rounded) != 0 || !p) throw std::bad_alloc();
#endif
        bytes = rounded;
        std::memset(p, 0, bytes);
    }

    void zero() noexcept {
        if (p && bytes) std::memset(p, 0, bytes);
    }

    template <class T>
    T * as() noexcept { return static_cast<T *>(p); }

    template <class T>
    const T * as() const noexcept { return static_cast<const T *>(p); }
};

// Spin-hybrid worker pool: spins briefly between back-to-back kernel dispatches inside one
// forward step (<0.3 us barrier wakeup), then sleeps cleanly on a condition variable when idle.
class CpuFastPool {
public:
    explicit CpuFastPool(int threads = 0);
    ~CpuFastPool();
    CpuFastPool(const CpuFastPool &) = delete;
    CpuFastPool & operator=(const CpuFastPool &) = delete;

    int threads() const noexcept { return n_threads_; }

    // Runs fn(task_idx) for task_idx in [0, n_tasks) across worker threads + caller.
    void parallel_for(int n_tasks, const std::function<void(int)> & fn);

    // Splits [0, total_items) into chunks of `grain` items and invokes fn(begin, end).
    void parallel_chunks(int total_items, int grain, const std::function<void(int, int)> & fn);

private:
    void worker_loop(int tid);
    void drain_tasks();

    int n_threads_ = 1;
    std::vector<std::thread> workers_;
    alignas(64) std::atomic<uint64_t> epoch_{0};
    alignas(64) std::atomic<int> next_task_{0};
    alignas(64) std::atomic<int> pending_workers_{0};
    alignas(64) std::atomic<int> sleeping_workers_{0};
    alignas(64) std::atomic<bool> stop_{false};
    const std::function<void(int)> * fn_ = nullptr;
    int n_tasks_ = 0;
    std::mutex sleep_mu_;
    std::condition_variable sleep_cv_;
    std::mutex err_mu_;
    std::exception_ptr err_;
};

// Packed matrix view supporting GGUF mapped bytes, stacked fused projections, or tqVrm Q4Tile4.
struct CpuMat {
    uint32_t type = 0;
    int cols = 0;
    int rows = 0;
    size_t row_bytes = 0;
    const uint8_t * raw = nullptr;   // raw row-major GGUF blocks (owned_raw or mmap view)
    AlignedBuf owned_raw;

    // tqVrm / Bitloom 4-row x 32-col pre-packed tile storage for GGML_Q4_0 (type == 2):
    // For each 4-row group rg in [0, (rows+3)/4) and 32-col block b in [0, cols/32):
    //   q4_qs:     64 bytes [row0_16B, row1_16B, row2_16B, row3_16B] (64-byte aligned!)
    //   q4_scales:  8 bytes [d_row0_fp16, d_row1_fp16, d_row2_fp16, d_row3_fp16]
    bool has_q4_tile4 = false;
    AlignedBuf q4_qs;
    AlignedBuf q4_scales;

    // tqVrm / Bitloom 4-row x 32-col pre-packed tile storage for GGML_Q8_0 (type == 8):
    //   q8_qs:    128 bytes [row0_32B, row1_32B, row2_32B, row3_32B] (64-byte aligned!)
    //   q8_scales:  8 bytes [d_row0_fp16, d_row1_fp16, d_row2_fp16, d_row3_fp16]
    bool has_q8_tile4 = false;
    AlignedBuf q8_qs;
    AlignedBuf q8_scales;

    // Lossless compact 4-row pre-packed tile storage for GGML_Q6_K (type == 14, 840 B/tile = raw Q6_K size):
    // For each 4-row group rg and 256-col block b:
    //   q6_ql: 512 bytes [4 ql chunks x 4 rows x 32 bytes] (64B-aligned)
    //   q6_qh: 256 bytes [2 qh chunks x 4 rows x 32 bytes] (64B-aligned)
    //   q6_sc:  64 bytes [4 rows x 16 int8 scales]
    //   q6_d:    8 bytes [4 fp16 scales]
    bool has_q6_tile4 = false;
    AlignedBuf q6_ql;
    AlignedBuf q6_qh;
    AlignedBuf q6_sc;
    AlignedBuf q6_d;

    // Lossless compact 4-row pre-packed tile storage for GGML_Q4_K (type == 12, 592 B/tile):
    // For each 4-row group rg and 256-col block b:
    //   q4k_qs:    512 bytes [4 chunks x 4 rows x 32 nibble bytes] (64B-aligned)
    //   q4k_sc_mn:  64 bytes [4 rows x (int8 s[8] + int8 mn[8])] (6-bit unsigned values 0..63 fit exact in int8)
    //   q4k_dm:     16 bytes [4 fp16 d + 4 fp16 dmin]
    bool has_q4k_tile4 = false;
    AlignedBuf q4k_qs;
    AlignedBuf q4k_sc_mn;
    AlignedBuf q4k_dm;

    bool valid() const noexcept { return raw != nullptr && cols > 0 && rows > 0; }

    // Initializes view over raw GGUF tensor bytes; repacks Q4_0 / Q8_0 / Q4_K / Q6_K when pack_tiles is true.
    void init_view(
        uint32_t ggml_type,
        int n_cols,
        int n_rows,
        const void * data,
        CpuFastPool * pool = nullptr,
        bool pack_tiles = true
    );

    // Vertically stacks multiple matrices [m0; m1; ...] of identical type & cols into one fused matrix.
    static CpuMat stack(const std::vector<const CpuMat *> & parts, CpuFastPool * pool = nullptr);

    // Quantizes an FP32 or BF16 row-major matrix [rows, cols] into Q8_0 (type 8) for fast INT8 GEMM.
    static CpuMat from_f32_to_q8_0(const float * src, int n_cols, int n_rows, CpuFastPool * pool = nullptr);
    static CpuMat from_bf16_to_q8_0(const uint16_t * src_bf16, int n_cols, int n_rows, CpuFastPool * pool = nullptr);

    // Requantizes any dequantizable GGUF matrix to Q4_0 (--exact off --dense-bits 4): per 32-block the scale with the
    // smallest squared error among 16 candidates in [0.75, 1] x the round-to-max scale (q4_0_quantize_block_mse).
    static CpuMat requant_q4_0(uint32_t type, const void * src, int n_cols, int n_rows, CpuFastPool * pool = nullptr,
                               bool pack_tiles = true);
};

// Requantizes to Q4_K (256-value super-blocks: 8 sub-blocks with 6-bit scale and min, 144 bytes) for cols % 256 == 0.
// Per sub-block: least-squares refit of (scale, min) from 8 starting scales, then the 6-bit codes, then the final
// nibbles against the coded scales (q4_k_quantize_superblock).
CpuMat requant_q4_k(uint32_t type, const void * src, int n_cols, int n_rows, CpuFastPool * pool = nullptr,
                    bool pack_tiles = true);
void q4_k_quantize_superblock(const float * x, uint8_t * dst) noexcept;

// Requantizes to Q6_K (256-value super-blocks: 16 groups of 16 with an int8 scale, 6-bit values, 210 bytes) for
// cols % 256 == 0 (--dense-bits 6); per group the scale with the least squared error among 8 candidates.
CpuMat requant_q6_k(uint32_t type, const void * src, int n_cols, int n_rows, CpuFastPool * pool = nullptr,
                    bool pack_tiles = true);
void q6_k_quantize_superblock(const float * x, uint8_t * dst) noexcept;

// One Q4_0 block (32 values -> 18 bytes: fp16 d, 16 nibble bytes, value = d * (q - 8)) with the scale search above.
void q4_0_quantize_block_mse(const float * x, uint8_t * dst) noexcept;

// Reusable scratch buffers for multi-column quantized activations (zero runtime malloc).
struct LinearScratch {
    std::vector<cpu::Xq> xq256;
    std::vector<cpu::Xq> xq32;
    std::vector<const cpu::Xq *> x_ptrs;
    std::vector<float *> y_ptrs;

    void ensure_cols(int m) {
        if (static_cast<int>(xq256.size()) < m) xq256.resize(static_cast<size_t>(m));
        if (static_cast<int>(xq32.size()) < m) xq32.resize(static_cast<size_t>(m));
        if (static_cast<int>(x_ptrs.size()) < m) x_ptrs.resize(static_cast<size_t>(m));
        if (static_cast<int>(y_ptrs.size()) < m) y_ptrs.resize(static_cast<size_t>(m));
    }
};

// Byte size of one row of `cols` elements in GGUF `type`.
size_t ggml_row_bytes(uint32_t type, int cols);
bool cpu_mat_type_supported(uint32_t type);

// cpuid: AVX2 + FMA + F16C present (x86 only). Every kernel with an AVX2 clone dispatches on it, so a CPU without AVX2
// never runs a VEX instruction. cpu_force_baseline_for_tests(true) makes it report false, so the tests can run the
// baseline clones on an AVX2 machine.
bool cpu_has_avx2_fma_f16c() noexcept;
void cpu_force_baseline_for_tests(bool on) noexcept;

// Dequantizes row `row_id` of matrix `W` into `dst[0..W.cols)` (optionally multiplied by `scale`).
void cpu_embed_row(const CpuMat & W, uint32_t row_id, float * dst, float scale = 1.0f);

// Multi-column matrix multiplication:
//   X: [m, W.cols] row-major FP32
//   Y: [m, out_stride] row-major FP32 (writes Y[t][0..W.rows); adds if accumulate == true).
void cpu_linear(
    const CpuMat & W,
    const float * X,
    int m,
    float * Y,
    int out_stride,
    bool accumulate,
    LinearScratch & scratch,
    CpuFastPool & pool
);

struct CpuLinearOut {
    const CpuMat * W = nullptr;
    float * Y = nullptr;
    int out_stride = 0;
    bool accumulate = false;
};

// Executes multiple projections sharing the same input X in a single activation quantization + single barrier.
void cpu_linear_group(
    const CpuLinearOut * outs,
    int n_outs,
    const float * X,
    int m,
    LinearScratch & scratch,
    CpuFastPool & pool
);

// Sparse candidate-row linear projection: computes out[j] = dot(W[row_ids[j]], x) for j in [0, n_ids).
// Avoids touching unused vocabulary rows during candidate readout scoring.
void cpu_linear_rows(
    const CpuMat & W,
    const float * x,
    const uint32_t * row_ids,
    int n_ids,
    float * out,
    LinearScratch & scratch
);

// Vectorized elementwise math & activations.
void cpu_tanh_f32(const float * src, float * dst, int n);
void cpu_softcap_f32(float * logits, int n, float softcap);
void cpu_swiglu_f32(const float * gate, const float * up, float * dst, int n);
void cpu_swiglu_split_f32(const float * gate_up, float * dst, int n_tokens, int ff, CpuFastPool * pool = nullptr);
void cpu_geglu_f32(const float * gate, const float * up, float * dst, int n, CpuFastPool * pool = nullptr);
void cpu_geglu_split_f32(const float * gate_up, float * dst, int n_tokens, int ff, CpuFastPool * pool = nullptr);

// RMSNorm / L2Norm over `n_segs` segments of length `dim`.
// If `l2_mode` is true, normalizes by sqrt(sum(x^2) + eps) * scale; else sqrt(mean(x^2) + eps) * scale.
// `weight` may be nullptr (unscaled norm). `in_place` (`src == dst`) is safe.
void cpu_rmsnorm_strided_f32(
    const float * src,
    int in_stride,
    float * dst,
    int out_stride,
    const float * weight,
    int dim,
    int n_segs,
    float eps,
    float scale = 1.0f,
    bool l2_mode = false,
    CpuFastPool * pool = nullptr
);

// Fused x[t] += rmsnorm(sub[t], weight, eps) * residual_scale for t in [0, n_tokens).
void cpu_post_norm_residual_add_f32(
    float * x,
    const float * sub,
    const float * weight,
    int n_tokens,
    int dim,
    float eps,
    float residual_scale = 1.0f,
    CpuFastPool * pool = nullptr
);

// NeoX RoPE in-place over `n_tokens`, each having `n_heads` with head stride `head_stride` and rotary dims `rot_dim`.
// `positions[t]` gives token t's sequence position. `freq_factors` (optional, size rot_dim/2) supports Gemma-4 proportional RoPE.
void cpu_rope_neox_batch_f32(
    float * x,
    int n_tokens,
    int token_stride,
    int n_heads,
    int head_stride,
    int rot_dim,
    const uint32_t * positions,
    float freq_base,
    const float * freq_factors = nullptr
);

// Converts FP32 vectors [n_elems] to/from IEEE FP16 uint16_t (F16C SIMD accelerated on x86_64).
void cpu_f32_to_f16(const float * src, uint16_t * dst, size_t n_elems);
void cpu_f16_to_f32(const uint16_t * src, float * dst, size_t n_elems);
void cpu_bf16_to_f32(const uint16_t * src, float * dst, size_t n_elems);

// Writes K and V for `n_tokens` into a slot's FP16 KV cache (supports ring-buffer capacity `kv_cap` > 0).
void cpu_kv_write_f16(
    const float * k_in,
    const float * v_in,
    uint16_t * k_cache,
    uint16_t * v_cache,
    int n_tokens,
    int n_head_kv,
    int head_dim,
    const uint32_t * positions,
    int kv_cap
);

// Online-softmax causal (or SWA) multi-head attention over FP16 KV cache, parallelized over (token, head).
// If `q_has_gate` is true (Qwen3.5), `q` has per-head layout [q_hd | gate_hd] (`q_head_stride = 2 * head_dim`)
// and output is multiplied by sigmoid(gate). Otherwise `q_head_stride = head_dim`.
void cpu_attention_causal_f16kv(
    const float * q,
    int q_token_stride,
    int q_head_stride,
    bool q_has_gate,
    const uint16_t * k_cache,
    const uint16_t * v_cache,
    float * out,
    int n_tokens,
    int n_head,
    int n_head_kv,
    int head_dim,
    const uint32_t * positions,
    int kv_cap,
    int sliding_window,
    float scale,
    CpuFastPool & pool
);

// Bidirectional multi-head encoder attention (FP32 Q, K, V [seq_len, n_head_*, head_dim]) for EmbeddingGemma2.
// If `sliding_window > 0`, attends to |i - j| <= sliding_window.
void cpu_attention_bidirectional_f32(
    const float * q,
    const float * k,
    const float * v,
    float * out,
    int seq_len,
    int n_head,
    int n_head_kv,
    int head_dim,
    int sliding_window,
    float scale,
    CpuFastPool & pool
);

// Packed zero-padding multi-sequence bidirectional encoder attention:
// `seq_offsets` has length `n_seqs + 1` (`total_tokens = seq_offsets[n_seqs]`); tokens in
// `[seq_offsets[b], seq_offsets[b + 1])` attend exclusively within sequence `b`.
void cpu_attention_bidirectional_packed_f32(
    const float * q,
    const float * k,
    const float * v,
    float * out,
    const int * seq_offsets,
    int n_seqs,
    int n_head,
    int n_head_kv,
    int head_dim,
    int sliding_window,
    float scale,
    CpuFastPool & pool
);

struct GdnSnapPoint {
    int t = -1;
    float * hist = nullptr;
    float * state = nullptr;
};

// Qwen3.5 GatedDeltaNet causal conv1d + SiLU over `n_tokens` [n_tokens, width], updating `hist` [(kernel - 1) * width].
// Supports per-step verify rollback (`save_hist_steps`) plus arbitrary zero-split mid-chunk prefix snapshots.
void cpu_gdn_conv_silu_batch_f32(
    const float * x,
    float * hist,
    const float * conv_w,
    float * out,
    int n_tokens,
    int width,
    int kernel,
    CpuFastPool * pool,
    float * save_hist_steps,
    const GdnSnapPoint * snaps,
    int n_snaps
);

void cpu_gdn_conv_silu_batch_f32(
    const float * x,
    float * hist,
    const float * conv_w,
    float * out,
    int n_tokens,
    int width,
    int kernel,
    CpuFastPool * pool = nullptr,
    float * save_hist_steps = nullptr,
    int snap_t0 = -1,
    float * snap_hist0 = nullptr,
    int snap_t1 = -1,
    float * snap_hist1 = nullptr,
    int snap_t2 = -1,
    float * snap_hist2 = nullptr
);

// Qwen3.5 GatedDeltaNet recurrence + L2 Q/K norm + RMSNorm(out) * silu(z), parallelized across `vh` value heads.
// Supports per-step verify rollback (`save_state_steps`) plus arbitrary zero-split mid-chunk prefix snapshots.
void cpu_gdn_delta_out_batch_f32(
    float * qkv_conv,
    const float * z_gate,
    const float * alpha_in,
    const float * beta_in,
    const float * ssm_a,
    const float * dt_bias,
    const float * ssm_norm_w,
    float * state,
    float * out,
    int n_tokens,
    int kh,
    int vh,
    int dk,
    int dv,
    float norm_eps,
    CpuFastPool & pool,
    float * save_state_steps,
    const GdnSnapPoint * snaps,
    int n_snaps
);

void cpu_gdn_delta_out_batch_f32(
    float * qkv_conv,
    const float * z_gate,
    const float * alpha_in,
    const float * beta_in,
    const float * ssm_a,
    const float * dt_bias,
    const float * ssm_norm_w,
    float * state,
    float * out,
    int n_tokens,
    int kh,
    int vh,
    int dk,
    int dv,
    float norm_eps,
    CpuFastPool & pool,
    float * save_state_steps = nullptr,
    int snap_t0 = -1,
    float * snap_state0 = nullptr,
    int snap_t1 = -1,
    float * snap_state1 = nullptr,
    int snap_t2 = -1,
    float * snap_state2 = nullptr
);

// Exact full-vocabulary log-softmax readout helper: given logits [vocab], writes log_softmax(logits)[ids[j]] in FP64.
void cpu_log_softmax_gather(const float * logits, uint32_t vocab, const std::vector<uint32_t> & ids, std::vector<double> & out);

// Zero-RAM Prompt + Generated-Output + Rolling-History N-gram Suffix Self-Speculation Drafter.
// Finds the most recent longest suffix match (4..2 tokens) in `generated`, `prompt`, and rolling slot `history`
// and drafts up to `max_draft` continuation tokens in <2 us. Verified against exact target greedy argmax so
// output is 100% bit-identical to T=0 decode.
struct SuffixNgramDrafter {
    double acc_ema = 0.55;
    uint64_t total_drafted = 0;
    uint64_t total_accepted = 0;
    std::vector<uint32_t> history;

    void reset() noexcept {
        acc_ema = 0.55;
    }

    void commit_history(const std::vector<uint32_t> & prompt, const std::vector<uint32_t> & out) {
        if (out.empty()) return;
        // Prepend the trailing 4 prompt tokens (e.g. `</think>\n\n`) so token 1 of the next reply matches immediately.
        const size_t tail = std::min<size_t>(4u, prompt.size());
        if (tail > 0u) {
            history.insert(history.end(), prompt.end() - static_cast<std::ptrdiff_t>(tail), prompt.end());
        }
        history.insert(history.end(), out.begin(), out.end());
        if (history.size() > 2048u) {
            history.erase(history.begin(),
                          history.begin() + static_cast<std::ptrdiff_t>(history.size() - 2048u));
        }
    }

    void commit_history(const std::vector<uint32_t> & out) {
        commit_history({}, out);
    }

    int draft(
        const std::vector<uint32_t> & prompt,
        const std::vector<uint32_t> & generated,
        int max_draft,
        uint32_t * out_draft
    ) const;

    void observe(int drafted, int accepted) noexcept {
        if (drafted <= 0) return;
        total_drafted += static_cast<uint64_t>(drafted);
        total_accepted += static_cast<uint64_t>(accepted);
        const double rate = static_cast<double>(accepted) / static_cast<double>(drafted);
        acc_ema = 0.82 * acc_ema + 0.18 * rate;
    }
};

}  // namespace tqllm::cpu_backend
