#pragma once
// DFlash2 drafter kernels (block-diffusion speculative drafter, z-lab) and load-time TQ3_4S quantisation.
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace tqllm_cuda {

// FP32 weights [rows][k] -> TQ3_4S blocks (GGUF layout), following llama.cpp-tq3 quantize_row_tq3_4s_ref:
// 32-point RHT, per-8 scale fit (4 refinement passes against the codebook), E3M5 scale encoding.
void tq3_quantize(const float * x, void * out, int64_t nblocks, cudaStream_t);
// DFlash2 dynamic depthwise conv inside a block of n tokens (kernel 2, groups of `group` channels):
// y[t][c] = sum_tap (dyn[t][g + G*(tap + 2*side)] + base[c + C*(tap + 2*side)]) * h[t - tap][c], h[-1] = 0.
void dflash_conv(const __nv_bfloat16 * h, const __nv_bfloat16 * dyn, int dyn_stride, const float * base, int side,
                 __nv_bfloat16 * y, int n, int channels, int group, cudaStream_t, int block = 0,
                 const __nv_bfloat16 * residual = nullptr,
                 void * fq4_xt = nullptr, void * fq4_meta = nullptr);
// Top-16 (value, index) per row of x [rows][len], descending; ties -> lower index.
void topk16(const float * x, int len, int rows, float * vals, uint32_t * idx, cudaStream_t);
// DFlash2 selector lattice for block positions 1..n-1 (n <= 8), ranks r = 256:
// score[i][j][k] = unary[i][k] + sum_r next[cand[i][k]][r] * prev[p_ij][r] * gate[i][r], p_1j = anchor (or *anchor_dev),
// p_ij = cand[i-1][j] for i >= 2. cand hold token ids; tables BF16 [vocab][rank]; gate BF16 [n][rank].
// dst row r = src row ids[r] (row_bytes each), device ids.
void gather_rows(const void * src, void * dst, const uint32_t * ids, int n, int64_t row_bytes, cudaStream_t);
// Tree commit: in every described buffer, move row cols[d] to row d (d = 1 .. k - 1; cols[0] = 0, cols ascending).
struct PathGather {
    void * base;
    int64_t row_bytes;  // multiple of 16
    int use_pos;        // rows start at base + pos * row_bytes (KV caches)
};
void gather_path(const PathGather * descs, int n, const int * cols, int k, int pos, cudaStream_t);
// Device-side best-first token tree (anchor + up to budget nodes) from the DFlash2 lattice: tok / par / dep for the
// verify, plus optional cumulative path probabilities (same length as tree) and greedy chain (anchor + up to
// min(budget, B - 1) tokens) for per-step sizing.
// noise.on (a sampled request): the target draws output index noise.base + depth - 1 as the Gumbel-max of its own scores with
// the noise of (seed, index), known before the draft. A candidate then ranks by score / T + that noise, as in
// dflash_chain_coupled, and its probability is the softmax of inv_temp times those sums: siblings are the next likeliest
// draws, not the next likeliest tokens. Only which drafts are checked changes, never the output.
struct TreeNoise {
    uint64_t seed = 0;
    uint32_t base = 0;                       // output index of the anchor's draw
    float inv_temp = 1.f, log_cut = 0.f;     // 1 / T; candidates further below their row's best are left out
    bool on = false;
};
void dflash_tree(const uint32_t * idx, const float * score, const uint32_t * anchor, int B, int budget, uint32_t * tok,
                 int * par, int * dep, cudaStream_t, float inv_temp = 1.f, float min_prob = 0.f,
                 float * path_prob = nullptr, uint32_t * chain_tok = nullptr, float * chain_prob = nullptr,
                 const TreeNoise & noise = {});
// Device-side greedy chain (want tokens) from the DFlash2 lattice, the same picks as the host chain.
void dflash_chain(const uint32_t * idx, const float * score, int want, uint32_t * tok, cudaStream_t);
// Coupled chain for a sampled request: draft i (output index base + i) is the Gumbel-max of score / T + g(gumbel_key(seed,
// base + i), token) over its 16 candidates (those within log_cut of the row's best), the noise the target's own draw at that
// index uses (fn_engine_decode.cpp pick). The drafts then equal the target's sampled tokens whenever the two distributions
// agree; the output stays an exact sample of the target whatever is drafted.
void dflash_chain_coupled(const uint32_t * idx, const float * score, int want, uint32_t * tok, uint64_t seed, uint32_t base,
                          float inv_temp, float log_cut, cudaStream_t);
void dflash_chain_multi(const uint32_t * idx, const float * score, int idx_stride, int score_stride, int want,
                        uint32_t * tok, int S, cudaStream_t);
// idx[i] = ids[idx[i]] (draft-vocabulary row -> token id, on the device).
void map_ids(uint32_t * idx, const uint32_t * ids, int n, cudaStream_t);
// A [vocab][rank] selector table: BF16 values, or the file's Q4_K blocks (rank a multiple of 256) decoded per row read.
struct SelTable {
    const void * p = nullptr;
    bool q4k = false;
};
void dflash_lattice(const uint32_t * cand, const float * unary, const __nv_bfloat16 * gate, int gate_stride,
                    SelTable next, SelTable prev, uint32_t anchor, int n, int rank,
                    float * score, cudaStream_t, const uint32_t * anchor_dev = nullptr);
void dflash_lattice_multi(const uint32_t * cand, const float * unary, const __nv_bfloat16 * gate,
                          int cand_seq_stride, int gate_seq_stride, int score_seq_stride, int gate_stride,
                          SelTable next, SelTable prev, int n, int rank, float * score,
                          const uint32_t * anchor_dev, int S, cudaStream_t);

// DFlash2 drafter layer primitives (the drafter's own; same arithmetic as the 27B's, no RoPE scaling)
void dflash_rms(const __nv_bfloat16 * x, int xts, int xrs, const float * w, __nv_bfloat16 * y, int yts, int yrs, int len,
                int rows, int n, float eps, cudaStream_t,
                void * fq4_xt = nullptr, void * fq4_meta = nullptr);
void dflash_rope(__nv_bfloat16 * x, int ts, int n, int heads, int dim, int rot, const int * dpos0, float theta, cudaStream_t);
void dflash_rope_multi(__nv_bfloat16 * x, int seq_stride, int ts, int max_n, int heads, int dim, int rot,
                       const int * dpos0, const int * doff, const int * dn, int S, float theta, cudaStream_t);
void dflash_cache_write(const __nv_bfloat16 * k0, const __nv_bfloat16 * v0, int ts, int n, __nv_bfloat16 * kc,
                        __nv_bfloat16 * vc, const int * dpos0, int kvheads, int dim, cudaStream_t, int ring);
void dflash_cache_write_multi(const __nv_bfloat16 * k0, const __nv_bfloat16 * v0, int seq_stride, int ts, int max_n,
                              __nv_bfloat16 * const * kc_ptrs, __nv_bfloat16 * const * vc_ptrs,
                              const int * dpos0, const int * doff, const int * dn, int kvheads, int dim,
                              int S, cudaStream_t, int ring);
void dflash_swiglu(const __nv_bfloat16 * gu, int n, int F, __nv_bfloat16 * act, cudaStream_t,
                   void * fq4_xt = nullptr, void * fq4_meta = nullptr);
void dflash_residual(__nv_bfloat16 * x, const __nv_bfloat16 * y, int n, cudaStream_t);
void dflash_gather_multi(const __nv_bfloat16 * const * src_ptrs, const int * doff, const int * dn,
                         __nv_bfloat16 * dst, int width, int max_n, int S, cudaStream_t);
void dflash_tp_stage_bf16(const __nv_bfloat16 * src, __nv_bfloat16 * dst_sysmem, int n_bf16, cudaStream_t);
void dflash_tp_load_bf16(const __nv_bfloat16 * src_sysmem, __nv_bfloat16 * dst_local, int n_bf16, cudaStream_t);
void dflash_tp_sum_bf16(const __nv_bfloat16 * a0, const __nv_bfloat16 * a1, __nv_bfloat16 * dst,
                        int n_bf16, bool sys0, bool sys1, cudaStream_t);
void dflash_tp_stage_bfp10(const __nv_bfloat16 * src, __nv_bfloat16 * dst_sysmem, int n_bf16, cudaStream_t);
void dflash_tp_sum_bfp10(const __nv_bfloat16 * a0, const __nv_bfloat16 * a1, __nv_bfloat16 * dst,
                         int n_bf16, bool sys0, bool sys1, cudaStream_t);
void dflash_set_int(int * dst, int v, cudaStream_t);
void dflash_set_anchor_pos(uint32_t * dst_anchor, uint32_t anchor, int * dst_pos, int pos, cudaStream_t);
void dflash_pack_drafts(uint32_t anchor, const uint32_t * tok, int want,
                        uint32_t * dst_block_dev0, uint32_t * dst_drafts_map,
                        uint32_t * dst_block_sysmem_map, cudaStream_t);
} // namespace tqllm_cuda
