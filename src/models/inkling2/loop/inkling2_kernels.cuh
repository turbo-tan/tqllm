#pragma once
// Inkling-2-Mini elementwise / small kernels (inkling2_kernels.cu). Activations: F32 buffers holding the values the
// transformers reference holds (BF16-rounded where it stores BF16), BF16 buffers as GEMM inputs. n = tokens of a chunk.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace tqllm_cuda::inkling2 {

constexpr int kMaxStates = 8;  // depth-attention entries (x0, three blocks, the partial; messages: two)
struct States { const float * s[kMaxStates]; int count; };

// depth attention: out[q][t][:] = sum_j softmax_j(query_q . rms(S_j[t]) / sqrt(D)) rms(S_j[t]), F32 (queries F32 [nq][D], nq <= 4);
// one block per token (attn_res_norm without norms)
// scratch: attn_res_norm_scratch_words(kSmallN, D) floats, owned by the caller, zeroed once before first use
void attn_res(const States & st, const float * queries, int nq, float * out, int n, int D, float * scratch, cudaStream_t s);
// y = bf16(w * rms(x)) as F32 and / or BF16 (either output may be null); w F32 [D]
void rms_norm(const float * x, const float * w, float * y32, __nv_bfloat16 * y16, int n, int D, float eps, cudaStream_t s);
void to_bf16(const float * x, __nv_bfloat16 * y, size_t n, cudaStream_t s);
void to_f32(const __nv_bfloat16 * x, float * y, size_t n, cudaStream_t s);
// embedding rows of `ids` (BF16 table [vocab][D]) -> rms with weight -> BF16-valued F32
void embed(const __nv_bfloat16 * table, const int * ids, const float * w, float * y, int n, int D, float eps, cudaStream_t s);
// static causal depthwise conv over n tokens, then (conv + x) / sqrt(5), BF16-rounded: x BF16 [n][C], w F32 [C][4]
// (tap 3 = current token), state F32 [C][3] (oldest first) updated in place
// y32 may add a residual: y32 = add + bf16(conv), rounded to BF16 again with round_sum
// hist (few-token calls only, may be null): the n inputs as BF16 [n][C] (spec-decode rollback)
void conv_static(const __nv_bfloat16 * x, const float * w, float * state, float * y32, __nv_bfloat16 * y16, int n, int C, cudaStream_t s,
                 const float * add = nullptr, bool round_sum = false, __nv_bfloat16 * hist = nullptr);
// dynamic: taps w_t[c][lag] = stat[lag][c] + dyn[t][(c / 128) * 4 + lag] (lag 0 = current), (sum + x) / 3
void conv_dynamic(const __nv_bfloat16 * x, const float * stat, const __nv_bfloat16 * dyn, float * state, __nv_bfloat16 * y16, int n, int C, cudaStream_t s,
                  __nv_bfloat16 * hist = nullptr);
// spec decode: the state after `keep` of the inputs recorded in hist, from the state before them (snap)
void conv_rollback(const float * snap, const __nv_bfloat16 * hist, float * state, int keep, int C, cudaStream_t s);
// message gate, first half: z = bf16(cat(rms(h), rms(m))) [n][2D]
void msg_gate_in(const float * h, const float * m, __nv_bfloat16 * z, int n, int D, float eps, cudaStream_t s);
// second half: g = F32(bf16 [n][rank]); f = tanh(F g), a = tanh(G g) (FT, GT: F, G transposed, BF16 [rank][D]); y = (1 - f) h + a m
void msg_gate_out(const __nv_bfloat16 * g, const __nv_bfloat16 * FT, const __nv_bfloat16 * GT, const float * h, const float * m, float * y, int n, int D,
                  int rank, cudaStream_t s);
// the same from fa = [F g, G g] (F32 [n][2 D], the gate projections as one gemv): y = (1 - tanh f) h + tanh(a) m
void msg_gate_combine(const float * fa, const float * h, const float * m, float * y, int n, int D, cudaStream_t s);
// r = boundary ? o : h + o (F32); out = bf16-valued F32 of r + y   (two separate helpers)
void add(const float * a, const float * b, float * y, size_t n, bool round_bf16, cudaStream_t s);
// out[t] = bf16(sum_k w[t][k] * y[t * topk + k])  (BF16 as F32 / BF16)
void moe_combine(const __nv_bfloat16 * y, const float * wts, __nv_bfloat16 * out, int n, int D, int topk, cudaStream_t s);
// same with y in grouped order: row of assignment a = inv[a], inv[order[j]] = j (computed into inv, A ints)
void moe_combine_grouped(const __nv_bfloat16 * yg, const int * order, int A, const float * wts, __nv_bfloat16 * out, int n, int D, int topk, int * inv,
                         cudaStream_t s);
// logits = c * tanh(x / c) in place
void softcap(float * x, size_t n, float c, cudaStream_t s);

// ---- few-token path (decode, verify blocks): every token's arithmetic is independent of n (n <= kSmallN) ----
constexpr int kSmallN = 8;
// BF16 matrix-vector products for up to kMaxSegs (W [rows][K], x [n][ldx]) pairs in one launch; y[t][row] (ldy) as BF16 or
// F32, F32 accumulate; K % 8 == 0, 16-byte aligned rows
constexpr int kMaxSegs = 8;
// scale non-null: W is INT8 [rows][K] (the bytes behind the pointer), row r's weights = int8 x scale[r] (fast mode)
struct GemvSeg { const __nv_bfloat16 * W; const __nv_bfloat16 * x; void * y; int rows, K, ldx, ldy, f32; const float * scale = nullptr;
                 const void * tq = nullptr; };  // tq: host-side TQT matrix (dense TQT): gemv() never reads it, project() routes it
// fast mode: rows of a BF16 matrix -> INT8 symmetric per row (scale = max |w| / 127, round to nearest)
void quantize_rows_i8(const __nv_bfloat16 * w, int8_t * q, float * scale, int rows, int K, cudaStream_t s);
// and back to BF16 (prompt chunks: cuBLAS on the dequantised rows, the same weights as the INT8 gemv)
void dequant_rows_i8(const int8_t * q, const float * scale, __nv_bfloat16 * w, int rows, int K, cudaStream_t s);
// BF16 segments with K % 64 == 0 run on tensor cores (a token's sums independent of n), INT8 rows on gemv_k
void gemv(const GemvSeg * segs, int nseg, int n, cudaStream_t s);
// BF16 gemv on tensor cores (fixed at load, #105) or on gemv_k (tests); either way a
// token's sums do not depend on n
void set_gemv_mma(bool on);
// the routed-expert family for decode / verify (force: --expert-kernels, 1 tensor cores, 0 warp, -1 this rule). A fixed
// rule, not a timing: the families round differently and time close together, so a timed pick changed the greedy text
// between restarts (#105). Tensor cores when the format has them and at least kMmaMinShare of every layer's experts
// sit on the card; with fewer, most visits read experts over the bus, where the warp kernels are faster.
// a TQT prompt chunk of at most this many rows on a card without BF16 expert copies runs on the decode kernels, 8 rows
// at a time, instead of decoding every expert of the layer to BF16
constexpr int kTqtFewPromptRows = 256;
// routed expert formats (ExpertMat::fmt): 1 MXFP8 rows, 2 NVF4 planes, 3 .. 5 TQT / TQT2 / TQT3 planes, 6 Q8 rows (GGUF Q8_0)
inline bool fmt_tqt(int fmt) { return fmt >= 3 && fmt <= 5; }
inline bool tqt_few_row_prompt(int fmt, bool bf16_experts, int n) { return fmt_tqt(fmt) && !bf16_experts && n <= kTqtFewPromptRows; }
constexpr int kMmaMinShare = 104;  // of 128: RTX 3090 (DFlash2, --exact off, 6 prompts) tensor cores 160 vs warp 133 tok/s at 128 resident, 105 vs 106 at 102, 56 vs 63 at 76
inline bool expert_family_mma(int force, bool mma_ok, int resident_share, int experts) {
    if (!mma_ok) return false;
    if (force >= 0) return force == 1;
    return resident_share * 128 >= kMmaMinShare * experts;
}
// every segment on gemv_k (per row: the sum order of the bounded LM head's BF16 rescoring, bf16_row_dot): the LM head
void gemv_rows(const GemvSeg * segs, int nseg, int n, cudaStream_t s);
// a stack of routed experts on the device: fmt 1 MXFP8 rows (w: per expert rows x (cols + cols / 32) bytes), fmt 6 Q8 rows
// (w: rows x (cols int8 + cols / 32 FP16 scales)), fmt 2 NVF4
// planes (w: codes [rows][cols / 2]; aux: [rows][cols / 16 E4M3 scales, F32 global]), fmt 3 TQT planes (w: stream bytes
// [rows][cols / 2]; aux: FP16 scales [rows][cols / 128]; weights in TQ4's rotated basis, so the few-token kernels read the
// activation rotated per 128 as FP16: xh); stride / aux_stride: bytes per expert
// With wp / ap (device arrays [experts]) each expert's data / aux sits at its own address (a device slot or mapped host
// memory: the experts that do not fit stream over the bus), else at w + e * stride.
struct ExpertMat {
    const uint8_t * w = nullptr; const uint8_t * aux = nullptr; size_t stride = 0, aux_stride = 0; int fmt = 0;
    const uint8_t * const * wp = nullptr; const uint8_t * const * ap = nullptr;
};
// routed experts, gate + up + softcapped SwiGLU: act[a][i] for assignment a = t * topk + k (expert ids[a]), x [n][cols]
// xh[c][:] = R x[c][:] per 128-column block (R = D H / sqrt(128), TQ4's rotation: signs S1, Sylvester Hadamard), x BF16 [ncols][k],
// k % 128 == 0, xh FP16 (the activation of TQT weights)
void rotate_h(const __nv_bfloat16 * x, __half * xh, int k, int ncols, cudaStream_t s);
// fmt 3 reads xh (x rotated per 128, FP16 [n][cols]) instead of x
void expert_gate_up(const ExpertMat & g, const ExpertMat & u, int rows, int cols, const __nv_bfloat16 * x, const int * ids, __nv_bfloat16 * act, int n,
                    int topk, float gc, float uc, cudaStream_t s, const __half * xh = nullptr);
// down + combine: out[t][r] = bf16(sum_k w[t][k] * bf16(W_down[ids[t][k]][r] . act[t * topk + k]))
// fmt 3 reads acth (act rotated per 128, FP16 [n * topk][cols]) instead of act
void expert_down(const ExpertMat & d, int rows, int cols, const __nv_bfloat16 * act, const int * ids, const float * wts, __nv_bfloat16 * out, int n,
                 int topk, cudaStream_t s, const __half * acth = nullptr);
// attn_res() for nq <= 4 streams, fused with rms_norm() of each stream i that has a weight w[i]:
// y16[i] = bf16(w[i] * rms(stream i)); out (F32 [nq][n][D]) may be null. n <= kSmallN splits D over blocks (two kernels,
// internal scratch); larger n runs one block per token. The per-token arithmetic does not depend on n either way.
// scratch (may be null for n > kSmallN) is owned by the caller and must be zeroed once before use, so capture never allocates.
void attn_res_norm(const States & st, const float * queries, int nq, float * out, const float * const * w, __nv_bfloat16 * const * y16, int n, int D,
                   float eps, float * scratch, cudaStream_t s);
// scratch words attn_res_norm needs for n <= kSmallN (0 otherwise); allocate the kSmallN maximum once.
int attn_res_norm_scratch_words(int n, int D);
// --np rows: the n <= kSmallN arithmetic (split D, fused norms) for any n, kSmallN rows a launch (the n > kSmallN
// variant above sums in another order); scratch as for kSmallN
// wide (may be null): zeroed attn_res_wide_scratch_words(kMaxWideRows, D) floats: up to attn_res_wide_rows() rows a launch
void attn_res_norm_few(const States & st, const float * queries, int nq, float * out, const float * const * w, __nv_bfloat16 * const * y16, int n,
                       int D, float eps, float * scratch, cudaStream_t s, float * wide = nullptr);
void attn_res_few(const States & st, const float * q, int nq, float * out, int n, int D, float * scratch, cudaStream_t s, float * wide = nullptr);
int attn_res_wide_scratch_words(int n, int D);
int attn_res_wide_rows();
// verify blocks (1 < n <= kSmallN): each distinct routed expert read once for all its assignments, every assignment with
// the arithmetic of expert_gate_up / expert_down (outputs equal those of single-token calls bitwise); groups: device
// scratch of 1 + n * topk * (1 + kSmallN) ints; act [n * topk][I], yd [n * topk][D] scratch
// expert_dedup for TQT / TQT2 / TQT3 experts: xh = x rotated per 128 (FP16 [n][D]), acth scratch [n * topk][I]; each group's
// rows are read once; results equal expert_gate_up / expert_down with the rotated activations bitwise
void expert_dedup_tqt(const ExpertMat & g, const ExpertMat & u, const ExpertMat & d, int I, int D, const __half * xh, const int * ids, const float * wts,
                      int * groups, __nv_bfloat16 * act, __half * acth, __nv_bfloat16 * yd, __nv_bfloat16 * out, int n, int topk, float gc, float uc,
                      cudaStream_t s);
void expert_dedup(const ExpertMat & g, const ExpertMat & u, const ExpertMat & d, int I, int D, const __nv_bfloat16 * x, const int * ids, const float * wts,
                  int * groups, __nv_bfloat16 * act, __nv_bfloat16 * yd, __nv_bfloat16 * out, int n, int topk, float gc, float uc, cudaStream_t s);
// decode / verify experts on tensor cores (NVF4 / MXFP8, n <= kSmallN): groups of the assignments routed to one expert, each
// expert's 16-row tiles once for all of its members; a token's results do not depend on n or the other tokens (bitwise).
// act [n * topk][I], yd [n * topk][D] scratch, out [n][D] (moe_combine of yd)
bool expert_mma_ok(const ExpertMat & g, const ExpertMat & d, int I, int D);
// TQT (fmt 3 .. 5): xh [n][D] and acth [n * topk][I] FP16 scratch for the rotated activations
void expert_mma(const ExpertMat & g, const ExpertMat & u, const ExpertMat & d, int I, int D, const __nv_bfloat16 * x, const int * ids, const float * wts,
                int * groups, __nv_bfloat16 * act, __nv_bfloat16 * yd, __nv_bfloat16 * out, int n, int topk, float gc, float uc, cudaStream_t s,
                __half * xh = nullptr, __half * acth = nullptr);
// its parts (benches): groups of A = n * topk assignments, then gate / up and down
void expert_mma_groups(const int * ids, int A, int * groups, cudaStream_t s);
// --np rows and short prompt chunks (n up to kMaxWideExpertRows): every distinct expert of all n rows read once per
// kMaxMembers of its members (expert_mma reads them once per kSmallN-row call); each row's bits equal expert_mma's.
// groups: 1 + n * topk * (1 + kSmallN) ints
constexpr int kMaxWideRows = 64, kMaxWideExpertRows = 128, kMaxWideAssign = 1024;
void expert_mma_wide(const ExpertMat & g, const ExpertMat & u, const ExpertMat & d, int I, int D, const __nv_bfloat16 * x, const int * ids, const float * wts,
                     int * groups, __nv_bfloat16 * act, __nv_bfloat16 * yd, __nv_bfloat16 * out, int n, int topk, float gc, float uc, cudaStream_t s,
                     __half * xh = nullptr, __half * acth = nullptr);
// --np rows: BF16 tensor-core segments (gemv's mma path) for kSmallN < n <= kMaxWideRows tokens, each weight tile read once
// for all rows; false (nothing launched) when a segment cannot run there (INT8 / TQT rows, alignment): run gemv per 8 rows
bool gemv_wide(const GemvSeg * segs, int nseg, int n, cudaStream_t s);
void expert_mma_gate_up(const ExpertMat & g, const ExpertMat & u, int I, int D, const __nv_bfloat16 * x, const int * ids, const int * groups,
                        __nv_bfloat16 * act, int A, int topk, float gc, float uc, cudaStream_t s);
void expert_mma_down(const ExpertMat & d, int D, int I, const __nv_bfloat16 * act, const int * ids, const int * groups, __nv_bfloat16 * yd, int A,
                     cudaStream_t s);
// counts[ids[a]] += 1 for a < A (routed-expert use per layer)
void count_routes(const int * ids, int A, int * counts, cudaStream_t s);
// router selection from F32 logits [n][E]: s = sigmoid; top-k of s + bias (lowest id on ties); w = s / sum * scale
// counts (may be null): counts[ids[a]] += 1 for every chosen expert (count_routes in the same launch)
void route_topk(const float * logits, const float * bias, int * ids, float * wts, int n, int E, int topk, float scale, cudaStream_t s,
                int * counts = nullptr);

// a thread block of a kernel or a virtual block of a fused kernel: block index, thread index, threads, named barrier
// (0 = the whole block); the decode kernels' bodies take one so fused kernels can run them for sub-blocks
struct Blk {
    int x, y, z, t, nt, bar;
#ifdef __CUDACC__
    __device__ __forceinline__ void sync() const { asm volatile("bar.sync %0, %1;" ::"r"(bar), "r"(nt) : "memory"); }
#endif
};
#ifdef __CUDACC__
__device__ __forceinline__ Blk blk_of_launch() {
    return Blk{int(blockIdx.x), int(blockIdx.y), int(blockIdx.z), int(threadIdx.x), int(blockDim.x), 0};
}
#endif
// few-token path (n <= kSmallN): conv k + conv v (static or dynamic) and kv_finish of n tokens in one launch (a block of
// 128 per KV head; the bodies of conv_static / conv_dynamic / inkling2_kv_finish); s[0].C / d[0].C = kvheads * 128
struct ConvStaticA { const __nv_bfloat16 * x; const float * w; float * state; float * y32; __nv_bfloat16 * y16; int n, C; const float * add; int round_sum; __nv_bfloat16 * hist; };
struct ConvDynamicA { const __nv_bfloat16 * x; const float * stat; const __nv_bfloat16 * dyn; float * state; __nv_bfloat16 * y16; int n, C; __nv_bfloat16 * hist; };
struct KvFinishA { const __nv_bfloat16 * k; const __nv_bfloat16 * v; __nv_bfloat16 * kc; __nv_bfloat16 * vc; int kvheads; float clip, eps; const int * dpos; int ring; };
struct ConvKvA { int dyn[2]; ConvStaticA s[2]; ConvDynamicA d[2]; KvFinishA kv; };
void conv_kv_finish(const ConvKvA & a, int n, cudaStream_t s);

// --np N decode: row i of n is one token of sequence rseq[i] at position rpos[i] (device ints). tab: device pointers
// [sequences][visits][kRowTab] (the K / V page table: ints, logical page -> pool page; unused; conv states of k, v,
// attention out, ffn out). K / V live in pages of kPageRows rows in kpool / vpool: position t is logical row
// (ring ? t % ring : t), page row / kPageRows. Each row runs the arithmetic of its sequence's own one-token step (the
// kernels' bodies with n = 1), so a batched step equals the sequences' single steps bitwise.
constexpr int kRowTab = 6, kPageRows = 16;
struct Rows { void * const * tab; const int * rseq; const int * rpos; int visits, visit, ring; __nv_bfloat16 * kpool, * vpool; };
// K / V rows src[map[i].x] -> pool row map[i].y (row = kvheads * 128 BF16), i < m
void copy_kv_rows(const __nv_bfloat16 * sk, const __nv_bfloat16 * sv, __nv_bfloat16 * dk, __nv_bfloat16 * dv, const int2 * map, int m, int row_elems,
                  cudaStream_t s);
// conv k + conv v + kv_finish of n rows (a's pointers address row 0 of [n][...] buffers; its states / caches / dpos unused)
void conv_kv_finish_rows(const ConvKvA & a, const Rows & r, int n, cudaStream_t s);
// conv_static of n rows, the state of row i is conv state `which` (0..3) of its sequence; y32 / y16 / add: [n][C]
void conv_static_rows(const __nv_bfloat16 * x, const float * w, const Rows & r, int which, float * y32, __nv_bfloat16 * y16, int n, int C,
                      const float * add, bool round_sum, cudaStream_t s);

// exact greedy LM head for one decode token: w BF16 [rows][K] (rows >= V), q / scale its INT8 per-row copy
// (quantize_rows_i8), bound [V] from head_bound_build: |x . w_r - approx_r| <= |x| bound_r. Every row gets the INT8 score;
// only rows whose score + |x| bound can still reach the best row's floor (two BF16 ulps of separation below its lower
// bound) are rescored with the gemv's BF16 sum, bf16, softcap; token = their argmax (lowest index on ties) = the argmax of
// the full softcapped logits. n <= kSmallN rows x [n][K] -> token[n]; approx: n * V floats; cells: 2 zeroed words (cleared
// again after each call); token2 may be null.
struct HeadBound { const __nv_bfloat16 * w; const int8_t * q; const float * scale; const float * bound; int rows, K, V; };
void head_bound_build(const __nv_bfloat16 * w, const int8_t * q, const float * scale, float * bound, int rows, int K, cudaStream_t s);
void head_greedy(const HeadBound & h, const __nv_bfloat16 * x, int n, float cap, float * approx, unsigned long long * cells, int * token, int * token2,
                 cudaStream_t s);
// --np rows: head_greedy for n rows (any n) with each row's arithmetic as there, the rows' rescoring in one launch (the
// BF16 head in host memory: one row at a time waited on the bus for each); approx n * V floats, cells 2 n zeroed words
void head_greedy_rows(const HeadBound & h, const __nv_bfloat16 * x, int n, float cap, float * approx, unsigned long long * cells, int * token,
                      cudaStream_t s);
// sampling under --np: for each row with temps[r] > 0 (device), a superset of its sampling window (the topk[r] best
// tokens among those whose softcapped logit can lie within kSampleWindow x temperature of the best; best[r]: the row's
// greedy token; approx: head_greedy's INT8 scores, still in place), at most ncap a row: cnt[r] (may exceed ncap: then
// the row needs its full logits), idx [n][ncap] (any order), val: their exact softcapped logits (== the full logits
// row's values). nx: n floats, st: 4 n floats of scratch.
constexpr float kSampleWindow = 16.0f;  // exp(-16) = 1.1e-7 of the best token's probability: below it the sampler draws nothing
constexpr int kSampleSearch = 14;       // bisection steps of the top-k threshold
void sample_candidates(const HeadBound & h, const __nv_bfloat16 * x, int n, float cap, const float * approx, const int * best, const float * temps,
                       const int * topk, float * nx, float * st, int ncap, int * idx, int * cnt, float * val, cudaStream_t s);
// argmax of n F32 values (lowest index on ties) into *token (and *token2); cells as above
void argmax_greedy(const float * x, size_t n, unsigned long long * cells, int * token, int * token2, cudaStream_t s);

}  // namespace tqllm_cuda::inkling2
