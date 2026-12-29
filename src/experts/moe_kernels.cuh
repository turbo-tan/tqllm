#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace tqllm_cuda {
void moe_router(const float * router, const float * shared_gate, const __half * x,
                float * logits, int hidden, int experts, int n, cudaStream_t);
void moe_router_f32(const float * router, const float * shared_gate, const float * x,
                    float * logits, int hidden, int experts, int n, cudaStream_t);
// Device-side scatter of staged expert pieces into their bank slots: one launch for up to kScatterMax pieces (the
// descriptors travel as kernel parameters, so no descriptor buffer has to outlive the launch).
struct ScatterItem { const char * src; char * dst; unsigned long long bytes; };
constexpr int kScatterMax = 128;
// parts: blocks per item; zero-copy reads of pinned memory hold their SMs while PCIe-bound, so callers may use fewer.
void scatter_copy(const ScatterItem * items, int n, cudaStream_t stream, int parts = 8);
constexpr int kParamCopyMax = 8192;  // bytes per launch (kernel parameters, CUDA 12.1+ allows 32 KB)
void param_copy(const void * host, size_t bytes, void * dst, cudaStream_t stream);
void moe_topk(const float * logits, int * ids, float * weights, float * shared_weights,
              int experts, int topk, int n, float scale, cudaStream_t);
// Fused moe_topk + optional tail_skip + resident slot_of lookup in one warp-per-token launch (e <= 1024, n == 1 decode).
void moe_topk_slots(const float * logits, const int * slot_of, int * ids, int * slots, float * weights, float * shared_weights,
                    int experts, int topk, int n, float scale, int tail_skip_r, bool tail_renorm, cudaStream_t);
// Fused F32 router GEMV + softmax + top-k + slot_of lookup in one launch (n == 1, e <= 256, h % 4 == 0).
void moe_route_topk_slots_f32(const float * w_gate, const float * w_shared, const float * x, float * logits,
                              const int * slot_of, int * ids, int * slots, float * weights, float * shared_weights,
                              int e, int h, int k, float scale, int tail_skip_r, bool tail_renorm, cudaStream_t);
// GPU logit filter for temperature > 0 sampling: computes row max and collects (exp((l-mx)/T), id) for p > min_p.
struct FilterCand { float p; int id; };
void logits_filter_exp(const float * logits, int V, int n, float temp, float min_p,
                       int * row_max_bits, float * out_p, int * out_id, int * out_count, int max_cand, cudaStream_t);
// Graph-capturable packed variant: d_params[0] = 1/T, d_params[1] = log(min_p) * T, d_params[2] = k_want (0..kTopkStride);
// when k_want > 0 and out_topk != nullptr, extracts exact top-k_want per row (sorted by p desc, id asc) into out_topk.
void logits_filter_exp_packed(const float * logits, int V, int n, const float * d_params,
                              int * row_max_bits, FilterCand * out_cand, int * out_count, int max_cand, cudaStream_t,
                              FilterCand * out_topk = nullptr, int topk_stride = 0);
// Approximate tail skip: weights[t][i] = 0 where skip[t][i] != 0; renorm scales each token's other weights so the token's
// sum is unchanged (n tokens x topk, one launch per layer call instead of one memset per skipped assignment)
void moe_skip_weights(float * weights, const int * skip, int n, int topk, bool renorm, cudaStream_t);
// The same tail skip on the device (decode_rules.hpp tail_skip_targets, then moe_skip_weights): a token's assignments of
// rank r or lower take its first choice with weight 0, in place; r <= 0: no-op.
void moe_tail_skip(int * ids, float * weights, int n, int topk, int r, bool renorm, cudaStream_t);
// TQLLM_DEBUG=keep_map pruning: logits[t][e] += mask[e] (0 kept / -inf pruned) for e < experts, rows of stride ld
void logits_mask(float * logits, const float * mask, int n, int ld, int experts, cudaStream_t);
// moe_topk on two routings in one launch (this layer's and the next layer's prediction); e <= 1024, warp path.
void moe_topk2(const float * logits, int * ids, float * weights, float * shared_weights,
               const float * logits2, int * ids2, float * weights2, float * shared_weights2, int e, int k, int n, float scale, cudaStream_t);
void moe_topk_variant(const float * logits, int * ids, float * weights, float * shared_weights,
                      int e, int k, int n, float scale, bool warp, cudaStream_t stream);
// One assignment per expert per token; groups [experts][n], counts [experts]. Negative ids are skipped.
void moe_group(const int * ids, int * counts, int * groups, int experts, int n, int topk, cudaStream_t);
// Hot / cold expert split: hot_ids[i] = hot_slot[ids[i]] and cold_ids[i] = cold_slot[ids[i]] (-1 where the expert
// lives in the other set), so one expert launch per set covers every assignment exactly once.
// remap (adaptive residency): cold_ids[i] = remap[cold_slot[ids[i]]] (the expert's resident pool slot, -1: not resident)
void moe_split_ids(const int * ids, const int * hot_slot, const int * cold_slot, int * hot_ids, int * cold_ids,
                   int count, cudaStream_t stream, const int * remap = nullptr);
// Slot and dedup maps of one routed call built on the device, for a layer whose bank holds every expert (slot_of[e]):
// slots[a] = slot_of[ids[a]]; gu / dn (each count groups of kDedupStride ints, may be null) hold the groups the host
// build makes (opened in assignment order, up to kDedupCols columns each; inputs: the token for gu, the assignment for
// dn), and the groups after them slot -1 (the dedup kernels skip those). count <= 1024; groups >= count.
// extra >= 0: ids hold topk - 1 routed ids per token, and each token's last assignment is expert `extra` (a fused
// shared expert), as if the ids had been widened by moe_extend_ids first.
void moe_dedup_maps(const int * ids, const int * slot_of, int count, int topk, int * slots, int * gu, int * dn, int groups,
                    cudaStream_t stream, int extra = -1);
// Build per-slot assignment lists [experts][cap] and per-slot counts [experts] on device (zero host sync).
void moe_group_slots(const int * slots, int count, int experts, int cap, int * counts, int * groups, cudaStream_t stream);
// moe_topk (scale, n tokens of e <= 256 logits + the shared logit) then moe_dedup_maps(ids, slot_of, n * k, k, ...) in one
// launch, the same outputs; false (nothing launched) outside its shapes. tail_r > 0: moe_tail_skip(tail_r, renorm) runs
// between the top-k and the maps, as the separate launches do
bool moe_topk_dedup(const float * logits, int * ids, float * weights, float * shared_weights, int e, int k, int n, float scale,
                    const int * slot_of, int * slots, int * gu, int * dn, int groups, cudaStream_t stream, int tail_r = 0,
                    bool renorm = false);
// Expert parallelism over two ranks (rank r owns the experts e with e % 2 == r; every rank keeps every expert resident).
// Per layer a rank runs one expert launch over its own A assignments followed by the peer's Ap (inputs: its own rows, then
// the peer's). An own assignment of a peer-owned expert goes to the peer when it is among the first `cap` such assignments
// in assignment order; past the cap it is computed here, so the result rows always fit a fixed-size exchange.
// local_ids[i] (A + Ap): the expert id where this rank computes assignment i, else -1 (moe_dedup_maps skips it).
void ep_local_ids(const int * ids, int A, const int * peer_ids, int Ap, int rank, int cap, int * local_ids, cudaStream_t stream);
// send[k] = ed[A + b] for the k-th (k < cap) of the peer's assignments b that this rank computes; h bf16 per row
void ep_gather(const __nv_bfloat16 * ed, int A, const int * peer_ids, int Ap, int rank, int cap, __nv_bfloat16 * send, int h,
               cudaStream_t stream);
// ed[a] = recv[k] for the k-th (k < cap) own assignment a that the peer computed
void ep_scatter(const __nv_bfloat16 * recv, const int * ids, int A, int rank, int cap, __nv_bfloat16 * ed, int h, cudaStream_t stream);
// moe_dedup_maps totals since start: calls, groups, distinct experts (synchronous read)
void moe_dedup_stats(unsigned long long out[3]);
// counts[ids[i]] += 1 (routing profile)
void moe_count(const int * ids, unsigned long long * counts, int count, cudaStream_t stream);
// --moe-host-mb: copy the routed host (cold) experts of one layer into a device stage, one slot per assignment.
// span z: expert c of src (c = cold_ids[a] >= 0) -> dst slot a, `bytes` per expert (16-byte multiples, 16-byte aligned).
// stage_ids[a] = the first assignment with the same expert when cold_ids[a] >= 0 (each expert is copied once), else -1:
// the ids of the staged copy for the unchanged expert kernels.
struct MoeStageSpan { const void * src = nullptr; void * dst = nullptr; long long bytes = 0; };
constexpr int kMoeStageSpans = 6;
void moe_stage(const MoeStageSpan (&spans)[kMoeStageSpans], int nspans, const int * cold_ids, int * stage_ids, int count,
               cudaStream_t stream);
// Adaptive residency, grouped prompt chunks: an assignment of a pool-resident host expert moves from the host set to the
// pool. pool_ids[a] = slot_of_cold[cold_ids[a]] (-1: not resident, or not a host expert); where it is >= 0, cold_ids[a]
// becomes -1. The host set (stage or in place) then holds only the non-resident experts' assignments.
void moe_res_take(int * cold_ids, const int * slot_of_cold, int * pool_ids, int count, cudaStream_t stream);
// --moe-cache-mb: CLOCK cache of host experts, one pool per expert layout. For each assignment a with a host expert
// (cold_ids[a] = c >= 0, key = base + c): hit -> slot_ids[a] = its slot; miss -> a victim slot (never one used by this
// step), fill_src[a] = c, slot_ids[a] = victim. Single thread: count = n * topk assignments <= slots / 2.
struct MoeCachePool { int * slot_key; int * ref; int * hand; int slots; };
void moe_cache_lookup(const int * cold_ids, int count, int base, int * table, MoeCachePool pool, int * slot_ids, int * fill_src,
                      cudaStream_t stream);
// copy the missed experts (fill_src[a] >= 0) of every span into their cache slots (slot_ids[a]); spans as moe_stage
void moe_cache_fill(const MoeStageSpan (&spans)[kMoeStageSpans], int nspans, const int * fill_src, const int * slot_ids,
                    int count, cudaStream_t stream);
// CPU decode experts (src/experts/moe_cpu_pool.hpp). req / x / out / done: device views of the pool's host-mapped
// records; job, want, count (one int / unsigned each) and asg (MoeCpuReq::kMaxAssign ints) are device memory.
struct MoeCpuLink {
    void * req = nullptr; __half * x = nullptr; const __nv_bfloat16 * out = nullptr; const unsigned * done = nullptr;
    unsigned * job = nullptr; unsigned * want = nullptr; int * asg = nullptr; int * count = nullptr;
};
// Adaptive residency (qwen35_rules.hpp res_*): remap[cold_slot[e]] >= 0 is the host expert's resident VRAM pool slot (the
// GPU computes it); log [n * k] receives this layer's routed ids (counted at commit, moe_res_count); stats [4] += layer
// steps, CPU assignments, resident assignments, total routed assignments. All optional.
struct MoeResLink { const int * cold_slot = nullptr; const int * remap = nullptr; int * log = nullptr; unsigned long long * stats = nullptr; };
// post: the assignments of ids [n][k] whose expert has cpu_slot[e] >= 0 and is not resident (output row t * kv + j), the
// n input rows x [n][hidden] (fp16), then the job number; no job (want = 0) when the step routes nothing to the CPU
void moe_cpu_post(const int * ids, int n, int k, int kv, const int * cpu_slot, int layer, const __half * x, int hidden,
                  MoeCpuLink link, cudaStream_t stream, MoeResLink res = {});
// counts[l][e] += 1 for the routed ids of columns [col0, col0 + cols) in each layer's log row (log [layers][stride], k ids
// per column, negative or out-of-range ids skipped): the committed positions of the last verify
void moe_res_count(const int * log, int stride, int layers, int col0, int cols, int k, int experts, unsigned long long * counts,
                   cudaStream_t stream);
// wait: until the threads answered the posted job, then their bf16 rows into out at the assignments' rows
void moe_cpu_wait(MoeCpuLink link, __nv_bfloat16 * out, int hidden, cudaStream_t stream);
void moe_swiglu(const __nv_bfloat16 * gate, const __nv_bfloat16 * up, __half * act,
                int count, cudaStream_t);
void moe_sum(const __nv_bfloat16 * routed, const __nv_bfloat16 * shared, const float * weights,
             const float * shared_weights, __nv_bfloat16 * out, int hidden, int topk, int n, cudaStream_t);
// decode with the shared expert fused as assignment k of every token: out[t * (k + 1) + s] = s < k ? map(ids[t * k + s])
// : extra (map = hot_slot when given, else the id); cold_out[...] = cold_slot[id] for s < k, -1 for the shared slot
void moe_extend_ids(const int * ids, const int * hot_slot, const int * cold_slot, int * out, int * cold_out, int k, int n,
                    int extra, cudaStream_t stream, const int * remap = nullptr);
// moe_sum with `slots` routed rows per token (the first topk weighted) and the shared rows `shared_ld` elements apart
void moe_sum_strided(const __nv_bfloat16 * routed, int slots, const __nv_bfloat16 * shared, int shared_ld, const float * weights,
                     const float * shared_weights, __nv_bfloat16 * out, int hidden, int topk, int n, cudaStream_t);
}  // namespace tqllm_cuda
