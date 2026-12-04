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
void moe_split_ids(const int * ids, const int * hot_slot, const int * cold_slot, int * hot_ids, int * cold_ids,
                   int count, cudaStream_t stream);
// Slot and dedup maps of one routed call built on the device, for a layer whose bank holds every expert (slot_of[e]):
// slots[a] = slot_of[ids[a]]; gu / dn (each count groups of kDedupStride ints, may be null) hold the groups the host
// build makes (opened in assignment order, up to kDedupCols columns each; inputs: the token for gu, the assignment for
// dn), and the groups after them slot -1 (the dedup kernels skip those). count <= 1024; groups >= count.
// extra >= 0: ids hold topk - 1 routed ids per token, and each token's last assignment is expert `extra` (a fused
// shared expert), as if the ids had been widened by moe_extend_ids first.
void moe_dedup_maps(const int * ids, const int * slot_of, int count, int topk, int * slots, int * gu, int * dn, int groups,
                    cudaStream_t stream, int extra = -1);
// moe_topk (scale, n tokens of e <= 256 logits + the shared logit) then moe_dedup_maps(ids, slot_of, n * k, k, ...) in one
// launch, the same outputs; false (nothing launched) outside its shapes
bool moe_topk_dedup(const float * logits, int * ids, float * weights, float * shared_weights, int e, int k, int n, float scale,
                    const int * slot_of, int * slots, int * gu, int * dn, int groups, cudaStream_t stream);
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
// stage_ids[a] = a when cold_ids[a] >= 0, else -1: the ids of the staged copy for the unchanged expert kernels.
struct MoeStageSpan { const void * src = nullptr; void * dst = nullptr; long long bytes = 0; };
constexpr int kMoeStageSpans = 6;
void moe_stage(const MoeStageSpan (&spans)[kMoeStageSpans], int nspans, const int * cold_ids, int * stage_ids, int count,
               cudaStream_t stream);
// --moe-cache-mb: CLOCK cache of host experts, one pool per expert layout. For each assignment a with a host expert
// (cold_ids[a] = c >= 0, key = base + c): hit -> slot_ids[a] = its slot; miss -> a victim slot (never one used by this
// step), fill_src[a] = c, slot_ids[a] = victim. Single thread: count = n * topk assignments <= slots / 2.
struct MoeCachePool { int * slot_key; int * ref; int * hand; int slots; };
void moe_cache_lookup(const int * cold_ids, int count, int base, int * table, MoeCachePool pool, int * slot_ids, int * fill_src,
                      cudaStream_t stream);
// copy the missed experts (fill_src[a] >= 0) of every span into their cache slots (slot_ids[a]); spans as moe_stage
void moe_cache_fill(const MoeStageSpan (&spans)[kMoeStageSpans], int nspans, const int * fill_src, const int * slot_ids,
                    int count, cudaStream_t stream);
void moe_swiglu(const __nv_bfloat16 * gate, const __nv_bfloat16 * up, __half * act,
                int count, cudaStream_t);
void moe_sum(const __nv_bfloat16 * routed, const __nv_bfloat16 * shared, const float * weights,
             const float * shared_weights, __nv_bfloat16 * out, int hidden, int topk, int n, cudaStream_t);
// decode with the shared expert fused as assignment k of every token: out[t * (k + 1) + s] = s < k ? map(ids[t * k + s])
// : extra (map = hot_slot when given, else the id); cold_out[...] = cold_slot[id] for s < k, -1 for the shared slot
void moe_extend_ids(const int * ids, const int * hot_slot, const int * cold_slot, int * out, int * cold_out, int k, int n,
                    int extra, cudaStream_t stream);
// moe_sum with `slots` routed rows per token (the first topk weighted) and the shared rows `shared_ld` elements apart
void moe_sum_strided(const __nv_bfloat16 * routed, int slots, const __nv_bfloat16 * shared, int shared_ld, const float * weights,
                     const float * shared_weights, __nv_bfloat16 * out, int hidden, int topk, int n, cudaStream_t);
}  // namespace tqllm_cuda
