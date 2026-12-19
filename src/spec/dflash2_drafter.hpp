#pragma once
// DFlash2 block-diffusion drafter (llama.cpp `dflash` GGUF layout) as a module any engine can drive: the engine hands it
// the target's features of committed positions (inject) and asks for a draft chain after an anchor token (draft). The
// drafter owns its weights (via the weight-format registry), its sliding-window K/V ring and its scratch; the engine
// supplies its token embedding and its logits head as callbacks. RoPE (NeoX, full head) and theta come from the drafter
// GGUF: Flash-Next's drafter uses 10000 while the target uses 1e7.
#include "weight_format.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace tqllm_cuda { class Fp8Gemm; }

namespace tqllm {

class Dflash2Drafter {
public:
    // host token ids -> out [n][hidden] BF16 on the device
    using EmbedFn = std::function<void(const std::vector<uint32_t> & tokens, __nv_bfloat16 * out, cudaStream_t)>;
    // x [n][hidden] BF16 -> logits [n][vocab] FP32 (the target's full LM head)
    using HeadFn = std::function<void(const __nv_bfloat16 * x, int n, float * logits, cudaStream_t)>;
    // fused head matvec + per-column top-16 into vals [n][16], idx [n][16] (optional fast path)
    using HeadTopkFn = std::function<void(const __nv_bfloat16 * x, int n, float * vals, uint32_t * idx, void * scratch, cudaStream_t)>;

    Dflash2Drafter(const std::string & path, int target_hidden, int vocab, float eps, cudaStream_t stream,
                   int shortlist_k = 0, const uint32_t * shortlist_map = nullptr);
    ~Dflash2Drafter();
    Dflash2Drafter(const Dflash2Drafter &) = delete;
    Dflash2Drafter & operator=(const Dflash2Drafter &) = delete;

    // zero-based target layers whose completed outputs form the features (the GGUF lists them one-based)
    const std::vector<int> & target_layers() const { return layers_; }
    bool next_attn_mix() const { return next_attn_mix_; }
    int features() const { return int(layers_.size()) * hidden_; }  // per position
    int block() const { return block_; }
    size_t device_bytes() const { return bytes_; }
    // stop a chain at the first draft below this probability among its position's 16 best (0: always block - 1)
    void set_tau(float t) { tau_ = t; }
    // sampled request: the next draft() chain picks by the target's Gumbel noise for output indexes base, base + 1, ...
    // (dflash_chain_coupled); off = the greedy lattice chain
    void set_noise(bool on, uint64_t seed, uint32_t base, float temp, float log_cut) {
        noise_on_ = on && temp > 0.f; noise_seed_ = seed; noise_base_ = base; noise_inv_temp_ = temp > 0.f ? 1.f / temp : 1.f;
        noise_log_cut_ = log_cut;
    }
    void set_record_confs(bool on) { record_confs_ = on; }
    void set_head_topk(HeadTopkFn fn) { head_topk_ = std::move(fn); }
    const std::vector<float> & last_confs() const { return last_confs_; }
    // Several sequences (serving slots) share the weights; each has its own K/V ring. Sequence 0 exists from the start;
    // inject / draft run on the selected one.
    void set_sequences(int n);
    void select_sequence(int s);
    void invalidate_graphs();

    // features [n][features()] BF16 of positions pos0 .. pos0 + n - 1 into every layer's K/V ring
    void inject(const __nv_bfloat16 * feats, int n, uint32_t pos0);
    // batched inject over S sequences: shared fc and w_kv_all projections across all committed rows
    void inject_multi(const std::vector<int> & seqs, const std::vector<const __nv_bfloat16 *> & feats,
                      const std::vector<int> & ns, const std::vector<uint32_t> & pos0s);
    // a chain of up to `want` (< block) draft tokens after `anchor`, the token at position pos
    std::vector<uint32_t> draft(uint32_t anchor, uint32_t pos, int want, const EmbedFn & embed, const HeadFn & head);
    // batched greedy chains for S sequences in one shared drafter forward + head pass
    std::vector<std::vector<uint32_t>> draft_multi(const std::vector<int> & seqs, const std::vector<uint32_t> & anchors,
                                                   const std::vector<uint32_t> & pos0s, int want,
                                                   const EmbedFn & embed, const HeadFn & head);
    // best-first token tree of anchor + budget nodes (<= 16 total) in parent-before-child order
    void draft_tree(uint32_t anchor, uint32_t pos, int budget, const EmbedFn & embed, const HeadFn & head,
                    std::vector<int> & tokens, std::vector<int> & parents, std::vector<int> & depths,
                    float inv_temp = 1.f, float min_prob = 0.f);

private:
    // row-concatenated weights; one part per run of equal types (K-quant files mix Q4_K / Q6_K within one group)
    struct Rows { std::vector<Mat> parts; int rows = 0, cols = 0; };
    struct Layer {
        const float * attn_norm = nullptr, * q_norm = nullptr, * k_norm = nullptr, * ffn_norm = nullptr;
        const float * attn_conv_base = nullptr, * ffn_conv_base = nullptr;
        Mat conv_attn, conv_ffn, wo, down;
        Rows w_qkv, w_gu;
        __nv_bfloat16 * kc = nullptr, * vc = nullptr;
    };
    void mm(const Mat & m, const __nv_bfloat16 * x, __nv_bfloat16 * y, int n);  // y [n][rows] = W x, x [n][cols]
    void mm(const Rows & m, const __nv_bfloat16 * x, __nv_bfloat16 * y, int n);
    void run_lattice(uint32_t anchor, uint32_t pos, const EmbedFn & embed, const HeadFn & head, int max_head_rows = 0);
    void * dev(size_t bytes);  // owned device allocation
    void free_dev(void * p, size_t bytes);
    template <class T> void realloc_dev(T *& ptr, size_t & cap_elems, size_t need_elems);
    void inject_slice(const __nv_bfloat16 * feats, int n, uint32_t pos0);

    cudaStream_t s_;
    int hidden_ = 0, vocab_ = 0, ffn_ = 0, heads_ = 0, kvheads_ = 0, hd_ = 0, block_ = 0, group_ = 0, window_ = 0;
    int rank_ = 0, ring_ = 0, conv_rows_ = 0, shortlist_k_ = 0;
    const uint32_t * shortlist_map_ = nullptr;
    float eps_ = 1e-6f, theta_ = 10000.f, tau_ = 0.f;
    bool noise_on_ = false; uint64_t noise_seed_ = 0; uint32_t noise_base_ = 0; float noise_inv_temp_ = 1.f, noise_log_cut_ = 0.f;
    uint32_t mask_id_ = 0;
    bool next_attn_mix_ = false, warmed_ = false, inj_warmed_ = false, record_confs_ = false;
    std::vector<float> last_confs_;
    std::map<std::tuple<const void *, int, int>, cudaGraphExec_t> graphs_;
    std::map<std::tuple<const void *, const void *, const void *, int>, cudaGraphExec_t> inj_graphs_;
    std::vector<int> layers_;
    std::vector<Layer> L_;
    std::vector<std::vector<__nv_bfloat16 *>> rings_;  // per sequence: [layer * 2 + side] K / V ring
    Mat fc_, sel_hidden_;
    Rows w_kv_all_;
    const float * enc_norm_ = nullptr, * out_norm_ = nullptr;
    const __nv_bfloat16 * sel_prev_ = nullptr, * sel_next_ = nullptr;  // [vocab][rank]
    std::vector<void *> owned_;
    size_t bytes_ = 0;
    // scratch
    __nv_bfloat16 * x_ = nullptr, * r_ = nullptr, * a_ = nullptr, * b_ = nullptr, * t_ = nullptr, * o_ = nullptr, * q_ = nullptr;
    __nv_bfloat16 * act_ = nullptr, * dyn_ = nullptr, * dynf_ = nullptr, * te_ = nullptr, * gate_ = nullptr;
    __half * xh_ = nullptr; size_t xh_cap_ = 0;
    __nv_bfloat16 * part_y_ = nullptr; size_t part_y_cap_ = 0;
    float * part_ = nullptr, * logits_ = nullptr, * vals_ = nullptr, * score_ = nullptr; void * topk_scratch_ = nullptr;
    size_t topk_scratch_bytes_ = 0;
    uint32_t * idx_ = nullptr, * tok_ = nullptr, * anchor_dev_ = nullptr, * tree_tok_ = nullptr;
    int * pos_ = nullptr, * tree_par_ = nullptr, * tree_dep_ = nullptr;
    HeadTopkFn head_topk_;
    __nv_bfloat16 * inj_g_ = nullptr, * inj_kv_ = nullptr; int inj_cap_ = 0;
    // batched multi-sequence scratch (grown on demand by draft_multi / inject_multi)
    int multi_cap_ = 0, mlogits_cap_ = 0;
    __nv_bfloat16 * mx_ = nullptr, * mr_ = nullptr, * ma_ = nullptr, * mb_ = nullptr, * mt_ = nullptr;
    __nv_bfloat16 * mo_ = nullptr, * mq_ = nullptr, * mact_ = nullptr, * mdyn_ = nullptr, * mdynf_ = nullptr;
    __nv_bfloat16 * mte_ = nullptr, * mte_masked_ = nullptr, * mgate_ = nullptr;
    float * mpart_ = nullptr, * mlogits_ = nullptr, * mvals_ = nullptr, * mvals_masked_ = nullptr, * mscore_ = nullptr;
    uint32_t * midx_ = nullptr, * midx_masked_ = nullptr, * mtok_ = nullptr, * manchor_dev_ = nullptr;
    int * mpos_ = nullptr, * moff_ = nullptr, * mn_ = nullptr;
    __nv_bfloat16 ** mkc_ = nullptr, ** mvc_ = nullptr;
    const __nv_bfloat16 ** mfeats_ = nullptr;
    void * mmeta_dev_ = nullptr, * mmeta_inj_dev_ = nullptr;
    void * mhost_inj_ = nullptr, * mhost_drf_ = nullptr;
    size_t mhost_inj_cap_ = 0, mhost_drf_cap_ = 0;
    cudaEvent_t inj_h2d_done_ = nullptr, drf_h2d_done_ = nullptr;
    __nv_bfloat16 * minj_feats_ = nullptr; int minj_cap_ = 0;
    std::unique_ptr<tqllm_cuda::Fp8Gemm> fp8_;
    __half * fp8_tmp_ = nullptr; size_t fp8_tmp_cap_ = 0;
    void * host_pin(void *& ptr, size_t & cap, size_t bytes);
    void ensure_multi(int seqs, bool need_logits);
};

}  // namespace tqllm
