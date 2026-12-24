#include "qwen4_metal_decode.hpp"
#include "gdn.hpp"
#include "contig_rc.hpp"
#include "attention_decode.hpp"
#include "attention_split.hpp"
#include "kv_capacity.hpp"
#include "mlx_qwen4_helpers.hpp"
#include "shape_constants.hpp"
#include "debug.hpp"

#include <mlx/allocator.h>
#include <mlx/backend/metal/device.h>
#include <mlx/primitives.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <chrono>
#include <string>
#include <unordered_map>

namespace mx = mlx::core;

namespace tqllm::mlx_backend {

namespace {
// TQLLM_DEBUG=q4d_skip:MASK drops dispatch classes to time them by difference (output is garbage, timing only):
// 1 NAX projections, 2 HC down/up mix, 4 HC norm/combine, 8 attention, 16 GDN step, 32 router/top-k/SwiGLU,
// 64 MoE gate+up, 128 MoE down+combine, 256 HC up mix (2 is then HC down only),
// NAX by use: 512 LM head, 1024 GDN qkvz, 2048 attention qkv, 4096 shared expert (1 is then attn o + GDN out).
inline void q4d_dispatch(mx::metal::CommandEncoder& enc, int cls, MTL::Size grid, MTL::Size group) {
    static const int skip = tqllm::debug_on("q4d_skip") ? tqllm::debug_int("q4d_skip") : 0;
    if (cls & skip) return;
    enc.dispatch_threadgroups(grid, group);
    // q4d_dup:MASK encodes the classes twice, serialised, to time their marginal cost (output garbage, timing only)
    static const int dup = tqllm::debug_on("q4d_dup") ? tqllm::debug_int("q4d_dup") : 0;
    if (cls & dup) { enc.barrier(); enc.dispatch_threadgroups(grid, group); }
}
}  // namespace
namespace {

struct Q4DArgs {
    int32_t M;
    int32_t K;
    int32_t N;
    int32_t H;
    int32_t HC;
    int32_t HC_LOW;
    int32_t GS;
    int32_t BLOCKS;
    int32_t SPLIT;
    int32_t MXFP4;
    int32_t TQ4;
    int32_t BITS;
    int32_t WMODE;
    int32_t OMODE;
    int32_t HAS_INJ;
    int32_t DF_SLOT;
    int32_t DF_COLS;
    int32_t HEADS;
    int32_t KVH;
    int32_t GQA;
    int32_t HD;
    int32_t ROT;
    int32_t KH;
    int32_t VH;
    int32_t DK;
    int32_t WIDTH;
    int32_t ZWIDTH;
    int32_t ZOFF;
    int32_t ABF;
    int32_t CAPTURE;
    int32_t TREE;
    int32_t PRE;
    int32_t L;
    int32_t CAP;
    int32_t CH;
    int32_t NCH;
    int32_t E;
    int32_t TOPK;
    int32_t HAS_SW;
    int32_t WRITE_NORM;
    float eps;
    float theta;
    float qscale;
    float attn_scale;
    int32_t XMODE;
    int32_t BOUND;
    int32_t C_OFF;
    int32_t pad[1];
};

static_assert(sizeof(Q4DArgs) % 16 == 0, "Q4DArgs must be 16-byte aligned");

struct Q4GdnReplayArgs { uint32_t count; uint32_t pad[3]; int32_t rows[32]; };
static_assert(sizeof(Q4GdnReplayArgs) % 16 == 0, "Q4GdnReplayArgs must be 16-byte aligned");
struct Q4GdnPendingIn {
    mx::array conv_rows{0.0f}, keys{0.0f}, decay{0.0f}, deltas{0.0f};
    Q4GdnReplayArgs args{};
};

#include "qwen4_metal_decode_kernels.hpp"
#include "qwen4_metal_decode_kernels2.hpp"
#include "qwen4_metal_decode_qsa.hpp"

inline Q4DArgs make_base_args(const Q4DecodeModelSpec& s, int m) {
    Q4DArgs a{};
    a.M = m;
    a.H = s.hidden;
    a.HC = s.hc;
    a.HC_LOW = s.hc_low;
    a.HEADS = s.heads;
    a.KVH = s.kvheads;
    a.GQA = s.kvheads > 0 ? (s.heads / s.kvheads) : 0;
    a.HD = s.hd;
    a.ROT = s.rot;
    a.KH = s.kh;
    a.VH = s.vh;
    a.DK = s.dk;
    a.WIDTH = (2 * s.kh + s.vh) * s.dk;
    a.ZWIDTH = s.vh * s.dv;
    a.ZOFF = a.WIDTH;
    a.E = s.experts;
    a.TOPK = s.topk;
    a.eps = s.eps;
    a.theta = s.theta;
    a.qscale = s.dk > 0 ? 1.0f / std::sqrt(float(s.dk)) : 1.0f;
    a.attn_scale = s.hd > 0 ? 1.0f / std::sqrt(float(s.hd)) : 1.0f;
    return a;
}

inline int q4d_host_chunk_beg(int c) {
    if (c <= 8) return c * 64;
    if (c <= 14) return 512 + (c - 8) * 256;
    if (c <= 38) return 2048 + (c - 14) * 512;
    return 14336 + (c - 38) * 1024;
}

inline int q4d_host_num_chunks(int L) {
    int c = 1;
    while (q4d_host_chunk_beg(c) < L) ++c;
    return c;
}

}  // namespace

struct Qwen4MetalDecodeRunner::Impl {
    Q4DecodeModelSpec spec;
    int max_n = 16;

    MTL::Library* lib = nullptr;
    const char* p_hc_norm = "k_q4d_hc_norm";
    const char* p_hc_down_inject4 = "k_q4d_hc_down_inject4";
    const char* p_hc_comb_down4 = "k_q4d_hc_comb_down4";
    const char* p_attn_exact_plan = "k_q4d_attn_exact_plan";
    const char* p_out_low = "k_q4d_out_low";
    const char* p_out_up_mix = "k_q4d_out_up_mix";
    const char* p_attn_exact = "k_q4d_attn_exact";
    const char* p_attn_exact_i8 = "k_q4d_attn_exact_i8";
    const char* p_attn_exact_scores = "k_q4d_attn_exact_scores";
    const char* p_attn_exact_merge = "k_q4d_attn_exact_merge";
    const char* p_hc_combine_norm = "k_q4d_hc_combine_norm";
    const char* p_hc_down_inject = "k_q4d_hc_down_inject";
    const char* p_hc_up_mix = "k_q4d_hc_up_mix";
    const char* p_hc_up_mix_u4 = "k_q4d_hc_up_mix_u4";
    const char* p_hc_di_part = "k_q4d_hc_di_part";
    const char* p_hc_di_red16 = "k_q4d_hc_di_red16";
    const char* p_hc_up_mix_nax = "k_q4d_hc_up_mix_nax";
    const char* p_nax_col = "k_q4d_nax_col";
    std::unordered_map<uint64_t, MTL::ComputePipelineState*> naxf_cache;  // k_q4d_nax_colf by specialisation
    std::unordered_map<uint64_t, MTL::ComputePipelineState*> naxm_cache;  // k_q4d_nax_m16 by specialisation

    // nax_col / nax_m16 specialised for (K, N, GS, SPLIT, format, XMODE, OMODE, RM), compiled once per shape
    MTL::ComputePipelineState* naxf_pipeline(const Q4DecodeMatRef& mat, int xmode, int omode, int rm, bool use_nax = false, bool h4 = false) {
        const int mf = mat.mxfp4 ? (mat.u8_scales ? (h4 ? 4 : 3) : (h4 ? 2 : 1)) : 0;
        int fc[9] = {mat.cols, mat.rows, mat.group, mat.split, mf, int(mat.tq4), xmode, omode, rm};
        uint64_t key = 1469598103934665603ull ^ uint64_t(use_nax ? 1 : 0);
        for (int v : fc) key = (key ^ uint64_t(uint32_t(v))) * 1099511628211ull;
        auto& cache = use_nax ? naxm_cache : naxf_cache;
        auto it = cache.find(key);
        if (it != cache.end()) return it->second;
        const char* kbase = use_nax ? "k_q4d_nax_m16" : "k_q4d_nax_colf";
        std::string hash = kbase;
        for (int v : fc) hash += "_" + std::to_string(v);
        mx::metal::MTLFCList fcl;
        for (int i = 0; i < 9; ++i) fcl.emplace_back(&fc[i], MTL::DataTypeInt, i);
        auto* ps = mx::metal::device(mx::Device::gpu).get_kernel(kbase, lib, hash, fcl);
        cache.emplace(key, ps);
        return ps;
    }
    const char* p_gdn_step = "k_q4d_gdn_step_fused";
    const char* p_attn_prep = "k_q4d_attn_prep_store";
    const char* p_attn_flash = "k_q4d_attn_flash";
    const char* p_attn_merge = "k_q4d_attn_flash_merge";
    const char* p_qsa_project = "k_q4d_qsa_project";
    const char* p_qsa_store = "k_q4d_qsa_store_keys_q";
    const char* p_qsa_blocks = "k_q4d_qsa_build_blocks";
    const char* p_qsa_scores = "k_q4d_qsa_scores";
    const char* p_qsa_select = "k_q4d_qsa_select";
    const char* p_qsa_partials = "k_q4d_qsa_partials";
    const char* p_router_proj = "k_q4d_router_proj";
    const char* p_moe_topk_sh = "k_q4d_moe_topk_sh";
    const char* p_swiglu = "k_q4d_swiglu";
    const char* p_moe_gu = "k_q4d_moe_nax_gu";
    const char* p_moe_gu2 = "k_q4d_moe_nax_gu2";
    const char* p_moe_gu3 = "k_q4d_moe_nax_gu3";
    const char* p_moe_dn = "k_q4d_moe_nax_down_combine";
    const char* p_moe_fgu = "k_q4d_moe_fgu";  // q4d_moe_fma: MoE on the FMA path (not bitwise)
    const char* p_moe_fdn = "k_q4d_moe_fdn";
    const char* p_moe_topk_group = "k_q4d_moe_topk_group";
    const char* p_moe_grouped_gu = "k_q4d_moe_grouped_gu";
    const char* p_moe_grouped_dn = "k_q4d_moe_grouped_dn";
    const char* p_moe_grouped_combine = "k_q4d_moe_grouped_combine";
    const char* p_copy_bf16 = "k_q4d_copy_bf16";
    int gdn_tg = 0;  // set from the GDN pipeline at first use
    std::unordered_map<uint64_t, MTL::ComputePipelineState*> pso_cache;
    static constexpr int kSpecFields = 35;
    // kernel NAME specialised on the dispatch's Q4DArgs (function constants 20..; M only when spec_m)
    MTL::ComputePipelineState* pso(const char* name, const Q4DArgs& a) {
        static const bool spec_m = tqllm::debug_on("q4d_spec_m");
        int v[kSpecFields] = {a.K, a.N, a.H, a.HC, a.HC_LOW, a.GS, a.BLOCKS, a.SPLIT, a.MXFP4, a.TQ4, a.BITS, a.WMODE, a.OMODE, a.HAS_INJ, a.DF_COLS, a.HEADS, a.KVH, a.GQA, a.HD, a.ROT, a.KH, a.VH, a.DK, a.WIDTH, a.ZWIDTH, a.ZOFF, a.ABF, a.CAPTURE, a.TREE, a.E, a.TOPK, a.HAS_SW, a.WRITE_NORM, a.XMODE, a.M};
        const int nf = spec_m ? kSpecFields : kSpecFields - 1;
        uint64_t key = 1469598103934665603ull ^ uint64_t(reinterpret_cast<uintptr_t>(name));
        for (int i = 0; i < nf; ++i) key = (key ^ uint64_t(uint32_t(v[i]))) * 1099511628211ull;
        auto it = pso_cache.find(key);
        if (it != pso_cache.end()) return it->second;
        std::string hash = name;
        mx::metal::MTLFCList fcl;
        for (int i = 0; i < nf; ++i) {
            hash += "_" + std::to_string(v[i]);
            fcl.emplace_back(&v[i], MTL::DataTypeInt, 20 + i);
        }
        auto* ps = mx::metal::device(mx::Device::gpu).get_kernel(name, lib, hash, fcl);
        pso_cache.emplace(key, ps);
        return ps;
    }

    // Pre-allocated persistent scratch buffers (allocated once in prepare_state_buffers)
    bool scratch_ready = false;
    mx::array res_ping{0.0f};
    mx::array res_pong{0.0f};  // fused combine + HC down: the combine writes the other buffer than it reads
    mx::array inj_buf2{0.0f};  // FFN-mix inject (the attention mix uses inj_buf)
    mx::array norm_buf{0.0f};
    mx::array norm_half{0.0f};
    mx::array low_buf{0.0f};
    mx::array hc_part_buf{0.0f};
    mx::array inj_buf{0.0f};
    mx::array blk_in{0.0f};
    mx::array blk_in32{0.0f};
    mx::array exact_plan{0.0f};  // exact attention: per-row plan [16, 82] int32 and tail scores [KVH, 16 * GQA, 80]
    mx::array exact_ts{0.0f};
    mx::array low16{0.0f};  // the output mix's F16 low rows  // the HC mix output in F32: the MLX path feeds F32 attn_in / ffn_in to its projections
    mx::array qkvz_buf{0.0f};
    mx::array all_buf{0.0f};
    mx::array q_prep{0.0f};
    mx::array attn_po{0.0f};
    mx::array attn_pm{0.0f};
    mx::array attn_pl{0.0f};
    mx::array attn_bits_dummy{0.0f};
    mx::array qsa_proj{0.0f};
    mx::array qsa_q{0.0f};
    mx::array qsa_sc{0.0f};
    mx::array qsa_sel{0.0f};
    mx::array gated_buf{0.0f};
    mx::array blk_out{0.0f};
    mx::array router_logits{0.0f};
    mx::array ids_buf{0.0f};
    mx::array wts_buf{0.0f};
    mx::array sw_buf{0.0f};
    mx::array sh_gu_buf{0.0f};
    mx::array sh_act_buf{0.0f};
    mx::array sh_out_buf{0.0f};
    mx::array moe_act_buf{0.0f};
    mx::array moe_ue{0.0f};
    mx::array moe_uc{0.0f};
    mx::array moe_up{0.0f};
    mx::array moe_nu{0.0f};
    mx::array moe_dn_buf{0.0f};
    mx::array causal_par{0.0f};
    mx::array causal_depth{0.0f};
    mx::array dummy_u16{0.0f};
    mx::array dummy_f32{0.0f};
    mx::array dummy_u16_df{0.0f};
    mx::array dummy_tape_f32{0.0f};

    std::vector<int> dflash_slot_for_layer;
    std::vector<int> gdn_idx_for_layer;
    int num_gdn = 0;

    explicit Impl(Q4DecodeModelSpec s) : spec(std::move(s)) {
        dflash_slot_for_layer.assign(size_t(spec.layers), -1);
        for (size_t i = 0; i < spec.dflash_layers.size(); ++i) {
            int l = spec.dflash_layers[i];
            if (l >= 0 && l < spec.layers) dflash_slot_for_layer[size_t(l)] = int(i);
        }
        gdn_idx_for_layer.assign(size_t(spec.layers), -1);
        for (int l = 0; l < spec.layers; ++l) {
            if (!spec.layer_specs[size_t(l)].full_attn) gdn_idx_for_layer[size_t(l)] = num_gdn++;
        }
        auto& d = mx::metal::device(mx::Device::gpu);
        lib = d.get_library("tqllm_q4d_v3", []() -> std::string {
            return std::string(kQ4DecodeMetalBody) + kQ4DecodeMetalBody2 + kQ4DecodeMetalQsaKernels;
        });
    }

    void ensure_scratch(int max_ctx_hint) {
        if (scratch_ready) return;
        const int M = max_n;
        const int H = spec.hidden;
        const int HC = spec.hc;
        const int width = (2 * spec.kh + spec.vh) * spec.dk;
        const int zwidth = spec.vh * spec.dv;
        const int qdim = spec.heads * 2 * spec.hd;
        const int kdim = spec.kvheads * spec.hd;
        const int all_cols = qdim + 2 * kdim;
        const int gqa = spec.kvheads > 0 ? (spec.heads / spec.kvheads) : 8;
        const int max_nch = std::max(16, q4d_host_num_chunks(std::max(1024, max_ctx_hint)));
        const int max_nb = std::max(1024, max_ctx_hint / 4);

        res_ping = mx::zeros({M, HC, H}, mx::float32);
        res_pong = mx::zeros({M, HC, H}, mx::float32);
        inj_buf2 = mx::zeros({M, HC}, mx::float32);
        norm_buf = mx::zeros({M, HC, H}, mx::float32);
        norm_half = mx::zeros({M, HC, H}, mx::float16);
        low_buf = mx::zeros({M, spec.hc_low}, mx::float32);
        hc_part_buf = mx::zeros({8, M, 544}, mx::float32);
        inj_buf = mx::zeros({M, HC}, mx::float32);
        blk_in = mx::zeros({M, std::max(H, spec.kvheads * gqa * spec.hd)}, mx::float16);
        blk_in32 = mx::zeros({M, H}, mx::float32);
        exact_plan = mx::zeros({16, 82}, mx::int32);
        low16 = mx::zeros({M, spec.hc_low}, mx::float16);
        exact_ts = mx::zeros({std::max(1, spec.kvheads), 16 * gqa, 80}, mx::float32);
        qkvz_buf = mx::zeros({M, std::max(1, width + zwidth)}, mx::float32);
        all_buf = mx::zeros({M, std::max(1, all_cols)}, mx::float16);
        q_prep = mx::zeros({std::max(1, spec.kvheads), std::max(1, gqa), 16, spec.hd}, mx::bfloat16);
        attn_po = mx::zeros({std::max(1, spec.kvheads), max_nch, gqa * 16, spec.hd}, mx::float32);
        attn_pm = mx::zeros({std::max(1, spec.kvheads), max_nch, gqa * 16}, mx::float32);
        attn_pl = mx::zeros({std::max(1, spec.kvheads), max_nch, gqa * 16}, mx::float32);
        attn_bits_dummy = mx::zeros({16}, mx::uint32);
        qsa_proj = mx::zeros({8, M, 640}, mx::float32);
        qsa_q = mx::zeros({4, 2, 16, 128}, mx::float16);
        qsa_sc = mx::zeros({16, max_nb}, mx::float32);
        qsa_sel = mx::zeros({16, 512}, mx::int32);
        gated_buf = mx::zeros({M, std::max(1, spec.heads * spec.hd)}, mx::float16);
        blk_out = mx::zeros({M, H}, mx::float32);
        router_logits = mx::zeros({M, spec.experts + 1}, mx::float32);
        ids_buf = mx::zeros({M, spec.topk}, mx::uint32);
        wts_buf = mx::zeros({M, spec.topk}, mx::float32);
        sw_buf = mx::zeros({M}, mx::float32);
        sh_gu_buf = mx::zeros({M, 2 * spec.ff_sh}, mx::float16);
        sh_act_buf = mx::zeros({M, spec.ff_sh}, mx::float16);
        sh_out_buf = mx::zeros({M, H}, mx::float32);
        moe_act_buf = mx::zeros({M, spec.topk, spec.ff_exp}, mx::float16);
        moe_ue = mx::zeros({M * spec.topk}, mx::uint32);
        moe_uc = mx::zeros({M * spec.topk}, mx::uint32);
        moe_up = mx::zeros({M * spec.topk, 16}, mx::uint32);
        moe_nu = mx::zeros({1}, mx::uint32);
        moe_dn_buf = mx::zeros({M * spec.topk, H}, mx::float32);

        std::vector<int32_t> cp(size_t(M), -1), cd(size_t(M), 0);
        for (int t = 0; t < M; ++t) {
            if (t > 0) cp[size_t(t)] = t - 1;
            cd[size_t(t)] = t;
        }
        causal_par = mx::array(cp.data(), {M}, mx::int32);
        causal_depth = mx::array(cd.data(), {M}, mx::int32);

        dummy_u16 = mx::zeros({4}, mx::uint16);
        dummy_f32 = mx::zeros({4}, mx::float32);
        dummy_u16_df = mx::zeros({4}, mx::uint16);
        dummy_tape_f32 = mx::zeros({M * std::max(1, spec.vh) * spec.dk}, mx::float32);

        mx::eval({res_ping, res_pong, inj_buf2, norm_buf, norm_half, low_buf, hc_part_buf, inj_buf, blk_in, blk_in32, exact_plan, exact_ts, low16, qkvz_buf, all_buf, q_prep,
                  attn_po, attn_pm, attn_pl, attn_bits_dummy, qsa_proj, qsa_q, qsa_sc, qsa_sel, gated_buf, blk_out,
                  router_logits, ids_buf, wts_buf, sw_buf, sh_gu_buf, sh_act_buf,
                  sh_out_buf, moe_act_buf, moe_ue, moe_uc, moe_up, moe_nu, moe_dn_buf, causal_par, causal_depth, dummy_u16, dummy_f32,
                  dummy_u16_df, dummy_tape_f32});
        scratch_ready = true;
    }

    void grow_attn_chunks(int need_nch) {
        if (attn_pm.shape(1) >= need_nch) return;
        const int next_nch = std::max(need_nch, attn_pm.shape(1) * 2);
        const int gqa = spec.kvheads > 0 ? (spec.heads / spec.kvheads) : 8;
        attn_po = mx::zeros({std::max(1, spec.kvheads), next_nch, gqa * 16, spec.hd}, mx::float32);
        attn_pm = mx::zeros({std::max(1, spec.kvheads), next_nch, gqa * 16}, mx::float32);
        attn_pl = mx::zeros({std::max(1, spec.kvheads), next_nch, gqa * 16}, mx::float32);
        mx::eval({attn_po, attn_pm, attn_pl});
    }

    void grow_qsa_sc(int need_nb) {
        if (qsa_sc.shape(1) >= need_nb) return;
        const int next_nb = std::max(need_nb, qsa_sc.shape(1) * 2);
        qsa_sc = mx::zeros({16, next_nb}, mx::float32);
        mx::eval(qsa_sc);
    }
};

class Q4DecodePrimitive final : public mx::Primitive {
public:
    Q4DecodePrimitive(
        mx::Stream stream,
        std::shared_ptr<Qwen4MetalDecodeRunner::Impl> runner,
        int m,
        int kv_len_before,
        int start_layer,
        int end_layer,
        bool has_df_in,
        bool has_tree,
        bool gdn_is_chain,
        bool capture_df,
        bool capture_prefix,
        bool exact,
        bool kv_int8,
        bool reuse_norm,
        bool head_outside,
        int qsa_from,
        std::vector<mx::array*> k_ptrs,
        std::vector<mx::array*> v_ptrs,
        std::vector<mx::array*> qsa_idx_ptrs,
        std::vector<mx::array*> qsa_blk_ptrs,
        std::vector<int> qsa_made,
        std::vector<int> qsa_want,
        std::vector<uint8_t> qsa_sparse,
        std::vector<mx::array> conv_in_arrs,
        std::vector<mx::array> state_in_arrs,
        std::vector<Q4GdnPendingIn> pending_in)
        : mx::Primitive(stream),
          runner_(std::move(runner)), m_(m), kv_len_before_(kv_len_before), start_layer_(start_layer), end_layer_(end_layer),
          has_df_in_(has_df_in), has_tree_(has_tree), gdn_is_chain_(gdn_is_chain), capture_df_(capture_df), capture_prefix_(capture_prefix),
          exact_(exact), kv_int8_(kv_int8), reuse_norm_(reuse_norm), head_outside_(head_outside), qsa_from_(qsa_from),
          k_ptrs_(std::move(k_ptrs)), v_ptrs_(std::move(v_ptrs)), qsa_idx_ptrs_(std::move(qsa_idx_ptrs)),
          qsa_blk_ptrs_(std::move(qsa_blk_ptrs)), qsa_made_(std::move(qsa_made)), qsa_want_(std::move(qsa_want)),
          qsa_sparse_(std::move(qsa_sparse)), conv_in_arrs_(std::move(conv_in_arrs)),
          state_in_arrs_(std::move(state_in_arrs)), pending_in_(std::move(pending_in)) {}

    const char* name() const override { return "Q4MetalDecode"; }

    void eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&) override {
        throw std::runtime_error("Q4MetalDecode: GPU only");
    }

    void eval_gpu(const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs) override {
        auto& enc = mx::metal::get_command_encoder(stream());
        // q4d_nobar (probe): no barriers between this primitive's dispatches (garbage output, timing only)
        static const bool nobar = tqllm::debug_on("q4d_nobar");
        std::optional<mx::metal::CommandEncoder::ConcurrentContext> nobar_cc;
        if (nobar) nobar_cc.emplace(enc);
        auto& r = *runner_;
        const auto& sp = r.spec;

        for (auto& out : outputs) {
            out.set_data(mx::allocator::malloc(out.nbytes()));
        }

        // Inputs layout:
        // [0]: res_in [M, HC, H] F32
        // [1]: tree_parents (or causal_par) [M] int32
        // [2]: tree_visible bitmask [16] uint32
        // [3]: tree_depth (or causal_depth) [M] int32
        const mx::array& res0 = inputs[0];
        const mx::array& tree_par = inputs[1];
        const mx::array& tree_vis = inputs[2];
        const mx::array& tree_dep = inputs[3];

        const int L = kv_len_before_ + m_;
        const int attn_ch = 0;
        const int attn_nch = q4d_host_num_chunks(L);
        // exact attention: decode_attention_exact's chunk sizes (one launch per size, partials side by side)
        auto exact_chunk = [](int t) { int ch = 1024; while (ch * 32 < t) ch *= 2; return ch; };
        const int ex_deep = kv_len_before_ + m_ - 1 - 15, ex_bound = ex_deep > 0 ? ex_deep / 64 * 64 : 0;
        const int ex_shal = kv_len_before_ - 15, ex_low = ex_shal > 0 ? ex_shal / 64 * 64 : 0;
        std::vector<int> ex_sizes{exact_chunk(ex_low)};
        if (exact_chunk(ex_bound) != ex_sizes[0]) ex_sizes.push_back(exact_chunk(ex_bound));
        int ex_nch = 0;
        for (int ch : ex_sizes) ex_nch += std::max(1, (ex_bound + ch - 1) / ch);
        r.grow_attn_chunks((exact_ || kv_int8_) ? std::max(attn_nch, ex_nch) : attn_nch);
        bool ex_plan_done = false;
        // every kernel runs specialised on its Q4DArgs: kname selects the kernel, set_args binds the pipeline + args
        const char* kname = nullptr;
        auto set_args = [&](const Q4DArgs& a, int idx) {
            enc.set_compute_pipeline_state(r.pso(kname, a));
            enc.set_bytes(a, idx);
        };

        auto enc_nax = [&](const Q4DecodeMatRef& mat_in, mx::array& x, mx::array& y, int omode, int cls = 1, int xmode = -1) {
            // q4d_nax_split:N (opt-in, not bitwise): split-K N instead of nax_affine_splits' for the q4d_nax_split_cls
            // classes (default GDN qkvz + attention qkv); fixed per matrix, independent of the row count. N 8: -0.1
            // ms/step, 64-step TF KL 0.006 vs the MLX path (gate 0.0005), so off by default
            static const int nsplit = tqllm::debug_on("q4d_nax_split") ? tqllm::debug_int("q4d_nax_split") : 0;
            static const int ncls = tqllm::debug_on("q4d_nax_split_cls") ? tqllm::debug_int("q4d_nax_split_cls") : (1024 | 2048);
            const bool resplit = nsplit > 0 && nsplit <= 16 && (cls & ncls) && mat_in.cols % (nsplit * mat_in.group) == 0;
            Q4DecodeMatRef mat_s;
            if (resplit) { mat_s = mat_in; mat_s.split = nsplit; }
            const Q4DecodeMatRef& mat = resplit ? mat_s : mat_in;
            Q4DArgs a = make_base_args(sp, m_);
            a.K = mat.cols;
            a.N = mat.rows;
            a.GS = mat.group;
            a.BLOCKS = mat.rows / 32;
            a.SPLIT = mat.split;
            a.MXFP4 = int(mat.mxfp4);
            a.TQ4 = int(mat.tq4);
            a.OMODE = omode;
            a.XMODE = xmode >= 0 ? xmode : (x.dtype() == mx::float16 ? 1 : (x.dtype() == mx::bfloat16 ? 2 : 0));
            // 2..16 rows: NAX matmul2d(16, 32, 16) reads each weight matrix ONCE for all rows (vs FMA colf ceil(M/4)x).
            const int bpt = a.SPLIT >= 4 ? 1 : 4 / a.SPLIT;
            static const bool nax_old = tqllm::debug_on("q4d_nax_old");
            const bool use_m16 = !nax_old && m_ >= 2 && m_ <= 16 && mat.rows % 32 == 0 &&
                                 mat.cols % (mat.split * mat.group) == 0 && mat.group % 16 == 0;
            if (use_m16) {
                const int mr = m_ <= 8 ? 8 : 16;
                enc.set_compute_pipeline_state(r.naxf_pipeline(mat, a.XMODE, omode, mr, true, mat.half_scale));
                enc.set_input_array(mat.words, 0);
                enc.set_input_array(mat.scales, 1);
                enc.set_input_array(mat.biases, 2);
                enc.set_input_array(x, 3);
                enc.set_output_array(y, 4);
                enc.set_bytes(a, 5);
                const size_t part_floats = a.SPLIT > 1 ? size_t(bpt * (a.SPLIT - 1) * 32 * mr) : 1u;
                enc.set_threadgroup_memory_length(part_floats * sizeof(float), 0);
                q4d_dispatch(enc, cls, MTL::Size((a.BLOCKS + bpt - 1) / bpt, 1, 1),
                             MTL::Size(32 * bpt * a.SPLIT, 1, 1));
                return;
            }
            const int rm = m_ == 1 ? 1 : 4;
            const bool spec = (!nax_old || a.XMODE == 3) && mat.rows % 32 == 0 && mat.cols % (mat.split * mat.group) == 0;
            enc.set_compute_pipeline_state(spec ? r.naxf_pipeline(mat, a.XMODE, omode, rm, false) : r.pso(r.p_nax_col, a));
            enc.set_input_array(mat.words, 0);
            enc.set_input_array(mat.scales, 1);
            enc.set_input_array(mat.biases, 2);
            enc.set_input_array(x, 3);
            enc.set_output_array(y, 4);
            enc.set_bytes(a, 5);
            if (spec) enc.set_threadgroup_memory_length(size_t(std::max(1, bpt * a.SPLIT * rm * 32)) * sizeof(float), 0);
            q4d_dispatch(enc, cls, MTL::Size((a.BLOCKS + bpt - 1) / bpt, (m_ + rm - 1) / rm, 1),
                         MTL::Size(32 * bpt * a.SPLIT, 1, 1));
        };

        // comb (optional): the combine + norm before this mix, fused into the HC down when it is the 4-bit kernel
        struct CombIn { const mx::array* res_in; mx::array* blk; int blk_mode; mx::array* inj_prev; const mx::array* gamma; mx::array* res_out; };
        auto enc_comb_norm = [&](const mx::array& res_in, mx::array& blk, int blk_mode, mx::array& inj,
                                 const mx::array& gamma, mx::array& res_out, mx::array& norm_out,
                                 bool write_norm) {
            Q4DArgs a = make_base_args(sp, m_);
            a.WMODE = blk_mode;
            a.WRITE_NORM = int(write_norm);
            kname = r.p_hc_combine_norm;
            enc.set_input_array(res_in, 0);
            enc.set_input_array(blk, 1);
            enc.set_input_array(inj, 2);
            enc.set_input_array(gamma, 3);
            enc.set_output_array(res_out, 4);
            enc.set_output_array(norm_out, 5);
            set_args(a, 6);
            enc.set_output_array(r.norm_half, 7);
            q4d_dispatch(enc, 4, MTL::Size(m_ * sp.hc, 1, 1), MTL::Size(64, 1, 1));  // one (token, stream) per TG
        };

        auto enc_hc_mix = [&](mx::array& res_cur, mx::array& norm_cur, const Q4DecodeMatRef& di,
                              const Q4DecodeMatRef& up, mx::array& inj_dst, mx::array& out_dst,
                              bool has_inj, int df_slot, mx::array& df_out, const CombIn* comb = nullptr,
                              const Q4DecodeMatRef* di_nax = nullptr, const Q4DecodeMatRef* up_nax = nullptr) {
            // 2..16 rows: NAX grid split-K hc_down_inject + NAX hc_up_mix_dual (reads weights ONCE on matrix unit
            // across all 20 cores, vs scalar FMA hc_comb_down4 reading weights M times).
            if (m_ >= 2 && has_inj && di_nax && up_nax && di_nax->is_nax && up_nax->is_nax &&
                di_nax->rows <= 544 && di_nax->rows % 32 == 0 && sp.hc == 4 && sp.hc_low % 32 == 0 &&
                m_ * sp.hc_low <= 4096) {
                const int blocks = di_nax->rows / 32;
                const int groups = di_nax->cols / di_nax->group;
                const int tsplit = (groups % 4 == 0) ? 4 : 2;
                int gsplit = 1;
                while (gsplit < 8 && blocks * gsplit < 64 && groups % (gsplit * 2 * tsplit) == 0) gsplit *= 2;
                if (gsplit > 1) {
                    auto hc_mf = [&](const Q4DecodeMatRef* m) {
                        if (!m->mxfp4) return 0;
                        return m->u8_scales ? (m->half_scale ? 4 : 3) : (m->half_scale ? 2 : 1);
                    };
                    if (comb) enc_comb_norm(*comb->res_in, *comb->blk, comb->blk_mode, *comb->inj_prev, *comb->gamma, *comb->res_out, norm_cur, true);
                    Q4DArgs ap = make_base_args(sp, m_);
                    ap.K = di_nax->cols; ap.N = di_nax->rows; ap.GS = di_nax->group;
                    ap.SPLIT = tsplit; ap.OMODE = gsplit; ap.WMODE = m_ <= 8 ? 8 : 16;
                    ap.MXFP4 = hc_mf(di_nax); ap.TQ4 = int(di_nax->tq4);
                    kname = r.p_hc_di_part;
                    enc.set_input_array(di_nax->words, 0); enc.set_input_array(di_nax->scales, 1); enc.set_input_array(di_nax->biases, 2);
                    enc.set_input_array(r.norm_half, 3); enc.set_output_array(r.hc_part_buf, 4); set_args(ap, 5);
                    q4d_dispatch(enc, 2, MTL::Size(blocks, gsplit, 1), MTL::Size(32 * tsplit, 1, 1));

                    Q4DArgs au = make_base_args(sp, m_);
                    au.N = di_nax->rows; au.OMODE = gsplit; au.WMODE = m_ <= 8 ? 8 : 16;
                    au.GS = up_nax->group; au.MXFP4 = hc_mf(up_nax); au.TQ4 = int(up_nax->tq4);
                    au.DF_SLOT = df_slot; au.DF_COLS = df_slot >= 0 ? int(sp.dflash_layers.size()) * sp.hidden : 0;
                    kname = r.p_hc_di_red16;
                    enc.set_input_array(r.hc_part_buf, 0); enc.set_output_array(r.low16, 1); enc.set_output_array(inj_dst, 2);
                    set_args(au, 3);
                    q4d_dispatch(enc, 2, MTL::Size((sp.hc_low + sp.hc + 31) / 32, m_, 1), MTL::Size(32, 1, 1));

                    kname = r.p_hc_up_mix_nax;
                    enc.set_input_array(up_nax->words, 0); enc.set_input_array(up_nax->scales, 1); enc.set_input_array(up_nax->biases, 2);
                    enc.set_input_array(norm_cur, 3); enc.set_input_array(r.low16, 4);
                    enc.set_output_array(r.blk_in32, 5); enc.set_output_array(out_dst, 6);
                    if (df_slot >= 0) enc.set_output_array(df_out, 7); else enc.set_input_array(r.dummy_u16_df, 7);
                    set_args(au, 8);
                    q4d_dispatch(enc, 256, MTL::Size(sp.hidden / 32, 1, 1), MTL::Size(32 * sp.hc, 1, 1));
                    return;
                }
            }
            Q4DArgs a = make_base_args(sp, m_);
            a.K = sp.hc * sp.hidden;
            a.GS = di.group;
            a.MXFP4 = int(di.mxfp4);
            a.BITS = di.bits;
            a.WMODE = di.wmode;
            a.HAS_INJ = int(has_inj);
            const int out_o = sp.hc_low + (has_inj ? sp.hc : 0);
            const bool down4 = di.bits == 4 && has_inj;  // the layer mixes: port of qwen4_hc_down_inject
            if (comb && down4) {  // k_q4d_hc_comb_down4: combine + norm (-> res_out, norm_cur) and down + inject
                a.WMODE = comb->blk_mode;
                kname = r.p_hc_comb_down4;
                enc.set_input_array(*comb->res_in, 0);
                enc.set_input_array(*comb->blk, 1);
                enc.set_input_array(*comb->inj_prev, 2);
                enc.set_input_array(*comb->gamma, 3);
                enc.set_input_array(di.words, 4);
                enc.set_input_array(di.scales, 5);
                enc.set_input_array(di.biases, 6);
                enc.set_output_array(r.low_buf, 7);
                enc.set_output_array(inj_dst, 8);
                enc.set_output_array(*comb->res_out, 9);
                enc.set_output_array(norm_cur, 10);
                set_args(a, 11);
            } else {
            kname = down4 ? r.p_hc_down_inject4 : r.p_hc_down_inject;
            enc.set_input_array(norm_cur, 0);
            enc.set_input_array(di.words, 1);
            enc.set_input_array(di.bits == 0 ? r.dummy_u16 : di.scales, 2);
            enc.set_input_array(di.bits == 0 ? r.dummy_u16 : di.biases, 3);
            enc.set_output_array(r.low_buf, 4);
            enc.set_output_array(inj_dst, 5);
            set_args(a, 6);
            }
            if (down4) q4d_dispatch(enc, 2, MTL::Size((out_o + 3) / 4, m_, 1), MTL::Size(256, 1, 1));
            else q4d_dispatch(enc, 2, MTL::Size((out_o + 1) / 2, 1, 1), MTL::Size(256, 1, 1));

            Q4DArgs b = make_base_args(sp, m_);
            b.GS = up.group;
            b.MXFP4 = int(up.mxfp4);
            b.BITS = up.bits;
            b.WMODE = up.wmode;
            b.OMODE = has_inj ? 3 : 1;  // layer mixes: F32 blk_in32 + F16 copy; output mix: F16
            b.DF_SLOT = df_slot;
            b.DF_COLS = df_slot >= 0 ? int(sp.dflash_layers.size()) * sp.hidden : 0;
            const bool up_u4 = up.bits == 4 && sp.hc_low % 32 == 0 && m_ * sp.hc_low <= 4096;
            kname = up_u4 ? r.p_hc_up_mix_u4 : r.p_hc_up_mix;
            enc.set_input_array(norm_cur, 0);
            enc.set_input_array(r.low_buf, 1);
            enc.set_input_array(up.words, 2);
            enc.set_input_array(up.bits == 0 ? r.dummy_u16 : up.scales, 3);
            enc.set_input_array(up.bits == 0 ? r.dummy_u16 : up.biases, 4);
            if (has_inj) {
                enc.set_output_array(r.blk_in32, 5);
                enc.set_output_array(out_dst, 8);
            } else {
                enc.set_output_array(out_dst, 5);
                enc.set_input_array(r.dummy_u16, 8);
            }
            if (df_slot >= 0) enc.set_output_array(df_out, 6);
            else enc.set_input_array(r.dummy_u16_df, 6);
            set_args(b, 7);
            const int h4 = sp.hidden / 4;
            if (up_u4) q4d_dispatch(enc, 256, MTL::Size((sp.hidden + 31) / 32, 1, 1), MTL::Size(256, 1, 1));
            else q4d_dispatch(enc, 256, MTL::Size((h4 + 63) / 64, (m_ + 7) / 8, 1), MTL::Size(64, 1, 1));
            (void)res_cur;
        };

        const bool final_slice = (end_layer_ == sp.layers) && !head_outside_;
        const int df_out_idx = capture_df_ ? 1 : -1;
        const int gdn_out_base = capture_df_ ? 2 : 1;
        const int gdn_stride = capture_prefix_ ? 6 : 2;
        mx::array& df_out_arr = df_out_idx >= 0 ? outputs[size_t(df_out_idx)] : r.dummy_u16_df;

        if (capture_df_ && has_df_in_ && !sp.dflash_layers.empty()) {
            Q4DArgs ac = make_base_args(sp, m_);
            ac.DF_COLS = int(sp.dflash_layers.size()) * sp.hidden;
            const int n4 = (m_ * ac.DF_COLS) / 4;
            kname = r.p_copy_bf16;
            enc.set_input_array(inputs[4], 0);
            enc.set_output_array(df_out_arr, 1);
            set_args(ac, 2);
            q4d_dispatch(enc, 0, MTL::Size((n4 + 255) / 256, 1, 1), MTL::Size(256, 1, 1));
        }

        // Initial HC RMSNorm on inputs[0] -> norm_buf
        if (start_layer_ < end_layer_ && !reuse_norm_) {
            Q4DArgs a = make_base_args(sp, m_);
            kname = r.p_hc_norm;
            enc.set_input_array(res0, 0);
            enc.set_input_array(sp.layer_specs[size_t(start_layer_)].hc_attn_norm, 1);
            enc.set_output_array(r.norm_buf, 2);
            set_args(a, 3);
            enc.set_output_array(r.norm_half, 4);
            q4d_dispatch(enc, 4, MTL::Size(m_ * sp.hc, 1, 1), MTL::Size(256, 1, 1));
        }

        int cur_gdn = 0;
        // Combine + norm fused into the following 4-bit HC down (default; q4d_hc_unfused or q4d_dump: separate). The
        // residual then alternates res_ping / res_pong (a fused combine cannot run in place); the attention mix's
        // inject is inj_buf, the FFN mix's inj_buf2.
        static const bool hc_unfused = tqllm::debug_on("q4d_hc_unfused") || tqllm::debug_on("q4d_dump");
        mx::array res_now = res0;
        auto res_other = [&](const mx::array& x) -> mx::array& {
            return x.buffer().ptr() == r.res_ping.buffer().ptr() ? r.res_pong : r.res_ping;
        };
        auto res_scratch = [&](const mx::array& x) -> mx::array& {  // in-place target for an unfused combine
            return x.buffer().ptr() == r.res_pong.buffer().ptr() ? r.res_pong : r.res_ping;
        };
        bool attn_mix_done = false;
        for (int l = start_layer_; l < end_layer_; ++l) {
            const auto& lw = sp.layer_specs[size_t(l)];
            mx::array res_cur = res_now;
            const int df_slot = capture_df_ ? r.dflash_slot_for_layer[size_t(l)] : -1;

            // 1. Pre-attn HC mix -> blk_in [M, H] F16 (already encoded with the previous layer's combine if fused)
            if (!attn_mix_done)
                enc_hc_mix(res_cur, r.norm_buf, lw.hc_attn_di, lw.hc_attn_up, r.inj_buf,
                           r.blk_in, true, df_slot, df_out_arr, nullptr, &lw.hc_attn_di_nax, &lw.hc_attn_up_nax);
            attn_mix_done = false;

            // 2. Attention or GDN -> blk_out [M, H] F32
            if (lw.full_attn) {
                mx::array* kb = k_ptrs_[size_t(l)];
                mx::array* vb = v_ptrs_[size_t(l)];
                const bool do_qsa = lw.has_qsa && qsa_idx_ptrs_[size_t(l)] != nullptr;
                const bool use_sp = do_qsa && qsa_sparse_[size_t(l)] != 0;
                // Stage 1: attn_qkv (FP16 blk_in) || qsa_project (disjoint outputs).
                enc_nax(lw.attn_qkv, r.blk_in, r.all_buf, 1, 2048);
                if (do_qsa) {
                    Q4DArgs qp = make_base_args(sp, m_);
                    qp.K = use_sp ? 0 : 512; qp.N = use_sp ? 640 : 128;
                    kname = r.p_qsa_project;
                    enc.set_input_array(r.blk_in, 0); enc.set_input_array(lw.qsa_w, 1); enc.set_output_array(r.qsa_proj, 2);
                    set_args(qp, 3);
                    q4d_dispatch(enc, 8, MTL::Size(1, (qp.N + 127) / 128, 8), MTL::Size(128, 1, 1));
                }
                // Stage 2: attn_prep || qsa_store (disjoint outputs).
                Q4DArgs ap = make_base_args(sp, m_);
                ap.PRE = kv_len_before_; ap.L = L; ap.CAP = kb->shape(2); ap.TREE = int(has_tree_); ap.BITS = kv_int8_ ? 8 : 0;
                kname = r.p_attn_prep;
                enc.set_input_array(r.all_buf, 0); enc.set_input_array(lw.attn_q_norm, 1); enc.set_input_array(lw.attn_k_norm, 2);
                enc.set_input_array(tree_dep, 3); enc.set_output_array(r.q_prep, 4); enc.set_output_array(*kb, 5); enc.set_output_array(*vb, 6);
                set_args(ap, 7);
                q4d_dispatch(enc, 8, MTL::Size(sp.heads + 2 * sp.kvheads, 16, 1), MTL::Size(sp.hd, 1, 1));
                if (do_qsa) {
                    const int qmade = qsa_made_[size_t(l)], qwant = qsa_want_[size_t(l)];
                    Q4DArgs qp = make_base_args(sp, m_);
                    qp.K = use_sp ? 0 : 512; qp.N = use_sp ? 640 : 128; qp.PRE = kv_len_before_; qp.HAS_INJ = int(use_sp); qp.TREE = int(has_tree_);
                    kname = r.p_qsa_store;
                    enc.set_input_array(r.qsa_proj, 0); enc.set_input_array(lw.qsa_q_norm, 1); enc.set_input_array(tree_dep, 2);
                    enc.set_output_array(*qsa_idx_ptrs_[size_t(l)], 3);
                    if (use_sp) enc.set_output_array(r.qsa_q, 4); else enc.set_input_array(r.dummy_u16, 4);
                    set_args(qp, 5);
                    q4d_dispatch(enc, 8, MTL::Size(1, m_ * (use_sp ? 5 : 1), 1), MTL::Size(128, 1, 1));
                    if (qwant > qmade && qsa_blk_ptrs_[size_t(l)] != nullptr) {
                        Q4DArgs qb = make_base_args(sp, m_); qb.C_OFF = qmade;
                        kname = r.p_qsa_blocks;
                        enc.set_input_array(*qsa_idx_ptrs_[size_t(l)], 0); enc.set_input_array(lw.qsa_block_norm, 1); enc.set_output_array(*qsa_blk_ptrs_[size_t(l)], 2);
                        set_args(qb, 3);
                        q4d_dispatch(enc, 8, MTL::Size(1, qwant - qmade, 1), MTL::Size(128, 1, 1));
                    }
                }
                const bool qsa_sp = use_sp && qsa_blk_ptrs_[size_t(l)] != nullptr;
                if (qsa_sp) {
                    if (!ex_plan_done) {
                        ex_plan_done = true;
                        kname = r.p_attn_exact_plan;
                        enc.set_input_array(tree_par, 0); enc.set_input_array(tree_dep, 1); enc.set_output_array(r.exact_plan, 2);
                        set_args(ap, 3);
                        q4d_dispatch(enc, 8, MTL::Size(1, 16, 1), MTL::Size(82, 1, 1));
                    }
                    const int nbmax = qsa_want_[size_t(l)];
                    Q4DArgs qs = make_base_args(sp, m_); qs.BOUND = nbmax; qs.CH = qsa_from_;
                    // Stage 4: qsa_scores || attn_exact_scores (disjoint outputs).
                    kname = r.p_qsa_scores;
                    enc.set_input_array(r.qsa_q, 0); enc.set_input_array(*qsa_blk_ptrs_[size_t(l)], 1); enc.set_output_array(r.qsa_sc, 2);
                    set_args(qs, 3);
                    q4d_dispatch(enc, 8, MTL::Size((nbmax + 127) / 128, 1, 1), MTL::Size(128, 1, 1));

                    ap.CH = qsa_from_; ap.NCH = 16; ap.OMODE = 1;
                    kname = r.p_attn_exact_scores;
                    enc.set_input_array(r.q_prep, 0); enc.set_input_array(*kb, 1); enc.set_input_array(r.exact_plan, 2); enc.set_output_array(r.exact_ts, 3);
                    set_args(ap, 4);
                    q4d_dispatch(enc, 8, MTL::Size(1, m_ * ap.GQA, sp.kvheads), MTL::Size(80, 1, 1));

                    kname = r.p_qsa_select;
                    enc.set_input_array(r.qsa_sc, 0); enc.set_input_array(r.exact_plan, 1); enc.set_output_array(r.qsa_sel, 2);
                    set_args(qs, 3);
                    q4d_dispatch(enc, 8, MTL::Size(1, m_, 1), MTL::Size(256, 1, 1));

                    const bool nax_i8 = (ap.BITS == 8 && ap.GQA == 8 && sp.hd == 256);
                    kname = nax_i8 ? "k_q4d_qsa_partials_nax_i8" : r.p_qsa_partials;
                    enc.set_input_array(r.q_prep, 0); enc.set_input_array(*kb, 1); enc.set_input_array(*vb, 2);
                    enc.set_input_array(r.qsa_sel, 3); enc.set_input_array(r.exact_plan, 4);
                    enc.set_output_array(r.attn_po, 5); enc.set_output_array(r.attn_pm, 6); enc.set_output_array(r.attn_pl, 7);
                    set_args(ap, 8);
                    q4d_dispatch(enc, 8, MTL::Size(16, m_, sp.kvheads), MTL::Size(nax_i8 ? 64 : 32 * ap.GQA, 1, 1));

                    kname = r.p_attn_exact_merge;
                    enc.set_input_array(r.attn_po, 0); enc.set_input_array(r.attn_pm, 1); enc.set_input_array(r.attn_pl, 2);
                    enc.set_input_array(r.exact_ts, 3); enc.set_input_array(*vb, 4); enc.set_input_array(r.exact_plan, 5);
                    enc.set_input_array(r.all_buf, 6); enc.set_output_array(r.gated_buf, 7);
                    set_args(ap, 8);
                    q4d_dispatch(enc, 8, MTL::Size(1, m_ * ap.GQA, sp.kvheads), MTL::Size(64, 1, 1));
                } else if (exact_ || kv_int8_) {
                    if (!ex_plan_done) {
                        ex_plan_done = true;
                        kname = r.p_attn_exact_plan;
                        enc.set_input_array(tree_par, 0);
                        enc.set_input_array(tree_dep, 1);
                        enc.set_output_array(r.exact_plan, 2);
                        set_args(ap, 3);
                        q4d_dispatch(enc, 8, MTL::Size(1, 16, 1), MTL::Size(82, 1, 1));
                    }
                    ap.BOUND = ex_bound;
                    ap.NCH = ex_bound == 0 ? 0 : ex_nch;
                    if (ex_bound > 0) {
                        int c_off = 0;
                        for (int ch : ex_sizes) {
                            const int nc = std::max(1, (ex_bound + ch - 1) / ch);
                            ap.CH = ch;
                            ap.C_OFF = c_off;
                            kname = kv_int8_ ? r.p_attn_exact_i8 : r.p_attn_exact;
                            enc.set_input_array(r.q_prep, 0);
                            enc.set_input_array(*kb, 1);
                            enc.set_input_array(*vb, 2);
                            enc.set_input_array(r.exact_plan, 3);
                            enc.set_output_array(r.attn_po, 4);
                            enc.set_output_array(r.attn_pm, 5);
                            enc.set_output_array(r.attn_pl, 6);
                            set_args(ap, 7);
                            q4d_dispatch(enc, 8, MTL::Size(1, nc, sp.kvheads * ap.GQA), MTL::Size(64, 1, 1));
                            c_off += nc;
                        }
                    }
                    kname = r.p_attn_exact_scores;
                    enc.set_input_array(r.q_prep, 0); enc.set_input_array(*kb, 1); enc.set_input_array(r.exact_plan, 2); enc.set_output_array(r.exact_ts, 3);
                    set_args(ap, 4);
                    q4d_dispatch(enc, 8, MTL::Size(1, m_ * ap.GQA, sp.kvheads), MTL::Size(80, 1, 1));
                    const bool merge_fast = ap.NCH <= 64;
                    ap.OMODE = int(merge_fast);
                    kname = r.p_attn_exact_merge;
                    enc.set_input_array(r.attn_po, 0); enc.set_input_array(r.attn_pm, 1); enc.set_input_array(r.attn_pl, 2);
                    enc.set_input_array(r.exact_ts, 3); enc.set_input_array(*vb, 4); enc.set_input_array(r.exact_plan, 5);
                    enc.set_input_array(r.all_buf, 6); enc.set_output_array(r.gated_buf, 7);
                    set_args(ap, 8);
                    q4d_dispatch(enc, 8, MTL::Size(1, (merge_fast ? m_ : 16) * ap.GQA, sp.kvheads), MTL::Size(merge_fast ? 64 : 256, 1, 1));
                } else {
                ap.CH = attn_ch;
                ap.NCH = attn_nch;
                const int hpt = attn_nch <= 4 ? 1 : (ap.GQA >= 4 ? (ap.GQA % 4 == 0 ? 4 : ap.GQA) : ap.GQA);
                const bool fused_1ch = (attn_nch == 1);
                ap.OMODE = hpt;
                ap.WMODE = int(fused_1ch);
                kname = r.p_attn_flash;
                enc.set_input_array(r.q_prep, 0);
                enc.set_input_array(*kb, 1);
                enc.set_input_array(*vb, 2);
                enc.set_input_array(has_tree_ ? tree_vis : r.attn_bits_dummy, 3);
                if (fused_1ch) {
                    enc.set_input_array(r.dummy_tape_f32, 4);
                    enc.set_input_array(r.dummy_tape_f32, 5);
                    enc.set_input_array(r.dummy_tape_f32, 6);
                } else {
                    enc.set_output_array(r.attn_po, 4);
                    enc.set_output_array(r.attn_pm, 5);
                    enc.set_output_array(r.attn_pl, 6);
                }
                set_args(ap, 7);
                enc.set_input_array(r.all_buf, 8);
                if (fused_1ch) enc.set_output_array(r.gated_buf, 9);
                else enc.set_input_array(r.dummy_u16, 9);
                q4d_dispatch(enc, 8, MTL::Size(1, attn_nch, sp.kvheads * (ap.GQA / hpt)),
                                          MTL::Size(32 * hpt, 1, 1));

                if (!fused_1ch) {
                    kname = r.p_attn_merge;
                    enc.set_input_array(r.attn_po, 0);
                    enc.set_input_array(r.attn_pm, 1);
                    enc.set_input_array(r.attn_pl, 2);
                    enc.set_input_array(r.all_buf, 3);
                    enc.set_output_array(r.gated_buf, 4);
                    set_args(ap, 5);
                    q4d_dispatch(enc, 8, MTL::Size(4, m_ * ap.GQA, sp.kvheads),
                                              MTL::Size(64, 1, 1));
                }
                }

                enc_nax(lw.attn_o, r.gated_buf, r.blk_out, 1);  // F16 as qwen4_linear_f16
            } else {
                const size_t ob = size_t(gdn_out_base + cur_gdn * gdn_stride);
                ++cur_gdn;
                enc_nax(lw.gdn_qkvz, r.blk_in, r.qkvz_buf, 0, 1024);

                Q4DArgs ag = make_base_args(sp, m_);
                ag.ABF = 1;
                ag.XMODE = 0;
                ag.WMODE = lw.gdn_ab_fp32.dtype() == mx::bfloat16 ? 2 : 0;
                ag.CAPTURE = int(capture_prefix_);
                ag.TREE = int(!gdn_is_chain_);
                const auto& pin = pending_in_[size_t(l)];
                const bool has_replay = pin.args.count > 0u;
                ag.OMODE = int(has_replay);
                kname = r.p_gdn_step;
                enc.set_input_array(conv_in_arrs_[size_t(l)], 0);
                enc.set_input_array(r.qkvz_buf, 1);
                enc.set_input_array(lw.gdn_conv1d, 2);
                enc.set_input_array(r.blk_in32, 3);  // F32 a/b input (XMODE 0), as run_gdn passes x
                enc.set_input_array(lw.gdn_ab_fp32, 4);
                enc.set_input_array(lw.gdn_dt_bias, 5);
                enc.set_input_array(lw.gdn_a_neg, 6);
                enc.set_input_array(lw.gdn_norm, 7);
                enc.set_input_array(state_in_arrs_[size_t(l)], 8);
                enc.set_input_array(tree_par, 9);
                enc.set_output_array(r.gated_buf, 10);
                enc.set_output_array(outputs[ob + 1u], 11);  // state_out (or committed S_1 if replay+capture)
                enc.set_output_array(outputs[ob + 0u], 12);  // conv_out (or committed C_1 if replay+capture)
                if (capture_prefix_) {
                    enc.set_output_array(outputs[ob + 5u], 13); enc.set_output_array(outputs[ob + 3u], 14);
                    enc.set_output_array(outputs[ob + 4u], 15); enc.set_output_array(outputs[ob + 2u], 16);
                } else {
                    enc.set_input_array(r.dummy_tape_f32, 13); enc.set_input_array(r.dummy_tape_f32, 14);
                    enc.set_input_array(r.dummy_tape_f32, 15); enc.set_input_array(r.dummy_tape_f32, 16);
                }
                set_args(ag, 17);
                if (has_replay) {
                    enc.set_input_array(pin.conv_rows, 18); enc.set_input_array(pin.keys, 19);
                    enc.set_input_array(pin.decay, 20); enc.set_input_array(pin.deltas, 21);
                    enc.set_bytes(pin.args, 22);
                } else {
                    Q4GdnReplayArgs zero_rp{};
                    enc.set_input_array(r.dummy_tape_f32, 18); enc.set_input_array(r.dummy_tape_f32, 19);
                    enc.set_input_array(r.dummy_tape_f32, 20); enc.set_input_array(r.dummy_tape_f32, 21);
                    enc.set_bytes(zero_rp, 22);
                }
                if (r.gdn_tg == 0) {
                    const int max_tg = int(r.pso(kname, ag)->maxTotalThreadsPerThreadgroup());
                    r.gdn_tg = tqllm::debug_on("q4d_gdn_tg") ? tqllm::debug_int("q4d_gdn_tg") : 512;
                    while (r.gdn_tg > max_tg && r.gdn_tg > 32) r.gdn_tg >>= 1;
                }
                enc.set_threadgroup_memory_length(size_t(3 * m_ * 128 + 64) * sizeof(float), 0);
                q4d_dispatch(enc, 16, MTL::Size(sp.vh, 1, 1), MTL::Size(r.gdn_tg, 1, 1));

                enc_nax(lw.gdn_out, r.gated_buf, r.blk_out, 0);
            }

            // 3. Post-attn Combine + Norm -> res, norm_buf; 4. Pre-FFN HC mix -> blk_in [M, H] F16
            if (!hc_unfused && lw.hc_ffn_di.bits == 4) {
                mx::array& dst = res_other(res_cur);
                const CombIn c{&res_cur, &r.blk_out, lw.full_attn ? 1 : 0, &r.inj_buf, &lw.hc_ffn_norm, &dst};
                enc_hc_mix(dst, r.norm_buf, lw.hc_ffn_di, lw.hc_ffn_up, r.inj_buf2, r.blk_in, true, -1, r.dummy_u16_df, &c,
                           &lw.hc_ffn_di_nax, &lw.hc_ffn_up_nax);
                res_now = dst;
            } else {
                mx::array& dst = res_scratch(res_cur);
                enc_comb_norm(res_cur, r.blk_out, lw.full_attn ? 1 : 0, r.inj_buf, lw.hc_ffn_norm, dst, r.norm_buf, true);
                enc_hc_mix(dst, r.norm_buf, lw.hc_ffn_di, lw.hc_ffn_up, r.inj_buf2, r.blk_in, true, -1, r.dummy_u16_df, nullptr,
                           &lw.hc_ffn_di_nax, &lw.hc_ffn_up_nax);
                res_now = dst;
            }

            // 5. Router + Shared Expert + Routed MoE -> blk_out [M, H] F32.
            static const bool unfused = tqllm::debug_on("q4d_moe_unfused");
            const bool fused = !unfused && lw.shared_down.rows % 32 == 0 && lw.shared_down.cols % (lw.shared_down.split * lw.shared_down.group) == 0;
            static const int mfma = tqllm::debug_on("q4d_moe_fma") ? (tqllm::debug_int("q4d_moe_fma") > 0 ? tqllm::debug_int("q4d_moe_fma") : 3) : 0;
            const bool moe_fma = (mfma & 1) && fused && sp.topk <= 8, moe_fma_dn = (mfma & 2) && fused && sp.topk <= 8;
            const bool grouped_moe = m_ >= 2 && fused && !moe_fma && !moe_fma_dn &&
                                     sp.experts <= 256 && sp.topk <= 8 &&
                                     sp.ff_exp % 64 == 0 && sp.hidden % 128 == 0 &&
                                     (sp.hidden / 2) % lw.exps_gate.group == 0;
            {
                Q4DArgs ar = make_base_args(sp, m_);
                ar.K = sp.hidden;
                ar.GS = lw.router_sh.group;
                ar.MXFP4 = int(lw.router_sh.mxfp4);
                ar.BITS = lw.router_sh.bits;
                ar.WMODE = lw.router_sh.wmode;
                kname = r.p_router_proj;
                ar.XMODE = 0;
                enc.set_input_array(r.blk_in32, 0);
                enc.set_input_array(lw.router_sh.words, 1);
                enc.set_input_array(lw.router_sh.bits == 0 ? r.dummy_u16 : lw.router_sh.scales, 2);
                enc.set_input_array(lw.router_sh.bits == 0 ? r.dummy_u16 : lw.router_sh.biases, 3);
                enc.set_output_array(r.router_logits, 4);
                set_args(ar, 5);
                const int r_groups = (sp.experts + 1 + 3) / 4;
                q4d_dispatch(enc, 32, MTL::Size(r_groups, (m_ + 7) / 8, 1), MTL::Size(128, 1, 1));

                // shared expert gate+up shares the router's barrier stage (reads FP16 blk_in, bit-exact to blk_in32->half4)
                enc_nax(lw.shared_gu, r.blk_in, r.sh_gu_buf, 1, 4096);
            }
            if (grouped_moe) {
                // Stage 2: moe_topk_group (1 TG on core 0) || shared_down (uses the other 19 cores; zero hazard;
                // keeps moe_grouped_gu and moe_grouped_dn 100% uncontended on DRAM bandwidth).
                {
                    Q4DArgs ag = make_base_args(sp, m_);
                    kname = r.p_moe_topk_group;
                    enc.set_input_array(r.router_logits, 0);
                    enc.set_output_array(r.ids_buf, 1);
                    enc.set_output_array(r.wts_buf, 2);
                    enc.set_output_array(r.sw_buf, 3);
                    enc.set_output_array(r.moe_ue, 4);
                    enc.set_output_array(r.moe_uc, 5);
                    enc.set_output_array(r.moe_up, 6);
                    enc.set_output_array(r.moe_nu, 7);
                    set_args(ag, 8);
                    q4d_dispatch(enc, 32, MTL::Size(1, 1, 1), MTL::Size(256, 1, 1));
                }
                enc_nax(lw.shared_down, r.sh_gu_buf, r.sh_out_buf, 0, 4096, 3);
                const int P = m_ * sp.topk;
                {
                    Q4DArgs am = make_base_args(sp, m_);
                    am.K = sp.hidden;
                    am.N = sp.ff_exp;
                    am.GS = lw.exps_gate.group;
                    am.BLOCKS = sp.ff_exp / 32;
                    am.MXFP4 = lw.exps_gate.mxfp4 ? ((lw.exps_gate.half_scale && lw.exps_up.half_scale) ? 2 : 1) : 0;
                    kname = r.p_moe_grouped_gu;
                    enc.set_input_array(r.blk_in, 0);
                    enc.set_input_array(r.moe_ue, 1);
                    enc.set_input_array(r.moe_uc, 2);
                    enc.set_input_array(r.moe_up, 3);
                    enc.set_input_array(r.moe_nu, 4);
                    enc.set_input_array(lw.exps_gate.words, 5);
                    enc.set_input_array(lw.exps_gate.scales, 6);
                    enc.set_input_array(lw.exps_gate.biases, 7);
                    enc.set_input_array(lw.exps_up.words, 8);
                    enc.set_input_array(lw.exps_up.scales, 9);
                    enc.set_input_array(lw.exps_up.biases, 10);
                    enc.set_output_array(r.moe_act_buf, 11);
                    set_args(am, 12);
                    q4d_dispatch(enc, 64, MTL::Size(P, sp.ff_exp / 32, 1), MTL::Size(128, 1, 1));
                }
                {
                    Q4DArgs ad = make_base_args(sp, m_);
                    ad.K = sp.ff_exp;
                    ad.N = sp.hidden;
                    ad.GS = lw.exps_down.group;
                    ad.BLOCKS = sp.hidden / 32;
                    ad.MXFP4 = lw.exps_down.mxfp4 ? (lw.exps_down.half_scale ? 2 : 1) : 0;
                    kname = r.p_moe_grouped_dn;
                    enc.set_input_array(r.moe_act_buf, 0);
                    enc.set_input_array(r.moe_ue, 1);
                    enc.set_input_array(r.moe_uc, 2);
                    enc.set_input_array(r.moe_up, 3);
                    enc.set_input_array(r.moe_nu, 4);
                    enc.set_input_array(lw.exps_down.words, 5);
                    enc.set_input_array(lw.exps_down.scales, 6);
                    enc.set_input_array(lw.exps_down.biases, 7);
                    enc.set_output_array(r.moe_dn_buf, 8);
                    set_args(ad, 9);
                    q4d_dispatch(enc, 128, MTL::Size(P, sp.hidden / 128, 1), MTL::Size(128, 1, 1));
                }
                {
                    Q4DArgs ac = make_base_args(sp, m_);
                    ac.N = sp.hidden;
                    ac.HAS_SW = 1;
                    kname = r.p_moe_grouped_combine;
                    enc.set_input_array(r.moe_dn_buf, 0);
                    enc.set_input_array(r.wts_buf, 1);
                    enc.set_input_array(r.sh_out_buf, 2);
                    enc.set_input_array(r.sw_buf, 3);
                    enc.set_output_array(r.blk_out, 4);
                    set_args(ac, 5);
                    const int total4 = m_ * (sp.hidden / 4);
                    q4d_dispatch(enc, 128, MTL::Size((total4 + 255) / 256, 1, 1), MTL::Size(256, 1, 1));
                }
            } else {
            if (!fused) {
                Q4DArgs ar = make_base_args(sp, m_);
                kname = r.p_moe_topk_sh;
                enc.set_input_array(r.router_logits, 0);
                enc.set_output_array(r.ids_buf, 1);
                enc.set_output_array(r.wts_buf, 2);
                enc.set_output_array(r.sw_buf, 3);
                set_args(ar, 4);
                q4d_dispatch(enc, 32, MTL::Size(m_, 1, 1), MTL::Size(32, 1, 1));
            }

            if (!fused) {
                Q4DArgs as = make_base_args(sp, m_);
                as.N = sp.ff_sh;
                kname = r.p_swiglu;
                enc.set_input_array(r.sh_gu_buf, 0);
                enc.set_output_array(r.sh_act_buf, 1);
                set_args(as, 2);
                q4d_dispatch(enc, 32, MTL::Size(m_, 1, 1), MTL::Size(128, 1, 1));
            }
            // Routed experts GU
            {
                Q4DArgs am = make_base_args(sp, m_);
                am.K = sp.hidden;
                am.N = sp.ff_exp;
                am.GS = lw.exps_gate.group;
                am.BLOCKS = sp.ff_exp / 32;
                // qwen4_moe_nax_gu's split
                am.SPLIT = ((sp.hidden / lw.exps_gate.group) % 2 == 0 && am.BLOCKS < 256) ? 2 : 1;
                am.MXFP4 = int(lw.exps_gate.mxfp4);
                static const bool gu1 = tqllm::debug_on("q4d_moe_gu1");
                kname = fused ? (moe_fma ? r.p_moe_fgu : r.p_moe_gu3) : (gu1 ? r.p_moe_gu : r.p_moe_gu2);
                enc.set_input_array(r.blk_in, 0);
                enc.set_input_array(fused ? r.router_logits : r.ids_buf, 1);
                if (fused) {
                    enc.set_output_array(r.ids_buf, 10);
                    enc.set_output_array(r.wts_buf, 11);
                    enc.set_output_array(r.sw_buf, 12);
                }
                enc.set_input_array(lw.exps_gate.words, 2);
                enc.set_input_array(lw.exps_gate.scales, 3);
                enc.set_input_array(lw.exps_gate.biases, 4);
                enc.set_input_array(lw.exps_up.words, 5);
                enc.set_input_array(lw.exps_up.scales, 6);
                enc.set_input_array(lw.exps_up.biases, 7);
                enc.set_output_array(r.moe_act_buf, 8);
                set_args(am, 9);
                q4d_dispatch(enc, 64, MTL::Size(am.BLOCKS, m_ * sp.topk, 1), MTL::Size(32 * am.SPLIT * (gu1 && !fused ? 1 : 2), 1, 1));
            }

            // shared expert down after the routed gate+up (independent of it)
            if (fused) enc_nax(lw.shared_down, r.sh_gu_buf, r.sh_out_buf, 0, 4096, 3);
            else enc_nax(lw.shared_down, r.sh_act_buf, r.sh_out_buf, 0, 4096);

            // Routed experts Down + Combine with Shared
            {
                Q4DArgs ad = make_base_args(sp, m_);
                ad.K = sp.ff_exp;
                ad.N = sp.hidden;
                ad.GS = lw.exps_down.group;
                ad.BLOCKS = sp.hidden / 32;
                ad.MXFP4 = int(lw.exps_down.mxfp4);
                ad.HAS_SW = 1;
                kname = moe_fma_dn ? r.p_moe_fdn : r.p_moe_dn;
                enc.set_input_array(r.moe_act_buf, 0);
                enc.set_input_array(r.ids_buf, 1);
                enc.set_input_array(r.wts_buf, 2);
                enc.set_input_array(lw.exps_down.words, 3);
                enc.set_input_array(lw.exps_down.scales, 4);
                enc.set_input_array(lw.exps_down.biases, 5);
                enc.set_input_array(r.sh_out_buf, 6);
                enc.set_input_array(r.sw_buf, 7);
                enc.set_output_array(r.blk_out, 8);
                set_args(ad, 9);
                q4d_dispatch(enc, 128, MTL::Size(ad.BLOCKS, m_, 1), MTL::Size(256, 1, 1));
            }
            }

            // 6. Layer-end Combine + Next Norm -> res_ping, norm_buf (or outputs[0] if mid-slice end)
            const bool is_last = (l + 1 == end_layer_);
            const mx::array& next_gamma = l + 1 < sp.layers ? sp.layer_specs[size_t(l + 1)].hc_attn_norm : sp.out_hc_norm;
            if (!final_slice && is_last) {
                enc_comb_norm(res_now, r.blk_out, 0, r.inj_buf2, next_gamma,
                              outputs[0], r.norm_buf, reuse_next_norm_);
            } else if (l + 1 == sp.layers) {
                // as the MLX path: plain combine, then qwen4_hc_norm with the output norm
                mx::array& dst = res_scratch(res_now);
                enc_comb_norm(res_now, r.blk_out, 0, r.inj_buf2, next_gamma, dst, r.norm_buf, false);
                res_now = dst;
                Q4DArgs an = make_base_args(sp, m_);
                kname = r.p_hc_norm;
                enc.set_input_array(res_now, 0);
                enc.set_input_array(sp.out_hc_norm, 1);
                enc.set_output_array(r.norm_buf, 2);
                set_args(an, 3);
                enc.set_output_array(r.norm_half, 4);
                q4d_dispatch(enc, 4, MTL::Size(m_ * sp.hc, 1, 1), MTL::Size(256, 1, 1));
            } else if (!hc_unfused && sp.layer_specs[size_t(l + 1)].hc_attn_di.bits == 4) {
                // the combine fused into the next layer's attention mix (encoded here; that layer skips step 1)
                const auto& nw = sp.layer_specs[size_t(l + 1)];
                const int ndf = capture_df_ ? r.dflash_slot_for_layer[size_t(l + 1)] : -1;
                mx::array& dst = res_other(res_now);
                const CombIn c{&res_now, &r.blk_out, 0, &r.inj_buf2, &next_gamma, &dst};
                enc_hc_mix(dst, r.norm_buf, nw.hc_attn_di, nw.hc_attn_up, r.inj_buf, r.blk_in, true, ndf, df_out_arr, &c,
                           &nw.hc_attn_di_nax, &nw.hc_attn_up_nax);
                res_now = dst;
                attn_mix_done = true;
            } else {
                mx::array& dst = res_scratch(res_now);
                enc_comb_norm(res_now, r.blk_out, 0, r.inj_buf2, next_gamma, dst, r.norm_buf, true);
                res_now = dst;
            }
        }

        // Output HC mix + optional NAX LM head -> outputs[0]
        if (final_slice) {
            if (sp.lm_head.is_nax && sp.out_hc_down_nax.is_nax && sp.out_hc_up_nax.is_nax) {
                // as Impl::forward's output: qwen4_linear(down) F32, silu(low / hc) to F16, nax_affine_hc_up_mix F16
                enc_nax(sp.out_hc_down_nax, r.norm_half, r.low_buf, 0, 256);
                Q4DArgs al = make_base_args(sp, m_);
                kname = r.p_out_low;
                enc.set_input_array(r.low_buf, 0);
                enc.set_output_array(r.low16, 1);
                set_args(al, 2);
                q4d_dispatch(enc, 256, MTL::Size((m_ * sp.hc_low + 255) / 256, 1, 1), MTL::Size(256, 1, 1));
                const auto& up = sp.out_hc_up_nax;
                Q4DArgs au = make_base_args(sp, m_);
                au.GS = up.group;
                au.MXFP4 = int(up.mxfp4);
                au.TQ4 = int(up.tq4);
                au.OMODE = 1;
                kname = r.p_out_up_mix;
                enc.set_input_array(up.words, 0);
                enc.set_input_array(up.scales, 1);
                enc.set_input_array(up.biases, 2);
                enc.set_input_array(r.norm_buf, 3);
                enc.set_input_array(r.low16, 4);
                enc.set_output_array(r.blk_in, 5);
                set_args(au, 6);
                q4d_dispatch(enc, 256, MTL::Size(sp.hidden / 32, 1, 1), MTL::Size(32 * sp.hc, 1, 1));
                enc_nax(sp.lm_head, r.blk_in, outputs[0], 0, 512);
            } else if (sp.lm_head.is_nax) {
                enc_hc_mix(r.res_ping, r.norm_buf, sp.out_hc_down, sp.out_hc_up, r.inj_buf,
                           r.blk_in, false, -1, r.dummy_u16_df);
                enc_nax(sp.lm_head, r.blk_in, outputs[0], 0, 512);
            } else {
                enc_hc_mix(r.res_ping, r.norm_buf, sp.out_hc_down, sp.out_hc_up, r.inj_buf,
                           outputs[0], false, -1, r.dummy_u16_df);
            }
        }
    }

private:
    std::shared_ptr<Qwen4MetalDecodeRunner::Impl> runner_;
    int m_;
    int kv_len_before_;
    int start_layer_;
    int end_layer_;
    bool has_df_in_;
    bool has_tree_;
    bool gdn_is_chain_;
    bool capture_df_;
    bool capture_prefix_;
    bool reuse_next_norm_ = true;  // a mid slice end also writes the next layer's norm (q4d_dump continues from it)
    bool head_outside_;  // no output head: the last layer's residual goes to outputs[0]
    bool reuse_norm_;  // q4d_dump: start from the previous slice's norm_buf (the fused run's numbers)
    bool exact_;  // exact attention (Qwen4::exact): decode_attention_exact's kernels instead of the split flash
    bool kv_int8_;  // packed 272-byte/row INT8 KV cache
    int qsa_from_;
    std::vector<mx::array*> k_ptrs_;
    std::vector<mx::array*> v_ptrs_;
    std::vector<mx::array*> qsa_idx_ptrs_;
    std::vector<mx::array*> qsa_blk_ptrs_;
    std::vector<int> qsa_made_;
    std::vector<int> qsa_want_;
    std::vector<uint8_t> qsa_sparse_;
    std::vector<mx::array> conv_in_arrs_;
    std::vector<mx::array> state_in_arrs_;
    std::vector<Q4GdnPendingIn> pending_in_;
};

Qwen4MetalDecodeRunner::Qwen4MetalDecodeRunner(Q4DecodeModelSpec spec)
    : spec_(spec), impl_(std::make_shared<Impl>(std::move(spec))) {}

Qwen4MetalDecodeRunner::~Qwen4MetalDecodeRunner() = default;

void Qwen4MetalDecodeRunner::prepare_state_buffers(const Q4DecodeStateSlot& slot, int max_n) {
    impl_->max_n = std::max(impl_->max_n, max_n);
    int max_ctx = 1024, max_nb = 1024;
    for (auto* kp : slot.k_cache) {
        if (kp) max_ctx = std::max(max_ctx, kp->shape(2));
    }
    for (int w : slot.qsa_want) max_nb = std::max(max_nb, w);
    impl_->ensure_scratch(max_ctx);
    impl_->grow_attn_chunks(q4d_host_num_chunks(max_ctx));
    impl_->grow_qsa_sc(max_nb);
}

Qwen4MetalDecodeRunner::ForwardOut Qwen4MetalDecodeRunner::forward(
    const mx::array& residual,
    Q4DecodeStateSlot& slot,
    int kv_len_before,
    const mx::array* tree_parents,
    const mx::array* tree_depth,
    const mx::array* tree_visible,
    bool all_logits,
    bool capture_dflash,
    bool capture_prefix,
    int start_layer,
    int end_layer,
    const mx::array* df_in) {
    const int m = residual.shape(0);
    if (m < 1 || m > impl_->max_n) {
        throw std::invalid_argument("Q4MetalDecode: batch size out of range");
    }
    const int s_l = std::max(0, start_layer);
    const int e_l = end_layer < 0 ? spec_.layers : std::min(spec_.layers, end_layer);
    const bool final_slice = (e_l == spec_.layers) && !slot.head_outside;
    prepare_state_buffers(slot, m);

    auto res_f32 = residual.dtype() == mx::float32 ? tqllm::mlx_backend::contig_rc(residual)
                                                   : tqllm::mlx_backend::contig_rc(mx::astype(residual, mx::float32));
    mx::array t_par = tree_parents ? tqllm::mlx_backend::contig_rc(mx::astype(*tree_parents, mx::int32))
                                   : mx::slice(impl_->causal_par, {0}, {m});
    mx::array t_vis = tree_visible ? mx::astype(split_attention_bits(tree_visible, m), mx::uint32)
                                   : impl_->attn_bits_dummy;
    mx::array t_dep = tree_depth ? tqllm::mlx_backend::contig_rc(mx::astype(*tree_depth, mx::int32))
                                 : mx::slice(impl_->causal_depth, {0}, {m});

    const bool cap_df = capture_dflash && !spec_.dflash_layers.empty();
    const bool has_df_in = cap_df && (df_in != nullptr);
    std::vector<mx::array> inputs;
    inputs.reserve(8 + 2 * size_t(e_l - s_l));
    inputs.push_back(std::move(res_f32));
    inputs.push_back(std::move(t_par));
    inputs.push_back(std::move(t_vis));
    inputs.push_back(std::move(t_dep));
    if (has_df_in) inputs.push_back(tqllm::mlx_backend::contig_rc(*df_in));

    std::vector<mx::array> conv_in_arrs(size_t(spec_.layers), mx::array(0.0f));
    std::vector<mx::array> state_in_arrs(size_t(spec_.layers), mx::array(0.0f));
    std::vector<Q4GdnPendingIn> pending_in(size_t(spec_.layers));

    for (size_t l = size_t(s_l); l < size_t(e_l); ++l) {
        if (spec_.layer_specs[l].full_attn) {
            inputs.push_back(*slot.k_cache[l]); inputs.push_back(*slot.v_cache[l]);
            if (l < slot.qsa_index.size() && slot.qsa_index[l]) inputs.push_back(*slot.qsa_index[l]);
            if (l < slot.qsa_blocks.size() && slot.qsa_blocks[l]) inputs.push_back(*slot.qsa_blocks[l]);
        } else if (l < slot.gdn_pending.size() && slot.gdn_pending[l] != nullptr) {
            const auto& pr = *slot.gdn_pending[l];
            auto& pin = pending_in[l];
            conv_in_arrs[l] = tqllm::mlx_backend::contig_rc(pr.conv_prev);
            state_in_arrs[l] = tqllm::mlx_backend::contig_rc(pr.state_before);
            pin.conv_rows = tqllm::mlx_backend::contig_rc(pr.conv_rows);
            pin.keys = tqllm::mlx_backend::contig_rc(pr.keys);
            pin.decay = tqllm::mlx_backend::contig_rc(pr.decay);
            pin.deltas = tqllm::mlx_backend::contig_rc(pr.deltas);
            inputs.insert(inputs.end(), {conv_in_arrs[l], state_in_arrs[l], pin.conv_rows, pin.keys, pin.decay, pin.deltas});
            pin.args.count = uint32_t(pr.rows.size());
            for (size_t ri = 0; ri < pr.rows.size() && ri < 32; ++ri) pin.args.rows[ri] = pr.rows[ri];
        } else {
            conv_in_arrs[l] = tqllm::mlx_backend::contig_rc(*slot.gdn_conv[l]);
            state_in_arrs[l] = tqllm::mlx_backend::contig_rc(*slot.gdn_state[l]);
            inputs.push_back(conv_in_arrs[l]); inputs.push_back(state_in_arrs[l]);
        }
    }

    const int width = (2 * spec_.kh + spec_.vh) * spec_.dk;
    std::vector<mx::Shape> out_shapes;
    std::vector<mx::Dtype> out_dtypes;
    if (!final_slice) {
        out_shapes.push_back({m, spec_.hc, spec_.hidden});
        out_dtypes.push_back(mx::float32);
    } else if (spec_.lm_head.is_nax) {
        out_shapes.push_back({1, m, spec_.vocab});
        out_dtypes.push_back(mx::float32);
    } else {
        out_shapes.push_back({m, spec_.hidden});
        out_dtypes.push_back(mx::float16);
    }
    if (cap_df) {
        out_shapes.push_back({m, int(spec_.dflash_layers.size()) * spec_.hidden});
        out_dtypes.push_back(mx::bfloat16);
    }
    for (int l = s_l; l < e_l; ++l) {
        if (spec_.layer_specs[size_t(l)].full_attn) continue;
        out_shapes.push_back({spec_.conv - 1, width});
        out_dtypes.push_back(mx::float32);
        const bool has_replay = pending_in[size_t(l)].args.count > 0u;
        if (capture_prefix && !has_replay) {
            out_shapes.push_back({1});
        } else {
            out_shapes.push_back({1, spec_.vh, spec_.dv, spec_.dk});
        }
        out_dtypes.push_back(mx::float32);
        if (capture_prefix) {
            out_shapes.push_back({m, width});
            out_dtypes.push_back(mx::float32);
            out_shapes.push_back({1, m, spec_.kh, spec_.dk});
            out_dtypes.push_back(mx::float32);
            out_shapes.push_back({1, m, spec_.vh});
            out_dtypes.push_back(mx::float32);
            out_shapes.push_back({m, spec_.vh, spec_.dk});
            out_dtypes.push_back(mx::float32);
        }
    }

    bool gdn_is_chain = (tree_parents == nullptr);
    if (tree_parents && tree_parents->is_available() && tree_parents->dtype() == mx::int32 &&
        tree_parents->flags().row_contiguous && tree_parents->size() >= size_t(m)) {
        const int32_t* pp = tree_parents->data<int32_t>();
        gdn_is_chain = true;
        for (int t = 0; t < m; ++t) { if (pp[t] != t - 1) { gdn_is_chain = false; break; } }
    }
    auto prim = std::make_shared<Q4DecodePrimitive>(
        mx::to_stream(mx::Device(mx::Device::gpu)),
        impl_,
        m,
        kv_len_before,
        s_l,
        e_l,
        has_df_in,
        tree_parents != nullptr,
        gdn_is_chain,
        cap_df,
        capture_prefix,
        slot.exact_attention,
        slot.kv_int8,
        slot.reuse_norm,
        slot.head_outside,
        slot.qsa_from,
        slot.k_cache,
        slot.v_cache,
        slot.qsa_index,
        slot.qsa_blocks,
        slot.qsa_made,
        slot.qsa_want,
        slot.qsa_sparse,
        std::move(conv_in_arrs),
        std::move(state_in_arrs),
        std::move(pending_in));

    auto outs = mx::array::make_arrays(out_shapes, out_dtypes, prim, inputs);

    ForwardOut fo;
    fo.has_logits = final_slice && spec_.lm_head.is_nax;
    if (final_slice && !all_logits && m > 1) {
        fo.logits = spec_.lm_head.is_nax
                        ? mx::slice(outs[0], {0, m - 1, 0}, {1, m, spec_.vocab})
                        : mx::slice(outs[0], {m - 1, 0}, {m, spec_.hidden});
    } else {
        fo.logits = outs[0];
    }
    if (cap_df) fo.dflash_feats = outs[1];

    fo.gdn_convs.resize(size_t(spec_.layers), mx::array(0.0f));
    fo.gdn_states.resize(size_t(spec_.layers), mx::array(0.0f));
    if (capture_prefix) {
        fo.tape_conv_rows.resize(size_t(spec_.layers), mx::array(0.0f));
        fo.tape_keys.resize(size_t(spec_.layers), mx::array(0.0f));
        fo.tape_decay.resize(size_t(spec_.layers), mx::array(0.0f));
        fo.tape_deltas.resize(size_t(spec_.layers), mx::array(0.0f));
    }
    size_t idx = cap_df ? 2u : 1u;
    for (int l = s_l; l < e_l; ++l) {
        if (spec_.layer_specs[size_t(l)].full_attn) continue;
        fo.gdn_convs[size_t(l)] = std::move(outs[idx++]);
        fo.gdn_states[size_t(l)] = std::move(outs[idx++]);
        if (capture_prefix) {
            fo.tape_conv_rows[size_t(l)] = std::move(outs[idx++]);
            fo.tape_keys[size_t(l)] = std::move(outs[idx++]);
            fo.tape_decay[size_t(l)] = std::move(outs[idx++]);
            fo.tape_deltas[size_t(l)] = std::move(outs[idx++]);
        }
    }
    return fo;
}

std::unique_ptr<Qwen4MetalDecodeRunner> make_q4d_runner_if_supported(const Q4DecodeBridgeConfig& cfg) {
    if (!m5_matrix_unit() || !cfg.lw || !cfg.out_hc_norm || !cfg.out_hc_down || !cfg.out_hc_up ||
        !cfg.lm_head || !cfg.dflash_layers) {
        return nullptr;
    }
    if (cfg.hd != 256 || (cfg.rot & 1) != 0 || cfg.dk != 128 || cfg.dv != 128 || cfg.conv != 4 ||
        cfg.kvheads <= 0 || cfg.heads % cfg.kvheads != 0 || (cfg.heads / cfg.kvheads) > 16 ||
        cfg.hc != 4 || cfg.hidden > 2048 || cfg.hc_low <= 0 || cfg.hc_low > 512 || cfg.hc_low % 8 != 0 ||
        cfg.hidden % 512 != 0 || (cfg.hc * cfg.hidden) % 512 != 0 ||
        cfg.experts <= 0 || cfg.experts > 512 || cfg.topk <= 0 || cfg.topk > 32) {
        std::fprintf(stderr, "Q4MetalDecode: skipped (shape mismatch hd=%d rot=%d dk=%d dv=%d hc=%d hc_low=%d H=%d E=%d)\n",
                     cfg.hd, cfg.rot, cfg.dk, cfg.dv, cfg.hc, cfg.hc_low, cfg.hidden, cfg.experts);
        return nullptr;
    }
    auto ok_hc_mat = [](const Qwen4Matrix& m) {
        return !m.gguf && (m.bits == 0 || m.bits == 4) && m.weight.size() > 1 &&
               (m.bits == 0 || (m.scales.has_value() && (m.mode == "mxfp4" || m.biases.has_value())));
    };
    auto ok_rsh_mat = [](const Qwen4Matrix& m) {
        return !m.gguf && (m.bits == 0 || m.bits == 4 || m.bits == 8) && m.weight.size() > 1 &&
               (m.bits == 0 || (m.scales.has_value() && (m.mode == "mxfp4" || m.biases.has_value())));
    };
    auto ok_nax4 = [](const Qwen4Matrix& m) {
        return m.nax && !m.nax->q6 && m.nax->bits == 4 && m.nax->group >= 16 &&
               m.nax->columns % m.nax->group == 0 && m.nax->rows % 32 == 0;
    };
    auto dense_f16_ref = [](const mx::array& w16) -> Q4DecodeMatRef {
        Q4DecodeMatRef r;
        auto w = w16.dtype() == mx::float16 ? tqllm::mlx_backend::contig_rc(w16) : tqllm::mlx_backend::contig_rc(mx::astype(w16, mx::float16));
        mx::eval(w);
        r.is_nax = false;
        r.bits = 0;
        r.wmode = 1;
        r.group = 32;
        r.rows = w.shape(0);
        r.cols = w.shape(1);
        r.words = std::move(w);
        return r;
    };
    auto hc_or_f16 = [&](const Qwen4Matrix& m) -> Q4DecodeMatRef {
        if (ok_hc_mat(m)) return q4d_mat_from(m, false);
        return dense_f16_ref(dequant_q4matrix_f16(m));
    };
    auto stack_pair_or_mat = [&](const std::optional<Qwen4Matrix>& packed, const Qwen4Matrix& a,
                                 const Qwen4Matrix& b, bool allow_q8) -> Q4DecodeMatRef {
        if (packed && (allow_q8 ? ok_rsh_mat(*packed) : ok_hc_mat(*packed))) {
            return q4d_mat_from(*packed, false);
        }
        auto fa = dequant_q4matrix_f16(a);
        auto fb = dequant_q4matrix_f16(b);
        return dense_f16_ref(mx::concatenate({fa, fb}, 0));
    };

    auto as_f32 = [](const mx::array& a) {
        auto r = a.dtype() == mx::float32 ? tqllm::mlx_backend::contig_rc(a) : tqllm::mlx_backend::contig_rc(mx::astype(a, mx::float32));
        mx::eval(r);
        return r;
    };
    auto eval_mat = [](const Q4DecodeMatRef& mr) {
        if (mr.words.size() > 1) mx::eval(mr.words);
        if (mr.scales.size() > 1) mx::eval(mr.scales);
        if (mr.biases.size() > 1) mx::eval(mr.biases);
    };
    auto make_exp = [&](const Qwen4ExpertBank& b) -> Q4DecodeExpertRef {
        Q4DecodeExpertRef r;
        r.E = cfg.experts;
        r.rows = b.rows;
        r.cols = b.cols;
        r.group = b.group;
        r.mxfp4 = (b.mode == "mxfp4");
        r.words = *b.nax_words;
        r.scales = *b.nax_scales;
        r.biases = r.mxfp4 ? *b.nax_scales : *b.nax_biases;
        mx::eval(r.words, r.scales, r.biases);
        return r;
    };

    Q4DecodeModelSpec spec;
    spec.layers = cfg.layers;
    spec.hidden = cfg.hidden;
    spec.hc = cfg.hc;
    spec.hc_low = cfg.hc_low;
    spec.heads = cfg.heads;
    spec.kvheads = cfg.kvheads;
    spec.hd = cfg.hd;
    spec.rot = cfg.rot;
    spec.theta = cfg.theta;
    spec.eps = cfg.eps;
    spec.kh = cfg.kh;
    spec.vh = cfg.vh;
    spec.dk = cfg.dk;
    spec.dv = cfg.dv;
    spec.conv = cfg.conv;
    spec.experts = cfg.experts;
    spec.topk = cfg.topk;
    spec.ff_exp = cfg.ff_exp;
    spec.ff_sh = cfg.ff_sh;
    spec.vocab = cfg.vocab;
    spec.out_hc_norm = as_f32(*cfg.out_hc_norm);
    spec.out_hc_down = hc_or_f16(*cfg.out_hc_down);
    spec.out_hc_up = hc_or_f16(*cfg.out_hc_up);
    {  // the MLX path's output mix needs NAX down (qwen4_linear, <= 16 rows) and NAX up (nax_affine_hc_up_mix)
        const auto& dn = *cfg.out_hc_down;
        const auto& up = *cfg.out_hc_up;
        if (dn.nax && !dn.nax->q6 && dn.nax->bits == 4 && up.nax && !up.nax->q6 && up.nax->bits == 4 && cfg.hc <= 8 &&
            cfg.hidden % 32 == 0 && cfg.hc_low % 32 == 0 && cfg.hc_low <= 512 && up.nax->rows == cfg.hc * cfg.hidden) {
            spec.out_hc_down_nax = q4d_mat_from(dn, true);
            spec.out_hc_up_nax = q4d_mat_from(up, true);
        }
        std::fprintf(stderr, "Q4MetalDecode: output mix %s (down nax=%d up nax=%d)\n",
                     spec.out_hc_up_nax.is_nax ? "as MLX (NAX)" : "u4", int(bool(dn.nax)), int(bool(up.nax)));
    }
    spec.lm_head = q4d_mat_from(*cfg.lm_head, cfg.lm_head->nax && !cfg.lm_head->nax->q6 && cfg.lm_head->nax->bits == 4 && cfg.lm_head->nax->rows % 32 == 0);
    spec.lm_head.rows = cfg.vocab;
    spec.dflash_layers = *cfg.dflash_layers;
    eval_mat(spec.out_hc_down);
    eval_mat(spec.out_hc_down_nax);
    eval_mat(spec.out_hc_up_nax);
    eval_mat(spec.out_hc_up);
    if (spec.lm_head.is_nax) eval_mat(spec.lm_head);

    spec.layer_specs.resize(size_t(cfg.layers));
    const auto& lw = *cfg.lw;
    for (int l = 0; l < cfg.layers; ++l) {
        const auto& w = lw[size_t(l)];
        if (!w.shared_gu_packed || !ok_nax4(*w.shared_gu_packed) || !ok_nax4(w.shared_down) ||
            !w.exps_gate.nax_words || !w.exps_up.nax_words || !w.exps_down.nax_words ||
            w.exps_gate.rows != cfg.ff_exp || w.exps_gate.rows % 32 != 0 ||
            w.exps_down.cols != cfg.ff_exp || w.exps_down.rows != cfg.hidden || cfg.ff_sh % 32 != 0) {
            std::fprintf(stderr, "Q4MetalDecode: skipped at layer %d (shared/moe nax missing)\n", l);
            return nullptr;
        }
        auto& d = spec.layer_specs[size_t(l)];
        d.full_attn = w.full_attn;
        d.hc_attn_norm = as_f32(w.hc_attn_norm);
        d.hc_ffn_norm = as_f32(w.hc_ffn_norm);
        d.hc_attn_di = stack_pair_or_mat(w.hc_attn_di, w.hc_attn_down, w.hc_attn_inject, false);
        d.hc_attn_up = hc_or_f16(w.hc_attn_up);
        d.hc_ffn_di = stack_pair_or_mat(w.hc_ffn_di, w.hc_ffn_down, w.hc_ffn_inject, false);
        d.hc_ffn_up = hc_or_f16(w.hc_ffn_up);
        if (w.hc_attn_di && ok_nax4(*w.hc_attn_di) && ok_nax4(w.hc_attn_up)) {
            d.hc_attn_di_nax = q4d_mat_from(*w.hc_attn_di, true);
            d.hc_attn_up_nax = q4d_mat_from(w.hc_attn_up, true);
            eval_mat(d.hc_attn_di_nax);
            eval_mat(d.hc_attn_up_nax);
        }
        if (w.hc_ffn_di && ok_nax4(*w.hc_ffn_di) && ok_nax4(w.hc_ffn_up)) {
            d.hc_ffn_di_nax = q4d_mat_from(*w.hc_ffn_di, true);
            d.hc_ffn_up_nax = q4d_mat_from(w.hc_ffn_up, true);
            eval_mat(d.hc_ffn_di_nax);
            eval_mat(d.hc_ffn_up_nax);
        }
        d.router_sh = stack_pair_or_mat(w.router_sh_packed, w.router, w.shared_gate_inp, true);
        d.shared_gu = q4d_mat_from(*w.shared_gu_packed, true);
        d.shared_down = q4d_mat_from(w.shared_down, true);
        d.exps_gate = make_exp(w.exps_gate);
        d.exps_up = make_exp(w.exps_up);
        d.exps_down = make_exp(w.exps_down);
        eval_mat(d.hc_attn_di);
        eval_mat(d.hc_attn_up);
        eval_mat(d.hc_ffn_di);
        eval_mat(d.hc_ffn_up);
        eval_mat(d.router_sh);
        eval_mat(d.shared_gu);
        eval_mat(d.shared_down);
        if (w.full_attn) {
            if (!w.attn_qkv_packed || !ok_nax4(*w.attn_qkv_packed) || !w.attn_o || !ok_nax4(*w.attn_o) ||
                !w.attn_q_norm || !w.attn_k_norm) {
                std::fprintf(stderr, "Q4MetalDecode: skipped at layer %d (attn nax missing)\n", l);
                return nullptr;
            }
            d.attn_qkv = q4d_mat_from(*w.attn_qkv_packed, true);
            d.attn_o = q4d_mat_from(*w.attn_o, true);
            d.attn_q_norm = as_f32(*w.attn_q_norm);
            d.attn_k_norm = as_f32(*w.attn_k_norm);
            eval_mat(d.attn_qkv);
            eval_mat(d.attn_o);
            if (w.qsa && w.qsa->w.dtype() == mx::float16) {
                d.has_qsa = true;
                d.qsa_w = tqllm::mlx_backend::contig_rc(w.qsa->w);
                d.qsa_q_norm = as_f32(w.qsa->q_norm);
                d.qsa_block_norm = as_f32(w.qsa->block_norm);
                mx::eval({d.qsa_w, d.qsa_q_norm, d.qsa_block_norm});
            }
        } else {
            if (!w.gdn_qkvz_packed || !ok_nax4(*w.gdn_qkvz_packed) || !w.gdn_out || !ok_nax4(*w.gdn_out) ||
                !w.gdn_ab_fp32 || !w.gdn_conv1d || !w.gdn_a_neg || !w.gdn_dt_bias || !w.gdn_norm) {
                std::fprintf(stderr, "Q4MetalDecode: skipped at layer %d (gdn nax/vecs missing)\n", l);
                return nullptr;
            }
            d.gdn_qkvz = q4d_mat_from(*w.gdn_qkvz_packed, true);
            d.gdn_out = q4d_mat_from(*w.gdn_out, true);
            mx::array ab_f32 = as_f32(*w.gdn_ab_fp32);
            mx::array ab_b16 = tqllm::mlx_backend::contig_rc(mx::astype(ab_f32, mx::bfloat16));
            mx::array exact_chk = mx::all(mx::equal(ab_f32, mx::astype(ab_b16, mx::float32)));
            mx::eval(exact_chk);
            d.gdn_ab_fp32 = exact_chk.item<bool>() ? std::move(ab_b16) : std::move(ab_f32);
            d.gdn_conv1d = as_f32(*w.gdn_conv1d);
            d.gdn_a_neg = as_f32(*w.gdn_a_neg);
            d.gdn_dt_bias = as_f32(*w.gdn_dt_bias);
            d.gdn_norm = as_f32(*w.gdn_norm);
            eval_mat(d.gdn_qkvz);
            eval_mat(d.gdn_out);
        }
    }
    const auto [h4_ok, h4_tot] = q4d_mark_half_safe_scales(spec);
    std::fprintf(stderr, "Q4MetalDecode: active (layers=%d hc_bits=%d/%d rsh_bits=%d lm_nax=%d mxfp4_h4=%d/%d)\n",
                 cfg.layers, spec.layer_specs[0].hc_attn_di.bits, spec.layer_specs[0].hc_attn_up.bits,
                 spec.layer_specs[0].router_sh.bits, int(spec.lm_head.is_nax), h4_ok, h4_tot);
    return std::make_unique<Qwen4MetalDecodeRunner>(std::move(spec));
}

bool q4d_qsa_decode_needed(
    const std::vector<LayerWeights>& lw,
    const std::vector<Cache>& caches,
    const std::vector<std::optional<mx::array>>& kv_keys,
    int qsa_min,
    int kv_reserve,
    int n) {
    if (qsa_min == 0) return false;
    if (kv_reserve > 0 && kv_reserve < qsa_min && kv_reserve <= kQsaPick * kQsaBlock) return false;
    for (size_t l = 0; l < lw.size(); ++l) {
        if (!lw[l].full_attn || !lw[l].qsa) continue;
        const int cap = kv_keys[l] ? kv_keys[l]->shape(2) : 0;
        if (caches[l].kv_len + n + 256 >= qsa_min || cap >= qsa_min) return true;
    }
    return false;
}

void Qwen4MetalDecodeRunner::debug_read_scratch(int m, std::vector<float>& out) const {
    const auto& r = *impl_;
    const size_t hch = size_t(m) * size_t(spec_.hc) * size_t(spec_.hidden), h = size_t(m) * size_t(spec_.hidden);
    const float* a = r.res_ping.data<float>();
    out.insert(out.end(), a, a + hch);
    const float* b = r.blk_in32.data<float>();
    out.insert(out.end(), b, b + h);
    const float* c = r.blk_out.data<float>();
    out.insert(out.end(), c, c + h);
}

Q4DecodeStepOut q4d_run_forward_step(
    Qwen4MetalDecodeRunner& runner,
    const mlx::core::array& residual_in,
    const Qwen4Matrix& lm_head,
    const std::vector<LayerWeights>& lw,
    std::vector<Cache>& caches,
    std::vector<PrefixTape>& tapes,
    std::vector<std::optional<mlx::core::array>>& kv_keys,
    std::vector<std::optional<mlx::core::array>>& kv_values,
    std::vector<std::optional<mlx::core::array>>& kv_index,
    std::vector<std::optional<mlx::core::array>>& kv_blocks,
    std::vector<int>& qsa_keyed,
    int qsa_min,
    int kv_reserve,
    int context,
    int pos,
    const mlx::core::array* tree_parents,
    const mlx::core::array* tree_depth,
    const mlx::core::array* tree_visible,
    bool all_logits,
    bool capture_dflash,
    bool capture_prefix,
    int ple_layer,
    const std::function<mlx::core::array(const mlx::core::array&)>& run_ple_fn,
    bool exact,
    const std::function<mlx::core::array(const mlx::core::array&)>& head_fn,
    bool kv_int8 = false) {
    const auto& sp = runner.spec();
    // PLE before layer 0 is applied here, once the step is known to run raw: applying it before the eligibility checks
    // advanced the PLE history and conv state and the MLX fallback then applied it a second time
    const mx::array residual = (ple_layer == 0 && run_ple_fn) ? run_ple_fn(residual_in) : residual_in;
    static const bool nople = tqllm::debug_on("q4d_nople");  // probe: skip a mid-stack PLE (wrong output, timing only)
    if (nople) ple_layer = -1;
    const int n = residual.shape(0);
    const int need = pos + n;
    const int width = (2 * sp.kh + sp.vh) * sp.dk;
    // TQLLM_DEBUG=q4d_time: synchronise between bridge phases and print their wall times (changes overlap).
    static const bool q4d_time = tqllm::debug_on("q4d_time");
    auto tq = std::chrono::steady_clock::now();
    std::string tq_log;
    auto phase = [&](const char* name, std::vector<mx::array> dep) {
        if (!q4d_time) return;
        mx::eval(dep);
        mx::synchronize();
        const auto now = std::chrono::steady_clock::now();
        char buf[64];
        std::snprintf(buf, sizeof buf, " %s=%.3f", name, std::chrono::duration<double, std::milli>(now - tq).count());
        tq_log += buf;
        tq = now;
    };
    phase("entry", {residual});

    Q4DecodeStateSlot slot;
    slot.exact_attention = exact;
    slot.kv_int8 = kv_int8;
    slot.head_outside = bool(head_fn);
    slot.qsa_from = qsa_min;
    slot.k_cache.assign(size_t(sp.layers), nullptr);
    slot.v_cache.assign(size_t(sp.layers), nullptr);
    slot.qsa_index.assign(size_t(sp.layers), nullptr);
    slot.qsa_blocks.assign(size_t(sp.layers), nullptr);
    slot.qsa_made.assign(size_t(sp.layers), 0);
    slot.qsa_want.assign(size_t(sp.layers), 0);
    slot.qsa_sparse.assign(size_t(sp.layers), 0);
    slot.gdn_conv.assign(size_t(sp.layers), nullptr);
    slot.gdn_state.assign(size_t(sp.layers), nullptr);
    slot.gdn_pending.assign(size_t(sp.layers), nullptr);
    std::vector<mx::array> prep_evals;
    std::vector<std::optional<mx::array>> conv_prev(size_t(sp.layers));
    std::vector<uint8_t> had_pending(size_t(sp.layers), 0);

    for (int l = 0; l < sp.layers; ++l) {
        auto& c = caches[size_t(l)];
        if (lw[size_t(l)].full_attn) {
            auto& kb = kv_keys[size_t(l)];
            auto& vb = kv_values[size_t(l)];
            const mx::Dtype kv_dt = kv_int8 ? mx::uint8 : mx::bfloat16;
            const int kv_w = kv_int8 ? 272 : sp.hd;
            if (!kb || kb->shape(2) < need || kb->dtype() != kv_dt || kb->shape(3) != kv_w) {
                const int cap = kv_capacity(kb && kb->dtype() == kv_dt && kb->shape(3) == kv_w ? kb->shape(2) : 0, need, kv_reserve, context, kAttentionSegment);
                auto nk = mx::zeros({1, sp.kvheads, cap, kv_w}, kv_dt);
                auto nv = mx::zeros({1, sp.kvheads, cap, kv_w}, kv_dt);
                if (kb && c.kv_len > 0 && kb->dtype() == kv_dt && kb->shape(3) == kv_w) {
                    nk = mx::slice_update(nk, mx::slice(*kb, {0, 0, 0, 0}, {1, sp.kvheads, c.kv_len, kv_w}), {0, 0, 0, 0}, {1, sp.kvheads, c.kv_len, kv_w});
                    nv = mx::slice_update(nv, mx::slice(*vb, {0, 0, 0, 0}, {1, sp.kvheads, c.kv_len, kv_w}), {0, 0, 0, 0}, {1, sp.kvheads, c.kv_len, kv_w});
                }
                kb = nk;
                vb = nv;
                prep_evals.push_back(*kb);
                prep_evals.push_back(*vb);
            }
            slot.k_cache[size_t(l)] = &*kb;
            slot.v_cache[size_t(l)] = &*vb;
            q4d_prep_qsa_layer(sp.layer_specs[size_t(l)].has_qsa, pos, need, kb->shape(2), qsa_min, kv_reserve,
                               kv_index[size_t(l)], kv_blocks[size_t(l)], qsa_keyed[size_t(l)], c.qsa_blocks, prep_evals,
                               slot.qsa_index[size_t(l)], slot.qsa_blocks[size_t(l)], slot.qsa_made[size_t(l)],
                               slot.qsa_want[size_t(l)], slot.qsa_sparse[size_t(l)]);
        } else if (c.pending) {
            had_pending[size_t(l)] = 1;
            slot.gdn_pending[size_t(l)] = &*c.pending;
        } else {
            if (!c.conv) {
                c.conv = mx::zeros({sp.conv - 1, width}, mx::float32);
                prep_evals.push_back(*c.conv);
            } else if (c.conv->dtype() != mx::float32) {
                c.conv = mx::astype(*c.conv, mx::float32);
                prep_evals.push_back(*c.conv);
            }
            if (!c.state) {
                c.state = mx::zeros({1, sp.vh, sp.dv, sp.dk}, mx::float32);
                prep_evals.push_back(*c.state);
            } else if (c.state->dtype() != mx::float32) {
                c.state = mx::astype(*c.state, mx::float32);
                prep_evals.push_back(*c.state);
            }
            conv_prev[size_t(l)] = *c.conv;
            slot.gdn_conv[size_t(l)] = &*c.conv;
            slot.gdn_state[size_t(l)] = &*c.state;
        }
    }
    if (!prep_evals.empty()) mx::eval(prep_evals);
    phase("prep", {});

    const bool split_ple = (ple_layer > 0 && ple_layer < sp.layers && bool(run_ple_fn));
    Qwen4MetalDecodeRunner::ForwardOut fo;
    // TQLLM_DEBUG=q4d_dump:PREFIX: the first bridge call runs one layer per slice and writes, per layer but the last,
    // post-attention residual, FFN input, MoE output and layer residual (F32) to PREFIX.raw.f32 (parity probe; each
    // slice re-derives its first HC norm, so the numbers can differ from the fused run in the last bits)
    static const char* dump_prefix = tqllm::debug_cstr("q4d_dump");
    static int dump_calls = 0;
    if (dump_prefix && dump_calls++ == 0) {
        std::vector<float> rows;
        mx::array res = residual;
        fo.gdn_convs.assign(size_t(sp.layers), mx::array(0.0f));
        fo.gdn_states.assign(size_t(sp.layers), mx::array(0.0f));
        for (int l = 0; l < sp.layers; ++l) {
            if (split_ple && l == ple_layer) res = run_ple_fn(res);
            slot.reuse_norm = l > 0 && !(split_ple && l == ple_layer);
            auto f = runner.forward(res, slot, pos, tree_parents, tree_depth, tree_visible, all_logits, false, false, l, l + 1, nullptr);
            if (!lw[size_t(l)].full_attn) {
                fo.gdn_convs[size_t(l)] = f.gdn_convs[size_t(l)];
                fo.gdn_states[size_t(l)] = f.gdn_states[size_t(l)];
            }
            if (l + 1 == sp.layers) { fo.logits = f.logits; fo.has_logits = f.has_logits; break; }
            mx::eval(f.logits);
            mx::synchronize();
            runner.debug_read_scratch(n, rows);
            rows.insert(rows.end(), f.logits.data<float>(), f.logits.data<float>() + f.logits.size());
            res = f.logits;
        }
        std::FILE* df = std::fopen((std::string(dump_prefix) + ".raw.f32").c_str(), "wb");
        if (df) { std::fwrite(rows.data(), sizeof(float), rows.size(), df); std::fclose(df); }
    } else {
        // Geometric primer slices (+2, +6, +14, ...): each slice's GPU run is >2x the next slice's CPU encode time,
        // cutting 21 CBs to 5 with zero GPU starvation. q4d_chunk:C overrides with fixed C-layer slices.
        std::vector<int> bounds{0};
        if (split_ple) bounds.push_back(ple_layer);
        if (tqllm::debug_on("q4d_chunk")) {
            const int chunk = tqllm::debug_int("q4d_chunk");
            if (chunk > 0) for (int b = bounds.back() + chunk; b < sp.layers; b += chunk) bounds.push_back(b);
        } else {
            for (int step = 2; bounds.back() + step < sp.layers; step = std::min(step * 2 + 2, 24))
                bounds.push_back(bounds.back() + step);
        }
        bounds.push_back(sp.layers);
        mx::array res_cur = residual;
        std::optional<mx::array> df_prev;
        std::vector<Qwen4MetalDecodeRunner::ForwardOut> parts;
        parts.reserve(bounds.size());
        for (size_t bi = 0; bi + 1 < bounds.size(); ++bi) {
            const int s_l = bounds[bi], e_l = bounds[bi + 1];
            const bool last = (e_l == sp.layers);
            slot.reuse_norm = s_l > 0 && !(split_ple && s_l == ple_layer);
            auto fp = runner.forward(res_cur, slot, pos, tree_parents, tree_depth, tree_visible,
                                     last ? all_logits : true, capture_dflash, capture_prefix, s_l, e_l,
                                     df_prev ? &*df_prev : nullptr);
            if (!last) {
                const bool at_ple = split_ple && e_l == ple_layer;
                if (at_ple) {
                    if (!q4d_time) mx::async_eval(fp.logits);
                    phase("fo1", {fp.logits});
                    res_cur = run_ple_fn(fp.logits);
                    phase("ple", {res_cur});
                } else {
                    res_cur = fp.logits;
                }
                if (fp.dflash_feats) df_prev = *fp.dflash_feats;
                if (!q4d_time && !at_ple && bounds.size() > 3) mx::async_eval(res_cur);
            }
            parts.push_back(std::move(fp));
        }
        slot.reuse_norm = false;
        fo = std::move(parts.back());
        for (size_t bi = 0; bi + 2 < bounds.size(); ++bi) {
            auto& fp = parts[bi];
            for (int l = bounds[bi]; l < bounds[bi + 1]; ++l) {
                if (lw[size_t(l)].full_attn) continue;
                fo.gdn_convs[size_t(l)] = std::move(fp.gdn_convs[size_t(l)]);
                fo.gdn_states[size_t(l)] = std::move(fp.gdn_states[size_t(l)]);
                if (capture_prefix) {
                    fo.tape_conv_rows[size_t(l)] = std::move(fp.tape_conv_rows[size_t(l)]);
                    fo.tape_keys[size_t(l)] = std::move(fp.tape_keys[size_t(l)]);
                    fo.tape_decay[size_t(l)] = std::move(fp.tape_decay[size_t(l)]);
                    fo.tape_deltas[size_t(l)] = std::move(fp.tape_deltas[size_t(l)]);
                }
            }
        }
    }

    for (int l = 0; l < sp.layers; ++l) {
        auto& c = caches[size_t(l)];
        if (lw[size_t(l)].full_attn) {
            c.kv_len = need;
        } else if (had_pending[size_t(l)]) {
            if (capture_prefix) {
                tapes[size_t(l)].conv_prev = fo.gdn_convs[size_t(l)];
                tapes[size_t(l)].state_before = fo.gdn_states[size_t(l)];
                c.conv = fo.gdn_convs[size_t(l)];
                c.state = mx::zeros({1}, mx::float32);
                tapes[size_t(l)].conv_rows = std::move(fo.tape_conv_rows[size_t(l)]);
                tapes[size_t(l)].keys = std::move(fo.tape_keys[size_t(l)]);
                tapes[size_t(l)].decay = std::move(fo.tape_decay[size_t(l)]);
                tapes[size_t(l)].deltas = std::move(fo.tape_deltas[size_t(l)]);
            } else {
                c.conv = std::move(fo.gdn_convs[size_t(l)]);
                c.state = std::move(fo.gdn_states[size_t(l)]);
            }
            c.pending.reset();
        } else {
            c.conv = std::move(fo.gdn_convs[size_t(l)]);
            c.state = std::move(fo.gdn_states[size_t(l)]);
            if (capture_prefix) {
                tapes[size_t(l)].conv_prev = std::move(conv_prev[size_t(l)]);
                tapes[size_t(l)].conv_rows = std::move(fo.tape_conv_rows[size_t(l)]);
                tapes[size_t(l)].keys = std::move(fo.tape_keys[size_t(l)]);
                tapes[size_t(l)].decay = std::move(fo.tape_decay[size_t(l)]);
                tapes[size_t(l)].deltas = std::move(fo.tape_deltas[size_t(l)]);
            }
        }
    }

    Q4DecodeStepOut out;
    out.logits = head_fn ? head_fn(fo.logits) : (fo.has_logits ? std::move(fo.logits) : qwen4_linear(lm_head, fo.logits));
    out.dflash_feats = std::move(fo.dflash_feats);
    phase("fo2+head", {out.logits});
    if (q4d_time) std::fprintf(stderr, "Q4D_TIME n=%d pos=%d%s\n", n, pos, tq_log.c_str());
    return out;
}

std::optional<Q4DecodeStepOut> q4d_try_ensure_and_run(
    std::unique_ptr<Qwen4MetalDecodeRunner>& runner,
    bool& checked,
    const Q4DecodeBridgeConfig& cfg,
    const mx::array& residual,
    std::vector<Cache>& caches,
    std::vector<PrefixTape>& tapes,
    std::vector<std::optional<mx::array>>& kv_keys,
    std::vector<std::optional<mx::array>>& kv_values,
    std::vector<std::optional<mx::array>>& kv_index,
    std::vector<std::optional<mx::array>>& kv_blocks,
    std::vector<int>& qsa_keyed,
    int qsa_min,
    int kv_reserve,
    int context,
    int pos,
    const mx::array* tree_parents,
    const mx::array* tree_depth,
    const mx::array* tree_visible,
    bool all_logits,
    bool capture_dflash,
    bool capture_prefix,
    int ple_layer,
    const std::function<mx::array(const mx::array&)>& run_ple_fn,
    const std::function<mx::array(const mx::array&)>& head_fn) {
    if (!runner) {
        if (checked) return std::nullopt;
        checked = true;
        runner = make_q4d_runner_if_supported(cfg);
        if (!runner) return std::nullopt;
        std::fprintf(stderr, "Q4MetalDecode: ple_layer=%d\n", ple_layer);
    }
    const int n = residual.shape(0);
    // TQLLM_DEBUG=q4d_steps:MASK: raw serves only the bridge calls whose bit is set (call 0 = bit 0; calls >= 64
    // never), the rest fall back to the MLX graph. Parity probe: isolates per-step error from carried state.
    static const char* steps_mask = tqllm::debug_cstr("q4d_steps");
    static long call_no = -1;
    ++call_no;
    if (steps_mask && (call_no >= 64 || !((std::strtoull(steps_mask, nullptr, 0) >> call_no) & 1ull))) return std::nullopt;
    // Boundary step crossing qsa_min (some rows dense, some sparse): let MLX handle that single step.
    const int ex_deep = pos + n - 1 - 15, ex_bound = ex_deep > 0 ? (ex_deep / 64) * 64 : 0;
    const int ex_shal = pos - 15, ex_low = ex_shal > 0 ? (ex_shal / 64) * 64 : 0;
    if (qsa_min > 0 && ex_low < qsa_min && ex_bound >= qsa_min) return std::nullopt;
    return q4d_run_forward_step(*runner, residual, *cfg.lm_head, *cfg.lw, caches, tapes, kv_keys, kv_values,
                                kv_index, kv_blocks, qsa_keyed, qsa_min, kv_reserve, context, pos, tree_parents,
                                tree_depth, tree_visible, all_logits, capture_dflash, capture_prefix, ple_layer,
                                run_ple_fn, cfg.exact, head_fn, cfg.kv_int8);
}

#include "qwen4_metal_decode_accept.hpp"

}  // namespace tqllm::mlx_backend
