#pragma once
#include "qwen4_ops.hpp"
#include "contig_rc.hpp"
#include "qwen4_probes.hpp"
#include "qwen4_moe_kernels.hpp"
#include "qwen4exp.hpp"
#include "attention_qsa.hpp"
#include "kquant.hpp"
#include "kv_capacity.hpp"
#include "kv_tier.hpp"
#include "q6.hpp"
#include "q8.hpp"
#include <mlx/mlx.h>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <thread>
#include <vector>
#include <stdexcept>
#ifdef __APPLE__
#include <mach/mach.h>
#endif

namespace tqllm::mlx_backend {

struct LayerWeights {
    bool full_attn = false;
    mlx::core::array hc_attn_norm, hc_ffn_norm;
    Qwen4Matrix hc_attn_down, hc_attn_up, hc_attn_inject;
    Qwen4Matrix hc_ffn_down, hc_ffn_up, hc_ffn_inject;
    std::optional<Qwen4Matrix> hc_attn_di, hc_ffn_di;

    std::optional<Qwen4Matrix> attn_q, attn_k, attn_v, attn_o, attn_qkv_packed;
    std::optional<mlx::core::array> attn_q_norm, attn_k_norm;
    std::optional<QsaLayer> qsa;

    std::optional<Qwen4Matrix> gdn_qkv, gdn_z, gdn_a, gdn_b, gdn_out, gdn_qkvz_packed, gdn_ab_packed;
    std::optional<mlx::core::array> gdn_conv1d, gdn_a_neg, gdn_dt_bias, gdn_norm, gdn_ab_fp32;

    Qwen4Matrix router;
    Qwen4Matrix shared_gate_inp, shared_gate, shared_up, shared_down;
    std::optional<Qwen4Matrix> router_sh_packed, shared_gu_packed;
    Qwen4ExpertBank exps_gate, exps_up, exps_down;
    std::optional<NaxAffine> router_sh_nax, gdn_ab_nax;
};

// Prefetches PLE rows into the host table's row cache on a persistent worker thread while the GPU runs earlier work.
struct PlePrefetch {
    std::vector<int32_t> next;  // the next chunk's tokens, set by the caller before forward()
    std::mutex mu;
    std::condition_variable cv_work, cv_done;
    std::thread thread;
    const HostMlxRowTable* table = nullptr;
    std::vector<int32_t> pending;
    std::exception_ptr err;
    bool busy = false, stop = false;
    PlePrefetch() = default;
    PlePrefetch(const PlePrefetch&) = delete;
    PlePrefetch& operator=(const PlePrefetch&) = delete;
    ~PlePrefetch() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        cv_work.notify_one();
        if (thread.joinable()) thread.join();
    }
    void join() {
        std::exception_ptr ep;
        {
            std::unique_lock<std::mutex> lk(mu);
            cv_done.wait(lk, [this]() { return !busy; });
            ep = std::exchange(err, nullptr);
        }
        if (ep) std::rethrow_exception(ep);
    }
    void launch(const HostMlxRowTable& tbl, std::vector<int32_t> ids) {
        join();
        if (ids.empty()) return;
        tbl.ensure_cache();
        std::lock_guard<std::mutex> lk(mu);
        if (!thread.joinable()) {
            thread = std::thread([this]() {
                while (true) {
                    const HostMlxRowTable* t = nullptr;
                    std::vector<int32_t> work;
                    {
                        std::unique_lock<std::mutex> ul(mu);
                        cv_work.wait(ul, [this]() { return stop || busy; });
                        if (stop) return;
                        t = table;
                        work = std::move(pending);
                    }
                    std::exception_ptr ep;
                    try {
                        if (t && !work.empty()) t->prefetch(std::move(work));
                    } catch (...) {
                        ep = std::current_exception();
                    }
                    {
                        std::lock_guard<std::mutex> gl(mu);
                        err = ep;
                        busy = false;
                    }
                    cv_done.notify_all();
                }
            });
        }
        table = &tbl;
        pending = std::move(ids);
        err = nullptr;
        busy = true;
        cv_work.notify_one();
    }
};

struct PleWeights {
    int layer = -1;
    int kernel = 4;
    int dim = 2048;
    PleHashConfig hash;
    std::optional<Qwen4Matrix> table_mlx;
    std::optional<HostRowTable> table_gguf;
    std::optional<HostMlxRowTable> table_host;
    Qwen4Matrix key_proj, value_proj;
    mlx::core::array norm_key, norm_query, norm_conv, conv1d;
    PlePrefetch prefetch;  // after table_host: joined before the table goes
    PleWeights(Qwen4Matrix kp, Qwen4Matrix vp, mlx::core::array nk, mlx::core::array nq,
               mlx::core::array nc, mlx::core::array cv)
        : key_proj(std::move(kp)), value_proj(std::move(vp)),
          norm_key(std::move(nk)), norm_query(std::move(nq)), norm_conv(std::move(nc)), conv1d(std::move(cv)) {}
};

// Read-only mirror of PleTokenHistory::append_tree so PLE rows can be prefetched the moment the draft tree is planned.
inline std::vector<int32_t> ple_peek_tree(const PleHashConfig& cfg, const std::vector<int32_t>& hist,
                                          std::span<const uint32_t> tokens, std::span<const int32_t> parents) {
    std::vector<int32_t> result;
    if (tokens.empty() || tokens.size() != parents.size()) return result;
    result.reserve(tokens.size() * cfg.offsets.size());
    std::vector<uint64_t> context(size_t(cfg.ngram), uint64_t(cfg.eos));
    for (size_t i = 0; i < tokens.size(); ++i) {
        std::fill(context.begin(), context.end(), uint64_t(cfg.eos));
        context[0] = uint64_t(tokens[i]);
        int a = int(i), past = 0;
        for (int back = 1; back < cfg.ngram; ++back) {
            int32_t prior = cfg.eos;
            if (a >= 0) {
                a = parents[size_t(a)];
                if (a >= 0) prior = int32_t(tokens[size_t(a)]);
            }
            if (a < 0) {
                ++past;
                if (size_t(past) > hist.size()) break;
                prior = hist[hist.size() - size_t(past)];
            }
            if (prior == cfg.eos) break;
            context[size_t(back)] = uint64_t(prior);
        }
        uint64_t hash = context[0] * cfg.multipliers[0];
        for (int length = 2; length <= cfg.ngram; ++length) {
            hash ^= context[size_t(length - 1)] * cfg.multipliers[size_t(length - 1)];
            for (int g = 0; g < cfg.heads_per_ngram; ++g) {
                const size_t head = size_t((length - 2) * cfg.heads_per_ngram + g);
                result.push_back(int32_t(hash % cfg.vocab_sizes[head] + cfg.offsets[head]));
            }
        }
    }
    return result;
}

// Default --qsa-from of this model: decode rows attend sparsely once this many keys precede them. The model is trained with
// sparse attention, so past the 2,048 picked keys a dense row is the approximation (KL against mlx-lm, decode rows, dense ->
// sparse: 0.0205 -> 0.0159 at 6K, 0.0406 -> 0.0258 at 10K, 0.0139 -> 0.0040 at 20K; the same at 3.5K).
constexpr int kQwen4QsaFrom = 4096;

struct PendingGdnReplay {
    mlx::core::array conv_prev{0.0f}, conv_rows{0.0f}, keys{0.0f}, decay{0.0f}, deltas{0.0f}, state_before{0.0f};
    std::vector<int32_t> rows;
};

struct Cache {
    std::optional<mlx::core::array> conv, state, ple_conv;
    std::optional<PendingGdnReplay> pending;
    int kv_len = 0;
    int qsa_blocks = 0;
};

struct PrefixTape {
    std::optional<mlx::core::array> conv_inputs, conv_prev, conv_rows, states, keys, decay, deltas, state_before;
    std::optional<mlx::core::array> ple_prev, ple_rows;
};

inline mlx::core::array dequant_q4matrix_f16(const Qwen4Matrix& m) {
    namespace mx = mlx::core;
    if (m.gguf) {
        if (const auto* a = std::get_if<mx::array>(&*m.gguf)) return mx::astype(*a, mx::float16);
        if (const auto* kq = std::get_if<KQuantWeights>(&*m.gguf)) return mx::astype(kquant_dequant(*kq), mx::float16);
        // the Q8_0 / Q6_K kernels take FP32 input: decode by multiplying with an FP32 identity
        if (const auto* q8 = std::get_if<Q8Weights>(&*m.gguf)) {
            const int cols = q8->blocks.shape(1) * 32;
            return mx::astype(mx::transpose(q8_matmul(*q8, mx::eye(cols, mx::float32))), mx::float16);
        }
        if (const auto* q6 = std::get_if<Q6Weights>(&*m.gguf)) {
            const int cols = q6->blocks.shape(1) * 256;
            return mx::astype(mx::transpose(q6_matmul(*q6, mx::eye(cols, mx::float32))), mx::float16);
        }
        throw std::runtime_error("qwen4 MLX: unsupported GGUF QSA indexer projection type");
    }
    if (m.bits == 0) return mx::astype(m.weight, mx::float16);
    return mx::astype(mx::dequantize(m.weight, *m.scales, m.biases, m.group, m.bits, m.mode), mx::float16);
}

inline std::optional<NaxAffine> qwen4_pack_nax_padded(const Qwen4Matrix& m, int align = 128) {
    namespace mx = mlx::core;
    if (!m5_matrix_unit() || m.gguf || m.bits != 4 || !m.scales || align <= 0 || align % 32 != 0)
        return std::nullopt;
    const int rows = m.weight.shape(0), cols = m.weight.shape(1) * 8;
    if (rows <= 0 || cols % 64 != 0) return std::nullopt;
    if (m.mode == "mxfp4" && m.group == 32 && m.scales->dtype() == mx::uint8)
        return nax_mxfp4_from_quantized_padded(m.weight, *m.scales, align);
    if (m.mode == "affine" && (m.group == 64 || m.group == 128) && m.biases &&
        m.scales->dtype() == mx::bfloat16 && m.biases->dtype() == mx::bfloat16)
        return nax_affine_from_quantized_padded(m.weight, *m.scales, *m.biases, m.group, align);
    return std::nullopt;
}

inline void pack_layer_matrices(LayerWeights& l, int hc_di_align = 64) {
    namespace mx = mlx::core;
    auto gguf_nax = [](Qwen4Matrix& m) {
        if (m.gguf) qwen4_maybe_nax(m);
    };
    auto pack_di = [&](std::optional<Qwen4Matrix>& di) {
        if (!di) return;
        if (!di->gguf && di->bits == 4 && di->scales) di->nax = qwen4_pack_nax_padded(*di, hc_di_align);
        else qwen4_maybe_nax(*di, false);
    };
    l.hc_attn_di = qwen4_pack_matrices({&l.hc_attn_down, &l.hc_attn_inject});
    l.hc_ffn_di = qwen4_pack_matrices({&l.hc_ffn_down, &l.hc_ffn_inject});
    pack_di(l.hc_attn_di);
    pack_di(l.hc_ffn_di);
    qwen4_maybe_nax(l.hc_attn_down, false);
    qwen4_maybe_nax(l.hc_ffn_down, false);
    qwen4_maybe_nax(l.hc_attn_up, false);
    qwen4_maybe_nax(l.hc_ffn_up, false);
    l.router_sh_packed = qwen4_pack_matrices({&l.router, &l.shared_gate_inp});
    if (l.router_sh_packed) l.router_sh_nax = qwen4_pack_nax_padded(*l.router_sh_packed, 32);
    if (!l.router_sh_packed) gguf_nax(l.router);
    l.shared_gu_packed = qwen4_pack_matrices({&l.shared_gate, &l.shared_up});
    if (l.shared_gu_packed && (l.shared_gu_packed->gguf ? qwen4_maybe_nax(*l.shared_gu_packed, true) : qwen4_maybe_nax(*l.shared_gu_packed, false))) {
        l.shared_gate = Qwen4Matrix{mx::array(0.0f)};
        l.shared_up = Qwen4Matrix{mx::array(0.0f)};
    } else {
        qwen4_maybe_nax(l.shared_gate, false);
        qwen4_maybe_nax(l.shared_up, false);
    }
    qwen4_maybe_nax(l.shared_down, true);
    qwen4_pack_nax_experts(l.exps_gate, true);
    qwen4_pack_nax_experts(l.exps_up, true);
    qwen4_pack_nax_experts(l.exps_down, true);
    if (l.full_attn) {
        l.attn_qkv_packed = qwen4_pack_matrices({&*l.attn_q, &*l.attn_k, &*l.attn_v});
        if (l.attn_qkv_packed && qwen4_maybe_nax(*l.attn_qkv_packed)) {
            l.attn_q.reset();
            l.attn_k.reset();
            l.attn_v.reset();
        } else if (!l.attn_qkv_packed) {
            if (l.attn_q) qwen4_maybe_nax(*l.attn_q);
            if (l.attn_k) qwen4_maybe_nax(*l.attn_k);
            if (l.attn_v) qwen4_maybe_nax(*l.attn_v);
        }
        if (l.attn_o) qwen4_maybe_nax(*l.attn_o);
    } else {
        l.gdn_qkvz_packed = qwen4_pack_matrices({&*l.gdn_qkv, &*l.gdn_z});
        if (l.gdn_qkvz_packed && qwen4_maybe_nax(*l.gdn_qkvz_packed)) {
            l.gdn_qkv.reset();
            l.gdn_z.reset();
        } else if (!l.gdn_qkvz_packed) {
            if (l.gdn_qkv) qwen4_maybe_nax(*l.gdn_qkv);
            if (l.gdn_z) qwen4_maybe_nax(*l.gdn_z);
        }
        l.gdn_ab_packed = qwen4_pack_matrices({&*l.gdn_a, &*l.gdn_b});
        if (l.gdn_ab_packed) l.gdn_ab_nax = qwen4_pack_nax_padded(*l.gdn_ab_packed, 128);
        if (l.gdn_a && l.gdn_b) {
            auto fa = mx::astype(dequant_q4matrix_f16(*l.gdn_a), mx::float32);
            auto fb = mx::astype(dequant_q4matrix_f16(*l.gdn_b), mx::float32);
            if (fa.shape(1) % 128 == 0) l.gdn_ab_fp32 = tqllm::mlx_backend::contig_rc(mx::concatenate({fa, fb}, 0));
        }
        if (l.gdn_out) qwen4_maybe_nax(*l.gdn_out);
    }
}

inline size_t q4_system_available_memory() {
#ifdef __APPLE__
    vm_statistics64_data_t vm{};
    mach_msg_type_number_t n = HOST_VM_INFO64_COUNT;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&vm), &n) != KERN_SUCCESS)
        return 0;
    return available_memory(vm.free_count, vm.inactive_count, vm.speculative_count, vm.purgeable_count,
                            vm.external_page_count) *
           size_t(vm_kernel_page_size);
#else
    return 0;
#endif
}

inline Qwen4ExpertBank st_bank(const std::map<std::string, SafeTensor>& index, const Json* qroot, const std::string& module) {
    auto m = st_mat(index, qroot, module);
    const int o = m.weight.shape(1);
    const int k = m.weight.shape(2) * 32 / std::max(1, m.bits);
    return Qwen4ExpertBank{std::move(m.weight), std::move(m.scales), std::move(m.biases),
                           m.group, m.bits, std::move(m.mode), 0, 0, 0, o, k};
}

inline Qwen4ExpertBank quantize_mxfp4_bank(const mlx::core::array& w) {
    namespace mx = mlx::core;
    auto q = mx::quantize(w.dtype() == mx::bfloat16 ? w : mx::astype(w, mx::bfloat16), 32, 4, "mxfp4");
    mx::eval(q);
    return Qwen4ExpertBank{std::move(q[0]), std::move(q[1]), std::nullopt, 32, 4, "mxfp4",
                           0, 0, 0, w.shape(1), w.shape(2)};
}

inline LayerWeights load_st_layer(const std::map<std::string, SafeTensor>& index, const Json* qroot,
                                  const std::string& s, bool is_full, const mlx::core::array& tiled_order,
                                  int gdn_w, int hc, int hidden, int kh, int vh, int dk, int dv, int conv) {
    namespace mx = mlx::core;
    const bool switch_exps = index.count(s + "mlp.switch_mlp.gate_proj.weight") != 0;
    std::optional<Qwen4ExpertBank> eg, eu, ed;
    if (switch_exps) {
        eg = st_bank(index, qroot, s + "mlp.switch_mlp.gate_proj");
        eu = st_bank(index, qroot, s + "mlp.switch_mlp.up_proj");
        ed = st_bank(index, qroot, s + "mlp.switch_mlp.down_proj");
    } else {
        const std::string guk = index.count(s + "mlp.experts.gate_up_proj") ? (s + "mlp.experts.gate_up_proj")
                                                                             : (s + "mlp.experts.gate_up_proj.weight");
        const std::string dnk = index.count(s + "mlp.experts.down_proj") ? (s + "mlp.experts.down_proj")
                                                                          : (s + "mlp.experts.down_proj.weight");
        auto gu = st_read(index, guk);
        const int e = gu.shape(0), ff = gu.shape(1) / 2, k = gu.shape(2);
        eg = quantize_mxfp4_bank(mx::slice(gu, {0, 0, 0}, {e, ff, k}));
        eu = quantize_mxfp4_bank(mx::slice(gu, {0, ff, 0}, {e, 2 * ff, k}));
        ed = quantize_mxfp4_bank(st_read(index, dnk));
    }
    LayerWeights layer{
        is_full,
        mx::reshape(st_norm(index, s + "attn_hyper_connection.hc_norm.weight"), {hc, hidden}),
        mx::reshape(st_norm(index, s + "mlp_hyper_connection.hc_norm.weight"), {hc, hidden}),
        st_mat(index, qroot, s + "attn_hyper_connection.input_mix_weight_down"),
        st_mat(index, qroot, s + "attn_hyper_connection.input_mix_weight_up"),
        st_mat(index, qroot, s + "attn_hyper_connection.block_inject_weight"),
        st_mat(index, qroot, s + "mlp_hyper_connection.input_mix_weight_down"),
        st_mat(index, qroot, s + "mlp_hyper_connection.input_mix_weight_up"),
        st_mat(index, qroot, s + "mlp_hyper_connection.block_inject_weight"),
        std::nullopt, std::nullopt,
        std::nullopt, std::nullopt, std::nullopt, std::nullopt, std::nullopt,
        std::nullopt, std::nullopt, std::nullopt,
        std::nullopt, std::nullopt, std::nullopt, std::nullopt, std::nullopt, std::nullopt, std::nullopt,
        std::nullopt, std::nullopt, std::nullopt, std::nullopt, std::nullopt,
        st_mat(index, qroot, s + "mlp.gate"),
        st_mat(index, qroot, s + "mlp.shared_expert_gate"),
        st_mat(index, qroot, s + "mlp.shared_expert.gate_proj"),
        st_mat(index, qroot, s + "mlp.shared_expert.up_proj"),
        st_mat(index, qroot, s + "mlp.shared_expert.down_proj"),
        std::nullopt, std::nullopt,
        std::move(*eg), std::move(*eu), std::move(*ed),
    };
    if (is_full) {
        layer.attn_q = st_mat(index, qroot, s + "self_attn.q_proj");
        layer.attn_k = st_mat(index, qroot, s + "self_attn.k_proj");
        layer.attn_v = st_mat(index, qroot, s + "self_attn.v_proj");
        layer.attn_o = st_mat(index, qroot, s + "self_attn.o_proj");
        layer.attn_q_norm = st_norm(index, s + "self_attn.q_norm.weight");
        layer.attn_k_norm = st_norm(index, s + "self_attn.k_norm.weight");
        if (index.count(s + "self_attn.indexer.index_qk_proj.weight")) {
            auto w16 = dequant_q4matrix_f16(st_mat(index, qroot, s + "self_attn.indexer.index_qk_proj"));
            auto qn = st_norm(index, s + "self_attn.indexer.q_layernorm.weight");
            auto kn = st_norm(index, s + "self_attn.indexer.k_layernorm.weight");
            mx::eval(w16, qn, kn);
            layer.qsa = QsaLayer{std::move(w16), std::move(qn), kn, kn};
        }
    } else {
        const std::string la = s + "linear_attn.";
        layer.gdn_qkv = qwen4_permute_matrix_rows(st_mat(index, qroot, la + "in_proj_qkv"), kh, vh, dk, 2 * kh * dk);
        layer.gdn_z = qwen4_permute_matrix_rows(st_mat(index, qroot, la + "in_proj_z"), kh, vh, dv, 0);
        layer.gdn_a = qwen4_permute_matrix_rows(st_mat(index, qroot, la + "in_proj_a"), kh, vh, 1, 0);
        layer.gdn_b = qwen4_permute_matrix_rows(st_mat(index, qroot, la + "in_proj_b"), kh, vh, 1, 0);
        layer.gdn_out = qwen4_permute_matrix_cols(st_mat(index, qroot, la + "out_proj"), kh, vh, dv);
        layer.gdn_conv1d = qwen4_permute_rows(st_conv(index, la + "conv1d.weight", gdn_w, conv), kh, vh, dk, 2 * kh * dk);
        layer.gdn_a_neg = mx::negative(mx::exp(mx::take(st_vec(index, la + "A_log"), tiled_order, 0)));
        layer.gdn_dt_bias = mx::take(st_vec(index, la + "dt_bias"), tiled_order, 0);
        layer.gdn_norm = st_vec(index, la + "norm.weight");
        mx::eval(layer.gdn_qkv->weight, layer.gdn_z->weight, layer.gdn_out->weight,
               *layer.gdn_conv1d, *layer.gdn_a_neg, *layer.gdn_dt_bias, *layer.gdn_norm);
    }
    return layer;
}

inline mlx::core::array bf(const mlx::core::array& x) {
    return mlx::core::astype(mlx::core::astype(x, mlx::core::bfloat16), mlx::core::float32);
}

inline mlx::core::array silu(const mlx::core::array& x) {
    return mlx::core::multiply(x, mlx::core::sigmoid(x));
}

inline mlx::core::array tail_slice(const mlx::core::array& x, int axis, int begin, int end) {
    mlx::core::Shape start(x.ndim(), 0), stop = x.shape();
    start[axis] = begin;
    stop[axis] = end;
    return mlx::core::slice(x, start, stop);
}

}  // namespace tqllm::mlx_backend
