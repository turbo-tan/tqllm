// qwen35 engine: loading and allocation. The class is declared in qwen35_engine.hpp.
#include "qwen35_rules.hpp"
#include "qwen35_engine.hpp"
#include "qwen35_lora_map.hpp"
#include "cuda_compat.hpp"
#include "device_free_cuda.hpp"
#include <cstdio>
#include <cstring>

namespace tqllm {
namespace qwen35_detail {

void Qwen35Engine::load_safetensors(const std::string & dir) {
    const auto idx = safetensors_index(dir);
    const std::string P = idx.count("model.language_model.embed_tokens.weight") ? "model.language_model." : "model.";
    const int H = int(cfg.hidden), F = int(cfg.ffn), hd = int(cfg.head_dim);
    const int lk = int(cfg.lin_kheads * cfg.lin_dk), lv = int(cfg.lin_vheads * cfg.lin_dv);
    const int vh = int(cfg.lin_vheads), qkvd = 2 * lk + lv;
    embed = st_mat(idx, P + "embed_tokens.weight", int(cfg.vocab), H);
    out_norm = put_f32(st_f32(idx, P + "norm.weight", H, 1.f));
    lm_head = cfg.tied ? embed : st_mat(idx, "lm_head.weight", int(cfg.vocab), H);
    layer.resize(cfg.layers);
    for (uint32_t l = 0; l < cfg.layers; ++l) {
        const auto p = P + "layers." + std::to_string(l) + ".";
        auto & L = layer[l];
        L = {};
        L.in_norm = put_f32(st_f32(idx, p + "input_layernorm.weight", H, 1.f));
        L.post_norm = put_f32(st_f32(idx, p + "post_attention_layernorm.weight", H, 1.f));
        L.w_gate = st_mat(idx, p + "mlp.gate_proj.weight", F, H);
        L.w_up = st_mat(idx, p + "mlp.up_proj.weight", F, H);
        L.w_down = st_mat(idx, p + "mlp.down_proj.weight", H, F);
        if (cfg.full[l]) {
            L.wq = st_mat(idx, p + "self_attn.q_proj.weight", 2 * int(cfg.heads) * hd, H);
            L.wk = st_mat(idx, p + "self_attn.k_proj.weight", int(cfg.kvheads) * hd, H);
            L.wv = st_mat(idx, p + "self_attn.v_proj.weight", int(cfg.kvheads) * hd, H);
            L.wo = st_mat(idx, p + "self_attn.o_proj.weight", H, int(cfg.heads) * hd);
            L.q_norm = put_f32(st_f32(idx, p + "self_attn.q_norm.weight", hd, 1.f));
            L.k_norm = put_f32(st_f32(idx, p + "self_attn.k_norm.weight", hd, 1.f));
        } else {
            L.w_qkv = st_mat(idx, p + "linear_attn.in_proj_qkv.weight", qkvd, H);
            L.w_z = st_mat(idx, p + "linear_attn.in_proj_z.weight", lv, H);
            L.w_a = st_mat(idx, p + "linear_attn.in_proj_a.weight", vh, H);
            L.w_b = st_mat(idx, p + "linear_attn.in_proj_b.weight", vh, H);
            L.w_out = st_mat(idx, p + "linear_attn.out_proj.weight", H, lv);
            L.conv_w = put_f32(st_f32(idx, p + "linear_attn.conv1d.weight", uint64_t(qkvd) * cfg.conv_k));
            auto a = st_f32(idx, p + "linear_attn.A_log", vh);
            for (auto & v : a) v = -std::exp(v);
            L.neg_a = put_f32(a);
            L.dt_bias = put_f32(st_f32(idx, p + "linear_attn.dt_bias", vh));
            L.gnorm_w = put_f32(st_f32(idx, p + "linear_attn.norm.weight", cfg.lin_dv));
        }
    }
}

void Qwen35Engine::load_gguf(const GgufFile & f) {
    const int H = int(cfg.hidden), F = int(cfg.ffn), hd = int(cfg.head_dim);
    const int lk = int(cfg.lin_kheads * cfg.lin_dk), lv = int(cfg.lin_vheads * cfg.lin_dv);
    const int vh = int(cfg.lin_vheads), qkvd = 2 * lk + lv;
    {
        // Token-embedding lookups have kernels for TQ3_4S / Q6_K / Q8_0 / Q4_K / Q3_K / Q5_K / IQ3_S / IQ4_XS / BF16.
        // Any other GGUF type is dequantized on the host to BF16 once at load;
        // the BF16 table works on both the single-token (gather) and multi-token paths and can go to host memory.
        const auto & et = gt(f, "token_embd.weight");
        const auto ty = et.type;
        const bool lookup_ok = ty == GGML_TQ3_4S || ty == GGML_Q6_K || ty == GGML_Q8_0 || ty == GGML_Q4_K ||
                               ty == GGML_Q3_K || ty == GGML_Q5_K || ty == GGML_IQ3_S || ty == GGML_BF16 ||
                               ty == GGML_F32 || ty == GGML_F16;
        if (lookup_ok) embed = g_mat(f, "token_embd.weight", int(cfg.vocab), H, false);
        else if (ty == GGML_IQ4_XS && !cfg.tied) {
            // raw IQ4_XS rows, read by iq4xs_row / embed_multi_iq4xs (no conversion, same size as on disk)
            if (et.ne.size() != 2 || et.ne[0] != uint64_t(H) || et.ne[1] != uint64_t(cfg.vocab) || H % 256)
                throw std::runtime_error("unexpected shape for token_embd.weight");
            const auto raw = f.read(et);
            embed = {put(raw.data(), raw.size()), GGML_IQ4_XS, int(cfg.vocab), H};
        } else {
            if (et.ne.size() != 2 || et.ne[0] != uint64_t(H) || et.ne[1] != uint64_t(cfg.vocab))
                throw std::runtime_error("unexpected shape for token_embd.weight");
            const auto raw = f.read(et);
            const int64_t n = int64_t(cfg.vocab) * H;
            std::vector<float> emb_f32(static_cast<size_t>(n));
            dequantize_host(ty, raw.data(), emb_f32.data(), n);
            std::vector<char> b(size_t(n) * 2);
            for (int64_t i = 0; i < n; ++i) {
                const __nv_bfloat16 v = __float2bfloat16_rn(emb_f32[size_t(i)]);
                std::memcpy(b.data() + 2 * i, &v, 2);
            }
            std::fprintf(stderr, "tqserve: token_embd.weight type %u has no lookup kernel; dequantized to BF16 (%.2f GB)\n",
                         unsigned(ty), double(b.size()) / 1e9);
            embed = {put(b.data(), b.size()), GGML_BF16, int(cfg.vocab), H};
        }
    }
    out_norm = g_f32(f, "output_norm.weight", H);
    if (cfg.tied) lm_head = embed;  // tied embeddings (Qwen3.5 4B and smaller): no output.weight in the file
    else {
        const auto ht = gt(f, "output.weight").type;  // Q6_K / Q5_K heads stay raw (read through the int8 copy)
        lm_head = g_mat(f, "output.weight", int(cfg.vocab), H, ht != GGML_Q6_K && ht != GGML_Q5_K);
    }
    if (cfg.tied && embed.type == GGML_TQ3_4S) throw std::runtime_error("tied TQ3_4S LM head not supported yet");
    // routed + shared experts of one MoE block (the trunk's layers and the MTP block): router, VRAM / host / split
    // expert matrices, the shared expert fused into the routed launches where its type and shape allow
    auto load_moe = [&](Layer & L, const std::string & p, const std::vector<char> & cold, bool force_host) {
        const int E = int(cfg.expert_count), FE = int(cfg.expert_ff), FS = int(cfg.shared_ff);
        L.router = g_f32(f, p + "ffn_gate_inp.weight", uint64_t(E) * H);
        const int npcie = int(std::count(cold.begin(), cold.end(), char(1))), ncpu_l = int(std::count(cold.begin(), cold.end(), char(2)));
        const auto how = tqllm::qwen35::moe_layer_load(E - npcie - ncpu_l, npcie, ncpu_l, force_host);
        const bool host = how == tqllm::qwen35::MoeLayerLoad::host;
        // the shared expert joins the VRAM experts for decode when its matrices have the experts' type and shape
        // (TQLLM_MOE_FUSE_SHARED=0: off); prefill keeps its dense path
        auto same = [&](const char * sh, const char * ex, int rows, int cols) {
            if (!f.tensors.count(p + sh)) return false;
            const auto & a = gt(f, p + sh);
            const auto & b = gt(f, p + ex);
            return a.type == b.type && a.ne.size() == 2 && a.ne[0] == uint64_t(cols) && a.ne[1] == uint64_t(rows) && FS == FE;
        };
        const bool fuse = !host && same("ffn_gate_shexp.weight", "ffn_gate_exps.weight", FE, H) &&
                          same("ffn_up_shexp.weight", "ffn_up_exps.weight", FE, H) &&
                          same("ffn_down_shexp.weight", "ffn_down_exps.weight", H, FE);
        auto x = [&](const char * sh) { return fuse ? p + sh : std::string(); };
        if (how != tqllm::qwen35::MoeLayerLoad::split) {
            L.ex_gate = g_exps(f, p + "ffn_gate_exps.weight", E, FE, H, host, x("ffn_gate_shexp.weight"));
            L.ex_up = g_exps(f, p + "ffn_up_exps.weight", E, FE, H, host, x("ffn_up_shexp.weight"));
            L.ex_down = g_exps(f, p + "ffn_down_exps.weight", E, H, FE, host, x("ffn_down_shexp.weight"));
            if (fuse) L.sh_slot = E;
        } else {
            std::tie(L.ex_gate, L.cx_gate) = g_exps_split(f, p + "ffn_gate_exps.weight", E, FE, H, cold, x("ffn_gate_shexp.weight"));
            std::tie(L.ex_up, L.cx_up) = g_exps_split(f, p + "ffn_up_exps.weight", E, FE, H, cold, x("ffn_up_shexp.weight"));
            std::tie(L.ex_down, L.cx_down) = g_exps_split(f, p + "ffn_down_exps.weight", E, H, FE, cold, x("ffn_down_shexp.weight"));
            std::vector<int> hs(size_t(E), -1), cs(size_t(E), -1);
            for (int e = 0; e < E; ++e) {
                if (cold[size_t(e)]) cs[size_t(e)] = L.n_cold++;
                else hs[size_t(e)] = L.n_hot++;
            }
            if (fuse) L.sh_slot = L.n_hot;  // after the hot routed experts
            L.hot_slot = static_cast<const int *>(put(hs.data(), hs.size() * sizeof(int)));
            L.cold_slot = static_cast<const int *>(put(cs.data(), cs.size() * sizeof(int)));
            // the CPU set (moe_placement marks it 2): decode leaves it out of the PCIe set and posts it to the CPU threads,
            // which read it in place from cx_* (native K4 / K5 / K6 rows: no second copy; MoeCpuPool::bind_host_layer)
            const int ncpu = int(std::count(cold.begin(), cold.end(), char(2)));
            auto native = [](const Mat & m) { return tqllm::cpu::kq_supported(m.type) && tqllm::cpu::kq_aux_row_bytes(m.type, 256) > 0; };
            if (ncpu && native(L.cx_gate) && native(L.cx_up) && native(L.cx_down)) {
                std::vector<int> dec(cs), cpu(size_t(E), -1);
                for (int e = 0; e < E; ++e)
                    if (cold[size_t(e)] == 2) dec[size_t(e)] = -1, cpu[size_t(e)] = L.n_cpu++;
                L.cold_slot_dec = static_cast<const int *>(put(dec.data(), dec.size() * sizeof(int)));
                L.cpu_slot = static_cast<const int *>(put(cpu.data(), cpu.size() * sizeof(int)));
                moe_cpu_pending.push_back({int(&L - layer.data()), cold});
            }
            if (!L.cold_slot_dec) L.cold_slot_dec = L.cold_slot;
        }
        L.sh_gu = g_cat(f, {{p + "ffn_gate_shexp.weight", FS}, {p + "ffn_up_shexp.weight", FS}}, H);
        if (!L.sh_gu.p) throw std::runtime_error(p + "ffn_{gate,up}_shexp: types cannot be fused");
        L.sh_down = g_mat(f, p + "ffn_down_shexp.weight", H, FS);
        L.sh_gate = g_f32(f, p + "ffn_gate_inp_shexp.weight", H);
        for (const Mat * m : {&L.ex_gate, &L.ex_up, &L.ex_down, &L.cx_gate, &L.cx_up, &L.cx_down})
            check_grouped_expert_format(*m, p);
    };
    const auto mp = "blk." + std::to_string(cfg.layers) + ".";
    // the MTP head loads for --mtp (tqllm::drafters: one drafter per run, never beside DFlash2), and with adaptive residency
    // without it too (qwen35_rules.hpp mtp_head_loaded: the same pool and placement with and without --mtp)
    const auto dr = tqllm::drafters(opt);
    const bool resident = tqllm::qwen35::moe_resident_on(cfg.moe && moe_cpu_wanted(), nslots,
                                                         tqllm::debug_on("moe_resident") && tqllm::debug_int("moe_resident") == 0);
    if (f.tensors.count(mp + "nextn.eh_proj.weight") && tqllm::qwen35::mtp_head_loaded(dr.mtp, resident, dr.dflash)) {
        mtp.present = true;
        mtp.eh_proj = g_mat(f, mp + "nextn.eh_proj.weight", H, 2 * H);
        mtp.enorm = g_f32(f, mp + "nextn.enorm.weight", H);
        mtp.hnorm = g_f32(f, mp + "nextn.hnorm.weight", H);
        mtp.shared_norm = g_f32(f, mp + "nextn.shared_head_norm.weight", H);
        auto & L = mtp.layer;
        L.in_norm = g_f32(f, mp + "attn_norm.weight", H);
        L.post_norm = g_f32(f, mp + "post_attention_norm.weight", H);
        L.w_mix = g_cat(f, {{mp + "attn_q.weight", (cfg.gated_attention ? 2 : 1) * int(cfg.heads) * hd}, {mp + "attn_k.weight", int(cfg.kvheads) * hd},
                            {mp + "attn_v.weight", int(cfg.kvheads) * hd}}, H);
        L.wo = g_mat(f, mp + "attn_output.weight", H, int(cfg.heads) * hd);
        L.q_norm = g_f32(f, mp + "attn_q_norm.weight", hd);
        L.k_norm = g_f32(f, mp + "attn_k_norm.weight", hd);
        if (cfg.moe) load_moe(L, mp, std::vector<char>(size_t(cfg.expert_count), 0), false);  // the MTP block's experts stay in VRAM
        else {
            L.w_gu = g_cat(f, {{mp + "ffn_gate.weight", F}, {mp + "ffn_up.weight", F}}, H);
            L.w_down = g_mat(f, mp + "ffn_down.weight", H, F);
        }
        // Draft vocabulary (llama.cpp map format: header "llama-mtp-vocab-v1 <vocab> <n>", then one id per line).
        if (const char * dv = opt.draft_vocab.c_str(); *dv && opt.draft_model.empty()) {  // DFlash builds its own subset
            std::ifstream in(dv);
            std::string magic;
            uint64_t nv = 0, nd = 0;
            in >> magic >> nv >> nd;
            if (!in || nv != cfg.vocab) throw std::runtime_error(std::string("bad draft vocab file ") + dv);
            const auto & ot = gt(f, "output.weight");
            if (ot.type != GGML_Q6_K) throw std::runtime_error("draft vocab needs a Q6_K LM head");
            const size_t row_bytes = size_t(H) / 256 * 210;
            const auto all = f.read(ot);
            std::vector<char> sub(nd * row_bytes);
            for (uint64_t i = 0; i < nd; ++i) {
                uint32_t id = 0;
                in >> id;
                if (!in || id >= cfg.vocab) throw std::runtime_error("bad id in draft vocab file");
                mtp.draft_ids.push_back(id);
                std::copy(all.begin() + id * row_bytes, all.begin() + (id + 1) * row_bytes, sub.begin() + i * row_bytes);
            }
            // uploaded in allocate() only if the 4-bit head cannot serve the draft vocabulary (frees ~0.2 GB of VRAM
            // for the KV cache and captured graphs when it can)
            mtp_draft_q6k_host = std::move(sub);
        }
    }
    layer.resize(cfg.layers);
    const auto cold_of = cfg.moe ? moe_placement(f) : std::vector<std::vector<char>>();
    for (uint32_t l = 0; l < cfg.layers; ++l) {
        const auto p = "blk." + std::to_string(l) + ".";
        auto & L = layer[l];
        L = {};
        if (!lr_.owns(l)) continue;  // --split layer: another rank's layer
        L.in_norm = g_f32(f, p + "attn_norm.weight", H);
        L.post_norm = g_f32(f, p + (cfg.gated_attention ? "post_attention_norm.weight" : "ffn_norm.weight"), H);
        if (cfg.moe) {
            load_moe(L, p, cold_of[l], int(l) < opt.n_cpu_moe);
        } else {
            L.w_gu = g_cat(f, {{p + "ffn_gate.weight", F}, {p + "ffn_up.weight", F}}, H);
            if (!L.w_gu.p) {
                L.w_gate = g_mat(f, p + "ffn_gate.weight", F, H);
                L.w_up = g_mat(f, p + "ffn_up.weight", F, H);
            }
            L.w_down = g_mat(f, p + "ffn_down.weight", H, F);
        }
        if (cfg.full[l]) {
            L.w_mix = g_cat(f, {{p + "attn_q.weight", (cfg.gated_attention ? 2 : 1) * int(cfg.heads) * hd}, {p + "attn_k.weight", int(cfg.kvheads) * hd},
                                {p + "attn_v.weight", int(cfg.kvheads) * hd}}, H);
        }
        if (cfg.full[l] && !L.w_mix.p) {
            L.wq = g_mat(f, p + "attn_q.weight", (cfg.gated_attention ? 2 : 1) * int(cfg.heads) * hd, H);
            L.wk = g_mat(f, p + "attn_k.weight", int(cfg.kvheads) * hd, H);
            L.wv = g_mat(f, p + "attn_v.weight", int(cfg.kvheads) * hd, H);
        }
        if (cfg.full[l]) {
            L.wo = g_mat(f, p + "attn_output.weight", H, int(cfg.heads) * hd);
            L.q_norm = g_f32(f, p + "attn_q_norm.weight", hd);
            L.k_norm = g_f32(f, p + "attn_k_norm.weight", hd);
        } else {
            L.w_mix = g_cat(f, {{p + "attn_qkv.weight", qkvd}, {p + "attn_gate.weight", lv},
                                {p + "ssm_beta.weight", vh}, {p + "ssm_alpha.weight", vh}}, H);
            const auto bt = gt(f, p + "ssm_beta.weight").type;
            if (!L.w_mix.p && (bt == GGML_BF16 || bt == GGML_F32 || bt == GGML_F16) && gt(f, p + "attn_qkv.weight").type != GGML_BF16 &&
                weight_format(gt(f, p + "attn_qkv.weight").type)) {
                L.w_mix = g_cat(f, {{p + "attn_qkv.weight", qkvd}, {p + "attn_gate.weight", lv}}, H);
                L.w_ba = g_cat(f, {{p + "ssm_beta.weight", vh}, {p + "ssm_alpha.weight", vh}}, H);
                if (!L.w_mix.p || L.w_ba.type != GGML_BF16) throw std::runtime_error("W4A16: unexpected Gated DeltaNet types");
            }
            if (!L.w_mix.p) {
                L.w_qkv = g_mat(f, p + "attn_qkv.weight", qkvd, H);
                L.w_z = g_mat(f, p + "attn_gate.weight", lv, H);
                L.w_a = g_mat(f, p + "ssm_alpha.weight", vh, H);
                L.w_b = g_mat(f, p + "ssm_beta.weight", vh, H);
            }
            L.w_out = g_mat(f, p + "ssm_out.weight", H, lv);
            L.conv_w = g_f32(f, p + "ssm_conv1d.weight", uint64_t(qkvd) * cfg.conv_k);
            L.neg_a = g_f32(f, p + "ssm_a", vh);
            L.dt_bias = g_f32(f, p + "ssm_dt.bias", vh);
            L.gnorm_w = g_f32(f, p + "ssm_norm.weight", cfg.lin_dv);
        }
    }
    qsa_load(f);
}

LoraTarget Qwen35Engine::layer_target(const std::string & name, int & l) const {
    l = -1;
    char kind[64] = {};
    int n = -1;
    if (std::sscanf(name.c_str(), "blk.%d.%63[^.].weight", &n, kind) != 2 || n < 0 || n >= int(cfg.layers) ||
        name != "blk." + std::to_string(n) + "." + kind + ".weight")
        return {};
    l = n;
    const Layer & L = layer[size_t(l)];
    const bool full = cfg.full[size_t(l)];
    GdnRows gdn{GdnRows::none, int(2 * cfg.lin_kheads * cfg.lin_dk + cfg.lin_vheads * cfg.lin_dv), int(cfg.lin_vheads * cfg.lin_dv),
                int(cfg.lin_vheads)};
    if (!full && L.w_mix.p) gdn.stack = L.w_ba.p ? GdnRows::split : GdnRows::all;
    // the load stacks ffn_gate + ffn_up into w_gu, attn_q + attn_k + attn_v into w_mix, and a linear-attention layer's
    // qkv + z + beta + alpha into w_mix, in that order, when the formats allow
    return lora_target(kind, full, cfg.gated_attention, int(cfg.heads), int(cfg.kvheads), int(cfg.head_dim), int(cfg.ffn),
                       L.w_gu.p != nullptr, full && L.w_mix.p != nullptr, gdn);
}

// a base matrix read in place by the tqSense embedding mode: an I8H layer matrix (a row range of a stack) or the raw Q8_0
// token table
bool Qwen35Engine::weight_view(const std::string & name, WeightView & out) const {
    if (name == "token_embd.weight") {
        if (embed.type != GGML_Q8_0 || !embed.p) return false;
        out = {WeightView::Q8_0, embed.p, nullptr, int(cfg.vocab), int(cfg.hidden)};
        return true;
    }
    int l = -1;
    const LoraTarget tg = layer_target(name, l);
    if (l < 0) return false;
    const Mat * m = target_mat(layer[size_t(l)], tg);
    if (!m || !m->p || m->type != TYPE_I8H || !m->aux || m->cols % 16) return false;
    const int row0 = tg.rows ? tg.row0 : 0, rows = tg.rows ? tg.rows : m->rows;
    out = {WeightView::I8H, static_cast<const int8_t *>(m->p) + size_t(row0) * m->cols,
           static_cast<const __half *>(m->aux) + size_t(row0) * (m->cols / 16), rows, m->cols};
    return true;
}

// the loaded matrix a layer tensor of kind `tg` lives in (its rows there: tg.row0 / tg.rows, 0 = all), or null
const Mat * Qwen35Engine::target_mat(const Layer & L, const LoraTarget & tg) {
    switch (tg.which) {
        case LoraTarget::AttnOutput: return &L.wo;
        case LoraTarget::SsmOut: return &L.w_out;
        case LoraTarget::FfnDown: return &L.w_down;
        case LoraTarget::FfnGate: return tg.fused ? &L.w_gu : &L.w_gate;
        case LoraTarget::FfnUp: return tg.fused ? &L.w_gu : &L.w_up;
        case LoraTarget::AttnQ: return tg.fused ? &L.w_mix : &L.wq;
        case LoraTarget::AttnK: return tg.fused ? &L.w_mix : &L.wk;
        case LoraTarget::AttnV: return tg.fused ? &L.w_mix : &L.wv;
        case LoraTarget::GdnQkv: return tg.fused ? &L.w_mix : &L.w_qkv;
        case LoraTarget::GdnZ: return tg.fused ? &L.w_mix : &L.w_z;
        case LoraTarget::GdnBeta: return tg.in_ba ? &L.w_ba : tg.fused ? &L.w_mix : &L.w_b;
        case LoraTarget::GdnAlpha: return tg.in_ba ? &L.w_ba : tg.fused ? &L.w_mix : &L.w_a;
        case LoraTarget::None: break;
    }
    return nullptr;
}

// Runtime LoRA adapters: a tqSense file's causal modes (tqsense.hpp) as adapters 0 .. k-1, then the --lora files. A in each
// matrix's input basis (a rotated format reads x rotated per block, so A x = (A R^T)(R x): the rows of A take the same
// rotation as an activation), B with the scale folded in (alpha / rank for a file; a mode's B carries its own); both 16-bit
void Qwen35Engine::load_lora(const GgufFile * f) {
    std::vector<TqSenseMode> modes;
    if (f)
        for (auto & m : tqsense_modes(*f))
            if (m.kind == "causal") modes.push_back(std::move(m));
    if (opt.lora.empty() && modes.empty()) return;
    const char * what = modes.empty() ? "--lora" : "tqSense modes";
    if (!fmt_target) throw std::invalid_argument(std::string(what) + " need a quantized GGUF model (the verify path)");
    if (cfg.moe) throw std::invalid_argument(std::string(what) + ": dense Qwen3.5 / 3.8 models only so far");
    const int nmodes = int(modes.size());
    lora_n = nmodes + int(opt.lora.size());
    auto upload = [&](const void * h, size_t bytes) {
        Buf d(bytes);
        ck(cudaMemcpy(d.p, h, bytes, cudaMemcpyHostToDevice));
        return d;
    };
    std::vector<float> init(static_cast<size_t>(lora_n), 0.f);  // modes start at 0 (base); files at their --lora scale
    for (int i = 0; i < lora_n; ++i) {
        const bool is_mode = i < nmodes;
        const std::string label = is_mode ? "tqSense mode " + modes[size_t(i)].name : "--lora " + opt.lora[size_t(i - nmodes)];
        LoraFile lf;
        std::vector<std::string> names;
        if (is_mode) {
            for (const auto & kv : modes[size_t(i)].lora) names.push_back(kv.first);
        } else {
            lf = lora_read(opt.lora[size_t(i - nmodes)]);
            for (const auto & kv : lf.tensors) names.push_back(kv.first);
            init[size_t(i)] = opt.lora_init(size_t(i - nmodes));
        }
        int rlo = 1 << 30, rhi = 0, rotated = 0;
        for (const auto & name : names) {
            const LoraTensor t = is_mode ? tqsense_lora(*f, modes[size_t(i)], name) : std::move(lf.tensors.at(name));
            int l = -1;
            const LoraTarget tg = layer_target(name, l);
            if (l < 0) throw std::invalid_argument(label + ": " + name + " is not a layer matrix of this model");
            // sizes over every rank's matrices, so all ranks agree on the scratch buffer and the log line
            rlo = std::min(rlo, t.rank), rhi = std::max(rhi, t.rank);
            lora_cmax = std::max(lora_cmax, t.cols);
            if (l < int(cfg.layers) && !lr_.owns(l)) continue;  // --split layer: another rank's layer
            const Layer & L = layer[size_t(l)];
            const Mat * m = target_mat(L, tg);
            // the verify path runs the linear-attention input projections only from the one [qkv | z | beta | alpha] stack
            // (mix_mm -> mm_h)
            if (m && (tg.which == LoraTarget::GdnQkv || tg.which == LoraTarget::GdnZ || tg.which == LoraTarget::GdnBeta ||
                      tg.which == LoraTarget::GdnAlpha) && (m != &L.w_mix || L.w_ba.p))
                throw std::invalid_argument(label + ": " + name + ": linear-attention input adapters need the four projections "
                                            "stacked in one matrix of one format (this model keeps them apart)");
            const int row0 = tg.row0;
            int rows = tg.rows;
            if (!m)
                throw std::invalid_argument(label + ": " + name +
                                            ": adapters on attn_q / attn_k / attn_v / attn_output, attn_qkv / attn_gate / ssm_beta / "
                                            "ssm_alpha / ssm_out and ffn_gate / ffn_up / ffn_down are supported");
            if (!m->p) throw std::invalid_argument(label + ": the model has no " + name);
            if (!rows) rows = m->rows;
            if (t.rows != rows || t.cols != m->cols)
                throw std::invalid_argument(label + ": " + name + " is " + std::to_string(t.rows) + " x " +
                                            std::to_string(t.cols) + ", the model's " + std::to_string(rows) + " x " +
                                            std::to_string(m->cols));
            if (t.rank > tqllm_cuda::kLoraMaxRank || t.cols % 2)
                throw std::invalid_argument(label + ": " + name + ": rank above " +
                                            std::to_string(tqllm_cuda::kLoraMaxRank) + " or odd column count");
            const Basis bs = m->fmt ? m->fmt->basis() : Basis::Plain;
            std::vector<float> a = t.a, b = t.b;
            const float fb = is_mode ? 1.f : lora_factor(lf.alpha, t.rank);
            if (fb != 1.f) for (float & v : b) v *= fb;
            if (bs != Basis::Plain) {  // the engine's own input rotation on the rows of A (BF16 in, FP16 out), power-of-2 scaled
                float mx = 0.f;
                for (float v : a) mx = std::max(mx, std::fabs(v));
                if (mx > 0.f) {
                    int e = 0;
                    std::frexp(mx, &e);
                    const float up = std::ldexp(1.f, 8 - e), down = 1.f / up;  // max |a| x up in [128, 256)
                    std::vector<bf16> hb(a.size());
                    for (size_t j = 0; j < a.size(); ++j) hb[j] = __float2bfloat16(a[j] * up);
                    Buf db = upload(hb.data(), hb.size() * 2), dh(a.size() * 2);
                    prep_input(bs, db.as<bf16>(), dh.as<__half>(), t.cols, t.rank);
                    std::vector<__half> hh(a.size());
                    ck(cudaMemcpyAsync(hh.data(), dh.p, hh.size() * 2, cudaMemcpyDeviceToHost, stream));
                    sync_ck();
                    for (size_t j = 0; j < a.size(); ++j) a[j] = __half2float(hh[j]) * down;
                }
                ++rotated;
            }
            LoraPiece p;
            p.adapter = i;
            p.rank = t.rank;
            p.row0 = row0;
            p.rows = rows;
            {
                std::vector<__half> ah(a.size()); std::vector<bf16> bh(b.size());
                for (size_t j = 0; j < a.size(); ++j) ah[j] = __float2half(a[j]);
                for (size_t j = 0; j < b.size(); ++j) bh[j] = __float2bfloat16(b[j]);
                p.a16 = upload(ah.data(), ah.size() * 2); p.b16 = upload(bh.data(), bh.size() * 2);
            }
            lora_of[m].push_back(std::move(p));
        }
        int values = 0;
        if (is_mode) {  // the mode's own small tensors: the engine switches the GDN output norm per slot
            const TqSenseMode & md = modes[size_t(i)];
            for (const auto & kv : md.values) {
                int l = -1;
                char kind[64] = {};
                if (std::sscanf(kv.first.c_str(), "blk.%d.%63s", &l, kind) != 2 || l < 0 || l >= int(cfg.layers) ||
                    std::string(kind) != "ssm_norm.weight" || cfg.full[size_t(l)])
                    throw std::invalid_argument(label + ": its own " + kv.first +
                                                ": this engine switches only the linear-attention output norms (ssm_norm) per mode");
                if (!lr_.owns(l)) continue;  // --split layer: another rank's layer
                Layer & L = layer[size_t(l)];
                if (L.gnorm_alt) throw std::invalid_argument(label + ": another mode already has its own " + kv.first);
                if (basis_ == Basis::Tq3Rot32)
                    throw std::invalid_argument(label + ": per-mode output norms are not wired for the TQ3 rotated basis");
                const auto v = tqsense_value(*f, md, kv.first);
                if (v.size() != size_t(cfg.lin_dv)) throw std::invalid_argument(label + ": " + kv.first + " has " + std::to_string(v.size()) + " values");
                lora_vals.push_back(upload(v.data(), v.size() * 4));
                L.gnorm_alt = lora_vals.back().as<float>();
                L.gnorm_adapter = i;
                ++values;
            }
        }
        lora_rmax = std::max(lora_rmax, rhi);
        if (names.empty()) rlo = rhi = 0;
        std::fprintf(stderr, "tqllm: LoRA %d: %s, %zu matrices (%d in a rotated basis), rank %d%s%s%s, scale %g%s\n", i,
                     label.c_str(), names.size(), rotated, rlo, rlo == rhi ? "" : "..", rlo == rhi ? "" : std::to_string(rhi).c_str(),
                     values ? (", " + std::to_string(values) + " own output norms").c_str() : "", double(init[size_t(i)]),
                     is_mode || opt.lora_init_without_apply ? " (until a request sets it)" : "");
    }
    lora_slot.assign(size_t(nslots), init);
    std::vector<float> all;
    for (int s = 0; s < nslots; ++s) all.insert(all.end(), init.begin(), init.end());
    d_lscale = upload(all.data(), all.size() * 4);
}

// QSA indexers (tools/qsa_indexer_gguf.py + gguf_add.py): all full-attention layers or none
void Qwen35Engine::qsa_load(const GgufFile & f) {
    using namespace tqllm_cuda;
    const int H = int(cfg.hidden);
    if (!cfg.gated_attention || cfg.moe || H % 256) return;
    for (uint32_t l = 0; l < cfg.layers; ++l) {
        if (!cfg.full[l]) continue;
        const auto p = "blk." + std::to_string(l) + ".";
        if (!f.tensors.count(p + "qsa_q.weight")) {
            qsa.layer.clear();
            return;
        }
        std::vector<char> w;
        for (const auto & [name, rows] : {std::pair<const char *, int>{"qsa_q.weight", kQsa27Heads * kQsa27Dim}, {"qsa_k.weight", kQsa27Dim}}) {
            const auto & t = gt(f, p + name);
            if (t.type != GGML_F16 || t.ne.size() != 2 || t.ne[0] != uint64_t(H) || t.ne[1] != uint64_t(rows))
                throw std::runtime_error(p + name + ": expected F16 [" + std::to_string(rows) + ", " + std::to_string(H) + "]");
            const auto raw = f.read(t);
            w.insert(w.end(), raw.begin(), raw.end());
        }
        QsaLayer q;
        q.w = static_cast<const __half *>(put(w.data(), w.size()));
        q.q_norm = g_f32(f, p + "qsa_q_norm.weight", kQsa27Dim);
        q.k_norm = g_f32(f, p + "qsa_k_norm.weight", kQsa27Dim);
        q.block_norm = g_f32(f, p + "qsa_k_block_norm.weight", kQsa27Dim);
        qsa.layer.push_back(std::move(q));
    }
    qsa.file_from = int(f.num("qwen35.qsa.sparse_from", 0));
}

void Qwen35Engine::qsa_setup() {
    using namespace tqllm_cuda;
    if (const char * note = qsa_missing_note(opt.qsa_from, !qsa.layer.empty())) std::fprintf(stderr, "tqllm: WARN: %s\n", note);
    if (qsa.layer.empty()) return;
    qsa.from = qsa_cuda_from(opt.qsa_from);
    const char * why = nullptr;
    ensure_mq_split();
    if (opt.qsa_from < 0) why = "QSA is opt-in on CUDA (--qsa-from N, e.g. 49152)";
    else if (qsa.from == 0) why = "--qsa-from off";
    else if (nslots != 1) why = "more than one slot";
    else if (tp_) why = "--split layer";
    else if (!kvf->qsa_ok() || !(kvf->qsa_one_part() || chain2) || cfg.head_dim != 256 || cfg.heads / cfg.kvheads > 8)
        why = "this KV format has no QSA rows";
    else if (kv_staged && !kvf->qsa_host_ok()) why = "this KV format cannot read its staged host KV tail in place";
    else if (opt.kv_compact > 0) why = "--kv-compact";
    else if (int64_t(context_) <= qsa.from + 64) why = nullptr;  // no row can reach `from`: nothing to say
    if (why || int64_t(context_) <= qsa.from + 64) {
        if (why) std::fprintf(stderr, "tqllm: QSA indexers in the file, attention stays dense: %s\n", why);
        return;
    }
    qsa.max_blocks = int(context_ / kQsa27Block);
    const size_t H = cfg.hidden;
    for (auto & q : qsa.layer) {
        q.tok = std::make_unique<HostBuf>(size_t(context_) * kQsa27Dim * 2);
        q.blocks = Buf(size_t(qsa.max_blocks) * kQsa27Dim * 4);
    }
    qsa.xu = Buf(size_t(std::max(NBUF, NVER)) * H * 2);
    qsa.proj = Buf(std::max(size_t(NBUF) * kQsa27Dim, size_t(NVER) * kQsa27Rows) * 4);
    qsa.q = Buf(size_t(NVER) * kQsa27Heads * kQsa27Dim * 4);
    qsa.bits = Buf(size_t(NVER) * qsa.max_blocks * 4);
    qsa.sel = Buf(size_t(NVER) * kQsa27Pick * 4);
    qsa.mass = Buf(size_t(cfg.heads) * 3 * 4);
    if (kv_staged) {
        qsa.tail_off = Buf(2 * sizeof(int64_t)), ck(cudaMemset(qsa.tail_off.p, 0, 2 * sizeof(int64_t)));
        qsa.mark = Buf((size_t(qsa.max_blocks) + 1) * sizeof(int));
        ck(cudaMemset(qsa.mark.p, 0xff, size_t(qsa.max_blocks) * sizeof(int)));
        ck(cudaMemset(static_cast<int *>(qsa.mark.p) + qsa.max_blocks, 0, sizeof(int)));
    }
    qsa.mass_left = kvf->compressed() ? 0 : tqllm::debug_int("qsa_mass");  // the report reads BF16 keys
    qsa.on = true;
    if (opt.exact)
        std::fprintf(stderr, "tqllm: WARN: --exact on with a QSA file: rows past %d keys attend sparsely, so the text differs from dense "
                     "attention (spec output still equals plain decoding); --qsa-from off keeps attention dense\n", qsa.from);
    std::fprintf(stderr, "tqllm: QSA: verify rows past %d keys attend to their top %d key blocks + the recent keys "
                 "(%.2f GB of block keys on the device, %.2f GB of token keys in host memory)\n", qsa.from, kQsa27Pick,
                 double(qsa.layer.size()) * qsa.max_blocks * kQsa27Dim * 4 / 1e9, double(qsa.layer.size()) * context_ * kQsa27Dim * 2 / 1e9);
}

void Qwen35Engine::alloc_seq_state() {
    const size_t lk = size_t(cfg.lin_kheads) * cfg.lin_dk, lv = size_t(cfg.lin_vheads) * cfg.lin_dv;
    const KvStorePolicy * kvs = kv_store_policy(opt.kv_store);
    if (!kv_pool) {  // first slot: one pool for every slot
        if (std::string(kvs->name()) != "flat")
            throw std::runtime_error(std::string("--kv-store ") + kvs->name() + ": the attention kernels read flat KV only so far");
        int attn_layers = 0;  // --split layer: only this rank's attention layers get pool pages
        for (uint32_t l = lr_.lo; l < lr_.hi; ++l) attn_layers += cfg.full[l] ? 1 : 0;
        kv_mem = make_cuda_kv_memory(stream);
        const int64_t host = std::min<int64_t>(std::max(0L, opt.kv_host), context_);
        // staged: the newest positions stay in a device window (>= 2048: a prefill chunk plus a verify block always
        // fit), old ones move to host and are copied back per layer; the single-token step path reads uncompressed
        // KV without the copies, so staging needs a compressed format
        const bool staged = host && opt.kv_stage && nslots == 1 && kvf->compressed();
        KvGeometry g{attn_layers, size_t(kv_row_bytes(true)), size_t(kv_row_bytes(false)), kvs->page(context_),
                     host ? std::max<int64_t>(int64_t(context_) - host, staged ? 2048 : 0) : -1, staged};
        kv_pool = std::make_unique<KvPool>(*kv_mem, g, nslots, 0);
        kv_staged = staged && kv_pool->bytes(KvTier::host) > 0;
        if (kv_staged) {
            d_stage_bytes = Buf(2 * sizeof(int64_t));
            ck(cudaMemsetAsync(d_stage_bytes.p, 0, 2 * sizeof(int64_t), stream));
            stage_dummy_dev = Buf(16);
            if (!stage_dummy_host) ck(cudaHostAlloc(&stage_dummy_host, 16, cudaHostAllocDefault));
            ck(cudaStreamCreateWithFlags(&kv_side, cudaStreamNonBlocking));
            ck(cudaEventCreateWithFlags(&kv_fork, cudaEventDisableTiming));
            for (auto * e : {&kv_ready[0], &kv_ready[1], &kv_done[0], &kv_done[1]})
                ck(cudaEventCreateWithFlags(e, cudaEventDisableTiming));
            int sms = 0;
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
            kv_blocks = 4 * sms;
        }
        // staged (old KV in host memory) or device-resident (all KV on the GPU: old blocks compacted in place,
        // attention reads stand-ins + the exact positions after them)
        const bool cmp_dev = !host && nslots == 1;
        cmp_fits = (kv_staged || cmp_dev) && opt.kv_compact > 0 && kvf->compact_ok();
        kv_cmp = cmp_fits && (opt.kv_compact_idle || opt.kv_compact_turn);
        if (cmp_fits && !kv_cmp)
            std::fprintf(stderr, "tqllm: --kv-compact: no compaction between requests with --peer, so no memory is taken for it\n");
        if (opt.kv_compact > 0 && !cmp_fits)
            std::fprintf(stderr, "tqllm: --kv-compact needs one slot (all KV on the GPU or the staged host tail) and tq3 or tcq3/tcq2 KV; off\n");
        const int64_t cmp_span = kv_staged ? host : std::max<int64_t>(0, int64_t(context_) - kCmpWindow);
        if (kv_cmp) {
            // middle layers [A/4, 5A/8) at half the ratio: attention-output error at 8x on Qwen3.5-9B was +29..49 %
            // there against +3..16 % at either end
            for (int a = 0; a < attn_layers; ++a)
                cmp_r.push_back(4 * a >= attn_layers && 8 * a < 5 * attn_layers ? std::max(2, opt.kv_compact / 2) : opt.kv_compact);
            const int r_min = *std::min_element(cmp_r.begin(), cmp_r.end());
            cmp_max = cmp_span;
            const size_t kvh = cfg.kvheads, hdz = cfg.head_dim;
            size_t sb = 0;
            for (int a = 0; a < attn_layers; ++a) {
                const size_t rows = size_t(cmp_span / cmp_r[size_t(a)] + 1);
                q_ring.emplace_back(size_t(kRing) * cfg.heads * hdz * 2);
                cmp_k.emplace_back(rows * kvh * sizeof(tqllm_cuda::KvStandIn256));
                cmp_v.emplace_back(rows * kvh * sizeof(tqllm_cuda::KvStandIn256));
                cmp_b.emplace_back(rows * kvh * 4);
                sb += rows * kvh * (2 * sizeof(tqllm_cuda::KvStandIn256) + 4);
            }
            d_cmp_i = Buf((1 + size_t(attn_layers)) * sizeof(int));
            d_stage_off = Buf(2 * sizeof(int64_t));
            ck(cudaMemsetAsync(d_cmp_i.p, 0, (1 + size_t(attn_layers)) * sizeof(int), stream));
            ck(cudaMemsetAsync(d_stage_off.p, 0, 2 * sizeof(int64_t), stream));
            for (int a = 0; a < attn_layers; ++a)
                cmp_seg.push_back({d_cmp_i.as<int>(), cmp_k[size_t(a)].as<tqllm_cuda::KvStandIn256>(),
                                   cmp_v[size_t(a)].as<tqllm_cuda::KvStandIn256>(), cmp_b[size_t(a)].as<float>(),
                                   d_cmp_i.as<int>() + 1 + a});
            // row-split partials of the stand-in kernel (verify blocks; prefill chunks use one split)
            cmp_split = Buf(tqllm_cuda::kv_compact_split_floats(NVER, int(cfg.heads)) * sizeof(float));
            for (auto & sg : cmp_seg) sg.split_buf = cmp_split.as<float>(), sg.split_cap = NVER * int(cfg.heads) * 32;
            cmp_scratch = Buf(tqllm_cuda::kv_compact_scratch_bytes(kCmpBlock, kRing * int(cfg.heads / cfg.kvheads),
                                                                   kCmpBlock / r_min, int(kvh)));
            if (cusolverDnCreate(&solver) != CUSOLVER_STATUS_SUCCESS) throw std::runtime_error("cuSOLVER init failed");
            std::fprintf(stderr, "tqllm: TqCache compaction %dx (%dx in the middle layers): %.2f GB of stand-ins\n",
                         opt.kv_compact, r_min, sb / 1e9);
        }
        if (host)
            std::fprintf(stderr, "tqllm: KV: %s %lld of %u positions per sequence in host memory (%.2f GB host, %.2f GB device)\n",
                         kv_staged ? "oldest" : "last", (long long)host, context_,
                         double(kv_pool->bytes(KvTier::host)) / 1e9, double(kv_pool->bytes(KvTier::device)) / 1e9);
    }
    kv_seq = kvs->make(*kv_pool, context_);
    if (!kv_seq->reserve(context_)) throw std::runtime_error("out of memory");
    // indexed by every attention / recurrent layer; another rank's layers (--split layer) get empty entries
    for (uint32_t l = 0, a = 0; l < cfg.layers; ++l) {
        const bool own = lr_.owns(l);
        if (cfg.full[l]) {
            key_cache.push_back({own ? kv_seq->base(int(a), true) : nullptr});
            value_cache.push_back({own ? kv_seq->base(int(a), false) : nullptr});
            a += own ? 1 : 0;
        } else {
            for (int sl = 0; sl < NSLOT; ++sl) conv_state.emplace_back(own ? size_t(cfg.conv_k - 1) * (2 * lk + lv) * 2 : 0);
            rec_state.emplace_back(own ? rec_bytes() : 0);  // one buffer, updated in place (see gdn_whole)
        }
    }
}

void Qwen35Engine::allocate() {
    const size_t H = cfg.hidden, F = cfg.ffn, hd = cfg.head_dim;
    const size_t lk = size_t(cfg.lin_kheads) * cfg.lin_dk, lv = size_t(cfg.lin_vheads) * cfg.lin_dv;
    // 8H: the DFlash fc input (allocate runs before load_dflash): only with a drafter, ~200 MiB of prefill buffers at -ub 4096
    const size_t widest = std::max({H, F, lv, size_t(cfg.heads) * hd, 2 * H, opt.draft_model.empty() ? size_t(0) : 8 * H});
    {
        size_t tot = 0;
        const size_t fr = device_free_bytes(&tot);
        const int attn_layers = int(std::count(cfg.full.begin(), cfg.full.end(), true));
        const int64_t dev_pos = int64_t(context_) - std::min<int64_t>(std::max(0L, opt.kv_host), context_);
        const size_t kv_dev = size_t(attn_layers) * size_t(dev_pos) * size_t(kv_row_bytes(true) + kv_row_bytes(false));
        NPF = NBUF = split_min(prefill_chunk(int64_t(context_), tot, fr, kv_dev));  // GB10 prefill 8K: 650 -> 1135 tok/s
        prefill_room = fr > kv_dev ? fr - kv_dev : 0;
    }
    if (opt.ubatch) NPF = NBUF = std::max(NVER, opt.ubatch);
    std::fprintf(stderr, "tqllm: prefill chunk %d tokens (%.2f GB free after the KV cache)\n", NPF, prefill_room / 1073741824.0);
    // A trained draft block can be wider than the requested prefill micro-batch or verify capacity.
    if (!opt.draft_model.empty()) NBUF = std::max(NBUF, 16 * nslots);
    x = Buf(H * 2);
    norm = Buf(H * 2);
    resid = Buf(H * 2);
    mix = Buf(H * 2);
    gate = Buf(F * 2);
    up = Buf(F * 2);
    act = Buf(F * 2);
    xq = Buf(widest);
    xs = Buf(widest / 32 * 4);
    xf = Buf(H * 4);
    part_x = Buf((H + 255) / 256 * 4);
    part_m = Buf((H + 255) / 256 * 4);
    amax = Buf(2048 * 4);
    logits_buf = Buf(size_t(cfg.vocab) * 4);
    token = Buf(sizeof(uint32_t));
    part = Buf(size_t(cfg.gated_attention ? tqllm_cuda::attention_partial_floats(int(cfg.heads), int(context_), int(hd))
                                         : tqllm_cuda::attention_gen_partial_floats(int(cfg.heads), int(context_), 1)) * 4);
    t_in = Buf(std::max({2 * lk + 2 * lv + 2 * size_t(cfg.lin_vheads), 2 * size_t(cfg.heads) * hd + 2 * size_t(cfg.kvheads) * hd, 2 * F}) * 2);
    t_qg = Buf(2 * cfg.heads * hd * 2);
    t_q = Buf(cfg.heads * hd * 2);
    t_k = Buf(cfg.kvheads * hd * 2);
    t_v = Buf(cfg.kvheads * hd * 2);
    t_o = Buf(cfg.heads * hd * 2);
    t_qkv = Buf((2 * lk + lv) * 2);
    t_qkvc = Buf((2 * lk + lv) * 2);
    t_z = Buf(lv * 2);
    t_a = Buf(cfg.lin_vheads * 2);
    t_b = Buf(cfg.lin_vheads * 2);
    t_core = Buf(lv * 2);
    t_gn = Buf(lv * 2);
    alloc_seq_state();
    const size_t mix_rows = std::max(2 * lk + 2 * lv + 2 * size_t(cfg.lin_vheads),
                                     2 * size_t(cfg.heads) * hd + 2 * size_t(cfg.kvheads) * hd);
    v_x = Buf(NBUF * H * 2);
    v_m = Buf(NBUF * H * 2);
    v_r = Buf(NBUF * H * 2);
    v_np = Buf(NBUF * H * 2);
    v_in = Buf(NBUF * std::max(mix_rows, 2 * F) * 2);
    v_o = Buf(NBUF * std::max(size_t(cfg.heads) * hd, lv) * 2);
    v_core = Buf(NBUF * lv * 2);
    v_act = Buf(NBUF * F * 2);
    v_xh = Buf(NBUF * widest * 2);
    xh_cols = widest;
    if (cfg.moe) {
        const size_t K = cfg.expert_used, FE = cfg.expert_ff;
        moe_logits = Buf(NBUF * (cfg.expert_count + 1) * 4);
        moe_ids = Buf(NBUF * K * sizeof(int));
        moe_counts = Buf(cfg.expert_count * sizeof(int));
        moe_groups = Buf(NBUF * cfg.expert_count * sizeof(int));
        moe_xids = Buf(NBUF * (K + 1) * sizeof(int));
        if (opt.moe_host_mb > 0) {
            moe_hot_ids = Buf(NBUF * (K + 1) * sizeof(int)); moe_cold_ids = Buf(NBUF * (K + 1) * sizeof(int));
            moe_counts2 = Buf(cfg.expert_count * sizeof(int)); moe_groups2 = Buf(NBUF * cfg.expert_count * sizeof(int));
            alloc_moe_stage();
            alloc_moe_cache();
            alloc_moe_cpu();
        }
        if (const char * pf = tqllm::debug_cstr("moe_profile")) {
            moe_prof_path = pf; moe_prof = Buf(size_t(cfg.layers) * cfg.expert_count * 8);
            ck(cudaMemset(moe_prof.p, 0, size_t(cfg.layers) * cfg.expert_count * 8));
        }
        moe_weights = Buf(NBUF * K * 4);
        moe_shared_weights = Buf(NBUF * 4);
        moe_gate = Buf(NBUF * (K + 1) * FE * 2);
        moe_up = Buf(NBUF * (K + 1) * FE * 2);
        moe_act = Buf(NBUF * (K + 1) * FE * 2);
        moe_out = Buf(NBUF * (K + 1) * H * 2);
        moe_shared = Buf(NBUF * H * 2);
        {  // verify-block dedup maps (ffn_block): routed slot ids are the expert ids, the shared expert one past them
            std::vector<int> iota(cfg.expert_count + 2);
            for (size_t i = 0; i < iota.size(); ++i) iota[i] = int(i);
            moe_iota = Buf(iota.size() * sizeof(int));
            ck(cudaMemcpy(moe_iota.p, iota.data(), iota.size() * sizeof(int), cudaMemcpyHostToDevice));
            moe_dgu = Buf(size_t(kMoeDedupMax) * tqllm_cuda::kDedupStride * sizeof(int));
            moe_ddn = Buf(size_t(kMoeDedupMax) * tqllm_cuda::kDedupStride * sizeof(int));
        }
    }
    v_xf = Buf(NBUF * H * 4);
    v_px = Buf(NBUF * ((H + 255) / 256) * 4);
    v_pm = Buf(NBUF * ((H + 255) / 256) * 4);
    v_logits = Buf(size_t(std::max(NVER, NVER * nslots)) * cfg.vocab * 4);  // batched verify: head over every slot
    NB = NVER * nslots;  // columns of one batched verify (every slot drafting NVER - 1)
    if (NB > NBUF) throw std::runtime_error("too many slots for the column buffers (TQLLM_PREFILL_BUF)");
    v_tok = Buf(size_t(NB) * 4);
    s_id = Buf(size_t(NB) * 16 * 4);
    s_lg = Buf(size_t(NB) * 16 * 4);
    s_scr = Buf(size_t(NB) * 64 * 16 * 8);
    hs.init(lm_head.rows, int(cfg.hidden), NB, head_fp(), head4s.p, stream);
    v_amax = Buf(size_t(NB) * 128 * 8);
    v_mix_rows = mix_rows;
    const bool bf16_ba = std::any_of(layer.begin(), layer.end(), [](const Layer & L) { return L.w_ba.p; });
    const MixStaging stage = mix_staging(basis_, bf16_ba, fmt_target);
    if (stage.quantized) {  // BF16 Gated DeltaNet b/a next to 4-bit matrices
        v_xb = Buf(NBUF * widest * 2);
        v_mixa = Buf(NBUF * (2 * lk + 2 * lv) * 2);
        v_mixb = Buf(NBUF * 2 * size_t(cfg.lin_vheads) * 2);
    }
    if (stage.unrotated) v_xu = Buf(NBUF * H * 2);  // the BF16 b/a rows of a rotated-basis model
    v_q = Buf(NBUF * size_t(cfg.heads) * hd * 2);
    v_qkvc = Buf(NBUF * (2 * lk + lv) * 2);
    part_floats = std::max({!kvf->needs_context_scratch() ? size_t(0) : size_t(NVER) * tqllm_cuda::attention_partial_floats(int(cfg.heads), int(context_), int(hd)),
                            size_t(tqllm_cuda::attention_mq_partial_floats(int(cfg.heads), NVER, kv_cmp ? 257 : 256)),
                            size_t(tqllm_cuda::attention_mq_partial_floats(int(cfg.heads), NBUF, kv_cmp ? 2 : 1)),  // + stand-in slot
                            kvf->prefill_partial_floats(NBUF, int(cfg.heads), int(cfg.kvheads))});
    if (!cfg.gated_attention) {
        if (std::string(kvf->name()) != "bf16") throw std::invalid_argument("Qwen3 currently requires --kv bf16");
        part_floats = std::max(part_floats, size_t(tqllm_cuda::attention_gen_partial_floats(int(cfg.heads), int(context_), NBUF)));
    }
    v_part = Buf(part_floats * 4);
    for (uint32_t l = 0; l < cfg.layers; ++l)
        if (!cfg.full[l])
            for (auto & st : v_stash2) st.emplace_back(lr_.owns(l) ? size_t(NB) * mix_rows * 2 : 0);
    v_hid = Buf(NBUF * H * 2);
    v_cat = Buf(NVER * 2 * H * 2);
    mtp_h = Buf(H * 2);
    if (mtp.present) {
        mtp_kc = Buf(kvf->key_bytes(context_, int(cfg.kvheads), int(hd)));
        mtp_vc = Buf(kvf->value_bytes(context_, int(cfg.kvheads), int(hd)));
    }
    v_tokens = Buf(NBUF * 4);
    if (tp_) d_ctl = Buf(size_t(qwen35::split_msg_ints(NVER)) * 4);
    d_tpar = Buf(size_t(NB) * 4);
    d_tdep = Buf(size_t(NB) * 4);
    d_tcols = Buf(size_t(NB) * 4);
    d_chain = Buf(size_t(NB) * 4);
    d_cdep = Buf(size_t(NB) * 4);  // chain depths 0, 1, ...: two-part attention of chains longer than 8 queries
    d_gdesc = Buf(256 * sizeof(tqllm_cuda::PathGather));
    d_pend = Buf(sizeof(int));
    ck(cudaMemset(d_pend.p, 0, sizeof(int)));
    d_rep_qkvc = Buf(size_t(NVER) * (2 * cfg.lin_kheads * cfg.lin_dk + cfg.lin_vheads * cfg.lin_dv) * 2);
    {
        std::vector<int> ch(static_cast<size_t>(NB) + 0);
        for (int i = 0; i < NB; ++i) ch[size_t(i)] = i - 1;
        ck(cudaMemcpy(d_chain.p, ch.data(), ch.size() * 4, cudaMemcpyHostToDevice));
        ck(cudaMemcpy(d_tpar.p, ch.data(), ch.size() * 4, cudaMemcpyHostToDevice));
        for (int i = 0; i < NB; ++i) ch[size_t(i)] = i;
        ck(cudaMemcpy(d_tdep.p, ch.data(), ch.size() * 4, cudaMemcpyHostToDevice));
        ck(cudaMemcpy(d_cdep.p, ch.data(), ch.size() * 4, cudaMemcpyHostToDevice));
    }
    if (opt.native_mtp && nslots != 1)  // refused at start-up, not per request
        throw std::runtime_error("--mtp drafts for one slot only for now: use --np 1 (or -md for --np > 1)");
    chain2 = cfg.gated_attention && kvf->tree_ok() && kv_row_bytes(true) % 16 == 0 && kv_row_bytes(false) % 16 == 0 && !tqllm::debug_on("attn_one_part");
    qsa_setup();
    // tree verify: with a DFlash drafter when the KV format has tree attention (--no-tree: chain)
    if (cfg.gated_attention && opt.tree && !opt.draft_model.empty() && kvf->tree_ok()) {
        if (kv_row_bytes(true) % 16 || kv_row_bytes(false) % 16)
            throw std::runtime_error("tree verify: KV rows must be a multiple of 16 bytes");
        tree_mode = true;
        {  // deferred commit: GB10 (memory-bound) 73.6 -> 72.8 ms per round, no change on the 3090
            int dev = 0, major = 0;
            cudaGetDevice(&dev);
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
            defer = major >= 10;
        }
    }
    v_pos = Buf(2 * size_t(nslots) * sizeof(int));
    v_rpos = Buf(2 * size_t(nslots) * sizeof(int));
    ck(cudaHostAlloc(reinterpret_cast<void **>(&h_tok), NBUF * 4, cudaHostAllocDefault));
    ck(cudaHostAlloc(reinterpret_cast<void **>(&h_pos), 2 * size_t(nslots) * sizeof(int), cudaHostAllocDefault));
    ck(cudaHostAlloc(reinterpret_cast<void **>(&h_rpos), 2 * size_t(nslots) * sizeof(int), cudaHostAllocDefault));
    // any quantized target (TQ3 or a registered format such as TQ4) with a Q6_K head: the drafter and verify heads read head8
    const bool head_host = fmt_target && opt.head_host;
    // a Q8_0 head (tied Q8_0 embeddings: Qwen3.5-4B Q8_0) always gets head8: the decode and multi-token heads read it
    if (k_head() && (quantized || fmt_target || lm_head.type == GGML_Q8_0)) {
        // head in host memory: the int8 copy is written straight into mapped host memory, so a load never holds it on
        // the device beside the Q6_K original (1.4 GB more at the load's peak than after it; the memory fit plans the end state)
        if (head_host) head8_host_alloc();
        else {
            head8 = Buf(size_t(lm_head.rows) * H);
            head8s = Buf(size_t(lm_head.rows) * H / 16 * 2);
            placeable_head_b = size_t(lm_head.rows) * H + size_t(lm_head.rows) * H / 16 * 2;
        }
        if (head_host) head8_to_host();
        else if (lm_head.type == GGML_Q5_K)
            tqllm_cuda::q5k_to_i8(lm_head.p, const_cast<int8_t *>(w8()), const_cast<__half *>(s8()), lm_head.rows, int(H), stream);
        else if (lm_head.type == GGML_Q8_0)
            tqllm_cuda::q8_0_to_i8(lm_head.p, const_cast<int8_t *>(w8()), const_cast<__half *>(s8()), lm_head.rows, int(H), stream);
        else tqllm_cuda::q6k_to_i8(lm_head.p, const_cast<int8_t *>(w8()), const_cast<__half *>(s8()), lm_head.rows, int(H), stream);
        sync_ck();
        // every head read now goes through head8 (draft-vocab subsets are built from head8 rows or read from the
        // file): free the 1 GB Q6_K original unless tied to the embedding
        if (!cfg.tied)
            for (auto & b : tensors)
                if (b.p == lm_head.p) {
                    b = Buf();
                    lm_head.p = nullptr;
                    break;
                }
        // two-stage head (4-bit first pass, exact int8 re-score of the top 16) for every registered-format target:
        // single-token decode then reads 0.64 GB instead of the 1.27 GB int8 head (Qwen3.8), with or without a drafter
        if (fmt_target) build_head4();
    }
    // --mtp with --draft-vocab and no DFlash drafter: score the draft vocabulary from head4 rows (u4h_matvec_ids, the
    // same 4-bit rows the verify head's first pass reads) instead of the FP32 Q6_K subset matvec. Drafts only steer
    // speculation (the verify stays exact), so the cheaper head changes speed, not output.
    if (opt.native_mtp && !mtp.draft_ids.empty() && opt.draft_model.empty() && head4.p && !dsub_rows) {
        const auto nd = mtp.draft_ids.size();
        dsub_ids = Buf(nd * 4);
        ck(cudaMemcpyAsync(dsub_ids.p, mtp.draft_ids.data(), nd * 4, cudaMemcpyHostToDevice, stream));
        dsub_rows = int(nd);
        dsub_in_head4 = true;
        mtp_head4_sub = true;
        sync_ck();
    }
    if (!mtp_head4_sub && !mtp_draft_q6k_host.empty())
        mtp.draft_head = {put(mtp_draft_q6k_host.data(), mtp_draft_q6k_host.size()), GGML_Q6_K, int(mtp.draft_ids.size()),
                          int(cfg.hidden)};
    std::vector<char>().swap(mtp_draft_q6k_host);
    if (fmt_target && !cfg.tied) {
        size_t bytes = 0;  // raw GGUF rows: one token's row is read per lookup
        const size_t n = size_t(embed.rows) * embed.cols;
        if (embed.type == GGML_Q4_K) bytes = n / 256 * 144;
        else if (embed.type == GGML_Q6_K) bytes = n / 256 * 210;
        else if (embed.type == GGML_Q8_0) bytes = n / 32 * 34;
        else if (embed.type == GGML_Q3_K) bytes = n / 256 * 110;
        else if (embed.type == GGML_Q5_K) bytes = n / 256 * 176;
        else if (embed.type == GGML_IQ3_S) bytes = n / 256 * 110;
        else if (embed.type == GGML_BF16) bytes = n * 2;
        else if (embed.type == GGML_IQ4_XS) bytes = n / 256 * 136;
        if (bytes && !opt.embed_host) placeable_embed_b = bytes;
        else if (bytes) {
            const void * old = embed.p;
            embed.p = const_cast<void *>(to_mapped_host(old, bytes));
            for (auto & b : tensors)
                if (b.p == old) { b = Buf(); break; }
            placed_embed_b = bytes;
            std::fprintf(stderr, "tqserve: token embeddings in host memory (%.2f GB of VRAM freed)\n", double(bytes) / 1e9);
        }
    }
    if (fmt_target && NPF >= NGEMM_BLAS) {
        size_t mx = 0, mr = 0;
        for (const auto & L : layer)
            for (const Mat * m : {&L.w_gate, &L.w_up, &L.w_down, &L.wq, &L.wk, &L.wv, &L.wo, &L.w_qkv, &L.w_z,
                                  &L.w_a, &L.w_b, &L.w_out, &L.w_mix, &L.w_gu, &L.sh_gu, &L.sh_down})
                if (m->p && m->fmt) {
                    mx = std::max(mx, size_t(m->rows) * m->cols);
                    mr = std::max(mr, size_t(m->rows));
                }
        if (mx) {
            // gemm_rows caps the FP16 weight buffer (row blocks of row-sliceable formats; tqserve's fit sets it)
            if (const int gemm_rows_req = opt.gemm_rows) {
                size_t mc = 0;
                for (const auto & L : layer)
                    for (const Mat * m : {&L.w_down, &L.w_gu, &L.w_mix, &L.wo, &L.w_out, &L.sh_gu, &L.sh_down})
                        if (m->p && m->fmt) mc = std::max(mc, size_t(m->cols));
                std::vector<GemmMat> mats;
                for (const auto & L : layer)
                    for (const Mat * m : {&L.w_gate, &L.w_up, &L.w_down, &L.wq, &L.wk, &L.wv, &L.wo, &L.w_qkv, &L.w_z,
                                          &L.w_a, &L.w_b, &L.w_out, &L.w_mix, &L.w_gu})
                        if (m->p && m->fmt)
                            mats.push_back({size_t(m->rows), size_t(m->cols), m->fmt->row_bytes(m->cols) != 0});
                const auto plan = gemm_buffer_plan(gemm_rows_req, mc, mats);
                gemm_w_rows = plan.block_rows;
                gemm_w_elems = plan.elems;
                mx = gemm_w_elems;
                if (!gemm_w_rows)
                    std::fprintf(stderr, "tqllm: prefill weight blocks skipped (formats cannot be split by rows)\n");
            }
            gemm_w = Buf(mx * 2);
            // opt-in (--prefill-fp8 on, sm_89+): faster prefill but KLD ~0.01 vs FP16 prefill, so off by default
            if ((opt.prefill_fp8 == 1 || (opt.prefill_fp8 < 0 && !opt.exact && tqllm_cuda::Fp8Gemm::default_on())) && !gemm_w_rows) {
                if (tqllm_cuda::Fp8Gemm::supported()) {
                    size_t mk = 0;
                    for (const auto & L : layer)
                        for (const Mat * m : {&L.w_gate, &L.w_up, &L.w_down, &L.wq, &L.wk, &L.wv, &L.wo, &L.w_qkv, &L.w_z,
                                              &L.w_a, &L.w_b, &L.w_out, &L.w_mix, &L.w_gu})
                            if (m->p && m->fmt) mk = std::max(mk, size_t(m->cols));
                    // quantised weights stay resident when they fit with 24 GB to spare (GB10): no FP16 dequant and
                    // weight quantisation per chunk (128K prefill: ~10 % of the kernel time)
                    const bool use_mx = tqllm_cuda::Fp8Gemm::mxfp8_supported();
                    size_t w8 = 0;
                    for (const auto & L : layer)
                        for (const Mat * m : {&L.w_gate, &L.w_up, &L.w_down, &L.wq, &L.wk, &L.wv, &L.wo, &L.w_qkv, &L.w_z,
                                              &L.w_a, &L.w_b, &L.w_out, &L.w_mix, &L.w_gu})
                            if (m->p && m->fmt)
                                w8 += size_t(m->rows) * m->cols +
                                      (use_mx ? tqllm_cuda::Fp8Gemm::mxfp8_scale_bytes(m->rows, m->cols) : size_t(m->rows) * 4);
                    const size_t resident = prefill_room >= w8 + (size_t(24) << 30) ? w8 : 0;
                    fp8 = std::make_unique<tqllm_cuda::Fp8Gemm>();
                    fp8->init(mx, size_t(NBUF) * mk, int(mr), NBUF, resident);
                    fp8_sw = Buf(size_t(mr) * 4);
                    std::fprintf(stderr, "tqllm: prefill GEMMs in %s (%s%s; --prefill-fp8 off for FP16)\n",
                                 fp8->mxfp8() ? "MXFP8" : "FP8",
                                 fp8->mxfp8() ? "E4M3, VEC32 UE8M0 scales" : "E4M3, per-row x per-token scales",
                                 resident ? ", weights resident" : "");
                } else if (opt.prefill_fp8 == 1) {
                    std::fprintf(stderr, "tqllm: --prefill-fp8 needs FP8 tensor cores (sm_89+); FP16 prefill\n");
                }
            }
            // int8 path (Ampere): int32 results live in gemm_c ([NBUF][mr] x 4 bytes); the FP16 copy the fused SwiGLU
            // reads goes through gemm_w, which must hold NBUF x mr halves
            if (!fp8 && (opt.prefill_int8 == 1 || (opt.prefill_int8 < 0 && !opt.exact && tqllm_cuda::Int8Gemm::default_on())) && !gemm_w_rows &&
                tqllm_cuda::Int8Gemm::supported() &&
                size_t(NBUF) * mr <= mx) {  // gemm_c below is [NBUF][mr] x 4 bytes: room for int32
                size_t mk = 0;
                for (const auto & L : layer)
                    for (const Mat * m : {&L.w_gate, &L.w_up, &L.w_down, &L.wq, &L.wk, &L.wv, &L.wo, &L.w_qkv, &L.w_z,
                                          &L.w_a, &L.w_b, &L.w_out, &L.w_mix, &L.w_gu})
                        if (m->p && m->fmt) mk = std::max(mk, size_t(m->cols));
                // The int8 weight operand can live in gemm_w behind the FP16 dequant of the largest matrix whose format
                // has no dequant_i8 (an int8 GEMM reads only one of the two, and gemm_w is otherwise free between GEMMs):
                // no extra VRAM when those matrices are at most half the largest. cuBLAS and cuBLASLt share blas_ws.
                size_t e_h = 0;  // elements of the largest matrix the int8 path dequantises to FP16 first
                for (const auto & L : layer)
                    for (const Mat * m : {&L.w_gate, &L.w_up, &L.w_down, &L.wq, &L.wk, &L.wv, &L.wo, &L.w_qkv, &L.w_z,
                                          &L.w_a, &L.w_b, &L.w_out, &L.w_mix, &L.w_gu})
                        if (m->p && m->fmt) {
                            if (const auto * ps = m->fmt->parts()) {
                                for (const auto & p : *ps)
                                    if (!p.fmt->has_dequant_i8()) e_h = std::max(e_h, size_t(p.rows) * p.cols);
                            } else if (!m->fmt->has_dequant_i8()) {
                                e_h = std::max(e_h, size_t(m->rows) * m->cols);
                            }
                        }
                const size_t w8_off = (e_h * 2 + 255) / 256 * 256;
                int8_t * w8 = w8_off + mx <= mx * 2 && !tqllm::debug_on("i8_own_w8") ? static_cast<int8_t *>(gemm_w.p) + w8_off : nullptr;
                blas_ws = Buf(size_t(32) << 20);
                i8 = std::make_unique<tqllm_cuda::Int8Gemm>();
                i8->init(mx, size_t(NBUF) * mk, int(mr), NBUF, w8, blas_ws.p, size_t(32) << 20);
                if (!fp8_sw.p) fp8_sw = Buf(size_t(mr) * 4);
                sm_ax = Buf(mk * 4);
                sm_s = Buf(mk * 4);
                std::fprintf(stderr, "tqllm: prefill GEMMs in int8 (per-row x per-token scales%s; --prefill-int8 off for FP16)\n",
                             w8 ? ", int8 weights in the FP16 scratch" : "");
            }
            gemm_c_bytes = size_t(NBUF) * mr * 4;
            gemm_c = Buf(gemm_c_bytes);
            if (!blas_ws.p) blas_ws = Buf(size_t(32) << 20);
            cb(cublasSetWorkspace(blas, blas_ws.p, size_t(32) << 20));
        }
    }
    reset_state();
}

void Qwen35Engine::alloc_moe_cache() {
    if (res.on) {  // adaptive residency needs every host expert CPU-served and the paired u4h decode path in every split layer
        const auto paired = [](const Mat & g, const Mat & u) { return g.fmt && g.fmt == u.fmt && g.fmt->u4h_id() >= 0; };
        const char * why = opt.moe_cache_mb <= 0 || !moe_stage_slots ? "no host-expert cache VRAM"
                           : moe_cpu_pending.empty() || NVER * int(nslots) > tqllm::MoeCpuReq::kMaxTokens ? "no CPU decode experts" : nullptr;
        for (const auto & L : layer) {
            if (why || L.n_cold <= 0) continue;
            if (L.n_cpu != L.n_cold) why = "a layer's host experts are not all CPU-served (format without a CPU kernel)";
            else if (!paired(L.ex_gate, L.ex_up) || !paired(L.cx_gate, L.cx_up) || !L.ex_down.fmt || L.ex_down.fmt->u4h_id() < 0 ||
                     !L.cx_down.fmt || L.cx_down.fmt->u4h_id() < 0) why = "an expert format without the paired u4h decode path";
        }
        if (why) {
            res.on = false;
            std::fprintf(stderr, "tqllm: MoE adaptive residency off: %s (the CPU set stays fixed)\n", why);
        }
    }
    if (opt.moe_cache_mb <= 0 || !moe_stage_slots) return;
    moe_cache_of.assign(layer.size(), -1), moe_cold_base.assign(layer.size(), 0);
    const bool cpu_bound = !res.on && !moe_cpu_pending.empty() && NVER * int(nslots) <= tqllm::MoeCpuReq::kMaxTokens;  // alloc_moe_cpu
    int total = 0;
    for (size_t l = 0; l < layer.size(); ++l) {
        const auto & L = layer[l];
        moe_cold_base[l] = total;
        if (L.n_cold <= 0) continue;
        total += L.n_cold;
        MoeCache sig;
        const Mat * m[3] = {&L.cx_gate, &L.cx_up, &L.cx_down};
        for (int j = 0; j < 3; ++j) {
            const long long per = m[j]->rows / L.n_cold;
            sig.bytes[2 * j] = per * (long long)m[j]->fmt->row_bytes(m[j]->cols);
            sig.bytes[2 * j + 1] = m[j]->aux ? per * (long long)m[j]->fmt->aux_row_bytes(m[j]->cols) : 0;
            sig.types[j] = m[j]->type;
        }
        int pool = -1;
        for (size_t i = 0; i < moe_cache.size() && pool < 0; ++i)
            if (std::equal(sig.bytes, sig.bytes + tqllm_cuda::kMoeStageSpans, moe_cache[i].bytes) &&
                std::equal(sig.types, sig.types + 3, moe_cache[i].types)) pool = int(i);
        if (pool < 0) { pool = int(moe_cache.size()); moe_cache.push_back(std::move(sig)); }
        // decode caches the PCIe set only: CPU-served experts never pass through it (all CPU: no decode pools, the arena
        // below still stages long prompts)
        moe_cache[size_t(pool)].weight += L.n_cold - (cpu_bound ? L.n_cpu : 0);
        moe_cache_of[l] = pool;
    }
    const double budget = double(opt.moe_cache_mb) * 1048576.0;
    std::vector<long> weight;
    std::vector<long long> slot_bytes;
    for (const auto & c : moe_cache) {
        long long slot_b = 0;
        for (long long b : c.bytes) slot_b += b;
        weight.push_back(c.weight), slot_bytes.push_back(slot_b);
    }
    std::vector<int> split(moe_cache.size(), 0);
    // a resident pool has no CLOCK window to hold (any slot count works); a cache needs two steps' windows
    const int min_slots = res.on ? 1 : 2 * moe_stage_slots;
    tqllm::qwen35::moe_cache_split(int(moe_cache.size()), weight, slot_bytes, budget, min_slots, split.data());
    size_t used = 0;
    for (size_t i = 0; i < moe_cache.size(); ++i) {
        auto & c = moe_cache[i];
        c.slots = split[i];
        if (c.slots < min_slots) {  // too small to keep a step's experts: those layers use the stage
            for (auto & p : moe_cache_of) if (p == int(i)) p = -1;
            c.slots = 0;
            continue;
        }
        for (int j = 0; j < tqllm_cuda::kMoeStageSpans; ++j)
            if (c.bytes[j]) used += (size_t(c.bytes[j]) * c.slots + 255) / 256 * 256;
        c.key = Buf(size_t(c.slots) * sizeof(int)); ck(cudaMemset(c.key.p, 0xff, size_t(c.slots) * sizeof(int)));
        c.ref = Buf(size_t(c.slots) * sizeof(int)); ck(cudaMemset(c.ref.p, 0, size_t(c.slots) * sizeof(int)));
        c.hand = Buf(sizeof(int)); ck(cudaMemset(c.hand.p, 0, sizeof(int)));
    }
    // one arena for every pool: a long prompt borrows it as its two layer stages (pf_issue)
    long long layer_most = 0;
    for (const auto & L : layer) {
        if (L.n_cold <= 0) continue;
        long long b = 0;
        for (const Mat * m : {&L.cx_gate, &L.cx_up, &L.cx_down})
            b += (m->rows * (long long)m->fmt->row_bytes(m->cols) + 255) / 256 * 256 +
                 (m->aux ? (m->rows * (long long)m->fmt->aux_row_bytes(m->cols) + 255) / 256 * 256 : 0);
        layer_most = std::max(layer_most, b);
    }
    if (!used && layer_most > 0 && double(layer_most) <= budget)  // no decode pool (every host expert CPU-served): the arena holds the long-prompt stages
        used = size_t(std::min<long long>(2 * layer_most, (long long)budget));
    moe_cache_table = Buf(size_t(std::max(1, total)) * sizeof(int));
    ck(cudaMemset(moe_cache_table.p, 0xff, size_t(std::max(1, total)) * sizeof(int)));
    if (res.on && !used) res.on = false;
    if (used) {
        moe_cache_arena = Buf(used);
        moe_cache_arena_bytes = used;
        char * at = moe_cache_arena.as<char>();
        for (auto & c : moe_cache)
            for (int j = 0; j < tqllm_cuda::kMoeStageSpans; ++j)
                if (c.slots && c.bytes[j]) c.buf[j] = at, at += (size_t(c.bytes[j]) * c.slots + 255) / 256 * 256;
        if (res.on) {
            res_init();
            int most = 0;
            for (const auto & c : moe_cache) most = std::max(most, c.slots);
            moe_pool_ids = Buf(NBUF * (cfg.expert_used + 1) * sizeof(int));
            moe_counts3 = Buf(size_t(most) * sizeof(int));
            moe_groups3 = Buf(size_t(NBUF) * most * sizeof(int));
        }
        if (res.stage_pool < 0 && size_t(layer_most) <= used) {
            pf_buf[0] = moe_cache_arena.as<char>();
            pf_buf[1] = size_t(2 * layer_most) <= used ? pf_buf[0] + layer_most : pf_buf[0];  // one stage: no overlap
            ck(cudaStreamCreateWithFlags(&pf_copy, cudaStreamNonBlocking));
            for (int b = 0; b < 2; ++b) {
                ck(cudaEventCreateWithFlags(&pf_copied[b], cudaEventDisableTiming));
                ck(cudaEventCreateWithFlags(&pf_used[b], cudaEventDisableTiming));
            }
            std::fprintf(stderr, "tqllm: long prompts copy each layer's host experts (%.0f MiB) into %d stage(s) of the cache's VRAM\n",
                         layer_most / 1048576.0, pf_buf[1] == pf_buf[0] ? 1 : 2);
        }
    }
    moe_cache_slot = Buf(size_t(moe_stage_slots) * sizeof(int));
    moe_cache_fill = Buf(size_t(moe_stage_slots) * sizeof(int));
    int slots = 0;
    for (const auto & c : moe_cache) slots += c.slots;
    std::fprintf(stderr, "tqllm: MoE host-expert cache: %d slots in %zu pool(s), %.0f MiB of VRAM (--moe-cache-mb)\n", slots,
                 moe_cache.size(), used / 1048576.0);
}

void Qwen35Engine::ResCopier::start(int dev, cudaStream_t st, cudaEvent_t a, cudaEvent_t d) {
    device = dev, s = st, after = a, done = d;
    th = std::thread([this] {
        cudaSetDevice(device);
        std::unique_lock<std::mutex> lk(mu);
        for (;;) {
            cv.wait(lk, [&] { return stop || busy; });
            if (stop) return;
            auto sd = std::move(src_dst);
            auto by = std::move(bytes);
            lk.unlock();
            cudaError_t e = cudaStreamWaitEvent(s, after, 0);
            for (size_t i = 0; i < sd.size() && e == cudaSuccess; ++i)
                e = cudaMemcpyAsync(const_cast<void *>(sd[i][1]), sd[i][0], by[i], cudaMemcpyDefault, s);
            if (e == cudaSuccess) e = cudaEventRecord(done, s);
            lk.lock();
            if (e != cudaSuccess) err = e;
            busy = false;
            cv.notify_all();
        }
    });
}
void Qwen35Engine::ResCopier::submit(std::vector<std::array<const void *, 2>> sd, std::vector<size_t> b) {
    std::lock_guard<std::mutex> lk(mu);
    src_dst = std::move(sd), bytes = std::move(b), busy = true;
    cv.notify_all();
}
void Qwen35Engine::ResCopier::join() {
    std::unique_lock<std::mutex> lk(mu);
    cv.wait(lk, [&] { return !busy; });
    if (err != cudaSuccess) throw std::runtime_error(std::string("MoE residency copy: ") + cudaGetErrorString(err));
}
void Qwen35Engine::ResCopier::finish() {
    if (!th.joinable()) return;
    {
        std::lock_guard<std::mutex> lk(mu);
        stop = true;
    }
    cv.notify_all();
    th.join();
}

void Qwen35Engine::res_init() {
    const int L = int(layer.size()), E = int(cfg.expert_count), K = int(cfg.expert_used);
    for (int l = 0; l < L; ++l)
        if (layer[size_t(l)].n_cold > 0 && (moe_cache_of[size_t(l)] < 0 || moe_cache[size_t(moe_cache_of[size_t(l)])].slots <= 0)) {
            res.on = false;
            std::fprintf(stderr, "tqllm: MoE adaptive residency off: layer %d has no pool slots (--moe-cache-mb too small)\n", l);
            return;
        }
    int total = 0;
    for (const auto & Ly : layer) total += std::max(0, Ly.n_cold);
    res.pool_of.assign(size_t(total), -1), res.layer_of = res.cold_of = res.expert_of = res.pool_of;
    res.key_of.assign(size_t(L) * E, -1);
    std::vector<int> cs(static_cast<size_t>(E));
    for (int l = 0; l < L; ++l) {
        const auto & Ly = layer[size_t(l)];
        if (Ly.n_cold <= 0) continue;
        ck(cudaMemcpy(cs.data(), Ly.cold_slot, size_t(E) * sizeof(int), cudaMemcpyDeviceToHost));
        for (int e = 0; e < E; ++e) {
            if (cs[size_t(e)] < 0) continue;
            const int key = moe_cold_base[size_t(l)] + cs[size_t(e)];
            res.key_of[size_t(l) * E + e] = key;
            res.pool_of[size_t(key)] = moe_cache_of[size_t(l)], res.layer_of[size_t(key)] = l;
            res.cold_of[size_t(key)] = cs[size_t(e)], res.expert_of[size_t(key)] = e;
        }
    }
    {
        std::vector<int> slots_of(moe_cache.size());
        for (size_t p = 0; p < moe_cache.size(); ++p) slots_of[p] = moe_cache[p].slots;
        res.book.init(total, res.pool_of, slots_of);
    }
    res.seen.assign(size_t(L) * E, 0);
    res_counts = Buf(size_t(L) * E * 8);
    ck(cudaMemset(res_counts.p, 0, size_t(L) * E * 8));
    res_log = Buf(size_t(L) * kResLogCols * K * sizeof(int));
    ck(cudaMemset(res_log.p, 0xff, size_t(L) * kResLogCols * K * sizeof(int)));
    res_stats = Buf(4 * 8);
    ck(cudaMemset(res_stats.p, 0, 4 * 8));
    res_counts_h = std::make_unique<HostBuf>(size_t(L) * E * 8 + 4 * 8);
    ck(cudaStreamCreateWithFlags(&res_copy, cudaStreamNonBlocking));
    ck(cudaEventCreateWithFlags(&res_unmapped, cudaEventDisableTiming));
    ck(cudaEventCreateWithFlags(&res_copied, cudaEventDisableTiming));
    int dev = 0;
    ck(cudaGetDevice(&dev));
    res_copier.start(dev, res_copy, res_unmapped, res_copied);
    // long-prompt stages inside the largest pool's top slots, span by span (pf_dst): a staged prompt unmaps only those
    // slots (res_begin), not the whole pool
    int best = -1;
    for (size_t i = 0; i < moe_cache.size(); ++i)
        if (moe_cache[i].slots > 0 && (best < 0 || moe_cache[i].slots > moe_cache[size_t(best)].slots)) best = int(i);
    if (best >= 0) {
        const auto & c = moe_cache[size_t(best)];
        long long z = 0;
        bool ok = true;
        for (const auto & Ly : layer) {
            if (Ly.n_cold <= 0) continue;
            const Mat * m3[3] = {&Ly.cx_gate, &Ly.cx_up, &Ly.cx_down};
            for (int j = 0; j < 3; ++j) {
                const long long need[2] = {m3[j]->rows * (long long)m3[j]->fmt->row_bytes(m3[j]->cols),
                                           m3[j]->aux ? m3[j]->rows * (long long)m3[j]->fmt->aux_row_bytes(m3[j]->cols) : 0};
                for (int a = 0; a < 2; ++a) {
                    if (!need[a]) continue;
                    if (c.bytes[2 * j + a] <= 0) { ok = false; continue; }
                    z = std::max(z, (need[a] + c.bytes[2 * j + a] - 1) / c.bytes[2 * j + a]);
                }
            }
        }
        if (ok && z > 0 && z <= c.slots) {
            const int stages = 2 * z <= c.slots ? 2 : 1;
            res.stage_pool = best, res.stage_z = int(z), res.stage_slot0 = c.slots - stages * int(z);
            pf_buf[0] = c.buf[0] + size_t(res.stage_slot0) * size_t(c.bytes[0]);
            pf_buf[1] = stages == 2 ? pf_buf[0] + size_t(z) * size_t(c.bytes[0]) : pf_buf[0];
            ck(cudaStreamCreateWithFlags(&pf_copy, cudaStreamNonBlocking));
            for (int b = 0; b < 2; ++b) {
                ck(cudaEventCreateWithFlags(&pf_copied[b], cudaEventDisableTiming));
                ck(cudaEventCreateWithFlags(&pf_used[b], cudaEventDisableTiming));
            }
            std::fprintf(stderr, "tqllm: long prompts stage each layer's host experts in %d x %d slots of the resident pool\n", stages, int(z));
        }
    }
    // seed: the pool starts with the profile's next-hottest host experts (expected count per epoch as the score)
    if (!moe_prof_counts.empty() && moe_prof_counts.size() == size_t(L) * E)
        for (int l = 0; l < L; ++l) {
            unsigned long long sum = 0;
            for (int e = 0; e < E; ++e) sum += moe_prof_counts[size_t(l) * E + e];
            if (!sum) continue;
            for (int e = 0; e < E; ++e) {
                const int key = res.key_of[size_t(l) * E + e];
                if (key < 0) continue;
                const unsigned long long c = moe_prof_counts[size_t(l) * E + e];
                res.book.score[size_t(key)] = tqllm::qwen35::res_seed_score(c, sum, K);
            }
        }
    const auto seed = res.book.swap(total);
    for (const auto & pk : seed)
        res_copy_spans(pk[1], pk[2], [&](void * d, const void * s, size_t b) { ck(cudaMemcpy(d, s, b, cudaMemcpyDefault)); });
    res.book.map_pending();
    const int seeded = int(seed.size());
    ck(cudaMemcpy(moe_cache_table.p, res.book.table.data(), res.book.table.size() * sizeof(int), cudaMemcpyHostToDevice));
    if (const std::string * t = tqllm::debug_value("moe_res_trace"); t && !t->empty()) res.trace = std::fopen(t->c_str(), "w");
    int slots = 0;
    for (const auto & c : moe_cache) slots += c.slots;
    std::fprintf(stderr, "tqllm: MoE adaptive residency: %d host experts, %d pool slots (%d seeded from the profile); placement follows the "
                 "committed routing every %d tokens\n", total, slots, seeded, tqllm::qwen35::kResEpoch);
}

void Qwen35Engine::res_upload() {
    ck(cudaMemcpyAsync(moe_cache_table.p, res.book.table.data(), res.book.table.size() * sizeof(int), cudaMemcpyHostToDevice,
                       stream));  // pageable: staged now
}

void Qwen35Engine::res_map_pending() {
    if (res.book.pending.empty()) return;
    res_copier.join();
    ck(cudaStreamWaitEvent(stream, res_copied, 0));
    res.book.map_pending();
}

std::vector<uint64_t> Qwen35Engine::res_snapshot() {
    const size_t n = res.seen.size(), E = cfg.expert_count;
    auto * h = static_cast<unsigned long long *>(res_counts_h->p);
    ck(cudaMemcpyAsync(h, res_counts.p, n * 8, cudaMemcpyDeviceToHost, stream));
    ck(cudaMemcpyAsync(h + n, res_stats.p, 4 * 8, cudaMemcpyDeviceToHost, stream));
    ck(cudaStreamSynchronize(stream));
    std::vector<uint64_t> per_key(res.layer_of.size());
    for (size_t k = 0; k < per_key.size(); ++k) {
        const size_t i = size_t(res.layer_of[k]) * E + size_t(res.expert_of[k]);
        per_key[k] = h[i] - res.seen[i];
    }
    if (res.trace && res.dclock < 0) {  // a prompt's counts (TQLLM_DEBUG=moe_res_trace)
        std::fprintf(res.trace, "P %llu\n", (unsigned long long)res.prompt_tokens);
        for (size_t i = 0; i < n; ++i)
            if (h[i] != res.seen[i]) std::fprintf(res.trace, "C %zu %zu %llu\n", i / E, i % E, h[i] - res.seen[i]);
    }
    std::copy(h, h + n, res.seen.begin());
    return per_key;
}

void Qwen35Engine::res_start(const std::vector<std::array<int, 3>> & started) {
    res_upload();
    if (started.empty()) return;
    std::vector<std::array<const void *, 2>> sd;
    std::vector<size_t> by;
    size_t mb = 0;
    for (const auto & pk : started)
        res_copy_spans(pk[1], pk[2], [&](void * d, const void * s, size_t b) { sd.push_back({s, d}), by.push_back(b), mb += b; });
    res.swaps += started.size();
    res.copies_mb += mb >> 20;
    ck(cudaEventRecord(res_unmapped, stream));  // the copies start after every graph that read the unmapped slots
    res_copier.submit(std::move(sd), std::move(by));
}

void Qwen35Engine::res_begin(bool staged) {
    if (!res.on) return;
    res_map_pending();
    res.book.add(res_snapshot());  // the last request's decode after its last boundary: added, no decay
    if (staged) res.book.unmap_slots(res.stage_pool, res.stage_slot0);  // the stages overwrite those slots
    res_upload();
    res.dclock = -1, res.prompt_tokens = 0;
}

void Qwen35Engine::res_count_prompt(int m) {
    if (!res.on) return;
    if (m <= NVER)  // a decode-path chunk logged its routing (moe_cpu_post); grouped chunks counted theirs inline
        tqllm_cuda::moe_res_count(res_log.as<int>(), kResLogCols * int(cfg.expert_used), int(layer.size()), 0, m, int(cfg.expert_used),
                                  int(cfg.expert_count), res_counts.as<unsigned long long>(), stream);
    res.prompt_tokens += uint64_t(m);
}

void Qwen35Engine::res_prompt_end() {
    if (!res.on) return;
    res_map_pending();
    const auto count = res_snapshot();
    res_start(res.book.boundary(count, std::max<uint64_t>(1, res.prompt_tokens), tqllm::qwen35::kResSwapMax));
    res.prompt_tokens = 0;
    res.dclock = 0;
    ++res.boundaries;
}

void Qwen35Engine::res_step(int col0, int cols) {
    if (!res.on || res.dclock < 0 || tree_mode || cols <= 0) return;
    const int K = int(cfg.expert_used), L = int(layer.size());
    tqllm_cuda::moe_res_count(res_log.as<int>(), kResLogCols * K, L, col0, cols, K, int(cfg.expert_count),
                              res_counts.as<unsigned long long>(), stream);
    if (res.trace) {  // TQLLM_DEBUG=moe_res_trace: committed routing per position (offline policy studies)
        std::vector<int> h(size_t(L) * kResLogCols * K);
        ck(cudaMemcpyAsync(h.data(), res_log.p, h.size() * sizeof(int), cudaMemcpyDeviceToHost, stream));
        ck(cudaStreamSynchronize(stream));
        for (int c = col0; c < col0 + cols; ++c) {
            std::fprintf(res.trace, "D %d", res.dclock + c - col0);
            for (int l = 0; l < L; ++l)
                for (int k = 0; k < K; ++k) std::fprintf(res.trace, " %d", h[(size_t(l) * kResLogCols + size_t(c)) * K + size_t(k)]);
            std::fputc('\n', res.trace);
        }
    }
    const int before = res.dclock;
    res.dclock += cols;
    const auto ev = tqllm::qwen35::res_events(before, res.dclock);
    if (ev.map && !res.book.pending.empty()) res_map_pending(), res_upload();  // the last boundary's copies
    if (!ev.boundary) return;
    res_map_pending();
    res_start(res.book.boundary(res_snapshot(), 0, tqllm::qwen35::kResSwapMax));
    ++res.boundaries;
    static const bool stats = tqllm::debug_on("moe_cpu_stats");
    if (stats && res.boundaries % 16 == 0) res_print_stats();
}

void Qwen35Engine::res_print_stats() {
    const auto * h = static_cast<const unsigned long long *>(res_counts_h->p) + res.seen.size();
    unsigned long long d[4];
    for (int i = 0; i < 4; ++i) d[i] = h[i] - res.stats_seen[i], res.stats_seen[i] = h[i];
    const double steps = std::max(1.0, double(d[0]));
    std::fprintf(stderr, "tqllm: MoE residency: per host layer and token %.2f CPU, %.2f resident, %.2f static of %.2f routed "
                 "(%llu layer-steps); %llu boundaries, %llu swaps, %llu MiB copied; prompt stages %llu MiB from host, %llu MiB "
                 "from the pool\n", d[1] / steps, d[2] / steps,
                 (double(d[3]) - double(d[1]) - double(d[2])) / steps, d[3] / steps, d[0], (unsigned long long)res.boundaries,
                 (unsigned long long)res.swaps, (unsigned long long)res.copies_mb, (unsigned long long)(res.stage_host_b >> 20),
                 (unsigned long long)(res.stage_pool_b >> 20));
}

void Qwen35Engine::alloc_moe_cpu() {
    if (moe_cpu_pending.empty()) return;
    if (NVER * int(nslots) > tqllm::MoeCpuReq::kMaxTokens) {  // a batched verify wider than the threads' request: no CPU set
        for (auto & L : layer) L.cold_slot_dec = L.cold_slot, L.n_cpu = 0;
        moe_cpu_pending.clear();
        return;
    }
    moe_cpu = std::make_unique<tqllm::MoeCpuPool>(int(cfg.hidden), int(cfg.expert_ff), int(layer.size()));
    for (const auto & cl : moe_cpu_pending) {
        auto & L = layer[size_t(cl.layer)];
        if (moe_cpu->bind_host_layer(cl.layer, L.cx_gate, L.cx_up, L.cx_down, cl.cold) != L.n_cpu)
            throw std::runtime_error("qwen35moe: CPU decode experts of layer " + std::to_string(cl.layer) + " are not in host memory");
    }
    moe_cpu_pending.clear();
    moe_cpu_dev = Buf((3 + size_t(tqllm::MoeCpuReq::kMaxAssign)) * sizeof(int));
    ck(cudaMemset(moe_cpu_dev.p, 0, (3 + size_t(tqllm::MoeCpuReq::kMaxAssign)) * sizeof(int)));
    auto * d = moe_cpu_dev.as<int>();
    moe_cpu_link = {moe_cpu->req_dev(), static_cast<__half *>(moe_cpu->x_dev()), static_cast<const bf16 *>(moe_cpu->out_dev()),
                    reinterpret_cast<const unsigned *>(moe_cpu->done_dev()), reinterpret_cast<unsigned *>(d),
                    reinterpret_cast<unsigned *>(d + 1), d + 3, d + 2};
    const unsigned hw = std::max(2u, std::thread::hardware_concurrency());
    // one thread per physical core (SMT counted twice); V100 host (6 cores): 6 threads 1-3 % faster decode than 5 (R4);
    // TQLLM_DEBUG=moe_cpu_threads:N
    const int threads = tqllm::debug_on("moe_cpu_threads") ? tqllm::debug_int("moe_cpu_threads") : int(std::max(1u, hw / 2));
    if (tqllm::debug_on("moe_cpu_stats")) moe_cpu->stats_every(4000);  // DIAG: CPU job vs GPU time per layer
    moe_cpu->start(threads);
    std::fprintf(stderr, "tqllm: MoE decode experts on the CPU: %.0f MiB read in place from the pinned host set (%.0f MiB copied), %d threads\n",
                 moe_cpu->view_bytes() / 1048576.0, moe_cpu->bytes() / 1048576.0, moe_cpu->threads());
}

void Qwen35Engine::alloc_moe_stage() {
    long long most[tqllm_cuda::kMoeStageSpans] = {};
    for (const auto & L : layer) {
        if (L.n_cold <= 0) continue;
        const Mat * m[3] = {&L.cx_gate, &L.cx_up, &L.cx_down};
        for (int j = 0; j < 3; ++j) {
            const long long per = m[j]->rows / L.n_cold;
            const long long pb = per * (long long)m[j]->fmt->row_bytes(m[j]->cols);
            const long long ab = m[j]->aux ? per * (long long)m[j]->fmt->aux_row_bytes(m[j]->cols) : 0;
            if (pb % 16 || ab % 16) return;
            most[2 * j] = std::max(most[2 * j], pb), most[2 * j + 1] = std::max(most[2 * j + 1], ab);
        }
    }
    if (!most[0]) return;
    // a step's tokens x (routed + fused shared expert): two, or the --mtp verify window (pending token + 4 drafts, the serve
    // default); a wider window reads its host experts in place. Adaptive residency takes the --mtp window with or without
    // --mtp: the same VRAM, so the fit sizes the same pool either way (qwen35_rules.hpp mtp_head_loaded)
    moe_stage_slots = tqllm::qwen35::moe_stage_assignments(opt.native_mtp || res.on, int(cfg.expert_used), true);
    size_t total = 0;
    for (int i = 0; i < tqllm_cuda::kMoeStageSpans; ++i)
        if (most[i]) { moe_stage_buf[i] = Buf(size_t(most[i]) * moe_stage_slots); total += size_t(most[i]) * moe_stage_slots; }
    moe_stage_ids = Buf(size_t(moe_stage_slots) * sizeof(int));
    std::fprintf(stderr, "tqllm: MoE host experts staged through %.0f MiB of VRAM (%d assignments)\n", total / 1048576.0,
                 moe_stage_slots);
}

void Qwen35Engine::upload_rpos(int nseg, const std::function<int(int)> & delta) {
    for (int i = 0; i < nseg; ++i) {
        h_rpos[2 * i] = h_pos[2 * i] - delta(i);
        h_rpos[2 * i + 1] = h_pos[2 * i + 1] - delta(i);
    }
    ck(cudaMemcpyAsync(v_rpos.p, h_rpos, 2 * size_t(nseg) * sizeof(int), cudaMemcpyHostToDevice, stream));
}

void Qwen35Engine::alloc_dfl_state() {
    const size_t kd = size_t(dfl.kvheads) * dfl.hd, rows = dfl.ring ? size_t(dfl.ring) : context_;
    for (size_t l = 0; l < dfl.L.size(); ++l) {
        dfl_kc.emplace_back(rows * kd * 2);
        dfl_vc.emplace_back(rows * kd * 2);
    }
}

void Qwen35Engine::load_dflash(const std::string & path) {
    const auto f = gguf_open(path);
    const std::string A = "dflash.";
    const int H = int(cfg.hidden);
    if (f.whole(A + "embedding_length") != H) throw std::runtime_error("DFlash drafter hidden size mismatch");
    dfl.dspine = spec::is_dspine(f);
    dfl.dspark = f.tensors.count("markov_w1.weight") > 0;
    if (dfl.dspine) dfl.spine = spec::dspine_config(f, H, int(cfg.vocab), int(cfg.layers), cfg.architecture);
    dfl.ffn = f.whole(A + "feed_forward_length", 1);
    dfl.theta = dfl.dspark ? float(f.num(A + "rope.freq_base", cfg.theta)) : cfg.theta;  // DFlash2: the target's, as before
    const int F = dfl.ffn;
    dfl.heads = f.whole(A + "attention.head_count", 1);
    dfl.kvheads = f.whole(A + "attention.head_count_kv", 1);
    dfl.hd = f.whole(A + "attention.key_length", 1);
    dfl.block = f.whole(A + "block_size", 1);
    dfl.nb = dfl.block;
    if (dfl.dspark) {
        if (!f.num(A + "sample_from_anchor", 1)) throw std::runtime_error("DSpark drafter: only sample_from_anchor is supported");
        dfl.nb = std::min(dfl.nb, NVER - 1);  // a runtime block may be shorter than the trained one; lattice <= verify width
        dfl.block = dfl.nb + 1;
    }
    dfl.group = (dfl.dspark || dfl.dspine) ? 0 : f.whole(A + "conv_group_size", 1);
    dfl.window = f.whole_or(A + "attention.sliding_window", 0);
    if (opt.draft_window >= 0) {
        std::fprintf(stderr, "tqllm: drafter window %d -> %d (--draft-window)\n", dfl.window, opt.draft_window);
        dfl.window = opt.draft_window;
    }
    if (opt.draft_retrieve > 0 && dfl.window > 0) {
        dfl.retr = std::min(opt.draft_retrieve, 128);
        dfl.recent = std::max(64, dfl.window - dfl.retr * 16);
        std::fprintf(stderr, "tqllm: drafter retrieval window: %d far chunks of 16 + %d recent positions (--draft-retrieve)\n",
                     dfl.retr, dfl.recent);
    }
    dfl.topk = dfl.dspark ? 16 : f.whole(A + "selector_top_k");
    dfl.rank = dfl.dspine ? dfl.spine.rank : dfl.dspark ? int(gt(f, "markov_w1.weight").ne[0]) : f.whole(A + "selector_rank", 1);
    dfl.mask_id = uint32_t(f.whole("tokenizer.ggml.mask_token_id"));
    for (double v : f.kv.at(A + "target_layers").arr) {
        if (!(v >= 0 && v <= cfg.layers) || v != std::floor(v)) throw std::runtime_error("DFlash drafter: dflash.target_layers outside the model");
        dfl.target_ids.push_back(int(v));
    }
    const int nl = f.whole(A + "block_count", 1);
    if (dfl.target_ids.empty() || dfl.block > 1024 || dfl.window > 1 << 24 || nl > kMostLayers || dfl.heads % dfl.kvheads || (dfl.group && H % dfl.group))
        throw std::runtime_error("DFlash drafter: a number of the file is out of range");
    check_int_product("DFlash drafter: dflash.attention.head_count x attention.key_length", {dfl.heads, dfl.hd, 3});
    check_int_product("DFlash drafter: 2 x dflash.feed_forward_length", {2, dfl.ffn});
    check_int_product("DFlash drafter: dflash.block_count x the key and value rows", {nl, 2, dfl.kvheads, dfl.hd});
    check_int_product("DFlash drafter: dflash.target_layers x embedding_length", {int64_t(dfl.target_ids.size()), H});
    if (dfl.dspark ? dfl.hd != 256 || dfl.rank != 256 || dfl.heads / dfl.kvheads > 8
                   : !qwen35::dflash2_shape_ok(dfl.hd, dfl.topk, dfl.dspine ? 2 : f.whole(A + "conv_kernel_size"), F))
        throw std::runtime_error(dfl.dspark ? "unsupported DSpark drafter shape" : "unsupported DFlash2 drafter shape");
    const int nf = int(dfl.target_ids.size()), qd = dfl.heads * dfl.hd, kd = dfl.kvheads * dfl.hd;
    dfl.fc = to_tq3(f, {"fc.weight"}, nf * H);
    dfl.enc_norm = f32_of(f, "enc.output_norm.weight", H);
    dfl.out_norm = f32_of(f, "output_norm.weight", H);
    if (dfl.dspark) {
        dfl.sel_prev = {vocab_table(f, "markov_w1.weight", dfl.rank)};
        dfl.sel_next = {vocab_table(f, "markov_w2.weight", dfl.rank)};
    } else if (!dfl.dspine) {
        dfl.sel_hidden = to_tq3(f, {"selector_hidden.weight"}, H);
        const std::string sp = "selector_predecessor.weight", ss = "selector_successor.weight";
        const bool q4k = q4k_rows(f, sp, dfl.rank) && q4k_rows(f, ss, dfl.rank);
        dfl.sel_prev = sel_table(f, sp, dfl.rank, q4k);
        dfl.sel_next = sel_table(f, ss, dfl.rank, q4k);
    }
    std::vector<std::string> kv_names;
    for (int l = 0; l < nl; ++l) {
        const auto p = "blk." + std::to_string(l) + ".";
        DFlashLayer L;
        L.attn_norm = f32_of(f, p + "attn_norm.weight", H);
        L.q_norm = f32_of(f, p + "attn_q_norm.weight", dfl.hd);
        L.k_norm = f32_of(f, p + "attn_k_norm.weight", dfl.hd);
        L.ffn_norm = f32_of(f, p + "ffn_norm.weight", H);
        if (!dfl.dspark && !dfl.dspine) {
            L.attn_conv_base = f32_of(f, p + "attn_conv_base", uint64_t(H) * 4);
            L.ffn_conv_base = f32_of(f, p + "ffn_conv_base", uint64_t(H) * 4);
            L.conv_attn = to_tq3(f, {p + "attn_conv_proj.weight"}, H);
            L.conv_ffn = to_tq3(f, {p + "ffn_conv_proj.weight"}, H);
        }
        L.w_qkv = to_tq3(f, {p + "attn_q.weight", p + "attn_k.weight", p + "attn_v.weight"}, H);
        L.wo = to_tq3(f, {p + "attn_output.weight"}, qd);
        L.w_gu = to_tq3(f, {p + "ffn_gate.weight", p + "ffn_up.weight"}, H);
        L.down = to_tq3(f, {p + "ffn_down.weight"}, F);
        dfl.L.push_back(L);
        kv_names.push_back(p + "attn_k.weight");
        kv_names.push_back(p + "attn_v.weight");
    }
    dfl.w_kv_all = to_tq3(f, kv_names, H);  // [l0 k | l0 v | l1 k | ...], each kd rows
    // sliding-window drafter: K/V ring of the window (+ one verify and one draft block, chunk-rounded)
    dfl.ring = dfl.window > 0 ? (dfl.window + NVER + dfl.block + 64 + 63) / 64 * 64 : 0;
    if (dfl.ring >= int(context_)) dfl.ring = 0;
    if (dfl.retr) {  // retrieval reads back at most the newest kDflRetrMaxChunks chunks: a ring that holds them, and
                     // scratch for [retrieved | recent | block]
        dfl.ring = (tqllm_cuda::kDflRetrMaxChunks * tqllm_cuda::kDflRetrChunk + dfl.recent + NVER + dfl.block + 64 + 63) / 64 * 64;
        if (dfl.ring >= int(context_)) dfl.ring = 0;
        const size_t kdb = size_t(dfl.kvheads) * dfl.hd;
        dfl_rscore = Buf(size_t(dfl.kvheads) * 4096 * 4);
        dfl_rsel = Buf(size_t(dfl.kvheads) * 128 * 4);
        dfl_rk = Buf((size_t(128) * 16 + dfl.recent + dfl.block + 64) * kdb * 2);
        dfl_rv = Buf((size_t(128) * 16 + dfl.recent + dfl.block + 64) * kdb * 2);
        dfl_rpos = Buf(sizeof(int));
    }
    alloc_dfl_state();
    const size_t B = size_t(dfl.block) * size_t(nslots);  // batched drafting: one block per slot
    if (size_t(NVER) < B) v_logits = Buf(B * cfg.vocab * 4);
    v_feat = Buf(size_t(NBUF) * nf * H * 2);
    feat1 = Buf(size_t(nf) * H * 2);
    d_x = Buf(B * H * 2);
    d_r = Buf(B * H * 2);
    d_a = Buf(B * H * 2);
    d_b = Buf(B * H * 2);
    d_dyn = Buf(B * size_t(L_conv_rows()) * 2);
    d_dynf = Buf(B * size_t(L_conv_rows()) * 2);
    d_te = Buf(B * H * 2);
    d_gate = Buf(B * dfl.rank * 2);
    if (dfl.dspark) {  // Markov head: unit gate on every rank; head-dim-256 drafter attention partials
        const std::vector<bf16> ones(B * dfl.rank, __float2bfloat16_rn(1.f));
        ck(cudaMemcpy(d_gate.p, ones.data(), ones.size() * 2, cudaMemcpyHostToDevice));
        dfl_part = Buf(size_t(tqllm_cuda::attention_gen256_partial_floats(dfl.heads, int(context_), dfl.nb)) * 4);
    }
    // block scratch at the drafter's widths: a MoE target's FFN (512 per expert) and attention buffers are narrower
    dd_t = Buf(B * qwen35::dflash_mix_cols(qd + 2 * kd, F) * 2);
    dd_act = Buf(B * size_t(F) * 2);
    dd_q = Buf(B * size_t(qd) * 2);
    dd_o = Buf(B * size_t(qd) * 2);
    dd_part = Buf(size_t(tqllm_cuda::attention_gen_partial_floats(
                      dfl.heads, qwen35::dflash_attn_rows(dfl.ring, dfl.retr ? 128 * 16 + dfl.recent + dfl.block + 64 : 0,
                                                          int(context_)),
                      dfl.block)) * 4);
    if (size_t(nf) * H > xh_cols || size_t(F) > xh_cols || size_t(qd) > xh_cols)
        throw std::runtime_error("DFlash2 drafter wider than the input scratch");
    d_vals = Buf(B * 16 * 4);
    d_idx = Buf(B * 16 * 4);
    d_cand = Buf(B * 16 * 4);
    d_score = Buf(B * 256 * 4);
    d_pos = Buf(2 * size_t(nslots) * sizeof(int));
    d_tok = Buf(B * 4);
    d_kv = Buf(size_t(NVER) * nl * 2 * kd * 2);
    // inject scratch for batches wider than the draft buffers (d_x / d_kv hold a draft block and NVER rows): prefill
    // injects in batches of DFlash::injBatch tokens, so the projections read each weight once per batch
    d_inj_g = Buf(size_t(DFlash::injBatch) * H * 2);
    d_inj_kv = Buf(size_t(DFlash::injBatch) * nl * 2 * kd * 2);
    d_topk = Buf(B * 64 * 16 * 8);
    if (dfl.dspine) load_dspine(f);
    if (const char * dv = opt.draft_vocab.c_str(); *dv && has_head8()) {
        // draft vocabulary (llama.cpp map format): those head8 rows in 4 bits; ids mapped on the device
        std::ifstream in(dv);
        std::string magic;
        uint64_t nv = 0, nd = 0;
        in >> magic >> nv >> nd;
        if (!in || nv != cfg.vocab || nd == 0) throw std::runtime_error(std::string("bad draft vocab file ") + dv);
        std::vector<uint32_t> ids(nd);
        for (auto & id : ids)
            if (!(in >> id) || id >= cfg.vocab) throw std::runtime_error("bad id in draft vocab file");
        dsub_ids = Buf(nd * 4);
        ck(cudaMemcpyAsync(dsub_ids.p, ids.data(), nd * 4, cudaMemcpyHostToDevice, stream));
        dsub_rows = int(nd);
        // the 4-bit head holds the same rows (both u4h of head8): read them through dsub_ids, no 0.2 GB copy
        if (!head4.p) build_head4();
        if (head4.p) {
            dsub_in_head4 = true;
            sync_ck();
        }
    }
    if (dsub_in_head4) {
    } else if (!opt.draft_vocab.empty() && has_head8()) {
        const uint64_t nd = uint64_t(dsub_rows);
        Buf w8(nd * H), sc8(nd * H / 16 * 2);
        if (h8_host) head8_rows_from_host(w8.as<int8_t>(), sc8.as<__half>(), int(nd));
        else {
            tqllm_cuda::gather_rows(this->w8(), w8.p, dsub_ids.as<uint32_t>(), int(nd), int64_t(H), stream);
            tqllm_cuda::gather_rows(s8(), sc8.p, dsub_ids.as<uint32_t>(), int(nd), int64_t(H) / 16 * 2, stream);
        }
        dsub_w = Buf(nd * H / 2);
        dsub_s = Buf(nd * H / 32 * 4);
        tqllm_cuda::u4h_from_i8h(w8.as<int8_t>(), sc8.as<__half>(), dsub_w.as<uint8_t>(), dsub_s.as<__half2>(),
                                 int64_t(nd) * H, stream);
        tqllm_cuda::u4h_tune(dsub_w.as<uint8_t>(), dsub_s.as<__half2>(), int(nd), H, stream);
        sync_ck();
    } else if (const char * dv2 = opt.draft_vocab.c_str(); *dv2 && lm_head.fmt && lm_head.fmt->row_bytes(int(H)) && !lm_head.fmt->parts()) {
        // LM head of a row-sliceable format (TQ4, NVF4, ...): the draft vocabulary rows gathered into a smaller matrix of
        // the same format (data and aux rows, row_bytes / aux_row_bytes)
        std::ifstream in(dv2);
        std::string magic;
        uint64_t nv = 0, nd = 0;
        in >> magic >> nv >> nd;
        if (!in || nv != cfg.vocab || nd == 0) throw std::runtime_error(std::string("bad draft vocab file ") + dv2);
        std::vector<uint32_t> ids(nd);
        for (auto & id : ids)
            if (!(in >> id) || id >= cfg.vocab) throw std::runtime_error("bad id in draft vocab file");
        dsub_ids = Buf(nd * 4);
        ck(cudaMemcpyAsync(dsub_ids.p, ids.data(), nd * 4, cudaMemcpyHostToDevice, stream));
        const size_t rb = lm_head.fmt->row_bytes(int(H)), ab = lm_head.fmt->aux_row_bytes(int(H));
        dsub_w = Buf(nd * rb);
        if (ab) dsub_s = Buf(nd * ab);
        tqllm_cuda::gather_rows(lm_head.p, dsub_w.p, dsub_ids.as<uint32_t>(), int(nd), int64_t(rb), stream);
        if (ab) tqllm_cuda::gather_rows(lm_head.aux, dsub_s.p, dsub_ids.as<uint32_t>(), int(nd), int64_t(ab), stream);
        sync_ck();
        dsub_mat = lm_head;
        dsub_mat.p = dsub_w.p;
        dsub_mat.aux = dsub_s.p;
        dsub_mat.rows = int(nd);
        dsub_rows = int(nd);
    }
    if (!head4.p && head8.p) build_head4();
    if (dfl.dspark && tree_mode) {  // tree verify is not yet greedy-identical to plain decode on this path (GB10 MoE)
        std::fprintf(stderr, "tqllm: DSpark drafter: chain verify (tree verify off)\n");
        tree_mode = defer = false;
    }
    dfl.present = true;
}

void Qwen35Engine::build_head4() {
    const int64_t n = int64_t(lm_head.rows) * cfg.hidden;
    if (head_k3 && cfg.hidden % 256) head_k3 = false;
    head4 = Buf(head_k3 ? size_t(n / 256) * 96 : size_t(n / 2));
    head4s = Buf(head_k3 ? size_t(n / 256) * 20 : size_t(n / 32) * 4);
    auto convert = [&](const int8_t * w, const __half * s, int64_t r0, int64_t nr) {
        const int64_t H = cfg.hidden;
        if (head_k3)
            tqllm_cuda::k3_from_i8h(w, s, head4.as<uint8_t>() + r0 * H / 256 * 96, head4s.as<uint8_t>() + r0 * H / 256 * 20,
                                    nr * H, stream);
        else
            tqllm_cuda::u4h_from_i8h(w, s, head4.as<uint8_t>() + r0 * H / 2, head4s.as<__half2>() + r0 * H / 32, nr * H, stream);
    };
    if (h8_host) {  // the int8 rows come back a chunk at a time by the copy engine: no kernel reads host memory
        const int H = int(cfg.hidden), rows = lm_head.rows, chunk = std::min(rows, kHead8Chunk);
        Buf w(size_t(chunk) * H), s(size_t(chunk) * H / 16 * 2);
        const auto * hw = static_cast<const int8_t *>(h8_host);
        const auto * hs = reinterpret_cast<const char *>(hw + size_t(rows) * H);
        for (int r0 = 0; r0 < rows; r0 += chunk) {
            const int nr = std::min(chunk, rows - r0);
            ck(cudaMemcpyAsync(w.p, hw + size_t(r0) * H, size_t(nr) * H, cudaMemcpyHostToDevice, stream));
            ck(cudaMemcpyAsync(s.p, hs + size_t(r0) * H / 16 * 2, size_t(nr) * H / 16 * 2, cudaMemcpyHostToDevice, stream));
            convert(w.as<int8_t>(), s.as<__half>(), r0, nr);
        }
        sync_ck();  // the staging is freed with this scope
    } else convert(w8(), s8(), 0, lm_head.rows);
    if (head_k3) tqllm_cuda::k3_tune(head4.as<uint8_t>(), head4s.as<uint8_t>(), lm_head.rows, int(cfg.hidden), stream);
    else tqllm_cuda::u4h_tune(head4.as<uint8_t>(), head4s.as<__half2>(), lm_head.rows, int(cfg.hidden), stream);
    h2_vals = Buf(size_t(NB) * 16 * 4);
    h2_idx = Buf(size_t(NB) * 16 * 4);
    h2_scr = Buf(size_t(NB) * 64 * 16 * 8);
    hs.init(lm_head.rows, int(cfg.hidden), NB, head_fp(), head4s.p, stream);  // first-pass error table (exact sampling)
    sync_ck();
}


// head in host memory: the int8 copy is built on the device a row chunk at a time and copied to host memory by the copy
// engine (no kernel touches host memory: zero-copy beside the copy engine's DMA faults PCIe GPUs); the load peak is one chunk
void Qwen35Engine::head8_to_host() {
    const int H = int(cfg.hidden), rows = lm_head.rows, chunk = std::min(rows, kHead8Chunk);
    const bool q5 = lm_head.type == GGML_Q5_K, q8 = lm_head.type == GGML_Q8_0;
    const size_t qrow = q8 ? size_t(H) / 32 * 34 : size_t(H) / 256 * (q5 ? 176 : 210);
    Buf w(size_t(chunk) * H), s(size_t(chunk) * H / 16 * 2);
    auto * hw = static_cast<int8_t *>(h8_host);
    auto * hs = reinterpret_cast<char *>(hw + size_t(rows) * H);
    for (int r0 = 0; r0 < rows; r0 += chunk) {
        const int nr = std::min(chunk, rows - r0);
        const char * src = static_cast<const char *>(lm_head.p) + size_t(r0) * qrow;
        if (q8) tqllm_cuda::q8_0_to_i8(src, w.as<int8_t>(), s.as<__half>(), nr, H, stream);
        else if (q5) tqllm_cuda::q5k_to_i8(src, w.as<int8_t>(), s.as<__half>(), nr, H, stream);
        else tqllm_cuda::q6k_to_i8(src, w.as<int8_t>(), s.as<__half>(), nr, H, stream);
        ck(cudaMemcpyAsync(hw + size_t(r0) * H, w.p, size_t(nr) * H, cudaMemcpyDeviceToHost, stream));
        ck(cudaMemcpyAsync(hs + size_t(r0) * H / 16 * 2, s.p, size_t(nr) * H / 16 * 2, cudaMemcpyDeviceToHost, stream));
    }
    sync_ck();
}

// the int8 head rows of dsub_ids (host memory) into w [n][H] / sc [n][H / 16] by the copy engine
void Qwen35Engine::head8_rows_from_host(int8_t * w, __half * sc, int n) {
    const size_t H = cfg.hidden, sb = H / 16 * 2;
    std::vector<uint32_t> ids(static_cast<size_t>(n));
    ck(cudaMemcpyAsync(ids.data(), dsub_ids.p, size_t(n) * 4, cudaMemcpyDeviceToHost, stream));
    sync_ck();
    const auto * hw = static_cast<const char *>(h8_host);
    const char * hs = hw + size_t(lm_head.rows) * H;
    std::vector<void *> dst; std::vector<const void *> src; std::vector<size_t> bytes;
    for (int i = 0; i < n; ++i) {
        dst.push_back(reinterpret_cast<char *>(w) + size_t(i) * H); src.push_back(hw + size_t(ids[size_t(i)]) * H); bytes.push_back(H);
        dst.push_back(reinterpret_cast<char *>(sc) + size_t(i) * sb); src.push_back(hs + size_t(ids[size_t(i)]) * sb); bytes.push_back(sb);
    }
    for (size_t at = 0; at < dst.size(); at += 8192) {
        const size_t cnt = std::min<size_t>(8192, dst.size() - at);
        ck(tqllm_cuda::memcpy_batch_async(dst.data() + at, src.data() + at, bytes.data() + at, cnt, stream));
    }
    sync_ck();
}

Mat Qwen35Engine::g_cat(const GgufFile & f, const std::vector<std::pair<std::string, int>> & parts, int cols) {
    uint32_t type = 0;
    bool mixed = false;
    for (const auto & [name, r] : parts) {
        const auto & t = gt(f, name);
        if (t.ne.size() != 2 || t.ne[0] != uint64_t(cols) || t.ne[1] != uint64_t(r))
            throw std::runtime_error("unexpected shape for " + name);
        mixed |= type && t.type != type;
        type = t.type;
    }
    // types whose loaders produce Plain-basis formats with strided output
    static const std::set<uint32_t> ok = {GGML_Q8_0, GGML_Q3_K, GGML_Q4_K, GGML_Q5_K, GGML_Q6_K, GGML_IQ3_XXS, GGML_IQ3_S, GGML_IQ4_XS, GGML_IQ4_NL, GGML_Q2_K, GGML_IQ2_XXS, GGML_IQ2_XS, GGML_IQ2_S, GGML_IQ1_S};
    const bool combinable =
        std::all_of(parts.begin(), parts.end(), [&](const auto & pr) { return ok.count(gt(f, pr.first).type) > 0; });
    if (mixed && !combinable) return {};
    if (combinable && mixed) {
        std::vector<Mat> ms;
        for (const auto & [name, r] : parts) ms.push_back(g_mat(f, name, r, cols));
        auto c = composite_format(std::move(ms));
        if (!c) throw std::runtime_error("cannot combine the formats of " + parts[0].first + " and its group");
        composites.push_back(std::move(c));
        return composite_mat(*composites.back());
    }
    int rows = 0;
    std::vector<char> host;
    for (const auto & [name, r] : parts) {
        const auto d = f.read(gt(f, name));
        host.insert(host.end(), d.begin(), d.end());
        rows += r;
    }
    if (type == GGML_BF16) return {put(host.data(), host.size()), type, rows, cols};
    if (type == GGML_F32) {
        const auto b = f32_to_bf16_host(host);
        return {put(b.data(), b.size()), GGML_BF16, rows, cols};
    }
    if (type == GGML_F16 && !mixed) {  // e.g. llama-quantize COPY keeps ssm_alpha / ssm_beta in F16
        const auto b = f16_to_bf16_host(host);
        return {put(b.data(), b.size()), GGML_BF16, rows, cols};
    }
    if (const auto * wf = weight_format(type)) return adopt(wf->load(host, rows, cols, uploader(), stream));
    return {};
}

const float * Qwen35Engine::g_f32(const GgufFile & f, const std::string & name, uint64_t n) {
    const auto & t = gt(f, name);
    if (t.type == GGML_BF16 && t.bytes == n * 2) {  // BF16 vectors (e.g. the MTP block's router in Unsloth MTP files): exact widening
        const auto raw = f.read(t);
        std::vector<float> w(n);
        const auto * h = reinterpret_cast<const uint16_t *>(raw.data());
        for (uint64_t i = 0; i < n; ++i) { const uint32_t u = uint32_t(h[i]) << 16; std::memcpy(&w[i], &u, 4); }
        return static_cast<const float *>(put(w.data(), w.size() * 4));
    }
    if (t.type != GGML_F32 || t.bytes != n * 4) throw std::runtime_error("expected F32[" + std::to_string(n) + "] " + name);
    const auto host = f.read(t);
    return static_cast<const float *>(put(host.data(), host.size()));
}

std::vector<char> Qwen35Engine::requant_fp_to_q8_host(uint32_t type, const char * data, size_t bytes) {
    const size_t n = bytes / 2;
    std::vector<char> q(n / 32 * 34);
    const auto * w = reinterpret_cast<const uint16_t *>(data);
    for (size_t b = 0; b < n / 32; ++b) {
        float v[32], amax = 0.f;
        for (int i = 0; i < 32; ++i) {
            if (type == GGML_BF16) {
                const uint32_t u = uint32_t(w[b * 32 + i]) << 16; std::memcpy(&v[i], &u, 4);
            } else {
                __half h; std::memcpy(&h, &w[b * 32 + i], 2); v[i] = __half2float(h);
            }
            amax = std::max(amax, std::fabs(v[i]));
        }
        const float d = amax / 127.f, id = d ? 1.f / d : 0.f;
        const __half dh = __float2half_rn(d);
        char * o = q.data() + b * 34; std::memcpy(o, &dh, 2);
        for (int i = 0; i < 32; ++i) o[2 + i] = char(int8_t(std::lround(v[i] * id)));
    }
    return q;
}

Mat Qwen35Engine::g_exps(const GgufFile & f, const std::string & name, int experts, int rows, int cols,
                         bool to_host, const std::string & extra) {
    const auto & t = gt(f, name);
    if (t.ne.size() != 3 || t.ne[0] != uint64_t(cols) || t.ne[1] != uint64_t(rows) || t.ne[2] != uint64_t(experts))
        throw std::runtime_error("unexpected expert tensor shape for " + name);
    const bool fp_exps = (t.type == GGML_BF16 || t.type == GGML_F16) && cols % 32 == 0;
    const auto * wf = expert_weight_format(fp_exps ? GGML_Q8_0 : t.type);
    if (!wf) throw std::runtime_error("no weight format for expert tensor type " + std::to_string(t.type) + " (" + name + ")");
    auto host = f.read(t);
    if (!extra.empty()) {
        const auto x = f.read(gt(f, extra));
        host.insert(host.end(), x.begin(), x.end());
    }
    if (fp_exps) host = requant_fp_to_q8_host(t.type, host.data(), host.size());
    Mat m = adopt(wf->load(host, (experts + !extra.empty()) * rows, cols, to_host ? host_uploader() : uploader(), stream));
    if (!m.fmt || !m.fmt->has_expert_matvec())
        throw std::runtime_error(name + ": its device format has no grouped expert projection");
    return m;
}

std::pair<Mat, Mat> Qwen35Engine::g_exps_split(const GgufFile & f, const std::string & name, int experts, int rows, int cols,
                                               const std::vector<char> & cold, const std::string & extra) {
    const auto & t = gt(f, name);
    if (t.ne.size() != 3 || t.ne[0] != uint64_t(cols) || t.ne[1] != uint64_t(rows) || t.ne[2] != uint64_t(experts))
        throw std::runtime_error("unexpected expert tensor shape for " + name);
    const bool fp_exps = (t.type == GGML_BF16 || t.type == GGML_F16) && cols % 32 == 0;
    const auto * wf = expert_weight_format(fp_exps ? GGML_Q8_0 : t.type);
    if (!wf) throw std::runtime_error("no weight format for expert tensor type " + std::to_string(t.type) + " (" + name + ")");
    const auto host = f.read(t);
    const size_t eb = host.size() / size_t(experts);
    std::vector<char> hb, cb;
    for (int e = 0; e < experts; ++e) {
        auto & dst = cold[size_t(e)] ? cb : hb;
        dst.insert(dst.end(), host.begin() + long(size_t(e) * eb), host.begin() + long(size_t(e + 1) * eb));
    }
    if (!extra.empty()) {
        const auto x = f.read(gt(f, extra));
        hb.insert(hb.end(), x.begin(), x.end());
    }
    const int nc = int(cb.size() / eb), nh = experts - nc + !extra.empty();
    if (fp_exps) {
        hb = requant_fp_to_q8_host(t.type, hb.data(), hb.size());
        cb = requant_fp_to_q8_host(t.type, cb.data(), cb.size());
    }
    Mat hot = adopt(wf->load(hb, nh * rows, cols, uploader(), stream));
    Mat cm = adopt(wf->load(cb, nc * rows, cols, host_uploader(), stream));
    for (const Mat * m : {&hot, &cm})
        if (!m->fmt || !m->fmt->has_expert_matvec()) throw std::runtime_error(name + ": its device format has no grouped expert projection");
    return {hot, cm};
}

}  // namespace qwen35_detail
}  // namespace tqllm
