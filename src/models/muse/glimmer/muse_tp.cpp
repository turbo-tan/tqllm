// In-process 2-GPU Tensor Parallel (TP=2) loader, memory allocator, DFlash2 sharded head top-k,
// and multi-device CUDA-Graph forward pass for MuseEngine.
#include "muse_engine.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace tqllm {
namespace muse_detail {
namespace {

uint16_t tp_f32_to_bf16_host(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

const char * tp_embed_type_name(uint32_t t) {
    switch (t) {
        case GGML_TQ3_4S: return "TQ3_4S";
        case GGML_Q6_K: return "Q6_K";
        case GGML_Q8_0: return "Q8_0";
        case GGML_Q4_K: return "Q4_K";
        case GGML_Q3_K: return "Q3_K";
        case GGML_Q5_K: return "Q5_K";
        case GGML_IQ3_S: return "IQ3_S";
        case GGML_IQ4_XS: return "IQ4_XS";
        case GGML_FQ4: return "FQ4";
        case GGML_NVFP4G: return "NVFP4G";
        case GGML_BF16: return "BF16";
        default: return "other";
    }
}

bool tp_has_native_embed(uint32_t t) {
    switch (t) {
        case GGML_TQ3_4S:
        case GGML_Q6_K:
        case GGML_Q8_0:
        case GGML_Q4_K:
        case GGML_Q3_K:
        case GGML_Q5_K:
        case GGML_IQ3_S:
        case GGML_IQ4_XS:
        case GGML_FQ4:
        case GGML_NVFP4G:
        case GGML_BF16:
            return true;
        default:
            return false;
    }
}

mk::PrepOut tp_prep_mode_for(const Mat & m) {
    const Basis b = m.fmt->basis();
    if (b == Basis::Plain) {
        return mk::PrepOut::F16Plain;
    }
    if (b == Basis::Tq3Rot32 && (m.cols % 32) == 0) {
        return mk::PrepOut::F16Tq3Rot32;
    }
    if (b == Basis::Tq4Rot128 && (m.cols % 128) == 0) {
        return mk::PrepOut::F16Tq4Rot128;
    }
    return mk::PrepOut::Bf16;
}

const char * tp_kv_bits_label(int bits) {
    if (bits == 8) return "Q8-g32";
    if (bits == 4) return "Q4-g32";
    return "BF16";
}

size_t tp_alloc_kv_plane(int bits, size_t pos_cap, size_t n_head_kv, size_t kd, Buf & plane, Buf & scales) {
    if (bits == 8) {
        plane = Buf(pos_cap * n_head_kv * 128u);
        scales = Buf(pos_cap * n_head_kv * 8u);
        return plane.n + scales.n;
    }
    if (bits == 4) {
        plane = Buf(pos_cap * n_head_kv * 64u);
        scales = Buf(pos_cap * n_head_kv * 8u);
        return plane.n + scales.n;
    }
    plane = Buf(pos_cap * kd * 2u);
    return plane.n;
}

bool type_col_split_ok(uint32_t type, uint64_t cols_half) {
    if (type == GGML_TQ3_4S || type == GGML_MXFP8) return false;
    uint64_t blk_e = 0, blk_b = 0;
    if (!gguf_block_layout(type, blk_e, blk_b) || blk_e == 0) return false;
    if ((cols_half % blk_e) != 0) return false;
    if ((type == GGML_TQT || type == GGML_TQT3 || type == GGML_TQ4) && (cols_half % 128u) != 0) return false;
    if (type == GGML_TQ3 && (cols_half % 128u) != 0) return false;
    return true;
}

bool type_row_split_ok(uint32_t type, uint64_t cols_full) {
    if (type == GGML_TQ3_4S || type == GGML_MXFP8) return false;
    uint64_t blk_e = 0, blk_b = 0;
    if (!gguf_block_layout(type, blk_e, blk_b) || blk_e == 0) return false;
    return (cols_full % blk_e) == 0;
}

std::vector<char> slice_rows_raw(uint32_t type, const std::vector<char> & raw,
                                 int total_rows, int cols, int row0, int nrows) {
    uint64_t blk_e = 0, blk_b = 0;
    if (!gguf_block_layout(type, blk_e, blk_b) || blk_e == 0 || (uint64_t(cols) % blk_e) != 0) {
        throw std::runtime_error("muse tp: cannot row-slice ggml type " + std::to_string(type));
    }
    const size_t row_b = size_t((uint64_t(cols) / blk_e) * blk_b);
    if (raw.size() != size_t(total_rows) * row_b || row0 < 0 || nrows <= 0 || row0 + nrows > total_rows) {
        throw std::runtime_error("muse tp: row-slice bounds/size mismatch");
    }
    const size_t off = size_t(row0) * row_b;
    const size_t len = size_t(nrows) * row_b;
    return std::vector<char>(raw.data() + off, raw.data() + off + len);
}

std::vector<char> slice_cols_raw(uint32_t type, const std::vector<char> & raw,
                                 int rows, int total_cols, int col0, int ncols) {
    uint64_t blk_e = 0, blk_b = 0;
    if (!gguf_block_layout(type, blk_e, blk_b) || blk_e == 0 ||
        (uint64_t(total_cols) % blk_e) != 0 || (uint64_t(col0) % blk_e) != 0 || (uint64_t(ncols) % blk_e) != 0) {
        throw std::runtime_error("muse tp: cannot column-slice ggml type " + std::to_string(type));
    }
    const size_t full_rb = size_t((uint64_t(total_cols) / blk_e) * blk_b);
    const size_t col_off = size_t((uint64_t(col0) / blk_e) * blk_b);
    const size_t sub_rb = size_t((uint64_t(ncols) / blk_e) * blk_b);
    if (raw.size() != size_t(rows) * full_rb || col0 < 0 || ncols <= 0 || col0 + ncols > total_cols) {
        throw std::runtime_error("muse tp: column-slice bounds/size mismatch");
    }
    std::vector<char> out(size_t(rows) * sub_rb);
    for (int r = 0; r < rows; ++r) {
        std::memcpy(out.data() + size_t(r) * sub_rb,
                    raw.data() + size_t(r) * full_rb + col_off,
                    sub_rb);
    }
    return out;
}

std::vector<float> read_norm_f32(const GgufFile & f, const std::string & name) {
    const auto & t = f.tensors.at(name);
    const std::vector<char> raw = f.read(t);
    uint64_t n = 1;
    for (uint64_t d : t.ne) n *= d;
    std::vector<float> fl(size_t(n), 0.0f);
    if (t.type == GGML_F32) {
        std::memcpy(fl.data(), raw.data(), fl.size() * sizeof(float));
    } else {
        dequantize_host(t.type, raw.data(), fl.data(), int64_t(n));
    }
    return fl;
}

}  // namespace

bool MuseEngine::can_tp2(const GgufFile & f) const {
    if (hp.arch_kind != MuseArchKind::Glimmer || hp.n_layer < 1 || hp.n_embd_head_k != 128) return false;
    if ((hp.n_head % 2u) != 0u || (hp.n_head_kv % 2u) != 0u) return false;
    if ((hp.n_ff % 2u) != 0u || (hp.vocab_size % 32u) != 0u) return false;

    const uint64_t H = hp.n_embd;
    const uint64_t QD_loc = hp.q_dim() / 2u;
    const uint64_t FF_loc = hp.n_ff / 2u;

    auto th_it = f.tensors.find("output.weight");
    if (th_it == f.tensors.end() || !type_row_split_ok(th_it->second.type, H)) return false;

    const bool fused_qkv = muse_uses_fused_qkv(f, hp);
    for (uint32_t l = 0; l < hp.n_layer; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        if (fused_qkv) {
            if (!type_row_split_ok(f.tensors.at(p + "attn_qkv.weight").type, H)) return false;
        } else {
            if (!type_row_split_ok(f.tensors.at(p + "attn_q.weight").type, H) ||
                !type_row_split_ok(f.tensors.at(p + "attn_k.weight").type, H) ||
                !type_row_split_ok(f.tensors.at(p + "attn_v.weight").type, H)) {
                return false;
            }
        }
        if (!type_row_split_ok(f.tensors.at(p + "attn_gate.weight").type, H) ||
            !type_row_split_ok(f.tensors.at(p + "ffn_gate.weight").type, H) ||
            !type_row_split_ok(f.tensors.at(p + "ffn_up.weight").type, H)) {
            return false;
        }
        if (!type_col_split_ok(f.tensors.at(p + "attn_output.weight").type, QD_loc) ||
            !type_col_split_ok(f.tensors.at(p + "ffn_down.weight").type, FF_loc)) {
            return false;
        }
    }
    return true;
}

void MuseEngine::load_tp(const GgufFile & f) {
    const bool fused_qkv = muse_uses_fused_qkv(f, hp);
    const int H = int(hp.n_embd);
    const int QD = int(hp.q_dim());
    const int KD = int(hp.kv_dim());
    const int FF = int(hp.n_ff);
    const int V = int(hp.vocab_size);
    const int QD_loc = QD / 2;
    const int KD_loc = KD / 2;
    const int FF_loc = FF / 2;
    const int V_loc = V / 2;

    // 1. Replicate quantized token_embd.weight across both ranks so rank 1 needs zero token-embedding P2P transfer.
    {
        const auto & te = f.tensors.at("token_embd.weight");
        const std::vector<char> raw_e = f.read(te);
        if (tp_has_native_embed(te.type)) {
            for (int r = 0; r < 2; ++r) {
                ScopedRank sr(*this, r);
                cur().tp_embd = {put_raw(raw_e.data(), raw_e.size()), te.type, V, H, nullptr, nullptr};
            }
        } else {
            const int64_t nel = int64_t(V) * int64_t(H);
            const size_t elems = size_t(nel);
            std::vector<float> fl(elems);
            dequantize_host(te.type, raw_e.data(), fl.data(), nel);
            std::vector<uint16_t> bf(elems);
            for (size_t i = 0; i < bf.size(); ++i) bf[i] = tp_f32_to_bf16_host(fl[i]);
            for (int r = 0; r < 2; ++r) {
                ScopedRank sr(*this, r);
                cur().tp_embd = Mat{put_raw(bf.data(), bf.size() * 2u), GGML_BF16, V, H, nullptr, nullptr};
            }
        }
        embd_ = devs_[0].tp_embd;
    }

    // 2. Row-shard output.weight [0..V/2) and [V/2..V); replicate output_norm.weight.
    {
        const auto & th = f.tensors.at("output.weight");
        const std::vector<char> raw_h = f.read(th);
        const std::vector<float> on_f32 = read_norm_f32(f, "output_norm.weight");
        for (int r = 0; r < 2; ++r) {
            ScopedRank sr(*this, r);
            const std::vector<char> sub_h = slice_rows_raw(th.type, raw_h, V, H, r * V_loc, V_loc);
            cur().tp_head = load_matrix_raw(th.type, sub_h, V_loc, H, "output.weight[tp]");
            tile_dense(cur().tp_head, cur().stream);
            cur().tp_out_norm = Buf(on_f32.size() * sizeof(float));
            ck(cudaMemcpyAsync(cur().tp_out_norm.p, on_f32.data(), cur().tp_out_norm.n,
                               cudaMemcpyHostToDevice, cur().stream));
            ck(cudaStreamSynchronize(cur().stream));
        }
        head_ = devs_[0].tp_head;
    }

    devs_[0].tp_layers.resize(hp.n_layer);
    devs_[1].tp_layers.resize(hp.n_layer);

    // 3. Shard all 52 layers in one pass over the source tensors.
    for (uint32_t l = 0; l < hp.n_layer; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        const auto & tg = f.tensors.at(p + "attn_gate.weight");
        const std::vector<char> raw_g = f.read(tg);

        uint32_t q_type = 0, k_type = 0, v_type = 0;
        std::vector<char> raw_q, raw_k, raw_v;
        if (fused_qkv) {
            const auto & tqkv = f.tensors.at(p + "attn_qkv.weight");
            const std::vector<char> rqkv = f.read(tqkv);
            q_type = k_type = v_type = tqkv.type;
            raw_q = slice_rows_raw(q_type, rqkv, QD + 2 * KD, H, 0, QD);
            raw_k = slice_rows_raw(k_type, rqkv, QD + 2 * KD, H, QD, KD);
            raw_v = slice_rows_raw(v_type, rqkv, QD + 2 * KD, H, QD + KD, KD);
        } else {
            const auto & tq = f.tensors.at(p + "attn_q.weight");
            const auto & tk = f.tensors.at(p + "attn_k.weight");
            const auto & tv = f.tensors.at(p + "attn_v.weight");
            q_type = tq.type;
            k_type = tk.type;
            v_type = tv.type;
            raw_q = f.read(tq);
            raw_k = f.read(tk);
            raw_v = f.read(tv);
        }

        const auto & to = f.tensors.at(p + "attn_output.weight");
        const std::vector<char> raw_o = f.read(to);
        const auto & tfg = f.tensors.at(p + "ffn_gate.weight");
        const auto & tfu = f.tensors.at(p + "ffn_up.weight");
        const std::vector<char> raw_fg = f.read(tfg);
        const std::vector<char> raw_fu = f.read(tfu);
        const auto & tfd = f.tensors.at(p + "ffn_down.weight");
        const std::vector<char> raw_fd = f.read(tfd);

        const std::vector<float> n_attn = read_norm_f32(f, p + "attn_norm.weight");
        const std::vector<float> n_apost = read_norm_f32(
            f, f.tensors.count(p + "post_attention_norm.weight") ? (p + "post_attention_norm.weight") : (p + "attn_post_norm.weight"));
        const std::vector<float> n_q = read_norm_f32(f, p + "attn_q_norm.weight");
        const std::vector<float> n_k = read_norm_f32(f, p + "attn_k_norm.weight");
        const std::vector<float> n_ffn = read_norm_f32(f, p + "ffn_norm.weight");
        const std::vector<float> n_fpost = read_norm_f32(
            f, f.tensors.count(p + "post_ffw_norm.weight") ? (p + "post_ffw_norm.weight") : (p + "ffn_post_norm.weight"));

        for (int r = 0; r < 2; ++r) {
            ScopedRank sr(*this, r);
            LayerWeights & L = cur().tp_layers[l];

            const std::vector<char> sq = slice_rows_raw(q_type, raw_q, QD, H, r * QD_loc, QD_loc);
            const std::vector<char> sk = slice_rows_raw(k_type, raw_k, KD, H, r * KD_loc, KD_loc);
            const std::vector<char> sv = slice_rows_raw(v_type, raw_v, KD, H, r * KD_loc, KD_loc);
            const std::vector<char> sg = slice_rows_raw(tg.type, raw_g, QD, H, r * QD_loc, QD_loc);

            if (q_type == k_type && q_type == v_type && q_type == tg.type) {
                std::vector<char> rqkvg;
                rqkvg.reserve(sq.size() + sk.size() + sv.size() + sg.size());
                rqkvg.insert(rqkvg.end(), sq.begin(), sq.end());
                rqkvg.insert(rqkvg.end(), sk.begin(), sk.end());
                rqkvg.insert(rqkvg.end(), sv.begin(), sv.end());
                rqkvg.insert(rqkvg.end(), sg.begin(), sg.end());
                L.qkvg = load_matrix_raw(q_type, rqkvg, 2 * QD_loc + 2 * KD_loc, H, p + "attn_qkvg[tp]");
                L.has_qkvg = true;
            } else {
                L.q = load_matrix_raw(q_type, sq, QD_loc, H, p + "attn_q[tp]");
                L.k = load_matrix_raw(k_type, sk, KD_loc, H, p + "attn_k[tp]");
                L.v = load_matrix_raw(v_type, sv, KD_loc, H, p + "attn_v[tp]");
                L.attn_gate = load_matrix_raw(tg.type, sg, QD_loc, H, p + "attn_gate[tp]");
            }

            const std::vector<char> so = slice_cols_raw(to.type, raw_o, H, QD, r * QD_loc, QD_loc);
            L.o = load_matrix_raw(to.type, so, H, QD_loc, p + "attn_output[tp]");

            const std::vector<char> sfg = slice_rows_raw(tfg.type, raw_fg, FF, H, r * FF_loc, FF_loc);
            const std::vector<char> sfu = slice_rows_raw(tfu.type, raw_fu, FF, H, r * FF_loc, FF_loc);
            if (tfg.type == tfu.type) {
                std::vector<char> rgu;
                rgu.reserve(sfg.size() + sfu.size());
                rgu.insert(rgu.end(), sfg.begin(), sfg.end());
                rgu.insert(rgu.end(), sfu.begin(), sfu.end());
                L.gate_up = load_matrix_raw(tfg.type, rgu, 2 * FF_loc, H, p + "ffn_gate_up[tp]");
                L.has_gate_up = true;
            } else {
                L.ffn_gate = load_matrix_raw(tfg.type, sfg, FF_loc, H, p + "ffn_gate[tp]");
                L.ffn_up = load_matrix_raw(tfu.type, sfu, FF_loc, H, p + "ffn_up[tp]");
            }

            const std::vector<char> sfd = slice_cols_raw(tfd.type, raw_fd, H, FF, r * FF_loc, FF_loc);
            L.ffn_down = load_matrix_raw(tfd.type, sfd, H, FF_loc, p + "ffn_down[tp]");

            auto up_vec = [&](const std::vector<float> & v) {
                Buf b(v.size() * sizeof(float));
                ck(cudaMemcpyAsync(b.p, v.data(), b.n, cudaMemcpyHostToDevice, cur().stream));
                return b;
            };
            L.attn_norm = up_vec(n_attn);
            L.attn_post_norm = up_vec(n_apost);
            L.q_norm = up_vec(n_q);
            L.k_norm = up_vec(n_k);
            L.ffn_norm = up_vec(n_ffn);
            L.ffn_post_norm = up_vec(n_fpost);
            ck(cudaStreamSynchronize(cur().stream));
        }
    }

    const char * body_fmt = "none";
    if (!devs_[0].tp_layers.empty()) {
        const auto & L0 = devs_[0].tp_layers[0];
        const Mat & m0 = L0.has_gate_up ? L0.gate_up : L0.ffn_gate;
        body_fmt = m0.fmt ? m0.fmt->name() : "none";
    }
    const char * head_fmt = head_.fmt ? head_.fmt->name() : "none";
    kernels_tag_ = std::string("muse-glimmer/") + body_fmt + "/head:" + head_fmt +
                   "/embd:" + tp_embed_type_name(embd_.type) + "/tp:2";
}

void MuseEngine::allocate_tp() {
    const size_t H = hp.n_embd;
    const size_t QD_loc = hp.q_dim() / 2u;
    const size_t KD_loc = hp.kv_dim() / 2u;
    const size_t FF_loc = hp.n_ff / 2u;
    const size_t NH_loc = hp.n_head / 2u;
    const size_t NKV_loc = hp.n_head_kv / 2u;
    const size_t V = hp.vocab_size;
    const size_t V_loc = V / 2u;
    const size_t qkvg_rows = 2u * QD_loc + 2u * KD_loc;
    const size_t gu_rows = 2u * FF_loc;

    const uint32_t est_ring = (hp.n_embd_head_k == 128 && hp.n_swa > 0)
        ? muse_swa_ring_size(hp.n_swa, context_, 1024u)
        : context_;
    const size_t k_plane_per = (k_bits_ == 8) ? (NKV_loc * 136u) : (k_bits_ == 4 ? (NKV_loc * 72u) : (KD_loc * 2u));
    const size_t v_plane_per = (v_bits_ == 8) ? (NKV_loc * 136u) : (v_bits_ == 4 ? (NKV_loc * 72u) : (KD_loc * 2u));

    const int dup = (devs_[0].dev == devs_[1].dev) ? 2 : 1;
    std::vector<size_t> rank_free(2, 0);
    size_t kv_est_per_rank = 0;
    for (uint32_t l = 0; l < hp.n_layer; ++l) {
        if (hp.is_swa(l)) {
            kv_est_per_rank += size_t(est_ring) * KD_loc * 4u;
        } else {
            kv_est_per_rank += size_t(context_) * (k_plane_per + v_plane_per);
        }
    }

    int min_target_rows = 2048;
    for (int r = 0; r < 2; ++r) {
        ScopedRank sr(*this, r);
        size_t fb = 0, tb = 0;
        ck(cudaMemGetInfo(&fb, &tb));
        fb /= size_t(dup);
        rank_free[size_t(r)] = fb;

        int tr = 128;
        if (fb > kv_est_per_rank + (6ULL << 30)) tr = 2048;
        else if (fb > kv_est_per_rank + (3ULL << 30)) tr = 1024;
        else if (fb > kv_est_per_rank + (1536ULL << 20)) tr = 512;
        else if (fb > kv_est_per_rank + (768ULL << 20)) tr = 256;
        min_target_rows = std::min(min_target_rows, tr);
    }
    if (hp.n_embd_head_k == 128 && hp.n_swa > 0 && context_ > 2u * hp.n_swa) {
        min_target_rows = std::min<int>(min_target_rows, std::max<int>(128, int(context_ / 2u)));
    }
    rows_ = std::max(1, std::min<int>(min_target_rows, int(context_)));

    const size_t R = size_t(rows_);
    const size_t max_in = std::max({H, QD_loc, FF_loc});
    const size_t max_out = std::max({H, qkvg_rows, gu_rows});

    ck(cudaMallocHost(reinterpret_cast<void **>(&h_pos_), sizeof(int)));
    ck(cudaMallocHost(reinterpret_cast<void **>(&h_tokens_), R * sizeof(uint32_t)));
    ck(cudaMallocHost(reinterpret_cast<void **>(&h_amax_), sizeof(uint32_t)));
    ck(cudaHostAlloc(reinterpret_cast<void **>(&h_verify_amax_), size_t(kMaxVerifyN) * sizeof(uint32_t),
                     cudaHostAllocMapped | cudaHostAllocPortable));
    ck(cudaMallocHost(reinterpret_cast<void **>(&h_top16_v_), size_t(kMaxVerifyN) * 16u * sizeof(float)));
    ck(cudaMallocHost(reinterpret_cast<void **>(&h_top16_i_), size_t(kMaxVerifyN) * 16u * sizeof(uint32_t)));
    ck(cudaMallocHost(reinterpret_cast<void **>(&h_tree_dep_), size_t(kMaxVerifyN) * sizeof(int)));
    ck(cudaMallocHost(reinterpret_cast<void **>(&h_tree_anc_), size_t(kMaxVerifyN) * sizeof(uint16_t)));
    ck(cudaMallocHost(reinterpret_cast<void **>(&h_tree_path_), size_t(kMaxVerifyN) * sizeof(int)));
    ck(cudaMallocHost(reinterpret_cast<void **>(&h_tree_kv_descs_),
                      std::max<size_t>(1u, size_t(hp.n_layer)) * sizeof(mk::MuseTreeKvDesc)));

    const bool need_host_stage = (!p2p_uva_ && devs_[0].dev != devs_[1].dev);
    if (need_host_stage) {
        const unsigned map_flags = cudaHostAllocMapped | cudaHostAllocPortable;
        for (int r = 0; r < 2; ++r) {
            for (int p = 0; p < 2; ++p) {
                ck(cudaHostAlloc(&h_tp_proj_[r][p], R * H * sizeof(bf16), map_flags));
                ck(cudaHostAlloc(&h_tp_amax_[r][p], size_t(kMaxVerifyN) * sizeof(float), map_flags));
                ck(cudaHostAlloc(&h_tp_q16_[r][p], size_t(kMaxVerifyN) * H * sizeof(int16_t), map_flags));
                ck(cudaHostAlloc(&h_tp_q16s_[r][p], (size_t(kMaxVerifyN) + 4u) * sizeof(float), map_flags));
            }
        }
        ck(cudaHostAlloc(reinterpret_cast<void **>(&h_tp_best_v_), size_t(kMaxVerifyN) * sizeof(float), map_flags));
        ck(cudaHostAlloc(reinterpret_cast<void **>(&h_tp_best_i_), size_t(kMaxVerifyN) * sizeof(uint32_t), map_flags));
        ck(cudaHostAlloc(reinterpret_cast<void **>(&h_tp_hlog1_), size_t(kMaxVerifyN) * V_loc * sizeof(float), cudaHostAllocPortable));
        if (drafter_) {
            const size_t B = size_t(drafter_->block());
            ck(cudaHostAlloc(&h_tp_dfl_x_, B * H * sizeof(bf16), map_flags));
            ck(cudaHostAlloc(reinterpret_cast<void **>(&h_tp_dfl_v1_), B * 16u * sizeof(float), map_flags));
            ck(cudaHostAlloc(reinterpret_cast<void **>(&h_tp_dfl_i1_), B * 16u * sizeof(uint32_t), map_flags));
        }
    }

    for (int r = 0; r < 2; ++r) {
        ScopedRank sr(*this, r);
        DevCtx & D = cur();
        if (need_host_stage) {
            for (int p = 0; p < 2; ++p) {
                ck(cudaHostGetDevicePointer(reinterpret_cast<void **>(&D.tp_map_self[p]), h_tp_proj_[r][p], 0));
                ck(cudaHostGetDevicePointer(reinterpret_cast<void **>(const_cast<bf16 **>(&D.tp_map_peer[p])), h_tp_proj_[1 - r][p], 0));
                ck(cudaHostGetDevicePointer(reinterpret_cast<void **>(&D.tp_map_amax_self[p]), h_tp_amax_[r][p], 0));
                ck(cudaHostGetDevicePointer(reinterpret_cast<void **>(const_cast<float **>(&D.tp_map_amax_peer[p])), h_tp_amax_[1 - r][p], 0));
                ck(cudaHostGetDevicePointer(reinterpret_cast<void **>(&D.tp_map_q16_self[p]), h_tp_q16_[r][p], 0));
                ck(cudaHostGetDevicePointer(reinterpret_cast<void **>(const_cast<int16_t **>(&D.tp_map_q16_peer[p])), h_tp_q16_[1 - r][p], 0));
                ck(cudaHostGetDevicePointer(reinterpret_cast<void **>(&D.tp_map_q16s_self[p]), h_tp_q16s_[r][p], 0));
                ck(cudaHostGetDevicePointer(reinterpret_cast<void **>(const_cast<float **>(&D.tp_map_q16s_peer[p])), h_tp_q16s_[1 - r][p], 0));
            }
            ck(cudaHostGetDevicePointer(reinterpret_cast<void **>(&D.tp_map_best_v), h_tp_best_v_, 0));
            ck(cudaHostGetDevicePointer(reinterpret_cast<void **>(&D.tp_map_best_i), h_tp_best_i_, 0));
            if (drafter_) {
                ck(cudaHostGetDevicePointer(reinterpret_cast<void **>(&D.tp_map_dfl_x), h_tp_dfl_x_, 0));
                ck(cudaHostGetDevicePointer(reinterpret_cast<void **>(&D.tp_map_dfl_v1), h_tp_dfl_v1_, 0));
                ck(cudaHostGetDevicePointer(reinterpret_cast<void **>(&D.tp_map_dfl_i1), h_tp_dfl_i1_, 0));
            }
        }
        D.x = Buf(R * H * 2u);
        D.norm = Buf(R * H * 2u);
        D.qkvg = Buf(R * qkvg_rows * 2u);
        D.q = Buf(R * QD_loc * 2u);
        D.attn = Buf(R * QD_loc * 2u);
        D.proj = Buf(R * H * 2u);
        D.proj2 = Buf(R * H * 2u);
        if (!p2p_uva_ && !need_host_stage) {
            D.peer_proj = Buf(R * H * 2u);
        }
        D.gate_up = Buf(R * gu_rows * 2u);
        D.mlp = Buf(R * FF_loc * 2u);
        D.xh = Buf(std::max<size_t>(R, size_t(kMaxVerifyN) + 2u) * max_in * sizeof(__half));
        {
            const size_t max_in_pad = std::max<size_t>(256u, (max_in + 255u) & ~size_t(255u));
            D.fq4_xt = Buf(size_t(kMaxVerifyN) * max_in_pad);
            D.fq4_meta = Buf(size_t(kMaxVerifyN) * (max_in_pad / 256u) * sizeof(tqllm_cuda::Fq4ActGrp));
        }
        D.dpos = Buf(sizeof(int));
        D.d_tree_dep = Buf(size_t(kMaxVerifyN) * sizeof(int));
        D.d_tree_anc = Buf(size_t(kMaxVerifyN) * sizeof(uint16_t));
        D.d_tree_path = Buf(size_t(kMaxVerifyN) * sizeof(int));
        if (hp.n_layer > 0) {
            D.d_tree_kv_descs = Buf(size_t(hp.n_layer) * sizeof(mk::MuseTreeKvDesc));
        }
        D.tp_tokens = Buf(R * sizeof(uint32_t));
        for (int p = 0; p < 2; ++p) {
            D.tp_proj_f32[p] = Buf(size_t(kMaxVerifyN) * H * sizeof(float));
            D.tp_amax_self[p] = Buf(size_t(kMaxVerifyN) * sizeof(float));
        }

        D.tp_hlog = Buf(size_t(kMaxVerifyN) * V_loc * sizeof(float));
        if (r == 0 && need_host_stage) {
            D.tp_peer_hlog = Buf(size_t(kMaxVerifyN) * V_loc * sizeof(float));
        }
        const size_t tp_amax_blks = std::max<size_t>(
            size_t(mk::kArgmaxBlocks), size_t(tqllm_cuda::fq4_argmax_blocks(int(V_loc))));
        D.tp_part_v = Buf(size_t(kMaxVerifyN) * tp_amax_blks * sizeof(float));
        D.tp_part_i = Buf(size_t(kMaxVerifyN) * tp_amax_blks * sizeof(uint32_t));
        D.tp_best_v = Buf(size_t(kMaxVerifyN) * sizeof(float));
        D.tp_best_i = Buf(size_t(kMaxVerifyN) * sizeof(uint32_t));

        if (drafter_) {
            const size_t B = size_t(drafter_->block());
            D.tp_dfl_log = Buf(B * V_loc * sizeof(float));
            const size_t mult = (r == 0 && !p2p_uva_) ? 2u : 1u;
            D.tp_dfl_v = Buf(mult * B * 16u * sizeof(float));
            D.tp_dfl_i = Buf(mult * B * 16u * sizeof(uint32_t));
            if (r == 1) {
                if (!p2p_uva_) {
                    D.tp_dfl_x = Buf(B * H * sizeof(bf16));
                }
                D.tp_dfl_scr = Buf(std::max(B * 64u * 16u * 8u, tqllm_cuda::u4h_topk16_scratch_bytes(int(B))));
            }
        }

        if (r == 0) {
            logits_ = Buf(V * sizeof(float));
            vlog_ = Buf(size_t(kMaxVerifyN) * V * sizeof(float));
            amax_ = Buf(sizeof(uint32_t));
            verify_amax_ = Buf(size_t(kMaxVerifyN) * sizeof(uint32_t));
            top16_v_ = Buf(size_t(kMaxVerifyN) * 16u * sizeof(float));
            top16_i_ = Buf(size_t(kMaxVerifyN) * 16u * sizeof(uint32_t));
            top16_scr_ = Buf(size_t(kMaxVerifyN) * 64u * 16u * 8u);
            ck(cudaHostGetDevicePointer(reinterpret_cast<void **>(&d_verify_amax_map_), h_verify_amax_, 0));
            if (drafter_) {
                feat_ = Buf(R * size_t(drafter_->features()) * sizeof(bf16));
            }
        }

        const bool allow_full_dequant = (rank_free[size_t(r)] > kv_est_per_rank + (3ULL << 30));
        size_t need_gemm_elems = 0;
        auto consider_mat = [&](const Mat & m) {
            if (!m.fmt || !m.p) return;
            const int fused_cap = std::max(128, m.fmt->fused_gemm_cols());
            if (m.fmt->has_gemm() && rows_ <= fused_cap) return;
            if (rows_ <= m.fmt->max_matvec_cols()) return;
            const size_t full = size_t(m.rows) * size_t(m.cols);
            const bool sliceable = m.fmt->row_bytes(m.cols) > 0;
            const size_t cap = (allow_full_dequant || !sliceable)
                ? full
                : std::min<size_t>(full, size_t(8192) * size_t(m.cols));
            need_gemm_elems = std::max(need_gemm_elems, cap);
        };
        for (uint32_t l = 0; l < hp.n_layer; ++l) {
            const auto & L = D.tp_layers[l];
            if (L.has_qkvg) consider_mat(L.qkvg);
            else { consider_mat(L.q); consider_mat(L.k); consider_mat(L.v); consider_mat(L.attn_gate); }
            consider_mat(L.o);
            if (L.has_gate_up) consider_mat(L.gate_up);
            else { consider_mat(L.ffn_gate); consider_mat(L.ffn_up); }
            consider_mat(L.ffn_down);
        }
        if (need_gemm_elems > 0) {
            D.gemm_w_elems = need_gemm_elems;
            D.gemm_w = Buf(D.gemm_w_elems * sizeof(__half));
            const bool use_i8 = tqllm_cuda::Int8Gemm::default_on() && tqllm_cuda::Int8Gemm::supported() && (max_out % 4 == 0);
            D.gemm_c = Buf(R * max_out * (use_i8 ? sizeof(int32_t) : sizeof(__half)));
            if (use_i8) {
                D.i8_min_n = 17;
                const size_t max_k = std::max<size_t>(H, FF_loc);
                size_t max_rows_mat = max_out;
                for (uint32_t l = 0; l < hp.n_layer; ++l) {
                    const auto & L = D.tp_layers[l];
                    auto upd = [&](const Mat & m) {
                        if (m.p) max_rows_mat = std::max<size_t>(max_rows_mat, size_t(m.rows));
                    };
                    if (L.has_qkvg) upd(L.qkvg);
                    else { upd(L.q); upd(L.k); upd(L.v); upd(L.attn_gate); }
                    upd(L.o);
                    if (L.has_gate_up) upd(L.gate_up);
                    else { upd(L.ffn_gate); upd(L.ffn_up); }
                    upd(L.ffn_down);
                }
                D.i8 = std::make_unique<tqllm_cuda::Int8Gemm>();
                D.i8->init(D.gemm_w_elems, R * max_k, int(max_rows_mat), int(R),
                           D.gemm_w.as<int8_t>(), nullptr, size_t(32) << 20);
                D.i8_sw = Buf(max_rows_mat * sizeof(float));
                if (r == 0) {
                    std::fprintf(stderr, "muse: TP=2 INT8 Tensor-Core prefill GEMM enabled (min_n=%d, max_rows=%zu, rows=%zu)\n",
                                 D.i8_min_n, max_rows_mat, R);
                }
            }
        }

        const size_t p_floats = size_t(kMaxVerifyN) * NH_loc *
                                size_t(mk::kAttnDecodeMaxSplits) * size_t(mk::kAttnDecodeSplitStride);
        D.part = Buf(p_floats * sizeof(float));
    }

    const uint32_t ring_pos = muse_swa_ring_size(hp.n_swa, context_, uint32_t(rows_));
    swa_ring_ = (hp.n_embd_head_k == 128 && hp.n_swa > 0 && ring_pos < context_) ? int(ring_pos) : 0;

    kv_total_bytes_ = 0;
    for (int r = 0; r < 2; ++r) {
        ScopedRank sr(*this, r);
        DevCtx & D = cur();
        D.tp_kc.resize(hp.n_layer);
        D.tp_vc.resize(hp.n_layer);
        D.tp_kc_s.resize(hp.n_layer);
        D.tp_vc_s.resize(hp.n_layer);
        for (uint32_t l = 0; l < hp.n_layer; ++l) {
            const bool is_swa = hp.is_swa(l);
            const size_t pos_cap = (is_swa && swa_ring_ > 0) ? size_t(swa_ring_) : size_t(context_);
            if (!is_swa && (k_bits_ != 16 || v_bits_ != 16)) {
                kv_total_bytes_ += tp_alloc_kv_plane(k_bits_, pos_cap, NKV_loc, KD_loc, D.tp_kc[l], D.tp_kc_s[l]);
                kv_total_bytes_ += tp_alloc_kv_plane(v_bits_, pos_cap, NKV_loc, KD_loc, D.tp_vc[l], D.tp_vc_s[l]);
            } else {
                const size_t per = pos_cap * KD_loc * 2u;
                D.tp_kc[l] = Buf(per);
                D.tp_vc[l] = Buf(per);
                kv_total_bytes_ += 2u * per;
            }
        }
    }
    if (k_bits_ != 16 || v_bits_ != 16) {
        std::fprintf(stderr, "[muse] TP=2 global NoPE KV %s/%s enabled: %u layers, ctx=%u, total_kv=%.3f GiB\n",
                     tp_kv_bits_label(k_bits_), tp_kv_bits_label(v_bits_), hp.global_layer_count(),
                     context_, double(kv_total_bytes_) / double(1ULL << 30));
    }

    for (int r = 0; r < 2; ++r) {
        ScopedRank sr(*this, r);
        DevCtx & D = cur();
        if (D.gemm_w.p && D.gemm_c.p && D.gemm_w_elems >= 256u) {
            const float one = 1.0f;
            const float zero = 0.0f;
            const int wm = (D.gemm_w_elems >= 65536u && max_in >= 256u && max_out >= 256u) ? 256 : 16;
            for (int tn : {32, 31, 16, 15}) {
                if (size_t(tn) <= R) {
                    cb(cublasGemmEx(D.blas, CUBLAS_OP_T, CUBLAS_OP_N, wm, tn, wm, &one,
                                    D.gemm_w.p, CUDA_R_16F, wm, D.xh.p, CUDA_R_16F, wm, &zero,
                                    D.gemm_c.p, CUDA_R_16F, wm, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                }
            }
            if (D.i8 && !D.tp_layers.empty()) {
                std::set<std::tuple<int, int, int>> shapes;
                auto add_shape = [&](const Mat & m) {
                    if (!m.p || !m.fmt || !m.fmt->has_dequant_i8() || (m.cols % 4 != 0) || (m.rows % 4 != 0)) return;
                    const size_t full = size_t(m.rows) * size_t(m.cols);
                    if (full <= D.gemm_w_elems) {
                        shapes.emplace(m.rows, m.cols, m.rows);
                        return;
                    }
                    const int step = int(D.gemm_w_elems / size_t(m.cols)) & ~15;
                    if (m.fmt->row_bytes(m.cols) > 0 && step >= 16) {
                        for (int r0 = 0; r0 < m.rows; r0 += step) {
                            shapes.emplace(std::min(step, m.rows - r0), m.cols, m.rows);
                        }
                    }
                };
                const auto & L0 = D.tp_layers[0];
                if (L0.has_qkvg) add_shape(L0.qkvg);
                else { add_shape(L0.q); add_shape(L0.k); add_shape(L0.v); add_shape(L0.attn_gate); }
                add_shape(L0.o);
                if (L0.has_gate_up) add_shape(L0.gate_up);
                else { add_shape(L0.ffn_gate); add_shape(L0.ffn_up); }
                add_shape(L0.ffn_down);
                for (int tn : {32, 64, 128, 192, 224, 256, 384, 464, 480, 496, 512, 1024, 1520, 1536, int(R)}) {
                    if (tn > 0 && size_t(tn) <= R) {
                        for (const auto & [nr, kc, ldo] : shapes) {
                            D.i8->gemm_prequant(nr, kc, tn, D.gemm_c.as<int32_t>(), ldo, D.stream);
                        }
                    }
                }
            }
            ck(cudaStreamSynchronize(D.stream));
        }
    }
}

Dflash2Drafter::HeadTopkFn MuseEngine::dfl_head_topk_tp() {
    return [this](const bf16 * x, int n, float * vals, uint32_t * idx, void * scratch0, cudaStream_t s0) {
        if (n <= 0) return;
        const int H = int(hp.n_embd);
        const int V_loc = int(hp.vocab_size / 2u);
        const bool same_dev = (devs_[0].dev == devs_[1].dev);
        const size_t x_bytes = size_t(n) * size_t(H) * sizeof(bf16);
        const size_t v_bytes = size_t(n) * 16u * sizeof(float);
        const size_t i_bytes = size_t(n) * 16u * sizeof(uint32_t);

        const bool fq4_preq_dfl = (devs_[0].tp_head.type == GGML_FQ4 && n <= 16 &&
                                   H >= 256 && (H % 256) == 0 && has_mma_m16n8() &&
                                   drafter_ && (size_t(16) * size_t(H) + size_t(16) * size_t(H >> 8) * sizeof(tqllm_cuda::Fq4ActGrp)
                                                <= size_t(drafter_->block()) * size_t(H) * sizeof(bf16)));
        const size_t pad_b = (n <= 8) ? 8u : 16u;
        const size_t xt_bytes = pad_b * size_t(H);
        const size_t meta_bytes = size_t(n) * size_t(H >> 8) * sizeof(tqllm_cuda::Fq4ActGrp);

        // Fork rank 0 stream s0 -> rank 1 stream via zero-copy mapped host memory (zero Copy-Engine transitions).
        const bool rank1_sys = (!p2p_uva_ && !same_dev);
        {
            ScopedRank sr0(*this, 0);
            DevCtx & D0 = cur();
            if (fq4_preq_dfl) {
                tqllm_cuda::fq4_quant_act_bf16(x, D0.fq4_xt.p, D0.fq4_meta.as<tqllm_cuda::Fq4ActGrp>(),
                                               H, n, D0.tp_head.layout, s0);
                if (rank1_sys) {
                    mk::tp_stage_pair_sysmem_u2(D0.fq4_xt.p, xt_bytes, D0.fq4_meta.p, meta_bytes, D0.tp_map_dfl_x, s0);
                }
            } else if (rank1_sys) {
                mk::tp_stage_sysmem_bf16(x, D0.tp_map_dfl_x, size_t(n) * size_t(H), s0);
            }
            ck(cudaEventRecord(D0.ready_ev, s0));
        }
        {
            ScopedRank sr1(*this, 1);
            DevCtx & D1 = cur();
            ck(cudaStreamWaitEvent(D1.stream, devs_[0].ready_ev, 0));
            const Mat & h1 = D1.tp_head;
            if (fq4_preq_dfl) {
                const void * xt1 = devs_[0].fq4_xt.p;
                const auto * meta1 = devs_[0].fq4_meta.as<tqllm_cuda::Fq4ActGrp>();
                if (!p2p_uva_) {
                    if (same_dev) {
                        ck(cudaMemcpyAsync(D1.fq4_xt.p, devs_[0].fq4_xt.p, xt_bytes, cudaMemcpyDeviceToDevice, D1.stream));
                        ck(cudaMemcpyAsync(D1.fq4_meta.p, devs_[0].fq4_meta.p, meta_bytes, cudaMemcpyDeviceToDevice, D1.stream));
                    } else {
                        mk::tp_load_pair_sysmem_u2(D1.tp_map_dfl_x, D1.fq4_xt.p, xt_bytes, D1.fq4_meta.p, meta_bytes, D1.stream);
                    }
                    xt1 = D1.fq4_xt.p;
                    meta1 = D1.fq4_meta.as<tqllm_cuda::Fq4ActGrp>();
                }
                tqllm_cuda::fq4_matvec_prequant_topk16(
                    h1.p, h1.aux, xt1, meta1, h1.rows, h1.cols, n,
                    rank1_sys ? D1.tp_map_dfl_v1 : D1.tp_dfl_v.as<float>(),
                    rank1_sys ? D1.tp_map_dfl_i1 : D1.tp_dfl_i.as<uint32_t>(),
                    D1.tp_dfl_scr.p, rank1_sys, D1.stream);
            } else {
                const bf16 * x1 = x;
                if (!p2p_uva_) {
                    if (same_dev) {
                        ck(cudaMemcpyAsync(D1.tp_dfl_x.p, x, x_bytes, cudaMemcpyDeviceToDevice, D1.stream));
                    } else {
                        mk::tp_sysmem_bf16_to_local(D1.tp_map_dfl_x, D1.tp_dfl_x.as<bf16>(), size_t(n) * size_t(H), D1.stream);
                    }
                    x1 = D1.tp_dfl_x.as<bf16>();
                }
                if (h1.type == GGML_FQ4 && n <= 64 && has_mma_m16n8()) {
                    tqllm_cuda::fq4_matvec_bf16(h1.p, h1.aux, x1, D1.tp_dfl_log.as<float>(), true,
                                                h1.rows, h1.cols, n, h1.layout, D1.stream, 0);
                } else {
                    const int mc = std::max(1, h1.fmt->max_exact_cols());
                    for (int r = 0; r < n; r += mc) {
                        const int nr = std::min(mc, n - r);
                        prep_input(h1.fmt->basis(), x1 + size_t(r) * size_t(H), H, nr);
                        h1.fmt->matvec_f32(h1, D1.xh.as<__half>(), D1.tp_dfl_log.as<float>() + size_t(r) * size_t(V_loc),
                                           nr, D1.stream);
                    }
                }
                tqllm_cuda::topk16_big(D1.tp_dfl_log.as<float>(), V_loc, n,
                                       D1.tp_dfl_v.as<float>(), D1.tp_dfl_i.as<uint32_t>(),
                                       D1.tp_dfl_scr.p, D1.stream);
                if (rank1_sys) {
                    mk::tp_stage_sysmem_u32(D1.tp_dfl_v.p, D1.tp_map_dfl_v1, size_t(n) * 16u, D1.stream);
                    mk::tp_stage_sysmem_u32(D1.tp_dfl_i.p, D1.tp_map_dfl_i1, size_t(n) * 16u, D1.stream);
                }
            }
            ck(cudaEventRecord(D1.done_ev, D1.stream));
        }
        {
            ScopedRank sr0(*this, 0);
            DevCtx & D0 = cur();
            const Mat & h0 = D0.tp_head;
            if (fq4_preq_dfl) {
                tqllm_cuda::fq4_matvec_prequant_topk16(
                    h0.p, h0.aux, D0.fq4_xt.p, D0.fq4_meta.as<tqllm_cuda::Fq4ActGrp>(),
                    h0.rows, h0.cols, n,
                    D0.tp_dfl_v.as<float>(), D0.tp_dfl_i.as<uint32_t>(),
                    scratch0, false, s0);
            } else {
                if (h0.type == GGML_FQ4 && n <= 64 && has_mma_m16n8()) {
                    tqllm_cuda::fq4_matvec_bf16(h0.p, h0.aux, x, D0.tp_dfl_log.as<float>(), true,
                                                h0.rows, h0.cols, n, h0.layout, s0, 0);
                } else {
                    const int mc = std::max(1, h0.fmt->max_exact_cols());
                    for (int r = 0; r < n; r += mc) {
                        const int nr = std::min(mc, n - r);
                        prep_input(h0.fmt->basis(), x + size_t(r) * size_t(H), H, nr);
                        h0.fmt->matvec_f32(h0, D0.xh.as<__half>(), D0.tp_dfl_log.as<float>() + size_t(r) * size_t(V_loc),
                                           nr, s0);
                    }
                }
                tqllm_cuda::topk16_big(D0.tp_dfl_log.as<float>(), V_loc, n,
                                       D0.tp_dfl_v.as<float>(), D0.tp_dfl_i.as<uint32_t>(),
                                       scratch0, s0);
            }

            ck(cudaStreamWaitEvent(s0, devs_[1].done_ev, 0));
            const float * v1_ptr = devs_[1].tp_dfl_v.as<float>();
            const uint32_t * i1_ptr = devs_[1].tp_dfl_i.as<uint32_t>();
            if (!p2p_uva_) {
                if (same_dev) {
                    const size_t B = size_t(drafter_->block());
                    float * v1_stage = D0.tp_dfl_v.as<float>() + B * 16u;
                    uint32_t * i1_stage = D0.tp_dfl_i.as<uint32_t>() + B * 16u;
                    ck(cudaMemcpyAsync(v1_stage, v1_ptr, v_bytes, cudaMemcpyDeviceToDevice, s0));
                    ck(cudaMemcpyAsync(i1_stage, i1_ptr, i_bytes, cudaMemcpyDeviceToDevice, s0));
                    v1_ptr = v1_stage;
                    i1_ptr = i1_stage;
                } else {
                    v1_ptr = D0.tp_map_dfl_v1;
                    i1_ptr = D0.tp_map_dfl_i1;
                }
            }
            mk::tp_merge_topk16_rows(D0.tp_dfl_v.as<float>(), D0.tp_dfl_i.as<uint32_t>(),
                                     v1_ptr, i1_ptr, uint32_t(V_loc),
                                     vals, idx, n, s0);
        }
    };
}

Dflash2Drafter::HeadTopkTp2Fn MuseEngine::dfl_head_topk_tp2() {
    return [this](const bf16 * x0, const bf16 * x1, int n, float * vals, uint32_t * idx, void * scratch0, cudaStream_t s0) {
        if (n <= 0) return;
        const int H = int(hp.n_embd);
        const int V_loc = int(hp.vocab_size / 2u);
        const bool same_dev = (devs_[0].dev == devs_[1].dev);
        const size_t v_bytes = size_t(n) * 16u * sizeof(float);
        const size_t i_bytes = size_t(n) * 16u * sizeof(uint32_t);

        {
            ScopedRank sr1(*this, 1);
            DevCtx & D1 = cur();
            const Mat & h1 = D1.tp_head;
            if (h1.type == GGML_FQ4 && n <= 64 && has_mma_m16n8()) {
                tqllm_cuda::fq4_matvec_bf16(h1.p, h1.aux, x1, D1.tp_dfl_log.as<float>(), true,
                                            h1.rows, h1.cols, n, h1.layout, D1.stream, 0);
            } else {
                const int mc = std::max(1, h1.fmt->max_exact_cols());
                for (int r = 0; r < n; r += mc) {
                    const int nr = std::min(mc, n - r);
                    prep_input(h1.fmt->basis(), x1 + size_t(r) * size_t(H), H, nr);
                    h1.fmt->matvec_f32(h1, D1.xh.as<__half>(), D1.tp_dfl_log.as<float>() + size_t(r) * size_t(V_loc),
                                       nr, D1.stream);
                }
            }
            tqllm_cuda::topk16_big(D1.tp_dfl_log.as<float>(), V_loc, n,
                                   D1.tp_dfl_v.as<float>(), D1.tp_dfl_i.as<uint32_t>(),
                                   D1.tp_dfl_scr.p, D1.stream);
            if (!p2p_uva_ && !same_dev) {
                mk::tp_stage_sysmem_u32(D1.tp_dfl_v.p, D1.tp_map_dfl_v1, size_t(n) * 16u, D1.stream);
                mk::tp_stage_sysmem_u32(D1.tp_dfl_i.p, D1.tp_map_dfl_i1, size_t(n) * 16u, D1.stream);
            }
            ck(cudaEventRecord(D1.done_ev, D1.stream));
        }
        {
            ScopedRank sr0(*this, 0);
            DevCtx & D0 = cur();
            const Mat & h0 = D0.tp_head;
            if (h0.type == GGML_FQ4 && n <= 64 && has_mma_m16n8()) {
                tqllm_cuda::fq4_matvec_bf16(h0.p, h0.aux, x0, D0.tp_dfl_log.as<float>(), true,
                                            h0.rows, h0.cols, n, h0.layout, s0, 0);
            } else {
                const int mc = std::max(1, h0.fmt->max_exact_cols());
                for (int r = 0; r < n; r += mc) {
                    const int nr = std::min(mc, n - r);
                    prep_input(h0.fmt->basis(), x0 + size_t(r) * size_t(H), H, nr);
                    h0.fmt->matvec_f32(h0, D0.xh.as<__half>(), D0.tp_dfl_log.as<float>() + size_t(r) * size_t(V_loc),
                                       nr, s0);
                }
            }
            tqllm_cuda::topk16_big(D0.tp_dfl_log.as<float>(), V_loc, n,
                                   D0.tp_dfl_v.as<float>(), D0.tp_dfl_i.as<uint32_t>(),
                                   scratch0, s0);

            ck(cudaStreamWaitEvent(s0, devs_[1].done_ev, 0));
            const float * v1_ptr = devs_[1].tp_dfl_v.as<float>();
            const uint32_t * i1_ptr = devs_[1].tp_dfl_i.as<uint32_t>();
            if (!p2p_uva_) {
                if (same_dev) {
                    const size_t B = size_t(drafter_->block());
                    float * v1_stage = D0.tp_dfl_v.as<float>() + B * 16u;
                    uint32_t * i1_stage = D0.tp_dfl_i.as<uint32_t>() + B * 16u;
                    ck(cudaMemcpyAsync(v1_stage, v1_ptr, v_bytes, cudaMemcpyDeviceToDevice, s0));
                    ck(cudaMemcpyAsync(i1_stage, i1_ptr, i_bytes, cudaMemcpyDeviceToDevice, s0));
                    v1_ptr = v1_stage;
                    i1_ptr = i1_stage;
                } else {
                    v1_ptr = D0.tp_map_dfl_v1;
                    i1_ptr = D0.tp_map_dfl_i1;
                }
            }
            mk::tp_merge_topk16_rows(D0.tp_dfl_v.as<float>(), D0.tp_dfl_i.as<uint32_t>(),
                                     v1_ptr, i1_ptr, uint32_t(V_loc),
                                     vals, idx, n, s0);
        }
    };
}

void MuseEngine::forward_tp_body(int n, int seq_hint, bool head, bool all_rows, bool need_full_logits, uint32_t pos,
                                 bool load_rank1_tok) {
    forward_tp_body_range(0u, hp.n_layer, n, seq_hint, head, all_rows, need_full_logits, pos, load_rank1_tok);
}

void MuseEngine::forward_tp_body_range(uint32_t l_beg, uint32_t l_end, int n, int seq_hint, bool head, bool all_rows,
                                       bool need_full_logits, uint32_t pos, bool load_rank1_tok) {
    const int H = int(hp.n_embd);
    const int HD = int(hp.n_embd_head_k);
    const int NH_loc = int(hp.n_head / 2u);
    const int NKV_loc = int(hp.n_head_kv / 2u);
    const int FF_loc = int(hp.n_ff / 2u);
    const int QD_loc = NH_loc * HD;
    const int KD_loc = NKV_loc * HD;
    const size_t qkvg_stride = size_t(2 * QD_loc + 2 * KD_loc);
    const size_t V = size_t(hp.vocab_size);
    const size_t V_loc = V / 2u;
    const int rot_dim = int(hp.n_rot);
    const float scale = hp.attn_scale();
    const float norm_offset = hp.centered_norms_folded ? 0.0f : 1.0f;

    const bool can_fuse_fq4_h = (n >= 1 && n <= kMaxVerifyN && H >= 256 && H <= 8192 &&
                                 (H % 256) == 0 && has_mma_m16n8());
    auto is_fq4_tok = [](const Mat & m) -> bool {
        return m.p && m.type == GGML_FQ4 && m.layout == 0u;
    };
    auto attn_mode_of = [&](uint32_t l) -> mk::PrepOut {
        const auto & L = devs_[0].tp_layers[l];
        if (L.has_qkvg) return tp_prep_mode_for(L.qkvg);
        const Basis b = L.q.fmt->basis();
        if (L.k.fmt->basis() == b && L.v.fmt->basis() == b && L.attn_gate.fmt->basis() == b) {
            return tp_prep_mode_for(L.q);
        }
        return mk::PrepOut::Bf16;
    };
    auto ffn_mode_of = [&](uint32_t l) -> mk::PrepOut {
        const auto & L = devs_[0].tp_layers[l];
        if (L.has_gate_up) return tp_prep_mode_for(L.gate_up);
        if (L.ffn_gate.fmt->basis() == L.ffn_up.fmt->basis()) return tp_prep_mode_for(L.ffn_gate);
        return mk::PrepOut::Bf16;
    };
    auto attn_fq4_of = [&](uint32_t l) -> bool {
        if (!can_fuse_fq4_h) return false;
        const auto & L = devs_[0].tp_layers[l];
        if (L.has_qkvg) return is_fq4_tok(L.qkvg);
        return is_fq4_tok(L.q) && is_fq4_tok(L.k) && is_fq4_tok(L.v) && is_fq4_tok(L.attn_gate);
    };
    auto ffn_fq4_of = [&](uint32_t l) -> bool {
        if (!can_fuse_fq4_h) return false;
        const auto & L = devs_[0].tp_layers[l];
        if (L.has_gate_up) return is_fq4_tok(L.gate_up);
        return is_fq4_tok(L.ffn_gate) && is_fq4_tok(L.ffn_up);
    };
    const bool head_fq4_any = (H >= 256 && H <= 8192 && (H % 256) == 0 && has_mma_m16n8() &&
                               is_fq4_tok(devs_[0].tp_head));
    const bool head_fq4_preq = can_fuse_fq4_h && head_fq4_any;

    // Fork rank 0 stream -> rank 1 stream so CUDA Graph capture covers both devices.
    {
        ScopedRank sr0(*this, 0);
        ck(cudaEventRecord(cur().ready_ev, cur().stream));
    }
    {
        ScopedRank sr1(*this, 1);
        DevCtx & D1 = cur();
        ck(cudaStreamWaitEvent(D1.stream, devs_[0].ready_ev, 0));
        if (l_beg == 0u && load_rank1_tok) {
            const bool same_dev_f = (devs_[0].dev == devs_[1].dev);
            const bool use_sysmem_f = (!p2p_uva_ && !same_dev_f);
            mk::tp_load_pos_and_tokens_u32(
                use_sysmem_f ? reinterpret_cast<const uint32_t *>(D1.tp_map_q16s_peer[0]) : nullptr,
                use_sysmem_f ? nullptr : devs_[0].dpos.as<int>(),
                use_sysmem_f ? nullptr : devs_[0].tp_tokens.as<uint32_t>(),
                D1.dpos.as<int>(),
                D1.tp_tokens.as<uint32_t>(),
                size_t(n),
                D1.stream);
        }
    }

    mk::PrepOut attn_mode = attn_mode_of(l_beg);
    bool attn_preq_fq4 = attn_fq4_of(l_beg);
    if (l_beg == 0u) {
        const bool has_images = has_active_images_in_range(pos, n);
        if (has_images) {
            {
                ScopedRank sr0(*this, 0);
                DevCtx & D0 = cur();
                embed_gather_mat(D0.tp_embd, D0.tp_tokens.as<uint32_t>(), n, D0.x.as<bf16>());
                mk::rms_scaleless(D0.x.as<bf16>(), D0.x.as<bf16>(), n, H, hp.f_norm_rms_eps, D0.stream);
                apply_chunk_images(pos, n, D0.x.as<bf16>());
            }
            copy_rank_to_rank(0, devs_[0].x.p, 1, devs_[1].x.p, size_t(n) * size_t(H) * sizeof(bf16));
            for (int r = 0; r < 2; ++r) {
                ScopedRank sr(*this, r);
                DevCtx & D = cur();
                if (attn_preq_fq4) {
                    mk::rms_centered_prep_fq4(D.x.as<bf16>(), D.tp_layers[0].attn_norm.as<float>(),
                                              D.fq4_xt.p, D.fq4_meta.p, n, H, hp.f_norm_rms_eps, norm_offset, D.stream);
                } else {
                    void * pre_out = (attn_mode == mk::PrepOut::Bf16) ? static_cast<void *>(D.norm.as<bf16>()) : D.xh.p;
                    mk::rms_centered_prep(D.x.as<bf16>(), D.tp_layers[0].attn_norm.as<float>(), pre_out,
                                          n, H, hp.f_norm_rms_eps, norm_offset, attn_mode, D.stream);
                }
            }
        } else {
            for (int r = 0; r < 2; ++r) {
                ScopedRank sr(*this, r);
                DevCtx & D = cur();
                embed_gather_mat(D.tp_embd, D.tp_tokens.as<uint32_t>(), n, D.x.as<bf16>());
                if (attn_preq_fq4) {
                    mk::rms_scaleless_and_prenorm_fq4(D.x.as<bf16>(), D.tp_layers[0].attn_norm.as<float>(),
                                                      D.fq4_xt.p, D.fq4_meta.p, n, H, hp.f_norm_rms_eps, norm_offset, D.stream);
                } else {
                    void * pre_out = (attn_mode == mk::PrepOut::Bf16) ? static_cast<void *>(D.norm.as<bf16>()) : D.xh.p;
                    mk::rms_scaleless_and_prenorm(D.x.as<bf16>(), D.tp_layers[0].attn_norm.as<float>(), pre_out,
                                                  n, H, hp.f_norm_rms_eps, norm_offset, attn_mode, D.stream);
                }
            }
        }
    }

    const mk::PrepOut final_head_mode = tp_prep_mode_for(devs_[0].tp_head);
    const bool same_dev = (devs_[0].dev == devs_[1].dev);
    const bool use_sysmem = (!p2p_uva_ && !same_dev);

    auto run_allreduce_norm = [&](int parity, uint32_t l, bool is_attn,
                                  bool has_next, bool next_is_out_norm, mk::PrepOut next_mode,
                                  bool f32_proj, bool emit_fq4,
                                  bf16 * feat_dst0 = nullptr, size_t feat_stride = 0) {
        if (f32_proj) {
            for (int r = 0; r < 2; ++r) {
                ScopedRank sr(*this, r);
                DevCtx & D = cur();
                if (use_sysmem) {
                    mk::tp_stage_sysmem_f16s(D.tp_proj_f32[parity].as<float>(),
                                             reinterpret_cast<__half *>(D.tp_map_q16_self[parity]),
                                             n, H, D.stream);
                }
                ck(cudaEventRecord(D.step_ev[parity], D.stream));
            }
            for (int r = 0; r < 2; ++r) {
                ScopedRank sr(*this, r);
                DevCtx & D = cur();
                DevCtx & P = devs_[size_t(1 - r)];
                ck(cudaStreamWaitEvent(D.stream, P.step_ev[parity], 0));
                const float * post_w = is_attn
                    ? D.tp_layers[l].attn_post_norm.as<float>()
                    : D.tp_layers[l].ffn_post_norm.as<float>();
                const float * next_w = nullptr;
                float next_offset = 0.0f;
                void * next_out = nullptr;
                if (has_next) {
                    if (next_is_out_norm) {
                        next_w = D.tp_out_norm.as<float>();
                        next_offset = 0.0f;
                    } else if (is_attn) {
                        next_w = D.tp_layers[l].ffn_norm.as<float>();
                        next_offset = norm_offset;
                    } else {
                        next_w = D.tp_layers[l + 1u].attn_norm.as<float>();
                        next_offset = norm_offset;
                    }
                    if (!emit_fq4) {
                        next_out = (next_mode == mk::PrepOut::Bf16) ? static_cast<void *>(D.norm.as<bf16>()) : D.xh.p;
                    }
                }
                mk::tp_post_resid_prenorm_prep_f32q16(
                    D.tp_proj_f32[parity].as<float>(),
                    use_sysmem ? nullptr : P.tp_proj_f32[parity].as<float>(),
                    use_sysmem ? reinterpret_cast<const __half *>(D.tp_map_q16_peer[parity]) : nullptr,
                    use_sysmem,
                    post_w, hp.f_post_norm_eps, norm_offset,
                    D.x.as<bf16>(), next_w, hp.f_norm_rms_eps, next_offset,
                    next_out, D.fq4_xt.p, D.fq4_meta.p, has_next && emit_fq4,
                    n, H, next_mode, D.stream,
                    (r == 0) ? feat_dst0 : nullptr, (r == 0) ? feat_stride : 0u);
            }
            return;
        }
        auto proj_ptr = [&](DevCtx & d) -> bf16 * {
            return (parity == 0) ? d.proj.as<bf16>() : d.proj2.as<bf16>();
        };
        const size_t p_elems = size_t(n) * size_t(H);
        const size_t pbytes = p_elems * sizeof(bf16);
        for (int r = 0; r < 2; ++r) {
            ScopedRank sr(*this, r);
            DevCtx & D = cur();
            if (use_sysmem) {
                mk::tp_stage_sysmem_bf16(proj_ptr(D), D.tp_map_self[parity], p_elems, D.stream);
            }
            ck(cudaEventRecord(D.step_ev[parity], D.stream));
        }
        for (int r = 0; r < 2; ++r) {
            ScopedRank sr(*this, r);
            DevCtx & D = cur();
            DevCtx & P = devs_[size_t(1 - r)];
            ck(cudaStreamWaitEvent(D.stream, P.step_ev[parity], 0));
            if (!p2p_uva_ && same_dev) {
                ck(cudaMemcpyAsync(D.peer_proj.p, proj_ptr(P), pbytes, cudaMemcpyDeviceToDevice, D.stream));
            }
            const bf16 * peer_p = p2p_uva_
                ? proj_ptr(P)
                : (use_sysmem ? D.tp_map_peer[parity] : D.peer_proj.as<bf16>());
            const bf16 * pr0 = (r == 0) ? proj_ptr(D) : peer_p;
            const bf16 * pr1 = (r == 1) ? proj_ptr(D) : peer_p;
            const bool sys0 = use_sysmem && (r == 1);
            const bool sys1 = use_sysmem && (r == 0);
            const float * post_w = is_attn
                ? D.tp_layers[l].attn_post_norm.as<float>()
                : D.tp_layers[l].ffn_post_norm.as<float>();
            const float * next_w = nullptr;
            float next_offset = 0.0f;
            void * next_out = nullptr;
            if (has_next) {
                if (next_is_out_norm) {
                    next_w = D.tp_out_norm.as<float>();
                    next_offset = 0.0f;
                } else if (is_attn) {
                    next_w = D.tp_layers[l].ffn_norm.as<float>();
                    next_offset = norm_offset;
                } else {
                    next_w = D.tp_layers[l + 1u].attn_norm.as<float>();
                    next_offset = norm_offset;
                }
                next_out = (next_mode == mk::PrepOut::Bf16) ? static_cast<void *>(D.norm.as<bf16>()) : D.xh.p;
            }
            mk::tp_post_resid_prenorm_prep(pr0, pr1, post_w, hp.f_post_norm_eps, norm_offset,
                                           D.x.as<bf16>(), next_w, hp.f_norm_rms_eps, next_offset,
                                           next_out, n, H, next_mode, D.stream, sys0, sys1);
            if (has_next && emit_fq4) {
                mk::rms_centered_prep_fq4(D.x.as<bf16>(), next_w, D.fq4_xt.p, D.fq4_meta.p,
                                          n, H, hp.f_norm_rms_eps, next_offset, D.stream);
            }
        }
    };

    for (uint32_t l = l_beg; l < l_end; ++l) {
        const bool is_swa = hp.is_swa(l);
        const int ring = is_swa ? swa_ring_ : 0;
        const int window = is_swa ? int(hp.n_swa) : 0;
        const float theta = is_swa ? hp.layer_rope_base(l) : 0.0f;
        const bool quant_kv = !is_swa && (k_bits_ != 16 || v_bits_ != 16);
        const bool o_fq4_tp = (can_fuse_fq4_h && (QD_loc % 256) == 0 && is_fq4_tok(devs_[0].tp_layers[l].o));
        const bool ffn_preq_fq4 = ffn_fq4_of(l);
        const bool down_fq4_tp = (can_fuse_fq4_h && (FF_loc % 256) == 0 && is_fq4_tok(devs_[0].tp_layers[l].ffn_down));
        const bool sync_tp_amax = !use_sysmem;

        // Local QKVG + QK-norm + RoPE + KV cache + Gated Attention on both GPUs in parallel.
        for (int r = 0; r < 2; ++r) {
            ScopedRank sr(*this, r);
            DevCtx & D = cur();
            const auto & L = D.tp_layers[l];
            bf16 * nr = D.norm.as<bf16>();
            bf16 * qkvg = D.qkvg.as<bf16>();
            bf16 * q = D.q.as<bf16>();
            bf16 * at = D.attn.as<bf16>();
            bf16 * pr = D.proj.as<bf16>();
            const int * dp = D.dpos.as<int>();
            bf16 * kc = D.tp_kc[l].as<bf16>();
            bf16 * vc = D.tp_vc[l].as<bf16>();
            __half * kc_s = quant_kv ? D.tp_kc_s[l].as<__half>() : nullptr;
            __half * vc_s = quant_kv ? D.tp_vc_s[l].as<__half>() : nullptr;

            const bf16 * gate_ptr = nullptr;
            size_t gate_stride = size_t(QD_loc);

            if (L.has_qkvg) {
                if (attn_preq_fq4) {
                    tqllm_cuda::fq4_matvec_prequant(L.qkvg.p, L.qkvg.aux, D.fq4_xt.p,
                                                    D.fq4_meta.as<tqllm_cuda::Fq4ActGrp>(), qkvg, false,
                                                    L.qkvg.rows, L.qkvg.cols, n, D.stream, 0);
                } else {
                    linear_prepared(L.qkvg, nr, qkvg, n, attn_mode);
                }
                if (quant_kv) {
                    mk::prep_qkv_quant(qkvg, qkvg_stride, qkvg + QD_loc, qkvg_stride,
                                       qkvg + QD_loc + KD_loc, qkvg_stride,
                                       L.q_norm.as<float>(), L.k_norm.as<float>(),
                                       q, D.tp_kc[l].p, D.tp_vc[l].p, kc_s, vc_s,
                                       k_bits_, v_bits_, n, NH_loc, NKV_loc, HD, hp.f_norm_rms_eps, dp, D.stream);
                } else {
                    mk::prep_qkv(qkvg, qkvg_stride, qkvg + QD_loc, qkvg_stride,
                                 qkvg + QD_loc + KD_loc, qkvg_stride,
                                 L.q_norm.as<float>(), L.k_norm.as<float>(),
                                 q, kc, vc, n, NH_loc, NKV_loc, HD, rot_dim, hp.f_norm_rms_eps,
                                 dp, is_swa, theta, hp.interleaved_rope, ring, D.stream,
                                 tree_verify_ ? D.d_tree_dep.as<int>() : nullptr);
                }
                gate_ptr = qkvg + QD_loc + 2 * KD_loc;
                gate_stride = qkvg_stride;
            } else {
                bf16 * q_raw = qkvg;
                bf16 * k_raw = qkvg + size_t(n) * size_t(QD_loc);
                bf16 * v_raw = k_raw + size_t(n) * size_t(KD_loc);
                bf16 * ag_raw = v_raw + size_t(n) * size_t(KD_loc);
                if (attn_preq_fq4) {
                    const auto * meta = D.fq4_meta.as<tqllm_cuda::Fq4ActGrp>();
                    tqllm_cuda::fq4_matvec_prequant(L.q.p, L.q.aux, D.fq4_xt.p, meta, q_raw, false, L.q.rows, L.q.cols, n, D.stream, 0);
                    tqllm_cuda::fq4_matvec_prequant(L.k.p, L.k.aux, D.fq4_xt.p, meta, k_raw, false, L.k.rows, L.k.cols, n, D.stream, 0);
                    tqllm_cuda::fq4_matvec_prequant(L.v.p, L.v.aux, D.fq4_xt.p, meta, v_raw, false, L.v.rows, L.v.cols, n, D.stream, 0);
                    tqllm_cuda::fq4_matvec_prequant(L.attn_gate.p, L.attn_gate.aux, D.fq4_xt.p, meta, ag_raw, false,
                                                    L.attn_gate.rows, L.attn_gate.cols, n, D.stream, 0);
                } else if (attn_mode != mk::PrepOut::Bf16) {
                    linear_prepared(L.q, nr, q_raw, n, attn_mode);
                    linear_prepared(L.k, nr, k_raw, n, attn_mode);
                    linear_prepared(L.v, nr, v_raw, n, attn_mode);
                    linear_prepared(L.attn_gate, nr, ag_raw, n, attn_mode);
                } else {
                    const bf16 * xh_src = nullptr;
                    Basis xh_basis = Basis::Plain;
                    linear(L.q, nr, q_raw, n, xh_src, xh_basis);
                    linear(L.k, nr, k_raw, n, xh_src, xh_basis);
                    linear(L.v, nr, v_raw, n, xh_src, xh_basis);
                    linear(L.attn_gate, nr, ag_raw, n, xh_src, xh_basis);
                }
                if (quant_kv) {
                    mk::prep_qkv_quant(q_raw, size_t(QD_loc), k_raw, size_t(KD_loc), v_raw, size_t(KD_loc),
                                       L.q_norm.as<float>(), L.k_norm.as<float>(),
                                       q, D.tp_kc[l].p, D.tp_vc[l].p, kc_s, vc_s,
                                       k_bits_, v_bits_, n, NH_loc, NKV_loc, HD, hp.f_norm_rms_eps, dp, D.stream);
                } else {
                    mk::prep_qkv(q_raw, size_t(QD_loc), k_raw, size_t(KD_loc), v_raw, size_t(KD_loc),
                                 L.q_norm.as<float>(), L.k_norm.as<float>(),
                                 q, kc, vc, n, NH_loc, NKV_loc, HD, rot_dim, hp.f_norm_rms_eps,
                                 dp, is_swa, theta, hp.interleaved_rope, ring, D.stream,
                                 tree_verify_ ? D.d_tree_dep.as<int>() : nullptr);
                }
                gate_ptr = ag_raw;
                gate_stride = size_t(QD_loc);
            }

            const mk::PrepOut o_mode = tp_prep_mode_for(L.o);
            void * o_in = (o_mode == mk::PrepOut::Bf16) ? static_cast<void *>(at) : D.xh.p;
            const int * tdep = tree_verify_ ? D.d_tree_dep.as<int>() : nullptr;
            const uint16_t * tanc = tree_verify_ ? D.d_tree_anc.as<uint16_t>() : nullptr;
            if (quant_kv) {
                mk::attention_hd128_gated_quant(q, D.tp_kc[l].p, D.tp_vc[l].p, kc_s, vc_s, k_bits_, v_bits_,
                                                gate_ptr, gate_stride, o_in, D.part.as<float>(),
                                                dp, n, seq_hint, NH_loc, NKV_loc, scale, o_mode, D.stream,
                                                tdep, tanc);
            } else {
                mk::attention_hd128_gated(q, kc, vc, gate_ptr, gate_stride, o_in, D.part.as<float>(),
                                          dp, n, seq_hint, NH_loc, NKV_loc, scale, window, ring, o_mode, D.stream,
                                          tdep, tanc);
            }
            if (o_fq4_tp) {
                if (sync_tp_amax) {
                    float * loc_amax = use_sysmem ? D.tp_map_amax_self[0] : D.tp_amax_self[0].as<float>();
                    tqllm_cuda::fq4_row_amax_h(D.xh.as<__half>(), loc_amax, QD_loc, n, D.stream, use_sysmem);
                    ck(cudaEventRecord(D.amax_ev[0], D.stream));
                } else {
                    tqllm_cuda::fq4_quant_act_h(D.xh.as<__half>(), D.fq4_xt.p, D.fq4_meta.as<tqllm_cuda::Fq4ActGrp>(),
                                                QD_loc, n, 0u, D.stream);
                    tqllm_cuda::fq4_matvec_prequant(L.o.p, L.o.aux, D.fq4_xt.p, D.fq4_meta.as<tqllm_cuda::Fq4ActGrp>(),
                                                    D.tp_proj_f32[0].as<float>(), true, H, QD_loc, n, D.stream, 0);
                }
            } else {
                linear_prepared(L.o, at, pr, n, o_mode);
            }
        }
        if (o_fq4_tp && sync_tp_amax) {
            for (int r = 0; r < 2; ++r) {
                ScopedRank sr(*this, r);
                DevCtx & D = cur();
                DevCtx & P = devs_[size_t(1 - r)];
                ck(cudaStreamWaitEvent(D.stream, P.amax_ev[0], 0));
                const float * peer_amax = use_sysmem ? D.tp_map_amax_peer[0] : P.tp_amax_self[0].as<float>();
                tqllm_cuda::fq4_quant_act_h(D.xh.as<__half>(), D.fq4_xt.p, D.fq4_meta.as<tqllm_cuda::Fq4ActGrp>(),
                                            QD_loc, n, 0u, D.stream, peer_amax, use_sysmem);
                const auto & L = D.tp_layers[l];
                tqllm_cuda::fq4_matvec_prequant(L.o.p, L.o.aux, D.fq4_xt.p, D.fq4_meta.as<tqllm_cuda::Fq4ActGrp>(),
                                                D.tp_proj_f32[0].as<float>(), true, H, QD_loc, n, D.stream, 0);
            }
        }

        const mk::PrepOut ffn_mode = ffn_mode_of(l);
        run_allreduce_norm(0, l, true, true, false, ffn_mode, o_fq4_tp, ffn_preq_fq4);

        // Local Gate/Up + SwiGLU + sharded ffn_down on both GPUs in parallel.
        for (int r = 0; r < 2; ++r) {
            ScopedRank sr(*this, r);
            DevCtx & D = cur();
            const auto & L = D.tp_layers[l];
            bf16 * nr = D.norm.as<bf16>();
            bf16 * gu = D.gate_up.as<bf16>();
            bf16 * mlp = D.mlp.as<bf16>();
            bf16 * pr2 = D.proj2.as<bf16>();

            const mk::PrepOut down_mode = tp_prep_mode_for(L.ffn_down);
            void * down_in = (down_mode == mk::PrepOut::Bf16) ? static_cast<void *>(mlp) : D.xh.p;
            float * loc_amax = use_sysmem ? D.tp_map_amax_self[1] : D.tp_amax_self[1].as<float>();
            if (L.has_gate_up) {
                if (ffn_preq_fq4) {
                    tqllm_cuda::fq4_matvec_prequant(L.gate_up.p, L.gate_up.aux, D.fq4_xt.p,
                                                    D.fq4_meta.as<tqllm_cuda::Fq4ActGrp>(), gu, false,
                                                    L.gate_up.rows, L.gate_up.cols, n, D.stream, 0);
                } else {
                    linear_prepared(L.gate_up, nr, gu, n, ffn_mode);
                }
                if (down_fq4_tp) {
                    if (sync_tp_amax) {
                        mk::swiglu_prep_fq4_part1(gu, gu + FF_loc, size_t(2 * FF_loc), D.xh.p, loc_amax, use_sysmem, n, FF_loc, D.stream);
                        ck(cudaEventRecord(D.amax_ev[1], D.stream));
                    } else {
                        mk::swiglu_prep_fq4(gu, gu + FF_loc, size_t(2 * FF_loc), D.fq4_xt.p, D.fq4_meta.p, D.xh.p, n, FF_loc, D.stream);
                        tqllm_cuda::fq4_matvec_prequant(L.ffn_down.p, L.ffn_down.aux, D.fq4_xt.p, D.fq4_meta.as<tqllm_cuda::Fq4ActGrp>(),
                                                        D.tp_proj_f32[1].as<float>(), true, H, FF_loc, n, D.stream, 0);
                    }
                } else {
                    mk::swiglu_prep(gu, gu + FF_loc, size_t(2 * FF_loc), down_in, n, FF_loc, down_mode, D.stream);
                    linear_prepared(L.ffn_down, mlp, pr2, n, down_mode);
                }
            } else {
                bf16 * g_raw = gu;
                bf16 * u_raw = gu + size_t(n) * size_t(FF_loc);
                if (ffn_preq_fq4) {
                    const auto * meta = D.fq4_meta.as<tqllm_cuda::Fq4ActGrp>();
                    tqllm_cuda::fq4_matvec_prequant(L.ffn_gate.p, L.ffn_gate.aux, D.fq4_xt.p, meta, g_raw, false,
                                                    L.ffn_gate.rows, L.ffn_gate.cols, n, D.stream, 0);
                    tqllm_cuda::fq4_matvec_prequant(L.ffn_up.p, L.ffn_up.aux, D.fq4_xt.p, meta, u_raw, false,
                                                    L.ffn_up.rows, L.ffn_up.cols, n, D.stream, 0);
                } else if (ffn_mode != mk::PrepOut::Bf16) {
                    linear_prepared(L.ffn_gate, nr, g_raw, n, ffn_mode);
                    linear_prepared(L.ffn_up, nr, u_raw, n, ffn_mode);
                } else {
                    const bf16 * xh_src = nullptr;
                    Basis xh_basis = Basis::Plain;
                    linear(L.ffn_gate, nr, g_raw, n, xh_src, xh_basis);
                    linear(L.ffn_up, nr, u_raw, n, xh_src, xh_basis);
                }
                if (down_fq4_tp) {
                    if (sync_tp_amax) {
                        mk::swiglu_prep_fq4_part1(g_raw, u_raw, size_t(FF_loc), D.xh.p, loc_amax, use_sysmem, n, FF_loc, D.stream);
                        ck(cudaEventRecord(D.amax_ev[1], D.stream));
                    } else {
                        mk::swiglu_prep_fq4(g_raw, u_raw, size_t(FF_loc), D.fq4_xt.p, D.fq4_meta.p, D.xh.p, n, FF_loc, D.stream);
                        tqllm_cuda::fq4_matvec_prequant(L.ffn_down.p, L.ffn_down.aux, D.fq4_xt.p, D.fq4_meta.as<tqllm_cuda::Fq4ActGrp>(),
                                                        D.tp_proj_f32[1].as<float>(), true, H, FF_loc, n, D.stream, 0);
                    }
                } else {
                    mk::swiglu_prep(g_raw, u_raw, size_t(FF_loc), down_in, n, FF_loc, down_mode, D.stream);
                    linear_prepared(L.ffn_down, mlp, pr2, n, down_mode);
                }
            }
        }
        if (down_fq4_tp && sync_tp_amax) {
            for (int r = 0; r < 2; ++r) {
                ScopedRank sr(*this, r);
                DevCtx & D = cur();
                DevCtx & P = devs_[size_t(1 - r)];
                ck(cudaStreamWaitEvent(D.stream, P.amax_ev[1], 0));
                const float * peer_amax = use_sysmem ? D.tp_map_amax_peer[1] : P.tp_amax_self[1].as<float>();
                mk::swiglu_prep_fq4_part2(D.xh.p, peer_amax, use_sysmem, D.fq4_xt.p, D.fq4_meta.p, n, FF_loc, D.stream);
                const auto & L = D.tp_layers[l];
                tqllm_cuda::fq4_matvec_prequant(L.ffn_down.p, L.ffn_down.aux, D.fq4_xt.p, D.fq4_meta.as<tqllm_cuda::Fq4ActGrp>(),
                                                D.tp_proj_f32[1].as<float>(), true, H, FF_loc, n, D.stream, 0);
            }
        }

        const bool need_tap = (drafter_ && capture_feat_ && !skip_feat_tap_ && feat_slot_[l] >= 0);
        bf16 * tap_dst0 = (need_tap && down_fq4_tp)
            ? (feat_.as<bf16>() + size_t(feat_slot_[l]) * size_t(H))
            : nullptr;
        const size_t tap_stride = tap_dst0 ? size_t(drafter_->features()) : 0u;

        if (l + 1u < hp.n_layer) {
            attn_mode = attn_mode_of(l + 1u);
            attn_preq_fq4 = attn_fq4_of(l + 1u);
            run_allreduce_norm(1, l, false, true, false, attn_mode, down_fq4_tp, attn_preq_fq4, tap_dst0, tap_stride);
        } else if (head && (all_rows || n == 1)) {
            run_allreduce_norm(1, l, false, true, true, final_head_mode, down_fq4_tp, head_fq4_preq, tap_dst0, tap_stride);
        } else {
            run_allreduce_norm(1, l, false, false, false, mk::PrepOut::Bf16, down_fq4_tp, false, tap_dst0, tap_stride);
        }

        if (need_tap && !tap_dst0) {
            ScopedRank sr0(*this, 0);
            DevCtx & D0 = cur();
            const size_t F = size_t(drafter_->features());
            ck(cudaMemcpy2DAsync(feat_.as<bf16>() + size_t(feat_slot_[l]) * size_t(H),
                                 F * sizeof(bf16),
                                 D0.x.as<bf16>(), size_t(H) * sizeof(bf16),
                                 size_t(H) * sizeof(bf16), size_t(n),
                                 cudaMemcpyDeviceToDevice, D0.stream));
        }
    }

    if (head) {
        const int head_rows = all_rows ? n : 1;
        const bool use_fq4_head = (all_rows ? head_fq4_preq : head_fq4_any);
        for (int r = 0; r < 2; ++r) {
            ScopedRank sr(*this, r);
            DevCtx & D = cur();
            const Mat & hm = D.tp_head;
            const bool rank1_sysmem = (r == 1 && !p2p_uva_ && devs_[0].dev != devs_[1].dev);
            float * dst_bv = rank1_sysmem ? D.tp_map_best_v : D.tp_best_v.as<float>();
            uint32_t * dst_bi = rank1_sysmem ? D.tp_map_best_i : D.tp_best_i.as<uint32_t>();

            if (use_fq4_head) {
                if (!all_rows && n > 1) {
                    mk::rms_centered_prep_fq4(D.x.as<bf16>() + size_t(n - 1) * size_t(H),
                                              D.tp_out_norm.as<float>(), D.fq4_xt.p, D.fq4_meta.p,
                                              1, H, hp.f_norm_rms_eps, 0.0f, D.stream);
                }
                if (!need_full_logits) {
                    tqllm_cuda::fq4_matvec_prequant_argmax(
                        hm.p, hm.aux, D.fq4_xt.p, D.fq4_meta.as<tqllm_cuda::Fq4ActGrp>(),
                        hm.rows, hm.cols, head_rows, uint32_t(size_t(r) * V_loc),
                        hp.f_logit_scale, hp.f_final_logit_softcapping,
                        D.tp_part_v.as<float>(), D.tp_part_i.as<uint32_t>(),
                        dst_bv, dst_bi, nullptr, rank1_sysmem, D.stream);
                    continue;
                }
                tqllm_cuda::fq4_matvec_prequant(
                    hm.p, hm.aux, D.fq4_xt.p, D.fq4_meta.as<tqllm_cuda::Fq4ActGrp>(),
                    D.tp_hlog.as<float>(), true, hm.rows, hm.cols, head_rows, D.stream, 0);
            } else {
                if (!all_rows && n > 1) {
                    void * head_in = (final_head_mode == mk::PrepOut::Bf16)
                        ? static_cast<void *>(D.norm.as<bf16>())
                        : D.xh.p;
                    mk::rms_centered_prep(D.x.as<bf16>() + size_t(n - 1) * size_t(H),
                                          D.tp_out_norm.as<float>(), head_in,
                                          1, H, hp.f_norm_rms_eps, 0.0f, final_head_mode, D.stream);
                }
                if (final_head_mode == mk::PrepOut::Bf16) {
                    prep_input(hm.fmt->basis(), D.norm.as<bf16>(), H, head_rows);
                }
                const int mc = std::max(1, hm.fmt->max_exact_cols());
                for (int c0 = 0; c0 < head_rows; c0 += mc) {
                    const int nr = std::min(mc, head_rows - c0);
                    hm.fmt->matvec_f32(hm, D.xh.as<__half>() + size_t(c0) * size_t(H),
                                       D.tp_hlog.as<float>() + size_t(c0) * V_loc, nr, D.stream);
                }
            }
            mk::tp_logit_scale_softcap_half_argmax_rows(
                D.tp_hlog.as<float>(), head_rows, V_loc, uint32_t(size_t(r) * V_loc),
                hp.f_logit_scale, hp.f_final_logit_softcapping,
                D.tp_part_v.as<float>(), D.tp_part_i.as<uint32_t>(),
                dst_bv, dst_bi, D.stream);
        }

        // Join rank 1 -> rank 0 and merge argmax (+ optional full-vocab logit gather), CUDA-Graph safe.
        {
            ScopedRank sr1(*this, 1);
            DevCtx & D1 = cur();
            if (!p2p_uva_ && !same_dev && need_full_logits) {
                ck(cudaMemcpyAsync(h_tp_hlog1_, D1.tp_hlog.p, size_t(head_rows) * V_loc * sizeof(float), cudaMemcpyDeviceToHost, D1.stream));
            }
            ck(cudaEventRecord(D1.done_ev, D1.stream));
        }
        {
            ScopedRank sr0(*this, 0);
            DevCtx & D0 = cur();
            DevCtx & D1 = devs_[1];
            ck(cudaStreamWaitEvent(D0.stream, D1.done_ev, 0));

            uint32_t * out_amax = all_rows ? verify_amax_.as<uint32_t>() : amax_.as<uint32_t>();
            const float * v1_ptr = D1.tp_best_v.as<float>();
            const uint32_t * i1_ptr = D1.tp_best_i.as<uint32_t>();
            if (!p2p_uva_) {
                if (same_dev) {
                    float * v1_stage = D0.tp_part_v.as<float>();
                    uint32_t * i1_stage = D0.tp_part_i.as<uint32_t>();
                    ck(cudaMemcpyAsync(v1_stage, v1_ptr, size_t(head_rows) * sizeof(float), cudaMemcpyDeviceToDevice, D0.stream));
                    ck(cudaMemcpyAsync(i1_stage, i1_ptr, size_t(head_rows) * sizeof(uint32_t), cudaMemcpyDeviceToDevice, D0.stream));
                    v1_ptr = v1_stage;
                    i1_ptr = i1_stage;
                } else {
                    v1_ptr = D0.tp_map_best_v;
                    i1_ptr = D0.tp_map_best_i;
                }
            }
            mk::tp_merge_argmax_rows(D0.tp_best_v.as<float>(), D0.tp_best_i.as<uint32_t>(),
                                     v1_ptr, i1_ptr, out_amax, head_rows, D0.stream,
                                     all_rows ? d_verify_amax_map_ : nullptr);
            verify_amax_mapped_ready_ = (all_rows && d_verify_amax_map_ != nullptr);

            if (need_full_logits) {
                float * dst_full = all_rows ? vlog_.as<float>() : logits_.as<float>();
                const float * h1_ptr = D1.tp_hlog.as<float>();
                if (!p2p_uva_ && !same_dev) {
                    ck(cudaMemcpyAsync(D0.tp_peer_hlog.p, h_tp_hlog1_,
                                       size_t(head_rows) * V_loc * sizeof(float),
                                       cudaMemcpyHostToDevice, D0.stream));
                    h1_ptr = D0.tp_peer_hlog.as<float>();
                }
                mk::tp_gather_vocab_rows(D0.tp_hlog.as<float>(), h1_ptr,
                                         dst_full, head_rows, V_loc, V, D0.stream);
                if (all_rows) {
                    ck(cudaMemcpyAsync(logits_.p, vlog_.as<float>() + size_t(n - 1) * V,
                                       V * sizeof(float), cudaMemcpyDeviceToDevice, D0.stream));
                }
            }
        }
        return;
    }

    // Join rank 1 -> rank 0 when head == false (chunked prefill non-final chunk).
    {
        ScopedRank sr1(*this, 1);
        ck(cudaEventRecord(cur().done_ev, cur().stream));
    }
    {
        ScopedRank sr0(*this, 0);
        ck(cudaStreamWaitEvent(cur().stream, devs_[1].done_ev, 0));
    }
}

void MuseEngine::forward_tp(const uint32_t * ids, int n, uint32_t pos, bool head, bool all_rows) {
    if (tp_mode_) verify_amax_mapped_ready_ = false;
    if (n < 1 || n > rows_ || uint64_t(pos) + uint64_t(n) > context_) {
        throw std::runtime_error("muse: token block outside the context");
    }
    if (ids) {
        for (int i = 0; i < n; ++i) {
            if (ids[i] >= hp.vocab_size) {
                throw std::runtime_error("muse: token id outside the vocabulary");
            }
        }
        if (host_stage_busy_) {
            synchronize();
        }
        std::memcpy(h_tokens_, ids, size_t(n) * sizeof(uint32_t));
    }

    const bool dev_tok_stage = (!ids && n <= kMaxVerifyN);
    *h_pos_ = int(pos);
    if (dev_tok_stage) {
        const bool same_dev = (devs_[0].dev == devs_[1].dev);
        const bool use_sysmem = (!p2p_uva_ && !same_dev);
        ScopedRank sr0(*this, 0);
        DevCtx & D0 = cur();
        mk::tp_stage_pos_and_tokens_u32(
            D0.dpos.as<int>(), int(pos),
            D0.tp_tokens.as<uint32_t>(),
            use_sysmem ? reinterpret_cast<uint32_t *>(D0.tp_map_q16s_self[0]) : nullptr,
            size_t(n), D0.stream);
    } else if (!ids) {
        const bool same_dev = (devs_[0].dev == devs_[1].dev);
        {
            ScopedRank sr0(*this, 0);
            DevCtx & D0 = cur();
            ck(cudaMemcpyAsync(D0.dpos.p, h_pos_, sizeof(int), cudaMemcpyHostToDevice, D0.stream));
            if (!p2p_uva_ && !same_dev) {
                mk::tp_stage_sysmem_u32(D0.tp_tokens.p, D0.tp_map_self[0], size_t(n), D0.stream);
            }
            ck(cudaEventRecord(D0.ready_ev, D0.stream));
        }
        {
            ScopedRank sr1(*this, 1);
            DevCtx & D1 = cur();
            ck(cudaStreamWaitEvent(D1.stream, devs_[0].ready_ev, 0));
            ck(cudaMemcpyAsync(D1.dpos.p, h_pos_, sizeof(int), cudaMemcpyHostToDevice, D1.stream));
            if (same_dev) {
                ck(cudaMemcpyAsync(D1.tp_tokens.p, devs_[0].tp_tokens.p, size_t(n) * sizeof(uint32_t),
                                   cudaMemcpyDeviceToDevice, D1.stream));
            } else if (p2p_uva_) {
                ck(cudaMemcpyPeerAsync(D1.tp_tokens.p, D1.dev, devs_[0].tp_tokens.p, devs_[0].dev,
                                       size_t(n) * sizeof(uint32_t), D1.stream));
            } else {
                mk::tp_sysmem_bf16_to_local(D1.tp_map_peer[0], reinterpret_cast<bf16 *>(D1.tp_tokens.p),
                                            size_t(n) * 2u, D1.stream);
            }
            ck(cudaEventRecord(D1.done_ev, D1.stream));
        }
        ScopedRank sr0(*this, 0);
        ck(cudaStreamWaitEvent(cur().stream, devs_[1].done_ev, 0));
    } else {
        for (int r = 0; r < 2; ++r) {
            ScopedRank sr(*this, r);
            ck(cudaMemcpyAsync(cur().dpos.p, h_pos_, sizeof(int), cudaMemcpyHostToDevice, cur().stream));
            ck(cudaMemcpyAsync(cur().tp_tokens.p, h_tokens_, size_t(n) * sizeof(uint32_t), cudaMemcpyHostToDevice, cur().stream));
            if (r == 1) {
                ck(cudaEventRecord(cur().done_ev, cur().stream));
            }
        }
        ScopedRank sr0(*this, 0);
        ck(cudaStreamWaitEvent(cur().stream, devs_[1].done_ev, 0));
    }
    host_stage_busy_ = true;

    const bool need_full_logits = head && !fast_greedy_head_;
    verify_amax_mapped_ready_ = uses_mapped_verify_amax(n, head, all_rows, need_full_logits);
    const bool tree_active = all_rows && tree_verify_;
    const int seq_max = int(pos) + n;
    const bool graph_eligible = head && !has_active_images_in_range(pos, n) &&
        ((n == 1 && !all_rows) || (all_rows && n >= 1 && n <= kMaxVerifyN));
    const int mode_flags = (all_rows ? 1 : 0) | (need_full_logits ? 2 : 0) | (dev_tok_stage ? 4 : 0) | (tree_active ? 8 : 0);
    const std::pair<int, int> warm_key{n, mode_flags};
    const bool do_warm = graph_eligible && (warmed_graphs_.find(warm_key) == warmed_graphs_.end());
    const int bucket = std::max<int>(640, int(context_));
    const int eager_hint = (n <= kMaxVerifyN) ? bucket : seq_max;
    const std::tuple<int, int, int> gkey{n, mode_flags, bucket};

    const uint32_t kTpGraphSegLayers = (!p2p_uva_ && devs_[0].dev != devs_[1].dev)
        ? std::max(1u, hp.n_layer)
        : 20u;
    const uint32_t n_segs = (hp.n_layer + kTpGraphSegLayers - 1u) / kTpGraphSegLayers;
    bool launched_graph = false;
    if (graph_eligible && !do_warm && n_segs > 0u) {
        ScopedRank sr0(*this, 0);
        if (cur().failed_graphs.find(gkey) == cur().failed_graphs.end()) {
            int mem_ok = -1;
            bool all_ready = true;
            std::vector<cudaGraphExec_t> seg_execs;
            seg_execs.reserve(n_segs);
            for (uint32_t seg = 0; seg < n_segs; ++seg) {
                const uint32_t l_beg = seg * kTpGraphSegLayers;
                const uint32_t l_end = std::min(hp.n_layer, l_beg + kTpGraphSegLayers);
                const bool seg_head = head && (l_end == hp.n_layer);
                const std::tuple<int, int, int> skey{n, int(seg << 8) | mode_flags, bucket};
                auto it = cur().graphs.find(skey);
                if (it == cur().graphs.end()) {
                    if (mem_ok < 0) {
                        size_t free_b = 0, total_b = 0;
                        mem_ok = (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b > (256ULL << 20)) ? 1 : 0;
                    }
                    if (!mem_ok) {
                        all_ready = false;
                        break;
                    }
                    cudaGraph_t g = nullptr;
                    cudaGraphExec_t ge = nullptr;
                    cudaError_t err = cudaStreamBeginCapture(cur().stream, cudaStreamCaptureModeThreadLocal);
                    if (err == cudaSuccess) {
                        forward_tp_body_range(l_beg, l_end, n, bucket, seg_head, all_rows, need_full_logits, pos,
                                              dev_tok_stage);
                        err = cudaStreamEndCapture(cur().stream, &g);
                        if (err == cudaSuccess && g) {
                            err = cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0);
                            if (err == cudaSuccess && ge) {
                                it = cur().graphs.emplace(skey, ge).first;
                            } else {
                                std::fprintf(stderr, "[muse] WARN TP=2 cudaGraphInstantiate failed (n=%d, seg=%u): %s\n",
                                             n, seg, cudaGetErrorString(err));
                                (void) cudaGetLastError();
                                cur().failed_graphs.insert(gkey);
                                all_ready = false;
                            }
                            cudaGraphDestroy(g);
                        } else {
                            std::fprintf(stderr, "[muse] WARN TP=2 cudaStreamEndCapture failed (n=%d, seg=%u): %s\n",
                                         n, seg, cudaGetErrorString(err));
                            (void) cudaGetLastError();
                            cur().failed_graphs.insert(gkey);
                            all_ready = false;
                        }
                    } else {
                        (void) cudaGetLastError();
                        cur().failed_graphs.insert(gkey);
                        all_ready = false;
                    }
                    if (!all_ready) {
                        break;
                    }
                }
                seg_execs.push_back(it->second);
            }
            if (all_ready && seg_execs.size() == n_segs) {
                for (cudaGraphExec_t ge : seg_execs) {
                    ck(cudaGraphLaunch(ge, cur().stream));
                }
                launched_graph = true;
            }
        }
    }
    if (!launched_graph) {
        forward_tp_body(n, eager_hint, head, all_rows, need_full_logits, pos, dev_tok_stage);
    }

    if (do_warm) {
        warmed_graphs_.insert(warm_key);
        if (n == 1 && !all_rows) {
            decode_warmed_ = true;
        }
    }
    if (drafter_) {
        feat_rows_ = skip_feat_tap_ ? 0 : n;
    }
}

}  // namespace muse_detail
}  // namespace tqllm
