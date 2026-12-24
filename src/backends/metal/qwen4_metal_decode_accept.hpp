#pragma once

// Single-encoder Metal accept step for Qwen4 speculative decode (accept_prefix and accept_path).
// Included at the bottom of qwen4_metal_decode.cpp inside namespace tqllm::mlx_backend.

namespace {

struct Q4AcceptArgs {
    uint32_t count;
    uint32_t hist;
    uint32_t width;
    uint32_t vh;
    uint32_t kh;
    uint32_t start;
    uint32_t cap;
    uint32_t dim;
    int32_t rows[32];
};

static_assert(sizeof(Q4AcceptArgs) % 16 == 0, "Q4AcceptArgs must be 16-byte aligned");

static constexpr const char* kQ4AcceptMetalSrc = R"METAL(
#include <metal_stdlib>
using namespace metal;

struct Q4AcceptArgs {
    uint count;
    uint hist;
    uint width;
    uint vh;
    uint kh;
    uint start;
    uint cap;
    uint dim;
    int32_t rows[32];
};

[[kernel]] void k_q4d_accept_conv(
    device const float* prev [[buffer(0)]],
    device const float* cur  [[buffer(1)]],
    device float* out        [[buffer(2)]],
    constant Q4AcceptArgs& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    const uint total = p.hist * p.width;
    if (gid >= total) return;
    const uint r = gid / p.width;
    const uint c = gid - r * p.width;
    const uint pos = p.count + r;
    if (pos < p.hist) out[gid] = prev[pos * p.width + c];
    else out[gid] = cur[uint(p.rows[pos - p.hist]) * p.width + c];
}

[[kernel]] void k_q4d_accept_gdn_replay(
    device const float* keys   [[buffer(0)]],
    device const float* decay  [[buffer(1)]],
    device const float* deltas [[buffer(2)]],
    device const float4* init  [[buffer(3)]],
    device float4* state       [[buffer(4)]],
    constant Q4AcceptArgs& p   [[buffer(5)]],
    uint i [[thread_position_in_grid]])
{
    const uint total = p.vh * 128u * 32u;
    if (i >= total) return;
    const uint head = i / (128u * 32u);
    const uint row = (i / 32u) & 127u;
    const uint col = (i & 31u) * 4u;
    float4 s = init[i];
    for (uint t = 0u; t < p.count; ++t) {
        const uint src = uint(p.rows[t]);
        const float4 key = *((const device float4*)(keys + (src * p.kh + (head % p.kh)) * 128u + col));
        const float delta = deltas[(src * p.vh + head) * 128u + row];
        s *= decay[src * p.vh + head];
        for (uint j = 0u; j < 4u; ++j) s[j] = s[j] + key[j] * delta;
    }
    state[i] = s;
}

[[kernel]] void k_q4d_accept_kv_u16(
    device ushort4* buf      [[buffer(0)]],
    constant Q4AcceptArgs& p [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    const uint dim4 = p.dim >> 2u;
    const uint total = p.kh * dim4;
    if (gid >= total) return;
    const uint h = gid / dim4;
    const uint d4 = gid - h * dim4;
    const size_t hbase = size_t(h) * size_t(p.cap) * size_t(dim4) + size_t(d4);
    for (uint i = 0u; i < p.count; ++i) {
        const uint src = uint(p.rows[i]);
        if (src != i) {
            buf[hbase + size_t(p.start + i) * size_t(dim4)] = buf[hbase + size_t(p.start + src) * size_t(dim4)];
        }
    }
}
)METAL";

struct Q4AcceptKvMeta {
    uint32_t heads;
    uint32_t cap;
    uint32_t dim;
};

class Q4AcceptPrimitive final : public mx::Primitive {
public:
    Q4AcceptPrimitive(
        mx::Stream stream,
        Q4AcceptArgs base,
        int num_gdn,
        int conv_width,
        bool has_ple,
        int ple_hist,
        int ple_width,
        std::vector<Q4AcceptKvMeta> kv_meta)
        : mx::Primitive(stream),
          base_(base),
          num_gdn_(num_gdn),
          conv_width_(conv_width),
          has_ple_(has_ple),
          ple_hist_(ple_hist),
          ple_width_(ple_width),
          kv_meta_(std::move(kv_meta)) {}

    const char* name() const override { return "Q4MetalAccept"; }

    void eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&) override {
        throw std::runtime_error("Q4MetalAccept: GPU only");
    }

    void eval_gpu(const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs) override {
        for (auto& out : outputs) {
            out.set_data(mx::allocator::malloc(out.nbytes()));
        }
        auto& d = mx::metal::device(stream().device);
        static MTL::Library* lib = d.get_library("tqllm_q4d_accept_v1", []() -> std::string {
            return std::string(kQ4AcceptMetalSrc);
        });
        static MTL::ComputePipelineState* p_conv = d.get_kernel("k_q4d_accept_conv", lib, "k_q4d_accept_conv", {});
        static MTL::ComputePipelineState* p_gdn = d.get_kernel("k_q4d_accept_gdn_replay", lib, "k_q4d_accept_gdn_replay", {});
        static MTL::ComputePipelineState* p_kv = d.get_kernel("k_q4d_accept_kv_u16", lib, "k_q4d_accept_kv_u16", {});

        auto& enc = mx::metal::get_command_encoder(stream());
        mx::metal::CommandEncoder::ConcurrentContext cc(enc);

        size_t in_i = 0, out_i = 0;
        // 1. GDN conv + state replay (all layers independent -> concurrent)
        if (num_gdn_ > 0) {
            Q4AcceptArgs ac = base_;
            ac.width = uint32_t(conv_width_);
            const uint32_t conv_tot = ac.hist * ac.width;
            const MTL::Size conv_g((conv_tot + 255u) / 256u, 1, 1);
            const MTL::Size conv_t(256, 1, 1);
            const uint32_t gdn_tot = base_.vh * 128u * 32u;
            const MTL::Size gdn_g((gdn_tot + 255u) / 256u, 1, 1);
            const MTL::Size gdn_t(256, 1, 1);
            for (int g = 0; g < num_gdn_; ++g) {
                enc.set_compute_pipeline_state(p_conv);
                enc.set_input_array(inputs[in_i + 0], 0);
                enc.set_input_array(inputs[in_i + 1], 1);
                enc.set_output_array(outputs[out_i + 0], 2);
                enc.set_bytes(ac, 3);
                enc.dispatch_threadgroups(conv_g, conv_t);

                enc.set_compute_pipeline_state(p_gdn);
                enc.set_input_array(inputs[in_i + 2], 0);
                enc.set_input_array(inputs[in_i + 3], 1);
                enc.set_input_array(inputs[in_i + 4], 2);
                enc.set_input_array(inputs[in_i + 5], 3);
                enc.set_output_array(outputs[out_i + 1], 4);
                enc.set_bytes(base_, 5);
                enc.dispatch_threadgroups(gdn_g, gdn_t);

                in_i += 6;
                out_i += 2;
            }
        }

        // 2. Optional PLE conv update
        if (has_ple_) {
            Q4AcceptArgs ap = base_;
            ap.hist = uint32_t(ple_hist_);
            ap.width = uint32_t(ple_width_);
            const uint32_t tot = ap.hist * ap.width;
            enc.set_compute_pipeline_state(p_conv);
            enc.set_input_array(inputs[in_i + 0], 0);
            enc.set_input_array(inputs[in_i + 1], 1);
            enc.set_output_array(outputs[out_i + 0], 2);
            enc.set_bytes(ap, 3);
            enc.dispatch_threadgroups(MTL::Size((tot + 255u) / 256u, 1, 1), MTL::Size(256, 1, 1));
            in_i += 2;
            out_i += 1;
        }

        // 3. Optional in-place u16 KV / QSA-index compaction for branching accept_path
        if (!kv_meta_.empty()) {
            enc.set_compute_pipeline_state(p_kv);
            for (size_t k = 0; k < kv_meta_.size(); ++k) {
                Q4AcceptArgs ak = base_;
                ak.kh = kv_meta_[k].heads;
                ak.cap = kv_meta_[k].cap;
                ak.dim = kv_meta_[k].dim;
                const uint32_t tot = ak.kh * (ak.dim >> 2u);
                const uint32_t tg = tot < 128u ? tot : 128u;
                mx::array kv_mut = inputs[in_i + k];
                enc.set_output_array(kv_mut, 0);
                enc.set_bytes(ak, 1);
                enc.dispatch_threadgroups(MTL::Size((tot + tg - 1u) / tg, 1, 1), MTL::Size(tg, 1, 1));
            }
        }
    }

    bool is_equivalent(const mx::Primitive&) const override { return false; }

private:
    Q4AcceptArgs base_;
    int num_gdn_;
    int conv_width_;
    bool has_ple_;
    int ple_hist_;
    int ple_width_;
    std::vector<Q4AcceptKvMeta> kv_meta_;
};

}  // namespace

bool q4d_accept_step(
    const std::vector<LayerWeights>& lw,
    const std::vector<Cache>& before_caches,
    const std::vector<PrefixTape>& tapes,
    std::vector<Cache>& caches,
    std::vector<std::optional<mx::array>>& kv_keys,
    std::vector<std::optional<mx::array>>& kv_values,
    std::vector<std::optional<mx::array>>& kv_index,
    const std::vector<int32_t>& rows,
    int start,
    int conv_hist,
    int kh,
    int vh,
    int ple_layer,
    int ple_hist,
    bool compact_kv,
    bool skip_gdn,
    bool update_kv_len) {
    if (!m5_matrix_unit()) return false;
    const int count = int(rows.size());
    if (count < 1 || count > 32 || conv_hist < 1 || kh < 1 || vh < 1 || vh % kh != 0) return false;
    for (int i = 0; i < count; ++i) {
        if (rows[size_t(i)] < 0 || rows[size_t(i)] >= 32) return false;
        if (compact_kv && ((i == 0 && rows[0] != 0) || (i > 0 && rows[size_t(i)] <= rows[size_t(i - 1)]))) return false;
    }

    std::vector<int> gdn_layers;
    std::vector<mx::array> inputs;
    std::vector<mx::Shape> out_shapes;
    std::vector<mx::Dtype> out_dtypes;
    int conv_width = 0;
    const int L = int(lw.size());

    if (!skip_gdn) for (int l = 0; l < L; ++l) {
        if (lw[size_t(l)].full_attn) continue;
        const auto& tape = tapes[size_t(l)];
        if (!tape.conv_prev || !tape.conv_rows || !tape.keys || !tape.decay || !tape.deltas) continue;
        if (tape.conv_prev->dtype() != mx::float32 || tape.conv_rows->dtype() != mx::float32 ||
            tape.keys->dtype() != mx::float32 || tape.decay->dtype() != mx::float32 ||
            tape.deltas->dtype() != mx::float32 ||
            tape.conv_prev->ndim() != 2 || tape.conv_rows->ndim() != 2 ||
            tape.conv_prev->shape(0) != conv_hist ||
            tape.conv_prev->shape(1) != tape.conv_rows->shape(1) ||
            tape.keys->ndim() != 4 || tape.keys->shape(0) != 1 || tape.keys->shape(2) != kh || tape.keys->shape(3) != 128 ||
            tape.deltas->ndim() != 3 || tape.deltas->shape(1) != vh || tape.deltas->shape(2) != 128 ||
            tape.decay->ndim() != 3 || tape.decay->shape(0) != 1 || tape.decay->shape(2) != vh) {
            return false;
        }
        const int w = tape.conv_prev->shape(1);
        if (conv_width == 0) conv_width = w;
        else if (w != conv_width) return false;

        mx::array st = before_caches[size_t(l)].state
            ? (before_caches[size_t(l)].state->dtype() == mx::float32
                   ? *before_caches[size_t(l)].state
                   : mx::astype(*before_caches[size_t(l)].state, mx::float32))
            : mx::zeros({1, vh, 128, 128}, mx::float32);
        if (st.shape() != mx::Shape{1, vh, 128, 128}) return false;

        gdn_layers.push_back(l);
        inputs.push_back(contig_rc(*tape.conv_prev));
        inputs.push_back(contig_rc(*tape.conv_rows));
        inputs.push_back(contig_rc(*tape.keys));
        inputs.push_back(contig_rc(*tape.decay));
        inputs.push_back(contig_rc(*tape.deltas));
        inputs.push_back(contig_rc(st));
        out_shapes.push_back({conv_hist, conv_width});
        out_dtypes.push_back(mx::float32);
        out_shapes.push_back({1, vh, 128, 128});
        out_dtypes.push_back(mx::float32);
    }

    bool has_ple = false;
    int ple_width = 0;
    if (ple_layer >= 0 && ple_layer < L && tapes[size_t(ple_layer)].ple_prev && tapes[size_t(ple_layer)].ple_rows) {
        const auto& pp = *tapes[size_t(ple_layer)].ple_prev;
        const auto& pr = *tapes[size_t(ple_layer)].ple_rows;
        if (ple_hist < 1 || pp.dtype() != mx::float32 || pr.dtype() != mx::float32 ||
            pp.ndim() != 2 || pr.ndim() != 2 || pp.shape(0) != ple_hist || pp.shape(1) != pr.shape(1)) {
            return false;
        }
        has_ple = true;
        ple_width = pp.shape(1);
        inputs.push_back(contig_rc(pp));
        inputs.push_back(contig_rc(pr));
        out_shapes.push_back({ple_hist, ple_width});
        out_dtypes.push_back(mx::float32);
    }

    std::vector<Q4AcceptKvMeta> kv_meta;
    if (compact_kv) {
        if (!skip_gdn && gdn_layers.empty()) return false;  // synthetic full-attn-only tests use MLX path for explicit DAG ordering
        for (int l = 0; l < L; ++l) {
            if (!lw[size_t(l)].full_attn) continue;
            for (const auto* kv : {&kv_keys[size_t(l)], &kv_values[size_t(l)], &kv_index[size_t(l)]}) {
                if (!*kv) continue;
                const auto& a = **kv;
                const bool is_u8 = a.dtype() == mx::uint8;
                const bool dt_ok = a.dtype() == mx::bfloat16 || a.dtype() == mx::float16 || is_u8;
                const uint32_t dim_u16 = is_u8 ? uint32_t(a.shape(3) >> 1) : uint32_t(a.shape(3));
                if (!a.flags().row_contiguous || !dt_ok || a.ndim() != 4 || a.shape(0) != 1 ||
                    (is_u8 && (a.shape(3) & 7) != 0) || (!is_u8 && (a.shape(3) & 3) != 0) || start + rows.back() >= a.shape(2)) {
                    return false;
                }
                inputs.push_back(a);
                kv_meta.push_back(Q4AcceptKvMeta{uint32_t(a.shape(1)), uint32_t(a.shape(2)), dim_u16});
            }
        }
    }

    if (gdn_layers.empty() && !has_ple && kv_meta.empty()) {
        if (update_kv_len) {
            for (int l = 0; l < L; ++l) {
                if (lw[size_t(l)].full_attn) caches[size_t(l)].kv_len = start + count;
            }
        }
        return true;
    }
    if (out_shapes.empty()) {
        out_shapes.push_back({1});
        out_dtypes.push_back(mx::float32);
    }

    Q4AcceptArgs base{};
    base.count = uint32_t(count);
    base.hist = uint32_t(conv_hist);
    base.width = uint32_t(conv_width);
    base.vh = uint32_t(vh);
    base.kh = uint32_t(kh);
    base.start = uint32_t(start);
    for (int i = 0; i < count; ++i) base.rows[i] = rows[size_t(i)];

    auto stream = mx::default_stream(mx::Device::gpu);
    auto prim = std::make_shared<Q4AcceptPrimitive>(
        stream, base, int(gdn_layers.size()), conv_width, has_ple, ple_hist, ple_width, std::move(kv_meta));
    auto outs = mx::array::make_arrays(std::move(out_shapes), std::move(out_dtypes), std::move(prim), std::move(inputs));

    size_t oi = 0;
    for (int l : gdn_layers) {
        caches[size_t(l)].conv = outs[oi++];
        caches[size_t(l)].state = outs[oi++];
    }
    if (has_ple) {
        caches[size_t(ple_layer)].ple_conv = outs[oi++];
    }
    if (update_kv_len) {
        for (int l = 0; l < L; ++l) {
            if (lw[size_t(l)].full_attn) caches[size_t(l)].kv_len = start + count;
        }
    }
    if (!outs.empty()) mx::async_eval(outs);
    return true;
}

bool q4d_try_defer_gdn_accept(
    const std::vector<LayerWeights>& lw,
    const std::vector<Cache>& before_caches,
    const std::vector<PrefixTape>& tapes,
    std::vector<Cache>& caches,
    std::vector<std::optional<mx::array>>& kv_keys,
    std::vector<std::optional<mx::array>>& kv_values,
    std::vector<std::optional<mx::array>>& kv_index,
    const std::vector<int32_t>& rows,
    int start,
    int conv_hist,
    int kh,
    int vh,
    int ple_layer,
    int ple_hist,
    bool compact_kv) {
    if (!m5_matrix_unit() || rows.empty() || rows.size() > 32) return false;
    const int L = int(lw.size());
    int n_gdn = 0;
    for (int l = 0; l < L; ++l) {
        if (lw[size_t(l)].full_attn) continue;
        ++n_gdn;
        const auto& tape = tapes[size_t(l)];
        const auto& bs = before_caches[size_t(l)].state;
        if (!tape.conv_prev || !tape.conv_rows || !tape.keys || !tape.decay || !tape.deltas || !bs ||
            tape.conv_prev->dtype() != mx::float32 || tape.conv_rows->dtype() != mx::float32 ||
            tape.keys->dtype() != mx::float32 || tape.decay->dtype() != mx::float32 ||
            tape.deltas->dtype() != mx::float32 || bs->dtype() != mx::float32 || bs->ndim() != 4) {
            return false;
        }
    }
    if (n_gdn == 0) return false;
    if (!q4d_accept_step(lw, before_caches, tapes, caches, kv_keys, kv_values, kv_index,
                         rows, start, conv_hist, kh, vh, ple_layer, ple_hist, compact_kv, true)) {
        return false;
    }
    for (int l = 0; l < L; ++l) {
        if (lw[size_t(l)].full_attn) continue;
        const auto& tape = tapes[size_t(l)];
        caches[size_t(l)].pending = PendingGdnReplay{
            *tape.conv_prev, *tape.conv_rows, *tape.keys, *tape.decay, *tape.deltas, *before_caches[size_t(l)].state, rows};
    }
    return true;
}

void q4d_materialize_pending_gdn(
    const std::vector<LayerWeights>& lw,
    std::vector<Cache>& caches,
    std::vector<std::optional<mx::array>>& kv_keys,
    std::vector<std::optional<mx::array>>& kv_values,
    std::vector<std::optional<mx::array>>& kv_index,
    int conv_hist,
    int kh,
    int vh) {
    const int L = int(lw.size());
    int first = -1;
    for (int l = 0; l < L; ++l) {
        if (!lw[size_t(l)].full_attn && caches[size_t(l)].pending) { first = l; break; }
    }
    if (first < 0) return;
    const auto rows = caches[size_t(first)].pending->rows;
    std::vector<Cache> before(static_cast<size_t>(L));
    std::vector<PrefixTape> ptapes(static_cast<size_t>(L));
    bool same_rows = true;
    for (int l = 0; l < L; ++l) {
        if (lw[size_t(l)].full_attn || !caches[size_t(l)].pending) continue;
        const auto& pr = *caches[size_t(l)].pending;
        if (pr.rows != rows) { same_rows = false; break; }
        before[size_t(l)].state = pr.state_before;
        ptapes[size_t(l)].conv_prev = pr.conv_prev;
        ptapes[size_t(l)].conv_rows = pr.conv_rows;
        ptapes[size_t(l)].keys = pr.keys;
        ptapes[size_t(l)].decay = pr.decay;
        ptapes[size_t(l)].deltas = pr.deltas;
    }
    if (same_rows && q4d_accept_step(lw, before, ptapes, caches, kv_keys, kv_values, kv_index,
                                     rows, 0, conv_hist, kh, vh, -1, 0, false, false, false)) {
        for (int l = 0; l < L; ++l) {
            if (!lw[size_t(l)].full_attn) caches[size_t(l)].pending.reset();
        }
        return;
    }
    for (int l = 0; l < L; ++l) {
        auto& c = caches[size_t(l)];
        if (lw[size_t(l)].full_attn || !c.pending) continue;
        const auto& pr = *c.pending;
        const int cnt = int(pr.rows.size());
        const auto idx = mx::array(pr.rows.data(), {cnt}, mx::int32);
        auto joined = mx::concatenate({pr.conv_prev, mx::take(pr.conv_rows, idx, 0)}, 0);
        c.conv = tqllm::mlx_backend::contig_rc(mx::slice(joined, {cnt, 0}, {cnt + conv_hist, joined.shape(1)}));
        c.state = gdn_replay_prefix(pr.keys, pr.decay, pr.deltas, pr.state_before, cnt, &idx, false);
        c.pending.reset();
    }
}

void q4d_accept_mlx_fallback(
    const std::vector<LayerWeights>& lw,
    const std::vector<Cache>& before_caches,
    const std::vector<PrefixTape>& tapes,
    std::vector<Cache>& caches,
    std::vector<std::optional<mx::array>>& kv_keys,
    std::vector<std::optional<mx::array>>& kv_values,
    std::vector<std::optional<mx::array>>& kv_index,
    const std::vector<int32_t>& rows,
    int start,
    int batch_count,
    int conv_hist,
    int ple_layer,
    int ple_hist,
    bool compact_kv) {
    const int count = int(rows.size());
    const int L = int(lw.size());
    std::optional<mx::array> idx;
    if (compact_kv) idx = mx::array(rows.data(), {count}, mx::int32);
    std::vector<mx::array> kv_vals;
    std::vector<std::pair<std::optional<mx::array>*, mx::array>> kv_moves;
    for (int l = 0; l < L; ++l) {
        auto& c = caches[size_t(l)];
        const auto& tape = tapes[size_t(l)];
        if (ple_layer == l && tape.ple_prev && tape.ple_rows) {
            auto sel = compact_kv ? mx::take(*tape.ple_rows, *idx, 0) : mx::slice(*tape.ple_rows, {0, 0}, {count, tape.ple_rows->shape(1)});
            auto joined = mx::concatenate({*tape.ple_prev, sel}, 0);
            c.ple_conv = tqllm::mlx_backend::contig_rc(mx::slice(joined, {count, 0}, {count + ple_hist, joined.shape(1)}));
        }
        if (lw[size_t(l)].full_attn) {
            if (compact_kv) {
                for (auto* kv : {&kv_keys[size_t(l)], &kv_values[size_t(l)], &kv_index[size_t(l)]}) {
                    if (!*kv) continue;
                    auto& a = **kv;
                    auto mv = mx::take(mx::slice(a, {0, 0, start, 0}, {1, a.shape(1), start + batch_count, a.shape(3)}), *idx, 2);
                    kv_vals.push_back(mv);
                    kv_moves.emplace_back(kv, std::move(mv));
                }
            }
            c.kv_len = start + count;
        } else if (tape.conv_rows && tape.deltas) {
            auto sel = compact_kv ? mx::take(*tape.conv_rows, *idx, 0) : mx::slice(*tape.conv_rows, {0, 0}, {count, tape.conv_rows->shape(1)});
            auto joined = mx::concatenate({*tape.conv_prev, sel}, 0);
            c.conv = tqllm::mlx_backend::contig_rc(mx::slice(joined, {count, 0}, {count + conv_hist, joined.shape(1)}));
            c.state = gdn_replay_prefix(*tape.keys, *tape.decay, *tape.deltas,
                                        before_caches[size_t(l)].state, count, compact_kv ? &*idx : nullptr, false);
        }
    }
    if (!kv_vals.empty()) {
        mx::eval(kv_vals);
        for (const auto& [kv, mv] : kv_moves) {
            auto& a = **kv;
            a = mx::slice_update(a, mv, {0, 0, start, 0}, {1, a.shape(1), start + count, a.shape(3)});
        }
    }
}
