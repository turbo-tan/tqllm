#pragma once

#include "fn_checkpoint.hpp"
#include "qwen4exp_kernels.cuh"

template<class T>
inline void Checkpoint::head_matvec_a8(const Mat & m, const T * rows, float * logits, int count, int step, cudaStream_t s) {
    const size_t h = m.cols, v = m.rows;
    auto can_arena = [&](size_t bytes) {
        return bytes && g_arena && !g_persistent && g_arena->used + ((bytes + 255) & ~size_t(255)) <= g_arena->size;
    };
    if constexpr (std::is_same_v<T, float>) {
        const size_t wsb = m.fmt->a8_workspace_bytes(m, count, false);
        std::unique_ptr<Device<char>> ws = can_arena(wsb) ? std::make_unique<Device<char>>(wsb) : nullptr;
        m.fmt->project_a8(m, rows, logits, A8OutMode::F32, count, s, ws ? ws->p : nullptr, nullptr);
    } else {
        const int chunk = std::min(count, step);
        const size_t conv_count = size_t(chunk) * h, conv_bytes = conv_count * sizeof(float);
        std::unique_ptr<Device<float>> conv_arena;
        float * conv_p = nullptr;
        struct StreamBuf {
            float * p = nullptr; cudaStream_t s = nullptr;
            ~StreamBuf() { if (p) cudaFreeAsync(p, s); }
        } conv_stream;
        if (can_arena(conv_bytes)) {
            conv_arena = std::make_unique<Device<float>>(conv_count);
            conv_p = conv_arena->p;
        } else {
            ck(cudaMallocAsync(reinterpret_cast<void **>(&conv_stream.p), conv_bytes, s));
            conv_stream.s = s;
            conv_p = conv_stream.p;
        }
        const size_t wsb = m.fmt->a8_workspace_bytes(m, chunk, false);
        std::unique_ptr<Device<char>> ws = can_arena(wsb) ? std::make_unique<Device<char>>(wsb) : nullptr;
        for (int b = 0; b < count; b += chunk) {
            const int n = std::min(chunk, count - b);
            tqllm_cuda::wide_unpack(rows + size_t(b) * h, conv_p, int64_t(n) * h, s);
            m.fmt->project_a8(m, conv_p, logits + size_t(b) * v, A8OutMode::F32, n, s, ws ? ws->p : nullptr, nullptr);
        }
    }
}

inline void Checkpoint::project_a8_dense(const std::string & name, const float * input, float * output, __half * output_h,
                                         int cols, int rows, int tokens, bool prequant_x) const {
    if (tokens == 0) return;
    require(input && !prequant_x && tokens > 0, "A8 projection requires plain FP32 input: " + name);
    require(!owners_.count(name.substr(0, name.size() - 6) + "input_scale"), "HC input scale needs an explicit implementation");
    Resident local; Resident * slot = &local;
    if (resident) { auto & r = resident_[name]; if (!r) r = std::make_unique<Resident>(); slot = r.get(); }
    load_native(*slot, name, rows, cols);
    const auto & m = slot->m; const auto s = stream_;
    const A8OutMode mode = output_h ? A8OutMode::F16FromBf16 : A8OutMode::BF16AsF32;
    const A8Act * sa = (a8_src_ == input && a8_tokens_ == tokens && a8_cols_ == cols && a8_key_ &&
                        !slot->a8_key.empty() && slot->a8_key == *a8_key_) ? &a8_act_ : nullptr;
    const size_t wsb = m.fmt->a8_workspace_bytes(m, tokens, sa != nullptr);
    const bool arena_ws = wsb && g_arena && !g_persistent && g_arena->used + ((wsb + 255) & ~size_t(255)) <= g_arena->size;
    std::unique_ptr<Device<char>> ws = arena_ws ? std::make_unique<Device<char>>(wsb) : nullptr;
    m.fmt->project_a8(m, input, output_h ? static_cast<void *>(output_h) : static_cast<void *>(output),
                      mode, tokens, s, ws ? ws->p : nullptr, sa);
    if (!resident) ck(cudaStreamSynchronize(s));
}

// A later graph bucket may use an A8 projection that startup's short warm-up did
// not need. Upload its Mat and signs before any capture.
inline void Checkpoint::preload_a8_mats() const {
    for (const auto & [name, i] : owners_) {
        const auto & t = files_[i]->file().tensors.at(name);
        const auto * format = weight_format(t.type);
        if (!format || !format->has_a8()) continue;
        require(t.ne.size() == 2, "A8 projection must be a matrix: " + name);
        if (name == "output.weight") {
            (void)head_resident();  // validate against the trunk's hidden size before caching
            continue;
        }
        auto & r = resident_[name]; if (!r) r = std::make_unique<Resident>();
        load_native(*r, name, int(t.ne[1]), int(t.ne[0]));
    }
}

inline void Checkpoint::preload_a8_gate_inputs() const {
    if (!a8_gate_inputs_.empty()) return;
    PersistentAlloc keep;
    const size_t nlayers = static_cast<size_t>(config.layers + (has_mtp ? 1 : 0));
    std::vector<A8GateInput> inputs(nlayers);
    bool any = false;
    for (size_t l = 0; l < nlayers; ++l) {
        const uint32_t etype = expert_type(int(l), 0);
        const auto * ef = expert_weight_format(etype);
        if (!ef || !ef->has_expert_a8()) continue;
        const auto prefix = "blk." + std::to_string(l) + ".";
        const auto & kv = file(prefix + expert_suffixes[0]).file().kv;
        const auto found = kv.find("tqllm.a8." + prefix + "gate_input");
        if (found == kv.end() || found->second.str.empty()) continue;
        const auto & sign = found->second;
        std::vector<char> host(sign.str.begin(), sign.str.end());
        auto & input = inputs[l];
        tqllm::Upload up = [&](const void * data, size_t bytes) -> const void * {
            input.storage = std::make_unique<Device<char>>(bytes);
            ck(cudaMemcpy(input.storage->p, data, bytes, cudaMemcpyHostToDevice));
            return input.storage->p;
        };
        input.mat = ef->load_a8_input(host, config.hidden, up, nullptr);
        if (input.mat.fmt) any = true;
    }
    if (any) a8_gate_inputs_ = std::move(inputs);
}

struct FnSharedA8 {
    const Checkpoint & cp;
    std::unique_ptr<Device<char>> buf;
    bool set = false;
    FnSharedA8(const Checkpoint & c, const std::string & prefix, const char * sa, const char * sb,
               const float * x, int tokens, bool side = false) : cp(c) {
        if (!c.resident || !x || tokens <= 0) return;
        const std::string na = prefix + sa, nb = prefix + sb;
        if (!c.has_tensor(na) || !c.has_tensor(nb)) return;
        const auto & ta = c.file(na).file().tensors.at(na);
        const auto & tb = c.file(nb).file().tensors.at(nb);
        if (ta.ne.size() != 2 || tb.ne.size() != 2 || ta.ne[0] != tb.ne[0]) return;
        const auto * fa = tqllm::weight_format(ta.type);
        const auto * fb = tqllm::weight_format(tb.type);
        if (!fa || !fb || !fa->has_a8() || !fb->has_a8()) return;
        const int cols = int(ta.ne[0]), rows_a = int(ta.ne[1]), rows_b = int(tb.ne[1]);
        const size_t bytes = fa->a8_act_bytes(cols, tokens);
        if (!bytes) return;
        const size_t aligned = (bytes + 255) & ~size_t(255);
        (void)side;
        if (!g_arena || g_persistent || g_arena->used + aligned > g_arena->size) return;
        auto & ra = c.resident_[na]; if (!ra) ra = std::make_unique<Checkpoint::Resident>();
        auto & rb = c.resident_[nb]; if (!rb) rb = std::make_unique<Checkpoint::Resident>();
        c.load_native(*ra, na, rows_a, cols);
        c.load_native(*rb, nb, rows_b, cols);
        if (ra->a8_key.empty() || ra->a8_key != rb->a8_key) return;
        buf = std::make_unique<Device<char>>(bytes);
        const tqllm::A8Act act = fa->a8_act_view(buf->p, cols, tokens);
        ra->m.fmt->act_a8(ra->m, x, tokens, cols, act, c.stream_);
        c.a8_src_ = x; c.a8_tokens_ = tokens; c.a8_cols_ = cols;
        c.a8_key_ = &ra->a8_key; c.a8_act_ = act;
        set = true;
    }
    ~FnSharedA8() { if (set) { cp.a8_src_ = nullptr; cp.a8_key_ = nullptr; cp.a8_act_ = {}; } }
};

struct FnGateA8 {
    std::unique_ptr<Device<char>> storage;
    tqllm::A8Act act{};

    FnGateA8(const tqllm::Mat & signs, const float * input, int tokens) {
        if (!signs.fmt || !signs.meta || !input || tokens <= 0) return;
        const size_t bytes = signs.fmt->a8_act_bytes(signs.cols, tokens);
        if (!bytes) return;
        storage = std::make_unique<Device<char>>(bytes);
        act = signs.fmt->a8_act_view(storage->p, signs.cols, tokens);
        signs.fmt->act_a8(signs, input, tokens, signs.cols, act, nullptr);
    }
};

// Keep the float FFN input through A8's BF16 rounding. The down product
// takes the existing FP16 SwiGLU image and resolves its signs in the same slot.
inline bool fn_moe_a8(const tqllm::Mat & g, const tqllm::Mat & u, const tqllm::Mat & d,
                      const float * input, const tqllm::A8ExpertRoutes & routes, int ff,
                      tqllm::A8Act shared, __nv_bfloat16 * ed, __nv_bfloat16 * eg = nullptr, __nv_bfloat16 * eu = nullptr,
                      __half * ax = nullptr) {
    if (!g.fmt || !g.fmt->has_expert_a8()) return false;
    if (u.fmt != g.fmt || d.fmt != g.fmt) throw std::logic_error("A8 MoE: mixed expert bank formats");
    static_assert(tqllm_cuda::kDedupCols == 8 && tqllm_cuda::kDedupStride == 18, "A8 dedup layout must match moe_dedup_maps");
    ArenaMark mark;
    const auto * wf = g.fmt;
    const size_t gate_bytes = shared.q ? 0 : 2 * wf->a8_act_bytes(g.cols, routes.size());
    const size_t down_bytes = wf->a8_act_bytes(d.cols, routes.size());
    const bool fused_decode = !eg && !routes.counts && ff >= 128 && (ff % 128) == 0 && ff <= 4096;
    Device<char> a8(std::max<size_t>(1, fused_decode ? (gate_bytes + down_bytes) : std::max(gate_bytes, down_bytes)));
    const size_t ex_gu = wf->expert_a8_extra_bytes(ff, g.cols, routes, true);
    const size_t ex_dn = wf->expert_a8_extra_bytes(g.cols, d.cols, routes, false);
    Device<char> extra(std::max<size_t>(1, std::max(ex_gu, ex_dn)));
    if (fused_decode) {
        wf->expert_moe_a8_fused(g, u, d, ff, g.cols, input, routes, ed, nullptr,
                                gate_bytes ? a8.p : nullptr, a8.p + gate_bytes, shared, extra.p);
        return true;
    }
    const size_t count = size_t(routes.size()) * ff;
    std::unique_ptr<Device<__nv_bfloat16>> own_g, own_u;
    std::unique_ptr<Device<__half>> own_ax;
    if (!eg) {
        own_g = std::make_unique<Device<__nv_bfloat16>>(count);
        own_u = std::make_unique<Device<__nv_bfloat16>>(count);
        own_ax = std::make_unique<Device<__half>>(count);
        eg = own_g->p;
        eu = own_u->p;
        ax = own_ax->p;
    }
    wf->expert_gateup_a8(g, u, ff, input, routes, {eg}, {eu}, true, nullptr, a8.p, shared, extra.p);
    if (routes.counts)
        tqllm_cuda::fn_swiglu_bf16_h_groups(eg, eu, ax, routes.counts, routes.assignments, routes.slot_count,
                                            routes.list_stride, ff, nullptr);
    else
        tqllm_cuda::fn_swiglu_bf16_h_slots(eg, eu, ax, routes.slots, routes.size(), ff, nullptr);
    wf->expert_down_a8(d, g.cols, ax, routes, {ed}, true, nullptr, a8.p, extra.p);
    return true;
}
