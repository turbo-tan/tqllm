#include <set>
#include <fstream>
#include <tuple>
#include <chrono>
// Flash-Next layer forward (decode, verify and short prefill chunks) and the router.
#include "debug.hpp"
#include "core/pinned_host_cuda.hpp"
#include "fn_model.hpp"
#include "decode_rules.hpp"
#include <atomic>
#include <cstdlib>
#include <cstring>
#include "fn_graphs.hpp"
#include "fn_moe_dump.hpp"
#include "fn_ablate.hpp"
#include "gguf.hpp"
#include <map>
#include <mutex>
#include <thread>
#include <tuple>
#include "hot_cold_policy.hpp"
#include "host_expert_tier.hpp"
#include "core/device_caps.hpp"
#include "core/tp_comm.hpp"
#include "expert_parallel.hpp"
#include "experts/moe_kernels.cuh"
#include "formats/weight/nvfp4_mma_experts.cuh"

namespace {
tqllm::flashnext::DecodeGraphs g_decode_graphs;  // fn_graphs.hpp
struct GraphCaptureFallback : std::runtime_error { using std::runtime_error::runtime_error; };
tqllm::flashnext::ExpertFmtCaps expert_caps(const tqllm::Mat & mm) {
    tqllm::flashnext::ExpertFmtCaps caps{};
    caps.u4h_id = mm.fmt->u4h_id();
    caps.is_gsq_q2 = std::string(mm.fmt->name()) == "GSQ_Q2_0";
    caps.has_matvec = mm.fmt->has_expert_matvec();
    caps.has_dedup = mm.fmt->has_expert_dedup();
    caps.has_matvec2 = mm.fmt->has_expert_matvec2();
    caps.has_matvec2_swiglu = mm.fmt->has_expert_matvec2_swiglu();
    caps.has_dedup2_swiglu = mm.fmt->has_expert_matvec_dedup2_swiglu();
    caps.has_split_swiglu = !tqllm::has_mma_m16n8();
    caps.has_matvec_rot = mm.fmt->has_expert_matvec_rot();
    return caps;
}
}
void release_decode_graphs(uint64_t owner) { g_decode_graphs.release(owner); }
bool is_decode_graphs_disabled(uint64_t owner) { return g_decode_graphs.is_disabled(owner); }
size_t decode_graph_instantiations() { return g_decode_graphs.instantiated(); }

// A step whose captured part fails (an operation not allowed in a capture: a weight uploaded on its first use, a handle
// created) runs again without a graph; nothing in an open capture has executed, so the host state the step changed
// (StepUndo: buffer swaps, lengths, first-use buffers) is restored and the plain run starts from the same state. Its layer
// key then takes two plain calls again before the next capture.
void DecodeModel::layer_forward(int layer, std::unique_ptr<Device<float>> & residual, int n, const float * ple_rows,
                   AttentionState * attn, MixedExpertCache & cache, const std::vector<Seg> * segs,
                   const PrefillSink * sink, const int * d_pos, int d_pos_max,
                   const int * d_par, const int * d_dep, int state_slot, int loop_pass) {
    const int sl = state_slot >= 0 ? state_slot : layer;
    tqllm::flashnext::StepUndo<std::unique_ptr<Device<float>>> undo;
    const size_t arena_used = g_arena ? g_arena->used : 0;
    auto save = [&](DecodeModel & m) {
        if (sl < int(m.rec.size())) {
            RecurrentState & r = m.rec[size_t(sl)];
            undo.swapped(r.history, r.history2); undo.swapped(r.state, r.state2); undo.value(r.last_n); undo.value(r.channels);
        }
        if (sl < int(m.att.size())) undo.value(m.att[size_t(sl)].len); else undo.value(m.mtp_att.len);
        if (sl < int(m.ple_past.size())) { undo.first_use(m.ple_past[size_t(sl)]); undo.first_use(m.ple_old[size_t(sl)]); undo.first_use(m.ple_saved[size_t(sl)]); }
    };
    if (segs) for (const auto & sg : *segs) save(*sg.m); else save(*this);
    if (attn) undo.value(attn->len);
    try { layer_forward_step(layer, residual, n, ple_rows, attn, cache, segs, sink, false, d_pos, d_pos_max, nullptr, nullptr, d_par, d_dep, state_slot, loop_pass); }
    catch (const std::exception & e) {
        const bool is_fallback = dynamic_cast<const GraphCaptureFallback *>(&e) != nullptr;
        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
        const cudaError_t cq = cudaStreamIsCapturing(cudaStreamPerThread, &cs);
        const bool is_capturing = (cq == cudaSuccess && cs != cudaStreamCaptureStatusNone) ||
                                  cq == cudaErrorStreamCaptureInvalidated;
        if (!is_fallback && !is_capturing) throw;
        SideBranch::abort_capture();
        if (is_capturing) tqllm::abort_stream_capture(cudaStreamPerThread);
        (void) cudaGetLastError();
        SideBranch::release_aborted_frees();
        if (g_arena) g_arena->used = arena_used;
        if (is_fallback || std::strstr(e.what(), "out of memory")) g_decode_graphs.disable(graph_owner);
        static int logged = 0;
        if (logged++ < 4) std::fprintf(stderr, "tqllm: layer %d graph capture failed (%s); the step runs without a graph\n", layer, e.what());
        undo.restore();
        layer_forward_step(layer, residual, n, ple_rows, attn, cache, segs, sink, true, d_pos, d_pos_max, nullptr, nullptr, d_par, d_dep, state_slot, loop_pass);
    }
}

// the layer's hyper-connection path for a block of n rows: 2 row scales + FP16 image (mixers through FP16 weight copies,
// hc_row_scales_h), 1 row scales + BF16 image (BF16 mixers), 0 the plain normalized rows
// TQLLM_DEBUG=layer_dump:L:DIR: every stage buffer of trunk layer L (first uncaptured call), as raw f32 files in DIR, to diff one
// GPU against another stage by stage (12-05: V100 + Unsloth UD file, divergence after layer 0's FFN input)
// the dumped layer (-1: off), parsed once; every dump call checks it before any device work (a sync per call on every
// decode step cost the RTX 5060 Ti 15-20 % decode in 2.1.0)
static int layer_dump_layer(std::string * dir = nullptr) {
    static int want = -2; static std::string d;
    if (want == -2) {
        want = -1;
        if (const char * v = tqllm::debug_cstr("layer_dump")) { const std::string t(v); const auto c = t.find(':');
            if (c != std::string::npos) { want = std::atoi(t.substr(0, c).c_str()); d = t.substr(c + 1); } }
    }
    if (dir) *dir = d;
    return want;
}

static void layer_dump(int layer, const char * tag, const float * dev, size_t count) {
    static std::set<std::string> done;
    std::string dir;
    if (layer != layer_dump_layer(&dir) || !dev || !count || !done.insert(tag).second) return;
    std::vector<float> v(count); ck(cudaDeviceSynchronize()); ck(cudaMemcpy(v.data(), dev, count * 4, cudaMemcpyDeviceToHost));
    std::ofstream f(dir + "/" + tag + ".f32", std::ios::binary); f.write(reinterpret_cast<const char *>(v.data()), std::streamsize(count * 4));
}

static void layer_dump(int layer, const char * tag, const __nv_bfloat16 * dev, size_t count) {
    if (layer != layer_dump_layer() || !dev || !count) return;
    std::vector<__nv_bfloat16> v(count); ck(cudaDeviceSynchronize()); ck(cudaMemcpy(v.data(), dev, count * 2, cudaMemcpyDeviceToHost));
    Device<float> tmp(count); std::vector<float> f(count); for (size_t i = 0; i < count; ++i) f[i] = __bfloat162float(v[i]);
    tmp.put(f); layer_dump(layer, tag, tmp.p, count);
}
int DecodeModel::hc_path(const std::string & prefix, int n) const {
    bool copies = true;
    for (const char * w : {"hc_attn_down.weight", "hc_ffn_down.weight", "hc_attn_up.weight", "hc_ffn_up.weight", "hc_attn_inject.weight", "hc_ffn_inject.weight"})
        copies = copies && cp.half_copy_ok(prefix + w);
    const bool gpu_proj = cp.resident && !cp.cpu_q8_projection && !exact_f32() && !bf16_act() &&
                          !Checkpoint::dense_int8_mode() && !cp.f32_q6_projection;
    if (cp.rt.block_seqs <= 1 && tqllm::hc_row_scales_h(n, copies, gpu_proj)) return 2;
    if (tqllm::hc_merged_rows(n, cp.rt.block_seqs, cp.mixer_in_file(prefix + "hc_attn_") && cp.mixer_in_file(prefix + "hc_ffn_")) &&
        gpu_proj && cp.has_tensor(prefix + "hc_attn_down_inject.weight") && cp.has_tensor(prefix + "hc_ffn_down_inject.weight") &&
        cp.takes_half_input(prefix + "hc_attn_down_inject.weight") && cp.takes_half_input(prefix + "hc_ffn_down_inject.weight") &&
        cp.takes_half_input(prefix + "hc_attn_up.weight") && cp.takes_half_input(prefix + "hc_ffn_up.weight")) return 3;
    return (cp.rt.block_seqs <= 1 &&
            tqllm::hc_row_scales_only(n, cp.is_bf16(prefix + "hc_attn_down.weight") && cp.is_bf16(prefix + "hc_ffn_down.weight"),
                                      cp.is_bf16(prefix + "hc_attn_inject.weight") && cp.is_bf16(prefix + "hc_ffn_inject.weight"))) ? 1 : 0;
}
// the layer-major prefill keeps its wide rows in BF16 when every trunk layer's sub-chunks take the FP16 row-scale path
// (the kernels of that path read and write BF16 rows; fp32 math in registers)
bool DecodeModel::prefill_wide_bf16(int sub) const {
    for (int l = 0; l < c.layers; ++l) if (hc_path("blk." + std::to_string(l) + ".", sub) != 2) return false;
    return true;
}
void DecodeModel::layer_forward_step(int layer, std::unique_ptr<Device<float>> & residual, int n, const float * ple_rows,
                   AttentionState * attn, MixedExpertCache & cache, const std::vector<Seg> * segs,
                   const PrefillSink * sink, bool plain, const int * d_pos, int d_pos_max, float * out_res,
                   tqllm_cuda::QsaBatchScratch * qsa_batch_in, const int * d_par, const int * d_dep,
                   int state_slot, int loop_pass) {
    const SideBranchScope branch_scope;
    const int sl = state_slot >= 0 ? state_slot : layer;
    (void) loop_pass;
    const std::string prefix = "blk." + std::to_string(layer) + ".";
    // The part of a decode / verify step before the routing readback (PLE, norms, mixer, attention or GDN core, routers,
    // top-k) is captured into a CUDA graph each step, updated in place and launched (layer_graphs: unified memory and PCIe
    // cards before Blackwell; text identical either way); with every expert resident the whole layer, for one or several sequences.
    static const bool graph_on = [] { int dev = 0, on = 0; cudaGetDevice(&dev);
        const bool unified = cudaDeviceGetAttribute(&on, cudaDevAttrPageableMemoryAccessUsesHostPageTables, dev) == cudaSuccess && on;
        return tqllm::flashnext::arch_defaults(tqllm::device_caps(dev).cc, false, unified).layer_graphs; }();  // decode_rules.hpp
    const bool use_layer_graphs = !tqllm::flashnext::eager_graph_debug() &&
                                  (graph_on || tqllm::flashnext::graph_test_hooks().force_layer_graphs);
    // Every step updates all kernel parameters (weights included), so layers of one kind share an exec, keyed by its
    // topology: the node count changes with the position in attention layers and with the draft in the MTP layer.
    // One exec per layer and variant (~11 x 49) held ~1.3 GB the expert banks had taken (out of memory on a 3090).
    // A decode call into a bank that holds every expert (GB10: all resident) builds its slot and dedup maps on the device
    // from the routed ids: no readback, no host map build, and the layer's graph runs to the end of the layer (same
    // kernels and maps as the split path with every assignment a hit: test-dedup-maps).
    constexpr int full_gemm_min = 64;
    constexpr int fp16_grouped_min = 9999;
    auto wants_grouped = [&](const Mat & mg, const Mat & mu, const Mat & md) {
        const int col_align = tqllm_cuda::is_tiled_experts() ? 128 : 64;
        return n >= full_gemm_min && mg.fmt->u4h_id() == 16 && mu.fmt->u4h_id() == 16 && md.fmt->u4h_id() == 16 &&
               tqllm::has_mma_m16n8() && (c.expert_ff % 128) == 0 && (h % 128) == 0 &&
               (h % col_align) == 0 && (c.expert_ff % col_align) == 0 && tqllm_cuda::nvfp4_mma_available();
    };
    auto wants_fp16_grouped = [&](const Mat & mg, const Mat & mu, const Mat & md) {
        const int col_align = tqllm_cuda::is_tiled_experts() ? 128 : 64;
        return n >= fp16_grouped_min && mg.fmt->u4h_id() == 16 && mu.fmt->u4h_id() == 16 && md.fmt->u4h_id() == 16 &&
               tqllm::has_mma_m16n8() && (c.expert_ff % col_align) == 0 && (h % col_align) == 0 &&
               (c.expert_ff % 16) == 0 && (h % 16) == 0;
    };
    const int * full_slots = nullptr;
    if (!sink && !cp.rt.hot_map && cache.slots(layer) >= c.experts && (spec || n == 1 || (!cp.run.exact && n <= 128))) {
        struct Table { std::vector<int> host; std::unique_ptr<Device<int>> dev; };
        static std::map<std::pair<const MixedExpertCache *, int>, Table> tables;
        static std::vector<int> slot_of;
        if (cache.full_bank(layer, slot_of)) {
            const Mat mg = cache.bank_mat(layer, 0), mu = cache.bank_mat(layer, 1), md = cache.bank_mat(layer, 2);
            const bool need_dedup = n > 1 && n <= tqllm::flashnext::graph_rows_max(c.topk) &&
                                    !wants_grouped(mg, mu, md) && !wants_fp16_grouped(mg, mu, md) &&
                                    (mg.fmt->has_expert_dedup() || mu.fmt->has_expert_dedup() || md.fmt->has_expert_dedup());
            if (tqllm::flashnext::device_maps(n, c.topk, cache.slots(layer), c.experts, spec, need_dedup, !cp.run.exact) &&
                mg.fmt->has_expert_matvec() && mu.fmt->has_expert_matvec() && md.fmt->has_expert_matvec()) {
                auto & t = tables[{&cache, layer}];
                if (t.host != slot_of) { PersistentAlloc keep; t.dev = std::make_unique<Device<int>>(slot_of.size()); t.dev->put(slot_of); t.host = slot_of; }
                full_slots = t.dev->p;
                static bool said = false;
                if (!said) { said = true; std::fprintf(stderr, "tqllm: every expert resident: slot and dedup maps built on the device\n"); }
            }
        }
    }
    // --split experts, rank 0: each forward is offered to rank 1 at layer 0 (a busy rank 1 declines); a rank 1 that went
    // away (or a forward left open) turns expert parallelism off. The local branch below computes every expert (all
    // resident), so the output stays the same either way.
    tqllm::ExpertParallel * const ep = cp.run.experts && cp.run.experts->rank() == 0 && layer < c.layers ? cp.run.experts.get() : nullptr;
    const bool ep_on = ep && ep->before_layer(layer, n, full_slots != nullptr) == tqllm::EpCall::Exchange;
    // (with --dense-min at or below 64 rows such a block runs the dense GEMMs, which stay on the calling stream)
    const bool side = n <= 64 && !tqllm::flashnext::dense_pool_for(1, cp.run.tune.dense_min, n) &&
                      tqllm::flashnext::side_branches(full_slots != nullptr, segs != nullptr, sink != nullptr, ep_on);
    SideBranch * const branch = side ? &SideBranch::get() : nullptr;  // made before a capture starts
    bool capturing = false;
    // several sequences (segs) only when the maps are built on the device: their split path waits on the routed ids per layer
    // up to 8 rows; with the maps on the device (no host wait in the layer) every verify batch the device maps take
    // (graph_rows_max); each row count keeps its own graphs
    const bool graph_path = !d_pos && use_layer_graphs && spec && layer > 0 && (!segs || full_slots) && !sink && n <= tqllm::flashnext::layer_graph_rows(full_slots, c.topk) && g_arena && !g_persistent;
    static const bool dbg_paths = tqllm::debug_on("graphs");
    if (dbg_paths && layer == 0 && !sink) {  // TQLLM_DEBUG=graphs: the path of each decode / verify row count, once
        static std::set<std::tuple<int, bool, bool>> seen;
        if (seen.insert({n, full_slots != nullptr, graph_path}).second)
            std::fprintf(stderr, "tqllm: decode rows %d: %s maps, %s\n", n, full_slots ? "device" : "host", graph_path ? "layer graphs" : "eager");
    }
    if (graph_path && cp.has_tensor(prefix + "indexer.k_proj.weight")) {
        // QSA selection scratch (shared by every layer): prefill frees it, and the first step past the top-k budget used to
        // build it inside the capture (a device sync there ends the capture: the layer ran without a graph). Sized here instead.
        auto & batch = cp.rt.qsa_batch;
        const int rows = std::max(n, 16);
        if (!batch || batch->max_queries < rows) {
            batch.reset(); ck(cudaDeviceSynchronize()); ck(tqllm::trim_device_pool());
            batch = std::make_unique<tqllm_cuda::QsaBatchScratch>(rows, cp.rt.kv_capacity, 4, 2048);  // ratio / top_k as in attention_core
        }
    }
    if (graph_path) {
        if (g_decode_graphs.capture(graph_owner, layer, n, plain, tqllm::has_mma_m16n8() ? 2 : 1)) {
            const cudaError_t be = cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal);
            if (be == cudaSuccess) capturing = true;
            else {
                cudaGetLastError();
                if (be == cudaErrorMemoryAllocation) g_decode_graphs.disable(graph_owner);
                ++cp.rt.trace_plain;
            }
        } else ++cp.rt.trace_plain;
    }
    const bool trunk = layer < c.layers, attention = !trunk || c.compress_ratios[layer];
    Device<float> norm(size_t(width) * n), mixed(size_t(h) * n), inject(size_t(c.hc) * n), block(size_t(h) * n), combined(size_t(width) * n);
    // layer-major prefill with BF16 wide rows (sink->wide_b): the row-scale path reads and writes them directly; a PLE layer or
    // a short sub-chunk on another path works on an fp32 copy of its rows and packs its combined rows back
    __nv_bfloat16 * wb = sink && sink->wide_b ? sink->wide_b + size_t(sink->off) * width : nullptr;
    const int hp = hc_path(prefix, n);
    const bool ple_layer = trunk && ple_rows && std::find(c.ple_layers.begin(), c.ple_layers.end(), layer) != c.ple_layers.end();
    if (wb && (ple_layer || hp != 2)) { residual = std::make_unique<Device<float>>(size_t(width) * n); tqllm_cuda::wide_unpack(wb, residual->p, int64_t(width) * n, nullptr); }
    const __nv_bfloat16 * res_b = wb && !ple_layer && hp == 2 ? wb : nullptr;
    if (ple_layer) {
        // half the wide rows it had (seven of its own; 2,169 tokens: 918 MB of scratch, 722 now): norm and combined are not
        // written before this block ends, and gated / pn / conv go into the rows of key / kn / qn, each read for the last time
        const size_t wide = size_t(width) * n;
        const bool own_rows = wb != nullptr;  // an fp32 copy made above: the result goes back into it
        std::unique_ptr<Device<float>> out; if (!own_rows) out = std::make_unique<Device<float>>(wide);
        ArenaMark ple_scratch;
        Device<float> value(size_t(h) * n), gates(size_t(c.hc) * n);
        float * key = norm.p, * kn = combined.p, * gated = key, * pn = kn;
        {
            const Checkpoint::SharedInput shared_in(cp, ple_rows, size_t(n) * h);
            cp.project(prefix + "ple_key.weight", ple_rows, key, h, width, n);
            cp.project(prefix + "ple_value.weight", ple_rows, value.p, h, h, n);
        }
        Device<float> query(wide);
        float * qn = query.p, * conv = qn;
        tqllm_cuda::hc_norm(key, cp.dense_device(prefix + "ple_norm_key.weight"), kn, h, c.hc, n, float(cp.epsilon), nullptr);
        tqllm_cuda::hc_norm(residual->p, cp.dense_device(prefix + "ple_norm_query.weight"), qn, h, c.hc, n, float(cp.epsilon), nullptr);
        tqllm_cuda::ple_gate(kn, qn, gates.p, h, c.hc, n, nullptr);
        tqllm_cuda::ple_broadcast(value.p, gates.p, gated, h, c.hc, n, nullptr);
        const int hist = (c.ple_kernel - 1) * c.ple.ngram;
        tqllm_cuda::hc_norm(gated, cp.dense_device(prefix + "ple_norm_conv.weight"), pn, h, c.hc, n, float(cp.epsilon), nullptr);
        auto ple_state = [&](DecodeModel & m, int off, int nn) {  // the conv history is per sequence
            if (!m.ple_past[sl]) { PersistentAlloc keep; m.ple_past[sl] = std::make_unique<Device<float>>(size_t(hist) * width); ck_zero(*m.ple_past[sl]); }
            Device<float> next(m.ple_past[sl]->count);
            const size_t rows = size_t(nn) * width; const float * pseg = pn + size_t(off) * width;
            if (m.spec) {
                PersistentAlloc keep;
                if (!m.ple_old[sl]) m.ple_old[sl] = std::make_unique<Device<float>>(m.ple_past[sl]->count);
                if (!m.ple_saved[sl] || m.ple_saved[sl]->count < rows) m.ple_saved[sl] = std::make_unique<Device<float>>(rows);
                ck_copy_n(*m.ple_old[sl], m.ple_past[sl]->p, m.ple_past[sl]->count);
                ck_copy_n(*m.ple_saved[sl], pseg, rows);
            }
            if (d_par && !segs) {
                tqllm_cuda::ple_conv_tree(pseg, m.ple_past[sl]->p, cp.dense_device(prefix + "ple_conv1d.weight"), d_par,
                                          conv + size_t(off) * width, width, nn, c.ple_kernel, c.ple.ngram, nullptr);
            } else {
                tqllm_cuda::ple_conv(pseg, m.ple_past[sl]->p, cp.dense_device(prefix + "ple_conv1d.weight"), conv + size_t(off) * width, next.p,
                                     width, nn, c.ple_kernel, c.ple.ngram, nullptr);
                ck_copy(*m.ple_past[sl], next);
            }
        };
        const bool can_ple_multi = !d_par && segs && segs->size() > 1 && segs->size() <= size_t(tqllm_cuda::PleConvSeqs::kMax) &&
                                   (width & 3) == 0 && c.ple_kernel == 4 && c.ple.ngram == 1 &&
                                   std::all_of(segs->begin(), segs->end(), [](const Seg & sg) { return sg.m->spec; });
        if (can_ple_multi) {
            std::vector<tqllm_cuda::ScatterItem> ple_saves;
            ple_saves.reserve(segs->size() * 2);
            tqllm_cuda::PleConvSeqs pseqs;
            pseqs.count = int(segs->size());
            for (size_t i = 0; i < segs->size(); ++i) {
                const auto & sg = (*segs)[i]; DecodeModel & m = *sg.m;
                const size_t rows = size_t(sg.n) * width; const float * pseg = pn + size_t(sg.off) * width;
                {
                    PersistentAlloc keep;
                    if (!m.ple_past[sl]) { m.ple_past[sl] = std::make_unique<Device<float>>(size_t(hist) * width); ck_zero(*m.ple_past[sl]); }
                    if (!m.ple_old[sl]) m.ple_old[sl] = std::make_unique<Device<float>>(m.ple_past[sl]->count);
                    if (!m.ple_saved[sl] || m.ple_saved[sl]->count < rows) m.ple_saved[sl] = std::make_unique<Device<float>>(rows);
                }
                ple_saves.push_back({reinterpret_cast<const char *>(m.ple_past[sl]->p), reinterpret_cast<char *>(m.ple_old[sl]->p),
                                     static_cast<unsigned long long>(m.ple_past[sl]->count * sizeof(float))});
                ple_saves.push_back({reinterpret_cast<const char *>(pseg), reinterpret_cast<char *>(m.ple_saved[sl]->p),
                                     static_cast<unsigned long long>(rows * sizeof(float))});
                pseqs.off[i] = sg.off; pseqs.n[i] = sg.n;
                pseqs.hist[i] = m.ple_old[sl]->p; pseqs.next[i] = m.ple_past[sl]->p;
            }
            tqllm_cuda::scatter_copy(ple_saves.data(), int(ple_saves.size()), nullptr);
            tqllm_cuda::ple_conv_multi(pn, pseqs, cp.dense_device(prefix + "ple_conv1d.weight"), conv, width, c.ple_kernel, c.ple.ngram, nullptr);
        } else if (segs) for (const auto & sg : *segs) ple_state(*sg.m, sg.off, sg.n);
        else ple_state(*this, 0, n);
        tqllm_cuda::ple_apply(residual->p, gated, conv, own_rows ? residual->p : out->p, int(wide), nullptr); if (out) residual = std::move(out);
    if (!capturing) layer_dump(layer, "after_ple", residual->p, size_t(width) * n);
    }
    // the norms write their BF16 image for the mixer's BF16 projections (no f32 -> bf16 passes); prefill sub-chunks of more
    // than 64 tokens with a BF16 mixer keep no fp32 normalized rows at all (row scales only, the mix recomputes them; exact)
    auto normb = std::make_unique<Device<__nv_bfloat16>>(hp == 3 ? 1 : size_t(width) * n);
    const bool hc_rs = hp == 1, hc_rsh = hp == 2, hc_qdi = hp == 3;
    std::unique_ptr<Device<float>> rs; if (hc_rs || hc_rsh || hc_qdi) rs = std::make_unique<Device<float>>(size_t(c.hc) * n);
    __nv_bfloat16 * inj_img = nullptr;  // BF16 inject weights read the FP16 image through their FP16 copy (mix_device_h)
    uint8_t * attn_x8 = nullptr, * attn_sx = nullptr, * ffn_x8 = nullptr, * ffn_sx = nullptr;
    const bool pq_attn = hc_rsh && !inj_img && n > 64 && (h & 127) == 0 && h <= 4096 &&
                         cp.prepare_mxfp8_hc_x(prefix + "hc_attn_down.weight", prefix + "hc_attn_inject.weight",
                                               width, c.hc_low_rank, c.hc, n, &attn_x8, &attn_sx);
    const bool pq_ffn = hc_rsh && !inj_img && n > 64 && (h & 127) == 0 && h <= 4096 &&
                        cp.prepare_mxfp8_hc_x(prefix + "hc_ffn_down.weight", prefix + "hc_ffn_inject.weight",
                                              width, c.hc_low_rank, c.hc, n, &ffn_x8, &ffn_sx);
    std::unique_ptr<Device<__half>> normh;
    // two-tensor quantised mixers of a decode block: the norm writes the FP16 image their joined projection reads
    const bool plain_hc = !hc_rs && !hc_rsh && !hc_qdi;
    const bool join_attn = plain_hc && cp.joins_exact(prefix + "hc_attn_", n), join_ffn = plain_hc && cp.joins_exact(prefix + "hc_ffn_", n);
    if ((hc_rsh && (!pq_attn || !pq_ffn)) || hc_qdi || join_attn || join_ffn) normh = std::make_unique<Device<__half>>(size_t(width) * n);
    __half * attn_normh = pq_attn ? nullptr : (normh ? normh->p : nullptr);
    const float * attn_gamma = cp.dense_device(prefix + "hc_attn_norm.weight");
    if (hc_rs) tqllm_cuda::hc_norm_rs_bf16(residual->p, attn_gamma, rs->p, normb->p, h, c.hc, n, float(cp.epsilon), nullptr);
    else if (hc_rsh && res_b) tqllm_cuda::hc_norm_rs_h(res_b, attn_gamma, rs->p, attn_normh, h, c.hc, n, float(cp.epsilon), nullptr, inj_img, attn_x8, attn_sx);
    else if (hc_rsh || hc_qdi) tqllm_cuda::hc_norm_rs_h(residual->p, attn_gamma, rs->p, attn_normh, h, c.hc, n, float(cp.epsilon), nullptr, inj_img, attn_x8, attn_sx);
    else tqllm_cuda::hc_norm_bf16(residual->p, attn_gamma, norm.p, join_attn ? nullptr : normb->p, h, c.hc, n, float(cp.epsilon), nullptr, join_attn ? normh->p : nullptr);
    // the attention / GDN projections read the mixer's FP16 image of its output (the conversion they did gives the same rows)
    // (and its BF16 image for the BF16 GDN alpha / beta and indexer k / q projections)
    std::unique_ptr<Device<__half>> mixh; std::unique_ptr<Device<__nv_bfloat16>> mixb;
    if (hc_rsh && !segs && n > 64) { mixh = std::make_unique<Device<__half>>(size_t(n) * h); mixb = std::make_unique<Device<__nv_bfloat16>>(size_t(n) * h); }
    // decode blocks on the plain path: the fused up + mix launch writes the FP16 image of the mixed rows, which the attention /
    // GDN projections (attn_h) and the experts and the shared expert (ffn_h_img) read instead of converting them
    std::unique_ptr<Device<__half>> mix_img[2];
    if (!hc_rs && !hc_rsh && (n <= 8 || hc_qdi || join_attn || join_ffn)) for (auto & m : mix_img) m = std::make_unique<Device<__half>>(size_t(n) * h);
    const __half * attn_h = nullptr;
    const bool need_cap_attn = cap_next_attn_mix && cap_layers && cap_out && layer > 0 &&
                               std::find(cap_layers->begin(), cap_layers->end(), layer - 1) != cap_layers->end();
    auto has_a8 = [&](const char * suf) { return cp.has_a8(prefix + suf); };
    const bool attn_a8 =
        has_a8("attn_qkv.weight") || has_a8("attn_gate.weight") || has_a8("ssm_alpha.weight") || has_a8("ssm_beta.weight") ||
        has_a8("attn_q.weight") || has_a8("attn_k.weight") || has_a8("attn_v.weight") ||
        has_a8("indexer.k_proj.weight") || has_a8("indexer.q_proj.weight");
    const bool skip_attn_f32 = !attn_a8 && hc_rsh && sink && !segs && n > 64 && !capturing && !need_cap_attn &&
                               layer_dump_layer() < 0 && !tqllm::debug_cstr("dump_gdn") &&
                               !tqllm::debug_cstr("dump_attn") && mixh && mixb &&
                               tqllm::flashnext::dense_pool_for(1, cp.run.tune.dense_min, n);
    if (hc_rsh)
        mix_device_h(cp, prefix + "hc_attn_", attn_normh, inj_img, n, skip_attn_f32 ? nullptr : mixed.p, inject.p,
                     res_b ? nullptr : residual->p, rs->p, attn_gamma,
                     mixh ? mixh->p : nullptr, mixb ? mixb->p : nullptr, res_b);
    else if (hc_qdi) { mix_device_qdi(cp, prefix + "hc_attn_", normh->p, n, mixed.p, inject.p, residual->p, rs->p, attn_gamma, mix_img[0]->p); attn_h = mix_img[0]->p; }
    else if (mix_device(cp, prefix + "hc_attn_", norm.p, n, mixed.p, inject.p, join_attn ? nullptr : normb->p,
                        hc_rs ? residual->p : nullptr, hc_rs ? rs->p : nullptr, hc_rs ? attn_gamma : nullptr, branch,
                        mix_img[0] ? mix_img[0]->p : nullptr, join_attn ? normh->p : nullptr)) attn_h = mix_img[0]->p;
    if (mixh) attn_h = mixh->p;
    if (cap_next_attn_mix && cap_layers && cap_out && layer > 0) {
        const size_t row_off = sink ? size_t(sink->off) : 0;
        const size_t skip = size_t(std::max(0, cap_skip));
        if (row_off + size_t(n) > skip) {
            const size_t lo = skip > row_off ? skip - row_off : 0;
            const size_t dst_row = row_off + lo - skip;
            const int take = n - int(lo);
            for (size_t i = 0; i < cap_layers->size(); ++i)
                if ((*cap_layers)[i] == layer - 1)
                    tqllm_cuda::hc_mean_bf16(mixed.p + lo * size_t(h), take, 1, h,
                                             cap_out + dst_row * size_t(cap_stride) + i * size_t(h), cap_stride, nullptr);
        }
    }
    if (segs) {  // row-wise projections once for every sequence of the batch
        // row-wise projections once for all sequences; only the stateful middle (conv + recurrence, KV + attention) per sequence
        const std::string pf = "blk." + std::to_string(layer) + ".";
        if (attention) {
            const int heads = cp.attention_heads, kvh = cp.attention_kvheads, ad = cp.attention_dim;
            Device<float> qgB(size_t(n) * heads * ad * 2), kB(size_t(n) * kvh * ad), vB(kB.count), aoB(size_t(n) * heads * ad);
            {
                const Checkpoint::SharedInput shared_in(cp, mixed.p, size_t(n) * h, const_cast<__half *>(attn_h));
                cp.project(pf + "attn_q.weight", mixed.p, qgB.p, h, heads * ad * 2, n);
                if (!cp.project_k6h_pair(pf + "attn_k.weight", pf + "attn_v.weight", mixed.p, kB.p, vB.p, h, kvh * ad, kvh * ad, n) &&
                    !cp.project_u4h_pair(pf + "attn_k.weight", pf + "attn_v.weight", mixed.p, kB.p, vB.p, h, kvh * ad, kvh * ad, n)) {
                    cp.project(pf + "attn_k.weight", mixed.p, kB.p, h, kvh * ad, n);
                    cp.project(pf + "attn_v.weight", mixed.p, vB.p, h, kvh * ad, n);
                }
            }
            std::vector<AttnSeg> as;
            for (const auto & sg : *segs) as.push_back({trunk ? &sg.m->att[sl] : &sg.m->mtp_att, sg.off, sg.n, sg.pos_bucket ? sg.pos_bucket : d_pos_max});
            if (!attention_multi(cp, mixed.p, as, n, layer, AttnPre{qgB.p, kB.p, vB.p}, aoB.p, d_pos, sl))
                for (size_t si = 0; si < segs->size(); ++si) {
                    const auto & sg = (*segs)[si];
                    const AttnPre pre{qgB.p + size_t(sg.off) * heads * ad * 2, kB.p + size_t(sg.off) * kvh * ad, vB.p + size_t(sg.off) * kvh * ad};
                    attention_core(cp, mixed.p + size_t(sg.off) * h, nullptr, sg.n, layer, nullptr, trunk ? &sg.m->att[sl] : &sg.m->mtp_att,
                                   &pre, aoB.p + size_t(sg.off) * heads * ad, nullptr, nullptr, d_pos ? d_pos + si : nullptr,
                                   sg.pos_bucket ? sg.pos_bucket : d_pos_max, qsa_batch_in, nullptr, nullptr, sl);
                }
            uint8_t * ax8 = nullptr, * asx = nullptr;
            if (cp.batch_fp8_active(n) && (ad % 128) == 0 && ((heads * ad) % 128) == 0 &&
                cp.prepare_mxfp8_pre_x(pf + "attn_output.weight", heads * ad, h, n, &ax8, &asx)) {
                tqllm_cuda::fn_attention_gate_h(aoB.p, qgB.p, nullptr, heads, ad, n, nullptr, ax8, asx);
                cp.project(pf + "attn_output.weight", nullptr, block.p, heads * ad, h, n, nullptr, true);
            } else {
                const bool oh = decode_half_input(cp, pf + "attn_output.weight", n, nullptr);
                Device<__half> aoH(oh ? aoB.count : 1);
                tqllm_cuda::fn_attention_gate(aoB.p, qgB.p, heads, ad, n, nullptr, oh ? aoH.p : nullptr);
                { std::optional<Checkpoint::SharedInput> shared; if (oh) shared.emplace(cp, aoB.p, aoB.count, aoH.p);
                  cp.project(pf + "attn_output.weight", aoB.p, block.p, heads * ad, h, n); }
            }
        } else {
            const int kh = cp.key_heads, vh = cp.value_heads, sd = cp.state_dim, channels = (2 * kh + vh) * sd;
            Device<float> qkvB(size_t(n) * channels), zB(size_t(n) * vh * sd), aB(size_t(n) * vh), bB(aB.count), roB(zB.count), gB(zB.count);
            {
                const Checkpoint::SharedInput shared_in(cp, mixed.p, size_t(n) * h, const_cast<__half *>(attn_h));
                const FnSharedA8 shared_a8(cp, pf, "attn_qkv.weight", "attn_gate.weight", mixed.p, n);
                if (!cp.project_k6h_pair(pf + "attn_qkv.weight", pf + "attn_gate.weight", mixed.p, qkvB.p, zB.p, h, channels, vh * sd, n) &&
                    !cp.project_u4h_pair(pf + "attn_qkv.weight", pf + "attn_gate.weight", mixed.p, qkvB.p, zB.p, h, channels, vh * sd, n)) {
                    cp.project(pf + "attn_qkv.weight", mixed.p, qkvB.p, h, channels, n);
                    cp.project(pf + "attn_gate.weight", mixed.p, zB.p, h, vh * sd, n);
                }
                project_alpha_beta(cp, pf, mixed.p, aB.p, bB.p, h, vh, n);
            }
            // decode blocks (each under the chunked kernel's 64 rows): the recurrence of every sequence in one launch
            bool one = segs->size() > 1 && segs->size() <= size_t(tqllm_cuda::GdnSeqs::kMax);
            bool all_small = gdn_fused_enabled() && sd == 128 && (vh % kh == 0);
            for (const auto & sg : *segs) {
                one = one && sg.n < 64;
                all_small = all_small && sg.n >= 1 && sg.n <= 16;
            }
            const bool fused_multi = one && all_small;
            std::unique_ptr<Device<float>> convB;
            tqllm_cuda::GdnSeqs seqs; tqllm_cuda::GdnFusedSeqs fseqs; tqllm_cuda::PleConvSeqs cseqs; std::vector<tqllm_cuda::ScatterItem> saves;
            const bool conv_multi = one && !fused_multi && (channels & 3) == 0 && cp.conv_kernel == 4;
            if (one && !fused_multi) convB = std::make_unique<Device<float>>(qkvB.count);
            for (const auto & sg : *segs) {
                GdnPre pre{qkvB.p + size_t(sg.off) * channels, zB.p + size_t(sg.off) * vh * sd, aB.p + size_t(sg.off) * vh, bB.p + size_t(sg.off) * vh};
                if (fused_multi) { pre.off = sg.off; pre.fused_defer = &fseqs; pre.copies = &saves; }
                else if (one) { pre.conv = convB->p + size_t(sg.off) * channels; pre.off = sg.off; pre.defer = &seqs;
                                if (conv_multi) pre.conv_defer = &cseqs; pre.copies = &saves; }
                recurrent_core(cp, nullptr, nullptr, sg.n, layer, nullptr, &sg.m->rec[sl], &pre, roB.p + size_t(sg.off) * vh * sd);
            }
            if (conv_multi && cseqs.count > 0)
                tqllm_cuda::ple_conv_multi(qkvB.p, cseqs, cp.dense_device(pf + "ssm_conv1d.weight"), convB->p, channels, 4, 1, nullptr);
            if (!saves.empty()) tqllm_cuda::scatter_copy(saves.data(), int(saves.size()), nullptr);  // the batch's rollback saves, one launch
            if (fused_multi) tqllm_cuda::fn_gdn_fused_multi(qkvB.p, cp.dense_device(pf + "ssm_conv1d.weight"), aB.p, bB.p,
                                                            cp.dense_device(pf + "ssm_a"), cp.dense_device(pf + "ssm_dt.bias"),
                                                            fseqs, roB.p, kh, vh, sd, float(cp.epsilon), nullptr, cp.gdn_grouped_heads);
            else if (one) tqllm_cuda::fn_gdn_multi(convB->p, aB.p, bB.p, cp.dense_device(pf + "ssm_a"), cp.dense_device(pf + "ssm_dt.bias"), seqs,
                                                    roB.p, kh, vh, sd, float(cp.epsilon), nullptr, cp.gdn_grouped_heads);
            uint8_t * gx8 = nullptr, * gsx = nullptr;
            if (cp.batch_fp8_active(n) && sd == 128 && ((vh * sd) % 128) == 0 &&
                cp.prepare_mxfp8_pre_x(pf + "ssm_out.weight", vh * sd, h, n, &gx8, &gsx)) {
                tqllm_cuda::fn_gated_rms_h(roB.p, zB.p, cp.dense_device(pf + "ssm_norm.weight"), nullptr, vh, sd, n, float(cp.epsilon), nullptr, gx8, gsx);
                cp.project(pf + "ssm_out.weight", nullptr, block.p, vh * sd, h, n, nullptr, true);
            } else {
                const bool gh = decode_half_input(cp, pf + "ssm_out.weight", n, nullptr);
                Device<__half> gH(gh ? gB.count : 1);
                tqllm_cuda::fn_gated_rms(roB.p, zB.p, cp.dense_device(pf + "ssm_norm.weight"), gB.p, vh, sd, n, float(cp.epsilon), nullptr, gh ? gH.p : nullptr);
                { std::optional<Checkpoint::SharedInput> shared; if (gh) shared.emplace(cp, gB.p, gB.count, gH.p);
                  cp.project(pf + "ssm_out.weight", gB.p, block.p, vh * sd, h, n); }
            }
        }
    } else if (segs) {
        for (const auto & sg : *segs) {
            const size_t o = size_t(sg.off) * h;
            if (attention) attention_core(cp, mixed.p + o, block.p + o, sg.n, layer, nullptr, trunk ? &sg.m->att[sl] : &sg.m->mtp_att,
                                          nullptr, nullptr, nullptr, nullptr, nullptr, 0, nullptr, nullptr, nullptr, sl);
            else recurrent_core(cp, mixed.p + o, block.p + o, sg.n, layer, nullptr, &sg.m->rec[sl]);
        }
    } else {
        struct Side { explicit Side(bool v) { tl_side = v; } ~Side() { tl_side = false; } } on(side);  // the cores' branches
        if (attention) attention_core(cp, mixed.p, block.p, n, layer, nullptr, attn ? attn : &att[sl], nullptr, nullptr, attn_h, mixb ? mixb->p : nullptr, d_pos, d_pos_max, qsa_batch_in, d_par, d_dep, sl);
        else recurrent_core(cp, mixed.p, block.p, n, layer, nullptr, &rec[sl], nullptr, nullptr, attn_h, mixb ? mixb->p : nullptr, d_par, d_dep);
    if (!capturing) { layer_dump(layer, "attn_mixed", mixed.p, size_t(h) * n); layer_dump(layer, "attn_inject", inject.p, size_t(c.hc) * n);
                      layer_dump(layer, "block", block.p, size_t(h) * n); layer_dump(layer, "residual_in", residual->p, size_t(width) * n); }
    }
    // TQLLM_DEBUG=capture_throw:L: a capture of layer L fails after its mixer core changed the host state (test of the rerun)
    static const int throw_layer = tqllm::debug_cstr("capture_throw") ? std::atoi(tqllm::debug_cstr("capture_throw")) : -1;
    if (capturing && layer == throw_layer) throw std::runtime_error("TQLLM_DEBUG=capture_throw");
    const auto & ab = tqllm::flashnext::ablation();  // --ablate (fn_ablate.hpp); off: nothing below runs
    if (ab.attn(layer)) tqllm_cuda::fn_ablate_rows(block.p, ab.dir(layer), ab.wa[size_t(layer)], h, n, nullptr);  // the attention / GDN output
    // a prefill sub-chunk writes its combined rows straight into the layer's wide rows (combine is elementwise, so in place
    // over the residual view is safe)
    float * comb = sink && !wb ? sink->wide + size_t(sink->off) * width : combined.p;
    __nv_bfloat16 * comb_b = wb && hc_rsh ? wb : nullptr;  // in place over the BF16 rows (elementwise per row)
    __half * ffn_normh = pq_ffn ? nullptr : (normh ? normh->p : nullptr);
    if (hc_rs) tqllm_cuda::hc_combine_norm_rs_bf16(residual->p, block.p, inject.p, comb, cp.dense_device(prefix + "hc_ffn_norm.weight"), rs->p, normb->p, h, c.hc, n, float(cp.epsilon), nullptr);
    else if (hc_rsh && comb_b && res_b) tqllm_cuda::hc_combine_norm_rs_h(res_b, block.p, inject.p, comb_b, cp.dense_device(prefix + "hc_ffn_norm.weight"), rs->p, ffn_normh, h, c.hc, n, float(cp.epsilon), nullptr, inj_img, ffn_x8, ffn_sx);
    else if (hc_rsh && comb_b) tqllm_cuda::hc_combine_norm_rs_h(residual->p, block.p, inject.p, comb_b, cp.dense_device(prefix + "hc_ffn_norm.weight"), rs->p, ffn_normh, h, c.hc, n, float(cp.epsilon), nullptr, inj_img, ffn_x8, ffn_sx);
    else if (hc_rsh || hc_qdi) tqllm_cuda::hc_combine_norm_rs_h(residual->p, block.p, inject.p, comb, cp.dense_device(prefix + "hc_ffn_norm.weight"), rs->p, ffn_normh, h, c.hc, n, float(cp.epsilon), nullptr, inj_img, ffn_x8, ffn_sx);
    else {
        if (comb != residual->p) tqllm_cuda::hc_combine_norm_bf16(residual->p, block.p, inject.p, cp.dense_device(prefix + "hc_ffn_norm.weight"), comb, norm.p, join_ffn ? nullptr : normb->p, h, c.hc, n, float(cp.epsilon), nullptr, join_ffn ? normh->p : nullptr);
        else {
            tqllm_cuda::hc_combine(residual->p, block.p, inject.p, comb, h, c.hc, n, nullptr);
            tqllm_cuda::hc_norm_bf16(comb, cp.dense_device(prefix + "hc_ffn_norm.weight"), norm.p, join_ffn ? nullptr : normb->p, h, c.hc, n, float(cp.epsilon), nullptr, join_ffn ? normh->p : nullptr);
        }
    }
    // a prefill sub-chunk's FFN mixer writes the FP16 rows the experts and the shared expert read straight into the sink
    __half * ffn_h = hc_rsh && sink ? sink->xr + size_t(sink->off) * h : nullptr;
    // BF16 shared-expert gate / up (UD-Q8_K_XL) convert the F32 rows: they must be written
    const bool bf16_shexp = (cp.has_tensor(prefix + "ffn_gate_shexp.weight") && cp.is_bf16(prefix + "ffn_gate_shexp.weight")) ||
                            (cp.has_tensor(prefix + "ffn_up_shexp.weight") && cp.is_bf16(prefix + "ffn_up_shexp.weight"));
    const bool ffn_a8 = has_a8("ffn_gate_shexp.weight") || has_a8("ffn_up_shexp.weight") || has_a8("ffn_gate_inp.weight");
    const bool skip_ffn_f32 = ffn_h && (!sink || !sink->xr_f32) && !segs && n > 64 && !capturing && !(trunk && !capturing && tqllm::flashnext::moe_dump_wants(layer)) &&
                              layer_dump_layer() < 0 &&
                              cp.file(prefix + "ffn_gate_inp.weight").file().tensors.at(prefix + "ffn_gate_inp.weight").type != GGML_BF16 &&
                              cp.half_copy_ok(prefix + "ffn_gate_inp.weight") && cp.half_copy_ok(prefix + "ffn_gate_inp_shexp.weight") &&
                              !bf16_shexp && !ffn_a8 &&
                              tqllm::flashnext::dense_pool_for(1, cp.run.tune.dense_min, n);
    if (hc_rsh) mix_device_h(cp, prefix + "hc_ffn_", ffn_normh, inj_img, n, skip_ffn_f32 ? nullptr : mixed.p, inject.p, comb_b ? nullptr : comb, rs->p,
                             cp.dense_device(prefix + "hc_ffn_norm.weight"), ffn_h, nullptr, comb_b);
    __half * ffn_img = nullptr;  // the FP16 image of the FFN input (fused up + mix), for the experts and the shared expert
    if (hc_qdi) { mix_device_qdi(cp, prefix + "hc_ffn_", normh->p, n, mixed.p, inject.p, comb, rs->p, cp.dense_device(prefix + "hc_ffn_norm.weight"), mix_img[1]->p); ffn_img = mix_img[1]->p; }
    else if (!hc_rsh && mix_device(cp, prefix + "hc_ffn_", norm.p, n, mixed.p, inject.p, join_ffn ? nullptr : normb->p,
                              hc_rs ? comb : nullptr, hc_rs ? rs->p : nullptr, hc_rs ? cp.dense_device(prefix + "hc_ffn_norm.weight") : nullptr, branch,
                              mix_img[1] ? mix_img[1]->p : nullptr, join_ffn ? normh->p : nullptr)) ffn_img = mix_img[1]->p;
    if (!capturing) { layer_dump(layer, "comb", comb, size_t(width) * n); layer_dump(layer, "ffn_mixed", mixed.p, size_t(h) * n);
                      layer_dump(layer, "ffn_inject", inject.p, size_t(c.hc) * n); }
    Device<float> sg(size_t(n) * c.shared_ff), su(sg.count), sa(sg.count), sd(size_t(n) * h), fo(size_t(n) * h);
    auto shared_expert = [&](__half * have = nullptr, float * out = nullptr, cudaStream_t st = nullptr) {
        const Checkpoint::SharedInput shared_in(cp, mixed.p, size_t(n) * h, have);
        const Checkpoint::OnStream on(cp, st);
        const FnSharedA8 shared_a8_sh(cp, prefix, "ffn_gate_shexp.weight", "ffn_up_shexp.weight", mixed.p, n);
        const bool sh = decode_half_input(cp, prefix + "ffn_down_shexp.weight", n, nullptr);
        Device<__half> saH(sh ? sa.count : 1);
        if (!cp.project_i8h_swiglu(prefix + "ffn_gate_shexp.weight", prefix + "ffn_up_shexp.weight",
                                   mixed.p, sa.p, sh ? saH.p : nullptr, h, c.shared_ff, n) &&
            !cp.project_k6h_swiglu(prefix + "ffn_gate_shexp.weight", prefix + "ffn_up_shexp.weight",
                                   mixed.p, sa.p, sh ? saH.p : nullptr, h, c.shared_ff, n)) {
            cp.project(prefix + "ffn_gate_shexp.weight", mixed.p, sg.p, h, c.shared_ff, n);
            cp.project(prefix + "ffn_up_shexp.weight", mixed.p, su.p, h, c.shared_ff, n);
            tqllm_cuda::fn_swiglu_f32(sg.p, su.p, sa.p, int64_t(sg.count), st, sh ? saH.p : nullptr);
        }
        std::optional<Checkpoint::SharedInput> shared_down; if (sh) shared_down.emplace(cp, sa.p, sa.count, saH.p);
        cp.project(prefix + "ffn_down_shexp.weight", sa.p, out ? out : sd.p, c.shared_ff, h, n);
    };
    // one FP16 copy of the FFN input for the shared and the routed experts; with a side branch the shared expert runs
    // there beside the router, the top-k and the routed experts (joined before the combine)
    auto ffn_input_h = [&] {  // the FFN input's FP16 image: the mixer's when it wrote one, else a conversion (same values)
        if (ffn_img) return std::make_unique<Device<__half>>(Device<__half>::View{}, ffn_img, mixed.count);
        auto x = std::make_unique<Device<__half>>(mixed.count);
        tqllm_cuda::vis_f32_to_h(mixed.p, x->p, int64_t(mixed.count), nullptr);
        return x;
    };
    const auto full_slots_path = [&](const Mat & mg, const Mat & mu, const Mat & md) {
        return tqllm::flashnext::select_expert_path({
            tqllm::flashnext::ExpertDispatchMode::FullSlots,
            expert_caps(mg), expert_caps(mu), expert_caps(md),
            mg.fmt == mu.fmt, n, h, c.expert_ff,
            tqllm::flashnext::full_slots_dedup_allowed(wants_grouped(mg, mu, md), wants_fp16_grouped(mg, mu, md), n, c.topk), false
        });
    };
    std::unique_ptr<Device<__half>> xr_side, xr_rot;  // xr_rot: the routed experts' rotated input, made beside the router
    if (branch && full_slots) {
        xr_side = ffn_input_h();
        const Mat mg = cache.bank_mat(layer, 0), mu = cache.bank_mat(layer, 1), md = cache.bank_mat(layer, 2);
        const auto gate = !mg.fmt || !mu.fmt || !md.fmt || mg.fmt->has_expert_a8() ? tqllm::flashnext::GateUpKernel::Matvec : full_slots_path(mg, mu, md).gate;
        if (!(trunk && ep_on) && (gate == tqllm::flashnext::GateUpKernel::Dedup2Rot || gate == tqllm::flashnext::GateUpKernel::Matvec2Rot))
            xr_rot = std::make_unique<Device<__half>>(xr_side->count);  // before the fork: the branch writes it at once
        const cudaStream_t side_s = branch->fork();
        if (xr_rot) { mg.fmt->rot128_rows(xr_side->p, xr_rot->p, n, h, side_s); branch->mark(); }
        shared_expert(xr_side->p, nullptr, side_s);
    }
    Device<float> logits(size_t(n) * (c.experts + 1)), weights(size_t(n) * c.topk), shared_weights(n);
    Device<int> route_ids(2 * weights.count);  // the routed ids, then the next layer's predicted ids: one readback for both
    Device<int> routed(Device<int>::View{}, route_ids.p, weights.count);
    // cp.run.predict_n (4; 6 with adaptive drafts): next-layer prediction (prefetch) for verify blocks of up to N tokens; above 4 the routers
    // run unfused (placement only: the output does not change)
    const int predict_n = cp.run.predict_n;
    const bool predict = !full_slots && (!cp.rt.hot_map || bool(cp.cold_prefetch)) && prefetch_on && tqllm::flashnext::predicts(n, predict_n, cp.rt.block_seqs) && trunk && layer + 1 < c.layers;
    const std::string np = "blk." + std::to_string(layer + 1) + ".";
    std::unique_ptr<Device<float>> nl;
    if (predict) nl = std::make_unique<Device<float>>(size_t(n) * (c.experts + 1));
    // Both routers + shared gates in one segmented launch and both top-k in one launch (same per-row and per-token
    // arithmetic: test-gemv-seg, test-topk2; +2.7 % 3090 5-chat at --slots 168)
    auto is_bf16 = [&](const std::string & pre) { return cp.file(pre + "ffn_gate_inp.weight").file().tensors.at(pre + "ffn_gate_inp.weight").type == GGML_BF16; };
    auto is_f32_rt = [&](const std::string & pre) {
        return cp.file(pre + "ffn_gate_inp.weight").file().tensors.at(pre + "ffn_gate_inp.weight").type == GGML_F32 &&
               cp.file(pre + "ffn_gate_inp_shexp.weight").file().tensors.at(pre + "ffn_gate_inp_shexp.weight").type == GGML_F32;
    };
    const bool dump_route = trunk && !capturing && tqllm::flashnext::moe_dump_wants(layer);
    const int tail_r = trunk ? tqllm::flashnext::tail_skip_rank(cp.run.exact, bool(cp.run.split), c.topk) : 0;
    const bool fused_f32_rt = !predict && full_slots && !sink && !ep_on && n == 1 && c.experts <= 256 && c.topk <= 32 &&
                              !dump_route && !cp.rt.keep_mask && (h % 4 == 0) && is_f32_rt(prefix);
    std::unique_ptr<Device<int>> next_ids, fused_slots;
    bool topk_later = false;
    if (fused_f32_rt) {
        fused_slots = std::make_unique<Device<int>>(size_t(c.topk));
        tqllm_cuda::moe_route_topk_slots_f32(cp.dense_device(prefix + "ffn_gate_inp.weight"),
                                             cp.dense_device(prefix + "ffn_gate_inp_shexp.weight"),
                                             mixed.p, logits.p, full_slots, routed.p, fused_slots->p,
                                             weights.p, shared_weights.p, c.experts, h, c.topk, 1.f,
                                             tail_r, tqllm::flashnext::kTailSkipRenorm, nullptr);
    } else {
        constexpr bool f32_router = false;
        const bool fused = !f32_router && n <= 8 && c.experts <= 1024 && h >= 1024 && is_bf16(prefix) && (!predict || is_bf16(np));
        if (fused) {
            tqllm_cuda::GemvSegs g; int rows = 0;
            auto add = [&](const std::string & name, int r, float * y) {
                g.w[g.n] = cp.bf16_device(name); g.y[g.n] = y; g.ld[g.n] = c.experts + 1; g.start[g.n] = rows; rows += r; g.start[++g.n] = rows;
            };
            add(prefix + "ffn_gate_inp.weight", c.experts, logits.p); add(prefix + "ffn_gate_inp_shexp.weight", 1, logits.p + c.experts);
            if (predict) { add(np + "ffn_gate_inp.weight", c.experts, nl->p); add(np + "ffn_gate_inp_shexp.weight", 1, nl->p + c.experts); }
            tqllm_cuda::fn_gemv_bf16_segments(g, mixed.p, h, n, nullptr);
        } else {
            std::optional<Checkpoint::SharedInput> shared_rt;
            if (skip_ffn_f32) shared_rt.emplace(cp, mixed.p, size_t(n) * h, ffn_h);
            router(prefix, mixed.p, logits.p, n);
            if (predict) router(np, mixed.p, nl->p, n);
        }
        if (cp.rt.keep_mask && trunk) {  // TQLLM_DEBUG=keep_map: pruned experts never win the top-k
            tqllm_cuda::logits_mask(logits.p, cp.rt.keep_mask + size_t(layer) * c.experts, n, c.experts + 1, c.experts, nullptr);
            if (predict) tqllm_cuda::logits_mask(nl->p, cp.rt.keep_mask + size_t(layer + 1) * c.experts, n, c.experts + 1, c.experts, nullptr);
        }
        const bool fused_slots_path = full_slots && !sink && !ep_on && n == 1 && c.experts <= 1024 && !dump_route;
        topk_later = !predict && !fused_slots_path && full_slots && !ep_on && c.experts <= 256 && n * c.topk <= 1024 && !dump_route;
        if (predict) {
            Device<float> nw(size_t(n) * c.topk), nsw(n); next_ids = std::make_unique<Device<int>>(Device<int>::View{}, route_ids.p + weights.count, nw.count);
            if (fused) tqllm_cuda::moe_topk2(logits.p, routed.p, weights.p, shared_weights.p, nl->p, next_ids->p, nw.p, nsw.p, c.experts, c.topk, n, 1.f, nullptr);
            else {
                tqllm_cuda::moe_topk(logits.p, routed.p, weights.p, shared_weights.p, c.experts, c.topk, n, 1.f, nullptr);
                tqllm_cuda::moe_topk(nl->p, next_ids->p, nw.p, nsw.p, c.experts, c.topk, n, 1.f, nullptr);
            }
        } else if (fused_slots_path) {
            fused_slots = std::make_unique<Device<int>>(size_t(c.topk));
            tqllm_cuda::moe_topk_slots(logits.p, full_slots, routed.p, fused_slots->p, weights.p, shared_weights.p, c.experts, c.topk, n, 1.f,
                                       trunk ? tqllm::flashnext::tail_skip_rank(cp.run.exact, bool(cp.run.split), c.topk) : 0, tqllm::flashnext::kTailSkipRenorm, nullptr);
        } else if (!topk_later) tqllm_cuda::moe_topk(logits.p, routed.p, weights.p, shared_weights.p, c.experts, c.topk, n, 1.f, nullptr);
    }
    if (dump_route)  // TQLLM_DEBUG=moe_dump (fn_moe_dump.hpp)
        tqllm::flashnext::moe_dump_write(layer, n, h, c.topk, mixed.get(), routed.get(), weights.get(), shared_weights.get());
    auto end_capture = [&] {
        if (!capturing) return;
        capturing = false;
        cudaGraph_t cg = nullptr;
        const cudaError_t e = cudaStreamEndCapture(cudaStreamPerThread, &cg);
        if (e != cudaSuccess || !cg) {
            if (cg) cudaGraphDestroy(cg);
            cudaGetLastError();
            throw GraphCaptureFallback(std::string("CUDA graph: capture of layer ") + std::to_string(layer) + " failed: " + cudaGetErrorString(e));
        }
        const bool ple = trunk && ple_rows && std::find(c.ple_layers.begin(), c.ple_layers.end(), layer) != c.ple_layers.end();
        const int kind = !trunk ? -1 : (attention ? 2 * c.compress_ratios[layer] : 0) + ple;
        if (tqllm::flashnext::graph_test_hooks().fail_decode_graph_oom > 0) {
            --tqllm::flashnext::graph_test_hooks().fail_decode_graph_oom;
            ++g_decode_graphs.fail_instantiate_for_test;
        }
        if (!g_decode_graphs.try_launch(graph_owner, kind, n, cg, cudaStreamPerThread)) {
            throw GraphCaptureFallback("decode graphs: out of memory");
        }
        };
    if (!full_slots) end_capture();
    using clk = std::chrono::steady_clock; auto h0 = clk::now();
    auto ms = [](clk::time_point a, clk::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    if (sink) {
        const size_t o = size_t(sink->off);
        if (wb) { if (!comb_b) tqllm_cuda::wide_pack(comb, wb, int64_t(n) * width, nullptr); }
        else if (comb != sink->wide + o * width) ck(cudaMemcpyAsync(sink->wide + o * width, combined.p, size_t(n) * width * sizeof(float), cudaMemcpyDeviceToDevice, nullptr));
        ck(cudaMemcpyAsync(sink->inject + o * c.hc, inject.p, size_t(n) * c.hc * sizeof(float), cudaMemcpyDeviceToDevice, nullptr));
        if (!ffn_h) tqllm_cuda::vis_f32_to_h(mixed.p, sink->xr + o * h, int64_t(n) * h, nullptr);
        if (sink->xr_f32) ck(cudaMemcpyAsync(sink->xr_f32 + o * h, mixed.p, mixed.count * sizeof(float), cudaMemcpyDeviceToDevice, nullptr));
        ck(cudaMemcpyAsync(sink->routed + o * c.topk, routed.p, size_t(n) * c.topk * sizeof(int), cudaMemcpyDeviceToDevice, nullptr));
        ck(cudaMemcpyAsync(sink->weights + o * c.topk, weights.p, size_t(n) * c.topk * sizeof(float), cudaMemcpyDeviceToDevice, nullptr));
        ck(cudaMemcpyAsync(sink->shared_weights + o, shared_weights.p, size_t(n) * sizeof(float), cudaMemcpyDeviceToDevice, nullptr));
        shared_expert(sink->xr + o * h, sink->sd + o * h);  // the same FP16 rows (no second conversion)
        return;
    }
    const FnGateA8 gate_a8(cp.a8_gate_input(layer), mixed.p, n);
    // the routed experts' rows, the shared expert and the hyper-connection combine of this layer's output in one launch
    // (fn_moe_hc_combine_to: fn_moe_combine then hc_combine, the same values); the waves and --split paths keep the pair
    std::unique_ptr<Device<float>> updated;
    auto moe_out = [&](const __nv_bfloat16 * ed) {
        if (ab.ffn(layer)) { tqllm_cuda::fn_moe_combine(ed, weights.p, sd.p, shared_weights.p, fo.p, h, c.topk, n, nullptr); return; }  // the pair below
        updated = out_res ? std::make_unique<Device<float>>(Device<float>::View{}, out_res, size_t(width) * n)
                          : std::make_unique<Device<float>>(size_t(width) * n);
        if (!capturing) { layer_dump(layer, "routed_ed", ed, size_t(n) * c.topk * h); layer_dump(layer, "moe_weights", weights.p, size_t(n) * c.topk);
                          layer_dump(layer, "shared_w", shared_weights.p, size_t(n)); layer_dump(layer, "shared_out", sd.p, size_t(n) * h);
                          layer_dump(layer, "combined", combined.p, size_t(width) * n); }
        tqllm_cuda::fn_moe_hc_combine_to(ed, weights.p, sd.p, shared_weights.p, inject.p, combined.p, updated->p, h, c.topk, c.hc, n, nullptr);
        if (!capturing) layer_dump(layer, "updated", updated->p, size_t(width) * n);
    };
    // TQFN_PREFILL_WAVES (default on): a prefill chunk that routes to more experts than the cache holds runs its MoE in
    // waves of at most `slots` experts; each expert is loaded once per layer per chunk (not once per small chunk).
    std::vector<int> wave_ids;
    // prefill (spec off) always takes waves, decode verify (spec on) the split path when it fits: the two paths sum the
    // down projection in a different order (1 ulp in a few values), so a slot-dependent choice changed greedy text
    // with the slot count (F2: a 23-token prompt ran waves at 140 slots and split at 150 in layer 1)
    // F39 rule (decode_rules.hpp): a verify block takes the split path whenever its distinct experts fit
    constexpr bool old_rule = false;  // F39 rule: np > 1 text equals np 1
    const bool hot_trunk = trunk && cp.rt.hot_map != nullptr;
    // sure_slots first: it plans the bank of a layer without one, and slots(layer) below then is that bank's size
    if (tqllm::flashnext::reads_routes_for_waves(hot_trunk, full_slots != nullptr, n, c.topk, cache.sure_slots(layer), spec)) {  // incl. prompt chunks and wide MTP verify blocks
        wave_ids = routed.get();
        if (predict && hot_trunk && cp.cold_prefetch) cp.cold_prefetch(layer + 1, next_ids->get());
        if (hot_trunk) for (int id : wave_ids) if (id < 0 || id >= c.experts) {
            const auto ls = logits.get(); const auto xs = mixed.get(); size_t bad_l = 0, bad_x = 0;
            for (float v : ls) bad_l += !std::isfinite(v);
            for (float v : xs) bad_x += !std::isfinite(v);
            throw std::runtime_error("hot/cold invalid route: layer=" + std::to_string(layer) + " id=" + std::to_string(id) +
                    " nonfinite_logits=" + std::to_string(bad_l) + " nonfinite_input=" + std::to_string(bad_x));
        }
        // one wave when the unique experts fit, by number and, in slots of their own size, by size (a wide copy block may not):
        // the split path's miss accounting assumes small steps
        if (!hot_trunk && !tqllm::flashnext::layer_takes_waves(wave_ids, n, c.topk, cache.slots(layer), spec, old_rule) &&
            cache.fits_together(layer, wave_ids)) wave_ids.clear();
    }
    if (trunk) cp.rt.trace_min_slots = std::min(cp.rt.trace_min_slots, cache.slots(layer));
    if (!wave_ids.empty()) {
        ++cp.rt.trace_waves;
        const int A = n * c.topk; constexpr int DS = tqllm_cuda::kDedupStride, DC = tqllm_cuda::kDedupCols;
        std::vector<int> u(wave_ids); std::sort(u.begin(), u.end()); u.erase(std::unique(u.begin(), u.end()), u.end());
        Device<__half> xr(mixed.count); tqllm_cuda::vis_f32_to_h(mixed.p, xr.p, int64_t(mixed.count), nullptr);
        Device<__nv_bfloat16> eg(size_t(A) * c.expert_ff), eu(eg.count), ed(size_t(A) * h);
        Device<__half> ax(eg.count);
        bool shared_queued = false;
        // Each assignment is written by exactly one bank; weights and original router ids are untouched.
        for (int bank_index = 0; bank_index < (cp.rt.hot_map && trunk ? 2 : 1); ++bank_index) {
            // Keep independent shared-expert work on the GPU while the CPU prepares cold demand reads.
            if (cp.cold_overlap >= 2 && bank_index == 1) { shared_expert(xr.p); shared_queued = true; }
            MixedExpertCache & selected = bank_index ? *cp.rt.cold_cache : cache;
            std::vector<int> bank_ids;
            for (int id : u) if (!cp.rt.hot_map || !trunk || expert_is_hot(*cp.rt.hot_map, layer, c.experts, id) == (bank_index == 0)) bank_ids.push_back(id);
            const int W = selected.plan_slots(layer);
            // many tokens per expert (GB10 chunk 1024: ~20): grouped GEMM, weights read once per 64 tokens instead of
            // once per 4; few (3090 chunk 128: ~3) keep the dedup kernel; gemm_avg is the switch-over average.
            // Decided per layer from slot-independent counts, and only when every slot count runs waves (A > experts):
            // the GEMM rounds differently from the dedup kernel the split path uses, so a slot-dependent switch changed
            // greedy text with the slot count (a 23-token prompt: 230 rows, ~8 per expert).
            constexpr int gemm_avg = 8;  // waves use the grouped GEMM from 8 tokens per expert on average
            const bool wave_gemm = gemm_avg > 0 && A > c.experts && A >= gemm_avg * int(u.size());
            for (size_t w0 = 0, wn = 0; w0 < bank_ids.size(); w0 += wn) {
                wn = selected.fit_prefix(layer, bank_ids, w0, size_t(W));
                const std::vector<int> wave(bank_ids.begin() + long(w0), bank_ids.begin() + long(w0 + wn));
                if (bank_index) selected.set_miss_stream(miss_stream);
                const auto wslots = selected.prepare(layer, wave);
                if (selected.split()) selected.wait_misses();
                std::vector<int> slot_of(size_t(c.experts), -1);
                for (size_t i = 0; i < wave.size(); ++i) slot_of[size_t(wave[i])] = wslots[i];
                const auto m = selected.gate(), u2 = selected.up(), md_w = selected.down();
                if (m.fmt && m.fmt->has_expert_a8()) {
                    std::vector<int> mapped(A);
                    for (int a = 0; a < A; ++a) mapped[a] = slot_of[size_t(wave_ids[a])];
                    Device<int> slots(A); slots.put(mapped);
                    fn_moe_a8(m, u2, md_w, mixed.p, {slots.p, nullptr, nullptr, n, c.topk}, c.expert_ff, gate_a8.act,
                              ed.p, eg.p, eu.p, ax.p);
                    ck(cudaStreamSynchronize(nullptr));  // finish reading the wave before replacing its slots
                    continue;
                }
                std::vector<int> hm(size_t(2) * A * DS); int groups[2] = {0, 0};
                for (int part = 0; part < 2; ++part) {  // 0: gate/up (token input), 1: down (assignment input)
                    int * out = hm.data() + size_t(part) * A * DS; std::vector<int> open_at(size_t(W) + 1, -1); int g = 0;
                    for (int a = 0; a < A; ++a) {
                        const int sl = slot_of[size_t(wave_ids[size_t(a)])];
                        if (sl < 0) continue;
                        int & at = open_at[size_t(sl)];
                        if (at < 0 || out[at * DS + 1] == DC) { at = g++; out[at * DS] = sl; out[at * DS + 1] = 0; }
                        int * e = out + at * DS; const int col = e[1]++;
                        e[2 + col] = part ? a : a / c.topk; e[2 + DC + col] = a;
                    }
                    groups[part] = g;
                }
                Device<int> dmap(hm.size()); dmap.put(hm);
                // formats outside the u4h family (GSQ Q2_0: its grouped kernel stages a wave's tokens) take the grouped GEMM path
                std::vector<int> cnt(size_t(W), 0); int wcap = 1;
                for (int a = 0; a < A; ++a) { const int sl = slot_of[size_t(wave_ids[size_t(a)])]; if (sl >= 0) wcap = std::max(wcap, ++cnt[size_t(sl)]); }
                std::vector<int> grp(size_t(W) * wcap, 0), fill(size_t(W), 0);
                for (int a = 0; a < A; ++a) { const int sl = slot_of[size_t(wave_ids[size_t(a)])]; if (sl >= 0) grp[size_t(sl) * wcap + size_t(fill[size_t(sl)]++)] = a; }
                Device<int> dcnt(cnt.size()), dgrp(grp.size()); dcnt.put(cnt); dgrp.put(grp);
                const auto wp = tqllm::flashnext::select_expert_path({
                    tqllm::flashnext::ExpertDispatchMode::Waves,
                    expert_caps(m), expert_caps(u2), expert_caps(md_w),
                    m.fmt == u2.fmt, n, h, c.expert_ff, true, wave_gemm
                });
                auto proj = [&](const Mat & mm, tqllm::flashnext::GateUpKernel k, const __half * x, __nv_bfloat16 * y, int rows) {
                    if (k == tqllm::flashnext::GateUpKernel::Dedup) mm.fmt->expert_matvec_dedup(mm, x, y, rows, dmap.p, groups[0], nullptr);
                    else require(mm.fmt->expert_gemm(mm, x, y, rows, dcnt.p, dgrp.p, wcap, W, c.topk, false, nullptr),
                                 std::string("prefill waves: no grouped kernel for ") + mm.fmt->name());
                };
                if (!capturing && tqllm::debug_cstr("layer_dump") && layer == 0) { static int said = 0; if (said++ < 3)
                    std::fprintf(stderr, "tqllm: layer_dump: waves path: gate %s (u4h %d, %dx%d), down %s (u4h %d), wave_gemm %d, gemm_fmt %d, W %d, A %d, wcap %d, tiled %d\n",
                                 m.fmt->name(), m.fmt->u4h_id(), m.rows, m.cols, md_w.fmt->name(), md_w.fmt->u4h_id(),
                                 int(wave_gemm), int(expert_caps(m).has_u4h_gemm(m.cols)), W, A, wcap, int(cp.run.tile_experts)); }
                if (wp.gate == tqllm::flashnext::GateUpKernel::Dedup2) m.fmt->expert_matvec_dedup2(m, u2, xr.p, eg.p, eu.p, c.expert_ff, dmap.p, groups[0], nullptr);
                else { proj(m, wp.gate, xr.p, eg.p, c.expert_ff); proj(u2, wp.up, xr.p, eu.p, c.expert_ff); }
                tqllm_cuda::fn_swiglu_bf16_h(eg.p, eu.p, ax.p, int64_t(eg.count), nullptr);
                if (wp.down == tqllm::flashnext::DownKernel::Dedup)
                    md_w.fmt->expert_matvec_dedup(md_w, ax.p, ed.p, h, dmap.p + size_t(A) * DS, groups[1], nullptr);
                else
                    require(md_w.fmt->expert_gemm(md_w, ax.p, ed.p, h, dcnt.p, dgrp.p, wcap, W, c.topk, true, nullptr),
                            std::string("prefill waves: no grouped kernel for ") + md_w.fmt->name());
                // Same-bank waves still wait before reusing slots. The separate cold bank may prepare
                // its demand reads and DMA while the final hot wave remains in flight.
                if (!cp.cold_overlap || !cp.rt.hot_map || !trunk || bank_index != 0 || w0 + wn < bank_ids.size())
                    ck(cudaStreamSynchronize(nullptr));
        }
        }
        if (!shared_queued) shared_expert();
        if (!capturing) { layer_dump(layer, "w_ed", ed.p, ed.count); layer_dump(layer, "w_eg", eg.p, eg.count); layer_dump(layer, "w_eu", eu.p, eu.count);
                          layer_dump(layer, "w_sd", sd.p, sd.count); layer_dump(layer, "w_weights", weights.p, weights.count); layer_dump(layer, "w_shared_w", shared_weights.p, shared_weights.count); }
        tqllm_cuda::fn_moe_combine(ed.p, weights.p, sd.p, shared_weights.p, fo.p, h, c.topk, n, nullptr);
        if (!capturing) layer_dump(layer, "w_fo", fo.p, fo.count);
        if (cp.rt.hot_map && trunk) {
            const auto out = fo.get();
            if (std::any_of(out.begin(), out.end(), [](float v) { return !std::isfinite(v); })) {
                const auto a = ed.get(), b = eg.get(), d = eu.get(); size_t ea = 0, eb = 0, eu_bad = 0;
                for (auto v : a) ea += !std::isfinite(float(v));
                for (auto v : b) eb += !std::isfinite(float(v));
                for (auto v : d) eu_bad += !std::isfinite(float(v));
                throw std::runtime_error("hot/cold nonfinite MoE: layer=" + std::to_string(layer) + " down=" + std::to_string(ea) +
                        " gate=" + std::to_string(eb) + " up=" + std::to_string(eu_bad));
            }
        }
    } else if (ep_on) {
        // --split experts, rank 0: rank 1 computes its half of the assignments (src/experts/expert_parallel.hpp); the
        // combine runs in the one-box order (test ep_split: bit-identical to the branch below)
        const int A = n * c.topk;
        Device<__half> xr(mixed.count);
        tqllm_cuda::vis_f32_to_h(mixed.p, xr.p, int64_t(mixed.count), nullptr); shared_expert(xr.p);
        end_capture();  // the exchanges run eagerly between this layer's graph and the next
        const cudaStream_t s = cudaStreamPerThread;
        Device<__nv_bfloat16> ed(size_t(A) * h);
        ep->exchange(layer, xr.p, n, routed.p, full_slots, ed.p, s);
        tqllm_cuda::fn_moe_combine(ed.p, weights.p, sd.p, shared_weights.p, fo.p, h, c.topk, n, s);
        cache.add_device_counters(uint64_t(A), 0, 0, 0);
    } else if (full_slots) {
        const int A = n * c.topk; constexpr int DS = tqllm_cuda::kDedupStride;
        std::unique_ptr<Device<__half>> xr_own;
        if (!xr_side) { xr_own = ffn_input_h(); shared_expert(xr_own->p); }
        const Device<__half> & xr = xr_side ? *xr_side : *xr_own;
        const Mat mg = cache.bank_mat(layer, 0), mu = cache.bank_mat(layer, 1), md = cache.bank_mat(layer, 2);
        const bool use_grouped_gemm = wants_grouped(mg, mu, md);
        const bool use_fp16_grouped = !use_grouped_gemm && wants_fp16_grouped(mg, mu, md);
        const auto ep = full_slots_path(mg, mu, md);
        const bool a8_dedup = mg.fmt && mg.fmt->has_expert_a8() && n > 1 && A <= 1024;
        const bool dedup_gu = ep.dedup_gu || a8_dedup, dedup_dn = ep.dedup_dn;
        std::unique_ptr<Device<int>> maps;
        int * slots_p = fused_slots ? fused_slots->p : nullptr, * gu = nullptr, * dn = nullptr;
        if (!fused_slots) {
            const size_t map_cols = 1 + (dedup_gu ? size_t(DS) : 0) + (dedup_dn ? size_t(DS) : 0);
            maps = std::make_unique<Device<int>>(size_t(A) * map_cols);
            slots_p = maps->p;
            if (dedup_gu) gu = maps->p + A;
            if (dedup_dn) dn = maps->p + A + (dedup_gu ? size_t(A) * DS : 0);
            // top-k (unless done above), tail skip, then the maps; one launch when the fused kernel takes the shape
            const int tail_r = trunk ? tqllm::flashnext::tail_skip_rank(cp.run.exact, bool(cp.run.split), c.topk) : 0;
            if (!topk_later || !tqllm_cuda::moe_topk_dedup(logits.p, routed.p, weights.p, shared_weights.p, c.experts, c.topk, n, 1.f, full_slots, slots_p,
                                                           dedup_gu ? gu : nullptr, dedup_dn ? dn : nullptr, A, nullptr, tail_r,
                                                           tqllm::flashnext::kTailSkipRenorm)) {
                if (topk_later) tqllm_cuda::moe_topk(logits.p, routed.p, weights.p, shared_weights.p, c.experts, c.topk, n, 1.f, nullptr);
                if (tail_r > 0) tqllm_cuda::moe_tail_skip(routed.p, weights.p, n, c.topk, tail_r, tqllm::flashnext::kTailSkipRenorm, nullptr);
                tqllm_cuda::moe_dedup_maps(routed.p, full_slots, A, c.topk, slots_p, dedup_gu ? gu : nullptr, dedup_dn ? dn : nullptr, A, nullptr);
            }
        }
        Device<__nv_bfloat16> ed(size_t(A) * h);
        if (fn_moe_a8(mg, mu, md, mixed.p, {slots_p, nullptr, nullptr, n, c.topk, 0, 0, a8_dedup ? gu : nullptr, a8_dedup ? A : 0},
                      c.expert_ff, gate_a8.act, ed.p)) {
            // A8 experts consume the same device slot map as the other resident paths.
        } else if (use_grouped_gemm) {
            const int nslots = cache.slots(layer);
            const bool tiled = tqllm_cuda::is_tiled_experts();
            const int bn = (n * c.topk <= nslots * 24) ? 32 : ((n * c.topk <= nslots * 64) ? 64 : 128);
            const int mt = int(size_t(A + bn - 1) / size_t(bn) + size_t(nslots));
            Device<int> gcnt(nslots), ggrp(size_t(nslots) * size_t(n));
            Device<int> ts(mt), tj(mt), tt(1);
            Device<uint8_t> xc(size_t(n) * size_t(h / 2)), xsc(size_t(n) * size_t(h / 16));
            Device<float> xr_sc(static_cast<size_t>(n));
            Device<uint8_t> ac(size_t(A) * size_t(c.expert_ff / 2)), asc(size_t(A) * size_t(c.expert_ff / 16));
            tqllm_cuda::moe_group_slots(slots_p, A, nslots, n, gcnt.p, ggrp.p, nullptr);
            tqllm_cuda::nvfp4_build_slot_tiles(gcnt.p, nslots, bn, ts.p, tj.p, tt.p, nullptr);
            tqllm_cuda::nvfp4_quantize_act_h(xr.p, n, h, xc.p, xsc.p, xr_sc.p, nullptr);
            tqllm_cuda::nvfp4_grouped_gateup_q(
                static_cast<const uint8_t *>(mg.p), mg.aux, static_cast<const uint8_t *>(mu.p), mu.aux,
                c.expert_ff, h, tiled, xc.p, xsc.p, xr_sc.p, c.topk,
                gcnt.p, ggrp.p, n, nslots, ts.p, tj.p, mt, tt.p, ac.p, asc.p, nullptr, bn);
            tqllm_cuda::nvfp4_grouped_down(
                static_cast<const uint8_t *>(md.p), md.aux, h, c.expert_ff, tiled,
                ac.p, asc.p, nullptr, gcnt.p, ggrp.p, n, nslots, ts.p, tj.p, mt, tt.p, ed.p, nullptr, bn);
        } else if (use_fp16_grouped) {
            const int nslots = cache.slots(layer);
            const bool tiled = tqllm_cuda::is_tiled_experts();
            const int bnf = n <= 16 ? 16 : 64;
            const int mt = nslots * ((n + bnf - 1) / bnf);
            Device<int> gcnt(nslots), ggrp(size_t(nslots) * size_t(n)), ts(mt), tj(mt), tt(1);
            Device<__nv_bfloat16> eg(size_t(A) * c.expert_ff), eu(size_t(A) * c.expert_ff);
            Device<__half> ax(size_t(A) * c.expert_ff);
            tqllm_cuda::moe_group_slots(slots_p, A, nslots, n, gcnt.p, ggrp.p, nullptr);
            tqllm_cuda::nvfp4_fp16_grouped(
                static_cast<const uint8_t *>(mg.p), mg.aux, c.expert_ff, h, tiled,
                xr.p, eg.p, gcnt.p, ggrp.p, n, nslots, c.topk, false, nullptr, ts.p, tj.p, tt.p);
            tqllm_cuda::nvfp4_fp16_grouped(
                static_cast<const uint8_t *>(mu.p), mu.aux, c.expert_ff, h, tiled,
                xr.p, eu.p, gcnt.p, ggrp.p, n, nslots, c.topk, false, nullptr, ts.p, tj.p, tt.p);
            tqllm_cuda::fn_swiglu_bf16_h(eg.p, eu.p, ax.p, int64_t(ax.count), nullptr);
            tqllm_cuda::nvfp4_fp16_grouped(
                static_cast<const uint8_t *>(md.p), md.aux, h, c.expert_ff, tiled,
                ax.p, ed.p, gcnt.p, ggrp.p, n, nslots, c.topk, true, nullptr, ts.p, tj.p, tt.p);
        } else {
            Device<__half> ax(size_t(A) * c.expert_ff);
            using GU = tqllm::flashnext::GateUpKernel;
            using SW = tqllm::flashnext::SwigluKernel;
            using DN = tqllm::flashnext::DownKernel;
            if (ep.gate == GU::Dedup2Swiglu) {
                mg.fmt->expert_matvec_dedup2_swiglu(mg, mu, xr.p, ax.p, c.expert_ff, gu, A, nullptr);
            } else if (ep.gate == GU::Matvec2Swiglu) {
                mg.fmt->expert_matvec2_swiglu(mg, mu, xr.p, ax.p, c.expert_ff, slots_p, n, c.topk, nullptr);
            } else {
                Device<__nv_bfloat16> eg(ax.count), eu(ax.count);
                std::unique_ptr<Device<__half>> xr_own_rot;
                const auto rotated = [&]() -> const __half * {
                    if (xr_rot) { branch->wait_mark(); return xr_rot->p; }
                    xr_own_rot = std::make_unique<Device<__half>>(xr.count);
                    mg.fmt->rot128_rows(xr.p, xr_own_rot->p, n, h, nullptr);
                    return xr_own_rot->p;
                };
                if (ep.gate == GU::Dedup2Rot) {
                    mg.fmt->expert_matvec_dedup2_rot(mg, mu, rotated(), eg.p, eu.p, c.expert_ff, gu, A, nullptr);
                } else if (ep.gate == GU::Dedup2) mg.fmt->expert_matvec_dedup2(mg, mu, xr.p, eg.p, eu.p, c.expert_ff, gu, A, nullptr);
                else if (ep.gate == GU::Dedup) { mg.fmt->expert_matvec_dedup(mg, xr.p, eg.p, c.expert_ff, gu, A, nullptr); mu.fmt->expert_matvec_dedup(mu, xr.p, eu.p, c.expert_ff, gu, A, nullptr); }
                else if (ep.gate == GU::Matvec2Rot) {
                    mg.fmt->expert_matvec2_rot(mg, mu, rotated(), eg.p, eu.p, c.expert_ff, slots_p, n, c.topk, nullptr);
                }
                else if (ep.gate == GU::Matvec2) mg.fmt->expert_matvec2(mg, mu, xr.p, eg.p, eu.p, c.expert_ff, slots_p, n, c.topk, nullptr);
                else { mg.fmt->expert_matvec(mg, xr.p, eg.p, c.expert_ff, slots_p, n, c.topk, false, nullptr); mu.fmt->expert_matvec(mu, xr.p, eu.p, c.expert_ff, slots_p, n, c.topk, false, nullptr); }
                if (ep.swiglu == SW::Rot128) md.fmt->swiglu_bf16_h_rot128(eg.p, eu.p, ax.p, A, c.expert_ff, nullptr);
                else tqllm_cuda::fn_swiglu_bf16_h(eg.p, eu.p, ax.p, int64_t(ax.count), nullptr);
            }
            if (ep.down == DN::DedupRot) md.fmt->expert_matvec_dedup_rot(md, ax.p, ed.p, h, dn, A, nullptr);
            else if (ep.down == DN::MatvecRot) md.fmt->expert_matvec_rot(md, ax.p, ed.p, h, slots_p, n, c.topk, true, nullptr);
            else if (ep.down == DN::Dedup) md.fmt->expert_matvec_dedup(md, ax.p, ed.p, h, dn, A, nullptr);
            else md.fmt->expert_matvec(md, ax.p, ed.p, h, slots_p, n, c.topk, true, nullptr);
        }
        if (branch) branch->join();
        moe_out(ed.p);
        cache.add_device_counters(uint64_t(A), 0, 0, 0);
    } else if (cache.split_bank_layout_misses()) {
        // Shared expert and hit experts run while the host prepares the cache and misses land on the miss stream.
        const int A = n * c.topk;
        static PinnedInts ids_host; ids_host.reserve(size_t(2) * A, "Flash-Next routed ids");
        // The routed ids go to the host on their own stream, so the default stream runs the FP16 input and the shared
        // expert during the copy instead of waiting on a copy-engine -> SM dependency.
        static cudaStream_t ids_stream = [] { cudaStream_t q = nullptr; ck(cudaStreamCreateWithFlags(&q, cudaStreamNonBlocking)); return q; }();
        static cudaEvent_t routed_done = [] { cudaEvent_t e; ck(cudaEventCreateWithFlags(&e, cudaEventDisableTiming)); return e; }();
        ck(cudaEventRecord(routed_done, nullptr)); ck(cudaStreamWaitEvent(ids_stream, routed_done, 0));
        const cudaStream_t cs = ids_stream;
        ck(cudaMemcpyAsync(ids_host.data(), routed.p, size_t(predict ? 2 : 1) * A * 4, cudaMemcpyDeviceToHost, cs));
        static cudaEvent_t ids_ready = [] { cudaEvent_t e; ck(cudaEventCreateWithFlags(&e, cudaEventDisableTiming)); return e; }();
        // trellis layers without a fast CPU decoder (FNT, TQT2, TQT3) keep their misses on the GPU; TQT (306) runs in CpuMissPool when explicitly enabled
        const bool have_layout = cache.has_layout(layer);
        const uint32_t t0 = have_layout ? cache.bank_mat(layer, 0).type : cp.expert_type(layer, 0),
                       t1 = have_layout ? cache.bank_mat(layer, 1).type : cp.expert_type(layer, 1),
                       t2 = have_layout ? cache.bank_mat(layer, 2).type : cp.expert_type(layer, 2);
        const bool cpu_fmt = tqllm::flashnext::cpu_miss_supports_type(int(t0)) &&
                             tqllm::flashnext::cpu_miss_supports_type(int(t1)) &&
                             tqllm::flashnext::cpu_miss_supports_type(int(t2));
        static const int cpu_miss = tqllm::flashnext::cpu_miss_threads(tqllm::flashnext::cpu_miss_env(),
                                                                       cp.run.exact, int(std::thread::hardware_concurrency()),
                                                                       cp.run.small_card && cp.run.parallel, tqllm::flashnext::kCpuMissPoolBuilt,
                                                                       cache.host_tier() != nullptr, !cp.run.parallel && !cp.run.small_card,
                                                                       cp.run.trunk_cpu_fmt, cp.run.trunk_cpu_auto);  // decode_rules.hpp
        static std::unique_ptr<CpuMissPool> cpu_pool = cpu_miss > 0 ? std::make_unique<CpuMissPool>(cpu_miss, h, c.expert_ff) : nullptr;
        const bool miss_driven = cpu_pool && !cp.run.small_card;  // decode_rules.hpp runs_on_cpu
        static int cpu_budget = tqllm::flashnext::kCpuMissBudget, calls_at_zero = 0;  // decode_rules.hpp next_cpu_budget
        cp.rt.cpu_owned = cpu_pool && !miss_driven;
        static float * x_host = nullptr; static __nv_bfloat16 * cpu_out = nullptr;
        if (miss_driven && trunk && cpu_budget <= 0) { ++calls_at_zero; if ((cpu_budget = tqllm::flashnext::next_cpu_budget(0, false, calls_at_zero)) > 0) calls_at_zero = 0; }
        const int pool_rows = cp.run.small_card ? tqllm::flashnext::kCpuPoolRows : tqllm::flashnext::kCpuPoolMaxRows;
        const bool use_cpu = cpu_pool && trunk && cpu_fmt && n <= pool_rows && (!miss_driven || cpu_budget > 0);
        if (use_cpu) {
            if (!x_host) { ck(tqllm::pin_host(reinterpret_cast<void **>(&x_host), size_t(pool_rows) * h * 4));
                           ck(tqllm::pin_host(reinterpret_cast<void **>(&cpu_out), size_t(pool_rows) * c.topk * h * 2)); }
            ck(cudaMemcpyAsync(x_host, mixed.p, size_t(n) * h * 4, cudaMemcpyDeviceToHost, cs));
        }
        ck(cudaEventRecord(ids_ready, cs));
        const auto xr_own = ffn_input_h(); const Device<__half> & xr = *xr_own;  // one FP16 copy of the FFN input for the shared and routed experts
        shared_expert(xr.p);
        ck(cudaEventSynchronize(ids_ready)); auto h1 = clk::now();
        std::vector<int> routed_ids(ids_host.data(), ids_host.data() + A);
        // --exact off: tail skip (approximate; idea: Strata v0.1.42 route-tail-skip): a token's assignments of rank R or lower
        // get weight 0 (other weights unchanged) and point at the token's first choice (computed anyway), resident or not and
        // whatever the other rows route (decode_rules.hpp tail_skip_targets); an expert no row keeps is not copied.
        const int tail_skip = tqllm::flashnext::tail_skip_rank(cp.run.exact, bool(cp.run.split), c.topk);
        const int * skip_mask = nullptr;  // per assignment: skipped (for the CPU pool below)
        if (tail_skip > 0 && trunk) {  // decode_rules.hpp tail_skip_targets: any verify block size
            const auto to = tqllm::flashnext::tail_skip_targets(routed_ids, c.topk, tail_skip);
            static uint64_t skipped = 0, seen = 0;
            static struct Report { ~Report() { std::printf("TAIL_SKIP assignments skipped %llu of %llu\n", (unsigned long long) skipped, (unsigned long long) seen); } } report;
            // the mask goes up from this layer's own pinned buffer (rewritten one step later, after this layer's routed-id sync)
            static std::vector<PinnedInts> skip_host(c.layers + 1); auto & sk = skip_host[layer]; sk.reserve(size_t(A), "Flash-Next skipped experts");
            int any = 0; seen += uint64_t(A);
            for (int a = 0; a < A; ++a) { sk.data()[a] = to[size_t(a)] >= 0; if (sk.data()[a]) { routed_ids[size_t(a)] = to[size_t(a)]; ++skipped; any = 1; } }
            skip_mask = sk.data();
            // the device mask is this layer's own buffer: the step's arena temporaries keep the same offsets with or without a skip
            static std::vector<std::pair<int *, size_t>> skip_dev(c.layers + 1); auto & sd = skip_dev[layer];
            if (any) {
                if (sd.second < size_t(A)) { if (sd.first) ck(cudaFree(sd.first)); ck(cudaMalloc(reinterpret_cast<void **>(&sd.first), size_t(A) * 4)); sd.second = size_t(A); }
                ck(cudaMemcpyAsync(sd.first, sk.data(), size_t(A) * 4, cudaMemcpyHostToDevice, nullptr));
                tqllm_cuda::moe_skip_weights(weights.p, sd.first, n, c.topk, tqllm::flashnext::kTailSkipRenorm, nullptr);
            }
        }
        if (static FILE * dump = tqllm::debug_cstr("route_dump") ? std::fopen(tqllm::debug_cstr("route_dump"), "ab") : nullptr; dump && trunk) {
            const int32_t hdr[2] = {layer, n}; std::fwrite(hdr, 4, 2, dump); std::fwrite(routed_ids.data(), 4, routed_ids.size(), dump);
        }
        // Routed and predicted next-layer ids per trunk layer call, for offline cache simulation.
        if (static FILE * dump = tqllm::debug_cstr("pred_dump") ? std::fopen(tqllm::debug_cstr("pred_dump"), "ab") : nullptr; dump && trunk) {
            const int32_t hdr[3] = {layer, n, predict ? A : 0}; std::fwrite(hdr, 4, 3, dump);
            std::fwrite(routed_ids.data(), 4, routed_ids.size(), dump);
            if (predict) std::fwrite(ids_host.data() + A, 4, size_t(A), dump);
            std::fflush(dump);  // a server stopped by its scope keeps the whole trace
        }
        // TQFN_CPU_MISS: a non-resident expert goes to the CPU pool; its GPU assignment points at a resident expert of the
        // same token (output row overwritten before the combine), so the cache neither copies nor inserts it.
        std::vector<std::pair<int, int>> cpu_rows;  // (assignment, row in cpu_out)
        std::vector<int> cpu_experts;  // cpu_refill (off): would copy them into the cache after this layer
        if (use_cpu) {
            std::vector<CpuMissPool::Job> jobs; std::map<int, int> job_of;
            for (int a = 0; a < A; ++a) {
                const int e = routed_ids[a], t = a / c.topk;
                const bool on_cpu = tqllm::flashnext::runs_on_cpu(layer, e, cache.resident(layer, e), true, miss_driven);
                if (!on_cpu) continue;
                int sub = -1;
                for (int q = 0; q < c.topk && sub < 0; ++q) if (cache.resident(layer, routed_ids[t * c.topk + q])) sub = routed_ids[t * c.topk + q];
                // nothing resident for this token: any resident expert of the layer is the placeholder (its output row is
                // overwritten by the CPU result before the combine), so the miss is not copied over PCIe
                if (sub < 0) { static std::vector<int> any_res(c.layers + 1, -1); int & r = any_res[layer];
                               if (r < 0 || !cache.resident(layer, r)) { r = -1; for (int x = 0; x < c.experts && r < 0; ++x) if (cache.resident(layer, x)) r = x; }
                               sub = r; }
                if (sub < 0) sub = e;  // nothing resident in the whole layer: the expert loads as a miss (its CPU row still overwrites it)
                // a skipped assignment (weight 0) takes the placeholder without a CPU column (decode_rules.hpp cpu_column)
                if (!tqllm::flashnext::cpu_column(skip_mask && skip_mask[a], on_cpu)) { routed_ids[a] = sub; continue; }
                // at most cpu_max distinct experts per layer call on the CPU, the rest are GPU misses
                const int cpu_max = cp.run.small_card ? 5 : cpu_budget;  // distinct experts per layer call on the CPU pool (miss-driven: adaptive)
                if (!job_of.count(e) && int(jobs.size()) >= cpu_max) continue;
                auto [it, fresh] = job_of.try_emplace(e, int(jobs.size()));
                if (fresh) {
                    CpuMissPool::Job j; const auto pl = cp.expert_payload(layer, e);
                    const int rows[3] = {c.expert_ff, c.expert_ff, h};
                    for (int m = 0; m < 3; ++m) { j.w[m] = pl[m].bytes.data; j.type[m] = pl[m].type; j.row_bytes[m] = pl[m].bytes.size / size_t(rows[m]); }
                    constexpr bool gguf_rows = false;  // rows are rebuilt from the packed copy
                    if (const auto * pv = g_cpu_packed; pv && layer < pv->layers && !gguf_rows) {
                        const char * blk = pv->map + pv->base[layer] + uint64_t(e) * pv->block[layer]; uint64_t off = 0;
                        for (int m = 0; m < 3; ++m) {
                            j.dev[m] = blk + off; j.aux[m] = blk + off + pv->sizes[layer][2 * m]; j.fmt[m] = pv->fmt[layer][m];
                            off += pv->sizes[layer][2 * m] + pv->sizes[layer][2 * m + 1];
                        }
                        j.tiled = pv->tiled;
                    }
                    jobs.push_back(j);
                }
                if (fresh) cpu_experts.push_back(e);
                auto & j = jobs[it->second]; j.cols_t[j.ncols++] = t;
                cpu_rows.push_back({a, it->second * 1000 + j.ncols - 1});
                routed_ids[a] = sub;
            }
            std::vector<int> base(jobs.size(), 0);
            for (size_t q = 1; q < jobs.size(); ++q) base[q] = base[q - 1] + jobs[q - 1].ncols;
            for (auto & [a, r] : cpu_rows) r = base[r / 1000] + r % 1000;
            static uint64_t cpu_assign = 0, all_assign = 0; cpu_assign += cpu_rows.size(); all_assign += A;
            static struct Report { ~Report() { std::printf("CPU_MISS assignments on the CPU %llu of %llu\n", (unsigned long long) cpu_assign, (unsigned long long) all_assign); } } report;
            cpu_pool->start(x_host, n, std::move(jobs), cpu_out);
        }
        const auto slots = cache.prepare(layer, routed_ids); const auto & missed = cache.last_missed();
        require(cache.gate().fmt->has_expert_matvec(), "split expert path needs a grouped expert kernel");
        static std::vector<PinnedInts> slot_host(c.layers + 1); auto & sh = slot_host[layer]; sh.reserve(size_t(3) * A, "Flash-Next expert slots");
        int hit_n = 0, miss_n = 0;
        for (int a = 0; a < A; ++a) {
            sh.data()[a] = slots[a];
            sh.data()[A + a] = missed[a] ? -1 : slots[a]; hit_n += !missed[a];
            sh.data()[2 * A + a] = missed[a] ? slots[a] : -1; miss_n += missed[a];
        }
        int * slots_p = nullptr, * hit_p = nullptr, * miss_p = nullptr;  // set from the parameter maps below
        auto h2 = clk::now();
        auto issue_prefetch = [&] {
            if (!predict) return;
            // prefetch only each token's pf_k best predicted experts (ids are in descending score order)
            const int pf_k = tqllm::flashnext::prefetch_ranks(cp.rt.block_seqs).last;  // decode_rules.hpp prefetch_ranks
            std::vector<int> want; want.reserve(A);
            const int high = tqllm::flashnext::prefetch_ranks(cp.rt.block_seqs).high;  // ranks 1..high first, the rest only over stale or rarely used victims
            for (int t = 0; t < n; ++t) for (int j = 0; j < std::min(high, c.topk); ++j) if (const int id = ids_host.data()[A + t * c.topk + j]; !(cp.rt.cpu_owned && tqllm::flashnext::cpu_owned(layer + 1, id))) want.push_back(id);
            cache.set_prefetch_strict(int(want.size()));
            for (int t = 0; t < n; ++t) for (int j = high; j < std::min(pf_k, c.topk); ++j) if (const int id = ids_host.data()[A + t * c.topk + j]; !(cp.rt.cpu_owned && tqllm::flashnext::cpu_owned(layer + 1, id))) want.push_back(id);
            cache.prefetch(layer + 1, want, copy_stream);
        };
        const auto h3 = clk::now();
        g_host_ms[0] += ms(h0, h1); g_host_ms[1] += ms(h1, h2); g_host_ms[2] += ms(h2, h3);
        // Dedup: one block per unique expert for all verify tokens that route to it (weights read once).
        const auto ep = tqllm::flashnext::select_expert_path({
            tqllm::flashnext::ExpertDispatchMode::CacheSplit,
            expert_caps(cache.gate()), expert_caps(cache.up()), expert_caps(cache.down()),
            cache.gate().fmt == cache.up().fmt, n, h, c.expert_ff, true, false
        });
        using GU = tqllm::flashnext::GateUpKernel;
        using SW = tqllm::flashnext::SwigluKernel;
        using DN = tqllm::flashnext::DownKernel;
        const bool need_eg_eu = ep.swiglu != SW::Fused;
        Device<__nv_bfloat16> eg(need_eg_eu ? size_t(n) * c.topk * c.expert_ff : 1), eu(need_eg_eu ? eg.count : 1), ed(size_t(n) * c.topk * h);
        Device<__half> ax(size_t(n) * c.topk * c.expert_ff);
        const bool dedup_gu = ep.dedup_gu, dedup_dn = ep.dedup_dn;
        constexpr int DS = tqllm_cuda::kDedupStride, DC = tqllm_cuda::kDedupCols;
        static std::vector<PinnedInts> dedup_host(c.layers + 1); auto & dh = dedup_host[layer]; dh.reserve(size_t(5) * A * DS, "Flash-Next merged experts");
        // The hits' SwiGLU and down projection run before the wait for the demand misses (each output row is one
        // assignment's own sum, so splitting the down launch into hit and miss groups is exact; +1.8 % 3090 5-chat)
        const bool split_down = dedup_dn && hit_n && miss_n;
        int groups[5] = {0, 0, 0, 0, 0};  // hit, miss, all (down), hit (down), miss (down)
        if (dedup_gu || dedup_dn) {
            auto build = [&](int which, int * out, bool per_expert) {
                int g = 0;
                std::vector<int> open_at(c.experts + 1, -1);
                for (int a = 0; a < A; ++a) {
                    if ((which == 0 && missed[a]) || (which == 1 && !missed[a])) continue;
                    const int slot = slots[a]; int & at = open_at[slot];
                    if (at < 0 || out[at * DS + 1] == DC) { at = g++; out[at * DS] = slot; out[at * DS + 1] = 0; }
                    int * e = out + at * DS; const int col = e[1]++;
                    e[2 + col] = per_expert ? a : a / c.topk; e[2 + DC + col] = a;
                }
                return g;
            };
            if (dedup_gu) { groups[0] = build(0, dh.data(), false); groups[1] = build(1, dh.data() + A * DS, false); }
            if (dedup_dn && !split_down) groups[2] = build(2, dh.data() + 2 * A * DS, true);
            if (split_down) { groups[3] = build(0, dh.data() + 3 * A * DS, true); groups[4] = build(1, dh.data() + 4 * A * DS, true); }
        }
        int * dmap[5] = {};
        const int A4 = (A + 3) / 4 * 4;
        // slot and dedup maps go up in one async copy from this layer's own pinned buffer (F25: sending them in a kernel's
        // parameters, param_copy, faulted the 3090's front end every ~15-25 min of long decode); only the used groups of each
        // dedup map are sent. The buffer is rewritten one step later, after this layer's routed-id sync has passed the copy.
        int dpos[5] = {}, used = 3 * A4;
        for (int q = 0; q < 5; ++q) { dpos[q] = used; used += groups[q] * DS; }
        Device<int> maps(size_t(used) + 4);
        {
            static std::vector<PinnedInts> map_host(c.layers + 1); auto & mh = map_host[layer];
            static std::vector<int> blob; blob.assign(size_t(used), -1);
            for (int q = 0; q < 3; ++q) std::memcpy(blob.data() + size_t(q) * A4, sh.data() + size_t(q) * A, size_t(A) * 4);
            for (int q = 0; q < 5; ++q) if (groups[q]) std::memcpy(blob.data() + dpos[q], dh.data() + size_t(q) * A * DS, size_t(groups[q]) * DS * 4);
            blob.resize((blob.size() + 3) / 4 * 4, -1);
            mh.reserve(blob.size(), "Flash-Next expert maps"); std::memcpy(mh.data(), blob.data(), blob.size() * 4);
            ck(cudaMemcpyAsync(maps.p, mh.data(), blob.size() * 4, cudaMemcpyHostToDevice, nullptr));
            slots_p = maps.p; hit_p = maps.p + A4; miss_p = maps.p + 2 * A4;
            for (int q = 0; q < 5; ++q) dmap[q] = maps.p + dpos[q];
        }
        const bool gu_rot = ep.gate == GU::Matvec2Rot || ep.gate == GU::Dedup2Rot;
        std::unique_ptr<Device<__half>> xr_r;
        if (gu_rot && (hit_n || miss_n)) {
            xr_r = std::make_unique<Device<__half>>(xr.count);
            cache.gate().fmt->rot128_rows(xr.p, xr_r->p, n, h, nullptr);
        }
        auto gate_up = [&](const int * which, int part) {
            auto m = cache.gate(), u = cache.up();
            if (dedup_gu && !groups[part]) return;
            if (ep.gate == GU::Dedup2Swiglu) m.fmt->expert_matvec_dedup2_swiglu(m, u, xr.p, ax.p, c.expert_ff, dmap[part], groups[part], nullptr);
            else if (ep.gate == GU::Matvec2Swiglu) m.fmt->expert_matvec2_swiglu(m, u, xr.p, ax.p, c.expert_ff, which, n, c.topk, nullptr);
            else if (ep.gate == GU::Dedup2Rot) m.fmt->expert_matvec_dedup2_rot(m, u, xr_r->p, eg.p, eu.p, c.expert_ff, dmap[part], groups[part], nullptr);
            else if (ep.gate == GU::Dedup2) m.fmt->expert_matvec_dedup2(m, u, xr.p, eg.p, eu.p, c.expert_ff, dmap[part], groups[part], nullptr);
            else if (ep.gate == GU::Dedup) { m.fmt->expert_matvec_dedup(m, xr.p, eg.p, c.expert_ff, dmap[part], groups[part], nullptr); u.fmt->expert_matvec_dedup(u, xr.p, eu.p, c.expert_ff, dmap[part], groups[part], nullptr); }
            else if (ep.gate == GU::Matvec2Rot) m.fmt->expert_matvec2_rot(m, u, xr_r->p, eg.p, eu.p, c.expert_ff, which, n, c.topk, nullptr);
            else if (ep.gate == GU::Matvec2) m.fmt->expert_matvec2(m, u, xr.p, eg.p, eu.p, c.expert_ff, which, n, c.topk, nullptr);
            else { m.fmt->expert_matvec(m, xr.p, eg.p, c.expert_ff, which, n, c.topk, false, nullptr); u.fmt->expert_matvec(u, xr.p, eu.p, c.expert_ff, which, n, c.topk, false, nullptr); }
        };
        const bool a8_experts = cache.gate().fmt && cache.gate().fmt->has_expert_a8();
        auto run_a8 = [&](const int * which) {
            fn_moe_a8(cache.gate(), cache.up(), cache.down(), mixed.p, {which, nullptr, nullptr, n, c.topk},
                      c.expert_ff, gate_a8.act, ed.p, eg.p, eu.p, ax.p);
        };
        if (hit_n) {
            if (a8_experts) run_a8(hit_p);
            else gate_up(hit_p, 0);
        }
        issue_prefetch();  // after the hit launches: the GPU has work while the host issues copies
        auto m = cache.down();
        const bool dn_rot = ep.swiglu == SW::Rot128;
        if (split_down && !a8_experts) {  // miss rows of ax are rewritten below before their down projection reads them
            if (dn_rot) {
                m.fmt->swiglu_bf16_h_rot128(eg.p, eu.p, ax.p, A, c.expert_ff, nullptr);
                m.fmt->expert_matvec_dedup_rot(m, ax.p, ed.p, h, dmap[3], groups[3], nullptr);
            } else {
                if (ep.swiglu != SW::Fused) tqllm_cuda::fn_swiglu_bf16_h(eg.p, eu.p, ax.p, int64_t(ax.count), nullptr);
                m.fmt->expert_matvec_dedup(m, ax.p, ed.p, h, dmap[3], groups[3], nullptr);
            }
        }
        cache.wait_misses();
        if (a8_experts) {
            if (miss_n) run_a8(miss_p);
        } else {
            if (miss_n) gate_up(miss_p, 1);
            if (dn_rot) m.fmt->swiglu_bf16_h_rot128(eg.p, eu.p, ax.p, A, c.expert_ff, nullptr);
            else if (ep.swiglu != SW::Fused) tqllm_cuda::fn_swiglu_bf16_h(eg.p, eu.p, ax.p, int64_t(ax.count), nullptr);
            if (split_down) {
                if (dn_rot) m.fmt->expert_matvec_dedup_rot(m, ax.p, ed.p, h, dmap[4], groups[4], nullptr);
                else m.fmt->expert_matvec_dedup(m, ax.p, ed.p, h, dmap[4], groups[4], nullptr);
            } else if (ep.down == DN::DedupRot) {
                m.fmt->expert_matvec_dedup_rot(m, ax.p, ed.p, h, dmap[2], groups[2], nullptr);
            } else if (ep.down == DN::MatvecRot) {
                m.fmt->expert_matvec_rot(m, ax.p, ed.p, h, slots_p, n, c.topk, true, nullptr);
            } else if (ep.down == DN::Dedup) {
                m.fmt->expert_matvec_dedup(m, ax.p, ed.p, h, dmap[2], groups[2], nullptr);
            } else {
                m.fmt->expert_matvec(m, ax.p, ed.p, h, slots_p, n, c.topk, true, nullptr);
            }
        }
        if (!cpu_rows.empty()) {
            static cudaEvent_t gpu_done = [] { cudaEvent_t e; ck(cudaEventCreateWithFlags(&e, cudaEventDisableTiming)); return e; }();
            ck(cudaEventRecord(gpu_done, nullptr));  // after the hits and the miss copies' kernels are queued
            cpu_pool->wait();
            if (miss_driven) {
                const cudaError_t q = cudaEventQuery(gpu_done);
                const bool gpu_busy = q == cudaErrorNotReady;
                if (q != cudaSuccess && !gpu_busy) ck(q);
                cpu_budget = tqllm::flashnext::next_cpu_budget(cpu_budget, gpu_busy, 0, tqllm::flashnext::kCpuMissBudget * std::max(1, cp.rt.block_seqs));  // a batched step has more GPU work to hide the CPU behind
            }
            std::vector<tqllm_cuda::ScatterItem> items;
            for (auto [a, r] : cpu_rows) items.push_back({reinterpret_cast<const char *>(cpu_out + size_t(r) * h), reinterpret_cast<char *>(ed.p + size_t(a) * h), size_t(h) * 2});
            tqllm_cuda::scatter_copy(items.data(), int(items.size()), nullptr, 1);
        }
        // TQLLM_DEBUG=moe_nan: every routed-expert output row of the split path checked for non-finite values (synchronises
        // each layer call; one line per bad call with its rows and hit / miss counts, and a total at exit)
        if (static const bool nan_check = tqllm::debug_on("moe_nan"); nan_check) {
            static uint64_t calls = 0, bad_calls = 0, mixed_one = 0;
            static struct Report { ~Report() { std::fprintf(stderr, "MOE_NAN split calls %llu, one-row hit+miss %llu, with non-finite expert rows %llu\n",
                                                            (unsigned long long) calls, (unsigned long long) mixed_one, (unsigned long long) bad_calls); } } report;
            ++calls; mixed_one += n == 1 && hit_n && miss_n;
            const auto v = ed.get(); size_t bad = 0;
            for (const auto & x : v) bad += !std::isfinite(float(x));
            if (bad) { ++bad_calls; std::fprintf(stderr, "MOE_NAN layer %d n %d hits %d misses %d: %zu of %zu expert outputs non-finite\n", layer, n, hit_n, miss_n, bad, v.size()); }
        }
        moe_out(ed.p);
        constexpr bool cpu_refill = false;
        if (cpu_refill && !cpu_experts.empty()) {  // the cache still learns the experts the CPU served (copies after this layer)
            cache.set_prefetch_strict(1 << 30); cache.prefetch(layer, cpu_experts, copy_stream);
        }
    } else {
        const auto routed_ids = routed.get(); auto h1 = clk::now();
        if (static FILE * dump = tqllm::debug_cstr("route_dump") ? std::fopen(tqllm::debug_cstr("route_dump"), "ab") : nullptr; dump && trunk) {
            const int32_t hdr[2] = {layer, n}; std::fwrite(hdr, 4, 2, dump); std::fwrite(routed_ids.data(), 4, routed_ids.size(), dump);
        }
        const auto slots = cache.prepare(layer, routed_ids);
        cache.wait_misses();
        routed.put(slots); auto h2 = clk::now();
        if (predict) cache.prefetch(layer + 1, next_ids->get(), copy_stream);
        const auto h3 = clk::now();
        g_host_ms[0] += ms(h0, h1); g_host_ms[1] += ms(h1, h2); g_host_ms[2] += ms(h2, h3);
        const auto xr_own = ffn_input_h(); const Device<__half> & xr = *xr_own;
        Device<__nv_bfloat16> eg(size_t(n) * c.topk * c.expert_ff), eu(eg.count), ed(size_t(n) * c.topk * h);
        Device<__half> ax(eg.count);
        // Formats without a grouped expert kernel (MTP's Q8_0 -> I8H): one row-sliced matvec per assignment.
        auto sliced = [&](Mat mat, const __half * x, __nv_bfloat16 * y, int rows, int cols, bool per_assignment) {
            const size_t data = size_t(rows) * mat.fmt->row_bytes(cols), aux = size_t(rows) * mat.fmt->aux_row_bytes(cols);
            for (int a = 0; a < n * c.topk; ++a) {
                Mat v = mat; v.rows = rows;
                v.p = static_cast<const char *>(mat.p) + size_t(slots[a]) * data;
                if (mat.aux) v.aux = static_cast<const char *>(mat.aux) + size_t(slots[a]) * aux;
                v.fmt->matvec(v, x + size_t(per_assignment ? a : a / c.topk) * cols, y + size_t(a) * rows, 1, nullptr);
            }
        };
        const Mat mg = cache.gate(), mu = cache.up(), md = cache.down();
        const auto ep = tqllm::flashnext::select_expert_path({
            tqllm::flashnext::ExpertDispatchMode::Fallback,
            expert_caps(mg), expert_caps(mu), expert_caps(md),
            mg.fmt == mu.fmt, n, h, c.expert_ff, true, false
        });
        using GU = tqllm::flashnext::GateUpKernel;
        using SW = tqllm::flashnext::SwigluKernel;
        using DN = tqllm::flashnext::DownKernel;
        const bool gav = ep.gate == GU::Gemm || ep.up == GU::Gemm || ep.down == DN::Gemm;
        int gcap = 1; std::vector<int> hcnt, hgrp;
        if (gav) {
            hcnt.assign(size_t(cache.slots()), 0);
            for (int a = 0; a < n * c.topk; ++a) gcap = std::max(gcap, ++hcnt[size_t(slots[a])]);
            hgrp.assign(size_t(cache.slots()) * gcap, 0); std::vector<int> fill(size_t(cache.slots()), 0);
            for (int a = 0; a < n * c.topk; ++a) hgrp[size_t(slots[a]) * gcap + size_t(fill[size_t(slots[a])]++)] = a;
        }
        Device<int> gcounts(gav ? hcnt.size() : 1), ggroups(gav ? hgrp.size() : 1);
        if (gav) { gcounts.put(hcnt); ggroups.put(hgrp); }

        constexpr int DS = tqllm_cuda::kDedupStride, DC = tqllm_cuda::kDedupCols;
        const int A = n * c.topk; std::vector<int> hm; int groups[2] = {0, 0};
        if (ep.dedup_gu || ep.dedup_dn) {
            hm.assign(size_t(2) * A * DS, 0);
            for (int part = 0; part < 2; ++part) {  // 0: gate/up (token input), 1: down (assignment input)
                int * out = hm.data() + size_t(part) * A * DS; std::vector<int> open_at(size_t(cache.slots()) + 1, -1); int g = 0;
                for (int a = 0; a < A; ++a) {
                    int & at = open_at[slots[a]];
                    if (at < 0 || out[at * DS + 1] == DC) { at = g++; out[at * DS] = slots[a]; out[at * DS + 1] = 0; }
                    int * e = out + at * DS; const int col = e[1]++;
                    e[2 + col] = part ? a : a / c.topk; e[2 + DC + col] = a;
                }
                groups[part] = g;
            }
        }
        Device<int> dmap(hm.empty() ? 1 : hm.size()); if (!hm.empty()) dmap.put(hm);
        auto run_gu = [&](const Mat & mm, GU k, const __half * x, __nv_bfloat16 * y, int rows, int cols) {
            if (k == GU::Gemm) require(mm.fmt->expert_gemm(mm, x, y, rows, gcounts.p, ggroups.p, gcap, cache.slots(), c.topk, false, nullptr),
                                       "expert_gemm unsupported");
            else if (k == GU::Dedup) mm.fmt->expert_matvec_dedup(mm, x, y, rows, dmap.p, groups[0], nullptr);
            else if (k == GU::Matvec) mm.fmt->expert_matvec(mm, x, y, rows, routed.p, n, c.topk, false, nullptr);
            else sliced(mm, x, y, rows, cols, false);
        };
        if (fn_moe_a8(mg, mu, md, mixed.p, {routed.p, nullptr, nullptr, n, c.topk}, c.expert_ff, gate_a8.act,
                      ed.p, eg.p, eu.p, ax.p)) {
            // The cache supplied all slot indices on the compute stream.
        } else {
        if (ep.gate == GU::Dedup2Rot) {
            Device<__half> xr_r(xr.count);
            mg.fmt->rot128_rows(xr.p, xr_r.p, n, h, nullptr);
            mg.fmt->expert_matvec_dedup2_rot(mg, mu, xr_r.p, eg.p, eu.p, c.expert_ff, dmap.p, groups[0], nullptr);
        } else if (ep.gate == GU::Dedup2) mg.fmt->expert_matvec_dedup2(mg, mu, xr.p, eg.p, eu.p, c.expert_ff, dmap.p, groups[0], nullptr);
        else { run_gu(mg, ep.gate, xr.p, eg.p, c.expert_ff, h); run_gu(mu, ep.up, xr.p, eu.p, c.expert_ff, h); }
        if (ep.swiglu == SW::Rot128) {
            md.fmt->swiglu_bf16_h_rot128(eg.p, eu.p, ax.p, A, c.expert_ff, nullptr);
            if (ep.down == DN::DedupRot) md.fmt->expert_matvec_dedup_rot(md, ax.p, ed.p, h, dmap.p + size_t(A) * DS, groups[1], nullptr);
            else md.fmt->expert_matvec_rot(md, ax.p, ed.p, h, routed.p, n, c.topk, true, nullptr);
        } else {
            tqllm_cuda::fn_swiglu_bf16_h(eg.p, eu.p, ax.p, int64_t(eg.count), nullptr);
            if (ep.down == DN::Gemm) require(md.fmt->expert_gemm(md, ax.p, ed.p, h, gcounts.p, ggroups.p, gcap, cache.slots(), c.topk, true, nullptr),
                                             "expert_gemm unsupported");
            else if (ep.down == DN::Dedup) md.fmt->expert_matvec_dedup(md, ax.p, ed.p, h, dmap.p + size_t(A) * DS, groups[1], nullptr);
            else if (ep.down == DN::Matvec) md.fmt->expert_matvec(md, ax.p, ed.p, h, routed.p, n, c.topk, true, nullptr);
            else sliced(md, ax.p, ed.p, h, c.expert_ff, true);
        }
        }
        shared_expert(xr.p);
        moe_out(ed.p);
    }
    if (!updated) {
        if (ab.ffn(layer)) tqllm_cuda::fn_ablate_rows(fo.p, ab.dir(layer), ab.wf[size_t(layer)], h, n, nullptr);  // the FFN output
        updated = out_res ? std::make_unique<Device<float>>(Device<float>::View{}, out_res, size_t(width) * n)
                          : std::make_unique<Device<float>>(size_t(width) * n);
        tqllm_cuda::hc_combine(combined.p, fo.p, inject.p, updated->p, h, c.hc, n, nullptr);
    }
    // every hyper-connection stream of the updated rows
    if (ab.stream(layer)) tqllm_cuda::fn_ablate_rows(updated->p, ab.sdir(layer), ab.ws[size_t(layer)], h, n * c.hc, nullptr, ab.sdir_count());
    end_capture();
    residual = std::move(updated);
    if (ep) ep->after_layer(layer);
}

void DecodeModel::router(const std::string & prefix, const float * x, float * logits, int n) {
    const bool bf16 = cp.file(prefix + "ffn_gate_inp.weight").file().tensors.at(prefix + "ffn_gate_inp.weight").type == GGML_BF16;
    // prefill chunks: the routed logits as one BF16 tensor-core GEMM (fp32 sums in another order than the per-token kernel:
    // near-tie top-k picks can differ from decode's); the shared gate (one row) stays on the tiled GEMV
    if (bf16 && n > 64 && (cp.rt.block_seqs <= 1 || cp.batch_fp8_active(n))) {
        Device<__nv_bfloat16> xb(size_t(n) * h);  // x rounded once (the GEMV kernels round it per product anyway)
        tqllm_cuda::fn_round_bf16(x, xb.p, int64_t(n) * h, nullptr);
        // into packed [n][experts] rows first: the [n][experts + 1] stride leaves cuBLAS an align-1 kernel (0.8 s at 55K)
        const float one = 1.f, zero = 0.f; Device<float> packed(size_t(n) * c.experts);
        require(cublasGemmEx(cp.blas(), CUBLAS_OP_T, CUBLAS_OP_N, c.experts, n, h, &one, cp.bf16_device(prefix + "ffn_gate_inp.weight"), CUDA_R_16BF, h,
                             xb.p, CUDA_R_16BF, h, &zero, packed.p, CUDA_R_32F, c.experts, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS,
                "bf16 router GEMM failed: " + prefix);
        ck(cudaMemcpy2DAsync(logits, size_t(c.experts + 1) * sizeof(float), packed.p, size_t(c.experts) * sizeof(float), size_t(c.experts) * sizeof(float), n,
                             cudaMemcpyDeviceToDevice, nullptr));
        tqllm_cuda::fn_gemv_bf16_chunk_bx(cp.bf16_device(prefix + "ffn_gate_inp_shexp.weight"), xb.p, logits + c.experts, 1, h, n, c.experts + 1, nullptr);
    } else if (bf16) {
        // straight into the [n][experts + 1] logits (no staging copies)
        tqllm_cuda::fn_gemv_bf16_tokens_ld(cp.bf16_device(prefix + "ffn_gate_inp.weight"), x, logits, c.experts, h, n, c.experts + 1, nullptr);
        tqllm_cuda::fn_gemv_bf16_tokens_ld(cp.bf16_device(prefix + "ffn_gate_inp_shexp.weight"), x, logits + c.experts, 1, h, n, c.experts + 1, nullptr);
    } else if (n > 64 && (cp.rt.block_seqs <= 1 || cp.batch_fp8_active(n))) {
        // f32 router (the MTP layer): one cuBLAS fp32 GEMM for a prefill chunk instead of the per-token kernel (127 ms per 32K
        // tokens in the catch-up); fp32 sums in another order, and the MTP's routing only shapes the drafts, never the output
        // trunk F32 routers (UD files) from --dense-min tokens: the FP16 copy and x's FP16 image on the tensor cores into packed
        // [n][experts] rows (numeric: near-tie top-k picks can move)
        const float one = 1.f, zero = 0.f; const int ld = c.experts + 1;
        const bool shared = cp.half_src_ == x && cp.half_count_ == size_t(n) * h;
        if (cp.half_copy_ok(prefix + "ffn_gate_inp.weight") && (cp.rt.block_seqs <= 1 ? tqllm::flashnext::dense_pool_for(1, cp.run.tune.dense_min, n) : cp.batch_fp8_active(n))) {
            std::unique_ptr<Device<__half>> xh;
            const __half * xhp = shared ? cp.half_ : nullptr;
            if (!xhp) { xh = std::make_unique<Device<__half>>(size_t(n) * h); tqllm_cuda::vis_f32_to_h(x, xh->p, int64_t(xh->count), nullptr); xhp = xh->p; }
            std::unique_ptr<Device<__half>> wh; const __half * w = cp.half_weight(prefix + "ffn_gate_inp.weight", c.experts, h, n, wh);
            Device<float> packed(size_t(n) * c.experts);
            require(cublasGemmEx(cp.blas(), CUBLAS_OP_T, CUBLAS_OP_N, c.experts, n, h, &one, w, CUDA_R_16F, h, xhp, CUDA_R_16F, h, &zero,
                                 packed.p, CUDA_R_32F, c.experts, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS, "fp16 router GEMM failed: " + prefix);
            ck(cudaMemcpy2DAsync(logits, size_t(ld) * sizeof(float), packed.p, size_t(c.experts) * sizeof(float), size_t(c.experts) * sizeof(float), n,
                                 cudaMemcpyDeviceToDevice, nullptr));
            if (shared && cp.half_copy_ok(prefix + "ffn_gate_inp_shexp.weight")) {
                std::unique_ptr<Device<__half>> ws; const __half * wsh = cp.half_weight(prefix + "ffn_gate_inp_shexp.weight", 1, h, n, ws);
                require(cublasGemmEx(cp.blas(), CUBLAS_OP_T, CUBLAS_OP_N, 1, n, h, &one, wsh, CUDA_R_16F, h, xhp, CUDA_R_16F, h, &zero,
                                     logits + c.experts, CUDA_R_32F, ld, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS, "fp16 shared-gate GEMM failed: " + prefix);
            } else {
                require(cublasSgemm(cp.blas(), CUBLAS_OP_T, CUBLAS_OP_N, 1, n, h, &one, cp.dense_device(prefix + "ffn_gate_inp_shexp.weight"), h,
                                    x, h, &zero, logits + c.experts, ld) == CUBLAS_STATUS_SUCCESS, "f32 shared-gate GEMM failed: " + prefix);
            }
        } else {
            require(cublasSgemm(cp.blas(), CUBLAS_OP_T, CUBLAS_OP_N, c.experts, n, h, &one, cp.dense_device(prefix + "ffn_gate_inp.weight"), h,
                                x, h, &zero, logits, ld) == CUBLAS_STATUS_SUCCESS, "f32 router GEMM failed: " + prefix);
            require(cublasSgemm(cp.blas(), CUBLAS_OP_T, CUBLAS_OP_N, 1, n, h, &one, cp.dense_device(prefix + "ffn_gate_inp_shexp.weight"), h,
                                x, h, &zero, logits + c.experts, ld) == CUBLAS_STATUS_SUCCESS, "f32 shared-gate GEMM failed: " + prefix);
        }
    } else {  // decode / verify: the F32 router and shared gate read once per call, all tokens in registers
        tqllm_cuda::fn_gemv_f32_tokens_ld(cp.dense_device(prefix + "ffn_gate_inp.weight"), x, logits, c.experts, h, n, c.experts + 1, nullptr,
                                          cp.dense_device(prefix + "ffn_gate_inp_shexp.weight"));
    }
}

// Flash-Next's expert shard (src/experts/expert_parallel.hpp): its banks, and one compute both ranks run on the same rows
// (dedup maps -> gate / up -> SwiGLU -> down, as the one-box branch), with scratch for the largest forward
tqllm::ExpertShard flashnext_expert_shard(const Checkpoint & cp, MixedExpertCache & cache) {
    const auto & c = cp.config; const int h = c.hidden, ff = c.expert_ff; constexpr int DS = tqllm_cuda::kDedupStride;
    tqllm::ExpertShard sh; sh.layers = c.layers; sh.hidden = h; sh.topk = c.topk; sh.max_assignments = 1024;
    sh.can_split = [&cache](int layer) {
        for (int p = 0; p < 3; ++p) if (!cache.bank_mat(layer, p).fmt->has_expert_dedup()) return false;
        return true;
    };
    sh.full_bank = [&cache](int layer, std::vector<int> & slot_of) { return cache.full_bank(layer, slot_of); };
    // built in place (make_shared with the sizes): a Scratch copied from a temporary freed its buffers when the temporary
    // died (the copy kept dangling pointers: an illegal access on the first helped forward)
    struct Scratch {
        Device<int> maps; Device<__nv_bfloat16> eg, eu; Device<__half> ax;
        Scratch(size_t A, size_t ff, size_t ds) : maps(A * (1 + 2 * ds)), eg(A * ff), eu(A * ff), ax(A * ff) {}
        Scratch(const Scratch &) = delete; Scratch & operator=(const Scratch &) = delete;
    };
    const size_t A = size_t(sh.max_assignments);
    PersistentAlloc keep;  // the shard's scratch lives as long as the shard: never the per-step decode arena (an arena
                           // block is reused by the next step: a helped 8-row forward read overwritten maps, 2 of 112 replies)
    auto sc = std::make_shared<Scratch>(A, size_t(ff), size_t(DS));
    const int topk = c.topk;
    sh.compute = [&cache, sc, topk, h, ff](int layer, const __half * x, const int * local, int A, const int * slots, __nv_bfloat16 * y, cudaStream_t s) {
        const Mat mg = cache.bank_mat(layer, 0), mu = cache.bank_mat(layer, 1), md = cache.bank_mat(layer, 2);
        int * slots_p = sc->maps.p, * gu = slots_p + A, * dn = gu + size_t(A) * DS;
        tqllm_cuda::moe_dedup_maps(local, slots, A, topk, slots_p, gu, dn, A, s);
        if (mg.fmt == mu.fmt) mg.fmt->expert_matvec_dedup2(mg, mu, x, sc->eg.p, sc->eu.p, ff, gu, A, s);
        else { mg.fmt->expert_matvec_dedup(mg, x, sc->eg.p, ff, gu, A, s); mu.fmt->expert_matvec_dedup(mu, x, sc->eu.p, ff, gu, A, s); }
        if (md.fmt->has_expert_matvec_rot() && (ff % 128 == 0)) {
            md.fmt->swiglu_bf16_h_rot128(sc->eg.p, sc->eu.p, sc->ax.p, A, ff, s);
            md.fmt->expert_matvec_dedup_rot(md, sc->ax.p, y, h, dn, A, s);
        } else {
            tqllm_cuda::fn_swiglu_bf16_h(sc->eg.p, sc->eu.p, sc->ax.p, int64_t(A) * ff, s);
            md.fmt->expert_matvec_dedup(md, sc->ax.p, y, h, dn, A, s);
        }
    };
    return sh;
}
