// qwen35 engine: MoE host experts (placement by the routing profile, long-prompt layer stages, the routing profile and
// expert-input dumps). The class is declared in qwen35_engine.hpp.
#include <filesystem>
#include "qwen35_engine.hpp"
#include "cuda_compat.hpp"
#include "device_free.hpp"

namespace tqllm {
namespace qwen35_detail {

std::vector<std::vector<char>> Qwen35Engine::moe_placement(const GgufFile & f) {
    const int L = int(cfg.layers), E = int(cfg.expert_count);
    std::vector<std::vector<char>> cold(size_t(L), std::vector<char>(size_t(E), 0));
    if (opt.moe_host_mb <= 0) return cold;
    const std::string path = opt.moe_profile.empty() ? f.path + ".experts" : opt.moe_profile;
    std::ifstream in(path);
    int pl = 0, pe = 0;
    const bool have = bool(in >> pl >> pe);
    if (have && (pl != L || pe != E)) throw std::runtime_error("routing profile " + path + " is for another model");
    std::vector<std::tuple<unsigned long long, int, int>> order;
    unsigned long long total = 0, placed = 0;
    if (!have)  // no profile: the same share of every layer (rank e of each layer before rank e + 1 of any)
        std::fprintf(stderr, "tqllm: no MoE routing profile (%s): host experts spread evenly over the layers (TQLLM_DEBUG=moe_profile:FILE "
                     "writes one, then --moe-profile FILE)\n", path.c_str());
    if (have) moe_prof_counts.assign(size_t(L) * E, 0);
    for (int l = 0; l < L; ++l) for (int e = 0; e < E; ++e) {
        unsigned long long c = 0;
        if (have && !(in >> c)) throw std::runtime_error("truncated routing profile " + path);
        if (have) moe_prof_counts[size_t(l) * E + e] = c;
        order.emplace_back(have ? c : (unsigned long long)(E - 1 - e), l, e); total += c;
    }
    std::stable_sort(order.begin(), order.end());
    const double want = double(opt.moe_host_mb) * 1048576.0;
    // CPU decode experts: the least-routed host experts (marked 2) run on the CPU threads, the rest of the host set (1) is
    // the PCIe set the VRAM cache follows. With a profile the CPU set takes the coldest experts up to a share of the host
    // set's routing (CPU memory reads beside PCIe copies: about 35 vs 22 GB/s on a 5950X + PCIe 4.0 x16, and the cache
    // catches part of the PCIe set); without one, all but twice the cache's MiB. TQLLM_DEBUG=moe_cpu_share:R (0-1) A/B.
    const bool use_cpu = moe_cpu_wanted();
    // adaptive residency (qwen35_rules.hpp res_*): every host expert in the CPU set (the pool decides what the GPU computes),
    // and every layer keeps at least one VRAM expert (the split needs a VRAM set). TQLLM_DEBUG=moe_resident:0 A/B: the
    // static CPU set (moe_cpu_share).
    res.on = tqllm::qwen35::moe_resident_on(use_cpu, nslots, tqllm::debug_on("moe_resident") && tqllm::debug_int("moe_resident") == 0);
    const double share = res.on ? 1.0 : tqllm::qwen35::moe_cpu_share(tqllm::debug_cstr("moe_cpu_share"));
    double bytes = 0, cpu_bytes = 0; int n = 0, ncpu = 0;
    unsigned long long cpu_placed = 0, host_mass = 0;
    std::vector<double> eb_of(size_t(L), 0.0);
    for (int l = 0; l < L; ++l) {
        const auto p = "blk." + std::to_string(l) + ".";
        for (const char * w : {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"})
            eb_of[size_t(l)] += double(gt(f, p + w).bytes) / E;
    }
    std::vector<char> pick(order.size(), 0);
    std::vector<int> host_of(size_t(L), 0);
    {
        double b = 0;
        for (size_t i = 0; i < order.size() && b < want; ++i) {
            const int l = std::get<1>(order[i]);
            if (res.on && host_of[size_t(l)] + 1 >= E) continue;  // the layer's last VRAM expert stays
            pick[i] = 1, ++host_of[size_t(l)];
            b += eb_of[size_t(l)], host_mass += std::get<0>(order[i]);
        }
    }
    const double pcie_bytes = 2.0 * double(std::max(0L, opt.moe_cache_mb)) * 1048576.0;
    for (size_t i = 0; i < order.size(); ++i) {
        if (!pick[i]) continue;
        const auto & [c, l, e] = order[i];
        const double eb = eb_of[size_t(l)];
        bytes += eb;
        const bool on_cpu = use_cpu && (res.on || (have && total ? double(cpu_placed) < share * double(host_mass) : cpu_bytes < want - pcie_bytes));
        if (on_cpu) cpu_bytes += eb, cpu_placed += c, ++ncpu;
        cold[size_t(l)][size_t(e)] = on_cpu ? 2 : 1; placed += c; ++n;
    }
    std::fprintf(stderr, "tqllm: MoE experts in host memory: %d of %d (%.0f MiB), %.1f %% of the profiled routing (%s)\n", n, L * E,
                 bytes / 1048576.0, total ? 100.0 * double(placed) / double(total) : 0.0, path.c_str());
    if (ncpu)
        std::fprintf(stderr, "tqllm: MoE decode experts on the CPU: %d (%.0f MiB), %.1f %% of the profiled routing (%.0f %% of the host set's)\n",
                     ncpu, cpu_bytes / 1048576.0, total ? 100.0 * double(cpu_placed) / double(total) : 0.0,
                     host_mass ? 100.0 * double(cpu_placed) / double(host_mass) : 0.0);
    return cold;
}

void Qwen35Engine::pf_issue(int li, int b) {
    const auto & L = layer[size_t(li)];
    ck(cudaStreamWaitEvent(pf_copy, pf_used[b], 0));  // the layer that held this stage is done with it
    if (pf_buf[1] == pf_buf[0]) ck(cudaStreamWaitEvent(pf_copy, pf_used[b ^ 1], 0));  // one stage: the previous layer held it
    char * dst[tqllm_cuda::kMoeStageSpans];
    pf_dst(li, b, dst);
    const Mat * m3[3] = {&L.cx_gate, &L.cx_up, &L.cx_down};
    if (res.on && res.stage_pool >= 0 && moe_cache_of[size_t(li)] >= 0) {  // resident experts from their pool slots, the rest from host
        const auto & P = moe_cache[size_t(moe_cache_of[size_t(li)])];
        const int * tab = res.book.table.data() + moe_cold_base[size_t(li)];
        const char * host[tqllm_cuda::kMoeStageSpans] = {}, * pool[tqllm_cuda::kMoeStageSpans] = {};
        long long per[tqllm_cuda::kMoeStageSpans] = {}, stride[tqllm_cuda::kMoeStageSpans] = {};
        for (int j = 0; j < 3; ++j) {
            const Mat * m = m3[j];
            const long long rows = m->rows / L.n_cold;
            host[2 * j] = static_cast<const char *>(m->p), pool[2 * j] = P.buf[2 * j], stride[2 * j] = P.bytes[2 * j];
            per[2 * j] = rows * (long long)m->fmt->row_bytes(m->cols);
            if (m->aux) {
                host[2 * j + 1] = static_cast<const char *>(m->aux), pool[2 * j + 1] = P.buf[2 * j + 1], stride[2 * j + 1] = P.bytes[2 * j + 1];
                per[2 * j + 1] = rows * (long long)m->fmt->aux_row_bytes(m->cols);
            }
        }
        // only the non-resident experts are staged (one copy per run of consecutive cold indices); the grouped GEMM reads
        // the resident ones from their pool slots (ffn_block, moe_res_take): ~250 MB less per layer and chunk than
        // staging every host expert, and no device-to-device copies on the copy engine
        std::vector<tqllm::qwen35::ResStageRun> runs;
        for (const auto & u : tqllm::qwen35::res_stage_runs(tab, L.n_cold)) if (u.slot < 0) runs.push_back(u);
        const uint64_t hb = tqllm::qwen35::res_stage_issue(runs, tqllm_cuda::kMoeStageSpans, dst, host, pool, per, stride,
                                                           [&](char * d, const char * src, size_t n) {
                                                               ck(cudaMemcpyAsync(d, src, n, cudaMemcpyDefault, pf_copy));
                                                           });
        uint64_t all = 0;
        for (long long x : per) all += uint64_t(x) * uint64_t(L.n_cold);
        res.stage_host_b += hb, res.stage_pool_b += all - hb;  // pool: read in place from the slots
        ck(cudaEventRecord(pf_copied[b], pf_copy));
        pf_layer[b] = li;
        return;
    }
    for (int j = 0; j < 3; ++j) {
        const Mat * m = m3[j];
        ck(cudaMemcpyAsync(dst[2 * j], m->p, size_t(m->rows) * m->fmt->row_bytes(m->cols), cudaMemcpyDefault, pf_copy));
        if (m->aux) ck(cudaMemcpyAsync(dst[2 * j + 1], m->aux, size_t(m->rows) * m->fmt->aux_row_bytes(m->cols), cudaMemcpyDefault, pf_copy));
    }
    ck(cudaEventRecord(pf_copied[b], pf_copy));
    pf_layer[b] = li;
}

void Qwen35Engine::pf_dst(int li, int b, char ** dst) const {
    if (res.stage_pool >= 0) {  // adaptive residency: stage b is pool slots [slot0 + b z, slot0 + (b + 1) z), span by span
        const auto & c = moe_cache[size_t(res.stage_pool)];
        const int bb = pf_buf[1] == pf_buf[0] ? 0 : b;
        for (int j = 0; j < tqllm_cuda::kMoeStageSpans; ++j)
            dst[j] = c.buf[j] ? c.buf[j] + size_t(res.stage_slot0 + bb * res.stage_z) * size_t(c.bytes[j]) : nullptr;
        return;
    }
    const auto & L = layer[size_t(li)];
    char * at = pf_buf[b];
    const Mat * m3[3] = {&L.cx_gate, &L.cx_up, &L.cx_down};
    for (int j = 0; j < 3; ++j) {
        const Mat * m = m3[j];
        dst[2 * j] = at;
        at += (size_t(m->rows) * m->fmt->row_bytes(m->cols) + 255) / 256 * 256;
        dst[2 * j + 1] = m->aux ? at : nullptr;
        if (m->aux) at += (size_t(m->rows) * m->fmt->aux_row_bytes(m->cols) + 255) / 256 * 256;
    }
}

void Qwen35Engine::pf_finish() {  // after a staged prompt
    pf_stage_on = false;
    pf_release();
}

void Qwen35Engine::pf_release() {  // the cache's VRAM holds stage bytes, so the cache starts empty
    if (!pf_cache_dirty) return;
    pf_cache_dirty = false;
    pf_need_sync = true;  // the next stage copy waits for what the stream reads from the cache until then
    ck(cudaStreamWaitEvent(stream, pf_copied[0], 0));
    ck(cudaStreamWaitEvent(stream, pf_copied[1], 0));  // a prefetch for the next chunk may still be landing
    pf_layer[0] = pf_layer[1] = -1;
    if (res.on) return;  // the stage slots were unmapped when the prompt began (res_begin); the rest of the pool is intact
    if (moe_cache_table.p) {
        int total = 0;
        for (const auto & L : layer) total += std::max(0, L.n_cold);
        ck(cudaMemsetAsync(moe_cache_table.p, 0xff, size_t(std::max(1, total)) * sizeof(int), stream));
    }
    for (auto & c : moe_cache) {
        if (!c.slots) continue;
        ck(cudaMemsetAsync(c.key.p, 0xff, size_t(c.slots) * sizeof(int), stream));
        ck(cudaMemsetAsync(c.ref.p, 0, size_t(c.slots) * sizeof(int), stream));
        ck(cudaMemsetAsync(c.hand.p, 0, sizeof(int), stream));
    }
}

// TQLLM_DEBUG=moe_dump:DIR[@L]: append each MoE layer's expert inputs (x: [n][H] half, ids: [n][K] int, act: [n][K(+1)][FE]
// half) to DIR/l<layer>.<what>.bin, for calibrating expert quantization. Prefill chunks, uncaptured launches only; a debug tool.
void Qwen35Engine::moe_dump(long layer, const char * what, const void * dev, size_t bytes, int n) {
    static const std::string * spec = tqllm::debug_value("moe_dump");
    if (!spec || spec->empty() || n <= NVER) return;
    static const tqllm::DirLayer dl = tqllm::debug_dir_layer(*spec);
    if (dl.layer >= 0 && layer != dl.layer) return;
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    ck(cudaStreamIsCapturing(stream, &cs));
    if (cs != cudaStreamCaptureStatusNone) return;
    std::vector<char> h(bytes);
    ck(cudaMemcpyAsync(h.data(), dev, bytes, cudaMemcpyDeviceToHost, stream));
    sync_ck();
    const std::string path = dl.dir + "/l" + std::to_string(layer) + "." + what + ".bin";
    if (FILE * f = std::fopen(path.c_str(), "ab")) { std::fwrite(h.data(), 1, bytes, f); std::fclose(f); }
}

void Qwen35Engine::moe_profile_write() {
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    ck(cudaStreamIsCapturing(stream, &cs));
    if (cs != cudaStreamCaptureStatusNone) return;
    const size_t n = size_t(cfg.layers) * cfg.expert_count;
    std::vector<unsigned long long> c(n);
    ck(cudaMemcpyAsync(c.data(), moe_prof.p, n * 8, cudaMemcpyDeviceToHost, stream));
    ck(cudaStreamSynchronize(stream));
    const std::string tmp = moe_prof_path + ".tmp";
    if (FILE * o = std::fopen(tmp.c_str(), "w")) {
        std::fprintf(o, "%u %u\n", unsigned(cfg.layers), unsigned(cfg.expert_count));
        for (size_t i = 0; i < n; ++i) std::fprintf(o, "%llu%c", c[i], (i + 1) % cfg.expert_count ? ' ' : '\n');
        std::fclose(o); std::rename(tmp.c_str(), moe_prof_path.c_str());
    }
}

}  // namespace qwen35_detail
}  // namespace tqllm
