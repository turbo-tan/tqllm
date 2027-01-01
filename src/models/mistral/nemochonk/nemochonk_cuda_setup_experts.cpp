#include "nemochonk_cuda_impl.hpp"

#include "device_free.hpp"
#include "device_free_cuda.hpp"
#include "expert_bank_plan.hpp"
#include "host_pinned_chunk.hpp"
#include "os_file.hpp"
#include "quant_kernels.cuh"
#include "split_fit_hint.hpp"
#include "stacked_experts.hpp"
#include "tp_comm.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <map>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <tuple>

namespace tqllm {
namespace {

size_t tensor_elements(const GgufTensor & t) {
    return std::accumulate(t.ne.begin(), t.ne.end(), size_t(1), std::multiplies<>());
}

}  // namespace

size_t NemoChonkCuda::setup_experts(const GgufFile & g, size_t budget, size_t keep_free, size_t host_avail,
                                    SplitFitHint * fit_hint) {
    // Model-wide check before the n_local_moe == 0 early return so lockstep policies (copy_index_on) match on all ranks.
    model_fitq2_or_x3_experts = false;
    auto check_fitq2_or_x3 = [&](const std::string & up_name, const std::string & dn_name) {
        for (const auto & name : {up_name, dn_name}) {
            const auto it = g.tensors.find(name);
            if (it != g.tensors.end() &&
                (it->second.type == GGML_FITQ2_EXPS || it->second.type == GGML_X3)) {
                model_fitq2_or_x3_experts = true;
                return;
            }
        }
    };
    for (int blk = 0; blk < cfg.n_layer && !model_fitq2_or_x3_experts; ++blk) {
        if (!cfg.layers[size_t(blk)].has_moe) continue;
        check_fitq2_or_x3(nemochonk_tensor_name(cfg, blk, NemoChonkRole::FfnUpExps),
                          nemochonk_tensor_name(cfg, blk, NemoChonkRole::FfnDownExps));
    }
    if (!model_fitq2_or_x3_experts && mtp_enabled && cfg.has_mtp) {
        check_fitq2_or_x3(nemochonk_mtp_tensor_name(cfg, NemoChonkRole::FfnUpExps),
                          nemochonk_mtp_tensor_name(cfg, NemoChonkRole::FfnDownExps));
    }
    // Account for mandatory lazy runtime buffers (GDP verify snapshots + initial DSA indexer scores) upfront;
    // indexer growth above kNemoChonkLazyKvInitRows shares lazy_kv_unmapped_b (+47 MiB/GPU permanent bank VRAM).
    size_t lazy_vram_reserve = 0, lazy_idx_unmapped_b = 0;
    if (!gdp_states.empty()) lazy_vram_reserve += gdp_states.size() * gdp_verify_snapshot_bytes_per_layer(cfg);
    if (!attn_caches.empty() && capacity > uint32_t(cfg.idx_top_k)) {
        const size_t max_idx_rows = size_t(std::min(chunk, kNemoChonkIdxChunk));
        const uint32_t init_r = (dsa_kv.lazy() || dsa_ik_kv.lazy()) ? std::min<uint32_t>(capacity, uint32_t(kNemoChonkLazyKvInitRows)) : capacity;
        lazy_vram_reserve += max_idx_rows * size_t(init_r) * sizeof(float);
        if (capacity > init_r) lazy_idx_unmapped_b = max_idx_rows * size_t(capacity - init_r) * sizeof(float);
    }
    const size_t lazy_kv_unmapped_b =
        (dsa_kv.full_bytes() - dsa_kv.mapped_bytes()) + (dsa_ik_kv.full_bytes() - dsa_ik_kv.mapped_bytes()) + lazy_idx_unmapped_b;
    // Exact KV + indexer-scores byte cost at candidate context `c`, including 2 MiB VMM granule rounding above 16K rows.
    const uint64_t vmm_gran = (kv_memory && kv_memory->granule() > 0) ? uint64_t(kv_memory->granule()) : 0u;
    auto kv_bytes_for = [&](uint32_t c) -> uint64_t {
        if (attn_caches.empty() || c == 0) return 0;
        const uint64_t c_chunk = std::min<uint64_t>(c, uint64_t(chunk));
        const uint64_t max_idx_rows = (c > uint32_t(cfg.idx_top_k)) ? std::min<uint64_t>(c_chunk, uint64_t(kNemoChonkIdxChunk)) : 0u;
        const uint64_t n_attn = uint64_t(attn_caches.size());
        const uint64_t kv_row_b = uint64_t(cfg.head_dim) * sizeof(__nv_bfloat16);
        const uint64_t ik_row_b = uint64_t(cfg.idx_head_dim) * sizeof(__nv_bfloat16);
        return nemochonk_kv_plane_bytes(c, n_attn, kv_row_b, kv_row_b, vmm_gran) +
               nemochonk_kv_plane_bytes(c, n_attn, ik_row_b, 0u, vmm_gran) +
               max_idx_rows * uint64_t(c) * sizeof(float);
    };
    if (n_local_moe == 0) {
        if (fit_hint) {
            const uint64_t need_bytes = uint64_t(keep_free) + uint64_t(lazy_vram_reserve) + uint64_t(lazy_kv_unmapped_b) +
                                        uint64_t(a8_dense_ws_bytes) + uint64_t(a8_shared_act_bytes);
            const uint32_t bound = fit_ctx_from_kv_cost(capacity, device_free_bytes(), need_bytes, kv_bytes_for);
            fit_hint->tier_fit_ctx = bound;
            fit_hint->no_tier_fit_ctx = bound;
        }
        finalize_a8_workspaces();
        return lazy_vram_reserve + lazy_kv_unmapped_b;
    }

    struct ExpertProj {
        const MappedGguf * map = nullptr;
        std::shared_ptr<os::ReadFile> raw_file;
        std::function<std::vector<char>(uint64_t)> make_slice;
        std::function<void(uint64_t, char *, size_t, bool)> read_slice_body;
        std::function<void(uint64_t, int, int, char *, size_t, bool)> read_slice_part;
        std::function<void(uint64_t, uint64_t, uint64_t, char *, size_t, bool)> read_slice_rows;
        std::string name;
        uint32_t type = 0;
        const WeightFormat * wf = nullptr;
        int rows = 0, cols = 0;
        size_t stride = 0, aux_stride = 0, dst_off = 0;
        std::shared_ptr<const std::vector<uint8_t>> slice_layouts;  // padded slots: each expert's trellis width
        bool down_col_major = false;
        uint8_t row_gran = 0;  // 0 = whole projection; 64 (up) / 128 (down) = MXFP4 row-slice granularity
    };

    std::vector<size_t> slot_bytes(size_t(n_local_moe), 0);
    moe_ff.assign(size_t(n_local_moe), cfg.ff_exp_default);
    moe_a8_in_desc.assign(size_t(n_local_moe), Mat{});
    moe_is_a8.assign(size_t(n_local_moe), 0);
    moe_a8_fmts.assign(size_t(n_local_moe), {nullptr, nullptr});
    fitq2_experts = false;
    x3_experts = false;
    moe_res_first_eligible.assign(size_t(n_local_moe), 0);
    moe_tensor_names.assign(size_t(n_local_moe), {});
    moe_disk_order.assign(size_t(n_local_moe), {});
    bulk_warming_flag = std::make_shared<std::atomic<bool>>(false);
    auto projs = std::make_shared<std::vector<std::array<ExpertProj, 3>>>(size_t(n_local_moe));
    std::map<std::string, const MappedGguf *> shard;
    std::map<std::string, std::shared_ptr<os::ReadFile>> shard_raw;
    std::vector<std::tuple<const WeightFormat *, int, int, size_t>> warmed;
    bool tier_ok = true;
    bool any_float_experts = false;
    bool any_a8_experts = false;
    bool any_unbuffered_make_slice = false;

    auto setup_one_moe = [&](NemoChonkLayer & lw, const std::string & up_name, const std::string & dn_name) {
        const int mi = lw.moe_idx;
        moe_tensor_names[size_t(mi)] = {up_name, dn_name};
        const auto & tu = g.tensors.at(up_name);
        const auto & td = g.tensors.at(dn_name);
        moe_ff[size_t(mi)] = int(tu.ne[1]);

        const WeightFormat * wfu = nullptr;
        const WeightFormat * wfd = nullptr;
        size_t stu = 0, axu = 0, std_ = 0, axd = 0;
        const bool all_f32 = (tu.type == GGML_F32 && td.type == GGML_F32);
        const bool can_bank = !all_f32 &&
                              expert_proj_layout(tu, wfu, stu, axu) &&
                              expert_proj_layout(td, wfd, std_, axd);

        if (all_f32) {
            auto load_f32_exp = [&](const GgufTensor & t) -> Mat {
                const auto raw = g.read(t);
                const size_t ne = tensor_elements(t);
                return {upload(raw.data(), raw.size()), GGML_F32, int(ne / size_t(t.ne[0])), int(t.ne[0])};
            };
            lw.float_experts[0] = load_f32_exp(tu);
            lw.float_experts[1] = load_f32_exp(td);
            any_float_experts = true;
            return;
        }
        if (!can_bank) {
            throw std::runtime_error("nemochonk: unsupported routed expert weight layout for " +
                                     up_name + " / " + dn_name + " (GGML types " +
                                     std::to_string(tu.type) + ", " + std::to_string(td.type) +
                                     "; routed experts require a supported quantized expert format or all-F32)");
        }

        auto bind_proj = [&](int p, const std::string & tname, const GgufTensor & t,
                             const WeightFormat * wf, size_t st, size_t ax) {
            const int cols = int(t.ne[0]), rows = int(t.ne[1]);
            const auto wkey = std::make_tuple(wf, rows, cols, st);
            if (std::find(warmed.begin(), warmed.end(), wkey) == warmed.end()) {
                wf->warm_expert_bank(rows, cols, st);
                warmed.push_back(wkey);
            }
            if (t.slot_bytes) {
                if (!t.slice_layouts || !t.read_slice_body)
                    throw std::runtime_error("nemochonk: " + tname + " has padded expert slots without a slot reader");
                for (size_t e = 0; e < t.slice_layouts->size(); ++e)
                    if (!wf->expert_layout_supported((*t.slice_layouts)[e]))
                        throw std::runtime_error(t.type == GGML_FITQ2_EXPS
                            ? ("nemochonk: expert " + std::to_string(e) + " of " + tname +
                               " has unsupported FITQ2 layout " + std::to_string(unsigned((*t.slice_layouts)[e])))
                            : ("nemochonk: expert " + std::to_string(e) + " of " + tname + " is stored at " +
                               std::to_string((*t.slice_layouts)[e] * (t.type == GGML_X3 ? 0.5 : 1.0)).substr(0, 4) +
                               " bits per weight, a width this build has no expert kernels for"));
                padded_expert_fmt = wf;
            }
            if (!t.file.empty()) experts_file = t.file;
            else if (experts_file.empty()) experts_file = g.path;
            auto & ep = (*projs)[size_t(mi)][size_t(p)];
            ep = {};
            if (t.make_slice) {
                ep.make_slice = t.make_slice;
                ep.read_slice_body = t.read_slice_body;
                ep.read_slice_part = t.read_slice_part;
                ep.read_slice_rows = t.read_slice_rows;
                if (!ep.read_slice_body) any_unbuffered_make_slice = true;
            } else {
                const std::string & path = t.file.empty() ? g.path : t.file;
                auto & m = shard[path];
                if (!m) {
                    maps.push_back(std::make_unique<MappedGguf>(path));
                    m = maps.back().get();
                }
                ep.map = m;
                auto & rf = shard_raw[path];
                if (!rf) {
                    rf = std::make_shared<os::ReadFile>(path);
                    if (rf->ok()) rf->advise_random();
                }
                ep.raw_file = rf;
            }
            if (!wf->has_load_into() || (!ep.map && !ep.make_slice)) tier_ok = false;
            ep.name = tname;
            ep.type = t.type;
            ep.wf = wf;
            ep.rows = rows;
            ep.cols = cols;
            ep.stride = st;
            ep.aux_stride = ax;
            ep.dst_off = slot_bytes[size_t(mi)];
            ep.slice_layouts = t.slice_layouts;
            slot_bytes[size_t(mi)] += st + ax;
        };

        // p = 0 (gate) intentionally empty for 2-matrix NemoChonk MoE; p = 1 (up), p = 2 (down).
        bind_proj(1, up_name, tu, wfu, stu, axu);
        bind_proj(2, dn_name, td, wfd, std_, axd);
        if (tu.slice_disk_order && tu.slice_disk_order->size() == size_t(cfg.n_expert)) {
            moe_disk_order[size_t(mi)] = tu.slice_disk_order;
        }
        if (tu.type == GGML_X3 || td.type == GGML_X3) x3_experts = true;
        if (tu.type == GGML_FITQ2_EXPS || td.type == GGML_FITQ2_EXPS) fitq2_experts = true;
        const bool u_a8 = wfu && wfu->has_expert_a8();
        const bool d_a8 = wfd && wfd->has_expert_a8();
        if (u_a8 || d_a8) {
            any_a8_experts = true;
            moe_a8_fmts[size_t(mi)] = {u_a8 ? wfu : nullptr, d_a8 ? wfd : nullptr};
            if (u_a8 && d_a8) moe_is_a8[size_t(mi)] = 1;
            const size_t dot = up_name.rfind("ffn_up_exps.weight");
            if (dot != std::string::npos && u_a8) {
                const auto it_in = g.kv.find("tqllm.a8." + up_name.substr(0, dot) + "gate_input");
                if (it_in != g.kv.end() && !it_in->second.str.empty()) {
                    const std::vector<char> raw(it_in->second.str.begin(), it_in->second.str.end());
                    const Upload put_a8 = [this](const void * data, size_t bytes) { return upload(data, bytes); };
                    moe_a8_in_desc[size_t(mi)] = wfu->load_a8_input(raw, cfg.moe_latent_dim, put_a8, s());
                }
            }
        }
        const WeightFormat * rfu = wfu ? wfu->runtime_expert_format() : nullptr;
        const WeightFormat * rfd = wfd ? wfd->runtime_expert_format() : nullptr;
        if (prefill_int8_opt != 0 &&
            ((rfu && tqllm_cuda::mmq_supports(rfu->expert_kernel_id(), int(tu.ne[0]))) ||
             (rfd && tqllm_cuda::mmq_supports(rfd->expert_kernel_id(), int(td.ne[0]))))) {
            any_mmq_experts = true;
        }
        moe_res_first_eligible[size_t(mi)] =
            (expert_gemm_eligible(rfu) && expert_gemm_eligible(rfd)) ? 1 : 0;
    };

    for (int blk = lo; blk < hi; ++blk) {
        auto & lw = local[size_t(blk - lo)];
        if (!lw.has_moe) continue;
        setup_one_moe(lw, nemochonk_tensor_name(cfg, blk, NemoChonkRole::FfnUpExps),
                      nemochonk_tensor_name(cfg, blk, NemoChonkRole::FfnDownExps));
    }
    if (mtp.loaded) {
        setup_one_moe(mtp.layer, nemochonk_mtp_tensor_name(cfg, NemoChonkRole::FfnUpExps),
                      nemochonk_mtp_tensor_name(cfg, NemoChonkRole::FfnDownExps));
    }

    if (any_float_experts) {
        const size_t C = size_t(chunk);
        const size_t K = size_t(cfg.n_expert_used);
        const size_t F = size_t(cfg.max_ff_exp());
        const size_t L = size_t(cfg.moe_latent_dim);
        expert_up_f = alloc<float>(C * K * F);
        expert_act_f = alloc<float>(C * K * F);
        routed_lat_f = alloc<float>(C * K * L);
    }
    finalize_a8_workspaces();

    int coherent = 0, unified = 0;  // unified: GPU and CPU share one memory (GB10)
    {
        int dev = 0;
        if (cudaGetDevice(&dev) == cudaSuccess) {
            if (cudaDeviceGetAttribute(&coherent, cudaDevAttrPageableMemoryAccessUsesHostPageTables, dev) != cudaSuccess) coherent = 0;
            if (cudaDeviceGetAttribute(&unified, cudaDevAttrIntegrated, dev) != cudaSuccess) unified = 0;
        }
    }
    const size_t slot_total = std::accumulate(slot_bytes.begin(), slot_bytes.end(), size_t(0));
    keep_free = nemochonk_effective_keep_free(keep_free, unified != 0, slot_total * size_t(cfg.n_expert));
    bank_keep_free = keep_free;
    unified_memory = nemochonk_unified_plan(unified != 0, slot_total * size_t(cfg.n_expert));
    bank_budget_explicit = (budget > 0);
    if (!slot_total) return lazy_vram_reserve + lazy_kv_unmapped_b;

    // Warm MMQ runtime state before measuring free VRAM so its module allocations do not eat into keep_free.
    if (any_mmq_experts) tqllm_cuda::mmq_warm();

    if (x3_experts || any_a8_experts) {
        const size_t x3_ints = x3_experts ? (size_t(cfg.n_expert) * size_t(kNemoChonkCpuSmallMax)) : 0u;
        const size_t a8_ints = any_a8_experts ? (size_t(cfg.n_expert_used) * size_t(kNemoChonkCpuSmallMax)) : 0u;
        x3_dedup_slice_ints = std::max(x3_ints, a8_ints);
        x3_dedup_groups_h = alloc_host<int>(size_t(kX3DedupRing) * x3_dedup_slice_ints);
        for (auto & f : x3_dedup_up) f = CopyFence(kSleepingWait);
    }

    const size_t n_banked = size_t(std::count_if(slot_bytes.begin(), slot_bytes.end(), [](size_t b) { return b != 0; }));
    const size_t padding = n_banked * kExpertBankMaxPadding + lazy_vram_reserve;

    // total_all_experts_b: in the RAM tier (compact per-expert sum for mixed-code FITQ2, widest slot otherwise);
    // bank_all_experts_b: in full VRAM banks
    size_t max_slot_b = 0, total_all_experts_b = 0, bank_all_experts_b = 0, min_bank = 0;
    moe_bank.assign(slot_bytes.size(), {});
    std::vector<std::shared_ptr<const SizedSlots>> layer_ht_sized(slot_bytes.size());
    bool any_ht_sized = false;
    for (size_t mi = 0; mi < slot_bytes.size(); ++mi) {
        const size_t sb = slot_bytes[mi];
        if (!sb) continue;
        const auto & up = (*projs)[mi][1], & dn = (*projs)[mi][2];
        moe_bank[mi].slot = sb;
        if (!up.aux_stride && !dn.aux_stride)
            moe_bank[mi].sized = nemochonk_sized_slots(g.tensors.at(up.name), g.tensors.at(dn.name), up.stride, dn.stride,
                                                       cfg.n_expert, cfg.n_expert_used);
        if (moe_bank[mi].sized && up.type == GGML_FITQ2_EXPS && dn.type == GGML_FITQ2_EXPS) {
            layer_ht_sized[mi] = moe_bank[mi].sized;
            any_ht_sized = true;
        }
        max_slot_b = std::max(max_slot_b, sb);
        total_all_experts_b += layer_ht_sized[mi] ? layer_ht_sized[mi]->bytes(cfg.n_expert) : (sb * size_t(cfg.n_expert));
        bank_all_experts_b += moe_bank[mi].at(cfg.n_expert);
        min_bank += moe_bank[mi].at(cfg.n_expert_used);
    }
    const auto in_host_bytes = [=](size_t vram) { return size_t(nemochonk_vram_in_host_bytes(vram, bank_all_experts_b, total_all_experts_b)); };
    moe_slot_bytes = slot_bytes;
    max_moe_slot_bytes = max_slot_b;
    host_tier_total_experts_b = total_all_experts_b;

    size_t model_all_experts_b = 0;
    size_t first_model_slot_b = 0;
    bool all_model_slots_uniform = true;
    auto add_model_experts = [&](const std::string & up_name, const std::string & dn_name) {
        const auto itu = g.tensors.find(up_name);
        const auto itd = g.tensors.find(dn_name);
        if (itu == g.tensors.end() || itd == g.tensors.end()) return;
        if (itu->second.type == GGML_F32 && itd->second.type == GGML_F32) return;
        const WeightFormat * wfu = nullptr;
        const WeightFormat * wfd = nullptr;
        size_t stu = 0, axu = 0, std_ = 0, axd = 0;
        if (expert_proj_layout(itu->second, wfu, stu, axu) && expert_proj_layout(itd->second, wfd, std_, axd)) {
            const size_t sb = stu + axu + std_ + axd;
            std::shared_ptr<const SizedSlots> msz;
            if (!axu && !axd && itu->second.type == GGML_FITQ2_EXPS && itd->second.type == GGML_FITQ2_EXPS)
                msz = nemochonk_sized_slots(itu->second, itd->second, stu, std_, cfg.n_expert, cfg.n_expert_used);
            model_all_experts_b += msz ? msz->bytes(cfg.n_expert) : (sb * size_t(cfg.n_expert));
            if (msz) all_model_slots_uniform = false;
            if (!first_model_slot_b) first_model_slot_b = sb;
            else if (sb != first_model_slot_b) all_model_slots_uniform = false;
        }
    };
    for (int blk = 0; blk < cfg.n_layer; ++blk) {
        if (!cfg.layers[size_t(blk)].has_moe) continue;
        add_model_experts(nemochonk_tensor_name(cfg, blk, NemoChonkRole::FfnUpExps),
                          nemochonk_tensor_name(cfg, blk, NemoChonkRole::FfnDownExps));
    }
    if (mtp_enabled && cfg.has_mtp) {
        add_model_experts(nemochonk_mtp_tensor_name(cfg, NemoChonkRole::FfnUpExps),
                          nemochonk_mtp_tensor_name(cfg, NemoChonkRole::FfnDownExps));
    }
    size_t model_total_b = 0;
    for (const auto & kv : g.tensors) model_total_b += size_t(kv.second.bytes);
    host_tier_model_experts_b = model_all_experts_b;
    host_tier_model_total_b = model_total_b;
    host_tier_dropped_b = 0;

    HostTierEnv ht_env = read_host_tier_env("nemochonk");

    // Reserve CUDA host-mapping page-table VRAM (~4 MiB/GiB of pinned host tier) + CPU-lane buffers upfront
    // so lazy bank growth and fit_host_tier() never push free VRAM below keep_free (or the process above --vram-budget).
    const size_t free_vram = device_free_bytes();
    const size_t avail_for_bank_full =
        budget > 0 ? budget
                   : (free_vram > keep_free + padding + lazy_kv_unmapped_b
                          ? free_vram - keep_free - padding - lazy_kv_unmapped_b
                          : 0);
    const bool likely_partial = avail_for_bank_full < bank_all_experts_b;
    size_t tier_chunk_b = std::min(kNemoChonkHostTierChunk,
                                   std::max(size_t(16) << 20, total_all_experts_b));
    // Eliminate dead tail bytes per elastic chunk when all banked layers share one uniform expert slot size
    // (e.g. Flash 422B MXFP4 11.156 MiB/expert -> 45 blocks = 502.03 MiB vs 512 MiB, saving ~1.95 GiB pinned RAM).
    if (tier_ok && max_slot_b > 0 && !any_ht_sized) {
        bool homogeneous = true;
        for (size_t sb : slot_bytes) {
            if (sb && sb != max_slot_b) { homogeneous = false; break; }
        }
        if (homogeneous && tier_chunk_b >= max_slot_b) {
            const size_t packed = (tier_chunk_b / max_slot_b) * max_slot_b;
            const size_t aligned = (packed + 4095u) & ~size_t(4095u);
            if (aligned <= tier_chunk_b && aligned >= max_slot_b) tier_chunk_b = aligned;
        }
    }
    const double max_tier_class_ratio = any_ht_sized ? 1.05 : (fitq2_experts ? kHostTierDefaultCoalesceRatio : 1.0);
    const size_t min_class_blocks = size_t(std::max(cfg.n_expert_used * 2, 32));
    const size_t min_total_blocks = size_t(std::max(cfg.n_expert_used * n_local_moe, 64));
    HostExpertTier::ChunkPack init_pack{};
    if (tier_ok) {
        init_pack = HostExpertTier::pack_chunk(slot_bytes, tier_chunk_b, 0, {}, max_tier_class_ratio, 0, layer_ht_sized);
        for (size_t mi = 0; mi < slot_bytes.size(); ++mi) {
            if (slot_bytes[mi] && init_pack.per_layer[mi] <= 0) {
                tier_ok = false;
                break;
            }
        }
    }
    host_tier_min_viable_chunks = tier_ok
        ? host_tier_min_chunks_for_classes(min_total_blocks, size_t(init_pack.total_blocks),
                                           init_pack.per_class, init_pack.class_expert_counts, min_class_blocks)
        : std::numeric_limits<int>::max();

    const int local_ranks = std::max(1, tp ? tp->local_ranks() : 1);
    const int world_ranks = std::max(local_ranks, tp ? tp->world() : 1);
    const bool direct_io_ok = host_tier_os_direct_io_supported() && !any_unbuffered_make_slice;
    const bool model_exceeds_ram =
        host_ram_bytes() > 0 && std::max(model_all_experts_b, model_total_b) > host_ram_bytes();
    const bool high_ht_cap =
        nemochonk_host_tier_high_cap(uint64_t(model_all_experts_b), uint64_t(model_total_b), uint64_t(host_ram_bytes()));
    HostTierPlan ht_plan{};
    size_t cpu_lane_dev_vram = 0;
    size_t transient_scratch_vram = 0;
    size_t down_trans_vram = 0;
    int transient_slots = 0;
    cpu_pf_max_asg = nemochonk_cpu_pf_max_asg(pf_chunk, cfg.n_expert_used, kNemoChonkCpuSmallMax);
    // Reserve 16 MiB post-plan CUDA allocator/stream slack so bank/CPU-lane/scratch allocations below
    // never push device_free_bytes() - planned_exp below keep_free and trigger false --fit retries.
    constexpr size_t kPostPlanVramSlack = size_t(16) << 20;
    const int cpu_threads = HostTierCpuExec::default_threads();
    if (unified && ht_env.mode == HostTierEnv::Auto && is_wsl()) ht_env.mode = HostTierEnv::Off;  // as on every card in WSL
    if (unified && ht_env.mode != HostTierEnv::Off) {
        const size_t side_b = cpu_pf_max_asg * (size_t(cfg.moe_latent_dim) * sizeof(__nv_bfloat16) + sizeof(int)) + max_slot_b +
                              kPostPlanVramSlack +
                              (avail_for_bank_full / 2u >> 30) * host_pinned_pt_bytes_per_gib(uint64_t(avail_for_bank_full));
        ht_env.cap_bytes = nemochonk_unified_tier_cap(avail_for_bank_full, min_bank,
                                                      ht_env.mode == HostTierEnv::CapGiB ? ht_env.cap_bytes : 0u, side_b);
        ht_env.mode = ht_env.cap_bytes ? HostTierEnv::CapGiB : HostTierEnv::Off;
    }
    HostTierCpuWidths padded_widths;  // over every padded layer: one CPU timing for the model, not one per layer
    {
        std::vector<uint8_t> up, dn;
        for (const auto & pr : *projs) {
            if ((pr[1].type != GGML_X3 && pr[2].type != GGML_X3) || (!pr[1].slice_layouts && !pr[2].slice_layouts)) continue;
            // a projection that is uniform in this layer has one width; its slots are not padded and calibrate reads that size
            for (int e = 0; e < cfg.n_expert; ++e) {
                up.push_back(pr[1].slice_layouts ? (*pr[1].slice_layouts)[size_t(e)] : uint8_t(4));
                dn.push_back(pr[2].slice_layouts ? (*pr[2].slice_layouts)[size_t(e)] : uint8_t(4));
            }
        }
        padded_widths = HostTierCpuWidths::of(up, dn);
    }
    // One width in the whole file: 0 (the executor's width) keeps the CPU speeds that were saved for it before.
    const bool one_width = std::all_of(moe_ff.begin(), moe_ff.end(), [&](int f) { return f == moe_ff.front(); });
    auto make_cpu_desc = [&](int mi, bool down_col_major) -> HostTierCpuLayerDesc {
        const auto & pr = (*projs)[size_t(mi)];
        HostTierCpuLayerDesc d{};
        d.up_type = pr[1].type;
        d.down_type = pr[2].type;
        d.piece[2] = pr[1].stride;
        d.piece[3] = pr[1].aux_stride;
        d.piece[4] = pr[2].stride;
        d.piece[5] = pr[2].aux_stride;
        d.activation = HostTierMoeAct::ClampedReluSqr;
        d.relu_clamp = cfg.relu_clamp;
        d.down_col_major = down_col_major;
        d.ff = one_width ? 0 : moe_ff_of(mi);
        if ((pr[1].type == GGML_X3 || pr[2].type == GGML_X3) && (pr[1].slice_layouts || pr[2].slice_layouts)) d.widths = padded_widths;
        return d;
    };
    const int max_ff_exp = cfg.max_ff_exp();
    auto layer_mxfp4_col_layout = [&](int mi) -> bool {
        if (!slot_bytes[size_t(mi)]) return false;
        const auto & pr_d = (*projs)[size_t(mi)][2];
        return pr_d.type == GGML_MXFP4 && pr_d.aux_stride > 0 && (pr_d.rows & 31) == 0 && (pr_d.cols & 31) == 0;
    };
    auto layer_col_down_eligible = [&](int mi) -> bool {
        if (cpu_threads <= 0 || !layer_mxfp4_col_layout(mi)) return false;
        return HostTierCpuExec::supports_layer(make_cpu_desc(mi, /*down_col_major=*/true),
                                               cfg.moe_latent_dim, moe_ff_of(mi));
    };
    bool want_col_down = false;
    bool all_mxfp4_col_down = true;
    bool all_fast_cpu_decode = (cpu_threads > 0);
    const bool fitq2_fast = cpu::fitq2_cpu_fast();
    for (int mi = 0; mi < n_local_moe; ++mi) {
        if (!slot_bytes[size_t(mi)]) continue;
        const bool elig = layer_col_down_eligible(mi);
        if (elig) want_col_down = true;
        else {
            if (layer_mxfp4_col_layout(mi)) all_mxfp4_col_down = false;
            if (all_fast_cpu_decode) {
                const auto & pr = (*projs)[size_t(mi)];
                const bool fitq2_cpu = fitq2_fast && pr[1].type == GGML_FITQ2_EXPS && pr[2].type == GGML_FITQ2_EXPS &&
                                       HostTierCpuExec::supports_layer(make_cpu_desc(mi, false), cfg.moe_latent_dim, moe_ff_of(mi));
                if (!fitq2_cpu) all_fast_cpu_decode = false;
            }
        }
    }
    // MixedExpertCache::layer_down_col_major_layout applies col-major transpose to every MXFP4-down layer,
    // so only enable col-major storage when every local MXFP4-down layer is eligible.
    if (!all_mxfp4_col_down) want_col_down = false;
    size_t unified_tier_b = 0;  // the tier's bytes inside ht_plan.vram_overhead
    if ((!coherent || unified) && tier_ok && likely_partial && slot_total >= (size_t(1) << 20) && max_slot_b > 0) {
        const size_t min_bytes = min_total_blocks * max_slot_b;
        double rank_tier_w = 0.0, total_tier_w = 0.0;
        host_tier_deficit_weights(total_all_experts_b, model_all_experts_b, in_host_bytes(avail_for_bank_full), local_ranks,
                                  rank_tier_w, total_tier_w);
        // On 2-rank splits, my/other multipliers are exact complements even for heterogeneous layers (sum == 1.0);
        // on 3+ local ranks, only apply when all layers share uniform slot size so independent shares stay <= 1.0.
        if (local_ranks > 1 && local_ranks == world_ranks && model_exceeds_ram && cfg.n_layer > 0 &&
            (local_ranks == 2 || all_model_slots_uniform)) {
            const int mid_layer = cfg.n_layer / 2;
            constexpr double early_w = 1.18;
            constexpr double mtp_w = 0.58;
            double my_w = 0.0, all_w = 0.0;
            int my_moe_n = 0, all_moe_n = 0;
            for (int blk = 0; blk < cfg.n_layer; ++blk) {
                if (!cfg.layers[size_t(blk)].has_moe) continue;
                const double lw = (blk < mid_layer) ? early_w : 1.00;
                all_w += lw;
                ++all_moe_n;
                if (blk >= lo && blk < hi) { my_w += lw; ++my_moe_n; }
            }
            if (mtp_enabled && cfg.has_mtp) {
                all_w += mtp_w;
                ++all_moe_n;
                if (mtp.loaded) { my_w += mtp_w; ++my_moe_n; }
            }
            if (my_w > 0.0 && all_w > my_w && my_moe_n > 0 && all_moe_n > my_moe_n &&
                rank_tier_w > 0.0 && total_tier_w > rank_tier_w) {
                const double my_ent_mult = (my_w / all_w) / (double(my_moe_n) / double(all_moe_n));
                const double other_ent_mult = ((all_w - my_w) / all_w) / (double(all_moe_n - my_moe_n) / double(all_moe_n));
                const double other_def = total_tier_w - rank_tier_w;
                rank_tier_w *= my_ent_mult;
                total_tier_w = rank_tier_w + other_def * other_ent_mult;
            }
        }
        size_t tier_rank_b = total_all_experts_b;
        if (!high_ht_cap && local_ranks == 1) {
            const size_t est_bank_b = std::min(in_host_bytes(avail_for_bank_full), total_all_experts_b);
            tier_rank_b = std::min(
                total_all_experts_b,
                std::max(min_bytes,
                         nemochonk_cold_host_tier_target_bytes(total_all_experts_b, est_bank_b, tier_chunk_b)));
        }
        const size_t kPtBytesPerGib = host_pinned_pt_bytes_per_gib(uint64_t(host_avail));
        ht_plan = nemochonk_plan_host_tier(host_avail, host_ram_bytes(), tier_rank_b, model_all_experts_b,
                                           local_ranks, world_ranks, min_bytes, tier_chunk_b, kPtBytesPerGib,
                                           high_ht_cap, ht_env, is_wsl(), rank_tier_w, total_tier_w, direct_io_ok);
        if (ht_plan.elastic_chunks < host_tier_min_viable_chunks) {
            ht_plan.elastic_chunks = 0;
            ht_plan.want_bytes = 0;
            ht_plan.vram_overhead = 0;
        } else {
            if (unified) {  // the tier comes out of the banks' pool: every later step reserves it with the overhead
                ht_plan.vram_overhead += ht_plan.want_bytes;
                unified_tier_b = ht_plan.want_bytes;
                if (budget > 0) budget -= ht_plan.want_bytes;
            }
            if (cpu_threads > 0 && cpu_pf_max_asg > 0) {
                cpu_lane_dev_vram = cpu_pf_max_asg * (size_t(cfg.moe_latent_dim) * sizeof(__nv_bfloat16) + sizeof(int));
            }
            if (want_col_down) down_trans_vram = max_slot_b;
            const size_t base_overhead =
                keep_free + padding + lazy_kv_unmapped_b + ht_plan.vram_overhead + cpu_lane_dev_vram + down_trans_vram + kPostPlanVramSlack;
            const size_t bank_floor = budget > 0 ? budget : min_bank;
            const size_t spare_after_banks =
                (free_vram > base_overhead && (free_vram - base_overhead) > bank_floor)
                    ? ((free_vram - base_overhead) - bank_floor)
                    : 0;
            transient_slots = nemochonk_transient_scratch_slots(
                spare_after_banks, max_slot_b, kExpertBankMaxPadding, cfg.n_expert, cfg.n_expert_used);
            const size_t est_floor_budget =
                budget > 0 ? budget : (free_vram > base_overhead ? free_vram - base_overhead : 0);
            const size_t est_vram_host_b = in_host_bytes(est_floor_budget);
            const bool est_true_partial =
                ht_plan.want_bytes > 0
                    ? tqllm::host_tier_partial_ram(ht_plan.want_bytes, total_all_experts_b, est_vram_host_b)
                    : (model_all_experts_b > host_avail);
            const bool est_nvme_spill =
                likely_partial &&
                (fitq2_or_x3_experts() && ht_plan.want_bytes > 0
                     ? nemochonk_host_tier_scan_guard(ht_plan.want_bytes, total_all_experts_b, est_vram_host_b, est_true_partial)
                     : est_true_partial);
            if (all_fast_cpu_decode && est_nvme_spill && transient_slots >= 2) {
                // Fast CPU-lane decode (sparse col-major MXFP4 or AVX2 FITQ 2.0) under NVMe spill uses 0
                // permanent decode transient scratch slots; borrow them transiently during super-window prefill
                // so the reclaimed VRAM goes directly to permanent expert banks.
                sw_transient_slots = transient_slots;
                transient_slots = 0;
            } else if (transient_slots >= 2) {
                transient_scratch_vram = max_slot_b * size_t(transient_slots) + kExpertBankMaxPadding;
            }
        }
    }

    size_t padding_with_tier = padding + ht_plan.vram_overhead + cpu_lane_dev_vram + transient_scratch_vram + down_trans_vram + kPostPlanVramSlack;
    size_t floor_budget = budget;
    if (budget == 0) {
        if (free_vram <= keep_free + padding_with_tier + lazy_kv_unmapped_b + min_bank && transient_scratch_vram > 0) {
            transient_slots = 0;
            transient_scratch_vram = 0;
            padding_with_tier = padding + ht_plan.vram_overhead + cpu_lane_dev_vram + down_trans_vram + kPostPlanVramSlack;
        }
        if (fit_hint) {
            const size_t no_tier_need = keep_free + padding + kPostPlanVramSlack + lazy_kv_unmapped_b + min_bank;
            const size_t tier_need = ht_plan.elastic_chunks > 0
                ? (keep_free + padding + ht_plan.vram_overhead + cpu_lane_dev_vram + down_trans_vram + kPostPlanVramSlack + lazy_kv_unmapped_b + min_bank)
                : no_tier_need;
            const uint64_t no_tier_req = uint64_t(no_tier_need) < UINT64_MAX ? uint64_t(no_tier_need) + 1u : UINT64_MAX;
            const uint64_t tier_req = uint64_t(tier_need) < UINT64_MAX ? uint64_t(tier_need) + 1u : UINT64_MAX;
            fit_hint->tier_fit_ctx = fit_ctx_from_kv_cost(capacity, free_vram, tier_req, kv_bytes_for);
            fit_hint->no_tier_fit_ctx = fit_ctx_from_kv_cost(capacity, free_vram, no_tier_req, kv_bytes_for);
        }
        if (free_vram <= keep_free + padding_with_tier + lazy_kv_unmapped_b + min_bank && ht_plan.elastic_chunks > 0) {
            // Drop optional host tier before failing VRAM fit on tight GPUs. Reported: --fit prefers a shorter context that keeps it.
            host_tier_dropped_b = std::max(ht_plan.want_bytes, size_t(ht_plan.elastic_chunks) * ht_plan.chunk_bytes);
            ht_plan.elastic_chunks = 0;
            ht_plan.want_bytes = 0;
            ht_plan.vram_overhead = 0;
            cpu_lane_dev_vram = 0;
            down_trans_vram = 0;
            sw_transient_slots = 0;
            padding_with_tier = padding + kPostPlanVramSlack;
        }
        if (free_vram <= keep_free + padding_with_tier + lazy_kv_unmapped_b + min_bank)
            throw std::runtime_error("nemochonk: out of memory for MoE expert banks (reduce --context or add --split layer)");
        floor_budget = free_vram - keep_free - padding_with_tier - lazy_kv_unmapped_b;
        budget = free_vram - keep_free - padding_with_tier;
    } else {
        if (budget < min_bank) {
            throw std::runtime_error("nemochonk: expert_budget too small to hold active top-K experts");
        }
        if (transient_scratch_vram > 0 && free_vram <= keep_free + padding_with_tier + lazy_kv_unmapped_b + budget) {
            transient_slots = 0;
            transient_scratch_vram = 0;
        }
    }

    std::vector<double> spread(size_t(n_local_moe), mtp.loaded ? 1.0 : 0.0);
    if (mtp.loaded && mtp.layer.moe_idx >= 0) {
        // Under partial-RAM NVMe spill (e.g. Flash 422B), prioritize MTP VRAM residency so drafting avoids SSD stalls.
        const bool expect_nvme_spill =
            likely_partial &&
            (model_exceeds_ram ||
             (ht_plan.want_bytes > 0
                  ? tqllm::host_tier_partial_ram(ht_plan.want_bytes, total_all_experts_b, in_host_bytes(floor_budget))
                  : (model_all_experts_b > host_avail)));
        spread[size_t(mtp.layer.moe_idx)] = nemochonk_mtp_vram_spread(expect_nvme_spill, fitq2_experts);
    }
    moe_vram_spread = spread;
    host_tier_vram_overhead_b = ht_plan.vram_overhead;
    const auto plan = expert_layer_slots(budget, moe_bank, spread, cfg.n_expert_used, cfg.n_expert);
    const auto floor_plan = (lazy_kv_unmapped_b > 0 && floor_budget < budget)
                                ? expert_layer_slots(floor_budget, moe_bank, spread, cfg.n_expert_used, cfg.n_expert)
                                : plan;
    moe_floor_slots = floor_plan.slots;
    int min_floor = cfg.n_expert;
    for (size_t mi = 0; mi < slot_bytes.size(); ++mi) {
        if (slot_bytes[mi] > 0) min_floor = std::min(min_floor, floor_plan.slots[mi]);
    }
    kv_bank_floor_slots = std::max(cfg.n_expert_used, min_floor);
    // Charge lazy/unallocated VRAM in planned_exp, guaranteeing full-context fit even when lazy KV or
    // down_trans_dev allocates after setup_experts().
    size_t planned_exp = std::max(plan.bytes, floor_plan.bytes + lazy_kv_unmapped_b) + padding + down_trans_vram;
    host_tier_vram_bank_b = 0;  // in the RAM tier's unit, as current_vram_bank_bytes()
    for (size_t mi = 0; mi < slot_bytes.size(); ++mi) {
        host_tier_vram_bank_b += layer_ht_sized[mi]
            ? layer_ht_sized[mi]->bytes(std::min(floor_plan.slots[mi], cfg.n_expert))
            : (slot_bytes[mi] * size_t(floor_plan.slots[mi]));
    }
    const int max_slots = *std::max_element(plan.slots.begin(), plan.slots.end());

    bool any_partial = false;
    size_t max_layer_bank_b = 0;
    for (size_t mi = 0; mi < slot_bytes.size(); ++mi) {
        if (slot_bytes[mi] && (plan.slots[mi] < cfg.n_expert || floor_plan.slots[mi] < cfg.n_expert)) any_partial = true;
        max_layer_bank_b = std::max(max_layer_bank_b, moe_bank[mi].at(plan.slots[mi]));
    }
    any_partial_moe = any_partial;

    const auto bulk_flag = bulk_warming_flag;
    const MixedExpertCache::Source source = [projs, bulk_flag](int mi, int expert) {
        std::array<ExpertPayload, 3> out{};
        out[0] = {0, {nullptr, 0}, {}};  // empty gate for 2-matrix MoE
        const bool is_bulk = bulk_flag && bulk_flag->load(std::memory_order_relaxed);
        for (int p = 1; p < 3; ++p) {
            const auto & src = (*projs)[size_t(mi)][size_t(p)];
            if (src.slice_layouts) {
                auto buf = std::make_shared<std::vector<char>>(src.stride);
                src.read_slice_body(uint64_t(expert), buf->data(), buf->size(), false);
                out[size_t(p)] = {src.type, {buf->data(), buf->size()}, std::move(buf)};
            } else if (src.make_slice) {
                auto buf = std::make_shared<std::vector<char>>(src.make_slice(uint64_t(expert)));
                out[size_t(p)] = {src.type, {buf->data(), buf->size()}, std::move(buf)};
            } else {
                const GgufBytes raw = src.map->expert(src.name, uint64_t(expert));
                std::shared_ptr<const void> drop_guard;
                if (!is_bulk) {
                    drop_guard = std::shared_ptr<const void>(
                        raw.data, [m = src.map, raw](const void *) { (void)m->discard_pages(raw); });
                }
                out[size_t(p)] = {src.type, raw, std::move(drop_guard)};
            }
        }
        return out;
    };

    // Under auto-fitted lazy KV, allow 1-layer temporary headroom in MixedExpertCache::budget so
    // rebuild_in_place() copies D2D during shrink_to_free/regrow without evicting peer banks or re-reading NVMe.
    // Steady-state banks remain strictly capped by set_layer_slots(caps).
    const size_t cache_budget =
        (!bank_budget_explicit && (dsa_kv.lazy() || dsa_ik_kv.lazy())) ? (budget + max_layer_bank_b) : budget;
    bank = std::make_unique<MixedExpertCache>(n_local_moe, cfg.n_expert, cfg.moe_latent_dim, max_ff_exp,
                                              max_slots, cache_budget, source, s());
    bank->set_deterministic(true);
    if (std::any_of(moe_ff.begin(), moe_ff.end(), [&](int f) { return f != max_ff_exp; })) {
        bank->set_layer_ff(moe_ff);
    }
    auto caps = plan.slots;
    for (int & cap : caps) cap = std::max(cap, 1);
    bank->set_layer_slots(caps);
    for (int mi = 0; mi < n_local_moe; ++mi) {
        for (int p = 1; p < 3; ++p)
            if (const auto & lay = (*projs)[size_t(mi)][size_t(p)].slice_layouts) bank->set_expert_layouts(mi, p, lay);
        if (moe_bank[size_t(mi)].sized) bank->set_sized_slots(mi, moe_bank[size_t(mi)].sized);
    }
    if (dsa_kv.lazy() || dsa_ik_kv.lazy()) {
        auto floor_caps = floor_plan.slots;
        for (int & fc : floor_caps) fc = std::max(fc, 1);
        bank->set_layer_tiers(floor_caps, keep_free);
    }
    bank_miss_stream = bank->set_miss_stream(miss_stream.get());
    bank->set_loader_miss_pipeline(true);
    bank->set_loader_drip(true);
    bank->set_adaptive_heat(true);

    // Pre-allocate tiny 2 KiB device slot_of tables for layers whose VRAM bank can hold all E experts (zero-sync GPU path).
    moe_full_slot_of_dev.assign(size_t(n_local_moe), nullptr);
    moe_full_gen.assign(size_t(n_local_moe), 0u);
    for (int mi = 0; mi < n_local_moe; ++mi) {
        if (slot_bytes[size_t(mi)] && plan.slots[size_t(mi)] >= cfg.n_expert) {
            moe_full_slot_of_dev[size_t(mi)] = alloc<int>(size_t(cfg.n_expert));
        }
    }

    // Optional elastic pinned HostExpertTier + HostTierCpuExec when VRAM holds a partial expert set.
    // Boost a dedicated-size-class partial MTP layer (e.g. MXFP4/FITQ2 MTP beside trunk) so HostExpertTier covers
    // 100% of its non-VRAM experts (3 blocks/chunk) without inflating near-full (>= 75% VRAM) MTP deficits.
    std::vector<int> tier_vram_slots = plan.slots;
    if (mtp.loaded && mtp.layer.has_moe && mtp.layer.moe_idx >= 0 &&
        size_t(mtp.layer.moe_idx) < slot_bytes.size() && slot_bytes[size_t(mtp.layer.moe_idx)] > 0 &&
        tier_vram_slots[size_t(mtp.layer.moe_idx)] < (fitq2_or_x3_experts() ? (cfg.n_expert * 3) / 4 : cfg.n_expert)) {
        const auto coalesced_sb = host_tier_coalesce_size_classes(slot_bytes, max_tier_class_ratio);
        const size_t mtp_sb = coalesced_sb[size_t(mtp.layer.moe_idx)];
        int same_cls = 0;
        for (size_t sb : coalesced_sb) if (sb == mtp_sb) ++same_cls;
        if (same_cls == 1) tier_vram_slots[size_t(mtp.layer.moe_idx)] /= 2;
    }
    bool use_deficit_class_weights = false;
    int tier_cap_chunks = 0;
    if (tier_ok && ht_plan.elastic_chunks > 0) {
        const int cap_chunks = fitq2_or_x3_experts() ? ht_plan.elastic_chunks : 0;  // 0: no cap, the plain split per class
        const auto wp = HostExpertTier::pack_chunk(
            slot_bytes, ht_plan.chunk_bytes, cfg.n_expert, tier_vram_slots, max_tier_class_ratio, cap_chunks, layer_ht_sized);
        bool ok = true;
        for (size_t mi = 0; mi < slot_bytes.size(); ++mi) {
            if (slot_bytes[mi] && wp.per_layer[mi] <= 0) { ok = false; break; }
        }
        if (ok) {
            const int weighted_min_chunks = host_tier_min_chunks_for_classes(
                min_total_blocks, size_t(wp.total_blocks), wp.per_class, wp.class_expert_counts, min_class_blocks);
            if (weighted_min_chunks <= ht_plan.elastic_chunks) {
                host_tier_min_viable_chunks = weighted_min_chunks;
                use_deficit_class_weights = true;
                tier_cap_chunks = cap_chunks;

                // Trim dead multi-class tail slack per chunk (aligned to 2 MiB THP when >= 2 MiB) so
                // wasted MiBs per chunk become extra full chunks inside the same pinned RAM budget
                // (without expanding chunk count when all classes already hit their deficit caps).
                const size_t trim_align = (wp.packed_bytes >= (size_t(2) << 20)) ? (size_t(2) << 20) : size_t(4096);
                const auto tr = host_tier_trim_chunk_plan(
                    ht_plan.chunk_bytes, ht_plan.elastic_chunks, ht_plan.want_bytes,
                    wp.packed_bytes, max_slot_b, trim_align, wp.all_capped, wp.max_needed_chunks);
                if (fitq2_or_x3_experts() && tr.trimmed) {
                    const auto tp_chk = HostExpertTier::pack_chunk(
                        slot_bytes, tr.chunk_bytes, cfg.n_expert, tier_vram_slots, max_tier_class_ratio, cap_chunks, layer_ht_sized);
                    bool trim_ok = (tp_chk.total_blocks >= wp.total_blocks &&
                                    tp_chk.per_class.size() == wp.per_class.size());
                    for (size_t k = 0; k < wp.per_class.size() && trim_ok; ++k) {
                        if (tp_chk.per_class[k] < wp.per_class[k]) trim_ok = false;
                    }
                    if (trim_ok) {
                        const int trim_min = host_tier_min_chunks_for_classes(
                            min_total_blocks, size_t(tp_chk.total_blocks),
                            tp_chk.per_class, tp_chk.class_expert_counts, min_class_blocks);
                        if (trim_min <= tr.elastic_chunks) {
                            ht_plan.chunk_bytes = tr.chunk_bytes;
                            ht_plan.elastic_chunks = tr.elastic_chunks;
                            ht_plan.want_bytes = tr.want_bytes;
                            host_tier_min_viable_chunks = trim_min;
                        }
                    }
                }
            }
        }
    }
    const std::vector<size_t> tier_block_bytes = host_tier_coalesce_size_classes(slot_bytes, max_tier_class_ratio);
    host_tier_holds_all_chunks = 0;
    if (high_ht_cap && local_ranks == 1 && any_partial && ht_plan.elastic_chunks >= host_tier_min_viable_chunks && ht_plan.elastic_chunks > 0) {
        // floor_plan: the VRAM slots that are left when the whole context is in use
        const auto pack = [&](const std::vector<int> & by_slots, int cap) {
            return HostExpertTier::pack_chunk(slot_bytes, ht_plan.chunk_bytes, by_slots.empty() ? 0 : cfg.n_expert,
                                              by_slots, max_tier_class_ratio, cap, layer_ht_sized);
        };
        const auto split_of = [&](const HostExpertTier::ChunkPack & c) {
            const int need = c.per_expert
                ? nemochonk_tier_need_chunks(c.per_class, c.layer_class_counts, floor_plan.slots, cfg.n_expert)
                : nemochonk_tier_need_chunks(tier_block_bytes, c.per_layer, floor_plan.slots, cfg.n_expert);
            const int min_ch = host_tier_min_chunks_for_classes(
                min_total_blocks, size_t(c.total_blocks), c.per_class, c.class_expert_counts, min_class_blocks);
            return NemoChonkTierSplit{need, min_ch};
        };
        const std::vector<NemoChonkTierSplit> splits = {
            split_of(use_deficit_class_weights ? pack(tier_vram_slots, tier_cap_chunks) : pack({}, 0)),  // in use
            split_of(pack({}, 0)), split_of(pack(floor_plan.slots, 0))};                                  // by bytes, by missing experts
        const auto cut = nemochonk_cut_tier(ht_plan.elastic_chunks, splits);
        if (cut.split > 0) {
            use_deficit_class_weights = cut.split == 2;
            if (use_deficit_class_weights) tier_vram_slots = floor_plan.slots;
            tier_cap_chunks = 0;
            host_tier_min_viable_chunks = splits[cut.split].min_chunks;
        }
        if (cut.holds_all) host_tier_holds_all_chunks = splits[cut.split].need;
        ht_plan.elastic_chunks = cut.chunks;
        ht_plan.want_bytes = size_t(cut.chunks) * ht_plan.chunk_bytes;
    }
    if (any_partial && ht_plan.elastic_chunks >= host_tier_min_viable_chunks && ht_plan.elastic_chunks > 0) {
        ht_plan.vram_overhead = nemochonk_unified_overhead(ht_plan.vram_overhead, unified_tier_b, ht_plan.want_bytes);
        host_tier_vram_overhead_b = ht_plan.vram_overhead;
        planned_exp += ht_plan.vram_overhead;
        host_tier_reserve_b = unified_memory ? std::max(ht_plan.reserve_bytes, kNemoChonkUnifiedSystemFloor) : ht_plan.reserve_bytes;
        host_tier_reserve_explicit = (ht_env.reserve_bytes > 0);
        host_tier_target_chunks = ht_plan.elastic_chunks;

        // On multi-GPU single-host partial-RAM splits, size HostExpertTier chunk metadata with +50%
        // elastic slot headroom (costs ~100 KiB of host metadata, zero pinned RAM until attached) so
        // closed-loop cross-rank rebalancing can transfer chunks from cold ranks to miss-heavy ranks.
        const int blk_per_chunk = HostExpertTier::blocks_for(
            slot_bytes, ht_plan.chunk_bytes,
            use_deficit_class_weights ? cfg.n_expert : 0,
            use_deficit_class_weights ? tier_vram_slots : std::vector<int>{},
            max_tier_class_ratio, tier_cap_chunks, layer_ht_sized);
        const int tier_meta_chunks = host_tier_elastic_meta_chunks(
            ht_plan.elastic_chunks, local_ranks, world_ranks, ht_plan.chunk_bytes,
            blk_per_chunk, slot_bytes, cfg.n_expert);

        const bool use_col_down = want_col_down;
        bool any_mp = false;
        bool all_14part = use_col_down && direct_io_ok;
        auto can_split_rows = [&](const ExpertProj & pr, int gran) {
            return direct_io_ok && pr.type == GGML_MXFP4 && pr.aux_stride > 0 && pr.wf &&
                   pr.wf->has_row_split_load_into() &&
                   (pr.rows % gran) == 0 && (pr.cols % 32) == 0 &&
                   (pr.map != nullptr || bool(pr.read_slice_rows));
        };
        for (int mi = 0; mi < n_local_moe; ++mi) {
            if (!slot_bytes[size_t(mi)]) continue;
            auto & pr_u = (*projs)[size_t(mi)][1];
            auto & pr_d = (*projs)[size_t(mi)][2];
            if (use_col_down && layer_col_down_eligible(mi)) pr_d.down_col_major = true;
            if (can_split_rows(pr_u, 64) && can_split_rows(pr_d, 128)) {
                pr_u.row_gran = 64;
                pr_d.row_gran = 128;
                any_mp = true;
                if (!pr_d.down_col_major || pr_u.rows < 8 * 64 || pr_d.rows < 6 * 128) all_14part = false;
            } else {
                all_14part = false;
            }
            if (direct_io_ok && pr_u.read_slice_part && pr_d.read_slice_part && !pr_u.aux_stride && !pr_d.aux_stride) {
                any_mp = true;
            }
        }
        if (use_col_down) bank->set_host_tier_down_col_major(true);

        const auto part_plan = nemochonk_host_tier_part_plan(any_mp, all_14part);
        const int up_parts = part_plan.up_parts;
        const int dn_parts = part_plan.dn_parts;
        const int n_parts = part_plan.n_parts();
        const int hw_conc = std::max(1, int(std::thread::hardware_concurrency()));
        const int readers = direct_io_ok
                                ? std::max(1, std::min(part_plan.max_readers, hw_conc))
                                : std::max(1, std::min(part_plan.max_readers, hw_conc / local_ranks));
        auto ht_sized_copy = std::make_shared<std::vector<std::shared_ptr<const SizedSlots>>>(layer_ht_sized);
        auto load_part_impl = [projs, ht_sized_copy, discard = host_tier_discard_pages, up_parts, dn_parts](
                                  int mi, int expert, int part_idx, char * dst, bool allow_col_major) {
            // 2-part: 0=up, 1=down.
            // Multi-part (MXFP4 per-layer): 0..up_parts-1=up row slices (64-row aligned),
            // up_parts..=down row slices (128-row aligned; 8u+6d on all-MXFP4, 6u+6d when mixed with FITQ2/EXL3).
            // Multi-part (FITQ 2.0 / EXL3): 6u+6d disjoint O_DIRECT stream slices.
            const int p = (part_idx < up_parts) ? 1 : 2;
            const int slice_idx = (part_idx < up_parts) ? part_idx : (part_idx - up_parts);
            const int slice_cnt = (part_idx < up_parts) ? up_parts : dn_parts;
            thread_local std::vector<char> slice_buf;
            const bool drop_pages = discard && discard->load(std::memory_order_relaxed);
            const auto & pr = (*projs)[size_t(mi)][size_t(p)];
            const bool mxfp4_mp = pr.row_gran != 0;
            size_t dst_off = 0, dst_b = 0;
            sized_slot_compact_plane((*ht_sized_copy)[size_t(mi)].get(), expert, p,
                                     pr.dst_off, pr.stride, dst_off, dst_b);
            char * dst_p = dst + dst_off;
            char * dst_aux = pr.aux_stride ? (dst_p + dst_b) : nullptr;
            if (pr.read_slice_part && !pr.aux_stride) {
                pr.read_slice_part(uint64_t(expert), slice_idx, slice_cnt, dst_p, dst_b, drop_pages);
                return;
            }
            if (!mxfp4_mp && slice_idx > 0) return;
            if (pr.read_slice_body && !pr.aux_stride) {
                pr.read_slice_body(uint64_t(expert), dst_p, dst_b, drop_pages);
                return;
            }
            int r0 = 0, r1 = pr.rows;
            if (mxfp4_mp && !nemochonk_mxfp4_row_slice(pr.rows, slice_idx, slice_cnt, pr.row_gran, r0, r1)) return;
            const int r_step = r1 - r0;
            const size_t mxfp4_row_b = size_t(pr.cols >> 5) * 17u;
            const size_t raw_off = size_t(r0) * mxfp4_row_b;
            const size_t raw_len = size_t(r_step) * mxfp4_row_b;
            GgufBytes raw{};
            bool used_direct = false;
            if (pr.read_slice_rows && pr.type == GGML_MXFP4 && pr.aux_stride > 0) {
                if (slice_buf.size() < raw_len) slice_buf.resize(raw_len);
                pr.read_slice_rows(uint64_t(expert), uint64_t(r0), uint64_t(r_step),
                                   slice_buf.data(), raw_len, drop_pages);
                raw = {slice_buf.data(), raw_len};
            } else if (pr.make_slice) {
                slice_buf = pr.make_slice(uint64_t(expert));
                raw = {slice_buf.data(), slice_buf.size()};
            } else {
                const size_t sub_off = mxfp4_mp ? raw_off : 0u;
                if (drop_pages && pr.map && pr.raw_file && pr.raw_file->ok()) {
                    std::string fpath;
                    uint64_t foff = 0;
                    size_t fbytes = 0;
                    if (pr.map->expert_range(pr.name, uint64_t(expert), fpath, foff, fbytes) && fbytes > 0) {
                        const uint64_t req_off = foff + uint64_t(sub_off);
                        const size_t req_len = mxfp4_mp ? raw_len : fbytes;
                        if (sub_off + req_len <= fbytes) {
                            constexpr size_t kAlign = 4096;
                            const uint64_t a_off = req_off & ~uint64_t(kAlign - 1);
                            const size_t head = size_t(req_off - a_off);
                            if (req_len <= std::numeric_limits<size_t>::max() - head - 2u * kAlign) {
                                const size_t a_len = (head + req_len + kAlign - 1) & ~(kAlign - 1);
                                const size_t need_buf = a_len + kAlign;
                                if (slice_buf.size() < need_buf) slice_buf.resize(need_buf);
                                const uintptr_t base = reinterpret_cast<uintptr_t>(slice_buf.data());
                                const size_t pad = (kAlign - (base & (kAlign - 1))) & (kAlign - 1);
                                char * aligned_dst = slice_buf.data() + pad;
                                const int64_t got = pr.raw_file->read_direct_at(aligned_dst, a_len, a_off);
                                if (got >= 0 && size_t(got) >= head + req_len) {
                                    raw = {aligned_dst + head, req_len};
                                    used_direct = true;
                                }
                            }
                        }
                    }
                }
                if (!raw.data && pr.map) {
                    const GgufBytes full_raw = pr.map->expert(pr.name, uint64_t(expert));
                    if (full_raw.data) {
                        if (mxfp4_mp && sub_off + raw_len <= full_raw.size) {
                            raw = {full_raw.data + sub_off, raw_len};
                        } else {
                            raw = full_raw;
                        }
                    }
                }
            }
            if (!raw.data) throw std::logic_error("nemochonk: host tier missing expert payload for " + pr.name);
            if (p == 2 && pr.down_col_major && allow_col_major) {
                if (raw.size != raw_len || !dst_aux) {
                    throw std::logic_error("nemochonk: host tier MXFP4 col-major raw size mismatch for " + pr.name);
                }
                cpu::mxfp4_raw_to_col_rows(reinterpret_cast<const uint8_t *>(raw.data), pr.rows, pr.cols, r0, r1,
                                           reinterpret_cast<uint8_t *>(dst_p), reinterpret_cast<uint8_t *>(dst_aux));
            } else if (mxfp4_mp) {
                const size_t sub_w_off = size_t(r0) * size_t(pr.cols >> 1);
                const size_t sub_w_b = size_t(r_step) * size_t(pr.cols >> 1);
                const size_t sub_a_off = size_t(r0) * size_t(pr.cols >> 5);
                const size_t sub_a_b = size_t(r_step) * size_t(pr.cols >> 5);
                Mat m{};
                if (!pr.wf->load_into(raw.data, raw.size, r_step, pr.cols,
                                      dst_p + sub_w_off, sub_w_b, dst_aux ? (dst_aux + sub_a_off) : nullptr, sub_a_b, m)) {
                    throw std::logic_error("nemochonk: host tier load_into refused slice for " + pr.name);
                }
            } else {
                Mat m{};
                if (!pr.wf->load_into(raw.data, raw.size, pr.rows, pr.cols,
                                      dst_p, dst_b, dst_aux, pr.aux_stride, m)) {
                    throw std::logic_error("nemochonk: host tier load_into refused " + pr.name);
                }
            }
            if (drop_pages && !used_direct && pr.map) (void)pr.map->discard_pages(raw);
        };
        auto load_part_fn = [load_part_impl](int mi, int expert, int part_idx, char * dst) {
            load_part_impl(mi, expert, part_idx, dst, /*allow_col_major=*/true);
        };
        auto load_fn = [load_part_fn, n_parts](int mi, int expert, char * dst) {
            for (int pt = 0; pt < n_parts; ++pt) load_part_fn(mi, expert, pt, dst);
        };
        host_tier = std::make_unique<HostExpertTier>(
            n_local_moe, cfg.n_expert, slot_bytes,
            nullptr, 0, std::move(load_fn), readers,
            ht_plan.chunk_bytes, tier_meta_chunks,
            use_deficit_class_weights ? cfg.n_expert : 0,
            use_deficit_class_weights ? tier_vram_slots : std::vector<int>{},
            max_tier_class_ratio, tier_cap_chunks, layer_ht_sized);
        for (int mi = 0; mi < n_local_moe; ++mi) {
            if (layer_ht_sized[size_t(mi)]) bank->set_compact_host_blocks(mi, true);
        }
        host_tier_chunks.assign(size_t(tier_meta_chunks));
        host_tier->set_reader_low_priority(cpu_threads > 0);
        host_tier->set_part_loader(n_parts, std::move(load_part_fn));
        if (use_col_down) {
            host_tier->set_raw_part_loader([load_part_impl](int mi, int expert, int part_idx, char * dst) {
                load_part_impl(mi, expert, part_idx, dst, /*allow_col_major=*/false);
            });
        }
        if (transient_scratch_vram > 0 && transient_slots >= 2 && max_slot_b > 0) {
            const size_t scr_b = max_slot_b * size_t(transient_slots) + kExpertBankMaxPadding;
            if (planned_exp + scr_b + keep_free <= vram_room_bytes()) {
                try {
                    (void)bank->init_transient_scratch(transient_slots, max_slot_b);
                } catch (...) {
                    (void)cudaGetLastError();  // optional acceleration: degrade cleanly to 0 transient slots on OOM
                }
            }
        }
    }

    // Optional CPU-lane expert executor (runs cold FITQ2/MXFP4/K/IQ/X3 experts from pinned RAM with ClampedReluSqr)
    moe_cpu_desc.assign(size_t(n_local_moe), HostTierCpuLayerDesc{});
    moe_cpu_cost.assign(size_t(n_local_moe), HostTierCpuTiming{});
    moe_cpu_eligible.assign(size_t(n_local_moe), 0);
    if (host_tier && cpu_threads > 0) {
        int n_cpu = 0;
        int cpu_max_ff = 0;
        for (int mi = 0; mi < n_local_moe; ++mi) {
            if (!slot_bytes[size_t(mi)] ||
                (plan.slots[size_t(mi)] >= cfg.n_expert && floor_plan.slots[size_t(mi)] >= cfg.n_expert)) continue;
            HostTierCpuLayerDesc d = make_cpu_desc(mi, (*projs)[size_t(mi)][2].down_col_major);
            if (size_t(mi) < layer_ht_sized.size() && layer_ht_sized[size_t(mi)]) d.compact_sized = layer_ht_sized[size_t(mi)];
            if (HostTierCpuExec::supports_layer(d, cfg.moe_latent_dim, moe_ff_of(mi))) {
                moe_cpu_desc[size_t(mi)] = d;
                moe_cpu_eligible[size_t(mi)] = 1;
                cpu_max_ff = std::max(cpu_max_ff, moe_ff_of(mi));
                ++n_cpu;
            }
        }
        if (n_cpu > 0 && cpu_max_ff > 0 && cpu_pf_max_asg > 0) {
            const size_t small_tok = size_t(std::min(chunk, kNemoChonkCpuSmallMax));
            const size_t L = size_t(cfg.moe_latent_dim);
            pinned_cpu_x = alloc_host<__half>(size_t(pf_chunk) * L);
            pinned_cpu_out = alloc_host<uint16_t>(cpu_pf_max_asg * L);
            pinned_cpu_asg = alloc_host<int>(cpu_pf_max_asg);
            cpu_out_dev_b = alloc<__nv_bfloat16>(cpu_pf_max_asg * L);
            cpu_asg_dev_ids = alloc<int>(cpu_pf_max_asg);
            cpu_x_f32.resize(small_tok * L);
            const int local_idx = (local_ranks > 1) ? std::clamp(local_ranks - 1 - tp->local_downstream(), 0, local_ranks - 1) : 0;
            cpu_exec = std::make_unique<HostTierCpuExec>(
                cfg.moe_latent_dim, cpu_max_ff, cpu_threads, (local_idx * cpu_threads) / local_ranks);
        }
    }

    const int min_slots = *std::min_element(plan.slots.begin(), plan.slots.end());
    if (dsa_kv.lazy() || dsa_ik_kv.lazy()) {
        const int fl_min = *std::min_element(floor_plan.slots.begin(), floor_plan.slots.end());
        const int fl_max = *std::max_element(floor_plan.slots.begin(), floor_plan.slots.end());
        std::fprintf(stderr,
                     "nemochonk: blocks %d..%d (%d MoE), expert banks %d..%d/%d slots (%.2f GiB planned; lazy KV %u/%u, floor %d..%d)\n",
                     lo, hi - 1, n_local_moe, min_slots, max_slots, cfg.n_expert,
                     double(plan.bytes) / double(size_t(1) << 30),
                     unsigned(std::min<uint32_t>(capacity, uint32_t(kNemoChonkLazyKvInitRows))),
                     unsigned(capacity), fl_min, fl_max);
    } else {
        std::fprintf(stderr, "nemochonk: blocks %d..%d (%d MoE), expert banks %d..%d/%d slots (%.2f GiB planned)\n",
                     lo, hi - 1, n_local_moe, min_slots, max_slots, cfg.n_expert, double(plan.bytes) / double(size_t(1) << 30));
    }
    size_t missing_b = 0;
    for (size_t mi = 0; mi < tier_block_bytes.size(); ++mi) {
        const size_t miss = size_t(std::max(0, cfg.n_expert - floor_plan.slots[mi]));
        if (!miss) continue;
        if (host_tier && host_tier->has_layer(int(mi)) && host_tier->layer_has_compact_blocks(int(mi))) {
            missing_b += (host_tier->layer_backing_bytes(int(mi)) * miss + size_t(cfg.n_expert) - 1u) /
                         size_t(cfg.n_expert);
        } else if (mi < layer_ht_sized.size() && layer_ht_sized[mi]) {
            missing_b += (layer_ht_sized[mi]->bytes(cfg.n_expert) * miss + size_t(cfg.n_expert) - 1u) /
                         size_t(cfg.n_expert);
        } else {
            missing_b += tier_block_bytes[mi] * miss;
        }
    }
    if (!coherent || unified)
        std::fprintf(stderr, "nemochonk: blocks %d..%d, %s\n", lo, hi - 1,
                     nemochonk_ram_line(host_tier ? size_t(host_tier_target_chunks) * host_tier->chunk_bytes() : 0u, missing_b).c_str());
    return planned_exp;
}

}  // namespace tqllm
