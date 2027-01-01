#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
// Flash-Next engine load: manifest, checkpoint and expert caches, warm-up, expert slots and the context fit.
#include <fstream>
#include <iterator>
#include <regex>
#include "hf/hf_folder.hpp"
#include "debug.hpp"
#include "device_free.hpp"
#include "fn_engine.hpp"
#include "gguf.hpp"
#include "fitq_file.hpp"
#include "fn_ablate.hpp"
#include "core/tp_comm.hpp"
#include "core/split_bounds.hpp"
#include "core/env_flags.hpp"
#include "core/platform/std_fds.hpp"
#include <filesystem>
#include "decode_rules.hpp"
#include "memory_plan.hpp"
#include <chrono>
#include "hot_cold_policy.hpp"
#include "gsq_q2_host.hpp"
#include "expert_prediction.hpp"
#include "expert_block_batch.hpp"

namespace tqllm::flashnext {
namespace {
std::array<ExpertPayload,3> mapped_cold_payload(FnServe & f,int layer,int expert) {
    auto raw=f.cold_store->load_mapped(layer,expert);std::array<ExpertPayload,3> out;
    for(int p=0;p<3;++p)out[p]={GGML_GSQ_Q2_0,{raw.parts[p].data(),raw.parts[p].size()},raw.owner,true};
    return out;
}
}


// decode scratch per verify row (measured on a GB10: 11-13 1,604 MB high at np 16 x 3 rows, ~30.7 MB a row; 11-14 2,182 MB
// at np 32 x 2 rows, ~32.1 MB a row; a 31 MB row filled the arena to its last MB) and the rows of a batched decode step
// (kBatchRowsMax, decode_rules.hpp): no step's temporaries spill out of the arena
constexpr int kArenaRowMb = 34, kArenaRowsMax = tqllm::flashnext::kBatchRowsMax;
uint64_t FnServe::host_available() {
    std::ifstream mi("/proc/meminfo");
    const std::string t((std::istreambuf_iterator<char>(mi)), std::istreambuf_iterator<char>());
    return uint64_t(tqllm::host_available_bytes(t));
}
static char * try_pin(size_t bytes) {  // nullptr: refused, and nothing is given back for it
    char * m = nullptr;
    if (cudaMallocHost(reinterpret_cast<void **>(&m), bytes) == cudaSuccess) return m;
    (void) cudaGetLastError(); return nullptr;
}
static void unpin(char * m) { if (m) ck(cudaFreeHost(m)); }
bool FnServe::tier_settled(uint64_t need) {
    if (!tier || !tier->chunks()) return true;
    if (!tqllm::tier_chunks_settled(*tier, need, host_available(), tier_limit.most(need), false)) return false;
    ck(cudaDeviceSynchronize());
    (void) tier->mark();  // as fit_tier_chunks: what the last request touched may be given back to this one
    tier_need = need; return true;
}
uint64_t FnServe::fit_tier(uint64_t need, bool attach) {
    if (!tier || !tier->chunks()) return host_available();
    tier_need = need;
    if (host_available() < need) tqllm::reclaim_host_caches();
    const int before = tier->attached_chunks(tier_fixed);
    (void) tqllm::fit_tier_with_backoff(*tier, need, tier_limit, tier_idle_attached, host_available, try_pin, unpin,
                                        attach, tier_fixed);
    const int now = tier->attached_chunks(tier_fixed);
    if (now != before)
        std::fprintf(stderr, "tqllm: host expert tier: elastic chunks %d -> %d (%.1f GB kept available)\n", before, now, need / 1e9);
    return host_available();
}

FlashNextEngine::FlashNextEngine(const std::string & manifest, uint32_t context, int nslots, const FnConfig & options) : context_(context), slots_(size_t(std::max(1, nslots))) {
    // up to 16 sequences: each layer keeps np x topk slots and a request makes room for its K/V at its start (decode_rules.hpp
    // lift_layer_floor, memory_plan.hpp request_shrink_bytes); 3090 np 10 / 12 exact, all texts == np 1 (11-05). With every
    // expert resident (slots = 512, a GB10) no layer runs short of slots: up to 32, the batched kernels' sequence limit
    // (GdnSeqs / AttnSeqs / QsaBlockJobs kMax); checked once the manifest is read
    require(nslots <= 128, "Flash-Next serves up to --np 128");
    auto & f = f_;
    const bool is_fitq = fitq::is_fitq_source(manifest);
    const bool is_folder = tqllm::hf_folder_arch(manifest) == "qwen4exp" && tqllm::hf_folder_exl3(manifest);
    const bool is_gguf = is_folder || std::filesystem::path(manifest).extension() == ".gguf";
    bool slots_given = false;
    if (is_fitq || is_gguf) {
        f.ggufs = is_fitq || is_folder ? std::vector<std::string>{manifest} : tqllm::gguf_split_paths(manifest);
        if (is_fitq) f.drafts = 0;
        slots_given = true; f.slots_auto = true; f.slots = kAutoStartSlots;
    } else {
        std::ifstream in(manifest); require(bool(in), "cannot open Flash-Next manifest " + manifest);
        const auto dir = std::filesystem::path(manifest).parent_path();
        auto resolve = [&](const std::string & v) { return std::filesystem::path(v).is_absolute() ? v : (dir / v).string(); };
        for (std::string line; std::getline(in, line);) {
            if (line.empty() || line[0] == '#') continue;
            const auto eq = line.find('='); require(eq != std::string::npos, "manifest line without '=': " + line);
            const auto k = line.substr(0, eq), v = line.substr(eq + 1);
            if (k == "gguf") f.ggufs.push_back(resolve(v)); else if (k == "mtp") f.mtp = resolve(v);
            else if (k == "dflash") f.dflash = resolve(v);
            else if (k == "hot_map") f.hot_map_path = resolve(v);
            else if (k == "cold_verify") { require(v=="fnv" || v=="xxh64", "invalid cold_verify mode"); f.cold_fast=v=="xxh64"; }
            else if (k == "cold_store") f.cold_store_path = resolve(v);
            else if (k == "cold_readers") {
                size_t pos=0; f.cold_readers=std::stoi(v,&pos);
                require(pos==v.size() && f.cold_readers>=0 && f.cold_readers<=8,"cold_readers requires0..8");
            }
            else if(k=="cold_prefetch_k") {
                size_t pos=0;f.cold_prefetch_k=std::stoi(v,&pos);
                require(pos==v.size() && f.cold_prefetch_k>=0 && f.cold_prefetch_k<=8,"cold_prefetch_k requires0..8");
            }
            else if(k=="cold_streaming") {
                require(v=="0" || v=="1","cold_streaming requires0 or1");f.cold_streaming=v=="1";
            }
            else if(k=="cold_overlap") {
                size_t pos=0;f.cold_overlap=std::stoi(v,&pos);
                require(pos==v.size() && f.cold_overlap>=0 && f.cold_overlap<=2,"cold_overlap requires0..2");
            }
            else if(k=="cold_mmap") {
                require(v=="0" || v=="1","cold_mmap requires0 or1");f.cold_mmap=v=="1";
            }
            else if(k=="cold_reclaim_hot") {
                require(v=="0" || v=="1","cold_reclaim_hot requires0 or1");f.cold_reclaim_hot=v=="1";
            }
            else if (k == "cold_host_mb") {
                size_t pos=0;const int mb=std::stoi(v,&pos);
                require(pos==v.size() && mb>=0 && mb<=65536,"cold_host_mb requires0..65536");
                f.cold_host.set_capacity(size_t(mb)<<20);
            }
            else if (k == "hot_slots") {
                size_t pos = 0; f.hot_slots = std::stoi(v, &pos);
                require(pos == v.size() && f.hot_slots >= 1 && f.hot_slots <= 512, "hot_slots requires1..512");
            }
            else if (k == "cold_slots") f.cold_slots = std::stoi(v);
            else if (k == "experts") f.experts = resolve(v); else if (k == "draft_vocab") f.draft_vocab = resolve(v);
            else if (k == "layer_slots") f.layer_slots = v;
            else if (k == "loop_adapter") f.loop_adapter = resolve(v);
            else if (k == "loop_passes") f.loop_passes = std::stoi(v);
            else if (k == "loop_cd_omega") f.loop_cd_omega = std::stof(v);
            else if (k == "self_spec") { require(v == "0" || v == "1", "self_spec requires 0 or 1"); f.self_spec = v == "1"; }
            else if (k == "slots") { slots_given = true; f.slots_auto = v == "auto"; f.slots = f.slots_auto ? kAutoStartSlots : std::stoi(v); } else if (k == "budget_gb") f.budget_gb = std::stod(v);
            else if (k == "drafts") f.drafts = std::stoi(v); else if (k == "chunk") f.chunk = std::stoi(v);
            else if (k == "gsq_rco") f.gsq_rco = v != "0";
            else throw std::runtime_error("unknown Flash-Next manifest key " + k);
        }
    }
    if (!options.draft_model.empty()) {
        if (std::filesystem::path(options.draft_model).extension() == ".gguf" &&
            tqllm::gguf_architecture(options.draft_model) == "dflash")
            f.dflash = options.draft_model;
        else
            f.mtp = options.draft_model;
    }
    if (!options.draft_vocab.empty()) f.draft_vocab = options.draft_vocab;
    if (!options.loop_adapter.empty()) f.loop_adapter = options.loop_adapter;
    if (options.loop_passes > 0) f.loop_passes = options.loop_passes;
    if (options.loop_cd_omega >= 0.f) f.loop_cd_omega = options.loop_cd_omega;
    if (options.self_spec) f.self_spec = true;
    const bool any_fitq = is_fitq ||
        std::any_of(f.ggufs.begin(), f.ggufs.end(), [](const std::string & p) { return fitq::is_fitq_source(p); }) ||
        (!f.mtp.empty() && fitq::is_fitq_source(f.mtp)) ||
        (!f.dflash.empty() && fitq::is_fitq_source(f.dflash));
    const bool fitq_mtp = any_fitq && options.native_mtp;
    if (any_fitq) {
        FitqAdmission a;
        a.has_mma = tqllm::has_mma_m16n8();
        a.mixed_shards = !(f.ggufs.size() == 1 && fitq::is_fitq_source(f.ggufs[0]));
        a.split_experts = bool(options.ep);
        a.unsupported_split_world = options.split && options.split->world() != 2;
        a.multi_slot = nslots != 1;
        a.external_draft = !f.mtp.empty() || !f.dflash.empty() || f.self_spec;
        a.unsupported_manifest = !f.hot_map_path.empty() || !f.cold_store_path.empty() || !f.loop_adapter.empty();
        if (const char * err = fitq_admission_error(a)) throw std::runtime_error(err);
    }
    require(f.cold_store_path.empty() || !f.hot_map_path.empty(), "cold_store requires hot_map");
    require(!f.hot_slots || !f.hot_map_path.empty(), "hot_slots requires hot_map");
    require(!f.cold_streaming || (f.cold_mmap && f.cold_readers>=2),"cold_streaming requires cold_mmap and at least2 cold_readers");
    require(!f.cold_prefetch_k || (f.cold_mmap && f.cold_readers>=2),"cold_prefetch_k requires cold_mmap and at least2 cold_readers");
    require(!f.cold_mmap || !f.cold_store_path.empty(),"cold_mmap requires a persistent cold store");
    require(!f.cold_reclaim_hot || !f.cold_store_path.empty(),"cold_reclaim_hot requires a persistent cold store");
    require(!f.cold_readers || !f.cold_store_path.empty(),"cold_readers requires a persistent cold store");
    require(!f.ggufs.empty() && (is_gguf || is_fitq || fitq_mtp || !f.mtp.empty() || !f.dflash.empty() || f.self_spec || f.drafts == 0), "manifest needs gguf and mtp or dflash lines");
    if ((fitq_mtp || f.self_spec) && f.drafts <= 0) f.drafts = 4;
    if (!slots_given) { f.slots_auto = true; f.slots = kAutoStartSlots; }  // sized from the device at start-up
    f.chunk = prefill_chunk(options.tune.chunk, f.chunk);  // --prefill-chunk (16384) over the manifest, also when it has none
    if (!f.draft_vocab.empty()) setenv("TQFN_DRAFT_VOCAB", f.draft_vocab.c_str(), 1);
    { cudaMemPool_t pool; ck(cudaDeviceGetDefaultMemPool(&pool, 0)); uint64_t keep = UINT64_MAX;
      ck(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &keep)); }
    // per-step temporaries grow with the prefill chunk (one layer at a time in prefill: measured 117 MB at chunk 16-64, 245 MB at 256; decode verify steps keep one span); TQFN_ARENA_MB overrides
    if (!f.hot_map_path.empty()) {
        require(f.experts.empty() && !tqllm::debug_cstr("keep_map") && !tqllm::debug_cstr("expert_profile"),
                "hot/cold: use original GGUFs, not pruning or a single-format packed bank/profile");
        require(nslots == 1 && f.cold_slots >= 1 && f.cold_slots <= 512, "hot/cold pilot: one session and cold_slots 1..512 required");
        f.chunk = std::min(f.chunk, 8); // pilot uses the same mixed-precision path for prefill and decode
    }
    const int arena_mb_env = tqllm::env_flags_detail::with_env_value("TQFN_ARENA_MB", 0, tqllm::flashnext::parse_arena_mb_override);
    const bool arena_mb_set = arena_mb_env > 0;
    f.arena.size = size_t(arena_mb_set ? arena_mb_env : std::max({256,
                   // layer-major chunks (256+) run the dense part in 256-token sub-chunks: measured 690 MB at 4096, 1375 at 8192
                   // (start-up arena capped at the 8K-chunk size: a bigger chunk's arena is borrowed per request, not held while
                   // the banks are built)
                   f.chunk >= 256 ? std::min(f.chunk, 8192) / 5 + 64 : 2 * f.chunk + 128,
                   slots_.size() > 1 ? kArenaRowMb * std::min(kArenaRowsMax, int(slots_.size()) * (f.drafts + 1)) + 128 : 0})) << 20;  // + one span per batched verify row
    ck(cudaMalloc(&f.arena.base, f.arena.size)); g_arena = &f.arena; f.arena_prefill = f.arena.size;
    // --prefill-arena-mb: the prefill arena alone (bigger dense sub-chunks); the startup and decode arena keep their size,
    // the request's borrow evicts banks for the difference and they refill after the prompt
    f.arena_prefill = std::max({f.arena_prefill, size_t(std::max(0L, options.tune.arena_mb)) << 20, tqllm::prefill_arena_bytes(f.chunk)});
    // decode needs far less than a layer-major prefill (one step's temporaries); the arena shrinks after each long prompt
    size_t tot_dev = 0;
    (void) tqllm::driver_free_bytes(&tot_dev);
    const bool small_1slot = slots_.size() == 1 && tot_dev && tot_dev <= (size_t(17) << 30);
    const int min_decode_mb = small_1slot ? (f.drafts == 0 && f.dflash.empty() ? 96 : 128) : 256;
    const int decode_row_mb = tqllm::flashnext::decode_arena_row_mb(tot_dev, kArenaRowMb);
    const int decode_mb = (options.kv_unified && slots_.size() > 1) ? 160
        : std::max(min_decode_mb, slots_.size() > 1 ? decode_row_mb * std::min(kArenaRowsMax, int(slots_.size()) * (f.drafts + 1)) + 128 : 0);
    f.arena_decode = arena_mb_set ? f.arena.size : std::min(f.arena.size, size_t(decode_mb) << 20);
    f.arg_store = {"tqserve", "-"}; for (const auto & g : f.ggufs) f.arg_store.push_back(g);
    if (!f.mtp.empty()) { f.arg_store.push_back("--mtp"); f.arg_store.push_back(f.mtp); }
    if (f.gsq_rco) f.arg_store.push_back("--gsq-rco");
    for (auto & a : f.arg_store) f.argv.push_back(a.data());
    f.fixtures = std::make_unique<Fixtures>();
    f.cp = std::make_unique<Checkpoint>(int(f.argv.size()), f.argv.data(), fitq_mtp); f.cp->resident = true; f.cp->reclaim_expert_pages=f.cold_reclaim_hot; f.cp->run = options;
    f.cp->run.prefill_mxfp8_override =
        tqllm::env_flags_detail::with_env_value("TQFN_PREFILL_MXFP8", -1, tqllm::flashnext::fp8_prefill_env_override);
    if (fitq_mtp) require(f.cp->has_mtp, "FITQ --mtp: checkpoint has no MTP block; run without --mtp");
    if (!f.loop_adapter.empty()) {
        f.cp->loop_adapter = tqllm::flashnext::LoopAdapter::load(
            f.loop_adapter, f.cp->config.layers, f.cp->config.hidden, f.cp->config.hc,
            f.cp->config.ple_layers, f.loop_passes, f.loop_cd_omega);
        if (f.cp->loop_adapter->active()) {
            const auto & lc = f.cp->loop_adapter->cfg;
            std::fprintf(stderr, "tqllm: loop adapter active: passes T=%d core=%d..%d omega=%.2f ref=%s slots=%d%s\n",
                         lc.num_passes, lc.core_start, lc.core_end, lc.loop_cd_omega, lc.loop_cd_ref.c_str(),
                         f.cp->trunk_state_slots(), f.self_spec ? " + self_spec" : "");
        }
    }
    if (f.self_spec) {
        f.cp->run.self_spec = true;
        require(f.cp->loop_adapter && f.cp->loop_adapter->active(), "--self-spec requires an active --loop-adapter with T >= 2");
    }
    if (!options.exact && !f.cp->file("output.weight").folder())  // the in-place replacement is only for GGUF weights
        if (const int q = f.cp->requant_hc_mixers_q8()) std::fprintf(stderr, "tqllm: --exact off: %d hyper-connection mixer matrices BF16 -> Q8_0\n", q);
    { int dev = 0, um = 0; cudaGetDevice(&dev);
      f.cp->run.unified_memory = cudaDeviceGetAttribute(&um, cudaDevAttrPageableMemoryAccessUsesHostPageTables, dev) == cudaSuccess && um; }
    const auto & c = f.cp->config; auto & checkpoint = *f.cp; FnConfig & run = checkpoint.run; FnRuntime & rt = checkpoint.rt;
    run.one_stream = checkpoint.has_type(tqllm::GGML_X3);  // by the weights: a manifest can name an EXL3 folder too
    // a 16 GB card without m16n8 MMA (V100) drafts with the checkpoint's MTP head even when a dflash= line is given:
    // DFlash2 costs it expert slots and speed there (should_load_dflash small_volta, measured 12-16)
    const bool volta_16g = !tqllm::has_mma_m16n8() && tot_dev && tot_dev <= (size_t(17) << 30);
    const bool mtp_loaded = checkpoint.has_mtp && f.drafts > 0 &&
                            (f.dflash.empty() || !f.mtp.empty() || options.draft_keep_mtp || volta_16g);
    const uint64_t mtp_bytes = mtp_loaded ? checkpoint.mtp_bytes() : 0;
    if (run.split) {  // --split layer: this rank's trunk layers; what one rank cannot cover yet is refused
        require(!run.ep, "--split layer and --split experts cannot be combined");
        require(f.hot_map_path.empty(), "--split layer: hot/cold expert manifests run on one GPU so far");
        // layers by free device memory: each layer's trunk experts (the banks fill what is left) against what every rank
        // holds besides them (dense tensors, the MTP layer, the prefill arena, buffers)
        std::vector<uint64_t> cost(size_t(c.layers), 0);
        for (int l = 0; l < c.layers; ++l)
            for (const auto & p : checkpoint.expert_payload(l, 0)) {
                const uint64_t b = (p.type == GGML_BF16 || p.type == GGML_F16) ? uint64_t(p.bytes.size) * 34 / 64 : uint64_t(p.bytes.size);
                cost[size_t(l)] += b * uint64_t(c.experts);
            }
        const uint64_t fixed = mtp_bytes + (uint64_t(std::max(0L, run.tune.arena_mb) + 3072) << 20);
        // a discrete card's rank pins its layers' experts in RAM when they fit (build_pack_in_memory: 60 % of the RAM its box
        // gives each rank), else reads them from the GGUF per miss (2x 3090, .77 with 31 GB pinning nothing for 24 layers:
        // 28-53 tok/s vs 85-114 on one card): its layers are capped at what it can pin, less one layer for the rounding
        // ... and at most what keeps the box's 20 GB reserve beside the host K/V tail of those layers at this context and, on
        // the head rank, the prompt buffers of a full-context request (split_ram_cap)
        tqllm::HostRoom room;
        { int dev = 0, integ = 0; cudaGetDevice(&dev); cudaDeviceGetAttribute(&integ, cudaDevAttrIntegrated, dev);
          if (!integ && f.experts.empty() && f.hot_map_path.empty()) {
              const int local = std::max(1, run.split->local_ranks());
              std::ifstream mi("/proc/meminfo"); const std::string text((std::istreambuf_iterator<char>(mi)), std::istreambuf_iterator<char>());
              const uint64_t avail = tqllm::meminfo_available(text) / uint64_t(local), ram = tqllm::host_ram_bytes() / uint64_t(local);
              uint64_t attn = uint64_t(checkpoint.count_attention_slots());
              const uint64_t tail = kv_host_enabled() && context > 32768 ? uint64_t(context) - 32768 : 0;
              const uint64_t kv_tail = attn * tail * 2 * uint64_t(checkpoint.attention_kvheads) * uint64_t(checkpoint.attention_dim) * 2;
              uint64_t pack = 0; for (uint64_t x : cost) pack += x;
              const bool head = nslots > 1 || run.split->rank() == run.split->world() - 1;
              const uint64_t head_bytes = head && int(context) > 4096 ? uint64_t(context) * uint64_t(c.hidden) * (uint64_t(c.hc) + 1) * 4 : 0;
              const uint64_t fixed_host = tqllm::flashnext::kSplitHostFixed + mtp_bytes;
              const double kvp = pack ? double(kv_tail) / double(pack) : 0.0;
              const uint64_t most = tqllm::flashnext::split_ram_cap(avail, ram, tqllm::flashnext::kSplitHostReserve, head_bytes, kvp, fixed_host);
              const uint64_t cheapest = *std::min_element(cost.begin(), cost.end());
              room.limited = true; room.cap = most; room.available = avail;
              room.need_one = head_bytes + fixed_host + uint64_t(double(cheapest) * (1.02 + kvp)) + tqllm::flashnext::kSplitHostReserve;
              std::fprintf(stderr, "tqllm: --split layer: %.1f GB available here, 20 GB kept, %.1f GB for a full prompt's buffers, "
                           "%.2f GB host K/V per GB of experts, 4 GB + the MTP pack fixed: experts pinned here up to %.1f GB\n", double(avail) / 1e9,
                           double(head_bytes) / 1e9, pack ? double(kv_tail) / double(pack) : 0.0, double(most) / 1e9);
          } }
        run.ranges = tqllm::agree_split(*run.split, cost, fixed, tqllm::device_free_bytes(), run.split_at, room);
        run.lr = run.ranges[size_t(run.split->rank())];
        std::fprintf(stderr, "tqllm: --split layer rank %d of %d: trunk layers %u..%u of %d (head, MTP and sampling on every rank)\n",
                     run.split->rank(), run.split->world(), run.lr.lo, run.lr.hi - 1, c.layers);
    }
    if (const int q = checkpoint.requant_bf16_experts_q8(run.split ? int(run.lr.lo) : 0, run.split ? int(run.lr.hi) : c.layers))
        std::fprintf(stderr, "tqllm: trunk BF16/F16 experts -> Q8_0 (%d tensors)\n", q);
    if (!f.slots_auto)
        require(nslots <= tqllm::flashnext::np_max(false, f.slots, c.experts),
                "Flash-Next serves up to --np 16 unless every expert is resident (slots=" + std::to_string(c.experts) + " in the manifest)");
    rt.kv_capacity = int(context);  // per slot
    int integrated = 0; { int dev = 0; cudaGetDevice(&dev); cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, dev); }
    double pack_bytes = 0;  // the GGUF bytes of the trunk experts, about the pinned pack's size
    // --split layer: a rank packs only its own trunk layers, and the ranks of one machine share its RAM
    for (int l = 0; l < c.layers; ++l) if (!run.split || run.lr.owns(uint32_t(l)))
        for (const auto & p : checkpoint.expert_payload(l, 0)) pack_bytes += double(p.bytes.size) * c.experts;
    const double host_ram = double(tqllm::host_ram_bytes()) / (run.split ? std::max(1, run.split->local_ranks()) : 1);  // physical RAM capped by the container limit
    double pack_avail = 0, pack_beside = 0;  // the pack beside what the host tier keeps free (decode_rules.hpp); pack_avail: one rank only
    if (!integrated) {
        std::ifstream mi("/proc/meminfo"); const std::string text((std::istreambuf_iterator<char>(mi)), std::istreambuf_iterator<char>());
        if (!run.split) pack_avail = double(std::min<uint64_t>(tqllm::host_available_bytes(text), tqllm::host_ram_bytes()));
        uint64_t attn = uint64_t(checkpoint.count_attention_slots());
        const uint64_t tail = kv_host_enabled() && context > 32768 ? uint64_t(context) - 32768 : 0;
        const uint64_t rows_host = uint64_t(context) * uint64_t(c.hidden) * (nslots > 1 || run.split ? uint64_t(c.hc) + 1 : 1) * 4;
        pack_beside = double(rows_host + attn * tail * 2 * uint64_t(checkpoint.attention_kvheads) * uint64_t(checkpoint.attention_dim) * 2 +
                             mtp_bytes + tqllm::flashnext::kHostTierReserve);
    }
    // TQFN_PACK_PIN=0: disable the pinned experts pack (GGUF / non-experts= paths only). Unless TQFN_HOST_TIER_MB is set,
    // also default the host tier cap to 0 so experts stay in the page cache without HostExpertTier or POSIX_FADV_DONTNEED.
    const bool pack_pin = tqllm::env_bool("TQFN_PACK_PIN", true);
    const int64_t host_tier_mb_env = tqllm::env_int("TQFN_HOST_TIER_MB", -1, -1, 1 << 24);
    const tqllm::flashnext::HostTierCap tier_cap = tqllm::flashnext::resolve_host_tier_cap(pack_pin, host_tier_mb_env);
    bool pack_in_memory = pack_pin && build_pack_in_memory(!f.experts.empty(), integrated != 0, !f.hot_map_path.empty(), pack_bytes * 1.02, host_ram,
                                                           pack_avail, pack_beside);
    // The block is pinned here, before anything is sized for it: the system can refuse it with RAM left. It gives nothing
    // back later, so in WSL 2, where the limit is unknown and the driver takes a part of it too, the block needs the same room beside
    // it as in RAM. Without that room the experts go into the tier's pieces, and a buffer refused later gets one of them.
    PackedExperts pack; bool pack_refused = false; std::unique_ptr<char, decltype(&cudaFreeHost)> pack_host(nullptr, cudaFreeHost);
    if (pack_in_memory) {
        pack = pack_layout(checkpoint, run.split ? int(run.lr.lo) : 0, run.split ? int(run.lr.hi) : c.layers);
        pack_host.reset(tqllm::pin_whole(pack.bytes, tqllm::is_wsl() ? size_t(pack_beside) : 0, try_pin, unpin));
        if (!pack_host) { pack_refused = true; pack_in_memory = false; }
    }
    if (f.experts.empty() && !integrated && !pack_in_memory)
        std::fprintf(stderr, "tqllm: experts read from the GGUF on demand (%s)\n", !f.hot_map_path.empty() ? "hot/cold tiers" :
                     !pack_pin ? "pinned pack disabled by TQFN_PACK_PIN=0" :
                     pack_refused ? ("the system does not let the server pin " + std::to_string(pack.bytes >> 20) + " MB of RAM in one block with room for the rest").c_str() :
                     "a pinned pack would not fit this machine's RAM");
    const bool on_demand = f.experts.empty() && !integrated && !pack_in_memory && f.hot_map_path.empty();
    const auto arch = tqllm::flashnext::arch_defaults(tqllm::device_caps().cc, false, integrated);
    const bool tile_banks = arch.tile_experts;  // plain rows below sm_80
    // experts read from the GGUF on demand: a pinned host tier under the banks in the pinned pack's tiled layout (decided
    // before any bank), sized to what RAM is left beside a full-context prompt's host buffers (decode_rules.hpp)
    std::vector<size_t> tier_layer_bytes;
    if (on_demand && tier_cap.capped && tier_cap.cap_bytes == 0) {
        std::fprintf(stderr, "tqllm: host expert tier: disabled (%s)\n",
                     host_tier_mb_env == 0 ? "TQFN_HOST_TIER_MB=0" : "TQFN_PACK_PIN=0 with TQFN_HOST_TIER_MB unset");
    } else if (on_demand) {
        const auto t0 = std::chrono::steady_clock::now();
        f.tier_loader = std::make_unique<tqllm::flashnext::TierLoader>(checkpoint, tile_banks);
        std::vector<size_t> layer_bytes(size_t(c.layers), 0); uint64_t block = 0;
        for (int l = 0; l < c.layers; ++l) if (!run.split || run.lr.owns(uint32_t(l))) {
            uint64_t b = 0; for (const auto & p : f.tier_loader->parts(l, 0)) b += p.size();
            layer_bytes[size_t(l)] = size_t(b); block = std::max(block, b);
        }
        tier_layer_bytes = layer_bytes;
        std::ifstream mi("/proc/meminfo"); const std::string text((std::istreambuf_iterator<char>(mi)), std::istreambuf_iterator<char>());
        const uint64_t avail = std::min<uint64_t>(tqllm::host_available_bytes(text), tqllm::host_ram_bytes());
        uint64_t attn = uint64_t(checkpoint.count_attention_slots());
        const uint64_t tail = kv_host_enabled() && context > 32768 ? uint64_t(context) - 32768 : 0;
        // a full-context prompt's host buffers: one sequence keeps the prompt's embeddings (the MTP layer's K/V written
        // chunk by chunk, no residual rows); several sequences or --split layer the residual rows too
        const uint64_t rows_host = uint64_t(context) * uint64_t(c.hidden) * (nslots > 1 || run.split ? uint64_t(c.hc) + 1 : 1) * 4;
        const uint64_t prompt_host = rows_host + attn * tail * 2 * uint64_t(checkpoint.attention_kvheads) * uint64_t(checkpoint.attention_dim) * 2;
        const uint64_t ring = 2 * uint64_t(c.experts) * block;  // the prefill stream ring: a whole layer per half (layer-outer)
        const uint64_t mtp_pack = mtp_bytes;  // pinned below
        uint64_t total_expert_bytes = 0; int owned = 0;
        for (size_t b : layer_bytes) if (b) { total_expert_bytes += uint64_t(b) * uint64_t(c.experts); ++owned; }
        const uint64_t owned_experts = uint64_t(owned) * uint64_t(c.experts);
        const uint64_t mean = owned_experts ? total_expert_bytes / owned_experts : 0;
        // the blocks the RAM holds at the mean expert size (each size class gets its share of the bytes)
        const int want = tqllm::flashnext::host_tier_blocks(avail, prompt_host + mtp_pack, ring, tqllm::flashnext::kHostTierReserve, mean,
                                                            owned_experts, 2 * c.experts);
        const uint64_t taken = prompt_host + mtp_pack + ring + tqllm::flashnext::kHostTierReserve;
        const uint64_t raw_budget = avail > taken ? avail - taken : 0;
        const size_t min_tier = tqllm::HostExpertTier::least_bytes(layer_bytes, c.experts);
        const size_t least = std::max(size_t(2 * c.experts) * block, min_tier);
        // a small base that always stays, the rest as chunks: a buffer the system refuses later gets one of them back
        const size_t chunk = size_t(tqllm::flashnext::kHostTierChunk);
        const auto sizing = tqllm::flashnext::plan_host_tier_sizing(
            tier_cap, raw_budget, total_expert_bytes, owned_experts, mean, want, min_tier, least, chunk,
            tqllm::flashnext::host_tier_chunks(prompt_host, bool(run.split)));
        const uint64_t budget_bytes = sizing.budget_bytes;
        f.tier_fixed = sizing.fixed_chunks;
        size_t bytes = sizing.base_bytes;
        if (bytes && f.tier_fixed > 0 && owned_experts && uint64_t(want) == owned_experts) {
            const size_t fixed_bytes = size_t(f.tier_fixed) * chunk;
            const size_t max_base = budget_bytes > fixed_bytes ? size_t(budget_bytes - fixed_bytes) : bytes;
            bytes = tqllm::HostExpertTier::full_base_bytes(layer_bytes, bytes, max_base, chunk, f.tier_fixed, c.experts);
        }
        if (bytes && !(f.tier_mem = try_pin(bytes))) {
            std::fprintf(stderr, "tqllm: host expert tier: the system did not let the server pin %.0f MB: no tier, slower\n", bytes / 1048576.0);
            bytes = 0; f.tier_fixed = 0;
        }
        int blocks = bytes ? tqllm::HostExpertTier::blocks_for(layer_bytes, bytes) : 0;
        if (blocks > 0) {
            auto * loader = f.tier_loader.get();
            // the elastic chunks hold experts with the RAM a long prompt's host buffers take while no such prompt runs
            // (--split layer never attaches elastic chunks at startup, idle, or request start, so reserve 0 slots there)
            const int chunks = sizing.elastic_chunks;
            f.tier_owned.assign(size_t(c.layers), 0);
            for (int l = 0; l < c.layers; ++l) f.tier_owned[size_t(l)] = !run.split || run.lr.owns(uint32_t(l));
            f.tier = std::make_unique<tqllm::HostExpertTier>(c.layers, c.experts, layer_bytes, f.tier_mem, bytes,
                [loader](int layer, int expert, char * dst) { loader->load(layer, expert, dst); }, 8,
                chunk, f.tier_fixed + chunks, 0, std::vector<int>{}, 1.0, f.tier_fixed);
            f.tier_thread = std::this_thread::get_id();
            f.tier_giver = std::make_unique<tqllm::PinnedGiver>([&f](size_t need) -> size_t {
                if (!f.tier || std::this_thread::get_id() != f.tier_thread) return 0;
                if (auto & pre = DecodeModel::stage().pre; pre.valid()) pre.wait();
                if (cudaDeviceSynchronize() != cudaSuccess) return 0;
                const size_t given = tqllm::give_back_chunk(*f.tier, unpin);
                if (given) {
                    f.tier_idle_attached = false;
                    f.tier_limit.refused(f.tier_need, f.tier->attached_chunks());
                    std::fprintf(stderr, "tqllm: host expert tier: %.1f GB given back, the system refused to pin %.0f MB\n", given / 1e9, need / 1048576.0);
                }
                return given;
            });
            if (!tqllm::attach_fixed(*f.tier, f.tier_fixed, try_pin, unpin)) f.tier_limit.refused(0, f.tier->attached_chunks());
            blocks = f.tier->blocks(); bytes += size_t(f.tier->attached_chunks()) * chunk;
            f.tier_rows_per_token = rows_host / std::max<uint64_t>(1, context);
            f.tier_kv_per_token = attn * 2 * uint64_t(checkpoint.attention_kvheads) * uint64_t(checkpoint.attention_dim) * 2;
            f.tier_ring_half = uint64_t(c.experts) * block;  // fitted at each request start (after the MTP pack is pinned)
            if (tile_banks) { tqllm_cuda::set_tiled_experts(true); run.tile_experts = true; }  // the tier holds the pinned pack's tiled layout
        }
        if (f.tier && f.tier->chunks() > f.tier_fixed)
            std::fprintf(stderr, "tqllm: host expert tier: %d elastic chunks of %.0f MB (attached while idle as RAM allows)\n",
                         f.tier->chunks() - f.tier_fixed, chunk / 1048576.0);
        std::fprintf(stderr, "tqllm: host expert tier: %d blocks of %.2f MB mean (%d size classes) = %.1f GB pinned (%.1f GB available, %.1f GB kept for a full prompt's host buffers, %.1f GB ring, %.0f GB reserve) in %.1f s\n",
                     blocks, mean / 1e6, f.tier ? f.tier->classes() : 0, bytes / 1e9, avail / 1e9, prompt_host / 1e9, ring / 1e9,
                     tqllm::flashnext::kHostTierReserve / 1e9, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }
    size_t device_total = 0;
    const size_t device_free = tqllm::device_free_bytes(&device_total);
    const bool small_eligible = (!f.experts.empty() || pack_in_memory || on_demand) && f.hot_map_path.empty();
    run.small_card = tqllm::flashnext::is_small_card(device_free, device_total, small_eligible, f.slots_auto, f.slots, c.experts);
    run.parallel = slots_.size() > 1;
    // Check whether at least one owned trunk layer has expert projections supported by CpuMissPool, and whether
    // auto-enable (TQFN_CPU_MISS unset) applies (GGML_TQT is opt-in via explicit TQFN_CPU_MISS=N).
    bool trunk_cpu_fmt = false, trunk_cpu_auto = false;
    for (int l = 0; l < c.layers; ++l) {
        if (run.split && !run.lr.owns(uint32_t(l))) continue;
        const auto pl = checkpoint.expert_payload(l, 0);
        if (tqllm::flashnext::cpu_miss_supports_type(int(pl[0].type)) &&
            tqllm::flashnext::cpu_miss_supports_type(int(pl[1].type)) &&
            tqllm::flashnext::cpu_miss_supports_type(int(pl[2].type)))
            trunk_cpu_fmt = true;
        const bool mma = tqllm::has_mma_m16n8();
        if (tqllm::flashnext::cpu_miss_auto_type(int(pl[0].type), mma) &&
            tqllm::flashnext::cpu_miss_auto_type(int(pl[1].type), mma) &&
            tqllm::flashnext::cpu_miss_auto_type(int(pl[2].type), mma))
            trunk_cpu_auto = true;
        if (trunk_cpu_fmt && trunk_cpu_auto) break;
    }
    run.trunk_cpu_fmt = trunk_cpu_fmt;
    run.trunk_cpu_auto = trunk_cpu_auto;
    // One sequence: adaptive draft length (stop below a 0.9 draft probability, next-layer prediction for 6-token blocks):
    // 3090 chat +1.5 %, 32K +3 %; GB10 32K +4.4 %; text identical to drafts=3 (verify is batch-invariant). Not while a
    // CPU expert pool serves the misses: it takes blocks of at most its row budget (decode_rules.hpp sequence_drafts).
    // The pool only runs with --exact off, so the 16 GB cards that must run exact (the small-card path, 107 of 512 experts
    // resident) keep the adaptive block instead of the pool's 3 drafts.
    // --np > 1 verifies every slot's full block, so it keeps the manifest's drafts
    const int manifest_drafts = f.drafts;
    // the decode pool's row budget (0: no pool): the banks' verify floor and the memory plan's draft count follow it, so a
    // plan can no longer assume a 4-row block for a card whose pool does not run (11-12)
    auto cpu_pool_rows_now = [&] {
        return tqllm::flashnext::cpu_pool_rows(tqllm::flashnext::cpu_miss_threads(tqllm::flashnext::cpu_miss_env(),
                                                                                  run.exact, int(std::thread::hardware_concurrency()),
                                                                                  run.small_card && run.parallel, tqllm::flashnext::kCpuMissPoolBuilt,
                                                                                  f.tier != nullptr, slots_.size() == 1 && !run.small_card, trunk_cpu_fmt, trunk_cpu_auto), run.small_card);
    };
    if (slots_.size() == 1) {
        const DraftPlan plan = sequence_drafts(f.drafts, run.exact,
                                               tqllm::flashnext::cpu_miss_env(),
                                               int(std::thread::hardware_concurrency()), !f.slots_auto && f.slots >= c.experts,
                                               run.small_card, f.tier != nullptr, trunk_cpu_fmt, trunk_cpu_auto);
        f.drafts = plan.drafts;
        if (plan.adaptive) {
            run.draft_tau = tqllm::flashnext::mtp_draft_tau(tqllm::device_caps().cc, c.experts, integrated);
            run.predict_n = 6;
        }
    }
    if (run.small_card) {
        // the dense fp16 cache holds one layer (measured high-water 119 MB on Flash-Next IQ3_S), not 600 MB
        if (!run.tune.dense_cache_set) run.tune.dense_cache_mb = std::min(run.tune.dense_cache_mb, 160L);
        // 256 experts stage as two even slices of 128 (192 + 64 at the default): 325 MB less staging, the same slice count;
        // a prompt the engine chunk covers takes 64-expert slices per request (decode_rules.hpp small_card_stage)
        if (!run.tune.stage_set) run.tune.stage = std::min(run.tune.stage, 128);
    }
    checkpoint.cold_overlap=f.cold_overlap;
    if (!f.hot_map_path.empty()) {
        f.hot_map.resize(size_t(c.layers) * c.experts);
        std::ifstream map(f.hot_map_path, std::ios::binary);
        require(bool(map.read(reinterpret_cast<char *>(f.hot_map.data()), std::streamsize(f.hot_map.size() * 4))) && map.peek() == EOF,
                "hot/cold: map size differs");
        const int hot_count = validate_hot_map(f.hot_map, c.layers, c.experts);
        f.slots = hot_cache_slots(hot_count, f.hot_slots); f.slots_auto = false;
        if (!f.cold_store_path.empty()) {
            f.cold_store = std::make_unique<ColdExpertStore>(f.cold_store_path, size_t(c.hidden)*c.expert_ff/64*18,
                ColdExpertStore::identity(f.ggufs, f.hot_map, size_t(c.hidden)*c.expert_ff/64*18));
            f.cold_store->profile(tqllm::debug_on("mem"));
            f.cold_store->fast_verification(f.cold_fast);
            for (int l=0;l<c.layers;++l) for (int e=0;e<c.experts;++e)
                if (!expert_is_hot(f.hot_map,l,c.experts,e))
                    require(f.cold_store->contains(l,e) && (!f.cold_fast || f.cold_store->contains_fast(l,e)), "cold store: missing expert or fast checksum");
            std::fprintf(stderr,"tqllm: cold store enabled; no runtime Q2 conversion\n");
        }
        f.cold_cache = std::make_unique<MixedExpertCache>(c.layers, c.experts, c.hidden, c.expert_ff, f.cold_slots,
                size_t(2) << 30, [state = &f, cp = &checkpoint](int layer, int expert) {
            auto & f = *state; auto & checkpoint = *cp; const auto & c = cp->config;
            require(!expert_is_hot(f.hot_map, layer, c.experts, expert), "cold cache requested a hot expert");
            const auto key = std::make_pair(layer, expert);
            if(f.cold_fetch_queue)return f.cold_fetch_queue->demand({key})[0].get();
            if(f.cold_mmap)return mapped_cold_payload(f,layer,expert);
            auto payload = f.cold_host.get(key, [&] {
                std::array<std::vector<char>,3> raw;
                if (f.cold_store) raw = f.cold_store->load(layer, expert);
                else {
                const auto src = checkpoint.expert_payload(layer, expert);
                for (int m = 0; m < 3; ++m) {
                    const size_t count = size_t(c.hidden) * c.expert_ff; uint64_t block=0, bytes=0;
                    require(tqllm::gguf_block_layout(src[m].type,block,bytes) && count % block == 0 && count / block * bytes == src[m].bytes.size,
                            "cold Q2: source layout differs");
                    raw[m] = tqllm::requantize_gsq_q2_parallel(src[m].type,src[m].bytes.data,count,size_t(block),size_t(bytes),
                            std::max(1u,std::min(8u,std::thread::hardware_concurrency())));
                }
                }
                return raw;
            });
            std::array<ExpertPayload,3> result;
            for(int m = 0; m < 3; ++m) result[m] = {tqllm::GGML_GSQ_Q2_0, {(*payload)[m].data(), (*payload)[m].size()}, payload, true};
            return result;
        }, nullptr);
        if(f.cold_readers) {
            f.cold_read_pool=std::make_unique<ExpertReadPool>(unsigned(f.cold_readers));
            if(f.cold_prefetch_k) {
                f.cold_fetch_queue=std::make_unique<ColdFetchQueue>(*f.cold_read_pool,size_t(2*f.cold_prefetch_k),
                    [state=&f](ColdFetchQueue::Key key){return mapped_cold_payload(*state,key.first,key.second);});
                checkpoint.cold_prefetch=[state=&f](int layer,const std::vector<int> & ids) {
                    auto & f=*state;const auto & c=f.cp->config;
                    auto ranked=rank_expert_predictions(ids,c.topk,f.cold_prefetch_k,[&](int id){
                        return id>=0 && id<c.experts && !expert_is_hot(f.hot_map,layer,c.experts,id) && !f.cold_cache->resident(layer,id);
                    });
                    f.cold_fetch_queue->prefetch(layer,ranked);
                };
            }
            f.cold_cache->set_batch_source([state=&f](int layer,const std::vector<int> & ids) {
                auto & f=*state;std::vector<ColdExpertMemo::Key> keys;
                for(int id:ids) {
                    require(!expert_is_hot(f.hot_map,layer,f.cp->config.experts,id),"cold reader requested a hot expert");
                    keys.emplace_back(layer,id);
                }
                if(f.cold_fetch_queue) {
                    auto jobs=f.cold_fetch_queue->demand(keys);std::vector<std::array<ExpertPayload,3>> out;
                    for(auto & job:jobs)out.push_back(job.get());return out;
                }
                if(f.cold_mmap) {
                    std::vector<std::future<std::array<ExpertPayload,3>>> jobs;
                    for(int id:ids)jobs.push_back(f.cold_read_pool->submit([state,layer,id]{return mapped_cold_payload(*state,layer,id);}));
                    std::vector<std::array<ExpertPayload,3>> out;out.reserve(jobs.size());
                    for(auto & job:jobs)out.push_back(job.get());
                    return out;
                }
                auto raw=f.cold_host.get_batch(keys,*f.cold_read_pool,[&f](ColdExpertMemo::Key key) {return f.cold_store->load(key.first,key.second);});
                std::vector<std::array<ExpertPayload,3>> result(ids.size());
                for(size_t i=0;i<ids.size();++i)for(int p=0;p<3;++p)
                    result[i][p]={tqllm::GGML_GSQ_Q2_0,{(*raw[i])[p].data(),(*raw[i])[p].size()},raw[i],true};
                return result;
            });
        }
        if (f.cold_streaming) f.cold_cache->set_async_batch_source([state=&f](int layer,const std::vector<int> & ids) {
            auto & f=*state;std::vector<ColdFetchQueue::Key> keys;
            for(int id:ids) {
                require(!expert_is_hot(f.hot_map,layer,f.cp->config.experts,id),"cold streaming requested a hot expert");
                keys.emplace_back(layer,id);
            }
            if(f.cold_fetch_queue)return f.cold_fetch_queue->demand(keys);
            std::vector<std::shared_future<std::array<ExpertPayload,3>>> jobs;
            for(int id:ids)jobs.push_back(f.cold_read_pool->submit([state,layer,id]{return mapped_cold_payload(*state,layer,id);}).share());
            return jobs;
        });
        f.cold_cache->set_staged_misses(true);
        rt.hot_map = &f.hot_map; rt.cold_cache = f.cold_cache.get();
        std::fprintf(stderr, "tqllm: hot/cold pilot: %d current-format hot, %d Q2 cold experts per layer; %d cold GPU slots, no router mask\n",
                hot_count, c.experts - hot_count, f.cold_slots);
        std::fprintf(stderr, "tqllm: hot cache: %d GPU slots/layer for %d original-format hot experts\n", f.slots, hot_count);
    }
    (void) tqllm::device_free_bytes(&device_total);
    f.cache = std::make_unique<MixedExpertCache>(c.layers, c.experts, c.hidden, c.expert_ff, f.slots, bank_budget_bytes(f.slots_auto, f.budget_gb, device_total),
                [&checkpoint](int layer, int expert) { return checkpoint.expert_payload(layer, expert); }, nullptr);
    // experts stored at different rates: slots of their own size; the verify blocks of every sequence fit together
    const int group_drafts = f.dflash.empty() || slots_.size() < 2 ? f.drafts
        : std::max(f.drafts, tqllm::flashnext::dflash_batch_drafts(int(slots_.size()), tqllm::flashnext::kCopyWideMax, true));
    for (int l = 0; l < c.layers; ++l) {
        std::array<const tqllm::GgufTensor *, 3> stack{};
        for (size_t p = 0; p < 3; ++p) {
            const std::string name = "blk." + std::to_string(l) + "." + std::array<const char *, 3>{"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"}[p];
            stack[p] = &checkpoint.file(name).file().tensors.at(name);
        }
        tqllm::size_rate_group_slots(*f.cache, l, stack, c.topk, c.topk * (std::max(0, group_drafts) + 1) * int(slots_.size()));
    }
    for (int l = 0; l < c.layers; ++l)  // padded slots: what each expert's slot holds
        for (int p = 0; p < 3; ++p)
            if (const auto lay = checkpoint.expert_layouts(l, p)) f.cache->set_expert_layouts(l, p, lay);
    ::apply_layer_slots(*f.cache, f.experts, f.slots, f.layer_slots, slots_.size() > 1 ? int(slots_.size()) * c.topk : 0);
    int tier_warmed = 0;
    if (f.tier) {
        f.cache->set_host_tier(f.tier.get());
        const auto t0 = std::chrono::steady_clock::now();
        uint64_t total = 0; for (char o : f.tier_owned) total += o ? uint64_t(c.experts) : 0;
        tier_warmed = tqllm::flashnext::warm_host_tier(uint64_t(f.tier->blocks()), total) ? tqllm::warm_tier(*f.tier, f.tier_owned, c.experts) : 0;
        std::fprintf(stderr, "tqllm: host expert tier: %d experts read at start in %.1f s\n", tier_warmed,
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }
    // packed experts in pinned memory, tiled in place (same steps as --decode). Without an experts file (a GB10 with
    // every expert resident) the cache loads experts from the GGUF once and keeps them.
    if (!f.experts.empty() || pack_in_memory) {
    static std::vector<int32_t> keep_map; int keep_k = 0;  // TQLLM_DEBUG=keep_map (pack-file path only)
    if (pack_in_memory) {  // no experts file: the same bytes, built from the GGUF (decode_rules.hpp build_pack_in_memory)
        const auto t0 = std::chrono::steady_clock::now();
        f.packed = build_packed(checkpoint, std::max(4, std::min(32, int(std::thread::hardware_concurrency()))), std::move(pack), pack_host.get());
        (void) pack_host.release();  // f.packed has it
        checkpoint.release_expert_pages();  // the expert pages would otherwise sit beside the pinned pack
        std::fprintf(stderr, "tqllm: packed experts built from the GGUF in memory: %.1f GB in %.0f s\n", f.packed.bytes / 1e9,
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    } else {
    auto external = open_packed(f.experts);
    const auto unmap = [bytes = external.bytes](const char * p) {
        ::munmap(const_cast<char *>(p), bytes);
    };
    const std::unique_ptr<const char, decltype(unmap)> mapping(external.map, unmap);
    // TQLLM_DEBUG=keep_map:FILE (expert pruning): int32 [layers][experts], each expert's index in a compact pack or -1 (pruned); the router
    // masks pruned experts out (rt.keep_mask) and the pack holds only the kept ones (K per layer)
    if (const char * km = tqllm::debug_cstr("keep_map")) {
        keep_map.assign(size_t(c.layers) * c.experts, -1);
        FILE * mf = std::fopen(km, "rb"); require(mf && std::fread(keep_map.data(), 4, keep_map.size(), mf) == keep_map.size(), std::string("TQLLM_DEBUG=keep_map: cannot read ") + km);
        std::fclose(mf);
        std::vector<float> mask(keep_map.size());
        for (size_t i = 0; i < keep_map.size(); ++i) { mask[i] = keep_map[i] < 0 ? -INFINITY : 0.f; keep_k = std::max(keep_k, keep_map[i] + 1); }
        float * dm = nullptr; ck(cudaMalloc(reinterpret_cast<void **>(&dm), mask.size() * 4));
        ck(cudaMemcpy(dm, mask.data(), mask.size() * 4, cudaMemcpyHostToDevice)); rt.keep_mask = dm;
        size_t kept = 0; for (int32_t v : keep_map) kept += v >= 0;
        std::fprintf(stderr, "tqllm: expert pruning: %zu of %d experts kept (%d per layer in the pack, %.1f %%)\n", kept, c.layers * c.experts, keep_k, 100.0 * kept / (c.layers * c.experts));
    }
    require(external.layers == c.layers && external.experts == (keep_map.empty() ? c.experts : keep_k), "packed experts do not match the model");
    // --split layer: only this rank's layers are copied into pinned memory (map + base[l] stays valid for them)
    if (run.split) { external.lo = int(run.lr.lo); external.hi = int(run.lr.hi); }
    require(!external.tiled || tile_banks, "this expert pack is stored tiled (sm_80+ layout); below sm_80 use the GGUF, not the pack");
    check_packed_layouts(external, c.hidden, c.expert_ff, [&](int l, int e) {
        return checkpoint.expert_payload(l, e);
    });
    const auto span = packed_span(external.base, external.block, external.experts, std::max(0, external.lo), std::min(external.layers, external.hi));
    const size_t held = size_t(span.second - span.first);
    // TQFN_PACK_SHARE=1: instead of one pinned copy per process, map this rank's slice of the pack file read-only and pin the
    // page-cache pages in place (cudaHostRegister), so every tqserve on the box that opens the same file shares one copy in RAM.
    // Not with tiled banks (they rewrite the pack in place); falls back to the pinned copy when the registration is refused.
    char * host = nullptr; bool shared_map = false; char * shared_base = nullptr; size_t shared_len = 0;
    if (!tile_banks && held && tqllm::env_bool("TQFN_PACK_SHARE", false)) {
#ifndef _WIN32
        const uint64_t pg = uint64_t(::sysconf(_SC_PAGESIZE));
        const uint64_t a0 = span.first / pg * pg;
        shared_len = size_t((span.first - a0 + held + pg - 1) / pg * pg);
        const int sfd = tqllm::off_std_fds(::open(f.experts.c_str(), O_RDONLY));
        void * m = sfd >= 0 ? ::mmap(nullptr, shared_len, PROT_READ, MAP_SHARED | MAP_POPULATE, sfd, off_t(a0)) : MAP_FAILED;
        if (sfd >= 0) ::close(sfd);
        if (m != MAP_FAILED) {
            if (cudaHostRegister(m, shared_len, cudaHostRegisterReadOnly | cudaHostRegisterPortable) == cudaSuccess) {
                shared_map = true; shared_base = static_cast<char *>(m); host = shared_base + (span.first - a0);
            } else { (void) cudaGetLastError(); ::munmap(m, shared_len); }
        }
        if (!shared_map) std::fprintf(stderr, "tqllm: TQFN_PACK_SHARE: could not map and pin %s; using a private pinned copy\n", f.experts.c_str());
#endif
    }
    if (!shared_map) ck(tqllm::pin_host(reinterpret_cast<void **>(&host), held));
    std::unique_ptr<char, decltype(&cudaFreeHost)> pinned(shared_map ? nullptr : host, cudaFreeHost);
    if (shared_map) std::fprintf(stderr, "tqllm: packed experts mapped from %s and pinned in place (shared page cache): %.1f GB\n", f.experts.c_str(), double(held) / 1e9);
    else {
        const auto t_load0 = std::chrono::steady_clock::now();
        constexpr size_t kChunk = size_t(32) << 20;
        const size_t n_chunks = held ? (held + kChunk - 1) / kChunk : 0;
        const unsigned hw = std::thread::hardware_concurrency();
        const size_t n_threads = std::min<size_t>({size_t(8), std::max<size_t>(1, hw ? hw : 4), std::max<size_t>(1, n_chunks)});
#ifndef _WIN32
        const int fd = tqllm::off_std_fds(::open(f.experts.c_str(), O_RDONLY)); require(fd >= 0, "cannot reopen " + f.experts);
        std::atomic<size_t> next_chunk{0};
        std::atomic<bool> failed{false};
        std::mutex err_mu;
        std::string err_msg;
        auto worker = [&] {
            for (;;) {
                if (failed.load(std::memory_order_relaxed)) break;
                const size_t ci = next_chunk.fetch_add(1, std::memory_order_relaxed);
                if (ci >= n_chunks) break;
                const size_t off0 = ci * kChunk;
                const size_t want = std::min(kChunk, held - off0);
                size_t done = 0;
                while (done < want) {
                    const ssize_t r = ::pread(fd, host + off0 + done, want - done, off_t(span.first + off0 + done));
                    if (r < 0) {
                        if (errno == EINTR) continue;
                        std::lock_guard<std::mutex> lk(err_mu);
                        if (err_msg.empty()) err_msg = "pread failed on " + f.experts + ": " + std::strerror(errno);
                        failed.store(true, std::memory_order_relaxed);
                        break;
                    }
                    if (r == 0) {
                        std::lock_guard<std::mutex> lk(err_mu);
                        if (err_msg.empty()) err_msg = "short read of " + f.experts;
                        failed.store(true, std::memory_order_relaxed);
                        break;
                    }
                    done += size_t(r);
                }
            }
        };
        if (n_threads <= 1) {
            worker();
        } else {
            std::vector<std::thread> readers;
            readers.reserve(n_threads);
            for (size_t i = 0; i < n_threads; ++i) readers.emplace_back(worker);
            for (auto & t : readers) t.join();
        }
        ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
        ::close(fd);
        require(!failed.load(), err_msg);
#else
        std::ifstream ef(f.experts, std::ios::binary);
        require(bool(ef), "cannot reopen " + f.experts);
        ef.seekg(std::streamoff(span.first), std::ios::beg);
        require(bool(ef), "cannot seek " + f.experts);
        for (size_t done = 0; done < held;) {
            const size_t want = std::min(kChunk, held - done);
            ef.read(host + done, std::streamsize(want));
            const std::streamsize got = ef.gcount();
            require(got > 0, "short read of " + f.experts);
            done += size_t(got);
        }
#endif
        std::fprintf(stderr, "tqllm: packed experts loaded into pinned memory: %.1f GB in %.1f s (%zu threads)\n",
                     double(held) / 1e9, std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load0).count(), n_threads);
    }
    validate_slot_pack(external, {host, held}, span.first, c.hidden, c.expert_ff, [&](int l, int e) {
        return checkpoint.expert_payload(l, e);
    });
    external.map = (shared_map ? host : pinned.release()) - span.first; external.bytes = held;
    f.packed = std::move(external);
    }
    require(!f.packed.tiled || tile_banks, "this expert pack is stored tiled (sm_80+ layout); below sm_80 use the GGUF, not the pack");
    if (!f.packed.tiled && tile_banks) {
        for (int l = 0; l < f.packed.layers; ++l) {
            if (!f.packed.has(l)) continue;
            size_t off = 0; const auto bpbs = expert_tile_bpbs(checkpoint, l);  // the grouped kernels' id, not u4h_id (UD types)
            for (int pp = 0; pp < 3; ++pp) {
                const int cols = pp == 2 ? c.expert_ff : c.hidden, rows = pp == 2 ? c.hidden : c.expert_ff;
                const int bpb = bpbs[size_t(pp)]; const size_t dsz = f.packed.sizes[l][2 * pp];
                if (bpb) {
                    require(rows % 16 == 0 && (cols / 32) % 4 == 0 && dsz == size_t(rows) * (cols / 32) * bpb, "tileable expert part with an unexpected layout");
                    std::vector<std::thread> th;
                    for (int w = 0; w < 16; ++w) th.emplace_back([&, w] {
                        std::vector<char> tmp(dsz);
                        for (int e = w; e < f.packed.experts; e += 16) {
                            char * d = const_cast<char *>(f.packed.map) + f.packed.base[l] + uint64_t(e) * f.packed.block[l] + off;
                            tqllm_cuda::tile_expert_rows(d, tmp.data(), rows, cols, bpb); std::memcpy(d, tmp.data(), dsz);
                        }
                    });
                    for (auto & t : th) t.join();
                }
                off += dsz + f.packed.sizes[l][2 * pp + 1];
            }
        }
        f.packed.tiled = true;
    }
    if (f.packed.tiled) { tqllm_cuda::set_tiled_experts(true); run.tile_experts = true; }
    // the CPU pool reads the pinned copy whenever it runs (decode_rules.hpp); the GGUF expert pages would hold the experts twice
    if (tqllm::flashnext::cpu_pool_reads_packed(tqllm::flashnext::cpu_miss_env(), run.exact,
                                                int(std::thread::hardware_concurrency()), run.small_card && run.parallel, f.tier != nullptr, slots_.size() == 1 && !run.small_card, trunk_cpu_fmt, trunk_cpu_auto)) {
        static CpuPackedView pv; pv = CpuPackedView{}; pv.map = f.packed.map; pv.base = f.packed.base; pv.block = f.packed.block;
        pv.sizes = f.packed.sizes; pv.tiled = f.packed.tiled; pv.layers = f.packed.layers;
        for (int l = 0; l < f.packed.layers; ++l) pv.fmt.push_back(expert_u4h_ids(checkpoint, l));
        g_cpu_packed = &pv; std::printf("tqllm: CPU miss pool reads the pinned packed experts\n");
    }
    PackedExperts * pk = &f.packed;
    if (!keep_map.empty()) {
        const int32_t * km = keep_map.data(); const int E = c.experts;
        f.cache->set_prepacked([pk, km, E](int layer, int id) -> const char * {
            if (!pk->has(layer)) return nullptr; const int32_t q = km[size_t(layer) * E + id]; return q < 0 ? nullptr : pk->at(layer, q); }, true);
        g_cpu_packed = nullptr;  // the CPU pool's packed view indexes by global id: off with a compact pack
    } else
    f.cache->set_prepacked([pk](int layer, int id) -> const char * { return pk->has(layer) ? pk->at(layer, id) : nullptr; }, true);
    if (select_refill_policy(bool(f.cp->run.split), f.cp->run.unified_memory, false, tqllm::has_mma_m16n8()).slot_waits)
        f.cache->set_drip_slot_waits(true);
    }
    // RAM still available now (after the pinned pack, cgroup-aware): whether the per-layer embedding can stay cached
    const auto ple_available = [] { std::ifstream mi("/proc/meminfo"); const std::string t((std::istreambuf_iterator<char>(mi)), std::istreambuf_iterator<char>());
                                    return double(tqllm::host_available_bytes(t)); };
    {   // the per-layer token embedding is read at every token: cold pages cost each new token a disk wait (decode_rules.hpp)
        const auto t0 = std::chrono::steady_clock::now();
        if (const size_t n = checkpoint.warm_tensors(8, run.owns_ple(c) ? host_ram : 0., ple_available()))
            std::fprintf(stderr, "tqllm: per-layer token embedding cached: %.1f GB in %.0f s\n", n / 1e9,
                         std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }
    // MTP experts prepacked in pinned memory (when the checkpoint carries or loads an MTP block)
    // all experts resident (GB10): the MTP block's experts too, so its prefill catch-up can run whole chunks
    const bool volta_small = run.small_card && !tqllm::has_mma_m16n8();
    const int default_mtp_slots = run.small_card
        ? tqllm::flashnext::small_card_mtp_slots(!volta_small, c.experts,
                                                 volta_small && c.layers > 0 ? int(checkpoint.expert_type(0, 0)) : int(GGML_BF16))
        : (f.slots >= c.experts ? c.experts : 256);
    const int mtp_slots = tqllm::env_flags_detail::with_env_value(
        "TQFN_MTP_SLOTS", default_mtp_slots,
        [&](const char * raw) { return tqllm::flashnext::parse_mtp_slots(raw, default_mtp_slots, c.experts); });
    auto fill_mtp_pack = [&](bool tiles) {  // every MTP expert into its pinned pack
        tqllm::fill_expert_prepack(f.mtp_packed, f.mtp_block, c.experts, 16, [&](int e) { return repack_expert(checkpoint, c.layers, e, tiles); });
    };
    if (mtp_loaded) {
        if (const int q = checkpoint.requant_mtp_experts_q8())
            std::fprintf(stderr, "tqllm: MTP BF16 experts -> Q8_0 (%d tensors)\n", q);
        f.mtp_cache = std::make_unique<MixedExpertCache>(c.layers + 1, c.experts, c.hidden, c.expert_ff, mtp_slots, size_t(mtp_slots) * (6u << 20) + (64u << 20),
                        [&checkpoint](int layer, int expert) { return checkpoint.expert_payload(layer, expert); }, nullptr);
        const auto first = repack_expert(checkpoint, c.layers, 0, run.tile_experts); for (const auto & p : first) f.mtp_block += p.size();
        ck(tqllm::pin_host(reinterpret_cast<void **>(&f.mtp_packed), f.mtp_block * size_t(c.experts)));
        DecodeModel::mtp_emb_pinned(c.hidden);  // its first long prompt does not pay the pinned allocation
        fill_mtp_pack(run.tile_experts);
        char * mp = f.mtp_packed; const size_t mb = f.mtp_block; const int L = c.layers;
        f.mtp_cache->set_prepacked([mp, mb, L](int layer, int id) -> const char * { return layer == L ? mp + size_t(id) * mb : nullptr; }, true);
    } else if (f.dflash.empty()) {
        f.drafts = 0;
    }
    if (!options.ablate.empty()) tqllm::flashnext::ablation().load(options.ablate, c.hidden, c.layers);  // --ablate FILE (fn_ablate.hpp): before any capture
    std::fprintf(stderr, "tqllm: Flash-Next ready: %d layers, %d experts, %d slots/layer, context %u, %d drafts\n",
                 c.layers, c.experts, f.slots, context, f.drafts);
    // warm-up: one short prompt uploads every dense weight and creates every expert bank now, so the first request is
    // not slowed by it and free-memory readings (the prefill borrow) are true from the start
    tqllm_cuda::qsa_reserve_split_scratch();  // decode attention scratch before the banks take the free memory
    // MMQ kernels load before the banks take the free memory
    // DFlash2 drafter (manifest dflash=): check predicted full-bank residency when slots=auto has not sized banks yet
    // (before warm-up f.slots is still initial 8), and keep within free VRAM beside banks, drafter weights, and reserve.
    // Under TQFN_PACK_PIN=0 f.packed.layers is 0; compute full bank bytes from the pack when present, or (only when the
    // user set TQFN_PACK_PIN=0) from sized slots, measured tier sizes, or expert 0's repacked layout (without POSIX_FADV_DONTNEED).
    // When no switches are set and the pack did not fit in RAM (pack_pin && !f.packed.layers), keep 0 as on main.
    size_t full_banks_bytes = 0;
    if (f.slots_auto && (f.packed.layers || !pack_pin)) {
        for (int l = 0; l < c.layers; ++l) {
            if (run.split && !run.lr.owns(uint32_t(l))) continue;
            size_t lb_bytes = 0;
            if (l < f.packed.layers && f.packed.has(l)) {
                lb_bytes = tqllm::prefill_mul_sat(size_t(f.packed.block[l]), size_t(c.experts));
            } else if (const auto lb = f.cache->layer_bank_bytes(l); lb.banked()) {
                lb_bytes = lb.at(c.experts);
            } else if (size_t(l) < tier_layer_bytes.size() && tier_layer_bytes[size_t(l)]) {
                lb_bytes = tqllm::prefill_mul_sat(tier_layer_bytes[size_t(l)], size_t(c.experts));
            } else if (f.hot_map_path.empty()) {
                size_t b = 0;
                for (const auto & p : repack_expert(checkpoint, l, 0, false)) b = tqllm::prefill_add_sat(b, p.size());
                lb_bytes = tqllm::prefill_mul_sat(b, size_t(c.experts));
            }
            full_banks_bytes = tqllm::prefill_add_sat(full_banks_bytes, lb_bytes);
        }
    }
    const size_t pre_banks_full = full_banks_bytes;
    std::error_code dflash_ec;
    const size_t dflash_est = f.dflash.empty() ? 0 : size_t(std::filesystem::file_size(f.dflash, dflash_ec));
    const size_t pre_keep = (slots_.size() > 1 ? f.arena_decode : 0) + tqllm::flashnext::small_card_auto_keep_bytes(true);
    bool pre_resident = (f.slots >= c.experts) ||
        (f.slots_auto && pre_banks_full > 0 &&
         tqllm::device_free_bytes() > tqllm::prefill_add_sat(pre_banks_full, tqllm::prefill_add_sat(dflash_est, pre_keep)));
    if (run.split) {
        int load_vote = pre_resident ? 1 : 0;
        DecodeModel::split_min(*run.split, &load_vote);
        pre_resident = load_vote != 0;
    }
    if (tqllm::flashnext::should_load_dflash(int(slots_.size()), !f.dflash.empty(), bool(f.mtp_cache),
                                             pre_resident, f.slots_auto, checkpoint.run.unified_memory,
                                             volta_small, options.has_mmproj)) {
        PersistentAlloc keep;
        const int dvocab = checkpoint.draft_vocab_size();
        const uint32_t * dmap = checkpoint.draft_vocab_device();
        f.drafter = std::make_unique<tqllm::Dflash2Drafter>(f.dflash, c.hidden, checkpoint.vocab_rows(), float(checkpoint.epsilon), nullptr,
                                                           dmap ? dvocab : 0, dmap);
        if (slots_.size() > 1) f.drafter->set_sequences(int(slots_.size()));
        checkpoint.reserve_dfl_head_in(std::max(f.drafter->block(), tqllm::flashnext::kBatchRowsMax));
        // full 7-draft chain: tau 0.9 stopped it after 1.3-1.7 drafts (2x4090 split 11-14: python 183 -> 202, btree 162 ->
        // 180 tok/s without); prose, where the chain loses, drafts with MTP (pick_drafter)
        const int dfl_ring = (!run.split && f.drafter->ring() > 0) ? f.drafter->ring() : 0;
        f.dfl_feat_rows = size_t(std::max(dfl_ring > 0 ? dfl_ring : std::clamp(f.chunk, 64, checkpoint.run.small_card ? 16384 : 32768), tqllm::flashnext::kBatchRowsMax));
        f.dfl_feat = std::make_unique<Device<__nv_bfloat16>>(f.dfl_feat_rows * size_t(f.drafter->features()));
        std::fprintf(stderr, "tqllm: DFlash2 drafter %s: block %d, target layers %d..%d, %.0f MB%s\n", f.dflash.c_str(), f.drafter->block(),
                     f.drafter->target_layers().front(), f.drafter->target_layers().back(), f.drafter->device_bytes() / 1048576.0,
                     dmap ? (" (shortlist " + std::to_string(dvocab) + ")").c_str() : "");
    } else if (!f.dflash.empty()) {
        const char * reason = tqllm::flashnext::dflash_skip_reason(
            int(slots_.size()), true, bool(f.mtp_cache), pre_resident, f.slots_auto,
            checkpoint.run.unified_memory, volta_small, options.has_mmproj);
        std::fprintf(stderr, "tqllm: DFlash2 drafter %s not loaded (%zu slots, %s): %s\n",
                     f.dflash.c_str(), slots_.size(), reason ? reason : "unavailable",
                     f.mtp_cache ? "drafting with MTP" : "no drafting");
        if (!f.mtp_cache) f.drafts = 0;
    }
    if (tqllm::has_mma_m16n8())
        std::fprintf(stderr, "tqllm: MMQ kernels loaded: %.1f MB\n", tqllm_cuda::mmq_warm() / 1048576.0);
    // the warm model's attention state is sized by the context capacity (8 GB at 262144): it must not hold that while
    // the banks are built, or the slots are capped by it; the warm-up only needs its 64 tokens
    const int kv_capacity_full = rt.kv_capacity; rt.kv_capacity = std::min(rt.kv_capacity, 4096);
    {
        const std::string kvn = !options.kv.empty() ? options.kv : tqllm::env_string("TQFN_KV");
        const bool kv_host_is_forced = tqllm::flashnext::kv_host_forced(tqllm::env_string("TQFN_KV_HOST").c_str());
        if (!kvn.empty()) {
            const auto * kf = tqllm::flashnext::fn_resolve_kv_format(kvn);
            rt.kv_fmt = kf;
            if (!run.small_card && context <= 262144 && !kf->codecs().is_bf16() && !kv_host_is_forced) rt.kv_host_mode = 0;
        } else if (tqllm::flashnext::auto_kv_long_eligible(run.unified_memory, options.exact_strict, slots_.size(),
                                                          context, f.slots_auto, f.packed.layers > 0, pack_pin,
                                                          full_banks_bytes > 0)) {
            const size_t banks_full = full_banks_bytes;
            const size_t fr_now = tqllm::device_free_bytes();
            const size_t keep_all = tqllm::prefill_add_sat(banks_full, size_t(2176) << 20);
            const bool all_experts_fit = fr_now > keep_all;
            if (!run.small_card || (all_experts_fit && context >= 262144)) {
                int attn_cnt = checkpoint.count_attention_slots();
                // Leave headroom for warm-up, graph pools, and the 1024 MiB decode reserve so all expert banks stay resident.
                const size_t headroom = fr_now > keep_all ? fr_now - keep_all : 0;
                auto kv_state_of = [&](const tqllm::KvFormat * kf) {
                    const size_t kv_pos = kf->key_bytes(1, checkpoint.attention_kvheads, checkpoint.attention_dim)
                                        + kf->value_bytes(1, checkpoint.attention_kvheads, checkpoint.attention_dim);
                    return tqllm::prefill_context_bytes(int(context), 16, attn_cnt, checkpoint.attention_kvheads, checkpoint.attention_dim,
                                                        c.index_dim, 4, 2048, kv_pos);
                };
                const size_t warm_pad = (size_t(1024) << 20) + (f.mtp_cache ? (f.mtp_bank_bytes ? f.mtp_bank_bytes : (size_t(528) << 20)) : 0);
                const size_t host_cut = headroom > warm_pad ? headroom - warm_pad : 0;
                const bool banks_fit_working = fr_now > banks_full + warm_pad;
                const tqllm::flashnext::FnAutoKvRequest kv_req{
                    headroom, host_cut, run.small_card, int(context), all_experts_fit,
                    banks_fit_working, run.exact, options.exact_strict, tqllm::KvModelFamily::Qwen4};
                const auto pick = tqllm::flashnext::fn_select_auto_kv_from_registry(kv_req, kv_state_of);
                if (!pick.format) throw std::runtime_error("Flash-Next: no eligible auto KV format registered");
                rt.kv_fmt = pick.format;
                if (pick.disable_host_kv && !kv_host_is_forced) rt.kv_host_mode = 0;
            } else {
                rt.kv_fmt = tqllm::kv_format("bf16");
            }
        } else {
            rt.kv_fmt = tqllm::kv_format("bf16");
        }
        const auto & kf = kv_fmt(&checkpoint);
        const size_t kv_pos = kf.key_bytes(1, checkpoint.attention_kvheads, checkpoint.attention_dim)
                            + kf.value_bytes(1, checkpoint.attention_kvheads, checkpoint.attention_dim);
        std::fprintf(stderr, "tqllm: Flash-Next KV format: %s (%zu B/pos, host_kv %s)\n",
                     kf.name(), kv_pos, kv_host_enabled(&checkpoint) ? "on" : "off");
    }
    // the device memory a full context keeps beside the banks (memory_plan.hpp context_keep: attention state less the
    // K/V that lives in host memory in decode, and the decode reserve)
    auto mem_shape = [&] {
        tqllm::flashnext::MemShape m;
        m.attention_layers = checkpoint.count_attention_slots();
        m.kv_heads = checkpoint.attention_kvheads; m.head_dim = checkpoint.attention_dim; m.index_dim = c.index_dim;
        m.experts = c.experts; m.topk = c.topk;
        const auto & kf = kv_fmt(&checkpoint);
        if (!kf.codecs().is_bf16())
            m.kv_pos_bytes = kf.key_bytes(1, m.kv_heads, m.head_dim) + kf.value_bytes(1, m.kv_heads, m.head_dim);
        return m;
    };
    auto mem_run = [&] {
        tqllm::flashnext::MemRun r; r.context = int(context); r.kv_host = kv_host_enabled(&checkpoint);
        r.kv_host_keep = fn_kv_host_keep(checkpoint);
        r.sequences = slots_.size(); r.small_card = run.small_card; r.caching = caching(); r.manifest_drafts = f.drafts;
        r.dflash = f.drafter != nullptr;
        r.kv_unified = run.kv_unified;
        r.pool_rows = cpu_pool_rows_now();
        r.qsa_from = run.qsa_from;
        r.mma_m16n8 = tqllm::has_mma_m16n8();
        return r;
    };
    auto context_keep = [&] {
        const auto k = tqllm::flashnext::context_keep(mem_shape(), mem_run());
        return std::pair<size_t, size_t>{k.state, k.reserve};
    };
    // the warm-up's steps (64 and 512 tokens) need a fraction of the start-up arena and of the staging halves: hold only
    // that while the banks are built, so the slot count is not capped by buffers the warm-up does not use
    if (const size_t warm_arena = std::max(f.arena_decode, tqllm::prefill_arena_bytes(512)); f.arena.size > warm_arena) {
        ck(cudaFree(f.arena.base)); ck(cudaMalloc(&f.arena.base, warm_arena)); f.arena.size = warm_arena; f.arena.used = 0; }
    checkpoint.preload_a8_mats();
    checkpoint.rt.fp8_allow_alloc = false;  // warm-up must not allocate prefill MXFP8 buffers before slots=auto sizes banks
    const int stage_full = run.tune.stage; run.tune.stage = std::min(run.tune.stage, 32);
    size_t warm_free_before_exit = 0, warm_kv_bytes = 0;
    { const auto w0 = std::chrono::steady_clock::now();
      DecodeModel warm(checkpoint, *f.fixtures, *f.cache, 640 + 3 * 64);  // 64 + 512 tokens, then up to three slots=auto rebuilds of 64
      if (warm.miss_stream) f.cache->set_miss_stream(warm.miss_stream);
      std::vector<int> ids(rt.hot_map ? 1 : 64); for (int i = 0; i < int(ids.size()); ++i) ids[size_t(i)] = 1000 + (i * 37) % 50000;
      auto rows = warm.step(ids); ck(cudaDeviceSynchronize());
      if (ids.size() > 1) { (void) warm.step(std::vector<int>{1000}); ck(cudaDeviceSynchronize()); }
      // then one 512-token layer-major chunk: the prefill kernels' modules load and the pinned buffers and resident
      // router copies are created now (nsys: 0.3 s of module loads and pinned allocations inside the first prompt)
      // (needs the prepacked expert file: a GB10 build keeps every expert resident and has none)
      // (--split layer: this rank's first layer; layer 0 has no bank on rank 1, and both ranks must run the same steps)
      const int l0 = run.split ? int(run.lr.lo) : 0;
      const bool l0_a8 = f.cache->has_layout(l0) && f.cache->bank_mat(l0, 0).fmt && f.cache->bank_mat(l0, 0).fmt->has_expert_a8();
      int packed = (f.cache->has_layout(l0) && (f.cache->bank_layout(l0).streamable() || l0_a8)) ||
                   (!run.split && f.cache->bank_ready(l0) && f.cache->slots(l0) >= c.experts) ? 1 : 0;
      if (run.split) DecodeModel::split_min(*run.split, &packed);
      if (tqllm::flashnext::warm_prefill_chunk({packed})) {
        std::vector<int> lm(512); for (int i = 0; i < 512; ++i) lm[size_t(i)] = 2000 + (i * 53) % 50000;
        (void) warm.step(lm); ck(cudaDeviceSynchronize()); warm.release_prefill(); }
      run.tune.stage = stage_full;  // requests stage their full groups (sized again under the request's borrow)
      const int head_warm_rows = (!tqllm::has_mma_m16n8() && f.drafter && ids.size() >= 16) ? 16 : 1;
      (void) checkpoint.head_argmax_rows(rows->p, head_warm_rows); rows.reset();  // the full LM head (+ Volta 16-row verify logits) loads here
      warm.mtp_experts = f.mtp_cache.get();  // the MTP layer too: its bank and weights, so the first request does not build them
      if (f.mtp_cache) { (void) warm.mtp_batch(std::vector<int>(ids.begin(), ids.begin() + std::min<size_t>(8, ids.size())), warm.res_keep->p); ck(cudaDeviceSynchronize()); }
      if (f.drafter && f.dfl_feat) {
          f.drafter->inject(f.dfl_feat->p, std::min<int>(512, int(f.dfl_feat_rows)), 0);
          ck(cudaDeviceSynchronize());
      }
      // the indexer's query projection runs only past the QSA budget (2048 positions), which no warm-up step reaches: upload
      // it now, not inside the first long prompt (GB10: 13 x 2.6 MB from the mapped file, 0.3 s of a 3.4K prompt)
      for (int l = 0; l <= c.layers; ++l)
      {
          if (const std::string name = "blk." + std::to_string(l) + ".indexer.q_proj.weight"; checkpoint.has_tensor(name) && checkpoint.is_bf16(name))
              (void) checkpoint.bf16_device(name);
          // its norm too: first used inside a decode step's graph capture, its upload failed the capture
          if (const std::string name = "blk." + std::to_string(l) + ".indexer.q_norm.weight"; checkpoint.has_tensor(name))
              (void) checkpoint.dense_device(name);
      }
      // the first long prompt would otherwise grow the staging buffers mid-request (a whole MTP bank in the catch-up, a
      // whole trunk bank in the refill): size them now, the steady state every later request already has
      if (f.mtp_cache) f.mtp_cache->reserve_staging(mtp_slots); f.cache->reserve_staging();
      // several sequences: what one sequence really holds at the full slot context, measured with a one-token probe (trunk
      // and MTP). The estimate below counts the attention state only; at 16K per slot a request start took ~990 MB against
      // 610 kept, so np 4 ran out of memory in the third request (11-01, plans/multi-user-c8-20261031.md)
      size_t measured_state = 0;
      size_t probe_kv = 0;
      if (slots_.size() > 1) {
          rt.kv_capacity = kv_capacity_full;
          { ck(cudaDeviceSynchronize()); ck(tqllm::trim_device_pool()); }
          const size_t before = tqllm::device_free_bytes();
          if (tqllm::debug_on("seqmem")) std::fprintf(stderr, "SEQMEM probe begin (capacity %d)\n", kv_capacity_full);
          {
              DecodeModel probe(checkpoint, *f.fixtures, *f.cache, 64);
              if (probe.miss_stream) f.cache->set_miss_stream(probe.miss_stream);
              probe.mtp_experts = f.mtp_cache.get();
              auto pr = probe.step(std::vector<int>{1000}); ck(cudaDeviceSynchronize());
              if (f.mtp_cache) { (void) probe.mtp_batch(std::vector<int>{1000}, probe.res_keep->p); ck(cudaDeviceSynchronize()); }
              ck(tqllm::trim_device_pool());
              probe_kv = probe.kv_device_bytes();
              const size_t after = tqllm::device_free_bytes();
              measured_state = before > after ? before - after : 0;
              if (tqllm::debug_on("seqmem")) std::fprintf(stderr, "SEQMEM probe end: %zu MiB total, %zu MiB kv\n",
                                                          measured_state >> 20, probe_kv >> 20);
          }
          if (warm.miss_stream) f.cache->set_miss_stream(warm.miss_stream);
          rt.kv_capacity = std::min(kv_capacity_full, 4096);
          f.seq_fixed = tqllm::flashnext::extra_sequence_fixed_bytes(measured_state, probe_kv);
          std::fprintf(stderr, "tqllm: one sequence holds %.0f MB fixed state + %.0f MB probe K/V (slot context %d)\n",
                       f.seq_fixed / 1048576.0, probe_kv / 1048576.0, kv_capacity_full);
      }
      // Check MTP bank drop after final KV selection and bank sizing so borderline cards never drop MTP if banks spill.
      // Explicit manifest mtp= keeps MTP loaded; TQFN_KEEP_MTP_WITH_DFLASH parses "0"/"" as false via env_bool.
      const bool keep_mtp_with_dflash = tqllm::env_bool("TQFN_KEEP_MTP_WITH_DFLASH", false);
      auto maybe_drop_mtp = [&] {
          int min_final_slots = f.slots;
          if (run.split) DecodeModel::split_min(*run.split, &min_final_slots);
          int drop = tqllm::flashnext::should_drop_mtp_for_dflash(
              bool(f.mtp_cache), bool(f.drafter), !f.mtp.empty(),
              int(slots_.size()), min_final_slots, c.experts,
              volta_small, options.has_mmproj, tqllm::has_mma_m16n8(),
              keep_mtp_with_dflash, run.self_spec) ? 1 : 0;
          if (run.split) DecodeModel::split_min(*run.split, &drop);
          if (!drop) {
              if (options.draft_keep_mtp && f.mtp_cache && f.drafter)
                  std::fprintf(stderr, "tqllm: --drafter auto: keeping MTP head for sampled requests (DFlash2 for greedy)\n");
              return;
          }
          if (warm.miss_stream && f.mtp_cache) f.mtp_cache->release_miss_stream(warm.miss_stream);
          warm.mtp_experts = nullptr;
          f.mtp_cache.reset();
          if (f.mtp_packed) { ck(cudaFreeHost(f.mtp_packed)); f.mtp_packed = nullptr; }
          ck(cudaDeviceSynchronize());
          ck(tqllm::trim_device_pool());
          std::fprintf(stderr, "tqllm: --drafter auto: full-resident GPU (%d/%d experts) uses coupled DFlash2 for greedy and sampled requests (MTP bank dropped)\n",
                       min_final_slots, c.experts);
      };
      if (f.slots_auto) {  // slots=auto: every other buffer is in place; the banks get what the context does not keep
          // --split layer: only this rank's layers hold banks, so a slot costs half as much and each layer gets about twice the slots
          std::vector<tqllm::LayerBankBytes> bank_bytes; size_t per = 0;
          for (int l = 0; l < c.layers; ++l) if (!run.split || run.lr.owns(uint32_t(l))) {
              bank_bytes.push_back(f.cache->layer_bank_bytes(l)); per += bank_bytes.back().mean(c.experts);
          }
          const auto [state_est, reserve] = context_keep();
          // several sequences: each one's own buffers, measured on a short sequence (the probe); a request's K/V is sized by
          // the request and a long prompt borrows banks like a single sequence, so the full-context estimate is not kept per slot
          // (the prompt cache keeps every slot at its full context: then the full estimate)
          auto mrun = mem_run();
          mrun.pool_headroom = tqllm::flashnext::multi_slot_pool_headroom(
              mrun.small_card, run.unified_memory, mrun.sequences, f.drafter != nullptr, measured_state);
          const size_t state = tqllm::flashnext::keep_state(mem_shape(), mrun, state_est, measured_state);
          // every slot (--np) keeps its own full-context attention / recurrent / MTP state beside the banks: sized for one,
          // np 4 at 32K ran out of memory in the second request's state (F38)
          const size_t nseq = slots_.size();
          const size_t need = tqllm::flashnext::auto_plan_keep_bytes(mrun, state_est, state, reserve);
          if (run.small_card) std::fprintf(stderr, "tqllm: small card: %s, %d MTP slots, kv_host_keep %d, banks up to a %zu MB keep (long prompts borrow banks)\n",
                                           !trunk_cpu_fmt ? "CPU expert pool off (unsupported expert format)"
                                           : (!trunk_cpu_auto && tqllm::flashnext::cpu_miss_env() <= 0) ? "CPU expert pool opt-in (set TQFN_CPU_MISS=N to enable)"
                                           : run.parallel && tqllm::flashnext::cpu_miss_env() < 0 ? "CPU expert pool off (--np > 1; one request keeps it)"
                                           : "CPU expert pool",
                                           mtp_slots, tqllm::flashnext::default_kv_host_keep(run.small_card, tqllm::env_string("TQFN_KV_HOST_KEEP").c_str()),
                                           need >> 20);
          size_t extra = 0;  // what rebuilding the banks takes beyond the slots themselves (measured, not estimated)
          auto size_banks = [&](size_t keep_need) {
              extra = 0;
              for (int round = 0; round < 3; ++round) {
                  for (int l = 0; l < c.layers; ++l) f.cache->release_bank(l);
                  { ck(cudaDeviceSynchronize()); ck(tqllm::trim_device_pool()); }
                  const size_t fr = tqllm::device_free_bytes();
                  f.slots = tqllm::auto_expert_slots(fr, keep_need + extra, bank_bytes, c.experts);
                  f.cache->set_layer_slots(std::vector<int>(size_t(c.layers), f.slots)); ::apply_layer_slots(*f.cache, f.experts, f.slots, f.layer_slots, slots_.size() > 1 ? int(slots_.size()) * c.topk : 0);
                  { auto again = warm.step(ids); ck(cudaDeviceSynchronize()); }  // the banks again, at the new size
                  const size_t after = tqllm::device_free_bytes();
                  std::fprintf(stderr, "tqllm: expert slots auto: %.0f MB free without banks, %.0f MB kept, %.1f MB per slot -> %d slots/layer, %.0f MB free after\n",
                               fr / 1048576.0, (keep_need + extra) / 1048576.0, per / 1048576.0, f.slots, after / 1048576.0);
                  int done = after >= keep_need || f.slots <= 1;
                  if (run.split) DecodeModel::split_min(*run.split, &done);  // every rank runs the same rounds (each round is a forward)
                  if (done) break;
                  if (keep_need > after) {
                      const size_t gap = keep_need - after;
                      // If adding `gap` leaves integer floor division at the exact same slot count, step by one full slot.
                      extra += (per > 0 && tqllm::auto_expert_slots(fr, keep_need + extra + gap, bank_bytes, c.experts) >= f.slots)
                                   ? std::max(gap, per)
                                   : gap;
                  }
              }
          };
          const bool multi_dfl = slots_.size() > 1 && f.drafter;
          const bool reserve_batched_dfl = tqllm::flashnext::should_reserve_batched_dflash(
              multi_dfl, bool(f.mtp_cache), nslots, tqllm::flashnext::np_max(false, 0, c.experts));
          // Reserve the batched DFlash2 floor up front so a few hundred MiB held by a display server sheds
          // slots instead of filling banks to 256 and immediately dropping batched DFlash2 below.
          const size_t keep_dfl_base = multi_dfl
              ? (run.small_card ? need : tqllm::flashnext::dflash_check_keep_bytes(need, mrun.pool_headroom))
              : need;
          const size_t bank_keep = reserve_batched_dfl
              ? tqllm::flashnext::dflash_bank_keep_bytes(need, keep_dfl_base, f.arena_decode, f.drafter->device_bytes(), run.small_card)
              : need;
          size_banks(bank_keep);
          maybe_drop_mtp();
          if (multi_dfl) {
              const int min_slots = tqllm::flashnext::dflash_multi_verify_slots(int(slots_.size()), c.topk, f.slots >= c.experts);
              const bool np_ok = nslots <= tqllm::flashnext::np_max(false, f.slots, c.experts);
              int keep_dfl = (f.slots >= min_slots && np_ok &&
                              tqllm::flashnext::batched_dflash_fits_after_banks(
                                  tqllm::device_free_bytes(), keep_dfl_base, f.arena_decode, f.drafter->device_bytes(), run.small_card)) ? 1 : 0;
              if (run.split) DecodeModel::split_min(*run.split, &keep_dfl);
              if (!keep_dfl) {
                  const size_t req_free = tqllm::flashnext::batched_dflash_min_free_bytes(
                      keep_dfl_base, f.arena_decode, f.drafter->device_bytes(), run.small_card);
                  std::fprintf(stderr, "tqllm: dropping batched DFlash2 (%d slots/layer, min %d, %.0f MB free after banks vs %.0f MB %s%s)\n",
                               f.slots, min_slots, tqllm::device_free_bytes() / 1048576.0,
                               req_free / 1048576.0, run.small_card ? "small-card keep" : "keep+arena+drafter",
                               np_ok ? "" : ", np requires full residency");
                  f.drafter.reset(); f.dfl_feat.reset(); f.dfl_feat_rows = 0;
                  if (!f.mtp_cache) f.drafts = 0;
                  ck(cudaDeviceSynchronize()); ck(tqllm::trim_device_pool());
                  int all_full = f.slots >= c.experts ? 1 : 0;
                  if (run.split) DecodeModel::split_min(*run.split, &all_full);
                  if (!all_full) {
                      auto mrun_nodfl = mrun;
                      mrun_nodfl.dflash = false;
                      mrun_nodfl.pool_headroom = 0;
                      const size_t need_no_dfl = tqllm::flashnext::auto_plan_keep_bytes(mrun_nodfl, state_est, state, reserve);
                      size_banks(need_no_dfl);
                  }
              }
          }
          require(nslots <= tqllm::flashnext::np_max(false, f.slots, c.experts),
                  "Flash-Next serves up to --np 16 unless every expert is resident (slots=" + std::to_string(c.experts) + " in the manifest)");
          if (slots_.size() == 1 || f.drafter)
              f.drafts = auto_slot_drafts(manifest_drafts, f.drafts, f.slots, c.experts, f.slots >= c.experts ? 0 : cpu_pool_rows_now());
          checkpoint.head_keep_ = f.slots >= c.experts ? need : 0;
          if (f.drafter) {
              const bool resident = f.slots >= c.experts;
              const bool dcut = dflash_use_dcut(resident);
              f.drafter->set_record_confs(dcut);
              f.drafter->set_tau((dcut || slots_.size() > 1) ? 0.f : dflash_tau(resident));
              const size_t keep_dfl_head = tqllm::flashnext::dflash_check_keep_bytes(need, mrun.pool_headroom);
              if (resident &&
                  tqllm::device_free_bytes() >
                      tqllm::flashnext::dfl_draft_head_free_floor(int(slots_.size()), keep_dfl_head, size_t(768) << 20))
                  checkpoint.prepare_dfl_draft_head();
              int fast = checkpoint.has_dfl_head_fast(checkpoint.draft_vocab() != nullptr) ? 1 : 0;
              if (run.split && slots_.size() > 1) DecodeModel::split_min(*run.split, &fast);  // every rank drafts: all from the same head
              if (fast)
                  f.drafter->set_head_topk([cp = &checkpoint](const __nv_bfloat16 * x, int n, float * vals, uint32_t * idx, void * scr, cudaStream_t s) {
                      cp->draft_head_topk16_bf16(x, n, vals, idx, scr, s);
                  });
          }
          size_t post_need = need;
          if (!f.drafter && mrun.dflash) {
              auto m = mrun;
              m.dflash = false;
              m.pool_headroom = 0;
              post_need = tqllm::flashnext::auto_plan_keep_bytes(m, state_est, state, reserve);
          }
          if (f.slots >= c.experts) {
              checkpoint.prepare_gpu_embd(post_need);
              if (!f.drafter && run.head_here() && !run.small_card &&
                  tqllm::device_free_bytes() > std::max(post_need, size_t(768) << 20))
                  checkpoint.prepare_verify_head(post_need);
          }
          // Multi-slot discrete cards: post-bank head / embedding uploads should stay above `post_need`; under --split layer
          // every rank agrees on "enough room" via split_min so any single short rank triggers a lockstep resize.
          if (slots_.size() > 1 && (run.split || (!run.small_card && f.slots > 1))) {
              size_t fr_after = post_need;
              if (!run.small_card && f.slots > 1) {
                  ck(cudaDeviceSynchronize()); ck(tqllm::trim_device_pool());
                  fr_after = tqllm::device_free_bytes();
              }
              const bool resize = tqllm::flashnext::post_bank_needs_resize(
                  run.small_card, f.slots, fr_after, post_need, [&](int & enough_room) {
                      if (run.split) DecodeModel::split_min(*run.split, &enough_room);
                  });
              if (resize) {
                  if (!run.small_card && f.slots > 1 && fr_after < post_need)
                      std::fprintf(stderr, "tqllm: WARNING: post-bank uploads left %.0f MB free < %.0f MB keep; resizing banks\n",
                                   fr_after / 1048576.0, post_need / 1048576.0);
                  else
                      std::fprintf(stderr, "tqllm: WARNING: another --split layer rank fell short after post-bank uploads; resizing banks\n");
                  if (checkpoint.gpu_embd_bytes() > 0) (void) release_gpu_embd_if_loaded("post-bank resize");
                  const size_t resize_keep = tqllm::flashnext::post_bank_resize_keep_bytes(
                      reserve_batched_dfl, bool(f.drafter), fr_after, post_need, bank_keep);
                  size_banks(resize_keep);
              }
          }
          // --split layer: each rank keeps the slots its card holds (placement only); the draft count sets every forward's
          // rows, so all ranks take the smallest
          if (run.split) {
              if (slots_.size() > 1) {  // every rank picks the greedy tokens (no head_only)
                  int least = checkpoint.head_choice(), most = -least;
                  DecodeModel::split_min(*run.split, &least); DecodeModel::split_min(*run.split, &most);
                  checkpoint.agree_head_choice(least, -most);
              }
              const int mine = f.drafts; DecodeModel::split_min(*run.split, &f.drafts);
              std::fprintf(stderr, "tqllm: --split layer: %d expert slots per layer here, %d drafts on every rank (this rank: %d)\n", f.slots, f.drafts, mine);
          }
          // tier A (the floor a bank never drops below): the slots a full-context state leaves, as with one sequence's whole
          // state kept free; tier B (the target) is what the smaller keep allows (decode_rules.hpp auto_keep_bytes)
          if (slot_tiers(false)) {
              const size_t fr = tqllm::device_free_bytes() + f.cache->stats().device_bytes;
              const int tier_a = std::min(f.slots, tqllm::auto_expert_slots(fr, state + reserve + (size_t(256) << 20) + extra, bank_bytes, c.experts));
              std::vector<int> floor(size_t(c.layers));
              int fewest = c.experts;
              for (int l = 0; l < c.layers; ++l) fewest = std::min(fewest, f.cache->slots(l));
              if (run.split) DecodeModel::split_min(*run.split, &fewest);  // spec_step drafts by the smallest bank of every rank
              const int least = bank_floor_slots(int(nseq), f.drafts, c.topk, fewest, c.experts, f.drafter && !f.mtp_cache ? f.drafter->block() : 0);
              for (int l = 0; l < c.layers; ++l) floor[size_t(l)] = slot_floor(f.cache->slots(l), 0, f.slots, least);
              const size_t tier_keep = lent_refill_keep_bytes(run.small_card, nseq, f.slots, c.experts, bool(f.drafter));
              f.cache->set_layer_tiers(floor, tier_keep);  // small cards: the refill's keep
              std::fprintf(stderr, "tqllm: expert slots: %d per layer (%d with a full context's state kept; a long prompt's layers share what is free)\n", f.slots, tier_a);
          }
      } else {
          maybe_drop_mtp();
      }
      if (f.drafter && options.has_mmproj && run.head_here())
          std::fprintf(stderr, "tqllm: image requests are refused while DFlash2 drafts; leave the drafter out to use images\n");
      // TQLLM_DEBUG=expert_profile:FILE (int32 counts [layers][experts], tools/fn_expert_profile.py): the banks start with each
      // layer's most-routed experts instead of what the synthetic warm-up prompt happened to route (the first request
      // otherwise runs on a cold cache)
      if (const char * prof = tqllm::debug_cstr("expert_profile")) {
          std::ifstream in(prof, std::ios::binary); std::vector<int32_t> cnt(size_t(c.layers) * c.experts);
          in.read(reinterpret_cast<char *>(cnt.data()), std::streamsize(cnt.size() * 4));
          if (!in) throw std::runtime_error(std::string("TQLLM_DEBUG=expert_profile: cannot read ") + prof + " as int32 [layers][experts]");
          int seeded = 0;
          for (int l = 0; l < c.layers; ++l) {
              if (!f.cache->has_layout(l)) continue;
              std::vector<int> ids(size_t(c.experts)); for (int e = 0; e < c.experts; ++e) ids[size_t(e)] = e;
              const int32_t * row = cnt.data() + size_t(l) * c.experts;
              std::stable_sort(ids.begin(), ids.end(), [&](int x, int y) { return row[x] > row[y]; });
              ids.resize(size_t(std::min(f.cache->slots(l), c.experts))); ids = f.cache->fit_subset(l, ids);
              (void) f.cache->prepare(l, ids); f.cache->wait_misses(); seeded += int(ids.size());
          }
          ck(cudaDeviceSynchronize());
          std::fprintf(stderr, "tqllm: expert banks seeded from %s: %d experts\n", prof, seeded);
      }
      {   // fill full banks everywhere and partial banks on discrete RAM-packed or warmed-tier cards at start-up
          using pclk = std::chrono::steady_clock; const auto t0 = pclk::now();
          int layers_filled = 0, full_layers = 0, loaded = 0;
          const bool has_profile = tqllm::debug_cstr("expert_profile") != nullptr;
          const bool preload_partial = tqllm::flashnext::preload_partial_banks(run.unified_memory, bool(f.tier), tier_warmed, has_profile);
          for (int l = 0; l < c.layers; ++l) {
              if (!f.cache->has_layout(l)) continue;
              const int k = startup_preload_count(f.cache->slots(l), c.experts, preload_partial);
              if (k <= 0) continue;
              std::vector<int> ids;
              if (f.tier && k < c.experts) {
                  // Partial bank with a warmed host tier: preload only tier-resident experts (pinned RAM DMA, zero disk reads).
                  ids.reserve(size_t(k));
                  for (int e = 0; e < c.experts && int(ids.size()) < k; ++e)
                      if (f.tier->peek(l, e) >= 0) ids.push_back(e);
              } else {
                  ids.resize(static_cast<size_t>(k));
                  for (int e = 0; e < k; ++e) ids[size_t(e)] = e;
              }
              if (ids.empty()) continue;
              ids = f.cache->fit_subset(l, ids);
              const auto before = f.cache->stats().misses;
              (void) f.cache->prepare(l, ids); f.cache->wait_misses();
              loaded += int(f.cache->stats().misses - before); ++layers_filled;
              if (k >= c.experts) ++full_layers;
          }
          if (f.mtp_cache) {
              const bool mtp_partial = tqllm::flashnext::preload_partial_banks(run.unified_memory, false, 0, has_profile);
              const int k = startup_preload_count(f.mtp_cache->slots(), c.experts, mtp_partial);
              if (k > 0) {
                  std::vector<int> ids(static_cast<size_t>(k)); for (int e = 0; e < k; ++e) ids[size_t(e)] = e;
                  (void) f.mtp_cache->prepare(c.layers, ids); f.mtp_cache->wait_misses(); ++layers_filled;
                  if (k >= c.experts) ++full_layers;
              }
          }
          ck(cudaDeviceSynchronize());
          if (f.tier) f.tier->complete(f.tier->mark() + 1);
          if (layers_filled)
              std::fprintf(stderr, "tqllm: expert banks filled at start-up: %d layers (%d full of %d experts, %d loaded) in %.1f s\n",
                           layers_filled, full_layers, c.experts, loaded, std::chrono::duration<double>(pclk::now() - t0).count());
          // every bank full (a GB10 keeps every expert resident, no pack): tile them in place as a pack is tiled, so the expert
          // kernels read lane-contiguous tiles (same bits; IQ gate/up -30 % per call at 40-110 groups, expert-dedup-bench 11-11).
          const bool mtp_full = f.mtp_cache && preload_all_experts(f.mtp_cache->slots(), c.experts);
          if (tqllm::flashnext::tile_full_banks(tile_banks, f.packed.tiled || run.tile_experts, !f.experts.empty(),
                                                full_layers == c.layers + (mtp_full ? 1 : 0) && (!f.mtp_cache || mtp_full))) {
              const auto t1 = pclk::now();
              // per bank: formats with a tiled layout are tiled; others (e.g. GSQ_Q2_0) keep theirs: the tiled flag is read only by
              // the grouped u4h kernels of tileable formats (quant_u4h.inc: GROUPED && tiled_bpb(FMT) && c_tiled_experts)
              int tiled = 0, kept = 0;
              for (int l = 0; l <= c.layers; ++l)
                  if (auto * cache = l < c.layers ? f.cache.get() : f.mtp_cache.get()) {
                      const auto [t, k] = cache->tile_resident_bank(l, l < c.layers ? std::function<void()>{} : [&] { fill_mtp_pack(true); });
                      tiled += t; kept += k;
                  }
              if (tiled) {
                  ck(cudaDeviceSynchronize());
                  f.expert_banks_tiled_in_place = true;
                  f.packed.tiled = true; tqllm_cuda::set_tiled_experts(true); run.tile_experts = true;
                  std::fprintf(stderr, "tqllm: resident expert banks tiled in place: %d tiled, %d in a format without tiles, %.1f s\n",
                               tiled, kept, std::chrono::duration<double>(pclk::now() - t1).count());
              }

          }
      }
      {   // the group count from which the paired gate / up launch prefetches, per expert format, timed on the loaded banks
          // (full banks on a GB10, the packed tiled banks of a discrete card; both variants give the same bits; was a fixed 160)
          std::vector<int> seen;
          for (int l = 0; l < c.layers; ++l) {
              if (!f.cache->has_layout(l) || f.cache->slots(l) < 16) continue;
              (void) f.cache->prepare_for_compute(l, {0});
              const tqllm::Mat g = f.cache->gate(), u = f.cache->up();
              if (!g.fmt || !u.fmt || g.fmt->u4h_id() < 0 || g.fmt->u4h_id() != u.fmt->u4h_id()) continue;
              const int id = g.fmt->u4h_id();
              if (std::find(seen.begin(), seen.end(), id) != seen.end()) continue;
              seen.push_back(id);
              const int pf = tqllm_cuda::calibrate_dedup_pf(id, static_cast<const uint8_t *>(g.p), g.aux, static_cast<const uint8_t *>(u.p), u.aux,
                                                            c.expert_ff, c.hidden, g.rows / c.expert_ff, nullptr);
              const char * fast = tqllm_cuda::dedup_fast_enabled(id) ? ", decode kernel" : "";
              if (pf == INT32_MAX) std::fprintf(stderr, "tqllm: paired %s experts: no prefetch (never faster here)%s\n", g.fmt->name(), fast);
              else std::fprintf(stderr, "tqllm: paired %s experts: prefetch from %d groups%s\n", g.fmt->name(), pf, fast);
          }
      }
      // spec_begin grows pinned residuals to the actual prompt, not the configured slot capacity.
      f.cache->set_miss_stream(nullptr);
      if (tqllm::debug_on("mem")) checkpoint.resident_report();
      {   // a multi-chunk prefill's pinned residual rows, pinned here once instead of inside a request (decode_rules.hpp), if
          // its chunks could ever need them: they are kLayerMajorChunkMin tokens or more, which write the MTP K/V inline
          const bool host_rows = tqllm::flashnext::prefill_residuals_on_host(run.head_here(), tqllm::flashnext::kLayerMajorChunkMin);
          const size_t rows = int(context) > 4096 && host_rows ? size_t(context) * size_t(warm.width) : 0;
          std::ifstream mi("/proc/meminfo"); const std::string text((std::istreambuf_iterator<char>(mi)), std::istreambuf_iterator<char>());
          int dev = 0, unified = 0; cudaGetDevice(&dev);
          if (cudaDeviceGetAttribute(&unified, cudaDevAttrPageableMemoryAccessUsesHostPageTables, dev) != cudaSuccess) unified = 0;
          if (pin_residual_at_start(rows * sizeof(float), tqllm::host_ram_bytes(), tqllm::host_available_bytes(text), unified != 0)) {
              ck(tqllm::pin_host(reinterpret_cast<void **>(&f.res_host), rows * sizeof(float))); f.res_host_cap = rows;
              std::fprintf(stderr, "tqllm: prompt residual buffer pinned at start: %.1f GB for %u tokens\n", double(rows * sizeof(float)) / 1e9, context);
          }
          int attn = checkpoint.count_attention_slots();
          const auto ms = mem_shape();
          const size_t kept = tqllm::prefill_context_bytes(int(context), 16, attn, checkpoint.attention_kvheads, checkpoint.attention_dim, c.index_dim, 4, 2048, ms.kv_pos_bytes);
          const size_t avail = tqllm::host_available_bytes(text);
          if (!run.prompt_cache_set) {
              run.prompt_cache = tqllm::flashnext::prompt_cache_by_fit(false, false, unified != 0, slots_.size(), avail, kept);
              if (unified) std::fprintf(stderr, "tqllm: prompt cache %s by fit (%zu x %.1f GB kept conversations, %.0f GB available; --prompt-cache on|off decides)\n",
                                        run.prompt_cache ? "on" : "off", slots_.size(), kept / 1e9, avail / 1e9);
              else std::fprintf(stderr, "tqllm: prompt cache on (default; --prompt-cache off turns it off)\n");
          }
       }
       if (run.split) {
           const uint8_t want = run.prompt_cache;
           uint8_t ranks[tqllm::TpComm::kMaxRanks] = {};
           run.split->ctl_all_gather(&want, ranks, sizeof want);
           run.prompt_cache = std::all_of(ranks, ranks + run.split->world(), [](uint8_t rank) { return rank != 0; });
           if (want && !run.prompt_cache) std::fprintf(stderr, "tqllm: --split layer: prompt cache off on all ranks (another rank declined it)\n");
       }
       { const size_t fr_a = tqllm::driver_free_bytes();
        if (!run.small_card && !arena_mb_set && fr_a >= (size_t(3) << 30) &&
            !(options.kv_unified && slots_.size() > 1))
            f.arena_decode = std::max(f.arena_decode, std::min(f.arena_prefill, size_t(512) << 20)); }
      if (f.arena.size != f.arena_decode) {  // start the first request as every later one: decode-sized arena, more room to borrow
          ck(cudaFree(f.arena.base)); ck(cudaMalloc(&f.arena.base, f.arena_decode)); f.arena.size = f.arena_decode; f.arena.used = 0; }
      if (slots_.size() == 1) {
          ck(cudaDeviceSynchronize()); ck(tqllm::trim_device_pool());
          warm_free_before_exit = tqllm::device_free_bytes();
          warm_kv_bytes = warm.kv_device_bytes();
      }
      size_t fr = 0, tot = 0; ck(cudaMemGetInfo(&fr, &tot));
      std::fprintf(stderr, "tqllm: Flash-Next warm-up %.1f s: expert banks %.0f MB, %.0f MB free\n",
                   std::chrono::duration<double>(std::chrono::steady_clock::now() - w0).count(), f.cache->stats().device_bytes / 1048576.0, fr / 1048576.0); }
    if (slots_.size() == 1) {
        ck(cudaDeviceSynchronize()); ck(tqllm::trim_device_pool());
        const size_t warm_free_after = tqllm::device_free_bytes();
        if (warm_free_after > warm_free_before_exit)
            f.seq_fixed = tqllm::flashnext::extra_sequence_fixed_bytes(warm_free_after - warm_free_before_exit, warm_kv_bytes);
    }
    if (any_fitq) {
        note = "FITQ, context " + std::to_string(context) + ", " + std::to_string(f.slots) +
               " expert slots/layer, " + std::to_string(f.cache->stats().device_bytes >> 20) + " MiB expert banks" +
               (f.mtp_cache ? ", MTP" : "");
        std::fprintf(stderr, "tqllm: memory fit: %s\n", note.c_str());
    }
    {   // building the banks read every expert through the page cache and pushed the per-layer token embedding out (a
        // GB10 then read 16 random rows per token from the disk: ~22 ms per np 4 step with the GPU idle); once every expert
        // is in a bank its file pages are dropped, and the embedding is read in again
        if (f.slots >= c.experts) checkpoint.release_expert_pages();
        const auto t0 = std::chrono::steady_clock::now();
        if (const size_t n = checkpoint.warm_tensors(8, run.owns_ple(c) ? host_ram : 0., ple_available()))
            std::fprintf(stderr, "tqllm: per-layer token embedding cached again after the banks: %.1f GB in %.0f s\n", n / 1e9,
                         std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        if (run.owns_ple(c))
            checkpoint.prepare_gpu_ple(tqllm::flashnext::host_keep_for_requests(mem_shape(), mem_run(), run.unified_memory, c.hidden, f.seq_fixed,
                                       tqllm::flashnext::park_reserve_bytes(run.unified_memory, tqllm::host_ram_bytes())));
    }
    if(f.cold_reclaim_hot) {
        ck(cudaDeviceSynchronize());
        std::fprintf(stderr,"tqllm: uploaded checkpoint source page reclaim: %s\n",checkpoint.discard_source_pages() ? "ok" : "partial");
    }
    rt.kv_capacity = kv_capacity_full; f.kv_capacity_full = kv_capacity_full; rt.kv_capacity_full = kv_capacity_full; rt.qsa_batch.reset();  // the selection scratch was sized for the warm-up's capacity
    {   // the plan budget: what a prompt may plan with (device free + the expert banks), measured once with the pool trimmed and
        // rounded down to 256 MB, so the chunk / block a prompt length gets does not follow what earlier requests left in the
        // pool or in a partly refilled bank (a 100 MB difference flipped a 16K prompt between 3 x 6144 and 4 x 5120, F26)
        ck(cudaDeviceSynchronize()); ck(tqllm::trim_device_pool());
        const size_t q = size_t(256) << 20;
        f.plan_budget = (tqllm::device_free_bytes() + f.cache->stats().device_bytes) / q * q;
        // the MTP bank a multi-chunk prompt drops before its trunk: it is a plan term, so take it here instead of from the
        // bank's state at the request (a partly filled bank would move the plan, and the plan moves the tokens)
        f.mtp_bank_bytes = f.mtp_cache ? f.mtp_cache->peak_device_bytes() : 0;
        std::fprintf(stderr, "tqllm: prefill plan room: %.0f MB fixed (pool trimmed, 256 MB steps), MTP bank %.0f MB\n",
                     f.plan_budget / 1048576.0, f.mtp_bank_bytes / 1048576.0);
        const size_t post_free = tqllm::device_free_bytes();
        auto shape_here = mem_shape();
        shape_here.attention_layers = checkpoint.count_attention_slots(true);
        auto run_base = mem_run();
        run_base.kv_host_keep = -1;
        run_base.pool_headroom = tqllm::flashnext::multi_slot_pool_headroom(
            run_base.small_card, run.unified_memory, run_base.sequences, f.drafter != nullptr, f.seq_fixed);
        const bool mtp_here = f.mtp_cache && f.drafts > 0 && !run.self_spec &&
                              (!run.split || slots_.size() > 1 || run.split->rank() == run.split->world() - 1);
        const size_t mtp_live = f.mtp_cache ? f.mtp_cache->stats().device_bytes : 0;
        const size_t mtp_unbuilt = f.mtp_bank_bytes > mtp_live ? f.mtp_bank_bytes - mtp_live : 0;
        const int kv_cards = tqllm::flashnext::kv_world(bool(run.split), run.small_card, run.ranges.size());
        const int base_keep = fn_kv_host_keep(checkpoint);
        std::vector<int> slot_tmp;
        const bool own_banks_full = f.cache && tqllm::flashnext::own_layers_resident(
            c.layers,
            [&](int l) { return !run.split || run.lr.owns(uint32_t(l)); },
            [&](int l) { return f.cache->full_bank(l, slot_tmp); });
        const int effective_slots = own_banks_full ? c.experts : 0;
        const std::string keep_env = tqllm::env_string("TQFN_KV_HOST_KEEP");
        int planned_keep = tqllm::flashnext::plan_kv_host_keep(
            shape_here, run_base, post_free, effective_slots, f.seq_fixed, mtp_here ? 1 : 0, mtp_unbuilt, kv_cards,
            keep_env.c_str());
        planned_keep = tqllm::flashnext::bound_split_explicit_kv_keep(
            planned_keep, mem_shape(), run_base, post_free, effective_slots, bool(run.split), f.slots_auto, keep_env.c_str());
        const int resolved_keep = tqllm::flashnext::resolve_rank_kv_host_keep(
            {own_banks_full, base_keep, planned_keep}, bool(run.split), keep_env.c_str(),
            [&](int & v) { if (run.split) DecodeModel::split_min(*run.split, &v); });
        checkpoint.run.kv_host_keep = resolved_keep;
        if (run_base.kv_host && resolved_keep != base_keep)
            std::fprintf(stderr, "tqllm: memory plan: kv_host_keep %d -> %d rows/slot (%.0f MB free after full banks)\n",
                         base_keep, resolved_keep, post_free / 1048576.0);
    }
    {   // a long prompt allocates the attention state for the whole context next to the banks: refuse a slot count that
        // cannot hold it (it would prefill for minutes and then fail in decode)
        const auto [state, reserve] = context_keep();
        f.state_full = state; f.state_tokens = int(context); f.mem_shape = mem_shape(); f.mem_run = mem_run();
        const size_t fr = tqllm::device_free_bytes();
        // slots=auto keeps only the reserve (and each extra sequence's own buffers) on purpose (decode_rules.hpp
        // auto_keep_bytes): a request's K/V is sized by the request and a long prompt borrows banks, at any --np
        if (fr < state + reserve && (run.small_card || f.slots_auto)) {
            std::fprintf(stderr, "tqllm: %zu MB free < %zu MB for a full context; long prompts borrow expert banks\n", fr >> 20, (state + reserve) >> 20);
        } else if (const int most = tqllm::flashnext::fit_max_slots({state, reserve}, fr, f.slots_auto, run.small_card, f.slots,
                                                                         f.cache->stats().device_bytes); most >= 0) {
            throw std::runtime_error("Flash-Next: " + std::to_string(f.slots) + " expert slots per layer leave " + std::to_string(fr >> 20) +
                                     " MB free, a full " + std::to_string(context) + "-token context needs " + std::to_string((state + reserve) >> 20) +
                                     " MB (attention state + decode reserve): use at most " + std::to_string(most) +
                                     " slots (manifest slots=) or a smaller --context");
        }
    }
    // the default stream is per thread: the engine thread's stream is not ordered after the loading thread's work
    ck(cudaDeviceSynchronize());
    checkpoint.rt.fp8_allow_alloc = true;
    // --split layer, one sequence: from here the head, MTP and drafter run on the last rank only (the warm-up above ran them
    // everywhere on the broadcast rows)
    f.cp->run.head_only = f.cp->run.split && slots_.size() == 1;
    f.cp->run.last_rank = !f.cp->run.split || f.cp->run.split->rank() == f.cp->run.split->world() - 1;
    if (!f.cp->run.split && f.tier) (void) attach_idle_tier(std::numeric_limits<int>::max());
    warm_decode_graphs();
    if (f.cp->run.ep) {  // --split experts: rank 0 reads the lease; rank 1 lends this box while it has no request of its own
        f.cp->run.experts = std::make_shared<tqllm::ExpertParallel>(f.cp->run.ep, flashnext_expert_shard(*f.cp, *f.cache));
        f.cp->run.experts->start([this] { for (const auto & sl : slots_) if (sl.serving_) return false; return true; });
    }
}

uint64_t FlashNextEngine::idle_tier_need() const {
    if (!f_.tier || !f_.cp) return 0;
    const uint64_t ring_left = 2 * (f_.tier_ring_half - std::min<uint64_t>(f_.tier_ring_half, DecodeModel::stage().ring_half_bytes()));
    const bool kv_host = kv_host_enabled(f_.cp.get());
    const size_t kv_keep = size_t(fn_kv_host_keep(*f_.cp));
    const bool need_mtp = f_.mtp_cache != nullptr && f_.drafts > 0 && !f_.cp->run.self_spec;
    const bool need_new_slot = std::any_of(slots_.begin(), slots_.end(), [](const SlotState & sl) { return !sl.model_; });
    size_t rows = 0;
    if (need_new_slot) {
        rows = slots_.size() > 1
            ? tqllm::flashnext::multi_sequence_rows(caching(), 8192, 4096, size_t(slot_context()))
            : (caching() ? tqllm::flashnext::cached_sequence_rows(16384, 32768, size_t(slot_context()))
                         : std::min<size_t>(size_t(slot_context()), 16384));
    }
    const bool host_pages = kv_host && tqllm::flashnext::kv_vmm_pages(
        tqllm::has_mma_m16n8(), std::max(rows, size_t(f_.kv_capacity_full)), kv_keep, 1, f_.cp->run.parallel && caching());
    const uint64_t bf16 = 4 * uint64_t(f_.cp->attention_kvheads) * uint64_t(f_.cp->attention_dim);
    const auto row = tqllm::flashnext::request_host_rows(f_.cp->count_attention_slots(true),
        f_.mem_shape.kv_pos_bytes ? f_.mem_shape.kv_pos_bytes : bf16,
        need_mtp && f_.cp->run.head_here(), bf16, uint64_t(f_.cp->config.index_dim) * sizeof(float));
    return tqllm::flashnext::request_host_ram(0, 0, rows, need_new_slot, f_.tier_rows_per_token, f_.tier_kv_per_token,
        kv_host ? kv_keep : 0, host_pages ? row.kv : 0, row.index, ring_left).keep;
}

bool FlashNextEngine::tier_can_attach_idle() const {
    if (!f_.tier || !f_.tier->chunks()) return false;
    const uint64_t need = idle_tier_need();
    return tqllm::tier_can_attach_chunk(*f_.tier, need, FnServe::host_available(),
                                        f_.tier_limit.most(need), uint64_t(f_.tier->chunk_bytes()));
}

bool FlashNextEngine::idle_pending() const {
    return f_.cp && !f_.cp->run.split && tier_can_attach_idle();
}

bool FlashNextEngine::attach_idle_tier(int max_attach) {
    if (!f_.tier || !f_.tier->chunks() || max_attach <= 0) return false;
    const uint64_t need = idle_tier_need();
    const uint64_t margin = uint64_t(f_.tier->chunk_bytes());
    const int most = f_.tier_limit.most(need);
    if (!tqllm::tier_can_attach_chunk(*f_.tier, need, FnServe::host_available(), most, margin)) return false;
    ck(cudaDeviceSynchronize());
    f_.tier->complete(f_.tier->mark() + 1);
    f_.tier_need = need;
    const auto fit = tqllm::fit_tier_with_backoff(*f_.tier, need, f_.tier_limit, f_.tier_idle_attached,
                                                  FnServe::host_available, try_pin, unpin, true, f_.tier_fixed,
                                                  max_attach, margin, true);
    if (fit.after > fit.before) {
        uint64_t owned_experts = 0;
        for (char o : f_.tier_owned) owned_experts += o ? uint64_t(f_.cp->config.experts) : 0;
        int warmed = 0;
        if (tqllm::flashnext::warm_host_tier(uint64_t(f_.tier->blocks()), owned_experts)) {
            const int max_warm = max_attach == std::numeric_limits<int>::max()
                ? 0
                : std::max(1, f_.tier->chunk_block_count());
            warmed = tqllm::warm_tier(*f_.tier, f_.tier_owned, f_.cp->config.experts, 64, max_warm);
            f_.tier->complete(f_.tier->mark() + 1);
        }
        std::fprintf(stderr, "tqllm: host expert tier: idle attached chunks %d -> %d of %d (%d warmed, %.1f GB kept available)\n",
                     fit.before, fit.after, f_.tier->chunks(), warmed, need / 1e9);
    } else if (fit.after != fit.before) {
        std::fprintf(stderr, "tqllm: host expert tier: chunks %d -> %d of %d (%.1f GB kept available)\n",
                     fit.before, fit.after, f_.tier->chunks(), need / 1e9);
    }
    return fit.after != fit.before;
}

// One sequence with MTP: the decode graphs of a short chat (every verify width of the MTP window, both recurrent-buffer
// parities, the 512 and 1024 position buckets, the MTP catch-up and draft steps) are captured here, on the model the slot
// keeps for the next request, instead of mid-answer: the first request after a start captured ~23 of them (3090,
// UD-IQ4_XS: 13 steps of 15-21 ms instead of ~8.5; the same answer 282 -> 293 tok/s when it was not the first request).
// Requests on a repeating token pattern, so the copy drafts fill each window; their copy history and conversation are
// dropped afterwards, so the first real request starts as it would have.
void FlashNextEngine::warm_decode_graphs() {
    const auto & run = f_.cp->run;
    if (slots_.size() != 1 || !f_.mtp_cache || f_.drafts <= 0 || f_.drafter || run.split || run.ep || run.small_card ||
        f_.kv_capacity_full < 2048)
        return;
    const auto t0 = std::chrono::steady_clock::now();
    const std::vector<uint32_t> pattern = {1000, 2001, 3002, 4003, 5004, 6005, 7006, 8007};
    auto prompt_of = [&](size_t n) { std::vector<uint32_t> p(n); for (size_t i = 0; i < n; ++i) p[i] = pattern[i % pattern.size()]; return p; };
    // a short prompt (a longer one prefills through the prefill arena and banks, and the next short request re-captures
    // everything) and an answer past position 512, so each window width is captured in both buckets
    std::vector<int> warm_widths;
    for (int d = 1; d <= std::min(f_.drafts, 4); ++d) warm_widths.push_back(d);
    if (tqllm::flashnext::kCopyWideMid > std::min(f_.drafts, 4)) warm_widths.push_back(tqllm::flashnext::kCopyWideMid);
    for (int d : warm_widths) {
        select_slot(0);
        spec_begin(prompt_of(16), 560, d);
        S().allow_wide_copy_ = (d >= tqllm::flashnext::kCopyWideMid);
        (void) spec_finish(nullptr);
        S().allow_wide_copy_ = true;
        copy_history_.clear();
        S().seq_.clear(); S().imgs_.clear(); S().live_ = S().snap_ = 0; S().conv_ = 0;
    }
    ck(cudaDeviceSynchronize());
    std::fprintf(stderr, "tqllm: decode graphs captured for short chats in %.1f s\n",
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
}


}  // namespace tqllm::flashnext
