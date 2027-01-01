// Flash-Next behind the tqllm Engine interface (tqserve), registered as the .tqfn model type.
#include "registry.hpp"
#include "fn_engine.hpp"
#include "decode_rules.hpp"
#include "core/tp_comm.hpp"
#include "gguf.hpp"
#include "fitq_file.hpp"
#include "tokenizer_path.hpp"
#include "hf/hf_folder.hpp"
#include "tqllm/tokenizer.hpp"

namespace {
using tqllm::flashnext::FlashNextEngine;
// --kv wins; otherwise -ctk / -ctv (llama.cpp names) go through the same Flash-Next codec validation as --kv, so
// unsupported or unknown pairs are refused instead of being dropped or falling back to BF16.
std::string flashnext_kv_option(const tqllm::EngineOptions & o) {
    return tqllm::flashnext::fn_resolve_kv_option(o.kv, o.cache_k, o.cache_v, o.kv_format());
}
struct TpChannel final : tqllm::ByteChannel {  // the lockstep calls go over the link's host control socket
    explicit TpChannel(std::shared_ptr<tqllm::TpComm> t) : tp(std::move(t)) {}
    void send(const void * p, size_t n) override { tp->ctl_send(p, n); }
    void recv(void * p, size_t n) override { tp->ctl_recv(p, n); }
    bool alive() const noexcept override { return tp->alive(); }
    void shutdown() noexcept override { tp->shutdown(); }
    void mark_clean_stop() noexcept override { tp->mark_clean_stop(); }
    std::shared_ptr<tqllm::TpComm> tp;
};
std::unique_ptr<tqllm::Engine> make_flashnext(const std::string & manifest, const std::string & tokenizer, uint32_t context, int slots,
                                              const tqllm::EngineOptions & o) {
    if (tqllm::model_uses_fitq(manifest) || (!o.draft_model.empty() && tqllm::model_uses_fitq(o.draft_model))) {
        tqllm::flashnext::FitqAdmission a;
        a.split_experts = o.split_experts;
        a.unsupported_split_world = o.split_layers && o.tp_world != 2;
        a.multi_slot = slots != 1;
        a.external_draft = !o.draft_model.empty() || o.self_spec;
        a.unsupported_manifest = !o.loop_adapter.empty();
        if (const char * err = tqllm::flashnext::fitq_admission_error(a)) throw std::invalid_argument(err);
    }
    FnConfig cfg; cfg.exact = o.exact; cfg.exact_strict = o.exact_strict; cfg.tree = o.tree; cfg.gdn_state_f16 = o.gdn_state_f16; cfg.native_mtp = o.native_mtp;
    cfg.kv_unified = o.kv_unified; cfg.has_mmproj = o.has_mmproj;
    cfg.prompt_cache = o.prompt_cache; cfg.prompt_cache_set = o.prompt_cache_set; cfg.prompt_park = o.prompt_park; cfg.turn_fast = o.turn_fast; cfg.draft_history = o.draft_history;
    cfg.ablate = o.ablate; cfg.draft_model = o.draft_model; cfg.draft_keep_mtp = o.draft_keep_mtp; cfg.draft_vocab = o.draft_vocab; cfg.qsa_from = o.qsa_from; cfg.kv = flashnext_kv_option(o);
    cfg.loop_adapter = o.loop_adapter; cfg.loop_passes = o.loop_passes; cfg.loop_cd_omega = o.loop_cd_omega; cfg.self_spec = o.self_spec;
    if (!tokenizer.empty() && ((o.prompt_cache || !o.prompt_cache_set) || !o.loop_adapter.empty() || o.loop_passes > 1)) {
        tqllm::Tokenizer tok; tok.load(tokenizer);
        cfg.im_start = tok.special_id("<|im_start|>");
        const uint32_t ts = tok.special_id("<think>"), te = tok.special_id("</think>");
        if (ts != ~0u) cfg.think_start = int(ts);
        if (te != ~0u) cfg.think_end = int(te);
    }
    if (o.prefill_chunk > 0) { cfg.tune.chunk = o.prefill_chunk; cfg.tune.chunk_set = true; }
    if (o.prefill_sub > 0) { cfg.tune.sub = o.prefill_sub; cfg.tune.sub_set = true; }
    if (o.prefill_stage > 0) { cfg.tune.stage = o.prefill_stage; cfg.tune.stage_set = true; }
    if (o.prefill_reserve_mb >= 0) { cfg.tune.reserve_mb = o.prefill_reserve_mb; cfg.tune.reserve_set = true; }
    if (o.prefill_arena_mb >= 0) cfg.tune.arena_mb = o.prefill_arena_mb;
    if (o.dense_cache_mb >= 0) { cfg.tune.dense_cache_mb = o.dense_cache_mb; cfg.tune.dense_cache_set = true; }
    if (o.prefill_borrow == "all") cfg.tune.borrow = tqllm::BorrowMode::All;
    else if (!o.prefill_borrow.empty() && o.prefill_borrow != "auto") { cfg.tune.borrow = tqllm::BorrowMode::Count; cfg.tune.borrow_count = std::atoi(o.prefill_borrow.c_str()); }
    if (o.split_experts) {
        if (o.tp_world != 2) throw std::invalid_argument("--split experts: two ranks (--tp-rank 0 / 1)");
        if (o.tp_rank == 1 && o.tp_peer.empty()) throw std::invalid_argument("--split experts: rank 1 needs --tp-peer (rank 0's address)");
        cfg.ep = std::make_shared<tqllm::TpComm>(o.tp_rank, 2, o.tp_peer.empty() ? "127.0.0.1" : o.tp_peer, o.tp_port);
    }
    if (o.split_layers) {  // --split layer: one tqserve per GPU, rank 0 serves, the others follow (Model wraps the engine)
        if (o.split_experts) throw std::invalid_argument("--split layer and --split experts cannot be combined");
        if (o.tp_world < 2) throw std::invalid_argument("--split layer: two or more GPUs (--tp-rank R, --tp-world N)");
        if (o.tp_rank > 0 && o.tp_peer.empty())
            throw std::invalid_argument("--split layer: rank " + std::to_string(o.tp_rank) + " needs --tp-peer (rank 0's address)");
        cfg.split = std::make_shared<tqllm::TpComm>(o.tp_rank, o.tp_world, o.tp_peer.empty() ? "127.0.0.1" : o.tp_peer, o.tp_port);
        cfg.split_at = o.split_at;
        auto comm = cfg.split;
        try {
            auto e = std::make_unique<FlashNextEngine>(manifest, context, slots, cfg);
            e->lockstep_channel = std::make_shared<TpChannel>(comm); e->lockstep_rank = o.tp_rank;  // Model wraps it
            return e;
        } catch (...) {
            if (cfg.split) cfg.split->shutdown();
            if (cfg.ep) cfg.ep->shutdown();
            throw;
        }
    }
    try {
        return std::make_unique<FlashNextEngine>(manifest, context, slots, cfg);
    } catch (...) {
        if (cfg.ep) cfg.ep->shutdown();
        throw;
    }
}
// a model path ending in .tqfn or a qwen4exp GGUF selects Flash-Next; this object file is linked
// into tqserve directly (not through the static library), so its registration runs
const bool registered_flashnext = (tqllm::register_engine({"flashnext", [](const std::filesystem::path & p) {
                                                               return p.extension() == ".tqfn" || tqllm::fitq::is_fitq_source(p) ||
                                                                      (tqllm::hf_folder_arch(p.string()) == "qwen4exp" && tqllm::hf_folder_exl3(p.string())) ||
                                                                      (p.extension() == ".gguf" && tqllm::gguf_architecture(p.string()) == "qwen4exp");
                                                           },
                                                           &make_flashnext, /*exact_path*/ true, /*shared_context*/ true, /*native_qsa*/ true}), true);
}  // namespace
