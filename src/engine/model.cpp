// tqllm::Model: the backend-neutral front of every engine. The registry (registry.hpp) picks the engine for a model path;
// every method forwards to it. No backend headers here: CUDA and Metal builds share this file.
#include "tqllm/model.hpp"
#include "engine.hpp"
#include "lockstep.hpp"
#include "model_impl.hpp"
#include "device_free.hpp"
#include "registry.hpp"

#include <chrono>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <cstdlib>
#include <vector>

namespace tqllm {
namespace {
// --exact on conflicts (approximations asked for explicitly): one WARN each, the asked options win; --exact strict
// refuses at load; returns the /health note
std::string check_mode(const std::filesystem::path & p, const EngineOptions & o, const EngineEntry & engine, int slots) {
    const bool is_flashnext = (p.extension() == ".tqfn" || engine.name == "flashnext");
    const auto conflicts = exact_conflicts(o, is_flashnext, !engine.exact_path,
                                           [](const char * n) -> const char * { return std::getenv(n); }, slots,
                                           engine.native_qsa);
    if (conflicts.empty()) return {};
    if (o.exact_strict) throw std::invalid_argument(exact_strict_error(p.string(), conflicts));
    warn_exact_conflicts(conflicts, std::cerr);
    std::string note = "exact on, overridden by:";
    for (const auto & c : conflicts) note += " " + c.substr(0, c.find(':')) + ";";
    return note;
}
}  // namespace

// `weights`: a GGUF file, a Hugging Face checkpoint folder, a Flash-Next .tqfn manifest, or DIR/weights.tqbin (Qwen2)
Model::Model(const std::string & w, const std::string & t, uint32_t c, int slots, const EngineOptions & o)
    : impl_(std::make_unique<Impl>()) {
    const std::filesystem::path p(w);
    const EngineEntry * engine = find_engine(p);
    if (!engine) {
        if (p.extension() == ".tqfn") throw std::invalid_argument("this binary has no Flash-Next engine (use tqserve)");
        throw std::invalid_argument("no engine in this build serves " + w);
    }
    if (const std::string err = kv_unified_error(engine->name, engine->shared_context, o.kv_unified); !err.empty())
        throw std::invalid_argument(err);
    const std::string mode_note = check_mode(p, o, *engine, slots);
    impl_->budget.emplace(size_t(std::max(0L, o.vram_budget_mb)) << 20);
    const auto t_load0 = std::chrono::steady_clock::now();
    impl_->e = engine->make(w, t, c, slots, o);
    const double wall_load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_load0).count();
    if (impl_->e->load_timings.total_load_ms <= 0.0) {
        impl_->e->load_timings.total_load_ms = wall_load_ms;
    }
    if (const std::string err = lora_error(lora_count(), o.lora.size()); !err.empty()) throw std::invalid_argument(err);
    if (auto ch = impl_->e->lockstep_channel) {  // one rank of --split layer: rank 0 serves, the other follows
        const int rank = impl_->e->lockstep_rank;
        std::string load_note = impl_->e->note;
        const LoadTimings lt = impl_->e->load_timings;
        impl_->e = std::make_unique<LockstepEngine>(std::move(impl_->e), ch, rank);
        impl_->e->note = load_note;
        impl_->e->load_timings = lt;
    }
    auto & note = impl_->e->note;
    if (!mode_note.empty()) note = note.empty() ? mode_note : mode_note + " " + note;
}
Model::~Model() = default;
Model::Model(Model &&) noexcept = default;
Model & Model::operator=(Model &&) noexcept = default;

uint32_t Model::forward(uint32_t token, uint32_t pos, bool sample) { return impl_->e->step(token, pos, sample, nullptr); }
void Model::synchronize() { impl_->e->synchronize(); }
void Model::follow() { impl_->e->follow(); }
bool Model::prefill_state(const std::vector<uint32_t> & tokens, uint32_t pos) { return impl_->e->prefill_state(tokens, pos); }
int Model::slots() const { return impl_->e->slots(); }
bool Model::incremental() const { return impl_->e->incremental(); }
bool Model::has_chunked_prefill() const { return impl_->e->chunked_prefill() != nullptr; }
uint32_t Model::context() const { return impl_->e->context(); }
bool Model::has_drafter() const { return impl_->e->has_drafter(); }
bool Model::native_mtp() const { return impl_->e->native_mtp(); }
bool Model::available() const noexcept { return impl_->e->available(); }
bool Model::adaptive_depth() const { return impl_->e->adaptive_depth(); }
std::string Model::fit_note() const { return impl_->e->note; }
std::string Model::kernels() const { return impl_->e->kernels(); }
LoadTimings Model::load_timings() const { return impl_->e->load_timings; }
bool Model::prompt_cache_enabled() const { return impl_->e->prompt_cache_enabled(); }
void Model::select_slot(int slot) { impl_->e->select_slot(slot); }
void Model::set_prompt_images(const std::vector<PromptImage> & images) { impl_->e->set_prompt_images(images); }
int Model::lend_device_memory(size_t bytes) {
    auto * l = impl_->e->memory_loans();
    return l ? l->lend_device_memory(bytes) : 0;
}
void Model::return_device_memory() noexcept {
    if (auto * l = impl_->e->memory_loans()) l->return_device_memory();
}
void Model::spec_begin(const std::vector<uint32_t> & prompt, uint32_t count, int draft) {
    impl_->e->spec_begin(prompt, count, draft);
}
void Model::spec_prefill_begin(const std::vector<uint32_t> & prompt, uint32_t count, int draft) {
    if (auto * c = impl_->e->chunked_prefill()) c->spec_prefill_begin(prompt, count, draft);
    else impl_->e->spec_begin(prompt, count, draft);
}
bool Model::spec_prefill_step() {
    auto * c = impl_->e->chunked_prefill();
    return c && c->spec_prefill_step();
}
bool Model::spec_advance() { return impl_->e->spec_advance(); }
void Model::spec_step(const std::vector<int> & slots, std::vector<char> & done) {
    std::unique_ptr<bool[]> d(new bool[slots.size()]());
    impl_->e->spec_step(slots.data(), int(slots.size()), d.get());
    done.assign(d.get(), d.get() + slots.size());
}
std::vector<uint32_t> Model::spec_finish(uint64_t * stats) { return impl_->e->spec_finish(stats); }
bool Model::spec_cut(int slot) const { return impl_->e->spec_cut(slot); }
void Model::spec_stop() { impl_->e->spec_stop(); }
const std::vector<uint32_t> & Model::spec_tokens(int slot) const { return impl_->e->spec_tokens(slot); }
void Model::spec_live_stats(int slot, uint64_t & drafted, uint64_t & accepted) const {
    impl_->e->spec_live_stats(slot, drafted, accepted);
}
uint32_t Model::prefix_reuse(int slot, const std::vector<uint32_t> & prompt) const { return impl_->e->prefix_reuse(slot, prompt); }
uint32_t Model::prefix_reuse(int slot, const std::vector<uint32_t> & prompt, const std::vector<PromptImage> & images) const {
    return impl_->e->prefix_reuse(slot, prompt, images);
}
uint32_t Model::prompt_reused(uint32_t forecast) const {
    const int64_t n = impl_->e->prompt_reused();
    return n < 0 ? forecast : uint32_t(n);
}
bool Model::share_kept(int slot, const std::vector<uint32_t> & prompt) { select_slot(slot); return impl_->e->share_kept(prompt); }
bool Model::share_kept(int slot, const std::vector<uint32_t> & prompt, const std::vector<PromptImage> & images) {
    select_slot(slot);
    return impl_->e->share_kept(prompt, images);
}
std::unique_ptr<StateBlob> Model::export_state(int slot) {
    auto * s = impl_->e->conversation_states();
    return s ? s->export_state(slot) : nullptr;
}
std::string Model::import_state(int slot, const StateBlob & blob) {
    auto * s = impl_->e->conversation_states();
    return s ? s->import_state(slot, blob) : "this engine does not import conversation states";
}
std::unique_ptr<StateBlob> Model::export_state_for(const std::vector<uint32_t> & prompt, const std::string & entity) {
    auto * s = impl_->e->conversation_states();
    return s ? s->export_state_for(prompt, entity) : nullptr;
}
std::string Model::adopt_state(StateBlob blob) {
    auto * s = impl_->e->conversation_states();
    return s ? s->adopt_state(std::move(blob)) : "this engine does not adopt conversation states";
}
void Model::release_state(uint64_t conv) {
    if (auto * s = impl_->e->conversation_states()) s->release_state(conv);
}
bool Model::supports_mongrel_kv() const {
#if TQLLM_ENABLE_MONGRELKV
    return impl_->e->mongrel_kv_injector() != nullptr;
#else
    return false;
#endif
}
Model::MongrelKvCaps Model::mongrel_kv_capabilities() const {
    Model::MongrelKvCaps out;
#if TQLLM_ENABLE_MONGRELKV
    auto * inj = impl_->e->mongrel_kv_injector();
    if (!inj) return out;
    const auto caps = inj->mongrel_kv_capabilities();
    out.supported = caps.supports_mongrel_kv;
    out.hybrid = caps.supports_hybrid;
    out.format = caps.format;
    out.attn_layers = caps.attn_layers;
    out.recr_layers = caps.recr_layers;
#endif
    return out;
}
std::string Model::inject_mongrel_kv(int slot, const MongrelKvVerifiedPage & page) {
#if TQLLM_ENABLE_MONGRELKV
    auto * inj = impl_->e->mongrel_kv_injector();
    if (!inj) {
        return "MongrelKV unsupported architecture: this engine does not support MongrelKV injection";
    }
    return inj->inject_mongrel_kv(slot, page);
#else
    (void) slot; (void) page;
    return "mongrel_kv_disabled: built without MongrelKV support (rebuild with -DTQLLM_MONGRELKV=ON)";
#endif
}
std::string Model::export_mongrel_kv(int slot, const std::vector<uint32_t> & tokens,
                                     const MongrelKvExportOptions & opts, std::vector<uint8_t> & out_bytes) {
#if TQLLM_ENABLE_MONGRELKV
    auto * inj = impl_->e->mongrel_kv_injector();
    if (!inj) {
        return "mongrel_kv_unsupported_architecture: this engine does not support MongrelKV export";
    }
    return inj->export_mongrel_kv(slot, tokens, opts, out_bytes);
#else
    (void) slot; (void) tokens; (void) opts; (void) out_bytes;
    return "mongrel_kv_disabled: built without MongrelKV support (rebuild with -DTQLLM_MONGRELKV=ON)";
#endif
}
void Model::clear_mongrel_kv(int slot) noexcept {
#if TQLLM_ENABLE_MONGRELKV
    if (auto * inj = impl_->e->mongrel_kv_injector()) {
        inj->clear_mongrel_kv(slot);
    }
#else
    (void) slot;
#endif
}
void Model::set_cache_salt(int slot, const std::string & salt) {
#if TQLLM_ENABLE_MONGRELKV
    if (auto * inj = impl_->e->mongrel_kv_injector()) {
        inj->set_cache_salt(slot, salt);
    }
#else
    (void) slot; (void) salt;
#endif
}
bool Model::idle_pending() const { return impl_->e->idle_pending(); }
void Model::drain_idle() { impl_->e->drain_idle(); }
bool Model::prefill_ahead(int slot, const std::vector<uint32_t> & prefix) { return impl_->e->prefill_ahead(slot, prefix); }
int Model::drafter_features(const std::vector<uint32_t> & tokens, std::vector<uint16_t> & feats) {
    return impl_->e->drafter_features(tokens, feats);
}
void Model::verify(const std::vector<uint32_t> & tokens, uint32_t pos, std::vector<uint32_t> & next) {
    next.resize(tokens.size());
    impl_->e->verify(tokens.data(), int(tokens.size()), pos, next.data());
}
void Model::commit(int accepted) { impl_->e->commit(accepted); }
void Model::spec_abort(int slot) { impl_->e->spec_abort(slot); }
const float * Model::verify_logits() const { return impl_->e->verify_logits(); }
bool Model::first_logits(std::vector<float> & out) const { return impl_->e->first_logits(out); }
bool Model::set_readouts(const std::vector<uint32_t> & pos, const std::vector<std::vector<uint32_t>> & ids) {
    auto * r = impl_->e->readouts();
    return r && r->set_readouts(pos, ids);
}
bool Model::readout_logprobs(std::vector<std::vector<double>> & out) {
    auto * r = impl_->e->readouts();
    return r && r->readout_logprobs(out);
}
bool Model::weight_view(const std::string & name, WeightView & out) const {
    const auto * v = impl_->e->weight_views();
    return v && v->weight_view(name, out);
}
void Model::set_full_logits(bool on) { impl_->e->set_full_logits(on); }
int Model::lora_count() const { auto * l = impl_->e->lora(); return l ? l->lora_count() : 0; }
void Model::set_lora(const std::vector<float> & scales) {
    if (auto * l = impl_->e->lora()) return l->set_lora(scales);
    for (float v : scales)
        if (v != 0.f) throw std::runtime_error("runtime LoRA is not supported for this model");
}
bool Model::supports_constraint() const { return impl_->e->supports_constraint(); }
void Model::set_constraint(std::shared_ptr<const TokenConstraint> c) { impl_->e->set_constraint(std::move(c)); }
void Model::set_ignore_eos(bool on) { impl_->e->set_ignore_eos(on); }
void Model::set_first_token_hook(std::function<void()> hook) { impl_->e->set_first_token_hook(std::move(hook)); }
void Model::set_continuation(int phase) { impl_->e->set_continuation(phase); }
void Model::set_penalties(float repeat, float frequency) { impl_->e->set_penalties(repeat, frequency); }
void Model::set_sampling(float temperature, float top_p, int top_k, uint64_t seed, float presence) {
    impl_->e->set_sampling(temperature, top_p, top_k, seed, presence);
}

std::vector<uint32_t> Model::generate_spec(const std::vector<uint32_t> & prompt, uint32_t count, int draft,
                                           uint64_t * stats) {
    return impl_->e->generate_spec(prompt, count, draft, stats);
}
uint32_t Model::layers() const { return impl_->e->layers(); }
std::vector<Model::RankDevice> Model::rank_devices() const { return impl_->e->rank_devices(); }
uint32_t Model::hidden_size() const { return impl_->e->hidden(); }
uint32_t Model::vocab_size() const { return impl_->e->vocab(); }


std::vector<uint32_t> Model::generate(const std::vector<uint32_t> & prompt, uint32_t count) {
    auto & e = *impl_->e;
    if (prompt.empty()) throw std::invalid_argument("empty prompt");
    if (prompt.size() > e.context() || uint64_t(prompt.size()) + count > e.context())
        throw std::runtime_error("request exceeds context capacity");
    const auto n = uint32_t(prompt.size());
    for (uint32_t i = 0; i + 1 < n; ++i) e.step(prompt[i], i, false, nullptr);
    uint32_t next = e.step(prompt[n - 1], n - 1, true, nullptr);
    std::vector<uint32_t> out;
    for (uint32_t i = 0; i < count; ++i) {
        out.push_back(next);
        if (next == e.eos()) break;
        if (i + 1 < count) next = e.step(next, n + i, true, nullptr);
    }
    return out;
}

} // namespace tqllm
