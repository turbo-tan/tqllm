#include "engine_qwen4_mlx.hpp"
#include "qwen4.hpp"
#include "qwen4_dflash2.hpp"
#include "sampling.hpp"
#include "sampling_topk.hpp"
#include "wired_limit.hpp"
#include "debug.hpp"
#include "attention_exact.hpp"
#include "width_policy.hpp"
#include "qwen4_dfcyc.hpp"
#include "qwen4_turn_store.hpp"
#include "tqllm/options.hpp"
#include "tqllm/tokenizer.hpp"
#include <mlx/mlx.h>
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <random>
#include <stdexcept>
#include <vector>

namespace tqllm {
namespace mx = mlx::core;
namespace {

// 4096-row prefill chunks need a large working set; smaller Macs keep 2048
size_t prefill_chunk_rows() {
    const auto max_ws = std::get<size_t>(mx::device_info(mx::Device::gpu).at("max_recommended_working_set_size"));
    return max_ws >= (size_t(28) << 30) ? 4096 : 2048;
}

// MLX buffer cache limit while serving; TQLLM_DEBUG=pf_cache_mb:N for A/B (default 3072 MB)
size_t qwen4_cache_limit() {
    static const int mb = tqllm::debug_int("pf_cache_mb");
    return size_t(mb > 0 ? mb : 3072) << 20;
}

class Q4DraftAhead {
public:
    Q4DraftAhead(mlx_backend::Qwen4& model, mlx_backend::Qwen4DFlash2& drafter, int width, Qwen4DfCycleProf* prof = nullptr)
        : model_(model), drafter_(drafter), prof_(prof), width_(width),
          matrix_unit_(mlx_backend::matrix_unit_available()),
          trees_(mlx_backend::draft_tree_allowed(model.exact(), matrix_unit_)) {
        if (width < 1 || width > 7) throw std::invalid_argument("Qwen4 draft-ahead width must be 1..7");
        // TQLLM_DEBUG=dftree:NxK pins every tree to N nodes with K children per node (greedy output is unchanged,
        // only the draft shape); dftree:0[xW] disables trees (chain of W, default `width`)
        if (const char* v = tqllm::debug_cstr("dftree")) {
            force_nodes_ = std::atoi(v);
            const char* x = std::strchr(v, 'x');
            force_kids_ = x ? std::atoi(x + 1) : (force_nodes_ >= 8 ? 2 : 3);
            if (force_nodes_ == 0) {
                trees_ = false;  // dftree:0xW = chain of W drafted tokens
                if (x) width_ = std::clamp(force_kids_, 1, width_);
            }
            else if (force_nodes_ < 2 || force_nodes_ > 16 || force_kids_ < 1 || force_kids_ > 16)
                throw std::invalid_argument("TQLLM_DEBUG=dftree:NxK needs N 2..16, K 1..16");
        }
    }
    // Default tree: 8x2 on M5 matrix unit (M2a flat 16-row NAX verify: 144.3 vs 126.5 tok/s on decode_192, 10/10
    // exact hash match to plain); 4x3 when the matrix unit is off.
    int tree_nodes_for(double ema) const {
        (void)ema;
        return force_nodes_ > 0 ? force_nodes_ : mlx_backend::qwen4_default_tree_nodes(matrix_unit_);
    }
    int tree_kids_for(int nodes) const {
        return force_nodes_ > 0 ? force_kids_ : mlx_backend::qwen4_default_tree_kids(nodes);
    }

    void start(uint32_t pending, int width = 0) {
        anchor_ = mx::array(pending, mx::uint32);
        position_ = mx::array(model_.position(), mx::int32);
        ema_acc_ = 1.5;
        steps_ = 0;
        const int nw = clamp_width(width);
        if (nw >= 6 && trees_) {
            tree_nodes_ = tree_nodes_for(0.0);
            is_tree_ = true;
            drafted_width_ = 0;
            drafted_.reset();
            auto nx = drafter_.draft_tree_device_at(*anchor_, *position_, tree_nodes_, tree_kids_for(tree_nodes_), 1.12f);
            mx::async_eval({nx[0], nx[1], nx[2], nx[3]});
            drafted_tree_ = std::move(nx);
        } else {
            is_tree_ = false;
            drafted_tree_.reset();
            drafted_width_ = nw;
            drafted_ = drafter_.draft_device_at(*anchor_, *position_, drafted_width_);
            mx::async_eval(*drafted_);
        }
    }

    bool active() const { return drafted_.has_value() || drafted_tree_.has_value(); }
    int drafted_width() const { return is_tree_ ? (tree_nodes_ - 1) : drafted_width_; }
    void stop() {
        anchor_.reset();
        position_.reset();
        drafted_.reset();
        drafted_tree_.reset();
        drafted_width_ = 0;
        is_tree_ = false;
    }

    struct Step {
        std::vector<uint32_t> proposed;
        std::vector<uint32_t> choices;
        int accepted = 0;
    };

    Step step(int verify, int next_width = 0) {
        if (!active()) throw std::logic_error("Qwen4 draft-ahead step before start");
        const int pos = model_.position();
        ++steps_;
        if (prof_) prof_->begin();
        if (is_tree_) {
            auto tr = *drafted_tree_;
            const int nodes = tree_nodes_;
            if (prof_ && Qwen4DfCycleProf::sync()) mx::eval({tr[0], tr[1], tr[2], tr[3]});
            if (prof_) prof_->lap(Qwen4DfCycleProf::kDraft);
            mlx_backend::Qwen4::Verification ticket;
            model_.defer_eval(true);
            mx::array verified(0.0f);
            try {
                verified = model_.verify_tree_device(tr[0], tr[1], tr[2], tr[3], ticket);
            } catch (...) {
                model_.defer_eval(false);
                throw;
            }
            model_.defer_eval(false);

            auto ch = mx::astype(mx::argmax(verified, -1), mx::uint32);
            if (prof_) prof_->lap(Qwen4DfCycleProf::kBuild);
            const bool want_tree = trees_ && clamp_width(next_width) >= 6;
            // Device-side acceptance walk: queue the next inject + draft behind the verify before the host waits, so the
            // GPU never idles while the host builds the drafter graph (TQLLM_DEBUG=dfhostwalk keeps the old order).
            static const bool host_walk = tqllm::debug_on("dfhostwalk");
            std::optional<mx::array> dev_acc;
            if (!host_walk) {
                mx::async_eval(ch);
                const int R = std::min(nodes, 8);
                auto ids = mx::arange(nodes, mx::int32);
                auto pc = mx::maximum(tr[1], mx::array(0, mx::int32));
                auto match = mx::logical_or(mx::equal(tr[0], mx::take(ch, pc, 0)), mx::equal(ids, mx::array(0, mx::int32)));
                auto bad = mx::logical_and(tr[3], mx::logical_not(mx::reshape(match, {1, nodes})));
                auto on = mx::logical_not(mx::any(bad, 1, false));  // node on the accepted root path
                auto acc = mx::subtract(mx::sum(mx::astype(on, mx::int32), false), mx::array(1, mx::int32));
                mx::async_eval(acc);  // own small buffer, so the host check below need not wait for the draft
                auto at_d = mx::logical_and(mx::reshape(on, {1, nodes}),
                                            mx::equal(mx::reshape(mx::arange(R, mx::int32), {R, 1}), mx::reshape(tr[2], {1, nodes})));
                auto kept_dev = mx::astype(mx::argmax(mx::astype(at_d, mx::int32), 1, false), mx::int32);  // 0-padded
                auto next_anchor_dev = mx::take(ch, mx::take(kept_dev, acc, 0), 0);
                auto rows_dev = mx::add(acc, mx::array(1, mx::int32));
                drafter_.inject_device(mx::take(model_.verify_features(ticket, size_t(nodes)), kept_dev, 0), rows_dev, *position_);
                auto next_position = mx::add(*position_, rows_dev);
                queue_next(want_tree, next_anchor_dev, next_position, next_width);
                anchor_ = next_anchor_dev;
                next_position_ = std::move(next_position);
                dev_acc = acc;
            }
            mx::eval(ch);
            if (prof_) prof_->lap(Qwen4DfCycleProf::kWait);
            const auto* tok = tr[0].data<uint32_t>();
            const auto* par = tr[1].data<int32_t>();
            const auto* tgt = ch.data<uint32_t>();

            std::vector<int32_t> kept{0};
            Step out;
            int cur = 0;
            while (true) {
                const uint32_t want = tgt[cur];
                int hit = -1;
                for (int c = cur + 1; c < nodes; ++c) {
                    if (par[c] == cur && tok[c] == want) {
                        hit = c;
                        break;
                    }
                }
                if (hit < 0) {
                    out.choices.push_back(want);
                    break;
                }
                out.proposed.push_back(want);
                out.choices.push_back(want);
                kept.push_back(hit);
                cur = hit;
            }
            out.accepted = int(out.proposed.size());
            ema_acc_ = 0.75 * ema_acc_ + 0.25 * double(out.accepted);
            std::vector<int32_t> hp(par, par + nodes);

            if (dev_acc) {
                // the queued draft used the device walk; it must agree with the host walk that drives accept/emit
                if (dev_acc->item<int32_t>() != out.accepted)
                    throw std::logic_error("Qwen4 draft-ahead device tree walk disagrees with the host walk");
            } else {
                auto next_anchor = mx::array(tgt[cur], mx::uint32);
                auto rows = mx::array(int32_t(out.accepted + 1), mx::int32);
                drafter_.inject_device(model_.verify_features(ticket, kept), rows, *position_);
                auto next_position = mx::add(*position_, rows);
                queue_next(want_tree, next_anchor, next_position, next_width);
                anchor_ = std::move(next_anchor);
                next_position_ = std::move(next_position);
            }

            if (model_.position() != pos + nodes)
                throw std::logic_error("Qwen4 draft-ahead tree verify moved position unexpectedly");
            if (prof_) prof_->lap(Qwen4DfCycleProf::kHost);
            model_.accept_path(ticket, kept, &hp);
            drafter_.settle_device_inject(out.accepted + 1);
            if (prof_) prof_->end(nodes, out.accepted);
            position_ = std::move(*next_position_);
            next_position_.reset();
            return out;
        }

        if (verify < 1 || verify > drafted_width_)
            throw std::invalid_argument("Qwen4 draft-ahead verify width mismatch");
        next_width = clamp_width(next_width);
        auto drafted = verify == drafted_width_ ? *drafted_ : mx::slice(*drafted_, {0}, {verify});
        if (prof_ && Qwen4DfCycleProf::sync()) mx::eval(drafted);
        if (prof_) prof_->lap(Qwen4DfCycleProf::kDraft);
        auto block = mx::concatenate({mx::reshape(*anchor_, {1}), drafted}, 0);
        mlx_backend::Qwen4::Verification ticket;
        model_.defer_eval(true);
        mx::array verified(0.0f);
        try {
            verified = model_.verify_device(block, ticket);
        } catch (...) {
            model_.defer_eval(false);
            throw;
        }
        model_.defer_eval(false);

        auto choices = mx::astype(mx::argmax(verified, -1), mx::uint32);
        if (prof_) prof_->lap(Qwen4DfCycleProf::kBuild);
        auto equal = mx::astype(mx::equal(mx::slice(choices, {0}, {verify}), drafted), mx::int32);
        auto accepted = mx::sum(mx::cumprod(equal, 0), false);
        auto next_anchor = mx::take(choices, accepted);
        auto rows = mx::add(accepted, mx::array(1, mx::int32));
        mx::async_eval({choices, accepted, next_anchor, rows});

        drafter_.inject_device(model_.verify_features(ticket, size_t(verify + 1)), rows, *position_);
        auto next_position = mx::add(*position_, rows);
        const bool switch_tree = trees_ && next_width >= 6;
        std::optional<mx::array> next_chain;
        std::optional<std::array<mx::array, 4>> next_tree;
        int next_nodes = tree_nodes_for(ema_acc_);
        if (switch_tree) {
            next_tree = drafter_.draft_tree_device_at(next_anchor, next_position, next_nodes, tree_kids_for(next_nodes), 1.12f);
            mx::async_eval({(*next_tree)[0], (*next_tree)[1], (*next_tree)[2], (*next_tree)[3]});
        } else {
            next_chain = drafter_.draft_device_at(next_anchor, next_position, next_width);
            mx::async_eval(*next_chain);
        }
        if (prof_) prof_->lap(Qwen4DfCycleProf::kHost);
        mx::eval({choices, accepted, drafted});
        if (prof_) prof_->lap(Qwen4DfCycleProf::kWait);

        Step out;
        out.accepted = accepted.item<int32_t>();
        out.proposed.assign(drafted.data<uint32_t>(), drafted.data<uint32_t>() + verify);
        out.choices.assign(choices.data<uint32_t>(), choices.data<uint32_t>() + verify + 1);
        ema_acc_ = 0.75 * ema_acc_ + 0.25 * double(out.accepted);
        if (model_.position() != pos + verify + 1)
            throw std::logic_error("Qwen4 draft-ahead verify moved position unexpectedly");
        model_.accept_prefix(ticket, size_t(out.accepted + 1));
        drafter_.settle_device_inject(out.accepted + 1);
        if (prof_) prof_->end(verify + 1, out.accepted);
        anchor_ = std::move(next_anchor);
        position_ = std::move(next_position);
        if (switch_tree) {
            drafted_tree_ = std::move(next_tree);
            drafted_.reset();
            tree_nodes_ = next_nodes;
            is_tree_ = true;
        } else {
            drafted_ = std::move(next_chain);
            drafted_tree_.reset();
            drafted_width_ = next_width;
            is_tree_ = false;
        }
        return out;
    }

private:
    // build and submit the next draft (tree or chain) from a device anchor/position
    void queue_next(bool want_tree, const mx::array& anchor, const mx::array& position, int next_width) {
        if (want_tree) {
            const int next_nodes = tree_nodes_for(ema_acc_);
            auto nx = drafter_.draft_tree_device_at(anchor, position, next_nodes, tree_kids_for(next_nodes), 1.12f);
            mx::async_eval({nx[0], nx[1], nx[2], nx[3]});
            drafted_tree_ = std::move(nx);
            drafted_.reset();
            tree_nodes_ = next_nodes;
            is_tree_ = true;
        } else {
            const int nw = clamp_width(next_width);
            auto nx = drafter_.draft_device_at(anchor, position, nw);
            mx::async_eval(nx);
            drafted_ = std::move(nx);
            drafted_tree_.reset();
            drafted_width_ = nw;
            is_tree_ = false;
        }
    }
    int clamp_width(int w) const { return w < 1 || w > width_ ? width_ : w; }
    mlx_backend::Qwen4& model_;
    mlx_backend::Qwen4DFlash2& drafter_;
    Qwen4DfCycleProf* prof_ = nullptr;
    std::optional<mx::array> next_position_;
    int width_;
    bool matrix_unit_;
    bool trees_;
    int force_nodes_ = -1, force_kids_ = 0;
    int drafted_width_ = 0, tree_nodes_ = 5, steps_ = 0;
    double ema_acc_ = 3.5;
    bool is_tree_ = false;
    std::optional<mx::array> anchor_, position_, drafted_;
    std::optional<std::array<mx::array, 4>> drafted_tree_;
};

class MlxQwen4Engine final : public Engine {
    using Clock = std::chrono::steady_clock;
public:
    MlxQwen4Engine(const std::string& model, const std::string& tokenizer, uint32_t context, const EngineOptions& options)
        : model_(model, int(context)) {
        model_.set_exact(options.exact);
        model_.qsa_from(options.qsa_from);
        if (!options.draft_model.empty()) {
            if (mlx_backend::Qwen4DFlash2::is_drafter_folder(options.draft_model)) {
                dflash_ = std::make_unique<mlx_backend::Qwen4DFlash2>(options.draft_model, model_);
                model_.set_dflash_layers(dflash_->feature_layers());
            } else {
                model_.load_mtp(options.draft_model);
            }
        }
        const char* env_dv = std::getenv("TQFN_DRAFT_VOCAB");
        std::string dv = !options.draft_vocab.empty() ? options.draft_vocab : (env_dv ? env_dv : "");
        if (dv == "off" || dv == "0" || dv == "none") dv.clear();
        else if (dv.empty() && dflash_) {
            namespace fs = std::filesystem;
            const fs::path mp(model), dp(options.draft_model);
            for (const fs::path& cand : {mp / "qwen4_40960.txt", mp.parent_path() / "qwen4_40960.txt",
                                         dp / "qwen4_40960.txt", dp.parent_path() / "qwen4_40960.txt"}) {
                if (fs::exists(cand)) { dv = cand.string(); break; }
            }
        }
        if (!dv.empty() && (model_.has_mtp() || dflash_)) model_.load_draft_vocab(dv);
        model_.warm_up(dflash_ ? dflash_->block_size() : 1, int(prefill_chunk_rows()));
        if (dflash_) dflash_->warm_up();
        mx::clear_cache();
        mx::set_cache_limit(qwen4_cache_limit());
        // turn reuse, unless --prompt-cache off. Not with MTP drafts: their hidden rows are not kept
        if ((options.prompt_cache || !options.prompt_cache_set) && !model_.has_mtp()) {
            Tokenizer tok;
            tok.load(tokenizer.empty() ? model : tokenizer);
            const size_t parked = options.prompt_park < 0 ? 3 : size_t(options.prompt_park);
            turns_ = std::make_unique<mlx_backend::Qwen4TurnStore>(model_, dflash_.get(), tok.special_id("<|im_start|>"), parked,
                                                                   int(prefill_chunk_rows()));
        }
        std::fprintf(stderr, "qwen4 MLX: memory active=%.2f GB cache=%.2f GB attn_layers=%d drafter=%s draft_vocab=%s\n",
                     mx::get_active_memory() / 1e9, mx::get_cache_memory() / 1e9, model_.attention_layers(),
                     dflash_ ? "dflash2" : (model_.has_mtp() ? "mtp" : "off"),
                     model_.has_draft_vocab() ? "on" : "off");
    }
    bool incremental() const override { return true; }
    bool has_drafter() const override { return dflash_ != nullptr || model_.has_mtp(); }
    bool native_mtp() const override { return !dflash_ && model_.has_mtp(); }
    bool prompt_cache_enabled() const override { return turns_ != nullptr; }
    uint32_t prefix_reuse(int, const std::vector<uint32_t>& prompt) const override { return turns_ ? turns_->reuse(prompt) : 0; }
    // The returned answer's message, read while idle: up to its last chunk boundary, so a short answer waits for the next turn
    bool prefill_ahead(int, const std::vector<uint32_t>& prefix) override {
        if (!turns_ || !done_ || !turns_->live() || prefix.size() + 16 > size_t(model_.context())) return false;
        std::vector<uint32_t> next = prefix;
        next.push_back(turns_->im_start());  // the message after it
        const auto starts = mlx_backend::qwen4_turn_starts(next, turns_->im_start());
        if (starts.empty() || starts.back() <= turns_->reuse_live(next)) return false;
        try {
            const auto t0 = Clock::now();
            const uint32_t end = starts.back(), from = turns_->resume(next, int(next.size()) + 16);
            model_.reserve_kv(int(next.size()) + 16);
            dflash_active_ = dflash_ != nullptr;
            mtp_active_ = false;
            prefill(next, from, end);
            mx::clear_cache();
            std::fprintf(stderr, "tqserve: prefilled the returned answer while idle: %u tokens in %.2f s\n", end - from,
                         std::chrono::duration<double>(Clock::now() - t0).count());
            return true;
        } catch (const std::exception& e) {
            forget();
            std::fprintf(stderr, "tqserve: idle prefill of the returned answer failed: %s\n", e.what());
            return false;
        }
    }
    void set_ignore_eos(bool value) override { ignore_eos_ = value; }
    void set_first_token_hook(std::function<void()> hook) override { first_token_ = std::move(hook); }
    void set_sampling(float temperature, float top_p, int top_k, uint64_t seed, float) override {
        temperature_ = std::max(temperature, 0.f);
        top_p_ = std::clamp(top_p, 0.f, 1.f);
        if (top_p_ == 0.f) top_p_ = 1.f;
        top_k_ = top_k;
        rng_.seed(seed);
    }
    uint32_t step(uint32_t token, uint32_t pos, bool sample, float* capture) override {
        if (capture) throw std::runtime_error("Qwen4 Metal does not expose CUDA-style captures");
        if (pos == 0) { if (turns_) turns_->drop_live(); model_.reset(); }
        if (pos != uint32_t(model_.position())) throw std::invalid_argument("Qwen4 Metal step position mismatch");
        auto lg = model_.forward(std::span<const uint32_t>(&token, 1));
        return sample ? pick(lg) : 0;
    }
    void spec_begin(const std::vector<uint32_t>& prompt, uint32_t count, int depth) override {
        try {
            begin_request(prompt, count, depth);
        } catch (...) {
            done_ = true;
            mtp_active_ = false;
            dflash_active_ = false;
            ahead_.reset();
            residency_.release();
            drafts_.clear();
            output_.clear();
            forget();
            throw;
        }
    }
    bool spec_advance() override {
        try {
            return advance_request();
        } catch (...) {
            done_ = true;
            mtp_active_ = false;
            dflash_active_ = false;
            ahead_.reset();
            residency_.release();
            drafts_.clear();
            output_.clear();
            forget();
            throw;
        }
    }
    void spec_abort(int slot) override {
        select_slot(slot);
        done_ = true;
        mtp_active_ = false;
        dflash_active_ = false;
        ahead_.reset();
        residency_.release();
        drafts_.clear();
        output_.clear();
        model_.settle();
        if (turns_ && turns_->live()) return;  // a cancelled answer leaves the conversation's kept rows as they were
        model_.reset();
        if (dflash_) dflash_->reset();
        model_.release_kv();
    }
    const std::vector<uint32_t>& spec_tokens(int slot) const override {
        if (slot != 0) throw std::invalid_argument("Qwen4 Metal has one slot");
        return output_;
    }
    std::vector<uint32_t> spec_finish(uint64_t* stats) override {
        done_ = true;
        ahead_.reset();
        residency_.release();
        model_.settle();
        if (dflash_) dflash_->settle_to_host(model_.position());
        if (stats) {
            stats[0] = steps_;
            stats[1] = drafted_;
            stats[2] = accepted_;
            stats[3] = uint64_t(std::chrono::duration<double, std::micro>(Clock::now() - decode_start_).count());
            stats[4] = prefill_us_;
        }
        dfprof_.report(output_.size(), std::chrono::duration<double, std::micro>(Clock::now() - decode_start_).count());
        return output_;
    }
    std::vector<uint32_t> generate_spec(const std::vector<uint32_t>& prompt, uint32_t count, int depth, uint64_t* stats) override {
        spec_begin(prompt, count, depth);
        while (spec_advance()) {}
        return spec_finish(stats);
    }
    void synchronize() override { mx::synchronize(); }
    uint32_t layers() const override { return uint32_t(model_.layer_count()); }
    uint32_t hidden() const override { return uint32_t(model_.hidden_size()); }
    uint32_t vocab() const override { return uint32_t(model_.vocabulary()); }
    uint32_t eos() const override { return model_.eos_token_id(); }
    uint32_t context() const override { return uint32_t(model_.context()); }

private:
    void begin_request(const std::vector<uint32_t>& prompt, uint32_t count, int depth) {
        if (prompt.empty() || prompt.size() >= size_t(model_.context()))
            throw std::invalid_argument("Qwen4 Metal prompt exceeds context");
        output_.clear();
        drafts_.clear();
        ahead_.reset();
        steps_ = drafted_ = accepted_ = 0;
        verify_us_ = draft_us_ = 0;
        dfprof_.reset();
        pos_hits_.assign(16, 0);
        pos_tries_.assign(16, 0);
        done_ = false;
        dflash_active_ = dflash_ != nullptr;
        int eff_depth = depth;
        if (const auto* env_d = tqllm::debug_value("mtp_depth")) {
            eff_depth = std::atoi(env_d->c_str());
            if (eff_depth == 0) dflash_active_ = false;
        }
        else if (!dflash_active_ && eff_depth == 4) eff_depth = 1;  // Apple Silicon M5 optimal single-MTP depth
        mtp_tau_ = 0.f;
        if (const auto* env_t = tqllm::debug_value("mtp_tau")) mtp_tau_ = std::max(0.f, float(std::atof(env_t->c_str())));
        mtp_active_ = !dflash_active_ && model_.has_mtp() && eff_depth > 0;
        depth_ = dflash_active_ ? (dflash_->block_size() - 1) : (mtp_active_ ? std::clamp(eff_depth, 1, 16) : 0);
        count_ = std::min(count, uint32_t(model_.context()) - uint32_t(prompt.size()));
        const size_t need_kv = prompt.size() + count_ + 32;
        const auto t0 = Clock::now();
        const uint32_t from = turns_ ? turns_->resume(prompt, int(need_kv)) : 0;
        if (from) {
            std::fprintf(stderr, "tqserve: turn reuse: %u of %zu prompt tokens held, prefill %zu\n", from, prompt.size(), prompt.size() - from);
        } else {
            model_.reset();
            if (dflash_) dflash_->reset();
            if (prompt.size() > 8192 || last_kv_need_ > need_kv * 2) model_.release_kv();
        }
        last_kv_need_ = need_kv;
        model_.reserve_kv(int(need_kv));
        std::optional<mx::array> prev_h;
        const mx::array logits = prefill(prompt, from, uint32_t(prompt.size()), &prev_h);
        decode_start_ = Clock::now();
        prefill_us_ = uint64_t(std::chrono::duration<double, std::micro>(decode_start_ - t0).count());
        if (!wired_.overridden()) residency_.hold(mx::get_active_memory(), size_t(256) << 20);
        if (prompt.size() >= 2000) {
            const double act = mx::get_active_memory() / 1e9;
            const double held = std::max(0.0, (mx::get_active_memory() - model_.kv_budget(1024).in_use) / 1e9);
            std::fprintf(stderr, "qwen4 MLX: prefill %zu tok done active=%.2f GB held=%.2f GB peak=%.2f GB cache=%.2f GB\n",
                         prompt.size(), act, held, mx::get_peak_memory() / 1e9, mx::get_cache_memory() / 1e9);
        }
        done_ = count_ == 0;
        if (!done_) {
            const uint32_t first = pick(logits);
            emit(first);
            if (first_token_) first_token_();
            if (dflash_active_ && !done_) {
                const int room = std::min(depth_, std::max(0, model_.context() - model_.position() - 1));
                const int rem = std::min(room, int(count_ - output_.size()));
                if (rem >= 1) {
                    if (temperature_ == 0.f) {
                        model_.set_dflash_capture(true);
                        ahead_.emplace(model_, *dflash_, depth_, Qwen4DfCycleProf::on() ? &dfprof_ : nullptr);
                        ahead_->start(first, std::min(depth_, room));
                    } else {
                        const auto td0 = Clock::now();
                        auto d = dflash_->draft(first, model_.position(), std::min(depth_, rem));
                        mx::eval(d);
                        drafts_.assign(d.data<uint32_t>(), d.data<uint32_t>() + d.shape(0));
                        draft_us_ += uint64_t(std::chrono::duration<double, std::micro>(Clock::now() - td0).count());
                    }
                }
            } else if (mtp_active_ && !done_ && prev_h) {
                const int avail = std::min(depth_, std::max(0, model_.context() - model_.position() - 1));
                const int dlen = std::min(avail, int(count_ - output_.size()));
                const auto td0 = Clock::now();
                drafts_ = draft_step(std::span<const uint32_t>(&first, 1), *prev_h, dlen);
                draft_us_ += uint64_t(std::chrono::duration<double, std::micro>(Clock::now() - td0).count());
            }
        }
    }
    // Reads prompt[from, end) in chunks and returns the last one's logits; the model stands at `from`. With turn reuse the
    // chunks restart at message starts and the state is kept at some of them (qwen4_turns.hpp).
    mx::array prefill(const std::vector<uint32_t>& prompt, uint32_t from, uint32_t end, std::optional<mx::array>* prev_h = nullptr) {
        const uint32_t chunk = uint32_t(prefill_chunk_rows());
        mx::set_cache_limit(qwen4_cache_limit());
        const std::span<const uint32_t> tokens(prompt.data(), end);
        const auto starts = turns_ ? mlx_backend::qwen4_turn_starts(prompt, turns_->im_start()) : std::vector<uint32_t>{};
        const auto keep = mlx_backend::qwen4_kept_positions(starts);
        std::vector<uint32_t> targets;  // the positions a draft may start from
        for (const uint32_t k : keep) if (k > from && k <= end) targets.push_back(k);
        targets.push_back(end);
        const bool log_pf = tqllm::debug_on("prefill") && prompt.size() > chunk;
        mx::array logits(0.0f);
        for (uint32_t at = from, stop; at < end; at = stop) {
            const auto tc0 = Clock::now();
            stop = mlx_backend::turn_chunk_end(starts, at, end, chunk);
            const uint32_t take = stop - at;
            const bool cap_df = dflash_active_ && mlx_backend::qwen4_draft_features(at, stop, uint32_t(dflash_->window()), targets);
            model_.set_dflash_capture(cap_df);
            if (stop < end) model_.prefetch_next(tokens.subspan(stop, mlx_backend::turn_chunk_end(starts, stop, end, chunk) - stop));
            logits = model_.forward(tokens.subspan(at, take));
            if (dflash_active_) {
                if (cap_df) dflash_->inject(model_.dflash_features(), int(at));
                else dflash_->skip(int(take), int(at));
            } else if (mtp_active_ && prev_h) {
                auto ch = model_.last_hidden();
                const int m = ch.shape(0), hc = ch.shape(1), hid = ch.shape(2);
                if (*prev_h) {
                    auto h_rows = m > 1
                        ? mx::concatenate({**prev_h, mx::slice(ch, {0, 0, 0}, {m - 1, hc, hid})}, 0)
                        : **prev_h;
                    model_.mtp_prefill(tokens.subspan(at, take), h_rows);
                } else if (m > 1) {
                    auto h_rows = mx::slice(ch, {0, 0, 0}, {m - 1, hc, hid});
                    model_.mtp_prefill(tokens.subspan(at + 1, take - 1), h_rows);
                }
                *prev_h = mx::slice(ch, {m - 1, 0, 0}, {m, hc, hid});
            }
            if (std::find(keep.begin(), keep.end(), stop) != keep.end()) turns_->keep(prompt, stop);
            if (log_pf) {
                const double cms = std::chrono::duration<double, std::milli>(Clock::now() - tc0).count();
                std::fprintf(stderr, "PF_CH p=%zu at=%u take=%u ms=%.2f tps=%.1f active=%.2f cache=%.2f\n",
                             prompt.size(), at, take, cms, 1000.0 * double(take) / cms,
                             mx::get_active_memory() / 1e9, mx::get_cache_memory() / 1e9);
            }
        }
        return logits;
    }
    // after a failure nothing of any conversation stays
    void forget() {
        if (turns_) turns_->drop_all();
        model_.reset();
        if (dflash_) dflash_->reset();
        model_.release_kv();
    }
    bool advance_request() {
        if (done_) return false;
        if (dflash_active_ && ahead_ && ahead_->active()) {
            const int vwidth = ahead_->drafted_width();
            const int avail_ctx = model_.context() - model_.position();
            if (1 + vwidth > avail_ctx || count_ - output_.size() <= 1) {
                ahead_->stop();
                dflash_->settle_to_host(model_.position());
                const uint32_t token = output_.back();
                auto logits = model_.forward(std::span<const uint32_t>(&token, 1));
                ++steps_;
                emit(pick(logits));
                return !done_;
            }
            const auto tv0 = Clock::now();
            const auto st = ahead_->step(vwidth, depth_);
            verify_us_ += uint64_t(std::chrono::duration<double, std::micro>(Clock::now() - tv0).count());
            for (int i = 0; i < vwidth; ++i) {
                if (size_t(i) < pos_tries_.size()) ++pos_tries_[size_t(i)];
                if (i < st.accepted && size_t(i) < pos_hits_.size()) ++pos_hits_[size_t(i)];
            }
            ++steps_;
            drafted_ += uint64_t(vwidth);
            accepted_ += uint64_t(st.accepted);
            for (int i = 0; i < st.accepted; ++i) {
                emit(st.proposed[size_t(i)]);
                if (done_) break;
            }
            if (!done_) emit(st.choices[size_t(st.accepted)]);
            if (done_) {
                ahead_->stop();
                dflash_->settle_to_host(model_.position());
                if (tqllm::debug_on("draft")) {
                    std::fprintf(stderr, "QWEN4_DFLASH2_STATS steps=%llu drafted=%llu accepted=%llu cycle=%.1fms pos=",
                                 (unsigned long long)steps_, (unsigned long long)drafted_,
                                 (unsigned long long)accepted_, verify_us_ / 1e3);
                    for (int i = 0; i < depth_; ++i)
                        std::fprintf(stderr, "%s%llu/%llu", i ? "," : "", (unsigned long long)pos_hits_[size_t(i)],
                                     (unsigned long long)pos_tries_[size_t(i)]);
                    std::fprintf(stderr, "\n");
                }
            }
            return !done_;
        }
        if (dflash_active_) {
            const int max_verify = std::max(1, model_.context() - model_.position());
            if (int(1 + drafts_.size()) > max_verify) drafts_.resize(size_t(std::max(0, max_verify - 1)));
            if (drafts_.empty()) {
                const uint32_t token = output_.back();
                auto logits = model_.forward(std::span<const uint32_t>(&token, 1));
                ++steps_;
                emit(pick(logits));
                return !done_;
            }
            std::vector<uint32_t> verify_toks;
            verify_toks.reserve(1 + drafts_.size());
            verify_toks.push_back(output_.back());
            verify_toks.insert(verify_toks.end(), drafts_.begin(), drafts_.end());
            const int pos0 = model_.position();
            const int want = int(drafts_.size());
            mlx_backend::Qwen4::Verification batch;
            model_.set_dflash_capture(true);
            auto verified = model_.verify(verify_toks, batch);
            const int rows = want + 1;
            const int k = top_k_ > 0 ? std::min(top_k_, model_.vocabulary()) : 64;
            auto scaled = mx::multiply(mx::astype(mx::reshape(verified, {rows, -1}), mx::float32),
                                       mx::array(1.0f / temperature_));
            auto [idx, val] = mlx_backend::row_topk(scaled, k);
            mx::eval(idx, val);
            const auto* pi = idx.data<uint32_t>();
            const auto* pv = val.data<float>();
            std::vector<uint32_t> sampled(size_t(rows), 0u);
            std::vector<std::pair<double, uint32_t>> dist;
            int acc = 0;
            for (; acc < want; ++acc) {
                dist = mlx_backend::filtered_distribution(pv + acc * k, pi + acc * k, k, top_p_);
                const auto [taken, tok] = mlx_backend::speculative_pick(dist, drafts_[size_t(acc)], rng_);
                sampled[size_t(acc)] = tok;
                if (!taken) break;
            }
            if (acc == want) {
                dist = mlx_backend::filtered_distribution(pv + want * k, pi + want * k, k, top_p_);
                sampled[size_t(want)] = mlx_backend::draw_excluding(dist, UINT32_MAX, rng_);
            }
            const size_t accept_count = size_t(1 + acc);
            model_.accept_prefix(batch, accept_count);
            auto feats = model_.verify_features(batch, accept_count);
            dflash_->inject(feats, pos0);
            ++steps_;
            drafted_ += uint64_t(want);
            accepted_ += uint64_t(acc);
            for (int i = 0; i < acc; ++i) {
                emit(drafts_[size_t(i)]);
                if (done_) break;
            }
            const uint32_t bonus = sampled[size_t(acc)];
            if (!done_) emit(bonus);
            if (!done_) {
                const int avail = std::min(depth_, std::max(0, model_.context() - model_.position() - 1));
                const int dlen = std::min(avail, int(count_ - output_.size()));
                if (dlen >= 1) {
                    auto d = dflash_->draft(bonus, model_.position(), dlen);
                    mx::eval(d);
                    drafts_.assign(d.data<uint32_t>(), d.data<uint32_t>() + d.shape(0));
                } else {
                    drafts_.clear();
                }
            } else {
                drafts_.clear();
            }
            return !done_;
        }
        if (!mtp_active_ || drafts_.empty()) {
            const uint32_t token = output_.back();
            auto logits = plain_forward(token);
            ++steps_;
            emit(pick(logits));
            return !done_;
        }
        const int max_verify = std::max(1, model_.context() - model_.position());
        if (int(1 + drafts_.size()) > max_verify) drafts_.resize(size_t(std::max(0, max_verify - 1)));
        if (drafts_.empty()) {
            const uint32_t token = output_.back();
            auto logits = plain_forward(token);
            ++steps_;
            emit(pick(logits));
            return !done_;
        }
        std::vector<uint32_t> verify_toks;
        verify_toks.reserve(1 + drafts_.size());
        verify_toks.push_back(output_.back());
        verify_toks.insert(verify_toks.end(), drafts_.begin(), drafts_.end());

        const auto tv0 = Clock::now();
        mlx_backend::Qwen4::Verification batch;
        auto logits = model_.verify(verify_toks, batch);
        auto preds = temperature_ == 0.f
            ? mx::argmax(logits, -1)
            : mlx_backend::sample_rows(logits, temperature_,
                                       top_k_ > 0 ? std::min(top_k_, model_.vocabulary()) : 64,
                                       top_p_, rng_());
        mx::eval(preds);
        const uint32_t* pp = preds.data<uint32_t>();

        size_t matched = 0;
        for (size_t i = 0; i < drafts_.size(); ++i) {
            if (i < pos_tries_.size()) ++pos_tries_[i];
            if (pp[i] != drafts_[i]) break;
            if (i < pos_hits_.size()) ++pos_hits_[i];
            ++matched;
            emit(drafts_[i]);
            if (done_) break;
        }
        const size_t accept_count = 1 + matched;
        model_.accept_prefix(batch, accept_count);
        verify_us_ += uint64_t(std::chrono::duration<double, std::micro>(Clock::now() - tv0).count());
        ++steps_;
        drafted_ += uint64_t(drafts_.size());
        accepted_ += uint64_t(matched);

        if (!done_) {
            const uint32_t bonus = pp[matched];
            emit(bonus);
            if (!done_) {
                auto h_acc = model_.verify_hidden(batch, accept_count);
                std::vector<uint32_t> catchup;
                catchup.reserve(accept_count);
                for (size_t i = 0; i < matched; ++i) catchup.push_back(drafts_[i]);
                catchup.push_back(bonus);
                const int avail = std::min(depth_, std::max(0, model_.context() - model_.position() - 1));
                const int dlen = std::min(avail, int(count_ - output_.size()));
                const auto td0 = Clock::now();
                drafts_ = draft_step(catchup, h_acc, dlen);
                draft_us_ += uint64_t(std::chrono::duration<double, std::micro>(Clock::now() - td0).count());
            } else {
                drafts_.clear();
            }
        } else {
            drafts_.clear();
        }
        if (done_ && mtp_active_ && tqllm::debug_on("draft")) {
            std::fprintf(stderr, "QWEN4_MTP_STATS steps=%llu drafted=%llu accepted=%llu verify=%.1fms draft=%.1fms pos=",
                         (unsigned long long)steps_, (unsigned long long)drafted_, (unsigned long long)accepted_,
                         verify_us_ / 1e3, draft_us_ / 1e3);
            for (int i = 0; i < depth_; ++i)
                std::fprintf(stderr, "%s%llu/%llu", i ? "," : "", (unsigned long long)pos_hits_[size_t(i)],
                             (unsigned long long)pos_tries_[size_t(i)]);
            std::fprintf(stderr, "\n");
        }
        return !done_;
    }
    std::vector<uint32_t> draft_step(std::span<const uint32_t> tokens, const mx::array& h_rows, int dlen) {
        if (dlen <= 1 || mtp_tau_ <= 0.f) return model_.mtp_advance_drafts(tokens, h_rows, dlen);
        std::vector<float> probs;
        auto out = model_.mtp_advance_drafts(tokens, h_rows, dlen, &probs);
        while (out.size() > 1 && probs.size() == out.size() && probs.back() < mtp_tau_) {
            out.pop_back();
            probs.pop_back();
        }
        return out;
    }
    // Plain decode step: the logits stay lazy so the pick below evaluates forward + argmax / sampling in one
    // submission (one GPU round trip per token instead of two). TQLLM_DEBUG=q4_eager_logits restores the old order.
    mx::array plain_forward(uint32_t token) {
        static const bool eager = tqllm::debug_on("q4_eager_logits");
        if (eager) return model_.forward(std::span<const uint32_t>(&token, 1));
        model_.defer_eval(true);
        try {
            auto logits = model_.forward(std::span<const uint32_t>(&token, 1));
            model_.defer_eval(false);
            return logits;
        } catch (...) {
            model_.defer_eval(false);
            throw;
        }
    }
    uint32_t pick(const mx::array& logits) {
        if (temperature_ == 0.f) return mx::argmax(logits, -1).item<uint32_t>();
        const int k = top_k_ > 0 ? std::min(top_k_, model_.vocabulary()) : 64;
        return mlx_backend::sample_rows(logits, temperature_, k, top_p_, rng_()).item<uint32_t>();
    }
    void emit(uint32_t token) {
        output_.push_back(token);
        done_ = output_.size() >= count_ || (!ignore_eos_ && token == eos());
    }

    mlx_backend::ScopedWiredLimit wired_;
    mlx_backend::RequestResidency residency_;
    mlx_backend::Qwen4 model_;
    std::unique_ptr<mlx_backend::Qwen4DFlash2> dflash_;
    std::unique_ptr<mlx_backend::Qwen4TurnStore> turns_;  // null: --prompt-cache off
    std::optional<Q4DraftAhead> ahead_;
    std::vector<uint32_t> output_, drafts_;
    std::function<void()> first_token_;
    std::mt19937_64 rng_{0};
    Clock::time_point decode_start_;
    uint64_t steps_ = 0, drafted_ = 0, accepted_ = 0, prefill_us_ = 0, verify_us_ = 0, draft_us_ = 0;
    size_t last_kv_need_ = 0;
    std::vector<uint64_t> pos_hits_, pos_tries_;
    Qwen4DfCycleProf dfprof_;
    uint32_t count_ = 0;
    float temperature_ = 0.f, top_p_ = 1.f, mtp_tau_ = 0.f;
    int top_k_ = 0, depth_ = 0;
    bool done_ = true, ignore_eos_ = false, mtp_active_ = false, dflash_active_ = false;
};

}  // namespace

std::unique_ptr<Engine> make_mlx_qwen4_engine(const std::string& model, const std::string& tokenizer,
                                              uint32_t context, int slots, const EngineOptions& options) {
    if (slots != 1) throw std::invalid_argument("Qwen4 Metal requires --np 1");
    return std::make_unique<MlxQwen4Engine>(model, tokenizer, context, options);
}

}  // namespace tqllm
