#include "engine_qwen4_mlx.hpp"
#include "qwen4.hpp"
#include "qwen4_dflash2.hpp"
#include "sampling.hpp"
#include "sampling_topk.hpp"
#include "wired_limit.hpp"
#include "debug.hpp"
#include "attention_exact.hpp"
#include "width_policy.hpp"
#include "tqllm/options.hpp"
#include <mlx/mlx.h>
#include <algorithm>
#include <chrono>
#include <cstdlib>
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

class Q4DraftAhead {
public:
    Q4DraftAhead(mlx_backend::Qwen4& model, mlx_backend::Qwen4DFlash2& drafter, int width)
        : model_(model), drafter_(drafter), width_(width),
          trees_(mlx_backend::draft_tree_allowed(model.exact(), mlx_backend::matrix_unit_available())) {
        if (width < 1 || width > 7) throw std::invalid_argument("Qwen4 draft-ahead width must be 1..7");
    }

    void start(uint32_t pending, int width = 0) {
        anchor_ = mx::array(pending, mx::uint32);
        position_ = mx::array(model_.position(), mx::int32);
        ema_acc_ = 1.5;
        steps_ = 0;
        const int nw = clamp_width(width);
        if (nw >= 6 && trees_) {
            tree_nodes_ = 6;
            is_tree_ = true;
            drafted_width_ = 0;
            drafted_.reset();
            auto nx = drafter_.draft_tree_device_at(*anchor_, *position_, tree_nodes_, 3, 1.12f);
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
        if (is_tree_) {
            auto tr = *drafted_tree_;
            const int nodes = tree_nodes_;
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
            mx::eval(ch);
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

            auto next_anchor = mx::array(tgt[cur], mx::uint32);
            auto rows = mx::array(int32_t(out.accepted + 1), mx::int32);
            drafter_.inject_device(model_.verify_features(ticket, kept), rows, *position_);
            auto next_position = mx::add(*position_, rows);

            const bool want_tree = trees_ && clamp_width(next_width) >= 6;
            if (want_tree) {
                const int next_nodes = ema_acc_ >= 2.85 ? 8 : 6;
                const int next_ch = next_nodes == 8 ? 2 : 3;
                auto nx = drafter_.draft_tree_device_at(next_anchor, next_position, next_nodes, next_ch, 1.12f);
                mx::async_eval({nx[0], nx[1], nx[2], nx[3]});
                drafted_tree_ = std::move(nx);
                drafted_.reset();
                tree_nodes_ = next_nodes;
                is_tree_ = true;
            } else {
                const int nw = clamp_width(next_width);
                auto nx = drafter_.draft_device_at(next_anchor, next_position, nw);
                mx::async_eval(nx);
                drafted_ = std::move(nx);
                drafted_tree_.reset();
                drafted_width_ = nw;
                is_tree_ = false;
            }

            if (model_.position() != pos + nodes)
                throw std::logic_error("Qwen4 draft-ahead tree verify moved position unexpectedly");
            model_.accept_path(ticket, kept, &hp);
            drafter_.settle_device_inject(out.accepted + 1);
            anchor_ = std::move(next_anchor);
            position_ = std::move(next_position);
            return out;
        }

        if (verify < 1 || verify > drafted_width_)
            throw std::invalid_argument("Qwen4 draft-ahead verify width mismatch");
        next_width = clamp_width(next_width);
        auto drafted = verify == drafted_width_ ? *drafted_ : mx::slice(*drafted_, {0}, {verify});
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
        int next_nodes = ema_acc_ >= 2.85 ? 8 : 6;
        if (switch_tree) {
            next_tree = drafter_.draft_tree_device_at(next_anchor, next_position, next_nodes, next_nodes == 8 ? 2 : 3, 1.12f);
            mx::async_eval({(*next_tree)[0], (*next_tree)[1], (*next_tree)[2], (*next_tree)[3]});
        } else {
            next_chain = drafter_.draft_device_at(next_anchor, next_position, next_width);
            mx::async_eval(*next_chain);
        }
        mx::eval({choices, accepted, drafted});

        Step out;
        out.accepted = accepted.item<int32_t>();
        out.proposed.assign(drafted.data<uint32_t>(), drafted.data<uint32_t>() + verify);
        out.choices.assign(choices.data<uint32_t>(), choices.data<uint32_t>() + verify + 1);
        ema_acc_ = 0.75 * ema_acc_ + 0.25 * double(out.accepted);
        if (model_.position() != pos + verify + 1)
            throw std::logic_error("Qwen4 draft-ahead verify moved position unexpectedly");
        model_.accept_prefix(ticket, size_t(out.accepted + 1));
        drafter_.settle_device_inject(out.accepted + 1);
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
    int clamp_width(int w) const { return w < 1 || w > width_ ? width_ : w; }
    mlx_backend::Qwen4& model_;
    mlx_backend::Qwen4DFlash2& drafter_;
    int width_;
    bool trees_;
    int drafted_width_ = 0, tree_nodes_ = 5, steps_ = 0;
    double ema_acc_ = 3.5;
    bool is_tree_ = false;
    std::optional<mx::array> anchor_, position_, drafted_;
    std::optional<std::array<mx::array, 4>> drafted_tree_;
};

class MlxQwen4Engine final : public Engine {
    using Clock = std::chrono::steady_clock;
public:
    MlxQwen4Engine(const std::string& model, uint32_t context, const EngineOptions& options)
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
        mx::set_cache_limit(size_t(3072) << 20);
        std::fprintf(stderr, "qwen4 MLX: memory active=%.2f GB cache=%.2f GB attn_layers=%d drafter=%s draft_vocab=%s\n",
                     mx::get_active_memory() / 1e9, mx::get_cache_memory() / 1e9, model_.attention_layers(),
                     dflash_ ? "dflash2" : (model_.has_mtp() ? "mtp" : "off"),
                     model_.has_draft_vocab() ? "on" : "off");
    }
    bool incremental() const override { return true; }
    bool has_drafter() const override { return dflash_ != nullptr || model_.has_mtp(); }
    bool native_mtp() const override { return !dflash_ && model_.has_mtp(); }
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
        if (pos == 0) model_.reset();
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
            model_.reset();
            if (dflash_) dflash_->reset();
            model_.release_kv();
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
            model_.reset();
            if (dflash_) dflash_->reset();
            model_.release_kv();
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
        model_.reset();
        if (dflash_) dflash_->reset();
        const size_t need_kv = prompt.size() + count_ + 32;
        if (prompt.size() > 8192 || last_kv_need_ > need_kv * 2) model_.release_kv();
        last_kv_need_ = need_kv;
        model_.reserve_kv(int(need_kv));
        const auto t0 = Clock::now();
        const size_t kChunk = prefill_chunk_rows();
        mx::set_cache_limit(size_t(3072) << 20);
        mx::array logits(0.0f);
        std::optional<mx::array> prev_h;
        const size_t tail_start = dflash_active_ && prompt.size() > size_t(dflash_->window())
                                ? prompt.size() - size_t(dflash_->window()) : 0;
        const bool log_pf = tqllm::debug_on("prefill") && prompt.size() > kChunk;
        for (size_t at = 0; at < prompt.size(); at += kChunk) {
            const auto tc0 = Clock::now();
            const size_t take = std::min(kChunk, prompt.size() - at);
            const bool cap_df = dflash_active_ && (at + take) > tail_start;
            model_.set_dflash_capture(cap_df);
            if (at + take < prompt.size())
                model_.prefetch_next(std::span<const uint32_t>(prompt).subspan(at + take, std::min(kChunk, prompt.size() - at - take)));
            logits = model_.forward(std::span<const uint32_t>(prompt).subspan(at, take));
            if (dflash_active_) {
                if (!cap_df) {
                    dflash_->skip(int(take), int(at));
                } else if (at < tail_start) {
                    const int skip = int(tail_start - at);
                    dflash_->skip(skip, int(at));
                    auto feats = model_.dflash_features();
                    dflash_->inject(mx::slice(feats, {skip, 0}, {int(take), feats.shape(1)}), int(tail_start));
                } else {
                    dflash_->inject(model_.dflash_features(), int(at));
                }
            } else if (mtp_active_) {
                auto ch = model_.last_hidden();
                const int m = ch.shape(0), hc = ch.shape(1), hid = ch.shape(2);
                if (prev_h) {
                    auto h_rows = m > 1
                        ? mx::concatenate({*prev_h, mx::slice(ch, {0, 0, 0}, {m - 1, hc, hid})}, 0)
                        : *prev_h;
                    model_.mtp_prefill(std::span<const uint32_t>(prompt).subspan(at, take), h_rows);
                } else if (m > 1) {
                    auto h_rows = mx::slice(ch, {0, 0, 0}, {m - 1, hc, hid});
                    model_.mtp_prefill(std::span<const uint32_t>(prompt).subspan(at + 1, take - 1), h_rows);
                }
                prev_h = mx::slice(ch, {m - 1, 0, 0}, {m, hc, hid});
            }
            if (log_pf) {
                const double cms = std::chrono::duration<double, std::milli>(Clock::now() - tc0).count();
                std::fprintf(stderr, "PF_CH p=%zu at=%zu take=%zu ms=%.2f tps=%.1f active=%.2f cache=%.2f\n",
                             prompt.size(), at, take, cms, 1000.0 * double(take) / cms,
                             mx::get_active_memory() / 1e9, mx::get_cache_memory() / 1e9);
            }
        }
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
                        ahead_.emplace(model_, *dflash_, depth_);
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
            auto logits = model_.forward(std::span<const uint32_t>(&token, 1));
            ++steps_;
            emit(pick(logits));
            return !done_;
        }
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
    std::optional<Q4DraftAhead> ahead_;
    std::vector<uint32_t> output_, drafts_;
    std::function<void()> first_token_;
    std::mt19937_64 rng_{0};
    Clock::time_point decode_start_;
    uint64_t steps_ = 0, drafted_ = 0, accepted_ = 0, prefill_us_ = 0, verify_us_ = 0, draft_us_ = 0;
    size_t last_kv_need_ = 0;
    std::vector<uint64_t> pos_hits_, pos_tries_;
    uint32_t count_ = 0;
    float temperature_ = 0.f, top_p_ = 1.f, mtp_tau_ = 0.f;
    int top_k_ = 0, depth_ = 0;
    bool done_ = true, ignore_eos_ = false, mtp_active_ = false, dflash_active_ = false;
};

}  // namespace

std::unique_ptr<Engine> make_mlx_qwen4_engine(const std::string& model, const std::string&,
                                              uint32_t context, int slots, const EngineOptions& options) {
    if (slots != 1) throw std::invalid_argument("Qwen4 Metal requires --np 1");
    return std::make_unique<MlxQwen4Engine>(model, context, options);
}

}  // namespace tqllm
