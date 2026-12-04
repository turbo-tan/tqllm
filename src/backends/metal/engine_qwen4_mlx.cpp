#include "engine_qwen4_mlx.hpp"
#include "qwen4.hpp"
#include "sampling_topk.hpp"
#include "wired_limit.hpp"
#include "debug.hpp"
#include "tqllm/options.hpp"
#include <mlx/mlx.h>
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <functional>
#include <random>
#include <stdexcept>
#include <vector>

namespace tqllm {
namespace mx = mlx::core;
namespace {

class MlxQwen4Engine final : public Engine {
    using Clock = std::chrono::steady_clock;
public:
    MlxQwen4Engine(const std::string& model, uint32_t context, const EngineOptions& options)
        : model_(model, int(context)) {
        model_.set_exact(options.exact);
        model_.qsa_from(options.qsa_from);
        if (!options.draft_model.empty()) model_.load_mtp(options.draft_model);
        const char* env_dv = std::getenv("TQFN_DRAFT_VOCAB");
        const std::string dv = !options.draft_vocab.empty() ? options.draft_vocab : (env_dv ? env_dv : "");
        if (!dv.empty() && model_.has_mtp()) model_.load_draft_vocab(dv);
        mx::clear_cache();
        mx::set_cache_limit(size_t(512) << 20);
        std::fprintf(stderr, "qwen4 MLX: memory active=%.2f GB cache=%.2f GB attn_layers=%d mtp=%s draft_vocab=%s\n",
                     mx::get_active_memory() / 1e9, mx::get_cache_memory() / 1e9, model_.attention_layers(),
                     model_.has_mtp() ? "on" : "off", model_.has_draft_vocab() ? "on" : "off");
    }
    bool incremental() const override { return true; }
    bool has_drafter() const override { return model_.has_mtp(); }
    bool native_mtp() const override { return model_.has_mtp(); }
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
            drafts_.clear();
            output_.clear();
            model_.reset();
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
            drafts_.clear();
            output_.clear();
            model_.reset();
            model_.release_kv();
            throw;
        }
    }
    void spec_abort(int slot) override {
        select_slot(slot);
        done_ = true;
        mtp_active_ = false;
        drafts_.clear();
        output_.clear();
        model_.settle();
        model_.reset();
        model_.release_kv();
    }
    const std::vector<uint32_t>& spec_tokens(int slot) const override {
        if (slot != 0) throw std::invalid_argument("Qwen4 Metal has one slot");
        return output_;
    }
    std::vector<uint32_t> spec_finish(uint64_t* stats) override {
        done_ = true;
        model_.settle();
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
        steps_ = drafted_ = accepted_ = 0;
        verify_us_ = draft_us_ = 0;
        pos_hits_.assign(16, 0);
        pos_tries_.assign(16, 0);
        done_ = false;
        int eff_depth = depth;
        if (const auto* env_d = tqllm::debug_value("mtp_depth")) eff_depth = std::atoi(env_d->c_str());
        else if (eff_depth == 4) eff_depth = 1;  // Apple Silicon M5 optimal single-MTP depth (120 tok/s vs 86 at 4)
        mtp_tau_ = 0.f;
        if (const auto* env_t = tqllm::debug_value("mtp_tau")) mtp_tau_ = std::max(0.f, float(std::atof(env_t->c_str())));
        mtp_active_ = model_.has_mtp() && eff_depth > 0;
        depth_ = mtp_active_ ? std::clamp(eff_depth, 1, 16) : 0;
        count_ = std::min(count, uint32_t(model_.context()) - uint32_t(prompt.size()));
        model_.reset();
        if (prompt.size() > 8192) model_.release_kv();
        model_.reserve_kv(int(prompt.size() + count_ + 32));
        const auto t0 = Clock::now();
        const size_t kChunk = prompt.size() <= 16384 ? 2048 : 1024;
        mx::set_cache_limit(prompt.size() > 8192 ? (size_t(512) << 20) : (size_t(1024) << 20));
        mx::array logits(0.0f);
        std::optional<mx::array> prev_h;
        for (size_t at = 0; at < prompt.size(); at += kChunk) {
            const size_t take = std::min(kChunk, prompt.size() - at);
            logits = model_.forward(std::span<const uint32_t>(prompt).subspan(at, take));
            if (mtp_active_) {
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
        }
        decode_start_ = Clock::now();
        prefill_us_ = uint64_t(std::chrono::duration<double, std::micro>(decode_start_ - t0).count());
        mx::set_cache_limit(size_t(512) << 20);
        mx::clear_cache();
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
            if (mtp_active_ && !done_ && prev_h) {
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

    mlx_backend::Qwen4 model_;
    std::vector<uint32_t> output_, drafts_;
    std::function<void()> first_token_;
    std::mt19937_64 rng_{0};
    Clock::time_point decode_start_;
    uint64_t steps_ = 0, drafted_ = 0, accepted_ = 0, prefill_us_ = 0, verify_us_ = 0, draft_us_ = 0;
    std::vector<uint64_t> pos_hits_, pos_tries_;
    uint32_t count_ = 0;
    float temperature_ = 0.f, top_p_ = 1.f, mtp_tau_ = 0.f;
    int top_k_ = 0, depth_ = 0;
    bool done_ = true, ignore_eos_ = false, mtp_active_ = false;
};

}  // namespace

std::unique_ptr<Engine> make_mlx_qwen4_engine(const std::string& model, const std::string&,
                                              uint32_t context, int slots, const EngineOptions& options) {
    if (slots != 1) throw std::invalid_argument("Qwen4 Metal requires --np 1");
    return std::make_unique<MlxQwen4Engine>(model, context, options);
}

}  // namespace tqllm
