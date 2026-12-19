#include "engine_muse15_mlx.hpp"
#include "muse15_mlx.hpp"
#include "muse15_dflash2.hpp"
#include "sampling_topk.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <memory>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace tqllm {
namespace mx = mlx::core;

namespace {

// Muse-Glimmer-1.5 EOG token id (<|eot|> = 200008, eos = 200001; <|eom|> = 200007 is NOT EOG).
constexpr uint32_t kMuseEos = 200001u;
constexpr uint32_t kMuseEot = 200008u;

class MlxMuse15Engine final : public Engine {
    using Clock = std::chrono::steady_clock;

public:
    MlxMuse15Engine(const std::string& folder, uint32_t context, const std::string& draft_folder,
                     bool exact, int dense_bits)
        : model_(folder, int(context), exact, dense_bits) {
        if (!draft_folder.empty()) {
            drafter_ = std::make_unique<mlx_backend::Muse15DFlash2>(draft_folder, model_);
            drafter_->warm_up();
        }
        model_.warm_up();
    }

    bool has_drafter() const override { return drafter_ != nullptr; }
    bool incremental() const override { return true; }
    void set_ignore_eos(bool value) override { ignore_eos_ = value; }
    void set_first_token_hook(std::function<void()> hook) override { first_token_ = std::move(hook); }
    void set_sampling(float temperature, float top_p, int top_k, uint64_t seed, float) override {
        temperature_ = std::max(temperature, 0.0f);
        top_p_ = std::clamp(top_p, 0.0f, 1.0f);
        if (top_p_ == 0.0f) top_p_ = 1.0f;
        top_k_ = top_k;
        rng_.seed(seed);
    }

    void spec_begin(const std::vector<uint32_t>& prompt, uint32_t count, int depth) override {
        if (prompt.empty() || prompt.size() >= size_t(model_.context())) {
            throw std::invalid_argument("muse15 Metal: prompt empty or exceeds context");
        }
        output_.clear();
        steps_ = drafted_ = accepted_ = 0;
        done_ = false;
        const int max_d = drafter_ ? (drafter_->block_size() - 1) : 0;
        fixed_depth_ = (depth > 0 && max_d > 0) ? std::min(depth, max_d) : max_d;
        count_ = std::min(count, uint32_t(model_.context()) - uint32_t(prompt.size()));

        const auto start = Clock::now();
        model_.reset();
        if (drafter_) drafter_->reset();

        const auto& cap_layers = drafter_ ? drafter_->feature_layers() : empty_layers_;
        constexpr size_t kPrefillChunk = 1024;
        std::optional<mx::array> last_logits;
        const size_t total = prompt.size();
        const int dw = drafter_ ? drafter_->window() : 0;

        for (size_t off = 0; off < total; off += kPrefillChunk) {
            const size_t end = std::min(total, off + kPrefillChunk);
            std::vector<uint32_t> chunk(prompt.begin() + ptrdiff_t(off), prompt.begin() + ptrdiff_t(end));
            const bool need_cap = drafter_ != nullptr && (total - off <= size_t(dw) || total - end < size_t(dw));
            auto [lg, cap] = model_.forward(chunk, false, need_cap ? cap_layers : empty_layers_);
            if (drafter_) {
                if (cap) {
                    drafter_->inject(*cap, int(off));
                } else {
                    drafter_->skip(int(end - off), int(off));
                }
            }
            if (end == total) last_logits = std::move(lg);
        }

        decode_start_ = Clock::now();
        prefill_us_ = uint64_t(std::chrono::duration<double, std::micro>(decode_start_ - start).count());
        done_ = (count_ == 0);
        if (!done_) {
            emit(pick(*last_logits));
            if (first_token_) first_token_();
        }
    }

    bool spec_advance() override {
        if (done_) return false;
        const uint32_t anchor = output_.back();
        const int pos = model_.position();
        const int room = model_.context() - pos;
        if (room <= 0) {
            done_ = true;
            return false;
        }

        if (temperature_ == 0.0f && drafter_ && fixed_depth_ > 0 && room > 1) {
            const int d = std::min(fixed_depth_, room - 1);
            auto draft_arr = drafter_->draft(anchor, pos, d);
            mx::eval(draft_arr);
            std::vector<uint32_t> verify_toks;
            verify_toks.reserve(size_t(d + 1));
            verify_toks.push_back(anchor);
            const uint32_t* dp = draft_arr.data<uint32_t>();
            const uint32_t vocab_lim = uint32_t(model_.vocabulary());
            for (int j = 0; j < d; ++j) {
                if (dp[j] >= vocab_lim) break;
                verify_toks.push_back(dp[j]);
            }
            const int eff_d = int(verify_toks.size()) - 1;
            if (eff_d > 0) {
                auto [logits, cap] = model_.forward(verify_toks, true, drafter_->feature_layers());
                auto preds_arr = mx::astype(mx::argmax(logits, -1), mx::uint32);
                mx::eval(preds_arr);
                const uint32_t* pp = preds_arr.data<uint32_t>();

                int acc = 0;
                while (acc < eff_d && pp[acc] == verify_toks[size_t(acc + 1)]) {
                    ++acc;
                }
                const int keep = acc + 1;
                const int feat_w = int(drafter_->feature_layers().size()) * model_.hidden_size();
                if (cap) {
                    drafter_->inject(mx::slice(*cap, {0, 0}, {keep, feat_w}), pos);
                }
                if (keep < int(verify_toks.size())) {
                    model_.truncate_kv(pos + keep);
                }
                ++steps_;
                drafted_ += uint64_t(eff_d);
                accepted_ += uint64_t(acc);
                for (int j = 0; j < acc; ++j) {
                    emit(verify_toks[size_t(j + 1)]);
                    if (done_) return false;
                }
                emit(pp[acc]);
                return !done_;
            }
        }

        auto [logits, cap] = model_.forward({anchor}, false, drafter_ ? drafter_->feature_layers() : empty_layers_);
        if (drafter_ && cap) {
            drafter_->inject(*cap, pos);
        }
        ++steps_;
        emit(pick(logits));
        return !done_;
    }

    void spec_abort(int slot) override {
        select_slot(slot);
        done_ = true;
        output_.clear();
        model_.reset();
        if (drafter_) drafter_->reset();
    }

    const std::vector<uint32_t>& spec_tokens(int slot) const override {
        if (slot != 0) throw std::invalid_argument("muse15 Metal has one slot");
        return output_;
    }

    std::vector<uint32_t> spec_finish(uint64_t* stats) override {
        done_ = true;
        if (stats) {
            stats[0] = steps_;
            stats[1] = drafted_;
            stats[2] = accepted_;
            stats[3] = uint64_t(std::chrono::duration<double, std::micro>(Clock::now() - decode_start_).count());
            stats[4] = prefill_us_;
        }
        return output_;
    }

    std::vector<uint32_t> generate_spec(const std::vector<uint32_t>& prompt, uint32_t count,
                                        int depth, uint64_t* stats) override {
        spec_begin(prompt, count, depth);
        while (spec_advance()) {}
        return spec_finish(stats);
    }

    void synchronize() override { mx::synchronize(); }
    uint32_t layers() const override { return uint32_t(model_.layer_count()); }
    uint32_t hidden() const override { return uint32_t(model_.hidden_size()); }
    uint32_t vocab() const override { return uint32_t(model_.vocabulary()); }
    uint32_t eos() const override { return kMuseEot; }
    uint32_t context() const override { return uint32_t(model_.context()); }

private:
    uint32_t pick(const mx::array& logits) {
        if (temperature_ == 0.0f) return mx::argmax(logits, -1).item<uint32_t>();
        const int k = top_k_ > 0 ? std::min(top_k_, model_.vocabulary()) : 64;
        return mlx_backend::sample_rows(logits, temperature_, k, top_p_, rng_()).item<uint32_t>();
    }

    void emit(uint32_t token) {
        output_.push_back(token);
        const bool is_eog = (token == kMuseEos || token == kMuseEot);
        done_ = output_.size() >= count_ || (!ignore_eos_ && is_eog);
    }

    mlx_backend::MuseGlimmer15 model_;
    std::unique_ptr<mlx_backend::Muse15DFlash2> drafter_;
    std::vector<int> empty_layers_;
    std::vector<uint32_t> output_;
    std::function<void()> first_token_;
    std::mt19937_64 rng_{0};
    Clock::time_point decode_start_;
    uint64_t steps_ = 0, prefill_us_ = 0, drafted_ = 0, accepted_ = 0;
    int fixed_depth_ = 0;
    uint32_t count_ = 0;
    float temperature_ = 0.0f, top_p_ = 1.0f;
    int top_k_ = 0;
    bool done_ = true, ignore_eos_ = false;
};

}  // namespace

std::unique_ptr<Engine> make_mlx_muse15_engine(const std::string& model, const std::string&,
                                               uint32_t context, int slots, const EngineOptions& options) {
    if (slots != 1) throw std::invalid_argument("muse15 Metal requires --np 1");
    const auto& md = options.draft_model;
    if (!md.empty() && !mlx_backend::Muse15DFlash2::is_drafter_folder(md)) {
        throw std::invalid_argument("muse15 Metal drafter must be a DFlash2DraftModel folder: " + md);
    }
    return std::make_unique<MlxMuse15Engine>(model, context, md, options.exact, options.dense_bits);
}

}  // namespace tqllm
