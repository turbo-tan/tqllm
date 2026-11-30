#include "engine_vulkan.hpp"
#include "vk_device.hpp"
#include "vk_layout.hpp"
#include "cpu_moe.hpp"
#include "dequant.hpp"
#include "gguf_mapped.hpp"
#include "hot_experts.hpp"
#include "debug.hpp"
#include "../../models/inkling2/loop/inkling2_gguf.hpp"
#include "inkling_situ.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <numeric>
#include <span>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define TQ_INKLING_AVX2 1
#if defined(__GLIBC_PREREQ)
#if __GLIBC_PREREQ(2, 35)
#define TQ_INKLING_LIBMVEC 1
extern "C" __m256 _ZGVdN8v_tanhf(__m256);
extern "C" __m256 _ZGVdN8v_expf(__m256);
#endif
#endif
#endif

namespace tqllm {
namespace {

using Floats = std::vector<float>;
using Clock = std::chrono::steady_clock;
using vk::Buffer;
using vk::Graph;
constexpr uint32_t batch_width = 4;
constexpr uint32_t head_width = 128, relative_width = 16;
constexpr uint32_t attention_record = 2 * head_width + relative_width + 1;


float sigmoid(float value) { return 1.f / (1.f + std::exp(-value)); }

Floats rms(std::span<const float> input, std::span<const float> weight, float eps) {
    const float ss = std::inner_product(input.begin(), input.end(), input.begin(), 0.f);
    const float scale = 1.f / std::sqrt(ss / float(input.size()) + eps);
    Floats output(input.size());
    for (size_t i = 0; i < input.size(); ++i)
        output[i] = input[i] * scale * (weight.empty() ? 1.f : weight[i]);
    return output;
}

#ifdef TQ_INKLING_AVX2
__attribute__((target("avx2,fma"))) void multiply_avx2(std::span<const float> weights, std::span<const float> input,
                                                      Floats & out) {
    const size_t cols = input.size();
    for (size_t row = 0; row < out.size(); ++row) {
        const auto * w = weights.data() + row * cols;
        __m256 sum0 = _mm256_setzero_ps(), sum1 = sum0, sum2 = sum0, sum3 = sum0;
        size_t i = 0;
        for (; i + 32 <= cols; i += 32) {
            sum0 = _mm256_fmadd_ps(_mm256_loadu_ps(input.data() + i), _mm256_loadu_ps(w + i), sum0);
            sum1 = _mm256_fmadd_ps(_mm256_loadu_ps(input.data() + i + 8), _mm256_loadu_ps(w + i + 8), sum1);
            sum2 = _mm256_fmadd_ps(_mm256_loadu_ps(input.data() + i + 16), _mm256_loadu_ps(w + i + 16), sum2);
            sum3 = _mm256_fmadd_ps(_mm256_loadu_ps(input.data() + i + 24), _mm256_loadu_ps(w + i + 24), sum3);
        }
        const auto sums = _mm256_add_ps(_mm256_add_ps(sum0, sum1), _mm256_add_ps(sum2, sum3));
        alignas(32) float lanes[8];
        _mm256_store_ps(lanes, sums);
        float result = std::accumulate(lanes, lanes + 8, 0.f);
        for (; i < cols; ++i) result += input[i] * w[i];
        out[row] = result;
    }
}

__attribute__((target("avx2,fma"))) void multiply_four_avx2(std::span<const float> weights,
        const std::array<Floats, batch_width> & input, std::array<Floats, batch_width> & out) {
    const size_t cols = input[0].size();
    for (size_t row = 0; row < out[0].size(); ++row) {
        const auto * w = weights.data() + row * cols;
        for (size_t pair = 0; pair < batch_width; pair += 2) {
            __m256 sums[2][4];
            for (auto & item : sums) for (auto & sum : item) sum = _mm256_setzero_ps();
            size_t i = 0;
            for (; i + 32 <= cols; i += 32) {
                for (size_t part = 0; part < 4; ++part) {
                    const size_t offset = i + 8 * part;
                    const auto weight = _mm256_loadu_ps(w + offset);
                    for (size_t t = 0; t < 2; ++t)
                        sums[t][part] = _mm256_fmadd_ps(_mm256_loadu_ps(input[pair + t].data() + offset), weight, sums[t][part]);
                }
            }
            for (size_t t = 0; t < 2; ++t) {
                const auto & accum = sums[t];
                const auto sum = _mm256_add_ps(_mm256_add_ps(accum[0], accum[1]), _mm256_add_ps(accum[2], accum[3]));
                alignas(32) float lanes[8];
                _mm256_store_ps(lanes, sum);
                float result = std::accumulate(lanes, lanes + 8, 0.f);
                for (size_t j = i; j < cols; ++j) result += input[pair + t][j] * w[j];
                out[pair + t][row] = result;
            }
        }
    }
}
#endif

#ifdef TQ_INKLING_LIBMVEC
bool use_simd_activation() {
    static const bool enabled = __builtin_cpu_supports("avx2");
    return enabled;
}

__attribute__((target("avx2"))) void control_simd(Floats & value, const Floats & message,
                                                const Floats & gain, const Floats & forget) {
    for (size_t i = 0; i < value.size(); i += 8) {
        const auto g = _ZGVdN8v_tanhf(_mm256_loadu_ps(gain.data() + i));
        const auto f = _ZGVdN8v_tanhf(_mm256_loadu_ps(forget.data() + i));
        const auto v = _mm256_loadu_ps(value.data() + i);
        const auto m = _mm256_loadu_ps(message.data() + i);
        _mm256_storeu_ps(value.data() + i, _mm256_add_ps(_mm256_sub_ps(v, _mm256_mul_ps(f, v)), _mm256_mul_ps(g, m)));
    }
}

#endif



Floats multiply(std::span<const float> weights, std::span<const float> input) {
    Floats out(weights.size() / input.size());
#ifdef TQ_INKLING_AVX2
    static const bool avx2 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    if (avx2) {
        multiply_avx2(weights, input, out);
        return out;
    }
#endif
    for (size_t i = 0; i < out.size(); ++i)
        out[i] = std::inner_product(input.begin(), input.end(), weights.begin() + i * input.size(), 0.f);
    return out;
}

std::array<Floats, batch_width> multiply_four(std::span<const float> weights,
        const std::array<Floats, batch_width> & input) {
    std::array<Floats, batch_width> out;
#ifdef TQ_INKLING_AVX2
    static const bool avx2 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    if (avx2) {
        for (auto & result : out) result.resize(weights.size() / input[0].size());
        multiply_four_avx2(weights, input, out);
        return out;
    }
#endif
    for (size_t t = 0; t < batch_width; ++t) out[t] = multiply(weights, input[t]);
    return out;
}

Floats mix_normalized(const std::vector<Floats> & blocks, const Floats & normalized, std::span<const float> query) {
    const auto state = [&](size_t i) -> const Floats & { return i < blocks.size() ? blocks[i] : normalized; };
    const size_t count = blocks.size() + 1;
    Floats scores;
    scores.reserve(count);
    const float inv = 1.f / std::sqrt(float(query.size()));
    for (size_t j = 0; j < count; ++j)
        scores.push_back(std::inner_product(query.begin(), query.end(), state(j).begin(), 0.f) * inv);
    const float max = *std::max_element(scores.begin(), scores.end());
    float total = 0;
    for (float & score : scores) { score = std::exp(score - max); total += score; }
    Floats out(query.size(), 0);
    for (size_t j = 0; j < count; ++j) {
        const float weight = scores[j] / total;
        const auto & row = state(j);
        for (size_t i = 0; i < out.size(); ++i) out[i] += row[i] * weight;
    }
    return out;
}

Floats mix(const std::vector<Floats> & blocks, std::span<const float> partial, std::span<const float> query) {
    return mix_normalized(blocks, rms(partial, {}, 1e-6f), query);
}

void convolve(Floats & input, const Floats & weight, Floats & state, const Floats & dynamic = {}) {
    const float scale = dynamic.empty() ? 1.f / std::sqrt(5.f) : 1.f / 3.f;
    for (size_t i = 0; i < input.size(); ++i) {
        float * history = state.data() + 3 * i;
        const float current = input[i];
        const float samples[4] = {history[0], history[1], history[2], current};
        float sum = 0.f;
        for (size_t tap = 0; tap < 4; ++tap)
            sum += samples[tap] * (dynamic.empty() ? weight[i * 4 + tap]
                : weight[(3 - tap) * input.size() + i] + dynamic[(i / head_width) * 4 + 3 - tap]);
        input[i] = (current + sum) * scale;
        history[0] = samples[1]; history[1] = samples[2]; history[2] = samples[3];
    }
}

struct Projection {
    Buffer weight;
    uint32_t cols = 0, rows = 0, type = 0, scale_word = 0;
};
struct Expert {
    uint32_t type = 0;
    std::vector<const uint8_t *> data;
    Floats scales;
};
struct Controller { Floats down, gain, forget; };
struct Weights {
    bool full = false;
    Projection q, k, v, rel, gate, sink, out;
    Floats attn_q, ffn_q, q_norm, k_norm, v_norm, ffn_norm, rel_weights;
    Floats k_conv, v_conv, attn_conv, ffn_conv, k_dynamic, v_dynamic;
    Floats router, router_bias, messages;
    uint32_t extent = 0;
    std::array<Controller, 4> control;
    std::array<Expert, 3> experts;
    Buffer relative, kv_conv;
    std::unique_ptr<Graph> project;
    HotExperts hot;
    Buffer gpu_gate_up, gpu_down;
    size_t gate_bytes = 0, down_bytes = 0;
    std::unique_ptr<Graph> gate_up_graph, down_graph, batch_experts;
};
struct Visit {
    Buffer keys, values, kv_history;
    std::array<Floats, 4> conv;
    std::array<Floats, batch_width - 1> attn_checkpoint, ffn_checkpoint;
    std::unique_ptr<Graph> attention, batch_attention;
};

struct BatchIo {
    std::array<Buffer, 3> input;
    std::array<Buffer, 6> projected;
    Buffer dynamic, packed, attention, residual;
    Buffer hits, activation, activation_scale, hidden_inputs, hidden_scales, gate, down;
    Buffer head_input, logits, best_vals, best_ids, best;
    std::unique_ptr<Graph> head;
    std::array<std::unique_ptr<Graph>, batch_width - 1> restore;
};

class VulkanInkling final : public Engine {
public:
    VulkanInkling(const std::string & path, uint32_t context)
        : map_(path), weights_(map_.file()), context_(context), pool_(6) {
        inkling2_gguf_adapt(weights_, InklingExpertLayout::gguf_rows);
        hidden_ = dim("embedding_length"); layers_ = dim("block_count");
        first_ = dim("loop.core_start"); end_ = dim("loop.core_end"); passes_ = dim("loop.num_passes");
        block_ = dim("attn_res.block_size"); heads_ = dim("attention.head_count"); kv_heads_ = dim("attention.head_count_kv");
        window_ = dim("attention.sliding_window"); vocab_ = dim("output_vocab_size");
        n_experts_ = dim("expert_count"); n_used_ = dim("expert_used_count"); ff_ = dim("expert_feed_forward_length");
        eps_ = attr("attention.layer_norm_rms_epsilon"); router_scale_ = attr("expert_weights_scale");
        gate_cap_ = attr("expert_gate_softcap"); up_cap_ = attr("expert_up_softcap");
        qclip_ = attr("attention.qk_clip"); rclip_ = attr("attention.relative_clip");
        log_floor_ = attr("attention.log_scale_floor"); log_alpha_ = attr("attention.log_scale_alpha");
        eos_ = uint32_t(weights_.num("tokenizer.ggml.eos_token_id"));
        if (!context_ || !block_ || !passes_ || !kv_heads_ || !n_used_ || !vocab_ || !window_ || first_ >= end_ || end_ > layers_ || first_ % block_ || end_ % block_
            || heads_ % kv_heads_ || n_used_ > n_experts_ || n_used_ > 8 || hidden_ != 2304 || ff_ != 1152
            || heads_ != 24 || kv_heads_ != 8 || dim("attention.key_length") != head_width
            || dim("attention.relative_length") != relative_width || dim("shortconv.l_cache") != 4)
            throw std::invalid_argument("unsupported Inkling Vulkan model dimensions");
        const size_t visits = layers_ + (passes_ - 1) * (end_ - first_);
        const auto k_cols = kv_heads_ * head_width, q_cols = heads_ * head_width;
        for (Buffer & input : inputs_) input = dev_.host_buffer(hidden_ * sizeof(float));
        const uint32_t sizes[] = {q_cols, k_cols, k_cols, heads_ * relative_width, q_cols, heads_};
        for (size_t i = 0; i < projected_.size(); ++i) {
            const size_t bytes = sizes[i] * sizeof(float);
            projected_[i] = gpu_kv_ ? dev_.device_buffer(bytes) : dev_.host_buffer(bytes);
        }
        const size_t attn_bytes = heads_ * attention_record * sizeof(float);
        attn_input_ = gpu_kv_ ? dev_.device_buffer(attn_bytes) : dev_.host_buffer(attn_bytes);
        if (gpu_kv_) dynamic_kv_ = dev_.host_buffer(2 * kv_heads_ * 4 * sizeof(float));
        attn_output_ = dev_.device_buffer(q_cols * sizeof(float));
        residual_ = dev_.host_buffer(hidden_ * sizeof(float));
        if (batched_prefill_) {
            for (auto & input : batch_.input) input = dev_.host_buffer(batch_width * hidden_ * sizeof(float));
            for (size_t i = 0; i < batch_.projected.size(); ++i)
                batch_.projected[i] = dev_.device_buffer(batch_width * sizes[i] * sizeof(float));
            batch_.dynamic = dev_.host_buffer(batch_width * 2 * kv_heads_ * 4 * sizeof(float));
            batch_.packed = dev_.device_buffer(batch_width * attn_bytes);
            batch_.attention = dev_.device_buffer(batch_width * q_cols * sizeof(float));
            batch_.residual = dev_.host_buffer(batch_width * hidden_ * sizeof(float));
        }
        step_ = dev_.host_buffer(2 * sizeof(uint32_t));
        logits_ = dev_.device_buffer(vocab_ * sizeof(float));
        best_ = dev_.host_buffer(sizeof(uint32_t));
        const uint32_t parts = (vocab_ + 255) / 256;
        best_vals_ = dev_.device_buffer(parts * sizeof(float));
        best_ids_ = dev_.device_buffer(parts * sizeof(uint32_t));
        const auto & embed = tensor("token_embd.weight");
        if (embed.built() || embed.ne.size() != 2 || embed.ne[0] != hidden_) throw std::invalid_argument("invalid Inkling embedding tensor");
        embedding_ = map_.view(embed);
        embedding_type_ = embed.type;
        embedding_row_ = gguf_tensor_bytes(embedding_type_, {hidden_}, "token_embd.weight");
        if (embedding_.size / embedding_row_ < vocab_) throw std::invalid_argument("invalid Inkling embedding size");
        embedding_norm_ = load("token_embd_norm.weight");
        output_ = gpu_projection("output.weight", hidden_, vocab_);
        output_norm_ = load("output_norm.weight");
        output_query_ = load("output_res_q.weight");
        const auto flags = weights_.str("inkling2-loop.attention.full_layers");
        const auto messages_q = load("loop_msg_q.weight"), messages_kv = load("loop_msg_kv_q.weight");
        layers_data_.resize(layers_);
        visits_data_.resize(visits);
        for (uint32_t l = 0; l < layers_; ++l) {
            load_layer(l, flags.at(l) == '1', messages_q, messages_kv);
            const uint32_t n = l >= first_ && l < end_ ? passes_ : 1;
            for (uint32_t p = 0; p < n; ++p) prepare_visit(l, p);
        }
        plan_resident();
        head_ = std::make_unique<Graph>(dev_);
        project(*head_, output_, inputs_[0], logits_);
        const uint32_t reduction[3] = {vocab_, 256, 0}, finish[3] = {parts, 256, 1};
        head_->dispatch(dev_.pipeline("argmax"), {logits_, best_vals_, best_ids_, best_}, reduction, sizeof(reduction), parts);
        head_->dispatch(dev_.pipeline("argmax"), {logits_, best_vals_, best_ids_, best_}, finish, sizeof(finish), 1);
        head_->finish();
        if (batched_prefill_) prepare_verifier(parts);
        note = adaptive_residency_ ? "Inkling Vulkan with prompt-ranked residency"
            : "Inkling Vulkan with " + std::to_string(slots_per_layer_) + " resident slots per expert layer";
    }

    uint32_t step(uint32_t token, uint32_t pos, bool sample, float * capture) override {
        if (token >= vocab_ || pos >= context_) throw std::invalid_argument("Inkling Vulkan token/context out of range");
        if (verify_pos_) throw std::logic_error("commit the Inkling verify batch first");
        if (pos == 0) reset();
        if (pos != position_) throw std::invalid_argument("Inkling Vulkan positions must be consecutive");
        if (sample) prime_decode(pos);
        static_cast<uint32_t *>(step_.mapped)[1] = pos;
        Floats value(hidden_);
        dequantize_host(embedding_type_, embedding_.data + token * embedding_row_, value.data(), hidden_);
        value = rms(value, embedding_norm_, eps_);
        std::vector<Floats> blocks;
        uint32_t visit_index = 0;
        auto run = [&](uint32_t l, uint32_t pass, const std::vector<Floats> * messages) {
            value = visit(l, pass, value, blocks, messages, pos);
            if (capture) std::copy(value.begin(), value.end(), capture + visit_index * hidden_);
            ++visit_index;
        };
        for (uint32_t l = 0; l < first_; ++l) run(l, 0, nullptr);
        const auto prefix = value;
        const auto prefix_blocks = blocks;
        for (uint32_t pass = 0; pass < passes_; ++pass) {
            std::vector<Floats> bank;
            Floats previous;
            if (pass) {
                previous = rms(value, {}, 1e-6f);
                bank.assign(blocks.begin() + prefix_blocks.size() + 1, blocks.end());
                value = prefix;
                blocks = prefix_blocks;
            }
            for (uint32_t l = first_; l < end_; ++l) {
                std::vector<Floats> messages;
                if (pass)
                    for (uint32_t j = 0; j < 4; ++j)
                        messages.push_back(mix_normalized(bank, previous, std::span(layers_data_[l].messages).subspan(j * hidden_, hidden_)));
                run(l, pass, pass ? &messages : nullptr);
            }
        }
        for (uint32_t l = end_; l < layers_; ++l) run(l, 0, nullptr);
        ++position_;
        if (!sample && !capture) return 0;
        const auto final = rms(mix(blocks, value, output_query_), output_norm_, eps_);
        if (capture) std::copy(final.begin(), final.end(), capture + visit_index * hidden_);
        if (!sample) return 0;
        std::memcpy(inputs_[0].mapped, final.data(), hidden_ * sizeof(float));
        auto timestamp = profiling_ ? Clock::now() : Clock::time_point{};
        head_->run();
        accumulate_ms(timestamp, dense_ms_);
        return *static_cast<const uint32_t *>(best_.mapped);
    }

    void verify(const uint32_t * tokens, int n, uint32_t pos, uint32_t * next) override {
        if (!batched_prefill_ || n != int(batch_width) || pos == 0 || size_t(pos) + batch_width > context_)
            throw std::invalid_argument("Inkling Vulkan verify requires four in-context tokens after prefill");
        if (verify_pos_ || pos != position_) throw std::logic_error("invalid Inkling verify position");
        prime_decode(pos);
        prefill_four(std::span<const uint32_t, batch_width>(tokens, batch_width), pos, next);
        verify_pos_ = pos;
    }
    void commit(int kept) override {
        if (!verify_pos_ || kept < 1 || kept > int(batch_width)) throw std::logic_error("invalid Inkling verify commit");
        if (kept < int(batch_width)) {
            const size_t index = size_t(kept - 1);
            batch_.restore[index]->run();
            for (auto & state : visits_data_) {
                state.conv[2] = state.attn_checkpoint[index];
                state.conv[3] = state.ffn_checkpoint[index];
            }
            position_ = verify_pos_ + uint32_t(kept);
        }
        verify_pos_ = 0;
    }

    bool prefill_state(const std::vector<uint32_t> & tokens, uint32_t pos) override {
        if (verify_pos_) throw std::logic_error("commit the Inkling verify batch first");
        if (size_t(pos) + tokens.size() > context_) throw std::out_of_range("Inkling Vulkan prefill beyond context");
        size_t i = 0;
        if (batched_prefill_) {
            for (; i + batch_width <= tokens.size(); i += batch_width) {
                prefill_four(std::span<const uint32_t, batch_width>(tokens.data() + i, batch_width), pos);
                pos += batch_width;
            }
        }
        for (; i < tokens.size(); ++i) step(tokens[i], pos++, false, nullptr);
        return true;
    }
    bool incremental() const override { return true; }
    void set_ignore_eos(bool on) override { ignore_eos_ = on; }
    void spec_begin(const std::vector<uint32_t> & prompt, uint32_t count, int) override {
        if (prompt.empty() || !count || prompt.size() + count > context_) throw std::invalid_argument("Inkling Vulkan prompt/context");
        const auto t0 = std::chrono::steady_clock::now();
        generated_.clear();
        if (prompt.size() > 1) prefill_state({prompt.begin(), prompt.end() - 1}, 0);
        limit_ = count;
        history_.assign(prompt.begin(), prompt.end());
        rounds_ = accepted_ = 0;
        generated_.push_back(step(prompt.back(), uint32_t(prompt.size() - 1), true, nullptr));
        decode_start_ = std::chrono::steady_clock::now();
        prefill_us_ = std::chrono::duration_cast<std::chrono::microseconds>(decode_start_ - t0).count();
    }
    // greedy decode with prompt lookup: when the last 4-8 tokens occurred before (prompt or answer), the 3 tokens that
    // followed them are verified with the last one in one four-token batch and the matching prefix is kept, so the text
    // is the one-token decode's (RX 580, 5 gate prompts: 14.6 -> 19.4 tok/s)
    bool spec_advance() override {
        if (generated_.empty() || generated_.size() >= limit_ || (!ignore_eos_ && generated_.back() == eos_)) return false;
        history_.push_back(generated_.back());
        const auto c = limit_ - generated_.size() >= batch_width && size_t(position_) + batch_width <= context_ ? lookup(history_) : std::vector<uint32_t>{};
        if (c.empty()) {
            generated_.push_back(step(generated_.back(), position_, true, nullptr));
            return generated_.size() < limit_;
        }
        uint32_t next[batch_width];
        verify(c.data(), int(batch_width), position_, next);
        ++rounds_;
        int keep = 0;
        for (uint32_t j = 0; j < batch_width; ++j) {
            if (j) history_.push_back(c[j]);
            generated_.push_back(next[j]);
            ++keep;
            if (!ignore_eos_ && next[j] == eos_) break;
            if (j + 1 == batch_width || next[j] != c[j + 1]) break;
            ++accepted_;
        }
        commit(keep);
        return generated_.size() < limit_ && (ignore_eos_ || generated_.back() != eos_);
    }
    // the most recent earlier occurrence of the longest suffix of 8 down to 4 tokens (last 1024 tokens): the last token and
    // the 3 that followed that occurrence, or nothing
    static std::vector<uint32_t> lookup(const std::vector<uint32_t> & h) {
        const size_t n = h.size();
        if (n < 7) return {};
        const size_t first = n > 1024 ? n - 1024 : 0;
        for (size_t length = std::min<size_t>(8, n); length >= 4; --length)
            for (size_t end = n - 3; end >= first + length; --end)
                if (std::equal(h.end() - std::ptrdiff_t(length), h.end(), h.begin() + std::ptrdiff_t(end - length)))
                    return {h.back(), h[end], h[end + 1], h[end + 2]};
        return {};
    }
    const std::vector<uint32_t> & spec_tokens(int) const override { return generated_; }
    std::vector<uint32_t> spec_finish(uint64_t * stats) override {
        if (stats) {
            stats[0] = generated_.size(); stats[1] = 3 * rounds_; stats[2] = accepted_;
            stats[3] = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - decode_start_).count();
            stats[4] = prefill_us_;
        }
        return std::move(generated_);
    }
    void synchronize() override {
        if (profiling_ && verify_count_) {
            const double n = verify_count_;
            std::fprintf(stderr, "Inkling verify stages ms/round: CPU %.2f, attention %.2f, experts %.2f, head %.2f\n",
                         verify_cpu_ms_ / n, verify_attention_ms_ / n, verify_expert_ms_ / n, verify_head_ms_ / n);
            return;
        }
        if (profiling_ && position_ > profile_from_ && selections_ > profile_selections_) {
            const uint32_t count = position_ - profile_from_;
            const double hit = 100.0 * (resident_hits_ - profile_hits_) / (selections_ - profile_selections_);
            std::fprintf(stderr, "Inkling decode stages ms/token: dense GPU %.2f, experts %.2f, other CPU %.2f, hot hit %.1f%%\n",
                         dense_ms_ / count, experts_ms_ / count, other_ms_ / count, hit);
        }
    }
    Floats last_logits() {
        Floats values(vocab_);
        dev_.download(logits_, 0, values.data(), values.size() * sizeof(float));
        return values;
    }
    uint32_t layers() const override { return uint32_t(visits_data_.size() + 1); }
    uint32_t hidden() const override { return hidden_; }
    uint32_t vocab() const override { return vocab_; }
    uint32_t eos() const override { return eos_; }
    uint32_t context() const override { return context_; }
    std::string kernels() const override { return "inkling2-vulkan(" + dev_.name() + ")"; }

private:
    vk::Device dev_;
    MappedGguf map_;
    GgufFile weights_;
    uint32_t context_, hidden_ = 0, layers_ = 0, first_ = 0, end_ = 0, passes_ = 0, block_ = 0;
    uint32_t heads_ = 0, kv_heads_ = 0, window_ = 0, vocab_ = 0, eos_ = 0, n_experts_ = 0, n_used_ = 0, ff_ = 0;
    float eps_, router_scale_, gate_cap_, up_cap_, qclip_, rclip_, log_floor_, log_alpha_;
    cpu::SpinPool pool_;
    std::vector<Weights> layers_data_;
    std::vector<Visit> visits_data_;
    std::array<Buffer, 3> inputs_;
    std::array<Buffer, 6> projected_;
    BatchIo batch_;
    Buffer dynamic_kv_, attn_input_, attn_output_, residual_, step_, logits_, best_, best_vals_, best_ids_;
    Projection output_;
    Buffer hits_, activation_, activation_scale_, hidden_inputs_, hidden_scales_, gate_up_, down_;
    uint32_t slots_per_layer_ = 0;
    uint64_t resident_hits_ = 0, selections_ = 0;
    bool residency_primed_ = false;
    bool residency_allocated_ = false;
    size_t resident_budget_ = 0;
    const uint32_t activation_block_ = debug_on("inkling_activation_32") ? 32 : 256;
    const bool mixed_blocks_ = true;  // Q8_0 expert layers on 32-value activation blocks, NVFP4 on 256
    uint32_t expert_block(const Weights & layer) const {
        if (mixed_blocks_ && layer.experts[0].type == GGML_Q8_0) return activation_block_ == 32 ? 256 : 32;
        return activation_block_;
    }
    const bool gpu_wide_down_ = debug_on("inkling_wide_down");
    const bool q8_fma_dot_ = debug_on("inkling_q8_fma_dot");
    const bool batch_cpu_control_ = debug_on("inkling_batch_cpu_control");
    const bool split_cold_rows_ = true;
    const bool adaptive_residency_ = true;
    const bool gpu_fma_dot_ = true;
    const bool gpu_kv_ = true;
    const bool batched_prefill_ = gpu_kv_;
    // resident experts activate on the card: situ:: and the shader take the same IEEE steps (tests/vulkan_ops.cpp)
    const bool gpu_activate_ = true;
    const bool profiling_ = debug_on("profile");
    uint32_t profile_from_ = 0, verify_pos_ = 0;
    uint64_t profile_hits_ = 0, profile_selections_ = 0;
    double dense_ms_ = 0, experts_ms_ = 0, other_ms_ = 0;
    uint32_t verify_count_ = 0;
    double verify_cpu_ms_ = 0, verify_attention_ms_ = 0, verify_expert_ms_ = 0, verify_head_ms_ = 0;
    void prime_decode(uint32_t pos) {
        if (!residency_primed_ && pos > 0) {
            if (adaptive_residency_ && !residency_allocated_) allocate_ranked_slots();
            for (auto & l : layers_data_) replan(l);
            residency_primed_ = true;
            profile_from_ = pos;
            profile_hits_ = resident_hits_;
            profile_selections_ = selections_;
            dense_ms_ = experts_ms_ = other_ms_ = 0;
        }
    }

    void prepare_verifier(uint32_t parts) {
        batch_.head_input = dev_.host_buffer(batch_width * hidden_ * sizeof(float));
        batch_.logits = dev_.device_buffer(batch_width * vocab_ * sizeof(float));
        batch_.best_vals = dev_.device_buffer(batch_width * parts * sizeof(float));
        batch_.best_ids = dev_.device_buffer(batch_width * parts * sizeof(uint32_t));
        batch_.best = dev_.host_buffer(batch_width * sizeof(uint32_t));
        batch_.head = std::make_unique<Graph>(dev_);
        project(*batch_.head, output_, batch_.head_input, batch_.logits, true);
        const uint32_t stage0[] = {vocab_, 256, 0}, stage1[] = {parts, 256, 1};
        const std::vector<vk::Arg> args{batch_.logits, batch_.best_vals, batch_.best_ids, batch_.best};
        batch_.head->dispatch(dev_.pipeline("argmax"), args, stage0, sizeof(stage0), parts, batch_width);
        batch_.head->dispatch(dev_.pipeline("argmax"), args, stage1, sizeof(stage1), 1, batch_width);
        batch_.head->finish();
        const size_t bytes = size_t(6) * kv_heads_ * head_width * sizeof(float);
        for (size_t i = 0; i < batch_.restore.size(); ++i) {
            auto graph = std::make_unique<Graph>(dev_);
            for (auto & visit : visits_data_) {
                graph->copy(visit.kv_history, (i + 1) * bytes, visit.kv_history, 0, bytes);
                graph->parallel();
            }
            graph->barrier();
            graph->finish();
            batch_.restore[i] = std::move(graph);
        }
    }

    void accumulate_ms(Clock::time_point & since, double & value) {
        if (!profiling_ || since == Clock::time_point{}) return;
        const auto end = Clock::now();
        value += std::chrono::duration<double, std::milli>(end - since).count();
        since = end;
    }
    std::unique_ptr<Graph> head_;
    GgufBytes embedding_;
    uint32_t embedding_type_;
    size_t embedding_row_;
    Floats embedding_norm_, output_norm_, output_query_;
    uint32_t position_ = 0, limit_ = 0;
    bool ignore_eos_ = false;
    std::vector<uint32_t> generated_, history_;  // history_: prompt + answer, for lookup
    uint64_t rounds_ = 0, accepted_ = 0;
    std::chrono::steady_clock::time_point decode_start_;
    uint64_t prefill_us_ = 0;

    const GgufTensor & tensor(const std::string & name) const { return weights_.tensors.at(name); }
    float attr(const char * key) const { return float(weights_.num(std::string("inkling2-loop.") + key)); }
    uint32_t dim(const char * key) const {
        const double value = weights_.num(std::string("inkling2-loop.") + key);
        if (!(value >= 1 && value <= 1048576 && std::floor(value) == value)) throw std::invalid_argument(key);
        return uint32_t(value);
    }
    Floats load(const std::string & name) {
        const auto & item = tensor(name);
        const auto bytes = weights_.read(item);
        const auto n = std::accumulate(item.ne.begin(), item.ne.end(), size_t(1), std::multiplies<>());
        Floats out(n);
        dequantize_host(item.type, bytes.data(), out.data(), int64_t(n));
        return out;
    }
    Buffer upload(const void * data, size_t bytes) {
        auto buf = dev_.device_buffer(bytes);
        dev_.upload(buf, 0, data, bytes);
        return buf;
    }
    Projection gpu_projection(const std::string & name, uint32_t cols, uint32_t rows) {
        const auto & item = tensor(name);
        if (item.ne != std::vector<uint64_t>{cols, rows} || (item.type != GGML_Q8_0 && item.type != GGML_BF16 && item.type != GGML_F32))
            throw std::invalid_argument("invalid Inkling Vulkan projection " + name);
        auto bytes = weights_.read(item);
        uint32_t scale_word = 0;
        if (item.type == GGML_Q8_0) {
            const size_t blocks = size_t(rows) * cols / 32;
            const auto split = vk::q8_split(reinterpret_cast<const unsigned char *>(bytes.data()), blocks);
            scale_word = vk::q8_d_word(blocks);
            return {upload(split.data(), split.size()), cols, rows, item.type, scale_word};
        }
        return {upload(bytes.data(), bytes.size()), cols, rows, item.type, scale_word};
    }
    void project(Graph & graph, const Projection & p, const Buffer & input, const Buffer & output, bool batch = false) {
        const bool q8 = p.type == GGML_Q8_0;
        const uint32_t per = q8 && p.rows >= 256 ? 2 : 1;
        const uint32_t groups = (p.rows + per - 1) / per, x = std::min(groups, 32768u);
        const uint32_t push[] = {p.cols, p.rows, q8 ? p.scale_word : p.cols, 0};
        const std::string suffix = batch ? "_q4" : "";
        if (q8)
            graph.dispatch(dev_.pipeline("mvq8_r" + std::to_string(per) + suffix), {p.weight, input, output, p.weight}, push, sizeof(push), x, (groups + x - 1) / x);
        else
            graph.dispatch(dev_.pipeline((p.type == GGML_F32 ? "matvec_f32" : "matvec_bf16") + suffix), {p.weight, input, output}, push, sizeof(push), x, (groups + x - 1) / x);
    }
    uint32_t slot(uint32_t l, uint32_t p) const {
        return p == 0 ? l : layers_ + (p - 1) * (end_ - first_) + l - first_;
    }
    void reset() {
        for (auto & slot : visits_data_)
            for (auto & state : slot.conv) std::fill(state.begin(), state.end(), 0.f);
        position_ = 0;
        verify_count_ = 0;
        verify_cpu_ms_ = verify_attention_ms_ = verify_expert_ms_ = verify_head_ms_ = 0;
        residency_primed_ = false;
        resident_hits_ = selections_ = 0;
        for (auto & layer : layers_data_) std::fill(layer.hot.counts.begin(), layer.hot.counts.end(), 0);
    }
    Expert load_expert(const std::string & name, uint32_t cols, uint32_t rows) {
        const auto & item = tensor(name + ".weight");
        if (item.ne != std::vector<uint64_t>{cols, rows, n_experts_}
            || item.parts.size() != n_experts_ || (item.type != GGML_NVFP4 && item.type != GGML_Q8_0))
            throw std::invalid_argument("invalid Inkling expert " + name);
        Expert e;
        e.type = item.type;
        for (const auto & part : item.parts) {
            const auto range = map_.view(part);
            e.data.push_back(reinterpret_cast<const uint8_t *>(range.data));
        }
        e.scales = weights_.tensors.count(name + ".scale") ? load(name + ".scale") : Floats(n_experts_, 1.f);
        return e;
    }
    void load_layer(uint32_t index, bool full, const Floats & messages_q, const Floats & messages_kv) {
        auto & l = layers_data_[index];
        l.full = full;
        const std::string base = "blk." + std::to_string(index) + ".";
        auto weight = [&](const char * name) { return load(base + name + ".weight"); };
        const uint32_t q_width = heads_ * head_width, k_width = kv_heads_ * head_width;
        l.q = gpu_projection(base + "attn_q.weight", hidden_, q_width);
        l.k = gpu_projection(base + "attn_k.weight", hidden_, k_width);
        l.v = gpu_projection(base + "attn_v.weight", hidden_, k_width);
        l.rel = gpu_projection(base + "attn_rel.weight", hidden_, heads_ * relative_width);
        l.gate = gpu_projection(base + "attn_gate.weight", hidden_, q_width);
        l.sink = gpu_projection(base + "attn_sink.weight", hidden_, heads_);
        l.out = gpu_projection(base + "attn_output.weight", q_width, hidden_);
        if (index) l.attn_q = weight("attn_res_q");
        l.ffn_q = weight("ffn_res_q");
        l.q_norm = weight(full ? "attn_q_in_norm" : "attn_norm");
        l.k_norm = full ? weight("attn_k_in_norm") : l.q_norm;
        l.v_norm = full ? weight("attn_v_in_norm") : l.q_norm;
        l.ffn_norm = weight("ffn_norm");
        l.k_conv = weight(full ? "attn_k_conv_static" : "attn_k_conv");
        l.v_conv = weight(full ? "attn_v_conv_static" : "attn_v_conv");
        if (full) {
            l.k_dynamic = weight("attn_k_conv_proj");
            l.v_dynamic = weight("attn_v_conv_proj");
        }
        l.attn_conv = weight("attn_post_conv");
        l.ffn_conv = weight("ffn_post_conv");
        const auto qs = weight("attn_q_clip"), rs = weight("attn_rel_clip"), rel = weight("attn_rel_proj");
        l.extent = uint32_t(rel.size() / relative_width);
        for (uint32_t h = 0; h < heads_; ++h) {
            l.rel_weights.insert(l.rel_weights.end(), qs.begin() + h * head_width, qs.begin() + (h + 1) * head_width);
            l.rel_weights.insert(l.rel_weights.end(), rs.begin() + h * relative_width, rs.begin() + (h + 1) * relative_width);
        }
        l.rel_weights.insert(l.rel_weights.end(), rel.begin(), rel.end());
        l.relative = upload(l.rel_weights.data(), l.rel_weights.size() * sizeof(float));
        l.rel_weights.clear();
        l.router = weight("ffn_gate_inp");
        l.router_bias = load(base + "exp_probs_b.bias");
        l.experts = {load_expert(base + "ffn_gate_exps", hidden_, ff_),
                     load_expert(base + "ffn_up_exps", hidden_, ff_),
                     load_expert(base + "ffn_down_exps", ff_, hidden_)};
        if (index >= first_ && index < end_) {
            const uint32_t start = (index - first_) * 2 * hidden_;
            for (uint32_t j = 0; j < 4; ++j) {
                const auto & src = j == 0 || j == 3 ? messages_q : messages_kv;
                const uint32_t off = start + (j >= 2 ? hidden_ : 0);
                l.messages.insert(l.messages.end(), src.begin() + off, src.begin() + off + hidden_);
            }
            const char * axes[] = {"q", "k", "v", "ffn"};
            for (uint32_t j = 0; j < 4; ++j) {
                const auto control = base + "loop_ctrl_" + axes[j] + "_";
                l.control[j] = {load(control + "down.weight"), load(control + "gain.weight"), load(control + "forget.weight")};
            }
        }
        if (gpu_kv_) {
            auto conv = l.k_conv;
            conv.insert(conv.end(), l.v_conv.begin(), l.v_conv.end());
            l.kv_conv = upload(conv.data(), conv.size() * sizeof(float));
        } else {
            l.project = std::make_unique<Graph>(dev_);
            project_qkv(*l.project, l);
            l.project->finish();
        }
    }
    void project_qkv(Graph & graph, const Weights & l, bool batch = false) {
        const auto & inputs = batch ? batch_.input : inputs_;
        auto & projected = batch ? batch_.projected : projected_;
        const Projection * matrices[] = {&l.q, &l.k, &l.v, &l.rel, &l.gate, &l.sink};
        const int streams[] = {0, 1, 2, 0, 0, 0};
        for (size_t i = 0; i < projected_.size(); ++i) {
            project(graph, *matrices[i], inputs[streams[i]], projected[i], batch);
            if (i + 1 < projected_.size()) graph.parallel();
        }
    }
    uint32_t kv_rows(const Weights & layer) const {
        const uint64_t ring = uint64_t(window_) + (batched_prefill_ ? batch_width - 1 : 0);
        return layer.full ? context_ : uint32_t(std::min<uint64_t>(context_, ring));
    }

    void prepare_visit(uint32_t layer, uint32_t p) {
        const auto & l = layers_data_[layer];
        auto & state = visits_data_[slot(layer, p)];
        const uint32_t k_width = kv_heads_ * head_width;
        const uint32_t rows = kv_rows(l);
        const size_t kv_bytes = size_t(rows) * k_width * sizeof(uint16_t);
        const bool kv_in_vram = gpu_kv_ && context_ <= 8192;
        state.keys = kv_in_vram ? dev_.device_buffer(kv_bytes) : dev_.host_buffer(kv_bytes);
        state.values = kv_in_vram ? dev_.device_buffer(kv_bytes) : dev_.host_buffer(kv_bytes);
        state.conv[0].resize(3 * k_width);
        state.conv[1].resize(3 * k_width);
        state.conv[2].resize(3 * hidden_);
        state.conv[3].resize(3 * hidden_);
        if (gpu_kv_) {
            const uint32_t checkpoints = batched_prefill_ ? batch_width : 1;
            state.kv_history = dev_.device_buffer(checkpoints * 2 * 3 * k_width * sizeof(float));
        }
        state.attention = record_attention(l, state, rows, false);
        if (batched_prefill_) state.batch_attention = record_attention(l, state, rows, true);
    }

    std::unique_ptr<Graph> record_attention(const Weights & l, const Visit & state, uint32_t rows, bool batch) {
        const auto & projected = batch ? batch_.projected : projected_;
        const Buffer & packed = batch ? batch_.packed : attn_input_;
        const Buffer & attention = batch ? batch_.attention : attn_output_;
        const Buffer & residual = batch ? batch_.residual : residual_;
        const Buffer & dynamic = batch ? batch_.dynamic : dynamic_kv_;
        const uint32_t queries = batch ? batch_width : 1;
        auto graph = std::make_unique<Graph>(dev_);
        if (gpu_kv_) {
            project_qkv(*graph, l, batch);
            const struct { uint32_t width, rows, full; float clip, eps; }
                kv_push{kv_heads_ * head_width, rows, uint32_t(l.full), qclip_, eps_};
            graph->dispatch(dev_.pipeline(batch ? "inkling_kv_update_q4" : "inkling_kv_update"),
                {projected[1], projected[2], l.kv_conv, state.kv_history, state.keys, state.values, step_, dynamic},
                &kv_push, sizeof(kv_push), kv_heads_, 2);
            graph->dispatch(dev_.pipeline("inkling_attention_pack"),
                {projected[0], projected[3], projected[4], projected[5], packed}, nullptr, 0, heads_, queries);
        }
        const struct {
            uint32_t heads, kv_heads, window, ring, extent, query;
            float qclip, rclip, floor, alpha;
        } push{heads_, kv_heads_, l.full ? 0u : window_, rows, l.extent, 0, qclip_, rclip_, log_floor_, l.full ? log_alpha_ : 0.f};
        graph->dispatch(dev_.pipeline("inkling_attention_fp16"),
            {packed, state.keys, state.values, l.relative, attention, step_}, &push, sizeof(push), heads_, queries);
        project(*graph, l.out, attention, residual, batch);
        graph->finish();
        return graph;
    }

    static void apply_control(Floats & value, const Floats & message, const Floats & gain, const Floats & forget) {
#ifdef TQ_INKLING_LIBMVEC
        if (use_simd_activation()) {
            control_simd(value, message, gain, forget);
            return;
        }
#endif
        for (size_t i = 0; i < value.size(); ++i)
            value[i] = value[i] - std::tanh(forget[i]) * value[i] + std::tanh(gain[i]) * message[i];
    }
    static Floats control_input(const Floats & value, const Floats & message) {
        auto x = rms(value, {}, 1e-6f);
        const auto m = rms(message, {}, 1e-6f);
        x.insert(x.end(), m.begin(), m.end());
        return x;
    }
    static void control(Floats & value, const Floats & message, const Controller & weights) {
        const auto y = multiply(weights.down, control_input(value, message));
        apply_control(value, message, multiply(weights.gain, y), multiply(weights.forget, y));
    }
    static void control_four(std::array<Floats, batch_width> & values, const std::array<std::vector<Floats>, batch_width> & messages,
                             uint32_t stream, const Controller & weights) {
        std::array<Floats, batch_width> x;
        for (size_t t = 0; t < batch_width; ++t) x[t] = control_input(values[t], messages[t][stream]);
        const auto y = multiply_four(weights.down, x);
        const auto gain = multiply_four(weights.gain, y), forget = multiply_four(weights.forget, y);
        for (size_t t = 0; t < batch_width; ++t) apply_control(values[t], messages[t][stream], gain[t], forget[t]);
    }

    void plan_resident() {
        if (debug_on("cpu_check") || hidden_ > 2304 || ff_ > 2304 || n_used_ > 8) return;
        size_t per_slot = 0;
        for (auto & l : layers_data_) {
            const auto type = l.experts[0].type;
            if ((type == GGML_Q8_0 && debug_on("inkling_q8_cold")) || type != l.experts[1].type || type != l.experts[2].type) continue;
            l.gate_bytes = size_t(cpu::kq_row_bytes(type, int(hidden_))) * ff_;
            l.down_bytes = size_t(cpu::kq_row_bytes(type, int(ff_))) * hidden_;
            per_slot += 2 * l.gate_bytes + l.down_bytes;
        }
        if (!per_slot) return;
        const size_t guard = size_t(896) << 20;
        const size_t capacity = dev_.device_heap();
        if (capacity <= dev_.device_bytes() + guard) return;
        resident_budget_ = capacity - dev_.device_bytes() - guard;
        slots_per_layer_ = uint32_t(std::min<size_t>(n_experts_, resident_budget_ / per_slot));
        if (!slots_per_layer_) return;
        hits_ = dev_.host_buffer(9 * sizeof(uint32_t) + 16 * sizeof(float));
        activation_ = dev_.host_buffer(hidden_);
        activation_scale_ = dev_.host_buffer(((hidden_ + 31) / 32) * sizeof(float));
        const size_t hidden_bytes = size_t(n_used_) * ff_;
        const size_t scale_bytes = size_t(n_used_) * ((ff_ + 31) / 32) * sizeof(float);
        const size_t gate_bytes = hidden_bytes * 2 * sizeof(float);
        hidden_inputs_ = gpu_activate_ ? dev_.device_buffer(hidden_bytes) : dev_.host_buffer(hidden_bytes);
        hidden_scales_ = gpu_activate_ ? dev_.device_buffer(scale_bytes) : dev_.host_buffer(scale_bytes);
        gate_up_ = gpu_activate_ ? dev_.device_buffer(gate_bytes) : dev_.host_buffer(gate_bytes);
        down_ = dev_.host_buffer(size_t(n_used_) * hidden_ * sizeof(float));
        for (auto & l : layers_data_) {
            if (!l.gate_bytes) continue;
            l.hot = HotExperts(int(n_experts_), 0);
            if (!adaptive_residency_) allocate_slots(l, slots_per_layer_);
        }
        residency_allocated_ = !adaptive_residency_;
    }

    void allocate_ranked_slots() {
        struct Candidate { size_t layer, bytes; uint64_t selections; };
        std::vector<Candidate> ranked;
        std::vector<uint32_t> slots(layers_data_.size());
        for (size_t i = 0; i < layers_data_.size(); ++i) {
            const auto & l = layers_data_[i];
            const size_t bytes = 2 * l.gate_bytes + l.down_bytes;
            if (!bytes) continue;
            for (const auto n : l.hot.counts)
                if (n) ranked.push_back({i, bytes, n});
        }
        // Each count includes every visit to the layer, including repeated loop passes.
        std::stable_sort(ranked.begin(), ranked.end(), [](const auto & a, const auto & b) {
            return a.selections * b.bytes > b.selections * a.bytes;
        });
        size_t budget = resident_budget_;
        for (const auto & entry : ranked) {
            if (entry.bytes > budget) continue;
            ++slots[entry.layer];
            budget -= entry.bytes;
        }
        for (size_t i = 0; i < slots.size(); ++i)
            if (slots[i]) allocate_slots(layers_data_[i], slots[i]);
        residency_allocated_ = true;
        if (profiling_) {
            std::fprintf(stderr, "Inkling resident slots by layer:");
            for (const auto count : slots) std::fprintf(stderr, " %u", count);
            std::fprintf(stderr, "\n");
        }
    }

    struct ResidentPair { uint32_t slot, token; float gate, up; };
    struct BatchHits {
        uint32_t count;
        std::array<ResidentPair, batch_width * 8> pair;
    };

    static_assert(sizeof(BatchHits) == sizeof(uint32_t) + 32 * sizeof(ResidentPair));

    void record_batch_experts(Weights & l) {
        const uint32_t count = batch_width * n_used_;
        if (!batch_.hits.buffer) {
            batch_.hits = dev_.host_buffer(sizeof(BatchHits));
            batch_.activation = dev_.host_buffer(batch_width * hidden_);
            batch_.activation_scale = dev_.host_buffer(batch_width * ((hidden_ + 31) / 32) * sizeof(float));
            batch_.hidden_inputs = dev_.device_buffer(count * ff_);
            batch_.hidden_scales = dev_.device_buffer(count * ((ff_ + 31) / 32) * sizeof(float));
            batch_.gate = dev_.device_buffer(count * ff_ * 2 * sizeof(float));
            batch_.down = dev_.host_buffer(count * hidden_ * sizeof(float));
        }
        l.batch_experts = std::make_unique<Graph>(dev_);
        auto & g = *l.batch_experts;
        const auto block = expert_block(l);
        const bool q8 = l.experts[0].type == GGML_Q8_0;
        const char * base = q8 ? (q8_fma_dot_ ? "inkling_q8_batch_fma" : "inkling_q8_batch")
                              : "nvfp4_batch";
        const std::string shader = std::string(base) + (block == 32 ? "_32" : "");
        const auto & kernel = dev_.pipeline(shader);
        const bool wide = !q8 && gpu_wide_down_;
        const auto & down_kernel = wide ? dev_.pipeline(block == 32 ? "nvfp4_batch_fma8_32" : "nvfp4_batch_fma8") : kernel;
        const uint32_t gate[] = {hidden_, 2 * ff_, uint32_t(l.gate_bytes / ff_), 0};
        g.dispatch(kernel, {l.gpu_gate_up, batch_.activation, batch_.gate, batch_.hits, batch_.activation_scale},
                   gate, sizeof(gate), (2 * ff_ + 3) / 4, 1, count);
        const struct { uint32_t cols, block; float gate, up, inv_gate, inv_up; } push{ff_, block, gate_cap_, up_cap_, 1.f / gate_cap_, 1.f / up_cap_};
        g.dispatch(dev_.pipeline("inkling_expert_activate_batch"),
                   {batch_.gate, batch_.hits, batch_.hidden_inputs, batch_.hidden_scales},
                   &push, sizeof(push), (ff_ + 255) / 256, count);
        const uint32_t down[] = {ff_, hidden_, uint32_t(l.down_bytes / hidden_), 1};
        const uint32_t rows_per_group = wide ? 8 : 4;
        g.dispatch(down_kernel, {l.gpu_down, batch_.hidden_inputs, batch_.down, batch_.hits, batch_.hidden_scales},
                   down, sizeof(down), (hidden_ + rows_per_group - 1) / rows_per_group, 1, count);
        g.finish();
    }

    void allocate_slots(Weights & l, uint32_t slots) {
        l.hot.expert_in.resize(slots, -1);
        l.gpu_gate_up = dev_.device_buffer(slots * l.gate_bytes * 2);
        l.gpu_down = dev_.device_buffer(slots * l.down_bytes);
        l.gate_up_graph = std::make_unique<Graph>(dev_);
        l.down_graph = std::make_unique<Graph>(dev_);
        const auto block = expert_block(l);
        const bool q8 = l.experts[0].type == GGML_Q8_0;
        const char * q8_shader = q8_fma_dot_ ? "inkling_q8_rows_fma" : "inkling_q8_rows";
        const std::string shader = q8 ? std::string(q8_shader) + (block == 32 ? "_32" : "")
            : block == 32 ? "nvfp4_rows_32" : gpu_fma_dot_ ? "nvfp4_rows_fma" : "nvfp4_rows";
        const auto & pipeline = dev_.pipeline(shader);
        const bool wide = !q8 && gpu_wide_down_;
        const auto & down_pipeline = wide ? dev_.pipeline(block == 32 ? "nvfp4_rows_fma8_32" : "nvfp4_rows_fma8") : pipeline;
        const uint32_t gate_push[] = {hidden_, 2 * ff_, uint32_t(l.gate_bytes / ff_), 0};
        l.gate_up_graph->dispatch(pipeline, {l.gpu_gate_up, activation_, gate_up_, hits_, activation_scale_},
                                 gate_push, sizeof(gate_push), (2 * ff_ + 3) / 4, 1, n_used_);
        const uint32_t down_push[] = {ff_, hidden_, uint32_t(l.down_bytes / hidden_), 1};
        if (gpu_activate_) {
            const struct { uint32_t cols, block; float gate, up, inv_gate, inv_up; } push{ff_, block, gate_cap_, up_cap_, 1.f / gate_cap_, 1.f / up_cap_};
            l.gate_up_graph->dispatch(dev_.pipeline("inkling_expert_activate"),
                {gate_up_, hits_, hidden_inputs_, hidden_scales_}, &push, sizeof(push), (ff_ + 255) / 256, n_used_);
        }
        auto & graph = gpu_activate_ ? l.gate_up_graph : l.down_graph;
        const uint32_t rows_per_group = wide ? 8 : 4;
        graph->dispatch(down_pipeline, {l.gpu_down, hidden_inputs_, down_, hits_, hidden_scales_},
                       down_push, sizeof(down_push), (hidden_ + rows_per_group - 1) / rows_per_group, 1, n_used_);
        l.gate_up_graph->finish();
        l.down_graph->finish();
        if (batched_prefill_ && gpu_activate_) record_batch_experts(l);
    }

    void replan(Weights & l) {
        if (!l.gpu_gate_up.buffer) return;
        const auto changed = l.hot.replan();
        if (changed.empty()) return;
        // The CPU can fill this layer's changed slots from the mmap in parallel.
        std::vector<uint8_t> gate(2 * l.gate_bytes * changed.size()), down(l.down_bytes * changed.size());
        pool_.run([&](int worker) {
            for (size_t j = size_t(worker); j < changed.size(); j += size_t(pool_.size())) {
                const uint32_t id = uint32_t(changed[j].first);
                std::memcpy(gate.data() + j * l.gate_bytes * 2, l.experts[0].data[id], l.gate_bytes);
                std::memcpy(gate.data() + (j * 2 + 1) * l.gate_bytes, l.experts[1].data[id], l.gate_bytes);
                std::memcpy(down.data() + j * l.down_bytes, l.experts[2].data[id], l.down_bytes);
            }
        });
        for (size_t i = 0; i < changed.size();) {
            const size_t slot = size_t(changed[i].second);
            size_t count = 1;
            while (i + count < changed.size() && size_t(changed[i + count].second) == slot + count) ++count;
            dev_.upload(l.gpu_gate_up, slot * l.gate_bytes * 2, gate.data() + i * l.gate_bytes * 2, count * l.gate_bytes * 2);
            dev_.upload(l.gpu_down, slot * l.down_bytes, down.data() + i * l.down_bytes, count * l.down_bytes);
            i += count;
        }
    }

    struct Routing {
        std::vector<uint32_t> ids;
        Floats weights;
    };
    Routing route_scores(const Weights & l, Floats prob) const {
        for (float & p : prob) p = sigmoid(p);
        std::vector<uint32_t> ids(n_experts_);
        std::iota(ids.begin(), ids.end(), 0u);
        std::partial_sort(ids.begin(), ids.begin() + n_used_, ids.end(), [&](uint32_t a, uint32_t b) {
            const auto x = prob[a] + l.router_bias[a], y = prob[b] + l.router_bias[b];
            return x == y ? a < b : x > y;
        });
        float sum = 1e-20f;
        for (uint32_t j = 0; j < n_used_; ++j) sum += prob[ids[j]];
        ids.resize(n_used_);
        Floats weights(n_used_);
        for (uint32_t j = 0; j < n_used_; ++j)
            weights[j] = prob[ids[j]] / sum * router_scale_ * l.experts[2].scales[ids[j]];
        return {std::move(ids), std::move(weights)};
    }

    void activate_expert(const Weights & l, uint32_t expert, float * gate, const float * up, cpu::Xq & mid) const {
        situ::activate(gate, up, ff_, l.experts[0].scales[expert], l.experts[1].scales[expert], gate_cap_, up_cap_, int(expert_block(l)), mid);
    }

    // TQLLM_DEBUG=situ_check: the card's SiTU + int8 rows of this step's resident experts against situ::activate on the
    // same gate / up rows; the first difference is printed
    void check_activation(const Weights & l, std::span<const uint32_t> ids, const std::vector<uint32_t> & hit_rows) {
        const int block = int(expert_block(l));
        const size_t nb = (ff_ + block - 1) / block;
        std::vector<float> gu(size_t(2) * ff_), sc(nb);
        std::vector<int8_t> q(ff_);
        for (size_t h = 0; h < hit_rows.size(); ++h) {
            dev_.download(gate_up_, h * 2 * ff_ * sizeof(float), gu.data(), gu.size() * sizeof(float));
            dev_.download(hidden_inputs_, h * ff_, q.data(), ff_);
            dev_.download(hidden_scales_, h * nb * sizeof(float), sc.data(), nb * sizeof(float));
            const uint32_t id = ids[hit_rows[h]];
            std::vector<float> g(gu.begin(), gu.begin() + ff_);
            cpu::Xq x;
            situ::activate(g.data(), gu.data() + ff_, ff_, l.experts[0].scales[id], l.experts[1].scales[id], gate_cap_, up_cap_, block, x);
            for (size_t b = 0; b < nb; ++b)
                if (std::memcmp(&sc[b], &x.d[b], 4)) {
                    std::fprintf(stderr, "situ_check: pos %u expert %u block %zu (of %d) scale card %.9g cpu %.9g\n", position_, id, b, block, sc[b], x.d[b]);
                    return;
                }
            for (uint32_t i = 0; i < ff_; ++i)
                if (q[i] != x.q[i]) {
                    std::fprintf(stderr, "situ_check: pos %u expert %u col %u q card %d cpu %d (gate %.9g up %.9g gs %.9g us %.9g v %.9g)\n", position_, id, i,
                                 int(q[i]), int(x.q[i]), gu[i], gu[ff_ + i], l.experts[0].scales[id], l.experts[1].scales[id], g[i]);
                    return;
                }
        }
    }

    Floats moe(Weights & l, const Floats & input) {
        const auto selected = route_scores(l, multiply(l.router, input));
        const auto & ids = selected.ids;
        cpu::Xq xq;
        cpu::quantize_x(input.data(), int(hidden_), xq, int(expert_block(l)));
        Floats gate(size_t(n_used_) * ff_), up(gate.size()), down(size_t(n_used_) * hidden_);
        std::vector<cpu::Xq> mid(n_used_);
        std::vector<uint32_t> hit_rows, miss_rows;
        struct { uint32_t count, slots[8]; float scales[16]; } hits{};
        for (uint32_t j = 0; j < n_used_; ++j) {
            const uint32_t id = ids[j];
            const int slot = l.hot.slot_of.empty() ? -1 : l.hot.slot_of[id];
            if (!l.hot.counts.empty()) ++l.hot.counts[id];
            if (slot >= 0) {
                const size_t h = hit_rows.size();
                hits.slots[h] = uint32_t(slot);
                hits.scales[h * 2] = l.experts[0].scales[id];
                hits.scales[h * 2 + 1] = l.experts[1].scales[id];
                hit_rows.push_back(j);
            } else miss_rows.push_back(j);
        }
        resident_hits_ += hit_rows.size();
        selections_ += n_used_;
        if (!hit_rows.empty()) {
            hits.count = uint32_t(hit_rows.size());
            std::memcpy(hits_.mapped, &hits, sizeof(hits));
            std::memcpy(activation_.mapped, xq.q.data(), hidden_);
            std::memcpy(activation_scale_.mapped, xq.d.data(), xq.d.size() * sizeof(float));
            l.gate_up_graph->submit_fenced();
        }
        const auto expert_rows = [&](size_t jobs, uint32_t rows, auto compute) {
            if (!jobs) return;
            const uint32_t tile = split_cold_rows_ ? uint32_t(cpu::kExpertChunk) : rows;
            const size_t tiles = (rows + tile - 1) / tile;
            pool_.run([&](int worker) {
                for (size_t i = size_t(worker); i < jobs * tiles; i += size_t(pool_.size())) {
                    const uint32_t first = uint32_t(i % tiles) * tile;
                    compute(i / tiles, first, std::min(rows, first + tile));
                }
            });
        };
        expert_rows(2 * miss_rows.size(), ff_, [&](size_t task, uint32_t first, uint32_t last) {
            const size_t kind = task / miss_rows.size();
            const uint32_t j = miss_rows[task % miss_rows.size()], expert = ids[j];
            const auto & e = l.experts[kind];
            auto * out = (kind == 0 ? gate : up).data() + size_t(j) * ff_ + first;
            cpu::kq_matvec(e.type, e.data[expert], int(hidden_), xq, int(first), int(last), out);
        });
        if (!hit_rows.empty() && !gpu_activate_) {
            l.gate_up_graph->wait();
            const auto * gu = static_cast<const float *>(gate_up_.mapped);
            for (size_t h = 0; h < hit_rows.size(); ++h) {
                const uint32_t j = hit_rows[h];
                std::copy_n(gu + 2 * h * ff_, ff_, gate.data() + size_t(j) * ff_);
                std::copy_n(gu + (2 * h + 1) * ff_, ff_, up.data() + size_t(j) * ff_);
            }
        }
        const auto activate = [&](uint32_t j) {
            const size_t start = size_t(j) * ff_;
            activate_expert(l, ids[j], gate.data() + start, up.data() + start, mid[j]);
        };
        if (!hit_rows.empty() && !gpu_activate_) {
            pool_.run([&](int worker) {
                for (size_t h = size_t(worker); h < hit_rows.size(); h += size_t(pool_.size())) {
                    const uint32_t j = hit_rows[h];
                    activate(j);
                    std::memcpy(static_cast<char *>(hidden_inputs_.mapped) + h * ff_, mid[j].q.data(), ff_);
                    const size_t stride = mid[j].d.size() * sizeof(float);
                    std::memcpy(static_cast<char *>(hidden_scales_.mapped) + h * stride, mid[j].d.data(), stride);
                }
            });
            l.down_graph->submit_fenced();
        }
        if (!miss_rows.empty()) pool_.run([&](int worker) {
            for (size_t m = size_t(worker); m < miss_rows.size(); m += size_t(pool_.size())) {
                const uint32_t j = miss_rows[m], expert = ids[j];
                activate(j);
                if (!split_cold_rows_) {
                    const auto & e = l.experts[2];
                    cpu::kq_matvec(e.type, e.data[expert], int(ff_), mid[j], 0, int(hidden_), down.data() + size_t(j) * hidden_);
                }
            }
        });
        if (split_cold_rows_)
            expert_rows(miss_rows.size(), hidden_, [&](size_t m, uint32_t first, uint32_t last) {
                const uint32_t j = miss_rows[m], expert = ids[j];
                const auto & e = l.experts[2];
                cpu::kq_matvec(e.type, e.data[expert], int(ff_), mid[j], int(first), int(last),
                               down.data() + size_t(j) * hidden_ + first);
            });
        if (!hit_rows.empty()) {
            (gpu_activate_ ? l.gate_up_graph : l.down_graph)->wait();
            if (gpu_activate_ && debug_on("situ_check")) check_activation(l, ids, hit_rows);
            const auto * rows = static_cast<const float *>(down_.mapped);
            for (size_t h = 0; h < hit_rows.size(); ++h)
                std::copy_n(rows + h * hidden_, hidden_, down.data() + size_t(hit_rows[h]) * hidden_);
        }
        Floats out(hidden_, 0);
        for (uint32_t j = 0; j < n_used_; ++j) {
            for (uint32_t i = 0; i < hidden_; ++i) out[i] += selected.weights[j] * down[size_t(j) * hidden_ + i];
        }
        return out;
    }

    std::array<Floats, batch_width> moe_batch(Weights & layer, const std::array<Floats, batch_width> & inputs) {
        struct ExpertPairs {
            uint32_t id;
            std::vector<uint32_t> pair;
        };
        std::vector<ExpertPairs> work;
        std::vector<int> job(n_experts_, -1);
        std::array<Routing, batch_width> routing;
        std::array<cpu::Xq, batch_width> xq;
        const uint32_t pairs = batch_width * n_used_;
        Floats gate(size_t(pairs) * ff_), up(gate.size()), down(size_t(pairs) * hidden_);
        std::vector<cpu::Xq> mid(pairs);
        BatchHits hits{};
        std::array<uint32_t, batch_width * 8> hit_pairs{};
        auto logits = batch_cpu_control_ ? multiply_four(layer.router, inputs) : std::array<Floats, batch_width>{};
        for (uint32_t t = 0; t < batch_width; ++t) {
            routing[t] = route_scores(layer, batch_cpu_control_ ? std::move(logits[t]) : multiply(layer.router, inputs[t]));
            cpu::quantize_x(inputs[t].data(), int(hidden_), xq[t], int(expert_block(layer)));
            if (layer.batch_experts) {
                const size_t bytes = xq[t].d.size() * sizeof(float);
                std::memcpy(static_cast<char *>(batch_.activation.mapped) + size_t(t) * hidden_, xq[t].q.data(), hidden_);
                std::memcpy(static_cast<char *>(batch_.activation_scale.mapped) + size_t(t) * bytes, xq[t].d.data(), bytes);
            }
            for (uint32_t j = 0; j < n_used_; ++j) {
                const uint32_t id = routing[t].ids[j];
                if (!layer.hot.counts.empty()) ++layer.hot.counts[id];
                const int slot = layer.batch_experts ? layer.hot.slot_of[id] : -1;
                if (slot >= 0) {
                    hit_pairs[hits.count] = t * n_used_ + j;
                    hits.pair[hits.count++] = {uint32_t(slot), t, layer.experts[0].scales[id], layer.experts[1].scales[id]};
                    continue;
                }
                if (job[id] < 0) {
                    job[id] = int(work.size());
                    work.push_back({id, {}});
                }
                work[size_t(job[id])].pair.push_back(t * n_used_ + j);
            }
        }
        selections_ += pairs;
        resident_hits_ += hits.count;
        if (hits.count) {
            std::memcpy(batch_.hits.mapped, &hits, sizeof(hits));
            layer.batch_experts->submit_fenced();
        }
        const auto matmul = [&](bool output) {
            const uint32_t rows = output ? hidden_ : ff_, cols = output ? ff_ : hidden_;
            const uint32_t tiles = (rows + cpu::kExpertChunk - 1) / cpu::kExpertChunk;
            const size_t total = work.size() * (output ? 1 : 2) * tiles;
            pool_.run([&](int worker) {
                for (size_t i = size_t(worker); i < total; i += size_t(pool_.size())) {
                    const auto & selected = work[(i / tiles) % work.size()];
                    const size_t kind = output ? 2 : i / (size_t(tiles) * work.size());
                    auto & result = output ? down : kind == 0 ? gate : up;
                    const uint32_t first = uint32_t(i % tiles) * cpu::kExpertChunk;
                    const uint32_t stop = std::min(rows, first + cpu::kExpertChunk);
                    std::array<const cpu::Xq *, batch_width> x{};
                    std::array<float *, batch_width> y{};
                    for (size_t j = 0; j < selected.pair.size(); ++j) {
                        const auto pair = selected.pair[j];
                        x[j] = output ? &mid[pair] : &xq[pair / n_used_];
                        y[j] = result.data() + size_t(pair) * rows + first;
                    }
                    const auto & weights = layer.experts[kind];
                    cpu::kq_matmul(weights.type, weights.data[selected.id], int(cols), x.data(),
                                   int(selected.pair.size()), int(first), int(stop), y.data());
                }
            });
        };
        matmul(false);
        pool_.run([&](int worker) {
            for (uint32_t p = uint32_t(worker); p < pairs; p += uint32_t(pool_.size())) {
                const auto id = routing[p / n_used_].ids[p % n_used_];
                if (layer.batch_experts && layer.hot.slot_of[id] >= 0) continue;
                const size_t off = size_t(p) * ff_;
                activate_expert(layer, id, gate.data() + off, up.data() + off, mid[p]);
            }
        });
        matmul(true);
        if (hits.count) {
            layer.batch_experts->wait();
            const auto * resident = static_cast<const float *>(batch_.down.mapped);
            for (uint32_t h = 0; h < hits.count; ++h)
                std::copy_n(resident + size_t(h) * hidden_, hidden_, down.data() + size_t(hit_pairs[h]) * hidden_);
        }
        std::array<Floats, batch_width> result;
        for (uint32_t t = 0; t < batch_width; ++t) {
            auto & value = result[t];
            value.resize(hidden_);
            for (uint32_t j = 0; j < n_used_; ++j) {
                const float w = routing[t].weights[j];
                const float * row = down.data() + size_t(t * n_used_ + j) * hidden_;
                for (uint32_t i = 0; i < hidden_; ++i) value[i] += w * row[i];
            }
        }
        return result;
    }

    Floats visit(uint32_t index, uint32_t pass, const Floats & value, std::vector<Floats> & blocks,
                 const std::vector<Floats> * messages, uint32_t pos) {
        auto & l = layers_data_[index];
        auto & state = visits_data_[slot(index, pass)];
        auto timestamp = profiling_ ? Clock::now() : Clock::time_point{};
        auto x = prepare_streams(index, l, value, blocks, messages);
        for (uint32_t j = 0; j < 3; ++j)
            std::memcpy(inputs_[j].mapped, x[j].data(), hidden_ * sizeof(float));
        if (gpu_kv_) {
            if (l.full) {
                const auto kd = multiply(l.k_dynamic, x[1]), vd = multiply(l.v_dynamic, x[2]);
                auto * data = static_cast<float *>(dynamic_kv_.mapped);
                std::copy(kd.begin(), kd.end(), data);
                std::copy(vd.begin(), vd.end(), data + 4 * kv_heads_);
            }
            accumulate_ms(timestamp, other_ms_);
        } else {
            accumulate_ms(timestamp, other_ms_);
            l.project->run();
            accumulate_ms(timestamp, dense_ms_);
            auto read_projected = [&](size_t i) { return static_cast<const float *>(projected_[i].mapped); };
            const uint32_t k_width = kv_heads_ * head_width;
            Floats k(read_projected(1), read_projected(1) + k_width);
            Floats v(read_projected(2), read_projected(2) + k_width);
            convolve(k, l.k_conv, state.conv[0], l.full ? multiply(l.k_dynamic, x[1]) : Floats{});
            convolve(v, l.v_conv, state.conv[1], l.full ? multiply(l.v_dynamic, x[2]) : Floats{});
            const uint32_t rows = kv_rows(l);
            uint16_t * keys = static_cast<uint16_t *>(state.keys.mapped) + (pos % rows) * k_width;
            uint16_t * vals = static_cast<uint16_t *>(state.values.mapped) + (pos % rows) * k_width;
            for (uint32_t h = 0; h < kv_heads_; ++h) {
                const uint32_t base = h * head_width;
                const auto kv = std::span(k).subspan(base, head_width);
                const float n = std::sqrt(std::inner_product(kv.begin(), kv.end(), kv.begin(), 0.f));
                const float clip = std::min(1.f, qclip_ / std::max(1e-6f, n));
                auto normed = rms(std::span(v).subspan(base, head_width), {}, eps_);
                for (uint32_t i = 0; i < head_width; ++i) {
                    keys[base + i] = float_to_half(k[base + i] * clip);
                    vals[base + i] = float_to_half(normed[i]);
                }
            }
            auto * ai = static_cast<float *>(attn_input_.mapped);
            for (uint32_t h = 0; h < heads_; ++h) {
                const uint32_t q = h * head_width, r = h * relative_width;
                std::copy_n(read_projected(0) + q, head_width, ai);
                std::copy_n(read_projected(3) + r, relative_width, ai + head_width);
                std::copy_n(read_projected(4) + q, head_width, ai + head_width + relative_width);
                ai[attention_record - 1] = read_projected(5)[h];
                ai += attention_record;
            }
            accumulate_ms(timestamp, other_ms_);
        }
        state.attention->run();
        accumulate_ms(timestamp, dense_ms_);
        const auto * residual = static_cast<const float *>(residual_.mapped);
        return finish_visit(index, l, state, value, blocks, messages, residual, timestamp);
    }

    std::array<Floats, 3> prepare_streams(uint32_t index, const Weights & l, const Floats & value,
                                        const std::vector<Floats> & blocks, const std::vector<Floats> * messages) {
        const Floats * norms[] = {&l.q_norm, &l.k_norm, &l.v_norm};
        std::array<Floats, 3> x;
        Floats shared;
        if (!l.full) shared = index ? mix(blocks, value, l.attn_q) : value;
        if (!l.full && !messages) {
            x[0] = rms(shared, l.q_norm, eps_);
            x[1] = x[2] = x[0];
        } else {
            auto stream = [&](uint32_t j) {
                x[j] = !l.full ? shared : index
                    ? mix(blocks, value, std::span(l.attn_q).subspan(j * hidden_, hidden_)) : value;
                if (messages) control(x[j], (*messages)[j], l.control[j]);
                x[j] = rms(x[j], *norms[j], eps_);
            };
            if (messages)
                pool_.run([&](int worker) { if (worker < 3) stream(uint32_t(worker)); });
            else for (uint32_t j = 0; j < 3; ++j) stream(j);
        }
        return x;
    }

    std::pair<Floats, Floats> prepare_ffn(uint32_t index, Weights & l, Visit & state, const Floats & value,
                        std::vector<Floats> & blocks, const std::vector<Floats> * messages,
                        const float * residual, bool normalize = true) {
        Floats current(residual, residual + hidden_);
        convolve(current, l.attn_conv, state.conv[2]);
        if (index % block_ == 0) blocks.push_back(rms(value, {}, 1e-6f));
        else for (uint32_t i = 0; i < hidden_; ++i) current[i] += value[i];
        auto ffn_input = mix(blocks, current, l.ffn_q);
        if (messages) control(ffn_input, (*messages)[3], l.control[3]);
        if (normalize) ffn_input = rms(ffn_input, l.ffn_norm, eps_);
        return {std::move(current), std::move(ffn_input)};
    }

    Floats finish_visit(uint32_t index, Weights & l, Visit & state, const Floats & value,
                        std::vector<Floats> & blocks, const std::vector<Floats> * messages,
                        const float * residual, Clock::time_point timestamp) {
        auto [current, ffn_input] = prepare_ffn(index, l, state, value, blocks, messages, residual);
        accumulate_ms(timestamp, other_ms_);
        auto ffn = moe(l, ffn_input);
        accumulate_ms(timestamp, experts_ms_);
        convolve(ffn, l.ffn_conv, state.conv[3]);
        for (uint32_t i = 0; i < hidden_; ++i) current[i] += ffn[i];
        accumulate_ms(timestamp, other_ms_);
        return current;
    }

    void prefill_four(std::span<const uint32_t, batch_width> tokens, uint32_t pos, uint32_t * next = nullptr) {
        if (pos == 0) reset();
        if (pos != position_) throw std::invalid_argument("Inkling Vulkan positions must be consecutive");
        auto timestamp = next && profiling_ ? Clock::now() : Clock::time_point{};
        struct TokenState { Floats value; std::vector<Floats> blocks; };
        std::array<TokenState, batch_width> states;
        for (uint32_t t = 0; t < batch_width; ++t) {
            if (tokens[t] >= vocab_) throw std::invalid_argument("Inkling Vulkan token out of range");
            Floats value(hidden_);
            dequantize_host(embedding_type_, embedding_.data + tokens[t] * embedding_row_, value.data(), hidden_);
            states[t].value = rms(value, embedding_norm_, eps_);
        }
        static_cast<uint32_t *>(step_.mapped)[1] = pos;
        std::array<TokenState, batch_width> prefix, previous;
        auto run = [&](uint32_t index, uint32_t pass) {
            auto & layer = layers_data_[index];
            auto & state = visits_data_[slot(index, pass)];
            std::array<std::vector<Floats>, batch_width> messages;
            if (pass)
                for (uint32_t t = 0; t < batch_width; ++t)
                    for (uint32_t j = 0; j < 4; ++j)
                        messages[t].push_back(mix_normalized(previous[t].blocks, previous[t].value,
                            std::span(layer.messages).subspan(j * hidden_, hidden_)));

            std::array<std::array<Floats, batch_width>, 3> streams;
            if (batch_cpu_control_ && pass) {
                std::array<Floats, batch_width> shared;
                if (!layer.full)
                    for (uint32_t t = 0; t < batch_width; ++t)
                        shared[t] = mix(states[t].blocks, states[t].value, layer.attn_q);
                const Floats * norms[] = {&layer.q_norm, &layer.k_norm, &layer.v_norm};
                pool_.run([&](int worker) {
                    if (worker >= 3) return;
                    const auto j = size_t(worker);
                    auto & x = streams[j];
                    for (uint32_t t = 0; t < batch_width; ++t) {
                        const auto & token = states[t];
                        x[t] = layer.full ? mix(token.blocks, token.value,
                            std::span(layer.attn_q).subspan(j * hidden_, hidden_)) : shared[t];
                    }
                    control_four(x, messages, uint32_t(j), layer.control[j]);
                    for (auto & row : x) row = rms(row, *norms[j], eps_);
                });
            } else {
                for (uint32_t t = 0; t < batch_width; ++t) {
                    const auto & token = states[t];
                    auto x = prepare_streams(index, layer, token.value, token.blocks, pass ? &messages[t] : nullptr);
                    for (uint32_t j = 0; j < 3; ++j) streams[j][t] = std::move(x[j]);
                }
            }
            for (uint32_t j = 0; j < 3; ++j)
                for (uint32_t t = 0; t < batch_width; ++t)
                    std::copy(streams[j][t].begin(), streams[j][t].end(),
                              static_cast<float *>(batch_.input[j].mapped) + size_t(t) * hidden_);
            if (layer.full) {
                const auto k = multiply_four(layer.k_dynamic, streams[1]), v = multiply_four(layer.v_dynamic, streams[2]);
                for (uint32_t t = 0; t < batch_width; ++t) {
                    auto * data = static_cast<float *>(batch_.dynamic.mapped) + size_t(t) * 8 * kv_heads_;
                    std::copy(k[t].begin(), k[t].end(), data);
                    std::copy(v[t].begin(), v[t].end(), data + 4 * kv_heads_);
                }
            }
            accumulate_ms(timestamp, verify_cpu_ms_);
            state.batch_attention->run();
            accumulate_ms(timestamp, verify_attention_ms_);
            const auto * residual = static_cast<const float *>(batch_.residual.mapped);
            if (!layer.batch_experts && std::any_of(layer.hot.expert_in.begin(), layer.hot.expert_in.end(), [](int id) { return id >= 0; })) {
                for (uint32_t t = 0; t < batch_width; ++t) {
                    auto & token = states[t];
                    token.value = finish_visit(index, layer, state, token.value, token.blocks, pass ? &messages[t] : nullptr,
                                               residual + size_t(t) * hidden_, Clock::time_point{});
                    if (next && t + 1 < batch_width) {
                        state.attn_checkpoint[t] = state.conv[2];
                        state.ffn_checkpoint[t] = state.conv[3];
                    }
                }
            } else {
                std::array<Floats, batch_width> ffn_inputs;
                const bool batch_control = batch_cpu_control_ && pass;
                for (uint32_t t = 0; t < batch_width; ++t) {
                    auto & token = states[t];
                    auto [value, ffn] = prepare_ffn(index, layer, state, token.value, token.blocks,
                        pass && !batch_control ? &messages[t] : nullptr, residual + size_t(t) * hidden_, !batch_control);
                    token.value = std::move(value);
                    ffn_inputs[t] = std::move(ffn);
                    if (next && t + 1 < batch_width) state.attn_checkpoint[t] = state.conv[2];
                }
                if (batch_control) {
                    control_four(ffn_inputs, messages, 3, layer.control[3]);
                    for (auto & row : ffn_inputs) row = rms(row, layer.ffn_norm, eps_);
                }
                accumulate_ms(timestamp, verify_cpu_ms_);
                auto results = moe_batch(layer, ffn_inputs);
                accumulate_ms(timestamp, verify_expert_ms_);
                for (uint32_t t = 0; t < batch_width; ++t) {
                    convolve(results[t], layer.ffn_conv, state.conv[3]);
                    if (next && t + 1 < batch_width) state.ffn_checkpoint[t] = state.conv[3];
                    for (uint32_t i = 0; i < hidden_; ++i) states[t].value[i] += results[t][i];
                }
            }
        };
        for (uint32_t l = 0; l < first_; ++l) run(l, 0);
        prefix = states;
        for (uint32_t pass = 0; pass < passes_; ++pass) {
            if (pass) {
                previous = std::move(states);
                for (uint32_t t = 0; t < batch_width; ++t) {
                    previous[t].value = rms(previous[t].value, {}, 1e-6f);
                    previous[t].blocks.erase(previous[t].blocks.begin(), previous[t].blocks.begin() + prefix[t].blocks.size() + 1);
                }
                states = prefix;
            }
            for (uint32_t l = first_; l < end_; ++l) run(l, pass);
        }
        for (uint32_t l = end_; l < layers_; ++l) run(l, 0);
        position_ += batch_width;
        if (next) {
            for (uint32_t t = 0; t < batch_width; ++t) {
                const auto value = rms(mix(states[t].blocks, states[t].value, output_query_), output_norm_, eps_);
                std::copy(value.begin(), value.end(), static_cast<float *>(batch_.head_input.mapped) + size_t(t) * hidden_);
            }
            accumulate_ms(timestamp, verify_cpu_ms_);
            batch_.head->run();
            accumulate_ms(timestamp, verify_head_ms_);
            ++verify_count_;
            std::memcpy(next, batch_.best.mapped, batch_width * sizeof(uint32_t));
        }
    }

};
}  // namespace

bool vulkan_inkling_supported(const std::filesystem::path & path) {
    if (path.extension() != ".gguf") return false;
    try { return inkling2_gguf_is(gguf_open(path.string())); }
    catch (const std::exception &) { return false; }
}

std::vector<float> vulkan_inkling_last_logits(Engine & engine) {
    auto * inkling = dynamic_cast<VulkanInkling *>(&engine);
    if (!inkling) throw std::invalid_argument("not an Inkling Vulkan engine");
    return inkling->last_logits();
}

std::unique_ptr<Engine> make_vulkan_inkling_engine(const std::string & path, const std::string &, uint32_t context,
                                                   int slots, const EngineOptions & options) {
    if (slots != 1 || options.native_mtp || !options.draft_model.empty())
        throw std::invalid_argument("Inkling Vulkan supports one greedy slot");
    return std::make_unique<VulkanInkling>(path, context);
}
}  // namespace tqllm
