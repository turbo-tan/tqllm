#include "ds41_engram.hpp"
#include "dequant.hpp"

#include <algorithm>
#include <cstring>
#include <exception>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <thread>

namespace tqllm {
namespace {

void read_exact(const os::ReadFile & file, void * dst, size_t n, uint64_t off) {
    auto * p = static_cast<uint8_t *>(dst);
    size_t done = 0;
    while (done < n) {
        const int64_t r = file.read_at(p + done, n - done, off + done);
        if (r <= 0) throw std::runtime_error("ds41: positioned read failed or hit EOF");
        done += static_cast<size_t>(r);
    }
}

float round_bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return x;  // preserve NaN
    u += 0x7FFFu + ((u >> 16) & 1u);
    u &= 0xFFFF0000u;
    float y;
    std::memcpy(&y, &u, sizeof(y));
    return y;
}

}  // namespace

void ds41_engram_hash_step(const Ds41Config & cfg, int32_t tok, const std::vector<int32_t> & prev,
                           std::vector<int64_t> & out) {
    const size_t n_modules = cfg.engram_layers.size();
    const int cols = cfg.engram_cols;
    out.assign(n_modules * static_cast<size_t>(cols), -1);
    if (n_modules == 0) return;

    const int ngram = cfg.engram_ngram_size;
    const int heads = cfg.engram_heads_per_ngram;
    const uint64_t pad_mapped = static_cast<uint64_t>(cfg.engram_token_map[static_cast<size_t>(cfg.engram_pad_token_id)]);
    auto map_tok = [&](int32_t t) -> int32_t {
        if (t < 0 || static_cast<size_t>(t) >= cfg.engram_token_map.size()) return -1;
        return cfg.engram_token_map[static_cast<size_t>(t)];
    };

    std::vector<uint64_t> toks(static_cast<size_t>(ngram), pad_mapped);
    bool blocked = false;
    for (int s = 0; s < ngram; ++s) {
        int32_t raw = -1;
        if (s == 0) {
            raw = tok;
        } else if (static_cast<size_t>(s) <= prev.size()) {
            raw = prev[prev.size() - static_cast<size_t>(s)];
        } else {
            blocked = true;
        }
        const int32_t mapped = blocked ? -1 : map_tok(raw);
        if (mapped < 0) blocked = true;
        toks[static_cast<size_t>(s)] = blocked ? pad_mapped : static_cast<uint64_t>(mapped);
    }

    for (size_t e = 0; e < n_modules; ++e) {
        const uint64_t * mult = cfg.engram_multipliers.data() + e * static_cast<size_t>(ngram);
        const uint64_t * offs = cfg.engram_head_offsets.data() + e * static_cast<size_t>(cols);
        const uint64_t * prms = cfg.engram_head_primes.data() + e * static_cast<size_t>(cols);
        uint64_t rolling = toks[0] * mult[0];
        for (int n = 1; n < ngram; ++n) {
            rolling ^= (toks[static_cast<size_t>(n)] * mult[static_cast<size_t>(n)]);
            for (int h = 0; h < heads; ++h) {
                const size_t col = static_cast<size_t>((n - 1) * heads + h);
                out[e * static_cast<size_t>(cols) + col] = static_cast<int64_t>((rolling % prms[col]) + offs[col]);
            }
        }
    }
}

std::vector<int64_t> ds41_engram_hash_sequence(const Ds41Config & cfg, const std::vector<int32_t> & tokens) {
    const size_t n_modules = cfg.engram_layers.size();
    const size_t cols = static_cast<size_t>(cfg.engram_cols);
    const size_t T = tokens.size();
    std::vector<int64_t> out(n_modules * T * cols, -1);
    if (n_modules == 0 || cols == 0 || T == 0) return out;

    std::vector<int32_t> prev;
    std::vector<int64_t> step_out;
    for (size_t t = 0; t < T; ++t) {
        prev.clear();
        const size_t lookback = std::min(t, static_cast<size_t>(cfg.engram_ngram_size - 1));
        for (size_t k = lookback; k > 0; --k) prev.push_back(tokens[t - k]);
        ds41_engram_hash_step(cfg, tokens[t], prev, step_out);
        for (size_t e = 0; e < n_modules; ++e) {
            const int64_t * src = step_out.data() + e * cols;
            int64_t * dst = out.data() + (e * T + t) * cols;
            std::memcpy(dst, src, cols * sizeof(int64_t));
        }
    }
    return out;
}

void Ds41RowReader::open(const GgufFile & g, const std::string & tensor_name) {
    file_.reset();
    gather_ = nullptr;
    const auto it = g.tensors.find(tensor_name);
    if (it == g.tensors.end())
        throw std::runtime_error("ds41: missing tensor " + tensor_name);
    const GgufTensor & t = it->second;
    if (t.ne.size() != 2 || t.ne[0] == 0)
        throw std::runtime_error("ds41: tensor " + tensor_name + " must be 2-D for row reads");
    type_ = t.type;
    cols_ = int(t.ne[0]);
    num_rows_ = static_cast<int64_t>(t.ne[1]);
    if (t.gather) {
        gather_ = t.gather;
        base_offset_ = 0;
        row_bytes_ = 0;
        return;
    }
    if (t.built())
        throw std::runtime_error("ds41: virtual tensor " + tensor_name + " must provide a row-gather callback");
    uint64_t blk = 0, bpb = 0;
    if (!gguf_block_layout(t.type, blk, bpb) || t.ne[0] % blk != 0)
        throw std::runtime_error("ds41: unsupported dtype " + std::to_string(t.type) + " for " + tensor_name);

    row_bytes_ = (t.ne[0] / blk) * bpb;
    const std::string & fpath = t.file.empty() ? g.path : t.file;
    file_ = std::make_unique<os::ReadFile>(fpath);
    if (!file_->ok())
        throw std::runtime_error("ds41: cannot open " + fpath + " for " + tensor_name);
    base_offset_ = t.offset;
}

void Ds41RowReader::gather_f32(const int64_t * rows, size_t count, float * dst, bool bf16_round) const {
    if (count == 0) return;
    if (!is_open()) throw std::runtime_error("ds41: row reader not opened");

    if (gather_) {
        std::vector<uint64_t> valid_rows;
        std::vector<size_t> valid_pos;
        valid_rows.reserve(count);
        valid_pos.reserve(count);
        for (size_t i = 0; i < count; ++i) {
            const int64_t r = rows[i];
            if (r < 0) {
                std::fill(dst + i * static_cast<size_t>(cols_), dst + (i + 1) * static_cast<size_t>(cols_), 0.0f);
                continue;
            }
            if (r >= num_rows_)
                throw std::runtime_error("ds41: row index " + std::to_string(r) + " out of bounds (" +
                                         std::to_string(num_rows_) + ")");
            valid_rows.push_back(static_cast<uint64_t>(r));
            valid_pos.push_back(i);
        }
        if (!valid_rows.empty()) {
            std::vector<float> tmp(valid_rows.size() * static_cast<size_t>(cols_));
            gather_(valid_rows, tmp.data());
            for (size_t k = 0; k < valid_pos.size(); ++k) {
                float * out = dst + valid_pos[k] * static_cast<size_t>(cols_);
                const float * src = tmp.data() + k * static_cast<size_t>(cols_);
                if (bf16_round) {
                    for (int j = 0; j < cols_; ++j) out[j] = round_bf16(src[j]);
                } else {
                    std::memcpy(out, src, static_cast<size_t>(cols_) * sizeof(float));
                }
            }
        }
        return;
    }

    for (size_t i = 0; i < count; ++i) {
        if (rows[i] >= num_rows_)
            throw std::runtime_error("ds41: row index " + std::to_string(rows[i]) + " out of bounds (" +
                                     std::to_string(num_rows_) + ")");
    }

    // Zero-allocation fast path for single-row decode / DSpark anchor gathers.
    if (count == 1) {
        const int64_t r = rows[0];
        if (r < 0) {
            std::fill(dst, dst + cols_, 0.0f);
            return;
        }
        alignas(16) uint8_t stack_buf[16384];
        std::vector<uint8_t> heap_buf;
        uint8_t * raw_ptr = stack_buf;
        if (row_bytes_ > sizeof(stack_buf)) {
            heap_buf.resize(static_cast<size_t>(row_bytes_));
            raw_ptr = heap_buf.data();
        }
        const uint64_t off = base_offset_ + static_cast<uint64_t>(r) * row_bytes_;
        read_exact(*file_, raw_ptr, static_cast<size_t>(row_bytes_), off);
        dequantize_host_rows(type_, raw_ptr, dst, 1, cols_);
        if (bf16_round) {
            for (int j = 0; j < cols_; ++j) dst[j] = round_bf16(dst[j]);
        }
        return;
    }

    std::vector<size_t> order(count);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return rows[a] < rows[b]; });

    auto process_range = [&](size_t lo, size_t hi) {
        std::vector<uint8_t> raw(static_cast<size_t>(row_bytes_));
        int64_t prev_r = -2;
        const float * prev_out = nullptr;
        for (size_t k = lo; k < hi; ++k) {
            const size_t idx = order[k];
            const int64_t r = rows[idx];
            float * out = dst + idx * static_cast<size_t>(cols_);
            if (r < 0) {
                std::fill(out, out + cols_, 0.0f);
                continue;
            }
            if (r == prev_r && prev_out) {
                std::memcpy(out, prev_out, static_cast<size_t>(cols_) * sizeof(float));
                continue;
            }
            const uint64_t off = base_offset_ + static_cast<uint64_t>(r) * row_bytes_;
            read_exact(*file_, raw.data(), static_cast<size_t>(row_bytes_), off);
            dequantize_host_rows(type_, raw.data(), out, 1, cols_);
            if (bf16_round) {
                for (int j = 0; j < cols_; ++j) out[j] = round_bf16(out[j]);
            }
            prev_r = r;
            prev_out = out;
        }
    };

    const unsigned hw = std::thread::hardware_concurrency();
    const size_t nthreads = count >= 256 ? std::min<size_t>(8, std::max<size_t>(1, hw ? hw / 2 : 4)) : 1;
    if (nthreads <= 1) {
        process_range(0, count);
        return;
    }
    std::exception_ptr err;
    std::mutex err_mu;
    auto run_slice = [&](size_t lo, size_t hi) {
        try {
            process_range(lo, hi);
        } catch (...) {
            std::lock_guard<std::mutex> lk(err_mu);
            if (!err) err = std::current_exception();
        }
    };
    struct AutoJoin {
        std::vector<std::thread> threads;
        ~AutoJoin() {
            for (auto & th : threads) if (th.joinable()) th.join();
        }
    } pool;
    pool.threads.reserve(nthreads - 1);
    for (size_t tid = 1; tid < nthreads; ++tid) {
        const size_t lo = (count * tid) / nthreads;
        const size_t hi = (count * (tid + 1)) / nthreads;
        pool.threads.emplace_back(run_slice, lo, hi);
    }
    run_slice(0, count / nthreads);
    for (auto & th : pool.threads) th.join();
    if (err) std::rethrow_exception(err);
}

}  // namespace tqllm
