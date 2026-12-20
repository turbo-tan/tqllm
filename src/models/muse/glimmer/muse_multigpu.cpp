// In-process multi-GPU layer split planning, KV bit-width parsing, and cross-GPU activation/feature transfers for MuseEngine.
#include "muse_engine.hpp"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace tqllm {
namespace muse_detail {
namespace {

int parse_single_kv_token(const std::string & tok, const std::string & full) {
    if (tok == "bf16" || tok == "f16") return 16;
    if (tok == "q8" || tok == "q8_0") return 8;
    if (tok == "q4" || tok == "q4_0") return 4;
    throw std::runtime_error("muse: unsupported KV format '" + full +
                             "' (supported via -ctk/-ctv/--kv: bf16, q8 / q8_0, q4 / q4_0, and mixed e.g. q8/q4)");
}

size_t kv_plane_bytes_per_pos(int bits, uint32_t n_head_kv, uint32_t hd) {
    if (bits == 8) return size_t(n_head_kv) * (128u + 8u);
    if (bits == 4) return size_t(n_head_kv) * (64u + 8u);
    return size_t(n_head_kv) * size_t(hd) * 2u;
}

uint64_t estimate_tensor_bytes(const GgufTensor & t) {
    if (t.bytes > 0) return t.bytes;
    uint64_t elems = 1;
    for (uint64_t d : t.ne) elems *= d;
    uint64_t blk_elems = 0, blk_bytes = 0;
    if (gguf_block_layout(t.type, blk_elems, blk_bytes) && blk_elems > 0) {
        return ((elems + blk_elems - 1) / blk_elems) * blk_bytes;
    }
    return elems * 2u;
}

}  // namespace

ScopedRank::ScopedRank(MuseEngine & e, int r) : eng(e), prev_rank(e.active_rank_) {
    const int target = e.devs_.at(size_t(r)).dev;
    if (cudaGetDevice(&prev_dev) == cudaSuccess && prev_dev != target) {
        ck(cudaSetDevice(target));
        restore = true;
    }
    e.active_rank_ = r;
}

ScopedRank::~ScopedRank() {
    eng.active_rank_ = prev_rank;
    if (restore && prev_dev >= 0) {
        (void) cudaSetDevice(prev_dev);
    }
}

void MuseEngine::plan_devices_and_kv(const GgufFile & f, const std::string & draft) {
    int dev0 = 0;
    ck(cudaGetDevice(&dev0));
    cudaDeviceProp prop0{};
    ck(cudaGetDeviceProperties(&prop0, dev0));
    if (prop0.major < 7) {
        throw std::runtime_error("muse: requires compute capability 7.0 or newer");
    }

    const uint32_t n_global_layers = hp.global_layer_count();
    const size_t KD = hp.kv_dim();
    const size_t global_kv_bf16_bytes = size_t(n_global_layers) * size_t(context_) * KD * 4u;

    if (kv_format_opt_.empty()) {
        if (hp.n_embd_head_k == 128 && global_kv_bf16_bytes > (4ULL << 30) && prop0.major >= 8) {
            k_bits_ = 4;
            v_bits_ = 4;
        } else {
            k_bits_ = 16;
            v_bits_ = 16;
        }
    } else {
        const size_t slash = kv_format_opt_.find('/');
        if (slash == std::string::npos) {
            k_bits_ = parse_single_kv_token(kv_format_opt_, kv_format_opt_);
            v_bits_ = k_bits_;
        } else {
            k_bits_ = parse_single_kv_token(kv_format_opt_.substr(0, slash), kv_format_opt_);
            v_bits_ = parse_single_kv_token(kv_format_opt_.substr(slash + 1), kv_format_opt_);
        }
        if ((k_bits_ != 16 || v_bits_ != 16) && hp.n_embd_head_k != 128) {
            throw std::runtime_error("muse: KV format '" + kv_format_opt_ +
                                     "' requires head_dim=128 on sm_80+ (use -ctk bf16 -ctv bf16)");
        }
    }

    const uint32_t est_ring = (hp.n_embd_head_k == 128 && hp.n_swa > 0)
        ? muse_swa_ring_size(hp.n_swa, context_, 1024u)
        : context_;

    std::vector<uint64_t> layer_cost(hp.n_layer, 0);
    uint64_t embd_bytes = 0;
    uint64_t head_bytes = 0;
    for (const auto & kv : f.tensors) {
        const std::string & name = kv.first;
        const uint64_t tb = estimate_tensor_bytes(kv.second);
        if (name.rfind("blk.", 0) == 0) {
            const size_t dot = name.find('.', 4);
            if (dot != std::string::npos) {
                const uint32_t l = static_cast<uint32_t>(std::stoul(name.substr(4, dot - 4)));
                if (l < hp.n_layer) {
                    layer_cost[l] += tb;
                }
            }
        } else if (name == "token_embd.weight") {
            embd_bytes = tb;
        } else if (name == "output.weight") {
            head_bytes = tb;
        }
    }
    for (uint32_t l = 0; l < hp.n_layer; ++l) {
        const bool is_swa = hp.is_swa(l);
        const uint64_t pos_cap = is_swa ? est_ring : context_;
        const uint64_t kv_l = is_swa
            ? (2ULL * pos_cap * KD * 2ULL)
            : (pos_cap * uint64_t(kv_plane_bytes_per_pos(k_bits_, hp.n_head_kv, hp.n_embd_head_k) +
                                  kv_plane_bytes_per_pos(v_bits_, hp.n_head_kv, hp.n_embd_head_k)));
        layer_cost[l] += kv_l;
    }

    uint64_t draft_est_bytes = 0;
    if (!draft.empty()) {
        std::error_code ec;
        const uint64_t fs = std::filesystem::exists(draft, ec) ? std::filesystem::file_size(draft, ec) : 0;
        draft_est_bytes = (fs > 0 ? fs : (2560ULL << 20)) + (512ULL << 20);
    }

    std::vector<int> chosen_devs;
    if (!device_override_.empty()) {
        chosen_devs = device_override_;
    } else {
        int visible = 0;
        if (cudaGetDeviceCount(&visible) != cudaSuccess) {
            (void) cudaGetLastError();
            visible = 1;
        }
        size_t free0 = 0, total0 = 0;
        ck(cudaMemGetInfo(&free0, &total0));
        uint64_t total_layers_cost = 0;
        for (uint64_t c : layer_cost) total_layers_cost += c;
        const uint64_t single_need = total_layers_cost + embd_bytes + head_bytes + draft_est_bytes + (1280ULL << 20);

        if (split_layers_ || !split_at_.empty()) {
            if (hp.n_layer < 2) {
                chosen_devs = {dev0};
            } else {
                const int world = std::min<int>(inproc_split_world(visible, split_at_.size()), int(hp.n_layer));
                for (int r = 0; r < world; ++r) chosen_devs.push_back(r);
            }
        } else if (visible >= 2 && hp.n_layer >= 2 && single_need > uint64_t(free0)) {
            const int max_w = std::min({visible, kMaxSplitRanks, int(hp.n_layer)});
            int chosen_w = max_w;
            uint64_t cum_free = 0;
            for (int r = 0; r < max_w; ++r) {
                ck(cudaSetDevice(r));
                size_t fr = 0, tr = 0;
                ck(cudaMemGetInfo(&fr, &tr));
                cum_free += uint64_t(fr);
                if (r >= 1 && cum_free >= single_need + uint64_t(r) * (768ULL << 20)) {
                    chosen_w = r + 1;
                    break;
                }
            }
            ck(cudaSetDevice(dev0));
            for (int r = 0; r < chosen_w; ++r) chosen_devs.push_back(r);
            std::fprintf(stderr, "[muse] auto --split layer across %d GPUs (estimated %.2f GiB > single-GPU %.2f GiB free)\n",
                         chosen_w, double(single_need) / double(1ULL << 30), double(free0) / double(1ULL << 30));
        } else {
            chosen_devs = {dev0};
        }
    }

    const int W = int(chosen_devs.size());
    devs_.resize(size_t(W));
    std::vector<size_t> dev_free(size_t(W), 0);
    std::map<int, int> dev_dup_count;
    for (int d : chosen_devs) ++dev_dup_count[d];
    const bool allow_volta_kv = (W == 1);

    for (int r = 0; r < W; ++r) {
        const int d = chosen_devs[size_t(r)];
        devs_[size_t(r)].dev = d;
        ck(cudaSetDevice(d));
        cudaDeviceProp prop{};
        ck(cudaGetDeviceProperties(&prop, d));
        if (prop.major < 7) {
            throw std::runtime_error("muse: GPU " + std::to_string(d) + " requires compute capability 7.0+");
        }
        const bool volta_kv_trial = allow_volta_kv && prop.major == 7 && prop.minor == 0;
        if ((k_bits_ != 16 || v_bits_ != 16) && prop.major < 8 && !volta_kv_trial) {
            throw std::runtime_error("muse: KV format '" + kv_format_opt_ +
                                     "' requires head_dim=128 on sm_80+ (use -ctk bf16 -ctv bf16)");
        }
        size_t fr = 0, tr = 0;
        ck(cudaMemGetInfo(&fr, &tr));
        dev_free[size_t(r)] = fr / size_t(std::max(1, dev_dup_count[d]));

        ck(cudaStreamCreateWithFlags(&devs_[size_t(r)].stream, cudaStreamNonBlocking));
        cb(cublasCreate(&devs_[size_t(r)].blas));
        cb(cublasSetStream(devs_[size_t(r)].blas, devs_[size_t(r)].stream));
        cb(cublasSetMathMode(devs_[size_t(r)].blas, CUBLAS_TENSOR_OP_MATH));
        ck(cudaEventCreateWithFlags(&devs_[size_t(r)].ready_ev, cudaEventDisableTiming));
        ck(cudaEventCreateWithFlags(&devs_[size_t(r)].done_ev, cudaEventDisableTiming));
    }

    for (int i = 0; i < W; ++i) {
        for (int j = 0; j < W; ++j) {
            if (chosen_devs[size_t(i)] == chosen_devs[size_t(j)]) continue;
            int can = 0;
            if (cudaDeviceCanAccessPeer(&can, chosen_devs[size_t(i)], chosen_devs[size_t(j)]) == cudaSuccess && can) {
                ck(cudaSetDevice(chosen_devs[size_t(i)]));
                const cudaError_t pe = cudaDeviceEnablePeerAccess(chosen_devs[size_t(j)], 0);
                if (pe != cudaSuccess) (void) cudaGetLastError();
            } else {
                (void) cudaGetLastError();
            }
        }
    }
    ck(cudaSetDevice(chosen_devs[0]));
    active_rank_ = 0;

    std::vector<LayerRange> ranges;
    if (W == 1) {
        ranges.push_back({0u, hp.n_layer});
    } else if (!split_at_.empty()) {
        ranges = split_ranges(hp.n_layer, W, split_at_);
    } else {
        std::vector<uint64_t> budget(size_t(W), 0);
        for (int r = 0; r < W; ++r) {
            uint64_t fixed = (768ULL << 20);
            if (r == 0) fixed += embd_bytes;
            if (r == W - 1) fixed += head_bytes + draft_est_bytes + (256ULL << 20);
            const uint64_t fr = uint64_t(dev_free[size_t(r)]);
            budget[size_t(r)] = (fr > fixed + (256ULL << 20)) ? (fr - fixed) : (256ULL << 20);
        }
        const auto bounds = bounds_by_budget(layer_cost, budget);
        ranges = split_ranges(hp.n_layer, W, bounds);
    }

    layer_rank_.assign(hp.n_layer, 0);
    for (int r = 0; r < W; ++r) {
        devs_[size_t(r)].range = ranges[size_t(r)];
        for (uint32_t l = ranges[size_t(r)].lo; l < ranges[size_t(r)].hi; ++l) {
            layer_rank_[l] = r;
        }
    }

    if (W > 1) {
        std::fprintf(stderr, "[muse] in-process layer split across %d GPUs:", W);
        for (int r = 0; r < W; ++r) {
            std::fprintf(stderr, " rank%d=GPU%d[%u..%u)", r, devs_[size_t(r)].dev,
                         devs_[size_t(r)].range.lo, devs_[size_t(r)].range.hi);
        }
        std::fprintf(stderr, "\n");
    }
}

void MuseEngine::copy_rank_to_rank(int src_r, const void * src_ptr, int dst_r, void * dst_ptr, size_t bytes) {
    if (bytes == 0 || src_r == dst_r) return;
    {
        ScopedRank s0(*this, src_r);
        ck(cudaEventRecord(cur().ready_ev, cur().stream));
    }
    {
        ScopedRank s1(*this, dst_r);
        ck(cudaStreamWaitEvent(cur().stream, devs_[size_t(src_r)].ready_ev, 0));
        if (devs_[size_t(dst_r)].dev == devs_[size_t(src_r)].dev) {
            ck(cudaMemcpyAsync(dst_ptr, src_ptr, bytes, cudaMemcpyDeviceToDevice, cur().stream));
        } else {
            ck(cudaMemcpyPeerAsync(dst_ptr, devs_[size_t(dst_r)].dev,
                                   src_ptr, devs_[size_t(src_r)].dev, bytes, cur().stream));
        }
        ck(cudaEventRecord(cur().done_ev, cur().stream));
    }
    {
        ScopedRank s0(*this, src_r);
        ck(cudaStreamWaitEvent(cur().stream, devs_[size_t(dst_r)].done_ev, 0));
    }
}

void MuseEngine::gather_remote_dflash_features(int n) {
    const int last = last_rank();
    if (last <= 0 || !drafter_ || total_remote_taps_ <= 0) return;
    const size_t H = size_t(hp.n_embd);
    const size_t F = size_t(drafter_->features());
    const size_t row_bytes = H * sizeof(bf16);
    size_t rem_idx = 0;

    for (int r = 0; r < last; ++r) {
        const auto & taps = devs_[size_t(r)].local_tap_layers;
        if (taps.empty()) continue;
        {
            ScopedRank sr(*this, r);
            ck(cudaEventRecord(cur().ready_ev, cur().stream));
        }
        {
            ScopedRank sl(*this, last);
            ck(cudaStreamWaitEvent(cur().stream, devs_[size_t(r)].ready_ev, 0));
            for (size_t t = 0; t < taps.size(); ++t) {
                const uint32_t l = taps[t];
                const int fslot = feat_slot_[l];
                const bf16 * src = devs_[size_t(r)].feat_stage.as<bf16>() + t * size_t(rows_) * H;
                bf16 * recv = feat_recv_.as<bf16>() + rem_idx * size_t(rows_) * H;
                if (devs_[size_t(last)].dev == devs_[size_t(r)].dev) {
                    ck(cudaMemcpyAsync(recv, src, size_t(n) * row_bytes, cudaMemcpyDeviceToDevice, cur().stream));
                } else {
                    ck(cudaMemcpyPeerAsync(recv, devs_[size_t(last)].dev,
                                           src, devs_[size_t(r)].dev, size_t(n) * row_bytes, cur().stream));
                }
                ck(cudaMemcpy2DAsync(feat_.as<bf16>() + size_t(fslot) * H, F * sizeof(bf16),
                                     recv, row_bytes, row_bytes, size_t(n),
                                     cudaMemcpyDeviceToDevice, cur().stream));
                ++rem_idx;
            }
            ck(cudaEventRecord(cur().done_ev, cur().stream));
        }
        {
            ScopedRank sr(*this, r);
            ck(cudaStreamWaitEvent(cur().stream, devs_[size_t(last)].done_ev, 0));
        }
    }
}

}  // namespace muse_detail
}  // namespace tqllm
