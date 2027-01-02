// In-process multi-GPU layer split planning, KV bit-width parsing, and cross-GPU activation/feature transfers for MuseEngine.
#include "debug.hpp"
#include "dequant.hpp"
#include "device_code.hpp"
#include "device_free_cuda.hpp"
#include "env_flags.hpp"
#include "kv_names.hpp"
#include "muse_engine.hpp"
#include "tp_comm.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <map>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace tqllm {
namespace muse_detail {
namespace {

uint16_t f32_to_bf16_host(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

int parse_single_kv_token(std::string_view tok, const std::string & full) {
    const std::string c = canonical_kv_side(tok);
    if (c == "bf16") return 16;
    if (c == "q8") return 8;
    if (c == "q4") return 4;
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
    const size_t global_kv_bf16_bytes = size_t(n_global_layers) * size_t(context_) * KD * 4u * size_t(slots_);
    const bool has_vmm0 = MuseVmmBuffer::vmm_supported(dev0);

    // Step 1: resolve prefill/kernel/transport policy flags early; defer auto-Q4 KV until chosen_devs are known.
    exact_policy_ = muse_resolve_exact_policy(
        exact_, exact_strict_, prefill_int8_, prefill_fp8_,
        /*kv_auto_empty=*/false, /*vmm_bf16_fits=*/true,
        hp.n_embd_head_k == 128, 0u, prop0.major);
    if (kv_format_opt_.empty()) {
        k_bits_ = 16;
        v_bits_ = 16;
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

    std::vector<uint64_t> layer_base_cost(hp.n_layer, 0);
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
                    layer_base_cost[l] += tb;
                }
            }
        } else if (name == "token_embd.weight") {
            embd_bytes = muse_has_native_embed_type(kv.second.type)
                ? tb
                : uint64_t(hp.vocab_size) * uint64_t(hp.n_embd) * 2ULL;
        } else if (name == "output.weight") {
            head_bytes = tb;
        }
    }
    std::vector<uint64_t> layer_cost(hp.n_layer, 0);
    std::vector<uint64_t> layer_cost_full(hp.n_layer, 0);
    auto fill_layer_costs = [&](int kb, int vb, bool vmm_on) {
        layer_cost = layer_base_cost;
        layer_cost_full = layer_base_cost;
        const uint64_t initial_global_pos = vmm_on ? std::min<uint64_t>(context_, 65536ULL) : uint64_t(context_);
        const uint64_t global_tok_b = uint64_t(kv_plane_bytes_per_pos(kb, hp.n_head_kv, hp.n_embd_head_k) +
                                               kv_plane_bytes_per_pos(vb, hp.n_head_kv, hp.n_embd_head_k));
        for (uint32_t l = 0; l < hp.n_layer; ++l) {
            const bool is_swa = hp.is_swa(l);
            const uint64_t kv_l = is_swa ? (2ULL * est_ring * KD * 2ULL) : (initial_global_pos * global_tok_b);
            const uint64_t kv_l_full = is_swa ? kv_l : (uint64_t(context_) * global_tok_b);
            layer_cost[l] += kv_l * uint64_t(slots_);
            layer_cost_full[l] += kv_l_full * uint64_t(slots_);
        }
    };
    fill_layer_costs(k_bits_, v_bits_, has_vmm0);

    uint64_t draft_est_bytes = 0;
    if (!draft.empty()) {
        std::error_code ec;
        uint64_t fs = 0;
        if (std::filesystem::is_regular_file(draft, ec)) {
            fs = std::filesystem::file_size(draft, ec);
        } else if (std::filesystem::is_directory(draft, ec)) {
            for (const auto & ent : std::filesystem::directory_iterator(draft, ec)) {
                if (ent.is_regular_file(ec) && ent.path().extension() == ".safetensors") {
                    fs += ent.file_size(ec);
                }
            }
        }
        draft_est_bytes = (fs > 0 ? fs : (2560ULL << 20)) + (512ULL << 20);
    }

    // --qsa-from runs on one GPU with one slot (qsa_open)
    uint64_t qsa_bytes = 0;
    if (qsa_from_opt_ > 0 && slots_ == 1 && !split_tp_ && hp.n_embd_head_k == 128 && (hp.n_embd % 256u) == 0u) {
        const char * side = debug_cstr("muse_qsa");
        const bool in_side_file = side && *side;
        bool in_model = false;
        for (const auto & kv : f.tensors) in_model = in_model || kv.first.find(".indexer.") != std::string::npos;
        if (in_side_file || in_model) {
            qsa_bytes = muse_qsa_plan_bytes(n_global_layers, context_, kMaxVerifyN, MuseQsaRule{}.width());
            if (in_side_file) qsa_bytes += uint64_t(n_global_layers) * 640ull * hp.n_embd * 2ull;
        }
    }

    if (split_layers_ && split_tp_) {
        throw std::invalid_argument("muse: --split layer and --split tp are mutually exclusive");
    }
    if (slots_ > 1 && split_tp_) {
        throw std::invalid_argument("muse: --split tp currently supports --np 1");
    }

    uint64_t total_layers_cost = 0;
    uint64_t total_layers_cost_full = 0;
    for (uint64_t c : layer_cost) total_layers_cost += c;
    for (uint64_t c : layer_cost_full) total_layers_cost_full += c;

    std::vector<int> chosen_devs;
    if (split_tp_) {
        if (!can_tp2(f)) {
            throw std::runtime_error("muse: model dimensions or tensor block layout are not divisible for --split tp (TP=2)");
        }
        if (!device_override_.empty()) {
            if (device_override_.size() != 2u) {
                throw std::invalid_argument("muse: --split tp device_override requires exactly 2 device ids");
            }
            chosen_devs = device_override_;
        } else {
            int visible = 0;
            if (cudaGetDeviceCount(&visible) != cudaSuccess || visible < 2) {
                (void) cudaGetLastError();
                throw std::runtime_error("muse: --split tp requires at least 2 visible CUDA GPUs");
            }
            chosen_devs = {0, 1};
        }
        tp_mode_ = true;
    } else if (!device_override_.empty()) {
        chosen_devs = device_override_;
    } else {
        int visible = 0;
        if (cudaGetDeviceCount(&visible) != cudaSuccess) {
            (void) cudaGetLastError();
            visible = 1;
        }
        const size_t free0 = tqllm::driver_free_bytes();
        const uint64_t single_need_with_embd =
            total_layers_cost + embd_bytes + head_bytes + draft_est_bytes + qsa_bytes + (1280ULL << 20);
        const uint64_t single_need_full_with_embd =
            total_layers_cost_full + embd_bytes + head_bytes + draft_est_bytes + qsa_bytes + (1280ULL << 20);
        uint64_t single_est_need = single_need_with_embd;
        const bool fits_single_gpu = muse_fits_vram_with_embed_host(
            embed_host_opt_, prop0.integrated != 0, prop0.canMapHostMemory != 0,
            embd_bytes, single_need_with_embd, single_need_full_with_embd,
            uint64_t(free0), &single_est_need);

        if (split_layers_ || !split_at_.empty()) {
            if (hp.n_layer < 2) {
                chosen_devs = {dev0};
            } else {
                const int world = std::min<int>(inproc_split_world(visible, split_at_.size()), int(hp.n_layer));
                for (int r = 0; r < world; ++r) chosen_devs.push_back(r);
            }
        } else {
            bool auto_tp = false;
            if (slots_ == 1 && visible >= 2 && hp.n_embd >= 2048u && can_tp2(f)) {
                cudaDeviceProp prop_g0{}, prop1{};
                if (cudaGetDeviceProperties(&prop_g0, 0) == cudaSuccess &&
                    cudaGetDeviceProperties(&prop1, 1) == cudaSuccess &&
                    prop_g0.major >= 8 &&
                    prop1.major == prop_g0.major && prop1.minor == prop_g0.minor &&
                    std::strcmp(prop_g0.name, prop1.name) == 0) {
                    ck(cudaSetDevice(0));
                    const size_t fr0 = tqllm::driver_free_bytes();
                    ck(cudaSetDevice(1));
                    const size_t fr1 = tqllm::driver_free_bytes();
                    ck(cudaSetDevice(dev0));
                    const uint64_t tp_need_with_embd = (total_layers_cost_full + head_bytes) / 2ULL +
                                                       embd_bytes + draft_est_bytes + (1280ULL << 20);
                    const uint64_t tp_min_free = std::min(uint64_t(fr0), uint64_t(fr1));
                    const bool tp_can_map = (prop_g0.canMapHostMemory != 0 && prop1.canMapHostMemory != 0);
                    const bool tp_host_ok = tp_can_map && muse_should_embed_on_host(
                        embed_host_opt_, (prop_g0.integrated != 0 || prop1.integrated != 0),
                        tp_can_map, embd_bytes, tp_need_with_embd, tp_min_free);
                    const uint64_t tp_need = tp_host_ok ? (tp_need_with_embd - embd_bytes) : tp_need_with_embd;
                    if (tp_min_free >= tp_need) {
                        chosen_devs = {0, 1};
                        tp_mode_ = true;
                        auto_tp = true;
                        std::fprintf(stderr, "[muse] auto --split tp across 2x %s (GPU 0, GPU 1)\n", prop_g0.name);
                    }
                } else {
                    (void) cudaGetLastError();
                }
            }
            if (!auto_tp) {
                if (visible >= 2 && hp.n_layer >= 2 && !fits_single_gpu) {
                    cudaDeviceProp prop_r0{};
                    const bool has_r0_prop = (cudaGetDeviceProperties(&prop_r0, 0) == cudaSuccess);
                    if (!has_r0_prop) (void) cudaGetLastError();
                    const int max_w = std::min({visible, kMaxSplitRanks, int(hp.n_layer)});
                    int chosen_w = max_w;
                    uint64_t cum_free = 0;
                    for (int r = 0; r < max_w; ++r) {
                        ck(cudaSetDevice(r));
                        cum_free += uint64_t(tqllm::driver_free_bytes());
                        if (r >= 1) {
                            const uint64_t split_extra = uint64_t(r) * (768ULL << 20);
                            if (muse_fits_vram_with_embed_host(
                                    embed_host_opt_, has_r0_prop && (prop_r0.integrated != 0),
                                    has_r0_prop && (prop_r0.canMapHostMemory != 0),
                                    embd_bytes, single_need_with_embd + split_extra,
                                    single_need_full_with_embd + split_extra, cum_free)) {
                                chosen_w = r + 1;
                                break;
                            }
                        }
                    }
                    ck(cudaSetDevice(dev0));
                    for (int r = 0; r < chosen_w; ++r) chosen_devs.push_back(r);
                    std::fprintf(stderr, "[muse] auto --split layer across %d GPUs (estimated %.2f GiB > single-GPU %.2f GiB free)\n",
                                 chosen_w, double(single_est_need) / double(1ULL << 30), double(free0) / double(1ULL << 30));
                } else {
                    chosen_devs = {dev0};
                }
            }
        }
    }

    const int W = int(chosen_devs.size());
    tqllm::require_gpu_code(chosen_devs);  // cards the automatic split picked, before their weights are read
    if (W != 1 || tp_mode_) image_bytes_ = 0;
    devs_.resize(size_t(W));
    std::vector<size_t> dev_free(size_t(W), 0);
    std::map<int, int> dev_dup_count;
    for (int d : chosen_devs) ++dev_dup_count[d];
    const bool allow_volta_kv = (W == 1);
    bool any_integrated = false;
    bool all_can_map = true;
    bool rank0_integrated = false;
    bool rank0_can_map = true;

    std::vector<int> rank_major(size_t(W), 0);
    std::vector<int> rank_minor(size_t(W), 0);
    std::vector<bool> rank_has_vmm(size_t(W), true);
    std::vector<uint64_t> rank_total_bytes(size_t(W), 0);
    bool all_have_vmm = true;
    uint64_t min_total_bytes = ~0ULL;
    int min_cc_major = 99;

    for (int r = 0; r < W; ++r) {
        const int d = chosen_devs[size_t(r)];
        devs_[size_t(r)].dev = d;
        ck(cudaSetDevice(d));
        cudaDeviceProp prop{};
        ck(cudaGetDeviceProperties(&prop, d));
        rank_major[size_t(r)] = prop.major;
        rank_minor[size_t(r)] = prop.minor;
        if (prop.integrated) any_integrated = true;
        if (!prop.canMapHostMemory) all_can_map = false;
        if (r == 0) {
            rank0_integrated = (prop.integrated != 0);
            rank0_can_map = (prop.canMapHostMemory != 0);
        }
        if (prop.major < 7) {
            throw std::runtime_error("muse: GPU " + std::to_string(d) + " requires compute capability 7.0+");
        }
        min_cc_major = std::min(min_cc_major, prop.major);
        const bool vmm_d = MuseVmmBuffer::vmm_supported(d);
        rank_has_vmm[size_t(r)] = vmm_d;
        if (!vmm_d) all_have_vmm = false;
        size_t total_d = 0;
        const size_t free_d = tqllm::driver_free_bytes(&total_d);
        const size_t dup = size_t(std::max(1, dev_dup_count[d]));
        dev_free[size_t(r)] = free_d / dup;
        rank_total_bytes[size_t(r)] = uint64_t(total_d / dup);
        min_total_bytes = std::min(min_total_bytes, rank_total_bytes[size_t(r)]);
    }

    std::vector<LayerRange> ranges;
    if (!tp_mode_ && W == 1) {
        ranges.push_back({0u, hp.n_layer});
    } else if (!tp_mode_ && !split_at_.empty()) {
        ranges = split_ranges(hp.n_layer, W, split_at_);
    }

    // Step 2: evaluate auto-Q4 global KV / --exact strict refusal using actual chosen_devs and per-GPU KV size.
    auto resolve_kv_policy = [&](const std::vector<LayerRange> & rgs) {
        bool vmm_bf16_ok = all_have_vmm && min_total_bytes >= (48ULL << 30);
        std::vector<uint32_t> constrained_gl;
        if (!tp_mode_ && !rgs.empty()) {
            for (size_t r = 0; r < rgs.size(); ++r) {
                if (rank_has_vmm[r] && rank_total_bytes[r] >= (48ULL << 30)) continue;
                uint32_t gl = 0u;
                for (uint32_t l = rgs[r].lo; l < rgs[r].hi; ++l) {
                    if (!hp.is_swa(l)) ++gl;
                }
                constrained_gl.push_back(gl);
            }
            vmm_bf16_ok = constrained_gl.empty();
        }
        const uint64_t per_gpu_kv_bytes = vmm_bf16_ok
            ? 0u
            : muse_per_gpu_global_kv_bytes(uint64_t(global_kv_bf16_bytes), W, constrained_gl, n_global_layers);
        try {
            exact_policy_ = muse_resolve_exact_policy(
                exact_, exact_strict_, prefill_int8_, prefill_fp8_,
                kv_format_opt_.empty(), vmm_bf16_ok,
                hp.n_embd_head_k == 128, per_gpu_kv_bytes, min_cc_major);
        } catch (...) {
            (void) cudaSetDevice(dev0);
            throw;
        }
    };
    const int init_k_bits = k_bits_;
    const int init_v_bits = v_bits_;
    resolve_kv_policy(ranges);
    if (kv_format_opt_.empty()) {
        k_bits_ = v_bits_ = exact_policy_.auto_kv_q4 ? 4 : 16;
        if (exact_policy_.warn_auto_kv_q4) {
            std::fprintf(stderr, "tqserve: WARN --exact on: global KV cache forced to Q4-g32 by memory\n");
            note += "exact on: global KV cache forced to Q4-g32 by memory;";
        }
    }
    if (k_bits_ != init_k_bits || v_bits_ != init_v_bits || all_have_vmm != has_vmm0) {
        fill_layer_costs(k_bits_, v_bits_, all_have_vmm);
        total_layers_cost = 0;
        total_layers_cost_full = 0;
        for (uint64_t c : layer_cost) total_layers_cost += c;
        for (uint64_t c : layer_cost_full) total_layers_cost_full += c;
    }

    for (int r = 0; r < W; ++r) {
        const bool volta_kv_trial = allow_volta_kv && rank_major[size_t(r)] == 7 && rank_minor[size_t(r)] == 0;
        if ((k_bits_ != 16 || v_bits_ != 16) && rank_major[size_t(r)] < 8 && !volta_kv_trial) {
            throw std::runtime_error("muse: KV format '" + kv_format_opt_ +
                                     "' requires head_dim=128 on sm_80+ (use -ctk bf16 -ctv bf16)");
        }
        ck(cudaSetDevice(chosen_devs[size_t(r)]));
        ck(cudaStreamCreateWithFlags(&devs_[size_t(r)].stream, cudaStreamNonBlocking));
        cb(cublasCreate(&devs_[size_t(r)].blas));
        cb(cublasSetStream(devs_[size_t(r)].blas, devs_[size_t(r)].stream));
        cb(cublasSetMathMode(devs_[size_t(r)].blas, CUBLAS_TENSOR_OP_MATH));
        ck(cudaEventCreateWithFlags(&devs_[size_t(r)].ready_ev, cudaEventDisableTiming));
        ck(cudaEventCreateWithFlags(&devs_[size_t(r)].done_ev, cudaEventDisableTiming));
        ck(cudaEventCreateWithFlags(&devs_[size_t(r)].step_ev[0], cudaEventDisableTiming));
        ck(cudaEventCreateWithFlags(&devs_[size_t(r)].step_ev[1], cudaEventDisableTiming));
        ck(cudaEventCreateWithFlags(&devs_[size_t(r)].amax_ev[0], cudaEventDisableTiming));
        ck(cudaEventCreateWithFlags(&devs_[size_t(r)].amax_ev[1], cudaEventDisableTiming));
    }

    GraphCachePolicy gpol{};
    gpol.max_slots = 0;
    gpol.warmup_hits = 1;
    gpol.min_free_bytes = 256ULL << 20;
    for (int r = 0; r < W; ++r) {
        GraphRunnerHooks ghooks{};
        ghooks.tag = "muse";
        if (tp_mode_ && r == 0 && W > 1) {
            ghooks.aux_streams = {{devs_[1].stream, devs_[1].dev}};
        }
        devs_[size_t(r)].graph_runner.configure(gpol, std::move(ghooks));
    }

    bool all_peers_ok = true;
    for (int i = 0; i < W; ++i) {
        for (int j = 0; j < W; ++j) {
            if (chosen_devs[size_t(i)] == chosen_devs[size_t(j)]) continue;
            int can = 0;
            if (cudaDeviceCanAccessPeer(&can, chosen_devs[size_t(i)], chosen_devs[size_t(j)]) == cudaSuccess && can) {
                ck(cudaSetDevice(chosen_devs[size_t(i)]));
                const cudaError_t pe = cudaDeviceEnablePeerAccess(chosen_devs[size_t(j)], 0);
                if (pe != cudaSuccess && pe != cudaErrorPeerAccessAlreadyEnabled) {
                    (void) cudaGetLastError();
                    all_peers_ok = false;
                } else if (pe == cudaErrorPeerAccessAlreadyEnabled) {
                    (void) cudaGetLastError();
                }
            } else {
                (void) cudaGetLastError();
                all_peers_ok = false;
            }
        }
    }
    p2p_uva_ = tp_mode_ && all_peers_ok;
    ck(cudaSetDevice(chosen_devs[0]));
    active_rank_ = 0;

    // In TP=2 both ranks read token_embd directly; in 1-GPU and --split layer only rank 0 does.
    const bool embd_integrated = tp_mode_ ? any_integrated : rank0_integrated;
    const bool embd_can_map = tp_mode_ ? all_can_map : rank0_can_map;

    if (tp_mode_) {
        const uint64_t need_with_embd =
            (total_layers_cost_full + head_bytes) / 2ULL + embd_bytes + draft_est_bytes + (1280ULL << 20);
        const uint64_t avail_vram = std::min(uint64_t(dev_free[0]), uint64_t(dev_free[1]));
        embed_on_host_ = muse_should_embed_on_host(embed_host_opt_, embd_integrated, embd_can_map,
                                                   embd_bytes, need_with_embd, avail_vram);
    } else if (W == 1) {
        const uint64_t need_with_embd =
            total_layers_cost_full + embd_bytes + head_bytes + draft_est_bytes + qsa_bytes + (1280ULL << 20);
        embed_on_host_ = muse_should_embed_on_host(embed_host_opt_, embd_integrated, embd_can_map,
                                                   embd_bytes, need_with_embd, uint64_t(dev_free[0]));
        const uint64_t need = total_layers_cost + head_bytes + qsa_bytes + kMuseWorkBytes;
        const MuseImagePlan fit = muse_plan_images(embed_host_opt_, embd_integrated, embd_can_map, embed_on_host_, embd_bytes,
                                                   need, draft_est_bytes, image_bytes_, uint64_t(dev_free[0]));
        embed_on_host_ = fit.embed_on_host;
        skip_drafter_ = draft_est_bytes && !fit.drafter;
        if (skip_drafter_)
            std::fprintf(stderr, "muse: started without the drafter (-md): with images it does not fit on this card (%.1f GB free, "
                         "%.1f GB for the model, %.1f GB for an image, %.1f GB for the drafter); answers are written slower\n",
                         double(dev_free[0]) / 1e9, double(need + (embed_on_host_ ? 0 : embd_bytes)) / 1e9,
                         double(image_bytes_) / 1e9, double(draft_est_bytes) / 1e9);
    } else {
        const uint64_t agg_need = total_layers_cost_full + embd_bytes + head_bytes + draft_est_bytes +
                                  uint64_t(W) * (768ULL << 20) + (256ULL << 20);
        uint64_t agg_avail = 0;
        for (size_t fr : dev_free) agg_avail += uint64_t(fr);
        uint64_t rank0_layers = 0;
        if (!ranges.empty()) {
            for (uint32_t l = ranges[0].lo; l < ranges[0].hi; ++l) rank0_layers += layer_cost_full[l];
        } else if (!layer_cost_full.empty()) {
            rank0_layers = layer_cost_full[0];
        }
        const uint64_t rank0_need = rank0_layers + embd_bytes + (768ULL << 20);
        embed_on_host_ =
            muse_should_embed_on_host(embed_host_opt_, embd_integrated, embd_can_map,
                                       embd_bytes, agg_need, agg_avail) ||
            muse_should_embed_on_host(embed_host_opt_, embd_integrated, embd_can_map,
                                       embd_bytes, rank0_need, uint64_t(dev_free[0]));
    }
    if (embed_on_host_ && !embd_can_map) {
        throw std::runtime_error("muse: --embed-host on requires CUDA mapped host memory support");
    }

    if (tp_mode_) {
        for (int r = 0; r < W; ++r) {
            devs_[size_t(r)].range = {0u, hp.n_layer};
        }
        layer_rank_.assign(hp.n_layer, 0);
        std::fprintf(stderr, "[muse] in-process tensor parallel (TP=2) across GPU%d and GPU%d (p2p_uva=%s)\n",
                     devs_[0].dev, devs_[1].dev, p2p_uva_ ? "on" : "off");
        return;
    }

    if (ranges.empty()) {
        std::vector<uint64_t> budget(size_t(W), 0);
        for (int r = 0; r < W; ++r) {
            uint64_t fixed = (768ULL << 20);
            if (r == 0 && !embed_on_host_) fixed += embd_bytes;
            if (r == W - 1) fixed += head_bytes + draft_est_bytes + (256ULL << 20);
            const uint64_t fr = uint64_t(dev_free[size_t(r)]);
            budget[size_t(r)] = (fr > fixed + (256ULL << 20)) ? (fr - fixed) : (256ULL << 20);
        }
        const auto bounds = bounds_by_budget(layer_cost, budget);
        ranges = split_ranges(hp.n_layer, W, bounds);
        if (kv_format_opt_.empty() && !exact_policy_.auto_kv_q4) {
            resolve_kv_policy(ranges);
            if (exact_policy_.auto_kv_q4) {
                k_bits_ = v_bits_ = 4;
                if (exact_policy_.warn_auto_kv_q4) {
                    std::fprintf(stderr, "tqserve: WARN --exact on: global KV cache forced to Q4-g32 by memory\n");
                    note += "exact on: global KV cache forced to Q4-g32 by memory;";
                }
                fill_layer_costs(k_bits_, v_bits_, all_have_vmm);
                ranges = split_ranges(hp.n_layer, W, bounds_by_budget(layer_cost, budget));
            }
        }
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

void MuseEngine::open_drafter(const std::string & path) {
    const int drank = drafter_rank();
    {
        ScopedRank srl(*this, drank);
        drafter_ = std::make_unique<Dflash2Drafter>(path, int(hp.n_embd), int(hp.vocab_size),
                                                    hp.f_norm_rms_eps, cur().stream);
        drafter_->set_sequences(slots_);
        drafter_->select_sequence(cur_slot_);
    }
    feat_slot_.assign(hp.n_layer, -1);
    layer_local_tap_.assign(hp.n_layer, -1);
    total_remote_taps_ = 0;
    const auto & tl = drafter_->target_layers();
    for (size_t k = 0; k < tl.size(); ++k) {
        if (tl[k] < 0 || tl[k] >= int(hp.n_layer)) {
            throw std::runtime_error("muse: drafter target layer outside the model");
        }
        const uint32_t l = uint32_t(tl[k]);
        feat_slot_[l] = int(k);
        if (!tp_mode_) {
            const int r = layer_rank_[l];
            if (r < drank) {
                layer_local_tap_[l] = int(devs_[size_t(r)].local_tap_layers.size());
                devs_[size_t(r)].local_tap_layers.push_back(l);
                ++total_remote_taps_;
            }
        }
    }
    {
        ScopedRank sr0(*this, 0);
        const size_t B = size_t(drafter_->block());
        const size_t max_dfl_tok = size_t(slots_) * B;
        dfl_tok_ = Buf(max_dfl_tok * sizeof(uint32_t));
        if (!tp_mode_ && devs_.size() > 1) {
            dfl_emb_0_ = Buf(max_dfl_tok * size_t(hp.n_embd) * sizeof(bf16));
        }
        if (!h_dfl_tok_) ck(cudaHostAlloc(reinterpret_cast<void **>(&h_dfl_tok_), max_dfl_tok * sizeof(uint32_t),
                         cudaHostAllocMapped | cudaHostAllocPortable));
    }
    {
        ScopedRank srl(*this, drafter_rank());
        ck(cudaHostGetDevicePointer(reinterpret_cast<void **>(&d_dfl_tok_map_), h_dfl_tok_, 0));
    }
    if (tp_mode_) {
        const bool fast_peer = p2p_uva_ || (devs_[0].dev == devs_[1].dev);
        if (!fast_peer || !drafter_->enable_tp2(path, devs_[0].dev, devs_[1].dev, devs_[1].stream, p2p_uva_,
                                                dfl_embed_dev(), dfl_head_topk_tp2())) {
            drafter_->set_head_topk(dfl_head_topk_tp());
            drafter_->set_embed_dev(dfl_embed_dev());
        }
    } else if (devs_.size() == 1) {
        drafter_->set_embed_dev(dfl_embed_dev());
        if (head_.type == GGML_FQ4 && (hp.n_embd % 256u) == 0u && has_mma_m16n8()) {
            drafter_->set_head_topk(dfl_head_topk_1gpu());
        } else if (head_.type == 1018 && has_mma_m16n8()) {
            drafter_->set_head_topk(dfl_head_topk_nvf4());
        }
    }
    max_drafts_ = std::min(drafter_->block(), kMaxVerifyN) - 1;
    // sm_80+ FQ4 / NVF4T Tensor-Core matvec + split-K FA2 runs M=16 within ~3% of M=8, so always draft full block-1.
    fixed_drafts_ = ((head_.type == GGML_FQ4 || (!tp_mode_ && head_.type == 1018)) && has_mma_m16n8());
    if (const long long v = tqllm::env_int("TQLLM_DFLASH_DRAFTS", -1); v >= 0 && v <= max_drafts_) {
        max_drafts_ = int(v);
        fixed_drafts_ = true;
        env_draft_cap_ = true;
    }
    if (const char * et = std::getenv("TQLLM_DFLASH_TAU")) {
        drafter_->set_tau(float(std::atof(et)));
    }
    tree_enabled_ = has_mma_m16n8() && (hp.n_embd_head_k == 128) && (std::getenv("TQLLM_DFLASH_TAU") == nullptr);
    if (drafter_->is_tp2()) {
        std::fprintf(stderr, "muse: DFlash2 drafter %s (%.2f + %.2f GB, block %d, max_drafts %d, %zu target layers, GPU %d+%d, draft TP=2, head TP=2)\n",
                     path.c_str(), drafter_->device_bytes() / 1e9, drafter_->tp1_device_bytes() / 1e9,
                     drafter_->block(), max_drafts_, tl.size(), devs_[0].dev, devs_[1].dev);
    } else {
        std::fprintf(stderr, "muse: DFlash2 drafter %s (%.2f GB, block %d, max_drafts %d, %zu target layers, GPU %d%s)\n",
                     path.c_str(), drafter_->device_bytes() / 1e9, drafter_->block(), max_drafts_, tl.size(),
                     devs_[size_t(drank)].dev, tp_mode_ ? ", head TP=2" : "");
    }
}

void MuseEngine::release_drafter(const char * why) {
    if (!drafter_) return;
    synchronize();
    ScopedRank srl(*this, drafter_rank());
    std::fprintf(stderr, "muse: drafter released (%.2f GB): %s; answers go on without drafts\n", double(drafter_->device_bytes()) / 1e9, why);
    drafter_.reset();
}

size_t MuseEngine::missing_kv(int s, uint32_t end_pos) const {
    const SlotState & st = slot_[size_t(s)];
    size_t bytes = 0;
    for (const auto * planes : {&st.kc, &st.vc, &st.kc_s, &st.vc_s})
        for (const auto & plane : *planes) bytes += plane.missing_bytes(size_t(end_pos));
    return bytes;
}

void MuseEngine::ensure_slot_kv(int s, uint32_t end_pos) {
    if (tp_mode_ || s < 0 || s >= slots_ || end_pos == 0) return;
    SlotState & st = slot_[size_t(s)];
    if (st.kc.size() != hp.n_layer) return;
    auto grow = [&] {
        for (auto * planes : {&st.kc, &st.vc, &st.kc_s, &st.vc_s})
            for (auto & plane : *planes) kv_total_bytes_ += plane.ensure_pos(size_t(end_pos));
    };
    while (const size_t need = missing_kv(s, end_pos)) {
        const bool room = devs_.size() != 1u || card_room() >= need + kLaunchRoom;
        if (room && fits_on_card(grow)) return;
        if (!make_room(s)) { grow(); return; }  // nothing left to give back: the error goes to the scheduler
    }
}

bool MuseEngine::drop_idle_slot(int except) {
    for (int o = 0; o < slots_; ++o) {
        const SlotState & st = slot_[size_t(o)];
        if (o == except || !st.gen.done || !st.gen.out.empty() || !st.mm_pending.empty()) continue;
        if (std::none_of(st.kc.begin(), st.kc.end(), [](const MuseVmmBuffer & b) { return b.is_vmm() && b.mapped_bytes() > 0; })) continue;
        spec_abort(o);
        return true;
    }
    return false;
}

bool MuseEngine::make_room(int slot) {
    if (devs_.size() == 1u && !tp_mode_) {
        auto & steps = devs_[0].graph_runner;
        if (steps.plan().live_count() > 0 || (drafter_ && drafter_->has_graphs())) {
            synchronize();
            steps.clear();
            if (drafter_) drafter_->invalidate_graphs();
            return true;
        }
    }
    if (drop_idle_slot(slot)) return true;
    if (!drafter_ || tp_mode_ || devs_.size() != 1u) return false;
    for (int o = 0; o < slots_; ++o)
        if (o != slot && !slot_[size_t(o)].gen.done) return false;  // another answer still drafts: this request waits
    park_drafter();
    return true;
}

void MuseEngine::park_drafter() {
    synchronize();
    parked_bytes_ = drafter_->device_bytes();
    std::fprintf(stderr, "muse: the chat needs the drafter's memory (%.2f GB): it goes on without drafts; a shorter chat loads the drafter again\n",
                 double(parked_bytes_) / 1e9);
    devs_[0].graph_runner.clear();  // they copy features for it
    drafter_.reset();
}

void MuseEngine::unpark_drafter(uint32_t prompt) {
    if (!parked_bytes_ || card_room() < missing_kv(cur_slot_, prompt) + parked_bytes_ + image_bytes_ + kLaunchRoom) return;
    const bool tree = tree_enabled_;
    const auto t0 = std::chrono::steady_clock::now();
    parked_bytes_ = 0;  // one try
    synchronize();
    devs_[0].graph_runner.clear();
    if (!fits_on_card([&] { open_drafter(draft_path_); })) {
        drafter_.reset();
        std::fprintf(stderr, "muse: the drafter did not fit again: answers go on without drafts\n");
        return;
    }
    tree_enabled_ = tree_enabled_ && tree;
    std::fprintf(stderr, "muse: drafter loaded again in %.1f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
}

int MuseEngine::lend_device_memory(size_t bytes) {
    if (drafter_ && driver_free_bytes() < bytes) release_drafter("an image needs the memory");
    return 0;  // nothing to give back afterwards
}

void MuseEngine::set_tree(bool on) {
    tree_enabled_ = on && has_mma_m16n8() && (hp.n_embd_head_k == 128) && (std::getenv("TQLLM_DFLASH_TAU") == nullptr);
}

Dflash2Drafter::EmbedDevFn MuseEngine::dfl_embed_dev() {
    return [this](int rank, const uint32_t * d_tokens, int n, bf16 * out, cudaStream_t s) {
        if (n <= 0) return;
        const int H = int(hp.n_embd);
        const Mat & emb = tp_mode_ ? devs_[size_t(rank)].tp_embd : embd_;
        switch (emb.type) {
            case GGML_TQ3_4S: tqllm_cuda::embed_multi_tq3(emb.p, d_tokens, n, out, H, s); break;
            case GGML_Q6_K: tqllm_cuda::embed_multi_q6k(emb.p, d_tokens, n, out, H, s); break;
            case GGML_Q8_0: tqllm_cuda::embed_multi_q8_0(emb.p, d_tokens, n, out, H, s); break;
            case GGML_Q4_K: tqllm_cuda::embed_multi_q4k(emb.p, d_tokens, n, out, H, s); break;
            case GGML_Q3_K: tqllm_cuda::embed_multi_q3k(emb.p, d_tokens, n, out, H, s); break;
            case GGML_Q5_K: tqllm_cuda::embed_multi_q5k(emb.p, d_tokens, n, out, H, s); break;
            case GGML_IQ3_S: tqllm_cuda::embed_multi_iq3s(emb.p, d_tokens, n, out, H, s); break;
            case GGML_IQ4_XS: tqllm_cuda::embed_multi_iq4xs(emb.p, d_tokens, n, out, H, s); break;
            case GGML_FQ4: tqllm_cuda::embed_multi_fq4(emb.p, d_tokens, n, out, H, s); break;
            case GGML_NVFP4G: tqllm_cuda::embed_multi_nvfp4g(emb.p, d_tokens, n, out, H, s); break;
            case GGML_BF16: tqllm_cuda::embed_multi_bf16(emb.p, d_tokens, n, out, H, s); break;
            default: throw std::runtime_error("muse: unsupported embedding table type " + std::to_string(emb.type));
        }
    };
}

Dflash2Drafter::EmbedFn MuseEngine::dfl_embed() {
    return [this](const std::vector<uint32_t> & toks, bf16 * out, cudaStream_t s) {
        if (toks.empty()) {
            return;
        }
        if (tp_mode_) {
            ScopedRank sr0(*this, 0);
            std::memcpy(h_dfl_tok_, toks.data(), toks.size() * sizeof(uint32_t));
            ck(cudaMemcpyAsync(dfl_tok_.p, h_dfl_tok_, toks.size() * sizeof(uint32_t), cudaMemcpyHostToDevice, s));
            const int H = int(hp.n_embd);
            const Mat & emb = devs_[0].tp_embd;
            switch (emb.type) {
                case GGML_TQ3_4S: tqllm_cuda::embed_multi_tq3(emb.p, dfl_tok_.as<uint32_t>(), int(toks.size()), out, H, s); break;
                case GGML_Q6_K: tqllm_cuda::embed_multi_q6k(emb.p, dfl_tok_.as<uint32_t>(), int(toks.size()), out, H, s); break;
                case GGML_Q8_0: tqllm_cuda::embed_multi_q8_0(emb.p, dfl_tok_.as<uint32_t>(), int(toks.size()), out, H, s); break;
                case GGML_Q4_K: tqllm_cuda::embed_multi_q4k(emb.p, dfl_tok_.as<uint32_t>(), int(toks.size()), out, H, s); break;
                case GGML_Q3_K: tqllm_cuda::embed_multi_q3k(emb.p, dfl_tok_.as<uint32_t>(), int(toks.size()), out, H, s); break;
                case GGML_Q5_K: tqllm_cuda::embed_multi_q5k(emb.p, dfl_tok_.as<uint32_t>(), int(toks.size()), out, H, s); break;
                case GGML_IQ3_S: tqllm_cuda::embed_multi_iq3s(emb.p, dfl_tok_.as<uint32_t>(), int(toks.size()), out, H, s); break;
                case GGML_IQ4_XS: tqllm_cuda::embed_multi_iq4xs(emb.p, dfl_tok_.as<uint32_t>(), int(toks.size()), out, H, s); break;
                case GGML_FQ4: tqllm_cuda::embed_multi_fq4(emb.p, dfl_tok_.as<uint32_t>(), int(toks.size()), out, H, s); break;
                case GGML_NVFP4G: tqllm_cuda::embed_multi_nvfp4g(emb.p, dfl_tok_.as<uint32_t>(), int(toks.size()), out, H, s); break;
                case GGML_BF16: tqllm_cuda::embed_multi_bf16(emb.p, dfl_tok_.as<uint32_t>(), int(toks.size()), out, H, s); break;
                default: throw std::runtime_error("muse: unsupported embedding table type " + std::to_string(emb.type));
            }
            return;
        }
        if (devs_.size() == 1) {
            ScopedRank sr0(*this, 0);
            std::memcpy(h_dfl_tok_, toks.data(), toks.size() * sizeof(uint32_t));
            ck(cudaMemcpyAsync(dfl_tok_.p, h_dfl_tok_, toks.size() * sizeof(uint32_t), cudaMemcpyHostToDevice, s));
            const int H = int(hp.n_embd);
            switch (embd_.type) {
                case GGML_TQ3_4S: tqllm_cuda::embed_multi_tq3(embd_.p, dfl_tok_.as<uint32_t>(), int(toks.size()), out, H, s); break;
                case GGML_Q6_K: tqllm_cuda::embed_multi_q6k(embd_.p, dfl_tok_.as<uint32_t>(), int(toks.size()), out, H, s); break;
                case GGML_Q8_0: tqllm_cuda::embed_multi_q8_0(embd_.p, dfl_tok_.as<uint32_t>(), int(toks.size()), out, H, s); break;
                case GGML_Q4_K: tqllm_cuda::embed_multi_q4k(embd_.p, dfl_tok_.as<uint32_t>(), int(toks.size()), out, H, s); break;
                case GGML_Q3_K: tqllm_cuda::embed_multi_q3k(embd_.p, dfl_tok_.as<uint32_t>(), int(toks.size()), out, H, s); break;
                case GGML_Q5_K: tqllm_cuda::embed_multi_q5k(embd_.p, dfl_tok_.as<uint32_t>(), int(toks.size()), out, H, s); break;
                case GGML_IQ3_S: tqllm_cuda::embed_multi_iq3s(embd_.p, dfl_tok_.as<uint32_t>(), int(toks.size()), out, H, s); break;
                case GGML_IQ4_XS: tqllm_cuda::embed_multi_iq4xs(embd_.p, dfl_tok_.as<uint32_t>(), int(toks.size()), out, H, s); break;
                case GGML_FQ4: tqllm_cuda::embed_multi_fq4(embd_.p, dfl_tok_.as<uint32_t>(), int(toks.size()), out, H, s); break;
                case GGML_NVFP4G: tqllm_cuda::embed_multi_nvfp4g(embd_.p, dfl_tok_.as<uint32_t>(), int(toks.size()), out, H, s); break;
                case GGML_BF16: tqllm_cuda::embed_multi_bf16(embd_.p, dfl_tok_.as<uint32_t>(), int(toks.size()), out, H, s); break;
                default: throw std::runtime_error("muse: unsupported embedding table type " + std::to_string(embd_.type));
            }
            return;
        }
        {
            ScopedRank srl(*this, last_rank());
            ck(cudaEventRecord(cur().done_ev, s));
        }
        {
            ScopedRank sr0(*this, 0);
            ck(cudaStreamWaitEvent(cur().stream, devs_.back().done_ev, 0));
            std::memcpy(h_dfl_tok_, toks.data(), toks.size() * sizeof(uint32_t));
            ck(cudaMemcpyAsync(dfl_tok_.p, h_dfl_tok_, toks.size() * sizeof(uint32_t), cudaMemcpyHostToDevice, cur().stream));
            embed_gather(dfl_tok_.as<uint32_t>(), int(toks.size()), dfl_emb_0_.as<bf16>());
            ck(cudaEventRecord(cur().ready_ev, cur().stream));
            ck(cudaStreamSynchronize(cur().stream));
        }
        {
            ScopedRank srl(*this, last_rank());
            const size_t bytes = toks.size() * size_t(hp.n_embd) * sizeof(bf16);
            ck(cudaStreamWaitEvent(s, devs_[0].ready_ev, 0));
            if (devs_.back().dev == devs_[0].dev) {
                ck(cudaMemcpyAsync(out, dfl_emb_0_.p, bytes, cudaMemcpyDeviceToDevice, s));
            } else {
                ck(cudaMemcpyPeerAsync(out, devs_.back().dev, dfl_emb_0_.p, devs_[0].dev, bytes, s));
            }
        }
    };
}

Dflash2Drafter::HeadTopkFn MuseEngine::dfl_head_topk_1gpu() {
    return [this](const bf16 * x, int n, float * vals, uint32_t * idx, void * scratch, cudaStream_t s) {
        if (n <= 0) return;
        ScopedRank sr0(*this, 0);
        DevCtx & D0 = cur();
        const int H = int(hp.n_embd);
        for (int r0 = 0; r0 < n; r0 += kMaxVerifyN) {
            const int nr = std::min(kMaxVerifyN, n - r0);
            tqllm_cuda::fq4_quant_act_bf16(x + size_t(r0) * size_t(H), D0.fq4_xt.p,
                                           D0.fq4_meta.as<tqllm_cuda::Fq4ActGrp>(), H, nr, head_.layout, s);
            tqllm_cuda::fq4_matvec_prequant_topk16(
                head_.p, head_.aux, D0.fq4_xt.p, D0.fq4_meta.as<tqllm_cuda::Fq4ActGrp>(),
                head_.rows, head_.cols, nr, vals + size_t(r0) * 16u, idx + size_t(r0) * 16u,
                scratch, false, s);
        }
    };
}

Dflash2Drafter::HeadTopkFn MuseEngine::dfl_head_topk_nvf4() {
    return [this](const bf16 * x, int n, float * vals, uint32_t * idx, void * scratch, cudaStream_t s) {
        if (n <= 0) return;
        ScopedRank srl(*this, last_rank());
        const int H = int(hp.n_embd);
        const int V = int(hp.vocab_size);
        const bool is_tiled = (head_.fmt && std::strcmp(head_.fmt->name(), "NVF4T") == 0);
        prep_input(Basis::Plain, x, H, n, s);
        if (n <= 16) {
            tqllm_cuda::nvf4_topk16(static_cast<const uint8_t *>(head_.p), head_.aux,
                                    cur().xh.as<__half>(), V, H, n, vals, idx, scratch, s, is_tiled);
            return;
        }
        const int cap = slots_ * kMaxVerifyN;
        const int mc = std::max(1, head_.fmt->max_exact_cols());
        for (int r = 0; r < n; r += cap) {
            const int cur_n = std::min(cap, n - r);
            const __half * xr = cur().xh.as<__half>() + size_t(r) * size_t(H);
            if (!(cur_n > 24 && head_.fmt->gemm_f32(head_, xr, vlog_.as<float>(), cur_n, s))) {
                for (int c0 = 0; c0 < cur_n; c0 += mc) {
                    const int nc = std::min(mc, cur_n - c0);
                    head_.fmt->matvec_f32(head_, xr + size_t(c0) * size_t(H),
                                          vlog_.as<float>() + size_t(c0) * size_t(V), nc, s);
                }
            }
            tqllm_cuda::topk16_big(vlog_.as<float>(), V, cur_n, vals + size_t(r) * 16u,
                                   idx + size_t(r) * 16u, scratch, s);
        }
    };
}

Dflash2Drafter::HeadFn MuseEngine::dfl_head() {
    return [this](const bf16 * x, int n, float * logits, cudaStream_t s) {
        ScopedRank srl(*this, last_rank());
        const int H = int(hp.n_embd);
        if (head_.type == GGML_TQ3_4S) {
            tqllm_cuda::tq3_rotate(x, xf_.as<float>(), H, n, s);
            tqllm_cuda::tq3_matvec_f32_repacked(head_.p, xf_.as<float>(), logits,
                                                head_.rows, head_.cols, n, s);
            return;
        }
        if (head_.type == GGML_FQ4 && n <= 64 && has_mma_m16n8()) {
            tqllm_cuda::fq4_matvec_bf16(head_.p, head_.aux, x, logits, true,
                                        head_.rows, head_.cols, n, head_.layout, s, 0);
            return;
        }
        const size_t V = size_t(hp.vocab_size);
        const int mc = std::max(1, head_.fmt->max_exact_cols());
        for (int r = 0; r < n; r += mc) {
            const int nr = std::min(mc, n - r);
            prep_input(head_.fmt->basis(), x + size_t(r) * size_t(H), H, nr, s);
            if (mul_a8(head_, cur().xh.as<__half>(), logits + size_t(r) * V, A8OutMode::F32, nr, s)) continue;
            head_.fmt->matvec_f32(head_, cur().xh.as<__half>(), logits + size_t(r) * V, nr, s);
        }
    };
}

std::vector<Model::RankDevice> MuseEngine::rank_devices() const {
    if (devs_.size() <= 1u) return {};
    std::vector<Model::RankDevice> out;
    out.reserve(devs_.size());
    for (size_t r = 0; r < devs_.size(); ++r) {
        Model::RankDevice d = TpComm::probe_local_rank(int(r), devs_[r].dev);
        if (!tp_mode_) {
            d.layer_start = devs_[r].range.lo;
            d.layer_end = devs_[r].range.hi;
        }
        out.push_back(std::move(d));
    }
    return out;
}

void * MuseEngine::alloc_host_embed(size_t bytes) {
    if (h_embd_) {
        cudaFreeHost(h_embd_);
        h_embd_ = nullptr;
    }
    embd_host_bytes_ = 0;
    if (bytes) {
        ck(cudaHostAlloc(&h_embd_, bytes, cudaHostAllocMapped | cudaHostAllocPortable));
    }
    embd_host_bytes_ = bytes;
    embd_vram_bytes_ = 0;
    return h_embd_;
}

const void * MuseEngine::host_embed_dev_ptr() const {
    if (!h_embd_) return nullptr;
    void * d = nullptr;
    ck(cudaHostGetDevicePointer(&d, h_embd_, 0));
    return d;
}

void MuseEngine::load_token_embed(const GgufFile & f, bool tp_mode) {
    const auto & t = f.tensors.at("token_embd.weight");
    const int rows = int(hp.vocab_size);
    const int cols = int(hp.n_embd);
    const int n_ranks = tp_mode ? 2 : 1;

    auto bind_host = [&](uint32_t mat_type) {
        for (int r = 0; r < n_ranks; ++r) {
            ScopedRank sr(*this, r);
            const Mat m{host_embed_dev_ptr(), mat_type, rows, cols, nullptr, nullptr};
            if (tp_mode) {
                cur().tp_embd = m;
            } else {
                embd_ = m;
            }
        }
        if (tp_mode) {
            embd_ = devs_[0].tp_embd;
        }
        std::fprintf(stderr, "muse: token embeddings in host RAM (%.2f GB of VRAM freed%s%s)\n",
                     double(embd_host_bytes_) / 1e9, tp_mode ? " per GPU" : "",
                     embed_host_opt_ < 0 ? ", auto" : "");
    };
    auto bind_vram = [&](const void * src, size_t bytes, uint32_t mat_type) {
        embd_vram_bytes_ = bytes;
        embd_host_bytes_ = 0;
        for (int r = 0; r < n_ranks; ++r) {
            ScopedRank sr(*this, r);
            const Mat m{put_raw(src, bytes), mat_type, rows, cols, nullptr, nullptr};
            if (tp_mode) {
                cur().tp_embd = m;
            } else {
                embd_ = m;
            }
        }
        if (tp_mode) {
            embd_ = devs_[0].tp_embd;
        }
    };

    const int64_t n = int64_t(rows) * int64_t(cols);
    const size_t elems = size_t(n);
    const size_t bytes = elems * sizeof(uint16_t);
    if (t.gather) {
        if (rows <= 0 || cols <= 0 || t.ne.size() != 2 || t.ne[0] != uint64_t(cols) || t.ne[1] != uint64_t(rows)) {
            throw std::runtime_error("muse: gathered token_embd shape mismatch");
        }
        auto fill_from_gather = [&](uint16_t * dst) {
            constexpr int kChunk = 256;
            const unsigned n_thr = rows <= kChunk
                ? 1u
                : std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
            std::atomic<int> next_row{0};
            std::mutex err_mtx;
            std::exception_ptr err;
            auto worker = [&] {
                try {
                    std::vector<uint64_t> ids;
                    std::vector<float> fl(size_t(kChunk) * size_t(cols));
                    ids.reserve(kChunk);
                    while (true) {
                        const int r0 = next_row.fetch_add(kChunk, std::memory_order_relaxed);
                        if (r0 >= rows) break;
                        const int nr = std::min(kChunk, rows - r0);
                        ids.resize(size_t(nr));
                        for (int i = 0; i < nr; ++i) ids[size_t(i)] = uint64_t(r0 + i);
                        t.gather(ids, fl.data());
                        const size_t count = size_t(nr) * size_t(cols);
                        uint16_t * out_p = dst + size_t(r0) * size_t(cols);
                        for (size_t i = 0; i < count; ++i) out_p[i] = f32_to_bf16_host(fl[i]);
                    }
                } catch (...) {
                    std::lock_guard<std::mutex> lock(err_mtx);
                    if (!err) err = std::current_exception();
                }
            };
            if (n_thr == 1u) {
                worker();
            } else {
                struct JoinPool {
                    std::vector<std::thread> threads;
                    ~JoinPool() {
                        for (auto & th : threads) {
                            if (th.joinable()) th.join();
                        }
                    }
                } pool;
                pool.threads.reserve(n_thr);
                for (unsigned i = 0; i < n_thr; ++i) pool.threads.emplace_back(worker);
            }
            if (err) std::rethrow_exception(err);
        };
        if (embed_on_host_) {
            auto * dst = static_cast<uint16_t *>(alloc_host_embed(bytes));
            fill_from_gather(dst);
            bind_host(GGML_BF16);
            return;
        }
        std::vector<uint16_t> b(elems);
        fill_from_gather(b.data());
        bind_vram(b.data(), bytes, GGML_BF16);
        return;
    }

    const std::vector<char> raw = f.read(t);
    if (muse_has_native_embed_type(t.type)) {
        if (embed_on_host_) {
            void * dst = alloc_host_embed(raw.size());
            if (!raw.empty()) std::memcpy(dst, raw.data(), raw.size());
            bind_host(t.type);
            return;
        }
        bind_vram(raw.data(), raw.size(), t.type);
        return;
    }

    uint64_t blk_e = 0, blk_b = 0;
    const bool by_row = gguf_block_layout(t.type, blk_e, blk_b) && blk_e > 0 &&
                        (uint64_t(cols) % blk_e) == 0 &&
                        raw.size() == size_t(rows) * size_t((uint64_t(cols) / blk_e) * blk_b);
    auto fill_bf16 = [&](uint16_t * dst) {
        if (by_row) {
            const size_t row_b = size_t((uint64_t(cols) / blk_e) * blk_b);
            std::vector<float> fl(static_cast<size_t>(cols));
            for (int r = 0; r < rows; ++r) {
                dequantize_host(t.type, raw.data() + size_t(r) * row_b, fl.data(), cols);
                uint16_t * out_r = dst + size_t(r) * size_t(cols);
                for (int c = 0; c < cols; ++c) out_r[c] = f32_to_bf16_host(fl[size_t(c)]);
            }
        } else {
            std::vector<float> fl(elems);
            dequantize_host(t.type, raw.data(), fl.data(), n);
            for (size_t i = 0; i < elems; ++i) dst[i] = f32_to_bf16_host(fl[i]);
        }
    };
    if (embed_on_host_) {
        auto * dst = static_cast<uint16_t *>(alloc_host_embed(bytes));
        fill_bf16(dst);
        bind_host(GGML_BF16);
        return;
    }
    std::vector<uint16_t> b(elems);
    fill_bf16(b.data());
    bind_vram(b.data(), bytes, GGML_BF16);
}

}  // namespace muse_detail
}  // namespace tqllm
