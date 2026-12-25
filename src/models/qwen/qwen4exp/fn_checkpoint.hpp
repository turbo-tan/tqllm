#pragma once
// Flash-Next weights: the GGUF checkpoint, resident tensors and the dense projection dispatch; stage fixtures.
#include "debug.hpp"
#include "decode_rules.hpp"
#include "memory_plan.hpp"
#include "device_caps.hpp"
#include "fn_runtime.hpp"
#include "fp8_gemm.cuh"
#include "volta_gemv.hpp"
#include "dflash_kernels.cuh"
#include <functional>
#include <thread>
#include <unistd.h>
namespace tqllm::flashnext { class LoopAdapter; }
struct Stage { std::string file, name; size_t elements; std::vector<uint64_t> shape; };
class Fixtures {
    std::filesystem::path root_;
    std::map<std::string, std::vector<Stage>> stages_;
public:
    Fixtures() = default;  // no fixtures (serving): has() is always false
    explicit Fixtures(const std::string & root) : root_(root) {
        std::ifstream input(root_ / "tensors.tsv"); require(bool(input), "fixture manifest missing");
        std::string line;
        while (std::getline(input, line)) {
            std::stringstream fields(line); Stage stage;
            require(bool(std::getline(fields, stage.file, '\t') && std::getline(fields, stage.name, '\t')), "malformed manifest");
            size_t elements = 1, bytes = 0;
            for (int axis = 0; axis < 4; ++axis) {
                uint64_t n; require(bool(fields >> n) && n > 0 && n <= (32 * 1024 * 1024) / 4 / elements, "invalid fixture dimensions");
                stage.shape.push_back(n); elements *= n;
            }
            require(bool(fields >> bytes) && bytes == elements * 4 && std::filesystem::path(stage.file).filename() == stage.file,
                    "fixture size/path differs");
            stage.elements = elements; stages_[stage.name].push_back(stage);
        }
    }
    const Stage & stage(const std::string & name, size_t occurrence = 0) const {
        return stages_.at(name).at(occurrence);
    }
    bool has(const std::string & name) const { return stages_.count(name); }
    template<class T> std::vector<T> read(const Stage & stage) const {
        const bool integer = std::is_integral<T>::value;
        require(std::filesystem::path(stage.file).extension() == (integer ? ".i32" : ".f32"), "fixture type differs");
        std::ifstream input(root_ / stage.file, std::ios::binary); std::vector<T> data(stage.elements);
        require(bool(input.read(reinterpret_cast<char *>(data.data()), data.size() * sizeof(T))), "fixture read failed");
        require(input.peek() == EOF, "fixture has extra bytes"); return data;
    }
    std::vector<float> values(const std::string & name, size_t occurrence = 0) const { return read<float>(stage(name, occurrence)); }
    std::vector<int> ids(const std::string & name) const { return read<int>(stage(name)); }
    std::vector<int> tokens() const {
        std::ifstream input(root_ / "token-ids.txt"); std::vector<int> values; int id;
        while (input >> id) values.push_back(id);
        require(!values.empty(), "token IDs missing"); return values;
    }
    bool cpu_f32_router() const {
        std::ifstream input(root_ / "precision.txt"); std::string mode;
        return bool(std::getline(input, mode)) && mode == "router=cpu-f32";
    }
};
class Checkpoint {
    std::vector<std::unique_ptr<MappedGguf>> files_;
    std::map<std::string, size_t> owners_;
    struct A8GateInput {
        std::unique_ptr<Device<char>> storage;
        Mat mat;
    };
    mutable std::vector<A8GateInput> a8_gate_inputs_;
    static constexpr std::array<const char *, 3> expert_suffixes{
        "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"};
    void validate_expert_shape(const std::string & name, const GgufTensor & tensor, int projection) const {
        const uint64_t cols = projection == 2 ? config.expert_ff : config.hidden;
        const uint64_t rows = projection == 2 ? config.hidden : config.expert_ff;
        const auto & shape = tensor.ne;
        if (shape.size() == 3 && shape[0] == cols && shape[1] == rows && shape[2] == uint64_t(config.experts)) return;
        throw std::runtime_error("expert shape differs for " + name + ": expected [" + std::to_string(cols) +
                                 "," + std::to_string(rows) + "," + std::to_string(config.experts) +
                                 "], got " + gguf_shape_string(tensor));
    }
public:
    // after the experts are in pinned memory: drop the trunk expert pages, keep every tensor read per token cached
    // the same, for one layer's trunk experts (build_packed drops each layer once it is copied)
    void release_layer_expert_pages(int layer) const {
        for (const auto & [name, i] : owners_) if (tqllm::flashnext::drop_layer_after_pack(name, layer)) files_[i]->release_tensor(name);
    }
    void release_expert_pages() const { for (const auto & [name, i] : owners_) if (tqllm::flashnext::drop_after_pack(name)) files_[i]->release_tensor(name); }
    size_t warm_tensors(int threads, double host_ram_bytes, double available = 0) const {
        size_t n = 0;
        for (const auto & [name, i] : owners_)
            if (tqllm::flashnext::warm_at_start(name, double(files_[i]->file().tensors.at(name).bytes), host_ram_bytes, available))  // the size, not a read
                n += files_[i]->warm_tensor(name, threads);
            else if (tqllm::flashnext::read_rows_randomly(name, double(files_[i]->file().tensors.at(name).bytes), host_ram_bytes, available))
                files_[i]->advise_random(name);
        return n;
    }
    Qwen4ExpConfig config;
    FnConfig run;  // this engine's run-time choices (options and load decisions)
    mutable FnRuntime rt;  // this engine's mutable shared state (KV capacity, epochs, QSA / dense scratch)
    std::shared_ptr<tqllm::flashnext::LoopAdapter> loop_adapter;
    int think_start_id = -1, think_end_id = -1;
    inline int trunk_state_slots() const;
    inline int count_attention_slots() const;
    double epsilon = 0.;
    int key_heads = 0, value_heads = 0, state_dim = 0, conv_kernel = 0;
    bool gdn_grouped_heads = false;
    int attention_heads = 0, attention_kvheads = 0, attention_dim = 0, rotary = 0;
    float theta = 0.f;
    int msec[3] = {0, 0, 0};  // interleaved M-RoPE sections (rope.dimension_sections: t, h, w rotary pairs) for image prompts
    bool cpu_q8_projection = false;
    // Decode mode: projections keep their loaded matrices, dense vectors and the head on the device.
    bool resident = false;
    bool reclaim_expert_pages = false;
    std::function<void(int,const std::vector<int> &)> cold_prefetch;
    int cold_overlap = 0;
    bool discard_source_pages() const noexcept {
        bool ok=true;
        for(const auto & f:files_)if(!f->discard_pages())ok=false;
        return ok;
    }
    friend struct FnSharedA8;
    struct Resident {
        Mat m; std::vector<std::unique_ptr<Device<char>>> mem; std::unique_ptr<Device<float>> dense;
        std::vector<char> a8_key;
    };
    mutable std::map<std::string, std::unique_ptr<Resident>> resident_;
    // Parking: a resident matrix's device buffers copied to pinned host memory and freed, put back (byte for byte, kernels
    // tuned by shape) before its next use. Small cards park the LM heads through a layer-outer prefill.
    struct Parked { std::vector<char *> host; std::vector<size_t> bytes; std::vector<const char *> old; };
    mutable std::map<std::string, Parked> parked_;
public:
    size_t park(const std::string & key) const {
        const auto it = resident_.find(key);
        if (it == resident_.end() || !it->second || !it->second->m.fmt || it->second->dense || it->second->mem.empty() || parked_.count(key)) return 0;
        auto & r = *it->second; Parked pk; size_t total = 0;
        ck(cudaDeviceSynchronize());
        for (auto & buf : r.mem) {
            const size_t n = buf->count; char * h = nullptr; ck(cudaMallocHost(reinterpret_cast<void **>(&h), n));
            ck(cudaMemcpy(h, buf->p, n, cudaMemcpyDeviceToHost));
            pk.host.push_back(h); pk.bytes.push_back(n); pk.old.push_back(buf->p); total += n;
        }
        r.mem.clear();
        parked_[key] = std::move(pk);
        return total;
    }
    void unpark(const std::string & key) const {
        const auto it = parked_.find(key); if (it == parked_.end()) return;
        auto & r = *resident_.at(key); auto & pk = it->second; std::vector<const char *> fresh;
        { PersistentAlloc keep;
          for (size_t i = 0; i < pk.host.size(); ++i) {
              auto buf = std::make_unique<Device<char>>(pk.bytes[i]);
              ck(cudaMemcpy(buf->p, pk.host[i], pk.bytes[i], cudaMemcpyHostToDevice));
              fresh.push_back(buf->p); r.mem.push_back(std::move(buf));
          } }
        auto repoint = [&](const void * q) -> const void * {
            const auto addr = reinterpret_cast<uintptr_t>(q);
            for (size_t i = 0; q && i < pk.old.size(); ++i)
                if (const auto b = reinterpret_cast<uintptr_t>(pk.old[i]); addr >= b && addr - b < pk.bytes[i]) return fresh[i] + (addr - b);
            return q;
        };
        require(!r.m.fmt->parts(), "park: composite heads are not supported");
        r.m.p = repoint(r.m.p); r.m.aux = repoint(r.m.aux); r.m.meta = repoint(r.m.meta);
        for (char * h : pk.host) ck(cudaFreeHost(h));
        parked_.erase(it);
        ++rt.bank_epoch;  // cached graphs hold head device pointers (p, aux, meta)
    }
    size_t park_heads() const {
        head_in_.reset(); head_out_.reset();
        head_ids_.reset(); head_scr_.reset(); head_pack_.reset();
        return park("output.weight") + park("draft_head");
    }
    // the device bytes park_heads() would hand back, without moving anything (a plan decides with it whether parking can
    // make the prompt one chunk: pinning the copy costs ~0.9 s, so a probe that cannot succeed must not be paid)
    size_t heads_bytes() const {
        size_t total = 0;
        for (const char * key : {"output.weight", "draft_head"}) {
            const auto it = resident_.find(key);  // the same tensors park() moves
            if (it == resident_.end() || !it->second || !it->second->m.fmt || it->second->dense || it->second->mem.empty() || parked_.count(key)) continue;
            for (const auto & buf : it->second->mem) total += buf->count;
        }
        return total;
    }
    void unpark_heads() const { unpark("output.weight"); unpark("draft_head"); }
    mutable std::map<std::string, std::unique_ptr<Device<float>>> dense_dev_;
    mutable std::unique_ptr<Device<uint32_t>> draft_vocab_dev_;
    mutable std::vector<int> draft_vocab_ids_;
    mutable bool draft_vocab_tried_ = false;
    mutable std::unique_ptr<Device<__half>> dfl_head_in_;
    struct DraftHeadU4h {
        std::unique_ptr<Device<uint8_t>> w4;
        std::unique_ptr<Device<__half2>> sm;
        std::unique_ptr<Device<uint8_t>> kr;
        int rows = 0;
        bool is_k3 = false;
        bool tiled = false;
    };
    mutable std::unique_ptr<DraftHeadU4h> dfl_head_u4h_, dfl_short_u4h_, dfl_verify_k3_;
    mutable std::unique_ptr<Device<float>> dfl_verify_topv_, dfl_verify_scr_;
    mutable std::unique_ptr<Device<uint32_t>> dfl_verify_topi_, dfl_verify_ids_;
    mutable std::unique_ptr<Device<float>> dfl_head_logits_;
    mutable std::unique_ptr<Device<uint8_t>> dfl_head_scr_;
    mutable std::unique_ptr<Device<uint32_t>> head_arg_scr_;
    mutable std::unique_ptr<Device<__half>> head_in_;
    mutable std::unique_ptr<Device<float>> head_out_;
    mutable std::unique_ptr<Device<uint32_t>> head_ids_, head_scr_, head_pack_;
    template <class T>
    static T * head_buf(std::unique_ptr<Device<T>> & buf, std::unique_ptr<Device<T>> & tmp, size_t need, bool cache) {
        if (cache) {
            if (!buf || buf->count < need) { PersistentAlloc keep; buf = std::make_unique<Device<T>>(need); }
            return buf->p;
        }
        tmp = std::make_unique<Device<T>>(need);
        return tmp->p;
    }
    mutable std::unique_ptr<Device<uint8_t>> gpu_embd_q5k_;
    mutable int gpu_embd_vocab_ = 0;
    mutable void * ple_host_reg_ = nullptr;
    mutable void * ple_host_alloc_ = nullptr;
    mutable const uint8_t * ple_dev_iq4nl_ = nullptr;
    mutable std::unique_ptr<Device<uint64_t>> ple_hash_dev_;
    mutable tqllm_cuda::PleHashDevice ple_hash_cfg_{};
    mutable cublasHandle_t blas_ = nullptr;
    cublasHandle_t blas() const { if (!blas_) require(cublasCreate(&blas_) == CUBLAS_STATUS_SUCCESS, "cannot create cuBLAS handle"); return blas_; }
    mutable std::unique_ptr<tqllm_cuda::Fp8Gemm> fp8_, head_fp8_;
    mutable std::unique_ptr<Device<__half>> fp8_tmp_;
    mutable const __half * fp8_x_ptr_ = nullptr;
    mutable int fp8_x_tok_ = 0, fp8_x_k_ = 0;
    static bool prefill_mxfp8_on() {
        static const int v = std::getenv("TQFN_PREFILL_MXFP8") ? std::atoi(std::getenv("TQFN_PREFILL_MXFP8")) : 1;
        return v != 0;
    }
    bool ensure_fp8() const {
        if (fp8_) return true;
        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(cudaStreamPerThread, &cs) == cudaSuccess && cs != cudaStreamCaptureStatusNone) return false;
        if (!tqllm::flashnext::fp8_gemm_buffers_here(run.small_card, std::getenv("TQFN_PREFILL_MXFP8"))) return false;
        const size_t fr = tqllm::device_free_bytes();
        // ~100 MB workspace enables MXFP8 matmul on 16-32 GB Blackwell GPUs; only cache persistent weights with ample headroom
        if (fr < (size_t(512) << 20)) return false;
        PersistentAlloc keep;
        auto g = std::make_unique<tqllm_cuda::Fp8Gemm>();
        const size_t res_budget = (!run.small_card && fr >= (size_t(12) << 30))
            ? std::min<size_t>(size_t(4) << 30, (fr - (size_t(8) << 30)) / 2)
            : 0;
        g->init(size_t(32) << 20, size_t(32) << 20, 16384, 8192, res_budget);
        fp8_ = std::move(g);
        return true;
    }
    // a long prompt's FP8 activation rows back to the init size (#241: 224 MB kept after a 44.8K prompt on a 16 GB card)
    size_t shrink_fp8_x() const { return (fp8_ ? fp8_->shrink_x() : 0) + (head_fp8_ ? head_fp8_->shrink_x() : 0); }
    bool ensure_head_fp8(int rows, int k) const {
        if (head_fp8_) return true;
        if (run.small_card) return false;
        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(cudaStreamPerThread, &cs) == cudaSuccess && cs != cudaStreamCaptureStatusNone) return false;
        const size_t need = size_t(rows) * size_t(k) + tqllm_cuda::Fp8Gemm::mxfp8_scale_bytes(rows, k) + (size_t(64) << 20);
        if (tqllm::device_free_bytes() < need + (size_t(128) << 20)) return false;
        PersistentAlloc keep;
        auto g = std::make_unique<tqllm_cuda::Fp8Gemm>();
        g->init(size_t(16) << 20, size_t(k) * 256, rows, 256, need);
        head_fp8_ = std::move(g);
        return true;
    }
    // Projections that share one input convert it to FP16 once inside a SharedInput scope (same values as per call).
    mutable const float * half_src_ = nullptr; mutable size_t half_count_ = 0; mutable const __half * half_ = nullptr;
    // a BF16 image of `bf16_src_` made by its producer; BF16 projections of that input use it instead of converting
    mutable const float * bf16_src_ = nullptr; mutable size_t bf16_count_ = 0; mutable const __nv_bfloat16 * bf16_img_ = nullptr;
    struct SharedBf16 {
        const Checkpoint & cp;
        SharedBf16(const Checkpoint & c, const float * x, size_t count, const __nv_bfloat16 * img) : cp(c) { c.bf16_src_ = x; c.bf16_count_ = count; c.bf16_img_ = img; }
        ~SharedBf16() { cp.bf16_src_ = nullptr; cp.bf16_img_ = nullptr; }
    };
    // decode projections (up to 64 tokens) launch on this stream while an OnStream is alive (a SideBranch); other paths keep the
    // calling stream
    mutable cudaStream_t stream_ = nullptr;
    struct OnStream {
        const Checkpoint & cp; cudaStream_t prev;
        OnStream(const Checkpoint & c, cudaStream_t s) : cp(c), prev(c.stream_) { c.stream_ = s; }
        ~OnStream() { cp.stream_ = prev; }
    };
    mutable const float * a8_src_ = nullptr; mutable int a8_tokens_ = 0, a8_cols_ = 0;
    mutable const std::vector<char> * a8_key_ = nullptr; mutable A8Act a8_act_{};
    struct SharedInput {
        const Checkpoint & cp; std::unique_ptr<Device<__half>> buf; bool set = false;
        // have: x already converted to FP16 by the caller (same conversion), reused instead of converting again
        SharedInput(const Checkpoint & c, const float * x, size_t count, __half * have = nullptr) : cp(c) {
            if (c.cpu_q8_projection || !c.resident) return;
            __half * h = have;
            if (!h) { buf = std::make_unique<Device<__half>>(count); tqllm_cuda::vis_f32_to_h(x, buf->p, int64_t(count), nullptr); h = buf->p; }
            c.half_src_ = x; c.half_count_ = count; c.half_ = h; c.fp8_x_ptr_ = nullptr; set = true;
        }
        ~SharedInput() { if (set) { cp.half_src_ = nullptr; cp.half_ = nullptr; cp.fp8_x_ptr_ = nullptr; } }
    };
    bool validate_gsq_round = false;
    bool f32_q6_projection = false;
    bool f32_expert_output = false;
    int trace_layer = 0;
    ~Checkpoint() {
        if (ple_host_reg_ || ple_host_alloc_) cudaDeviceSynchronize();
        if (ple_host_reg_) {
            cudaHostUnregister(ple_host_reg_);
            ple_host_reg_ = nullptr;
        }
        if (ple_host_alloc_) {
            cudaFreeHost(ple_host_alloc_);
            ple_host_alloc_ = nullptr;
        }
        ple_dev_iq4nl_ = nullptr;
    }
    Checkpoint(int argc, char ** argv, bool load_folder_mtp = false) {
        std::set<int> parts; int expected = 0;
        std::vector<Bf16ViewGroup> bf16_groups;
        GgufDialect dialect = GgufDialect::Native;
        for (int i = 2; i < argc; ++i) if (std::string(argv[i]) == "--gsq-rco") dialect = GgufDialect::GsqRco;
        for (int i = 2; i < argc; ++i) {
            if (std::string(argv[i]) == "--gsq-rco") continue;
            if (std::string(argv[i]) == "--check-gsq-round") { validate_gsq_round = true; continue; }
            if (std::string(argv[i]) == "--gsq-q6-f32" || std::string(argv[i]) == "--gsq-exact-q6") {
                f32_q6_projection = true; continue;
            }
            if (std::string(argv[i]) == "--gsq-f32-expert-output") { f32_expert_output = true; continue; }
            if (std::string(argv[i]) == "--mtp") {  // MTP block (blk.N + nextn.*) from its own native GGUF, outside the split set
                require(++i < argc, "--mtp requires a file");
                mtp_files_.push_back(std::make_unique<MappedGguf>(argv[i], GgufDialect::Native));
                continue;
            }
            if (std::string(argv[i]) == "--trace-layer") {
                require(++i < argc, "--trace-layer requires a layer number");
                const std::string value = argv[i];
                require(!value.empty() && std::all_of(value.begin(), value.end(), ::isdigit), "invalid trace layer");
                trace_layer = std::stoi(value);
                continue;
            }
            auto file = std::make_unique<MappedGguf>(argv[i], dialect); const auto & metadata = file->file();
            if (files_.empty()) {
                config = qwen4exp_config(metadata); expected = int(metadata.num("split.count", 1));
                gdn_grouped_heads = metadata.num("qwen4exp.gdn_grouped_heads", 0) != 0;
                epsilon = metadata.num("qwen4exp.attention.layer_norm_rms_epsilon");
                key_heads = int(metadata.num("qwen4exp.ssm.group_count"));
                value_heads = int(metadata.num("qwen4exp.ssm.time_step_rank"));
                state_dim = int(metadata.num("qwen4exp.ssm.state_size"));
                conv_kernel = int(metadata.num("qwen4exp.ssm.conv_kernel"));
                attention_heads = int(metadata.num("qwen4exp.attention.head_count"));
                attention_kvheads = int(metadata.num("qwen4exp.attention.head_count_kv"));
                attention_dim = int(metadata.num("qwen4exp.attention.key_length"));
                rotary = int(metadata.num("qwen4exp.rope.dimension_count"));
                theta = float(metadata.num("qwen4exp.rope.freq_base"));
                if (const auto it = metadata.kv.find("qwen4exp.rope.dimension_sections"); it != metadata.kv.end() && it->second.arr.size() >= 3)
                    for (int i = 0; i < 3; ++i) msec[i] = int(it->second.arr[size_t(i)]);
            } else if (metadata.has("general.architecture")) require(qwen4exp_config(metadata) == config, "shard architecture differs");
            require(metadata.num("split.count", 1) == expected, "shard count differs");
            const int part = int(metadata.num("split.no", 0));
            require(part >= 0 && part < expected && parts.insert(part).second, "invalid shard ID");
            if (merged_.empty() && !file->folder() && metadata.has("qwen4exp.ssm.inner_size") && metadata.has("qwen4exp.ssm.time_step_rank"))
                merged_ = qwen4exp_merged_splits(config.layers + 1, config.hc, uint64_t(metadata.num("qwen4exp.ssm.inner_size", 1)),
                                                 uint64_t(metadata.num("qwen4exp.ssm.time_step_rank", 1)));
            if (!file->folder()) split_merged(*file, bf16_groups);
            // a Hugging Face folder holds the MTP block too: as the trunk it leaves blk.<layers>.* to --mtp
            const std::string mtp_prefix = "blk." + std::to_string(config.layers) + ".";
            for (const auto & [name, tensor] : metadata.tensors) {
                if (file->folder() && !load_folder_mtp && name.rfind(mtp_prefix, 0) == 0) continue;
                require(owners_.emplace(name, files_.size()).second, "duplicate tensor " + name);
            }
            files_.push_back(std::move(file));
        }
        require(int(files_.size()) == expected && std::isfinite(epsilon) && epsilon > 0., "incomplete shards or invalid norm epsilon");
        if (owners_.count("blk." + std::to_string(config.layers) + ".ffn_gate_inp.weight")) has_mtp = true;
        for (auto & m : mtp_files_) {
            if (!m->folder()) split_merged(*m, bf16_groups);
            const std::string mtp_prefix = "blk." + std::to_string(config.layers) + ".";
            for (const auto & [name, tensor] : m->file().tensors) {
                if (m->folder() && name.rfind(mtp_prefix, 0) != 0) continue;  // a folder as --mtp: only its MTP block
                if (const auto it = owners_.find(name); it != owners_.end() && name.rfind(mtp_prefix, 0) == 0) {
                    it->second = files_.size();  // a trunk that carries the MTP block too (llama.cpp block_count): --mtp's copy wins
                    continue;
                }
                if (const auto it = owners_.find(name); it != owners_.end()) {
                    const auto & trunk = files_[it->second]->file().tensors.at(name);
                    require(tqllm::flashnext::mtp_copy_of_trunk(trunk.type, trunk.ne, tensor.type, tensor.ne),
                            "MTP file's copy of " + name + " differs from the trunk's");
                    continue;  // the trunk's copy serves
                }
                require(owners_.emplace(name, files_.size()).second, "duplicate tensor " + name);
            }
            files_.push_back(std::move(m)); has_mtp = true;
        }
        mtp_files_.clear();
        const std::string mtp_nx = "blk." + std::to_string(config.layers) + ".nextn.";
        mtp_split_eh = !has_tensor(mtp_nx + "eh_proj.weight") &&
                       has_tensor(mtp_nx + "eh_proj_embd.weight") &&
                       has_tensor(mtp_nx + "eh_proj_hidden.weight");
        // A sidecar can override a single name. Share a parent only if all three selected tensors are from its file.
        for (const auto & [source, m] : bf16_groups) {
            if (&file(m->merged) != source || &file(m->a) != source || &file(m->b) != source) continue;
            bf16_view_parent_.emplace(m->a, m->merged);
            bf16_view_parent_.emplace(m->b, m->merged);
        }
        if (!files_.empty()) {
            const auto it = files_[0]->file().kv.find("tokenizer.ggml.tokens");
            if (it != files_[0]->file().kv.end()) {
                for (size_t i = 0; i < it->second.strs.size(); ++i) {
                    if (it->second.strs[i] == "<think>") think_start_id = int(i);
                    else if (it->second.strs[i] == "</think>") think_end_id = int(i);
                }
            }
        }
    }
    // A BF16 or F16 tensor rewritten to Q8_0 in memory (llama.cpp's Q8_0 rounding of the same values), for a path that only
    // takes quantised weights.
    static bool requant_bf16_tensor_q8(MappedGguf & f, const std::string & name) {
        const auto & t = f.file().tensors.at(name);
        if ((t.type != GGML_BF16 && t.type != GGML_F16) || t.ne.empty() || t.ne[0] % 32) return false;
        const auto raw = f.tensor(name); const size_t n = raw.size / 2;
        std::vector<char> q(n / 32 * 34);
        const auto * w = reinterpret_cast<const uint16_t *>(raw.data);
        for (size_t b = 0; b < n / 32; ++b) {
            float v[32], amax = 0.f;
            for (int i = 0; i < 32; ++i) {
                if (t.type == GGML_BF16) {
                    const uint32_t u = uint32_t(w[b * 32 + i]) << 16; std::memcpy(&v[i], &u, 4);
                } else {
                    __half h; std::memcpy(&h, &w[b * 32 + i], 2); v[i] = __half2float(h);
                }
                amax = std::max(amax, std::fabs(v[i]));
            }
            const float d = amax / 127.f, id = d ? 1.f / d : 0.f;
            const __half dh = __float2half_rn(d);
            char * o = q.data() + b * 34; std::memcpy(o, &dh, 2);
            for (int i = 0; i < 32; ++i) o[2 + i] = char(int8_t(std::lround(v[i] * id)));
        }
        f.replace_tensor(name, GGML_Q8_0, std::move(q));
        return true;
    }
    // --exact off: the BF16 hyper-connection mixers' down / up (1.26 of ~4.9 GB a decode step reads) requantised to Q8_0 in
    // memory; they then take the quantised mixer path. Returns the tensors replaced.
    int requant_hc_mixers_q8() {
        int count = 0;
        for (const auto & [name, idx] : owners_) {
            const bool mixer = name.size() > 7 && name.compare(name.size() - 7, 7, ".weight") == 0 &&
                               (name.find("hc_attn_down") != std::string::npos || name.find("hc_attn_up") != std::string::npos ||
                                name.find("hc_ffn_down") != std::string::npos || name.find("hc_ffn_up") != std::string::npos ||
                                name.rfind("output_hc_down", 0) == 0 || name.rfind("output_hc_up", 0) == 0);
            if (!mixer) continue;
            if (requant_bf16_tensor_q8(*files_[idx], name)) ++count;
        }
        return count;
    }
    // Routed experts in BF16 or F16 have no grouped kernel in the shared expert banks; convert them in memory
    // to Q8_0 (Q8E at run time) for layers [lo, hi).
    int requant_bf16_experts_q8(int lo, int hi) {
        for (int l = lo; l < hi; ++l) {
            const std::string prefix = "blk." + std::to_string(l) + ".";
            for (int i = 0; i < int(expert_suffixes.size()); ++i) {
                const std::string name = prefix + expert_suffixes[i];
                if (has_tensor(name)) validate_expert_shape(name, file(name).file().tensors.at(name), i);
            }
        }
        int count = 0;
        for (int l = lo; l < hi; ++l) {
            const std::string prefix = "blk." + std::to_string(l) + ".";
            for (int i = 0; i < int(expert_suffixes.size()); ++i) {
                const std::string name = prefix + expert_suffixes[i];
                if (!has_tensor(name)) continue;
                auto & source = *files_.at(owners_.at(name));
                const uint32_t ty = source.file().tensors.at(name).type;
                if (source.folder() || (ty != GGML_BF16 && ty != GGML_F16)) continue;
                require(requant_bf16_tensor_q8(source, name), "cannot convert BF16/F16 expert to Q8_0: " + name);
                ++count;
            }
        }
        return count;
    }
    int requant_mtp_experts_q8() { return has_mtp ? requant_bf16_experts_q8(config.layers, config.layers + 1) : 0; }
    // Bytes of the loaded MTP block after in-memory BF16/F16 expert -> Q8_0 conversion (never the full shard size
    // when --mtp points to a model shard that carries trunk layers too).
    uint64_t mtp_bytes() const {
        if (!has_mtp) return 0;
        const std::string mtp_prefix = "blk." + std::to_string(config.layers) + ".";
        uint64_t total = 0;
        for (const auto & [name, idx] : owners_) {
            if (name.rfind(mtp_prefix, 0) != 0) continue;
            bool is_split_parent = false;
            for (const auto & m : merged_) {
                if (m.merged == name && owners_.count(m.a) && owners_.count(m.b)) {
                    is_split_parent = true;
                    break;
                }
            }
            if (is_split_parent) continue;
            const auto & src = *files_.at(idx);
            const auto & t = src.file().tensors.at(name);
            bool is_expert = false;
            for (const char * suf : expert_suffixes) {
                if (name == mtp_prefix + suf) { is_expert = true; break; }
            }
            uint64_t bytes = t.bytes;
            if (is_expert && !src.folder() && (t.type == GGML_BF16 || t.type == GGML_F16))
                bytes = bytes * 34 / 64;
            total += bytes;
        }
        return total;
    }
    bool has_mtp = false;
    bool mtp_split_eh = false;
    std::vector<std::unique_ptr<MappedGguf>> mtp_files_;
    std::vector<MergedSplit> merged_;  // llama.cpp's merged shared-input tensors -> the split names (row views)
    using Bf16ViewGroup = std::pair<const MappedGguf *, const MergedSplit *>;
    std::map<std::string, std::string> bf16_view_parent_;
    // every merged tensor of the plan whose split names the file lacks becomes two zero-copy row views
    void split_merged(MappedGguf & f, std::vector<Bf16ViewGroup> & bf16_groups) const {
        int views = 0;
        for (const auto & m : merged_) {
            const auto & ts = f.file().tensors;
            const auto it = ts.find(m.merged);
            if (it == ts.end() || ts.count(m.a) || ts.count(m.b)) continue;
            const auto & t = it->second;
            require(t.ne.size() == 2 && t.ne[1] > m.rows_b, "merged tensor " + m.merged + " has no room for " + m.b + " " + gguf_shape_string(t));
            f.add_row_view(m.a, m.merged, 0, t.ne[1] - m.rows_b);
            f.add_row_view(m.b, m.merged, t.ne[1] - m.rows_b, m.rows_b);
            if (t.type == GGML_BF16) bf16_groups.emplace_back(&f, &m);
            ++views;
        }
        if (views) std::fprintf(stderr, "tqllm: %d merged shared-input tensors read as their split row ranges\n", views);
    }
    const MappedGguf & file(const std::string & name) const { return *files_.at(owners_.at(name)); }
    // TQLLM_DEBUG=mem: device bytes of the resident projections and dense vectors by GGUF type, against their file bytes
    void resident_report() const {
        std::map<int, std::array<double, 3>> by;  // type -> device, file, count
        auto add = [&](const std::string & name, double dev) {
            const auto & t = file(name).file().tensors.at(name); auto & e = by[int(t.type)];
            e[0] += dev; e[1] += double(file(name).tensor(name).size); e[2] += 1;
        };
        for (const auto & [name, r] : resident_) {
            if (!owners_.count(name)) continue;
            double dev = 0; for (const auto & b : r->mem) dev += double(b->count); if (r->dense) dev += double(r->dense->count) * 4;
            add(name, dev);
        }
        for (const auto & [name, d] : dense_dev_) if (owners_.count(name)) add(name, double(d->count) * 4);
        double dt = 0, ft = 0;
        for (const auto & [type, e] : by) { dt += e[0]; ft += e[1];
            std::fprintf(stderr, "RESIDENT type %d: %.0f tensors, device %.0f MiB, file %.0f MiB\n", type, e[2], e[0] / 1048576.0, e[1] / 1048576.0); }
        std::fprintf(stderr, "RESIDENT total: device %.0f MiB, file %.0f MiB\n", dt / 1048576.0, ft / 1048576.0);
    }
    bool has_tensor(const std::string & name) const { return owners_.count(name) > 0; }
    std::vector<float> dense(const std::string & name, size_t max_bytes = 32 * 1024 * 1024) const {
        const auto & f = file(name); const auto & t = f.file().tensors.at(name);
        size_t count = 1; for (auto dimension : t.ne) {
            require(dimension > 0 && dimension <= max_bytes / sizeof(float) / count,
                    "dense stage weight too large: " + name + " " + gguf_shape_string(t)); count *= dimension;
        }
        std::vector<float> data(count); const auto raw = f.tensor(name);
        dequantize_host(t.type, raw.data, data.data(), int64_t(count)); return data;
    }
    std::array<GgufBytes, 3> expert(int layer, int id) const {
        std::array<GgufBytes, 3> result;
        for (int i = 0; i < 3; ++i) {
            const auto name = "blk." + std::to_string(layer) + "." + expert_suffixes[i]; const auto & f = file(name);
            const auto & t = f.file().tensors.at(name);
            require(t.type == GGML_TQ3_4S, "expert type differs");
            validate_expert_shape(name, t, i);
            result[i] = f.expert(name, id);
        }
        return result;
    }
    uint32_t expert_type(int layer, int proj) const {
        const auto name = "blk." + std::to_string(layer) + "." + expert_suffixes[proj];
        const auto & t = file(name).file().tensors.at(name);
        return t.rate_groups ? uint32_t(GGML_FNT_SLOTS) : uint32_t(t.type);
    }
    // A dense matrix in the plain basis this engine projects in: a rotated format's plain view (its kernels rotate the inputs).
    static const WeightFormat * dense_format(uint32_t type) {
        const auto * f = weight_format(type);
        return f && f->basis() != Basis::Plain ? f->expert_format() : f;
    }
    void preload_a8_gate_inputs() const;
    Mat a8_gate_input(int layer) const {
        return size_t(layer) < a8_gate_inputs_.size() ? a8_gate_inputs_[layer].mat : Mat{};
    }
    std::array<ExpertPayload, 3> expert_payload(int layer, int id) const {
        std::array<ExpertPayload, 3> result;
        for (int i = 0; i < 3; ++i) {
            const auto name = "blk." + std::to_string(layer) + "." + expert_suffixes[i]; const auto & f = file(name);
            const auto & t = f.file().tensors.at(name);
            validate_expert_shape(name, t, i);
            auto [bytes, owner] = f.expert_owned(name, id);
            if (t.rate_groups) {
                result[i] = rate_group_payload(t, id, bytes);
                if (reclaim_expert_pages) (void) f.discard_pages(bytes);
                continue;
            }
            result[i] = {t.type, bytes};
            if (owner) { result[i].owner = std::move(owner); continue; }  // built on read (a folder's MLX 4-bit expert)
            if(reclaim_expert_pages) {
                const auto view=result[i].bytes;
                result[i].owner=std::shared_ptr<const void>(view.data,[&f,view](const void *) { (void)f.discard_pages(view); });
            }
        }
        return result;
    }
    std::vector<float> head_logits(const std::vector<float> & hidden) const {
        const auto & f = file("output.weight"); const auto & t = f.file().tensors.at("output.weight");
        require(t.ne.size() == 2 && t.ne[0] == uint64_t(config.hidden) && hidden.size() == t.ne[0], "head shape differs");
        const auto * format = weight_format(t.type);
        require(format && format->basis() == Basis::Plain, "chain diagnostic needs a native plain-basis head format");
        const auto raw = f.tensor("output.weight");
        std::vector<std::unique_ptr<Device<char>>> allocations;
        Upload upload = [&](const void * data, size_t bytes) {
            auto buffer = std::make_unique<Device<char>>(bytes);
            ck(cudaMemcpy(buffer->p, data, bytes, cudaMemcpyHostToDevice));
            const void * result = buffer->p; allocations.push_back(std::move(buffer)); return result;
        };
        const auto matrix = format->load(std::vector<char>(raw.data, raw.data + raw.size), int(t.ne[1]), config.hidden, upload, nullptr);
        Device<float> input(hidden.size()), output(t.ne[1]);
        Device<__half> half(matrix.fmt->has_a8() ? 0 : hidden.size());
        input.put(hidden);
        head_matvec(matrix, input.p, half.p, output.p, 1, 1, nullptr);
        return output.get();
    }
    // head logits for several hidden rows (row-major, `hidden` floats each) with one load of the output matrix
    // A BF16 projection on an FP16 input image (the rows its quantised neighbours read): the weight's FP16 copy (made once,
    // __float2half_rn of each BF16 value) and one FP16 tensor-core GEMM, fp32 accumulate and output
    // the layer's FP16 copy of a dense-path weight in the dense cache pool (filled once per layer per prompt chunk), or in
    // `fallback` when the pool is full or the block is below --dense-min tokens: a short prompt never allocates the pool
    // (it is released only after a long prefill, and kept through decode it took the memory decode needs: 3090 UD OOM)
    const __half * dense_half(const std::string & name, const void * key, size_t elems, int tokens, const std::function<void(__half *)> & fill,
                              std::unique_ptr<Device<__half>> & fallback) const {
        if (const size_t pool = tqllm::flashnext::dense_pool_for(dense_half_pool_bytes(run.tune), run.tune.dense_min, tokens)) {
            int layer = -1; std::sscanf(name.c_str(), "blk.%d.", &layer);
            if (layer != rt.dhc.layer) { rt.dhc.used = 0; rt.dhc.map.clear(); rt.dhc.layer = layer; }
            const size_t b = (elems * sizeof(__half) + 255) / 256 * 256;
            if (rt.dhc.one_pass && !rt.dhc.base) {  // each copy is read once: the call's scratch holds it, only its size is kept
                rt.dhc.used += b; rt.dhc.seen = std::max(rt.dhc.seen, rt.dhc.used);
                fallback = std::make_unique<Device<__half>>(elems); fill(fallback->p); return fallback->p;
            }
            if (auto it = rt.dhc.map.find(key); it != rt.dhc.map.end()) return it->second;
            if (!rt.dhc.base) { const size_t want = rt.dhc.req ? std::min(pool, rt.dhc.req) : pool;
                                if (cudaMalloc(reinterpret_cast<void **>(&rt.dhc.base), want) == cudaSuccess) rt.dhc.cap = want; }
            cudaGetLastError();
            if (rt.dhc.base && rt.dhc.used + b <= rt.dhc.cap) {
                auto * w = reinterpret_cast<__half *>(rt.dhc.base + rt.dhc.used); rt.dhc.used += b; rt.dhc.high = std::max(rt.dhc.high, rt.dhc.used);
                fill(w); rt.dhc.map[key] = w; return w;
            }
            rt.dhc.seen = std::max(rt.dhc.seen, rt.dhc.used + b);  // did not fit: the next sized pool holds it
        }
        fallback = std::make_unique<Device<__half>>(elems); fill(fallback->p); return fallback->p;
    }
    // a native (quantised) weight's matrix in `slot`, uploaded on first use
    void load_native(Resident & slot, const std::string & name, int rows, int cols) const {
        if (slot.m.fmt) return;
        const auto & f = file(name); const auto * format = dense_format(f.file().tensors.at(name).type);
        require(format && format->basis() == Basis::Plain, "native stage projection format unsupported: " + name);
        PersistentAlloc keep_resident;
        Upload upload = [&](const void * data, size_t bytes) {
            auto buffer = std::make_unique<Device<char>>(bytes);
            ck(cudaMemcpy(buffer->p, data, bytes, cudaMemcpyHostToDevice));
            const void * ptr = buffer->p; slot.mem.push_back(std::move(buffer)); return ptr;
        };
        const auto raw = f.tensor(name);
        slot.m = format->load(std::vector<char>(raw.data, raw.data + raw.size), rows, cols, upload, nullptr);
        if (format->has_a8()) slot.a8_key = format->a8_input_key(raw.data, raw.size);
        auto ends_with = [&](const char * suf) {
            const size_t n = std::strlen(suf);
            return name.size() >= n && name.compare(name.size() - n, n, suf) == 0;
        };
        const bool tile_ok = slot.m.fmt->u4h_id() != 15 ||
            (!ends_with("attn_k.weight") && !ends_with("attn_v.weight") &&
             !ends_with("ssm_alpha.weight") && !ends_with("ssm_beta.weight") &&
             !ends_with("ffn_gate_shexp.weight") && !ends_with("ffn_up_shexp.weight") &&
             !ends_with("down_inject.weight"));
        const bool i8h_untiled = slot.m.fmt && slot.m.fmt->u4h_id() == 15 &&
                                 (tqllm::device_caps().cc < 80 || rows < 256 ||
                                  name.find("shexp") != std::string::npos || name.find("hc_") != std::string::npos);
        if (resident && tile_ok && !i8h_untiled) tqllm::tile_dense(slot.m);  // K6 / K5 / I8H: tiled loads, same bits
    }
    void preload_a8_mats() const;
    // a resident weight the FP16 prefill GEMMs read through an FP16 copy: quantised (dequantised), BF16 or F32 (rounded
    // to nearest; mixer weights sit far inside FP16's range)
    bool half_copy_ok(const std::string & name) const {
        const int ty = int(file(name).file().tensors.at(name).type);
        if (ty == GGML_BF16 || ty == GGML_F32) return resident && !cpu_q8_projection && !exact_f32();
        return takes_half_input(name);
    }
    // the weight's device data (the dense pool's key for its FP16 copy) and the copy itself, [rows][cols]
    const void * half_key(const std::string & name, int rows, int cols) const {
        const int ty = int(file(name).file().tensors.at(name).type);
        if (ty == GGML_BF16) return bf16_device(name);
        if (ty == GGML_F32) return dense_device(name);
        auto & r = resident_[name]; if (!r) r = std::make_unique<Resident>(); load_native(*r, name, rows, cols); return r->m.p;
    }
    void fill_half(const std::string & name, int rows, int cols, __half * d) const {
        const int ty = int(file(name).file().tensors.at(name).type);
        if (ty == GGML_BF16) tqllm_cuda::bf16_to_h(bf16_device(name), d, rows * cols, nullptr);
        else if (ty == GGML_F32) tqllm_cuda::vis_f32_to_h(dense_device(name), d, int64_t(rows) * cols, nullptr);
        else { half_key(name, rows, cols); const Mat & m = resident_.at(name)->m; m.fmt->dequant_h(m, d, nullptr); }
    }
    // the weight's FP16 copy for a block of `tokens` rows (dense pool from --dense-min tokens, else `wh`)
    const __half * half_weight(const std::string & name, int rows, int cols, int tokens, std::unique_ptr<Device<__half>> & wh) const {
        return dense_half(name, half_key(name, rows, cols), size_t(rows) * cols, tokens, [&](__half * d) { fill_half(name, rows, cols, d); }, wh);
    }
    // FP16 x FP16 GEMM, rows x tokens over cols (weight transposed), into y (FP16 or FP32, leading dimension ldy):
    // fp16 accumulate with an FP16 result (widened for an FP32 y) when fast_accumulate, else fp32 accumulate as before
    void gemm_hh(const __half * w, const __half * x, void * y, cudaDataType yt, int rows, int tokens, int cols, int ldy, const std::string & what) const {
        if (tqllm::flashnext::fast_accumulate(run.exact, tokens)) {
            const __half one = __float2half(1.f), zero = __float2half(0.f);
            std::unique_ptr<Device<__half>> t; __half * yh = static_cast<__half *>(y);
            if (yt != CUDA_R_16F) { t = std::make_unique<Device<__half>>(size_t(ldy) * tokens); yh = t->p; }
            require(cublasGemmEx(blas(), CUBLAS_OP_T, CUBLAS_OP_N, rows, tokens, cols, &one, w, CUDA_R_16F, cols, x, CUDA_R_16F, cols, &zero,
                                 yh, CUDA_R_16F, ldy, CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS, "fp16-accumulate GEMM failed: " + what);
            if (t) tqllm_cuda::h_to_f32(yh, static_cast<float *>(y), int64_t(ldy) * tokens, nullptr);
            return;
        }
        const float alpha = 1.f, beta = 0.f;
        require(cublasGemmEx(blas(), CUBLAS_OP_T, CUBLAS_OP_N, rows, tokens, cols, &alpha, w, CUDA_R_16F, cols, x, CUDA_R_16F, cols, &beta,
                             y, yt, ldy, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS, what);
    }
    // an FP16 image times the weight's FP16 copy, FP16 out (fp32 accumulate, one rounding): the HC mixer's up projection
    void project_hh(const std::string & name, const __half * x, __half * y, int cols, int rows, int tokens) const {
        const auto & t = file(name).file().tensors.at(name);
        require(t.ne == std::vector<uint64_t>{uint64_t(cols), uint64_t(rows)} && half_copy_ok(name), "FP16 projection: " + name);
        if (resident && (rt.block_seqs <= 1 || batch_fp8_active(tokens)) && prefill_mxfp8_on() && tqllm_cuda::Fp8Gemm::mxfp8_supported() &&
            (cols % 32 == 0) && (rows % 16 == 0) && (tokens >= run.tune.dense_min || batch_fp8_active(tokens)) && ensure_fp8()) {
            const void * key = half_key(name, rows, cols);
            const __half * whp = nullptr;
            if (!fp8_->cached(key)) {
                const size_t need = size_t(rows) * cols;
                if (!fp8_tmp_ || fp8_tmp_->count < need) { PersistentAlloc keep; fp8_tmp_ = std::make_unique<Device<__half>>(need); }
                fill_half(name, rows, cols, fp8_tmp_->p);
                whp = fp8_tmp_->p;
            }
            fp8_->quant_x(x, cols, tokens, cols, nullptr);
            fp8_x_ptr_ = nullptr;
            fp8_->gemm(key, whp, rows, cols, tokens, y, rows, nullptr, nullptr);
            return;
        }
        std::unique_ptr<Device<__half>> wh;
        const __half * w = dense_half(name, half_key(name, rows, cols), size_t(rows) * cols, tokens, [&](__half * d) { fill_half(name, rows, cols, d); }, wh);
        gemm_hh(w, x, y, CUDA_R_16F, rows, tokens, cols, rows, "fp16 GEMM failed: " + name);
    }
    // two projections of one FP16 image (the HC mixer's down and inject) in one dense FP16 GEMM over the stacked weight
    // [a rows | b rows | zero rows to a multiple of 16]: y is [tokens][ld], ld = (ra + rb) rounded up to 16. The image is
    // read once and the GEMM keeps aligned shapes (inject's 4 rows alone took a slow unaligned kernel). Any weights with
    // an FP16 copy (half_copy_ok); false otherwise (the caller then runs the two projections).
    static int stacked_ld(int ra, int rb) { return (ra + rb + 15) / 16 * 16; }
    bool can_mxfp8_stacked_h(const std::string & a, const std::string & b, int cols, int ra, int rb, int tokens) const {
        if (!resident || (rt.block_seqs > 1 && !batch_fp8_active(tokens)) || !prefill_mxfp8_on() || !tqllm_cuda::Fp8Gemm::mxfp8_supported() ||
            dense_int8_mode() || f32_q6_projection || (tokens < run.tune.dense_min && !batch_fp8_active(tokens)) || (cols % 32)) return false;
        const int ld = stacked_ld(ra, rb);
        if ((ld % 16) != 0) return false;
        if (!file(a).file().tensors.count(a) || !file(b).file().tensors.count(b)) return false;
        return half_copy_ok(a) && half_copy_ok(b) && ensure_fp8();
    }
    bool prepare_mxfp8_hc_x(const std::string & a, const std::string & b, int cols, int ra, int rb, int tokens,
                            uint8_t ** out_x8, uint8_t ** out_sx) const {
        return can_mxfp8_stacked_h(a, b, cols, ra, rb, tokens) && fp8_->prepare_prequant_x(tokens, cols, out_x8, out_sx);
    }
    bool project_stacked_h(const std::string & a, const std::string & b, const __half * x, float * y, int cols, int ra, int rb, int tokens,
                           bool prequant_x = false) const {
        const auto & ta = file(a).file().tensors.at(a), & tb = file(b).file().tensors.at(b);
        require(ta.ne == std::vector<uint64_t>{uint64_t(cols), uint64_t(ra)} && tb.ne == std::vector<uint64_t>{uint64_t(cols), uint64_t(rb)},
                "stacked projection shape differs: " + a + " / " + b);
        if (!half_copy_ok(a) || !half_copy_ok(b) || dense_int8_mode() || f32_q6_projection) return false;
        const int ld = stacked_ld(ra, rb);
        if (resident && (rt.block_seqs <= 1 || batch_fp8_active(tokens)) && prefill_mxfp8_on() && tqllm_cuda::Fp8Gemm::mxfp8_supported() &&
            (cols % 32 == 0) && (ld % 16 == 0) && (tokens >= run.tune.dense_min || batch_fp8_active(tokens)) && ensure_fp8()) {
            const void * key = static_cast<const char *>(half_key(a, ra, cols)) + 1;
            const __half * whp = nullptr;
            if (!fp8_->cached(key)) {
                const size_t need = size_t(ld) * cols;
                if (!fp8_tmp_ || fp8_tmp_->count < need) { PersistentAlloc keep; fp8_tmp_ = std::make_unique<Device<__half>>(need); }
                fill_half(a, ra, cols, fp8_tmp_->p);
                fill_half(b, rb, cols, fp8_tmp_->p + size_t(ra) * cols);
                if (ld > ra + rb) ck(cudaMemsetAsync(fp8_tmp_->p + size_t(ra + rb) * cols, 0, size_t(ld - ra - rb) * cols * sizeof(__half), nullptr));
                whp = fp8_tmp_->p;
            }
            if (!prequant_x && !(half_src_ && fp8_x_ptr_ == x && fp8_x_tok_ == tokens && fp8_x_k_ == cols)) {
                fp8_->quant_x(x, cols, tokens, cols, nullptr);
                if (half_src_) { fp8_x_ptr_ = x; fp8_x_tok_ = tokens; fp8_x_k_ = cols; }
            }
            if (prequant_x) fp8_x_ptr_ = nullptr;
            fp8_->gemm_f32(key, whp, ld, cols, tokens, y, ld, nullptr);
            return true;
        }
        std::unique_ptr<Device<__half>> wh;
        const __half * w = dense_half(a, static_cast<const char *>(half_key(a, ra, cols)) + 1, size_t(ld) * cols, tokens, [&](__half * d) {
            fill_half(a, ra, cols, d); fill_half(b, rb, cols, d + size_t(ra) * cols);
            if (ld > ra + rb) ck(cudaMemsetAsync(d + size_t(ra + rb) * cols, 0, size_t(ld - ra - rb) * cols * sizeof(__half), nullptr));
        }, wh);
        gemm_hh(w, x, y, CUDA_R_32F, ld, tokens, cols, ld, "stacked fp16 GEMM failed: " + a);
        return true;
    }
    void project_h_bf16w(const std::string & name, const __half * x, float * y, int cols, int rows, int tokens) const {
        const auto & t = file(name).file().tensors.at(name);
        require(t.ne == std::vector<uint64_t>{uint64_t(cols), uint64_t(rows)}, "FP16-image projection shape differs: " + name);
        const __nv_bfloat16 * b = bf16_device(name);
        auto & r = resident_[name + "#f16"]; if (!r) r = std::make_unique<Resident>();
        if (r->mem.empty()) {
            // the FP16 copy is made by a kernel: inside a graph capture it would only run if the capture succeeds, and a
            // failed capture left the copy cached unwritten. Made outside captures only (the layer reruns plain)
            cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
            if (cudaStreamIsCapturing(cudaStreamPerThread, &cs) == cudaSuccess && cs != cudaStreamCaptureStatusNone)
                throw std::runtime_error("FP16 weight copy of " + name + " on its first use inside a graph capture");
            PersistentAlloc keep; auto buffer = std::make_unique<Device<char>>(size_t(rows) * cols * sizeof(__half));
            tqllm_cuda::bf16_to_h(b, reinterpret_cast<__half *>(buffer->p), rows * cols, nullptr); r->mem.push_back(std::move(buffer));
        }
        gemm_hh(reinterpret_cast<const __half *>(r->mem[0]->p), x, y, CUDA_R_32F, rows, tokens, cols, rows, "FP16-image projection failed: " + name);
    }
    // Resident raw BF16 tensor on the device (decode GEMVs read it directly).
    const __nv_bfloat16 * bf16_device(const std::string & name) const {
        const auto & f = file(name); const auto & t = f.file().tensors.at(name);
        require(t.type == GGML_BF16, "not a BF16 tensor: " + name);
        // HC requantization can replace the parent's bytes while leaving its inject view BF16.
        const auto view = bf16_view_parent_.find(name);
        const bool shared = view != bf16_view_parent_.end() && f.file().tensors.at(view->second).type == GGML_BF16;
        const auto & owner = shared ? view->second : name;
        const size_t offset = shared ? t.offset - f.file().tensors.at(owner).offset : 0;
        auto & r = resident_[owner]; if (!r) r = std::make_unique<Resident>();
        if (r->mem.empty()) {
            PersistentAlloc keep; const auto raw = f.tensor(owner); auto buffer = std::make_unique<Device<char>>(raw.size);
            ck(cudaMemcpy(buffer->p, raw.data, raw.size, cudaMemcpyHostToDevice)); r->mem.push_back(std::move(buffer));
        }
        return reinterpret_cast<const __nv_bfloat16 *>(r->mem[0]->p + offset);
    }
    bool is_bf16(const std::string & name) const { return file(name).file().tensors.at(name).type == GGML_BF16; }
    // a decode projection of `name` (up to 64 tokens) runs project()'s BF16 GEMV kernels on the calling stream: a fused
    // launch that reproduces those kernels (bit-identical) may take its place
    bool bf16_gemv(const std::string & name) const { return resident && !exact_f32() && !bf16_act() && !stream_ && is_bf16(name); }
    bool bf16_gemv_here(const std::string & name) const { return resident && !exact_f32() && !bf16_act() && is_bf16(name); }
    const float * dense_device(const std::string & name) const {
        auto & d = dense_dev_[name];
        // cached only once uploaded: a first use inside a decode graph capture fails its put (the step reruns plain), and a
        // buffer kept from that attempt held uninitialised weights for the rest of the process (the QSA indexer's q_norm,
        // first used by a decode past 2048 positions: every later long prompt attended to the wrong positions)
        if (!d) { PersistentAlloc keep; d = device_copy(dense(name)); }
        return d->p;
    }
    // Greedy head for the last row of a device [count][hidden] F32 block; the matrix stays resident.
    // Greedy head for every row of a device [count][hidden] F32 block in one weight read (speculative verify).
    std::vector<int> head_argmax_rows(const float * rows, int count) const {
        static const bool req_log = tqllm::debug_cstr("profile_req") != nullptr;  // diagnostic: where a slow first token goes
        const auto t0 = std::chrono::steady_clock::now();
        const auto ms = [&] { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); };
        const auto * r = &head_resident();
        const double t_res = ms();
        const size_t V = r->m.rows, H = config.hidden;
        const DraftHeadU4h * vh = dfl_verify_k3_ ? dfl_verify_k3_.get() : dfl_head_u4h_.get();
        if (!r->m.fmt->has_a8() && count >= 64 && !exact_f32() && !cpu_q8_projection && !f32_q6_projection &&
            (H % 32) == 0 && (V % 16) == 0 && tqllm_cuda::Fp8Gemm::mxfp8_supported() && ensure_head_fp8(int(V), int(H))) {
            const void * key = r->m.p;
            const __half * whp = nullptr;
            if (!head_fp8_->cached(key)) {
                const size_t need = size_t(V) * H;
                if (!fp8_tmp_ || fp8_tmp_->count < need) { PersistentAlloc keep; fp8_tmp_ = std::make_unique<Device<__half>>(need); }
                r->m.fmt->dequant_h(r->m, fp8_tmp_->p, nullptr);
                whp = fp8_tmp_->p;
            }
            const int chunk = 256;
            const size_t need_out = size_t(std::min<int>(chunk, count)) * V;
            const size_t need_scr = size_t(std::min<int>(chunk, count)) * 128 * 2;
            if (!dfl_head_logits_ || dfl_head_logits_->count < need_out) { PersistentAlloc keep; dfl_head_logits_ = std::make_unique<Device<float>>(need_out); }
            if (!dfl_verify_ids_ || dfl_verify_ids_->count < size_t(count)) { PersistentAlloc keep; dfl_verify_ids_ = std::make_unique<Device<uint32_t>>(count); }
            if (!head_arg_scr_ || head_arg_scr_->count < need_scr) { PersistentAlloc keep; head_arg_scr_ = std::make_unique<Device<uint32_t>>(need_scr); }
            reserve_dfl_head_in(count);
            tqllm_cuda::vis_f32_to_h(rows, dfl_head_in_->p, int64_t(count) * H, nullptr);
            std::vector<int> best(static_cast<size_t>(count));
            for (int b = 0; b < count; b += chunk) {
                const int cur = std::min(chunk, count - b);
                head_fp8_->quant_x(dfl_head_in_->p + size_t(b) * H, int(H), cur, int(H), nullptr);
                head_fp8_->gemm_f32(key, whp, int(V), int(H), cur, dfl_head_logits_->p, int(V), nullptr);
                tqllm_cuda::argmax_cols(dfl_head_logits_->p, int(V), cur, dfl_verify_ids_->p + b, head_arg_scr_->p, nullptr);
            }
            std::vector<uint32_t> got(static_cast<size_t>(count));
            ck(cudaMemcpy(got.data(), dfl_verify_ids_->p, size_t(count) * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            for (int t = 0; t < count; ++t) best[size_t(t)] = int(got[size_t(t)]);
            return best;
        }
        if (!r->m.fmt->has_a8() && !vh && count >= 64 && !exact_f32() && !cpu_q8_projection && !f32_q6_projection && (H % 64) == 0 && tqllm::has_mma_m16n8()) {
            const int chunk = 64;
            Device<__half> input(size_t(count) * H);
            Device<float> output(size_t(chunk) * V);
            Device<uint32_t> ids(chunk), scratch(size_t(chunk) * 128 * 2);
            tqllm_cuda::vis_f32_to_h(rows, input.p, int64_t(count) * H, nullptr);
            std::vector<int> best(static_cast<size_t>(count));
            bool ok = true;
            for (int b = 0; b < count; b += chunk) {
                const int cur = std::min(chunk, count - b);
                if (!r->m.fmt->gemm_f32(r->m, input.p + size_t(b) * H, output.p, cur, nullptr)) { ok = false; break; }
                tqllm_cuda::argmax_cols(output.p, int(V), cur, ids.p, scratch.p, nullptr);
                const auto got = ids.get();
                for (int t = 0; t < cur; ++t) best[size_t(b + t)] = int(got[t]);
            }
            if (ok) return best;
        }
        if (head_argmax_uses_topk16() && count >= 1) {
            reserve_dfl_head_in(count);
            auto ensure_f32 = [&](std::unique_ptr<Device<float>> & buf, size_t need) {
                if (!buf || buf->count < need) { PersistentAlloc keep; buf = std::make_unique<Device<float>>(need); }
            };
            auto ensure_u32 = [&](std::unique_ptr<Device<uint32_t>> & buf, size_t need) {
                if (!buf || buf->count < need) { PersistentAlloc keep; buf = std::make_unique<Device<uint32_t>>(need); }
            };
            ensure_f32(dfl_verify_scr_, (tqllm_cuda::u4h_topk16_scratch_bytes(count) + 3) / 4);
            ensure_u32(dfl_verify_ids_, size_t(count));
            if (count > 16) ensure_topk16_scratch(count);
            head_argmax_topk16_launch(*r, *vh, rows, count, dfl_head_in_->p, dfl_verify_scr_->p, dfl_verify_ids_->p);
            std::vector<uint32_t> got(static_cast<size_t>(count));
            ck(cudaMemcpy(got.data(), dfl_verify_ids_->p, size_t(count) * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            std::vector<int> best(count);
            for (int t = 0; t < count; ++t) best[size_t(t)] = int(got[size_t(t)]);
            return best;
        }
        const bool cache = !tqllm::has_mma_m16n8() && count <= 16;
        std::unique_ptr<Device<__half>> tmp_in; std::unique_ptr<Device<float>> tmp_out;
        __half * const hin = head_buf(head_in_, tmp_in, size_t(count) * H, cache);
        float * const hout = head_buf(head_out_, tmp_out, size_t(count) * V, cache);
        const double t_alloc = ms();
        head_matvec(r->m, rows, hin, hout, count, head_step(r->m, count), nullptr);
        const double t_launch = ms();
        auto best = argmax_rows_cached(hout, int(V), count);
        if (req_log) std::fprintf(stderr, "tqllm: head argmax %d rows: resident %.0f ms, alloc %.0f ms, launches %.0f ms, argmax+sync %.0f ms\n",
                                  count, t_res, t_alloc - t_res, t_launch - t_alloc, ms() - t_launch);
        return best;
    }
    bool head_argmax_uses_topk16() const {
        const auto * r = &head_resident();
        const DraftHeadU4h * vh = dfl_verify_k3_ ? dfl_verify_k3_.get() : dfl_head_u4h_.get();
        return vh && vh->rows == int(r->m.rows) && !exact_f32() && !cpu_q8_projection && !f32_q6_projection &&
               (r->m.fmt->u4h_id() == 7 || std::string(r->m.fmt->name()) == "K6T") &&
               (config.hidden % 256) == 0 && tqllm::has_mma_m16n8();
    }
    void ensure_topk16_scratch(int count) const {
        if (!head_argmax_uses_topk16() || count < 1) return;
        const size_t need = size_t(std::max(count, 64)) * 16;
        if (!dfl_verify_topv_ || dfl_verify_topv_->count < need) { PersistentAlloc keep; dfl_verify_topv_ = std::make_unique<Device<float>>(need); }
        if (!dfl_verify_topi_ || dfl_verify_topi_->count < need) { PersistentAlloc keep; dfl_verify_topi_ = std::make_unique<Device<uint32_t>>(need); }
    }
    void head_argmax_topk16_launch(const Resident & r, const DraftHeadU4h & vh, const float * rows, int count,
                                   __half * input, void * topk_scr, uint32_t * d_ids) const {
        const size_t V = r.m.rows, H = config.hidden;
        tqllm_cuda::vis_f32_to_h(rows, input, int64_t(count) * H, nullptr);
        const bool tiled = std::string(r.m.fmt->name()) == "K6T";
        if (count <= 16) {
            const int ncand = vh.is_k3
                ? tqllm_cuda::k3_topk16_chunks(vh.w4->p, vh.kr->p, input, int(V), int(H), count, topk_scr, nullptr, vh.tiled)
                : tqllm_cuda::u4h_topk16_chunks(vh.w4->p, vh.sm->p, input, int(V), int(H), count, topk_scr, nullptr, vh.tiled);
            tqllm_cuda::k6_merge_rescore_argmax(static_cast<const uint8_t *>(r.m.p), static_cast<const uint8_t *>(r.m.aux),
                                                tiled, input, topk_scr, ncand, int(H), count, d_ids, nullptr);
        } else {
            if (vh.is_k3) tqllm_cuda::k3_topk16(vh.w4->p, vh.kr->p, input, int(V), int(H), count, dfl_verify_topv_->p, dfl_verify_topi_->p, topk_scr, nullptr, vh.tiled);
            else tqllm_cuda::u4h_topk16(vh.w4->p, vh.sm->p, input, int(V), int(H), count, dfl_verify_topv_->p, dfl_verify_topi_->p, topk_scr, nullptr, vh.tiled);
            tqllm_cuda::k6_rescore_argmax(static_cast<const uint8_t *>(r.m.p), static_cast<const uint8_t *>(r.m.aux),
                                          tiled, input, dfl_verify_topi_->p, int(H), count, d_ids, nullptr);
        }
    }
    void head_argmax_into(const float * rows, int count, __half * input, float * logits, void * topk_scr,
                          uint32_t * d_ids, uint32_t * arg_scr) const {
        const auto * r = &head_resident();
        const DraftHeadU4h * vh = dfl_verify_k3_ ? dfl_verify_k3_.get() : dfl_head_u4h_.get();
        if (head_argmax_uses_topk16() && count >= 1 &&
            (count <= 16 || (dfl_verify_topv_ && dfl_verify_topv_->count >= size_t(count) * 16 &&
                             dfl_verify_topi_ && dfl_verify_topi_->count >= size_t(count) * 16))) {
            head_argmax_topk16_launch(*r, *vh, rows, count, input, topk_scr, d_ids);
            return;
        }
        head_matvec(r->m, rows, input, logits, count, head_step(r->m, count), nullptr);
        tqllm_cuda::argmax_cols(logits, int(r->m.rows), count, d_ids, arg_scr, nullptr);
    }
    static void head_matvec_a8(const Mat & m, const float * rows, float * logits, int count, cudaStream_t s);
    static void head_matvec(const Mat & m, const float * rows, __half * half, float * logits, int count, int step, cudaStream_t s) {
        if (count <= 0) return;
        const size_t h = m.cols, v = m.rows;
        if (m.fmt->has_a8()) { head_matvec_a8(m, rows, logits, count, s); return; }
        tqllm_cuda::vis_f32_to_h(rows, half, int64_t(count) * h, s);
        for (int b = 0; b < count; b += step)
            m.fmt->matvec_f32(m, half + size_t(b) * h, logits + size_t(b) * v, std::min(step, count - b), s);
    }
    bool has_a8(const std::string & name) const {
        return has_tensor(name) && has_a8_projection(uint32_t(file(name).file().tensors.at(name).type));
    }
    //columns per head launch: a several-sequence verify block (up to 32 rows) reads the head once when the format's
    // wide matvec equals its 8-column launches (max_exact_cols, tests/matvec_wide.cu at the head's shape)
    static int head_step(const Mat & m, int count) {
        return std::max(1, std::min(count, m.fmt->max_exact_cols()));
    }
    // Device argmax per row (ties -> lowest index, as std::max_element): only the ids leave the GPU.
    std::vector<int> argmax_rows_cached(const float * logits, int V, int count) const {
        std::vector<int> best(count);
        const bool cache = !tqllm::has_mma_m16n8() && count <= 16;
        std::unique_ptr<Device<uint32_t>> tmp_ids, tmp_scr;
        uint32_t * const ids = head_buf(head_ids_, tmp_ids, size_t(count), cache);
        uint32_t * const scr = head_buf(head_scr_, tmp_scr, size_t(count) * 128 * 2, cache);
        tqllm_cuda::argmax_cols(logits, V, count, ids, scr, nullptr);
        std::vector<uint32_t> got(static_cast<size_t>(count));
        ck(cudaMemcpy(got.data(), ids, size_t(count) * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        for (int t = 0; t < count; ++t) best[t] = int(got[t]);
        return best;
    }
    static std::vector<int> argmax_rows(const float * logits, int V, int count) {
        std::vector<int> best(count);
        Device<uint32_t> ids(count), scratch(size_t(count) * 128 * 2);
        tqllm_cuda::argmax_cols(logits, V, count, ids.p, scratch.p, nullptr);
        const auto got = ids.get(); for (int t = 0; t < count; ++t) best[t] = int(got[t]);
        return best;
    }
    std::vector<float> head_logits_device(const float * rows, int count) const {
        const auto * r = &head_resident();
        const size_t V = r->m.rows, H = config.hidden;
        Device<__half> input(r->m.fmt->has_a8() ? 0 : size_t(count) * H); Device<float> output(size_t(count) * V);
        head_matvec(r->m, rows, input.p, output.p, count, head_step(r->m, count), nullptr);
        return output.get();
    }
    // GPU-filtered candidate list for temperature > 0 sampling: avoids copying count*V*4 bytes to CPU and running V CPU exp()s.
    // Always true; out[i] is empty for a row whose candidates did not fit max_cand.
    bool head_filter_exp_device(const float * rows, int count, float temp, float min_p, int max_cand,
                                std::vector<std::vector<std::pair<float, int>>> & out) const {
        const auto * r = &head_resident();
        const size_t V = r->m.rows, H = config.hidden;
        Device<__half> input(r->m.fmt->has_a8() ? 0 : size_t(count) * H); Device<float> output(size_t(count) * V);
        head_matvec(r->m, rows, input.p, output.p, count, head_step(r->m, count), nullptr);
        Device<int> rmax(count), cnt(count), did(size_t(count) * max_cand);
        Device<float> dp(size_t(count) * max_cand);
        tqllm_cuda::logits_filter_exp(output.p, int(V), count, temp, min_p, rmax.p, dp.p, did.p, cnt.p, max_cand, nullptr);
        const auto h_cnt = cnt.get();
        int max_got = 0;
        // a row with more candidates than max_cand (a flat row: typically the rows after a wrong draft, which the caller
        // never reads) comes back empty and the caller reads that row's logits itself if it needs it
        for (int i = 0; i < count; ++i) if (h_cnt[i] > 0 && h_cnt[i] <= max_cand) max_got = std::max(max_got, h_cnt[i]);
        out.assign(size_t(count), {});
        std::vector<float> hp(static_cast<size_t>(max_got));
        std::vector<int> hi(static_cast<size_t>(max_got));
        for (int i = 0; i < count; ++i) {
            const int c = h_cnt[i];
            if (c <= 0 || c > max_cand) continue;
            ck(cudaMemcpy(hp.data(), dp.p + size_t(i) * max_cand, size_t(c) * sizeof(float), cudaMemcpyDeviceToHost));
            ck(cudaMemcpy(hi.data(), did.p + size_t(i) * max_cand, size_t(c) * sizeof(int), cudaMemcpyDeviceToHost));
            auto & v = out[size_t(i)]; v.resize(size_t(c));
            for (int j = 0; j < c; ++j) v[size_t(j)] = std::make_pair(hp[size_t(j)], hi[size_t(j)]);
        }
        return true;
    }
    // full/shortlist vocabulary logits of `count` BF16 rows on the device (DFlash2 drafter head), into logits [count][vocab]
    int vocab_rows() const { return int(head_resident().m.rows); }
    void reserve_dfl_head_in(int count) const {
        const size_t need = size_t(count) * size_t(config.hidden);
        if (!dfl_head_in_ || dfl_head_in_->count < need) {
            PersistentAlloc keep;
            dfl_head_in_ = std::make_unique<Device<__half>>(need);
        }
    }
    int draft_vocab_size() const {
        const auto * ids = draft_vocab();
        return ids ? int(ids->size()) : vocab_rows();
    }
    const uint32_t * draft_vocab_device() const {
        if (!draft_vocab()) return nullptr;
        if (!draft_vocab_dev_) (void) draft_head_resident();
        return draft_vocab_dev_ ? draft_vocab_dev_->p : nullptr;
    }
    const uint8_t * gpu_embd_q5k() const { return gpu_embd_q5k_ ? gpu_embd_q5k_->p : nullptr; }
    int gpu_embd_vocab() const { return gpu_embd_vocab_; }
    const uint8_t * gpu_ple_iq4nl() const { return ple_dev_iq4nl_; }
    const tqllm_cuda::PleHashDevice & gpu_ple_hash() const { return ple_hash_cfg_; }
    void prepare_gpu_ple() const {
        if (ple_dev_iq4nl_ || !resident || exact_f32() || !has_tensor("per_layer_token_embd.weight")) return;
        const auto & f = file("per_layer_token_embd.weight");
        if (f.folder() || !f.is_warmed("per_layer_token_embd.weight")) return;
        const auto & t = f.file().tensors.at("per_layer_token_embd.weight");
        if (t.type != GGML_IQ4_NL || t.ne.size() != 2 || int(t.ne[0]) != config.ple_dim || (config.ple_dim % 32)) return;
        if (config.ple.ngram < 2 || config.ple.ngram > tqllm_cuda::kMaxPleNgram || config.ple.heads_per_ngram <= 0) return;
        const int num_heads = (config.ple.ngram - 1) * config.ple.heads_per_ngram;
        if (num_heads * config.ple_dim != config.hidden) return;
        const auto v = f.tensor("per_layer_token_embd.weight");
        const long ps = sysconf(_SC_PAGESIZE);
        const size_t page = ps > 0 ? size_t(ps) : size_t(4096);
        const uintptr_t ptr = uintptr_t(v.data);
        const uintptr_t lo = ptr & ~(page - 1);
        const uintptr_t hi = (ptr + v.size + page - 1) & ~(page - 1);
        void * dev_ptr = nullptr;
        if (cudaHostRegister(reinterpret_cast<void *>(lo), hi - lo, cudaHostRegisterMapped) == cudaSuccess) {
            void * dev_lo = nullptr;
            if (cudaHostGetDevicePointer(&dev_lo, reinterpret_cast<void *>(lo), 0) == cudaSuccess && dev_lo) {
                ple_host_reg_ = reinterpret_cast<void *>(lo);
                dev_ptr = static_cast<uint8_t *>(dev_lo) + (ptr - lo);
            } else {
                cudaGetLastError();
                cudaHostUnregister(reinterpret_cast<void *>(lo));
            }
        } else {
            cudaGetLastError();
        }
        if (!dev_ptr) {
            const char * env = std::getenv("TQFN_GPU_PLE");
            if (env && std::atoi(env) == 0) return;
            std::ifstream mi("/proc/meminfo");
            const std::string text((std::istreambuf_iterator<char>(mi)), std::istreambuf_iterator<char>());
            const size_t avail = tqllm::host_available_bytes(text);
            if (avail < v.size + (size_t(32) << 30)) {
                if (tqllm::debug_on("graphs") || tqllm::debug_on("mem"))
                    std::fprintf(stderr, "tqllm: PLE gpu copy skipped (%.1f GB avail); using host gather\n", avail / 1e9);
                return;
            }
            void * hp = nullptr;
            if (cudaHostAlloc(&hp, v.size, cudaHostAllocMapped) != cudaSuccess || !hp) {
                cudaGetLastError();
                return;
            }
            const int nt = 8;
            std::vector<std::thread> th;
            th.reserve(nt);
            for (int i = 0; i < nt; ++i) {
                const size_t b = (v.size * size_t(i)) / size_t(nt);
                const size_t e = (v.size * size_t(i + 1)) / size_t(nt);
                th.emplace_back([&, b, e] { std::memcpy(static_cast<char *>(hp) + b, v.data + b, e - b); });
            }
            for (auto & t_h : th) t_h.join();
            void * dp = nullptr;
            if (cudaHostGetDevicePointer(&dp, hp, 0) != cudaSuccess || !dp) {
                cudaGetLastError();
                cudaFreeHost(hp);
                return;
            }
            ple_host_alloc_ = hp;
            dev_ptr = dp;
        }
        PersistentAlloc keep;
        const size_t m_sz = config.ple.multipliers.size();
        const size_t o_sz = config.ple.offsets.size();
        const size_t v_sz = config.ple.vocab_sizes.size();
        auto hbuf = std::make_unique<Device<uint64_t>>(m_sz + o_sz + v_sz);
        std::vector<uint64_t> flat;
        flat.reserve(m_sz + o_sz + v_sz);
        flat.insert(flat.end(), config.ple.multipliers.begin(), config.ple.multipliers.end());
        flat.insert(flat.end(), config.ple.offsets.begin(), config.ple.offsets.end());
        flat.insert(flat.end(), config.ple.vocab_sizes.begin(), config.ple.vocab_sizes.end());
        hbuf->put(flat);
        ple_hash_dev_ = std::move(hbuf);
        ple_hash_cfg_.ngram = config.ple.ngram;
        ple_hash_cfg_.heads_per_ngram = config.ple.heads_per_ngram;
        ple_hash_cfg_.eos = config.ple.eos;
        ple_hash_cfg_.ple_dim = config.ple_dim;
        ple_hash_cfg_.multipliers = ple_hash_dev_->p;
        ple_hash_cfg_.offsets = ple_hash_dev_->p + m_sz;
        ple_hash_cfg_.vocab_sizes = ple_hash_dev_->p + m_sz + o_sz;
        ple_dev_iq4nl_ = static_cast<const uint8_t *>(dev_ptr);
        std::fprintf(stderr, "tqllm: per-layer token embedding mapped to device (%.1f GB)\n", double(v.size) / 1e9);
    }
    void prepare_gpu_embd(size_t keep_free = 0) const {
        if (gpu_embd_q5k_ || !resident || exact_f32() || (config.hidden % 256) || !has_tensor("token_embd.weight")) return;
        const auto & f = file("token_embd.weight"); const auto & t = f.file().tensors.at("token_embd.weight");
        if (t.type != GGML_Q5_K || t.ne.size() < 2 || int(t.ne[0]) != config.hidden) return;
        const auto raw = f.tensor("token_embd.weight");
        if (tqllm::device_free_bytes() <= raw.size + std::max(keep_free, size_t(1024) << 20)) return;
        PersistentAlloc keep;
        auto buf = std::make_unique<Device<uint8_t>>(raw.size);
        ck(cudaMemcpy(buf->p, raw.data, raw.size, cudaMemcpyHostToDevice));
        gpu_embd_q5k_ = std::move(buf);
        gpu_embd_vocab_ = int(t.ne[1]);
    }
    std::unique_ptr<DraftHeadU4h> pack_verify_u4h(int nr_total, const std::vector<int> * ids, bool use_k3) const {
        const auto & f = file("output.weight"); const auto & t = f.file().tensors.at("output.weight");
        const int V = int(t.ne[1]), H = config.hidden;
        const auto raw = f.tensor("output.weight");
        const size_t qrow = size_t(H) / 256 * 210;
        const int alloc_rows = (nr_total + 15) / 16 * 16;
        const size_t wbytes = use_k3 ? size_t(alloc_rows) * (H / 256) * 96 : size_t(alloc_rows) * (H / 2);
        const size_t abytes = use_k3 ? size_t(alloc_rows) * (H / 256) * 20 : size_t(alloc_rows) * (H / 32) * sizeof(__half2);
        const size_t need = wbytes + abytes + (size_t(1024) << 20);
        if (tqllm::device_free_bytes() <= need) return nullptr;
        const int chunk = std::min(nr_total, 32768);
        auto du = std::make_unique<DraftHeadU4h>();
        du->rows = nr_total;
        du->is_k3 = use_k3;
        {
            PersistentAlloc keep;
            du->w4 = std::make_unique<Device<uint8_t>>(wbytes);
            if (use_k3) du->kr = std::make_unique<Device<uint8_t>>(abytes);
            else du->sm = std::make_unique<Device<__half2>>(size_t(alloc_rows) * (H / 32));
        }
        Device<char> qraw(size_t(chunk) * qrow);
        Device<int8_t> w8(size_t(chunk) * H);
        Device<__half> sc(size_t(chunk) * (H / 16));
        std::vector<char> gather_buf;
        if (ids) gather_buf.resize(size_t(chunk) * qrow);
        for (int r0 = 0; r0 < nr_total; r0 += chunk) {
            const int nr = std::min(chunk, nr_total - r0);
            const char * src = raw.data + size_t(r0) * qrow;
            if (ids) {
                for (int i = 0; i < nr; ++i) {
                    const int tid = (*ids)[size_t(r0 + i)];
                    require(tid >= 0 && tid < V, "draft vocabulary id out of range");
                    std::memcpy(gather_buf.data() + size_t(i) * qrow, raw.data + size_t(tid) * qrow, qrow);
                }
                src = gather_buf.data();
            }
            ck(cudaMemcpy(qraw.p, src, size_t(nr) * qrow, cudaMemcpyHostToDevice));
            tqllm_cuda::q6k_to_i8(qraw.p, w8.p, sc.p, nr, H, nullptr);
            if (use_k3)
                tqllm_cuda::k3_from_i8h(w8.p, sc.p,
                                        du->w4->p + size_t(r0) * (H / 256) * 96,
                                        du->kr->p + size_t(r0) * (H / 256) * 20,
                                        int64_t(nr) * H, nullptr);
            else
                tqllm_cuda::u4h_from_i8h(w8.p, sc.p,
                                         du->w4->p + size_t(r0) * (H / 2),
                                         du->sm->p + size_t(r0) * (H / 32),
                                         int64_t(nr) * H, nullptr);
        }
        if ((H % 128) == 0) {
            if (use_k3) {
                tqllm_cuda::tile_expert_rows_device(reinterpret_cast<char *>(du->w4->p), 1, alloc_rows, H, 12, nullptr);
            } else {
                tqllm_cuda::tile_expert_rows_device(reinterpret_cast<char *>(du->w4->p), 1, alloc_rows, H, 16, nullptr);
                tqllm_cuda::tile_expert_rows_device(reinterpret_cast<char *>(du->sm->p), 1, alloc_rows, H, 4, nullptr);
            }
            du->tiled = true;
        }
        ck(cudaDeviceSynchronize());
        return du;
    }
    void prepare_verify_head() const {
        if (!resident || exact_f32() || cpu_q8_projection || f32_q6_projection || !tqllm::has_mma_m16n8()) return;
        if (config.hidden % 256) return;
        const auto & f = file("output.weight"); const auto & t = f.file().tensors.at("output.weight");
        if (t.type != GGML_Q6_K) return;
        const int V = int(t.ne[1]), H = config.hidden;
        if (V <= 0 || int(t.ne[0]) != H) return;
        const char * env = std::getenv("TQFN_VERIFY_HEAD");
        if (env && std::string_view(env) == "0") return;
        const bool use_k3 = !env || std::string_view(env) != "u4h";
        if (use_k3) { if (!dfl_verify_k3_) dfl_verify_k3_ = pack_verify_u4h(V, nullptr, true); }
        else { if (!dfl_head_u4h_) dfl_head_u4h_ = pack_verify_u4h(V, nullptr, false); }
    }
    size_t verify_head_bytes() const {
        if (!dfl_verify_k3_) return 0;
        return (dfl_verify_k3_->w4 ? dfl_verify_k3_->w4->count * sizeof(uint8_t) : 0) +
               (dfl_verify_k3_->kr ? dfl_verify_k3_->kr->count * sizeof(uint8_t) : 0) +
               (dfl_verify_k3_->sm ? dfl_verify_k3_->sm->count * sizeof(__half2) : 0);
    }
    size_t release_verify_head() const {
        const size_t b = verify_head_bytes();
        if (b) { ck(cudaDeviceSynchronize()); dfl_verify_k3_.reset(); }
        return b;
    }
    void prepare_dfl_draft_head() const {
        if (!resident || exact_f32() || cpu_q8_projection || f32_q6_projection || !tqllm::has_mma_m16n8()) return;
        if (config.hidden % 256) return;
        const auto & f = file("output.weight"); const auto & t = f.file().tensors.at("output.weight");
        if (t.type != GGML_Q6_K) return;
        const int V = int(t.ne[1]), H = config.hidden;
        if (V <= 0 || int(t.ne[0]) != H) return;
        if (!dfl_head_u4h_) dfl_head_u4h_ = pack_verify_u4h(V, nullptr, false);  // drafts: 4-bit u4h; verify: 3-bit k3
        if (!dfl_verify_k3_) dfl_verify_k3_ = pack_verify_u4h(V, nullptr, true);
        if (const auto * ids = draft_vocab(); ids && !dfl_short_u4h_) {
            dfl_short_u4h_ = pack_verify_u4h(int(ids->size()), ids, false);
            if (!draft_vocab_dev_) {
                PersistentAlloc keep;
                std::vector<uint32_t> uids(ids->begin(), ids->end());
                draft_vocab_dev_ = std::make_unique<Device<uint32_t>>(uids.size());
                draft_vocab_dev_->put(uids);
            }
        }
    }
    bool has_dfl_head_fast(bool shortlist) const {
        return shortlist ? (dfl_short_u4h_ != nullptr) : (dfl_head_u4h_ != nullptr);
    }
    void draft_head_topk16_bf16(const __nv_bfloat16 * rows, int count, float * vals, uint32_t * idx, void * scratch, cudaStream_t s) const {
        const auto * ids = draft_vocab();
        const DraftHeadU4h * du = ids ? dfl_short_u4h_.get() : dfl_head_u4h_.get();
        require(du != nullptr, "draft_head_topk16_bf16: fast draft head not built");
        const int V = du->rows, H = config.hidden;
        reserve_dfl_head_in(count);
        tqllm_cuda::bf16_to_h(rows, dfl_head_in_->p, int(size_t(count) * H), s);
        if (count >= 33 && !du->is_k3 && du->tiled && (H % 64) == 0 && tqllm::has_mma_m16n8()) {
            const int chunk = std::min(count, 256);
            const size_t need_l = size_t(chunk) * size_t(V);
            const size_t need_s = size_t(chunk) * 64 * 16 * 8;
            if (!dfl_head_logits_ || dfl_head_logits_->count < need_l) {
                PersistentAlloc keep;
                dfl_head_logits_ = std::make_unique<Device<float>>(need_l);
            }
            if (!dfl_head_scr_ || dfl_head_scr_->count < need_s) {
                PersistentAlloc keep;
                dfl_head_scr_ = std::make_unique<Device<uint8_t>>(need_s);
            }
            for (int b = 0; b < count; b += chunk) {
                const int cur = std::min(chunk, count - b);
                tqllm_cuda::u4h_dense_tiled_gemm_f32(0, du->w4->p, du->sm->p, dfl_head_in_->p + size_t(b) * H,
                                                     dfl_head_logits_->p, V, H, cur, s, V);
                tqllm_cuda::topk16_big(dfl_head_logits_->p, V, cur, vals + size_t(b) * 16, idx + size_t(b) * 16,
                                       dfl_head_scr_->p, s);
            }
            return;
        }
        if (du->is_k3)
            tqllm_cuda::k3_topk16(du->w4->p, du->kr->p, dfl_head_in_->p, V, H, count, vals, idx, scratch, s, du->tiled);
        else
            tqllm_cuda::u4h_topk16(du->w4->p, du->sm->p, dfl_head_in_->p, V, H, count, vals, idx, scratch, s, du->tiled);
    }
    void draft_head_logits_bf16(const __nv_bfloat16 * rows, int count, float * logits, cudaStream_t s) const {
        const auto * ids = draft_vocab();
        if (const DraftHeadU4h * du = ids ? dfl_short_u4h_.get() : dfl_head_u4h_.get(); du && !du->tiled) {
            const size_t V = size_t(du->rows), H = config.hidden;
            reserve_dfl_head_in(count);
            tqllm_cuda::bf16_to_h(rows, dfl_head_in_->p, int(size_t(count) * H), s);
            for (int b = 0; b < count; b += 8) {
                if (du->is_k3)
                    tqllm_cuda::k3_matvec(du->w4->p, du->kr->p,
                                          dfl_head_in_->p + size_t(b) * H, logits + size_t(b) * V,
                                          int(V), int(H), std::min(8, count - b), s);
                else
                    tqllm_cuda::u4h_matvec(du->w4->p, du->sm->p,
                                           dfl_head_in_->p + size_t(b) * H, logits + size_t(b) * V,
                                           int(V), int(H), std::min(8, count - b), s);
            }
            return;
        }
        const auto & r = ids ? draft_head_resident() : head_resident();
        require(!r.m.fmt->has_a8(), "A8 BF16 head logits are not supported");
        const size_t V = r.m.rows, H = config.hidden;
        reserve_dfl_head_in(count);
        tqllm_cuda::bf16_to_h(rows, dfl_head_in_->p, int(size_t(count) * H), s);
        if (count >= 64 && !exact_f32() && !cpu_q8_projection && !f32_q6_projection &&
            (H % 32) == 0 && (V % 16) == 0 && tqllm_cuda::Fp8Gemm::mxfp8_supported() && ensure_head_fp8(int(V), int(H))) {
            const void * key = r.m.p;
            const __half * whp = nullptr;
            if (!head_fp8_->cached(key)) {
                const size_t need = size_t(V) * H;
                if (!fp8_tmp_ || fp8_tmp_->count < need) { PersistentAlloc keep; fp8_tmp_ = std::make_unique<Device<__half>>(need); }
                r.m.fmt->dequant_h(r.m, fp8_tmp_->p, s);
                whp = fp8_tmp_->p;
            }
            const int chunk = 256;
            for (int b = 0; b < count; b += chunk) {
                const int cur = std::min(chunk, count - b);
                head_fp8_->quant_x(dfl_head_in_->p + size_t(b) * H, int(H), cur, int(H), s);
                head_fp8_->gemm_f32(key, whp, int(V), int(H), cur, logits + size_t(b) * V, int(V), s);
            }
            return;
        }
        const int step = std::max(1, r.m.fmt->max_matvec_cols());
        for (int b = 0; b < count; b += step)
            r.m.fmt->matvec_f32(r.m, dfl_head_in_->p + size_t(b) * H, logits + size_t(b) * V, std::min(step, count - b), s);
    }
    void head_logits_bf16(const __nv_bfloat16 * rows, int count, float * logits, cudaStream_t s) const {
        const auto & r = head_resident();
        require(!r.m.fmt->has_a8(), "A8 BF16 head logits are not supported");
        const size_t V = r.m.rows, H = config.hidden;
        reserve_dfl_head_in(count);
        tqllm_cuda::bf16_to_h(rows, dfl_head_in_->p, int(size_t(count) * H), s);
        const int step = std::max(1, r.m.fmt->max_matvec_cols());
        for (int b = 0; b < count; b += step)
            r.m.fmt->matvec_f32(r.m, dfl_head_in_->p + size_t(b) * H, logits + size_t(b) * V, std::min(step, count - b), s);
    }
    int head_argmax_mat(const Mat & m, const float * row, float * conf) const {
        const size_t V = m.rows;
        const bool cache = !tqllm::has_mma_m16n8();
        std::unique_ptr<Device<__half>> tmp_in; std::unique_ptr<Device<float>> tmp_out;
        __half * const hin = m.fmt->has_a8() ? nullptr : head_buf(head_in_, tmp_in, size_t(config.hidden), cache);
        float * const hout = head_buf(head_out_, tmp_out, V, cache);
        head_matvec(m, row, hin, hout, 1, 1, nullptr);
        if (conf) {
            std::unique_ptr<Device<uint32_t>> tmp_pk;
            const size_t pksz = 2 + tqllm_cuda::kFnSoftmaxPeakScratch;
            uint32_t * const pk = head_buf(head_pack_, tmp_pk, pksz, cache);
            tqllm_cuda::fn_softmax_peak(hout, int(V), reinterpret_cast<float *>(pk + 1), nullptr, pk);
            std::vector<uint32_t> got(pksz);
            ck(cudaMemcpy(got.data(), pk, pksz * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            std::memcpy(conf, &got[1], sizeof(float));
            return int(got[0]);
        }
        return argmax_rows_cached(hout, int(V), 1)[0];
    }
    int head_argmax_device(const float * rows, int count, float * conf = nullptr) const {
        return head_argmax_mat(head_resident().m, rows + size_t(count - 1) * config.hidden, conf);
    }
    // Draft-only head over a token subset (TQFN_DRAFT_VOCAB = "llama-mtp-vocab-v1 V K" header + K ids): the MTP draft
    // argmax reads K rows instead of the full vocabulary. Verification keeps the full head, so output is unchanged.
    const std::vector<int> * draft_vocab() const {
        if (!draft_vocab_tried_) {
            if (const char * path = std::getenv("TQFN_DRAFT_VOCAB"); path && *path) {
                std::ifstream in(path); std::string magic; size_t V = 0, K = 0; in >> magic >> V >> K;
                require(magic == "llama-mtp-vocab-v1" && K > 0, std::string("bad draft vocabulary file ") + path);
                std::vector<int> ids(K); for (auto & v : ids) in >> v;
                require(bool(in), "draft vocabulary file truncated");
                draft_vocab_ids_ = std::move(ids);
            }
            draft_vocab_tried_ = true;
        }
        return draft_vocab_ids_.empty() ? nullptr : &draft_vocab_ids_;
    }
    const Resident & draft_head_resident() const {
        const auto * ids = draft_vocab();
        require(ids != nullptr, "draft_head_resident: TQFN_DRAFT_VOCAB is not set");
        auto & r = resident_["draft_head"]; if (!r) r = std::make_unique<Resident>();
        if (!r->m.fmt) {
            PersistentAlloc keep;
            const auto & f = file("output.weight"); const auto & t = f.file().tensors.at("output.weight");
            require(t.ne.size() == 2 && int(t.ne[0]) == config.hidden, "draft head shape differs");
            const auto * format = weight_format(t.type);
            require(format && format->basis() == Basis::Plain, "draft head needs a native plain-basis head format");
            const auto raw = f.tensor("output.weight");
            std::vector<uint32_t> uids(ids->size());
            for (size_t i = 0; i < ids->size(); ++i) {
                require((*ids)[i] >= 0 && uint64_t((*ids)[i]) < t.ne[1], "draft vocabulary id out of range");
                uids[i] = uint32_t((*ids)[i]);
            }
            uint32_t type = t.type;
            std::vector<char> sub;
            if (format->has_a8()) {
                try {
                    sub = format->slice_host_rows(raw.data, raw.size, uids.data(), uids.size());
                } catch (const std::exception & e) {
                    throw std::runtime_error(std::string("draft vocabulary (--draft-vocab / TQFN_DRAFT_VOCAB): ") + e.what());
                }
            } else {
                const size_t row_bytes = raw.size / size_t(t.ne[1]);
                sub.resize(ids->size() * row_bytes);
                for (size_t i = 0; i < ids->size(); ++i)
                    std::memcpy(sub.data() + i * row_bytes, raw.data + size_t((*ids)[i]) * row_bytes, row_bytes);
                if (tqllm::flashnext::draft_head_as_q4_0(t.type) && config.hidden % 32 == 0) {
                    const size_t H = size_t(config.hidden), q_row = H / 32 * 18;
                    std::vector<char> q4(ids->size() * q_row); std::vector<float> row(H);
                    for (size_t i = 0; i < ids->size(); ++i) {
                        tqllm::dequantize_host(t.type, sub.data() + i * row_bytes, row.data(), int64_t(H));
                        tqllm::quantize_q4_0_host(row.data(), q4.data() + i * q_row, int64_t(H));
                    }
                    sub = std::move(q4); type = 2;
                }
            }
            Upload upload = [&](const void * data, size_t bytes) {
                auto buffer = std::make_unique<Device<char>>(bytes);
                ck(cudaMemcpy(buffer->p, data, bytes, cudaMemcpyHostToDevice));
                const void * ptr = buffer->p; r->mem.push_back(std::move(buffer)); return ptr;
            };
            r->m = weight_format(type)->load(sub, int(ids->size()), config.hidden, upload, nullptr);
            tqllm::tile_dense(r->m);
            if (!draft_vocab_dev_) {
                draft_vocab_dev_ = std::make_unique<Device<uint32_t>>(uids.size());
                draft_vocab_dev_->put(uids);
            }
        }
        return *r;
    }
    // conf (optional): the draft's top softmax probability over the draft vocabulary (FnConfig::draft_tau)
    int draft_head_argmax_device(const float * rows, int count, float * conf = nullptr) const {
        const auto * ids = draft_vocab();
        if (!ids) return head_argmax_device(rows, count, conf);
        return (*ids)[size_t(head_argmax_mat(draft_head_resident().m, rows + size_t(count - 1) * config.hidden, conf))];
    }
    // draft_head_argmax_device into fixed buffers, capturable: the draft-vocabulary (or vocabulary) index of the last row's
    // argmax to pack[0], its softmax peak to pack[1] (pack holds 2 + kFnSoftmaxPeakScratch); logits holds draft_head_rows()
    // noise (optional, with its kFnCoupledPickScratch floats): a sampled request's coupled pick replaces the argmax in pack[0]
    // (fn_coupled_pick; pos_step: this draft's offset from noise->pos); pack[1] stays the argmax's softmax peak
    void draft_head_argmax_into(const float * rows, int count, __half * input, float * logits, uint32_t * pack,
                                const tqllm_cuda::FnDraftNoise * noise = nullptr, float * noise_scratch = nullptr, int pos_step = 0) const {
        const auto * ids = draft_vocab();
        const auto & r = ids ? draft_head_resident() : head_resident();
        const uint32_t * dmap = ids ? draft_vocab_device() : nullptr;
        head_matvec(r.m, rows + size_t(count - 1) * config.hidden, input, logits, 1, 1, nullptr);
        tqllm_cuda::fn_softmax_peak(logits, int(r.m.rows), reinterpret_cast<float *>(pack + 1), nullptr, pack, dmap);
        if (noise) tqllm_cuda::fn_coupled_pick(logits, int(r.m.rows), reinterpret_cast<const float *>(pack + 1) + 1, pack, dmap, noise, noise_scratch, pos_step, nullptr);
    }
    int draft_head_rows() const { return draft_vocab() ? int(draft_vocab()->size()) : int(head_resident().m.rows); }
    int draft_head_token(uint32_t idx) const { return draft_vocab() ? (*draft_vocab())[size_t(idx)] : int(idx); }
    // draft_head_argmax_device for every row of a device [count][hidden] F32 block: one weight read, one readback
    std::vector<int> draft_head_argmax_many(const float * rows, int count) const {
        const auto * ids = draft_vocab();
        if (!ids) return head_argmax_rows(rows, count);
        if (count == 1) return {draft_head_argmax_device(rows, 1)};
        const auto & r = draft_head_resident();
        const size_t K = ids->size(), H = config.hidden;
        const bool cache = !tqllm::has_mma_m16n8() && count <= 16;
        std::unique_ptr<Device<__half>> tmp_in; std::unique_ptr<Device<float>> tmp_out;
        __half * const hin = r.m.fmt->has_a8() ? nullptr : head_buf(head_in_, tmp_in, size_t(count) * H, cache);
        float * const hout = head_buf(head_out_, tmp_out, size_t(count) * K, cache);
        head_matvec(r.m, rows, hin, hout, count, head_step(r.m, count), nullptr);
        auto best = argmax_rows_cached(hout, int(K), count);
        for (auto & v : best) v = (*ids)[size_t(v)];
        return best;
    }
    const Resident & head_resident() const {
        static const bool req_log = tqllm::debug_cstr("profile_req") != nullptr;
        const auto t0 = std::chrono::steady_clock::now();
        const auto & f = file("output.weight"); const auto & t = f.file().tensors.at("output.weight");
        auto & r = resident_["output.weight"]; if (!r) r = std::make_unique<Resident>();
        if (req_log) std::fprintf(stderr, "tqllm: head_resident: file lookup %.0f ms, %s\n",
                                  std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(), r->m.fmt ? "resident" : "LOADING");
        if (!r->m.fmt) {
            PersistentAlloc keep;
            const auto * format = weight_format(t.type);
            require(format && format->basis() == Basis::Plain, "decode needs a native plain-basis head format");
            Upload upload = [&](const void * data, size_t bytes) {
                auto buffer = std::make_unique<Device<char>>(bytes);
                ck(cudaMemcpy(buffer->p, data, bytes, cudaMemcpyHostToDevice));
                const void * ptr = buffer->p; r->mem.push_back(std::move(buffer)); return ptr;
            };
            const auto raw = f.tensor("output.weight");
            r->m = format->load(std::vector<char>(raw.data, raw.data + raw.size), int(t.ne[1]), config.hidden, upload, nullptr);
            tqllm::tile_dense(r->m);
            if (req_log) std::fprintf(stderr, "tqllm: head_resident: rebuilt in %.0f ms\n", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
        return *r;
    }
    std::vector<float> head_logits_rows(const std::vector<float> & rows, int count) const {
        const auto & f = file("output.weight"); const auto & t = f.file().tensors.at("output.weight");
        require(t.ne.size() == 2 && t.ne[0] == uint64_t(config.hidden) && rows.size() == size_t(count) * t.ne[0], "head shape differs");
        const auto * format = weight_format(t.type);
        require(format && format->basis() == Basis::Plain, "chain diagnostic needs a native plain-basis head format");
        const auto raw = f.tensor("output.weight");
        std::vector<std::unique_ptr<Device<char>>> allocations;
        Upload upload = [&](const void * data, size_t bytes) {
            auto buffer = std::make_unique<Device<char>>(bytes);
            ck(cudaMemcpy(buffer->p, data, bytes, cudaMemcpyHostToDevice));
            const void * result = buffer->p; allocations.push_back(std::move(buffer)); return result;
        };
        const auto matrix = format->load(std::vector<char>(raw.data, raw.data + raw.size), int(t.ne[1]), config.hidden, upload, nullptr);
        const size_t h = t.ne[0], V = t.ne[1];
        std::vector<float> out(size_t(count) * V);
        Device<float> input(h), output(V); Device<__half> half(matrix.fmt->has_a8() ? 0 : h); std::vector<float> row(h);
        for (int r = 0; r < count; ++r) {
            std::copy_n(rows.data() + size_t(r) * h, h, row.data());
            input.put(row);
            head_matvec(matrix, input.p, half.p, output.p, 1, 1, nullptr);
            const auto o = output.get();
            std::copy(o.begin(), o.end(), out.begin() + size_t(r) * V);
        }
        return out;
    }
    // a projection of `name` takes a caller's FP16 image of its input (SharedInput): resident quantised weights
    bool takes_half_input(const std::string & name) const {
        const uint32_t ty = file(name).file().tensors.at(name).type;
        if (!resident || cpu_q8_projection || exact_f32() || ty == GGML_TQ3_4S || ty == GGML_F32 || ty == GGML_BF16 || ty == GGML_F16)
            return false;
        return !has_a8_projection(ty);
    }
    static bool has_a8_projection(uint32_t type) {
        const auto * f = weight_format(type);
        return f && f->has_a8();
    }
    // Fused gate + up + SwiGLU for two resident Q8_0 (I8H) projections (1..8 tokens).
    static int batch_fp8_min() { return 65; }
    bool batch_fp8_active(int tokens) const {
        return rt.block_seqs > 1 && batch_fp8_min() > 0 && tokens >= batch_fp8_min();
    }
    bool decode_mma_tokens_ok(int tokens) const {
        if (tokens < 1) return false;
        if (rt.block_seqs > 1) return true;
        const int lim = (!run.exact && tqllm::has_mma_m16n8()) ? 16 : 8;
        return tokens <= lim && (run.tune.dense_min <= 0 || tokens < run.tune.dense_min);
    }
    bool project_i8h_swiglu(const std::string & gate_name, const std::string & up_name, const float * input,
                            float * out, __half * out_h, int cols, int rows, int tokens) const {
        if (!resident || exact_f32() || cpu_q8_projection || !decode_mma_tokens_ok(tokens) || batch_fp8_active(tokens) || cols % 64) return false;
        const bool use_mma = tqllm::flashnext::i8h_use_mma(
            run.exact, tqllm::has_mma_m16n8(), rows > 1024 || cols > 2048, (rows >= 256 && cols >= 2048) ? tokens : 0, 8);
        const auto & tg = file(gate_name).file().tensors.at(gate_name);
        const auto & tu = file(up_name).file().tensors.at(up_name);
        if (tg.type != GGML_Q8_0 || tu.type != GGML_Q8_0) return false;
        if (tg.ne != std::vector<uint64_t>{uint64_t(cols), uint64_t(rows)} || tu.ne != tg.ne) return false;
        auto & rg = resident_[gate_name]; if (!rg) rg = std::make_unique<Resident>();
        auto & ru = resident_[up_name]; if (!ru) ru = std::make_unique<Resident>();
        load_native(*rg, gate_name, rows, cols);
        load_native(*ru, up_name, rows, cols);
        const bool shared = half_src_ == input && half_count_ == size_t(cols) * tokens;
        Device<__half> x(shared ? 1 : size_t(cols) * tokens);
        const __half * xp = shared ? half_ : x.p;
        if (!shared) tqllm_cuda::vis_f32_to_h(input, x.p, int64_t(x.count), stream_);
        const auto kern = tqllm::flashnext::i8h_kernel(use_mma, tqllm::has_mma_m16n8(), tokens, cols);
        if (kern == tqllm::flashnext::I8hKernel::Mma)
            tqllm_cuda::i8h_mma_swiglu(static_cast<const int8_t *>(rg->m.p), static_cast<const __half *>(rg->m.aux),
                                       static_cast<const int8_t *>(ru->m.p), static_cast<const __half *>(ru->m.aux),
                                       xp, out, out_h, rows, cols, tokens, stream_);
        else if (kern == tqllm::flashnext::I8hKernel::Volta)
            tqllm_cuda::volta::kq_i8h_swiglu(static_cast<const int8_t *>(rg->m.p), static_cast<const __half *>(rg->m.aux),
                                             static_cast<const int8_t *>(ru->m.p), static_cast<const __half *>(ru->m.aux),
                                             xp, out, out_h, rows, cols, tokens, stream_);
        else
            tqllm_cuda::i8h_gate_up_swiglu(static_cast<const int8_t *>(rg->m.p), static_cast<const __half *>(rg->m.aux),
                                           static_cast<const int8_t *>(ru->m.p), static_cast<const __half *>(ru->m.aux),
                                           xp, out, out_h, rows, cols, tokens, stream_);
        return true;
    }
    // Fused down_inject Q8_0 matvec + split to FP16 lowh [n][lr] and F32 inject [n][streams] (1..8 tokens).
    bool project_i8h_split(const std::string & name, const __half * xp, __half * lowh, float * inject,
                           int cols, int lr, int streams, int tokens) const {
        if (!resident || exact_f32() || cpu_q8_projection || !decode_mma_tokens_ok(tokens) || cols % 64) return false;
        const bool use_mma = tqllm::flashnext::i8h_use_mma(
            run.exact, tqllm::has_mma_m16n8() && cols >= 2048 && (lr + streams) <= 1024, (lr + streams) > 512, tokens, 32);
        const auto & t = file(name).file().tensors.at(name);
        if (t.type != GGML_Q8_0 || t.ne != std::vector<uint64_t>{uint64_t(cols), uint64_t(lr + streams)}) return false;
        auto & r = resident_[name]; if (!r) r = std::make_unique<Resident>();
        load_native(*r, name, lr + streams, cols);
        if (batch_fp8_active(tokens) && !stream_ && !f32_q6_projection && (cols % 32) == 0 &&
            tqllm_cuda::Fp8Gemm::mxfp8_supported() && ensure_fp8()) {
            const int rows = lr + streams, ld = (rows + 15) & ~15;
            const void * key = tqllm::device_free_bytes() > (size_t(1024) << 20) ? r->m.p : nullptr;
            const __half * whp = nullptr;
            if (!key || !fp8_->cached(key)) {
                const size_t need = size_t(ld) * cols;
                if (!fp8_tmp_ || fp8_tmp_->count < need) { PersistentAlloc keep; fp8_tmp_ = std::make_unique<Device<__half>>(need); }
                r->m.fmt->dequant_h(r->m, fp8_tmp_->p, nullptr);
                if (ld > rows) ck(cudaMemsetAsync(fp8_tmp_->p + size_t(rows) * cols, 0, size_t(ld - rows) * cols * sizeof(__half), nullptr));
                whp = fp8_tmp_->p;
            }
            if (!(half_src_ && fp8_x_ptr_ == xp && fp8_x_tok_ == tokens && fp8_x_k_ == cols)) {
                fp8_->quant_x(xp, cols, tokens, cols, nullptr);
                if (half_src_) { fp8_x_ptr_ = xp; fp8_x_tok_ = tokens; fp8_x_k_ = cols; }
            }
            Device<float> tmp_y(size_t(tokens) * ld);
            fp8_->gemm_f32(key, whp, ld, cols, tokens, tmp_y.p, ld, nullptr);
            tqllm_cuda::hc_low_split_h(tmp_y.p, ld, lr, streams, lowh, inject, tokens, nullptr);
            return true;
        }
        const auto kern = tqllm::flashnext::i8h_kernel(use_mma, tqllm::has_mma_m16n8(), tokens, cols);
        if (kern == tqllm::flashnext::I8hKernel::Mma)
            tqllm_cuda::i8h_mma_split_k4(static_cast<const int8_t *>(r->m.p), static_cast<const __half *>(r->m.aux),
                                         xp, lowh, inject, lr, streams, cols, tokens, stream_);
        else if (kern == tqllm::flashnext::I8hKernel::Volta)
            tqllm_cuda::volta::kq_i8h_split(static_cast<const int8_t *>(r->m.p), static_cast<const __half *>(r->m.aux),
                                            xp, lowh, inject, lr, streams, cols, tokens, stream_);
        else
            tqllm_cuda::i8h_matvec_fast_split(static_cast<const int8_t *>(r->m.p), static_cast<const __half *>(r->m.aux),
                                              xp, lowh, inject, lr, streams, cols, tokens, stream_);
        return true;
    }
    // Paired Q8_0 matvec for two same-shape matrices sharing one input (e.g. ssm_alpha + ssm_beta, attn_k + attn_v).
    bool project_i8h_pair(const std::string & na, const std::string & nb, const float * input,
                          float * ya, float * yb, int cols, int rows, int tokens) const {
        if (!resident || exact_f32() || cpu_q8_projection || tokens < 1 || (tokens > 8 && rt.block_seqs <= 1) || batch_fp8_active(tokens) || cols % 64) return false;
        const bool use_mma = tqllm::has_mma_m16n8();
        const auto & ta = file(na).file().tensors.at(na);
        const auto & tb = file(nb).file().tensors.at(nb);
        if (ta.type != GGML_Q8_0 || tb.type != GGML_Q8_0) return false;
        if (ta.ne != std::vector<uint64_t>{uint64_t(cols), uint64_t(rows)} || tb.ne != ta.ne) return false;
        auto & ra = resident_[na]; if (!ra) ra = std::make_unique<Resident>();
        auto & rb = resident_[nb]; if (!rb) rb = std::make_unique<Resident>();
        load_native(*ra, na, rows, cols);
        load_native(*rb, nb, rows, cols);
        const bool shared = half_src_ == input && half_count_ == size_t(cols) * tokens;
        Device<__half> x(shared ? 1 : size_t(cols) * tokens);
        const __half * xp = shared ? half_ : x.p;
        if (!shared) tqllm_cuda::vis_f32_to_h(input, x.p, int64_t(x.count), stream_);
        if (use_mma)
            tqllm_cuda::i8h_mma_pair(static_cast<const int8_t *>(ra->m.p), static_cast<const __half *>(ra->m.aux),
                                     static_cast<const int8_t *>(rb->m.p), static_cast<const __half *>(rb->m.aux),
                                     xp, ya, yb, rows, cols, tokens, stream_);
        else
            tqllm_cuda::i8h_matvec_fast_pair(static_cast<const int8_t *>(ra->m.p), static_cast<const __half *>(ra->m.aux),
                                             static_cast<const int8_t *>(rb->m.p), static_cast<const __half *>(rb->m.aux),
                                             xp, ya, yb, rows, cols, tokens, stream_);
        return true;
    }
    bool project_k6h_swiglu(const std::string & gate_name, const std::string & up_name, const float * input,
                            float * out, __half * out_h, int cols, int rows, int tokens) const {
        if (tqllm::has_mma_m16n8() || !resident || exact_f32() || cpu_q8_projection || f32_q6_projection || tokens < 1 || tokens > 8 || cols % 256)
            return false;
        const auto & tg = file(gate_name).file().tensors.at(gate_name);
        const auto & tu = file(up_name).file().tensors.at(up_name);
        if (tg.type != GGML_Q6_K || tu.type != GGML_Q6_K) return false;
        if (tg.ne != std::vector<uint64_t>{uint64_t(cols), uint64_t(rows)} || tu.ne != tg.ne) return false;
        auto & rg = resident_[gate_name]; if (!rg) rg = std::make_unique<Resident>();
        auto & ru = resident_[up_name]; if (!ru) ru = std::make_unique<Resident>();
        load_native(*rg, gate_name, rows, cols);
        load_native(*ru, up_name, rows, cols);
        const bool shared = half_src_ == input && half_count_ == size_t(cols) * tokens;
        Device<__half> x(shared ? 1 : size_t(cols) * tokens);
        const __half * xp = shared ? half_ : x.p;
        if (!shared) tqllm_cuda::vis_f32_to_h(input, x.p, int64_t(x.count), stream_);
        return tqllm_cuda::volta::kq_k6_swiglu(static_cast<const uint8_t *>(rg->m.p), rg->m.aux,
                                               static_cast<const uint8_t *>(ru->m.p), ru->m.aux,
                                               xp, out, out_h, rows, cols, tokens, stream_);
    }
    bool project_k6h_pair(const std::string & na, const std::string & nb, const float * input,
                          float * ya, float * yb, int cols, int rows_a, int rows_b, int tokens) const {
        if (tqllm::has_mma_m16n8() || !resident || exact_f32() || cpu_q8_projection || f32_q6_projection || tokens < 1 || tokens > 8 || cols % 256)
            return false;
        const auto & ta = file(na).file().tensors.at(na);
        const auto & tb = file(nb).file().tensors.at(nb);
        if (ta.type != GGML_Q6_K || tb.type != GGML_Q6_K) return false;
        if (ta.ne != std::vector<uint64_t>{uint64_t(cols), uint64_t(rows_a)} || tb.ne != std::vector<uint64_t>{uint64_t(cols), uint64_t(rows_b)})
            return false;
        auto & ra = resident_[na]; if (!ra) ra = std::make_unique<Resident>();
        auto & rb = resident_[nb]; if (!rb) rb = std::make_unique<Resident>();
        load_native(*ra, na, rows_a, cols);
        load_native(*rb, nb, rows_b, cols);
        const bool shared = half_src_ == input && half_count_ == size_t(cols) * tokens;
        Device<__half> x(shared ? 1 : size_t(cols) * tokens);
        const __half * xp = shared ? half_ : x.p;
        if (!shared) tqllm_cuda::vis_f32_to_h(input, x.p, int64_t(x.count), stream_);
        return tqllm_cuda::volta::kq_k6_pair(static_cast<const uint8_t *>(ra->m.p), ra->m.aux,
                                             static_cast<const uint8_t *>(rb->m.p), rb->m.aux,
                                             xp, ya, yb, rows_a, rows_b, cols, tokens, stream_);
    }
    bool project_u4h_pair(const std::string & na, const std::string & nb, const float * input,
                          float * ya, float * yb, int cols, int rows_a, int rows_b, int tokens) const {
        const bool use_mma = tqllm::has_mma_m16n8();
        if (!resident || exact_f32() || cpu_q8_projection || f32_q6_projection || tokens < 1 ||
            (use_mma ? (tokens > 8 && rt.block_seqs <= 1) : tokens > 16) || batch_fp8_active(tokens) || cols % (use_mma ? 64 : 32))
            return false;
        const auto & ta = file(na).file().tensors.at(na);
        const auto & tb = file(nb).file().tensors.at(nb);
        if (ta.type == GGML_BF16 || tb.type == GGML_BF16) return false;
        const auto * fa0 = dense_format(ta.type); const auto * fb0 = dense_format(tb.type);
        if (!fa0 || !fb0 || fa0->basis() != Basis::Plain || fb0->basis() != Basis::Plain) return false;
        if (ta.ne != std::vector<uint64_t>{uint64_t(cols), uint64_t(rows_a)} ||
            tb.ne != std::vector<uint64_t>{uint64_t(cols), uint64_t(rows_b)}) return false;
        auto & ra = resident_[na]; if (!ra) ra = std::make_unique<Resident>();
        auto & rb = resident_[nb]; if (!rb) rb = std::make_unique<Resident>();
        load_native(*ra, na, rows_a, cols);
        load_native(*rb, nb, rows_b, cols);
        bool dt_a = false, dt_b = false;
        const int fmt_a = ra->m.fmt->pair_matvec_id(dt_a), fmt_b = rb->m.fmt->pair_matvec_id(dt_b);
        if (fmt_a < 0 || fmt_a != fmt_b || dt_a != dt_b) return false;
        if (!use_mma && (dt_a || !tqllm_cuda::volta::kq_supported(fmt_a) || (fmt_a != 15 && fmt_a != 18 && fmt_a != 14 && cols % 256)))
            return false;
        const bool shared = half_src_ == input && half_count_ == size_t(cols) * tokens;
        Device<__half> x(shared ? 1 : size_t(cols) * tokens);
        const __half * xp = shared ? half_ : x.p;
        if (!shared) tqllm_cuda::vis_f32_to_h(input, x.p, int64_t(x.count), stream_);
        if (use_mma)
            return tqllm_cuda::u4h_pair_matvec_f32(fmt_a, dt_a,
                                                   static_cast<const uint8_t *>(ra->m.p), ra->m.aux, rows_a, ya,
                                                   static_cast<const uint8_t *>(rb->m.p), rb->m.aux, rows_b, yb,
                                                   xp, cols, tokens, stream_);
        return tqllm_cuda::volta::kq_pair_f32(fmt_a,
                                              static_cast<const uint8_t *>(ra->m.p), ra->m.aux, rows_a, ya,
                                              static_cast<const uint8_t *>(rb->m.p), rb->m.aux, rows_b, yb,
                                              xp, cols, tokens, stream_);
    }
    // Fused Q6_K hc_*_up (4*h x 256) + hc_mix_rs (1..8 tokens).
    bool project_k6_hc_up_mix_rs(const std::string & name, const __half * lowh,
                                 const float * rs_x, const float * rs, const float * rs_gamma,
                                 float * mixed, __half * mixed_h, int h, int streams, int lr, int tokens) const {
        if (!resident || exact_f32() || cpu_q8_projection || f32_q6_projection || streams != 4 || lr != 256 || tokens < 1 || (tokens > 8 && rt.block_seqs <= 1) || batch_fp8_active(tokens))
            return false;
        const auto & t = file(name).file().tensors.at(name);
        if (t.type != GGML_Q6_K || t.ne != std::vector<uint64_t>{256u, uint64_t(4 * h)}) return false;
        auto & r = resident_[name]; if (!r) r = std::make_unique<Resident>();
        load_native(*r, name, 4 * h, 256);
        if (tqllm::has_mma_m16n8()) {
            const bool tiled = r->m.fmt && std::string_view(r->m.fmt->name()) == "K6T";
            tqllm_cuda::k6_mma_hc_up_mix_rs(static_cast<const uint8_t *>(r->m.p), static_cast<const uint8_t *>(r->m.aux),
                                             tiled, lowh, rs_x, rs, rs_gamma, mixed, mixed_h, h, tokens, stream_);
            return true;
        }
        return tqllm_cuda::volta::kq_k6_hc_up_mix_rs(static_cast<const uint8_t *>(r->m.p), r->m.aux,
                                                     lowh, rs_x, rs, rs_gamma, mixed, mixed_h, h, tokens, stream_);
    }
    bool prepare_mxfp8_pre_x(const std::string & name, int cols, int rows, int tokens, uint8_t ** out_x8, uint8_t ** out_sx) const {
        if (!resident || ((rt.block_seqs > 1 || run.tune.dense_min <= 0 || tokens < run.tune.dense_min) && !batch_fp8_active(tokens)) ||
            !prefill_mxfp8_on() || dense_int8_mode() || f32_q6_projection || exact_f32() || cpu_q8_projection ||
            (cols % 32) || (rows % 16) || !tqllm_cuda::Fp8Gemm::mxfp8_supported() ||
            has_a8_projection(file(name).file().tensors.at(name).type) || !ensure_fp8())
            return false;
        return fp8_->prepare_prequant_x(tokens, cols, out_x8, out_sx);
    }
    static int dense_int8_mode() { static const int v = std::getenv("TQFN_DENSE_INT8") ? std::atoi(std::getenv("TQFN_DENSE_INT8")) : 0; return v; }
    void project_a8_dense(const std::string & name, const float * input, float * output, __half * output_h,
                          int cols, int rows, int tokens, bool prequant_x) const;
    // output_h: FP16 output instead of `output` (null then). The dense FP16 GEMM rounds its fp32 sums to FP16 once; every
    // other path computes fp32 and converts.
    void project(const std::string & name, const float * input, float * output, int cols, int rows, int tokens, __half * output_h = nullptr,
                 bool prequant_x = false) const {
        const auto & f = file(name); const auto & t = f.file().tensors.at(name);
        require(t.ne == std::vector<uint64_t>{uint64_t(cols), uint64_t(rows)},
                "stage projection shape/type differs: " + name);
        const bool quantised = t.type != GGML_TQ3_4S && t.type != GGML_F32 && t.type != GGML_BF16 && t.type != GGML_F16;
        const auto * format = quantised ? dense_format(t.type) : nullptr;
        if (format && format->has_a8()) { project_a8_dense(name, input, output, output_h, cols, rows, tokens, prequant_x); return; }
        if (output_h) {
            const bool mxfp8_h = resident && (rt.block_seqs <= 1 || batch_fp8_active(tokens)) && prefill_mxfp8_on() && tqllm_cuda::Fp8Gemm::mxfp8_supported() &&
                                 (cols % 32 == 0) && (rows % 16 == 0) &&
                                 ((run.tune.dense_min > 0 && tokens >= run.tune.dense_min) || batch_fp8_active(tokens)) && ensure_fp8();
            const int dense_deq_h = !tqllm::has_mma_m16n8() ? 65 : (run.tune.dense_cache_mb > 0 ? run.tune.dense_min : 0);
            const bool fp16_deq_h = resident && rt.block_seqs <= 1 && dense_deq_h > 0 && tokens >= dense_deq_h;
            const bool dense_h = quantised && !exact_f32() && !(f32_q6_projection && t.type == GGML_Q6_K) && !cpu_q8_projection &&
                                 !(dense_int8_mode() && tokens > 64 && cols % 64 == 0) && (fp16_deq_h || mxfp8_h);
            if (!dense_h) {
                Device<float> y(size_t(rows) * tokens); project(name, input, y.p, cols, rows, tokens);
                tqllm_cuda::vis_f32_to_h(y.p, output_h, int64_t(y.count), nullptr); return;
            }
        }
        require(!owners_.count(name.substr(0, name.size() - 6) + "input_scale"), "HC input scale needs an explicit implementation");
        if (f32_q6_projection && t.type == GGML_Q6_K) {
            require(cols % 256 == 0, "Q6_K diagnostic needs 256-column blocks");
            std::vector<float> values(size_t(cols) * tokens);
            ck(cudaMemcpy(values.data(), input, values.size() * sizeof(float), cudaMemcpyDeviceToHost));
            cpu_q8k_round(values);
            Device<float> x(values.size()), w(size_t(cols) * rows);
            x.put(values); w.put(dense(name, 128 * 1024 * 1024));
            cublasHandle_t handle = nullptr;
            require(cublasCreate(&handle) == CUBLAS_STATUS_SUCCESS, "cannot create Q6_K diagnostic handle");
            require(cublasSetMathMode(handle, CUBLAS_PEDANTIC_MATH) == CUBLAS_STATUS_SUCCESS,
                    "cannot select Q6_K diagnostic math mode");
            const float alpha = 1.f, beta = 0.f;
            const auto rc = cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, rows, tokens, cols, &alpha,
                                       w.p, cols, x.p, cols, &beta, output, rows);
            const auto finished = cudaDeviceSynchronize(); cublasDestroy(handle);
            require(rc == CUBLAS_STATUS_SUCCESS, "Q6_K diagnostic projection failed"); ck(finished);
            return;
        }
        if (quantised && !exact_f32()) {
            require(format && format->basis() == Basis::Plain, "native stage projection format unsupported: " + name);
            Resident local; Resident * slot = &local;
            if (resident) { auto & r = resident_[name]; if (!r) r = std::make_unique<Resident>(); slot = r.get(); }
            load_native(*slot, name, rows, cols);
            const Mat & matrix = slot->m;
            require(matrix.fmt && matrix.fmt->basis() == Basis::Plain, "stage loader changed basis");
            const bool shared = !prequant_x && half_src_ == input && half_count_ == size_t(cols) * tokens;
            Device<__half> x(shared || prequant_x ? 1 : size_t(cols) * tokens);
            const __half * xp = shared ? half_ : x.p;
            if (shared || prequant_x) {
            } else if (cpu_q8_projection) {
                if (cols % 256 == 0 && t.type != GGML_IQ4_NL && !round32_gpu_side(name)) tqllm_cuda::gsq_q8k_round_h(input, x.p, x.count, nullptr);
                else tqllm_cuda::gsq_q8_round_h(input, x.p, x.count, nullptr);
                if (validate_gsq_round) {
                    std::vector<float> values(x.count);
                    ck(cudaMemcpy(values.data(), input, values.size() * sizeof(float), cudaMemcpyDeviceToHost));
                    validate_round(x, std::move(values), cols % 256 == 0 && t.type != GGML_IQ4_NL, name);
                }
            } else {
                tqllm_cuda::vis_f32_to_h(input, x.p, int64_t(x.count), tokens <= 64 ? stream_ : nullptr);
            }
            // TQFN_PROJ_GEMM (default on): prefill chunks above 64 tokens use the u4h-family GEMM (weights once per 64 tokens);
            // decode, verify and short chunks keep the exact matvec path
            // TQFN_DENSE_INT8: int8 activations for the dense prefill projections (1 per-32 scales, 2 per token)
            const int dense_int8 = dense_int8_mode();
            if (dense_int8 && tokens > 64 && cols % 64 == 0) {
                Device<int8_t> xq8(size_t(cols) * tokens); Device<float> xs8(size_t(tokens) * (cols / 32)); Device<int16_t> xsum8(size_t(tokens) * (cols / 32) * 2);
                tqllm_cuda::k_quant_act_rows(xp, nullptr, nullptr, 0, 0, tokens, cols, xq8.p, xs8.p, xsum8.p, nullptr, dense_int8);
                if (matrix.fmt->gemm_i8_f32(matrix, xq8.p, xs8.p, xsum8.p, output, tokens, nullptr, dense_int8)) {
                    if (!resident) ck(cudaDeviceSynchronize());
                    return;
                }
            }
            // SM121 resident MXFP8 prefill GEMM: quantise and cache each weight once; skip FP16 dequant on reuse
            const bool fp8_batch = batch_fp8_active(tokens);
            const bool mxfp8_prefill = resident && ((rt.block_seqs <= 1 && run.tune.dense_min > 0 && tokens >= run.tune.dense_min) || fp8_batch) &&
                                         prefill_mxfp8_on() && tqllm_cuda::Fp8Gemm::mxfp8_supported() && !f32_q6_projection &&
                                         (cols % 32 == 0) && (rows % 16 == 0) && ensure_fp8();
            if (mxfp8_prefill) {
                const void * key = (name != "output.weight" && name != "draft_head") ? matrix.p : nullptr;
                const __half * whp = nullptr;
                if (!key || !fp8_->cached(key)) {
                    const size_t need = size_t(rows) * cols;
                    if (!fp8_tmp_ || fp8_tmp_->count < need) {
                        PersistentAlloc keep;
                        fp8_tmp_ = std::make_unique<Device<__half>>(need);
                    }
                    matrix.fmt->dequant_h(matrix, fp8_tmp_->p, nullptr);
                    whp = fp8_tmp_->p;
                }
                if (!prequant_x && !(shared && fp8_x_ptr_ == xp && fp8_x_tok_ == tokens && fp8_x_k_ == cols)) {
                    fp8_->quant_x(xp, cols, tokens, cols, nullptr);
                    if (shared) { fp8_x_ptr_ = xp; fp8_x_tok_ = tokens; fp8_x_k_ = cols; }
                }
                if (prequant_x) fp8_x_ptr_ = nullptr;
                if (output_h) fp8_->gemm(key, whp, rows, cols, tokens, output_h, rows, nullptr, nullptr);
                else          fp8_->gemm_f32(key, whp, rows, cols, tokens, output, rows, nullptr);
                return;
            }
            // dense FP16 cache (Strata's dense path, --dense-cache-mb): chunks of >= 256 tokens dequantise the weight to fp16 once and run one
            // cuBLAS fp16 tensor-core GEMM (fp32 accumulate); the weight decode is amortised over the whole chunk
            const int dense_deq = !tqllm::has_mma_m16n8() ? 65 : (run.tune.dense_cache_mb > 0 ? run.tune.dense_min : 0);
            if (rt.block_seqs <= 1 && dense_deq > 0 && tokens >= dense_deq) {
                std::unique_ptr<Device<__half>> wh;
                const __half * whp = dense_half(name, matrix.p, size_t(rows) * cols, tokens, [&](__half * w) { matrix.fmt->dequant_h(matrix, w, nullptr); }, wh);
                gemm_hh(whp, xp, output_h ? static_cast<void *>(output_h) : static_cast<void *>(output), output_h ? CUDA_R_16F : CUDA_R_32F,
                        rows, tokens, cols, rows, "dense fp16 GEMM failed: " + name);
                if (!resident) ck(cudaDeviceSynchronize());
                return;
            }
            if (tokens > 128 && matrix.fmt->gemm_f32(matrix, xp, output, tokens, nullptr)) {
                if (!resident) ck(cudaDeviceSynchronize());
                return;
            }
            // a several-sequence verify block in launches of max_exact_cols() columns: the weights read once per 32 tokens, not
            // once per 8 (each column's result is the same, tests/matvec_wide.cu); np 16 x 4 rows took 8-column launches: dense
            // projections 32 ms of a 210 ms step on GB10 vs 9 ms for 32 rows (11-07)
            if (tokens == 1 && cols <= 8192 && cols % 16 == 0 && !exact_f32() &&
                tqllm::has_mma_m16n8() && tqllm::device_caps().cc < 120 && matrix.fmt->u4h_id() == 15 &&
                matrix.fmt->name() == std::string_view("I8H")) {
                tqllm_cuda::i8h_fast_matvec_1col_f32(static_cast<const int8_t *>(matrix.p),
                                                     static_cast<const __half *>(matrix.aux),
                                                     xp, output, rows, cols, stream_);
                if (!resident) ck(cudaDeviceSynchronize());
                return;
            }
            const int step = std::min(tokens, matrix.fmt->max_exact_cols()); require(step > 0, "invalid native matvec width");
            for (int base = 0; base < tokens; base += step)
                matrix.fmt->matvec_f32(matrix, xp + size_t(base) * cols, output + size_t(base) * rows, std::min(step, tokens - base), tokens <= 64 ? stream_ : nullptr);
            if (!resident) ck(cudaDeviceSynchronize());
            return;
        }
        const auto raw = f.tensor(name); Device<char> weights(resident && t.type != GGML_TQ3_4S ? 1 : raw.size);
        if (t.type == GGML_TQ3_4S || (t.type == GGML_F32 && !resident)) ck(cudaMemcpy(weights.p, raw.data, raw.size, cudaMemcpyHostToDevice));
        if (t.type != GGML_TQ3_4S) {
            if (resident && t.type == GGML_BF16 && !exact_f32() && !bf16_act()) {
                // BF16 weights stay BF16; activations round to BF16 (llama.cpp's BF16 matmul does the same), F32 accumulate.
                const auto * w = bf16_device(name);
                if (cols % 8 == 0 && (tokens <= 64 || rt.block_seqs > 1)) {  // decode, verify blocks and short prefill chunks: one weight read per 4 tokens
                    if (bf16_img_ && bf16_src_ == input && bf16_count_ == size_t(cols) * tokens &&
                        tqllm_cuda::fn_gemv_bf16x_tokens(w, bf16_img_, output, rows, cols, tokens, stream_))
                        return;  // the input's BF16 image (same bits)
                    tqllm_cuda::fn_gemv_bf16_tokens(w, input, output, rows, cols, tokens, stream_);
                    return;
                }
                const bool have_img = bf16_img_ && bf16_src_ == input && bf16_count_ == size_t(cols) * tokens;
                if (!tqllm::has_mma_m16n8()) {
                    const bool shared = !have_img && half_src_ == input && half_count_ == size_t(cols) * tokens;
                    Device<__half> xh(shared ? 1 : size_t(cols) * tokens);
                    if (have_img) tqllm_cuda::bf16_to_h(bf16_img_, xh.p, int(xh.count), nullptr);
                    else if (!shared) tqllm_cuda::vis_f32_to_h(input, xh.p, int64_t(xh.count), nullptr);
                    std::unique_ptr<Device<__half>> wh;
                    const __half * whp = dense_half(name, w, size_t(rows) * cols, tokens,
                                                    [&](__half * d) { tqllm_cuda::bf16_to_h(w, d, rows * cols, nullptr); }, wh);
                    gemm_hh(whp, shared ? half_ : xh.p, output, CUDA_R_32F, rows, tokens, cols, rows, "Volta BF16->FP16 stage projection failed: " + name);
                    return;
                }
                Device<__nv_bfloat16> xb(have_img ? 1 : size_t(cols) * tokens);
                if (!have_img) tqllm_cuda::f32_to_bf16(input, xb.p, xb.count, nullptr);
                const void * xbp = have_img ? static_cast<const void *>(bf16_img_) : static_cast<const void *>(xb.p);
                cublasHandle_t handle = blas_;
                if (!handle) { require(cublasCreate(&handle) == CUBLAS_STATUS_SUCCESS, "cannot create BF16 projection handle"); blas_ = handle; }
                const float alpha = 1.f, beta = 0.f;
                require(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, rows, tokens, cols, &alpha, w, CUDA_R_16BF, cols,
                                     xbp, CUDA_R_16BF, cols, &beta, output, CUDA_R_32F, rows, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT)
                        == CUBLAS_STATUS_SUCCESS, "BF16 stage projection failed: " + name);
                return;
            }
            std::unique_ptr<Device<float>> expanded;
            const float * matrix = reinterpret_cast<const float *>(weights.p);
            if (resident) {
                auto & r = resident_[name]; if (!r) r = std::make_unique<Resident>();
                if (!r->dense) { PersistentAlloc keep; r->dense = device_copy(dense(name, 512 * 1024 * 1024)); }  // cached once uploaded (dense_device)
                matrix = r->dense->p;
            } else if (t.type != GGML_F32) {
                expanded = std::make_unique<Device<float>>(size_t(rows) * cols);
                expanded->put(dense(name, 128 * 1024 * 1024)); matrix = expanded->p;
            }
            std::unique_ptr<Device<float>> rounded_input;
            if (bf16_act() && t.type == GGML_BF16) {
                rounded_input = std::make_unique<Device<float>>(size_t(cols) * tokens);
                ck(cudaMemcpy(rounded_input->p, input, size_t(cols) * tokens * sizeof(float), cudaMemcpyDeviceToDevice));
                round_bf16_device(rounded_input->p, rounded_input->count); input = rounded_input->p;
            }
            if (resident && (rt.block_seqs <= 1 || !batch_fp8_active(tokens) || !half_copy_ok(name) || stream_) &&
                (tokens <= 64 || rt.block_seqs > 1) && !rounded_input && t.type != GGML_BF16) {  // F32 / F16 file weights, decode and verify blocks: no cuBLAS on the legacy stream (breaks graph capture)
                tqllm_cuda::fn_gemv_f32_tokens(matrix, input, output, rows, cols, tokens, nullptr);
                return;
            }
            // prefill blocks (and large concurrent decode batches): F32 file weights as an FP16 tensor-core GEMM on their
            // FP16 copy and the input's FP16 image (fp32 accumulate) instead of a SIMT fp32 GEMM
            if (resident && t.type == GGML_F32 && !rounded_input && half_copy_ok(name) && !dense_int8_mode() && !stream_ &&
                (rt.block_seqs <= 1 ? tqllm::flashnext::dense_pool_for(1, run.tune.dense_min, tokens) : batch_fp8_active(tokens))) {
                const bool shared = half_src_ == input && half_count_ == size_t(cols) * tokens;
                Device<__half> xh(shared ? 1 : size_t(cols) * tokens);
                if (!shared) tqllm_cuda::vis_f32_to_h(input, xh.p, int64_t(xh.count), nullptr);
                std::unique_ptr<Device<__half>> wh;
                const __half * w = dense_half(name, matrix, size_t(rows) * cols, tokens, [&](__half * d) { tqllm_cuda::vis_f32_to_h(matrix, d, int64_t(rows) * cols, nullptr); }, wh);
                gemm_hh(w, shared ? half_ : xh.p, output, CUDA_R_32F, rows, tokens, cols, rows, "F32 weight fp16 GEMM failed: " + name);
                return;
            }
            cublasHandle_t handle = blas_;
            if (!handle) require(cublasCreate(&handle) == CUBLAS_STATUS_SUCCESS, "cannot create F32 projection handle");
            const float alpha = 1.f, beta = 0.f;
            const auto rc = cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, rows, tokens, cols, &alpha,
                                      matrix, cols, input, cols, &beta, output, rows);
            const auto finished = resident ? cudaSuccess : cudaDeviceSynchronize();
            if (resident) blas_ = handle; else cublasDestroy(handle);
            require(rc == CUBLAS_STATUS_SUCCESS, "F32 stage projection failed"); ck(finished); return;
        }
        Device<float> rotated(size_t(cols) * tokens);
        tqllm_cuda::tq3_rotate_f32(input, rotated.p, cols, tokens, nullptr);
        if (cpu_q8_projection) {
            // Diagnostic CPU-reference contract: Q8 codes use the F32 scale, then store it as F16.
            auto values = rotated.get();
            cpu_q8_round(values);
            rotated.put(values);
        }
        tqllm_cuda::tq3_matvec_f32_raw(weights.p, rotated.p, output, rows, cols, tokens, nullptr);
        ck(cudaDeviceSynchronize());
    }
};
inline void compare(const std::string & name, const std::vector<float> & actual, const std::vector<float> & expected, double tolerance) {
    require(actual.size() == expected.size(), name + ": size differs");
    double squared = 0., norm = 0., maximum = 0.;
    for (size_t i = 0; i < actual.size(); ++i) {
        require(std::isfinite(actual[i]) && std::isfinite(expected[i]), name + ": nonfinite result");
        const double delta = double(actual[i]) - expected[i]; squared += delta * delta; norm += double(expected[i]) * expected[i];
        maximum = std::max(maximum, std::abs(delta));
    }
    const double relative = std::sqrt(squared / std::max(norm, 1e-30));
    std::cout << "STAGE " << name << " elements=" << actual.size() << " relative_l2=" << relative << " max_abs=" << maximum << '\n';
    require(relative <= tolerance, name + ": relative L2 exceeds prespecified screen tolerance");
}
inline std::vector<float> bf16_values(const Device<__nv_bfloat16> & device) {
    const auto raw = device.get(); std::vector<float> result(raw.size());
    for (size_t i = 0; i < raw.size(); ++i) result[i] = __bfloat162float(raw[i]); return result;
}
#include "fn_moe_a8.hpp"
