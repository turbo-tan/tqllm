#include "qwen4.hpp"
#include "qwen4_warm.hpp"
#include "qwen4_metal_decode.hpp"
#include "mlx_qwen4_helpers.hpp"
#include "attention_decode.hpp"
#include "attention_exact.hpp"
#include "attention_qsa_pf.hpp"
#include "attention_rows.hpp"
#include "debug.hpp"
#include "dequant.hpp"
#include "gdn.hpp"
#include "gguf.hpp"
#include "hf_folder.hpp"
#include "kv_capacity.hpp"
#include "mlx_floatx.hpp"
#include "nax_affine.hpp"
#include "safetensors.hpp"
#include "shape_constants.hpp"
#include "../../core/platform/std_fds.hpp"
#include <mlx/mlx.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

#ifdef __APPLE__
#include <mach/mach.h>
#endif

namespace tqllm::mlx_backend {
namespace mx = mlx::core;

struct Qwen4::Impl {
    int context = 0, pos = 0, layers = 0, hidden = 0, heads = 0, kvheads = 0, hd = 0, rot = 0;
    int kh = 0, vh = 0, dk = 0, dv = 0, conv = 0, vocab = 0;
    int experts = 0, topk = 0, expert_ff = 0, shared_ff = 0, hc = 0, hc_low = 0;
    uint32_t eos_id = 248044;
    float eps = 1e-6f, theta = 1e7f;
    int qsa_min = kQwen4QsaFrom;
    int kv_reserve = 0;
    bool exact = false;
    KvTier kv_tier = tqllm::debug_on("q4_kv_int8") ? KvTier::Int8 : KvTier::Bf16;
    uint64_t epoch = 0, epochs = 0, revision = 0; int tap_layer = -1;
    std::function<void(int, const char*, const mx::array&)> stage_tap;
    bool profiling = false, stage_profiling = false, capture_prefix = false, no_eval = false, dflash_capture = true;
    std::map<std::string, double> stages;
    std::pair<double, double> times = {0.0, 0.0};

    std::optional<Qwen4Matrix> embed_mlx;
    std::optional<HostRowTable> embed_gguf;
    Qwen4Matrix lm_head, out_hc_down, out_hc_up;
    mx::array out_hc_norm;
    struct MtpWeights {
        Qwen4Matrix eh_proj, hc_head_down, hc_head_up;
        mx::array enorm, hnorm, hc_head_norm;
    };
    std::optional<MtpWeights> mtp;
    std::optional<Qwen4Matrix> draft_lm_head;
    std::optional<mx::array> draft_vocab_ids;
    int draft_vocab_count = 0;
    std::optional<mx::array> last_hidden, mtp_h, dflash_feats;
    std::vector<int> dflash_layers;
    std::vector<LayerWeights> lw;
    std::optional<PleWeights> ple;
    std::unique_ptr<PleTokenHistory> ple_hist;

    std::vector<Cache> caches;
    std::vector<PrefixTape> tapes;
    std::vector<std::optional<mx::array>> kv_keys, kv_values, kv_kscale, kv_vscale, kv_index, kv_blocks;
    std::vector<int> qsa_keyed;

    struct TreeRows {
        mx::array parents, depth, visible;
        std::vector<int32_t> host_parents;
    };
    std::optional<TreeRows> tree;
    std::optional<mx::array> device_ids;
    bool device_ids_have_host = false;
    std::unique_ptr<Qwen4MetalDecodeRunner> metal_decode;
    bool metal_decode_checked = false;

    explicit Impl(const std::string& path, int ctx)
        : context(ctx),
          lm_head{mx::array(0.0f)}, out_hc_down{mx::array(0.0f)}, out_hc_up{mx::array(0.0f)},
          out_hc_norm(mx::array(0.0f)) {
        if (ctx <= 0) throw std::invalid_argument("qwen4 MLX: context must be positive");
        const std::filesystem::path p(path);
        if (!std::filesystem::is_directory(p) && p.extension() == ".gguf") {
            load_gguf(path);
        } else {
            load_hf(path);
        }
        resize_layer_state();
        auto gguf_nax = [](Qwen4Matrix& m) { if (m.gguf) qwen4_maybe_nax(m); };
        qwen4_maybe_nax(lm_head, false);
        qwen4_maybe_nax(out_hc_down, out_hc_down.gguf.has_value());
        qwen4_maybe_nax(out_hc_up, out_hc_up.gguf.has_value());
        if (ple) { qwen4_maybe_nax(ple->key_proj); qwen4_maybe_nax(ple->value_proj); }
        if (mtp) { gguf_nax(mtp->eh_proj); gguf_nax(mtp->hc_head_down); gguf_nax(mtp->hc_head_up); }
        for (size_t i = 0; i < lw.size(); ++i) {
            pack_layer_matrices(lw[i]);
            if ((i & 3) == 3) mx::clear_cache();
        }
        eval_model_arrays();
        mx::clear_cache();
        if (hd == 256) warm_exact_attention_kernels(heads, kvheads);
        if (hd == 256 && std::any_of(lw.begin(), lw.end(), [](const auto& l) { return l.qsa.has_value(); })) warm_qsa_prefill_kernels(heads, kvheads);
        if (!lw.empty()) warm_qwen4_moe_prefill(lw[0].exps_gate, lw[0].exps_up, lw[0].exps_down, hidden, topk, experts);
        std::fprintf(stderr, "qwen4 MLX: loaded %d layers (hidden %d, %d experts top-%d, PLE=%s, NAX=%s, MTP=%s)\n",
                     layers, hidden, experts, topk, ple ? "on" : "off", m5_matrix_unit() ? "on" : "off",
                     mtp ? "on" : "off");
    }

    void resize_layer_state() {
        caches.resize(lw.size());
        tapes.resize(lw.size());
        kv_keys.resize(lw.size());
        kv_values.resize(lw.size());
        kv_kscale.resize(lw.size());
        kv_vscale.resize(lw.size());
        kv_index.resize(lw.size());
        kv_blocks.resize(lw.size());
        qsa_keyed.resize(lw.size(), 0);
    }

    LayerWeights load_st_layer(const std::map<std::string, SafeTensor>& index, const Json* qroot, const std::string& s,
                               bool is_full, const mx::array& tiled_order, int gdn_w) const {
        return tqllm::mlx_backend::load_st_layer(index, qroot, s, is_full, tiled_order, gdn_w,
                                                 hc, hidden, kh, vh, dk, dv, conv);
    }

    void load_mtp_from_index(const std::map<std::string, SafeTensor>& index, const Json* qroot) {
        const std::string M = (index.count("language_model.mtp.fc_hidden.weight") ||
                               index.count("language_model.mtp.eh_proj.weight"))
                                  ? "language_model.mtp."
                                  : "mtp.";
        auto eh = index.count(M + "eh_proj.weight")
                      ? st_mat(index, qroot, M + "eh_proj")
                      : qwen4_concat_cols(st_mat(index, qroot, M + "fc_embedding"), st_mat(index, qroot, M + "fc_hidden"));
        mtp = MtpWeights{
            std::move(eh),
            st_mat(index, qroot, M + "hyper_connection_mixer.input_mix_weight_down"),
            st_mat(index, qroot, M + "hyper_connection_mixer.input_mix_weight_up"),
            st_norm(index, M + "pre_fc_norm_embedding.weight"),
            mx::reshape(st_norm(index, M + "pre_fc_norm_hidden.weight"), {hc, hidden}),
            mx::reshape(st_norm(index, M + "hyper_connection_mixer.hc_norm.weight"), {hc, hidden}),
        };
        auto layer = load_st_layer(index, qroot, M + "layers.0.", true, mx::zeros({1}, mx::uint32), 0);
        if (lw.size() > size_t(layers)) lw[size_t(layers)] = std::move(layer);
        else lw.push_back(std::move(layer));
    }

    void load_hf(const std::string& path) {
        HfFolder folder(path);
        const std::string arch = folder.architecture();
        if (arch != "Qwen4MoeForConditionalGeneration" && arch != "Qwen4ExpForConditionalGeneration")
            throw std::runtime_error("qwen4 MLX: unsupported architecture " + arch);

        auto n = [&](const char* k) { return int(folder.num(k)); };
        layers = n("num_hidden_layers");
        hidden = n("hidden_size");
        heads = n("num_attention_heads");
        kvheads = n("num_key_value_heads");
        hd = n("head_dim");
        experts = n("num_experts");
        topk = n("num_experts_per_tok");
        expert_ff = n("moe_intermediate_size");
        shared_ff = n("shared_expert_intermediate_size");
        hc = n("hc_count");
        hc_low = n("hc_lowrank");
        kh = n("linear_num_key_heads");
        vh = n("linear_num_value_heads");
        dk = n("linear_key_head_dim");
        dv = n("linear_value_head_dim");
        conv = n("linear_conv_kernel_dim");
        eos_id = uint32_t(folder.num("eos_token_id"));
        eps = float(folder.num("rms_norm_eps"));
        const Json* rope = folder.section("rope_parameters");
        if (!rope) throw std::runtime_error("qwen4 MLX: missing rope_parameters");
        theta = float(rope->get("rope_theta") ? rope->get("rope_theta")->num : (folder.config().get("rope_theta") ? folder.num("rope_theta") : 1e7));
        rot = int(std::floor(hd * (rope->get("partial_rotary_factor") ? rope->get("partial_rotary_factor")->num : 0.25)));
        vocab = int(folder.num("vocab_size"));
        if (conv != 4 || dk != 128 || dv != 128 || vh % kh != 0 || heads % kvheads != 0)
            throw std::runtime_error("qwen4 MLX: unsupported GDN/attention dimensions");

        const Json* qroot = folder.root().get("quantization");
        const auto index = safetensors_index(path);
        auto has = [&](const std::string& name) { return index.count(name) != 0; };

        const std::string P = has("language_model.model.embed_tokens.weight") ? "language_model.model."
                            : has("model.language_model.embed_tokens.weight") ? "model.language_model."
                                                                                : "model.";
        const std::string LM = has("language_model.lm_head.weight") ? "language_model.lm_head"
                             : has("lm_head.weight")                ? "lm_head"
                                                                      : "model.lm_head";

        embed_mlx = st_mat(index, qroot, P + "embed_tokens");
        lm_head = st_mat(index, qroot, LM);
        out_hc_down = st_mat(index, qroot, P + "hyper_connection_mixer.input_mix_weight_down");
        out_hc_up = st_mat(index, qroot, P + "hyper_connection_mixer.input_mix_weight_up");
        out_hc_norm = mx::reshape(st_norm(index, P + "hyper_connection_mixer.hc_norm.weight"), {hc, hidden});
        mx::eval(out_hc_norm);

        const Json* types = folder.config().get("layer_types");
        const int interval = int(folder.num("full_attention_interval"));
        const int gdn_w = (2 * kh + vh) * dk;
        const auto tiled_order = qwen4_gdn_tiled_order(kh, vh);

        lw.reserve(size_t(layers));
        for (int l = 0; l < layers; ++l) {
            const std::string s = P + "layers." + std::to_string(l) + ".";
            const bool is_full = types ? (types->arr[size_t(l)].str == "full_attention") : ((l + 1) % interval == 0);
            LayerWeights layer = load_st_layer(index, qroot, s, is_full, tiled_order, gdn_w);
            if (has(s + "ple.key_proj.weight")) {
                const std::string pe = s + "ple.ple_embedding.";
                if (!has(pe + "layer_multipliers") || !has(pe + "ngram_heads_offsets") || !has(pe + "ngram_heads_vocab_sizes"))
                    throw std::runtime_error("qwen4 MLX: PLE checkpoint missing ngram_heads metadata");
                PleHashConfig hcfg;
                hcfg.ngram = n("ngram_size");
                hcfg.heads_per_ngram = n("heads_per_ngram");
                hcfg.eos = int(eos_id);
                hcfg.image = folder.root().get("image_token_id") ? int(folder.root().get("image_token_id")->num) : 0;
                hcfg.multipliers = read_i64_vec(index.at(pe + "layer_multipliers"));
                hcfg.offsets = read_i64_vec(index.at(pe + "ngram_heads_offsets"));
                hcfg.vocab_sizes = read_i64_vec(index.at(pe + "ngram_heads_vocab_sizes"));
                hcfg.validate();

                HostMlxRowTable htbl;
                std::map<std::string, int> open_fds;
                auto fd_for = [&](const std::string& path_s) -> int {
                    auto it = open_fds.find(path_s);
                    if (it != open_fds.end()) return it->second;
                    const int fd = tqllm::off_std_fds(::open(path_s.c_str(), O_RDONLY));
                    if (fd < 0) throw std::runtime_error("qwen4 MLX: failed to open PLE shard " + path_s);
#ifdef __APPLE__
                    ::fcntl(fd, F_RDAHEAD, 0);
#endif
                    auto sp = std::make_shared<HostMlxRowTable::SharedFd>();
                    sp->fd = fd;
                    open_fds[path_s] = fd;
                    htbl.fds.push_back(std::move(sp));
                    return fd;
                };
                int tbl_bits = 0, tbl_group = 0;
                std::string tbl_mode;
                bool host_ok = true;
                std::vector<std::string> shard_mods;
                for (int sh = 0;; ++sh) {
                    std::string mod;
                    if (has(pe + "ngram_embedding.shards." + std::to_string(sh) + ".weight"))
                        mod = pe + "ngram_embedding.shards." + std::to_string(sh);
                    else if (has(pe + "ngram_embedding.shard_" + std::to_string(sh) + ".weight"))
                        mod = pe + "ngram_embedding.shard_" + std::to_string(sh);
                    else if (has(pe + "ngram_embedding." + std::to_string(sh) + ".weight"))
                        mod = pe + "ngram_embedding." + std::to_string(sh);
                    else break;
                    shard_mods.push_back(std::move(mod));
                }
                if (shard_mods.empty()) throw std::runtime_error("qwen4 MLX: no PLE ngram_embedding shards found");
                {
                    const auto& wt0 = index.at(shard_mods[0] + ".weight");
                    const QuantSpec qs0 = quant_spec_for(qroot, shard_mods[0], wt0);
                    tbl_bits = qs0.bits;
                    tbl_group = qs0.group;
                    tbl_mode = qs0.mode;
                    host_ok = tbl_bits == 4 && (tbl_mode == "mxfp4" || tbl_mode == "affine") &&
                              wt0.dtype == "U32" && wt0.shape.size() == 2;
                }
                std::optional<Qwen4Matrix> gpu_tbl;
                if (host_ok) {
                    htbl.group = tbl_group;
                    htbl.bits = tbl_bits;
                    htbl.mxfp4 = tbl_mode == "mxfp4";
                    for (size_t sh = 0; sh < shard_mods.size(); ++sh) {
                        const std::string& mod = shard_mods[sh];
                        const auto& wt = index.at(mod + ".weight");
                        const auto& st = index.at(mod + ".scales");
                        if (wt.shape.size() != 2 || wt.shape[0] == 0) { host_ok = false; break; }
                        const int scols = int(wt.shape[1]) * 8;
                        if (sh == 0) {
                            htbl.cols = scols;
                            htbl.w_row_bytes = size_t(wt.shape[1]) * 4;
                            htbl.s_bf16 = st.dtype == "BF16";
                            htbl.s_row_bytes = size_t(scols / tbl_group) * (htbl.mxfp4 ? 1u : 2u);
                        }
                        HostMlxRowTable::Shard rec;
                        htbl.total_rows += wt.shape[0];
                        rec.row_end = htbl.total_rows;
                        rec.w_fd = fd_for(wt.file);
                        rec.w_off = wt.begin;
                        rec.s_fd = fd_for(st.file);
                        rec.s_off = st.begin;
                        if (!htbl.mxfp4) {
                            const auto& bt = index.at(mod + ".biases");
                            rec.b_fd = fd_for(bt.file);
                            rec.b_off = bt.begin;
                        }
                        htbl.shards.push_back(rec);
                    }
                }
                if (!host_ok) {
                    std::vector<mx::array> ws, ss, bs;
                    for (const auto& mod : shard_mods) {
                        auto m = st_mat(index, qroot, mod);
                        ws.push_back(std::move(m.weight));
                        if (m.scales) ss.push_back(std::move(*m.scales));
                        if (m.biases) bs.push_back(std::move(*m.biases));
                    }
                    auto tbl_w = ws.size() == 1 ? ws[0] : mx::concatenate(ws, 0);
                    std::optional<mx::array> tbl_s = ss.empty() ? std::nullopt : std::optional<mx::array>(ss.size() == 1 ? ss[0] : mx::concatenate(ss, 0));
                    std::optional<mx::array> tbl_b = bs.empty() ? std::nullopt : std::optional<mx::array>(bs.size() == 1 ? bs[0] : mx::concatenate(bs, 0));
                    mx::eval(tbl_w);
                    if (tbl_s) mx::eval(*tbl_s);
                    if (tbl_b) mx::eval(*tbl_b);
                    gpu_tbl = Qwen4Matrix{std::move(tbl_w), std::move(tbl_s), std::move(tbl_b), tbl_group, tbl_bits, tbl_mode, std::nullopt};
                }

                const int ple_dim = int(folder.num("ple_embed_dim"));
                const int ple_k = int(folder.num("ple_conv_kernel_size"));
                ple.emplace(
                    st_mat(index, qroot, s + "ple.key_proj"), st_mat(index, qroot, s + "ple.value_proj"),
                    mx::reshape(st_norm(index, s + "ple.norm_key.weight"), {hc, hidden}),
                    mx::reshape(st_norm(index, s + "ple.norm_query.weight"), {hc, hidden}),
                    mx::reshape(st_norm(index, s + "ple.norm_conv.weight"), {hc, hidden}),
                    st_conv(index, s + "ple.conv1d.weight", hc * hidden, ple_k));
                if (host_ok) ple->table_host = std::move(htbl);
                else ple->table_mlx = std::move(gpu_tbl);
                ple->layer = l;
                ple->kernel = ple_k;
                ple->dim = ple_dim;
                ple->hash = std::move(hcfg);
                ple_hist = std::make_unique<PleTokenHistory>(ple->hash, size_t(context));
            }
            lw.push_back(std::move(layer));
        }
        if (has("mtp.fc_hidden.weight") || has("language_model.mtp.fc_hidden.weight") || has("mtp.eh_proj.weight")) {
            load_mtp_from_index(index, qroot);
        } else {
            const std::filesystem::path dir(path);
            for (const char* name : {"mtp.safetensors", "qwen4-mtp-mxfp4.safetensors", "qwen4-mtp-bf16.safetensors"}) {
                if (std::filesystem::exists(dir / name)) {
                    load_mtp((dir / name).string(), false);
                    break;
                }
            }
        }
    }

    void load_mtp(const std::string& path, bool finalize = true) {
        const std::filesystem::path p(path);
        const std::map<std::string, SafeTensor> index =
            std::filesystem::is_directory(p) ? safetensors_index(p) : safetensors_index_file(p);
        load_mtp_from_index(index, nullptr);
        if (!finalize) return;
        resize_layer_state();
        pack_layer_matrices(lw.back());
        eval_model_arrays();
        std::fprintf(stderr, "qwen4 MLX: external MTP loaded from %s\n", path.c_str());
    }

    void load_draft_vocab(const std::string& path) {
        const auto ids = qwen4_read_draft_vocab(path, vocab);
        mx::array arr(ids.data(), {int(ids.size())}, mx::uint32);
        auto sliced = qwen4_slice_rows(lm_head, arr);
        if (!sliced) {
            std::fprintf(stderr, "qwen4 MLX: draft vocab skipped for non-row-sliceable lm_head\n");
            return;
        }
        draft_vocab_ids = std::move(arr);
        draft_vocab_count = int(ids.size());
        draft_lm_head = std::move(*sliced);
        qwen4_maybe_nax(*draft_lm_head, true);
        mx::eval(*draft_vocab_ids);
        qwen4_eval_matrix(*draft_lm_head);
        if (lm_head.nax && !lm_head.nax->q6 && lm_head.weight.size() > 1) {
            lm_head.weight = mx::array(0.0f); lm_head.scales.reset(); lm_head.biases.reset(); lm_head.gguf.reset();
        }
        std::fprintf(stderr, "qwen4 MLX: draft vocab %zu/%d rows from %s\n", ids.size(), vocab, path.c_str());
    }
    void load_draft_vocab_prefix(int count) {
        const int n = std::min(vocab, (count / 32) * 32);
        auto sliced = qwen4_slice_prefix(lm_head, n);
        if (!sliced) return;
        draft_vocab_ids.reset(); draft_vocab_count = n; draft_lm_head = std::move(*sliced);
        if (!draft_lm_head->nax) qwen4_maybe_nax(*draft_lm_head, true);
        qwen4_eval_matrix(*draft_lm_head);
        std::fprintf(stderr, "qwen4 MLX: draft vocab %d/%d prefix (zero-copy)\n", n, vocab);
    }

    void load_gguf(const std::string& path) {
        const GgufFile f = gguf_open(path);
        if (f.str("general.architecture") != "qwen4exp")
            throw std::runtime_error("qwen4 MLX: expected qwen4exp GGUF architecture");
        const std::string a = "qwen4exp.";
        auto integer = [&](const std::string& k) { return int(f.num(a + k)); };
        layers = integer("block_count") - int(f.num(a + "nextn_predict_layers", 0));
        hidden = integer("embedding_length");
        heads = integer("attention.head_count");
        kvheads = integer("attention.head_count_kv");
        hd = integer("attention.key_length");
        rot = integer("rope.dimension_count");
        experts = integer("expert_count");
        topk = integer("expert_used_count");
        expert_ff = integer("expert_feed_forward_length");
        shared_ff = integer("expert_shared_feed_forward_length");
        hc = integer("hyper_connection.count");
        hc_low = integer("hyper_connection.low_rank");
        kh = integer("ssm.group_count");
        vh = integer("ssm.time_step_rank");
        dk = integer("ssm.state_size");
        dv = integer("ssm.inner_size") / vh;
        conv = integer("ssm.conv_kernel");
        eps = float(f.num(a + "attention.layer_norm_rms_epsilon"));
        theta = float(f.num(a + "rope.freq_base"));
        eos_id = uint32_t(f.num("tokenizer.ggml.eos_token_id", f.num(a + "ple.eos_token_id", 248044)));

        auto read_row_slice = [&](const std::string& merged_name, uint64_t row0, uint64_t nrows) -> std::pair<GgufTensor, std::vector<char>> {
            const auto& t = f.tensors.at(merged_name);
            uint64_t elems = 0, bpb = 0;
            if (!gguf_block_layout(t.type, elems, bpb))
                throw std::runtime_error("qwen4 MLX: unsupported GGUF merged tensor type " + std::to_string(t.type));
            const uint64_t row_bytes = (t.ne[0] / elems) * bpb;
            GgufTensor sub = t;
            sub.ne = {t.ne[0], nrows};
            sub.offset = t.offset + row0 * row_bytes;
            sub.bytes = nrows * row_bytes;
            return {sub, f.read(sub)};
        };
        auto to_q4m = [&](const GgufTensor& t, std::span<const uint8_t> raw) -> Qwen4Matrix {
            auto mat = load_matrix(t, raw);
            std::visit([](const auto& v) {
                using T = std::decay_t<decltype(v)>;
                if constexpr (std::is_same_v<T, mx::array>) mx::eval(v);
                else if constexpr (std::is_same_v<T, Tq3Weights>) mx::eval(v.planes, v.scales);
                else if constexpr (std::is_same_v<T, Tq4Weights>) mx::eval(v.codes, v.scales);
                else if constexpr (std::is_same_v<T, AffineWeights>) mx::eval(v.blocks, v.scales, v.biases);
                else mx::eval(v.blocks);
            }, mat);
            return Qwen4Matrix{mx::array(0.0f), std::nullopt, std::nullopt, 0, 0, "", std::move(mat)};
        };
        auto load_mat = [&](const std::string& name) -> Qwen4Matrix {
            const auto& t = f.tensors.at(name);
            auto raw = f.read(t);
            return to_q4m(t, {reinterpret_cast<const uint8_t*>(raw.data()), raw.size()});
        };
        auto load_split_or = [&](const std::string& split_name, const std::string& merged_name, uint64_t row0, uint64_t nrows) -> Qwen4Matrix {
            if (f.tensors.count(split_name)) return load_mat(split_name);
            auto [sub, raw] = read_row_slice(merged_name, row0, nrows);
            return to_q4m(sub, {reinterpret_cast<const uint8_t*>(raw.data()), raw.size()});
        };
        auto load_vec = [&](const std::string& name) {
            const auto& t = f.tensors.at(name);
            auto raw = f.read(t);
            auto a = mx::astype(load_plain_tensor(t, {reinterpret_cast<const uint8_t*>(raw.data()), raw.size()}), mx::float32);
            mx::eval(a);
            return a;
        };
        auto load_host_table = [&](const std::string& name) -> HostRowTable {
            const auto& t = f.tensors.at(name);
            uint64_t elems = 0, bpb = 0;
            if (!gguf_block_layout(t.type, elems, bpb))
                throw std::runtime_error("qwen4 MLX: unsupported GGUF row table type " + std::to_string(t.type));
            auto raw = f.read(t);
            HostRowTable tbl;
            tbl.type = t.type;
            tbl.cols = t.ne[0];
            tbl.rows = t.ne[1];
            tbl.row_bytes = (tbl.cols / elems) * bpb;
            tbl.raw.assign(reinterpret_cast<const uint8_t*>(raw.data()), reinterpret_cast<const uint8_t*>(raw.data()) + raw.size());
            return tbl;
        };
        auto load_bank = [&](const std::string& name) -> Qwen4ExpertBank {
            const auto& t = f.tensors.at(name);
            if (t.ne.size() != 3) throw std::runtime_error("qwen4 MLX: expected 3D expert tensor " + name);
            const int cols = int(t.ne[0]), rows = int(t.ne[1]), nexp = int(t.ne[2]);
            auto raw = f.read(t);
            if (t.type == GGML_Q8_0) {
                auto arr = mx::array(reinterpret_cast<const uint8_t*>(raw.data()), {nexp, rows, cols / 32, 34}, mx::uint8);
                mx::eval(arr);
                return Qwen4ExpertBank{std::move(arr), std::nullopt, std::nullopt, 0, 0, "", t.type, 32, 34, rows, cols};
            }
            const auto [be, bb] = kquant_block_layout(t.type);
            if (!be) throw std::runtime_error("qwen4 MLX: unsupported GGUF expert bank type " + std::to_string(t.type));
            auto arr = mx::array(reinterpret_cast<const uint8_t*>(raw.data()), {nexp, rows, cols / be, bb}, mx::uint8);
            mx::eval(arr);
            return Qwen4ExpertBank{std::move(arr), std::nullopt, std::nullopt, 0, 0, "", t.type, be, bb, rows, cols};
        };

        embed_gguf = load_host_table("token_embd.weight");
        vocab = int(embed_gguf->rows);
        lm_head = load_mat("output.weight");
        out_hc_down = load_mat("output_hc_down.weight");
        out_hc_up = load_mat("output_hc_up.weight");
        out_hc_norm = mx::reshape(load_vec("output_hc_norm.weight"), {hc, hidden});

        const auto ratios = f.has(a + "attention.compress_ratios") ? gguf_u64_arr(f, a + "attention.compress_ratios")
                                                                   : std::vector<uint64_t>(size_t(layers), 0);
        const int interval = int(f.num(a + "full_attention_interval", 4));
        const int ple_layer = f.has(a + "ple.layers") && !f.kv.at(a + "ple.layers").arr.empty()
                                  ? int(f.kv.at(a + "ple.layers").arr[0])
                                  : -1;
        const uint64_t qkv_rows = uint64_t(2 * kh * dk + vh * dv);

        auto load_gguf_layer = [&](int l, bool is_full) -> LayerWeights {
            const std::string p = "blk." + std::to_string(l) + ".";
            auto sh_gate_inp = load_mat(p + "ffn_gate_inp_shexp.weight");

            LayerWeights layer{
                is_full,
                mx::reshape(load_vec(p + "hc_attn_norm.weight"), {hc, hidden}),
                mx::reshape(load_vec(p + "hc_ffn_norm.weight"), {hc, hidden}),
                load_split_or(p + "hc_attn_down.weight", p + "hc_attn_down_inject.weight", 0, uint64_t(hc_low)),
                load_mat(p + "hc_attn_up.weight"),
                load_split_or(p + "hc_attn_inject.weight", p + "hc_attn_down_inject.weight", uint64_t(hc_low), uint64_t(hc)),
                load_split_or(p + "hc_ffn_down.weight", p + "hc_ffn_down_inject.weight", 0, uint64_t(hc_low)),
                load_mat(p + "hc_ffn_up.weight"),
                load_split_or(p + "hc_ffn_inject.weight", p + "hc_ffn_down_inject.weight", uint64_t(hc_low), uint64_t(hc)),
                std::nullopt, std::nullopt,
                std::nullopt, std::nullopt, std::nullopt, std::nullopt, std::nullopt,
                std::nullopt, std::nullopt, std::nullopt,
                std::nullopt, std::nullopt, std::nullopt, std::nullopt, std::nullopt, std::nullopt, std::nullopt,
                std::nullopt, std::nullopt, std::nullopt, std::nullopt, std::nullopt,
                load_mat(p + "ffn_gate_inp.weight"),
                std::move(sh_gate_inp),
                load_mat(p + "ffn_gate_shexp.weight"),
                load_mat(p + "ffn_up_shexp.weight"),
                load_mat(p + "ffn_down_shexp.weight"),
                std::nullopt, std::nullopt,
                load_bank(p + "ffn_gate_exps.weight"),
                load_bank(p + "ffn_up_exps.weight"),
                load_bank(p + "ffn_down_exps.weight"),
            };
            if (is_full) {
                layer.attn_q = load_mat(p + "attn_q.weight");
                layer.attn_k = load_mat(p + "attn_k.weight");
                layer.attn_v = load_mat(p + "attn_v.weight");
                layer.attn_o = load_mat(p + "attn_output.weight");
                layer.attn_q_norm = load_vec(p + "attn_q_norm.weight");
                layer.attn_k_norm = load_vec(p + "attn_k_norm.weight");
                if (f.tensors.count(p + "indexer.q_proj.weight")) {
                    auto iq = dequant_q4matrix_f16(load_mat(p + "indexer.q_proj.weight"));
                    auto ik = dequant_q4matrix_f16(load_mat(p + "indexer.k_proj.weight"));
                    auto w16 = tqllm::mlx_backend::contig_rc(mx::concatenate({iq, ik}, 0));
                    auto qn = load_vec(p + "indexer.q_norm.weight");
                    auto kn = load_vec(p + "indexer.k_norm.weight");
                    mx::eval(w16, qn, kn);
                    layer.qsa = QsaLayer{std::move(w16), std::move(qn), kn, kn};
                }
            } else {
                layer.gdn_qkv = load_split_or(p + "attn_qkv.weight", p + "attn_qkv_gate.weight", 0, qkv_rows);
                layer.gdn_z = load_split_or(p + "attn_gate.weight", p + "attn_qkv_gate.weight", qkv_rows, uint64_t(vh * dv));
                layer.gdn_b = load_split_or(p + "ssm_beta.weight", p + "ssm_beta_alpha.weight", 0, uint64_t(vh));
                layer.gdn_a = load_split_or(p + "ssm_alpha.weight", p + "ssm_beta_alpha.weight", uint64_t(vh), uint64_t(vh));
                layer.gdn_out = load_mat(p + "ssm_out.weight");
                auto cw = load_vec(p + "ssm_conv1d.weight");
                if (cw.shape(0) == conv) cw = mx::transpose(cw);
                layer.gdn_conv1d = std::move(cw);
                layer.gdn_a_neg = load_vec(p + "ssm_a");
                layer.gdn_dt_bias = load_vec(p + "ssm_dt.bias");
                layer.gdn_norm = load_vec(p + "ssm_norm.weight");
            }
            return layer;
        };

        const int nextn = int(f.num(a + "nextn_predict_layers", 0));
        const std::string nx = "blk." + std::to_string(layers) + ".nextn.";
        const bool has_mtp_gguf = nextn >= 1 && f.tensors.count(nx + "eh_proj.weight");
        lw.reserve(size_t(layers) + size_t(has_mtp_gguf));
        for (int l = 0; l < layers; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            const bool is_full = ratios[size_t(l)] > 0 || (l + 1) % interval == 0;
            auto layer = load_gguf_layer(l, is_full);
            if (l == ple_layer) {
                PleHashConfig hcfg;
                hcfg.ngram = integer("ple.ngram_size");
                hcfg.heads_per_ngram = integer("ple.heads_per_ngram");
                hcfg.eos = int(eos_id);
                hcfg.image = int(f.num(a + "ple.image_token_id", 0));
                hcfg.multipliers = gguf_u64_arr(f, a + "ple.layer_multipliers");
                hcfg.offsets = gguf_u64_arr(f, a + "ple.head_offsets");
                hcfg.vocab_sizes = gguf_u64_arr(f, a + "ple.head_vocab_sizes");
                hcfg.validate();
                const int ple_k = integer("ple.conv_kernel");
                auto cv = load_vec(p + "ple_conv1d.weight");
                if (cv.shape(0) == ple_k) cv = mx::transpose(cv);
                ple.emplace(
                    load_mat(p + "ple_key.weight"), load_mat(p + "ple_value.weight"),
                    mx::reshape(load_vec(p + "ple_norm_key.weight"), {hc, hidden}),
                    mx::reshape(load_vec(p + "ple_norm_query.weight"), {hc, hidden}),
                    mx::reshape(load_vec(p + "ple_norm_conv.weight"), {hc, hidden}),
                    std::move(cv));
                ple->table_gguf = load_host_table("per_layer_token_embd.weight");
                ple->layer = l;
                ple->kernel = ple_k;
                // embedding_length_per_layer_input is one head's width in llama.cpp GGUFs (128); the projections take all heads
                ple->dim = int(ple->table_gguf->cols) * int(hcfg.offsets.size());
                ple->hash = std::move(hcfg);
                ple_hist = std::make_unique<PleTokenHistory>(ple->hash, size_t(context));
            }
            lw.push_back(std::move(layer));
        }
        if (has_mtp_gguf) {
            mtp = MtpWeights{
                load_mat(nx + "eh_proj.weight"),
                load_mat(nx + "hc_head_down.weight"),
                load_mat(nx + "hc_head_up.weight"),
                load_vec(nx + "enorm.weight"),
                mx::reshape(load_vec(nx + "hnorm.weight"), {hc, hidden}),
                mx::reshape(load_vec(nx + "hc_head_norm.weight"), {hc, hidden}),
            };
            lw.push_back(load_gguf_layer(layers, true));
        }
    }

    mx::array gather_matrix_rows(const Qwen4Matrix& m, const mx::array& ids) const {
        auto w = mx::take(m.weight, ids, 0);
        if (m.bits == 0) return mx::astype(w, mx::float32);
        auto s = mx::take(*m.scales, ids, 0);
        std::optional<mx::array> b;
        if (m.biases) b = mx::take(*m.biases, ids, 0);
        return mx::astype(mx::dequantize(w, s, b, m.group, m.bits, m.mode), mx::float32);
    }

    mx::array embed_ids(const mx::array& ids, const std::vector<uint32_t>& host_tokens) const {
        if (embed_gguf) return embed_gguf->gather(host_tokens);
        return gather_matrix_rows(*embed_mlx, ids);
    }

    mx::array hc_mix_step(const mx::array& normed, const Qwen4Matrix& down, const Qwen4Matrix& up,
                          const Qwen4Matrix* inject, const std::optional<Qwen4Matrix>& packed_di,
                          mx::array* inject_out, bool out_bf16 = false, bool out_fp16 = false,
                          mx::array* out16 = nullptr, const mx::array* lz = nullptr, const mx::array* lzg = nullptr) const {
        const int n = normed.shape(0);
        auto flat = mx::reshape(normed, {n, hc * hidden});
        if (n <= 16 && !out_bf16 && up.nax && !up.nax->q6 && hc <= 8 && hidden % 32 == 0 && hc_low > 0 && hc_low <= 512 && hc_low % 32 == 0) {
            if (packed_di && packed_di->nax && !packed_di->nax->q6 && inject_out) {
                auto [low, inj] = nax_affine_hc_down_inject(*packed_di->nax, flat, hc, hc_low, true, true);
                *inject_out = std::move(inj);
                if (out16 && !out_fp16) { auto p = nax_affine_hc_up_mix_dual(*up.nax, normed, low); *out16 = std::move(p.second); return std::move(p.first); }
                return nax_affine_hc_up_mix(*up.nax, normed, low, out_fp16);
            }
            if (!packed_di && !inject_out && down.nax && !down.nax->q6)
                return nax_affine_hc_up_mix(*up.nax, normed, nax_affine_hc_down_inject(*down.nax, flat, hc, hc_low, true, false).first, out_fp16);
        }
        if (n <= 16 && packed_di && inject_out && packed_di->bits == 4 && !packed_di->gguf && packed_di->scales &&
            up.bits == 4 && !up.gguf && up.scales && hc_low > 0 && hc_low <= 512 && hc_low % 8 == 0 &&
            (hc * hidden) % 512 == 0) {
            auto [low, inj] = qwen4_hc_down_inject(flat, *packed_di, hc, hc_low, false);
            *inject_out = std::move(inj);
            return qwen4_hc_up_mix(normed, low, up);
        }
        auto finish_up = [&](const mx::array& low) {
            if (up.nax && !up.nax->q6 && up.nax->rows == hc * hidden && hidden % 64 == 0 &&
                up.nax->group % 32 == 0 && up.nax->columns % 64 == 0)
                return nax_affine_hc_up_mix_prefill(*up.nax, normed, low, hc, out_fp16 ? 1 : (out_bf16 ? 2 : 0), false, lz, lzg);
            auto logits = mx::reshape(nax_affine_prefill(*up.nax, low, 0, std::nullopt, 32, 64, 4, 1, 1, 1),
                                      {n, hc, hidden});
            return qwen4_hc_mix(normed, logits, out_bf16, out_fp16);
        };
        if (n >= 256 && packed_di && packed_di->nax && up.nax && inject_out && !packed_di->nax->q6 &&
            !up.nax->q6 && packed_di->nax->group % 32 == 0 && up.nax->group % 32 == 0 &&
            packed_di->nax->columns % 64 == 0 && up.nax->columns % 64 == 0 &&
            packed_di->nax->rows >= hc_low + hc && packed_di->nax->rows % 32 == 0) {
            auto [low, inj] = qwen4_hc_down_prefill(*packed_di->nax, flat, hc, hc_low, lz, lzg);
            *inject_out = std::move(inj);
            return finish_up(low);
        }
        if (n >= 256 && down.nax && up.nax && inject && inject_out && !down.nax->q6 && !up.nax->q6 &&
            down.nax->group % 32 == 0 && up.nax->group % 32 == 0 &&
            down.nax->columns % 64 == 0 && up.nax->columns % 64 == 0) {
            auto low_raw = nax_affine_prefill(*down.nax, flat, 0, std::nullopt, 32, 64, 4, 1, 1, 1);
            *inject_out = qwen4_linear(*inject, flat);
            auto low = mx::astype(silu(mx::divide(mx::astype(low_raw, mx::float32), mx::array(float(hc)))), mx::float16);
            return finish_up(low);
        }
        if (n >= 1 && packed_di && inject_out && packed_di->bits == 4 && !packed_di->gguf &&
            up.bits == 4 && !up.gguf && up.scales) {
            auto both = qwen4_linear_bf16(*packed_di, flat);
            auto [low, inj] = qwen4_hc_down_silu_inject(both, hc, hc_low);
            *inject_out = std::move(inj);
            auto logits = mx::reshape(qwen4_linear_bf16(up, low), {n, hc, hidden});
            return qwen4_hc_mix(normed, logits, out_bf16, out_fp16);
        }
        if (n > 16 && down.nax && up.nax && !down.nax->q6 && !up.nax->q6 &&
            down.nax->group % 32 == 0 && up.nax->group % 32 == 0 &&
            down.nax->columns % 64 == 0 && up.nax->columns % 64 == 0) {
            auto low_raw = nax_affine_prefill(*down.nax, flat, 0, std::nullopt, 32, 64, 4, 0, 1, 1);
            if (inject && inject_out) *inject_out = qwen4_linear(*inject, flat);
            auto low = silu(mx::divide(mx::astype(low_raw, mx::float32), mx::array(float(hc))));
            auto logits = mx::reshape(nax_affine_prefill(*up.nax, low, 0, std::nullopt, 32, 64, 4, 0, 1, 1), {n, hc, hidden});
            return qwen4_hc_mix(normed, logits, out_bf16, out_fp16);
        }
        mx::array low_raw(0.0f);
        if (packed_di && inject_out) {
            auto both = qwen4_linear(*packed_di, flat);
            low_raw = tail_slice(both, 1, 0, hc_low);
            *inject_out = tail_slice(both, 1, hc_low, hc_low + hc);
        } else {
            low_raw = qwen4_linear(down, flat);
            if (inject && inject_out) *inject_out = qwen4_linear(*inject, flat);
        }
        auto low = silu(mx::divide(low_raw, mx::array(float(hc))));
        if (n <= 16 && up.nax && !up.nax->q6 && hc <= 8 && hidden % 32 == 0 && hc_low % 32 == 0)
            return nax_affine_hc_up_mix(*up.nax, normed, low, out_fp16);
        auto logits = mx::reshape(qwen4_linear(up, low), {n, hc, hidden});
        return qwen4_hc_mix(normed, logits, out_bf16, out_fp16);
    }

    mx::array run_ple(int l, const mx::array& residual, const std::vector<uint32_t>& tokens, Cache& c) {
        if (!ple || ple->layer != l) return residual;
        const int n = int(tokens.size());
        ple->prefetch.join();
        std::vector<int32_t> tok_i32(tokens.begin(), tokens.end());
        std::vector<int32_t> row_ids;
        if (tree) {
            std::vector<int32_t> parents = tree->host_parents;
            if (parents.empty()) { mx::eval(tree->parents); parents.assign(tree->parents.data<int32_t>(), tree->parents.data<int32_t>() + n); }
            row_ids = ple_hist->append_tree(tok_i32, parents);
        } else row_ids = ple_hist->append_batch(tok_i32);
        mx::array gathered(0.0f);
        if (ple->table_host) {
            std::vector<uint32_t> u32(row_ids.begin(), row_ids.end());
            gathered = ple->table_host->gather(u32);
            if (!tree && !ple->prefetch.next.empty()) ple->prefetch.launch(*ple->table_host, ple_hist->peek_batch(std::exchange(ple->prefetch.next, {})));
        } else if (ple->table_gguf) {
            std::vector<uint32_t> u32(row_ids.begin(), row_ids.end());
            gathered = ple->table_gguf->gather(u32);
        } else {
            auto ids_arr = mx::array(row_ids.data(), {int(row_ids.size())}, mx::int32);
            gathered = gather_matrix_rows(*ple->table_mlx, ids_arr);
        }
        auto x_ple = mx::reshape(gathered, {n, ple->dim});
        auto key = mx::reshape(qwen4_linear(ple->key_proj, x_ple), {n, hc, hidden});
        auto val = qwen4_linear(ple->value_proj, x_ple);
        auto kn = qwen4_hc_norm(key, ple->norm_key, eps);
        auto qn = qwen4_hc_norm(residual, ple->norm_query, eps);
        auto gated = qwen4_ple_gate_broadcast(kn, qn, val);
        auto pn = mx::reshape(qwen4_hc_norm(gated, ple->norm_conv, eps), {n, hc * hidden});
        const int hist = (ple->kernel - 1) * ple->hash.ngram;
        auto h = c.ple_conv ? *c.ple_conv : mx::zeros({hist, hc * hidden}, mx::float32);
        if (capture_prefix) {
            tapes[size_t(l)].ple_prev = h;
            tapes[size_t(l)].ple_rows = pn;
        }
        auto [conv_out, next_h] = qwen4_ple_conv(pn, h, ple->conv1d, ple->kernel, ple->hash.ngram,
                                                 tree ? &tree->parents : nullptr);
        c.ple_conv = next_h;
        return mx::add(residual, mx::add(gated, mx::reshape(conv_out, {n, hc, hidden})));
    }

    std::optional<QsaRows> qsa_rows(int layer, const mx::array* xin, Cache& c, int need, int m, int cap) {
        const auto& l = lw[size_t(layer)];
        if (layer < 0 || !xin || !l.qsa || qsa_min == 0) return std::nullopt;
        const int start = need - m;
        if (kv_reserve > 0 && kv_reserve < qsa_min && kv_reserve <= kQsaPick * kQsaBlock) {
            qsa_keyed[size_t(layer)] = std::min(qsa_keyed[size_t(layer)], start);
            return std::nullopt;
        }
        const auto& w = *l.qsa;
        auto& ki = kv_index[size_t(layer)];
        if (!ki || ki->shape(2) < cap) {
            auto grown = mx::zeros({1, 1, cap, kQsaDim}, mx::float16);
            if (ki && start > 0)
                grown = mx::slice_update(grown, mx::slice(*ki, {0, 0, 0, 0}, {1, 1, start, kQsaDim}),
                                         {0, 0, 0, 0}, {1, 1, start, kQsaDim});
            ki = grown;
        }
        if (start <= qsa_keyed[size_t(layer)]) qsa_keyed[size_t(layer)] = need;
        const int deepest = need - 1 - 15;
        const int bound = deepest > 0 ? deepest / 64 * 64 : 0;
        const bool sparse = m <= 16 && bound >= qsa_min && qsa_keyed[size_t(layer)] >= bound;
        // dense causal SDPA beats QSA prefill kernels through 16K on M5 Pro when exact mode is active;
        // default mode preserves QSA from 2048 to match mlx-lm ref.f16 KLD parity.
        const int kQsaPfFrom = exact ? qsa_pf_exact_from() : (kQsaPick * kQsaBlock);
        const bool sparse_pf = m >= 256 && need > kQsaPfFrom && qsa_keyed[size_t(layer)] >= start;
        const int dq = kQsaHeads * kQsaDim;
        const int cnt = (sparse || sparse_pf) ? (dq + kQsaDim) : kQsaDim;
        const int off0 = (sparse || sparse_pf) ? 0 : dq;
        auto proj = m >= 256
                  ? mx::reshape(mx::matmul(mx::astype(*xin, mx::float16),
                                           mx::transpose(mx::slice(w.w, {off0, 0}, {off0 + cnt, hidden}))),
                                {1, m, cnt})
                  : qsa_project(*xin, w.w, off0, cnt);
        const int proj_split = proj.shape(0);
        auto kp = (sparse || sparse_pf) ? mx::slice(proj, {0, 0, dq}, {proj_split, m, dq + kQsaDim}) : proj;
        // raw indexer keys: a block key is the norm of the mean of its 4 raw keys, then RoPE at its first position (reference)
        auto keys = mx::astype(kp.shape(0) == 1 ? mx::reshape(kp, {1, 1, m, kQsaDim})
                                                : mx::reshape(mx::sum(kp, 0), {1, 1, m, kQsaDim}), mx::float16);
        ki = mx::slice_update(*ki, keys, {0, 0, start, 0}, {1, 1, need, kQsaDim});
        const bool build_blocks = sparse || sparse_pf || (cap >= qsa_min && bound >= 64 && qsa_keyed[size_t(layer)] >= bound);
        auto& bl = kv_blocks[size_t(layer)];
        if (build_blocks) {
            const int made = std::min(c.qsa_blocks, (sparse_pf ? start : bound) / kQsaBlock);
            const int want = (sparse_pf ? need : bound) / kQsaBlock;
            if (!bl || bl->shape(0) < want) {
                auto grown = mx::zeros({cap / kQsaBlock, kQsaDim}, mx::float16);
                if (bl && made > 0)
                    grown = mx::slice_update(grown, mx::slice(*bl, {0, 0}, {made, kQsaDim}), {0, 0}, {made, kQsaDim});
                bl = grown;
            }
            if (made < want) {
                auto tokens = mx::reshape(mx::slice(*ki, {0, 0, made * kQsaBlock, 0}, {1, 1, want * kQsaBlock, kQsaDim}),
                                          {(want - made) * kQsaBlock, kQsaDim});
                auto at = mx::multiply(mx::arange(made, want, mx::int32), mx::array(kQsaBlock, mx::int32));
                bl = mx::slice_update(*bl, mx::astype(qsa_norm_rope(tokens, w.block_norm, at, theta, eps, true, true), mx::float16),
                                      {made, 0}, {want, kQsaDim});
            }
            c.qsa_blocks = want;
        }
        if (!sparse && !sparse_pf) return std::nullopt;
        auto at = tree ? mx::add(tree->depth, mx::array(start, mx::int32))
                       : mx::add(mx::arange(m, mx::int32), mx::array(start, mx::int32));
        auto q = qsa_norm_rope(mx::reshape(mx::slice(proj, {0, 0, 0}, {proj_split, m, dq}),
                                           {proj_split, m * kQsaHeads, kQsaDim}),
                               w.q_norm, at, theta, eps, true, false);
        return QsaRows{mx::reshape(q, {m, kQsaHeads, kQsaDim}), *bl, qsa_min};
    }

    mx::array run_attention(int layer, const mx::array& x, Cache& c, int offset, const mx::array* x16 = nullptr) {
        const auto& l = lw[size_t(layer)];
        const auto& xq = x16 ? *x16 : x;
        const int m = x.shape(0), qdim = heads * 2 * hd, kdim = kvheads * hd;
        mx::array all(0.0f), q(0.0f), k16(0.0f), v16(0.0f), gate(0.0f);
        const int need = c.kv_len + m, start = c.kv_len;
        const bool kv_i8 = (kv_tier == KvTier::Int8 && hd == 256);
        const bool use_fused = hd == 256 && (rot & 1) == 0 && l.attn_q_norm && l.attn_k_norm;
        const int kQsaPfFrom = exact ? qsa_pf_exact_from() : (kQsaPick * kQsaBlock);
        const bool will_use_qsa_pf = use_fused && m >= 256 && l.qsa && qsa_min != 0 &&
            !(kv_reserve > 0 && kv_reserve < qsa_min && kv_reserve <= kQsaPick * kQsaBlock) &&
            need > kQsaPfFrom && qsa_keyed[size_t(layer)] >= start &&
            heads / kvheads == 8 && m5_matrix_unit() && !qsa_pf_reference_on();
        const bool use_coop8 = will_use_qsa_pf && (need > 16384 || qsa_pf_pair_on());
        if (use_fused) {
            all = l.attn_qkv_packed
                ? qwen4_linear_f16(*l.attn_qkv_packed, xq)
                : mx::concatenate({qwen4_linear(*l.attn_q, xq), qwen4_linear(*l.attn_k, xq), qwen4_linear(*l.attn_v, xq)}, 1);
            auto pos_arr = tree ? mx::add(tree->depth, mx::array(offset, mx::int32))
                                : mx::array(&offset, {1}, mx::int32);
            auto prepped = qwen4_attn_prep(all, *l.attn_q_norm, *l.attn_k_norm, pos_arr, tree.has_value(),
                                           heads, kvheads, hd, rot, theta, eps,
                                           will_use_qsa_pf ? (use_coop8 ? 1 : 2) : 0, kv_i8);
            q = std::move(prepped[0]);
            k16 = std::move(prepped[1]);
            v16 = std::move(prepped[2]);
        } else {
            mx::array q_raw(0.0f), k_raw(0.0f), v_raw(0.0f);
            if (l.attn_qkv_packed) {
                all = qwen4_linear(*l.attn_qkv_packed, x);
                q_raw = tail_slice(all, 1, 0, qdim);
                k_raw = tail_slice(all, 1, qdim, qdim + kdim);
                v_raw = tail_slice(all, 1, qdim + kdim, qdim + 2 * kdim);
            } else {
                q_raw = qwen4_linear(*l.attn_q, x);
                k_raw = qwen4_linear(*l.attn_k, x);
                v_raw = qwen4_linear(*l.attn_v, x);
            }
            auto qg = mx::reshape(q_raw, {m, heads, 2 * hd});
            q = tail_slice(qg, 2, 0, hd);
            gate = tail_slice(qg, 2, hd, 2 * hd);
            q = mx::transpose(mx::reshape(bf(mx::fast::rms_norm(q, *l.attn_q_norm, eps)), {1, m, heads, hd}), {0, 2, 1, 3});
            auto k = mx::transpose(bf(mx::fast::rms_norm(mx::reshape(k_raw, {1, m, kvheads, hd}), *l.attn_k_norm, eps)), {0, 2, 1, 3});
            auto v = mx::transpose(mx::reshape(v_raw, {1, m, kvheads, hd}), {0, 2, 1, 3});
            auto rope_rows = [&](const mx::array& t) {
                if (!tree) return mx::fast::rope(t, rot, false, theta, 1.0f, offset);
                auto rows = mx::transpose(t, {2, 1, 0, 3});
                return mx::transpose(mx::fast::rope(rows, rot, false, theta, 1.0f,
                                                    mx::add(tree->depth, mx::array(offset, mx::int32))),
                                     {2, 1, 0, 3});
            };
            q = bf(rope_rows(q));
            k = bf(rope_rows(k));
            v = bf(v);
            k16 = mx::astype(k, mx::bfloat16);
            v16 = mx::astype(v, mx::bfloat16);
            if (kv_i8) { k16 = qwen4_pack_kv_int8(k16); v16 = qwen4_pack_kv_int8(v16); }
        }

        auto& kb = kv_keys[size_t(layer)];
        auto& vb = kv_values[size_t(layer)];
        const mx::Dtype kv_dt = kv_i8 ? mx::uint8 : mx::bfloat16;
        const int kv_w = kv_i8 ? 272 : hd;
        if (!kb || kb->shape(2) < need || kb->dtype() != kv_dt || kb->shape(3) != kv_w) {
            const int cap = kv_capacity(kb && kb->dtype() == kv_dt && kb->shape(3) == kv_w ? kb->shape(2) : 0, need, kv_reserve, context, kAttentionSegment);
            auto nk = mx::zeros({1, kvheads, cap, kv_w}, kv_dt);
            auto nv = mx::zeros({1, kvheads, cap, kv_w}, kv_dt);
            if (kb && c.kv_len > 0 && kb->dtype() == kv_dt && kb->shape(3) == kv_w) {
                nk = mx::slice_update(nk, mx::slice(*kb, {0, 0, 0, 0}, {1, kvheads, c.kv_len, kv_w}), {0, 0, 0, 0}, {1, kvheads, c.kv_len, kv_w});
                nv = mx::slice_update(nv, mx::slice(*vb, {0, 0, 0, 0}, {1, kvheads, c.kv_len, kv_w}), {0, 0, 0, 0}, {1, kvheads, c.kv_len, kv_w});
            }
            kb = nk;
            vb = nv;
        }
        kb = mx::slice_update(*kb, k16, {0, 0, c.kv_len, 0}, {1, kvheads, need, kv_w});
        vb = mx::slice_update(*vb, v16, {0, 0, c.kv_len, 0}, {1, kvheads, need, kv_w});
        c.kv_len = need;

        const auto qrows = qsa_rows(layer, &x, c, need, m, kb->shape(2));
        const bool dense_fast = m <= 16 && !exact && (!qrows || (need - 16) < qrows->from);
        const bool qsa_pf = m >= 256 && qrows && need > (exact ? qsa_pf_exact_from() : (kQsaPick * kQsaBlock)), qsa_pf_ref = qsa_pf && qsa_pf_reference_on();
        const bool qsa_pf_native_i8 = qsa_pf && !qsa_pf_ref && qsa_pf_pair_on() && q.ndim() == 5 && q.dtype() == mx::bfloat16 && m5_matrix_unit() && heads == kvheads * 8;
        auto kd_buf = (kv_i8 && !qsa_pf_native_i8) ? qwen4_dequant_kv_int8(*kb, need) : *kb;
        auto vd_buf = (kv_i8 && !qsa_pf_native_i8) ? qwen4_dequant_kv_int8(*vb, need) : *vb;
        const mx::array& ka = (kv_i8 && !qsa_pf_native_i8) ? kd_buf : *kb;
        const mx::array& va = (kv_i8 && !qsa_pf_native_i8) ? vd_buf : *vb;
        auto out = dense_fast
                 ? decode_attention_bf16(q, ka, va, 1.0f / std::sqrt(float(hd)), need,
                                         tree ? &tree->visible : nullptr,
                                         tree ? &tree->host_parents : nullptr)
                 : (qsa_pf
                    ? (qsa_pf_ref ? prefill_attention_qsa_ref(q, ka, va, 1.0f / std::sqrt(float(hd)), need, *qrows, start)
                                  : prefill_attention_qsa_kernels(q, ka, va, 1.0f / std::sqrt(float(hd)), need, *qrows, start,
                                                                  will_use_qsa_pf, use_coop8 ? 1 : 0, false))
                    : causal_attention_rows(q, ka, va, 1.0f / std::sqrt(float(hd)), need,
                                            tree ? &tree->visible : nullptr,
                                            tree ? &tree->host_parents : nullptr,
                                            capture_prefix, qrows ? &*qrows : nullptr, exact));
        if (use_fused) {
            const bool o_fp16 = l.attn_o && l.attn_o->nax;
            return qwen4_linear_f16(*l.attn_o, qwen4_attn_gate(out, all, heads, hd, o_fp16));
        }
        out = mx::reshape(mx::transpose(out, {0, 2, 1, 3}), {m, heads, hd});
        out = bf(mx::multiply(out, mx::sigmoid(gate)));
        return qwen4_linear_f16(*l.attn_o, mx::reshape(out, {m, heads * hd}));
    }

    mx::array run_gdn(int layer, const mx::array& x, Cache& c, PrefixTape& tape, const mx::array* x16 = nullptr) {
        const auto& l = lw[size_t(layer)];
        const auto& xq = x16 ? *x16 : x;
        const int m = x.shape(0), width = (2 * kh + vh) * dk, zwidth = vh * dv;
        if (capture_prefix) tape.state_before = c.state;
        auto history = c.conv ? *c.conv : mx::zeros({conv - 1, width}, mx::float32);
        if (m > 16 && !capture_prefix && l.gdn_qkvz_packed && conv == 4 && dk == 128 && dv == 128 &&
            ((l.gdn_qkvz_packed->nax && !l.gdn_qkvz_packed->nax->q6 && l.gdn_qkvz_packed->nax->group % 32 == 0 &&
              l.gdn_qkvz_packed->nax->columns % 64 == 0) ||
             (!l.gdn_qkvz_packed->gguf && l.gdn_qkvz_packed->bits == 4 && l.gdn_qkvz_packed->scales))) {
            auto [full16, a, b] = qwen4_gdn_proj_prefill(*l.gdn_qkvz_packed, l.gdn_ab_nax,
                                                         l.gdn_ab_packed ? &*l.gdn_ab_packed : nullptr,
                                                         l.gdn_a ? &*l.gdn_a : nullptr,
                                                         l.gdn_b ? &*l.gdn_b : nullptr, x, m, vh);
            const bool bf16_scan = m >= 64;
            auto packed = gdn_pre_pack_with_history(history, full16, width, *l.gdn_conv1d, kh, 1.0f / std::sqrt(float(dk)), bf16_scan, bf16_scan);
            c.conv = std::move(packed.history);
            auto q = mx::reshape(packed.q, {1, m, kh, dk}), k = mx::reshape(packed.k, {1, m, kh, dk}), v = mx::reshape(packed.v, {1, m, vh, dv});
            auto gates = gdn_gates_native(a, b, *l.gdn_dt_bias, *l.gdn_a_neg);
            auto decay = mx::reshape(gates.first, {1, m, vh});
            auto beta = mx::reshape(gates.second, {1, m, vh});
            auto scanned = bf16_scan ? gdn_scan8_staged_bf16(q, k, v, decay, beta, c.state, 32, false)
                                     : gdn_scan(q, k, v, decay, beta, c.state, false, false, false);
            c.state = scanned.state;
            const int gdn_omode = (m > 32 && l.gdn_out && l.gdn_out->nax && !l.gdn_out->nax->q6 &&
                                   l.gdn_out->nax->group % 32 == 0 && l.gdn_out->nax->columns % 64 == 0)
                                      ? 2 : ((l.gdn_out && !l.gdn_out->gguf && l.gdn_out->bits == 4) ? 1 : 0);
            auto out = gdn_post_pack(scanned.output, full16, width, *l.gdn_norm, eps, true, gdn_omode);
            return qwen4_linear_f16(*l.gdn_out, mx::reshape(out, {m, vh * dv}));
        }

        const bool use_ab_fused = (m <= 16 || (capture_prefix && m <= 32)) && l.gdn_ab_fp32.has_value();
        mx::array a(0.0f), b(0.0f);
        if (!use_ab_fused) {
            if (l.gdn_ab_packed) {
                auto ab = qwen4_linear(*l.gdn_ab_packed, x);
                a = tail_slice(ab, 1, 0, vh); b = tail_slice(ab, 1, vh, 2 * vh);
            } else { a = qwen4_linear(*l.gdn_a, x); b = qwen4_linear(*l.gdn_b, x); }
        }

        if (m <= 16 || (capture_prefix && m <= 32)) {
            if (l.gdn_qkvz_packed) {
                auto qkvz = qwen4_linear(*l.gdn_qkvz_packed, xq);
                if (capture_prefix) { tape.conv_prev = history; tape.conv_rows = tail_slice(qkvz, 1, 0, width); }
                auto step = gdn_step_fused(history, qkvz, *l.gdn_conv1d,
                                           use_ab_fused ? x : a, use_ab_fused ? *l.gdn_ab_fp32 : b,
                                           *l.gdn_dt_bias, *l.gdn_a_neg, qkvz,
                                           *l.gdn_norm, eps, 1.0f / std::sqrt(float(dk)), c.state, kh, vh,
                                           width + zwidth, width + zwidth, width, tree ? &tree->parents : nullptr, 0, true,
                                           false);
                c.conv = step.history;
                c.state = step.state;
                if (capture_prefix) { tape.states.reset(); tape.keys = step.keys; tape.decay = step.decay; tape.deltas = step.deltas; }
                return qwen4_linear(*l.gdn_out, step.out);
            }
            auto qkv = qwen4_linear(*l.gdn_qkv, x);
            auto z = qwen4_linear(*l.gdn_z, x);
            if (capture_prefix) { tape.conv_prev = history; tape.conv_rows = qkv; }
            auto step = gdn_step_fused(history, qkv, *l.gdn_conv1d,
                                       use_ab_fused ? x : a, use_ab_fused ? *l.gdn_ab_fp32 : b,
                                       *l.gdn_dt_bias, *l.gdn_a_neg, z,
                                       *l.gdn_norm, eps, 1.0f / std::sqrt(float(dk)), c.state, kh, vh,
                                       0, 0, 0, tree ? &tree->parents : nullptr, 0, true, false);
            c.conv = step.history;
            c.state = step.state;
            if (capture_prefix) { tape.states.reset(); tape.keys = step.keys; tape.decay = step.decay; tape.deltas = step.deltas; }
            return qwen4_linear(*l.gdn_out, step.out);
        }
        mx::array qkv(0.0f), z(0.0f);
        if (l.gdn_qkvz_packed) {
            auto qkvz = qwen4_linear(*l.gdn_qkvz_packed, x);
            qkv = tail_slice(qkvz, 1, 0, width);
            z = tail_slice(qkvz, 1, width, width + zwidth);
        } else {
            qkv = qwen4_linear(*l.gdn_qkv, x);
            z = qwen4_linear(*l.gdn_z, x);
        }
        if (tree) throw std::invalid_argument("qwen4 MLX: tree verify needs <= 32 rows");

        auto joined = mx::concatenate({history, qkv}, 0);
        if (capture_prefix) tape.conv_inputs = joined;
        const bool fused = m > 16 && !capture_prefix;
        auto conv_res = fused ? gdn_pre_fused(joined, *l.gdn_conv1d, kh, 1.0f / std::sqrt(float(dk)))
                              : gdn_convolve_native(joined, *l.gdn_conv1d);
        c.conv = tqllm::mlx_backend::contig_rc(tail_slice(joined, 0, m, m + conv - 1));
        auto q = mx::reshape(tail_slice(conv_res, 1, 0, kh * dk), {1, m, kh, dk});
        auto k = mx::reshape(tail_slice(conv_res, 1, kh * dk, 2 * kh * dk), {1, m, kh, dk});
        auto v = mx::reshape(tail_slice(conv_res, 1, 2 * kh * dk, width), {1, m, vh, dv});
        if (!fused) {
            q = gdn_normalize(q, 1.0f / std::sqrt(float(dk)), true);
            k = gdn_normalize(k, 1.0f, true);
        }
        auto gates = gdn_gates_native(a, b, *l.gdn_dt_bias, *l.gdn_a_neg);
        auto decay = mx::reshape(gates.first, {1, m, vh});
        auto beta = mx::reshape(gates.second, {1, m, vh});
        auto scanned = gdn_scan(q, k, v, decay, beta, c.state, capture_prefix, capture_prefix, false);
        if (capture_prefix) { tape.states = scanned.snapshots; tape.keys = k; tape.decay = decay; tape.deltas = scanned.deltas; }
        c.state = scanned.state;
        auto z4 = mx::reshape(z, {1, m, vh, dv});
        auto out = fused ? gdn_post_fused(scanned.output, z4, *l.gdn_norm, eps, true)
                         : bf(mx::multiply(mx::fast::rms_norm(bf(scanned.output), *l.gdn_norm, eps), mx::sigmoid(z4)));
        return qwen4_linear_f16(*l.gdn_out, mx::reshape(out, {m, vh * dv}));
    }

    mx::array run_moe(int layer, const mx::array& x, const mx::array* x16 = nullptr) {
        const auto& l = lw[size_t(layer)];
        const auto& xm = x16 ? *x16 : x;
        const int n = x.shape(0);
        mx::array router_logits(0.0f), sh_w(0.0f), ids(0.0f), wts(0.0f);
        if (n <= kQmvExactRows && l.router_sh_packed && !l.router_sh_packed->nax && !l.router_sh_packed->gguf &&
            ((l.router_sh_packed->bits == 4 && l.router_sh_packed->scales &&
              (l.router_sh_packed->mode == "mxfp4" || l.router_sh_packed->mode == "affine")) ||
             (l.router_sh_packed->bits == 8 && l.router_sh_packed->scales && l.router_sh_packed->biases &&
              l.router_sh_packed->mode == "affine") ||
             l.router_sh_packed->bits == 0) &&
            hidden % 512 == 0 && hidden <= 4096 && experts <= 512) {
            std::tie(ids, wts, sh_w) = qwen4_router_topk_sh(x, *l.router_sh_packed, experts, topk);
        } else if (n > 32 && m5_matrix_unit() && l.router_sh_nax && !l.router_sh_nax->q6 &&
                   l.router_sh_nax->group % 32 == 0 && l.router_sh_nax->columns % 64 == 0) {
            auto rsh = tail_slice(nax_affine_prefill(*l.router_sh_nax, x, 0, std::nullopt, 32, 32, 4, 1, 1, 1),
                                  1, 0, experts + 1);
            std::tie(ids, wts, sh_w) = qwen4_moe_topk_sh(rsh, experts, topk);
        } else if (l.router_sh_packed) {
            auto rsh = qwen4_linear(*l.router_sh_packed, x);
            std::tie(ids, wts, sh_w) = qwen4_moe_topk_sh(rsh, experts, topk);
        } else {
            router_logits = qwen4_linear(l.router, x);
            sh_w = mx::sigmoid(qwen4_linear(l.shared_gate_inp, x));
            std::tie(ids, wts) = qwen4_moe_topk(router_logits, topk);
        }

        mx::array sh_act(0.0f);
        if (l.shared_gu_packed && l.shared_gu_packed->nax && !l.shared_gu_packed->nax->q6 &&
            (n <= 32 || (l.shared_gu_packed->nax->group % 32 == 0 && l.shared_gu_packed->nax->columns % 64 == 0))) {
            sh_act = qwen4_swiglu_bf16(qwen4_linear_f16(*l.shared_gu_packed, xm), l.shared_down.nax.has_value());
        } else if (n <= 16 && l.shared_gate.nax && l.shared_up.nax && !l.shared_gate.nax->q6 && !l.shared_up.nax->q6) {
            sh_act = nax_affine_swiglu(*l.shared_gate.nax, *l.shared_up.nax, xm);
        } else if (l.shared_gu_packed && !l.shared_gu_packed->gguf && l.shared_gu_packed->bits == 4) {
            sh_act = qwen4_swiglu_bf16(qwen4_linear_bf16(*l.shared_gu_packed, xm));
        } else if (l.shared_gu_packed) {
            auto gu = qwen4_linear(*l.shared_gu_packed, xm);
            const int sff = gu.shape(1) / 2;
            sh_act = silu(tail_slice(gu, 1, 0, sff)) * tail_slice(gu, 1, sff, 2 * sff);
        } else {
            sh_act = silu(qwen4_linear(l.shared_gate, xm)) * qwen4_linear(l.shared_up, xm);
        }
        auto sh_down = (n > 32 && l.shared_down.nax && !l.shared_down.nax->q6)
                     ? qwen4_linear_f16(l.shared_down, sh_act) : qwen4_linear(l.shared_down, sh_act);

        // GGUF K-quant / IQ / Q8_0 routed experts: fused gate+up+silu and down+combine Metal kernels.
        if (l.exps_gate.gguf_type) {
            auto act = qwen4_moe_gu_kq(x, ids, l.exps_gate, l.exps_up);
            return qwen4_moe_down_combine_kq(act, ids, wts, l.exps_down, mx::multiply(sh_down, sh_w));
        }

        // MLX mxfp4 / affine 4-bit repacked to M5 NAX: zero-overhead coalesced MoE for both decode and prefill.
        if (l.exps_gate.nax_words && l.exps_up.nax_words && l.exps_down.nax_words) {
            if (n > 16) return qwen4_moe_nax_prefill(x, ids, wts, l.exps_gate, l.exps_up, l.exps_down,
                                                     sh_down, sh_w, n > 32);
            if (n >= 2) return qwen4_moe_nax_grouped(xm, ids, wts, l.exps_gate, l.exps_up, l.exps_down, sh_down, sh_w);
            auto act = qwen4_moe_nax_gu(xm, ids, l.exps_gate, l.exps_up);
            return qwen4_moe_nax_down_combine(act, ids, wts, l.exps_down, sh_down, sh_w);
        }

        // MLX mxfp4 / affine 4-bit: fused q4dot16 for decode + verify rows (each row alone: equal to its step, #163), NAX prefill.
        if (n <= kQmvExactRows && l.exps_gate.bits == 4 && l.exps_up.bits == 4 && l.exps_down.bits == 4 &&
            expert_ff == 512 && hidden % 512 == 0) {
            auto act = qwen4_moe_gu(x, ids, l.exps_gate, l.exps_up);
            return qwen4_moe_down_combine(act, ids, wts, l.exps_down, sh_down, sh_w);
        }
        if (n > 8 && n * topk >= 64 && l.exps_gate.bits == 4 && l.exps_up.bits == 4 && l.exps_down.bits == 4 &&
            !l.exps_gate.gguf_type && expert_ff % 64 == 0 && hidden % 128 == 0 && experts <= 256 && m5_matrix_unit()) {
            return qwen4_moe_mlx_prefill(x, ids, wts, l.exps_gate, l.exps_up, l.exps_down, sh_down, sh_w);
        }
        auto sh_out = mx::multiply(sh_down, sh_w);

        auto x_qmm = mx::astype(x, mx::bfloat16);
        auto qmm = [&](const Qwen4ExpertBank& m, const mx::array& in, const mx::array& idx, bool sorted) {
            std::optional<mx::array> lhs;
            if (!sorted && n == 1) lhs = FloatxExperts::zero_rows(topk);
            return mx::gather_qmm(in, m.weight, *m.scales, m.biases, lhs, idx,
                                  true, m.group, m.bits, m.mode, std::nullopt, sorted);
        };
        mx::array routed_out = mx::array(0.0f);
        if (n * topk >= 64) {
            ExpertGroups grp(ids);
            auto gx = grp.gather(x_qmm, topk);
            auto act = mx::astype(silu(qmm(l.exps_gate, gx, grp.ids, true)) * qmm(l.exps_up, gx, grp.ids, true), mx::bfloat16);
            auto dn = grp.scatter(mx::astype(qmm(l.exps_down, act, grp.ids, true), mx::float32), n, topk);
            routed_out = mx::sum(mx::multiply(dn, mx::reshape(wts, {n, topk, 1})), 1);
        } else {
            auto xr = mx::reshape(x_qmm, {n, 1, 1, hidden});
            auto g = mx::squeeze(qmm(l.exps_gate, xr, ids, false), 2);
            auto u = mx::squeeze(qmm(l.exps_up, xr, ids, false), 2);
            auto act = mx::astype(silu(g) * u, mx::bfloat16);
            auto dn = mx::astype(mx::squeeze(qmm(l.exps_down, mx::expand_dims(act, 2), ids, false), 2), mx::float32);
            routed_out = mx::sum(mx::multiply(dn, mx::reshape(wts, {n, topk, 1})), 1);
        }
        return mx::add(routed_out, sh_out);
    }

    void materialize_pending_gdn() {
        q4d_materialize_pending_gdn(lw, caches, kv_keys, kv_values, kv_index, conv - 1, kh, vh);
    }
    bool can_defer_gdn() const {
        static const bool env_stages = tqllm::debug_on("stageprof");
        const auto* q4d_v = tqllm::debug_value("q4_metal_decode");
        return metal_decode != nullptr && (!q4d_v || *q4d_v != "0") && !mtp && !stage_tap && !stage_profiling && !env_stages &&
               (kv_tier == KvTier::Bf16 || (kv_tier == KvTier::Int8 && hd == 256));
    }

    std::vector<mx::array> op_roots(const mx::array& lg) const { std::vector<mx::array> r{lg}; for (int l = 0; l < layers; ++l) for (const auto* o : {&caches[size_t(l)].conv, &caches[size_t(l)].state, &caches[size_t(l)].ple_conv, &kv_keys[size_t(l)], &kv_values[size_t(l)]}) if (*o) r.push_back(**o); return r; }
    mx::array forward(std::span<const uint32_t> tokens, bool all_logits) {
        const auto t0 = std::chrono::steady_clock::now();
        if (tokens.empty() || tokens.size() > size_t(context - pos))
            throw std::invalid_argument("qwen4 MLX: token batch exceeds remaining context");
        const int n = int(tokens.size());
        auto tok_arr = device_ids ? *device_ids : mx::array(tokens.data(), {n}, mx::uint32);
        std::vector<uint32_t> host_tokens;
        if (!device_ids || device_ids_have_host) host_tokens.assign(tokens.begin(), tokens.end());
        else if (embed_gguf) { mx::eval(tok_arr); host_tokens.assign(tok_arr.data<uint32_t>(), tok_arr.data<uint32_t>() + n); }

        static const bool env_stages = tqllm::debug_on("stageprof");
        static const bool env_gt = debug_on("gputime"), env_opc = debug_on("opcount");
        const bool st_prof = stage_profiling || env_stages;
        auto add_stage = [&](const char* k, const auto& arr, std::chrono::steady_clock::time_point& ts) {
            if (stage_tap) stage_tap(tap_layer, k, arr);
            if (!st_prof) return;
            mx::eval(arr);
            const auto now = std::chrono::steady_clock::now();
            stages[k] += std::chrono::duration<double, std::milli>(now - ts).count();
            ts = now;
        };
        if (st_prof) stages.clear();
        auto ts = t0;
        const bool pf32 = n > 32;
        auto emb = embed_ids(tok_arr, host_tokens);
        auto residual = tqllm::mlx_backend::contig_rc(mx::broadcast_to(mx::reshape(pf32 ? mx::astype(emb, mx::bfloat16) : emb, {n, 1, hidden}), {n, hc, hidden}));
        add_stage("embed", residual, ts);

        std::optional<mx::array> an; bool an_lz = false;  // an_lz: an holds the inverse RMS [n, hc] (lazy norm), not the normed rows
        std::vector<mx::array> df_taps;
        const bool cap_df = !dflash_layers.empty() && dflash_capture;
        auto fill_host_tokens = [&](const mx::array& res_dep) {
            if (!host_tokens.empty()) return;
            mx::async_eval(res_dep);
            mx::eval(tok_arr);
            host_tokens.resize(size_t(n));
            for (int i = 0; i < n; ++i) host_tokens[size_t(i)] = tok_arr.data<uint32_t>()[i];
        };

        const auto* q4d_v = tqllm::debug_value("q4_metal_decode");
        const bool kv_ok = kv_tier == KvTier::Bf16 || (kv_tier == KvTier::Int8 && hd == 256);
        if ((!q4d_v || *q4d_v != "0") && !pf32 && !mtp && !st_prof && !stage_tap && n >= 1 && n <= 16 && kv_ok) {
            const int ple_l = ple ? ple->layer : -1;
            Q4DecodeBridgeConfig cfg{layers, hidden, hc, hc_low, heads, kvheads, hd, rot, theta, eps, kh, vh, dk, dv,
                                     conv, experts, topk, expert_ff, shared_ff, vocab, &out_hc_norm, &out_hc_down, &out_hc_up, &lm_head, &dflash_layers, &lw, exact, kv_tier == KvTier::Int8};
            mx::array res_in = residual;  // a layer-0 PLE runs inside the bridge, after it has accepted the step
            auto ple_cb = [&](const mx::array& r_mid) -> mx::array { fill_host_tokens(r_mid); return run_ple(ple_l, r_mid, host_tokens, caches[size_t(ple_l)]); };
            auto head_cb = [&](const mx::array& r) { auto rr = (all_logits || n == 1) ? r : tail_slice(r, 0, n - 1, n); auto o = qwen4_hc_norm(rr, out_hc_norm, eps);  // exact: the head below
                return qwen4_linear(lm_head, hc_mix_step(o, out_hc_down, out_hc_up, nullptr, std::nullopt, nullptr, false, out_hc_up.nax && !out_hc_up.nax->q6 && rr.shape(0) <= 16 && lm_head.nax && !lm_head.nax->q6)); };
            if (auto step = q4d_try_ensure_and_run(metal_decode, metal_decode_checked, cfg, res_in, caches, tapes, kv_keys, kv_values, kv_index, kv_blocks, qsa_keyed, qsa_min, kv_reserve, context, pos,
                                                   tree ? &tree->parents : nullptr, tree ? &tree->depth : nullptr, tree ? &tree->visible : nullptr, all_logits, cap_df, capture_prefix, ple_l, ple_cb, exact ? head_cb : std::function<mx::array(const mx::array&)>{})) {
                pos += n; tap_layer = layers; dflash_feats = cap_df ? std::move(step->dflash_feats) : std::nullopt; ++qwen4_path_counts().raw;
                const auto t1 = std::chrono::steady_clock::now();
                if (!no_eval) { if (env_gt) qwen4_gpu_probe().attach(); mx::eval(step->logits); if (env_gt) qwen4_gpu_probe().report(n); }
                times = {std::chrono::duration<double, std::milli>(t1 - t0).count(), std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count()};
                return std::move(step->logits);
            }
        }

        materialize_pending_gdn();
        if (cap_df) df_taps.assign(dflash_layers.size(), mx::array(0.0f)); if (n <= 16) ++qwen4_path_counts().mlx;
        for (int l = 0; l < layers; ++l) {
            if (tap_layer = l; ple && ple->layer == l) {
                fill_host_tokens(residual);
                residual = run_ple(l, residual, host_tokens, caches[size_t(l)]);
                if (pf32 && residual.dtype() != mx::bfloat16) residual = mx::astype(residual, mx::bfloat16);
                add_stage("ple", residual, ts);
                an.reset();
            }
            auto& c = caches[size_t(l)];
            const auto& w = lw[size_t(l)];

            if (!an) an = qwen4_hc_norm(residual, w.hc_attn_norm, eps, pf32), an_lz = false;
            mx::array attn_inj(0.0f), a16(0.0f); const bool a_fp16 = pf32 && (w.full_attn ? (w.attn_qkv_packed && w.attn_qkv_packed->nax) : (w.gdn_qkvz_packed && w.gdn_qkvz_packed->nax));
            auto attn_in = hc_mix_step(an_lz ? residual : *an, w.hc_attn_down, w.hc_attn_up, &w.hc_attn_inject, w.hc_attn_di, &attn_inj,
                                       !a_fp16 && n > 16 && !w.full_attn, a_fp16,
                                       (n <= 16 && w.hc_attn_up.nax) ? &a16 : nullptr, an_lz ? &*an : nullptr, &w.hc_attn_norm);
            if (cap_df) for (size_t di = 0; di < dflash_layers.size(); ++di) if (dflash_layers[di] == l) df_taps[di] = mx::astype(attn_in, mx::bfloat16);
            add_stage("hc_attn", attn_in, ts);
            auto attn_out = w.full_attn ? run_attention(l, attn_in, c, pos, a16.ndim() == 2 ? &a16 : nullptr)
                                        : run_gdn(l, attn_in, c, tapes[size_t(l)], a16.ndim() == 2 ? &a16 : nullptr);
            add_stage(w.full_attn ? "attn" : "gdn", attn_out, ts);
            const bool f_lz = pf32 && qwen4_hc_lazy_ok(n, hc, hidden, hc_low, w.hc_ffn_di, w.hc_ffn_up); auto [res_mid, fn] = qwen4_hc_combine_norm(residual, attn_out, attn_inj, w.hc_ffn_norm, eps, f_lz ? 3 : (pf32 ? 1 : 0), pf32);
            residual = std::move(res_mid);
            add_stage("hc_attn_comb", residual, ts);
            mx::array ffn_inj(0.0f), f16(0.0f);
            const bool f_fp16 = pf32 && w.exps_gate.nax_words.has_value();
            auto ffn_in = hc_mix_step(f_lz ? residual : fn, w.hc_ffn_down, w.hc_ffn_up, &w.hc_ffn_inject, w.hc_ffn_di, &ffn_inj,
                                      false, f_fp16, (n <= 16 && w.hc_ffn_up.nax) ? &f16 : nullptr, f_lz ? &fn : nullptr, &w.hc_ffn_norm);
            add_stage("hc_ffn", ffn_in, ts);
            auto ffn_out = run_moe(l, ffn_in, f16.ndim() == 2 ? &f16 : nullptr);
            add_stage("moe", ffn_out, ts);
            if (l + 1 < layers && (!ple || ple->layer != l + 1)) {
                const auto& nw = lw[size_t(l + 1)]; an_lz = pf32 && qwen4_hc_lazy_ok(n, hc, hidden, hc_low, nw.hc_attn_di, nw.hc_attn_up);
                auto [res_next, next_an] = qwen4_hc_combine_norm(residual, ffn_out, ffn_inj, nw.hc_attn_norm, eps, an_lz ? 3 : (pf32 ? 1 : 0), pf32);
                residual = std::move(res_next);
                an = std::move(next_an);
            } else {
                residual = qwen4_hc_combine(residual, ffn_out, ffn_inj, pf32);
                an.reset();
            }
            add_stage("hc_ffn_comb", residual, ts);
            if (!st_prof && !env_opc && (l == 1 || (l > 1 && (l - 1) % 4 == 0) || l == layers - 1)) { if (env_gt) qwen4_gpu_probe().attach(); mx::async_eval(residual); }
        }

        pos += n, tap_layer = layers;
        if (mtp) last_hidden = residual;
        if (cap_df) dflash_feats = df_taps.size() == 1 ? df_taps[0] : mx::concatenate(df_taps, -1);
        else dflash_feats.reset();
        const auto t1 = std::chrono::steady_clock::now();
        auto res_rows = (all_logits || n == 1) ? residual : tail_slice(residual, 0, n - 1, n);
        auto on = qwen4_hc_norm(res_rows, out_hc_norm, eps);
        const bool out_fp16 = out_hc_up.nax && !out_hc_up.nax->q6 && res_rows.shape(0) <= 16 &&
                              lm_head.nax && !lm_head.nax->q6;
        auto h_out = hc_mix_step(on, out_hc_down, out_hc_up, nullptr, std::nullopt, nullptr, false, out_fp16);
        add_stage("hc_out", h_out, ts);
        auto logits = qwen4_linear(lm_head, h_out);
        if (env_opc && n == 1) qwen4_count_ops(op_roots(logits));
        if (n > 16) {
            std::vector<mx::array> evals;
            evals.reserve(2 + size_t(layers) * 5);
            evals.push_back(logits);
            if (dflash_feats) evals.push_back(*dflash_feats);
            for (int l = 0; l < layers; ++l) {
                if (kv_index[size_t(l)]) evals.push_back(*kv_index[size_t(l)]);
                if (kv_blocks[size_t(l)]) evals.push_back(*kv_blocks[size_t(l)]);
                const auto& c = caches[size_t(l)];
                if (c.conv) evals.push_back(*c.conv);
                if (c.state) evals.push_back(*c.state);
                if (c.ple_conv) evals.push_back(*c.ple_conv);
            }
            mx::eval(evals);
        } else if (!no_eval) {
            if (env_gt) qwen4_gpu_probe().attach(); mx::eval(logits); if (env_gt) qwen4_gpu_probe().report(n);
        }
        add_stage("lm_head", logits, ts);
        if (env_stages) {
            std::fprintf(stderr, "QWEN4_STAGES n=%d pos=%d", n, pos);
            for (const auto& [k, v] : stages) std::fprintf(stderr, " %s=%.2f", k.c_str(), v);
            std::fprintf(stderr, " total=%.2f ms\n", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
        const auto t2 = std::chrono::steady_clock::now();
        times = {std::chrono::duration<double, std::milli>(t1 - t0).count(),
                 std::chrono::duration<double, std::milli>(t2 - t1).count()};
        return logits;
    }

    mx::array mtp_step_hidden(const mx::array& emb, const mx::array& h_rows) {
        const int n = emb.shape(0);
        auto en = qwen4_hc_norm(mx::reshape(emb, {n, 1, hidden}), mx::reshape(mtp->enorm, {1, hidden}), eps);
        auto en_b = mx::broadcast_to(en, {n, hc, hidden});
        auto hn = qwen4_hc_norm(h_rows, mtp->hnorm, eps);
        auto cat = mx::reshape(mx::concatenate({en_b, hn}, -1), {n * hc, 2 * hidden});
        auto residual = mx::reshape(qwen4_linear(mtp->eh_proj, cat), {n, hc, hidden});

        const int ml = layers;
        auto& mc = caches[size_t(ml)];
        const auto& mw = lw[size_t(ml)];
        auto an = qwen4_hc_norm(residual, mw.hc_attn_norm, eps);
        mx::array attn_inj(0.0f);
        auto attn_in = hc_mix_step(an, mw.hc_attn_down, mw.hc_attn_up, &mw.hc_attn_inject, mw.hc_attn_di, &attn_inj);
        auto attn_out = run_attention(ml, attn_in, mc, mc.kv_len);
        residual = qwen4_hc_combine(residual, attn_out, attn_inj);

        auto fn = qwen4_hc_norm(residual, mw.hc_ffn_norm, eps);
        mx::array ffn_inj(0.0f);
        auto ffn_in = hc_mix_step(fn, mw.hc_ffn_down, mw.hc_ffn_up, &mw.hc_ffn_inject, mw.hc_ffn_di, &ffn_inj, n > 16);
        auto ffn_out = run_moe(ml, ffn_in);
        return qwen4_hc_combine(residual, ffn_out, ffn_inj);
    }

    std::pair<mx::array, mx::array> mtp_head_arg(const mx::array& h_last, bool need_prob = false) const {
        auto hn_out = qwen4_hc_norm(h_last, mtp->hc_head_norm, eps);
        auto h_out = hc_mix_step(hn_out, mtp->hc_head_down, mtp->hc_head_up, nullptr, std::nullopt, nullptr);
        auto logits = qwen4_linear(draft_lm_head ? *draft_lm_head : lm_head, h_out);
        auto best = mx::astype(mx::argmax(logits, -1), mx::uint32);
        auto tok = draft_vocab_ids ? mx::take(*draft_vocab_ids, best, 0) : best;
        if (!need_prob) return {std::move(tok), mx::zeros({1}, mx::float32)};
        auto f = mx::astype(logits, mx::float32);
        auto mxv = mx::squeeze(mx::max(f, -1, true), -1);
        auto prob = mx::exp(mx::subtract(mxv, mx::logsumexp(f, -1)));
        return {std::move(tok), std::move(prob)};
    }

    void mtp_prefill(std::span<const uint32_t> tokens, const mx::array& h_rows) {
        if (!mtp || tokens.empty() || h_rows.ndim() != 3 || h_rows.shape(0) != int(tokens.size()) ||
            h_rows.shape(1) != hc || h_rows.shape(2) != hidden)
            throw std::invalid_argument("qwen4 MLX: invalid MTP inputs");
        const int n = int(tokens.size());
        std::vector<uint32_t> host_tokens(tokens.begin(), tokens.end());
        auto emb = embed_ids(mx::array(host_tokens.data(), {n}, mx::uint32), host_tokens);
        auto residual = mtp_step_hidden(emb, h_rows);
        mtp_h = tail_slice(residual, 0, n - 1, n);
        mx::async_eval(*mtp_h);
    }

    uint32_t mtp_advance(std::span<const uint32_t> tokens, const mx::array& h_rows) {
        return mtp_advance_drafts(tokens, h_rows, 1)[0];
    }

    std::vector<uint32_t> mtp_advance_drafts(std::span<const uint32_t> tokens, const mx::array& h_rows,
                                               int count, std::vector<float>* probs = nullptr) {
        if (!mtp || tokens.empty() || h_rows.ndim() != 3 || h_rows.shape(0) != int(tokens.size()) ||
            h_rows.shape(1) != hc || h_rows.shape(2) != hidden)
            throw std::invalid_argument("qwen4 MLX: invalid MTP inputs");
        if (count <= 0) { mtp_prefill(tokens, h_rows); if (probs) probs->clear(); return {}; }
        const bool wp = probs != nullptr;
        const int n = int(tokens.size());
        std::vector<uint32_t> host_tokens(tokens.begin(), tokens.end());
        auto emb = embed_ids(mx::array(host_tokens.data(), {n}, mx::uint32), host_tokens);
        auto cur_h = tail_slice(mtp_step_hidden(emb, h_rows), 0, n - 1, n);
        auto [cur_tok, cur_p] = mtp_head_arg(cur_h, wp);
        if (count == 1) {
            mtp_h = cur_h;
            if (wp) {
                mx::eval(cur_tok, cur_p, *mtp_h);
                probs->assign(1, cur_p.item<float>());
            } else {
                mx::eval(cur_tok, *mtp_h);
            }
            return {cur_tok.item<uint32_t>()};
        }
        return mtp_chain_from_device(cur_tok, cur_p, cur_h, count, probs);
    }

    std::vector<uint32_t> mtp_chain_from_device(mx::array cur_tok, mx::array cur_p, mx::array cur_h,
                                                int count, std::vector<float>* probs) {
        const bool wp = probs != nullptr;
        const int ml = layers;
        const int saved_kv = caches[size_t(ml)].kv_len;
        const int saved_qb = caches[size_t(ml)].qsa_blocks;
        const int saved_qk = qsa_keyed[size_t(ml)];
        if (embed_gguf) {
            if (wp) mx::eval(cur_tok, cur_p, cur_h);
            else mx::eval(cur_tok, cur_h);
            std::vector<uint32_t> out{cur_tok.item<uint32_t>()};
            if (wp) probs->assign(1, cur_p.item<float>());
            for (int i = 1; i < count; ++i) {
                std::vector<uint32_t> one{out.back()};
                cur_h = mtp_step_hidden(embed_gguf->gather(one), cur_h);
                auto [nt, np] = mtp_head_arg(cur_h, wp);
                if (wp) mx::eval(nt, np, cur_h);
                else mx::eval(nt, cur_h);
                out.push_back(nt.item<uint32_t>());
                if (wp) probs->push_back(np.item<float>());
            }
            caches[size_t(ml)].kv_len = saved_kv;
            caches[size_t(ml)].qsa_blocks = saved_qb;
            qsa_keyed[size_t(ml)] = saved_qk;
            mtp_h = cur_h;
            return out;
        }
        std::vector<mx::array> tok_nodes, prob_nodes;
        tok_nodes.reserve(size_t(count));
        tok_nodes.push_back(cur_tok);
        if (wp) { prob_nodes.reserve(size_t(count)); prob_nodes.push_back(cur_p); }
        for (int i = 1; i < count; ++i) {
            cur_h = mtp_step_hidden(gather_matrix_rows(*embed_mlx, cur_tok), cur_h);
            auto [nt, np] = mtp_head_arg(cur_h, wp);
            cur_tok = std::move(nt);
            tok_nodes.push_back(cur_tok);
            if (wp) prob_nodes.push_back(std::move(np));
        }
        caches[size_t(ml)].kv_len = saved_kv;
        caches[size_t(ml)].qsa_blocks = saved_qb;
        qsa_keyed[size_t(ml)] = saved_qk;
        mtp_h = cur_h;
        auto all_toks = tok_nodes.size() == 1 ? tok_nodes[0] : mx::concatenate(tok_nodes, 0);
        if (wp) {
            auto all_probs = prob_nodes.size() == 1 ? prob_nodes[0] : mx::concatenate(prob_nodes, 0);
            mx::eval(all_toks, all_probs);
            const float* pp = all_probs.data<float>();
            probs->assign(pp, pp + count);
        } else {
            mx::eval(all_toks);
        }
        const uint32_t* p = all_toks.data<uint32_t>();
        return std::vector<uint32_t>(p, p + count);
    }

    std::vector<uint32_t> mtp_drafts(uint32_t d1, int count) {
        if (count <= 0) return {};
        if (count == 1 || !mtp || !mtp_h) return {d1};
        if (embed_gguf) {
            const int ml = layers;
            const int saved_kv = caches[size_t(ml)].kv_len;
            const int saved_qb = caches[size_t(ml)].qsa_blocks;
            const int saved_qk = qsa_keyed[size_t(ml)];
            std::vector<uint32_t> out{d1};
            mx::array cur_h = *mtp_h;
            for (int i = 1; i < count; ++i) {
                std::vector<uint32_t> one{out.back()};
                cur_h = mtp_step_hidden(embed_gguf->gather(one), cur_h);
                auto [nt, _] = mtp_head_arg(cur_h, false);
                mx::eval(nt, cur_h);
                out.push_back(nt.item<uint32_t>());
            }
            caches[size_t(ml)].kv_len = saved_kv;
            caches[size_t(ml)].qsa_blocks = saved_qb;
            qsa_keyed[size_t(ml)] = saved_qk;
            mtp_h = cur_h;
            return out;
        }
        const int ml = layers;
        const int saved_kv = caches[size_t(ml)].kv_len;
        const int saved_qb = caches[size_t(ml)].qsa_blocks;
        const int saved_qk = qsa_keyed[size_t(ml)];
        mx::array cur_h = *mtp_h;
        mx::array cur_tok = mx::array(&d1, {1}, mx::uint32);
        std::vector<mx::array> tok_nodes;
        tok_nodes.reserve(size_t(count - 1));
        for (int i = 1; i < count; ++i) {
            cur_h = mtp_step_hidden(gather_matrix_rows(*embed_mlx, cur_tok), cur_h);
            auto [nt, _] = mtp_head_arg(cur_h, false);
            cur_tok = std::move(nt);
            tok_nodes.push_back(cur_tok);
        }
        caches[size_t(ml)].kv_len = saved_kv;
        caches[size_t(ml)].qsa_blocks = saved_qb;
        qsa_keyed[size_t(ml)] = saved_qk;
        mtp_h = cur_h;
        auto all_toks = tok_nodes.size() == 1 ? tok_nodes[0] : mx::concatenate(tok_nodes, 0);
        mx::eval(all_toks);
        std::vector<uint32_t> out;
        out.reserve(size_t(count));
        out.push_back(d1);
        const uint32_t* p = all_toks.data<uint32_t>();
        out.insert(out.end(), p, p + (count - 1));
        return out;
    }

    void eval_model_arrays() const {
        std::vector<mx::array> all;
        auto push_nax = [&](const std::optional<NaxAffine>& na) {
            if (!na) return;
            all.push_back(na->words); all.push_back(na->high); all.push_back(na->scales); all.push_back(na->biases);
        };
        auto push_mat = [&](const Qwen4Matrix& m) {
            all.push_back(m.weight);
            if (m.scales) all.push_back(*m.scales);
            if (m.biases) all.push_back(*m.biases);
            push_nax(m.nax);
            if (m.gguf) {
                std::visit([&](const auto& v) {
                    using T = std::decay_t<decltype(v)>;
                    if constexpr (std::is_same_v<T, mx::array>) all.push_back(v);
                    else if constexpr (std::is_same_v<T, Tq3Weights>) { all.push_back(v.planes); all.push_back(v.scales); }
                    else if constexpr (std::is_same_v<T, Tq4Weights>) { all.push_back(v.codes); all.push_back(v.scales); }
                    else if constexpr (std::is_same_v<T, AffineWeights>) { all.push_back(v.blocks); all.push_back(v.scales); all.push_back(v.biases); }
                    else all.push_back(v.blocks);
                }, *m.gguf);
            }
        };
        auto push_opt_mat = [&](const std::optional<Qwen4Matrix>& m) { if (m) push_mat(*m); };
        auto push_bank = [&](const Qwen4ExpertBank& b) {
            all.push_back(b.weight);
            if (b.scales) all.push_back(*b.scales);
            if (b.biases) all.push_back(*b.biases);
            if (b.nax_words) all.push_back(*b.nax_words);
            if (b.nax_scales) all.push_back(*b.nax_scales);
            if (b.nax_biases) all.push_back(*b.nax_biases);
        };
        push_opt_mat(embed_mlx); push_mat(lm_head); push_mat(out_hc_down); push_mat(out_hc_up); all.push_back(out_hc_norm);
        if (mtp) {
            push_mat(mtp->eh_proj); push_mat(mtp->hc_head_down); push_mat(mtp->hc_head_up);
            all.push_back(mtp->enorm); all.push_back(mtp->hnorm); all.push_back(mtp->hc_head_norm);
        }
        if (ple) {
            push_opt_mat(ple->table_mlx); push_mat(ple->key_proj); push_mat(ple->value_proj);
            all.push_back(ple->norm_key); all.push_back(ple->norm_query); all.push_back(ple->norm_conv); all.push_back(ple->conv1d);
        }
        for (const auto& l : lw) {
            all.push_back(l.hc_attn_norm); all.push_back(l.hc_ffn_norm);
            push_mat(l.hc_attn_down); push_mat(l.hc_attn_up); push_mat(l.hc_attn_inject);
            push_mat(l.hc_ffn_down); push_mat(l.hc_ffn_up); push_mat(l.hc_ffn_inject);
            push_opt_mat(l.hc_attn_di); push_opt_mat(l.hc_ffn_di);
            push_opt_mat(l.attn_q); push_opt_mat(l.attn_k); push_opt_mat(l.attn_v); push_opt_mat(l.attn_o); push_opt_mat(l.attn_qkv_packed);
            if (l.attn_q_norm) all.push_back(*l.attn_q_norm);
            if (l.attn_k_norm) all.push_back(*l.attn_k_norm);
            if (l.qsa) { all.push_back(l.qsa->w); all.push_back(l.qsa->q_norm); all.push_back(l.qsa->k_norm); all.push_back(l.qsa->block_norm); }
            push_opt_mat(l.gdn_qkv); push_opt_mat(l.gdn_z); push_opt_mat(l.gdn_a); push_opt_mat(l.gdn_b);
            push_opt_mat(l.gdn_out); push_opt_mat(l.gdn_qkvz_packed); push_opt_mat(l.gdn_ab_packed);
            if (l.gdn_conv1d) all.push_back(*l.gdn_conv1d);
            if (l.gdn_a_neg) all.push_back(*l.gdn_a_neg);
            if (l.gdn_dt_bias) all.push_back(*l.gdn_dt_bias);
            if (l.gdn_norm) all.push_back(*l.gdn_norm);
            if (l.gdn_ab_fp32) all.push_back(*l.gdn_ab_fp32);
            push_mat(l.router); push_mat(l.shared_gate_inp); push_mat(l.shared_gate); push_mat(l.shared_up); push_mat(l.shared_down);
            push_opt_mat(l.router_sh_packed); push_opt_mat(l.shared_gu_packed);
            push_nax(l.router_sh_nax); push_nax(l.gdn_ab_nax);
            push_bank(l.exps_gate); push_bank(l.exps_up); push_bank(l.exps_down);
        }
        if (!all.empty()) mx::eval(all);
        mx::synchronize();
    }

    size_t qsa_row_bytes() const {
        size_t cnt = 0;
        for (const auto& l : lw) if (l.qsa) ++cnt;
        return cnt * (kQsaDim * 2 + kQsaDim * 2 / kQsaBlock);
    }
};

struct Qwen4::Snapshot::State {
    const void* owner = nullptr;
    uint64_t epoch = 0, revision = 0;
    int pos = 0;
    std::vector<Cache> caches;
    std::vector<int32_t> ple_tokens;
    std::optional<mx::array> last_hidden, mtp_h;
};

struct Qwen4::Verification::State {
    const void* owner = nullptr;
    uint64_t epoch = 0, revision = 0;
    int start = 0, count = 0;
    std::vector<Cache> before, after;
    std::vector<PrefixTape> tapes;
    std::vector<int32_t> ple_before, ple_after;
    std::vector<int32_t> parents;
    std::optional<mx::array> hidden, dflash_feats;
};

Qwen4::Qwen4(const std::string& path, int context) : impl_(std::make_unique<Impl>(path, context)) {}
Qwen4::~Qwen4() = default;

mlx::core::array Qwen4::forward(std::span<const uint32_t> tokens, bool all_logits) {
    return impl_->forward(tokens, all_logits);
}

void Qwen4::reset() {
    impl_->epoch = ++impl_->epochs;
    ++impl_->revision;
    impl_->pos = 0;
    impl_->last_hidden.reset();
    impl_->mtp_h.reset();
    impl_->dflash_feats.reset();
    for (auto& c : impl_->caches) c = Cache{};
    for (auto& t : impl_->tapes) t = PrefixTape{};
    std::fill(impl_->qsa_keyed.begin(), impl_->qsa_keyed.end(), 0);
    if (impl_->ple_hist) impl_->ple_hist->reset();
}

void Qwen4::release_kv() {
    if (impl_->pos != 0) throw std::invalid_argument("qwen4 MLX: release_kv requires reset");
    for (auto* kv : {&impl_->kv_keys, &impl_->kv_values, &impl_->kv_kscale, &impl_->kv_vscale, &impl_->kv_index, &impl_->kv_blocks})
        for (auto& a : *kv) a.reset();
}

void Qwen4::reserve_kv(int rows) { impl_->kv_reserve = std::max(0, rows); }
void Qwen4::prefetch_next(std::span<const uint32_t> t) { if (impl_->ple) impl_->ple->prefetch.next.assign(t.begin(), t.end()); }
void Qwen4::prefetch_ple_tree(std::span<const uint32_t> tokens, std::span<const int32_t> parents) {
    if (!impl_->ple || !impl_->ple->table_host || !impl_->ple_hist || tokens.empty() || tokens.size() != parents.size()) return;
    impl_->ple->prefetch.launch(*impl_->ple->table_host, ple_peek_tree(impl_->ple->hash, impl_->ple_hist->tokens(), tokens, parents));
}

void Qwen4::kv_format(KvTier tier) {
    if (tier != KvTier::Bf16 && !(tier == KvTier::Int8 && impl_->hd == 256))
        throw std::invalid_argument("qwen4 MLX: supports BF16 or Int8 KV");
    impl_->kv_tier = tier;
}
KvTier Qwen4::kv_format() const { return impl_->kv_tier; }

KvBudget Qwen4::kv_budget(int prefill_chunk) const {
    KvBudget b;
    size_t held = 0;
    for (const auto* kv : {&impl_->kv_keys, &impl_->kv_values, &impl_->kv_kscale, &impl_->kv_vscale, &impl_->kv_index, &impl_->kv_blocks})
        for (const auto& a : *kv) if (a) held += a->nbytes();
    const size_t active = mx::get_active_memory();
    b.in_use = active > held ? active - held : 0;
    b.working_set = usable_working_set(std::get<size_t>(mx::device_info(mx::Device::gpu).at("max_recommended_working_set_size")),
                                       active, q4_system_available_memory());
    b.transient = (size_t(4096) << 20) + size_t(prefill_chunk) * size_t(impl_->hidden) * 40;
    return b;
}

KvTier Qwen4::choose_kv_format(int rows, int prefill_chunk, size_t other_row_bytes) const {
    KvBudget b = kv_budget(prefill_chunk);
    b.in_use += size_t(rows) * (other_row_bytes + impl_->qsa_row_bytes());
    return choose_kv_tier(rows, attention_layers(), impl_->kvheads, impl_->hd, b);
}

KvPlan Qwen4::plan_kv_format(int prompt_rows, int answer_rows, int prefill_chunk, size_t far_row_bytes) const {
    const size_t lean = (size_t(512) << 20) + size_t(prefill_chunk) * size_t(impl_->hidden) * 40;
    return plan_qwen4_kv(prompt_rows, answer_rows, attention_layers(), impl_->kvheads, impl_->hd,
                         kv_budget(prefill_chunk), far_row_bytes + impl_->qsa_row_bytes(), lean,
                         impl_->exact, m5_matrix_unit(), false);
}

bool Qwen4::exact() const { return impl_->exact; }
void Qwen4::set_exact(bool on) { impl_->exact = on; }
void Qwen4::qsa_from(int keys) { impl_->qsa_min = keys >= 0 ? keys : kQwen4QsaFrom; }
bool Qwen4::index_ready(int position) const {
    for (size_t l = 0; l < impl_->lw.size(); ++l)
        if (impl_->lw[l].qsa && impl_->qsa_min != 0 && impl_->qsa_keyed[l] < position) return false;
    return true;
}

Qwen4::Snapshot Qwen4::checkpoint() const {
    const_cast<Impl*>(impl_.get())->materialize_pending_gdn();
    std::vector<int32_t> pt = impl_->ple_hist ? impl_->ple_hist->tokens() : std::vector<int32_t>{};
    Snapshot s;
    s.state_ = std::make_shared<Snapshot::State>(Snapshot::State{
        impl_.get(), impl_->epoch, impl_->revision, impl_->pos, impl_->caches, std::move(pt),
        impl_->last_hidden, impl_->mtp_h});
    return s;
}

Qwen4::Snapshot Qwen4::checkpoint_state() const {
    settle();
    return checkpoint();
}

Qwen4::Snapshot Qwen4::turn_point() const {
    auto s = checkpoint_state();
    auto kept = *s.state_;
    kept.last_hidden.reset();
    kept.mtp_h.reset();
    s.state_ = std::make_shared<Snapshot::State>(std::move(kept));
    return s;
}

Qwen4::Parked Qwen4::park() {
    settle();
    Parked p;
    for (auto* kv : {&impl_->kv_keys, &impl_->kv_values, &impl_->kv_kscale, &impl_->kv_vscale, &impl_->kv_index, &impl_->kv_blocks}) {
        const size_t n = kv->size();
        p.buffers.push_back(std::exchange(*kv, {}));
        kv->resize(n);
    }
    p.index_keys = impl_->qsa_keyed; p.epoch = impl_->epoch; p.tier = impl_->kv_tier;
    reset();
    return p;
}

void Qwen4::unpark(Parked p) {
    if (p.buffers.size() != 6) throw std::invalid_argument("qwen4 MLX: no parked rows");
    reset();
    size_t i = 0;
    for (auto* kv : {&impl_->kv_keys, &impl_->kv_values, &impl_->kv_kscale, &impl_->kv_vscale, &impl_->kv_index, &impl_->kv_blocks})
        *kv = std::move(p.buffers[i++]);
    impl_->qsa_keyed = std::move(p.index_keys); impl_->epoch = p.epoch; impl_->kv_tier = p.tier;
}

void Qwen4::settle() const {
    const_cast<Impl*>(impl_.get())->materialize_pending_gdn();
    std::vector<mx::array> all;
    for (const auto& c : impl_->caches) {
        if (c.conv) all.push_back(*c.conv);
        if (c.state) all.push_back(*c.state);
        if (c.ple_conv) all.push_back(*c.ple_conv);
    }
    for (const auto* kv : {&impl_->kv_keys, &impl_->kv_values, &impl_->kv_index, &impl_->kv_blocks})
        for (const auto& a : *kv) if (a) all.push_back(*a);
    if (!all.empty()) mx::eval(all);
    mx::synchronize();
}

void Qwen4::restore(const Snapshot& snapshot) {
    if (!snapshot.state_ || snapshot.state_->owner != impl_.get() || snapshot.state_->epoch != impl_->epoch)
        throw std::invalid_argument("qwen4 MLX: invalid snapshot");
    impl_->pos = snapshot.state_->pos;
    impl_->caches = snapshot.state_->caches;
    impl_->last_hidden = snapshot.state_->last_hidden;
    impl_->mtp_h = snapshot.state_->mtp_h;
    if (impl_->ple_hist) impl_->ple_hist->assign(snapshot.state_->ple_tokens);
    ++impl_->revision;
}

mx::array Qwen4::verify(std::span<const uint32_t> tokens, Verification& batch) {
    if (tokens.empty() || tokens.size() > 32) throw std::invalid_argument("qwen4 MLX: verify takes 1..32 tokens");
    batch.state_.reset();
    std::vector<int32_t> pt_before = impl_->ple_hist ? impl_->ple_hist->tokens() : std::vector<int32_t>{};
    Snapshot before;
    before.state_ = std::make_shared<Snapshot::State>(Snapshot::State{
        impl_.get(), impl_->epoch, impl_->revision, impl_->pos, impl_->caches, std::move(pt_before),
        impl_->last_hidden, impl_->mtp_h});
    impl_->capture_prefix = true;
    for (auto& t : impl_->tapes) t = PrefixTape{};
    try {
        auto logits = impl_->forward(tokens, true);
        auto before_caches = before.state_->caches;
        for (int l = 0; l < impl_->layers; ++l) {
            if (!impl_->lw[size_t(l)].full_attn && before_caches[size_t(l)].pending && impl_->tapes[size_t(l)].state_before) {
                before_caches[size_t(l)].conv = impl_->tapes[size_t(l)].conv_prev;
                before_caches[size_t(l)].state = impl_->tapes[size_t(l)].state_before;
                before_caches[size_t(l)].pending.reset();
            }
        }
        std::vector<int32_t> pa = impl_->ple_hist ? impl_->ple_hist->tokens() : std::vector<int32_t>{};
        batch.state_ = std::make_shared<Verification::State>(Verification::State{
            impl_.get(), impl_->epoch, impl_->revision, before.state_->pos, int(tokens.size()),
            std::move(before_caches), impl_->caches, impl_->tapes, before.state_->ple_tokens, std::move(pa),
            impl_->tree ? impl_->tree->host_parents : std::vector<int32_t>{}, impl_->last_hidden, impl_->dflash_feats});
        impl_->capture_prefix = false;
        for (auto& t : impl_->tapes) t = PrefixTape{};
        return logits;
    } catch (...) {
        impl_->capture_prefix = false;
        for (auto& t : impl_->tapes) t = PrefixTape{};
        restore(before);
        throw;
    }
}

mx::array Qwen4::verify_device(const mx::array& ids, Verification& batch) {
    if (ids.ndim() != 1 || ids.dtype() != mx::uint32 || ids.shape(0)<1 || ids.shape(0)>32)
        throw std::invalid_argument("qwen4 MLX: device verify needs uint32 ids [1..32]");
    const std::vector<uint32_t> placeholder(size_t(ids.shape(0)), 0u);
    impl_->device_ids = ids;
    try {
        auto out = verify(placeholder, batch);
        impl_->device_ids.reset();
        return out;
    } catch (...) { impl_->device_ids.reset(); throw; }
}

mx::array Qwen4::verify_tree_device(const mx::array& ids, const std::vector<int32_t>& parents, Verification& batch,
                                    const std::vector<uint32_t>* host_ids) {
    const int n = ids.ndim() == 1 ? ids.shape(0) : 0;
    if (n < 1 || n > 32 || int(parents.size()) != n || parents[0] != -1)
        throw std::invalid_argument("qwen4 MLX: tree verify needs 1..32 rows with root -1");
    std::vector<int32_t> depth(size_t(n), 0);
    std::vector<uint8_t> visible(size_t(n) * size_t(n), 0);
    for (int t = 0; t < n; ++t) {
        if (t > 0 && (parents[size_t(t)] < 0 || parents[size_t(t)] >= t))
            throw std::invalid_argument("qwen4 MLX: tree parent must precede row");
        depth[size_t(t)] = t ? depth[size_t(parents[size_t(t)])] + 1 : 0;
        for (int a = t; a >= 0; a = a ? parents[size_t(a)] : -1) visible[size_t(t) * n + a] = 1;
    }
    impl_->tree = Impl::TreeRows{mx::array(parents.data(), {n}, mx::int32),
                                 mx::array(depth.data(), {n}, mx::int32),
                                 mx::astype(mx::array(visible.data(), {n, n}, mx::uint8), mx::bool_),
                                 parents};
    try {
        if (host_ids && int(host_ids->size()) == n) {
            impl_->device_ids = ids; impl_->device_ids_have_host = true;
            auto out = verify(*host_ids, batch);
            impl_->device_ids.reset(); impl_->device_ids_have_host = false; impl_->tree.reset(); return out;
        }
        auto out = verify_device(ids, batch); impl_->tree.reset(); return out;
    } catch (...) { impl_->device_ids.reset(); impl_->device_ids_have_host = false; impl_->tree.reset(); throw; }
}

mx::array Qwen4::verify_tree_device(const mx::array& ids, const mx::array& parents, const mx::array& depth,
                                    const mx::array& visible, Verification& batch) {
    const int n = ids.ndim() == 1 ? ids.shape(0) : 0;
    if (n < 1 || n > 32 || parents.shape() != mx::Shape{n} || depth.shape() != mx::Shape{n} ||
        visible.shape() != mx::Shape{n, n})
        throw std::invalid_argument("qwen4 MLX: invalid device tree tensor shapes");
    impl_->tree = Impl::TreeRows{tqllm::mlx_backend::contig_rc(parents), depth, visible, {}};
    try { auto out = verify_device(ids, batch); impl_->tree.reset(); return out; }
    catch (...) { impl_->tree.reset(); throw; }
}

void Qwen4::accept_prefix(const Verification& batch, size_t count) {
    const auto* s = batch.state_.get();
    if (!s || s->owner != impl_.get() || s->epoch != impl_->epoch || s->revision != impl_->revision ||
        count > size_t(s->count) || impl_->pos != s->start + s->count)
        throw std::invalid_argument("qwen4 MLX: stale verification or invalid accept count");
    auto caches = count ? s->after : s->before;
    bool need_replay = count < size_t(s->count);
    if (!need_replay && count) {
        for (int l = 0; l < impl_->layers; ++l) {
            if (!impl_->lw[size_t(l)].full_attn && caches[size_t(l)].state && caches[size_t(l)].state->ndim() == 1) {
                need_replay = true;
                break;
            }
        }
    }
    if (count && need_replay) {
        std::vector<int32_t> pref(count);
        for (size_t i = 0; i < count; ++i) pref[i] = int32_t(i);
        const int ple_l = impl_->ple ? impl_->ple->layer : -1;
        const int ple_h = impl_->ple ? (impl_->ple->kernel - 1) * impl_->ple->hash.ngram : 0;
        const bool deferred = impl_->can_defer_gdn() && q4d_try_defer_gdn_accept(
            impl_->lw, s->before, s->tapes, caches, impl_->kv_keys, impl_->kv_values, impl_->kv_index,
            pref, s->start, impl_->conv - 1, impl_->kh, impl_->vh, ple_l, ple_h, false);
        if (!deferred && !q4d_accept_step(impl_->lw, s->before, s->tapes, caches, impl_->kv_keys, impl_->kv_values, impl_->kv_index,
                                          pref, s->start, impl_->conv - 1, impl_->kh, impl_->vh, ple_l, ple_h, false, false)) {
            q4d_accept_mlx_fallback(impl_->lw, s->before, s->tapes, caches, impl_->kv_keys, impl_->kv_values, impl_->kv_index,
                                    pref, s->start, s->count, impl_->conv - 1, ple_l, ple_h, false);
        }
    }
    if (impl_->mtp && size_t(impl_->layers) < caches.size()) caches[size_t(impl_->layers)] = impl_->caches[size_t(impl_->layers)];
    impl_->caches = std::move(caches);
    impl_->pos = s->start + int(count);
    if (impl_->ple_hist) {
        std::vector<int32_t> kept = s->ple_before;
        for (size_t i = 0; i < count; ++i) kept.push_back(s->ple_after[s->ple_before.size() + i]);
        impl_->ple_hist->assign(std::move(kept));
    }
    ++impl_->revision;
}

void Qwen4::accept_path(const Verification& batch, const std::vector<int32_t>& rows, const std::vector<int32_t>* tree_parents) {
    const auto* s = batch.state_.get();
    const int count = int(rows.size());
    if (!s || s->owner != impl_.get() || s->epoch != impl_->epoch || s->revision != impl_->revision ||
        count < 1 || count > s->count || impl_->pos != s->start + s->count || rows[0] != 0)
        throw std::invalid_argument("qwen4 MLX: stale verification or invalid path");
    const auto& parents = s->parents.empty() && tree_parents ? *tree_parents : s->parents;
    bool chain = true;
    for (int i = 1; i < count; ++i) {
        const int parent = parents.empty() ? rows[i] - 1 : parents[size_t(rows[i])];
        if (rows[i] <= 0 || rows[i] >= s->count || parent != rows[i - 1])
            throw std::invalid_argument("qwen4 MLX: invalid tree path");
        chain = chain && rows[i] == i;
    }
    if (chain) { accept_prefix(batch, size_t(count)); return; }
    auto caches = s->after;
    const int ple_l = impl_->ple ? impl_->ple->layer : -1;
    const int ple_h = impl_->ple ? (impl_->ple->kernel - 1) * impl_->ple->hash.ngram : 0;
    const bool deferred = impl_->can_defer_gdn() && q4d_try_defer_gdn_accept(
        impl_->lw, s->before, s->tapes, caches, impl_->kv_keys, impl_->kv_values, impl_->kv_index,
        rows, s->start, impl_->conv - 1, impl_->kh, impl_->vh, ple_l, ple_h, true);
    if (!deferred && !q4d_accept_step(impl_->lw, s->before, s->tapes, caches, impl_->kv_keys, impl_->kv_values, impl_->kv_index,
                                      rows, s->start, impl_->conv - 1, impl_->kh, impl_->vh, ple_l, ple_h, true, false)) {
        q4d_accept_mlx_fallback(impl_->lw, s->before, s->tapes, caches, impl_->kv_keys, impl_->kv_values, impl_->kv_index,
                                rows, s->start, s->count, impl_->conv - 1, ple_l, ple_h, true);
    }
    if (impl_->mtp && size_t(impl_->layers) < caches.size()) caches[size_t(impl_->layers)] = impl_->caches[size_t(impl_->layers)];
    impl_->caches = std::move(caches);
    impl_->pos = s->start + count;
    if (impl_->ple_hist) {
        std::vector<int32_t> kept = s->ple_before;
        for (int r : rows) kept.push_back(s->ple_after[s->ple_before.size() + size_t(r)]);
        impl_->ple_hist->assign(std::move(kept));
    }
    ++impl_->revision;
}
mx::array Qwen4::embed_tokens(std::span<const uint32_t> tokens) const {
    std::vector<uint32_t> ht(tokens.begin(), tokens.end());
    return impl_->embed_ids(mx::array(tokens.data(), {int(tokens.size())}, mx::uint32), ht);
}
mx::array Qwen4::embed_device(const mx::array& ids) const {
    if (impl_->embed_gguf) {
        mx::eval(ids);
        std::vector<uint32_t> ht(size_t(ids.size()));
        for (size_t i = 0; i < ht.size(); ++i) ht[i] = ids.data<uint32_t>()[i];
        return impl_->embed_gguf->gather(ht);
    }
    return impl_->gather_matrix_rows(*impl_->embed_mlx, ids);
}
int Qwen4::attention_layers() const { int cnt = 0; for (const auto& l : impl_->lw) if (l.full_attn) ++cnt; return cnt; }
int Qwen4::kv_heads() const { return impl_->kvheads; }
int Qwen4::q_heads() const { return impl_->heads; }
int Qwen4::head_dim() const { return impl_->hd; }
int Qwen4::context() const { return impl_->context; }
int Qwen4::hidden_size() const { return impl_->hidden; }
int Qwen4::layer_count() const { return impl_->layers; }
int Qwen4::position() const { return impl_->pos; }
int Qwen4::vocabulary() const { return impl_->vocab; }
uint32_t Qwen4::eos_token_id() const { return impl_->eos_id; }
std::string Qwen4::architecture() const { return "qwen4exp"; }
bool Qwen4::has_mtp() const { return impl_->mtp.has_value(); }
void Qwen4::load_mtp(const std::string& path) { impl_->load_mtp(path); }
void Qwen4::load_draft_vocab(const std::string& path) { impl_->load_draft_vocab(path); }
void Qwen4::load_draft_vocab_prefix(int count) { impl_->load_draft_vocab_prefix(count); }
bool Qwen4::has_draft_vocab() const { return impl_->draft_lm_head.has_value(); }
int Qwen4::draft_vocab_size() const { return impl_->draft_vocab_count > 0 ? impl_->draft_vocab_count : impl_->vocab; }
mx::array Qwen4::last_hidden() const { if (!impl_->last_hidden) throw std::runtime_error("qwen4 MLX: no saved hidden states"); return *impl_->last_hidden; }
mx::array Qwen4::verify_hidden(const Verification& batch, size_t count) const {
    const auto* s = batch.state_.get();
    if (!s || !s->hidden || count == 0 || count > size_t(s->count)) throw std::invalid_argument("qwen4 MLX: invalid verify_hidden count");
    return tail_slice(*s->hidden, 0, 0, int(count));
}
void Qwen4::set_dflash_layers(std::vector<int> layers) {
    for (int l : layers) if (l < 0 || l >= impl_->layers) throw std::invalid_argument("qwen4 MLX: dflash layer out of range");
    impl_->dflash_layers = std::move(layers);
}
void Qwen4::set_dflash_capture(bool on) { impl_->dflash_capture = on; }
bool Qwen4::dflash_active() const { return !impl_->dflash_layers.empty(); }
mx::array Qwen4::dflash_features() const { if (!impl_->dflash_feats) throw std::runtime_error("qwen4 MLX: no saved dflash features"); return *impl_->dflash_feats; }
mx::array Qwen4::verify_features(const Verification& batch, size_t count) const {
    const auto* s = batch.state_.get();
    if (!s || !s->dflash_feats || count == 0 || count > size_t(s->count)) throw std::invalid_argument("qwen4 MLX: invalid verify_features count");
    return tail_slice(*s->dflash_feats, 0, 0, int(count));
}
mx::array Qwen4::verify_features(const Verification& batch, const std::vector<int32_t>& rows) const {
    const auto* s = batch.state_.get();
    if (!s || !s->dflash_feats || rows.empty() || rows.size() > size_t(s->count)) throw std::invalid_argument("qwen4 MLX: invalid verify_features rows");
    return mx::take(*s->dflash_feats, mx::array(rows.data(), {int(rows.size())}, mx::int32), 0);
}
void Qwen4::defer_eval(bool on) { impl_->no_eval = on; }
mx::array Qwen4::lm_head_matmul(const mx::array& x) const { return qwen4_linear_bf16(impl_->lm_head, x); }
mx::array Qwen4::draft_lm_head_matmul(const mx::array& x) const { return qwen4_linear_bf16(impl_->draft_lm_head ? *impl_->draft_lm_head : impl_->lm_head, x); }
const NaxAffine* Qwen4::draft_lm_head_nax() const {
    const auto& m = impl_->draft_lm_head ? *impl_->draft_lm_head : impl_->lm_head;
    return (m.nax && !m.nax->q6 && !m.nax->tq4 && m.nax->bits == 4) ? &*m.nax : nullptr;
}
const mx::array* Qwen4::draft_vocab_ids() const { return impl_->draft_vocab_ids ? &*impl_->draft_vocab_ids : nullptr; }
void Qwen4::warm_up(int verify_rows, int prefill_rows) {
    if (impl_->lm_head.nax && !impl_->lm_head.nax->q6 && impl_->lm_head.weight.size() > 1) {
        impl_->lm_head.weight = mx::array(0.0f);
        impl_->lm_head.scales.reset();
        impl_->lm_head.biases.reset();
        impl_->lm_head.gguf.reset();
    }
    const bool prev_eval = impl_->no_eval;
    const bool prev_cap = impl_->dflash_capture;
    impl_->no_eval = false;
    impl_->dflash_capture = false;
    reset();
    reserve_kv(std::min(impl_->context, std::max(verify_rows + 8, std::max(prefill_rows, 2048) + 256 + 8)));
    {
        const uint32_t tok = 1;
        auto l1 = impl_->forward({&tok, 1}, false);
        mx::eval(l1);
    }
    if (verify_rows > 1) { qwen4_warm_steps(*this, 16); mx::clear_cache(); }
    std::vector<int> warm_rows{68, 1024};  // short tail + >=1024/2048 fused SDPA / HC-epilogue / qsa_rows prefill pipelines
    if (impl_->context >= 2048) warm_rows.push_back(2048);
    if (prefill_rows > 2048 && impl_->context >= prefill_rows) warm_rows.push_back(prefill_rows);
    for (int pwn : warm_rows) {
        reset();
        impl_->dflash_capture = !impl_->dflash_layers.empty();
        mx::eval(impl_->forward(std::vector<uint32_t>(size_t(pwn), 1u), false));
        if (pwn == 2048 && impl_->qsa_min > 0 && impl_->context >= 2048 + 256)
            mx::eval(impl_->forward(std::vector<uint32_t>(256u, 1u), false));
        if (verify_rows > 1 && pwn >= 4096) qwen4_warm_steps(*this, 16);  // decode rows attend sparsely from 4096 keys
        mx::clear_cache();
    }
    impl_->dflash_capture = false;
    if (impl_->draft_lm_head) mx::eval(draft_lm_head_matmul(mx::zeros({std::max(1, verify_rows - 1), impl_->hidden}, mx::bfloat16)));
    warm_prefill_attention_rows(impl_->heads, impl_->kvheads, impl_->hd);
    if (impl_->qsa_min > 0 && impl_->hd == 256) {
        auto kv = mx::zeros({1, impl_->kvheads, 3072, 256}, mx::bfloat16);
        for (int qn : {6, 8}) {
            auto qd = mx::zeros({1, impl_->heads, qn, 256}, mx::float32);
            QsaRows qrd{mx::zeros({qn, kQsaHeads, kQsaDim}, mx::float32), mx::zeros({3072 / kQsaBlock, kQsaDim}, mx::float16), 1024};
            mx::eval(decode_attention_exact(qd, kv, kv, 1.0f / std::sqrt(256.0f), 3072, nullptr, &qrd));
        }
    }
    reset(); release_kv(); reserve_kv(0);
    impl_->no_eval = prev_eval; impl_->dflash_capture = prev_cap;
    mx::synchronize();
}
void Qwen4::mtp_prefill(std::span<const uint32_t> tokens, const mx::array& h_rows) { impl_->mtp_prefill(tokens, h_rows); }
uint32_t Qwen4::mtp_advance(std::span<const uint32_t> tokens, const mx::array& h_rows) { return impl_->mtp_advance(tokens, h_rows); }
std::vector<uint32_t> Qwen4::mtp_drafts(uint32_t d1, int count) { return impl_->mtp_drafts(d1, count); }
std::vector<uint32_t> Qwen4::mtp_advance_drafts(std::span<const uint32_t> tokens, const mx::array& h_rows, int count, std::vector<float>* probs) { return impl_->mtp_advance_drafts(tokens, h_rows, count, probs); }
void Qwen4::profile(bool enabled) { impl_->profiling = enabled; }
void Qwen4::profile_stages(bool enabled) { impl_->stage_profiling = enabled; }
void Qwen4::set_stage_tap(std::function<void(int, const char*, const mx::array&)> tap) { impl_->stage_tap = std::move(tap); }
const std::map<std::string, double>& Qwen4::stage_timings() const { return impl_->stages; }
std::pair<double, double> Qwen4::timings() const { return impl_->times; }
}  // namespace tqllm::mlx_backend
