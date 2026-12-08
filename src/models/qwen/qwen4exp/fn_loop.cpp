#include "fn_loop.hpp"

#include "nlohmann/json.hpp"
#include "safetensors.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>

namespace tqllm::flashnext {
namespace {

float half_to_f32(uint16_t h) {
    const uint32_t s = uint32_t(h & 0x8000u) << 16, e = (h >> 10) & 31u, m = h & 1023u;
    float v;
    if (e == 0) v = std::ldexp(float(m), -24);
    else if (e == 31) v = m ? NAN : INFINITY;
    else v = std::ldexp(float(m | 1024u), int(e) - 25);
    uint32_t u;
    std::memcpy(&u, &v, 4);
    u |= s;
    std::memcpy(&v, &u, 4);
    return v;
}

float bf16_to_f32(uint16_t v) {
    uint32_t u = uint32_t(v) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

std::vector<float> read_tensor_f32(const tqllm::SafeTensor & st) {
    const auto raw = tqllm::safetensors_read(st);
    size_t n = 1;
    for (uint64_t d : st.shape) n *= size_t(d);
    std::vector<float> out(n);
    if (st.dtype == "F32") {
        std::memcpy(out.data(), raw.data(), n * sizeof(float));
    } else if (st.dtype == "BF16") {
        const uint16_t * p = reinterpret_cast<const uint16_t *>(raw.data());
        for (size_t i = 0; i < n; ++i) out[i] = bf16_to_f32(p[i]);
    } else if (st.dtype == "F16") {
        const uint16_t * p = reinterpret_cast<const uint16_t *>(raw.data());
        for (size_t i = 0; i < n; ++i) out[i] = half_to_f32(p[i]);
    } else {
        throw std::runtime_error("loop adapter: unsupported tensor dtype " + st.dtype);
    }
    return out;
}

float max_abs(const std::vector<float> & v) {
    float mx = 0.0f;
    for (float x : v) mx = std::max(mx, std::fabs(x));
    return mx;
}

int clamp_slot(int idx, int cap_size, int max_slot) {
    int cap = cap_size - 1;
    if (max_slot >= 0) cap = std::min(cap, std::max(0, max_slot));
    return std::max(0, std::min(idx, cap));
}

std::pair<std::filesystem::path, std::filesystem::path> resolve_adapter_paths(const std::string & path) {
    namespace fs = std::filesystem;
    fs::path p(path);
    if (fs::is_directory(p)) {
        fs::path st_best, json_best;
        for (const auto & ent : fs::directory_iterator(p)) {
            if (!ent.is_regular_file()) continue;
            if (ent.path().extension() == ".safetensors") {
                if (st_best.empty() || ent.path().filename().string().find("best") != std::string::npos)
                    st_best = ent.path();
            }
        }
        if (st_best.empty()) throw std::runtime_error("loop adapter: no .safetensors found in " + path);
        json_best = st_best;
        json_best.replace_extension(".json");
        if (!fs::exists(json_best)) throw std::runtime_error("loop adapter: missing sidecar " + json_best.string());
        return {st_best, json_best};
    }
    if (!fs::exists(p)) throw std::runtime_error("loop adapter: missing file " + path);
    if (p.extension() == ".json") {
        fs::path st = p;
        st.replace_extension(".safetensors");
        if (!fs::exists(st)) throw std::runtime_error("loop adapter: missing weights " + st.string());
        return {st, p};
    }
    fs::path js = p;
    js.replace_extension(".json");
    if (!fs::exists(js)) throw std::runtime_error("loop adapter: missing sidecar " + js.string());
    return {p, js};
}

std::string map_lora_proj(const std::string & mod) {
    if (mod == "linear_attn.in_proj_qkv") return "attn_qkv.weight";
    if (mod == "linear_attn.in_proj_z") return "attn_gate.weight";
    if (mod == "linear_attn.in_proj_a") return "ssm_alpha.weight";
    if (mod == "linear_attn.in_proj_b") return "ssm_beta.weight";
    if (mod == "linear_attn.out_proj") return "ssm_out.weight";
    if (mod == "self_attn.q_proj") return "attn_q.weight";
    if (mod == "self_attn.k_proj") return "attn_k.weight";
    if (mod == "self_attn.v_proj") return "attn_v.weight";
    if (mod == "self_attn.o_proj") return "attn_output.weight";
    if (mod == "mlp.gate") return "ffn_gate_inp.weight";
    if (mod == "mlp.shared_expert.gate_proj") return "ffn_gate_shexp.weight";
    if (mod == "mlp.shared_expert.up_proj") return "ffn_up_shexp.weight";
    if (mod == "mlp.shared_expert.down_proj") return "ffn_down_shexp.weight";
    return {};
}

}  // namespace

LoopAdapterHost load_loop_adapter_host(const std::string & path, int model_layers, int hidden, int hc,
                                       const std::vector<int> & ple_layers, int pass_override,
                                       float cd_omega_override) {
    const auto [st_path, json_path] = resolve_adapter_paths(path);
    std::ifstream jin(json_path, std::ios::binary);
    const std::string jtext((std::istreambuf_iterator<char>(jin)), std::istreambuf_iterator<char>());
    const tqllm::Json meta = tqllm::Parser(jtext).parse();
    const tqllm::Json * lc = meta.get("loop_config");
    if (!lc || lc->kind != tqllm::Json::Object) lc = &meta;

    auto jstr = [&](const char * k, const std::string & def) {
        const auto * v = lc->get(k);
        return v && v->kind == tqllm::Json::String ? v->str : def;
    };
    auto jint = [&](const char * k, int def) {
        const auto * v = lc->get(k);
        return v && v->kind == tqllm::Json::Number ? int(v->num) : def;
    };
    auto jflt = [&](const char * k, float def) {
        const auto * v = lc->get(k);
        return v && v->kind == tqllm::Json::Number ? float(v->num) : def;
    };
    auto jbool = [&](const char * k, bool def) {
        const auto * v = lc->get(k);
        return v && v->kind == tqllm::Json::Bool ? (v->num != 0) : def;
    };

    LoopAdapterHost out;
    LoopConfig & cfg = out.cfg;
    cfg.mode = jstr("mode", "gated_workspace");
    cfg.core_start = jint("core_start", -1);
    cfg.core_end = jint("core_end", -1);
    cfg.num_passes = pass_override > 0 ? pass_override : jint("num_passes", 3);
    cfg.max_passes = jint("max_passes", 8);
    if (const auto * tmax_lc = lc->get("t_max"); tmax_lc && tmax_lc->kind == tqllm::Json::Number) cfg.t_max = int(tmax_lc->num);
    else if (const auto * tmax_m = meta.get("T_max"); tmax_m && tmax_m->kind == tqllm::Json::Number) cfg.t_max = int(tmax_m->num);
    else cfg.t_max = jint("max_trained_passes", cfg.num_passes);
    cfg.hc_count = jint("hc_count", hc);
    cfg.hidden_size = jint("hidden_size", hidden);
    cfg.entry_rank = jint("entry_rank", 128);
    cfg.mixer_rank = jint("mixer_rank", 128);
    cfg.lora_rank = jint("lora_rank", 16);
    cfg.lora_alpha = jflt("lora_alpha", 32.0f);
    cfg.coda_lora_layers = jint("coda_lora_layers", 8);
    cfg.per_pass_conditioning = jbool("per_pass_conditioning", true);
    cfg.delta_rms_match = jbool("delta_rms_match", true);
    cfg.loop_cd_omega = cd_omega_override >= 0.0f ? cd_omega_override : jflt("loop_cd_omega", 0.0f);
    cfg.loop_cd_ref = jstr("loop_cd_ref", "prev");
    cfg.loop_cd_rms_match = jbool("loop_cd_rms_match", true);
    cfg.loop_cd_per_stream = jstr("loop_cd_rms_mode", "per_stream") == "per_stream";
    cfg.loop_cd_thinking = jbool("loop_cd_thinking", true);

    if (cfg.mode != "gated_workspace" && cfg.mode != "anchor_reset" && cfg.mode != "residual_refine")
        throw std::runtime_error("loop adapter: unsupported mode " + cfg.mode);
    if (cfg.hidden_size != hidden || cfg.hc_count != hc)
        throw std::runtime_error("loop adapter: hidden/hc mismatch (adapter " + std::to_string(cfg.hidden_size) +
                                 "x" + std::to_string(cfg.hc_count) + " vs model " + std::to_string(hidden) + "x" + std::to_string(hc) + ")");
    if (cfg.core_start <= 0 || cfg.core_start >= cfg.core_end || cfg.core_end >= model_layers)
        throw std::runtime_error("loop adapter: invalid core range " + std::to_string(cfg.core_start) + ".." +
                                 std::to_string(cfg.core_end) + " for " + std::to_string(model_layers) + " layers");
    if ((cfg.core_start % 4) != 0 || (cfg.core_end % 4) != 0)
        throw std::runtime_error("loop adapter: core_start/core_end must align to 4-layer GDN+QSA blocks");
    for (int pl : ple_layers) {
        if (pl < 0 || pl >= cfg.core_start)
            throw std::runtime_error("loop adapter: PLE layer " + std::to_string(pl) + " must be inside prelude < core_start");
    }
    if (cfg.num_passes < 1 || cfg.num_passes > cfg.max_passes)
        throw std::runtime_error("loop adapter: num_passes " + std::to_string(cfg.num_passes) + " out of range 1.." + std::to_string(cfg.max_passes));

    const auto idx = safetensors_index_file(st_path);
    auto has_t = [&](const std::string & k) { return idx.find(k) != idx.end(); };
    auto get_t = [&](const std::string & k) -> std::vector<float> {
        const auto it = idx.find(k);
        if (it == idx.end()) throw std::runtime_error("loop adapter: missing tensor " + k);
        return read_tensor_f32(it->second);
    };

    const int width = cfg.width();
    if (cfg.mode == "gated_workspace" && has_t("workspace_entry.entry_a")) {
        auto & we = out.entry;
        we.present = true;
        we.hc_count = cfg.hc_count;
        we.hidden_size = cfg.hidden_size;
        we.rank = int(idx.at("workspace_entry.entry_a").shape[0]);
        we.norm_s_w = get_t("workspace_entry.norm_s.weight");
        we.norm_a_w = get_t("workspace_entry.norm_a.weight");
        we.entry_a = get_t("workspace_entry.entry_a");
        we.entry_b = get_t("workspace_entry.entry_b");
        we.g_state_base = get_t("workspace_entry.g_state_base");
        we.g_mix_base = get_t("workspace_entry.g_mix_base");
        if (int(we.norm_s_w.size()) != width || int(we.norm_a_w.size()) != width ||
            int(we.entry_a.size()) != we.rank * 2 * width || int(we.entry_b.size()) != width * we.rank)
            throw std::runtime_error("loop adapter: workspace_entry tensor shape mismatch");
        if (has_t("workspace_entry.g_state_pass")) {
            we.has_pass_gates = true;
            we.max_extra_passes = int(idx.at("workspace_entry.g_state_pass").shape[0]);
            we.g_state_pass = get_t("workspace_entry.g_state_pass");
            we.g_state_rem = get_t("workspace_entry.g_state_rem");
            we.g_mix_pass = get_t("workspace_entry.g_mix_pass");
            we.g_mix_rem = get_t("workspace_entry.g_mix_rem");
        }
    }

    const int nc = cfg.core_layers();
    out.mixers.resize(size_t(nc));
    for (int i = 0; i < nc; ++i) {
        const std::string pfx = "core_steps." + std::to_string(i) + ".mixer.";
        if (!has_t(pfx + "mix_a")) continue;
        auto & mx = out.mixers[size_t(i)];
        mx.present = true;
        mx.hc_count = cfg.hc_count;
        mx.hidden_size = cfg.hidden_size;
        mx.rank = int(idx.at(pfx + "mix_a").shape[0]);
        mx.norm_w = get_t(pfx + "norm.weight");
        mx.mix_a = get_t(pfx + "mix_a");
        mx.mix_b = get_t(pfx + "mix_b");
        mx.gamma = get_t(pfx + "gamma");
        mx.delta_kappa = get_t(pfx + "delta_kappa");
        if (int(mx.norm_w.size()) != width || int(mx.mix_a.size()) != mx.rank * width ||
            int(mx.mix_b.size()) != width * mx.rank)
            throw std::runtime_error("loop adapter: mixer shape mismatch at core step " + std::to_string(i));
        bool any_nz = max_abs(mx.gamma) > 0.0f || max_abs(mx.delta_kappa) > 0.0f;
        if (has_t(pfx + "gamma_pass")) {
            mx.has_pass_gates = true;
            mx.max_extra_passes = int(idx.at(pfx + "gamma_pass").shape[0]);
            mx.gamma_pass = get_t(pfx + "gamma_pass");
            mx.gamma_rem = get_t(pfx + "gamma_rem");
            mx.dkappa_pass = get_t(pfx + "dkappa_pass");
            mx.dkappa_rem = get_t(pfx + "dkappa_rem");
            any_nz = any_nz || max_abs(mx.gamma_pass) > 0.0f || max_abs(mx.gamma_rem) > 0.0f ||
                     max_abs(mx.dkappa_pass) > 0.0f || max_abs(mx.dkappa_rem) > 0.0f;
        }
        mx.identity = !any_nz;
    }

    for (const auto & [k, st] : idx) {
        const std::string suffix = ".lora_b";
        if (k.size() <= suffix.size() || k.compare(k.size() - suffix.size(), suffix.size(), suffix) != 0) continue;
        const std::string stem = k.substr(0, k.size() - suffix.size());
        const auto it_a = idx.find(stem + ".lora_a");
        if (it_a == idx.end()) continue;
        const std::vector<float> b = read_tensor_f32(st);
        if (max_abs(b) == 0.0f) continue;
        const std::vector<float> a = read_tensor_f32(it_a->second);
        if (max_abs(a) == 0.0f) continue;

        LoraPairHost lp;
        lp.is_coda = stem.rfind("coda.", 0) == 0;
        std::string mod;
        if (stem.rfind("core_steps.", 0) == 0) {
            const size_t dot1 = stem.find('.', 11);
            const int ci = std::stoi(stem.substr(11, dot1 - 11));
            lp.layer = cfg.core_start + ci;
            const std::string rest = stem.substr(dot1 + 1);
            if (rest.rfind("layer.", 0) != 0) continue;
            mod = rest.substr(6);
        } else if (lp.is_coda) {
            const size_t dot1 = stem.find('.', 5);
            const int ci = std::stoi(stem.substr(5, dot1 - 5));
            lp.layer = cfg.core_end + ci;
            mod = stem.substr(dot1 + 1);
        } else {
            continue;
        }
        lp.proj = map_lora_proj(mod);
        if (lp.proj.empty()) continue;
        lp.rank = int(it_a->second.shape[0]);
        lp.in_dim = int(it_a->second.shape[1]);
        lp.out_dim = int(st.shape[0]);
        lp.scale = (lp.rank > 0 && cfg.lora_alpha > 0.0f) ? (cfg.lora_alpha / float(lp.rank)) : 1.0f;
        lp.lora_a = std::move(a);
        lp.lora_b = b;
        if (has_t(stem + ".pass_delta") && has_t(stem + ".rem_delta")) {
            lp.has_pass_gates = true;
            lp.max_extra_passes = int(idx.at(stem + ".pass_delta").shape[0]);
            lp.pass_delta = get_t(stem + ".pass_delta");
            lp.rem_delta = get_t(stem + ".rem_delta");
        }
        out.loras.push_back(std::move(lp));
    }
    return out;
}

void ThinkTracker::eval(const int * tokens, int n, uint8_t * out_mask, bool commit, bool fallback_true) {
    if (n <= 0) return;
    if (start_id < 0 || end_id < 0 || start_id == end_id) {
        std::fill(out_mask, out_mask + n, fallback_true ? 1 : 0);
        if (commit) stack_state.insert(stack_state.end(), size_t(n), fallback_true ? 1 : 0);
        return;
    }
    uint8_t cur = stack_state.empty() ? 0 : stack_state.back();
    for (int i = 0; i < n; ++i) {
        const int tok = tokens[i];
        if (tok == start_id) cur = 1;
        else if (tok == end_id) cur = 0;
        out_mask[i] = cur;
        if (commit) stack_state.push_back(cur);
    }
}

void ThinkTracker::eval_tree(const int * tokens, const int * parents, int n, uint8_t * out_mask, bool fallback_true) const {
    if (n <= 0) return;
    if (start_id < 0 || end_id < 0 || start_id == end_id) {
        std::fill(out_mask, out_mask + n, fallback_true ? 1 : 0);
        return;
    }
    const uint8_t base = stack_state.empty() ? 0 : stack_state.back();
    for (int i = 0; i < n; ++i) {
        uint8_t cur = (parents && parents[i] >= 0 && parents[i] < i) ? out_mask[parents[i]] : base;
        if (tokens[i] == start_id) cur = 1;
        else if (tokens[i] == end_id) cur = 0;
        out_mask[i] = cur;
    }
}

void rms_per_stream_cpu(const float * x, float * out_rms, int n, int hc, int d, float eps) {
    for (int t = 0; t < n; ++t) {
        for (int s = 0; s < hc; ++s) {
            const float * row = x + (size_t(t) * hc + size_t(s)) * size_t(d);
            double ss = 0.0;
            for (int j = 0; j < d; ++j) ss += double(row[j]) * double(row[j]);
            out_rms[size_t(t) * hc + size_t(s)] = std::sqrt(float(ss / double(d)) + eps);
        }
    }
}

void grouped_rms_norm_cpu(const float * x, const float * weight, float * out, int n, int hc, int d, float eps) {
    for (int t = 0; t < n; ++t) {
        for (int s = 0; s < hc; ++s) {
            const size_t base = (size_t(t) * hc + size_t(s)) * size_t(d);
            const size_t wbase = size_t(s) * size_t(d);
            double ss = 0.0;
            for (int j = 0; j < d; ++j) ss += double(x[base + j]) * double(x[base + j]);
            const float inv = 1.0f / std::sqrt(float(ss / double(d)) + eps);
            for (int j = 0; j < d; ++j) out[base + j] = (x[base + j] * inv) * weight[wbase + j];
        }
    }
}

void rms_match_per_stream_cpu(const float * src, const float * ref, float * out, int n, int hc, int d, float eps) {
    for (int t = 0; t < n; ++t) {
        for (int s = 0; s < hc; ++s) {
            const size_t base = (size_t(t) * hc + size_t(s)) * size_t(d);
            double ss = 0.0, rs = 0.0;
            for (int j = 0; j < d; ++j) {
                ss += double(src[base + j]) * double(src[base + j]);
                rs += double(ref[base + j]) * double(ref[base + j]);
            }
            const float scale = std::sqrt(float(rs / double(d)) + eps) / std::sqrt(float(ss / double(d)) + eps);
            for (int j = 0; j < d; ++j) out[base + j] = src[base + j] * scale;
        }
    }
}

void rms_match_whole_cpu(const float * src, const float * ref, float * out, int n, int w, float eps) {
    for (int t = 0; t < n; ++t) {
        const size_t base = size_t(t) * size_t(w);
        double ss = 0.0, rs = 0.0;
        for (int j = 0; j < w; ++j) {
            ss += double(src[base + j]) * double(src[base + j]);
            rs += double(ref[base + j]) * double(ref[base + j]);
        }
        const float scale = std::sqrt(float(rs / double(w)) + eps) / std::sqrt(float(ss / double(w)) + eps);
        for (int j = 0; j < w; ++j) out[base + j] = src[base + j] * scale;
    }
}

void workspace_entry_cpu(const LoopConfig & cfg, const WorkspaceEntryHost & we,
                         const float * anchor, const float * s_prev, float * out,
                         int n, int p_idx, int rem_idx) {
    const int w = cfg.width(), hc = cfg.hc_count, d = cfg.hidden_size, r = we.rank;
    if (!we.present) {
        std::memcpy(out, anchor, size_t(n) * size_t(w) * sizeof(float));
        return;
    }
    std::vector<float> ns(size_t(n) * w), na(size_t(n) * w), rms_a(size_t(n) * hc);
    grouped_rms_norm_cpu(s_prev, we.norm_s_w.data(), ns.data(), n, hc, d, cfg.eps);
    grouped_rms_norm_cpu(anchor, we.norm_a_w.data(), na.data(), n, hc, d, cfg.eps);
    rms_per_stream_cpu(anchor, rms_a.data(), n, hc, d, cfg.eps);

    std::vector<float> h_low(size_t(n) * r, 0.0f), delta(size_t(n) * w, 0.0f);
    for (int t = 0; t < n; ++t) {
        const float * nsp = ns.data() + size_t(t) * w;
        const float * nap = na.data() + size_t(t) * w;
        float * hp = h_low.data() + size_t(t) * r;
        for (int k = 0; k < r; ++k) {
            const float * ea = we.entry_a.data() + size_t(k) * (2 * w);
            double acc = 0.0;
            for (int j = 0; j < w; ++j) acc += double(nsp[j]) * double(ea[j]) + double(nap[j]) * double(ea[w + j]);
            hp[k] = float(acc);
        }
        float * dp = delta.data() + size_t(t) * w;
        for (int j = 0; j < w; ++j) {
            const float * eb = we.entry_b.data() + size_t(j) * r;
            double acc = 0.0;
            for (int k = 0; k < r; ++k) acc += double(hp[k]) * double(eb[k]);
            dp[j] = float(acc);
        }
    }

    if (cfg.delta_rms_match) {
        std::vector<float> scaled(size_t(n) * w);
        rms_match_per_stream_cpu(delta.data(), anchor, scaled.data(), n, hc, d, cfg.eps);
        delta.swap(scaled);
    }

    std::vector<float> gs = we.g_state_base, gm = we.g_mix_base;
    if (we.has_pass_gates && p_idx >= 0 && rem_idx >= 0) {
        const int pi = clamp_slot(p_idx, we.max_extra_passes, cfg.max_trained_slot());
        const int ri = clamp_slot(rem_idx, we.max_extra_passes, cfg.max_trained_slot());
        for (int j = 0; j < w; ++j) {
            gs[j] += we.g_state_pass[size_t(pi) * w + j] + we.g_state_rem[size_t(ri) * w + j];
            gm[j] += we.g_mix_pass[size_t(pi) * w + j] + we.g_mix_rem[size_t(ri) * w + j];
        }
    }

    for (int t = 0; t < n; ++t) {
        for (int s = 0; s < hc; ++s) {
            const float ra = rms_a[size_t(t) * hc + s];
            const size_t base = (size_t(t) * hc + s) * d;
            const size_t wb = size_t(s) * d;
            for (int j = 0; j < d; ++j) {
                const float af = anchor[base + j];
                const float s_hat = ns[base + j] * ra;
                const float gse = std::tanh(gs[wb + j]);
                const float gme = cfg.delta_rms_match ? std::tanh(gm[wb + j]) : gm[wb + j];
                out[base + j] = af + gse * (s_hat - af) + gme * delta[base + j];
            }
        }
    }
}

void cross_pass_mixer_cpu(const LoopConfig & cfg, const CrossPassMixerHost & mx,
                          const float * x, const float * m_prev, float * out,
                          int n, int p_idx, int rem_idx) {
    const int w = cfg.width(), hc = cfg.hc_count, d = cfg.hidden_size, r = mx.rank;
    if (!mx.present || mx.identity) {
        std::memcpy(out, x, size_t(n) * size_t(w) * sizeof(float));
        return;
    }
    std::vector<float> u(size_t(n) * w), h_low(size_t(n) * r, 0.0f), delta(size_t(n) * w, 0.0f);
    grouped_rms_norm_cpu(m_prev, mx.norm_w.data(), u.data(), n, hc, d, cfg.eps);
    for (int t = 0; t < n; ++t) {
        const float * up = u.data() + size_t(t) * w;
        float * hp = h_low.data() + size_t(t) * r;
        for (int k = 0; k < r; ++k) {
            const float * ma = mx.mix_a.data() + size_t(k) * w;
            double acc = 0.0;
            for (int j = 0; j < w; ++j) acc += double(up[j]) * double(ma[j]);
            hp[k] = float(acc);
        }
        float * dp = delta.data() + size_t(t) * w;
        for (int j = 0; j < w; ++j) {
            const float * mb = mx.mix_b.data() + size_t(j) * r;
            double acc = 0.0;
            for (int k = 0; k < r; ++k) acc += double(hp[k]) * double(mb[k]);
            dp[j] = float(acc);
        }
    }
    if (cfg.delta_rms_match) {
        std::vector<float> scaled(size_t(n) * w);
        rms_match_per_stream_cpu(delta.data(), x, scaled.data(), n, hc, d, cfg.eps);
        delta.swap(scaled);
    }
    std::vector<float> g = mx.gamma, dk = mx.delta_kappa;
    if (mx.has_pass_gates && p_idx >= 0 && rem_idx >= 0) {
        const int pi = clamp_slot(p_idx, mx.max_extra_passes, cfg.max_trained_slot());
        const int ri = clamp_slot(rem_idx, mx.max_extra_passes, cfg.max_trained_slot());
        for (int j = 0; j < w; ++j) {
            g[j] += mx.gamma_pass[size_t(pi) * w + j] + mx.gamma_rem[size_t(ri) * w + j];
            dk[j] += mx.dkappa_pass[size_t(pi) * w + j] + mx.dkappa_rem[size_t(ri) * w + j];
        }
    }
    for (int t = 0; t < n; ++t) {
        const size_t base = size_t(t) * w;
        for (int j = 0; j < w; ++j) {
            const float xf = x[base + j];
            const float dke = cfg.delta_rms_match ? std::tanh(dk[j]) : dk[j];
            const float ge = cfg.delta_rms_match ? std::tanh(g[j]) : g[j];
            out[base + j] = xf + dke * xf + ge * delta[base + j];
        }
    }
}

void loop_cd_hidden_cpu(const LoopConfig & cfg, const float * m_final, const float * m_ref,
                        const uint8_t * think_mask, float * out, int n) {
    const int w = cfg.width(), hc = cfg.hc_count, d = cfg.hidden_size;
    if (cfg.num_passes < 2 || cfg.loop_cd_omega == 0.0f) {
        std::memcpy(out, m_final, size_t(n) * size_t(w) * sizeof(float));
        return;
    }
    const size_t W = size_t(w);
    std::vector<float> cd(W);
    for (int t = 0; t < n; ++t) {
        const float * mf = m_final + size_t(t) * w;
        const float * rf = m_ref + size_t(t) * w;
        float * op = out + size_t(t) * w;
        if (think_mask && !think_mask[t]) {
            std::memcpy(op, mf, size_t(w) * sizeof(float));
            continue;
        }
        for (int j = 0; j < w; ++j) cd[j] = mf[j] + cfg.loop_cd_omega * (mf[j] - rf[j]);
        if (!cfg.loop_cd_rms_match) {
            std::memcpy(op, cd.data(), size_t(w) * sizeof(float));
        } else if (cfg.loop_cd_per_stream) {
            rms_match_per_stream_cpu(cd.data(), mf, op, 1, hc, d, cfg.eps);
        } else {
            rms_match_whole_cpu(cd.data(), mf, op, 1, w, cfg.eps);
        }
    }
}

void lora_delta_cpu(const LoraPairHost & lr, const float * x, float * y_accum,
                    int n, int p_idx, int rem_idx, int max_slot) {
    if (lr.rank <= 0) return;
    std::vector<float> gate(size_t(lr.rank), 1.0f);
    if (lr.has_pass_gates && p_idx >= 0 && rem_idx >= 0) {
        const int pi = clamp_slot(p_idx, lr.max_extra_passes, max_slot);
        const int ri = clamp_slot(rem_idx, lr.max_extra_passes, max_slot);
        for (int k = 0; k < lr.rank; ++k)
            gate[k] += lr.pass_delta[size_t(pi) * lr.rank + k] + lr.rem_delta[size_t(ri) * lr.rank + k];
    }
    std::vector<float> h(size_t(lr.rank));
    for (int t = 0; t < n; ++t) {
        const float * xp = x + size_t(t) * lr.in_dim;
        float * yp = y_accum + size_t(t) * lr.out_dim;
        for (int k = 0; k < lr.rank; ++k) {
            const float * ap = lr.lora_a.data() + size_t(k) * lr.in_dim;
            double acc = 0.0;
            for (int i = 0; i < lr.in_dim; ++i) acc += double(xp[i]) * double(ap[i]);
            h[k] = float(acc) * gate[k];
        }
        for (int o = 0; o < lr.out_dim; ++o) {
            const float * bp = lr.lora_b.data() + size_t(o) * lr.rank;
            double acc = 0.0;
            for (int k = 0; k < lr.rank; ++k) acc += double(h[k]) * double(bp[k]);
            yp[o] += float(acc) * lr.scale;
        }
    }
}

}  // namespace tqllm::flashnext
