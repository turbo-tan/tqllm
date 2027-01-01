#pragma once
// Fail-closed HTTP serving helpers for MongrelKV request parsing, thinking/LoRA
// rejection, system-prompt binding, and per-slot cache_salt isolation.
// Strictly ASCII; delegates all wire/crypto/confinement logic to src/core/mongrelkv.{hpp,cpp}.

#include <third_party/nlohmann/json.hpp>
#include "mongrelkv.hpp"
#if TQLLM_ENABLE_MONGRELKV
#include "mongrelkv_cache.hpp"
#endif

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if !defined(_WIN32)
#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace tqserve {

inline std::string mongrelkv_lower_ascii(const std::string & s) {
    std::string out = s;
    std::transform(out.begin(), out.end(), out.begin(),
                   [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    return out;
}

inline bool mongrelkv_effort_is_disabled(const std::string & s) {
    const std::string low = mongrelkv_lower_ascii(s);
    return low == "none" || low == "off" || low == "disabled";
}

// Returns true if the JSON request (top-level or chat_template_kwargs) explicitly
// requests thinking, reasoning, effort, summary, or any thinking/reasoning budget.
inline bool mongrelkv_json_explicitly_enables_thinking(const tqllm::Json & root) {
    auto check_obj = [&](const tqllm::Json * obj) -> bool {
        if (!obj || obj->kind != tqllm::Json::Object) return false;
        for (const char * k : {"enable_thinking", "preserve_thinking", "thinking"}) {
            if (const auto * v = obj->get(k); v && v->kind != tqllm::Json::Null) {
                if (v->kind == tqllm::Json::Bool) {
                    if (v->num != 0) return true;
                } else if (v->kind == tqllm::Json::Object) {
                    const auto * ty = v->get("type");
                    if (!ty || ty->kind != tqllm::Json::String ||
                        mongrelkv_lower_ascii(ty->str) != "disabled") {
                        return true;
                    }
                    for (const auto & [tk, tv] : v->obj) {
                        if (tk == "type") continue;
                        if (tv.kind != tqllm::Json::Null &&
                            !(tv.kind == tqllm::Json::Bool && tv.num == 0)) {
                            return true;
                        }
                    }
                } else {
                    return true;
                }
            }
        }
        if (const auto * tm = obj->get("thinking_mode"); tm && tm->kind != tqllm::Json::Null) {
            if (tm->kind != tqllm::Json::String) return true;
            const std::string s = mongrelkv_lower_ascii(tm->str);
            if (s != "chat" && s != "disabled" && s != "off" && s != "none") return true;
        }
        for (const char * k : {"reasoning_effort", "effort", "effort_name"}) {
            if (const auto * ef = obj->get(k); ef && ef->kind != tqllm::Json::Null) {
                if (ef->kind != tqllm::Json::String) return true;
                if (!mongrelkv_effort_is_disabled(ef->str)) return true;
            }
        }
        for (const char * k : {"thinking_budget", "thinking_budget_tokens",
                               "thinking_token_budget", "reasoning_budget",
                               "reasoning_budget_tokens", "reasoning_max_tokens",
                               "max_thinking_tokens"}) {
            if (const auto * b = obj->get(k); b && b->kind != tqllm::Json::Null) {
                return true;
            }
        }
        if (const auto * oc = obj->get("output_config"); oc && oc->kind != tqllm::Json::Null) {
            if (oc->kind != tqllm::Json::Object) return true;
            if (const auto * ef = oc->get("effort"); ef && ef->kind != tqllm::Json::Null) {
                if (ef->kind != tqllm::Json::String || !mongrelkv_effort_is_disabled(ef->str)) {
                    return true;
                }
            }
        }
        if (const auto * r = obj->get("reasoning"); r && r->kind != tqllm::Json::Null) {
            if (r->kind == tqllm::Json::Bool) {
                if (r->num != 0) return true;
            } else if (r->kind == tqllm::Json::Object) {
                if (const auto * mt = r->get("max_tokens"); mt && mt->kind != tqllm::Json::Null) return true;
                if (const auto * bt = r->get("budget_tokens"); bt && bt->kind != tqllm::Json::Null) return true;
                if (const auto * sm = r->get("summary"); sm && sm->kind != tqllm::Json::Null) return true;
                const auto * en = r->get("enabled");
                const auto * ef = r->get("effort");
                const bool expl_en_false = en && en->kind == tqllm::Json::Bool && en->num == 0;
                const bool expl_ef_off = ef && ef->kind == tqllm::Json::String && mongrelkv_effort_is_disabled(ef->str);
                if (en && en->kind != tqllm::Json::Null && !expl_en_false) return true;
                if (ef && ef->kind != tqllm::Json::Null && !expl_ef_off) return true;
                // Fail closed on bare `reasoning: {}` or unrecognized keys unless explicitly disabled.
                if (!expl_en_false && !expl_ef_off) return true;
            } else {
                return true;
            }
        }
        return false;
    };
    return check_obj(&root) || check_obj(root.get("chat_template_kwargs"));
}

// Fail-closed scan for any multimodal media attachment (image, audio, video, document, file)
// across OpenAI chat messages or Responses input items, including untyped media dicts.
inline bool mongrelkv_json_has_multimodal(const tqllm::Json & root) {
    auto obj_has_media = [](const tqllm::Json & obj) -> bool {
        if (obj.kind != tqllm::Json::Object) return false;
        if (const auto * ty = obj.get("type"); ty && ty->kind == tqllm::Json::String) {
            const std::string t = mongrelkv_lower_ascii(ty->str);
            if (t != "text" && t != "input_text" && t != "output_text" &&
                t != "message" && t != "function_call" && t != "function_call_output") {
                return true;
            }
        }
        for (const char * mk : {"image_url", "input_image", "image",
                                "video_url", "input_video", "video",
                                "audio_url", "input_audio", "audio",
                                "document", "file", "input_file", "media", "source"}) {
            if (const auto * mv = obj.get(mk); mv && mv->kind != tqllm::Json::Null) {
                return true;
            }
        }
        return false;
    };
    auto check_list = [&](const tqllm::Json * list) -> bool {
        if (!list || list->kind != tqllm::Json::Array) return false;
        for (const auto & item : list->arr) {
            if (item.kind != tqllm::Json::Object) continue;
            if (obj_has_media(item)) return true;
            for (const char * fld : {"content", "output"}) {
                const auto * sub = item.get(fld);
                if (!sub) continue;
                if (sub->kind == tqllm::Json::Object && obj_has_media(*sub)) return true;
                if (sub->kind == tqllm::Json::Array) {
                    for (const auto & part : sub->arr) {
                        if (obj_has_media(part)) return true;
                    }
                }
            }
        }
        return false;
    };
    return check_list(root.get("messages")) || check_list(root.get("input"));
}

// Shared single-slot active cache_salt state (protected on the single-slot serve path).
inline std::string & single_slot_active_salt() {
    static std::string salt;
    return salt;
}

// RAII guard clearing injected MongrelKV state and active salt when a single-slot request finishes.
template <typename ModelT>
struct MongrelKvSingleSlotGuard {
    ModelT & model;
    bool active = false;
    ~MongrelKvSingleSlotGuard() noexcept {
        if (active) {
            try { model.clear_mongrel_kv(0); } catch (...) {}
            single_slot_active_salt().clear();
        }
    }
};

// Enforce single-slot cache_salt isolation and optional MongrelKV page injection.
// Returns true on success (setting `out_salt_matches` and arming `guard` when injected),
// or false with `out_error` populated on fail-closed refusal.
template <typename ModelT, typename ReqT>
inline bool mongrelkv_prepare_single_slot(
    ModelT & model,
    const ReqT & req,
    MongrelKvSingleSlotGuard<ModelT> & guard,
    bool & out_salt_matches,
    std::string & out_error) {
#if !TQLLM_ENABLE_MONGRELKV
    (void) model; (void) req; (void) guard; (void) out_error;
    out_salt_matches = true;
    return true;
#else
    // Fast path: zero engine calls or overhead when MongrelKV and cache_salt are unused.
    if (!req.mongrel_kv.has_value() && req.cache_salt.empty() && single_slot_active_salt().empty()) {
        out_salt_matches = true;
        return true;
    }
    out_salt_matches = !req.mongrel_kv.has_value() && (single_slot_active_salt() == req.cache_salt);
    if (!out_salt_matches) {
        if (model.supports_mongrel_kv()) {
            model.clear_mongrel_kv(0);
        } else if (model.prompt_cache_enabled()) {
            out_error = "cache_salt isolation requires prompt-cache reset support or --prompt-cache off";
            return false;
        }
        single_slot_active_salt() = req.cache_salt;
    }
    if (model.supports_mongrel_kv()) {
        model.set_cache_salt(0, req.cache_salt);
    }
    if (req.mongrel_kv.has_value()) {
        const std::string inj_err = model.inject_mongrel_kv(0, *req.mongrel_kv);
        if (!inj_err.empty()) {
            out_error = inj_err;
            return false;
        }
        guard.active = true;
        single_slot_active_salt() = req.cache_salt;
    }
    return true;
#endif
}

inline void parse_mongrelkv_max_page_bytes_cli(const std::string & raw, tqllm::MongrelKvConfig & mk) {
    size_t parsed = 0u;
    const auto err = tqllm::parse_mongrelkv_byte_limit(
        raw.c_str(), "--mongrel-kv-max-page-bytes",
        tqllm::kMongrelKvMaxPageBytes, tqllm::kMongrelKvHardMaxPageBytes, parsed);
    if (!err.ok()) throw std::invalid_argument(err.message);
    mk.max_page_bytes = parsed;
    mk.has_explicit_max_page_bytes = true;
}

// Bounded, tenant-isolated in-memory resident page cache for /v1/mongrelkv/pages.
class MongrelKvPageStore {
public:
    static constexpr size_t kMaxPages = 64u;
    static constexpr size_t kMaxTotalBytes = tqllm::kMongrelKvDefaultInlineBytes;

    struct SharedBytes {
        std::shared_ptr<const std::vector<uint8_t>> ptr;
        size_t size() const noexcept { return ptr ? ptr->size() : 0u; }
        explicit operator bool() const noexcept { return static_cast<bool>(ptr); }
    };

    struct Entry {
        std::string handle;
        std::string tenant_id;
        std::string format;
        tqllm::MongrelKvFormat fmt_enum = tqllm::MongrelKvFormat::Unknown;
        uint32_t n_tokens = 0;
        std::string sha256;
        uint32_t crc32 = 0;
        SharedBytes wire_bytes;
    };

    static bool valid_handle(const std::string & h) {
        if (h.empty() || h.size() > 64u) return false;
        for (unsigned char c : h) {
            if (!(std::isalnum(c) || c == '_' || c == '-' || c == '.')) return false;
        }
        return true;
    }

    static bool valid_tenant(const std::string & t) {
        if (t.size() > 256u) return false;
        return t.find('\0') == std::string::npos;
    }

    std::string register_page(
        const tqllm::MongrelKvConfig & cfg,
        const std::string & supported_format,
        const std::string & tenant_id,
        const std::string & requested_handle,
        std::vector<uint8_t> wire_bytes,
        Entry & out_entry,
        tqllm::MongrelKvHostCache * host_cache = nullptr) {
#if !TQLLM_ENABLE_MONGRELKV
        (void) cfg; (void) supported_format; (void) tenant_id;
        (void) requested_handle; (void) wire_bytes; (void) out_entry; (void) host_cache;
        return "mongrel_kv_disabled: built without MongrelKV support (rebuild with -DTQLLM_MONGRELKV=ON)";
#else
        if (!cfg.allow_inline_pages) {
            return "mongrel_kv_disabled: /v1/mongrelkv/pages requires --allow-mongrel-kv-inline";
        }
        if (supported_format.empty()) {
            return "mongrel_kv_unsupported_architecture: loaded model does not support MongrelKV";
        }
        if (!cfg.hmac_key.empty() || cfg.require_manifest || cfg.require_base_fingerprint ||
            !cfg.expected_vo_basis_sha256.empty() || cfg.require_system_prompt_sha256 ||
            !cfg.expected_system_prompt_sha256.empty()) {
            return "mongrel_kv_security_error: resident page upload cannot satisfy HMAC/manifest/base_fingerprint policy";
        }
        if (!valid_tenant(tenant_id)) {
            return "mongrel_kv_invalid: invalid tenant_id";
        }
        if (wire_bytes.empty()) {
            return "mongrel_kv_invalid: page payload must not be empty";
        }
        tqllm::MongrelKvResolvedLimits limits{};
        if (const auto lerr = tqllm::mongrelkv_resolve_effective_limits(cfg, limits); !lerr.ok()) {
            return lerr.code + ": " + lerr.message;
        }
        // Fail in O(1) before hashing/verifying when payload fits inline limit yet exceeds the
        // fixed resident store budget (preserving exact inline-cap hints when > limits.inline_bytes).
        if (wire_bytes.size() <= limits.inline_bytes && wire_bytes.size() > kMaxTotalBytes) {
            return "mongrel_kv_invalid: page payload exceeds " +
                   std::to_string(kMaxTotalBytes) + "-byte resident store budget";
        }

        // Verify page magic, limits, & format compatibility using canonical load_and_verify_mongrel_kv (zero copy).
        auto shared_wire = std::make_shared<const std::vector<uint8_t>>(std::move(wire_bytes));
        tqllm::MongrelKvLoadRequest vreq;
        vreq.has_inline_page = true;
        vreq.shared_inline_page_bytes = shared_wire;
        vreq.tenant_id = tenant_id;
        tqllm::MongrelKvVerifiedPage verified;
        if (const auto err = tqllm::load_and_verify_mongrel_kv(cfg, vreq, verified, host_cache); !err.ok()) {
            return err.code + ": " + err.message;
        }
        const std::string fmt =
            verified.format == tqllm::MongrelKvFormat::Mkkv ? "mkkv"
            : (verified.format == tqllm::MongrelKvFormat::Mhsp ? "mhsp"
            : (verified.format == tqllm::MongrelKvFormat::Chsp ? "chsp" : ""));
        if (fmt != supported_format) {
            return "mongrel_kv_unsupported_architecture: page format '" + fmt +
                   "' does not match loaded model format '" + supported_format + "'";
        }

        std::lock_guard<std::mutex> lk(mu_);
        std::string handle = requested_handle;
        if (!handle.empty()) {
            if (!valid_handle(handle)) return "mongrel_kv_invalid: invalid page handle";
        } else {
            char hbuf[48];
            do {
                std::snprintf(hbuf, sizeof hbuf, "mkp_%016llx", static_cast<unsigned long long>(++next_id_));
                handle = hbuf;
            } while (entries_.find(std::make_pair(tenant_id, handle)) != entries_.end());
        }
        const auto key = std::make_pair(tenant_id, handle);
        const auto it = entries_.find(key);
        const size_t old_bytes = it == entries_.end() ? 0u : it->second.wire_bytes.size();
        const size_t new_bytes = shared_wire->size();
        if (it == entries_.end() && entries_.size() >= kMaxPages) {
            return "mongrel_kv_invalid: resident MongrelKV page cache full (max page count)";
        }
        if (total_bytes_ - old_bytes + new_bytes > kMaxTotalBytes) {
            return "mongrel_kv_invalid: resident MongrelKV page cache full (byte budget)";
        }

        Entry e;
        e.handle = handle;
        e.tenant_id = tenant_id;
        e.format = fmt;
        e.fmt_enum = verified.format;
        e.n_tokens = verified.n_tokens;
        e.sha256 = verified.pinned_sha256;
        e.crc32 = verified.pinned_crc32;
        e.wire_bytes.ptr = std::move(shared_wire);
        total_bytes_ = total_bytes_ - old_bytes + new_bytes;
        entries_[key] = e;
        out_entry = std::move(e);
        return {};
#endif
    }

    bool lookup(const std::string & tenant_id, const std::string & handle, Entry & out_entry) const {
        std::lock_guard<std::mutex> lk(mu_);
        const auto it = entries_.find(std::make_pair(tenant_id, handle));
        if (it == entries_.end()) return false;
        out_entry = it->second;
        return true;
    }

    bool remove(
        const std::string & tenant_id,
        const std::string & handle,
        tqllm::MongrelKvHostCache * host_cache = nullptr) {
        std::lock_guard<std::mutex> lk(mu_);
        const auto it = entries_.find(std::make_pair(tenant_id, handle));
        if (it == entries_.end()) return false;
        total_bytes_ -= it->second.wire_bytes.size();
        entries_.erase(it);
#if TQLLM_ENABLE_MONGRELKV
        if (host_cache) host_cache->invalidate();
#else
        (void) host_cache;
#endif
        return true;
    }

    void clear(tqllm::MongrelKvHostCache * host_cache = nullptr) {
        std::lock_guard<std::mutex> lk(mu_);
        entries_.clear();
        total_bytes_ = 0u;
#if TQLLM_ENABLE_MONGRELKV
        if (host_cache) host_cache->invalidate();
#else
        (void) host_cache;
#endif
    }

private:
    mutable std::mutex mu_;
    uint64_t next_id_ = 0;
    size_t total_bytes_ = 0;
    std::map<std::pair<std::string, std::string>, Entry> entries_;
};

inline MongrelKvPageStore & mongrelkv_page_store() {
    static MongrelKvPageStore store;
    return store;
}

template <typename ModelT>
inline std::string mongrelkv_props_json(const ModelT & model, const tqllm::MongrelKvConfig & cfg) {
    const auto caps = model.mongrel_kv_capabilities();
    const bool enabled = cfg.is_enabled();
    const bool active = enabled && caps.supported;
    std::string out = "{";
    out += "\"supports_mongrel_kv\":"; out += active ? "true" : "false";
    out += ",\"supports_mongrel_kv_hybrid\":"; out += (active && caps.hybrid) ? "true" : "false";
    out += ",\"mongrel_kv_enabled\":"; out += enabled ? "true" : "false";
    out += ",\"mongrel_kv_page_cache\":"; out += (active && cfg.allow_inline_pages) ? "true" : "false";
    out += ",\"mongrel_kv_export\":"; out += (active && cfg.allow_export) ? "true" : "false";
    size_t eff_disk = std::min(cfg.max_page_bytes, tqllm::kMongrelKvHardMaxPageBytes);
    size_t eff_inline = std::min(cfg.max_inline_bytes, tqllm::kMongrelKvHardMaxPageBytes);
    size_t eff_decoded = std::min(cfg.max_decoded_bytes, tqllm::kMongrelKvHardMaxDecodedBytes);
    if (enabled) {
        tqllm::MongrelKvResolvedLimits limits{};
        if (tqllm::mongrelkv_resolve_effective_limits(cfg, limits).ok()) {
            eff_disk = limits.disk_bytes;
            eff_inline = limits.inline_bytes;
            eff_decoded = limits.decoded_bytes;
        }
    }
    out += ",\"mongrel_kv_max_page_bytes\":" + std::to_string(eff_disk);
    out += ",\"mongrel_kv_max_inline_bytes\":" + std::to_string(eff_inline);
    out += ",\"mongrel_kv_max_decoded_bytes\":" + std::to_string(eff_decoded);
    out += ",\"mongrel_kv_format\":\""; out += active ? caps.format : ""; out += "\"";
    out += ",\"mongrel_kv_attn_layers\":[";
    if (active) {
        for (size_t i = 0; i < caps.attn_layers.size(); ++i) {
            if (i) out += ',';
            out += std::to_string(caps.attn_layers[i]);
        }
    }
    out += "],\"mongrel_kv_recr_layers\":[";
    if (active) {
        for (size_t i = 0; i < caps.recr_layers.size(); ++i) {
            if (i) out += ',';
            out += std::to_string(caps.recr_layers[i]);
        }
    }
    out += "]}";
    return out;
}

// Validate cache_salt escaping and (when present) parse + verify the closed-schema
// `mongrel_kv` object (or `mongrel_kv_page_handle`), system prompt binding, thinking/LoRA/multimodal
// guards, and cryptographic cache_salt isolation.
template <typename ReqT>
inline bool mongrelkv_finalize_request(
    const tqllm::Json & root,
    const tqllm::MongrelKvConfig & mk_cfg,
    const std::string & server_system,
    bool chat_endpoint,
    bool mk_explicit_thinking,
    ReqT & req,
    const std::string & header_tenant_id = {},
    tqllm::MongrelKvHostCache * host_cache = nullptr) {
    const auto * top_handle = root.get("mongrel_kv_page_handle");
    const bool has_top_handle = top_handle && top_handle->kind != tqllm::Json::Null;
    const auto * mk = root.get("mongrel_kv");
    const bool has_mk_field = (mk && mk->kind != tqllm::Json::Null) || has_top_handle;

    // Zero behavior change when MongrelKV is off (compile-time or runtime): ignore cache_salt
    // completely and reject only requests that explicitly attach a mongrel_kv payload.
    if (!mk_cfg.is_enabled()) {
        if (!has_mk_field) return true;
#if TQLLM_ENABLE_MONGRELKV
        req.error = "mongrel_kv_disabled: MongrelKV is disabled; start tqserve with --enable-mongrel-kv-dir or --allow-mongrel-kv-inline";
#else
        req.error = "mongrel_kv_disabled: built without MongrelKV support (rebuild with -DTQLLM_MONGRELKV=ON)";
#endif
        return false;
    }

#if !TQLLM_ENABLE_MONGRELKV
    (void) server_system; (void) chat_endpoint; (void) mk_explicit_thinking; (void) header_tenant_id; (void) host_cache;
    return true;
#else
    // Standard cache_salt handling (active only when MongrelKV is enabled): escape "mongrelkv:" spoofs.
    if (const auto * cs = root.get("cache_salt"); cs && cs->kind != tqllm::Json::Null) {
        if (cs->kind != tqllm::Json::String || cs->str.empty() || cs->str.size() > 1024u) {
            req.error = "cache_salt must be a non-empty string up to 1024 bytes";
            return false;
        }
        req.cache_salt = tqllm::mongrelkv_escape_standard_cache_salt(cs->str);
    }

    // Fast path: zero overhead when both "mongrel_kv" and "mongrel_kv_page_handle" are absent or null.
    if (!has_mk_field) return true;

    if (mk && mk->kind != tqllm::Json::Null && mk->kind != tqllm::Json::Object) {
        req.error = "mongrel_kv_invalid: mongrel_kv must be a JSON object";
        return false;
    }
    if (has_top_handle && top_handle->kind != tqllm::Json::String) {
        req.error = "mongrel_kv_invalid: mongrel_kv_page_handle must be a string";
        return false;
    }
    if (!req.batch_prompts.empty() || !req.readouts.empty()) {
        req.error = "mongrel_kv_invalid: mongrel_kv cannot be combined with batch_prompts or readouts";
        return false;
    }
    // Fail closed when live LoRA adapters or non-base tqSense modes are requested with MongrelKV.
    bool has_live_lora = false;
    for (float s : req.lora) {
        if (s != 0.0f) { has_live_lora = true; break; }
    }
    if (const auto * lr = root.get("lora"); lr && lr->kind != tqllm::Json::Null) {
        if (lr->kind != tqllm::Json::Array || !lr->arr.empty()) has_live_lora = true;
    }
    if (const auto * md = root.get("mode"); md && md->kind == tqllm::Json::String && !md->str.empty() && md->str != "base") {
        has_live_lora = true;
    }
    if (has_live_lora) {
        req.error = "mongrel_kv_security_error: runtime LoRA / non-base mode cannot be combined with MongrelKV";
        return false;
    }

    static const std::set<std::string> kAllowedMkKeys = {
        "page_path", "page_handle", "manifest_path", "raw_path",
        "page_base64", "manifest_json", "raw_base64",
        "pos_offset", "captured_token_origin",
        "expected_crc32", "expected_sha256",
        "system_prompt_sha256", "base_fingerprint", "tenant_id"
    };
    if (mk && mk->kind == tqllm::Json::Object) {
        for (const auto & [k, v] : mk->obj) {
            (void)v;
            if (kAllowedMkKeys.find(k) == kAllowedMkKeys.end()) {
                req.error = "mongrel_kv_invalid: unknown mongrel_kv field '" + k + "'";
                return false;
            }
        }
    }

    tqllm::MongrelKvLoadRequest mk_req;
    mk_req.is_completions_endpoint = !chat_endpoint;
    mk_req.enable_thinking =
        mk_explicit_thinking || req.thinking || req.thinking_budget > 0 || req.auto_budget;
    mk_req.has_multimodal = !req.images.empty() || mongrelkv_json_has_multimodal(root);

    auto read_opt_str = [&](const char * field, std::string & out) -> bool {
        if (!mk || mk->kind != tqllm::Json::Object) return true;
        const auto * f = mk->get(field);
        if (!f || f->kind == tqllm::Json::Null) return true;
        if (f->kind != tqllm::Json::String) {
            req.error = std::string("mongrel_kv_invalid: mongrel_kv.") + field + " must be a string";
            return false;
        }
        out = f->str;
        return true;
    };
    auto read_opt_u32 = [&](const char * field, std::optional<uint32_t> & out) -> bool {
        if (!mk || mk->kind != tqllm::Json::Object) return true;
        const auto * f = mk->get(field);
        if (!f || f->kind == tqllm::Json::Null) return true;
        if (f->kind != tqllm::Json::Number || !std::isfinite(f->num) || f->num < 0.0 ||
            f->num > 4294967295.0 || std::floor(f->num) != f->num) {
            req.error = std::string("mongrel_kv_invalid: mongrel_kv.") + field + " must be a uint32";
            return false;
        }
        out = static_cast<uint32_t>(f->num);
        return true;
    };

    std::string page_handle = has_top_handle ? top_handle->str : std::string{};
    std::string nested_handle;
    if (!read_opt_str("page_handle", nested_handle)) return false;
    if (!nested_handle.empty()) {
        if (!page_handle.empty() && page_handle != nested_handle) {
            req.error = "mongrel_kv_invalid: conflicting mongrel_kv_page_handle and mongrel_kv.page_handle";
            return false;
        }
        page_handle = nested_handle;
    }

    if (!read_opt_str("page_path", mk_req.page_path)) return false;
    if (!read_opt_str("manifest_path", mk_req.manifest_path)) return false;
    if (!read_opt_str("raw_path", mk_req.raw_path)) return false;
    if (!read_opt_str("expected_sha256", mk_req.expected_sha256)) return false;
    if (!read_opt_str("system_prompt_sha256", mk_req.request_system_prompt_sha256)) return false;
    if (!read_opt_str("base_fingerprint", mk_req.request_base_fingerprint)) return false;
    if (!read_opt_str("tenant_id", mk_req.tenant_id)) return false;

    if (!header_tenant_id.empty()) {
        if (!mk_req.tenant_id.empty() && mk_req.tenant_id != header_tenant_id) {
            req.error = "mongrel_kv_security_error: X-Tenant-Id header conflicts with mongrel_kv.tenant_id";
            return false;
        }
        mk_req.tenant_id = header_tenant_id;
    }

    std::optional<uint32_t> pos_off;
    if (!read_opt_u32("pos_offset", pos_off)) return false;
    mk_req.pos_offset = pos_off.value_or(0u);
    if (!read_opt_u32("captured_token_origin", mk_req.captured_token_origin)) return false;
    if (!read_opt_u32("expected_crc32", mk_req.expected_crc32)) return false;

    if (const auto * pb = (mk && mk->kind == tqllm::Json::Object) ? mk->get("page_base64") : nullptr;
        pb && pb->kind != tqllm::Json::Null) {
        if (pb->kind != tqllm::Json::String) {
            req.error = "mongrel_kv_invalid: mongrel_kv.page_base64 must be a string";
            return false;
        }
        if (!mk_cfg.allow_inline_pages) {
            req.error = "mongrel_kv_disabled: inline MongrelKV payloads are disabled by policy";
            return false;
        }
        tqllm::MongrelKvResolvedLimits limits{};
        if (const auto lerr = tqllm::mongrelkv_resolve_effective_limits(mk_cfg, limits); !lerr.ok()) {
            req.error = lerr.code + ": " + lerr.message;
            return false;
        }
        auto decoded = std::make_shared<std::vector<uint8_t>>();
        const auto derr = tqllm::mongrelkv_base64_decode_bounded(
            pb->str, limits.inline_bytes, *decoded, limits.inline_source);
        if (!derr.ok()) {
            req.error = derr.code + ": " + derr.message;
            return false;
        }
        mk_req.has_inline_page = true;
        mk_req.shared_inline_page_bytes = std::move(decoded);
    }
    if (!page_handle.empty()) {
        if (!mk_req.page_path.empty() || mk_req.has_inline_page) {
            req.error = "mongrel_kv_invalid: specify only one of page_path, page_base64, or page_handle";
            return false;
        }
        if (!mk_cfg.allow_inline_pages) {
            req.error = "mongrel_kv_disabled: resident MongrelKV page cache requires --allow-mongrel-kv-inline";
            return false;
        }
        MongrelKvPageStore::Entry entry;
        if (!mongrelkv_page_store().lookup(mk_req.tenant_id, page_handle, entry) || !entry.wire_bytes) {
            req.error = "mongrel_kv_security_error: unknown or unauthorized MongrelKV page handle";
            return false;
        }
        mk_req.has_inline_page = true;
        mk_req.shared_inline_page_bytes = std::move(entry.wire_bytes.ptr);
        mk_req.preverified_page_meta = tqllm::MongrelKvLoadRequest::PreverifiedPageMeta{
            entry.fmt_enum, entry.n_tokens, entry.crc32, entry.sha256};
    }
    if (const auto * mj = (mk && mk->kind == tqllm::Json::Object) ? mk->get("manifest_json") : nullptr;
        mj && mj->kind != tqllm::Json::Null) {
        if (mj->kind != tqllm::Json::String) {
            req.error = "mongrel_kv_invalid: mongrel_kv.manifest_json must be a string";
            return false;
        }
        mk_req.has_inline_manifest = true;
        mk_req.inline_manifest_json = mj->str;
    }
    if (const auto * rb = (mk && mk->kind == tqllm::Json::Object) ? mk->get("raw_base64") : nullptr;
        rb && rb->kind != tqllm::Json::Null) {
        if (rb->kind != tqllm::Json::String) {
            req.error = "mongrel_kv_invalid: mongrel_kv.raw_base64 must be a string";
            return false;
        }
        tqllm::MongrelKvResolvedLimits limits{};
        if (const auto lerr = tqllm::mongrelkv_resolve_effective_limits(mk_cfg, limits); !lerr.ok()) {
            req.error = lerr.code + ": " + lerr.message;
            return false;
        }
        const auto derr = tqllm::mongrelkv_base64_decode_bounded(
            rb->str, limits.inline_bytes, mk_req.inline_raw_bytes, limits.inline_source);
        if (!derr.ok()) {
            req.error = derr.code + ": " + derr.message;
            return false;
        }
        mk_req.has_inline_raw = true;
    }

    // Always bind the effective HTTP system prompt (defaulting to "" when omitted) on
    // chat endpoints so omitting a system message can never skip manifest verification
    // or trust a caller-spoofed mongrel_kv.system_prompt_sha256.
    if (chat_endpoint) {
        std::string sys_combined;
        bool found_sys = false;
        if (const auto * msgs = root.get("messages"); msgs && msgs->kind == tqllm::Json::Array) {
            for (const auto & m : msgs->arr) {
                if (m.kind != tqllm::Json::Object) continue;
                const auto * r = m.get("role");
                if (!r || r->kind != tqllm::Json::String || (r->str != "system" && r->str != "developer")) continue;
                const auto * c = m.get("content");
                if (!c) {
                    req.error = "mongrel_kv_security_error: malformed system message content";
                    return false;
                }
                std::string piece;
                if (c->kind == tqllm::Json::String) {
                    piece = c->str;
                } else if (c->kind == tqllm::Json::Array) {
                    for (const auto & part : c->arr) {
                        if (part.kind != tqllm::Json::Object) {
                            req.error = "mongrel_kv_security_error: malformed non-object system content block";
                            return false;
                        }
                        const auto * pt = part.get("type");
                        const auto * tx = part.get("text");
                        if (!pt || pt->kind != tqllm::Json::String || pt->str != "text" ||
                            !tx || tx->kind != tqllm::Json::String) {
                            req.error = "mongrel_kv_security_error: non-text system content block forbidden with MongrelKV";
                            return false;
                        }
                        piece += tx->str;
                    }
                } else {
                    req.error = "mongrel_kv_security_error: non-string/non-array system content forbidden with MongrelKV";
                    return false;
                }
                if (found_sys) sys_combined += "\n\n";
                sys_combined += piece;
                found_sys = true;
            }
        }
        mk_req.has_observed_system_prompt = true;
        mk_req.observed_system_prompt = found_sys ? std::move(sys_combined) : server_system;
    }

    tqllm::MongrelKvVerifiedPage verified;
    const auto verr = tqllm::load_and_verify_mongrel_kv(mk_cfg, mk_req, verified, host_cache);
    if (!verr.ok()) {
        req.error = verr.code + ": " + verr.message;
        return false;
    }
    req.cache_salt = verified.isolation_salt;
    req.mongrel_kv = std::move(verified);
    return true;
#endif
}

#if TQLLM_ENABLE_MONGRELKV
// Validate a single relative filename (no directory separators, traversal, or control characters).
inline bool mongrelkv_valid_export_filename(const std::string & name) {
    if (name.empty() || name.size() > 128u || name == "." || name == "..") return false;
    if (name.front() == '.') return false;
    for (unsigned char c : name) {
        if (!(std::isalnum(c) || c == '_' || c == '-' || c == '.')) return false;
    }
    return true;
}

// Atomically write an exported MongrelKV page directly inside an allowlisted directory (no symlinks).
// Closes and verifies the written file BEFORE clearing the owning host cache.
inline std::string mongrelkv_write_confined_page(
    const std::string & allowed_dir,
    const std::string & filename,
    const std::vector<uint8_t> & bytes,
    tqllm::MongrelKvHostCache * host_cache = nullptr,
    size_t max_bytes = 0u,
    tqllm::MongrelKvLimitSource limit_source = tqllm::MongrelKvLimitSource::ConfigDisk) {
    if (!mongrelkv_valid_export_filename(filename)) {
        return "mongrel_kv_invalid: output_path must be a simple filename (alphanumeric, '_', '-', '.')";
    }
    if (bytes.empty()) return "mongrel_kv_invalid: exported page is empty";
    size_t eff_max = 0u;
    bool env_used = false;
    if (const auto lerr = tqllm::mongrelkv_resolve_max_blob_bytes(eff_max, &env_used); !lerr.ok()) {
        return lerr.code + ": " + lerr.message;
    }
    tqllm::MongrelKvLimitSource eff_source = env_used ? tqllm::MongrelKvLimitSource::Env
                                                      : tqllm::MongrelKvLimitSource::Default;
    if (max_bytes > 0u) {
        if (max_bytes > tqllm::kMongrelKvHardMaxPageBytes) {
            return "mongrel_kv_invalid: --mongrel-kv-max-page-bytes must be between 1 and " +
                   std::to_string(tqllm::kMongrelKvHardMaxPageBytes);
        }
        eff_max = max_bytes;
        eff_source = limit_source;
    }
    if (bytes.size() > eff_max) {
        std::string msg = "mongrel_kv_security_error: MongrelKV disk wire blob size " +
                          std::to_string(bytes.size()) + " exceeds " + std::to_string(eff_max) + " bytes";
        if (bytes.size() > tqllm::kMongrelKvHardMaxPageBytes) {
            msg += " (exceeds hard maximum " + std::to_string(tqllm::kMongrelKvHardMaxPageBytes) +
                   " bytes; increasing the configurable limit cannot help)";
        } else if (eff_source == tqllm::MongrelKvLimitSource::ConfigDisk) {
            msg += " (set --mongrel-kv-max-page-bytes to at least " + std::to_string(bytes.size()) + ")";
        } else if (eff_source == tqllm::MongrelKvLimitSource::ConfigInline) {
            msg += " (set max_inline_bytes to at least " + std::to_string(bytes.size()) + ")";
        } else if (eff_source == tqllm::MongrelKvLimitSource::Env ||
                   eff_source == tqllm::MongrelKvLimitSource::Default) {
            msg += " (set MONGRELKV_MAX_BLOB_BYTES to at least " + std::to_string(bytes.size()) + ")";
        } else {
            msg += " (raise the configured blob ceiling to at least " + std::to_string(bytes.size()) + ")";
        }
        return msg;
    }
#if !defined(_WIN32)
    struct stat st_root{};
    if (::lstat(allowed_dir.c_str(), &st_root) != 0 || !S_ISDIR(st_root.st_mode)) {
        return "mongrel_kv_security_error: allowlisted export directory is unavailable or a symlink";
    }
    const int dirfd = ::open(allowed_dir.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    if (dirfd < 0) return "mongrel_kv_security_error: cannot open allowlisted export directory";
    static std::atomic<uint64_t> seq{0};
    const std::string tmp_name = ".mk_export_" + std::to_string(static_cast<unsigned long long>(::getpid())) +
                                 "_" + std::to_string(static_cast<unsigned long long>(++seq)) + ".tmp";
    const int fd = ::openat(dirfd, tmp_name.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (fd < 0) {
        ::close(dirfd);
        return "mongrel_kv_security_error: cannot create temporary export file";
    }
    size_t written = 0;
    while (written < bytes.size()) {
        const ssize_t n = ::write(fd, bytes.data() + written, bytes.size() - written);
        if (n < 0) {
            if (errno == EINTR) continue;
            ::close(fd);
            ::unlinkat(dirfd, tmp_name.c_str(), 0);
            ::close(dirfd);
            return "mongrel_kv_io_error: write failed while exporting page";
        }
        written += static_cast<size_t>(n);
    }
    struct stat st_out{};
    const int fsync_rc = ::fsync(fd);
    const int fstat_rc = (fsync_rc == 0) ? ::fstat(fd, &st_out) : -1;
    const int close_rc = ::close(fd);
    const bool size_ok = (fstat_rc == 0) && S_ISREG(st_out.st_mode) &&
                         st_out.st_size >= 0 && static_cast<uint64_t>(st_out.st_size) == bytes.size();
    if (fsync_rc != 0 || close_rc != 0 || !size_ok ||
        ::renameat(dirfd, tmp_name.c_str(), dirfd, filename.c_str()) != 0) {
        ::unlinkat(dirfd, tmp_name.c_str(), 0);
        ::close(dirfd);
        return "mongrel_kv_io_error: atomic publish failed while exporting page";
    }
    (void) ::fsync(dirfd);
    ::close(dirfd);
    if (host_cache) host_cache->invalidate();
    return {};
#else
    const std::filesystem::path root(allowed_dir);
    std::error_code ec;
    if (std::filesystem::is_symlink(root, ec) || !std::filesystem::is_directory(root, ec)) {
        return "mongrel_kv_security_error: allowlisted export directory is unavailable or a symlink";
    }
    const std::filesystem::path dst = root / filename;
    if (std::filesystem::is_symlink(dst, ec)) {
        return "mongrel_kv_security_error: refusing to overwrite symlink";
    }
    {
        std::ofstream out(dst, std::ios::binary | std::ios::trunc);
        if (!out) return "mongrel_kv_io_error: cannot open export output file";
        out.write(reinterpret_cast<const char *>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        out.flush();
        out.close();
        if (!out) return "mongrel_kv_io_error: write/close failed while exporting page";
    }
    const auto written_size = std::filesystem::file_size(dst, ec);
    if (ec || written_size != bytes.size()) {
        return "mongrel_kv_io_error: written export file size verification failed";
    }
    if (host_cache) host_cache->invalidate();
    return {};
#endif
}

struct MongrelKvExportSpec {
    std::vector<uint32_t> tokens;
    tqllm::MongrelKvExportOptions opts;
    std::string quant_name = "int4";
    std::string scope_name = "global_only";
    std::string output_path;
    std::string handle;
    std::string tenant_id;
};

// Parse POST /v1/mongrelkv/export JSON request body (pure parsing/tokenization, no GPU work).
template <typename TokenizerT, typename RenderFn>
inline std::string mongrelkv_parse_export_request(
    const std::string & body,
    const tqllm::MongrelKvConfig & mk_cfg,
    const std::string & header_tenant_id,
    const TokenizerT & tokenizer,
    RenderFn && render_messages,
    MongrelKvExportSpec & out) {
    out = MongrelKvExportSpec{};
    const auto root = tqllm::parse_json(body);
    if (root.kind != tqllm::Json::Object) return "request body must be a JSON object";

    const auto * q_fld = root.get("quant");
    if (q_fld && q_fld->kind != tqllm::Json::Null) {
        if (q_fld->kind != tqllm::Json::String) return "mongrel_kv_invalid: quant must be a string";
        const std::string q = mongrelkv_lower_ascii(q_fld->str);
        if (q == "bf16") { out.opts.quant = tqllm::MongrelKvQuant::Bf16; out.quant_name = "bf16"; }
        else if (q == "int8" || q == "int8_g32") { out.opts.quant = tqllm::MongrelKvQuant::Int8Group32; out.quant_name = "int8"; }
        else if (q == "int4" || q == "int4_g32") { out.opts.quant = tqllm::MongrelKvQuant::Int4Group32; out.quant_name = "int4"; }
        else return "mongrel_kv_invalid: quant must be bf16, int8, or int4";
    }
    const auto * sc_fld = root.get("scope");
    if (sc_fld && sc_fld->kind != tqllm::Json::Null) {
        if (sc_fld->kind != tqllm::Json::String) return "mongrel_kv_invalid: scope must be a string";
        const std::string sc = mongrelkv_lower_ascii(sc_fld->str);
        if (sc == "global_only") { out.opts.global_only = true; out.scope_name = "global_only"; }
        else if (sc == "full") { out.opts.global_only = false; out.scope_name = "full"; }
        else return "mongrel_kv_invalid: scope must be global_only or full";
    }
    if (const auto * op = root.get("output_path"); op && op->kind != tqllm::Json::Null) {
        if (op->kind != tqllm::Json::String) return "mongrel_kv_invalid: output_path must be a string";
        out.output_path = op->str;
    }
    if (const auto * h = root.get("handle"); h && h->kind != tqllm::Json::Null) {
        if (h->kind != tqllm::Json::String) return "mongrel_kv_invalid: handle must be a string";
        out.handle = h->str;
    }
    if (const auto * t = root.get("tenant_id"); t && t->kind != tqllm::Json::Null) {
        if (t->kind != tqllm::Json::String) return "mongrel_kv_invalid: tenant_id must be a string";
        out.tenant_id = t->str;
    }
    if (!header_tenant_id.empty()) {
        if (!out.tenant_id.empty() && out.tenant_id != header_tenant_id) {
            return "mongrel_kv_security_error: X-Tenant-Id header conflicts with tenant_id";
        }
        out.tenant_id = header_tenant_id;
    }
    const bool to_disk = !out.output_path.empty();
    const bool to_store = !out.handle.empty();
    if (to_disk == to_store) {
        return "mongrel_kv_invalid: specify exactly one of output_path or handle";
    }
    if (to_disk) {
        if (!mk_cfg.allow_export || mk_cfg.allowed_page_dirs.empty()) {
            return "mongrel_kv_disabled: disk export requires --enable-mongrel-kv-dir and --allow-mongrel-kv-export";
        }
        if (!mongrelkv_valid_export_filename(out.output_path)) {
            return "mongrel_kv_invalid: output_path must be a simple filename inside --enable-mongrel-kv-dir";
        }
    } else if (!mk_cfg.allow_inline_pages) {
        return "mongrel_kv_disabled: handle export requires --allow-mongrel-kv-inline";
    }
    tqllm::MongrelKvResolvedLimits resolved_limits{};
    if (const auto lerr = tqllm::mongrelkv_resolve_effective_limits(mk_cfg, resolved_limits); !lerr.ok()) {
        return lerr.code + ": " + lerr.message;
    }
    out.opts.inline_target = !to_disk;
    out.opts.limits = resolved_limits;

    const auto * pids = root.get("prompt_ids");
    const auto * ptxt = root.get("prompt");
    const auto * msgs = root.get("messages");
    const int n_inputs = (pids && pids->kind != tqllm::Json::Null ? 1 : 0) +
                         (ptxt && ptxt->kind != tqllm::Json::Null ? 1 : 0) +
                         (msgs && msgs->kind != tqllm::Json::Null ? 1 : 0);
    if (n_inputs != 1) {
        return "mongrel_kv_invalid: specify exactly one of prompt, messages, or prompt_ids";
    }
    if (pids && pids->kind != tqllm::Json::Null) {
        if (pids->kind != tqllm::Json::Array || pids->arr.empty()) {
            return "mongrel_kv_invalid: prompt_ids must be a non-empty uint32 array";
        }
        out.tokens.reserve(pids->arr.size());
        for (const auto & v : pids->arr) {
            if (v.kind != tqllm::Json::Number || !std::isfinite(v.num) || v.num < 0.0 ||
                v.num > 4294967295.0 || std::floor(v.num) != v.num) {
                return "mongrel_kv_invalid: prompt_ids entries must be uint32 integers";
            }
            out.tokens.push_back(static_cast<uint32_t>(v.num));
        }
    } else if (ptxt && ptxt->kind != tqllm::Json::Null) {
        if (ptxt->kind != tqllm::Json::String || ptxt->str.empty()) {
            return "mongrel_kv_invalid: prompt must be a non-empty string";
        }
        out.tokens = tokenizer.encode(ptxt->str);
        if (tokenizer.add_bos() && tokenizer.bos_id() != ~0u &&
            (out.tokens.empty() || out.tokens.front() != tokenizer.bos_id())) {
            out.tokens.insert(out.tokens.begin(), tokenizer.bos_id());
        }
    } else {
        std::string rerr;
        out.tokens = render_messages(*msgs, rerr);
        if (!rerr.empty()) return rerr;
    }
    if (out.tokens.empty()) return "mongrel_kv_invalid: input tokenized to an empty sequence";
    return {};
}
#endif

}  // namespace tqserve
