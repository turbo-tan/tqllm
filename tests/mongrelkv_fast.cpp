// Fast-load parity of test-mongrelkv: CRC32, SHA-256, direct-to-BF16, chunked RoPE, hybrid pages, rejection.

#include "mongrelkv_test.hpp"
#include "mongrelkv.hpp"
#include "mongrelkv_fast.hpp"
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#pragma GCC diagnostic ignored "-Wmisleading-indentation"
#endif
#include "tools/serve/session.hpp"
#include "tools/serve/api_adapters.hpp"
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#if !defined(_WIN32)
#include <unistd.h>
#endif

namespace fs = std::filesystem;
using namespace tqllm;

// ---- Test 9: Fast-load bit-exact parity (CRC32, SHA-256, direct-to-BF16, chunked RoPE, hybrid, rejection) ----
void test_fast_load_parity_and_rejection() {
    // 9a. CRC32 & SHA-256 bit-exact parity vs canonical <mongrelkv.h> (lengths 0..257, streaming, 3 MiB parallel).
    {
        std::mt19937 rng(1337u);
        std::vector<uint8_t> buf(300u);
        for (auto & b : buf) b = static_cast<uint8_t>(rng() & 0xFFu);
        for (size_t len = 0; len <= 257u; ++len) {
            const uint8_t * ptr = buf.data() + (len % 16u);
            const size_t split = len / 3u;
            const uint32_t ref_crc = mk_crc32(ptr, len);
            CHECK(mk_fast::crc32(ptr, len) == ref_crc && mk_fast::crc32_scalar_update(0u, ptr, len) == ref_crc &&
                  mk_fast::crc32_update(mk_fast::crc32_update(0x12345678u, ptr, split), ptr + split, len - split) ==
                      mk_crc32_update(0x12345678u, ptr, len), "CRC32 mismatch at len=%zu", len);
            uint8_t r_sha[MK_SHA256_BYTES], f_sha[MK_SHA256_BYTES], sc_sha[MK_SHA256_BYTES], st_sha[MK_SHA256_BYTES];
            mk_sha256(ptr, len, r_sha); mk_fast::sha256(ptr, len, f_sha); mk_fast::sha256_scalar(ptr, len, sc_sha);
            mk_fast::Sha256 sctx; sctx.update(ptr, split); sctx.update(ptr + split, len - split); sctx.final(st_sha);
            CHECK(std::memcmp(f_sha, r_sha, MK_SHA256_BYTES) == 0 && std::memcmp(sc_sha, r_sha, MK_SHA256_BYTES) == 0 &&
                  std::memcmp(st_sha, r_sha, MK_SHA256_BYTES) == 0, "SHA-256 mismatch at len=%zu", len);
        }
        std::vector<uint8_t> big(3u * 1024u * 1024u + 19u);
        for (size_t i = 0; i < big.size(); ++i) big[i] = static_cast<uint8_t>((i * 131u + 7u) & 0xFFu);
        uint32_t got_crc = 0u; uint8_t got_sha[MK_SHA256_BYTES], ref_sha[MK_SHA256_BYTES];
        mk_fast::crc32_and_sha256(big.data(), big.size(), got_crc, got_sha); mk_sha256(big.data(), big.size(), ref_sha);
        CHECK(got_crc == mk_crc32(big.data(), big.size()) && std::memcmp(got_sha, ref_sha, MK_SHA256_BYTES) == 0, "3 MiB CRC32/SHA-256");
    }

    // 9b. Exhaustive F16 scale bit-pattern parity (all 65,536 uint16 values) SIMD vs scalar INT4->BF16.
    {
        uint8_t packed[16];
        for (size_t b = 0; b < 16u; ++b) packed[b] = static_cast<uint8_t>(((b * 3u + 1u) & 0x0Fu) | (((15u - b) & 0x0Fu) << 4u));
        uint16_t out_fast[32], out_scalar[32];
        for (uint32_t s = 0; s < 65536u; ++s) {
            const uint8_t s_le[2] = {static_cast<uint8_t>(s & 0xFFu), static_cast<uint8_t>((s >> 8u) & 0xFFu)};
            const mk_status_t st_f = mk_fast::mkkv_dequant_to_bf16(packed, 16u, s_le, 2u, MK_MKKV_QUANT_INT4_G32, 32u, out_fast, false);
            const mk_status_t st_s = mk_fast::mkkv_dequant_to_bf16_scalar(packed, 16u, s_le, 2u, MK_MKKV_QUANT_INT4_G32, 32u, out_scalar);
            const bool bad = ((s & 0x7C00u) == 0x7C00u);
            CHECK(st_f == st_s && (bad ? (st_f == MK_ERR_NON_FINITE) : (st_f == MK_OK)), "F16 scale status at 0x%04x", s);
            if (!bad && st_f == MK_OK) CHECK(std::memcmp(out_fast, out_scalar, sizeof(out_fast)) == 0, "F16 scale bits at 0x%04x", s);
        }
    }

    const uint16_t kGlayers[4] = {5u, 11u, 17u, 23u};
    auto build_mkkv = [&](uint32_t n_tok, uint16_t n_heads, uint32_t hdim, bool v2_mix, MongrelKvQuant q, bool half_zero) {
        const size_t n_el = static_cast<size_t>(n_tok) * n_heads * hdim;
        std::vector<MkkvExportLayer> ex(4);
        for (size_t li = 0; li < 4u; ++li) {
            ex[li].layer_id = kGlayers[li]; ex[li].is_global = true; ex[li].head_dim = hdim;
            ex[li].quant = v2_mix ? (li == 3u ? MongrelKvQuant::Int8Group32 : (li == 0u ? MongrelKvQuant::Bf16 : MongrelKvQuant::Int4Group32)) : q;
            ex[li].k_f32.assign(n_el, 0.0f); ex[li].v_f32.assign(n_el, 0.0f);
            const size_t lim = half_zero ? (n_el / 2u) : n_el;
            for (size_t i = 0; i < lim; ++i) {
                const float v = std::sin(static_cast<float>(i + li * 31u) * 0.013f) * 3.5f;
                ex[li].k_f32[i] = v; ex[li].v_f32[i] = -v * 0.5f;
            }
        }
        std::vector<uint8_t> wire;
        CHECK(encode_mkkv_page(4u, v2_mix, q, n_tok, n_heads, ex, false, wire).ok(), "encode_mkkv_page failed");
        return wire;
    };

    // 9c. Bit-exact Bf16Direct parity vs vendored <mongrelkv.h> oracle + FullHostF32AndBf16 (BF16, INT8, INT4, v2 mixed).
    {
        constexpr uint16_t kHeads = 2u; constexpr uint32_t kDim = 256u;
        MkkvTargetContract contract; contract.context_length = 4096u;
        for (uint16_t lid : kGlayers) {
            contract.layers.push_back({lid, true, true, kHeads, kDim, MongrelKvRopeStyle::Gemma4Proportional, 64u, 1000000.0, 1.0, false, 0.0, {}});
        }
        auto check_mode = [&](uint32_t n_tokens, bool v2_mixed, MongrelKvQuant q, uint32_t pos_offset) {
            const size_t n_el = static_cast<size_t>(n_tokens) * kHeads * kDim;
            const std::vector<uint8_t> wire = build_mkkv(n_tokens, kHeads, kDim, v2_mixed, q, false);
            MongrelKvConfig cfg = MongrelKvConfig::disabled(); cfg.allow_inline_pages = true;
            MongrelKvLoadRequest lr; lr.has_inline_page = true; lr.inline_page_bytes = wire; lr.pos_offset = pos_offset;
            MongrelKvVerifiedPage vp;
            CHECK(load_and_verify_mongrel_kv(cfg, lr, vp).ok(), "load_and_verify failed");
            MkkvHydrationPlan ref_p, fast_p;
            CHECK(plan_mkkv_hydration(vp, contract, ref_p, MongrelKvStageMode::FullHostF32AndBf16).ok() &&
                  plan_mkkv_hydration(vp, contract, fast_p, MongrelKvStageMode::Bf16Direct).ok() &&
                  fast_p.layers.size() == ref_p.layers.size(), "plan hydration failed");
            // Independent oracle via vendored <mongrelkv.h>: mk_mkkv_parse + mk_mkkv_dequantize_layer + mk_f32_to_bf16_finite.
            mk_mkkv_page_t orig{};
            CHECK(mk_mkkv_parse(wire.data(), wire.size(), 0, &orig) == MK_OK && orig.n_layers == fast_p.layers.size(), "mk_mkkv_parse failed");
            mk_rope_params_t rp{}; rp.style = MK_ROPE_PROPORTIONAL; rp.head_dim = kDim; rp.rope_dim = 64u; rp.rope_base = 1000000.0; rp.freq_scale = 1.0;
            std::vector<float> ok(n_el), ov(n_el); std::vector<uint16_t> ok_bf(n_el), ov_bf(n_el);
            for (size_t li = 0; li < ref_p.layers.size(); ++li) {
                const auto & r = ref_p.layers[li]; const auto & f = fast_p.layers[li];
                CHECK(mk_mkkv_dequantize_layer(&orig, li, ok.data(), ov.data(), n_el) == MK_OK, "oracle dequant failed");
                if (pos_offset > 0u) CHECK(mk_rope_rebase_keys_f32_checked(ok.data(), n_el, static_cast<size_t>(n_tokens) * kHeads, pos_offset, &rp) == MK_OK, "oracle rope");
                for (size_t i = 0; i < n_el; ++i) CHECK(mk_f32_to_bf16_finite(ok[i], &ok_bf[i]) == MK_OK && mk_f32_to_bf16_finite(ov[i], &ov_bf[i]) == MK_OK, "oracle bf16");
                CHECK(f.k_f32.empty() && f.v_f32.empty() && f.k_bf16_bytes() == n_el * 2u && f.v_bf16_bytes() == n_el * 2u, "Bf16Direct metadata");
                CHECK(std::memcmp(f.k_bf16_raw(), r.k_bf16.data(), n_el * 2u) == 0 && std::memcmp(f.v_bf16_raw(), r.v_bf16.data(), n_el * 2u) == 0 &&
                      std::memcmp(f.k_bf16_raw(), ok_bf.data(), n_el * 2u) == 0 && std::memcmp(f.v_bf16_raw(), ov_bf.data(), n_el * 2u) == 0,
                      "Bf16Direct bit-exact mismatch layer=%zu pos_off=%u", li, pos_offset);
                const bool is_bf16 = (!v2_mixed && q == MongrelKvQuant::Bf16) || (v2_mixed && li == 0u);
                if (is_bf16 && pos_offset == 0u) CHECK(f.k_bf16.empty() && f.v_bf16.empty() && f.k_bf16_view && f.v_bf16_view, "BF16 zero-copy");
                if (is_bf16 && pos_offset > 0u) CHECK(f.v_bf16.empty() && f.v_bf16_view, "BF16 pos>0 V zero-copy");
            }
            mk_mkkv_page_free(&orig);
            if (vp.page_size() >= (1u << 20)) {
                MongrelKvVerifiedPage bad = vp; bad.page_bytes[bad.page_bytes.size() / 2u] ^= 0x80u;
                MkkvHydrationPlan bad_plan;
                const auto berr = plan_mkkv_hydration(bad, contract, bad_plan, MongrelKvStageMode::Bf16Direct);
                CHECK(!berr.ok() && berr.kind == MongrelKvErrorKind::Security, "tampered >1 MiB page must fail closed Security");
            }
        };
        for (uint32_t off : {0u, 64u}) {
            check_mode(16u, false, MongrelKvQuant::Bf16, off); check_mode(16u, false, MongrelKvQuant::Int8Group32, off);
            check_mode(16u, false, MongrelKvQuant::Int4Group32, off); check_mode(16u, true, MongrelKvQuant::Int4Group32, off);
        }
        check_mode(300u, false, MongrelKvQuant::Bf16, 0u);
        check_mode(1024u, false, MongrelKvQuant::Int4Group32, 0u);
        check_mode(512u, true, MongrelKvQuant::Int4Group32, 0u);
    }

    // 9d. Non-finite / invalid-quant rejection parity & hybrid F16/Q8_0 Bf16Direct parity.
    {
        for (uint16_t bad_bf : {uint16_t(0x7F80u), uint16_t(0xFF80u), uint16_t(0x7FC0u), uint16_t(0x7F81u)}) {
            std::vector<uint8_t> raw(64u, 0u);
            raw[34] = static_cast<uint8_t>(bad_bf & 0xFFu); raw[35] = static_cast<uint8_t>((bad_bf >> 8u) & 0xFFu);
            uint16_t dst[32];
            CHECK(mk_fast::mkkv_validate_finite_tensor(raw.data(), raw.size(), nullptr, 0u, MK_MKKV_QUANT_BF16, false) == MK_ERR_NON_FINITE &&
                  mk_fast::mkkv_dequant_to_bf16(raw.data(), raw.size(), nullptr, 0u, MK_MKKV_QUANT_BF16, 32u, dst, false) == MK_ERR_NON_FINITE,
                  "BF16 must reject 0x%04x", bad_bf);
        }
        uint8_t q[32]{}; uint16_t dst[32];
        const uint8_t s_inf[2] = {0x00u, 0x7Cu}, s_neg[2] = {0x00u, 0xBCu}, s_zero[2] = {0x00u, 0x00u}, s_one[2] = {0x00u, 0x3Cu};
        CHECK(mk_fast::mkkv_dequant_to_bf16(q, 32u, s_inf, 2u, MK_MKKV_QUANT_INT8_G32, 32u, dst, false) == MK_ERR_NON_FINITE, "INT8 Inf scale");
        CHECK(mk_fast::mkkv_dequant_to_bf16(q, 32u, s_neg, 2u, MK_MKKV_QUANT_INT8_G32, 32u, dst, false) == MK_ERR_BAD_QUANT, "INT8 neg scale");
        q[7] = 1u;
        CHECK(mk_fast::mkkv_dequant_to_bf16(q, 32u, s_zero, 2u, MK_MKKV_QUANT_INT8_G32, 32u, dst, false) == MK_ERR_BAD_QUANT, "INT8 zero scale");
        q[7] = 0x80u;
        CHECK(mk_fast::mkkv_dequant_to_bf16(q, 32u, s_one, 2u, MK_MKKV_QUANT_INT8_G32, 32u, dst, false) == MK_ERR_BAD_QUANT, "INT8_MIN");
        for (uint32_t u : {0x7F800000u, 0xFF800000u, 0x7FC00000u, 0xFFFFFFFFu, 0x7F7FFFFFu, 0xFF7FFFFFu}) {
            float f[16]{}; std::memcpy(&f[9], &u, sizeof(float));
            CHECK(mk_fast::f32_to_bf16_checked(f, 16u, dst) == MK_ERR_NON_FINITE, "f32_to_bf16 must reject 0x%08x", u);
        }
        ChspTargetContract cc{true, 256u, 1u, 1u, 32u, 4u, 2u, 8u, 8u, 2u, 64u, 0u, "MA"};
        ChspHydrationPlan src; src.n_pos = 4u; src.tmax = 256u;
        src.mamba_layers.push_back({0u, std::vector<float>(3u * 32u, 0.25f), std::vector<float>(2u * 8u * 8u, -0.25f)});
        ChspStagedAttnLayer al; al.k_f32.resize(4u * 2u * 64u); al.v_f32.resize(4u * 2u * 64u);
        for (size_t i = 0; i < al.k_f32.size(); ++i) {
            al.k_f32[i] = std::cos(static_cast<float>(i) * 0.07f) * 2.0f;
            al.v_f32[i] = std::sin(static_cast<float>(i) * 0.05f) * 2.0f;
        }
        src.attn_layers.push_back(std::move(al)); src.last_hidden.assign(64u, 0.1f);
        MongrelKvConfig cfg = MongrelKvConfig::disabled(); cfg.allow_inline_pages = true;
        for (uint8_t kvt : {uint8_t(0u), uint8_t(1u)}) {
            std::vector<uint8_t> wire;
            CHECK(encode_chsp_page(src, cc, 64u, 4u, 1u, 16u, kvt, 0u, wire).ok(), "encode CHSP kv_type=%u", kvt);
            MongrelKvLoadRequest lr; lr.has_inline_page = true; lr.inline_page_bytes = wire;
            MongrelKvVerifiedPage vp;
            CHECK(load_and_verify_mongrel_kv(cfg, lr, vp).ok(), "verify CHSP kv_type=%u", kvt);
            ChspHydrationPlan ref_p, fast_p;
            CHECK(plan_chsp_hydration(vp, cc, ref_p, MongrelKvStageMode::FullHostF32AndBf16).ok() &&
                  plan_chsp_hydration(vp, cc, fast_p, MongrelKvStageMode::Bf16Direct).ok(), "plan CHSP kv_type=%u", kvt);
            CHECK(fast_p.attn_layers[0].k_f32.empty() && fast_p.attn_layers[0].v_f32.empty() &&
                  fast_p.attn_layers[0].k_bf16 == ref_p.attn_layers[0].k_bf16 &&
                  fast_p.attn_layers[0].v_bf16 == ref_p.attn_layers[0].v_bf16, "CHSP kv_type=%u parity", kvt);
        }
        uint8_t bad_f16[64]{}; bad_f16[11] = 0x7Eu;
        CHECK(mk_fast::hybrid_kv_dequant_to_bf16(bad_f16, sizeof(bad_f16), 0u, 1u, 1u, 32u, dst, false) == MK_ERR_NON_FINITE, "hybrid F16 NaN");
        uint8_t bad_q8[34]{}; bad_q8[1] = 0xFCu;
        CHECK(mk_fast::hybrid_kv_dequant_to_bf16(bad_q8, sizeof(bad_q8), 1u, 1u, 1u, 32u, dst, false) == MK_ERR_NON_FINITE, "hybrid Q8_0 -Inf");
    }

    // 9e. MongrelKvPageStore zero-copy shared_ptr lookup + preverified handle expected-digest fail-closed.
    {
        auto & opts = tqserve::serve_options();
        const auto saved_mk = opts.mongrel_kv;
        opts.mongrel_kv = MongrelKvConfig::disabled(); opts.mongrel_kv.allow_inline_pages = true;
        tqserve::mongrelkv_page_store().clear();
        MkkvExportLayer el{23u, true, 64u, MongrelKvQuant::Bf16, std::vector<float>(128u, 0.75f), std::vector<float>(128u, -0.25f)};
        std::vector<uint8_t> wire;
        CHECK(encode_mkkv_page(3u, false, MongrelKvQuant::Bf16, 2u, 1u, {el}, false, wire).ok(), "encode handle page");
        tqserve::MongrelKvPageStore::Entry entry;
        CHECK(tqserve::mongrelkv_page_store().register_page(opts.mongrel_kv, "mkkv", "t-fast", "h-fast", wire, entry).empty(), "register handle");
        const auto req_ok = tqserve::parse_request(
            R"({"messages":[{"role":"user","content":"hi"}],"mongrel_kv_page_handle":"h-fast"})",
            32, "", true, false, "none", nullptr, nullptr, "t-fast");
        CHECK(req_ok.ok && req_ok.mongrel_kv && req_ok.mongrel_kv->page_bytes.empty() &&
              req_ok.mongrel_kv->shared_page_bytes != nullptr && req_ok.mongrel_kv->verify_pinned_integrity().ok(),
              "resident handle zero-copy & TOCTOU check failed");
        const auto req_bad_crc = tqserve::parse_request(
            R"({"messages":[{"role":"user","content":"hi"}],"mongrel_kv":{"page_handle":"h-fast","expected_crc32":1}})",
            32, "", true, false, "none", nullptr, nullptr, "t-fast");
        CHECK(!req_bad_crc.ok, "wrong expected_crc32 on preverified handle must fail closed");
        tqserve::mongrelkv_page_store().clear();
        opts.mongrel_kv = saved_mk;
    }

    // 9f. Independent-oracle damaged-page parse parity: mk_mkkv_parse vs mkkv_parse_and_validate.
    {
        auto check_parse_parity = [](const uint8_t * buf, size_t n, int strict_bolt, const char * tag) {
            mk_mkkv_page_t orig{};
            const mk_status_t st_orig = mk_mkkv_parse(buf, n, strict_bolt, &orig);
            mk_mkkv_page_free(&orig);
            mk_fast::MkkvParsedPage fast;
            const mk_status_t st_fast = mk_fast::mkkv_parse_and_validate(buf, n, strict_bolt, fast);
            CHECK((st_orig == MK_OK) == (st_fast == MK_OK),
                  "parse oracle mismatch (%s, n=%zu, strict=%d): orig=%d fast=%d",
                  tag, n, strict_bolt, static_cast<int>(st_orig), static_cast<int>(st_fast));
        };
        const std::pair<bool, MongrelKvQuant> specs[4] = {
            {false, MongrelKvQuant::Bf16}, {false, MongrelKvQuant::Int8Group32},
            {false, MongrelKvQuant::Int4Group32}, {true, MongrelKvQuant::Int4Group32}};
        const uint8_t probe_vals[7] = {0x00u, 0x01u, 0x7Cu, 0x7Eu, 0x7Fu, 0x80u, 0xFFu};
        for (const auto & [v2_mix, q] : specs) {
            const std::vector<uint8_t> base = build_mkkv(2u, 1u, 64u, v2_mix, q, true);
            const size_t L = base.size();
            check_parse_parity(base.data(), L, 0, "valid");
            check_parse_parity(base.data(), L, 1, "strict_bolt");
            mk_fast::MkkvParsedPage layout;
            CHECK(mk_fast::mkkv_parse_headers(base.data(), L, 0, layout) == MK_OK, "layout headers");
            for (size_t tlen = 0; tlen <= std::min<size_t>(L, 48u); ++tlen) check_parse_parity(base.data(), tlen, 0, "trunc_head");
            for (const auto & lv : layout.layers) {
                const size_t k_off = static_cast<size_t>(lv.k_data - base.data()), v_off = static_cast<size_t>(lv.v_data - base.data());
                for (size_t tlen : {k_off - 1u, k_off, v_off, v_off + lv.v_data_len}) check_parse_parity(base.data(), tlen, 0, "trunc_layer");
            }
            for (size_t tlen : {L / 2u, L - 2u, L - 1u}) check_parse_parity(base.data(), tlen, 0, "trunc_tail");
            std::vector<uint8_t> mut = base;
            const size_t desc_bytes = v2_mix ? MK_MKKV_V2_LAYER_DESC_BYTES : MK_MKKV_V1_LAYER_DESC_BYTES;
            auto should_mutate = [&](size_t off) -> bool {
                if (off < 20u || (off % 11u) == 0u || off + 4u >= L) return true;
                for (const auto & lv : layout.layers) {
                    const size_t k_off = static_cast<size_t>(lv.k_data - base.data());
                    if (off + desc_bytes >= k_off && off < k_off) return true;
                    if (lv.k_scales_f16 && off >= static_cast<size_t>(lv.k_scales_f16 - base.data()) &&
                        off < static_cast<size_t>(lv.k_scales_f16 - base.data()) + lv.k_scales_len) return true;
                    if (lv.v_scales_f16 && off >= static_cast<size_t>(lv.v_scales_f16 - base.data()) &&
                        off < static_cast<size_t>(lv.v_scales_f16 - base.data()) + lv.v_scales_len) return true;
                }
                return false;
            };
            for (size_t off = 0; off < L; ++off) {
                if (!should_mutate(off)) continue;
                const uint8_t orig_b = base[off];
                for (uint8_t val : {static_cast<uint8_t>(orig_b ^ 0x01u), static_cast<uint8_t>(orig_b ^ 0x80u)}) {
                    mut[off] = val; check_parse_parity(mut.data(), L, 0, "mut_xor");
                }
                for (uint8_t val : probe_vals) {
                    if (val == orig_b) continue;
                    mut[off] = val; check_parse_parity(mut.data(), L, 0, "mut_val");
                    if (off < 20u) check_parse_parity(mut.data(), L, 1, "mut_hdr_strict");
                }
                mut[off] = orig_b;
            }
            for (size_t extra : {size_t(1u), size_t(4u), size_t(64u)}) {
                std::vector<uint8_t> padded = base; padded.insert(padded.end(), extra, 0xA5u);
                check_parse_parity(padded.data(), padded.size(), 0, "trailing");
                padded[L - 1u] = 0xFFu; check_parse_parity(padded.data(), padded.size(), 0, "dual_fault");
            }
        }
        // >2 MiB mixed-v2 damaged page exercising parallel mkkv_parse_and_validate & parallel Bf16Direct error return.
        const std::vector<uint8_t> big = build_mkkv(512u, 2u, 256u, true, MongrelKvQuant::Int4Group32, true);
        CHECK(big.size() >= (2u << 20), "expected >2 MiB mixed-v2 page");
        check_parse_parity(big.data(), big.size(), 0, "big_valid");
        check_parse_parity(big.data(), big.size() - 1u, 0, "big_trunc");
        std::vector<uint8_t> big_mut = big;
        big_mut.push_back(0u); check_parse_parity(big_mut.data(), big_mut.size(), 0, "big_trailing"); big_mut.pop_back();
        big_mut[big_mut.size() - 1u] = 0x7Eu; check_parse_parity(big_mut.data(), big_mut.size(), 0, "big_last_scale_nan");
        MkkvTargetContract bc; bc.context_length = 4096u;
        for (uint16_t lid : kGlayers) bc.layers.push_back({lid, true, true, 2u, 256u, MongrelKvRopeStyle::Gemma4Proportional, 64u, 1000000.0, 1.0, false, 0.0, {}});
        MongrelKvVerifiedPage bad_vp; bad_vp.format = MongrelKvFormat::Mkkv; bad_vp.page_bytes = big_mut;
        bad_vp.pinned_crc32 = mk_fast::crc32(big_mut.data(), big_mut.size()); bad_vp.pinned_sha256 = mk_fast::sha256_hex(big_mut.data(), big_mut.size());
        MkkvHydrationPlan bad_plan;
        CHECK(!plan_mkkv_hydration(bad_vp, bc, bad_plan, MongrelKvStageMode::Bf16Direct).ok(), "parallel Bf16Direct must fail on NaN scale");
        big_mut[big_mut.size() - 1u] = big.back(); big_mut[big_mut.size() - 64u] = 0x80u;
        check_parse_parity(big_mut.data(), big_mut.size(), 0, "big_last_payload");
    }

    // 9g. Empty 0-byte .raw sidecar parity: canonical loader and fast streaming loader both report has_raw == false.
    if (mk_has_confined_posix_loader()) {
        const std::vector<uint8_t> wire = build_mkkv(2u, 1u, 64u, false, MongrelKvQuant::Bf16, false);
        const fs::path tmp = fs::temp_directory_path() / "tqllm_mk_empty_raw_sidecar_test";
        const std::string tmp_dir = tmp.string();
        std::error_code ec; fs::remove_all(tmp, ec); fs::create_directories(tmp, ec);
        CHECK(tqserve::mongrelkv_write_confined_page(tmp_dir, "page.mkkv", wire).empty(), "write page.mkkv");
        { std::ofstream empty_raw(tmp / "page.raw", std::ios::binary | std::ios::trunc); CHECK(empty_raw.good(), "0-byte .raw"); }
        mk_confined_bundle_t canon{};
        CHECK(mk_read_confined_bundle(tmp_dir.c_str(), "page.mkkv", MK_MAX_PAGE_BYTES, &canon) == MK_OK, "canonical bundle read");
        const bool canon_has_raw = (canon.has_raw && canon.raw_bytes && canon.raw_len > 0u);
        mk_confined_bundle_free(&canon);
        std::vector<uint8_t> f_page, f_man, f_raw; uint32_t f_crc = 0u; uint8_t f_sha[MK_SHA256_BYTES]{};
        bool f_has_man = true, f_has_raw = true;
        CHECK(mk_fast::read_confined_bundle_streaming(
                  tmp_dir.c_str(), "page.mkkv", MK_MAX_PAGE_BYTES,
                  f_page, f_crc, f_sha, f_has_man, f_man, f_has_raw, f_raw) == MK_OK &&
              !canon_has_raw && !f_has_raw && f_raw.empty() && !f_has_man && f_man.empty() &&
              f_page == wire && f_crc == mk_crc32(wire.data(), wire.size()),
              "0-byte .raw sidecar must report has_raw == false");
        MongrelKvConfig cfg = MongrelKvConfig::disabled(); cfg.allowed_page_dirs.push_back(tmp_dir);
        MongrelKvLoadRequest lr; lr.page_path = "page.mkkv"; MongrelKvVerifiedPage vp;
        CHECK(load_and_verify_mongrel_kv(cfg, lr, vp).ok() && vp.n_tokens == 2u, "load_and_verify with 0-byte .raw");
        fs::remove_all(tmp, ec);
    }
}
