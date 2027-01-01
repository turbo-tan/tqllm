// Performance & post-review hardening unit tests for MongrelKV:
// - Self-contained mongrelkv_cache.hpp (included FIRST before <mongrelkv.h>, identical ODR layout)
// - Zero-dequant MHSP v1/v2 & CHSP v1/v2 wire metadata validators vs canonical <mongrelkv.h>
// - Decompression bombs (MK_ERR_SIZE_LIMIT), non-finite FP16/Q8_0/BF16, bad INT8_G32 scales,
//   trailing bytes, and wrong CHSP layer_pattern rejections with canonical parity
// - TOCTOU-safe digest-keyed metadata cache & opt-in immutable path cache with descriptor-pinned
//   file identity (dev/ino/size/mtime/ctime), utimensat in-place rewrite, and 2-dir shadow tests
// - encode_mhsp_page() ring-length clamping, buffer bounds, and full uint32_t pool_stride tests
// - Immutable vs mutable page verify_pinned_integrity() tamper protection
// - Gemma 4 per-layer device SWA k_min_pos table builder (30L/60L/E4B/E2B) preserving decode graphs
// - Tenant-isolated MongrelKvGpuCacheKey discrimination

#include "mongrelkv_cache.hpp"

#include <mongrelkv.h>

#include "mongrelkv_test.hpp"
#include "gemma4_arch.hpp"
#include "mongrelkv.hpp"
#include "mongrelkv_fast.hpp"
#include "mongrelkv_serve.hpp"
#include "src/models/qwen/qwen4exp/decode_rules.hpp"
#include "src/models/qwen/qwen4exp/dflash_rules.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;
using namespace tqllm;

namespace {

std::vector<uint8_t> make_test_mhsp_wire(uint8_t kv_type, uint8_t rec_quant, uint32_t n_pos = 8u) {
    MhspTargetContract contract;
    contract.supports_mhsp = true;
    contract.context_length = 4096u;
    contract.vocab_size = 1024u;
    contract.n_layers = 2u;
    contract.n_gdn = 1u;
    contract.n_qsa = 1u;
    contract.qsa_kv_heads = 2u;
    contract.qsa_head_dim = 64u;
    contract.gdn_conv_dim = 96u;  // (2 * gdn_nk + gdn_nv) * gdn_dk = (4 + 2) * 16
    contract.gdn_conv_kernel = 4u;
    contract.gdn_n_heads = 2u;
    contract.gdn_head_dim = 16u;
    contract.idx_head_dim = 64u;
    contract.idx_pool_stride = 4u;
    contract.ple_conv_k = 4u;
    contract.ple_ngram = 3u;
    contract.ple_dim = 64u;
    contract.layer_types = {1u, 2u};
    contract.slot_indices = {0u, 1u};

    MhspHydrationPlan plan;
    plan.n_pos = n_pos;
    plan.tok_hist.resize(n_pos);
    for (uint32_t i = 0; i < n_pos; ++i) plan.tok_hist[i] = 10u + i;
    plan.has_ple = true;
    plan.ple_index = 1u;
    plan.ple_conv.resize(size_t(contract.ple_conv_k - 1u) * contract.ple_ngram * contract.ple_dim);
    for (size_t i = 0; i < plan.ple_conv.size(); ++i) {
        plan.ple_conv[i] = std::sin(static_cast<float>(i + 1u) * 0.1f) * 0.5f;
    }

    MhspStagedLayer gdn;
    gdn.layer_id = 0u;
    gdn.layer_type = 1u;
    gdn.conv_state.resize(size_t(contract.gdn_conv_kernel - 1u) * contract.gdn_conv_dim);
    for (size_t i = 0; i < gdn.conv_state.size(); ++i) {
        gdn.conv_state[i] = std::cos(static_cast<float>(i + 2u) * 0.07f) * 0.75f;
    }
    gdn.gdn_state.resize(size_t(contract.gdn_n_heads) * contract.gdn_head_dim * contract.gdn_head_dim);
    for (size_t i = 0; i < gdn.gdn_state.size(); ++i) {
        gdn.gdn_state[i] = std::sin(static_cast<float>(i + 3u) * 0.05f) * 0.6f;
    }

    MhspStagedLayer qsa;
    qsa.layer_id = 1u;
    qsa.layer_type = 2u;
    const size_t kv_el = size_t(n_pos) * contract.qsa_kv_heads * contract.qsa_head_dim;
    qsa.k_f32.resize(kv_el);
    qsa.v_f32.resize(kv_el);
    for (size_t i = 0; i < kv_el; ++i) {
        qsa.k_f32[i] = std::sin(static_cast<float>(i + 5u) * 0.03f) * 1.25f;
        qsa.v_f32[i] = -std::cos(static_cast<float>(i + 7u) * 0.03f) * 0.9f;
    }
    qsa.has_indexer = true;
    qsa.idx_ring_len = n_pos;
    qsa.idx_ring_linearized.resize(size_t(n_pos) * contract.idx_head_dim, 0.25f);
    qsa.idx_n_pooled = n_pos / contract.idx_pool_stride;
    qsa.idx_pooled.resize(size_t(qsa.idx_n_pooled) * contract.idx_head_dim, -0.125f);

    plan.layers.push_back(std::move(gdn));
    plan.layers.push_back(std::move(qsa));

    std::vector<uint8_t> wire;
    const auto err = encode_mhsp_page(
        plan, contract, /*hidden_size=*/64u, /*hc=*/1u, /*gdn_nk=*/2u, /*gdn_dk=*/16u,
        kv_type, rec_quant, wire);
    CHECK(err.ok(), "encode_mhsp_page failed: %s: %s", err.code.c_str(), err.message.c_str());
    return wire;
}

std::vector<uint8_t> make_test_chsp_wire(uint8_t kv_type, uint8_t rec_quant, uint32_t n_pos = 8u) {
    ChspTargetContract contract;
    contract.supports_chsp = true;
    contract.context_length = 4096u;
    contract.n_mamba = 1u;
    contract.n_attn = 1u;
    contract.ssm_conv_kernel = 4u;
    contract.ssm_conv_channels = 64u;
    contract.ssm_n_heads = 2u;
    contract.ssm_head_dim = 16u;
    contract.ssm_d_state = 16u;
    contract.attn_kv_heads = 2u;
    contract.attn_head_dim = 64u;
    contract.expected_layer_pattern = "MA";

    ChspHydrationPlan plan;
    plan.n_pos = n_pos;
    plan.last_hidden.assign(64u, 0.1f);

    ChspStagedMambaLayer ml;
    ml.mamba_idx = 0u;
    ml.conv_state.resize(size_t(contract.ssm_conv_kernel - 1u) * contract.ssm_conv_channels);
    for (size_t i = 0; i < ml.conv_state.size(); ++i) {
        ml.conv_state[i] = std::sin(static_cast<float>(i + 1u) * 0.09f) * 0.5f;
    }
    ml.ssm_state.resize(size_t(contract.ssm_n_heads) * contract.ssm_head_dim * contract.ssm_d_state);
    for (size_t i = 0; i < ml.ssm_state.size(); ++i) {
        ml.ssm_state[i] = std::cos(static_cast<float>(i + 2u) * 0.04f) * 0.8f;
    }
    plan.mamba_layers.push_back(std::move(ml));

    ChspStagedAttnLayer al;
    al.attn_idx = 0u;
    const size_t kv_el = size_t(n_pos) * contract.attn_kv_heads * contract.attn_head_dim;
    al.k_f32.resize(kv_el);
    al.v_f32.resize(kv_el);
    for (size_t i = 0; i < kv_el; ++i) {
        al.k_f32[i] = std::sin(static_cast<float>(i + 4u) * 0.02f) * 1.1f;
        al.v_f32[i] = std::cos(static_cast<float>(i + 6u) * 0.02f) * 0.7f;
    }
    plan.attn_layers.push_back(std::move(al));

    std::vector<uint8_t> wire;
    const auto err = encode_chsp_page(
        plan, contract, /*hidden_size=*/64u, /*n_heads=*/2u, /*ssm_n_groups=*/1u,
        /*ssm_inner_size=*/32u, kv_type, rec_quant, wire);
    CHECK(err.ok(), "encode_chsp_page failed: %s: %s", err.code.c_str(), err.message.c_str());
    return wire;
}

void write_u16_le(uint8_t * p, uint16_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
}

void write_u32_le(uint8_t * p, uint32_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
    p[3] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
}

uint32_t read_u32_le_test(const uint8_t * p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8u) |
           (static_cast<uint32_t>(p[2]) << 16u) |
           (static_cast<uint32_t>(p[3]) << 24u);
}

void check_mhsp_rejected(const uint8_t * data, size_t len, mk_status_t expected, const char * label) {
    mk_hybrid_envelope_t fast_env{};
    uint32_t fast_npos = 0u;
    const mk_status_t st_fast = mk_fast::mhsp_validate_metadata_only(data, len, fast_env, fast_npos);
    mk_mhsp_page_t ref_page{};
    const mk_status_t st_ref = mk_mhsp_decode(data, len, &ref_page);
    mk_mhsp_page_free(&ref_page);
    CHECK(st_fast == expected && st_ref == expected,
          "MHSP %s expected=%d got fast=%d ref=%d", label, int(expected), int(st_fast), int(st_ref));
}

void check_chsp_rejected(const uint8_t * data, size_t len, mk_status_t expected, const char * label) {
    mk_hybrid_envelope_t fast_env{};
    uint32_t fast_npos = 0u;
    const mk_status_t st_fast = mk_fast::chsp_validate_metadata_only(data, len, fast_env, fast_npos);
    mk_chsp_page_t ref_page{};
    const mk_status_t st_ref = mk_chsp_decode(data, len, &ref_page);
    mk_chsp_page_free(&ref_page);
    CHECK(st_fast == expected && st_ref == expected,
          "CHSP %s expected=%d got fast=%d ref=%d", label, int(expected), int(st_fast), int(st_ref));
}

void write_bytes_file(const fs::path & p, const std::vector<uint8_t> & bytes) {
    std::ofstream out(p, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char *>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    out.flush();
    CHECK(static_cast<bool>(out), "failed to write temp test file %s", p.string().c_str());
}

#if !defined(_WIN32)
struct MmapGuard {
    void * ptr = MAP_FAILED;
    size_t len = 0u;
    ~MmapGuard() {
        if (ptr != MAP_FAILED && len > 0u) ::munmap(ptr, len);
    }
};
#endif

void test_hybrid_decompression_bombs_and_refused_pages() {
    // A. Decompression bombs reaching MK_ERR_SIZE_LIMIT for BOTH MHSP and CHSP.
    {
        // A1. MHSP portable geometry bomb: Q8_0 KV wire fits in MK_MAX_PAGE_BYTES while expanded FP32 KV exceeds MK_MAX_DECODED_BYTES.
        auto mhsp_kv_bomb = make_test_mhsp_wire(/*kv_type=*/1u, /*rec_quant=*/1u, 8u);
        mhsp_kv_bomb.resize(MK_HYBRID_ENVELOPE_BYTES + MK_MHSP_FIXED_HEADER_BYTES);
        write_u32_le(mhsp_kv_bomb.data() + 12u, 0u);  // payload_bytes = 0
        const uint32_t bomb_npos = static_cast<uint32_t>((MK_MAX_DECODED_BYTES / (4ULL * 2u * 256u * 128u)) + 1u);
        write_u32_le(mhsp_kv_bomb.data() + 16u, bomb_npos);  // env.n_pos
        write_u32_le(mhsp_kv_bomb.data() + 20u, bomb_npos);  // env.tmax
        uint8_t * fh = mhsp_kv_bomb.data() + MK_HYBRID_ENVELOPE_BYTES;
        write_u32_le(fh + 16u, 256u);  // n_kv_heads
        write_u32_le(fh + 20u, 128u);  // head_dim (divisible by 32)
        check_mhsp_rejected(mhsp_kv_bomb.data(), mhsp_kv_bomb.size(), MK_ERR_SIZE_LIMIT,
                            "KV FP32 expansion decompression bomb");

        // A2. MHSP portable recurrent bomb: INT8_G32 GDN wire fits while expanded FP32 exceeds MK_MAX_DECODED_BYTES.
        auto mhsp_rec_bomb = make_test_mhsp_wire(/*kv_type=*/1u, /*rec_quant=*/1u, 8u);
        mhsp_rec_bomb.resize(MK_HYBRID_ENVELOPE_BYTES + MK_MHSP_FIXED_HEADER_BYTES + MK_MHSP_LAYER_ROW_BYTES);
        write_u32_le(mhsp_rec_bomb.data() + 12u, MK_MHSP_LAYER_ROW_BYTES);
        uint8_t * rfh = mhsp_rec_bomb.data() + MK_HYBRID_ENVELOPE_BYTES;
        write_u32_le(rfh + 4u, 1u);   // n_layers = 1
        write_u32_le(rfh + 8u, 0u);   // n_qsa = 0
        write_u32_le(rfh + 12u, 1u);  // n_gdn = 1
        write_u32_le(rfh + 32u, 0u);  // ple_index = 0
        // state_el = gdn_nv * gdn_dk * gdn_dv > MK_MAX_DECODED_BYTES / 4, while INT8_G32 wire < MK_MAX_PAGE_BYTES.
        const uint32_t gdn_nv_bomb = static_cast<uint32_t>((MK_MAX_DECODED_BYTES / (4ULL * 1024ULL * 1024ULL)) + 1u);
        write_u32_le(rfh + 44u, gdn_nv_bomb);
        write_u32_le(rfh + 48u, 1024u);  // gdn_dk
        write_u32_le(rfh + 52u, 1024u);  // gdn_dv
        uint8_t * row0 = mhsp_rec_bomb.data() + MK_HYBRID_ENVELOPE_BYTES + MK_MHSP_FIXED_HEADER_BYTES;
        std::memset(row0, 0, MK_MHSP_LAYER_ROW_BYTES);
        write_u16_le(row0 + 0u, 0u);
        row0[2u] = MK_MHSP_LAYER_TYPE_GDN;
        row0[3u] = MK_MHSP_PRESENCE_GDN;
        write_u32_le(row0 + 4u, 1u);  // pool_stride = 1
        write_u32_le(row0 + 8u, 8u);  // n_pool = n_pos / 1
        check_mhsp_rejected(mhsp_rec_bomb.data(), mhsp_rec_bomb.size(), MK_ERR_SIZE_LIMIT,
                            "GDN INT8_G32 single-layer FP32 expansion bomb");

        // A3. CHSP portable geometry bomb: Q8_0 attn KV wire fits while expanded FP32 KV exceeds MK_MAX_DECODED_BYTES.
        auto chsp_kv_bomb = make_test_chsp_wire(/*kv_type=*/1u, /*rec_quant=*/1u, 8u);
        const uint32_t chsp_hdr = read_u32_le_test(chsp_kv_bomb.data() + 8u);
        chsp_kv_bomb.resize(chsp_hdr);
        write_u32_le(chsp_kv_bomb.data() + 12u, 0u);
        write_u32_le(chsp_kv_bomb.data() + 16u, bomb_npos);
        write_u32_le(chsp_kv_bomb.data() + 20u, bomb_npos);
        uint8_t * cfh = chsp_kv_bomb.data() + MK_HYBRID_ENVELOPE_BYTES;
        write_u32_le(cfh + 16u, 256u);  // n_kv_heads
        write_u32_le(cfh + 20u, 128u);  // head_dim
        check_chsp_rejected(chsp_kv_bomb.data(), chsp_kv_bomb.size(), MK_ERR_SIZE_LIMIT,
                            "KV FP32 expansion decompression bomb");

#if !defined(_WIN32)
        // A4. Full-wire POSIX anonymous-mmap decompression bombs (touches only header/row pages): exact payload_bytes
        //     matches body, every individual layer fits under MK_MAX_DECODED_BYTES, yet expanded_total > MK_MAX_DECODED_BYTES!
        if constexpr (sizeof(size_t) > 4u) {
            const uint32_t nv_per_layer =
                static_cast<uint32_t>((MK_MAX_DECODED_BYTES / (4ULL * 1024ULL * 1024ULL)) / 3u + 1u);
            const size_t state_el = size_t(nv_per_layer) * 1024u * 1024u;
            size_t wire_sb = 0u;
            CHECK(mk_hybrid_recurrent_encoded_len(state_el, MK_RECURRENT_INT8_G32, &wire_sb) == MK_OK,
                  "recurrent encoded len failed");
            // 4 GDN layers (no conv/ple) + 1 token + nextn(64) -> wire < MK_MAX_PAGE_BYTES, expanded > MK_MAX_DECODED_BYTES.
            constexpr uint32_t kBombLayers = 4u;
            const size_t hdr_b = MK_HYBRID_ENVELOPE_BYTES + MK_MHSP_FIXED_HEADER_BYTES;
            const size_t payload_b = kBombLayers * MK_MHSP_LAYER_ROW_BYTES + kBombLayers * wire_sb + 4u + 64u * 4u;
            const size_t total_b = hdr_b + payload_b;
            CHECK(total_b < MK_MAX_PAGE_BYTES, "MHSP full-wire bomb must fit under MK_MAX_PAGE_BYTES");

            int mmap_flags = MAP_PRIVATE | MAP_ANONYMOUS;
#ifdef MAP_NORESERVE
            mmap_flags |= MAP_NORESERVE;
#endif
            MmapGuard mm{::mmap(nullptr, total_b, PROT_READ | PROT_WRITE, mmap_flags, -1, 0), total_b};
            CHECK(mm.ptr != MAP_FAILED, "mmap failed for MHSP full-wire decompression bomb");
            if (mm.ptr != MAP_FAILED) {
                auto * buf = static_cast<uint8_t *>(mm.ptr);
                auto tmpl = make_test_mhsp_wire(/*kv_type=*/1u, /*rec_quant=*/1u, 1u);
                std::memcpy(buf, tmpl.data(), hdr_b);
                write_u32_le(buf + 12u, static_cast<uint32_t>(payload_b));
                write_u32_le(buf + 16u, 1u);  // n_pos = 1
                write_u32_le(buf + 20u, 1u);  // tmax = 1
                uint8_t * bfh = buf + MK_HYBRID_ENVELOPE_BYTES;
                write_u32_le(bfh + 4u, kBombLayers);  // n_layers
                write_u32_le(bfh + 8u, 0u);           // n_qsa
                write_u32_le(bfh + 12u, kBombLayers); // n_gdn
                write_u32_le(bfh + 32u, 0u);          // ple_index
                write_u32_le(bfh + 44u, nv_per_layer);
                write_u32_le(bfh + 48u, 1024u);
                write_u32_le(bfh + 52u, 1024u);
                write_u32_le(bfh + 60u, 1u);  // ple_conv_k = 1 -> ple_el = 0
                write_u32_le(bfh + 64u, 0u);  // ple_ngram = 0
                for (uint32_t li = 0u; li < kBombLayers; ++li) {
                    uint8_t * r = buf + hdr_b + li * MK_MHSP_LAYER_ROW_BYTES;
                    write_u16_le(r + 0u, static_cast<uint16_t>(li));
                    r[2u] = MK_MHSP_LAYER_TYPE_GDN;
                    r[3u] = MK_MHSP_PRESENCE_GDN;
                    write_u32_le(r + 4u, 1u);
                    write_u32_le(r + 8u, 1u);
                }
                check_mhsp_rejected(buf, total_b, MK_ERR_SIZE_LIMIT,
                                    "full-wire multi-layer expanded_total decompression bomb");
            }
        }
        if constexpr (sizeof(size_t) > 4u) {
            // CHSP full-wire bomb: 2 Mamba layers + 1 Attn layer -> both exp_total_mamba and exp_total_attn
            // are individually < MK_MAX_DECODED_BYTES, wire payload == exp_payload < MK_MAX_PAGE_BYTES,
            // and final exp_total > MK_MAX_DECODED_BYTES!
            const uint32_t ssm_heads =
                static_cast<uint32_t>((MK_MAX_DECODED_BYTES / (4ULL * 1024ULL * 1024ULL)) / 3u + 1u);
            const size_t ssm_el = size_t(ssm_heads) * 1024u * 1024u;
            size_t ssm_wire = 0u;
            CHECK(mk_hybrid_recurrent_encoded_len(ssm_el, MK_RECURRENT_INT8_G32, &ssm_wire) == MK_OK,
                  "CHSP recurrent encoded len failed");
            const uint32_t attn_npos = static_cast<uint32_t>((MK_MAX_DECODED_BYTES / 2u) / (2u * 32u * 128u * 4u));
            const size_t attn_wire_one = size_t(attn_npos) * 32u * (128u / 32u) * 34u;
            const size_t hdr_b = MK_HYBRID_ENVELOPE_BYTES + MK_CHSP_FIXED_HEADER_BYTES + 9u + 3u;
            const size_t payload_b = 2u * ssm_wire + 2u * attn_wire_one + 64u * 4u;
            const size_t total_b = hdr_b + payload_b;
            CHECK(total_b < MK_MAX_PAGE_BYTES, "CHSP full-wire bomb must fit under MK_MAX_PAGE_BYTES");

            int mmap_flags = MAP_PRIVATE | MAP_ANONYMOUS;
#ifdef MAP_NORESERVE
            mmap_flags |= MAP_NORESERVE;
#endif
            MmapGuard mm{::mmap(nullptr, total_b, PROT_READ | PROT_WRITE, mmap_flags, -1, 0), total_b};
            CHECK(mm.ptr != MAP_FAILED, "mmap failed for CHSP full-wire decompression bomb");
            if (mm.ptr != MAP_FAILED) {
                auto * buf = static_cast<uint8_t *>(mm.ptr);
                auto tmpl = make_test_chsp_wire(/*kv_type=*/1u, /*rec_quant=*/1u, 8u);
                std::memcpy(buf, tmpl.data(), MK_HYBRID_ENVELOPE_BYTES + MK_CHSP_FIXED_HEADER_BYTES);
                write_u32_le(buf + 8u, static_cast<uint32_t>(hdr_b));
                write_u32_le(buf + 12u, static_cast<uint32_t>(payload_b));
                write_u32_le(buf + 16u, attn_npos);
                write_u32_le(buf + 20u, attn_npos);
                uint8_t * cfh = buf + MK_HYBRID_ENVELOPE_BYTES;
                write_u32_le(cfh + 0u, 64u);                 // hidden
                write_u32_le(cfh + 4u, 2u);                  // n_mamba
                write_u32_le(cfh + 8u, 1u);                  // n_attn
                write_u32_le(cfh + 12u, 32u);                // n_heads
                write_u32_le(cfh + 16u, 32u);                // n_kv_heads
                write_u32_le(cfh + 20u, 128u);               // head_dim
                write_u32_le(cfh + 24u, 0u);                 // rope_dim
                write_u32_le(cfh + 28u, 1u);                 // ssm_conv_kernel = 1 -> conv_el = 0
                write_u32_le(cfh + 32u, ssm_heads * 1024u);  // ssm_inner_size = ssm_n_heads * ssm_head_dim
                write_u32_le(cfh + 36u, 1u);                 // ssm_n_groups
                write_u32_le(cfh + 40u, 1024u);              // ssm_state_size
                write_u32_le(cfh + 44u, ssm_heads);          // ssm_n_heads
                write_u32_le(cfh + 48u, 1024u);              // ssm_head_dim
                cfh[52u] = MK_HYBRID_KV_Q8_0;
                cfh[53u] = 1u;
                write_u16_le(cfh + 54u, 9u);
                write_u16_le(cfh + 56u, 3u);
                std::memcpy(cfh + MK_CHSP_FIXED_HEADER_BYTES, "pure_nope", 9u);
                std::memcpy(cfh + MK_CHSP_FIXED_HEADER_BYTES + 9u, "MMA", 3u);
                check_chsp_rejected(buf, total_b, MK_ERR_SIZE_LIMIT,
                                    "full-wire multi-layer exp_total decompression bomb");
            }
        }
#endif
    }

    // B. Refused-page tests across FP16 KV, Q8_0 KV, BF16 recurrent state, INT8_G32 bad scales,
    //    trailing bytes, and wrong CHSP layer_pattern (strict parity between fast and canonical decoders).
    {
        // MHSP test layout offsets (n_pos=8, 1 GDN + 1 QSA):
        // header=228, rows=32 -> Section 1 KV starts at 260; Section 2 indexer=16896; Section 3 conv=1152.
        constexpr size_t kMhspKvOff = MK_HYBRID_ENVELOPE_BYTES + MK_MHSP_FIXED_HEADER_BYTES + 2u * MK_MHSP_LAYER_ROW_BYTES;
        constexpr size_t kMhspF16KvBytes = 8u * 2u * 64u * 2u;
        constexpr size_t kMhspQ8KvBytes = 8u * 2u * (64u / 32u) * 34u;
        constexpr size_t kMhspIdxBytes = (64u * 64u + 2u * 64u) * 4u;
        constexpr size_t kMhspConvBytes = 3u * 96u * 4u;

        // B1. Non-finite value in FP16 K/V (MHSP + CHSP).
        {
            auto w = make_test_mhsp_wire(/*kv_type=*/0u, /*rec_quant=*/0u, 8u);
            auto w_k_nan = w;
            write_u16_le(w_k_nan.data() + kMhspKvOff, 0x7E00u);  // FP16 qNaN in K
            check_mhsp_rejected(w_k_nan.data(), w_k_nan.size(), MK_ERR_NON_FINITE, "FP16 K NaN");
            auto w_v_inf = w;
            write_u16_le(w_v_inf.data() + kMhspKvOff + kMhspF16KvBytes + 6u, 0x7C00u);  // FP16 +Inf in V
            check_mhsp_rejected(w_v_inf.data(), w_v_inf.size(), MK_ERR_NON_FINITE, "FP16 V +Inf");
        }
        {
            auto w = make_test_chsp_wire(/*kv_type=*/0u, /*rec_quant=*/0u, 8u);
            const size_t hdr = read_u32_le_test(w.data() + 8u);
            const size_t attn_off = hdr + 3u * 64u * 4u + 512u * 4u;
            constexpr size_t kChspF16KvBytes = 8u * 2u * 64u * 2u;
            CHECK(attn_off + 2u * kChspF16KvBytes + 64u * 4u == w.size(), "CHSP FP16 layout check");
            auto w_k_nan = w;
            write_u16_le(w_k_nan.data() + attn_off, 0x7E00u);
            check_chsp_rejected(w_k_nan.data(), w_k_nan.size(), MK_ERR_NON_FINITE, "FP16 K NaN");
            auto w_v_inf = w;
            write_u16_le(w_v_inf.data() + attn_off + kChspF16KvBytes + 4u, 0xFC00u);  // FP16 -Inf in V
            check_chsp_rejected(w_v_inf.data(), w_v_inf.size(), MK_ERR_NON_FINITE, "FP16 V -Inf");
        }

        // B2. Non-finite block scale in Q8_0 K/V (MHSP + CHSP).
        {
            auto w = make_test_mhsp_wire(/*kv_type=*/1u, /*rec_quant=*/0u, 8u);
            auto w_k_nan = w;
            write_u16_le(w_k_nan.data() + kMhspKvOff, 0x7E00u);  // Q8_0 K block 0 NaN scale
            check_mhsp_rejected(w_k_nan.data(), w_k_nan.size(), MK_ERR_NON_FINITE, "Q8_0 K NaN scale");
            auto w_v_inf = w;
            write_u16_le(w_v_inf.data() + kMhspKvOff + kMhspQ8KvBytes, 0x7C00u);  // Q8_0 V block 0 +Inf scale
            check_mhsp_rejected(w_v_inf.data(), w_v_inf.size(), MK_ERR_NON_FINITE, "Q8_0 V +Inf scale");
        }
        {
            auto w = make_test_chsp_wire(/*kv_type=*/1u, /*rec_quant=*/0u, 8u);
            const size_t hdr = read_u32_le_test(w.data() + 8u);
            const size_t attn_off = hdr + 3u * 64u * 4u + 512u * 4u;
            constexpr size_t kChspQ8KvBytes = 8u * 2u * (64u / 32u) * 34u;
            CHECK(attn_off + 2u * kChspQ8KvBytes + 64u * 4u == w.size(), "CHSP Q8_0 layout check");
            auto w_k_nan = w;
            write_u16_le(w_k_nan.data() + attn_off, 0x7E00u);
            check_chsp_rejected(w_k_nan.data(), w_k_nan.size(), MK_ERR_NON_FINITE, "Q8_0 K NaN scale");
            auto w_v_inf = w;
            write_u16_le(w_v_inf.data() + attn_off + kChspQ8KvBytes, 0x7C00u);
            check_chsp_rejected(w_v_inf.data(), w_v_inf.size(), MK_ERR_NON_FINITE, "Q8_0 V +Inf scale");
        }

        // B3. Non-finite value in BF16 recurrent state (MHSP + CHSP).
        {
            auto w = make_test_mhsp_wire(/*kv_type=*/0u, /*rec_quant=*/2u, 8u);
            const size_t gdn_off = kMhspKvOff + 2u * kMhspF16KvBytes + kMhspIdxBytes + kMhspConvBytes;
            auto w_nan = w;
            write_u16_le(w_nan.data() + gdn_off + 4u, 0x7FC0u);  // BF16 NaN
            check_mhsp_rejected(w_nan.data(), w_nan.size(), MK_ERR_NON_FINITE, "BF16 GDN NaN");
            auto w_inf = w;
            write_u16_le(w_inf.data() + gdn_off + 8u, 0x7F80u);  // BF16 +Inf
            check_mhsp_rejected(w_inf.data(), w_inf.size(), MK_ERR_NON_FINITE, "BF16 GDN +Inf");
        }
        {
            auto w = make_test_chsp_wire(/*kv_type=*/0u, /*rec_quant=*/2u, 8u);
            const size_t ssm_off = read_u32_le_test(w.data() + 8u) + 3u * 64u * 4u;
            auto w_nan = w;
            write_u16_le(w_nan.data() + ssm_off + 2u, 0x7FC0u);  // BF16 NaN
            check_chsp_rejected(w_nan.data(), w_nan.size(), MK_ERR_NON_FINITE, "BF16 SSM NaN");
            auto w_inf = w;
            write_u16_le(w_inf.data() + ssm_off + 6u, 0xFF80u);  // BF16 -Inf
            check_chsp_rejected(w_inf.data(), w_inf.size(), MK_ERR_NON_FINITE, "BF16 SSM -Inf");
        }

        // B4. Bad INT8_G32 recurrent scales & elements (negative, NaN, +Inf, zero-scale-with-nonzero, -128).
        {
            auto test_int8_bad = [](const std::vector<uint8_t> & base, size_t off, bool is_mhsp) {
                auto run = [&](std::vector<uint8_t> w, mk_status_t exp, const char * lbl) {
                    if (is_mhsp) check_mhsp_rejected(w.data(), w.size(), exp, lbl);
                    else check_chsp_rejected(w.data(), w.size(), exp, lbl);
                };
                // Negative FP16 scale (-1.0 = 0xBC00) -> MK_ERR_BAD_QUANT
                auto w_neg = base;
                write_u16_le(w_neg.data() + off, 0xBC00u);
                run(std::move(w_neg), MK_ERR_BAD_QUANT, "INT8_G32 negative scale");
                // NaN FP16 scale (0x7E00) -> MK_ERR_NON_FINITE
                auto w_nan = base;
                write_u16_le(w_nan.data() + off, 0x7E00u);
                run(std::move(w_nan), MK_ERR_NON_FINITE, "INT8_G32 NaN scale");
                // +Inf FP16 scale (0x7C00) -> MK_ERR_NON_FINITE
                auto w_inf = base;
                write_u16_le(w_inf.data() + off, 0x7C00u);
                run(std::move(w_inf), MK_ERR_NON_FINITE, "INT8_G32 +Inf scale");
                // Zero scale (0x0000) with non-zero quantized element -> MK_ERR_BAD_QUANT
                auto w_zero_nz = base;
                write_u16_le(w_zero_nz.data() + off, 0x0000u);
                std::memset(w_zero_nz.data() + off + 2u, 0, 32u);
                w_zero_nz[off + 2u + 5u] = 0x01u;
                run(std::move(w_zero_nz), MK_ERR_BAD_QUANT, "INT8_G32 zero scale with non-zero elem");
                // Forbidden -128 (0x80) element with positive finite scale -> MK_ERR_BAD_QUANT
                auto w_min = base;
                write_u16_le(w_min.data() + off, 0x3C00u);  // +1.0
                w_min[off + 2u] = 0x80u;
                run(std::move(w_min), MK_ERR_BAD_QUANT, "INT8_G32 forbidden -128 element");
            };
            const auto mhsp_i8 = make_test_mhsp_wire(/*kv_type=*/0u, /*rec_quant=*/1u, 8u);
            const size_t mhsp_gdn_off = kMhspKvOff + 2u * kMhspF16KvBytes + kMhspIdxBytes + kMhspConvBytes;
            test_int8_bad(mhsp_i8, mhsp_gdn_off, /*is_mhsp=*/true);

            const auto chsp_i8 = make_test_chsp_wire(/*kv_type=*/0u, /*rec_quant=*/1u, 8u);
            const size_t chsp_ssm_off = read_u32_le_test(chsp_i8.data() + 8u) + 3u * 64u * 4u;
            test_int8_bad(chsp_i8, chsp_ssm_off, /*is_mhsp=*/false);
        }

        // B5. Trailing bytes on MHSP and CHSP (both raw append and envelope payload_bytes-bumped append).
        {
            auto mhsp_raw_trail = make_test_mhsp_wire(/*kv_type=*/0u, /*rec_quant=*/1u, 8u);
            mhsp_raw_trail.push_back(0x00u);
            check_mhsp_rejected(mhsp_raw_trail.data(), mhsp_raw_trail.size(), MK_ERR_TRAILING_BYTES,
                                "raw trailing byte");

            auto mhsp_env_trail = mhsp_raw_trail;
            write_u32_le(mhsp_env_trail.data() + 12u, read_u32_le_test(mhsp_env_trail.data() + 12u) + 1u);
            check_mhsp_rejected(mhsp_env_trail.data(), mhsp_env_trail.size(), MK_ERR_TRAILING_BYTES,
                                "payload-bumped trailing byte");

            auto chsp_raw_trail = make_test_chsp_wire(/*kv_type=*/0u, /*rec_quant=*/1u, 8u);
            chsp_raw_trail.push_back(0x00u);
            check_chsp_rejected(chsp_raw_trail.data(), chsp_raw_trail.size(), MK_ERR_TRAILING_BYTES,
                                "raw trailing byte");

            auto chsp_env_trail = chsp_raw_trail;
            write_u32_le(chsp_env_trail.data() + 12u, read_u32_le_test(chsp_env_trail.data() + 12u) + 1u);
            check_chsp_rejected(chsp_env_trail.data(), chsp_env_trail.size(), MK_ERR_TRAILING_BYTES,
                                "payload-bumped trailing byte");
        }

        // B6. Wrong layer_pattern for CHSP (invalid char, M/A count mismatch, and target contract mismatch).
        {
            auto base = make_test_chsp_wire(/*kv_type=*/0u, /*rec_quant=*/0u, 8u);
            const size_t lp_off = MK_HYBRID_ENVELOPE_BYTES + MK_CHSP_FIXED_HEADER_BYTES + 9u;
            CHECK(base[lp_off] == 'M' && base[lp_off + 1u] == 'A', "expected CHSP layer_pattern 'MA'");

            auto bad_char = base;
            bad_char[lp_off] = 'X';
            check_chsp_rejected(bad_char.data(), bad_char.size(), MK_ERR_BAD_HEADER,
                                "layer_pattern invalid character");

            auto bad_cnt = base;
            bad_cnt[lp_off] = 'M';
            bad_cnt[lp_off + 1u] = 'M';  // 2 M, 0 A vs n_mamba=1, n_attn=1
            check_chsp_rejected(bad_cnt.data(), bad_cnt.size(), MK_ERR_BAD_HEADER,
                                "layer_pattern M/A count mismatch");

            // Valid wire pattern "AM" (1 M, 1 A) rejected against target contract expecting "MA".
            auto swapped_pat = base;
            swapped_pat[lp_off] = 'A';
            swapped_pat[lp_off + 1u] = 'M';
            mk_hybrid_envelope_t env{};
            uint32_t npos = 0u;
            CHECK(mk_fast::chsp_validate_metadata_only(swapped_pat.data(), swapped_pat.size(), env, npos) == MK_OK,
                  "swapped valid wire pattern 'AM' should pass wire-only check");
            MongrelKvConfig icfg = MongrelKvConfig::disabled();
            icfg.allow_inline_pages = true;
            MongrelKvLoadRequest ireq;
            ireq.has_inline_page = true;
            ireq.inline_page_bytes = swapped_pat;
            MongrelKvVerifiedPage vp;
            CHECK(load_and_verify_mongrel_kv(icfg, ireq, vp).ok(), "inline load of swapped-pattern CHSP failed");
            ChspTargetContract tgt;
            tgt.supports_chsp = true;
            tgt.context_length = 4096u;
            tgt.n_mamba = 1u;
            tgt.n_attn = 1u;
            tgt.ssm_conv_kernel = 4u;
            tgt.ssm_conv_channels = 64u;
            tgt.ssm_n_heads = 2u;
            tgt.ssm_head_dim = 16u;
            tgt.ssm_d_state = 16u;
            tgt.attn_kv_heads = 2u;
            tgt.attn_head_dim = 64u;
            tgt.expected_layer_pattern = "MA";
            ChspHydrationPlan plan;
            CHECK(!plan_chsp_hydration(vp, tgt, plan).ok(),
                  "CHSP plan_chsp_hydration must reject wire pattern 'AM' against expected 'MA'");
        }
    }

    // C. encode_mhsp_page() indexer bounds: idx_ring_len > n_pos clamp, undersized ring rejection,
    //    and full uint32_t idx_pool_stride (no truncation to uint8_t).
    {
        MhspTargetContract c;
        c.supports_mhsp = true;
        c.context_length = 4096u;
        c.vocab_size = 1024u;
        c.n_layers = 1u;
        c.n_qsa = 1u;
        c.qsa_kv_heads = 2u;
        c.qsa_head_dim = 64u;
        c.gdn_conv_kernel = 4u;
        c.gdn_n_heads = 2u;
        c.gdn_head_dim = 16u;
        c.idx_head_dim = 64u;
        c.idx_pool_stride = 4u;
        c.ple_conv_k = 1u;
        c.ple_ngram = 0u;
        c.ple_dim = 64u;

        MhspHydrationPlan p;
        p.n_pos = 4u;
        p.tok_hist = {1u, 2u, 3u, 4u};
        MhspStagedLayer qsa;
        qsa.layer_id = 0u;
        qsa.layer_type = 2u;
        qsa.k_f32.assign(size_t(p.n_pos) * 2u * 64u, 0.25f);
        qsa.v_f32.assign(size_t(p.n_pos) * 2u * 64u, -0.25f);
        qsa.has_indexer = true;
        qsa.idx_n_pooled = 1u;
        qsa.idx_pooled.assign(64u, 0.1f);
        // C1. idx_ring_len (16) > n_pos (4): must clamp take=4 (no unsigned underflow on n_pos - take!).
        qsa.idx_ring_len = 16u;
        qsa.idx_ring_linearized.assign(16u * 64u, 0.5f);
        p.layers.push_back(qsa);
        std::vector<uint8_t> out;
        CHECK(encode_mhsp_page(p, c, 64u, 1u, 2u, 16u, 0u, 0u, out).ok(),
              "encode_mhsp_page must clamp idx_ring_len > n_pos without underflow");

        // C2. Undersized idx_ring_linearized must fail closed cleanly before memcpy.
        p.layers[0].idx_ring_len = 4u;
        p.layers[0].idx_ring_linearized.assign(2u * 64u, 0.5f);  // needs 4 * 64
        const auto short_err = encode_mhsp_page(p, c, 64u, 1u, 2u, 16u, 0u, 0u, out);
        CHECK(!short_err.ok(), "encode_mhsp_page must reject undersized idx_ring_linearized");

        // C3. idx_pool_stride = 260u must NOT truncate to uint8_t(4) and pass validation silently!
        p.layers[0].idx_ring_linearized.assign(4u * 64u, 0.5f);
        p.layers[0].idx_n_pooled = 0u;
        p.layers[0].idx_pooled.clear();
        c.idx_pool_stride = 260u;
        const auto stride_err = encode_mhsp_page(p, c, 64u, 1u, 2u, 16u, 0u, 0u, out);
        CHECK(!stride_err.ok(), "encode_mhsp_page must preserve uint32_t idx_pool_stride (260 > 64 must fail)");
    }
}

}  // namespace

void test_mongrelkv_perf_hardening() {
    // 1. Zero-dequant MHSP v1/v2 validator parity vs canonical mk_mhsp_parse across all kv_type x rec_quant combos.
    for (uint8_t kv_type : {uint8_t(0u), uint8_t(1u)}) {
        for (uint8_t rec_quant : {uint8_t(0u), uint8_t(1u), uint8_t(2u)}) {
            const auto wire = make_test_mhsp_wire(kv_type, rec_quant, 8u);
            mk_hybrid_envelope_t fast_env{};
            uint32_t fast_npos = 0u;
            const mk_status_t st_fast =
                mk_fast::mhsp_validate_metadata_only(wire.data(), wire.size(), fast_env, fast_npos);
            mk_mhsp_page_t ref_page{};
            const mk_status_t st_ref = mk_mhsp_decode(wire.data(), wire.size(), &ref_page);
            CHECK(st_fast == MK_OK && st_ref == MK_OK,
                  "MHSP zero-dequant parity failed kv=%u rq=%u fast=%d ref=%d",
                  kv_type, rec_quant, int(st_fast), int(st_ref));
            if (st_fast == MK_OK && st_ref == MK_OK) {
                CHECK(fast_npos == ref_page.envelope.n_pos, "MHSP n_pos mismatch");
                CHECK(fast_env.version == ref_page.envelope.version, "MHSP version mismatch");
                CHECK(fast_env.flags == ref_page.envelope.flags, "MHSP flags mismatch");
                CHECK(std::memcmp(fast_env.model_fingerprint, ref_page.envelope.model_fingerprint,
                                  MK_FINGERPRINT_BYTES) == 0,
                      "MHSP model_fingerprint mismatch");
            }
            mk_mhsp_page_free(&ref_page);

            // Corrupt trailing payload byte -> zero-dequant must reject truncated & non-finite wire.
            if (!wire.empty()) {
                std::vector<uint8_t> trunc(wire.begin(), wire.end() - 1);
                mk_hybrid_envelope_t bad_env{};
                uint32_t bad_npos = 0u;
                CHECK(mk_fast::mhsp_validate_metadata_only(trunc.data(), trunc.size(), bad_env, bad_npos) != MK_OK,
                      "MHSP truncated wire must fail closed");
            }
        }
    }

    // 1b. MHSP zero-dequant must reject tok_hist SHA-256 mismatch and non-finite FP32/FP16/BF16 wire payloads.
    {
        // In our test MHSP layout: hc=1, hidden=64 -> last_h_nextn is 256 bytes at tail;
        // tok_hist (8 x int32 = 32 bytes) sits immediately before last_h_nextn.
        constexpr size_t kNextNBytes = 64u * sizeof(float);
        constexpr size_t kTokHistBytes = 8u * sizeof(int32_t);
        auto bad_hash = make_test_mhsp_wire(/*kv_type=*/0u, /*rec_quant=*/0u, 8u);
        CHECK(bad_hash.size() > kNextNBytes + kTokHistBytes, "MHSP wire too small");
        // Flip bit 0 of the last token id in tok_hist (stays in vocab [0, 1024), breaks prefix_token_sha256).
        bad_hash[bad_hash.size() - kNextNBytes - 4u] ^= 0x01u;
        mk_hybrid_envelope_t env{};
        uint32_t npos = 0u;
        CHECK(mk_fast::mhsp_validate_metadata_only(bad_hash.data(), bad_hash.size(), env, npos) ==
                  MK_ERR_DIGEST_MISMATCH,
              "MHSP zero-dequant must detect corrupted tok_hist SHA-256");

        // Plant IEEE-754 +Inf (0x7F800000 LE) into the final FP32 float of last_h_nextn.
        auto nan_wire = make_test_mhsp_wire(/*kv_type=*/0u, /*rec_quant=*/0u, 8u);
        const size_t last_f32_off = nan_wire.size() - 4u;
        nan_wire[last_f32_off + 0u] = 0x00u;
        nan_wire[last_f32_off + 1u] = 0x00u;
        nan_wire[last_f32_off + 2u] = 0x80u;
        nan_wire[last_f32_off + 3u] = 0x7Fu;
        CHECK(mk_fast::mhsp_validate_metadata_only(nan_wire.data(), nan_wire.size(), env, npos) ==
                  MK_ERR_NON_FINITE,
              "MHSP zero-dequant must reject non-finite payload float");
    }

    // 2. Zero-dequant CHSP v1/v2 validator parity vs canonical mk_chsp_parse across all kv_type x rec_quant combos.
    for (uint8_t kv_type : {uint8_t(0u), uint8_t(1u)}) {
        for (uint8_t rec_quant : {uint8_t(0u), uint8_t(1u), uint8_t(2u)}) {
            const auto wire = make_test_chsp_wire(kv_type, rec_quant, 8u);
            mk_hybrid_envelope_t fast_env{};
            uint32_t fast_npos = 0u;
            const mk_status_t st_fast =
                mk_fast::chsp_validate_metadata_only(wire.data(), wire.size(), fast_env, fast_npos);
            mk_chsp_page_t ref_page{};
            const mk_status_t st_ref = mk_chsp_decode(wire.data(), wire.size(), &ref_page);
            CHECK(st_fast == MK_OK && st_ref == MK_OK,
                  "CHSP zero-dequant parity failed kv=%u rq=%u fast=%d ref=%d",
                  kv_type, rec_quant, int(st_fast), int(st_ref));
            if (st_fast == MK_OK && st_ref == MK_OK) {
                CHECK(fast_npos == ref_page.envelope.n_pos, "CHSP n_pos mismatch");
                CHECK(fast_env.version == ref_page.envelope.version, "CHSP version mismatch");
            }
            mk_chsp_page_free(&ref_page);

            if (!wire.empty()) {
                std::vector<uint8_t> trunc(wire.begin(), wire.end() - 1);
                mk_hybrid_envelope_t bad_env{};
                uint32_t bad_npos = 0u;
                CHECK(mk_fast::chsp_validate_metadata_only(trunc.data(), trunc.size(), bad_env, bad_npos) != MK_OK,
                      "CHSP truncated wire must fail closed");
            }
        }
    }

    // 2b. Decompression bombs (MK_ERR_SIZE_LIMIT), refused wire payloads, and encode_mhsp_page bounds.
    test_hybrid_decompression_bombs_and_refused_pages();

    // 3. Owned MongrelKvHostCache: digest-keyed cache (TOCTOU-safe default), opt-in immutable path cache
    //    with filesystem identity check (renameat race protection), preverified_page_meta hardening, and
    //    independent cache-instance isolation.
    {
        // 3.0. preverified_page_meta MUST NEVER set immutable_verified=true; verify_pinned_integrity() must hash bytes.
        const auto wire_inline = make_test_mhsp_wire(/*kv_type=*/1u, /*rec_quant=*/1u, 8u);
        auto shared_inline = std::make_shared<const std::vector<uint8_t>>(wire_inline);
        const uint32_t real_crc = mongrelkv_crc32(wire_inline.data(), wire_inline.size());
        const std::string real_sha = mongrelkv_sha256_hex(wire_inline.data(), wire_inline.size());

        MongrelKvConfig icfg = MongrelKvConfig::disabled();
        icfg.allow_inline_pages = true;

        MongrelKvLoadRequest ireq;
        ireq.has_inline_page = true;
        ireq.shared_inline_page_bytes = shared_inline;
        ireq.tenant_id = "tenant-pre";
        ireq.preverified_page_meta = MongrelKvLoadRequest::PreverifiedPageMeta{
            MongrelKvFormat::Mhsp, 8u, real_crc, real_sha};

        MongrelKvVerifiedPage ivp_ok;
        CHECK(load_and_verify_mongrel_kv(icfg, ireq, ivp_ok).ok(), "preverified_page_meta load failed");
        CHECK(!ivp_ok.immutable_verified,
              "preverified_page_meta must NOT set immutable_verified when bytes were not hashed in load_and_verify");
        CHECK(ivp_ok.verify_pinned_integrity().ok(), "valid preverified_page_meta must pass byte-hashing verify");

        // Mismatched preverified_page_meta (forged CRC32 or SHA-256) MUST fail verify_pinned_integrity() closed!
        MongrelKvLoadRequest ireq_bad_crc = ireq;
        ireq_bad_crc.preverified_page_meta->crc32 = real_crc ^ 0x1u;
        MongrelKvVerifiedPage ivp_bad_crc;
        CHECK(load_and_verify_mongrel_kv(icfg, ireq_bad_crc, ivp_bad_crc).ok(), "bad-crc preverified load");
        CHECK(!ivp_bad_crc.immutable_verified, "bad-crc preverified must not set immutable_verified");
        CHECK(!ivp_bad_crc.verify_pinned_integrity().ok(),
              "mismatched preverified_page_meta CRC32 must fail verify_pinned_integrity closed");

        MongrelKvLoadRequest ireq_bad_sha = ireq;
        ireq_bad_sha.preverified_page_meta->sha256 = std::string(64u, 'f');
        MongrelKvVerifiedPage ivp_bad_sha;
        CHECK(load_and_verify_mongrel_kv(icfg, ireq_bad_sha, ivp_bad_sha).ok(), "bad-sha preverified load");
        CHECK(!ivp_bad_sha.verify_pinned_integrity().ok(),
              "mismatched preverified_page_meta SHA-256 must fail verify_pinned_integrity closed");
    }

    if (mk_has_confined_posix_loader()) {
        std::error_code dir_ec;
        const fs::path tmpdir = fs::temp_directory_path(dir_ec) /
            ("tqllm_mk_perf_" + std::to_string(
#if !defined(_WIN32)
                static_cast<unsigned long long>(getpid())
#else
                0ULL
#endif
            ));
        fs::create_directories(tmpdir, dir_ec);
        CHECK(!dir_ec, "failed to create temp test dir: %s", dir_ec.message().c_str());
        if (!dir_ec) {
            const fs::path page_file = tmpdir / "sample.mhsp";
            const auto wire1 = make_test_mhsp_wire(/*kv_type=*/1u, /*rec_quant=*/1u, 8u);
            auto wire1_same_size = make_test_mhsp_wire(/*kv_type=*/1u, /*rec_quant=*/1u, 8u);
            // Mutate a finite FP32 float inside last_h_nextn (keeps wire valid & identical byte length, changes digest).
            CHECK(wire1_same_size.size() == wire1.size() && wire1_same_size.size() > 16u, "same-size wire");
            {
                const float alt = 0.75f;
                std::memcpy(wire1_same_size.data() + wire1_same_size.size() - 4u, &alt, sizeof(alt));
            }
            const auto wire2 = make_test_mhsp_wire(/*kv_type=*/1u, /*rec_quant=*/1u, 12u);
            write_bytes_file(page_file, wire1);

            MongrelKvHostCache host_cache;
            MongrelKvHostCache other_cache;
            const uint64_t gen0 = host_cache.generation();
            const uint64_t other_gen0 = other_cache.generation();
            const auto s0 = host_cache.stats();

            // 3a. Default mode (immutable_path_cache = false): first load misses digest cache, second hits digest cache.
            MongrelKvConfig cfg = MongrelKvConfig::disabled();
            cfg.allowed_page_dirs.push_back(tmpdir.string());
            cfg.immutable_path_cache = false;

            MongrelKvLoadRequest lr;
            lr.page_path = page_file.string();
            lr.tenant_id = "tenant-a";

            MongrelKvVerifiedPage vp1, vp2;
            const auto e1 = load_and_verify_mongrel_kv(cfg, lr, vp1, &host_cache);
            CHECK(e1.ok(), "default load #1 failed: %s", e1.message.c_str());
            CHECK(!vp1.immutable_verified, "default mutable load must not set immutable_verified");
            CHECK(vp1.cache_generation == gen0, "verified page must record owning host cache generation");
            const auto s1 = host_cache.stats();
            CHECK(s1.digest_misses == s0.digest_misses + 1u, "expected 1 digest miss on cold load");

            const auto e2 = load_and_verify_mongrel_kv(cfg, lr, vp2, &host_cache);
            CHECK(e2.ok(), "default load #2 failed: %s", e2.message.c_str());
            const auto s2 = host_cache.stats();
            CHECK(s2.digest_hits == s1.digest_hits + 1u, "expected 1 digest hit on warm load");
            CHECK(vp2.n_tokens == 8u && vp2.pinned_sha256 == vp1.pinned_sha256, "warm digest hit metadata");

            // Mutable tamper MUST still fail verify_pinned_integrity() closed.
            if (e2.ok() && !vp2.page_bytes.empty()) {
                MongrelKvVerifiedPage tampered = vp2;
                tampered.page_bytes[tampered.page_bytes.size() / 2u] ^= 0x40u;
                CHECK(!tampered.verify_pinned_integrity().ok(),
                      "tampered mutable page must fail verify_pinned_integrity");
            }

            // On-disk replacement in default mode MUST be observed immediately (zero TOCTOU staleness).
            write_bytes_file(page_file, wire2);
            MongrelKvVerifiedPage vp3;
            CHECK(load_and_verify_mongrel_kv(cfg, lr, vp3, &host_cache).ok(), "replaced-file load failed");
            CHECK(vp3.n_tokens == 12u && vp3.pinned_sha256 != vp1.pinned_sha256,
                  "default mode must detect on-disk page replacement immediately");

            // 3b. Opt-in immutable_path_cache = true: caches immutable const shared_page_bytes & sets immutable_verified.
            cfg.immutable_path_cache = true;
            MongrelKvVerifiedPage ivp1, ivp2;
            CHECK(load_and_verify_mongrel_kv(cfg, lr, ivp1, &host_cache).ok(), "immutable cache load #1 failed");
            CHECK(ivp1.immutable_verified && ivp1.page_bytes.empty() && ivp1.shared_page_bytes != nullptr,
                  "immutable cache hit must back page with shared const buffer and immutable_verified=true");
            CHECK(ivp1.verify_pinned_integrity().ok(), "immutable_verified page integrity check");
            const auto s3 = host_cache.stats();
            CHECK(load_and_verify_mongrel_kv(cfg, lr, ivp2, &host_cache).ok(), "immutable cache load #2 failed");
            const auto s4 = host_cache.stats();
            CHECK(s4.immutable_path_hits == s3.immutable_path_hits + 1u, "expected immutable path cache hit");

            // 3c. Race between atomic rename and invalidation: replace page on disk via rename WITHOUT invalidating
            //     `host_cache` (using same-size replacement wire1 vs wire1_same_size). File identity check MUST miss!
            {
                const fs::path tmp_swap1 = tmpdir / ".swap1.tmp";
                write_bytes_file(tmp_swap1, wire1);
                fs::rename(tmp_swap1, page_file, dir_ec);
                CHECK(!dir_ec, "rename swap1 failed");
                MongrelKvVerifiedPage swapped1;
                CHECK(load_and_verify_mongrel_kv(cfg, lr, swapped1, &host_cache).ok(), "post-rename load #1 failed");
                CHECK(swapped1.n_tokens == 8u && swapped1.pinned_sha256 == vp1.pinned_sha256,
                      "file identity check must detect rename without invalidation");

                // Warm hit on wire1, then atomic rename to IDENTICAL-SIZE wire1_same_size (same length, new inode).
                MongrelKvVerifiedPage swapped1_hit;
                const auto sh0 = host_cache.stats();
                CHECK(load_and_verify_mongrel_kv(cfg, lr, swapped1_hit, &host_cache).ok(), "warm load wire1 failed");
                CHECK(host_cache.stats().immutable_path_hits == sh0.immutable_path_hits + 1u,
                      "expected warm immutable hit before same-size rename");

                const fs::path tmp_swap2 = tmpdir / ".swap2.tmp";
                write_bytes_file(tmp_swap2, wire1_same_size);
                fs::rename(tmp_swap2, page_file, dir_ec);
                CHECK(!dir_ec, "rename swap2 failed");
                MongrelKvVerifiedPage swapped2;
                CHECK(load_and_verify_mongrel_kv(cfg, lr, swapped2, &host_cache).ok(), "same-size rename load failed");
                CHECK(swapped2.pinned_sha256 != swapped1.pinned_sha256 &&
                      swapped2.pinned_sha256 == mongrelkv_sha256_hex(wire1_same_size.data(), wire1_same_size.size()),
                      "file identity (st_ino/st_mtim) must catch same-size atomic rename before invalidation");

                // Planting a sidecar manifest without calling invalidate() MUST also miss the path cache!
                const fs::path bogus_manifest = tmpdir / "sample.manifest.json";
                const std::string bad_man = "{not valid json";
                write_bytes_file(bogus_manifest, std::vector<uint8_t>(bad_man.begin(), bad_man.end()));
                MongrelKvVerifiedPage sidecar_probe;
                CHECK(!load_and_verify_mongrel_kv(cfg, lr, sidecar_probe, &host_cache).ok(),
                      "newly planted sidecar manifest must invalidate immutable path hit via file identity");
                fs::remove(bogus_manifest, dir_ec);

#if !defined(_WIN32)
                // 3d. In-place same-size rewrite with mtime restored via utimensat(): ctime MUST bust the cache!
                {
                    write_bytes_file(page_file, wire1);
                    MongrelKvVerifiedPage ip_cold, ip_warm;
                    CHECK(load_and_verify_mongrel_kv(cfg, lr, ip_cold, &host_cache).ok(), "utimensat cold load failed");
                    const auto ip_s0 = host_cache.stats();
                    CHECK(load_and_verify_mongrel_kv(cfg, lr, ip_warm, &host_cache).ok(), "utimensat warm load failed");
                    CHECK(host_cache.stats().immutable_path_hits == ip_s0.immutable_path_hits + 1u,
                          "expected warm hit before in-place utimensat rewrite");

                    struct stat st_orig{};
                    CHECK(::stat(page_file.c_str(), &st_orig) == 0, "stat before utimensat failed");
                    auto rewrite_inplace_restore_mtime = [&]() {
                        const int fd = ::open(page_file.c_str(), O_WRONLY);
                        CHECK(fd >= 0, "open O_WRONLY for in-place rewrite failed");
                        if (fd >= 0) {
                            size_t off = 0u;
                            while (off < wire1_same_size.size()) {
                                const ssize_t n = ::write(fd, wire1_same_size.data() + off,
                                                          wire1_same_size.size() - off);
                                CHECK(n > 0, "in-place write failed");
                                if (n <= 0) break;
                                off += static_cast<size_t>(n);
                            }
                            ::close(fd);
                        }
                        struct timespec ts[2];
#if defined(__APPLE__)
                        ts[0] = st_orig.st_atimespec;
                        ts[1] = st_orig.st_mtimespec;
#else
                        ts[0] = st_orig.st_atim;
                        ts[1] = st_orig.st_mtim;
#endif
                        CHECK(::utimensat(AT_FDCWD, page_file.c_str(), ts, AT_SYMLINK_NOFOLLOW) == 0,
                              "utimensat restore mtime failed");
                    };

                    // Ensure at least one coarse filesystem clock tick elapses before in-place rewrite.
                    std::this_thread::sleep_for(std::chrono::milliseconds(15));
                    rewrite_inplace_restore_mtime();
                    struct stat st_after{};
                    CHECK(::stat(page_file.c_str(), &st_after) == 0, "stat after utimensat failed");
                    auto ctime_eq = [](const struct stat & a, const struct stat & b) noexcept {
#if defined(__APPLE__)
                        return a.st_ctimespec.tv_sec == b.st_ctimespec.tv_sec &&
                               a.st_ctimespec.tv_nsec == b.st_ctimespec.tv_nsec;
#else
                        return a.st_ctim.tv_sec == b.st_ctim.tv_sec &&
                               a.st_ctim.tv_nsec == b.st_ctim.tv_nsec;
#endif
                    };
                    if (ctime_eq(st_orig, st_after)) {
                        // Coarse 1-second timestamp filesystem fallback.
                        std::this_thread::sleep_for(std::chrono::milliseconds(1050));
                        rewrite_inplace_restore_mtime();
                        CHECK(::stat(page_file.c_str(), &st_after) == 0, "stat retry after utimensat failed");
                    }
                    CHECK(st_after.st_dev == st_orig.st_dev && st_after.st_ino == st_orig.st_ino &&
                          st_after.st_size == st_orig.st_size,
                          "in-place rewrite must preserve dev/ino/size");
#if defined(__APPLE__)
                    CHECK(st_after.st_mtimespec.tv_sec == st_orig.st_mtimespec.tv_sec &&
                          st_after.st_mtimespec.tv_nsec == st_orig.st_mtimespec.tv_nsec,
                          "utimensat must preserve mtime");
#else
                    CHECK(st_after.st_mtim.tv_sec == st_orig.st_mtim.tv_sec &&
                          st_after.st_mtim.tv_nsec == st_orig.st_mtim.tv_nsec,
                          "utimensat must preserve mtime");
#endif
                    CHECK(!ctime_eq(st_orig, st_after), "in-place rewrite + utimensat must advance ctime");

                    const auto ip_s1 = host_cache.stats();
                    MongrelKvVerifiedPage ip_reloaded;
                    CHECK(load_and_verify_mongrel_kv(cfg, lr, ip_reloaded, &host_cache).ok(),
                          "load after in-place utimensat rewrite failed");
                    CHECK(host_cache.stats().immutable_path_misses == ip_s1.immutable_path_misses + 1u,
                          "ctime change after in-place utimensat rewrite must miss immutable path cache");
                    CHECK(ip_reloaded.pinned_sha256 ==
                              mongrelkv_sha256_hex(wire1_same_size.data(), wire1_same_size.size()),
                          "ctime invalidation must serve newly rewritten in-place bytes");
                }

                // 3e. Two-directory shadow tests (D1 unreadable chmod 000, D1 > max_page_bytes, D1 bad sidecar):
                //     cache MUST store D2's identity from the descriptors actually read, observe edits/deletes
                //     of D2, and let D1 take precedence & bust D2 once D1 becomes readable / valid!
                {
                    const fs::path d1 = tmpdir / "shadow_d1";
                    const fs::path d2 = tmpdir / "shadow_d2";
                    fs::create_directories(d1, dir_ec);
                    fs::create_directories(d2, dir_ec);
                    CHECK(!dir_ec, "create shadow dirs failed");

                    const auto wire_d1 = make_test_mhsp_wire(/*kv_type=*/1u, /*rec_quant=*/1u, 8u);
                    const auto wire_d2_a = make_test_mhsp_wire(/*kv_type=*/1u, /*rec_quant=*/1u, 12u);
                    const auto wire_d2_b = make_test_mhsp_wire(/*kv_type=*/1u, /*rec_quant=*/1u, 16u);
                    const std::string sha_d1 = mongrelkv_sha256_hex(wire_d1.data(), wire_d1.size());
                    const std::string sha_d2_a = mongrelkv_sha256_hex(wire_d2_a.data(), wire_d2_a.size());
                    const std::string sha_d2_b = mongrelkv_sha256_hex(wire_d2_b.data(), wire_d2_b.size());

                    MongrelKvHostCache shadow_cache;
                    MongrelKvConfig scfg = MongrelKvConfig::disabled();
                    scfg.allowed_page_dirs = {d1.string(), d2.string()};
                    scfg.immutable_path_cache = true;
                    scfg.max_page_bytes = std::max(wire_d1.size(), wire_d2_b.size()) + 128u;

                    // 3e-1. Unreadable D1 (chmod 000) shadowing valid D2.
                    const fs::path d1_unr = d1 / "shadow_unr.mhsp";
                    const fs::path d2_unr = d2 / "shadow_unr.mhsp";
                    write_bytes_file(d1_unr, wire_d1);
                    write_bytes_file(d2_unr, wire_d2_a);
                    CHECK(::chmod(d1_unr.c_str(), 0000) == 0, "chmod 000 on D1 failed");
                    const int probe_fd = ::open(d1_unr.c_str(), O_RDONLY);
                    if (probe_fd >= 0) {
                        // Running with CAP_DAC_OVERRIDE (e.g. root): chmod 000 is bypassed by kernel.
                        ::close(probe_fd);
                    } else {
                        MongrelKvLoadRequest slr;
                        slr.page_path = "shadow_unr.mhsp";
                        slr.tenant_id = "tenant-shadow";

                        MongrelKvBundleFileIdentity pid{};
                        CHECK(mongrelkv_stat_confined_bundle_identity(
                                  scfg.allowed_page_dirs, slr.page_path, {}, {}, scfg.max_page_bytes, pid),
                              "probe should skip unreadable D1 and resolve D2");
                        struct stat st_d2{};
                        CHECK(::stat(d2_unr.c_str(), &st_d2) == 0, "stat D2 failed");
                        CHECK(pid.page_dir_index == 1u && pid.page.ino == static_cast<uint64_t>(st_d2.st_ino),
                              "probe must select D2's dir index & inode, not unreadable D1");

                        MongrelKvVerifiedPage svp1, svp2;
                        CHECK(load_and_verify_mongrel_kv(scfg, slr, svp1, &shadow_cache).ok(),
                              "load should skip unreadable D1 and load D2");
                        CHECK(svp1.n_tokens == 12u && svp1.pinned_sha256 == sha_d2_a,
                              "expected D2 page bytes on first load");
                        const auto ss0 = shadow_cache.stats();
                        CHECK(load_and_verify_mongrel_kv(scfg, slr, svp2, &shadow_cache).ok(),
                              "warm load of D2 failed");
                        CHECK(shadow_cache.stats().immutable_path_hits == ss0.immutable_path_hits + 1u &&
                              svp2.pinned_sha256 == sha_d2_a,
                              "expected immutable cache hit for D2");

                        // Modifying D2 MUST invalidate the cached entry!
                        const fs::path d2_tmp = d2 / ".d2_swap.tmp";
                        write_bytes_file(d2_tmp, wire_d2_b);
                        fs::rename(d2_tmp, d2_unr, dir_ec);
                        CHECK(!dir_ec, "rename D2 failed");
                        MongrelKvVerifiedPage svp_mod;
                        CHECK(load_and_verify_mongrel_kv(scfg, slr, svp_mod, &shadow_cache).ok(),
                              "load after modifying D2 failed");
                        CHECK(svp_mod.n_tokens == 16u && svp_mod.pinned_sha256 == sha_d2_b,
                              "modifying D2 must bust immutable cache entry");

                        // Deleting D2 MUST fail closed (never keep serving cached D2 under D1's stat!).
                        fs::remove(d2_unr, dir_ec);
                        MongrelKvVerifiedPage svp_del;
                        CHECK(!load_and_verify_mongrel_kv(scfg, slr, svp_del, &shadow_cache).ok(),
                              "deleting D2 must invalidate cache and fail closed when D1 is unreadable");

                        // Re-populate & warm D2, then restore D1 readability (chmod 644): D1 MUST take precedence!
                        write_bytes_file(d2_unr, wire_d2_a);
                        MongrelKvVerifiedPage svp_rewarm, svp_rehit;
                        CHECK(load_and_verify_mongrel_kv(scfg, slr, svp_rewarm, &shadow_cache).ok(), "rewarm D2 failed");
                        CHECK(load_and_verify_mongrel_kv(scfg, slr, svp_rehit, &shadow_cache).ok(), "rehit D2 failed");
                        CHECK(::chmod(d1_unr.c_str(), 0644) == 0, "chmod 644 restore on D1 failed");
                        MongrelKvVerifiedPage svp_d1;
                        CHECK(load_and_verify_mongrel_kv(scfg, slr, svp_d1, &shadow_cache).ok(),
                              "load after chmod 644 on D1 failed");
                        CHECK(svp_d1.n_tokens == 8u && svp_d1.pinned_sha256 == sha_d1,
                              "restoring D1 readability must take precedence and bust D2 cache entry");
                        MongrelKvBundleFileIdentity pid_d1{};
                        CHECK(mongrelkv_stat_confined_bundle_identity(
                                  scfg.allowed_page_dirs, slr.page_path, {}, {}, scfg.max_page_bytes, pid_d1) &&
                              pid_d1.page_dir_index == 0u,
                              "probe must now select D1 (index 0)");
                    }
                    (void) ::chmod(d1_unr.c_str(), 0644);

                    // 3e-2. Oversized D1 (> max_page_bytes) shadowing valid D2 (runs for ALL users including root).
                    {
                        const fs::path d1_big = d1 / "shadow_big.mhsp";
                        const fs::path d2_big = d2 / "shadow_big.mhsp";
                        const std::vector<uint8_t> oversized(scfg.max_page_bytes + 64u, 0x5Au);
                        write_bytes_file(d1_big, oversized);
                        write_bytes_file(d2_big, wire_d2_a);

                        MongrelKvLoadRequest blr;
                        blr.page_path = "shadow_big.mhsp";
                        blr.tenant_id = "tenant-shadow-size";

                        MongrelKvBundleFileIdentity pid{};
                        CHECK(mongrelkv_stat_confined_bundle_identity(
                                  scfg.allowed_page_dirs, blr.page_path, {}, {}, scfg.max_page_bytes, pid) &&
                              pid.page_dir_index == 1u,
                              "probe must skip oversized D1 and select D2");

                        MongrelKvVerifiedPage bvp1, bvp2;
                        CHECK(load_and_verify_mongrel_kv(scfg, blr, bvp1, &shadow_cache).ok() &&
                              bvp1.pinned_sha256 == sha_d2_a,
                              "load must skip oversized D1 and load D2");
                        const auto bs0 = shadow_cache.stats();
                        CHECK(load_and_verify_mongrel_kv(scfg, blr, bvp2, &shadow_cache).ok() &&
                              shadow_cache.stats().immutable_path_hits == bs0.immutable_path_hits + 1u,
                              "warm load of D2 must hit immutable cache");

                        // Modifying D2 busts cache.
                        const fs::path d2_tmp = d2 / ".d2_big_swap.tmp";
                        write_bytes_file(d2_tmp, wire_d2_b);
                        fs::rename(d2_tmp, d2_big, dir_ec);
                        MongrelKvVerifiedPage bvp_mod;
                        CHECK(load_and_verify_mongrel_kv(scfg, blr, bvp_mod, &shadow_cache).ok() &&
                              bvp_mod.pinned_sha256 == sha_d2_b,
                              "modifying D2 behind oversized D1 must bust cache");

                        // Deleting D2 fails closed (never serves stale cached D2).
                        fs::remove(d2_big, dir_ec);
                        MongrelKvVerifiedPage bvp_del;
                        CHECK(!load_and_verify_mongrel_kv(scfg, blr, bvp_del, &shadow_cache).ok(),
                              "deleting D2 behind oversized D1 must fail closed");

                        // Restoring D2 & replacing D1 with a valid small page lets D1 take precedence & bust D2!
                        write_bytes_file(d2_big, wire_d2_a);
                        MongrelKvVerifiedPage bvp_warm2;
                        CHECK(load_and_verify_mongrel_kv(scfg, blr, bvp_warm2, &shadow_cache).ok(), "rewarm D2 big");
                        const fs::path d1_tmp = d1 / ".d1_small_swap.tmp";
                        write_bytes_file(d1_tmp, wire_d1);
                        fs::rename(d1_tmp, d1_big, dir_ec);
                        MongrelKvVerifiedPage bvp_d1;
                        CHECK(load_and_verify_mongrel_kv(scfg, blr, bvp_d1, &shadow_cache).ok() &&
                              bvp_d1.pinned_sha256 == sha_d1,
                              "shrinking D1 under max_page_bytes must take precedence and bust D2 entry");
                    }

                    // 3e-3. D1 with symlink sidecar shadowing valid D2: probe and load must both skip D1 to D2.
                    {
                        const fs::path d1_sc = d1 / "shadow_sc.mhsp";
                        const fs::path d1_sc_man = d1 / "shadow_sc.manifest.json";
                        const fs::path d2_sc = d2 / "shadow_sc.mhsp";
                        write_bytes_file(d1_sc, wire_d1);
                        fs::create_symlink(d2_sc, d1_sc_man, dir_ec);
                        write_bytes_file(d2_sc, wire_d2_a);

                        MongrelKvLoadRequest sclr;
                        sclr.page_path = "shadow_sc.mhsp";
                        sclr.tenant_id = "tenant-shadow-sc";
                        MongrelKvVerifiedPage scvp1, scvp2;
                        CHECK(load_and_verify_mongrel_kv(scfg, sclr, scvp1, &shadow_cache).ok() &&
                              scvp1.pinned_sha256 == sha_d2_a,
                              "D1 symlink sidecar must skip to D2");
                        const auto scs0 = shadow_cache.stats();
                        CHECK(load_and_verify_mongrel_kv(scfg, sclr, scvp2, &shadow_cache).ok() &&
                              shadow_cache.stats().immutable_path_hits == scs0.immutable_path_hits + 1u,
                              "D2 behind D1 symlink sidecar must hit immutable cache");

                        fs::remove(d1_sc_man, dir_ec);
                        MongrelKvVerifiedPage scvp_d1;
                        CHECK(load_and_verify_mongrel_kv(scfg, sclr, scvp_d1, &shadow_cache).ok() &&
                              scvp_d1.pinned_sha256 == sha_d1,
                              "removing D1 symlink sidecar must let D1 take precedence and bust D2");
                    }
                }
#endif
            }

            // Tenant isolation MUST still derive distinct isolation_salt on immutable cache hits!
            MongrelKvLoadRequest lr_b = lr;
            lr_b.tenant_id = "tenant-b";
            MongrelKvVerifiedPage ivp_b;
            CHECK(load_and_verify_mongrel_kv(cfg, lr_b, ivp_b, &host_cache).ok(), "immutable cache load tenant-b failed");
            CHECK(ivp_b.isolation_salt != ivp2.isolation_salt,
                  "immutable path cache hit must still enforce per-tenant isolation_salt");

            // Per-request expected_sha256 mismatch MUST fail closed even on immutable cache hit!
            MongrelKvLoadRequest lr_bad = lr;
            lr_bad.expected_sha256 = std::string(64u, '0');
            MongrelKvVerifiedPage ivp_bad;
            CHECK(!load_and_verify_mongrel_kv(cfg, lr_bad, ivp_bad, &host_cache).ok(),
                  "expected_sha256 mismatch must fail closed on immutable cache hit");

            // Owned cache invalidation must bump only THIS cache's generation (zero global state across instances).
            host_cache.invalidate();
            const uint64_t gen1 = host_cache.generation();
            CHECK(gen1 > gen0, "host_cache.invalidate() must advance generation");
            CHECK(other_cache.generation() == other_gen0 && other_cache.stats().digest_entries == 0u,
                  "invalidating one MongrelKvHostCache must not affect an independent cache instance");

            // Stale-generation insert (simulating an in-flight reader racing with invalidation) MUST be dropped!
            {
                MongrelKvImmutablePathKey stale_k{};
                stale_k.allowed_dirs_sha256 = mongrelkv_allowed_dirs_digest(cfg.allowed_page_dirs);
                stale_k.page_path = page_file.string();
                stale_k.policy_sha256 = mongrelkv_policy_digest(cfg);
                MongrelKvBundleFileIdentity cur_id{};
                CHECK(mongrelkv_stat_confined_bundle_identity(
                          cfg.allowed_page_dirs, page_file.string(), {}, {}, cfg.max_page_bytes, cur_id),
                      "stat_confined_bundle_identity failed");
                MongrelKvImmutablePathEntry stale_e{};
                stale_e.shared_page = std::make_shared<const std::vector<uint8_t>>(wire2);
                stale_e.file_id = cur_id;
                host_cache.insert_immutable_path(stale_k, stale_e, gen0);
                MongrelKvImmutablePathEntry probe{};
                CHECK(!host_cache.lookup_immutable_path(stale_k, cur_id, probe),
                      "stale-generation immutable path cache insert must be rejected");
            }

            // Export write must close/verify file BEFORE invalidating the owning host cache.
            const std::string werr = tqserve::mongrelkv_write_confined_page(
                tmpdir.string(), "sample.mhsp", wire1, &host_cache);
            CHECK(werr.empty(), "mongrelkv_write_confined_page failed: %s", werr.c_str());
            CHECK(host_cache.generation() > gen1,
                  "mongrelkv_write_confined_page must invalidate owning host cache after publish");
            MongrelKvVerifiedPage ivp_after;
            CHECK(load_and_verify_mongrel_kv(cfg, lr, ivp_after, &host_cache).ok(), "post-export load failed");
            CHECK(ivp_after.n_tokens == 8u && ivp_after.pinned_sha256 == vp1.pinned_sha256 &&
                  ivp_after.cache_generation == host_cache.generation(),
                  "post-export load must observe exported file and updated generation");

            std::error_code ec;
            fs::remove_all(tmpdir, ec);
        }
    }

    // 4. Gemma 4 persistent device SWA k_min_pos table builder across E2B / E4B / 30L / 60L geometries.
    {
        // E4B (42L): SWA donors 0..22 except global {5,11,17,23}; consumers 24..41 read donor index.
        const std::vector<uint16_t> e4b_skipped = {0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22};
        const auto tbl_e4b = gemma4_build_swa_min_pos_table(42u, e4b_skipped, 0u, 512u);
        CHECK(tbl_e4b.size() == 42u && tbl_e4b[0] == 512 && tbl_e4b[22] == 512 &&
              tbl_e4b[5] == 0 && tbl_e4b[23] == 0 && tbl_e4b[41] == 0,
              "E4B d_swa_min_pos table mismatch");

        // 30L (gemma4-26b-a4b): global {5,11,17,23,29}, all other layers SWA donors.
        const std::vector<uint16_t> skipped_30 = {0, 4, 6, 28};
        const auto tbl_30 = gemma4_build_swa_min_pos_table(30u, skipped_30, 0u, 1024u);
        CHECK(tbl_30.size() == 30u && tbl_30[0] == 1024 && tbl_30[28] == 1024 &&
              tbl_30[5] == 0 && tbl_30[29] == 0,
              "30L d_swa_min_pos table mismatch");

        // 60L (gemma4-31b): high global layer 59 untouched, high SWA donor 58 masked.
        const std::vector<uint16_t> skipped_60 = {0, 28, 58, 99};  // 99 out of bounds ignored safely
        const auto tbl_60 = gemma4_build_swa_min_pos_table(60u, skipped_60, 0u, 2048u);
        CHECK(tbl_60.size() == 60u && tbl_60[58] == 2048 && tbl_60[59] == 0,
              "60L d_swa_min_pos table mismatch");

        // Empty skip range (hi <= lo) must yield all-zero table (standard non-MongrelKV decode).
        const auto tbl_empty = gemma4_build_swa_min_pos_table(30u, skipped_30, 0u, 0u);
        CHECK(tbl_empty.size() == 30u && tbl_empty[0] == 0 && tbl_empty[28] == 0,
              "empty skip range must produce all-zero SWA min_pos table");
    }

    // 5. MongrelKvGpuCacheKey strict tenant, generation, geometry, and position isolation.
    {
        MongrelKvVerifiedPage p;
        p.isolation_salt = "mongrelkv:aaaa";
        p.pinned_sha256 = std::string(64u, '1');
        p.pinned_crc32 = 0x12345678u;
        p.pos_offset = 0u;
        p.captured_token_origin = 0u;
        p.allow_sparse_swa_compaction = true;

        const auto k1 = MongrelKvGpuCacheKey::from_verified(p, 8192u, 0xABCDu, 1u);
        const auto k1_same = MongrelKvGpuCacheKey::from_verified(p, 8192u, 0xABCDu, 1u);
        CHECK(k1 == k1_same, "identical GPU cache keys must match");
        CHECK(k1.cacheable(), "non-zero cache_generation must be GPU-cacheable");
        CHECK(!MongrelKvGpuCacheKey::from_verified(p, 8192u, 0xABCDu, 0u).cacheable(),
              "cache_generation == 0 must bypass GPU cache");

        MongrelKvVerifiedPage p_other_tenant = p;
        p_other_tenant.isolation_salt = "mongrelkv:bbbb";
        CHECK(!(k1 == MongrelKvGpuCacheKey::from_verified(p_other_tenant, 8192u, 0xABCDu, 1u)),
              "GPU cache key must isolate tenants via isolation_salt");
        CHECK(!(k1 == MongrelKvGpuCacheKey::from_verified(p, 8192u, 0xABCDu, 2u)),
              "GPU cache key must invalidate on cache_generation bump");
        CHECK(!(k1 == MongrelKvGpuCacheKey::from_verified(p, 16384u, 0xABCDu, 1u)),
              "GPU cache key must separate context lengths");
        CHECK(!(k1 == MongrelKvGpuCacheKey::from_verified(p, 8192u, 0xBEEFu, 1u)),
              "GPU cache key must separate model geometries");
    }

    // 6. MHSP pages carrying has_mtp != 0 must stay fail-closed in plan_mhsp_hydration()
    //    until explicit MTP layer hydration is implemented.
    {
        const auto base_wire = make_test_mhsp_wire(/*kv_type=*/0u, /*rec_quant=*/0u, 8u);
        mk_mhsp_page_t page{};
        const mk_status_t dec_st = mk_mhsp_decode(base_wire.data(), base_wire.size(), &page);
        CHECK(dec_st == MK_OK, "decode base test MHSP wire failed: %d", int(dec_st));
        if (dec_st == MK_OK) {
            // Append one valid MTP layer row (layer_id = n_layers, layer_type = MK_MHSP_LAYER_TYPE_MTP, KV only).
            const size_t n_old = page.n_layer_rows;
            std::vector<mk_mhsp_layer_t> layers(n_old + 1u);
            for (size_t i = 0; i < n_old; ++i) layers[i] = page.layers[i];
            mk_mhsp_layer_t mtp_row{};
            mtp_row.row.layer_id = static_cast<uint16_t>(page.header.n_layers);
            mtp_row.row.layer_type = MK_MHSP_LAYER_TYPE_MTP;
            mtp_row.row.presence = MK_MHSP_PRESENCE_KV;
            mtp_row.row.pool_stride = page.layers[1].row.pool_stride;
            mtp_row.row.n_pool = page.layers[1].row.n_pool;
            mtp_row.k_bytes = page.layers[1].k_bytes;
            mtp_row.v_bytes = page.layers[1].v_bytes;
            mtp_row.kv_bytes_len = page.layers[1].kv_bytes_len;
            layers[n_old] = mtp_row;

            mk_mhsp_page_t with_mtp = page;
            with_mtp.header.has_mtp = 1u;
            with_mtp.layers = layers.data();
            with_mtp.n_layer_rows = layers.size();

            uint8_t * raw = nullptr;
            size_t raw_len = 0u;
            const mk_status_t enc_st = mk_mhsp_encode(&with_mtp, MK_RECURRENT_FP32, &raw, &raw_len);
            CHECK(enc_st == MK_OK && raw != nullptr && raw_len > 0u,
                  "mk_mhsp_encode with has_mtp=1 failed: %d", int(enc_st));
            if (enc_st == MK_OK && raw != nullptr) {
                std::vector<uint8_t> mtp_wire(raw, raw + raw_len);
                mk_free(raw);

                MongrelKvConfig cfg = MongrelKvConfig::disabled();
                cfg.allow_inline_pages = true;
                MongrelKvLoadRequest lr;
                lr.has_inline_page = true;
                lr.inline_page_bytes = mtp_wire;
                MongrelKvVerifiedPage vp;
                const auto verr = load_and_verify_mongrel_kv(cfg, lr, vp);
                CHECK(verr.ok(), "load_and_verify_mongrel_kv for has_mtp=1 wire failed: %s", verr.message.c_str());
                if (verr.ok()) {
                    MhspTargetContract contract;
                    contract.supports_mhsp = true;
                    contract.context_length = 4096u;
                    MhspHydrationPlan plan;
                    const auto perr = plan_mhsp_hydration(vp, contract, plan);
                    CHECK(!perr.ok() && perr.kind == MongrelKvErrorKind::UnsupportedArchitecture,
                          "MHSP page with has_mtp=1 must fail closed as UnsupportedArchitecture (got ok=%d code=%s)",
                          perr.ok() ? 1 : 0, perr.code.c_str());
                }
            }
            mk_mhsp_page_free(&page);
        }
    }

    // 7. Qwen4 Flash-Next MTP + MHSP policy rules (moved from decode_rules.cpp to respect 2000-line tree hygiene)
    {
        using namespace tqllm::flashnext;
        CHECK(!request_uses_dflash(false, true, 0.f) && request_uses_mtp(false, true, 0.f) &&
                  !request_uses_dflash(false, true, 1.f) && request_uses_mtp(false, true, 1.f),
              "MHSP with DFlash2 suppressed: MTP must handle both greedy and sampled");
        LiveDraftWindow ldw;
        int dummy_calls = 0;
        CHECK(agree_split_drafts(false, false, 4, 3, ldw, false, [&](int &) { ++dummy_calls; }, false) == 4 &&
                  agree_split_drafts(false, false, 4, 3, ldw, false, [&](int &) { ++dummy_calls; }, true) == 0 &&
                  dummy_calls == 0,
              "agree_split_drafts must honor explicit req_drafts when spec enabled and zero when mk_no_spec");
    }

    // 8. Bounded MHSP suffix + reply MTP capacity rules (non-MHSP unchanged, MHSP bounded, clamped, overflow-safe)
    {
        using namespace tqllm::flashnext;
        CHECK(mhsp_mtp_capacity_rows(false, 16u, 32u, 3, 136192) == 136192,
              "non-MHSP must keep full trunk_cap unchanged");
        CHECK(mhsp_mtp_capacity_rows(true, 16u, 32u, 3, 136192) == 1024,
              "long-prefix / short-suffix MHSP must bound MTP cap to 1024 rows");
        CHECK(mhsp_mtp_capacity_rows(true, 320u, 2048u, 3, 136192) == 3072,
              "MHSP suffix + 2048 reply reserve must round up to 3072 rows");
        CHECK(mhsp_mtp_capacity_rows(true, 320u, 5000u, 3, 16384) == 6144,
              "MHSP grow_kept suffix + 5000 reply must bound to 6144 rows (< 16384)");
        CHECK(mhsp_mtp_capacity_rows(true, 4000u, 2000u, 3, 4096) == 4096,
              "MHSP MTP cap must clamp to trunk_cap");
        CHECK(mhsp_mtp_capacity_rows(true, SIZE_MAX, 16u, 3, 8192) == 8192 &&
                  mhsp_mtp_capacity_rows(true, 16u, 16u, 3, 0) == 0,
              "MHSP MTP cap must guard overflow and non-positive trunk_cap");
        // Verify bounded reply_grow_rows for suffix-scoped MTP when trunk still fits.
        const size_t mtp_limit = 262144u - 131072u;
        CHECK(reply_grow_rows(3010u, 4u, 2000u, 3072u, mtp_limit) > 3072u &&
                  reply_grow_rows(3010u, 4u, 2000u, 3072u, mtp_limit) <= 3010u + 2000u + 68u,
              "MHSP reply_grow_rows must grow bounded MTP cap on demand without full-context allocation");
    }

    // 9. Portable small-fixture full-page diagnostics + exact-recommendation retries (ALL platforms):
    //    MHSP/CHSP single-component exceeds cap, inline/base64/page-store/props, and confined disk load.
    {
        struct ScopedEnvVar {
            std::string name;
            bool had_old = false;
            std::string old_val;
            explicit ScopedEnvVar(const char * n) : name(n) {
                if (const char * v = std::getenv(n)) {
                    had_old = true;
                    old_val = v;
                }
            }
            void set(const char * v) const {
#if defined(_WIN32)
                const int rc = _putenv_s(name.c_str(), v ? v : "");
                CHECK(rc == 0, "_putenv_s(%s) failed: %d", name.c_str(), rc);
#else
                const int rc = v ? ::setenv(name.c_str(), v, 1) : ::unsetenv(name.c_str());
                CHECK(rc == 0, "setenv/unsetenv(%s) failed", name.c_str());
#endif
            }
            ~ScopedEnvVar() {
#if defined(_WIN32)
                (void) _putenv_s(name.c_str(), had_old ? old_val.c_str() : "");
#else
                if (had_old) (void) ::setenv(name.c_str(), old_val.c_str(), 1);
                else (void) ::unsetenv(name.c_str());
#endif
            }
        };

        auto parse_hint_min = [](const std::string & msg, const std::string & needle) -> uint64_t {
            const size_t pos = msg.find(needle);
            if (pos == std::string::npos) return 0u;
            const size_t beg = pos + needle.size();
            size_t end = beg;
            while (end < msg.size() && msg[end] >= '0' && msg[end] <= '9') ++end;
            return (end > beg) ? std::stoull(msg.substr(beg, end - beg)) : 0u;
        };

        auto b64_encode = [](const std::vector<uint8_t> & in) -> std::string {
            static constexpr char kTab[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
            std::string out;
            out.reserve(((in.size() + 2u) / 3u) * 4u);
            for (size_t i = 0; i < in.size(); i += 3u) {
                const uint32_t b0 = in[i];
                const uint32_t b1 = (i + 1u < in.size()) ? in[i + 1u] : 0u;
                const uint32_t b2 = (i + 2u < in.size()) ? in[i + 2u] : 0u;
                const uint32_t v = (b0 << 16) | (b1 << 8) | b2;
                out.push_back(kTab[(v >> 18) & 63u]);
                out.push_back(kTab[(v >> 12) & 63u]);
                out.push_back((i + 1u < in.size()) ? kTab[(v >> 6) & 63u] : '=');
                out.push_back((i + 2u < in.size()) ? kTab[v & 63u] : '=');
            }
            return out;
        };

        ScopedEnvVar env_blob("MONGRELKV_MAX_BLOB_BYTES");
        ScopedEnvVar env_dec("MONGRELKV_MAX_DECODED_BYTES");
        env_blob.set(nullptr);
        env_dec.set(nullptr);

        MongrelKvConfig icfg = MongrelKvConfig::disabled();
        icfg.allow_inline_pages = true;
        MongrelKvHostCache cache;

        // (1) MHSP: cap smaller than a single component -> prints FULL-PAGE decoded total & exact knob!
        const auto mhsp_wire = make_test_mhsp_wire(/*kv_type=*/1u, /*rec_quant=*/1u, 8u);
        MongrelKvLoadRequest mlr;
        mlr.has_inline_page = true;
        mlr.inline_page_bytes = mhsp_wire;
        mlr.tenant_id = "mhsp-cap-test";
        MongrelKvConfig m_strict = icfg;
        m_strict.max_decoded_bytes = 512u;
        MongrelKvVerifiedPage mvp;
        const auto merr_cfg = load_and_verify_mongrel_kv(m_strict, mlr, mvp, &cache);
        const uint64_t mhsp_req = parse_hint_min(merr_cfg.message, "set max_decoded_bytes to at least ");
        CHECK(!merr_cfg.ok() && mhsp_req > mhsp_wire.size(),
              "MHSP tight config cap must print exact full-page max_decoded_bytes hint: %s", merr_cfg.message.c_str());
        m_strict.max_decoded_bytes = static_cast<size_t>(mhsp_req - 1u);
        CHECK(!load_and_verify_mongrel_kv(m_strict, mlr, mvp, &cache).ok(), "MHSP req - 1 must fail");
        m_strict.max_decoded_bytes = static_cast<size_t>(mhsp_req);
        CHECK(load_and_verify_mongrel_kv(m_strict, mlr, mvp, &cache).ok(),
              "MHSP retry with exact printed max_decoded_bytes must succeed");

        env_dec.set("512");
        const auto merr_env = load_and_verify_mongrel_kv(icfg, mlr, mvp, &cache);
        const uint64_t mhsp_env_req = parse_hint_min(merr_env.message, "set MONGRELKV_MAX_DECODED_BYTES to at least ");
        CHECK(!merr_env.ok() && mhsp_env_req == mhsp_req,
              "MHSP tight env cap must print exact MONGRELKV_MAX_DECODED_BYTES hint: %s", merr_env.message.c_str());
        env_dec.set(std::to_string(mhsp_env_req).c_str());
        CHECK(load_and_verify_mongrel_kv(icfg, mlr, mvp, &cache).ok(),
              "MHSP retry with exact printed MONGRELKV_MAX_DECODED_BYTES must succeed");
        env_dec.set(nullptr);

        // (2) CHSP: cap smaller than a single Mamba/Attn component -> prints FULL-PAGE total & retry succeeds!
        const auto chsp_wire = make_test_chsp_wire(/*kv_type=*/1u, /*rec_quant=*/1u, 8u);
        MongrelKvLoadRequest clr;
        clr.has_inline_page = true;
        clr.inline_page_bytes = chsp_wire;
        clr.tenant_id = "chsp-cap-test";
        MongrelKvConfig c_strict = icfg;
        c_strict.max_decoded_bytes = 512u;
        MongrelKvVerifiedPage cvp;
        const auto cerr_cfg = load_and_verify_mongrel_kv(c_strict, clr, cvp, &cache);
        const uint64_t chsp_req = parse_hint_min(cerr_cfg.message, "set max_decoded_bytes to at least ");
        CHECK(!cerr_cfg.ok() && chsp_req > chsp_wire.size(),
              "CHSP tight config cap must print exact full-page max_decoded_bytes hint: %s", cerr_cfg.message.c_str());
        c_strict.max_decoded_bytes = static_cast<size_t>(chsp_req - 1u);
        CHECK(!load_and_verify_mongrel_kv(c_strict, clr, cvp, &cache).ok(), "CHSP req - 1 must fail");
        c_strict.max_decoded_bytes = static_cast<size_t>(chsp_req);
        CHECK(load_and_verify_mongrel_kv(c_strict, clr, cvp, &cache).ok(),
              "CHSP retry with exact printed max_decoded_bytes must succeed");

        // (2b) Hybrid bundle verification must honor explicit effective blob limit over env/default
        //      for BOTH MHSP and CHSP (mk_verify_manifest_bundle -> mk_hybrid_envelope_decode_bounded).
        {
            const size_t tight_env = std::min(mhsp_wire.size(), chsp_wire.size()) / 2u;
            env_blob.set(std::to_string(tight_env).c_str());
            MongrelKvConfig hi_hyb = icfg;
            hi_hyb.max_inline_bytes = std::max(mhsp_wire.size(), chsp_wire.size()) + 64u;
            hi_hyb.has_explicit_max_inline_bytes = true;
            CHECK(load_and_verify_mongrel_kv(hi_hyb, mlr, mvp, &cache).ok(),
                  "MHSP load_and_verify_mongrel_kv must succeed when explicit inline cap exceeds tight env");
            CHECK(load_and_verify_mongrel_kv(hi_hyb, clr, cvp, &cache).ok(),
                  "CHSP load_and_verify_mongrel_kv must succeed when explicit inline cap exceeds tight env");

            mk_bundle_policy_t pol{};
            pol.is_hybrid_page = 1;
            CHECK(mk_verify_manifest_bundle(chsp_wire.data(), chsp_wire.size(), nullptr, 0u, nullptr, 0u, 0,
                                            &pol, nullptr) == MK_ERR_SIZE_LIMIT,
                  "mk_verify_manifest_bundle with max_page_bytes=0 must enforce tight env on hybrid page");
            pol.max_page_bytes = chsp_wire.size();
            CHECK(mk_verify_manifest_bundle(chsp_wire.data(), chsp_wire.size(), nullptr, 0u, nullptr, 0u, 0,
                                            &pol, nullptr) == MK_OK,
                  "mk_verify_manifest_bundle with explicit max_page_bytes must override tight env on CHSP");
            pol.max_page_bytes = mhsp_wire.size();
            CHECK(mk_verify_manifest_bundle(mhsp_wire.data(), mhsp_wire.size(), nullptr, 0u, nullptr, 0u, 0,
                                            &pol, nullptr) == MK_OK,
                  "mk_verify_manifest_bundle with explicit max_page_bytes must override tight env on MHSP");
            env_blob.set(nullptr);
            pol.max_page_bytes = chsp_wire.size() - 1u;
            CHECK(mk_verify_manifest_bundle(chsp_wire.data(), chsp_wire.size(), nullptr, 0u, nullptr, 0u, 0,
                                            &pol, nullptr) == MK_ERR_SIZE_LIMIT,
                  "mk_verify_manifest_bundle with explicit max_page_bytes < page_len must fail closed");
            pol.max_page_bytes = kMongrelKvHardMaxPageBytes + 1u;
            CHECK(mk_verify_manifest_bundle(chsp_wire.data(), chsp_wire.size(), nullptr, 0u, nullptr, 0u, 0,
                                            &pol, nullptr) == MK_ERR_SIZE_LIMIT,
                  "mk_verify_manifest_bundle with max_page_bytes > hard max must fail closed");
        }

        // (3) Inline wire + page-store + base64 + /props JSON.
        MongrelKvConfig inl_strict = icfg;
        inl_strict.max_inline_bytes = chsp_wire.size() - 1u;
        const auto ierr_cfg = load_and_verify_mongrel_kv(inl_strict, clr, cvp, &cache);
        const uint64_t inl_req = parse_hint_min(ierr_cfg.message, "set max_inline_bytes to at least ");
        CHECK(!ierr_cfg.ok() && inl_req == chsp_wire.size(),
              "inline tight config cap must print exact max_inline_bytes hint: %s", ierr_cfg.message.c_str());
        inl_strict.max_inline_bytes = static_cast<size_t>(inl_req);
        CHECK(load_and_verify_mongrel_kv(inl_strict, clr, cvp, &cache).ok(),
              "inline retry with exact printed max_inline_bytes must succeed");
        {
            tqserve::MongrelKvPageStore store;
            tqserve::MongrelKvPageStore::Entry pe;
            const std::string reg_err = store.register_page(inl_strict, "chsp", "t1", "h1", chsp_wire, pe, &cache);
            CHECK(reg_err.empty(), "register_page at exact inline cap must succeed: %s", reg_err.c_str());
            inl_strict.max_inline_bytes = chsp_wire.size() - 1u;
            const std::string reg_fail = store.register_page(inl_strict, "chsp", "t1", "h2", chsp_wire, pe, &cache);
            CHECK(parse_hint_min(reg_fail, "set max_inline_bytes to at least ") == chsp_wire.size(),
                  "register_page tight inline cap must print exact minimum hint: %s", reg_fail.c_str());
            // Preverified handle warmed under looser cap MUST NOT bypass tighter decoded cap.
            MongrelKvLoadRequest prev_lr;
            prev_lr.has_inline_page = true;
            prev_lr.shared_inline_page_bytes = pe.wire_bytes.ptr;
            prev_lr.tenant_id = "t1";
            prev_lr.preverified_page_meta = MongrelKvLoadRequest::PreverifiedPageMeta{
                pe.fmt_enum, pe.n_tokens, pe.crc32, pe.sha256};
            MongrelKvConfig prev_tight = icfg;
            prev_tight.max_decoded_bytes = static_cast<size_t>(chsp_req - 1u);
            const auto prev_err = load_and_verify_mongrel_kv(prev_tight, prev_lr, cvp, &cache);
            CHECK(!prev_err.ok() && parse_hint_min(prev_err.message, "set max_decoded_bytes to at least ") == chsp_req,
                  "preverified handle must not bypass tighter max_decoded_bytes: %s", prev_err.message.c_str());
            inl_strict.max_inline_bytes = chsp_wire.size();
        }
        // Bounded C entry points must also fail closed when env is malformed even with explicit bounds.
        env_dec.set("bad");
        mk_chsp_page_t c_bad{};
        CHECK(mk_chsp_decode_bounded(chsp_wire.data(), chsp_wire.size(),
                                     kMongrelKvMaxPageBytes, kMongrelKvDefaultDecodedBytes, &c_bad) != MK_OK,
              "mk_chsp_decode_bounded with explicit bounds must still fail closed on malformed env");
        mk_chsp_page_free(&c_bad);
        env_dec.set(nullptr);
        const std::string chsp_b64 = b64_encode(chsp_wire);
        std::vector<uint8_t> b64_out;
        const auto b64_err = mongrelkv_base64_decode_bounded(
            chsp_b64, chsp_wire.size() - 1u, b64_out, MongrelKvLimitSource::ConfigInline);
        const uint64_t b64_req = parse_hint_min(b64_err.message, "set max_inline_bytes to at least ");
        CHECK(!b64_err.ok() && b64_req == chsp_wire.size(),
              "base64 decode must print exact decoded wire minimum: %s", b64_err.message.c_str());
        CHECK(mongrelkv_base64_decode_bounded(chsp_b64, static_cast<size_t>(b64_req), b64_out,
                                              MongrelKvLimitSource::ConfigInline).ok() && b64_out == chsp_wire,
              "base64 retry with exact printed minimum must succeed");

        env_blob.set(std::to_string(chsp_wire.size() - 1u).c_str());
        const auto ierr_env = load_and_verify_mongrel_kv(icfg, clr, cvp, &cache);
        const uint64_t inl_env_req = parse_hint_min(ierr_env.message, "set MONGRELKV_MAX_BLOB_BYTES to at least ");
        CHECK(!ierr_env.ok() && inl_env_req == chsp_wire.size(),
              "inline tight env cap must print exact MONGRELKV_MAX_BLOB_BYTES hint: %s", ierr_env.message.c_str());
        env_blob.set(std::to_string(inl_env_req).c_str());
        CHECK(load_and_verify_mongrel_kv(icfg, clr, cvp, &cache).ok(),
              "inline retry with exact printed MONGRELKV_MAX_BLOB_BYTES must succeed");

        struct DummyModel {
            struct Caps { bool supported = true; bool hybrid = false; std::string format = "mkkv";
                          std::vector<uint32_t> attn_layers = {5}; std::vector<uint32_t> recr_layers; };
            Caps mongrel_kv_capabilities() const { return {}; }
        } dummy_model;
        const std::string props = tqserve::mongrelkv_props_json(dummy_model, icfg);
        CHECK(props.find("\"mongrel_kv_max_page_bytes\":") != std::string::npos &&
                  props.find("\"mongrel_kv_max_inline_bytes\":" + std::to_string(chsp_wire.size())) != std::string::npos &&
                  props.find("\"mongrel_kv_max_decoded_bytes\":") != std::string::npos,
              "/props JSON must expose page, inline, and decoded ceilings: %s", props.c_str());
        env_blob.set(nullptr);

        // (4) Confined disk size-limit diagnostic + exact retry (POSIX).
#if !defined(_WIN32)
        {
            const fs::path tmp_dir = fs::temp_directory_path() /
                ("tqllm_mk_disk_cap_" + std::to_string(static_cast<long long>(::getpid())));
            std::error_code ec;
            fs::remove_all(tmp_dir, ec);
            fs::create_directories(tmp_dir, ec);
            const fs::path pfile = tmp_dir / "small.chsp";
            write_bytes_file(pfile, chsp_wire);
            MongrelKvConfig dcfg = MongrelKvConfig::disabled();
            dcfg.allowed_page_dirs.push_back(tmp_dir.string());
            dcfg.max_page_bytes = chsp_wire.size() - 1u;
            dcfg.has_explicit_max_page_bytes = true;
            MongrelKvLoadRequest dlr;
            dlr.page_path = "small.chsp";
            dlr.tenant_id = "disk-cap-test";
            MongrelKvVerifiedPage dvp;
            const auto derr_cfg = load_and_verify_mongrel_kv(dcfg, dlr, dvp, &cache);
            const uint64_t disk_req = parse_hint_min(derr_cfg.message, "set --mongrel-kv-max-page-bytes to at least ");
            CHECK(!derr_cfg.ok() && disk_req == chsp_wire.size(),
                  "disk tight CLI cap must print exact --mongrel-kv-max-page-bytes hint: %s", derr_cfg.message.c_str());
            dcfg.max_page_bytes = static_cast<size_t>(disk_req);
            dcfg.immutable_path_cache = true;
            CHECK(load_and_verify_mongrel_kv(dcfg, dlr, dvp, &cache).ok(),
                  "disk retry with exact printed --mongrel-kv-max-page-bytes must succeed");
            // Warmed immutable_path_cache entry MUST NOT bypass a subsequent tighter decoded cap!
            dcfg.max_decoded_bytes = static_cast<size_t>(chsp_req - 1u);
            const auto imm_err = load_and_verify_mongrel_kv(dcfg, dlr, dvp, &cache);
            CHECK(!imm_err.ok() && parse_hint_min(imm_err.message, "set max_decoded_bytes to at least ") == chsp_req,
                  "warmed immutable_path_cache must not bypass tighter max_decoded_bytes: %s", imm_err.message.c_str());

            MongrelKvConfig dcfg_def = MongrelKvConfig::disabled();
            dcfg_def.allowed_page_dirs.push_back(tmp_dir.string());
            env_blob.set(std::to_string(chsp_wire.size() - 1u).c_str());
            const auto derr_env = load_and_verify_mongrel_kv(dcfg_def, dlr, dvp, &cache);
            const uint64_t disk_env_req = parse_hint_min(derr_env.message, "set MONGRELKV_MAX_BLOB_BYTES to at least ");
            CHECK(!derr_env.ok() && disk_env_req == chsp_wire.size(),
                  "disk tight env cap must print exact MONGRELKV_MAX_BLOB_BYTES hint: %s", derr_env.message.c_str());
            env_blob.set(std::to_string(disk_env_req).c_str());
            CHECK(load_and_verify_mongrel_kv(dcfg_def, dlr, dvp, &cache).ok(),
                  "disk retry with exact printed MONGRELKV_MAX_BLOB_BYTES must succeed");
            // Explicit CLI disk cap higher than tight env must also pass hybrid bundle verification on disk.
            env_blob.set("256");
            MongrelKvConfig dcfg_hi = MongrelKvConfig::disabled();
            dcfg_hi.allowed_page_dirs.push_back(tmp_dir.string());
            dcfg_hi.max_page_bytes = chsp_wire.size() + 64u;
            dcfg_hi.has_explicit_max_page_bytes = true;
            CHECK(load_and_verify_mongrel_kv(dcfg_hi, dlr, dvp, &cache).ok(),
                  "disk CHSP load must succeed when explicit --mongrel-kv-max-page-bytes exceeds tight env");
            env_blob.set(nullptr);
            fs::remove_all(tmp_dir, ec);
        }
#endif
    }
}
