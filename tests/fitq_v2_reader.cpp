// Unit tests for FITQ 2.0 manifest parsing, codec decode/A8 Block-128 matvec,
// 128-block reordering, HfFolder/NemoChonk mapping, and physical GGUF refusal.
#include "fitq_codec.hpp"
#include "fitq_mat.hpp"
#include "fitq_v2.hpp"
#include "gguf.hpp"
#include "hf_folder.hpp"
#include "os_file.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

namespace fs = std::filesystem;
using namespace tqllm;

int failures = 0;

void check(bool cond, const char * msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++failures;
    }
}

template <class Fn>
void check_throws(Fn && fn, const char * msg) {
    try {
        fn();
        std::fprintf(stderr, "FAIL (expected throw): %s\n", msg);
        ++failures;
    } catch (const std::exception &) {
    }
}

struct StEntry {
    std::string dtype;
    std::vector<uint64_t> shape;
    std::vector<char> bytes;
};

void write_file(const fs::path & p, const std::string & text) {
    fs::create_directories(p.parent_path());
    std::ofstream out(p, std::ios::binary);
    out.write(text.data(), std::streamsize(text.size()));
    check(bool(out), "write_file succeeded");
}

void write_safetensors(const fs::path & p, const std::map<std::string, StEntry> & entries) {
    fs::create_directories(p.parent_path());
    std::string hdr = "{";
    uint64_t off = 0;
    bool first = true;
    for (const auto & [name, e] : entries) {
        if (!first) hdr += ",";
        first = false;
        hdr += "\"" + name + "\":{\"dtype\":\"" + e.dtype + "\",\"shape\":[";
        for (size_t i = 0; i < e.shape.size(); ++i) {
            if (i) hdr += ",";
            hdr += std::to_string(e.shape[i]);
        }
        const uint64_t end = off + e.bytes.size();
        hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(end) + "]}";
        off = end;
    }
    hdr += "}";
    while (hdr.size() % 8) hdr.push_back(' ');
    const uint64_t hlen = hdr.size();
    std::ofstream out(p, std::ios::binary);
    out.write(reinterpret_cast<const char *>(&hlen), 8);
    out.write(hdr.data(), std::streamsize(hdr.size()));
    for (const auto & [_, e] : entries) {
        if (!e.bytes.empty()) out.write(e.bytes.data(), std::streamsize(e.bytes.size()));
    }
    check(bool(out), "write_safetensors succeeded");
}

uint32_t lcg(uint32_t & state) {
    state = state * 1664525u + 1013904223u;
    return state;
}

StEntry make_u32_random(const std::vector<uint64_t> & shape, uint32_t seed) {
    uint64_t count = 1;
    for (uint64_t d : shape) count *= d;
    StEntry e{"U32", shape, std::vector<char>(size_t(count * 4u))};
    uint32_t s = seed;
    for (uint64_t i = 0; i < count; ++i) {
        const uint32_t v = lcg(s);
        std::memcpy(e.bytes.data() + i * 4u, &v, 4u);
    }
    return e;
}

StEntry make_u8_const(const std::vector<uint64_t> & shape, uint8_t val) {
    uint64_t count = 1;
    for (uint64_t d : shape) count *= d;
    return StEntry{"U8", shape, std::vector<char>(size_t(count), char(val))};
}

StEntry make_f32_scales(uint64_t rows, uint32_t seed) {
    StEntry e{"F32", {rows}, std::vector<char>(size_t(rows * 4u))};
    uint32_t s = seed;
    for (uint64_t i = 0; i < rows; ++i) {
        const float v = 0.01f + 0.02f * float(lcg(s) & 0xffffu) / 65535.0f;
        std::memcpy(e.bytes.data() + i * 4u, &v, 4u);
    }
    return e;
}

StEntry make_bf16_const(const std::vector<uint64_t> & shape, float val) {
    uint64_t count = 1;
    for (uint64_t d : shape) count *= d;
    uint32_t bits = 0;
    std::memcpy(&bits, &val, 4);
    const uint16_t bf = uint16_t((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
    StEntry e{"BF16", shape, std::vector<char>(size_t(count * 2u))};
    for (uint64_t i = 0; i < count; ++i) std::memcpy(e.bytes.data() + i * 2u, &bf, 2u);
    return e;
}

StEntry make_f32_const(const std::vector<uint64_t> & shape, float val) {
    uint64_t count = 1;
    for (uint64_t d : shape) count *= d;
    StEntry e{"F32", shape, std::vector<char>(size_t(count * 4u))};
    for (uint64_t i = 0; i < count; ++i) std::memcpy(e.bytes.data() + i * 4u, &val, 4u);
    return e;
}

std::vector<char> make_fitq2_payload_mem(uint8_t code, uint32_t rows, uint32_t cols, bool rot_out,
                                         uint32_t seed, bool as_slot = false) {
    const uint32_t tile_b = fitq_tile_bytes(code);
    const uint32_t kt = cols / 16u;
    const uint32_t nt = rows / 16u;
    FitqMat hdr{};
    hdr.code = code;
    hdr.rot_in_log2 = 7;
    hdr.rot_out_log2 = rot_out ? 7 : 0;
    hdr.flags = uint8_t(kFitqV2Flags | kFitqFlagInSign | (rot_out ? kFitqFlagOutSign : 0u));
    hdr.rows = rows;
    hdr.cols = cols;
    hdr.sign_bytes = (cols / 32u) * 4u;
    hdr.row_scale_bytes = rows * 4u;
    hdr.out_sign_bytes = rot_out ? (rows / 32u) * 4u : 0u;
    hdr.stream_bytes = kt * nt * tile_b;
    hdr.slot_bytes = as_slot ? fitq::fitq2_slot_bytes(hdr) : 0u;
    hdr.unit = code == 3 ? 0.14546477794647217f : (code == 5 ? 0.033017490059137344f : 0.0354977548122406f);
    hdr.centre = fitq_code_centre(code);

    const uint64_t st_off = fitq_stream_offset(hdr, as_slot);
    const size_t total = as_slot ? size_t(hdr.slot_bytes) : size_t(st_off + hdr.stream_bytes);
    std::vector<char> buf(total, 0);
    std::memcpy(buf.data(), &hdr, sizeof hdr);

    const auto in_s = make_u32_random({cols / 32u}, seed + 1);
    const auto sr = make_f32_scales(rows, seed + 2);
    const auto st = make_u32_random({kt, nt, tile_b / 4u}, seed + 4);
    std::memcpy(buf.data() + sizeof hdr, in_s.bytes.data(), in_s.bytes.size());
    std::memcpy(buf.data() + sizeof hdr + hdr.sign_bytes, sr.bytes.data(), sr.bytes.size());
    if (rot_out) {
        const auto out_s = make_u32_random({rows / 32u}, seed + 3);
        std::memcpy(buf.data() + sizeof hdr + hdr.sign_bytes + hdr.row_scale_bytes,
                    out_s.bytes.data(), out_s.bytes.size());
    }
    std::memcpy(buf.data() + st_off, st.bytes.data(), st.bytes.size());
    return buf;
}

// Tile values of an independent decoder that was checked against the original weights of published FITQ 2.0 files: decoders
// that agree with each other can still share a wrong code (fq6 was read as three nibbles, 3 c + 5 f).
void test_tile_values() {
    struct Case { uint8_t code; int row0[16]; uint32_t fnv; };  // first row of the 16x16 tile, FNV-1a of all 256 values
    const Case cases[] = {
        {3, {12, 23, 19, 18, 7, 23, 23, 14, 13, 11, 24, 25, 21, 21, 11, 15}, 0x71cb6d73u},
        {5, {144, 147, 113, 159, 142, 50, 137, 64, 173, 129, 141, 111, 140, 183, 76, 110}, 0x63fb07a8u},
        {kFitqCodeFq6, {148, 115, 150, 131, 150, 72, 115, 54, 126, 159, 138, 80, 167, 128, 103, 132}, 0x8e576968u},
    };
    for (const auto & tc : cases) {
        const uint32_t tile_b = fitq_tile_bytes(tc.code);
        FitqMat hdr{};
        hdr.code = tc.code;
        hdr.rot_in_log2 = 7;
        hdr.flags = uint8_t(kFitqV2Flags | kFitqFlagInSign);
        hdr.rows = hdr.cols = 128;
        hdr.sign_bytes = 16;
        hdr.row_scale_bytes = 128 * 4;
        hdr.stream_bytes = 64 * tile_b;
        hdr.unit = 1.0f;
        hdr.centre = fitq_code_centre(tc.code);
        std::vector<char> raw(size_t(fitq_stream_offset(hdr, false)) + hdr.stream_bytes, 0);
        std::memcpy(raw.data(), &hdr, sizeof hdr);
        const float one = 1.0f;
        for (size_t r = 0; r < 128; ++r) std::memcpy(raw.data() + sizeof hdr + 16 + 4 * r, &one, 4);
        uint32_t x = 12345;
        for (uint32_t w = 0; w < tile_b / 4; ++w) {
            x = x * 1664525u + 1013904223u;
            std::memcpy(raw.data() + fitq_stream_offset(hdr, false) + 4 * w, &x, 4);
        }
        std::vector<float> weights(128 * 128);
        fitq::decode_mat_original(tc.code, raw, 128, 128, weights.data());
        std::vector<double> stored(weights.begin(), weights.end());  // back to the stored basis: the lattice value minus the centre
        fitq::rotate(stored, 128, std::vector<uint8_t>(stored.size(), 0), fitq::Rotation::forward);
        uint32_t fnv = 2166136261u;
        bool first = true;
        for (size_t r = 0; r < 16; ++r)
            for (size_t c = 0; c < 16; ++c) {
                const int q = int(std::lround(stored[r * 128 + c] + double(hdr.centre)));
                if (r == 0 && q != tc.row0[c]) first = false;
                fnv = (fnv ^ uint32_t(q)) * 16777619u;
            }
        check(first && fnv == tc.fnv, ("tile values of FITQ 2.0 code " + std::to_string(int(tc.code))).c_str());
    }
}

void test_codec_and_a8_matvec() {
    std::printf("-- test_codec_and_a8_matvec --\n");
    struct Case { uint8_t code; uint32_t rows; uint32_t cols; bool rot_out; bool slot; };
    const Case cases[] = {
        {3, 128, 256, true, false},
        {3, 256, 128, true, true},
        {5, 256, 256, true, false},
        {8, 128, 256, true, false},
        {8, 256, 256, false, false},
        {5, 128, 8320, true, false},  // cols > 8192 (breaks FITQ 1.0 limit)
    };
    uint32_t seed = 100;
    for (const auto & tc : cases) {
        seed += 17;
        const auto raw = make_fitq2_payload_mem(tc.code, tc.rows, tc.cols, tc.rot_out, seed, tc.slot);
        std::vector<float> W(size_t(tc.rows) * size_t(tc.cols), 0.0f);
        fitq::decode_mat_original(tc.code, raw, tc.rows, tc.cols, W.data());

        double energy = 0.0;
        bool all_finite = true;
        for (float v : W) {
            if (!std::isfinite(v)) all_finite = false;
            energy += double(v) * double(v);
        }
        check(all_finite && energy > 1e-4, "decode_mat_original finite and non-zero");

        std::vector<float> x(tc.cols);
        uint32_t xs = seed + 99;
        for (uint32_t c = 0; c < tc.cols; ++c) {
            x[c] = (float(int(lcg(xs) & 1023u) - 512)) / 256.0f;
        }
        std::vector<float> y_a8(tc.rows, 0.0f);
        fitq::fitq2_a8_block128_matvec(raw, x.data(), y_a8.data(), tc.rows, tc.cols);

        double sum_sq_err = 0.0, sum_sq_ref = 0.0;
        for (uint32_t r = 0; r < tc.rows; ++r) {
            double ref = 0.0;
            for (uint32_t c = 0; c < tc.cols; ++c) ref += double(W[size_t(r) * tc.cols + c]) * double(x[c]);
            const double diff = double(y_a8[r]) - ref;
            sum_sq_err += diff * diff;
            sum_sq_ref += ref * ref;
        }
        const double rel_rmse = std::sqrt(sum_sq_err / std::max(sum_sq_ref, 1e-12));
        check(rel_rmse < 0.015, "fitq2_a8_block128_matvec matches W*x within A8 int8 tolerance");
    }

    // Zero input exercises peak=1e-8f floor and produces exact zeros.
    {
        const auto raw0 = make_fitq2_payload_mem(5, 128, 256, true, 505, false);
        std::vector<float> xz(256, 0.0f), yz(128, 1.0f);
        fitq::fitq2_a8_block128_matvec(raw0, xz.data(), yz.data(), 128, 256);
        bool all_zero = true;
        for (float v : yz) if (v != 0.0f) all_zero = false;
        check(all_zero, "fitq2_a8_block128_matvec zero input produces zero output");

        // Non-finite input must throw (no UB / silent NaN suppression).
        xz[7] = std::numeric_limits<float>::quiet_NaN();
        check_throws([&] { fitq::fitq2_a8_block128_matvec(raw0, xz.data(), yz.data(), 128, 256); },
                     "fitq2_a8_block128_matvec rejects NaN input");
        xz[7] = std::numeric_limits<float>::infinity();
        check_throws([&] { fitq::fitq2_a8_block128_matvec(raw0, xz.data(), yz.data(), 128, 256); },
                     "fitq2_a8_block128_matvec rejects Inf input");
    }

    // Verify 128-row output block reordering is exact vs decoding then permuting rows.
    const auto raw = make_fitq2_payload_mem(5, 384, 256, true, 777, false);
    const std::vector<uint32_t> order = {2, 0, 1};
    const auto reord = fitq::reorder_fitq2_payload(raw, order, 128, 0, {}, 0, 0);
    std::vector<float> w_orig(384u * 256u), w_reord(384u * 256u);
    fitq::decode_mat_original(5, raw, 384, 256, w_orig.data());
    fitq::decode_mat_original(5, reord, 384, 256, w_reord.data());
    float max_diff = 0.0f;
    for (size_t blk = 0; blk < 3; ++blk) {
        const size_t src_blk = order[blk];
        for (size_t i = 0; i < 128u * 256u; ++i) {
            max_diff = std::max(max_diff, std::fabs(w_reord[blk * 128u * 256u + i] - w_orig[src_blk * 128u * 256u + i]));
        }
    }
    check(max_diff == 0.0f, "reorder_fitq2_payload row permutation matches exact decoded row permutation");

    // Verify combined row + col reordering with non-zero offset and on padded slot.
    const auto raw_slot = make_fitq2_payload_mem(3, 384, 256, true, 888, true);
    const auto creord = fitq::reorder_fitq2_payload(raw_slot, {1, 0}, 128, 128, {1, 0}, 128, 0);
    std::vector<float> ws_orig(384u * 256u), ws_reord(384u * 256u);
    fitq::decode_mat_original(3, raw_slot, 384, 256, ws_orig.data());
    fitq::decode_mat_original(3, creord, 384, 256, ws_reord.data());
    float max_cdiff = 0.0f;
    for (size_t r = 0; r < 384u; ++r) {
        const size_t sr = r < 128u ? r : (r < 256u ? r + 128u : r - 128u);
        for (size_t c = 0; c < 128u; ++c) {
            max_cdiff = std::max(max_cdiff, std::fabs(ws_reord[r * 256u + c] - ws_orig[sr * 256u + 128u + c]));
            max_cdiff = std::max(max_cdiff, std::fabs(ws_reord[r * 256u + 128u + c] - ws_orig[sr * 256u + c]));
        }
    }
    check(max_cdiff == 0.0f, "reorder_fitq2_payload combined row+col+offset on padded slot matches exact decode");

    // Negative codec & reorder checks: crafted OOB header, bad flags, unaligned slot, zero s_row.
    {
        std::vector<char> crafted(sizeof(FitqMat), 0);
        FitqMat bad{};
        bad.code = 5;
        bad.rot_in_log2 = 7;
        bad.rot_out_log2 = 7;
        bad.flags = kFitqV2Flags | kFitqFlagInSign | kFitqFlagOutSign;
        bad.rows = 256;
        bad.cols = 0;
        std::memcpy(crafted.data(), &bad, sizeof bad);
        check_throws([&] { (void) fitq::reorder_fitq2_payload(crafted, {1, 0}, 128, 0, {}, 0, 0); },
                     "reorder_fitq2_payload rejects crafted zero-col header");
    }

    auto bad_flags = raw;
    FitqMat hdr{};
    std::memcpy(&hdr, bad_flags.data(), sizeof hdr);
    hdr.flags &= uint8_t(~kFitqFlagA8Block128);
    std::memcpy(bad_flags.data(), &hdr, sizeof hdr);
    check_throws([&] { fitq::decode_mat_original(5, bad_flags, 384, 256, w_orig.data()); },
                 "decode_mat_original rejects partial v2 flags");

    auto bad_scale = raw;
    const float zero_f = 0.0f;
    std::memcpy(bad_scale.data() + sizeof(FitqMat) + hdr.sign_bytes, &zero_f, 4);
    check_throws([&] { fitq::decode_mat_original(5, bad_scale, 384, 256, w_orig.data()); },
                 "decode_mat_original rejects zero F32 row scale");

    // Dense vertical concatenation: 2/3/4 parts across fq3p5/fq5/fq6 and rot_out={false,true}.
    {
        auto copy_in_signs = [](std::vector<char> & dst, const std::vector<char> & src) {
            FitqMat hs{};
            std::memcpy(&hs, src.data(), sizeof hs);
            std::memcpy(dst.data() + sizeof(FitqMat), src.data() + sizeof(FitqMat), hs.sign_bytes);
        };
        struct ConcatCase { uint8_t code; uint32_t cols; bool rot_out; std::vector<uint32_t> part_rows; };
        const ConcatCase ccases[] = {
            {5, 256, true,  {128, 384, 256, 128}},  // 4-way GDP Q+K+V+G
            {5, 256, true,  {256, 128, 128}},       // 3-way DSA Q+K+V
            {3, 256, true,  {128, 256}},            // 2-way fq3p5
            {8, 256, false, {128, 256, 128}},       // 3-way fq6 rot_out=1
        };
        uint32_t cseed = 1234;
        for (const auto & cc : ccases) {
            std::vector<std::vector<char>> parts;
            std::vector<std::span<const char>> spans;
            uint32_t tot_r = 0;
            for (size_t i = 0; i < cc.part_rows.size(); ++i) {
                auto p = make_fitq2_payload_mem(cc.code, cc.part_rows[i], cc.cols, cc.rot_out, cseed += 29, false);
                if (i > 0) copy_in_signs(p, parts[0]);
                parts.push_back(std::move(p));
                tot_r += cc.part_rows[i];
            }
            for (const auto & p : parts) spans.emplace_back(p.data(), p.size());
            std::vector<char> merged;
            check(fitq::try_concat_fitq2_dense_payloads(spans, merged),
                  "try_concat_fitq2_dense_payloads succeeds on compatible dense parts");
            FitqMat merged_hdr{};
            std::memcpy(&merged_hdr, merged.data(), sizeof(merged_hdr));
            check(merged_hdr.slot_bytes == 0 && merged_hdr.rows == tot_r && merged_hdr.cols == cc.cols,
                  "try_concat_fitq2_dense_payloads preserves dense slot_bytes == 0 and merged dims");

            std::vector<float> w_merged(size_t(tot_r) * size_t(cc.cols), 0.0f);
            fitq::decode_mat_original(cc.code, merged, tot_r, cc.cols, w_merged.data());
            uint32_t r_off = 0;
            float max_wdiff = 0.0f;
            for (size_t i = 0; i < parts.size(); ++i) {
                std::vector<float> wp(size_t(cc.part_rows[i]) * size_t(cc.cols), 0.0f);
                fitq::decode_mat_original(cc.code, parts[i], cc.part_rows[i], cc.cols, wp.data());
                for (size_t j = 0; j < wp.size(); ++j) {
                    max_wdiff = std::max(max_wdiff, std::fabs(w_merged[size_t(r_off) * cc.cols + j] - wp[j]));
                }
                r_off += cc.part_rows[i];
            }
            check(max_wdiff == 0.0f, "try_concat_fitq2_dense_payloads decoded weights bit-exact");

            std::vector<float> x(cc.cols);
            uint32_t xs = cseed + 5;
            for (uint32_t c = 0; c < cc.cols; ++c) x[c] = float(int(lcg(xs) & 1023u) - 512) / 256.0f;
            std::vector<float> y_merged(tot_r, 0.0f);
            fitq::fitq2_a8_block128_matvec(merged, x.data(), y_merged.data(), tot_r, cc.cols);
            r_off = 0;
            float max_ydiff = 0.0f;
            for (size_t i = 0; i < parts.size(); ++i) {
                std::vector<float> yp(cc.part_rows[i], 0.0f);
                fitq::fitq2_a8_block128_matvec(parts[i], x.data(), yp.data(), cc.part_rows[i], cc.cols);
                for (uint32_t r = 0; r < cc.part_rows[i]; ++r) {
                    max_ydiff = std::max(max_ydiff, std::fabs(y_merged[r_off + r] - yp[r]));
                }
                r_off += cc.part_rows[i];
            }
            check(max_ydiff == 0.0f, "try_concat_fitq2_dense_payloads A8 matvec bit-exact");
        }

        auto p0 = make_fitq2_payload_mem(5, 128, 256, true, 9001, false);
        auto p1 = make_fitq2_payload_mem(5, 128, 256, true, 9055, false);
        std::vector<char> out_bad(16, 1);
        check(!fitq::try_concat_fitq2_dense_payloads({}, out_bad) && out_bad.empty(),
              "try_concat_fitq2_dense_payloads rejects 0 parts and clears out");
        out_bad.assign(16, 2);
        const std::array<std::span<const char>, 1> one_span{{{p0.data(), p0.size()}}};
        check(!fitq::try_concat_fitq2_dense_payloads(one_span, out_bad) && out_bad.empty(),
              "try_concat_fitq2_dense_payloads rejects <2 parts");
        out_bad.assign(16, 3);
        const std::array<std::span<const char>, 2> mismatch_signs{{{p0.data(), p0.size()}, {p1.data(), p1.size()}}};
        check(!fitq::try_concat_fitq2_dense_payloads(mismatch_signs, out_bad) && out_bad.empty(),
              "try_concat_fitq2_dense_payloads rejects mismatched in_signs and clears out");
        auto p_fq6 = make_fitq2_payload_mem(8, 128, 256, true, 9099, false);
        copy_in_signs(p_fq6, p0);
        const std::array<std::span<const char>, 2> mismatch_code{{{p0.data(), p0.size()}, {p_fq6.data(), p_fq6.size()}}};
        check(!fitq::try_concat_fitq2_dense_payloads(mismatch_code, out_bad),
              "try_concat_fitq2_dense_payloads rejects mismatched code");
        auto p_no_out = make_fitq2_payload_mem(5, 128, 256, false, 9111, false);
        copy_in_signs(p_no_out, p0);
        const std::array<std::span<const char>, 2> mismatch_rot{{{p0.data(), p0.size()}, {p_no_out.data(), p_no_out.size()}}};
        check(!fitq::try_concat_fitq2_dense_payloads(mismatch_rot, out_bad),
              "try_concat_fitq2_dense_payloads rejects mismatched rot_out");
        auto p_cols = make_fitq2_payload_mem(5, 128, 384, true, 9122, false);
        const std::array<std::span<const char>, 2> mismatch_cols{{{p0.data(), p0.size()}, {p_cols.data(), p_cols.size()}}};
        check(!fitq::try_concat_fitq2_dense_payloads(mismatch_cols, out_bad),
              "try_concat_fitq2_dense_payloads rejects mismatched cols");
        copy_in_signs(p1, p0);
        // Self-aliasing safety: part 0 views `out` itself.
        {
            std::vector<char> alias_out = p0;
            const std::array<std::span<const char>, 2> alias_parts{{{alias_out.data(), alias_out.size()}, {p1.data(), p1.size()}}};
            check(fitq::try_concat_fitq2_dense_payloads(alias_parts, alias_out),
                  "try_concat_fitq2_dense_payloads handles self-aliasing out");
            std::vector<char> ref_out;
            const std::array<std::span<const char>, 2> ref_parts{{{p0.data(), p0.size()}, {p1.data(), p1.size()}}};
            check(fitq::try_concat_fitq2_dense_payloads(ref_parts, ref_out) && alias_out == ref_out,
                  "try_concat_fitq2_dense_payloads self-alias output is bit-exact");
        }
        auto p_unit = p1;
        FitqMat hu{};
        std::memcpy(&hu, p_unit.data(), sizeof hu);
        hu.unit *= 1.25f;
        std::memcpy(p_unit.data(), &hu, sizeof hu);
        const std::array<std::span<const char>, 2> mismatch_unit{{{p0.data(), p0.size()}, {p_unit.data(), p_unit.size()}}};
        check(!fitq::try_concat_fitq2_dense_payloads(mismatch_unit, out_bad),
              "try_concat_fitq2_dense_payloads rejects mismatched unit");
        auto p_trunc = p1;
        p_trunc.resize(p_trunc.size() - 4);
        const std::array<std::span<const char>, 2> trunc_parts{{{p0.data(), p0.size()}, {p_trunc.data(), p_trunc.size()}}};
        check(!fitq::try_concat_fitq2_dense_payloads(trunc_parts, out_bad),
              "try_concat_fitq2_dense_payloads rejects truncated part");
        auto p_v1 = p1;
        FitqMat hv1{};
        std::memcpy(&hv1, p_v1.data(), sizeof hv1);
        hv1.flags &= uint8_t(~kFitqV2Flags);
        std::memcpy(p_v1.data(), &hv1, sizeof hv1);
        const std::array<std::span<const char>, 2> v1_parts{{{p0.data(), p0.size()}, {p_v1.data(), p_v1.size()}}};
        check(!fitq::try_concat_fitq2_dense_payloads(v1_parts, out_bad),
              "try_concat_fitq2_dense_payloads rejects FITQ 1.0 flags");
        auto p_slot0 = make_fitq2_payload_mem(5, 128, 256, true, 9200, true);
        auto p_slot1 = make_fitq2_payload_mem(5, 128, 256, true, 9210, true);
        copy_in_signs(p_slot1, p_slot0);
        const std::array<std::span<const char>, 2> slot_parts{{{p_slot0.data(), p_slot0.size()}, {p_slot1.data(), p_slot1.size()}}};
        check(!fitq::try_concat_fitq2_dense_payloads(slot_parts, out_bad),
              "try_concat_fitq2_dense_payloads rejects expert slots");
        copy_in_signs(p_slot1, p0);
        const std::array<std::span<const char>, 2> mixed_slot{{{p0.data(), p0.size()}, {p_slot1.data(), p_slot1.size()}}};
        check(!fitq::try_concat_fitq2_dense_payloads(mixed_slot, out_bad),
              "try_concat_fitq2_dense_payloads rejects mixed dense + expert slot");
        // 32-bit stream_bytes overflow: 210,000 copies of 128x256 fq5 (20,480 B stream each = 4.30 GB > UINT32_MAX).
        {
            std::vector<std::span<const char>> many(210000u, std::span<const char>{p0.data(), p0.size()});
            out_bad.assign(8, 7);
            check(!fitq::try_concat_fitq2_dense_payloads(many, out_bad) && out_bad.empty(),
                  "try_concat_fitq2_dense_payloads rejects 32-bit stream_bytes overflow");
        }
    }
}

void test_nemochonk_fitq2_folder() {
    std::printf("-- test_nemochonk_fitq2_folder --\n");
    const fs::path dir = fs::temp_directory_path() / ("tqllm_fitq2_nemochonk_" + std::to_string(os::process_id()));
    fs::remove_all(dir);

    // 4-block NemoChonk pattern: "M-*EME" ->
    //   block 0: mixer=0 (GDP), ffn=1 (dense)
    //   block 1: mixer=2 (DSA), moe=3 (pruned ff_exp=256, shared=384; streams >= 65536 B for O_DIRECT coalescing!)
    //   block 2: mixer=4 (GDP), moe=5 (unpruned ff_exp=384, shared=384)
    // Plus embedded MXFP4 MTP layer (mtp_layers.0, unpruned ff_exp=384).
    constexpr int H = 128;
    constexpr int V = 256;
    constexpr int HD = 128;
    constexpr int NH = 2;
    constexpr int IDXH = 2;
    constexpr int IDXD = 128;
    constexpr int FF_DENSE = 256;
    constexpr int FF_EXP_DEF = 384;
    constexpr int FF_EXP_L2 = 256;  // pruned layer 2; 256*640 -> streams=71680 B >= 65536 B!
    constexpr int LATENT = 640;     // 640 % 128 == 0 -> up streams = 71680 B >= 65536 B!
    constexpr int N_EXP = 4;
    constexpr int GDP_H = 2;
    constexpr int GDP_DK = 128;
    constexpr int GDP_DV = 64;      // 64 % 128 != 0 -> triggers v_hr_order = 1.0
    constexpr int GDP_R = 3;

    const std::string config_json = R"JSON({
  "architectures": ["MistralLarge5ForCausalLM"],
  "model_type": "mistral_large5",
  "hidden_size": 128,
  "vocab_size": 256,
  "head_dim": 128,
  "num_attention_heads": 2,
  "num_key_value_heads": 1,
  "intermediate_size": 256,
  "rms_norm_eps": 1e-5,
  "max_position_embeddings": 1024,
  "activation_tanh_clamp_scale": 16.0,
  "index_n_heads": 2,
  "index_head_dim": 128,
  "index_topk": 64,
  "indexer_norm_eps": 1e-6,
  "n_routed_experts": 4,
  "num_experts_per_tok": 2,
  "n_shared_experts": 1,
  "moe_intermediate_size": 384,
  "moe_intermediate_size_per_layer": {"2": 256},
  "moe_latent_size": 640,
  "routed_scaling_factor": 3.16,
  "router_bias_space": "logit",
  "linear_num_key_heads": 2,
  "linear_num_value_heads": 2,
  "linear_key_head_dim": 128,
  "linear_value_head_dim": 64,
  "linear_conv_kernel_dim": 4,
  "linear_num_householder": 3,
  "linear_decay_lower_bound": -20.0,
  "num_residual_streams": 3,
  "wide_residual_max_forget": 0.1,
  "hybrid_layer_pattern": "M-*EME",
  "quantization_config": {"quant_method": "fitq", "version": "2.0", "tile_order": "input_major", "manifest": "fitq_manifest.json"}
})JSON";
    write_file(dir / "config.json", config_json);

    // Put shard0 = dense + L2 experts (keeping each expert's s_row + streams co-located in shard0
    // so coalesced O_DIRECT runs!), shard1 = L4 + MTP + duplicates of __fitq_pad_0/__fitq_shard_pad.
    std::map<std::string, StEntry> st_shard0, st_shard1;
    std::string man_tensors;
    bool first_man = true;
    uint32_t seed = 42;

    auto put_st = [&](bool to_s1, const std::string & k, StEntry e) {
        (to_s1 ? st_shard1 : st_shard0).emplace(k, std::move(e));
    };
    auto add_man = [&](const std::string & name, const std::string & body) {
        if (!first_man) man_tensors += ",";
        first_man = false;
        man_tensors += "\"" + name + "\":" + body;
    };
    auto add_sign = [&](bool to_s1, const std::string & sname, uint32_t n) {
        const std::string key = sname + ".signs";
        put_st(to_s1, key, make_u32_random({n / 32u}, seed += 7));
        add_man(sname, "{\"kind\":\"signs\",\"block\":128,\"n\":" + std::to_string(n) +
                           ",\"shape\":[" + std::to_string(n) + "],\"parts\":{\"bits\":\"" + key + "\"}}");
    };
    auto add_packed = [&](bool to_s1, const std::string & name, const char * code_str, uint8_t code_id,
                          uint32_t rows, uint32_t cols, uint32_t rot_out, const std::string & sign_in,
                          bool emit_null_out = false) {
        const uint32_t tw = fitq_tile_bytes(code_id) / 4u;
        const std::string k_st = name + ".streams";
        const std::string k_sr = name + ".s_row";
        const std::string k_os = name + ".out_signs";
        put_st(to_s1, k_st, make_u32_random({cols / 16u, rows / 16u, tw}, seed += 11));
        put_st(to_s1, k_sr, make_f32_scales(rows, seed += 13));
        if (rot_out > 1) put_st(to_s1, k_os, make_u32_random({rows / 32u}, seed += 17));
        const char * unit_s = code_id == 3 ? "0.14546477794647217"
                            : code_id == 5 ? "0.033017490059137344"
                                           : "0.0354977548122406";
        std::string parts = "\"streams\":\"" + k_st + "\",\"s_row\":\"" + k_sr + "\"";
        if (rot_out > 1) parts += ",\"out_signs\":\"" + k_os + "\"";
        else if (emit_null_out) parts += ",\"out_signs\":null";
        add_man(name, std::string("{\"kind\":\"packed\",\"code\":\"") + code_str +
                          "\",\"tile_order\":\"input_major\",\"shape\":[" + std::to_string(rows) + "," +
                          std::to_string(cols) + "],\"rot_in\":128,\"rot_out\":" + std::to_string(rot_out) +
                          ",\"unit\":" + unit_s + ",\"sign_in\":\"" + sign_in + "\",\"parts\":{" + parts + "}}");
    };

    // Root tensors (including exact record with null code/tile_order to test manifest robustness)
    put_st(false, "tok_embeddings.weight", make_bf16_const({V, H}, 0.1f));
    add_man("tok_embeddings.weight", "{\"kind\":\"exact\",\"code\":null,\"tile_order\":null,\"dtype\":\"BF16\",\"shape\":[256,128],\"parts\":{\"data\":\"tok_embeddings.weight\"}}");
    put_st(false, "norm.weight", make_bf16_const({H}, 1.0f));
    put_st(false, "wide_residual_readout.read_logit", make_bf16_const({3}, 0.0f));
    add_sign(false, "HEAD.in.lm_head", H);
    add_packed(false, "output.weight", "fq6", kFitqCodeFq6, V, H, 1, "HEAD.in.lm_head", /*emit_null_out=*/true);

    auto add_gdp = [&](bool to_s1, int m) {
        const std::string sm = "layers." + std::to_string(m) + ".";
        const std::string si_q = "L" + std::to_string(m) + ".in.attention.wq";
        const std::string si_o = "L" + std::to_string(m) + ".in.attention.wo";
        add_sign(to_s1, si_q, H);
        add_sign(to_s1, si_o, GDP_H * GDP_DV);
        put_st(to_s1, sm + "attention_norm.weight", make_bf16_const({H}, 1.0f));
        put_st(to_s1, sm + "attention_connection.reader.read_logit", make_bf16_const({3}, 0.0f));
        put_st(to_s1, sm + "attention_connection.writer.write_logit", make_bf16_const({3}, 0.0f));
        put_st(to_s1, sm + "attention_connection.writer.discount.retention_logit", make_bf16_const({3}, 0.0f));
        add_packed(to_s1, sm + "attention.wq.weight", "fq5", 5, GDP_H * GDP_DK, H, 128, si_q);
        add_packed(to_s1, sm + "attention.wk.weight", "fq5", 5, GDP_H * GDP_R * GDP_DK, H, 128, si_q);
        add_packed(to_s1, sm + "attention.wv.weight", "fq5", 5, GDP_H * GDP_R * GDP_DV, H, 128, si_q);
        add_packed(to_s1, sm + "attention.wo.weight", "fq5", 5, H, GDP_H * GDP_DV, 128, si_o);
        add_packed(to_s1, sm + "attention.wo_gate.weight", "fq5", 5, GDP_H * GDP_DV, H, 128, si_q);
        put_st(to_s1, sm + "attention.w_decay.weight", make_bf16_const({GDP_H, H}, 0.01f));
        put_st(to_s1, sm + "attention.w_beta.weight", make_bf16_const({GDP_H * GDP_R, H}, 0.01f));
        put_st(to_s1, sm + "attention.decay.A_log", make_bf16_const({GDP_H}, 0.0f));
        put_st(to_s1, sm + "attention.decay.dt_bias", make_bf16_const({GDP_H}, 0.0f));
        put_st(to_s1, sm + "attention.o_norm.weight", make_bf16_const({GDP_H * GDP_DV}, 1.0f));
        put_st(to_s1, sm + "attention.q_conv1d.weight", make_bf16_const({GDP_H * GDP_DK, 4}, 0.1f));
        put_st(to_s1, sm + "attention.k_conv1d.weight", make_bf16_const({GDP_H * GDP_R * GDP_DK, 4}, 0.1f));
        put_st(to_s1, sm + "attention.v_conv1d.weight", make_bf16_const({GDP_H * GDP_R * GDP_DV, 4}, 0.1f));
    };

    auto add_moe = [&](bool to_s1, int m, uint32_t ff_routed, bool shared_up_sign, bool suffix_weight_exps) {
        const std::string sm = "layers." + std::to_string(m) + ".";
        const std::string lp = "L" + std::to_string(m) + ".";
        add_sign(to_s1, lp + "in.lat.dn", H);
        add_sign(to_s1, lp + "in.lat.up", LATENT);
        add_sign(to_s1, lp + "in.sh.w1", H);
        add_sign(to_s1, lp + "in.sh.w2", FF_EXP_DEF);
        if (shared_up_sign) add_sign(to_s1, lp + "in.experts.gate_up", LATENT);

        put_st(to_s1, sm + "ffn_norm.weight", make_bf16_const({H}, 1.0f));
        put_st(to_s1, sm + "ffn_connection.reader.read_logit", make_bf16_const({3}, 0.0f));
        put_st(to_s1, sm + "ffn_connection.writer.write_logit", make_bf16_const({3}, 0.0f));
        put_st(to_s1, sm + "ffn_connection.writer.discount.retention_logit", make_bf16_const({3}, 0.0f));
        put_st(to_s1, sm + "shortcut_moe_reader.read_logit", make_bf16_const({3}, 0.0f));
        put_st(to_s1, sm + "shortcut_moe_pre_norm.weight", make_bf16_const({H}, 1.0f));
        put_st(to_s1, sm + "gate.weight", make_bf16_const({N_EXP, H}, 0.01f));
        put_st(to_s1, sm + "router_biases", make_f32_const({N_EXP}, 0.0f));
        add_packed(to_s1, sm + "routed_expert_down_proj.weight", "fq5", 5, LATENT, H, 128, lp + "in.lat.dn");
        add_packed(to_s1, sm + "routed_expert_up_proj.weight", "fq5", 5, H, LATENT, 128, lp + "in.lat.up");
        put_st(to_s1, sm + "routed_expert_norm.weight", make_bf16_const({LATENT}, 1.0f));
        add_packed(to_s1, sm + "shared_experts.w1.weight", "fq5", 5, FF_EXP_DEF, H, 128, lp + "in.sh.w1");
        add_packed(to_s1, sm + "shared_experts.w2.weight", "fq5", 5, H, FF_EXP_DEF, 128, lp + "in.sh.w2");
        const std::string suf = suffix_weight_exps ? ".weight" : "";
        for (int e = 0; e < N_EXP; ++e) {
            const std::string ep = sm + "experts." + std::to_string(e) + ".";
            const std::string si_up = shared_up_sign ? (lp + "in.experts.gate_up")
                                                     : (lp + "in.experts." + std::to_string(e) + ".gate_up");
            if (!shared_up_sign) add_sign(to_s1, si_up, LATENT);
            const std::string si_dn = lp + "in.experts." + std::to_string(e) + ".down";
            add_sign(to_s1, si_dn, ff_routed);
            add_packed(to_s1, ep + "gate_up" + suf, "fq3p5", 3, ff_routed, LATENT, 128, si_up);
            add_packed(to_s1, ep + "down" + suf, "fq3p5", 3, LATENT, ff_routed, 128, si_dn);
        }
    };

    // Block 0: GDP (0) + dense FFN (1)
    add_gdp(false, 0);
    {
        const std::string sf = "layers.1.";
        add_sign(false, "L1.in.ffn.w1", H);
        add_sign(false, "L1.in.ffn.w2", FF_DENSE);
        put_st(false, sf + "ffn_norm.weight", make_bf16_const({H}, 1.0f));
        put_st(false, sf + "ffn_connection.reader.read_logit", make_bf16_const({3}, 0.0f));
        put_st(false, sf + "ffn_connection.writer.write_logit", make_bf16_const({3}, 0.0f));
        put_st(false, sf + "ffn_connection.writer.discount.retention_logit", make_bf16_const({3}, 0.0f));
        add_packed(false, sf + "ffn.ffn.w1.weight", "fq5", 5, FF_DENSE, H, 128, "L1.in.ffn.w1");
        add_packed(false, sf + "ffn.ffn.w2.weight", "fq5", 5, H, FF_DENSE, 128, "L1.in.ffn.w2");
    }

    // Block 1: DSA + pruned MoE (2), shared gate_up sign, co-located in shard 0 for O_DIRECT coalescing
    {
        const std::string sm = "layers.2.";
        add_sign(false, "L2.in.attn.wq", H);
        add_sign(false, "L2.in.attn.wo", NH * HD);
        add_sign(false, "L2.in.idx.wqb", H);
        put_st(false, sm + "attention_norm.weight", make_bf16_const({H}, 1.0f));
        put_st(false, sm + "attention_connection.reader.read_logit", make_bf16_const({3}, 0.0f));
        put_st(false, sm + "attention_connection.writer.write_logit", make_bf16_const({3}, 0.0f));
        put_st(false, sm + "attention_connection.writer.discount.retention_logit", make_bf16_const({3}, 0.0f));
        add_packed(false, sm + "attention.wq.weight", "fq5", 5, NH * HD, H, 128, "L2.in.attn.wq");
        add_packed(false, sm + "attention.wk.weight", "fq5", 5, HD, H, 128, "L2.in.attn.wq");
        add_packed(false, sm + "attention.wv.weight", "fq5", 5, HD, H, 128, "L2.in.attn.wq");
        add_packed(false, sm + "attention.wo.weight", "fq5", 5, H, NH * HD, 128, "L2.in.attn.wo");
        put_st(false, sm + "attention.indexer.q_input_norm.weight", make_bf16_const({H}, 1.0f));
        put_st(false, sm + "attention.indexer.q_input_norm.bias", make_bf16_const({H}, 0.0f));
        put_st(false, sm + "attention.indexer.k_norm.weight", make_bf16_const({IDXD}, 1.0f));
        put_st(false, sm + "attention.indexer.k_norm.bias", make_bf16_const({IDXD}, 0.0f));
        add_packed(false, sm + "attention.indexer.wq_b.weight", "fq6", kFitqCodeFq6, IDXH * IDXD, H, 128, "L2.in.idx.wqb");
        put_st(false, sm + "attention.indexer.wk.weight", make_bf16_const({IDXD, H}, 0.01f));
        put_st(false, sm + "attention.indexer.weights_proj.weight", make_bf16_const({IDXH, H}, 0.01f));
        add_moe(false, 2, FF_EXP_L2, /*shared_up_sign=*/true, /*suffix_weight_exps=*/false);
    }

    // Block 2: GDP + unpruned MoE (4), distinct per-expert signs + .weight-suffixed expert keys in shard 1
    add_gdp(true, 4);
    add_moe(true, 4, FF_EXP_DEF, /*shared_up_sign=*/false, /*suffix_weight_exps=*/true);

    // Embedded MXFP4 MTP layer (BF16 dense + MXFP4 routed experts, unpruned FF_EXP_DEF)
    {
        const std::string sm = "mtp_layers.0.";
        put_st(true, "mtp_norm_e.weight", make_bf16_const({H}, 1.0f));
        put_st(true, "mtp_norm_h.weight", make_bf16_const({H}, 1.0f));
        put_st(true, "mtp_linear.weight", make_bf16_const({H, 2 * H}, 0.01f));
        put_st(true, "mtp_norm.weight", make_bf16_const({H}, 1.0f));
        put_st(true, sm + "attention_norm.weight", make_bf16_const({H}, 1.0f));
        put_st(true, sm + "attention.wq.weight", make_bf16_const({NH * HD, H}, 0.01f));
        put_st(true, sm + "attention.wk.weight", make_bf16_const({HD, H}, 0.01f));
        put_st(true, sm + "attention.wv.weight", make_bf16_const({HD, H}, 0.01f));
        put_st(true, sm + "attention.wo.weight", make_bf16_const({H, NH * HD}, 0.01f));
        put_st(true, sm + "attention.indexer.q_input_norm.weight", make_bf16_const({H}, 1.0f));
        put_st(true, sm + "attention.indexer.q_input_norm.bias", make_bf16_const({H}, 0.0f));
        put_st(true, sm + "attention.indexer.k_norm.weight", make_bf16_const({IDXD}, 1.0f));
        put_st(true, sm + "attention.indexer.k_norm.bias", make_bf16_const({IDXD}, 0.0f));
        put_st(true, sm + "attention.indexer.wq_b.weight", make_bf16_const({IDXH * IDXD, H}, 0.01f));
        put_st(true, sm + "attention.indexer.wk.weight", make_bf16_const({IDXD, H}, 0.01f));
        put_st(true, sm + "attention.indexer.weights_proj.weight", make_bf16_const({IDXH, H}, 0.01f));
        put_st(true, sm + "ffn_norm.weight", make_bf16_const({H}, 1.0f));
        put_st(true, sm + "gate.weight", make_bf16_const({N_EXP, H}, 0.01f));
        put_st(true, sm + "router_biases", make_f32_const({N_EXP}, 0.0f));
        put_st(true, sm + "routed_expert_down_proj.weight", make_bf16_const({LATENT, H}, 0.01f));
        put_st(true, sm + "routed_expert_up_proj.weight", make_bf16_const({H, LATENT}, 0.01f));
        put_st(true, sm + "routed_expert_norm.weight", make_bf16_const({LATENT}, 1.0f));
        put_st(true, sm + "shared_experts.w1.weight", make_bf16_const({FF_EXP_DEF, H}, 0.01f));
        put_st(true, sm + "shared_experts.w2.weight", make_bf16_const({H, FF_EXP_DEF}, 0.01f));
        for (int e = 0; e < N_EXP; ++e) {
            const std::string ep = sm + "experts." + std::to_string(e) + ".";
            put_st(true, ep + "w1.weight", make_u8_const({FF_EXP_DEF, LATENT / 2}, 0x22));
            put_st(true, ep + "w1.weight_scale", make_u8_const({FF_EXP_DEF, LATENT / 32}, 127));
            put_st(true, ep + "w2.weight", make_u8_const({LATENT, FF_EXP_DEF / 2}, 0x22));
            put_st(true, ep + "w2.weight_scale", make_u8_const({LATENT, FF_EXP_DEF / 32}, 127));
        }
    }

    // Build index weight_map before adding shard-local __fitq_pad_* / __fitq_shard_pad dummies.
    std::string wmap;
    bool first_w = true;
    auto emit_wmap = [&](const std::map<std::string, StEntry> & m, const char * shard_fn) {
        for (const auto & [k, _] : m) {
            if (!first_w) wmap += ",";
            first_w = false;
            wmap += "\"" + k + "\":\"" + std::string(shard_fn) + "\"";
        }
    };
    emit_wmap(st_shard0, "model-00001-of-00002.safetensors");
    emit_wmap(st_shard1, "model-00002-of-00002.safetensors");
    st_shard0["__fitq_pad_0"] = StEntry{"U8", {64}, std::vector<char>(64, 0)};
    st_shard1["__fitq_pad_0"] = StEntry{"U8", {128}, std::vector<char>(128, 0)};
    st_shard0["__fitq_shard_pad"] = StEntry{"U8", {64}, std::vector<char>(64, 0)};
    st_shard1["__fitq_shard_pad"] = StEntry{"U8", {192}, std::vector<char>(192, 0)};
    write_safetensors(dir / "model-00001-of-00002.safetensors", st_shard0);
    write_safetensors(dir / "model-00002-of-00002.safetensors", st_shard1);
    write_file(dir / "model.safetensors.index.json", "{\"metadata\":{},\"weight_map\":{" + wmap + "}}");

    // Include skipped underflowing/huge meta numbers (1e-400, 1e500) to verify scan_number never crashes.
    const std::string manifest_json =
        "{\"format\":\"FITQ\",\"version\":2,\"tile_order\":\"input_major\","
        "\"meta\":{\"names\":{\"embedding\":\"e\",\"experts\":\"x\",\"head\":\"h\",\"layers\":\"l\"},\"partial\":null,"
        "\"tiny\":1e-400,\"huge\":1e500,\"esc\":\"a\\u0041b\"},\"tensors\":{" +
        man_tensors + "}}";
    write_file(dir / "fitq_manifest.json", manifest_json);

    check(fitq::is_fitq2_folder(dir), "is_fitq2_folder detects synthetic FITQ2 folder");
    check(gguf_architecture(dir.string()) == "nemochonk", "gguf_architecture detects nemochonk without manifest");

    const GgufFile f = gguf_open(dir.string());
    check(f.str("general.architecture") == "nemochonk", "general.architecture == nemochonk");
    check(f.num("nemochonk.ssm.v_hr_order", 0.0) == 1.0, "v_hr_order set for FITQ2 GDP dv=64");
    check(f.num("nemochonk.expert_shared_feed_forward_length", 0.0) == double(FF_EXP_DEF),
          "expert_shared_feed_forward_length preserved");
    const auto & exp_arr = f.kv.at("nemochonk.expert_feed_forward_length").arr;
    check(exp_arr.size() == 3 && exp_arr[0] == 0.0 && exp_arr[1] == double(FF_EXP_L2) && exp_arr[2] == double(FF_EXP_DEF),
          "per-layer pruned + unpruned expert_feed_forward_length applied");

    check(f.tensors.at("output.weight").type == GGML_FITQ2_FQ6, "output.weight is GGML_FITQ2_FQ6");
    check(f.tensors.at("blk.0.attn_k.weight").type == GGML_FITQ2_FQ5, "blk.0.attn_k.weight is GGML_FITQ2_FQ5");
    check(f.tensors.at("blk.1.indexer.attn_q_b.weight").type == GGML_FITQ2_FQ6, "indexer.attn_q_b is GGML_FITQ2_FQ6");
    check(f.tensors.at("blk.1.ffn_up_shexp.weight").ne == std::vector<uint64_t>({H, FF_EXP_DEF}),
          "shared expert keeps unpruned FF_EXP_DEF");

    // Verify blk.1 routed experts (streams = 71680 B >= 65536 B, exercises coalesced O_DIRECT!)
    const auto & up_exps = f.tensors.at("blk.1.ffn_up_exps.weight");
    const auto & dn_exps = f.tensors.at("blk.1.ffn_down_exps.weight");
    check(up_exps.type == GGML_FITQ2_EXPS && up_exps.uniform_slices && up_exps.slot_bytes == 0,
          "blk.1 up_exps is uniform GGML_FITQ2_EXPS");
    check(up_exps.ne == std::vector<uint64_t>({LATENT, FF_EXP_L2, N_EXP}), "blk.1 up_exps pruned shape");
    check(dn_exps.ne == std::vector<uint64_t>({FF_EXP_L2, LATENT, N_EXP}), "blk.1 down_exps pruned shape");
    check(f.has("tqllm.a8.blk.1.gate_input"), "shared gate_input KV published for blk.1");
    check(!f.has("tqllm.a8.blk.2.gate_input"), "shared gate_input KV NOT published when blk.2 has distinct signs");
    check(f.tensors.at("blk.2.ffn_up_exps.weight").ne == std::vector<uint64_t>({LATENT, FF_EXP_DEF, N_EXP}),
          "blk.2 .weight-suffixed FITQ2 experts resolved via unified lookup");

    // Verify both up_exps (shared cached_in) and dn_exps (per-expert sign_in) across make_slice, read_slice_body, read_slice_part, and f.read().
    for (const auto * et : {&up_exps, &dn_exps, &f.tensors.at("blk.2.ffn_up_exps.weight")}) {
        const size_t sb = size_t(et->bytes / N_EXP);
        const int64_t cols = int64_t(et->ne[0]), rows = int64_t(et->ne[1]);
        check(!et->file.empty() && bool(et->read_slice_part) && bool(et->slice_disk_order),
              "FITQ2 expert bank exposes file, read_slice_part, and slice_disk_order");
        const auto all_bytes = f.read(*et);
        check(all_bytes.size() == et->bytes, "f.read(expert_bank) matches total bytes");
        for (uint64_t e = 0; e < N_EXP; ++e) {
            const auto s_make = et->make_slice(e);
            std::vector<char> s_buf(sb, 0x55), s_direct(sb, 0x55);
            et->read_slice_body(e, s_buf.data(), s_buf.size(), false);
            et->read_slice_body(e, s_direct.data(), s_direct.size(), true);
            check(s_make == s_buf && s_make == s_direct,
                  "make_slice == read_slice_body(false) == read_slice_body(true) (coalesced O_DIRECT)");
            for (int n_parts : {1, 4, 6}) {
                for (bool dp : {false, true}) {
                    std::vector<char> s_mp(sb, 0x55);
                    for (int pt = 0; pt < n_parts; ++pt)
                        et->read_slice_part(e, pt, n_parts, s_mp.data(), s_mp.size(), dp);
                    check(s_make == s_mp, "read_slice_part reassembles exact slot bytes");
                }
            }
            check(std::memcmp(all_bytes.data() + e * sb, s_make.data(), sb) == 0,
                  "f.read slice matches make_slice");
            std::vector<float> w(size_t(rows) * size_t(cols));
            fitq::decode_mat_original(3, s_make, rows, cols, w.data());
        }
    }

    // Verify dense FITQ2 release hook drops page cache cleanly without breaking subsequent reads.
    {
        const auto & out_t = f.tensors.at("output.weight");
        check(bool(out_t.release), "dense FITQ2 tensor publishes page-cache release hook");
        const auto b0 = f.read(out_t);
        out_t.release();
        const auto b1 = f.read(out_t);
        check(b0 == b1, "dense FITQ2 release() preserves data integrity on re-read");
    }

    // Verify embedded MXFP4 MTP layer coexists cleanly with FITQ 2.0 trunk and exposes direct file/body/order hooks.
    check(f.num("nemochonk.mtp.layer_count", 0.0) == 1.0, "MTP layer detected in FITQ2 folder");
    check(f.tensors.at("mtp.eh_proj.weight").type == GGML_BF16, "MTP eh_proj is BF16");
    check(f.tensors.at("mtp.0.ffn_up_exps.weight").type == GGML_MXFP4, "MTP experts are GGML_MXFP4");
    check(f.tensors.at("mtp.0.ffn_up_exps.weight").ne == std::vector<uint64_t>({LATENT, FF_EXP_DEF, N_EXP}),
          "MTP experts keep unpruned FF_EXP_DEF");
    check(!f.has("tqllm.a8.mtp.0.gate_input"), "no FITQ2 gate_input published for MXFP4 MTP");
    for (const char * mname : {"mtp.0.ffn_up_exps.weight", "mtp.0.ffn_down_exps.weight"}) {
        const auto & mt = f.tensors.at(mname);
        check(!mt.file.empty() && bool(mt.read_slice_body) && bool(mt.slice_disk_order) &&
                  mt.slice_disk_order->size() == N_EXP,
              "MXFP4 expert list exposes shard file, read_slice_body, and slice_disk_order");
        const size_t sb = size_t(mt.bytes / N_EXP);
        // Independently assemble expected GGML_MXFP4 bytes from the synthetic 0x22 weights & 127 scales.
        // Nibbles: a=0x22, c=0x22 -> o[1+2k]=0x22, o[2+2k]=0x22; scale byte o[0]=127 per 17-byte block.
        std::vector<char> expect(sb, char(0x22));
        for (size_t off = 0; off < sb; off += 17u) expect[off] = char(127);
        for (uint64_t e = 0; e < N_EXP; ++e) {
            const auto s_make = mt.make_slice(e);
            std::vector<char> s_buf(sb, 0x55), s_drop(sb, 0x55);
            mt.read_slice_body(e, s_buf.data(), s_buf.size(), false);
            mt.read_slice_body(e, s_drop.data(), s_drop.size(), true);
            check(s_make == expect && s_buf == expect && s_drop == expect,
                  "MXFP4 read_slice_body(false/true) matches independent expected GGML_MXFP4 bytes");
        }
    }

    // Verify blk.0.attn_k.weight Householder (H, R, dk) -> (R, H, dk) permutation against raw un-reordered matrix.
    {
        const HfFolder hf(dir.string());
        const auto wk_raw_unreord = f.read(hf.matrix("layers.0.attention.wk"));
        const auto wk_raw_reord = f.read(f.tensors.at("blk.0.attn_k.weight"));
        constexpr size_t R_TOT = GDP_H * GDP_R * GDP_DK;
        std::vector<float> w_un(R_TOT * H), w_re(R_TOT * H);
        fitq::decode_mat_original(5, wk_raw_unreord, R_TOT, H, w_un.data());
        fitq::decode_mat_original(5, wk_raw_reord, R_TOT, H, w_re.data());
        float max_d = 0.0f;
        for (int r = 0; r < GDP_R; ++r) {
            for (int h = 0; h < GDP_H; ++h) {
                const size_t dst_blk = size_t(r * GDP_H + h) * GDP_DK * H;
                const size_t src_blk = size_t(h * GDP_R + r) * GDP_DK * H;
                for (size_t i = 0; i < size_t(GDP_DK) * H; ++i)
                    max_d = std::max(max_d, std::fabs(w_re[dst_blk + i] - w_un[src_blk + i]));
            }
        }
        check(max_d == 0.0f, "blk.0.attn_k.weight matches exact (H,R,dk)->(R,H,dk) Householder permutation");
    }

    // Negative moe_intermediate_size_per_layer validation checks.
    auto write_bad_cfg = [&](const std::string & patch_from, const std::string & patch_to) {
        std::string bad = config_json;
        const size_t pos = bad.find(patch_from);
        check(pos != std::string::npos, "config patch target found");
        bad.replace(pos, patch_from.size(), patch_to);
        write_file(dir / "config.json", bad);
    };
    write_bad_cfg(R"("moe_intermediate_size_per_layer": {"2": 256})", R"("moe_intermediate_size_per_layer": [256])");
    check_throws([&] { (void) gguf_open(dir.string()); }, "rejects non-object moe_intermediate_size_per_layer");
    write_bad_cfg(R"("moe_intermediate_size_per_layer": {"2": 256})", R"("moe_intermediate_size_per_layer": {"0": 256})");
    check_throws([&] { (void) gguf_open(dir.string()); }, "rejects non-MoE key in moe_intermediate_size_per_layer");
    write_file(dir / "config.json", config_json);

    // Negative manifest checks (version, tile_order, code, missing sign, duplicate key, unit underflow, bad escape).
    const std::string valid_meta =
        R"("meta":{"names":{"embedding":"e","experts":"x","head":"h","layers":"l"},"partial":null})";
    write_file(dir / "fitq_manifest.json", R"({"format":"FITQ","version":1,"tile_order":"input_major",)" + valid_meta + R"(,"tensors":{}})");
    check_throws([&] { (void) fitq::parse_fitq2_manifest(dir); }, "manifest rejects version != 2");

    write_file(dir / "fitq_manifest.json", R"({"format":"FITQ","version":2,"tile_order":"row_major",)" + valid_meta + R"(,"tensors":{}})");
    check_throws([&] { (void) fitq::parse_fitq2_manifest(dir); }, "manifest rejects non-input_major tile_order");

    write_file(dir / "fitq_manifest.json",
               R"({"format":"FITQ","version":2,"tile_order":"input_major",)" + valid_meta +
                   R"(,"tensors":{"a":{"kind":"packed","code":"t6","shape":[128,128],"rot_in":128,"rot_out":128,"unit":0.1,"sign_in":"s","parts":{"streams":"a.s","s_row":"a.r","out_signs":"a.o"}}}})");
    check_throws([&] { (void) fitq::parse_fitq2_manifest(dir); }, "manifest rejects FITQ 1.0 code name t6");

    write_file(dir / "fitq_manifest.json",
               R"({"format":"FITQ","version":2,"tile_order":"input_major",)" + valid_meta +
                   R"(,"tensors":{"a":{"kind":"packed","code":"fq5","shape":[128,128],"rot_in":128,"rot_out":128,"unit":0.1,"sign_in":"missing","parts":{"streams":"a.s","s_row":"a.r","out_signs":"a.o"}}}})");
    check_throws([&] { (void) fitq::parse_fitq2_manifest(dir); }, "manifest rejects missing sign_in reference");

    write_file(dir / "fitq_manifest.json",
               R"({"format":"FITQ","version":2,"tile_order":"input_major",)" + valid_meta +
                   R"(,"tensors":{"s":{"kind":"signs","block":128,"n":128,"parts":{"bits":"s.b"}},"a":{"kind":"packed","code":"fq5","shape":[128,128],"rot_in":128,"rot_out":128,"unit":1e-100,"sign_in":"s","parts":{"streams":"a.s","s_row":"a.r","out_signs":"a.o"}}}})");
    check_throws([&] { (void) fitq::parse_fitq2_manifest(dir); }, "manifest rejects FP32-underflowing unit");

    write_file(dir / "fitq_manifest.json",
               R"({"format":"FITQ","version":2,"tile_order":"input_major",)" + valid_meta +
                   R"(,"tensors":{"s":{"kind":"signs","block":128,"n":128,"shape":[256],"parts":{"bits":"s.b"}}}})");
    check_throws([&] { (void) fitq::parse_fitq2_manifest(dir); }, "manifest rejects contradictory signs n and shape");

    write_file(dir / "fitq_manifest.json",
               R"({"format":"FITQ","version":2,"tile_order":"input_major","meta":{"bad":"\x"},"tensors":{}})");
    check_throws([&] { (void) fitq::parse_fitq2_manifest(dir); }, "manifest rejects invalid JSON escape in skipped string");

    write_file(dir / "fitq_manifest.json",
               R"({"format":"FITQ","version":2,"tile_order":"input_major",)" + valid_meta +
                   R"(,"tensors":{"a":{"kind":"packed","code":"fq5","shape":[128],"shape":[128],"rot_in":128,"rot_out":128,"unit":0.1,"sign_in":"s","parts":{"streams":"a.s","s_row":"a.r","out_signs":"a.o"}}}})");
    check_throws([&] { (void) fitq::parse_fitq2_manifest(dir); }, "manifest rejects duplicate shape key");

    fs::remove_all(dir);
}

void test_v2_spec_golden_vectors() {
    std::printf("-- test_v2_spec_golden_vectors --\n");
    // 19 official FITQ 2.0 spec golden vectors (15 full 256-value tiles + 4 short rings),
    // verified bit-for-bit against the C99 reference in FITQ 2.0 check_spec_20.py.
    struct GoldenVec {
        const char * name;
        uint8_t code;
        uint32_t rvals;
        uint32_t unit_u32;
        uint32_t fnv;
        uint8_t q8[8];
        uint32_t w8[8];
        std::vector<uint32_t> words;
    };
    const std::vector<GoldenVec> vecs = {
        {"fq0p5",  kFitqCodeFq0p5,  256, 0x3F40BFF2u, 0xBF289BE2u, {1, 0, 0, 1, 0, 1, 1, 0},
         {0xBD540657u, 0xBE1F04C2u, 0xBE1F04C2u, 0xBD540657u, 0xBE1F04C2u, 0xBD540657u, 0xBD540657u, 0xBE1F04C2u},
         {0x1B1432A9u, 0x2EDE5503u, 0x66EA80A1u, 0x7A504C3Au}},
        {"fq0p75", kFitqCodeFq0p75, 256, 0x3FA43882u, 0xC05603ABu, {1, 1, 1, 0, 1, 0, 1, 1},
         {0x00000000u, 0x00000000u, 0x00000000u, 0xBE34A48Fu, 0x00000000u, 0xBE34A48Fu, 0x00000000u, 0x00000000u},
         {0xAB38D1A7u, 0x0B3B4F51u, 0x8F151773u, 0xBEDBEF0Du, 0x187630A0u, 0xEFB1C862u}},
        {"fq1",    kFitqCodeFq1,    256, 0x3E56958Au, 0xE85A3606u, {6, 4, 2, 6, 10, 9, 15, 2},
         {0xBD31082Cu, 0xBDCE8989u, 0xBE22477Eu, 0xBD31082Cu, 0x3D9386CFu, 0x3D31082Cu, 0x3E5D4A36u, 0xBE22477Eu},
         {0x027E2E6Cu, 0x26E75A3Cu, 0xABE96E26u, 0xE923253Cu, 0x498A4132u, 0x99971546u, 0x7212630Eu, 0x6CE4FD81u}},
        {"fq1p25", kFitqCodeFq1p25, 256, 0x3E18AD25u, 0x0D19FDC6u, {8, 19, 4, 13, 8, 14, 5, 15},
         {0xBE12F373u, 0x3DA7F1A9u, 0xBE66EC48u, 0xBD27F1A9u, 0xBE12F373u, 0xBCA7F1A9u, 0xBE51EE13u, 0x00000000u},
         {0x60389DACu, 0xCA8933F9u, 0x1BE8D936u, 0x0B0D19D4u, 0x6518E3F2u, 0xECE8581Bu, 0xFA1F3971u, 0x3CDE0F65u,
          0xED50B635u, 0x97FC2405u}},
        {"fq1p5",  kFitqCodeFq1p5,  256, 0x3E19EED5u, 0x260111BFu, {10, 14, 0, 15, 22, 14, 20, 22},
         {0xBDD3A865u, 0xBCA95384u, 0xBE9EBE4Cu, 0x00000000u, 0x3E142913u, 0xBCA95384u, 0x3DD3A865u, 0x3E142913u},
         {0xF8C8ED8Eu, 0xDBB62DFAu, 0x426440FEu, 0x3BAE1780u, 0x0EDED01Bu, 0x8B415996u, 0xCECD8E62u, 0x2F626FB3u,
          0x33E85925u, 0x4F4CC799u, 0x5563B451u, 0x23130B73u}},
        {"fq1p75", kFitqCodeFq1p75, 256, 0x3E24ED9Bu, 0xAF7FEE1Bu, {15, 11, 14, 21, 12, 10, 13, 2},
         {0x00000000u, 0xBDB56BC4u, 0xBCB56BC4u, 0x3E0810D3u, 0xBD8810D3u, 0xBDE2C6B6u, 0xBD356BC4u, 0xBE936790u},
         {0xA57BF40Au, 0x6EBAA78Du, 0x3383AD9Eu, 0x09DACDCEu, 0x47CF96DCu, 0x54AE441Fu, 0x9F3C7428u, 0xF37C8D56u,
          0x7C4F7BC4u, 0x27B9A13Cu, 0x496F014Eu, 0xE518CED8u, 0xCD98E09Au, 0xF10EF802u}},
        {"fq2",    kFitqCodeFq2,    256, 0x3E004030u, 0xF535BB3Fu, {15, 27, 29, 11, 24, 26, 39, 11},
         {0xBE044232u, 0x3D9EB5D5u, 0x3DE53F89u, 0xBE4ACBE6u, 0x3CD39D1Cu, 0x3D76E1F6u, 0x3E917C04u, 0xBE4ACBE6u},
         {0x2177502Cu, 0xAB96E614u, 0x8D8B41BEu, 0xD8152320u, 0x8F6BE6C0u, 0x85DF4B03u, 0x57400F76u, 0x9768DD63u,
          0x84A0E15Cu, 0x3A448C3Fu, 0x9E8F0A52u, 0x50393A8Cu, 0x88E54A96u, 0x8DFFF9BAu, 0x1E48F4DBu, 0x4C4E1B44u}},
        {"fq2p5",  kFitqCodeFq2p5,  256, 0x3E05617Au, 0xC3B7832Bu, {9, 31, 21, 20, 2, 27, 21, 14},
         {0xBE77968Bu, 0x3E1BE387u, 0xBCDC140Au, 0xBD376607u, 0xBEBBFBC8u, 0x3DA50F07u, 0xBCDC140Au, 0xBE1BE387u},
         {0x72F60BA6u, 0xF193C78Du, 0x0B1C4F5Du, 0x82DCA8EBu, 0x2E3FF608u, 0x81CE925Eu, 0x5A7164DBu, 0x286615DFu,
          0xE215A16Du, 0x93BEFBCBu, 0xFD25D053u, 0x5C9F8663u, 0xEBE890EEu, 0xD4E92393u, 0xD6931503u, 0x01AD5927u,
          0x8DBEAFAFu, 0xA5BA9938u, 0x93C962DBu, 0x3FEB4304u}},
        {"fq3",    kFitqCodeFq3,    256, 0x3E18A01Cu, 0xBDA44D98u, {28, 15, 19, 11, 27, 32, 24, 29},
         {0x3E3CDFBDu, 0xBDA7E352u, 0x00000000u, 0xBE27E352u, 0x3E27E352u, 0x3E8868B3u, 0x3DD1DC27u, 0x3E51DC27u},
         {0xC3B1B5C5u, 0x8251200Au, 0xB871A981u, 0x9A43E9A8u, 0x64DEAFFAu, 0x2A279E16u, 0x999E9193u, 0x7FA90095u,
          0xF3030211u, 0xB06F9D84u, 0x72637AE5u, 0xC71C5C71u, 0x0E1E8399u, 0x6136F86Bu, 0xB5FB3159u, 0x95CAF77Eu,
          0x1A7F923Bu, 0x9561D628u, 0xACCAB369u, 0xFB24ECD1u, 0xADE1BB0Fu, 0xD3379475u, 0x5050ED9Eu, 0x4239A000u}},
        {"fq3p5",  3u,              256, 0x3E14F4B8u, 0x4CD8318Bu, {21, 23, 12, 13, 8, 19, 8, 29},
         {0x00000000u, 0x3D23D9FEu, 0xBE38553Eu, 0xBE23D9FEu, 0xBE85211Eu, 0xBD23D9FEu, 0xBE85211Eu, 0x3E23D9FEu},
         {0x6C3FE81Cu, 0xD51738BEu, 0x3232C1C0u, 0x5F591696u, 0x5CD48641u, 0x1F093820u, 0x59979E8Cu, 0x3C80CCA2u,
          0xAEA5DA5Eu, 0xE8DE3EBCu, 0xF97562AFu, 0xC6F8B9E3u, 0x6CC489D7u, 0x8F2872D7u, 0x5AF160EAu, 0x80A22958u,
          0xEE45587Fu, 0x51157B9Fu, 0x4633FC0Fu, 0xC7763B21u, 0x28B0F685u, 0xAB97B65Eu, 0x8C75DECDu, 0x6CC05C8Au,
          0x649D67F7u, 0x5B7602CAu, 0x2866B954u, 0x6C06A89Eu}},
        {"fq4",    4u,              256, 0x3DF62ACFu, 0x779D1BA9u, {46, 33, 11, 7, 32, 26, 37, 16},
         {0x3E9415C1u, 0x3D9850E3u, 0xBE9415C1u, 0xBEB5EED7u, 0x3D6CEF9Bu, 0xBD293D6Eu, 0x3E0FDA9Eu, 0xBE538CCBu},
         {0x2E052D8Eu, 0xB8A6B4BFu, 0xD2A4A1F4u, 0x79565215u, 0x62616DA6u, 0xEC55D68Au, 0xB0938F84u, 0xCD9CD328u,
          0xAAC4FD3Cu, 0x6F262954u, 0x33C35FCEu, 0xE59907A6u, 0xB61A636Au, 0xE8DE89C9u, 0xBDA12661u, 0xF79688ADu,
          0x683CE0DAu, 0x474F0655u, 0x879CD441u, 0x7C297262u, 0xB0762E4Fu, 0x1B736137u, 0x258A6D62u, 0xCE5443FFu,
          0xA3672465u, 0xF82A8DDCu, 0xC3829A54u, 0x56F33F0Du, 0x76CE1138u, 0x2D97EAD0u, 0x735CAE37u, 0x7677B48Cu}},
        {"fq4p5",  kFitqCodeFq4p5,  256, 0x3DFCE181u, 0xC6663BEAu, {42, 25, 34, 22, 25, 25, 30, 26},
         {0x3E6AB47Fu, 0xBD7365D9u, 0x3DBF3DBDu, 0xBDE20325u, 0xBD7365D9u, 0xBD7365D9u, 0x3CD0A071u, 0xBD2DDB09u},
         {0x4D456B73u, 0xA9663561u, 0x2C1BA75Cu, 0x6AF87C23u, 0x32E3B5AEu, 0x70C20411u, 0x151A369Eu, 0x679E85E3u,
          0xEF04A961u, 0x0A165CD3u, 0xB5E6543Au, 0x941EA699u, 0x8413A2BCu, 0xDF2DAEE7u, 0x14D7B6F3u, 0x3EC239D4u,
          0x6959B6EBu, 0xCF700DF2u, 0x1A971B67u, 0xFA455786u, 0x45254419u, 0x38A6E764u, 0xFEA6A23Cu, 0xC6295B10u,
          0x91A48734u, 0xE62A1A6Fu, 0x01D00791u, 0xC9BB3ACBu, 0xBB67E0BBu, 0xB2A5738Du, 0x0155C107u, 0x3785F5FAu,
          0xA16A1280u, 0xC9CE33CAu, 0xDB0A42E0u, 0xF5774C3Fu}},
        {"fq5",    5u,              256, 0x3D073D59u, 0x9D32D1C4u, {140, 81, 39, 60, 117, 143, 89, 75},
         {0x3DED178Du, 0xBE1BBCA5u, 0xBEAF7E9Cu, 0xBE7D5CEFu, 0x3C39F45Au, 0x3E047E1Au, 0xBDED178Du, 0xBE37A14Du},
         {0xBA51CCD9u, 0xD87C0F22u, 0xE001FFE6u, 0x86DBD78Eu, 0xD32A0B09u, 0xAB79D9A4u, 0x9FD2BFCAu, 0x45EF78F2u,
          0x29EE7A3Fu, 0xDC3CA5C2u, 0xCCFD1EE9u, 0xB2276E1Eu, 0x0386FBD6u, 0x1A71A955u, 0xB3F96425u, 0x1754A48Du,
          0x68996B9Cu, 0x13D5B3AEu, 0x2A75CDA7u, 0x71E8902Eu, 0x4B7FDEF7u, 0x16D301C7u, 0x3A9FE499u, 0x37C65543u,
          0x7E4C0FB0u, 0xEC86BE27u, 0x085DBDE7u, 0xAFBD42F6u, 0xFE181013u, 0x33AB7183u, 0x067A8114u, 0x3E0A1C2Cu,
          0xAE9F5C33u, 0x04920A45u, 0xD82311FDu, 0x03FAEC60u, 0xAFE558F9u, 0x5C13CEA9u, 0xD82BA81Eu, 0xA25213D2u}},
        {"fq5p5",  kFitqCodeFq5p5,  256, 0x3D1DDC2Bu, 0x00E102EFu, {133, 96, 97, 71, 84, 127, 93, 119},
         {0x3E40A37Au, 0xBC023C0Au, 0xBB2DA563u, 0xBE0FCCF6u, 0xBD92838Bu, 0x3E201477u, 0xBCC35A0Fu, 0x3DE9563Du},
         {0x95355D30u, 0x8F5595E3u, 0x2328DB75u, 0x6D4B03DBu, 0x4E709919u, 0x83DFA89Cu, 0xBB8EB6E9u, 0x65E58C0Fu,
          0x32D34F42u, 0x6F09E159u, 0x40A94080u, 0x9A58B36Eu, 0xE20AD9C1u, 0x727DC439u, 0x43651BB7u, 0x31F5C273u,
          0x570061ADu, 0xBDC73377u, 0x23A8ADFDu, 0xAAE70EC2u, 0x4AA76644u, 0xA14335F1u, 0xBC5AA180u, 0x8AD82EC3u,
          0xC501AC26u, 0x2B7EB08Fu, 0x0ADF6063u, 0x873D074Bu, 0x78A650B6u, 0xCB0C6ECEu, 0xBA60C2B8u, 0x387DF38Cu,
          0xEB889F9Au, 0xBB8A195Fu, 0xC0685CABu, 0xA6C631CFu, 0x2F5D19B5u, 0x90DE46D4u, 0x1A5497D8u, 0x93AD3E66u,
          0x359D5E91u, 0x531444E4u, 0xD25969BDu, 0x81462A8Cu}},
        {"fq6",    kFitqCodeFq6,    256, 0x3D116618u, 0x94181DFFu, {104, 166, 93, 65, 66, 94, 96, 141},
         {0xBD9FF04Eu, 0x3E65E96Fu, 0xBE06F2C1u, 0xBE897283u, 0xBE86F2C1u, 0xBE01F33Fu, 0xBDEFE875u, 0x3DD1EB67u},
         {0x06B68C29u, 0x7632C2CAu, 0x80034580u, 0x013BB516u, 0x8336849Eu, 0x02BC37FAu, 0x6CA3DC7Au, 0x83E4EC66u,
          0x02743A6Cu, 0xA656AEF3u, 0x92868D0Eu, 0x5CE32CAFu, 0x56279862u, 0x8AB773A3u, 0x8B00F4A5u, 0xD0D8A9D2u,
          0x92964A02u, 0x8CA37806u, 0x6EAF8F45u, 0xDB93D8F8u, 0x17588BB8u, 0x022CF00Fu, 0xD5BF1103u, 0x502104D8u,
          0xF1E8FBA5u, 0x7590791Au, 0xD60BA7A0u, 0x1C341219u, 0xF2054292u, 0x55B4DE55u, 0xCCCB0997u, 0xF1185E5Au,
          0xC5912D3Au, 0x3343B93Au, 0x0FEE62F7u, 0xF7D3F653u, 0x7F621621u, 0x9979C6B4u, 0x4DD6B7CBu, 0x575AD035u,
          0x3DE17D02u, 0x48C43EC2u, 0x44F3BED4u, 0x8EEAC31Eu, 0xABE055A1u, 0x3AA32385u, 0x229BBA16u, 0x20DCF744u}},
        {"fq0p5",  kFitqCodeFq0p5,   64, 0x3F40BFF2u, 0xEF13E9F5u, {2, 2, 3, 2, 2, 0, 2, 1},
         {0x3D540657u, 0x3D540657u, 0x3E1F04C2u, 0x3D540657u, 0x3D540657u, 0xBE1F04C2u, 0x3D540657u, 0xBD540657u},
         {0x5E6DF7F7u}},
        {"fq0p75", kFitqCodeFq0p75, 192, 0x3FA43882u, 0x55CAF34Au, {2, 1, 1, 2, 1, 1, 0, 2},
         {0x3E34A48Fu, 0x00000000u, 0x00000000u, 0x3E34A48Fu, 0x00000000u, 0x00000000u, 0xBE34A48Fu, 0x3E34A48Fu},
         {0x51D0A09Fu, 0xA172074Du, 0x859C1D13u, 0xD6CB5B48u, 0xD7180000u}},
        {"fq1",    kFitqCodeFq1,    160, 0x3E56958Au, 0x8C497763u, {10, 2, 4, 1, 11, 2, 14, 2},
         {0x3D9386CFu, 0xBE22477Eu, 0xBDCE8989u, 0xBE3FC8DAu, 0x3DCE8989u, 0xBE22477Eu, 0x3E3FC8DAu, 0xBE22477Eu},
         {0x1EE6DD25u, 0xFBE231F5u, 0xDC665A56u, 0xE17AA3A3u, 0x3B846B4Eu}},
        {"fq5p5",  kFitqCodeFq5p5,  128, 0x3D1DDC2Bu, 0x45029C70u, {101, 112, 54, 97, 79, 112, 77, 44},
         {0x3C97F0B7u, 0x3D9D5DE2u, 0xBE6C0CD2u, 0xBB2DA563u, 0xBDC8C73Au, 0x3D9D5DE2u, 0xBDDE7BE6u, 0xBE912841u},
         {0x34395B42u, 0x63452B45u, 0xF0C41598u, 0x6984B875u, 0xCF1BF138u, 0x634B1873u, 0x2A537775u, 0xB93E8500u,
          0x2500FE02u, 0x3DFA0EF3u, 0xA60B36BBu, 0x3B39162Du, 0xAFC820F4u, 0xB6B16BD1u, 0x6C7CB707u, 0x8F4A584Eu,
          0xCBBC1F69u, 0xDF28AD68u, 0x7DC324A0u, 0xCFB9ECB0u, 0xCCB411C2u, 0xA1409F0Au}},
    };

    for (const auto & v : vecs) {
        std::vector<uint8_t> bytes(v.words.size() * 4u);
        std::memcpy(bytes.data(), v.words.data(), bytes.size());
        check(fitq::detail::zero_ring_padding_v2(v.code, bytes, v.rvals),
              ("zero_ring_padding_v2 valid for " + std::string(v.name) + "/" + std::to_string(v.rvals)).c_str());
        std::vector<uint8_t> q(v.rvals, 0xffu);
        fitq::decode_ring_v2(v.code, bytes, q);
        uint32_t fnv = 2166136261u;
        for (uint8_t x : q) fnv = (fnv ^ uint32_t(x)) * 16777619u;
        bool q8_ok = true, w8_ok = true;
        float unit_f = 0.0f;
        std::memcpy(&unit_f, &v.unit_u32, 4u);
        const float centre = fitq_code_centre(v.code);
        for (int i = 0; i < 8; ++i) {
            if (q[size_t(i)] != v.q8[i]) q8_ok = false;
            const float wf = ((float(q[size_t(i)]) - centre) * unit_f) * 0.1375f;
            uint32_t wb = 0;
            std::memcpy(&wb, &wf, 4u);
            if (wb != v.w8[i]) w8_ok = false;
        }
        check(fnv == v.fnv && q8_ok && w8_ok,
              ("FITQ 2.0 spec golden vector " + std::string(v.name) + "/" + std::to_string(v.rvals)).c_str());
    }

    // All-zero invariant across all 15 codes.
    const uint8_t zero_buf[48 * 4] = {};
    for (size_t i = 0; i < 15; ++i) {
        const auto & v = vecs[i];
        std::vector<uint8_t> q(256, 1u);
        fitq::decode_ring_v2(v.code, {zero_buf, v.words.size() * 4u}, q);
        bool all_z = true;
        for (uint8_t x : q) if (x != 0u) all_z = false;
        check(all_z, ("all-zero ring invariant for " + std::string(v.name)).c_str());
    }

    // Planted pad-bit & V=16 non-64-multiple refusals.
    {
        std::vector<uint32_t> b4(4, 0);
        check(!fitq::detail::zero_ring_padding_v2(kFitqCodeFq0p5, {reinterpret_cast<const uint8_t *>(b4.data()), 16}, 32),
              "V=16 rejects ring_vals=32");
        check(!fitq::detail::zero_ring_padding_v2(kFitqCodeFq0p5, {reinterpret_cast<const uint8_t *>(b4.data()), 16}, 96),
              "V=16 rejects ring_vals=96");
        std::vector<uint32_t> b8(8, 0);
        b8[7] = 1u;
        check(!fitq::detail::zero_ring_padding_v2(kFitqCodeFq2p5, {reinterpret_cast<const uint8_t *>(b8.data()), 32}, 96),
              "fq2p5/96 rejects dirty coarse pad bit");
        std::vector<uint32_t> b6(6, 0);
        b6[5] = 1u;
        check(!fitq::detail::zero_ring_padding_v2(kFitqCodeFq1p75, {reinterpret_cast<const uint8_t *>(b6.data()), 24}, 96),
              "fq1p75/96 rejects dirty coarse pad bit");
        // fq0p75/192: wc=5, cpad=16 (all fine-bit codes have V=4 and nvals%32==0 so ns%8==0 leaves zero fine pad bits).
        std::vector<uint32_t> b5 = vecs[16].words;
        b5[4] |= 1u;
        check(!fitq::detail::zero_ring_padding_v2(kFitqCodeFq0p75, {reinterpret_cast<const uint8_t *>(b5.data()), 20}, 192),
              "fq0p75/192 rejects dirty coarse pad bit");
        check_throws([&] {
            std::vector<uint8_t> out(192);
            fitq::decode_ring_v2(kFitqCodeFq0p75, {reinterpret_cast<const uint8_t *>(b5.data()), 20}, out);
        }, "decode_ring_v2 throws on dirty pad bit");
    }

    // Packedrow (full 256 + tail 128 -> width=384) & int8row row decoders.
    {
        const uint16_t sc_f16 = 0x3800u;  // 0.5 in FP16
        const uint8_t sc_bytes[2] = {uint8_t(sc_f16 & 0xffu), uint8_t(sc_f16 >> 8)};
        // Combine fq5p5 full (256) + fq5p5 short (128) = width 384 row!
        std::vector<uint32_t> row_w = vecs[13].words;
        row_w.insert(row_w.end(), vecs[18].words.begin(), vecs[18].words.end());
        check(fitq2_row_words(kFitqCodeFq5p5, 384) == row_w.size(), "fitq2_row_words(fq5p5, 384) matches");
        float unit_f = 0.0f;
        std::memcpy(&unit_f, &vecs[13].unit_u32, 4u);
        std::vector<float> out(384, 0.0f);
        fitq::decode_packedrow_v2(kFitqCodeFq5p5, unit_f, sc_bytes,
                                  {reinterpret_cast<const uint8_t *>(row_w.data()), row_w.size() * 4u}, out);
        bool ok_pr = true;
        const float centre = fitq_code_centre(kFitqCodeFq5p5);
        for (int i = 0; i < 8; ++i) {
            const float exp0 = (float(vecs[13].q8[i]) - centre) * unit_f * 0.5f;
            const float exp1 = (float(vecs[18].q8[i]) - centre) * unit_f * 0.5f;
            if (std::fabs(out[size_t(i)] - exp0) > 1e-6f || std::fabs(out[size_t(256 + i)] - exp1) > 1e-6f)
                ok_pr = false;
        }
        check(ok_pr, "decode_packedrow_v2 full+tail ring matches golden vectors");

        uint8_t u8_row[8] = {0, 127, 128, 129, 255, 64, 192, 100};
        std::vector<float> i8_out(8, 0.0f);
        fitq::decode_int8row_v2(sc_bytes, u8_row, i8_out);
        bool ok_i8 = true;
        for (int i = 0; i < 8; ++i) {
            const float exp_v = (float(u8_row[i]) - 128.0f) * 0.5f;
            if (i8_out[size_t(i)] != exp_v) ok_i8 = false;
        }
        check(ok_i8, "decode_int8row_v2 exact match");
    }
}

void test_v2_plain8_slice_and_manifest_records() {
    std::printf("-- test_v2_plain8_slice_and_manifest_records --\n");
    auto make_plain8_mem = [](uint32_t rows, uint32_t cols, bool rot_in, bool rot_out, uint32_t seed) {
        FitqMat hdr{};
        hdr.code = kFitqCodePlain8;
        hdr.rot_in_log2 = rot_in ? 7 : 0;
        hdr.rot_out_log2 = rot_out ? 7 : 0;
        hdr.flags = uint8_t(kFitqV2Plain8Flags | (rot_in ? kFitqFlagInSign : 0u) | (rot_out ? kFitqFlagOutSign : 0u));
        hdr.rows = rows;
        hdr.cols = cols;
        hdr.sign_bytes = rot_in ? (cols / 32u) * 4u : 0u;
        hdr.row_scale_bytes = rows * 4u;
        hdr.out_sign_bytes = rot_out ? (rows / 32u) * 4u : 0u;
        hdr.stream_bytes = rows * cols;
        hdr.slot_bytes = 0u;
        hdr.unit = 1.0f;
        hdr.centre = 128.0f;
        const size_t st_off = size_t(fitq_stream_offset(hdr, false));
        std::vector<char> buf(st_off + hdr.stream_bytes, 0);
        std::memcpy(buf.data(), &hdr, sizeof hdr);
        size_t off = sizeof hdr;
        uint32_t s = seed;
        if (hdr.sign_bytes) {
            const auto ins = make_u32_random({cols / 32u}, s += 3);
            std::memcpy(buf.data() + off, ins.bytes.data(), hdr.sign_bytes);
            off += hdr.sign_bytes;
        }
        for (uint32_t r = 0; r < rows; ++r) {
            const float sc = 0.002f + 0.01f * float(lcg(s) & 0xffffu) / 65535.0f;
            std::memcpy(buf.data() + off + size_t(r) * 4u, &sc, 4u);
        }
        off += hdr.row_scale_bytes;
        if (hdr.out_sign_bytes) {
            const auto outs = make_u32_random({rows / 32u}, s += 5);
            std::memcpy(buf.data() + off, outs.bytes.data(), hdr.out_sign_bytes);
            off += hdr.out_sign_bytes;
        }
        for (size_t i = 0; i < hdr.stream_bytes; ++i) buf[st_off + i] = char((lcg(s) >> 16) & 255u);
        return buf;
    };

    // Test plain8 across all 4 (rot_in, rot_out) combinations: decode, A8 matvec, reorder, slice, concat!
    uint32_t seed = 5500u;
    for (bool rot_in : {false, true}) {
        for (bool rot_out : {false, true}) {
            const auto raw = make_plain8_mem(384, 256, rot_in, rot_out, seed += 19);
            std::vector<float> W(384u * 256u);
            fitq::decode_mat_original(kFitqCodePlain8, raw, 384, 256, W.data());
            std::vector<float> x(256);
            uint32_t xs = seed + 7;
            for (uint32_t c = 0; c < 256; ++c) x[c] = float(int((lcg(xs) >> 16) & 1023u) - 512) / 256.0f;
            std::vector<float> y(384);
            fitq::fitq2_a8_block128_matvec(raw, x.data(), y.data(), 384, 256);
            double err2 = 0.0, ref2 = 0.0;
            for (uint32_t r = 0; r < 384; ++r) {
                double ref = 0.0;
                for (uint32_t c = 0; c < 256; ++c) ref += double(W[size_t(r) * 256u + c]) * double(x[c]);
                err2 += (double(y[r]) - ref) * (double(y[r]) - ref);
                ref2 += ref * ref;
            }
            check(std::sqrt(err2 / std::max(ref2, 1e-12)) < 0.015, "plain8 v2 A8 matvec matches W*x");

            // slice_fitq2_dense_rows exact match on [128, 384)
            const auto sl = fitq::slice_fitq2_dense_rows(raw, 128, 256);
            std::vector<float> W_sl(256u * 256u);
            fitq::decode_mat_original(kFitqCodePlain8, sl, 256, 256, W_sl.data());
            float max_sdiff = 0.0f;
            for (size_t i = 0; i < W_sl.size(); ++i)
                max_sdiff = std::max(max_sdiff, std::fabs(W_sl[i] - W[128u * 256u + i]));
            check(max_sdiff == 0.0f, "slice_fitq2_dense_rows on plain8 v2 is bit-exact");

            // reorder_fitq2_payload on plain8 v2
            const auto re = fitq::reorder_fitq2_payload(raw, {2, 0, 1}, 128, 0, {1, 0}, 128, 0);
            std::vector<float> W_re(384u * 256u);
            fitq::decode_mat_original(kFitqCodePlain8, re, 384, 256, W_re.data());
            float max_rdiff = 0.0f;
            const uint32_t ro[3] = {2, 0, 1};
            for (size_t rb = 0; rb < 3; ++rb)
                for (size_t r = 0; r < 128; ++r)
                    for (size_t c = 0; c < 128; ++c) {
                        const size_t sr = ro[rb] * 128u + r, dr = rb * 128u + r;
                        max_rdiff = std::max(max_rdiff, std::fabs(W_re[dr * 256u + c] - W[sr * 256u + 128u + c]));
                        max_rdiff = std::max(max_rdiff, std::fabs(W_re[dr * 256u + 128u + c] - W[sr * 256u + c]));
                    }
            check(max_rdiff == 0.0f, "reorder_fitq2_payload on plain8 v2 is bit-exact");

            // concat two slices back into original raw payload
            const auto sl0 = fitq::slice_fitq2_dense_rows(raw, 0, 128);
            const std::array<std::span<const char>, 2> sp{{{sl0.data(), sl0.size()}, {sl.data(), sl.size()}}};
            std::vector<char> cat;
            check(fitq::try_concat_fitq2_dense_payloads(sp, cat) && cat == raw,
                  "slice + concat round-trip on plain8 v2 is byte-exact");
        }
    }

    // slice_fitq2_dense_rows on packed fq2 payload + negative bounds checks
    {
        const auto pk = make_fitq2_payload_mem(kFitqCodeFq2, 384, 256, true, 6100u, false);
        const auto pk0 = fitq::slice_fitq2_dense_rows(pk, 0, 128);
        const auto pk1 = fitq::slice_fitq2_dense_rows(pk, 128, 256);
        const std::array<std::span<const char>, 2> sp{{{pk0.data(), pk0.size()}, {pk1.data(), pk1.size()}}};
        std::vector<char> cat;
        check(fitq::try_concat_fitq2_dense_payloads(sp, cat) && cat == pk,
              "slice + concat round-trip on packed fq2 is byte-exact");
        check_throws([&] { (void) fitq::slice_fitq2_dense_rows(pk, 64, 128); }, "slice rejects unaligned row_start");
        check_throws([&] { (void) fitq::slice_fitq2_dense_rows(pk, 256, 256); }, "slice rejects OOB range");
        check_throws([&] { (void) fitq::slice_fitq2_dense_rows(pk, 0, 0); }, "slice rejects zero row_count");
    }

    // Manifest parser & resolvers for plain8, int8row, packedrow (fq6), and normative meta/record gates.
    const fs::path dir = fs::temp_directory_path() / ("tqllm_fitq2_kinds_" + std::to_string(os::process_id()));
    fs::remove_all(dir);
    std::map<std::string, StEntry> st;
    st.emplace("s128.bits", make_u32_random({4}, 1));
    st.emplace("p8.u8", make_u8_const({128, 128}, 130));
    st.emplace("p8.sr", make_f32_scales(128, 2));
    st.emplace("p8r.u8", make_u8_const({128, 128}, 125));
    st.emplace("p8r.sr", make_f32_scales(128, 3));
    st.emplace("p8r.os", make_u32_random({4}, 4));
    auto make_f16_half = [](uint64_t n, uint16_t bits) {
        StEntry e;
        e.dtype = "F16";
        e.shape = {n};
        e.bytes.resize(size_t(n) * 2u);
        for (uint64_t i = 0; i < n; ++i) std::memcpy(e.bytes.data() + size_t(i) * 2u, &bits, 2u);
        return e;
    };
    st.emplace("emb.u8", make_u8_const({16, 128}, 129));
    st.emplace("emb.sc", make_f16_half(16, 0x3800u));  // exact FP16 0.5
    st.emplace("eng.st", make_u32_random({8, fitq2_row_words(kFitqCodeFq6, 384)}, 5));
    st.emplace("eng.sc", make_f16_half(8, 0x3800u));
    // Wrong-rank 2-D scale & sign tensors for resolver 1-D shape refusal checks.
    st.emplace("bad.sr2d", make_f32_scales(128, 6));
    st["bad.sr2d"].shape = {2, 64};
    st.emplace("bad.os2d", make_u32_random({2, 2}, 7));
    write_safetensors(dir / "model.safetensors", st);

    const std::string man = R"JSON({
      "format": "FITQ", "version": 2, "tile_order": "input_major",
      "meta": {
        "names": {"embedding": "emb", "experts": "exps", "head": "head", "layers": "layers"},
        "required_features": [], "a8_block_size": 128, "partial": null, "trim": null
      },
      "tensors": {
        "s128": {"kind": "signs", "block": 128, "n": 128, "parts": {"bits": "s128.bits"}},
        "m_p8": {"kind": "plain8", "shape": [128, 128], "rot_in": 1, "rot_out": 1, "parts": {"u8": "p8.u8", "s_row": "p8.sr"}},
        "m_p8r": {"kind": "plain8", "shape": [128, 128], "rot_in": 128, "rot_out": 128, "sign_in": "s128", "parts": {"u8": "p8r.u8", "s_row": "p8r.sr", "out_signs": "p8r.os"}},
        "m_p8_badsr": {"kind": "plain8", "shape": [128, 128], "rot_in": 1, "rot_out": 1, "parts": {"u8": "p8.u8", "s_row": "bad.sr2d"}},
        "m_p8_bados": {"kind": "plain8", "shape": [128, 128], "rot_in": 128, "rot_out": 128, "sign_in": "s128", "parts": {"u8": "p8r.u8", "s_row": "p8r.sr", "out_signs": "bad.os2d"}},
        "emb": {"kind": "int8row", "shape": [16, 128], "parts": {"u8": "emb.u8", "scale": "emb.sc"}},
        "eng": {"kind": "packedrow", "code": "fq6", "shape": [8, 384], "unit": 0.0354977548122406, "parts": {"streams": "eng.st", "scale": "eng.sc"}}
      }
    })JSON";
    write_file(dir / "fitq_manifest.json", man);
    const auto mf = fitq::parse_fitq2_manifest(dir);
    check(mf.find_plain8("m_p8") && mf.find_plain8("m_p8r") && mf.find_int8row("emb") && mf.find_packedrow("eng"),
          "manifest parses plain8, int8row, and packedrow records");

    const auto st_idx = safetensors_index(dir.string());
    const auto p8_parts = fitq::resolve_fitq2_plain8_parts(mf, "m_p8", *mf.find_plain8("m_p8"), st_idx);
    check(p8_parts.hdr.code == kFitqCodePlain8 && p8_parts.hdr.rot_in_log2 == 0 && p8_parts.hdr.rot_out_log2 == 0 &&
          p8_parts.hdr.flags == kFitqV2Plain8Flags && p8_parts.in_signs.bytes == 0,
          "resolve_fitq2_plain8_parts rot_in=1 rot_out=1");
    const auto p8r_parts = fitq::resolve_fitq2_plain8_parts(mf, "m_p8r", *mf.find_plain8("m_p8r"), st_idx);
    check(p8r_parts.hdr.rot_in_log2 == 7 && p8r_parts.hdr.rot_out_log2 == 7 && p8r_parts.in_signs.bytes == 16 &&
          p8r_parts.out_signs.bytes == 16,
          "resolve_fitq2_plain8_parts rot_in=128 rot_out=128");
    check_throws([&] { (void) fitq::resolve_fitq2_plain8_parts(mf, "m_p8_badsr", *mf.find_plain8("m_p8_badsr"), st_idx); },
                 "resolve_fitq2_plain8_parts rejects 2-D s_row");
    check_throws([&] { (void) fitq::resolve_fitq2_plain8_parts(mf, "m_p8_bados", *mf.find_plain8("m_p8_bados"), st_idx); },
                 "resolve_fitq2_plain8_parts rejects 2-D out_signs");
    const auto i8_parts = fitq::resolve_fitq2_int8row_parts("emb", *mf.find_int8row("emb"), st_idx);
    check(i8_parts.rows == 16 && i8_parts.cols == 128 && i8_parts.scale.bytes == 32 && i8_parts.data.bytes == 16 * 128,
          "resolve_fitq2_int8row_parts");
    const auto pr_parts = fitq::resolve_fitq2_packedrow_parts("eng", *mf.find_packedrow("eng"), st_idx);
    check(pr_parts.code == kFitqCodeFq6 && pr_parts.rows == 8 && pr_parts.cols == 384 &&
          pr_parts.data.bytes == 8u * fitq2_row_words(kFitqCodeFq6, 384) * 4u,
          "resolve_fitq2_packedrow_parts");

    // F32 s_row scales must be finite normal FP32 (|s| >= 2^-126, either sign) per FORMAT.md s1.2 rule 9.
    check(!fitq::fitq2_valid_f32_scale_bits(0x00000000u) && !fitq::fitq2_valid_f32_scale_bits(0x80000000u) &&
          !fitq::fitq2_valid_f32_scale_bits(0x00000047u) && !fitq::fitq2_valid_f32_scale_bits(0x80000047u) &&
          !fitq::fitq2_valid_f32_scale_bits(0x007fffffu) && !fitq::fitq2_valid_f32_scale_bits(0x807fffffu) &&
          fitq::fitq2_valid_f32_scale_bits(0x00800000u) && fitq::fitq2_valid_f32_scale_bits(0xbf800000u) &&
          !fitq::fitq2_valid_f32_scale_bits(0x7f800000u) && !fitq::fitq2_valid_f32_scale_bits(0xff800000u) &&
          !fitq::fitq2_valid_f32_scale_bits(0x7fc00000u),
          "fitq2_valid_f32_scale_bits enforces finite normal FP32 (both signs)");
    {
        for (uint32_t bad_bits : {0x00000000u, 0x80000000u, 0x00000047u, 0x80000047u, 0x7f800000u, 0x7fc00000u}) {
            auto bad_p8 = make_plain8_mem(128, 128, false, false, 7777u);
            std::memcpy(bad_p8.data() + sizeof(FitqMat) + 12u, &bad_bits, 4u);
            check_throws([&] {
                std::vector<float> W(128u * 128u);
                fitq::decode_mat_original(kFitqCodePlain8, bad_p8, 128, 128, W.data());
            }, "decode_mat_original rejects zero/subnormal/inf/nan F32 s_row");
        }
        // Negative normal F32 scale (-1.0f) must decode and negate the row cleanly.
        auto pos_p8 = make_plain8_mem(128, 128, false, false, 7778u);
        auto neg_p8 = pos_p8;
        const uint32_t pos_one = 0x3f800000u, neg_one = 0xbf800000u;
        std::memcpy(pos_p8.data() + sizeof(FitqMat) + 12u, &pos_one, 4u);
        std::memcpy(neg_p8.data() + sizeof(FitqMat) + 12u, &neg_one, 4u);
        std::vector<float> Wpos(128u * 128u), Wneg(128u * 128u);
        fitq::decode_mat_original(kFitqCodePlain8, pos_p8, 128, 128, Wpos.data());
        fitq::decode_mat_original(kFitqCodePlain8, neg_p8, 128, 128, Wneg.data());
        bool row_negated = true;
        for (size_t c = 0; c < 128; ++c) {
            if (std::fabs(Wneg[3u * 128u + c] + Wpos[3u * 128u + c]) > 1e-6f) row_negated = false;
        }
        check(row_negated, "decode_mat_original accepts valid negative normal F32 s_row");
    }

    // Normative meta & record gates on valid non-empty manifests.
    auto check_manifest_refusal = [&](const std::string & bad_man, const char * needle, const char * label) {
        write_file(dir / "fitq_manifest.json", bad_man);
        bool matched = false;
        try {
            (void) fitq::parse_fitq2_manifest(dir);
        } catch (const std::exception & e) {
            matched = std::string(e.what()).find(needle) != std::string::npos;
        }
        check(matched, label);
    };
    const std::string min_emb =
        R"("tensors":{"emb":{"kind":"int8row","shape":[16,128],"parts":{"u8":"emb.u8","scale":"emb.sc"}}})";
    const std::string names_ok = R"("names":{"embedding":"e","experts":"x","head":"h","layers":"l"})";
    auto check_meta_refusal = [&](const std::string & meta_json, const char * needle, const char * label) {
        check_manifest_refusal(
            R"({"format":"FITQ","version":2,"tile_order":"input_major","meta":)" + meta_json + "," + min_emb + "}",
            needle, label);
    };
    check_manifest_refusal(R"({"format":"FITQ","version":2,"tile_order":"input_major",)" + min_emb + "}",
                           "meta", "manifest rejects missing meta object");
    check_meta_refusal("null", "meta", "manifest rejects null meta");
    check_meta_refusal(R"({"partial":null})", "meta.names", "manifest rejects missing meta.names");
    check_meta_refusal(R"({"names":{"embedding":"e","experts":"x","head":"h"},"partial":null})",
                       "meta.names", "manifest rejects incomplete meta.names");
    check_meta_refusal(R"({"names":{"embedding":"e","experts":"x","head":"h","layers":"l","extra":"z"},"partial":null})",
                       "meta.names", "manifest rejects unexpected key in meta.names");
    check_meta_refusal(R"({"names":{"embedding":"","experts":"x","head":"h","layers":"l"},"partial":null})",
                       "meta.names", "manifest rejects empty string in meta.names");
    check_meta_refusal("{" + names_ok + "}", "meta.partial", "manifest rejects missing meta.partial");
    check_meta_refusal("{" + names_ok + R"(,"partial":true})", "partial", "manifest rejects non-null meta.partial");
    check_meta_refusal("{" + names_ok + R"(,"partial":null,"trim":{"layers":2}})", "trim", "manifest rejects non-null meta.trim");
    check_meta_refusal("{" + names_ok + R"(,"partial":null,"required_features":["future_ext_v3"]})",
                       "required_features", "manifest rejects unknown required_features with specific message");
    check_meta_refusal("{" + names_ok + R"(,"partial":null,"required_features":null})",
                       "required_features", "manifest rejects null required_features");
    check_meta_refusal("{" + names_ok + R"(,"partial":null,"a8_block_size":64})",
                       "a8_block_size", "manifest rejects a8_block_size=64");
    check_meta_refusal("{" + names_ok + R"(,"partial":null,"a8_block_size":null})",
                       "a8_block_size", "manifest rejects whole-token a8_block_size=null");
    check_meta_refusal("{" + names_ok + R"(,"partial":null,"partial":null})",
                       "duplicate", "manifest rejects duplicate meta key");
    // plain8 non-16 shape and table records with unexpected rotation/sign metadata must be refused.
    check_manifest_refusal(
        R"({"format":"FITQ","version":2,"tile_order":"input_major","meta":{)" + names_ok +
            R"(,"partial":null},"tensors":{"p":{"kind":"plain8","shape":[24,128],"rot_in":1,"rot_out":1,"parts":{"u8":"p8.u8","s_row":"p8.sr"}}}})",
        "16", "manifest rejects plain8 shape not multiple of 16");
    check_manifest_refusal(
        R"({"format":"FITQ","version":2,"tile_order":"input_major","meta":{)" + names_ok +
            R"(,"partial":null},"tensors":{"emb":{"kind":"int8row","shape":[16,128],"rot_in":128,"parts":{"u8":"emb.u8","scale":"emb.sc"}}}})",
        "unexpected", "manifest rejects int8row with rotation metadata");
    check_manifest_refusal(
        R"({"format":"FITQ","version":2,"tile_order":"input_major","meta":{)" + names_ok +
            R"(,"partial":null},"tensors":{"emb":{"kind":"int8row","shape":[16,128],"parts":{"u8":"emb.u8","scale":"emb.sc","out_signs":null}}}})",
        "unexpected", "manifest rejects int8row with null parts.out_signs");
    check_manifest_refusal(
        R"({"format":"FITQ","version":2,"tile_order":"input_major","meta":{)" + names_ok +
            R"(,"partial":null},"tensors":{"emb":{"kind":"int8row","shape":[16,128],"parts":{"u8":"emb.u8","scale":"emb.sc","bits":"s128.bits"}}}})",
        "unexpected", "manifest rejects int8row with parts.bits");
    check_manifest_refusal(
        R"({"format":"FITQ","version":2,"tile_order":"input_major","meta":{)" + names_ok +
            R"(,"partial":null},"tensors":{"eng":{"kind":"packedrow","code":"fq6","shape":[8,384],"unit":0.035,"sign_in":"s","parts":{"streams":"eng.st","scale":"eng.sc"}}}})",
        "unexpected", "manifest rejects packedrow with sign_in metadata");
    check_manifest_refusal(
        R"({"format":"FITQ","version":2,"tile_order":"input_major","meta":{)" + names_ok +
            R"(,"partial":null},"tensors":{"eng":{"kind":"packedrow","code":"fq6","shape":[8,384],"unit":0.035,"parts":{"streams":"eng.st","scale":"eng.sc","out_signs":""}}}})",
        "unexpected", "manifest rejects packedrow with empty parts.out_signs");
    check_manifest_refusal(
        R"({"format":"FITQ","version":2,"tile_order":"input_major","meta":{)" + names_ok +
            R"(,"partial":null},"tensors":{"eng":{"kind":"packedrow","code":"fq6","shape":[8,384],"unit":0.035,"parts":{"streams":"eng.st","scale":"eng.sc","bits":null}}}})",
        "unexpected", "manifest rejects packedrow with null parts.bits");
    // Table-only manifest (int8row/packedrow without packed/plain8) with valid meta must parse cleanly.
    write_file(dir / "fitq_manifest.json",
               R"({"format":"FITQ","version":2,"tile_order":"input_major","meta":{)" + names_ok +
                   R"(,"partial":null},)" + min_emb + "}");
    check(fitq::parse_fitq2_manifest(dir).find_int8row("emb") != nullptr, "table-only FITQ2 manifest parses");
    fs::remove_all(dir);
}

void test_physical_gguf_refuses_fitq2() {
    std::printf("-- test_physical_gguf_refuses_fitq2 --\n");
    const fs::path p = fs::temp_directory_path() / ("tqllm_fitq2_bad_" + std::to_string(os::process_id()) + ".gguf");
    for (uint32_t bad_type = uint32_t(GGML_FITQ2_EXPS); bad_type <= uint32_t(GGML_FITQ2_FQ5P5); ++bad_type) {
        std::vector<char> buf;
        auto put = [&](const void * src, size_t n) {
            const auto * c = static_cast<const char *>(src);
            buf.insert(buf.end(), c, c + n);
        };
        auto u32 = [&](uint32_t v) { put(&v, 4); };
        auto u64 = [&](uint64_t v) { put(&v, 8); };
        put("GGUF", 4);
        u32(3);
        u64(1);
        u64(0);
        const std::string tname = "w";
        u64(tname.size());
        put(tname.data(), tname.size());
        u32(2);
        u64(128);
        u64(128);
        u32(bad_type);
        u64(0);
        while (buf.size() % 32) buf.push_back(0);
        std::ofstream out(p, std::ios::binary);
        out.write(buf.data(), std::streamsize(buf.size()));
        out.close();
        check_throws([&] { (void) gguf_open_shard(p.string()); }, "physical GGUF refuses internal FITQ2 type");
    }
    fs::remove(p);
}

void test_fitq2_multipart_large_stream_and_disk_order() {
    std::printf("-- test_fitq2_multipart_large_stream_and_disk_order --\n");
    const fs::path dir = fs::temp_directory_path() / ("tqllm_fitq2_mp_" + std::to_string(os::process_id()));
    fs::remove_all(dir);

    // 1024x1024 fq3p5 -> stream_bytes = 64*64*112 = 458,752 B >= 6 * 65,536 B:
    // exercises real multi-part 4 KiB-aligned O_DIRECT stream striping across parts 0..5.
    constexpr uint32_t R = 1024, C = 1024;
    constexpr int N = 3;
    const uint32_t tw = fitq_tile_bytes(3) / 4u;
    std::map<std::string, StEntry> st;
    std::string man_tensors;
    uint32_t seed = 900;
    // Place experts out-of-order lexicographically ("exp.0" < "exp.10" < "exp.2") to verify slice_disk_order sorts by disk offset.
    const char * keys[N] = {"exp.0", "exp.2", "exp.10"};
    st.emplace("shared.in.signs", make_u32_random({C / 32u}, seed += 7));
    man_tensors += "\"shared.in\":{\"kind\":\"signs\",\"block\":128,\"n\":1024,\"shape\":[1024],\"parts\":{\"bits\":\"shared.in.signs\"}}";
    for (int i = 0; i < N; ++i) {
        const std::string k = keys[i];
        st.emplace(k + ".s_row", make_f32_scales(R, seed += 13));
        st.emplace(k + ".streams", make_u32_random({C / 16u, R / 16u, tw}, seed += 11));
        // Put out_signs at tail (lexicographically after streams via "z_" prefix, matching real 422B shards).
        st.emplace("z_" + k + ".out_signs", make_u32_random({R / 32u}, seed += 17));
        man_tensors += ",\"" + k + "\":{\"kind\":\"packed\",\"code\":\"fq3p5\",\"tile_order\":\"input_major\","
                       "\"shape\":[1024,1024],\"rot_in\":128,\"rot_out\":128,\"unit\":0.14546477794647217,"
                       "\"sign_in\":\"shared.in\",\"parts\":{\"streams\":\"" + k + ".streams\",\"s_row\":\"" + k +
                       ".s_row\",\"out_signs\":\"z_" + k + ".out_signs\"}}";
    }
    write_safetensors(dir / "model.safetensors", st);
    write_file(dir / "config.json", "{\"model_type\":\"mistral_large5\",\"quantization_config\":{\"quant_method\":\"fitq\",\"version\":\"2.0\",\"tile_order\":\"input_major\",\"manifest\":\"fitq_manifest.json\"}}");
    write_file(dir / "fitq_manifest.json",
               "{\"format\":\"FITQ\",\"version\":2,\"tile_order\":\"input_major\","
               "\"meta\":{\"names\":{\"embedding\":\"e\",\"experts\":\"x\",\"head\":\"h\",\"layers\":\"l\"},\"partial\":null},\"tensors\":{" +
               man_tensors + "}}");

    {
        const HfFolder hf(dir.string());
        // Pass modules in logical order [exp.0, exp.2, exp.10]; on disk map orders them as exp.0 < exp.10 < exp.2.
        const GgufTensor t = hf.fitq2_stack({"exp.0", "exp.2", "exp.10"});
        const size_t sb = size_t(t.bytes / N);
        check(t.slice_disk_order && t.slice_disk_order->size() == N &&
                  (*t.slice_disk_order)[0] < (*t.slice_disk_order)[2] &&
                  (*t.slice_disk_order)[2] < (*t.slice_disk_order)[1],
              "slice_disk_order reflects physical shard offset order (exp.0 < exp.10 < exp.2)");

        // Invalid part_idx, n_parts, and dst_bytes must throw cleanly.
        {
            std::vector<char> tmp(sb, 0);
            check_throws([&] { t.read_slice_part(0, -1, 6, tmp.data(), tmp.size(), false); }, "rejects part_idx < 0");
            check_throws([&] { t.read_slice_part(0, 6, 6, tmp.data(), tmp.size(), false); }, "rejects part_idx >= n_parts");
            check_throws([&] { t.read_slice_part(0, 0, 0, tmp.data(), tmp.size(), false); }, "rejects n_parts <= 0");
            check_throws([&] { t.read_slice_part(0, 0, 6, tmp.data(), tmp.size() - 64u, false); }, "rejects wrong dst_bytes");
        }

        for (uint64_t e = 0; e < N; ++e) {
            const auto ref = t.make_slice(e);
            // Bitwise complement of ref guarantees any byte written by a part flips from ~ref[i] to ref[i].
            std::vector<char> comp(sb);
            for (size_t i = 0; i < sb; ++i) comp[i] = char(~uint8_t(ref[i]));

            for (int n_parts : {1, 2, 4, 6}) {
                for (bool dp : {false, true}) {
                    // Prove strict mutual disjointness AND complete coverage across parts 0..n_parts-1.
                    std::vector<int> write_count(sb, 0);
                    std::vector<char> assembled(comp);
                    int parts_with_writes = 0;
                    for (int pt = 0; pt < n_parts; ++pt) {
                        std::vector<char> probe(comp);
                        t.read_slice_part(e, pt, n_parts, probe.data(), probe.size(), dp);
                        size_t changed = 0;
                        for (size_t i = 0; i < sb; ++i) {
                            if (probe[i] != comp[i]) {
                                ++write_count[i];
                                assembled[i] = probe[i];
                                ++changed;
                            }
                        }
                        if (changed > 0) ++parts_with_writes;
                    }
                    bool exact_once = (assembled == ref);
                    for (size_t i = 0; i < sb && exact_once; ++i) {
                        if (write_count[i] != 1) exact_once = false;
                    }
                    check(exact_once, "large-stream read_slice_part writes every byte exactly once and matches make_slice");
                    check(parts_with_writes == n_parts, "every multi-part stripe actually wrote a non-empty range");
                }
            }

            // Concurrent 6-thread multi-part O_DIRECT assembly into one shared destination buffer.
            std::vector<char> par_got(comp);
            std::vector<std::thread> workers;
            for (int pt = 0; pt < 6; ++pt) {
                workers.emplace_back([&, pt] { t.read_slice_part(e, pt, 6, par_got.data(), par_got.size(), true); });
            }
            for (auto & w : workers) w.join();
            check(par_got == ref, "concurrent 6-thread read_slice_part matches make_slice byte-for-byte");
        }
    }

    // Direct slot staging (make_slice, read_slice_body, read_slice_part) must refuse malformed F32 s_row scales.
    for (uint32_t bad_bits : {0x7fc00000u, 0x00000047u}) {
        auto bad_st = st;
        std::memcpy(bad_st.at("exp.0.s_row").bytes.data() + 16u, &bad_bits, 4u);
        write_safetensors(dir / "model.safetensors", bad_st);
        const HfFolder bad_hf(dir.string());
        const GgufTensor bad_t = bad_hf.fitq2_stack({"exp.0"});
        check_throws([&] { (void) bad_t.make_slice(0); }, "direct make_slice refuses malformed F32 s_row");
        for (bool dp : {false, true}) {
            std::vector<char> tmp(size_t(bad_t.bytes), 0);
            check_throws([&] { bad_t.read_slice_body(0, tmp.data(), tmp.size(), dp); },
                         "direct read_slice_body refuses malformed F32 s_row");
            check_throws([&] { bad_t.read_slice_part(0, 0, 6, tmp.data(), tmp.size(), dp); },
                         "direct read_slice_part refuses malformed F32 s_row");
        }
    }
    fs::remove_all(dir);
}

}  // namespace

int main() {
    test_tile_values();
    test_v2_spec_golden_vectors();
    test_codec_and_a8_matvec();
    test_v2_plain8_slice_and_manifest_records();
    test_nemochonk_fitq2_folder();
    test_fitq2_multipart_large_stream_and_disk_order();
    test_physical_gguf_refuses_fitq2();
    if (failures) {
        std::fprintf(stderr, "\nFAIL: %d check(s) failed\n", failures);
        return 1;
    }
    std::printf("\nPASS: FITQ 2.0 reader, codec, A8 Block-128 ref, and NemoChonk mapper\n");
    return 0;
}
