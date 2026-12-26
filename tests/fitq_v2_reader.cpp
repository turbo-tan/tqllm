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
        "{\"format\":\"FITQ\",\"version\":2,\"tile_order\":\"input_major\",\"meta\":{\"tiny\":1e-400,\"huge\":1e500,\"esc\":\"a\\u0041b\"},\"tensors\":{" +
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
    write_file(dir / "fitq_manifest.json", R"({"format":"FITQ","version":1,"tile_order":"input_major","tensors":{}})");
    check_throws([&] { (void) fitq::parse_fitq2_manifest(dir); }, "manifest rejects version != 2");

    write_file(dir / "fitq_manifest.json", R"({"format":"FITQ","version":2,"tile_order":"row_major","tensors":{}})");
    check_throws([&] { (void) fitq::parse_fitq2_manifest(dir); }, "manifest rejects non-input_major tile_order");

    write_file(dir / "fitq_manifest.json",
               R"({"format":"FITQ","version":2,"tile_order":"input_major","tensors":{"a":{"kind":"packed","code":"t6","shape":[128,128],"rot_in":128,"rot_out":128,"unit":0.1,"sign_in":"s","parts":{"streams":"a.s","s_row":"a.r","out_signs":"a.o"}}}})");
    check_throws([&] { (void) fitq::parse_fitq2_manifest(dir); }, "manifest rejects FITQ 1.0 code name t6");

    write_file(dir / "fitq_manifest.json",
               R"({"format":"FITQ","version":2,"tile_order":"input_major","tensors":{"a":{"kind":"packed","code":"fq5","shape":[128,128],"rot_in":128,"rot_out":128,"unit":0.1,"sign_in":"missing","parts":{"streams":"a.s","s_row":"a.r","out_signs":"a.o"}}}})");
    check_throws([&] { (void) fitq::parse_fitq2_manifest(dir); }, "manifest rejects missing sign_in reference");

    write_file(dir / "fitq_manifest.json",
               R"({"format":"FITQ","version":2,"tile_order":"input_major","tensors":{"s":{"kind":"signs","block":128,"n":128,"parts":{"bits":"s.b"}},"a":{"kind":"packed","code":"fq5","shape":[128,128],"rot_in":128,"rot_out":128,"unit":1e-100,"sign_in":"s","parts":{"streams":"a.s","s_row":"a.r","out_signs":"a.o"}}}})");
    check_throws([&] { (void) fitq::parse_fitq2_manifest(dir); }, "manifest rejects FP32-underflowing unit");

    write_file(dir / "fitq_manifest.json",
               R"({"format":"FITQ","version":2,"tile_order":"input_major","tensors":{"s":{"kind":"signs","block":128,"n":128,"shape":[256],"parts":{"bits":"s.b"}}}})");
    check_throws([&] { (void) fitq::parse_fitq2_manifest(dir); }, "manifest rejects contradictory signs n and shape");

    write_file(dir / "fitq_manifest.json",
               R"({"format":"FITQ","version":2,"tile_order":"input_major","meta":{"bad":"\x"},"tensors":{}})");
    check_throws([&] { (void) fitq::parse_fitq2_manifest(dir); }, "manifest rejects invalid JSON escape in skipped string");

    write_file(dir / "fitq_manifest.json",
               R"({"format":"FITQ","version":2,"tile_order":"input_major","tensors":{"a":{"kind":"packed","code":"fq5","shape":[128],"shape":[128],"rot_in":128,"rot_out":128,"unit":0.1,"sign_in":"s","parts":{"streams":"a.s","s_row":"a.r","out_signs":"a.o"}}}})");
    check_throws([&] { (void) fitq::parse_fitq2_manifest(dir); }, "manifest rejects duplicate shape key");

    fs::remove_all(dir);
}

void test_physical_gguf_refuses_fitq2() {
    std::printf("-- test_physical_gguf_refuses_fitq2 --\n");
    const fs::path p = fs::temp_directory_path() / ("tqllm_fitq2_bad_" + std::to_string(os::process_id()) + ".gguf");
    for (uint32_t bad_type : {uint32_t(GGML_FITQ2_EXPS), uint32_t(GGML_FITQ2_FQ3P5),
                              uint32_t(GGML_FITQ2_FQ5), uint32_t(GGML_FITQ2_FQ6)}) {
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
    write_file(dir / "fitq_manifest.json", "{\"format\":\"FITQ\",\"version\":2,\"tile_order\":\"input_major\",\"tensors\":{" + man_tensors + "}}");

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
    fs::remove_all(dir);
}

}  // namespace

int main() {
    test_tile_values();
    test_codec_and_a8_matvec();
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
