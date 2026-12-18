#include "core/image_cache_key.hpp"
#include "core/fitq_sha256.hpp"
#include "models/qwen/qwen4exp/decode_rules.hpp"

#include <barrier>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string_view>
#include <thread>
#include <vector>

static void check(bool ok, const char * msg) {
    if (!ok) {
        std::fprintf(stderr, "image_key: FAIL: %s\n", msg);
        std::exit(1);
    }
}

struct PrefillPeer {
    uint64_t other = 0;
    unsigned votes = 0;
    bool closed = false, disconnected = false;
    int world() const { return 2; }
    void ctl_all_gather(const void * mine, void * all, size_t bytes) {
        check(bytes == sizeof(other), "setup exchanges one vote per rank");
        ++votes;
        if (disconnected) throw std::runtime_error("link lost");
        auto * ranks = static_cast<uint64_t *>(all);
        ranks[0] = *static_cast<const uint64_t *>(mine);
        ranks[1] = other;
    }
    void shutdown() { closed = true; }
};

struct PrefillLink {
    using Schedule = tqllm::flashnext::SplitPrefillSchedule;
    char votes[2][sizeof(Schedule)] = {};
    size_t sizes[2] = {};
    std::barrier<> exchange{2};
};

struct ConnectedPrefillPeer {
    PrefillLink & link;
    int rank;
    bool closed = false;
    void ctl_all_gather(const void * mine, void * all, size_t bytes) {
        check(bytes <= sizeof(link.votes[0]), "prefill exchange fits the link");
        link.sizes[rank] = bytes;
        std::memcpy(link.votes[rank], mine, bytes);
        link.exchange.arrive_and_wait();
        check(link.sizes[0] == link.sizes[1], "the ranks enter the same prefill exchange");
        auto * dst = static_cast<char *>(all);
        for (int r = 0; r < 2; ++r) std::memcpy(dst + r * bytes, link.votes[r], bytes);
        link.exchange.arrive_and_wait();
    }
    void shutdown() { closed = true; }
};

static void recover_after_preschedule_failure() {
    using namespace tqllm::flashnext;
    PrefillLink link;
    auto rank = [&](int rank_id) {
        ConnectedPrefillPeer peer{link, rank_id};
        for (bool fail_setup : {true, false}) {
            bool agreed_failure = false;
            bool completed = false;
            try {
                prepare_split_prefill_phase(&peer, agreed_failure, [&] {
                    if (fail_setup && rank_id == 1) throw std::runtime_error("local bank setup failed");
                });
                const SplitPrefillSchedule mine{256, 0, 0, 0, 1};
                SplitPrefillSchedule ranks[2] = {};
                peer.ctl_all_gather(&mine, ranks, sizeof mine);
                const auto shape = agree_split_prefill_schedule(ranks[0], ranks[1], false);
                check(shape.chunk == 256, "retry exchanges the unplanned short-text schedule");
                agree_split_prefill_phase(&peer, nullptr, agreed_failure);
                completed = true;
            } catch (const std::runtime_error & e) {
                const std::string_view expected = rank_id == 1 ? "local bank setup failed" : "prefill setup failed on the other layer rank";
                check(fail_setup && e.what() == expected, "both ranks report the setup failure");
            }
            check(agreed_failure == fail_setup && completed != fail_setup && !peer.closed,
                  "the failed request is rejected and the retry completes on the same link");
        }
    };
    std::jthread follower(rank, 1);
    rank(0);
}

static void short_split_text_setup() {
    using namespace tqllm::flashnext;
    constexpr uint64_t failed = std::numeric_limits<uint64_t>::max();
    for (bool local_failure : {false, true}) {
        PrefillPeer peer{local_failure ? 0u : failed};
        auto * split = split_prefill_setup_peer(&peer, 1);
        auto error = local_failure ? std::make_exception_ptr(std::runtime_error("local setup failed")) : std::exception_ptr{};
        bool agreed_failure = false;
        std::string_view expected = local_failure ? "local setup failed" : "prefill setup failed on the other layer rank";
        bool threw = false;
        try { agree_split_prefill_phase(split, error, agreed_failure); }
        catch (const std::runtime_error & e) { threw = e.what() == expected; }
        check(threw && agreed_failure && peer.votes == 1 && !peer.closed, "a short text request rejects setup on both ranks before schedule exchange");

        peer.other = 0;
        agree_split_prefill_phase(split, nullptr, agreed_failure);
        check(!agreed_failure && peer.votes == 2, "the next request can use the link after an agreed failure");

        peer.disconnected = true;
        threw = false;
        try { agree_split_prefill_phase(split, nullptr, agreed_failure); }
        catch (const std::runtime_error &) { threw = true; }
        check(threw && !agreed_failure && peer.closed, "a broken setup exchange closes the link");
    }
    recover_after_preschedule_failure();
}

static void short_image_mtp_embeddings() {
    using namespace tqllm::flashnext;
    constexpr int prompt_tokens = 54, width = 2;
    const std::vector<ImageRows> images = {{12, 2, 0}, {51, 2, 2}};
    const std::vector<float> projected = {1, 2, 3, 4, 5, 6, 7, 8};
    // Residual positions [0, 53) pair with prompt tokens [1, 54). The gathered rows include placeholder values.
    std::vector<float> gathered((prompt_tokens - 1) * width, -1.f);
    replace_image_embedding_rows(gathered, images, projected, width, 1);
    auto expected = std::vector<float>(gathered.size(), -1.f);
    std::copy_n(projected.begin(), 4, expected.begin() + 11 * width);
    std::copy_n(projected.begin() + 4, 4, expected.begin() + 50 * width);
    check(gathered == expected, "short image MTP KV fallback uses the actual next-token visual rows and preserves text");

    std::vector<float> resumed(2 * width, -1.f);
    replace_image_embedding_rows(resumed, images, projected, width, 52);
    check(resumed == std::vector<float>{7, 8, -1, -1}, "resumed MTP spans use absolute next-token positions");
}

// #264: image keys are SHA-256 based and the server cache compares the full digest.
static void image_keys_are_sha256() {
    tqllm::fitq::Sha256 abc;
    abc.update(std::string_view("abc"));
    check(abc.hex() == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", "sha256(abc) test vector");
    const auto d = abc.digest();
    check(d[0] == 0xba && d[31] == 0xad, "digest() bytes match hex()");

    // The prompt key is the first 64 bits of SHA-256 over (w, h, nx, ny little-endian u32) + pixels, not FNV.
    const std::vector<uint8_t> rgb = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    tqllm::fitq::Sha256 ref;
    const uint8_t head[16] = {2, 0, 0, 0, 2, 0, 0, 0, 16, 0, 0, 0, 16, 0, 0, 0};
    ref.update({head, sizeof head});
    ref.update({rgb.data(), rgb.size()});
    const auto rd = ref.digest();
    uint64_t want = 0;
    for (int i = 0; i < 8; ++i) want = (want << 8) | rd[size_t(i)];
    check(tqllm::hash_image_rgb(2, 2, 16, 16, rgb.data(), rgb.size()) == (want ? want : 1ull),
          "hash_image_rgb is the SHA-256 prefix of grid + pixels");

    // Cache identity compares all 32 digest bytes and the length: two entries that agree on the first 64 bits
    // (what a forged collision would have to match) are still different images.
    const std::vector<uint8_t> f1 = {'f', 'i', 'l', 'e', '1'}, f2 = {'f', 'i', 'l', 'e', '2'};
    const auto a = tqllm::image_bytes_digest(f1.data(), f1.size());
    const auto b = tqllm::image_bytes_digest(f2.data(), f2.size());
    check(a != b, "different files have different cache identities");
    check(a == tqllm::image_bytes_digest(f1.data(), f1.size()), "the same file has the same cache identity");
    tqllm::ImageBytesDigest forged = a;
    forged.sha[31] ^= 1;
    check(forged != a, "a digest equal in its first 64 bits but not the rest does not hit the cache");
    tqllm::ImageBytesDigest longer = a;
    longer.len += 1;
    check(longer != a, "same digest bytes with another length does not hit the cache");
}

int main(int argc, char ** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "short-split-text-setup") { short_split_text_setup(); return 0; }
    if (argc == 2 && std::string_view(argv[1]) == "short-image-mtp-embeddings") { short_image_mtp_embeddings(); return 0; }
    image_keys_are_sha256();

    const std::vector<uint8_t> rgb_a = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    const std::vector<uint8_t> rgb_b = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 99};
    const uint64_t ka = tqllm::hash_image_rgb(2, 2, 16, 16, rgb_a.data(), rgb_a.size());
    const uint64_t kb = tqllm::hash_image_rgb(2, 2, 16, 16, rgb_b.data(), rgb_b.size());
    const uint64_t kc = tqllm::hash_image_rgb(2, 2, 8, 32, rgb_a.data(), rgb_a.size());
    check(ka != 0 && kb != 0 && kc != 0, "image hashes are non-zero");
    check(ka != kb, "different pixels yield different keys");
    check(ka != kc, "different patch grid yields different keys");

    const std::vector<tqllm::ImageSpanKey> img_a = {{100, 256, 16, 16, ka}};
    const std::vector<tqllm::ImageSpanKey> img_b = {{100, 256, 16, 16, kb}};
    const std::vector<tqllm::ImageSpanKey> img_a_shifted = {{104, 256, 16, 16, ka}};
    const std::vector<tqllm::ImageSpanKey> img_a_unkeyed = {{100, 256, 16, 16, 0}};
    const std::vector<tqllm::ImageSpanKey> img_a_two = {{100, 256, 16, 16, ka}, {420, 64, 8, 8, kb}};

    // Follow-up turn keeping img_a in history reuses past it.
    check(tqllm::image_prefix_limit(img_a, img_a, 420) == 420, "same image matches past its span");
    // Replacing image with same-grid img_b stops right before it (at=100), never false-hits on pad tokens.
    check(tqllm::image_prefix_limit(img_a, img_b, 420) == 100, "different image with same grid stops before image");
    // Unkeyed spans must never match across turns past the image.
    check(tqllm::image_prefix_limit(img_a_unkeyed, img_a_unkeyed, 420) == 100, "unkeyed images never hit");
    // Shifted placement stops at earlier start.
    check(tqllm::image_prefix_limit(img_a, img_a_shifted, 420) == 100, "shifted image stops at earlier at");
    // Stopping before the second diverged image still reuses through the first matching image.
    check(tqllm::image_prefix_limit(img_a_two, img_a, 500) == 420, "second image missing stops at second image");
    check(tqllm::image_prefix_limit(img_a, {}, 420) == 100, "text-only prompt stops before cached image");
    check(tqllm::image_prefix_limit({}, img_a, 420) == 100, "text-only cache stops before new image");
    check(tqllm::image_prefix_limit(img_a, img_b, 80) == 80, "prefix wholly before image still matches");

    // Verify reusable_prefix / reusable_from overloads (Flash-Next prompt cache).
    std::vector<uint32_t> seq(500, 7);
    std::vector<uint32_t> cur(520, 7);
    check(tqllm::flashnext::reusable_prefix(seq, img_a, 400, cur, img_a) == 400, "snap after matching image hits");
    check(tqllm::flashnext::reusable_prefix(seq, img_a, 400, cur, img_b) == 0, "snap after replaced image misses");
    check(tqllm::flashnext::reusable_prefix(seq, img_a, 80, cur, img_b) == 80, "snap before replaced image still hits");
    check(tqllm::flashnext::reusable_prefix(seq, img_a, 100, cur, img_b) == 0, "MTP snapshot at a replaced image's first token misses");
    check(tqllm::flashnext::reusable_prefix(seq, img_a, 100, cur, {}) == 0, "MTP snapshot at a removed image's first token misses");
    check(tqllm::flashnext::reusable_from(seq, img_a, 460, 400, cur, img_b) == 0, "live and snap after replaced image miss");
    check(tqllm::flashnext::reusable_from(seq, img_a, 460, 400, cur, img_a) == 460, "live after matching image hits");

    using tqllm::flashnext::image_embedding_at;
    const std::vector<tqllm::flashnext::ImageRows> rows = {{12, 1, 0}, {254, 4, 1}};
    const std::vector<float> embedding = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    check(image_embedding_at(rows, embedding, 2, 256) == embedding.data() + 6, "MTP chunk edge selects the next visual row");
    check(image_embedding_at(rows, embedding, 2, 258) == nullptr, "MTP text edge gathers its token embedding");
    check(image_embedding_at(rows, {}, 2, 256) == nullptr, "geometry alone has no visual row");

    using tqllm::flashnext::split_kept_matches;
    check(!split_kept_matches({0, 0, 0, 2}, {100, 0, 256, 2}), "a prefix imported by only one rank cannot be reused");
    check(!split_kept_matches({100, 0, 256, 2}, {100, 0, 0, 2}), "a prefix with different resume chunking cannot be reused");
    check(split_kept_matches({100, 0, 256, 2}, {100, 0, 256, 2}), "matching kept prefixes can be reused");
    using tqllm::flashnext::valid_split_prefill_schedule;
    check(!valid_split_prefill_schedule(256, 512, 0, true), "a turn schedule requires a positive grid");
    check(valid_split_prefill_schedule(256, 512, 0, false), "a non-turn schedule has no grid");

    // A resumed turn can append many short messages without ever running the layer-major planner.
    using namespace tqllm::flashnext;
    constexpr int prefix = 2048, appended = 20000;
    std::vector<int> starts;
    for (int p = prefix; p < prefix + appended; p += 160) starts.push_back(p);
    check(!turn_has_long(starts, prefix, prefix + appended), "the long follow-up contains only short messages");
    const SplitPrefillSchedule small_card{small_card_chunk(appended, 32768), 0, 0, 0, 0};
    const SplitPrefillSchedule regular_card{16384, 0, 0, 0, 0};
    check(appended <= small_card.chunk && appended > regular_card.chunk, "local chunk choices would disagree on pipelining");
    const auto schedule = agree_split_prefill_schedule(small_card, regular_card, true);
    check(schedule.chunk == regular_card.chunk && split_first_token_late(true, appended > schedule.chunk),
          "unplanned split turns agree on the chunk and pipeline despite different card sizes");

    // Verify clip_image_spans excludes images starting at or spanning past snapshot boundary.
    const auto clipped = tqllm::clip_image_spans(img_a_two, 400);
    check(clipped.size() == 1 && clipped[0].at == 100, "clip keeps only images inside [0, snap)");

    std::printf("image_key: PASS\n");
    return 0;
}
