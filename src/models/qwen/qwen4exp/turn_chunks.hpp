#pragma once
// Turn chunks (--prompt-cache, chat prompts): where a turn prompt's prefill chunks end and which states it keeps.
// Split out of decode_rules.hpp (its size limit); included by it.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace tqllm::flashnext {

// --prompt-cache, chat prompts (turn chunks, the rule of the qwen35 CUDA and Metal engines). The prefill kernels are not
// chunk-size invariant, so a turn resumed kTail before the last prompt's end (or after its reply) read other chunks than a
// cold read of the same prompt and its reply differed (RTX 3090, ISTA IQ3_XXS, 5-turn chat: 8 of 8 follow-ups). Prefill
// chunks restart at every message start instead, so a prompt's chunks are a property of its prefix: the same for a cold
// read and for one resumed at a message start. The state is kept at the prompt's last message start (its generation
// prompt), which the next turn shares whether or not the client sends the reply's reasoning back. Message starts before
// kTurnMin do not split: short chats keep their single pass (and keep no state).
constexpr int kTurnMin = 1024;
// positions p >= kTurnMin of the message-start token, ascending (none when the token is unknown)
template <class P> inline std::vector<int> turn_starts(const P & prompt, uint32_t im_start) {
    std::vector<int> out;
    if (im_start == ~0u) return out;
    for (size_t p = kTurnMin; p < prompt.size(); ++p) if (uint32_t(prompt[p]) == im_start) out.push_back(int(p));
    return out;
}
// a chat prompt: it holds the message-start token anywhere
template <class P> inline bool turn_prompt(const P & prompt, uint32_t im_start) {
    if (im_start == ~0u) return false;
    for (const auto t : prompt) if (uint32_t(t) == im_start) return true;
    return false;
}
// the end of the chunk that begins at t: the grid of `chunk` restarts at each message start
inline int turn_chunk_end(const std::vector<int> & starts, int t, int prompt, int chunk) {
    const auto next = std::upper_bound(starts.begin(), starts.end(), t);
    const int seg = next == starts.begin() ? 0 : *(next - 1);
    int64_t end = int64_t(seg) + int64_t((t - seg) / chunk + 1) * chunk;
    if (next != starts.end()) end = std::min<int64_t>(end, *next);
    return int(std::min<int64_t>(end, prompt));
}
// where a turn prompt keeps its state: its last message start, when past `from` (the position the prefill resumed at)
inline int turn_kept_at(const std::vector<int> & starts, int from) { return !starts.empty() && starts.back() > from ? starts.back() : 0; }
// Short turn chunks (a follow-up message, a short answer, the generation prompt: under kTurnShort tokens) are read as
// decode steps of kTurnStep rows from the chunk's start, in a cold read and in a resumed turn alike; longer ones run
// layer-major. A follow-up then needs no prefill plan: no bank is lent, nothing streams (RTX 3090, ISTA IQ3_XXS, 30K chat:
// 24-token follow-ups 2.5 s layer-major). kTurnShort is the layer-major floor (kLayerMajorChunkMin); kTurnStep is the
// decode-size block a reused part already used (reused_read_rows: one step of every row did not fit at 128K).
constexpr int kTurnShort = 256, kTurnStep = 8, kTurnFastStep = 64;
// A short chunk runs as decode steps, which build the lent layers' banks until the device is
// full: while banks are lent and the MTP bank is still cleared for the prompt, it comes back before that chunk (16 GB
// V100, --prompt-cache on, 7.6K prompt in 2048 chunks + a 5-token tail: the tail's banks took 10.5 GB, MTP upload OOM).
// The prompt's first chunk too: a chat's next message starts with the few tokens that end the kept one (RTX 3090, 21K
// prompt with 2.9K kept: 8 tokens rebuilt 18 banks, 6 MiB were left for the MTP bank).
inline bool restore_mtp_before_step_chunk(int rows, bool banks_lent, bool mtp_cleared) {
    return rows < kTurnShort && banks_lent && mtp_cleared;
}
// The second state a turn prompt keeps: the last chunk-grid boundary inside the message that holds position upto - 1
// (upto: the kept message start, or the prompt's end), past `from`. A longer version of that message (more text pasted
// into the same message, a document sent again with more of it) resumes there and reads the chunks a cold read reads,
// since the grid counts from the message's own start. 0 when the message has no inner boundary.
inline int turn_grid_kept_at(const std::vector<int> & starts, int from, int upto, int grid) {
    if (grid <= 0 || upto <= 1) return 0;
    const auto next = std::upper_bound(starts.begin(), starts.end(), upto - 1);
    const int seg = next == starts.begin() ? 0 : *(next - 1);
    const int g = seg + (upto - 1 - seg) / grid * grid;
    return g > seg && g > from ? g : 0;
}
// The grid state a turn prompt's read leaves kept: the one above past `from`, or else `from` itself when the read resumed
// exactly at that last grid boundary (the restored state is that boundary's, and the K/V below it is unchanged). #241 r4:
// a growing single message (14.7K, 29.8K, 45.2K, 60.6K, 91.4K tokens, grid 24576) resumed at 24576 for 45.2K kept nothing,
// so 60.6K read afresh and every other turn re-prefilled in full.
inline int turn_grid_keep(const std::vector<int> & starts, int from, int upto, int grid) {
    if (const int g = turn_grid_kept_at(starts, from, upto, grid)) return g;
    return from > 0 && turn_grid_kept_at(starts, from - 1, upto, grid) == from ? from : 0;
}
// The third state a turn prompt keeps: the last selection-block boundary inside that message, when it falls inside a grid
// chunk (it is taken there while the chunk's layers run, prefill_layer state_cut). The bits do not depend on where a chunk
// boundary sits as long as every boundary is a multiple of the block from the message start (2x RTX 3090, ISTA IQ3_S: 8K and
// 10K grids read 32K and 64K alike, a 12032 grid did not), so a longer message resumes there and still reads as cold.
// 0 when that boundary is the grid's own (turn_grid_kept_at keeps it) or not past `from`.
inline int turn_block_kept_at(const std::vector<int> & starts, int from, int upto, int grid, int block) {
    if (grid <= 0 || block <= 0 || grid % block || upto <= 1) return 0;
    const auto next = std::upper_bound(starts.begin(), starts.end(), upto - 1);
    const int seg = next == starts.begin() ? 0 : *(next - 1);
    const int g = seg + (upto - 1 - seg) / block * block;
    return g > seg && g > from && (g - seg) % grid ? g : 0;
}
// --split layer, one sequence: the turn-chunk grid. A constant of the server like the plan's grid (a turn's chunks must
// not depend on its length), sized for the two-rank pipeline: the chunk split_prefill_chunk picks at 32K. 2x RTX 3090,
// ISTA IQ3_S, 32K: first token 8.4 s in 8K chunks, 8.9 s in the 16K plan grid.
constexpr int kSplitTurnGrid = 8192;
// the end of the piece of a turn prompt that begins at t (a whole chunk, or a kTurnStep step of a short chunk)
inline int turn_piece_end(const std::vector<int> & starts, int t, int prompt, int chunk) {
    const int e = turn_chunk_end(starts, t, prompt, chunk);
    const auto next = std::upper_bound(starts.begin(), starts.end(), t);
    const int seg = next == starts.begin() ? 0 : *(next - 1), cs = seg + (t - seg) / chunk * chunk;  // the chunk's start
    return e - cs < kTurnShort ? std::min(e, cs + ((t - cs) / kTurnStep + 1) * kTurnStep) : e;
}
// the effective grid size for turn_piece_end: when `grid` is known and every grid chunk from `from` to `prompt` already
// fits in `ch`, keep `grid` so a smaller planned `ch` does not shift the grid and split a single chunk into two (#271).
inline int turn_piece_chunk(const std::vector<int> & starts, int from, int prompt, int grid, int ch) {
    if (grid <= 0) return ch;
    if (ch >= grid) return grid;
    for (int b = from, e; b < prompt; b = e) {
        e = turn_chunk_end(starts, b, prompt, grid);
        if (e - b > ch) return ch;
    }
    return grid;
}
// --turn-chunks fast: the piece of a turn prompt that begins at t is the plain chunk grid from where the read starts, cut at
// the kept message start (the next turn resumes there). A read of under kTurnShort tokens in all (a follow-up message) runs as
// kTurnStep-row decode steps, as in exact mode; a shorter piece of a longer read (the part before the kept start) in one.
// Restarting the chunks at every message start (exact) makes a chat of many short messages many short chunks: each one
// re-reads the layers' weights and streams the lent experts again (RTX 3090, 33K tokens in 200 messages: 61 s exact, 6.8 s
// fast; one 35K message: 7.0 s). Fast reads a resumed turn in other chunks than a cold read of the same prompt, so the
// two can differ in their last bits (and the reply after them); the kept states and their reuse are the same.
inline int turn_fast_piece_end(int from, int t, int prompt, int chunk, int kept) {
    int e = std::min(prompt, t + chunk);
    if (kept > t && kept < e) e = kept;
    return prompt - from < kTurnShort ? std::min(e, t + kTurnFastStep) : e;
}
// --turn-chunks fast: does [from, prompt) hold a layer-major piece (kTurnShort tokens or more before or after the kept start)
inline bool turn_fast_has_long(int from, int prompt, int kept) {
    const int before = kept > from ? kept - from : 0, after = prompt - std::max(kept, from);
    return before >= kTurnShort || after >= kTurnShort;
}
// does [from, prompt) (from: a message start or 0) hold a layer-major chunk: a message part of kTurnShort tokens or more
inline bool turn_has_long(const std::vector<int> & starts, int from, int prompt) {
    int b = from;
    for (const int s : starts) if (s > from && s < prompt) { if (s - b >= kTurnShort) return true; b = s; }
    return prompt - b >= kTurnShort;
}
// the chunk a turn prompt's new part plans with: under 2048 tokens its own length (256-token steps), so a follow-up
// message borrows no bank for a 2K chunk's buffers; the chunks themselves still follow turn_chunk_end
inline int turn_min_chunk(int new_tokens) { return new_tokens < 2048 ? std::max(256, (new_tokens + 255) / 256 * 256) : 2048; }
// the smallest chunk prefill_choice may step down to: never above the chunk it starts from (it refuses a start below its
// floor: with --prefill-chunk 1024 a chat prompt of 2048+ new tokens started at 1024 with a 2048 floor and failed every
// time, "no tokens or no chunk"). A smaller configured chunk is kept, as for plain prompts and the turn grid.
inline int prefill_min_chunk(int chunk, int new_tokens, bool turn) {
    return turn ? std::min(turn_min_chunk(new_tokens), chunk) : std::min(2048, chunk);
}

// message-start splits strictly past `from` (counts unread message boundaries for the --turn-chunks fast hint)
inline size_t turn_unread_splits(const std::vector<int> & starts, int from) {
    return size_t(starts.end() - std::upper_bound(starts.begin(), starts.end(), from));
}
// Upper position bound for layer-outer chunks: stop at gsnap when it sits strictly past `from` (and before `snap`),
// so step_outer() never advances recurrent/conv/PLE state across gsnap before take_kept() snapshots it.
inline int layer_outer_limit(int snap, int gsnap, int from) {
    return (gsnap > from && (snap <= 0 || gsnap < snap)) ? gsnap : snap;
}
// Layer-outer prefill (every layer over a group of chunks, so a layer's streamed experts are uploaded once per group):
// how many leading chunks [b, e) run that way. Every chunk up to the limit boundary (snap or gsnap; the snapshot is
// taken once they are done; the tail after it runs as before), each of kTurnShort+ tokens (shorter chunks are not
// layer-major); 0 unless at least two (one chunk is layer-major already).
inline int layer_outer_chunks(const std::vector<std::pair<int, int>> & spans, int snap) {
    int n = 0;
    for (const auto & [b, e] : spans) {
        if (e - b < kTurnShort || (snap > 0 && e > snap)) break;
        ++n;
    }
    return n >= 2 ? n : 0;
}
// Expert stream passes over all spans: ceil(outer / group) layer-outer group passes plus one pass per remaining
// layer-major span (>= kTurnShort). Replaces (n + g - 1) / g + plan.chunks - n, which underflowed size_t whenever
// --turn-chunks exact split a prompt into more message spans than plan.chunks.
inline size_t layer_outer_stream_passes(const std::vector<std::pair<int, int>> & spans, int outer, int group) {
    const int n = std::clamp(outer, 0, int(spans.size()));
    const int g = std::max(1, group);
    size_t passes = n > 0 ? size_t((n + g - 1) / g) : 0;
    for (size_t i = size_t(n); i < spans.size(); ++i)
        if (spans[i].second - spans[i].first >= kTurnShort) ++passes;
    return passes;
}
// Longest single span [b, e) across the whole prompt (both layer-outer and trailing chunks).
inline int layer_outer_max_span(const std::vector<std::pair<int, int>> & spans) {
    int mx = 0;
    for (const auto & [b, e] : spans) mx = std::max(mx, e - b);
    return mx;
}
// Largest token total of any consecutive group [g0, min(n, g0 + group)) in [0, n), checking every group step_outer runs.
inline size_t layer_outer_group_tokens(const std::vector<std::pair<int, int>> & spans, int n, int group) {
    const int m = std::clamp(n, 0, int(spans.size()));
    const int g = std::max(1, group);
    size_t worst = 0;
    for (int g0 = 0; g0 < m; g0 += g) {
        const int g1 = std::min(m, g0 + g);
        size_t sum = 0;
        for (int i = g0; i < g1; ++i) sum += size_t(std::max(0, spans[size_t(i)].second - spans[size_t(i)].first));
        worst = std::max(worst, sum);
    }
    return worst;
}

}  // namespace tqllm::flashnext
