// X3 (PAW-27B mul1 trellis) weight format. A Mat points at one or more uploaded row-group records
// (the engine row-concatenates fused matrices, e.g. ffn_gate + ffn_up, into one buffer of several
// X3Records) plus a heap X3Desc listing the parts; every kernel choice is made by the codec table
// (kernels/formats/x3/dispatch.cu). The codec entry points run in f32 (matching llama-paw), so
// matvec casts x -> f32 and C -> bf16 around them.
#include "weight_format.hpp"
#include "device_caps.hpp"

#include "gguf.hpp"
#include "x3_codecs.hpp"
#include "x3_record.hpp"
#include "int8_gemm.cuh"
#include "quant_kernels.cuh"
#include "x3.cuh"
#include "window.hpp"
#include "pmoe_mix_policy.hpp"

static_assert(tqllm::x3::XW_DMAP_COLS == tqllm_cuda::kDedupCols &&
              tqllm::x3::XW_DMAP_STRIDE == tqllm_cuda::kDedupStride,
              "x3 dmap geometry must match tqllm_cuda dedup map layout");

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace tqllm {
namespace {

// One row group: its own trellis + suh + svh inside the shared uploaded blob.
struct X3Part {
    const x3::X3Codec* codec;
    const uint16_t* trellis;
    const half* suh;
    const half* svh;
    int rows, cols;
};

struct X3Desc {
    std::vector<X3Part> parts;
    int rows, cols;
    float* sc = nullptr;  // load-time int8 row scales [stored()], amax/127 (1 for a zero row); lives with the descriptor
    // A single record may store its rows rounded up to the 128-row tile (a 202,048-row head as 202,112): the kernels write whole
    // tiles, so its outputs go through pad [max_matvec_cols()][stored()] and tail [128][cols], and only `rows` reach the caller.
    float* pad = nullptr;
    half* tail = nullptr;
    int stored() const { return parts.size() == 1 ? parts[0].rows : rows; }
    bool padded() const { return stored() != rows; }
    // routed-expert bank (every part the same rows): one XwExpert per part on the device, the bank's codecs by slot
    x3::XwExpert* bank = nullptr;
    std::vector<const x3::X3Codec*> codecs;
    std::vector<int> expert_codec;  // expert (part) -> its codec slot, the host copy of XwExpert::codec (gate / up pairing)
};

struct Scratch {
    std::mutex mtx;
    float* a = nullptr;   size_t a_cap = 0;
    float* c = nullptr;   size_t c_cap = 0;
    half*  had = nullptr; size_t had_cap = 0;
    int*   locks = nullptr; size_t locks_cap = 0;
    void*  win = nullptr;   size_t win_cap = 0;   // window GEMV scratch (A + partial sums), sized at load
    bool   win_captured = false;                  // any captured graph holds the current sc.win pointer by value
    std::vector<void*> retired_win;               // old sc.win allocations kept alive if grown after graph capture
    half*  moe_a = nullptr; size_t moe_a_cap = 0; bool moe_a_captured = false;
    float* moe_p = nullptr; size_t moe_p_cap = 0; bool moe_p_captured = false;
    x3::XwMoeList* moe_l = nullptr; size_t moe_l_cap = 0; bool moe_l_captured = false;
    x3::XwPmoeList* moe_pl = nullptr; size_t moe_pl_cap = 0;  // prompt path: 16-part batched (expert, pass) lists and
    std::vector<x3::XwPmoeList> pm_lists;
    std::vector<int> pm_list_codec;
    std::array<std::vector<int>, 3> pm_open;  // 0: narrow (16), 1: wide (64), 2: wide128 (128)
    struct PromptTail { int e, t0, rem, ci; };
    std::vector<PromptTail> pm_tails;
    std::vector<int> pm_tail_cnt, pm_w64_cnt;
    static constexpr unsigned kMoePlRing = 16;
    struct PromptSlot {
        x3::XwPmoeList* h = nullptr;
        size_t cap = 0;
        cudaEvent_t ev = nullptr;
        bool pending = false;
    };
    PromptSlot moe_pl_ring[kMoePlRing] = {};
    unsigned moe_pl_seq = 0;
    half*  pm_a = nullptr; size_t pm_a_cap = 0;                // their own A / partial sums (decode graphs hold moe_a / moe_p)
    float* pm_p = nullptr; size_t pm_p_cap = 0;
    int*   moe_ai = nullptr; size_t moe_ai_cap = 0; bool moe_ai_captured = false;  // packed aidx + xaidx (2 * XW_MOE_MAX_PARTS ints)
    std::vector<void*> retired_moe;               // old sc.moe_* allocations kept alive if grown after graph capture
    half*  gw = nullptr; size_t gw_cap = 0;   // prompt path: one expert in FP16, its gathered inputs, FP32 outputs
    half*  gx = nullptr; size_t gx_cap = 0;
    float* gy = nullptr; size_t gy_cap = 0;
    cublasHandle_t blas = nullptr;
    int*   fault = nullptr;   // pinned: a kernel met a padded slot without a valid record (XwBank::fault, slot + 1)
    // The scratch is one set for the process; its mutex orders the host side only. A call on another stream than the
    // previous one waits for the previous call's GPU work, so two streams never use it at once. done is recorded after
    // every call outside stream capture (while its stream is alive); inside a capture nothing is added to the graph, so
    // one stream with CUDA graphs (every engine path today) costs nothing at replay.
    cudaEvent_t done = nullptr;
    cudaStream_t last = nullptr;
    bool used = false, last_captured = false;
};

// Scope of one call's use of the scratch on stream s (after the mutex). Pass defer_commit = true when fallible
// precondition checks run before the first kernel launch, then call commit() before launching.
struct ScratchStream {
    Scratch& sc;
    cudaStream_t s;
    bool captured = false;
    bool active = true;
    ScratchStream(Scratch& scratch, cudaStream_t stream, bool defer_commit = false)
        : sc(scratch), s(stream), active(!defer_commit) {
        cudaStreamCaptureStatus c = cudaStreamCaptureStatusNone;
        const cudaError_t err = cudaStreamIsCapturing(s, &c);
        if (err != cudaSuccess || c == cudaStreamCaptureStatusInvalidated)
            throw std::runtime_error("x3: invalid CUDA stream capture state");
        captured = (c == cudaStreamCaptureStatusActive);
        if (!sc.done && cudaEventCreateWithFlags(&sc.done, cudaEventDisableTiming) != cudaSuccess)
            throw std::runtime_error("x3: scratch event creation failed");
        if (!sc.used || s == sc.last) return;
        if (!sc.last_captured) {  // the previous call recorded done on its stream
            if (cudaStreamWaitEvent(s, sc.done, captured ? cudaEventWaitExternal : 0) != cudaSuccess)
                throw std::runtime_error("x3: scratch stream order failed");
        } else if (!captured) {   // the previous use was a captured graph (no event): wait for the device once
            if (cudaDeviceSynchronize() != cudaSuccess) throw std::runtime_error("x3: scratch stream order failed");
        } else {
            throw std::runtime_error("x3: the shared scratch was captured into a CUDA graph on another stream; capture x3 "
                                     "calls on one stream");
        }
    }
    void commit() noexcept { active = true; }
    ~ScratchStream() {
        if (!active) return;
        bool last_cap = captured;
        if (!captured && cudaEventRecord(sc.done, s) != cudaSuccess) {
            (void) cudaGetLastError();
            last_cap = true;
        }
        sc.used = true; sc.last = s; sc.last_captured = last_cap;
    }
};

constexpr int kMaxX3Devices = 16;

int current_device() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxX3Devices)
        throw std::runtime_error("x3: invalid or unsupported CUDA device");
    return dev;
}

Scratch& scratch() {
    static Scratch table[kMaxX3Devices];
    return table[current_device()];
}

void* grow(void** p, size_t& cap, size_t need) {
    if (need <= cap) return *p;
    if (*p) { cudaFree(*p); *p = nullptr; cap = 0; }
    void* np = nullptr;
    const cudaError_t err = cudaMalloc(&np, need);
    if (err != cudaSuccess) {
        size_t free_b = 0, tot = 0;
        cudaMemGetInfo(&free_b, &tot);
        throw std::runtime_error("x3: scratch allocation failed (" + std::to_string(need) + " bytes, free " +
                                 std::to_string(free_b) + "): " + std::string(cudaGetErrorString(err)));
    }
    *p = np; cap = need;
    return np;
}

bool stream_capturing_or_invalid(cudaStream_t s) {
    cudaStreamCaptureStatus c = cudaStreamCaptureStatusNone;
    const cudaError_t err = cudaStreamIsCapturing(s, &c);
    return err != cudaSuccess || c != cudaStreamCaptureStatusNone;
}

void ensure_scratch_done(Scratch& sc) {
    if (!sc.done && cudaEventCreateWithFlags(&sc.done, cudaEventDisableTiming) != cudaSuccess)
        throw std::runtime_error("x3: scratch event creation failed");
}

void* grow_retire(void** p, size_t& cap, bool& cap_ref, size_t need, std::vector<void*>& retired) {
    if (need <= cap) return *p;
    void* np = nullptr;
    const cudaError_t err = cudaMalloc(&np, need);
    if (err != cudaSuccess) {
        size_t free_b = 0, tot = 0;
        cudaMemGetInfo(&free_b, &tot);
        throw std::runtime_error("x3: scratch allocation failed (" + std::to_string(need) + " bytes, free " +
                                 std::to_string(free_b) + "): " + std::string(cudaGetErrorString(err)));
    }
    if (*p) {
        // Captured graphs embed the previous scratch address by value; retire instead of freeing.
        if (cap_ref) retired.push_back(*p);
        else cudaFree(*p);
    }
    *p = np; cap = need; cap_ref = false;
    return np;
}

void* grow_win(Scratch& sc, size_t need) {
    return grow_retire(&sc.win, sc.win_cap, sc.win_captured, need, sc.retired_win);
}

void* acquire_win_scratch(Scratch& sc, size_t need, bool captured) {
    if (need <= sc.win_cap) {
        if (captured) sc.win_captured = true;
        return sc.win;
    }
    if (captured)
        throw std::runtime_error("x3: window scratch not warmed before CUDA graph capture");
    return grow_win(sc, need);
}

int num_sms() {
    const int sm = tqllm::device_caps(current_device()).sm_count;
    return sm > 0 ? sm : 1;
}

// Decode a uniform single-expert slot payload (stripped of X3Record: trellis + suh + svh).
// For 128-multiple (rows, cols) and any mul1 codec, tb/sb/vb are all 256-byte multiples, so body_bytes
// uniquely identifies `words` and the codec while never colliding with sizeof(X3Record) + body_bytes (% 256 == 20).
bool decode_uniform_slot(int rows, int cols, size_t body_bytes,
                         const x3::X3Codec*& codec, size_t& tb, size_t& sb) {
    if (rows <= 0 || cols <= 0 || (rows % 128) != 0 || (cols % 128) != 0 || body_bytes > UINT32_MAX) return false;
    sb = size_t(cols) * 2;
    const size_t vb = size_t(rows) * 2;
    if (body_bytes <= sb + vb) return false;
    tb = body_bytes - sb - vb;
    const size_t unit = size_t(rows / 16) * size_t(cols / 16) * 2;
    if (!unit || (tb % unit) != 0) return false;
    const size_t words = tb / unit;
    if (!words || words > size_t(INT_MAX)) return false;
    codec = x3_codec_lookup(X3_CODEC_MUL1, int(words));
    return codec != nullptr && codec->moe != nullptr;
}

bool parse_uniform_record(const char* raw, size_t raw_bytes, int rows, int cols,
                          const x3::X3Codec*& codec, size_t& body_bytes) {
    if (!raw || raw_bytes <= sizeof(X3Record)) return false;
    X3Record rec{};
    std::memcpy(&rec, raw, sizeof(rec));
    if (!x3_record_valid(rec) || int(rec.rows) != rows || int(rec.cols) != cols ||
        rec.codec != X3_CODEC_MUL1 || rec.flags != 0 || rec.words > size_t(INT_MAX))
        return false;
    size_t tb = 0, sb = 0;
    body_bytes = raw_bytes - sizeof(X3Record);
    return decode_uniform_slot(rows, cols, body_bytes, codec, tb, sb) && codec->words == int(rec.words);
}

void require_or_grow_moe_scratch(Scratch& sc, int rows, int cols, size_t ncodec, bool captured) {
    // Packed columns across all parts fit within XW_MOE_MAX_PARTS * XW_DMAP_COLS (128 * 8 = 1024):
    //   - expert_matvec / expert_matvec2 (ids): sum(nv) <= XW_MOE_MAX_PARTS (128)
    //   - expert_matvec_dedup (dmap, <= 128 groups): sum(nv) <= 128 * 8 = 1024
    //   - expert_matvec_dedup2 (dmap, <= 64 groups x 2): sum(2 * nv) <= 64 * 16 = 1024
    const size_t slots = x3::XW_MOE_MAX_PARTS, cols_n = slots * size_t(x3::XW_DMAP_COLS);
    const size_t need_a = cols_n * size_t(cols) * sizeof(half);
    const size_t need_p = cols_n * size_t(x3::xw_moe_kparts(cols)) * size_t(rows) * sizeof(float);
    const size_t need_l = ncodec * sizeof(x3::XwMoeList);
    const size_t need_ai = 2u * slots * sizeof(int);
    if (need_a <= sc.moe_a_cap && need_p <= sc.moe_p_cap && need_l <= sc.moe_l_cap && need_ai <= sc.moe_ai_cap) {
        if (captured)
            sc.moe_a_captured = sc.moe_p_captured = sc.moe_l_captured = sc.moe_ai_captured = true;
        return;
    }
    if (captured)
        throw std::runtime_error("x3: MoE scratch not warmed before CUDA graph capture");
    grow_retire(reinterpret_cast<void**>(&sc.moe_a), sc.moe_a_cap, sc.moe_a_captured, need_a, sc.retired_moe);
    grow_retire(reinterpret_cast<void**>(&sc.moe_p), sc.moe_p_cap, sc.moe_p_captured, need_p, sc.retired_moe);
    grow_retire(reinterpret_cast<void**>(&sc.moe_l), sc.moe_l_cap, sc.moe_l_captured, need_l, sc.retired_moe);
    grow_retire(reinterpret_cast<void**>(&sc.moe_ai), sc.moe_ai_cap, sc.moe_ai_captured, need_ai, sc.retired_moe);
}

void ensure_moe_scratch(Scratch& sc, int rows, int cols, size_t ncodec) {
    require_or_grow_moe_scratch(sc, rows, cols, ncodec, false);
}

// The routed-expert codec of a trellis width, or null.
const x3::X3Codec* moe_codec(uint32_t words) {
    const x3::X3Codec* c = x3_codec_lookup(X3_CODEC_MUL1, int(words));
    return c && c->moe ? c : nullptr;
}

constexpr size_t kMaxSlotCodecs = 12;
// The codecs a padded slot of `bytes` may hold, narrowest first: every width up to the slot's own that has a kernel.
size_t padded_slot_codecs(int rows, int cols, size_t bytes, std::array<const x3::X3Codec*, kMaxSlotCodecs>& out) {
    size_t n = 0;
    for (uint32_t w = 16; w <= x3_padded_slot_words(rows, cols, bytes); w += 8)
        if (const x3::X3Codec* c = moe_codec(w)) out[n++] = c;
    return n;
}

struct ResolvedBank {
    x3::XwBank bank{};
    const x3::X3Codec* const* desc_codecs = nullptr;   // a descriptor bank's list
    std::array<const x3::X3Codec*, kMaxSlotCodecs> slot_codecs{};  // a strided bank's
    size_t ncodecs = 0;
    const x3::X3Codec* codec_at(size_t i) const { return desc_codecs ? desc_codecs[i] : slot_codecs[i]; }
};

bool resolve_expert_bank(const Mat& m, int rows, ResolvedBank& out) {
    out = {};
    if (m.aux) {
        const auto* d = static_cast<const X3Desc*>(m.aux);
        if (!d->bank || rows != d->parts.front().rows) return false;
        out.bank.table = d->bank;
        out.desc_codecs = d->codecs.data();
        out.ncodecs = d->codecs.size();
        return true;
    }
    if (!m.p || !m.layout || rows <= 0 || (m.rows % rows) != 0) return false;
    if (!m.meta != !m.slot_offsets) return false;  // slots of their own size: the device and the host table come together
    out.bank.base = static_cast<const char*>(m.p);
    out.bank.stride = m.layout;
    size_t tb = 0, sb = 0;
    if (decode_uniform_slot(rows, m.cols, m.layout, out.slot_codecs[0], tb, sb)) {
        out.bank.suh = tb;
        out.bank.svh = tb + sb;
        out.ncodecs = 1;
        return true;
    }
    out.ncodecs = padded_slot_codecs(rows, m.cols, m.layout, out.slot_codecs);
    if (!out.ncodecs) return false;
    out.bank.padded = true;
    out.bank.at = static_cast<const uint64_t*>(m.meta);
    out.bank.slots = m.rows / rows;
    out.bank.suh = x3_slot_suh_offset();
    out.bank.svh = x3_slot_svh_offset(m.cols);
    out.bank.trellis = x3_slot_trellis_offset(rows, m.cols);
    std::fill(std::begin(out.bank.codec_of), std::end(out.bank.codec_of), x3::XwBank::XW_NO_CODEC);
    for (size_t c = 0; c < out.ncodecs; ++c) out.bank.codec_of[out.slot_codecs[c]->words / 8] = uint8_t(c);
    return true;
}

void check_slot_fault(Scratch& sc) {
    if (!sc.fault) return;
    const int slot = *const_cast<volatile int*>(sc.fault) - 1;
    if (slot < 0) return;
    *sc.fault = 0;
    throw std::runtime_error("x3: expert slot " + std::to_string(slot) + " of a mixed-width bank does not hold the trellis "
                             "width it was used with (engine bug: the output of that step is not valid)");
}

int* fault_word(Scratch& sc) {
    if (!sc.fault) {
        if (cudaMallocHost(reinterpret_cast<void**>(&sc.fault), sizeof(int)) != cudaSuccess)
            throw std::runtime_error("x3: pinned fault word allocation failed");
        *sc.fault = 0;
    }
    return sc.fault;
}

// A padded bank reports through the scratch's fault word; a fault an earlier launch raised is thrown here. Not inside a
// graph capture, whose caller falls back to eager launches on any error: there the word stays set for the next check.
void attach_fault(ResolvedBank& rb, Scratch& sc, bool captured) {
    if (!rb.bank.padded) return;
    if (captured) {
        if (!sc.fault)
            throw std::runtime_error("x3: padded bank fault word not warmed before CUDA graph capture");
        rb.bank.fault = sc.fault;
        return;
    }
    check_slot_fault(sc);
    rb.bank.fault = fault_word(sc);
}

bool banks_share_codecs(const ResolvedBank& a, const ResolvedBank& b) {
    if (a.ncodecs != b.ncodecs || a.ncodecs == 0) return false;
    for (size_t c = 0; c < a.ncodecs; ++c)
        if (a.codec_at(c) != b.codec_at(c)) return false;
    return true;
}

// Validate per-codec opt-in dynamic SMEM (> 48 KB) before mutating Scratch capture state or launching kernels.
void preflight_moe(const ResolvedBank& rb, int parts, int n, int cols, int kp, cudaStream_t s) {
    for (size_t c = 0; c < rb.ncodecs; ++c) {
        const x3::X3Codec* codec = rb.codec_at(c);
        if (codec && codec->moe_preflight) codec->moe_preflight(parts, n, cols, kp, s);
    }
}

// Codec slot of every expert slot with work (count[e] > 0) of a padded bank, read from the slots on the device: waits
// for the stream. Used when the caller did not say what the slots hold.
void read_slot_codecs(const Mat& m, const ResolvedBank& rb, int experts, const int* count, std::vector<int>& out, cudaStream_t s) {
    std::vector<X3Record> rec(static_cast<size_t>(experts));
    bool copied = true;
    if (m.slot_offsets) {
        for (int e = 0; e < experts && copied; ++e)
            copied = !count[e] || cudaMemcpyAsync(&rec[size_t(e)], rb.bank.base + m.slot_offsets[e], sizeof(X3Record),
                                                  cudaMemcpyDeviceToHost, s) == cudaSuccess;
    } else {
        copied = cudaMemcpy2DAsync(rec.data(), sizeof(X3Record), m.p, m.layout, sizeof(X3Record), size_t(experts),
                                   cudaMemcpyDeviceToHost, s) == cudaSuccess;
    }
    if (cudaStreamSynchronize(s) != cudaSuccess || !copied)
        throw std::runtime_error("x3: reading the slot records failed");
    out.assign(size_t(experts), 0);
    for (int e = 0; e < experts; ++e) {
        if (!count[e]) continue;
        out[size_t(e)] = rb.bank.padded_codec(rec[size_t(e)]);
        if (out[size_t(e)] == x3::XwBank::XW_NO_CODEC)
            throw std::runtime_error("x3: expert slot " + std::to_string(e) + " holds no valid trellis record");
    }
}

// Runs of consecutive parts with one codec, at most XW_MAX_PARTS each: one window call per run.
// f(i, j, off): parts [i, j), output row offset of part i.
template <class F>
void for_each_window_run(const X3Desc& d, F&& f) {
    size_t i = 0;
    int off = 0;
    while (i < d.parts.size()) {
        size_t j = i + 1;
        while (j < d.parts.size() && j - i < size_t(x3::XW_MAX_PARTS) && d.parts[j].codec == d.parts[i].codec) ++j;
        f(i, j, off);
        for (size_t k = i; k < j; ++k) off += d.parts[k].rows;
        i = j;
    }
}

size_t window_scratch_bytes(const X3Desc& d) {
    size_t need = 0;
    for_each_window_run(d, [&](size_t i, size_t j, int) {
        int rows[x3::XW_MAX_PARTS];
        for (size_t k = i; k < j; ++k) rows[k - i] = d.parts[k].rows;
        need = std::max(need, x3::xw_scratch_bytes(rows, int(j - i), d.cols, num_sms()));
    });
    return need;
}

void* window_scratch(Scratch& sc, const X3Desc& d, bool captured = false) {
    return acquire_win_scratch(sc, window_scratch_bytes(d), captured);
}

bool window_ok(const X3Desc& d) {
    if (!x3::x3_window_enabled()) return false;
    for (const X3Part& p : d.parts)
        if (!p.codec->window) return false;
    return true;
}

// The f32-output window GEMV (matvec_f32): the same kernel with the out stage storing the bf16 value it already
// computed as f32.
bool window_f32_ok(const X3Desc& d) {
    if (!x3::x3_window_enabled()) return false;
    for (const X3Part& p : d.parts)
        if (!p.codec->window_f32) return false;
    return true;
}

// The codec's window entry point of an output type.
inline auto xw_entry(const x3::X3Codec& c, __nv_bfloat16* y) { (void) y; return c.window; }
inline auto xw_entry(const x3::X3Codec& c, float* y) { (void) y; return c.window_f32; }

struct X3Format final : WeightFormat {
    const char* name() const override { return "x3"; }
    Basis basis() const override { return Basis::Plain; }
    // the window GEMV takes a whole tree verify (12 columns) in one pass; the x3v fallback stops at 8
    int max_matvec_cols() const override { return x3::x3_window_enabled() ? x3::XW_MAX_N : 8; }

    Mat load(const std::vector<char>& raw, int rows, int cols, const Upload& up, cudaStream_t stream) const override {
        tqllm::require_mma("X3 weights");
        if (cols % 128) throw std::runtime_error("x3: columns must be a multiple of 128");
        auto d = std::make_unique<X3Desc>();
        d->rows = rows; d->cols = cols;
        // one upload per tensor: every record's body at a 256-byte offset inside one host blob (a device allocation per
        // part rounded each of the ~22K expert parts of a MiniMax pack up, GiBs in all)
        struct Body { const x3::X3Codec* codec; size_t src, bytes, dst; uint32_t rows; };
        std::vector<Body> bodies;
        size_t pos = 0, blob = 0;
        int total = 0;
        while (pos < raw.size()) {
            if (raw.size() - pos < sizeof(X3Record)) throw std::runtime_error("x3: truncated X3Record");
            X3Record rec{};
            std::memcpy(&rec, raw.data() + pos, sizeof(rec));
            if (!x3_record_valid(rec)) throw std::runtime_error("x3: bad X3Record magic/size");
            if (int(rec.cols) != cols) throw std::runtime_error("x3: record cols disagree with the tensor");
            if (rec.rows % 128) throw std::runtime_error("x3: record rows not a multiple of 128");
            const x3::X3Codec* codec = x3_codec_lookup(rec.codec, int(rec.words));
            if (!codec) throw std::runtime_error(x3_codec_unknown(rec.codec, int(rec.words)));

            const size_t tb = size_t(rec.rows / 16) * size_t(cols / 16) * rec.words * 2;
            const size_t sb = size_t(cols) * 2, vb = size_t(rec.rows) * 2;
            if (pos + sizeof(X3Record) + tb + sb + vb > raw.size())
                throw std::runtime_error("x3: record payload overruns the buffer");
            bodies.push_back({codec, pos + sizeof(X3Record), tb + sb + vb, blob, rec.rows});
            blob += (tb + sb + vb + 255) / 256 * 256;
            total += int(rec.rows);
            pos += sizeof(X3Record) + tb + sb + vb;
        }
        std::vector<char> host(blob);
        for (const Body& b : bodies) std::memcpy(host.data() + b.dst, raw.data() + b.src, b.bytes);
        const char* dev = static_cast<const char*>(up(host.data(), host.size()));
        if (!dev) throw std::runtime_error("x3: upload failed");
        for (const Body& b : bodies) {
            const size_t tb = size_t(b.rows / 16) * size_t(cols / 16) * b.codec->words * 2, sb = size_t(cols) * 2;
            X3Part p;
            p.codec = b.codec;
            p.trellis = reinterpret_cast<const uint16_t*>(dev + b.dst);
            p.suh = reinterpret_cast<const half*>(dev + b.dst + tb);
            p.svh = reinterpret_cast<const half*>(dev + b.dst + tb + sb);
            p.rows = int(b.rows); p.cols = cols;
            d->parts.push_back(p);
        }
        const bool rounded_up = d->parts.size() == 1 && rows > 0 && total == (int64_t(rows) + 127) / 128 * 128;
        if (total != rows && !rounded_up) throw std::runtime_error("x3: records total " + std::to_string(total) + " rows, tensor has " +
                                                    std::to_string(rows));

        if (d->padded()) {
            size_t pad_cap = 0, tail_cap = 0;
            grow(reinterpret_cast<void**>(&d->pad), pad_cap, size_t(max_matvec_cols()) * d->stored() * sizeof(float));
            grow(reinterpret_cast<void**>(&d->tail), tail_cap, size_t(128) * cols * sizeof(half));
        }

        // Warm the shared scratch at load time (outside any CUDA graph capture). matvec/dequant_h
        // must never cudaMalloc: the engine captures CUDA graphs around decode, and an allocation
        // during capture fails (a raw-completions decode hit exactly that).
        {
            Scratch& sc = scratch();
            std::lock_guard<std::mutex> lock(sc.mtx);
            build_bank(*d, sc);
            constexpr size_t kMaxDenseFusedParts = 4;
            const bool dense_like = !d->bank || d->parts.size() <= kMaxDenseFusedParts;
            if (dense_like) {
                if (window_ok(*d) || window_f32_ok(*d)) window_scratch(sc, *d);
                if (!window_ok(*d) || !window_f32_ok(*d)) {  // either output can take the gemv path
                    size_t lb = 0;
                    for (const X3Part& p : d->parts) lb = std::max(lb, p.codec->ws_bytes(p.cols, p.rows));
                    const int nb = max_matvec_cols();
                    grow(reinterpret_cast<void**>(&sc.a), sc.a_cap, size_t(nb) * cols * sizeof(float));
                    grow(reinterpret_cast<void**>(&sc.had), sc.had_cap, size_t(nb) * cols * sizeof(half));
                    grow(reinterpret_cast<void**>(&sc.c), sc.c_cap, size_t(nb) * d->stored() * sizeof(float));
                    if (lb) grow(reinterpret_cast<void**>(&sc.locks), sc.locks_cap, lb);
                }
            }
        }

        // dense matrices take the int8 prefill path: their row scales at load, as before (built on the first prefill they
        // cost the first request 27 %); expert banks and a head stored with extra rows never take it and skip them
        if (!d->bank && !d->padded()) ensure_scales(*d, stream);
        Mat m;
        m.p = reinterpret_cast<const char*>(d->parts.front().trellis);  // first part's base (informational)
        m.type = GGML_X3;
        m.rows = rows;
        m.cols = cols;
        m.aux = d.release();  // the format owns the descriptor (freed with the process)
        m.fmt = this;
        return m;
    }

    // y rows of n columns ldy apart (ldy >= m.rows): lets the engine write fused outputs in place and run
    // independent small matvecs on its side stream meanwhile (qwen35 mix_mm). Window path only.
    bool has_matvec_ld() const override { return x3::x3_window_enabled(); }
    bool matvec_ld(const Mat& m, const __half* x, __nv_bfloat16* y, int n, int ldy, cudaStream_t s) const override {
        const auto* d = static_cast<const X3Desc*>(m.aux);
        if (!d || n < 1 || n > max_matvec_cols() || ldy < m.rows || !window_ok(*d)) return false;
        run_window(*d, x, y, n, ldy, s);
        return true;
    }

    // Row scales for the int8 prefill GEMM: the engine's own quantise kernel (int8_quant_rows) on each reconstructed part,
    // keeping only the scales - one source of the amax/127 rule. Dense matrices build them at load; an expert bank only
    // if dequant_i8 is ever called on it (prefill, never inside a graph capture).
    static void ensure_scales(X3Desc& d, cudaStream_t stream) {
        if (d.sc) return;
        const int rows = d.stored(), cols = d.cols;
        {
            const cudaError_t err = cudaMalloc(&d.sc, size_t(rows) * 4);
            if (err != cudaSuccess)
                throw std::runtime_error(std::string("x3: row scale allocation failed: ") + cudaGetErrorString(err));
            void* tmp_h = nullptr;
            size_t tmp_h_cap = 0;
            void* tmp_q = nullptr;
            size_t tmp_q_cap = 0;
            int off = 0;
            for (const X3Part& p : d.parts) {
                grow(&tmp_h, tmp_h_cap, size_t(p.rows) * cols * sizeof(half));
                grow(&tmp_q, tmp_q_cap, size_t(p.rows) * cols);
                p.codec->dequant_rows(static_cast<half*>(tmp_h), cols, p.trellis, p.suh, p.svh, p.rows, p.cols, stream);
                tqllm_cuda::int8_quant_rows(static_cast<const __half*>(tmp_h), p.rows, cols, cols,
                                            static_cast<int8_t*>(tmp_q), d.sc + off, stream);
                off += p.rows;
            }
            if (tmp_h) cudaFree(tmp_h);
            if (tmp_q) cudaFree(tmp_q);
        }
    }

    bool has_load_into() const override { return true; }
    bool load_into(const char* raw, size_t raw_bytes, int rows, int cols,
                   void* dst_p, size_t dst_bytes, void* /*dst_aux*/, size_t aux_bytes,
                   Mat& out) const override {
        if (!raw || !dst_p || aux_bytes != 0) return false;
        const x3::X3Codec* codec = nullptr;
        size_t body = 0;
        if (x3_padded_slot_words(rows, cols, raw_bytes)) {  // already a padded slot
            if (dst_bytes != raw_bytes || !x3_padded_slot_held(raw, raw_bytes, rows, cols)) return false;
            std::memcpy(dst_p, raw, raw_bytes);
            out = {dst_p, GGML_X3, rows, cols, nullptr, this, nullptr, uint32_t(raw_bytes)};
            return true;
        }
        if (!parse_uniform_record(raw, raw_bytes, rows, cols, codec, body) || dst_bytes != body) return false;
        std::memcpy(dst_p, raw + sizeof(X3Record), body);
        out = {dst_p, GGML_X3, rows, cols, nullptr, this, nullptr, uint32_t(body)};
        return true;
    }
    bool expert_layout_supported(uint8_t layout) const override { return moe_codec(uint32_t(layout) * 8) != nullptr; }
    size_t expert_layout_bytes(int rows, int cols, uint8_t layout) const override {
        return x3_padded_slot_bytes(rows, cols, uint32_t(layout) * 8);
    }
    bool expert_slot_layout(uint32_t type, int rows, int cols, size_t bytes, size_t& slot) const override {
        if (type != GGML_X3) return false;
        const x3::X3Codec* codec = nullptr;
        size_t tb = 0, sb = 0;
        if (decode_uniform_slot(rows, cols, bytes, codec, tb, sb) || moe_codec(x3_padded_slot_words(rows, cols, bytes))) {
            slot = bytes;
            return true;
        }
        if (bytes > sizeof(X3Record) && decode_uniform_slot(rows, cols, bytes - sizeof(X3Record), codec, tb, sb)) {
            slot = bytes - sizeof(X3Record);
            return true;
        }
        return false;
    }
    void validate_expert_slot(const char* slot, size_t bytes, int rows, int cols) const override {
        if (!slot) throw std::invalid_argument("x3: null expert slot");
        const x3::X3Codec* codec = nullptr;
        size_t tb = 0, sb = 0, body = 0;
        if (decode_uniform_slot(rows, cols, bytes, codec, tb, sb)) return;
        if (moe_codec(x3_padded_slot_held(slot, bytes, rows, cols))) return;
        if (parse_uniform_record(slot, bytes, rows, cols, codec, body)) return;
        throw std::invalid_argument("x3: invalid expert slot payload");
    }
    void check_expert_support() const override { tqllm::require_mma("X3 routed experts"); }
    void check_expert_slots() const override {
        Scratch& sc = scratch();
        std::lock_guard<std::mutex> lock(sc.mtx);
        check_slot_fault(sc);
    }
    void warm_expert_bank(int rows, int cols, size_t slot_bytes) const override {
        tqllm::require_mma("X3 routed experts");
        if (rows <= 0 || cols <= 0 || (rows % 128) != 0 || (cols % 128) != 0) return;
        Scratch& sc = scratch();
        std::lock_guard<std::mutex> lock(sc.mtx);
        if (!sc.done && cudaEventCreateWithFlags(&sc.done, cudaEventDisableTiming) != cudaSuccess)
            throw std::runtime_error("x3: scratch event creation failed");
        std::array<const x3::X3Codec*, kMaxSlotCodecs> codecs{};
        const size_t padded = padded_slot_codecs(rows, cols, slot_bytes, codecs);
        ensure_moe_scratch(sc, rows, cols, std::max<size_t>(1, padded));
        if (padded) {
            (void) fault_word(sc);
            for (size_t c = 0; c < padded; ++c)
                if (codecs[c] && codecs[c]->moe_warm) codecs[c]->moe_warm();
        } else {
            const x3::X3Codec* codec = nullptr;
            size_t tb = 0, sb = 0;
            if (decode_uniform_slot(rows, cols, slot_bytes, codec, tb, sb) && codec && codec->moe_warm)
                codec->moe_warm();
        }
        // Reserve prompt-path scratch / cuBLAS workspace before device_free_bytes() sizes expert banks.
        if (x3::x3_window_enabled() && (rows % x3::XW_PMOE_WIDE_COLS) == 0) {
            constexpr size_t kMp = 16;
            const size_t kp = size_t(x3::xw_pmoe_kparts(cols));
            grow(reinterpret_cast<void**>(&sc.pm_a), sc.pm_a_cap, kMp * x3::XW_MAX_N * size_t(cols) * sizeof(half));
            grow(reinterpret_cast<void**>(&sc.pm_p), sc.pm_p_cap, kMp * kp * x3::XW_MAX_N * size_t(rows) * sizeof(float));
        } else {
            grow(reinterpret_cast<void**>(&sc.gw), sc.gw_cap, size_t(rows) * size_t(cols) * sizeof(half));
            if (!sc.blas && cublasCreate(&sc.blas) != CUBLAS_STATUS_SUCCESS)
                throw std::runtime_error("x3: cuBLAS init failed");
        }
    }

    bool has_expert_matvec() const override { return tqllm::has_mma_m16n8(); }
    bool has_expert_dedup() const override { return tqllm::has_mma_m16n8(); }
    bool can_expert_matvec2(const Mat& a, const Mat& b, int rows) const override {
        if (!tqllm::has_mma_m16n8() || a.fmt != this || b.fmt != this) return false;
        if (a.aux && b.aux) return can_pair(*static_cast<const X3Desc*>(a.aux), *static_cast<const X3Desc*>(b.aux), rows);
        if (!a.aux && !b.aux && a.p && b.p && a.layout && a.layout == b.layout &&
            a.rows == b.rows && a.cols == b.cols && rows > 0 && (a.rows % rows) == 0 &&
            (!a.meta == !a.slot_offsets) && (!b.meta == !b.slot_offsets)) {
            const x3::X3Codec* codec = nullptr;
            size_t tb = 0, sb = 0;
            return decode_uniform_slot(rows, a.cols, a.layout, codec, tb, sb);
        }
        return false;
    }

    // y [count][rows], count = n * topk routed slots (ids [n][topk]); x [n][cols], or [count][cols] when
    // per_slot_input (the down projection reads each slot's own activation).
    void expert_matvec(const Mat& m, const __half* x, __nv_bfloat16* y, int rows, const int* ids, int n, int topk,
                       bool per_slot_input, cudaStream_t s) const override {
        if (n <= 0 || topk <= 0) return;
        tqllm::require_mma("X3 routed experts");
        if (m.fmt != this) throw std::invalid_argument("x3: expert_matvec requires an X3 matrix");
        if (topk > x3::XW_MOE_MAX_PARTS) throw std::runtime_error("x3: expert_matvec topk exceeds part limit");
        const int max_n = std::min(x3::XW_MAX_N, x3::XW_MOE_MAX_PARTS / topk);
        if (n > max_n) {
            for (int off = 0; off < n; off += max_n) {
                const int sub = std::min(max_n, n - off);
                const __half* xs = x + size_t(per_slot_input ? off * topk : off) * size_t(m.cols);
                expert_matvec(m, xs, y + size_t(off * topk) * size_t(rows), rows,
                              ids + size_t(off) * size_t(topk), sub, topk, per_slot_input, s);
            }
            return;
        }
        const int count = n * topk;
        ResolvedBank rb{};
        if (!resolve_expert_bank(m, rows, rb))
            throw std::runtime_error("x3: not a routed-expert bank");
        const int kp = x3::xw_moe_kparts(m.cols);
        Scratch& sc = scratch();
        std::lock_guard<std::mutex> lock(sc.mtx);
        ScratchStream on_stream(sc, s, /*defer_commit=*/true);
        attach_fault(rb, sc, on_stream.captured);
        preflight_moe(rb, count, n, m.cols, kp, s);
        require_or_grow_moe_scratch(sc, rows, m.cols, rb.ncodecs, on_stream.captured);
        on_stream.commit();
        if (n == 1) {  // decode: one part per routed slot
            x3::x3_moe_build(ids, count, topk, per_slot_input, rb.bank, rows, m.cols, kp, int(rb.ncodecs), x,
                             sc.moe_a, sc.moe_p, sc.moe_l, s);
        } else {
            // verify block: each distinct expert read once for its active columns (bit-identical per column to n = 1).
            x3::x3_moe_build_dedup(ids, n, topk, rb.bank, rows, m.cols, kp, int(rb.ncodecs), x, per_slot_input,
                                   sc.moe_a, sc.moe_p, sc.moe_ai, sc.moe_l, s);
        }
        for (size_t c = 0; c < rb.ncodecs; ++c)
            rb.codec_at(c)->moe(sc.moe_l + c, count, count, n, rows, m.cols, kp, y, nullptr, s);
    }

    // gate and up of one layer in ONE pass over the routing: one build and one had_in / gemv / out per codec for both
    // matrices instead of the pair twice (and the gemv sees 2x the items, which balances its tail). Bit-identical to
    // two expert_matvec calls; supports independent ya / yb output pointers.
    void expert_matvec2(const Mat& a, const Mat& b, const __half* x, __nv_bfloat16* ya, __nv_bfloat16* yb, int rows,
                        const int* ids, int n, int topk, cudaStream_t s) const override {
        if (n <= 0 || topk <= 0) return;
        tqllm::require_mma("X3 routed experts");
        if (!can_expert_matvec2(a, b, rows))
            throw std::runtime_error("x3: gate / up banks are not pairable (one pass)");
        if (n > x3::XW_MAX_N || topk > x3::XW_MOE_MAX_PARTS / 2 || 2 * n * topk > x3::XW_MOE_MAX_PARTS) {
            expert_matvec(a, x, ya, rows, ids, n, topk, false, s);
            expert_matvec(b, x, yb, rows, ids, n, topk, false, s);
            return;
        }
        ResolvedBank rba{}, rbb{};
        if (!resolve_expert_bank(a, rows, rba) || !resolve_expert_bank(b, rows, rbb))
            throw std::runtime_error("x3: gate / up banks are not pairable (one pass)");
        const int count = n * topk, kp = x3::xw_moe_kparts(a.cols);
        Scratch& sc = scratch();
        std::lock_guard<std::mutex> lock(sc.mtx);
        ScratchStream on_stream(sc, s, /*defer_commit=*/true);
        attach_fault(rba, sc, on_stream.captured);
        attach_fault(rbb, sc, on_stream.captured);
        preflight_moe(rba, 2 * count, n, a.cols, kp, s);
        require_or_grow_moe_scratch(sc, rows, a.cols, rba.ncodecs, on_stream.captured);
        on_stream.commit();
        if (n == 1) {
            x3::x3_moe_build2(ids, count, topk, rba.bank, rbb.bank, rows, a.cols, kp, int(rba.ncodecs), x,
                              sc.moe_a, sc.moe_p, sc.moe_l, s);
        } else {
            x3::x3_moe_build_dedup2(ids, n, topk, rba.bank, rbb.bank, rows, a.cols, kp, int(rba.ncodecs), x,
                                    sc.moe_a, sc.moe_p, sc.moe_ai, sc.moe_l, s);
        }
        for (size_t c = 0; c < rba.ncodecs; ++c)
            rba.codec_at(c)->moe(sc.moe_l + c, 2 * count, 2 * count, n, rows, a.cols, kp, ya, yb, s);
    }

    // Shared dmap execution for single (rbb == nullptr) and paired (rbb != nullptr) deduplicated routed-expert matvec.
    void run_dmap(ResolvedBank& rba, ResolvedBank* rbb, int cols, const __half* x, __nv_bfloat16* ya,
                  __nv_bfloat16* yb, int rows, const int* dmap, int groups, cudaStream_t s) const {
        tqllm::require_mma("X3 routed experts");
        const int kp = x3::xw_moe_kparts(cols);
        const int mult = rbb ? 2 : 1;
        const int max_g = x3::XW_MOE_MAX_PARTS / mult;
        const int max_sub = std::min(max_g, groups);
        Scratch& sc = scratch();
        std::lock_guard<std::mutex> lock(sc.mtx);
        ScratchStream on_stream(sc, s, /*defer_commit=*/true);
        attach_fault(rba, sc, on_stream.captured);
        if (rbb) attach_fault(*rbb, sc, on_stream.captured);
        preflight_moe(rba, mult * max_sub, x3::XW_DMAP_COLS, cols, kp, s);
        require_or_grow_moe_scratch(sc, rows, cols, rba.ncodecs, on_stream.captured);
        on_stream.commit();
        for (int off = 0; off < groups; off += max_g) {
            const int sub = std::min(max_g, groups - off);
            const int* dm = dmap + size_t(off) * size_t(x3::XW_DMAP_STRIDE);
            if (rbb) {
                x3::x3_dmap_build2(dm, sub, rba.bank, rbb->bank, rows, cols, kp, int(rba.ncodecs), x,
                                   sc.moe_a, sc.moe_p, sc.moe_l, s);
            } else {
                x3::x3_dmap_build(dm, sub, rba.bank, rows, cols, kp, int(rba.ncodecs), x,
                                  sc.moe_a, sc.moe_p, sc.moe_l, s);
            }
            for (size_t c = 0; c < rba.ncodecs; ++c)
                rba.codec_at(c)->moe(sc.moe_l + c, mult * sub, mult * sub * x3::XW_DMAP_COLS, x3::XW_DMAP_COLS,
                                     rows, cols, kp, ya, yb, s);
        }
    }

    // Deduplicated routed-expert matvec driven by device `dmap` [groups][XW_DMAP_STRIDE]. Bit-identical per column to
    // n = 1 expert_matvec; handles arbitrary group counts by chunking in slices of XW_MOE_MAX_PARTS.
    void expert_matvec_dedup(const Mat& m, const __half* x, __nv_bfloat16* y, int rows, const int* dmap, int groups,
                             cudaStream_t s) const override {
        if (groups <= 0) return;
        tqllm::require_mma("X3 routed experts");
        if (m.fmt != this) throw std::invalid_argument("x3: expert_matvec_dedup requires an X3 matrix");
        ResolvedBank rb{};
        if (!resolve_expert_bank(m, rows, rb))
            throw std::runtime_error("x3: not a routed-expert bank");
        run_dmap(rb, nullptr, m.cols, x, y, nullptr, rows, dmap, groups, s);
    }

    // Paired gate + up deduplicated routed-expert matvec over one `dmap`; falls back cleanly to two single dedup calls
    // if `a` and `b` do not share one codec index space. Supports arbitrary independent ya / yb output pointers.
    void expert_matvec_dedup2(const Mat& a, const Mat& b, const __half* x, __nv_bfloat16* ya, __nv_bfloat16* yb,
                              int rows, const int* dmap, int groups, cudaStream_t s) const override {
        if (groups <= 0) return;
        if (a.fmt != this || b.fmt != this) {
            if (!a.fmt || !b.fmt || !a.fmt->has_expert_dedup() || !b.fmt->has_expert_dedup())
                throw std::invalid_argument("x3: expert_matvec_dedup2 requires dedup-capable matrices");
            a.fmt->expert_matvec_dedup(a, x, ya, rows, dmap, groups, s);
            b.fmt->expert_matvec_dedup(b, x, yb, rows, dmap, groups, s);
            return;
        }
        tqllm::require_mma("X3 routed experts");
        ResolvedBank rba{}, rbb{};
        if (!resolve_expert_bank(a, rows, rba) || !resolve_expert_bank(b, rows, rbb))
            throw std::runtime_error("x3: not a routed-expert bank");
        if (a.cols == b.cols && banks_share_codecs(rba, rbb)) {
            run_dmap(rba, &rbb, a.cols, x, ya, yb, rows, dmap, groups, s);
            return;
        }
        run_dmap(rba, nullptr, a.cols, x, ya, nullptr, rows, dmap, groups, s);
        run_dmap(rbb, nullptr, b.cols, x, yb, nullptr, rows, dmap, groups, s);
    }

    // The pair needs the same shape, the same codec per expert and one codec index space. The part lists bound the
    // verify block (2 x tokens x top-k <= XW_MOE_MAX_PARTS); A / P scratch holds XW_MOE_MAX_PARTS * XW_DMAP_COLS
    // packed active columns (1024).
    static bool can_pair(const X3Desc& a, const X3Desc& b, int rows) {
        return a.bank && b.bank && a.rows == b.rows && a.cols == b.cols && a.parts.size() == b.parts.size() &&
               rows == a.parts.front().rows && a.codecs == b.codecs && a.expert_codec == b.expert_codec;
    }

    // A prompt chunk, grouped by expert (counts [experts], groups [experts][capacity] of assignments): each expert
    // with tokens is reconstructed to FP16 once (dequant_rows) and multiplied by cuBLAS for all its tokens; the
    // decode step is the trellis matvec, the prompt is GEMM-bound.
    bool has_expert_gemm() const override { return true; }
    bool has_native_expert_gemm(const Mat& m, int rows) const override {
        if (!x3::x3_window_enabled() || rows <= 0 || (rows % x3::XW_PMOE_WIDE_COLS) != 0) return false;
        ResolvedBank rb{};
        if (!resolve_expert_bank(m, rows, rb)) return false;
        for (size_t c = 0; c < rb.ncodecs; ++c)
            if (!rb.codec_at(c) || !rb.codec_at(c)->pmoe) return false;
        return rb.ncodecs > 0;
    }
    bool expert_gemm(const Mat& m, const __half* x, __nv_bfloat16* y, int rows, const int* counts, const int* groups,
                     int capacity, int experts, int topk, bool per_slot_input, cudaStream_t s) const override {
        return expert_gemm_impl(m, x, y, rows, counts, nullptr, groups, capacity, experts, topk, per_slot_input, s);
    }
    bool expert_gemm_with_host_counts(const Mat& m, const __half* x, __nv_bfloat16* y, int rows, const int* counts,
                                      const int* host_counts, const int* groups, int capacity, int experts, int topk,
                                      bool per_slot_input, cudaStream_t s) const override {
        return expert_gemm_impl(m, x, y, rows, counts, host_counts, groups, capacity, experts, topk, per_slot_input, s);
    }

private:
    bool expert_gemm_impl(const Mat& m, const __half* x, __nv_bfloat16* y, int rows, const int* counts,
                          const int* host_counts, const int* groups, int capacity, int experts, int topk,
                          bool per_slot_input, cudaStream_t s) const {
        if (experts <= 0 || rows <= 0 || (!per_slot_input && topk <= 0)) return false;
        tqllm::require_mma("X3 routed experts");
        struct BankPart {
            const x3::X3Codec* codec;
            const uint16_t* trellis;
            const half* suh;
            const half* svh;
            int codec_idx;
        };
        const auto* d = static_cast<const X3Desc*>(m.aux);
        ResolvedBank rb{};
        if (!resolve_expert_bank(m, rows, rb) || (d ? experts != int(d->parts.size()) : m.rows != experts * rows)) return false;
        const size_t ncodecs = rb.ncodecs;
        bool can_pmoe = x3::x3_window_enabled() && rows % x3::XW_PMOE_WIDE_COLS == 0;
        for (size_t c = 0; c < ncodecs; ++c) can_pmoe = can_pmoe && rb.codec_at(c)->pmoe != nullptr;
        std::vector<int> slot_codec;  // padded bank: each slot's codec, filled below
        auto part_of = [&](int e) -> BankPart {
            if (d) {
                const X3Part& p = d->parts[size_t(e)];
                return {p.codec, p.trellis, p.suh, p.svh, d->expert_codec[size_t(e)]};
            }
            const char* ep = rb.bank.base + (m.slot_offsets ? size_t(m.slot_offsets[e]) : size_t(e) * rb.bank.stride);
            const int ci = rb.bank.padded ? slot_codec[size_t(e)] : 0;
            return {rb.codec_at(size_t(ci)), reinterpret_cast<const uint16_t*>(ep + rb.bank.trellis),
                    reinterpret_cast<const half*>(ep + rb.bank.suh),
                    reinterpret_cast<const half*>(ep + rb.bank.svh), ci};
        };
        std::vector<int> cnt;
        const int* cnt_ptr = host_counts;
        if (!cnt_ptr) {
            if (!counts) throw std::invalid_argument("x3: expert_gemm requires device or host counts");
            cnt.resize(static_cast<size_t>(experts));
            if (cudaMemcpyAsync(cnt.data(), counts, cnt.size() * sizeof(int), cudaMemcpyDeviceToHost, s) != cudaSuccess ||
                cudaStreamSynchronize(s) != cudaSuccess)
                throw std::runtime_error("x3: expert counts copy failed");
            cnt_ptr = cnt.data();
        }
        const int most = *std::max_element(cnt_ptr, cnt_ptr + experts);
        if (most <= 0) return true;
        // The lists are built here, so the host must know each slot's width: from the caller (Mat::slot_layouts, checked
        // against the slots on the device below), else from the slots.
        bool layouts_known = can_pmoe && m.slot_layouts;
        if (rb.bank.padded && layouts_known) {
            slot_codec.assign(size_t(experts), 0);
            for (int e = 0; e < experts && layouts_known; ++e) {
                if (!cnt_ptr[size_t(e)]) continue;
                const int kh = m.slot_layouts[size_t(e)];
                slot_codec[size_t(e)] = kh < 16 ? rb.bank.codec_of[kh] : x3::XwBank::XW_NO_CODEC;
                layouts_known = slot_codec[size_t(e)] != x3::XwBank::XW_NO_CODEC;
            }
        }
        if (rb.bank.padded && !layouts_known) read_slot_codecs(m, rb, experts, cnt_ptr, slot_codec, s);
        Scratch& sc = scratch();
        std::lock_guard<std::mutex> lock(sc.mtx);
        ScratchStream on_stream(sc, s);
        attach_fault(rb, sc, on_stream.captured);
        // window GEMV in batched lists: one part per (expert, pass of XW_MAX_N of its assignments), up to
        // XW_MOE_MAX_PARTS parts per launch, inputs read and outputs written through the assignment ids (one launch
        // set for many experts instead of gather + three launches + scatter per expert pass); the trellis is decoded in
        // registers, nothing is written back. reconstruct + cuBLAS remains for codecs without a window kernel.
        if (can_pmoe) {
            constexpr int N = x3::XW_MAX_N;
            constexpr int WN = x3::XW_PMOE_WIDE_N;
            constexpr int WN128 = x3::XW_PMOE_WIDE128_N;
            // 16 parts per list (XW_PMOE_MAX_PARTS): at 64 the lists' partial sums (12-25 MB) evicted the weights from
            // L2 between an expert's passes (GB10 8.1K prefill 310 vs 256 tok/s).
            constexpr int MP = x3::XW_PMOE_MAX_PARTS;
            const int kp = x3::xw_pmoe_kparts(m.cols);
            half* A = static_cast<half*>(grow(reinterpret_cast<void**>(&sc.pm_a), sc.pm_a_cap, size_t(MP) * N * m.cols * sizeof(half)));
            float* P = static_cast<float*>(grow(reinterpret_cast<void**>(&sc.pm_p), sc.pm_p_cap, size_t(MP) * kp * N * rows * sizeof(float)));

            // Wide K-tiled pmoe (64 and 128 tokens/pass) for heavy prefill experts:
            // reuses sc.moe_a/sc.moe_p (outside graph capture, serialized by ScratchStream on stream `s`) only when
            // they raise the capped part limit above sc.pm_a/sc.pm_p (up to 8 parts = 1024 tokens), adding zero extra
            // VRAM. When kp == 1, wide kernels run the fused H128 epilogue directly to `y` and never touch `P`.
            static_assert(x3::XW_PMOE_COLS % x3::XW_PMOE_WIDE_COLS == 0,
                          "wide pmoe column group must divide narrow pmoe column group");
            const int dev_sms = num_sms();
            const int w64_min_tokens = x3::xw_pmoe_wide_min_tokens(m.cols, N, dev_sms);
            bool can_wide = true, can_wide128 = true;
            for (size_t c = 0; c < ncodecs; ++c) {
                can_wide = can_wide && rb.codec_at(c)->pmoe_wide != nullptr;
                can_wide128 = can_wide128 && rb.codec_at(c)->pmoe_wide128 != nullptr;
            }
            struct PassTier {
                int n, col_blk, lim;
                half* a;
                float* p;
            };
            auto plan_wide = [&](int pass_n, bool enabled) -> PassTier {
                if (!enabled) return {pass_n, x3::XW_PMOE_WIDE_COLS, 0, A, nullptr};
                const int max_wide_parts = x3::xw_pmoe_max_wide_parts(dev_sms, pass_n, WN, x3::XW_PMOE_MAX_PARTS);
                const size_t part_a_b = size_t(pass_n) * size_t(m.cols) * sizeof(half);
                const size_t part_p_b = size_t(kp) * size_t(pass_n) * size_t(rows) * sizeof(float);
                const bool need_p = (kp > 1);
                auto fit_parts = [&](const half* ap, size_t ac, const float* pp, size_t pc) -> int {
                    if (!ap || (need_p && !pp)) return 0;
                    const size_t by_a = ac / part_a_b;
                    const size_t fit = need_p ? std::min(by_a, pc / part_p_b) : by_a;
                    return int(std::min<size_t>(fit, size_t(max_wide_parts)));
                };
                const int cap_pm = fit_parts(A, sc.pm_a_cap, P, sc.pm_p_cap);
                const int cap_moe = on_stream.captured ? 0 : fit_parts(sc.moe_a, sc.moe_a_cap, sc.moe_p, sc.moe_p_cap);
                const bool use_moe = cap_moe > cap_pm;
                return {pass_n, x3::XW_PMOE_WIDE_COLS, use_moe ? cap_moe : cap_pm,
                        use_moe ? sc.moe_a : A, need_p ? (use_moe ? sc.moe_p : P) : nullptr};
            };
            const PassTier tiers[3] = {
                {N, x3::XW_PMOE_COLS, MP, A, P},
                plan_wide(WN, can_wide),
                plan_wide(WN128, can_wide128),
            };

            std::vector<uint8_t> codec_mixable(ncodecs, 0);
            bool any_mixable = false;
            if (rb.bank.padded && ncodecs > 1) {
                for (size_t c = 0; c < ncodecs; ++c) {
                    const auto* cd = rb.codec_at(c);
                    codec_mixable[c] = x3::xw_pmoe_is_mixable_mul1(cd->id, cd->words) ? 1 : 0;
                    any_mixable = any_mixable || (codec_mixable[c] != 0);
                }
            }
            const int mix_bucket = int(ncodecs);

            auto& lists = sc.pm_lists;
            auto& list_codec = sc.pm_list_codec;
            lists.clear();
            list_codec.clear();
            for (auto& ov : sc.pm_open) ov.assign(ncodecs, -1);
            sc.pm_tails.clear();
            sc.pm_tail_cnt.assign(ncodecs, 0);
            sc.pm_w64_cnt.assign(ncodecs, 0);
            auto push_part = [&](const BankPart& p, int e, int t0, int nv, int pass_kind) {
                const int ci = p.codec_idx;
                const PassTier& tier = tiers[pass_kind];
                auto& open = sc.pm_open[size_t(pass_kind)];
                if (open[size_t(ci)] < 0 || lists[size_t(open[size_t(ci)])].count == tier.lim) {
                    open[size_t(ci)] = int(lists.size());
                    lists.emplace_back();
                    x3::XwPmoeList& L = lists.back();
                    L.count = 0; L.cols = m.cols; L.n = tier.n; L.items = 0;
                    list_codec.push_back(ci);
                }
                x3::XwPmoeList& L = lists[size_t(open[size_t(ci)])];
                const int u = L.count++;
                x3::XwPart& q = L.p[u];
                q.B = reinterpret_cast<const uint32_t*>(p.trellis); q.suh = p.suh; q.svh = p.svh;
                q.rows = rows; q.kparts = kp; q.item0 = L.items; q.x = nullptr;
                q.out_off = rb.bank.padded ? p.codec->words : 0;
                q.A = tier.a + size_t(u) * size_t(tier.n) * size_t(m.cols);
                q.P = tier.p ? (tier.p + size_t(u) * size_t(kp) * size_t(tier.n) * size_t(rows)) : nullptr;
                q.gsrc = groups + size_t(e) * capacity + t0;
                q.nv = nv;
                q.sdiv = per_slot_input ? 1 : topk;
                q.aidx = nullptr; q.xaidx = nullptr;
                L.items += ((rows + tier.col_blk - 1) / tier.col_blk) * kp;
            };
            for (int e = 0; e < experts; ++e) {
                const int c = cnt_ptr[size_t(e)];
                if (!c) continue;
                const BankPart p = part_of(e);
                int t0 = 0;
                while (t0 < c) {
                    const int rem = c - t0;
                    if (tiers[2].lim > 0 && rem > WN + N) {
                        const int nv = std::min(WN128, rem);
                        push_part(p, e, t0, nv, 2);
                        t0 += nv;
                    } else if (tiers[1].lim > 0 && rem >= w64_min_tokens) {
                        const int nv = std::min(WN, rem);
                        push_part(p, e, t0, nv, 1);
                        ++sc.pm_w64_cnt[size_t(p.codec_idx)];
                        t0 += nv;
                    } else if (tiers[1].lim > 0) {
                        sc.pm_tails.push_back({e, t0, rem, p.codec_idx});
                        ++sc.pm_tail_cnt[size_t(p.codec_idx)];
                        break;
                    } else {
                        const int nv = std::min(N, rem);
                        push_part(p, e, t0, nv, 0);
                        t0 += nv;
                    }
                }
            }
            if (!sc.pm_tails.empty()) {
                const int w64_items = ((rows + x3::XW_PMOE_WIDE_COLS - 1) / x3::XW_PMOE_WIDE_COLS) * kp;
                const int sms = num_sms();
                for (const auto& tp : sc.pm_tails) {
                    const int w64_rem = sc.pm_w64_cnt[size_t(tp.ci)] % tiers[1].lim;
                    const BankPart p = part_of(tp.e);
                    if (x3::xw_pmoe_promote_narrow_tails(sc.pm_tail_cnt[size_t(tp.ci)], w64_rem,
                                                         tiers[1].lim, w64_items, sms)) {
                        push_part(p, tp.e, tp.t0, tp.rem, 1);
                    } else {
                        for (int off = 0; off < tp.rem; off += N)
                            push_part(p, tp.e, tp.t0 + off, std::min(N, tp.rem - off), 0);
                    }
                }
            }
            if (any_mixable) {
                const x3::XwPmoeTierSpec tier_specs[3] = {
                    {tiers[0].n, tiers[0].col_blk, tiers[0].lim, tiers[0].a, tiers[0].p},
                    {tiers[1].n, tiers[1].col_blk, tiers[1].lim, tiers[1].a, tiers[1].p},
                    {tiers[2].n, tiers[2].col_blk, tiers[2].lim, tiers[2].a, tiers[2].p},
                };
                x3::xw_pmoe_coalesce_mixed_lists(
                    lists, list_codec, codec_mixable, mix_bucket, tier_specs, rows, m.cols, kp,
                    +[](void* p) { return static_cast<half*>(p); },
                    +[](void* p) { return static_cast<float*>(p); });
            }
            if (lists.empty()) return true;
            const size_t list_bytes = lists.size() * sizeof(x3::XwPmoeList);
            auto* dl = static_cast<x3::XwPmoeList*>(grow(reinterpret_cast<void**>(&sc.moe_pl), sc.moe_pl_cap, list_bytes));
            bool used_pinned = false;
            // Stage into our 16-slot pinned ring so async H2D never stalls on pageable list copies.
            if (!on_stream.captured) {
                auto& ps = sc.moe_pl_ring[(sc.moe_pl_seq++) & (Scratch::kMoePlRing - 1u)];
                if (ps.pending && ps.ev) {
                    if (cudaEventSynchronize(ps.ev) != cudaSuccess)
                        throw std::runtime_error("x3: prompt expert list event sync failed");
                    ps.pending = false;
                }
                if (ps.cap < list_bytes) {
                    if (ps.h) {
                        cudaFreeHost(ps.h);
                        ps.h = nullptr;
                        ps.cap = 0;
                    }
                    void* hp = nullptr;
                    if (cudaMallocHost(&hp, list_bytes) == cudaSuccess && hp) {
                        ps.h = static_cast<x3::XwPmoeList*>(hp);
                        ps.cap = list_bytes;
                    } else {
                        (void)cudaGetLastError();
                    }
                }
                if (ps.h && ps.cap >= list_bytes) {
                    if (!ps.ev && cudaEventCreateWithFlags(&ps.ev, cudaEventDisableTiming) != cudaSuccess) {
                        (void)cudaGetLastError();
                    }
                    if (ps.ev) {
                        std::memcpy(ps.h, lists.data(), list_bytes);
                        if (cudaMemcpyAsync(dl, ps.h, list_bytes, cudaMemcpyHostToDevice, s) != cudaSuccess)
                            throw std::runtime_error("x3: prompt expert list upload failed");
                        if (cudaEventRecord(ps.ev, s) != cudaSuccess) {
                            // Ensure DMA from ps.h has completed before allowing slot reuse; if stream sync also
                            // fails, quarantine the pinned buffer rather than overwriting an in-flight source.
                            if (cudaStreamSynchronize(s) != cudaSuccess) {
                                ps.h = nullptr;
                                ps.cap = 0;
                            }
                            throw std::runtime_error("x3: prompt expert list event record failed");
                        }
                        ps.pending = true;
                        used_pinned = true;
                    }
                }
            }
            if (!used_pinned) {
                if (cudaMemcpyAsync(dl, lists.data(), list_bytes, cudaMemcpyHostToDevice, s) != cudaSuccess)
                    throw std::runtime_error("x3: prompt expert list upload failed");
            }
            if (rb.bank.padded && layouts_known) x3::x3_slot_check(dl, int(lists.size()), rb.bank, s);
            // the lists share the A / P scratch: launches in stream order, each list's outputs written before the next
            for (size_t i = 0; i < lists.size(); ++i) {
                const int ci = list_codec[i];
                if (ci == mix_bucket) {
                    const auto fn = (lists[i].n == WN128) ? &x3::x3_mul1_mix_pmoe_wide128
                                  : (lists[i].n == WN)    ? &x3::x3_mul1_mix_pmoe_wide
                                                          : &x3::x3_mul1_mix_pmoe;
                    fn(dl + i, lists[i].count, rows, m.cols, kp, x, y, s);
                } else {
                    const auto* codec = rb.codec_at(size_t(ci));
                    const auto fn = (lists[i].n == WN128) ? codec->pmoe_wide128
                                  : (lists[i].n == WN)    ? codec->pmoe_wide
                                                          : codec->pmoe;
                    fn(dl + i, lists[i].count, rows, m.cols, kp, x, y, s);
                }
            }
            return true;
        }
        half* w = nullptr;  // reconstruct path only (below)
        half* gx = static_cast<half*>(grow(reinterpret_cast<void**>(&sc.gx), sc.gx_cap, size_t(most) * m.cols * sizeof(half)));
        float* gy = static_cast<float*>(grow(reinterpret_cast<void**>(&sc.gy), sc.gy_cap, size_t(most) * rows * sizeof(float)));
        if (!sc.blas && cublasCreate(&sc.blas) != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("x3: cuBLAS init failed");
        cublasSetStream(sc.blas, s);
        const float one = 1.f, zero = 0.f;
        for (int e = 0; e < experts; ++e) {
            if (!cnt_ptr[size_t(e)]) continue;
            const BankPart p = part_of(e);
            const int* group = groups + size_t(e) * capacity;
            if (!w) w = static_cast<half*>(grow(reinterpret_cast<void**>(&sc.gw), sc.gw_cap, size_t(rows) * m.cols * sizeof(half)));
            p.codec->dequant_rows(w, m.cols, p.trellis, p.suh, p.svh, rows, m.cols, s);
            x3::x3_moe_gather(x, group, cnt_ptr[size_t(e)], topk, per_slot_input, m.cols, gx, s);
            // row-major y_e [count][rows] = x_e [count][cols] . w [rows][cols]^T
            if (cublasGemmEx(sc.blas, CUBLAS_OP_T, CUBLAS_OP_N, rows, cnt_ptr[size_t(e)], m.cols, &one, w, CUDA_R_16F, m.cols,
                             gx, CUDA_R_16F, m.cols, &zero, gy, CUDA_R_32F, rows, CUBLAS_COMPUTE_32F,
                             CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS)
                throw std::runtime_error("x3: expert GEMM failed");
            x3::x3_moe_scatter(gy, group, cnt_ptr[size_t(e)], rows, y, s);
        }
        return true;
    }

private:
    // A bank when there are several equal parts that all have a routed-expert kernel; sizes the shared MoE scratch.
    static void build_bank(X3Desc& d, Scratch& sc) {
        if (d.parts.size() < 2) return;
        std::vector<x3::XwExpert> host;
        std::vector<int> ec;
        for (const X3Part& p : d.parts) {
            if (p.rows != d.parts.front().rows || !p.codec->moe) return;
            auto it = std::find(d.codecs.begin(), d.codecs.end(), p.codec);
            if (it == d.codecs.end()) it = d.codecs.insert(d.codecs.end(), p.codec);
            ec.push_back(int(it - d.codecs.begin()));
            host.push_back({reinterpret_cast<const uint32_t*>(p.trellis), p.suh, p.svh, ec.back()});
        }
        d.expert_codec = std::move(ec);
        void* dev = nullptr;
        cudaError_t err = cudaMalloc(&dev, host.size() * sizeof(x3::XwExpert));
        if (err == cudaSuccess)
            err = cudaMemcpy(dev, host.data(), host.size() * sizeof(x3::XwExpert), cudaMemcpyHostToDevice);
        if (err == cudaSuccess) err = cudaStreamSynchronize(cudaStreamPerThread);  // landed before any stream reads the bank
        if (err != cudaSuccess) {
            if (dev) cudaFree(dev);
            throw std::runtime_error(std::string("x3: expert bank upload failed: ") + cudaGetErrorString(err));
        }
        d.bank = static_cast<x3::XwExpert*>(dev);
        // Packed routed columns across all parts fit within XW_MOE_MAX_PARTS * XW_DMAP_COLS (1024).
        ensure_scratch_done(sc);
        ensure_moe_scratch(sc, d.parts.front().rows, d.cols, d.codecs.size());
        for (const x3::X3Codec* c : d.codecs)
            if (c && c->moe_warm) c->moe_warm();
    }

    // Every part into y at its own rows, one window call per same-codec run.
    template <class Out>
    void run_window(const X3Desc& d, const __half* x, Out* y, int n, int ldy, cudaStream_t s) const {
        Scratch& sc = scratch();
        std::lock_guard<std::mutex> lock(sc.mtx);
        ScratchStream on_stream(sc, s);
        void* ws = window_scratch(sc, d, on_stream.captured);
        Out* const dst = y;
        const int ld_dst = ldy;
        if (d.padded()) y = reinterpret_cast<Out*>(d.pad), ldy = d.stored();
        for_each_window_run(d, [&](size_t i, size_t j, int off) {
            x3::XwList L;
            x3::xw_begin(L, d.cols, n);
            for (size_t k = i; k < j; ++k) {
                const X3Part& p = d.parts[k];
                x3::xw_add(L, p.trellis, p.suh, p.svh, p.rows, off, num_sms());
                off += p.rows;
            }
            x3::xw_bind_scratch(L, ws);
            xw_entry(*d.parts[i].codec, y)(L, x, y, ldy, s);
        });
        if (d.padded()) copy_rows(d, y, dst, ld_dst, n, s);
    }

    // The tensor's own rows of n padded output columns.
    template <class Out>
    static void copy_rows(const X3Desc& d, const Out* pad, Out* y, int ldy, int n, cudaStream_t s) {
        if (cudaMemcpy2DAsync(y, size_t(ldy) * sizeof(Out), pad, size_t(d.stored()) * sizeof(Out), size_t(d.rows) * sizeof(Out),
                              size_t(n), cudaMemcpyDeviceToDevice, s) != cudaSuccess)
            throw std::runtime_error("x3: padded output copy failed");
    }

    // Rows [a, b) of a part, a on a 128-row tile; b too, or the end of a padded tensor (its last tile through d.tail).
    static void dequant_part(const X3Desc& d, const X3Part& p, half* out, int a, int b, cudaStream_t s) {
        const int whole = a + (b - a) / 128 * 128;
        if (whole > a) p.codec->dequant_rows_range(out, p.cols, p.trellis, p.suh, p.svh, p.rows, p.cols, a, whole - a, s);
        if (whole == b) return;
        p.codec->dequant_rows_range(d.tail, p.cols, p.trellis, p.suh, p.svh, p.rows, p.cols, whole, 128, s);
        if (cudaMemcpyAsync(out + size_t(whole - a) * p.cols, d.tail, size_t(b - whole) * p.cols * sizeof(half),
                            cudaMemcpyDeviceToDevice, s) != cudaSuccess)
            throw std::runtime_error("x3: padded row copy failed");
    }

public:

    void matvec(const Mat& m, const __half* x, __nv_bfloat16* y, int n, cudaStream_t s) const override {
        if (n < 1 || n > max_matvec_cols()) throw std::runtime_error("x3: matvec batch out of range");
        if (matvec_ld(m, x, y, n, m.rows, s)) return;
        const auto* d = static_cast<const X3Desc*>(m.aux);
        if (!d) throw std::runtime_error("x3: missing descriptor for matvec");
        Scratch& sc = scratch();
        std::lock_guard<std::mutex> lock(sc.mtx);
        ScratchStream on_stream(sc, s);

        const size_t k = size_t(m.cols);
        float* a = static_cast<float*>(grow(reinterpret_cast<void**>(&sc.a), sc.a_cap, size_t(n) * k * sizeof(float)));
        half* had = static_cast<half*>(grow(reinterpret_cast<void**>(&sc.had), sc.had_cap, size_t(n) * k * sizeof(half)));
        x3::x3_cast_h_f32(x, a, int(size_t(n) * k), s);

        int off = 0;
        for (const X3Part& p : d->parts) {
            float* c = static_cast<float*>(grow(reinterpret_cast<void**>(&sc.c), sc.c_cap, size_t(p.rows) * n * sizeof(float)));
            int* locks = nullptr;
            const size_t lb = p.codec->ws_bytes(p.cols, p.rows);
            if (lb) locks = static_cast<int*>(grow(reinterpret_cast<void**>(&sc.locks), sc.locks_cap, lb));
            p.codec->gemv(a, p.trellis, c, n, p.cols, p.rows, p.suh, had, p.svh, locks, s);
            if (d->padded()) {
                auto* pad = reinterpret_cast<__nv_bfloat16*>(d->pad);
                x3::x3_copy_f32_bf16_strided(c, pad, p.rows, p.rows, 0, n, s);
                copy_rows(*d, pad, y, m.rows, n, s);
                return;
            }
            x3::x3_copy_f32_bf16_strided(c, y, p.rows, m.rows, off, n, s);
            off += p.rows;
        }
    }

    struct PairF32Plan {
        const X3Part* pa = nullptr;
        const X3Part* pb = nullptr;
        int sms = 0;
        size_t need = 0;
    };

    bool plan_pair_f32(const Mat& a, const Mat& b, PairF32Plan& out) const {
        if (a.fmt != this || b.fmt != this || a.cols != b.cols || a.cols <= 0 || a.rows <= 0 || b.rows <= 0)
            return false;
        const auto* da = static_cast<const X3Desc*>(a.aux);
        const auto* db = static_cast<const X3Desc*>(b.aux);
        if (!da || !db || da->parts.size() != 1 || db->parts.size() != 1 ||
            da->cols != a.cols || db->cols != b.cols ||
            da->parts[0].rows != a.rows || db->parts[0].rows != b.rows ||
            !window_f32_ok(*da) || !window_f32_ok(*db) || da->parts[0].codec != db->parts[0].codec)
            return false;
        out.pa = &da->parts[0];
        out.pb = &db->parts[0];
        out.sms = num_sms();
        const int rows[2] = {out.pa->rows, out.pb->rows};
        out.need = x3::xw_scratch_bytes(rows, 2, a.cols, out.sms);
        return true;
    }

    struct GroupedSlicesF32Plan {
        const x3::X3Codec* codec = nullptr;
        int cols = 0;
        int rows_g = 0;
        int sms = 0;
        size_t need = 0;
    };

    bool plan_grouped_slices_f32(const Mat* slices, int groups, GroupedSlicesF32Plan& out) const {
        if (!slices || groups <= 1) return false;
        const int cols = slices[0].cols, rows_g = slices[0].rows;
        if (cols <= 0 || rows_g <= 0 || groups > INT_MAX / cols || groups > INT_MAX / rows_g) return false;
        const x3::X3Codec* codec = nullptr;
        for (int g = 0; g < groups; ++g) {
            if (slices[g].fmt != this || slices[g].cols != cols || slices[g].rows != rows_g) return false;
            const auto* d = static_cast<const X3Desc*>(slices[g].aux);
            if (!d || d->parts.size() != 1 || d->cols != cols || d->parts[0].rows != rows_g || !window_f32_ok(*d))
                return false;
            if (!codec) codec = d->parts[0].codec;
            else if (d->parts[0].codec != codec) return false;
        }
        out.codec = codec;
        out.cols = cols;
        out.rows_g = rows_g;
        out.sms = num_sms();
        const int run = std::min(groups, x3::XW_MAX_PARTS);
        int rows_arr[x3::XW_MAX_PARTS];
        std::fill_n(rows_arr, run, rows_g);
        out.need = x3::xw_scratch_bytes(rows_arr, run, cols, out.sms);
        return true;
    }

    void warm_pair_matvec(const Mat& a, const Mat& b) const override {
        PairF32Plan plan;
        if (!plan_pair_f32(a, b, plan)) return;
        Scratch& sc = scratch();
        std::lock_guard<std::mutex> lock(sc.mtx);
        ensure_scratch_done(sc);
        grow_win(sc, plan.need);
    }

    bool pair_matvec_f32(const Mat& a, const Mat& b, const __half* x,
                         float* ya, float* yb, int n, cudaStream_t s) const override {
        if (n < 1 || n > max_matvec_cols() || !x || !ya || !yb) return false;
        PairF32Plan plan;
        if (!plan_pair_f32(a, b, plan)) return false;
        Scratch& sc = scratch();
        std::lock_guard<std::mutex> lock(sc.mtx);
        if (plan.need > sc.win_cap && stream_capturing_or_invalid(s)) return false;
        ScratchStream on_stream(sc, s);
        void* ws = acquire_win_scratch(sc, plan.need, on_stream.captured);
        x3::XwList L;
        x3::xw_begin(L, a.cols, n);
        x3::xw_add(L, plan.pa->trellis, plan.pa->suh, plan.pa->svh, plan.pa->rows, 0, plan.sms);
        x3::xw_add(L, plan.pb->trellis, plan.pb->suh, plan.pb->svh, plan.pb->rows, 0, plan.sms);
        L.y_f32[0] = ya;
        L.y_f32[1] = yb;
        x3::xw_bind_scratch(L, ws);
        plan.pa->codec->window_f32(L, x, nullptr, 0, s);
        return true;
    }

    bool grouped_slices_matvec_f32_supported(const Mat* slices, int groups) const override {
        GroupedSlicesF32Plan plan;
        return plan_grouped_slices_f32(slices, groups, plan);
    }

    void warm_grouped_slices(const Mat* slices, int groups) const override {
        GroupedSlicesF32Plan plan;
        if (!plan_grouped_slices_f32(slices, groups, plan)) return;
        Scratch& sc = scratch();
        std::lock_guard<std::mutex> lock(sc.mtx);
        ensure_scratch_done(sc);
        grow_win(sc, plan.need);
    }

    bool grouped_slices_matvec_f32(const Mat* slices, int groups, const __half* x,
                                   float* y, int n, cudaStream_t s) const override {
        if (!x || !y || n < 1 || n > max_matvec_cols()) return false;
        GroupedSlicesF32Plan plan;
        if (!plan_grouped_slices_f32(slices, groups, plan)) return false;
        Scratch& sc = scratch();
        std::lock_guard<std::mutex> lock(sc.mtx);
        if (plan.need > sc.win_cap && stream_capturing_or_invalid(s)) return false;
        ScratchStream on_stream(sc, s);
        void* ws = acquire_win_scratch(sc, plan.need, on_stream.captured);
        const int ldx = groups * plan.cols;
        const int ldy = groups * plan.rows_g;
        for (int g0 = 0; g0 < groups; g0 += x3::XW_MAX_PARTS) {
            const int cnt = std::min(x3::XW_MAX_PARTS, groups - g0);
            x3::XwList L;
            x3::xw_begin(L, plan.cols, n);
            L.ldx = ldx;
            for (int k = 0; k < cnt; ++k) {
                const X3Part& p = static_cast<const X3Desc*>(slices[g0 + k].aux)->parts[0];
                x3::xw_add(L, p.trellis, p.suh, p.svh, p.rows, (g0 + k) * plan.rows_g, plan.sms);
                L.p[k].x = x + size_t(g0 + k) * size_t(plan.cols);
            }
            x3::xw_bind_scratch(L, ws);
            plan.codec->window_f32(L, x, y, ldy, s);
        }
        return true;
    }

    // F32 output through the window GEMV, falling back to legacy f32 gemv when window_f32 is disabled (x3v / K1.0).
    void matvec_f32(const Mat& m, const __half* x, float* y, int n, cudaStream_t s) const override {
        if (n < 1 || n > max_matvec_cols()) throw std::runtime_error("x3: matvec batch out of range");
        const auto* d = static_cast<const X3Desc*>(m.aux);
        if (!d) throw std::runtime_error("x3: missing descriptor for matvec_f32");
        if (window_f32_ok(*d)) {
            run_window(*d, x, y, n, m.rows, s);
            return;
        }
        Scratch& sc = scratch();
        std::lock_guard<std::mutex> lock(sc.mtx);
        ScratchStream on_stream(sc, s);
        const size_t k = size_t(m.cols);
        float* a = static_cast<float*>(grow(reinterpret_cast<void**>(&sc.a), sc.a_cap, size_t(n) * k * sizeof(float)));
        half* had = static_cast<half*>(grow(reinterpret_cast<void**>(&sc.had), sc.had_cap, size_t(n) * k * sizeof(half)));
        x3::x3_cast_h_f32(x, a, int(size_t(n) * k), s);
        int off = 0;
        for (const X3Part& p : d->parts) {
            int* locks = nullptr;
            const size_t lb = p.codec->ws_bytes(p.cols, p.rows);
            if (lb) locks = static_cast<int*>(grow(reinterpret_cast<void**>(&sc.locks), sc.locks_cap, lb));
            if (d->parts.size() == 1) {
                p.codec->gemv(a, p.trellis, d->padded() ? d->pad : y, n, p.cols, p.rows, p.suh, had, p.svh, locks, s);
                if (d->padded()) copy_rows(*d, d->pad, y, m.rows, n, s);
                return;
            }
            float* c = static_cast<float*>(grow(reinterpret_cast<void**>(&sc.c), sc.c_cap, size_t(p.rows) * n * sizeof(float)));
            p.codec->gemv(a, p.trellis, c, n, p.cols, p.rows, p.suh, had, p.svh, locks, s);
            if (cudaMemcpy2DAsync(y + off, size_t(m.rows) * sizeof(float), c, size_t(p.rows) * sizeof(float),
                                  size_t(p.rows) * sizeof(float), size_t(n), cudaMemcpyDeviceToDevice, s) != cudaSuccess)
                throw std::runtime_error("x3: matvec_f32 part copy failed");
            off += p.rows;
        }
    }

    // The engine wants [rows][cols] (cuBLAS OP_T, lda = cols): each part is reconstructed straight into its
    // row block (dequant_rows, the out-major form of reconstruct; no scratch, no transpose pass). Also handles
    // single uniform expert slots loaded via load_into() (m.aux == nullptr, m.layout == slot_bytes).
    void dequant_h(const Mat& m, __half* out, cudaStream_t s) const override {
        if (const auto* d = static_cast<const X3Desc*>(m.aux)) {
            if (d->padded()) return dequant_part(*d, d->parts[0], out, 0, d->rows, s);
            int off = 0;
            for (const X3Part& p : d->parts) {
                p.codec->dequant_rows(out + size_t(off) * m.cols, m.cols, p.trellis, p.suh, p.svh, p.rows, p.cols, s);
                off += p.rows;
            }
            return;
        }
        const x3::X3Codec* codec = nullptr;
        size_t tb = 0, sb = 0;
        if (m.p && m.layout && decode_uniform_slot(m.rows, m.cols, m.layout, codec, tb, sb) && codec->dequant_rows) {
            const auto* ep = static_cast<const char*>(m.p);
            codec->dequant_rows(out, m.cols, reinterpret_cast<const uint16_t*>(ep),
                                reinterpret_cast<const half*>(ep + tb),
                                reinterpret_cast<const half*>(ep + tb + sb), m.rows, m.cols, s);
            return;
        }
        throw std::runtime_error("x3: missing descriptor for dequant_h");
    }

    // A row range of it: the same walk, clipped to the parts the range touches. Record rows are multiples of 128
    // (checked at load), so a range whose own bounds are multiples of 128 clips to whole 128-row kernel tiles. The last range of
    // a padded tensor ends at its last row.
    int dequant_rows_h_align() const override { return 128; }
    bool dequant_rows_h(const Mat& m, __half* out, int row0, int nrows, cudaStream_t s) const override {
        if (!out || m.rows <= 0 || m.cols <= 0 || row0 < 0 || nrows <= 0 || row0 >= m.rows || nrows > m.rows - row0 ||
            (row0 % 128) != 0 || ((nrows % 128) != 0 && row0 + nrows != m.rows)) return false;
        if (const auto* d = static_cast<const X3Desc*>(m.aux)) {
            if (d->padded()) {
                dequant_part(*d, d->parts[0], out, row0, row0 + nrows, s);
                return true;
            }
            int off = 0;
            for (const X3Part& p : d->parts) {
                const int a = std::max(row0, off), b = std::min(row0 + nrows, off + p.rows);
                if (a < b)
                    p.codec->dequant_rows_range(out + size_t(a - row0) * m.cols, m.cols, p.trellis, p.suh, p.svh, p.rows,
                                                p.cols, a - off, b - a, s);
                off += p.rows;
            }
            return true;
        }
        const x3::X3Codec* codec = nullptr;
        size_t tb = 0, sb = 0;
        if (m.p && m.layout && decode_uniform_slot(m.rows, m.cols, m.layout, codec, tb, sb) &&
            codec->dequant_rows_range) {
            const auto* ep = static_cast<const char*>(m.p);
            codec->dequant_rows_range(out, m.cols, reinterpret_cast<const uint16_t*>(ep),
                                      reinterpret_cast<const half*>(ep + tb),
                                      reinterpret_cast<const half*>(ep + tb + sb), m.rows, m.cols, row0, nrows, s);
            return true;
        }
        return false;
    }

    // int8 prefill: each part reconstructed straight to int8 with the load-time row scales (no FP16 round trip, no
    // per-chunk quantise pass); row_scale copied from the descriptor's load-time array.
    bool has_dequant_i8() const override { return true; }
    bool dequant_i8(const Mat& m, int8_t* w8, float* row_scale, cudaStream_t s) const override {
        auto* d = static_cast<X3Desc*>(const_cast<void*>(m.aux));
        if (!d) throw std::runtime_error("x3: missing descriptor for dequant_i8");
        if (d->padded()) throw std::runtime_error("x3: no int8 rows for a matrix stored with extra rows");  // heads only
        ensure_scales(*d, s);
        int off = 0;
        for (const X3Part& p : d->parts) {
            p.codec->dequant_rows_i8(w8 + size_t(off) * m.cols, m.cols, p.trellis, p.suh, p.svh, p.rows, p.cols,
                                     d->sc + off, s);
            off += p.rows;
        }
        if (cudaMemcpyAsync(row_scale, d->sc, size_t(m.rows) * 4, cudaMemcpyDeviceToDevice, s) != cudaSuccess)
            throw std::runtime_error("x3: row scale copy failed");
        return true;
    }
};

}  // namespace

namespace formats {
void register_x3() { register_weight_format(GGML_X3, std::make_unique<X3Format>()); }
}  // namespace formats

}  // namespace tqllm
