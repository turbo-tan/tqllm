// Experts stored at different rates in the expert cache (packed_experts.hpp size_rate_group_slots): whatever moved a slot
// (evictions, a bank that shrinks, grows or holds every expert, the RAM tier's copies back), each expert in the bank
// decodes to the bits of its own fixed-rate matrix, sits in a slot that holds it, and the bank takes the planned bytes.
#include "fnt_slots.hpp"
#include "gguf.hpp"
#include "host_expert_tier.hpp"
#include "packed_experts.hpp"
#include "quant_kernels.cuh"
#include "tq3_expert_cache.hpp"
#include "weight_format.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace tqllm;
namespace {
void ck(cudaError_t e) { if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
void require(bool ok, const std::string & why) { if (!ok) throw std::runtime_error(why); }
struct Buf {
    char * p = nullptr;
    explicit Buf(size_t n, const void * from = nullptr) { ck(cudaMalloc(&p, n)); if (from) ck(cudaMemcpy(p, from, n, cudaMemcpyHostToDevice)); }
    ~Buf() { cudaFree(p); }
    Buf(const Buf &) = delete;
};
struct Pinned {
    char * p = nullptr;
    explicit Pinned(size_t n) { ck(cudaMallocHost(&p, n)); }
    ~Pinned() { cudaFreeHost(p); }
    Pinned(const Pinned &) = delete;
};
constexpr int kLayers = 2, kExperts = 24, kHidden = 512, kFf = 1024, kTopk = 4, kBlock = 8;
const uint32_t kType[9] = {0, 0, GGML_FNT2G512, GGML_FNT3G512, GGML_FNT4G512, GGML_FNT5G512, GGML_FNT6G512, GGML_FNT7G512, GGML_FNT8G512};
int rows_of(int p) { return p == 2 ? kHidden : kFf; }
int cols_of(int p) { return p == 2 ? kFf : kHidden; }

struct Model {
    GgufTensor stack[kLayers][3];
    std::vector<char> raw[kLayers][3][kExperts];
    std::vector<__nv_bfloat16> want[kLayers][3][kExperts];  // the expert's fixed-rate product with x[p]
    std::unique_ptr<Buf> x[3];
    Model() {
        std::mt19937 rng(20261225); std::normal_distribution<float> nd;
        for (int p = 0; p < 3; ++p) {
            std::vector<__half> v(static_cast<size_t>(cols_of(p))); for (auto & q : v) q = __float2half(nd(rng));
            x[p] = std::make_unique<Buf>(v.size() * 2, v.data());
        }
        // layer 0: three rates in gate / up and three others in down; layer 1: two rates, one expert alone at the wide one
        const std::vector<int> rates[kLayers][2] = {{{4, 3, 2}, {5, 4, 2}}, {{3, 2}, {8, 6, 3}}};
        for (int l = 0; l < kLayers; ++l) for (int p = 0; p < 3; ++p) {
            const auto & r = rates[l][p == 2];
            auto g = std::make_shared<GgufRateGroups>();
            const uint64_t cols = uint64_t(cols_of(p)), rows = uint64_t(rows_of(p));
            for (int k : r) { GgufTensor t; t.type = kType[k]; t.ne = {cols, rows, 0}; g->parts.push_back(t); }
            for (int e = 0; e < kExperts; ++e) {
                const int q = l == 1 && p < 2 ? int(e != 5) : (e * (p == 2 ? 5 : 1) + e / 7) % int(r.size());
                g->group.push_back(uint8_t(q)); g->index.push_back(uint32_t(g->parts[size_t(q)].ne[2]++));
            }
            stack[l][p].type = g->parts[0].type; stack[l][p].ne = {cols, rows, uint64_t(kExperts)}; stack[l][p].rate_groups = g;
            for (int e = 0; e < kExperts; ++e) {
                const uint32_t type = gguf_expert_type(stack[l][p], uint64_t(e));
                const size_t gb = 2 + size_t(gguf_fnt_kb(type)) * 32;
                auto & b = raw[l][p][e]; b.resize(rows * (cols / 512) * gb);
                for (char & c : b) c = char(rng());
                for (size_t i = 0; i < b.size(); i += gb) { const __half s = __float2half(0.004f * float(1 + rng() % 7)); std::memcpy(b.data() + i, &s, 2); }
                std::vector<std::unique_ptr<Buf>> mem;
                Upload up = [&](const void * d, size_t n) { mem.push_back(std::make_unique<Buf>(n, d)); return mem.back()->p; };
                const Mat m = weight_format(type)->load(b, int(rows), int(cols), up, nullptr);
                Buf y(rows * 2);
                m.fmt->matvec(m, reinterpret_cast<const __half *>(x[p]->p), reinterpret_cast<__nv_bfloat16 *>(y.p), 1, nullptr);
                want[l][p][e].resize(rows);
                ck(cudaDeviceSynchronize()); ck(cudaMemcpy(want[l][p][e].data(), y.p, rows * 2, cudaMemcpyDeviceToHost));
            }
        }
    }
    std::array<ExpertPayload, 3> payload(int l, int e) const {
        std::array<ExpertPayload, 3> out;
        for (int p = 0; p < 3; ++p) out[size_t(p)] = rate_group_payload(stack[l][p], e, {raw[l][p][e].data(), raw[l][p][e].size()});
        return out;
    }
    void block(int l, int e, char * dst) const { for (const auto & p : payload(l, e)) { std::memcpy(dst, p.bytes.data, p.bytes.size); dst += p.bytes.size; } }
    size_t block_bytes(int l) const { size_t n = 0; for (const auto & p : payload(l, 0)) n += p.bytes.size; return n; }
    void size_slots(MixedExpertCache & c) const { for (int l = 0; l < kLayers; ++l) size_rate_group_slots(c, l, {&stack[l][0], &stack[l][1], &stack[l][2]}, kTopk, kBlock); }

    // every expert the bank holds, those of `ids` in the slots prepare() named
    void check(MixedExpertCache & c, int l, const std::vector<int> & ids, const std::vector<int> & slots, const std::string & what) const {
        c.wait_misses(); ck(cudaDeviceSynchronize());
        const auto held = c.bank_state(l).ids;
        for (size_t i = 0; i < ids.size(); ++i) require(slots[i] >= 0 && held.at(size_t(slots[i])) == ids[i], what + ": prepare named another expert's slot");
        std::vector<int> at; for (int j = 0; j < int(held.size()); ++j) if (held[size_t(j)] >= 0) at.push_back(j);
        const int n = int(at.size());
        Buf list(at.size() * 4, at.data());
        for (int p = 0; p < 3; ++p) {
            const Mat m = c.bank_mat(l, p);
            require(m.type == GGML_FNT_SLOTS && m.meta && m.slot_offsets, what + ": the bank has no slots of their own size");
            for (int j : at) {
                const size_t end = j + 1 < c.slots(l) ? size_t(m.slot_offsets[j + 1]) : c.layer_bank_bytes(l).sized->table(c.slots(l)).back()[size_t(p)] + size_t(m.slot_offsets[j]);
                const int k = gguf_fnt_kb(gguf_expert_type(stack[l][p], uint64_t(held[size_t(j)])));
                require(size_t(m.slot_offsets[j]) + fnt_slot_bytes(rows_of(p), cols_of(p), k) <= end, what + ": an expert does not fit its slot");
            }
            // one token per held expert, all with the same input
            std::vector<__half> in(size_t(n) * size_t(cols_of(p))), one(static_cast<size_t>(cols_of(p)));
            ck(cudaMemcpy(one.data(), x[p]->p, one.size() * 2, cudaMemcpyDeviceToHost));
            for (int t = 0; t < n; ++t) std::copy(one.begin(), one.end(), in.begin() + long(t) * cols_of(p));
            Buf xs(in.size() * 2, in.data()), y(size_t(n) * size_t(rows_of(p)) * 2);
            m.fmt->expert_matvec(m, reinterpret_cast<const __half *>(xs.p), reinterpret_cast<__nv_bfloat16 *>(y.p), rows_of(p), reinterpret_cast<const int *>(list.p), n, 1, false, nullptr);
            std::vector<__nv_bfloat16> got(size_t(n) * size_t(rows_of(p)));
            ck(cudaDeviceSynchronize()); ck(cudaMemcpy(got.data(), y.p, got.size() * 2, cudaMemcpyDeviceToHost));
            for (int t = 0; t < n; ++t) {
                const int e = held[size_t(at[size_t(t)])];
                require(!std::memcmp(got.data() + size_t(t) * size_t(rows_of(p)), want[l][p][e].data(), size_t(rows_of(p)) * 2),
                        what + ": layer " + std::to_string(l) + " projection " + std::to_string(p) + " expert " + std::to_string(e) + " decodes differently");
            }
        }
    }
    void step(MixedExpertCache & c, int l, const std::vector<int> & ids, const std::string & what) const { check(c, l, ids, c.prepare(l, ids), what); }
    void wander(MixedExpertCache & c, unsigned seed, int steps, const std::string & what) const {
        std::mt19937 rng(seed); std::vector<int> all(kExperts); std::iota(all.begin(), all.end(), 0);
        for (int i = 0; i < steps; ++i) {
            const int l = int(rng() % kLayers); std::shuffle(all.begin(), all.end(), rng);
            size_t n = 1 + rng() % size_t(c.slots(l)); n = c.fit_prefix(l, all, 0, n);
            require(n >= 1, what + ": no expert fits an empty bank");
            if (const size_t want = size_t(std::min(kBlock, c.slots(l))); c.fit_prefix(l, all, 0, want) != want)
                throw std::runtime_error(what + ": a verify block does not fit together");
            step(c, l, std::vector<int>(all.begin(), all.begin() + long(n)), what + " step " + std::to_string(i));
        }
    }
};
}  // namespace

int main() try {
    const Model model;
    const auto source = [&](int l, int e) { return model.payload(l, e); };
    cudaStream_t st = nullptr, miss = nullptr;
    ck(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking)); ck(cudaStreamCreateWithFlags(&miss, cudaStreamNonBlocking));
    size_t block = 0; for (int l = 0; l < kLayers; ++l) block = std::max(block, model.block_bytes(l));
    constexpr size_t kBudget = size_t(256) << 20;
    {   // experts from the loader; then banks that shrink, grow, and hold every expert
        MixedExpertCache c(kLayers, kExperts, kHidden, kFf, 10, kBudget, source, st);
        model.size_slots(c);
        model.wander(c, 1, 24, "loader");
        for (int l = 0; l < kLayers; ++l) {
            const auto cost = c.layer_bank_bytes(l);
            require(cost.sized && cost.at(10) < 10 * model.block_bytes(l), "a partial bank costs less than slots of one size");
            size_t stored = 0;
            for (int e = 0; e < kExperts; ++e) for (int p = 0; p < 3; ++p) stored += fnt_slot_bytes(rows_of(p), cols_of(p), gguf_fnt_kb(gguf_expert_type(model.stack[l][p], uint64_t(e))));
            require(cost.at(kExperts) == stored, "a full bank costs what its experts cost");
        }
        {   // more experts than kBlock may fit by number and not by size: one prepare refuses them, waves hold every one
            c.clear(); c.set_layer_slots(std::vector<int>(kLayers, 16));
            int split = 0;
            for (int l = 0; l < kLayers; ++l) {
                std::vector<int> ids(kExperts); std::iota(ids.begin(), ids.end(), 0);
                const auto own = c.layer_bank_bytes(l).sized;
                std::stable_sort(ids.begin(), ids.end(), [&](int a, int b) { return SizedSlots::total(own->of(a)) > SizedSlots::total(own->of(b)); });
                ids.resize(16);
                model.step(c, l, {ids[0], ids[1]}, "before a wide block");
                require(c.sure_slots(l) == kBlock, "a partial bank of own sizes is sure of the verify block only");
                if (c.fits_together(l, ids)) { model.step(c, l, ids, "a wide block that fits"); continue; }
                ++split;
                bool threw = false;
                try { (void) c.prepare(l, ids); } catch (const std::invalid_argument &) { threw = true; }
                require(threw, "a set that does not fit is refused");
                for (size_t i = 0, n = 0; i < ids.size(); i += n) {
                    n = c.fit_prefix(l, ids, i, 16);
                    const std::vector<int> wave(ids.begin() + long(i), ids.begin() + long(i + n));
                    require(n >= 1 && c.fits_together(l, wave), "a wave fits");
                    model.step(c, l, wave, "wave of a wide block");
                }
            }
            require(split > 0, "no layer whose widest experts fit by number only");
        }
        for (int cap : {5, 16, kExperts}) {
            c.clear(); c.set_layer_slots(std::vector<int>(kLayers, cap));
            model.wander(c, unsigned(cap), 10, "bank of " + std::to_string(cap));
        }
        std::vector<int> all(kExperts); std::iota(all.begin(), all.end(), 0);
        for (int l = 0; l < kLayers; ++l) model.step(c, l, all, "full bank");
        c.set_layer_tiers(std::vector<int>(kLayers, kTopk), size_t(16) << 20);
        (void) c.shrink_to_free(size_t(1) << 40, kTopk);
        model.wander(c, 7, 8, "after shrinking");
        (void) c.regrow(size_t(16) << 20);
        model.wander(c, 8, 8, "after growing");
        // Layers without a bank, meant to hold every expert, whose next bank gets kBlock slots for lack of memory: a wide
        // block (4 rows) goes by that bank's slots, not by the target, which said that any block fits in one prepare.
        c.clear(); c.set_layer_slots(std::vector<int>(kLayers, kExperts));
        c.set_layer_tiers(std::vector<int>(kLayers, kBlock), size_t(1) << 40);
        for (int l = 0; l < kLayers; ++l) {
            const std::vector<int> ids(all.begin(), all.begin() + 4 * kTopk);
            require(!c.bank_ready(l) && c.sure_slots(l) == kBlock && c.slots(l) == kBlock && !c.fits_together(l, ids),
                    "a layer without a bank is as sure as the bank it gets");
            for (size_t i = 0, n = 0; i < ids.size(); i += n) {
                n = c.fit_prefix(l, ids, i, kBlock);
                require(n >= 1, "a wave of a new small bank fits");
                model.step(c, l, std::vector<int>(ids.begin() + long(i), ids.begin() + long(i + n)), "wave of a new small bank");
            }
        }
    }
    {   // the pinned pack: blocks of the widest slots, copied at each expert's own size
        Pinned pack(size_t(kLayers) * kExperts * block);
        size_t base[kLayers], at = 0;
        for (int l = 0; l < kLayers; ++l) { base[l] = at; for (int e = 0; e < kExperts; ++e, at += model.block_bytes(l)) model.block(l, e, pack.p + at); }
        MixedExpertCache c(kLayers, kExperts, kHidden, kFf, 11, kBudget, source, st);
        model.size_slots(c);
        c.set_prepacked([&](int l, int e) { return pack.p + base[l] + size_t(e) * model.block_bytes(l); }, true);
        c.set_miss_stream(miss);
        model.wander(c, 3, 30, "pack");
    }
    {   // a RAM tier smaller than the experts: evicted experts come back from the bank's slots
        Pinned mem(14 * block);
        std::vector<size_t> sizes; for (int l = 0; l < kLayers; ++l) sizes.push_back(model.block_bytes(l));
        HostExpertTier tier(kLayers, kExperts, sizes, mem.p, 14 * block, [&](int l, int e, char * dst) { model.block(l, e, dst); }, 2);
        MixedExpertCache c(kLayers, kExperts, kHidden, kFf, 9, kBudget, source, st);
        model.size_slots(c);
        c.set_miss_stream(miss); c.set_host_tier(&tier, true, true);
        model.wander(c, 4, 40, "tier");
        c.clear(); tier.complete(tier.mark() + 1);
    }
    {   // compact staged prefill wave: experts packed at their own SizedSlots byte sizes, Mat::meta 64-bit offsets on device
        Pinned pack(size_t(kLayers) * kExperts * block);
        size_t base[kLayers], at = 0;
        for (int l = 0; l < kLayers; ++l) { base[l] = at; for (int e = 0; e < kExperts; ++e, at += model.block_bytes(l)) model.block(l, e, pack.p + at); }
        MixedExpertCache c(kLayers, kExperts, kHidden, kFf, 4, kBudget, source, st);
        model.size_slots(c);
        c.set_prepacked([&](int l, int e) { return pack.p + base[l] + size_t(e) * model.block_bytes(l); }, true);
        c.set_miss_stream(miss);
        for (int l = 0; l < kLayers; ++l) {
            std::vector<int> seed{0, 1, 2, 3};
            (void) c.prepare(l, seed); c.wait_misses(); ck(cudaDeviceSynchronize());
            const auto lay = c.bank_layout(l);
            const auto cost = c.layer_bank_bytes(l);
            require(cost.sized && !lay.piece[1] && !lay.piece[3] && !lay.piece[5], "compact stage: expected sized FNT_SLOTS");
            // Wave of 6 experts across multiple rates (slot positions 0..5, different expert sizes)
            const std::vector<int> wave = l == 0 ? std::vector<int>{0, 1, 5, 7, 11, 17} : std::vector<int>{5, 0, 2, 9, 14, 21};
            const int W = int(wave.size());
            std::vector<char> host_stage;
            size_t piece_off[3] = {}, meta_off[3] = {};
            std::vector<uint64_t> off_host[3];
            size_t total_compact = 0;
            for (int q = 0; q < 3; ++q) {
                piece_off[q] = total_compact;
                size_t q_off = 0;
                off_host[q].resize(size_t(W));
                for (int k = 0; k < W; ++k) {
                    off_host[q][size_t(k)] = uint64_t(q_off);
                    q_off += size_t(cost.sized->of(wave[size_t(k)])[size_t(q)]);
                }
                total_compact += ((q_off + 255) / 256) * 256;
            }
            const size_t meta_bytes = ((size_t(W) * sizeof(uint64_t) + 255) / 256) * 256;
            for (int q = 0; q < 3; ++q) { meta_off[q] = total_compact; total_compact += meta_bytes; }
            require(total_compact < size_t(W) * lay.block, "compact stage: packed wave smaller than widest-slot wave");
            host_stage.assign(total_compact, 0);
            for (int k = 0; k < W; ++k) {
                const char * src = lay.src0 + size_t(wave[size_t(k)]) * lay.block;
                size_t po = 0;
                for (int q = 0; q < 3; ++q) {
                    const size_t sz = size_t(cost.sized->of(wave[size_t(k)])[size_t(q)]);
                    std::memcpy(host_stage.data() + piece_off[q] + off_host[q][size_t(k)], src + po, sz);
                    po += lay.piece[2 * q];
                }
            }
            for (int q = 0; q < 3; ++q) std::memcpy(host_stage.data() + meta_off[q], off_host[q].data(), size_t(W) * sizeof(uint64_t));
            Buf dev_stage(total_compact, host_stage.data());
            Mat m[3];
            for (int q = 0; q < 3; ++q) {
                m[q] = c.bank_mat(l, q);
                m[q].p = dev_stage.p + piece_off[q];
                m[q].rows = W * rows_of(q);
                m[q].meta = dev_stage.p + meta_off[q];
                m[q].slot_offsets = nullptr; m[q].slot_layouts = nullptr;
            }
            // Route 12 assignments (2 tokens per staged expert) and check grouped gate+up and down GEMMs
            constexpr int A = 12, cap = 2;
            std::vector<int> counts(size_t(W), 2), groups(size_t(W) * cap, 0);
            for (int k = 0; k < W; ++k) { groups[size_t(k) * cap + 0] = 2 * k; groups[size_t(k) * cap + 1] = 2 * k + 1; }
            Buf d_counts(size_t(W) * 4, counts.data()), d_groups(groups.size() * 4, groups.data());
            auto make_xr = [&](int p, Buf & dx, Buf & dxr) {
                std::vector<__half> one(size_t(cols_of(p))); ck(cudaMemcpy(one.data(), model.x[p]->p, one.size() * 2, cudaMemcpyDeviceToHost));
                std::vector<__half> x_all(size_t(A) * size_t(cols_of(p)));
                for (int a = 0; a < A; ++a) std::copy(one.begin(), one.end(), x_all.begin() + long(a) * cols_of(p));
                ck(cudaMemcpy(dx.p, x_all.data(), x_all.size() * 2, cudaMemcpyHostToDevice));
                m[p].fmt->rot128_rows(reinterpret_cast<const __half *>(dx.p), reinterpret_cast<__half *>(dxr.p), A, cols_of(p), nullptr);
            };
            Buf d_x0(size_t(A) * kHidden * 2), d_xr0(size_t(A) * kHidden * 2);
            make_xr(0, d_x0, d_xr0);
            // Reference per-projection outputs with x[0] for gate, x[1] for up, and gateup_rot parity on x[0]
            std::vector<__nv_bfloat16> ref_g, ref_u_x0;
            auto check_proj_rot = [&](int q, const Buf & d_xrq, bool per_expert) {
                Buf y_q(size_t(A) * size_t(rows_of(q)) * 2), ref_q(size_t(A) * size_t(rows_of(q)) * 2);
                require(m[q].fmt->expert_gemm_rot(m[q], reinterpret_cast<const __half *>(d_xrq.p), reinterpret_cast<__nv_bfloat16 *>(y_q.p),
                                                  rows_of(q), reinterpret_cast<const int *>(d_counts.p), reinterpret_cast<const int *>(d_groups.p),
                                                  cap, W, kTopk, per_expert, nullptr), "compact stage: expert_gemm_rot");
                for (int k = 0; k < W; ++k) {
                    const int e = wave[size_t(k)];
                    const uint32_t type = gguf_expert_type(model.stack[l][q], uint64_t(e));
                    std::vector<std::unique_ptr<Buf>> mem;
                    Upload up = [&](const void * d, size_t bytes) { mem.push_back(std::make_unique<Buf>(bytes, d)); return mem.back()->p; };
                    const Mat fm = weight_format(type)->load(model.raw[l][q][e], rows_of(q), cols_of(q), up, nullptr);
                    require(fm.fmt->expert_gemm_rot(fm, reinterpret_cast<const __half *>(d_xrq.p), reinterpret_cast<__nv_bfloat16 *>(ref_q.p),
                                                    rows_of(q), reinterpret_cast<const int *>(d_counts.p) + k,
                                                    reinterpret_cast<const int *>(d_groups.p) + size_t(k) * cap,
                                                    cap, 1, kTopk, per_expert, nullptr), "compact stage: fixed expert_gemm_rot");
                }
                std::vector<__nv_bfloat16> got(size_t(A) * size_t(rows_of(q))), want_g(size_t(A) * size_t(rows_of(q)));
                ck(cudaDeviceSynchronize());
                ck(cudaMemcpy(got.data(), y_q.p, got.size() * 2, cudaMemcpyDeviceToHost));
                ck(cudaMemcpy(want_g.data(), ref_q.p, want_g.size() * 2, cudaMemcpyDeviceToHost));
                for (int k = 0; k < W; ++k) {
                    const int e = wave[size_t(k)];
                    const size_t rbytes = size_t(rows_of(q)) * 2;
                    for (int t = 0; t < cap; ++t) {
                        const size_t off_t = size_t(2 * k + t) * size_t(rows_of(q));
                        require(!std::memcmp(got.data() + off_t, want_g.data() + off_t, rbytes),
                                "compact stage: grouped GEMM vs fixed-rate GEMM mismatch");
                        if (tqllm::has_mma_m16n8()) {
                            require(!std::memcmp(got.data() + off_t, model.want[l][q][e].data(), rbytes),
                                    "compact stage: grouped GEMM vs matvec mismatch");
                        }
                    }
                }
                return got;
            };
            for (int q : {0, 1}) {
                Buf d_xq(size_t(A) * kHidden * 2), d_xrq(size_t(A) * kHidden * 2);
                make_xr(q, d_xq, d_xrq);
                auto got = check_proj_rot(q, d_xrq, false);
                if (q == 0) ref_g = std::move(got);
            }
            if (tqllm::has_mma_m16n8()) {
                Buf y_u0(size_t(A) * kFf * 2), d_act(size_t(A) * kFf * 2);
                require(m[1].fmt->expert_gemm_rot(m[1], reinterpret_cast<const __half *>(d_xr0.p), reinterpret_cast<__nv_bfloat16 *>(y_u0.p),
                                                  kFf, reinterpret_cast<const int *>(d_counts.p), reinterpret_cast<const int *>(d_groups.p),
                                                  cap, W, kTopk, false, nullptr), "compact stage: up x0 expert_gemm_rot");
                ref_u_x0.resize(size_t(A) * kFf);
                ck(cudaDeviceSynchronize()); ck(cudaMemcpy(ref_u_x0.data(), y_u0.p, ref_u_x0.size() * 2, cudaMemcpyDeviceToHost));
                require(m[0].fmt->expert_gemm_gateup_rot(m[0], m[1], reinterpret_cast<const __half *>(d_xr0.p), reinterpret_cast<__half *>(d_act.p),
                                                          kFf, reinterpret_cast<const int *>(d_counts.p), reinterpret_cast<const int *>(d_groups.p),
                                                          cap, W, kTopk, nullptr), "compact stage: expert_gemm_gateup_rot");
                std::vector<__half> got_act(size_t(A) * kFf);
                ck(cudaDeviceSynchronize()); ck(cudaMemcpy(got_act.data(), d_act.p, got_act.size() * 2, cudaMemcpyDeviceToHost));
                for (size_t i = 0; i < got_act.size(); ++i) {
                    const float g = __bfloat162float(ref_g[i]), u = __bfloat162float(ref_u_x0[i]);
                    const float want_v = (g / (1.0f + std::exp(-g))) * u;
                    const float diff = std::fabs(__half2float(got_act[i]) - want_v);
                    require(diff <= 0.02f * std::max(1.0f, std::fabs(want_v)), "compact stage: gateup_rot swiglu mismatch");
                }
            }
            // Also verify down projection directly with model.x[2] (per-assignment layout)
            Buf d_dx(size_t(A) * kFf * 2), d_dxr(size_t(A) * kFf * 2);
            make_xr(2, d_dx, d_dxr);
            (void) check_proj_rot(2, d_dxr, true);
        }
    }
    ck(cudaStreamDestroy(miss)); ck(cudaStreamDestroy(st));
    std::puts("FNT_SLOT_CACHE PASS");
    return 0;
} catch (const std::exception & e) {
    std::printf("FNT_SLOT_CACHE FAIL: %s\n", e.what());
    return 1;
}
