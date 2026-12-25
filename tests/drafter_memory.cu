// Several sequences share one DFlash2 drafter on a card without room for its larger buffers (Muse, 3 users, 16 GB: every answer
// ended in "DFlash2 drafter: out of memory"). Drafting must go on in the buffers a single sequence has, with the same drafts.
#include "nemochonk_test_util.hpp"
#include "spec/dflash2_drafter.hpp"

#include <map>
#include <unistd.h>

using namespace nemochonk_test;
using tqllm::Dflash2Drafter;

static int failures = 0;
static void check(bool ok, const char * what) {
    std::printf("%-88s %s\n", what, ok ? "ok" : "FAIL");
    failures += !ok;
}

// prompts of 64 rows: longer ones take the FP8 path on RTX 40 and 50 cards when there is room, whose last bits differ from the small slices
static constexpr int H = 256, F = 256, V = 512, B = 16, kTaps = 2, S = 3, kPrompt = 64;
static size_t g_room = SIZE_MAX;
static int g_refused = 0;
static std::map<void *, size_t> g_size;
static cudaError_t limited(void ** p, size_t bytes) {
    if (bytes > g_room) { ++g_refused; return cudaMalloc(p, size_t(1) << 50); }  // a real refusal: the runtime remembers it as its last error
    const cudaError_t e = cudaMalloc(p, bytes);
    if (e == cudaSuccess) { g_size[*p] = bytes; if (g_room != SIZE_MAX) g_room -= bytes; }
    return e;
}
static cudaError_t give_back(void * p) {
    if (g_room != SIZE_MAX) g_room += g_size[p];
    g_size.erase(p);
    return cudaFree(p);
}

__global__ static void head_k(const __nv_bfloat16 * x, const __nv_bfloat16 * table, float * out, int rows) {
    const int i = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= rows * V) return;
    float sum = 0.f;
    for (int h = 0; h < H; ++h) sum += __bfloat162float(x[(i / V) * H + h]) * __bfloat162float(table[(i % V) * H + h]);
    out[i] = sum;
}

static std::vector<__nv_bfloat16> bf16_noise(Rng & rng, size_t n) {
    std::vector<__nv_bfloat16> v(n);
    for (auto & x : v) x = __float2bfloat16(rng.uniform(1.f));
    return v;
}

static void write_drafter(const std::filesystem::path & path) {
    GgufWriter g;
    Rng rng;
    auto f32 = [&](const std::string & name, size_t n, float base) {
        std::vector<float> v = rng.vec(n, 0.1f);
        for (float & x : v) x += base;
        std::vector<char> b(n * 4);
        std::memcpy(b.data(), v.data(), b.size());
        g.add_tensor(name, tqllm::GGML_F32, {n}, std::move(b));
    };
    auto q8 = [&](const std::string & name, size_t cols, size_t rows) {
        std::vector<char> b(cols / 32 * 34 * rows);
        for (size_t at = 0; at < b.size(); at += 34) {
            const uint16_t scale = 0x0c00;  // 2^-12
            std::memcpy(b.data() + at, &scale, 2);
            for (int i = 0; i < 32; ++i) b[at + 2 + size_t(i)] = char(rng.next_u32());
        }
        g.add_tensor(name, tqllm::GGML_Q8_0, {cols, rows}, std::move(b));
    };
    g.kv_str("general.architecture", "dflash");
    const std::pair<const char *, int> nums[] = {
        {"embedding_length", H}, {"feed_forward_length", F}, {"attention.head_count", 2}, {"attention.head_count_kv", 1},
        {"attention.key_length", 128}, {"block_size", B}, {"conv_group_size", 8}, {"attention.sliding_window", 128},
        {"selector_rank", 32}, {"selector_top_k", 16}, {"conv_kernel_size", 2}, {"block_count", 1}};
    for (const auto & [key, v] : nums) g.kv_u32(std::string("dflash.") + key, uint32_t(v));
    g.kv_f32("dflash.rope.freq_base", 10000.f);
    g.kv_u32("tokenizer.ggml.mask_token_id", 1);
    g.kv_u32_arr("dflash.target_layers", {1, 2});
    q8("fc.weight", kTaps * H, H);
    f32("enc.output_norm.weight", H, 1.f);
    f32("output_norm.weight", H, 1.f);
    q8("selector_hidden.weight", H, 32);
    q8("selector_predecessor.weight", 32, V);
    q8("selector_successor.weight", 32, V);
    for (const char * n : {"attn_norm.weight", "ffn_norm.weight"}) f32(std::string("blk.0.") + n, H, 1.f);
    for (const char * n : {"attn_q_norm.weight", "attn_k_norm.weight"}) f32(std::string("blk.0.") + n, 128, 1.f);
    for (const char * n : {"attn_conv_base", "ffn_conv_base"}) f32(std::string("blk.0.") + n, H * 4, 0.3f);
    for (const char * n : {"attn_conv_proj.weight", "ffn_conv_proj.weight"}) q8(std::string("blk.0.") + n, H, H / 8 * 4);
    q8("blk.0.attn_q.weight", H, 256);
    q8("blk.0.attn_k.weight", H, 128);
    q8("blk.0.attn_v.weight", H, 128);
    q8("blk.0.attn_output.weight", 256, H);
    q8("blk.0.ffn_gate.weight", H, F);
    q8("blk.0.ffn_up.weight", H, F);
    q8("blk.0.ffn_down.weight", F, H);
    g.write(path);
}

using Drafts = std::vector<std::vector<uint32_t>>;
struct Rig {
    cudaStream_t s = nullptr;
    __nv_bfloat16 * table = nullptr, * feats = nullptr;
    std::vector<__nv_bfloat16> host;
    const char * broken = nullptr;  // the next embed throws this
    Dflash2Drafter::EmbedFn embed;
    Dflash2Drafter::HeadFn head;
    Rig() {
        Rng rng;
        cudaStreamCreate(&s);
        host = bf16_noise(rng, size_t(2 * V) * H);  // embeddings, then the head's rows
        cudaMalloc(&table, host.size() * 2);
        cudaMemcpy(table, host.data(), host.size() * 2, cudaMemcpyHostToDevice);
        const auto f = bf16_noise(rng, size_t(S) * kPrompt * kTaps * H);
        cudaMalloc(&feats, f.size() * 2);
        cudaMemcpy(feats, f.data(), f.size() * 2, cudaMemcpyHostToDevice);
        embed = [this](const std::vector<uint32_t> & t, __nv_bfloat16 * out, cudaStream_t st) {
            if (broken) throw std::runtime_error(broken);
            for (size_t i = 0; i < t.size(); ++i)
                cudaMemcpyAsync(out + i * H, table + size_t(t[i] % V) * H, H * 2, cudaMemcpyDeviceToDevice, st);
        };
        head = [this](const __nv_bfloat16 * x, int n, float * logits, cudaStream_t st) {
            head_k<<<(n * V + 255) / 256, 256, 0, st>>>(x, table + size_t(V) * H, logits, n);
        };
    }
    const __nv_bfloat16 * rows(int seq, int at) const { return feats + size_t(seq * kPrompt + at) * kTaps * H; }
    void prompts(Dflash2Drafter & d) {
        for (int q = 0; q < S; ++q) { d.select_sequence(q); d.inject(rows(q, 0), kPrompt, 0); }
    }
    // three decode steps: drafts for every sequence, then 1, 2 and 3 accepted rows
    Drafts decode(Dflash2Drafter & d, bool one_by_one) {
        Drafts all;
        for (int step = 0; step < 3; ++step) {
            std::vector<int> seqs, ns;
            std::vector<uint32_t> anchors, pos;
            std::vector<const __nv_bfloat16 *> f;
            for (int q = 0; q < S; ++q) {
                seqs.push_back(q); ns.push_back(q + 1); f.push_back(rows(q, step * 4));
                anchors.push_back(uint32_t(7 * q + step + 3)); pos.push_back(uint32_t(kPrompt + step * (q + 1)));
            }
            if (!one_by_one) {
                for (auto & r : d.draft_multi(seqs, anchors, pos, B - 1, embed, head)) all.push_back(r);
                d.inject_multi(seqs, f, ns, pos);
                continue;
            }
            for (size_t q = 0; q < S; ++q) { d.select_sequence(int(q)); all.push_back(d.draft(anchors[q], pos[q], B - 1, embed, head)); }
            for (size_t q = 0; q < S; ++q) { d.select_sequence(int(q)); d.inject(f[q], ns[q], pos[q]); }
        }
        return all;
    }
};

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) { std::printf("no CUDA device\n"); return 77; }
    const auto path = std::filesystem::temp_directory_path() / ("tqllm_drafter_memory_" + std::to_string(getpid()) + ".gguf");
    write_drafter(path);
    Dflash2Drafter::device_malloc = limited;
    Dflash2Drafter::device_free = give_back;
    Rig rig;
    auto open = [&] {
        g_room = SIZE_MAX;
        auto d = std::make_unique<Dflash2Drafter>(path.string(), H, V, 1e-6f, rig.s);
        d->set_sequences(S);
        return d;
    };
    Drafts alone;
    {
        auto d = open();
        rig.prompts(*d);
        alone = rig.decode(*d, true);
        bool full = alone.size() == size_t(3 * S), differ = false;
        for (const auto & r : alone) { full = full && r.size() == size_t(B - 1); differ = differ || r != alone[0]; }
        check(full && differ, "one after the other: 15 drafts for each, not all alike");
    }
    {   // the whole bug: load fits, nothing more does
        auto d = open();
        g_room = 0;
        Drafts got;
        try { rig.prompts(*d); got = rig.decode(*d, false); } catch (const std::exception & e) { std::printf("threw: %s\n", e.what()); }
        check(g_refused > 0 && got == alone, "no memory after loading: three users draft, the same drafts as one at a time");
    }
    {   // prompts found room, the shared step did not
        auto d = open();
        rig.prompts(*d);
        g_room = 4096;
        Drafts got;
        try { got = rig.decode(*d, false); } catch (const std::exception & e) { std::printf("threw: %s\n", e.what()); }
        check(got == alone, "no memory at the first shared step: the same drafts");
    }
    {
        auto d = open();
        check(d->reserve_batch(S, size_t(1) << 50) == 0, "nothing is reserved when the K/V would not fit beside it");
        check(d->reserve_batch(S, 0) == S, "with room the buffers for three are taken at load");
        g_room = 0;
        g_refused = 0;
        rig.prompts(*d);
        const Drafts got = rig.decode(*d, false);
        bool full = got.size() == size_t(3 * S);
        for (const auto & r : got) full = full && r.size() == size_t(B - 1);
        check(full && g_refused == 0, "after that prompts and shared steps allocate nothing");
    }
    // One user on a full card (Muse, 16 GB): the prompt's buffers are refused, the tree drafter must not take that for its own error
    const auto trees = [&](Dflash2Drafter & d, const char * what) {
        Drafts got;
        try {
            for (int prompt = 0; prompt < 2; ++prompt) {
                d.select_sequence(0);
                d.inject(rig.rows(prompt, 0), kPrompt, 0);
                std::vector<int> tok, par, dep;
                d.draft_tree(5, kPrompt, B - 1, rig.embed, rig.head, tok, par, dep);
                got.emplace_back(tok.begin(), tok.end());
                if (d.off()) std::printf("prompt %d: %s, drafts stopped\n", prompt, what);
            }
        } catch (const std::exception & e) { std::printf("threw: %s\n", e.what()); }
        return got;
    };
    Drafts tree;
    size_t grown = 0;  // what the prompt buffers take beyond the load
    {
        auto d = open();
        const size_t loaded = d->device_bytes();
        tree = trees(*d, "with room");
        grown = d->device_bytes() - loaded;
        check(tree.size() == 2 && tree[0].size() > 1 && tree[1].size() > 1 && !d->off() && grown > 0, "one user: a tree of drafts after each prompt");
    }
    {
        auto d = open();
        g_room = 0;
        g_refused = 0;
        check(trees(*d, "no memory") == tree && g_refused > 0 && !d->off(), "no memory for the prompt buffers: the same trees after every prompt");
    }
    {
        auto d = open();
        g_room = grown;  // enough once the old buffers are given back, not beside them
        g_refused = 0;
        const size_t loaded = d->device_bytes();
        check(trees(*d, "just enough") == tree && g_refused > 0 && d->device_bytes() == loaded + grown,
              "room only in the place of the old buffers: they grow to full size");
    }
    {   // even a single draft does not fit
        auto d = open();
        rig.prompts(*d);
        d->select_sequence(1);
        rig.broken = "somewhere: out of memory";
        check(d->draft(5, kPrompt, B - 1, rig.embed, rig.head).empty() && d->off(), "a draft that does not fit: no drafts, no error");
        rig.broken = nullptr;
        d->inject(rig.rows(1, 0), 1, kPrompt);
        check(d->draft(5, kPrompt + 1, B - 1, rig.embed, rig.head).empty(), "that sequence stays without drafts");
        const auto both = d->draft_multi({0, 1}, {3, 10}, {kPrompt, kPrompt}, B - 1, rig.embed, rig.head);
        check(both[0] == alone[0] && both[1].empty(), "the other one keeps its drafts");
        d->select_sequence(1);
        d->inject(rig.rows(1, 0), kPrompt, 0);
        check(!d->off() && d->draft(10, kPrompt, B - 1, rig.embed, rig.head) == alone[1], "its next prompt drafts again");
        rig.broken = "wrong shape";
        bool threw = false;
        try { (void) d->draft(5, kPrompt, B - 1, rig.embed, rig.head); } catch (const std::exception &) { threw = true; }
        check(threw && !d->off(), "any other failure is still an error");
    }
    std::filesystem::remove(path);
    return failures != 0;
}
