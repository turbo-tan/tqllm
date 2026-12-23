// #241 (16 GB card, 3.3.0 decode 248 -> 35 tok/s): attention K/V pages must follow the memory plan's share, not a fixed
// free-memory floor. The test fills the device until about 600 MB is free (a 16 GB card after its expert banks), then
// asks for a K/V buffer whose plan share is 64 MB: every page must land on the device. 3.3.0 put all of them in host
// memory (free < 1 GB). It also checks the share bounds the device pages (the rest on the host, no cliff), and that a
// buffer bigger than what the device can map spills page by page instead of failing.
// #241 round 3: a fresh buffer maps no device page before its rows are written. The share is a limit, not an up-front
// reservation: mapping it at construction took the free memory the sequence's next buffers needed (31-token prompt, no
// max_tokens: "out of memory (qwen4exp_qsa.cu:1209)").
#include "fn_state.hpp"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>
#include <string>
#include <memory>
#include <vector>

static int failures = 0;
static void check(bool ok, const std::string & what) { if (!ok) { std::printf("FAIL %s\n", what.c_str()); ++failures; } }

// A kept sequence whose first buffer was shorter than the dense limit grows: the BF16 copy must cover the new limit and keep its
// rows. Before, it stayed at the old size and dense attention read behind it.
static void test_dense_copy_grows() {
    const size_t row = 2 * 256; const int old_cap = 1024, len = 1000, sparse_from = 2048;
    AttentionState a; a.len = len; a.cap = old_cap;
    const auto c0 = tqllm::flashnext::dense_kv_caps(old_cap, sparse_from);
    auto fill = [&](std::unique_ptr<Device<__nv_bfloat16>> & d, uint16_t seed) {
        std::vector<__nv_bfloat16> h(size_t(c0.alloc_rows) * row); auto * u = reinterpret_cast<uint16_t *>(h.data());
        for (size_t i = 0; i < h.size(); ++i) u[i] = uint16_t(i * 31 + seed);
        d = std::make_unique<Device<__nv_bfloat16>>(h.size()); d->put(h); return h; };
    const auto k0 = fill(a.dense_k, 7), v0 = fill(a.dense_v, 11);
    a.dense_read_cap = c0.read_rows; a.dense_alloc_cap = c0.alloc_rows;
    grow_dense_kv(a, 8192, sparse_from, row);
    check(a.dense_read_cap == 2112 && a.dense_alloc_cap == 2112 + tqllm::flashnext::kFullStepMaxN, "dense copy: limits follow the grown buffer");
    check(a.dense_k->count == size_t(a.dense_alloc_cap) * row && a.dense_v->count == a.dense_k->count, "dense copy: allocated for the new limit");
    std::vector<__nv_bfloat16> k(size_t(len) * row), v(k.size());
    cudaMemcpy(k.data(), a.dense_k->p, k.size() * 2, cudaMemcpyDeviceToHost); cudaMemcpy(v.data(), a.dense_v->p, v.size() * 2, cudaMemcpyDeviceToHost);
    check(!std::memcmp(k.data(), k0.data(), k.size() * 2) && !std::memcmp(v.data(), v0.data(), v.size() * 2), "dense copy: the written rows are kept");
    const auto * p = a.dense_k->p; grow_dense_kv(a, 16384, sparse_from, row);
    check(a.dense_k->p == p, "dense copy: at its full size it stays in place");
    AttentionState none; grow_dense_kv(none, 8192, sparse_from, row);
    check(!none.dense_k && !none.dense_alloc_cap, "dense copy: a sequence without one gets none");
}

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) { std::printf("SKIP no CUDA device\n"); return 77; }
    test_dense_copy_grows();
    if (failures) { std::printf("%d failure(s)\n", failures); return 1; }
    if (!KvBuf::mem().granule()) { std::printf("SKIP no CUDA VMM\n"); return 77; }
    int integrated = 0; cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, 0);
    if (integrated) { std::printf("SKIP unified memory (GB10 / Jetson): filling it starves the host\n"); return 77; }
    const size_t mib = size_t(1) << 20;
    // the test takes the card to ~600 MB free: only on a card nobody else is using (a display or another job's GPU skips)
    { size_t fr0 = 0, tot0 = 0; cudaMemGetInfo(&fr0, &tot0);
      if (fr0 < tot0 / 10 * 9) { std::printf("SKIP the device is in use (%zu of %zu MB free)\n", fr0 / mib, tot0 / mib); return 77; } }
    // fill the device to about 600 MB free, in 256 MB blocks then smaller ones
    std::vector<void *> blocks;
    auto fill_to = [&](size_t target_free) {
        for (size_t step = 256 * mib; step >= 4 * mib; step /= 2)
            for (;;) {
                size_t fr = 0, tot = 0; cudaMemGetInfo(&fr, &tot);
                if (fr < target_free + step) break;
                void * b = nullptr;
                if (cudaMalloc(&b, step) != cudaSuccess) { cudaGetLastError(); break; }
                blocks.push_back(b);
            }
    };
    fill_to(600 * mib);
    size_t fr = 0, tot = 0; cudaMemGetInfo(&fr, &tot);
    std::printf("free before K/V: %zu MB of %zu MB\n", fr / mib, tot / mib);
    {
        KvBuf kv(64 * mib, 64 * mib, true, 64 * mib);
        check(kv.vmm, "K/V buffer uses VMM pages");
        check(kv.device_bytes() == 0, "#241 round 3: a fresh buffer maps no device page before a write - device " +
                                      std::to_string(kv.device_bytes() / mib) + " MB");
        const size_t row = 4096;
        for (int len = 0; size_t(len) * row < 64 * mib; len += int(8 * mib / row)) kv.ensure_range_on_device(row, len, len + int(8 * mib / row), len);
        check(kv.device_bytes() == kv.span, "#241: with ~600 MB free, the written rows of a 64 MB plan share are all on the device (3.3.0: all host) - device " +
                                             std::to_string(kv.device_bytes() / mib) + " MB of " + std::to_string(kv.span / mib));
    }
    {
        KvBuf kv(64 * mib, 128 * mib, true, 32 * mib);  // reserves room to grow to 128 MB
        check(kv.device_bytes() == 0, "#241 round 3: nothing on the device before a write");
        // writes walk forward as the engine makes them, each range promoted first (ensure_range_on_device: prefill chunks,
        // and decode blocks past the device tail, kv_decode_tail_to_device): through the share, then into pages grow()
        // appended on the host. The oldest device pages go to the host, the written range gets the device, within the
        // share, and the host pages stay a prefix of the written rows (#241 review: host_rows() counts only leading ones)
        const size_t row = 4096; int len = 0; bool prefix = true, tail = true;
        auto write = [&](int n) {
            kv.ensure_range_on_device(row, len, len + n, len); len += n;
            prefix = prefix && kv.host_is_prefix(size_t(len) * row);
            tail = tail && kv.range_on_device(row, len - n, len);
        };
        while (size_t(len) * row < 64 * mib) write(int(8 * mib / row));
        check(kv.device_bytes() <= 32 * mib && kv.device_bytes() + kv.page > 32 * mib,
              "a 32 MB share keeps about 32 MB of the written rows on the device and the rest on the host - device " + std::to_string(kv.device_bytes() / mib) + " MB");
        check(kv.grow(96 * mib, size_t(len) * row), "growing past the share succeeds (host pages)");
        check(kv.device_bytes() <= 32 * mib, "growing past the share puts the new pages on the host");
        while (size_t(len) * row < 96 * mib) write(4);  // decode-sized blocks into the grown pages
        check(tail, "a full share makes room for each written range (oldest pages to host)");
        check(kv.device_bytes() <= 32 * mib, "the moves stay within the share");
        check(prefix, "host pages stay a prefix of the written rows after writes past the share and grow()");
        check(kv.host_rows(row) > 0 && size_t(kv.host_rows(row)) * row + 32 * mib >= 96 * mib,
              "host_rows counts every host page below the device tail - " + std::to_string(kv.host_rows(row)) + " rows");
    }
    {
        // a state import copies its rows in at once: the share goes to the newest of them, the oldest to the host
        KvBuf kv(64 * mib, 64 * mib, true, 16 * mib);
        const size_t row = 4096, written = 48 * mib;
        kv.place_for_fill(written, 0);
        check(kv.host_is_prefix(written), "an import past the share keeps host pages first");
        check(kv.device_bytes() <= 16 * mib, "the import stays within the share");
        check(kv.range_on_device(row, int((written - 8 * mib) / row), int(written / row)), "the import's newest rows are on the device");
    }
    {
        // #241: a long prompt's plan raises the share of a buffer made with the decode share (set_share): its unwritten
        // pages come to the device, so the prompt's later chunks write and read every row on the device (16feb53a3 kept
        // the decode share: the rows past it were written to host pages, then read over PCIe by every later chunk)
        const size_t row = 4096;
        KvBuf kv(64 * mib, 64 * mib, true, 16 * mib);
        int len = 0;
        auto write = [&](int n) { kv.ensure_range_on_device(row, len, len + n, len); len += n; };
        while (size_t(len) * row < 8 * mib) write(int(2 * mib / row));
        kv.set_share(64 * mib, size_t(len) * row);
        check(kv.device_bytes() == kv.span, "a raised share brings the unwritten pages to the device - device " + std::to_string(kv.device_bytes() / mib) + " MB");
        while (size_t(len) * row < 64 * mib) write(int(8 * mib / row));
        check(!kv.any_host(), "after a raised share the whole prompt's rows are on the device (no row read over PCIe)");
        // its decode sets the decode share back: the unwritten pages leave the device now, the written ones stay
        // (kv_to_host moves those), and host pages stay a prefix of the written rows
        KvBuf kv2(64 * mib, 64 * mib, true, 64 * mib);
        len = 0;
        auto write2 = [&](int n) { kv2.ensure_range_on_device(row, len, len + n, len); len += n; };
        while (size_t(len) * row < 40 * mib) write2(int(8 * mib / row));
        kv2.set_share(16 * mib, size_t(len) * row);
        check(kv2.device_bytes() == 40 * mib, "a lowered share sends the unwritten pages to the host and keeps the written ones - device " +
                                              std::to_string(kv2.device_bytes() / mib) + " MB");
        check(kv2.host_is_prefix(size_t(len) * row), "a lowered share keeps host pages a prefix of the written rows");
        while (size_t(len) * row < 64 * mib) write2(4);
        check(kv2.host_is_prefix(size_t(len) * row) && kv2.device_bytes() <= 40 * mib, "decode past a lowered share keeps the prefix and gives no page more");
    }
    {
        // #267: a kept conversation's buffer, made with a share of its whole size, then grown for the next turn. That turn
        // is one chunk, so no plan raises the share later: grow() takes the share of the new size. With the old share
        // (32 MB here) every new row sent an old one to the host and the chunk read those over PCIe (14.3 s against 3.2 s).
        const size_t row = 4096;
        KvBuf kv(32 * mib, 64 * mib, true, 32 * mib);
        int len = 0;
        auto write = [&](int n) { kv.ensure_range_on_device(row, len, len + n, len); len += n; };
        write(int(24 * mib / row));
        const size_t before = kv.device_bytes();
        check(kv.grow(64 * mib, size_t(len) * row, 64 * mib), "#267: a kept buffer grows");
        check(kv.device_bytes() == before, "#267: growing maps no device page before a write");
        write(int(36 * mib / row));  // the resumed turn, one chunk
        check(kv.range_on_device(row, 0, len), "#267: after growth the kept rows and the new turn's rows are all on the device - device " +
                                               std::to_string(kv.device_bytes() / mib) + " MB of 60 MB written");
        // a share below the new size still bounds the device pages, with the oldest rows on the host
        KvBuf kv2(32 * mib, 64 * mib, true, 32 * mib);
        kv2.ensure_range_on_device(row, 0, int(32 * mib / row), 0);
        check(kv2.grow(64 * mib, 32 * mib, 48 * mib), "#267: a kept buffer grows with a smaller share");
        kv2.ensure_range_on_device(row, int(32 * mib / row), int(64 * mib / row), int(32 * mib / row));
        check(kv2.device_bytes() == 48 * mib && kv2.host_is_prefix(64 * mib), "#267: the new share bounds the device rows, oldest on the host - device " +
                                                                              std::to_string(kv2.device_bytes() / mib) + " MB");
        // a larger share left by an earlier prompt's plan does not outlive the growth
        KvBuf kv3(32 * mib, 64 * mib, true, 32 * mib);
        kv3.ensure_range_on_device(row, 0, int(8 * mib / row), 0);
        check(kv3.grow(64 * mib, 8 * mib, 16 * mib), "#267: a kept buffer grows with a share below its old one");
        for (int l = int(8 * mib / row); l < int(64 * mib / row); l += int(8 * mib / row)) kv3.ensure_range_on_device(row, l, l + int(8 * mib / row), l);
        check(kv3.device_bytes() == 16 * mib && kv3.host_is_prefix(64 * mib), "#267: the new share replaces a larger old one - device " +
                                                                              std::to_string(kv3.device_bytes() / mib) + " MB");
    }
    {
        // a share larger than what the device has free (an optimistic plan): writing forward past the free memory must
        // take the oldest device pages' room, not leave host pages after device ones (16feb53a3: the promotion failed and
        // the written rows stayed on the host behind device rows)
        cudaMemGetInfo(&fr, &tot);
        const size_t n = fr + 64 * mib, row = 4096;
        KvBuf kv(n, n, true, n);
        check(kv.any_host(), "a share above the free memory: unwritten pages on the host");
        int len = 0; bool prefix = true;
        while (size_t(len) * row + 8 * mib <= n) {
            kv.ensure_range_on_device(row, len, len + int(8 * mib / row), len); len += int(8 * mib / row);
            prefix = prefix && kv.host_is_prefix(size_t(len) * row) && kv.range_on_device(row, len - int(8 * mib / row), len);
        }
        check(prefix, "writing past the free memory keeps host pages first and the written range on the device");
    }
    {
        // more than the device can map: no exception, and no device page taken before a write
        cudaMemGetInfo(&fr, &tot);
        bool threw = false; size_t dev = 1;
        try { KvBuf kv(fr + 256 * mib, fr + 256 * mib, true); dev = kv.device_bytes(); } catch (const std::exception &) { threw = true; }
        check(!threw, "a buffer larger than free device memory does not fail");
        check(!threw && dev == 0, "and takes no device page before a write");
    }
    {
        // #241 round 3, the reporter's request: a fresh sequence's K/V buffers with the decode share (more than the card
        // has free beside its banks), then the next buffer the sequence allocates (the QSA indexer: ~16 MB a layer at a
        // 131072-row capacity). The old constructor mapped the share until the device was full and that allocation failed.
        cudaMemGetInfo(&fr, &tot);
        std::vector<std::unique_ptr<KvBuf>> kvs;
        for (int i = 0; i < 4; ++i) kvs.push_back(std::make_unique<KvBuf>(fr / 2, fr / 2, true, fr / 2));
        void * indexer = nullptr;
        const bool ok = cudaMalloc(&indexer, 176 * mib) == cudaSuccess;
        if (!ok) cudaGetLastError(); else cudaFree(indexer);
        size_t dev = 0; for (auto & k : kvs) dev += k->device_bytes();
        check(ok, "#241 round 3: after a fresh sequence's K/V buffers (share 2x free) the indexer's 176 MB still allocates - K/V device " +
                  std::to_string(dev / mib) + " MB of " + std::to_string(fr / mib) + " MB free");
        // its first decode rows: on the device, one page each
        for (auto & k : kvs) k->ensure_range_on_device(4096, 0, 31, 0);
        bool first = true; for (auto & k : kvs) first = first && k->range_on_device(4096, 0, 31) && k->device_bytes() == k->page;
        check(first, "the first written rows take one device page per buffer");
    }
    for (void * b : blocks) cudaFree(b);
    if (failures) { std::printf("%d failure(s)\n", failures); return 1; }
    std::printf("kv placement: ok\n");
    return 0;
}
