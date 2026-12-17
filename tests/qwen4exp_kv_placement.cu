// #241 (16 GB card, 3.3.0 decode 248 -> 35 tok/s): attention K/V pages must follow the memory plan's share, not a fixed
// free-memory floor. The test fills the device until about 600 MB is free (a 16 GB card after its expert banks), then
// asks for a K/V buffer whose plan share is 64 MB: every page must land on the device. 3.3.0 put all of them in host
// memory (free < 1 GB). It also checks the share bounds the device pages (the rest on the host, no cliff), and that a
// buffer bigger than what the device can map spills page by page instead of failing.
#include "fn_state.hpp"
#include <cuda_runtime.h>
#include <cstdio>
#include <string>
#include <vector>

static int failures = 0;
static void check(bool ok, const std::string & what) { if (!ok) { std::printf("FAIL %s\n", what.c_str()); ++failures; } }

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) { std::printf("SKIP no CUDA device\n"); return 77; }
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
        check(kv.device_bytes() == kv.span, "#241: with ~600 MB free, a 64 MB plan share is all on the device (3.3.0: all host) - device " +
                                             std::to_string(kv.device_bytes() / mib) + " MB of " + std::to_string(kv.span / mib));
    }
    {
        KvBuf kv(64 * mib, 128 * mib, true, 32 * mib);  // reserves room to grow to 128 MB
        check(kv.device_bytes() <= 32 * mib && kv.device_bytes() + kv.page > 32 * mib,
              "a 32 MB share keeps about 32 MB on the device and the rest on the host - device " + std::to_string(kv.device_bytes() / mib) + " MB");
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
        check(kv.host_is_prefix(written), "an import past the share keeps host pages first (constructor layout: device first)");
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
        // a share larger than what the device has free (an optimistic plan): the constructor spills the pages past the
        // free memory to the host; writing forward into them must take the oldest device pages' room, not leave host pages
        // after device ones (16feb53a3: the promotion failed and the written rows stayed on the host behind device rows)
        cudaMemGetInfo(&fr, &tot);
        const size_t n = fr + 64 * mib, row = 4096;
        KvBuf kv(n, n, true, n);
        check(kv.any_host(), "a share above the free memory spills the tail to the host");
        int len = 0; bool prefix = true;
        while (size_t(len) * row + 8 * mib <= n) {
            kv.ensure_range_on_device(row, len, len + int(8 * mib / row), len); len += int(8 * mib / row);
            prefix = prefix && kv.host_is_prefix(size_t(len) * row) && kv.range_on_device(row, len - int(8 * mib / row), len);
        }
        check(prefix, "writing past the free memory keeps host pages first and the written range on the device");
    }
    {
        // more than the device can map: spills to the host page by page, no exception
        cudaMemGetInfo(&fr, &tot);
        bool threw = false; size_t dev = 0, span = 0;
        try { KvBuf kv(fr + 256 * mib, fr + 256 * mib, true); dev = kv.device_bytes(); span = kv.span; } catch (const std::exception &) { threw = true; }
        check(!threw, "a buffer larger than free device memory spills to the host instead of failing");
        check(!threw && dev > 0 && dev < span, "spill is partial: some pages on the device, the rest on the host");
    }
    for (void * b : blocks) cudaFree(b);
    if (failures) { std::printf("%d failure(s)\n", failures); return 1; }
    std::printf("kv placement: ok\n");
    return 0;
}
