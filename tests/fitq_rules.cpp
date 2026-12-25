#include "fitq_rules.hpp"

#include <cstdio>

using namespace tqllm::fitq;

int main() {
    if (prefill_tile(1) != 8 || prefill_tile(8) != 8 || prefill_tile(9) != 32 ||
        prefill_tile(64) != 32 || prefill_tile(65) != 32 ||
        i8_chunk_size(16, 65536) != kMaxGridY || i8_chunk_size(16, 65535) != 65535 ||
        i8_chunk_size(16, 128) != 128 || i8_chunk_size(4096, 8192) != 4096 ||
        i8_chunk_size(248320, 128) != 67 || i8_chunk_size(500000, 128) != 64 ||
        split_k(512, 2048, 1) != 1 || split_k(2048, 8192, 8) != 2 ||
        split_k(4096, 2048, 8) != 4 || split_k(4096, 2048, 9) != 1 ||
        split_k(2048, 248320, 1) != 1 ||
        !act_in_registers(5120, 128) || act_in_registers(6144, 128) ||
        act_in_registers(1024, 256) || act_in_registers(144, 16)) {
        std::fputs("FITQ dense dispatch rules differ\n", stderr);
        return 1;
    }
    for (int rows : {128, 2048, 8192, 16384}) {
        for (int cols : {1024, 2048, 4096, 8192}) {
            for (bool plain8 : {false, true}) {
                for (bool rot_out_one : {false, true}) {
                    for (bool shared : {false, true}) {
                        size_t prev = 0;
                        for (int n = 1; n <= 64; ++n) {
                            const size_t exact = exact_mma_workspace_bytes(rows, cols, n, plain8, true, rot_out_one, shared);
                            const size_t bound = dense_mma_workspace_bytes(rows, cols, n, plain8, true, rot_out_one, shared);
                            if (bound < exact || bound < prev) {
                                std::fprintf(stderr, "FITQ workspace non-monotonic at r=%d c=%d n=%d p8=%d ro1=%d sh=%d\n",
                                             rows, cols, n, int(plain8), int(rot_out_one), int(shared));
                                return 1;
                            }
                            prev = bound;
                        }
                    }
                }
            }
        }
    }

    // FITQ 2.0 pure dispatch & workspace rules (dense split-K, fused rot_out=1, routed down splits=2, wide128).
    if (v2_split_k(5632, 262144, 1) != 1 || v2_split_k(5632, 16512, 8) != 1 ||
        v2_split_k(5632, 16384, 8) != 2 || v2_split_k(5632, 15360, 4) != 2 ||
        v2_split_k(5632, 8320, 1) != 2 || v2_split_k(2048, 8320, 1) != 1 ||
        v2_split_k(5632, 8192, 4) != 4 || v2_split_k(5632, 2048, 4) != 8 ||
        v2_split_k(2048, 2048, 4) != 2 || v2_split_k(1024, 2048, 4) != 1 ||
        v2_split_k(5632, 2048, 9) != 1 ||
        v2_decode_splits(1536, 7168, 352, 1) != 2 || v2_decode_splits(1536, 7168, 352, 2) != 2 ||
        v2_decode_splits(2048, 4096, 128, 1) != 2 || v2_decode_splits(2176, 4096, 128, 1) != 1 ||
        v2_decode_splits(7168, 1536, 48, 1) != 1 || v2_decode_splits(512, 1536, 32, 1) != 2 ||
        v2_decode_splits(512, 1536, 33, 1) != 1 || v2_decode_splits(512, 512, 1, 1) != 1 ||
        v2_expert_flat_extra_bytes(1536, 7168, 352, 1) != size_t(2) * 352u * 1536u * sizeof(float) ||
        v2_expert_flat_extra_bytes(1536, 7168, 352, 2) != size_t(4) * 352u * 1536u * sizeof(float) ||
        v2_expert_flat_extra_bytes(7168, 1536, 352, 1) != size_t(352) * 7168u * sizeof(float) ||
        !v2_plan_uses_fused(plan_v2_dense_mma(262144, 5632, 4), 7u) ||
        v2_plan_uses_fused(plan_v2_dense_mma(262144, 5632, 4), 7u | (7u << 8)) ||
        v2_plan_uses_fused(plan_v2_dense_mma(15360, 5632, 4), 7u) ||
        !v2_plan_uses_fused(plan_v2_dense_mma(15360, 5632, 9), 7u | (7u << 8)) ||
        v2_exact_workspace_bytes(262144, 5632, 8, true, 7u) != 0u ||
        v2_exact_workspace_bytes(262144, 5632, 8, true, 7u | (7u << 8)) == 0u ||
        v2_use_dense_wide128(63, true) || !v2_use_dense_wide128(64, true) || v2_use_dense_wide128(512, false) ||
        v2_use_grouped_wide128(47, 1, true) || !v2_use_grouped_wide128(48, 1, true) || v2_use_grouped_wide128(128, 1, false)) {
        std::fputs("FITQ 2.0 dispatch rules differ\n", stderr);
        return 1;
    }
    for (int rows : {128, 2048, 8320, 16512}) {
        for (int cols : {512, 2048, 4096, 5632}) {
            for (uint32_t layout : {7u, 7u | (7u << 8)}) {
                for (bool shared : {false, true}) {
                    size_t prev = 0;
                    for (int n : {1, 2, 4, 7, 8, 9, 32, 64, 512, 1024}) {
                        const size_t exact = v2_exact_workspace_bytes(rows, cols, n, shared, layout);
                        const size_t bound = v2_dense_workspace_bytes(rows, cols, n, shared, layout);
                        if (bound < exact || bound < prev) {
                            std::fprintf(stderr, "FITQ 2.0 workspace non-monotonic at r=%d c=%d n=%d lay=%u sh=%d\n",
                                         rows, cols, n, layout, int(shared));
                            return 1;
                        }
                        prev = bound;
                    }
                }
            }
        }
    }
    return 0;
}
