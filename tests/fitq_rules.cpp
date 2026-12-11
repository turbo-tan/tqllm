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
}
