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
        split_k(2048, 248320, 1) != 1) {
        std::fputs("FITQ dense dispatch rules differ\n", stderr);
        return 1;
    }
}
