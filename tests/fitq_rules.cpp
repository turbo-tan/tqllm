#include "fitq_rules.hpp"

#include <cstdio>

using namespace tqllm::fitq;

int main() {
    if (prefill_tile(1) != 8 || prefill_tile(64) != 8 || prefill_tile(65) != 32 ||
        split_k(512, 2048, 1) != 1 || split_k(2048, 8192, 8) != 2 ||
        split_k(4096, 2048, 8) != 4 || split_k(4096, 2048, 9) != 1 ||
        split_k(2048, 248320, 1) != 1) {
        std::fputs("FITQ dense dispatch rules differ\n", stderr);
        return 1;
    }
}
