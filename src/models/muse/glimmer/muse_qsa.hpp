#pragma once
// QSA (sparse attention with a trained indexer) for Muse Glimmer's 13 global layers, on the shared component in
// src/formats/kv: qsa_select.cuh selects, qsa_gather_rows copies the picked K/V rows, and Muse's own decode attention
// (muse_kernels.cuh) reads the compact copy, in whatever K/V format the cache has. Opt-in: --qsa-from N.
// The prompt is read with dense attention; decode and verify rows that see at least N keys (and more than the budget)
// attend to the indexer's picks. Approximate: the text can differ from dense attention.
// Draft trees: a node's candidates are the committed keys and its own ancestors, and its keys join the indexer only when it
// is accepted, so a node reads what the one-token step at its place reads.
// Shape of tamanekokoro/Muse-Glimmer-1.5-30B-QSA-Indexer: blocks of 4 positions, 4 heads x 128, RoPE on 64 dims with
// theta 1e7; block keys pool the projected pre-attention-norm input of the layer.
// Tensors (names and split as in Flash-Next files): blk.N.indexer.{q_proj [512, hidden], k_proj [128, hidden]}.weight and
// blk.N.indexer.{q_norm, k_norm}.weight [128] with the checkpoint's 1 + w folded.
#include <algorithm>
#include <cstdint>

namespace tqllm {

// Which rows of one block of tokens are sparse, and what a sparse row reads.
struct MuseQsaRule {
    static constexpr int kRatio = 4;
    int from = 0;       // --qsa-from; 0: every row dense
    int budget = 4092;  // positions picked in whole blocks
    // The row's own incomplete block comes on top; its picks fill the width exactly once the row sees that many keys.
    int width() const { return budget + kRatio - 1; }
    int first_sparse() const { return std::max(from, width()); }  // keys a row must see, its own included
    // bit i: row i of a block of n <= 32 tokens at pos is sparse. depth: the rows' tree depths (null: a chain)
    uint32_t sparse_rows(int pos, int n, bool prompt, const int * depth = nullptr) const {
        uint32_t rows = 0;
        for (int i = 0; from > 0 && !prompt && i < n; ++i)
            if (pos + (depth ? depth[i] : i) + 1 >= first_sparse()) rows |= 1u << i;
        return rows;
    }
};

// Debug (tools/muse_qsa_study.cpp): from >= 0 replaces the engine's rule from the next step on.
MuseQsaRule & muse_qsa_override();

}  // namespace tqllm
