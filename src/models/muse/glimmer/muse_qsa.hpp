#pragma once
// QSA (sparse attention with a trained indexer) for Muse Glimmer's 13 global layers: what Muse adds to the shared component in
// src/formats/kv (qsa_select.cuh selects, kv_qsa.cuh attends): the indexer weights of a layer, its projections and the
// output gate. Shape of tamanekokoro/Muse-Glimmer-1.5-30B-QSA-Indexer: blocks of 4 positions, 4 heads x 128, RoPE on 64
// dims with theta 1e7; block keys pool the projected pre-attention-norm input of the layer.
// Tensors (names and split as in Flash-Next files): blk.N.indexer.{q_proj [512, hidden], k_proj [128, hidden]}.weight and
// blk.N.indexer.{q_norm, k_norm}.weight [128] with the checkpoint's 1 + w folded.
//
// DEBUG STUDY (#324), not the product path: opened only by TQLLM_DEBUG=muse_qsa:FILE, one GPU, one slot, BF16 K/V, no
// drafter, no graph capture. tools/muse_qsa_study.cpp drives it through muse_qsa_study().
#include "muse_qsa_shares.hpp"
#include "qsa_select.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <map>
#include <memory>
#include <set>
#include <vector>

namespace tqllm {

// Which positions a global layer attends to. Recent: the last `budget` positions; HeadRecent: the first 64 and the last
// budget - 64 (a baseline that keeps the attention sink at the start of the text).
enum class MuseQsaPick { Dense, Indexer, Recent, HeadRecent };

struct MuseQsaStudy {
    MuseQsaPick pick = MuseQsaPick::Dense;
    int budget = 2048;                // positions; rows that see no more than this stay dense
    std::set<uint32_t> mass_pos;      // query positions to record while attention is dense
    std::vector<int> mass_budgets;
    std::vector<MuseQsaMass> mass;
};
MuseQsaStudy & muse_qsa_study();

}  // namespace tqllm
