#pragma once
// DFlash2 drafter kernels on MLX shared by the Metal engines (Qwen: src/backends/metal/dflash.cpp; Inkling-2:
// src/models/inkling2/loop/inkling2_mlx_draft.cpp): the grouped two-tap dynamic convolution, the top-16 candidates and
// the selector's greedy walk.
#include <mlx/mlx.h>
#include <array>
#include <cstdint>
#include <optional>
#include <utility>

namespace tqllm::mlx_backend {
// side 0: input taps of the block, side 1: output taps; with a residual, returns bf(residual + conv)
mlx::core::array dflash_conv(const mlx::core::array& input,const mlx::core::array& dynamic,
                            const mlx::core::array& base,int group,int side,
                            const std::optional<mlx::core::array>& residual=std::nullopt);
mlx::core::array dflash_select(const mlx::core::array& mapped,const mlx::core::array& unary,
    const mlx::core::array& gate,const mlx::core::array& successors,
    const mlx::core::array& predecessors,uint32_t anchor,int count);
// the same selection from an anchor id already on the GPU (uint32 scalar)
mlx::core::array dflash_select(const mlx::core::array& mapped,const mlx::core::array& unary,
    const mlx::core::array& gate,const mlx::core::array& successors,
    const mlx::core::array& predecessors,const mlx::core::array& anchor,int count);
// best-first draft tree on the GPU (one simdgroup, zero host sync): builds `nodes` total rows (row 0 = anchor,
// rows 1..nodes-1 = best-first expansion over the 7-depth top-16 lattice, up to `children` per node, temperature `tau`,
// edge weight `edge`). Returns {tokens [nodes] uint32, parents [nodes] int32, depths [nodes] int32,
// anc_node [nodes, 8] int32 (ancestor row index per depth 0..7, or -1), conv_p [nodes, 3] int32}.
std::array<mlx::core::array,5> dflash_select_tree(const mlx::core::array& mapped,const mlx::core::array& unary,
    const mlx::core::array& gate,const mlx::core::array& successors,
    const mlx::core::array& predecessors,const mlx::core::array& anchor,
    int nodes,int children=2,float tau=1.0f,float edge=1.0f);
// Fast path reading successor_table [V, 256] BF16 directly from tail [7, 16] candidates (zero concat / take / cast).
// path_lp, when given, receives the log chance of every row's path [nodes] float32; the rows are in falling order of it
std::array<mlx::core::array,5> dflash_select_tree_fast(const mlx::core::array& mapped_tail,const mlx::core::array& unary_tail,
    const mlx::core::array& gate_tail,const mlx::core::array& successor_table,
    const mlx::core::array& predecessors,const mlx::core::array& anchor,
    int nodes,int children=2,float tau=1.0f,float edge=1.0f,mlx::core::array* path_lp=nullptr);
// the 16 largest logits per row in [0, limit) (limit == 0: all columns), largest first (ties: lower column first):
// {column ids (uint32), values (float32)} [rows, 16]; reads logits directly in float32 / bfloat16 / float16 without copying
std::pair<mlx::core::array,mlx::core::array> dflash_top16(const mlx::core::array& logits,int limit=0);
// Fused DFlash2 commit K/V (per-head RMSNorm + NeoX RoPE -> [1, G, m, 128] BF16) and Q/K/V split
std::pair<mlx::core::array,mlx::core::array> dflash_kv_heads(const mlx::core::array& kv,const mlx::core::array& k_norm,
    int G,const mlx::core::array& pos,float eps,float theta);
std::pair<mlx::core::array,mlx::core::array> dflash_kv_heads(const mlx::core::array& kv,const mlx::core::array& k_norm,
    int G,int pos,float eps,float theta);
std::array<mlx::core::array,3> dflash_qkv_heads(const mlx::core::array& qkv,const mlx::core::array& q_norm,
    const mlx::core::array& k_norm,int H,int G,const mlx::core::array& pos,float eps,float theta);
std::array<mlx::core::array,3> dflash_qkv_heads(const mlx::core::array& qkv,const mlx::core::array& q_norm,
    const mlx::core::array& k_norm,int H,int G,int pos,float eps,float theta);
// Fused DFlash2 SwiGLU: gu [n, 2*I] -> act [n, I] BF16
mlx::core::array dflash_swiglu(const mlx::core::array& gu,int I);
}  // namespace tqllm::mlx_backend
