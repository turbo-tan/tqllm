# NemoChonk (Mistral 5 Nano 95B-A7B)

[Supported models](../SUPPORTED.md) / [Documentation](../README.md)

> **Status:** Validated on **NemoChonk-Nano-95B-A7B-Preview** only (**Flash 422B-A24B has not been tested**). Synthetic 3-format CPU/GPU/2-GPU parity, native `--mtp`, multimodal Pixtral vision (OCR, spatial shapes, multi-image, 1540×1540 max-res), and the full coherence gate (12/12 checks including 8.6K/30K needles, concurrent requests, tools, thinking, and sampled `--mtp`) pass on 2x RTX 3090 (`mistralai/NemoChonk-Nano-95B-A7B-Preview`).

## Overview

NemoChonk is Mistral's hybrid linear-recurrent + sparse-attention Latent Shortcut MoE architecture (`mistralai/NemoChonk-Nano-95B-A7B-Preview`):

- **Hybrid trunk (40 paired blocks / 72 Megatron entries for Nano 95B)**:
  - **32 Gated DeltaProduct (GDP)** layers (`H=24`, `D_k=128`, `D_v=64`, `R=3` Householder updates, causal `conv1d k=4`, Mamba-2 gate + per-head RMSNorm). Total FP32 recurrent state across all 32 layers is **30.2 MiB**.
  - **8 DSA NoPE Sparse MQA** layers (`n_head=16`, `n_kv_head=1`, `head_dim=256`, NoPE, Lightning Indexer `h=4, d=128, top_k=2048` with BF16 K/V + BF16 indexer K, coalesced multi-token indexer scoring, multi-block parallel 3-pass radix top-K for `seq_len > 16K`, tiled indexer score scratch, and shared-KV Split-K `16x256` MQA). Total KV + indexer cache is **0.31 GiB @ 32K** and **1.25 GiB @ 128K**.
  - **4 Dense FFN** layers (`hidden_dim=12288`) + **28 Latent Shortcut MoE** layers (`512` routed experts top-10, `latent_dim=768`, `expert_ff=4096`, 2 projections `up`/`down` with clamped squared-ReLU `(16 * tanh(relu(x) / 16))^2`, 1 shared expert, `NORMALIZED_SIGMOID` + `router_biases` + `routed_scale=3.16`).
- **3-stream Wide Residual**: weighted read + RMSNorm, diagonal retention write (`mix @ S + w_write * update`).
- **Native Multi-Token Prediction (default ON; opt out with `--no-mtp`)**: embedded 1-layer DSA + Latent Shortcut MoE drafter (enabled automatically whenever the checkpoint embeds MTP weights; `--mtp` stays accepted, `--no-mtp` opts out, both together are refused; supported across HF safetensors, Maya-L GGUF, and canonical `llama.cpp` GGUF on single-GPU and `--split layer`, greedy and sampled; adaptive draft depth `1..4` with softmax-confidence early-stop, override fixed depth with `--draft-max N`).
- **Multimodal Vision (Pixtral ViT + PatchMerger)**: native-resolution 30-layer Pixtral ViT (`D=2048`, `FF=6144`, `H=16`, patch 14, 2D interleaved RoPE, SwiGLU) + `pre_mm_projector_norm` + 2x2 PatchMerger + bias-free GELU-tanh adapter + `[IMG_BREAK]` / `[IMG_END]` sentinels (up to 1540px / 3080 tokens per image). Loaded automatically from official HF folders (or explicitly via `--mmproj` for clip GGUF). Zero idle VRAM: layers stream one at a time from OS page cache and free all scratch buffers when encoding returns; `tqserve` caches encoded image embeddings in a host-RAM LRU cache sized from post-load spare host RAM (`--vision-cache-mb N|auto`, `0` off) so multi-turn conversations skip redundant ViT re-encoding; prompt image embeddings stay in host RAM (`mm_img_host`, 0 VRAM) and large images borrow/return expert banks via `lend_device_memory()`. Supported on single-GPU, `--split layer`, and default MTP.
- **Prompt Prefix Cache**: zero-VRAM host-RAM snapshots of GDP recurrent states + MTP `h_prev_last` (`live` + end-of-prompt `snap` + last `[/INST]` `anchor` + system/tools `[INST]` `sys`), with in-place DSA KV reuse and image-span key verification (`image_cache_key.hpp`), across single-GPU and `--split layer` (with or without `--mtp`).
- **Tekken v15 tokenizer (`tekken-num3`)**: 262,144 vocab with right-to-left 3-digit grouping and Mistral special tokens (`[THINK]`, `[/THINK]`, `[TOOL_CALLS]`, `[ARGS]`, `[IMG]`, `[IMG_BREAK]`, `[IMG_END]`).

## Checkpoint formats

All three lossless / standard formats are wired into the engine (3-format synthetic parity verified; official HF 95B folder verified live on 2x RTX 3090):

1. **Official Mistral HF consolidated folder** (`mistralai/NemoChonk-Nano-95B-A7B-Preview`, 63.3 GB): pass the folder path directly to `tqserve` or `nemochonk-ref` (`params.json` + `tekken.json` + `consolidated.safetensors` or `consolidated.safetensors.index.json` with all referenced shards). Routed MXFP4 experts stay compressed and are repacked lazily per expert from Mistral interleaved nibbles to `GGML_MXFP4` split-half.
2. **Maya-L lossless GGUF** (`peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF`): raw Megatron tensor layout (`layers.0..71.*`), normalized automatically on load.
3. **Standard `llama.cpp` GGUF** (`PR #35028` / `blk.0..39.*`, e.g. MXFP4, K-quants, IQ): canonical 40-block GGUF layout.

## Running on 2x RTX 3090 (48 GiB VRAM) + 128 GiB RAM

With `--split layer`, `tqllm` balances the 40 blocks across both GPUs, keeps `token_embd.weight` host-resident, fills spare VRAM with hot routed-expert banks (`MixedExpertCache`), caches cold routed experts in pinned host RAM (`HostExpertTier`), and overlaps cold-expert CPU execution (`HostTierCpuExec` with `ClampedReluSqr`) behind the mixer + shared expert via Shortcut-MoE routing. Large prefills run in 1024-token chunks with disjoint-phase activation scratch, double-buffered slot uploads, async CPU-lane cold offload, and double-buffered transient GPU scratch waves (0 VRAM bank evictions); 100%-resident (`E/E`) MoE layers take a zero-sync GPU routing fast path (`moe_dedup_maps`):

```bash
# Terminal 1 (rank 0, GPU 0, serves OpenAI API on port 8080; MTP drafts by default, add --no-mtp to disable)
CUDA_VISIBLE_DEVICES=0 ./build/tqserve \
  --model /path/to/NemoChonk-Nano-95B-A7B-Preview \
  --split layer --tp-rank 0 --tp-world 2 --tp-port 29600 \
  --context 32768 --host 0.0.0.0 --port 8080

# Terminal 2 (rank 1, GPU 1, follower)
CUDA_VISIBLE_DEVICES=1 ./build/tqserve \
  --model /path/to/NemoChonk-Nano-95B-A7B-Preview \
  --split layer --tp-rank 1 --tp-world 2 --tp-peer 127.0.0.1 --tp-port 29600 \
  --context 32768
```

## CPU reference & schema check

```bash
./build/nemochonk-ref --model /path/to/NemoChonk-Nano-95B-A7B-Preview --schema-only --ctx 65536
```
