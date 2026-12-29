# NemoChonk (Mistral 5 Nano 95B-A7B & Flash 422B-A24B)

[Supported models](../SUPPORTED.md) / [Documentation](../README.md)

> **Status:** Validated end-to-end on both **NemoChonk-Nano-95B-A7B-Preview** (official HF consolidated folder, 63.3 GiB) and **NemoChonk-Flash-422B-A24B-Preview** (`MXFP4_MOE` GGUF + BF16 `pixtral` `mmproj`, 227 GiB) on 2x RTX 3090 (48 GiB VRAM) + 128 GiB RAM. Synthetic 3-format CPU/GPU/2-GPU parity, Flash 4-D GGUF + post-attention MTP + 2100t super-window parity, multimodal Pixtral vision (OCR, spatial shapes, multi-image, 1540x1540 max-res), and the full coherence gate (12/12 checks including 8.6K/30K/32K/80K needles, concurrent requests, tools, thinking, and sampled MTP) pass.

## Overview

NemoChonk is Mistral's hybrid linear-recurrent + sparse-attention Latent Shortcut MoE architecture:

- **Nano 95B-A7B (`40` paired blocks / `72` Megatron entries, `hidden=3072`, `vocab=262144`)**:
  - **32 Gated DeltaProduct (GDP)** layers (`H=24`, `D_k=128`, `D_v=64`, `R=3` Householder updates, causal `conv1d k=4`, Mamba-2 gate + per-head RMSNorm; **30.2 MiB** FP32 recurrent state).
  - **8 DSA NoPE Sparse MQA** layers (`n_head=16`, `n_kv_head=1`, `head_dim=256`, Lightning Indexer `h=4, d=128, top_k=2048` with BF16 K/V + BF16 indexer K, coalesced `128x4` indexer scoring, multi-block 3-pass radix top-K for `seq_len > 16K` and `seq_len > 4K` during decode/verify at `n <= 8` when `--context > 4096`, and shared-KV Split-K `16x256` MQA; **0.31 GiB** KV + indexer cache @ 32K, **1.25 GiB** @ 128K).
  - **4 Dense FFN** (`12288`) + **28 Latent Shortcut MoE** layers (`512` routed experts top-10, `latent_dim=768`, `expert_ff=4096`, 2 projections `up`/`down` with clamped squared-ReLU `(16 * tanh(relu(x) / 16))^2`, 1 shared expert, `NORMALIZED_SIGMOID` + `router_biases` in `score` space + `routed_scale=3.16`).
- **Flash 422B-A24B (`52` paired blocks / `92` Megatron entries, `hidden=5632`, `vocab=262144`)**:
  - **40 Gated DeltaProduct (GDP)** layers (`H=40`, `D_k=128`, `D_v=64`, `R=3`, `decay_min=-20.0`; **62.9 MiB** FP32 recurrent state).
  - **12 DSA NoPE Sparse MQA** layers (`n_head=32`, `n_kv_head=1`, `head_dim=256`, Lightning Indexer `h=8, d=128, top_k=2048`, coalesced `128x8` indexer scoring, and 2-group shared-KV Split-K `32x256` MQA; **0.94 GiB** KV + indexer cache @ 64K, **1.88 GiB** @ 128K).
  - **4 Dense FFN** (`22528`) + **36 Latent Shortcut MoE** layers (`512` routed experts top-10, `latent_dim=1536`, `expert_ff=7168`, `router_biases` in `logit` space, `11.16 MiB/expert` in MXFP4, `200.8 GiB` total trunk routed experts + `5.58 GiB` MTP experts).
- **3-stream Wide Residual**: weighted read + RMSNorm, diagonal retention write (`mix @ S + w_write * update`).
- **Native Multi-Token Prediction (default ON; opt out with `--no-mtp`)**: embedded 1-layer DSA + MoE drafter (pre-attention Shortcut-MoE on Nano, post-attention MoE on Flash; enabled automatically whenever MTP weights are present; `--mtp` stays accepted, `--no-mtp` opts out, both together are refused; supported across HF safetensors, Maya-L GGUF, and canonical `llama.cpp` GGUF on single-GPU and `--split layer`, greedy and sampled; adaptive draft depth `1..7` on full-RAM with per-step softmax early-stop and `0..6` under NVMe spill with cumulative joint-probability gating, override fixed depth with `--draft-max N`). Prefill and live-resume catchup run MTP in a **KV-only fast path** (populating K/V/indexer-K while skipping MQA, top-K, and MoE projections).
- **Multimodal Vision (Pixtral ViT + PatchMerger)**: native-resolution 30-layer Pixtral ViT (`D=2048`, `FF=6144`, `H=16`, patch 14, 2D interleaved RoPE, SwiGLU) + `pre_mm_projector_norm` + 2x2 PatchMerger + bias-free GELU-tanh adapter + `[IMG_BREAK]` / `[IMG_END]` sentinels (up to 1540px / 3080 tokens per image). Loaded automatically from official HF folders or via `--mmproj` for both `nemochonk_pixtral` and `llama.cpp` `pixtral` PatchMerger clip GGUFs (supporting external `[IMG_END]` token embedding fallback). Zero idle VRAM: layers stream one at a time from OS page cache and free all scratch buffers when encoding returns; `tqserve` caches encoded image embeddings in a host-RAM LRU cache sized from post-load spare host RAM (`--vision-cache-mb N|auto`, `0` off) so multi-turn conversations skip redundant ViT re-encoding; prompt image embeddings stay in host RAM (`mm_img_host`, 0 VRAM) and large images borrow/return expert banks via `lend_device_memory()`. Supported on single-GPU, `--split layer`, and default MTP.
- **Prompt Prefix Cache**: zero-VRAM host-RAM snapshots of GDP recurrent states + MTP `h_prev_last` (`live` + end-of-prompt `snap` + last `[/INST]` `anchor` + system/tools `[INST]` `sys`), with in-place DSA KV reuse and image-span key verification (`image_cache_key.hpp`), across single-GPU and `--split layer` (with or without `--mtp`).
- **Tekken v15 tokenizer (`tekken-num3`)**: 262,144 vocab with right-to-left 3-digit grouping and Mistral special tokens (`[THINK]`, `[/THINK]`, `[TOOL_CALLS]`, `[ARGS]`, `[IMG]`, `[IMG_BREAK]`, `[IMG_END]`).

## Checkpoint formats

All three lossless / standard formats are wired into the engine (3-format synthetic parity verified; Nano 95B official HF folder and Flash 422B `MXFP4_MOE` GGUF + `mmproj` verified live on 2x RTX 3090):

1. **Official Mistral HF consolidated folder** (`mistralai/NemoChonk-Nano-95B-A7B-Preview`, 63.3 GiB; `mistralai/NemoChonk-Flash-422B-A24B-Preview`, 241 GiB): pass the folder path directly to `tqserve` or `nemochonk-ref` (`params.json` + `tekken.json` + `consolidated.safetensors` or `consolidated.safetensors.index.json` with all referenced shards). Routed MXFP4 experts stay compressed and are repacked lazily per expert from Mistral interleaved nibbles to `GGML_MXFP4` split-half.
2. **Maya-L lossless GGUF** (`peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF`): raw Megatron tensor layout (`layers.0..71.*`), normalized automatically on load.
3. **Standard `llama.cpp` GGUF** (`blk.0..39.*` for Nano, `blk.0..51.*` + `blk.52.nextn.*` for Flash, e.g. `lmstudio-community/NemoChonk-Flash-422B-A24B-Preview-GGUF` `MXFP4_MOE`, `ggml-org` `MXFP4` / `IQ2_M`, K-quants, IQ; including 4-D trailing-singleton expert stacks `[L, F, E, 1]` and `Q8_0` dense row-fusion): canonical block GGUF layout.

tqLLM also reads its own TQX files of the Nano (NVIDIA, 3.9.0): [TQX_M](https://huggingface.co/YTan2000/NemoChonk-Nano-95B-A7B-TQX) has 28.5 GiB, with a bit rate
for every expert. It runs on one RTX 3090, with part of the experts in system memory, or on two cards with `--split layer`.

## Running on 2x RTX 3090 (48 GiB VRAM) + 128 GiB RAM

With `--split layer`, `tqllm` automatically runs **in-process across local GPUs (no NCCL or `--tp-*` flags needed; explicit `--tp-rank`/`--tp-world` still selects multi-process NCCL/TCP for multi-node)**, balances blocks across both GPUs, keeps `token_embd.weight` host-resident, maps KV lazily via CUDA VMM starting at 16K rows (growing in 16K steps when `--context > 16384`), unions GDP/DSA mixer scratch and omits permanent FP16 dequant / `input_bf16` scratch when dense mats do not need them, fills spare VRAM with hot routed-expert banks (`MixedExpertCache`), caches cold routed experts in pinned host RAM (`HostExpertTier` with deficit class weighting, 2 MiB THP + `cudaHostRegister` on Linux, and `O_DIRECT` / page-cache discard when experts exceed RAM), calibrates actual PCIe H2D / host DDR / CPU kernel bandwidth once at load, and overlaps cold-expert CPU execution (`HostTierCpuExec` with `ClampedReluSqr`) behind the mixer + shared expert via Shortcut-MoE routing:

- **Full-RAM models (Nano 95B on 128 GiB RAM)**: chunked 1024-token prefill with disjoint-phase activation scratch, double-buffered slot uploads, async CPU-lane cold offload, double-buffered (`8+8`) transient GPU scratch waves (0 VRAM bank evictions), double-buffered Ampere+ MXFP4 grouped expert GEMM (`mma.m16n8k16` with active-tile compaction), zero-sync `E/E` full-bank GPU routing (`moe_dedup_maps`), and full 2-GPU chunk pipelining (**~2,031 tok/s** 80K prefill, **~83-89 tok/s** 80K cached decode @ 400K context).
- **NVMe-spilling models (Flash 422B `MXFP4_MOE` on 48 GiB VRAM + 128 GiB RAM)**: adaptive 512-token chunks (`hidden > 4096`), **layer-outer super-window prefill** up to 32,768 tokens (keeping small/medium windows in VRAM when free VRAM allows, otherwise using temporary `cudaHostRegister` on Linux or a double-buffered pinned host-stream staging ring with async H2D/D2H ping-pong via `streams_alt` and transiently borrowed FP16 dequant / external GPU scratch), **3-stage async NVMe || RAM || PCIe || GPU pipelining** (`HostExpertTier::ReadIntoJob` with deferred admission, parallel multi-part `O_DIRECT` `ReadPool`, and row-major bypass for GPU-only waves), and double-buffered Ampere+ MXFP4 grouped expert GEMM with active-tile compaction (**~207 tok/s** @ 4K, **~299 tok/s** @ 8.6K, **~378 tok/s** @ 32K), streaming NVMe decode co-execution (`take_ready_cpu_lane_misses`) with a column-major sparse AVX2+FMA MXFP4 CPU lane (4-row unrolled up-projection, fused L1D `ClampedReluSqr`, zero-skipping sparse down-projection, and transparent GPU col<->row transpose on H2D/D2H copy streams), prioritized MTP residency + cluster-synced NVMe-aware cumulative joint-probability thresholds (up to depth 6), and peer-wait deferred async promotions (**~13.6-14.3 tok/s** warm decode with MTP ON at 70-79% acceptance, **~13.2-14.1 tok/s** with `--no-mtp`, up to 131K+ context).

```bash
# Single-process 2-GPU --split layer (auto-detects local GPUs, no NCCL or --tp-* flags needed)
# Nano 95B (official HF folder, 400K context; MTP & vision auto-load, add --no-mtp to disable MTP)
./build/tqserve \
  --model /path/to/NemoChonk-Nano-95B-A7B-Preview \
  --split layer --context 400000 --host 0.0.0.0 --port 8080

# Flash 422B (MXFP4_MOE multi-shard GGUF + BF16 mmproj, 65K-131K context)
./build/tqserve \
  --model /path/to/NemoChonk-Flash-422B-A24B-Preview-MXFP4_MOE-00001-of-00007.gguf \
  --mmproj /path/to/mmproj-NemoChonk-Flash-422B-A24B-Preview-BF16.gguf \
  --split layer --context 65536 --host 0.0.0.0 --port 8080

# Multi-process / multi-node --split layer (explicit --tp-rank / --tp-world over NCCL/TCP):
# Terminal 1 (rank 0, GPU 0)
CUDA_VISIBLE_DEVICES=0 ./build/tqserve \
  --model /path/to/NemoChonk-Flash-422B-A24B-Preview-MXFP4_MOE-00001-of-00007.gguf \
  --mmproj /path/to/mmproj-NemoChonk-Flash-422B-A24B-Preview-BF16.gguf \
  --split layer --tp-rank 0 --tp-world 2 --tp-port 29600 \
  --context 65536 --host 0.0.0.0 --port 8080
# Terminal 2 (rank 1, GPU 1)
CUDA_VISIBLE_DEVICES=1 ./build/tqserve \
  --model /path/to/NemoChonk-Flash-422B-A24B-Preview-MXFP4_MOE-00001-of-00007.gguf \
  --split layer --tp-rank 1 --tp-world 2 --tp-peer <rank0-ip> --tp-port 29600 \
  --context 65536
```

## Repeatable text at temperature 0

A step that checks drafted tokens computes each row as a single-token step would, bit for bit. With every expert in VRAM the
greedy answer is therefore the same with the MTP head, with `--no-mtp` (which still drafts by copying earlier text) and with
any `--draft-max` (ctest `nemochonk-cuda`). For the MTP head of a separate GGUF file, pass `-md FILE`.

These still change the text:

- **The prompt cache**, on by default. It reads a prompt in other blocks, so an answer can differ from the one with
  `--prompt-cache off`, and a follow-up turn from the same chat read afresh. Repeating a request gave the same text in both
  settings. Compare runs with the same setting; `--prompt-cache off` reads every prompt the same way.
- **Experts outside VRAM.** The CPU and the GPU round differently, and a drafter takes memory from the expert banks, so on a
  card that does not hold every expert the text can depend on the drafter.
- **Another GPU, weight file or `--dense-quant`.**

## CPU reference & schema check

```bash
./build/nemochonk-ref --model /path/to/NemoChonk-Nano-95B-A7B-Preview --schema-only --ctx 65536
./build/nemochonk-ref --model /path/to/NemoChonk-Flash-422B-A24B-Preview-MXFP4_MOE-00001-of-00007.gguf --schema-only --ctx 65536
```
