# Supported models

[Documentation](README.md) / [Project home](../README.md)

What was checked for each model, in the release named in its row; the depth of the check varies by model, file and
hardware (1.7.0: Flash-Next and Inkling-2-Mini on RTX 3090 and DGX Spark / GB10, Inkling-2-Mini on an M5 Pro Mac).

| Model | Files tqLLM loads | Hardware | Last check |
|---|---|---|---|
| Muse Glimmer 1.5 30B (3.5.0) | [YTan2000/Muse-Glimmer-1.5-30B-TQ](https://huggingface.co/YTan2000/Muse-Glimmer-1.5-30B-TQ) (`TQ_XS`, `TQ_S`, `TQ_M`, `TQ_L`), [TQX_M](https://huggingface.co/YTan2000/Muse-Glimmer-1.5-30B-TQX), TQX_S (RTX 3090, RTX 5060 Ti, 3.8.0), TQX_XS (RTX 5060 Ti, 3.8.0), [GSQ-RCO GGUFs](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF) (`IQ2_XS` to `IQ3_S`, RTX 3090, 3.7.0), DFlash2 drafters (`Q8_0`/`Q4_0`, `-md`), `mmproj-BF16.gguf` (`--mmproj`), Meta's INT4 `mmproj` and Q4_K drafter (RTX 3090, 3.7.0), HF BF16 folder, MLX `Q4-g64` ([guide](models/muse-glimmer-15.md)) | 1x / 2x RTX 3090 (`sm_86`); DGX Spark / GB10 (`sm_121`); Tesla V100 16 GB (`sm_70`); Apple Silicon (48 GB M5 Pro); AMD RX 580 8 GB (Vulkan, `TQ_XS`, 3.6.0) | BF16 parity (mean KLD `0.000355`, top1 `1.000`), vision parity (`cos_sim 0.999542`), GPQA Diamond `180/198 = 90.91%`, GSM8K-200 `196/200 = 98.0%`, 1-GPU vs 2-GPU bit-exact parity, V100 `360/360` & Mac `49/49` ctest |
| Qwen4-35B-A3B | Unsloth UD-IQ4_XS; TQX_M, TQX_mini (3.8.0); TQ_XS; MLX MXFP4 on a Mac ([guide](models/qwen4-35b-a3b.md)) | RTX 3090 (UD-IQ4_XS); Tesla V100 16 GB (TQ_XS); Apple Silicon (MXFP4) | gate rows for 3090 and V100; RTX 20: run by a contributor on two RTX 2080 Ti (`Q4_K_M`, #789), no gate row yet; M5 Pro, MXFP4: 5/5 known answers (2.1.0). RTX 5060 Ti and GB10: speeds in [Benchmarks](BENCHMARKS.md), no gate row listed |
| Qwen3.8-27B and fine-tunes (e.g. Qwopus3.8) | TQ3_4S, TQ_L / TQ4, K-quant and IQ GGUFs; EXL3 folders; DFlash2 and MTP drafters ([guide](models/qwen3.8-27b.md)) | NVIDIA, 16 GB and up; DGX Spark / GB10 | unit tests; model check from 1.6.0 |
| Qwen3.8-27B on a Mac | mlx-community 4-bit, TQ_L, QSA files ([Mac guide](guides/mac.md)) | Apple Silicon (48 GB tested) | unit tests; model check from 1.6.0 |
| Inkling-2-Mini (26B looped MoE, 3.4B active) | the official checkpoint folder (NVFP4 / MXFP8 experts, BF16 dense); llama.cpp `inkling2_loop` GGUFs | NVIDIA 16 GB and up; DGX Spark / GB10; Apple Silicon (48 GB tested); AMD RX 580 8 GB + 64 GB RAM (Vulkan, GGUF) | passed (exact KLD gate on 3090, GB10, M5 Pro) |
| Qwen3.8-Flash-Next (125B MoE, 6B active) | `.tqfn` manifest over the public IQ3_S or Q2_0 GGUF, tqLLM's own file, Unsloth Dynamic v3.1 GGUFs, NVIDIA NVFP4 experts ([guide](models/qwen3.8-flash-next.md)) | 24 GB GPU + 64 GB RAM; DGX Spark / GB10 | passed |
| Qwen3.5 / Qwen3.6 27B | same formats as Qwen3.8-27B (same architecture, [same guide](models/qwen3.8-27b.md)) | NVIDIA | not re-run for 1.7.0 |
| GLM-5.3-Flash | GSQ GGUF; DFlash2 drafter ([guide](models/glm-5.3-flash.md)) | one GB10; two linked GB10s (1.9.0) | speed check with the drafter, several users and two GB10s (1.9.0) |
| MiniMax-M3.1-Flash | EXL3 folder with its DSpark drafter ([guide](models/minimax-m3.1-flash.md)) | one GB10, one request | not re-run for 1.7.0 |
| Qwen4-35B-A3B FITQ (3.2.0) | FITQ 1.0: a `.fitq` file or a FITQ folder, native `--mtp`, vision tower from the FITQ file ([guide](models/qwen4exp-fitq.md)) | NVIDIA 24 GB and up; two GPUs with `--split layer` | unit tests and the contributor's gates (#195-#200); split-layer tests on 2x RTX 3090 |
| Gemma 4 E4B / E2B (3.2.0) | GGUF (`gemma-4-E4B-it-Q8_0` tested) ([guide](models/gemma4.md)) | NVIDIA (RTX 3090 tested) | unit tests; speed check on an RTX 3090 |
| Nemotron-H and Nemotron-H MoE (3.2.0) | GGUF (`Nemotron-3-Nano-30B-A3B` Q4_K_M tested) ([guide](models/nemotron-h.md)) | DGX Spark / GB10; NVIDIA 24 GB | unit tests; speed check on GB10 against llama.cpp (decode level, prefill behind) |
| Muse Glimmer 30B (3.2.0) | GGUF: Unsloth UD-Q4_K_XL, TQ3_4S | RTX 3090 | unit tests; speed check on an RTX 3090 against llama.cpp (behind on the K-quant file) |
| Nanbeige4.3-3B (3.1.0) | the model folder (BF16) and a TQT overlay ([guide](models/nanbeige.md)) | RTX 3090; Tesla V100 (FP16 path) | unit tests; GSM8K-100 sample 93 / 92 of 100 (BF16 / TQT) |
| Mistral NemoChonk Nano 95B-A7B & Flash 422B-A24B | official HF consolidated folder (BF16 + MXFP4 experts + embedded Pixtral vision); [TQ_Compact GGUF](https://huggingface.co/YTan2000/NemoChonk-Nano-95B-A7B-TQ) (Nano, 38.0 GB); [TQX_M GGUF](https://huggingface.co/YTan2000/NemoChonk-Nano-95B-A7B-TQX) (Nano, 30.6 GB, NVIDIA, 3.9.0); EXL3 folder, also with mixed expert widths (Flash 1.75bpw); Maya-L GGUF; llama.cpp `nemochonk` GGUF (`MXFP4_MOE`, `MXFP4`, `IQ2_M`, K-quants, IQ) + `pixtral` PatchMerger `mmproj`; native MTP (default ON) ([notes](models/nemochonk.md)) | 2x RTX 3090 (48 GB VRAM + 128 GB RAM, single-process or multi-process `--split layer`); single NVIDIA GPU when experts fit or spill to host RAM/NVMe (Nano from an 8 GB `--vram-budget`); one RTX 5060 Ti 16 GB with 31 GB of RAM and an NVMe SSD (Flash 422B EXL3 1.75bpw, slow); DGX Spark / GB10 (Flash 422B HF folder, slow) | synthetic 3-format + Flash super-window + in-process `--split layer` CPU/GPU/2-GPU parity; full coherence gate 12/12 + live MTP + vision (up to 1540px) + 32K/80K needles on 2x RTX 3090 (Nano 95B HF & Flash 422B `MXFP4_MOE`) |
| Qwen3.5-architecture dense, CPU only (3.6.0) | GGUF (2B `Q8_0`) | x86-64 CPU without a GPU, Linux and Windows, source build with `-DTQLLM_CUDA=OFF -DTQLLM_CPU=ON` (Ryzen 5 3600 tested) | 40-prompt check matches the CUDA reference (40/40) |
| Mistral NemoChonk on AMD ROCm (source build) | Nano 95B-A7B (BF16 + MXFP4 experts); Flash 422B-A24B (FITQ 2.0, 3.5 bpw) | RDNA4: Radeon AI PRO R9700 32 GiB (`gfx1201`), ROCm 7.1.1 | Coherence checks at 32K context: Nano 17/17; Flash 16/16 (repeat-seed check omitted with disk spill) |
| DeepSeek-V4.1 on AMD ROCm (source build) | Flash FITQ 2.0 (2.60 bpw, 334 GiB) + Engram + embedded BF16 DSpark drafter (`-md`) | RDNA4: Radeon AI PRO R9700 32 GiB (`gfx1201`), ROCm 7.1.1; 3-GPU hybrid (`2x RTX 3090 CUDA + 1x R9700 HIP`, `--split layer`) | Full coherence gate at 32K context: 17/17 on single R9700; live DSpark drafting and 3-GPU hybrid verified |
| Qwen4-35B-A3B / Flash-Next on AMD ROCm (source build) | Unsloth `UD-IQ4_XS`, `UD-Q4_K_XL`, `Q8_0` GGUFs + DFlash2 (`-md`), native MTP, `mmproj-BF16.gguf` (`--mmproj`), `qsa-q8q4` KV | RDNA4: Radeon AI PRO R9700 32 GiB (`gfx1201`), ROCm 7.1.1 | Full coherence gate at 32K context (`--np 4`, `--qsa-from 4096`): 17/17 on `UD-IQ4_XS`, `UD-Q4_K_XL`, and `Q8_0` (with host expert tier); live DFlash2, native MTP, and `--mmproj` vision verified |

The same HIP backend builds for RDNA3 (`gfx1100`). It has not yet been run on RDNA3 hardware.

Not verified yet: Qwen3.5 / 3.6 mixture-of-experts GGUFs (`qwen35moe`, such as Qwen3.6-35B-A3B). The MoE models
(Flash-Next, GLM-5.3-Flash, MiniMax) do not run on native Windows yet; use WSL 2 there. The dense Qwen3.5 / 3.6 / 3.8
27B models also run across two GPUs on native Windows (`--split layer`, no NCCL needed:
[Windows guide](guides/windows.md#two-gpus)).

Flash-Next setup (RTX 30 or newer with 24 GB and 64 GB RAM, or a GB10):
[YTan2000/Qwen3.8-Flash-Next-tqLLM](https://huggingface.co/YTan2000/Qwen3.8-Flash-Next-tqLLM).

## How much GPU memory it uses

Measured peak, tqLLM 1.6.0 Docker image, drafter on as shipped (DFlash2-TQ3, or the model's MTP head where marked),
reasoning on. On NVIDIA cards the memory fit fills the free VRAM up to a small margin, so long contexts show close to
the card's size; what does not fit (LM head, token embeddings, the oldest K/V) moves to system RAM, shown as host RAM.

| Card | Model file | KV | Context x users | Peak VRAM | Host RAM |
|---|---|---|---|---|---|
| RTX 3090 24 GB | `Qwen3.8-27B-TQ3_4S-v2.gguf` | bf16 | 4K x 1 | 19.5 GiB | 1.6 GiB |
| RTX 3090 24 GB | `Qwen3.8-27B-TQ3_4S-v2.gguf` | bf16 | 32K x 1 | 21.3 GiB | 1.7 GiB |
| RTX 3090 24 GB | `Qwen3.8-27B-TQ3_4S-v2.gguf` | bf16 | 64K x 1 | 23.1 GiB | 8.1 GiB |
| RTX 3090 24 GB | `Qwen3.8-27B-TQ3_4S-v2.gguf` | bf16 | 32K x 4 (`--context 131072 --np 4`) | 22.4 GiB | 12.1 GiB |
| RTX 3090 24 GB | `Qwen3.8-27B-TQ_L-QSA.gguf`, MTP, `--qsa-from 49152` | bf16 | 4K x 1 | 19.0 GiB | 2.0 GiB |
| RTX 3090 24 GB | `Qwen3.8-27B-TQ_L-QSA.gguf`, MTP, `--qsa-from 49152` | bf16 | 140K x 1 | 23.1 GiB | 12.6 GiB |
| RTX 3090 24 GB | `Qwen3.8-27B-TQ_L-QSA.gguf`, `--qsa-from 49152` | t4kv | 256K x 1 | 23.3 GiB | 8.7 GiB |
| 16 GB (RTX 3090 held to 16,203 MiB free) | `Qwen3.8-27B-TQ_XS.gguf` | tq3 | 4K x 1 | 15.1 GiB | 3.8 GiB |
| 16 GB (RTX 3090 held to 16,203 MiB free) | `Qwen3.8-27B-TQ3_4S-v2.gguf` | tq3 | 16K x 1 | 15.1 GiB | 4.2 GiB |
| 16 GB (RTX 3090 held to 16,203 MiB free) | `Qwen3.8-27B-TQ_XS.gguf` | tq3 | 200K x 1 | 14.8 GiB | 6.5 GiB |
| 16 GB (RTX 3090 held to 16,203 MiB free) | `Qwen3.8-27B-TQ_XS.gguf` | tq3 | 256K x 1 (TqCache) | 15.1 GiB | 7.1 GiB |
| 16 GB (RTX 3090 held to 16,203 MiB free) | `Qwen3.8-27B-TQ_XS.gguf` | tq3 | 32K x 4 | 15.3 GiB | 5.5 GiB |
| GB10 / DGX Spark (unified) | `Qwen3.8-27B-TQ3_4S-v2.gguf` | bf16 | 4K x 1 | 22.2 GiB total | (same memory) |
| GB10 / DGX Spark (unified) | `Qwen3.8-27B-TQ3_4S-v2.gguf` | bf16 | 128K x 1 | 30.3 GiB total | (same memory) |
| GB10 / DGX Spark (unified) | `Qwen3.8-27B-TQ3_4S-v2.gguf` | bf16 | 32K x 4 | 31.7 GiB total | (same memory) |
| GB10 / DGX Spark (unified) | Flash-Next, `flashnext.tqfn` (public IQ3_S), MTP | default | 32K x 1 | 67.7 GiB total | (same memory) |
| GB10 / DGX Spark (unified) | Flash-Next, `flashnext.tqfn` (public IQ3_S), MTP | default | 32K x 4 | 71.6 GiB total | (same memory) |

Not measured yet: a real 16 GB card (the 16 GB rows are an RTX 3090 with the rest of its memory held), 12 GB cards
and Flash-Next on a 24 GB card (both need 64 GB of system RAM; the test PC has 32 GB), and Macs.
How: `nvidia-smi` every 200 ms through load, one short chat and prompts filling about 85 % of each slot's context,
minus the idle baseline; host RAM is the drop in available system memory. On GB10 the total is that drop alone.
RTX 3090 driver 615.71.09, image `ytan2000/tqllm:1.6.0` (engine 933dc6f), 2026-11-15.
