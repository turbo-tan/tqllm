# Qwen4-35B-A3B

[Supported models](../SUPPORTED.md) / [Documentation](../README.md) / [Benchmarks](../BENCHMARKS.md)

[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) is a mixture-of-experts model with 40 layers and 256 experts, 8 of
them active per token. It has its own sparse attention for long contexts and an MTP head for drafting. Its context is
262,144 tokens.

## Files

| File | Size | Status |
|---|---|---|
| [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), `UD-IQ4_XS`, two parts | 32.0 GB | tested on RTX 3090, RTX 5060 Ti, V100 and GB10 |
| [YTan2000/Qwen4-35B-A3B-TQX](https://huggingface.co/YTan2000/Qwen4-35B-A3B-TQX), `TQX_M` (3.89 bpw), two parts | 39.3 GB, of which 21.8 GB is a word table that stays in system memory | for 16 GB cards and up; tested on RTX 3090 and RTX 5060 Ti |
| the same repo, `TQX_mini`, two parts | 30.7 GB, of which 21.8 GB is the same word table | for 8 GB NVIDIA cards, 32 GB of system memory recommended; tested on RTX 3090 and RTX 5060 Ti with their memory filled up, not on a real 8 GB card |
| [YTan2000/Qwen4.0-35B-A3B-TQ](https://huggingface.co/YTan2000/Qwen4.0-35B-A3B-TQ), `TQ_XS` | 27.2 GB | tested on RTX 3090 and V100 16 GB |
| the same repo, `TQT` | 31.4 GB | supported; speeds of TQT files on RTX 5060 Ti and V100 are in [Benchmarks](../BENCHMARKS.md) |
| the same repo, `drafters/Qwen4-35B-A3B-DFlash2-Q8_0.gguf` | 0.4 GB | the default drafter; `tqserve` downloads it by itself |
| the same repo, `mtp-vocab/qwen4_40960.txt` | small | shorter word list for faster MTP drafts |
| FITQ files | | [own page](qwen4exp-fitq.md) |
| MLX MXFP4 folder | | Mac; tested on an M5 Pro with 48 GB |

For a file in several parts, keep all parts in one folder and pass the first one.

## Hardware

- **RTX 3090 24 GB, Tesla V100 16 GB:** tested with a full check. V100 needs a
  [source build](../guides/quickstart.md#native-build).
- **RTX 20:** from the Docker image or a source build. A contributor ran `Q4_K_M` on two RTX 2080 Ti (source build,
  `--split layer`, #789); the full check has not been run on RTX 20.
- **RTX 5060 Ti 16 GB, GB10:** speeds are in [Benchmarks](../BENCHMARKS.md).
- **Mac:** M5 Pro with 48 GB.
- **AMD RDNA4 (ROCm, source build):** Radeon AI PRO R9700 32 GiB (`gfx1201`), ROCm 7.1.1, tested with a full coherence gate on `UD-IQ4_XS`, `UD-Q4_K_XL`, and `Q8_0` (host expert tier), DFlash2, native MTP, and `--mmproj` vision. RDNA3 (`gfx1100`) builds, not run yet.
- **AMD RX 580 8 GB (Vulkan):** runs from a source build, with the experts in system RAM.
- **Native Windows:** not supported yet; use WSL 2.

What does not fit on the card stays in system RAM; the engine plans this at start.

## Run it

24 GB NVIDIA (the DFlash2 drafter is attached by itself):

```sh
hf download unsloth/Qwen4-35B-A3B-GGUF --include "UD-IQ4_XS/*" --local-dir models
tqserve --model models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --context 262144 --port 8086
```

16 GB NVIDIA:

```sh
hf download YTan2000/Qwen4.0-35B-A3B-TQ Qwen4-35B-A3B-TQ_XS.gguf mtp-vocab/qwen4_40960.txt --local-dir models
tqserve --model models/Qwen4-35B-A3B-TQ_XS.gguf --mtp --draft-vocab models/mtp-vocab/qwen4_40960.txt \
  --context 131072 --port 8086
```

Images: add the encoder. The MTP head then drafts instead of DFlash2.

```sh
hf download unsloth/Qwen4-35B-A3B-GGUF mmproj-BF16.gguf --local-dir models
tqserve --model models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --mmproj models/mmproj-BF16.gguf \
  --context 65536 --port 8086
```

Mac: pass the MLX folder as `--model` ([Mac guide](../guides/mac.md)).

## What works

| Feature | State |
|---|---|
| Text, reasoning, tool calls, streaming | yes |
| Drafting | `--drafter auto` (default, one user): greedy requests use DFlash2; sampled requests use coupled DFlash2 on full-resident Ampere+ single-slot text servers (MTP dropped after sizing) or keep MTP on partial-resident, Volta, `--mmproj`, `--self-spec`, or `TQFN_KEEP_MTP_WITH_DFLASH=1` servers; `--no-auto-draft` turns the default drafter off |
| Several users (`--np N`) | yes on NVIDIA and AMD ROCm; the context is split evenly between them, or shared with `--kv-unified`. On a Mac: not tested |
| Images (`--mmproj`) | yes on NVIDIA and AMD ROCm; not together with a DFlash2 drafter |
| Prompt cache between turns | yes, on NVIDIA, AMD ROCm, and a Mac; on a Mac not with MTP drafts |
| Two GPUs (`--split layer`) | yes ([guide](../guides/multi-gpu.md)); images there need two ranks and `--np 1` |

## Speed

One RTX 3090, `UD-IQ4_XS` ([options](../reference/options.md), 16 prompts): greedy 313 tok/s with DFlash2; at temperature
1.0, 242 tok/s with the MTP head and 182 with DFlash2. Other cards and long prompts: [Benchmarks](../BENCHMARKS.md).

## Known limits

- On NVIDIA attention is sparse past 2,048 tokens. `--qsa-from N` moves that point; `--qsa-from off` still means 2,048.
- A card on a slow PCIe link (x1 riser) needs other settings: [long context guide](../guides/long-context.md).
- A rare crash with `--mtp` was reported (#190) and could not be reproduced.
