<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/tqllm-logo-dark.png">
    <img src="docs/assets/tqllm-logo.png" alt="tqllm" width="360">
  </picture>
</p>

# tqLLM

[![Buy Me a Coffee](https://img.shields.io/badge/Buy%20me%20a%20coffee-davidytan2000-BD5FFF?logo=buymeacoffee&logoColor=white)](https://www.buymeacoffee.com/davidytan2000) [![GoFundMe](https://img.shields.io/badge/GoFundMe-support%20TQLLM-00B964?logo=gofundme&logoColor=white)](https://gofund.me/0f79d4274)

C++ inference for supported Qwen models and TurboQuant GGUF weights on NVIDIA GPUs (CUDA) and Apple Silicon (Metal),
with an OpenAI-compatible HTTP server.

[Quick start](docs/guides/quickstart.md) | [Documentation](docs/README.md) | [Benchmarks](docs/BENCHMARKS.md) | [Credits](docs/CREDITS.md)

**New in [3.0.0](https://github.com/turbo-tan/tqllm/releases/tag/v3.0.0)** ([all changes](CHANGELOG.md), [3.0.0 benchmarks](docs/BENCHMARKS.md)):

- **3.0.0:** up to **2.97x faster** than 2.0.0 on Tesla V100 (`sm_70`), **2.36x** on RTX 3090 (`sm_86`), and **1.40x** on RTX 5060 Ti 16 GB (`sm_120`), with **514 tok/s** peak decode and **5,589 tok/s** long-context prefill (`261K` in `47.3-48.1 s`) on a single RTX 3090; **new built-in `tqChat` web UI** at `/` with dark/light mode, loop controls, and **3-way judge synthesis Room** (`92.5%` GPQA-40); **looped T=2/3 models & self-speculation** (`+10.7-13.3%` decode with exact MD5 parity); **100% `--exact on` `drafts=0 == 5` parity** on V100 (`UD-IQ4_XS`, `TQ_XS`, `UD-Q8_K_XL`, `TQT-v2`), 3090, and 5060 Ti; multi-threaded prompt park (`1.86x` faster `131K` park copy; `8Kpost` after `261K` `4.95 -> 3.02 s`) and pooled pinned QSA host memory; 16 GB `DFlash2` multi-turn OOM & post-80K `Xid 31` fixes + 32 GB host-RAM OOM guard; `2x 3090 --split layer` `UD-Q8_K_XL + DFlash2` (`12/12` pass); and WebP vision support (#174) + layer-split vision VRAM lending (#176).
- **2.2.0:** bug fixes for `--exact on` and long-context retrieval (QSA sort race: the hidden-codename test at 38K-214K goes from 6 of 8 in 2.0.0 to 8 of 8), V100 (sm_70) kernels, Unsloth UD-Q8_K_XL with MTP, llama.cpp / Unsloth Qwen4 GGUFs on Mac, faster Mac prefill (+9 % at 8K), RTX 3090 105K prompts 26.2 -> 19.7 s TTFT, and image requests that no longer run out of VRAM on 24 GB cards (#159 / #165 / #173).
- **2.1.2:** the first 2.1 release (2.1.0 / 2.1.1 were not published): decode fixes on top of 2.1.0, RTX 5060 Ti decode +5 % over 2.0.0, MTP and DFlash2 stable across requests.
- **2.1.0:** Qwen4-35B-A3B DFlash2 on Mac (M5 Pro: 4K prompts decode 108 tok/s, 2.0.0 84) and tree verification on CUDA; Unsloth UD files fixed on V100 (they gave
  wrong text in 2.0.0), UD-Q8_K_XL with MTP; faster on 16 GB RTX 5060 Ti (#143); a coherence gate on every supported
  (file, GPU) pair before each release.
- **2.0.0:** Qwen4-35B-A3B across CUDA, Mac (to 256K context), and V100 (`TQ_XS`, MTP +40K vocab);
  Tesla V100 (`sm_70`) with native Volta HMMA/WMMA kernels (no emulation); MoE experts spill to system RAM by default;
  tqSense readouts and 2x faster embeddings on GB10; Inkling-2-Mini on a Mac 109.1 tok/s quality-gated, 119.8 tok/s
  opt-in 4-bit (M5 Pro).
- **1.9.5:** dense 27B models across two GPUs on native Windows (`--split layer`, no NCCL needed,
  [guide](docs/guides/windows.md#two-gpus)); Inkling-2-Mini on a Mac 8 % faster with the DFlash2 drafter (M5 Pro 83.5 -> 90.3 tok/s).
- **1.9.4:** Flash-Next on two GPUs (`--split layer`) with several users at once no longer fails with "the ranks diverged".
- **1.9.2:** Inkling-2-Mini with many users writing long answers: 32 different drawing prompts at once on one RTX 3090
  finish in 184 s (1.9.1: 273 s; Strata 0.2.23 `--parallel 32` on a second RTX 3090 in the same box: 378 s), first on
  all 32, every answer the same text as alone. Inkling-2-Mini on an 8 GB AMD RX 580 + 64 GB RAM through Vulkan: 18.5
  tok/s, 1.6x llama.cpp on the same box; up to 1.5x more with prompt lookup on repetitive output such as SVG
  ([Vulkan guide](docs/guides/vulkan.md)).
- **1.9.1:** `--np` long answers pause to host memory instead of ending early.
- **1.9.0:** Flash-Next on two RTX 3090s (`--split layer`, exact): 32K prompt first token 8.1 s, decode 159-163 tok/s;
  64K after it 10.8 s, 163-166 tok/s (one card: 12.1 s, 102 tok/s; [multi-GPU guide](docs/guides/multi-gpu.md));
  `--exact off` now gives the same text on every run; the ISTA-DASLab GSQ-RCO Q2_0 GGUF loads, and on a GB10 decodes at
  115 tok/s; Inkling-2-Mini serves many users (`--np 32` on an RTX 3090: 461 tok/s aggregate, each reply equal to its
  reply alone), loads llama.cpp GGUFs, and on 16 GB cards keeps 125 of 128 experts per layer on the card
  ([Inkling guide](docs/models/inkling2.md)); GLM-5.3-Flash drafting and two-GB10 tensor parallel (37 tok/s); an
  experimental Vulkan backend for old AMD cards such as the RX 580 ([Vulkan guide](docs/guides/vulkan.md));
  `tqserve --version`.
- **Inkling-2-Mini, raced on our own boxes with the same prompts** (Tech2Wild's `bench_inkling.py`, both engines with
  DFlash2, 1.8.1): RTX 3090 against project-maya 1.1.80, math +25 %, coding +7 %; RTX 5060 Ti 4.6-6.3x 1.7.0.
  [Release notes](https://github.com/turbo-tan/tqllm/releases/tag/v1.8.1).
- **1.8.3:** the first drafted reply runs at full speed when the experts do not all fit on the card (RTX 3090, 131K
  context: 65-78 -> 179-181 tok/s, #106); dense kernels fixed to tensor cores, so a restart keeps the greedy text (#105);
  Mac experts faster (M5 Pro, five prompts: 76.0 -> 79.3 tok/s exact).
- **1.8.2:** with thinking off the reply ends with the answer.
- **1.8.1:** tqserve drafts with verify windows chosen from the drafts' confidences; `enable_thinking: false` opens the
  answer directly; `pip install tqllm` on Linux (RTX 30 / 40 / 50 and GB10, driver 580+) and `pip install "tqllm[mlx]"`
  on macOS 26.
- **1.8.0:** Inkling-2-Mini drafting with DFlash2 (`-md FOLDER`), verified on tensor cores so drafted output equals
  plain output; TQT expert files for 16 GB cards ([YTan2000/Inkling-2-Mini-TQT](https://huggingface.co/YTan2000/Inkling-2-Mini-TQT));
  exact conversation reuse. [Inkling guide](docs/models/inkling2.md).

Flash-Next setup (RTX 30 or newer with 24 GB and 64 GB RAM, or a GB10):
[YTan2000/Qwen3.8-Flash-Next-tqLLM](https://huggingface.co/YTan2000/Qwen3.8-Flash-Next-tqLLM).
[Benchmarks](docs/BENCHMARKS.md).

## Supported models

Checked on the release build: the model loads and answers fixed questions correctly (1.7.0: Flash-Next and Inkling-2-Mini on RTX 3090 and DGX Spark / GB10, Inkling-2-Mini on an M5 Pro Mac).

| Model | Files tqLLM loads | Hardware | 1.7.0 check |
|---|---|---|---|
| Qwen3.8-27B and fine-tunes (e.g. Qwopus3.8) | TQ3_4S, TQ_L / TQ4, K-quant and IQ GGUFs; EXL3 folders; DFlash2 and MTP drafters | NVIDIA, 16 GB and up; DGX Spark / GB10 | unit tests; model check from 1.6.0 |
| Qwen3.8-27B on a Mac | mlx-community 4-bit, TQ_L, QSA files ([Mac guide](docs/guides/mac.md)) | Apple Silicon (48 GB tested) | unit tests; model check from 1.6.0 |
| Inkling-2-Mini (26B looped MoE, 3.4B active) | the official checkpoint folder (NVFP4 / MXFP8 experts, BF16 dense); llama.cpp `inkling2_loop` GGUFs | NVIDIA 16 GB and up; DGX Spark / GB10; Apple Silicon (48 GB tested); AMD RX 580 8 GB + 64 GB RAM (Vulkan, GGUF) | passed (exact KLD gate on 3090, GB10, M5 Pro) |
| Qwen3.8-Flash-Next (125B MoE, 6B active) | `.tqfn` manifest over the public IQ3_S or Q2_0 GGUF, tqLLM's own file, Unsloth Dynamic v3.1 GGUFs, NVIDIA NVFP4 experts | 24 GB GPU + 64 GB RAM; DGX Spark / GB10 | passed |
| Qwen3.5 / Qwen3.6 27B | same formats as Qwen3.8-27B (same architecture) | NVIDIA | not re-run for 1.7.0 |
| GLM-5.3-Flash, MiniMax-M3.1-Flash | GSQ GGUF; EXL3 folder ([guide](docs/guides/gb10-big-moe.md)) | one GB10, one request | not re-run for 1.7.0 |

Not verified yet: Qwen3.5 / 3.6 mixture-of-experts GGUFs (`qwen35moe`, such as Qwen3.6-35B-A3B). The MoE models
(Flash-Next, GLM-5.3-Flash, MiniMax) do not run on native Windows yet; use WSL 2 there. The dense Qwen3.5 / 3.6 / 3.8
27B models also run across two GPUs on native Windows (`--split layer`, no NCCL needed:
[Windows guide](docs/guides/windows.md#two-gpus)).

### How much GPU memory it uses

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

## See what your model is doing

Watch prefill, output rates and hardware use in one view. Both rates stay in the
same request card. Open `http://localhost:8086/` or `/monitor` on the API port.
No frontend build, extra service or second port is required.

![Prefill and output rates together in the tqLLM monitor](docs/demos/monitor/completed.png)

<details>
<summary>Watch the 50-second monitor walkthrough</summary>

[![Monitor usage recording](docs/demos/monitor/walkthrough.gif)](docs/demos/monitor/walkthrough.mp4)

20-second preview above; [full video and step-by-step instructions](docs/demos/monitor/README.md).
Recorded with a real model. The local hostname is hidden; telemetry is unmodified.

</details>

## Run locally

On a Mac (Apple Silicon, macOS 15 or newer):

```sh
curl -fsSL https://tqllm.com/install.sh | bash   # or: brew install turbo-tan/tap/tqllm
tqllm                                # starts the server in the background; the first run downloads the model and drafter
tqllm stop                           # stops it (log: ~/.cache/tqllm/server.log)
tqllm claude                         # Claude Code pointed at the local server (or: tqllm codex)
```

More in the [Mac guide](docs/guides/mac.md); on Windows see the [Windows guide](docs/guides/windows.md). The steps below are for Linux with an NVIDIA GPU. Place a supported Qwen GGUF at
`models/model.gguf`, then build from source:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build --target tqserve -j4
./build/tqserve --model models/model.gguf --port 8086
```

Open **[localhost:8086](http://localhost:8086/)** for the monitor. Applications use
the same server at `http://localhost:8086/v1`.

Prefer Docker? The prebuilt image (x86-64 and arm64) runs the same server:

```sh
docker run --rm --gpus all -p 127.0.0.1:8086:8086 -v "$PWD/models:/models:ro" --entrypoint tqserve \
  ghcr.io/turbo-tan/tqllm:latest --model /models/model.gguf --host 0.0.0.0 --port 8086
```

`latest` is the newest release; use a version tag such as `1.6.0` to pin one. Or build it locally with `docker compose up --build`. See [installation and requirements](docs/guides/quickstart.md).

Two or more machines with the same model? Start a normal server on each, then point one at the others; it becomes the
single address and sends each request to the box that will answer first (and a conversation back to the box that holds it):

```sh
./build/tqserve --model models/model.gguf --np 8 --port 8086 --host 0.0.0.0                 # box 2
./build/tqserve --model models/model.gguf --np 8 --port 8086 --peer http://box2:8086         # box 1: use this one
```

## Choose your next step

| You want to... | Read |
|---|---|
| Pick the model and flags for your GPU (16 / 24 / 32 GB, GB10, measured speeds) | [Choose a setup](docs/guides/choose-your-setup.md) |
| Run on a Mac (Apple Silicon, Metal) | [Mac](docs/guides/mac.md) |
| Download a model and add a drafter | [DFlash2 and MTP](docs/guides/speculative-decoding.md) |
| Run MiniMax-M3.1-Flash or GLM-5.3-Flash on a DGX Spark / GB10 | [Big MoE models on one GB10](docs/guides/gb10-big-moe.md) |
| Run on an RTX 5090 (numbers, what is automatic) | [RTX 5090](docs/guides/rtx-5090.md) |
| Use a local coding agent | [Agent setup](docs/guides/coding-agents.md) |
| Serve several users or tune memory | [Server options](docs/reference/options.md) |
| Run a longer context | [TqCache](docs/guides/long-context.md) |
| Understand TQ3, TQ4 and compatible formats | [Weight formats](docs/reference/formats.md) |
| Inspect latency, compare requests and extend the dashboard | [Monitor guide](docs/MONITOR.md) |

## Contribute and credits

See [CONTRIBUTING.md](CONTRIBUTING.md) for building, testing and contribution
requirements, and [the architecture guide](docs/ARCHITECTURE.md) for the source map.
Kernel code has a build budget ([AGENTS.md](AGENTS.md) rule 12, `tools/build_budget.txt`): no object may take more
than the per-object limit to compile, and every GPU arch builds within 5 % of the fastest one; `tools/lint.sh` checks it
(`tools/check_build_budget.py`), and a file over budget is split, never allowlisted.

Built on work from Qwen, ggml/llama.cpp, Google Research, z-lab, Tom Turney,
spiritbuun, turboderp ([ExLlamaV3](https://github.com/turboderp-org/exllamav3): the trellis format and kernels behind
X3 and our EXL3 support), [@Scoobylolo](https://github.com/Scoobylolo) (the TQV-12, TQT and FNT weight formats with their
quantisers, and a large part of the Flash-Next and Qwen3.8 engine work: 32 merged pull requests, see
[Credits](docs/CREDITS.md)), [@Robinlovelace](https://github.com/Robinlovelace) (Robin Lovelace: Qwen4-35B-A3B on 16 GB RTX 5060 Ti cards), [@fdematos](https://github.com/fdematos) (Qwen4 UD-Q8_K_XL with MTP) and the contributors listed in [Credits](docs/CREDITS.md).
Third-party notices remain in [NOTICE](NOTICE). Thank you to our community testers.

tqLLM is created by David Y. Tan and licensed under Apache-2.0: if you copy or redistribute it, keep the
[NOTICE](NOTICE) file's credit with your copy. Model weights and third-party components retain their own licences.
