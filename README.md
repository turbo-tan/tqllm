<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/tqllm-logo-dark.png">
    <img src="https://raw.githubusercontent.com/turbo-tan/tqllm/main/docs/assets/tqllm-logo.png" alt="tqllm" width="360">
  </picture>
</p>

# tqLLM

**Run big open models fast on your own GPU.** One C++ program for NVIDIA (CUDA) and Apple Silicon (Metal): an
OpenAI-compatible server, a chat page and a live monitor.

[![Release](https://img.shields.io/github/v/release/turbo-tan/tqllm)](https://github.com/turbo-tan/tqllm/releases/latest) [![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE) [![Buy Me a Coffee](https://img.shields.io/badge/Buy%20me%20a%20coffee-davidytan2000-BD5FFF?logo=buymeacoffee&logoColor=white)](https://www.buymeacoffee.com/davidytan2000) [![GoFundMe](https://img.shields.io/badge/GoFundMe-support%20TQLLM-00B964?logo=gofundme&logoColor=white)](https://gofund.me/0f79d4274)

[Install](#install-and-run) | [Models](#models) | [Supported hardware](docs/SUPPORTED.md) | [Documentation](docs/README.md) | [Benchmarks](docs/BENCHMARKS.md) | [What's new](CHANGELOG.md)

Qwen4-35B-A3B (Unsloth UD-IQ4_XS) on one RTX 3090, exact mode, MTP drafting: short prompts decode at **420 tok/s** on
code and **300 tok/s** on prose, and a **261K-token** prompt gets its first token in **48 s**
([method, every length, and Strata beside it](docs/BENCHMARKS.md)).

**New in [3.5.0](https://github.com/turbo-tan/tqllm/releases/tag/v3.5.0)** ([all changes](CHANGELOG.md)): **Muse-Glimmer-1.5-30B** text, **DFlash2** speculative decoding (`-md`, **274 tok/s** code and **203 tok/s** reasoning on one RTX 3090 with byte-identical greedy output; **90.91 %** GPQA Diamond `180/198`; **289 tok/s** on two RTX 3090s), and 50-layer multimodal vision (`--mmproj`) across CUDA (1-GPU & multi-GPU `--split layer` / auto-split, Tensor-Core FlashAttention-2 + INT8 prefill at **2,536 tok/s**, independent `-ctk`/`-ctv` `q8_0`/`q4_0` global NoPE KV up to **1M context** on one 24 GB RTX 3090, Tesla V100 `sm_70` up to 288K context) and Apple Silicon Metal/MLX (M5 NAX `Q4-g64` + `DFlash2`, [guide](docs/models/muse-glimmer-15.md)).

<p align="center">
  <img src="https://tqllm.com/assets/tqllm-3.5.0.png" alt="tqLLM 3.5.0" width="860">
</p>

## Install and run

**Mac** (Apple Silicon, macOS 15 or newer):

```sh
curl -fsSL https://tqllm.com/install.sh | bash   # or: brew install turbo-tan/tap/tqllm
tqllm                                            # starts the server; the first run downloads Qwen3.8-27B
```

**Linux** (RTX 30 / 40 / 50 or GB10, driver 580+, Ubuntu 22.04 or newer):

```sh
sudo apt install python3-venv                    # once, on a fresh Ubuntu
python3 -m venv ~/tqllm && . ~/tqllm/bin/activate
pip install tqllm
tqllm serve                                      # downloads Qwen3.8-27B on the first run
```

Then open [localhost:8086](http://localhost:8086/) to chat, or point your app at `http://localhost:8086/v1`:

```sh
curl http://localhost:8086/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Explain a hash map."}],"max_tokens":128}'
```

Also: [Docker, source build and your own GGUF](docs/guides/quickstart.md) | [Windows](docs/guides/windows.md) | [Mac guide](docs/guides/mac.md)

## Key features

- **Fast on consumer cards:** custom kernels for RTX 30 / 40 / 50, GB10, Tesla V100 and Apple Silicon, and a Vulkan backend for older AMD cards (RX 580) ([benchmarks](docs/BENCHMARKS.md)). The Docker image and pip wheel cover RTX 30 / 40 / 50 and GB10; Tesla V100 and AMD need a [source build](docs/guides/quickstart.md#native-build).
- **Big models on small cards:** [TurboQuant and other weight formats](docs/reference/formats.md), MoE experts spill to system RAM, and [long contexts](docs/guides/long-context.md) move older memory off the card.
- **Speculative decoding:** [DFlash2 and MTP drafters](docs/guides/speculative-decoding.md), with an exact mode (`--exact on`).
- **Serving:** OpenAI-compatible API, many users at once (`--np`), [two GPUs](docs/guides/multi-gpu.md), and one address in front of several machines ([`--peer`](docs/reference/options.md)).
- **Built in:** chat page at `/`, [monitor](docs/MONITOR.md) at `/monitor`, image input, [embeddings](docs/guides/embeddings.md).
- **Coding agents:** `tqllm claude`, `tqllm codex` or `tqllm opencode` ([setup](docs/guides/coding-agents.md)).

![Prefill and output rates together in the tqLLM monitor](https://raw.githubusercontent.com/turbo-tan/tqllm/main/docs/demos/monitor/completed.png)

## Models

| Model | Runs on | Get it |
|---|---|---|
| Qwen4-35B-A3B | RTX 3090, Tesla V100 16 GB (source build), Apple Silicon (MLX MXFP4) | [Unsloth GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (UD-IQ4_XS) |
| DeepSeek-V4.1-Flash (1017, 1214) | two RTX 3090s + 125 GB RAM (`--split layer`; experts beyond RAM read from NVMe) | GGUF (e.g. Unsloth UD-IQ2_XXS) or EXL3 folder; [guide](docs/models/deepseek41.md) |
| Qwen3.8-27B | NVIDIA 16 GB and up, GB10, Apple Silicon | downloaded by `tqllm`; [files](https://huggingface.co/YTan2000/Qwen3.8-27B-TQ) |
| Qwen3.8-Flash-Next (125B MoE) | 24 GB GPU + 64 GB RAM, GB10 | `tqllm serve --flash-next`; [files](https://huggingface.co/YTan2000/Qwen3.8-Flash-Next-tqLLM) |
| Inkling-2-Mini | NVIDIA 16 GB and up, GB10, Apple Silicon, RX 580 (Vulkan) | [guide](docs/models/inkling2.md) |
| GLM-5.3-Flash, MiniMax-M3.1-Flash | one GB10 | [guide](docs/guides/gb10-big-moe.md) |
| Qwen4-35B-A3B FITQ | NVIDIA 24 GB and up, two GPUs with `--split layer` | a `.fitq` file or FITQ folder; [guide](docs/models/qwen4exp-fitq.md) |
| Gemma 4 E4B / E2B | NVIDIA (RTX 3090 tested) | a GGUF of `gemma-4-E4B-it` or `gemma-4-E2B-it` (Q8_0 tested) |
| Nemotron-H (Nemotron-3-Nano-30B-A3B) | GB10, NVIDIA 24 GB | a GGUF of the model (Q4_K_M tested) |
| Muse Glimmer 1.5 30B | 1x / 2x RTX 3090, GB10, Tesla V100 16 GB (source build), Apple Silicon (48 GB tested) | [TQ_XS..TQ_L GGUFs](https://huggingface.co/YTan2000/Muse-Glimmer-1.5-30B-TQ) + DFlash2 (`-md`) + `--mmproj`, HF BF16, or MLX `Q4-g64`; [guide](docs/models/muse-glimmer-15.md) |
| Muse Glimmer 30B | RTX 3090 | [Unsloth GGUF](https://huggingface.co/unsloth/Muse-Glimmer-30B-GGUF) (UD-Q4_K_XL), TQ3_4S |
| Nanbeige4.3-3B | RTX 3090, Tesla V100 (source build) | [guide](docs/models/nanbeige.md) |

File formats, GPU memory use and what each check covered: **[Supported models](docs/SUPPORTED.md)**.
Not sure what fits your card? [Choose a setup](docs/guides/choose-your-setup.md).

## Contribute and credits

Build, test and contribution rules: [CONTRIBUTING.md](CONTRIBUTING.md). Source map: [architecture](docs/ARCHITECTURE.md).

Built on work from Qwen, ggml/llama.cpp, Google Research, z-lab, Tom Turney,
spiritbuun, turboderp ([ExLlamaV3](https://github.com/turboderp-org/exllamav3): the trellis format and kernels behind
X3 and our EXL3 support), [@Scoobylolo](https://github.com/Scoobylolo) (the TQV-12, TQT and FNT weight formats with their
quantisers, and a large part of the Flash-Next and Qwen3.8 engine work: 32 merged pull requests, see
[Credits](docs/CREDITS.md)), [@Robinlovelace](https://github.com/Robinlovelace) (Robin Lovelace: Qwen4-35B-A3B on 16 GB RTX 5060 Ti cards), [@fdematos](https://github.com/fdematos) (Qwen4 UD-Q8_K_XL with MTP) and the contributors listed in [Credits](docs/CREDITS.md).
Third-party notices remain in [NOTICE](NOTICE). Thank you to our community testers.

tqLLM is created by David Y. Tan and licensed under Apache-2.0: if you copy or redistribute it, keep the
[NOTICE](NOTICE) file's credit with your copy. Built something better on tqLLM? Post the credit on X (tag @coffeecup2020); work that drops the credit is not
merged, listed or supported ([policy](AGENTS.md#credit-when-you-build-on-tqllm)). Model weights and third-party components retain their own licences.
