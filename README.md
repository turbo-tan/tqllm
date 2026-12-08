<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/tqllm-logo-dark.png">
    <img src="docs/assets/tqllm-logo.png" alt="tqllm" width="360">
  </picture>
</p>

# tqLLM

[![Buy Me a Coffee](https://img.shields.io/badge/Buy%20me%20a%20coffee-davidytan2000-BD5FFF?logo=buymeacoffee&logoColor=white)](https://www.buymeacoffee.com/davidytan2000) [![GoFundMe](https://img.shields.io/badge/GoFundMe-support%20TQLLM-00B964?logo=gofundme&logoColor=white)](https://gofund.me/0f79d4274)

A C++ inference engine for Qwen and other open models on your own GPU: NVIDIA (CUDA) and Apple Silicon (Metal), with an
OpenAI-compatible server, a chat page and a live monitor in one program.

[Quick start](docs/guides/quickstart.md) | [Supported models](docs/SUPPORTED.md) | [Documentation](docs/README.md) | [Benchmarks](docs/BENCHMARKS.md) | [What's new](CHANGELOG.md)

## Install and run

**Mac** (Apple Silicon, macOS 15 or newer):

```sh
curl -fsSL https://tqllm.com/install.sh | bash   # or: brew install turbo-tan/tap/tqllm
tqllm                                            # starts the server; the first run downloads Qwen3.8-27B
```

**Linux** (RTX 30 / 40 / 50 or GB10, driver 580+, Ubuntu 22.04 or newer):

```sh
python3 -m venv ~/tqllm && . ~/tqllm/bin/activate
pip install tqllm
tqllm serve                                      # downloads Qwen3.8-27B on the first run
```

Then open [localhost:8086](http://localhost:8086/) to chat, or point your app at `http://localhost:8086/v1`.

Also: [Docker, source build and your own GGUF](docs/guides/quickstart.md) | [Windows](docs/guides/windows.md) | [Mac guide](docs/guides/mac.md)

## Key features

- **Fast on consumer cards:** custom kernels for RTX 30 / 40 / 50, GB10, Tesla V100 and Apple Silicon ([benchmarks](docs/BENCHMARKS.md)).
- **Big models on small cards:** [TurboQuant and other weight formats](docs/reference/formats.md), MoE experts spill to system RAM, and [long contexts](docs/guides/long-context.md) move older memory off the card.
- **Speculative decoding:** [DFlash2 and MTP drafters](docs/guides/speculative-decoding.md), with an exact mode (`--exact on`).
- **Serving:** OpenAI-compatible API, many users at once (`--np`), [two GPUs](docs/guides/multi-gpu.md), and one address in front of several machines ([`--peer`](docs/reference/options.md)).
- **Built in:** chat page at `/`, [monitor](docs/MONITOR.md) at `/monitor`, image input, [embeddings](docs/guides/embeddings.md).
- **Coding agents:** `tqllm claude`, `tqllm codex` or `tqllm opencode` ([setup](docs/guides/coding-agents.md)).

![Prefill and output rates together in the tqLLM monitor](docs/demos/monitor/completed.png)

## Models

Qwen4-35B-A3B, Qwen3.8 / 3.6 / 3.5 27B, Qwen3.8-Flash-Next, Inkling-2-Mini, GLM-5.3-Flash and MiniMax-M3.1-Flash.
Which files, which hardware, memory use and what was checked: **[Supported models](docs/SUPPORTED.md)**.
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
[NOTICE](NOTICE) file's credit with your copy. Model weights and third-party components retain their own licences.
