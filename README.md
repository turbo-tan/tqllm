<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/tqllm-logo-dark.png">
    <img src="https://raw.githubusercontent.com/turbo-tan/tqllm/main/docs/assets/tqllm-logo.png" alt="tqLLM" width="360">
  </picture>
</p>

<h3 align="center">Run big open models fast on your own GPU.</h3>

<p align="center">
  <a href="https://github.com/turbo-tan/tqllm"><img src="https://img.shields.io/badge/GitHub-turbo--tan%2Ftqllm-181717?logo=github&logoColor=white" alt="GitHub"></a>
  <a href="https://github.com/turbo-tan/tqllm/releases/latest"><img src="https://img.shields.io/github/v/release/turbo-tan/tqllm?label=Download&logo=github" alt="Download the latest release"></a>
  <a href="https://hub.docker.com/r/ytan2000/tqllm"><img src="https://img.shields.io/badge/Docker-ytan2000%2Ftqllm-2496ED?logo=docker&logoColor=white" alt="Docker Hub image"></a>
  <a href="https://github.com/turbo-tan/tqllm/pkgs/container/tqllm"><img src="https://img.shields.io/badge/GHCR-turbo--tan%2Ftqllm-2496ED?logo=docker&logoColor=white" alt="GitHub container image"></a>
  <a href="https://pypi.org/project/tqllm/"><img src="https://img.shields.io/pypi/v/tqllm?label=PyPI&logo=pypi&logoColor=white" alt="PyPI"></a>
  <a href="https://huggingface.co/YTan2000"><img src="https://img.shields.io/badge/Hugging%20Face-YTan2000-FFD21E?logo=huggingface&logoColor=black" alt="Model files on Hugging Face"></a>
  <a href="docs/README.md"><img src="https://img.shields.io/badge/Docs-read-0A7BBB?logo=readthedocs&logoColor=white" alt="Documentation"></a>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue" alt="License: Apache-2.0"></a>
  <a href="https://www.buymeacoffee.com/davidytan2000"><img src="https://img.shields.io/badge/Buy%20me%20a%20coffee-davidytan2000-BD5FFF?logo=buymeacoffee&logoColor=white" alt="Buy Me a Coffee"></a>
  <a href="https://gofund.me/0f79d4274"><img src="https://img.shields.io/badge/GoFundMe-support%20TQLLM-00B964?logo=gofundme&logoColor=white" alt="GoFundMe"></a>
</p>

<a id="news"></a>

## 🔥 News

- **3.9.0** (2026-12-29): faster long chats for Qwen4-35B, most of all TQX_mini and 16 GB cards, NemoChonk Nano TQX files with a bit rate for
  every expert, `--exact strict`, and many fixes for tool calls, WSL 2 and several users.
  [Release notes](https://github.com/turbo-tan/tqllm/releases/tag/v3.9.0)
- **3.8.0** (2026-12-25): sparse attention for very long Muse-Glimmer-1.5 chats, new TQX files for Qwen4-35B and Muse on 16 GB cards, faster
  Qwen4-35B prompts, the DFlash2 drafter for several Qwen4-35B users on 16 GB cards, faster decoding on a Mac, and many memory fixes.
  [Release notes](https://github.com/turbo-tan/tqllm/releases/tag/v3.8.0)
- **3.7.0** (2026-12-22): faster NemoChonk 95B on two GPUs and new weight formats for it, faster drafting for Muse-Glimmer-1.5, its GSQ-RCO files,
  long Muse prompts fixed on the Mac, mixed-width EXL3 files such as NemoChonk-Flash-422B at 1.75bpw, and a model picker in `tqllm`.
  [Release notes](https://github.com/turbo-tan/tqllm/releases/tag/v3.7.0)
- **3.6.1** (2026-12-21): bug fixes for long DeepSeek-V4.1-Flash chats, NemoChonk with thinking off, and older Muse drafter files.
  [Release notes](https://github.com/turbo-tan/tqllm/releases/tag/v3.6.1)
- **3.6.0** (2026-12-21): NemoChonk-Flash-422B on two RTX 3090s with prompts up to 256K tokens, NemoChonk-Nano-95B on 8 GB of VRAM, a faster
  Muse-Glimmer-1.5-30B, and CPU-only serving. [Release notes](https://github.com/turbo-tan/tqllm/releases/tag/v3.6.0)
- **3.5.0** (2026-12-19): Muse-Glimmer-1.5-30B, text and vision. [Release notes](https://github.com/turbo-tan/tqllm/releases/tag/v3.5.0)
- **3.4.0** (2026-12-18): Mistral NemoChonk Nano 95B-A7B and fixes for Flash-Next on 16 GB cards. [Release notes](https://github.com/turbo-tan/tqllm/releases/tag/v3.4.0)
- **3.3.0** (2026-12-17): DeepSeek-V4.1-Flash, and automatic drafter choice for Qwen4-35B-A3B. [Release notes](https://github.com/turbo-tan/tqllm/releases/tag/v3.3.0)
- **3.2.0** (2026-12-13): FITQ model files, Gemma 4, Nemotron-H and Muse Glimmer 30B. [Release notes](https://github.com/turbo-tan/tqllm/releases/tag/v3.2.0)
- **3.1.0** (2026-12-11): Nanbeige4.3-3B. [Release notes](https://github.com/turbo-tan/tqllm/releases/tag/v3.1.0)
- **3.0.0** (2026-12-08): the tqChat web page at `/`, looped models and WebP images. [Release notes](https://github.com/turbo-tan/tqllm/releases/tag/v3.0.0)

Every release: [CHANGELOG](CHANGELOG.md) | [all releases](https://github.com/turbo-tan/tqllm/releases)

<a id="overview"></a>

## 📢 Overview

tqLLM runs large open models on the hardware you already have: one C++ program for NVIDIA (CUDA), Apple Silicon
(Metal) and older AMD cards (Vulkan); small dense models also run on the CPU alone. It serves an OpenAI-compatible API, a chat page and a live monitor. Its own
weight formats and speculative decoding make big models fit and answer fast on consumer cards, and models too big for
the card keep their experts and older context in system memory.

<a id="install-and-run"></a>
<a id="quick-start"></a>

## 🚀 Quick Start

<details name="quick-start-platform" open>
<summary><strong>Mac</strong> (Apple Silicon, macOS 15 or newer)</summary>

```sh
curl -fsSL https://tqllm.com/install.sh | bash   # or: brew install turbo-tan/tap/tqllm
tqllm                                            # starts the server; the first run downloads Qwen3.8-27B
tqllm models                                     # the downloaded models; tqllm asks which one to serve
```

`tqllm settings` makes a file `settings.yaml` and prints where it is. Name another default model there (from Hugging
Face or a file of yours), its drafter, and the context. Options on the command line come first, then this file, then the
choice for your computer.

More: [Mac guide](docs/guides/mac.md)

</details>

<details name="quick-start-platform">
<summary><strong>Linux, pip</strong> (RTX 30 / 40 / 50 or GB10, driver 580+, Ubuntu 22.04 or newer)</summary>

```sh
sudo apt install python3-venv                    # once, on a fresh Ubuntu
python3 -m venv ~/tqllm && . ~/tqllm/bin/activate
pip install tqllm
tqllm serve                                      # downloads Muse-Glimmer-1.5-30B on the first run (3.9: Qwen3.8-27B)
```

RTX 20 runs Qwen4 from the Docker image or a [source build](docs/guides/quickstart.md#native-build), not from the wheel: a
contributor tested it on two RTX 2080 Ti (source build), the release check has not been run on RTX 20; FITQ files need an
RTX 30 or newer. Tesla V100 needs a source build. GTX 16, T4 and A100 are not tested.

</details>

<details name="quick-start-platform">
<summary><strong>Docker</strong> (Linux or WSL 2, NVIDIA Container Toolkit)</summary>

One multi-platform tag covers x86-64 (RTX 20 / 30 / 40 / 50) and arm64 (GB10 / DGX Spark).

```sh
docker pull ghcr.io/turbo-tan/tqllm:latest       # or: docker pull ytan2000/tqllm:latest
docker compose up                                # in a checkout of this repo: serves models/model.gguf
```

More: [Docker quick start](docs/guides/quickstart.md#docker-quick-start)

</details>

<details name="quick-start-platform">
<summary><strong>Windows</strong> (native build, or Docker through WSL 2)</summary>

Build `tqserve.exe` with MSVC and CUDA: [Windows guide](docs/guides/windows.md). The mixture-of-experts models do
not run on native Windows yet; use the Docker image through WSL 2 for them.

</details>

<details name="quick-start-platform">
<summary><strong>Source build</strong> (Tesla V100, AMD Vulkan, your own GGUF)</summary>

[Native build](docs/guides/quickstart.md#native-build) | [Vulkan guide](docs/guides/vulkan.md) |
[Tokenizer conversion](docs/guides/quickstart.md#tokenizer-conversion)

</details>

Then open [localhost:8086](http://localhost:8086/) to chat, or point your app at `http://localhost:8086/v1`:

```sh
curl http://localhost:8086/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Explain a hash map."}],"max_tokens":128}'
```

<a id="contents"></a>

## 🧭 Contents

- [News](#news)
- [Overview](#overview)
- [Quick Start](#quick-start)
- [Model and device support matrix](#model-and-device-support-matrix)
- [Recommended setup per GPU memory](#recommended-setup)
- [Performance](#performance)
- [Acceleration techniques](#acceleration-techniques)
- [Weight preparation](#weight-preparation)
- [Interfaces and documentation](#interfaces-and-documentation)
- [License and attribution](#license-and-attribution)

<a id="models"></a>
<a id="model-and-device-support-matrix"></a>

## 🧩 Model and device support matrix

A ✓ marks hardware a released version of tqLLM runs the model on. File formats, GPU memory use and what each check
covered are in [Supported models](docs/SUPPORTED.md).

<table>
<thead>
<tr>
  <th scope="col" align="left">Model</th>
  <th scope="col" align="left">Files</th>
  <th scope="col" align="center"><img src="https://raw.githubusercontent.com/turbo-tan/tqllm/main/docs/assets/platform-icons/linux.svg" width="22" height="22" alt=""><br>Linux<br><sub>NVIDIA CUDA</sub></th>
  <th scope="col" align="center"><img src="https://raw.githubusercontent.com/turbo-tan/tqllm/main/docs/assets/platform-icons/monitor.svg" width="22" height="22" alt=""><br>Windows<br><sub>native, CUDA</sub></th>
  <th scope="col" align="center"><img src="https://raw.githubusercontent.com/turbo-tan/tqllm/main/docs/assets/platform-icons/apple.svg" width="22" height="22" alt=""><br>macOS<br><sub>Apple silicon</sub></th>
  <th scope="col" align="center"><img src="https://raw.githubusercontent.com/turbo-tan/tqllm/main/docs/assets/platform-icons/nvidia.svg" width="22" height="22" alt=""><br>GB10<br><sub>DGX Spark</sub></th>
  <th scope="col" align="center"><img src="https://raw.githubusercontent.com/turbo-tan/tqllm/main/docs/assets/platform-icons/amd.svg" width="22" height="22" alt=""><br>AMD<br><sub>Vulkan</sub></th>
  <th scope="col" align="center"><img src="https://raw.githubusercontent.com/turbo-tan/tqllm/main/docs/assets/platform-icons/cpu.svg" width="22" height="22" alt=""><br>CPU only<br><sub>no GPU</sub></th>
</tr>
</thead>
<tbody>
<tr>
  <td nowrap><img src="https://raw.githubusercontent.com/turbo-tan/tqllm/main/docs/assets/model-icons/qwen.svg" width="20" height="20" alt="">&nbsp;<strong>Qwen4-35B-A3B</strong></td>
  <td><a href="https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF">Unsloth GGUF</a> (UD-IQ4_XS), <a href="https://huggingface.co/YTan2000/Qwen4-35B-A3B-TQX">TQX_M, TQX_mini</a>, TQ_XS, <a href="docs/models/qwen4exp-fitq.md">FITQ</a>, MLX MXFP4 (<a href="docs/models/qwen4-35b-a3b.md">guide</a>)</td>
  <td align="center">✓<sup>V</sup></td><td></td><td align="center">✓</td><td align="center">✓</td><td align="center">✓</td><td></td>
</tr>
<tr>
  <td nowrap><img src="https://raw.githubusercontent.com/turbo-tan/tqllm/main/docs/assets/model-icons/qwen.svg" width="20" height="20" alt="">&nbsp;<strong>Qwen3.8-27B</strong><br><sub>and fine-tunes</sub></td>
  <td><a href="https://huggingface.co/YTan2000/Qwen3.8-27B-TQ">TQ files</a>, K-quant and IQ GGUFs, EXL3, <a href="docs/guides/mac.md">MLX 4-bit</a> (<a href="docs/models/qwen3.8-27b.md">guide</a>)</td>
  <td align="center">✓</td><td align="center">✓</td><td align="center">✓</td><td align="center">✓</td><td></td><td></td>
</tr>
<tr>
  <td nowrap><img src="https://raw.githubusercontent.com/turbo-tan/tqllm/main/docs/assets/model-icons/qwen.svg" width="20" height="20" alt="">&nbsp;<strong>Qwen3.8-Flash-Next</strong><br><sub>125B MoE</sub></td>
  <td><a href="https://huggingface.co/YTan2000/Qwen3.8-Flash-Next-tqLLM">tqLLM files</a>, public IQ3_S / Q2_0 GGUF, Unsloth GGUFs, NVFP4 experts (<a href="docs/models/qwen3.8-flash-next.md">guide</a>)</td>
  <td align="center">✓</td><td></td><td></td><td align="center">✓</td><td></td><td></td>
</tr>
<tr>
  <td nowrap><img src="https://raw.githubusercontent.com/turbo-tan/tqllm/main/docs/assets/model-icons/meta.svg" width="20" height="20" alt="">&nbsp;<strong>Muse-Glimmer-1.5-30B</strong><br><sub>text + vision</sub></td>
  <td><a href="https://huggingface.co/YTan2000/Muse-Glimmer-1.5-30B-TQ">TQ_XS..TQ_L GGUFs</a>, <a href="https://huggingface.co/YTan2000/Muse-Glimmer-1.5-30B-TQX">TQX_M, TQX_S, TQX_XS</a>, HF BF16, FQ4, NVFP4, MLX Q4-g64 (<a href="docs/models/muse-glimmer-15.md">guide</a>)</td>
  <td align="center">✓<sup>V</sup></td><td></td><td align="center">✓</td><td align="center">✓</td><td align="center">✓</td><td></td>
</tr>
<tr>
  <td nowrap><img src="https://raw.githubusercontent.com/turbo-tan/tqllm/main/docs/assets/model-icons/meta.svg" width="20" height="20" alt="">&nbsp;<strong>Muse Glimmer 30B</strong></td>
  <td><a href="https://huggingface.co/unsloth/Muse-Glimmer-30B-GGUF">Unsloth GGUF</a> (UD-Q4_K_XL), TQ3_4S</td>
  <td align="center">✓</td><td></td><td></td><td></td><td></td><td></td>
</tr>
<tr>
  <td nowrap><img src="https://raw.githubusercontent.com/turbo-tan/tqllm/main/docs/assets/model-icons/deepseek.svg" width="20" height="20" alt="">&nbsp;<strong>DeepSeek-V4.1-Flash</strong><br><sub>1017, 1214</sub></td>
  <td>GGUF (e.g. Unsloth UD-IQ2_XXS) or EXL3 folder (<a href="docs/models/deepseek41.md">guide</a>)</td>
  <td align="center">✓</td><td></td><td></td><td></td><td></td><td></td>
</tr>
<tr>
  <td nowrap><img src="https://raw.githubusercontent.com/turbo-tan/tqllm/main/docs/assets/model-icons/mistral.svg" width="20" height="20" alt="">&nbsp;<strong>NemoChonk Nano 95B-A7B</strong></td>
  <td><a href="https://huggingface.co/YTan2000/NemoChonk-Nano-95B-A7B-TQX">TQX_M</a>, official HF folder, llama.cpp <code>nemochonk</code> GGUF + vision (<a href="docs/models/nemochonk.md">notes</a>)</td>
  <td align="center">✓</td><td></td><td></td><td></td><td></td><td></td>
</tr>
<tr>
  <td nowrap><img src="https://raw.githubusercontent.com/turbo-tan/tqllm/main/docs/assets/model-icons/mistral.svg" width="20" height="20" alt="">&nbsp;<strong>NemoChonk Flash 422B-A24B</strong></td>
  <td>official HF folder, EXL3 folder, llama.cpp <code>nemochonk</code> GGUF (MXFP4_MOE tested) (<a href="docs/models/nemochonk.md">notes</a>)</td>
  <td align="center">✓</td><td></td><td></td><td align="center">✓</td><td></td><td></td>
</tr>
<tr>
  <td nowrap><img src="https://raw.githubusercontent.com/turbo-tan/tqllm/main/docs/assets/model-icons/qwen.svg" width="20" height="20" alt="">&nbsp;<strong>Qwen3.5-architecture dense, small</strong></td>
  <td>GGUF (2B Q8_0 tested), CPU-only source build (<a href="docs/SUPPORTED.md">details</a>)</td>
  <td></td><td></td><td></td><td></td><td></td><td align="center">✓</td>
</tr>
<tr>
  <td nowrap><img src="https://raw.githubusercontent.com/turbo-tan/tqllm/main/docs/assets/model-icons/gemma.svg" width="20" height="20" alt="">&nbsp;<strong>Gemma 4 E4B / E2B</strong></td>
  <td>GGUF (Q8_0 tested) (<a href="docs/models/gemma4.md">guide</a>)</td>
  <td align="center">✓</td><td></td><td></td><td></td><td></td><td></td>
</tr>
<tr>
  <td nowrap><img src="https://raw.githubusercontent.com/turbo-tan/tqllm/main/docs/assets/model-icons/nvidia.svg" width="20" height="20" alt="">&nbsp;<strong>Nemotron-H</strong><br><sub>Nemotron-3-Nano-30B-A3B</sub></td>
  <td>GGUF (Q4_K_M tested) (<a href="docs/models/nemotron-h.md">guide</a>)</td>
  <td align="center">✓</td><td></td><td></td><td align="center">✓</td><td></td><td></td>
</tr>
<tr>
  <td nowrap><img src="https://raw.githubusercontent.com/turbo-tan/tqllm/main/docs/assets/model-icons/zhipu.svg" width="20" height="20" alt="">&nbsp;<strong>GLM-5.3-Flash</strong></td>
  <td>GSQ GGUF (<a href="docs/models/glm-5.3-flash.md">guide</a>)</td>
  <td></td><td></td><td></td><td align="center">✓</td><td></td><td></td>
</tr>
<tr>
  <td nowrap><img src="https://raw.githubusercontent.com/turbo-tan/tqllm/main/docs/assets/model-icons/minimax.svg" width="20" height="20" alt="">&nbsp;<strong>MiniMax-M3.1-Flash</strong></td>
  <td>EXL3 folder (<a href="docs/models/minimax-m3.1-flash.md">guide</a>)</td>
  <td></td><td></td><td></td><td align="center">✓</td><td></td><td></td>
</tr>
<tr>
  <td nowrap><strong>Inkling-2-Mini</strong><br><sub>26B looped MoE</sub></td>
  <td>official checkpoint folder, <code>inkling2_loop</code> GGUFs (<a href="docs/models/inkling2.md">guide</a>)</td>
  <td align="center">✓</td><td></td><td align="center">✓</td><td align="center">✓</td><td align="center">✓</td><td></td>
</tr>
<tr>
  <td nowrap><strong>Nanbeige4.3-3B</strong></td>
  <td>BF16 folder, TQT overlay (<a href="docs/models/nanbeige.md">guide</a>)</td>
  <td align="center">✓<sup>V</sup></td><td></td><td></td><td></td><td></td><td></td>
</tr>
</tbody>
</table>

<sup>V</sup> also runs on Tesla V100 (`sm_70`) with a [source build](docs/guides/quickstart.md#native-build).

<details>
<summary><strong>Hardware notes</strong></summary>

- **Linux NVIDIA:** RTX 30 / 40 / 50 from the Docker image and the pip wheel; RTX 20 (Qwen4) from the Docker image or a source build; Tesla V100 from a source build.
  DeepSeek-V4.1-Flash and NemoChonk were checked on two RTX 3090s with system RAM for the experts; Qwen3.8-Flash-Next
  needs a 24 GB GPU and 64 GB RAM.
- **Qwen3.5 / 3.6 27B:** same formats as Qwen3.8-27B, on NVIDIA (Linux and native Windows).
- **Windows:** the dense Qwen3.5 / 3.6 / 3.8 27B models run on native Windows, also across two GPUs
  ([Windows guide](docs/guides/windows.md)). The mixture-of-experts models do not run on native Windows yet; use WSL 2.
- **AMD Vulkan:** RX 580 8 GB (Polaris) and newer, source build; mixture-of-experts models keep their routed experts
  in system RAM. Other GGUFs that run there: [Vulkan guide](docs/guides/vulkan.md#what-runs).
- **CPU only (3.6.0):** Qwen3.5-architecture dense GGUFs, from a source build with `-DTQLLM_CUDA=OFF -DTQLLM_CPU=ON`
  on Linux or Windows (checked with a 2B Q8_0 file).
- Not verified yet: Qwen3.5 / 3.6 mixture-of-experts GGUFs (`qwen35moe`).

</details>

<a id="recommended-setup"></a>

## 🎯 Recommended setup per GPU memory

<table>
<thead>
<tr><th>GPU memory</th><th>Chats and documents</th><th>Very long documents (100K+)</th></tr>
</thead>
<tbody>
<tr>
<td>8 GB (AMD RX 580, Vulkan)</td>
<td colspan="2">Qwen4-35B-A3B, up to 128K context with DFlash2 (<a href="CHANGELOG.md#330-2026-12-17">3.3.0 notes</a>); or Inkling-2-Mini with 64 GB RAM (<a href="docs/guides/vulkan.md">Vulkan guide</a>)</td>
</tr>
<tr>
<td>12 GB NVIDIA</td>
<td colspan="2">Qwen3.8-27B TQ tiers: short contexts only, one or two users (<code>--np 2</code>); no measured table yet (<a href="docs/guides/choose-your-setup.md#12-gb-and-smaller">details</a>)</td>
</tr>
<tr>
<td>16 GB NVIDIA (RTX 5060 Ti, 4060 Ti 16 GB, 4080)</td>
<td>Qwen3.8-27B TQ_XS + DFlash2, <code>--kv tq3</code></td>
<td>Qwen3.8-27B TQ_XS-QSA + DFlash2, <code>--kv tq3 --qsa-from 49152</code></td>
</tr>
<tr>
<td>24 GB NVIDIA (RTX 3090, 4090)</td>
<td>Qwen3.8-27B TQ3_4S-v2 + DFlash2</td>
<td>Qwen3.8-27B TQ_L-QSA + DFlash2, <code>--kv turbo4 --qsa-from 49152</code></td>
</tr>
<tr>
<td>24 GB NVIDIA + 64 GB RAM</td>
<td colspan="2">Qwen3.8-Flash-Next (125B MoE)</td>
</tr>
<tr>
<td>32 GB NVIDIA (RTX 5090)</td>
<td>Qwen3.8-27B TQ_L + DFlash2, or Flash-Next</td>
<td>Flash-Next</td>
</tr>
<tr>
<td>DGX Spark / GB10 (128 GB)</td>
<td>Qwen3.8-27B TQ3_4S-v2 + DFlash2</td>
<td>Qwen3.8-27B, <code>--context 131072</code> or more</td>
</tr>
<tr>
<td>Mac (Apple Silicon)</td>
<td colspan="2">see the <a href="docs/guides/mac.md">Mac guide</a></td>
</tr>
</tbody>
</table>

Start lines, files and measured speeds for each row: [Choose a setup](docs/guides/choose-your-setup.md).

<a id="performance"></a>

## 📊 Performance

Decode and prefill rates are tokens per second for the stated workload. Full tables, methods and reproduction:
[Benchmarks](docs/BENCHMARKS.md).

<details open>
<summary><h3><img src="https://raw.githubusercontent.com/turbo-tan/tqllm/main/docs/assets/model-icons/mistral.svg" width="24" height="24" alt=""> NemoChonk Flash 422B and Nano 95B</h3></summary>

One request at a time, greedy (3.6.0). Flash: one fresh launch per row, 256 output tokens, all of them reasoning. Nano:
medians of 3 cold launches; prefill and chat decode are separate tests.

| Model and setup | Context | Prompt tokens | Prefill | Decode |
|---|---:|---:|---:|---:|
| Flash 422B MXFP4_MOE, 2x RTX 3090 + 125 GB RAM, `--split layer`, `TQLLM_HOST_TIER=85`, MTP | 262144 | 259,304 | 609.8 tok/s | 15.5 tok/s |
| Flash 422B MXFP4_MOE, 1x RTX 3090 + 125 GB RAM, MTP | 65536 | 63,701 | 641.6 tok/s | 14.1 tok/s |
| Nano 95B, RTX 3090 capped at 8 GB | 32768 | 4K (prefill test) | 2,719 tok/s | 86.8 tok/s (chat) |
| Nano 95B, RTX 3090 capped at 10 GB | 32768 | 4K (prefill test) | 2,810 tok/s | 90.8 tok/s (chat) |

</details>

<details open>
<summary><h3><img src="https://raw.githubusercontent.com/turbo-tan/tqllm/main/docs/assets/model-icons/qwen.svg" width="24" height="24" alt=""> Qwen4-35B-A3B</h3></summary>

- Qwen4-35B-A3B (Unsloth UD-IQ4_XS) on one RTX 3090, exact mode, default drafter (3.9.0): code at **503 tok/s** in a short
  chat, **438** with 32K tokens in the chat, **397** with 128K; prose at 295, 244 and 222 tok/s
  ([every length](docs/BENCHMARKS.md#writing-speed-in-long-chats-390)).
- Same file and card with MTP drafting (3.0.0): short prompts decode at 420 tok/s on code and 300 tok/s on prose, and a
  **261K-token** prompt gets its first token in **48 s** ([method and every length](docs/BENCHMARKS.md)).
- `--drafter auto` (3.3.0), one RTX 3090, UD-IQ4_XS: HumanEval+ coding decode 638 tok/s (pass 93.3 %), greedy
  312 tok/s, sampled (temp 1.0) 238 tok/s.
- RTX 5060 Ti 16 GB, UD-IQ4_XS, 1,024-token greedy story (3.4.0): 128.1 tok/s.
- Mac, M5 Pro, MXFP4, BF16 K/V, `--exact on` (3.2.0): prefill 2,782 / 2,693 / 2,625 tok/s at 8K / 32K / 64K.

</details>

<details>
<summary><h3><img src="https://raw.githubusercontent.com/turbo-tan/tqllm/main/docs/assets/model-icons/meta.svg" width="24" height="24" alt=""> Muse-Glimmer-1.5-30B</h3></summary>

- DFlash2 speculative decoding (`-md`): **274 tok/s** code and **203 tok/s** reasoning on one RTX 3090 with
  byte-identical greedy output; **90.91 %** GPQA Diamond (180/198); **289 tok/s** on two RTX 3090s.
- Independent `-ctk` / `-ctv` `q8_0` / `q4_0` global NoPE KV up to **1M context** on one 24 GB RTX 3090; Tesla V100
  (`sm_70`) up to 288K context.

Single RTX 3090 (`sm_86`, `--context 8192 --np 1 --mmproj`). Held-out KLD vs BF16 is measured across 16,112 positions
on GB10.

| Variant | Size (file bpw) | KLD vs BF16 (mean / med) | Top1 | GSM8K-200 | 3090 warm decode | 5.2K prefill | Peak VRAM (with mmproj) |
|---|---|---:|---:|---:|---:|---:|---:|
| `TQ_XS` | 11.80 GB (3.39) | 0.10554 / 0.01577 | 89.85 % | 98.0 % (196/200) | 46.9 tok/s (152.1 with DFlash2) | 2,473.8 tok/s | 14,606 MiB |
| `TQ_S` | 11.97 GB (3.44) | 0.10399 / 0.01483 | 89.94 % | 98.0 % (196/200) | 46.8 tok/s (155.9 with DFlash2) | 2,482.9 tok/s | 14,726 MiB |
| `TQ_M` | 12.52 GB (3.60) | 0.07286 / 0.00988 | 92.18 % | 98.0 % (196/200) | 46.4 tok/s (122.8 with DFlash2) | 2,469.2 tok/s | 15,248 MiB |
| `TQ_L` | 15.12 GB (4.34) | 0.03788 / 0.00353 | 95.20 % | 98.0 % (196/200) | 45.5 tok/s (273.9 text with DFlash2) | 2,436.9 tok/s | 17,744 MiB |

<p align="center">
  <img src="https://tqllm.com/assets/tqllm-3.9.0.png" alt="tqLLM 3.9.0" width="760">
</p>

</details>

<details>
<summary><h3><img src="https://raw.githubusercontent.com/turbo-tan/tqllm/main/docs/assets/model-icons/qwen.svg" width="24" height="24" alt=""> Qwen3.8-27B</h3></summary>

RTX 3090, TQ_L-QSA + DFlash2-TQ3, turbo4 KV, mean of 3 prompts (1.6.0): 128K 182.2 tok/s, 256K 170.5 tok/s with
QSA on, against 143.6 and 119.5 tok/s with full attention. Tables for 16 GB, 24 GB, 32 GB cards, GB10 and Flash-Next:
[Choose a setup](docs/guides/choose-your-setup.md).

</details>

<details>
<summary><h3><img src="https://raw.githubusercontent.com/turbo-tan/tqllm/main/docs/assets/model-icons/deepseek.svg" width="24" height="24" alt=""> DeepSeek-V4.1-Flash</h3></summary>

2x RTX 3090 (8,318-token prompt, `--context 409600`, 128 greedy tokens, medians of passes 6-8, 3.3.0):
GSQ-RCO-IQ1_M 880 tok/s prefill / 36.2 tok/s decode, UD-IQ2_XXS 494 / 19.4. Setup: [guide](docs/models/deepseek41.md).

</details>

<details>
<summary><h3>Other models</h3></summary>

- <img src="https://raw.githubusercontent.com/turbo-tan/tqllm/main/docs/assets/model-icons/gemma.svg" width="16" height="16" alt=""> Gemma 4, RTX 3090, `gemma-4-E4B-it-Q8_0`
  (3.2.0): 6,614 tok/s prefill and 120.6 tok/s decode.
- <img src="https://raw.githubusercontent.com/turbo-tan/tqllm/main/docs/assets/model-icons/nvidia.svg" width="16" height="16" alt=""> Nemotron-H, GB10,
  `Nemotron-3-Nano-30B-A3B` Q4_K_M, one request (3.2.0): decode 74.5 tok/s; prefill 1,750 / 871 tok/s at 8K / 32K
  prompt tokens.
- <img src="https://raw.githubusercontent.com/turbo-tan/tqllm/main/docs/assets/model-icons/meta.svg" width="16" height="16" alt=""> Muse Glimmer 30B, RTX 3090,
  `Muse-Glimmer-30B-TQ3_4S` (3.2.0): prefill 488.8 / 1,397 tok/s (short / long prompt) and decode 52.9 / 51.3 tok/s.
- Nanbeige4.3-3B, RTX 3090, same engine and greedy decoding (3.1.0): TQT decodes at about 160 tok/s against 52 tok/s
  for BF16, and both score 93 and 92 of 100 on a GSM8K-100 sample.
- AMD RX 580 8 GB: [Vulkan guide](docs/guides/vulkan.md#measured-rx-580-8-gb-ryzen-5-3600-ddr4-3200-pcie-30-x8-2026-11-28).

</details>

<a id="key-features"></a>
<a id="acceleration-techniques"></a>

## ⚡ Acceleration techniques

- **Own weight formats:** TQ3_4S, TQ_XS..TQ_L, TQV-12, TQT and FNT, plus FITQ and EXL3 folders
  ([weight formats](docs/reference/formats.md)).
- **Speculative decoding:** DFlash2 and native MTP drafters, `--drafter auto`, DSpark for DeepSeek, and an exact mode
  (`--exact on`) whose greedy output matches plain decoding ([guide](docs/guides/speculative-decoding.md)).
- **Long context:** QSA sparse attention past a set position, compressed K/V (`--kv tq3`, `turbo4`, independent
  `-ctk` / `-ctv` `q8_0` / `q4_0`), and older K/V moved to system RAM ([long context](docs/guides/long-context.md)).
- **Big MoE models on small cards:** experts spill to system RAM and, past RAM, are read from NVMe.
- **Fast prefill:** Tensor-Core FlashAttention-2 and INT8 prefill on CUDA; the matrix unit (NAX) on Apple M5.
- **Several GPUs:** `--split layer` across two GPUs, in one process or one per GPU, with or without NCCL
  ([multi-GPU](docs/guides/multi-gpu.md)).
- **Per-flag reference:** [options](docs/reference/options.md) and [flags](docs/FLAGS.md).

<a id="weight-preparation"></a>

## 🧪 Weight preparation

- Ready-made files: [YTan2000 on Hugging Face](https://huggingface.co/YTan2000) (TQ, TQT and MLX files, DFlash2 drafters).
- Make your own: [TQT](docs/guides/tqt.md), [TQV-12](docs/guides/tqv12.md) and [FNT](docs/guides/fnt.md) guides.
- Bring your own GGUF: [tokenizer conversion](docs/guides/quickstart.md#tokenizer-conversion); a new architecture:
  [adding a model](docs/guides/adding-a-model.md).

<a id="interfaces-and-documentation"></a>

## 🔌 Interfaces and documentation

- **OpenAI-compatible API** at `/v1`, many users at once (`--np`), and one address in front of several machines
  ([`--peer`](docs/reference/options.md)).
- **tqChat**, the chat page at `/`; the [monitor](docs/MONITOR.md) at `/monitor`; image input;
  [embeddings](docs/guides/embeddings.md).
- **Coding agents:** `tqllm claude`, `tqllm codex` or `tqllm opencode` ([setup](docs/guides/coding-agents.md)).
- **Docs:** [documentation index](docs/README.md) | [supported models](docs/SUPPORTED.md) |
  [choose a setup](docs/guides/choose-your-setup.md) | [architecture](docs/ARCHITECTURE.md)

![Prefill and output rates together in the tqLLM monitor](https://raw.githubusercontent.com/turbo-tan/tqllm/main/docs/demos/monitor/completed.png)

<a id="contribute-and-credits"></a>
<a id="license-and-attribution"></a>

## 📜 License and attribution

Build, test and contribution rules: [CONTRIBUTING.md](CONTRIBUTING.md). Source map: [architecture](docs/ARCHITECTURE.md).

Built on work from Qwen, ggml/llama.cpp, Google Research, z-lab, Tom Turney,
spiritbuun, turboderp ([ExLlamaV3](https://github.com/turboderp-org/exllamav3): the trellis format and kernels behind
X3 and our EXL3 support), [@Scoobylolo](https://github.com/Scoobylolo) (the TQV-12, TQT and FNT weight formats with their
quantisers, and a large part of the Flash-Next and Qwen3.8 engine work: 32 merged pull requests, see
[Credits](docs/CREDITS.md)), [@Robinlovelace](https://github.com/Robinlovelace) (Robin Lovelace: Qwen4-35B-A3B on 16 GB RTX 5060 Ti cards), [@fdematos](https://github.com/fdematos) (NemoChonk Flash 422B, DeepSeek-V4.1 reviews, Qwen4 UD-Q8_K_XL with MTP) and the contributors listed in [Credits](docs/CREDITS.md).
Third-party notices remain in [NOTICE](NOTICE). Thank you to our community testers.

tqLLM is created by David Y. Tan and licensed under Apache-2.0: if you copy or redistribute it, keep the
[NOTICE](NOTICE) file's credit with your copy. Built something better on tqLLM? Post the credit on X (tag @coffeecup2020); work that drops the credit is not
merged, listed or supported ([policy](AGENTS.md#credit-when-you-build-on-tqllm)). Model weights and third-party components retain their own licences.

Model and platform icons identify supported models and hardware only; they are trademarks of their owners and come
from open icon sets ([sources and licences](docs/assets/model-icons/NOTICE.md)).
