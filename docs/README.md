# tqLLM documentation

[Project home](../README.md)

| Start here | Guide |
|---|---|
| Install, Docker, native build and tokenizer conversion | [Quick start](guides/quickstart.md) |
| Which models and files load, on which hardware, and their memory use | [Supported models](SUPPORTED.md) |
| Files, commands and limits per model | [Qwen4-35B-A3B](models/qwen4-35b-a3b.md), [Qwen3.8 / 3.6 / 3.5 27B](models/qwen3.8-27b.md), [Qwen3.8-Flash-Next](models/qwen3.8-flash-next.md), [GLM-5.3-Flash](models/glm-5.3-flash.md), [MiniMax-M3.1-Flash](models/minimax-m3.1-flash.md), [Gemma 4](models/gemma4.md), [Nemotron-H](models/nemotron-h.md); others in [Supported models](SUPPORTED.md) |
| Pick the model and flags for your GPU, with measured speeds | [Choose a setup](guides/choose-your-setup.md) |
| Observe prefill, decode and hardware on the API port | [Runtime monitor](MONITOR.md) |
| Follow a recorded monitor walkthrough | [Monitor demo](demos/monitor/README.md) |
| Run on a Mac (Apple Silicon, Metal) | [Mac](guides/mac.md) |
| Run on an old AMD card (RX 580 and other Vulkan GPUs, experts in RAM) | [Vulkan](guides/vulkan.md) |
| Run Inkling-2-Mini on a Mac (MLX), with measured speeds and quality gates | [Inkling-2-Mini](models/inkling2.md) |
| Run natively on Windows (no WSL) | [Windows](guides/windows.md) |
| Connect coding agents | [Agent setup](guides/coding-agents.md) |
| Add DFlash2 or native MTP drafting | [Speculative decoding](guides/speculative-decoding.md) |
| Fit a long context into GPU and host memory | [TqCache](guides/long-context.md) |
| Serve contextual embeddings (pplx-embed-v2-context, `POST /v1/embeddings`) | [Embeddings](guides/embeddings.md) |
| Choose model weight formats | [Formats](reference/formats.md), [illustrated](reference/formats.html) |
| Make a TQV-12 model (vector-codebook GPTQ, TQ4's size) | [TQV-12](guides/tqv12.md) |
| Make a TQT model (trellis code, TQ4's size, most accurate at 4.125 bpw) | [TQT](guides/tqt.md) |
| Configure serving, sampling and memory | [Options](reference/options.md) |
| Reproduce performance measurements | [Benchmarks](BENCHMARKS.md) |
| Understand the engine: request path, Qwen4 engine, where to start for a task | [Architecture](ARCHITECTURE.md), [kernel map](reference/kernels.html) |
| Add a model architecture | [Adding a model](guides/adding-a-model.md) |
| Add a weight format or kernel patch out of tree | [Plugins](guides/plugins.md) |
| Extend the monitor | [Monitor contributor guide](MONITOR_CONTRIBUTING.md) |
| Acknowledgements and third-party licences | [Credits](CREDITS.md), [NOTICE](../NOTICE) |

Build, test and contribution requirements are in [CONTRIBUTING.md](../CONTRIBUTING.md).
