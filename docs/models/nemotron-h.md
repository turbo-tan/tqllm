# Nemotron-H

[Supported models](../SUPPORTED.md) / [Documentation](../README.md) / [Benchmarks](../BENCHMARKS.md)

Nemotron-H models mix Mamba-2 layers with a few attention layers; the MoE versions add routed experts. The tested model is
Nemotron-3-Nano-30B-A3B: 52 layers, 128 experts, 6 active per token.

## Files

A GGUF with architecture `nemotron_h` or `nemotron_h_moe`. Hugging Face folders do not load.

| File | Size | Status |
|---|---|---|
| [unsloth/Nemotron-3-Nano-30B-A3B-GGUF](https://huggingface.co/unsloth/Nemotron-3-Nano-30B-A3B-GGUF), `Q4_K_M` | 24.6 GB | `Q4_K_M` is the tested format |
| the same repo, `IQ4_XS` | 18.2 GB | not tested |
| [bartowski/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF](https://huggingface.co/bartowski/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF), `IQ4_XS` | 18.0 GiB | tested on an RTX 3090: loads, passes the full quality check |
| [mradermacher/Nemotron-Labs-Cascade-3-30B-A3B-GGUF](https://huggingface.co/mradermacher/Nemotron-Labs-Cascade-3-30B-A3B-GGUF), `IQ4_XS` | 18.0 GiB | loads on an RTX 3090; one thinking check of the quality check fails (answer cut off after the thinking) |
| the dense Nemotron-H models and the 120B MoE | | the engine reads their settings; not tested |

## Hardware

- **DGX Spark / GB10:** tested.
- **24 GB NVIDIA cards:** the whole model has to fit on the card. `Q4_K_M` takes 22.9 GiB for the weights alone, which
  leaves about 1 GiB for everything else, so I suggest an `IQ4_XS` file: Nemotron 3.5 Lightning `IQ4_XS` runs on an RTX 3090 with
  16K context in 19.0 GiB of card memory.
- The engine accepts compute capability 7.0 and newer. Native Windows: not tested. Mac, AMD (Vulkan) and CPU only: not
  supported.

## Run it

DGX Spark / GB10:

```sh
hf download unsloth/Nemotron-3-Nano-30B-A3B-GGUF Nemotron-3-Nano-30B-A3B-Q4_K_M.gguf --local-dir models
tqserve --model models/Nemotron-3-Nano-30B-A3B-Q4_K_M.gguf --context 32768 --reasoning on --port 8086
```

24 GB NVIDIA card (tested with Nemotron 3.5 Lightning on an RTX 3090):

```sh
hf download bartowski/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF NVIDIA-Nemotron-3.5-Lightning-30B-A3B-IQ4_XS.gguf --local-dir models
tqserve --model models/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-IQ4_XS.gguf --context 16384 --reasoning on --port 8086
```

## What works

| Feature | State |
|---|---|
| Text, streaming | yes |
| Sampling and penalties | yes |
| Tool calls | the model writes the call format the server reads; not tested |
| Several users | no, `--np 1` only |
| Drafting (`-md`, `--mtp`) | no; MTP blocks in a file are not used |
| Prompt cache between turns | no; every request reads its whole prompt |
| Images | no |
| Two GPUs | no |

## Speed

GB10, `Q4_K_M`, one request ([3.2.0 notes](../../CHANGELOG.md)): decode 74.5 tok/s; prefill 1,750 tok/s on an 8K prompt
and 871 tok/s on a 32K prompt.

## Known limits

- Long prompts are slow for this model: the prefill rate halves from 8K to 32K.
- The engine takes only the model, the tokenizer, `--context` and `--np 1`. K/V format, memory fit, expert offload,
  drafter and split options have no effect on it.
