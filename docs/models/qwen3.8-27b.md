# Qwen3.8-27B, Qwen3.6-27B and Qwen3.5-27B

[Supported models](../SUPPORTED.md) / [Documentation](../README.md) / [Benchmarks](../BENCHMARKS.md)

[Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) is a dense model that mixes linear attention with full attention
layers. Qwen3.6-27B, Qwen3.5-27B and fine-tunes such as Qwopus3.8 have the same architecture and use the same engine,
options and file formats.

## Files

| File | Size | Use |
|---|---|---|
| [YTan2000/Qwen3.8-27B-TQ](https://huggingface.co/YTan2000/Qwen3.8-27B-TQ): `TQ_XS`, `TQ_S`, `TQ_M`, `TQ_L` | 11.9 / 12.6 / 13.1 / 14.7 GB | smallest to best quality |
| the same repo, `TQ_L-QSA` and `qsa/` | 12.0-14.8 GB | very long contexts (sparse attention with `--qsa-from`) |
| the same repo, `drafters/Qwen3.8-27B-DFlash2-TQ3.gguf` | 0.8 GB | DFlash2 drafter |
| [YTan2000/Qwen3.8-27B-TQ3_4S](https://huggingface.co/YTan2000/Qwen3.8-27B-TQ3_4S): `Qwen3.8-27B-TQ3_4S-v2.gguf`, `mmproj-BF16.gguf` | 14.5 / 0.9 GB | the file of most measurements; image encoder |
| [unsloth/Qwen3.8-27B-GGUF](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF) and other K-quant / IQ GGUFs | | supported formats |
| EXL3 folders | | supported |
| [YTan2000/Qwen3.8-27B-MLX-tqLLM](https://huggingface.co/YTan2000/Qwen3.8-27B-MLX-tqLLM) | 15.8 GB | [Mac](../guides/mac.md) |
| [YTan2000/Qwen3.6-27B-TQ3_4S](https://huggingface.co/YTan2000/Qwen3.6-27B-TQ3_4S), [YTan2000/Qwen3.5-27B-TQ3_4S](https://huggingface.co/YTan2000/Qwen3.5-27B-TQ3_4S) | 14.0 / 13.9 GB | the older models; not re-run since 1.7.0 |

Mixture-of-experts files of these families (`qwen35moe`, such as Qwen3.6-35B-A3B) are not verified on NVIDIA. They run on AMD cards
through [Vulkan](../guides/vulkan.md).

## Hardware

- **Tested:** RTX 3090, RTX 4090, RTX 5090, RTX 5060 Ti 16 GB, DGX Spark / GB10, a 48 GB M5 Pro Mac.
- **Native Windows:** yes, also across two GPUs ([guide](../guides/windows.md)).
- **12 GB cards:** the weights alone take about 12 GB, so only short contexts fit; there is no measured table.
- **CPU only:** checked with a small 2B file of this architecture, not with the 27B.
- **AMD (Vulkan):** GGUFs of this architecture load ([guide](../guides/vulkan.md)); the 27B is not tested there.

## Run it

16 GB NVIDIA:

```sh
hf download YTan2000/Qwen3.8-27B-TQ Qwen3.8-27B-TQ_XS.gguf drafters/Qwen3.8-27B-DFlash2-TQ3.gguf --local-dir models
tqserve --model models/Qwen3.8-27B-TQ_XS.gguf -md models/drafters/Qwen3.8-27B-DFlash2-TQ3.gguf \
  --kv tq3 --context 65536
```

24 GB NVIDIA, chats and documents:

```sh
hf download YTan2000/Qwen3.8-27B-TQ3_4S Qwen3.8-27B-TQ3_4S-v2.gguf --local-dir models
hf download YTan2000/Qwen3.8-27B-TQ drafters/Qwen3.8-27B-DFlash2-TQ3.gguf --local-dir models
tqserve --model models/Qwen3.8-27B-TQ3_4S-v2.gguf -md models/drafters/Qwen3.8-27B-DFlash2-TQ3.gguf --context 32768
```

24 GB NVIDIA, documents over 100K tokens:

```sh
hf download YTan2000/Qwen3.8-27B-TQ Qwen3.8-27B-TQ_L-QSA.gguf drafters/Qwen3.8-27B-DFlash2-TQ3.gguf --local-dir models
tqserve --model models/Qwen3.8-27B-TQ_L-QSA.gguf -md models/drafters/Qwen3.8-27B-DFlash2-TQ3.gguf \
  --kv turbo4 --context 262144 --qsa-from 49152
```

DGX Spark / GB10: the 24 GB chat command with `--context 131072`. 32 GB cards, more rows and measured speeds:
[Choose a setup](../guides/choose-your-setup.md).

## What works

| Feature | State |
|---|---|
| Text, reasoning, tool calls, streaming | yes |
| DFlash2 drafting (`-md`) | yes, also with several users; greedy text is the same as without a drafter |
| The model's own MTP head (`--mtp`) | yes, with `--np 1` and a file that has the head |
| Several users (`--np N`) | yes; the context is split evenly between them |
| Images (`--mmproj`) | yes on NVIDIA; image requests decode without MTP drafts; not with `--split layer` |
| Prompt cache between turns | yes, on by default; `--prompt-cache off` reads every prompt afresh ([options](../reference/options.md)) |
| LoRA adapters at run time (`--lora`) | yes, dense GGUF files |
| Two or more GPUs (`--split layer`) | yes, in one PC or over a network; more context and larger files, not a faster single request ([guide](../guides/multi-gpu.md)) |

## Speed

RTX 3090, `TQ3_4S-v2`, greedy ([Benchmarks](../BENCHMARKS.md)): with the DFlash2 drafter 155.2 / 149.9 / 131.0 tok/s
after 2K / 8K / 32K prompts, without it 55.5 / 54.5 / 50.6.

## Known limits

- QSA is approximate: it changes the text. On NVIDIA it runs only with `--qsa-from N` and `--np 1`.
- `--kv-host` and `--kv-compact` do not work with `--split layer`.
- On M1 to M4 Macs greedy text with a drafter can differ from the text without one.
- On 12 GB cards serve one or two users: a fault with four users is still open.
