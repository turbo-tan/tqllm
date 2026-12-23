# Qwen3.8-Flash-Next

[Supported models](../SUPPORTED.md) / [Documentation](../README.md) / [Benchmarks](../BENCHMARKS.md)

[Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) is a mixture-of-experts model with 125B parameters, 6B
of them active per token. On a PC the experts stay in system RAM and the GPU keeps a cache of them, so it runs on one
24 GB card.

## Files

`tqserve` takes a `.tqfn` manifest (a small text file that names the model parts, the MTP head and the draft word list)
or a GGUF.

| File | Size | Status |
|---|---|---|
| [YTan2000/Qwen3.8-Flash-Next-tqLLM](https://huggingface.co/YTan2000/Qwen3.8-Flash-Next-tqLLM): `mixed/` with `flashnext-tqllm.tqfn` | 82.4 GB | tested |
| the same repo without `mixed/`: `flashnext.tqfn`, MTP head, tokenizer, draft word list | 1.5 GB | goes with the next row |
| [ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF), `IQ3_S` | 83.6 GB | tested |
| the same repo, `Q2_0` | 66.4 GB | supported; write your own manifest |
| [unsloth/Qwen3.8-Flash-Next-GGUF](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF) | | supported |
| NVIDIA NVFP4 experts | | tested on GB10 |

## Hardware

- **One 24 GB NVIDIA card (RTX 30 or newer) with 64 GB of RAM:** the smallest supported PC. The published numbers come
  from PCs with more RAM; a PC with exactly 64 GB is not measured.
- **RTX 5090, two RTX 3090s, one or two DGX Spark / GB10:** tested.
- **Native Windows:** not supported yet; use WSL 2. **AMD (Vulkan), CPU only:** not supported. **Mac:** not tested.

## Run it

24 GB or 32 GB NVIDIA, or one GB10, with the public `IQ3_S` file:

```sh
hf download ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF --include "IQ3_S/*" --local-dir fn
mv fn/IQ3_S/* fn/
hf download YTan2000/Qwen3.8-Flash-Next-tqLLM --exclude "mixed/*" --local-dir fn
tqserve --model fn/flashnext.tqfn --tokenizer fn/flashnext-tokenizer.gguf --context 32768 --port 8086
```

The same with tqLLM's own file:

```sh
hf download YTan2000/Qwen3.8-Flash-Next-tqLLM --local-dir fn
tqserve --model fn/flashnext-tqllm.tqfn --tokenizer fn/flashnext-tokenizer.gguf --context 32768 --port 8086
```

Two GPUs in one PC, one process each:

```sh
CUDA_VISIBLE_DEVICES=1 tqserve --model fn/flashnext.tqfn --tokenizer fn/flashnext-tokenizer.gguf --context 131072 \
  --split layer --tp-rank 1 --tp-peer 127.0.0.1 &
CUDA_VISIBLE_DEVICES=0 tqserve --model fn/flashnext.tqfn --tokenizer fn/flashnext-tokenizer.gguf --context 131072 \
  --split layer --tp-rank 0 --port 8086
```

## What works

| Feature | State |
|---|---|
| Text, reasoning, tool calls, streaming | yes |
| Drafting | the MTP head named in the manifest drafts by itself; a DFlash2 drafter is also possible (`-md`) |
| Several users (`--np N`) | yes, checked up to 8 users with the same text as one user; `--kv-unified` shares one context budget between them |
| Images (`--mmproj`) | yes; not with a DFlash2 drafter or `--split experts`, and with `--split layer` only on two ranks with `--np 1` |
| Prompt cache between turns | yes, on by default where memory allows |
| Several GPUs or boxes | `--split layer`: a single request also gets faster; `--split experts`: two GB10s ([guide](../guides/multi-gpu.md)) |

## Speed

One RTX 3090, `IQ3_S`, greedy ([Benchmarks](../BENCHMARKS.md)): short chats 91.6 tok/s; decode after 32K / 64K / 128K prompts
76.4 / 85.1 / 77.1 tok/s; first token after 15.0 / 28.0 / 56.5 s. Other hardware: [RTX 5090](../guides/rtx-5090.md),
[several GPUs](../guides/multi-gpu.md).

## Known limits

- With less RAM than the pinned experts need (about 85 GB for `IQ3_S`), experts are read from the file on demand, which
  is slower.
- There is no default DFlash2 drafter for this model size.
- `--exact off` is faster but skips each token's weakest experts, so the text changes ([options](../reference/options.md)).
