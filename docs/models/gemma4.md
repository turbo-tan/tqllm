# Gemma 4 E4B and E2B

[Supported models](../SUPPORTED.md) / [Documentation](../README.md) / [Benchmarks](../BENCHMARKS.md)

[Gemma 4 E4B](https://huggingface.co/google/gemma-4-E4B-it) and [E2B](https://huggingface.co/google/gemma-4-E2B-it) are
small dense models. tqLLM serves their text part.

## Files

One GGUF file; the tokenizer and chat template are read from it.

| File | Size | Status |
|---|---|---|
| `gemma-4-E4B-it-Q8_0.gguf` from [unsloth/gemma-4-E4B-it-GGUF](https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF) or [ggml-org/gemma-4-E4B-it-GGUF](https://huggingface.co/ggml-org/gemma-4-E4B-it-GGUF) | 8.2 / 8.0 GB | E4B `Q8_0` is the tested format |
| `gemma-4-E2B-it-Q8_0.gguf` from [unsloth/gemma-4-E2B-it-GGUF](https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF) or [ggml-org/gemma-4-E2B-it-GGUF](https://huggingface.co/ggml-org/gemma-4-E2B-it-GGUF) | 5.0 GB | supported by the engine; no published measurement |
| Other quantizations, BF16 | | not tested |
| 12B and 31B | | the engine knows their shapes; not tested |
| 26B-A4B (mixture of experts) | | refused at load |

## Hardware

- **RTX 3090:** tested.
- **Other NVIDIA cards:** the engine accepts compute capability 7.0 (Tesla V100) and newer; not tested.
- **GB10, native Windows:** not tested. **Mac, AMD (Vulkan), CPU only:** not supported.

## Run it

24 GB NVIDIA (tested on an RTX 3090; the file is 8.2 GB, so smaller cards may do, not tested):

```sh
hf download unsloth/gemma-4-E4B-it-GGUF gemma-4-E4B-it-Q8_0.gguf --local-dir models
tqserve --model models/gemma-4-E4B-it-Q8_0.gguf --context 8192 --port 8086
```

An 8 GB card (not tested):

```sh
hf download unsloth/gemma-4-E2B-it-GGUF gemma-4-E2B-it-Q8_0.gguf --local-dir models
tqserve --model models/gemma-4-E2B-it-Q8_0.gguf --context 8192 --port 8086
```

## What works

| Feature | State |
|---|---|
| Text, streaming | yes |
| Sampling and penalties | yes |
| Prompt cache between turns | the next turn reuses the kept start of the chat; the sliding window limits how far back it can go |
| Several users | no, `--np 1` only |
| Drafting (`-md`, `--mtp`) | no |
| Images and audio | no, also not with an `mmproj` file |
| Reasoning | off by default, as in Gemma's own template. On for the server with `--reasoning on` or `--reasoning-effort high`, for one request with `"chat_template_kwargs": {"enable_thinking": true}`. The thoughts arrive in `reasoning_content`, the answer in `content`, whole and streamed |
| Tool calls | the template passes tools to the model, but the server does not turn Gemma's call format into `tool_calls` |
| Two GPUs | no |

## Speed

RTX 3090, `gemma-4-E4B-it-Q8_0` ([3.2.0 notes](../../CHANGELOG.md)): 6,614 tok/s prefill, 120.6 tok/s decode.

## Known limits

The engine takes only the model, the tokenizer, `--context` and `--np 1`. K/V format, memory fit, drafter and split
options have no effect on it, so choose a context that fits the card.
