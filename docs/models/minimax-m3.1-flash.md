# MiniMax-M3.1-Flash

[Supported models](../SUPPORTED.md) / [Documentation](../README.md) / [Benchmarks](../BENCHMARKS.md)

[MiniMax-M3.1-Flash](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash) is a mixture-of-experts model with 428B
parameters, 23B of them active per token. tqLLM serves its text part on one DGX Spark / GB10. The engine is experimental.

## Files

| File | Size | Status |
|---|---|---|
| [vcruz305/MiniMax-M3.1-Flash-EXL3-SAGE-2.15bpw](https://huggingface.co/vcruz305/MiniMax-M3.1-Flash-EXL3-SAGE-2.15bpw), a Hugging Face folder with EXL3 weights | 119.0 GB with the drafter | the file of the [GB10 guide](../guides/gb10-big-moe.md) |
| `dspark/` in the same repo: the DSpark drafter | 2.3 GB | the same |
| GGUF with architecture `minimax-m3` | | the loader takes it; no public file is tested |

The folder loads as downloaded; there is no conversion step.

## Hardware

- **One GB10 (128 GB):** tested.
- **Two linked boxes:** the engine has the path (see [options](../reference/options.md), `--tp-rank`); not tested for this page.
- **Smaller cards:** not tested. The experts of a folder must all fit on the device. With a GGUF the engine can keep a
  part there and read the rest from disk (`--hot-map`).
- NVIDIA RTX 30 (`sm_80`) or newer is required. Native Windows, Mac and AMD (Vulkan) are not supported; on Windows use WSL 2.

## Run it

One GB10:

```sh
hf download vcruz305/MiniMax-M3.1-Flash-EXL3-SAGE-2.15bpw --local-dir minimax
tqserve --model minimax -md minimax/dspark --context 32768 --reasoning on --port 8086
```

## What works

| Feature | State |
|---|---|
| Text, reasoning, streaming | yes; the reasoning is returned apart from the answer |
| Sampling | temperature, `top_p` and `top_k`; presence, repeat and frequency penalties have no effect |
| DSpark drafting (`-md`) | yes; the number of drafted tokens follows the measured acceptance, `--draft-max N` fixes it |
| Several users | no, `--np 1` only |
| Images | no |
| Tool calls | the template passes tools to the model, but the server does not turn MiniMax's call format into `tool_calls` |
| Prompt cache between turns | no; every request reads its whole prompt |

## Speed

GB10, from the [GB10 guide](../guides/gb10-big-moe.md): an 8K prompt reads at about 537 tok/s with a 16K context, and at
492 tok/s with a 32K context. There is no published decode number.

## Known limits

- The greedy text has not been checked against a reference implementation.
- When the context does not fit with FP16 K/V, the engine switches the K/V cache to FP8 by itself and logs it.
- `--exact on` prints a warning: this engine has one path and no exact one.
- The load is refused when the free memory is smaller than the model and drafter files together.
