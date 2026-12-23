# GLM-5.3-Flash

[Supported models](../SUPPORTED.md) / [Documentation](../README.md) / [Benchmarks](../BENCHMARKS.md)

[GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash) is a mixture-of-experts model: 45 layers, 288 experts per
layer with 8 active per token, and sparse attention with its own indexer for long contexts. tqLLM serves its text part.
It needs a machine with about 128 GB of memory the GPU can use, such as a DGX Spark / GB10.

## Files

Give `tqserve` a GGUF (architecture `glm5-next` or `glm5next`). For a file in several parts, keep all parts in one
folder and pass the first one. Hugging Face folders of this model (safetensors, EXL3) do not load.

| File | Size | Status |
|---|---|---|
| [pfeifferj/GLM-5.3-Flash-GSQ-RCO-GGUF](https://huggingface.co/pfeifferj/GLM-5.3-Flash-GSQ-RCO-GGUF), `3.0bit` | 117.5 GB | the file of the [GB10 guide](../guides/gb10-big-moe.md) |
| the same repo, `3.5bit` | 137.1 GB | too large for one GB10; not tested |
| [YTan2000/GLM-5.3-Flash-TQ3_4S](https://huggingface.co/YTan2000/GLM-5.3-Flash-TQ3_4S), 4 parts | 109.2 GB (101.7 GiB) | the engine has every tensor type and name the file uses (IQ2_S and Q2_K experts, Q6_K, Q8_0, F32); not re-run with the current release |
| DFlash2 drafter: [Anbeeld/GLM-5.3-Flash-DFlash2-GGUF](https://huggingface.co/Anbeeld/GLM-5.3-Flash-DFlash2-GGUF) (`Q8_0`) | 1.3 GB | the format the engine reads; this copy is not tested |

## Hardware

- **One GB10:** tested.
- **Two linked GB10s:** tested (1.9.0).
- **24 GB and other smaller cards:** not tested. By default every expert has to fit on the device.
- **Native Windows, Mac, AMD (Vulkan):** not supported. On Windows use WSL 2.

## Run it

One GB10, the 3.0-bit file:

```sh
hf download pfeifferj/GLM-5.3-Flash-GSQ-RCO-GGUF GLM-5.3-Flash-GSQ-RCO-3.0bit.gguf --local-dir glm
tqserve --model glm/GLM-5.3-Flash-GSQ-RCO-3.0bit.gguf --context 131072 --reasoning on --port 8086
```

One GB10, the four-part file, which leaves about 8 GB more for the context and a drafter:

```sh
hf download YTan2000/GLM-5.3-Flash-TQ3_4S --include "tq3_4s/*" --local-dir glm
tqserve --model glm/tq3_4s/GLM-5.3-Flash-TQ3_4S.gguf-00001-of-00004.gguf --context 32768 --reasoning on --port 8086
```

To draft with DFlash2, add `-md`:

```sh
hf download Anbeeld/GLM-5.3-Flash-DFlash2-GGUF GLM-5.3-Flash-DFlash2-Q8_0.gguf --local-dir glm
tqserve --model glm/GLM-5.3-Flash-GSQ-RCO-3.0bit.gguf -md glm/GLM-5.3-Flash-DFlash2-Q8_0.gguf \
  --context 32768 --reasoning on --port 8086
```

Two GB10s: rank 0 serves, rank 1 runs `glm-gpu` (a target of the [source build](../guides/quickstart.md)). Both need
the same model file, `--context` and `--np`; only rank 0 takes the drafter.

```sh
# box A
tqserve --model MODEL.gguf --context 32768 --np 1 --tp-rank 0 --tp-world 2 --port 8086
# box B, with box A's address on the link
glm-gpu MODEL.gguf --tokens 1 --context 32768 --np 1 --tp-rank 1 --tp-peer 10.0.0.1
```

## What works

| Feature | State |
|---|---|
| Text, reasoning | yes; the reasoning is returned apart from the answer |
| DFlash2 drafting (`-md`) | yes; the text is the same as without a drafter |
| Several users (`--np N`) | yes; the context is split evenly between them |
| Two linked GB10s | yes |
| The model's own MTP head (`--mtp`) | no; the MTP block in a file is skipped |
| Sampling (temperature above 0) | no, see below |
| Images | no, also not with the `mmproj` file of the GSQ repo |
| Tool calls | the template passes tools to the model, but the server does not turn GLM's call format into `tool_calls` |
| Prompt cache between turns | no; every request reads its whole prompt |

## Speed

GB10, from the [1.9.0 notes](../../CHANGELOG.md), not re-measured since:

| Setup | Decode, chat / code | Prompt of 2,800 tokens |
|---|---|---|
| one GB10, no drafter | 12.9 / 13.2 tok/s | 106 tok/s |
| one GB10, DFlash2 | 20.8-23.8 / 22.2-26.1 tok/s | 168-199 tok/s |
| two GB10s | 37.1 / 37.9 tok/s | 447 tok/s |

Four users together: 25.5 tok/s on one GB10, 41.4 on two.

## Known limits

- **Answers are always greedy.** With one user and no drafter a request's temperature is ignored. With `-md` or
  `--np` above 1 a request with a temperature above 0 fails with "sampling not supported for this model": send
  `"temperature": 0`.
- With one user and no drafter the answer arrives in one piece at the end, also when the client asks for a stream.
- Contexts above 2,048 tokens need the indexer weights in the file. The files with a run command above have them.
- `--exact on` prints a warning: this engine has one path and no exact one.
- The load is refused when the free memory is smaller than the model and drafter files together. Stop other programs
  that hold memory first.
- For smaller cards the engine can keep part of the experts on the device (`TQLLM_GLM_EXPERT_SLOTS` in
  [FLAGS.md](../FLAGS.md)). It works for one user on one box only and is not tested as a setup.
