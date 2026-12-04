# Qwen4 (llama.cpp GGUFs)

Qwen4-35B-A3B (40 layers, 256 experts, 8 active, 4 hyper-connection streams) has the architecture tqLLM serves as
Flash-Next (`qwen4exp`). tqLLM loads llama.cpp's official GGUFs as they are, for example
[ggml-org/Qwen4-35B-A3B-GGUF](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF) or the Unsloth files: no conversion,
no separate tokenizer, no manifest.

## Download

The model GGUF and the MTP GGUF beside it (llama.cpp's name `mtp-<model file>`); the MTP head drafts tokens for
speculative decoding and is required.

```sh
hf download ggml-org/Qwen4-35B-A3B-GGUF Qwen4-35B-A3B-Q4_K_M.gguf mtp-Qwen4-35B-A3B-Q4_K_M.gguf --local-dir models
# optional, raises the MTP acceptance (same tokenizer as Qwen3.8):
hf download YTan2000/Qwen3.8-Flash-Next-tqLLM atx_65536.txt --local-dir models
```

## Run

```sh
tqserve --model models/Qwen4-35B-A3B-Q4_K_M.gguf --draft-vocab models/atx_65536.txt \
  --context 131072 --reasoning on --host 127.0.0.1 --port 8086
```

- `--model FILE.gguf` finds `mtp-FILE.gguf` in the same folder (for a split model, `mtp-<prefix>.gguf`); without it the
  server stops with a message naming the file. A `.tqfn` manifest (`gguf=`, `mtp=`, `draft_vocab=`, `slots=`, ...) still
  works and gives the other Flash-Next settings.
- `--draft-vocab FILE` limits the MTP head to the 65,536 most used tokens. RTX 3090, Q4_K_M, temperature 0: MTP
  acceptance ~20 % without it, 56-62 % with it (decode 63-114 tok/s without, 186-206 tok/s with). The list from the
  Qwen3.8 Flash-Next repository fits: Qwen4 uses the same vocabulary. It also works as `draft_vocab=` in a manifest;
  the option wins over the manifest.
- `--context N`: the default is 2048. Prompts up to about 560K tokens fit a 24 GB card with
  `--context 1048576 --prefill-chunk 4096 --prefill-reserve-mb 300`.
- Text only for now: the vision projector loads but the engine does not take images yet.

## What the loader does with llama.cpp's files

- **Fused matrices.** llama.cpp's converter writes four pairs of projections that share an input as one matrix, output
  rows `[first | second]`: `hc_attn_down_inject` (hc_attn_down + hc_attn_inject), `hc_ffn_down_inject`,
  `attn_qkv_gate` (attn_qkv + attn_gate, linear-attention layers) and `ssm_beta_alpha` (ssm_beta + ssm_alpha). The
  loader reads each part as a view of the same rows of the mapped file (whole quantisation rows: no copy, no
  requantisation); the row counts come from the GGUF metadata and are checked against the tensor. Files that already
  hold the parts (the Flash-Next GGUFs) are read as before.
- **MTP file.** `mtp-*.gguf` repeats `output.weight` and `token_embd.weight`; the model file's copies are used when type
  and shape match.
- **Tokenizer.** `tokenizer.ggml.pre = "qwen4"` is the Qwen3.5 byte-level BPE (same vocabulary, merges and split
  regex). `<think>`, `</think>`, `<tool_call>`, `</tool_call>`, `<tool_response>` and `</tool_response>` are control
  tokens in Qwen4's GGUF (user-defined in Qwen3.8's); both kinds are matched as single tokens in the chat template's
  text, so the prompt ids are the same as with the Qwen3.8 tokenizer.
- **Chat template.** The GGUF's template is used. Its reasoning levels are `xhigh`, `high`, `low` and `off`; tqserve maps
  `medium` to `high`, `minimal` to `low`, `max` to `xhigh` and `none` to `off`, sends `off` when thinking is off, and
  defaults to `high` (the template's own default) unless `--reasoning-effort` is given.
- **Native GGUF types.** A plain `.gguf` model opens with llama.cpp's type ids (no GSQ dialect); the Flash-Next IQ3_S
  / Q2_0 files keep their `.tqfn` manifest (`gsq_rco=1`).
