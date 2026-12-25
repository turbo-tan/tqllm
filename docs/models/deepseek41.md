# DeepSeek-V4.1 (`deepseek41`)

The experimental CUDA engine targets DeepSeek-V4.1-Flash (`1017` and `1214` checkpoints) from either GGUF shards
(e.g. Unsloth `UD-IQ1_S`, `UD-IQ2_XXS`, or other supported banked GGUF quantizations) or a Hugging Face EXL3
checkpoint folder (`config.json` + safetensors shards + either single-file `ngram_embedding.safetensors` or the
official `1214` multi-shard Engram FP8 files `model-00047-of-00048.safetensors` / `model-00048-of-00048.safetensors`).
The `ds41-ref` tool runs a separate CPU reference on GGUF weights and token IDs.

## CUDA bring-up

Pass either the first GGUF shard (keeping all shards together) or an EXL3 checkpoint folder directory to `--model`.
For a two-GPU run, use one `tqserve` process per GPU. Rank 0 serves HTTP; rank 1 follows rank 0:

```bash
# Terminal 1
CUDA_VISIBLE_DEVICES=0 tqserve --model "$MODEL" --context 4096 --np 1 \
  --split layer --tp-rank 0 --tp-world 2 --tp-port 29600 --port 8086

# Terminal 2
CUDA_VISIBLE_DEVICES=1 tqserve --model "$MODEL" --context 4096 --np 1 \
  --split layer --tp-rank 1 --tp-world 2 --tp-peer 127.0.0.1 --tp-port 29600
```

By default the ranks choose the layer split from available VRAM. To put the first 22 layers on rank 0
and the remaining 18 on rank 1, add `--split-at 22` to both commands. The engine sizes expert banks from
free VRAM and reads missing expert slices from the GGUF or EXL3 shards. Engram is read row by row.

The engine serves one slot (`--np 1`). It honours the client's `temperature`, `top_p`, `top_k`, `seed` and the
repeat / frequency / presence penalties; with `temperature: 0` it is greedy and ignores the penalties. SuffixCopy
context-lookup speculative drafting is enabled by default (exact with respect to the verify pass; override via
`--draft-max N` or `TQLLM_DS41_SUFFIX_DRAFT=auto|off|0..7`, and in `--split layer` mode all ranks must use the same
`TQLLM_DS41_SUFFIX_DRAFT`). Optional native DSpark neural drafting is enabled with `-md / --model-draft`, accepting
a standalone DSpark GGUF (`general.architecture` `"dflash"`, `"deepseek41-dspark"`, or `"deepseek41-dflash-draft"`,
including `[H+R]` or `[H+R, 1]` confidence weight with optional scalar bias and omitted `has_confidence_head` enabling
the head when its weight exists) or an EXL3 checkpoint folder containing `mtp.0..2` (`GGML_X3` experts). DSpark runs on the
last split rank alongside `output.weight` and layers 37-39; only the last rank opens the drafter file, though in
`--split layer` mode all ranks must pass the same `-md` value. Its VRAM footprint and lowest tapped layer are accounted
for automatically by `--split layer` (staying GPU-resident when headroom allows, or offloading to CPU otherwise), and confidence truncation is configured via `TQLLM_DS41_DSPARK_CONF` (`auto` =
0.65 on partial-VRAM expert banks / 0.25 on full-VRAM banks, `0` / `off` = accept all slots, or explicit `0..1`).
Routed experts of the target model load via the shared WeightFormat capability path: all banked GGUF formats with
`load_into` + grouped expert kernels (`IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`,
`IQ4_XS`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `MXFP4`, `NVFP4G`), streamed EXL3 (`GGML_X3`, `K=1..8`) banks,
or `F32` / mixed `F32`+`MXFP4` layers; unsupported types are refused at load. An EXL3 checkpoint folder can serve both the target model and its
bundled `mtp.0..2` DSpark drafter (`--model <folder> -md <folder>`), reading single-file or multi-shard Engram FP8 tables row by row
on demand via `O_DIRECT` and co-executing cold experts across the elastic pinned host tier (AVX2+FMA CPU lane + GPU transient scratch). Neither the GGUF nor EXL3 CUDA path has a
bit-exact reference path yet (GGUF routed experts run int8-activation MMQ, EXL3 weights use quantized trellis kernels,
and on RTX 30 / 40 / 50 EXL3 dense prefill projections use INT8 tensor cores by default; pass `--prefill-int8 off`
for FP16 dense prefill, or `--prefill-int8 on` to opt in on GGUF K-quant / IQ files),
so `--exact on` logs that this engine has no exact path. Vision is supported via `--mmproj <mmproj-BF16.gguf>`
(`clip.projector_type = deepseek41v`, 32-layer ViT + 3x3 aligner on rank 0, Engram `DEAD` masking and content-keyed
prompt reuse across `--split layer` ranks).
Chunked and incremental inference can round differently. The CUDA engine has not passed the release coherence gate.

When a long prompt needs more memory than is free, the prefill lends expert banks: lent layers compute on a small
temporary bank, and after the prefill each bank is reloaded with the prompt's last experts first, the rest arriving
while the ranks wait on each other or between requests. `TQLLM_DEBUG=ds41_route_trace:PATH` writes the routed experts
and bank events of each request.

## CPU reference

- **Config & schema validation** (`ds41_config.hpp` / `ds41_config.cpp`): parses `deepseek41.*` GGUF metadata, verifies
  all required tensor names and shapes (including 2-D/3-D `attn_output_a.weight` and combined-table `ple.layers` Engram
  metadata), and rejects unsupported Engram dialects explicitly.
- **Engram hashing & positioned row I/O** (`ds41_engram.hpp` / `ds41_engram.cpp`): stateless `uint64_t` rolling XOR
  n-gram hash and cross-platform lazy row reader (`os::ReadFile`) for `per_layer_token_embd.weight` and
  `token_embd.weight` (never loads the 111 GB Engram table into RAM).
- **CPU reference forward** (`ds41_cpu_ref.hpp` / `ds41_cpu_ref.cpp`): FP32 host forward using shared `src/experts/moe.cpp`
  (`SqrtSoftplus` routing), 4-stream Sinkhorn mHC with lagged `pre`, sliding-window ring buffer + compressed shared KV
  (`ratio` 0/1/2), 2-stage sparse indexer with candidate block selection, grouped Output LoRA, and optional DeepSeek/Maya
  FP8/FP4 activation rounding (`--act-quant ref|fp32`).
- **Core GGUF & tokenizer extensions**: `GGML_MXFP4` (39), `GGML_F8_E4M3` (43), `GGML_MXFP8_BLK` (67 / Unsloth 43),
  exact 64-bit integer metadata arrays, shard-preserving `gguf_expert_slice`, and the `joyai-llm` / `deepseek3`
  pre-tokenizer in `src/core/tokenizer.cpp`.

## Usage

```bash
ds41-ref --model <path-to-shard-00001-of-0000N.gguf> --schema-only
ds41-ref --model <path-to-shard-00001-of-0000N.gguf> --ids 0,671,6102 --act-quant ref --dump-logits out.f32
```

`ctest -R '^ds41-'` checks the CPU reference and, in a CUDA build, the CUDA kernels, CPU/GPU logits,
bounded expert banks, and layer splits when two devices are visible.
