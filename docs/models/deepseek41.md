# DeepSeek-V4.1-Flash-1214 (`deepseek41`)

Support for `general.architecture == "deepseek41"` (`DeepSeek-V4.1-Flash-1214`, 384x206B MoE) in `src/models/deepseek/deepseek41/`.

## Architecture summary

- 40 transformer blocks (`H = 5120`, 64 query heads, `head_dim = 512`, `q_lora_rank = 1280`, grouped output LoRA `8 x 1024`).
- 4-stream Hyper-Connections (`hc_streams = 4`, 20-iter Sinkhorn, delayed `pre_mix` across attention and FFN, final `hc_pre` collapse before `output_norm`).
- Engram / Per-Layer Embeddings at layers `[1, 14]` via 4-gram XOR hash and NVMe mmap `per_layer_token_embd.weight` (`advise_random` + `gather_rows`) with signed-sqrt sigmoid gate.
- Sparse Latent Attention with sliding window `128`, learned KV compressors (`ratio = 2` at `[2, 8, 14]`, `ratio = 1` at `[20]`), 32-head ReLU indexers at `[2, 8, 14, 20, 24, 28, 32, 36]`, two-level candidate block filtering (`candidate_source_layer = 20`), virtual zero-value `attn_sinks`, and inverse interleaved RoPE before grouped output LoRA.
- `sqrtsoftplus` MoE routing over 384 routed experts (top-6, normalized, scale `1.5`) + 1 shared expert (`ff = 2304`), SwiGLU clamp `10.0`.
- Tokenizer: `gpt2` BPE with `joyai-llm` 3-stage `Isolated` pre-tokenizer (`src/core/tokenizer.cpp`).

## Status

| Piece | State |
|---|---|
| `joyai-llm` pre-tokenizer (`src/core/tokenizer.cpp`) | done, 25/25 parity vs HF `tokenizer.json` |
| Metadata & 1,043-tensor schema (`deepseek41_arch.{hpp,cpp}`) | done, ctest `deepseek41-arch` |
| Engram hash & NVMe gather (`deepseek41_engram.{hpp,cpp}`) | done, ctest `deepseek41-cpu` |
| FP32 CPU reference (`deepseek41_cpu.{hpp,cpp}`) | done, ctest `deepseek41-cpu` (`4.77e-6` vs `ds41_ref`) |
| CUDA kernels (`deepseek41_kernels.{cuh,cu}`) | done, ctest `deepseek41-kernels` |
| CUDA engine & registration (`deepseek41_engine.{hpp,cpp}`, `builtin_cuda.cpp`) | done, ctest `deepseek41-parity` (`f32_5layer`, `quant_resident`, `quant_bank_slots6` + `spec_*`) |
| Real 206B `IQ1_M` bring-up & gates on `.55` GB10 | pending weights download/copy on `.55` |
