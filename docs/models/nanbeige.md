# Nanbeige4 (in progress)

Nanbeige/Nanbeige4.3-3B (`NanbeigeForCausalLM`, Apache-2.0): a dense decoder with 22 layers, hidden 3072, 48 query heads
and 8 KV heads of dimension 128, SwiGLU (FFN 10752), RMSNorm, NeoX RoPE (base 1.2e8, no scaling), an untied head, a
166,144-token SentencePiece vocabulary and a 512K context. About 4.2B parameters, 8.3 GB in BF16.

**Looped.** `num_loops: 2`: the 22 layers run twice on one hidden state, the final RMSNorm after every pass, and the head
reads the last pass. The passes share their weights; each pass keeps its own K/V (the reading of the model's vLLM code;
the Hugging Face path reuses one cache slot per layer, which looks like a bug and is checked against real logits, see Gate).
Source read: `modeling_nanbeige.py` of the model card.

This is its own architecture folder, `src/models/nanbeige/nanbeige4/`. It does not use the dense Llama engine.

## Status

| Piece | State |
|---|---|
| config + tensor schema (`nanbeige_config.hpp`), HF folder map (`src/core/hf/arch_nanbeige.cpp`) | done, ctest `nanbeige-schema` |
| SentencePiece tokenizer (`tokenizer.model`, add_prefix_space, byte fallback) | not started: a shared component in `src/core`, the byte-level BPE one cannot read it |
| CPU reference forward of one token, loops included | not started |
| GPU engine (`Engine` subclass, per-pass K/V through `KvStore`) | not started |
| chat template (ChatML, `<think>`, XML tool calls) and the reasoning split | not started |
| registration in `builtin_cuda.cpp` | not started |

## Gate (before the first PR)

- GPU greedy tokens equal the CPU reference; the CPU reference equals the Hugging Face model's logits on a few prompts
  (this also settles the per-pass K/V question above).
- KLD against BF16, tok/s with workload and precision stated, fit on the 8, 12 and 16 GB tiers.
- Serve smoke test with the model's own chat template and a tool call.
