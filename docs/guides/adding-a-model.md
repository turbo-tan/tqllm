# Adding a model architecture

[Documentation](../README.md) / [Project home](../../README.md)

A new architecture is one folder of model code over shared components. Open an issue first
([CONTRIBUTING.md](../../CONTRIBUTING.md)), so the work is not duplicated.

## What you write

| Piece | Where | Notes |
|---|---|---|
| Config + tensor schema check | `src/models/<family>/<arch>/` | read the GGUF / HF config, check every tensor name and shape before allocating |
| CPU reference forward for one token | same folder | the ground truth the GPU forward is tested against |
| GPU forward and the `Engine` subclass | same folder (`.cu` next to its host `.cpp`) | implement `src/engine/engine.hpp`; only what the model needs (see below) |
| Kernels of this architecture | same folder | attention for its K/V layout, its recurrence, its fused norm / RoPE variants: these stay here (see below) |
| Registration | `src/backends/<platform>/builtin_<platform>.cpp` | one `register_engine({name, matcher, make, exact_path})` entry; first match wins, and in the CUDA list `register_qwen35()` stays last because it takes any other GGUF file |
| Build switch (CUDA) | `CMakeLists.txt`, `builtin_cuda.cpp` | the name in `TQLLM_MODEL_NAMES`, the sources inside `if(TQLLM_MODEL_<NAME>)`, the entry inside `#if TQLLM_MODEL_<NAME>` with a `left_out(...)` line in its `#else`, the folder in `tests/test_model_builds.py` |
| Converter (if the source checkpoint needs one) | `tools/convert/<arch>/` | |
| Tests | `tests/`, registered in `CMakeLists.txt` | schema check on a mock file; GPU greedy tokens equal the CPU reference; a serve smoke test |
| Docs | `docs/models/<arch>.md`, and the model folder in the AGENTS.md diagram | `tests/test_docs_map.py` fails until the folder is in the diagram |

The engine interface has defaults for everything optional. An engine that serves one request at a time implements
`synchronize`, `layers`, `hidden`, `vocab`, `eos`, `context`, plus either `step` (one token, the server drives drafting)
or `spec_begin` / `spec_advance` / `spec_finish` (the engine drafts itself; return `incremental() == true`). Batched
serving across slots adds `slots`, `select_slot` and `spec_step`. Images add `set_prompt_images`.

What only some engines can do is a small interface of its own in `src/engine/engine.hpp` (`ChunkedPrefill`, `LoraAdapters`,
`WeightViews`, `ConversationStates`, `Readouts`, `MemoryLoans`). Inherit one and return `this` from its function when your engine has it;
otherwise write nothing. Work for the time between requests goes into `idle_pending` / `drain_idle`, one short slice a call.

While you work on it, `-DTQLLM_MODELS=<name>` builds Qwen and your model only. That build has no tests, so run the full
build before the pull request.

## What you get without writing it

Who uses each part today, and which tests cover it: [shared runtime parts](../ARCHITECTURE.md#shared-runtime-parts).

| Need | Component | Entry point |
|---|---|---|
| Weight formats (K-quants, IQ, TQ3 / TQ4, FP8, ...) | `src/formats/weight/` | `weight_format(type)->load(...)` gives a `Mat` with `matvec`, the expert GEMMs and `dequant_h`; every format passes `tests/format_contract.cu` |
| K/V cache formats, host tail (TqCache), paged pool | `src/formats/kv/`, `src/kv/` | `KvStore` / `KvMemory` (rule 4: models do not allocate K/V themselves) |
| Expert banks and the host RAM tier, lending bank memory | `src/experts/` | `MixedExpertCache` (`tq3_expert_cache.hpp`), `HostExpertTier`, `BankOwner` (`bank_owner.hpp`) |
| Routing, tokens sorted by expert, grouped expert GEMM | `src/experts/` | `moe_common.cuh`, `routed_work.hpp`; there is no MoE model folder |
| CUDA graph capture and replay | `src/core/graph_runner.hpp` | `FullStepGraphRunner`, `PerLayerGraphRunner` |
| Pinned staging memory with its fences | `src/core/host_staging.hpp` | `PinnedArray`, `StagedBlock`, `StripedCopy` |
| Reading a long prompt in windows | `src/core/prefill_windows.hpp` | `balanced_prefill_window`, `PrefillCursor` |
| Free device memory, with `--vram-budget` kept | `src/core/device_free_cuda.hpp` | `device_free_bytes()`; do not call `cudaMemGetInfo` for a plan |
| Sampling (temperature, top-k / top-p, presence, speculative accept) | `src/spec/token_sampling.hpp` | `top_dist`, `draw`, `accept_drafts` over the head's top-16 |
| Drafting | `src/spec/` | `Dflash2Drafter`, `SuffixCopy` (copies from the context), token trees |
| Request loop without drafts | `src/spec/one_token_engine.hpp` | derive from `OneTokenEngine`: begin, step, finish, stop rules, sampling settings; the engine gives five functions |
| Vision encoders | `src/vision/` | `--mmproj` |
| GGUF / safetensors readers, tokenizer, options, CUDA helpers | `src/core/` | |
| `--exact on` semantics | `src/engine/model.cpp` | set `exact_path = false` in the registry entry until the engine has an exact path; the server then warns |

## Share or write your own

The rule is [AGENTS.md](../../AGENTS.md#rules) rule 19: share on proof, not on resemblance.

- **Same math, same data layout, same limits** as an existing part: use it. If it lacks a hook or a size you need, extend it
  and show that its other users keep their output and lose no speed
  ([what to show](../../AGENTS.md#changing-a-shared-part)).
- **Anything of these differs** (a fused norm with another reduction order, another RoPE variant, another K/V layout):
  write the kernel in your model folder. An existing one may be your starting point. This is the right place, not a debt.
- **A switch per model inside a shared kernel** means that the models do not share it. Share the smaller piece that is
  really equal, or nothing.
- When a second model turns out to need the same kernel, move it down to `src/core` or its component in a pull request of
  its own that moves both models onto it, with both models' tests.

## Before the first PR

- `ctest` passes, including `layering` (a model never includes another model or a backend) and `docs_map`.
- `tools/gate.sh` with the model files, and every skipped test listed by name with its reason.
- Greedy text identical across two runs, and GPU tokens equal the CPU reference on the test prompts.
- New environment variables are in `config/flags.yaml` (`python3 tools/gen_flags.py --check`), new options in
  `docs/reference/options.md` (`docs_map`).
