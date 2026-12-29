# Architecture

A map of the engine for contributors and coding agents: how a request flows, where each part lives, and the rules the
code keeps. [AGENTS.md](../AGENTS.md) has the layering rules, the build / test / gate commands and the working rules;
[CONTRIBUTING.md](../CONTRIBUTING.md) has the pull-request checklist.

## Layers

tqLLM is one engine with shared components and one folder per model architecture. Includes point down only
(`tests/test_layering.py`, run by `tools/lint.sh`).

| Layer | Path | What it holds |
|---|---|---|
| entry points | `tools/tqserve.cpp`, `tools/serve/` | HTTP / OpenAI / Anthropic API, scheduler, sessions, chat templates, monitor, tqChat |
| | `tools/*.cpp`, `tools/convert/<arch>/` | developer tools (`tqrun`, `tqbench`, `tqkld`, `tqverify`, `tqspec`, ...) and converters |
| model | `include/tqllm/`, `src/engine/` | `tqllm::Model` (opens the file, memory fit, picks the engine), the `Engine` interface, the registry, `--split layer` lockstep and its fit |
| backends | `src/backends/<platform>/` | `cuda/`, `metal/` (MLX), `vulkan/`, `cpu/` (x86 AVX2, scalar elsewhere): each lists the engines it serves in `builtin_<platform>.cpp`; `android/` holds a note only |
| models | `src/models/<family>/<arch>/` | one folder per architecture, listed in [AGENTS.md](../AGENTS.md#how-tqllm-is-organised): the engine, its plan and the kernels only it uses |
| components | `src/formats/weight/`, `src/formats/kv/`, `src/kv/`, `src/experts/`, `src/spec/`, `src/vision/` | weight and KV formats (registries), KV store and conversation state, expert caches and routing, drafting and sampling, vision |
| core | `src/core/` | CUDA graphs, staging memory, prompt windows, device memory, GEMMs, GGUF / safetensors readers, tokenizer, options, generated flags |

The CUDA engine list is `src/backends/cuda/builtin_cuda.cpp`, with `builtin_ds41.cpp`, `builtin_nemochonk.cpp` and
`builtin_qwen35.cpp` beside it. A build for fewer models (`-DTQLLM_MODELS=muse`) leaves the other engines out and says so
when it is asked for one. In CUDA builds on Linux all tests share one copy of the engine library (`libtqllm-tests.so`).

## Backends and what they share

```mermaid
flowchart TD
    M["Model and Engine interface, registry (src/engine)"]
    M --> CU["CUDA engines (src/models, src/backends/cuda)"]
    M -.-> AMD["AMD ROCm (src/backends/hip): planned, #688"]
    M --> OT["Metal, Vulkan and CPU engines (src/backends)"]
    CU --> KC["CUDA kernels (.cu files beside each part)"]
    AMD -.-> KA["AMD kernels (src/backends/hip)"]
    OT --> KO["own shaders and CPU code (src/backends)"]
    CU --> KV["K/V store, record layouts, sparse-attention rules (src/kv, src/formats/kv)"]
    AMD -.-> KV
    CU --> EX["expert plan, caches, RAM tier (src/experts)"]
    AMD -.-> EX
    CU --> CO["file readers, weight decoding, drafting and sampling rules (src/core, src/formats/weight, src/spec)"]
    AMD -.-> CO
    OT --> CO
```

Solid lines are main today, dashed lines are planned. A build serves one GPU maker, and CMake picks the files. Which
CUDA engine uses which part is listed [below](#shared-runtime-parts); some still have [their own K/V
buffers](#not-shared-yet). The Metal, Vulkan and CPU engines share the file readers, weight decoding and parts of the
drafting and sampling rules, and keep their own K/V buffers.

## Kernels

The [kernel map](reference/kernels.html) (open it in a browser) shows where the CUDA kernels live: one overview, and a
chart with the source files for each part. `tests/test_kernel_map.py` fails when the map names a file that is gone or
misses a folder with kernels.

```
engine (src/models/) -> experts, weight formats, K/V formats, drafting, vision -> core
```

- **Share or keep apart:** a kernel leaves a model's folder only when two engines have the same math, data layout and
  limits ([AGENTS.md](../AGENTS.md#rules) rule 19). An engine that needs something else keeps its own kernel; the shared
  one gets no switch per model.
- **Weight formats** are found through the registry (`weight_registry.cpp`) by every engine but Inkling-2, which has its
  own weight kernels. Expert kernels read the
  experts in these formats too. **K/V formats** (`kv_registry.cpp`) serve qwen35 and qwen4exp; the other engines have
  their own K/V kernels, see [not shared yet](#not-shared-yet).
- **GPU generations:** the V100 has no `mma.m16n8k*`. Each layer keeps its V100 kernels beside the others, in files with
  `volta` in the name where they are separate, and `has_mma_m16n8()` (`src/core/device_caps.hpp`) picks.
- **After a kernel change:** `tools/kernel_diff.py` lists the kernels whose machine code changed between two builds, and
  `tools/kernel_tests.py` names the tests that run them.
- **Other platforms** keep their kernels in their own folder: `src/backends/metal/` (MLX), `src/backends/vulkan/shaders/`
  and `src/backends/cpu/`.

## Shared runtime parts

An engine is its forward pass, its plan and its own kernels, over these parts. "Used by" is main today and includes engines
that reach a part through another header, which a single `git grep` misses:
[how to check it](../AGENTS.md#changing-a-shared-part). What may become a shared part, and what a change to one must show,
is [AGENTS.md](../AGENTS.md#rules) rule 19 and the section after it.

| Part | Use it when | Used by | Its own tests |
|---|---|---|---|
| `src/core/graph_runner.hpp` over `graph_plan.hpp`, `graph_capture.hpp` | a step is captured as a CUDA graph and replayed. `FullStepGraphRunner`: one graph (or a few segments) per step, cached by key and epoch. `PerLayerGraphRunner` (ds41 only): static pieces around host work in each layer. The file handles warm-up, eviction, failed captures, low memory and draining | ds41 (with its DSpark drafter), gemma4, glm5next, muse, nanbeige4, nemochonk, nemotron_h, qwen4exp | `graph-plan`, `graph_runner`, `graph_runner_engines`, `graph_capture`, `graph_capture_alloc` |
| `src/core/host_staging.hpp` | the GPU copies from or to pinned host memory: `PinnedArray`, `StagedBlock` (memory with the fence of its last copy), `StripedCopy` (large copies through two slots) | ds41, nemochonk, qwen4exp | `host_staging` |
| `src/core/host_pinned_chunk.hpp`, `host_pinned_chunk_cuda.hpp` | Linux anonymous `mmap` + 2 MiB THP buddyinfo policy and `cudaHostRegister` pinned host chunks (`HostPinnedChunkTable`), with synchronous `munmap` on free | ds41, nemochonk (and `host_tier_cpu_exec` DDR probe) | `host-pinned-chunk` |
| `src/core/prefill_windows.hpp` | a long prompt is read in windows: window size, the size split ranks agree on, the cursor. What one pass does stays in the engine | ds41, nemochonk, qwen4exp | `prefill-windows` |
| `src/core/device_free_cuda.hpp` | anything is sized from free memory: `device_free_bytes()` never says more than `--vram-budget` leaves; `cudaMemGetInfo` does not know the budget | every CUDA engine that plans memory | `device-free`, `vram_start` |
| `src/experts/tq3_expert_cache.hpp` (`MixedExpertCache`), `host_expert_tier.hpp` | not every expert fits on the GPU: banks of expert slots per layer, misses, prefetch; the tier keeps the rest in RAM | cache: ds41, glm5next, m3, nemochonk, qwen4exp; tier: ds41, nemochonk, qwen4exp | `mixed_expert_cache`, `expert_cache*`, `host_expert_tier`, `host_tier_cache` |
| `src/experts/bank_owner.hpp` over `bank_loans.hpp` | bank memory is lent (an image, a growing conversation, a long prompt) and comes back; graphs that hold bank pointers are invalidated as part of it | ds41, nemochonk, qwen4exp | `bank_loans` |
| `src/experts/routed_work.hpp` | a prompt window's tokens are sorted by expert and cut into grouped GEMM calls | ds41, nemochonk, qwen4exp | `routed-work` |
| `src/experts/stacked_experts.hpp` | the file stores each projection as one stack of all experts | ds41, glm5next, m3, nemochonk | `glm_expert_bank`, `expert_load_into` |
| `src/experts/moe_dump.hpp` | an expert quantiser needs the routed experts' inputs and routes (`TQLLM_DEBUG=moe_dump:A-B:DIR`) | nemochonk, qwen4exp | `moe_dump` |
| `src/experts/moe_common.cuh`, `src/core/common_kernels.cuh` | routing functions, expert output sums; FP32 matvec, RMS norm, conversions, BF16 elementwise/gather/cache-write. Pick the function with your model's math; add one when none has it | moe_common: ds41, glm5next, m3, nemochonk, nemotron_h; common_kernels: every CUDA engine | `common-kernels-contract`, through the engines |
| `src/core/radix_topk.cuh` | exact top-K for a sparse-attention indexer: threshold passes, then the kept indices in ascending order. The model keeps its scores and its NaN rule | ds41, nemochonk; qwen35 (prefix scan only); qwen4exp and muse (histogram updates via `qsa_select.cu`) | `common-kernels-contract`, `qsa_topk_rank`, `qwen4exp_qsa`, `muse-gpu` |
| `src/formats/kv/qsa_select.cuh`, `kv_qsa.cuh` | attention with a trained indexer: block scores, top-k, gather, selected attention. The model gives a shape and indexer weights | qwen4exp; muse (selection and row gather) | `qsa_rules`, `qsa_*`, `qwen4exp_qsa`, `muse-gpu` |
| `src/kv/kv_store.hpp` | K/V of a new engine: device and host tiers, paged pool | ds41, glm5next, nemochonk, qwen35; qwen4exp uses its `KvMemory` | `kv_store`, `kv_host`, `kv_compact` |
| `src/spec/token_sampling.hpp`, `gumbel_gpu.hpp` | sampling from the head's top 16; `gumbel_gpu` draws from the whole vocabulary on the GPU | most engines; `gumbel_gpu`: ds41, nemochonk | `sampling`, `gumbel_gpu` |
| `src/spec/spec_runner.hpp` | a decode step drafts and verifies: stop rules, draft budget, the walk along the accepted drafts, output, position, statistics. The engine gives a `SpecRule` and hooks (draft, verify, commit); a batched step uses the parts per slot | ds41, inkling2, minimax, muse, nemochonk, qwen4exp (accept walk) | `spec-runner` |
| `src/spec/one_token_engine.hpp` | an engine serves one request at a time and writes one token per step, without drafts: begin, step, finish, stop rules, sampling settings. The engine gives five functions (check and read the prompt, run a token, pick one, is it an end) | gemma4, nanbeige4, nemotron_h | `one-token-engine` |
| `src/spec/dflash2_drafter.hpp`, `suffix_copy.hpp`, `spec_depth_policy.hpp` | a DFlash2 drafter; drafts copied from the context; how many tokens to draft | drafter: glm5next, muse, qwen4exp; copy: ds41, Inkling-2, nemochonk, qwen35, Metal; depth: ds41, glm5next, Inkling-2 | drafter: its kernels in `dflash` and `dflash-tree`, the class only through the engines; copy: `suffix-copy`; depth: `inkling2-spec-policy`, `ds41-plan` |

### Tests per engine

Run these for every engine that uses the part you change, as `ctest --test-dir build -R '<pattern>' --output-on-failure`
(most need a GPU, some a model file), then the text and speed comparison of
[AGENTS.md](../AGENTS.md#changing-a-shared-part). They are for work in progress: the merge gate is the full ctest,
`tools/gate.sh` with the model files.

```
qwen35       ^(kernels|proj-paths|tree|dflash|qsa27|attn-|attention128-exact|head_sampler|kv_|qwen35)
qwen4exp     ^(qwen4|flashnext_|qsa_|gdn_|gemv_|glue_|decode|prefill-plan|memory-plan|expert_|mixed_expert_cache)
ds41         ^ds41-
nemochonk    ^nemochonk-
glm5next     ^glm
m3           ^minimax
inkling2     ^(inkling2|dedup-groups-bounds)
muse         ^muse-
gemma4       ^gemma4-
nemotron_h   ^nemotron-h-
nanbeige4    ^(nanbeige-|tokenizer-nanbeige)

a weight format, besides its engines    ^(quant|dequant|format_contract|fp_formats|exact-invariance|tq_gemm)|gemv
grouped expert GEMM, routing kernels    ^(moe|mmq_|swiglu_groups|volta_expert|expert_gemm|expert_dedup|dedup_|int8_expert|i8h_)
a K/V format, besides its engines       ^kv_
```

For a weight format, also run the tests named after it: `ctest --test-dir build -N | grep -i x3` (your format's name).

### What stays in the model folder

Kernels that belong to one architecture are not waiting to be shared:

- Attention: one kernel per K/V layout.
- Recurrences: Gated DeltaNet (Qwen), KDA (GLM), Mamba-2 (Nemotron-H) and GDP (NemoChonk) are different functions.
- RoPE, norms and SwiGLU fused into a model's own kernels: rounding and reduction order differ, so the bits do.
- Around the shared speculative step (`spec_runner.hpp`): which drafter runs and how deep, the exchange of drafts between
  ranks, the verify forward and the rollback of the state.

### Not shared yet

- qwen35 keeps its own radix top-K selector (`qwen35_qsa.cu`); from `radix_topk.cuh` it takes only the prefix scan.
- The DFlash2 drafter and qwen4exp's per-layer / multi-slot graphs (`fn_graphs.hpp`, `fn_step_multi.cpp`) capture graphs without `graph_runner.hpp`; qwen35 and Inkling-2 use `graph_capture.hpp` directly.
- K/V: muse, m3, gemma4, nanbeige4, nemotron_h and Inkling-2 allocate their own buffers; qwen4exp has its own buffers over
  `KvMemory`, and its own dense projection dispatch (`fn_checkpoint.hpp`).
- Inkling-2 (`inkling2_experts.hpp`) and qwen35moe keep experts without `MixedExpertCache`.
- One user today: `PerLayerGraphRunner` (ds41), QSA selection (qwen4exp), `src/experts/staged_waves.hpp` (nemochonk) and
  `src/experts/glm5next_kernels.cuh` (GLM). Their interfaces are not widened before a second real user exists.
- The `Engine` interface is still wide. What only some engines can do is an optional ability (`ConversationStates`, `Readouts`,
  `ChunkedPrefill`, `LoraAdapters`, `WeightViews`, `MemoryLoans` in `src/engine/engine.hpp`): the engine that has it returns
  itself, the others return nullptr. `LockstepEngine` forwards each remaining call by hand;
  `tests/test_lockstep_forwarding.py` lists the ones it does not, with the reason.
- `inkling2_model.cpp` is over 2,000 lines (`tests/size_allowlist.txt`).

## Request path

```mermaid
flowchart TD
    C[client: OpenAI / Anthropic API, tqChat at /] --> H[tools/tqserve.cpp: HTTP, auth, /health]
    H --> T[chat template: session.hpp native Qwen layout or jinja_template.cpp; tokenizer src/core/tokenizer.cpp]
    T --> S{--np N > 1?}
    S -- yes --> SCH[tools/serve/scheduler.hpp: one engine thread, slots, admission.hpp queues on OOM]
    S -- no --> M
    SCH --> M[tqllm::Model src/engine/model.cpp]
    M --> R[registry.hpp: first matching engine of builtin_cuda / builtin_mlx / builtin_vulkan / builtin_cpu]
    R --> E1[qwen35: Qwen3.5 / 3.8 dense + qwen35moe]
    R --> E2[qwen4exp FlashNextEngine: Qwen4-35B-A3B GGUF or .tqfn]
    R --> E3[ds41, nemochonk, muse, inkling2, glm5next, minimax, gemma4, nemotron_h, nanbeige4; Metal, Vulkan and CPU engines]
    E2 --> P[prefill: prefill_plan.hpp -> BankLedger borrow -> layer-major fn_prefill.cpp -> MTP catch-up -> refill]
    E2 --> D[decode: fn_engine_decode.cpp -> MTP or DFlash2 drafts -> verify block fn_step.cpp -> accept]
    P --> X[src/experts: MixedExpertCache banks, host tier, staging]
    D --> X
    D --> Q[QSA selection qsa_select.cu, attention and KV formats, all in src/formats/kv]
    D --> G[CUDA graphs fn_graphs.hpp]
    D --> O[streamed tokens + timings back through tqserve]
```

The engine is picked by `register_engine` matchers in registration order (`src/engine/registry.hpp`). Flash-Next /
Qwen4 registers itself from `src/models/qwen/qwen4exp/tqserve_flashnext.cpp` (linked into `tqserve` directly): a `.tqfn`
manifest or a GGUF whose `general.architecture` is `qwen4exp`.

## The Qwen4 / Flash-Next engine (`src/models/qwen/qwen4exp/`)

One engine serves Qwen4-35B-A3B (GGUF, also the Unsloth UD files) and Flash-Next (`.tqfn` manifest of GGUF shards, MTP
file, packed experts). `FlashNextEngine` (`fn_engine.hpp`) owns the slots; `DecodeModel` (`fn_model.hpp`) is one
sequence. Decisions that change exactness or memory are pure, CUDA-free functions so CPU tests pin them:
`decode_rules.hpp` (ctest `decode-rules`), `prefill_plan.hpp` (`prefill-plan`), `memory_plan.hpp` (`memory-plan`)
and `src/experts/expert_bank_plan.hpp` (`expert_bank_plan`).

| File | Role |
|---|---|
| `fn_engine_load.cpp` | manifest / GGUF, checkpoint, expert caches, warm-up, `slots=auto` expert slot count, context fit, KV format pick |
| `fn_engine_prefill.cpp` | request prefill: plan, bank borrow and refill, chunked prompt, MTP catch-up, prompt cache / turn chunks |
| `fn_prefill.cpp` | layer-major prefill: dense sub-chunks, then each layer's routed experts once from the banks and staged groups |
| `fn_engine_decode.cpp`, `fn_step.cpp` | decode steps per slot, drafts, verify blocks, speculative accept, batched steps (`--np`) |
| `fn_layer_forward.cpp`, `fn_layers.hpp` | layer forward (GDN recurrence, attention dense / QSA, hyper-connection mixer), router |
| `fn_mtp.cpp` | the MTP layer: catch-up on prompt rows, drafts from its own output |
| `fn_checkpoint.hpp` | weights and the dense projection dispatch |
| `fn_cpu_experts.hpp` | CPU expert-miss pool (x86 AVX2, `--exact off` only) |
| `fn_graphs.hpp` | per-layer decode / verify CUDA graphs |
| `fn_state.hpp`, `fn_state_io.cpp` | per-sequence state (GDN, K/V, QSA keys) and its prompt-cache snapshot |
| `qwen4exp*.cu`, `gdn_seq_fast.cuh`, `qwen4exp_volta.cu` | kernels (GEMV families, GDN, RoPE, QSA, tree verify, sm_70 paths) |

### Prefill: one policy-driven planner

`prefill_plan()` is the only prefill memory plan. Given the prompt length, the buffer shapes (`PrefillShape`), the
tuning (`PrefillTuning`) and a `PrefillSizingPolicy` (expert I/O layout, piece size, one-pass rows, whether every expert
is resident, MTP bank residency, arena / staging already allocated), it returns each buffer's bytes, the trunk and MTP
catch-up peaks, the bytes to release (`release`) and the expert bytes streamed from the host. Short prompts that fit
beside resident banks are the case `release == 0`; there is no separate resident-prefill path. `prefill_choice()` picks
the chunk and QSA selection block (block halves first, then the chunk by 7/8; the turn grid gives up one step of a
chunk above 18432 before it takes block 512), and whether parking the LM heads buys a one-chunk prompt. `plan_room()`
takes the room from the budget measured once at start, so the chunk boundaries, and so the text, do not depend on what
the previous request left in memory.

### Expert banks: lend, return, drip

`MixedExpertCache` (`src/experts/tq3_expert_cache.hpp`, `mixed_expert_cache.cpp`) keeps one device bank of expert slots
per MoE layer, filled from the pinned packed experts (`packed_experts.hpp`), the GGUF through a host RAM tier
(`host_expert_tier.hpp`, `fn_host_tier.hpp`) or prepacked blocks; misses are copies, next-layer predictions are
prefetched (`expert_prediction.hpp`). Slots per layer come from `expert_fit.hpp` / `expert_bank_plan.hpp`.

All slots of a bank have one size, unless the experts of a layer differ in stored width (EXL3 packs, #381): then
`sized_slots.hpp` gives every slot its own size, for the plan and the cache alike, and the kernels find a slot through the
bank's offset table. Any top-k experts fit such a bank together; a larger set (a verify block, a prompt lot) must be cut
with `fit_prefix()`. Blocks of the RAM tier keep the widest size.

When a prefill needs more memory than is free, the `BankLedger` (`expert_bank_plan.hpp`) lends banks to it (least
recently used first, `--prefill-borrow auto|all|N`); small cards lend every bank for a multi-chunk prompt. Image encodes
and the prompt cache's kept K/V growth lend banks the same way (`lend_device_memory`, `grow_kept`). After the prompt
`refill_borrowed()` returns them through one refill path whose shape is a `RefillPolicy` (`decode_rules.hpp`):

| `select_refill_policy` | loaded before the first token | the rest |
|---|---|---|
| unified memory (GB10), or every expert resident on one card | every held expert (full-bank maps and graphs stay valid) | none |
| `--split layer` | one expert per bank | queued, dripped per step (192 MB a forward), drained by a rank that finished early |
| partial-resident card, sm_80+ | 16..24 prompt-tail hot experts per bank (up to a quarter of a bank of 200+ slots, not on small cards) | dripped 32 MB per step after a step with <= 2 demand misses |
| partial-resident card, sm_70 | every held expert | none |

`plan_refill()` turns a policy and a bank's held / prompt-tail counts into "now" and "later"; `drip_refill()` runs the
later part on its own stream beside decode, marking the slots it writes so a decode step waits only for those.

### Attention: QSA, KV formats, host KV

Qwen4-35B-A3B carries QSA indexers: past 2,048 keys (CUDA; `--qsa-from N` raises it) a step attends the indexer's top
blocks plus the recent keys (`src/formats/kv/`: block scores and radix top-k in `qsa_select.cu`, a component without
model code: a model gives it a shape and its indexer weights; selected attention in `kv_qsa.cu`, the grouped prefill path
in `kv_qsa_grp.cu`). The K/V format is BF16 or the quantized `qsa-q8` / `qsa-q8q4`, which the loader picks
by itself for long contexts (`pick_auto_kv`); the MTP block keeps BF16 K/V. Old K/V pages move to host memory after a
long prompt (`kv_host_keep`: 16384 positions kept on small cards, 32768 otherwise). On Metal the QSA kernels are
`src/backends/metal/attention_qsa.hpp` (decode / verify) and `attention_qsa_pf.hpp` (prefill).

### Speculation: MTP and DFlash2

The native MTP head (`--mtp`, or the `mtp=` file of a manifest) drafts a chain; `keep_drafting` stops it below a draft
probability of 0.75. A DFlash2 drafter (`-md FILE`, `src/spec/dflash2_drafter.hpp`) drafts a block for one sequence and
verifies it as a tree (`TQFN_DFL_TREE`, default on). Verify blocks compute every row as its single step would, so greedy
output with drafts equals plain greedy decoding.

### `--exact on|off|strict`

`--exact on` (default) is repeatable: the same request gives the same text on every run and at every context depth,
and a row's result does not depend on its block: verify width, draft count, `--np` batch and the banks resident do not
change the text (ctest `exact-invariance` for the weight formats, `decode-rules` for the rules, `qsa_tc` for the QSA group
union). `--exact strict` refuses to load instead of warning when an engine has no exact path, an approximation is asked
for, or the memory fit would apply a lossy change (on Metal, memory-forced non-BF16 KV is refused per request, and
`qwen35-mlx` QSA is refused at load from its effective threshold; on Flash-Next SM12x, default-on MXFP8 prefill/head
GEMMs are turned off automatically; FITQ files still use their format's native int8 activations). `--exact off` adds measured approximations: fp16 accumulation for prefill GEMM blocks of 256+ rows
(`fast_accumulate`), a deterministic route-tail skip (rank 8 on one card, 10 under `--split layer`) and the CPU miss
pool. See [options](reference/options.md#exact-and-speed---exact-onoffstrict).

### CUDA graphs

Decode and verify steps run from CUDA graphs: per-layer graphs re-captured each step on unified memory and on PCIe cards
before Blackwell (`layer_graphs`, `fn_graphs.hpp`), plus full-step, MTP and accept graphs on `FullStepGraphRunner`.
Graphs belong to one `DecodeModel`, keyed by its owner id, and are re-captured when a bank is rebuilt (`bank_epoch`).
Anything inside a step keeps its device pointers fixed and does not sync the host.

### The 16 GB tier and sm_70

`is_small_card()` (< 16 GiB free or <= 17000 MiB total, partial-resident experts) switches the 16 GB defaults: compact
dense cache, staging slices, 64 MTP slots, 16K device K/V window, every bank lent for a multi-chunk prompt, start-up
preload of the bank slots from the RAM pack (`startup_preload_count`). Volta (V100, sm_70) has no `mma.m16n8k*`: one
capability query (`has_mma_m16n8`) routes it to its own kernels (`qwen4exp_volta.cu`, `volta_*` formats, plain-row
expert banks) and to the sm_70 refill policy.

### Multi-GPU

`--split layer` (`src/engine/lockstep.hpp`, `split_fit.hpp`, `src/core/layer_split.hpp`): one rank per GPU, as one
`tqserve` each or as threads of one process (`src/backends/cuda/split_launch.hpp`); rank 0 serves. Muse drives its ranks
itself; for the other engines every state-changing engine call goes to the other ranks first, so all make the same
decisions, and hidden rows cross the layer boundary over NCCL (`src/core/tp_comm.hpp`). The ranks agree on layer ranges
and on the memory fit, and pipeline prompt chunks (`split_prefill_chunk`). `--split experts`
(`src/experts/expert_parallel.hpp`) spreads a MoE layer's experts over two boxes. See [the multi-GPU
guide](guides/multi-gpu.md).

## Metal / MLX (`src/backends/metal/`)

Built with `-DTQLLM_CUDA=OFF -DTQLLM_MLX=ON` against the patched MLX ([Mac guide](guides/mac.md)). Engines:
`engine_mlx.cpp` (Qwen3.5 / 3.8), `engine_qwen4_mlx.cpp` + `mlx_qwen4.cpp` (Qwen4-35B-A3B: MoE kernels, QSA, DFlash2 in
`qwen4_dflash2.cpp`), `engine_inkling2_mlx.cpp`, `engine_muse15_mlx.cpp` (Muse Glimmer 1.5). Exactness on Metal follows
the same rule: verify rows equal their one-row calls (`attention_rows.hpp`, `attention_exact.hpp`). Qwen4 prefill reads
the next chunk's PLE (per-layer embedding) rows into the host table's row cache on a host thread while the GPU runs the
current chunk (`PlePrefetch`, `mlx_qwen4_helpers.hpp`): the gather then finds them cached, same rows and bits. `ane_*`
is the parked Neural Engine route. [MLX_BACKEND.md](MLX_BACKEND.md) is the older development log.

## tqserve and tqChat (`tools/serve/`)

| File | Role |
|---|---|
| `scheduler.hpp` | `--np N`: connection threads enqueue, one engine thread owns every model call, admits and steps slots |
| `admission.hpp` | a request whose prefill runs out of memory while others run waits instead of failing |
| `session.hpp`, `jinja_template.cpp` | prompt layout, tool calls, reasoning, repeat guard |
| `api_adapters.hpp` | `/v1/responses` and `/v1/messages` on top of chat completions |
| `router.hpp`, `peer.hpp`, `state_peer.hpp` | `--peer` multi-box routing and conversation states fetched between boxes |
| `embeddings.hpp`, `readouts.hpp` | `/v1/embeddings`, tqSense readouts |
| `monitor*.hpp`, `monitor.html` | read-only telemetry at `/monitor` ([MONITOR.md](MONITOR.md)) |
| `monitor_server.hpp`, `chat.html` | tqChat: the built-in chat page at `/` and `/chat` (tool loop, settings, HTML / SVG preview, html file cards, per-reply stats chip), proxied to the server's own `/v1/chat/completions`; `tests/test_chat_ui.py`, `tests/test_chat_filecard.py` |

## Where to start

| Task | Start in | Tests |
|---|---|---|
| Qwen4 prefill memory, chunking, bank borrow | `qwen4exp/prefill_plan.hpp`, `fn_engine_prefill.cpp` | `prefill-plan`, `expert_bank_plan` |
| Bank refill after a prompt | `decode_rules.hpp` (`RefillPolicy`), `fn_engine_prefill.cpp` `refill_borrowed`, `mixed_expert_cache.cpp` | `decode-rules` |
| Qwen4 decode speed / a kernel | `fn_layer_forward.cpp`, `qwen4exp*.cu`, `src/formats/weight/` | the kernel's `tests/*.cu`, `exact-invariance` |
| CUDA graphs, staging memory, expert bank loans | [Shared runtime parts](#shared-runtime-parts) | the part's tests and [those of every engine that uses it](#tests-per-engine) |
| QSA | `src/formats/kv/`: `qsa_select.cu` (indexer, top-k), `qsa_gather.cu`, `kv_qsa.cu`, `kv_qsa_grp.cu`, Metal `attention_qsa*.hpp` | `qsa_tc`, `qwen4exp_qsa`, `qsa_shapes`, `qsa_topk_rank`, `qsa_grouped_exact`, `qsa_pack_exact` |
| MTP / DFlash2 | `fn_mtp.cpp`, `fn_engine_decode.cpp`, `src/spec/` | `decode-rules`, `qwen4exp_tree`, `qwen4exp_mtp_checkpoint`, `tree`, `dflash` |
| Memory fit at start | `memory_plan.hpp`, `fn_engine_load.cpp`, `src/engine/fit_context.hpp` | `memory-plan` |
| `--split layer` | `src/engine/lockstep.hpp`, `split_fit.hpp`, `decode_rules.hpp` split rules | `lockstep`, `layer-split`, `tests/test_split_layer_np.py` |
| A weight format | `src/formats/weight/weight_format.hpp`, `weight_registry.cpp`, `matvec_rules.hpp` | format tests, `exact-invariance` |
| A KV format | `src/formats/kv/kv_format.hpp`, `kv_registry.cpp` | `kv_mem_count`, attention tests |
| A new architecture | [guides/adding-a-model.md](guides/adding-a-model.md) | schema, CPU reference, serve smoke |
| Server / API | `tools/tqserve.cpp`, `tools/serve/` | CPU tests (`ctest -L cpu`), `tests/test_*_live.py` |
| tqChat / monitor UI | `tools/serve/chat.html`, `monitor.html` | `tests/test_chat_ui.py`, `tests/test_monitor_ui.py` |
| Metal | `src/backends/metal/` | `ctest` in an MLX build (`cmake/mlx.cmake`) |
| An env flag | `config/flags.yaml`, then `tools/gen_flags.py` | `flags_registry` |

## Invariants

- **Share on proof** (AGENTS.md rule 19). Shared parts have two real users with the same math and layout; a kernel of one
  architecture stays in its folder.
- **One implementation per job.** A size, card class or strategy is a policy parameter of the one code path
  (`RefillPolicy`, `PrefillSizingPolicy`, the matvec rule table), never a second full kernel or a second planner.
- **One attention arithmetic.** Plain decoding and every verify path compute attention the same way, so greedy output
  with a drafter equals greedy output without one.
- **Formats are strategies.** The engine asks the weight / KV format; it does not branch on the type.
- **The memory fit decides placement at load** and prints what it chose; a new memory consumer is counted by the fit.
- **Decisions are pure functions** with CPU tests; the CUDA code calls them.

## Cleanup candidates

Found with no callers in the build but left in place; remove them in a change of their own:

- `expand_u` (`src/formats/weight/tq4_matvec.cuh`): kept on purpose for Blackwell trials.
- `tile8`, `e2m1_scaled` (`inkling2/loop/inkling2_rows.hpp`, Metal source): need a Mac build to check.
- `TQFN_DFL_TREE` (linear-chain DFlash2 verify) and `TQFN_DENSE_INT8` (int8 dense prefill, measured slower): still read,
  so removing them changes what a setting does.
- `test-gdn-fast`: built, not registered with ctest.
