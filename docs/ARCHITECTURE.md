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
| backends | `src/backends/<platform>/` | `cuda/`, `metal/` (MLX), `vulkan/`, `android/`: each lists the engines it serves in `builtin_<platform>.cpp` |
| models | `src/models/<family>/<arch>/` | one folder per architecture: `qwen/qwen35`, `qwen/qwen4exp`, `qwen/qwen2`, `glm/glm5next`, `minimax/m3`, `inkling2/loop`, `nanbeige/nanbeige4` |
| components | `src/formats/weight/`, `src/formats/kv/`, `src/kv/`, `src/experts/`, `src/spec/`, `src/vision/` | weight and KV formats (registries), KV store and conversation state, MoE routing / expert caches, drafting, vision |
| core | `src/core/` | CUDA helpers, GEMMs, graph capture, GGUF / safetensors readers, tokenizer, options, generated flags |

## Request path

```mermaid
flowchart TD
    C[client: OpenAI / Anthropic API, tqChat at /] --> H[tools/tqserve.cpp: HTTP, auth, /health]
    H --> T[chat template: session.hpp native Qwen layout or jinja_template.cpp; tokenizer src/core/tokenizer.cpp]
    T --> S{--np N > 1?}
    S -- yes --> SCH[tools/serve/scheduler.hpp: one engine thread, slots, admission.hpp queues on OOM]
    S -- no --> M
    SCH --> M[tqllm::Model src/engine/model.cpp]
    M --> R[registry.hpp: first matching engine of builtin_cuda / builtin_mlx / builtin_vulkan]
    R --> E1[qwen35: Qwen3.5 / 3.8 dense + qwen35moe]
    R --> E2[qwen4exp FlashNextEngine: Qwen4-35B-A3B GGUF or .tqfn]
    R --> E3[inkling2, glm5next, minimax, MLX and Vulkan engines]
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
| `fn_graphs.hpp` | decode / verify CUDA graphs |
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

When a prefill needs more memory than is free, the `BankLedger` (`expert_bank_plan.hpp`) lends banks to it (least
recently used first, `--prefill-borrow auto|all|N`); small cards lend every bank for a multi-chunk prompt. Image encodes
and the prompt cache's kept K/V growth lend banks the same way (`lend_device_memory`, `grow_kept`). After the prompt
`refill_borrowed()` returns them through one refill path whose shape is a `RefillPolicy` (`decode_rules.hpp`):

| `select_refill_policy` | loaded before the first token | the rest |
|---|---|---|
| unified memory (GB10), or every expert resident on one card | every held expert (full-bank maps and graphs stay valid) | none |
| `--split layer` | one expert per bank | queued, dripped per step (192 MB a forward), drained by a rank that finished early |
| partial-resident card, sm_80+ | 16..24 prompt-tail hot experts per bank | dripped 32 MB per step after a step with <= 2 demand misses |
| partial-resident card, sm_70 | 10..14 | dripped 48 MB per step after a step with <= 4 misses |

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

### `--exact on|off`

`--exact on` (default) is repeatable: the same request gives the same text on every run and at every context depth,
and a row's result does not depend on its block: verify width, draft count, `--np` batch and the banks resident do not
change the text (ctest `exact-invariance` for the weight formats, `decode-rules` for the rules, `qsa_tc` for the QSA group
union). `--exact off` adds measured approximations: fp16 accumulation for prefill GEMM blocks of 256+ rows
(`fast_accumulate`), a deterministic route-tail skip (rank 8 on one card, 10 under `--split layer`) and the CPU miss
pool. See [options](reference/options.md#exact-and-speed---exact-onoff).

### CUDA graphs

Decode and verify steps run from CUDA graphs: per-layer graphs re-captured each step on unified memory and on PCIe cards
before Blackwell (`layer_graphs`), plus full-step and accept graphs. Graphs belong to one `DecodeModel`, keyed by its
owner id, and are re-captured when a bank is rebuilt (`bank_epoch`). Anything inside a step keeps its device pointers
fixed and does not sync the host.

### The 16 GB tier and sm_70

`is_small_card()` (< 16 GiB free or <= 17000 MiB total, partial-resident experts) switches the 16 GB defaults: compact
dense cache, staging slices, 64 MTP slots, 16K device K/V window, every bank lent for a multi-chunk prompt, start-up
preload of the bank slots from the RAM pack (`startup_preload_count`). Volta (V100, sm_70) has no `mma.m16n8k*`: one
capability query (`has_mma_m16n8`) routes it to its own kernels (`qwen4exp_volta.cu`, `volta_*` formats, plain-row
expert banks) and to the sm_70 refill policy.

### Multi-GPU

`--split layer` (`src/engine/lockstep.hpp`, `split_fit.hpp`, `layer_split.hpp`): one `tqserve` per GPU, rank 0 serves;
every state-changing engine call goes to the other ranks first, so all make the same decisions, and hidden rows cross
the layer boundary over NCCL (`src/core/tp_comm.hpp`). The ranks agree on layer ranges and on the memory fit, and pipeline
prompt chunks (`split_prefill_chunk`). `--split experts` (`src/experts/expert_parallel.hpp`) spreads a MoE layer's
experts over two boxes. See [the multi-GPU guide](guides/multi-gpu.md).

## Metal / MLX (`src/backends/metal/`)

Built with `-DTQLLM_CUDA=OFF -DTQLLM_MLX=ON` against the patched MLX ([Mac guide](guides/mac.md)). Engines:
`engine_mlx.cpp` (Qwen3.5 / 3.8), `engine_qwen4_mlx.cpp` + `mlx_qwen4.cpp` (Qwen4-35B-A3B: MoE kernels, QSA, DFlash2 in
`qwen4_dflash2.cpp`), `engine_inkling2_mlx.cpp`. Exactness on Metal follows the same rule: verify rows equal their
one-row calls (`attention_rows.hpp`, `attention_exact.hpp`). Qwen4 prefill reads the next chunk's PLE (per-layer
embedding) rows into the host table's row cache on a host thread while the GPU runs the current chunk
(`PlePrefetch`, `mlx_qwen4_helpers.hpp`): the gather then finds them cached, same rows and bits. `ane_*` is the parked
Neural Engine route. [MLX_BACKEND.md](MLX_BACKEND.md) is the older development log.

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

- **One implementation per job.** A size, card class or strategy is a policy parameter of the one code path
  (`RefillPolicy`, `PrefillSizingPolicy`, the matvec rule table), never a second full kernel or a second planner.
- **One attention arithmetic.** Plain decoding and every verify path compute attention the same way, so greedy output
  with a drafter equals greedy output without one.
- **Formats are strategies.** The engine asks the weight / KV format; it does not branch on the type.
- **The memory fit decides placement at load** and prints what it chose; a new memory consumer is counted by the fit.
- **Decisions are pure functions** with CPU tests; the CUDA code calls them.

## Cleanup candidates

Found with no callers in the build but left in place; remove them in a change of their own:

- `recurrent_forward`, `attention_forward`, `replay_mix` (`qwen4exp/fn_layers.hpp`) and `f32_to_half_host`
  (`fn_runtime.hpp`): used only by the retired stage tool in `archive/`.
- `mma_f16_k8`, `mma_f16acc_k8`, `mma_s8_m8n8k16`, `mma_tf32` (`src/core/common.cuh`): unused PTX wrappers of the
  core set.
- `expand_u` (`src/formats/weight/tq4_matvec.cuh`): kept on purpose for Blackwell trials.
- `wrap_idx` (`x3/codec_mul1.cuh`), `reconstruct_plain` (`x3/reconstruct.cuh`): unused parts of the ported X3 code.
- `tile8`, `e2m1_scaled` (`inkling2/loop/inkling2_rows.hpp`, Metal source) and `quantizeRows`,
  `quantizeSegmentedHalf` (`metal/ane_program.mm`): need a Mac build to check.
- `TQFN_DFL_TREE` (linear-chain DFlash2 verify) and `TQFN_DENSE_INT8` (int8 dense prefill, measured slower): still read,
  so removing them changes what a setting does.
- `test-gdn-fast`: built, not registered with ctest.
