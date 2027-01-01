# TQLLM flags

Generated from `config/flags.yaml` (`tools/gen_flags.py`). `tqserve --list-flags` prints the same table;
every tool stops at start-up when a retired name is set and warns about unknown `TQLLM_*` names. Settings are
command-line options (`docs/CONFIG.md`).

## Environment

| Flag | Default | What it does | Use instead |
|---|---|---|---|
| `TQLLM_MLX_CACHE_LIMIT_MIB` | - | MiB: MLX buffer-cache limit for the Mac tools (default 512) |  |
| `TQLLM_MLX_PREFILL_CHUNK` | - | N: prefill chunk rows for tqmlx-dflash (>= 128; 2048 is the measured best) |  |
| `TQLLM_VK_DEVICE` | - | N: Vulkan builds use physical device N (vulkaninfo order) instead of the first discrete GPU |  |
| `TQLLM_THREADS` | - | N: CPU backend (src/backends/cpu) worker threads (default: the affinity count when the process is pinned, else the physical cores) |  |
| `TQLLM_VK_EXPERT_SLOTS` | - | N: Vulkan qwen4exp keeps at most N routed experts per layer on the card (default: what the card has left) |  |
| `TQLLM_MATVEC_RULE` | - | override the matvec kernel rule table (src/formats/weight/matvec_rules.hpp) per format bits: "BITS:KERNEL[:PF],... (KERNEL legacy or split16)", e.g. "3:split16:2,21:legacy" (3 TQ3, 4 TQ4, 14 IQ4N, 21 IQ3) |  |
| `TQLLM_GLM_EXPERT_SLOTS` | 0 | GLM-5.3-Flash: keep only this many routed experts of every MoE layer resident, in a MixedExpertCache bank (0: the whole expert stack on the device). The experts a token needs are streamed from the GGUF / the packed file, so the tokens do not change; it also turns off the decode CUDA graph |  |
| `TQLLM_GLM_EXPERT_BUDGET_MB` | banks + 25 % | GLM-5.3-Flash: device bytes the expert banks plus loader staging may hold. With TQLLM_GLM_EXPERT_SLOTS it caps them; on its own it turns on the shared byte-budget plan (src/experts/expert_bank_plan.hpp), which gives every MoE layer top-k slots and the rest of the bytes to the layers whose routing spreads over more experts (measured over the prompt, re-planned when it ends) |  |
| `TQLLM_GLM_EXPERTS` | - | GLM-5.3-Flash: packed expert file (glm-pack-experts MODEL.gguf OUT.tqfnexp) for the expert banks: a bank miss copies the expert instead of repacking it; the engine page-locks it when it is at most half the host RAM, which also lets it prefetch (TQLLM_GLM_EXPERT_PF); a bigger file copies misses through pinned staging |  |
| `TQLLM_HOST_TIER` | auto | DeepSeek-V4.1 / NemoChonk: elastic pinned host RAM tier for cold experts (auto: up to 60 % of host RAM, or when routed experts exceed host RAM up to 84 % with direct I/O / 75 % without direct I/O including NemoChonk and Windows, in 512 MiB chunks on discrete GPUs, off under WSL; NemoChonk on one GPU pins no more than the experts missing in VRAM need; off / 0: disable; N: cap at N GiB) |  |
| `TQLLM_HOST_TIER_RESERVE` | auto | DeepSeek-V4.1 / NemoChonk: host RAM kept available beside pinned HostTier chunks (auto: 5 % of host RAM clamped to engine bounds, or 9 % for oversized direct-I/O models; N: explicit reserve in GiB >= 1.0, clamped to 4096; unified-memory GPUs keep their system floor) |  |
| `TQLLM_DS41_SUFFIX_DRAFT` | auto | DeepSeek-V4.1: SuffixCopy context-lookup speculative drafting depth (auto: adaptive up to 6 tokens, 0 / off: disable, 1..7: explicit max draft tokens) |  |
| `TQLLM_DS41_DRAFT` | 0 | DeepSeek-V4.1: enable session-aware n-gram drafting (per-request SuffixCopy(2) + 32K session SuffixCopy(3) + adaptive policy) beside SuffixCopy (1 enables, 0 keeps default SuffixCopy) |  |
| `TQLLM_DS41_DSPARK_CONF` | auto | DeepSeek-V4.1: DSpark neural drafter confidence gating (auto: survival policy slot0>=0.65 / cum>=0.48 on partial-VRAM expert banks, 0.25 / 0.15 on full-VRAM banks; 0 / off: accept all draft slots; float in [0.0, 1.0]: explicit per-slot cutoff) |  |
| `TQLLM_DS41_ENGRAM_CACHE_MB` | auto | DeepSeek-V4.1: bounded in-RAM exact FP32 Engram row cache in MiB (auto: 512 MiB on >= 32 GiB hosts, 128 MiB on >= 16 GiB, else off; 0 / off: disable; N: MiB clamped to 0..4096) |  |
| `TQFN_ARENA_MB` | - | MB: Flash-Next scratch arena size instead of the measured rule (the high-water mark is printed at exit) |  |
| `TQFN_CPU_MISS` | 0 | N: compute up to N missed experts per layer call on the CPU instead of copying them to the GPU (default on small cards with non-trellis expert formats: min(15, cores / 2 - 1); GGML_TQT opt-in via explicit N > 0; else off) |  |
| `TQFN_DENSE_INT8` | 0 | 1 / 2: int8 activations for the dense prefill projections (per-32 / per-token scales); 0 = fp16 (exact path) |  |
| `TQFN_DFL_TREE` | 1 | 0 / 1: 1 (default) = DFlash2 multi-branch tree verification; 0 = linear chain verification |  |
| `TQFN_DRAFT_VOCAB` | - | FILE: the MTP draft vocabulary (overrides the manifest's draft_vocab) |  |
| `TQFN_PACK_SHARE` | 0 | 1: with an experts file (manifest experts=), map this rank's slice of the pack read-only and pin the page-cache pages in place (cudaHostRegister) instead of copying it into a private pinned buffer, so every tqserve that opens the same file shares one copy in RAM (8 ranks of one model: ~13 GB private instead of ~70 GB). Not with sm_80+ tiled banks, which rewrite the pack in place; falls back to the private copy when the pinning is refused |  |
| `TQFN_PACK_PIN` | 1 | 0: disable the pinned RAM experts pack (GGUF / non-experts= paths only; ignored with manifest experts=). Also defaults the host expert tier to 0 (no HostExpertTier and no POSIX_FADV_DONTNEED) unless TQFN_HOST_TIER_MB is set; when the banks hold every expert, only refills after a borrowing prefill read the file |  |
| `TQFN_HOST_TIER_MB` | - | N: cap the pinned host expert tier budget (base + fixed chunks, including full_base_bytes) at N MiB when experts are read on demand (0 = disable tier and page eviction), and disable elastic tier chunks. Unset with TQFN_PACK_PIN=0 defaults to 0 |  |
| `TQFN_KV` | - | KV format for Flash-Next attention (name from the KV format registry; default bf16) |  |
| `TQFN_KV_HOST` | auto | auto (default): on for discrete GPUs, off on unified memory; 1 / 0 force it. On: K/V older than TQFN_KV_HOST_KEEP positions lives in host memory after a long prompt (frees VRAM for expert banks; decode copies only the selected rows) |  |
| `TQFN_KV_HOST_KEEP` | 32768 (16384 on small cards) | positions of K/V kept on the device with TQFN_KV_HOST=1 (16384 on <=16 GB cards so 32K-64K contexts offload old K/V; 32768 otherwise) |  |
| `TQFN_KV_GROW_REPLY` | 0 | 1: a sequence's K/V is sized for its prompt and the first 2048 reply rows and grows in place while the reply is written (grow_kept), instead of mapping max_tokens rows up front; a reply that cannot grow ends with finish reason length |  |
| `TQFN_LAYER_SLOTS` | - | comma list of expert slots per layer (overrides the packed file's .slots profile) |  |
| `TQFN_MTP_SLOTS` | 256 | MTP expert slots (every expert when the trunk keeps every expert; 64 on small cards) |  |
| `TQFN_PREFILL_INT8` | 0 | 1 / 2: int8 activations for the layer-major expert GEMMs (per-32 / per-token scales) |  |
| `TQFN_PRESENCE_LASTN` | 64 | N: Flash-Next presence_penalty window, the last N output tokens (0 = the whole output, as OpenAI / vLLM) |  |
| `TQFN_LOOP_BREAK` | 0 | M: when the sampled output ends in three back-to-back copies of a block of >= M tokens, the token that would start a fourth copy is dropped from the candidates (0 = off; clamped to 0..16384, greedy requests unchanged). Runs with a shorter period and text repeated with other text between are never touched. If every filtered candidate is dropped (including top_k=1 or a single GPU-filtered candidate) or has zero mass left after penalties, the row is rebuilt from full logits over non-banned tokens; if no non-banned token exists, sampling is left unchanged |  |
| `TQLLM_MONGREL_KV_HMAC_KEY` | - | HMAC-SHA256 shared secret for verifying MongrelKV page manifests (mutually exclusive with --mongrel-kv-hmac-key-file; requires --enable-mongrel-kv-dir or --allow-mongrel-kv-inline) |  |
| `MONGRELKV_MAX_BLOB_BYTES` | 2147483648 (disk) / 1073741824 (inline) on 64-bit; 268435456 on 32-bit | N: strict base-10 wire blob byte ceiling for MongrelKV pages (hard max 4294967296 on 64-bit, 268435456 on 32-bit). Explicit --mongrel-kv-max-page-bytes or config max_inline_bytes takes precedence, but malformed or out-of-range env values always fail closed |  |
| `MONGRELKV_MAX_DECODED_BYTES` | 4294967296 on 64-bit; 1073741824 on 32-bit | N: strict base-10 expanded FP32 decoded accounting ceiling for MongrelKV pages (hard max 17179869184 on 64-bit, 1073741824 on 32-bit). Explicit config max_decoded_bytes takes precedence, but malformed or out-of-range env values always fail closed |  |

## Debug

| Flag | Default | What it does | Use instead |
|---|---|---|---|
| `TQLLM_DEBUG` | off | comma list of diagnostics, each key or key:value; every key is in config/debug_keys.yaml and the Debug keys table below |  |
| `TQLLM_KERNEL_TRACE_DIR` | - | folder for the records of tools/dev/kernel_trace.cpp (which kernels a process launches); read by that library only, not by the engine |  |
| `TQLLM_KERNEL_TRACE_LABEL` | - | name of the run in those records, for a model run that is no ctest |  |
| `TQLLM_KERNEL_TRACE_CUPTI` | - | path of the libcupti.so the trace library loads (default: libcupti.so of the library path) |  |
| `TQLLM_DFLASH_DRAFTS` | - | Muse DFlash2: override max draft tokens per speculative round (0..block-1) |  |
| `TQLLM_DFLASH_TAU` | 0 | Muse DFlash2: confidence threshold among top-16 candidates to truncate draft chain |  |
| `TQLLM_TOPK_MT` | 0 | multi-tile override for u4h/k3 topk16 verification head (0 = auto) |  |
| `TQFN_DFL_TREE_BUDGET` | 7 | Draft node budget (1..15) for DFlash2 tree verification (total verify tokens = budget + 1) |  |
| `TQFN_KEEP_MTP_WITH_DFLASH` | 0 | 1: keep the MTP expert bank loaded alongside DFlash2 under --drafter auto on full-resident Ampere+ GPUs |  |
| `TQFN_COPY_MIN` | 6 | Tokens of the text's end that must match before a copy draft replaces the DFlash2 tree (or its chain), and the least length of the copy (0 = never). With --exact on a copy has at most 7 tokens, so 8 or more turns these copies off there |  |
| `TQFN_GPU_PLE` | 1 | 1 / 0: map per-layer token embeddings into device-readable pinned host memory when enough host RAM is free |  |
| `TQFN_PREFILL_MXFP8` | 1 | 1 / 0: resident SM121 MXFP8 cuBLASLt GEMM for dense prefill projections >= --dense-min tokens |  |
| `TQFN_VERIFY_HEAD` | k3 | k3 / u4h / 0: quantized top-16 candidate verify head with exact Q6_K rescore (0 disables) |  |

## Retired (the tool stops; use the replacement)

| Flag | Default | What it does | Use instead |
|---|---|---|---|
| `TQLLM_DEBUG_DRAFT` | - | removed | TQLLM_DEBUG=draft |
| `TQLLM_DFLASH` | - | removed | -md / --model-draft FILE |
| `TQLLM_DRAFT_D` | - | removed | tqserve --draft-max N |
| `TQLLM_DRAFT_VOCAB` | - | removed | --draft-vocab FILE |
| `TQLLM_FAKEQ_K` | - | removed | TQLLM_DEBUG=fakeq_k:N |
| `TQLLM_FAKEQ_V` | - | removed | TQLLM_DEBUG=fakeq_v:N |
| `TQLLM_IQ3_OLD` | - | removed | TQLLM_MATVEC_RULE=21:legacy |
| `TQLLM_IQ3_PF` | - | removed | TQLLM_MATVEC_RULE=21:split16:PF |
| `TQLLM_IQ4N_PF` | - | removed | TQLLM_MATVEC_RULE=14:split16:PF |
| `TQLLM_KV` | - | removed | --kv FORMAT or -ctk / -ctv |
| `TQLLM_KV8` | - | removed | -ctk q8 (or --kv q8) |
| `TQLLM_KV_K` | - | removed | -ctk / --cache-type-k |
| `TQLLM_KV_T4K3V` | - | removed | --kv t4k-turbo3v |
| `TQLLM_KV_T4KV` | - | removed | --kv t4kv |
| `TQLLM_KV_TQ3` | - | removed | --kv tq3 |
| `TQLLM_KV_TURBO3_V` | - | removed | --kv q8k-turbo3v |
| `TQLLM_KV_V` | - | removed | -ctv / --cache-type-v |
| `TQLLM_LOOKUP` | - | removed | --lookup L |
| `TQLLM_LOOKUP_FIRST` | - | removed | --lookup-first K |
| `TQLLM_MATVEC_LOG` | - | removed | TQLLM_DEBUG=matvec |
| `TQLLM_MEMLOG` | - | removed | TQLLM_DEBUG=memlog |
| `TQLLM_PREFILL_BUF` | - | removed | -ub / --ubatch-size N |
| `TQLLM_PREFILL_PROGRESS` | - | removed | TQLLM_DEBUG=prefill |
| `TQLLM_PROFILE` | - | removed | TQLLM_DEBUG=profile |
| `TQLLM_REPEAT_LIMIT` | - | removed | tqserve --repeat-limit N |
| `TQLLM_STAGEPROF` | - | removed | TQLLM_DEBUG=stageprof |
| `TQLLM_STEP_PROF` | - | removed | TQLLM_DEBUG=steps |
| `TQLLM_TF_DUMP` | - | removed | TQLLM_DEBUG=tf_dump:FILE |
| `TQLLM_TQ3_OLD` | - | removed | TQLLM_MATVEC_RULE=3:legacy |
| `TQLLM_TQ3_TUNE_LOG` | - | removed | TQLLM_DEBUG=tune |
| `TQLLM_TQ4_OLD` | - | removed | TQLLM_MATVEC_RULE=4:legacy |
| `TQLLM_TQ4_TUNE_LOG` | - | removed | TQLLM_DEBUG=tune |
| `TQLLM_TREE` | - | removed | tree verify is on with -md; --no-tree turns it off |
| `TQLLM_TREE_CHAIN` | - | removed | TQLLM_DEBUG=tree_chain |
| `TQLLM_VRAM_MARGIN_MB` | - | removed | -fitt MiB (-fit on\|off) |
| `TQFN_DFL_HEAD_K3` | - | removed | the measured default (4-bit u4h draft head, 3-bit k3 verify head) is the only path |
| `TQFN_TAIL_SKIP` | - | removed | --exact off (tail skip at rank 8) |

## Debug keys (`TQLLM_DEBUG=key,key:value,...`)

Generated from `config/debug_keys.yaml`.

| Key | Value | What it does |
|---|---|---|
| `accept` |  | MiniMax acceptance per draft depth |
| `arena` |  | Flash-Next: the prefill arena's high-water mark per prompt |
| `attn_one_part` |  | Qwen3.5 gated attention: one-part attention instead of the two-part chain (A/B) |
| `build_split` |  | Metal Qwen3.5: host graph-build time per stage |
| `calib_dump` | LAYERS:DIR | 27B prefill: the FP16 inputs of the quantised matrices of LAYERS, e.g. 0-3 or 4+9, appended to DIR as L<layer>_<role>.x16 + .json for weight quantisers; skips decode, graph capture and the load-time calibration; docs/guides/tqv12.md |
| `capture_throw` | L | a layer-L graph capture fails after its mixer core: tests the plain rerun |
| `commit_overlap` |  | opt-in: --mtp commit replay on a side stream overlapping the draft passes; same results, single slot only so far |
| `composite_serial` |  | composite matrix parts one after another on the main stream instead of concurrently: A/B, same results |
| `count_nodes` |  | Metal Qwen3.5: count MLX dispatches per forward stage |
| `cpu_check` |  | Flash-Next CPU expert pool: int8 vs fp32 and packed-row rebuild checks at exit; Vulkan Inkling: no resident expert plan |
| `cuda_fault` | N | tqserve: the N-th admitted request faults the GPU (tests the lost-context path) |
| `decode` |  | Qwen3.5: decode progress on stderr |
| `df_q8` |  | Qwen4/Muse15 MLX DFlash2: use Q8 drafter weights instead of 4-bit NAX (A/B) |
| `head_full` |  | Qwen4: the greedy token from the whole output head, never from the 16 candidates of its 3 or 4 bit copy; the draft copies stay |
| `muse_bf16` |  | Muse15 MLX: keep dense weights and lm_head in BF16 instead of affine Q4/Q8 (A/B) |
| `muse_q8` |  | Muse15 MLX: use affine Q8 g64 dense weights instead of 4-bit NAX (A/B) |
| `muse_qsa` | FILE | Muse CUDA --qsa-from: read the QSA indexers from GGUF FILE instead of the model file |
| `muse_qsa_budget` | N | Muse CUDA --qsa-from: positions a sparse row picks (default 4092, at most 8188) |
| `dflash_rankstats` |  | Metal DFlash2: the rank of each accepted token among the drafter's 16 candidates |
| `dflash_spec_only` | 1 | tqmlx-dflash bench: speculative runs only (no plain reference run) |
| `dflash_tap_offset` | N | Qwen4 MLX DFlash2: override layer offset added to target_layer_ids for next_attn_mix capture (default 1) |
| `dflash_warm_tokens` | N | tqmlx-dflash bench: warm-up runs stop after N tokens |
| `draft` |  | first draft / accept decisions |
| `ds41_prof` |  | DeepSeek-V4.1: per-stage CUDA event latency breakdown for single-token decode |
| `nax_col_rm` | R | nax_affine_col 2-16 rows: use the old R-row tile kernel (2, 4 or 8; each tile rereads the weights) instead of nax_col_rows |
| `dftree` | NxK | Qwen4 DFlash2 greedy: every step verifies the best N rows of a tree with K children, no copies (0 = chain); timing experiments |
| `dfcyc` | [sync] | Qwen4 DFlash2 greedy draft-ahead per-cycle host timing (QWEN4_DFCYC); :sync evals the draft first (timing aid) |
| `draft_bench` | N | tqmlx-dflash bench: N synchronous draft calls after the prefill; prints the median ms and exits |
| `draft_split` |  | Metal DFlash2: host time of the first layer's draft parts, no sync |
| `draft_split_sync` |  | Metal DFlash2: as draft_split, evaluating at each mark (GPU time per part) |
| `draft_stages` |  | tqmlx-dflash bench: time the draft-ahead draft per stage |
| `drip` |  | expert caches: each background refill drip (experts, MB, still queued) on stderr |
| `ds41_dspark_probe` |  | DeepSeek-V4.1 DSpark: log per-slot draft agreement, latency (ms), and confidence scores on stderr |
| `ds41_prof` |  | DeepSeek-V4.1 CUDA: per prefill chunk and request, wall ms per phase (synchronized), expert bank hits / misses / upload MB and storage reads on stderr |
| `ds41_route_trace` | FILE | DeepSeek-V4.1 CUDA: write a binary expert-routing trace to a new file at this path (layer split appends .rank<N>; prefix all: to include prefill; replay with tools/perf/ds41_route_replay.py) |
| `ds41_tier` |  | DeepSeek-V4.1 CUDA: zero-sync per-request prefill/decode/total VRAM, HostTier, unique-vs-total NVMe read, and disk_MB summary on stderr (keeps CUDA graphs enabled) |
| `dump_attn` | FILE | Flash-Next: keep fp32 attention input rows instead of skipping them |
| `dump_feats` | DIR | DSpark drafter training data: the target layers' rows per request |
| `dump_gdn` | FILE | Flash-Next: Gated DeltaNet layer dumps (turns off the FP16 input images so the dump sees fp32 rows) |
| `expert_profile` | FILE | Flash-Next: int32 routing counts [layers][experts] (tools/fn_expert_profile.py); the banks start with each layer's most-routed experts |
| `fakeq_k` | N | quantise-dequantise K to N bits before the cache write (KV quality experiments) |
| `fakeq_v` | N | quantise-dequantise K / V to N bits |
| `fn_prefill_log` |  | Flash-Next: the prefill plan and turn-chunk grid of every prompt |
| `full_head` |  | the full int8 head, every row; with sampling the exact draw from every logit: the reference for the screened head |
| `gdn_scan_r2` | N | BF16 GDN prefill scan: N state rows per thread (default 2, 16 rows/TG; 1 = the old one-row kernel); bitwise equal |
| `glm_dump` |  | GLM-5.3-Flash: per-layer dumps (runs without CUDA graphs) |
| `glm_no_graph` |  | GLM-5.3-Flash: no captured layer graphs (A/B) |
| `graphs` | eager (optional) | log CUDA graph cache misses; eager disables Flash-Next trunk and MTP graph capture for comparison |
| `hc_down_split` |  | Qwen4 prefill HC down \| inject: separate silu / inject split kernel (default: in the GEMM epilogue, bitwise equal) |
| `hc_lazy` |  | Qwen4 prefill (n >= 256): HC combine writes residual + inverse RMS only; GEMMs normalise on the fly. REJECTED: 8K +0.3%, 8K-doc KL 0.021 vs default |
| `head3` |  | the LM head's first pass in 3 bits, k3: 0.22 GB less VRAM for Qwen3.8; sampling stays exact, greedy keeps the top-16 shortlist |
| `head_check` |  | exact sampling: every sampled column also drawn from all int8 logits, and the first-pass error in estimated sigmas; slow |
| `i8_alpha` | X | int8 prefill SmoothQuant strength, default 0.75 |
| `i8_nosmooth` |  | int8 prefill without the SmoothQuant column scales on plain-basis weights: A/B |
| `i8_own_w8` |  | int8 weight scratch allocated on its own instead of inside the FP16 prefill scratch: A/B |
| `inject_split` |  | Metal DFlash2: the parts of one inject (layer 0), no sync |
| `inject_split_sync` |  | Metal DFlash2: as inject_split, evaluating at each mark |
| `inkling2_dump` | FILE | Inkling-2-Mini: x0, every visit output and the final state of the first forward, F32 [n][D] each |
| `inkling_activation_32` |  | Vulkan Inkling: 32-column activation blocks instead of 256 (A/B) |
| `inkling_batch_cpu_control` |  | Vulkan Inkling: batched router logits on the CPU (A/B) |
| `inkling_pages` | N | Inkling-2-Mini: force the expert pool to N pages |
| `inkling_q8_cold` |  | Vulkan Inkling: Q8_0 expert layers stay cold (not resident) |
| `inkling_q8_fma_dot` |  | Vulkan Inkling: the fused-FMA Q8 dot shaders |
| `inkling_wide_down` |  | Vulkan Inkling: the wide down-projection shader for non-Q8 experts |
| `iq4_i8_twopass` |  | int8 prefill: IQ4_XS weights through FP16 and the quantise pass instead of straight to int8: A/B, same results |
| `keep_map` | FILE | Flash-Next expert pruning: int32 [layers][experts], each expert's index in a compact pack or -1 (pruned) |
| `kl_rows` | K | tqmlx-probe: the K worst rows of each chunk by KL |
| `kl_slice` | N | tqmlx-probe: mean KL per N-position slice of the prompt |
| `lattice_split` |  | Metal DFlash2: host time of building each part of one lattice, no sync |
| `matvec` |  | kernel picks |
| `mem` |  | Flash-Next / Inkling: memory ledger at load, prefill plan and decode step 8 |
| `memlog` |  | device memory per load stage |
| `minimax_dump` | FILE | MiniMax: the residual stream after every layer, {int32 layer, pos, n; float [n][H]} records (tools/minimax_ref.py) |
| `minimax_routes` | FILE | MiniMax: int64 routing counts [layers][experts] at exit (includes rejected verify rows) |
| `moe_cpu_share` | R | qwen35moe host experts: the CPU set's share of the host set's profiled routing, 0-1 (A/B; adaptive residency uses 1) |
| `moe_cpu_stats` |  | qwen35moe CPU expert pool: CPU time per job and GPU + handoff time between jobs, every 4000 jobs |
| `moe_cpu_threads` | N | CPU expert threads for qwen35moe, DS41 HostTierCpuExec, and DSpark CPU offload (0: disable CPU experts) |
| `layer_dump` | L:DIR | Flash-Next: every stage buffer of trunk layer L (mixers, attention block, shared and routed expert outputs, combine) as raw f32 files in DIR, to diff two GPUs stage by stage |
| `moe_dump` | DIR[@L] | qwen35 MoE expert inputs of prefill chunks, layer L only with @L; Flash-Next and NemoChonk: moe_dump:A-B:DIR, the routed experts' FP16 inputs and routes of trunk layers A..B per forward, for expert quantisers |
| `moe_nan` |  | Flash-Next decode split path: every layer call's routed-expert outputs checked for non-finite values; synchronises, slow |
| `moe_profile` | FILE | qwen35 MoE: per-layer expert routing counts written at exit |
| `moe_res_trace` | FILE | qwen35moe adaptive residency: committed routing per position to FILE (offline policy studies) |
| `moe_resident` | 0 | qwen35moe host experts: 0 turns adaptive residency off (static CPU set, A/B) |
| `mtp_depth` | N | Qwen4 Metal: override native MTP speculative draft depth (0 disables MTP) |
| `mtp_eager` |  | one-token MTP draft passes eagerly instead of as captured graphs: A/B, same results |
| `mtp_tau` | X | Qwen4 Metal: confidence floor on trailing MTP drafts d2+ (drop uncertain trailing drafts before verify) |
| `nax_pad` |  | nax_affine_prefill / hc_up_mix_prefill: restore zero-row padding of a partial last tile (default is the overlap-shifted last simdgroup, no pad/slice copy) |
| `no_far` |  | drafter ring window only |
| `no_guess` |  | Flash-Next: no next-layer expert guess copies in decode: A/B of the guess prefetch |
| `no_matrix_unit` |  | the M1-M4 paths on an M5: MLX affine weights, no tensor-op attention |
| `no_tg1024` |  | custom kernels at most 384 threads per threadgroup, as an M1 Max: the fused GDN step and the QSA block selection at 256, the decode / prefill rms norms through MLX; issue #55 |
| `no_turn_reuse` |  | Metal: every request prefills its whole prompt; the cold arm of a turn-reuse A/B |
| `nostream` |  | one submission per forward |
| `npstat` |  | Inkling-2-Mini --np: per slot prompt prefill and state save times |
| `park` |  | Flash-Next prompt cache: every park / evict of a conversation state on stderr |
| `pc_verify` |  | Flash-Next prompt cache: a reused prefix re-read and compared with the cached state |
| `pf_mmq_check` | N | Flash-Next int8 prefill: the first N MMQ GEMMs checked against the reference GEMM |
| `phases` |  | Flash-Next: per decode step, stream and host time of each phase (drafts, trunk, head, accept, MTP catch-up) at each request end |
| `pred_dump` | FILE | Flash-Next: routed and predicted next-layer expert ids per trunk layer call (offline cache simulation) |
| `pf_cache_mb` | N | qwen4 MLX: buffer cache limit in MB while serving, default 512 (A/B) |
| `prefill` |  | progress |
| `prefill_path` | old | Qwen3.5: the previous prefill weight path (A/B) |
| `nc_place_trace` |  | NemoChonk: one stderr line per routed-MoE call with the expert placement (VRAM hit, sync promote, GPU scratch, CPU lane, async promote) for determinism diffs |
| `profile` |  | spec round phases |
| `profile_decode` | 1 | with profile_req: the capture covers that request's decode instead of its prefill |
| `profile_req` | N | cudaProfilerStart at the N-th request's prefill, stop after it (nsys --capture-range=cudaProfilerApi); also times the first LM-head use and logs each request's host times (tqserve: encode, wait, kept prefix; engine: req +) |
| `gputime` |  | Qwen4 MLX: print GPU timeline covered per decode step (QWEN4_GPU); set MLX_MAX_OPS_PER_BUFFER large; not for scored runs |
| `opcount` |  | Qwen4 MLX: print graph primitives per decode step (QWEN4_OPS); disables intermediate async_eval, not for scored runs |
| `q4d_time` |  | Q4MetalDecode: synchronise between bridge phases and print their wall times (Q4D_TIME); not for scored runs |
| `q4d_nax_old` |  | Q4MetalDecode: use the generic runtime-argument k_q4d_nax_col instead of the specialised k_q4d_nax_colf (A/B) |
| `q4d_spec_m` |  | Q4MetalDecode: also specialise kernels on the row count M (default: M stays a runtime argument; no measured gain) |
| `q4d_dup` | MASK | Q4MetalDecode: encode dispatch classes twice with a barrier to time their marginal cost (garbage output, timing only) |
| `q4d_moe_gu1` |  | Q4MetalDecode: MoE gate+up with gate and up in one simdgroup (k_q4d_moe_nax_gu) instead of separate ones (A/B) |
| `q4d_gdn_tg` | N | Q4MetalDecode: GDN step threads per threadgroup (default 512; rows run in 1024 / N passes, same per-row order) |
| `q4_eager_logits` |  | Qwen4 engine plain decode: evaluate the logits inside forward() and then pick in a second submission (old order, A/B) |
| `q4d_moe_fma` | MASK | Q4MetalDecode: routed MoE on the FMA path, MASK 1 gate+up, 2 down, no value both (opt-in, not bitwise: fails the 64-step KL gate; top-k <= 8) |
| `q4d_nobar` |  | Q4MetalDecode probe: no barriers between a primitive's dispatches, to time the barrier stages (garbage output, timing only) |
| `q4d_nople` |  | Q4MetalDecode probe: skip the mid-stack PLE (wrong output, timing only) |
| `q4d_nax_split` | N | Q4MetalDecode: NAX GEMV split-K N (1..16) for the q4d_nax_split_cls classes instead of nax_affine_splits' (opt-in, not bitwise: fails the 64-step KL gate) |
| `q4d_nax_split_cls` | MASK | Q4MetalDecode: q4d_skip class mask the q4d_nax_split override applies to (default 3072: GDN qkvz + attention qkv) |
| `q4d_moe_unfused` |  | Q4MetalDecode: separate top-k and SwiGLU dispatches instead of fusing them into the MoE gate+up / shared down (A/B) |
| `q4d_hc_unfused` |  | Q4MetalDecode: separate HC combine+norm dispatches instead of fusing them into the next 4-bit HC down (A/B) |
| `q4d_chunk` | N | Q4MetalDecode: layers per primitive after the PLE split, each async_eval'd while the next is encoded (default 2, 0 = one primitive) |
| `q4d_skip` | MASK | Q4MetalDecode: drop dispatch classes by bitmask to time them by difference (garbage output, timing only) |
| `q4d_dump` | PREFIX | Q4MetalDecode: first call runs one layer per slice and writes per-layer residuals / FFN input / MoE output to PREFIX.raw.f32 (parity probe) |
| `q4d_steps` | MASK | Q4MetalDecode: raw path serves only decode calls whose bit is set (bit 0 = first call), others use MLX; parity probe |
| `q4_metal_decode` | 0\|1 | Qwen4 MLX: single-encoder Metal decode path on M5 (default on; set q4_metal_decode:0 to force MLX path) |
| `q4_kv_int8` |  | Qwen4 MLX: packed 272-byte/row INT8 KV cache (256 int8 + 8 per-32-dim half scales) for decode and QSA prefill |
| `qsa_check` |  | QSA indexer: the top-k selection compared with a full sort |
| `qsa_mass` | N | 27B QSA: for N sparse verify blocks, eagerly, the share of row 0's dense attention on its selected keys per layer |
| `qsa_tc_check` |  | QSA indexer: tensor-core top-k sets vs the fp32 scores, counts on stderr |
| `replay_feats` | DIR | DSpark: replay a dump_feats directory instead of the live rows |
| `reqlog` |  | tqserve: one line per request (prefill and decode tok/s, draft acceptance) |
| `resdump` | FILE | Flash-Next: each prompt chunk writes the last position's wide residual after the embedding and every trunk layer to FILE, and the first token's logits to FILE.logits, for computing --ablate directions; docs/reference/options.md |
| `retr_share` |  | Metal DFlash2: retrieval shares the first layer's gathered keys (A/B) |
| `retr_split` |  | Metal DFlash2: host time of the retrieval parts of one draft, no sync |
| `reuse` |  | Inkling-2-Mini serving: each request's conversation-reuse path and reused prompt tokens on stderr |
| `rot_ba` |  | Qwen3.5: rotated-basis b/a projection inputs through BF16 (A/B) |
| `rot_router` |  | Qwen3.5: router input from the rotated basis (A/B) |
| `qsaunion` |  | Mac Qwen4 QSA prefill: blocks covered by the union of a row tile's selections (tiles of 16 / 32 / 64 rows) |
| `qsa_pf_f16sc` |  | Mac Qwen4 QSA prefill: F16 scores (halves scores buffer, eliminates group concatenates at 32K/64K) |
| `qsa_pf_time` |  | Mac Qwen4 QSA prefill: per-stage timing (scores, select, union8, attend_coop8) printed on stderr per chunk |
| `qsa_pf_dump` | PREFIX | Mac Qwen4 QSA prefill (with qsa_pf_time): first 48 selection bitmaps at need >= 8192 to PREFIX_i.bin ({start, m, nb, W, need} int32, then [m, W] uint32) |
| `qsa_pf_sc_rg` | N | Mac Qwen4 QSA prefill: 8-row groups per threadgroup in the NAX indexer scores kernel (default 8, halved for 16-row products; 1 with qsa_pf_sc_g8 = the old tiling) |
| `qsa_pf_sc_g8` |  | Mac Qwen4 QSA prefill: NAX indexer scores in 8-row products (32 x 64 x 128, old) instead of 16-row (64 x 64 x 128) |
| `qsa_pf_exact_from` | N | Mac Qwen4 QSA prefill under --exact on: sparse from need > N keys (default 16384, dense causal SDPA at or below); changes outputs, A/B only |
| `qsa_pf_coop8` |  | Mac Qwen4 QSA prefill: old 8-row coop8 (need > 16384) and 16-row tile attention instead of the default 2-row tiles (union of 2 rows' picks) |
| `qsaref` |  | Mac Qwen4 QSA prefill: run the MLX-op reference (selection-exact masked SDPA) instead of the device kernels |
| `route` |  | tqserve router: each routing decision (box, reuse, fetch) on stderr |
| `route_dump` | FILE | Flash-Next: routed expert ids per trunk layer call, {int32 layer, n; ids} records |
| `sample_chain` |  | sampled requests draft one chain instead of the token tree |
| `sample_stats` |  | exact sampling: re-score rounds per sampled column, cumulative, at each reply end |
| `seqmem` |  | Flash-Next: each per-sequence K/V buffer request on stderr |
| `side_delay` | MS | Qwen4 decode: hold the side stream back MS milliseconds at its start and after its mark; the text must stay the same (finds missing waits) |
| `situ_check` |  | Vulkan Inkling: GPU expert activations compared bitwise with the CPU (mismatch count on stderr) |
| `split` |  | Flash-Next --split layer: every collective in order (where two ranks' sequences part) |
| `splittime` |  | Flash-Next split prefill: per-part times for blocks of 256+ rows |
| `stagemap` |  | MiniMax verify-step stage map |
| `stageprof` |  | eager verify, per-stage time |
| `state_fetch_stall` | MS | tqserve --state-peer: delay each state fetch by MS (tests the re-prefill fallback) |
| `steps` |  | decode step timings |
| `steptrace` |  | Flash-Next / Inkling: one line per decode step (slots, drafts, accepted tokens) to find where np N differs from np 1 |
| `stream_group` | N | a draft-ahead verify submits every N layers, default 4 |
| `tf_dump` | FILE | teacher-forced argmax per prompt position |
| `tq_gemm` | off | TQ3 / TQ4 weights: no batched GEMM path (A/B) |
| `tree_chain` |  | tree verify as a chain |
| `tree_children` | N | Metal token tree: children per node |
| `tree_edge` | X | Metal token tree: edge probability floor |
| `tree_rows` | N | token-tree verify rows, 16 or 32 |
| `tree_tau` | X | Metal token tree: expansion threshold |
| `tune` |  | load-time tuner picks |
| `wired_mib` | N | Metal: the wired-memory limit in MiB instead of the device's recommended working set |
| `x3sq` |  | X3 weights: the int8-activation sq GEMV at n == 1 (faster, not row-invariant; A/B) |
| `x3v` |  | X3 weights: the x3v GEMV path (A/B) |

## Removed in 1.5.0 (no effect; use the replacement)

| Flag | Use instead |
|---|---|
| `TQLLM_MLX_ANE_FFN` | none: the Neural Engine prefill split is the default (no Core ML models needed) |
| `TQLLM_MLX_ANE_WAVE` | none: the Neural Engine prefill split is the default |

## Removed in 1.4.0 (no effect; use the replacement)

| Flag | Use instead |
|---|---|
| `TQFN_ALLOW_NP_ABOVE_8` | none: fixed at its measured default |
| `TQFN_ARENA_LOG` | TQLLM_DEBUG=arena |
| `TQFN_AUTO_KEEP_MB` | none: fixed at its measured default |
| `TQFN_BF16_ACT` | none: fixed at its measured default |
| `TQFN_CPU_CHECK` | TQLLM_DEBUG=cpu_check |
| `TQFN_CPU_GGUF_ROWS` | none: fixed at its measured default |
| `TQFN_CPU_MISS_MAX` | none: fixed at its measured default |
| `TQFN_CPU_OWNED` | removed: the CPU-owned eighth is a fixed rule (decode_rules.hpp cpu_owned), kept out of the GPU banks |
| `TQFN_CPU_OWNED_COLD` | removed (profile-owned cold experts lost on the 3090) |
| `TQFN_CPU_OWNED_PROFILE` | removed with TQFN_CPU_OWNED_COLD |
| `TQFN_CPU_REFILL` | none: fixed at its measured default |
| `TQFN_CPU_SPIN_MS` | none: fixed at its measured default |
| `TQFN_DRAFT_TAU` | none: the engine sets the draft stop at load |
| `TQFN_DUMP_GDN` | TQLLM_DEBUG=dump_gdn:FILE |
| `TQFN_EXACT_F32` | none: fixed at its measured default |
| `TQFN_EXPERT_GEMM_MIN` | none: fixed at its measured default |
| `TQFN_EXPERT_PROFILE` | TQLLM_DEBUG=expert_profile:FILE |
| `TQFN_F32_ROUTER` | none: fixed at its measured default |
| `TQFN_GDN_CHUNK_MIN` | none: fixed at its measured default |
| `TQFN_GDN_SEQ_FAST` | none: fixed at its measured default |
| `TQFN_GDN_VPW` | fixed behaviour (8 value columns per warp, bit-identical) |
| `TQFN_GDN_WY` | none: fixed at its measured default |
| `TQFN_GEMV_TILE` | none: fixed at its measured default |
| `TQFN_KEEP_MAP` | TQLLM_DEBUG=keep_map:FILE |
| `TQFN_LAYER_MAJOR` | none: fixed at its default |
| `TQFN_LAYER_MAJOR_MIN` | none: fixed at its measured default |
| `TQFN_MTP_CATCHUP` | none: fixed at its measured default |
| `TQFN_MTP_LAYER_MAJOR` | none: fixed at its measured default |
| `TQFN_NO_LAYER_RESET` | none: fixed at its measured default |
| `TQFN_NO_PREFETCH` | none: fixed at its measured default |
| `TQFN_OLD_Q2_DOT` | fixed behaviour (warp-per-row GSQ Q2_0 dot) |
| `TQFN_PF_CHUNK_KB` | fixed behaviour (one DMA per prefetched expert; chunking lost on the 3090) |
| `TQFN_PF_EVENTS` | fixed behaviour (bank-wide prefetch wait; per-slot events were neutral and could find no slot, F33) |
| `TQFN_PF_K` | none: fixed at its measured default |
| `TQFN_PF_KEEP` | none: fixed at its measured default |
| `TQFN_PF_MMQ_CHECK` | TQLLM_DEBUG=pf_mmq_check:N |
| `TQFN_PREDICT_N` | none: the engine sets the prediction depth at load |
| `TQFN_PRED_DUMP` | TQLLM_DEBUG=pred_dump:FILE |
| `TQFN_PREFILL_INT8_FMT` | none: fixed at its default |
| `TQFN_PREFILL_LOG` | TQLLM_DEBUG=fn_prefill_log |
| `TQFN_PROFILE_DECODE` | TQLLM_DEBUG=profile_decode |
| `TQFN_PROFILE_REQ` | TQLLM_DEBUG=profile_req:N |
| `TQFN_Q2_DOT_GROUPED` | none: fixed at its default |
| `TQFN_QSA` | none: fixed at its default |
| `TQFN_QSA_CHECK` | TQLLM_DEBUG=qsa_check |
| `TQFN_QSA_SPLIT` | none: fixed at its default |
| `TQFN_ROUND32` | none: fixed at its measured default |
| `TQFN_ROUTER_GEMM` | fixed behaviour (tiled router GEMV; the GEMM flipped near-tie routing) |
| `TQFN_ROUTE_DUMP` | TQLLM_DEBUG=route_dump:FILE |
| `TQFN_TQ_AHEAD` | TQueue prefetch queue lives on branch tqllm/tqueue (not in the release) |
| `TQFN_VERIFY_WAVES` | none: fixed at its measured default |
| `TQFN_WAVE_GEMM_AVG` | none: fixed at its measured default |
| `TQLLM_ATTN_NBUF` | fixed behaviour (settled A/B switch removed) |
| `TQLLM_BATCH_COLS` | automatic (per GPU) |
| `TQLLM_COMPOSITE` | fixed behaviour (settled A/B switch removed) |
| `TQLLM_CONV_SERIAL` | fixed behaviour (settled A/B switch removed) |
| `TQLLM_DEFER` | automatic (per GPU) |
| `TQLLM_DFLASH_BF16` | fixed behaviour (settled A/B switch removed) |
| `TQLLM_DFLASH_I8H` | fixed behaviour (settled A/B switch removed) |
| `TQLLM_DFLASH_NOGRAPH` | fixed behaviour (settled A/B switch removed) |
| `TQLLM_DFLASH_TQ3` | fixed behaviour (settled A/B switch removed) |
| `TQLLM_DRAFT_HEAD8` | fixed behaviour (settled A/B switch removed) |
| `TQLLM_DSUB_COPY` | fixed behaviour (settled A/B switch removed) |
| `TQLLM_EMBED_HOST` | automatic (tqserve memory fit) |
| `TQLLM_FORCE_BATCH` | fixed behaviour (settled A/B switch removed) |
| `TQLLM_GEMM_F32` | fixed behaviour (settled A/B switch removed) |
| `TQLLM_GEMM_F32ACC` | fixed behaviour (settled A/B switch removed) |
| `TQLLM_GEMM_PAD` | fixed behaviour (settled A/B switch removed) |
| `TQLLM_GEMM_ROWS` | automatic (tqserve memory fit) |
| `TQLLM_GEN_ATTN_OLD` | fixed behaviour (settled A/B switch removed) |
| `TQLLM_GLM_DUMP` | TQLLM_DEBUG=glm_dump |
| `TQLLM_GLM_EXPERT_PF` | none: fixed at its measured default |
| `TQLLM_GLM_NO_GRAPH` | TQLLM_DEBUG=glm_no_graph |
| `TQLLM_HEAD8` | tqkld requests full-vocabulary logits itself |
| `TQLLM_HEAD_HOST` | automatic (tqserve memory fit) |
| `TQLLM_HEAD_PER_SEG` | fixed behaviour (settled A/B switch removed) |
| `TQLLM_HOST_CHAIN` | fixed behaviour (settled A/B switch removed) |
| `TQLLM_HW_MT` | removed (fixed launch policy) |
| `TQLLM_IQ4_OLD` | removed (IQ4_XS loads as IQ4N) |
| `TQLLM_LOOKUP_N` | removed (--lookup matches 6 tokens) |
| `TQLLM_MINIMAX_DUMP` | TQLLM_DEBUG=minimax_dump:FILE |
| `TQLLM_MINIMAX_ROUTES` | TQLLM_DEBUG=minimax_routes:FILE |
| `TQLLM_MIX_COPY` | fixed behaviour (settled A/B switch removed) |
| `TQLLM_MLX_ABLATE` | none: Metal release default built in |
| `TQLLM_MLX_ABLATE_BLOCKS` | none: Metal release default built in |
| `TQLLM_MLX_ABLATE_SMALL` | none: Metal release default built in |
| `TQLLM_MLX_AFFINE_FFN` | none: Metal release default built in |
| `TQLLM_MLX_AFFINE_GU` | none: Metal release default built in |
| `TQLLM_MLX_AFFINE_HALF` | none: Metal release default built in |
| `TQLLM_MLX_AFFINE_MIXER` | none: Metal release default built in |
| `TQLLM_MLX_AFFINE_PAD` | none: Metal release default built in |
| `TQLLM_MLX_AFFINE_TQ4` | none: Metal release default built in |
| `TQLLM_MLX_AFFINE_TQ4_FP32` | none: Metal release default built in |
| `TQLLM_MLX_ANE_CHECK` | none: Metal release default built in |
| `TQLLM_MLX_ANE_FULL_DEQUANT` | none: Metal release default built in |
| `TQLLM_MLX_ANE_NOISE` | none: Metal release default built in |
| `TQLLM_MLX_ANE_SERIAL` | none: the Core ML Neural Engine path was removed in 1.5.0 (the Neural Engine prefill split is the default) |
| `TQLLM_MLX_ANE_SKIP_PREDICT` | none: Metal release default built in |
| `TQLLM_MLX_ANE_TIMING` | none: the Core ML Neural Engine path was removed in 1.5.0 (the Neural Engine prefill split is the default) |
| `TQLLM_MLX_ATTENTION_KV_VIEWS` | none: Metal release default built in |
| `TQLLM_MLX_ATTN_DECODE_ROWS` | none: Metal release default built in |
| `TQLLM_MLX_ATTN_DECODE_SDPA` | none: always on (fused SDPA decode attention) |
| `TQLLM_MLX_ATTN_DECODE_V2` | none: Metal release default built in |
| `TQLLM_MLX_ATTN_DECODE_V3` | none: Metal release default built in |
| `TQLLM_MLX_ATTN_PREFILL_BF16` | none: Metal release default built in |
| `TQLLM_MLX_ATTN_Q_CHUNK` | none: Metal release default built in |
| `TQLLM_MLX_ATTN_V3_PB` | none: Metal release default built in |
| `TQLLM_MLX_BATCH_DECODE_DENSE` | none: Metal release default built in |
| `TQLLM_MLX_CAPTURE_VERIFY` | none: Metal release default built in |
| `TQLLM_MLX_COMPACT_GDN_TAPE` | none: Metal release default built in |
| `TQLLM_MLX_COMPILED_GDN` | none: Metal release default built in |
| `TQLLM_MLX_COUNT_NODES` | TQLLM_DEBUG=count_nodes |
| `TQLLM_MLX_DECODED_FFN` | none: Metal release default built in |
| `TQLLM_MLX_DEVICE_SELECTOR` | none: Metal release default built in |
| `TQLLM_MLX_DFLASH_BLOCK` | none: the drafter GGUF's block size (DFlash2 block_rows) |
| `TQLLM_MLX_DFLASH_CHAIN` | none: Metal release default built in |
| `TQLLM_MLX_DFLASH_PIPELINE` | none: Metal release default built in |
| `TQLLM_MLX_DFLASH_PIPELINE_SYNC_BUILD` | none: Metal release default built in |
| `TQLLM_MLX_DFLASH_RANKSTATS` | TQLLM_DEBUG=dflash_rankstats |
| `TQLLM_MLX_DFLASH_SHARDED_TOP16` | none: Metal release default built in |
| `TQLLM_MLX_DFLASH_SPEC_ONLY` | TQLLM_DEBUG=dflash_spec_only |
| `TQLLM_MLX_DFLASH_WARM_TOKENS` | TQLLM_DEBUG=dflash_warm_tokens:N |
| `TQLLM_MLX_DRAFT_ABLATE` | none: Metal release default built in |
| `TQLLM_MLX_DRAFT_BUILD_PROFILE` | none: Metal release default built in |
| `TQLLM_MLX_DRAFT_HEAD4` | none: Metal release default built in |
| `TQLLM_MLX_DRAFT_HEAD_UNPAD` | none: Metal release default built in |
| `TQLLM_MLX_DROP_TILED_ORIGINALS` | none: Metal release default built in |
| `TQLLM_MLX_DUMP_FFN` | none: the Core ML Neural Engine path was removed in 1.5.0 (the Neural Engine prefill split is the default) |
| `TQLLM_MLX_DUMP_FFN_SLICE` | none: the Core ML Neural Engine path was removed in 1.5.0 (the Neural Engine prefill split is the default) |
| `TQLLM_MLX_DUMP_KV` | none: Metal release default built in |
| `TQLLM_MLX_EAGER_ACCEPT` | none: Metal release default built in |
| `TQLLM_MLX_EAGER_COMMIT` | none: Metal release default built in |
| `TQLLM_MLX_FFN_GEMM` | none: Metal release default built in |
| `TQLLM_MLX_FUSED_ATTENTION_ROWS` | none: Metal release default built in |
| `TQLLM_MLX_FUSE_EPILOGUE` | none: Metal release default built in |
| `TQLLM_MLX_FUSE_EW` | none: Metal release default built in |
| `TQLLM_MLX_FUSE_SWIGLU_ROTATION` | none: Metal release default built in |
| `TQLLM_MLX_GDN_CHUNKED` | none: Metal release default built in |
| `TQLLM_MLX_GDN_FUSE` | none: Metal release default built in |
| `TQLLM_MLX_GDN_FUSE_PREFILL` | none: Metal release default built in |
| `TQLLM_MLX_GDN_SCAN` | none: Metal release default built in |
| `TQLLM_MLX_GDN_SCAN8` | none: Metal release default built in |
| `TQLLM_MLX_GDN_STEP` | none: Metal release default built in |
| `TQLLM_MLX_HEAD_FRAG` | none: Metal release default built in |
| `TQLLM_MLX_INT8_N` | none: Metal release default built in |
| `TQLLM_MLX_INT8_SIMDS` | none: Metal release default built in |
| `TQLLM_MLX_INT8_TILE` | none: Metal release default built in |
| `TQLLM_MLX_KV_F32` | none: Metal release default built in |
| `TQLLM_MLX_LAZY_INJECT` | none: Metal release default built in |
| `TQLLM_MLX_LAZY_VERIFY_COMMIT` | none: Metal release default built in |
| `TQLLM_MLX_MATMUL_COLS` | none: Metal release default built in |
| `TQLLM_MLX_MATMUL_SIMDS` | none: Metal release default built in |
| `TQLLM_MLX_MMA8` | none: Metal release default built in |
| `TQLLM_MLX_MMA8_DRAFT` | none: Metal release default built in |
| `TQLLM_MLX_MMA8_UNTILED_ONLY` | none: Metal release default built in |
| `TQLLM_MLX_NATIVE_GDN` | none: Metal release default built in |
| `TQLLM_MLX_NATIVE_GDN_PREP` | none: Metal release default built in |
| `TQLLM_MLX_NAX_DRAFT_HEAD4` | none: Metal release default built in |
| `TQLLM_MLX_NAX_DRAFT_SHORTLIST` | none: removed (experiment, off) |
| `TQLLM_MLX_NAX_FUSE` | none: Metal release default built in |
| `TQLLM_MLX_NAX_MAX_SPLIT` | none: Metal release default built in |
| `TQLLM_MLX_NAX_MR64` | none: Metal release default built in |
| `TQLLM_MLX_NAX_NO_INPUT_CACHE` | none: Metal release default built in |
| `TQLLM_MLX_NAX_PREFILL_GEMM` | none: Metal release default built in |
| `TQLLM_MLX_NAX_Q6_HEAD` | none: Metal release default built in |
| `TQLLM_MLX_NAX_ROW_CHECK` | none: Metal release default built in |
| `TQLLM_MLX_NAX_SPLIT_TARGET` | none: Metal release default built in |
| `TQLLM_MLX_NAX_TQ4` | none: Metal release default built in |
| `TQLLM_MLX_PAIRED_GATE_UP` | none: Metal release default built in |
| `TQLLM_MLX_PAIRED_SWIGLU_ROTATION` | none: Metal release default built in |
| `TQLLM_MLX_PREFILL_GEMM` | none: Metal release default built in |
| `TQLLM_MLX_PREFILL_INT8` | none: removed (opt-in experiment; its quality loss closed it) |
| `TQLLM_MLX_PREFILL_INT8_MASK` | none: Metal release default built in |
| `TQLLM_MLX_Q6_AFFINE` | none: Metal release default built in |
| `TQLLM_MLX_REUSE_ROTATION` | none: Metal release default built in |
| `TQLLM_MLX_SERIAL_VERIFY_ATTENTION` | none: Metal release default built in |
| `TQLLM_MLX_SERIAL_VERIFY_DENSE` | none: Metal release default built in |
| `TQLLM_MLX_SPLIT_COMMIT_TIMING` | none: Metal release default built in |
| `TQLLM_MLX_STAGED_BKM` | none: Metal release default built in |
| `TQLLM_MLX_STAGED_KS` | none: Metal release default built in |
| `TQLLM_MLX_STAGED_MT` | none: Metal release default built in |
| `TQLLM_MLX_STAGED_PERSG` | none: Metal release default built in |
| `TQLLM_MLX_STAGED_SIMDS` | none: Metal release default built in |
| `TQLLM_MLX_TARGET_HEAD_HOST` | none: Metal release default built in |
| `TQLLM_MLX_TARGET_HEAD_IDS` | none: Metal release default built in |
| `TQLLM_MLX_TARGET_HEAD_SHORTLIST` | none: Metal release default built in |
| `TQLLM_MLX_TENSOR_K` | none: Metal release default built in |
| `TQLLM_MLX_TENSOR_M` | none: Metal release default built in |
| `TQLLM_MLX_TENSOR_MEMORY` | none: Metal release default built in |
| `TQLLM_MLX_TENSOR_N` | none: Metal release default built in |
| `TQLLM_MLX_TENSOR_SIMDS` | none: Metal release default built in |
| `TQLLM_MLX_TENSOR_SPLIT` | none: Metal release default built in |
| `TQLLM_MLX_TENSOR_TRANSPOSE` | none: Metal release default built in |
| `TQLLM_MLX_TENSOR_WIDE` | none: Metal release default built in |
| `TQLLM_MLX_TILED_DFLASH_FP32` | none: Metal release default built in |
| `TQLLM_MLX_TILED_MIXER_FP16` | none: Metal release default built in |
| `TQLLM_MLX_TILED_MIXER_FP32` | none: Metal release default built in |
| `TQLLM_MLX_TILED_TQ3_FP16` | none: Metal release default built in |
| `TQLLM_MLX_TILED_TQ3_FP32` | none: Metal release default built in |
| `TQLLM_MLX_TILED_TQ4_FP16` | none: Metal release default built in |
| `TQLLM_MLX_TILED_TQ4_FP32` | none: Metal release default built in |
| `TQLLM_MLX_TQ3_STREAM` | none: Metal release default built in |
| `TQLLM_MLX_TQ3_SUBGROUP` | none: Metal release default built in |
| `TQLLM_MLX_TQ4_ROTATE_UNFUSED` | none: Metal release default built in |
| `TQLLM_MLX_WIRED_MIB` | TQLLM_DEBUG=wired_mib:N |
| `TQLLM_MOE_DEV` | nothing: qwen35moe (MoE) models load by default |
| `TQLLM_MOE_FUSE_SHARED` | none: fixed at its measured default |
| `TQLLM_MOE_PROFILE` | TQLLM_DEBUG=moe_profile:FILE |
| `TQLLM_MOE_STAGE` | none: fixed at its measured default |
| `TQLLM_MQ_SPLIT` | automatic |
| `TQLLM_NO_BLKMERGE` | fixed behaviour (settled A/B switch removed) |
| `TQLLM_NO_BTREE` | fixed behaviour (settled A/B switch removed) |
| `TQLLM_NO_RMSROPE` | fixed behaviour (settled A/B switch removed) |
| `TQLLM_NO_SIDE` | fixed behaviour (settled A/B switch removed) |
| `TQLLM_PF_GU_BF16` | fixed behaviour (settled A/B switch removed) |
| `TQLLM_PF_MIX_COPY` | fixed behaviour (settled A/B switch removed) |
| `TQLLM_PREFILL_ATTN_GROUPED` | fixed behaviour (settled A/B switch removed) |
| `TQLLM_PREFILL_ATTN_OLD` | fixed behaviour (settled A/B switch removed) |
| `TQLLM_PREFILL_CHUNK` | automatic (-ub sets the prefill buffer) |
| `TQLLM_Q4K_U4H` | fixed behaviour (settled A/B switch removed) |
| `TQLLM_REPEAT_EXIT` | removed |
| `TQLLM_SERIAL_DRAFT` | fixed behaviour (settled A/B switch removed) |
| `TQLLM_SERIAL_SEGS` | fixed behaviour (settled A/B switch removed) |
| `TQLLM_TQ3_HW` | removed (fixed launch policy) |
| `TQLLM_TQ3_MT` | removed (fixed launch policy) |
| `TQLLM_TQ3_MT_KMIN` | removed (fixed launch policy: k >= 12288) |
| `TQLLM_TQ3_P` | removed (fixed launch policy) |
| `TQLLM_TQ3_TUNE` | removed (the load-time tuner always runs) |
| `TQLLM_TQ4_TUNE` | removed (no in-model gain) |
| `TQLLM_TQ4_VARIANT` | removed (variant 0) |
| `TQLLM_TREE_TEMP` | removed (1.0) |
| `TQLLM_U4H` | removed |
