# Server options and numerical limits

[Documentation](../README.md) / [Project home](../../README.md)

## Options

`tqserve --help` (`-h`) prints the same list. In Docker, the variables below set the common ones and any other option goes
after the image name (`docker run ... ghcr.io/turbo-tan/tqllm:<tag> --prefill-int8 on`).

Docker variables: `MODEL_FILE`, `TOKENIZER_FILE`, `DRAFT_MODEL_FILE`, `DRAFT_VOCAB_FILE`, `KV_FORMAT`, `CONTEXT`
(16384), `PARALLEL` (1), `MAX_TOKENS` (1024), `REASONING` (off).

### Model and serving

| Option | Default | What it does |
|---|---|---|
| `--model FILE` / `--model-dir DIR` | | the GGUF (or a safetensors directory) to serve; Inkling-2-Mini also from llama.cpp `inkling2_loop` GGUFs ([inkling2.md](../models/inkling2.md)) |
| `--tokenizer FILE` | the GGUF itself | only for safetensors or a deliberate override |
| `--host IPv4`, `--port N` | 127.0.0.1, 8086 | where the API listens |
| `--context N` | 2048 | context per server, split evenly across `--np` slots; the memory fit may lower it |
| `--max-tokens N` | 32768 | default output cap per request (also the cap for requests that ask for more, logged when it lowers one; thinking counts against it) |
| `--np N` | 1 | requests served at once (batched verify); `GET`/`POST /admin/slots` reads or changes the live limit |
| `--drafter auto\|dflash2\|mtp` | auto | Qwen4-35B-A3B, one user: `auto` loads the default DFlash2 drafter and picks the sampled policy after GPU sizing (full-resident Ampere+ single-slot text servers drop MTP and use coupled DFlash2 for greedy and sampled requests; partial-resident, Volta, `--mmproj`, `--self-spec`, or `TQFN_KEEP_MTP_WITH_DFLASH=1` servers keep MTP for sampled requests); `dflash2` = DFlash2 only; `mtp` = MTP head only |
| `--no-auto-draft` | off | do not attach the default drafter: a Qwen4-35B-A3B GGUF served with `--np 1` and no `-md` / `--mtp` drafts with DFlash2 (`drafters/Qwen4-35B-A3B-DFlash2-Q8_0.gguf` next to the model, else `~/.cache/tqllm`, else downloaded once from YTan2000/Qwen4.0-35B-A3B-TQ, sha256-checked) |
| `--peer URL` | none | repeatable (with `--np 1` the slot scheduler runs for one slot): other tqserve boxes serving the same model; each chat request goes to the box expected to answer first (free slots, cached prompt prefix, measured rates; `POST /admin/route`), so N boxes serve as one endpoint |
| `--state-listen HOST:PORT` | off | needs `--np` > 1, `--prompt-cache on` and `--api-key` or `--api-key-file` (the same key on every box; a request without it gets 401, the server does not start without one): an internal listener on the box-to-box link address (never the API port) that lends this box's kept conversation states to its peers (`POST /v1/state/fetch`, `/v1/state/ack`); with it the `--peer` router balances follow-up turns by load and the box that takes one fetches the conversation's state instead of prefilling it again, when the transfer prices below the prefill (logged with the numbers) |
| `--state-peer HOST:PORT` | none | repeatable: the other boxes' `--state-listen` addresses; a box fetches states only from these, with its own `--api-key` |
| `--name NAME`, `--system TEXT` | | model name in the API; a default system prompt |
| `--api-key KEY` / `--api-key-file FILE` | | require a bearer key |
| `--mmproj FILE [--image-min-tokens N] [--image-max-tokens N] [--vision-cache-mb N\|auto]` | 8, 4096, auto | vision projector for image input and host-RAM LRU embedding cache (auto: up to 5% of post-load spare host RAM above the host reserve, max 512 MiB; 0 off) |
| `--repeat-limit N` | 256 | end a request after N identical tokens in a row (0 off) |
| `--idle-exit-seconds N` | 0 (off) | shut down cleanly after N seconds with no active request (for on-demand or systemd-activated servers) |

### More engine options

Long forms of short options: `-ctk` / `--cache-type-k`, `-ctv` / `--cache-type-v`, `-md` / `--model-draft`,
`-ub` / `--ubatch-size`, `-ncmoe` / `--n-cpu-moe`, `-fit` / `--fit`, `-fitt` / `--fit-target`, `-fitc` / `--fit-ctx`,
`-fitl` / `--fit-lossy`, `--temperature` / `--temp`.

| Option | Default | What it does |
|---|---|---|
| `--temperature T` `--top-p P` `--top-k K` `--presence-penalty X` | greedy, no penalty | sampling defaults for requests that set none |
| `--repeat-penalty R` `--frequency-penalty F` | 1 (off), 0 | sampling defaults for requests that set none: LM Studio / llama.cpp `repeat_penalty` (a positive logit / R, a negative one x R) and logit - F x count, on the last 64 output tokens; requests may set `repeat_penalty` (or `repetition_penalty`) and `frequency_penalty`. Sampling only (temperature > 0); 27B engine |
| `--monitor-port N` | the API port | serve the read-only dashboard on its own port |
| `-fit on\|off` | on | fit the model, KV and buffers into GPU memory at load |
| `-fitt MiB` | 768 (256 under WSL) | GPU memory to leave free after loading |
| `--vram-budget MiB` | device capacity | GPU memory this process may use, per card, for model, KV, scratch and expert slots; every CUDA engine plans inside it |
| `-fitc N` | 4096 | smallest context per slot the fit may choose |
| `-fitl on\|off` | on | on: the fit may pick KV codec / context / prefill buffers and announces them; off: refuse to start instead |
| `-ub N` | engine default | prefill micro-batch rows |
| `-ncmoe N` | 0 | keep the MoE experts of the first N layers in host memory |
| `--moe-host-mb M\|auto` `--moe-profile FILE` | auto | keep the least-routed MoE experts (by FILE's routing counts) in host memory, M MiB of them; auto: what the file needs beyond the free device memory (none when the model fits), 0: off |
| `--moe-cache-mb C\|auto` | auto | VRAM cache of recently used host experts |
| `--hot-map FILE` | none | MiniMax: routing counts; the busiest experts are preloaded, the rest stay on disk |
| `--plugin PATH` | none | load a weight-format plugin (repeatable, CUDA builds): new GGUF types or kernel patches; each must pass the format contract at load ([plugins](../guides/plugins.md)) |
| `--tp-rank R [--tp-world N] --tp-peer IP [--tp-port P]` | single box; 2 ranks; port 29600 | one process per GPU: this process's rank, the number of ranks (2 when only `--tp-rank` is given), rank 0's address (every other rank connects to it). MiniMax: two linked boxes (rank 1 runs `glm-gpu MODEL --tokens 1 --tp-rank 1 ...`) |
| `--split layer [--split-at A,B,...]` | off; layers by each GPU's free memory | one model over N GPUs (one PC or several boxes), one `tqserve` per GPU (`--tp-rank 0` serves, the others `--tp-rank R --tp-world N --tp-peer ADDR` follow); same output as one GPU; `--split-at` gives the first layer of rank 1, 2, ... by hand. Dense Qwen3.5 / 3.6 / 3.8 GGUFs and Flash-Next; see docs/guides/multi-gpu.md. Flash-Next, one sequence: without `--prefill-chunk` the prompt chunk is sized for the ranks' pipeline (about sqrt(tokens / 2000) chunks, 4K to 16K rows), and expert banks lent to the prefill refill in the background during decode |
| `--split experts` | off | Flash-Next (`.tqfn`, every expert resident) over two linked boxes: `--tp-rank 0` and `--tp-rank 1 --tp-peer ADDR` both serve users (e.g. behind `--peer`); while rank 1 has no request of its own it computes the experts e % 2 == 1 of rank 0's decode steps (NCCL; build with `-DTQLLM_NCCL_DIR`). Same output as one box |
| `--yarn-orig-ctx N` `--yarn-ext-factor F` `--yarn-attn-factor F` `--yarn-beta-fast F` `--yarn-beta-slow F` | model metadata | YaRN context extension, llama.cpp meanings (with `--rope-scaling yarn`) |
| Flash-Next prefill: `--prefill-chunk N` `--prefill-sub N` `--prefill-stage N` | 16384, 2048, 192 | rows per prefill chunk, per sub-batch, and per expert stage |
| Flash-Next: `--prefill-reserve-mb N` `--prefill-arena-mb N` `--dense-cache-mb N` | 1000, 3800, 600 | GPU memory kept free during prefill, the prefill arena, the dense-weight cache |
| Flash-Next: `--prefill-borrow auto\|all\|N` | auto | expert banks the prefill may borrow (all, or N of them) for its arena |
| Flash-Next: `--ablate FILE` | off | directional ablation: per block, project the TQAB file's unit directions out of the residual computation at run time ([below](#directional-ablation-flash-next)); with `--split layer` every rank takes the same file |
| Looped models: `--loop-adapter FILE` | off | load a recurrent-core loop adapter (`.safetensors` + `.json` sidecar) for `qwen4exp` |
| `--loop-passes N` | adapter JSON | override recurrent core pass count `T >= 1` (`1` = stock trunk) |
| `--loop-cd-omega F` | adapter JSON | override think-gated `LoopCD-Hidden` extrapolation weight (`0` = off) |
| `--self-spec` | off | enable looped self-speculation (1-loop draft + context copy router verified in one batched `T`-loop pass) |
| `--self-draft-adapter FILE` | none | optional 1-loop LoRA draft adapter for `--self-spec` (`Inkling-2-Mini`; implies `--self-spec`) |

Environment variables (`TQLLM_*`, `TQFN_*`) are listed with their defaults and status in [FLAGS.md](../FLAGS.md).

### Exact and speed (`--exact on|off|strict`)

`--exact on` (default) runs every step at the reference precision: FP16 / BF16 activations and KV (FITQ files use int8
activations by format design), no int8 / FP8 prefill GEMMs,
no CPU-served experts. Greedy output is then the same from build to build. `--exact strict` enforces the same reference
precision as `--exact on`, but refuses instead of warning whenever an engine has no exact path, a conflicting
approximate option or environment variable is passed, or the memory fit would force a lossy KV codec, prefill split or
shorter context (on Metal, where KV format is planned per request, a memory-forced non-BF16 KV is refused per request
rather than at load; on Flash-Next / Qwen4 SM12x, default-on MXFP8 prefill/head GEMMs are turned off automatically). `--exact off` lets each engine use its
measured approximations (the middle column below): faster, with a small, measured change in the output. Published speed
numbers say which one they ran. With the prompt cache (on by default for Flash-Next where memory fits) a chat prompt's
prefill is split at every message start from position 1024 (turn chunks), on a cold read too, so a long multi-message
prompt's reply can differ in the last digits from the same prompt with `--prompt-cache off`; with the cache on, a resumed
turn gives the same text as a cold read of the same prompt. Chats whose last message starts before position 1024 read
exactly as with the cache off. `--prompt-cache off` reads every prompt afresh.

DeepSeek-V4.1 reuses a prompt prefix by default with `--exact off`. `--prompt-cache on` enables reuse under
`--exact on` as well; `--prompt-cache off` always disables it. With `--split layer`, all ranks need the same
effective prompt cache setting.

Flash-Next with `--exact off` gives the same text for the same request on every run (1.9.0). It prefills with fp16
accumulation and skips each token's weakest routed experts from a fixed rank: rank 10 with `--split layer` (KLD vs exact
0.025, GSM8K-200 0.985 vs 0.980), rank 8 on one card, where skipping also saves expert copies (KLD 0.066; the rule
before 1.9.0 skipped only experts not on the card, KLD 0.022, but its text then depended on what the card held).

`--expert-kernels auto|tensor|warp` (Inkling-2-Mini on CUDA, default auto) picks the routed-expert kernels. The two
families round differently, so they give different greedy text; auto picks by a fixed rule (tensor cores when the format
has them and at least 104 of every layer's 128 experts fit on the card, else the warp kernels, which are faster when most
experts stream over the bus), never by a timing, so the same launch gives the same text on every start. `/health`
("kernels") and the startup log say what ran. Set it to compare the two on one build.

`--dense-bits 8|4` (with `--exact off`, default 8) picks the precision of the dense projections and the LM head where an
engine quantizes them (Inkling-2-Mini on Metal: attention q / k / v / output / gate and the head, group 64). 8 keeps
greedy tokens on the BF16 head; 4 also takes them from the 4-bit head (the precision of MTPLX's Bare-Speed pack):
faster decode, larger KLD. Each published number names the setting.

If memory forces a smaller KV cache with `--exact on`, the server says so on stderr and in `/health`
("exact on: ..."). An approximation asked for explicitly with `--exact on` (the last column, plus `--kv-compact`,
`--qsa-from N` on non-native-QSA models, `--turn-chunks fast`, `--draft-history on`, `--gdn-state f16`, `--dense-quant`,
and inexact `--plugin` patches) is a conflict: under `--exact on` the server prints one `WARN --exact on with ...` line
per option, runs the asked option, and `/health` shows "exact on, overridden by: ...". Under `--exact strict`, any of
these conflicts or memory-forced lossy fit changes aborts startup with an error listing every conflict (on Metal,
memory-forced non-BF16 KV is refused per request, while `qwen35-mlx` QSA is refused at load from its effective threshold
unless `--qsa-from off` is passed).

| Engine | What `--exact off` changes | `--exact on` / `--exact strict` conflicts |
|---|---|---|
| Qwen3.8 27B, CUDA | int8 prefill GEMMs on RTX 30 / 40 / 50, FP8 on GB10 | FP16 prefill; conflicts: `--prefill-int8 on`, `--prefill-fp8 on`, a lossy `-ctk` / `-ctv` / `--kv`, `--kv-compact`, `--qsa-from N`, `--gdn-state f16` |
| Flash-Next (`.tqfn` / `qwen4exp`), CUDA | the CPU miss pool (`TQFN_CPU_MISS`) and route-tail skip: each token's experts of rank 8 and lower (one card) or rank 10 (`--split layer`) get weight 0 in decode / verify blocks (per token, resident or not: the text is deterministic and independent of the draft count), and prefill blocks of 256+ rows accumulate the dense FP16 GEMMs in fp16 | no CPU miss pool, no tail skip; `--exact strict` keeps BF16 KV and turns SM12x MXFP8 prefill/head GEMMs off (FITQ files still use their format's native int8 activations); `--qsa-from N` is denser than Qwen4's native 2,048-key threshold so it is not a conflict; conflicts: `TQFN_CPU_MISS`, `TQFN_PREFILL_INT8`, `TQFN_PREFILL_MXFP8`, `TQFN_DENSE_INT8`, lossy `TQFN_KV`, `--turn-chunks fast`, `--draft-history on`, a lossy KV format |
| Qwen3.8 27B / Qwen4, Metal | int8 KV from 32K keys, int8-query verify attention (KL 0.003-0.010 vs `--exact on` at 32K-128K) | BF16 KV while it fits; when memory forces int8 KV for a request, `--exact on` logs one `WARN` while `--exact strict` refuses that request (`TQLLM_DEBUG=q4_kv_int8` is refused at load). On `qwen35-mlx` with QSA indexers, `--exact strict` refuses at load when `context >=` the effective QSA threshold unless `--qsa-from off` is passed; on `qwen4-mlx` QSA is native so `--qsa-from N` is not a conflict |
| Muse-Glimmer-1.5, CUDA | `Int8Gemm` prefill (`n >= 17` on `sm_80/86/89/120`), `Fp8Gemm` MXFP8 prefill (`n >= 256`, `NVF4` W4A16 on `sm_120+`), `NVF4` W4A16 dynamic E2M1 activation quantization (`n >= 256`), fused `m.fmt->gemm()` (`mma_f16acc_k16r` / `mma_f16h` on `TQT`/`TQT3`/`TQ4`/`TQV`/`TQ3_4S`), lossy TP=2 sysmem BFP10/BFP15x8 allreduce staging (`FQ4`), and silent auto Q4-g32 global KV downgrade when per-GPU VRAM < 48 GiB or lacks VMM and per-GPU global KV > 4 GiB | disables those four prefill paths (uses `dequant_h` + `cublasGemmEx` `CUBLAS_COMPUTE_32F` with `CUDA_R_32F` output converted directly to BF16, keeping checkpoint-native `FQ4` W4A8 and MMA-supported `NVF4` `layout==1` W4A4 kernels) and disables lossy TP=2 sysmem BFP10/BFP15x8 staging (uses lossless-for-BF16 staging after rounding each rank's partial `o`/`ffn_down` output FP32 -> BF16); `--prefill-int8` and `--prefill-fp8` (`on`/`off`, omitted = auto) override those two paths directly; `--exact on` warns if memory forces auto Q4-g32 global KV, `--exact strict` refuses it; conflicts: `--prefill-int8 on`, `--prefill-fp8 on`, lossy `-ctk` / `-ctv` / `--kv`, `--qsa-from N`. Residual: FP16 `dequant_h` / `prep_input` inputs to `cublasGemmEx`, FP32->BF16 partial-output rounding before cross-rank summation on non-P2P TP=2 `FQ4`, `__expf` / BF16 `P` rounding in FlashAttention, `rsqrtf` in RMSNorm, and `muse_tp.cpp` not forwarding `all_rows` as `exact_verify` |
| MiniMax, GLM, DeepSeek-V4.1, NemoChonk, Muse (Metal), Vulkan engines | (no exact path yet) | `--exact on` runs the engine's path with a WARN; `--exact strict` refuses to load |

QSA sparse attention, Qwen4-35B-A3B (its own indexers, part of the model): on CUDA a step attends the indexer's picks
past 2,048 keys unless `--qsa-from N` raises that point (for example `--qsa-from 49152`; an N above the context keeps
every step dense, while `--qsa-from off` currently still means 2,048 there); on Metal past the file's
`qsa.sparse_from`, else 49152.

QSA sparse attention (Muse-Glimmer-1.5, CUDA): with `--qsa-from N` and a model file that carries the QSA indexers of its 13 global
layers, each decode step that sees at least N keys (and more than 4,095) attends the 4,092 positions its indexer picks instead of the whole
cache. Off unless given, approximate, one GPU and `--np 1`; the prompt is read with dense attention. It works with a
DFlash2 drafter, draft trees included: the text equals the same settings without a drafter. When it cannot run, attention
stays dense and the start-up log says why.

QSA sparse attention (Qwen3.8 27B, Metal and CUDA): a model file that carries QSA indexers (the 16 of
higa2515/Qwen3.8-27B-QSA-BF16, added with `tools/qsa_indexer_gguf.py` + `tools/gguf_add.py`) can make each decode step
past `--qsa-from N` keys attend the 2,048 keys its indexer picks plus the recent keys, instead of the whole cache.
On Metal it is on for such files (default N: the file's `qsa.sparse_from`, else 49152; `--qsa-from off` keeps every step
dense). On CUDA it is an approximate path and therefore off unless `--qsa-from N` is given (for example 49152); it needs
one slot (`--np 1`) and a KV format with QSA rows (bf16, tq3, q8, q4 and the tcq codecs, any K/V pair of them, all on
the GPU); with more slots, the turbo KV formats, a staged host KV tail, `--kv-compact` or `--split layer` attention
stays dense and the start-up log says why. QSA changes the text, but spec output still equals
the same file's plain decoding. Files without indexers ignore the option. Prefill is dense on both backends.
Measured on an RTX 3090 with QSA on (Qwen3.8-27B-TQ_L-QSA, `--context 140000`, native MTP drafts, source-code prompts): decode 51 tok/s
at 63K / 79K / 93K prompt tokens against 40-42 / 39 / 39 dense (BF16 KV, all on the GPU). At 128K the BF16 cache no
longer fits: QSA 44 with a host KV tail, against 12 for dense BF16 with the same host spill and 37 for dense with a
compact KV (q4/tcq2) that fits; a passphrase at 10 / 50 / 90 % of 63K / 93K / 128K prompts is recalled 9 of 9 times, as with dense
attention. The indexers are a pilot (trained at 16K): teacher forced against dense attention on the same file, the top
token agrees at 86 % / 90 % / 98 % of the last 2,048 positions of 66K / 96K / 120K chunks (mean KLD 0.73 / 0.87 / 0.05,
median 0.018 / 0.002 / 0.0004; perplexity +5 % / +17 % / +2 %), which is why CUDA keeps it opt-in; with `--exact on` the
start-up log carries one WARN when it is on.
The indexer state takes about 0.4 GB of device memory at a 140K context: on a 24 GB card that moves 4,096 more KV
positions to host memory, and time to first token at 128K rises from 134 s to 161 s (shorter prompts: unchanged).

### Reasoning and chat template

| Option | Default | What it does |
|---|---|---|
| `--reasoning on\|off` | off | thinking mode |
| `--reasoning-effort low\|medium\|xhigh` | | effort hint for the template |
| `--reasoning-budget N` (alias `--thinking-budget`) | -1 | thinking token budget (-1 unlimited, 0 end now; llama.cpp semantics) |
| `--reasoning-budget-message TEXT` | | text inserted when the budget ends the thinking |
| `--reasoning-answer-reserve N` | 8192 | tokens kept for the answer after a budgeted think (0 = budget counts inside max_tokens) |
| `--jinja` / `--no-jinja` | jinja | the model's Jinja chat template (llama.cpp's engine) or the native Qwen layout |
| `--chat-template-file FILE`, `--chat-template-kwargs JSON` | | override the template / pass template variables |

### Speculative decoding (drafter)

| Option | Default | What it does |
|---|---|---|
| `-md FILE` | | DFlash2 drafter GGUF (exact: the output equals decoding without it) |
| `--draft-vocab FILE` | | the drafter's token list (65,536 ids) |
| `--draft-max N` (`--draft N`) | 7 | drafted tokens per step (1-15); hybrid Qwen3.5 / 3.8 models verify at most 8 columns, so 7 is the effective maximum there. MiniMax with its DSpark drafter: unset, the length follows the measured acceptance (1 to the drafter's block of 7); set, it is fixed |
| `--no-tree` | tree on | verify a single draft chain instead of a token tree |
| `--draft-window N` | GGUF value | drafter attention window over the context (0 = whole context) |
| `--lookup L [--lookup-first K]` | off | prompt-lookup drafts (copies of earlier text) next to the tree; shares the verify budget |

### Runtime LoRA adapters

llama.cpp names and request field. Qwen3.5 / Qwen3.8 dense GGUF models (the verify path: any registered weight format,
plain or rotated basis; adapted matrices below), e.g. abliteration adapters (Heretic's o_proj / out_proj / down_proj
exports); convert a PEFT adapter with llama.cpp's `convert_lora_to_gguf.py --outtype f32`.

| Option | Default | What it does |
|---|---|---|
| `--lora FILE` | | load a LoRA adapter (repeatable; ids 0, 1, ... in order); y = W x + scale x alpha / rank x B (A x), the base weights unchanged |
| `--lora-scaled FILE S` | | the same with its own start scale S |
| `--lora-scale S` | 1 | start scale of the `--lora` adapters |
| `--lora-init-without-apply` | off | load the adapters at scale 0: requests without `"lora"` run the base model (bit-identical to serving without `--lora`) |

A request sets the scales for itself with `"lora": [{"id": 0, "scale": 1.0}]` (OpenAI body field, llama.cpp-compatible;
adapters it does not list run at 0). `GET /lora-adapters` lists the adapters and their current default scales;
`POST /lora-adapters` with `[{"id": 0, "scale": 0.5}]` changes the defaults for requests without the field. Each slot
(`--np`) runs its own request's scales; a slot's kept prompt state is reused only by a request with the same scales.
Changing a scale needs no graph recapture (the kernels read it from device memory); scale 0 skips the adapter kernels.
Adapted matrices: `attn_q` / `attn_k` / `attn_v` / `attn_output`, the linear-attention inputs `attn_qkv` / `attn_gate` /
`ssm_beta` / `ssm_alpha` (when the load stacks all four in one matrix) and `ssm_out`, `ffn_gate` / `ffn_up` / `ffn_down`;
ranks up to 512.

### tqSense: one GGUF, several modes

A tqSense GGUF (`tools/convert/tqsense/tqsense_build.py`; format in `tqsense_format.py`) holds one Qwen3.5 base and named
modes: low-rank add-ons of its matrices plus the mode's own small tensors. `tqserve --model FILE.gguf` serves every mode
from one copy of the base:

- a **causal** mode (e.g. `decide`) is a runtime LoRA adapter (ids 0, 1, ... in file order, before any `--lora`; listed by
  `GET /lora-adapters` as `tqsense:NAME`); a request runs it with `"mode": "decide"` on `/v1/chat/completions` or
  `/v1/completions`, the base with `"mode": "base"` or no mode (`"mode"` and `"lora"` are exclusive). The mode's own GDN
  output norms follow its scale per slot, so `--np N` runs requests of different modes in one batch; a slot's kept prompt
  state is reused only by a request of the same mode.
- an **embedding** mode (e.g. `embed`, a pplx-embed-v2-context model) serves `POST /v1/embeddings` (`"mode"` names it when
  the file has several) beside chat: the contextual pooling and projection as for a pplx GGUF, the add-ons applied to the
  activations, and the base matrices read in place from the chat engine (no second copy). The forward runs on the engine
  thread between chat steps. The memory fit keeps the mode's add-ons and one pass of activations free on top of `-fitt`.

`tqsense_merge.py FILE base|MODE OUT` writes the base alone, or a causal mode merged into plain BF16 matrices (test references).

**Logprobs** (any quantized qwen35 GGUF without a drafter or `--mtp`): `"logprobs": true` with `"top_logprobs": k` (chat) or
`"logprobs": k` (completions), k <= 20, returns the first generated token's natural-log probabilities over the full
vocabulary, OpenAI-shaped; `"logprob_token_ids": [ids]` adds those tokens' logprobs (`tqllm_token_logprobs`, an option-code
readout). Only the first generated token carries logprobs (a `max_tokens: 1` scoring call); not with `"stream"`.

### KV cache and long context (TqCache)

| Option | Default | What it does |
|---|---|---|
| `--kv FORMAT` / `-ctk K -ctv V` | bf16 | KV cache format; `--list-kv` lists them (tq3 = 3-bit, trellis tcq3 / tcq2, q8, q4, splits) |
| `--kv-host N` | memory fit | KV positions kept in system RAM (exact); by default the fit moves only what does not fit on the GPU |
| `--embed-host on\|off` | memory fit | token embeddings in system RAM (exact): a token reads one row over PCIe. With `--head-host on` on an RTX 3090, Qwen3.8-27B IQ4_XS: 1.98 GB less VRAM, decode 141.7 -> 141.2 tok/s and prefill 2005 / 1869 -> 1995 / 1905 tok/s (8K / 33K) with a DFlash2 drafter, greedy replies identical. Muse-Glimmer-1.5 also supports `--embed-host on\|off` (enabled automatically on tight discrete GPUs; skipped on unified memory): RTX 3090, TQ_L (Q8_0 embeddings): 1,362 MiB less VRAM (plain 49.5 -> 49.6 tok/s decode, 2,778 -> 2,764 tok/s prefill; with Q8_0 DFlash2 tree 93.4 -> 93.2 tok/s decode and 2,486 -> 2,705 tok/s prefill as freed VRAM doubles the INT8 prefill buffer; `--split tp` frees 1,362 MiB per GPU), greedy replies identical |
| `--head-host on\|off` | memory fit | the int8 LM head in system RAM (exact): the 4-bit first pass stays on the GPU and only the re-scored rows cross PCIe (see `--embed-host` for measurements) |
| `--kv-stage on\|off` | on | stream the RAM part back to the GPU layer by layer while decoding |
| `--kv-compact R [--kv-compact-at idle\|turn]` | off, idle | compress old KV R-fold (not exact; one slot, tq3 or trellis KV) |
| `--prompt-cache on\|off` | Flash-Next: on where memory fits (discrete cards: on; unified memory: when every slot's kept conversation leaves 20 GB available; the start-up log says which); NemoChonk: on; Muse (CUDA): on with `--np 1` on one card and without `--exact strict`; Qwen3, Qwen3.5 / 3.8 and qwen35moe files (CUDA): on; other engines: off | each slot keeps its conversation's KV so a follow-up does not re-read the document; replies are the same as with it off, except where noted here (on with `--kv-compact`). Muse-Glimmer-1.5: a resumed prompt is read in other pieces than a fresh one, so its greedy text can differ from a cold read. NemoChonk: its greedy text can differ from the one with the cache off ([notes](../models/nemochonk.md#repeatable-text-at-temperature-0)). Mac (Metal): a follow-up turn resumes where the previous prompt ended even when the client drops the reasoning, and the server prefills the returned answer while idle, so a follow-up starts in about 0.3-0.4 s at 24-34K tokens; the kept conversation holds about 3-5 GB (34-51K tokens). Flash-Next does the same (turn chunks, idle prefill of the returned answer): a short follow-up starts in 0.2-0.3 s at 30-110K tokens (RTX 3090). Replies equal a cold prefill of the same prompt with the cache on; they can differ in the last digits from runs with it off (other prefill chunks). Off: the prompt is prefilled as one stream (faster for a chat that arrives with a long history of short messages) |
| `--draft-history on\|off` | on with `--exact off`, off with `--exact on` | Flash-Next: speculative drafts may copy text from earlier requests. on: a repeated or similar prompt decodes about 2x faster (16 GB RTX 5060 Ti, Qwen4 35B-A3B: 128 -> 247 tok/s on a repeated story); with `--exact on` the same request can then give a different text depending on what ran before it |
| `--turn-chunks exact\|fast` | exact | Flash-Next chat prompts with `--prompt-cache on`. exact: the prefill chunks restart at every message start, so a resumed turn has the same bits as a cold read of its prompt; a long history of short messages then reads as many short chunks (RTX 3090, 33K tokens in 200 messages: 61 s, 540 tok/s). fast: plain chunks cut only at the kept message start, about as fast as one long message (the same prompt: 6.8 s); the kept states and their reuse are unchanged, but a resumed reply can differ from a cold read of the same prompt (other chunk boundaries) |
| `--kv-unified` / `-kvu` | off | Qwen4-35B-A3B and Flash-Next (`tqserve --np > 1`): share the total `--context` KV budget across active slots instead of reserving `--context / np` per slot |
| `--prompt-park N` | from memory (a quarter of RAM on unified memory, up to 16 GB otherwise) | with `--prompt-cache on` (any `--np`, also 1): up to N conversations' kept states wait in host memory when their slot serves someone else, so their next turn still resumes; 0 = off. Not for Qwen3 and Qwen3.5 / 3.8 with one slot, a compressed K/V format and old positions streamed back from system RAM (`--kv-host` with `--kv-stage on`): the slot still keeps its own conversation |
| `--kv-store flat` | flat | KV storage policy (only flat is served today) |
| `--rope-scaling none\|linear\|yarn --rope-scale F [--yarn-orig-ctx N]` | none | context past the trained length (llama.cpp names) |

### MongrelKV binary memory-page injection

Opt-in fail-closed hydration and export of Mindfall MongrelKV pages (`MKKV` v1/v2 on Gemma 4 with `pos_offset=0`, `MHSP` v1/v2 on Qwen4, and `CHSP` v1/v2 on Nemotron-H; unsupported architectures fail closed). Off at build time by default (`-DTQLLM_MONGRELKV=OFF`); enable with `-DTQLLM_MONGRELKV=ON`. Even when compiled in, there is zero behavior change unless enabled at runtime (`/props`, `/v1/mongrelkv/*`, and `cache_salt` remain untouched).

| Option | Default | What it does |
|---|---|---|
| `--enable-mongrel-kv-dir DIR` | off | allow confined disk loading of `.mkkv`/`.mhsp`/`.chsp` pages and sidecars under `DIR` (`openat(O_NOFOLLOW \| O_DIRECTORY \| O_CLOEXEC)`); repeatable |
| `--allow-mongrel-kv-inline` | off | opt-in support for inline base64 `page_base64` payloads and `/v1/mongrelkv/pages` handles (unsigned client `manifest_json` still rejected without an HMAC key) |
| `--allow-mongrel-kv-export` | off | opt-in support for `POST /v1/mongrelkv/export` writing confined page files into the first `--enable-mongrel-kv-dir` |
| `--mongrel-kv-max-page-bytes N` | `2147483648` (2 GiB on 64-bit) | maximum byte ceiling for disk pages loaded from `--enable-mongrel-kv-dir` (allows long documents up to 64K global-only tokens on Gemma 4 E4B) |
| `--mongrel-kv-hmac-key-file FILE` | | read the manifest HMAC-SHA256 key from a `0600`/`0400` regular file opened with `O_NOFOLLOW` (mutually exclusive with `TQLLM_MONGREL_KV_HMAC_KEY`) |
| `--mongrel-kv-base-fingerprint PATH` | | pin `vo_basis_sha256` and `is_oscar_rv_folded` from `mindfall_base_fingerprint.json` |
| `--mongrel-kv-system-prompt-sha256 HEX` | | pin the expected lowercase 64-hex SHA-256 of the effective system prompt |
| `--mongrel-kv-require-manifest` | off | require a verified `.manifest.json` and `.raw` sidecar checksum on every MongrelKV request |
| `--mongrel-kv-immutable-path-cache` | off | opt-in bounded path-keyed validation cache for immutable content-addressed pages under `--enable-mongrel-kv-dir` (always enforces request CRC32/SHA-256 pins and invalidates on write/export) |

### Memory fit and prefill

| Option | Default | What it does |
|---|---|---|
| `-fit on\|off` | on | load, measure, and step down until the margin is free, in this order: token embeddings and the LM head to host memory, smaller prefill buffers, a smaller KV format (when `--kv` is not set), prefill weight blocks, the KV tail to system RAM, then a shorter context |
| `-fitt MiB` | 768 (256 under WSL) | free memory to leave on the GPU (64 MiB floor) |
| `-fitc N` | 4096 | smallest context the fit may choose (with `--np`: the smallest context per slot) |
| `-fitl on\|off` | on | on: when the requested context / users do not fit at full settings, pick a compact KV cache (q4/tcq2), smaller prefill buffers or weight blocks, or a shorter context, and say so at start-up (and in `/health`); off: refuse instead |
| `--allow-reduced-context` | off | record explicit consent in the local server lease (`~/.local/state/tqllm/servers/<port>.json`) when the memory fit serves a shorter context than requested (also implied by an explicit `-fitl on`) |
| `--gemm-rows N` | 0 (fit) | prefill FP16 weight blocks of N rows (less VRAM); the memory fit picks 2048 when needed and says so |
| `--mtp` | off (on by default for NemoChonk) | draft with the model's own MTP (nextn) head instead of `-md` (greedy or sampled, `--np 1`; text-only on Qwen4, multimodal on NemoChonk; default depth 4, or adaptive `1..7` on NemoChonk (`0..6` under NVMe spill), `--draft-max N`) |
| `--no-mtp` | off | disable native MTP drafting on engines that enable it by default (such as NemoChonk); refused together with `--mtp` |
| `--draft-retrieve N` | 0 (off) | with `-md`: N far chunks of 16 positions in the drafter window; long prompts get faster (32: +8-12 % at 31K-51K on a 3090) but the drafter keeps K/V for the whole context (~20 KB / token: 1.25 GiB at 64K, 3.9 GiB at 200K), so turn it on when memory allows |
| `--slot-reserve MiB` | 128 with a drafter (`-md`, `--mtp`), else 32 | free memory per parallel slot after loading; an `--np` that does not fit is refused at startup with the largest that does |
| `--graph-cache N` | 256 | captured CUDA graphs kept (~12 MB each); least recently used are evicted, also when free memory runs low |
| `--graph-keep-mb MiB` | 384 (0 under WSL) | a graph miss also evicts while less than this is free on the device; lower it when the card is full by design (e.g. a drafter plus a long KV pool) so the cache keeps its graphs instead of re-capturing every step |
| `-ub N` | automatic | prefill chunk (ubatch) size |
| `--gdn-state f32\|f16` | f32 | storage of the Gated DeltaNet recurrent state (Qwen3.5 / 3.8). f16 halves it (Qwen3.8-27B: 96 MiB less VRAM per slot) and rounds the state to FP16 after every token while the math stays FP32, so speculative decoding still gives the tokens of plain decoding; not exact against f32 (RTX 3090, Qwen3.8-27B-TQT, WikiText-2 8 x 2048 vs BF16: KLD 0.013443 -> 0.013861, same top 95.60 -> 95.52 %; 5-code needle 5/5 at 109K and 140K tokens both ways) |
| `--dense-quant off\|q8_0\|fp8\|nvfp4\|auto` | off | NemoChonk CUDA: opt-in load-time quantization of non-sensitive BF16/F16 dense projections (`Q8E`, `MXFP8`, `NVF4`/`NVF4T`) while keeping router gates (`ffn_gate_inp`) and DeltaNet/indexer gates (`ssm_alpha`, `ssm_beta`, `idx_attn_k`, `idx_proj`) unquantized; `auto` selects `q8_0` on Ampere, `fp8` on Blackwell when resident, and `nvfp4` on tight-VRAM Blackwell |
| `--prefill-fp8 on\|off` | off | FP8 prefill GEMMs (sm_89+): about +40 % prefill on GB10 but KLD ~0.01 vs FP16 prefill, so opt-in; slower on 16 GB cards |
| `--prefill-int8 on\|off` | on for RTX 30 / 40 / 50 | int8 prefill GEMMs (RTX 50: +11-13 % prefill on a 5060 Ti; RTX 40 by analogy). IQ4_XS GGUF weights go straight to int8; plain-basis weights (llama.cpp GGUFs) get SmoothQuant column scales, which keep the KLD at the FP16 prefill's (RTX 3090, Qwen3.8-27B IQ4_XS: prefill +20-25 % over FP16, +5-7 % over int8 before) |
| `--nemochonk-chunk N` | 0 (auto) | NemoChonk prefill chunk / activation scratch rows (`0`: engine default `512` when `hidden > 4096`, `1024` otherwise; override `32..8192`, clamped so `chunk * top_k <= 65535`) |
| `--nemochonk-super-max N` | 0 (auto) | NemoChonk layer-outer super-window cap in tokens (`0`: engine default `32768`; override `64..131072`; CPU-lane Pass-B offload stays capped at `32768`) |

### Memory fit: what it does and how to override it

You normally pass only `--context` (and `--np`). If that does not fit at full settings, the server picks what fits and
prints one line, for example:

```
tqserve: fit: to fit 1 slot(s) x 131072 in GPU memory: KV cache q4/tcq2 (asked bf16), prefill buffers -ub 512,
prefill FP16 weight blocks of 2048 rows (choose yourself with --kv, -ub, --gemm-rows or a smaller --context)
```

`GET /health` reports the same in its `fit` field. Your own settings always win; examples:

| you want | add |
|---|---|
| full-quality BF16 KV, accept a shorter context if needed | `--kv bf16` |
| a specific compact cache | `--kv q4/tcq2` (trellis V, lowest KLD of the compact caches), `--kv q8/q8`, `--kv tq3` (`--list-kv`) |
| bigger prompt buffers (faster prefill, more memory) | `-ub 2048` |
| full weight matrices for prefill (faster, more memory) | `--gemm-rows 0` |
| exactly what you asked for, or an error | `-fitl off` |
| several users at a long context (e.g. 4 x 32K) | `--np 4 --context 131072` (the context is split across `--np`) |
| keep more free memory for other programs | `-fitt 2048` (MiB left free) |

### Diagnostics

| Option / variable | What it does |
|---|---|
| `--list-kv`, `--list-flags` | KV formats; every environment flag with its status |
| `--version` | prints the engine commit (`tqserve <commit>`, the same as `/health` "engine") and exits; only as the sole argument |
| `TQLLM_DEBUG=key,...` | memlog, profile, steps, stageprof, matvec, tune, prefill, draft, tree_chain, sample_chain, tf_dump:FILE, fakeq_k:N, fakeq_v:N; reuse (prompt cache: where each prompt first differs from the previous one; without the key this line is printed only when most of a long previous prompt could not be reused); Inkling-2-Mini: steptrace (one line per decode step), mem (device memory per load stage); Flash-Next: drip (`--split layer` background expert refill), profile_req:N (one request's host timeline and bank refill phases); the others in [FLAGS.md](../FLAGS.md) |
| `TQLLM_MATVEC_RULE=BITS:KERNEL[:PF],...` | override the decode matvec kernel per format (e.g. `3:legacy:0`) |

## Directional ablation (Flash-Next)

`--ablate FILE` projects user-supplied unit directions out of Flash-Next's residual computation at run time, per
block, with per-block weights: activation steering by orthogonal projection, as in directional ablation, a known
interpretability technique (Arditi et al. 2024, [arXiv 2406.11717](https://arxiv.org/abs/2406.11717)). The weight files
stay as they are; one server can run with or without a file. For block `l` with direction `r` (unit length) and
weights `w`:

| Weight | Applied to | Operation |
|---|---|---|
| `w_attn` | the attention / GDN output `a` | `a -= w_attn (a . r) r` |
| `w_ffn` | the FFN output `f` (routed + shared experts) | `f -= w_ffn (f . r) r` |
| `w_stream` | every hyper-connection stream `x_s` of the block's updated residual | `x_s -= w_stream sum_k (x_s . d_k) d_k` |

The stream projection uses `d_1 = r`, or (version 3) up to four orthonormal directions of its own. It runs in decode,
verify, the layer-major prefill and the MTP block. Without the option nothing is allocated and no kernel runs: the
output is bit-identical to a build without the feature. A file whose weights are all zero is the same as no file. The
server prints `tqllm: directional ablation from FILE (TQAB vN): ...` with the number of blocks each weight reaches.

**TQAB file** (little endian):

| Field | Type |
|---|---|
| magic | `"TQAB"` |
| version | int32: 1 (attention + FFN), 2 (+ stream weight), 3 (+ stream directions) |
| hidden | int32, must equal the model's hidden size (Qwen3.8 Flash-Next: 2560) |
| entries | int32, 1 .. layers + 1: entry `i < layers` is trunk layer `i`, entry `layers` the MTP block |
| k | int32, version 3 only: stream directions per entry (1 .. 4) |
| per entry | float `w_attn`, float `w_ffn`, [v2+: float `w_stream`], float `dir[hidden]`, [v3: float `sdir[k][hidden]`] |

Entries after the file's last one have weight 0. A file with another hidden size, too many entries, a bad `k`, a short
body or trailing bytes is refused at load.

**Computing directions.** `TQLLM_DEBUG=resdump:FILE` makes every prompt chunk write the wide residual of its last
position after the embedding and after every trunk layer: int32 `n`, `position`, `rows` (layers + 1), `width`
(streams x hidden), then `rows x width` floats. The first token's logits go to `FILE.logits` (float32, vocabulary
size). One request per prompt with `max_tokens 1` gives one residual per layer and prompt; a direction per layer is,
for example, the normalised difference of the mean residual (averaged over the streams) between two prompt sets that
differ in the property to remove, and the logits give a first-token KL to a reference run when choosing the weights.
Use prompts shorter than one prefill chunk (one step per prompt), one sequence (`--np 1`) and one GPU. A minimal
writer:

```python
import struct, numpy as np
def write_tqab(path, w_attn, w_ffn, dirs, w_stream=None):  # dirs [entries][hidden], unit rows
    ver = 1 if w_stream is None else 2
    with open(path, "wb") as f:
        f.write(b"TQAB" + struct.pack("<3i", ver, dirs.shape[1], dirs.shape[0]))
        for i in range(dirs.shape[0]):
            w = [w_attn[i], w_ffn[i]] + ([] if w_stream is None else [w_stream[i]])
            f.write(struct.pack(f"<{len(w)}f", *w) + dirs[i].astype("<f4").tobytes())
```

The file is read once when the server starts; restart it to change the file.

## Structured output (JSON schema, grammar)

Request fields with llama.cpp's names and meaning; they need no server option:

- `"response_format": {"type": "json_schema", "json_schema": {"schema": {...}}}` or `{"type": "json_object"}` (with an optional
  `"schema"`); the Responses API's `text.format` too
- `"json_schema": {...}`: the schema itself
- `"grammar": "root ::= ..."`: a GBNF grammar

Every token of the answer is then one the grammar allows, greedy or sampled, drafts included; the sampler leaves the other tokens
out before top-k and top-p. With thinking on, the thinking is free and the grammar starts after it. With `tools`, a reply matches the
schema or is a tool call; a custom `grammar` cannot be used with `tools`. A reply cut by `max_tokens` is cut JSON, as elsewhere.
The schema converter is llama.cpp's and leaves out what it cannot express: the range of a `"number"` (an `"integer"` keeps it), a
`"pattern"` without `^` and `$`, and a `maxLength` or `maxItems` above 2,000. Check these in the answer. In a grammar, `<name>` and
`<[id]>` take a special token; text in quotes never does. A reply whose grammar leaves no token to write, or is so ambiguous that
checking it costs too much, ends in an error; other requests go on.
An integer bound that leaves no 64-bit integer, and repetitions that make more than four million grammar elements, are HTTP 400.
A schema or grammar that does not parse is HTTP 400, as is any of these fields on an engine without grammar support: today Qwen4 / Flash-Next
on CUDA has it, without `--split`.

## Request sampling numbers

`top_k` accepts integers from 0 to INT_MAX; sampling currently uses at most 16 candidates.
`seed` accepts integers from 0 to 9007199254740991 (the JSON parser's exact integer range).
Negative seeds are rejected with HTTP 400; omitted, null or zero retains the default seed behavior.
Fractional, out-of-range and nonnumeric values are rejected before integer conversion.

## Target-head shortlist

The default greedy verifier ranks the full vocabulary with a 4-bit head, then re-scores its top 16 candidates with
an int8 head. The re-score is exact for those candidates; an omitted vocabulary row can still win the full int8
projection. This is an empirical speed optimisation, not a certified full-vocabulary argmax. A large shortlist
margin alone does not bound the scores of omitted rows.

For full-vocabulary verification and logit diagnostics, the C++ API provides `Model::set_full_logits(true)`.
Set it before the first forward or verify call on a fresh model: existing CUDA graphs retain the head path captured
when they were created. The reference is the runtime's converted int8 head, not the original GGUF head tensor.
Some wider single-slot verify calls already use that full int8 path; a width sweep must record the path exercised.
