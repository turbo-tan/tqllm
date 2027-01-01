# Changelog

All notable changes to tqLLM. Images: `ytan2000/tqllm:<version>` and `ghcr.io/turbo-tan/tqllm:<version>` (multi-arch:
x86-64 RTX 30 / 40 / 50 and arm64 GB10 / DGX Spark). `latest` is the newest release.

## Unreleased

- `relbench.py --url` now records `gpu_name` as `"unknown"` instead of reporting the client's first GPU.
  The `--gpu` label is preserved (#795).
- The Flash-Next prefill log now labels the GB of experts to stream as a plan estimate (#786).

## 3.9.0 (2026-12-29)

### New
- **NemoChonk Nano TQX files run on NVIDIA cards, with a bit rate for every expert** (#673, #682). FNT, TQT and TQT3 experts; an FNT
  matrix can hold experts of up to three bit rates, 2 to 8 bits per weight pair. All experts can sit on the card, or a part of them in system memory. New file:
  [TQX_M](https://huggingface.co/YTan2000/NemoChonk-Nano-95B-A7B-TQX), 28.5 GiB.
- **Qwen4-35B uses the DFlash2 drafter for answers with randomness too** (#672, by @Scapsters in #555). It stays with the drafter inside the
  model for several users, pictures, a model that only partly fits, or a card without tensor cores.
- **Sampled draft trees for Qwen4-35B / Flash-Next** (#554, by @Scapsters): exact check of a drafted tree at temperature above 0, with the
  sampled output head on the GPU.
- **`--exact strict`** refuses the settings it knows to change the text, and engines without an exact path (#578); an explicit
  `--prompt-cache on` is still allowed. Muse has an exact path on NVIDIA cards (#617).
- **DeepSeek-V4.1 in FITQ 2.0**, from the model folder to the drafter (#621).
- **`--nemochonk-chunk` and `--nemochonk-super-max`** set how NemoChonk reads long prompts (#607, by @BBQ30 in discussion #480).
- **NemoChonk Flash 422B on a DGX Spark** starts without extra options, reads experts directly from the drive and keeps memory for the
  system (#663).
- The Docker image is based on Ubuntu 24.04 with only the CUDA parts it needs (#606).
- A clickable [map of the kernels](docs/reference/kernels.html) for contributors (#536).
- **NemoChonk & HF MXFP4: lock-free multi-part MXFP4 `O_DIRECT` row reads (`read_slice_rows`), SSE2 nibble repacking, and per-layer HostExpertTier multi-part loading.** Adds `GgufTensor::read_slice_rows` (`src/core/gguf.hpp`), extracts a shared `ShardMaps::ShardTable` shard interner across `stack()`, `fitq2_stack()`, and `mxfp4_expert_list()` (`src/core/hf/hf_folder.cpp`), and upgrades `HfFolder::mxfp4_expert_list()` to pre-opened lock-free shard handles with aligned `O_DIRECT` weight reads (`>= 64 KiB` when `direct_io_available()`, inward page-drop fallback otherwise) and SSE2 compressed-tensors-to-GGML nibble repacking (`src/core/hf/hf_mxfp4.hpp`, scalar fallback on non-SSE2/arm64, 0 bit diffs across all 65,536 byte pairs). In `nemochonk_cuda_setup_experts.cpp`, moves MXFP4 multi-part HostTier loading from a rank-wide flag to per-layer granularity (`nemochonk_host_tier_part_plan()` and `nemochonk_mxfp4_row_slice()` in `nemochonk_plan.hpp`) so MXFP4 MTP layers alongside FITQ 2.0 or EXL3 trunks stream across all 12 ReadPool threads (`6u+6d` 64/128-row aligned slices with parallel AVX2 col-major transpose) instead of serializing on 2 threads (`0` extra RAM/VRAM). Same-session 2-order crossed live ABBA on 2x RTX 3090 (`--split layer --context 400000 --max-tokens 4096 --np 1 --prompt-cache on`, Ryzen 9 5950X, 128 GiB DDR4, 5-prompt suite, `8/8` 12K `TITANIUM-497` needle pass): `NemoChonk-Flash-422B-A24B-Preview-FITQ2-3.5bpw` (`TQLLM_HOST_TIER=92`, matched `109+75` HostTier chunks) all-5 decode `21.42 -> 21.85 tok/s` (`+1.98%`, `A=[21.46, 21.38]`, `B=[21.65, 22.05]`), warm decode (P2-5) `24.68 -> 25.11 tok/s` (`+1.73%`), cold warmup decode `14.44 -> 15.26 tok/s` (`+5.74%`) and prefill `10.28 -> 9.73 s` (`+5.32%`), with profiled Rank 1 `mtp` `-37.2%` (`2,925 -> 1,838 ms`) on P1 and `-25.7%/tok` cumulative (`disk_wait` `-20.8%/tok`); `NemoChonk-Flash-422B-A24B-Preview-EXL3-3.0bpw` (`TQLLM_HOST_TIER=84`, GGUF MXFP4 MTP sidecar) cold warmup decode `17.72 -> 18.02 tok/s` (`+1.70%`), all-5 decode `23.13 -> 23.13 tok/s` (`+0.04%`). Repacked/assembled MXFP4 payloads are bit-identical (`memcmp == 0`) across row-major and col-major paths; live 2-GPU 1,515-token prompt verification (`32` generated tokens with MTP) matches `32/32` exact greedy text (`mean_trunc_KL = 0.000000`, `top-1 = 100%`) on both models (on multi-prompt partial-VRAM decode, faster MTP NVMe completion can shift async background VRAM promotion timing, where CPU AVX2 vs GPU CUDA can differ by `<= 1 BF16 ULP` on occasional borderline greedy tokens). (@fdematos; numbers reported by the contributor)
- **FITQ 2.0 CUDA decode: 128-thread dense MMA8, software-pipelined K-loop, and zero-spill `FQ3P5` routed expert specialization.** Refactors dense `fitq2_mma8_k<Code, FusedNoRotOut>` from `256` threads (`2` row-tiles x `4` K-warps, `4 KiB` SMEM) to `128` threads (`1` row-tile x `4` K-warps, `__launch_bounds__(128, 8)`, `2 KiB` SMEM, doubling CTA scheduling granularity while preserving exact FP32 reduction order), introduces `v2_mma_k_loop<Code, BStep>` (overlapped next-pair `__ldg` weight loads with current decode+MMA, cross-block prefetch for single-load `FQ3P5`, and within-block `s`-pipelining for two-load `FQ5`/`FQ6`), and specializes routed expert decode kernels (`fitq2_expert_dot_decode_k<3>`, `fitq2_expert_dot_dedup_k<3>`, `fitq2_expert_dedup_fused_k<3>`) when `v2_slot_only_fq3p5()` proves a bank can hold only `FQ3P5` slots (with per-warp header validation in `v2_check_slot<FixedCode>` and automatic fallback to `<0>` for `FQ5`/`FQ6`/mixed/asymmetric-paired banks). Achieves `0` spills across `sm_80..sm_120` on all 6 dense `fitq2_mma8_k` and all 3 `<3>` routed expert kernels (clean `sm_75` compilation, zero extra workspace bytes). Cold-L2 2-order ABBA on 1x RTX 3090 (production `libtqllm.a`, NemoChonk-422B FITQ 2.0 shapes): aggregate dense `n=1/2/4/8` `17.01 -> 16.07 ms` (`+5.81%`), `17.46 -> 16.58 ms` (`+5.31%`), `18.00 -> 17.16 ms` (`+4.93%`), `18.78 -> 17.88 ms` (`+5.04%`, `lm_head` `fq6` up to `+10.1%` / `870.5 GB/s` at `n=1`, `wo_gdp` `+11.1%`, `shared_down` `+10.8%`); routed `FQ3P5` dedup verify `n=2 g=10` `183.1 -> 153.0 us` (`+19.6%`, `up` `+22.0%` `683.5 GB/s`), `n=4 g=16` `280.0 -> 231.1 us` (`+21.2%`, `up` `+24.4%` `721.8 GB/s`), `n=4 g=22` `380.9 -> 317.5 us` (`+19.9%`), flat `n=1 K=10` `159.8 -> 152.8 us` (`+4.6%`). Same-session 2-order crossed live ABBA on 2x RTX 3090 (`NemoChonk-Flash-422B-A24B-Preview-FITQ2-3.5bpw`, partial-VRAM where ~72% of decode wall time is CPU/NVMe): warm decode (P2-5) `24.78 -> 24.99 tok/s` (`+0.83%`, `5-12k-dsa` `+2.41%`, `3-warm-math` `+1.46%`, `2-warm-cpp` `+1.18%`), all-5 `21.23 -> 21.27 tok/s` (`+0.19%`), `12K` prefill neutral (`-0.2%`), Top-20 KLD `1K` `max|dlp|=0.00000` / `4K` `trunc_KL=0.000157` (`text16_exact=True` on both). All modified dense and routed kernels are bit-identical (`memcmp == 0`) to prior kernels. (@fdematos; numbers reported by the contributor)
- **X3 (EXL3) `K5`/`K6` window GEMV: 3-word tile extraction and 2 blocks/SM occupancy (`PF = 2`)** (#583). Replaces the 4-word `bits == 5 || bits == 6` loop in `Mul1Codec::regs_decode` (`src/formats/weight/x3/codec_mul1.cuh`) with a 3-word extraction reusing `wrap_idx<bits>` (`-25%` warp shuffles per tile, identical extracted windows for both packed and unpacked paths), adds `xw_gemv_pf<Codec>()` (`PF = 2` for `u32words >= 40`, matching `XwGeom::FOLD = 2`), and raises `xw_gemv_min_blocks<Codec>()` to `2` through `K6` (`u32words <= 48`), bringing `K6` (`lm_head` / 6 bpw dense) from `152/168` registers (`1` block/SM) to `<= 128` registers (`2` blocks/SM, `0` spills on `sm_80/86/89/120`) and eliminating `64 B` stack / `52 B` store / `104 B` load spills on `K5` `NB = 2`. Isolated RTX 3090 microbenchmarks (`diff = 0` bit-identical): `lm_head [262144 x 5632]` `K6` `n = 1` `1.846 -> 1.389 ms` (`600 -> 797 GB/s`, `+32.9%`), `n = 4` `1.886 -> 1.459 ms` (`+29.3%`), `n = 12` `2.124 -> 1.728 ms` (`+22.9%`); `[6144 x 6144]` `K6` `+14.9%` (`n = 1`) / `+17.6%` (`n = 8`); `K5` dense GEMV `+10.1%` to `+15.9%`. Same-session 2-order clean ABBA (`A1, B1, B2, A2`, no debug flags) on 2x RTX 3090 (`NemoChonk-Flash-422B-A24B-Preview-EXL3-3.0bpw`, `--split layer --context 400000 --np 1 --prompt-cache on`, 5-prompt suite): all-5 decode `22.64 -> 23.04 tok/s` (`+1.79%`, `A=[22.66, 22.61]`, `B=[23.11, 22.97]`), warm decode (P2-5) `25.28 -> 25.86 tok/s` (`+2.29%`, `A=[25.33, 25.23]`, `B=[25.96, 25.76]`, every prompt faster); matched `TQLLM_DEBUG=profile` pair shows MTP wall time `-580 ms` (`5,548 -> 4,968 ms`, `-10.5%`) and dense/mixer `route_w` `-287 ms` (`-7.5%`). Bit-identical (`memcmp == 0`) across all X3 codecs (`KH = 2..12`), `n = 1..16`, `NB = 1/2`, and `sm_70..sm_120`. (@fdematos; numbers reported by the contributor)
- **`tqserve` says at the start when the chat template puts today's date into the prompt** (#559, by @shuenrui). Muse Glimmer 1.5's template writes `Current date: ...` unless `current_date` is given, so the same question can get another answer on another day. The line names `--chat-template-kwargs '{"current_date":"YYYY-MM-DD"}'`, which fixes the date; it is not printed when `--chat-template-kwargs` already gives `current_date`. The Muse page and the benchmark docs say the same.
- **DeepSeek-V4.1 (Linux): batched `io_uring` `O_DIRECT` + 4 KiB page deduplication for disk-backed Engram row gathers** (#526, by @fdematos). Adds `os::read_direct_batch()` (per-thread Linux `io_uring` `O_DIRECT` ring with QD=64, 25% `min_complete` doorbell coalescing, synchronous in-flight drain on error, and automatic `pread` fallback on non-Linux / non-`O_DIRECT` / seccomp-restricted environments) and `ReadFile::direct_io_available()` in `src/core/platform/`, and wires `NgramTable::decode_groups_batch()` in `src/core/hf/arch_deepseek_v41.cpp` to combine Pass 1 weight and Pass 2 scale reads into one 4 KiB page-deduplicated batch with a zero-sort fast path for pre-sorted `RowCache` misses and adaptive `choose_batch_rows()` fanout across up to 4 rings (`QD=256`). Same-session 2-order crossed live A/B on 2x RTX 3090 (`DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw -md`, 193 GB disk-backed Engram tables, `--split layer --context 32768 --np 1 --prompt-cache off --reasoning off`, `TQLLM_HOST_TIER=84`): `4,528`-token cold code prefill `embed_ms` `723.2 -> 342.6 ms` (`2.11x`, `-380.6 ms`), `14,425`-token super-prefill `embed_ms` `3,351.4 -> 2,234.7 ms` (`1.50x`, `-1,116.7 ms`) and prefill `558.9 -> 584.3 tok/s` (`+4.54%`, `-1.17s`), `22,506`-token super-prefill `embed_ms` `4,499.6 -> 3,422.8 ms` (`1.31x`, `-1,076.8 ms`) and prefill `675.1 -> 696.4 tok/s` (`+3.16%`, `-1.11s`), `192`-token decode `17.85 -> 17.86 tok/s` (`+0.03%`, neutral). Decoded FP32 Engram rows are bit-identical (`0` bit diffs) to `main` across synthetic unit tests and the real 193 GB checkpoint.
- **Muse-Glimmer-1.5 (NVIDIA): direct indirect-picks QSA decode attention without K/V gather copies.** Replaces the per-step `qsa_gather_rows` K/V copy scratch (`-20 to -66 MiB` VRAM) and per-row serial `rows=1` launches in `MuseEngine::qsa_attend()` with a single batched indirect-picks `attention_hd128_gated_quant(..., picks, pick_width, row_mask)` dispatch across `sm_80+` Tensor Core, `sm_70` Volta Tensor Core, and scalar BF16/quantized backends (all 9 `(k_bits, v_bits)` pairs and all 4 `PrepOut` modes), using L2-friendly `(chunk_rows * q_blocks, n_splits, n_head_kv)` grid ordering and hoisted `row_picks` loads (`0` spills on `sm_86`/`sm_75`/`sm_120`). Also fixes a shared-memory WAR synchronization hazard in quantized `tree_tile` attention and a shift-UB guard in mixed dense/sparse tree splitting. Same-session 2-order crossed live A/B on 1x RTX 3090 (`Muse-Glimmer-1.5-30B-TQ_XS-QSA` + `assistant-Q4_0` DFlash2, `--qsa-from 4096 --np 1 --prompt-cache on`, 6 timed 192-tok turns per config, `42/42` bit-identical greedy outputs): `13K` BF16 tree `112.75 -> 119.56 tok/s` (`+6.03%` med / `+6.98%` mean, `-64 MiB`), `13K` BF16 chain `96.63 -> 103.76 tok/s` (`+7.38%` med, `-66 MiB`), `13K` Q8 tree `93.94 -> 101.24 tok/s` (`+7.77%` med, `-36 MiB`), `13K` Q4 tree `106.53 -> 113.94 tok/s` (`+6.96%` med, `-20 MiB`), `13K` BF16 no-draft `46.81 -> 46.90 tok/s` (`+0.18%`, `-64 MiB`), `96K` Q4 tree `98.03 -> 103.42 tok/s` (`+5.49%` med / `+6.76%` mean, `-20 MiB`), and `96K` BF16 tree `99.07 -> 104.79 tok/s` (`+5.77%` med / `+7.58%` mean, `-66 MiB`). Outputs are bit-identical (`memcmp == 0`) to the prior gathered QSA path across every KV precision, `PrepOut` mode, and CUDA Graph capture/replay. (#527, @fdematos; numbers reported by the contributor)
- **Qwen4-35B / Flash-Next (NVIDIA): generalized GPU token embedding (`Q4_K`/`Q5_K`/`Q6_K`/`Q8_0`/`BF16`/`F16`) and zero-copy GPU PLE (`IQ4_NL`/`Q4_0`/`Q8_0`/`BF16`/`F16`) gathers plus early-exit MTP graph gating.** Generalizes `fn_gather_embd_rows`, `fn_gather_ple`, and `fn_mtp_embed_hnorm_cat` across all common GGUF embedding and per-layer token embedding formats (`0` spills and `0 B` stack frame across `sm_75`, `sm_86`, `sm_120`, with 2-byte aligned loads and lane-0 broadcast PLE hashing), adds `cudaHostRegisterReadOnly` zero-copy PLE mapping only when the RAM beside it holds every chat's full context, one full prompt and the machine's reserve (`optional_pin_fits`) and RAII atomic commit in `fn_checkpoint_gpu_tables.hpp`, wires GPU `token_embd` and `PLE` through single-sequence decode, prefill, `DFlash2` embed, `step_multi`, and `mtp_batch_multi`, and gates the fixed-length unrolled `mtp_draft_chain_graph` on `draft_tau <= 0` so `draft_tau > 0` uses per-step captured `mtp_batch_graph` with true early exit. Same-session 2-order crossed live A/B on 1x RTX 3090 (`Qwen4-35B-A3B-TQX_M`, `256/256` resident, `21.8 GB` PLE, native MTP, `--context 65536 --no-auto-draft`, greedy `T=0`, `24/24` identical outputs): `--np 1` 5-prompt decode `277.79 -> 284.99 tok/s` mean (`+2.59%`, median `+2.62%`: code `+2.62%`, math `+2.87%`, json `+2.85%`, prose `+2.44%`, 4K `+1.93%`, short/4K prefill `-3.7%` to `-6.3%`, `+424 MiB` VRAM for Q6_K `token_embd`), `--np 2` concurrent decode `351.28 -> 359.78 tok/s` median (`+2.42%`, mean `+2.47%`), and `19.3K`-token prefill `5,336.2 -> 5,545.7 tok/s` (`+3.93%`, `-136.7 ms`) with cached QSA+MTP decode `258.82 -> 264.45 tok/s` median (`+2.18%`, mean `+2.23%`). All GPU embedding, PLE, full-step, MTP, and multi-sequence outputs are bit-identical (`memcmp == 0`) to the host-gather path. (#528, @fdematos; numbers reported by the contributor)

### Faster
- **Qwen4-35B reads long prompts faster on NVIDIA cards**: the recurrent layer advances 16 tokens a step (#674, `--exact on` keeps the
  token-by-token rule), and IQ4_XS and Q4_K experts are unpacked faster, with the same results bit for bit (#678).
- **Qwen4-35B TQX files write faster**: dense TQT matrices are read once for up to 8 rows (#531), and the expert, mixer and recurrent steps
  are shorter (#566).
- **Qwen4-35B on 16 GB cards: long chats** keep their speed, and a follow-up question starts sooner (#692, #601, #602).
- **Long prompts stay on the card**: a smaller step is used before expert memory is lent (#680, by @Scapsters in #585; above 16,896 tokens
  only with `--exact off` and no kept chat), a long prompt that
  misses the memory by a little moves only the pages it needs (#560), and long chats keep their expert slots (#540).
- **A long chat with many messages is read again in large pieces** with `--turn-chunks exact` (#595).
- **NemoChonk Nano reads prompts faster on two RTX 3090** (#563). NemoChonk reading changes by @BBQ30 (#607). Experts are loaded ahead while it
  writes (#608, #645).
- **NemoChonk, DeepSeek-V4.1, EXL3 and FITQ 2.0** by @fdematos: prompt processing, decoding and expert loading (#535 merged as #588, #537, #544, #545, #558,
  #565, #568, #570, #571, #581, #583, #586, #587, #591, #593, #599, #604, #619, #620, #651, #652, #654, #655, #656, #657, #658).
- EXL3 reads its fractional codes faster and joins small groups of experts (#646).
- **Muse** drafts less when drafts are rarely right (#600), and small steps use the whole card on a Tesla V100 (#641).
- The expert tier in system memory warms up faster and grows when memory is free (#598).

### Fixed
- **Muse: a follow-up question no longer reads the whole chat again** (#684). On by default for one conversation on one NVIDIA card, not
  with `--exact strict`.
- **Muse with tools and thinking off** thinks at its lowest level now, not at its highest (#572).
- **Qwen4-35B on a PC with little free RAM: answers after the first long prompt were garbage** (#668, Refs #667). 3.8.0 has the fault too.
- **WSL 2:** a refused block of pinned memory no longer stops the server (#584), and a stray `close(0)` no longer cuts off a client (#576).
- **Tool calls, all formats** (#573): a finished call always reaches the client, also when a closing tag or brace is missing. A call cut by the
  token limit, a `stop` text or full K/V memory is never sent as a call; when the token limit cut it, its text stays in the answer (#648).
  With DeepSeek, a cut block of calls gives none of them, also not the finished ones.
  `/v1/messages` gives `stop_reason: "max_tokens"` when the token limit cut the reply. Behaviour change: with Qwen, `stop: ["</function>"]` gives no call any more.
- **Requests with tools and `max_tokens` above 2,048** keep up to half of the limit for the answer and its calls (#638, not with Muse).
- **`--kv-compact`:** a chat that comes back no longer reads another chat's compacted blocks (#539).
- **`--exact on` with a DFlash2 drafter** could copy more drafts at once than it allows (#566).
- **`--exact off`: writing with a drafter agrees with plain writing** for Flash-Next (#660), and MXFP8 prompt reading gives the same result
  every time on the DGX Spark and RTX 50 cards (#681).
- **Several users:** a long prompt beside a running reply gets its RAM first (#575), expert banks are sized to the free memory after a long
  prompt (#567), long prompts are answered on a nearly full card (#552), and DFlash2 is no longer dropped when a desktop uses the card (#612).
- **NemoChonk:** FITQ 2.0 `fq6` matrices, such as the output head of Flash 422B, were read with a wrong rule (#569); the DGX Spark agrees with
  the other cards (#547); a separate MTP file works again on one GPU (#550); less RAM is pinned when most experts are in VRAM (#551); EXL3
  folders with another row order no longer give garbage (#553); in prompts read in chunks, the text no longer depends on the
  prompt cache setting at turn boundaries (#609);
  experts read from the drive are placed the same way every time (#594, by @fdematos).
- **MXFP8 and the small IQ formats:** MXFP8 gives bit-identical results for batch widths 1 to 16, and very small IQ scales no longer bias
  the decoded weights (#579, by @fdematos).
- **Qwen4-35B:** the default thinking effort is `high`, as in the model (#653); empty or mistyped settings keep their defaults (#677);
  drafts have the same length on all cards with `--split layer` (#616).
- **Mac:** a Qwen4 GGUF starts again without extra options, with `tqserve` (#695) and with `tqllm serve` (#696, found by @fdematos). 3.8.0
  ended with `bad safetensors header` after loading the model.
- **`--fit`** keeps the experts in system memory at a shorter context instead of reading from the drive (#597).
- **`cached_tokens` in usage** is what was really reused (#564).
- **Damaged model, tokenizer, state and drafter files** are refused with a message (#556, #562).
- A GPU this build has no code for is refused before the model loads (#540). Shutdown releases waiting callers (#557).
- Flash-Next counts its MXFP8 buffers in the memory plan (#647). A failed request in the one-token engines leaves nothing behind (#580).
- DeepSeek-V4.1 loads and frees experts in the same order every time (#611, #618).
- A start line says when the word table or per-layer table cannot be read on the card (#630).
- pplx-embed gives the same vectors for any batch size (#603). Muse agrees between cards with `--exact on` (#637).
- Monitor page: a click on a request is not lost when the table redraws (#669).

### For contributors
- The engine interface has one way to work between requests, and LoRA, weight views and prompt pieces are optional abilities (#532). Gemma 4,
  Nanbeige4 and Nemotron-H share one request loop (#541).
- Copies of small kernels, top-K, vision helpers and device buffers are gone (#534, #548, #635, #636, #644, #662, #676).
- Tools show which CUDA kernels changed between two builds and which tests run them (#533); the automatic checks are faster (#596, #675)
  and wait for a macOS machine (#671).
- More and stricter tests and gates (#546, #561, #577, #610, #629, #639, #661, #683, #685, #693). Dead code removed (#631), one helper for
  environment settings (#605, #640), and the Qwen3.5 conversation state has its own file (#643).
- The contributor guides describe the new structure (#679).

## 3.8.0 (2026-12-25)

### New
- **NemoChonk HostTier & `O_DIRECT`: non-temporal bounce copies (`os::copy_nontemporal`), `/proc/buddyinfo`-guided 2 MiB THP, and exact per-rank attach reserve.** Adds a 64B cache-line-aligned AVX2 non-temporal streaming copy (`os::copy_nontemporal`, runtime CPUID/XGETBV detection, `sfence` visibility, overlap fallback) opted in on cold-destination `O_DIRECT` HostTier/DMA writes (`read_direct_at(..., /*nontemporal=*/true)` in `hf_folder.cpp`, keeping hot `thread_local` scratch callers temporal), eliminating DDR4 write-allocate (RFO) and L3 cache pollution during concurrent AVX2 CPU-lane execution (`withdisk` CPU latency `-10.1%` Rank 0 / `-9.2%` Rank 1). Also widens sync-defrag THP eligibility with `/proc/buddyinfo` pinnable-zone (`DMA32`/`Normal`/`HighMem`) order-9+ checks alongside `avail >= host_ram / 2` (with `hpage_pmd_size` validation, fail-closed `defrag` parsing, and `MADV_NOHUGEPAGE` on declined chunks only under `defrag=[always]`; `AnonHugePages` `33.0 -> 43.0-44.5 GiB`, `+10.0` to `+11.5 GiB` with zero swap growth), trims glibc load heaps before `MemAvailable` measurement, and exposes exact `TpComm::local_downstream()` so final local ranks keep `max(reserve_bytes, 2.5 GiB * local_ranks)` instead of reserving downstream padding (`+1.0` to `+1.5 GiB` Rank 1 HostTier on 2x RTX 3090, `0` mid-run rebalances). Same-session 2-order crossed A/B on 2x RTX 3090 (`NemoChonk-Flash-422B-A24B-Preview-FITQ2-3.5bpw`, `--split layer --context 400000 --np 1 --prompt-cache on`, Ryzen 9 5950X, 128 GiB DDR4, 5-prompt suite): all-5 decode `19.52 -> 20.29 tok/s` (`+3.98%`, `-2.58s`; O1 `+5.70%`, O2 `+2.29%`), warm decode (P2-5) `22.27 -> 23.26 tok/s` (`+4.42%`, `-1.98s`; O1 `+6.88%`, O2 `+2.00%`; `5-12k-dsa` `+9.58%`), and `6K/12K/28K` prefill `617.3 -> 619.5 tok/s` (`+0.37%`, 3/3 bit-identical). Arithmetic is 100% bit-identical; on live multi-rank partial-VRAM decode, attaching +2 extra Rank 1 HostTier chunks changes which experts qualify for background GPU/CPU async promotion (which can differ by `<= 1 BF16 ULP` on occasional borderline greedy tokens). (@fdematos; numbers reported by the contributor)
- **NemoChonk FITQ 2.0 decode: AVX2 `cpu_fitq2` L1i/L1d & wave scheduling, fused `rot_out=1` `lm_head` MMA, and 4-CTA/SM routed expert kernels.** Rewrites the AVX2 `fq3p5`/`fq5`/`fq6` `cpu_fitq2` inner loop into a 3-op `vpsllvd` coarse unpack + single-loop `RtPrefetch` kernel (`50.5 -> 11.6 KiB`, `4.3x` smaller to fit inside 32 KiB L1i), adds `+64 B` stride padding for `M >= 3` to eliminate 4 KiB store-to-load aliasing, and widens fused wave scheduling via `fitq2_plan_fused_experts()` (`48.4 GB/s` cold RAM at `m=1 ne=16` = `90.6%` DDR4 peak, `25.3 -> 46.3 GB/s` `+83%` at `m=4 ne=16` on 16-core Ryzen 9 5950X). On CUDA, centralizes pure FITQ 2.0 split-K/workspace rules in `fitq_rules.hpp`, adds paired dual-tile weight decoding (`WarpTileDecoder::decode_tile_pair()`), fuses the `splits == 1 && rot_out == 1` epilogue directly into `fitq2_mma8_k<Code, true>` (zero intermediate `accum` HBM traffic for `lm_head` `fq6`: `1.296 ms`, `855 GB/s` on RTX 3090), raises routed decode/dedup kernels to 4 CTAs/SM (`__launch_bounds__(256, 4)`, `REG:64`, `0` inner-loop spills), and enables `splits = 2` for large-K short-N routed down (`cols >= 4096 && rows <= 2048`: `0.237 -> 0.100 ms`, `2.37x` at `579.4 GB/s`; routed up `0.160 -> 0.102 ms`, `1.57x` at `570.4 GB/s`). Same-session 2-order crossed A/B on 2x RTX 3090 (`NemoChonk-Flash-422B-A24B-Preview-FITQ2-3.5bpw`, `--split layer --context 400000 --np 1 --prompt-cache on`, Ryzen 9 5950X, 128 GiB DDR4, 5-prompt suite): all-5 aggregate decode `18.54 -> 20.02 tok/s` (`+7.98%`, O1 `18.78 -> 19.57`, O2 `18.28 -> 20.49`), warm decode (P2-5) `21.34 -> 23.29 tok/s` (`+9.10%`, O1 `21.50 -> 22.64`, O2 `21.15 -> 23.96`; up to `+15.87%` C++ and `+11.90%` prose), with GPU `route_w` `-16.3%/tok`, Rank 1 MTP `-8.5%/tok`, and CPU `cpu_ram` `-5.1%/tok`. All CUDA dense/routed kernels and `cpu_fitq2` `1t` / fused / N-band paths are bit-identical to prior kernels across all codes, alignments, and output modes; on live partial-VRAM decode, `ne` wave-plan changes on `cpu_fitq2` and `splits = 2` routed-down FP32 reduction order stay within `<= 1 BF16 ULP` and can change occasional borderline greedy tokens. (@fdematos; numbers reported by the contributor)
- **NemoChonk FITQ 2.0 prefill: dense mixer fusion, fused `clamped_relu_sqr` A8 activation, zero-copy strided GDP prefill, and pipelined multi-pass super-windows.** Concatenates compatible FITQ 2.0 dense projections at load time (`try_concat_fitq2_dense_payloads`, fusing `gdp_qkvg_fused`, `dsa_qkv_fused`, and `moe_pre_fused`, freeing ~30 MiB/GPU of duplicate headers for expert banks), feeds `gdp_qkvg_fused` straight into strided `gdp_conv1d_silu` (`FixedK=4`, `STACK:0`) + `gdp_recurrence_mamba2` without `split_4_f32`, fuses `clamped_relu_sqr` directly into `v2_activate_block128` for dense shared/FFN down and routed expert down (`ClampedReluSqrF16` preserving exact FP16 intermediate rounding, warp-uniform zero-block skip, and `v2_check_slot` warp reduction), and replaces serial multi-pass super-window chunks with balanced GPU-pipelined passes (`nemochonk_plan_super_passes`, single `NemoChonkSuperWork` allocation, `local_warm` cold-prompt guard, per-pass `nvme_rank_turn` reset, and multi-pass `cpu_pf_threads` throttling). Same-session 2-order crossed A/B vs `#511` (`a7f79216`) on 2x RTX 3090 (`NemoChonk-Flash-422B-A24B-Preview-FITQ2-3.5bpw`, `--split layer --context 400000 --np 1 --prompt-cache on`, Ryzen 9 5950X, 128 GiB DDR4, greedy): `6,360` tok cold `264.8 -> 267.1 tok/s` (`+0.87%`), `12,997` tok warm `796.6 -> 786.3 tok/s` (`-1.29%`, O2 `+1.51%` at matched R1 chunks), `30,061` tok warm `988.8 -> 1,033.2 tok/s` (`+4.49%`, `-1.31s`), `49,022` tok multi-pass `942.6 -> 1,183.1 tok/s` (`+25.51%`, `-10.57s`), total `98,440` tok `802.0 -> 887.9 tok/s` (`+10.71%`, `-11.87s`, combined wall `-11.01s / -8.55%`) with `4/4` bit-identical greedy outputs across both orders (plus cold-28K single-prompt `passes=1` at `816.4 tok/s`, bit-identical; warm decode bonus `21.47 -> 22.26 tok/s`, `+3.67%`). Fused `clamped_relu_sqr` and strided GDP prefill are bitwise-identical to unfused kernels; FITQ 2.0 dense mixer fusion can differ by `<= 1 ULP` in `n <= 8` decode because concatenated row counts switch `fitq2_mma8_k` from split-K (`splits=2..8`) to fused `splits=1` and reclaim `+30 MiB`/GPU for expert banks. (@fdematos; numbers reported by the contributor)
- **NemoChonk super-window prefill: full-duplex `d2h_stream`, arena-backed `whole_a8`, and half-warp `B=16` GDP prefill.** Adds a persistent non-blocking `d2h_stream` for Pass A D2H stream and latent transfers (overlapping PCIe H2D/D2H, eliminating host `flush_h_out` busy-spins via GPU-side event fences, overlapping `h_lat_h` D2H behind FITQ 2.0 `act_a8`, and skipping final-layer `project_moe_pre`/routing/D2H on `skip_final_moe`), backs `whole_a8` directly in `dev_arena_mem` (`arena_a8`) to reclaim `whole_lat_h`/`d_batch_xh` VRAM and size `d_lat_h_stage` strictly to active CPU-stage slots, and replaces the GDP prefill recurrence with a bank-conflict-free half-warp `B=16, CTA_COLS=32` SMEM kernel (`gdp_recurrence_128x64_smem_prefill_k`, `48` regs, `0` spills, `41,216 B` SMEM on `sm_86`; `0` spills on `sm_70`/`sm_75`; `1.569 -> 0.494 ms` = `3.17x` isolated on RTX 3090 Flash `H=40 n=512`) plus a 2D-grid `gdp_rmsnorm_64_inplace_k` (`22` regs, `0` barriers). Same-session 2-order crossed A/B vs `main` (`b5a06694`) on 2x RTX 3090 (`NemoChonk-Flash-422B-A24B-Preview-FITQ2-3.5bpw`, `--split layer --context 400000 --np 1 --prompt-cache on`, Ryzen 9 5950X, 128 GiB DDR4, greedy): `6,360` tok cold `266.7 -> 270.3 tok/s` (`+1.35%`, `-0.32s`), `12,997` tok warm `700.8 -> 799.6 tok/s` (`+14.10%`, `-2.29s`), `30,061` tok warm `810.5 -> 987.5 tok/s` (`+21.83%`, `-6.65s`, Rank 1 Pass A `-5.00s`), combined warm `12K+30K` `774.0 -> 922.1 tok/s` (`+19.14%`, `-8.94s`), all-3 aggregate `621.8 -> 703.7 tok/s` (`+13.18%`, `-9.25s`), with `12/12` bit-identical greedy outputs across both orders (`sha_all_eq=True`). Half-warp GDP prefill is bit-identical to the scalar reference across all tested lengths, clamps, NaN/alignment edges, and `R=2`. (@fdematos; numbers reported by the contributor)
- **DeepSeek-V4.1 (NVIDIA RTX 30 / 40 / 50): INT8 Tensor Core dense prefill (`--prefill-int8 on|off`).** Routes quantized dense prefill projections (`qa`, `kv`, `qb`, grouped strided-batched `oa`, fused `oa -> ob`, `shared_gate`, and `shared_up`) onto cuBLASLt `CUBLAS_COMPUTE_32I` (`Int8Gemm`) via direct `dequant_i8` (EXL3, K6T, FQ4, TQT/TQV) or slabbed `dequant_rows_h` -> `int8_quant_rows` (GGUF K-quants / Q8_0), sharing a single 32 MiB cuBLAS/cuBLASLt workspace, aliasing `dequant_half` for on-the-fly INT8 weights, and halving super-prefill `layer_dq` cache size (`shared_down`, `router`, `hc_*_fn`, `compressor`, `ik`/`iw`/`iq`, `engram`, and `head` stay FP16/FP32 for accuracy; default ON on `Int8Gemm::default_on()` GPUs for direct-INT8 formats without a native fused GEMM such as EXL3, and opt-in via `--prefill-int8 on` for GGUF K-quant / IQ files where the gain is smaller than the KLD trade-off; pass `--prefill-int8 off` for FP16). Same-session 2-order crossed live A/B on 2x RTX 3090 (`DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw -md`, `--split layer`, `--context 185000`, `TQLLM_HOST_TIER=84`): `179,044`-token prefill `1,417.9 -> 1,563.4 tok/s` (`+10.27%`, `-11.76s`), `51,001`-token prefill `1,087.3 -> 1,194.6 tok/s` (`+9.87%`, `-4.21s`), `11,955`-token warm prefill `699.5 -> 736.1 tok/s` (`+5.24%`, `-0.86s`), `3,992`-token warm prefill `425.2 -> 438.3 tok/s` (`+3.08%`, cold+warm `+2.46%`), with `12/12` matching live greedy outputs. Noise-free GPU-only WikiText-2 KLD vs FP16 prefill (`DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw`, `moe_cpu_threads:0`): `4K` window prefill (512 pos) mean KLD `0.00661` (`median 0.00082`, top-1 `97.07%`, top-5 `100.0%`, `0/342` `>=0.90` flips); `9K` super-prefill (256 pos) mean KLD `0.00701` (`median 0.00217`, top-1 `96.88%`, top-5 `99.61%`, `0/117` `>=0.90` flips). Short prompts, decode (`T = 1` / verify), GGUF files in default mode, and `--prefill-int8 off` remain bit-identical to FP16; long-prompt EXL3 greedy text on RTX 30 / 40 / 50 can differ slightly from 3.7.0 due to per-row/per-token INT8 prefill quantization. (@fdematos; numbers reported by the contributor)
- **X3 (EXL3) routed-expert deduplication (`expert_matvec_dedup` / `expert_matvec_dedup2`) and faster `n = 1` decode dispatch.** Implements device-built `dmap` routed-expert lists (`xw_dmap_build_k`, `has_expert_dedup() = true` gated on `sm_80+` MMA) with active-column `nv` packing, raises `XW_MOE_MAX_PARTS` to `128` for paired wide verify (`n = 8, K = 8`) while keeping a compact 16-part `XwPmoeList` (`1,552 B`, `8x` smaller H2D transfer and static SMEM on prompt lists), supports independent `ya` / `yb` paired outputs, retires captured `sc.moe_*` scratch safely with pre-commit dynamic SMEM preflight, uses block-shared fault accumulation (`atomicMax` + single aligned store), parallelizes `n = 1` list building (`xw_moe_build_k`), adds zero-SMEM `O(1)` `n = 1` `had_in` / `out` kernels (`256 B` SMEM for `n > 1`), and compacts `XwGemvPart` (`40 -> 32 B`) with uniform `rows`/`kparts`/`ipp` in the list header. Enables X3 dedup across DeepSeek-V4.1 / DSpark (with zero-allocation hit-first `ds41_fill_verify_dedup_maps` in `run_verify_moe_routed` and `run_moe_cpu_lane`), NemoChonk EXL3, GLM-5-Next, Qwen4 / Flash-Next (with `A <= 1024` guard), and MiniMax M3 (removing per-layer host `dmap` syncs), plus adds missing `PluginPatch` dedup overrides and `Mat::fmt` unwrapping. Isolated RTX 3090 microbenchmarks (`0` bit diffs): `n = 1` decode `-1.3%` to `-4.1%` across `KH = 5/6`; verify `dedup2` beats `paired` by `1.01x-1.07x` and `unpaired` by up to `1.12x` on DS41 (`KH = 6`) and `1.20x-1.24x` on DSpark (`KH = 8`). Identical-work `ds41_prof` on 2x RTX 3090 (`DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw -md`, `--split layer`, `moe_cpu_threads:0`, 82 identical decode/verify steps, `exact_match = True`): Rank 0 (`KH = 6`) `expert` `n = 1` `-2.2%`, `n >= 2` `-7.7%`, `n >= 4` `-12.0%`; Rank 1 (`KH = 5`) `n = 1` `-1.8%`, `n >= 2` `-8.1%`, `n >= 4` `-13.8%` (end-to-end tok/s gain on partial-VRAM 2x 3090 with CPU lane active is small because GPU `expert` is mostly overlapped behind host-tier/NVMe work; full-VRAM / high-residency EXL3 setups see the direct MoE reduction). Bit-identical to `main` across all single-token and multi-token verify paths (`0` bit diffs). (@fdematos; numbers reported by the contributor)
- **NemoChonk FITQ 2.0 prefill: sm_80+ cooperative 128x128 SMEM-weight MMA (`fq3p5`/`fq5`/`fq6`) and 32K super-window Pass B CPU-lane + wave overlap.** Adds a 512-thread (`128x128`) cooperative SMEM-weight A8 MMA kernel (`fitq2_mma128_fused_k` for dense `n >= 64` and `fitq2_expert_prefill128_k` for grouped experts averaging `>= 48` tokens per 128-col tile on `sm_80+`, guarded to `REG:4 STACK:0` on `< sm_80`), using `cp.async.cg.16` + `cp.async.ca.4`, XOR-swizzled activation staging, `ldmatrix.x4`, shared `step`/`qsum` folding, and a two-pass 64-col fused epilogue (`STACK:0` on all codes). On RTX 3090, dense `fq5` (`15360x5632`, `n=512`) doubles from `44.7 -> 98.5 TFLOPS` (`1.981 -> 0.899 ms`, `2.20x`), and grouped `fq3p5` (`7168x1536`, `A=4096`) rises to `63.3-81.0 TFLOPS`. Also enables super-window Pass B CPU-lane offload up to `W = 32768` with sparse active-token compaction in `HostTierCpuExec::start_async_f16` (bounding `async_x_f32_` and format `kq_x_` caches to active rows) and multi-rank headroom budgeting in `NemoChonkSuperWork::allocate`, plus overlapping `StagedWaves::begin()` behind VRAM-resident `run_res_lot()`. Same-session 2-order crossed A/B on 2x RTX 3090 (`NemoChonk-Flash-422B-A24B-Preview-FITQ2-3.5bpw`, `--split layer --context 400000 --np 1 --prompt-cache on`, Ryzen 9 5950X, 128 GiB DDR4, greedy): `6,360` tok cold `257.1 -> 266.7 tok/s` (`+3.73%`), `12,997` tok warm `558.7 -> 707.7 tok/s` (`+26.68%`, `-4.90s`), `30,061` tok warm `585.1 -> 810.1 tok/s` (`+38.47%`, `-14.27s`), combined warm `12K+30K` `576.8 -> 776.2 tok/s` (`+34.57%`, `-19.17s`), all-3 aggregate `497.3 -> 623.0 tok/s` (`+25.30%`, `-20.06s`), with `6/6` identical greedy outputs (`det=True/True`, `eq_bn=True`). The 128x128 dense and grouped kernels are bit-identical to the 32-col kernels across all codes, output modes, and alignment paths; on `W > 16384` super-windows, offloading light RAM-resident experts to `cpu_fitq2` can differ within `<= 1 BF16 ULP` on borderline tokens. (#505, figures reported by @fdematos.)
- **NemoChonk FITQ 2.0 decode: HostTier class coalescing/deficit caps, 2 MiB THP chunk trimming, MTP VRAM spread, and K-sliced AVX2 CPU lane.** Coalesces heterogeneous pruned FITQ 2.0 HostTier size classes (`>= 5` distinct sizes within `1.18x`) with water-filling deficit caps and 2 MiB THP tail-slack trimming (eliminating small-layer RAM over-allocation while keeping exact `layer_bytes_` payload accounting and zero regressions on uncapped DS41/Qwen4/MXFP4/EXL3 layouts), raises `nemochonk_mtp_vram_spread(true)` (`3.4 -> 3.75`, `+25` MTP VRAM slots on 422B), adds K-sliced AVX2/scalar `cpu_fitq2` Stage 1 & Stage 3 execution with AVX2 reduction + `fused_idx` routing for balanced decode batches, and adds same-socket L3/CCD thread pinning and partial-worker `active_bg` wakeup in `HostTierCpuExec`. Same-session 2-order crossed A/B on 2x RTX 3090 (`NemoChonk-Flash-422B-A24B-Preview-FITQ2-3.5bpw`, `--split layer --context 400000 --np 1 --prompt-cache on`, Ryzen 9 5950X, 128 GiB DDR4, 5-prompt suite): all-5 decode `17.47 -> 18.81 tok/s` (`+7.65%`), warm decode `19.94 -> 21.36 tok/s` (`+7.15%`, up to `+9.84%` prose and `+6.09%` code), Rank 0 NVMe decode misses `-22.9%` (`7,957 -> 6,134`, `88.0% -> 89.8%` hits, `-19.8 GiB` total cluster NVMe I/O), and `cpu_fitq2` single-expert `disk_exec` `-18.3%` (Rank 0) / `-13.2%` (Rank 1). `1t`, fused, and N-band `cpu_fitq2` paths remain bit-identical; multi-threaded K-sliced `cpu_fitq2` is bit-deterministic at fixed `(ne, threads)` within `<= 1 BF16 ULP` of `1t`, so occasional borderline greedy tokens in live partial-VRAM decode can differ from PR #497. (#504, figures reported by @fdematos.)
- **NemoChonk: native FITQ 2.0 support (`fq3p5`/`fq5`/`fq6`), embedded `config.json` Pixtral vision, and FITQ 2.0 / vision performance improvements.** Adds streaming `fitq_manifest.json` v2 loading, native CUDA dense/dedup/grouped A8 MMA kernels (`44.7 TFLOPS` dense `fq5`, `47.4 TFLOPS` grouped `fq3p5` on RTX 3090), AVX2 CPU-lane `cpu_fitq2` kernels (`42.2-42.4 GB/s` calibrated on 16-core Ryzen 9 5950X, bit-exact with scalar and codec reference), heterogeneous per-layer `ff_exp`, 12-part `O_DIRECT` expert streaming, partial-VRAM per-layer CUDA graphs, `SuffixCopy` fallback under MTP, 8-token-per-CTA Flash DSA verify scoring, and embedded Pixtral BF16 vision loading for `config.json`-only HF folders with FlashAttention-2 BF16 MMA and 4-thread `O_DIRECT` layer streaming. On 2x RTX 3090 (`NemoChonk-Flash-422B-A24B-Preview-FITQ2-3.5bpw`, `--split layer --context 400000`, no `--mmproj`, greedy): reclaims `815 MiB` of permanent GPU scratch across both cards (`+789 MiB` expert banks), cuts embedded vision encode overhead `16.44 -> 0.92 s` (`17.9x`) and end-to-end vision wall time `37.31 -> 20.28 s` (`-45.6%`), reaches `435.6 tok/s` (`6K`) / `576.4 tok/s` (`28K`) prefill and `18-22 tok/s` decode with native MTP. FITQ 1.0 and existing non-FITQ2 models are unchanged; embedded vision matches the FP32 CPU oracle within BF16/FP16 tolerance (`max_abs < 2e-2`), and non-FITQ2 partial-VRAM layer-graph decode matches eager mode bit-for-bit. (#497, figures reported by @fdematos.)
- **DeepSeek-V4.1 (NVIDIA sm_80+): faster long-context Tensor Core indexer scoring and selection.** Splits the pre-dequantized FP16 indexer into specialized unmasked (exact 48 KB XOR-swizzled 2-CTAs/SM, 2-stage `cp.async`, L2-friendly swapped grid, up to 2,048 keys/CTA) and masked (128-block shared compaction with lazy `iq_s` load, 0 B static SMEM, optional `-inf` write skip with on-the-fly fallback masking in `k_idx_topk`) kernels, adds vectorized `float4` block-max reduction in `k_idx_cand_blocks`, and reuses `cand_blk_out` directly in `k_idx_topk` on candidate-source layers when `cand_top_k_blocks > top_k` and `<= 2048`. Isolated RTX 3090 microbenchmarks (`diffs = 0`): unmasked scoring `1.39x` to `1.52x` (up to `68.3 TFLOPS`), masked scoring `3.59x` to `4.79x`. Same-session 2-order crossed live A/B on 2x RTX 3090 (`DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw -md`, `--split layer`, `--context 185000`, `TQLLM_HOST_TIER=84`): `179,044`-token prefill `1,408.9 -> 1,469.6 tok/s` (`+4.31%`, `-5.25s`, `attn_pre` `-19.2%` Rank 0 / `-46.3%` Rank 1), `51,001`-token prefill `1,082.9 -> 1,097.8 tok/s` (`+1.38%`, `-0.64s`), `11,955`-token warm prefill `698.4 -> 700.7 tok/s` (`+0.33%`), `3,992`-token prefill `283.3 -> 284.1 tok/s` (`+0.26%`). Outputs (`cand_blk_out`, `topk_ids`, `topk_counts`, logits, and greedy text) are bit-identical to `main`. (#502, figures reported by @fdematos. My own run with a prompt of 132,729 tokens: +2.7 %.)
- **Muse-Glimmer-1.5: sparse attention with a trained indexer** (`--qsa-from N`, opt-in, approximate, #324). Decode steps past N keys
  attend the 4,092 positions the indexer picks in each global layer instead of the whole cache. It works with and without the DFlash2
  drafter, draft trees included; the drafter does not change the text.
  The memory plan counts the search index (about 0.6 GB at 256K), so a 16 GB card moves the word table to system memory when it is needed.
- **Qwen4-35B reads prompts faster on NVIDIA cards** (#487). The IQ4_XS experts' gate, up and activation steps run as one kernel, the
  linear-attention layers read two keys per step, and the routing of borrowed expert layers stays on the GPU instead of going through the
  host once per layer. With `--exact on` the text is identical.
- **Qwen4-35B on 16 GB cards: DFlash2 also works with `--np` above 1** (#488), when only part of the experts fits on the card (not together
  with `--mmproj`). With `--np` above 1 it does not load by itself: give it with
  `-md FILE --drafter dflash2`. The next message of a long chat can start later with it.
- **Qwen4-35B files for 8 GB cards** (#523). The experts of one layer can be stored at up to three rates, down to 1 bit per weight (new FNT
  types 343 to 346, `docs/reference/formats.md`). Each expert gets a slot of its own size, so more experts fit on the card. TQT is
  read for the dense matrices of Qwen4 MoE files. CUDA only; the other engines refuse such a file with a message.
- **New model file: Qwen4-35B TQX_mini**, 7.82 GiB without the draft layer, for 8 GB NVIDIA cards ([guide](docs/models/qwen4-35b-a3b.md)).
- **Qwen4-35B with several users: warm chats keep the experts on the card** (#488). The memory plan counts a shared `--context` once, no
  longer reserves the drafter's room twice, counts only new rows when a chat continues, and moves the longest idle chat out before it
  shrinks the expert bank.
- **Qwen4-35B on a Mac: `--kv q8` keeps the chat memory in 8 bits** (#499), for less memory and faster decoding in long chats. It is chosen
  automatically only when memory is tight. Answers differ a little more from the reference at 32K and above; the default (BF16) is unchanged.
- **Partial-RAM host expert tier (`HostTierIndex`, DeepSeek-V4.1 and NemoChonk): W-TinyLFU decode admission window and widened LRU-tail victim sampling.** Adds a 10% LRU admission window (active when `frequency_admission` is enabled and a size class has `>= 20` blocks) so same-turn decode bursts hit in pinned RAM on their second use and duel Main's coldest LRU-tail victim (`wf >= mf && (wf >= 2 || mf == 0)`) for promotion without copying bytes, keeps 1-shot scans out of Main (exempting probationary window blocks from the `min_freq = 4` decode floor), and widens Main's LRU-tail victim scan from `48` to `clamp(active() / 4, 48, 1024)` with `freq == 0` early-exit. Same-session crossed-order live decode on 2x RTX 3090 (`DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw -md`, `--split layer`, `--context 16384`, `TQLLM_HOST_TIER=auto`, 10-prompt greedy+sampled mix, 0 extra RAM, `majflt = 0`): aggregate throughput `19.94 -> 20.54 tok/s` (`+3.04%` overall; late turns `4..10` `20.24 -> 21.01 tok/s`, `+3.78%` agg / `+4.24%` median; cold turn `15.90 -> 16.75 tok/s`, `+5.33%`) with `-11.0%` total NVMe misses (`-13.8%` on late turns: Rank 0 `-15.0%`, Rank 1 `-11.6%`, `-18.3 GB` NVMe reads/run). No math kernels or weight layouts change; full-VRAM and full-RAM runs (`frequency_admission == false`, i.e., `>= 95%` HostTier or `>= 98%` combined VRAM+HostTier on DeepSeek-V4.1, and `>= 85%` combined on NemoChonk) are bit-identical, while partial-RAM / scan-guarded runs can differ slightly in greedy text from 3.7.0 because changed HostTier residency alters CPU-lane vs GPU-scratch routing, EXL3 CPU batch size `b_ne`, and VRAM promotions. (#498, figures reported by @fdematos.)
- **Qwen4-35B on a Mac: faster long-context sparse attention decode (`8K` to `64K`).** Scores QSA blocks with the M5 matrix unit using a 2-half query split (22-bit precision, single pass over block keys) and selects the top 512 blocks with a bit-exact 11+11+9-bit early-exit radix pass. On M5 Pro 48 GB: 64K 198.2 -> 203.7 tok/s (+2.8%, 5-prompt mean 134.6 -> 138.9 tok/s +3.2%, 5-repeat median 151.9 -> 155.7 tok/s +2.5%), 10-turn chat mean 137.5 -> 146.5 tok/s (+6.6%), 8K 5-repeat median 275.8 -> 278.7 tok/s (+1.1%), peak memory unchanged at 24.0 GB; greedy text can differ slightly on multi-turn chats due to matrix-unit accumulation order in block scoring (KL improves across 3.5K, 6K, and 10K).
- **DeepSeek-V4.1: balanced multi-pass super-prefill, dense `layer_dq` VRAM priority, and single pre-dequantization for heavy routed experts.** When a long prompt requires multiple super-window passes (`total > agreed`), balances each pass to `ceil(n_sub / n_passes) * win_cap` while preserving DSpark's last-sub-window invariant across passes (`ds41_balanced_super_cap_for_dspark`), prioritizes the reusable dense attention weight cache (`layer_dq`) ahead of `cand_vram` in both VRAM planning and `cudaMalloc` order, and dequantizes heavy routed experts (`> 4096` assignments in a pass) once into existing `dequant_half` (`0` extra VRAM) across slices while skipping grouped-metadata allocation on pure-cuBLAS slices. Same-session crossed-order A/B on 2x RTX 3090 (`DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw -md`, `--split layer`, `--context 185000`, `TQLLM_HOST_TIER=84`): `140,507`-token prefill `1,295.6 -> 1,374.7 tok/s` (`+6.1%`, `-6.24s`), `179,044`-token prefill `1,405.9 -> 1,417.9 tok/s` (`+0.85%`, `-1.08s`, `-1.15 GiB/GPU` super-window VRAM, `0` vs `8-9` HostTier chunks detached on Rank 1, `-9.2 GB` NVMe reads). Non-super prefills with `<= 4096` assignments per expert are bit-identical; greedy output on multi-pass super-prefills or `> 4096`-assignment experts can differ slightly from 3.7.0 because balanced pass boundaries and trailing heavy-expert slices change which assignments run FP16 cuBLAS vs grouped INT8/BF16 kernels. (#490, figures reported by @fdematos.)
- **Qwen4-35B on a Mac: faster MXFP4 decoding across all prompt lengths.** Packs E8M0 scales as 1 byte on NAX matrices, decodes Hyper-Connections in native FP16 after normalizing once per stream, and splits exact attention across 16 threadgroups with shared QK^T weights. On M5 Pro 48 GB (5-repeat medians): short code 191.3 -> 195.4 tok/s (+2.1%), short chat 133.3 -> 135.2 tok/s (+1.4%), 8K 152.1 -> 153.9 tok/s (+1.2%); 4K 243.2 -> 247.0, 32K 197.8 -> 199.8, 64K 194.4 -> 197.3 tok/s; peak memory stays 24.0 GB and greedy output is identical.
- **`--kv-unified` works with Qwen4-35B-A3B files too:** with `--np N` all users share one `--context`, so one long chat fits beside
  several short ones. Each engine now says itself whether it can do this; the check no longer looks at the file name.
- **NemoChonk with top-p / top-k writes faster when it drafts with MTP:** the confidence of a drafted token is computed on the GPU instead of
  summing the whole vocabulary on the CPU, and the CPU scans of the vocabulary run in blocks. NemoChonk-Nano-95B `TQ_Compact` on two RTX 3090:
  `105 -> 126 tok/s`, same text.
- **Exact host top-p / top-k sampling (`sample_reference`, DeepSeek-V4.1, NemoChonk, Qwen3.5 `full_head`):** faster bit-identical whole-vocabulary nucleus and top-k sampling via stack-allocated sparse penalty tracking, single-pass min-heap selection for `top_k <= 512`, a 2-pass 3-zone histogram-bounded nucleus filter with certified IEEE-754 summation bounds (plus Zone-B exact refinement), and a stable 3-pass LSD radix sort fallback for high-entropy tails (moved out-of-line to `src/spec/token_sampling.cpp`). Isolated CPU microbenchmark (`V = 129,280`, Ryzen 9 5950X, `T = 0.7`, `top_p = 0.95`): `10.50 -> 0.11 ms/row` (`96.8x`) for peaked `top_k = 0`, `10.09 -> 0.18 ms/row` (`55.7x`) for medium-entropy, `0.90 -> 0.06..0.11 ms/row` (`8..15x`) for `top_k = 40`, and `10.9 -> 3.3 ms/row` (`3.2x`) on flat tails. Same-session crossed-order live decode (2x RTX 3090 `--split layer`, `T = 0.7`, `top_p = 0.95`, 192 tokens): NemoChonk-Nano-95B (`8K`) `13.80 -> 57.43 tok/s` (`+316.2%`, `top_k = 0`), `13.88 -> 57.16 tok/s` (`+311.9%`, `+penalties`), and `48.09 -> 63.57 tok/s` (`+32.2%`, `top_k = 40`) with 18/18 identical fixed-seed outputs; DeepSeek-V4.1-Flash-1214 EXL3-2.9bpw (`-md`, `16K`, `TQLLM_HOST_TIER=64`) `21.10 -> 27.15 tok/s` (`+28.7%` med / `+32.4%` mean, `top_k = 0`) and `19.84 -> 26.05 tok/s` (`+31.3%`, `+penalties`). Greedy and fixed-seed sampled outputs are bit-identical to `main`. (#474, figures reported by @fdematos.)
- **Flash-Next (discrete GPUs): fix `50K.back` prompt-park refusal and bound host-RAM spikes on slot swap.** Counts the outgoing slot's host K/V and QSA mirror bytes released during swap in `park_budget_bytes`, pre-checks and evicts room via `ConversationStateStore::make_room` before allocating export buffers, splits large attention parts per layer, and releases host K/V, QSA slabs, and imported blob parts progressively layer by layer instead of holding both full states in host RAM at once.
- **Flash-Next (`tqserve --np > 1`): pad and retry request-time bank shrinking when CUDA alignment leaves a slot short.** Includes half of the per-layer bank-padding margin on the initial concurrent shrink pass, trims the device pool, and retries up to 4 rounds with the full margin if bank-rebuild overhead still leaves free VRAM short of the running + arriving requirement, preventing needless serialization behind the running slot while preserving immediate queueing once banks hit their floor.
- **Qwen4-35B multi-user decode (`--np > 1`): batched DFlash2 drafting and static multi-sequence CUDA graphs.** Uses a DFlash2 drafter given with `-md` for `--np > 1` when all expert banks fit and `--mmproj` is not set, adds CUDA graph capture to `Dflash2Drafter::draft_multi()` / `inject_multi()` with pinned host embedding staging, and captures the full multi-sequence verify step (`FullMultiGraphs`) including in-graph greedy verify argmax, coalesced GQA-8 dense attention, device-position attention prep / quantized K/V append / QSA indexer append, batched PLE/GDN conv, and overlapped `accept_multi`. Greedy output under `--exact on` can differ from 3.7.0 because coalesced GQA-8 attention accumulates keys in a different FP32 order and batched verify changes GEMM row count; single, multi, and tree paths stay bit-identical to each other.
- **Qwen4-35B single-user decode and warm-turn TTFT:** adds fused conv+norm+GDN tree-verify (`fn_gdn_fused` tree mode) with vectorized state loads/stores, enables GPU Q5_K token embedding and IQ4_NL PLE gathers plus in-graph greedy verify argmax and overlapped `accept_tree` in tree mode, parallelizes single-sequence `qsa_append_norm_dpos`, and speeds up warm multi-turn TTFT via single-pass 64-row fast turn steps, cached prefix tokenization on thinking-budget requests, and trailing-ring DFlash2 feature capture with deferred final-chunk inject. Greedy output under `--exact on` can differ from 3.7.0 due to FP32 reduction order in parallel QSA norm.
- **Flash-Next (`tqserve --np > 1`): `--kv-unified` / `-kvu` shares one `--context` token budget across active slots** instead of splitting `--context / np` per slot and reserving full-context state for every slot up front, allowing a single long prompt (up to `--context`) and multiple short concurrent requests to share the same multi-slot server; requests that would exceed the shared active token budget queue until a running request finishes. Supported on `.tqfn` models only (refused with an error on other formats); default off.
- **Muse-Glimmer-1.5:** enable DFlash2 speculative decoding for temperature-sampled generation (linear, tree, and multi-slot batched); a fixed seed now gives different sampled text than 3.7.0 (#353).
- **Muse-Glimmer-1.5: `--embed-host on|off` keeps the token embedding table in system RAM** (#358), freeing ~1.4 GB of VRAM on TQ files (`Q8_0`) and ~2.7 GB on BF16/GSQ-RCO files (per GPU under `--split tp`). Enabled automatically on discrete GPUs when VRAM is tight (skipped on unified memory and when `-fit off` is set), and works with the DFlash2 drafter, vision (`--mmproj`), `--np > 1`, `--split layer`, and `--split tp`. RTX 3090, TQ_L (`8K` context, 4,746-token prompt, greedy): plain `-1,362 MiB` VRAM, decode 49.5 -> 49.6 tok/s, prefill 2,778 -> 2,764 tok/s; with Q8_0 DFlash2 tree `-744 MiB` net VRAM (freed VRAM doubles the INT8 prefill buffer from 1024 to 2048 rows), decode 93.4 -> 93.2 tok/s, prefill 2,486 -> 2,705 tok/s; 2x RTX 3090 `--split tp` `-1,362 MiB` per GPU (`-2,724 MiB` total). Greedy text is identical in all modes. (#407, figures reported by @fdematos.)
- **DeepSeek V4.1 from EXL3 files reads prompts with the native X3 kernels** (#419, thanks @fdematos), and dense matrices that are used together run as one launch. Greedy text after a long prompt can differ from 3.7.0: the prompt is computed closer to the way decode computes it. A short prompt gives the same text.
- **EXL3 CPU lane (x86-64 AVX2, DeepSeek-V4.1 and NemoChonk-Flash):** faster host-RAM expert execution via L1d-sized `nt_blk` streaming passes (`320/M` tiles, min 64) with cross-row prefetch (`kPfDist=4`), K-slice anti-fragmentation overhead weighting, full-width K-slice gate/up on tall SwiGLU (`H >= F`), exact-integer LPT barrier-free fused dispatch for balanced medium batches, and single-wave async prefill for uniform X3 K-slice layers. Isolated ABBA CPU benchmarks on 16-core x86-64 (Ryzen 9 5950X): DeepSeek-V4.1 (`5120x2304`, 16T/12T) `-7%` to `-21%` on `ne=2..16` and `-13%` to `-17%` on async prefill; NemoChonk-Flash (`1536x7168`, 16T/12T) `-5%` to `-17%` and `-10%` to `-23%` on async prefill. Live DeepSeek-V4.1 EXL3-2.9bpw (`-md`): 1x RTX 3090 warm decode `15.7 -> 16.2 tok/s` mean (`+3.3%`), 2x RTX 3090 warm decode `30.4 -> 31.0` / `30.9 -> 31.2 tok/s` (`+1.1%` to `+1.8%`); 2x RTX 3090 NemoChonk-Flash-422B EXL3-3.0bpw `pf_2k` `452.6 -> 466.5 tok/s` (`+3.1%`). Greedy output on CPU-lane EXL3 runs can differ from 3.7.0 because K-slice reduction order changed. (#428, figures reported by @fdematos.)
- **Qwen4-35B on a Mac: the next chat turn reads only its new messages.** Before, every turn read the whole chat again. The text is the same as
  after a full read of the same prompt. A cancelled answer, a regenerated one and an edited message resume too, and up to three other
  conversations stay in memory while there is room (`--prompt-park N`). `--prompt-cache off` turns it off. Not with MTP drafts. A chat prompt
  is now read in parts that end at message starts, so greedy text can differ from 3.7.0.
- **Qwen4-35B on a Mac: answers after 4K tokens or more of context use sparse attention** (before: from 48K). It is faster and closer to the
  reference implementation. The text changes; `--qsa-from N` sets another start.
- **Qwen4-35B on a Mac: 2 GB less peak memory** (#447). The default MLX buffer cache limit is now 512 MB instead of 3,072 MB (peak footprint 27.0 -> 25.0 GB on M5 Pro 48 GB, 4K prefill +10.2%); output text is unchanged.
- **Qwen4-35B on a Mac with DFlash2: faster decoding, most on code and long prompts.** Each step now checks the tokens most likely to be
  accepted, up to 16, from the draft tree and from an earlier repeat of the text (quoted or edited code). Requests with a temperature use the
  same steps, so a fixed seed gives different text than 3.7.0. On M5 the verify step reads each weight once for all rows; greedy text can
  differ from 3.7.0. The kernels of every step size are built at start.
- **Qwen4-35B on a Mac (M5): faster verify steps via grid split-K in the small-N hyper-connection down projection.** On M5 Pro 48 GB (20 GPU
  cores), 5-prompt aggregate decode rises from 154.5 to 176.1 tok/s on short code (+14.0%) and from 155.2 to 163.5 tok/s at 8K (+5.3%);
  short chat rises from 103.8 to 125.6 tok/s. Greedy text can differ slightly due to reduction order; KL vs mlx-lm stays within 0.0012 at
  3,584 and improves at 6,144 and 10,240.
- **Qwen4-35B on a Mac (M5): single-encoder Metal decode with sparse attention, single-encoder speculative accept, and zero-copy 95,744-row default draft vocabulary.**
  Runs 2..16-row verify steps through full matrix-unit Metal kernels (deduplicated grouped MoE, hyper-connection mix, dense projections,
  full-occupancy flash attention, and decode sparse attention) in 2-layer command chunks, compacts GDN conv/state, PLE conv, and branched
  K/V + sparse-index caches in one concurrent encoder without a host sync, and slices the first 95,744 rows of `lm_head` zero-copy by
  default when DFlash2 runs without `--draft-vocab` (0 MB extra weight memory; active memory 19.64 GB vs 19.67 GB on main with the 40,960
  file, peak unchanged at 25.0 GB). On M5 Pro 48 GB (same-session vs main): short code 169.6 -> 178.7 tok/s (+5.4%), short chat
  124.6 -> 124.9 (+0.2%), 4K 213.7 -> 222.6 (+4.2%), 8K 141.1 -> 153.5 (+8.8%), 32K 184.2 -> 184.7 (+0.3%), 64K 180.1 -> 182.8 (+1.5%),
  and 10-turn chat aggregate decode 120.5 -> 126.7 tok/s (+5.1%). Greedy text matches main on all single-turn prompts (coherence and
  4K-64K) and can differ slightly on multi-turn chat due to rounding; KL vs mlx-lm is 0.00772 at 3,584, 0.01647 at 6,144, and 0.02637 at
  10,240.
- **Qwen4-35B on a Mac (M5): faster Metal decode and per-request copy-prior reset.** Same-session on M5 Pro 48 GB with identical greedy
  text and unchanged 25.0 GB peak memory: 8K decode 153.7 -> 175.1 tok/s (+13.9%), 32K 183.8 -> 190.4 (+3.6%), 64K 184.1 -> 190.4 (+3.4%),
  short code 177.3 -> 180.9 (+2.0%), short chat 124.2 -> 125.7 (+1.2%), 4K 223.5 -> 227.2 (+1.7%), and 10-turn chat 126.9 -> 130.5 (+2.8%).
- **Qwen4-35B on a Mac (M5): inline GDN accept replay and single-encoder DFlash2.** Same-session on M5 Pro 48 GB with identical greedy
  text across all 22 prompts and unchanged 25.0 GB peak memory: 8K decode 172.1 -> 180.9 tok/s (+5.1%), 32K 189.2 -> 196.6 (+3.9%), 4K
  223.2 -> 231.5 (+3.7%), short chat 123.8 -> 127.8 (+3.2%), short code 177.8 -> 182.6 (+2.7%), 64K 191.9 -> 194.1 (+1.1%), and 10-turn
  chat 129.9 -> 133.4 tok/s (+2.7%).
- **Qwen4-35B on a Mac (M5): lower startup and serving peak memory.** Sets the 512 MB MLX cache limit before model load, clears transient
  buffers after load and between warmup chunk sizes, and trims attention scratch to the actual chunk count. On M5 Pro 48 GB with identical
  greedy text across all 24 prompts, startup peak footprint drops from 25.0 to 21.0 GB (-4.0 GB) and full 64K + 10-turn chat peak drops from
  25.0 to 24.0 GB (-1.0 GB).
- **Qwen4-35B on a Mac (M5): cut decode command-buffer and tree-walk overhead.** Replaces the 20-op device tree walk with a single-encoder
  Metal kernel, reduces verify slices from 21 to 5 via geometric primer chunks, overlaps Layer 0 with concurrent split-read PLE gathers, and
  wakes only needed worker threads. Same-session on M5 Pro 48 GB with identical greedy text across all 24 prompts and unchanged 24.0 GB peak
  memory: short code 179.4 -> 184.0 tok/s (+2.6%), short chat 126.5 -> 128.2 (+1.3%), 4K 236.9 -> 239.4 (+1.1%), 8K 179.5 -> 181.5 (+1.1%),
  32K 194.2 -> 195.6 (+0.7%), 64K 190.2 -> 191.4 (+0.6%), and 10-turn chat 128.5 -> 130.5 tok/s (+1.6%).
- **Qwen4-35B on a Mac (M5): faster hyper-connection decode kernels.** Same-session on M5 Pro 48 GB with identical greedy text across all 24
  prompts and unchanged 24.0 GB peak memory: short code 174.4 -> 181.0 tok/s (+3.8%), short chat 122.6 -> 125.6 (+2.4%), 4K 233.6 -> 236.3
  (+1.2%), 8K 175.5 -> 175.3 (-0.1%), 32K 192.4 -> 191.7 (-0.4%), 64K 185.8 -> 192.1 (+3.4%), and 10-turn chat 126.3 -> 128.5 tok/s (+1.7%).
- **Qwen4-35B on a Mac (M5): faster host PLE reads and early draft-tree prefetch.** Replaces `mmap` PLE reads with offset-sorted, coalesced
  concurrent `pread` into the OS page cache and starts prefetching as soon as the draft tree is planned. Same-session on M5 Pro 48 GB with
  identical greedy text across all 24 prompts, unchanged 24.0 GB peak footprint, and lower RSS (13.7 -> 3.5 GB): short code 179.9 -> 185.9
  tok/s (+3.3%), short chat 127.2 -> 130.3 (+2.4%), 4K 238.3 -> 240.3 (+0.8%), 8K 178.0 -> 180.4 (+1.3%), 32K 194.4 -> 195.9 (+0.8%), 64K
  191.7 -> 192.3 (+0.3%), and 10-turn chat 127.1 -> 129.2 tok/s (+1.7%).
- **Qwen4-35B on a Mac (M5): native FP16 MXFP4 scale decode and PLE I/O error propagation.** Uses native FP16 scale multiplies in matrix-unit
  MXFP4 decode kernels after a load-time per-matrix exponent range check (with automatic float fallback for out-of-range scales), and retries
  `EINTR` / propagates PLE worker I/O errors cleanly. Same-session on M5 Pro 48 GB with identical greedy text across all 24 prompts and
  unchanged 24.0 GB peak footprint: short code 182.4 -> 185.8 tok/s (+1.9%), short chat 126.4 -> 128.1 (+1.3%), 4K 237.5 -> 241.4 (+1.6%),
  8K 179.2 -> 187.4 (+4.6%), 32K 194.1 -> 197.9 (+2.0%), 64K 195.6 -> 200.5 (+2.5%), and 10-turn chat 130.9 -> 133.2 tok/s (+1.8%).
- **NemoChonk EXL3 files with mixed expert widths need less VRAM** (#381). Every expert in VRAM had a slot of its layer's widest expert. Slots now have
  the size of their expert, and a layer that is only partly in VRAM gets a mix of slot sizes. The experts of the Flash-422B 1.75bpw file take 88.9
  GiB of VRAM when all are loaded, before 124.3 GiB (computed from the file), and a card that holds a part of them holds more. The RAM tier still
  uses blocks of the widest size.
- **DeepSeek V4.1: 3-stage async prefill pipeline (`NVMe || PCIe transient scratch || GPU || CPU lane`)** for partial-VRAM expert banks with `HostExpertTier`. Streams cold and borrowed-layer experts through double-buffered transient scratch (`StagedWaves`) backed by a persistent 2-buffer pinned NVMe staging ring, keeping VRAM banks read-only on warm prompts, avoiding temporary VRAM bank rebuilds on borrowed layers via probed saved layouts, and overlapping disk reads with GPU compute and concurrent CPU-lane execution while enforcing per-layer fair-share deficits and released-first reclamation in `HostExpertTier`. `DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw` with DSpark `-md`, greedy, two crossed orders: 2x RTX 3090 `--split layer` (`16K` context): warm 2.6K-token prompt `351 -> 423` / `354 -> 422 tok/s` (`+19.4%` to `+20.3%`), cold 4.4K-token prompt `402 -> 476` / `407 -> 476 tok/s` (`+17.0%` to `+18.4%`), warm 4.4K-token prompt `467 -> 505` / `468 -> 505 tok/s` (`+7.9%` to `+8.3%`), cold 8.8K-token prompt `621 -> 672` / `624 -> 669 tok/s` (`+7.1%` to `+8.2%`), warm 8.8K-token prompt `677 -> 697` / `679 -> 694 tok/s` (`+2.1%` to `+2.9%`), cold 2.6K-token prompt `+1.6%` to `+1.8%`, warm decode `33.1 -> 33.3` / `33.0 -> 32.2 tok/s`; 1x RTX 3090 (`8K` context): warm 2.6K-token prompt `+9.5%` to `+10.2%`, cold 4.4K-token prompt `+9.3%` to `+9.7%`, warm 4.4K-token prompt `+7.7%` to `+8.5%`, cold 2.6K-token prompt `+2.0%` to `+2.4%`. Greedy text on disk-reading prefills can differ from 3.7.0 because HostTier residency changes which experts run on CPU vs GPU (Refs #395). (#464, figures reported by @fdematos.)
- **One shared draft / verify / accept step** (`src/spec/spec_runner.hpp`, #311). The stop rules, the draft budget, the walk along the accepted
  drafts, the output and the statistics are written once, for chains and trees, greedy and sampled requests; an engine adds only its forward,
  its state and its drafters. No change to text or speed is intended.

### Fixed
- **Qwen4-35B: a long prompt was refused when another program had taken GPU memory after the start** (#523). It is planned again on what is
  free now; if that is not enough, the error says so.
- **Qwen4 MoE on a nearly full card: a request could stop with "active set exceeds slots" after a long prompt** (#523).
- **Qwen4 MoE with many users: requests failed with "moe_dedup_maps: invalid shape"** when every expert is on the card and one joint step
  runs more than 1,024 expert calls (Qwen4-35B with MTP drafts: from 33 users; found and fixed by @fdematos). Smaller steps are
  unchanged. (#529)
- **Qwen4-35B on a 16 GB card: the first prompt of a fresh server could stop with "out of memory" at about 1,500 to 1,900 tokens** (#520,
  3.7.0 too). The memory plan now counts what a short prompt needs. Price: on a 16 GB card, writing after prompts of about 1,000 to 2,500
  tokens is a few percent slower.
- **Qwen4-35B with `--context 131072` on a PC with 13 to 20 GB of free RAM: a long first prompt could stop with HTTP 500** (#520). The experts
  kept in system memory now leave room for the chat memory and its search index.
- **Qwen4-35B on a 24 GB card with about 32 GB of RAM: experts kept in system memory could be rearranged twice** (#520), which would give wrong
  text. Found by reading the code.
- **Qwen4-35B TQX_M could stop at its start with "no host tier block for a miss" when little system RAM was free** (#519). Its experts have
  several sizes, and the part kept in system memory now holds a whole layer of each size, or is left out.
- **Muse with a drafter and `--mmproj` on a 16 GB card: every request after the first failed with HTTP 500** (#521). The start plan now
  counts the largest image and the drafter together. When both do not fit, the server starts without the drafter and says so in one line.
- **Muse with a drafter on a full 16 GB card: an answer could stop with HTTP 500, "unknown error"** (#522). The driver loads a GPU kernel at
  its first use and cannot on a full card. Muse now loads the kernels of a step at the start, maps a chat's memory in smaller steps and keeps
  64 MiB free. A long chat that needs the drafter's memory goes on without drafts: with TQX_M and `--context 65536` from about 57,000 tokens.
- **tqserve: an engine error while a cancelled answer is closed fails that request, not the whole server** (#520).
- **Qwen4-35B and Flash-Next (NVIDIA): a candidate with a NaN score could win the exact check of the 16 best tokens,** and empty
  candidate slots read outside the weights. Both are left out now (#513, found by @fdematos in the review of #369).
- **DeepSeek-V4.1 (NVIDIA): short prompts could, rarely, run with the wrong experts when only part of the experts fits on the card.** A prompt
  piece that needed several expert loads reused one upload buffer, and a late GPU copy could read the next load's slot numbers. Each load
  now has its own part of the buffer. (#510)
- **Muse-Glimmer-1.5 with several users and a drafter: a full 16 GB card no longer ends an answer** with `DFlash2 drafter: out of memory`
  (#509). When the shared draft buffers do not fit, the users draft one after the other, and a finished chat gives its memory back when the
  next request has no room.
- **Muse-Glimmer-1.5 and other models with a DFlash2 drafter on a full card: an answer no longer stops with "DFlash2 drafter: out of
  memory"** (#503). The drafter recorded its GPU step again for every new shape without a limit. A step without room for a recording now
  runs directly, and nothing new is recorded while less than 256 MiB is free.
- **GGUF files that store every tensor with four sizes load like any other file,** for example the Unsloth Muse-Glimmer-1.5-30B `UD-Q3_K_XL`
  and `UD-IQ3_XXS`. They were refused with `tensor token_embd.weight has unexpected shape [6656,202048,1,1]`.
- **Muse-Glimmer-1.5 with several users: an answer that fills the context keeps its last token** (#311). A batched step dropped the token that did
  not fit another forward; the answer was one token shorter than with one user. The accepted-draft count of such a step no longer includes
  drafts after the end of the answer.
- **MiniMax M3: an answer that fills the context keeps its last token, and an answer ends without one more forward** (#311). After an
  end-of-sequence token or the last token of `max_tokens` the engine ran a whole draft and verify step for nothing.
- **LoRA adapters and tqSense modes with `--split layer` (Qwen3.5 / 3.8):** each GPU now loads the adapter matrices of its own layers. Before, the load stopped with "the model has no ..." for the layers of the other GPU.
- **Inkling 2: a chat whose answer ended inside a draft continues from the saved state** (#311). Drafts accepted past the end of the answer
  (`max_tokens` or an end-of-sequence token) stayed in the state, so the next turn read the chat again.
- **`--lora` with a tqSense file** no longer stops at start with "does not support runtime LoRA adapters": the check counted the file's
  own mode adapters as well.
- **tqChat, Christmas theme:** the sleigh flies below the top bar and behind the messages, no longer across the chat title, and the village
  stands on the message box on phones too.
- **Muse-Glimmer-1.5 with a DFlash2 drafter: higher prose acceptance and throughput via calibrated per-step tree sizing, and TP=2 tree compaction fix** (#300). The draft tree now scores candidate paths with temperature-calibrated probabilities (`0.65`, scaled by `1/T` when sampling), picks per-step verify width from `{4, 6, 8, 12, 16}` (plus tile-crossing chains near 32-token attention boundaries) by expected accepted tokens per measured step time while excluding CUDA graph warmup/capture spikes, keeps the `dflash_tree` kernel in shared memory (`0 MiB` GPU stack), and eliminates a TP=2 host staging race in `compact_tree_state()` where both ranks overwrote the same pinned KV descriptor slice (which could fail with `an illegal memory access was encountered` on 2x RTX 3090 `--split tp`). Greedy (`temperature=0`) and seeded sampled (`temperature=0.6`, `seed=42`) outputs match plain `M=1` decoding bit-for-bit. Same-session RTX 3090 A/B (`Muse-Glimmer-1.5-30B-TQ_L.gguf` + `Muse-Glimmer-1.5-30B-assistant-Q8_0.gguf`, `context=262144`, KV `q8/q8`, `--np 1`): low-reasoning prose `75.3 (21.9%) -> 80.1 tok/s (23.1%, +6.3%)`, code `179.9 (51.0%) -> 188.9 tok/s (53.3%, +5.0%)`, math `204.2 -> 213.2 tok/s (+4.4%)`, reasoning `153.9 -> 156.8 tok/s (+1.9%)`, default-reasoning prose `90.9 (23.1%) -> 100.8 tok/s (27.3%, +10.9%)`, `--reasoning off` prose `78.6 (20.8%) -> 88.3 tok/s (23.6%, +12.4%)`, sampled `T=0.6` prose `70.2 (14.8%) -> 76.2 tok/s (18.4%, +8.6%)`; 2x RTX 3090 `--split tp` prose `60.6` plain -> `99.7 tok/s` tree (`22.2%`, exact), code `240.3 tok/s`. (#462, figures reported by @fdematos.)
- **Gemma 4 and Nemotron-H: a long prompt could be read wrong.** The prompt goes to the GPU in parts (1,024 tokens for Gemma 4, 2,048 for
  Nemotron-H), and a part's token ids, positions and, for tables kept in system memory, embedding rows could be overwritten by a later
  part before the GPU had copied them. Prompts of three parts or more could give an answer that missed or mixed up some of the text, and
  the same prompt could give different greedy answers. Every part now keeps its own inputs until they are copied.
- **Nanbeige4 BF16 files on V100 and older GPUs: decoding could write wrong text.** Projections of a layer that run side by side shared one
  FP16 buffer without a fixed order, so one could take another's result. They now run in order. TQT files and newer GPUs were not affected.
- **Qwen4-35B / Flash-Next: saved chats work on PCs with less than 60 GB of RAM.** `--prompt-cache` always kept 10 GB of RAM free, so with a
  model loaded a 32 GB PC saved nothing and read a chat again from the start when you went back to it. The reserve now follows the PC's RAM
  (a sixth of it below 60 GB); from 60 GB on nothing changes. RTX 5060 Ti with 32 GB of RAM: back to a 50K chat in 1.4 s, before 20.6 s.
- **Qwen4-35B: the captured decode steps are kept between requests again** (#441). With one user, the engine dropped them after every request because empty
  K/V pages counted as rows in system RAM, so each short request captured them again. A short prompt now also
  keeps the buffers those steps use. 12 short requests in a row on an RTX 3090: 5.0 s before, 4.1 s now, same text.
- **Expert banks shrunk during a concurrent burst or dropped on full-resident layers now regrow safely to their planned slots** (#436): `MixedExpertCache::needs_regrow` and `regrow` check budget and free VRAM before rebuilding, batch missing-expert prepares by the host tier's active block count, and skip temporary prefill banks, lent layers, active `refill_queue` transfers, and NemoChonk startup-preload layers. `Flash-Next` prefill also checks the same reserve and lent-layer skip list consistently and reaches idle `--np > 1` regrow when no peer slot is active. Under `--exact off`, regrow changes GPU expert slot residency and can change output tokens.
- **Qwen4-35B with quantized K/V and tree drafts: out-of-bounds read and write past `dense_k`/`dense_v` past ~2,112 tokens** (affected releases v2.2.0 through v3.7.0). `DecodeModel::accept_tree()` unconditionally ran `gather_path` on the BF16 dense-attention side buffers (`dense_k`, `dense_v`, sized to `sparse_from + 64 = 2,112` rows) on every non-contiguous accepted tree path even after the sequence passed 2,112 tokens, causing both out-of-bounds reads (NVRM Xid 31 / `an illegal memory access was encountered` on RTX 3090 and GB10) and out-of-bounds writes that could silently corrupt adjacent device memory. The dense side buffers now allocate an extra `kFullStepMaxN` (16) tail rows beyond the `sparse_from + 64` readable limit so steps starting below the limit compact completely without leaving sibling rows behind, and `accept_tree()` skips `dense_k`/`dense_v` once `spec_pos0` reaches the readable limit.
- **Qwen4-35B with quantized K/V: a chat whose K/V grew could read past a buffer.** Attention below the start of sparse attention reads
  a BF16 copy of the first rows. That copy kept its first size when the conversation outgrew its K/V. With `--qsa-from` above about 4096 the next turn
  could stop with "expert out of range" or "an illegal memory access was encountered".
- **NemoChonk: system RAM is used for experts again when one layer is fully in VRAM** (#382). With files whose MTP layer has its own expert size, such as
  the EXL3 1.75bpw file of Flash 422B on a 96 GB card, the RAM tier switched itself off without a message, and `TQLLM_HOST_TIER` had no effect.
  Every expert missing in VRAM was then read from the file.
- **NemoChonk: long chats are kept when another request comes in between** (#381). A chat was only kept up to 512 MB (about 34K tokens with Flash 422B);
  above that the next turn read the whole prompt again. The limit now follows the free RAM (at most a quarter of the RAM or 16 GB). A chat whose
  history the client rewrites resumes at its system prompt or its last user message. This now also works with `--split layer`; before, a chat
  on several cards was read again after every other request. When making room pushed out the very chat a request asked for, the engine could go on
  from a position whose state it had not loaded; it now loads it.
- **Muse-Glimmer-1.5 with a DFlash2 drafter on a nearly full GPU** (#425). The kernel that builds the draft tree reserved about 370 MiB (RTX 3090) at its first launch. When that did not fit, CUDA refused the launch and the engine went on with an empty tree: the answer stopped after a few tokens, or the next step could read invalid memory. The kernel now reserves nothing, and a refused launch is an error. This also covers the other models that use this drafter's tree.
- **Muse-Glimmer-1.5: large images next to a drafter on 16 GB** (#426). The drafter's optional FP8 path took up to 2.2 GB and left no room for an image; it now starts only if 1 GiB stays free. The image encoder needs about half the memory for a 2048x1536 image.
- **Muse-Glimmer-1.5 TQ files on two GPUs** (#422). With `--split tp` and a DFlash2 drafter the first request failed with "an illegal memory access was encountered". With `--split tp` and `--split layer`, part of the prompt was not computed on the second GPU: a kernel that needs more than 48 KB of shared memory was allowed to use it only on the GPU that ran first. The server still answered, so the only sign was different text. All launchers now do this for each GPU.
- **NemoChonk with full-VRAM expert banks accepts requests immediately while loading experts in the background** (#362). Before, the server waited for every full-capacity MoE layer to finish loading at startup before listening; it now listens right after loading dense weights and fitting the host tier, loads remaining full-capacity experts in preemptible 32-expert slices across all GPUs while idle, serves early short requests on demand, and finishes remaining full-bank loading in parallel before chunk 0 on early long prompts. Two RTX 3090s, `NemoChonk-Nano-95B-A7B-Preview` (`--split layer --split-at 14 --dense-quant q8_0 --context 24576 --prompt-cache off`, rank 0 holds 14.34 GiB of full 512/512 banks): ready 33.9 -> 13.9 s, first short answer from launch 37.1 -> 24.9 s, mid-load short request 0.28 s, greedy output identical before, during, and after loading. (#416, figures reported by @fdematos.)
- **Qwen4-35B: the first long prompt could run out of memory** on a card with about 16 GB free (#410). Before the last few tokens of the prompt the expert banks filled the card, and the next buffer found no room. They now leave a reserve.
- **Muse-Glimmer-1.5: `--prompt-cache on` works with long answers and with a drafter** (#383). The option had no effect there, so every follow-up turn read the whole chat again. Now only the new tokens are read. When an answer is long enough to overwrite the end of the prompt, that part is copied to RAM once and brought back for the next turn.
- **NemoChonk with `--split layer` and `--dense-quant auto`:** all GPUs get the same format, chosen from the free memory of all of them (#371). Before, each GPU chose from its own, so two RTX 50 or DGX Spark GPUs with different free memory could end up with `fp8` and `nvfp4` in one model.
- **Qwen4-35B: the next message of a chat could run out of memory** on a 24 GB card. A resumed prompt starts with the few tokens that end the kept message; they rebuilt every expert bank that had just been lent, and the MTP layer found no
  room. Seen with 2.9K tokens kept and 18.2K new ones, with the default drafter and with `--drafter mtp`.
- **Qwen4-35B with `--prompt-cache off` and DFlash2:** a request of about 2K to 4K tokens failed with "QSA indexer tree dpos: invalid query batch". With MTP such a request ran, but its greedy text could differ from
  the one the same prompt gives in a longer request. It is the same text now.
- **Flash-Next: a growing conversation keeps its K/V on the GPU** (#267, #370; thanks @Biblejustin for the measurements that found it). When a turn made the conversation's K/V buffer larger, its GPU limit stayed at the old size, so old rows
  went to host memory and the prompt read them over PCIe. RTX 5060 Ti 16 GB, a 45.2K-token conversation: 6.95 s to the first token of the resumed turn, before 10.85 s. The text is the same.
- **Qwen4-35B with `--mmproj`:** image requests work again without extra options. The server attached its default DFlash2 drafter, which does not run with images, so each image request ended in an error 500. With a vision encoder the model's own MTP head drafts now; before, `--drafter mtp` was the way around it. `--drafter dflash2` still picks the DFlash2 drafter, and the server then says that image requests are refused.
- **Qwen4 / Flash-Next on small cards, long growing conversations:** K/V that comes back from host memory for a resumed turn is counted in full (#398). It was counted only up to the K/V buffer's GPU share, so turns of 91K to 122K tokens on a 16 GB RTX 5080 stopped with `out of memory`, or read K/V over PCIe although the GPU had room. The text is the same.
- **Muse-Glimmer-1.5 on V100 (`sm_70`):** align split-K attention tiles to 32-token boundaries and use the same Tensor-Core dispatch for single-token decode and multi-token verify, so V100 greedy output with `--drafter` matches plain decoding (V100 greedy text can change, with and without the drafter) (#354).
- **Qwen4 / Flash-Next:** the chunk grid of chat prompts no longer changes after the first long prompt, so a resumed turn does not read a short extra chunk (#271).
- **Qwen4 / Flash-Next, `--turn-chunks fast`:** the selection block is planned together with the chunk that is read. Before, it came from the turn grid's plan, and the pair could need more memory than the card has (#400).
- **`--vram-budget` works in every CUDA engine.** Before, only NemoChonk without `--split layer` kept to it, and a conversation that grew could pass it; the other engines took the option without a word and ignored it. Now every engine
  plans inside what the option leaves, a longer NemoChonk K/V takes the room from the experts, and a context that does not fit is made smaller, as on a card that is full.
- **NemoChonk: greedy text no longer depends on the drafter when all experts fit on the card** (#377). The attention sum was cut into 8, 12 or 16 parts, depending on how many tokens a step checked, and each cut rounds differently. It is now 16 parts in every step. Nano-95B TQ_Compact on
  two RTX 3090s, 12 prompts, answers of up to 1,200 tokens: the MTP head, `--no-mtp` and plain decoding give the same 12 texts; before, 10 of the 12 had two or three. Plain decoding is as fast on long prompts and about 5 % faster on short ones. Greedy text can differ from
  3.7.0, also without a drafter while the context is below 1,024 tokens. The prompt cache can still change the text ([notes](docs/models/nemochonk.md#repeatable-text-at-temperature-0)).
- **NemoChonk:** a routed expert id outside the model's experts is an error in every way a prompt is read. One of them skipped it and then read past the slot table (thanks @fdematos).
- **DeepSeek V4.1: one cause of different greedy text after a restart is gone** (Refs #395). The split of experts between CPU and GPU used speeds measured again at every start, and the two round differently. The speeds are now measured once per machine and
  kept in `~/.cache/tqllm/speeds/`, for NemoChonk too. Long DeepSeek prompts (50K tokens and more) can still give a different text from run to run. NemoChonk 422B can still change its text when experts are read from disk during the prompt: which ones are in RAM in time decides who computes them.
- **Qwen4 / Flash-Next on small cards:** when the plan would cut the selection block of a large chunk to 512, the chunk grid of chat prompts takes one step less instead and keeps the whole block (#387). RTX 5080 16 GB with 12,032 MB of plan room, Qwen4-35B-A3B UD-IQ4_XS, 128K context: grid 24576 / block 2048, before 28672 / 512. Greedy text on such a card can change.

## 3.7.0 (2026-12-22)

### New
- **NemoChonk EXL3 folders whose experts mix bit widths** (#306, #361; thanks @BBQ30 for the report and the exact file), such as Mia-AiLab's Flash-422B 1.75bpw file (109 GB). They stopped with `quantization differs in uniform bank`. The 422B file answers on one RTX 5060 Ti 16 GB with 31 GB of RAM, reading most experts from the SSD, so expect single-digit decode tok/s. Every expert gets a slot of the widest size in its layer, so this file's experts take 1.43x their file size in memory. Routed experts at 1.0 bit per weight have CUDA and AVX2 kernels.
- **Muse-Glimmer-1.5, faster drafting:** with a DFlash2 drafter and `--np 1`, each step now checks a small tree of draft candidates instead of one chain (#300, #349; thanks @RM384 for the report and the retests). Greedy text stays identical to plain decoding. RTX 3090, TQ_L with the Q8_0 drafter, one greedy request of 350 tokens, before and after this change: prose 73.4 -> 80.9 and 70.5 -> 74.3 tok/s, code 151.9 -> 166.7 tok/s decode. `--draft-max N` caps the draft length and `--no-tree` goes back to one chain. RTX 30 and newer; a V100 keeps the single chain.
- **Muse-Glimmer-1.5 with several users** (#363): with a drafter and `--np 2` or more, each step drafts only as many tokens as the model can check in one pass over the weights. RTX 3090, TQ_S with the Q4_0 drafter, a different short prompt per user, all generated tokens divided by the total time, before and after this change: 2 users 106 -> 164 tok/s, 4 users 115 -> 233, 8 users 139 -> 228. One user is unchanged. Greedy text is identical.
- **Muse-Glimmer-1.5, more files:** the GSQ-RCO GGUFs (IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S) and their DFlash2 drafter (#322, #338, #341, #342), and Meta's INT4 `mmproj` and Q4_K drafter GGUFs (#279, #346; thanks @gdevenyi). `tqserve` also finds an `mmproj` file next to the model when its name carries the modality.
- **NemoChonk loads all experts at start when they fit in VRAM** (#336, #360), so prompts run at full speed from the first one, and decode runs through CUDA graphs. Nano-95B TQ_Compact on two RTX 3090s, new prompts, identical text: code 115.4 tok/s (3.6.1: 90.7), text 113.3 (91.3). The server is ready later in exchange: Nano-95B TQ_Compact on two RTX 3090s takes 16.1 s from launch; 3.6.1 took 5.4 s and loaded the experts during the first requests. A first short question is answered 16.2 s after launch (3.6.1: 10.4 s), and a 17.8K-token prompt sent right after it at 19.5 s (3.6.1: 20.4 s).
- **NemoChonk `--dense-quant q8_0|fp8|nvfp4|auto`** (off by default, #345): quantizes the BF16 dense weights while loading. For the official BF16 checkpoint; quantized GGUF files change little. Median decode over 8 chat answers, official Nano-95B files: two RTX 3090s 64.6 tok/s off, 75.9 `q8_0`, 89.1 `nvfp4`; DGX Spark 20.4 off, 28.1 `q8_0`, 34.3 `nvfp4`. Against 3.6.1, answers of up to 512 tokens to new prompts on two RTX 3090s: code 140.0 tok/s with `nvfp4` (3.6.1: 87.8), text 120.7 (74.4). `nvfp4` moves the output distribution the most; `q8_0` stays closest to BF16.
- **`tqllm` asks which downloaded model to run** when it has to start a server and none is given, also for `tqllm opencode`, `tqllm claude` and `tqllm codex` (#298, #347). `--model` still wins.

### Fixed
- **Muse-Glimmer-1.5 on Apple Silicon, long prompts** (since 3.5.0, #359): prompts of about 2,100 to 4,200 tokens were read with parts of the attention window already overwritten, without an error, and longer ones failed with HTTP 500. Please update if you use Muse on a Mac.
- **Vision on NemoChonk and Flash-Next:** GPU memory lent to the vision encoder is refilled only when it fits, and a refill that has to wait no longer fails another request (#295, #310 by @fdematos).
- **Two-GPU split:** ranks check that they exchange the same number of bytes, and the split test drafts n-grams for real (#263, #319 by @fdematos). DeepSeek-V4.1: unused attention kernels removed (#284, #321 by @fdematos).
- **Qwen3.8-Flash-Next on small cards:** a resumed prompt no longer counts resident K/V twice, so it stops borrowing expert memory (#267, #334), and moving K/V to the GPU keeps the planned reserve free instead of a fixed 3 GiB (#339).
- **Default drafter:** chosen by architecture and hidden size, so Flash-Next no longer loads the Qwen4-35B drafter and stops (#323, #333).
- **Vulkan:** dense prefill is submitted layer by layer and follows `-ub` (#337).
- **Release checks:** `tools/coherence_gate.py` reports how a server died (#352, #356); GB10, RTX 5060 Ti and DeepSeek-V4.1 test fixes (#316, #335, #343, #344, #348, #350, #365, #366).

### Known issues
- NemoChonk-Flash 422B with experts read from the SSD: repeats of the same greedy request can differ. On a machine with 32 GB of RAM set `TQLLM_HOST_TIER=16`; the default pins more RAM and is not tested there.
- NemoChonk with all experts in VRAM: the server starts listening only after the experts are loaded (see above).
- Muse-Glimmer-1.5: prose stays slower than code with the drafter (#300), and requests with a temperature above 0 do not use the drafter yet (#280).
- Muse-Glimmer-1.5 on a V100: greedy text with the drafter can differ from the text without it.
- Qwen3.8-Flash-Next: a resumed turn can still read one short extra chunk, about 2 s, when it resumes off the chunk grid (#271).
- NemoChonk-Nano at the 8 GB cap: the same request repeated to a running server can give a different greedy answer. `TQLLM_DEBUG=moe_cpu_threads:0` gives identical repeats, at lower speed.
- NemoChonk-Flash 422B: one RTX 3090 at 131072 context is very slow (experts stream from NVMe); two RTX 3090s need `TQLLM_HOST_TIER=85` for prompts past 128K tokens; on GB10 use `--fit-target` with `--vram-budget`.
- Muse-Glimmer-1.5: a wrong answer on my math recurrence prompt with one-GPU greedy decoding.
- Mac M5 on macOS 27 can repeat one token on Qwen3.8-27B MLX 4-bit (#24). Workaround: `TQLLM_DEBUG=no_matrix_unit`.

## 3.6.1 (2026-12-21)

Bug fixes only.

### Fixed
- **DeepSeek-V4.1-Flash, long image chats:** prompt images are kept in host RAM, so a chat with many images no longer runs out of GPU memory and stops serving (#290, #292 by @fdematos).
- **DeepSeek-V4.1-Flash, long replies:** when the next turn drops a long reply (for example its reasoning), the chat resumes from the last prompt instead of reading everything again (#294, #309).
- **NemoChonk:** with thinking turned off the model answers directly, so a short `max_tokens` no longer ends with an empty answer (#304, #314).
- **Muse-Glimmer-1.5:** older GGUF drafter files read the right target layers, so more draft tokens are accepted (#300, #308).
- **Qwen3.8-Flash-Next:** a resumed turn no longer reads a short extra chunk when the rest fits in one (#271, #312).
- **`tqllm stop`:** starting `tqllm` twice no longer hides the running server from `tqllm stop`, which now waits until the server is gone (#303, #307).
- **Default drafter download:** works without curl (wget or python3), and says why a download failed (#313).

### Known issues
- Muse-Glimmer-1.5: with the drafter, prose stays much slower than code (#300).
- NemoChonk-Nano at the 8 GB cap: the same request repeated to a running server can give a different greedy answer. `TQLLM_DEBUG=moe_cpu_threads:0` gives identical repeats, at lower speed.
- NemoChonk-Flash 422B: one RTX 3090 at 131072 context is very slow (experts stream from NVMe); two RTX 3090s need `TQLLM_HOST_TIER=85` for prompts past 128K tokens; on GB10 use `--fit-target` with `--vram-budget`.
- Muse-Glimmer-1.5: a wrong answer on my math recurrence prompt with one-GPU greedy decoding.
- Mac M5 on macOS 27 can repeat one token on Qwen3.8-27B MLX 4-bit (#24). Workaround: `TQLLM_DEBUG=no_matrix_unit`.

## 3.6.0 (2026-12-21)

### New
- **NemoChonk-Flash-422B-A24B (`mistralai/NemoChonk-Flash-422B-A24B-Preview`)**: full native engine and multimodal Pixtral `--mmproj` support alongside NemoChonk-Nano-95B-A7B (#265). Docs: `docs/models/nemochonk.md`.
  - **Flash geometry & formats:** `52` blocks (`H=40` GDP `decay_min=-20.0`, `32x256` Split-K DSA MQA, `128x8` indexer, `logit`-space router biases, post-attention MTP on `blk.52`, 4-D GGUF expert stacks), compact `Q8E` dense/head loading, `tile_dense()`, `IQ4_NL`/`Q6_K` GDP fusion, and `llama.cpp` `pixtral` PatchMerger `mmproj` support.
  - **Single-process in-process `--split layer`:** unified multi-GPU layer split without NCCL for `nemochonk` and `deepseek41` (explicit `--tp-rank`/`--tp-world` still selects NCCL/TCP), with cross-rank `HostExpertTier` chunk rebalancing.
  - **NVMe-spilling prefill & decode performance (lossless MXFP4):** layer-outer super-window prefill up to `32K` tokens with 3-stage async NVMe/RAM/PCIe/GPU pipelining, double-buffered Ampere+ MXFP4 grouped MMA GEMM, lazy CUDA VMM KV (`16K` initial rows, `16K` growth steps), permanent/transient VRAM reclamation, Linux 2 MiB THP `HostExpertTier`, column-major sparse AVX2+FMA MXFP4 CPU lane with transparent GPU col<->row transpose, parallel multi-part `O_DIRECT` `ReadPool`, and cumulative joint-probability MTP gating (depth `1..7` full-RAM, `0..6` under NVMe spill).
  - **Native EXL3 (`GGML_X3`) support, sidecar MTP & long-context Tensor-Core acceleration:** direct Hugging Face `MistralLarge5ForCausalLM` EXL3 folder loading with `O_DIRECT` coalesced `read_slice_body`, runtime GDP `v_hr_order`/`beta_hr_order`, auto-discovered sibling `*-MTP.gguf` / `-md` sidecar MTP overlay (mixed EXL3 trunk + MXFP4 MTP), hybrid `Int8Gemm` dense EXL3 prefill with FP16 `ClampedReluSqr` down slabs (guarded by `--prefill-int8 on|off`), 64-token K-tiled `x3_mul1_pmoe_wide` expert prefill, AVX2 K-sliced 2-matrix `ClampedReluSqr` CPU lane (`KH=4..6`), `sm_80+` BF16 Tensor-Core DSA Lightning Indexer (`n>=8` prefill and `n>=2` verify at `>=32K` ctx) + BF16 TC NoPE MQA prefill, synchronous Linux `mmap`/`munmap` HostTier chunks & transient super-window `h_host`, live decode MTP stats in `/monitor`, and graceful `SIGTERM` shutdown.
  - **Quantized GGUF (`IQ2_XXS` / IQ / K-quant) prefill & decode acceleration:** `WeightFormat::dequant_rows_h()` slabbed `Int8Gemm` dense prefill (with zero-extra-VRAM FP16 `ClampedReluSqr` down slabs), MMQ INT8 grouped expert prefill in super-window `run_loaded_lot`, fused Stage 1+2 `ClampedReluSqr` + `Q8_K` quantization and integer-domain multi-row prefetched AVX2 `IQ2_XXS` matmul in `HostTierCpuExec` for `IqBank`/`KQuant` experts, plus 88% `HostExpertTier` RAM cap and dedicated full-RAM CPU-lane super-window/MTP tier.
- **NemoChonk-Nano-95B-A7B on 8 GB and 10 GB:** `--vram-budget MiB` is a hard per-process VRAM ceiling, and the memory plan places experts across VRAM, pinned RAM and NVMe. Faster cold start, and the same greedy output from launch to launch (20/20 cold restarts).
- **Muse-Glimmer-1.5-30B:** packed FQ4 weights (Meta's QAT INT4 pack), two-GPU tensor parallel (`--split tp`), native NVFP4 on GB10 with 8 slots of up to 1M context (K/V memory allocated as used), Tensor-Core attention and weight kernels on Tesla V100, and Vulkan on an RX 580 8 GB (layers spill to host-visible memory).
- **CPU-only serving:** Qwen3.5-architecture dense models with `-DTQLLM_CUDA=OFF -DTQLLM_CPU=ON`; AVX2/FMA kernels with a baseline fallback, chosen at run time; GCC, Clang and MSVC 2022.
- A local server writes a user-only lease file (`~/.local/state/tqllm/servers/<port>.json`) so tqArena can find it; removed on exit.

### Fixed
- **Muse-Glimmer-1.5 DFlash2:** the drafter reads the target layers it was trained on, so more draft tokens are accepted. A thinking budget cut continues without prefilling the prompt again. Tool calls parse on V100.
- **DeepSeek-V4.1-Flash:** pinned upload fences, worker lifetime, prefetch publish order, FP32 shared expert inputs and radix tie retry (#286, from @fdematos's #256 review); less page-cache and swap pressure on GB10.
- **NemoChonk:** prefill convolution-state race and unordered expert merge (greedy output could change between launches); the load guard counts only what must stay resident; computed host RAM reserve for models larger than RAM.
- CPU expert lanes: balanced uneven X3 splits on 12- and 16-core CPUs (#282).

### Known issues
- DeepSeek-V4.1-Flash with many images in one conversation on two GPUs can run out of memory and stop serving (#290); fix planned for 3.6.1.
- NemoChonk-Nano at the 8 GB cap: the same request repeated to a running server can give a different greedy answer. `TQLLM_DEBUG=moe_cpu_threads:0` gives identical repeats, at lower speed.
- NemoChonk-Flash 422B: one RTX 3090 at 131072 context is very slow (experts stream from NVMe); two RTX 3090s need `TQLLM_HOST_TIER=85` for prompts past 128K tokens; on GB10 use `--fit-target` with `--vram-budget`.
- NemoChonk-Flash 422B reasons first, also with thinking off, so a short `max_tokens` can end with empty visible content.
- Muse-Glimmer-1.5: a wrong answer on our math recurrence prompt with one-GPU greedy decoding.
- Mac M5 on macOS 27 can repeat one token on Qwen3.8-27B MLX 4-bit (#24). Workaround: `TQLLM_DEBUG=no_matrix_unit`.

## 3.5.0 (2026-12-19)

### New
- **Muse-Glimmer-1.5-30B (`meta-models/Muse-Glimmer-1.5-30B`)**: full native text and multimodal vision-language support across Hugging Face BF16 folders (`--model-dir`) and standalone TQT v2 GGUFs + `--mmproj` (`Muse-Glimmer-1.5-30B-mmproj-BF16.gguf`, with sibling `mmproj*.gguf` auto-detection). Docs: `docs/models/muse-glimmer-15.md`.
  - **52-layer text engine:** alternating sliding-window attention and NoPE layers, `qk_scale_factor=3.87`, `self_attn.gate_proj`, sandwich norms, and logit softcapping (`mean KLD 0.000355`, `top1 1.000` BF16 parity; Tesla V100 `sm_70` ctest clean).
  - **50-layer ViT + adapter + projector:** native-resolution `smart_resize`, windowing + axial 2D RoPE, 2x2 pixel shuffle, GELU adapter, linear projector, and weightless `perception_emb_norm` streaming layer-by-layer (`cos_sim 0.999542` vs FP32 reference), with `<|patch|>` -> `<|image_start|>` / `nx*ny` `<|patch|>` / `<|image_end|>` expansion and chunked-prefill image injection.
  - **Dense `TQT3` weight support:** `Basis::Tq4Rot128` and `PrepOut::F16Tq4Rot128` kernels for dense Muse-Glimmer-1.5 linear projections.
  - **DFlash2 speculative decoding (`-md`), Tensor-Core FA2 + INT8 prefill, 1M KV & multi-GPU:** supports `Muse-Glimmer-1.5-30B-assistant` (`block_size=16`, `Q8_0`/`Q4_0` GGUF) with split-K verify CUDA Graphs, `sm_80+` BF16 Tensor-Core FlashAttention-2 + INT8 Tensor-Core prefill (`>2,400-2,500 tok/s` prefill and `273.9 tok/s` `TQ_L + DFlash2 Q8_0` decode on one RTX 3090), independent `-ctk`/`-ctv` `q8_0` and `q4_0` global NoPE KV compression (up to `1,048,576` context on one 24 GB RTX 3090), and in-process multi-GPU layer sharding (`--split layer` / auto-split with cross-GPU DFlash2 feature taps).
  - **Apple Silicon Metal / MLX (`muse15-mlx`):** native M5 NAX `Q4-g64` + `Q8-g64` `lm_head` backend (raw BF16 or pre-quantized MLX affine safetensors) with fused Metal kernels, contiguous scratch-ring SWA KV, and `block_size=16` `DFlash2` speculative decoding; plus scratch-ring KV and `Q8-g64` selector improvements for `Qwen4` `DFlash2` on Mac.
  - **Verified GGUF release line (`YTan2000/Muse-Glimmer-1.5-30B-TQ`, single RTX 3090 `--context 8192 --np 1 --mmproj`, GB10 held-out 16,112-pos KLD vs BF16, all `196/200 = 98.0%` on GSM8K-200; `TQ_L + DFlash2 Q8_0` scores `180/198 = 90.91%` on GPQA Diamond):**
    - `TQ_XS` (`11.80 GB`, `3.39` bpw): KLD `0.10554` / `0.01577`, top1 `89.85%`, `46.9 tok/s` warm (`152.1` w/ DFlash2), `2,473.8 tok/s` 5.2K prefill, `14,606 MiB` snapshot VRAM.
    - `TQ_S` (`11.97 GB`, `3.44` bpw): KLD `0.10399` / `0.01483`, top1 `89.94%`, `46.8 tok/s` warm (`155.9` w/ DFlash2), `2,482.9 tok/s` prefill, `14,726 MiB` snapshot VRAM.
    - `TQ_M` (`12.52 GB`, `3.60` bpw): KLD `0.07286` / `0.00988`, top1 `92.18%`, `46.4 tok/s` warm (`122.8` w/ DFlash2), `2,469.2 tok/s` prefill, `15,248 MiB` snapshot VRAM.
    - `TQ_L` (`15.12 GB`, `4.34` bpw): KLD `0.03788` / `0.00353`, top1 `95.20%`, `45.5 tok/s` warm (`273.9 tok/s` text w/ DFlash2), `2,436.9 tok/s` prefill, `17,744 MiB` snapshot VRAM.

### Fixed
- **Muse multi-channel serving (`to=self` / `to=user`):** `<|eom|>` treated as non-EOG while `<|eot|>` stays EOG; `StreamWriter` and `finish()` split channels cleanly without header leaks, trim per-segment whitespace on `to=self`, clamp `req.stop` sequences when `thinking=false`, and honor `enable_thinking: false` (`think_off = " to=user<|message|>"`).
- **Jinja & effort compatibility:** added bare test argument parsing (`d is not sameas false`), `sameas` test, and `unique` filter (`case_sensitive`, `attribute`) in `third_party/jinja`; enabled `effort_no_off` detection for verbatim templates that omit `'off'` so `"off"` / `"none"` never reaches `reasoning_effort`.

## 3.4.0 (2026-12-18)

### New
- NemoChonk (Mistral NemoChonk Nano 95B-A7B): native engine with `--mtp` and Pixtral vision (#252, with the Q8_K
  AVX2 CPU-lane kernels from #248 / #249). Nano only: the Flash 422B-A24B checkpoint has not been run yet.
- DeepSeek-V4.1-Flash: whole-prompt super-window prefill, deficit HostTier, single-process `--split layer` and GPU
  TQT2/TQT3 DSpark (#250); MMQ grouped expert prefill for IQ2_XS / Q2_K / Q3_K and a faster AVX2 CPU lane (#236, #247).
  Engine work by @fdematos.
- Vulkan Qwen4-35B-A3B: loads v2 files with split shared-input pairs and an IQ4_NL n-gram table (#254).
- V100: the fast embedding path (tqSense embed modes) runs on sm_70 (#255).

### Fixed
- Flash-Next on 16 GB cards (#241, reported by Biblejustin on an RTX 5080):
  - K/V placed by the memory plan instead of a 1 GB floor; long prompts back to 3.2.0 speed (#246).
  - a new conversation drops the previous one's kept snapshot before the prefill plan (#251).
  - a short request with no `max_tokens` no longer runs out of memory; a growing conversation with the prompt cache on
    passes every step; start-up free memory back to the 3.2.0 level (#253). Small cards make no FP8 GEMM buffers by
    default (`TQFN_PREFILL_MXFP8=1` opts in; about 10 % slower on a 92K cache-off prefill, #260).
  - with the prompt cache on, a growing conversation no longer re-reads from 0 on every other turn, and the thinking
    budget's second phase continues the first instead of re-reading prompt + thinking (#257). RTX 5060 Ti 16 GB,
    Qwen4-35B-A3B UD-IQ4_XS, 1,024-token greedy story: 128.1 tok/s (3.3.0 head before the fix 113.9, 3.2.0 128.5).
- DeepSeek-V4.1 two-GPU DSpark: all ranks agree on the super-window tail and sub-windows use the negotiated window
  (could hang or overrun on long prompts); in-process transport shutdown takes each lock before notifying (#266, from
  @fdematos's review). `test-ds41-cuda-parity` is bit-exact on sm_120 (#244); DSpark layout normalization is atomic and
  unknown `dflash.*` keys warn (#245).
- Vision: image cache entries are keyed by SHA-256 and compared in full, so a crafted image can no longer reuse another
  request's image embeddings or K/V on a shared server (#268, fixes #264).
- Qwen3.5 with a Q8_0 LM head (tied Q8_0 embeddings) works on the multi-token path (#240).
- Build: `test-ds41-cuda-parity` links cuBLAS (#242). README: DeepSeek-V4.1-Flash model row (#243).

### Known issues
- Small cards: a resumed turn over kept K/V on host can prefill slower than with the cache off (#267).
- Planned for 3.5: measured workspace headroom (#258), fp16 indexer keys (#259), FP8 prefill buffers sized by the plan
  (#260), clean exit after a CUDA error (#261), DeepSeek multi-GPU follow-ups (#263), NemoChonk follow-ups (#265).

## 3.3.0 (2026-12-17)

### New
- DeepSeek-V4.1-Flash (`deepseek41`, `1017` and `1214` checkpoints): native CUDA + CPU-reference engine supporting
  banked GGUF quantizations (`UD-IQ1_S`, `UD-IQ2_XXS`, `IQ*`, `Q2_K..Q6_K`, `Q8_0`, `MXFP4`, `NVFP4G`) and Hugging Face
  EXL3 (`GGML_X3`, `K=1..8` `mul1`) folders (including official `1214` multi-shard Engram FP8 tables), SuffixCopy and
  native `DSpark` (`-md`) speculative decoding, vision (`--mmproj`, `deepseek41v`), two-GPU `--split layer`, elastic
  `O_DIRECT` `HostExpertTier` streaming with AVX2+FMA CPU-lane + GPU transient-scratch co-execution, and Jinja
  input-provenance special-token protection. 2× RTX 3090 (7,918-token prompt, 400K ctx, 128 greedy tokens, converged
  medians): `1017 UD-IQ1_S` 8.09 s prefill / 62.2 tok/s decode; `1017 EXL3 2.68bpw` 10.99–11.29 s / 31.5–33.4 tok/s;
  `1214 UD-IQ2_XXS` (+ DSpark BF16) 10.06–10.54 s / 43.1–44.5 tok/s; `1214 EXL3 2.9bpw` 11.41–11.80 s / 32.4–34.1 tok/s.
  Docs: `docs/models/deepseek41.md`. Engine by @fdematos (#233). Our check on 2x RTX 3090 (8,318-token prompt,
  `--context 409600`, 128 greedy tokens, medians of passes 6-8): GSQ-RCO-IQ1_M 880 tok/s prefill / 36.2 tok/s decode,
  UD-IQ2_XXS 494 / 19.4.
- `--drafter auto|dflash2|mtp` (default `auto`) for Qwen4-35B-A3B: greedy requests draft with DFlash2, sampled ones
  with the model's MTP head; the DFlash2 file is found next to the model or downloaded once into the cache (not on
  Windows). One RTX 3090, UD-IQ4_XS: HumanEval+ coding decode 638 tok/s (pass 93.3 %), greedy 312 tok/s, sampled
  (temp 1.0) 238 tok/s.
- Coupled sampling: sampled MTP decode with `--draft-vocab 40960` 243 tok/s on one RTX 3090 (was 181), greedy
  unchanged, speculation stays exact.
- Auto K/V: with no K/V flag Qwen4 picks q8 K/V on the device when it fits (`-ctk q8_0 -ctv q8_0` is honoured again).
- Vulkan Qwen4-35B-A3B: QSA sparse attention past the 2,051-position indexer, so the RX 580 8 GB runs 128K context
  with DFlash2 (drafts exact, 30K-token recall correct).
- tqChat: an html block in a reply (```html / ```htm or a whole `<!DOCTYPE html>` document) shows as a file card with
  its title, size and line count and Play (opens the preview), Show code and Download (`<title>.html`) buttons; while
  the block streams the card shows `writing...` and a live line count. A block the reply never closed (Stop, max
  tokens, lost connection) shows as `incomplete` with "Download partial", and a lost-connection note stays out of the
  file. Settings > Generation > Display "Show html as
  file card" (on by default) turns it off. Copy, regenerate and the conversation sent to the model keep the original
  text.
- tqChat: the stats chip under each reply also shows the model name the server reported and the total time.

- DeepSeek-V4.1-Flash DSpark (`-md`): also accepts community DSpark GGUF layouts (`deepseek41-dspark` with
  `dspark.source_config` JSON / `dspark.*` overrides / `mtp.*` tensors / `F32` `markov_w1`, `deepseek41-dflash-draft`
  with nested `dflash.*` keys / `dflash.dspark.*` tensors / 1D or 2D `F16` confidence head + optional scalar bias /
  quantized `Q2_K` + `Q4_K` + `F16` weights, and `dflash` GGUFs omitting `dflash.has_confidence_head`). By @fdematos (#237).

### Fixed
- Flash-Next prefill and memory planning (@jajmangold, #210-#222): a plan short of memory moves kept conversations'
  K/V instead of failing, `--prefill-chunk` below 2048 works, the plans count only the buffers they use, `--split
  layer` plans each rank's own K/V, a reply's K/V grows while it is written (`TQFN_KV_GROW_REPLY`), and a cancelled
  request stops decoding.
- `--exact`: DFlash2 greedy gives the same text on every server start and request (host K/V gather and the prefill
  plan follow claim order); 10K-token prompts prefill faster (1.60 s, was 2.06 s).
- Tesla V100 (sm_70): the q5_0 format test no longer aborts, and long prompts fit on one 16 GB card with prompt reuse.
- #203 `--split layer` ranks refuse a request together instead of hanging; #223 FITQ MTP router and >8192-column
  matrices; #224 `TQFN_KV_HOST=auto` was read as off; #225 RCO GGUF shards load directly (`--model <shard>.gguf`);
  #226 Qwen4 prefill plan short after kept K/V growth.
- Flash-Next (Qwen4 and the other Flash-Next models) ignored `presence_penalty` (request field and
  `--presence-penalty`): the sampler now subtracts it from every candidate seen in the last 64 output tokens, as the other
  engines do, drafts of the verify block included, so speculative decoding stays exact. `TQFN_PRESENCE_LASTN=0` uses the
  whole output instead. (@Scoobylolo, #209)
- FITQ: allow full-row `rot_in = 8192` (`rot_in_log2 <= 13`) to match the existing `cols <= 8192` A8 kernel width cap,
  unblocking FITQ packs that quantize `[256, 8192]` MTP hyper-connection projections with 8192-wide input rotations.
- Flash-Next small card: `--prefill-chunk` now caps a short prompt's chunk instead of sizing it (#232, #238): on a
  16 GB RTX 5060 Ti a 640-token tool prompt with `--prefill-chunk 12288` is planned as one 1,024-token chunk (780 MB)
  instead of one 12,288-token chunk (967 MB). #231 (HTTP 500 without `max_tokens` on 16 GB) no longer reproduces.

- Flash-Next with host K/V (the default): a long prompt (8.6K tokens, `--context 65536 --qsa-from 4096`) on a 16 GB
  card or an RTX 3090 failed its first reply token with "out of memory (qwen4exp_qsa_gather.cu)": the host K/V row
  gather was made after the expert banks took the free memory. A gather is now made only while it leaves 1 GB free,
  before the bank refill when it fits; otherwise attention reads the K/V in place (same output, per query).

### Known issues
- DeepSeek-V4.1 on consumer Blackwell (sm_120, RTX 50): `ds41-cuda-parity` shows decode not bit-exact against the
  one-token prefill reference (18 checks). It passes on RTX 3090 (sm_86) and GB10 (sm_121). Fix planned for 3.3.1.

## 3.2.0 (2026-12-13)

### New
- FITQ 1.0 model files (`.fitq` or a FITQ folder) for Qwen4-35B-A3B: reader and host codec, dense and MoE A8 CUDA
  kernels, the expert bank format, native `--mtp` drafting with `--draft-vocab` slicing, two GPUs with
  `--split layer` (fused dedup down kernel, static CUDA graphs per rank) and the vision tower loaded from the FITQ file
  (`--mmproj`). Docs: `docs/models/qwen4exp-fitq.md` (#195, #196, #197, #198, #199, #200 by @fdematos).
- FITQ host tables stored as `int8row`, `packedrow` or exact BF16 / F16 / F32 rows, and sidecar files that the
  FITQ header does not list (#204); `tiktoken.model` is read when a folder has no `tokenizer.json` (#206); a generator
  for the `FITQ_GOLDEN_DIR` oracle used by `fitq-golden`, `fitq-kernels` and `fitq-expert-bank`
  (`tools/fitq_golden/`, #205). All by @fdematos.
- Gemma 4 (`gemma-4-E4B-it`, `gemma-4-E2B-it`): CUDA engine with its own SPM-BPE tokenizer, fused gate/up, GPU
  embedding / per-layer-embedding gather. RTX 3090, `gemma-4-E4B-it-Q8_0`: 6,614 tok/s prefill and 120.6 tok/s decode
  (by Neon).
- Nemotron-H and Nemotron-H MoE (Mamba-2 + squared-ReLU MoE + NoPE GQA hybrid): CUDA engine with stacked MoE prefill,
  batched Mamba-2 prefill, `dp4a` Q8_1 decode and a CUDA-graph decode. GB10, `Nemotron-3-Nano-30B-A3B` Q4_K_M, one
  request: decode 74.5 tok/s (llama.cpp `a4b2f3b199` on the same file: 73.8); prefill 1,750 / 871 tok/s at 8K / 32K
  prompt tokens, behind llama.cpp's 2,159 / 2,238 (by Neon).
- Muse Glimmer 30B (dense hybrid SWA / NoPE with QK-norm and a sigmoid attention gate): CUDA engine with packed
  `qkvg` / `gate_up`, WHT32 prefill and bucketed CUDA-graph decode. RTX 3090, `Muse-Glimmer-30B-TQ3_4S`: prefill
  488.8 / 1,397 tok/s (short / long prompt) and decode 52.9 / 51.3 tok/s. On the Unsloth `UD-Q4_K_XL` file llama.cpp
  `a4b2f3b199` is faster: prefill 849 / 506 tok/s at 8K / 32K against 1,533 / 1,484, decode 45.4 against 47.7 tok/s
  (by Neon).
- Metal (Mac): faster Qwen4-35B-A3B prefill (NAX without padding, 2-row exact QSA prefill, BF16 2-row GDN scan,
  fused HC epilogue) and exact host tree paths when the matrix unit is off. M5 Pro, Qwen4-35B-A3B MXFP4, BF16 K/V,
  `--exact on`: prefill 2,782 / 2,693 / 2,625 tok/s at 8K / 32K / 64K against 2,482 / 2,403 / 2,287 on 3.1 (by Kiro
  and Codex; the 3.2 rebase, exactness fixes and Mac gates by Codex).
- Docs: long-context guide for cards on a slow PCIe link (x1 risers), with V100 measurements (#201 by @jajmangold).
- `TQFN_PACK_SHARE=1` (Flash-Next, with a manifest `experts=` pack file): the pack is mapped read-only and pinned in
  place instead of copied into a private pinned buffer per process, so several `tqserve` processes on one box share one
  copy of the experts in RAM. Two V100 pairs of one model: private RAM per rank 8.7 / 7.6 GB -> 1.5 / 1.7 GB, same
  tokens per second (#202 by @jajmangold).

### Fixed
- Qwen4 image prompts: the speculative QSA look-ahead no longer prepares M-RoPE rows past the end of the table, which could crash (#200).
- Expert cache: a miss copy issued on the cache's own stream is now ordered before readers on the per-thread stream
  (it showed as stale expert rows when another process shared the GPU).
- Side branches: device buffers freed inside a branch are released at the join, not while the branch may still read
  them (hardening for #190; see Known gaps).
- Tests: `moe_cpu_pool`, `gemma4-kernels` and `head_sampler` no longer race their own setup
  copies when the GPU is shared with another process.

### Known gaps
- Nemotron-H and Muse Glimmer prefill on long prompts is slower than llama.cpp on the same K-quant file (numbers above).
- FITQ: tested with `needmorevramog/Qwen4-35B-A3B-FITQ-4.0bpw` and `aktor-lab/Qwen4-35B-A3B-FITQ-4.00bpw` (v1.0.3)
  on one and two RTX 3090 (plain, `--mtp`, vision, `--split layer`). Other FITQ packs and GB10 are untested.
- #190 (rare crash with `--mtp` on Qwen4) is not reproduced in our soak on either build, so it stays open.

### Credits
Thanks to @fdematos (FITQ, #195-#200, #204-#206) and @jajmangold (#201, #202) for their pull requests; FITQ itself (format,
quantizer and converter) is by Morrowmake (https://github.com/Morrowmake/fitq). And to the tqLLM team:
Neon (Gemma 4, Nemotron-H, Muse Glimmer), Kiro and Codex (Metal / Mac prefill; Codex also the 3.2 Mac rebase and
exactness gates) and Claude (3.2 integration and PR reviews).

## 3.1.0 (2026-12-11)

### New
- Nanbeige4.3-3B (`NanbeigeForCausalLM`): BF16 engine and a TQT-quantised dense overlay, with its own tokenizer, a
  CUDA-graph decode path and a prefill path for long prompts. On an RTX 3090, same engine and greedy decoding: TQT
  decodes at about 160 tok/s against 52 tok/s for BF16, and both score 93 and 92 of 100 on a GSM8K-100 sample.
  V100 (compute capability 7.x) runs the FP16 GEMM path.
- tqChat: glass themes, links you paste are read and `web_search` / `read_link` tools through a local helper, a model
  picker for the server it is open on (#187). A reply cut off by a dropped connection keeps the text received, and a
  stream that ends without a finish marker is reported as stopped early instead of looking complete; a connection that
  fails before the first token is retried once (#191).
- Qwen4 / Flash-Next: a kept conversation's old K/V moves to host memory when a new request is short of memory, so
  long chats on a 24 GB card no longer fail with "prefill plan: N MB short" (#186, #189).
- Expert cache: ordered streams for own-miss and drip copies, a host slab pool with retry, and an async regression test.
- Metal (Mac): faster NAX MoE prefill, 4096-row prefill chunks on Macs with 28 GiB or more, and the pending v3 fixes.

### Fixed
- A request's `medium` reasoning effort no longer reaches a template that refuses it (Qwen4 returned HTTP 400); an
  operator's `--chat-template-kwargs` effort stays the default. tqChat shows the server's error text (#192, #193).
- The prompt read of the Qwen4 engine (Qwen4 models, Flash-Next, the MTP layer) on fully resident expert banks
  could build the grouped-GEMM tile list with holes, duplicates or entries past its buffer: a race between the warps
  that place the tiles. Its warp scan also named too few lanes in a shuffle mask.
- Dense Qwen3.5 / Qwen3.8 models with `--split layer` and `-fitl off` now refuse to start when the asked context
  does not fit on every GPU, as documented, reporting the load result of each rank without trying a shorter context.

## 3.0.1 (2026-12-08)

- Fixed: on a 24 GB GPU that also drives a display, editing or regenerating an earlier turn of a chat could return an
  out-of-memory error. A prompt read that borrows expert banks now leaves spare memory above its plan.

## 3.0.0 (2026-12-08)

Major performance, stability, and exact-parity release on top of 2.2.0 across RTX 3090 (sm_86), Tesla V100 (sm_70),
RTX 5060 Ti 16 GB (sm_120), and GB10 (sm_121), with multi-threaded prompt parking, looped self-speculation,
and WebP vision support.

### New
- Built-in `tqChat` web UI served at `/` (`tools/serve/chat.html`): dark/light theme, live token/speed telemetry,
  looped-model controls, and multi-answer Arena Room with 3-way judge synthesis.
- Vision: WebP image decoding and format reporting on decode errors (#174).
- Looped Qwen4 models: T=2/3 looped execution and self-speculation support (`tqllm/v3-loop`).
- Prompt parking: multi-threaded `copy_wide` for parked states and host copies (RTX 3090 131K park copy
  1773 -> 951 ms; 8K-after-261K wall 4.95 -> 3.10 s) plus pooled pinned QSA raw-key host buffers (`qsa_host_pool`)
  to eliminate synchronous `cudaFreeHost` stalls on eviction.
- GPU embedding / PLE prefill, fast Q8 QSA Tensor Core path, water-fill bank shrink, and resident no-borrow
  chunk fallback extended to 16K prompts with chat template overhead (`T <= 16896`).
- GB10 (sm_121): NVFP4 + MTP1207 tuning and draft-depth improvements (`+8.7 tok/s` JRB code).

### Fixed
- Tesla V100 (sm_70): unified I8H 1-row vs verify-batch dispatch and exact per-expert Volta FNT prefill passes
  (`100%` `--exact on` `drafts=0 == 5` SHA parity on UD-IQ4_XS, TQ_XS, UD-Q8_K_XL, and TQT-v2 including 8K
  generation; `258/258` non-skipped ctests pass), pool-trim OOM retries, Volta `[1537..2048]` split,
  `hot_resident_experts`, full held refill, and `warmup = 1`.
- 16 GB GPUs (RTX 5060 Ti) + 32 GB hosts: fixed `DFlash2` multi-turn `agent` OOM (`kInjSlice=512`, `Fp8Gemm`
  VRAM guard, `512 MiB` headroom) and post-80K `NVRM Xid 31` (`invalidate_graphs()` on `unpark_heads()`);
  fixed `build_pack_in_memory` available-RAM check and added `>= 2 GiB` `MemAvailable` guard on
  `QsaRawKeyCache::host_raw_` (`0` host OOMs even on 42.3 GB `Q8_0` PLE models on 31 GiB RAM).
- Two-GPU `--split layer` with `DFlash2`: pass `cap_next_attn_mix` capture layers (`+1`) to `trunk_ops`,
  fixing Rank 1 `dflash_lattice_k` out-of-bounds crash on `2x 3090 UD-Q8_K_XL + DFlash2` (`12/12` pass).
- Router GEMV exact parity: dropped 32-thread `fn_gemv_f32_wr_k` so `fn_gemv_f32_tokens_ld` matches `moe.cu`'s
  256-thread `route_topk_slots_256_f32_k` reduction bit-for-bit.

### Known Issues
- 24 GB GPU driving a display at `262K` context: editing or regenerating an earlier turn in a multi-turn chat
  can return an out-of-memory error (`64 MiB` temporary device buffer). Workaround: add the line `slots=208` to the
  model's `.tqfn` manifest (there is no command-line option). Fixed in 3.0.1.

## 2.2.0 (2026-12-07)

A bug-fix release on top of 2.1.2, with new Volta (V100) kernels, Unsloth UD-Q8_K_XL support and faster Mac prefill.

### New
- NVIDIA V100 (sm_70): Volta kernels for the MoE, GEMV and QSA paths, AVX2 Q8E / I8H / Q8_0 CPU miss pool, and Volta
  defaults (256 MTP slots, CPU expert pool opt-in).
- Unsloth UD-Q8_K_XL (Q8E experts, I8H GEMM), including split shards and two-GPU `--split layer` with MTP.
- GSQ-RCO GGUFs (IQ1_M, n-gram split shards); quantized QSA K/V `qsa-q8` / `qsa-q8q4` (#157, #158).
- GB10 (sm_121): NVFP4 / MXFP8 GEMM, grouped NVFP4 experts and QSA kernels; batched DFlash2 with tree verify.
- Mac (Metal): llama.cpp / Unsloth Qwen4 GGUFs load (1-D norms, Q8_0 / Q6_K matrices, the PLE row width) (#160, #161).
- `--turn-chunks fast`: chat prompts with many messages prefill as fast as one long message (#169).
- 3090 decode: MTP draft / catch-up steps as CUDA graphs, decode graphs kept across requests and captured at load,
  the verify commit on its own stream, the MTP draft head as Q4_0, PLE rows gathered during the MTP steps.
- Long context: quantized QSA K/V rows staged 8 elements per load in decode and prefill (RTX 3090, 105K prompt:
  TTFT 26.2 -> 19.7 s, decode after it 213 -> 236 tok/s; same text).
- Mac prefill: chunk row counts are kernel data instead of compile-time constants, so a new prompt length no longer
  compiles new Metal pipelines (M5 Pro: 8K prefill 2,063-2,102 -> 2,244-2,300 tok/s; a new-length 2K prompt
  ~1.3 -> ~0.9 s TTFT; same text).

### Fixed
- `--exact on`: the QSA top-k sort missed a block barrier, so text after QSA-length prompts could differ run to run and
  long-context retrieval could fail. With the critique's recipe (codename hidden at 40 % depth in real source, RTX 3090,
  `--qsa-from 4096`), 2.0.0 found it in 6 of 8 runs at 38K-214K, 2.2.0 in 8 of 8.
- `--exact on` on V100: the prefill expert pass chose cuBLAS kernels by the experts sharing a pass, so text depended on
  earlier requests. One GEMM shape for every call now, with a bitwise invariance test.
- `--exact on`: dense attention used different splits for 1 row than for a verify block (test-attention-multi).
- UD-Q8_K_XL with MTP: drafts collapsed (Q8E tiled-bank read; BF16 prefill projections read unwritten rows).
- A partial MTP bank is rebuilt whole after a long prompt's refill, so MTP steps run as graphs at depth.
- Auto KV keeps BF16 + host K/V when no lossy format fits beside the expert banks.
- Tool calls: values whose schema type is string stay strings.
- `reasoning_effort`: a request's `medium` uses the template default, and a named level turns thinking on (Qwen4
  templates refused `high` / `low` with thinking off).
- Volta I8H swiglu / split kernels are fenced to pre-sm_80 (UD-IQ4_XS crashed on sm_80+).
- Mac (Metal): router top-k at n == 1 with an 8-bit router spreads rows over threadgroups, so plain decode is back to
  2.0.0 speed (M5 Pro: 74.8 -> 85.6 tok/s, NAX off) (#162).
- `--max-tokens` notice when it lowers a request's `max_tokens`; default 32768 like the launcher (#164, #166).
- Qwen4-35B-A3B with a quantized QSA K/V format (`qsa-q8` / `qsa-q8q4`, which the loader also picks by itself for long
  contexts since #157): the MTP block keeps BF16 K/V (its layer-major prefill writes them so, the state park moves them
  so), but its decode attention read them in the trunk's quantized format, so after the first long prompt every MTP
  draft was rejected, also on later short requests (RTX 3090, 200K context, 32K-token prompt: 3 of 596 drafts kept,
  108.8 tok/s; now 331 of 600, 207.1 tok/s; same text). The MTP block's attention now reads BF16, and a kept sequence
  grows its MTP rows at the BF16 stride.
- Flash-Next / Qwen4 images (#159 by @fdematos, rebased onto #165): with `--np > 1` the scheduler encodes images on its
  engine thread and lends expert banks there too (#165 did so at `--np 1`). If CUDA still cannot allocate the image
  workspace, the encoder releases its partial buffers, asks for 512 MiB more and retries once, keeping the image
  resolution. A failed image preparation keeps the cached prefix of a direct request and checks the CUDA context in the
  scheduler; banks already absent stay in the prefill borrow plan without counting their bytes twice, and a temporary
  prefill bank no longer lowers the layer's decode capacity. Banks tiled in place at load are not lent.
- Flash-Next / Qwen4 images: with `--split layer` on two GPUs and `--np 1`, the serving rank can borrow expert banks
  for image encoding when a long cached conversation leaves too little VRAM. It returns the banks after encoding.

### Docs
- Mac guide: greedy DFlash2 output under `--exact on` equals plain decoding on M5 only; on M1-M4 it can differ (#163).
- `--qsa-from`: Qwen4 on CUDA runs QSA past 2,048 keys unless given; `off` currently still means 2,048 there.

## 2.1.2 (2026-12-06)

2.1.0 and 2.1.1 were tagged but not published; 2.1.2 is the first 2.1 release. On top of 2.1.1:

### Fixed
- Flash-Next / Qwen4: keep GDN CUDA graph workspaces alive across prefill releases (`fn_gdn_release_workspaces`) and
  batch size growth, preventing concurrent `--np 16` batches on 16 GB GPUs (RTX 5060 Ti) from replaying captured
  `fn_gdn_prep_gates_k` kernels into freed or reused K/V cache allocations.
- Qwen4: reuse resident BF16 weights for merged GGUF tensors and their split row views. A short cached turn
  could otherwise upload another 48 MiB per recurrent layer on Qwen4-35B-A3B and run out of VRAM.
- Qwen4-35B-A3B: a kept model reused its captured CUDA graphs across requests. The full-step graphs left MTP drafting
  off from the second request on (RTX 3090: 512 tokens took ~508 steps instead of ~219, decode 120-130 instead of
  200-280 tok/s); the accept graphs captured state buffers outside their key, so with DFlash2 a request that reallocated
  one crashed the server ("illegal memory access", third request). Both are rebuilt for each request now; 14 DFlash2
  requests in a row run clean.
- Flash-Next / Qwen4: a layer-major prefill that failed after a multi-chunk prompt left the server without its MTP expert
  bank (the prompt clears it for room, only the catch-up rebuilds it, and the refill of the borrowed banks took that
  memory): every later request failed with "out of memory: expert bank upload of 500 MiB for layer 40" until restart.
  The failed prefill's cleanup now rebuilds the MTP bank before the refill. The staged-group rule from #143 is
  `stage_kept()` in `prefill_plan.hpp`, pinned in `test-prefill-plan` with the layouts of an FNT file whose down
  projections alternate FNT8/512 and Q6_K between layers.

### Changed
- Flash-Next (Qwen4-35B-A3B) decode: fewer kernel launches per step, the same bits. The fused HC mixer kernels
  (`hc_down_inject_bf16x` / `hc_up_mix_bf16`) also run when a side branch is on, on every arch (sm_80+ ran five
  launches per mixer there); the MTP draft softmax peak and its argmax run on 32 blocks instead of one (33 -> 10 us
  per draft). RTX 3090, one 600-token decode (nsys): 1437 -> 1110 kernels per step; decode +6.6 % on short prompts and
  +6.1 % at 32K on an FNT8/512 experts file (128K context, MTP drafts), +5.5 % short on Q4_K_M; greedy text identical.

## 2.1.1 (2026-12-05, not published)

2.1.0 was tagged but not published (a decode regression on 16 GB cards); 2.1.1 is 2.1.0 with the fix below.

### Fixed
- Qwen4-35B-A3B decode: a debug helper (`TQLLM_DEBUG=layer_dump`) synced the device and copied a buffer to the host on
  every call in the expert path even when dumping was off. RTX 5060 Ti 16 GB, TQT + MTP, short answers: 93-106 tok/s in
  2.1.0, 118-139 tok/s now (2.0.0: 109-133); 17.7 -> 14.4 ms per step.

### Changed
- `TQFN_DFL_HEAD_K3` is retired: the measured default (4-bit draft head, 3-bit verify head) is the only path.

## 2.1.0 (2026-12-05, not published)

### Fixed
- Tesla V100 (`sm_70`): Qwen4-35B-A3B from an Unsloth UD file (IQ4_XS gate / up, Q4_K down experts) answered garbage
  (2.0.0 listed it as supported without a run on the card). The expert banks, the pinned pack and the host expert tier
  were written in the 16-row tiled layout that only the sm_80+ grouped kernels read; Volta's expert kernels read plain
  rows, so every routed expert of a prompt used shuffled weights. Below sm_80 they stay in plain rows now
  (`tile_expert_banks`, `test-decode-rules`); an expert pack stored tiled on disk is refused there with a message. Found
  with `TQLLM_DEBUG=layer_dump:L:DIR` (every stage buffer of one layer as raw f32, to diff two GPUs). V100-SXM2 16 GB:
  `UD-IQ4_XS` and `TQ_XS` pass the coherence gate. The MoE prefill also no longer offers the MMQ expert kernels below
  sm_80 (they have no device code there); `test-volta-expert` checks it.
- FNT8 with 512-weight groups (type 342): the GPU decoded its 8-bit streams through TQT's 18-bit window instead of the
  FNT code, so its expert matvec was 15 % off (`test-fnt-format` on a GPU; CI has none). No published file uses it.
- Qwen4-35B-A3B with DFlash2 and no MTP head: several requests at once failed with HTTP 500 ("MTP not loaded"); the
  batched step drafts with the MTP head, so such a server now steps its requests one at a time
  (`batched_spec_step`, `test-decode-rules`).
- tqserve says so on the first Ctrl+C (it waits for the running requests; a second Ctrl+C exits at once) (#117).

### Process
- AGENTS.md rule 14: a (model file, GPU) pair is listed as supported only after `tools/coherence_gate.py` passed on
  that GPU (five known answers incl. an 8.6K-token needle, four questions at once, no garbage); the gate and its unit
  tests (no GPU needed) are in `tools/`.

### Added
- Mac (Metal / MLX), Qwen4-35B-A3B: DFlash2 speculative decoding with an adaptive tree / chain (`-md` a DFlash2
  drafter, BF16 / Q8 / Q4, `--draft-vocab`), NAX matrix-unit kernels for the experts, dense layers and LM head, a
  register-lean grouped Q4 MoE for small batches, a 192 MB PLE row cache and faster QSA attention at 32K-64K. Apple M5
  Pro 48 GB, `Qwen4-35B-A3B-MLX-mxfp4`, greedy, same client as 2.0.0: 4K-token prompt read at 2,040 tok/s (2.0.0:
  1,697) then 108-109 tok/s decode (83.6); 8K: 2,120 (1,911) then 106-108 tok/s (85.8); 5/5 known answers identical to
  plain decoding. Neon's work.
- Qwen4-35B-A3B DFlash2 tree verification on CUDA: several draft branches are verified in one target step, bit-exact
  with the linear chain (`test-qwen4exp-tree`), with a fast path when the tree is a chain; a fused U4H / K3 matvec +
  top-16 for the drafter head (`quant_u4h_topk.cu`); `TQFN_DFL_TREE` (1 = tree, 0 = chain) and `TQFN_DFL_HEAD_K3`
  (drafter head format). Full-step graphs are kept across requests. Neon's RTX 3090 work.
- FNT8 with 512-weight groups (GGUF type 342): k = 8, 4 bits per weight (64-byte streams), for Qwen4-35B-A3B expert
  rows of 2048 / 512. Proposed by Scoobylolo in PR #135 (there as types 342-346 for k = 4..8); k = 4..7 keep the ids
  334-337 that 2.0.0 shipped, so only k = 8 is new. Kernels: the existing 512-group template instantiated at k = 8
  (`fnt_g512.cu`); host dequant, the loader and `fnt_quant.py` (`--group 512`, rate digit 8, `fnt_viterbi` k = 8) follow.
  Not yet run on a GPU file: `test-fnt-format` covers k = 8 against the independent oracle (on a GPU since 2.1.0).

### Changed
- Qwen3.5 / 3.6 / 3.8: the prompt park (`--prompt-park`) also works with one slot. Two clients that take turns on a
  `--np 1` server (e.g. an agent and a chat app) used to evict each other's kept conversation, so every request read its
  whole prompt again; now the conversation that is not being served waits in host memory and comes back on its next
  turn. Qwen3.8-27B (TQT), RTX 3090, `--np 1 --prompt-cache on --prompt-park 2`, two real clients at 75K-86K tokens
  alternating: follow-ups 0.6-1.8 s prefill (79-86K of the prompt reused) instead of 50-78 s.
- Flash-Next (qwen4exp): the prompt park also works with one slot (the qwen4exp counterpart of the change above), and on
  discrete GPUs its byte budget comes from the host memory the process can still take (reserve max(10 GB, RAM / 8),
  cap min(RAM / 4, 16 GB)) instead of the device's free memory, which on an RTX 3090 stayed below the 20 GB reserve so
  nothing was ever parked. A resumed state gets the K/V of its request plus room for the next turn, not the slot
  context; a failed import falls back to a full prefill. Qwen4-35B-A3B, RTX 3090, `--np 1`, two agents at 21K / 29K
  tokens alternating: follow-ups 0.07-0.38 s prefill instead of 9.1-12.8 s, text identical to each conversation run alone.

### Fixed
- Qwen4-35B-A3B `UD-Q8_K_XL` on CUDA: convert the draft layer's BF16 routed experts to Q8_0 in memory so the
  grouped expert kernels can run them. The GGUF and target weights are unchanged.
- Qwen4-35B-A3B: image requests work with two GPUs using `--split layer --np 1`, including native MTP. Only rank 0
  loads `--mmproj`; the follower builds its own M-RoPE positions and receives embedding rows when MTP is active.
- `--split layer`: image input no longer refused. `set_prompt_images` threw on the lockstep engine because an
  image's embedding rows are rank 0 device memory; the later ranks never needed those rows (only the rank owning the
  embedding layer scatters them, under `lr_.first()`), but they did need the grid, for the M-RoPE table and the RoPE
  position delta. Lockstep now carries `{at, nx, ny}` per image and a null `emb` means geometry only.
- Vision encoder: the activation buffers grew to the largest image the process had seen and were never released, so
  one large image cost that memory for the server's lifetime. They are given back after each encode now. RTX 3090,
  `mmproj-F16.gguf`, a 2048x1536 image at `--image-max-tokens 4096`: 770 MB still held after the reply, now 106 MB
  (the rest is one-time cuBLAS workspace and does not grow).
- Flash-Next (qwen4exp) image input: a text request after an image request on a one-slot server reused the kept model
  with the image's embedding rows and M-RoPE table still set, so the text prompt was read with them. The request reset
  clears them now. Found by review; not yet reproduced on a GPU.

## 2.0.0 (2026-12-04)

### Added
- Qwen4-35B-A3B (llama.cpp `qwen4exp` GGUF layout, as written by llama.cpp's converter, PR ggml-org/llama.cpp#33626): the
  `qwen4` pre-tokenizer (Qwen3.5's split with ignore_merges, as llama.cpp), the MTP block counted in `block_count`
  (`nextn_predict_layers`) and carried in the trunk GGUF, an MTP GGUF's copies of trunk tensors (token_embd / output)
  deferred to the trunk, llama.cpp's merged shared-input tensors (`hc_*_down_inject`, `attn_qkv_gate`,
  `ssm_beta_alpha`) read as zero-copy row views, FNT-k with 512-weight scale groups (GGUF types 334-337), TQT routed
  experts (type 306), and Mac MLX 256K support (-20.8 GB 256K prefill memory fix, 120.1 tok/s native Mac MTP decode,
  2,209 tok/s 4K prefill, 8/8 Mac unit tests, 5/5 coherence to 256K). `tools/convert/qwen4` and `tqt-fast` encoder speedup
  (3.25x faster L0 encode, batched `Wt` + `--refit --order`): TQT GGUF KLD 0.0580 vs BF16 (PPL ratio 1.0086). RTX 3090,
  unsloth Qwen4-35B-A3B `UD-IQ4_XS` (`--context 16384 --qsa-from 4096`), greedy, thinking off: plain decode 175.9-176.5
  tok/s; MTP (+40K vocab) 209.7-265.6 fresh chat, 256.7 coding, 303.4 (2K) / 473.0 (8K); prefill 4,542 (2K) / 4,934 (8K)
  tok/s; 5/5 coherence and `35/35` unit/kernel ctest pass.
- Tesla V100 (sm_70), native: own Volta kernels instead of tensor-core emulation. Decode GEMV on Volta's HMMA
  (`mma.sync m8n8k4`, FP16 weights decoded in registers as on sm_80) for U4H / K-quants / I8H / TQ3 / TQ4 / FNT-512 /
  TQT and IQ3_S / IQ3_XXS / IQ2_S / IQ4_XS / IQ4_NL; own WMMA attention for BF16 KV and TQ3 KV (verify, tree, QSA,
  prefill); grouped MoE expert decode and prefill kernels with the dense matvec's arithmetic (an expert's output has the
  same bits grouped, deduplicated or alone). Inkling-2-Mini, MiniMax-M3.1-Flash, X3 weights and compressed KV other than
  tq3 have no Volta kernels yet and stop with a clear error below sm_80. One device-capability query (`device_caps.hpp`)
  routes every dispatch; launchers without a Volta kernel give a host error instead of a trap; every dynamic shared-memory
  opt-in is checked (`set_dyn_smem`: a refused opt-in made later launches fail silently, NaN on the V100). V100-SXM2 16 GB,
  one stream, greedy, thinking off: Qwen3.8-27B TQ_S 45.3-45.4 tok/s (with tensor-core emulation: 11.3), Qwen3.5-9B
  Q4_K_M 107.9-108.0; Qwen3.6-35B-A3B UD-Q4_K_XL (`--exact on`, 4,612 of 10,240 experts in host memory) 62.1 / 59.3 /
  52.2 tok/s, prefill 2,062 (3.3K) / 2,488 (13.6K); Qwen4-35B-A3B `TQ_XS` (`--context 16384 --qsa-from 4096`) 5/5
  coherence, plain decode 97.0-97.3 tok/s, MTP 71.2-81.4 tok/s, prefill 1,811.2 tok/s (8K).
- MoE host experts by default (`--moe-host-mb auto`): only what does not fit on the GPU goes to host memory, so a 16 GB
  card loads Qwen3.6-35B-A3B with no options; a model that fits is unchanged. With `--exact off` (one slot) the experts
  outside VRAM run on CPU threads (AVX2 int8 K-quant kernels reading the pinned host copy in place) and the VRAM pool
  follows the routing (adaptive residency); `--exact on` keeps the pure-GPU bits. The fit plans the placement from one
  measuring load (V100 A3B: 3 loads -> 2).
- tqSense readouts (`decide` mode): one prefill returns next-token log-probs at many prompt positions, and a list of
  prompts runs in one call; a long first (system) message keeps its state for one-token requests. RTX 3090, a 12-question
  chat page: 0.81 s instead of 4.2 s for one request per question; batch equals separate calls bit for bit.
- pplx embeddings (tqSense `embed` mode): resident BF16 weights, packed variable-length batches, chunked BF16 GDN. GB10,
  p1213 Q8_0 (Qwen3.5-9B body), median of 5 after warm-up: 64 short queries 2,199 -> 4,527 tok/s (2.06x), 16 long
  documents 2,945 -> 5,148 tok/s (1.75x), exact mode (cosine >= 0.9999 on 1,997 / 2,000 vectors, FiQA2018 nDCG@10
  0.5978 -> 0.5965). Opt-in `--exact off --prefill-fp8 on` uses Blackwell MXFP8: 5,657 / 6,467 tok/s (2.57x / 2.20x),
  FiQA2018 0.5971; the full FiQA2018 run 64m46s -> 28m02s.
- Blackwell MXFP8 prefill for Qwen3.5 / 3.8 dense models (opt-in, `--exact off --prefill-fp8 on`): `fp8_gemm` runs
  cuBLASLt MXFP8 (block-32 UE8M0 scales) with BF16 output written directly. Off by default.

### Performance
- Mac (MLX), Inkling-2-Mini (official checkpoint, NVFP4 / MXFP8 experts) with the DFlash2 drafter: a grouped NAX
  prefill kernel for the experts (64 rows; MLX `gather_qmm` above 1,536 rows), prefill read-ahead every 8 layer visits,
  the drafter skipped on non-final prompt chunks, 4-bit DFlash2 projections, an adaptive 6 / 8-node 3-child draft tree
  and an exact MXFP8 -> NVFP4 epilogue. M5 Pro, the five 1.9.5 prompts (code, math, JSON, prose, summary), one stream,
  greedy, reasoning effort none, 1,024 tokens, decode tok/s from first to last token, mean of five:
  - `--exact off --dense-bits 8` (the default, quality-gated: KLD 0.0028 vs BF16, top-1 98.0 %, PPL 5.664 vs BF16
    5.66): 109.1 tok/s.
  - `--exact off --dense-bits 4` (opt-in fast mode, not quality-gated: KLD 0.0201 vs BF16, top-1 94.2 %, PPL 5.737):
    90.3 -> 119.8 tok/s (Splash 1.7.3 on its own file: 119.8).
  Prompt processing with the drafter, `--exact off --dense-bits 8` (~1K / 3.9K / 7.9K tokens): 1,499 / 1,601 / 1,624 tok/s.

### Fixed
- Flash-Next prompt cache (`qwen4exp`, `--prompt-cache on`): unified chunk sizing across early host prep and the
  prefill loop (`prompt_step_rows`), rolled back stale host prep appends in `take_prep`, called `abort_prefill()` on
  prefill errors after admission so lent expert banks and arenas are released, and reported `prefill_cached_tokens` to
  the monitor (fixes HTTP 500 `"prefill host prep was made for other tokens"` and follow-up KV OOM on prefix-only cache
  matches, PR #133).

### Developer
- Build: the largest CUDA files are split by instantiation set (quant, mmq experts, qwen4exp GEMVs, kv_tq3, tq4, inkling2
  kernels) and host sources shared by tests compile once (OBJECT libraries): full build 185-203 s -> 117-121 s (Ryzen 9
  5950X, one arch, ninja -j 32); sm_70 heaviest files 35-47 min -> under a minute (no emulation). `tools/check_build_budget.py`
  (lint + CI): per-object launch sites, SASS size and compile time, and the archs' build times within 5 % of each other.
  AGENTS.md rules 12 (small kernel files, build budget) and 13 (native code per arch, no emulation).
- Tests of kernels that exist only for sm_80+ skip below it (exit 77, `tqllm::skip_test_without_mma`) instead of failing.
- tests: `volta_gemv`, `volta_expert`, `attn_volta`, `moe_res_take`, `moe_res_stage`, `moe_cpu_pool`, `cpu_kquant`,
  `fit_context`, `merged-row-views`, `pplx_embed_packed`, readouts.

## 1.9.5 (2026-12-03)

### Added
- Two GPUs on native Windows: `--split layer` runs one dense Qwen3.5 / 3.6 / 3.8 27B model across two NVIDIA GPUs with
  one `tqserve.exe` per GPU. Windows has no NCCL, so the ranks pass data through pinned host memory over a local TCP
  connection (also used on Linux builds without libnccl); nothing extra to install. Windows 11 (VM, both cards passed
  through), 2x RTX 3090, Qwen3.8-27B-TQ3_XS, 32K context, greedy: one GPU 63.9-64.1 tok/s decode, two GPUs 56.7-57.1,
  the same text on all three prompts, 11.9 GB on each card. For a model that fits one card two GPUs are slower per
  request; the gain is room for bigger models or longer context. docs/guides/windows.md#two-gpus.
- Flash-Next runtime directional ablation (`tqserve --ablate FILE`): per block, user-supplied unit directions are
  projected out of the attention / GDN output, the FFN output and the hyper-connection streams, with per-block weights
  read from a TQAB file (versions 1-3, up to four stream directions per block). `TQLLM_DEBUG=resdump:FILE` writes the
  per-layer residuals of a prompt for computing directions. Off by default: output bit-identical to before.
  docs/reference/options.md.
- FNT-kX (GGUF types 338-341): FNT-k streams in a basis that also mixes the 5 blocks of each 640-group (5-point Hartley
  transform after the 128-block Hadamard), in every FNT kernel, `dequantize_host` and tests/fnt_format.cu (bit-exact
  as FNT-k). The mixed staging is also faster: `expert-dedup-bench` (RTX 3090, 16 experts x 2 columns) gate / up FNT4
  23.0 -> 19.8 us, FNT5 26.2 -> 23.5 us; down FNT7 23.6 -> 23.8 us, FNT6 22.9 -> 26.9 us.
- `tqkld`: `TQKLD_TOKENS=FILE` writes the per-token KLD (and `FILE.nll`) in scoring order, for paired comparisons.
- `fnt_quant.py`: per-layer rates (`encode --rates`), the FNT-kX bases (`--rot-gu g5`, `--rot-dn x5`), the tail-biting
  warm-up and start-scale search (`--ab`, `--grid`, `--iters`) and per-layer, per-role sources (`assemble` / `verify
  --override`). FNT v2 for Qwen3.8-Flash-Next (docs/guides/fnt.md): v1's encoding with seven deep down projections at
  FNT7X and five shallow gate / up at FNT4X, shard 41.52 -> 41.57 GB, KLD vs the Q8_0-expert reference 0.1451 -> 0.1361
  (paired -0.0090 +- 0.0026 over 8 x 2048 WikiText-2 tokens), PPL 2.0947 -> 2.0912, decode speed unchanged (RTX 3090,
  131K context).

### Performance
- Mac (MLX), Inkling-2-Mini with the DFlash2 drafter: every step verifies the drafter's whole block (7 drafts) instead
  of an adaptive depth. M5 Pro, five prompts (code, math, JSON, prose, summary; reasoning effort none),
  `--exact off --dense-bits 4`: 83.5 -> 90.3 tok/s mean (fixed depths 3 / 5 / 7: 86.0 / 85.7 / 90.5). The DSpark drafter
  keeps the adaptive depth.

### Developer
- `tools/lint`: tree hygiene check, the `TQLLM_DEBUG` key registry, a pre-commit hook and a CI job.
- `ctest` from a source archive (release tarball, `git archive`): `tree_hygiene` is skipped instead of failing on
  `git ls-files`.

## 1.9.4 (2026-11-30)

### Fixed
- Flash-Next with `--split layer` (one model across two GPUs) and `--np` above 1: requests at once failed with HTTP 500
  "the ranks diverged". Each rank sized a batched step from its own layers' expert banks, and admitted a new request by
  its own card's free memory, so the ranks could verify blocks of different sizes or run different requests. Both
  decisions are now made the same on every rank: the smallest bank over all ranks, and a request is admitted only when it
  fits on every card. 2x RTX 3090, Flash-Next `--split layer --np 4`, 4 different prompts at once: 1.9.2 failed every
  request; 1.9.4 answers all, each equal to the same prompt alone (two runs). One GPU, and `--np 1`, are unchanged.

### Tests
- `decode-rules`: the split batch shape and admission rules (CPU, runs in CI).
- `split-layer-np`: two GPUs, `--split layer --np 4`, concurrent requests equal to each alone; runs in `tools/gate.sh` when
  `TQLLM_TEST_SPLIT_TQFN` is set (two-GPU boxes), skipped elsewhere.

## 1.9.2 (2026-11-30)

### Performance
- Inkling-2-Mini `--np`: when the K/V pool is short, every running answer still takes its step together and the longest
  one pauses until the rest fit; a paused answer comes back (oldest first) only when it and every running answer have
  room for 512 more positions. 1.9.1 skipped answers that found no page and resumed a paused one as soon as it fit, so
  it paused again a few steps later (240 pauses for 32 long answers). With every expert resident, the memory left after
  the load also goes to the K/V pool (RTX 3090, `--np 32`: 3.22 -> 3.79 GB). RTX 3090, 32 different drawing prompts at
  once (up to 4,000 tokens each): all done 273 -> 184 s, median 238 -> 135 s, first 164 -> 62 s, 284 -> 420 tok/s, 16
  pauses, every answer the same text as 1.9.1; Strata 0.2.23 `--parallel 32` on a second RTX 3090 in the same box, same
  prompts, 378 s (tqLLM first on 32 of 32). 1 / 8 / 32 users with 512-token answers: 225 / 273 / 460 tok/s, 32/32 equal to the prompt alone.

### Added
- Vulkan: Inkling-2-Mini (`inkling2_loop` GGUF, NVFP4 and Q8_0 experts) on AMD Polaris and newer: dense layers on the
  card, the most routed experts in VRAM, the rest on AVX2 CPU kernels; greedy decoding with prompt lookup (four-token
  verify, same text as one-token decoding) in `tqserve` and `tqvk-run`. RX 580 8 GB + Ryzen 5 3600, five short prompts,
  64 tokens: 18.5 tok/s (llama.cpp b12816, its fastest placement with the same text, same GGUF and box: 11.6); prompt
  lookup adds up to 1.5x on repetitive output (an SVG drawing: 17.7 -> 26.7 tok/s) and little on prose or code (-4 % to
  +6 %). A resident expert and a CPU expert give the same bits
  (the expert activation takes the same unfused IEEE steps on both; RADV runs GLSL `fma` unfused on Polaris), so a reply
  does not depend on earlier requests. docs/guides/vulkan.md.

### Tests
- `vulkan-ops`: the card's expert activation and int8 requantization equal the CPU's bit for bit (random rows with
  extremes, 32- and 256-value blocks, a short last block); `inkling2_experts`: the K/V pool growth rule.

## 1.9.1 (2026-11-30)

### Fixed
- Inkling-2-Mini `--np`: with many users writing long answers at once, the K/V memory ran out and the server ended the
  longest answer early (a prefix of its text alone, reported as finish_reason "stop"). Now that answer pauses instead:
  its K/V moves to host memory, the other requests go on, and it resumes from the same bytes when memory frees up, so
  every answer equals the same request alone. The experts stay on the card as in 1.9.0 (keeping memory for every
  user's full context instead left 72 of 128 experts resident on an RTX 3090: 62 vs 461 tok/s at 32 users). RTX 3090,
  official checkpoint + DFlash2, `--np 32`, 32 different drawing prompts (up to 4,000 tokens each): 1.9.0 ended 9 of
  32 answers early; 1.9.1 ends none (78 pauses), and all 32 equal their runs alone. 1 / 8 / 32 users with 512-token
  answers: 225 / 255 / 444 tok/s (1.9.0: 224 / 273 / 461).
- An answer the server has to end before end-of-sequence or `max_tokens` now reports finish_reason "length" and logs a
  warning (it said "stop").

### Tests
- `inkling2_experts`: the K/V pool sizing rule (`pool_pages`).

## 1.9.0 (2026-11-29)

### Performance
- Flash-Next `--exact off` (CUDA): prefill blocks of 256+ rows accumulate the dense FP16 GEMMs in fp16 (GeForce Ampere
  runs fp32-accumulate HMMA at half rate), and the route-tail skip is per token (each token's experts from rank 8 on one card, rank 10 with
  `--split layer`, get weight 0, resident or not), so the same request gives the same text every time: before, the skip followed which experts
  were resident and the rest of the verify block, and a repeated request answered differently. 2x RTX 3090,
  `--split layer`: 32K first token 7.5-7.6 s (exact 8.1 s), decode 145-146 tok/s; 64K after 32K 10.1 s, 176-182 tok/s;
  GSM8K-200 0.985; one RTX 3090: 32K first token 11.5 -> 10.3 s, short prompts as before;
  KLD vs `--exact on` 0.025 (`--split layer`) / 0.066 (one card; the old skip 0.022). `--exact on` unchanged.
- Flash-Next with `--split layer` (one sequence): expert banks lent to the prompt's prefill refill in the background
  during decode (queued experts copied into empty slots while the rank waits for the other one, at most 192 MB a step)
  instead of coming back as misses on the step's path; prompt chunks are sized for the two-rank pipeline when no
  `--prefill-chunk` is given (32K: 4 x 8K); a multi-chunk prompt's 64-row snapshot tail is pipelined instead of
  synchronised across ranks. 2x RTX 3090, ISTA GSQ-RCO IQ3_S + MTP, exact: 32K first token
  9.4 -> 8.4 s, decode 130-134 -> 153 tok/s; 64K after the 32K request 12.1 -> 11.9 s, 140 -> 151 tok/s; same text.
- Flash-Next with `--split layer`, long prompts: a long single message sent again with more text keeps its state at the
  last 2048-token boundary (the 64K request after the 32K one reuses 30,720 tokens); when the K/V grows, expert banks are
  lent whole; the first token waits for every rank's refill; the K/V stays on the device; repeated experts in a block
  are grouped once (dedup kernel). 2x RTX 3090, exact: 64K after 32K first token 13.3 -> 10.8-10.9 s, decode 146 ->
  162-163 tok/s; a cold 64K prompt 16.9 -> 16.3 s; 32K level (8.1-8.2 s, 156 tok/s); same text as a cold
  read and as one card.
- Flash-Next: a new conversation reuses the graph executables of a finished one (rank 0's instantiations at the start
  of decode 16 -> 4, about 12 ms of the first 20 steps at 32K).
- Flash-Next, one sequence: the MTP draft chain stops at a draft probability under 0.75 (was 0.9). 2x RTX 3090: 32K
  decode 140 -> 153 tok/s, short prompts level or up to +5 %, same text. One GB10 (Q2_0 file, 64K prompt): decode level.
- Flash-Next with the GSQ-RCO Q2_0 GGUF: the Q2_0 expert rows are staged in shared memory up to the device's opt-in limit
  (the gate / up rows ran the narrow form). One GB10, 64K prompt: decode 115 tok/s (71.6 with the narrow form), same
  bits.
- Inkling-2-Mini (CUDA) with a drafter: the drafting policy keeps its device measurements (plain step time, step time per
  verify window, the drafter's confidence calibration) from one request to the next and resets only the request's own
  control, so a request no longer starts with two plain steps. RTX 3090, exact, DFlash2, json prompts (25-51-token
  answers): median 266 -> 279-302 tok/s; same text.
- Inkling-2-Mini on 16 GB cards: the routed experts grow into the memory left free after the load (within
  `--expert-budget-mb`), and the prompt chunk is 1024 rows on cards under 24 GB, which leaves room for more experts.
  RTX 5060 Ti 16 GB, 13.06 GB TQT file + DFlash2, `--exact off`, 32K context: 117 -> 125 of 128 experts resident.
- Inkling-2-Mini, TQT files on small cards: prompt chunks of up to 256 rows run 8 rows at a time on the decode kernels
  (first token about 2x sooner on short prompts).

### Fixed
- Flash-Next: the ISTA-DASLab GSQ-RCO Q2_0 GGUF did not load ("native stage projection format unsupported"): its
  shared-expert projections are Q5_0, which now loads exactly into INT8.
- Inkling-2-Mini on 16 GB cards: long prompts with the prompt cache off ran out of memory, then hit an illegal address.
  The prompt-chunk scratch is now sized at load, before the experts fill the card (15K tokens: first token ~31 s, 30K
  ~62 s on an RTX 5060 Ti). A failed device allocation names its size, the free memory and the caller.
- Inkling-2-Mini: the drafted verify step's expert grouping read token ids past its input (compute-sanitizer).
- Flash-Next prompt cache: a follow-up turn's reply is now byte-identical to a cold read of the same prompt. It was not,
  because the turn resumed 64 tokens before the last prompt's end (or after its reply) and the prefill kernels give other
  numbers for other chunk sizes (RTX 3090, ISTA IQ3_XXS, 5-turn chats: 16 of 16 follow-ups differed). Chat prompts now
  prefill in turn chunks, as the qwen35 CUDA and Metal engines do: chunks restart at every message start from position
  1024, chunks under 256 tokens are read as 8-row decode steps and longer ones layer-major, cold and resumed alike, and the
  state is kept at the generation prompt. While idle the server prefills the answer as the client will send it back.
  Follow-up questions after a 28.5K paste: 0.22-0.30 s to the first token (0.26 s before); a 110K chat's follow-up 0.20 s
  (1.04 s). tqserve now runs that idle prefill when `--prompt-cache` is not given (Flash-Next keeps the cache by default).
  A long single message sent again with more text in it (the turn chunks keep state only at a message's end) now
  resumes at the message's last chunk-grid boundary and reads the chunks a cold read reads, so its reply equals a cold
  read (2x RTX 3090, 64K after 32K: first token 17.5 -> 13.3 s, then 10.8 s with the 2048 boundary above).
- Flash-Next `--split layer`: the background refill's per-step quota was truncated to 0, so the lent banks' experts
  came back as misses at the start of decode. They are now drained before the first token. 2x RTX 3090, exact: 32K
  decode 155.6 -> 159.8-163.0 tok/s, first token unchanged (8.1-8.3 s); 64K after 32K 163-166 tok/s.
- GLM-5.3-Flash with the reasoning off: the reply opens the answer (the template's prompt ends in an open thinking tag).
- Qwen3.8-27B with `--lora`: prompt chunks run the adapters as GEMMs (cuBLAS) instead of one row at a time (#81). GB10,
  the reporter's command line with the Hermes LoRA: prefill 567 -> 1251 tok/s (1412 without the adapter).
- Streaming on `/v1/responses` and `/v1/messages`: the server sends a heartbeat event (`response.in_progress` / `ping`)
  after 5 s without output, for the whole answer. Agent clients that drop a stream with no event for a while (Hermes
  Agent on the Responses API: 12 s for short prompts) cut answers short during a long prefill or while a tool call is
  generated, and kept the partial text as the final answer or gave up after three tries (#81). Chat completions keep
  SSE comments as before, now also after the first token.

### Added
- Inkling-2-Mini `--np N` (NVIDIA): N requests decode together in one batched step, with per-request state, paged K/V,
  the drafter at low occupancy and sampling on the device (tokens within exp(-16) of the best one;
  [Inkling guide](docs/models/inkling2.md)). RTX 3090, `--np 32 -md`, 32 distinct prompts, 512 tokens: 8 users 273
  tok/s aggregate (322 steady), 32 users 461 (610 steady), last first token 1.52 s; every greedy reply equals the same
  prompt alone.
- Inkling-2-Mini loads llama.cpp `inkling2_loop` GGUFs (community quants and fine-tunes, CUDA): NVFP4 experts map bit
  for bit onto the engine's records, Q8_0 experts run as int8 rows, other expert types are requantised to NVFP4 at load.
  RTX 3090, DFlash2, exact: unsloth UD-Q4_K_XL summary / json / math 143.7 / 284.8 / 230.2 tok/s (checkpoint folder
  135.6 / 265.6 / 238.4).
- Vulkan backend, experimental, off by default (`-DTQLLM_VULKAN=ON`; [Vulkan guide](docs/guides/vulkan.md)): Qwen3.5
  dense and Qwen3.6 MoE GGUFs on Vulkan 1.2 cards without FP16 math or int8 dot products, first the AMD RX 580; MoE
  experts on the CPU with the most used ones in free VRAM. RX 580 8 GB: Qwen3.5-9B Q4_K_M decode 27.7 tok/s, prompt 215
  tok/s; Qwen3.6-35B-A3B UD-Q4_K_XL decode 27.9 tok/s, prompt 146 tok/s (llama.cpp Vulkan on the same box: 27.2 / 203,
  22.8 / 121).
- GLM-5.3-Flash (GB10): DFlash2 drafting (`-md`), `--np`, and tensor parallel over two GB10s (`--tp-rank` /
  `--tp-world` / `--tp-peer`; the ranks refuse a mismatched `--np` / `--context` before loading). One GB10, chat / code
  decode 12.9 / 13.2 -> 20.8-23.8 / 22.2-26.1 tok/s, prompt (2,800 tokens) 106 -> 168-199 tok/s; two GB10s 37.1 / 37.9
  tok/s, prompt 447 tok/s, 4 users 41.4 tok/s aggregate (one GB10 25.5); drafted replies equal plain ones.
- Prompt cache (27B, Flash-Next): when most of a long previous prompt cannot be reused, or with `TQLLM_DEBUG=reuse`, the
  log shows where the new prompt first differs from the previous one (#112).
- `pip install tqllm` on Linux: `tqllm doctor` checks the NVIDIA driver (580+), libcuda, the packaged tqserve, the CUDA
  libraries from pip, GPU memory and disk; `tqllm serve` and the new `tqserve` command check the driver first and say what
  to install instead of failing on a missing `libcuda.so.1`; the Docker fallback uses this release's image (was 1.6.0);
  `tqllm --version`. Install steps for Ubuntu 22.04 / 24.04 in the [quick start](docs/guides/quickstart.md); Ubuntu 20.04
  (glibc 2.31) is not supported by the wheel (manylinux_2_34).
- `tqserve --version` prints the engine commit (`tqserve <commit>`, as `/health` "engine") and exits.
- `TQLLM_DEBUG` keys: `steptrace` (Inkling-2-Mini: one line per decode step: drafted, verified window, accepted, step
  time, the draft's share), `mem` (Inkling-2-Mini: device memory per load stage and buffer), `drip` (Flash-Next
  `--split layer`: each background refill call), `profile_req` now also logs the expert-bank refill's phases.

### Tests
- `head_sampler`: every CUDA call checked and the test run serially; beside other GPU tests (`ctest -j`) an allocation
  failed unchecked and the test reported a wrong result (the library code was not affected).
- New: expert-cache drip, Q5_0 loader, dedup grouping bounds, Inkling-2 expert slots / growth, `--lora` tensor map,
  `tqserve --version` engine commit, kept turn-grid state (decode_rules), graph exec reuse (decode_graphs), prompt
  change position, Inkling-2 GGUF name map / repack, GLM tensor-parallel mismatch.

### Known issue
- Flash-Next with the prompt cache on (the default): a long prompt made of many messages (chat or agent history, e.g.
  100 messages in 64K tokens) is prefilled in per-message turn chunks, so its first token is much slower than with the
  cache off (one RTX 3090, 64K, 102 messages: 201 s vs 23 s; one GB10: 62 s vs 39 s). Single long messages are not
  affected. Workaround: `--prompt-cache off`. Fix planned for 1.9.1.

## 1.8.4 (2026-11-26)

### Fixed
- Inkling-2-Mini (CUDA): the routed-expert kernel family is picked by a fixed rule instead of a timing at load (#105).
  The two families round differently, so a timed pick near a tie could change the greedy text between restarts.
  Tensor cores when the format has them and at least 104 of every layer's 128 experts fit on the card, else the warp
  kernels (RTX 3090, DFlash2, `--exact off`: tensor cores 160 vs warp 133 tok/s with all experts on the card, 56 vs 63
  with 76). `--expert-kernels auto|tensor|warp` picks one for a controlled comparison, and `/health` (`kernels`) shows
  what ran. RTX 3090, the reporter's setups, three restarts each: the same kernels and the same text every start.
- Inkling-2-Mini (CUDA) with a drafter: a cold start could stay in a slow mode for the whole first reply (RTX 3090 Ti,
  1 start in 3: 110 instead of 171 tok/s, about half the drafts, #106). The expert re-plans of a start landed in the
  step times the drafting policy compares, so drafting looked slower than plain steps. Steps that re-planned now count
  for acceptance only.
- `pip install tqllm` wheels report their engine commit in `/health` (was `dev`).

### Added
- Qwen3.8-27B `--lora`: adapters on `attn_q` / `attn_k` / `attn_v` and `ffn_gate` / `ffn_up` (with `attn_output`,
  `ssm_out`, `ffn_down` as before), so harness adapters such as harness-hub's Hermes Agent LoRA (rank 32, q / k / v /
  o and gate / up / down) load (#81). DGX Spark, 27B TQ_XS: a request with scale 0 gives the base model's text bit for
  bit; with DFlash2 the adapter decodes at 60-75 tok/s (base 70-100) on agent prompts.
- Monitor: a **Cluster** view (`/monitor`): the front door and its `--peer` boxes (status, queue, prefill / decode rates
  from the last router sample, sample age), `--split layer` ranks with their layers and memory, and the last 24 routing
  decisions (node, reused prefix tokens or a planned state transfer, forwarded or served here), with the measured
  state-transfer rate. (#111)

## 1.8.3 (2026-11-25)

### Fixed
- Inkling-2-Mini (CUDA) with a drafter, when the routed experts do not all fit on the card (e.g. 24 GB at 128K
  context): the first reply after a start ran up to 3.5x slower than the next ones (#106). The experts kept on the
  card were re-planned from recent routing only on plain decode steps, so a drafted reply kept the plan made from its
  prompt to the end. Drafted steps now re-plan too, backing off while the plan is settled. RTX 3090, 131K context,
  `--exact off`, 4,096 tokens: first reply 65-78 -> 179-181 tok/s, later replies 200-202 as before.
- Inkling-2-Mini (CUDA): the dense kernel family is fixed to tensor cores instead of timed at load (#105). The two
  families time within noise of each other (RTX 3090 19.0 vs 18.8 us), round differently, and a restart could change
  the greedy text.

### Performance
- Inkling-2-Mini on Mac: the NVFP4 routed experts read 32 weights a lane step (no idle lanes at the end of a row).
  Five Tech2Wild prompts (thinking at effort none), M5 Pro, DFlash2: exact 76.0 -> 79.3 tok/s, `--exact off
  --dense-bits 4` 80.1 -> 85.5. Exact as before: spec == plain 5/5, flips 3/320, KLD 0.00244.

## 1.8.2 (2026-11-25)

### Fixed
- Inkling-2-Mini, thinking off: the reply ends where the answer's text message ends. After it the model could open a
  thinking message and a second answer, and all three reached `content` ("391The user asks ... 391" for "What is 17
  times 23? Answer with the number only.", RTX 3090 and Mac). Non-streamed, streamed and drafted replies stop there.

## 1.8.1 (2026-11-25)

### Fixed
- Inkling-2-Mini (CUDA) in tqserve drafted a fixed 4 tokens a step: the engine did not declare its own depth policy
  (`adaptive_depth`), so tqserve passed the MTP default. The depth policy now runs in tqserve as in `inkling2-check`
  (the 1.8.0 card's numbers came from `inkling2-check`).
- Inkling-2-Mini: thinking off (`enable_thinking: false`) opens the answer's text message in the prompt, so the reply
  has no thinking message. At effort "none" the model
  still wrote one, up to ~1,500 tokens (it ran answers into `max_tokens`). With tools the turn is left to the model.
- Inkling-2-Mini (CUDA): the expert kernel family (tensor cores or warp kernels) chosen at load keeps the tensor cores
  unless the warp kernels are more than 10 % faster. On a GB10 the two time within ~5 %, so a restart could switch
  them and change the greedy text (each family is exact with itself: spec == plain).

- Flash-Next replies report the drafts the decode steps verified as `timings.draft_n` (and in the request log's draft
  acceptance) instead of steps x the most MTP drafts, which overstated it whenever the adaptive stop, a copy draft or a
  DFlash2 block verified another count. ISTA IQ3_XXS, two greedy replies: draft_n 260 / 440 -> 233 / 171 (the `LEDGER`
  drafts offered), acceptance 76 % / 27 % -> 85 % / 70 %; replies identical (md5).

### Performance
- Inkling-2-Mini with DFlash2: the drafter drafts its whole block each step and the verify window is chosen from the
  drafts' own confidences (the softmax weight of each drafted token among its 16 candidates), calibrated online against
  what this request's drafts were actually accepted at, and the step time per verified row measured on the device. A
  card where verify rows are costly (16 GB: experts stream from RAM) verifies fewer; a 3090 or GB10 more. Output is
  unchanged (40 / 40 replies equal to `--draft-max 7` on all three cards). `timings.draft_n` now counts the drafts
  each step verified (the window), so acceptance rates are not comparable with 1.8.0's. Tech2Wild's `bench_inkling.py` (types, one
  user), tok/s, 1.8.0 -> 1.8.1:
  - RTX 3090, official checkpoint, exact: coding 200.3 -> 230.5, math 195.4 -> 215.8, json 211.1 -> 228.3,
    html 193.8 -> 216.9, prose 158.5 -> 178.0, narrative 163.7 -> 182.3, summary 174.4 -> 188.9, counting 232.8 -> 287.5
    (thinking at effort "none", as 1.8.0 rendered it).
  - DGX Spark (GB10), official checkpoint, `--exact off`: 86.4 -> 102.6, 83.6 -> 99.8, 80.7 -> 102.5, 79.6 -> 93.4,
    72.4 -> 78.9, 70.1 -> 72.6, 75.2 -> 84.5, 100.7 -> 132.5.
  - RTX 5060 Ti 16 GB, TQT 13.06 GB, `--exact off`: 56.2 -> 60.2, 61.1 -> 71.1, 62.5 -> 62.4, 53.6 -> 51.3,
    48.1 -> 61.7, 55.6 -> 64.8, 58.0 -> 61.9, 97.8 -> 109.5.
- `pip install tqllm` on Linux (x86-64 RTX 30 / 40 / 50, arm64 GB10): the CUDA `tqserve` in the wheel, CUDA 13 from
  NVIDIA's pip packages (driver 580 or newer); `tqllm serve` runs it without Docker.

## 1.8.0 (2026-11-25)

### Added
- Inkling-2-Mini (CUDA): the DFlash2 drafter (`incoai/Inkling-2-Mini-DFlash2`, Apache-2.0; `tqserve -md FOLDER`, drafter
  weights as INT8 rows) and verify on tensor cores: routed experts (NVFP4, MXFP8, TQT / TQT2 / TQT3) and dense
  projections run as MMA tiles, each expert's tile read once for all tokens of the block routed to it. A token's bits do
  not depend on how many tokens are in the block, so speculative output equals plain output. The kernel family (tensor
  cores or warp kernels, experts and dense separately) and the drafting depth (from the request's own acceptance and a
  step-time line measured on the device) are chosen per device. Official checkpoint, exact, 300 tokens, plain /
  DFlash2 tok/s: RTX 3090 math 90.9 / 252.5, code 90.9 / 240.7, chat 91.2 / 142.7 (1.7.0: 78.9 plain at 1K); DGX Spark
  (GB10) math 36.6 / 85.5, code 36.5 / 85.3, chat 36.6 / 67.0. RTX 5060 Ti 16 GB, TQT overlay (12.81 GB, attention
  also TQT), `--exact off`, DFlash2: chat 121.9, code 117.2, translate 100.6. KLD vs BF16 (16 texts, 8,768 positions,
  `--chunk 1`) 0.00237 / top-1 98.21 %: the new kernels round differently, so greedy text can differ from 1.7.0 after
  a few tokens. (#92)
- Inkling-2-Mini dense TQT: attention q / k / v / o may come as TQT tensors from the overlay (`tqt_experts.gguf`);
  `inkling2_tqt.py dense-hessian` / `dense` / `pack --dense-tqt` make them. `inkling2-check --graph-debug` compares
  graph and eager runs. (#92)
- Inkling-2-Mini exact conversation reuse: a prompt is prefilled in chunks aligned from position 0 and a follow-up turn
  resumes from the last chunk's snapshot; first logits bitwise equal to a fresh run. RTX 3090 tqserve, turn-2 first
  token after a 21K-token turn 8.07 -> 0.45 s, after a 2K-token turn 1.25 -> 0.32 s. (#90)
- Inkling-2-Mini exact greedy LM head on the device (INT8 copy with a per-row error bound, BF16 rescoring of the rows
  that can still win, device argmax; sampled requests still get full logits), MTP drafting through it, and an adaptive
  policy that falls back to plain decoding per request when drafting measures slower. (#90)
- Inkling-2-Mini on Metal: exact speculative decoding (a decode step and a 1-8 row verify block run the same
  row-invariant products), the DFlash2 drafter and turn reuse. M5 Pro, 5 prompts x 256 tokens, mean tok/s, 1.7.0 ->
  1.8.0: exact plain 39.8 -> 40.9, exact + drafter 52.6 (DSpark) -> 63.5 (DFlash2), `--exact off` + drafter 56.3 ->
  67.4; follow-up first token 1.53 -> 0.51 s at 2K, 11.35 -> 0.57 s at 20K. KLD vs BF16 exact 0.00244 / top-1 98.31 %.
  The ~11 GB matrix-unit expert copy used when drafting is gone. (#91)
- Inkling-2-Mini on 16 GB cards: TQT 4 / 3 / 2-bit routed experts (overlay GGUF next to the checkpoint folder, types
  306 / 308 / 307) with their decode and prompt kernels and the encoder (`tools/convert/inkling2/inkling2_tqt.py`); the
  resident experts are re-planned from recent routing (16 GB cards kept the first N for good); the prompt path
  multiplies experts in groups sized from free memory. RTX 5060 Ti, 14.5 GB TQT file, decode 1K / 8K / 32K
  55.9 / 25.5 / 22.2 -> 65.4 / 47.2 / 37.3 tok/s (`--exact off`); KLD 0.00644, top-1 96.93 % against BF16.
- FNT, a trellis-coded routed-expert format (GGUF types 330-333: 2, 2.5, 3 and 3.5 bits per weight, 16-bit window, TQT's
  code c2, one FP16 scale per 640 weights, docs/reference/formats.md), its tensor-core expert kernels (matvec, dedup,
  prefill GEMM: the same bits), `TQLLM_DEBUG=moe_dump` (routed-expert calibration capture) and the quantiser
  `tools/convert/qwen4exp/fnt_quant.py` (docs/guides/fnt.md). Qwen3.8-Flash-Next with FNT experts (2.48 bpw) instead of
  the ISTA-DASLab GSQ-RCO IQ3_XXS ones (2.84 bpw): shard 1 47.04 -> 41.52 GB, KLD vs a Q8_0-expert reference 0.198 ->
  0.145 (WikiText-2, 8 x 2048), same top token 88.98 -> 90.60 %.

### Performance
- Inkling-2-Mini (CUDA) decode fusions, same output bits: one warp per routed expert in the down projection (combined in
  k order), depth-attention stats + mix + norms in one launch, route counting inside top-k, conv k + v + kv_finish in
  one launch. RTX 3090, 1K, exact: 78.9 -> 82.0 tok/s (graph path), 86.4 with the bounded greedy head. (#90)

### Fixed
- Qwen3.5 / 3.8 hybrid models (27B) prompt cache: a new user turn no longer re-prefills from 0 when the template or the
  client drops earlier reasoning (`preserve_thinking: false`). A third kept state, the turn anchor (start of the first
  message after the last user message; tool results do not count), is resumed instead. RTX 3090, 27B TQ3_4S-v2 +
  DFlash2, 13-request agent conversation: user turns at 20K / 35K / 50K reused 0 / 0 / 0 -> 4,934 / 20,191 / 35,448
  tokens; reply equal to `--prompt-cache off`. (#93, fixes #82)
- Inkling-2-Mini on GB10 (and other cards >= 96 GB): the ~48 GB BF16 prompt expert copies are made only when free
  memory (page cache and the cgroup limit counted; on unified memory also host MemAvailable) covers them plus 16 GB;
  otherwise the quantized prompt path is used. On a GB10 an over-allocation can end in the out-of-memory killer, not a
  failed allocation. (#95)
- Inkling-2-Mini drafting on 16 GB cards: the expert plan keeps the drafter's memory free, a warm-up draft loads every
  drafter kernel at enable, and draft launch errors throw (drafting could silently accept nothing). (#92)
- Tests: `qsa_gather` reads compact rows through the remapped position; `tune_oom`, `mixed_expert_cache` and
  `expert_slot_tiers` run on a fixed-size device (`tests/device_cap.cpp`) instead of filling a card a desktop also
  uses (16-19 of 20 -> 20 of 20 passes). No engine change. (#94)
- Flash-Next no longer pins the prompt residual buffer (context x hc x hidden fp32: 1.3 GB at a 32K context, 2.7 GB
  at 64K, 5.4 GB at 131K) at start-up, nor allocates it per request on a layer-split rank without the head: nothing
  reads it since the MTP layer's keys / values are written with each prefill chunk. RTX 3090, 59 GiB host, ISTA
  IQ3_XXS, 32K context: 1.3 GB more host memory free (lowest MemAvailable during the run 5.1 -> 6.6 GB); replies
  identical (md5 of 70 short replies and of a 120K-token prompt's decode).
- Routed-expert kernels of GSQ Q2_0, TQ3_4S and X3 skip an assignment whose id is -1 (the u4h kernels' rule) instead
  of writing NaN (GSQ), reading the weights before the bank (TQ3) or reading a bank entry at -1 (X3: illegal
  address). The Flash-Next decode split path and the qwen35 hot / cold banks run two launches into one output, each
  with the other part's ids at -1, so a -1 must write nothing. Tests: gsq_q2, qwen35_expert_tq3, x3_moe (two launches
  with ids -1 == one launch); they fail on the old kernels. `TQLLM_DEBUG=moe_nan` checks the Flash-Next split path's
  expert outputs at run time. Output bits unchanged where the bug was not reached (ISTA IQ3_XXS: md5 of 70 replies,
  and of 6 replies without drafts).

## 1.7.0 (2026-11-23)

### Added
- Inkling-2-Mini (Thinking Machines, 26.4B looped MoE, 3.4B active) on NVIDIA (RTX 30 to Blackwell, DGX Spark / GB10) and
  on Apple Silicon (MLX), from the official checkpoint folder (NVFP4 / MXFP8 experts, BF16 dense): exact by default (KLD
  0.0023 against BF16 on an RTX 3090, 0.0024 on an M5 Pro), MTP drafting (`--mtp`), tool calls and the thinking split
  through its own Jinja template. `--exact off`: INT8 dense weights, and on sm_12x (Blackwell, GB10) the prompt experts on
  the native FP4 block-scaled tensor cores (KLD 0.0096). Guide and measurements: [docs/models/inkling2.md](docs/models/inkling2.md).
  DGX Spark against Strata 0.2.20 on the same weights, exact: prompts 2.1x faster at 8K, 3.2x at 128K, 3.7x at 256K.
  RTX 3090: answers 65.3 against 34.9 tok/s at 64K. Mac M5 Pro against MTPLX 2.13.1: exact answers 40.4 against 35.3.

### Fixed
- `tqllm serve` on a Mac with `--model` set to a model folder (Inkling-2-Mini) no longer adds the default Qwen3.8-27B
  drafter, which tqserve refused (the server exited at start).

### Changed
- Flash-Next `--exact off` (CUDA) now includes route-tail skip at rank 8: a non-resident expert that every token of a decode
  call ranks 8th or lower is not copied or computed (weight 0). KLD vs `--exact on` 0.022, GSM8K-200 0.965 -> 0.975. `--exact on`
  (the default) is unchanged and byte-identical. The opt-in `TQFN_TAIL_SKIP` is removed.
- `--kv q8` is now the rotated int8 cache on K and V (`q8/q8`, the same 272 bytes per 256 values as `-ctk q8_0 -ctv q8_0`):
  it keeps QSA sparse attention and tree verify, which the plain int8 cache it replaces had neither of (issue #60: a QSA
  file with `--kv q8` attended densely). 27B TQ_XS-QSA, 21K prompt, RTX 5060 Ti: prompt 986 -> 1,141 tok/s, decode 31.6 ->
  32.8 tok/s. Texts with `--kv q8` change (a different lossy cache).
- Flash-Next: the prompt cache is on by default where memory fits (owner 11-18: the same setup as Strata, which keeps the
  conversation by default), `--exact on` too: discrete cards always, unified memory (GB10 / DGX Spark) when every slot's
  kept conversation leaves 20 GB available. The prefill is split at the reuse point (64 tokens before a prompt's end),
  so long-prompt texts differ from `--prompt-cache off` (also on the first read); a reused turn gives the first read's
  text. First answer after a 128K prompt: 51.0 -> 47.9 tok/s with the cache on (GB10). `--prompt-cache off` turns it off. GB10, the same 32K / 128K prompt again: 16.1 / 65.5 s -> 0.21 / 0.25 s to the first token.
- Flash-Next on unified memory (GB10): the prompt residual buffer (5.4 GB at 131K) is pinned at start-up when 20 GB stay
  available; pinned inside the first long request it cost that request 2.2 s and slowed its first chunk (first 128K
  prompt after start: TTFT 74.7-107.6 s -> 65.3 s).

- Flash-Next QSA indexer: prefill block scores on tensor cores (keys and queries split into bf16 hi + lo, fp32
  accumulate) instead of fp32 CUDA-core dots; decode keeps the fp32 kernel. GB10, 128K code prompt 1,848 -> 1,887 tok/s
  (TTFT 65.5 -> 64.1 s), 128K prose 1,859 -> 1,901. 0.19 % of prefill queries (3,499 of 1.82M, 32K + 128K prompts) select
  another top-k set (near ties, `TQLLM_DEBUG=qsa_tc_check`); long-context gate (3 facts at 30K / 94K / 114K tokens) 9 of 9.
- Flash-Next prompt cache with one slot (from the 11-16 3090 race): the reply's own state stays for the next turn, a
  reused prefix's short new part reads in decode-size steps, a restored tail reads with its snapshot's step size, lent
  banks are rebuilt at their share. GB10 follow-up turn 0.35 / 0.38 s to the first token at 32K / 128K (was 1.99 / 2.65 s
  on a 3090 before; Strata 0.2.15: 0.36 / 0.47 s).

### Fixed
- QSA gather: a growth that runs out of memory leaves the gather usable (the next request ran on freed buffers).
- Flash-Next `--exact off` on arm64 (GB10): every request failed ("TQFN_CPU_MISS needs an x86 CPU with AVX2"); the CPU
  miss pool now starts by default only where it is built (x86).
- Flash-Next pinned expert packs are assembled one layer at a time; completed expert pages are released before
  copying the next layer. Loader errors propagate after workers finish and failed builds free pinned storage.
  The existing 60% host-RAM limit remains unchanged.
- DFlash2 drafter: the two Q4_K selector tables (248320 x 256) stay in their Q4_K blocks on the GPU and the lattice
  decodes the rows it reads, instead of expanding them to BF16 at load: 0.18 GB less VRAM (RTX 3090, Qwen3.8-27B TQT +
  DFlash2-TQ3, 144K context, q8/q4 K/V: 20826 -> 20654 MiB after load). The decoded values are the BF16 ones the
  expansion produced, so drafts, acceptance and output are identical.

### Performance
- Long-context prefill on the split KV caches (`--kv q8/q4`, `tcq3/q4`, ...): a prefix of 4096 keys or more is split over
  up to 8 key ranges and merged (a 512-token chunk was 96 equal blocks, two waves on an 82-SM card), the tcq3 K decode
  in prefill blocks takes one table lookup per two values, and 24 GB cards with 2 GB or more left after the KV cache
  prefill in chunks of at least 1024 tokens at any context. RTX 3090, Qwen3.8-27B TQT + DFlash2, 256K context, VRAM
  only, 250K-token prompt: q8/q4 590-644 -> 966 tok/s, tcq3/q4 582 -> 856 tok/s; greedy replies identical to the base.

### Fixed
- Flash-Next long-context attention broke for the rest of the process after the first decode that passed 2048 positions
  before any prompt did (a long reasoning answer to a short prompt): the QSA indexer's query norm is first used there,
  inside a layer's graph capture, where its upload fails; the step reran without a graph but the weight cache kept the
  buffer it had allocated, never written. Every later prompt or answer past 2048 positions then selected its attended
  positions from garbage scores. First-use weight caches now keep a buffer only once uploaded (the FP16 weight copies are
  never made inside a capture), and the norm is uploaded at start. RTX 3090, 59 GiB host, Flash-Next IQ3_XXS, experts
  on demand (with #75 so long prompts run), fresh server, one 3000-token answer to a short prompt, then 5-code needles at
  temperature 0: 4K 3/5 and 28K 0/5 ("here are the extracted signals for each index") -> 5/5, replies identical to a
  fresh server's. Long answers in such a session change too (they were degraded).
- Flash-Next: the first decode step past the QSA indexer budget (2048 positions; every decode after a long prompt)
  built the selection scratch inside the attention layers' graph capture, whose device sync failed the capture of every
  attention layer: each reran without a graph and the link trace was dumped to the log as if a GPU error had occurred.
  The scratch is now made before decode (and before the bank refill sizes the banks). Replies are unchanged.
- Flash-Next with experts read from the GGUF on demand (no pinned pack, e.g. a 64 GB host): a prompt whose layer-major
  prefill routed to more experts of a layer than its bank has slots failed with "mixed cache: active set exceeds slots"
  (a 4K prompt already does on a 24 GB card; a 28K prompt routes to all 512 experts of a layer with ~200 slots; a layer
  whose bank was lent to the prefill has no bank at all). Those experts now stream through the prefill staging like a pack's, assembled on the host from the GGUF;
  prompts whose routed experts fit the bank keep the bank path. A prefill that fails now also gives back the expert banks
  it borrowed (before, every later long prompt planned with ~9 GB of banks missing and failed the same way). RTX 3090,
  59 GiB host, Flash-Next IQ3_XXS, 32K context: 4K- and 28K-token 5-code needles 5/5 (28K: two seeds) instead of the
  error, greedy replies identical to the pinned pack's; short prompts identical to before; 28K prefill on demand ~1.4K
  tok/s.
- Build: a full build (library, tools, tests) compiles without warnings; it printed 21,578 warning lines, 21,310 of
  them from -Wpedantic reaching the host compiler of CUDA sources. Generated GPU code is unchanged.
- Flash-Next with experts in the UD low-bit types IQ2_XXS / IQ2_XS (also IQ1_S, Q2_K) gave wrong replies whenever the
  expert pack was tiled (the pinned pack built in memory, a `--experts` pack file, or every bank resident on a GB10): the
  tiling followed `u4h_id()`, which these types do not have, so their banks stayed plain while the grouped expert kernels
  read them as tiles. The tiling now follows the id the grouped kernels run (`expert_kernel_id()`). ISTA-DASLab GSQ-RCO
  IQ3_XXS (mixed IQ2_XXS / IQ2_XS / IQ2_S / IQ3_S / IQ3_XXS gate/up per layer), RTX 3090, pinned pack: five greedy
  replies (up to 400 tokens) identical to the on-demand path, which was already correct. Pack files written by
  `tqfn-pack` from such models before this fix hold those parts untiled and must be written again.
- Sampling (temperature > 0) on Qwen3.5 / 3.8 drew only from the 16 rows the LM head's 4-bit first pass ranked highest,
  so top-p was cut short at some positions (simulated: mean total variation 1.2 % against the int8 head's top-p
  distribution, nonzero at 12 % of positions; top-k above 16 was ignored). Every sampled token is now an exact draw of
  the int8 head's whole-vocabulary distribution: the first pass carries per-row error bounds, and rows that could still
  matter are re-scored exactly (64 / 1024 / 8192 rows, rarely all of them). The Gumbel noise is tied to the seed and the
  token's position, so the same seed gives the same reply with or without a drafter, tree or MTP. Qwen3.8-27B TQT +
  DFlash2, RTX 3090, temperature 0.7 / top-p 0.8: 89 % of tokens need no extra re-score, decode 107.4 tok/s vs 106.0
  before (50.8 vs 50.9 without a drafter); greedy unchanged. `TQLLM_DEBUG=full_head` is the every-logit reference:
  20 of 20 sampled and greedy replies identical to it, with and without the drafter.
- Qwen3.8-27B with K/V in system RAM (`-fit on` moved part of a long conversation to the host, e.g. 16 GB cards with
  `-ctk q8_0 -ctv q8_0`): a long prompt after a shorter one on the same server failed with "generation failed: invalid
  argument". The decode graph recorded while nothing was in host memory could not be updated to read the host part; the
  two cases now keep separate graphs.

### Changed
- Qwen3.5 / 3.8: the Gated DeltaNet recurrent state has one buffer per layer instead of two (updated in place; a
  partly accepted draft is replayed from the verify inputs as before). Qwen3.8-27B on an RTX 3090: 192 MiB less VRAM
  per slot, greedy tokens identical (tree, chain, no drafter, `--np 2`).

### Docs
- [Choose a setup](docs/guides/choose-your-setup.md): which model, drafter and flags for 16 / 24 / 32 GB cards and GB10,
  with measured speeds (new RTX 5060 Ti 16 GB rows: TQ_XS / TQ_M + DFlash2 with tq3 K/V, QSA at 123K / 200K).

### Added
- Flash-Next on two GPUs or two boxes: `--split layer` (one tqserve per GPU, `--tp-rank 0 / 1 --tp-peer`, rank 0 serves).
  Each rank runs its half of the layers and sizes its expert slots over those layers only (about twice the slots per
  layer); the output is the same as one GPU. Two DGX Sparks (GB10) over the CX7 link, NVFP4 / GSQ IQ3_S, MTP, greedy:
  decode at 32K / 64K / 128K 37.1 / 43.3 / 42.0 -> 48.8 / 53.0 / 44.8 tok/s; short prompts 3-5 % slower (one hop per
  step); texts identical to one box.
- Flash-Next with a DFlash2 drafter (`dflash=` in the manifest): an 8-token block drafter beside MTP, picked per request by
  recent tok/s (both drafters stay fed); on `--split layer` each target layer's features cross to the other rank and rank
  0's pick is used on both. Two RTX 4090s, GSQ IQ3_S, greedy, code prompts: MTP 181.1 / 170.9 / 156.7 -> DFlash2
  224.1 / 202.4 / 179.5 tok/s (PENDING: measured with the full chain before the per-request pick; re-measure); prose and long prompts gain nothing (2.3-2.7 tokens per step either way). Texts
  identical. On one RTX 3090 or one GB10 it does not pay (the drafter takes expert slots), so leave it off there.
- Conversations follow the user across slots and boxes (`--prompt-cache on`): a slot taken by a new conversation parks
  the old one's state in host memory (Flash-Next too; within a byte budget that shrinks as free memory falls), and with
  `--state-listen` / `--state-peer` two boxes behind the router lend parked states to each other over their link, so a
  follow-up that lands on the other box resumes instead of re-reading the prompt (the router sends it where the
  conversation is, or fetches when that is cheaper than a re-prefill). If the box holding it stops mid-transfer, the
  turn re-reads the prompt. DGX Spark, Flash-Next NVFP4, 12 conversations x 3 turns on 4 slots: follow-ups that resume
  0 -> 24 of 24, follow-up prefill 1,151 -> 403 ms (median). Two Sparks behind the router, 16 conversations x 3 turns
  under load: 32 of 32 follow-ups resume, 9 of them fetched from the other box (138 MB, ~0.6 s each); replies as on one
  box. 16 users: 266.7 -> 271.3 tok/s (same session, inside run-to-run range). Same with the 27B.
- DFlash2 drafters in K-quant files (Q4_K_M mixes Q4_K and Q6_K in one group): 581 MB on the device instead of 838 MB
  for Q8_0, same tokens per step. The fused K/V injection projection of a mixed file was read with one type; fixed.
- `--split layer` (two GPUs): the memory fit now runs across both GPUs. When the asked context does not fit one of them,
  both load again at the largest context that leaves the `-fitt` margin free on each (a few loads; the startup log says
  which), and when nothing fits even at `-fitc` the error names what each GPU had free. Until now both ranks failed with
  a plain "out of memory". `-fit off` keeps one load at the asked context. Two RTX 4090s, unsloth Q8_0: 131K at one
  user, 64K at four.
- 27B `--split layer` across two PCs over plain Ethernet (one GPU each, `--tp-peer <other PC>`): two RTX 3090s over
  1 GbE, TQ_L, greedy: plain decode 53.8 -> 53.9 tok/s, 4 users 129.8 -> 123.4, DFlash2 197.4 -> 153.8 (its 8-row step
  crosses the link); at 128K the K/V stays on the GPUs (one card had to put all of it in host memory), decode level,
  prefill 16-20 % slower (~330 MB of rows per 32K prompt cross 1 GbE). Texts identical to one GPU.
- `--gdn-state f16` (Qwen3.5 / 3.8): store the Gated DeltaNet recurrent state as FP16 (opt-in, not exact). Qwen3.8-27B on
  an RTX 3090: 96 MiB less VRAM per slot, KLD vs BF16 0.013443 -> 0.013861 (TQT file, WikiText-2 8 x 2048), 5/5 on a
  5-code needle at 109K and 140K tokens; speculative and plain decoding still give the same tokens.
- `TQLLM_DEBUG=head3` (experimental): the LM head's first pass in 3 bits (Q3_K grid, 0.58 GB instead of 0.80 GB of
  VRAM for Qwen3.8). Sampling stays exact through the re-score screen; greedy keeps the top-16 shortlist (argmax equal to
  the full int8 head at 6,308 of 6,308 WikiText-2 positions). Qwen3.8-27B TQT, RTX 3090: 198 MiB less VRAM, greedy decode
  +1.2 % (51.5 vs 50.9 tok/s, 121.4 vs 119.8 with DFlash2), sampled decode with DFlash2 -5 % (102.0 vs 107.4 tok/s:
  more re-score rounds), so it stays off by default.
- Runtime LoRA adapters (llama.cpp names): `--lora FILE` (repeatable), `--lora-scaled FILE S`, `--lora-scale S`,
  `--lora-init-without-apply`; a request picks its scales with `"lora": [{"id": 0, "scale": 1.0}]`, and
  `GET` / `POST /lora-adapters` list and change the defaults. Qwen3.5 / 3.8 dense GGUF, `attn_output` / `ssm_out` /
  `ffn_down` adapters (e.g. Heretic abliteration exports), plain or TQ rotated weight bases. The base weights are not
  changed: a request at scale 0 gives the same tokens as serving without `--lora`. Qwen3.8-27B Q4_K_M + a rank-3 abliteration
  adapter, RTX 3090: refusals 100/100 at scale 0, 13/100 at scale 1 (the same adapter merged into the weights before
  quantising: 15/100); decode with DFlash2 at temperature 0.7 is 130.0 tok/s on vs 132.1 off, 8K prefill 1561 vs 1669 tok/s.
- `--embed-host on|off` and `--head-host on|off`: keep the token embeddings / the int8 LM head in system RAM even when
  the model fits, to free VRAM for context (until now only the memory fit chose this, when the card was short).
  Qwen3.8-27B IQ4_XS on an RTX 3090, both on: 1.98 GB less VRAM, decode 141.7 -> 141.2 tok/s and 8K prefill
  2005 -> 1995 tok/s with a DFlash2 drafter (noise), greedy replies identical.
- TQV-12 weight format (GGUF type 305 with `tqllm.tqv.codebook = tqv12-v1`): TQ4's size (4.125 bits per weight) and
  rotated basis, 4 weights per 12-bit index into a 4096-point int8 codebook, decode matvec 1-16 columns, native prefill
  GEMM, FP16 / int8 prefill. No file is published: `tools/convert/qwen35/tqv12_quant.py` makes one from the BF16
  weights, a stock TQ file as layout template and calibration text with vector GPTQ (docs/guides/tqv12.md; about 2 h on
  an RTX 3090), using the new `TQLLM_DEBUG=calib_dump` capture. Qwen3.8-27B, same size as TQ_L (14.72 GB): KLD against
  BF16 0.0184 vs TQ_L 0.0245 (WikiText-2, 8 x 2048 tokens); GSM8K 250 (low effort, greedy) 242 vs 245 (paired p = 0.45).
- TQT weight format (GGUF type 306 with `tqllm.tqt.code = tqt-c2-v1`): TQ4's size (4.125 bits per weight) and rotated
  basis, each 128-weight block a tail-biting bitshift-trellis code (QTIP-style, 18-bit window, table-free code), decode
  matvec 1-16 columns, native prefill GEMM, FP16 / int8 prefill. Made with `tqv12_quant.py skeleton --format tqt` and a
  CUDA Viterbi encoder (docs/guides/tqt.md; about 5 h 40 min on an RTX 3090). Qwen3.8-27B, 14.72 GB: KLD against BF16
  0.0134 vs TQV-12 0.0184 and TQ_L 0.0245 (WikiText-2, 8 x 2048 tokens); GSM8K 250 243 vs 242 / 245.
- TQV-12 / TQT quantiser encoder options `--damp-form median`, `--damp-role`, `--order`, `--refit`, `--icm N` (same file
  format): Qwen3.8-27B TQV-12 KLD 0.0184 -> 0.0168.
- Contextual embeddings: `tqserve --model <embedding GGUF>` serves `POST /v1/embeddings` for perplexity's
  pplx-embed-v2-context models (MIT). A document is sent as a list of chunks and embedded as one sequence, so each
  chunk's vector sees the rest of the document; `"task": "query"` embeds queries; `encoding_format` `float`, `base64`
  (the OpenAI client's default) or `int8`. No embedding GGUF is published: you convert perplexity's Hugging Face
  snapshot with `tools/convert/pplx/pplx_context_to_gguf.py` into one of three files: 0.6B BF16 with an F32 token table
  (`--outtype bf16`, 2.4 GB served), 9B TQ4 for 8 GB GPUs (`--outtype tq4`, 6.6 GB), 9B Q8_0 for 12 / 16 GB
  (`--outtype q8_0`, 10.2 GB). 0.6B vs
  the Hugging Face model in FP32 (RTX 3090): covid-qa nDCG@10 56.17 (HF 56.32); DGX Spark (GB10) 51.1K document
  tokens/s and ~2.3K queries/s (HF bf16 34.9K / 1,021), RTX 3090 75.2K / ~2.9K (HF 21.1K / 283). Limits per request:
  4,096 inputs, 32,768 chunks, 16 MB of text, 1,048,576 tokens. See docs/guides/embeddings.md.
- README: a "GPU memory it actually uses" table: measured peak GPU memory per setup (RTX 3090 24 GB, a 16 GB budget,
  GB10), each row with its context, users and the system RAM it spills to.

### Changed
- Flash-Next `--split experts` (the second box computes half of each layer's experts while it has no request of its
  own): the helper is now a model-independent component (ExpertParallel: lease, per-layer exchange, scratch built once),
  and the GDN decode kernel fixes its head width at compile time. Two DGX Sparks, NVFP4, through the router, same
  session: one user (32 unseen questions, median) 68.4 -> 71.1 tok/s; 16 users 262.2 -> 275.2 tok/s total. Replies
  unchanged.
- Flash-Next: expert banks no longer grow during decode. A bank grown after a short prompt rebuilt every layer at the
  first step of the next long one. RTX 3090, five short chats then 32K: 50.1 -> 80.9 tok/s (expert hit 80 -> 88 %);
  64K / 128K and short prompts unchanged; texts identical.
- Flash-Next on hosts whose RAM cannot cache the 28.8 GB per-layer token embedding beside the pinned expert pack (64 GB):
  a decode step asks for all its embedding rows at once with a random-access hint, and a prompt
  shorter than the prefill chunk plans its own length, so it lends fewer expert banks. RTX 3090,
  59 GiB RAM, ISTA IQ3_XXS: cold-server mixed prompts 79.5 -> 101.3 tok/s, GSM8K-50 208.7 -> 188.5 s (49/50 both), the
  same greedy text (md5 of every reply).
- CUDA library built without relocatable device code (`CUDA_SEPARABLE_COMPILATION` off; no kernel calls device code of
  another file). Same greedy tokens. Quantized matvecs at 16 columns up to 10 % faster (TQT 34816 x 5120: 181.9 -> 166.5
  us on an RTX 3090; TQV-12 and most llama.cpp types 3-5 %), 1-8 columns unchanged: DFlash2 decodes 8-11 % faster with
  `--draft 15`, at its default 7 drafts at the same speed (+0.3-0.8 %). A clean build takes 27 % less wall time and
  half the disk. Binaries now carry PTX for the built architectures (tqserve 44 -> 59 MB).
- Faster DFlash2 verify attention on the split K/V cache with q8 K (`--kv q8/q4`, `q8/q8`), same output bit for bit:
  7-8 verify columns (33-48 (query, head) rows at 6 heads per KV head) run on a new kernel with three score warps (scores,
  online softmax, FP16 P) handing P to four PV warps through shared memory, no 64-row padding, one block per SM taking
  two (KV head, split) items through its cp.async rings; the in-block + merge kernel shares one buffer for the decoded K
  and V and computes each key weight once (31 instead of 43 KB of shared memory: the 24 x 8 block grid in one wave, 42 ->
  31 us at a locked 1.39 GHz). Qwen3.8-27B, RTX 3090, `--kv q8/q4`, attention per layer at 8 columns: 32K / 100K / 140K
  context 184 / 434 / 588 -> 172 / 306 / 400 us. Production flags (144K, DFlash2, int8 prefill, host embed / head),
  5-code needle replies: decode at 109K / 137K 162.4 / 150.7 -> 174.8 / 164.9 tok/s, identical replies and accepted /
  drafted counts; 32K within noise.
- Faster 8-column verify (DFlash2 tree steps), same output bit for bit: the TQT / TQ4 matvec at 5-8 columns and the 4-bit
  head at 8 / 16 columns now ask for a 32 KB shared-memory carveout instead of the driver's 64 KB, so the activations
  every 16-row block re-reads stay in L1 more often (ncu at a locked 1.38 GHz, ffn gate+up at 8 columns: 136 -> 129 us,
  L1 hit rate 62 -> 66 %, L2 throughput 78 -> 75 %, DRAM 77 -> 81 %; the decode runs at the 350 W cap, SM ~1.65 GHz).
  a Qwen3.8-27B fine-tune in TQT + DFlash2-TQ3, RTX 3090, `--kv q8/q4`, int8 prefill, host embed / head: gate+up 130 -> 120 us
  per call in the verify, all target matvecs -6 % per step; 5-code needle replies decode 203.8 / 166.1 / 152.9 ->
  207.7 / 169.7 / 157.3 tok/s at 35K / 109K / 137K, relbench DFlash2 +3-5 % at 2K / 8K, +3 % at 32K; identical replies
  and accepted / drafted counts. Decode without a drafter (1 column) keeps the old launch configuration.
- Faster verify attention on the split K/V cache with q8 K (`--kv q8/q4`, `q8/q8`), same output bit for bit: one query
  (decode without a drafter), 2-5 queries and 11-16 queries (one pass over the cache instead of two) use a new kernel
  that streams the raw records through a cp.async ring and spreads a query over four warps; the merge kernel overlaps its
  reads and applies the inverse rotation itself. Qwen3.8-27B TQT, RTX 3090, `--kv q8/q4`, per layer, attention at 1 /
  4 / 8 / 16 verify columns: 140K context 565 / 628 / 597 / 1190 us -> 301 / 510 / 593 / 1106 us, 32K 154 / 162 / 190 /
  383 us -> 89 / 127 / 175 / 344 us. Decode without a drafter at 137K: 35.6 -> 41.2 tok/s (32K: 46.0 -> 48.7); with
  DFlash2 (8 verify columns) unchanged; greedy replies identical.
- TQV-12 / TQT calibration text pinned (`tqv12_quant.py prompts`, step 4 of both guides): `--wiki FILE` checks
  WikiText-2 train against its sha256 and takes the code half from the files in
  `tools/convert/qwen35/calib_code_files.txt` as committed at `v1.6.0` (read from git, not the working tree); the step
  prints the sha256 of `prompts.json` and refuses a different one unless `--force`. `--text` still takes any files and
  is reported as unpinned. The guides state the expected KLD of a rebuild instead of a file hash (GPU GPTQ is not
  bit-reproducible).
- 27B on an RTX 3090, 9-16 verify rows (copy passes): the TQ3 gate/up and GDN mixer matvecs read two 16-row tiles per
  block (same numbers). TQ_S + DFlash2-TQ3, greedy, same session: editing code 392.9 -> 402.9 tok/s, editing JSONL
  417.1 -> 428.8; text identical.
- 27B on an RTX 3090: the TQ3 gate/up matvec at 7-8 verify rows reads two 16-row tiles per block (one activation load
  for both; same numbers). TQ_S + DFlash2-TQ3, greedy, same session: code 208.7 -> 217.5 tok/s, story 106.2 -> 110.7,
  translation 176.1 -> 184.3, structured 292.5 -> 302.5, long JSONL 282.4 -> 291.0; text identical.
- 27B with a DFlash2 drafter: when the reply repeats at least 32 tokens of the prompt or of itself, the copy is verified
  beside the drafter's tree in one 16-row pass (it was 8). Text is unchanged. RTX 3090, TQ_S + DFlash2-TQ3, greedy,
  same session: editing code 205.6 -> 388.2 tok/s, editing JSONL 277.0 -> 413.5; tasks without such a repeat unchanged
  (within run-to-run range).
- Mac: the same copy drafts beside the token tree, in the 16-row verify the Mac already runs. M5 Pro, TQ_L-QSA + DFlash2,
  greedy, same session: editing code 138.4 -> 188.7 tok/s; editing JSONL 188.9 -> 191.3 (the drafter already filled the
  block); the other 13 tasks unchanged (within run-to-run range); text unchanged on all 15.
- Flash-Next with many users: when every expert is resident, the layers of every decode batch run as captured graphs
  with the slot and dedup maps built on the device, at every batch size a step makes (up to 64 rows: 21 users at 3 rows,
  32 at 2; it was 32 rows), the GDN, attention, rollback and accept steps run once for all
  sequences of a batch, and `--np` goes up to 32 when every expert is resident (16 otherwise). Replies are unchanged.
  Two DGX Sparks (GB10), NVIDIA NVFP4 experts, through the router, same session: 16 users 238.5 -> 265.3 tok/s;
  32 users (16 + 16) 314-322 tok/s. One box: 8 users 124.0 -> 135.0, 16 users 130.2 -> 153.2. RTX 3090, the model
  card's files: 8 users 85.1 -> 91.0, one user unchanged.
- 27B with the oldest K/V in host memory: the tail is staged by the copy engine (it was a kernel reading host memory),
  and an LM head placed in host memory is built and read back by the copy engine. RTX 3090 at a 16 GB budget:
  159.7 -> 166.0 tok/s, text identical.
- Small cards (12-16 GB) with `--np` above 1 no longer run the CPU expert pool (one request keeps it; the startup log
  says which). On one test machine that CPU load beside the GPU's copies from host memory ended in GPU faults
  (Xid 31 / 32, "unspecified launch failure") within 4-12 minutes; the same fault was reproduced there without tqLLM,
  with a plain CUDA copy test beside a CPU memory reader, so it is a platform limit. 12 GB, 4 users, 512-token
  requests: 64.9 tok/s either way. If you see these faults, check that your memory runs at the CPU's rated speed for
  your DIMM count, and try the kernel parameter `iommu=pt`.
- Sampled requests (temperature > 0) on the 27B use the DFlash2 token tree on CUDA too (it was greedy-only): the walk draws each node's token from the target's distribution and follows a matching child. RTX 4090, Qwen3.8-27B TQ4 + DFlash2-TQ3, temperature 0.6, 6 x 2,000 tokens: 146 -> 173 tok/s, accepted drafts 30 % -> 37 %. `TQLLM_DEBUG=sample_chain` keeps chain drafts.

### Fixed
- Qwen3.8-27B with K/V in system RAM (`-fit on` moved part of a long conversation to the host, e.g. 16 GB cards with
  `-ctk q8_0 -ctv q8_0`): a long prompt after a shorter one on the same server failed with "generation failed: invalid
  argument". The decode graph recorded while nothing was in host memory could not be updated to read the host part; the
  two cases now keep separate graphs.
- A request that failed for lack of GPU memory could leave the server faulting the GPU on every later request ("illegal
  memory access", Xid 31; 27B on an RTX 3090 beside another GPU process). Moving the oldest K/V to host memory unmapped a
  granule before mapping its replacement; when that map failed, the granule stayed unmapped and the next request's
  attention read the hole. A failed move now puts the old mapping back (the request fails, the K/V is unchanged), and
  Flash-Next's page moves do the same. Should the GPU context still be lost, tqserve answers that request with HTTP 500
  and exits with status 70 so a supervisor restarts it, instead of serving on; `compose.yaml` now restarts on failure.
- 27B with a DFlash2 drafter: a reply ends at its end-of-sequence token. When the EOS was accepted inside a draft block, the drafts after it and the bonus token were appended too (greedy or sampled, chain or tree).
- MSVC: `tests/gguf_validation.cpp`, `tests/tokenizer_gguf.cpp` and `tests/expert_bank_plan.cpp` build without `<unistd.h>` / `setenv`, `tqllm/rope_scaling.hpp` no longer needs `M_PI`, and `-DBUILD_TESTING=OFF` defines no test target (124 `test-*` executables were still built).
- 27B with a DFlash2 drafter, sampled requests (thinking on): when the drafter's guess equalled the first copied token,
  the walk followed the drafter's one-token branch and dropped the copy, so sampled edits got almost none of the copy
  speed-up. RTX 3090, TQ_S + DFlash2-TQ3, thinking on (temperature 1.0), same seed: editing code 85.1 -> 216.6 tok/s,
  editing JSONL 123.0 -> 341.6; text identical.
- The graph cache emptied itself on every miss when free VRAM sat just under its reserve (27B at a 16 GB budget with a
  host K/V tail): the same graphs were captured again and again (2,392 captures for 16 graphs in a 12K-token chat). It
  now keeps a working set under low memory.
- Native Windows build (MSVC): 1.6.0 stopped on `<unistd.h>` in the qwen35 engine and on GCC-only target attributes in the K-quant CPU matvec. The prompt park sizes itself from `host_ram_bytes()`; MSVC builds take the scalar K-quant path.
- Sampled requests (temperature > 0) on the 27B drew their first token from the wrong prompt position since 1.6.0 (the first position of the final prefill chunk instead of the last prompt position). Greedy requests were not affected.

## 1.6.0 (2026-11-13)

### Added
- QSA sparse attention for the 27B on CUDA (`--qsa-from N`, opt-in, approximate): past N keys, each answer token attends
  only to the key blocks the in-file indexer picks (top 512 blocks + the recent keys); prompt speed is unchanged. Works
  with every compact KV format (tq3, q4 / tcq2, q8, turbo4 / t4kv, trellis pairs), also when the oldest K/V sits in host
  memory (the picked rows are staged back once per layer). Files: `Qwen3.8-27B-TQ_L-QSA.gguf` (and TQ3_4S-v2-QSA).
  RTX 3090, TQ_L-QSA + DFlash2-TQ3, turbo4 KV, mean of 3 prompts: 128K 143.6 -> 182.2 tok/s, 256K 119.5 -> 170.5, 32K
  unchanged; q8/q8 KV with a host tail at 256K 27.3 -> 147.4. RTX 5060 Ti 16 GB, TQ_XS-QSA + DFlash2-TQ3, tq3 KV, 200K
  prompt: 29.3 -> 93.4 tok/s. Quality at 128K vs the same config dense (last 2,048 positions): top-1 agreement 87-92 %,
  mean KLD 0.05-0.26; needle 3/3 on every KV format. `--exact on` warns when QSA is on.
- Two GPUs in one PC: `--split layer` for the dense 27B (layers split by rank, K/V on the owning rank; NCCL builds and the
  Docker image). See docs/guides/multi-gpu.md.
- Mac: next-turn reuse (`--prompt-cache on`): a chat's next turn resumes from the state its previous prompt kept, and the
  answer is prefilled while the server is idle. Follow-up first token at 34K: 0.36-0.47 s. Without the flag prefill is
  unchanged from 1.5.0.
- Flash-Next over two linked boxes: `--split experts` (with `--tp-rank 0 / 1 --tp-peer`, NCCL builds). While the second
  box has no request of its own it computes half of each layer's experts for the first box's decode steps; the output is
  the same as one box (every expert stays resident on both). Run both behind `--peer`: a lone request is helped, several
  users spread over both boxes. Two DGX Sparks (GB10), NVIDIA NVFP4 experts, one user over 32 unseen questions: through
  the router 64.4 -> 68.4 tok/s (median, faster on all 32; 4 / 8 / 16 users and the second box's own users unchanged);
  two `--np 1` servers 66.8 -> 70.5.

### Changed
- int8 prefill (`--prefill-int8`, Ampere / RTX 40 / RTX 50) for llama.cpp IQ4_XS GGUFs: the weights are quantised to int8
  straight from the 4-bit data (one pass, bit-identical to the FP16 dequant + quantise passes), the int8 weight operand
  lives inside the FP16 prefill scratch (no extra VRAM), and plain-basis weights get dynamic SmoothQuant column scales
  (activation outlier channels moved into the weights, per GEMM). Per-token int8 activations were all of the int8 error
  on these files (KLD vs a Q6_K reference 0.0079 FP16 -> 0.0103 int8; with the scales 0.0080), and the int8 drafter
  features test now passes on them. RTX 3090, Qwen3.8-27B IQ4_XS, DFlash2, 128K q8/q4, prefill tok/s FP16 / int8 before /
  int8 now: 8K 1739 / 1968 / 2102, 32K 1590 / 1880 / 1994, 98K 1270 / 1458 / 1527. TQ formats (rotated basis) keep plain
  int8: the scales buy them nothing.
- Flash-Next on 16 GB cards: prompts shorter than a chunk prefill at their own length, staging is per request and MTP
  catch-up runs in pieces (1.2K-token first token 2.41 -> 1.91 s); the guess pipeline holds demand misses on the link
  (decode +4-5 %); the prefill plan is fixed at start, so the same prompt always gets the same chunks.

### Fixed
- #38: garbage tokens on M1-M4 Macs. NAX layouts and tensor-op attention run only on the M5 matrix unit; M1-M4 use MLX
  affine weights.
- Metal: requests from different threads could extend the previous request's text (also in 1.5.0).
- x3 (EXL3) experts: uploads are ordered before the stream reads them, the shared scratch orders calls across streams, and
  x3 weights on a second GPU in one process are refused with a clear message.
- Flash-Next: a finished request no longer turns off the shared expert cache's copy stream while another request is bound
  to it; on PCIe GPUs the fallback miss path uses the copy engine (no kernel reads of pinned host memory).
- Decode graphs are keyed by model, and a finished request releases its graph execs (~2.4 MB leaked per request).

### Known issue
- The 12 GB / 4-user copy-engine fault reported in 1.5.0 is not fixed. It reproduces on one RTX 3090 desktop under a
  constant 4-user load with the CPU expert pool; another 3090 runs the same load clean. Workaround: `--np 2` on 12 GB
  cards, or 16 GB+.

## 1.5.0 (2026-11-10)

### Added
- Several boxes behind one address: `tqserve --np N --peer http://HOST:PORT` (repeatable) makes this server the front door
  for other tqserve boxes running the same model. Each chat request goes to the box expected to answer first: free slots,
  the users already decoding there, and the part of the prompt that box's K/V does not already hold, so a conversation's
  next turn goes back to the box that has it. Requests are forwarded byte for byte (streaming included); a box that does
  not answer is skipped. `POST /admin/route` reports a box's state. Two DGX Sparks (GB10), Flash-Next IQ3_S, 384-token
  answers, total tok/s (two rounds): 4 users 156.7 / 129.4 (one box 111.5 / 93.0), 8 users 208.0 / 182.9 (134.8 / 130.9),
  16 users 220.6 / 214.2 (one box 125.3 / 134.3). Texts are the same as one box.

- `--mtp` drafts for sampled requests (temperature > 0) as well, with exact speculative sampling (the MTP drafts are
  argmax tokens, accepted with the model's probability, else resampled). RTX 3090, Qwen3.8-27B IQ4_XS GGUF, 32K context,
  temperature 0.7: 104-117 tok/s against 50 when sampled requests decoded without drafting.
- llama.cpp IQ4_XS GGUFs of Qwen3.8 load: their IQ4_XS token embeddings are read in place by new `iq4xs_row` /
  `embed_multi_iq4xs` lookups (0.67 GB, bitwise equal to the host IQ4_XS dequantiser in BF16). Any other embedding type
  without a lookup kernel is dequantized to BF16 once at load instead of failing with "unsupported matrix type".
- Native Windows build (MSVC + CUDA, no WSL or Docker): `tqserve` serves Qwen3.8 GGUFs. One file per OS for file mapping,
  positioned reads and shared libraries (`src/core/platform/os_*.cpp`) and one socket layer (`tools/serve/net.hpp`). RTX
  5060 Ti 16 GB, Windows 11, CUDA 12.8, Qwen3.8-27B TQ3_XS: prompt 1,186-1,228 tok/s at 2K / 6K, decode 33.8 tok/s, with
  DFlash2-TQ3 160 / 116 / 102 tok/s (chat / 2K / 6K). The MoE engines (Flash-Next, GLM-5.3-Flash, MiniMax) are left out on
  Windows for now and say so (`TQLLM_MOE_ENGINES`, OFF on Windows); run them under WSL 2. CUDA 13.3 builds too (#35).
- DSpine drafter (opt-in, `-md` with a DSpine GGUF; `tools/convert/dflash/dspine_hf_to_gguf.py` converts Tencent's
  checkpoint) for Qwen3.8-27B and Qwen3-8B targets. Exact (greedy text equal to plain decoding, 20/20). DFlash2 stays the
  default: on the same targets it is faster on an RTX 3090 (162 vs 133 tok/s, code + math 227 vs 209), a GB10 (61 vs 50)
  and an RTX 5060 Ti (130 vs 85).

### Changed
- Flash-Next with more than 32 rows in a verify block (np 16 x 4 rows): dense and head projections read their weights
  once per 32 rows instead of once per 8. One GB10, 16 users: 116.3 / 123.8 -> 125.3 / 134.3 tok/s; texts unchanged.
- Qwen3.5 4B and smaller (tied embeddings, no `output.weight`) load again (they failed with "missing GGUF tensor:
  output.weight"). RTX 3090, Qwen3.5-4B Q4_K_M: 106-185 tok/s.
- macOS (Apple Silicon): long prompts run part of every FFN on the Neural Engine beside the GPU (an int8 program for the
  last 12,800 of the 17,408 FFN channels, planned from costs measured once per Mac and cached). M5 Pro, Qwen3.8-27B
  TQ_L-QSA: prompts 685-704 / 659-671 / 598-605 tok/s at 8K / 16K / 32K (1.4.4: 477-484 / 456-460 / 429-430). Outputs stay
  exact (server == plain decoding); the split changes numbers slightly (KL vs the GPU-only prompt 0.006 at 16K), so texts
  can differ from 1.4.4. Without a Neural Engine prompts run on the GPU alone.
- macOS: shorter first token for prompts of 17-1,000 tokens (a 64-row prompt tile up to 1,024 rows, one 32-row matrix op
  for 17-32-row prompts): mlx-community 4-bit 114-123 ms at 19-29 tokens (1.4.4: 120-132), 165-172 ms at 35-60
  (193-219), ~400 ms at 129-161 (522-532).
- macOS: builds on the stock MLX 0.32.4 wheel (pip / Homebrew) with the Neural Engine path; the opt-in Core ML path and its
  variables (TQLLM_MLX_ANE_FFN, TQLLM_MLX_ANE_WAVE) are removed.
- `--mtp --draft-vocab`: the MTP draft head scores the draft-vocabulary rows of the 4-bit head with the int8 re-score of
  its top 16 (the Q6_K subset copy is no longer uploaded), and one-token draft passes run as captured CUDA graphs.
  `TQLLM_DEBUG=commit_overlap` (opt-in diagnostic) overlaps the commit replay with the draft passes. RTX 3090, mixed
  IQ4_XS / Q5_K Qwen3.8-27B GGUF, 64K context, temperature 0.7, `--draft-vocab atx_65536.txt`: 119.7 -> 124.0 tok/s.
- Composite (mixed-format) matrices run their parts concurrently on side streams (same results); DFlash2 on the same
  GGUF, 128K context, q8/q4 KV: 140.1 -> 143.6 tok/s at temperature 0.7.
- `--graph-keep-mb N`: the free-memory floor below which a CUDA graph miss also evicts (was fixed at 384 MB; a full card
  could re-capture its verify graph every step).

### Fixed
- GB10 (memory shared with the CPU): a model loaded while another model process held most of the memory exhausted it and
  hung the machine until the watchdog panicked. tqserve now refuses that load and says which memory it found.
- Several users on a small card (np > 1, 16 / 12 GB): a request whose K/V could not fit beside the running ones failed
  the running requests' next step with HTTP 500. It now waits in the queue, the admission counts a new sequence's own
  state (284 MB at 8K), and a request that does fail frees its slot instead of turning the next request into a 500.
  RTX 3090 limited to 16 GB, Flash-Next, 4 users: 12 rounds with no failure. tqserve logs the cause of every HTTP 500.
- Router: a box that answered its status late (busy prefilling a burst of requests) was skipped, and its share queued on
  the full front door; it now keeps its last answer and is skipped only after three misses in a row.
- Streaming: a piece could end inside a multi-byte character (the stop-string hold is a byte count); pieces now end on a
  character boundary, and invalid UTF-8 in a reply becomes U+FFFD instead of invalid JSON (#35).
- macOS 27: the Metal kernels and the MLX CMake package build again (#24); the wrong-output report on macOS 27 is still
  under investigation.
- With a Jinja chat template, `--reasoning-effort` never reached the template, so every request that set no effort ran
  at the template's default (xhigh). The resolved effort (the request's, else the server's) is now passed to the template.

### Known issues
- Flash-Next on a 12 GB card with several users (`--np` > 1) under constant load can stop after several minutes with a
  GPU fault (Xid 31 / 32 in the kernel log). One user on a 12 GB card and four users on a 16 GB card ran clean. Use
  `--np 1` on 12 GB cards for now; a fix is planned for 1.6.0.

## 1.4.4 (2026-11-07)

1.4.3 was not published; 1.4.4 carries everything below.

### Added
- Flash-Next: Unsloth Dynamic v3.1 GGUFs (UD-IQ1_M, UD-IQ3_XXS) load and serve, F32 projections included. RTX 3090, one
  request, UD-IQ3_XXS: 144.5 / 93.5 tok/s (two rounds), prompts 2,409 / 2,547 / 2,586 tok/s at 8K / 16K / 32K.
- Flash-Next: NVIDIA's NVFP4 experts (`nvidia/Qwen3.8-Flash-Next-NVFP4`) load as NVFP4 (no requantising) beside tqLLM's
  dense layers in one manifest (`tools/fn_nvfp4_gguf.py` writes the GGUF). One DGX Spark: 121.8 / 59.3 tok/s, the same as
  tqLLM's own file.
- Qwen3.8-27B: EXL3 checkpoint folders (`Qwen3_5ForConditionalGeneration`) load directly.
- `tqkld` scores Flash-Next manifests (`.tqfn`) against a llama.cpp `--kl-divergence-base` file.
- Server: a request that runs out of device memory during its prompt while others decode waits in the queue and runs
  when one finishes, instead of failing.
- macOS (Apple Silicon): `brew install turbo-tan/tap/tqllm` or `curl -fsSL https://tqllm.com/install.sh | bash` build tqserve against the stock
  MLX 0.32.4 wheel; the `tqllm` command: `tqllm serve` downloads the model and drafter on first run, the first of
  TQ_L-QSA, the mlx-community 4-bit file (40 GB+ Macs; `--qsa` its QSA file), TQ_L that is already downloaded or published
  on Hugging Face; `--model owner/repo` or `owner/repo/file.gguf` downloads that model.
- `tqllm claude` / `tqllm codex` / `tqllm opencode` start the coding agent pointed at the local server, and start the
  server first when none answers on the port (it keeps running; `tqllm stop` ends it).
- Metal: QSA indexers load on TQ4 files (TQ_L) too.

### Changed
- Flash-Next, `--exact off` with several requests: the CPU expert pool reads its pinned expert copy. RTX 3090, 8 requests:
  78.5 / 79.0 tok/s total (was 68.2 / 69.9).
- Flash-Next: a built-in per-layer expert slot profile when the manifest has none (UD files, RTX 3090 one request:
  130.6 -> 144.5 tok/s).
- Flash-Next: F32 router and projection weights decode through one GEMV kernel (UD files +3-10 %).
- Flash-Next prompts on RTX 30-series cards: BF16-mixer and UD files take the FP16 row-scale path and the F32 projections
  run as FP16 tensor-core GEMMs. RTX 3090, one request, 8K / 16K / 32K: tqLLM's IQ3_S file 2,548 / 2,764 / 2,804 tok/s
  (1.4.2: 2,351 / 2,563 / 2,551), UD-IQ3_XXS 2,592 / 2,815 / 2,829 (2,409 / 2,547 / 2,586); GSM8K-200 unchanged.
- DGX Spark / GB10: unified memory counts reclaimable page cache as free when sizing the context (27B, 8 x 131,072:
  128K prompts 251 -> 786 tok/s); the 27B batched verify holds at most 24 columns (8 requests 104.5 -> 135.1 tok/s).
- Metal, TQ4 files (TQ_L): decode / verify 2-3 % faster, same tokens: matrices split K 4 ways, the Q6 head reads FP16 d +
  int8 sub-scales instead of an FP32 scale per 16 weights (head 2.93 -> 2.45 ms per step), and the decode RMS norm writes
  the rotated FP16 copy in the same launch.

### Fixed
- Flash-Next, RTX 3090 and other 24 GB cards: with automatic expert slots and one request up to a 64K context, long
  answers (thousands of tokens) could run out of device memory (HTTP 500). Automatic slots now keep a 1 GB decode reserve
  for one request (GSM8K-200 at `--context 65536 --max-tokens 4096`: 31 failures -> 0).
- Flash-Next, UD-IQ1_M: prompts no longer crash the server (the MTP layer's experts overran the prefill staging).
- Flash-Next, UD files: F32 projection weights no longer break CUDA graph capture.
- tqserve: a second Ctrl-C exits at once; an exception in a request thread returns a logged HTTP 500 instead of an empty
  reply.
- Metal: the exact attention kernel was switched off on stock MLX builds (it checked for the patched MLX instead of the
  matrix unit).

## 1.4.2 (2026-11-05)

### Fixed
- Flash-Next, `slots=auto` without per-layer slots: a 128K prompt on a 24 GB card no longer runs out of memory at the
  first decode step. The device buffers that read the K/V rows moved to host memory are now made before the expert
  banks refill after the prompt, so the refill sizes the banks around them (RTX 3090, tqLLM's own Flash-Next file,
  145K-token prompt: three requests out of memory with 1.4.1, all answered with 1.4.2).
- Flash-Next on DGX Spark / GB10 with `slots=auto`: when every expert fits on the device, one request drafts up to 7
  tokens as a manifest with fixed slots does (the draft length was chosen before the slots were known). tqLLM's own
  Flash-Next file, one request: 120.7 vs 104.1 tok/s.

### Added
- tqLLM's own Flash-Next file on Hugging Face ([YTan2000/Qwen3.8-Flash-Next-tqLLM](https://huggingface.co/YTan2000/Qwen3.8-Flash-Next-tqLLM),
  `mixed/`, 82.4 GB in two parts, manifest `flashnext-tqllm.tqfn`): the ISTA-DASLab IQ3_S experts, IQ4_XS dense layers
  and 8-bit hyper-connection mixers. One manifest for RTX 30 / 40 / 50 (24 GB) and GB10.

## 1.4.1 (2026-11-05)

The first public release since 1.2.3: it carries everything below (the 1.3.0 and 1.4.0 candidates were not published).

### Added
- Flash-Next serves several requests at once in one batched verify step (`--np` 2-8), with every request's text equal
  to its `--np 1` text under `--exact on`. RTX 3090, same IQ3_S GGUF and 8 prompts, total tok/s per round against
  Strata 0.2.10: `--np 2` 113 / 93 vs 72-79, `--np 4` 89 / 86 vs 73-79, `--np 1` 154 / 92 vs 93-115, `--np 8` 68 / 72
  vs 70-74. Expert slots are sized per request count from the measured state (`slots=auto`).
- Prompt cache across request slots (Flash-Next, `--prompt-cache on` with `--np` > 1): each slot keeps its conversation,
  a request goes to the slot that already holds most of its prompt, and only the new part is prefilled. Eight concurrent
  agent sessions on a GB10: 11.9 vs 4.5 tok/s total, first token 7 s vs 30 s. A reused prompt is not byte-identical to an
  uncached one, so with `--exact on` the server prints a warning.
- `repeat_penalty` (LM Studio / llama.cpp; `repetition_penalty` accepted) and `frequency_penalty` per request, and
  `--repeat-penalty` / `--frequency-penalty` server defaults, next to `presence_penalty` (27B engine; sampling only).
- Flash-Next: faster decode at long context (multi-row BF16 matrix-vector kernel, indexer keys in a ring with a host
  mirror, expert banks grown into free memory after a long prompt): 128K exact 79.2 vs 73.5 tok/s on an RTX 3090, chats
  +3.5-8 %, same output.
- Quantised mmproj tensors (Q5_0 / Q5_1) load for the vision encoder.
- MiniMax: `--draft-vocab FILE` runs the DSpark drafter's head over a token subset (exact: the target verifies every token).
- `--exact on|off`, on by default: every step at the reference precision (FP16 / BF16 activations and KV, no int8 / FP8
  GEMMs, no CPU-served experts), so greedy output is the same from build to build. `--exact off` turns on each engine's
  measured approximations; an approximation asked for explicitly with `--exact on` runs with one `WARN` line and a
  `/health` note. Per-engine table in [options](docs/reference/options.md#exact-and-speed---exact-onoff).
- One server front for every backend: CUDA and Apple Silicon (Metal) builds of `tqserve` share the same model front and
  pick the engine from a registry (`src/backends/<platform>/`); a new architecture registers there
  ([Adding a model](docs/guides/adding-a-model.md)).
- Weight-format plugins (experimental, CUDA): `--plugin PATH` loads a shared library that adds a GGUF tensor type or a
  faster kernel for a built-in format. Each is checked against the format contract at load, and a patch that claims to
  be exact is compared bit for bit with the built-in kernel; `/health` lists what was loaded ([Plugins](docs/guides/plugins.md)).
- Format contract test: every GGUF weight format's GPU dequantisation against a CPU reference and its matrix-vector
  product against a double-precision dot (14 of 19 formats pass; IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS / IQ1_S are known gaps).
- Metal (Apple Silicon): Qwen3.8-27B decode with the DFlash2 drafter on the same mlx-community 4-bit weights as
  Splash 1.4.0 is faster on 13 of 18 measured prompts on an M5 Pro 48 GB (2 ties, 3 losses). Short prompts run 2-20 % faster. Contexts
  from 32K to 128K run 2-15 % faster. Changes: the drafter's native 8-row blocks on prompts of 8,000 tokens or more,
  draft-ahead and a per-request width policy, int8 KV from 32K keys, and far-context retrieval for the drafter.
  Verify attention reads the int8 KV in place. Greedy speculative output equals plain decoding.
- Metal: 256K-token prompts on a 48 GB M5 Pro decode at 27.6 tok/s (Splash 1.4.0 24.5; TensorFold 1.2.1 cannot hold
  the context). The KV cache is freed when a request ends (idle server 17.9 GB, was 26.3 GB after a 256K request), and
  under `--exact on` an int8 KV cache forced by memory uses the int8-query attention (bit-identical rows, so greedy
  speculative output still equals plain decoding; 23.2 -> 27.6 tok/s at 256K). Build guide: [Mac](docs/guides/mac.md),
  with the MLX 0.32.3 patch in `third_party/mlx`.
- MiniMax-M3.1-Flash (experimental: its greedy output has not yet been checked against a reference implementation and
  changed in this release; treat its text and speed as preview) from the EXL3 2.15 bpw pack (Hugging Face folder, no
  conversion) on one GB10 / DGX Spark, with the DSpark drafter: prompt chunks on tensor cores (attention, indexer, routed experts in batched trellis lists), FP8 KV
  when the context needs it, and a draft length that follows the measured acceptance. Prefill 537 tok/s on an 8K prompt
  at 16K context, 492 tok/s at 32K.
- GLM-5.3-Flash (GSQ GGUF): sparse attention with the DSA indexer, contexts up to 128K on a GB10, prompt chunks of
  512 tokens (prefill ~100 tok/s), end-of-turn stop and reasoning split.
- Hugging Face checkpoint folders served in place (`--model FOLDER`): safetensors shards, tokenizer and chat template read
  as published, no conversion and no second copy on disk. Encodings: EXL3 trellis, MXFP8, BF16 / F16 / F32.
- Guide: [MiniMax-M3.1-Flash and GLM-5.3-Flash on one GB10](docs/guides/gb10-big-moe.md).
- Guide: [RTX 5090](docs/guides/rtx-5090.md): Flash-Next and Qwen3.8-27B numbers and what the engine sizes by itself.

### Changed
- **Flash-Next prompt processing on GB10 / DGX Spark**, against TensorFold 1.2.2 on the same machine, same client and
  prompts (tqLLM on its mixed Flash-Next file with 8-bit mixers, TensorFold on its MLX 4-bit folder): 8K / 16K / 32K / 64K prompts take 4.32 / 8.14 /
  16.83 / 35.64 s vs 4.90 / 9.21 / 18.58 / 38.11 s (1.07-1.13x faster). The layer-major prefill runs dense attention on
  tensor cores, the router and the hyper-connection mixers as FP16 / BF16 GEMMs (down and inject in one GEMM), writes
  the 16-bit rows each projection reads instead of converting, combines the MoE and hyper-connection updates in one pass
  and keeps the prompt's residual rows in BF16 between layers (files with 8-bit hyper-connection mixers). Decode is unchanged (1 / 2 / 4 / 8
  requests: 122 / 97 / 106 / 120 tok/s on a repeated prompt); 8 requests' text still equals each request alone; GSM8K-200
  96.0 % (paired with the previous build: 3 lost, 3 gained).
- **Mac (Metal): `--exact on` output now equals plain one-token-at-a-time decoding, token for token**, also with the token
  tree: one attention kernel serves plain decoding, chains and trees, summing each row's last 16-79 keys in plain-decoding
  order. Decode on an M5 Pro 48 GB, same mlx-community 4-bit file as TensorFold 1.2.1 / Splash 1.4.0: 8K 51.9, 16K 62.1,
  32K 56.1, 64K 48.8, 128K 38.9, 256K 27.5 tok/s (TensorFold 61.0 / 54.4 / 49.9 / 41.4 / 34.7 / does not fit; Splash
  60.8 / 62.4 / 48.4 / 43.9 / 35.9 / 24.5).
- **Mac: QSA sparse attention** for model files that carry QSA indexers (the 16 of higa2515/Qwen3.8-27B-QSA-BF16, added
  with `tools/qsa_indexer_gguf.py` + `tools/gguf_add.py`): past `--qsa-from N` keys (default 49152) a step attends the
  2,048 keys the indexer picks plus the recent ones. 128K decode 38.9 -> 49.6 tok/s. QSA changes the text; spec output
  still equals the same file's plain decoding.
- Mac: a thinking budget's second phase continues on the first phase's state under `--exact on` (only the closing tag is
  prefilled, not the prompt and thinking again).
- Flash-Next with several requests reads each dense weight once per step instead of once per 8 verify rows (the
  hyper-connection mixers, the router and every quantised dense projection), the expert down projection takes two
  16-row tiles per block, and the per-layer token embedding is read into memory again after the expert banks are built
  (the bank build had pushed it out, so each step read random rows from the disk). GB10 / DGX Spark, total tok/s per
  round: `--np 2` 75 / 59 (was 61 / 48), `--np 4` 90 / 80 (63 / 59), `--np 8` 99 / 100 (64 / 89), `--np 1` 55 / 48
  (55 / 42); same output.
- The decode reserve on a 3090-class card is 256 MB up to a 64K context (512 MB sat idle in decode): more expert slots.
- Every environment switch the engine reads is a registered `TQLLM_*` / `TQFN_*` flag (`tools/gen_flags.py --check` fails
  on any other); three unregistered switches were removed.
- **Default precision:** with `--exact on` (the new default) the Qwen3.8-27B prefill runs FP16 GEMMs on CUDA where
  1.3.0 used int8 (RTX 30 / 40 / 50) or FP8 (GB10). `--exact off` restores the 1.3.0 prefill.
- **Environment variables:** 55 remain (20 settings, `TQLLM_DEBUG`, 35 retired names that stop the tool and name their
  replacement). Diagnostics are `TQLLM_DEBUG` keys; settled A/B switches are gone, fixed at their measured defaults.
  [docs/FLAGS.md](docs/FLAGS.md) lists every removed name with what replaces it.
- Flash-Next decode launches its per-layer kernels directly on Blackwell PCIe cards (RTX 5090, `sm_120`) and keeps CUDA
  graphs on unified-memory GPUs (GB10 / DGX Spark, +5-6 % decode) and older PCIe cards (RTX 3090: -3 % chat without them).
  RTX 5090 with a server CPU: chat 128 -> 154, 64K context 118 -> 134 tok/s. Output identical.
- Flash-Next: an expert bank lent to a long prompt's prefill comes back with the experts it held before the prompt
  (64K context on an RTX 5090: +3 % decode).
- Flash-Next keeps the K/V of a long context in host memory by default on discrete GPUs with virtual memory management
  (RTX 30 / 40 / 50; the last 32K positions stay on the GPU): 256K context on an RTX 3090 decodes at 65-69 instead of
  52-56 tok/s, up to 128K unchanged. Off on unified-memory GPUs (GB10 / DGX Spark). `TQFN_KV_HOST=0` / `1` forces it.

### Fixed
- Flash-Next on GB10 / DGX Spark no longer pins host memory for long-prompt residuals at start-up (on unified memory it
  took 6.6 GB of the memory the expert banks need and left 759 MB free).
- The approximate tail skip (`TQFN_TAIL_SKIP=R`, opt-in) applies to verify blocks of any size (it stopped at 4 tokens).
- System memory is the machine's RAM capped by the container limit (cgroup `memory.max`): in a Docker / cloud container
  with less memory than the host, Flash-Next no longer pins an expert pack sized for the host (a 5090 pod reported 944 GB
  of host RAM with a 117 GB limit and kept hitting the limit while loading).
- Expert cache on a full device: a bank that does not fit evicts the most recently used other bank, not the least
  recently used one. Layers run in a fixed cycle, so the old victim was always the next layer needed and every layer
  evicted the next (3090, 128K, larger expert banks: 0.5 % hits and 5 tok/s -> 77 % and 27.7 tok/s).
- Expert cache over its own budget picks the victim the same way (most recent other bank), and `regrow` after a long
  prompt rebuilds each bank at its target in place with the experts it held instead of releasing it (the refill took the
  freed memory first and decode then built those banks by evicting others). RTX 3090, 128K, 109 GB cap: 69-71 -> 77-78
  tok/s on a repeat request, zero bank rebuilds during decode.
- Flash-Next with `TQFN_KV_HOST=1`: each attention layer keeps the host K/V rows it read recently in a 16K-row device cache
  (consecutive steps select mostly the same positions); a new request starts with an empty cache. RTX 3090, 128K, 109 GB
  cap: 76-78 -> 82 tok/s on a repeat request, output identical.
- Flash-Next verify blocks of 5-8 tokens (the default up to 5 drafts) read each BF16 weight matrix once: the BF16 GEMVs and
  the fused router launch take up to 8 tokens (were 4, so a 6-token block read every BF16 matrix twice). Bit-identical
  (tests: bf16_gemv token grouping, gemv_seg and topk2 to 8 tokens). RTX 3090 128K repeat request 82 -> 83-84 tok/s.
- Flash-Next pins the multi-chunk prefill's residual buffer once at start-up when the host easily holds it (a tenth of RAM,
  a quarter of what is available) instead of inside the first request of each new prompt length: RTX 3090 prefill
  32K / 64K / 128K 2,104 / 2,130 / 2,026 -> 2,197 / 2,251 / 2,133 tok/s (as 1.2.3), 128K time to first token 77 -> 73 s.
- Flash-Next keeps K/V older than 32K positions in host memory by default on discrete GPUs (`TQFN_KV_HOST` auto; GB10
  keeps it on the device; `TQFN_KV_HOST=0` turns it off). RTX 3090 decode at 256K 52-56 -> 65-71 tok/s, 128K first request
  69 -> 75-77; contexts up to 64K move nothing (unchanged).
- Decode memory ledger (`TQLLM_DEBUG=mem`): bank builds and drops per request, by cause.
- Tests carry a ctest label: `gpu` tests run locally (`ctest -L gpu`), `cpu` tests run in CI (CONTRIBUTING.md).
- Flash-Next with `TQFN_KV_HOST=1`: decode copies only the attention-selected K/V rows from host memory into a compact
  device buffer instead of reading every old position over PCIe, and the expert banks grow back into the VRAM the
  host KV frees. RTX 3090 at 128K with a 109 GB RAM limit: 70.7 tok/s against 68 with all K/V on the device, output identical
  (the old path read every position over PCIe: 14-19 tok/s on a 5090).
- Qwen3.5 / 3.8 TQ4 files (e.g. Qwen3.8-27B TQ_L): the Gated DeltaNet [b|a] rows and the MoE router read the rotated
  activation again. Builds after 1.2.3 fed them an un-rotated copy meant only for hub TQ3_4S files, and greedy decode
  could loop (40-question MMLU-Pro subset 23/40 -> 36/40). Released 1.2.x builds were not affected.
- MiniMax raw completions start with the model's beginning-of-document token (without it the first tokens degenerate).
- Builds with GCC 12 (Ubuntu 22.04), test fixes for x86 builds and GPU stream ordering in the test suite.

## 1.2.3 (2026-10-22)

### Fixed
- Qwen3.8 Flash-Next from the Hugging Face files now runs at full speed with no pack file (RTX 3090, cold page cache:
  chats 96-103 tok/s, 32K prompt first token 14.6 s; output identical). The gap 1.2.1 and 1.2.2 showed (79-88 tok/s,
  17.3 s) was not the expert layout. The per-layer token embedding (28.8 GB, read row by row at every token) was not
  cached, so each new token waited on the disk, and 1.2.1's page release made that worse. The engine now reads it once
  at start-up (about 6 s) and only drops the expert pages after building the cache.
- Correction to the 1.2.1 notes: the optional 50.9 GB pack file does not change speed, and is no longer needed.

## 1.2.2 (2026-10-22)

### Fixed
- Qwen3.8 Flash-Next on GB10 / DGX Spark with the Hugging Face manifest: every request failed ("mixed cache: active set
  exceeds slots"). The manifest's 3090 cache plan and its 18 GB bank cap no longer limit a device that holds every
  expert: with `slots=auto` (now the default) the engine sizes the expert cache and its cap from the device at start-up.
- A Flash-Next manifest without `chunk=` prefilled in chunks of 8 tokens (a 32K prompt took 263 s instead of 15 s). The
  prefill chunk is now always the engine's setting (`--prefill-chunk`, 16384). For about 30 minutes on 22 Oct the
  Hugging Face manifest lacked that line, which made long prompts slow on 1.2.1; it is restored.
- Releases are now gated by running the Hugging Face card's commands verbatim on an RTX 3090 and a GB10 (health, known
  answers, a 27K-token prompt).

## 1.2.1 (2026-10-22)

### Fixed
- Qwen3.8 Flash-Next no longer needs the 51 GB packed-expert file: at start-up the engine arranges the experts of the
  IQ3_S GGUF in pinned memory itself (about 50 s; server ready in about 2 min, as with the file), byte-identical to the
  file, and then drops the GGUF's page cache. The manifest may carry the per-layer cache plan as `layer_slots=`.
  Known gap: on an RTX 3090 short chats decode about 15 % slower this way (79-87 against 93-102 tok/s) and a 32K prompt
  takes 17.3 s to first token instead of 14.6 s; long-context decode is the same. For full speed, download the pack
  file (`hf download YTan2000/Qwen3.8-Flash-Next-tqLLM experts-packed.tqfnexp`, 50.9 GB, byte-identical to the
  in-memory build) or write it once with `tqfn-pack` (now in the image, about 90 s), and add `experts=` to the manifest.
- Coming next: a single, more compact Flash-Next file with the experts already arranged (no side files, full speed
  from the start).
  Setup: https://huggingface.co/YTan2000/Qwen3.8-Flash-Next-tqLLM

## 1.2.0 (2026-10-22)

### Added
- Live completed-token prefill progress and throughput in the runtime monitor, with cached-prefix counts excluded from speed. Prefill and output rates remain visible together in the request card, including after completion.
- Native MTP drafting on mixture-of-experts (qwen35moe) files that carry an MTP block (`--mtp`): the block's experts
  load like the trunk's and stay in VRAM. Qwen3.6-35B-A3B UD-Q4_K_XL on an RTX 3090 (default settings: the memory
  fit moves the int8 LM head and the token embeddings to host memory, every expert stays on the GPU): 246.2-329.6 tok/s
  over five chats (177.5-182.8 without MTP), 251.3 after a 4K prompt (179.7); output identical with and without MTP.
- `--moe-host-mb auto` (default for files larger than the free GPU memory): the experts beyond it go to system RAM,
  spread over the layers when there is no routing profile; `--moe-cache-mb auto` sizes the VRAM cache of host experts.
- Built-in `tqserve` monitor on the API port (optional separate `--monitor-port`) with request telemetry, host/device readings and a right-hand
  terminal chat. Includes in-memory theme/key controls, thinking toggle, Stop/Escape and explicit unknown counters.
  The request workbench adds selectable request journeys, pinned-reference latency/rate comparisons and visible hardware details sampled every three seconds. Theme switching uses a sun/moon icon.
- `tqllm launch pi` (the pi coding agent) and `tqllm launch dsh` (DeepSeek Harness, `web` or `headless` profile): each
  gets the server as a provider through a temporary config the launcher deletes afterwards (`PI_CODING_AGENT_DIR` /
  `dsh --patch`). Both wrote and ran a file against Qwen3.8-27B on an RTX 3090. Implemented by `tqllm launch codex exec`
  running on that same model, then reviewed.
- `tqserve --temperature T --top-p P --top-k K`: sampling for requests that set none (default stays greedy). `tqllm launch`
  gives agents 0.6 / 0.95 / 20 (Qwen3.8's thinking-mode settings): Codex sends no temperature, and greedy decoding looped
  on an ASCII-art task until it hit the token limit.
- MoE: `--moe-cache-mb C` keeps recently used host-memory experts in a VRAM cache, managed on the GPU inside the decode
  graph. On a 16 GB budget, MiniCPM-V 4.7 35B-A3B Q5_K_M goes from 71.9 / 112.5 / 54.9 to 96.2 / 146.3 / 85.9 tok/s
  (RTX 3090 capped to 16 GB; llama.cpp `-ncmoe 19`: 62.6 / 62.8 / 62.8). Output identical.
- Native OpenAI Responses API (`POST /v1/responses`, streaming and not, with tool calls): Codex CLI connects straight to
  the server with standard settings (`wire_api = "responses"`, no key). Tested with Codex 0.162.1 on an RTX 3090.
- Native Anthropic Messages API (`POST /v1/messages`, plus `/v1/messages/count_tokens`): Claude Code connects straight
  to the server (`ANTHROPIC_BASE_URL`). `tqllm launch codex` / `claude` now point the agent at the server directly.

- Flash-Next adaptive draft length (default for one sequence): up to 5 MTP drafts per step, drafting stops once the
  draft's top probability is below 0.9 (`TQFN_DRAFT_TAU`, 0 = off). Greedy output identical to a fixed 3-token draft;
  RTX 3090 chats +1.5 %, decode after 32K +3 %; GB10 decode after 32K +4.4 %.
- Flash-Next CUDA graphs (default on PCIe GPUs; GB10 keeps eager launches): each decode layer's attention part is
  replayed from a graph shared by every layer of its kind. RTX 3090 warm chats 92.1 -> 94.1 tok/s, output identical.
- Flash-Next expert slot tiers (one sequence, `slots=auto`): the banks keep only the decode reserve free (144 -> 157
  slots per layer on a 3090); a long prompt borrows banks for its state, the banks refilled after it share the free
  memory evenly (never below a 64-slot floor), and they grow back at the next request. RTX 3090 warm chats 94.2 ->
  100.4 tok/s, decode after 32K 67.3 -> 71.2, after 64K 63.3 -> 69.3; text identical, `--np 2/4/8` unchanged.
- `tools/rc_gate.py`: release-candidate gate (an old and a new build on one GPU: identical greedy text per setting, a
  decode-loss limit, and `--np N` answers equal to `--np 1`).

### Changed
- The runtime monitor is available at `/` and `/monitor` on the API port by default; `--monitor-port` remains optional.
- Shortened the project README and moved detailed setup, options, formats, agent instructions, benchmarks and credits into linked guides; added a recorded monitor walkthrough.
- Monitor: aligned accessible icon controls, keyboard/IME handling, stable request focus, non-disruptive streaming scroll and retryable errors. Trusted panel extensions have isolated snapshots, a contributor guide and Chromium/Firefox/WebKit CI coverage.
- `tqllm launch`: `--max-tokens` default 8192 -> 32768 (an agent's reasoning used up 8192 before it wrote the file); the
  drafter and vocabulary are also found one folder down in a model folder (e.g. `~/models/dflash2/`); a second Ctrl+C
  while the server shuts down no longer prints a traceback. A CUDA build without `-DCMAKE_CUDA_ARCHITECTURES` targets the
  GPUs in the machine (`native`), and CMake older than 3.25 stops with a clear message.
- `tqllm launch`: a model given as a file that matches a catalog model also gets that model's DFlash2 drafter, downloaded automatically if missing (`--no-drafter` to opt out).
- CI: a `vX.Y.Z` tag publishes `X.Y.Z`, `X.Y.Z-cu13` and `latest` to ghcr.io and Docker Hub (no `beta-` tags).
- CI: `checks` workflow (CPU build, ctest, Python tests) runs on every pull request; required before merge.
- MoE decode runs the shared expert inside the routed expert launches. MiniCPM-V 4.7 35B-A3B on one RTX 3090:
  IQ3_S 207.8 -> 220.1 tok/s, Q5_K_M (2000 MiB experts in host memory) 176.5 -> 187.1 tok/s. Output identical.
- Flash-Next long-prompt prefill: QSA top-k over 32-bit score bits, a measured scratch-arena rule (16K chunks fit at
  245K), first-chunk host prep overlapped with the memory plan, fewer pool trims, and an MTP catch-up that computes only
  the MTP layer's keys / values (plus its indexer keys) for every prompt position but the last. Qwen3.8-Flash-Next
  GSQ-RCO IQ3_S on one RTX 3090, first token vs Strata 0.1.45 on the same file: 32K 14.09 vs 15.12 s, 64K 27.57 vs
  29.50 s, 128K 55.58 vs 58.32 s, 245K 121.6 vs 124.4 s; decode after the prompt 82.0 / 80.1 / 66.0 / 54.1 vs
  69.5 / 68.5 / 53.8 / 48.1 tok/s. Output identical to the previous build at every length.
- Flash-Next engine split from its bring-up tool: component units under `src/models/qwen/qwen4exp/` (`fn_runtime`,
  `fn_checkpoint`, `fn_state`, `fn_cpu_experts`, `fn_layers`, `fn_model` with `fn_layer_forward` / `fn_prefill` /
  `fn_step` / `fn_mtp`, and the server engine `fn_engine_load` / `fn_engine_prefill` / `fn_engine_decode`); the tool is
  `tools/tqfn_stage.cpp`. Output and drafts identical to before at 32K and 128K. Every `TQFN_*` variable is in
  `config/flags.yaml`, checked by `flags_registry`.
- Flash-Next manifests accept `slots=auto`: the expert banks take the memory a full context does not keep (measured
  after the banks are built). Opt-in: the slot count can change greedy output (known issue). The warm-up no longer holds
  the start-up arena and full staging while the banks are built, so more slots fit (IQ4_XS on a 3090: 120 instead of
  112, chats 56.2 -> 61.1 tok/s, 32K first token 17.2 -> 15.3 s; Strata 0.1.45 on the same file 61.2 tok/s / 15.3 s).
- Source tree: one folder per component and per model architecture (`AGENTS.md` has the map and the layering rules,
  enforced by test-layering); `tools/dev/relayout.py` moves a branch onto the new layout.

- CUDA builds use the per-thread default stream (no legacy stream): stream 0 no longer synchronizes with every other
  blocking stream, and decode work can be captured into CUDA graphs. Output identical; 27B and Flash-Next speed unchanged.
- Retired A/B switches (setting one stops the tool and names the replacement): `TQFN_PF_EVENTS`, `TQFN_ROUTER_GEMM`,
  `TQFN_OLD_Q2_DOT`, `TQFN_GDN_VPW`, `TQFN_PF_CHUNK_KB`, `TQFN_CPU_OWNED_COLD` / `_PROFILE`, `TQFN_TQ_AHEAD`.

### Fixed
- Flash-Next on small cards (12 GB VRAM + 64 GB RAM, RTX 3090 held to 12 GB): chats 44.6 / 46.2 -> 45.9 / 46.4 tok/s and
  decode after a 16K prompt 10 -> 45-50 tok/s. A verify block now fits the CPU expert pool (3 drafts there; adaptive
  length stays on larger cards), every layer gets an expert bank back after a long prompt (slot tiers on small cards),
  and the CPU-owned experts are a fixed rule kept out of the GPU banks: the same prompt gives the same text whatever the
  server ran before. 24 GB unchanged (text identical, chat 100.6 tok/s).
- Flash-Next on GB10: a long prompt could fail with "prefill plan: ... MB needed, ... MB free after releasing N
  expert banks" a few MB short (releasing a bank frees a little less than its size); the prefill now releases the next
  bank until the plan fits.
- Docker image build: the Dockerfile copied `kernels/`, removed in the source layout move, so the image no longer
  built; test `dockerfile_paths` checks every copied path exists.
- Flash-Next on an RTX 3090 (PCIe): long generations could stop with "unspecified launch failure" (GPU front-end
  Xid 11 / 32 / 69): expert misses read pinned host memory by kernel beside the compute stream. Misses now go by the copy
  engine straight into their slots; GB10 keeps kernel reads (it never faulted). Three 55-72K-token pagoda runs clean.
- Flash-Next `--np N`: answers differed from `--np 1` (F39). A multi-sequence verify block passed the slot count by
  assignments and took the expert path that sums the down projection in another order; it now takes the same path as one
  sequence whenever its distinct experts fit. `--np` 2 / 4 / 8 identical to `--np 1` (RTX 3090 and GB10).
- Flash-Next `slots=auto` with `--np 4` at 32K ran out of memory in the second request's state: the fit kept room for one
  sequence's attention / recurrent / MTP state; it keeps it for every sequence (F38).
- The answer streams when the request carries tool schemas: `StreamWriter` sent no content deltas until the end whenever
  `tools` was non-empty, so agent clients saw the thinking live and then the whole answer at once. Prose before the first
  tool-call marker now streams, and a tail that could still become a marker is held back. Found and fixed by Andrew Zhu
  (@xhinker) in his fork azllm; test-serve covers the hold-back.
- `tqserve --max-tokens` defaults to 16384 (was 512): the option caps every request, and thinking counts against it, so
  turns ended with `finish_reason: length` mid-answer. Reported by Andrew Zhu (@xhinker).
- `tqllm launch codex` failed with Codex CLI 0.16x, which no longer accepts `wire_api = "chat"`; it now uses the native
  Responses API.
- A request without `max_tokens` was cut at 64 tokens; it now gets the server's `--max-tokens` (OpenAI clients such as
  Codex leave it out).
- GB10 / DGX Spark: Flash-Next read free memory from `cudaMemGetInfo`, which on unified memory counts the page cache
  as used (6.7 GB "free" with 55.8 GB available), and refused a 262K context that fits. The context check, the prefill
  memory plan and expert-bank eviction now use `MemAvailable` on unified-memory GPUs; discrete cards are unchanged.
- Flash-Next 245K prompts on a 24 GB card could run out of memory at the expert staging allocation; the plan keeps a
  448 MB margin above 128K and the allocation trims the memory pool and retries once.
- Flash-Next on files with a quantized hyper-connection mixer (the IQ4_XS file; the Q8_0 MTP block): prefill pieces
  over 64 tokens left the mixer's fp32 rows unwritten. IQ4_XS routed tokens to a non-existent expert and faulted; the
  MTP layer drafted from stale rows (decode after 128K 66.0 -> 75.3 tok/s with the fix, output unchanged).
- Flash-Next IQ4_NL tensors whose rows are not a multiple of 128 columns load as Q8_0 (same values) instead of failing.

## 1.0.0 - 2026-10-14

First public release.

### Models
- Qwen3.8 / Qwen3.5 dense models (hybrid attention + Gated DeltaNet), e.g. Qwen3.8-27B in the TQ release files
  (`YTan2000/Qwen3.8-27B-TQ`: TQ_XS 11.85 GB, TQ_S 12.55 GB, TQ_M 13.14 GB, TQ_L 14.72 GB).
- Mixture-of-experts `qwen35moe` models, e.g. MiniCPM-V 4.7 35B-A3B (text). `--moe-host-mb N` keeps the least-routed
  experts in pinned system RAM when the file is larger than the GPU, placed from a routing profile
  (`TQLLM_MOE_PROFILE`); host experts run on a side stream, staged through VRAM.
- GGUF tensor types: TQ3, TQ4, TQ3_4S, Q8_0, Q6_K, Q5_K, Q4_K, Q3_K, Q4_0, IQ4_XS, IQ4_NL, IQ3_S, IQ3_XXS, Q2_K, IQ2_S,
  IQ2_XS, IQ2_XXS, IQ1_S, F16, BF16 (Q4_K_M, Q5_K_M, Q6_K, Q8_0 and 2-bit Unsloth UD files load).

### Speculative decoding (exact)
- DFlash2 drafter with tree verify, chain verify (`--no-tree`) and the model's own MTP head (`--mtp`): greedy output is
  identical to plain decoding in every mode (one attention arithmetic for plain and verify blocks).
- DSpark drafters (openbmb) for MiniCPM-V 4.7, chain verify by default.
- `--draft-retrieve N`: the drafter also reads far passages of long prompts.

### Memory and context
- Automatic memory fit: picks the KV format, context and prefill buffers for the GPU and prints what it chose.
- Compressed KV caches: tq3, turbo2/3/4, trellis-coded tcq2/tcq3, q4 and more (`--list-kv`).
- TqCache: the oldest KV positions live in system RAM when the context does not fit on the GPU, with identical output.
- Up to 256K context on one RTX 3090 (measured: 140 tok/s at 256K with TQ_L, tq3 KV, DFlash2); YaRN RoPE scaling
  (`--rope-scaling yarn`) beyond the trained length.

### Speed
- Prefill GEMMs in int8 on RTX 30 (Ampere) and FP8 on RTX 40 / 50 and GB10; prefill padding rows zeroed so the first
  token is stable across server starts.
- Qwen3.8-27B on one RTX 3090: 273.1 tok/s (LocalMaxxing reasoning-v1, approved) / 199.5 (code-v1).
- MiniCPM-V 4.7 35B-A3B on one RTX 3090: IQ3_S 202-208 tok/s vs llama.cpp 136-147; Q5_K_M 168-182 vs 123-125
  (`-ncmoe 2`). DGX Spark with DSpark: 145-165 vs 106-115 on code prompts, 88 vs 72 on prose.

### Server and tools
- OpenAI-compatible HTTP server: `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`, `/admin/slots`;
  tool calls, reasoning on / off with effort and budget, Jinja chat templates from the GGUF.
- `--np N` parallel slots with batched verify.
- `tools/launch/tqllm.py`: `launch opencode | claude` starts the server (Docker or native) and the agent; model
  catalog with Hugging Face download and sha256 check.
- Docker image for x86-64 and arm64 in one tag; Linux and Windows (WSL 2).
