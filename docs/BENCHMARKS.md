# Benchmark results and reproduction

[Documentation](README.md) / [Project home](../README.md)

## tqLLM 3.5.0 (2026-12-19) - Muse-Glimmer-1.5-30B

Single RTX 3090 (`sm_86`, `--context 8192 --np 1 --mmproj`). Held-out KLD vs BF16 is measured across `16,112` positions on GB10 (`BF16 (ref)` PPL `7.7986`).

| Variant | Size (file bpw) | KLD vs BF16 (mean / med) | Top1 | GSM8K-200 | 3090 warm dec | 5.2K prefill | Peak VRAM (w/ mmproj) |
|---|---|---:|---:|---:|---:|---:|---:|
| `BF16 (ref)` | - | `0.00385 / 0.00012` | `98.92%` | - | - | - | - |
| `TQ_XS` | `11.80 GB` (`3.39`) | `0.10554 / 0.01577` | `89.85%` | `98.0% (196/200)` | `46.9 tok/s` (`152.1` w/ DFlash2) | `2,473.8 tok/s` | `14,606 MiB` |
| `TQ_S` | `11.97 GB` (`3.44`) | `0.10399 / 0.01483` | `89.94%` | `98.0% (196/200)` | `46.8 tok/s` (`155.9` w/ DFlash2) | `2,482.9 tok/s` | `14,726 MiB` |
| `TQ_M` | `12.52 GB` (`3.60`) | `0.07286 / 0.00988` | `92.18%` | `98.0% (196/200)` | `46.4 tok/s` (`122.8` w/ DFlash2) | `2,469.2 tok/s` | `15,248 MiB` |
| `TQ_L` | `15.12 GB` (`4.34`) | `0.03788 / 0.00353` | `95.20%` | `98.0% (196/200)` | `45.5 tok/s` (`273.9` text w/ DFlash2) | `2,436.9 tok/s` | `17,744 MiB` |

Muse Glimmer 1.5's chat template writes today's date into the system prompt unless `current_date` is given, so runs on
different days can differ in text and speed without a change in the engine. For runs that are compared across days, start
the server with `--chat-template-kwargs '{"current_date":"2026-12-24"}'` (or send
`"chat_template_kwargs": {"current_date": "2026-12-24"}` in each request) and use the same date for every run.

## tqLLM 3.0.0 (2026-12-08) - Qwen4-35B-A3B

Every cell reports **`Prefill (TTFT s) | Decode (tok/s) | Total Execution Time (wall s)`**.
External comparisons list exact cache and KV settings and report both winning and trailing rows.

### Headline Records (1x GPU)

| GPU (1x) | Peak Decode (`tok/s`) | Long-Context Prefill | Best Speedup vs `tqLLM 2.0.0` |
|---|---|---|---|
| **RTX 3090 (24 GB, `sm_86`)** | **514.1** (`DFlash2 Q8_0`), **506.3 / 437.4 med** (`DFlash2 Q4_0`), **445.9 med** (`MTP1207 d6`) | **5,589 tok/s** (`128K` in `22.90s`), **5,520 tok/s** (`261K` in `47.29s`) | **2.36x** (`2K` wall), **1.54x** (`agent`), **1.34x** (`short`), **1.26x** (`261K`) |
| **Tesla V100 (16 GB, `sm_70`)** | **237.1 med** (`math`, `MTP1207 d5`), **200.7** (`code`), **127.8** at `128K` | **3,303 tok/s** (`105.6K` in `31.97s`) | **2.97x** decode / **2.59x** wall (`short`), **2.10x** dec / **1.89x** wall (`128K`) |
| **RTX 5060 Ti (16 GB, `sm_120`)** | **239.8 peak / 215.7 avg** (`DFlash2`, code), **166.9** (`MTP1207`), **163.5** (`TQT-v2`) | **3,624 tok/s** (`80.3K` in `22.16s`) | **1.40x** (`7K` dec), **1.35x** (`TQT-v2` code), **1.26x** (`16 GB DFlash2`, 0 Xid/OOM) |
| **GB10 (128 GB, `sm_121`)** | **165.6** (`UD-IQ4_XS + MTP1207 d7`), **160.0** (`NVFP4 + MTP1207 d7`) | **4,816 tok/s** (`124.3K` in `25.80s`) | `+8.7 tok/s` JRB code vs prior `v3` |

### 1x RTX 3090 (`UD-IQ4_XS`, `--context 262144 --qsa-from 4096 --exact on`)

- `Strata / alesha ead3842d1`: prompt cache ON, `--kv int8 --mtp-q4 all --spec 4` (Strata's fastest 3090 mode).

| Workload | `tqLLM 2.0.0` (`04ec2c90d`) | `tqLLM 3.0.0` (`MTP1207 d6`) | vs `2.0.0` | `Strata / alesha ead3842d1` (cache ON) | vs `Strata` |
|---|---|---|---|---|---|
| `short` 6-prompt suite | `11.139s` suite | `0.033s \| 420.5 \| 1.247s` code, `0.031s \| 299.9 \| 1.542s` prose (`8.336s`; frozen gate `7.622s`, `445.9` code) | **1.34x** | `9.232s` suite (`0.1.77`: `9.854s`) | **1.11x** |
| `2K` (`32` gen) | `0.703s \| 42.8 \| 1.428s` | `0.427s \| 173.2 \| 0.606s` | **2.36x** | `0.541s \| 237.8 \| 0.675s` | **1.11x** |
| `8K` (`32` gen) | `1.665s \| 57.7 \| 2.202s` | `1.564s \| 176.9 \| 1.739s` | **1.27x** | `1.567s \| 236.2 \| 1.700s` | trails 2.3% |
| `16K` (`32` gen) | `3.685s \| 170.6 \| 3.867s` | `3.296s \| 202.7 \| 3.449s` | **1.12x** | `2.989s \| 237.0 \| 3.123s` | trails 10.4% |
| `32K` (`32` gen) | `6.745s \| 146.2 \| 6.957s` | `5.954s \| 194.0 \| 6.114s` | **1.14x** | `6.038s \| 227.5 \| 6.176s` | **1.01x** |
| `128K` (`32` gen) | `27.956s \| 146.3 \| 28.169s` | `22.903s \| 193.2 \| 23.063s` | **1.22x** | `27.408s \| 216.6 \| 27.553s` | **1.19x** |
| `261K full` (`32` gen) | `60.480s \| 156.2 \| 60.679s` | `48.094s \| 172.5 \| 48.274s` (frozen gate `47.288s \| 47.475s`) | **1.26x** | `60.254s \| 194.4 \| 60.415s` | **1.25x** |
| `8Kpost` (after `261K`) | `2.529s \| 54.3 \| 3.100s` | `2.943s \| 195.8 \| 3.102s` (frozen gate `2.863s \| 200.9 \| 3.017s`) | 1.00x (`3.61x` dec) | `2.529s \| 239.0 \| 2.659s` | trails 16.7% |
| `agent` (10 turns, `2560` gen) | `29.981s` wall | `10.220s` TTFT \| `271.0` \| `19.504s` wall | **1.54x** | `18.777s` wall (cache ON) | trails 3.9% |
| `post243K` (`241.8K`, `256` gen) | - | `43.214s \| 217.9 \| 44.384s` | - | `55.719s` wall | **1.26x** |

- `2x 3090 --split layer` (12-prompt AuteDev): `UD-Q4_K_XL` DFlash2 Q8 **`17.013s`** / MTP d6 **`17.473s`** vs `alesha` `18.658s` / `Strata 0.1.77` `20.071s`; `UD-Q8_K_XL` DFlash2 Q8 **`24.668s`** (`12/12` pass) / MTP d6 **`24.878s`** vs `Strata 0.1.77` `38.900s` (**1.58x**).

### Writing speed in long chats (3.9.0)

One RTX 3090, `UD-IQ4_XS`, `--context 262144 --qsa-from 4096 --exact on`, one user, greedy, thinking off. The three code and three
prose prompts of the `short` suite, up to 512 tokens per answer, asked after 0 to 128K tokens of made-up notes. Decode tok/s, median
of 3 prompts x 2 server starts; reading the notes is not included.

| Tokens in the chat | Code, default drafter (DFlash2) | Code, `MTP1207` | Prose, default drafter | Prose, `MTP1207` |
|---|---|---|---|---|
| short | 503.4 | 426.4 | 295.2 | 287.0 |
| 8K | 459.8 | 345.1 | 253.6 | 247.7 |
| 32K | 437.9 | 342.3 | 244.2 | 250.4 |
| 64K | 438.4 | 348.4 | 245.6 | 241.0 |
| 128K | 397.1 | 340.1 | 221.6 | 239.2 |

The server chooses the K/V format by free memory: `bf16` with DFlash2, `qsa-q8` with `MTP1207` here. So the columns compare two
complete setups, not only two drafters. Other text in the chat gives other speeds.

### 1x Tesla V100 16 GB (`sm_70`) & 1x RTX 5060 Ti 16 GB (`sm_120`)

- **Tesla V100 (`sm_70`):** `tqLLM 3.0.0` (`UD-IQ4_XS + MTP1207 d5 --exact on`, `1/1` unique SHA) vs coherent `2.0.0` `TQ_XS` (`2.0.0` `UD-IQ4_XS` garbled + OOMed): `mt_bench` `0.19s | 144.4 | 2.95s` (`2.07x+` dec), `translation` `0.27s | 162.2 | 2.73s`, `code` `0.22s | 200.7 | 2.21s`, `math_reasoning` `0.31s | 237.1 | 1.99s` (**2.97x** dec / **2.59x** wall), `ctx131072` `31.97s | 127.8 | 33.96s` (**2.10x** dec / **1.89x** wall). Beats `Strata ead3842d1` (`--kv int8 --mtp-q4 all --spec 4`) on all 4 short tasks, `five_q:longdoc`, and `ctx131072`; trails by 4-17% on `ctx2k` / `ctx8k_pp` / `ctx8k_gen`. `100%` `d0 == d5` SHA parity across `UD-IQ4_XS`, `TQ_XS`, `UD-Q8_K_XL`, and `TQT-v2` (including `ctx8k_gen`).
- **RTX 5060 Ti 16 GB (`sm_120`, 31 GiB RAM, `--context 131072 --prompt-park 0`):** vs `2.0.0`: `2K/7K/27K` decode **`1.39x / 1.40x / 1.27x`**, `80K` TTFT/wall **`1.11x / 1.11x`** (`23.12s / 26.76s`), `16 GB DFlash2` code **`1.26x`** (`208.4` med, `239.8` peak, `0` OOM / `0` Xid 31), `TQT-v2` code **`1.35x`** / `80K` **`1.23x`** / 10-turn `agent` **`1.22x`** (`155.67s` vs `189.35s`). Beats `Strata 0.1.77` (`--kv q4_0 --expert-cache 6144`) on `short_code` (`2.689s` vs `4.332s`), `80K` (`26.57s` vs `42.42s`), and `agent` (`155.67s` vs `197.05s`); trails Strata decode on `2K/7K/27K` (`40.8-84.9` vs `70.7-109.1 tok/s`).
- **Looped Models (`Inkling-2-Mini-TQT`, `T=3` self-speculation):** `+10.7%` decode at `8K` (`4/4` exact MD5 match vs `stock_t3_nomtp`), `+13.3%` at `64K`, and `+4.3%` at `128K` (exact MD5 match).

---

Run commands from the repository root. These are the existing measured results, not measurements of the monitor change.

## Performance

Measured on the model and drafter above (`Qwen3.8-27B-TQ3_4S-v2.gguf` + `Qwen3.8-27B-DFlash2-TQ3.gguf`), engine built
from the named commit, tq3 KV cache, greedy, 400 output tokens. Prompts are WikiText-2 test text cut to length with a
"summarise" instruction; each number is the median of 3 runs. tok/s is the server's own timing.

RTX 3090 24 GB, engine `de8e3c8`, context 40960:

| Prompt | Prefill tok/s | Decode, no drafter | Decode, DFlash2 drafter |
|---|---:|---:|---:|
| 2K | 2,258 | 55.5 | 155.2 |
| 8K | 2,426 | 54.5 | 149.9 |
| 32K | 2,155 | 50.6 | 131.0 |

RTX 5060 Ti 16 GB (WSL 2), engine `be4fd21`, drafter on, one run each: the memory fit chose a 16K context; 2K prompt
777 tok/s prefill / 94.5 tok/s decode, 8K prompt 821 / 76.9.

Speed with the drafter follows how often its guesses are accepted. Summaries of encyclopedia text accept about 35-40 %
of the drafted tokens; reasoning text accepts more, and the LocalMaxxing reasoning prompt runs at 256 tok/s (median of
3) on the RTX 3090 with the same files.

### Qwen3.8-27B-TQ_L on NVIDIA DRIVE Thor (sm_110a, cross-compiled)

tqLLM has no official Thor target; this is a cross-compiled build (nvcc 13.1,
aarch64 host toolchain, `CMAKE_CUDA_ARCHITECTURES=110a`, zero source changes)
running on a DRIVE Thor board (Tegra264, ~60 GB unified memory). Model `Qwen3.8-27B-TQ_L.gguf` (14.7 GB) +
`Qwen3.8-27B-DFlash2-TQ3.gguf` drafter, tq3 KV cache, greedy, server timings.

200K context (`--context 200000`, prompt 197,913 tokens, 205 output tokens):

| | Prefill tok/s | Decode, no drafter | Decode, DFlash2 drafter |
|---|---:|---:|---:|
| 200K | 350.8 | 6.28 | 15.50 (2.47x, 30.1% draft acceptance) |

Short context, median of 3 runs:

| Prompt | Prefill tok/s | Decode, no drafter | Decode, DFlash2 drafter |
|---|---:|---:|---:|
| 2K (1,374) | 780 | 12.1 | 38.6 (3.2x) |
| 8K (5,109) | 920 | 11.9 | 39.3 (3.3x) |

Outputs with and without the drafter are token-identical (greedy). The 200K
decode drop versus short context is the per-token attention cost of the long
KV cache; the drafter recovers most of it. Draft acceptance falls from 35-40% at
short context to 30.1% at 200K, so the speedup drops from ~3.2x to 2.47x.

### Qwen3.8-Flash-Next (125B, 6B active) on one RTX 3090

The routed experts live in system RAM; the GPU keeps a cache of expert slots, misses go over PCIe by the copy engine and
the next layer's experts are prefetched while the current one runs. Native MTP drafts up to 5 tokens per step and
stops drafting when the draft is unsure; the output is identical to a fixed 3-token draft (greedy).

Same session, same file ([ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF),
IQ3_S) on both engines, RTX 3090 24 GB, greedy; [Strata](https://github.com/Niko1221/Strata) 0.2.2 (engine 0.1.47) with `--spec 4`:

| | tqLLM | Strata 0.2.2 |
|---|---:|---:|
| Short chats (5 x 512 tokens, each a fresh server's first request), tok/s | 91.6 | 89.6 |
| Time to first token, short chat | 0.32-0.41 s | 1.07-1.29 s |
| Time to first token, 32K prompt | 14.98 s | 15.14 s |
| Time to first token, 64K | 28.01 s | 29.18 s |
| Time to first token, 128K | 56.53 s | 58.25 s |
| Decode after 32K, tok/s | 76.4 | 72.2 |
| Decode after 64K | 85.1 | 63.6 |
| Decode after 128K | 77.1 | 47.2 |

On a warm server the same five chats run at 95.6 tok/s. Several users at once (`--np` up to 8) give the same text as one user alone. Run it from a manifest (`.tqfn`, one
`key=value` per line: `gguf=` per shard, `mtp=`, `draft_vocab=`; the engine sizes the expert cache on the device) with
`tqserve --model FILE.tqfn --tokenizer TOKENIZER.gguf`. Ready-made files and steps: [YTan2000/Qwen3.8-Flash-Next-tqLLM](https://huggingface.co/YTan2000/Qwen3.8-Flash-Next-tqLLM).

### Reproduce

```sh
sh bench/get_wikitext.sh                       # bench/data/wiki.test.raw (checksum-verified)
# native build: starts tqserve itself, without and with the drafter
python3 bench/relbench.py --bin build/tqserve --gpu "RTX 3090" --wiki bench/data/wiki.test.raw --out results.jsonl \
  --model v2=models/Qwen3.8-27B-TQ3_4S-v2.gguf \
  --drafter models/drafters/Qwen3.8-27B-DFlash2-TQ3.gguf --vocab models/mtp-vocab/atx_65536.txt
# or against the Docker server above (start it with -e KV_FORMAT=tq3 to match)
python3 bench/relbench.py --url http://localhost:8086 --mode dflash2 --gpu "RTX 3090" \
  --wiki bench/data/wiki.test.raw --out results.jsonl --model v2=models/Qwen3.8-27B-TQ3_4S-v2.gguf
```

Each line of `results.jsonl` records the GPU, the model file, the settings and the engine commit the server reports
(`GET /health`). A second RTX 3090 (also driving a desktop display) reproduced decode within 1 % and prefill 4-15 % lower;
prefill varies more between cards than decode.
