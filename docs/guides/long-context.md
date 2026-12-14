# Long context and TqCache

[Documentation](../README.md) / [Project home](../../README.md)

## Long context on a 16 GB card (TqCache)

Ask for more context than the GPU holds and the memory fit keeps the oldest KV positions in system RAM (exact: the
output is the same as with all KV on the GPU) instead of refusing the request. Reading that part over PCIe costs decode
speed, so use it for prompts past what the GPU holds; below that, the default context is faster.

RTX 5060 Ti 16 GB (Linux), Qwen3.8-27B-TQ_XS + DFlash2-TQ3, tq3 KV, 200,389-token prompt, decode tok/s (11-17):

| setup | where the KV lives | decode |
|---|---|---|
| TQ_XS, `--context 204800` | 82,944 of 204,800 positions in RAM (TqCache) | 43.7 |
| TQ_XS-QSA, `--context 204800 --qsa-from 49152` | part in RAM; each token reads only the picked blocks | 109.5 |

1.0.1 measures the same 43.7 on this card (58,368 positions in RAM); the 113 tok/s row this guide used to show came from an
earlier Windows / WSL 2 setup (10-06) and does not reproduce on this card today. For 100K+
prompts on 16 GB use the QSA file ([Choose a setup](choose-your-setup.md)).

The fit reserves RAM for the whole requested context up front, so a larger `--context` moves more positions to RAM even for
prompts that would fit on the GPU. Ask for more context than the default only when the prompts
need it.

## Cards on a slow PCIe link (x1 risers, Gen1)

A card on a PCIe 1.0 x1 link moves about 0.25 GB/s. Two defaults then cost far more than on an x16 card, and both have
a flag.

- **Prompts past one prefill chunk (4096 tokens) lend the expert banks.** The prompt read releases the banks, streams
  the experts it needs through the link (about 26 GB for a 4.5K prompt on Qwen4-35B-A3B TQ_XS), and the decode that
  follows stays at 2-5 tok/s. `--prefill-borrow 0 --prefill-chunk 4096` keeps every expert resident, so a prompt of any
  length that fits is read at the GPU's own speed and decode stays fast. A prompt whose plan does not fit with no banks
  lent is refused with `prefill plan: N MB needed, M MB free after releasing 0 banks`. `--prefill-borrow N` lends N
  banks to every prompt past one chunk, not only to the one that does not fit, so it slows every long prompt (see the
  prompt-cache table below); a smaller chunk is the cheaper fix.
- **K/V older than 16384 positions lives in host memory on small cards** and each decode step reads the picked blocks
  back over the link. `TQFN_KV_HOST_KEEP=262144` keeps it on the GPU. That leaves less room for the prompt plan, so
  pair it with `--kv qsa-q8` (1088 B per position against 2048 for bf16; the other K/V formats have no selected-position
  attention and are refused with `--qsa-from`). `qsa-q8` is not bit-exact against bf16 K/V.

Two Tesla V100 (`sm_70`, 16 GB each, both on PCIe Gen1 x1), one 121 GB host (shared with other jobs), `--split layer --split-at 20`,
Qwen4-35B-A3B-TQ_XS.gguf with the MTP head (`--mtp --draft-max 5`, 40,960-token draft vocab), `--exact on --context 262144
--qsa-from 4096 --prompt-cache off`, built for `sm_70` with CUDA 12.9 from commit 40cd74d, one request at a time,
48-token greedy reply, a repeated English sentence as the prompt, second request after a restart (the first is slower
while the graphs warm up):

| prompt | setup | prefill tok/s | decode tok/s |
|---|---|---|---|
| 4.5K | defaults | 46 | 2.8-5.1 |
| 4.5K | `--prefill-borrow 0 --prefill-chunk 4096` | 436 | 101 |
| 99K | `--prefill-borrow 0 --prefill-chunk 4096`, bf16 K/V, `TQFN_KV_HOST_KEEP=16384` | 1,200 | 24 |
| 99K | the same, `TQFN_KV_HOST_KEEP=262144` | 1,490 | 96-102 |
| 99K | the same with `--kv qsa-q8` | 1485 | 90 |
| 198K | the same with `--kv qsa-q8` | 1558 | 93 |

With bf16 K/V the longest prompt that fits is about 133K tokens (133,246 read at 1,521 prefill and 93 decode tok/s on
3.0.0, commit d6076c9; 144K is refused); with `qsa-q8` 246,656 tokens fit on 40cd74d. A hidden-code-word check (temperature 0, the
word placed 30% and 85% of the way in) answered correctly at 99K, 198K and 246K with `qsa-q8`; it is a sanity check, not a
quality benchmark.

### With the prompt cache on

`--prompt-cache on` makes a conversation's next turn read only its new tokens: a 66K-token chat prompt's second turn
starts in 0.3-0.4 s instead of re-reading 66K tokens. With `--np 2` or more, the cache also keeps finished
conversations' K/V on the device, which takes room from the next prompt's plan:

- **Use `--prefill-chunk 2048`.** The prefill plan of a 66K prompt needs about 3.9 GB free at a 2048 chunk against
  4.3-4.7 GB at 4096; it grows with the prompt (about 4.45 GB for 75K at 2048), and a replica with every expert
  resident has about 4.5-4.8 GB. A smaller value is kept for chat prompts too (before #211 it failed every chat prompt of 2048 or more new tokens).
- **Two long conversations at once do not fit.** A 75K prompt beside a slot still generating a 23K conversation was
  short (4459 MB needed, 4320 MB free); a running conversation's K/V does not move, so such a prompt waits for the
  other to finish (#213).
- **Keep `--prefill-borrow 0`.** Any N above 0 lends N banks to every multi-chunk prompt and streams the experts over
  the link; on small cards `auto` lends every bank.
- **A kept conversation's K/V moves to host when a new prompt is short.** A finished 66K conversation holds about
  0.9 GB. When the next prompt's plan is short, the old positions of kept conversations move to host memory (the newest
  8192 stay on the device) and the prompt is read. Before that, a second 66K conversation beside a kept one was refused
  102 MB short.

Two CMP 100-210 (`sm_70`, 16 GB each, both on PCIe Gen1 x1), `--split layer --split-at 20 --np 2 --prompt-cache on
--kv qsa-q8 --context 262144`, `TQFN_KV_HOST_KEEP=262144`, the same model and draft setup as above, a 66,284-token chat
prompt (Python source), 64-token greedy reply:

| setup | first read | prefill tok/s | second turn |
|---|---|---|---|
| `--prefill-borrow 0 --prefill-chunk 4096` | refused (4733 MB needed, 4572 MB free) beside a kept 29.6K conversation | - | - |
| `--prefill-borrow auto --prefill-chunk 4096` | all 20 banks lent, ~297 GB of experts streamed; not finished after 15 min | 36 | - |
| `--prefill-borrow 4 --prefill-chunk 4096` | 369 s | 180 | 0.33 s |
| `--prefill-borrow 2 --prefill-chunk 2048` | 2 banks lent though the plan fit; ~5 min | ~200 | - |
| `--prefill-borrow 0 --prefill-chunk 2048` | 82 s | 810 | 0.33 s |
| the same, a second 66K conversation beside the kept one | 86 s (412 MB of kept K/V moved to host) | 770 | 0.4-5.8 s |

Decode at 66K stayed at 80-110 tok/s in every row that finished.
