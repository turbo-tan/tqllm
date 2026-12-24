# Credits

[Project home](../README.md)

tqLLM re-implements ideas from the work below (no code unless listed in NOTICE). Reference = their idea, method or
weights; improvement = their idea, extended or re-implemented by us.

| Piece | Credit |
|---|---|
| Qwen3.8-27B weights, MTP head, chat template | Qwen team, Alibaba ([Qwen](https://huggingface.co/Qwen)) |
| GGUF format, K-quant / IQ block layouts, reference engine; base of our llama.cpp-tq3 fork | ggml authors, [llama.cpp](https://github.com/ggml-org/llama.cpp), Georgi Gerganov |
| DFlash / DFlash2 drafting method and drafter weights (served here in TQ3 / TQ4 with a 65,536-token draft vocabulary) | Jian Chen, Yesheng Liang, Zhijian Liu, [z-lab](https://github.com/z-lab/dflash) ([arXiv 2602.06036](https://arxiv.org/abs/2602.06036)) |
| Rotation-based quantisation, the lineage of the TQ3 / TQ4 weight formats and the tq3 KV cache | Google Research, [TurboQuant](https://research.google/blog/turboquant-redefining-ai-efficiency-with-extreme-compression/) |
| turbo2 / turbo3 / turbo4 KV types, REFRACT quality metric | Tom Turney (TheTom), [turboquant_plus](https://github.com/TheTom/turboquant_plus) |
| Trellis-coded KV idea (tcq codecs; codebooks and kernels ours) | spiritbuun (buun), [buun-llama-cpp](https://github.com/spiritbuun/buun-llama-cpp) |
| Learned rotations for quantisation | Avarok, TorQuant |
| Fixed chat template (v22, embedded in our files) | froggeric, [Qwen-Fixed-Chat-Templates](https://huggingface.co/froggeric/Qwen-Fixed-Chat-Templates) |
| Trellis weight codec behind X3 / X3.1 and the EXL3 packs (mul1 codebook, Hadamard + suh / svh); X3 kernels ported from it via llama-paw (see NOTICE) | turboderp, [ExLlamaV3](https://github.com/turboderp-org/exllamav3); Tseng et al., QTIP ([arXiv 2406.11235](https://arxiv.org/abs/2406.11235)) |
| X3 / X3.1 GGUF layout and PAW-27B-X3.1 weights; llama-paw X3 kernels (ported, see NOTICE) | PAW, llama-paw |
| Window GEMV design for X3 decode (one decode per tile into the mma, no grid barrier) | TRUSS (trellis-kernel) |
| TQV-12 (4-weight vector codebook) and TQT (trellis-code) weight formats at TQ4's size, their GPTQ / Viterbi quantisers, calibration prompts and guides (PRs #56, #59, #61) | [@Scoobylolo](https://github.com/Scoobylolo) |
| GPTQ (Hessian-based error-compensating rounding; vector variant in the TQV-12 quantiser) | Frantar, Ashkboos, Hoefler, Alistarh, [GPTQ](https://github.com/IST-DASLab/gptq) ([arXiv 2210.17323](https://arxiv.org/abs/2210.17323)) |
| Incoherence by Hadamard rotation plus vector codebooks for weights, the idea behind TQV-12 (our codebook, layout and kernels) | Tseng, Chee, Sun, Kuleshov, De Sa, QuIP# ([arXiv 2402.04396](https://arxiv.org/abs/2402.04396)) |
| Bitshift trellis code with computed (table-free) codes, incoherence processing and BlockLDLQ, demonstrated on Llama 2 / 3: the method behind TQT (our c2 code, 18-bit window, layout, encoder and kernels) | Tseng, Sun, Hou, De Sa, QTIP ([arXiv 2406.11235](https://arxiv.org/abs/2406.11235)) |
| Trellis weight types in a llama.cpp-family engine (IQ2_KT / IQ3_KT / IQ4_KT), prior engine implementation of QTIP-style weights | Iwan Kawrakow, [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) |
| FlashAttention tiling | Tri Dao et al., [flash-attention](https://github.com/Dao-AILab/flash-attention) |
| Speculative sampling | Leviathan, Kalman, Matias ([arXiv 2211.17192](https://arxiv.org/abs/2211.17192)); Chen et al. ([arXiv 2302.01318](https://arxiv.org/abs/2302.01318)) |
| Gumbel-max sampling of a large softmax screened through a cheap first pass (the idea behind the exact sampled head: our per-row error screen, top-p bounds and kernels) | Mussmann & Ermon, ICML 2016 ([PMLR v48](https://proceedings.mlr.press/v48/mussmann16.html)); Mussmann, Levy & Ermon, UAI 2017 ([arXiv 1707.03372](https://arxiv.org/abs/1707.03372)) |
| Token-tree verification (our hybrid Gated DeltaNet tree kernels build on it) | SpecInfer, Miao et al. ([arXiv 2305.09781](https://arxiv.org/abs/2305.09781)); [Medusa](https://github.com/FasterDecoding/Medusa), Cai et al.; [EAGLE](https://github.com/SafeAILab/EAGLE), Li et al. |
| Directional ablation: projecting a residual-stream direction out of a model's activations at run time (the idea behind `--ablate`; our TQAB file, stream projection and kernels) | Arditi, Obeso, Syed, Paleka, Panickssery, Gurnee, Nanda ([arXiv 2406.11717](https://arxiv.org/abs/2406.11717)) |
| Prompt-lookup drafting (`--lookup`) | Apoorv Saxena, [prompt-lookup-decoding](https://github.com/apoorvumang/prompt-lookup-decoding) |
| W-TinyLFU windowed frequency admission for the partial-RAM host expert tier (`HostTierIndex`) | Gil Einziger, Roy Friedman, Ben Manes, *TinyLFU: A Highly Efficient Cache Admission Policy* (ACM TOS 2017) |
| Comparison baselines | [Unsloth](https://huggingface.co/unsloth) UD quants; [HyperQwen](https://github.com/syv-ai/HyperQwen); [ExLlamaV3](https://github.com/turboderp-org/exllamav3), turboderp; [vLLM](https://github.com/vllm-project/vllm); Strata, Niko1221; LocalMaxxing |

### Contributors

[@Scoobylolo](https://github.com/Scoobylolo) has contributed 47 commits across 32 merged pull requests, far beyond the
weight formats in the table above:

| Area | Contribution (pull requests) |
|---|---|
| Weight formats and quantisers | TQV-12 and TQT at TQ4's size with their GPTQ / Viterbi quantisers and guides (#56, #59, #61); FNT, the trellis-coded routed-expert format for Flash-Next with its tensor-core kernels and quantiser (#89), FNT-kX and the per-layer-rate quantiser; the proposal of k = 8 with 512-weight groups for Qwen4-35B-A3B (#135) |
| Flash-Next engine | on-demand expert streaming, pinned expert packs, long-context attention fixes and memory savings, expert dedup kernels, exact resumed turns in the prompt cache (#116), draft reporting (#96), run-time directional ablation (`--ablate`), image input (#136), decode launch cuts (#138), prompt park (#144), MTP bank rebuild (#154), vision bank borrow (#165), MTP BF16 KV fix (#168), `--turn-chunks fast` (#169) |
| Qwen3.5 / 3.8 engine | IQ4_XS GGUF loading, int8 prefill, faster MTP drafting (#33), run-time LoRA adapters (`--lora`, #54), `--embed-host` / `--head-host` (#53), verify-attention and matvec kernels (#69), Gated DeltaNet state storage, prompt park with one slot (#132) |
| Multi-GPU and vision | `--split layer` image input across the ranks (#130) |
| Sampling, tools and build | exact draws from the int8 LM head's whole-vocabulary distribution, `tqkld` per-token output, the monitor's phone layout and thinking selector, a warning-free `-Wpedantic` build |

Community contributors (v2.0.0 -> v3.0.0):
- [@fdematos](https://github.com/fdematos): Qwen4 `UD-Q8_K_XL` BF16 MTP (#148), 2-GPU `--split layer` vision (#152), duplicate BF16 prefill upload fix (#156), vision VRAM lending (#159 / #173 / #176).
- [@Robinlovelace](https://github.com/Robinlovelace): RTX 5060 Ti (`sm_120`) MoE/Qwen4 optimizations and CUDA 13.1 fixes (#143).
- [@Mu2ma254](https://github.com/Mu2ma254): WebP image decoding and format error reporting (#174).
- [@alexg0](https://github.com/alexg0), [@mpisat](https://github.com/mpisat), [@sebastianrcnt](https://github.com/sebastianrcnt): bug reports and testing across Mac Metal (#160-#164), quantized QSA KV (#157), and draft-vocab safety (#147).

[@Robinlovelace](https://github.com/Robinlovelace) (Robin Lovelace) brought Qwen4-35B-A3B to 16 GB Blackwell cards (RTX 5060 Ti,
`sm_120`, CUDA 13.1) in #143: faster TQT and FNT-512 expert kernels (pre-rotated MMA decode, fused gate + up + SwiGLU
prefill GEMM), 16 GB auto-fit and KV host-keep defaults, the 40 x 256 routing profile, parallel expert-pack load, the
CPU miss pool for experts, `--idle-exit-seconds`, and fixes for a stale prefill staging plan and the `sm_120` tests.

[@fdematos](https://github.com/fdematos) made Qwen4-35B-A3B Unsloth `UD-Q8_K_XL` work with MTP in #148: the draft layer's BF16
routed experts are converted to Q8_0 in memory so the grouped expert kernels can run them (the file is unchanged).

### Testers

Thank you to the testers from X who ran tqLLM on their own hardware and reported back: 0x443, Ricky Spanish,
lackonendes and GandalfOne.
