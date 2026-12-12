# Qwen4-35B-A3B perf baseline: the first figures, the budgets and the lever ranking

The record of the session that took Qwen4-35B-A3B's first pinned figures and profiled
its decode and prefill, 2026-12-07, 15:10-16:20 CET. No production code changed. The
figures are in [perf-state.md](../perf-state.md) "Qwen4-35B-A3B, a design target with no
figure yet", the levers in [TODO.md](../../TODO.md), and the two levers the measurement
refuted in [decisions/qwen4.md](../decisions/qwen4.md). The correctness arc that came
before it is [qwen4-35b-correctness.md](qwen4-35b-correctness.md).

Every number is measured unless the line says **est.** (estimated from a measurement) or
**inferred**.

## Conditions

- `pmset -g`, verbatim, at the start and again from the bandwidth test at 15:45:
  ` lowpowermode         2`. No high-power claim. `bench.ts` labels this "full" only
  because it is not 1.
- Pinned binary: `/tmp/xwen-pin-0cd7a8b/target/release/xwen`, a detached worktree at
  [0cd7a8b](https://github.com/0rvar/xwen/commit/0cd7a8b), `cargo build --release
  --locked`. All figures come from it.
- Profiling binary: `/tmp/xwen-prof/tree/target/release/xwen`, the same commit built
  against a scratch copy of candle-metal-kernels that counts dispatches by kernel and
  launch shape and, with `XWEN_PROF_TIME=1 CANDLE_METAL_COMPUTE_PER_BUFFER=1`, sums GPU
  time per command buffer. It is the Flint-profile instrument rebuilt, the repo having no
  dispatch counter. It was used for counts and rankings and never for a figure.
- One model process at a time under `/tmp/xwen-gpu.lock`, 45-60 s idle between rounds,
  arms interleaved, anchors at both ends.
- `generate --model qwen4-35b --no-draft --raw --stats` with `XWEN_BENCH=1`, which runs
  a throwaway prefill before the measured one.
- A recheck an hour later on the same pinned binary, one run each, read 77.6 tok/s decode
  at 596 tokens and 2805 tok/s prefill at 3851, with the same `pmset -g` line. Both are
  just above the session's ranges and neither replaces them.

## Figures

### Short context

| Fixture | Prompt tokens | Prefill tok/s, rounds | Decode tok/s, rounds |
| --- | --- | --- | --- |
| decode-630, 256 decoded | 596 | 2425-2440 | **76.3, 76.4, 76.4, 76.6** |
| decode-630, 768 decoded | 596 | 2429 | 75.7 |
| decode-630, 64 decoded | 596 | 2435 | 77.6 |
| prefill-925 | 880 | **2681, 2685, 2695** (`bench.ts` round 2658) | |
| prefill-4k | 3851 | **2776, 2776, 2783, 2792** (`bench.ts` round 2781; 12 later base runs, median 2776.5) | |
| prefill-4k, 256 decoded | 3851 | 2789, 2791 | **72.5, 72.6** |

The decode anchor read 76.6 on the first run of the session and 76.3 on the last, a 0.4%
drift.

Two of the twelve later 3851-token base runs read 2467 and 2532. Both were the first run
after the 45 s idle of a round whose next arms then also read low, so the prefill probe
rows further down are ranges over two rounds and not single values.

Decode is 5% slower at 3851 tokens than at 596 because the context is past the indexer's
2048-key budget: 1450 dispatches a token against 1294.

### Long context

`scripts/longctx.ts`, raw prompt, plain decode, 192 tokens decoded.

| Prompt tokens | Prefill s | Prefill tok/s | Decode tok/s | `footprint` peak |
| --- | --- | --- | --- | --- |
| 16,415 | 8.50, 8.64 | 1931, 1901 | 71.0, 70.6 | 10-11 GB |
| 65,509 | 53.96, 53.99 (discarded first run 57.9) | 1213, 1214 | 69.8, 69.9 | 15 GB |
| 131,411 | 129.1 (discarded first run 130.9) | 1018 (1004) | 69.8 (69.7) | 21 GB |
| 258,057 | 304.2 (discarded first run 307.4) | 848 (839) | 66.7 (66.8) | 25 GB |

`footprint` reports whole GB at this size, so the last column is coarse. The process
counter's peak from `/usr/bin/time -l`, which leaves out the mapped weights, is
11.67-11.74 GB at 596 tokens and 12.15-12.19 GB at 3851. The 34.9 GB of resident weights
sit on top of both.

The last row is 258,057 tokens and not 262,144 because the harness asks for 1024
positions of headroom over the prompt and the usable cap is 262,144. The 131k and 258k
rows are one kept run each, so they are single values.

### Time to first token

Not instrumented on its own. For a loaded model it is the prefill time plus one decode
step of 13 ms: 0.245 s at 596 tokens, 0.33 s at 880, 1.39 s at 3851, 8.5-8.6 s at 16k and
54 s at 64k, all measured prefill times. A cold CLI process adds the load. The process
wall for the 596-token run with 256 decoded was 7.73-7.79 s, of which 0.49 s is the two
prefills and 3.35 s the decode, so the load is about 3.9-4.0 s with the page cache warm
(**est.** by subtraction).

### Harness change

`scripts/longctx.ts` reads `XWEN_LONGCTX_TOKENIZE` for the `llama-tokenize` binary,
because the main pin's cannot read this GGUF. The runs used
`reference/llama.cpp-qwen4/build/bin/llama-tokenize`. `/tmp/longctx` has to exist before
the first run, the corpus write not being awaited. `bench.ts` already had the
`qwen4-35b` entry.

## Decode budget

One token at a 596-token context is 13.07 ms, 76.5 tok/s.

### Bytes

Summed over the `xwen inspect` tensor table.

| Plane class | Tensors | Bytes per token | Dtype read |
| --- | --- | --- | --- |
| hc_ffn up/down | 80 | 671 MB | BF16 on disk, f32 resident (336 MB if read as 16-bit) |
| lm head | 1 | 540 MB | Q8_0 |
| GDN attn_qkv | 30 | 535 MB | Q8_0 |
| experts gate, up, down (8 of 256 each) | 120 | 3 x 357 MB = 1070 MB | Q8_0 |
| GDN attn_gate | 30 | 267 MB | Q8_0 |
| GDN ssm_out | 30 | 267 MB | Q8_0 |
| hc_attn up/down | 80 | 178 MB | Q8_0 |
| attention q | 10 | 178 MB | Q8_0 |
| shared expert | 120 | 134 MB | Q8_0 |
| attention o | 10 | 89 MB | Q8_0 |
| router and shexp gate | 80 | 84 MB | F32 |
| indexer projections | 40 | 26 MB | BF16 |
| PLE key, value, conv | 6 | 22 MB | Q8_0 / BF16 |
| attention k, v | 20 | 22 MB | Q8_0 |
| GDN beta, alpha, conv, a, dt | 180 | 20 MB | f32 |
| output_hc | 3 | 17 MB | BF16 on disk, f32 resident |
| hc inject, hc norms | 160 | 13 MB | f32 |
| token_embd row, PLE table rows | 2 | under 0.1 MB | Q8_0, IQ4_NL |
| **Total** | | **4.13 GB** | |

State and KV, **est.** from shapes: the GDN state of 30 layers (32 heads x 128 x 128 f32
plus the conv columns) is 66 MB read and 66 MB written; KV is 12 MB at 596 tokens and
caps near 42 MB once the indexer selects 2048 keys. About 0.1-0.15 GB together.

### Bandwidth this session

`ops::bandwidth::tests::bandwidth_sweep`, three rounds, in the pinned tree.

| Read size | Median GB/s |
| --- | --- |
| 2 GB, 256 MB | 548-578 |
| 32 MB | 534-542 |
| 4 MB | 435 |
| 1 MB | 267 |
| 256 KB | 102 |

**The bytes-only ceiling is 130-137 tok/s**: 4.13 + 0.1 GB at 548-578 GB/s is
7.3-7.7 ms. With the hc_ffn planes read as 16-bit the token is 3.90 GB, 6.7-7.1 ms,
**141-148 tok/s** (**est.**).

### Dispatches

From the profiling binary: **1293.8 dispatches, 25.8 commits, 3.02 syncs and 2.98 blits
per token**. At 3851 tokens of context it is 1450.3 dispatches, 29.3 commits and 3.02
syncs.

| Population | Per token | What |
| --- | --- | --- |
| hc | 567 | seven per gate over 81 gates: `hc_norm_split`, `hc_inject`, down gemv, `hc_silu_quarter`, up gemv, `hc_mix`, `hc_write`. This is the split path; the fused gate never runs |
| MoE | 318 | eight per layer: three expert gathers, router gemv, `moe_router`, `moe_silu_mul`, `moe_shexp_gate_up`, shexp down gemv, `moe_epilogue_shexp` |
| GDN | 209 | seven per layer: qkv, gate and ssm_out gemvs, `delta_conv`, `delta_ba_fused_t1`, `delta_scan`, `delta_gnorm_sigmoid` |
| attention and indexer | about 190, 346 past the indexer budget | q, k, v, o gemvs, norms, rope, casts, copies, sdpa, indexer gemv; past 2048 keys also `qsa_gather` twice, `qsa_select` and a two-pass sdpa |
| head and sampler | about 10 | lm head gemv on 124160 threadgroups, softmax, sampler tail |

### CPU

`/usr/bin/time -l`, user plus sys, 768 against 64 decoded tokens: (6.48 - 5.09) s over
704 tokens is **1.97 ms of CPU per token**, 15% of the token. Decode is not CPU-bound.

### What a launch costs here

`XWEN_MOE_GLUE_CLASSIC=1` on the pinned binary adds 555.6 dispatches a token, counted,
and takes decode from 76.5 to 70.9 tok/s at 596 tokens (three rounds each) and from
72.55 to 67.5 at 3851 (two rounds each). That is **+1.03 ms a token both times, 1.85 µs
per dispatch** for small dependent glue launches. Flash-Next's budget used about 4 µs on
average and Flint measured 2.3-3.0.

### GPU time per kernel at decode

One command buffer per dispatch. The sum is 14.05 ms a token against 13.07 ms of
unprofiled wall, 1.07x, so decode on this model is close to a serial sum of its kernels
and the table is a usable ranking. The same instrument read 2.2x on Flint.

| Kernel and population | n per token | GPU ms per token | Bytes | GB/s achieved |
| --- | --- | --- | --- | --- |
| `kernel_mul_mv_q8_0_f32_attn` (GDN qkv, gate, out; attention q, k, v, o) | 129 | 2.91 | 1359 MB | 467 |
| `kernel_mul_mv_id_q8_0_f32_v` (expert gate, up, down) | 119 | 2.63 | 1070 MB | 407 |
| candle `gemv_float32`, twice (hc_ffn down and up as f32) | 81 | 1.45 | 671 MB | 461 |
| buffers holding two dispatches (**inferred**: `hc_norm_split` and `hc_inject`) | about 160 | 1.36 | small | |
| `kernel_mul_mv_q8_0_f32` (hc_attn down and inject on 32 threadgroups, hc_attn up on 1024) | 81 | 1.19 | 178 MB | 150 |
| lm head | 1 | 0.91 | 540 MB | 597 |
| `kernel_moe_shexp_gate_up` (129 threadgroups) | 40 | 0.50 | 89 MB | 177 |
| `kernel_moe_router` (**1 threadgroup**) | 40 | 0.40 | | |
| `kernel_delta_scan` | 30 | 0.28 | 66 MB of state | |
| router gemv `kernel_mul_mv_f32_f32_v` | 40 | 0.27 | 84 MB | 308 |
| `kernel_hc_mix` (8 threadgroups), `hc_write` (32), `hc_silu_quarter` (1) | 240 | 0.25, 0.22, 0.15 | | |
| `kernel_delta_ba_fused_t1` (8 threadgroups) | 30 | 0.25 | 15 MB | |
| everything else | about 290 | about 1.3 | | |

### Where the 13.07 ms goes

1. **Bytes are 7.3-7.7 ms**, 56-59%.
2. **The hc path is about 4.6 ms of GPU time for 0.85 GB**, which is 1.5 ms of bytes.
   About 3 ms is launches (567 of them), low occupancy (kernels on 4, 8, 1 and 32
   threadgroups, the Q8_0 hc gemvs at 150 GB/s) and the f32 doubling of the BF16 planes.
3. **Two byte-bound gemv classes run below the measured rate**: experts at 407 GB/s and
   GDN and attention at 467, against 548-578. Closing both fully is 0.7 + 0.5 ms, an
   upper bound.
4. **Other occupancy**: `moe_router` on one threadgroup is 0.40 ms, `moe_shexp_gate_up`
   0.50 ms for 89 MB, `delta_ba_fused_t1` 0.25 ms.
5. **Launch gaps on the rest**: about 730 non-hc dispatches at 1.85 µs is at most
   1.35 ms, and byte-bound launches yield less than that.

The 1.97 ms of CPU runs alongside, and three syncs a token is Flash-Next's number.

## Prefill budget at 3851 tokens

The prefill is 1.387 s, 2776 tok/s.

- **5.55 GFLOP per token**: twice the 2.773 B active matmul parameters, head excluded.
  **15.4 TFLOP/s end to end.**
- Two chunks, 2048 and 1803. 3494 dispatches and 5 syncs.

### GPU time per kernel

The profiled run took 1.51 s and its GPU sum is 1496 ms, against 1.387 s unprofiled, so
the table carries about 8% of inflation and prices to that accuracy.

| Stage | GPU ms | Share | Kernel, and whether it is the Metal-4 tensor gemm |
| --- | --- | --- | --- |
| Routed expert gemms | 299 | 20% | `kernel_mul_mm_id_q8_0_f32_t64` and map0. Tensor |
| GDN and attention projections, hc_ffn_up | 232 | 15.5% | `kernel_mul_mm_f16_f32_t`, 260 dispatches. Tensor (plane attribution **inferred** from launch shapes) |
| Full attention | 193 | 12.9% | candle `steel_attention_float16`, 20 dispatches at 9.6 ms. Not tensor |
| GDN scan | 167 | 11.2% | `kernel_delta_scan` |
| hc glue | 149 | 9.9% | `hc_norm_inject` 56, `hc_mix` 49, `hc_write` 42 |
| candle f32 gemms | 144 | 9.7% | `gemm_nt_f32_32_64` 70 (**inferred**: router projection), `gemm_nt_f32_64_64` 53 (**inferred**: hc_ffn_down as f32), `gemm_nn_f32` 21. Not tensor: candle steel |
| Strided copies and broadcast multiplies | 93 | 6.2% | `copy_f32_strided` 59, `bmul_f32_rstrided` 34 |
| Shared expert, hc_attn up and down | 81 | 5.4% | `kernel_mul_mm_q8_0_f32_t`. Tensor |
| MoE glue | 46 | 3.1% | `moe_combine_rescale` 22, `moe_silu_mul_l2` 12, `moe_router` 11 |
| GDN conv, gnorm | 28 | 1.9% | |
| PLE projection | 13 | 0.9% | `kernel_mul_mm_q8_0_f32`, 4 dispatches at 3.2 ms. Not tensor |
| rest | about 50 | 3% | permutes, rope, norms, qsa select |

Cross-checks on the pinned binary:

- **Duplicate-dispatch probe**, seconds added by one extra copy, range over two rounds:
  experts 0.26-0.34, hc 0.27-0.40 (of which hc_gemm 0.17-0.31), gdn 0.16-0.26 (scan
  0.14-0.23), sdpa 0.17, qsa_mask 0.01-0.09, qsa_score 0.05-0.08, router_proj 0.004-0.02.
  shexp and moe_glue disagreed between rounds (0.00-0.20 and 0.04-0.18) and are unpriced.
  The probe's hc total is larger than the GPU-time hc rows because it also repeats the
  hc gemms.
- **Control arms**: `XWEN_MM_ID_CLASSIC` reads 1924-1952 tok/s, so the tensor expert gemm
  is worth 0.61 s of 2.0; `XWEN_DENSE_MM_CLASSIC` 2597-2617, -6%; `XWEN_HC_GEMM_QMATMUL`
  2692-2695, -3%.
- **`XWEN_STACK_PROFILE`**, synced, 2796 ms of wall, ranks only: ffn 795, mixer_delta 673,
  mixer_full_attn 433, ffn_norm 306, attn_norm 203, residual_attn 143, residual_ffn 128,
  ple 51, qsa_select 48. The four hc stages are 28% of that wall.

### Q8_0 against Q4_K on the expert kernel

Isolated, `mm_id_launch_shape_throughput`, run in the scratch tree with two Q8_0
geometries added beside the 35B's Q4_K ones. Two runs, work-list NR1 64.

| Shape | Q4_K | Q8_0 |
| --- | --- | --- |
| gate/up, 256 x [512, 2048], 2048 tokens, top-8 | 940k, 948k tok/s (15.8-15.9 TFLOP/s) | 912k, 913k (15.3 TFLOP/s) |
| down, 256 x [2048, 512] | 339k, 339k (5.7 TFLOP/s) | 338k, 338k (5.7 TFLOP/s) |

**Q8_0 costs 3% on gate/up and nothing on down.** In situ the three planes together run
at about 23-30 TFLOP/s (7.75 TFLOP of work in 0.26-0.34 s). The isolated bench holds 40
outputs alive and reads lower, as it did on Flash-Next.

### Chunk and taper

At 3851 tokens, two rounds each: chunk 512 reads 1926-2086 tok/s, 1024 2230-2391, **2048
(the default) 2776**, 4096 2439-2617. The default is right.

At 65,509 tokens, where the taper halves the chunk past 49,152: the default reads 1213
and 1214 tok/s; `XWEN_PREFILL_CHUNK=2048` 1216 (first run 1169); `XWEN_PREFILL_CHUNK=1024`
1136 (first run 1129) at a 12 GB footprint; a default arm repeated afterwards 1223. **The
taper costs nothing measurable at 64k.** The default and a pinned 2048 read the same rate
and the same 15 GB footprint, and a pinned 1024 is 7% slower for 3 GB less.

2026-12-12, corrected: there was no taper in these runs. At 0cd7a8b `generate` walked
the prompt as `tokens.chunks(self.model.prefill_chunk())`, a constant 2048 on this
architecture, and the tapering `prefill_chunk_at` was on the resume path only. The
default and the pinned 2048 were the same walk, so their equal rates say nothing about a
taper, and the pinned 1024 was 1024 from the first token. Rows 11 of the lever table and
the "buys nothing" bullet below rest on the same comparison for their taper half
([record](qwen4-35b-high-context-cost.md), "Refuted").

## Levers, ranked

Decode prices are against 13.07 ms (76.5 tok/s) and prefill against 1.387 s (2776
tok/s). The gains are estimates from the measurements above; the evidence column is what
was measured.

| # | Lever | Priced gain | Evidence | Cost | Risk |
| --- | --- | --- | --- | --- | --- |
| 1 | **Fused hc decode gate at carrier 8192, with a 16-bit arm.** Seven launches a gate become three, and the BF16 planes are read as 16-bit and not f32 | **est. -2.5 to -3.0 ms, 95-99 tok/s, +24-30%.** Floor from launches alone: 324 x 1.85 µs = 0.6 ms, +5% | hc is 567 of 1294 dispatches and 4.6 ms of GPU time for 1.5 ms of bytes. Flash-Next took +9% from the same fusion with hc a smaller share | Medium: the kernel's thread partition is fixed at 160 blocks and this carrier is 256, so it needs a second geometry and a BF16/f16 variant of both kernels | Bounded, not bitwise; the parity gate re-runs |
| 1a | A sub-step of 1: keep the hc_ffn and output_hc planes 16-bit and run them on the vendored `kernel_mul_mv_bf16_f32_v` | est. -0.6 ms, +5%: 336 MB fewer bytes at about 560 GB/s | 671 MB a token is the largest byte class and is f32 only because of the load path | Small | Low: the same math with a different dtype staging |
| 2 | **MTP drafting.** Not built | est. +20% on the old head (llama.cpp's M5 figure), **+35-50% on the 12-07 head** | unsloth's table, B200, Q4: old head 2.51 mean accepted and 1.31-1.34x; updated head 3.07 and 1.51-1.63x. Our 3.8-27B MTP is 1.38-1.45x. Counter-evidence: 35B-A3B drafting reads below plain now | Large: a head graph for qwen4exp and a sidecar entry | The sidecar must be the updated one, below |
| 3 | Prefill: full attention off candle's steel kernel | est. -130 ms, +10%, if it reaches the head-128 tensor kernel's 3.4x | 193 ms, 13%, 9.6 ms a dispatch | Medium-large: `flash_attn_tensor` is head_dim 128 and bidirectional, and this is 256, causal and masked | A new kernel on a parity-gated path |
| 4 | Prefill: candle f32 gemms onto the tensor gemm (router projection, hc_ffn_down, beta/alpha) | est. -90 ms, +7%, at the 2.4x Z-Image measured for the same swap | 144 ms, 9.7% | Small-medium: `ops::matmul_bf16` exists | f16 staging of the F32 router weights changes routing near ties |
| 5 | Decode: Q8_0 expert gather geometry | at most -0.7 ms, +5.7% | 407 GB/s against 548-578 | Medium | The dual gate/up variant was a measured loss on Q4_K and is a kept artifact (`XWEN_MOE_DUAL`); not re-run here |
| 6 | Prefill: fold the strided copies and broadcast multiplies | est. -60 ms, +4.5% | 93 ms, 6.2% | Small-medium | Low |
| 7 | Decode: occupancy of `moe_router` (1 threadgroup), `moe_shexp_gate_up`, `delta_ba_fused_t1` | est. -0.4 to -0.6 ms, +3-5% | 0.40 + 0.50 + 0.25 ms of GPU time for under 110 MB | Small each | Low |
| 8 | Decode: GDN and attention gemv rate | at most -0.5 ms, +4% | 467 GB/s against 548-578 | Unknown | |
| 9 | One matmul per merged plane | at most -0.26 ms, +2%: 140 x 1.85 µs | The launch price above; these launches are byte-bound, which yield their gaps only | Small | Low |
| 10 | lm head, token_embd | none | The head is 0.91 ms at 597 GB/s, byte-bound; the embedding is one row | | |
| 11 | Per-checkpoint chunk and taper | none at 3851 or 64k | "Chunk and taper" above | | |

The silent fallbacks the correctness arc suspected are spread over rows 1, 3 and 4:
candle `gemv_float32` on the f32 copies of the BF16 hc planes at decode, candle steel
gemms and steel attention at prefill, and the non-tensor `kernel_mul_mm_q8_0_f32` for the
PLE projection, which at 13 ms is not worth a row. No Q8_0 plane was seen on candle's
QMatMul at decode beyond the hc_attn gemvs that the split path uses by design.

### MTP sidecar status

From the public Hugging Face API, 2026-12-07 15:17 CET.

- `Qwen/Qwen4-35B-A3B`: "Update MTP weights (1207)", e45bb952, 2026-12-07 12:22 UTC.
- `ggml-org/Qwen4-35B-A3B-GGUF`: last commit 2026-12-05 09:30 UTC. Not re-converted.
- `unsloth/Qwen4-35B-A3B-GGUF`: "Official Qwen4 MTP update", 2026-12-07 13:35-14:07 UTC.
  Re-converted: `MTP/mtp-Qwen4-35B-A3B-{Q8_0,Q6_K,Q5_K,Q4_K,BF16}.gguf`, the Q8_0 at
  2.0 GB.

Added 2026-12-07, later: the owner decided the sidecar comes from ggml-org only, so
unsloth's file is a status line here and not the one a drafting arc uses
([decisions/qwen4.md](../decisions/qwen4.md), "The MTP sidecar comes from ggml-org and
from nowhere else"). Row 1 shipped the same day at +10.7% and not the estimate
([qwen4-35b-hc-gate.md](qwen4-35b-hc-gate.md)).

## Refuted, and not taken now

Rows 10 and 11 are refuted by the measurement and recorded in
[decisions/qwen4.md](../decisions/qwen4.md):

- **The Q8_0 lm head and `token_embd` are not a lever.** The head gemv is 0.91 ms for
  540 MB, 597 GB/s, which is above the 548-578 GB/s the bandwidth sweep read that hour.
  The embedding is one row a token.
- **A per-checkpoint prefill chunk or taper buys nothing.** 2048 is the best chunk at
  3851 tokens by 6-31%, and at 65,509 the taper's halved chunk reads the same rate and
  the same footprint as a pinned 2048.

Rows 1 to 4, 6 and 7 are ledger items in [TODO.md](../../TODO.md). Three rows carry only
an upper bound and no estimate of what is reachable, so they are not items:

- **Row 5, the Q8_0 expert gather at decode.** At most +5.7%. The kernel reads 407 GB/s
  and nothing here says why, and the one known variant, the dual gate/up gather, was a
  loss on Q4_K. Reopen when an isolated bench of the Q8_0 `mv_id` geometry shows a shape
  that reads above 407 GB/s on this file's 512 x 2048 experts.
- **Row 8, the GDN and attention gemv rate.** At most +4%, cost unknown. Reopen with the
  expert gather: both are Q8_0 gemvs reading below the streaming rate, and a finding on
  one is the first thing to try on the other.
- **Row 9, one matmul per merged plane.** At most +2%. The 140 launches it removes are
  byte-bound, and a byte-bound launch gives back its gap and not the 1.85 µs. Reopen if
  the fused hc gate leaves the down and inject gemvs as two launches over one merged
  plane, where the merge is free.

## Not measured, and why

- The exact 262,144 cap. 258,057 is the nearest the harness allows.
- Time to first token as its own instrument, and `footprint` sampled at short context:
  the harness samples it only in `longctx` runs, and the short runs have the
  `/usr/bin/time -l` peak.
- Per-plane time inside the two tensor-gemm kernels at prefill. The counter keys on
  kernel and launch shape, and several planes share a shape.
- Decode per-stage prices from `XWEN_STACK_PROFILE`. Its syncs make a token 127 ms.
- The 96 B/element admission term. No run was refused, and the measured peak beyond the
  weights is 11.7-12.2 GB short and 15 GB at 64k.
- shexp and moe_glue at prefill. The probe's two rounds disagreed.
- Anything outside ` lowpowermode         2`. It was one session.
