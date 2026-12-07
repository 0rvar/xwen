# Qwen4-35B-A3B: the fused hyper-connection decode gate

The first lever of the perf arc, 2026-12-07, shipped as
[4597170](https://github.com/0rvar/xwen/commit/4597170). The baseline it was ranked from
is [qwen4-35b-perf-baseline.md](qwen4-35b-perf-baseline.md). Decisions are in
[decisions/qwen4.md](../decisions/qwen4.md), current figures in
[perf-state.md](../perf-state.md).

`pmset -g` read ` lowpowermode         2` on every figure below. Each A/B row and each
gate run carries the line. Nothing beyond that line is claimed.

## What shipped

- All 81 hyper-connection gates of a token take the fused decode gate. Before, none did.
- Decode is +10.7% at 596 tokens (77.3 to 85.6 tok/s) and +10.2% at 3851 (73.6 to 81.1).
- Prefill is bit-identical to the baseline at 3851 tokens, every position, and so is its
  speed (2765 against 2767 tok/s).
- Dispatches per token go from 1294 to 977.
- The replay gate passes with no hard step.
- Flash-Next is bit-identical on a 612-token prompt plus 128 decode steps.
- There is no memory saving. The f32 copies of the BF16 planes stay loaded, because
  prefill reads them, and the BF16 planes are the file's own mapped pages made resident
  beside them: 41 gates x 2 planes x 4.19 MB is 0.34 GB by arithmetic. The peak footprint
  counter reads the same on both binaries because it does not count file-backed pages,
  so the resident delta is not measured.

## Why the gate never ran

Two things kept every gate of this checkpoint on the seven-dispatch split path while
`logits-dump` printed `"hc_gate":"fused"`:

- The down kernel's thread partition was fitted to Flash-Next's carrier of 320 runs of
  32 (160 threads, two runs each). This model's carrier is 4 x 2048 / 32 = 256 runs.
- `hc_ffn_down`, `hc_ffn_up` and the tail's `output_hc_down/up` are BF16 in this file,
  which the gate kernels did not read. They were resident as f32, 671 MB a token.

## The change

- `src/ops/hc.metal`: the two gate kernels are templated bodies, instantiated for Q8_0
  blocks and for dense BF16 rows. Flash-Next keeps `kernel_hc_gate_down` (160 threads,
  Q8_0) under the same name. New: `kernel_hc_gate_down_t256`,
  `kernel_hc_gate_down_bf16`, `kernel_hc_gate_down_bf16_t256`,
  `kernel_hc_gate_up_mix_bf16`.
- `src/ops/dispatch.rs`: two thread partitions, 320 runs to 160 threads and 256 runs to
  256 threads at one run each. `HcGateWeight::{Q8, Bf16}` with one `bind`.
- `src/qwen4exp/hc.rs`: `HcRead` holds optional BF16 planes beside the `QLinear`s.
  `bottleneck()` is the one place a split-path matmul picks its route and
  `gate_weights()` the one predicate for the fused gate.
- `src/bin/logits-dump.rs`: the hc provenance is observed from route counters in the
  read path, and `--top-n N` writes wider candidate lists for the replay.
- `scripts/flashnext-replay.ts`: top-20 lists on Qwen4, caches keyed on the width,
  `--bin` and `--candidate KEY=VAL`.

Routes as shipped, for a hyper-connection read of `rows` tokens:

| Rows | Q8_0 projection | BF16 projection |
| --- | --- | --- |
| up to the fused ceiling (8) | fused gate, Q8_0 kernels | fused gate, BF16 kernels |
| above the ceiling, up to 8 (a lowered ceiling or the gate switched off) | `QMatMul` gemv | bf16 gemv, exact widening |
| above 8, up to 32 | `QMatMul` | `QMatMul`, exact f32 |
| above 32 | dense gemm, as before | `QMatMul`, exact f32, as before. The bf16 tensor gemm only with `XWEN_HC_BF16_PREFILL=1` |

Switches:

- `XWEN_HC_GATE_CLASSIC=1`: no fused gate. On this checkpoint the BF16 gates then take
  the bf16 gemv at decode, so the pre-lever path is this together with
  `XWEN_HC_BF16_CLASSIC=1`. Both together reproduce the baseline's speed at both lengths.
- `XWEN_HC_BF16_CLASSIC=1`: no BF16 planes are loaded. Those 41 gates run on `QMatMul`
  everywhere and decode on the split path.
- `XWEN_HC_BF16_PREFILL=1`: opt-in, the bf16 tensor gemm at prefill for the BF16 planes.
  `XWEN_DENSE_MM_CLASSIC` revokes it, `XWEN_HC_GEMM_QMATMUL` revokes it per arm, and it
  starts at the dense gemm's row threshold.
- `XWEN_HC_CLASSIC=1`: the candle chain. No BF16 plane is built or range-scanned.

A plane or a pipeline the gate cannot use leaves that gate on the path it ran before
instead of failing: a `QLinear` plane that is not Q8_0, a BF16 plane with a value
outside f16 range or a shape `matmul_bf16` refuses, a pipeline that cannot launch the
partition. When not every gate of a checkpoint decodes fused and no switch asked for
that, the load prints one line with the counts. It prints on neither shipped file.

## A/B, pinned binaries

Baseline `/tmp/xwen-pin-0cd7a8b` (0cd7a8b), lever `/tmp/xwen-pin-lever-hc`, built from
the tree that became 4597170. `generate --model qwen4-35b --no-draft --raw -n 256
--stats`, arms interleaved, anchors at both ends, three rounds, 30 rows.

596-token prompt:

| Arm | Prefill tok/s, every run | Decode tok/s, every run | Decode median |
| --- | --- | --- | --- |
| baseline | 2386, 2389, 2395, 2390, 2399 | 76.2, 77.3, 77.2, 77.3, 77.3 | 77.3 |
| lever, default | 2394, 2398, 2394, 2395 | 85.7, 85.5, 85.5, 85.6 | 85.6 |
| lever, `XWEN_HC_BF16_PREFILL=1` | 2497, 2495, 2497 | 85.6, 85.6, 85.8 | 85.6 |
| lever, both classic switches | 2394, 2394, 2396 | 77.4, 77.3, 77.5 | 77.4 |

3851-token prompt:

| Arm | Prefill tok/s | Decode tok/s | Medians |
| --- | --- | --- | --- |
| baseline | 2771, 2767, 2755, 2762, 2765 | 73.6, 73.6, 73.7, 73.6, 73.5 | 2765 / 73.6 |
| lever, default | 2765, 2769, 2765, 2769 | 81.1, 81.1, 81.2, 80.5 | 2767 / 81.1 |
| lever, `XWEN_HC_BF16_PREFILL=1` | 2887, 2877, 2884 | 81.0, 80.9, 80.8 | 2884 / 80.9 |
| lever, both classic switches | 2759, 2763, 2756 | 73.6, 73.5, 73.5 | 2759 / 73.5 |

An earlier A/B of the first tree gave the split by switch: the BF16 planes alone +4.3%
of decode, the fused gate on the Q8_0 gates alone +4.0%. A power outage put the machine
on battery at 17:05 that afternoon and `pmset -g` read `lowpowermode 1`. The four rows
measured then are void, and one more that is plainly the same event.

## Why +11% and not the estimated +24-30%

The baseline estimated 95-99 tok/s. Measured on the profiling tree at 596 tokens:

| | Baseline | Lever |
| --- | --- | --- |
| Dispatches per token | 1293.8 | 977.2 |
| hc dispatches per token | 567 | 243 (81 down, 81 up_mix, 81 write) |
| hc GPU time per token, profiled | about 4.6 ms | 2.25 ms |

| Kernel | n | µs per launch | Bytes per launch | GB/s |
| --- | --- | --- | --- | --- |
| `kernel_hc_gate_down_t256` (Q8_0) | 40 | 13.3 | 2.2 MB | about 165 |
| `kernel_hc_gate_down_bf16_t256` | 41 | 16.3 | 4.2 MB | about 260 |
| `kernel_hc_gate_up_mix` (Q8_0) | 40 | 10.4 | 2.2 MB | about 210 |
| `kernel_hc_gate_up_mix_bf16` | 41 | 11.1 | 4.2 MB | about 380 |
| `kernel_hc_write` | 80 | 2.7 | | |

The wall moved by 1.27 ms a token, which is the estimate's floor: 324 fewer launches at
1.85 µs (0.60 ms) plus 336 MB fewer bytes at about 550 GB/s (0.61 ms). The occupancy
gain the estimate added on top did not arrive. These planes are 2.2 to 4.2 MB, 33
threadgroups cannot fill the machine, and each down threadgroup re-reads the 32 KB
carrier and the 32 KB norm weight beside about 70 KB of weight rows. So the small planes
are latency-bound at 130-380 GB/s where a large plane streams at about 560.

Measured and flat: 128 threads at two runs against 256 at one (16.8 and 17.5 µs against
13.3 and 16.3, the latter taken), rows per threadgroup from 4 to 16, mix width from 64
to 512, and folding the barrier pairs. What remains of the hyper-connection path is 243
launches and 2.25 ms profiled for 0.95 ms of bytes.

## The first version, and step 114

The first tree also moved the 41 BF16 gates' two bottleneck matmuls at PREFILL from the
exact f32 `QMatMul` to the bf16 tensor gemm, which stages the weight tile to half. That
bought +4.3% of prefill and the replay gate failed on one step: `long-mixed` step 114,
where the build picked token 8791 over the oracle's 31138 by 0.50. 8791 was in none of
the recorded top-5 lists, so the gate could not compute a gap and counted it hard.

Recording the top 20 made the step gradable, and it stayed hard:

| List | Top-1 | Rank of 8791 | 31138 minus 8791 |
| --- | --- | --- | --- |
| oracle, Metal | 31138 | 7 | 1.894 |
| oracle, CPU witness | 31138 | 17 | 3.252 |
| control, `XWEN_ATTN_F32=1` | 31138 | 10 | 2.207 |
| candidate | 8791 | 1 | -0.496 |

All three gaps are above the 1.0 band. The implementer first read it as rounding
amplified by the decode gate. The semantic reviewer recomputed the margin moves over all
256 steps from the implementer's own thirteen dumps and showed otherwise:

- The fused decode gate is the quietest arm in the set, a mean margin move of 0.039, and
  it moves step 114 by 0.000.
- Both BF16 arms already differ from the baseline at step 0, by the same 0.0888 on the
  top-1 logit, before any decode step. The move comes out of the prefill.
- Its size is ordinary for an arm that changes prefill: a mean of 0.35 and a maximum of
  2.18, where `XWEN_HC_CLASSIC` reaches 3.00 and `XWEN_ATTN_F32` 1.99.

So the lever was split. Decode ships. Prefill stays on the exact path, and the tensor
gemm at prefill is behind `XWEN_HC_BF16_PREFILL=1`, off by default, as the measured
candidate for the lever that moves the candle f32 gemms onto the tensor gemm
(decisions/qwen4.md "The hyper-connection prefill matmuls stay exact f32 on
Qwen4-35B-A3B"). On the final binary the hard step follows that switch and nothing else:
the default holds the oracle's token by +1.684, where the baseline's margin was +1.683,
and with the opt-in on it picks 8791 by 0.496.

Three sentences of the implementer's first report were withdrawn: that the bf16 gemv
alone moved the margin (that arm included the prefill change), that a rounding-only
change moves the step by 1.7 (`XWEN_DELTA_CLASSIC` also changes prefill), and that 22
against 26 off-trajectory showed the lever closer to the oracle (both are inside the
allowance).

## Parity

Replay gate, top-20 lists, 256 steps on three fixtures:

| Run | code-short | text-mixed | long-mixed | Spread, xwen / CPU / allowance | Verdict |
| --- | --- | --- | --- | --- | --- |
| final tree, `--control XWEN_ATTN_F32=1`, the gate | 255, 1 excused | 251, 5 | 237, 19, 0 hard | 25 / 23 / 13.9 | PASS |
| final tree, `--control XWEN_HC_GATE_CLASSIC=1` | 255, 1 | 251, 5 | 237, 19, 0 hard | 25 / 23 / 13.9 | PASS |
| final tree, `--candidate XWEN_HC_BF16_PREFILL=1 --control XWEN_ATTN_F32=1` | 255, 1 | 250, 6 | 241, 14, 1 hard (114) | 22 / 23 / 13.4 | FAIL |
| baseline 0cd7a8b, `--control XWEN_ATTN_F32=1` | 254, 2 | 251, 5 | 237, 19, 0 hard | 26 / 23 / 14 | PASS |

The gate was run again from the main tree before the commit: PASS, no hard step, 25
against 23, allowance 13.9. The baseline's verdict and counts are the same at top-5 and
at top-20, so the widening changed no verdict.

Per-position logits at 3851 tokens (`logits-dump --all-positions`): the final tree's
file is byte-identical to the baseline binary's, 3,825,121,280 bytes, and so is the
argmax file. Against the oracle that is the baseline's figure, 3723 of 3851 agreeing,
mean KL 0.00649 and 1 hard position. With the opt-in on: 3718, mean KL 0.00695, 1 hard.

Flash-Next: `logits-dump --model flash-next --greedy 128` on the 612-token `long-mixed`
fixture, baseline binary against the final tree. Every step's token, top-5 logits and
logit norm are identical, and only provenance keys differ. `xwen inspect` shows its 194
hc down and up planes are all Q8_0. Its own replay gate was not re-run.

Tests: `cargo test --release`, lib 1649 passed, 0 failed, 42 ignored.
`every_gate_of_the_shipped_files_decodes_fused` opens both shipped `qwen4exp` files
through the real loader and asserts each gate decodes fused, on Qwen4 with 82 BF16
planes that are bitwise the weights `QMatMul` holds. Both files were cached, so it ran.
Not tested in process: `XWEN_HC_BF16_CLASSIC`, `XWEN_HC_BF16_PREFILL` and
`XWEN_LOAD_CLASSIC` are read once per process. The opt-in is covered by the gate run
and the A/B. The copying-load branch of the range check and the out-of-range fallback
were checked by reading only.

## Review

Two Opus reviewers (kernels, integration), one Fable semantic reviewer, Codex and
Gemini read the first tree. None found a wrong-output or out-of-bounds bug in the
kernels: the thread split, the bounds on explicit counts, the Q8_0 and BF16 decoding and
the merged-plane offsets all read as sound. What they found, all fixed in 4597170:

- Memory goes up and not down, the f32 copies staying beside the BF16 planes (both Opus
  reviewers and Codex). The docs say so.
- `XWEN_DENSE_MM_CLASSIC` did not turn the tensor gemm off on the BF16 planes while the
  dump printed `classic` (semantic, Codex, Gemini). The prefill route is now the exact
  path by default and the opt-in honours the switch.
- `hc_gate` reduced 81 gates to one label, so 40 fused and 41 split read `classic`, and
  a prefill-only dump read `fused` (Codex, Gemini, semantic). The labels are counted.
- Three cases failed the load or the step where a fallback was promised: a non-Q8_0
  `QLinear` plane, a BF16 value outside f16 range, a shape or a pipeline the kernels
  refuse.
- The loader half had no test on a real file, and the Flash-Next check used a 6-token
  prompt, so its prefill never ran.
- Two doc comments were spliced onto the wrong items.

Gemini's wrapper reported that `ag-review --selftest` is due on this Antigravity
version. Codex's read-only was by instruction only.

## Not taken now

- **The norm once per gate.** Each down threadgroup re-reads the carrier and the norm
  weight. A third launch computing the norm once is the untried structural option, and
  it is unpriced. Reopen with a threadgroup-level profile of the down kernel that shows
  the re-read is the latency.
- **Which layer flips at step 114.** No tap exists on a one-token decode step, and the
  cause is isolated to one switch without it. Reopen if the precision study for the
  candle gemm lever needs to know where the half-staged weights bite.
- **A ragged 256-thread partition.** A third carrier size (640, 384, 192 or 128 runs)
  still falls to the split path, now with a load line. A ragged 256-thread fallback would
  cover every carrier up to 512 runs. Unpriced. Reopen when a third `qwen4exp`
  checkpoint has such a carrier.
- **`QLinear` owning the BF16 plane.** It would drop the 671 MB of f32 copies and the
  three sites that choose a route. It conflicts with exact prefill today, the f32 copy
  being what prefill reads. Reopen with the candle gemm lever, which wants the same
  shape, or with an exact kernel that reads BF16 rows at prefill.
- **A measured resident-memory delta.** The footprint counter cannot see mapped pages.
- **A provenance schema bump.** The new keys are additive and `parity-gate.ts` reads
  only `hc_gemm`, on checkpoints where its value is unchanged.
