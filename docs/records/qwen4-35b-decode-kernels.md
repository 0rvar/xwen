# Qwen4-35B-A3B: the router by counting and the Q8_0 row-group gather

The second lever of the perf arc, 2026-12-07, shipped as
[2d8529a](https://github.com/0rvar/xwen/commit/2d8529a). It took the decode candidates
left after the fused hyper-connection gate
([qwen4-35b-hc-gate.md](qwen4-35b-hc-gate.md)), ranked from
[qwen4-35b-perf-baseline.md](qwen4-35b-perf-baseline.md). Decisions are in
[decisions/kernel-policy.md](../decisions/kernel-policy.md) and
[decisions/refuted-perf-directions.md](../decisions/refuted-perf-directions.md), current
figures in [perf-state.md](../perf-state.md).

`pmset -g` read ` lowpowermode         2` on every row below. **Every figure here is
relative.** Other sessions were running tests on the machine, so the arc measured paired
differences and recorded no new absolute tok/s. The absolutes are due one re-measure on
a quiet machine.

## What shipped

- The MoE router kernel picks the top_k by counting over a shortlist and keeps the
  bitonic network as a fallback. Its output is bit-identical to the network. It is
  shared by every MoE checkpoint.
- A Q8_0 expert gather with rows of at most 512 inputs, which is this file's down
  projection, takes a kernel where each simdgroup owns one row. It is not bitwise.
- Decode is +2.5% at 596 tokens and +2.3% at 3851 on Qwen4-35B-A3B against 4597170.
  Flint is +2.9% and Flash-Next +1.0%, both from the router alone.
- Prefill logits at 3851 tokens are bit-identical to 4597170 at every position.
- Flash-Next and Flint are bit-identical to 4597170 over 128 greedy steps.
- The replay gate passes with no hard step: 27 against the witness's 23, allowance 14.1.
- Two older problems were fixed on the way: a one-row read past the plane in the classic
  Q8_0 gather, and a load that accepted a router wider than its expert stacks.

## Protocol

Pinned binaries, both detached worktrees under /tmp: 4597170 and 4597170 plus the final
diff, checked equal to the tree that was committed. One model process at a time under
the GPU lock.

Each comparison is a set of ABBA quads, Y X X Y, 512 decode tokens a run, a fresh
process per run. A quad is discarded when its two anchors or its two candidate runs
differ by more than 1.5%, and each quad waits until the one-minute load average is under
8. The delta is X over Y, per quad.

| Comparison (X against Y) | Valid quads | Per-quad delta, % | Mean | sd |
| --- | --- | --- | --- | --- |
| Qwen4 at 596 tokens: final against 4597170 | 5 of 5 | 2.33, 2.34, 2.63, 2.34, 2.69 | +2.47% | 0.18 |
| Qwen4 at 3851 tokens: final against 4597170 | 5 of 5 | 2.16, 2.11, 2.35, 2.34, 2.65 | +2.32% | 0.21 |
| Qwen4, router: final against `XWEN_MOE_ROUTER_SORT_CLASSIC=1` | 5 of 8 | 1.74, 1.10, 0.98, 1.33, 1.45 | +1.32% | 0.30 |
| Qwen4, rows: final against `XWEN_MV_ID_Q8_ROWS_CLASSIC=1` | 5 of 5 | 1.44, 1.56, 1.44, 1.50, 1.44 | +1.48% | 0.05 |
| Flint: final against 4597170 (router only) | 5 of 5 | 3.12, 2.97, 2.78, 2.70, 2.74 | +2.86% | 0.18 |
| Flash-Next: final against 4597170 (router only) | 5 of 5 | 0.47, 1.15, 1.26, 1.16, 0.86 | +0.98% | 0.32 |

The rows were measured on the tree before the second review round. That round added one
atomic load a thread to the router kernel and nothing else on a finite token's path.
Decode logits are bit-identical before and after it and the kernel timing did not move,
so the rows were not re-run.

The first report of this arc gave the router +2.1%. That was wrong: the kill switch of
the first tree ran counting and then the network, so the control arm was slower than the
old kernel. The switch skips counting now and the row above is the corrected figure.

Qwen3.6-35B-A3B is not cached and was not run. It shares the router, covered at its
shape (256 experts, top 8, softmax) by the bitwise test and the kernel timing. Its Q8_0
build would also take the rows kernel on its 512-wide down planes, which is unmeasured.

## The router

`kernel_moe_router` in `src/ops/moe_glue.metal`. The smallest of the simdgroup maxima
bounds a shortlist. Each shortlisted expert counts the entries strictly larger than
itself and writes itself to that place. The network orders the token instead when:

- its top_k holds a shared probability,
- any logit or probability is non-finite,
- or the count did not place exactly top_k experts.

How it is kept bitwise:

- Raw logits are classified by their bits, through an integer pointer, before any
  arithmetic. The library compiles with fast math, so a float comparison promises
  nothing for NaN or infinity.
- A flagged row lists nobody, so it is never ranked. The network rewrites all of the
  order.
- A lane or simdgroup with no expert reports -1 and the bound is taken over the
  simdgroups that hold one. There is no infinity in the kernel.
- A shape counting cannot bound, fewer simdgroups holding an expert than top_k (128
  experts with top 8, 256 with top 16), is launched on the network. The host decides
  (`dispatch::moe_router_arm`) and the kernel makes the same test on what it finds.

`XWEN_MOE_ROUTER_SORT_CLASSIC=1` skips counting entirely. Which arm ran is visible: the
ids buffer carries one flag word per token past the selection, outside the
`(seq, top_k)` tensor every consumer reads through. `XWEN_MOE_ROUTER_ARM_STATS=1` is a
diagnostic that reads the flags back per launch and counts fallbacks. Over 128 greedy
steps Flint fell back on 1 of 34,733 tokens and Qwen4 on 0 of 29,560.

The test is `router_counting_matches_the_network_bitwise`. It names its arms, so the
environment cannot change what is graded. Shapes: 256/8, 256/6, 512/10, 250/8, 200/4
(a simdgroup of padding only), 128/8 and 256/16, the last two required to come out of
the network. Rows: distinct, a tie outside, a tie straddling the cut, a tie inside, NaN,
NaN in slot 0, all +inf, one -inf, a floor whose probabilities underflow to zeros tied
inside the top_k, a saturated sigmoid (logits 30 and up), several tokens, and a
two-token batch of a finite row and a row with one +inf, whose flags must read 0 then 1.
Both gatings. It asserts bit equality between the arms, against candle where candle is
defined, and the per-token flag, so a counting arm that always fell back fails. With the
raw-logit test removed the test fails on the -inf softmax row.

Kernel timing, `router_arm_microbench` (an ignored test, arms alternated in blocks, 12
rounds, under load):

| Shape | Counting | Network | Ratio, median (range) |
| --- | --- | --- | --- |
| 256/8 softmax (Qwen4, 35B) | 4.37 us | 9.01 us | 0.479 (0.469-0.566) |
| 512/10 softmax (Flash-Next) | 5.55 us | 11.10 us | 0.501 (0.488-0.509) |
| 256/6 sigmoid (Flint) | 3.76 us | 8.60 us | 0.446 (0.395-0.456) |
| 256/6 sigmoid, every token saturated | 11.54 us | 8.43 us | 1.367 (1.355-1.389) |

After the second review round the same four read 0.479, 0.506, 0.448 and 1.366. A
saturated token costs 1.37 times the network, and counting breaks even when 62% of
tokens fall back. Flint's measured rate is 0.003%, so no per-shape gate was added.

## The row-group gather

`kernel_mul_mv_id_q8_0_f32_r1` in `src/ops/mv.metal`. One row per simdgroup, a bare
`simd_sum`, no threadgroup memory. It is taken for Q8_0 expert rows of at most 512
inputs. It sums in a different order from the classic kernel, so it is not bitwise;
`XWEN_MV_ID_Q8_ROWS_CLASSIC=1` keeps `kernel_mul_mv_id_q8_0_f32_v`.

- The tests force both arms through `Mode::MvVendored` by name. They cover widths 96,
  160 (one ragged pass), 288 (eight blocks, then one) and 512, and assert that 544, 640
  and 2048 are refused, which keeps Flash-Next's 640-wide Q8_0 down planes off it.
- The must-differ assertion applies above 256 inputs. At or below that the two kernels
  have the same partition and agree to the bit.
- The 512 bound is measured (pinned, +1.5%). The exclusion of 2048 inputs, and one row a
  simdgroup against two and four, are profiler readings only.

Qwen4 with the rows switch set is bit-identical to 4597170 over 128 greedy steps. With
the default the same 128 tokens come out and the largest top-5 logit delta is 1.19,
which is this checkpoint's rounding amplification and why the replay gate is the grade.

## Two older problems fixed

- The classic Q8_0 gather pairs rows and, for an odd row count, read one row past the
  plane. ggml's kernel does the same. The result was already discarded and no shipped
  plane has an odd row count. The load is clamped to the last real row now.
- A MoE layer whose router width differs from its expert stack depth is refused at load,
  naming the layer and the three depths (`ensure_stacks_cover_router`, both runners,
  test `expert_stacks_must_match_the_router_width`). Before, 256 router outputs over 255
  experts loaded and would panic on id 255. Router width and stack depth match on every
  MoE layer of the cached Qwen4, Flash-Next and Flint files.

## What the dump says

`logits-dump` reports `moe_router_sort` and `mv_id_q8_rows` from launch counters, with
the counts under `decode_routes`. The counters increment after the dispatch, so a failed
pipeline counts nothing. Values seen:

- Qwen4 decode: `counting` and `rows`, or `classic` with the rows switch.
- A prefill-only Qwen4 dump: `counting` and `none`. A prefill chunk under mm_id's
  minimum length gathers through mv_id and does count as `rows`.
- Flash-Next and Flint: `counting` and `none`.
- `none` is also what the Reference runner, `XWEN_MOE_GLUE_CLASSIC`, `XWEN_MV_CLASSIC`
  and a dense file read.

`decode_routes` counts every launch, prefill included: Qwen4's 128-step dump reads 5120
router launches and 5080 rows gathers. Neither field is registered in
`PROVENANCE_FIELDS` and the schema version is still 12, which is how the fused gate left
its observed keys. `src/parity_schema.rs` says so: observed fields that no tier pins stay
out of the table.

## Built, measured, removed: no measurable gain

- **Gate and up gathers in one launch.** -0.3 to -0.5 tok/s, three rounds, fixed arm
  order.
- **The shared expert's gate/up launched with only the simdgroups that own a block.**
  -0.4 tok/s, three rounds, fixed arm order.
- **A row-group layout for the hyper-connection gate's up-mix kernel.** Priced first:
  the launch with its dot products skipped profiles at 3.5 us against 11-12 with them, a
  ceiling near 5%, so it was built, one simdgroup per carrier column, Q8_0 and BF16, and
  it passed against the oracle. Paired ABBA against its own switch: -1.03, -1.38, -1.38,
  -0.99, +0.17, mean -0.92%, sd 0.64, 5 valid of 7. Per launch it profiled at 9.9 us
  against 10.8 on Q8_0 and 15.1 against 11.5 on BF16. A Q8_0-only version would be worth
  about 0.3%. The down kernel is a different regime (256 rows of 8192 inputs) and was
  not tried.
- **An earlier counting design that ranked all 256 experts**, and the rows kernel at
  2048 inputs, were dropped on profiler readings alone and never reached an A/B.

The profiler misled twice in this arc: a 37.2 against 41.6 us reading and the 3.5 us
floor above both failed to turn into decode time. A per-launch profile ranks; the paired
A/B prices.

## Priced, not built

- **`kernel_delta_ba_fused_t1` occupancy**, 0.25 ms a token. Deferred by analogy with
  the two launch-geometry experiments above that showed nothing, which is not evidence
  about that kernel.
- **The GDN and attention gemv rate.** It rests on the earlier refuted retune.
- **The hyper-connection norm computed once per gate.**
- **One gemv per merged plane**, at most 0.9%.
- **Fold the router gemv into `kernel_moe_shexp_gate_up`.** The best candidate left on
  decode: about 1.5% by estimate, not bitwise, removes 40 launches a token. It is a
  ledger item in [TODO.md](../../TODO.md).

## Reviews

Round one read the first tree: two Opus reviewers split router and rows, a Fable semantic
reviewer, Codex and Gemini. None found a wrong result on a shipped shape. What they did
find, all fixed before the commit:

- The kill switch ran counting plus the network, so the router's gain was overstated.
- Shapes with fewer simdgroups than top_k were not handled, and the kernel used
  `-INFINITY` as a floor under fast math.
- The two dump fields were derived from the environment and not from what ran.
- Test gaps: no assertion on which arm ran, no saturated sigmoid, no odd shapes, no
  refusal cases for the rows kernel, tests that inherited the caller's environment.
- Codex: classify by bits and fall back unless exactly top_k places are written; the
  odd-row read in the classic gather; no load check of router width against stack depth.

Round two read the fixed tree, one Opus reviewer and Codex. Opus found no blocker. All
six of Codex's findings were true:

- A flagged row was still shortlisted and ranked before the flag was read. Under fast
  math a NaN could count itself into a place a finite expert also took, two
  unsynchronized stores to one entry. The network rewrote the order afterwards, so no
  wrong output was possible and none was seen. A flagged row lists nobody now.
- The Reference runner took no router width. Fixed, as above.
- The launch counters incremented before steps that can fail. Moved.
- Two test gaps, the +inf batch and the partial second pass. Added.
- The `XWEN_MV_CLASSIC` over-read, recorded below and not fixed.

The round-two fixes have had no outside review of their own. The gate was re-run on the
committed tree and read the same as on the tree before them.

## Not taken now

- **Reads past a plane with a ragged row count.** With `XWEN_MV_CLASSIC=1` the gather is
  candle's baked Q8_0 kernel, which the clamp in `mv.metal` does not reach: it loads a
  whole row group and guards only the stores. The same one-row over-read is in the dense
  matvec kernels, which pair rows and build the second row's pointer unclamped:
  `q8.metal:155`, `f16.metal:184`, `bf16.metal:174`, `f32.metal:156`. The result is
  discarded and no shipped plane has such a row count. Reopen: a file with an expert row
  count that is not a multiple of the row group, or a dense plane with an odd row count.
  The fix is the clamp `mv.metal` has, `min(r0 + row, ne01 - 1)`.
- **The router switch is the old path, not the old binary.** With
  `XWEN_MOE_ROUTER_SORT_CLASSIC=1` the network runs alone inside the new kernel, which
  declares 4.4 KB more threadgroup memory and stores one flag word. The +1.32% row is
  against the switch; the rows against 4597170 are against the old binary. Reopen:
  anyone who needs the router's own gain to a few tenths of a percent should A/B against
  a pin.
- **A tighter shortlist bound.** Bound the shortlist by the top_k-th largest simdgroup
  maximum and not the smallest. Nothing changes on Qwen4 or the 3.6-35B, where the 8th
  largest of 8 is the smallest. Flint would take the 6th of 8 and Flash-Next the 10th of
  16. Not built and not timed: the k-th largest needs another barrier per token or 256
  compares a thread, and the timing test's uniform logits say nothing about a real
  router's shortlist length. An estimate by arithmetic, not a measurement: under 0.3% on
  Flash-Next, inside the 0.32 sd of its A/B. Reopen: a shortlist measured on
  Flash-Next's real logits at over about 150 of 512.
- **The `decode_routes` key name.** It counts prefill launches too. No tier pins the
  dump's fields, so the name stayed. Reopen: a tier that pins it.
- **Registering the two dump fields in the parity schema.** Reopen: the day a tier has
  to pin one.
- **The full suite with `XWEN_REQUIRE_HF_CACHE=1`.** `cargo test --release` passed once
  before round two (lib 1651 passed, 43 ignored); after it only the touched modules were
  re-run (`ops::moe_glue` 18, `ops::mv_id` 15, `moe::` 25).
- **Flash-Next's own replay gate** was not re-run for this lever. Its 128 greedy steps
  are bit-identical to 4597170.

## Where decode stands

The token still reads 3.90 GB of weights, so the bytes-only ceiling is unchanged at the
141-148 tok/s estimate. Two of the three low-occupancy kernels the baseline named are
settled: the router is taken, and the shared expert's launch geometry showed no
measurable gain twice. What is left on plain decode is small by every estimate: the
router gemv folded into the shared-expert kernel at about 1.5%, `delta_ba` unpriced, and
the hyper-connection remainder. MTP drafting is the large lever and is its own arc.
