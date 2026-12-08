# Qwen4-35B-A3B: the split-activation gemm and two exact prefill folds

The fourth and fifth levers of the perf arc, 2026-12-08, both on prefill, shipped as
[61c4c81](https://github.com/0rvar/xwen/commit/61c4c81) (lever B, the BF16
hyper-connection planes on a split-activation tensor gemm) and
[96e45e7](https://github.com/0rvar/xwen/commit/96e45e7) (lever C, a one-pass split of
`attn_q` and a folded shared-expert add). They follow
[qwen4-35b-prefill-attention.md](qwen4-35b-prefill-attention.md) and were ranked from
[qwen4-35b-perf-baseline.md](qwen4-35b-perf-baseline.md). Decisions are in
[decisions/kernel-policy.md](../decisions/kernel-policy.md) and
[decisions/qwen4.md](../decisions/qwen4.md), current figures in
[perf-state.md](../perf-state.md).

`pmset -g` read ` lowpowermode         2` on every row below. **Every figure here is
relative.** Other sessions were using the machine, so the arc measured paired
differences and recorded no new absolute tok/s. The absolutes are due one re-measure on
a quiet machine.

## What shipped

- **B.** `src/ops/bf16_split.metal` and `ops::matmul_bf16_split`. The 41 BF16
  hyper-connection gates of Qwen4-35B-A3B (`hc_ffn_*` and `output_hc_*`) left candle's
  f32 matmul at prefill, above 32 rows, for a tensor gemm that stages the f32 activation
  as two half terms. Prefill is +1.9 to +2.9% at 3851 tokens and +1.0 to +2.9% at 16k
  against 03325f1. `XWEN_HC_BF16_SPLIT_CLASSIC=1` is the old path, bit-identical to
  03325f1 at every position of the 3851-token dump.
- **C.** `ops::qg_split` writes q and the output gate of the double-width `attn_q` in
  one kernel, in place of two strided copies and a permute. `ops::gated_residual_rows`
  computes `routed + sigmoid(gate) * shared` at the MoE tail in one pass, in place of a
  broadcast multiply and an add. Both are bit-identical to the chains they replace.
  Prefill is +4.9 to +6.7% at 3851 tokens and +4.2 to +5.7% at 16k on top of B.
  `XWEN_ATTN_QG_SPLIT_CLASSIC=1` and `XWEN_MOE_SHEXP_ADD_CLASSIC=1` restore the chains,
  and so do the older `XWEN_ATTN_GLUE_CLASSIC` and `XWEN_MOE_GLUE_CLASSIC`.
- **Both together** are +8.3 to +8.8% at 3851 tokens against 03325f1.
- The Qwen4 replay gate passes on both with either control arm: no hard step, 24 off the
  trajectory against the witness's 23, allowance 13.7.
- The older one-term route, `XWEN_HC_BF16_PREFILL=1`, is unchanged and stays off.

## Protocol

Paired ABBA quads between pinned builds in detached worktrees under /tmp, prefill tok/s,
a quad kept only when its two anchor readings are within 1.5% of each other. Every
verdict below is a paired difference. The A/Bs predate the review fixes, which touch no
hot path (load-time bounds, routing predicates, tests, comments). The 16k rounds and
C's 3851 round ran on a pin of B with the other accumulation order, which changes no
work.

## Paired A/B

| Change | Against | 3851 tokens | 16k tokens |
|---|---|---|---|
| B | 03325f1 | +1.9 to +2.9% (5 quads) | +1.0 to +2.9% (6 quads, two rounds) |
| C | B | +4.9 to +6.7% (5 quads) | +4.2 to +5.7% (7 quads, two rounds) |
| B+C | 03325f1 | +8.3 to +8.8% (5 quads) | not run directly |

16k was noisy: nine quads gave three valid ones, twice. C paid more than the +4.5% the
baseline estimated for it. B paid about +2%, where the baseline had +7% against "candle
f32 gemms" as a whole. That estimate was a misattributed profile row: the 70 ms read as
the router projection was the BF16 down gemm. What is left on candle after B is the
router projection (14 ms of a 1205 ms prefill) and the small GDN gemm (5 ms), about
1.6% together.

## Lever B: the diagnosis

`XWEN_HC_BF16_PREFILL=1`, the opt-in of
[qwen4-35b-hc-gate.md](qwen4-35b-hc-gate.md), puts these planes on the bf16 tensor gemm
and was refused as a default for a hard replay step. Its record said nothing explained
why these planes were the sensitive ones. The explanation is that the damage is not
the weight. A BF16 weight converts to half exactly in f16's normal range. It is the f32
activation, which `matmul2d` consumes at reduced precision.

Measured against an f64 host product on inputs captured from a real 3851-token prefill,
ten planes, relative L2:

| Route | Error against f64 |
|---|---|
| One-term tensor gemm (the opt-in) | 3.5e-4 to 4.1e-4 |
| Activation staged as one half term | 6e-5 to 1.6e-4 |
| candle f32 (what shipped until 61c4c81) | 2.5e-7 to 1.5e-6 |
| Two half terms (the new kernel) | 1.8e-7 to 1.1e-6 |

The last row was first measured with the low term accumulated first. Review asked for
the order that ships, high term first, and it was re-measured: 5.8e-7 to 1.1e-6 on the
down planes and 1.9e-7 to 2.4e-7 on the up planes, where candle reads 8.2e-7 to 1.5e-6
and 2.5e-7 to 3.2e-7. It is closer than candle on all ten planes in either order. The
capture instrument is not in the tree.

## Lever B: the kernel and the load-time proof

The kernel stages each activation as `hi = half(x)` and `lo = half(x - hi)`. The
subtraction is exact in f32, and fast math cannot fold it away. Two tensor products
against the weight tile are accumulated in f32, the high term first.

A gate takes the kernel only where the load proves three things from its weights:

1. **No activation can leave half of f16's range.** The normed stream is bounded by
   `sqrt(hidden) * max|norm_w|`, the up projection's input by the down plane's row
   norms through `|silu(t)| <= |t|`, and both bounds are computed on the host in f64.
   The shipped file reads 503 and 3536 against a limit of half of 65504.
2. **Each plane loses under 1e-7 of its energy to half's floor.** Weights below the
   smallest half and low terms that are subnormal or dropped cost 2.9e-8 to 5.2e-8 of
   the product on the ten captured planes. The shipped worst plane loses 7e-9.
3. **The RMS eps is positive and finite.**

Any non-finite value in a weight or a norm refuses. A gate that fails any condition
keeps the f32 matmul, and the load prints one line with the counts. No gate fails on
the shipped file. The scan adds about 0.3 s to the load (4.5 s against 4.2 s with the
kill switch set, under which the bounds are not computed).

Routing is one pure function with a table test over every switch setting. The split
route is closed by its own switch and by `XWEN_DENSE_MM_CLASSIC`. Flash-Next's
hyper-connection planes are Q8_0 and never reach it. `logits-dump` reports
`hc_bf16: "split"` from the route counters.

## Lever B: parity

Mean KL against the Metal oracle at 3851 tokens:

| Build | Below 2048 | 2048 and above | Hard positions |
|---|---|---|---|
| 03325f1 | 0.00601 | 0.00812 | 2400 |
| B (and B+C, bit-identical) | 0.00655 | 0.00788 | 2400 |

Mean KL at this scale does not rank kernels on this checkpoint
([qwen4-35b-prefill-attention.md](qwen4-35b-prefill-attention.md), "The precision
question"), so these rows say only that nothing large moved. The hard position is the
one 03325f1 already reads.

The accumulation order that ships was picked by the gate. With the low term first,
`code-short` step 87 went hard under the `XWEN_ATTN_F32` control: the oracle, the
control and the CPU witness hold token 248044 over 257 by 1.67, 1.64 and 1.64 logits,
and with B switched off the margin was already only 0.84. With the high term first the
gate passes under both controls. The two orders agree to about 1e-7 and neither is
provably more accurate, having the same number of roundings at the same magnitudes. So
the choice is a selection on noise and the next section measures how much noise there
is.

## The noise-floor experiment

Nine fixtures of 256 steps: the three committed ones and six new ones built from this
checkpoint's tokenizer, with their own oracle and CPU-witness cache. The control arm is
`XWEN_ATTN_TENSOR_CLASSIC=1` on every arm. Cells are steps off the oracle's trajectory.

| Fixture | CPU witness | (a) 03325f1 | (b) B high-first | (c) B low-first | (d) one-term opt-in | (e) low-first, steel attention |
|---|---|---|---|---|---|---|
| code-short | 0 | 2 | 2 | 2 | 1 | 2 |
| text-mixed | 6 | 8 | 7 | 8 | 9 | 7 |
| long-mixed | 17 | 15 | 15 | 13 | 21 (1 hard) | 13 |
| corpus-head | 11 | 7 | 7 | 8 | 6 | 8 |
| corpus-tail | 8 | 7 | 7 | 6 | 9 | 5 |
| code-rust | 1 | 0 | 0 | 0 | 1 | 0 |
| mixed-script | 0 | 0 | 0 | 0 | 0 | 0 |
| wiki-mid | 13 | 7 | 7 | 7 | 10 | 9 |
| wiki-late | 27 | 17 (1 hard) | 18 | 20 | 13 | 18 |
| Total | 83 | 63, 1 hard | 63, 0 hard | 64, 0 hard | 70, 1 hard | 62, 0 hard |

What it shows:

- **The baseline itself has a hard step.** 03325f1 is hard on `wiki-late` step 72,
  where the oracle, the control and the witness hold their token by 1.69, 1.05 and 1.60
  logits. So by count, one hard step is inside this checkpoint's noise.
- **B has none in either order under this control.** The low-first order's step 87 is
  not hard here, because the steel-attention control prefers xwen's pick at that step.
  It was hard only under the `XWEN_ATTN_F32` control.
- **Arm (e) is still off at step 87**, so that fragility does not come from the tensor
  attention kernel of 03325f1.
- **The one-term opt-in has one hard step, and it is a larger miss.** `long-mixed` step
  117, held by 3.42, 2.92 and 2.29 logits. It is off the trajectory on 70 steps against
  62 to 64 for the other arms, which is inside sampling error.

Decisions taken on it, by the coordinator, which the owner may overrule:

- **B ships, resting on the host reference.** The replay gate cannot tell B from the
  route it replaces. The evidence for B is that it is in candle's f32 class against an
  exact product on real inputs, and closer on every plane measured.
- **`XWEN_HC_BF16_PREFILL=1` stays off.** It is 300 times less accurate against the
  host reference, its hard step is the larger miss, and it reads +7% mean KL. The count
  evidence alone does not separate it from noise, and that is said here plainly: on
  nine fixtures it has one hard step and so does the baseline. What it gives up is
  about 2 points of prefill, +4.3% against B's +2%.
- **The gate's rule is not changed.** What changes is how a result is read: on this
  checkpoint one hard step over three fixtures is inside the measured noise floor, and
  a precision change at prefill is graded first by a host reference on captured inputs.

The six extra fixtures are not committed. Adopting them into `tests/fixtures` is an
open option, and its cost is that the gate's time triples.

## Lever C: the two folds

`AttnBlock` split the double-width `attn_q` output with two strided
`narrow().contiguous()` copies and then permuted the gate. `ops::qg_split` writes q and
the gate in one kernel, the gate already in the transposed layout it is applied in. It
is a pure copy. A source past the kernel's 32-bit index keeps the copies, decided in
the routing predicate (`qg_split_fits`).

The MoE classic tail was a broadcast multiply and an add. `ops::gated_residual_rows`
does it in one pass with contraction and reassociation pinned off, so it rounds once on
the multiply and once on the add as candle's two steps do. A block that holds
`ReferenceExperts` keeps candle's chain, so an oracle-against-production comparison
still sees a fault in the kernel. A zero-row batch is refused by the kernel and skipped
by the fold.

These blocks are shared. The attention fold runs on the 3.6 and 3.8 graphs, Flash-Next,
Qwen4-35B-A3B and the 3.8 MTP head. The tail fold runs wherever the shared expert is
gated. Flint takes neither, having its own attention block and an ungated shared
expert, and the dense files have no MoE.

Bitwise checks on the final pins, 3851 tokens, every position: C default equals B
default, C with both switches equals B default, C with B off equals 03325f1, and all
three switches together equal 03325f1.

Coverage of the shared blocks:

- Qwen3.8-27B at 600 tokens, every position: the default is bit-identical to both C
  switches, with `attn_qg_split` reading fused against classic.
- A drafted greedy run on Qwen3.8-27B with the MTP head loaded, 160 tokens: the same
  text either way.
- The Flash-Next replay passes.
- Flint at 400 tokens is bit-identical and vacuous, the dump reading `none` for both.

`logits-dump` reports `attn_qg_split` and `moe_shexp_add` from launch counters, and
`scripts/parity-gate.ts` strips all three new switches from the candidate's
environment.

## Whole tree

`XWEN_REQUIRE_HF_CACHE=1 cargo test --release`, alone on the GPU: 1679 passed, 0 failed,
44 ignored in the lib, every other target ok. `cargo fmt --check` clean. The Qwen4 gate
was run by the implementer on the final pins and by the coordinator on the tree before
the review fixes, with both controls each time.

## Review

Two Opus reviewers (one per lever), one Fable semantic reviewer, Codex and Gemini, all
read-only. None found a wrong result on a shipped path. What they changed:

On B:

- The up-input bound squared weights in f32 and could underflow to a bound of zero. Row
  norms are computed in f64 now.
- A NaN was dropped by `f64::max` in the bound, and a NaN plane passed the floor check.
  Any non-finite value refuses now, tested with NaN and infinity planted first.
- A negative or non-finite RMS eps broke the proof. The split route is refused.
- Weights and activations under half's floor were not accounted for. They are measured
  and bounded at load (condition 2 above).
- "Closer than candle" had been measured on the order that does not ship. Re-measured.
- A test for every activation in [1e-3, 0.1] was added and holds the 3e-6 bar, so the
  subnormal low term is not flushed.
- The accuracy test could compare against the classic gemm under
  `XWEN_ATTN_MM_CLASSIC`. Its arms are forced by name. The bound test's mixed case
  compares bits against the exact expected mix. The split checks run at 9 and 32 rows.
- A stale doc, a wrong comment about the gemv window, and a load line that could name
  the wrong route were corrected.

On C:

- The tail ignored `XWEN_MOE_GLUE_CLASSIC`, and the frozen reference arm ran the new
  kernel. Both closed.
- `qg_split` errored past its 32-bit index after routing had chosen it. The predicate
  decides now.
- `parity-gate.ts` did not strip the new switches.
- Both block tests read a process-wide counter. They use thread-local exact deltas.
- A zero-row launch was not refused.

The semantic reviewer's main point is the one this record is built around: the replay
gate and mean KL cannot tell B from what it replaces or from the refused one-term
route, so B rests on the host reference alone. The review fixes were not reviewed
again.

## Lever D: priced, not built

On a 1205 ms prefill at 3851 tokens:

| Candidate | Price | Why not now |
|---|---|---|
| Fuse the hyper-connection glue (norm_inject, mix, write) | 141 ms, bandwidth-bound | larger rewrite, gain unknown |
| Indexer BF16 projections onto the split kernel | costs about 2 ms, more exact | changes which blocks are kept, so it needs its own grading |
| Half-staged activation for the other tensor planes | 4 times the accuracy for +10 to 35% of their time | an accuracy lever, not a speed one |
| Drop the f32 copies of the BF16 planes | memory only | still needed under the kill switch |
| Down-plane geometry | perhaps 0.6% | below the bar |
| Two remaining broadcast multiplies | 6 ms | below the bar |

Later on 2026-12-08 the first row was built in part: 652e873 runs the write and the
next gate's norm as one kernel ([record](qwen4-35b-prefill-hc-write-norm.md)).

## Not taken now

- **A principled accumulation for the split kernel.** A second destination tensor for
  the low term, added once after the K loop, would make the order a non-question. It is
  untested on this SDK and unpriced by measurement. The estimate is within about 0.2%
  of prefill either way, and it would change the bits again, which is another draw
  from the same noise. Reopen if a second kernel needs the same split, or if the order
  is ever shown to matter beyond one step.
- **The router projection and the small GDN gemm stay on candle.** 14 ms and 5 ms of
  1205, exact today, and a router is where rounding flips an expert. Reopen with an
  exact kernel for them, not a staged one.
- **The indexer's BF16 projections on the split kernel.** Reopen with a grading for
  which blocks the indexer keeps; no switch brackets that today.
- **A half-staged activation for the other tensor planes.** The 40 Q8_0
  hyper-connection gates, the experts and the attention projections run at the one-term
  precision and pass. Reopen if a host reference on one of them shows an error that
  reaches a decision.
- **Dropping the f32 copies of the BF16 planes.** Reopen when the kill switch is
  retired or memory at long context needs the 0.34 GB.
- **The 35B parity gate was not run for C.** `ggml-org/Qwen3.6-35B-A3B-GGUF` is not in
  the HF cache here. Reopen whenever the file is cached: `bun scripts/parity-gate.ts`.
- **`XWEN_ATTN_MM_CLASSIC` does not revoke the split route.** Only its own switch and
  `XWEN_DENSE_MM_CLASSIC` do. Reopen if a bisect needs one switch for every tensor
  gemm.
- **The six extra replay fixtures.** Not committed. Reopen when a precision change
  needs more than three fixtures to be graded, at three times the gate's time.

## Files

- `src/ops/bf16_split.metal`, `src/ops/bf16.rs`, `src/qwen4exp/hc.rs`,
  `src/qwen4exp/stack.rs` (B)
- `src/ops/attn_glue.metal`, `src/ops/attn_glue.rs`, `src/ops/gated_residual.metal`,
  `src/ops/gated_residual.rs`, `src/attention.rs`, `src/moe.rs` (C)
- `src/ops/dispatch.rs`, `src/ops/mod.rs`, `src/ops/pipelines.rs`,
  `src/bin/logits-dump.rs`, `src/parity_schema.rs`, `scripts/parity-gate.ts` (both)
