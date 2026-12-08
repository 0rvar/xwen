# Qwen4-35B-A3B: the hyper-connection mix folded into the up gemm at prefill

2026-12-08, [354a75e](https://github.com/0rvar/xwen/commit/354a75e). The seventh perf
lever on this checkpoint and the fifth and last on prefill, after the
[tensor attention kernel](qwen4-35b-prefill-attention.md), the
[split-activation gemm with two folds](qwen4-35b-prefill-gemm-and-folds.md) and the
[fused carrier write-back and norm](qwen4-35b-prefill-hc-write-norm.md). That last
record named this lever as the one prefill candidate left above the stop rule. This
record is what was built from it, and it closes the prefill ledger for the checkpoint.

Every figure here is relative. The machine was shared with other sessions throughout,
so each number is a paired ABBA quad between two pinned builds, and `pmset -g` read
` lowpowermode         2` on every row. High power is not claimed. No absolute tok/s was
recorded.

## What shipped

At prefill a gate's up projection wrote its `[rows, hc_count * hidden]` output to
memory, and `hc_mix` read it straight back in the next launch. `src/ops/hc_up_mix.metal`
holds two kernels that run the up gemm and the mix as one dispatch, so that output is
never written:

- `kernel_hc_up_mix_q8_0`, a copy of the dense Q8_0 tensor gemm in `dense_mm.metal`.
- `kernel_hc_up_mix_bf16`, a copy of the split-activation gemm in `bf16_split.metal`.

One threadgroup owns a 64-column by 128-token tile of the mixed output. For each stream
it zeroes the gemm's destination registers, runs that stream's tile as the separate gemm
does (same staging, descriptor, operand order and K walk), then folds the tile into a
per-thread accumulator with `hc_mix`'s own statement, in its stream order. The final
scale is `hc_mix`'s multiply. Threadgroup memory is what the gemms use, 4096 B and
20480 B, inside the 32 KB limit.

- The kernels are in their own Metal library, so the two gemms they copy are untouched
  for every other caller.
- A gate folds when its up route is one of those two gemms, the geometry tiles (`hidden`
  a multiple of 64, `low_rank` of 32), the activations and the weight view bind, and the
  device launches the kernel and gives a thread at most 64 elements of the tile.
  Anything else keeps the gemm and `hc_mix` as two launches.
- The 64-element bound is asked of the device once per form, by a small probe kernel
  that writes the destination's per-thread capacity for the same 64 by 128 tile. The
  in-kernel NaN guard stays as the last line.
- A read of 8 rows or fewer never folds, on either form. That is the 8-row fold floor.
  Below 9 rows the bf16 route is a gemv and not the gemm the kernel copies, and a
  one-token read must not launch a prefill kernel.
- The fused decode gate is untouched. It returns before the mix.
- Both `qwen4exp` checkpoints take it. Qwen4-35B-A3B folds all 81 gates, 40 on the Q8_0
  kernel and 41 on the bf16 one. Flash-Next's planes are Q8_0.
- `XWEN_HC_UP_MIX_CLASSIC=1` keeps the two launches. It is bit-identical to the
  default, so it is a timing arm and not a control.
- `logits-dump` reports `hc_up_mix` as `fused`, `classic`, `mixed f/t` or `none`,
  counted over every multi-row read on every path. A folded up projection is its own
  route in `hc_routes`: `gemm_mix` for the Q8_0 kernel and `bf16_split_mix` for the
  bf16 one. The `hc_gemm` label does not change.

## The mix's rounding is written down

The risk in the fold was the mix statement compiling differently in a second library,
unrolled over 64 elements. Before pinning anything, `kernel_hc_mix` was measured against
two host forms. It matches the fused-multiply-add form on 6144 of 6144 elements and the
uncontracted form on 3907. So the form that shipped all along was the contracted one,
chosen by the compiler.

That form is now explicit in both `kernel_hc_mix` and the fold: one fused multiply-add
per stream, `acc = fma(sigmoid(u), normed, acc)`, in stream order, with contraction and
reassociation pinned off. No bit moved, on this checkpoint at 3851 tokens or on
Flash-Next at 600.

- `mix_accumulates_by_fused_multiply_add_in_stream_order` asserts the fused form on
  every element. The two forms differ on over 10% of them.
- The carrier `[1, 2^-24, -1, 2^-24]` under a sigmoid of exactly one gives 2^-26 in
  stream order and 2^-25 in any other. It is asserted on `hc_mix` and on both fused
  kernels.

## Two copied gemms and what holds them equal

The gemm body is copied, not shared. Sharing it would put the 27B's FFN and shared-expert
gemms in the blast radius of a hyper-connection change, and the semantic reviewer
advised against it. The price of a copy is drift, and the first version had nothing that
failed when one copy was edited without moving bits on the tested shapes.

`// hc_up_mix copy begin` and `end` markers now sit around both copied K loops and
around their originals in `dense_mm.metal` and `bf16_split.metal`. Those are
comment-only changes there. `the_up_mix_k_loops_are_their_originals` needs no GPU: it
strips comments and indentation, sets the dense gemm's three template names to their
Q8_0 values, and asserts the marked text equal. The rule that follows is that an edit to
a copied K loop is made in both places.

## Paired A/B

Prefill tok/s, lever E against a 652e873 pin.

| Model, tokens | Valid quads | Readings |
|---|---|---|
| Qwen4-35B-A3B, 3851, final pin | 5 of 5 | +1.99, +1.76, +1.07, +1.37, +1.68% (mean +1.6%) |
| Qwen4-35B-A3B, 3851, prototype | 5 of 5 | +1.61, +1.65, +1.72, +1.89, +1.46% (mean +1.7%) |
| Qwen4-35B-A3B, 16k, final pin | 3 of 12 | +1.67, +0.67, +2.01% |
| Flash-Next, 3851, final pin | 1 of 8 | +1.98% |

Ten quads at 3851 tokens, mean +1.6%, three of them under +1.5%. The prototype round
ran the same kernels.

The 16k row is an indication only. The machine was busy and nine quads were rejected
for anchor drift. Six of those nine also read positive.

The Flash-Next row is not the five valid quads that were asked for. The anchors were
apart by 4% to 20% in the other seven quads. All eight read faster, +2.0 to +15.8%, so
there is no sign the fold is slower there and it is not gated per shape. Flash-Next's
prefill on the new kernels is unmeasured in any sense a figure needs.

Peak footprint, mean per arm inside the same A/B, is not above the pin's: 11.83 GB
against 12.05 at 3851 tokens (10 runs each), 11.33 against 11.84 at 16k (24 runs each),
and 21.17 against 21.53 on Flash-Next.

## Why it is half the estimate

The lever D record priced this at about 3.5%. It reads 1.6%. Profile at 3851 tokens with
per-buffer GPU timing. Profiled numbers rank and are not figures.

| | before (652e873) | after |
|---|---|---|
| up gemms, Q8_0 (40 gates) | 15.3 ms | |
| up gemms, bf16 split (41 gates) | 27.7 ms | |
| `hc_mix` (81 gates) | 47.2 ms | |
| `kernel_hc_up_mix_q8_0` | | 27.0 ms |
| `kernel_hc_up_mix_bf16` | | 45.7 ms |
| total | 90.2 ms | 72.7 ms |

17.6 ms saved of 1091, 1.6%, which is what the A/B reads. The estimate assumed most of
`hc_mix`'s 47 ms was the read of the up projection's output. It is not. The read of the
normed carrier, 126 MB per gate, and 31.5 M sigmoids per gate stay, and they are most of
it. The Q8_0 kernel saved 11.6 ms and the bf16 one 5.9.

## The stop-rule call

The stop rule set for the prefill arc was +1.5% at 3851 tokens. Both rounds' means
clear it, at +1.6% and +1.7%, and three of ten quads do not. The implementer reported
the lever as sitting right at the rule and left the call to the coordinator.

The coordinator kept it. The reasons: the fold is bit-identical, so it carries no
correctness price; peak footprint is not above; it removes a 126 MB write and read per
gate; and the alternative was to throw away a reviewed kernel for a margin inside the
noise of a shared machine. That call is the coordinating agent's and not the owner's.
The owner can overrule it, and the patch is self-contained: reverting 354a75e, or
shipping `XWEN_HC_UP_MIX_CLASSIC` as the default, takes it out.

## Verification

On the final pin, 652e873 plus the reviewed patch, compared file by file with the tree.

- At 3851 tokens the default is bit-identical to 652e873 at every position, and so is
  the kill switch. Provenance reads `fused` and `classic`, so the two sides are known to
  be different code. `hc_write_norm` is unchanged at `mixed 158/160`.
- Flash-Next at 600 tokens: default equals kill switch equals the lever D pin's dump, to
  the bit.
- Kernel level, `up_mix_matches_the_gemm_and_the_mix_bitwise` in `src/ops/hc.rs`: both
  kernels against their gemm followed by `hc_mix`, at 2048, 1803, 300, 129, 10 and 9
  rows, both shipped geometries and a three-stream one, logits spanning past plus and
  minus 4, and a liveness check that moving one stream of `normed` moves the result.
- Gate level, `a_read_with_the_mix_in_the_up_gemm_is_the_separate_read_bitwise` in
  `src/qwen4exp/hc.rs`: a BF16 gate, a Q8_0 gate and a plane-less f32 gate, three arms
  in one process. The default, `XWEN_HC_GEMM_QMATMUL` down only (the up still folds,
  bitwise, counted) and up only (never folds). The admission is asked directly at 1, 2,
  8, 9 and 40 rows for both routes.
- Stack level, `the_mix_folds_into_the_up_gemm_and_changes_no_bit` in
  `src/qwen4exp/stack.rs`: three tiny fixtures, 48 tokens. 0 of 9 gates fold on the
  all-f32 file, 9 of 9 on the mixed file and 9 of 9 on the Qwen4 layout, the same
  tapped and untapped, 0 of 9 under the forced switch. Logits and every tap are
  bit-equal between the arms.
- The Qwen4 replay gate passed with both controls, `XWEN_ATTN_F32=1` and
  `XWEN_ATTN_TENSOR_CLASSIC=1`, on the pin before the review fixes: 0 hard, 24 steps off
  the trajectory against the CPU witness's 23, allowance 13.7. The coordinator's own
  run on that tree passed both controls too. The Flash-Next replay passed with 0 hard.
  Neither gate was rerun after the fixes, the dumps being bit-equal.
- `cargo fmt` clean. `ops::hc` and `qwen4exp::`: 141 passed. Full
  `XWEN_REQUIRE_HF_CACHE=1 cargo test --release`, alone on the GPU: 1688 passed,
  0 failed, 44 ignored.

## Review

Four reviewers on the first version, read-only: one Opus, one Fable semantic, Codex and
Gemini. None found a wrong result. Opus compared both copies with their originals line
by line and found them equal. The semantic reviewer's verdict was to keep the lever,
narrowly. What they changed:

- **Per-thread capacity.** Codex and Gemini both found that a device could pass the
  thread-count check and still give a thread more than 64 elements of the tile, in which
  case the kernel's guard wrote NaN where the gate should have fallen back. The capacity
  probe and the refusal above 64 are the fix.
- **Rounding.** Three reviewers found that bit identity rested on two libraries making
  the same contraction choice with neither pinning it. Pinned as above, in both kernels.
- **Drift.** The markers and the no-GPU test, as above.
- **Flash-Next.** The default checkpoint's speed had not been measured. One round was
  run, with the result above.
- **Weight bind.** The admission checked that the activations bind and not the weight
  view. It checks both now (device, size, alignment) and falls back.
- **One-token and small reads.** A one-row read could launch the fold under
  non-default thresholds, uncounted, and a two-row BF16 expectation in a test was wrong.
  The 8-row floor covers both.
- **Provenance.** The counter saw only the split path. It now counts every multi-row
  read on every path, the decode gate's row window and the candle chain under
  `XWEN_HC_CLASSIC` counting as not folded. The fold got its own route names, where a
  reader had to combine two keys.
- **The `hc_gemm` probe.** `XWEN_DUP_STAGE=hc_gemm` had stopped repeating the up
  projection. The fused call is under the probe again, and the probe's doc says it
  repeats the mix with it on this arm.
- **Smaller.** Checked conversions for every value cast to i32 in the admission, the
  pipeline-launch cache split into two slots by dtype, a test expectation that no longer
  depends on `XWEN_DENSE_MM_MIN_SEQ`, and the kernel file's header citing the real tests.

The fixed tree did not get a second review round. The implementer was cut off mid-fix by
a usage limit and resumed on an intact tree; every verification figure above is from
after the resume.

## The prefill ledger is closed

This is the statement, and the evidence is
[the table of every profile row above 1%](qwen4-35b-prefill-hc-write-norm.md) in the
lever D record, section "Every profile row above 1% on 96e45e7", each row with its
verdict. That table named one candidate above the 1.5% stop rule, `hc_mix` folded into
the up gemm's store, and this lever is that candidate. Nothing in it is left above the
rule.

What the five prefill levers measured on Qwen4-35B-A3B at 3851 tokens, each paired
against the commit before it:

| Lever | Commit | Reading |
|---|---|---|
| A, attention on `flash_tc` | 03325f1 | +10.0% (+21.2% at 16k, +33.1% at 65k) |
| B, split-activation BF16 gemm | 61c4c81 | +1.9 to +2.9% |
| C, `qg_split` and `gated_residual_rows` | 96e45e7 | +4.9 to +6.7% on B (B and C +8.3 to +8.8%) |
| D, carrier write-back and norm | 652e873 | +1.8 to +2.6%, mean +2.1% |
| E, mix in the up gemm | 354a75e | +1.1 to +2.0%, mean +1.6% |

Compounded, 1.100 x 1.085 x 1.021 x 1.016 is about +24% since 2d8529a. That is
arithmetic over paired deltas and not a measurement.

What is left, and why none of it is planned:

- **The tensor gemms: routed experts 24.1%, f16 projections 18.2%, the Q8_0
  hyper-connection gemm 6.4%, `flash_attn_tc` 4.8%.** They are on the tensor kernels
  already and are compute-bound. The routed expert gemm reads about 29 TFLOP/s against
  37 to 45 isolated; the gap is attributed to ragged per-expert tiles, which is an
  inference, and no candidate is priced. Reopen with a priced candidate. The Flash-Next
  ledger item on expert gemm efficiency stays open in TODO.md for that.
- **`delta_scan`, 13.4%.** A sequential recurrence, fused already. No candidate is
  priced. Reopen with one.
- **The one-term bf16 gemm, about 2.7%.** Refused on replay evidence, not on cost
  ([record](qwen4-35b-prefill-gemm-and-folds.md), "The noise-floor experiment"). Reopen
  on new evidence about `XWEN_HC_BF16_PREFILL=1`, not on its price.
- **The hyper-connection glue that remains.** `kernel_hc_write_norm_inject` at 68 ms
  and the two fused up-and-mix kernels at 73 ms. Both are bandwidth-bound and the
  traffic they move is the traffic the math needs.
- **Items under the 1.5% bar**, each a line under "Not taken now" below or in the lever
  D record: the bf16 epilogue (0.6%), not materialising `normed` (about 1%), a parallel
  `mm_id_map0` (at most 1.1%), the router and small GDN gemms on candle (1.8%, exact on
  purpose), down-plane geometry (perhaps 0.6%).

Closed means no prefill item for this checkpoint is on the Front and none is planned. It
does not mean measured to the end: the quiet-window re-measure listed in
[perf-state.md](../perf-state.md) is still due, and a row that reads differently there
reopens the question with a number.

## Not taken now

- **The bf16 epilogue costs about 18 ms where the Q8_0 one costs 11.7.** Likely register
  pressure, not measured: 64 floats of the destination plus a 64-float accumulator are
  live across the stream and K loops, and the split gemm holds more besides. The mix
  code is the same macro. Bringing it to the Q8_0 figure is 6 ms, 0.6%, under the stop
  rule alone. Reopen when someone is in that kernel for another reason.
- **A Q8_0-only fold.** The fallback if the bf16 kernel ever has to go. The Q8_0 copy
  alone is 11.6 ms, the bf16 one 5.9 ms, 0.54%. Reopen if the bf16 copy drifts or a
  device refuses it.
- **Not materialising `normed` on the BF16 gates.** Still about 1%, and still its own
  change: the down gemm would have to norm in its staging. It did not fall out of this
  lever. Reopen with a measurement that puts it above the stop rule.
- **Sharing the gemm body between the originals and the fold.** Advised against in
  review, for the blast radius. Reopen if a third copy is ever wanted.
- **Five valid quads on Flash-Next and at 16k.** Not obtained on a busy machine. Part of
  the quiet-window re-measure.
- **A second review round on the fixed tree.** Not run. The fixes are covered by the new
  tests and the bitwise dumps.

## Files

`src/ops/hc_up_mix.metal` (new: the two kernels and the two capacity probes),
`src/ops/hc.metal` and `src/ops/hc.rs` (the pinned mix, the launchers, the kernel
tests), `src/ops/dense_mm.metal` and `src/ops/bf16_split.metal` (markers only),
`src/ops/dispatch.rs`, `src/ops/mod.rs` and `src/ops/pipelines.rs` (admission, the
switch, the counters, the library), `src/qwen4exp/hc.rs` (`matmul_route`,
`up_mix_weight`, the gate test), `src/qwen4exp/stack.rs` (the stack test),
`src/bin/logits-dump.rs`, `src/parity_schema.rs`, `scripts/parity-gate.ts` (strips the
switch).
