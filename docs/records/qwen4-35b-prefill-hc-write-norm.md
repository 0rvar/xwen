# Qwen4-35B-A3B: the carrier write-back and the next norm in one pass at prefill

2026-12-08, [652e873](https://github.com/0rvar/xwen/commit/652e873). The sixth perf
lever on this checkpoint and the fourth on prefill, after the
[tensor attention kernel](qwen4-35b-prefill-attention.md) and the
[split-activation gemm with two folds](qwen4-35b-prefill-gemm-and-folds.md). That
record priced the hyper-connection glue under "Lever D: priced, not built" and this one
is what was built from it.

Every figure here is relative. The machine was shared with other sessions throughout,
so each number is a paired ABBA quad between two pinned builds, and `pmset -g` read
` lowpowermode         2` on every row. High power is not claimed. No absolute tok/s was
recorded.

## What shipped

At prefill every hyper-connection gate wrote its block output into the 4 x 2048 carrier
in one launch, and the next gate read the same carrier back in the next launch to norm
it. `kernel_hc_write_norm` and `kernel_hc_write_norm_inject` (`src/ops/hc.metal`) form
the written value inside the norm's threadgroup, store it, and norm it from registers,
so the carrier is not read back. The arithmetic is the two kernels' own, with
contraction and reassociation pinned off in the write, so the result is bit-identical
to the two launches.

- The attention write-back folds into the same layer's FFN gate.
- The FFN write-back is made at the end of the layer that produced it, together with
  the read of whichever gate takes the carrier next: the next layer's attention gate,
  whose result is carried into that layer, or the tail mixer after the last layer.
- The write ahead of a PLE layer stays its own launch, because the PLE addend lands
  between the write and the read.
- A one-row step never folds. A batch folds from `XWEN_HC_SPLIT_MAX_N` rows (32) up.
  The kernel itself has no row floor.
- Both `qwen4exp` checkpoints take it: Qwen4-35B-A3B and Flash-Next.
- `XWEN_HC_WRITE_NORM_CLASSIC=1` keeps the two launches. It is bit-identical to the
  default, so it is a timing arm and not a control.
- `logits-dump` counts every multi-row write-back, the plain ones included, and reports
  `hc_write_norm` as `fused`, `classic`, `none` or `mixed f/t`. The default reads
  `mixed 158/160` at 3851 tokens on Qwen4-35B-A3B (79 of 80 per chunk, the one alone
  being the write ahead of the PLE layer) and `mixed 95/96` on Flash-Next at 600.
- A gate checks once that the fused kernel's pipeline compiles and allows the thread
  count. A gate that fails keeps two launches.

## Where the glue goes on 96e45e7

Profile at 3851 tokens with per-buffer GPU timing, on a profiling pin. Profiled numbers
rank and are not figures. Total 1111.6 ms of GPU time, of which the hyper-connection
glue is 141.3 ms, 12.7%. It was 141 of 1205 before levers B and C, so its share rose
from 11.7%.

| step | ms | per launch | traffic | rate |
|---|---|---|---|---|
| `hc_norm_inject` (grouped RMS norm and injection head) | 51.1 | 357 us | ~134 MB | ~376 GB/s |
| `hc_mix` (mean over streams of sigmoid(up) x normed) | 47.7 | 310 us | ~151 MB | ~487 GB/s |
| `hc_write` (stream + block_out x inject) | 40.9 | 270 us | ~151 MB | ~560 GB/s |
| `hc_silu_quarter` | 1.1 | | | |
| tail norm | 0.5 | | | |

The down and up gemms are not glue. They sit in the split-gemm and q8 tensor rows of
the table further down. All three big steps are bandwidth-bound: each moves 134 to
151 MB per launch at 380 to 560 GB/s over a carrier of 3851 rows. None is launch or
copy overhead, so a saving has to remove traffic and not launches.

With the fold, `kernel_hc_write_norm_inject` takes 68.0 ms over 156 launches where
`hc_norm_inject` and `hc_write` took 92.0 together. That is 21.5 ms less, 1.9% of GPU
time, and the glue is about 120 ms. This profile was taken before the review round,
which changed no dispatch.

## Paired A/B

Prefill tok/s, the final pin against a 96e45e7 pin.

| Tokens | Valid quads | Readings |
|---|---|---|
| 3851 | 5 of 5 | +2.64, +2.05, +2.24, +2.04, +1.77% (mean +2.1%) |
| 16k | 5 of 23 | +1.55, +0.90, +0.73, -0.06, -3.13% |

At 3851 the earlier pin of the same hot path read +2.00, +2.35, +1.69, +1.82 and
+1.44%, and two prototype rounds +1.1 to +2.1%. The stop rule set for this lever was
+1.5% at 3851, and it clears it.

The 16k row is poorly measured. Other sessions were loading the machine and 18 of 23
quads were rejected for anchor drift. It was taken on the pin before the review round
and was not rerun afterwards, on purpose. The -3.13% quad has tight anchors and both
candidate readings low; the implementer reads it as interference inside the quad, which
is an inference. None of the other 24 valid quads across both lengths and all rounds is
below -0.1%. A prototype round at 16k read +1.21, +0.70, +0.95, +1.12 and +2.83%, and
the median of all ten valid 16k quads is about +0.9%. The lever is worth about +1% at
16k and that is not proven.

Peak footprint at 3851 tokens, mean of 10 runs per arm in the same A/B: 12.00 GB on
96e45e7 and 11.80 GB with the lever. The version before the review round read 12.02 GB.

## The design the review changed

The first version deferred the FFN write-back. After a layer's FFN the write was held
as pending and applied by whichever gate came next, so between two layers the carrier
variable was one write behind. Every reviewer traced the consumers and found none that
saw a stale carrier: the deferral lived in locals of `run_stack_hc`, nothing crossed a
chunk boundary, the indexer and QSA read the mixed vector and not the carrier, and a
tapped run wrote immediately. But the carrier tap was correct only because of that
tapped branch, a future per-layer reader would have received a plausible wrong tensor
with no error, and a tapped `logits-dump` ran a different route from an untapped one.

The shipped version defers nothing. The FFN write is made at the end of the layer that
produced it, in the same kernel as the read of the next gate, and the read result is
carried forward. The carrier is current at every statement of the loop, the tapped
branch is gone, and a tapped forward takes the same route as an untapped one. The
dispatches are the same, in the same order, and the bits are the same. The semantic
reviewer proposed this form; the alternative it also priced, folding only the
same-layer attention write, keeps 40 of 79 folds and about half the gain.

## Verification

On the final pin, 96e45e7 plus the reviewed patch, compared file by file with the tree.

- At 3851 tokens the default is bit-identical to 96e45e7 at every position, and so is
  the kill switch. Provenance reads `mixed 158/160` and `classic`, so the two sides are
  known to be different code.
- Flash-Next at 600 tokens: default equals kill switch to the bit. Provenance
  `mixed 95/96` and `classic`.
- Tapped against untapped, 3851 tokens in one forward: logits equal. The lever tapped
  against 96e45e7 tapped: logits equal and all 203 tap summaries equal, the 40
  `hc_carrier` taps among them. A tap summary is statistics plus the last row and not
  the whole tensor. The whole-tensor check is the tiny-model test below.
- `carrier_write_backs_fold_into_the_next_gate_and_leave_the_same_carrier` in
  `src/qwen4exp/stack.rs` is the test that can fail on the wiring. Three tiny fixtures
  (f32, mixed dtypes, the Qwen4 merged layout), 48 tokens with a PLE layer. It asserts
  the fold counter (7 folded and 1 alone for 4 layers, the same tapped and untapped,
  0 and 8 under the forced kill switch), logits bit-equal tapped against untapped and
  fused against two launches, every tap bit-equal between the arms, and each
  `hc_carrier` tap equal to the carrier recomputed on the host from the tapped block
  outputs. A test-only per-thread override of the kill switch lets both arms run in
  one process. Before it, no stack test prefilled more than 15 tokens, which is under
  the 32-row floor.
- The Qwen4 replay gate passed with both controls on the pin before the review round:
  0 hard, 24 steps off the trajectory against the CPU witness's 23, allowance 13.7,
  the same counts as 96e45e7. The coordinator's own run on that tree read the same.
  The Flash-Next replay passed with 0 hard. Neither was rerun on the final pin, whose
  logits are bit-identical to 96e45e7.
- `cargo fmt` clean. Full `cargo test --release`, alone on the GPU: 1683 passed,
  0 failed, 44 ignored.

The first run of the final verification chain was void. A `json!` syntax error in the
dump tool's new provenance line failed the build without stopping the chain, so the
dumps, the gates and the A/B ran on the earlier prototype binary. The implementer found
it, fixed the line and reran everything. The results above are from the rerun and from
the round after it.

## Review

Four reviewers on the first version, read-only: one Opus, one Fable semantic, Codex and
Gemini. None found a wrong result or a stale read. What they changed:

- The deferral, as above.
- The wiring test, as above. The earlier tests called `write_read` directly and would
  have passed with the stack dropping or misordering a write.
- Provenance. Plain writes outside the fold were not counted, so a run that made both
  kinds read `fused`. Every multi-row write-back is counted now.
- A one-token step could launch the prefill fold under `XWEN_HC_SPLIT_MAX_N=0` with the
  decode gate closed, uncounted. The shared row rule requires more than one row, and
  the counter uses the same predicate as the fold.
- `write_read` held the old carrier across the whole bottleneck, 64 MiB at 2048 rows on
  Qwen4-35B-A3B and 80 on Flash-Next, while the up projection allocated. Operands are
  taken by value and released once the write is encoded. This is the 12.02 to 11.80 GB
  above.
- A load-time style check that the fused pipeline can launch, with a fallback, where
  the first version would have failed the forward.
- Under `XWEN_STACK_PROFILE=1` the classic path's write time was booked to the norm
  stages. The write keeps its own bracket on the classic path. On the folded path the
  pair is booked to the reading gate's stage, so `ResidualAttn` and `ResidualFfn`
  record only where the pair is two launches. A stack profile from before this lever
  does not compare row for row with one after it.
- Tests that assumed their row counts fuse failed under `XWEN_HC_SPLIT_MAX_N=512`. The
  kernel test no longer depends on the floor and the routing rule has its own test.
- Misplaced doc comments, the kernel list in `hc.metal`, and a schema date.

One item was declined: skipping the tail fold's carrier store, which nothing on the
default route reads. The `h_nextn` tap reads that carrier, so skipping the store would
bring back a tap-dependent route for one store in 81.

Gemini's findings arrived after the fixes and were all covered by them. The fixed tree
did not get a second review round.

## Every profile row above 1% on 96e45e7

3851 tokens, 1111.6 ms of GPU time, profiled. This is the evidence the prefill ledger
is closed on.

| row | ms | share | verdict |
|---|---|---|---|
| `mm_id_q8_0` routed expert gemms | 263.2 | 24.1% | Tensor kernel already, about 29 TFLOP/s against 37 to 45 isolated. The implementer attributes the gap to ragged per-expert tiles, an inference. No candidate priced. |
| f16 projections (attention, GDN, shared expert) | 198.6 | 18.2% | Tensor gemm, compute-bound. Levers B and C took the folds around it. |
| `delta_scan` | 146.4 | 13.4% | Sequential recurrence, fused already. |
| bf16 split gemm (BF16 hyper-connection planes) | 80.2 | 7.4% | Two-term split. The one-term form would save about 30 ms and is refused on correctness. |
| q8 tensor gemm (Q8_0 hyper-connection planes) | 69.5 | 6.4% | Compute-bound. |
| `flash_attn_tc` | 51.8 | 4.8% | Tensor attention already. |
| `hc_norm_inject` | 51.1 | 4.6% | Bandwidth-bound. This lever folds the write into it. |
| `hc_mix` | 47.7 | 4.3% | Bandwidth-bound. The one candidate left, below. |
| `hc_write` | 40.9 | 3.7% | Bandwidth-bound. Gone as a launch on the folded gates. |
| `moe_combine_rescale` | 21.4 | 2.0% | Bandwidth-bound, fused already. |
| candle `gemm_nn` (router 14 ms, small GDN) | 19.1 | 1.8% | Exact f32 on purpose. The router is where a rounding change flips the top 8. |
| `delta_conv` | 15.0 | 1.4% | Fused already, bandwidth-bound. |
| `moe_silu_mul_l2` | 12.4 | 1.1% | Fused already. |
| `mm_id_map0` | 12.2 | 1.1% | One serial threadgroup, 152 us x 80. At most 1.1% if made parallel. |

## Not taken now

- **`hc_mix` folded into the up gemm's store.** It would save writing `up` and reading
  it back, estimated at up to 35 to 40 ms, about 3.5% at 3851 tokens. It needs an
  epilogue in both the q8 tensor kernel and the split-activation kernel that sums four
  stream rows per output, inside the 32 KB threadgroup limit. It can be exact, with the
  same sigmoid and the same sum order. It is the one prefill candidate left above the
  1.5% stop rule and it is the next lever being built. Entry point `bottleneck_mix` in
  `src/qwen4exp/hc.rs`.
  Later on 2026-12-08 it was built, 354a75e, and reads +1.6% and not 3.5%
  ([record](qwen4-35b-prefill-hc-up-mix.md)).
- **Not materialising `normed` on the BF16 gates.** About 11 ms, 1%. Under the stop
  rule alone, and it complicates the mix. Reopen only together with the item above.
- **`mm_id_map0` in parallel.** At most 1.1%. Reopen if the expert routing map is
  touched for another reason.
- **The one-term bf16 gemm.** About 2.7% here. Refused on correctness evidence, not on
  cost ([record](qwen4-35b-prefill-gemm-and-folds.md), "The noise-floor experiment").
  Reopen on new evidence about `XWEN_HC_BF16_PREFILL=1`, not on its price.
- **Skipping the tail fold's carrier store.** One store in 81. Kept because the
  `h_nextn` tap reads it. Reopen if that tap goes away.
- **The 16k figure.** About +1%, unproven. Reopen in a quiet window, together with the
  absolute re-measure that every lever of this arc is due.
- **A second review round on the fixed tree.** Not run. The fixes are covered by the
  new wiring test and the bitwise dumps.

## Files

`src/ops/hc.metal` and `src/ops/hc.rs` (the two kernels and their launchers),
`src/ops/dispatch.rs` and `src/ops/mod.rs` (the row rule, the switch, the counters),
`src/qwen4exp/hc.rs` (`HcRead::folds_write`, `write_read`), `src/qwen4exp/stack.rs`
(the loop and the wiring test), `src/stack_profile.rs`, `src/bin/logits-dump.rs`,
`src/parity_schema.rs`, `scripts/parity-gate.ts` (strips the switch).
