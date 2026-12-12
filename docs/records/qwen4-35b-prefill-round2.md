# Qwen4-35B-A3B: prefill round 2, a wider chunk and the z projection behind the scan

2026-12-11 and 12. Four commits:
[5a921d9](https://github.com/0rvar/xwen/commit/5a921d9) issues the DeltaNet z projection
after the scan, [ff87aa3](https://github.com/0rvar/xwen/commit/ff87aa3) prefills
Qwen4-35B-A3B in 4096-token chunks below 16,384 tokens, and
[c41418d](https://github.com/0rvar/xwen/commit/c41418d) and
[d714f7c](https://github.com/0rvar/xwen/commit/d714f7c) are the review fixes. The
[previous record](qwen4-35b-prefill-hc-up-mix.md) closed the prefill ledger for this
checkpoint. An outside estimate reopened it: about a third of prefill GPU time sat
outside the matmuls, and the matmul rows ran well under the 45 TFLOP/s the tensor gemm
reaches in isolation. This round measured that claim, shipped the two levers it found,
and priced the rest.

Together the two levers are +9.5% of prefill at 3851 tokens (three valid quads, +9.0 to
+10.0%) and +8.7% at 15,864 (one valid quad). No absolute tok/s was recorded.

## Protocol

Every figure is relative. The machine was shared with another agent's sessions
throughout, behind one GPU lock, and `pmset -g` read ` lowpowermode         2` in every
round. High power is not claimed.

- Pinned binaries, built in detached worktrees under `/tmp` and copied out, so a build
  elsewhere cannot swap the binary under a run.
- One binary per comparison. Each lever is switched off by its own switch
  (`XWEN_PREFILL_CHUNK=2048`, `XWEN_GDN_Z_FIRST_CLASSIC=1`), so the two arms differ in
  that one thing.
- Interleaved ABBA quads: old, new, new, old, each run a fresh process with one
  throwaway warm-up prefill (`XWEN_BENCH=1`).
- A quad is **valid** when the two old runs agree within 1.5% and the two new runs agree
  within 1.5%. Invalid quads are reported as such and carry no figure.
- Peak footprint is `/usr/bin/time -l`'s peak memory footprint, which leaves out the
  mapped weights.
- Profiles come from a per-kernel GPU-time profiler patch that is not in the tree. They
  are single runs, and the profiler serializes dispatches, so a row ranks and does not
  price an overlap.

## The estimate, measured

Profile of the head before this round (1d9a0a8), 3851 tokens at the 2048 chunk, GPU
1149.6 ms over 3004 dispatches. FLOPs are 2 x in x out per token per projection, and the
gap is against 45 TFLOP/s.

| row | ms | share | TFLOP/s | gap, ms |
|---|---|---|---|---|
| routed experts, gate/up/down (`mm_id` t64) | 279.2 | 24.3% | 27.8 | 106.9 |
| f16 projections (GDN qkv/z/out, attention q/k/v/o) | 217.2 | 18.9% | 45.4 | none |
| DeltaNet scan | 161.9 | 14.1% | 2.6 | not FLOP-bound |
| `hc_write_norm_inject` | 69.6 | 6.1% | | |
| attention (upper-bound FLOPs) | 58.7 | 5.1% | 31.1 | 18.1 |
| dense Q8_0 (shared expert, Q8_0 hc down) | 57.2 | 5.0% | 28.2 | 21.3 |
| BF16 hc down, split gemm | 56.4 | 4.9% | 11.7 | 41.7 |
| `hc_up_mix_bf16` | 48.6 | 4.2% | 13.6 | 33.9 |
| `hc_up_mix_q8_0` | 28.7 | 2.5% | 22.5 | 14.3 |

Matmul rows were 64.9% of GPU time at 30.9 TFLOP/s, with a 234 ms gap to 45 (20.4%).
Rows outside the matmuls were 35.1%. So the estimate held in outline. It was wrong in
one place: the f16 projections were already at 45. The gap sat in the routed experts and
the small hyper-connection gemms, and the scan is bound by its step-to-step dependency
(1.36 microseconds a timestep, 2.7 TFLOP/s alone and 4.8 with four at once).

## The wide chunk

`Model::wide_prefill_chunk` gives Qwen4-35B-A3B a chunk of 4096 tokens for as long as
the cache holds at most 16,384 tokens once the forward has landed. Past that, and on
every other checkpoint, the architecture's widths stand.

The 2026-08-30 finding that 4096 loses was measured on Flash-Next under candle's steel
attention, whose mask and score tile grow with the chunk squared. This checkpoint's own
reading of 2026-12-07 (4096 at 2439 to 2617 tok/s against 2048 at 2776) was under the
same kernel. Since 03325f1 prefill attention on `qwen4exp` is the tensor kernel, which
has neither.

Figures on the final binary (2b70598 plus both levers), old arm `XWEN_PREFILL_CHUNK=2048`:

| prompt | gain | quads | peak footprint, old to new |
|---|---|---|---|
| 3851 tokens | +7.6% | 6 valid, +6.8 to +8.8 | 11.9 to 14.1 GB |
| 15,864 tokens | +7.4% | 2 valid, both +7.4; one invalid at +9.5 | 11.4 to 13.5 GB |
| 596 tokens | same single forward | | 11.7 GB both |

**The bound is measured.** A lab binary took a "wide below N" switch, so each stretch of
cache was priced on its own with the same prompt on both arms. Valid quads only:

| prompt | comparison | reading |
|---|---|---|
| 16,415 | 2048 everywhere against wide below 8192 | +2.8%, +4.6% |
| 16,415 | wide below 8192 against wide below 16,384 | +3.1%, +5.0% |
| 16,415 | 2048 everywhere against wide below 16,384 | +6.6%, +6.8% |
| 31,967 | wide below 16,384 against wide below 32,768 | -0.49%, +0.13%, -0.91% |
| 31,967 | wide below 16,384 against wide below 24,576 | -0.43% |
| about 49k | default against 4096 pinned | -0.1% |

Each 8k stretch below 16,384 is worth 3 to 5% of a 16k prefill, and nothing above it
gains. Memory does not set the bound: with 4096 pinned at 32k and 49k the peak was 12.2
to 14.8 GB against 11.3 to 12.0.

**Mechanism: not established.** Three things move with the wider chunk in the profiles.
The routed-expert tiles are fuller (0.79 of their rows used against 0.65, below), the
small gemms launch with more threadgroups, and dispatches drop from 3004 to 1615. Which
of them carries the gain was not separated.

**Bit identity is for the partitions dumped.** Every-position logits
(`logits-dump --all-positions`, md5 of the whole f32 dump) are equal between the new walk
and the 2048 walk at 3851 tokens (924616a7323852529e077fe421f467e4) and at 16,415
(eb0ba9fc8123b1eb374142b77825b3a1). Both of those 2048 walks end in a multi-row chunk. A
2049-token prompt used to split 2048 then 1 and is one forward now, so its last token
moves from the one-row kernels to the batched ones: rows 0 to 2047 are equal to the bit
and row 2048 differs by 0.0079 of a logit at most, with the same argmax. A tiny-model
test holds multi-row chunking exact (`a_prefill_split_into_wide_chunks_matches_one_chunk`).

**The first decoded token is about 1.5 ms slower after a wide chunk, once.** Mean decode
time over six runs an arm at 3851 tokens: 5.0 ms against 3.7 for one token, 193.4 against
191.9 for 16 and 779.5 against 778.8 for 64. At 15,864 tokens, 218.9 against 216.3 ms for
16. The cost does not grow with the step count and its cause was not found. Against it
the wide chunk saves about 75 ms of prefill at 3851 and about 400 ms at 16k. At 596
tokens the forward is the same and decode reads 722.5 against 721.9 ms for 64 tokens.

**Where the width comes from.** The load resolves one identity for a file and the width
follows it: `Identity::wide_prefill_chunk` grants it to an official Qwen4-35B-A3B, by the
file's name or by the caller's selection, and `XwenModel::load_identified` carries it to
the walks and to the admission. A file that is only assumed to be this checkpoint, by its
declared vocabulary, keeps 2048, because the width is fitted to the registry file's
memory and such a file can be any size. `XWEN_PREFILL_CHUNK` and `--prefill-chunk` pin
one width at every position on every walk.

**Consumers.** The one-shot loops in `generate` and `logits-dump` ask
`XwenModel::oneshot_chunks`. Serve prefill, snapshot resume, batch and the MTP head's
sync ask per position through `prefill_span_chunks` and picked the width up unedited. A
resume at position p goes wide only while p plus 4096 is at most 16,384, and a span never
widens. The serve, batch and resume paths were checked by reading the call chain and by
unit tests over the walk, not by running a server.

## The z projection behind the scan

A gated-DeltaNet forward issues three projections, a conv, the scan, a gated norm and the
output projection. The z projection reads only the block's input, so it can be issued on
either side of the scan with the same result. A forward of more than 16 rows now issues
it after the scan (`ops::gdn_z_first`); decode and every verify span keep the old order.
`XWEN_GDN_Z_FIRST_CLASSIC=1` restores the old order at every width.

Prefill at 3851 tokens, classic against default, on each cached GDN checkpoint:

| checkpoint | valid quads | invalid quads | reading |
|---|---|---|---|
| Qwen4-35B-A3B | +4.9, +3.1, +2.6 | +3.8, +2.2, +2.7 | +3.5% |
| the 35B-A3B graph (a cached uncensored finetune) | +2.7, +3.0, -0.1 | +2.0, -3.4, +1.3, +3.2 | +1.9% |
| Qwen3.8-27B, chunk 512 | -1.6, +0.6 | eight, -0.8 to +2.3 | level |
| Flash-Next | none | +0.8, +2.5, +1.0, +4.2 | positive, no figure |

On Qwen4-35B-A3B at 15,864 tokens it is +0.9% (two valid quads, +0.8 and +1.0). It loses
on none of the four, so it is on for all of them. The official 3.6 files were not cached
and were not measured.

**Mechanism: not established.** The reason to try the order was that the scan leaves GPU
capacity idle (a duplicated scan costs 52 ms where one costs 162 profiled), so a gemm
queued behind it could overlap it. An isolated pair agrees: scan 2.80 ms, z gemm 0.85,
z first 3.44 together, scan first 2.97. But the saving in the real forward is about 10
microseconds a row at 3851 tokens and about 3 at 15,864, and an overlap alone predicts
the same saving per row at both.

**The 16-row gate.** As first shipped the reorder applied to every forward of more than
one row, which included MTP and DFlash verify spans, where it was never measured. c41418d
limits it to more than 16 rows, the widest verify span being a DFlash block of 15 drafts
and one committed token. Drafted decode is as it was before 5a921d9.

**Bit identity.** Both orders run the same kernels on the same inputs. Every-position
logits are equal on Qwen4-35B-A3B at 3851 tokens and on Qwen3.8-27B at 3851
(952be5c032b4e333e352bdf22768e3cf). A block test holds output, conv window and delta
state equal to the bit at 2 to 200 rows and under an armed rollback trail, and a second
test counts which order a forward ran.

## Both together, and the profile after

| prompt | wide chunk | z reorder | both |
|---|---|---|---|
| 3851 tokens | +7.6% | +3.5% | +9.5% (3 valid, +9.0 to +10.0) |
| 15,864 tokens | +7.4% | +0.9% | +8.7% (1 valid; two invalid at +3.9, +5.9) |
| 596 tokens | | | +1.8% (3 valid, +1.6 to +2.2) |

They add at 3851 to within a point and a half. Decode over 64 tokens at 596 is equal
between arms.

Profile with both in, 3851 tokens, GPU 984.3 ms over 1615 dispatches, against 1070.4 ms
with both switched off on the same build. The profiler shows the chunk and cannot show
the reorder.

| row | ms | share | TFLOP/s | gap, ms |
|---|---|---|---|---|
| routed experts | 217.3 | 22.1% | 35.7 | 45 |
| f16 projections | 193.9 | 19.7% | 50.8 | none |
| DeltaNet scan | 143.3 | 14.6% | | |
| `hc_write_norm_inject` | 64.7 | 6.6% | | |
| attention | 53.3 | 5.4% | 45.6 | none |
| `hc_up_mix_bf16` | 40.7 | 4.1% | 16.3 | 26 |
| dense Q8_0 | 39.9 | 4.1% | 40.5 | 4 |
| BF16 split gemm | 36.7 | 3.7% | 18.0 | 22 |
| `hc_up_mix_q8_0` | 25.3 | 2.6% | 25.6 | 11 |

Matmul rows are 61.7% at 38.9 TFLOP/s with an 82 ms gap to 45 (8.3%). Rows outside the
matmuls are 377 ms, 38.3%, and did not move. At 15,864 tokens (GPU 5284 ms) routed
experts are 19.6% at 30.9 TFLOP/s, f16 projections 16.9% at 45.4, attention 16.9% and
the scan 13.0%.

## Routed-expert padding

The routed gemm multiplies a full 64-row tile per expert whatever the row count, and
real routing is ragged. From the ids of all 40 layers of a real 3851-token run: 63 of
256 experts get no row in a 2048 chunk, one gets up to 1784, and the eight busiest take
36.5% of rows.

| tiling | rows used, chunk 2048 | rows used, one 3851 chunk |
|---|---|---|
| 32 rows | 0.804 | 0.890 |
| 64 rows (shipped) | 0.651 | 0.789 |
| 128 rows | 0.459 | 0.632 |
| 64 rows plus a 32- or 16-row tail | 0.877 | 0.929 |

At chunk 2048 the kernel computes 1.54 times the FLOPs it needs. Divided by fill it runs
33 to 35 TFLOP/s on the FLOPs it computes, where the dense Q8_0 form runs 37 to 41 on the
same work. So most of its gap to dense was padding, and the wide chunk took back the part
between 0.651 and 0.789. What is left on this row after the wide chunk is the 45 ms above
(4.6% of the forward, one profiled run).

## Priced and not built

Each of these was measured negative or under the 1.5% stop rule.

- **128-row routed tiles.** Negative: 0.46 of a tile used at chunk 2048 and 0.63 at one
  chunk.
- **K step 64 or 128 in the dense Q8_0 gemm.** Negative: 5 to 13% slower than 32.
- **Barrier-free scan.** A prototype with q and k normalized per block of 8 tokens ran
  2.08 ms alone against 2.80, at rel L2 1.4e-7 from shipped. Beside the z gemm it took
  3.31 ms against 2.97, and four at once were slower than shipped. It spends the idle
  capacity the reorder already uses.
- **Routed tail tiles on the 32-row kernel.** Emulated with the shipped kernels on real
  routing at the new chunk, full 64-row groups in one launch and remainders in a 32-row
  launch: gate 2 to 3% slower and down 4 to 8% slower than the single 64-row launch,
  about -1% of prefill. A control with the unsplit counts matched real ids within 2%.
- **Hyper-connection glue epilogues.** Divide and SiLU in the down gemm's epilogue is
  0.1% of the forward, the inject reduction 0.5%, and not writing the normed copy 1.4% at
  most before paying for the inverse RMS elsewhere.
- **Sparse-tile attention at 16k** (`XWEN_QSA_SPARSE_MIN_KV=2048`): -25.7% and -24.4%,
  two quads with anchors 1 to 3% apart.
- **Chunk 8192 and 16,384.** At 16,415 tokens they read +7.6% and +6.8% (one valid quad
  each), no more than 4096, for 5 to 17 GB more. At 65,509 tokens a pinned 4096 read
  +0.3% on an invalid quad for 9 GB more.

## What the reviews changed

The two lever commits were reviewed after they landed. These findings changed code.

- **Commit order.** With z issued after the scan, the cache or the verify trail was
  committed before the z projection ran, so a failed projection left the layer advanced.
  The commit now follows the projection in both orders. A test injects the failure and
  holds the cache at its entry position and state.
- **One identity.** The width was decided by a second identification inside the config,
  which ignored the path and the batch selection and gave 4096 to any file declaring the
  Qwen4 vocabulary. It now comes from the load's one identity, as above.
- **Admission.** The scratch admitted for this checkpoint was the 8 GiB floor against a
  measured peak of 14.1 GB at 3851 tokens and 14.2 GB at 31,967, and it was under the
  measurement before the wide chunk too (11.9 GB). It is 15 GiB, fitted to four measured
  peaks, and a test holds it 5% above each. No other checkpoint's estimate moves.
- **Bit-identity wording**, narrowed to the partitions dumped, with the 2049-token case
  above.
- **`logits-dump`** reads logits back in 2048-row slices, so the dump still covers the
  wide chunk; its peak at 3851 tokens is 23.1 GB where the first version read 24.9 and
  the 2048 walk 18.3. Its sidecar key `prefill_chunk` is the configured width, the one a
  prefill from position 0 starts with, whatever the prompt's length.

## Flash-Next at 4096: measured, not shipped

Flash-Next runs the same graph and the same attention kernel. Default against
`XWEN_PREFILL_CHUNK=4096` at 3851 tokens, `--max-ctx 8192`, one lock hold:

| quad | gain | old runs apart | new runs apart | valid |
|---|---|---|---|---|
| 1 | +8.9% | 1.96% | 0.11% | no |
| 2 | +10.7% | 2.58% | 0.97% | no |
| 3 | +7.2% | 0.32% | 4.94% | no |

All six wide runs beat all six default runs. Peak footprint went from 20.2 to 25.25 GB.
By arithmetic, 82.53 GB of trunk plus 25.25 GB leaves 7.6 GB of the 107.5 GiB working
set, where the default leaves 12.7. Swap in use grew from 5664 MB to 8160 MB across the
three quads, with free memory at 84 to 86% and no failure, and the run stopped there.
The 16k reading was not taken. A pinned 4096 at the default 131,072 window is refused by
admission, a pinned width being priced at every position; a checkpoint-level wide chunk
would be priced at its bound. This is a ledger item in [TODO.md](../../TODO.md).

## What was not verified

- No absolute figure. Every number is a paired delta under load.
- The replay gate passed on 2b70598 plus both levers (254, 249 and 241 of 256 with no
  hard step, 24 steps off the trajectory against the CPU witness's 23, allowance 13.7).
  It was not re-run on c41418d or d714f7c. It prefills each fixture in one forward, so
  it never exercises a chunk walk; the every-position dumps are what cover the wide
  chunk.
- The parity gate of the 3.6 files was not run on the z reorder, those files not being
  cached. Qwen3.8-27B is held by dump.
- `cargo test --release` passed on each commit's tree without `XWEN_REQUIRE_HF_CACHE=1`.
- Profiles are single runs. The 16k figure for both levers together has one valid quad.
- The cause of the first-step cost after a wide chunk.

## Not taken now

- **Routed activations read from the device, and a direct store.** At most 2.5 to 3.5% by
  the 33 to 35 against 37 to 41 TFLOP/s reading, bounded and not bitwise, and it has to
  keep the half-range guard on the down projection's input. One lead: a bench that gave
  each token eight slots on one expert, so every tile read the same few activation rows,
  ran the same kernel 2.5 times faster. Reopen when a routed-gemm arc is planned, and
  measure that sensitivity first.
- **A tail path inside one launch** for the routed gemm. Not priced; the 32-row kernel in
  a second launch is the negative above. Reopen with a kernel that takes mixed tile
  heights in one launch.
- **Gate and up as one gemm.** Unpriced, blocked on the per-row L2 rescale, which needs
  each row's norm over all 512 outputs.
- **Keying the z reorder on the chunk width.** The dense 27B reads level, so the reorder
  buys it nothing. Reopen if a dense checkpoint ever reads slower with it.
- **Unifying the one-shot walks.** Past 49,152 tokens the plain one-shot loops keep a
  fixed 2048 where the MTP one-shot loop and the load admission taper. It predates this
  round and belongs to the drafting work.
