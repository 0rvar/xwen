# Qwen4-35B-A3B at high context: where the prefill and decode slowdown is

2026-12-12. Research, no code change. Two independent reports were written from the
same question and this record is their reconciliation: one measured on the machine (a
Fable agent, about 27 minutes of model time) and one read the code and the saved
profiles without running anything (Codex, gpt-6.2-astra). Where they disagree the
disagreement is recorded, not averaged.

Every number below carries one of four labels. **Measured** is unprofiled wall time.
**Profiled** is `XWEN_STACK_PROFILE`, which syncs at every mark, so it ranks stages and
does not price them. **Probed** is `XWEN_DUP_STAGE`, the wall delta of a duplicated
stage. **Estimated** is arithmetic, from either report.

## The question

From the quiet re-measure on [88b809b](https://github.com/0rvar/xwen/commit/88b809b)
([perf-state](../perf-state.md)): prefill reads 3853 tok/s at 3851 tokens and 1271 at
130,733, and plain decode 87.9 tok/s at 596 tokens and 76.8 at 130,733. Both measured.
What grows with the cache, and what would shrink it?

The premise the question was asked under was that attention is bounded, each query
attending at most 2048 keys above the indexer's budget, so that only the indexer's
scoring and selection could grow. That premise is wrong, and it is the main finding.

## Protocol of the measurements

Pinned binary of 88b809b, `generate --model qwen4-35b --raw --no-draft --stats`, one
model process at a time behind the arc's GPU lock. `pmset -g` read
` lowpowermode         2` on every row, and high power is not claimed. Free memory was
84 to 88% before each load and swap sat at 7968 to 8000 MB without growing.

The prompts are prefixes of one cached 131,072-token prompt, so every run walks the same
tokens. A 131k run prefills 130,664 tokens. The KV cache logs each doubling of its
capacity, at 8192, 16,384, 32,768 and 65,536 tokens, and the runner stamped those lines,
which is how one run is cut into stretches of cache length.

The machine was shared and the runs were back to back with no idle between them, so
absolutes drift: four consecutive 65k prefills read 38.2, 36.4, 42.6 and 46.6 s
(measured). Every conclusion rests on a comparison inside one run or between adjacent
runs. The raw rows, the stamped stderr of every run and the runner were kept in the
arc's scratch directory and are not committed.

Codex's report used no runs. Its inputs were the quiet table, the saved stage counters
of two short profiles (3851 and 15,864 tokens) from the prefill arcs, and the code.

## What both reports agree on

- **All of the growth is in the ten QSA layers.** Profiled, every other stage together
  (hyper-connection gates, DeltaNet, MoE, PLE, head) costs 628, 643, 629 and 653
  microseconds a token at 15,873, 32,064, 66,474 and 130,664 tokens: flat within 4%
  from 16k to 131k. Codex carried the 16k figure forward as an assumption and did not
  measure it.
- **The 2048 budget bounds which keys a query attends, not the work, on either route.**
  Below 49,152 keys the mask route's kernel tests the whole `[chunk, cache]` selection
  plane once per head before it can skip a key block, and it keeps a block when any of
  the 16 queries of a row group selected it. From 49,152 keys the sparse route gathers
  and attends over the union of what 32 neighbouring queries selected, padded to the
  largest tile's union. Both scale with chunk width times cache length, so per token
  they grow linearly with the cache.
- **The indexer's scoring and mask write grow the same way.** The score is a
  `[4n, B]` f32 product for n queries over B = cache / 4 blocks, then relu, three adds
  and a scale as separate planes, then a select kernel that writes the `[n, cache]` f32
  mask. At 131k the mask alone is 1.07 GB per layer per chunk.
- **KV growth, the chunk width above 16,384 and the readbacks are not it.** Four
  reallocations in a 131k prefill, the largest copying 1.2 GB, with no step in the
  stamps at any of them (measured); Codex prices the copies at 0.03 to 0.04% of the
  slowdown (estimated). Neither report re-measured the chunk width; the round-2
  record's pinned 4096 at 32k, 49k and 65k read -0.9 to +0.3%
  ([record](qwen4-35b-prefill-round2.md)). `generate` does not taper its chunk.

## Where the prefill time goes by cache length

One unprofiled 131k run, 112.6 s, cut at the cache doublings (measured):

| Cache stretch | Seconds | ms/token | tok/s |
| --- | --- | --- | --- |
| 0 to 8,192 (4096-token chunks) | 2.27 | 0.277 | 3610 |
| 8,192 to 16,384 (4096-token chunks) | 2.70 | 0.329 | 3037 |
| 16,384 to 32,768 | 7.59 | 0.463 | 2159 |
| 32,768 to 65,536 | 26.8 | 0.818 | 1222 |
| 65,536 to 130,664 | 73.1 | 1.124 | 890 |

A second run read 2.27, 2.80, 7.97, 27.0 and 66.5 s (106.7 s). At the first stretch's
rate the whole prompt would take 36.2 s, so 70 to 76 s of a 107 to 113 s prefill is the
slowdown, two thirds of the wall at 131k. Against the quiet table the same sum is 68.6 s
of 102.5 at 131k and 20.1 s of 37.0 at 65k.

Stage totals in seconds from five profiled runs (profiled):

| Stage | 561 tokens | 15,873 | 32,064 | 66,474 | 130,664 |
| --- | --- | --- | --- | --- | --- |
| `qsa_select` (the indexer: score, select, mask) | 0.004 | 0.68 | 2.41 | 8.81 | 35.93 |
| `mixer_full_attn` | 0.063 | 1.66 | 4.79 | 20.10 | 62.74 |
| every other stage together, microseconds a token | 1204 | 628 | 643 | 629 | 653 |
| profiled wall | 0.78 | 12.4 | 28.0 | 71.2 | 184.9 |

Differenced between columns, per QSA layer per 2048-token chunk (profiled):
`qsa_select` 22, 38 and 87 ms over 16k to 32k, 32k to 66k and 66k to 131k, and
`mixer_full_attn` 40, 91 and 136 ms, of which about 16 is its short-context base.
`qsa_select` is linear at 0.85 ms per 1000 tokens of cache per layer-chunk.

## Three readings of the attention against indexer split

At 131k the three instruments give three splits of the slowdown.

| Reading | Label | Attention | Indexer |
| --- | --- | --- | --- |
| Stage profile, short-context cost subtracted | profiled | 60% (52.8 s) | 40% (34.6 s) |
| Duplicate-dispatch probe | probed | 92% (+66.9 s of a 70.5 s slowdown) | score +1.6 s; mask write not taken |
| Codex's attribution | estimated | 85%, as a remainder | scoring 6.7%, selection and mask 3.5% |

At 65k the profile reads 65% and 35% (15.1 and 8.2 s), and Codex's attribution 83% for
attention.

Why they disagree:

- **The profile over-charges the indexer.** It serializes every stage. In the real
  forward the indexer chain and the layer's own q/k/v projections do not depend on each
  other, so the chain can overlap them; the profiler charges it in full. The profile
  inflates the flat stages 2.3 times and the two growing ones by about 1.1 to 1.2
  (profiled growth 87 s against 70 to 76 s measured), so its split is close to a price
  with that one caveat, and 40% is an upper bound on the indexer.
- **The probe under-charges the indexer and over-charges attention.** A duplicated
  stage that overlaps idle capacity is free, so the score's +1.6 s is a lower bound,
  not a price. And the attention duplicate adds 7.5 s over the 16k to 32k stretch,
  where the whole stretch's slowdown is 3.4 s, so it over-reads there by a factor of
  two. The mask-write probe, the half of the indexer that moves the most bytes, was
  not run.
- **Codex's shares are a remainder and not a profile.** It extrapolated the score's
  and the selector's GPU times from the 3851 and 15,864-token counters by the mean
  cache length, carried 25.8 microseconds a token forward for everything else, and
  assigned what was left of the measured slowdown to attention. Any stall, clock loss
  or cold allocation that nobody measured lands in that remainder; by its own
  arithmetic 50 microseconds a token of such time would lower the attention share by
  9.5 points at 131k. Its indexer figures also price the kernels' own time and not the
  6 to 7 GB of memory traffic per layer-chunk (estimated) that the profiled 115 ms a
  layer-chunk at 131k points to.

So the bracket is attention 60 to 92% of the prefill slowdown at 131k and the indexer
8 to 40%. In seconds against the quiet table: attention 13 to 18 s of the 20.1 at 65k
and 41 to 63 s of the 68.6 at 131k, the indexer 2 to 7 s and 7 to 27 s. The bracket was
not closed.

## The sparse gate, measured

`XWEN_QSA_SPARSE_MIN_KV` moves the gate between the mask route and the sparse-tile
route; its default is `QSA_SPARSE_MIN_KV_DEFAULT`, 49,152, fitted on Flash-Next when
attention ran on steel. Seconds for one stretch of cache, read off the stamps
(measured):

| Stretch | Mask route | Sparse tiles | Reading |
| --- | --- | --- | --- |
| 16.4k to 32.1k | 7.35, 7.85 | 10.68, 10.77 | tiles cost +41% |
| 32.8k to 47.8k | 12.19, 11.46 | 12.05, 11.89 | level |
| 32.8k to 65.5k, mask everywhere against the default | 22.73, 22.34, 27.21 | 25.27, 24.76, 30.31 | mask 10% faster in each of three adjacent pairs |
| 65.5k to 130.7k, mask everywhere against the default | 64.8 | 66.5, 73.1 | level to 11% faster, runs not adjacent |

Whole prefills: at 65k mask everywhere read 38.3, 36.4 and 42.6 s against the default's
39.8, 38.2 and 46.6, and at 131k 105.2 s against 106.7 and 112.6. The gain over the
32.8k to 65.5k stretch is 6 to 7% of a 65k prefill. Peak footprint was 12 to 13 GB on
the mask route against 16 to 19 GB on the default, 4 to 6 GB lower.

One reading is unexplained. Decode straight after a mask-everywhere prefill was slower
in four of four runs: 76.0, 74.1 and 69.2 tok/s over 8 tokens at 65k against 81 to 83
on the default, and 64.9 over 64 tokens at 131k against 74.8 to 76.9. The decode path
is the same code on both arms. Until that is explained the gate is not moved.

## Decode

The quiet table reads 87.9, 82.8, 80.0 and 76.8 tok/s at 596, 3851, 65k and 131k, which
is 11.38, 12.08, 12.50 and 13.02 ms a token (measured). Two things, and the reports
agree on both.

- **596 to 3851 tokens, 0.70 ms: a step, not growth.** The context crosses the
  indexer's 2048-token budget. By the profile about two thirds is attention going from
  596 keys to the budget plus the row gather, and one third the indexer switching on.
  Attention is flat from 3.2k to 131k (profiled 5705 to 5831 microseconds a token).
- **3851 to 131k, 0.94 ms: the indexer.** Profiled, `qsa_select` grows 1.32 ms a token
  over that range where attention grows 0.13. Per token per QSA layer a 4 x 128 query
  is scored against every block key in f32 (16.8 MB a layer at 131k, 168 MB a token),
  then relu, three adds and a scale as separate launches, then `kernel_qsa_select`
  over all the blocks in one threadgroup. Codex splits the 0.94 ms by extrapolating
  the two kernels' recorded GPU times: 0.75 ms for the selector and 0.19 for the
  score multiply (estimated), a sum of 0.940 against 0.944 observed at 131k and 0.455
  against 0.423 at 65k.

Estimated at the 262,144 cap: about 1.9 ms over the 3851 figure, near 67 tok/s.

## What would shrink it

Four candidates. Two carry a number and are ledger items in
[TODO.md](../../TODO.md) "Prefill performance"; two do not and are below under "Not
taken now".

1. **The sparse gate for this checkpoint** (measured, above): 6 to 7% of a 65k
   prefill, 4 to 6 GB less peak. A per-checkpoint value, Flash-Next keeping its own.
   The constant has four readers beside the route: the chunk taper's ceiling, the
   deep-span drain, serve's configuration and a registry test.
2. **A fused indexer score kernel**: the gemm with relu and the head sum as its
   epilogue, writing `[n, B]` once. Estimated +7 to +35% of prefill tok/s at 131k, the
   range being the indexer's 8 to 40% bracket, and the probe says to expect the low
   end. At decode the same fusion with a wider select is estimated at +5% at 131k and
   +2% at 65k: the streaming floor for the 168 MB is about 0.3 ms a token, so at most
   0.6 of the 0.94 ms comes back. The selection is held bit for bit to the host
   reference and ties are ordinary (relu zeros), so the head sum keeps
   `(h0 + h2) + (h1 + h3)` and the gemm stays f32. A half-staged tensor gemm would
   change scores and so which blocks are kept, which is a model-math change.

## Refuted

- **Thermal or power limiting inside a profiled run.** The flat stages cost the same
  per token at 131k as at 16k (653 against 628 microseconds, profiled). Between
  back-to-back runs it is real. Inside an unprofiled run it was not separated, which
  is under "Not determined".
- **KV growth and copies.** No step at any reallocation (measured).
- **Working-set pressure and page-ins.** Peak footprint 13 to 20 GB beside 35 GB of
  weights, free memory 84 to 88%, swap flat (measured).
- **PLE.** 11.5 to 11.7 microseconds a token at every length (profiled).
- **Syncs between chunks.** The token readback is 0.1 microseconds a token (profiled).
  The sparse route's per-layer count readback is inside the attention figure and was
  not separated; Codex bounds it at 0.6% of the slowdown per millisecond of idle time
  a readback (estimated).
- **"The taper costs nothing measurable at 64k."** Codex found, and a reading of
  0cd7a8b confirms, that the baseline record's comparison was one walk against itself:
  `generate` walked `tokens.chunks(self.model.prefill_chunk())` at that pin and never
  tapered. The correction is appended to
  [that record](qwen4-35b-perf-baseline.md).

## Not determined, and the cheapest experiment for each

- **The indexer's share in situ, 8% or 40%.**
  `XWEN_DUP_STAGE=qsa_score,qsa_mask XWEN_DUP_REPS=3` at 65k against an adjacent base,
  about three minutes. Three copies cannot all hide in idle capacity.
- **Byte tests against arithmetic inside the mask route's attention.** The kernel
  microbench at 2048 rows over 65k keys, once under a real selection and once with the
  plane shrunk to the kept columns. Or `XWEN_QSA_UNION_STATS=1` at 65k, about four
  minutes, which gives the 16-row union and so the FLOPs the kernel must do.
- **The padded tile width S on the sparse route for this checkpoint.** The same
  `XWEN_QSA_UNION_STATS` run.
- **Whether the probe's over-read is the hardware power limiter.** A clock that drops
  under sustained load, as measured on Z-Image, would do it, and would mean part of
  the slowdown is watts and not work. A `powermetrics` trace over one 131k prefill
  from a sudo shell, on the model of `scripts/zimage-power.sh`.
- **The slower decode after a mask-everywhere prefill.** ABBA at 65k with 192 decoded
  tokens, the default against `XWEN_QSA_SPARSE_MIN_KV=100000000`.
- **The gate above 65k.** One adjacent ABBA at 131k, about eight minutes.
- **Codex's 75% for the sparse interval.** It is the remainder's largest part and
  rests on no measurement of S, the gather or the readback. A per-chunk timer over one
  131k walk would replace it.

## Not taken now

- **The selection as a bit plane.** One bit per query per block of four tokens is
  8.4 MB at 131k where the f32 plane is 1.07 GB, one read serves all 16 heads, and it
  removes the indexer's largest write. No gain figure exists: the upper bound is the
  mask route's attention growth, 24 to 76 ms a layer-chunk between 24k and 49k
  (profiled). The sparse route's tile-mask kernel reads the same plane and needs the
  same change, and the visibility set is unchanged. Reopen when the union-stats run or
  the kernel microbench above separates the byte tests from the arithmetic.
- **Decode selection over several threadgroups.** `kernel_qsa_select` runs one
  threadgroup per layer over all the blocks. Its share of the 0.94 ms is arithmetic
  only, 0.75 ms by Codex's extrapolation, with no timing of the kernel at depth.
  Reopen on a teacher-forced decode capture at 4k, 65k and 131k that times the
  selector and the score multiply apart. The Flash-Next ledger item on the
  above-budget dispatches already holds a cooperative select as a candidate.
- **Bucketing sparse tiles by union size, and dropping the count readback.** Both are
  "not taken" in [the sparse prefill record](qsa-sparse-prefill.md) and neither report
  could read S on this checkpoint. Reopen with S.
- **f16 block keys**, which would halve the decode score's bytes. It touches the
  decision that pooled keys stay f32 and changes the selection. Reopen only with a
  replay gate and a per-position dump above 2048.

## Doc statements this corrected

Each was checked against the code and the record it quotes. Records and decisions carry
a dated correction where the statement stands; AGENTS.md, docs/benching.md and
docs/perf-state.md were edited.

- [The prefill attention record](qwen4-35b-prefill-attention.md), "Not taken now": the
  crossover "has probably moved down". On this checkpoint it moved up.
- The same record's "Estimated under 1% at 3851" for the selection plane: right at
  3851, and the wrong place to price a cost that is chunk times cache times heads.
- [The sparse prefill record](qsa-sparse-prefill.md): the indexer's work "reads at or
  below the noise floor". That is the probe, whose zero is a lower bound.
- docs/benching.md: "the prefill stage profiler reads 2.2x high". One deflator does
  not fit a long prompt.
- AGENTS.md had no sentence saying attention is bounded by the budget, but nothing
  there said otherwise and the question was asked on that reading. The Qwen4 section
  now states it.
- [The perf baseline record](qwen4-35b-perf-baseline.md) and
  [decisions/qwen4.md](../decisions/qwen4.md): the taper comparison, above.

Two stale code comments were found and left to the code owner: `DupStage::Sdpa` in
`src/ops/mod.rs` and the header of `src/qwen4exp/indexer.rs`.
