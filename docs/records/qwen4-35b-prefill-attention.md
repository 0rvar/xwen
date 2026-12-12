# Qwen4-35B-A3B: prefill attention on a Metal-4 tensor kernel

The third lever of the perf arc and the first on prefill, 2026-12-08, shipped as
[03325f1](https://github.com/0rvar/xwen/commit/03325f1). It took the largest prefill row
that was not already on the tensor gemm, full attention on candle's steel kernel, ranked
from [qwen4-35b-perf-baseline.md](qwen4-35b-perf-baseline.md). Decisions are in
[decisions/kernel-policy.md](../decisions/kernel-policy.md) and
[decisions/qwen4.md](../decisions/qwen4.md), current figures in
[perf-state.md](../perf-state.md).

`pmset -g` read ` lowpowermode         2` on every row below. **Every figure here is
relative.** Other sessions were running tests on the machine, so the arc measured paired
differences and recorded no new absolute tok/s. The absolutes are due one re-measure on
a quiet machine.

## What shipped

- `src/ops/flash_tc.metal` and `src/ops/flash_tc.rs`: causal and masked flash attention
  at head_dim 256 on the Metal-4 cooperative-tensor ops, the sibling of
  `flash_t.metal`. A multi-row prefill chunk on a `qwen4exp` checkpoint (Qwen4-35B-A3B
  and Flash-Next) takes it on three routes: plain causal, the indexer's selection, and
  the sparse tiles. Decode is untouched.
- Prefill on Qwen4-35B-A3B is +10.0% at 3851 tokens, +21.2% at 16,415 and +33.1% at
  65,509 against 2d8529a.
- On inputs captured from a real 3851-token prefill the kernel is 7e-5 to 9e-5 from an
  f64 host reference in relative L2, where steel is 2.6e-4 to 3.0e-4.
- The replay gate passes with no hard step against either control arm: 25 against the
  witness's 23, allowance 13.9.
- The per-position dump at 3851 tokens reads one hard position, 2400. Steel reads the
  same position hard, and the oracle disagrees with itself there when its tensor
  kernels are off. It ships as the default on that evidence.
- `XWEN_ATTN_TENSOR_CLASSIC=1` is the steel path, bit-identical to 2d8529a at every
  position of the 3851-token dump.
- The 3.6 and 3.8 graphs share the attention block and stay on steel. Their parity gate
  was not run, the 3.6 files not being cached.

## The kernel

Both products of every key block, Q K^T and P V, go through
`mpp::tensor_ops::matmul2d` at simdgroup scope. Q is staged once as half. K and V are
read from the cache as f16. Scores, the softmax statistics and the output are f32. The
softmax weights are rounded to half before they are summed into the denominator and
before they are multiplied by V, which is what llama.cpp's tensor kernel
(`fa_tensor.metal`) does.

- **Causality is arithmetic.** Row `i` of a chunk sees `k_vis0 + i` keys, with `k_vis0`
  taken from the cache length. A row group stops at the last key block any of its rows
  sees. Nothing builds a causal mask for the kernel.
- **The indexer's selection is read in place**, from the raw `[seq, K]` plane, by sign
  byte. A key block that no row of a 16-row group sees is skipped before either
  product. The contract is "a set sign bit hides, nothing is added": -0.0 hides, and a
  finite bias is a hard mask and not an additive one. Every mask producer in the tree
  writes +0.0 and -inf only.
- **The sparse tiles run on the same kernel**, as batches of tiles of `t` rows (a
  multiple of 16) over their own gathered K, V and mask plane, with the queries read in
  place.
- **Head width 256** is two 16 x 128 output tensors per row group.
- **A row that sees no key is written as zero**, through an integer mask and not a
  float select, which this fast-math library can fold.
- None of the three routes builds the per-head f16 mask that steel needed. Peak
  footprint beyond the mapped weights fell from 12.00 to 11.08 GB at 16k tokens on the
  first version, by the same measurement on both arms.

Wiring: `AttnBlock::tensor_prefill`, set at load for `Arch::Qwen4Exp` at head_dim 256
(`wants_tensor_prefill`) unless `XWEN_ATTN_TENSOR_CLASSIC` or `XWEN_SDPA_F32` is set.
The dense route opens only under a mask marked plain causal (`PrefillMask::causal`, set
by the three constructors that build one) and under a selection the caller's mask is
replaced on every route, as before. A mask built by hand (`PrefillMask::from_raw`), or
a multi-row call with no mask, stays on steel. The route decision, `cache.len() ==
pos`, the causal mask's shape against this call, the selection's shape and dtype and
its packing all happen before `cache.append`, so a refused call leaves the cache where
it was.

Provenance: `logits-dump` reports `attn_prefill` from call counters, `tensor`, `steel`,
`mixed` or `none`. `XWEN_ATTN_F32` widens the projection weights and does not close the
route, so a dump under it still reads `tensor`.

## Protocol

Pinned binaries in detached worktrees: `/tmp/xwen-pin-2d8529a` for the base and
`/tmp/xwen-pin-prefill` for the candidate, the latter rebuilt from the final diff and
checked equal to the tree. Quads are ABBA, and a quad is valid when the two base
readings sit within 1.5% of each other. The figure is the mean of the per-quad deltas.

## Paired A/B, final kernel against 2d8529a

Prefill tok/s, chunk 2048.

| Tokens | Route | Valid quads | Mean | sd | Range over all quads |
| --- | --- | --- | --- | --- | --- |
| 3851 | causal and selection | 5 of 6 | **+10.0%** | 0.75 | +8.7 to +10.5 |
| 16,415 | selection | 8 of 13 | **+21.2%** | 0.9 | +17.4 to +28.3 |
| 65,509 | sparse tiles | 3 of 3 | **+33.1%** | 0.6 | +32.7 to +33.8 |

At 16k the first five quads had base readings 2.5 to 5% apart, the machine having sped
up by 15% over that stretch, and are out. Of the eight kept, four also have the
candidate pair within 1.5% of itself, and their mean is the same +21.2%.

Flash-Next was not re-measured on the final kernel. The first version, with unrounded
weights, read +10.0% at 3851 tokens on two valid quads of five. The first version's
Qwen4 figures were +9.9%, +18.9% and +32.2% in another session, so the rounding costs
nothing measurable end to end.

Kernel microbench in one session, 16 heads over 2, ms per call:

| Shape | steel | shipped | unrounded |
| --- | --- | --- | --- |
| causal, 2048 rows over 2048 keys | 6.59 | 1.64 | 1.52 |
| selection, 1803 rows over 3851 keys | 11.29 | 4.34 | 4.27 |
| causal, 1803 rows over 3851 keys | 11.27 | 4.15 | 4.16 |

The kernel runs at 21 to 25 TFLOP/s where its head-128 sibling does 45. The cause was
not found (see "Not taken now").

## The precision question

The first version of the kernel passed the replay gate and read a higher mean KL
against the Metal oracle than steel did. The implementer explained it as shared
rounding: the oracle and steel both accumulate in f16, and a more exact kernel loses
what they share. **That explanation was wrong**, and four reviewers said so from the
sources:

- candle's steel attention accumulates in f32 (`AccumType = float`) and only stores its
  output as half.
- The oracle at the Qwen4 pin does not accumulate in f16 either, and it ran its own
  tensor-op kernel: its log says `has tensor = true`, K and V are f16, and 512-row
  batches at head width 256 pass `ggml_metal_op_flash_attn_ext_use_tensor`.
- So the oracle shares its precision with the candidate and not with steel, and shared
  rounding would predict the candidate reading closer. It read farther.

The oracle's kernel was stricter than the first version in two places: it rounds P to
half explicitly and sums the same rounded values for the denominator, and it sets
`relaxed_precision` false on both products. Three experiments followed.

**E2, the real regime.** q, k, v and the selection were captured from the 3851-token
run at layers 3 and 39, both chunks: 2048 causal rows over 2048 keys, and 1803 rows over
3851 keys under the indexer's selection with 2048 visible keys a row. Relative L2
against an f64 host reference on every 16th row, all 16 heads:

| Capture | steel | unrounded P | P rounded to half (shipped) |
| --- | --- | --- | --- |
| layer 3, chunk 0 | 2.85e-4 | 2.51e-4 | **8.8e-5** |
| layer 39, chunk 0 | 2.59e-4 | 2.12e-4 | **7.2e-5** |
| layer 3, chunk 1 | 2.96e-4 | 2.72e-4 | **8.9e-5** |
| layer 39, chunk 1 | 2.68e-4 | 2.44e-4 | **7.2e-5** |

The shipped kernel is 3.2 to 3.7 times closer to exact than steel. The first version
was 8 to 18% closer. The earlier accuracy survey ran 512 uniform keys and never entered
this regime, a head of 2,000 to 3,851 keys with a long tail of small weights. The
capture hook is not in the tree; the figures are of 2026-12-08 on the tree that became
03325f1.

**Non-relaxed precision.** On Q K^T it changes nothing, the same four figures to four
digits. On P V it cannot be had in this kernel's form: with a cooperative left input and
`relaxed_precision` false the product returns garbage on this SDK, relative L2 of 1.1 to
20 on the captures and a mean KL of 1.07 with 536 hard positions on the dump. The oracle
gets a non-relaxed P V by passing P through threadgroup memory, which is another kernel
shape. The shipped kernel hands the rounded P to the product as an f32 operand under
relaxed precision, so the agreement of numerator and denominator is measured and not
guaranteed.

**E1, per position at 3851 tokens against the Metal oracle.** Mean KL and hard positions
below and above the indexer's 2048-token budget:

| Arm | agree below | KL below | hard | agree above | KL above | hard |
| --- | --- | --- | --- | --- | --- | --- |
| 2d8529a default (steel) | 1980 | 0.00603 | 0 | 1743 | 0.00702 | 1 (2400) |
| unrounded P, first version | 1974 | 0.00905 | 0 | 1725 | 0.00801 | 0 |
| **P rounded to half, shipped** | 1985 | **0.00601** | 0 | 1734 | **0.00812** | 1 (2400) |
| shipped, tiles forced | 1985 | 0.00601 | 0 | 1734 | 0.00786 | 1 (2400) |
| strict P V | 1307 | 1.066 | 536 | 1140 | 0.738 | 391 |
| 2d8529a, `XWEN_ATTN_F32=1` | 1971 | 0.00808 | 0 | 1729 | 0.00893 | 2 |

**E3, the oracle against itself.** One run of `llama-logits-all` with
`GGML_METAL_TENSOR_DISABLE=1`, cached apart from the replay cache. The switch turns off
the oracle's tensor gemm as well as its tensor attention, so it prices the oracle on its
other kernel set and not an attention swap alone:

| Pair | KL below | hard | KL above | hard |
| --- | --- | --- | --- | --- |
| oracle default against oracle tensor-off | 0.00741 | 3 | 0.00966 | 3 (2126, 2386, 2400) |
| oracle tensor-off against steel | 0.00801 | 1 | 0.00900 | 1 |
| oracle tensor-off against shipped | 0.00834 | 2 | 0.00947 | 0 |
| steel against shipped | 0.00431 | 0 | 0.00586 | 1 |

**What it says.** The oracle's two kernel sets are 0.0074 and 0.0097 apart from each
other with six hard positions. Every xwen arm, steel included, sits 0.006 to 0.009 from
the default oracle and 0.008 to 0.0095 from the tensor-off one, inside the oracle's
distance from itself. Three kernels with errors of 8e-5, 2.5e-4 and 2.8e-4 read (0.0060,
0.0081), (0.0090, 0.0080) and (0.0060, 0.0070). So mean KL at this scale does not rank
kernels by accuracy on this checkpoint. It is the amplification of last-place rounding
the replay gate was designed around. Two orderings of the same kernel, the selection
route against forced tiles, already differ by a mean KL of 0.003 above 2048.

**The one hard position.** The shipped kernel reads position 2400 hard at 1.83. Steel
reads the same position hard at 1.54. It is one of the three positions above 2048 where
the oracle disagrees with itself when its tensor path is off, and against that oracle
the shipped kernel has no hard position above 2048. The unrounded kernel reads zero hard
positions and is the less accurate kernel. The shipped default was chosen on accuracy
(decisions.md "The tensor prefill attention ships as the default with one hard dump
position").

## Parity

- **Qwen4 replay gate**, `--control XWEN_ATTN_F32=1`: PASS, no hard step. code-short
  254 of 256 with 2 excused, text-mixed 248 with 8, long-mixed 241 with 15. Off the
  trajectory on 25 steps against the witness's 23, allowance 13.9. 2d8529a read 27
  against 23.
- **Qwen4 replay gate**, `--control XWEN_ATTN_TENSOR_CLASSIC=1`: PASS, the same counts.
  `XWEN_ATTN_F32` does not close the new route, so the first control arm runs the same
  prefill attention as the candidate. This one is the steel arm. The coordinator re-ran
  it on the final tree with the same result.
- **What the gate grades.** Its graded steps are one-row decodes, which this change
  does not touch. The kernel is graded through the prefilled cache alone, and the
  sparse-tile route not at all, the fixtures being short. The per-position dump at 3851
  tokens is the direct grade, with tiles forced as a second arm.
- **Flash-Next replay**, `--control XWEN_HC_GATE_CLASSIC=1`: PASS, no hard step, 62, 63
  and 60 of 64 with 7 excused. The 2d8529a pin read 62, 64 and 59 with 7. There is no
  per-position dump for Flash-Next.
- **Kill switch.** `XWEN_ATTN_TENSOR_CLASSIC=1` is bit-identical to 2d8529a at every
  position of the 3851-token dump.
- **Chunk invariance.** `XWEN_PREFILL_CHUNK=512` is bit-identical to the default 2048
  at every position of the 3851-token dump, as it was on steel.
- **Tests.** `cargo fmt --check` clean. Full `cargo test --release` alone on the GPU:
  lib 1668 passed, 0 failed, 44 ignored. Not run with `XWEN_REQUIRE_HF_CACHE=1`, so
  tests that need the uncached 3.6 files skipped themselves.

## Tried and removed

- The output as one 16 x 256 destination tensor: slower, 2.0 ms against 1.5 at 2048
  rows over 2048 keys.
- Q K^T as two half-width products: no measurable gain.
- Key block 64: faster unmasked and slower under a selection. It stays instantiated for
  pricing and the shipped width is 32.
- Strict Q K^T: no measurable change in accuracy. Strict P V: broken in this form.

## Review

Two rounds. The first was five reviewers on the first version: two Opus, one Fable
semantic, Codex and Gemini. None found a wrong result on a shipped path. What they did
find:

- **The precision explanation was false**, in four places in the code comments as well
  as in the report. Fixed by the experiments above and by rewording.
- **The tensor route dropped the caller's mask** and took causality from the cache
  length. Correct for every caller in the tree and silently wrong for a non-causal
  multi-row mask, which MTP verify rows will bring. Fixed with the `causal` marker.
- **A strided selection was rejected after `cache.append`**, so a retry appended the
  chunk twice. Fixed by packing first.
- **A partial last key block** was thought to read past the cache at exact capacity.
  It does not: `matmul2d` bounds its reads at the tensor extents, built at the key
  count. Tested with NaN rows past the length.
- **A fully masked row computed 0 x (1/0).** Now zero.
- **Vacuous tests.** The sparse integration test's scores were all zero after the ReLU,
  so every query selected the same blocks; route counters were process-wide; the
  whole-group block skip never ran outside an ignored bench; the accuracy claim was
  printed and not asserted. All fixed.
- **Experiment hooks in the tree** while Gemini read it (a variant selector and a
  capture call). Removed before the commit.

The second round was Opus and Codex on the fixes. No blocker. It moved every validation
ahead of `cache.append`, made the empty row a direct zero so a non-finite hidden V
cannot leak through a zero weight, gave the NaN tests a positive control (a NaN key is
not a usable control, the output stays finite over NaN scores, so the controls put NaN
in the values), and corrected the mask contract's wording. The last fixes changed no
numerics: the default dump on the round-two tree is bit-identical to the gated one.

## Not taken now

Each with the condition that reopens it.

- **The Mask/Sparse crossover at 49,152 keys was fitted on steel.** The tiles gained
  more than the selection route at long context, so it has probably moved down. The
  one attempt, tiles forced at 16k, had no valid quad (base readings 2.2 to 3.9%
  apart; the sign was positive, +10 to +18%). Reopen on a quiet machine: an A/B at 32k
  and 49k tokens on both routes.
  2026-12-12, corrected: it has not moved down on this checkpoint, it has moved up.
  Measured on 88b809b, tiles cost 41% more than the mask route at 16.4k to 32.1k, the two are
  at 32.8k to 47.8k, and the mask route is 10% faster over 32.8k to 65.5k in three
  adjacent pairs.
  It is a ledger item now ([record](qwen4-35b-high-context-cost.md), "The sparse gate,
  measured").
- **The selection plane as f16 or a bitmask.** It is 4 bytes an element of which one is
  read, and every one of the 16 query heads reads it. A bitmask would also let the
  selection route use key block 64. Estimated under 1% at 3851. Reopen if a profile at
  16k to 48k keys shows the mask read above a few percent.
  2026-12-12, corrected: under 1% holds at 3851 and is the wrong place to price it.
  The cost is chunk times cache times heads, and the attention row reads 40 ms a QSA
  layer per chunk at 24k and 91 at 49k (profiled). The byte tests were not separated
  from the arithmetic, so the gain is still unpriced
  ([record](qwen4-35b-high-context-cost.md), "Not taken now").
- **The oracle's accumulator layout**, 32 floats a lane on eight simdgroups with P
  passed through threadgroup memory, as the candidate for the 21-25 against 45 TFLOP/s
  gap and the only route to a non-relaxed P V. Unpriced; by arithmetic about 2% of
  prefill at 3851 and more at 65k. Reopen with the kernel microbench when prefill is
  next worked on.
- **A 2-row tail takes the kernel** and pays one 128-thread group a head. Unpriced.
  Reopen if short multi-row calls become common, which MTP verify rows would make them
  if they were causal.
- **f16 staging of q, k and v has no range check**, as on steel, which casts q to f16
  and reads K and V narrowed from the cache. The QK-norm bounds q and k on every graph
  that reaches the kernel; v is not bounded. Reopen if a checkpoint's v can pass 65504.
- **An error inside the sparse-tile gather or the kernel dispatch still comes after
  `cache.append`**, as on steel. Reopen if such an error becomes retryable.
- **The sparse gather requires equal K and V head strides.** The direct route accepts
  independent ones. Every model cache allocates matching layouts.
- **The hoisted causal mask is still built below the budget**, one f16 plane a chunk,
  29 MB at 2048 tokens, and nothing on the tensor route reads it. It is what marks the
  chunk causal. Reopen with a marker that carries no plane.
- **Flash-Next has no per-position dump and no long-context run on this kernel.** There
  is no all-positions oracle dump for it, and making one is a 111 GB llama.cpp load
  followed by a 93 GB xwen load. Reopen when Flash-Next's prefill is next measured.
- **The 3.6 and 3.8 graphs stay on steel.** Opening the route is one predicate. It
  needs `bun scripts/parity-gate.ts` with the files cached, and it is a ledger item
  (TODO.md "The 3.6 and 3.8 graphs still prefill attention on candle's steel kernel").
- **The `sdpa` dump field is still derived from the switch.** Under `XWEN_SDPA_F32` a
  sparse-tile chunk on steel runs f16 while the field says f32. Predates this lever.

## For the next prefill lever

Mean KL against the Metal oracle cannot rank planes on this checkpoint (E3). The
instruments that work are the gate's hard rule and a host reference of the plane's own
product on inputs captured from a real run, as E2 did here.

## Files

Shipped in 03325f1: `src/ops/flash_tc.metal`, `src/ops/flash_tc.rs`,
`src/attention.rs`, `src/ops/{dispatch.rs,mod.rs,pipelines.rs,qsa_tiles.rs}`,
`src/model.rs`, `src/bin/logits-dump.rs`, `src/parity_schema.rs`,
`scripts/parity-gate.ts`.
