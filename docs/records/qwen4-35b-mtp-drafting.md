# Qwen4-35B-A3B: MTP drafting, wired, gated and on by default

[The title is as written on 2026-12-12 and is no longer true: the default was reverted the
same day, [236807c](https://github.com/0rvar/xwen/commit/236807c). Drafting on this checkpoint is off by default and
`--draft official` opts in. See "The default-on flip and its revert" below.]

2026-12-08 to 12. Qwen4-35B-A3B drafts with ggml-org's MTP head, on `--draft official`.
It drafted by default for one commit, [5083d9c](https://github.com/0rvar/xwen/commit/5083d9c). The arc in order:

- [f06d265](https://github.com/0rvar/xwen/commit/f06d265) wrote the head and graded it
  against llama.cpp. [aecf36a](https://github.com/0rvar/xwen/commit/aecf36a) made the
  verify round's DeltaNet checkpoint and rollback handles.
  [1d9a0a8](https://github.com/0rvar/xwen/commit/1d9a0a8) wired the head behind
  `--draft official`, off by default.
- [35d01ca](https://github.com/0rvar/xwen/commit/35d01ca),
  [3afe3aa](https://github.com/0rvar/xwen/commit/3afe3aa),
  [b76fd6c](https://github.com/0rvar/xwen/commit/b76fd6c),
  [077c815](https://github.com/0rvar/xwen/commit/077c815) and
  [2b70598](https://github.com/0rvar/xwen/commit/2b70598): the verify row route, the
  lazy head sync, a graded greedy fork, a first fit and the round-cost bench.
- [db86a0d](https://github.com/0rvar/xwen/commit/db86a0d): the rollback copies the kept
  DeltaNet state out of the trail.
- [85bb6d9](https://github.com/0rvar/xwen/commit/85bb6d9) to
  [ece0c7a](https://github.com/0rvar/xwen/commit/ece0c7a), nine units: the hub
  carry-forward, serve's sidecar rule, the sidecar checks, the exact verify arm, the
  per-checkpoint draft context, the sync backlog's bookkeeping and the stats.
- [a64fe5c](https://github.com/0rvar/xwen/commit/a64fe5c) to
  [ea6a26c](https://github.com/0rvar/xwen/commit/ea6a26c), eight review-fix units.
- [58a0fa6](https://github.com/0rvar/xwen/commit/58a0fa6): the pause margin is per
  checkpoint. [88b809b](https://github.com/0rvar/xwen/commit/88b809b): the gate's band.
- [b469bcd](https://github.com/0rvar/xwen/commit/b469bcd) to
  [5476de7](https://github.com/0rvar/xwen/commit/5476de7), nine review-fix units.
- [5083d9c](https://github.com/0rvar/xwen/commit/5083d9c): the default, reverted by
  [236807c](https://github.com/0rvar/xwen/commit/236807c).

Every figure below is greedy unless it says otherwise. At the registry defaults (`p_min` 0.5, depth 3, never pausing) the drafted arm read at or
above plain on every valid prompt of a frozen set of twenty, in two rounds, +0.8% and
+0.6% at worst. In a quiet window it reads 98.8 tok/s on the short code fixture and
107.0 on chat, +10.6% and +19.6% over plain in the same rounds.

## Protocol

`pmset -g` read ` lowpowermode         2` at every reading of the arc. High power is not
claimed. Until the [quiet re-measure](#absolute-figures) every figure is relative: the
machine was shared with another agent behind one GPU lock, so each comparison is paired
runs of pinned binaries built in detached worktrees under `/tmp`, arms interleaved ABBA,
greedy, thinking on, `XWEN_BENCH=1`. A drafted figure is a gain over the plain arm of its
own session and of nothing else.

## The head

`Qwen4MtpHead` in `src/qwen4exp/mtp.rs` is the forward of `mtp-Qwen4-35B-A3B-Q8_0.gguf`
(2.0 GB, ggml-org, repo commit a13293c9, converted from Qwen's 2026-12-07 weights). The
sidecar is one trunk-style layer stored at `blk.40`: a QSA attention layer with its own
indexer and K/V, a 256-expert MoE and the hyper-connection gates, all built from the
trunk's own blocks. It reuses the target's `token_embd` and `output`, which are
byte-identical to the sidecar's copies and are never read from it.

Four things differ from the Qwen3.8 head, and each fails silently when wrong:

- The hidden input is the hyper-connection carrier before the tail mixer, 4 x 2048 wide.
  The 3.8 head reads the post-final-norm hidden.
- `hnorm` is one RMS over the whole carrier row, not one per stream.
- `eh_proj` runs once per stream on `[enorm(e) ; hnorm(h)_s]`, embedding in the low half,
  the same normed embedding beside every stream.
- A chain step feeds the head's own carrier to the next step, while the lm head reads
  the mix of `nextn.hc_head`. On 3.8 both get the same tensor.

The sync rule is the 3.8 head's: the row for position p is built from token p and the
carrier of p - 1, and row 0 takes a zero carry. So is the rewind rule: a truncate below
what the head holds resets it. The chain loop is shared between the two heads through
the `ChainHead` trait in `src/drafter.rs`, and `DrafterKind::Qwen4Mtp` is the third
drafter kind. A drafter is checked against its target's architecture in
`DrafterKind::check_target_arch`, at the CLI load, at serve startup and at serve's
attach.

Against llama.cpp at the Qwen4 pin, on the oracle's own carriers, every argmax matches
on 652 rows for the batched sync, the one-row sync and chain step 2, with three wrong
graphs asserted outside the bars. With xwen's trunk feeding the head it reads 308 of 314
and 326 of 338 argmax against llama.cpp Metal, where llama.cpp CPU reads 310 of 314 and
321 of 338. Above the indexer's 2048-token budget, on the 3851-token text, argmax is
equal on 1803 batched rows, 128 single rows and 128 chain-step-2 rows with KL under 1e-5
([c8295cd](https://github.com/0rvar/xwen/commit/c8295cd)). `scripts/qwen4-mtp-ref.ts`
makes the dumps and `scripts/llama-mtp-logits.cpp` is the oracle tool. The nine
real-checkpoint tests in that file are ignored and fail when the checkpoint, the sidecar
or the dumps are missing.

A file passed to `--draft` must be a sidecar. `check_sidecar_file` wants one predict
layer, the head under exactly `blk.<n_layer>` and the target's rope, and
`drafter::classify` refuses a checkpoint that carries its head inline beside the trunk
([a64fe5c](https://github.com/0rvar/xwen/commit/a64fe5c)).

The head writes no cache image. It costs 896 bytes a position up front for its indexer
keys and rope table, 0.23 GB at the full 262,144, and 2048 bytes a position of K/V that
grows on demand from 1024 slots, 0.54 GB at full context. Both are admitted, at load and
at each growth. Its draft context defaults to the checkpoint's whole usable context
(`Model::draft_ctx_default`), where every other drafter keeps 8192: with 8192 nothing
drafted on a 16k prompt.

## The verify row route

A verify forward of 2 to 8 rows used to run its attention layers on the prefill route.
Above the indexer's budget that route masks the whole cache where a decode step gathers
2048 rows, and a 2-row verify at 3800 tokens cost 1.81 plain steps. Since
[35d01ca](https://github.com/0rvar/xwen/commit/35d01ca) a forward under the checkpoint
armed for exactly its span runs each QSA layer and its indexer one row at a time through
the layer's own one-token path (`verify_span_route` in `src/qwen4exp/stack.rs`).

`spec-verify-bench`, 40 reps, milliseconds and plain steps:

| Rows | 600 tokens, row route | 600, classic | 3800, row route | 3800, classic |
| --- | --- | --- | --- | --- |
| plain | 11.77 | 12.01 | 12.71 | 12.72 |
| 2 | 15.08 (1.28) | 15.82 (1.32) | 16.70 (1.31) | 23.02 (1.81) |
| 3 | 18.48 (1.57) | 18.66 (1.55) | 20.57 (1.62) | 25.68 (2.02) |
| 4 | 21.01 (1.79) | 20.69 (1.72) | 24.86 (1.96) | 27.97 (2.20) |
| 5 | 27.20 (2.31) | 26.67 (2.22) | 31.35 (2.47) | 33.85 (2.66) |

Only attention and the indexer were converted. DeltaNet, the experts, the
hyper-connection gates, the PLE read and the lm head stay in batch form, because running
them as k decode steps makes a k-row verify cost k plain steps: about 11 of a plain
step's 12 ms is outside attention, and a batched row costs about 3 ms of it. Plain decode
and prefill are byte-identical to the commit before, at every position of the 596 and
3851-token prompts and over 64 greedy steps after each.
`XWEN_VERIFY_ATTN_CLASSIC=1` keeps the old route and is different code on a verify span.

## Why a batched row is not its decode step

A batched verify row and the plain decode step at the same position are different
kernels, so they agree to rounding and not to the bit. On the short fixtures, 1920 rows,
the largest difference over plain's top five logits reads median 0.0004, p99 0.185 and
max 0.735 on the row route against 0.0006, 0.334 and 0.956 on the classic route, with no
argmax change.

A first reading had the rows wider above the indexer's budget. They are not. That
reading compared a quiet stretch of the text below the budget with an ordinary one above
it. Sampled evenly, spans of five rows every 20 positions from 600 to 3820:

| | rows | carrier error at layer 39, median / p90 | rows past 3e-3 | top-5 delta, median / p90 / p99 / max |
| --- | --- | --- | --- | --- |
| below the budget, row 0 | 72 | 2.5e-4 / 4.0e-4 | 4.2% | 0.0011 / 0.0024 / 0.068 / 0.088 |
| below, rows 1 to 4 | 288 | 3.1e-4 / 4.1e-2 | 25.7% | 0.0015 / 0.171 / 0.977 / 1.503 |
| above, row 0 | 89 | 2.3e-4 / 1.4e-3 | 10.1% | 0.0012 / 0.0065 / 0.527 / 0.583 |
| above, rows 1 to 4 | 356 | 3.0e-4 / 4.9e-2 | 24.7% | 0.0017 / 0.199 / 0.758 / 1.042 |

What the taps on every stage of every layer showed:

- Layer 0 agrees to 2e-7. The first difference above rounding is at layer 1's input, 2e-5
  to 1e-4 relative, where the n-gram read joins. It grows to 2e-4 to 1e-3 by layer 39.
- A row that parts further does it at one layer in one step, on a router near tie. At
  position 601 the FFN output jumps from 1e-4 to 2e-1 at layer 12 on an input that
  differs by 6e-5.
- A row that parts moves the later rows of its span, which read the DeltaNet state and
  the keys it left. The first row of a span parts on 4 to 10% of spans and a later row
  on a quarter.
- The indexer's cut is one more near tie and not the cause. The kept blocks differ in 38
  of 90 rows past 2100, and handing the batch rows the step's kept blocks moves nothing:
  24.7% of rows part as selected and 23.3% on the step's blocks.

The layer-1 jump was split further. It is the two Q8_0 projections `ple_key` and
`ple_value`, the multi-row gemm against the one-row product. Reading the whole PLE layer
as steps on a short armed span takes that jump to 1.1e-7 and moves the parting from 18.8%
to 14.7% of later rows (60 and 47 of 320) and from 10% to 6% of first rows. The median
carrier error at layer 39 does not move. So the PLE projections are one contributor of
several, and every multi-row kernel after them puts the same class of error back within
a layer or two. The exact arm run twice reads 0.0000 on every row, so none of this is
nondeterminism.

## The exact arm and the equivalence gate

`XWEN_VERIFY_ROWWISE=1` forwards an armed span as one-token decode steps
(`forward_span_as_steps`, [abd5036](https://github.com/0rvar/xwen/commit/abd5036)). Its
logits, carrier and post-rollback state are bitwise plain decode's, so a drafted greedy
run under it is byte-identical to an undrafted one. It costs a plain step per extra row
where the batch arm costs about 0.3: a 3-row verify at 600 tokens is 34.98 ms against
18.48, and drafted code at `p_min` 0.3 with pausing off reads 58 tok/s against 114
batched and 89 plain. It is a gate arm and not a shipping one.

`bun scripts/spec-equivalence.ts` runs both arms in greedy mode
([552181b](https://github.com/0rvar/xwen/commit/552181b),
[88b809b](https://github.com/0rvar/xwen/commit/88b809b),
[3635c48](https://github.com/0rvar/xwen/commit/3635c48)):

- The exact arm is strict. Its text must be byte-identical to `--no-draft` on every
  drafting checkpoint.
- The batch arm, which is what ships, passes when identical. A fork is excused when plain
  held its pick at the first differing token by less than 0.5 logit, the replay gate's
  band, and fails at or above it or when the margin cannot be read. There is no cap on
  excuses, and each prints its fork and margin.
- Each run proves which arm ran, from the `verify arms` line of `--stats`.
- Each arm must show a full, a partial and a zero accept, and on this checkpoint a round
  past position 2048.
- Auto-pause is off in both modes. Sampled mode runs under the exact arm and is a
  diagnostic: the verified rows' softmax runs on the host and plain's on the device.

On the arc's final tree `--models qwen4-35b,3.8-27b` exits 0: 14 comparisons pass and two
batch arms are excused, Qwen4-35B-A3B's code prompt forking at token 37 where plain held
by 0.254, and Qwen3.8-27B's chat prompt at token 67 where plain held by 0.014. Coverage
on this checkpoint is 68 full, 36 partial and 19 zero accepts on the exact arm and 66, 39
and 22 on the batch arm, the deepest round at position 4018. The 3.6 pair was skipped,
its files not being cached.

The batched arithmetic is also graded row by row on the real checkpoint by
`verify_rows_are_plain_steps_to_rounding_on_the_real_checkpoint` and its long-text twins
in `src/qwen4exp/mtp.rs`.

## Lazy head sync

A plain step used to sync the head with one row, a whole launch. Since
[3afe3aa](https://github.com/0rvar/xwen/commit/3afe3aa) the row is owed:
`SyncBacklog` in `decode_loop_mtp` holds the token and carrier of each plain step and
pays them as one batched head forward before the next round that drafts, at 32 rows, and
at loop exit. The backlog records where it starts and its flush checks the head sits
exactly there ([f8485eb](https://github.com/0rvar/xwen/commit/f8485eb)); before that,
owed rows were dropped at the draft-context boundary. The Qwen3.8 head takes the same
change through `ChainHead`, and its drafted text with pausing off is unchanged.

With every round plain, 256 tokens on the chat prompt: plain 89.3 tok/s, lazy 87.8 to
87.9, eager 86.1 to 86.2. A paused round costs 1.6% over plain where it cost 3.5%. A
batched sync row costs 0.14 to 0.20 ms on this checkpoint against 0.82 to 0.85 for a
one-row sync. `XWEN_MTP_SYNC_EAGER=1` is the old form.

The pause controller is charged for the sync in two places. A plain step that leaves a
row owed is charged the batched syncs' time per row, zero until one has run
([ea6a26c](https://github.com/0rvar/xwen/commit/ea6a26c)). A round that drafts is
charged the flush it forces, less what its rows were already charged
([b469bcd](https://github.com/0rvar/xwen/commit/b469bcd)). The first moved no pause
count. Under the second, at margin 1.0, fourteen of the twenty wide prompts pause on
exactly the same rounds, five differ by a round or two and one moved.

## One trail resident, and its three points

[aecf36a](https://github.com/0rvar/xwen/commit/aecf36a) installed the state a partial
accept keeps by handle. A trail entry is a view into the span's one state buffer, so the
kept state held every plane of the span until the next step, and the next round's
checkpoint held them through a second trail. On a 4-row span the kept state sat in an
8,388,608-byte buffer where a plane is 2,097,152. Two trails resident is about 0.5 GB on
this checkpoint at depth 3 and 1.5 GB on Qwen3.8-27B, by arithmetic.

Since [db86a0d](https://github.com/0rvar/xwen/commit/db86a0d) a rollback that keeps
something copies the kept delta plane and conv window out, one blit each. It costs 0.78
to 0.90 ms on this checkpoint at 600 tokens, 0.07 of a plain step, and 1.31 to 1.44 ms on
Qwen3.8-27B's 39.5 ms step. Paired, drafted decode reads 1.8% lower on code and 0.8% on
chat, and about 3 points on one 4k text (next section).

## Why +23% became +8% at 4k

The first paired reading on a 4k code prompt was +21.8 to +23.1%. The next phase read
+8.0 to +8.5%. The prompt had changed, not the tree: the bench built it from the first
15,000 characters of the live `src/generate.rs`, and the arc's own edits sat in that
window, 3875 tokens the first time and 3901 the second. Three pinned builds on both
texts, `p_min` 0.3, depth 3, margin 1.0:

| Text | Build | tok/s | Over plain | Paused of rounds | Accepted of drafted |
| --- | --- | --- | --- | --- | --- |
| first, 3875 | plain | 83.1, 81.6 | | | |
| | 2b70598 | 101.8, 98.7 | +21.7% | 32 of 100 | 156 of 194 |
| | db86a0d | 98.8, 95.7 | +18.1% | 32 of 101 | 155 of 195 |
| | the tree at ece0c7a | 97.3, 97.8 | +18.5% | 32 of 101-102 | 154-155 of 195-198 |
| second, 3901 | plain | 80.8, 82.3 | | | |
| | 2b70598 | 88.0, 88.5 | +8.2% | 96 of 149 | 106 of 152 |
| | db86a0d | 87.8, 88.0 | +7.8% | 96 of 149 | 106 of 152 |
| | the tree at ece0c7a | 87.3, 87.3 | +7.1% | 96 of 149 | 106 of 152 |

Two thirds of the gap is the text: a different reply, lower acceptance and three times
the pauses. About 3 points is the build, all of it the rollback copy. The prompts were
frozen after this, and the wide set below is built from files that do not change.

## The frozen wide set

Twenty prompts, written once from the tree at d8f4592 and from literals and kept under
the scratch directory `tmp/mtp/prompts/wide/`, which is not in the tree: four code and four chat at 60 to 163 prompt tokens, four and four at about
4k (3678 to 4919), and two and two at 15k to 20k (14,904 to 19,855). Each run decodes 256
tokens. A prompt is valid in a round when its two plain runs are within 3% and every run
decoded 256 tokens. Round 1 was taken on d8f4592 plus the patches that became
[a64fe5c](https://github.com/0rvar/xwen/commit/a64fe5c) to
[ea6a26c](https://github.com/0rvar/xwen/commit/ea6a26c), round 2 on ea6a26c plus the
margin, the band and the controller's sync charge. One round per prompt per round.

"Default" is `p_min` 0.5, depth 3, never pausing. "Margin 1.0" is the same with the
controller on.

| Prompt | Prompt tokens | Round 1 default | Round 1 margin 1.0 | Round 2 default | Round 2 margin 1.0 | Round 2 accepted of drafted | Round 2 paused of rounds at 1.0 | Valid |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| s-code-rust | 97 | +4.4% | +0.2% | +4.6% | +0.6% | 138 of 203 | 162 of 203 | yes, yes |
| s-code-ts | 85 | +12.6% | +8.7% | +12.4% | +8.2% | 151 of 218 | 123 of 171 | yes, yes |
| s-code-complete | 120 | +17.5% | +6.7% | +16.5% | +6.4% | 157 of 212 | 133 of 180 | yes, yes |
| s-code-bugfix | 163 | +22.5% | +24.9% | +21.8% | +23.9% | 164 of 215 | 43 of 113 | yes, yes |
| s-chat-explain | 66 | +0.8% | -3.6% | +1.8% | -3.3% | 138 of 229 | 226 of 242 | yes, yes |
| s-chat-summary | 129 | +37.1% | +33.2% | +37.2% | +33.5% | 62 of 76 | 0 of 29 | no, no (reply stops at 87 to 89 tokens) |
| s-chat-howto | 65 | +3.4% | +7.6% | +4.5% | +8.3% | 140 of 225 | 130 of 178 | yes, yes |
| s-chat-open | 60 | +1.5% | -1.7% | +0.6% | -1.7% | 137 of 231 | 193 of 222 | yes, yes |
| m-code-rust | 3741 | +5.0% | -0.4% | +3.8% | -2.8% | 148 of 212 | 221 of 237 | yes, yes |
| m-code-ts | 4538 | +5.2% | +5.2% | +5.9% | +5.7% | 148 of 203 | 122 of 174 | yes, yes |
| m-code-complete | 4047 | +17.5% | +20.5% | +18.1% | +15.5% | 169 of 225 | 128 of 170 | yes, yes |
| m-code-bugfix | 4057 | +4.5% | -2.2% | +7.7% | +0.2% | 154 of 215 | 154 of 196 | yes, yes |
| m-chat-explain | 4044 | +3.6% | -0.3% | +6.0% | +1.2% | 155 of 225 | 160 of 198 | yes, yes |
| m-chat-summary | 3678 | +16.4% | +7.5% | +17.6% | +7.5% | 166 of 214 | 128 of 172 | yes, yes |
| m-chat-howto | 4919 | +8.2% | +9.7% | +9.5% | +9.2% | 157 of 215 | 96 of 151 | yes, yes |
| m-chat-open | 4575 | +6.6% | +1.4% | +8.1% | +2.3% | 158 of 225 | 134 of 179 | yes, yes |
| l-code-rust | 14,904 | +16.6% | +11.4% | +15.1% | +12.0% | 171 of 218 | 78 of 135 | yes, no (plain spread 7.2%) |
| l-code-ts | 17,821 | +11.3% | +8.6% | +11.4% | +8.9% | 167 of 210 | 64 of 129 | yes, yes |
| l-chat-summary | 19,855 | +16.2% | +16.4% | +18.0% | +0.1% | 177 of 209 | 179 of 205 | yes, yes |
| l-chat-explain | 18,027 | +4.9% | -0.2% | +5.8% | +1.1% | 153 of 192 | 119 of 171 | no (plain spread 5.1%), yes |

By class, valid prompts only, median and worst:

| Class | Valid, rounds 1 and 2 | Default median | Default worst | Margin 1.0 median | Margin 1.0 worst |
| --- | --- | --- | --- | --- | --- |
| short code | 4, 4 | +15.0%, +14.5% | +4.4%, +4.6% | +7.7%, +7.3% | +0.2%, +0.6% |
| short chat | 3, 3 | +2.5%, +3.1% | +0.8%, +0.6% | +2.9%, +3.3% | -3.6%, -3.3% |
| 4k code | 4, 4 | +5.1%, +6.8% | +4.5%, +3.8% | +2.4%, +2.9% | -2.2%, -2.8% |
| 4k chat | 4, 4 | +7.4%, +8.8% | +3.6%, +6.0% | +4.5%, +4.9% | -0.3%, +1.2% |
| 16k code | 2, 1 | +13.9%, +13.3% | +11.3%, +11.4% | +10.0%, +10.4% | +8.6%, +8.9% |
| 16k chat | 1, 2 | +10.6%, +11.9% | +4.9%, +5.8% | +8.1%, +0.6% | -0.2%, +0.1% |

Each round has 18 valid prompts and none of them reads below plain at the default. The
lowest is `s-chat-explain` at +0.8% in round 1 and `s-chat-open` at +0.6% in round 2, and
the least favourable single pairing of those, the slower drafted run over the faster
plain run, is +0.7% and +0.4%. No invalid prompt reads below plain either. At the default
62% of drafted rounds accept in full, 22% in part and 16% not at all.

## The pause controller

The auto-pause controller costs more than it saves on this checkpoint. At margin 1.0 it
pauses 60 to 95% of rounds on most prompts and reads below plain on five valid prompts in
round 1 and three in round 2, -3.6% and -3.3% at worst. Never pausing is ahead of it in
five classes of six and level on short chat. `s-code-ts` pauses 123 of 171 rounds and
reads +8.7% where never pausing reads +12.6%.

It is also bistable. `l-chat-summary` paused 0 of 80 rounds in one run and 179 of 205 in
the other in round 1, and in round 2 it read +0.1% at margin 1.0 against +18.0% never
pausing. The controller compares wall-clock costs, so two runs of one prompt can take
different paths.

Three prompts are faster at margin 1.0 than at 0, so the controller is not simply wrong:
`s-code-bugfix` by 2.4 and 2.1 points in the two rounds, `s-chat-howto` by 4.2 and 3.8,
and `m-code-complete` by 3.0 in round 1 and not in round 2. That is material for a
controller redesign and is a ledger item.

`retune-draft.ts` stage 2 on the final binary, two short fixtures, three reps, 128
tokens, picks margin 0:

| Fixture | Margin 0 | 0.8 | 1.0 | 1.2 |
| --- | --- | --- | --- | --- |
| code | +9.5% | +10.3% | +7.9% | +7.0% |
| chat | +18.4% | +8.5% | +12.4% | +19.3% |

Margin 1.2 on chat paused no round, so its figure is the margin-0 arm measured twice.

So the margin is per checkpoint since
[58a0fa6](https://github.com/0rvar/xwen/commit/58a0fa6):
`Model::draft_pause_margin_default` is 0 on Qwen4-35B-A3B and 1.0 on every other
checkpoint. `--draft-pause-margin` and serve's `draft.pause_margin` are unset by default
and resolve per checkpoint at attach.

Qwen3.8-27B shows the same symptom and keeps 1.0. At its defaults it paused 129 of 171
code rounds and 184 of 215 chat rounds in one session, with code at +21 to +23% over
plain where [perf-state.md](../perf-state.md) records +44% from 2026-08-15. Margin 0
against 1.0 at its fitted floor and depth, the retune tool's two short fixtures, one ABBA
quad each: -0.9% on code (38.2 to 38.3 against 38.6 tok/s, 32 of 61 rounds paused at
1.0) and +6.9% on chat (33.4 to 33.6 against 31.3 to 31.4, 68 of 90 paused). Nothing was changed there; it is on
the same ledger item.

## The floor and the depth

Depth 3 was fitted on 2026-12-11 over a grid of depths 1 to 4 and floors 0.3, 0.5 and 0.7
with pausing off, one run a cell: code wants depth 3 (+30.1 to +32.6% against +25.2 to
+30.4% at depth 2 and +25.4 to +27.3% at 4) and depth 4 loses on chat at every floor
(-10.5%, -2.7%, -0.6%).

The floor went to 0.3 on that grid
([077c815](https://github.com/0rvar/xwen/commit/077c815)) and back to 0.5
([ece0c7a](https://github.com/0rvar/xwen/commit/ece0c7a)) on the owner's rule that 0.3
stays only if it wins or ties both classes: at depth 3 and margin 1.0 it won code and
lost chat, by 0.7 and 2.5 points on the short and the 4k chat prompt. The wide set
settled it. Round 1 ran both floors with pausing on and off:

| Class | 0.5, never pausing | 0.3, never pausing | 0.5, margin 1.0 | 0.3, margin 1.0 |
| --- | --- | --- | --- | --- |
| short code | +15.0% / +4.4% | +18.4% / +5.4% | +7.7% / +0.2% | +15.3% / -3.5% |
| short chat | +2.5% / +0.8% | +1.6% / -3.5% | +2.9% / -3.6% | -2.5% / -4.3% |
| 4k code | +5.1% / +4.5% | +5.0% / +0.8% | +2.4% / -2.2% | +3.6% / -3.4% |
| 4k chat | +7.4% / +3.6% | +5.9% / -0.9% | +4.5% / -0.3% | +1.0% / +0.2% |
| 16k code | +13.9% / +11.3% | +9.0% / +5.3% | +10.0% / +8.6% | +7.2% / +4.8% |
| 16k chat | +10.6% / +4.9% | +6.6% / -1.6% | +8.1% / -0.2% | +3.0% / -0.2% |

Median and worst prompt. Never pausing, 0.5 wins five classes of six and 0.3 wins short
code. The worst prompt at 0.3 is below plain in three classes, and at 0.5 in none.

## The default

The owner's rule for default-on was that every valid prompt reads at or above plain. At
`p_min` 0.5, depth 3 and margin 1.0 it failed: class medians +2.4 to +10.0% and a worst
prompt at -3.6%. At margin 0 it held in both rounds, 18 valid prompts each, +0.8% and
+0.6% at worst. Round 2 was taken with the controller's sync charge in. So
`Model::draft_default_on` is true for Qwen4-35B-A3B since
[5083d9c](https://github.com/0rvar/xwen/commit/5083d9c). A zero-flag CLI run fetches and
attaches the sidecar, `xwen serve` prefetches it at startup when this checkpoint is the
served one, and a request never downloads it.

What the rule does not cover: the short-chat margin is thin, class medians +2.5% and
+3.1%, and at margin 0 nothing protects a prompt outside the set.

2026-12-12, later: this section describes the tree at 5083d9c. The default was reverted
the same day; the next section says why.

## The default-on flip and its revert

[236807c](https://github.com/0rvar/xwen/commit/236807c) reverts [5083d9c](https://github.com/0rvar/xwen/commit/5083d9c). `Model::draft_default_on` is false for
Qwen4-35B-A3B again, a zero-flag run decodes plain and says so, and `--draft official`
attaches the head on the CLI and on serve. Nothing else of the arc was reverted: the
registry values, the per-checkpoint margin, the gate and the hub rules stand.

The flip was decided on greedy runs, and a zero-flag run samples. Every reading above,
both rounds of the wide set included, passed `--temp 0`. The default sampling with
thinking on is temperature 1.0, top-p 0.95, top-k 20. A paired reading there, on a pinned
build of 5083d9c: plain against the default drafted arm with no sampling flag passed,
seeds 1 to 3, one ABBA quad a seed, 256 tokens, `pmset -g` reading
` lowpowermode         2`. A seed is valid when its two plain runs are within 3% and every run decoded 256
tokens. This first pass is the four short code prompts, thinking on, at margin 0 only. The
second pass below covers the other sixteen prompts, a thinking-off pass and a margin-1.0
arm.

| Prompt | Sampled, valid seeds | Sampled median | Sampled accepted of drafted | Greedy, rounds 1 and 2 | Greedy accepted of drafted |
| --- | --- | --- | --- | --- | --- |
| s-code-rust | -16.2%, -12.9% (seed 1 invalid, plain spread 6.6%) | -14.5% | 730 of 1304, 56% | +4.4%, +4.6% | 138 of 203, 68% |
| s-code-ts | +11.6%, -2.7%, -8.2% | -2.7% | 842 of 1364, 62% | +12.6%, +12.4% | 151 of 218, 69% |
| s-code-complete | +3.8%, +9.9%, -1.2% | +3.8% | 872 of 1280, 68% | +17.5%, +16.5% | 157 of 212, 74% |
| s-code-bugfix | +11.2%, +6.7%, +6.6% | +6.7% | 912 of 1280, 71% | +22.5%, +21.8% | 164 of 215, 76% |

The sampled acceptance is summed over the seeds and both drafted runs of each. Two of
four prompts have a median below plain, so the owner's rule fails. Every prompt reads
lower than it did greedy, by 13 to 19 points, and five of the eleven valid seeds are
below plain. Acceptance falls with it: a sampled target token is less often the head's
argmax. The two losing seeds of `s-code-rust` take 144 and 147 rounds for their 256 tokens where
its third seed takes 111, and no run paused a round, the margin being 0. So the controller
finding above is half of the picture. On greedy runs the controller pauses rounds that
pay, and under sampling, with it off, nothing stops a run that loses on every round.

### The second pass: three arms, both thinking modes

Same pinned build of 5083d9c, `--draft official`, no sampling flag, 256 tokens,
`pmset -g` reading ` lowpowermode         2`. Three arms, two runs of each a seed: plain, drafted at
pause margin 0 (the registry value) and drafted at margin 1.0. Thinking on samples at
1.0 / 0.95 / 20 and covers the sixteen prompts the first pass left: the medium and the
short chat prompts on seeds 1 and 2, the four long prompts on seed 1. Thinking off
samples at 0.7 / 0.80 / 20 with presence penalty 1.5 and covers the eight short prompts
on seed 1. A seed is valid as before; a prompt's figure is the median of its valid
seeds, and acceptance and paused rounds are summed over the seeds and both runs.

| Mode | Prompt | Margin 0, seeds | Margin 0 | Margin 1.0, seeds | Margin 1.0 | Accepted of drafted, margin 0 | Accepted of drafted, margin 1.0 | Paused rounds, margin 1.0 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| think | s-chat-explain | -6.4%, -11.9% | -9.1% | -3.7%, -2.1% | -2.9% | 498 of 900, 55% | 104 of 204, 51% | 822 of 916 |
| think | s-chat-howto | -0.3%, -2.3% | -1.3% | -4.6%, -2.5% | -3.5% | 570 of 982, 58% | 88 of 170, 52% | 850 of 934 |
| think | s-chat-open | -5.9%, -20.3% | -13.1% | -4.6%, -2.9% | -3.8% | 468 of 974, 48% | 86 of 178, 48% | 848 of 934 |
| think | s-chat-summary | none | invalid | none | invalid | 314 of 434, 72% | 190 of 270, 70% | 182 of 288 |
| think | m-chat-explain | -8.7%, -7.7% | -8.2% | -1.5%, -1.4% | -1.4% | 564 of 996, 57% | 178 of 288, 62% | 726 of 842 |
| think | m-chat-howto | +2.4%, -4.1% | -0.9% | +2.7%, +0.2% | +1.4% | 604 of 922, 66% | 288 of 402, 72% | 565 of 733 |
| think | m-chat-open | +1.9%, +7.3% | +4.6% | -2.7%, -1.2% | -2.0% | 640 of 936, 68% | 202 of 321, 63% | 678 of 820 |
| think | m-chat-summary | -0.1%, +3.1% | +1.5% | -2.0%, +7.8% | +2.9% | 620 of 950, 65% | 286 of 388, 74% | 568 of 734 |
| think | m-code-bugfix | -5.0%, -3.5% | -4.3% | +0.2%, -4.4% | -2.1% | 558 of 846, 66% | 222 of 349, 64% | 629 of 798 |
| think | m-code-complete | +18.1%, +13.7% | +15.9% | +18.5%, +6.1% | +12.3% | 684 of 864, 79% | 440 of 508, 87% | 384 of 584 |
| think | m-code-rust | -9.0%, -2.8% | -5.9% | +3.1%, -4.5% | -0.7% | 564 of 918, 61% | 182 of 276, 66% | 728 of 840 |
| think | m-code-ts | -10.6%, -6.3% | -8.5% | -1.5%, -0.1% | -0.8% | 542 of 906, 60% | 144 of 186, 77% | 776 of 876 |
| think | l-chat-explain | none | invalid | none | invalid | 304 of 478, 64% | 64 of 92, 70% | 404 of 446 |
| think | l-chat-summary | -0.3% | -0.3% | +5.1% | +5.1% | 316 of 484, 65% | 107 of 157, 68% | 341 of 403 |
| think | l-code-rust | -0.1% | -0.1% | +2.2% | +2.2% | 316 of 450, 70% | 172 of 236, 73% | 246 of 339 |
| think | l-code-ts | none | invalid | none | invalid | 254 of 440, 58% | 34 of 48, 71% | 454 of 476 |
| no think | s-chat-explain | +3.0% | +3.0% | +0.3% | +0.3% | 288 of 436, 66% | 106 of 164, 65% | 334 of 404 |
| no think | s-chat-howto | -7.9% | -7.9% | -0.6% | -0.6% | 272 of 570, 48% | 78 of 132, 59% | 378 of 432 |
| no think | s-chat-open | -9.7% | -9.7% | -3.7% | -3.7% | 260 of 526, 49% | 28 of 56, 50% | 454 of 482 |
| no think | s-chat-summary | none | invalid | none | invalid | 94 of 156, 60% | 53 of 94, 56% | 58 of 98 |
| no think | s-code-bugfix | +16.9% | +16.9% | +9.0% | +9.0% | 332 of 450, 74% | 187 of 235, 80% | 223 of 324 |
| no think | s-code-complete | +29.2% | +29.2% | +16.4% | +16.4% | 354 of 428, 83% | 224 of 268, 84% | 184 of 286 |
| no think | s-code-rust | +21.2% | +21.2% | +10.1% | +10.1% | 334 of 436, 77% | 200 of 261, 77% | 201 of 311 |
| no think | s-code-ts | +11.9% | +11.9% | +8.5% | +8.5% | 314 of 452, 69% | 172 of 224, 77% | 246 of 338 |

The invalid ones: `s-chat-summary` ended short in both modes (75 to 162 tokens, the
prompt the wide set already flags), and `l-chat-explain` and `l-code-ts` had plain
runs 3.3% and 6.3% apart on their one seed. Their excluded readings were -7.2% and
-16.1% at margin 0 and -2.6% and -3.4% at margin 1.0.

By class, median over the valid prompts and the worst prompt:

| Class | Prompts | Margin 0 median | Margin 0 worst | Margin 1.0 median | Margin 1.0 worst |
| --- | --- | --- | --- | --- | --- |
| think, short chat | 3 | -9.1% | s-chat-open -13.1% | -3.5% | s-chat-open -3.8% |
| think, medium chat | 4 | +0.3% | m-chat-explain -8.2% | -0.0% | m-chat-open -2.0% |
| think, medium code | 4 | -5.1% | m-code-ts -8.5% | -0.7% | m-code-bugfix -2.1% |
| think, long chat | 1 | -0.3% | | +5.1% | |
| think, long code | 1 | -0.1% | | +2.2% | |
| no think, short chat | 3 | -7.9% | s-chat-open -9.7% | -0.6% | s-chat-open -3.7% |
| no think, short code | 4 | +19.0% | s-code-ts +11.9% | +9.5% | s-code-ts +8.5% |

Thinking on, 13 valid prompts of 16. Margin 0 is below plain on 10 of them, -13.1% at
the lowest, and margin 1.0 on 8, -3.8% at the lowest. The median over all thirteen is
-1.3% at margin 0 and -0.8% at margin 1.0. On the ten prompts where margin 0 loses
(median -5.1%) margin 1.0 reads a median of -1.1%. On the three where margin 0 pays
(median +4.6%) margin 1.0 reads +2.9%, a median 3.7 points lower. Accepted over drafted
at margin 0 runs from 48 to 79%, and only `m-code-complete` is above 70%; it is also
the only thinking prompt that pays clearly, +15.9%. At margin 1.0 the controller pauses
66 to 91% of rounds.

Thinking off, 7 valid prompts of 8, one seed. Code pays at both margins: the four code
prompts read +11.9 to +29.2% at margin 0 and +8.5 to +16.4% at margin 1.0. Chat does
not: +3.0%, -7.9% and -9.7% at margin 0, and +0.3%, -0.6% and -3.7% at margin 1.0. On
the five prompts where margin 0 pays, margin 1.0 is a median 7.8 points lower, 12.9 at
the most.

With the first pass, thinking on is seventeen valid prompts, and margin 0 is below
plain on twelve of them.

What it says. Drafting on this checkpoint pays under greedy decoding and on
non-thinking code. It loses on sampled thinking text at either margin. Margin 1.0
bounds the loss at about 4% (-3.8% and -3.7% at the lowest in the two modes) and gives
up 3.7 to 7.8 points where drafting pays. Neither margin meets the owner's rule, so the
default stays off. The opt-in margin stays 0: a run that asks for the drafter is most
likely a greedy or a non-thinking code run, which is where margin 0 is ahead.

What would reopen the default: a pause controller that reads acceptance under sampling
and stops a run that loses without pausing one that pays, or a head that accepts more
under sampling. Either one is then graded at the default sampling, thinking on and off,
with every valid prompt of the wide set at or above plain.

## Absolute figures

From the quiet re-measure on [88b809b](https://github.com/0rvar/xwen/commit/88b809b), a
pinned binary, one model process at a time, four rounds with the arm order reversed
every other round, `--draft official` against `--no-draft` and nothing else passed:

| Prompt | Prompt tokens | Decoded | Plain, median | Drafted, median | Ratio | Accepted of drafted |
| --- | --- | --- | --- | --- | --- | --- |
| retune code | 82 | 128 | 89.3 | 98.8 | +10.6% | 76 of 114 |
| retune chat | 58 | 128 | 89.5 | 107.0 | +19.6% | 82 of 126 |
| m-code-complete | 4047 | 256 | 82.7 | 97.3 | +17.7% | 169 of 225 |
| m-chat-summary | 3678 | 256 | 82.8 | 97.4 | +17.6% | 166 of 214 |

The runs and the method are in [perf-state.md](../perf-state.md), "Quiet re-measure on
88b809b". The replay gate passed on the same build under both controls with no hard
step, 24 steps off the trajectory against the witness's 23 with an allowance of 13.7.
Drafting changes no plain path, so the gate grades the trunk and not the drafter.

## Memory and admission

- The head's context planes are admitted at load and its K/V as it grows
  ([4ffcb07](https://github.com/0rvar/xwen/commit/4ffcb07)). A refused growth caps the
  head at the planes it has, prints one line, and the reply goes on plain; a reset gives
  the loaded context back ([261ddbb](https://github.com/0rvar/xwen/commit/261ddbb)).
- The one-row carry is copied out of its chunk's carrier buffer. As a view it kept 128
  MiB alive for a 32 KiB row at a 4096-row chunk.
- A drafted one-shot prefill feeds the chunks the plain one does
  ([ca4f9e1](https://github.com/0rvar/xwen/commit/ca4f9e1)). It had walked serve's
  tiered widths, so past 49,152 tokens a drafted and a plain run reached decode from
  different states.
- That drafted prefill asks admission for the walk's whole peak plus the head's share,
  one attention layer against the trunk's count, once, ahead of the warm-up and the
  prefill timer ([9c5903b](https://github.com/0rvar/xwen/commit/9c5903b)). The plain
  one-shot loops ask for nothing, as before the arc. The only figure for those forwards
  is 96 bytes per chunk token per cache token, never measured on the sparse-tile route,
  and an ask made with it could refuse a 131k-token Flash-Next prefill that runs today.
- A stored drafter record is checked against the attached drafter before it is allocated
  ([af15b31](https://github.com/0rvar/xwen/commit/af15b31)).

## The hub and serve

Fetching the 2 GB sidecar moved `refs/main` to a snapshot that did not hold the 49 GB
trunk. Three rules came out of that:

- A cache miss asks the hub for main's commit and the file's etag, links every cached
  file that is the same blob at that commit, and downloads only when the blob is absent.
  `refs/main` moves after the carry
  ([85bb6d9](https://github.com/0rvar/xwen/commit/85bb6d9)).
- The sidecar is ensured before the model, in `xwen fetch`, in the CLI's generator build
  and in serve's `checkpoint_paths`
  ([efcea89](https://github.com/0rvar/xwen/commit/efcea89)). With the old order, a cache
  with the trunk on an old snapshot and no sidecar exited 0 and the next run could not
  find the trunk.
- Only files of the snapshot `refs/main` named before the fetch can fail it. A file only
  an older snapshot holds is left with a line. A place in the new snapshot that holds a
  pointer to something else, a dangling one included, is a failed carry
  ([1f5cd80](https://github.com/0rvar/xwen/commit/1f5cd80)).

On serve a drafter never costs a request:

- A checkpoint that is not auto-fetched resolves from the cache only. Its sidecar
  attaches when cached, and otherwise one line names `xwen fetch` and the reply decodes
  plain ([2b1e634](https://github.com/0rvar/xwen/commit/2b1e634),
  [44e85ee](https://github.com/0rvar/xwen/commit/44e85ee)).
- A sidecar nobody asked for that cannot be fetched is a line and plain decoding, at
  serve startup and in `generate`, `chat` and `batch`. `--draft official` by name still
  fails ([bfebde3](https://github.com/0rvar/xwen/commit/bfebde3)).
- A checkpoint that left the cache between listing and load is a 400 naming `xwen fetch`
  and not a 500 ([4b8ed35](https://github.com/0rvar/xwen/commit/4b8ed35)).
- Host admission prices drafter planes by the attached drafter's kind and rate, and this
  head, which images nothing, is priced at nothing there.
- A rewind below what the head holds, or a page-out followed by a page-in, ends drafting
  for that conversation, which decodes plain until a prefill from zero. The head keeps one
  carry and writes no image, and its row at p needs the trunk's carrier at p - 1, 32 KB
  a token, which the trunk does not keep.

## Priced and not shipped

- Rollback by handle for a fully accepted span. The scan writes its final state to its
  own buffer and the span keeps it with no copy. Built, bitwise and tested on the real checkpoint, and under 1% on
  every prompt once a drifted quad is set aside, by ABBA quads against the round-1 binary: +0.2% at 97 tokens, +0.4% at
  4044, +1.1% at 14,904 (-0.1% without a quad that drifted) and +0.9% at 17,821. The
  patch was kept outside the tree and is not committed. Reopen if a longer
  verify span makes the per-round copy a larger share.
- The PLE read as steps on a short armed span. It moves the parting from 18.8% to 14.7%
  of later rows for 2 to 8 one-row launches a span. Reopen if the batch arm's excuses on
  this checkpoint grow past the band.
- Multi-row decode kernels at decode precision from layer 1 on (the DeltaNet step, the
  expert gather, the fused hyper-connection gate and the lm head, each with a row
  dimension). That is what a bitwise batch arm needs. Not built: the ceiling is about 3
  ms a row and the likely outcome is equal cost with bitwise state.
- One indexer gemm for all verify rows: the indexer past its budget is about 0.5 ms of a
  plain step and 0.0 to 0.4 ms more per extra row, inside noise.
- A shortlisted lm head for the chain. The lm head with its argmax and readback is 1.26
  ms of a 1.83 ms chain step. Freeing it takes a depth-3 chain from 0.377 to about 0.20
  plain steps, about 9% of a round's cost at best, less the shortlist gather and the
  acceptance it loses.
- A cache image for this head: 2688 bytes a token plus a 32 KB carry per image, no new
  math. It is what would let a rewind or a page-in keep drafting.
- A deterministic pause from token counts in place of wall-clock costs. Not built; it
  belongs to the controller item.

## DFlash2, mapped and not started

The owner approved evaluating a second drafter after this one.
`RadixArk/Qwen4-35B-A3B-Dflash2` is a block drafter for this checkpoint: Apache-2.0, a
790 MB BF16 safetensors file, five causal layers with a sliding window of 2048, a block
of 8 (the anchor and seven drafts), taps at layers 19, 23, 27, 31 and 35, the target's
embedding and head. ggml-org ships no GGUF of it; third-party conversions exist.

Nothing was run. What is known, and from where:

- Its card reports 4.66 accepted tokens a round pooled, greedy, on an NVFP4 build under
  SGLang at up to 40,960 tokens of context. Nobody has published per-position acceptance
  on any engine, or anything on a Q8_0 trunk on Metal.
- On an M3 Ultra under oMLX, a third party reads 1.54 to 1.60 times plain against 1.55
  for MTP. A "2 times plain on M5 Max" figure divides one build's drafted rate by
  another build's plain rate and is not established.
- A cycle model with the verify costs measured here puts DFlash2's best depth at 1.47
  times plain on short code where the same model puts MTP at 1.46. The 6 to 8-row verify
  costs in it are extrapolated across an unexplained jump at 5 rows. So the expectation
  is parity, and it is an estimate.

The plan has two steps before any xwen code. Phase 0a gets a BF16 GGUF and checks it byte
for byte against the safetensors. It needs two owner decisions: the GGUF's source, since
"ggml throughout" covers the MTP sidecar and no ggml-org file exists here, and whether a
Python conversion is acceptable. Phase 0b is about an hour of GPU: `llama-server` from
`reference/llama.cpp-qwen4` with `-md <drafter>.gguf --spec-type draft-dflash2
--spec-draft-n-max 7`, `p_min` 0, greedy, over the replay fixtures and the wide prompts,
reading accepted length and per-position acceptance from its log. The stop rule: go on
only if the cycle model fed with that acceptance beats MTP's paired code reading by at
least 10%. One risk is known in advance. llama.cpp taps the mean of the four carrier
streams, where SGLang and oMLX tap the next layer's mixed attention input, which is
likelier what the drafter was trained on, so phase 0b may understate it. It is a ledger
item.

2026-12-12, later: both phases ran and the port is retired. With the trained taps the
drafter accepts 2.9 to 3.5 tokens a round greedy on code and still models at 0.85 to
0.97 of MTP ([record](qwen4-35b-dflash2-evaluation.md)).

## What the reviews changed

The review rounds changed code in these places:

- A checkpoint that carries its own head is refused as a sidecar.
- The sidecar is ensured before the model, a failed carry is an error, and only the live
  snapshot's files can fail a fetch.
- Greedy mode had moved every checkpoint to the exact arm, leaving the shipped batch arm
  ungated. Both arms run now and each run proves its arm.
- The head's memory is admitted, its carry does not pin a chunk, and a refused growth
  caps the head and does not fail the reply.
- The drafted one-shot prefill walks the plain chunks and is admitted for its whole
  transient. The first fix asked for the peak minus a load scratch that nothing
  reserves.
- The armed span is cleared on cache reset, snapshot restore and a full-KV import.
- The controller's two sync charges.
- `XWEN_VERIFY_ROWWISE` is read by value, so `=0` and empty are off.
- Serve's untyped refusal that surfaced as a 500, and the stored drafter record that was
  allocated before it was refused.

A last round on the default-on commits, fifteen commits from
[5a7ff60](https://github.com/0rvar/xwen/commit/5a7ff60) to
[920c2d9](https://github.com/0rvar/xwen/commit/920c2d9), landed after the flip was
reverted:

- A drafter nobody asked for never costs a run. A cached sidecar that fails to open,
  load or attach, or a drafted one-shot prefill that admission refuses, prints one line
  and the run decodes plain. A drafter named by `--draft`, by path or as `official` in
  the config still fails. The refused-prefill half is reached by no checkpoint today,
  since none that takes that admission drafts by default.
- The hub carry replaces a dangling pointer by rename, where it used to fail with an
  instruction to retry that could not help. This amends the bullet above under "The hub
  and serve".
- The head grows its cache only while it is in step with the target, and its load
  admission prices its weights as well as its planes.
- Serve resolves a named model again after the sidecar prefetch, so both come from one
  ref.
- A hydration holds one drafter record, read up to the rows the request was admitted
  for. Admission on the 27B rises by up to about 320 MiB when the request horizon is
  below the drafter context.
- `spec-equivalence.ts` compares picked ids before text and refuses the flag spellings
  it used to misread.
- Three tests that could not fail can fail now.

Checked by the agent that wrote them: 1759 library tests, the five ignored
real-checkpoint head tests, and the equivalence gate on Qwen4-35B-A3B and Qwen3.8-27B
with one excused fork each (0.254 and 0.014). The replay gate was not re-run, no model
math having changed. Not taken from that round: importing the prefix of a longer stored
DFlash record, and the two races between concurrent fetches. Reopen either on a report.

## What was not verified

- Drafting at the default sampling, until after the flip. The wide set, the retune and
  the quiet re-measure are all greedy, and the equivalence gate's sampled mode grades
  text, not speed.
- The sampled reading is thin where it is most favourable. Thinking off is one seed over
  the eight short prompts, the long thinking prompts are one seed with two of four
  invalid, and no sampled run was longer than 256 tokens.

- The equivalence gate on the 3.6 pair, and the rollback copy's footprint there. The
  files are not cached. The copy is held on that pair by mechanism and a tiny-model
  buffer test only.
- No real offline fetch was exercised. The hub rules are tested against a loopback fake
  hub, and the unasked-fetch fallback is unit-tested.
- No real admission refusal was exercised, for the head's K/V growth or for the drafted
  one-shot ask. The head's share of that ask is an estimate and nothing measures it.
- The wide set is one round per prompt per round, two rounds, all in low power mode on a
  shared machine.
- The drafted one-shot prefill was not run past 98,304 tokens.
- Qwen3.8-27B was not re-benched across the range, beyond the one margin quad above.
- Sampled equivalence is not exact, by construction.
- Which of the two PLE projection forms is nearer the exact product.

## Not taken now

- Replacing `s-chat-summary` in the wide set, its reply stopping at 87 to 89 tokens.
  Reopen at the next wide reading.
- Resolving the sidecar and the trunk as one pinned revision. A drafter from another
  revision costs acceptance and never correctness. Reopen on a geometry mismatch report
  or when ggml-org re-converts a head again.
- Tiering the plain one-shot walks so load admission prices them. Reopen when a one-shot
  prefill fails on memory.
- Sampling the verify rows on the device, which would make sampled equivalence exact.
  Reopen if a sampled divergence is traced to the boundary case the gate prints.
- A `/health` field for a drafter that failed to attach. Reopen when a client needs to
  probe it.
- A test of a real admission refusal for the head. Reopen when `memory` gets a
  refuse-on-demand seam.
- A graded text mode for the batch arm beyond the band. The exact arm is the gate.
- Hub: a truncating write of `refs/main` (reopen if a cache is found with an empty ref),
  the non-commit revision fallback (unreachable against the real hub; reopen if a mirror
  answers with one), reuse through a symlinked `blobs/` (refused, costs a re-download),
  files deleted upstream being re-asked on every miss, and two racing processes moving
  the ref back (the next miss repairs it). Reopen each on a user report.
- Whether a refusal cap on the head should outlive a reset. It does not today.
- Four stale comments in the code: `draft_max_default`'s doc and the `--draft-max` help
  still call this checkpoint's depth unfitted, `draft_default_on`'s doc gives class
  medians of +1.9 to +15.0% where the table above gives +2.5 to +15.0%,
  `spec-equivalence.ts` mentions a removed `--trace`, and the refused-growth line in
  `src/qwen4exp/mtp.rs` carries a run of stray spaces. Fix with the next change there.
  2026-12-12, later: the revert removed the `draft_default_on` doc with the +1.9%. The
  off-by-default line now says the head "is not fitted against plain decode yet", which
  undersells it: it is fitted greedy and loses under sampling.
