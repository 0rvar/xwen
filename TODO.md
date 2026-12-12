# Deferred work ledger

Two things live here and they are not the same. **Front** is the backlog: at most ten
items, ranked, each with its expected gain against a ceiling in
[docs/perf-state.md](docs/perf-state.md), a user who is waiting for it, or, for an
instrument, what it would price. Promoting an
item means demoting one. The **area sections** below it are the ledger: every deferred
scope, grouped by the part of the system it touches, each with a one-word state and a
`From:` line naming the arc that deferred it. An item in an area is not planned until it
is promoted, and nobody owes it.

States. An open item's first line carries one tag: `[measured]` a number exists for the
gain or the cost; `[unpriced]` a candidate without a number; `[blocked]` waits on
something external; `[small]` a chore that needs no measurement. An item, or a lettered
sub-item, that ships moves verbatim to [docs/ledger-archive.md](docs/ledger-archive.md)
under the heading its `From:` line names. An item not worth planning is **retired**: a
dated line with the reason and a reopen condition, then the same move to the archive,
under a `Retired: <area>` heading. Retired means not planned, not forbidden: when its
reopen condition holds, or for a reason the retirement did not foresee, pick it up and
say why. The word **refuted** belongs to `docs/decisions/` only, with evidence; an item
here may cite a refutation recorded there, never make one.

Triage. At the end of an arc, and for any item whose latest date is more than 30 days
old: promote it, keep it with a fresh dated line saying why it is still worth it, or
retire it. Annotations stay at three lines plus a link. `bun scripts/docs-check.ts`
enforces the tag, the `From:` line, the front cap and the item length, and prints the
age histogram.

Intake. An item enters this ledger only when it carries a number — a measured gain or
cost against a ceiling in [docs/perf-state.md](docs/perf-state.md) — or a user who is
waiting for it; a chore enters as `[small]` only when the next arc is expected to do it.
Everything else belongs in the arc's record as "not taken now", with the reason and a
reopen condition. The rule is in [AGENTS.md](AGENTS.md).

## Front: planned next

[Position 2026-09-06, after the fused shared expert and the router gemv (log.md entries of
that date): **Flash-Next decode 52.9 tok/s at 596 tokens = 62-65% of the 81-86 bytes-only
ceiling**; prefill unchanged at 1140 @3851 = ~45% of the ~2500 tok/s that the same 12.07
GFLOP/token would take at the ~30 TFLOP/s the dense cooperative-tensor gemm reaches
(a derived compute ceiling, not a measured one). **35B-A3B decode 127.0** against a
bytes-only ceiling that is NOT in the docs: a back-of-envelope ~2.7 GB of active weights
per token (8 Q4_K experts + Q8_0 shexp/attention/GDN planes + the Q6_K lm_head) at
~550 GB/s is ~4.9 ms, ~200 tok/s, so ~62% as well; measuring that budget the way the
Flash-Next one was measured (bytes per token summed from the tensor table, the streaming
rate, then the residual) is an open item. The ~7 ms non-byte residual on both MoE
checkpoints is no longer "launches x 4 us": that price holds only for launches under
~2 MB on the dependent chain; the rest is occupancy losses (the router class, found by
reading after the probe priced its projection at zero; the threadgroup-count audit on
the Front is what would find the rest) and the syncs plus the serial scan.]

[Amended 2026-09-07, after the Z-Image-Turbo pipeline arc (log.md "`xwen image` renders
through Z-Image-Turbo"): three image entries join the Front and three decode entries are
demoted to make room, each of them the smallest measured gain in its class (+1.4%, +1.4%
and ~+4%). The image work is ranked the way the scope amendment says it should be
(decisions.md "Diffusion image transformers are in scope, held to correctness bars
first"): the parity gate and the waiting-user route rank high because they are
correctness and a person, while the image step time ranks BELOW every decode lever on the
three design-target checkpoints, because it is not a target and nothing found there
transfers to them.]

[Amended 2026-09-07, later: the Stage 3 and Stage 4 parity item shipped the same day
(log.md "The Z-Image transformer is graded") and moved to the archive; the Front is nine
and nothing was promoted into the gap. The step-time item below now carries a measured
ceiling datum from that arc.]

[Amended 2026-09-07, evening: the images route shipped (log.md "`xwen serve` renders
images") and its item moved to the archive whole, the node-pack half having been made
conditional by the same-day amendment rather than a piece of the item; the Front is
eight and nothing was promoted into the gap. What the route still owes is a proof from
the laptop with the stock node, which is a record line, not an item.]

[Amended 2026-09-07, late: the step-time item shipped (log.md "The Z-Image transformer's
linears on the Metal-4 tensor gemm") and moved to the archive, and the per-stage
profiler that followed it priced every remaining share, so two of them are promoted into
the gap and the Front is nine. The gemm-versus-peak gap is deliberately NOT an item: the
step now runs at the rate the kernel gives, 30-39 TFLOP/s, and the rest of the distance
to the ~70 TFLOP/s peak is a record line
([the record](docs/records/zimage-perf.md), "Lever ledger").]

[Amended 2026-09-08, after the rope-and-norm arc and the attention arc (log.md "Z-Image's
elementwise rows and its attention"): the two Z-Image Front items both shipped and moved to
the archive, the norm-with-scale area item shipped with them, and ONE item is promoted into
the gap of two, a Metal-4 tensor-op attention kernel. The Front is eight. The promotion is
the same rank the two it replaces held, below every decode lever on the three design-target
checkpoints, because images are not a tok/s target. Two things did NOT become items and the
reason is the intake rule rather than an oversight: `attn.qknorm` at ~0.5 s per image is a
record line, and the remaining distance from the gemms' 30-39 TFLOP/s to the ~70 peak is
still a record line. Triage of the Z-Image items: every one of them is dated 2026-09-07 or
later, so none is near the 30-day line. The merged profiler pass then repriced every image
row and RE-RANKED them, which is why the annotations below carry new numbers: the VAE conv
path is now the largest lever on the graph at 3.7-4.2 s per image, the SwiGLU f32 store is
second at 2.6 s, the Front's attention kernel third at 2.4 s, and a new unpriced item holds
the gemm fusion at ~2 s. The Front entry stays at position 6 rather than moving up, because
the two rows above it are area items by choice: the VAE is a whole conv path and the SwiGLU
store is a precision change the gate has to arbitrate, while the attention kernel is the one
of the three that is a bounded piece of kernel work. Taking every priced row puts a step at
~1.25 s and a render at ~11.5 s against 2.15 and 22.4
([the record](docs/records/zimage-perf.md), "Lever ledger").]

[Amended 2026-09-08, evening, after the VAE conv, tensor-op attention and SwiGLU store arcs
(log.md "Z-Image's VAE on a direct conv kernel and its attention on the tensor units"): the
Front's attention kernel shipped (e5d9775) and moved to the archive, the VAE conv path area
item shipped with it (a763c61), and the SwiGLU f32-store item is RETIRED to the archive
under "Retired: Image generation", its basis having been the profiler's pool eviction and
the built bf16 store measuring parity (decisions.md "The bf16 SwiGLU store is REFUTED").
ONE item is promoted into the gap and it is an instrument rather than a lever: a
`powermetrics` trace across a 1024x1024 run, because the clean figures on e5d9775 read
1.35 s on the first step rising to 2.0-2.1 s by step 8, a 55% ramp where it was 20%, and
until that is read no image lever has a ceiling at the plateau. Same rank as the item it
replaces, below every decode lever, images not being a tok/s target. The Front is eight.
Two Z-Image items carry fresh dated lines because their basis changed: the gemm fusion
(the four gemms are the whole large bucket now, and the microbench prices it) and the
elementwise tail (bounded by the residual at ~0.1-0.3 s a step). Not items, by the intake
rule: the VAE mid-block attention at ~0.1 s per image and the step-count question are
record lines ([the record](docs/records/zimage-perf.md), "Lever ledger").]

[Amended 2026-09-08, evening, later: the power-envelope instrument promoted an hour earlier
is READ and its item moved to the archive; the Front is seven and nothing was promoted into
the gap. The ramp is a hardware CLOCK LIMITER, not a power cap and not OS thermal pressure:
1620 MHz at 86-89 W for the first three 1024x1024 steps, 1100-1160 MHz at 33-36 W by step 5,
and 875-1016 MHz at 22-29 W by step 20 of a 24-step run, with the GPU 96-100% active, the
driver requesting the top P-state on every sample and thermal pressure Nominal throughout.
Power falls with the clock rather than holding a ceiling, which is what rules out a power cap,
and a 512x512 run never reaches it. So an image kernel row is worth its full-clock
milliseconds on the first three steps and its energy per unit of work at the plateau, which
is why the two Z-Image annotations below now say their value there is bytes saved and not
milliseconds. No lever is promoted on the strength of it: what it changed is how the rows are
priced, not their rank ([the record](docs/records/zimage-perf.md), "The power envelope read").]

[Amended 2026-09-21, after the Qwen-Image 2.1 text-to-image arc (log.md "Qwen-Image 2.1
renders from `xwen image`"): two items are promoted into the two free places and nothing is
demoted, so the Front is ten and FULL. Both are already in flight, which is why they sit at
9 and 10 and not where a waiting user would otherwise rank: the serve route for the model,
and the direct-conv arm for its VAE decode, which is the largest stage, the whole memory
peak and the gate on the native size. Four more items from the arc are area items under
"Image generation": the 2048x2048 size, the owed time-per-image figure, editing and the
GUI. The next promotion has to demote something.]

[Amended 2026-09-21, evening, after the serve route and the direct-conv VAE arm (log.md
"Qwen-Image 2.1 is served, and its VAE decodes on the direct conv"): both Front items from
the morning shipped (3ccb17b, 1e028be) and moved to the archive whole. ONE item is promoted
into the gap of two, the time-per-image figure, which was waiting on the direct-conv arm so
as not to be quoted twice and is now the next actionable step for the model; it is a
`[small]` chore and ranks last, below every lever. The Front is nine and the tenth place is
left empty on purpose. Considered for it and not promoted: the 2048x2048 size, which is
unpriced until its step phase is measured and is the figure item's natural successor, and
the Z-Image load transient, a measured admission gap of about 8 GB that has not yet failed
a run. Editing (plan Phase 5) is the owner's next feature and is an arc to open, not a
lever to rank.]

[Amended 2026-10-25, after the Flint correctness arc
(log.md "Flint runs and passes parity against llama.cpp Metal"): Flint is a design target
as of today and its kernel arc takes the empty tenth place, ranked second. Nothing is demoted. It ranks below the drafting
retune, which is a measured loss on a shipped default, and above every other lever,
because Flint's decode runs at roughly a third of the 35B-A3B's class on an f32 attention
the arc built as an oracle, and the owner has just admitted it as a target. Three Flint
items enter the area sections and not the Front: the prefill precision gap and the
long-context memory, which the kernel arc is expected to move and should be re-priced
after it, and the serve tool-call parser.]

[Amended 2026-10-26, after the Flint kernel arc (log.md "Flint's attention and MoE glue run
on Metal kernels, and long prompts fit"): the item at 2 shipped everything but its last
step, so its closed part moved to the archive and the remainder, the pinned bench, holds
place 2 as its own `[small]` item. It keeps the rank because Flint is a target with no
figure and the bench is what ranks every next Flint lever; it waits on high power mode,
which the machine was not in that day. The long-context memory item shipped with the arc
(23fcd68) and moved to the archive. Recursive's Q4_1 file enters "Parity, provenance and
tooling" because the owner asked about it. The Front is ten.]

[Amended 2026-10-26, later, after the Flint bench and profile (log.md "Flint's first
figures: 122.7-134.1 tok/s decode, 2817-2891 prefill at 3654"): the pinned bench at 2
shipped and moved to the archive. The profile that followed it priced five levers, and
they enter the area sections: two prefill glue fixes as one item under "Prefill
performance" and three decode fusions under "Decode performance". The prefill item takes
the free place at 2, because it is two small kernels for ~1.5x on a target's 3.6k prefill
and one of them is worth ~15% on every MoE checkpoint. The decode fusions stay in the area
section: the largest is +10-13% and medium work, below the audit and the 35B retune. The
Front is ten.]

[Amended 2026-12-07, after the Qwen4-35B-A3B correctness arc (log.md "Qwen4-35B-A3B runs
at Q8_0 on the qwen4exp path"): Qwen4-35B-A3B is a design target as of today and its perf
arc takes place 2, below the drafting retune, a measured loss on a shipped default, and
above every other lever, because the owner is waiting on it and it has no figure. The
Front was full, so one item is demoted: Flint prefill's two glue fixes, which held the
second place. Both of its fixes are in the tree (8ca3ac8, be1c618) and what it still owes
is a rerun figure, a log entry and the archive move, which is bookkeeping and not planned
work. The
area item carries that as a dated line. Three more Qwen4 items enter the area sections:
the BF16 hyper-connection planes under "Decode performance", MTP drafting under
"Drafting", and the correctness follow-up, already in flight, under "Parity, provenance
and tooling". The Front is ten.]

[Amended 2026-12-07, later, after the review round and the follow-up (log.md "Qwen4-35B-A3B's
review findings fixed and its replay gate settled"): the correctness follow-up shipped
whole in 0cd7a8b and moved to the archive. Nothing is promoted or demoted and the Front is
ten. The perf arc at 2 is unblocked, and the follow-up re-priced its first lever by
reading: the fused hyper-connection gate never runs on this checkpoint, so the area item
under it is the whole gate and not its BF16 half. Not items, by the intake rule, and in
the record's "Not taken now": a context above 262,144, `reasoning` as a list of parts,
Flint's tool-call floats, llama.cpp's ids for literal marker text, and a wrong-selection
bracket for the indexer.]

[Amended 2026-12-07, evening, after the Qwen4-35B-A3B perf baseline
(log.md "Qwen4-35B-A3B's first figures"): the figures item at 2 shipped and moved to the
archive. Its profile priced nine levers and refuted two
(decisions.md "The Q8_0 head and a per-checkpoint prefill chunk are REFUTED as levers").
The fused hyper-connection gate takes place 2,
estimated at +24-30% of decode and in flight. MTP drafting is promoted to 3, the largest
estimate on the model at +35-50% now that a sidecar from Qwen's 12-07 weights exists, and
the joules instrument is demoted to make room, images not being a tok/s target. The
prefill attention row is the flash-kernel item already at 9 and carries a dated line.
Three more rows enter the area sections: the candle f32 gemms and the strided copies
under "Prefill performance" and three low-occupancy kernels under "Decode performance".
Three rows carry only an upper bound and are record lines, not items. The Front is ten.]

[Amended 2026-12-07, night, after the fused hyper-connection gate on Qwen4-35B-A3B
(log.md "Qwen4-35B-A3B's fused hyper-connection gate"): the gate item at 2 shipped at
+10.7% of decode, under its +24-30% estimate, and moved to the archive. Its prefill half
did not ship and is a dated line on the candle-gemm item under "Prefill performance".
MTP drafting moves up to 2, its sidecar now ggml-org's alone by the owner's decision
(decisions.md "The MTP sidecar comes from ggml-org and from nowhere else"). The three
low-occupancy decode kernels are promoted to 3, the next measured decode row on the
model. The Front is ten.]

[Amended 2026-12-07, late, after the router by counting and the Q8_0 row-group gather
(log.md "The MoE router by counting and a Q8_0 row-group gather"): the low-occupancy
kernels item at 3 shipped in part, +2.5% of decode on Qwen4-35B-A3B by paired A/B, and
moved to the archive. Its remainder is a new area item, folding the router projection
into the shared-expert kernel, estimated at 1.5% and not promoted: plain decode on the
model is near what small kernel work gives and MTP drafting at 2 is the lever. Nothing
is promoted into the freed place. The Front is nine.]

[Amended 2026-12-08, after prefill attention moved to a tensor kernel on the qwen4exp
checkpoints (log.md "Qwen4 prefill attention on a Metal-4 tensor kernel"): the flash
kernel item at 8 shipped in part, +10.0% of prefill at 3851 tokens on Qwen4-35B-A3B
rising to +33.1% at 65k by paired A/B, and moved to the archive. Its remainder keeps
place 8 under a new title: the 3.6 and 3.8 graphs share the block and stay on steel
until their parity gate runs. The candle-gemm item under "Prefill performance" carries
a dated line on how its precision study has to be graded. The Front is nine.]

[Amended 2026-12-08, later, after the split-activation gemm and the two prefill folds
on Qwen4-35B-A3B (log.md "Qwen4 prefill: a split-activation gemm for the BF16
hyper-connection planes and two exact folds"): two area items under "Prefill
performance" closed and moved to the archive. The strided copies and broadcast
multiplies shipped as two bitwise folds at +4.9 to +6.7% of prefill at 3851 tokens,
over their +4.5% estimate. The candle f32 gemms shipped in part at +1.9 to +2.9%: the
+7% estimate was a misattributed profile row, and what is left on candle, the router
projection and the small GDN gemm, is about 1.6% and exact on purpose, so it is a
record line and not an item. The hyper-connection traffic item at 6 carries a dated
line with this model's price. Nothing is promoted. The Front is nine.]

[Amended 2026-12-08, evening, after the mix moved into the up gemm's kernel (log.md
"Qwen4 prefill: the hyper-connection mix in the up gemm's kernel, +1.6% at 3851 tokens,
bitwise, and the prefill ledger closed"): the hyper-connection traffic item at 6 shipped
in two folds, +1.8 to +2.6% and +1.1 to +2.0% of prefill at 3851 tokens on
Qwen4-35B-A3B, and moved to the archive. Its remainders are under the 1.5% stop rule and
are record lines. The prefill ledger for Qwen4-35B-A3B is closed. MTP drafting at 2 is
the next live item and ggml-org's re-converted sidecar is out. Nothing is promoted into
the freed place. The Front is eight.]

[Amended 2026-12-12, after prefill round 2 on Qwen4-35B-A3B (log.md "Qwen4 prefill round
2: a 4096 chunk below 16,384 tokens and the z projection behind the scan, +9.5% at 3851
tokens"): the closed prefill ledger was reopened on an outside estimate and two levers
shipped, +9.5% together at 3851 tokens. One item comes out of it and is promoted to 6,
the wide chunk on Flash-Next, which read +7 to +11% with no valid quad; the Front had
room, so nothing is demoted. The expert gemm item at 5 carries a dated line with this
checkpoint's padding figures. The Front is nine.]

[Amended 2026-12-12, later, after the MTP drafting arc on Qwen4-35B-A3B (log.md
"Qwen4-35B-A3B drafts by default with its MTP head"): the MTP item at 2 shipped and moved
to the archive. It read +10.6 to +19.6% on the short fixtures and +0.6% at worst over
twenty prompts, under its +35-50% estimate. Two items come out of the arc and take
places 2 and 3, so the Front is ten and FULL and the next promotion demotes something.
DFlash2's first step takes the vacated place because the owner approved it and it is an
hour that decides a whole arc. The pause controller ranks third as a measured loss on a
shipped default, Qwen3.8-27B's, like the item at 1. Not items, by the intake rule, and
in the record's "Priced and not shipped" and "Not taken now": rollback by handle (under
1%), the PLE read as steps, a cache image for the head and the hub's edge cases. Triage
of "Drafting": the two older MTP items and the Flash-Next drafter item carry fresh dated
lines; the DFlash sync item and the 35B retune were not re-read by this arc, the 3.6
files not being cached.]

[Amended 2026-12-12, later still, after the default-on flip was reverted (log.md
"Qwen4-35B-A3B drafting is off by default again"): the archived MTP item's default did
not hold. Greedy it reads at or above plain; at the default sampling with thinking on
it reads below plain on twelve of seventeen valid prompts, -14.5% at worst, and pays
only on code with thinking off. No item is
reopened: what would bring the default back is the pause controller item at 3, which
carries the sampled evidence in a dated line, and a sampled reading over the wide set.
The Front order is unchanged and it is still ten.]

[Amended 2026-12-12, after the high-context research (log.md "Qwen4-35B-A3B at high
context"): two items entered "Prefill performance", the sparse gate for Qwen4-35B-A3B
and the indexer's score as one kernel. Neither was promoted. Each one's next step is a
measurement of a few minutes that decides whether there is a lever, and the Front is
full at ten with nothing on it that either would outrank before that measurement.]

1. **Drafting reads below plain on the 35B-A3B after the router gemv** (Drafting, measured): the default path of the 35B loses 8% at 1k tokens deepening to 37% at 16k, and 4% on a 256-token code prompt, in two independent measurements; the retune sweep either refits `p_min`/depth or flips the default off, and either way is worth more than any entry below
2. **DFlash2 as a second drafter for Qwen4-35B-A3B: phase 0b, its acceptance on llama.cpp** (Drafting, unpriced): the owner approved evaluating it after MTP; outside figures put it level with MTP on Apple hardware (1.54-1.60x against 1.55x) and a cycle model with the verify costs measured here says 1.47x against 1.46x on code, so an hour of llama-server on the pinned checkout decides whether any xwen code is written; it needs a GGUF first, and two owner decisions on where that comes from
3. **The auto-pause controller pauses rounds that pay** (Drafting, measured): on Qwen3.8-27B margin 0 over the shipped 1.0 reads +6.9% on chat and -0.9% on code, and its code prompt reads +21 to +23% over plain with 129 of 171 rounds paused where perf-state records +44%; Qwen4-35B-A3B was moved to margin 0 instead of fixed, three of its prompts are 2 to 4 points faster with the controller on, and under sampling margin 0 lets a prompt lose 14.5% with no round paused while margin 1.0 holds the loss to 4% and gives up 4 to 8 points where drafting pays, which is what took its default away
4. **Threadgroup-count-against-bytes audit of every decode dispatch** (Decode performance, unpriced): the instrument that would have found the router gemv (+10.3% on the 35B, +4.8% on Flash-Next); occupancy is the third decode cost class and nothing else names the next lever
5. **Hyper-connection carrier: 672 dispatches/token (35% of all launches), the largest population** (Decode performance, measured): (e) the 8-token decode tail after a ragged prefill read 47.9-52.1 tok/s fused against 55.4-57.6 split, all nine pairs, no valid recheck: a possible ~10% regression on the default path; (a) is a further -96 dispatches, +2%
6. **Expert gemm efficiency: 14-43% of wall, bracketed by two in-situ A/Bs** (Prefill performance, measured): prefill runs at ~45% of its ~2500 tok/s gemm-only ceiling and 38% of its wall is unpriced; pricing it is an hour and decides the second prefill lever
7. **Flash-Next at a 4096-token prefill chunk below 16,384 tokens** (Prefill performance, measured): +7.2 to +10.7% of prefill at 3851 tokens on the default checkpoint, all six wide runs ahead and no valid quad, for 5.1 GB more peak; a quiet session with the swap watched settles it and the 16k row, and the change is one registry arm
8. **Reduce candle's CPU-side locking per dispatch** (Research candidates, measured): 1740 dispatches x 2.4 us is ~4.2 ms of a 19-21 ms token and it attacks the floor every fusion here buys against; the first step is a cheap CPU-vs-wall read
9. **The 3.6 and 3.8 graphs still prefill attention on candle's steel kernel with a materialized mask** (Prefill performance, measured): attention is 77-81% of the 35B's 128k prefill (156-161 s of 200) on steel, and the head-256 tensor kernel that replaces it shipped for the qwen4exp checkpoints at +10% to +33% of prefill; opening it is one predicate plus the parity gate with the 3.6 files cached
10. **A time-per-image figure for Qwen-Image 2.1** (Image generation, small): perf-state.md has the section and no figure, every timing so far being low power mode on an unpinned build; the owner is rendering with the model, the direct-conv arm it waited on landed in 1e028be, and an hour with a pinned binary settles how much of the 5.3-6.1 s a step at 1024x1024 is the power mode

## Decode performance

- [ ] [unpriced] **Fold the MoE router projection into the fused shared-expert kernel at decode.**
  The router gemv is one launch a layer over the 2 MB `ffn_gate_inp` plane, and
  `kernel_moe_shexp_gate_up` already reads the same input row in the next launch.
  Folding the first into the second removes 40 launches a token on Qwen4-35B-A3B.
  Estimated at about 1.5% of decode there, from the 1.85 us launch price and the gemv's
  own time, not measured; against a bytes-only ceiling of 141-148 tok/s. Not bitwise:
  the router logits would be summed in the shared-expert kernel's order, on a checkpoint
  where a near-tie router flip moves logits by 2, so it is graded by the replay gate and
  wants its own switch. Shared with Flash-Next, the 35B-A3B and Flint (ungated variant).
  The two launch-geometry attempts on the shared-expert kernel showed no measurable gain
  (decisions.md "Refuted on Qwen4-35B-A3B: three decode launch-geometry changes").
  [Record](docs/records/qwen4-35b-decode-kernels.md), "Priced, not built".
  From: Qwen4-35B-A3B decode kernels (2026-12-07).

- [ ] [measured] **One Flint decode kernel for the q/k norms, rope, the casts and the K/V cache write.**
  Today each attention layer runs 7 small dispatches between the projections and the
  attention (6 on the NoPE layers): q_norm, k_norm, rope q, rope k or the k cast, the v
  cast, and two `copy2d_f16` slot writes, most of them one threadgroup. One kernel for all
  of it, which is Kapitsa's `flint_attn_d2` without the attention, removes ~294 dispatches
  of the 1161 per token. Extend `rope.metal`'s f16-store rope with a per-head RMS pre-norm
  and give it the slot offset of the capacity or ring view. Estimated +10-13% decode
  (-0.7 to -0.9 ms of a 7.4 ms token), +6-8% without the cache write. The dispatch count
  and the 2.3-3.0 µs per dispatch are measured; the gain is the product, an estimate.
  [Record](docs/records/flint-profile.md), "Ranked fruit".
  From: Flint profile (2026-10-26).

- [ ] [measured] **A fused QKV q8 gemv for Flint with the input RMSNorm folded in.**
  Flint's q, k and v are three q8 gemvs after a one-threadgroup attn_norm, 147 dispatches
  per token. One multi-plane gemv that normalizes its input, generalizing
  `kernel_moe_shexp_gate_up_ungated`, is Kapitsa's first step. Estimated +5-6% decode
  (-0.35 to -0.45 ms), from the measured count and per-dispatch cost.
  [Record](docs/records/flint-profile.md), "Ranked fruit".
  From: Flint profile (2026-10-26).

- [ ] [measured] **Fold Flint's residual adds into the o-proj and MoE epilogue stores, and ffn_norm into the router input.**
  98 `badd_f32` and 98 outer `rmsnorm_f32` per token, one threadgroup each. Folding the add
  into the stores (Kapitsa steps 3-4) is medium work; a fused add-plus-RMSNorm kernel is
  the small version, and it applies to the Qwen graphs too. Estimated +3-6% decode (-0.2 to
  -0.45 ms), from the measured count and per-dispatch cost.
  [Record](docs/records/flint-profile.md), "Ranked fruit".
  From: Flint profile (2026-10-26).

- [ ] [measured] **Hyper-connection carrier: 672 dispatches/token (35% of all launches), the largest
   population.** 7 per gate (norm, inject head — separate on the decode split arm —,
   down gemv, silu-quarter, up gemv, mix, write) × 96 gates. A fused norm+head+down
   is −192 (≈ −0.8 ms, +4%); folding the write into the mix or the next norm is −96
   (+2%); a single-kernel gate would approach −480 (≈ −1.9 ms, +10%). Bytes are 0.69
   GB (1.2 ms) and already near rate. UNPRICED in situ; the P3 ledger's own hc
   follow-ups are folded in as (f).
   **DONE, same day (dd50397): −384, not −192 — `kernel_hc_gate_down` and
   `kernel_hc_gate_up_mix` take 7 dispatches per gate to 3, 672 → 288 per token; decode
   47.0 → 51.2 median (+9%) against a +7.8% prediction, replay check PASS.**
   [Record](docs/records/fused-hc-gate.md). Still open here — (a) to (d) inline, then
   (e) and (f) below.
   (a) The write folded into the next gate's norm, −96 (the carrier must still be
   materialized for the next write);
   (b) `HC_GATE_ROWS_PER_TG` = 8 and kernel A's register shape are UNSWEPT — 4 and 16
   are one-constant A/Bs, and a silent spill would show only as tok/s; (c) the tail
   mixer's two launches; (d) provenance: schema v10 records `hc_gate` but no reader
   (`tests/parity.rs`, `parity-gate.ts`) enforces it, because no graded checkpoint has a
   hyper-connection — pin it when a qwen4exp tier exists (Codex review).
   (e) **NEW 2026-09-06, unexplained, from that same run and still open:** the 8-token
   decode tail after each ragged prefill read LOWER on every fused arm (47.9-52.1 tok/s)
   than on every split arm (55.4-57.6), all nine pairs, with no valid recheck yet. Open
   question: whether a fused-gate prefill leaves the first decode steps slower.
   [Record](docs/records/hc-gate-ragged-and-probe-decode.md).
   (f) An in-place `hc_write` FMA would drop a full-carrier write per layer-pair; and the
   two Q8_0 decode gemms still take `QMatMul`, which has no `mv_ext` plane at the `hc.rs`
   qlinear site (gguf.rs:1631-1648) — SCREENED 2026-09-05, no route changed.
  From: Flash-Next perf ledger, re-ranked from the measured budgets (2026-09-05, step 4).

- [ ] [measured] **MoE FFN: 576 dispatches/token (30%).** 12 per layer; the glue is already fused and
   the dual gate|up kernel is refuted (decisions.md `XWEN_MOE_DUAL`), so what is left
   is shape-level: the router is already one projection plus one fused kernel, so
   folding the projection in is −1/layer; shexp's four dispatches as one is −3/layer →
   −192 ≈ −0.8 ms, +3.6%. Item (15) of the archived P3 ledger.
   **The budget refinement it produced re-ranks every fusion candidate in this ledger**
   (decisions.md "Ceilings"): price a fusion candidate at (launches removed × ~4 µs) ONLY when its
   launches carry under ~2 MB AND sit on the dependent chain — the shared expert's cost
   was its BYTES, and the hc gate qualified where this one did not.
   Still open on this item: (a) `MOE_SHEXP_ROWS_PER_TG` (4) and
   the 128-thread shape are UNSWEPT one-constant A/Bs, and a bad shape would show only as
   tok/s; (b) the `moe_shexp` provenance label is written from the env predicate rather
   than from observed execution, so it records intent; the one-time "moe: shared expert
   fused|classic at N token(s)" host line is what a bench must read instead.
   (c) On (b), the fix worth
   making (Qwen review, 2026-09-06): record the label from OBSERVED execution, an
   AtomicBool on `MoeBlock` set when the fused tail actually dispatches (same for
   `router_mv` and `hc_gate`), read by logits-dump after its forwards; today a dump
   is stamped "fused" and satisfies the gate's pin even when `project()` returned
   None and the classic chain ran. Numerics are unaffected (classic is correct); the gap
   is measurement validity. Unstarted.
   (d) The remaining MoE decode lever is the glue kernels themselves (router kernel and
   epilogue: tiny bytes, on the chain), which the refined rule keeps in the launch-count
   class. The router gemv was the other candidate here — an occupancy item, not a
   launch-count one — and it landed the same day.
  From: Flash-Next perf ledger, re-ranked from the measured budgets (2026-09-05, step 4).

- [ ] [unpriced] **Threadgroup-count-against-bytes audit of every decode dispatch.**
  The router projection was invisible to both instruments
  this project has (the probe reads zero on a stage that overlaps itself, and the byte
  budget put it at 4% of a token's bytes) and it was worth +10%. Occupancy is a third
  class of decode cost beside bytes and launch gaps (decisions.md "Ceilings"), and the
  mechanical way to find the rest of it is to list each decode dispatch's threadgroup
  count next to the bytes it moves, then flag any plane over ~1 MB running under ~32
  threadgroups. Nothing is named or priced until that list exists.
  2026-10-26: built in scratch for Flint's decode only (records/flint-profile.md "Method");
  its one-threadgroup rows are the norms, adds, casts, slot writes and `kernel_moe_router`.
  The Qwen checkpoints are still unaudited, and the counter was not kept in the tree.
  From: Flash-Next perf ledger, re-ranked from the measured budgets (2026-09-05, step 4).
  Promoted from the item «MoE FFN: 576 dispatches/token (30%)» on 2026-09-06; dated 2026-09-06 there.

- [ ] [measured] **The token-id readback sync (`stack.rs:511`): the host uploaded those ids one line
   earlier.** One drain per token for data that never left the CPU; pass the ids down
   instead. ≈ +0.3 ms, +1.4%, no math change; run the Flash-Next replay check anyway.
   NEW item, unstarted.
   DEMOTED from the Front 2026-09-07 to make room for the Z-Image arc. Kept: +1.4% for a
   change with no new kernel is still the cheapest thing on this ledger per hour spent.
  From: Flash-Next perf ledger, re-ranked from the measured budgets (2026-09-05, step 4).

- [ ] [measured] **GDN: 252 dispatches (13%), the three fusion candidates in the P3 ledger.** At 4 µs
   each −36 is ≈ 0.15 ms (+0.7%), not the +1-2% the 8.41 µs arithmetic gave; the
   three-projection merge (−72) ≈ +1.4% and needs its A/B. Re-priced DOWN.
   DEMOTED from the Front 2026-09-07 to make room for the Z-Image arc. Kept: the +1.4%
   merge is real but it needs an A/B before it is worth an arc's slot.
   The three, none started: conv+silu+state into the scan (−36); gnorm+zgate into
   `out_proj`'s prologue (−36); the three Q8_0 projections (`attn_qkv`, `attn_gate`,
   `ssm_out`) as one launch (−72), bandwidth-saturating, so A/B it (`XWEN_MOE_DUAL`).
  From: Flash-Next perf ledger, re-ranked from the measured budgets (2026-09-05, step 4).

- [ ] [measured] **Above the 2048 indexer budget: +165 dispatches** ≈ 0.66 ms at 4 µs, most of the
   remaining ~1 ms/step of the closed cliff; **the QSA scores tail** (5 elementwise
   dispatches × 12 layers feeding `qsa_select`, absorbable) is another 60 ≈ 0.24 ms.
   Folded in 2026-09-06, two candidates for the QSA tail that were their own items: a
   device partial-top-k for the selection (host `arg_sort` today, D16's stated P3 kernel),
   and a cooperative 256-thread threshold walk in `kernel_qsa_select` (serial on thread 0
   today; at most ~1 ms/step in the whole above-budget path, so bench the kernel's share
   first).
   DEMOTED from the Front 2026-09-07 to make room for the Z-Image arc. Kept, not
   retired: ~+4% at every context past 2048 tokens is still the largest of the three
   demoted gains, and it is the one to promote back first.
   2026-12-12: on Qwen4-35B-A3B the above-budget decode cost grows 0.94 ms a token from
   3851 to 131k, the indexer's score and its one-threadgroup select; a select over
   several threadgroups is priced by arithmetic only, so it stays a candidate here.
   [Record](docs/records/qwen4-35b-high-context-cost.md), "Not taken now".
  From: Flash-Next perf ledger, re-ranked from the measured budgets (2026-09-05, step 4).

- [ ] [small] **PLE decode tail on device** (P3 (5)(b)): 0.13 ms of host work against one more
   readback — unpriced, small.
  From: Flash-Next perf ledger, re-ranked from the measured budgets (2026-09-05, step 4).

- [ ] [measured] **Top-k selection still crosses the bus at full vocabulary width.** The draw
  now costs 0.406 ms/token, of which 0.199 ms is the GPU→CPU copy of the 993 KB
  probability row and ~0.11 ms is the CPU streaming top-k. A Metal top-k (or a
  block-wise partial reduction that ships candidates, not the whole row) would
  leave only ~20 values to read back, and most of the 0.199 ms is command-buffer
  sync rather than copy, so the win is a fraction of it — measure before
  building. Pairs with P8; the sampler now has a bench that would show it
  (`cargo test --release sampler_decode_bench -- --ignored --nocapture`).
  Folded in 2026-09-06: the fast path's full-vocabulary device softmax collapses to the
  candidates along with the readback; it was its own item.
  From: Deferred from the sampler-tail pass (2026-07-28).

- [ ] [measured] **The `SampleControl` path still softmaxes on the CPU.** Adjusted draws
  (bans, bias, pull, force, grammar masks) read back raw logits, apply the
  controls, and pay the ~0.35 ms full-vocabulary `expf` pass the unadjusted path
  now avoids. It is the rare path — the default decode loop's control is a no-op
  whenever there is no blacklist, no grammar and no thinking floor — but forced
  reasoning (`--min-think`) and constrained decoding sit on it for entire
  generations. Fixable by applying the controls in probability space with a
  sparse renormalization (`p *= exp(delta/T)`, `p_pulled = p^(1-α)·p_max^α`,
  banned → 0, adjusting the total by the delta rather than resumming), which is
  exact for everything except `force` on a token whose probability underflowed —
  and `force` can short-circuit. Unmeasured against real control-heavy runs.
  TRIAGED 2026-09-07: kept, and this arc gave it a second class of user. Constrained
  decoding now runs on the Qwen3 vocabulary too, one JSON-schema reply per request paying
  this pass over 151936 logits on a checkpoint whose plain token is ~16 ms.
  From: Deferred from the sampler-tail pass (2026-07-28).

- [ ] [measured] **Flash-Next decode is bimodal round over round.**
  **NEW 2026-08-29, and nobody knows
  why.** Across four interleaved rounds at fixed settings the shipped arm reads
  44.0 / 42.1 / 44.1 / 42.3 tok/s and the `XWEN_HC_SPLIT_MAX_N=0` arm reads the
  same two-level pattern one step down (34 vs 36). It is not thermal drift (it
  alternates rather than decays), not the split path (both arms do it), and not
  contention as far as the runs could tell — one classic-arm outlier (34.1 in
  round 4) WAS concurrent unit tests, which is a different and identifiable
  signature. ~4% is enough to swamp a small A/B, so it matters for how the next
  perf change gets graded: until it is understood, quote medians of four or more
  interleaved rounds and never a two-round difference. First places to look: a
  two-state allocator or command-buffer reuse pattern, and per-round residency
  set churn.
  From: Qwen3.8-Flash-Next port (decided 2026-08-25, blocked on release + upstream).
  Promoted from the item «Port Qwen3.8-Flash-Next» on 2026-09-06; dated 2026-08-29 there.

- [ ] [small] **Re-profile the `ple` +3.2 ms above-budget term now that the QSA syncs are gone.**
  The earlier stack profile put `ple` +3.2 ms above budget and called it possible
  bleed from the adjacent syncs; those syncs are gone, so re-profile (rank only) to
  see whether the term went with them.
  From: Deferred from the prefill-chunk pass (2026-08-30).
  Promoted from the item «Decode on Flash-Next steps down ~11 ms/token the moment the context crosses the 2048-token QSA budget, then slopes gently» on 2026-09-06; dated 2026-08-30 there.

## Prefill performance

- [ ] [measured] **The Mask/Sparse gate at 49,152 keys is too low for Qwen4-35B-A3B.**
  `QSA_SPARSE_MIN_KV_DEFAULT` is Flash-Next's fit from when attention ran on steel. On
  this checkpoint, with `XWEN_QSA_SPARSE_MIN_KV` raised so the mask route runs
  everywhere, the 32.8k to 65.5k stretch of a prefill takes 10% less time in three
  adjacent pairs (22.7, 22.3 and 27.2 s against 25.3, 24.8 and 30.3), which is 6 to 7%
  of a 65k prefill against the 1768 tok/s row in docs/perf-state.md, and peak footprint
  is 12 to 13 GB against 16 to 19. From 65.5k to 131k it reads level to 11% faster on
  runs that were not adjacent. Below 32k tiles cost +41%; 32.8k to 47.8k is level.
  Not moved yet: decode straight after a mask-everywhere prefill read slower in four of
  four runs (69.2 to 76.0 tok/s over 8 tokens at 65k against 81 to 83, 64.9 over 64
  tokens at 131k against 74.8 to 76.9), and the decode path is the same code.
  Next, on a pinned binary: (1) ABBA at 65k with 192 decoded tokens, the default
  against `XWEN_QSA_SPARSE_MIN_KV=100000000`, to confirm or dismiss the decode reading;
  (2) ABBA at 65k and at 131k for the prefill figure; (3) a per-checkpoint gate, with
  Flash-Next keeping its own, which was fitted to its memory. Entry: `qsa_sparse_min_kv`
  in src/ops/mod.rs and its read in src/qwen4exp/indexer.rs. The constant also sets the
  chunk taper's ceiling (src/config.rs), the deep-span drain (src/model.rs) and a serve
  check, so a per-checkpoint value has those readers too. Risk: nothing above 3851
  tokens is compared with the oracle on either route.
  [Record](docs/records/qwen4-35b-high-context-cost.md), "The sparse gate, measured".
  From: Qwen4-35B-A3B high-context cost (2026-12-12).

- [ ] [measured] **The QSA indexer's score as one kernel, at prefill and at decode, on Qwen4-35B-A3B.**
  The indexer writes a `[4n, B]` f32 product, its relu, three adds and a scale as
  separate planes, then the select kernel writes the `[n, cache]` f32 mask: 6 to 7 GB of
  traffic a QSA layer per chunk at 131k by arithmetic, for 5 ms of FLOPs. Serialized,
  the stage is 36 s of a 185 s profiled prefill at 131k; the duplicate-dispatch probe
  reads +1.6 s for the score. So its share of the prefill slowdown there is between 8
  and 40%, and a fused score (the gemm with relu and the head sum as its epilogue) is
  worth +7 to +35% of the 1271 tok/s at 131k, estimated, the probe pointing at the low
  end. At decode the 0.94 ms a token between 3851 and 131k (82.8 to 76.8 tok/s,
  measured) is about 90% this stage by profile; one launch for the score and a wider
  select are estimated at +5% at 131k and +2% at 65k.
  Next: `XWEN_DUP_STAGE=qsa_score,qsa_mask XWEN_DUP_REPS=3` at 65k against an adjacent
  base, about three minutes, to settle the share before any kernel is written. Entry:
  `Indexer` scoring in src/qwen4exp/indexer.rs and src/ops/qsa_select.metal.
  Risks: the selection is bit for bit against the host reference and ties are ordinary,
  so the head sum keeps `(h0 + h2) + (h1 + h3)` and the gemm stays f32; a half-staged
  gemm changes which blocks are kept and is a model-math change. Flash-Next shares the
  code and was not measured.
  [Record](docs/records/qwen4-35b-high-context-cost.md), "What would shrink it".
  From: Qwen4-35B-A3B high-context cost (2026-12-12).

- [ ] [measured] **Flint prefill's two glue fixes: the MoE combine's geometry and the attention transposes.**
  At 3654 tokens the prefill is 1.28 s, and the serialized prices (which match the wall at
  prefill) put two glue kernels at a third of it. (a) `kernel_moe_combine_rescale` takes
  247 ms, 18.8%: to mirror candle's `sum(1)` bitwise it launches one threadgroup of 4
  threads per output element, 3.74 M of them, and takes 2.6 ms a call to move ~0.25 ms of
  traffic. Many outputs per threadgroup (say 64 by 4 lanes, quad reduce), graded on
  tolerance since the `needs_rescale` branch is already off the strict tier; estimated
  -17% wall at 3.7k and -9% at 38k, and the 35B-class file pays the same 16% of its 4k
  prefill. `src/ops/combine.metal`, `run_combine` in `src/ops/dispatch.rs`. (b) The
  `transpose(0,1).contiguous()` copies of q, k, v and the output in `FlintAttn::forward`
  take 227 ms, 17.4%; Qwen's `ops::permute_01` and `ops::permute_01_f16` (which folds the
  v cast) replace them as-is, bitwise per the attention glue tests, for an estimated -15%
  at 3.7k and -8% at 38k. Together ~1.28 s to ~0.85 s. The kernel prices are measured,
  the gains estimates from them.
  2026-12-07: demoted from the Front to make room for Qwen4-35B-A3B. Both fixes are in
  the tree, (a) as 8ca3ac8 and (b) as be1c618, with no rerun figure, log entry or archive
  move yet; that bookkeeping is all this item still owes.
  [Record](docs/records/flint-profile.md), "Prefill anatomy".
  From: Flint profile (2026-10-26).

- [ ] [measured] **Flint's prefill projections are 2-4% off exact per layer, where decode is at 2e-7.**
  Layer 0's dense SwiGLU reads 3.7e-2 mean per-row relative L2 against an f64 recompute of
  its own input, layer 2's MoE 2.4e-2; the single-row gemv reads ~2e-7, and forcing the
  routed experts to it takes layer 2 to 7.7e-4. The weight tile is staged as f16 and the
  down projections cancel hard. llama.cpp Metal does the same, so the gate cannot see it.
  The candidates are an f32 weight tile or a per-row path for Flint, priced against prefill
  time. The probe is outside the tree, `/tmp/flint-fix-probes/flint_mlp_probe.rs`.
  2026-10-26: unchanged by the kernel arc, which touched attention and the MoE glue and not
  the projection matmuls; still the one known per-layer error on Flint's default path.
  [Record](docs/records/flint-correctness.md), "The prefill precision gap".
  From: Deferred from the Flint correctness arc (2026-10-25).

- [ ] [small] **Flash-Next's >49k prefill rows are stale, and the replay fixtures never
   cross a tier boundary.** Its chunk halves past 49,152 positions (2026-09-17); a hand-run
   A/B that evening proved the output byte-identical across the boundary, but
   `flashnext-replay.ts`'s committed fixtures still stop short of it, and the 65596 and
   131424 rows in perf-state.md were measured at 2048 beside 77 GB of weights against
   today's 93.2. Needs a window with no server resident.
   [Record](docs/records/gpu-working-set.md).
  From: A deep prefill runs out of GPU working set (2026-09-17).

- [ ] [measured] **Expert gemm efficiency: 14-43% of wall, bracketed by two in-situ A/Bs** (amortized
   `mm_id_launch_shape_throughput` at t=2048: gate/up 3.9 ms + down 8.2 ms per layer
   per chunk = 1.44 s at 3851 tokens = 43%; the classic-tile A/B implies ~35%, the
   full-grid A/B ~14%; log "Ceiling diagnosis"). The down plane (Q5_1, about half the
   per-layer time) is the half to attack: a dequant that is not re-done per token tile,
   or an f16-cached expert tile — both unpriced; "dequant-bound" is the 2026-08-30 code
   reading, not a measurement. This item was ranked BELOW the glue on 2026-08-30 on the
   strength of the inflated profiler. Neither the stage profiler (2.2x inflation) nor an
   isolated bench (transfer 0.32-0.82) can price a prefill stage; the duplicate-dispatch
   probe that settled the bracket is built and run, and its design notes are archived.
   The item that remains is the gemm efficiency work itself; the down plane is 44% of the
   expert time, not half.
   **What is next (2026-09-06): price the unpriced 38%.** Nothing names it, and it is the
   size of the expert gemms. Add probe stages for the GDN projections (`attn_qkv`,
   `attn_gate`, `ssm_out`), the full-attention projections and sdpa, the QSA indexer,
   PLE, and lm_head (same `ops::dup` idiom, pure launchers only, never a cache advance),
   run the 3851-token session once, and re-rank this list on the result. Cheap (an hour),
   and it decides whether the second prefill lever is in the gemms or somewhere no one has
   looked. Unstarted.
   Folded in 2026-09-06: the one named gemm-side candidate is BaseRT-M5's shape (arXiv
   2607.00501), gate/up + SiLU kept on the cooperative-tensor accumulators in `mm_id`; the
   gate/up pair was priced at 28-32% of prefill wall by the probe on 2026-09-05.
   2026-12-12, on Qwen4-35B-A3B: a 64-row tile is 0.65 full at chunk 2048 and 0.79 at
   4096, and per computed FLOP the kernel runs 33-35 TFLOP/s against dense's 37-41. Tail
   tiles in a second launch read -1%. Left: 45 ms of a 984 ms forward, 2.5-3.5% at most.
   [Record](docs/records/qwen4-35b-prefill-round2.md), "Routed-expert padding".
  From: Flash-Next perf ledger, re-ranked from the measured budgets (2026-09-05, step 4).

- [ ] [measured] **GDN prefill (`mixer_delta`, ranked 2nd at 20% by the profiler, unpriced).** No
   amortized bench exists for the chunked scan at 2048 rows; build one before
   touching it. PRICED 2026-09-05 by the probe: the GDN kernels are 0.23 s (6.7%), the
   scan alone 0.16 s (4.6%); the projections are outside the probe and make up the rest
   of the profiler's 20%. **MoE glue (router, activation, epilogue) is 0.40 s (11.5%)
   by the same probe and ranks above this item; the shared expert is 0.3% and drops off.**
  From: Flash-Next perf ledger, re-ranked from the measured budgets (2026-09-05, step 4).

- [ ] [measured] **Flash-Next at a 4096-token prefill chunk below 16,384 tokens.**
  Qwen4-35B-A3B takes the wide chunk since ff87aa3 for +7.6% of prefill at 3851 tokens.
  Flash-Next runs the same graph and attention kernel and keeps 2048. Its one reading,
  default against `XWEN_PREFILL_CHUNK=4096` at 3851 tokens with `--max-ctx 8192`: +8.9%,
  +10.7% and +7.2% over three quads, none valid (runs of one arm 2 to 5% apart), all six
  wide runs ahead of all six default. Peak footprint 20.2 to 25.25 GB, which by
  arithmetic leaves 7.6 GB of the 107.5 GiB working set over the 82.53 GB trunk where
  the default leaves 12.7. Swap in use grew 5664 to 8160 MB across the session with no
  failure, and it was stopped there. The 16k row was not read.
  Next: a quiet session with nothing else resident, valid quads at 3851 and at 16k with
  `--max-ctx 32768`, the peak at both, swap sampled per run. Shipping it is a
  `Model::wide_prefill_chunk` arm, which admission prices at its bound (2026-12-12).
  [Record](docs/records/qwen4-35b-prefill-round2.md), "Flash-Next at 4096: measured, not shipped".
  From: Qwen4-35B-A3B prefill round 2 (2026-12-12).

- [ ] [measured] **The 3.6 and 3.8 graphs still prefill attention on candle's steel kernel with a materialized mask.**
  `flash_tc.metal` is the head-256 causal tensor kernel the flash item asked for, and
  since 03325f1 the `qwen4exp` checkpoints prefill on it: +10.0% at 3851 tokens, +21.2%
  at 16k and +33.1% at 65k on Qwen4-35B-A3B by paired A/B, with no per-head f16 mask
  built. The 27B, the 35B-A3B and the 3.8-27B share the attention block and stay on
  steel, where the probe read attention at 156-161 s of the 35B's 200 s 128k prefill
  (77-81%, 2026-09-06). Opening the route is one predicate, `wants_tensor_prefill`.
  What it needs is `bun scripts/parity-gate.ts` on both archs with the files cached,
  the 3.6 files not being in the cache now, and a paired A/B at 4k and 128k. The fused
  sigmoid-gate kernel at the attention gate site that rode with the flash item is
  still unsized (2026-12-08).
  [Record](docs/records/qwen4-35b-prefill-attention.md), "Not taken now".
  From: Qwen4-35B-A3B prefill attention (2026-12-08).

- [ ] [measured] **+350 to +560 µs/token of prefill cost lives OUTSIDE every measured stage, and it
  grows with prompt length.** Per-token wall goes 3023 → 3599 µs between the 880- and
  3851-token fixtures (+576, i.e. the 330.7 → 277.9 tok/s drop), and the four profiled
  stages account for only **+13 µs/token** of that: the dense FFN and DeltaNet non-scan
  per-token rates are flat, and the DeltaNet scan gets *faster* per token with length,
  so it is anti-correlated. Mask + sdpa quadratic growth is real but only ~+69 µs/token
  combined.
  **State it as a range, not +576.** The FFN row of that budget is derived from an
  isolated rate ~7-8% pessimistic against a real forward (the @880 budget sums to 106.8%
  of wall, a physically impossible negative residual), so part of the swing is an
  artifact of that bias. +350 to +560 µs/token is the defensible claim.
  Ruled out by direct measurement at T=512/880/3851: dense FFN, DeltaNet non-scan,
  DeltaNet scan, and the mask+sdpa quadratic terms. NOT ruled out and unattributable
  without new instrumentation: the per-layer RMSNorms (2 × 64 layers = 128 eager
  dispatches per chunk over `[512, 5120]` f32), residual adds, KV-cache appends and
  page-touching as the 537 MB cache fills, embedding + lm_head, Metal buffer-pool
  behaviour across 8 chunks × 64 layers, and command-buffer gaps. Next step is per-layer
  timing inside `model.rs` `run_stack` — in situ, not a synthetic bench. Now the largest
  single unknown in 27B prefill: with the FFN gemm fixed this is a much bigger share of
  what remains, and it is most of why the 4k result (445 tok/s) fell short of the
  profile's 496 upper-bound counterfactual while the 925 result met it.
  ANNOTATION 2026-08-08: **the diagnosis ran; the residual is real (+410-438 µs/token
  reproduced), it is NOT inside any stage (per-stage syncs find only +102.8), and both
  cross-chunk accumulation and command-buffer batching are refuted as its mechanism.**
  [Record](docs/records/27b-prefill-residual.md), decisions.md "Refuted perf directions".
  - **Next step: an instrument that can see INSIDE a chunk.** A barrier/fence counter
    needs either a candle patch or a Metal capture; `XWEN_STACK_PROFILE` cannot separate
    the two surviving hypotheses (intra-chunk barrier storms from buffer-pointer
    recycling, fence-wait pileup) because syncing is what makes the cost disappear.
  - **Second thread, tracked here rather than split out:** the **ffn stage's +42.2
    µs/token of in-stage growth is unexplained**. The dense SwiGLU is length-INDEPENDENT
    per token by construction, so a stage that grows with prompt length under
    serialization is an anomaly on its own terms; the signature is allocator pressure,
    not arithmetic.
  Folded in 2026-09-06: the instrument this item asks for is a candle patch for
  per-resource barrier scoping and dependency-filtered fence waits (`auto_barrier` emits a
  whole-scope barrier, `encoder.rs:104-149`); it was a research candidate of its own.
  From: Deferred from the dense-FFN prefill gemm pass (2026-07-29, P8c).

- [ ] [unpriced] **Q5_1 expert kernels: vendored mv_id decode arm and per-stack use_mm.**
  **2026-08-29 (P3, from D18).** UD-Q4_K_XL carries
  `Q5_1` on `ffn_down_exps` for 43 of 48 layers (the 640-column block-size
  fallback; see docs/qwen4exp-port.md "The 640-column rule"). It RUNS today
  with no code change — decode reaches candle's baked
  `kernel_mul_mv_id_q5_1_f32`, and prefill falls back correctly — so this is
  perf, not correctness, and it is not P2's problem. Three items:
  (a) add a Q5_1 arm to the vendored `mv_id` fast path (`mv_vendored_supported`
  is Q4_K/Q5_K/Q6_K/Q8_0 today, so every Q5_1 decode takes the slower baked
  kernel); (b) add Q5_1 to the vendored two-pass `mm_id` — or give those
  layers a second encode path to candle's baked `kernel_mul_mm_id_q5_1_f32` —
  so the 43 affected layers regain grouped prefill; (c) decide whether
  `FusedExperts::use_mm` should be per-stack instead of all-or-nothing: today
  one unsupported down plane drops that layer's gate and up to per-token
  matvec too, which is the bulk of the cost. Measure before and after.
  **Quantified 2026-08-29 by U7**: prefill is 3.5x behind llama.cpp on this
  file (203.5 vs 713.4 tok/s at 530 tokens), and this is suspect number one.
  Grouped with the rest of the deferred perf work from the P3 ledger, now spread across
  the area sections of this file.
  **(b) SHIPPED 2026-08-29 in 8112733 (D20): a Q5_1 arm in the vendored two-pass
  `mm_id` took prefill 239 → 443 tok/s (1.85x) at a 530-token prompt, the `ffn`
  stage 2887 → 1031 µs/token, and the gap to llama.cpp 3.30x → 1.78x.**
  [Record](docs/records/flash-next-p3-kernels.md).
  **(a) and (c) STAY OPEN**, and (a) did not follow from (b): `mm` is now the
  prefill path for those 43 layers, but **decode still takes candle's baked
  `kernel_mul_mv_id_q5_1_f32`** and did not move at all in the A/B (37.7
  before and after), so a Q5_1 arm in the vendored `mv_id` fast path is still
  unmeasured upside. (c) per-stack `use_mm` matters less now that the mm path
  covers the plane that was forcing the fallback, but the all-or-nothing rule
  is unchanged. Note for whoever benchmarks this: `XWEN_NO_MM_ID=1` is NOT the
  before-arm — it forces mv on all three planes and reads 225 tok/s, below the
  real baseline.
  From: Qwen3.8-Flash-Next port (decided 2026-08-25, blocked on release + upstream).
  Promoted from the item «Port Qwen3.8-Flash-Next» on 2026-09-06; dated 2026-08-29 there.

## Drafting

- [ ] [measured] **The DFlash drafter's per-token cache sync, its unre-derived draft-ctx
   horizon, and the deferred ring-buffer cache.** Adaptation itself finished 2026-07-29 —
   both sidecars load, draft and verify correctly at 85-95% acceptance: 27B +4.8 to
   +6.8% on a code prompt and +1.5 to +7.4% on a chat prompt, 35B-A3B -11.5% and -12.7%;
   `draft_p_min` retuned 0.5 → 0.3, `pause_margin` stays 1.0. [Record](docs/records/dflash-drafting.md), decisions.md "Speculative
   decoding". Those figures predate P9a's K-snapshot fused verify, which made drafting a
   both-checkpoint win and flipped it to opt-out the same day (AGENTS.md "Drafting").
   Original scope: repoint drafter arch check
   (arch `dflash`, decoder arch qwen35/qwen35moe), tap indices from `target_layers`
   metadata, mask_token_id, sliding-window pattern; verify the fc.weight geometry
   (5×hidden / 8×hidden concat). Needs P4's recurrent-state rollback. Re-tune
   auto-pause and draft-ctx horizon for this drafter's cost curve.
   - **(b) The drafter's per-token cache sync costs ~1.2 ms and is what sinks the
     35B.** An arm that can never draft (`--draft-p-min 1.1`, 119/127 rounds paused)
     still decodes at 92.6 tok/s against 105.1 plain — the whole 35B loss, incurred
     before any drafting. Per committed token: `encode` (8-tap concat through a
     [2048, 16384] `fc`) plus six layers of `wk`/`wv` + QK-norm + rope + two
     `slice_set`s, ~14 small Metal dispatches. Dispatch-bound, not FLOP-bound — the
     same disease `kernel_moe_router`/`kernel_moe_epilogue` cured for the MoE block.
     Two independent levers: fuse the inject (one dispatch for all layers' K/V, or at
     least batch the projections), and/or teach the pause controller to DETACH rather
     than pause once it has enough evidence, since a paused drafter still pays this.
     Fixing either would cut what a paused drafter still pays; the flip to opt-out has
     since happened on its own, in P9a.
   (e) retired 2026-09-06 (docs/ledger-archive.md "Retired: Drafting"); (c) shipped
   2026-09-06 with the long-context envelope arc and moved verbatim to the archive under
   this item's own heading — `DEFAULT_DRAFT_CTX` stays 8192, and the re-derivation found
   drafting reading BELOW plain at every length rather than a better horizon
   ([record](docs/records/long-context-envelope.md)). (b) is what stays open here.
  From: Priority order (decided 2026-07-28; P1-P9 shipped by 2026-07-29).

- [ ] [measured] **The auto-pause controller costs 3-6% on a checkpoint it never pauses, and the
  cost is its instrumentation rather than its decisions.** Stage C's margin sweep on the
  3.8-27B made `margin 0` the winner: 35.9 tok/s mean-of-medians against 34.8 at the
  shipped 1.0 (code 37.7 vs 35.7, chat 34.1 vs 33.9; reps tight enough to be
  non-overlapping). Pausing does not explain it — BOTH arms recorded ZERO paused rounds.
  The mechanism is `PauseController`'s forced-plain cadence: with `margin > 0` it spends a
  round decoding plain every `FORCE_PLAIN_EVERY` (32, and every `WARMUP_FORCE_PLAIN_EVERY`
  = 4 until the plain warm-up is met) purely to keep `ema_plain_ms` from going stale, and
  a forced-plain round commits one token where a drafting round commits about four. In a
  128-token run of ~40 rounds that is roughly three rounds' worth of speedup spent on
  measurement, which is the size of the observed gap.
  NOT fixed by setting the margin to 0: that is one shared value at three sites, only the
  3.8's stage 2 was run, decisions.md records the controller earning its keep on the 3.6
  pair, and the depth-8 probe arm (34-80 rounds paused, drafting reduced to +2%) shows the
  safety net still catching real cases. Two real fixes, either of which keeps the
  controller and stops paying a whole round for its baseline: derive `ema_plain_ms` from
  the verify forward, which already decodes a known number of positions and could yield a
  per-token cost without a dedicated round; or make the cadence adaptive — back the forced
  plain round off geometrically while the speculative margin is wide, the way the paused
  state already backs off its probes. Wants a 3.6 stage-2 re-run alongside, so the shared
  constant moves on evidence from every checkpoint it governs rather than one.
  2026-12-12: kept. The margin is per checkpoint now and 0 on Qwen4-35B-A3B; the decisions
  half of the controller is its own item below, "The auto-pause controller pauses rounds
  that pay", and the two want one redesign.
  From: Deferred from the MTP drafting arc (2026-08-15, stages B and C).

- [ ] [unpriced] **The MTP head cannot follow a rewind, so a serve conversation that rewinds stops
  speculating until it prefills from zero.** The head's row at position `p` is built from
  the target's post-final-norm hidden at `p - 1`, and the head keeps exactly one such
  hidden — the carry, for the position it currently ends at. `sync_drafter_to(pos)` on a
  rewind therefore has no hidden to build row `pos` from, so `MtpDrafter::truncate` drops
  the head to zero rather than resume on another position's hidden. The DFlash drafter
  keeps its rows across the same rewind, because each of ITS rows is a function of that
  position's taps alone. Cost: every intra-slot rewind (engine.rs `sync_drafter_to` call
  sites, batch.rs's two) costs speculation for the rest of that conversation — unmeasured,
  and it does not arise at all on the one-shot CLI path. Three ways out, cheapest first:
  keep the last N hiddens and accept rewinds that land inside that window; keep the whole
  hidden history on device (`draft_ctx x hidden x 4` = 168 MB at the default 8192 on the
  27B, which is 40x the head's own 4 KiB/token KV and is why it was not done now); or
  recover the hidden by re-running the target's last committed token, which costs one
  decode step per rewind but no memory. Decide with a measurement of how often serve
  actually rewinds a drafting conversation.
  Folded in 2026-09-06: the disk-tier face of the same root, a stored MTP image resumes
  only at the exact position it ends at (`MtpDrafter::import_cache` refuses a shorter
  `pos`), and takes whichever fix this item gets.
  2026-12-12: kept, and wider. The Qwen4 head has the same rule and writes no image at
  all, so a page-out ends drafting there too; its row needs a 32 KB carrier per token.
  [Record](docs/records/qwen4-35b-mtp-drafting.md), "Priced and not shipped".
  From: Deferred from the MTP drafting arc (2026-08-15, stages B and C).

- [ ] [unpriced] **The MTP head builds its own prefill mask, doubling the prefill mask cost.**
  `MtpDrafter::step` calls `AttnBlock::prefill_mask`, which materializes a
  `[1, n_head, seq, pos+seq]` f16 tensor — 24 x 512 x 4096 x 2 = 100 MB per chunk at a 4k
  prompt. The trunk builds exactly one such mask per chunk and hoists it across all
  sixteen of its full-attention layers (model.rs, `full_mask`), so the head's one extra
  layer adds a SECOND full-size mask build and upload per chunk rather than a
  sixteenth of one — which is the shape of a cost that is invisible at 1k and grows with
  the prompt, matching the measured regression's shape. The mask is reusable as-is: at
  sync time the head's committed length equals the trunk's cache length and its head
  count equals the trunk's, so the parameters `(n_head, seq, pos)` are identical. Plumb
  the trunk's hoisted mask into the sync instead of rebuilding it. Unquantified — the
  regression was measured end to end, not attributed — so measure before and after
  rather than assuming this is all of it.
  From: Deferred from the MTP drafting arc (2026-08-15, stages B and C).

- [ ] [unpriced] **DFlash2 as a second drafter for Qwen4-35B-A3B: phase 0b, its acceptance on llama.cpp
  before any xwen code.** The owner approved evaluating it after MTP. It is
  `RadixArk/Qwen4-35B-A3B-Dflash2`, Apache-2.0, a 790 MB block drafter of five causal
  layers that proposes seven tokens a forward; ggml-org ships no GGUF of it. No figure
  for it exists on this machine. Outside: 1.54-1.60x plain on an M3 Ultra under oMLX
  against 1.55x for MTP, and a "2x on M5 Max" that divides across two builds and is not
  established. A cycle model with the verify costs measured here gives 1.47x on short
  code against MTP's 1.46x, so the expectation is parity and this step exists to test
  it cheaply.
  Phase 0a, prerequisite: a BF16 GGUF checked byte for byte against the safetensors, no
  GPU. Two owner decisions gate it: the file's source, "ggml throughout" covering the
  MTP sidecar and no ggml-org file existing here, and whether a Python conversion is
  acceptable. Phase 0b: about an hour of GPU, `llama-server` from
  `reference/llama.cpp-qwen4` with `-md <drafter>.gguf --spec-type draft-dflash2
  --spec-draft-n-max 7`, `p_min` 0, greedy, over the replay fixtures and the wide
  prompts; read accepted length and per-position acceptance from the log. Stop unless
  the cycle model fed with that acceptance beats MTP's paired code reading by 10%.
  Risks: llama.cpp taps the carrier mean where SGLang and oMLX tap the next layer's
  input, so 0b may understate the drafter; the 6 to 8-row verify cost is extrapolated;
  and the wide prompts are not in the tree.
  2026-12-12, later: phase 0b reads acceptance at the default sampling as well as greedy.
  MTP's default was decided on greedy runs and reverted the same day.
  [Record](docs/records/qwen4-35b-mtp-drafting.md), "DFlash2, mapped and not started".
  From: Qwen4-35B-A3B MTP drafting (2026-12-12).

- [ ] [measured] **The auto-pause controller pauses rounds that pay, on Qwen3.8-27B at its default and on
  Qwen4-35B-A3B at margin 1.0.** This is the controller's decisions; its instrumentation
  cost is the older item above. Qwen4-35B-A3B: at margin 1.0 it pauses 60 to 95% of
  rounds on most of twenty prompts and reads below plain on three to five of them (-3.6%
  at worst), where never pausing is at or above plain on all. It is bistable, one prompt
  pausing 0 of 80 rounds in one run and 179 of 205 in the next. That checkpoint was
  moved to margin 0 (58a0fa6), which gives up real gains: `s-code-bugfix`, `s-chat-howto`
  and once `m-code-complete` read 2 to 4 points faster at 1.0.
  Qwen3.8-27B still ships 1.0. Margin 0 over 1.0 at its fitted floor and depth reads
  -0.9% on code and +6.9% on chat (one ABBA quad each, short fixtures, 128 tokens). In a
  256-token session it paused 129 of 171 code rounds and 184 of 215 chat rounds, code at
  +21 to +23% over plain where docs/perf-state.md records +44% from 2026-08-15. Whether
  that gap is the low power mode or a regression is not known.
  Next: on Qwen3.8-27B, a paired run of a pinned build from before f06d265 against HEAD,
  plain and drafted, to settle regression against machine. Then the redesign, in
  `PauseController` in src/generate.rs: a pause decided from tokens accepted against a
  per-checkpoint cost table would be deterministic where wall-clock averages are not.
  Grade with `bun scripts/retune-draft.ts --stage 2` and a frozen prompt set; the wide
  set of this arc is not in the tree and wants committing first. Risk: the 3.6 files
  are not cached, so a change to the shared controller cannot be graded on the DFlash
  checkpoints here.
  2026-12-12, sampled, thinking on: margin 0 is below plain on 12 of 17 valid prompts
  (-14.5%), margin 1.0 on 8 of 13 (-3.8%) while giving up 3.7 to 7.8 points where
  drafting pays. The way back for Qwen4's default is a controller that reads acceptance.
  [Record](docs/records/qwen4-35b-mtp-drafting.md), "The pause controller".
  From: Qwen4-35B-A3B MTP drafting (2026-12-12).

- [ ] [blocked] **Flash-Next still ships no drafter, and `supports_drafting()` stays false.** The
  blocker is D6, not the sidecar: the MTP head in this checkpoint's config has no
  transformers implementation and separate `fc_embedding`/`fc_hidden` projections rather
  than 3.8's concat `eh_proj`, so its forward semantics are unconfirmed and were not
  guessed at. The verify machinery downstream of a proposal is kind-agnostic and would
  take a third kind cheaply — what is missing is the speculative tap contract on the
  qwen4exp stack (spec taps are not defined for this graph) plus a confirmed head. Until
  then `--draft` is refused rather than ignored and `DraftMode` resolution logs "no
  drafter available" for this checkpoint alone.
  Folded in 2026-09-06: the pointer item for Flash-Next's two closed gates; `auto_fetch()`
  false is a decision (AGENTS.md "Checkpoint location"), and this item is the drafting
  gate.
  2026-12-12: kept, and half of it is done. The verify contract on the qwen4exp stack
  exists since the Qwen4-35B-A3B drafting arc (carrier keep, armed spans, the row route),
  so what is missing is only a confirmed head for this checkpoint.
  From: Deferred from the qwen4exp cache-image arc (2026-08-30, P4).

- [ ] [measured] **Drafting reads below plain on the 35B-A3B after the router gemv.** The
  2026-09-06 presence-penalty A/B (code prompt, 256 tokens, 3 interleaved reps, pinned
  build) read drafted 121.1 tok/s against plain 126.5 at penalty 0, and 119.6 against
  126.9 at the shipped 1.5, acceptance 63.0% / 59.4%. The drafted 35B figures in
  docs/perf-state.md were fitted against the pre-fold plain level and never re-swept;
  plain gained +10.3% on 2026-09-06 and the drafted arm on this prompt no longer clears
  it. **2026-09-06, second workload: the loss deepens with context.** The long-context
  arc measured the same direction on long-document prose with a forced thinking decode —
  drafted against plain, medians of 2: 111.9 vs 121.9 at 1046 tokens (80.6% acceptance),
  85.3 vs 116.3 at 4117 (70.9%), 73.1 vs 104.2 at 8201 (58.5%), 62.8 vs 99.1 at 16409
  (57.4%). So it is -8% even at short context and inside the acceptance band the fits
  were made at, and -37% by 16k. Two independent workloads now agree, which removes the
  "one prompt" caveat; what is added is that a retune looking only at short prompts will
  not see half of it, and that `DEFAULT_DRAFT_CTX` = 8192 is currently LIMITING this loss
  rather than costing anything (docs/records/long-context-envelope.md). First step is
  still the standing retune (`bun scripts/retune-draft.ts`) on the 35B, now at more than
  one context length, which either refits `p_min`/depth or shows drafting should default
  off on this checkpoint.
  **2026-09-06: the default flipped off** on this checkpoint alone
  (`Model::draft_default_on`); `p_min` and depth are untouched and the retune still
  decides whether it comes back (docs/log.md, docs/decisions/speculative-decoding.md).
  [Record](docs/records/presence-penalty.md).
  From: Deferred from the presence-penalty arc (2026-09-06).

## Serve, batch and CLI

- [ ] [unpriced] **A tool-call parser for Flint, so serve stops refusing `tools` on it.**
  Flint is a coding-agent model and the owner admitted it as a target on 2026-10-25; a tools
  request on a Flint target is a 400 today, because serve's parser reads the Qwen
  `<function=` form. Flint's `<tool_call>`, `<arg_key>` and `<arg_value>` (and their
  closers) are single tokens, 150010-150015, so the parser can track them by id; strings
  arrive raw and other values as JSON. Serve-level snapshot and rewind on a Flint
  conversation can be exercised in the same arc. If agentic use on serve is not wanted,
  retire this. 2026-10-26: kept; the kernel arc did not touch serve, and tools are still a
  400 on a coding-agent model.
  From: Deferred from the Flint correctness arc (2026-10-25).

- [ ] [measured] **serve at 32k decodes 4-7% under `generate` and the cause is unconfirmed — run a
  `--ctx 8192` / `--ctx 65536` serve arm to test the state-allocation hypothesis.** At
  2k and 7.6k the two paths are at parity; only 32k separates them, and the difference
  is under the 10% bar so the profiler was never run. The one visible asymmetry: serve
  on its `--ctx 262144` default logs `state 2.0GB` where `generate` at `max_ctx 8192`
  logs 0.2 GB, so serve walks a 10x larger recurrent-state allocation every step even
  though the live context is the same length. If that is the cause, serving the same 32k
  prompt under `--ctx 65536` and `--ctx 8192` should close the gap monotonically; if the
  gap holds at every ctx, it is the queue or the per-step serve overhead instead and the
  hypothesis is refuted cheaply. Cost is three arms of one prompt, so run this before
  anything more elaborate. Note the 32k rows were taken while the anchor had drifted
  −5.8% thermally, so re-anchor between arms.
  From: Deferred from the first Flash-Next serve benchmark (2026-08-30).

- [ ] [small] **An end-to-end smoke was never run: confirm a real `generate` lands a real line.**
  The shipping session verified the whole arc with unit tests (26 in `src/metrics.rs`,
  serve at 442 against 428 before the arc, 11 in the binary, 82 in batch) and a
  hand-written fixture file, because another model process held the GPU and the standing
  rule is one large model process at a time. So every piece is tested and the
  composition — a real run, the real default path, the real file — is not. Run one
  `xwen generate`, check the line appended to
  `$HOME/.local/state/xwen/metrics.jsonl`, and check `xwen stats` reports it. Five
  minutes with the GPU free; do it before trusting any number the history reports.
  From: Deferred from the metrics arc (2026-09-05).

## Cache images, memory and context

- [ ] [measured] **The router gemv holds `ffn_gate_inp` twice, ~251 MB resident f32 on Flash-Next.**
  **2026-09-06.** `MoeBlock` keeps the
  plane in both orientations because the two arms want different ones and both are on
  the DEFAULT path: prefill runs above `ROUTER_MV_MAX_N` and takes `x.matmul(router_t)`
  over the `[hidden, n_expert]` transpose, decode runs at or below it and takes the gemv
  over `[n_expert, hidden]` as loaded. Cost: 5.24 MB per layer, ~251 MB across
  Flash-Next's 48 (512 x 2560 x 4 B) and ~8 MB across the 35B-A3B's 40 (256 x 2048 x
  4 B) — resident f32, never quantized. Two ways to reclaim it, neither started: give the
  gemv a prefill form (a tiled f32 gemm over the same orientation, so `router_t` can go),
  or find a transpose-free candle route over the `[n_expert, hidden]` plane for the
  fallback arm (so `router` alone serves both). Not urgent at 251 MB of 111 GB, but it is
  a real number and it grows with `n_expert`.
  From: Flash-Next perf ledger, re-ranked from the measured budgets (2026-09-05, step 4).
  Promoted from the item «MoE FFN: 576 dispatches/token (30%)» on 2026-09-06; dated 2026-09-06 there.

- [ ] [measured] **Three shrinks for Flash-Next's ~15 GB of private memory.**
  xwen dirties ~15 GB of private memory where llama-server dirties 751 MB on the same
  file (64 GB vs 76 GB clean mapped), i.e. ~15 GB of weights are materialized rather than aliased
  from the mapping. Worth understanding under the one-large-process rule.
  **AUDITED 2026-08-29 — this is design, not a bug (D24): a code-reading audit accounts
  for ~11.4 GB of the 15 as patterns the three shipped checkpoints already run, and
  everything that should be aliased is. The "15 GB leak" reading is refuted, and what
  remains is three shrinks rather than an investigation**
  ([record](docs/records/flash-next-p3-kernels.md), decisions.md "Refuted: the ~15 GB of
  private memory is a leak"): **(i)** alias the Q8_0 planes that only
  ever feed `QMatMul` (hc, lm_head, shexp) through the q8 alias path — ~1.6 GB;
  **(ii)** grow the indexer planes on demand instead of allocating at `max_ctx`
  (the `IndexerCache` growth-path item in this section); **(iii)** gather `token_embd`
  rows from the quantized tensor instead of materializing the whole table in f16.
  From: Qwen3.8-Flash-Next port (decided 2026-08-25, blocked on release + upstream).
  Promoted from the item «Port Qwen3.8-Flash-Next» on 2026-09-06; dated 2026-08-29 there.

- [ ] [measured] **2026-08-30 — Flash-Next cache images have a ~113 MiB floor per snapshot.**
  Seen in the first real serve smoke (`cache slot 0 paged out at 20 tokens:
  113 MiB in 1229 ms`): `snapshot_bytes()` is 118 MB regardless of length,
  and nearly all of it is the DeltaNet delta state (36 layers × [128,128,48]
  f32 = 113 MB; the PLE image is 0.4 MB) — the same class of cost the 27B
  carries (48 × 3 MB). Every slot swap moves it and every anchor snapshot
  holds it in host RAM, so `--cache-slots` sizing on this checkpoint should
  count ~120 MB per retained snapshot, and `SNAPSHOT_MIN_GAIN = 1024`
  (engine.rs:57) is doing real work: a system block under 1024 tokens gets no
  anchor snapshot, which reads like a broken prefix cache and is not (a
  485-token system prompt gave C `cache_read 0`; 1157 tokens gave 1157).
  Possible reductions: f16 delta state on the image only (2x), or snapshot
  the delta state lazily (skip it for anchors that will only ever be
  rewound-to, since a rewind re-prefills from the anchor anyway — needs the
  rewind path to tolerate a missing Linear arm).
  From: Deferred from the qwen4exp cache-image arc (2026-08-30, P4).

- [ ] [measured] **`IndexerCache` still allocates at `max_ctx` up front and has no growth path,
  and page-in is now a second reason to care.** The trunk's KV grows lazily — the cache
  starts at 8k positions and extends as a conversation lengthens — while every QSA
  layer's raw-key plane is allocated whole at load, 4 MB per layer at 8k and ~1.6 GB
  across the 12 QSA layers at the checkpoint's 262144 ctx, paid whether or not the
  conversation ever gets there. That was already ledgered as a memory item under the archived P3
  ledger and as one of the three shrinks in "Refuted: the ~15 GB of private
  memory is a leak"; what the cache images add is a correctness-shaped consequence
  rather than a wasteful one: **a conversation paged back in longer than the live
  allocation is REFUSED rather than grown**, because `import_full_kv_into` sets
  `IndexerCache::len` to the imported row count and cannot set it past the plane it was
  given. On the trunk's planes the same import grows. Fixing the allocation fixes both
  halves at once, and the growth rule should be the trunk's (extend on demand, drop back
  on idle unload) rather than a second policy.
  From: Deferred from the qwen4exp cache-image arc (2026-08-30, P4).

- [ ] [small] **The disk tier's stored-image path for qwen4exp is pinned by unit tests only; no
  real serve smoke has been run against the 111 GB file.** A qwen4exp segment
  round-trips with its indexer planes and PLE state, and a v3 container is rejected, but
  both run over constructed payloads. There is no serve-engine harness that runs a real
  model — `page_out_live`/`page_in` are private free functions over a private
  `EngineState` and the engine tests use stand-in payloads — so the equivalence is
  pinned one level down, at `export_full_kv` + `take_cache_snapshot().to_host()` →
  `check_importable` → `import_full_kv` → `restore_cache_snapshot`, which is exactly the
  sequence those two functions perform. What is untested is the real file through a real
  server: load, converse, page out to disk, evict, page back in, continue. Cheap to run
  once (one conversation, `idle_unload` short, the disk tier on) and the thing most
  likely to find a shape mismatch the unit fixtures do not reach.
  From: Deferred from the qwen4exp cache-image arc (2026-08-30, P4).

## Parity, provenance and tooling

- [ ] [unpriced] **Run Recursive's Q4_1 Flint, `flint-int4-q4_1.gguf`.**
  The owner asked about it on 2026-10-26. Recursive ships it as "trained INT4 codes" (26 GB)
  beside ggml-org's Q4_K_M, which is the checkpoint xwen runs. First step: a quality
  comparison of the two in llama.cpp, a perplexity A/B, which decides whether the rest is
  worth doing. Then a Q4_1 dequant case in
  xwen's own kernels, `dense_mm`, `mm_id`, `mm_id_t_hp` and `mv_ext`; candle's
  `mul_mv_id` already has q4_1, so decode's expert gemv would dispatch today. The parity
  gate needs a fixture made from the Q4_1 file.
  [Record](docs/records/flint-correctness.md), "Not taken now".
  From: Deferred from the Flint correctness arc (2026-10-25).

- [ ] [small] **The 27B's interactive generate/chat smoke run was never done, and its
    numbers carry a ±10% spread.** Bring-up itself finished 2026-07-28 via P7: the parity
    gate ran the 27B end to end, first forward correct, all gated tiers passing (strict is
    near-vacuous on the dense model — see P7c).
    - ANNOTATED 2026-07-28 (P8a): **the 27B perf gap is now filled** — decode 19.0 tok/s
      at 596 tokens and 17.9 at 1929, prefill 290.4 and 209.3, ~4.7x slower per decoded
      token than the 35B-A3B. Its budget is dominated by the dense SwiGLU, not dispatch
      count, so the next 27B lever is the FFN, not more glue fusion.
      [Record](docs/records/fused-deltanet-kernels.md). Still open: the interactive
      smoke run.
    - CAVEAT on those 27B numbers: its per-rep spread is materially wider than the
      35B's (the 596-token fused decode walked 21.7/19.0/17.9 across three reps as
      the machine heated, against a 35B classic arm that repeated to within 0.8%).
      Treat the 27B figures as ±10% and re-measure off an idle machine before using
      them as a baseline for anything. See decisions.md "Measurement discipline".
    - TRIAGED 2026-09-07: kept, untouched and outside the dense-Qwen3 arcs, which added a
      checkpoint rather than changing the 27B. Still worth it for the same reason as in
      July: it is the only shipped checkpoint whose interactive behaviour nobody has
      watched, and its figures are the ones a future comparison would reach for.
  From: Priority order (decided 2026-07-28; P1-P9 shipped by 2026-07-29).

- [ ] [small] **Snapshot-replay-vs-scratch has no Track-B parity case.** The equivalence was
  exercised at ship time by hand (`XWEN_BATCH_NO_CACHE=1` as the A/B arm, same request
  both ways) and the finding is recorded — values identical except one genuine near-tie,
  scores differing in the third to fourth decimal, both explained by the `mv_id`/`mm_id`
  partition split. That is a measurement, not a gate. The decode tier is the right home
  for it (greedy replay with the near-tie rule, which is exactly the rule this divergence
  class needs); it wants a fixture batch with a long shared prefix and enough items to
  make one near-tie likely. Until then a regression in the restore path would be caught
  only by someone running the demo.
  TRIAGED 2026-09-08: kept; image controls do not exercise batch restore. Next step is
  a shared-prefix fixture in the decode tier of `scripts/parity-gate.ts`, retaining
  the existing near-tie rule and comparing the cached and scratch arms.
  From: Deferred from the batch + scored-classification arc (2026-08-09).

- [ ] [small] **No parity-gate or retune arm for Qwen3.8-27B.** `scripts/parity-gate.ts` accepts
  `--model 3.8-27b` and would run it (nothing about the gate is 3.6-specific), but
  it has never been run against 3.8 and the floors in docs/parity.md were fitted on the
  3.6 files — so a first run's numbers are unvalidated, not a gate. `retune-draft.ts`
  deliberately excludes 3.8 (`draftingSizes()`, and `SHIPPED_P_MIN` has no arm for it):
  there is no drafted arm to sweep without a drafter, and it dies early saying so rather
  than sweeping a plain-vs-plain comparison. Both open up together if the MTP drafter
  items in "Drafting" are taken. Note also that `SHIPPED_P_MIN` is typed `Record<ModelSize,
  number>` and no longer covers every `ModelSize` — harmless (nothing typechecks the
  scripts, and every read is behind the drafter check) but it is a real type gap to fix
  when that file is next touched.
  ANNOTATION 2026-08-15 (Stage C, C3): **the retune half is DONE — a 3.8 arm swept, both
  shipped tables carrying the fitted 0.7 / 4, the `Record<ModelSize, number>` type gap
  closed. The parity-gate half is still open and is all that keeps this item alive:**
  `scripts/parity-gate.ts` has never been run against 3.8 and the docs/parity.md floors
  are still the ones fitted on the 3.6 files. [Record](docs/records/mtp-stage-c.md).
  Folded in 2026-09-06: the 3.8 has no
  `tests/fixtures/reference-ppl-Qwen3.8-27B-Q4_K_M.json` either, so a full-tier run bails
  on "ppl reference fixture missing"; `--regen-ppl-ref` against the 3.8 hub file is part
  of the same first run.
  From: Deferred from the Qwen3.8-27B + API-naming arc (2026-08-14).

- [ ] [unpriced] **`spec-equivalence.ts`'s sampled mode grades itself with a heuristic that
  mis-grades, and exits nonzero as though it were a gate.** Two separate problems, both
  found by running the 3.8 arm and its 27B control (Stage C, C3). First, the "a fork at
  line 1 under a fixed seed points at the sampler stream, not a near tie" rule is wrong as
  stated: 3.8 seed 7 forks at line 1 on both fixtures, and a sampler-stream bug is ruled
  out for that build by other seeds of the SAME build coming back byte-identical, which a
  structural off-by-one in draw count could not produce. Position is a weak proxy for
  cause; the strong one is seed-dependence, and the script never varies the seed. Second,
  the script exits nonzero on a sampled divergence, which reads as a regression gate —
  but the shipped 27B fails it on the chat fixture at every seed tried, so it has never
  been a gate on any checkpoint and treating it as one trains the reflex to ignore it.
  Fix: sweep two or three seeds per comparison and grade on "diverged at EVERY seed"
  (stream) versus "diverged at some" (near tie), and either make sampled advisory or hold
  it to a criterion it can actually pass. Cost of not doing it: the next person to run
  this reads a red result on a healthy build, or misses a real stream bug behind a
  heuristic that cried wolf.
  From: Deferred from the MTP drafting arc (2026-08-15, stages B and C).

- [ ] [unpriced] **The parity harness cannot run on qwen4exp.**
  **2026-08-29 (P4, from U7).**
  All four tiers of `scripts/parity-gate.ts` die on this checkpoint, because
  every tier's reference side is `--moe-impl reference` and
  `ReferenceExperts::forward` panics at `src/moe.rs:198` with "index out of
  bounds: the len is 512 but the index is 1073971200". `1073971200` is
  `0x40038000`, the f32 bit pattern of 2.0547 — so an f32 buffer of routing
  data is reaching a `to_vec1::<u32>()` read as expert ids, on the 512-expert
  / top-10 geometry. It reproduces identically through the fused router kernel
  AND the candle `route_from_logits` chain, so it is downstream of the router
  branch, not in either kernel. The FUSED runner is unaffected (U7's whole
  measurement set ran on it). **One fix unblocks all four tiers**; nothing else
  in the harness objected to this file. Alongside it: (a)
  `observed_delta_path()` in `src/bin/logits-dump.rs` hard-bails when no gated
  DeltaNet layer ran — latent, did not bite here, but it gates any layer-kind
  change; (b) no reference-ppl fixture exists for Flash-Next (same gap as the
  3.8-27B above); (c) split GGUFs work fine, but the gate's temp dir basename
  carries the `-00001-of-00004` shard suffix — cosmetic; (d) the gate's floors
  are global constants calibrated on the ggml-org Q4_K_M mix and this file is
  unsloth UD-Q4_K_XL, so they need re-deriving for this checkpoint even once
  the panic is fixed; (e) `tests/fixtures/ppl-corpus.txt` looks contaminated
  for this checkpoint — 0.37 nats is PPL 1.45 on WikiText-2 test where the 3.6
  pair scores 1.69 nats, and llama.cpp independently agrees, so it is the model
  and not a bug, but it makes the frozen corpus a weak discriminator here. Pick
  a fresh held-out corpus for flash-next and re-derive `PPL_NLL_DELTA_MAX`
  against it. (Part of what "experimental" means for this checkpoint — see the
  archived P4 ledger for the full set.)
  Folded in 2026-09-06: `parity-gate.ts --model flash-next` is spellable through
  `scripts/hf.ts` and fails deep rather than at argument validation, and that entry's
  `shards` key is dead; gate the accepted set on fixture existence when the harness is
  made to run here.
  From: Qwen3.8-Flash-Next port (decided 2026-08-25, blocked on release + upstream).
  Promoted from the item «Port Qwen3.8-Flash-Next» on 2026-09-06; dated 2026-08-29 there.

- [ ] [small] **Three upstream reports owed, none filed.**
  **2026-08-29.** **(1) candle
  Metal `index_select` is silently wrong on strided sources** — no error, just
  wrong rows; found in U3 and worked around by gathering per head. This is a
  correctness bug in a dependency and is the most valuable of the three to
  file. **(2) llama.cpp's QSA top-k width diverges from HF**: the PR fills
  `top_k + ratio - 1` tokens unconditionally where HF selects whole top-k
  blocks plus the raw tail, so they differ whenever `visible mod ratio ≠
  ratio−1` above budget. We follow HF (fixture-pinned); worth reporting, with
  the caveat below. **(3) the converter lost its `image_token_id` config.json
  fallback**, so a self-converted text-only file will likely carry no
  `ple.image_token_id` and silently fall back to EOS — harmless for us, looks
  like a regression. WATCH ITEM alongside these: the unmerged `origin/tmp-q4`
  branch (`f91123d2d`) reworks QSA to pack visible tokens into whole blocks in
  token order with the budget in whole blocks and pooled keys roped at the
  first member's real position — i.e. it converges on the HF semantics our
  fixtures already pin, which would retire report (2). If it merges: re-vendor,
  re-read every QSA entry in the port doc, and re-check the divergence list
  before filing anything.
  From: Qwen3.8-Flash-Next port (decided 2026-08-25, blocked on release + upstream).
  Promoted from the item «Port Qwen3.8-Flash-Next» on 2026-09-06; dated 2026-08-29 there.

- [ ] [small] **No decode-step top-2 margin tooling.** Twice on 2026-08-30 (the QSA-cache
  greedy fork, then the FFN-glue fork bisect) a temp-0 fork needed the top-2 logit
  margin at the forked step; `logits-dump` dumps prompt logits only, so both
  bisects ended at "near-tie by determinism argument" instead of a number. A
  greedy-margins mode (per-step top-2 ids + logit gap) would settle these in one
  run.
  From: Deferred from the prefill-chunk pass (2026-08-30).

- [ ] [small] **A long-prompt mm tier.** The strict/mm/decode tiers grade a 58-token prompt, so
  the 64-wide `_t64` mm_id kernel (selected when `t*top_k/n_expert ≥ 24`) is exercised
  only by the ppl tier's 4218-token corpus at the 2048 chunk. Its identity with the
  32-wide kernel is test-pinned but not structural (different `matmul2d`
  instantiations), so a toolchain change could separate them with only ppl watching. Add
  an mm-tier fixture long enough to run at least one full 2048-token chunk (2026-08-30).
  From: Deferred from the prefill-chunk pass (2026-08-30).

## Tokenizer, chat and sampling

## Image generation

- [ ] [measured] **Joules per byte and per FLOP on this machine, read under the power script.**
  An instrument. The envelope reading made the image ledger an energy ledger: at the High
  Power plateau a 1024x1024 step is 35 W for 1.87 s, about 65 J, against 114 J at the full
  clock, and time at the plateau is joules over a fixed budget. A step is ~59 TFLOP and, by an
  estimate from the shapes, 110-120 GB of traffic, and the split of the 65 J between the two
  is unmeasured: at 80-160 pJ per byte the traffic is 15-30% of the step and halving the
  activation bytes is worth 7-15%; at half that it is under 10% and no row short of int8, the
  step count or caching reaches double digits. What to run: `ops::bandwidth::tests::
  bandwidth_sweep` and the gemm rows of `tests/zimage_microbench.rs` under
  `scripts/zimage-power.sh`, which needs a mode that wraps an arbitrary command instead of
  `xwen image`; read GPU watts against the GB/s and TFLOP/s each reports, and rebuild the 65 J
  from the parts. What it prices: the q/k/v chain fusion (25-30 GB per step, the only row with
  a double-digit case), gemm tile tuning, the VAE decode and the FFN per-row scale, all listed
  with their guesses in the record's "The energy budget of a step". An hour (2026-09-08).
  2026-12-07: demoted from the Front to make room for Qwen4-35B-A3B's MTP drafting. Still
  worth its hour before the next image kernel arc, which is when it should be promoted.
  [Record](docs/records/zimage-perf.md), [figures](docs/perf-state.md).
  From: Deferred from the Z-Image power envelope reading (2026-09-08).

- [ ] [unpriced] **Fuse Z-Image's q/k/v and SwiGLU gemms, then tune the tiles at those shapes.**
  The four gemms are ~1.26 s of a 2.15 s step on the merged tree, which is the largest
  single bucket left, and they run at 30-39 TFLOP/s where the kernel measures 36-38 in
  isolation, so the shape is right and the question is dispatch count and tiling. Two
  fusions: q, k and v are one `[3840, 11520]` gemm instead of three, and the SwiGLU pair is
  one `[3840, 20480]` instead of two. Then tune the tiles for M around 4000 at N 11520 and
  N 20480, which no sweep has covered. Guess ~1.26 to ~1.0 s per step, so ~2 s per image, and
  it is UNPRICED because nothing has measured a fused gemm at those N yet. **Cheap to
  price**: `tests/zimage_microbench.rs` already runs these shapes. Note the overlap: the
  SwiGLU f32-store item below lives inside this bucket, so the two do not pay twice
  (2026-09-08).
  **2026-09-08, evening: re-based.** The four gemms are the whole large bucket now, attention
  having moved to the tensor units at 45 TFLOP/s isolated and the SwiGLU store item having
  been retired (its gemm reads 37-45 TFLOP/s with the f32 store), so they are 1.04-1.26 s of a
  step that reads 1.35 s cool. Still UNPRICED, and the instrument above decides whether a
  gain here reaches the plateau.
  **2026-09-08, evening: the instrument is read** and the ramp is a hardware clock limiter,
  1620 MHz at 86-89 W on the first three steps falling to 875-1016 MHz at 22-29 W by step 20,
  so at the plateau this row is worth its bytes saved and not its milliseconds. Still UNPRICED.
  [Record](docs/records/zimage-perf.md), [figures](docs/perf-state.md).
  From: Deferred from the Z-Image tensor-gemm and profiler arcs (2026-09-07).

- [ ] [measured] **The four full-tensor copies around Z-Image's attention.**
  ~235 ms of a 3.6 s step, ~7%, so ~1.9 s per image: `transpose(1,2).contiguous()` on q, k
  and v plus the untranspose on the output, four copies of ~64 MB per block. The question
  to answer first is whether candle's Metal SDPA can read the token-major layout directly;
  if it cannot, the output-side copy is still removable on its own, and `ops::permute_01`
  and `ops::permute_01_f16` are single-pass generic copies that already exist for exactly
  this shape. Cheaper than the two Front items and worth less; take it beside one of them
  rather than on its own (2026-09-07).
  **2026-09-08: half of it is done, and the rest is folded in with the other small rows.**
  All four copies go through the single-pass permutes now and k/v are written at f16. On the
  merged tree all NINE elementwise and copy rows together are ~0.34 s of a 2.15 s step
  against ~0.15 s with epilogues and a fused per-head `attn.qknorm`, so ~1.5 s per image
  for the lot; no single row of them is worth an arc, which is why they are one ledger line.
  **2026-09-08, evening: bounded by the residual.** ~1.05 s profiled over nine rows on e5d9775
  and at most ~0.1-0.3 s real, the residual after 1.04-1.26 s of gemms and ~0.2 s of tensor
  attention in a step that reads 1.35-2.1 s; under 1 s per image and probably well under.
  Still one line, and behind the instrument above.
  **2026-09-08, evening: the instrument is read.** The ramp is a hardware clock limiter, 1620
  MHz at 86-89 W on the first three steps and 875-1016 MHz at 22-29 W by step 20, so the
  0.1-0.3 s bound above is a full-clock bound and at the plateau these rows are worth bytes.
  [Record](docs/records/zimage-perf.md).
  From: Deferred from the Z-Image tensor-gemm and profiler arcs (2026-09-07).

- [ ] [unpriced] **The image pad-token path: sizes whose token count is not a multiple of 32.**
  `check_size` accepts a width and height only when both are positive multiples of 16 and
  `(w/16) * (h/16)` is a multiple of 32, so 1024x1024, 1024x768, 512x512 and 1536x1024
  pass while 528x528 is refused at 1089 image tokens. The transformer's real rule is
  looser: `x_pad_token` exists so a ragged image grid can pad up to a multiple of 32,
  with the pad rows at rope position (0,0,0), participating in attention as ordinary keys
  and queries and NOT masked. Implementing it is a piece of math with no oracle behind it
  yet, so it waits on Stage 3 rather than shipping untested. The batched attention-mask
  path beside it is in the same state (2026-09-07).
  [Record](docs/records/zimage-pipeline.md).
  From: Deferred from the Z-Image-Turbo pipeline arc (2026-09-07, Arc A).

- [ ] [small] **Measure the image pipeline's footprint from a user shell.** `footprint`, `ps`
  and `vmmap` were all refused with "operation not permitted" from the agent sandbox, so
  the arc that shipped `xwen image` has no memory number at all. Expected from the loads:
  7.6 GB encoder, 12.3 GB bf16 transformer, 0.34 GB f32 VAE, so ~20 GB plus activations,
  with the fp32-to-bf16 cast transiently holding one f32 tensor. Five minutes with the GPU
  free, and the serve route has to plan around whatever it says (2026-09-07).
  2026-09-08: the direct VAE conv path allocates no im2col buffers, so the 16 GB pooled
  bucket should be gone on the default arm, against ~200 MB of permuted f32 planes; still
  unmeasured, and the number is worth more now that the route renders in 15-18 s.
  2026-09-09: keep open; isolated 512/1024 cold-to-unload traces now price the admission
  allowances before larger images can return. Prerequisites and stop conditions:
  [next experiment](docs/records/memory-safety.md#next-experiment).
  From: Deferred from the Z-Image-Turbo pipeline arc (2026-09-07, Arc A).

- [ ] [measured] **Z-Image's load peaks above the flat 40 GiB it is admitted on.**
  Seen in passing on 2026-09-21 while the images route was being checked, and it predates
  that arc: `footprint` polled every 2 s around a 512x512 Z-Image load on `xwen serve` read
  11, 32, 46 and then a steady 27 GB, with the process's `phys_footprint_peak` at 48 GB,
  against `memory::image_peak`'s flat 40 GiB. The moment is the LOAD, the encoder plus the
  fp32 to bf16 transformer cast, before any step; the render afterwards sat at 27 GB. So
  admission under-states a cold request by about 8 GB, from a 2 s sampler and not a traced
  peak. Next step: trace the load with the sampler at 0.1 s, cold, at 512x512 and
  1024x1024, and either drain between the cast and the encoder load or raise the cold
  figure; the isolated traces the memory-safety record asks for are the same runs.
  [Memory safety record](docs/records/memory-safety.md), [record](docs/records/qwen-image-t2i.md).
  From: Deferred from the Qwen-Image 2.1 text-to-image arc (2026-09-21).

- [ ] [measured] **The native 2048x2048 size, behind the 1 MP cap.**
  `memory::qwen_image_peak` refuses past 1,048,576 pixels because no peak is measured there,
  not because the model cannot: 2048x2048 is its native size, 16384 tokens, `mu` 1.312903.
  2026-09-21, evening: the direct-conv arm landed (1e028be) and a decode ALONE at 2048x2048
  reads 22.07 s and 42 GiB on it, VAE weights only, about 56 GiB with the pipeline resident,
  so the untiled decode fits the 107.5 GiB working set and tiling is not needed for it. What
  is unmeasured is the STEP PHASE: 19 and 28 GiB at 512x512 and 1024x1024 extrapolate
  linearly to about 64 GiB at 4 MP, and attention over 16384 tokens is the term a line would
  miss. Next step: an env override of the cap for the CLI alone (a test-only seam in
  `memory::qwen_image_peak`, refused on serve), one render at 1536x1536 and one at
  2048x2048 with `phys_footprint_peak` sampled each second, step phase and decode read
  apart; then re-fit `peak_bytes` on the xwen arm through the new points and lift the cap
  to what was measured. Prerequisite: nothing else on the GPU, and the time-per-image
  figure first so the step time at 1024x1024 is known. Risk: `flash_attn_tensor` at K 16384
  has not been run, and the candle arm's fit says 209 GiB there, so the cap stays per arm.
  [Reference](docs/qwen-image.md), [record](docs/records/qwen-image-t2i.md).
  From: Deferred from the Qwen-Image 2.1 text-to-image arc (2026-09-21).

- [ ] [small] **A time-per-image figure for Qwen-Image 2.1.**
  perf-state.md has a section for it and no figure: every timing on 2026-09-21 was an
  unpinned build with `pmset -g` reading `lowpowermode         1`. Unblocked the same
  evening, the direct-conv arm it waited on being the default as of 1e028be. Protocol
  (docs/benching.md): a detached worktree of master under /tmp, `cargo build --release`
  there, that binary by path; NOT low power mode, the `pmset -g` line quoted verbatim beside
  the numbers; nothing else on the GPU and no test suite alongside; warm. Read 512x512 and
  1024x1024 at 40 steps, a step quoted as a range with its ramp (first step, the plateau,
  the last step, as the Z-Image figure is quoted), the VAE decode apart, and encoder load,
  encode and pipeline load as their own lines. The plan derived 1.6 s cold rising to 2.3 to
  2.6 s a step at 1024x1024 and the low-power observation was 5.3 to 6.1 s, so the first
  thing it settles is how much of that gap is the power mode. Then the perf-state section
  gets its row and this item closes (2026-09-21).
  [Figures](docs/perf-state.md), [record](docs/records/qwen-image-t2i.md).
  From: Deferred from the Qwen-Image 2.1 text-to-image arc (2026-09-21).

- [ ] [unpriced] **Qwen-Image 2.1 editing with reference images (plan Phase 5).**
  The owner put it in scope on 2026-09-21. Shaped for and not wired: `Layout::from_slots`
  and the ordered segment list, the rope walk per image block, `rope::
  mrope_interleaved_tables`, the VAE encoder, and `conditioning::render` writing the
  `<imageN>` markup while `prompt_ids` refuses a non-empty list. Not built: the Qwen2-VL
  image preprocessor, the 27-block vision tower with its four mergers, the pad-token scatter
  and DeepStack adds in the text tower, RGBA-aware image input, `--reference`, `references`
  on the native route. Derived cost, not measured: about +13% a step per 1 MP reference and
  2.15 GB of prefix K/V each. Start with the encoder on a reference-image prompt against a
  new dump stage, brackets MRoPE-not-applied and DeepStack-skipped. Read
  `preprocessor_config.json` facts from the record first (2026-09-21).
  [Plan](docs/qwen-image-2.1-plan.md), [reference](docs/qwen-image.md).
  From: Deferred from the Qwen-Image 2.1 text-to-image arc (2026-09-21).

- [ ] [blocked] **Image Studio support for Qwen-Image 2.1 (plan Phase 6).**
  A model picker, a reference-image list with tag chips, an "Edit" mode and per-model
  controls, fed by a listing of image-capable models that does not exist yet
  (`GET /v1/images/models` is the plan's choice, `/v1/models` being what chat clients read).
  Blocked on the serve route above for text-to-image and on Phase 5's HTTP contract for
  editing; client work with no correctness bar (2026-09-21). Evening: the route and the
  listing shipped (3ccb17b), so the picker and per-model controls are unblocked; the
  reference list and "Edit" mode still wait on Phase 5. RGBA results reach Studio now:
  check its canvas and mask code for three-channel assumptions first.
  [Plan](docs/qwen-image-2.1-plan.md), [record](docs/records/image-studio.md).
  From: Deferred from the Qwen-Image 2.1 text-to-image arc (2026-09-21).

## Research candidates

- [ ] [unpriced] **llama.cpp's 64-node lookahead reorder, to widen the concurrent dispatch sets**
  (`ggml-metal-common.cpp:300-370`). candle already encodes concurrently with
  dependency-derived barriers (decisions.md, "Refuted AS ALREADY PRESENT"), so the
  remaining question is how much independent work there is to overlap — and on the
  decode path the graph is mostly a serial chain, one layer feeding the next. **Measure
  the available parallelism before implementing anything**: how many of a decode step's
  ~77 dispatches have no dependency on their predecessor. If that number is small, the
  reorder is dead on the decode side regardless of what it does for llama.cpp, and only
  prefill (where the expert gemms are genuinely independent) is left. Estimate unknown.
  From: Deferred from the technique survey (2026-08-30).

- [ ] [measured] **Reduce candle's CPU-side locking per dispatch** (candle patch): an `EntryState`
  mutex with 4-6 lock acquisitions and `HashSet` inserts on every bind. This is the one
  survey item that **attacks the fitted 8.41 µs dispatch floor directly** rather than
  working around it, and the floor is what every dispatch-count fusion on the ledger is
  ultimately buying against. Estimate unknown — nobody has profiled the CPU side of a
  dispatch here, and it should be profiled before it is patched. [2026-09-05: the floor
  measured on byte-free dispatches is 2.4-2.7 µs (the 8.41 is the gemv's own ramp), and
  1740 × 2.4 µs ≈ 4.2 ms is close to the 3.7 ms of process CPU per decode token, so the
  CPU side of a dispatch may BE that floor. Profile it first, as this item says; the
  cheap test is process CPU against wall on `bandwidth_sweep`'s tiny arms.]
  From: Deferred from the technique survey (2026-08-30).
