# Benching on this machine

The standing rules for measuring xwen on the M5 Max. Each one is here because it has
already cost this project or laguna a wrong number. The figures themselves live in
[perf-state.md](perf-state.md); the reasoning behind the protocol is in
[decisions/measurement-discipline.md](decisions/measurement-discipline.md).

## Protocol

- **Bench a PINNED binary.** Build a detached worktree under /tmp and pass `--bin` to the
  harness. A coding agent's `cargo build` in the main tree swaps `target/release/xwen`
  and its `include_str!` kernels under a running harness; on 2026-09-05 a session aborted
  on a half-written kernel. `bench.ts`, `longctx.ts` and `retune-draft.ts` all take the
  flag (`--bin`, `--bin`, `--binary`), each defaulting to the main tree only so an ad-hoc
  run works. On `longctx.ts` prefer the `XWEN_LONGCTX_BIN` environment form: the repo's
  `pgrep` guard matches any command line containing `target/release/xwen`, so a `--bin`
  naming a worktree build makes the harness itself look like a running model process to
  every other bench on the machine.
- **`longctx.ts` on Qwen4-35B-A3B needs its own `llama-tokenize`.** The harness counts
  tokens with the main pin's binary, which cannot read that GGUF (merged tensors, the
  `qwen4` pre-tokenizer). `XWEN_LONGCTX_TOKENIZE` names another one:
  `reference/llama.cpp-qwen4/build/bin/llama-tokenize`. `/tmp/longctx` has to exist
  before the first run. The harness reserves 1024 positions over the prompt, so the
  longest prompt under the 262,144 cap is about 258k tokens.
- **Take the GPU lock.** `/tmp/xwen-gpu.lock` is how concurrent agents on this machine
  take turns: wait until `pgrep` is clear AND the file is absent, write your name into
  it, run, delete it. `longctx.ts` does this per run rather than per sweep, so a long
  sweep interleaves with someone else's work instead of blocking it for an hour.
- **Interleave the arms tightly**, A B A B, never all of A then all of B. Report medians.
- **~60 s idle between rounds**, and keep the runs short. The machine thermal-throttles
  under sustained load as a matter of course (owner's word, 2026-08-30), and duty cycle
  shows up directly: the same shape measured 23% slower in a 36 s run than in a 9 s one,
  with no thermal flag anywhere.
- **Anchor arm at the start and the end of every session**, with a >3% drift flag between
  them.
- **One model process, nothing else.** Never a test suite and never a second model
  process alongside a bench. Two 20 GB processes fit RAM but not comfort, and the 27B
  Q8_0 at 28.6 GB plus anything else is asking for GPU OOM.
- **On a machine shared with other agents, calibrate against the classic arm's known
  baseline before believing an absolute.** Three separate contended runs read 3x low in
  BOTH arms while the ratio between them stayed put.
- **Never report first-forward prefill as steady state.** llama.cpp's prefill
  thermal-boosts harder than xwen's, settling -17% against -5%, so a first-reps prefill
  ratio is not a steady-state ratio.
- **Never pipe model output through a pager.** `glance` exists; an EOF-spinning llama-cli
  once fed 88 GB into `less` on the laguna side. Scripted llama-cli needs
  `-st -no-cnv </dev/null`.
- **State the power mode next to every number**, per the rule below.

## The power-mode line

Report the `pmset -g` line verbatim as of the session, and **never claim high-power
mode**: it is not positively confirmable from either key.

The key names have caused repeated confusion. Early sessions emitted no `powermode` key
and recorded `lowpowermode 0`; on 2026-08-29 and 2026-08-30 two agents saw `pmset -g`
print `powermode 0` and no `lowpowermode` key. On 2026-09-05 it resolved: the two names
are one key printed differently by different shells. The bench shell said
`lowpowermode 2` while the owner's terminal said `powermode 2` in the same second, after
the owner switched to high performance; 0 is automatic.

The mode moved nothing measurable that day (decode 47.0 to 47.3, prefill 1140 to 1139,
streaming read +4-5% at most; log.md "Ceiling diagnosis"), so figures measured on
automatic stand. It does move Z-Image at 1024x1024, whose render reaches the sustained
budget: -8% on eight steps and a flat 1.87 s plateau against a 2.25 s slide at 24 steps
(2026-09-08, records/zimage-perf.md "The power envelope read"), so an image figure names
the mode value.

## Rates and units

- **Use AMORTIZED rates**: batch dispatches per sync and hold the outputs alive. Never
  per-dispatch. A budget built from per-dispatch numbers sums to 127% of wall.
- **Argue bytes-moved against MEASURED bandwidth, never the nominal figure.** Measured
  2026-09-05 by `ops::bandwidth::tests::bandwidth_sweep` on "automatic" power mode,
  `lowpowermode 0`:

| Quantity | Measured |
| --- | --- |
| streaming read, median | 537-565 GB/s |
| streaming read, best rounds | 575-580 GB/s (87-94% of the 614 nominal) |
| copy | ~517 GB/s |
| 32 MB weight plane | 528-537 GB/s |
| fixed cost per back-to-back dispatch inside one encoder | 2.4-2.7 µs |

- The Q8_0 gemv's **8.41 µs intercept is kernel ramp, not launch floor**; a decode budget
  closes at ~4 µs average per dispatch.
- **Between two arms, compare bytes-moved against time.** The Q4_K FFN gemm reads 3.6x
  fewer weight bytes than the f16 one and takes 2.4x longer, which settles
  bandwidth-versus-kernel with no peak figure involved.

## What the instruments can and cannot do

**The profilers RANK steps; they do not PRICE them.** Both `XWEN_STACK_PROFILE`'s decode
stages and `XWEN_GDN_PROFILE`'s whole line are sync-inflated: two figures off the GDN line
read 2-3x high against amortized benches of the same work, and the prefill stage profiler
reads 2.2x high on a short prompt and has no single deflator on a long one: on
Qwen4-35B-A3B it read 2.3x high on the stages that are flat with context and 1.1 to 1.2x
on the two that grow with it, 2.6x overall at 16k and 1.64x at 131k (2026-12-12). Take every headline from an unprofiled run, and price a step with an
amortized bench or with end-to-end tok/s. `XWEN_GDN_PROFILE`'s decode line is the sharpest
case: it orders the steps within one run and does not time them, overstating each by
roughly its dispatch round trip — the scan reads 3.79-7.19 ms/token there against 1.43 ms
in an amortized bench of the same work. Never quote a decode figure from that line as a
cost.

**The duplicate-dispatch probe prices prefill stages in situ**, with no syncs
(`XWEN_DUP_STAGE`, log.md "Duplicate-dispatch probe"). At 3851 tokens on Flash-Next:

| Stage | In-situ cost of a 3.4 s prefill |
| --- | --- |
| expert gemms | 0.96-1.09 s (28-32% of wall, 73% of `ffn`) |
| MoE glue | 0.40 s |
| hc gates | 0.39 s (gemms 0.14) |
| GDN kernels | 0.23 s (scan 0.16) |
| shared expert | ~0 |
| unpriced | 38% of wall (projections, attention, QSA, PLE, lm_head) |

Price a prefill stage with the probe, never with the profiler or an isolated bench.

**A probe delta is a bound in both directions on a long prompt** (2026-12-12,
Qwen4-35B-A3B at 131k). A copy of a stage that nothing else in the layer waits for
overlaps idle capacity and reads free: the indexer's score duplicate added 1.6 s to a
107 s prefill where the serialized profile charges the indexer 36 s of 185. So a delta
of about zero is a lower bound at prefill, as it is at decode below. And a copy can
over-read: the attention duplicate added 7.5 s over a stretch of cache whose whole
slowdown was 3.4 s. When a zero matters, repeat the copy (`XWEN_DUP_REPS=3`), three
copies not all fitting in idle capacity, and read the stage as a bracket between the
probe and the profile until then
([record](records/qwen4-35b-high-context-cost.md)).

**A host round trip is priced by timing its segments, not by the probe** (`XWEN_QSA_TIMER`,
2026-09-06). The probe cannot see time the GPU spends idle waiting on the host, which is
exactly what a readback-fill-upload cycle costs. The timer drains the device once before
the readback, so the copy is timed apart from the compute it would otherwise wait for,
then times selection, fill and upload on the host and prints the totals after the
prefill; the sum of those four is GPU-idle time and is the cost. Used once, on the QSA
prefill mask's host arm at 128k (`XWEN_QSA_HOST_MASK=1` restores that arm): 102-106 s
of a 563 s prefill, and the device path that replaced it is
[the record](records/qsa-device-mask.md).

**At decode the probe reads differently** (`XWEN_DUP_DECODE`, 2026-09-06). A decode copy
has no buffer hazard against its original, so a delta above zero is only a FLOOR for that
stage, and a delta of about zero means the stage overlaps itself, never that it is free.
The probe therefore cannot price a latency-bound decode stage. Measured: the shared expert
floors at 0.43 ms of a 19.65 ms token, while MoE glue and the router projection both read
zero.

**The image pipeline has its own profiler and its own deflator** (`XWEN_ZIMAGE_PROFILE=1`,
2026-09-07). `XWEN_ZIMAGE_PROFILE=1 xwen image --prompt <text> --width 1024 --height 1024`
prints two tables at the end of the run: the transformer's per-stage milliseconds as a
mean per step over steps 2 through 8, split by phase so the refiners and the 30 main
layers are separate, and the VAE decode's per-stage milliseconds for the one decode. The
same warning as above applies and then some. Beyond the syncs, candle's
`wait_until_completed` calls `drop_unused_buffers`, so every mark evicts the buffer pool
and the next op re-allocates and re-zeros a power-of-two-rounded buffer. Measured
inflation against the same run's unprofiled steady state is 1.39x for a 1024x1024 step,
1.60x at 512x512, 1.45x for the VAE at 1024x1024 and 1.57x at 512x512. Within a table the
rows are not equally inflated: the four gemm rows and the sdpa row are single large
dispatches and hold up better than the small elementwise and copy rows, which carry most of
the inflation and read about 1.9x high. But no row is a measurement (2026-09-08): the gemm
rows carried 1.19x on the merged tree, and `ffn.w1w3` read 24.5 TFLOP/s profiled against
37-45 isolated because every mark's eviction makes the next dispatch first-touch its 169 MB
intermediate. Rank with the table and price an op with `cargo test --release --test
zimage_microbench -- --ignored --nocapture`, the ignored bench that holds the gemm, sdpa,
flash-attention, conv and elementwise arms at the model's own shapes (decisions.md "A
profiled row that shows a fusion win is not a result until the fusion is confirmed
unprofiled"). And quote a 1024x1024 step as a range with its ramp, "1.35 s first step rising
to 2.0-2.1 s by step 8" on master e5d9775, never as an 8-step mean and, since 2026-09-08, not
as one steady number either: the ramp is 55% where it was 20%, and `powermetrics` read it as a
hardware clock limiter that settles at 25-35 W and 900-1150 MHz within six seconds, so a
kernel is priced twice, full-clock time on the first three steps and joules at the plateau.
`scripts/zimage-power.sh` from a sudo shell is the instrument and
`scripts/zimage-power-summary.ts` bins its trace by step (decisions.md "A Z-Image step is
quoted at steady state").

**Neither instrument sees occupancy.** A kernel that leaves the GPU mostly idle is
invisible to both the byte budget and the probe; see the third refinement under
[perf-state.md](perf-state.md)'s Ceilings, where a dispatch that read zero on the probe
was worth +10.3% once its threadgroup count changed.

## Memory

Anonymous RSS lies under mmap, because the weights are file-backed. Judge memory by
footprint (`footprint <pid>`), not RSS.

## Prefix-cache hit rate

`bun scripts/cache-hitrate.ts [--model <substring>]` reads `~/.local/state/xwen/metrics.jsonl`
and tables, for every request whose session's previous request succeeded at 5000+ tokens,
whether it reused at least half of that previous turn, bucketed by how many OTHER sessions
the server served in between. It is the instrument that sized the cache budget
(decisions/serving.md "A host byte budget bounds the warm conversations"); the 0 and 1
rows are what any two-slot cache serves, the 2+ rows are what the budget buys.
