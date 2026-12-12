# Perf state

The current figures, one place. Every number here is the latest measurement of that
thing; the story of how it got there lives in [the log](log.md) and its records, and the
reasoning behind the choice that produced it lives in [decisions](decisions.md).

## How to read this table

- **Within-session ratios are the claims.** A drafted figure is a gain over the plain arm
  of its OWN sweep, and an A/B figure is a gain over the classic arm measured in the same
  rounds. Differencing two numbers from different sessions is not a result.
- **Levels drift between sessions.** The 27B's plain level moves session to session (a
  31.7 tok/s code figure at p_min 0.3 read 36.5-37.6 in the next day's own 0.3 arm), and
  Flash-Next's does too (a classic arm read 50.5 in one session where the morning's read
  51.2). Compare only inside a session.
- **Never claim high-power mode.** The `pmset -g` line is reported verbatim as of the
  session and nothing more is inferred from it. Where the source did not record a line,
  the column says so rather than guessing. See [benching.md](benching.md) for the key
  confusion behind those two spellings.
- **Take headline numbers from unprofiled runs.** The per-step profilers rank steps and
  do not price them ([benching.md](benching.md)).
- Ranges span the medians the shipped configuration was measured at, over interleaved
  rounds.

## Current figures

| Checkpoint | Figure | Value | Measured | Power line as recorded |
| --- | --- | --- | --- | --- |
| Qwen3.6-27B | plain decode | 24.8-25.3 tok/s | 2026-08-08, commit not recorded | `lowpowermode 0` |
| Qwen3.6-27B | drafted decode, code | 37.5-38.2 tok/s (+46-52% over its own plain arm) | fitted 2026-08-08 | `lowpowermode 0` |
| Qwen3.6-27B | drafted decode, chat | 36.8-37.4 tok/s (+46-52%) | fitted 2026-08-08 | `lowpowermode 0` |
| Qwen3.6-27B | prefill @880 | 702 tok/s (chunk 512) | 2026-07-29, not re-measured; recorded as `@925` at the time, which is the fixture's NAME | not recorded |
| Qwen3.6-27B | prefill @3851 | 445 tok/s (chunk 512) | 2026-07-29, not re-measured; recorded as `@4k` at the time | not recorded |
| Qwen3.6-35B-A3B | plain decode | 127.0 tok/s | 2026-09-06, 24c4069; the `XWEN_ROUTER_MV_CLASSIC` arm read 115.1 in the same session, so +10.3%, ahead in every round | not recorded |
| Qwen3.6-35B-A3B | drafted decode, code | 133.6-134.8 tok/s (+26-28%) | fitted 2026-08-08, against the pre-fold plain level; superseded 2026-09-06: reads below plain; off by default | `lowpowermode 0` |
| Qwen3.6-35B-A3B | drafted decode, chat | 122.3-123.7 tok/s (+15-17%) | fitted 2026-08-08, against the pre-fold plain level; superseded 2026-09-06: reads below plain; off by default | `lowpowermode 0` |
| Qwen3.6-35B-A3B | presence penalty A/B, code, 256 tokens | plain 126.5 (p 0) / 126.9 (p 1.5); drafted 121.1 at 63.0% acceptance (p 0) / 119.6 at 59.4% (p 1.5) | 2026-09-06, pinned build of the penalty tree, 3 interleaved reps, medians | `lowpowermode 0` |
| Qwen3.6-35B-A3B | prefill @3851 | 2634 tok/s at chunk 2048, 2429 at 512 | 2026-08-30 | `powermode 0` |
| Qwen3.6-35B-A3B | prefill @3803 | 3081-3090 tok/s after the FFN-glue levers; the same sweep's all-classic arm read 2746-2755 | 2026-08-30 | `powermode 0` |
| Qwen3.8-27B | plain decode | 23.7-24.8 tok/s | 2026-08-15 | `lowpowermode 0` |
| Qwen3.8-27B | drafted decode, code | 34.4-35.7 tok/s (+44-45%), acceptance 80.0% | fitted 2026-08-15 at p_min 0.7, depth 4 | `lowpowermode 0` |
| Qwen3.8-27B | drafted decode, chat | 33.1-34.0 tok/s (+37-38%), acceptance 77.8% | fitted 2026-08-15 at p_min 0.7, depth 4 | `lowpowermode 0` |
| Qwen3.8-27B | prefill | no figure of its own; it runs the dense 27B graph | | |
| Flint | plain decode, short / @3654 / @38,024 | 122.7-134.1 / 121.0-127.0 / 77.6-94.4 tok/s; detail below, "Flint, a design target with no figure yet" | 2026-10-26, 91ef40a, shared machine | `lowpowermode         2` |
| Flint | prefill @3654 / @38,024 | 2817-2891 / 1067-1415 tok/s (chunk 2048) | 2026-10-26, 91ef40a, shared machine | `lowpowermode         2` |
| Qwen4-35B-A3B | plain decode @596 / @3851 / @65,301 / @130,733 | 87.9 / 82.8 / 80.0 / 76.8 tok/s; supersedes the three decode rows below, which stay as the paired history; detail below, "Quiet re-measure on 88b809b" | 2026-12-12, 88b809b, quiet window | `lowpowermode         2` |
| Qwen4-35B-A3B | prefill @596 / @880 / @3851 / @15,864 / @65,301 / @130,733 | 2678 / 3112 / 3853 / 3004 / 1768 / 1271 tok/s (chunk 4096 while the cache holds at most 16,384 tokens); supersedes the four prefill rows below | 2026-12-12, 88b809b, quiet window | `lowpowermode         2` |
| Qwen4-35B-A3B | drafted decode, GREEDY, `--draft official` at the registry values (MTP head, p_min 0.5, depth 3, no auto-pause); off by default, and under sampling with thinking on it reads below plain on twelve of seventeen prompts, "Qwen4-35B-A3B drafted by its MTP head" below | code 98.8 tok/s (+10.6% over its own plain arm at 89.3), chat 107.0 (+19.6% over 89.5), a 4047-token code prompt 97.3 (+17.7% over 82.7), a 3678-token chat prompt 97.4 (+17.6% over 82.8) | 2026-12-12, 88b809b, quiet window, four interleaved rounds | `lowpowermode         2` |
| Qwen4-35B-A3B | plain decode @596 / @3851 | 85.6 / 81.1 tok/s, against 77.3 / 73.6 for 0cd7a8b in the same rounds (+10.7% / +10.2%); detail below, "Qwen4-35B-A3B, a design target with no figure yet" | 2026-12-07, 4597170 | `lowpowermode         2` |
| Qwen4-35B-A3B | plain decode since 2d8529a, RELATIVE only | +2.5% @596 and +2.3% @3851 against 4597170 by paired A/B on a shared machine; no absolute figure, the row above is the last one measured and a quiet re-measure is due | 2026-12-07, 2d8529a | `lowpowermode         2` |
| Qwen4-35B-A3B | plain decode @131,411, before the fused hc gate | 69.8 tok/s, not re-measured on 4597170 | 2026-12-07, 0cd7a8b | `lowpowermode         2` |
| Qwen4-35B-A3B | prefill @880 / @3851 / @131,411 | 2681-2695 / 2776-2792 / 1018 tok/s (chunk 2048) | 2026-12-07, 0cd7a8b | `lowpowermode         2` |
| Qwen4-35B-A3B | prefill since 03325f1, RELATIVE only | +10.0% @3851, +21.2% @16,415 and +33.1% @65,509 against 2d8529a by paired A/B on a shared machine; no absolute figure, the row above is the last one measured and a quiet re-measure is due | 2026-12-08, 03325f1 | `lowpowermode         2` |
| Qwen4-35B-A3B | prefill since 354a75e, RELATIVE only | on top of the row above at 3851 tokens, each paired against the commit before it: +8.3 to +8.8% (61c4c81 with 96e45e7), +1.8 to +2.6% (652e873), +1.1 to +2.0% (354a75e); about +24% since 2d8529a by arithmetic, not a measurement; the prefill ledger is closed and the quiet re-measure is due ("The prefill ledger is closed after 354a75e", below) | 2026-12-08, 354a75e | `lowpowermode         2` |
| Qwen4-35B-A3B | prefill since d714f7c, RELATIVE only | on top of the row above, one binary with each lever switched off: +9.5% @3851 (3 valid quads, +9.0 to +10.0), +8.7% @15,864 (1 valid quad) and +1.8% @596; the 4096 chunk alone +7.6% @3851 and +7.4% @15,864, the z reorder alone +3.5% and +0.9%; no absolute figure and the quiet re-measure is still due ("The ledger was reopened on 2026-12-11", below) | 2026-12-12, d714f7c | `lowpowermode         2` |
| Qwen3.8-Flash-Next | plain decode @596 | 54.0 tok/s (54.1, 54.0, 53.9); supersedes the row below | 2026-12-12, 88b809b, quiet window, three rounds | `lowpowermode         2` |
| Qwen3.8-Flash-Next | prefill @596 / @3851 | 1413 / 1824 tok/s (1399, 1416, 1413 and 1814, 1824, 1841; chunk 2048); supersedes the 1140 @3851 row below | 2026-12-12, 88b809b, quiet window, three rounds | `lowpowermode         2` |
| Qwen3.8-Flash-Next | plain decode @596 | 52.9 tok/s | 2026-09-06, 24c4069; its `XWEN_ROUTER_MV_CLASSIC` arm read 50.5 in the same rounds, so +4.8%, ahead in all three | not recorded |
| Qwen3.8-Flash-Next | plain decode by context | 46 tok/s below the 2048 indexer budget, 44-45 at 3.8k-32k | 2026-08-30, after the QSA block-key cache, fused gather and device-side selection | `powermode 0` |
| Qwen3.8-Flash-Next | plain decode, 2..8-token forwards | 149.7 tok/s at chunk 8, 108.9 at 4, 68.1 at 2; the `XWEN_HC_GATE_CLASSIC` arm read 93.2 / 69.5 / 38.6, so +57-76% | 2026-09-06, every forward forced to n tokens with `XWEN_PREFILL_CHUNK` | not recorded |
| Qwen3.8-Flash-Next | drafted decode | none; the checkpoint ships no drafter and decodes plain, saying so | | |
| Qwen3.8-Flash-Next | serve decode | 42-47 tok/s through 32k, at parity with `generate` | 2026-08-30 | `powermode 0` |
| Qwen3.8-Flash-Next | prefill @131424 | 428-456 tok/s (288-307 s, four repetitions), peak footprint 31 GB, after the sparse-tile attention (282-296 and 28 GB on the device mask alone earlier the same day, 231 and 59 GB that morning on the host selection) | 2026-09-06, [record](records/qsa-sparse-prefill.md) | `lowpowermode 2` (owner-set high performance; the 282-296 row was on automatic) |
| Qwen3.8-Flash-Next | prefill @3851 | 1140 tok/s (1010 before the device-side PLE gate and conv, +12.8%) | 2026-09-05 | `lowpowermode 0` |
| Qwen3.8-Flash-Next | prefill @880 | 1262 tok/s (1118 before it, +12.9%) | 2026-09-05 | `lowpowermode 0` |
| Qwen3.8-Flash-Next | prefill @530 | ~796 tok/s | 2026-08-29, after the P3 kernel pass | `powermode 0` |
| Qwen3.8-Flash-Next | prefill @7606 | ~860 tok/s after the FFN-glue levers, against 766 in the all-classic arm | 2026-08-30 | `powermode 0` |
| all Q4_K_M checkpoints | load | 2.8-3.0 s; a cold first run adds ~9 s of Metal pipeline compilation | recorded alongside the 2026-08-30 prefill figures, checkpoint not named | not recorded |
| all Q4_K_M checkpoints | memory | 19.2 GB resident at max_ctx 8192 | recorded alongside the 2026-08-30 prefill figures, checkpoint not named | not recorded |

Notes on individual rows:

- **The 35B fold has not been re-swept with drafting**, so both drafted 35B figures are
  against the pre-fold plain level. **The 2026-09-06 penalty A/B read drafting BELOW
  plain on the 35B at penalty 0 (121.1 vs 126.5, code prompt, 256 tokens)**: after the
  router gemv lifted plain by 10%, the drafted arm on that prompt no longer clears it.
  One prompt, one length; ledgered as a measured item in "Drafting".
- **The dense 27B keeps chunk 512.** It reads 5-6% slower at 2048 (650/599 vs 608/571,
  2026-08-30); the MoE checkpoints use 2048. `XWEN_PREFILL_CHUNK` overrides, and the rule
  is `Arch::prefill_chunk_default` (decisions.md "The prefill chunk is per architecture").
- **The Flash-Next prefill rows were measured beside 77 GB of weights, where the current
  default file measures 93.2 GB resident** (2026-09-17). The 131424 row's 31.0 GB peak had
  16 GB of GPU working set that a run today does not. Since the same day Flash-Next's
  chunk narrows with the cache past 49,152 positions — 2048, then 1024, then 512 above
  98,304 — so the 131424 row is no longer the shape that produced it, and its prefill rate
  at the narrower chunk is unmeasured (records/gpu-working-set.md). Flash-Next's rows above
  49k are due a retake; the 35B-A3B's are not, it being the architecture the taper
  deliberately leaves alone.
- **The router-gemv session of 2026-09-06 reported Flash-Next prefill unchanged at 1171**
  without restating the prompt length; the length-tagged prefill rows above are the ones
  to quote.
- **The bench fixtures are named after laguna's tokenizer, not this one** (2026-09-06).
  `tests/fixtures/bench-prompts/prefill-925.txt` is 880 tokens under the Qwen tokenizer,
  `prefill-4k.txt` is 3851 and `decode-630.txt` is 596; the files are wikitext-2 English
  prose and nothing about them is checkpoint-specific. The names are kept because
  `scripts/bench.ts`, the log and the records all reach them by name. So `@925`, `@4k`
  and `@630` anywhere in this repo are FILE NAMES, and the counts to quote are 880, 3851
  and 596 — which is what every row measured since 2026-08-29 already does.
- **llama.cpp on the same Flash-Next file, in the same hour as the 2026-08-29 arm, ran
  789 prefill / 41.4 decode** (`pmset -g` said `powermode 0` that session).
- **Flash-Next decode is bimodal round over round** (~42 vs ~44 at the pre-fold level) and
  unexplained.
- **Cross-drafter comparison, 2026-08-15**, the only honest way to compare the two drafter
  kinds, same machine and same hour: the 3.6-27B's DFlash head runs 1.50x/1.47x over its
  own plain arm where the 3.8-27B's MTP head runs 1.45x/1.38x over its own. Same trunk
  geometry, so the block drafter is still the stronger drafter; the MTP head closes most
  of the gap and is worth roughly ten times less KV, 4 KiB/token against 40.

## Long context

Measured 2026-09-06 by `scripts/longctx.ts` against a pinned worktree build of 4a66616,
`lowpowermode         0` with no high-power claim. Medians of two interleaved
repetitions per length, lengths run A B A B rather than all reps of one length in a row.
The prompt is repo prose cut to the token target against the checkpoint's own GGUF vocab
and fed through the chat template with a 160-token thinking floor, which is what keeps
decode a rate at every length: a raw continuation of a cut-off document emits an
end-of-generation token almost immediately, and a 32768-token raw run decoded 28 tokens
in 0.67 s before this harness stopped asking it to.

Every figure below is at one large model process with another agent's builds on the same
CPU; treat the absolutes as this session's and the shape as the finding.

**Qwen3.6-35B-A3B, plain.**

| Prompt tokens | Prefill tok/s | Prefill wall | Decode tok/s | Peak footprint |
| --- | --- | --- | --- | --- |
| 8201 | 2326 | 3.6 s | 96.4 | 12.0 GB |
| 32879 | 1586 | 20.8 s | 78.9 | 14.0 GB |
| 65554 | 1145 | 57.3 s | 60.3 | 25.0 GB |
| 131382 | 668 | 196.6 s | 36.8 | 50.5 GB |

**Qwen3.8-Flash-Next, plain.**

| Prompt tokens | Prefill tok/s | Prefill wall | Decode tok/s | Peak footprint |
| --- | --- | --- | --- | --- |
| 8243 | 925 | 8.9 s | 47.1 | 20.0 GB |
| 32921 | 584 | 56.3 s | 46.0 | 20.0 GB |
| 65596 | 403 | 162.7 s | 46.9 | 27.0 GB |
| 131424 | 428-456 | 288.1-306.7 s | 44.4-48.6 | 31.0 GB |

The 131424 row was retaken twice on 2026-09-06: by [the QSA device-mask
arc](records/qsa-device-mask.md) (282-296 tok/s, 28 GB) and then by [the sparse-tile
attention](records/qsa-sparse-prefill.md), which is the row shown, four repetitions in
owner-set high performance mode; on the host-selection path the envelope had measured
it at 231 / 569.3 s / 41.9 / 59.0 GB. The other three rows predate that
arc and their prefill figures are conservative: the same arc's greedy check read the 8243
row at 947.8 on the host arm against 1096.5 on the device arm, +15.7%, one repetition
each.

Three things to read off these:

- **Flash-Next decode is flat where the 35B's is not.** 47.1 to 46.9 tok/s from 8k to
  64k, then 41.9 at 128k, against the 35B's 96.4 falling to 36.8 — a 62% loss on the
  dense-attention checkpoint against 11% on the sparse one, and none of that 11% before
  64k. QSA is doing exactly what it is for, and the 2026-08-30 "44-45 at 3.8k-32k" row
  extends to 64k unchanged. On the 35B, long-context decode is a different regime from
  the headline 127.0 and should never be quoted from it.
- **Prefill falls on both, and it is the wall an operator actually hits.** A maximal
  prefill is 197 s on the 35B and was 569 s on Flash-Next, 445-463 s after the QSA
  device mask and 288-307 s after the sparse-tile attention the same day; Flash-Next is
  still slower per token at every length, and the probe now says why on both: attention
  is 77-81% of the 35B's 128k prefill and was 52% of Flash-Next's. The
  231 tok/s floor is what `queue_timeout` is derived from (decisions/serving.md), and it
  stays at 231 on purpose: a floor that only rises keeps the timeout conservative.
- **Peak footprint quadrupled on the 35B**, 12.0 to 50.5 GB, on weights of 20.4 GB and a
  KV cache of 2.6 GB at 131072 — so ~28 GB of the peak was neither. It was the prefill
  mask, and building it on the device fixed it: the same 131072 run now peaks at a flat
  **17 GB against 42-69 GB** on the host path, measured in the same binary with
  `XWEN_HOST_MASK=1` as the control arm. Flash-Next did not move (59 GB either way)
  because its QSA indexer built its own host mask per sparse layer per chunk; that mask
  moved to the device later the same day and the peak is 28 GB since
  ([the QSA device-mask record](records/qsa-device-mask.md)). See
  [the long-context envelope record](records/long-context-envelope.md).

The prefill-mask A/B itself, one repetition per arm on the working-tree build, both arms
in the same binary:

| Checkpoint, 131072 tokens | Prefill tok/s | Decode tok/s | Peak footprint |
| --- | --- | --- | --- |
| 35B-A3B, host fill | 667.8 | 37.0 | 42 GB |
| 35B-A3B, device build | 659.2 | 36.6 | 17 GB |
| Flash-Next, host fill | 230.8 | 41.9 | 59 GB |
| Flash-Next, device build | 230.9 | 42.1 | 59 GB |

A dead heat on time on both checkpoints. Do not quote the device mask as a throughput
win; it is a memory win on the dense-attention path and nothing else.

## Ceilings

Measured 2026-09-05 for Flash-Next (log.md "Ceiling diagnosis"; decisions.md "Ceilings"),
refined 2026-09-06. These are what rank the remaining levers.

**Decode.** A token reads 6.33 GB of weights plus ~0.3 GB of state and KV, which is
11.7-12.3 ms of its 21.3 at the measured bandwidth, so the bytes-only ceiling is
**81-86 tok/s**. The other ~9 ms is ~1740 dispatches in a mostly dependent chain
(hc 672, MoE 576, GDN 252) at ~4 µs average, a residual between the measured 2.5 µs floor
and the 8.4 µs gemv intercept, plus 3 syncs and the serial scan. Decode is not CPU-bound
(3.7 ms CPU per token) and not command-buffer-bound.

**Prefill.** At 3851 tokens it runs 13.7 TFLOP/s end to end on 12.07 GFLOP/token. The
dispatch floor is under 1%, weight re-reads 9% (inside the gemm time, a lower bound), and
the expert gemms 14-43% (an amortized bench says 43%, two in-situ A/Bs bracket it lower;
~12 TFLOP/s isolated, dequant-bound by the 2026-08-30 code reading).

**The levers are dispatch COUNT for decode and the expert gemm plus hc glue for prefill,
never per-kernel bandwidth.** Three refinements to that budget, all measured:

1. The fused hc gate (2026-09-05) removed 384 launches and measured +9% against the
   budget's +7.8%, confirming the attribution in situ. The hc population is now 288 and
   ~1356 launches remain per token below the indexer budget.
2. The ~4 µs average is an average over launches of very different byte weight. It
   predicts only a fusion whose launches carry under ~2 MB, less than ~4 µs of traffic at
   rate, AND sit on the dependent chain (2026-09-06, log.md "Fused MoE shared expert").
   The shared expert's five launches per layer were byte-bound at ~535 GB/s, so removing
   192 of them recovered the gaps only, +0.6% against +3.5-4% predicted. Byte-bound or
   overlapped launches yield their gaps, never the budget figure. The MoE population is
   384 after that fusion, 12 dispatches per layer having become 8.
3. **Occupancy is a third class of decode cost beside bytes and launch gaps** (2026-09-06,
   log.md "Router projection on a 256-threadgroup gemv"). The router projection read zero
   on the probe and 4% of a token's bytes on the budget, yet moving it off candle's
   8-threadgroup mlx gemv onto a 256-threadgroup vendored one was worth +10.3% on the 35B
   and +4.8% on Flash-Next. A kernel that leaves the GPU mostly idle is invisible to both
   instruments. The audit that would find the rest, threadgroup count against bytes for
   every decode dispatch, is ledgered and unbuilt.

## Dense Qwen3-4B, which is not a design target

Kept apart from the table above on purpose. The design target names the Qwen 3.6 and 3.8
GGUF checkpoints; Qwen3-4B is in the repo as a correctness target and as the
conditioning encoder (decisions.md "Dense Qwen3-4B is a full checkpoint AND the
conditioning encoder"), so these figures exist to be known, not to be improved. Nothing
here ranks a lever.

Measured 2026-09-07 on the release binary of c05d631, plain decode with `--no-draft`
(there is no drafter for this architecture), batch 1. `pmset -g` read `lowpowermode 2`;
no high-power claim. **One caveat that would disqualify these as A/B numbers**: CPU-only
debug builds were running in the background, which the benching rules forbid beside a
bench. They are single-configuration levels with nothing to compare against inside their
own session, so the contention costs accuracy and cannot flip a comparison.

| Figure | Value |
| --- | --- |
| plain decode, 7-token prompt, 256 tokens | 63.1 tok/s |
| plain decode at a 3890-token context, 128 tokens | 55.9 tok/s |
| prefill @3890 | 3416, 3432, 3433 tok/s over three runs |

**Both are close to their ceilings, and that is the finding.** Decode reads all 4.022 G
BF16 parameters per token, 8.04 GB (7.27 GB of layers plus the 0.78 GB tied head, read in
full because the logits need every row), plus 147 KB of KV per context token, 0.57 GB at
3890. At the ~535 GB/s this repo measures for byte-bound kernels that is a bytes-only
ceiling of 66.5 tok/s short-context and 62 at 3890, so the measured figures are **95% and
90% of them**. The residual is the 36-layer dependent dispatch chain, which is a far
smaller population than the MoE checkpoints carry. Prefill at 3890 costs ~8.4
GFLOP/token (7.27 of layers, ~1.15 of causal attention), so 3433 tok/s is ~29 TFLOP/s end
to end, inside the 28-36 TFLOP/s the Metal-4 tensor gemm measures in isolation: **prefill
runs at the gemm's own rate**, with a ceiling of 3300-4300 depending where in that range
this hardware's peak sits. There is no cheap lever on either, which is the answer this
section exists to give rather than a problem it poses.

## Z-Image-Turbo, a time per image and not a tok/s target

Kept apart from everything above for the same reason the 4B is: image transformers are in
scope as a correctness target, and this figure exists so that it can be known
(decisions.md "Diffusion image transformers are in scope, held to correctness bars
first"). Nothing here ranks a lever, and nothing here justifies a change to the language
models' hot path.

Measured 2026-09-08 on a dev-tree release build of master e5d9775, which is **not a pinned
binary**, batch 1, 8 steps, no CFG, warm, nothing else on the GPU. `pmset -g` read
`lowpowermode 0`; no high-power claim
([records/zimage-perf.md](records/zimage-perf.md) "Results on master e5d9775, clean").

| Figure | 1024x1024 | 512x512 |
| --- | --- | --- |
| transformer step, first step of a warm run | **1.35 s** (was 1.78 that morning, 3.06 the day before) | 0.35 s |
| transformer step, by step 8 | **2.0-2.1 s** (was 2.15) | 0.39-0.40 s |
| eight steps together | 14.1-16.1 s (was 17.2 at the old plateau) | 3.1 s |
| VAE decode | **1.36-1.44 s** (was 5.19; one run of three read 1.78) | **0.26 s** (was 1.06-1.10) |
| render, 8 steps plus the decode | **15.5-17.5 s** (was ~21.5) | ~3.4 s |
| total wall, one image, warm | 22-25 s (was ~25, and 50.2 on 2026-09-07) | **8.1 s** (was 8.6, and 14.7) |

**A step is a range with its ramp now, not a steady number.** Three warm runs read, step by
step, 1.62 1.81 2.33 2.14 2.09 2.12 1.96 2.02; 1.47 1.56 1.65 1.71 1.80 1.93 2.04 3.27; and,
after a cold page cache, 1.35 1.36 1.61 1.77 1.94 1.91 2.06 2.12. The first step fell 1.78 to
1.35 s (24%) and the isolated attention kernel is 3.5x faster, yet the step still reaches
1.9-2.1 s by the eighth, so the plateau moved 0.1-0.2 s. The ramp is 55% over eight steps
where it was 20% that morning and 17% the day before. That is the signature of a power or
thermal cap, faster kernels reaching the throttle sooner and the step past it governed by
the envelope rather than the kernel. **Confirmed the same evening by `powermetrics`, and it
is a hardware clock limiter**: GPU frequency 1620 MHz at step 2 falling to 1100-1160 by step
5 and to 875-1016 by step 20 of a 24-step run, power 86-89 W falling with it to 33-36 W and
then 22-29 W, the GPU 96-100% active and the driver requesting the top P-state on every
sample, and the OS thermal pressure level Nominal throughout. Not a power cap, since power
falls rather than holding a ceiling; not the driver; not starvation. The sustained operating
point is 25-35 W at 900-1150 MHz, reached in about six seconds, on a MacBook in automatic
power mode on AC. At the plateau a kernel converts to wall time through its energy per unit
of work, not its full-clock FLOP/s, which is why the third arc's 3.5x attention kernel moved
step 8 by 5% ([records/zimage-perf.md](records/zimage-perf.md) "The power envelope read",
decisions.md "A Z-Image step is quoted at steady state", as amended). Quote "1.35 s first
step rising to 2.0-2.1 s by step 8". **High Power Mode (`powermode 2`) raises the sustained
budget to about 34 W and holds 1100 MHz flat**: the first three steps are identical, step 8
reads 1.67 s against 1.78, eight steps 11.99 s against 13.01 (-8%), and a 24-step run stops
sinking at 1.87 s where automatic reaches 2.25. The figures on this page are automatic mode;
a run in High Power says so by its `pmset` line.

**Step count, measured 2026-09-08 on a pinned build of eeec7bb**, warm, same seed and prompt,
the pipeline being bit-deterministic across repeats. 8 is the default and what the parity
gate grades; the others are `--steps` on the CLI, `steps` on the route and `xwen serve
--image-steps` as a server-wide default ([records/zimage-perf.md](records/zimage-perf.md)
"Step count priced").

| steps | 1024x1024 render | 512x512 render | what the image does |
| --- | --- | --- | --- |
| 8 | 13.97 s | 3.01 s | the reference |
| 6 | 10.80 s, -23% | 2.25 s, -25% | a different, equally finished painting on the lighthouse; the portrait keeps its skin and stubble |
| 4 | 7.32 s, -48% | 1.55 s, -49% | softer sky and water on the lighthouse; the portrait loses skin, stubble and eye detail |

The 8-step render of 13.97 s sits under the 15.5-17.5 s quoted above because this session's
ramp read +31% over eight steps (1.37 to 1.80 s) where the clean e5d9775 runs read +55%; the
first step matched. That spread is the envelope question, unchanged.

**ControlNet cost, measured 2026-09-08 on a pinned build of aee38d5.** 512x512, eight
steps, saved caption/noise tensors, the same supplied Canny map, scale 0.75 and window
`[0,0.8)`. No text encoder. Three warm interleaved base/lite/full rounds, 60 seconds
idle between rounds, after a complete warm-up round. The power line throughout was
` lowpowermode         2`.

| Arm | Logged step + decode intervals | Added interval time | Approximate CLI wall after load |
|---|---:|---:|---:|
| Base | 2.95 s | baseline | 3.0 s |
| Lite 2602 8-step | 3.77 s | 0.82 s, 27.8% | 3.9 s |
| Full 2602 8-step | 4.91 s | 1.96 s, 66.4% | 5.1 s |

The first logged step includes pending GPU control preparation: the control VAE encode
is enqueued before the timer and completed by the step's readback. The interval sum
therefore excludes some host setup, but not all control encoding. CLI wall minus load
includes preparation and PNG writing and is approximate because both inputs round to
0.1 seconds. Later active steps read 0.33–0.34 s for base, 0.39–0.40 s for lite and
0.53–0.65 s for full; full's upper end appeared in the last round. The warm baseline
anchor moved 2.96 to 2.95 s, -0.34%, below the 3% drift flag. These figures do not price
1024x1024's sustained clock envelope or HTTP residency. Protocol and limitations:
[control record](records/zimage-controlnet.md).

| Figure, resolution-independent | Value |
| --- | --- |
| encode, 20-39 tokens | 6-11 ms warm, 166 ms cold |
| transformer + VAE load | 3.5-5.0 s warm, 44.7 s after a cold page cache (fp32 to bf16 cast) |
| text encoder load | 0.8-1.2 s warm, 3.3 s cold |

A 1024x1024 step is about 62 TFLOP, so **the 1.35 s first step is roughly 46 TFLOP/s end to
end** and the 2.0-2.1 s eighth step about 30, against 29 at the old 2.15 s plateau, 17 at
3.6 s and 11.6-12.4 before any of this work. The four gemms are 46.7 TFLOP; at the 37 TFLOP/s
the kernel measured in isolation on 2026-09-07 they alone would be 1.26 s, more than the
first step leaves after attention, so the cool chip runs the gemm above any isolated figure
taken on a warm one (the FFN arc's isolated gemm spanned 37 to 45 TFLOP/s across a session).
**Attention runs on the tensor units now**: `ops::flash_attn_tensor` reads 45.1 TFLOP/s
isolated at 30 x 4128 x 128 against the steel copy's 13.1, and profiled `attn.sdpa` fell 698
to 231 ms, the fifth row of the table where it was the second. **The VAE decodes on a direct
conv at 10-11 TFLOP/s** against candle's 1.2-4.4, and its profiled table now reads 1395 ms
against 1.36-1.44 s real, so the decode's marks cost almost nothing with the im2col buffers
gone. Where a step goes, on master e5d9775, PROFILED milliseconds for ranking only
(`/tmp/arc3-1024-prof.log`, 3121 ms of table against a 1.35-2.1 s step):

| row | profiled ms per step |
| --- | --- |
| `ffn.w1w3` | 863 |
| `attn.qkv` | 392 |
| `ffn.w2` | 272 |
| `ffn.silu_mul` | 254 |
| `attn.sdpa` | 231 |
| `attn.norm+scale` | 184 |
| `attn.qknorm` | 138 |
| `ffn.norm+scale` | 124 |
| `attn.transpose` | 121 |
| `attn.rope` | 119 |
| `attn.out` | 85 |
| `attn.untranspose` | 58 |
| the two gated residuals | 26 each |

**No deflator is quoted for this table**, and the reason is a rule rather than an omission:
the previous deflators were fitted against a 2.15 s plateau that no longer exists, and the
2026-09-08 refutation of the SwiGLU store showed a gemm row can carry the whole cost of its
intermediate's re-allocation (`ffn.w1w3` at 24.5 TFLOP/s profiled against 37-45 isolated).
Take a rate from `tests/zimage_microbench.rs` and never from a row (decisions.md "A profiled
row that shows a fusion win is not a result until the fusion is confirmed unprofiled"). The
ranking with what is left is [records/zimage-perf.md](records/zimage-perf.md) "Lever
ledger": gemm launch fusion unpriced, the elementwise tail bounded by the residual at
~0.1-0.3 s a step, the VAE mid-block attention ~0.1 s, and the power envelope as the
instrument that prices all of them.

Footprint was **not measured**: `footprint`, `ps` and `vmmap` were all refused from the
agent sandbox. The load figures
predict about 20 GB resident (7.6 GB encoder, 12.3 GB bf16 transformer, 0.34 GB f32 VAE)
plus activations, and measuring it from a user shell is a ledger item. One residency fact
came out of reading the VAE path rather than measuring it: candle's im2col conv rounds
its 9x-inflated buffer up to a power of two and pools it without ever freeing, so a
process that has decoded once at 1024x1024 holds a 16 GB Metal private buffer for its
lifetime. That was the candle arm; the direct conv path of 2026-09-08 allocates no im2col
buffer, so on the default `XWEN_ZIMAGE_VAE=xwen` arm that bucket should be gone, at the cost
of about 200 MB of permuted f32 weight planes beside the candle copies. Still unmeasured.

Earlier readings, kept as history. The first ones, 2026-09-07 on 493ae2e before any
performance work, were 5.0-5.5 s per 1024x1024 step, VAE 4.86-5.11 s, total wall
51.7-52.5 s warm and 82.3 s cold. After the tensor-gemm arc that evening (e54801f,
ab1cde2) the step read 3.6 s steady and 3.06 s first at 1024x1024, 0.63-0.68 s at 512x512,
and a warm image 37.7 s and 10.3 s. After the rope-and-norm and flash arcs of 2026-09-08
(bee11da, 66e7202, merged as e630ebb) the step read 2.15 s steady and 1.78 s first, the VAE
5.19 s untouched, a warm image ~25 s and 8.6 s, 29 TFLOP/s end to end; the two arcs composed
almost perfectly, 2.62-2.74 and 3.42-3.46 alone off a 3.55-3.67 base. At that state a merged
profiler pass fitted two deflators, 1.19x on the gemm and sdpa rows and about 3x on the
elementwise ones, putting a step at 1.26 s of gemms, 0.53 s of attention and 0.34 s of
everything else; the gemm half of that fit was later shown to carry the pool eviction too
([records/zimage-perf.md](records/zimage-perf.md) "The merged profile, and the deflator
refitted").

**Under the serve route, 2026-09-07.** The same pipeline behind `POST
/v1/images/generations` (Arc C), on a dev-tree release build, the language model never
loaded, power mode NOT read; ordered against the CLI figures above, not calibrated.

| Figure, images route | Value |
| --- | --- |
| 1024x1024, 8 steps, cold: load plus render | 80.4 s (load 33.6: encoder 2.3, transformer and VAE 31.4; render 46.7) |
| 1024x1024, 8 steps, warm, the stock ComfyUI payload on the proxy path | 48.6 s |
| 512x512, 8 steps, `n: 2`, warm | 23.3 s, 11.6 s per image |

The warm 1024x1024 time per image under the route is the figure to quote for "how long
does ComfyUI wait"; it is the CLI wall less the process start, and it moves only when the
step time does ([records/zimage-pipeline.md](records/zimage-pipeline.md) "Arc C"). These
three rows were taken before the tensor-gemm arc and the route has not been re-timed
since, and four performance arcs have landed on top of that, the CLI render going from
about 47 s to 15.5-17.5 s, so subtract roughly 30 s from each on the strength of the CLI
figures above rather than quoting them as current.

**The first cross-implementation datum, 2026-09-07, 512x512.** The Stage 3 dump ran the
same weights through diffusers 0.40 on torch 2.14 mps, so the two sides were timed on one
machine within minutes of each other, on the same 512x512 case. Power mode was NOT read
in that session, so these are ordered, not calibrated; dev-tree build, not a pinned
binary.

| 512x512, per transformer step | xwen, as measured then | torch mps bf16 | torch mps fp32 |
| --- | --- | --- | --- |
| transformer step | 1.23 s | 0.35 s | 1.10 s |
| VAE decode, f32 | 1.06 s | 0.7 s | |

torch's bf16 arm was about 3.5x faster per step than xwen at this size, and torch's fp32
arm ran level with xwen. That was the ceiling evidence the step-time ledger item lacked,
and the tensor-gemm arc of the same evening spent most of it, with the 2026-09-08 arcs
spending the rest: xwen's 512x512 step is 0.37-0.41 s against torch's 0.35, so the two are
now level where torch was 3.5x ahead, and the third arc of 2026-09-08 took it to
0.35-0.40. torch was not re-timed. On the VAE, torch's 0.7 s at 512x512 extrapolates to
roughly 2.8 s at 1024x1024, since decoder work scales with pixel count; xwen's decode was
5.0 s and about 1.75x off until the direct conv path of 2026-09-08, and reads 0.26 s at
512x512 and 1.36-1.44 s at 1024x1024 now, so xwen is ahead of that torch reading by 2-3x
([records/zimage-perf.md](records/zimage-perf.md)).

**The ceiling to read a step against is compute, not bandwidth, and that inverts every
intuition the rest of this file has built up.** A 1024x1024 step is about 62 TFLOP (roughly
57 of linear layers at ~4200 tokens and ~10 of attention) against 12.3 GB of weight
traffic, an arithmetic intensity near 5100 FLOP/byte where this machine's ridge point is
24 to 114. Reading the weights is about 20 ms of a multi-second step. So achieved GEMM
rate sets the time and nothing else does, and the numbers to rank a lever against are
these three. The hardware peak is **about 70 TFLOPS fp16 and bf16 at medium confidence**,
an extrapolation from a 5-core A19 microbenchmark of 1024 fp16 FLOP per core per cycle
scaled to 40 cores at an assumed 1.75 GHz, not a measurement; the published measured
figures for this chip all sit far below it and are a floor rather than a ceiling, because
this machine has beaten them. **38 TFLOPS is demonstrated by another implementation**,
torch MPS bf16 on this model at 512x512. **36-38 TFLOPS is what xwen's own tensor gemm
measures** at the model's shapes in isolation on a warm chip, 37-45 across a session, and
the first step of a warm run is about 46 TFLOP/s end to end after the third arc of
2026-09-08, so the first step runs AT the rate of its dominant kernel and every large plane
is on the tensor units: the gemms, attention at 45 TFLOP/s isolated, and the VAE's convs at
10-11 on simdgroup MMA in f32, which the 60 dB bar keeps off the tensor path. What is not at
that rate is the eighth step, 2.0-2.1 s and about 30 TFLOP/s, and whether that is the
envelope or the kernels is the open question above. At 70 TFLOPS a step would be 0.85 s.
Quantization is not on that
list: it is a footprint lever here and cannot move a step (decisions.md "The transformer
runs bf16 end to end"). The lever ranking itself lives in
[records/zimage-perf.md](records/zimage-perf.md).

## Qwen-Image 2.1, a time per image and not a tok/s target

Kept apart for the reason Z-Image is, and on the same terms (decisions.md "Diffusion image
transformers are in scope, held to correctness bars first"). **There is no figure yet.**
The model renders and is graded as of 2026-09-21 (5ea0d43), and every timing taken that
day was on an unpinned dev-tree build with `pmset -g` reading `lowpowermode         1`, so
those are observations in [records/qwen-image-t2i.md](records/qwen-image-t2i.md) and not
figures. What is owed: a pinned binary, the `pmset -g` line verbatim, nothing else on the
GPU, 1024x1024 at 40 steps, a step quoted as a range with its ramp and never as a mean
(decisions.md "A Z-Image step is quoted at steady state"), and the VAE decode quoted
apart from the steps, it being the largest single stage on the candle arm. The item is in
[TODO.md](../TODO.md) "Image generation". 2026-09-21, evening: the VAE's default arm is
now the direct conv (1e028be), so the figure is owed on that arm, at 512x512 and
1024x1024, and the item is on the Front.

## Flint, a design target with no figure yet

The heading is older than the figures and stays as written, since headings are never
renamed. Flint is a tok/s target as of 2026-10-25 (decisions.md "Flint is a design
target"), and its first figures were measured on 2026-10-26. There is no drafter for it,
so every row is plain decode. Method, raw reps and the profile are in
[records/flint-profile.md](records/flint-profile.md).

| Figure | Value, range over reps | Reps |
| --- | --- | --- |
| plain decode, 16-token prompt, 256 tokens | 122.7-134.1 tok/s | 3 plus an anchor at each end |
| plain decode at 3654 tokens, 128 tokens | 121.0-127.0 tok/s | 3 |
| plain decode at 38,024 tokens, 64 tokens | 77.6-94.4 tok/s (91.2-94.4 without the outlier rep) | 3 |
| prefill @3654, chunk 2048 | 2817-2891 tok/s | 3 |
| prefill @38,024 | 1067-1415 tok/s (1336-1415 without the outlier rep) | 3 |

The binary is a release build of an unmodified detached worktree at
[91ef40a](https://github.com/0rvar/xwen/commit/91ef40a), sha256
`935771c2...afab5` (full in the record). `pmset -g` read ` lowpowermode         2` at the
start and the end of every sweep, after the owner switched the machine out of power saver;
nothing beyond that line is claimed. The machine was shared with other agents, its load
average 8.2 at the start and 1.3 at the end, with one model process at a time under the
GPU lock. Three interleaved rounds, a fresh process per run with `XWEN_BENCH=1`. The
short-prompt anchor drifted 2.1% between the start and the end (131.4 to 134.1). The first
38k rep is the low outlier on both decode and prefill; it ran while the load was still
coming down from ~8. The prompts: a one-sentence story prompt, `prefill-4k.txt` (3654
Flint tokens) and the first 140,000 bytes of the concatenated records at 91ef40a.

The owner reran it the same evening on a quiet machine at
[940f502](https://github.com/0rvar/xwen/commit/940f502) (docs only since 91ef40a), pinned,
through `bun scripts/bench.ts --model flint --expect-mode full`, `pmset -g` reading
` powermode            2` at the start and the end: decode 128.0 tok/s over 256 tokens at
554, prefill 2708.8 at 822 and 2783.3 at 3654, and two 38,024-token runs at prefill
1355.7 / 1391.9 and decode 93.2 / 94.2. Every number falls inside or within 1.2% of the
rows above, and the 38k pair sits at the top of their ranges, which reads the shared-machine
low end as load rather than the model.

Decode holds with context: -5% at 3654 tokens against the short prompt, about -30% at
38k, which is the KV read (14 full layers at 2 KiB per position, ~1.09 GB per token at 38k
beside the weights). These rows supersede the `lowpowermode 1` observations in
[records/flint-kernels.md](records/flint-kernels.md) and
[records/flint-correctness.md](records/flint-correctness.md).

The same-session reference is the cached `35b-uncensored` (HauhauCS Qwen3.5-35B-A3B
Q4_K_M, the same `qwen35moe` graph), because the official 35B-A3B file was not cached.
It read 87.7-95.6 tok/s short, 89.3-92.2 at 3851 tokens and prefill 2967-3045 at 3851, so
Flint decodes 1.32-1.40x faster than it and prefills at 0.94-0.96x. It is not the official
35B-A3B: its attention and shared expert are Q4_K/Q5_K/Q6_K rather than Q8_0 and its
`down_exps` is Q6_K, so it is a class reference and its rates are not comparable to the
35B-A3B's 127.0 above.

**Ceiling.** A token reads **2.26 GB of active weights** by the tensor table (attn_q 437 MB,
attn_output 437, lm_head 327, routed experts 499, shexp 314, router 99, attn_k plus attn_v
109, dense FFN 43). The ggml-org file keeps attention, the shexp and lm_head in Q8_0,
1.62 GB of it. At the 438-517 GB/s the lm_head gemv ran at, the bytes-only ceiling is
**~190-230 tok/s** (4.4-5.2 ms). The measured ~7.4 ms short-prompt token sits ~3 ms above
it, and that is the dispatch chain: **~1161 dispatches per token** (1210 at 3654, 23.7-24.7
per layer) at **~2.3-3.0 µs each, measured** by a removal A/B of 517 dispatches. About 560
of them are one-threadgroup glue. So the decode lever is dispatch count, as on the Qwen
MoE, and the prefill levers are two glue kernels that cost a third of the 3654-token
wall; both are ranked in the record and ledgered in [TODO.md](../TODO.md).

## Qwen4-35B-A3B, a design target with no figure yet

The heading is older than the figures and stays as written, since headings are never
renamed. Qwen4-35B-A3B at Q8_0 is a tok/s target as of 2026-12-07 (decisions.md
"Qwen4-35B-A3B is a design target"), and its first figures were measured the same day.
There is no drafter wired, so every row is plain decode (true of the rows in this
section; the checkpoint has an MTP head since 2026-12-12, off by default, see
"Qwen4-35B-A3B drafted by its MTP head" below). Method, raw rounds and the
profile are in [records/qwen4-35b-perf-baseline.md](records/qwen4-35b-perf-baseline.md).

**Current decode, since the fused hyper-connection gate
([4597170](https://github.com/0rvar/xwen/commit/4597170), 2026-12-07).** Pinned
binaries, three interleaved rounds, `pmset -g` reading ` lowpowermode         2` on all
30 rows. Read each figure against the baseline arm of its own session, which is the
second column and not the baseline table below.

| Figure | 4597170, median and every run | 0cd7a8b in the same rounds |
| --- | --- | --- |
| plain decode at 596 tokens, 256 tokens | **85.6 tok/s** (85.7, 85.5, 85.5, 85.6) | 77.3 (76.2, 77.3, 77.2, 77.3, 77.3) |
| plain decode at 3851 tokens, 256 tokens | **81.1 tok/s** (81.1, 81.1, 81.2, 80.5) | 73.6 (73.6, 73.6, 73.7, 73.6, 73.5) |
| prefill @3851 | 2767 tok/s, unchanged and bit-identical | 2765 |
| dispatches per token at 596 | 977 | 1294 |

All 81 hyper-connection gates of a token take the fused decode gate now, and the BF16
planes are read as 16-bit at decode. Prefill is the exact path it was. Memory did not go
down: the f32 copies stay for prefill and the BF16 planes add 0.34 GB of mapped pages by
arithmetic, a delta the footprint counter cannot see and nobody measured. The long
context rows below were not re-measured.
[Record](records/qwen4-35b-hc-gate.md).

**Since the router by counting and the Q8_0 row-group gather
([2d8529a](https://github.com/0rvar/xwen/commit/2d8529a), 2026-12-07): relative
figures only.** Other sessions were using the machine, so this lever was measured as
paired differences and no absolute tok/s was recorded. The table above is still the last
absolute measurement and is one lever behind. Pinned binaries, five valid ABBA quads a
row, 512 decode tokens, `pmset -g` reading ` lowpowermode         2`:

| Comparison against 4597170 | Mean of the per-quad deltas | sd |
| --- | --- | --- |
| Qwen4-35B-A3B plain decode at 596 tokens | **+2.47%** | 0.18 |
| Qwen4-35B-A3B plain decode at 3851 tokens | **+2.32%** | 0.21 |
| Flint plain decode (the router alone) | +2.86% | 0.18 |
| Flash-Next plain decode (the router alone) | +0.98% | 0.32 |

On Qwen4 the router is +1.3% and the row-group gather +1.5%, each against its own
switch. Prefill is bit-identical at 3851 tokens. The Flint and Flash-Next rows in
"Current figures" were not re-measured and do not include their gain. Due in a quiet
window: decode at 596 and 3851 on 2d8529a, and the long context rows, which predate the
fused gate as well. [Record](records/qwen4-35b-decode-kernels.md).

**Since prefill attention moved to the tensor kernel
([03325f1](https://github.com/0rvar/xwen/commit/03325f1), 2026-12-08): relative
figures only.** The machine was still shared, so this lever too was measured as paired
differences. The prefill rows in the baseline table below are the last absolute
measurement and are one lever behind. Pinned binaries, ABBA quads, chunk 2048,
`pmset -g` reading ` lowpowermode         2`:

| Prefill against 2d8529a | Route | Valid quads | Mean of the per-quad deltas | sd |
| --- | --- | --- | --- | --- |
| Qwen4-35B-A3B at 3851 tokens | causal and selection | 5 of 6 | **+10.0%** | 0.75 |
| Qwen4-35B-A3B at 16,415 tokens | selection | 8 of 13 | **+21.2%** | 0.9 |
| Qwen4-35B-A3B at 65,509 tokens | sparse tiles | 3 of 3 | **+33.1%** | 0.6 |

Decode is unchanged by construction, a one-row call never reaching the kernel.
Flash-Next takes the same kernel and was not re-measured on its final form; the first
version read +10.0% at 3851 tokens on two valid quads, which is not a figure. Peak
footprint beyond the mapped weights fell from 12.00 to 11.08 GB at 16k on the first
version, the per-head f16 mask no longer being built. Due in a quiet window: prefill at
3851, 16k, 65k and 131k on 03325f1, and Flash-Next's prefill at 3851 and 131k.
[Record](records/qwen4-35b-prefill-attention.md).

**Since the split-activation gemm and the two folds
([61c4c81](https://github.com/0rvar/xwen/commit/61c4c81),
[96e45e7](https://github.com/0rvar/xwen/commit/96e45e7), 2026-12-08): relative figures
only.** Same shared machine, same protocol: pinned binaries, ABBA quads kept when their
anchors are within 1.5%, chunk 2048, `pmset -g` reading ` lowpowermode         2`.
Ranges are over the valid quads:

| Prefill on Qwen4-35B-A3B | Against | 3851 tokens | 16k tokens |
| --- | --- | --- | --- |
| B, split-activation gemm on the 41 BF16 gates | 03325f1 | **+1.9 to +2.9%** (5 quads) | +1.0 to +2.9% (6 quads, two rounds) |
| C, `attn_q` split and shared-expert add folded | B | **+4.9 to +6.7%** (5 quads) | +4.2 to +5.7% (7 quads, two rounds) |
| B and C together | 03325f1 | **+8.3 to +8.8%** (5 quads) | not run directly |

By arithmetic and not by measurement, the three prefill levers compound to about +19%
at 3851 tokens against 2d8529a (1.100 times 1.083 to 1.088). No pinned A/B spans all
three, and the quiet re-measure is what turns that into a figure. Decode is unchanged
by all three. C's folds run on the 3.6 and 3.8 graphs and on Flash-Next too, bitwise,
and their prefill was not timed. Due in a quiet window, added to the list above:
prefill at 3851 and 16k on 96e45e7, and one prefill row each on the 35B-A3B, the
3.8-27B and Flash-Next, whose shared blocks changed.
[Record](records/qwen4-35b-prefill-gemm-and-folds.md).

The baseline, 0cd7a8b:

| Figure | Value, range over rounds | Rounds |
| --- | --- | --- |
| plain decode at 596 tokens, 256 tokens | 76.3-76.6 tok/s | 4 |
| plain decode at 3851 tokens, 256 tokens | 72.5-72.6 tok/s | 2 |
| prefill @596 | 2425-2440 tok/s | 4 |
| prefill @880 | 2681-2695 tok/s | 3 |
| prefill @3851, chunk 2048 | 2776-2792 tok/s | 4, plus 12 later base runs at a median of 2776.5 |
| peak footprint beyond the mapped weights, `/usr/bin/time -l` | 11.67-11.74 GB at 596 tokens, 12.15-12.19 GB at 3851 | |
| weights resident | 34.9 GB | |

Long context, `scripts/longctx.ts` with a raw prompt and 192 tokens decoded:

| Prompt tokens | Prefill tok/s | Prefill wall | Decode tok/s | Peak footprint |
| --- | --- | --- | --- | --- |
| 16,415 | 1901-1931 | 8.50-8.64 s | 70.6-71.0 | 10-11 GB |
| 65,509 | 1213-1214 | 54.0 s | 69.8-69.9 | 15 GB |
| 131,411 | 1018 | 129.1 s | 69.8 | 21 GB |
| 258,057 | 848 | 304.2 s | 66.7 | 25 GB |

The binary is a release build of an unmodified detached worktree at
[0cd7a8b](https://github.com/0rvar/xwen/commit/0cd7a8b). `pmset -g` read
` lowpowermode         2` at the start and mid-session; nothing beyond that line is
claimed. One model process at a time under the GPU lock, 45-60 s idle between rounds,
arms interleaved, a fresh process per run with `XWEN_BENCH=1`. The decode anchor drifted
0.4% between the first and the last run (76.6 to 76.3). A recheck an hour later on the
same binary, one run each, read 77.6 decode at 596 and 2805 prefill at 3851. These rows
supersede the unpinned observations in
[records/qwen4-35b-correctness.md](records/qwen4-35b-correctness.md) (77.2 tok/s printed
on a 34-token prompt).

How to read the rows:

- **Decode is nearly flat with context**: -5% at 3851 tokens, which is the step past the
  indexer's 2048-key budget (1450 dispatches a token against 1294), then -9% at 131k and
  -13% at 258k against the short figure.
- **The 131k and 258k rows are one kept run each**, after a discarded first run that
  read 1.4% and 1.1% lower on prefill. 258,057 is as near the 262,144 cap as the harness
  goes, since it reserves 1024 positions.
- **The long-context footprint column is `footprint`, in whole GB**, and the short rows
  are the process counter's peak. Neither includes the mapped weights.
- **Time to first token is the prefill time** for a loaded model: 0.25 s at 596 tokens,
  1.39 s at 3851, 8.5 s at 16k, 54 s at 64k. A cold CLI adds about 4 s of load, estimated
  by subtraction.
- **2048 is the right prefill chunk** at 3851 tokens (512 reads 1926-2086, 1024
  2230-2391, 4096 2439-2617). A taper past 49,152 was not measured: `generate` never
  tapered, so the default and the pinned 2048 at 64k were one walk
  (decisions.md "The Q8_0 head and a per-checkpoint prefill chunk are REFUTED as levers",
  amended 2026-12-12).

**Where decode stands after the fused gate.** The token reads 3.90 GB of weights now,
the hyper-connection planes being 16-bit at decode, so the ceiling that applies is the
**141-148 tok/s** estimate below and decode runs at 58-61% of it. Of the 11.68 ms token
at 596 tokens, bytes are 6.7-7.1 ms. The hyper-connection path is down from 567
launches and about 4.6 ms of profiled GPU time to 243 launches and 2.25 ms, against
0.95 ms for its bytes: its planes are 2.2-4.2 MB and latency-bound at 165-380 GB/s in
the fused kernels, which is why the gate gave +11% and not the +24-30% estimated. The
rest of the gap is as the baseline paragraph below has it: the experts at 407 GB/s and
the GDN and attention gemvs at 467 (upper bounds 0.7 and 0.5 ms), three low-occupancy
kernels (1.15 ms of GPU time for under 110 MB) and the launch gaps of about 730 other
dispatches.

**What decode fruit remains after 2d8529a.** The bytes did not change, so the ceiling is
still the 141-148 tok/s estimate. Of the three low-occupancy kernels above, the router
is taken (4.4 us a launch against 9.0, +1.3%), the shared expert's launch geometry was
tried twice with no measurable gain, and `delta_ba` is unpriced. Ranked by estimate,
none of them measured:

1. Fold the router gemv into the shared-expert kernel: about 1.5%, not bitwise, 40
   launches fewer a token.
2. One gemv per merged plane: at most 0.9%.
3. A Q8_0-only row-group layout for the gate's up-mix kernel: about 0.3%.
4. `delta_ba` occupancy, the hyper-connection norm computed once per gate, and the GDN
   and attention gemv rate: no estimate that survived a measurement.

Plain decode on this model is therefore near what small kernel work will give, and the
large lever left is MTP drafting ([TODO.md](../TODO.md)). That lever shipped on
2026-12-12; its figures are under "Qwen4-35B-A3B drafted by its MTP head" below.
[Record](records/qwen4-35b-decode-kernels.md), "Priced, not built".

**Decode ceiling, as the baseline measured it on 0cd7a8b.** A token reads **4.13 GB of weights** by the tensor table plus about
0.1 GB of state and KV. The streaming rate that session was 548-578 GB/s, so bytes are
7.3-7.7 ms of the 13.07 ms token and the bytes-only ceiling is **130-137 tok/s**. Decode
runs at 56-59% of it. The largest byte class is the FFN-side hyper-connection planes,
671 MB a token, which are BF16 on disk and read as f32; read as 16-bit the token is
3.90 GB and the ceiling **141-148 tok/s** (an estimate from the same rate). The ~5.5 ms
above the bytes is mostly the hyper-connection path: 567 of the token's **1294
dispatches** and about 4.6 ms of GPU time for 1.5 ms of bytes, because the fused gate
never runs on this carrier and its small kernels sit on 1 to 32 threadgroups. A small
dependent launch costs **1.85 µs** here, measured by a 556-dispatch A/B
(`XWEN_MOE_GLUE_CLASSIC`, +1.03 ms at both context lengths). The experts read 407 GB/s
and the GDN and attention gemvs 467, both under the streaming rate. CPU is 1.97 ms a
token, so decode is not CPU-bound, and per-kernel GPU time sums to 1.07x the wall, so
decode on this model is close to a serial sum of its kernels.

**Prefill ceiling.** At 3851 tokens it runs **15.4 TFLOP/s end to end on 5.55 GFLOP a
token**. The same work at the ~30 TFLOP/s the dense cooperative-tensor gemm reaches
would be ~5400 tok/s, a derived compute ceiling and not a measured one, so prefill runs
at about half of it. 41% of GPU time is already on the tensor gemm (routed experts 20%,
GDN and attention projections with hc_ffn_up 15.5%, shared expert and hc_attn 5.4%).
What is not: full attention on candle's steel kernel 13%, the GDN scan 11%, hc glue
10%, candle f32 gemms 10% and strided copies with broadcast multiplies 6%. Q8_0 costs
the expert gemm 3% against Q4_K on gate/up and nothing on down, isolated.

**What prefill fruit remains after 03325f1.** The shares above are the baseline's, at
3851 tokens on 0cd7a8b, and were not re-profiled. Full attention was 193 ms of 1387
there, 13%; the tensor kernel takes about two thirds of it away (4.2 to 4.3 ms a call
against steel's 11.3 at 1803 rows over 3851 keys, 1.6 against 6.6 at 2048 over 2048), so
by arithmetic from the kernel microbench, not from a new profile, attention is now a
few percent of prefill at this length and the other rows each weigh about a tenth more
than the list says. The kernel runs 21 to 25 TFLOP/s where its
head-128 sibling does 45, so some attention time is still on the table: the oracle's
accumulator layout is the unpriced candidate, about 2% at 3851 by arithmetic and more
at 65k. What is left, in the baseline's order: the GDN scan 11%, hyper-connection glue
10%, the candle f32 gemms 10% (est. +7%, behind a precision study), strided copies with
broadcast multiplies 6% (est. +4.5%). The Mask/Sparse crossover at 49,152 keys was
fitted on steel and is due a re-fit: measured since, the mask route everywhere is 10%
faster over 32.8k to 65.5k, 6 to 7% of a 65k prefill
([record](records/qwen4-35b-high-context-cost.md)). The levers are in [TODO.md](../TODO.md)
"Prefill performance". [Record](records/qwen4-35b-prefill-attention.md), "Not taken
now".

**What prefill fruit remains after 96e45e7.** A profile taken on 03325f1 read a
1205 ms prefill at 3851 tokens, profiled and therefore a ranking and not a figure. Two
rows of the list above are spent. The strided copies and broadcast multiplies shipped
as the two folds, and paid more than their estimate. The candle f32 gemms were worth
about +2%, not +7%: the 70 ms the baseline read as the router projection was the BF16
down gemm, which now runs the split-activation kernel, and what is left on candle is
the router projection at 14 ms and the small GDN gemm at 5 ms, about 1.6% together and
exact on purpose. What remains, largest first: the hyper-connection glue (norm_inject,
mix, write), 141 ms of the 1205 and bandwidth-bound, which is the one row above 10%
and is being priced as the next lever; the GDN scan; and the attention kernel's
accumulator layout. Below the bar and recorded: down-plane geometry (perhaps 0.6%) and
two remaining broadcast multiplies (6 ms).
[Record](records/qwen4-35b-prefill-gemm-and-folds.md), "Lever D".

**What prefill fruit remains after 652e873.** The glue was re-profiled on 96e45e7:
141.3 ms of 1111.6 ms of GPU time at 3851 tokens, 12.7%, in three bandwidth-bound
steps (norm_inject 51.1, mix 47.7, write 40.9). 652e873 runs the write and the next
gate's norm as one kernel, bit-identical, which takes 21.5 ms of it. Paired under load
against a 96e45e7 pin, `pmset -g` reading ` lowpowermode         2`: +1.8 to +2.6% of
prefill at 3851 tokens over five quads (mean +2.1%), and about +1% at 16k, where only 5
of 23 quads were valid and one of them read -3.13%, so that figure is not proven. Peak
footprint at 3851 went from 12.00 to 11.80 GB. Compounded over the paired deltas since
2d8529a, prefill at 3851 tokens is about +22% (1.100 x 1.085 x 1.021), which is
arithmetic and not a measurement. The record lists every profile row above 1% with its
verdict. One candidate is left above the 1.5% stop rule: `hc_mix` folded into the up
gemm's store, estimated at about 3.5% at 3851, an epilogue in two gemm kernels. Under
the rule and recorded: not materialising `normed` on the BF16 gates (about 1%), a
parallel `mm_id_map0` (at most 1.1%). The one-term bf16 gemm (about 2.7%) stays
refused on correctness. Everything else above 1% is a tensor gemm that is
compute-bound, a fused kernel that is bandwidth-bound, or exact on purpose. Due in a
quiet window: every absolute prefill figure, the 16k figure for this lever, Flash-Next
on the final kernels, and the Mask/Sparse crossover.
[Record](records/qwen4-35b-prefill-hc-write-norm.md).

**The prefill ledger is closed after 354a75e.** The one candidate above was built:
`hc_up_mix.metal` runs the mix as the up gemm's epilogue, bit-identical. Paired under
load against a 652e873 pin, `pmset -g` reading ` lowpowermode         2`: +1.1 to +2.0%
of prefill at 3851 tokens on the final pin (mean +1.6%, five quads) and +1.5 to +1.9% on
the prototype round (mean +1.7%, five quads), three of the ten under +1.5%. That is half
the 3.5% estimate: the profile reads 17.6 ms saved of 1091, the read of the normed
carrier and the sigmoids staying. At 16k only 3 of 12 quads were valid (+1.67, +0.67,
+2.01%), an indication. Flash-Next at 3851: one valid quad of eight at +2.0%, all eight
faster, so no figure. Peak footprint is not above the pin's (11.83 against 12.05 GB at
3851). Compounded over the paired deltas since 2d8529a, prefill at 3851 tokens is about
+24% (1.100 x 1.085 x 1.021 x 1.016), which is arithmetic and not a measurement. Nothing
is left above the 1.5% stop rule; what remains is compute-bound tensor gemms, the
sequential delta scan, the refused one-term gemm and items under the rule, listed with
reopen conditions in the record.
The quiet re-measure is due and has to cover: absolute decode and prefill at 596 and
3851 tokens on the current head; the long-context decode rows; Flash-Next prefill on the
new kernels (attention, the folds, the write-norm, the up-mix); the 49,152-key Mask/Sparse
crossover; and the 16k rows for 652e873 and 354a75e. Until then every figure for these
levers is a paired relative delta and is read that way.
[Record](records/qwen4-35b-prefill-hc-up-mix.md), "The prefill ledger is closed".

**The ledger was reopened on 2026-12-11, and two levers shipped by d714f7c.** An outside
estimate put a third of prefill GPU time outside the matmuls and the matmul rows well
under 45 TFLOP/s. A per-kernel profile at 3851 tokens read 35.1% outside the matmuls and
the matmul rows at 30.9 TFLOP/s, a 234 ms gap of 1150. Paired on one binary under load,
`pmset -g` reading ` lowpowermode         2`, relative only until a quiet re-measure:
the 4096-token chunk below 16,384 tokens of cache is +7.6% of prefill at 3851 tokens
(six valid quads, +6.8 to +8.8) and +7.4% at 15,864 (two); the z projection behind the
scan is +3.5% at 3851 (three valid quads) and +0.9% at 15,864 (two); both together are
+9.5% at 3851 (three valid quads), +8.7% at 15,864 (one) and +1.8% at 596 (three). The
peak footprint beyond the mapped weights is 14.1 GB at 3851 tokens where it was 11.9.
The first decoded token after a wide chunk costs about 1.5 ms more, once. After both,
the profile reads 984 ms at 3851 tokens: matmul rows 61.7% at 38.9 TFLOP/s with an 82 ms
gap to 45, and 38.3% outside the matmuls, unmoved. What is left by row: routed experts
45 ms of gap, the hyper-connection gemms about 60 ms, the scan 143 ms and bound by its
own dependency. Everything else priced this round was negative or under 1.5%. On the
other GDN checkpoints the z reorder reads +1.9% on the 35B-A3B graph (three valid quads)
and level on Qwen3.8-27B; Flash-Next has no valid quad. The quiet re-measure list above
stands and gains these two levers at 3851 and 16k.
[Record](records/qwen4-35b-prefill-round2.md).

**Quiet re-measure on 88b809b (2026-12-12).** The absolutes the relative rows were
waiting for. One pinned binary built from [88b809b](https://github.com/0rvar/xwen/commit/88b809b), one model
process at a time under the GPU lock, `pmset -g` reading ` lowpowermode         2` on
every row; high power is not claimed. `generate --raw --no-draft --stats` with
`XWEN_BENCH=1`, 256 tokens decoded, rounds 45 s apart; the long rows are
`scripts/longctx.ts`, raw, 192 tokens decoded, first repetition discarded. The window
was shared for 18 minutes in the middle with another agent's runs, which took the lock
in turn and never ran beside a row.

| Figure | Median | Every run | Last absolute | Paired gains since |
| --- | --- | --- | --- | --- |
| plain decode @596 | **87.9 tok/s** | 87.6, 87.9, 87.9, 88.1, 87.8 | 85.6 (4597170) | +2.5%, so 87.7 expected |
| plain decode @3851 | **82.8** | 82.8, 82.8, 83.1, 82.7 | 81.1 (4597170) | +2.3%, so 83.0 |
| plain decode @65,301 | **80.0** | 79.9, 80.0 | 69.8 @65,509 (0cd7a8b) | +10.2% and +2.3% at 3851 |
| plain decode @130,733 | **76.8** | 76.8, 76.7 | 69.8 @131,411 (0cd7a8b) | the same |
| prefill @596 | **2678 tok/s** | 2678, 2702, 2661, 2681, 2663 | 2425-2440 (0cd7a8b) | |
| prefill @880 | **3112** | 3101, 3088, 3123, 3125 | 2681-2695 (0cd7a8b) | |
| prefill @3851 | **3853** | 3860, 3870, 3846, 3839 | 2776-2792 (0cd7a8b) | +24% by arithmetic, then +9.5%: 3770 expected |
| prefill @15,864 | **3004** | 2964, 3044, 3051, 2922 | 1901-1931 @16,415 (0cd7a8b) | +21.2% (03325f1), then +8.7% (d714f7c), the levers between unread at 16k |
| prefill @65,301 | **1768** | 1764, 1771 (36.9-37.0 s) | 1213-1214 @65,509 (0cd7a8b) | +33.1% (03325f1) |
| prefill @130,733 | **1271** | 1275, 1267 (102.5-103.1 s) | 1018 @131,411 (0cd7a8b) | |

The long prompts are a few hundred tokens shorter than the 2026-12-07 ones because the
harness cuts them from the repo's docs, which have grown. One round was disturbed and
its two rows are left out: the first 3851 and 15,864 runs read 2242 and 2183 tok/s of
prefill with decode at 68.2 and 66.1, straight after the replay gates, and each was run
once more. Peak footprint beyond the mapped weights is 11.7 GB at 596 tokens, and at
3851 it read 14.1 GB in three runs and 11.7 in two, unexplained; `footprint` reads 16 GB
at 65k and 19 GB at 131k.

Drafted decode at the registry defaults (`--draft official`), chat-templated, greedy,
four rounds with the arm order reversed every other round, plain beside it:

| Prompt | Prompt tokens | Decoded | Plain, median and runs | Drafted, median and runs | Ratio | Accepted of drafted |
| --- | --- | --- | --- | --- | --- | --- |
| retune code | 82 | 128 | 89.3 (89.4, 89.1, 89.9, 89.2) | 98.8 (92.2, 98.7, 99.1, 98.9) | **+10.6%** | 76 of 114 |
| retune chat | 58 | 128 | 89.5 (89.6, 89.5, 89.5, 89.0) | 107.0 (107.1, 107.2, 106.8, 106.9) | **+19.6%** | 82 of 126 |
| m-code-complete | 4047 | 256 | 82.7 (82.8, 82.2, 82.8, 82.6) | 97.3 (96.5, 97.6, 97.0, 97.9) | **+17.7%** | 169 of 225 |
| m-chat-summary | 3678 | 256 | 82.8 (82.5, 83.0, 82.7, 82.9) | 97.4 (95.5, 97.2, 97.6, 97.7) | **+17.6%** | 166 of 214 |

The first drafted code run, 92.2, was the first drafted run of the session. The two
long prompts are not in the tree.

### Qwen4-35B-A3B drafted by its MTP head

Drafting is OFF by default on this checkpoint and `--draft official` opts in. It was on
for one commit, [5083d9c](https://github.com/0rvar/xwen/commit/5083d9c), reverted by [236807c](https://github.com/0rvar/xwen/commit/236807c) the same day. The registry
values an opt-in run gets, fitted 2026-12-11 and 12 on greedy runs:

| Default | Value | Where |
| --- | --- | --- |
| `p_min` | 0.5, a full-vocabulary probability | `Model::draft_p_min_default` |
| depth | 3 | `Model::draft_max_default` |
| pause margin | 0, never pausing; 1.0 on every other checkpoint | `Model::draft_pause_margin_default` |
| draft context | 262,144, the whole usable context; 8192 on every other drafter | `Model::draft_ctx_default` |

The absolute rows are the table above, and they are greedy. What these values buy across
prompts, GREEDY, is relative
only: two paired rounds over twenty frozen prompts, 256 greedy tokens, thinking on, one
ABBA round per prompt per round, on a shared machine with `pmset -g` reading
` lowpowermode         2`. A prompt is valid when its two plain runs are within 3% and
every run decoded 256 tokens. Median and worst valid prompt per class, round 1 then
round 2:

| Class | Prompt tokens | Valid | Median over plain | Worst over plain |
| --- | --- | --- | --- | --- |
| short code | 85-163 | 4, 4 | +15.0%, +14.5% | +4.4%, +4.6% |
| short chat | 60-66 | 3, 3 | +2.5%, +3.1% | +0.8%, +0.6% |
| 4k code | 3741-4538 | 4, 4 | +5.1%, +6.8% | +4.5%, +3.8% |
| 4k chat | 3678-4919 | 4, 4 | +7.4%, +8.8% | +3.6%, +6.0% |
| 16k code | 14,904-17,821 | 2, 1 | +13.9%, +13.3% | +11.3%, +11.4% |
| 16k chat | 18,027-19,855 | 1, 2 | +10.6%, +11.9% | +4.9%, +5.8% |

Acceptance at the defaults: 62% of drafted rounds accept in full, 22% in part and 16% not
at all, and per prompt 60 to 85% of drafted tokens are accepted (137 of 231 to 177 of
209 in round 2). The same floor and depth at margin 1.0 read class medians of +2.4 to
+10.0% in round 1 with a worst prompt at -3.6%. A verify forward costs 1.28, 1.57 and
1.79 plain steps for 2, 3 and 4 rows at 600 tokens and 1.31, 1.62 and 1.96 at 3800. The
per-prompt table, the 0.3 floor and the controller readings are in
[the record](records/qwen4-35b-mtp-drafting.md).

At the default SAMPLING the same arm does not hold. Thinking on (1.0 / 0.95 / 20), no
sampling flag passed, seeds 1 to 3, one ABBA quad a seed against plain, 256 tokens,
pinned 5083d9c, ` lowpowermode         2`. The first pass, the four short code prompts at margin 0:

| Prompt | Sampled, valid seeds | Sampled median | Sampled accepted | Greedy, rounds 1 and 2 | Greedy accepted |
| --- | --- | --- | --- | --- | --- |
| s-code-rust | -16.2%, -12.9% (one seed invalid) | **-14.5%** | 56% | +4.4%, +4.6% | 68% |
| s-code-ts | +11.6%, -2.7%, -8.2% | **-2.7%** | 62% | +12.6%, +12.4% | 69% |
| s-code-complete | +3.8%, +9.9%, -1.2% | **+3.8%** | 68% | +17.5%, +16.5% | 74% |
| s-code-bugfix | +11.2%, +6.7%, +6.6% | **+6.7%** | 71% | +22.5%, +21.8% | 76% |

No round paused in any of these runs, the margin being 0.

The second pass, same build and power line: plain, margin 0 and margin 1.0, two runs of
each a seed, the other sixteen prompts thinking on (seeds 1 and 2, the long ones seed 1)
and the eight short prompts thinking off (0.7 / 0.80 / 20, presence penalty 1.5, seed
1). Median over the valid prompts of a class, relative to plain:

| Sampled class | Valid prompts | Margin 0 median | Margin 0 worst | Margin 1.0 median | Margin 1.0 worst |
| --- | --- | --- | --- | --- | --- |
| think, short chat | 3 | **-9.1%** | -13.1% | -3.5% | -3.8% |
| think, medium chat | 4 | **+0.3%** | -8.2% | -0.0% | -2.0% |
| think, medium code | 4 | **-5.1%** | -8.5% | -0.7% | -2.1% |
| think, long chat | 1 | **-0.3%** | | +5.1% | |
| think, long code | 1 | **-0.1%** | | +2.2% | |
| no think, short chat | 3 | **-7.9%** | -9.7% | -0.6% | -3.7% |
| no think, short code | 4 | **+19.0%** | +11.9% | +9.5% | +8.5% |

Thinking on, 13 valid of 16: margin 0 is below plain on 10 (median over all -1.3%),
margin 1.0 on 8 (-0.8%), with 48 to 79% of drafted tokens accepted at margin 0 and 66
to 91% of rounds paused at margin 1.0. Thinking off, 7 valid of 8, one seed: code pays
at both margins and chat does not. Margin 1.0 bounds the loss at about 4% and gives up
3.7 to 7.8 points where drafting pays. So the drafted figures above are greedy figures,
the default stays off and the opt-in margin stays 0. The per-prompt table is in
[the record](records/qwen4-35b-mtp-drafting.md), "The default-on flip and its revert".

Flash-Next on the same binary, three rounds: plain decode 54.0 tok/s at 596 tokens
(52.9 on 24c4069, with +1.0% paired since) and prefill 1824 tok/s at 3851 (1140 on
2026-09-05, before the tensor attention kernel, the shared folds, the write-norm, the
up-mix and the z reorder, none of which has a valid paired figure on this checkpoint).
Peak footprint 18.7 to 21.2 GB.

Not measured here: Qwen4-35B-A3B at 258k, the Mask/Sparse crossover, Flash-Next at 16k
and above, and Flint.

The levers those two budgets rank are in [TODO.md](../TODO.md) and the record's
"Levers, ranked".

## History

Narrative, protocol and the tables that produced these figures live in the log and its
records, not here:

- [records/qwen4-35b-prefill-round2.md](records/qwen4-35b-prefill-round2.md),
  the 2026-12-12 wide prefill chunk and the z projection behind the scan: the profile
  that reopened the ledger, the bound measured per stretch of cache, and everything
  priced negative.
- [records/qwen4-35b-prefill-hc-up-mix.md](records/qwen4-35b-prefill-hc-up-mix.md),
  the 2026-12-08 mix folded into the up gemm at prefill: the paired A/B under load, why
  it is half the estimate, and the closing of the prefill ledger.
- [records/qwen4-35b-prefill-hc-write-norm.md](records/qwen4-35b-prefill-hc-write-norm.md),
  the 2026-12-08 fused carrier write-back and norm at prefill: the glue's profile, the
  paired A/B under load, and the table of every prefill profile row above 1%.
- [records/qwen4-35b-prefill-gemm-and-folds.md](records/qwen4-35b-prefill-gemm-and-folds.md),
  the 2026-12-08 split-activation gemm for the BF16 hyper-connection planes and the two
  exact folds: the paired A/B under load, the host-reference table, and the
  nine-fixture noise floor of the replay gate's hard rule.
- [records/qwen4-35b-prefill-attention.md](records/qwen4-35b-prefill-attention.md), the
  2026-12-08 tensor kernel for prefill attention on the `qwen4exp` checkpoints: the
  paired A/B under load, the precision experiments, and why mean KL does not rank
  kernels on this checkpoint.
- [records/qwen4-35b-decode-kernels.md](records/qwen4-35b-decode-kernels.md), the
  2026-12-07 router by counting and the Q8_0 row-group gather: the paired A/B under
  load, three candidates removed, and what is left on plain decode.
- [records/qwen4-35b-hc-gate.md](records/qwen4-35b-hc-gate.md), the 2026-12-07 fused
  hyper-connection decode gate on Qwen4-35B-A3B: the A/B, why it gave +11% and not the
  estimate, and the prefill precision change that did not ship.
- [records/qwen4-35b-perf-baseline.md](records/qwen4-35b-perf-baseline.md), the
  2026-12-07 first figures, both budgets and the ranked levers for Qwen4-35B-A3B.
- [records/zimage-perf.md](records/zimage-perf.md), the 2026-09-07 tensor-gemm arc and the
  three 2026-09-08 arcs (rope and norm, flash attention, then the VAE conv path and the
  tensor-op attention kernel): the microbench that priced the step, the kernel-class A/B,
  the roofline, the lever ledger, the three refutations and the ramp observation.
- [records/zimage-pipeline.md](records/zimage-pipeline.md), the 2026-09-07 first image and
  the conditions its timings were taken under.
- [records/router-gemv.md](records/router-gemv.md), the 2026-09-06 occupancy lever.
- [records/fused-moe-shared-expert.md](records/fused-moe-shared-expert.md) and
  [records/hc-gate-ragged-and-probe-decode.md](records/hc-gate-ragged-and-probe-decode.md),
  the rest of that day.
- [records/fused-hc-gate.md](records/fused-hc-gate.md),
  [records/ceiling-diagnosis.md](records/ceiling-diagnosis.md),
  [records/ple-device-tail.md](records/ple-device-tail.md) and
  [records/ple-readbacks.md](records/ple-readbacks.md), 2026-09-05.
- [records/mm-id-tiles.md](records/mm-id-tiles.md), the expert-gemm tile work whose
  end-to-end reading was later corrected by the duplicate-dispatch probe.
- The 27B prefill gap, **closed 2026-07-29 (P8c)**: it was never the DeltaNet scan, which
  is 3% of prefill, but the dense SwiGLU FFN running candle's `kernel_mul_mm_q4_K_f32` at
  ~12-13 TFLOP/s where the Metal-4 cooperative-tensor gemm does 28-36. `src/ops/dense_mm.metal`
  made 27B prefill 2.2-2.7x faster, 270 to 702 @925 and 236 to 445 @4k, against
  llama.cpp's 486 / 502. A +350-560 µs/token residual outside all measured stages still
  degrades with length (TODO.md), and it is most of why 4k fell short of the profile's 496
  upper bound while 925 met it. See
  [records/dense-ffn-prefill-gemm.md](records/dense-ffn-prefill-gemm.md) and
  [records/27b-prefill-residual.md](records/27b-prefill-residual.md).
