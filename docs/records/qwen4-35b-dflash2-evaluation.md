# Qwen4-35B-A3B: DFlash2 evaluated on llama.cpp, and not ported

2026-12-12. No xwen code was written. `RadixArk/Qwen4-35B-A3B-Dflash2`, the block
drafter mapped at the end of [the MTP drafting arc](qwen4-35b-mtp-drafting.md), was
measured in two phases on the pinned llama.cpp, `reference/llama.cpp-qwen4` at aace1f5,
and the port is retired. The decision is in
[decisions/qwen4.md](../decisions/qwen4.md).

## The question, and the rule fixed before measuring

Does a second drafter for this checkpoint beat the MTP head that is already wired? The
map's cycle model said parity, 1.47 times plain against 1.46 on short code, with every
DFlash2 input inferred. So acceptance was measured first, on an engine that already runs
the drafter, before any xwen code.

The rule was written into the ledger item before the first run. Go on only if both hold:

- the modelled xwen speed at DFlash2's best depth is at least 10% above MTP's measured
  paired reading on code, greedy;
- at the default sampling with thinking on, the modelled speed is at or above plain.

The second leg was added the same day, after MTP's default was reverted for having been
fitted on greedy runs only.

## The file

ggml-org ships no GGUF of this drafter, and the pin's own converter cannot produce one
(its `set_vocab` raises a TypeError). A third-party conversion was used after being
checked against the source.

- Source: RadixArk's `model.safetensors`, 790,326,352 bytes, sha256
  `50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d`.
- Accepted: `foobarbif/Qwen4-35B-A3B-DFlash2-GGUF`,
  `dflash2-Qwen4-35B-A3B-BF16.gguf`, repo commit
  `90c21e219ee542ceaf02bb5e55adaf34688e7c56`, 801,484,832 bytes, sha256
  `7cd271cc9f0bd10f1603f1933ae3bad1e62077f5e9eb009f70b794ed1dfe2c3c`, which matches the
  hub's LFS oid.

The check was a bun script that reads both files and compares every tensor: 81 of 81
mapped by name, every GGUF shape the reversed safetensors shape, 49 BF16 planes
byte-identical, 32 F32 planes (22 norms and 10 conv bases) bit-exact widenings of the
BF16 source, 395,158,784 elements, nothing unmapped on either side. The metadata was
read against the pin's converter: every key it would write for this config is present
with its value, `target_layers` [20, 24, 28, 32, 36] and `mask_token_id` 248077
included. One deviation: `tokenizer.ggml.pre` is `qwen35`, because the two-line patch
that makes the converter run routes the vocabulary through Qwen3's path. The draft path
never tokenizes with the drafter's vocabulary, so it cannot move acceptance.

Rejected: `gufo-org/Qwen4-35B-A3B-DFlash2-GGUF` BF16 (commit `66d7eb47`). Its tensors
pass the same check, 81 of 81, but its metadata is not the converter's: an extra
`dflash.target_feature = "hc_mixed"` key, no `logit_scale` and no
`rope.dimension_sections`. A third file was rejected on its header alone.

So the weights measured are RadixArk's, bit for bit. The file's provenance is neither
ggml-org nor RadixArk, which would have needed an owner decision had the port gone on.

## Protocol

Both phases: `llama-server` from the pin, the cached ggml-org Q8_0 trunk (snapshot
a13293c9) and, for the MTP arm, the ggml-org Q8_0 sidecar from the same snapshot. One
server at a time behind the arc's GPU lock. `pmset -g` read `lowpowermode         2`
before every load, and high power is not claimed. Memory was 88% free with swap flat at
about 7.95 GB. Phase 0b took about 20 minutes of GPU time and phase 0c about 7.

- Server: `-c 32768 -np 1 -fa on -ngl 99 --no-cache-prompt --jinja`. DFlash2 adds
  `--spec-type draft-dflash2 --spec-draft-n-max 7 --spec-draft-p-min 0`; MTP adds
  `--spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-p-min 0`. Depth 3 is the
  shipped MTP depth, and `p_min` 0 on both means nothing is filtered. The draft is
  greedy and a draft token is accepted when it equals the token the target sampled,
  which is xwen's verify rule.
- Greedy, 256 tokens: the three replay fixtures as raw token prompts and the twenty
  prompts of the wide set through the chat template with thinking on.
- Thinking on, sampled at 1.0 / 0.95 / 20, seeds 1 to 3, on twelve prompts: four short
  chat, four 4k code, four 4k chat.
- Thinking off, sampled at 0.7 / 0.80 / 20 with presence penalty 1.5, seed 1, on the
  eight short prompts. llama.cpp's penalty window also sees the prompt's tail, where
  xwen's covers the reply only.
- Every request reads the server's draft counters before and after, which gives the
  histogram of rounds by accepted length. Tokens a round at depth d, written AL@d, is
  1 plus the expected accepted length capped at d, the bonus token included.

**One run per arm per prompt and seed, and no ABBA.** A single llama.cpp speed ratio is
good to a few percent; plain read 71.9 to 82.6 tok/s on short prompts across the
session. The acceptance counts do not depend on the clock. Greedy drafted text differs
from plain on 7 of 23 prompts, the batch-kernel drift the MTP arc measured, which moves
the trajectory and not the comparison.

## Phase 0b: the pin as it is

Measured: 1.9 to 2.5 tokens a round at depth 7, against the card's 4.66 pooled greedy.
The first draft position is accepted 50 to 63% of the time where MTP's is 64 to 87% on
the same prompts in the same engine. On llama.cpp's own clock DFlash2 is below plain in
every class, by 7.5 to 30%, where its MTP is above plain in 11 of 12 class cells. The
modelled xwen speed was 0.94 to 0.97 on greedy code and 0.87 to 0.90 with thinking on.

That would have ended it, except for a risk named before the run: llama.cpp does not
feed the drafter what it was trained on.

## The tap finding

The drafter's `target_layer_ids` [19, 23, 27, 31, 35] name layer outputs, which every
engine reads as the input of layers 20, 24, 28, 32 and 36. What each reads there:

- **SGLang**, where RadixArk trained (`qwen4_exp.py` on main, `_prepare_attn_stage`):
  the capture runs right after the layer's PLE read and its attention-side
  hyper-connection mix. So it is the layer's **mixed attention input, after PLE**.
  RadixArk's private build is not public; this is today's main.
- **oMLX** (`language.py`): its comment says "On Qwen4 MoE the trained feature is the
  next layer's mixed attention input, after its optional PLE", and the code appends the
  mixed tensor right after the attention hyper-connection. The same tensor as SGLang.
- **llama.cpp at aace1f5** (`src/models/qwen4exp.cpp:344-356`, used at `:508-512`):
  `t_layer_inp[il]` is `hc_stream_mean(res_hc)`, the plain mean of the four carrier
  streams entering the layer, before that layer's PLE (`:514-516`), before the grouped
  RMS norm and before the gate. The mixed input the other two read is computed a few
  lines later by `build_hc_mix` (`:360-421`).

The two tensors differ in kind. The stream mean is the raw residual, whose scale grows
with depth, so the five taps enter the drafter's `fc` at different scales. The mixed
input is normalized and gated per stream. llama.cpp's comment says the mean was chosen
"because drafters read `[n_embd, T]` rows", and the pull request that introduced it was
measured on Flash-Next's drafter, not this one.

## Phase 0c: the trained taps

A 15-line hook feeds the right tensor. It was applied to a copy of the pin exported
with `git archive` under /tmp, so the submodule and its git metadata were not touched,
and only `llama-server` was rebuilt there. With `XWEN_PROBE_DFLASH_TAP=mixed` the
layer-input feature becomes a `ggml_cont` copy of the layer's mixed attention input;
unset, the graph is the pin's.

The hook was needed for a faithful probe. The drafter reads the feature on every target
forward, prefill, verify spans and accepted rows included, and no interface outside the
graph can replace it.

With the hook off, the patched binary reproduces phase 0b bit for bit on three prompts:
identical histograms and identical reply text hashes.

## Acceptance, both tap forms and MTP on the same engine

Pooled over prompts and seeds. P(1) is the first draft position's acceptance. The last
column is llama.cpp's own drafted speed against its plain run, relative only.

| Mode | Class | Runs | AL@7, stream mean | AL@7, mixed input | AL@3, mixed | P(1), mean | P(1), mixed | MTP AL@3 | MTP P(1) | llama.cpp against plain: mixed / mean / MTP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| greedy | fixtures | 3 | 2.14 | 2.85 | 2.32 | 0.51 | 0.66 | 2.70 | 0.78 | -10.4% / -29.9% / +12.6% |
| greedy | short code | 4 | 2.36 | 3.51 | 2.77 | 0.63 | 0.82 | 2.87 | 0.82 | +34.5% / -13.7% / +22.8% |
| greedy | short chat | 4 | 2.06 | 2.53 | 2.28 | 0.56 | 0.66 | 2.35 | 0.68 | -3.5% / -20.4% / +4.5% |
| greedy | 4k code | 4 | 2.31 | 3.15 | 2.51 | 0.60 | 0.72 | 2.84 | 0.79 | +9.1% / -19.4% / +29.8% |
| greedy | 4k chat | 4 | 2.24 | 3.03 | 2.53 | 0.56 | 0.72 | 2.90 | 0.82 | +9.5% / -20.3% / +24.5% |
| greedy | 16k code | 2 | 2.27 | 2.87 | 2.55 | 0.63 | 0.74 | 3.02 | 0.87 | +5.0% / -17.0% / +36.0% |
| greedy | 16k chat | 2 | 2.17 | 2.96 | 2.51 | 0.60 | 0.73 | 2.86 | 0.78 | +8.8% / -19.8% / +28.3% |
| think, sampled | short chat | 12 | 1.92 | 2.31 | 2.10 | 0.51 | 0.59 | 2.21 | 0.64 | -15.1% / -28.4% / -0.9% |
| think, sampled | 4k code | 12 | 2.14 | 2.81 | 2.34 | 0.56 | 0.66 | 2.58 | 0.71 | +1.6% / -22.3% / +11.8% |
| think, sampled | 4k chat | 12 | 2.03 | 2.57 | 2.26 | 0.51 | 0.65 | 2.56 | 0.70 | -5.2% / -25.7% / +13.5% |
| no think, sampled | short code | 4 | 2.48 | 3.58 | 2.64 | 0.60 | 0.71 | 3.03 | 0.82 | +39.5% / -7.5% / +43.5% |
| no think, sampled | short chat | 4 | 1.90 | 2.19 | 2.05 | 0.53 | 0.59 | 2.15 | 0.65 | -22.8% / -29.9% / +3.3% |

The mixed input is the right tap. It raises acceptance in every class: 2.9 to 3.5 tokens
a round greedy on code, 2.3 to 2.8 sampled with thinking on, and a first position at 59
to 82%, which is about MTP's. At equal depth it is level with MTP or slightly behind:
AL@3 2.77 against 2.87 on short code, 2.51 against 2.84 on 4k code. It is still short of
the card's 4.66. The replies are 256 tokens with thinking on, so the first stretch is
reasoning prose; the trunk is Q8_0 on Metal where the card used an NVFP4 build; and the
card's sampled column uses block verification, which xwen does not do.

Late positions have few samples, a few dozen rounds a class reaching position 5. The
first three positions carry the result.

## The cycle model

Speed over plain is AL(d) / (D(d) + V(d + 1) + S), in xwen plain steps, at the depth d
that maximizes it.

| Input | What it is | Status |
| --- | --- | --- |
| AL(d) | tokens a round at depth d | measured, on llama.cpp, from the depth-7 histogram |
| V(k), k = 2 to 5 | a verify of k rows on xwen's row route: 1.28, 1.57, 1.79, 2.31 at 600 tokens and 1.31, 1.62, 1.96, 2.47 at 3800 | measured in xwen |
| V(k), k = 6 to 8 | extrapolated at 0.30 a row, or at the 4-to-5 increment | extrapolated, and not reached at these best depths |
| V at 16k | the 3800 column | unmeasured, a lower bound |
| D(d) = 0.30 + 0.03 d | the DFlash2 draft forward | inferred from byte counts |
| S = 0.10 | tap capture, encode and inject | inferred from byte counts |
| MTP's measured reading | the wide set's greedy class medians and the sampled margin-0 class medians | measured in xwen |

Reading a shallower depth off a depth-7 histogram is exact for a greedy prefix rule and
a causal drafter, but the rounds fall at different places in the text, so it is a
statistical equivalence.

**The model reads 5 to 10% optimistic.** The same formula with MTP's chain costs (0.16,
0.25, 0.36) and sync 0.13, fed llama.cpp's MTP acceptance, reads 1.00 to 1.12 times
xwen's measured MTP figures. That bias is not taken off the DFlash2 figures, so they
lean in DFlash2's favour.

Modelled xwen speed at the best depth, against the rule:

| Mode | Class | DFlash2, mixed input | DFlash2, stream mean | MTP measured in xwen | Target | Result |
| --- | --- | --- | --- | --- | --- | --- |
| greedy | short code | 1.21 at depth 3 | 0.97 | 1.15 | 1.26 | fail |
| greedy | 4k code | 1.05 at depth 2 | 0.94 | 1.06 | 1.17 | fail |
| greedy | 16k code | 1.07 at depth 2 | 0.96 | 1.14 | 1.25 | fail |
| think, sampled | short chat | 0.94 at depth 2 | 0.88 | 0.91 | 1.00 | fail |
| think, sampled | 4k code | 1.00 at depth 2 | 0.90 | 0.95 | 1.00 | at the line |
| think, sampled | 4k chat | 0.98 at depth 2 | 0.87 | 1.00 | 1.00 | fail |
| no think, sampled | short code | 1.16 at depth 3 | 0.98 | 1.19 | 1.31 | fail |

Why it fails: per draft position DFlash2 is now about as accurate as the MTP head, and
each of its rounds costs more. Its draft forward plus sync is modelled at about 0.49 of
a plain step at depth 3, against 0.29 to 0.49 for an MTP chain of one to three steps. A
block drafter's advantage is cheap extra depth, and on this MoE every extra verify row
costs 0.2 to 0.5 of a plain step, so the best depth stays at 2 or 3, where a chain is as
good. At depth 7, the depth it was trained for, it models at 0.50 to 0.65 times plain on
the stream-mean acceptance.

## Sensitivity

- **Verify cost.** Against today's measured MTP figure, DFlash2 would pass if a verify
  row cost 0.18 to 0.23 of a plain step (0.23 to 0.31 for the thinking leg); the row
  route measures 0.28 to 0.31 for the first extra row and 0.22 to 0.52 for later ones.
  But a cheaper verify speeds MTP up by the same amount. Model against model, both fed
  llama.cpp's acceptance on the same prompts, DFlash2 reads 0.85 to 0.97 of MTP in
  every class at every verify cost tried: the measured one, 0.20 a row and 0.15 a row.
  The closest is greedy short code at 0.96 to 0.97.
- **Draft cost.** On greedy short code the rule passes against today's measured MTP if
  the draft forward plus sync costs at most about 0.40 of a plain step at depth 3,
  against the modelled 0.49. Nowhere else is that enough. It is the one cell an xwen
  measurement could still move.
- **llama.cpp's own clock** tells the same story. A depth-7 DFlash2 round there costs
  2.7 to 2.8 plain steps and an MTP depth-3 round 2.26 to 2.29, fitted from tok/s and
  round counts. With the mixed input DFlash2 beats llama.cpp's own MTP only on greedy
  short code, +34.5% against +22.8%, a ratio of 1.095. Everywhere else MTP is ahead:
  +9.1% against +29.8% on 4k code, +1.6% against +11.8% on 4k code with thinking on.
- **The card's acceptance.** If the drafter accepted at the card's rate the modelled
  speed would pass on code, 1.28 to 1.46 greedy. Nothing measured points that way.

## What was not measured

- xwen's own DFlash2 draft forward and tap sync. The 0.49 of a plain step is inferred
  from byte counts, and it is the deciding input for greedy short code.
- Verify at 6 to 8 rows in xwen. Extrapolated, and not reached at these best depths.
- Verify at 16k tokens.
- Whether RadixArk's private SGLang build taps differently from SGLang main.
- Whether llama.cpp's fused mix is numerically SGLang's. The math was read and
  compared, not run against it.
- An NVFP4 trunk, and the `incoai` long-context retrain. The owner's permission named
  RadixArk's file only.
- Paired spread. One run per arm. The gaps that decide the verdict are larger than a few
  percent, except thinking-on 4k code, which sits on the line.

## What the port would have cost

From the map: the drafter graph graded against an oracle tool; the tap capture in
`run_stack_hc`, now known to be the mixed attention input; `spec-verify-bench` extended
to 6 to 8 rows with timing of the draft forward and the sync; wiring behind
`--draft <path>`; paired speed runs; then a second drafter per checkpoint in the
registry, the hub, serve and cache images. Several sessions. The second of those steps
is where the draft cost would have been measured.

## Reopen conditions

Retired, not refuted. Any one of these reopens it:

- xwen's DFlash2 draft forward plus tap sync measured at 0.40 of a plain step or less;
- a DFlash2 checkpoint whose per-position acceptance on this trunk beats the MTP
  head's;
- a verify path whose marginal row cost changes the best depth.

The raw rows, the per-prompt tables, the analysis scripts, the tensor check and the hook
were kept in the arc's scratch directory and are not committed.
