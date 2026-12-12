# Qwen4-35B-A3B

One topic of [docs/decisions.md](../decisions.md), the index of decisions by topic: the
Qwen4-35B-A3B checkpoint (`ggml-org/Qwen4-35B-A3B-GGUF`, arch `qwen4exp`) and everything
decided about it. Dated paragraphs, newest additions appended. The architecture and its
traps are in AGENTS.md's Qwen4-35B-A3B section, the graph it runs on is
[docs/qwen4exp-port.md](../qwen4exp-port.md), the arc is
[docs/records/qwen4-35b-correctness.md](../records/qwen4-35b-correctness.md), and the
parity track is [docs/parity.md](../parity.md) "The Qwen4 track".

**Qwen4-35B-A3B is a design target, admitted on 2026-12-07 by the owner.** He asked for
the model to be supported at the official Q8 quant and for its perf fruit to be picked,
which is a target amendment on the Qwen checkpoints' terms and not the scope amendment
the dense 4B and the image pipelines got: maximum tok/s on this machine at batch 1, and
an arc of it may argue for a hot-path change on its own behalf. It is a 35B-total MoE
with about 3B active, released by Qwen on 2026-12-03 under Apache-2.0, and it is the
first target whose file is Q8_0 where every other is a Q4 mix. The arc that admitted it
is correctness first, and its figures are owed by the perf arc (2026-12-07).

**The file is ggml-org's current Q8_0, three shards and 49.0 GB, and not unsloth's or
ggml-org's earlier upload.** Qwen published no GGUF, only BF16 and FP8 safetensors, so
"the official Q8" is read as the repo the Hugging Face launch post links,
`ggml-org/Qwen4-35B-A3B-GGUF`. ggml-org replaced that repo on 2026-12-04; the current
files keep the 20.5B-parameter n-gram table at IQ4_NL (11.5 GB) and store three tensor
pairs merged. The alternatives are the same trunk with the table at Q8_0:
`unsloth/Qwen4-35B-A3B-GGUF` `Q8_0/` at 59.99 GB in two shards, and
`ggml-org/Qwen4-35B-A3B-GGUF-old` at 59.40 GB in one file with separate tensors. The
table is mapped and read at random, never uploaded, so the 10 GB between them is disk
and page cache and not GPU memory, and Flash-Next already reads an IQ4_NL table. Whether
a Q8_0 table changes output quality is unmeasured. The file is 49 GB and not 35 because
Q8_0 is 8.5 bits a weight and the table rides along; 34.9 GB of weights are resident
(2026-12-07).

**Qwen4-35B-A3B is a second checkpoint on the `qwen4exp` graph, not a port.** llama.cpp
converts it to `general.architecture = qwen4exp` and runs it through the same
`src/models/qwen4exp.cpp` as Flash-Next; upstream's change for it is a layer-count case
and an unused dense-FFN branch (ggml-org/llama.cpp#33626). Every dimension Flash-Next
fixed is read from the file here, and the real file loaded on the existing paths with
one loader change, the merged tensors. So the registry holds two checkpoints of one
arch, the way it holds two of `qwen35`, and the file's `general.name` says which.
`Arch::model()` for `qwen4exp` stays Flash-Next: an unnamed `qwen4exp` file is assumed
to be the older model, with the existing warning (2026-12-07). Amended the same day: an
unnamed file is now assumed by the vocabulary it declares, next paragraph but one.

**The Qwen4 oracle is a third pinned llama.cpp checkout, `reference/llama.cpp-qwen4` at
aace1f5.** Neither existing pin reads the merged tensors or the `qwen4` pre-tokenizer,
and moving the main pin would move every calibrated floor of the other checkpoints
(ground-truth-and-parity.md "The oracle is PINNED to a commit, not tracked"). The pin is
llama.cpp master of 2026-12-07, after the Qwen4 merge and its follow-up fixes.
`scripts/build-llamacpp.sh` now resolves the checkout argument to an absolute path,
because a relative one broke the include path of `llama-logits-all` after the script's
`cd` (48bf327, 2026-12-07).

**Merged tensors are split at GGUF open into two entries over the same bytes.** The
file stores `attn_qkv_gate`, `ssm_beta_alpha` and `hc_{attn,ffn}_down_inject` as one
plane each, in `[a | b]` row order. Splitting the table entry, with the split point
taken from the file's metadata, costs no copy and no dequant and leaves every consumer
and every kernel asking for the names it already asks for. llama.cpp accepts either
form and so does the loader; a file carrying both forms of one tensor is refused, since
nothing could say which is meant. Upstream runs ONE matmul over each merged plane and
then takes views, where the split keeps two launches per pair. That is a decode perf
candidate and it was not taken in a correctness arc (d0e4d77, 2026-12-07).

**The Qwen4 tokenizer is vendored and embedded, not derived from the 3.6 file.** The
vocabulary, the merge table and the pre-tokenizer regex are byte-identical to 3.6's.
Four things differ: `ignore_merges` is on, there is no NFC normalizer, seven audio
specials are added at 248070-248076, and six markers are flagged special. Deriving the
tokenizer from the embedded 3.6 bytes would save 13 MB in the repo and the binary and
add a transformation that nothing checks against upstream. Vendoring upstream's
`tokenizer-compat/tokenizer.json` verbatim is the Flint precedent, and the fixture
oracle then grades the exact file that ships. It is its own `VocabFamily`, because the
ids differ on real text and a shared family would let a 3.6 tokenizer answer for it
(2026-12-07).

**Literal special-token text in client content keeps xwen's policy, which is not
upstream's ids.** Qwen's own tokenizer is a remote-code tiktoken encoder that encodes
each data segment whole with specials disallowed, so ` <think>` in a user message is
`[361, 26003, 29]`. xwen demotes only the marker and encodes the fragments around it,
giving `[220, 13314, 741, 29]`. That is the stream upstream's README shows for a
conventional tokenizer and calls a train and inference mismatch that should not
drastically affect quality, and injection safety is the same either way. It is not
llama.cpp's stream either: llama.cpp merges across the marker's edge, so `<think>.` ends
in the merged token 13867 there and in `[29, 13]` here (the Codex review, 2026-12-07).
Matching
upstream is not a switch: its ids are segment-wise everywhere, every boundary between
scaffolding and data being a hard BPE cut and a whole tool-call body one segment, and
there is no oracle for it here short of running tiktoken under Python. The sketch is an
`encode_prompt` variant that runs `encode` on the gaps and `encode_plain` on each whole
range, with the Qwen4 builder's content ranges redefined to upstream's segments. Reopen
if a quality problem is traced to marker text in content, or if llama.cpp adopts the
segment-wise encoding, which would give an oracle (2026-12-07).

**The effort levels are per dialect, and the raw template parameter is strict.** Qwen4's
template takes low, high and xhigh and defaults to high; 3.8's takes low, medium and
xhigh and defaults to xhigh. The OpenAI `reasoning_effort` scale is nearest-mapped onto
the target's set, as it already was on 3.8, so `medium` is `high` here. The parameter
the template itself reads, on the CLI flag, the native and batch fields and
`chat_template_kwargs`, is checked against the dialect: a level the template lacks is
an error or a 400, and so is any level beside an explicit thinking off on Qwen4, because the
template raises on both and silence would render a prompt the model was not trained on.
One consequence on 3.8: `high` now parses, so the CLI, native and batch refuse it at
the per-dialect check instead of at parse, and a server-wide `[thinking] effort =
"high"` renders as xhigh there, an operator default being nearest-mapped and never
refused (2026-12-07).

**One function resolves effort on every surface, and on Qwen4 an explicit effort turns
thinking on.** The first version spread the rule over six predicates and four surfaces,
and they disagreed: under a server default of thinking off, an explicit Qwen4 effort on
the native route or in the kwargs was silently dropped, and a batch item could not turn
thinking off once the defaults named a level. `ChatDialect::resolve_effort` now takes the
request's thinking, its effort and the defaults, and the CLI, batch, native and OpenAI
surfaces all call it, keeping their own refusal wording. On Qwen4 a named level with
thinking unset turns thinking on whatever the default, which is what the template does
with it. A level beside an explicit thinking false is refused, `off` beside thinking true
is refused, and a default level beside thinking off resolves to off. `off` is a request
value on Qwen4, on the native route as well as in the kwargs, and stays refused on 3.8. In
a batch the layer that names the level is the request. A batch that names a level its
dialect lacks fails before the load instead of once per item after it. A server-wide
default that is not a level of the served checkpoint is nearest-mapped and logged once at
startup. A table test holds the five older dialects to their previous outcomes on all 900
inputs (0cd7a8b, 2026-12-07).

**Sampling follows the 3.8 rule.** The model card gives thinking 1.0 / 0.95 / 20 with no
presence penalty and non-thinking 0.7 / 0.80 / 20 with presence penalty 1.5. That is the
card of Qwen3.8-27B and Flash-Next, not of the 3.6 35B-A3B, which also penalizes while
thinking (2026-12-07).

**There is no drafting on Qwen4-35B-A3B yet, and the published MTP sidecars are stale.**
ggml-org ships `mtp-Qwen4-35B-A3B-{BF16,Q8_0,Q4_0}.gguf` (3.76 / 2.01 / 1.09 GB), each a
full QSA attention layer with its indexer, a 256-expert MoE and its own embedding and
head at `blk.40`. That is a different head from the 3.8-27B's MTP layer and the
`qwen4exp` trunk has no verify seam wired, so it is an arc and not a registry line.
Qwen pushed new MTP weights to the safetensors repo on 2026-12-07 and every published
sidecar was converted before that; the card says the main weights are unchanged. The
entry registers no drafter and `supports_drafting()` is false, so a run decodes plain
and says so. The item is in TODO.md "Drafting" (2026-12-07).

**A `qwen4exp` file's vocabulary family comes from `tokenizer.ggml.pre`, and a name that
disagrees with it is a load error.** The two checkpoints on this arch differ in vocabulary
rules and in nothing the graph can see, and the first version told them apart by
`general.name` alone. So a Qwen4 conversion under another name ran as Flash-Next, with the
3.6 tokenizer producing wrong ids on a minority of words, the 3.8 dialect and one log
line; and a batch selection of Qwen4 over an unnamed file got the Qwen4 dialect on the 3.6
tokenizer. Three reviewers found it. The key is `qwen35` on Flash-Next's file and `qwen4`
on this one, read from both. Now a file that names nothing is assumed by the key, `qwen4`
meaning Qwen4-35B-A3B and anything else or nothing meaning Flash-Next; a `general.name` or
a selection that contradicts the key is refused, naming the checkpoint, its vocabulary and
the key's value, because the name and the tokenizer disagree and no choice between them is
safe. `Generator::load` identifies once and takes the tokenizer, the dialect and the
think-close shape from that answer (0cd7a8b, 2026-12-07).

**Usable context is capped at 262,144, a quarter of the trained 1,048,576.**
`Model::usable_context()` is what admission, `--max-ctx` and serve's `--context-length`
read; `trained_context()` still says what the model card says. Two reasons, each enough.
Nothing above 262,144 tokens has been compared with the oracle on this graph, and
Flash-Next, whose trained context is 262,144, never asked. And the sparse-tile attention
route keeps its block selection in a bitmap of 65,536 blocks of 4 tokens, so a multi-token
prefill chunk whose cache ends at 262,145 or later needs a 65,537th slot and fails at
dispatch, loudly; a single-token decode step takes the row-list route and is unaffected.
On the CLI a `--max-ctx` above the cap is an error carrying the one sentence that says
why. Serve clamps `--context-length` with that sentence as a warning and starts, an
operator's config written for another checkpoint being no reason to refuse every request.
Lifting the cap is not taken now: it needs a bitmap that holds the blocks of the new limit
and one oracle comparison above 262,144, and neither has a user asking. The reopen
condition is in the record (0cd7a8b, 2026-12-07).

**The Qwen4 replay gate grades xwen against llama.cpp's CPU backend, not against a fixed
cap.** Flash-Next's rule is 64 steps a fixture, a 1.0-logit band and at most 8 excused
near ties. This checkpoint fails that on `long-mixed` with a correct graph, because its
Q8_0 continuations are dense with near ties and it amplifies rounding: llama.cpp's own CPU
backend, teacher-forced along its Metal trajectory, leaves it on 8 of those 64 steps, and
two xwen arms differ from each other by up to 2.3 logits on a top-5 token. A cap picked to
pass would be a number with no meaning, so the bar is derived from the oracle's own
spread. The fixtures are ids from this model's tokenizer, each runs 256 steps, and the CPU
backend is run as a witness. A mismatch is excused when the oracle, the control arm or the
witness held the decision by less than the band, and anything else is hard. There is no
cap; the run fails when xwen is off the Metal trajectory on more steps than the witness
by over `2 * sqrt(xwen + cpu)`, summed over the fixtures, which is two standard errors of
a difference of two counts. Measured on 0cd7a8b: 26 against 23 over 768 steps, allowance
14, and no hard step once the witness and the control arm are consulted. The allowance is there because the literal rule, xwen at
most the witness, fails 26 to 23 on this run and would pass on another: on a 1500-step
forced sample the order reverses, 52 for xwen against 66 for the CPU backend, so the two
counts are one quantity to within its sampling error and a strict comparison on 768 steps
flips on rounding. Both counts are printed, so the plain comparison is always in the
output. Flash-Next's rules are untouched (0cd7a8b, 2026-12-07).

**The think budget's forced close is tight on Qwen4, and `PINNED_RESERVE` is the maximum
over the vocabularies.** The model closes `</think>` with no newline before it and the
template replays reasoning stripped, so a forced close that wrote the 3.6 shape's newline
produced a turn the next prompt did not replay token for token. `closes_thinking_tight()`
is true for this dialect alone and drops the transition's trailing newline; every other
dialect's forced tokens are the ids they were. The reserve stays one constant, 109,
documented and tested as the maximum of each embedded vocabulary's count in its own shape
(Qwen 3.6 109, Qwen4 108, Flint 106), which keeps `feasible_think_budget`'s signature and
leaves serve alone at the cost of being up to three tokens conservative on Flint
(0cd7a8b, 2026-12-07).

**The Q8_0 head and a per-checkpoint prefill chunk are REFUTED as levers on
Qwen4-35B-A3B.** Both were candidates by reading after the correctness arc, and the
baseline measured both on a pinned 0cd7a8b with `pmset -g` reading
` lowpowermode         2`. The lm head gemv takes 0.91 ms a token for its 540 MB, which is
597 GB/s, above the 548-578 GB/s the streaming sweep read the same hour, so the head is
byte-bound and a Q8_0-specific head kernel has nothing to recover; `token_embd` is one
row a token. On the chunk, 2048 reads 2776 tok/s at 3851 tokens where 512 reads
1926-2086, 1024 2230-2391 and 4096 2439-2617, so the `Arch` default fitted on Flash-Next
is this model's best too. On the taper, at 65,509 tokens the default (which halves the
chunk past 49,152) reads 1213-1223 tok/s and a pinned 2048 reads 1216 at the same 15 GB
footprint, while a pinned 1024 is 7% slower for 3 GB less. So neither a per-checkpoint
chunk nor a per-checkpoint taper is worth a registry field. The 96 B/element admission
term was not isolated, no run having been refused, and is not part of this refutation.
New evidence would be a refused prefill on this checkpoint or a rate above 2048's at
another chunk (2026-12-07, [record](../records/qwen4-35b-perf-baseline.md)).

Amended 2026-12-12: the taper half of this paragraph compared one walk with itself. At
0cd7a8b `generate` walked the prompt in constant chunks of `prefill_chunk()` and never
called the tapering `prefill_chunk_at`, so "the default" and "a pinned 2048" at 65,509
tokens were the same run, and their equal rates say nothing about a taper. A
per-checkpoint taper is therefore unmeasured on this checkpoint, not refuted; the pinned
1024 reading (7% slower for 3 GB less) stands as a reading of 1024 throughout. The chunk
half was already amended by the 4096-token chunk below 16,384 tokens
([record](../records/qwen4-35b-high-context-cost.md), "Refuted").

**An MTP sidecar converted from Qwen's 2026-12-07 weights exists, at unsloth and not at
ggml-org.** `unsloth/Qwen4-35B-A3B-GGUF` re-converted on 2026-12-07 between 13:35 and
14:07 UTC: `MTP/mtp-Qwen4-35B-A3B-{Q8_0,Q6_K,Q5_K,Q4_K,BF16}.gguf`, the Q8_0 at 2.0 GB.
ggml-org's last commit is 2026-12-05, so its sidecars are still the old head. unsloth's
own table, on a B200 at Q4, gives a mean accepted length of 2.51 and 1.31-1.34x for the
old head and 3.07 and 1.51-1.63x for the updated one. That table is the evidence for
what the update is worth and nothing more: the owner decided the same day that the
sidecar comes from ggml-org (next paragraph), so unsloth's file is not registered and
not measured. Nothing is wired yet (2026-12-07,
[record](../records/qwen4-35b-perf-baseline.md)).

**The MTP sidecar comes from ggml-org and from nowhere else, by the owner.** Asked why
the drafting arc would not use the official file, the owner said "ggml throughout, will
probably be updated tomorrow" (2026-12-07). So a drafter for this checkpoint is one of
`ggml-org/Qwen4-35B-A3B-GGUF`'s `mtp-Qwen4-35B-A3B-*.gguf`, the repo the trunk comes
from, and unsloth's re-conversion is not used, not even to measure what the update is
worth. ggml-org's sidecars still hold the head from before Qwen's 12-07 weights, its
last commit being 2026-12-05, so its re-conversion is pending. Drafting goes last among
the levers for that reason. Before the defaults are fitted, check whether ggml-org has
re-converted; if it has not, build and test against the current sidecar and refit when
the new one lands (2026-12-07).
2026-12-08: ggml-org re-converted. All three `mtp-Qwen4-35B-A3B-*.gguf` were replaced
on 2026-12-07 at 18:28Z, repo commit a13293c9, from Qwen's e45bb95 "Update MTP weights
(1207)". The trunk shards are byte-identical to before. Qwen's commit of 2026-12-08,
c93e56b, changes only its README. So the pending sentence above is history and the
drafting arc builds against the new sidecar from the start.

**The hyper-connection prefill matmuls stay exact f32 on Qwen4-35B-A3B.** The fused
decode gate's first tree also moved the 41 BF16 gates' bottleneck matmuls at prefill
from the exact f32 `QMatMul` to the bf16 tensor gemm, which stages each weight tile to
half. That is a precision-for-speed trade and it was refused as a default. It buys +4.3%
of prefill at 3851 tokens (2884 against 2767 tok/s, pinned, ` lowpowermode         2`)
and costs 7% of mean KL against the oracle there (0.00695 against 0.00649) and a hard
replay step: `long-mixed` step 114, where the oracle, the control arm and llama.cpp's
CPU backend prefer token 31138 over the build's 8791 by 1.89, 2.21 and 3.25 logits
against a band of 1.0. The semantic reviewer showed from the dumps that the move comes
out of the prefill and that the decode gate moves that step by 0.000, and on the shipped
binary the hard step follows the switch and nothing else. So decode ships, prefill is
bit-identical to 0cd7a8b, and the tensor gemm at prefill is behind
`XWEN_HC_BF16_PREFILL=1`, off by default. The other weight planes of this model already
prefill on a tensor gemm and pass; this one does not, and nothing here says why these
planes are the sensitive ones. Reopen with the lever that moves the candle f32 gemms onto
the tensor gemm, which needs a precision study of its own and for which this switch is
the measured candidate: the evidence that would change the default is the gate passing
with it on, or an exact kernel that reads the BF16 rows at prefill
(4597170, 2026-12-07, [record](../records/qwen4-35b-hc-gate.md)).

Amended 2026-12-08 (61c4c81): the second kind of evidence arrived. These planes now
prefill on `bf16_split.metal`, a tensor gemm that stages the f32 activation as two half
terms, and the paragraph's open question has its answer: the damage in the one-term
route is not the weight, which converts to half exactly, but the f32 activation, which
`matmul2d` consumes at reduced precision. Against an f64 host product on inputs
captured from a real 3851-token prefill the one-term route is 3.5e-4 to 4.1e-4 off,
candle's f32 matmul 2.5e-7 to 1.5e-6, and the split kernel in the order that ships
1.9e-7 to 1.1e-6, closer than candle on all ten planes. So the planes are no longer on
candle and are still in the f32 class, which is what "exact" was protecting. A gate
takes the kernel only where the load proves from its weights that no activation leaves
half of f16's range, that the plane loses under 1e-7 of its energy to half's floor, and
that the RMS eps is positive and finite; otherwise it keeps the f32 matmul and the load
says so. It buys +1.9 to +2.9% of prefill at 3851 tokens, paired under load, against
the one-term route's +4.3%. `XWEN_HC_BF16_SPLIT_CLASSIC=1` is the f32 path,
bit-identical to 03325f1. The one-term route stays refused and stays behind
`XWEN_HC_BF16_PREFILL=1`, on the next paragraph's evidence
([record](../records/qwen4-35b-prefill-gemm-and-folds.md)).

**One hard replay step over three fixtures is inside Qwen4-35B-A3B's noise floor, and
the gate's rule does not change.** The split kernel's two accumulation orders agree to
about 1e-7, and one of them turned `code-short` step 87 hard under the `XWEN_ATTN_F32`
control while the other passed. To price that, nine fixtures of 256 steps were graded
under the `XWEN_ATTN_TENSOR_CLASSIC` control: the three committed ones and six new
ones. 03325f1 itself is hard on one step of a new fixture (`wiki-late` 72, held by
1.69, 1.05 and 1.60 logits). The split kernel has none in either order. The one-term
route has one (`long-mixed` 117, held by 3.42, 2.92 and 2.29) and is off the trajectory
on 70 steps against 62 to 64 for the other arms and 83 for the CPU witness. Three
decisions follow, the coordinator's, which the owner may overrule. The split kernel
ships with the order the gate passed, recorded as a selection on noise, and rests on
the host reference, since the gate cannot tell it from the route it replaces. The
one-term route stays off: it is 300 times less accurate against the host reference, its
hard step is the larger miss and it reads +7% mean KL, though the count alone does not
separate it from noise, and it would be worth about 2 more points of prefill. And the
gate keeps its rule, zero hard steps, because a rule that fails on noise one time in a
few is still the cheapest alarm there is; what changes is the reading. A hard step on
this checkpoint is followed up with a host reference of the plane's own product on
captured inputs before it refuses anything. The six extra fixtures are not committed;
adopting them triples the gate's time. The evidence that would change the one-term
decision is a host reference showing its error does not reach a decision on a wider
fixture set, or the owner deciding the 2 points are worth it
(2026-12-08, [record](../records/qwen4-35b-prefill-gemm-and-folds.md)).

**The Qwen4 replay records the top 20 candidates on every arm, and no grading rule
changed.** At top-5 a pick below fifth place has no gap in the oracle's, the witness's or
the control arm's list, so the gate could only call it hard without saying by how much.
`scripts/flashnext-replay.ts` now records 20 on this checkpoint (`logits-dump --top-n`)
and 5 on Flash-Next as before, with the oracle and witness caches keyed on the width, so
a dump without the field counts as 5 and Flash-Next's caches stay valid. A pick is hard
when its gap is above the band on every list or it is outside all of them, which is the
rule it was. The baseline's verdict and counts are the same at both widths (26 against
23, pass). Two options came with it: `--bin` grades a pinned binary against the same
caches and `--candidate KEY=VAL` sets switches on the candidate arm, which is how an
opt-in is graded. The step that prompted it stayed hard at top-20, so the widening
excused nothing; it made the refusal above a measured one
(4597170, 2026-12-07, [record](../records/qwen4-35b-hc-gate.md)).

**The tensor prefill attention ships as the default with one hard dump position.** The
bar set for it was no hard step on the replay gate, no hard position on the
per-position dump at 3851 tokens, and at least steel's accuracy against a host
reference on real inputs. It meets the first and the third and misses the second by one
position, 2400, read hard at 1.83. It ships anyway, on three measurements. Steel on
2d8529a reads the same position hard at 1.54, so nothing regressed. The oracle
disagrees with itself there: llama.cpp with `GGML_METAL_TENSOR_DISABLE=1` against its
default reads 2400 as one of six hard positions, and against that oracle the shipped
kernel has no hard position above the 2048 budget. And on q, k and v captured from
layers 3 and 39 of the real run the kernel is 7e-5 to 9e-5 from an f64 reference where
steel is 2.6e-4 to 3.0e-4. The alternatives were the first version, whose unrounded
weights read zero hard positions and are 3 times less accurate, and an opt-in like
`XWEN_HC_BF16_PREFILL`, which would have left +10 to +33% of prefill off. Choosing a
less accurate kernel to satisfy a count of one was refused. The decision is the
coordinator's and the owner may overrule it; the evidence that would change it is a
hard step on the replay gate that follows `XWEN_ATTN_TENSOR_CLASSIC`, or a position
that steel reads soft and this kernel hard on a second fixture
(03325f1, 2026-12-08, [record](../records/qwen4-35b-prefill-attention.md)).

**Mean KL against the Metal oracle does not rank kernels on Qwen4-35B-A3B.** The first
version of the prefill attention kernel read a mean KL of 0.0090 below the 2048 budget
where steel read 0.0060, and the explanation offered, that the oracle and steel share
f16 accumulation, was false: both accumulate in f32, and the oracle ran a tensor kernel
of the candidate's own kind. What the number measures was settled by running the oracle
against itself with its tensor kernels off: 0.0074 and 0.0097 below and above the
budget, with six hard positions. Every xwen arm sits inside that distance, and three
attention kernels with errors of 8e-5, 2.5e-4 and 2.8e-4 against an exact reference
read (0.0060, 0.0081), (0.0090, 0.0080) and (0.0060, 0.0070). So a mean KL difference
of 0.003 here is rounding amplified by the checkpoint and says nothing about which
kernel is closer to exact. A precision change at prefill is graded by the gate's hard
rule and by a host reference of the plane's own product on inputs captured from a real
run. This is the instrument the candle-gemm lever has to use
(2026-12-08, [record](../records/qwen4-35b-prefill-attention.md)).

**The per-checkpoint prefill chunk refuted on 2026-12-07 is taken, on the evidence that
paragraph asked for.** "The Q8_0 head and a per-checkpoint prefill chunk are REFUTED as
levers on Qwen4-35B-A3B" above named its own reopening condition, a rate above 2048's at
another chunk. Its reading (4096 at 2439 to 2617 tok/s against 2048 at 2776, at 3851
tokens) was taken on 0cd7a8b, a day before prefill attention on this graph moved to the
tensor kernel. On that kernel 4096 reads +7.6% over 2048 at 3851 tokens and +7.4% at
15,864, so the checkpoint has a registry field after all, `Model::wide_prefill_chunk`,
4096 below 16,384 tokens of cache. The Q8_0 head half of that paragraph stands, and so
does the taper: past 16,384 the wide chunk gains nothing and the architecture's widths
apply. The decision and its figures are in decisions.md "Qwen4-35B-A3B prefills in
4096-token chunks while its cache holds at most 16,384 tokens"
(ff87aa3, 2026-12-12, [record](../records/qwen4-35b-prefill-round2.md)).

**Qwen4-35B-A3B drafts by default with ggml-org's MTP head, at `p_min` 0.5 and depth 3.**
This closes "There is no drafting on Qwen4-35B-A3B yet" above. The sidecar is
`mtp-Qwen4-35B-A3B-Q8_0.gguf`, 2.0 GB, ggml-org's re-conversion from Qwen's 2026-12-07
weights, so the owner's "ggml throughout" holds and nothing was fitted on another file.
The owner's rule for the default was that every valid prompt reads at or above plain. Two
paired rounds over twenty frozen prompts, code and chat at 60 to 163, about 4000 and 15,000 to 20,000
prompt tokens, 256 greedy tokens each, a prompt valid when its two plain runs are within
3%: 18 valid prompts in each round, none below plain, +0.8% at worst in round 1 and +0.6%
in round 2, class medians +2.5 to +15.0% and +3.1 to +14.5%. The margin on short chat is
thin, and with pausing off nothing protects a prompt outside the set. Depth 3 was fitted
over depths 1 to 4: code wants 3 and depth 4 loses on chat at every floor. The floor went
to 0.3 on a two-prompt grid and came back to 0.5 on the wide set, where 0.5 wins five
classes of six with pausing off and the worst prompt at 0.3 is below plain in three
classes. A zero-flag CLI run fetches and attaches the sidecar, serve prefetches it at
startup when this checkpoint is the served one, and a request never downloads it
([5083d9c](https://github.com/0rvar/xwen/commit/5083d9c), 2026-12-12; `pmset -g` reading ` lowpowermode         2`, shared
machine, relative figures; [record](../records/qwen4-35b-mtp-drafting.md)).

**Reverted the same day: Qwen4-35B-A3B drafting is off by default again, and `--draft official` opts in.**
This amends the paragraph above; its registry values, sidecar and evidence stand, and
its last sentence about the zero-flag run and serve's startup prefetch does not. The
flip was decided on greedy runs and a zero-flag run samples. At the default sampling
(thinking on, 1.0 / 0.95 / 20, seeds 1 to 3, ABBA against plain on a pinned 5083d9c, 256
tokens, `pmset -g` reading ` lowpowermode         2`) the first four prompts read, median over valid seeds:
`s-code-rust` -14.5%, `s-code-ts` -2.7%, `s-code-complete` +3.8% and `s-code-bugfix`
+6.7%, with 56 to 71% of drafted tokens accepted where the same prompts accepted 68 to
76% greedy. Two of four are below plain, so the owner's rule, every valid prompt at or
above plain, fails. At pause margin 0 nothing pauses a losing run. The reading is
partial: sixteen prompts, the thinking-off pass and a margin-1.0 arm were still running.
Reopen on a reading at the default sampling, thinking on and off, that holds the rule
over the wide set, most likely after the pause controller item
([236807c](https://github.com/0rvar/xwen/commit/236807c), 2026-12-12; [record](../records/qwen4-35b-mtp-drafting.md), "The default-on flip and its revert").

**The full sampled reading: Qwen4-35B-A3B drafting pays under greedy decoding and on non-thinking code, and loses on sampled thinking text at either margin.**
This completes the amendment above, which was written on four prompts. Same pinned
5083d9c, `--draft official`, no sampling flag, 256 tokens, plain against pause margin 0
and margin 1.0, `pmset -g` reading ` lowpowermode         2`. Thinking on (1.0 / 0.95 / 20), 13 valid
prompts of the other 16: margin 0 is below plain on 10, -13.1% at the lowest, and margin
1.0 on 8, -3.8% at the lowest; the median over all thirteen is -1.3% against -0.8%, and
48 to 79% of drafted tokens are accepted at margin 0. Thinking off (0.7 / 0.80 / 20,
presence penalty 1.5), 7 valid of the 8 short prompts, one seed: code pays at both
margins, a class median of +19.0% at margin 0 and +9.5% at 1.0, and chat reads -7.9% and
-0.6% by median. Margin 1.0 bounds the loss at about 4% and gives up 3.7 to 7.8 points
where drafting pays. Neither margin holds the owner's rule, so the default stays off,
and the opt-in margin stays 0. Reopen with a pause controller that reads acceptance
under sampling, or a head that accepts more under sampling (2026-12-12;
[record](../records/qwen4-35b-mtp-drafting.md), "The default-on flip and its revert").

**DFlash2 is not ported for Qwen4-35B-A3B: with the trained taps it still does not beat the MTP head on this machine.**
`RadixArk/Qwen4-35B-A3B-Dflash2` was measured on the pinned llama.cpp (aace1f5) before
any xwen code, with a third-party BF16 GGUF checked tensor for tensor against RadixArk's
safetensors, under a rule fixed before the first run: the modelled xwen speed at least
10% above MTP's measured code reading, and at or above plain at the default sampling
with thinking on. One run per arm, no ABBA, `pmset -g` reading `lowpowermode         2`.
Two things are refuted, each with its evidence. First, llama.cpp's tap form at this pin
is not the trained one: it feeds the drafter the mean of the four carrier streams
(`src/models/qwen4exp.cpp:344-356`) where SGLang and oMLX feed the next layer's mixed
attention input after PLE, and a 15-line hook that feeds the latter, bit-identical to
the pin with the hook off, lifts accepted tokens a round at depth 7 from 1.9-2.5 to
2.2-3.6 and the first position's acceptance from 50-63% to 59-82%. Second, with the
right taps this checkpoint still does not beat MTP on this machine under the cycle
model: greedy code models at 1.21, 1.05 and 1.07 times plain against 1.26, 1.17 and 1.25
needed, sampled thinking at 0.94, 1.00 and 0.98 against 1.00, and model against model
it reads 0.85 to 0.97 of MTP in every class at every verify cost tried. Per position it
is about as accurate as the MTP head and each round costs more, so the best depth stays
at 2 or 3, where a chain is as good. The model itself reads 5 to 10% optimistic against
xwen's measured MTP. What is only retired is the drafter family: xwen's own draft
forward plus tap sync was never measured (0.49 of a plain step, inferred from bytes),
nor a verify of 6 to 8 rows. Reopen on xwen's DFlash2 draft plus sync measured at 0.40
of a plain step or less, on a DFlash2 checkpoint whose per-position acceptance beats
MTP's on this model, or on a verify path whose marginal row cost changes the best depth
(2026-12-12; [record](../records/qwen4-35b-dflash2-evaluation.md)).

**A Qwen4 verify span runs attention row by row, and every other block stays batched.**
A forward of 2 to 8 rows under the checkpoint armed for exactly that span runs each QSA
layer and its indexer through the one-token decode path. On the prefill route a 2-row
verify at 3800 tokens cost 1.81 plain steps, because above the indexer's budget that
route masks the whole cache; on the row route it costs 1.31. DeltaNet, the experts, the
hyper-connection gates, the PLE read and the lm head were left batched on purpose: about
11 of a plain step's 12 ms is outside attention, so running them as steps makes a k-row
verify cost k plain steps, and that is the exact arm, kept for the gate only. The price
of the batch form is that a verified row is its decode step to rounding and not to the
bit. The first difference is at layer 1, in the two Q8_0 PLE projections, and a router
near tie widens it; the indexer's budget is not the cause, a first reading that said so
having compared a quiet stretch of text with an ordinary one. Bitwise rows would need
multi-row decode kernels for four block families, priced at equal cost and not built
([35d01ca](https://github.com/0rvar/xwen/commit/35d01ca), 2026-12-11, and the 2026-12-12 study; [record](../records/qwen4-35b-mtp-drafting.md)).
