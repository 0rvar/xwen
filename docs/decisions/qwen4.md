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
to be the older model, with the existing warning (2026-12-07).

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
drastically affect quality, and injection safety is the same either way. Matching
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
an error or a 400, and so is any level beside thinking off on Qwen4, because the
template raises on both and silence would render a prompt the model was not trained on.
One consequence on 3.8: `high` now parses, so the CLI, native and batch refuse it at
the per-dialect check instead of at parse, and a server-wide `[thinking] effort =
"high"` renders as xhigh there, an operator default being nearest-mapped and never
refused (2026-12-07).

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
