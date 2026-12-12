# AGENTS.md

Read `README.md` first for what this is. This file is the context that is NOT obvious
from the code: ground-truth sources, hard-won gotchas, workflows. When picking up a
TODO.md item, read this whole file first — items acquire traps and the traps get
documented here.

Doc map. Every file here has exactly one job, and work that lands is recorded in the
one that owns it:

- **`README.md`** is getting started and the practical surface.
- **`AGENTS.md`** is the rules, the gotchas and this map.
- **`docs/decisions.md`** is an index over **`docs/decisions/<topic>.md`**, which hold the
  WHY by topic: every deliberate choice, default, policy and refuted direction, with its
  evidence. A new decision is a dated paragraph appended inside the topic it belongs to.
- **`docs/log.md`** is the timeline, newest first: short dated entries. Full arc
  write-ups, meaning protocol, tables and reviews, live in **`docs/records/<slug>.md`**
  behind a stub in the log.
- **`docs/parity.md`** is the verification runbook.
- **`docs/qwen3-dense.md`** and **`docs/zimage.md`** are the dense Qwen3-4B architecture
  and the whole Z-Image-Turbo pipeline (the encoder role it came in for, then the
  diffusion transformer, the VAE, the scheduler and their traps), the way
  `docs/qwen4exp-port.md` is Flash-Next's port: per-architecture reference, not a rule
  and not a timeline. **`docs/qwen-image.md`** is the same for Qwen-Image 2.1, and
  `docs/qwen-image-2.1-plan.md` is the research that preceded it, kept as written with a
  status block and a "Resolved" list: where the two disagree the reference is right.
- **`docs/perf-state.md`** is the current figures, and it is their single source.
- **`docs/benching.md`** is how to measure anything on this machine.
- **`TODO.md`** is the backlog and the open ledger: a ranked **Front** of at most ten
  planned items, then every deferred scope grouped by area, each tagged and carrying a
  `From:` line. Closed text lives verbatim in
  [`docs/ledger-archive.md`](docs/ledger-archive.md) under the arc that deferred it,
  retired text under `Retired: <area>`.
- **`scripts/docs-check.ts`** asserts that links, anchors, unique titles and quoted
  references all resolve, and that the ledger keeps its shape (tags, `From:` lines,
  the front cap, item length).

Rules for keeping it that way:

- Finishing an arc means recording it. The shape is a judgement call per session: a new
  record for a substantial arc, an update to an existing record or decision paragraph
  when the work continues one, or a mix of both. Records are not mandatory.
- Log entries stay short, a paragraph with the headline figures and the links. The
  narrative and the tables belong in the record or in the topic file, not in the log.
- A `TODO.md` annotation is at most three lines plus a link. Do not duplicate results or
  narrative there.
- Headings are never renamed once written, because everything links by heading text.
- The ledger has two exits, shipped and retired, and the unit is the item or the
  lettered sub-item. Shipped:
  the text moves verbatim to [`docs/ledger-archive.md`](docs/ledger-archive.md) under
  the heading its `From:` line names, at the end of the arc that closes it. Retired: a
  dated line with the reason and a reopen condition, then the same move, under a
  `Retired: <area>` heading (the area is the TODO.md section the item sat in). Every
  moved block opens with one bracketed line saying what it is and where its open
  remainder lives. Retired means not planned, not forbidden: pick it up when
  its reopen condition holds, or for a reason the retirement did not foresee, and say
  why. Only `docs/decisions/` says refuted, and only with evidence; that is the one
  state not to relitigate without new evidence.
- The Front of `TODO.md` holds at most ten items, ranked, each with its expected gain
  against a ceiling in docs/perf-state.md, a user who is waiting, or, for an
  instrument, what it would price. Promoting one means
  demoting one. An item in an area section is not planned until it is promoted.
- Intake. A deferred scope or a review finding enters the ledger only when it carries a
  number (a measured gain or cost, against a ceiling in docs/perf-state.md) or a user who
  is waiting for it. A chore enters as `[small]` only when the next arc is expected to do
  it. Everything else goes in the arc's record as "not taken now" with the reason and a
  reopen condition, and is not a ledger item. "If this ever bites, the fix is X" is a
  record line, never an item: the record keeps the sketch, and the reopen condition is
  what makes it findable.
- Triage at the end of every arc, and for any item whose latest date is older than 30
  days: promote it, keep it with a fresh dated line saying why it is still worth it, or
  retire it. Archive text is never rewritten; the open ledger may be regrouped.
- Before handing off, make the next live TODO actionable: name the next experiment or
  implementation step, its entry point and prerequisites, and any unresolved risks or
  verification gaps. Distinguish a measured result from an unpriced candidate, and link
  to the evidence rather than making the next agent reconstruct the session.
- Run `bun scripts/docs-check.ts` before handing off.

## Non-negotiables

- Design target: maximum tok/s for Qwen3.6-27B, Qwen3.6-35B-A3B and Qwen3.8-27B GGUF on
  this one machine (M5 Max, Metal). Batch 1. No portability hedging. (3.8-27B runs the
  3.6-27B graph unchanged — it is a registry entry, not a port.) **Amended 2026-09-06:**
  dense Qwen3-4B (`model_type: qwen3`, HF BF16 safetensors) is in scope as a full
  checkpoint AND as the text-conditioning encoder for the diffusion image transformers
  to come, and it is NOT a tok/s target. It is held to correctness bars and to costing
  the checkpoints above nothing; no arc of it argues for a hot-path change on its behalf
  (decisions.md "Dense Qwen3-4B is a full checkpoint AND the conditioning encoder").
  **Amended again 2026-09-07:** the diffusion image transformers are in scope on the same
  terms, Z-Image-Turbo first. They are held to correctness bars against the reference
  pipeline, they get a secondary time-per-image figure in docs/perf-state.md so it can be
  known, and no image arc argues for a hot-path change in the language models on its
  behalf. A denoising step is prefill-shaped compute, so the decode levers here do not
  transfer either way (decisions.md "Diffusion image transformers are in scope, held to
  correctness bars first").
  **Amended 2026-10-25, by the owner:** Flint (`ggml-org/Flint-GGUF`, Q4_K_M) is a tok/s
  target beside the Qwen checkpoints, on their terms and not the 4B's: a target
  amendment, so an arc of it may argue for a hot-path change on its own behalf. It is the
  first target that is not a Qwen model (decisions.md "Flint is a design target").
  **Amended 2026-12-07, by the owner:** Qwen4-35B-A3B (`ggml-org/Qwen4-35B-A3B-GGUF`,
  Q8_0) is a tok/s target on the Qwen checkpoints' terms. The owner asked for it to be
  supported at Q8 and for its perf fruit to be picked, so an arc of it may argue for a
  hot-path change on its own behalf. It is the first target whose file is Q8_0 and not
  a Q4 mix (decisions.md "Qwen4-35B-A3B is a design target").
- TODO.md is the deferred-work ledger. Scope is never silently dropped: it ships, it
  becomes a ledger item with context, or it is retired with a dated reason and a reopen
  condition (retired means not planned, not forbidden). Ledger text is never deleted:
  closed and retired items move verbatim to the archive.
- Every shipped arc updates the docs before it's done: dated log.md entry, README if
  the surface changed, decisions.md if a decision was made/changed/refuted, perf-state.md
  if a figure moved. A TODO.md update alone is not sufficient.
- The reference implementations (`ReferenceExperts`, and the DeltaNet reference once it
  lands) are frozen correctness oracles. Never "optimize" them.
- Any change touching model math re-runs the parity gate (docs/parity.md) before it
  ships. The harness is live: `bun scripts/parity-gate.ts` for the 35B,
  `--model 27b` for the dense file.

## Ground truth, in order of authority

1. llama.cpp master `src/models/qwen35.cpp`, `src/models/qwen35moe.cpp`, and
   `src/models/delta-net-base.cpp` (per-arch graphs moved out of llama-model.cpp) —
   the executable reference for both archs, including the delta-rule recurrence in
   recurrent and chunked (chunk=64) forms.
2. The GGUF metadata and tensor table of the blessed ggml-org files themselves.
3. HF transformers `modular_qwen3_5.py` / `modular_qwen3_5_moe.py` (thin shims over
   `modular_qwen3_next.py`, which holds the real math) — for intent, NOT for tensor
   layout: the GGUF has conversion-baked deltas (next section).
4. HF `config.json` of Qwen/Qwen3.6-* — last resort; its text params nest under
   `text_config` and its single `eos_token_id` is wrong for chat.

There are three llama.cpp pins and each checkpoint is graded against its own:
`reference/llama.cpp` at 6fe7498 for the Qwen 3.6 and 3.8 files and Flash-Next,
`reference/llama.cpp-flint` at a37cc461 for Flint, and `reference/llama.cpp-qwen4` at
aace1f5 for Qwen4-35B-A3B, whose `src/models/qwen4exp.cpp` is the executable reference
for that file (its merged tensors and its `qwen4` pre-tokenizer are not read by the
other two). The pins do not agree with each other on every form; the L2 norm in the
cheat sheet below is one.

That order is for the GGUF archs. **For dense `qwen3` the order is different and HF is
not demoted**: llama.cpp `src/models/qwen3.cpp` and HF `modeling_qwen3.py` are joint
authority and they agree on every form that could have gone the other way, because there
is no converter between us and these weights: we read the HF safetensors directly, so
none of the conversion deltas below apply. The `config.json` of the checkpoint itself is
authoritative for its own parameters here (it does not nest, and both its stop ids are in
`generation_config.json`), and diffusers' `pipeline_z_image.py` is authority for the
encoder role. Details: [docs/qwen3-dense.md](docs/qwen3-dense.md),
[docs/zimage.md](docs/zimage.md).

## Architecture cheat sheet (Qwen 3.6, ggml-org GGUF)

Shared by both models: head_dim 256; QK-RMSNorm over [256] per head (full-attention
layers only), applied before rope; partial NEoX rope over the first 64 dims, theta 1e7,
dims 64..255 unrotated (GGUF says IMROPE sections [11,11,10,0], which for text-only is
provably identical to NEoX over n_rot=64 — implement plain NEoX, still validate the
sections key); no biases anywhere except `ssm_dt.bias`-the-tensor (which is a
projection bias in name only — it's the dt offset vector); RMSNorm eps 1e-6; vocab
248320 (padded; real tokens end at 248076); untied embeddings, real `output.weight`
(Q6_K in Q4_K_M files); full attention at layer indices 3,7,11,… (`(i+1) % 4 == 0`),
gated DeltaNet everywhere else. Layer skeleton: `x + attn(norm(x))`, then
`h + ffn(post_attention_norm(h))` — post_attention_norm is the PRE-MLP norm; there is
no ffn_norm tensor.

Full-attention layer: `attn_q` is double-width (per-head interleaved `[q_h(256),
gate_h(256)] × n_head`); split q/gate by strided view, QK-norm on q AND k, rope q/k,
sdpa scale 1/√256, then `out *= sigmoid(gate)` BEFORE o_proj (`attn_output`).

Gated DeltaNet layer (all math per llama.cpp delta-net-base.cpp; state fp32):
`attn_qkv` → conv1d (depthwise, kernel 4, causal, NO bias, over the full fused width)
→ silu over the WHOLE fused stream (so q and k are silu'd before their L2 norm, not
just v) → split q [128×16H] / k [128×16H] / v [128×H_v] → L2-norm q,k in ggml's
clamp form `x / max(‖x‖, eps)` with eps = rms_norm_eps (ggml-cpu ops.cpp:4198-4204;
NOTE: HF uses `x·rsqrt(Σx²+eps)` — the two differ only for near-zero vectors, but
llama.cpp at the main pin 6fe7498 is the parity ground truth for these files, so the
clamp form is canonical here; llama.cpp master moved every GDN graph to the rsqrt form
by aace1f5, the Qwen4 pin, and xwen keeps the clamp form on every checkpoint) →
repeat k-heads to H_v (GGUF V-order is TILED, so plain repeat, not interleave) →
delta rule with `beta = sigmoid(ssm_beta @ x)`, `g = ssm_a * softplus(ssm_alpha @ x +
ssm_dt.bias)` where `ssm_a` is pre-baked `-exp(A_log)`; recurrent step:
`S = S*exp(g); d = (v − (S·k)) * beta; S += k⊗d; o = S·q/√128`. Then gated RMSNorm
(norm, × ssm_norm.weight [128], THEN × silu(z)) where `z = attn_gate @ x`, then
`ssm_out`. Conv state: last 3 columns of the fused qkv stream; delta state:
[128,128,H_v] fp32 per layer per seq.

27B (`qwen35`): 64 layers (16 full-attn), hidden 5120, 24 Q / 4 KV heads, dense SwiGLU
FFN 17408; DeltaNet: 16 K-heads, 48 V-heads, head dims 128 (inner 6144). GGUF ssm keys
mislead: `time_step_rank`=48=V-heads, `group_count`=16=K-heads, `state_size`=128=head
dim, `inner_size`=6144.

35B-A3B (`qwen35moe`): 40 layers (10 full-attn), hidden 2048, 16 Q / 2 KV heads;
DeltaNet: 16 K-heads, 32 V-heads (inner 4096). Every layer MoE (no dense FFN, no
`feed_forward_length` key): router `ffn_gate_inp` [2048,256] F32, softmax over all 256
THEN top-8 THEN renormalize (clamp sum ≥ 6.103515625e-5), no expert weight scale;
experts `ffn_{gate,up,down}_exps` Q4_K, 512-wide; shared expert `ffn_*_shexp` Q8_0
512-wide, output scaled by `sigmoid(ffn_gate_inp_shexp @ x)` (a [2048] vector → one
scalar per token), added to routed output.

Tokenizer/chat: ChatML. Specials: `<|im_start|>` 248045, `<|im_end|>` 248046,
`<|endoftext|>` 248044, `<think>` 248068 / `</think>` 248069 (single tokens, flagged
`special: false` in the 3.6 vocabulary and `special: true` in Qwen4's — handle by id in
the gen loop on both), `<tool_call>` 248058/248059,
`<tool_response>` 248066/248067. No BOS, ever. Stop on 248046 OR 248044. Sampling
defaults are MODE-KEYED per the official cards: thinking 1.0 / 0.95 / 20, non-thinking
0.7 / 0.80 / 20 on every checkpoint, plus `presence_penalty` 1.5 non-thinking on every
checkpoint and, thinking, 1.5 on the 35B-A3B alone (`SamplerOptions::recommended_for`,
`Model::recommended_presence_penalty`; explicit flags/config/request values always win).
The penalty is vLLM's presence penalty over the current reply's emitted ids, applied on
the device before the softmax so the fast path stays, and through the verify rows with a
round-end rollback truncation, so `--draft` and `--no-draft` stay equivalent (greedy
gate, 2026-09-06). `top_k` 0 means no top-k cut; 1 is greedy. Generation prompt ends inside an open
`<think>\n` unless thinking is disabled (then a closed empty block is emitted). The chat
template is a per-checkpoint DIALECT (`Model::chat_dialect`): the 3.8 template renders a
reasoning_effort system preamble (xhigh default / low have sentences, medium renders
nothing; only with thinking on; synthesizes a system block when the conversation has
none), defaults preserve_thinking TRUE (3.6: false), emits no block for an empty system
message (3.6 does), and does not split inline `<think>` out of assistant content
(3.6 does — `split_reasoning` is Qwen36-gated).

## Checkpoint location

HF cache (`HF_HUB_CACHE` > `HF_HOME/hub`), cache-first via hf-hub, download on miss.
**The default checkpoint is Qwen3.8-Flash-Next as of 2026-08-30** (`unsloth/
Qwen3.8-Flash-Next-GGUF`, UD-Q4_K_XL, four shards, 111 GB, no drafter) — so a zero-flag
`generate`/`chat`/`fetch` run downloads 111 GB on a cold cache, after the usual size
notice. **Every surface runs it as of 2026-08-30 (P4)**, `xwen serve` and `xwen batch`
included: cache images carry the QSA indexer rows and the PLE state, so
`Model::servable()` is true for every registry checkpoint and `default_servable()` ==
`default()`. Both are kept as the seam the next half-ported arch says no through, and
the fallback branch is dead code on purpose. The two gates that DID stay closed:
`auto_fetch()` false — so on the wire Flash-Next is listed and selectable exactly when
the file is really in the HF cache, and an uncached one is a 400 pointing at
`xwen fetch` — and `supports_drafting()` false (no drafter exists for the graph; D6).
**Qwen4-35B-A3B joined on 2026-12-07** as the second `qwen4exp` checkpoint:
`ggml-org/Qwen4-35B-A3B-GGUF`, `Qwen4-35B-A3B-Q8_0-0000{1,2,3}-of-00003.gguf`, 49.0 GB
on disk, alias `qwen4-35b`. Shard 1 is metadata only. 34.9 GB of weights are resident;
the 11.5 GB IQ4_NL n-gram table is mapped and never uploaded. It is not the default and is
not auto-fetched, on Flash-Next's terms (its section is below). **Its MTP head is wired
since 2026-12-12 and is OFF by default**: `--draft official` attaches ggml-org's
`mtp-Qwen4-35B-A3B-Q8_0.gguf`, 2.0 GB, from repo commit a13293c9. With the flag the CLI
fetches it, serve prefetches it at startup when this checkpoint is the served one, and a
request never downloads it. It was on by default for one commit (5083d9c, reverted by
236807c the same day).
Other repos/files (hub.rs): `ggml-org/Qwen3.6-27B-GGUF`,
`ggml-org/Qwen3.6-35B-A3B-GGUF` and `ggml-org/Qwen3.8-27B-GGUF`, Q4_K_M. Sizes: 19.1 GB
(27B), 20.4 GB (35B), 19.0 GB (3.8-27B). Q8_0: 28.6 / 36.9 / 28.6 GB. Drafter sidecars,
one per checkpoint and THREE kinds: `dflash-*-BF16.gguf` on the 3.6 pair (3.5 GB / 0.8 GB),
`mtp-Qwen3.8-27B-Q8_0.gguf` on the 3.8 (3.2 GB) and `mtp-Qwen4-35B-A3B-Q8_0.gguf` on
Qwen4-35B-A3B (2.0 GB), whose head is a different graph from the 3.8's. A sidecar is
ensured BEFORE its model on every surface, because fetching it can move `refs/main`, and
a cache miss links every cached file that is the same blob at the new commit before it
moves the ref (decisions.md "A cache miss carries the cached files forward, and a sidecar
is ensured before its model"). Every drafter accessor on `Model`
is `Option`, and Flash-Next is the checkpoint that exercises it: it ships none, so the
default run decodes plain and says so. MTP sidecars also exist for both 3.6 checkpoints
and are unused (they have DFlash
heads, which are the better drafter there). `mmproj-*` files are the vision tower —
never load them.
Inherited hf-hub trap: refs/main is read verbatim; a trailing newline in a manually
edited ref costs a full re-download.

## GGUF facts that differ from the HF checkpoint (conversion-baked)

- Every norm weight arrives multiply-ready on the GGUF path — never add 1 to ANY of
  them. (Upstream detail: HF stores zero-centered Gemma-style `(1+w)` norms and the
  converter bakes the +1 in; `ssm_norm.weight` was never zero-centered upstream, so
  the converter skips it — the end state is identical: multiply directly.)
- `ssm_a` = `-exp(A_log)` pre-baked. Use as-is: `g = ssm_a * softplus(...)`.
- V-head ordering is tiled (converter permutes attn_qkv V-rows, attn_gate, ssm_alpha,
  ssm_beta, ssm_a, ssm_dt.bias, conv1d V-channels, ssm_out columns). Plain
  `repeat`-style K-head broadcast is correct against GGUF weights; HF-style
  `repeat_interleave` is WRONG here.
- DeltaNet projections ship under attention names: `attn_qkv` (fused q+k+v; the conv
  runs over this full width) and `attn_gate` (the z gate). There is no `ssm_in`.
- No `ffn_norm`; `post_attention_norm` is the pre-MLP norm.
- `general.file_type` 15 = Q4_K_M, 7 = Q8_0. The Q4_K_M mix is a custom override:
  attn/ssm/shexp Q8_0, ffn/experts Q4_K (including down_exps — the usual Q6_K bump is
  absent), lm_head Q6_K, norms/routers/conv/ssm_a/dt F32, token_embd Q4_K. **Qwen3.8's
  Q4_K_M differs in exactly one plane**: its 16 `blk.N.attn_output.weight` tensors are
  Q6_K, not Q8_0 (upstream's `output.weight=q6_k` rule substring-catches `attn_output`).
  Nothing asserts on that plane's quant and lm_head already exercises Q6_K.
- `general.name` is what identifies a checkpoint, NOT the architecture: two releases ship
  the dense `qwen35` graph with byte-identical configs. The blessed files carry their
  exact full name ("Qwen3.6-27B", "Qwen3.6-35B-A3B", "Qwen3.8-27B"). The FILE decides
  (`XwenConfig::checkpoint` / `Model::identify`): `general.name` first, then the file
  name, each matched as an exact full name or a whole full name found inside it (never a
  bare "3.6"/"3.8" — that would make someone's 14B finetune the official 27B); a name
  matching two checkpoints identifies as neither. **`--model` is the ONE flag that names a
  checkpoint as of 2026-09-21** (`hub::ModelRef`): a registry alias or full name, else a
  path, read in that order, so a directory named like an alias is `./27b` and a value that
  is neither errors with both readings. `--model-size` is gone, and with it pinning a path
  to an entry: a path is whatever its file says, and a file that says nothing runs as
  `Arch::model()` with a logged warning, under its own file name (decisions/serving.md,
  the 2026-09-21 paragraph, has the reopen condition and the `alias=path` sketch).
  That rule is `XwenConfig::identify` (returning `Identity::Official`/`::Assumed`) and it
  applies on EVERY surface as of 2026-08-30, not just serve: `--model <gguf>` on
  `generate`/`chat`/`batch` reads the file too, because the checkpoint decides the chat
  dialect, the drafter and the label. Batch is the one surface where a name and a path can
  still arrive together, the payload's `"model"` beside `--model <path>`, so it is the one
  caller that passes `identify` a selection: the payload must agree with a file that
  identifies itself (disagreement on arch, name or `rope_theta` is a startup error) and
  settles one that identifies as nothing. `serve::engine::identify_checkpoint` is
  now only the mapping onto `Target` plus the startup log.
  **On `qwen4exp` the file's `tokenizer.ggml.pre` also speaks, as of 2026-12-07**: it is
  `qwen35` on Flash-Next and `qwen4` on Qwen4-35B-A3B, the two checkpoints sharing the
  arch and not the vocabulary. A file that names nothing is assumed by that key
  (`XwenConfig::declared_vocab_family`, `Model::by_qwen4exp_vocab_family`), so an
  unnamed Qwen4 conversion runs as Qwen4-35B-A3B and not as `Arch::model()`; a
  `general.name` or a batch selection that disagrees with the key is a load error
  naming both (`check_declared_vocab`, inside `identify`). `Generator::load` identifies
  ONCE and takes the tokenizer, the dialect and the think-close shape from that one
  answer. Before the fix a batch selection could pair the Qwen4 dialect with the 3.6
  tokenizer.
  Qwen3.8's tokenizer.json is NOT
  byte-identical to 3.6's — it adds seven audio/TTS specials at 248070-248076 over an
  identical base vocab and merge table — but the embedded 3.6 tokenizer is what ships
  (TODO.md).
- Both models are single-file GGUFs; tokenizer + chat template are embedded in the GGUF
  metadata AND vendored under reference/ (embedded into the binary via include_bytes!).
- The GGUF advertises only `eos_token_id = 248046` and has no second-stop key; the
  full stop list [248046, 248044] exists only in the safetensors repo's
  generation_config.json and is therefore HARDCODED in xwen, never read from the GGUF.
- llama.cpp's `gguf-py/constants.py` does not match the shipped files (lists SSM_IN,
  omits ssm_beta and the shexp set). The shipped tensor tables are the spec; never
  read constants.py as one.

## Qwen3-4B dense (`qwen3`, HF BF16 safetensors)

A second weight format and a second vocabulary, not a variant of the graphs above. It is
in the repo for two roles at once: a full LM checkpoint, and the text-conditioning
encoder that the diffusion image transformers will call in-process (Z-Image-Turbo
first). [docs/qwen3-dense.md](docs/qwen3-dense.md) is the architecture and the
verification bars, [docs/zimage.md](docs/zimage.md) is the encoder role,
[docs/records/qwen3-dense.md](docs/records/qwen3-dense.md) is the arc.

Shape: 36 layers, ALL full attention, hidden 2560, 32 Q / 8 KV heads, head_dim 128,
dense SwiGLU 9728, vocab 151936, rms_norm_eps 1e-6, tied embeddings, no biases, no
sliding window, no output gate. Rope is FULL NEoX over all 128 head dims (theta 1e6, or
5e6 on Instruct-2507), not the partial 64-of-256 of 3.6. QK-RMSNorm over [128] on every
layer, before rope, v untouched. GQA broadcast is repeat_interleave (KV head j serves Q
heads 4j..4j+3), which is the form the 3.6 GGUF path calls wrong for ITSELF; there is no
converter here, so no tiled V-order and no pre-baked norm. Specials 151643
`<|endoftext|>`, 151644 `<|im_start|>`, 151645 `<|im_end|>`, 151667 `<think>` / 151668
`</think>` (`special: false`, same by-id trap). No BOS. Stops on 151645 AND 151643, and
unlike 3.6 both are in the upstream `generation_config.json`.

State as of 2026-09-07, after Arc 3: **every surface runs the two language models** -
`generate`, `chat`, `serve`, `batch` and `encode-text` - and the ENCODER runs
`encode-text` alone. `auto_fetch()` is still false on all three, so an uncached checkpoint
is a 400 or a CLI error naming `xwen fetch` and never an 8 GB download inside a request.
`Model::not_servable_reason()` is the single source of `servable()` and of the one
sentence the CLI and the HTTP 400 both print, and that gate runs on `generate` and `chat`
too: loading the encoder there SUCCEEDS, its weights parsing and its config being a
language model's, so without the gate those surfaces generate fluent garbage out of the
zero-filled layer 35 instead of failing. There is no drafter for this architecture and
none is planned.

Traps, each of which has already cost someone time:

- **Z-Image ships a corrupt copy of Qwen3-4B.** `text_encoder/` shard 3 has
  `model.layers.35.mlp.up_proj.weight` zero-filled for 14,772,816 contiguous elements
  from element 27,003 and `down_proj` for 3,938,425 from element 20,930,265; base
  Qwen3-4B has none. Harmless for the encoder (index 35 never evaluates layer 35) and
  disqualifying for anything else, which is why that entry is encode-only. Its alias is
  `zimage-turbo-encoder` as of 2026-09-07; `zimage-turbo` names the full diffusion
  pipeline now (see below). The loader
  refuses any zero run past 4096 elements unless the REGISTRY ENTRY allowlists that
  tensor by name, so a bare directory outside the hub cache is refused and only the
  documented entry passes, named by alias or recognised by provenance.
  Never widen the allowlist to make a load succeed, and never point an LM surface at
  that copy: `Qwen/Qwen3-4B` is the faithful one.
- **NFC.** Every Qwen tokenizer.json declares an NFC normalizer that the HF runtime
  applies and llama.cpp does not. `encode` is not injective over decomposed spellings
  and `decode(encode(x))` returns the NFC form. Pre-existing, affects 3.6 identically. A
  fixture whose ids come from `llama-tokenize` is a valid oracle only for NFC input.
- **Specials are per tokenizer instance now**, resolved by token text at load
  (`LagunaTokenizer::specials()`), not the 248k constants. The constants survive only in
  `config.rs`'s GGUF-only EOG fold and `ConstraintFactory::embedded`. A new call site
  that reaches for a constant will be a wrong number on this vocabulary, not a missing
  one. `TOKENIZATION_RULES_VERSION` stays at 3 on purpose.
- **Identity for a safetensors directory** is provenance first, and the rule is about the
  REPO, not the snapshot (tightened 2026-09-07): a directory is `Official` when it sits
  under the entry's repo directory in the hub cache, at the entry's subdirectory, with
  every registry file present, under ANY snapshot commit. The repo directory is what
  separates Z-Image from base, their configs being byte-identical. Canonicalize the
  DIRECTORY and never a file, hub cache files being symlinks into shared blobs. Failing
  that it is `Assumed`, with `rope_theta` picking the release (5e6 Instruct-2507, else
  base, which wins the tie with Z-Image). There is no name inside the set, so the
  `general.name` passes are unreachable here. Provenance is also what grants an unnamed
  directory its entry's tokenizer path and zero-run allowlist (`CheckpointSource::open`),
  so the cached Z-Image `text_encoder/` opens by path as it does by alias, and a copy
  outside the cache is refused for its corrupt planes.
- **Thinking on the Qwen3 dialect is MODEL-opened, not prompt-seeded.** A prompt's
  reasoning state is `chat::ThinkingEntry` (Answer / Seeded / ModelOpens), and
  `ChatDialect::model_opens_thinking()` is true for Qwen3 alone: the template writes no
  `<think>` after the assistant header, so the model writes its own. The decode loop
  enters thinking on a think opener only when it is the reply's FIRST tagged token, so a
  later `<think>` is text. Two things follow that a change here will break silently: the
  think budget must hold until the opener rather than arm at position 0, and `--min-think`
  is gated on being inside a block, or under ModelOpens it bans the stop tokens as a
  minimum answer length. Marker retention is an explicit `MarkerText` policy per call
  (Strip for the event consumers, Keep for callers that split on the literal marker), not
  a dialect property; a review round caught the raw-text loops having silently changed for
  the shipped checkpoints.
- **`CheckpointSource` is the one open seam.** Every consumer that used to call
  `gguf::open` itself now routes through it, so a new checkpoint consumer goes there and
  not beside it. It carries the caller's `Device` on the safetensors arm on purpose: a
  fresh `Device::new_metal(0)` inside the loader is a DIFFERENT candle device from the
  Generator's, and every op between them a DeviceMismatch. Note that `Qwen3Set::open`
  scans all 8 GB on every open (~1.4 s in dev), which every routed caller now pays,
  `encode-text` and `logits-dump` included; it is the first thing to fix when
  `servable()` flips.
- **The Python exception.** `scripts/zimage-ref-dump.py` and, since 2026-09-21,
  `scripts/qwen-image-ref-dump.py` are the only Python in the repo, both run by hand under
  `uv` in a throwaway venv, never in CI. They exist because the encoders have no ONNX
  export and there is no bun path to torch. Two scripts of one kind, one per diffusion
  pipeline, are still not a precedent for anything else.
- **A GGUF whose arch string is `qwen3` is refused**, pointing at the safetensors
  directory. Safetensors is the form this architecture ships in here.
- **Serve carries one vocabulary per family and they follow the request's target**, not
  the process (Arc 3; two families when this was written, four since Flint and Qwen4). `src/serve/vocab.rs` holds one tokenizer plus grammar trie per
  `VocabFamily`, built together so they cannot disagree, and `constrain::shared()` is off
  every serve request path. Build a trie from the file its tokenizer was parsed from
  (`constrain::for_tokenizer` asks the tokenizer, which remembers its source); a trie and
  a tokenizer from different files agree about nothing and the symptom is wrong output,
  never an error. Lookup order for a family: the embedded copy for Qwen 3.6 with no search
  at all, then the served file's own, then any cached registry checkpoint of the family,
  then an ERROR naming the fetch. Never add a fallback to the embedded tokenizer: it would
  answer fluently in the wrong vocabulary. Mask width is `VocabFamily::logit_width()`,
  248320 against 151936, a registry constant because it is asked before any file is open.
  Qwen 3.6 and Qwen4 are both 248320 wide and are still two families with two tries: a
  width check cannot tell them apart, so the tests assert the factories by identity.
- **Prompt admission uses the REQUEST TARGET's trained context, not the served
  checkpoint's** (fixed 2026-09-07, d48a3f4). `Model::trained_context()` is the registry
  constant, read off the cached files: 262144 everywhere except `Qwen/Qwen3-4B` and the
  Z-Image encoder at 40960, and Qwen4-35B-A3B at 1,048,576. Admission reads
  `Model::usable_context()`, which equals the trained context on every checkpoint but
  Qwen4-35B-A3B, capped at 262,144 (its section below). The handler caps it by
  `--context-length` and names the checkpoint in the refusal. Before the fix the check used `AppState.max_ctx`, the served
  checkpoint's, which on a base-default server clamped Instruct-2507's 262144 to 40960;
  do not reintroduce that by reaching for the served window in a handler. The engine
  re-derives its own limit at load and that stays authoritative for what actually runs.

## Z-Image-Turbo (diffusion, vendored candle module)

The first thing here that is not a language model. `xwen image --prompt <text>` renders a
PNG: the repo's own Qwen3-4B encoder at hidden index 35, the S3-DiT transformer, eight
flow-match Euler steps, the Flux VAE decoder. [docs/zimage.md](docs/zimage.md) is the
architecture and the full trap list,
[docs/decisions/zimage.md](docs/decisions/zimage.md) the decisions,
[docs/records/zimage-pipeline.md](docs/records/zimage-pipeline.md) the arc.

Shape: 6,154,908,736 parameters, dim 3840, 30 heads of 128 with no GQA, SwiGLU 10240,
34 blocks executed (30 `layers` plus 2 `noise_refiner`, all modulated, plus 2
`context_refiner` that are not), RMSNorm eps 1e-5 in the HF `+eps` form, one
affine-free LayerNorm at eps 1e-6 in the final layer. Latent 16 channels at 8x, patch 2,
so 1024x1024 is 4096 image tokens. Shipped F32 (24.6 GB, three shards) but bf16 values
in an F32 container, so the load-time cast to bf16 loses nothing (12.3 GB resident);
**activations are f32 and only the weights bf16** as of 2026-09-07, which is what the
tensor gemm takes and what took step-0 parity to cosine 0.999999. VAE is the Flux VAE,
bf16 on disk, 168 MB, run in f32 under
`force_upcast`, `shift_factor` 0.1159 and `scaling_factor` 0.3611. Scheduler is
`FlowMatchEulerDiscreteScheduler`, static `shift` 3.0, 8 steps, no CFG.

The seams, so a change lands in one place:

- **`src/zimage/`** is candle's `z_image` at rev 21cca0b (PR #3261), vendored and
  corrected in four places toward the reference (caption padding after the embedder with
  the learned pad token and no mask; the sigma grid; rope tables in f64 and the rotation
  in f32; QK-norm eps from the config). `src/zimage/pipeline.rs` is ours. Never
  "resync" it with upstream: the corrections are the point, and its scheduler, padding
  and step count were all wrong.
- **`src/zimage/linear.rs`** is every projection in the transformer, and it is ours, not
  vendored (2026-09-07): a bf16 `[out, in]` weight plane through `ops::matmul_bf16`, the
  Metal-4 cooperative-tensor kernel the language models prefill on, at 36.6-38.6 TFLOPS
  where candle's steel gemm does 14-15.6 whatever dtype it is handed. Two things there
  fail silently if changed. The activation stream is f32 because the kernel's contract is
  f32 in and f32 out, so a bf16 stream reintroduces a cast at every one of the seven
  token-width linears per block. And the kernel stages each weight tile to f16, so
  `ensure_weights_fit_f16` refuses at load, by tensor name, any projection with
  `|w| > 65504`; never widen that to make a load succeed, the shipped checkpoint's
  largest weight being 14.0. `XWEN_ZIMAGE_LINEAR=candle` is the bisect arm beside
  `XWEN_ZIMAGE_ATTN`, sharing no matmul code with the shipped path, and
  `tests/zimage_microbench.rs` is the ignored bench that priced the choice
  (decisions/zimage.md "The transformer's linears run on xwen's Metal-4 tensor gemm").
- **Four fused seams from the morning of 2026-09-08**, none of them a math change. `ops::rope_pair` is
  the interleaved-pair rotation in one kernel, bitwise identical to the candle chain ONLY
  because contraction and reassociation are pinned off in it. `BlockNorm::forward_scaled`
  folds `1 + scale` into the `[dim]` norm weight instead of running a full-tensor
  `broadcast_mul`, which is the one non-bitwise change of the arc and costs 0.9 dB of image
  PSNR over eight steps, accepted (decisions/zimage.md "The adaLN scale folds into the norm
  weight"). `ops::gated_residual` is `h + gate * y` in one pass. And
  `ops::flash_attn_bidirectional` reuses the CAUSAL kernel unedited, by placing the
  queries at absolute position K so both mask tests go vacuous. **That flash kernel is a
  vendored copy of candle's steel attention, 13.1 TFLOP/s isolated, so it is NOT a faster
  arithmetic path**: it moved `attn.sdpa` 740 to 687 ms profiled and what it bought was f16
  k/v and single-pass permutes (decisions/zimage.md "Bidirectional attention is a
  query-position trick on the causal flash kernel"). It is the `flash` arm now, not the
  default.
- **`src/ops/flash_t.metal` / `flash_t.rs` is the shipped attention as of 2026-09-08
  (e5d9775)**, `ops::flash_attn_tensor`: bidirectional flash attention for head_dim 128 with
  QK^T and PV both through `mpp::tensor_ops::matmul2d`, the primitive the gemms run on. Q
  staged once as half, K and V read from device as f16, S to P in registers, O held in its
  cooperative destination tensor and rescaled per row through a slot mask, everything at
  simdgroup scope because this SDK static_asserts input cooperative tensors, `reduce_rows`
  and `map_iterator` to it. 5.80 ms against the steel copy's 20.05 at 30 x 4128 x 128, 45.1
  against 13.1 TFLOP/s; profiled `attn.sdpa` 698 to 231 ms; rel L2 1.6e-4 to 4.5e-4 against
  candle's f32 sdpa (NOT bitwise, q/k/v are f16 on the way in, and the test asserts the
  arms differ); parity step-0 cosine 0.999999, image PSNR 46.54 dB, 0.45 dB over the steel
  arm. `XWEN_ZIMAGE_ATTN` names FOUR arms: `tensor` (default, alias `xwen`) / `flash`
  (alias `steel`, the previous default) / `fused` (candle's SDPA) / `basic`, and
  `AttnImpl::SHIPPED` names the default once so the log guard and the serde default cannot
  drift. Two facts a rewrite will rediscover the hard way: an f32 operand under
  `relaxed_precision` is consumed at LESS than f16 precision (so Q is staged half), and
  `get_mask` from the header's own example does not exist, `is_valid_element` does
  (decisions/zimage.md "The shipped attention arm is a Metal-4 tensor-op kernel").
- **`src/ops/conv2d_direct.metal` / `.rs` and `src/ops/group_norm.metal` / `.rs` are the
  VAE decoder's conv path as of 2026-09-08 (a763c61)**, the `xwen` arm of
  `XWEN_ZIMAGE_VAE` (`candle` is the vendored im2col chain, the bisect arm). An
  implicit-gemm f32 3x3 and 1x1 conv on NCHW as candle stores it, simdgroup 8x8 MMA, the
  input tile and halo staged in threadgroup memory and the im2col operand formed as a
  transposed `simdgroup_load` at each tap, never written; 10-11 TFLOP/s at every decoder
  shape against candle's 1.2-4.4. Bias in the store; the GroupNorm affine, the silu and the
  2x nearest upsample folded into the input read and the residual into the store, so
  GroupNorm is one statistics read plus a per-channel fold and the apply kernel runs only for
  the mid-block attention's norm and the fallback. Decode 5.2 s to 1.36-1.44 s at 1024x1024,
  1.06 to 0.26 s at 512x512; VAE-alone PSNR 92.32 dB (bar 60), image PSNR unchanged. **Two
  kernel traps, each of which cost a day**: a simdgroup-matrix accumulator array spills to
  memory unless the tile loops are force-unrolled (`#pragma clang loop unroll(full)`; the
  first version ran 1 TFLOP/s, slower than candle), and a glue kernel bounds on an explicit
  `n` in its args and NEVER on `threads_per_grid`, the rounded-up launch count having
  written past the fold's outputs into pooled buffers while the kernel tests passed by luck
  (decisions/zimage.md "The VAE decodes on a direct implicit-gemm conv over NCHW").
- **`src/zimage/profile.rs`** is the per-stage profiler, `XWEN_ZIMAGE_PROFILE=1`, printing
  transformer stages as a mean per step over steps 2..8 and the VAE decode's stages; off,
  it is one `Option` check per site. **Profiled numbers are not figures**: every mark syncs
  AND evicts candle's buffer pool, so a table runs 1.39x high at 1024x1024 and its small
  elementwise rows about 1.9x, and since 2026-09-08 the gemm rows are known to carry it too
  (`ffn.w1w3` read 24.5 TFLOP/s profiled against 37-45 isolated, the pool eviction making
  every dispatch first-touch its 169 MB intermediate), so a row RANKS and
  `tests/zimage_microbench.rs` prices. Quote a step as a range with its ramp, "1.35 s first
  step rising to 2.0-2.1 s by step 8" on master e5d9775, never as an 8-step mean and not as
  one steady number: the ramp is 55% where it was 20% before the third arc, and `powermetrics`
  read it the same evening as a hardware clock limiter, 1620 MHz and 86-89 W for three steps
  then 900-1150 MHz at 25-35 W, the driver asking for the top P-state throughout, so at the
  plateau a kernel pays through joules and not FLOP/s; `scripts/zimage-power.sh` is the
  instrument (docs/benching.md, and decisions/measurement-discipline.md "A Z-Image step is quoted at
  steady state").
- **`Model::text_encoder()`** is where the conditioning comes from. The pipeline entry
  holds no encoder spec of its own and `src/zimage/` has no text encoder: it takes a
  `[T, 2560]` caption tensor and `XwenModel::encode` produces it. candle's own
  `text_encoder.rs` was deliberately not vendored, being an ungraded second
  implementation of the one thing in this path that has a reference gate.
- **`Format::Diffusion`** is a third registry format beside GGUF and safetensors, and
  exactly one of `is_gguf()`, `is_safetensors()` and `is_diffusion()` is true per entry
  (tested). `is_safetensors()` means specifically "a Qwen3 set the Qwen3 loader opens",
  which is why the pipeline could not be one: `identify_cached_dir` iterates those and
  would have made the snapshot root identify as a language model.
- **`check_size`** owns the accepted resolutions, and there are three rules: both sides
  positive multiples of 16, `(w/16) * (h/16)` a multiple of 32, and each side at most
  8192 px, which is the 512 positions its RoPE table holds. The `x_pad_token` path that
  would lift the second rule is unimplemented, so a size needing it is refused with the
  token count in the message rather than silently padded. The third rule exists because
  candle's Metal `index_select` clamps an out-of-range position instead of failing, so
  past it the run returns a wrong image rather than an error; the same bound is re-checked
  inside `forward` against the loaded `axes_lens`, which also catches a caption long
  enough to push the image past axis 0's 1536.
- Aliases: `zimage-turbo` is the PIPELINE and `zimage-turbo-encoder` is the encode-only
  entry. Neither is auto-fetched and neither appears in `/v1/models`. The pipeline is
  served by the images route below and by nothing else; `servable()` is still false for
  both, so the chat routes, `generate`, `chat` and `batch` refuse them with the one
  sentence `not_servable_reason` owns.
- **`src/serve/images.rs`** is the whole serve surface for images (2026-09-07): `POST
  /v1/images/generations`, `/images/generations` and `/proxy/openai/images/generations`
  on one handler, and the `image-engine` thread beside the language engine with its own
  lazy load and its own idle unload on `--idle-unload`. As of 2026-09-09,
  `src/memory.rs` coordinates residency across engines and updated Xwen processes.
  Keep its lease until models, host slots, preprocessors and GPU buffers are dropped
  and drained; a generation-only mutex leaves idle models resident. An ownership
  transfer must never create a fresh host snapshot, and the kernel's memory pressure level
  is telemetry only (2026-09-14): nothing cancels, evicts or refuses on it. An over-budget
  admission waits up to 10 s for the host counter to absorb a release before it refuses
  (2026-09-15); on the serve engines the request's watchdog bounds that wait, and the
  loaders, KV growth and the CLI wait the full window. Image area is capped at 1024
  squared until larger peaks are measured. [Memory safety record](docs/records/memory-safety.md). The
  prompt rendering both `xwen image` and the route use is
  `zimage::conditioning::prompt_ids`, so a change to how the caption is rendered lands in
  one place. The `model` rule is split by path (full name or nothing on the first two,
  anything on the proxy path, logged), `negative_prompt` and `guidance_scale` are 400s
  because Turbo would ignore them silently, and the route never returns 401, 402, 409 or
  429: a missing key is a 403 and a full queue a 503, because the ComfyUI client rewrites
  those four into comfy.org prompts (decisions/zimage.md "CLI first, then serve as
  OpenAI", the Arc C paragraph).

Traps that are silent, the short list (all of them, with evidence, in docs/zimage.md):
rope is INTERLEAVED-pair, not the NEoX every Qwen graph here uses; the joint sequence is
IMAGE FIRST and the output is a prefix narrow; modulation is `1 + scale` with `tanh`
gates and no shift term, in the order scale_msa/gate_msa/scale_mlp/gate_mlp; the `t` fed
in is `1 - sigma` AND the model output is negated; the 32-multiple pad tokens are
learned, applied after the embedder, and NOT masked; 8 steps, not the 9 the model card
says; the static shift is 3.0 and `calculate_shift` is dead code; fp16 is disqualified,
not merely slower, because activations exceed 65504 and the image comes out black; the
`flash` attention arm is candle's own steel attention at 13 TFLOP/s and the shipped `tensor`
arm is the Metal-4 kernel at 45, so an attention change is sized against `flash_t.metal` and
not against the steel copy; and the VAE runs f32 on purpose, so its conv kernel is simdgroup
MMA at 10-11 TFLOP/s and not the tensor path, the 60 dB bar having refused bf16.

The transformer IS graded, as of 2026-09-07: `tests/zimage_parity.rs` (run with
`--ignored`, 13-14 s) gates the step-0 velocity against diffusers' fp32 run of the same
weights at cosine 0.998 and mean relative error 0.04, with two wrong-graph brackets run
every time, gates the VAE alone at 60 dB PSNR, and reports the final latent and the image
PSNR after eight steps. The fixture under `tests/fixtures/zimage-transformer/` holds BOTH
inputs, the noise and the caption features, so the gate grades the transformer and not the
encoder; `scripts/zimage-ref-dump.py --stage transformer` regenerates it in under two
minutes, and `xwen image --latents <file> --cap-feats <file> --dump <dir>` runs the same
comparison by hand (`--cap-feats` skips the encoder entirely and the prompt is ignored).
It reads cosine 0.999999 and mean relative error 0.0008 as of 2026-09-07, an order of
magnitude inside torch's own bf16 spread, on the f32 activation stream; on the bf16
stream it read 0.999302 / 0.0205, which was 1.6x noisier than torch and was the
activations rather than the sdpa kernel (docs/records/zimage-perf.md). One thing not to
expect: there
is no `CheckpointSource` arm for diffusion weights; `ZImagePipeline::load` goes through
candle's `VarBuilder` directly, casting fp32 to bf16 one tensor at a time, which is a
deliberate deferral until a second consumer exists.

## Qwen-Image 2.1 (diffusion, written from diffusers)

The second image pipeline, text-to-image as of 2026-09-21 (1e028be):
`xwen image --model qwen-image-2.1` renders, `xwen encode-text --model
qwen-image-2.1-encoder` runs the encoder alone, and **serve renders it on the images
routes** by full name (3ccb17b); the multipart edits and variations routes refuse it.
Editing with reference images is shaped for and not wired. [docs/qwen-image.md](docs/qwen-image.md) is the architecture
and the full trap list, [docs/decisions/qwen-image.md](docs/decisions/qwen-image.md) the
decisions, [docs/records/qwen-image-t2i.md](docs/records/qwen-image-t2i.md) the arc, and
[docs/qwen-image-2.1-plan.md](docs/qwen-image-2.1-plan.md) the research, which the files
corrected in nine places.

Shape: `Qwen/Qwen-Image-2.1`, 33.1 GB, Qwen Research License (non-commercial, binds the
weights and not the outputs). A 7.12 B single-stream DiT, 32 blocks, dim 4096 = 32 heads
of 128, SwiGLU 12288, ONE shared modulation, bf16 on disk (14.2 GB); the FULL
Qwen3-VL-8B under `text_encoder/` (17.5 GB, of which the text tower is loaded); a
one-frame RGBA VAE that is **F32 on disk, 1.35 GB**; 64 latent channels at 16x, patch 1,
so 1024x1024 is 4096 tokens and the native 2048x2048 is 16384; 40 flow-match Euler steps
with a dynamic exponential shift, no guidance. Aliases `qwen-image-2.1` (the pipeline,
`Format::Diffusion`) and `qwen-image-2.1-encoder` (encode-only); neither is servable
as a language model, listed on `/v1/models` or auto-fetched by serve (a cached
`Qwen-Image-2.1` IS listed on `/v1/images/models`), and the CLI fetches with a notice as
it does for Z-Image.

The seams, so a change lands in one place:

- **`src/qwen_image/` is written from diffusers at `6256aa7`, not vendored**, candle
  having no module for this model. It reuses the Z-Image seams unedited
  (`zimage::linear::Projection` on an f32 stream, `ops::flash_attn_tensor`,
  `ops::rope_pair`, `ops::gated_residual`, `ops::silu_mul`, `seeded_noise`,
  `encode_png`, `ops::conv2d_direct`), and the one kernel written for it is the VAE's
  norm, `ops::channel_l2_norm`. `transformer.rs` owns the layout, the
  rope walk, the segmented attention and the prefix cache; `scheduler.rs` the
  dynamic-shift grid, its own file and NOT an arm in the vendored Z-Image scheduler;
  `vae.rs` the decoder and the encoder; `pipeline.rs` the loop, the size rule, the RGBA
  rule and `peak_bytes`; `conditioning.rs` the prompt.
- **The encoder is the dense Qwen3 loader, extended**, not a second implementation:
  `qwen3_vl` with its nested `text_config`, the `model.language_model.` prefix,
  `model.visual.*` and the untied head left out of routing, MRoPE accepted only as
  interleaved sections. Text-only MRoPE is plain NEoX, measured. An untied set is refused
  on every language path; `load_encoder` alone accepts it.
- **`EncoderSpec::final_norm` and `XwenModel::encode_spec`** are how "depth 36, BEFORE
  the final norm" is said. The repo's index 36 norms, and transformers 5.17 returns the
  normed state without the pipeline's hook; the normed state reads cosine 0.62 against the
  right one. Every spec-driven caller goes through `encode_spec`; never reach for bare
  `encode` with a spec in hand.
- **The sequence is an ordered list of segments with the target LAST**, and with
  reference images their latent rows sit INSIDE the text stream, each `<|image_pad|>`
  slot expanded four-fold, not after it. Attention is block-causal and runs as segments:
  one call per prefix segment, causal for text alone, one for the target over every key.
  `XWEN_QWEN_IMAGE_ATTN=basic` is the dense-mask arm.
- **The prefix K/V is kept from step 0** (diffusers' `use_kv_cache`, which the reference
  sample is produced under), so a later step runs the target rows alone.
  `XWEN_QWEN_IMAGE_CACHE=off` is the same math and therefore a bisect arm, never a
  wrong-graph bracket.
- **`keeps_alpha` owns the output form**: RGBA only when at least 10 pixels have alpha at
  most 8, RGB otherwise. An ordinary prompt's alpha is 252 to 255 with a sixth of the
  pixels at 254, and a transparent background sits at alpha 1, not 0, on the reference
  too. `encode_png` picks RGB8 or RGBA8 by channel count; a new consumer of
  `Rendered.image` must not assume three channels.
- **The VAE decodes on the direct conv by default** (`XWEN_QWEN_IMAGE_VAE`: `xwen`,
  `VaeImpl::SHIPPED`; `candle` is the bisect arm), 1e028be. Every decoder conv goes through
  `ops::conv2d_direct` with the bias, SiLU, residual, attention add and upsample-plus-
  shortcut folded in; the norm is `ops::channel_l2_norm`, its own kernel because a
  per-PIXEL factor times a per-channel gamma does not fit the GroupNorm fold, bounded on
  an explicit `n`, NOT bitwise against the chain (2e-6 of scale). The encoder and
  `quant_conv` stay on candle, and a test that walks the structure holds both halves.
  Low power, unpinned: the 1024x1024 decode 17.9-20.1 s to 4.5-5.4 s and the process peak
  55 GiB to 28 GiB, which is now the STEP PHASE. Drains are per stage on this arm (3% for
  8 GiB) and per convolution on candle's, where they are what evicts the pool (71 GiB
  without). `tests/qwen_image_microbench.rs` holds two ignored tests behind one `GPU`
  mutex; run one with `--exact`, the pair having once voided a run by sharing the device.
- **`peak_bytes` is fitted to measurement, per VAE arm**: 19 GiB plus 14 per megapixel on
  xwen (33 GiB at 1024x1024), 17 plus 48 on candle (65 GiB). The pre-load function
  resolves the arm as the loader does (`VaeImpl::resolve`), and a loaded pipeline prices
  from `loaded_peak_bytes`, so a candle fallback is never admitted on xwen's figure.
  `memory::qwen_image_peak` keeps the 1 MP cap because the 2048x2048 STEP PHASE is
  unmeasured (a decode alone there reads 42 GiB and fits), not because the model cannot.
  Re-fit the constants when either phase changes; a unit test holds the estimate above
  the measured ones.
- **Serve holds ONE image pipeline at a time and plans before it evicts** (3ccb17b,
  `src/serve/images.rs`, a `Pipeline` enum owning every per-model rule). `plan()` runs
  the cache check and renders and layout-checks the prompt from the tokenizer alone
  BEFORE any unload or admission, so a fault the plan can SEE (uncached, prompt length,
  layout, the per-model field rules) never evicts the other pipeline; keep new request
  faults on that side of the swap. A fault only the LOAD discovers still evicts first: a
  Z-Image request with a well-formed LoRA of the wrong dimensions unloads a resident
  Qwen-Image pipeline and then fails in `ZImageLoaded::open`. The encoder loads per request
  and is released before the render (`KEEP_QWEN_IMAGE_ENCODER` is the seam); admission is
  `memory::qwen_image_serve_peak`, the render's peak or a 34 GiB encode phase, an
  estimate. On the SHARED surface: `model` selects a pipeline by full name and absent
  means Z-Image, `--image-steps` is Z-Image's alone, `/health` gained `image_model`,
  and `GET /v1/images/models` (three prefixes, 403 rule) lists the cached pipelines with
  their defaults while `/v1/models` stays language-only. 400 is the client's fault, a
  broken tokenizer is a 500, an interruption a 503.

Traps that are silent, the short list (all of them in docs/qwen-image.md): the hidden
state is PRE-norm; the prompt is a raw template and the first 14 rows are dropped after
encoding; literal special-token text in a prompt stays text, on purpose; TEXT first and
the output is the target SUFFIX, where Z-Image is image first; `t` is `sigma` and the
velocity is NOT negated, where Z-Image feeds `1 - sigma` and negates; text rows read the
`t = 0` modulation row in every block, and the final layer runs on the target rows alone
with the real `t`; `txt_in`'s norm stores
`w - 1`, the only such norm; rope is interleaved-pair here and NEoX in the encoder, with
centred NEGATIVE h and w ids and f32 angles; the VAE's norm is an L2 norm over channels,
five of its nine shortcut stages are neither pools nor upsamples at one frame, 12
`time_conv` tensors are dead, and it denormalises the latent INSIDE `decode`; the noise
is unscaled and `mu` comes from the target's token count.

Both gates are `#[ignore]`d and FAIL rather than skip when a fixture or the weights are
missing. `tests/qwen_image_encoder.rs` (needs `XWEN_QWEN_IMAGE_REF_DIR`, the dump's out
dir) holds cosine 0.9999 on every row, relative error 0.03 past kept row 0 with 99% of
rows inside 0.01, and 0.05 on kept row 0, which carries a massive activation inside the
stack; a non-ignored test pins every per-row bar between the reference's own bf16 spread
and the normed wrong graph (the 99% share is the ignored gate's alone), so never move one
without re-reading `reference.json`.
`tests/qwen_image_parity.rs` grades the step-0 velocity at Z-Image's bars (cosine 0.998,
mean relative error 0.04) with two wrong graphs asserted outside, and the VAE alone at
60 dB. It reads cosine 1.000000 and 0.0006, brackets 0.9825 and 0.9874, VAE 91.07 dB and
a 40-step image at 57.30 dB. The dump commands are in docs/qwen-image.md. **There is no
time-per-image figure**: every timing so far was unpinned and in low power mode.

## Flint (`flint`, ggml-org GGUF)

A design target since 2026-10-25, and the first language model here that is not Qwen:
Recursive's 40B-A2.5B coding-agent MoE, trained from scratch, `ggml-org/Flint-GGUF`
Q4_K_M (23.4 GB, one file), alias `flint`, full name `Flint`.
[decisions/flint.md](docs/decisions/flint.md) is the decisions,
[records/flint-correctness.md](docs/records/flint-correctness.md) the arc. Ground truth is
llama.cpp `src/models/flint.cpp` at a37cc461 and the GGUF's own metadata, in that order;
transformers' `modular_flint.py` is for intent.

Shape: 49 layers, hidden 2048, 32 Q / 4 KV heads of 128 (KV head `h / 8`), separate
q/k/v, QK-RMSNorm [128] before rope, scale 1/√128, no output gate, untied head, vocab
150144. 35 layers are sliding (window 513) with NEoX rope over all 128 dims at theta 1e4;
14 are full attention with NO rope, at 0, 1, 5, 9, ..., 45, 48. The GGUF says which in two
identical bool[49] arrays, `sliding_window_pattern` and `rope_pattern`, `true` meaning
sliding and roped. Layers 0-1 are dense SwiGLU 6144, the other 47 MoE: 256 experts of 512,
sigmoid over all of them, top-6, renormalized (same 6.1e-5 clamp), plus an UNGATED shared
expert of 1024. The pre-FFN norm tensor is `ffn_norm`, not `post_attention_norm`. Stops
are 150001, 150003, 150005 and 150018, resolved by text from the vocabulary; the GGUF
advertises only 150001, and the Qwen stop ids are never folded in.

The seams, so a change lands in one place:

- **`Mixer::Flint(FlintAttn)`, `src/flint/attention.rs`**, is the only new block; the
  residual, norms, `DenseMlp`, `MoeBlock`, taps and head are the trunk's, and the FFN is
  chosen per layer. Two arms behind `XWEN_FLINT_ATTN`: `production` (the default,
  `AttnImpl::SHIPPED`) and `reference`, the frozen f32 oracle with an explicit sink column
  that the kernels are graded against. Never optimize `reference_attention`. Production
  takes geometry, not a mask: `visibility()` gives `(k_off, window)` to
  `ops::flash_attn_sinks` at prefill and `ops::attn_decode` (GQA-grouped split-K,
  `src/ops/attn_decode.metal`) at one row, and masks are built only for the reference
  arm. `forward` refuses a position that disagrees with the cache length.
- **`LayerCache::Swa` is reachable now**, built from `LayerKind::Swa { window }`. Its
  rollback, snapshot and disk framing predate Flint; `CacheGeometry` counts only the 14
  full layers for KV and adds the rings to a snapshot.
- **`Gating::Sigmoid`** takes the fused glue: a sigmoid branch in the router kernel,
  bitwise against `route_sigmoid_from_logits`, and ungated variants of the epilogue and
  the fused shared-expert pair (the pair to the gated pair's tolerance, not bitwise).
  `XWEN_MOE_GLUE_CLASSIC` closes it. Whether a shared expert is gated is read from the
  file (`ffn_gate_inp_shexp` present), never from the gating kind. Since 2d8529a the
  router kernel selects by counting on both gatings and falls to the bitonic network
  for a tie inside the top_k, a non-finite row or a short count, still bitwise. A
  saturated sigmoid ties, so the sigmoid router is the one that can fall back in
  practice: 1 of 34,733 tokens measured, at 1.37 times the network's cost per launch
  (decisions.md "The MoE router selects by counting").
- **The vocabulary is `VocabFamily::Flint`**, its `tokenizer.json` embedded
  (`LagunaTokenizer::embedded_flint()`); `Specials` reads the layout off the vocabulary, so
  `im_start`/`im_end` are `Option` and `eog()` is a slice. A test holds the embedded
  tokenizer token-for-token equal to the GGUF's. A server builds it only when Flint is
  selectable.
- **`ChatDialect::Flint`** is its own builder (`build_flint_parts`): GLM-like role
  markers, no turn terminator, client text sanitized the way the template does it, every
  assistant turn replays its reasoning, generation prompt `<|assistant|>`, thinking
  MODEL-opened. Thinking off is a no-op, not an error and not an empty block. `developer`
  is its own role (`Message::Developer`), rendered as a system turn on every Qwen dialect,
  and on Flint serve's `push_turn` neither merges same-role turns nor demotes a late
  system message (`renders_turns_in_place`). Tools render on the CLI and are a 400 on serve
  until a parser for `<arg_key>`/`<arg_value>` exists.
- **The oracle is `reference/llama.cpp-flint` at a37cc461**, its own submodule so the
  main pin's floors never move; `bash scripts/build-llamacpp.sh reference/llama.cpp-flint`
  builds it, and this revision needs `LLAMA_UI_GZIP=OFF`, which the script passes. Every
  Flint script defaults to its bin dir. The gate is `tests/flint_parity.rs`, the chunk
  test `tests/flint_chunks.rs` (docs/parity.md "The Flint track").

Traps that are silent:

- **Sinks** are raw, unscaled logits in the softmax denominator with no value. Dropping
  them still produces text; it reads argmax 0.029 against the oracle.
- **The full layers have no rope**, and the window counts the current position: 513 keys,
  512 back.
- **The routed down-projection input reaches 297,857**, 4.5x f16. The default prefill
  `mm_id` stages it as half and the per-column rescale (`needs_rescale`) is what keeps it
  finite, and the fused glue steps aside there (`FusedExperts::project` returns none); a
  new prefill path for the experts must keep that guard or read f32.
- **Prefill is 2-4% off exact per layer and decode is at 2e-7.** The prefill matmuls stage
  the weight tile as f16, and Flint's down projections cancel hard enough to amplify it.
  llama.cpp Metal does the same, so the parity gate cannot see it. Measured, not fixed.
- **Nothing past the first router is chunk-invariant**, even all-f32: a near-tie sigmoid
  router flips on last-place rounding and attention spreads it. Grade chunking on hidden
  states up to `ffn_norm-2`, never on logits.
- **No logits bar can see a window off by one** (512 reads inside the oracle's own
  noise). The ring test in `flint::attention` holds the window exactly, through the
  same `visibility()` the forward calls; keep both.
- **The oracle's own backends disagree**: llama.cpp CPU against Metal reads argmax 0.907.
  That is the acceptance bar, and a CPU-made fixture is refused, its distance from Metal
  being the bar's whole width.
- **Memory is flat, then follows the KV capacity**: 7.3-7.9 GB beyond the weights up to
  ~60k tokens, 16.3 GB at 198k. `flint_scratch_bytes` is `(7 GiB + 48 KiB per KV slot)
  x 1.05`, priced at KV growth, so `--max-ctx` is the limit. The reference arm's
  uncapped score tiles (~1.9 GB at 57k) are not in the fit.

## Qwen4-35B-A3B (`qwen4exp`, ggml-org GGUF)

A design target since 2026-12-07, and the second checkpoint on the `qwen4exp` graph:
Qwen's 35B-A3B MoE of 2026-12-03, Apache-2.0, `ggml-org/Qwen4-35B-A3B-GGUF` Q8_0 (three
shards, 49.0 GB), alias `qwen4-35b`, full name `Qwen4-35B-A3B`. It is Flash-Next scaled
down, so the graph, the caches and the kernels are the ones
[docs/qwen4exp-port.md](docs/qwen4exp-port.md) describes and nothing in `src/qwen4exp/`
was written for it to run. What is new is the file layout, the vocabulary and the chat
template. [decisions/qwen4.md](docs/decisions/qwen4.md) is the decisions,
[records/qwen4-35b-correctness.md](docs/records/qwen4-35b-correctness.md) the arc,
[records/qwen4-35b-perf-baseline.md](docs/records/qwen4-35b-perf-baseline.md) the first
figures and [records/qwen4-35b-hc-gate.md](docs/records/qwen4-35b-hc-gate.md) the first
perf lever, which did add a 256-run partition and BF16 kernels to the hyper-connection
gate for it. [records/qwen4-35b-decode-kernels.md](docs/records/qwen4-35b-decode-kernels.md)
is the second, the router by counting and a row-group kernel for its Q8_0 down gather.
[records/qwen4-35b-prefill-attention.md](docs/records/qwen4-35b-prefill-attention.md)
is the third and the first on prefill, a head-256 causal tensor kernel for full
attention.
[records/qwen4-35b-prefill-gemm-and-folds.md](docs/records/qwen4-35b-prefill-gemm-and-folds.md)
is the fourth and fifth: a split-activation gemm for the BF16 hyper-connection planes
at prefill, and two exact folds in the shared attention and MoE blocks.
[records/qwen4-35b-prefill-hc-write-norm.md](docs/records/qwen4-35b-prefill-hc-write-norm.md)
is the sixth: the carrier write-back and the next gate's norm in one kernel at
prefill, bitwise, with the table of every prefill profile row above 1%.
[records/qwen4-35b-prefill-hc-up-mix.md](docs/records/qwen4-35b-prefill-hc-up-mix.md)
is the seventh: the hyper-connection mix as the up gemm's epilogue at prefill, bitwise,
and the statement that the prefill ledger is closed.
[records/qwen4-35b-prefill-round2.md](docs/records/qwen4-35b-prefill-round2.md)
is the round that reopened it: a 4096-token prefill chunk below 16,384 tokens, the
DeltaNet z projection issued behind the scan, and everything else priced.
[records/qwen4-35b-high-context-cost.md](docs/records/qwen4-35b-high-context-cost.md)
is research with no code: where prefill and decode slow down between 4k and 131k
tokens, with every figure labelled measured, profiled, probed or estimated.
[records/qwen4-35b-mtp-drafting.md](docs/records/qwen4-35b-mtp-drafting.md) is the
drafting arc: the MTP head, the verify row route, the equivalence gate's two arms and
the default.
[records/qwen4-35b-dflash2-evaluation.md](docs/records/qwen4-35b-dflash2-evaluation.md)
is the second drafter, DFlash2, measured on llama.cpp and not ported.
Ground truth is llama.cpp `src/models/qwen4exp.cpp` at aace1f5 and the GGUF's own
metadata and tensor table, in that order; transformers' `modular_qwen4_moe.py` is a thin
subclass of `qwen4_exp` and is for intent.

Shape, all of it read from the file: 40 layers, hidden 2048, three gated-DeltaNet layers
then one QSA attention layer, ten times, so attention sits at 3, 7, ..., 39. Attention is
16 Q / 2 KV heads of 256 with the sigmoid output gate, partial NEoX rope over 64 dims at
theta 1e7, and an indexer of 4 heads of 128 with a budget of 2048 tokens in blocks of 4.
DeltaNet is 16 K-heads and 32 V-heads of 128 with the sigmoid z-gate. Every layer is MoE:
256 experts of 512, softmax, top-8, renormalized, plus a gated shared expert of 512. The
residual is the hyper-connection carrier, 4 streams of 2048 at rank 256. The n-gram table
sits on layer 1, `[160003584, 128]`, 16 hash heads of about 1e7 rows each. Vocab 248320,
untied head, trained context 1,048,576 of which 262,144 is usable here. Stops are 248046
and 248044, as on 3.6.

The plane dtypes are not Flash-Next's. Routed and shared experts, attention, `ssm_out`,
`token_embd`, `output`, `ple_key`, `ple_value`, `hc_attn_up` and `hc_attn_down_inject`
are Q8_0. `hc_ffn_up`, `hc_ffn_down_inject`, `output_hc_down/up`, `ssm_beta_alpha`,
`ple_conv1d` and the indexer projections are BF16. Norms, routers, conv, `ssm_a` and
`ssm_dt.bias` are F32. The n-gram table is IQ4_NL, 11.5 GB, mapped. The upstream README
says the hyper-connections are BF16; the attention-side pair matched the converter's
`attn_` rule first and is Q8_0.

The seams, so a change lands in one place:

- **Merged tensors are split at GGUF open, `split_merged_tensors` in `src/gguf.rs`.**
  The file stores `attn_qkv_gate`, `ssm_beta_alpha` and `hc_{attn,ffn}_down_inject` as
  one plane each, 140 of its 882 tensors, in `[a | b]` order: qkv then gate, beta then
  alpha, down then inject. Each becomes two virtual table entries over the same bytes,
  with the split point from the file's metadata, so every consumer keeps asking for
  `attn_qkv`, `attn_gate`, `ssm_beta`, `ssm_alpha`, `hc_*_down` and `hc_*_inject` and
  nothing is copied or dequantized. A file in the separate form is untouched, and a
  file with both forms, or a merged plane whose rows disagree with the metadata, is
  refused by name. `GgufFile::merged_tensors()` lists them and `xwen inspect` prints
  them. A new merged pair goes in that one function.
- **Two checkpoints share the arch, so the FILE says which it is, twice.** `identify`
  tells them apart by `general.name`, "Qwen4-35B-A3B" against Flash-Next's, and by
  `tokenizer.ggml.pre`, `qwen4` against `qwen35`. An unnamed `qwen4exp` GGUF with
  `pre = qwen4`, a Qwen4 finetune under another name included, is assumed to be
  Qwen4-35B-A3B with the logged warning; with `qwen35` or no key it is Flash-Next, which
  is still `Arch::model()`. A name or a selection that disagrees with the key is a load
  error mentioning `tokenizer.ggml.pre` (the GGUF-facts identity paragraph above).
- **The tokenizer is picked by vocab family, not by arch.**
  `LagunaTokenizer::embedded_for(VocabFamily)` is the one place a family maps to its
  compiled-in tokenizer, and `load_tokenizer` in `src/generate.rs` and `logits-dump`
  both ask it with the family of the identified checkpoint. `Generator::load` identifies
  once and passes that checkpoint down, so the tokenizer, the dialect and the tight
  think close cannot come from three different answers. A new call site that picks by
  arch gets the 3.6 tokenizer on this model.
- **`VocabFamily::Qwen4`**, logit width 248320, is its own family with its own
  `tokenizer.json`, vendored verbatim from upstream's `tokenizer-compat/` under
  `reference/qwen4/` and embedded (`LagunaTokenizer::embedded_qwen4()`). The structural
  ids are 3.6's, so the by-id `<think>` handling is unchanged. Tests hold the embedded
  file equal to the GGUF's vocabulary and its ids equal to `llama-tokenize` on 25
  prompts (`scripts/qwen4-fixtures.ts`, `tests/fixtures/qwen4-prompts.json`).
- **`ChatDialect::Qwen4`** is its own builder, `build_qwen4_parts` in `src/chat.rs`,
  held byte-exact to the upstream Jinja template on 42 conversations
  (`scripts/verify_chat_template_qwen4.ts`, `tests/fixtures/qwen4-chat.json`). Every
  prompt opens with a system block `Reasoning effort is set to {effort}.`, and a client
  system message is a second system turn after it. The levels are low, high (the
  default) and xhigh, with no medium, and thinking off is its own state. Thinking is
  prompt-seeded and TIGHT: the generation prompt ends `<|im_start|>assistant\n<think>`
  with no newline, and `<think></think>` with thinking off. Tool results are a `tool`
  role turn. `preserve_thinking` defaults true. The tool-call XML is the one serve's
  parser already reads. Tool JSON prints floats in full (`tojson_text_repr`), because
  the Jinja engine at this pin prints Python `repr` where the older pins print six
  significant digits. `closes_thinking_tight()` is true for this dialect alone and is
  what makes the think budget's forced close write no newline before `</think>`.
- **`ChatDialect::resolve_effort` is the ONE effort resolver**, for the CLI, batch, the
  native route and the OpenAI route, each keeping its own refusal wording. It takes the
  request's thinking, its effort (`EffortRequest::Level` or `::Off`) and the defaults.
  The level sets are `reasoning_efforts()` and `default_reasoning_effort()`, and
  `supports_reasoning_effort()` is just "the set is not empty", true on 3.8 and Qwen4.
  A table test holds the five older dialects to their old outcomes on all 900 inputs; a
  new surface calls the resolver and does not re-derive the rules.
- **The OpenAI normalizer has Qwen4-only rules, in `src/serve/openai.rs`**, each held to
  the template by a fixture case. Tool results are put in the template's order
  (`template_result_order`: call ids are kept until the next assistant turn, so results
  after an intervening user or system message are still sorted, stably). `reasoning` is
  read when `reasoning_content` is absent. Text parts of a content array are
  concatenated, where the older dialects join with a newline. Audio, video and unknown
  content parts are a 400, and so is a tool that is not an object (the renderer returns
  `ChatError::MalformedToolSpec`, so the CLI and batch refuse too). One fix is shared
  by every dialect: a bare tool schema with no `function` wrapper now types the reply's
  arguments, where it used to declare no types.
- **Usable context is 262,144, `Model::usable_context()`, and trained context is
  1,048,576.** `Arch::verified_context()` holds the cap and
  `config::context_cap_sentence` the one sentence every surface prints. A `--max-ctx`
  above it is an error on the CLI; serve clamps `--context-length` with a warning and
  starts. Two reasons, either sufficient: nothing above 262,144 is compared with the
  oracle, and the sparse-tile bitmap holds 65,536 blocks of 4 (`QSA_TILES_MAX_BLOCKS`),
  so a multi-token prefill chunk whose cache ends at 262,145 or later fails loudly with
  "blocks exceed the bitmap's 65536". Lifting the cap needs both (decisions/qwen4.md).
- **Prefill attention is `src/ops/flash_tc.metal` / `flash_tc.rs` since 03325f1**,
  `ops::flash_attn_causal_tensor` and `ops::flash_attn_tiles_tensor`: the head-256
  causal and masked sibling of `flash_t.metal`, for a multi-row chunk on
  `Arch::Qwen4Exp` (this model and Flash-Next) on the plain causal, selection and
  sparse-tile routes. Decode never reaches it, and the 3.6 and 3.8 graphs stay on
  candle's steel attention until their parity gate runs with the files cached
  (`wants_tensor_prefill` is the predicate). Four things a change will break silently.
  The kernel takes causality from the cache length and ignores the mask's values, so
  the route opens only under a selection or a mask marked `PrefillMask::causal`; a
  `from_raw` mask or none stays on steel, and MTP verify rows with non-causal masks
  must stay there too. A selection plane's contract is "a set sign bit hides, nothing
  is added", so -0.0 hides and a finite bias is a hard mask. The softmax weights are
  rounded to half before the sum and before P V, as llama.cpp's tensor kernel does;
  unrounded is 3 times less accurate on real inputs, and `relaxed_precision` false on
  P V returns garbage in this kernel's form. And every check runs before
  `cache.append`, so keep new ones there. `XWEN_ATTN_TENSOR_CLASSIC=1` is the steel
  path (decisions.md "Prefill attention on the `qwen4exp` checkpoints runs on a
  Metal-4 tensor kernel", [record](docs/records/qwen4-35b-prefill-attention.md)).
- **The BF16 hyper-connection planes prefill on `src/ops/bf16_split.metal` since
  61c4c81**, `ops::matmul_bf16_split`, above 32 rows on the 41 BF16 gates. It stages
  the f32 activation as two half terms, `hi = half(x)` and `lo = half(x - hi)`, and
  accumulates both products in f32, high term first, which keeps it in candle's f32
  class against an exact product (1.9e-7 to 1.1e-6 on captured inputs). The admission
  is per gate and at load, `activation_bounds` and `weight_floor_loss` in
  `src/qwen4exp/hc.rs`: no activation can leave half of f16's range (bounds in f64,
  503 and 3536 on the shipped file), the plane loses under 1e-7 of its energy to
  half's floor, the RMS eps is positive and finite, and anything non-finite refuses. A
  gate that fails keeps the f32 matmul and the load prints a line. Never loosen a
  bound to make a gate fuse: an activation past it becomes infinity with no error. The
  accumulation order was picked by the replay gate and is a selection on noise, not a
  finding. Routing is one pure function with a table test; its own switch and
  `XWEN_DENSE_MM_CLASSIC` close it, `XWEN_ATTN_MM_CLASSIC` does not (decisions.md "An
  f32 activation goes through the tensor gemm as two half terms",
  [record](docs/records/qwen4-35b-prefill-gemm-and-folds.md)).
- **`ops::qg_split` and `ops::gated_residual_rows` are shared-block folds since
  96e45e7**, and they are not Qwen4's alone. The first replaces the two strided copies
  and the gate permute of the double-width `attn_q` on every graph that runs
  `AttnBlock` at more than one row: the 3.6 and 3.8 files, Flash-Next, this model and
  the 3.8 MTP head. The second is `routed + sigmoid(gate) * shared` at the MoE tail
  wherever the shared expert is gated. Both are bitwise against the candle chains, the
  second only because contraction and reassociation are pinned off in it. Two rules a
  change will break silently: a block holding `ReferenceExperts` keeps candle's chain
  at the tail, or the oracle and production share the kernel under test; and the older
  `XWEN_ATTN_GLUE_CLASSIC` and `XWEN_MOE_GLUE_CLASSIC` must keep closing the folds, so
  each still means "candle only" for its block. Flint takes neither. The 35B parity
  gate has not been run on them, its file not being cached; Qwen3.8-27B is held
  bitwise at 600 tokens (decisions.md "Two prefill chains are folded into one kernel
  each", [record](docs/records/qwen4-35b-prefill-gemm-and-folds.md)).
- **This checkpoint prefills in 4096-token chunks while its cache holds at most 16,384
  tokens, since ff87aa3**, and it is the only one that does. The width is
  `Model::wide_prefill_chunk` (`WidePrefillChunk { width, below }` in `src/hub.rs`) and
  it reaches a model through the identity the load resolved:
  `Identity::wide_prefill_chunk` grants it to an `Official` Qwen4-35B-A3B and to nothing
  `Assumed`, and `XwenModel::load_identified` carries it. Plain `XwenModel::load` has no
  identity and stays at 2048, which is what tests and `spec-verify-bench` get. The walks
  are pure functions on `Arch` (`wide_chunk_at`, `span_chunk_widths`,
  `oneshot_chunk_widths`), and every surface asks `XwenModel::prefill_chunk_at`,
  `prefill_span_chunks` or `oneshot_chunks`; a new prefill loop asks one of those and
  never `Arch::prefill_chunk_default`. Four things a change will break silently. The
  bound is on the cache AFTER the forward lands, so a resume at position p goes wide
  only while p + 4096 <= 16,384; above it the measured gain is zero. A file only
  assumed to be this checkpoint must keep 2048, the width being fitted to the registry
  file's memory. Admission prices the wide chunk: `WIDE_CHUNK_SCRATCH_FLOOR` is 15 GiB,
  fitted to four measured peaks and held 5% above each by a test, and a PINNED width is
  priced at every position of the window, so pinning 4096 at the default window is
  refused. And `logits-dump` reads logits back in 2048-row slices; its sidecar key
  `prefill_chunk` is the configured width, 4096 here, whatever the prompt's length
  (decisions.md "Qwen4-35B-A3B prefills in 4096-token chunks while its cache holds at
  most 16,384 tokens", [record](docs/records/qwen4-35b-prefill-round2.md)).
- **A DeltaNet forward of more than 16 rows issues its z projection after the scan,
  since 5a921d9**, on every GDN checkpoint and not this one alone (`ops::gdn_z_first`,
  `LinearAttnBlock::forward_fused_ordered`). Both orders run the same kernels on the
  same inputs. Two rules: the 16-row gate keeps decode and every verify span on the
  order they were measured in, and the cache or the verify trail is committed only
  after the z projection is issued, in both orders, so a failed forward leaves the
  layer at its entry position. The 3.6 files' parity gate has not been run on it, the
  files not being cached; Qwen3.8-27B is held bitwise at 3851 tokens (decisions.md "A
  DeltaNet forward of more than 16 rows issues its z projection after the scan").
- **The MTP head is `Qwen4MtpHead`, `src/qwen4exp/mtp.rs`, and it is not the 3.8 head
  with other weights** (2026-12-12). It is one trunk-style layer stored at `blk.40`,
  built from the trunk's own QSA attention, indexer, MoE and hyper-connection blocks,
  reusing the target's `token_embd` and `output`. `DrafterKind::Qwen4Mtp` is the third
  drafter kind, and the chain loop is shared with the 3.8 head through `ChainHead` in
  `src/drafter.rs`. Four forms fail silently when wrong, and the tests assert wrong graphs
  outside the bars: the hidden input is the 8192-wide CARRIER before the tail
  mixer, not the post-norm hidden; `hnorm` is ONE RMS over the whole row; `eh_proj` runs
  per stream with the embedding in the low half; and a chain step feeds the head's own
  carrier forward while the lm head reads `nextn.hc_head`'s mix. The head writes no
  cache image (`image_kind()` is `None`), so on serve a rewind below what it holds, or a
  page-out and page-in, ENDS drafting for that conversation until a prefill from zero.
  Its memory is admitted at load (896 bytes a position, 0.23 GB at the full context) and
  at each K/V growth, and a refused growth caps the head and the reply goes on plain. Its
  draft context defaults to the whole usable context, `Model::draft_ctx_default`, where
  the other drafters keep 8192. Head syncs after plain steps are owed and paid in one
  batched forward (`SyncBacklog` in `decode_loop_mtp`), on the 3.8 head too; a new exit
  from that loop must flush.
- **A verify span of 2 to 8 rows runs QSA attention row by row since 35d01ca**,
  `verify_span_route` in `src/qwen4exp/stack.rs`: under the checkpoint armed for exactly
  that span, each QSA layer and its indexer take the one-token decode path, and every
  other block stays batched. A wider span, an unarmed one or `XWEN_VERIFY_ATTN_CLASSIC=1`
  stays on the prefill route. Three things a change will break silently. The route
  opens on `armed_span`, which `kv_checkpoint` sets and rollback, cache reset, snapshot
  restore and `import_full_kv` clear; a new path that replaces the cache must clear it
  too. A batched row is its decode step to ROUNDING, never to the bit: the first
  difference is at layer 1's PLE projections, a router near tie widens it, a row that
  parts moves the later rows of its span, and the indexer's budget is not the cause. And
  the rollback copies the kept DeltaNet state out of the trail (db86a0d, every GDN
  checkpoint); installing it by handle keeps two trails resident
  ([record](docs/records/qwen4-35b-mtp-drafting.md)).
- **The oracle is `reference/llama.cpp-qwen4` at aace1f5**, a third submodule so the
  other pins' floors never move; `bash scripts/build-llamacpp.sh
  reference/llama.cpp-qwen4` builds it. The check is `bun scripts/flashnext-replay.ts
  --model qwen4-35b --control XWEN_ATTN_F32=1`, which defaults to that checkout and to
  `/tmp/xwen-qwen4-replay`, beside per-position logits from `logits-dump
  --all-positions` against `llama-logits-all` (docs/parity.md "The Qwen4 track").

Traps that are silent:

- **The 3.6 tokenizer on this model produces wrong ids on a minority of words** and no
  error. `ignore_merges` is on here, so a pre-token that is a whole vocabulary entry is
  emitted before any merge: " Kaffee" is `[196502]` on Qwen4 and `[710, 2562, 2059]` on
  3.6. There is no NFC normalizer either, so a decomposed accent stays decomposed, where
  every other Qwen tokenizer here composes it.
- **Six markers are `special: true` here** and false on 3.6: `<think>`, `</think>` and
  the `<tool_call>` and `<tool_response>` pairs. xwen matches by added-vocabulary text
  either way, so nothing changed, but a consumer that reads the flag will see a
  different answer per vocabulary.
- **Thinking is tight.** The model closes `….</think>Answer` with no newline on either
  side. Any consumer that assumes `<think>\n` or `</think>\n\n` is wrong here. The
  think budget's forced close is tight too since 0cd7a8b, set per `Generator` from the
  dialect at load; a `Generator` built with `Generator::new` in a test defaults to the
  loose shape. `PINNED_RESERVE` is 109, the MAXIMUM over the embedded vocabularies in
  each one's own shape (Qwen 3.6 109, Qwen4 108, Flint 106), and a test asserts it is
  their maximum; a new vocabulary adds a row there.
- **Effort levels differ per dialect.** 3.8 has low, medium and xhigh; Qwen4 has low,
  high and xhigh. The OpenAI scale is nearest-mapped onto the target's set, `medium`
  to `high` here. The raw template parameter (CLI flag, native and batch fields, the
  `chat_template_kwargs` effort) is strict: a level the template lacks, or on Qwen4 a
  level beside an EXPLICIT thinking off, is an error or a 400, because the template
  raises on both.
- **On Qwen4 an explicit request effort turns thinking ON**, as the template does,
  whatever the server default; before 0cd7a8b it was silently dropped under a default
  of thinking off. A DEFAULT level beside thinking off resolves to off. `off` is a
  request value here (`reasoning_effort: "off"` on the native route and in the kwargs)
  and is still refused on 3.8. In a batch the layer that names the level is the
  request, so an item with only `reasoning_effort: low` thinks at low.
- **Literal special-token text in client content is not upstream's ids, and not
  llama.cpp's either.** xwen keeps its own policy, demoting the marker and encoding the
  fragments, which is the stream upstream's README shows for a conventional tokenizer.
  Qwen's tiktoken encoder encodes each data segment whole, and llama.cpp merges across
  the marker's edge: `<think>.` ends `[29, 13]` here and in the merged token 13867 there
  (decisions/qwen4.md).
- **The oracle's L2 norm is the rsqrt form at this pin** and xwen's is the clamp form.
  They differ only for near-zero vectors and no comparison so far sees it.
- **Several kill switches are bit-identical to the default on this checkpoint, so an
  A/B with them proves nothing.** At 3851 tokens `XWEN_QSA_CLASSIC=1` and
  `XWEN_QSA_HOST_MASK=1` match the default to the bit at every position, above the
  indexer's 2048 budget included, and so does `XWEN_PREFILL_CHUNK=512` (still a valid
  grade against the ORACLE, just not against the default), and
  `XWEN_MV_EXT_CLASSIC=1` because one-token decode never reaches it. The arms that ARE
  different code: `XWEN_QSA_SPARSE_MIN_KV=2048`, which forces the sparse-tile route and
  differs above 2048, and at decode `XWEN_ATTN_F32`, `XWEN_ATTN_DEQUANT`,
  `XWEN_DELTA_CLASSIC`, `XWEN_MV_CLASSIC` and `XWEN_HC_CLASSIC`. No switch changes
  WHICH blocks the indexer keeps, so there is no wrong-selection bracket.
  `XWEN_HC_GATE_CLASSIC=1` was on the bit-identical list until 4597170 and is different
  code at DECODE since, and still the default's own code at PREFILL, so a prefill A/B
  with it proves nothing. The same holds for `XWEN_HC_BF16_CLASSIC=1`. The path as it
  was before the fused gate needs both switches together (next trap).
  `XWEN_MOE_ROUTER_SORT_CLASSIC=1` (2d8529a) is bit-identical on EVERY checkpoint by
  the router kernel's contract, so it is a timing arm and never a control, and it runs
  inside the new kernel, so a "before" timing wants a pinned binary.
  `XWEN_MV_ID_Q8_ROWS_CLASSIC=1` is different code at decode here: this file's Q8_0
  down gather is the only cached plane on the row-group kernel, which is bounded and
  not bitwise ([record](docs/records/qwen4-35b-decode-kernels.md)).
  `XWEN_ATTN_TENSOR_CLASSIC=1` (03325f1) is different code at PREFILL here and on
  Flash-Next, steel against the tensor kernel, bounded and not bitwise, and the same
  code at decode. `XWEN_ATTN_F32=1` does NOT close the tensor route, so the replay
  gate's usual control arm runs the same prefill attention kernel as the default; a
  change to prefill attention also runs the gate with `--control
  XWEN_ATTN_TENSOR_CLASSIC=1` (docs/parity.md "The Qwen4 track").
  `XWEN_HC_BF16_SPLIT_CLASSIC=1` (61c4c81) is different code at PREFILL here, candle's
  f32 matmul against the split-activation gemm on the 41 BF16 gates, bounded and not
  bitwise, and the same code at decode and on every other checkpoint.
  `XWEN_ATTN_QG_SPLIT_CLASSIC=1` and `XWEN_MOE_SHEXP_ADD_CLASSIC=1` (96e45e7) are
  bit-identical on every checkpoint by construction, so they are timing arms and an
  A/B with them proves nothing about output
  ([record](docs/records/qwen4-35b-prefill-gemm-and-folds.md)).
  `XWEN_HC_WRITE_NORM_CLASSIC=1` (652e873) is bit-identical too, on this checkpoint
  and on Flash-Next: it keeps the prefill carrier write-back and the next gate's norm
  as two launches where the default runs `kernel_hc_write_norm`. The dump key
  `hc_write_norm` reads `mixed f/t` by DEFAULT on a file with a PLE layer, 158/160 here
  at 3851 tokens and 95/96 on Flash-Next at 600, the write ahead of the PLE layer never
  folding, so `mixed` there is not a fault. In `run_stack_hc` the carrier `stream` is
  current at every statement and a tapped forward takes the untapped route; a change
  that defers a write breaks both. The stack profiler's `ResidualAttn` and
  `ResidualFfn` stages record only where the pair is two launches, so a stack profile
  from before 652e873 does not compare row for row with one after
  ([record](docs/records/qwen4-35b-prefill-hc-write-norm.md)).
  `XWEN_HC_UP_MIX_CLASSIC=1` (354a75e) is bit-identical as well, on this checkpoint and
  on Flash-Next: it keeps the prefill up projection and `hc_mix` as two launches where
  the default runs one of the two kernels in **`src/ops/hc_up_mix.metal`**. That file is
  a seam with a rule. Its kernels are COPIES of the dense Q8_0 gemm in `dense_mm.metal`
  and the split-activation gemm in `bf16_split.metal`, in their own library, with the
  mix as an epilogue; an edit to a copied K loop is made in both places, and the no-GPU
  test `the_up_mix_k_loops_are_their_originals` fails when the marked text differs. The
  mix's rounding is pinned in `kernel_hc_mix` and in the fold alike, one fused
  multiply-add per stream in stream order with contraction and reassociation off, and
  changing one without the other breaks the bit identity. A read of 8 rows or fewer
  never folds, and a device that gives a thread more than 64 elements of the tile keeps
  two launches. The dump key `hc_up_mix` reads `fused` by default, and `hc_routes`
  counts a folded up projection as `gemm_mix` or `bf16_split_mix`, so a script that
  sums the `gemm` and `bf16_split` routes misses the up projections since 354a75e
  ([record](docs/records/qwen4-35b-prefill-hc-up-mix.md)).
  **Corrected 2026-12-12 (ff87aa3):** the sentence above that calls
  `XWEN_PREFILL_CHUNK=512` bit-identical was true of the kernels it was measured on
  and is not a contract. A chunk width changes which rows share a forward, and a row
  that lands alone runs the one-row kernels. `XWEN_PREFILL_CHUNK=2048` is now different
  chunking from this checkpoint's default. It is bit-identical at every position at
  3851 and 16,415 tokens, where both walks end in a multi-row chunk; at 2049 tokens
  the 2048 walk ends in one row and that row differs by 0.0079 of a logit at most,
  with the same argmax. So it is the timing arm for the wide chunk, and a control only
  on a prompt whose partitions were dumped.
  `XWEN_GDN_Z_FIRST_CLASSIC=1` (5a921d9) is bit-identical on every checkpoint by
  construction, the two orders running the same kernels on the same inputs, so it is a
  timing arm and an A/B with it proves nothing about output
  ([record](docs/records/qwen4-35b-prefill-round2.md)).
- **The fused hyper-connection decode gate runs on all 81 gates since 4597170, and it
  is a second table row, not a general partition.** Until then it never ran here while
  the dump said `"hc_gate":"fused"`: the down kernel was fitted to Flash-Next's carrier
  of 320 runs (160 threads, two runs each) and this model's is 4 x 2048 / 32 = 256, and
  the FFN-side and tail planes are BF16, which the kernels did not read. Now a 256-run
  carrier takes 256 threads at one run each and both kernels have a BF16 instantiation.
  A third carrier size (640, 384, 192 or 128 runs) still falls to the seven-dispatch
  split path, and a plane or a pipeline the gate cannot use leaves that gate on the
  path it ran before; the load prints one line with the counts when not every gate
  fuses, and prints it on neither shipped file. The dump's hc keys are counted in the
  read path now (`hc_gate`, `hc_gate_prefill`, `hc_bf16`, `hc_gemm`, `hc_routes`), so
  `hc_gate` reads `mixed f/t` when only some gates fused and `none` on a prefill-only
  dump, and `hc_gemm` reads `mixed` on this model's default prefill.
- **The BF16 hyper-connection planes are read as 16-bit at DECODE only, and prefill
  stays exact f32 on purpose.** `XWEN_HC_BF16_PREFILL=1` puts them on the bf16 tensor
  gemm at prefill, which stages the weight to half: +4.3% of prefill, +7% mean KL at
  3851 tokens, and replay step 114 of `long-mixed` goes hard (the oracle, the control
  arm and llama.cpp CPU prefer its token by 1.89, 2.21 and 3.25 logits). It is off by
  default and it is the measured candidate for the candle-gemm lever, not something to
  flip for speed. The decode gate itself moves that step by 0.000. Two consequences:
  the f32 copies stay resident for prefill, so the lever SAVED no memory and the 16-bit
  planes add 0.34 GB of mapped pages by arithmetic; and `XWEN_HC_BF16_CLASSIC=1` alone
  leaves the 40 Q8_0 gates fused (decisions.md "The hyper-connection prefill matmuls
  stay exact f32 on Qwen4-35B-A3B", [record](docs/records/qwen4-35b-hc-gate.md)).
  **Amended 2026-12-08 (61c4c81):** prefill no longer runs candle's f32 matmul on
  these planes. It runs the split-activation gemm of `bf16_split.metal`, which is in
  the f32 class against an exact product, so the heading's intent holds and its
  letter does not. The damage in the one-term route was the f32 activation consumed
  at reduced precision, not the weight. `XWEN_HC_BF16_PREFILL=1` is still the
  one-term route, still off, and still not something to flip for speed: 3.5e-4 to
  4.1e-4 off an exact product, one hard step over nine fixtures with the largest
  margins measured. The f32 copies stay resident for the kill switch and for a gate
  that fails its bound ([record](docs/records/qwen4-35b-prefill-gemm-and-folds.md)).
- **One hard replay step is inside this checkpoint's noise, and the gate still fails
  on it.** Over nine fixtures of 256 steps 03325f1 itself has one hard step, and two
  accumulation orders of one kernel that agree to 1e-7 got opposite verdicts on
  `code-short` step 87 under the `XWEN_ATTN_F32` control. The rule is unchanged, zero
  hard steps. What follows a hard step on a precision change is a host reference of
  the plane's own product on inputs captured from a real run, before anything is
  refused or shipped on the count. Six extra fixtures exist under the arc's scratch
  and are not committed; adopting them triples the gate's time (decisions.md "One
  hard replay step over three fixtures is inside Qwen4-35B-A3B's noise floor").
- **Mean KL against the Metal oracle does not rank kernels here.** llama.cpp with its
  tensor kernels off is 0.0074 and 0.0097 from its own default at 3851 tokens, with six
  hard positions, and every xwen arm sits inside that. Three attention kernels with
  errors of 8e-5, 2.5e-4 and 2.8e-4 against an exact reference read mean KLs in no
  such order. A first explanation of one such reading, "shared f16 accumulation", was
  simply false. Grade a prefill precision change by the gate's hard rule and by a host
  reference of the plane's own product on inputs captured from a real run
  (decisions.md "Mean KL against the Metal oracle does not rank kernels on
  Qwen4-35B-A3B").
- **This checkpoint amplifies rounding, so a short replay count is noise.** Two xwen arms
  differ from each other by up to 2.3 logits on a top-5 token (a near-tie top-8 router
  flip, as on Flint), and a 64-step mismatch count swings by about 3 on rounding alone.
  The 11-against-6 decode-against-prefill gap of the first arc was that: over 1500
  steps decode is off the oracle's argmax on 52, prefill on 51 and llama.cpp CPU on 66.
  That is why the gate runs 256 steps a fixture and compares with a witness instead of
  a fixed cap (Verification workflow, below).
- **The indexer's 2048-token budget bounds which keys a query attends, not the work.**
  Prefill falls from 3853 tok/s at 3851 tokens to 1271 at 131k, and all of that growth
  is in the ten QSA layers; everything else is flat within 4% a token from 16k to 131k
  (profiled). The mask route tests the whole `[chunk, cache]` selection plane per head
  before it can skip a key block, the sparse route attends the union of 32 queries'
  selections padded to the largest tile, and the indexer writes several
  `[chunk, cache / 4]` planes and the f32 mask. Attention is 60 to 92% of the slowdown
  at 131k and the indexer 8 to 40%; the bracket is a serialized profile against a probe
  and was not closed. At decode the 0.94 ms a token between 3851 and 131k is the
  indexer's score and its one-threadgroup select. `QSA_SPARSE_MIN_KV_DEFAULT`, 49,152,
  is Flash-Next's steel-era fit and too low here: the mask route everywhere is 10%
  faster over 32.8k to 65.5k, and it is not moved because decode after such a prefill
  read slower in four of four runs, unexplained
  ([record](docs/records/qwen4-35b-high-context-cost.md)).
- **The indexer above its 2048-token budget is graded on ONE fixture.** On the
  3851-token ids xwen is as close to the oracle above 2048 as below (mean KL 0.0070 and
  0.0060, where llama.cpp CPU against Metal reads 0.0161 and 0.0155), at chunks 2048,
  512 and 256 and on the forced sparse-tile route. Nothing longer is compared.
- **MTP sidecars exist and none is wired.** ggml-org ships `mtp-Qwen4-35B-A3B-*.gguf`,
  each a full QSA and MoE layer with its own embedding and head. Qwen updated the MTP
  weights on 2026-12-07 and ggml-org's sidecars predate that. **The sidecar comes from
  ggml-org and from nowhere else, by the owner** ("ggml throughout", 2026-12-07): its
  re-conversion is pending, and unsloth's re-converted file exists and is not used, not
  even to measure. A drafting arc checks ggml-org for the new head before it fits
  defaults, and refits when it lands (decisions.md "The MTP sidecar comes from ggml-org
  and from nowhere else"). 2026-12-08: ggml-org re-converted all three sidecars on
  2026-12-07 at 18:28Z (repo commit a13293c9) from Qwen's e45bb95 "Update MTP weights
  (1207)"; the trunk shards are byte-identical, and Qwen's 12-08 commit c93e56b changes
  only its README. So the pending sentence is history. The local HF cache is still on
  snapshot d41263c4 and holds no sidecar: fetch the new one before building.
  **Corrected 2026-12-12:** the heading of this trap is history too. The Q8_0 sidecar from
  a13293c9 is wired, behind `--draft official` (the seam bullets above), and the cache
  holds it.
- **llama.cpp's `draft-dflash2` at aace1f5 taps the stream mean, not the trained
  input, so its acceptance for that drafter is not a reference.** It feeds the drafter
  `hc_stream_mean` of the carrier entering layers 20, 24, 28, 32 and 36; SGLang and oMLX
  feed those layers' mixed attention input after PLE. On RadixArk's DFlash2 the pin
  reads 1.9 to 2.5 tokens a round and a hooked copy feeding the mixed input 2.2 to 3.6.
  DFlash2 is not ported: with the right taps it models at 0.85 to 0.97 of MTP
  ([record](docs/records/qwen4-35b-dflash2-evaluation.md)).
- **Four switches came with drafting, and they are not the same kind.**
  `XWEN_VERIFY_ROWWISE=1` is different code: the exact arm, an armed span forwarded as
  one-token decode steps on every architecture, bitwise plain decode at a plain step per
  row. It is read by VALUE, so `=0` and empty are off. `XWEN_VERIFY_ATTN_CLASSIC=1` is
  different code on a verify span and the same code on plain decode and prefill, so an
  A/B with it on either of those proves nothing. `XWEN_MTP_SYNC_EAGER=1` is a timing arm,
  one head-sync row per plain step, and with the pause controller on it can change which
  rounds pause. `XWEN_PICK_TRACE=<file>` is an instrument and changes no output.
  `scripts/parity-gate.ts` strips none of the four from its environment;
  `scripts/flashnext-replay.ts` strips every `XWEN_*`.
- **A drafted greedy run is not byte-identical to a plain one on this checkpoint, and
  that is inside the gate.** The batch verify arm forks where plain held a pick by a few
  tenths of a logit: code at token 37, held by 0.254. Compare text only under
  `XWEN_VERIFY_ROWWISE=1`, or grade a fork by plain's margin the way
  `scripts/spec-equivalence.ts` does.

## The candle situation

Identical to laguna, unchanged and not relitigated: candle git rev 21cca0b (ships
kernel_mul_mv_id_*/kernel_mul_mm_id_* and the residency-set APIs), objc2 crates
`=`-pinned to what that rev resolves. See ../laguna/CLAUDE.md §"The candle situation"
for the full history; xwen inherits the conclusion, not the retelling.

## Verification workflow

docs/parity.md owns tiers, floors, taps, and runbook — don't restate them, re-read
them. The harness is live as of 2026-07-28 (P7): `bun scripts/parity-gate.ts`
(add `--model 27b` for the dense file) runs the whole Track-B cycle and exits
nonzero on any failure. It needs the oracle built once —
`bash scripts/build-llamacpp.sh` against the pinned clone in `reference/llama.cpp`.
`cargo test --release` (ops tests need a Metal device) still covers the
kernel-vs-reference invariants and is the fast pre-check. **The two `qwen4exp`
checkpoints cannot run that harness.** Flash-Next's check is `bun
scripts/flashnext-replay.ts --control <kill switch>=1` (forced replay against
llama-server over the committed fixtures, oracle cached under /tmp; a mismatch is excused
when the oracle OR the control arm held the decision by less than the band, ≤8 excuses,
everything else hard; docs/parity.md "Limitations"). Without `--control` it fails on a
recorded engine near-tie, so the controlled form is the check. **Qwen4-35B-A3B's check is
`bun scripts/flashnext-replay.ts --model qwen4-35b --control XWEN_ATTN_F32=1`**, against
its own oracle checkout and cache directory, and its rules differ: fixtures from its own
tokenizer, 256 steps each, and llama.cpp's CPU backend teacher-forced along the Metal
trajectory as a witness. A mismatch is also excused when the witness held the decision by
less than the band, there is no fixed cap, and the run fails when xwen is off the
trajectory on more steps than the witness by over `2 * sqrt(xwen + cpu)`, summed over the
fixtures (26 against 23 with an allowance of 14 on 0cd7a8b, 25 against 23 with 13.9 on
4597170, both 2026-12-07; 24 against 23 with 13.7 on 88b809b, 2026-12-12, under both
controls with no hard step). Every arm records its top 20 candidates on this checkpoint
since 4597170, so a pick below fifth place has a gap; no rule changed, `--bin` grades a
pinned build and `--candidate KEY=VAL` an opt-in (docs/parity.md "The Qwen4
track", decisions.md "The Qwen4 replay gate grades xwen against llama.cpp's CPU backend").

**Drafting has its own gate, `bun scripts/spec-equivalence.ts`, and it runs two arms**
(2026-12-12). In greedy mode every prompt runs plain, under the exact arm
(`XWEN_VERIFY_ROWWISE=1`) and under the batch arm that ships. The exact arm must be
byte-identical to plain. The batch arm passes when identical, and a fork is excused only
when plain held its pick at the first differing token by less than 0.5 logit, the replay
gate's band; excuses are printed and not capped. Each run proves which arm it took from
`--stats`, each arm must show a full, a partial and a zero accept, and a run with no
comparison exits nonzero. A default-list checkpoint that is not cached is SKIPPED with a
line, so a green run names what it did not check: the 3.6 pair has not been run under
these rules. Sampled mode is a diagnostic and is not exact (docs/parity.md "The drafting
equivalence gate").

**A green `cargo test` does not mean the cache-backed tests ran.** A great many read the
real checkpoints and self-skip when the HF cache lacks them. Every one of those skips goes
through `crate::test_support` (2026-09-07), which prints a SKIPPED line naming the file
and the fetch that would supply it, and `XWEN_REQUIRE_HF_CACHE=1` turns every skip into a
failure. Run `XWEN_REQUIRE_HF_CACHE=1 cargo test --release` when green has to mean those
paths really executed, and route any NEW self-skip through `test_support` rather than an
`eprintln!` and a `return`: an outside review found the two tests proving the Qwen3
vocabulary never crosses over were silently vacuous on a clean checkout.

**A bit-identical A/B is a result only when the two sides are known to be different
code.** `XWEN_QWEN3_ATTN=sdpa` was read as ruling out the flash kernel because it matched
to the bit; candle's Metal sdpa above one token dispatches the steel kernel that
`flash.metal` is a copy of, so it was one kernel compared with itself. The arm is a real
f32 chain since 30995b9 and its tiny-model test asserts a NONZERO difference under the
bar, which is the shape a reference arm's test should have.

## Operational hazards (each has already bitten laguna once; the machine is the same)

- One large model process at a time or GPU OOM. Two 20 GB processes fit RAM but not
  comfort; the 27B Q8_0 (28.6 GB) plus anything else is asking for it.
- Never pipe model output through a pager (`glance` exists; an EOF-spinning llama-cli
  once fed 88 GB into `less` on the laguna side). Scripted llama-cli needs
  `-st -no-cnv </dev/null`.
- Anonymous RSS lies under mmap — the weights are file-backed. Judge memory by
  footprint (`footprint <pid>`), not RSS.
- Never build with a nix Apple SDK in the env: flake.nix uses mkShellNoCC on purpose;
  a nixpkgs SDKROOT links pre-Metal-4 and every tensor-kernel compile fails at
  runtime. Diagnose with `otool -l target/release/xwen | grep -A4 LC_BUILD_VERSION`.
- Never report first-forward prefill as steady-state; state the power mode next to
  every number.
- The Metal working set is 107.5 GiB and Flash-Next measured 93.2 GB of it resident: an
  82.53 GB trunk (the file is 111.33 GB, of which the 28.80 GB PLE table is mapped and
  never uploaded) plus the PLE working window and the dequantized planes. After the KV
  cache's 3.22 GB and the indexer planes' 2.01, about 17 GB is left for a prefill
  forward's transients. Those transients scale with the chunk TIMES the cache length, not
  with the chunk, which is why a 2048-token chunk that is fine at 4k tokens is ~18 GB at
  92k and fails. It fails as `kIOGPUCommandBufferCallbackErrorOutOfMemory` at the next
  `synchronize()` — the span-closing drain, or a between-chunk one deep in a conversation
  — so the error points at a drain and not at whatever allocated too much
  ([record](docs/records/gpu-working-set.md)).
- Qwen-specific: the tokenizer has no BOS and chat stops on TWO eos ids — a gen loop
  that only checks 248044 runs through turn boundaries and looks like "the model won't
  stop", which is a config bug, not a sampling bug.
- Install with `just install` (`cargo install --path . --locked`). Plain
  `cargo install` IGNORES Cargo.lock: it silently re-resolves all deps, and a
  drifted metal/objc2 crate set has produced a binary whose Metal-4 kernels fail
  to compile at runtime (dense_mm.metal, mpp::tensor_ops identifiers
  undeclared). Same failure smell as the nix-SDK trap above, different cause.

## Perf state

[docs/perf-state.md](docs/perf-state.md) is the single source for current figures; these
are the headlines. Plain decode as of 2026-09-06, both at 24c4069: **35B-A3B 127.0 tok/s**
and **Flash-Next 52.9 at 596 tokens** (it ships no drafter, so it decodes plain; 54.0 on
88b809b, 2026-12-12).
**Qwen4-35B-A3B 87.9 at 596 tokens** and 82.8 at 3851, 80.0 at 65k and 76.8 at 131k
(2026-12-12, 88b809b, plain, a quiet re-measure; drafted by its MTP head at the registry
defaults 98.8 on the code fixture and 107.0 on chat, +10.6% and +19.6% over plain in the
same rounds, +17.6 to +17.7% on two 4k prompts, all GREEDY; over twenty prompts greedy it
read at or above plain on every valid one, +0.6% at worst, relative only. Drafting is
OFF by default there: at the default sampling with thinking on it reads below plain on
twelve of seventeen prompts, and with thinking off it pays on code alone). Before that 85.6 and 81.1 (2026-12-07,
4597170, plain, no drafter wired; 77.3 and 73.6 for 0cd7a8b in the same rounds, the fused hyper-connection
gate being +10.7% and +10.2%), against a bytes-only ceiling of 141-148 with the
hyper-connection planes read as 16-bit. Those absolutes are one lever old: 2d8529a (the
router by counting, a Q8_0 row-group gather) is +2.5% and +2.3% on top by paired A/B on
a shared machine, Flint +2.9% and Flash-Next +1.0%, recorded as relative figures only
until a quiet re-measure. The
dense pair as last fitted: **27B 24.8-25.3 plain, 37.5-38.2 drafted on code**
(2026-08-08), **3.8-27B 23.7-24.8 plain, 34.4-35.7 drafted on code** (2026-08-15).
Prefill: **35B 3081-3090 at 3803 tokens** and **Flash-Next 1140 at 3851** (2026-08-30 and
2026-09-05; Flash-Next 1824 at 3851 on 88b809b, 2026-12-12), **Flash-Next 428-456 at 131424** (2026-09-06, sparse-tile attention; 231 that
morning), **Qwen4-35B-A3B 3853 at 3851**, 3004 at 15,864, 1768 at 65k and 1271 at 131k
(2026-12-12, 88b809b, a quiet re-measure, consistent with the paired gains that follow);
before that 2776-2792 at 3851 and 1018 at 131,411 (2026-12-07; those are five levers old, 03325f1 putting prefill attention
on a tensor kernel for +10.0% at 3851, +21.2% at 16k and +33.1% at 65k on top by paired
A/B on a shared machine, 61c4c81 with 96e45e7 another +8.3 to +8.8% at 3851 on top of that, 652e873 about +2% more and 354a75e +1.6% more, about +24% since 2d8529a by arithmetic, the prefill ledger closed and relative only until a quiet re-measure; reopened 2026-12-11, and by d714f7c a 4096-token chunk below 16,384 tokens with the z projection behind the scan is +9.5% more at 3851 and +8.7% at 15,864, relative only as well), the dense **27B 702 at 880 tokens** (2026-07-29; recorded as "at 925" until
2026-09-06, which is the bench fixture's NAME and not its token count). Read a drafted or an A/B figure
only against the arm measured in its own session.

Three rules do not bend. [docs/benching.md](docs/benching.md) has the rest, and the
ceilings that rank the remaining levers are in perf-state.md.

- State the `pmset -g` line verbatim as of the session, and never claim high-power mode.
  Neither `lowpowermode` nor `powermode` can confirm it.
- One large model process at a time, and never a test suite alongside a bench.
- Bench a PINNED binary: a detached-worktree build under /tmp, `--bin` on the harness.
  A coding agent's `cargo build` in the main tree swaps the binary and its kernels under
  a running harness.

## Drafting (SHIPPED and ON BY DEFAULT; all three checkpoints as of 2026-08-15)

TWO drafter kinds, one verify machinery. **Amended 2026-12-12: three kinds and a fourth
checkpoint.** Qwen4-35B-A3B drafts with its own MTP head, `Qwen4MtpHead` in
`src/qwen4exp/mtp.rs`, a chain head like the 3.8's and a different graph (its seam and
traps are in the Qwen4-35B-A3B section above). **It is OFF by default there, like the
35B-A3B, and `--draft official` is the opt-in.** It was on for one commit, 5083d9c,
reverted the same day by 236807c: the flip was decided on greedy runs, a zero-flag run
samples. At the default sampling, thinking on, margin 0 reads below plain on twelve of
seventeen valid prompts (-14.5% at the lowest) and margin 1.0 on 8 of the 13 it was run
on (-3.8%); thinking off, code pays at both margins (+19.0% and +9.5% by median) and
chat does not. So drafting here pays under greedy decoding and on non-thinking code,
and neither margin makes it a default. **A default is fitted and gated
at the sampling a zero-flag run uses, never at greedy**
(decisions.md "A default is fitted and gated at the sampling a zero-flag run uses, not
at greedy"). Reopen with a pause controller that reads acceptance under sampling, or a
head that accepts more under sampling, graded on a sampled reading, thinking on and
off, that holds the owner's rule over the wide set. A second drafter for this checkpoint,
RadixArk's DFlash2, was measured on llama.cpp and retired without xwen code: per
position it accepts about as often as the MTP head and each round costs more
([record](docs/records/qwen4-35b-dflash2-evaluation.md)). The heading's "all three" is the count as
of 2026-08-15. `--no-draft` opts out; a zero-flag run fetches
and loads the checkpoint's own sidecar. **Except on the 35B-A3B as of 2026-09-06**, where
the default is off: its drafted arm now reads below plain at every length (-8% at 1k
tokens, -37% at 16k), the router gemv having lifted plain decode by 10.3% past the level
the drafting defaults were fitted against, so there `--draft official` is the opt-IN. The
heading above still holds for the other two. What silence means is
`Model::draft_default_on()`, on every surface; the fitted `p_min` and depth are
untouched, and the standing retune decides whether the 35B goes back on. Which kind a
checkpoint ships is
`Model::drafter_kind()`, the file itself is the authority once opened
(`drafter::classify`), and `src/drafter.rs` is the seam. Everything downstream of the
proposal — checkpoint, batched `forward_all_logits`, `accept_drafts`, `kv_rollback`, the
retention cap, the auto-pause controller — is kind-agnostic, which is the whole reason a
second kind was affordable.

**DFlash block drafting (the 3.6 pair).** Adapted (P9), made a both-checkpoint win by the
K-snapshot fused verify (P9a) and flipped to opt-out the same day (3.5 GB 27B / 0.8 GB
35B). Sidecar facts (arch `dflash`; 27B: 5 layers, sliding_window 2048, taps
[2,17,32,47,62], mask 248070; 35B: 6 layers, sliding_window 4096, taps
[2,7,12,17,23,28,33,38], mask 248077; both block_size 16, fc.weight over concatenated
tapped layer outputs, own ffn_norm, q/k-norms [128]). It denoises a whole block in ONE
forward, so depth is nearly free and 15 is a cap, not a fitted value. Verify-walk
rollback uses the fused scan's K-snapshot planes (most-recent-first, llama.cpp's shape;
decisions.md "Model math").

**MTP chain drafting (Qwen3.8-27B).** `mtp-Qwen3.8-27B-Q8_0.gguf`, 3.2 GB, 18 tensors,
`src/mtp.rs`. The head is a 65th trunk-flavour full-attention layer with its own KV:
`eh_proj` over `[enorm(embed) ⊕ hnorm(hidden)]`, then the trunk's own `AttnBlock`/`Rope`
(so partial NEoX rope, QK-norm and the sigmoid output gate are the blessed ones, not a
re-derivation), then `shared_head_norm`. It REUSES the target's quantized `token_embd`
and `output` — the sidecar's BF16 duplicates of both are deliberately ignored, which is
3 GB of its 3.16 saved for nothing lost. It chains one forward per step and self-feeds,
so depth costs linearly and pays off geometrically less: llama.cpp's fitted `n_max` is 3
and so is ours. Ground truth is llama.cpp `graph_mtp` in `src/models/qwen35.cpp` plus the
chain semantics in `common/speculative.cpp`.

TWO silent-garbage traps in that head, both pinned by tests because neither fails loudly:
(1) **concat order is EMBEDDING FIRST** — `eh_proj` takes the embedding in the low half;
swapping the halves yields a graph that runs and drafts noise. (2) **both residuals
anchor on `eh_proj`'s OUTPUT** — `inpSA = eh_proj(cat)`, and attention and FFN both add
back to that; there is no outer residual re-adding the embedding or the incoming hidden.
A third, invisible in the tensor names: the `h` input is the target's hidden AFTER
`output_norm` (upstream commit 166fe294 chose that deliberately). The DFlash spec taps
are PRE-norm layer outputs and are the WRONG source; `XwenModel` has a separate accessor.
The sync rule is the other thing to get exactly right and it lives in one function: the
head's KV row for position `p` is built from `(token_p, hidden_{p-1})` — shifted right by
one, position 0 taking a zero hidden, mirroring llama.cpp's initial `pending_h` — and
`sync` takes tokens and hiddens at the SAME positions and owns the shift itself
(`the_sync_pairs_each_token_with_the_previous_positions_hidden`).

MTP limitations, both ledgered (TODO.md) rather than hidden: **a rewind resets the head**
— it keeps exactly one carry hidden, so `truncate` below what it holds drops it to zero
and that serve conversation stops speculating until a prefill from zero (the DFlash
drafter survives the same rewind, because each of its rows depends only on that
position's taps); and **a stored MTP image resumes only at the exact position it ends
at**, partial cover being refused by the kind-aware `drafter_planes_usable` predicate.
Both have the same root and the same fix.

Controller constants: `p_min` PER-CHECKPOINT via `Model::draft_p_min_default()` and depth
PER-KIND via `Model::draft_max_default()`, both in src/hub.rs; `pause_margin` stays a
shared 1.0. **Amended 2026-12-12:** depth and the pause margin are per checkpoint as
well, read from the checkpoint's drafter entry. `Model::draft_pause_margin_default()` is
0 on Qwen4-35B-A3B, where the controller measured slower than never pausing on GREEDY
runs, and 1.0 on every other checkpoint. That 0 is what an opt-in run gets. Under
sampling 1.0 bounds a losing run at about 4% and gives up 3.7 to 7.8 points on one that
pays, so 0 stays, an opt-in run being most likely greedy or non-thinking code; the flag and serve's `draft.pause_margin` are unset by default
and resolve at attach. Qwen4-35B-A3B's values are `p_min` 0.5 and depth 3. The
controller over-pauses on Qwen3.8-27B too and was not changed (TODO.md). Values and the
acceptance they buy are in
[docs/perf-state.md](docs/perf-state.md). `p_min` here is a FULL-VOCAB probability and deliberately NOT llama.cpp's top-10-renormalized one
(decisions.md), so any cross-check against llama.cpp must run both sides at `p_min` 0 or
it is comparing two different gates. The standing retune tool is `bun
scripts/retune-draft.ts` (two-stage, no cell reuse between stages, P9's qualification
criterion, print-only; `--depth-grid` crosses depth with p_min in stage 1) — if you
change `hub.rs`'s arms you must also update the script's `SHIPPED_P_MIN`,
`SHIPPED_DRAFT_MAX` and `SHIPPED_MARGINS` tables, or the next sweep grades against a
status quo that no longer
ships. `bun scripts/spec-equivalence.ts` covers all four drafting checkpoints; its GREEDY
mode is the gate, and since 2026-12-12 it runs an exact arm held to byte identity beside
the batch arm held to a 0.5-logit band (Verification workflow, above). Its sampled mode
is a diagnostic and diverges on the shipped 3.6 checkpoints too (near ties,
not a regression — see [docs/perf-state.md](docs/perf-state.md)).

**A drafter never costs a request** (2026-12-12). A sidecar nobody asked for that cannot
be fetched, a failed attach and a refused growth of the Qwen4 head's K/V are each one
line and plain decoding; only `--draft official` by name fails on a missing sidecar. A
drafted one-shot prefill asks admission for its whole transient plus the head's share,
once, before the warm-up; the plain one-shot loops ask for nothing, their only figure
being 96 bytes per chunk token per cache token, unmeasured on the sparse-tile route
(decisions.md "A drafter never costs a request", "A drafted one-shot prefill is admitted
for its whole transient, and the plain loops are not admitted").

## serve (INHERITED, partially adapted)

The serve/ tree runs as forked. Its zero-flag default is `Model::default_servable()`,
which since P4 (2026-08-30) is just `Model::default()` — Flash-Next serves like any
other checkpoint, snapshots/rewind/page-out/disk tier all carrying its QSA indexer rows
and PLE state (decisions.md "Qwen3.8-Flash-Next"), and no surface falls back to
anything. Benchmarked on Flash-Next 2026-08-30 (log.md): decode at parity with
`generate` (42-47 tok/s through 32k), a 32k conversation resumes its next turn in
~0.5 s, and an edited prompt re-prefills from zero because prefix reuse quantizes to
snapshots (decisions.md "Serving"). The tool-call parser IS adapted
(2026-07-28, `src/serve/engine.rs`): Qwen's `<function=...>` XML-ish call format, string
arguments passed through raw and non-string arguments parsed as JSON. Thinking
semantics ARE adapted as of 2026-08-19: open-`<think>` seeding, per-dialect
preserve_thinking (a request field on the native and OpenAI dialects, the checkpoint
template's default otherwise — the normalizers pass ALL replayed reasoning through in
native tools mode; the renderer's dialect rule alone decides what renders), the 3.8
reasoning_effort preamble (the OpenAI `reasoning_effort` field drives the think budget
AND the template level, off-scale levels nearest-mapped — a deliberate divergence from
llama.cpp, which passes them raw and lets the template raise; `chat_template_kwargs`
{enable_thinking, preserve_thinking, reasoning_effort} is STRICTLY validated with
400s, the one exception to accept-and-drop, and a request-level template effort — the
kwarg or the native field — on a 3.6 target is itself a 400; `[thinking] effort` /
`serve --reasoning-effort` set a server-wide default, inert-but-legal on 3.6, and
nearest-mapped onto the served checkpoint's levels with one startup log line when it is
not one of them, `serve::remapped_effort_line`; every surface resolves through
`ChatDialect::resolve_effort` since 2026-12-07, and on a Qwen4 target an explicit request
effort turns thinking on, `"off"` is accepted on the native route and in the kwargs, and
a batch naming a level the dialect lacks is refused before the load), and
mode-keyed sampling resolved per request after thinking is known (the fixed
DEFAULT_TEMPERATURE/TOP_K/TOP_P constants are gone; ServeSettings sampling keys are
Options, and a pinned value pins both modes). Still open on thinking: the Anthropic
dialect has no per-request effort knob (server-wide default applies; retired 2026-09-06
with a reopen condition), and `frequency_penalty`/`repetition_penalty`/`min_p` stay
accept-and-drop while `presence_penalty` is consumed on every dialect that has a field
for it (2026-09-06).

API model names are FULL names only (`Qwen3.6-27B`, `Qwen3.6-35B-A3B`, `Qwen3.8-27B`,
`Qwen3.8-Flash-Next`, since 2026-09-07 `Qwen3-4B` and `Qwen3-4B-Instruct-2507`, and
since 2026-12-07 `Qwen4-35B-A3B`, listed only while cached —
`Model::full_name`, matching `general.name` and the repo), plus
the served file's own id when that file is none of them. Flash-Next is listed and
selectable only while its shards are in the HF cache (`auto_fetch` false — an uncached
one is a 400 naming `xwen fetch`, not an in-request 111 GB download). The CLI's
`27b`/`35b`/`3.8-27b`/`flash-next` aliases are refused on the wire; an unknown `model`
is a 400 on every surface (both dialects, count_tokens and
the batch route), never a silent fall back to the default. `/v1/models` lists each id
exactly once and every listed id is selectable (2026-08-14).

A job names a `serve::types::Target` (checkpoint + "is this the served file"), not a bare
`Model`: on a custom-GGUF server the official checkpoint of the same architecture is a
DIFFERENT file, so an official name resolves the hub file while the file's own id
resolves the local one. Speculation is per checkpoint (`DraftMode::{Off,Official,
Custom}`), resolved at load, so a sidecar-less default checkpoint no longer disables
drafting for the others.

Three serve behaviours changed with Qwen4 drafting on 2026-12-12. A checkpoint that is
not auto-fetched and leaves the cache between the listing and the load is the usual 400
naming `xwen fetch`, a typed `UnselectableCheckpoint` out of `checkpoint_paths`, where
it was a 500. A server whose served checkpoint is Qwen4-35B-A3B prefetches the sidecar
at startup only when the official drafter was asked for, the checkpoint not drafting
unasked since 236807c; inside a request nothing is downloaded for
a checkpoint that is not auto-fetched, so an asked-for sidecar that is not cached is a
logged line naming `xwen fetch` and plain decoding. And a sidecar fetch that fails when nobody asked for a
drafter is a line and plain decoding at startup, where it used to stop the server. Host
admission prices drafter planes by the ATTACHED drafter's kind and rate, nothing for the
Qwen4 head, and a config that pins `draft.ctx` below a served checkpoint's default says
so in one startup line.

The two dense Qwen3-4B language models joined serve and batch on 2026-09-07, which is
what forced the vocabulary to become per target (`src/serve/vocab.rs`, the trap list in
the Qwen3-4B section above, decisions.md "The tokenizer and the grammar trie follow the
request's target"). They are listed and selectable only while cached, `auto_fetch` being
false the way it is for Flash-Next. The Z-Image encoder is never listed and is refused on
every surface. Their 400s: `enable_thinking` on Instruct-2507 (its template has no
reasoning mode), a request-level `reasoning_effort` on either (the 3.6 rule, unchanged,
`supports_reasoning_effort()` being true only for a dialect with effort levels, 3.8 and
Qwen4), and tools on either dialect (the call
format is JSON and the serve parser reads `<function=`). A server-wide thinking default
stays INERT rather than refusing every request, which is the same rule
`reasoning_effort` already followed: the dialect drops the resolved value in chat.rs, so
an operator default can be silently ignored while an explicit request is an error.

The images route joined the same evening (`src/serve/images.rs`, the Z-Image section
above). Two things it changed on the shared surface: `/health` gained
`image_model_loaded`, a second flag from a second engine, beside the `model_loaded` and
`model` pair that still describe the language engine alone; and `require_api_key` answers
403 rather than 401 on the three images paths (`images::is_images_path`), because the
ComfyUI client turns a 401 into a comfy.org login prompt before reading the body. The
routes are registered inside the OpenAI-dialect block and ABOVE the body-limit layer, like
every other body-taking route. As of 2026-09-21 the same routes serve a second pipeline,
Qwen-Image 2.1, one resident at a time, and `/health` names it in `image_model`; the
rules are in the Qwen-Image 2.1 section above.
