# Qwen4-35B-A3B correctness: the file, the vocabulary and the oracle

The record of the arc that took Qwen4-35B-A3B (`ggml-org/Qwen4-35B-A3B-GGUF`, Q8_0, arch
`qwen4exp`) from a model card to a checkpoint that loads, generates from `xwen generate`
and sits inside llama.cpp's own backend spread on per-position logits, 2026-12-07. Serve
and batch are covered by unit tests, not by a run. The oracle pin landed as 48bf327 and
the code as d0e4d77, and the review round and the correctness follow-up as 0cd7a8b the
same day ("The follow-up" below; where it overtook an earlier section, that section says
so). Decisions are in [docs/decisions/qwen4.md](../decisions/qwen4.md),
the parity track in [docs/parity.md](../parity.md) "The Qwen4 track", and the
architecture and traps in AGENTS.md's Qwen4-35B-A3B section. This file holds the
research, the tables, the oracle diff, the slow-path list and what was not taken.

## What it is

[Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B): a 35B MoE with about 3B
active, Apache-2.0, released 2026-12-03. Qwen published BF16 safetensors (113.65 GB) and
an FP8 safetensors repo (60.17 GB) and no GGUF. llama.cpp support is
[#33626](https://github.com/ggml-org/llama.cpp/pull/33626), merged the same day as
74e7f446: it converts the model to the existing `qwen4exp` architecture and runs it
through Flash-Next's graph file, adding a layer-count case and a dense-FFN branch this
model does not use. The transformers type is `qwen4_moe`, a thin subclass of
`qwen4_exp`.

So it is Flash-Next scaled down:

| | Qwen4-35B-A3B | Flash-Next | Qwen3.6-35B-A3B |
| --- | --- | --- | --- |
| layers | 40, GDN x3 then QSA, x10 | 48 | 40, DeltaNet with full attention every 4th |
| hidden | 2048 | 2560 | 2048 |
| attention Q / KV heads, head dim | 16 / 2, 256 | 24 / 2, 256 | 16 / 2, 256 |
| indexer | 4 heads of 128, 2048 tokens in blocks of 4 | same | none |
| GDN K / V heads | 16 / 32 of 128, sigmoid z-gate | 16 / 48, sigmoid | 16 / 32, silu |
| MoE | 256 experts of 512, softmax top-8, gated shexp 512 | 512 of 640, top-10 | as Qwen4 |
| residual | hyper-connections, 4 streams, rank 256 | 4 streams, rank 320 | plain |
| n-gram table | `[160003584, 128]`, 16 heads of ~1e7 rows, layer 1 | `[320001536, 160]` | none |
| trained context | 1,048,576 | 262,144 | 262,144 |
| vocab | 248320, untied | same | same |

The file chosen is ggml-org's current Q8_0: three shards of 10,948,032, 42,619,392,576
and 6,373,625,248 bytes, 49.0 GB, the first holding metadata only. 882 tensors. It is
49 GB and not 35 because Q8_0 is 8.5 bits a weight and the n-gram table, 20.5B
parameters, rides along at IQ4_NL in 11.5 GB. xwen reports 34.9 GB of weights resident.

## How it was built

Two agents in parallel, one on the graph in the main tree and one on the tokenizer and
the chat dialect in a worktree, their work joined before the real-file comparison.

The graph needed one loader change. The file stores three tensor pairs merged, 140 of
its 882 tensors (30 x 2 DeltaNet planes and 40 x 2 hyper-connection planes):
`attn_qkv_gate` is qkv then gate, `ssm_beta_alpha` is beta then alpha, and
`hc_{attn,ffn}_down_inject` is down then inject. `split_merged_tensors` in `src/gguf.rs`
replaces each with two table entries over the same bytes, split points from the file's
metadata, and a tiny-model test holds the merged layout bitwise equal to the separate
one over a prefill and three decode steps. Nothing else was needed: the BF16
hyper-connection planes, the 128-wide n-gram rows, the Q8_0 experts and the 1-D `[8192]`
norms all went through existing paths.

The registry entry is `Model::Qwen4_35BA3B`: three shards, no drafter, not auto-fetched,
servable, trained context 1,048,576, the 3.8 sampling rule, `VocabFamily::Qwen4` and
`ChatDialect::Qwen4`, aliases `qwen4-35b` and `qwen4-35b-a3b`. `identify` separates the
two `qwen4exp` checkpoints by `general.name`, and the tokenizer is chosen by the
identified checkpoint's vocab family through `LagunaTokenizer::embedded_for`, not by
arch.

## The research against the real file

Nothing the research claimed was contradicted. A test on the opened shards
(`the_real_qwen4_file_is_laid_out_as_the_loaders_expect`) asserts the tensor count, the
merged count, every dimension in the table above, the indexer and n-gram parameters,
`general.name` and every plane's dtype. Two clarifications: `ple_conv1d` is `[8192, 4]`
in candle order, and the hyper-connection and n-gram norm gammas are stored 1-D
`[8192]`, which the new llama.cpp reshapes at load.

Plane dtypes, from the tensor table:

- Q8_0: routed experts `ffn_{gate,up,down}_exps`, shared experts, `attn_q/k/v/output`,
  `attn_qkv_gate`, `ssm_out`, `token_embd`, `output`, `ple_key`, `ple_value`,
  `hc_attn_up` and `hc_attn_down_inject`.
- BF16: `hc_ffn_up`, `hc_ffn_down_inject`, `output_hc_down/up`, `ssm_beta_alpha`,
  `ple_conv1d`, `indexer.q_proj` and `indexer.k_proj`.
- F32: every norm, `ffn_gate_inp`, `ffn_gate_inp_shexp`, `ssm_conv1d`, `ssm_a`,
  `ssm_dt.bias`.
- IQ4_NL: `per_layer_token_embd`.

The upstream README says the hyper-connections are BF16. The converter's `attn_=q8_0`
rule matched `hc_attn_*` before its `hc_=bf16` rule did, so the attention-side pair is
Q8_0 and only the FFN-side and tail planes are BF16.

## The oracle moved between the pins

`reference/llama.cpp` is at 6fe7498 and `reference/llama.cpp-qwen4` at aace1f5. The diff
of `qwen4exp.cpp` between them, beyond the loader changes for this file:

- Same math in a different arrangement: the hyper-connection mix (the 1/hc scale and the
  inject scale moved), and qkv with gate and beta with alpha each done as one matmul
  over the merged plane and then viewed.
- A different form: the GDN q/k L2 norm is now `x * rsqrt(sum(x^2) + eps)`, the HF form,
  where the old pin and xwen use the clamp form `x / max(|x|, eps)`. Upstream changed
  it for `qwen35` and `qwen35moe` too. The two differ only for near-zero vectors and the
  logits below do not see it. xwen was not changed (decisions/model-math.md).
- Restructured, and unverified here: the QSA indexer is now a shared k-pool input.
  Cache rows hold the raw key and the pooled key, blocks of `compress_ratio` in sequence
  order, the top `top_k / ratio` blocks plus an always-kept incomplete tail, head scores
  scaled by 1/sqrt(head_dim). It reads like the HF semantics xwen follows, but every
  comparison at d0e4d77 was under 2048 tokens, where selection is dense and the indexer
  decides nothing. The follow-up compared 3851 tokens and it agrees.

## Tokenizer and template

The tokenizer file was diffed against the embedded 3.6 one and the diff is held by a
test. `ignore_merges` is on, which changes ids on 25 ASCII vocabulary entries the merge
table does not build. There is no NFC normalizer. Seven tokens are added at
248070-248076. The `special` flag is set on six markers, the think pair and both tool
pairs, where the research expected two. The vocabulary of 248,044 entries, the 247,587
merges, the pre-tokenizer, decoder and post-processor are equal, and so are the
structural ids, so the by-id `<think>` handling is unchanged.

`scripts/qwen4-fixtures.ts` takes ids from `llama-tokenize` at the Qwen4 pin for 25
prompts, the longest 3851 tokens, and the embedded tokenizer reproduces every list:
ASCII, CJK, a decomposed accent (17 tokens against 12 composed), `ignore_merges` words,
literal `<think>`, every marker. llama.cpp refuses a split shard without its siblings,
so the script copies the 11 MB metadata shard with its `split.*` keys renamed.

The template oracle is a small C++ harness over llama.cpp's `common/jinja`
(`scripts/llama-jinja-render.cpp`), because llama-server cannot load a vocab-only file.
`scripts/verify_chat_template_qwen4.ts` renders 34 conversations through it, three of
which must raise, and xwen agrees on all 34 through `chat` and through the OpenAI
normalizer. The follow-up took the fixture to 42 conversations, five of which raise.

Not implemented from the template: multimodal content parts, the template's tool-call
argument normalization beyond what `ToolCall` carries, and tool-result reordering by
call id outside the OpenAI normalizer, which is the only surface that reorders.

## Parity

Same token ids on both sides everywhere. The fixture ids are
`tests/fixtures/parity-prompts.json` (`code-short` 58, `text-mixed` 82, `long-mixed`
612), which the 3.6 tokenizer made: valid ids for this model, though not what its own
tokenizer gives that text on a minority of words. The chat ids come from the oracle's
own template and tokenizer. The oracle is aace1f5 on Metal (`-ngl 999`) unless marked
CPU, and xwen ran `--moe-impl fused` unless marked.

Per-position logits, `logits-dump --all-positions` against `llama-logits-all`. A
mismatch is hard when the oracle's margin over xwen's pick is above 1.0 logit:

| ids | positions | pair | argmax agree | hard | mean KL | max KL |
| --- | --- | --- | --- | --- | --- | --- |
| code-short | 58 | oracle vs xwen | 58 | 0 | 3.2e-4 | 0.008 |
| text-mixed | 82 | oracle vs xwen | 81 | 0 | 6.2e-3 | 0.11 |
| long-mixed | 612 | oracle vs xwen | 589 | 0 | 0.0106 | 0.22 |
| long-mixed | 612 | oracle vs xwen `--moe-impl reference` | 589 | 0 | 0.0108 | 0.12 |
| long-mixed | 612 | oracle Metal vs oracle CPU | 574 | 2 | 0.0207 | 0.24 |
| long-mixed + 64 replay tokens | 676 | oracle vs xwen | 647 | 1 | 0.0119 | 0.39 |
| long-mixed + 64 replay tokens | 676 | oracle Metal vs oracle CPU | 626 | 4 | 0.0234 | 0.90 |
| chat prompt + 400 oracle tokens | 436 | oracle vs xwen | 430 | 0 | 1.9e-3 | 0.07 |
| chat prompt + 400 oracle tokens | 436 | oracle Metal vs oracle CPU | 424 | 0 | 8.1e-3 | 0.91 |

xwen sits at about half the distance from llama.cpp Metal that llama.cpp's own CPU
backend does, on every measure, and no logit is non-finite. The reference and fused
expert arms are equally far, so the residual is not the fused kernels. The `code-short`
row was rerun by a second hand after the arc and read the same.

Forced replay, `bun scripts/flashnext-replay.ts --model qwen4-35b`, 64 steps, band 1.0,
cap 8, no control arm:

| fixture | agree | excused | hard | result |
| --- | --- | --- | --- | --- |
| code-short | 63/64 | 1 | 0 | pass |
| text-mixed | 62/64 | 2 | 0 | pass |
| long-mixed | 53/64 | 10 | 1 | fail |

The hard step is step 38, position 649 in the table above, with an oracle margin of
1.48. xwen's own prefill picks xwen's token there and so does llama.cpp's CPU backend.
Over those 64 positions the mismatches against oracle Metal are 11 for xwen decode, 6
for xwen prefill and 12 for oracle CPU. So the continuation is dense with near ties for
this model and the graph is not wrong, but the gate as Flash-Next has it does not pass,
and xwen's decode disagreeing more than its prefill on the same positions was unexplained
at d0e4d77. The follow-up settled both: the gap was sampling noise and the gate has its
own rule.

End to end through the real tokenizer and template, greedy: both engines render
`<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\n…
<|im_end|>\n<|im_start|>assistant\n<think>` and the prompt lengths match at 34 and 36
tokens. "What is the capital of Sweden? Answer in one sentence." gives identical output,
41 tokens through the stop. A Fibonacci prompt forks at about token 19 on a near tie;
the chat row above covers the oracle's 400 tokens with no hard mismatch.

## The thinking shape

The model closes tight, `…sentence.</think>The capital…`, with no newline before or
after `</think>`, on both engines. The think budget's forced close writes
`…directly now.\n</think>`, its transition text ending in a newline, which is the 3.6
and 3.8 shape. Run with `--max-think 40` the wrap-up and the transition were injected,
the block closed and the answer was correct, so it works and is off-shape. Fixing it
means passing the dialect into `ThinkStatics`, which sees only the tokenizer, and
re-pinning `PINNED_RESERVE`, which was counted on the 3.6 vocabulary. Whether a
replayed reasoning turn carries that newline into the next prompt was not checked. All
three were done in the follow-up.

## The slow-path planes

By reading the predicates, not by profiling. The follow-up found the first bullet is
worse than it reads: the fused decode gate does not run on this checkpoint at all, for
the Q8_0 pair either ("The fused gate never runs", below).

- `hc_ffn_down` `[256, 8192]` and `hc_ffn_up` `[8192, 256]`, BF16, 4.0 MiB each, on all
  40 layers, plus `output_hc_down/up`. The fused decode gate and the prefill dense gemm
  take Q8_0 and the Q4, Q5 and Q6 K quants, so every FFN-side hyper-connection read and
  the tail mixer run the split path on candle's `QMatMul`. The attention-side pair is
  Q8_0 and stays fused. That is 41 of 81 hc reads per token.
- `hc_ffn_inject` BF16 and `hc_attn_inject` Q8_0, `[4, 8192]`, dequantized to dense f32
  at load as on Flash-Next. Small.
- `ssm_beta` and `ssm_alpha`, `[32, 2048]` BF16 on 30 layers, dense f32 at load.
- `indexer.q_proj` `[512, 2048]`, `indexer.k_proj` `[128, 2048]` and `ple_conv1d`, BF16:
  which kernel they take was not checked.
- Routed experts, `[256, 512, 2048]` Q8_0, 272 MiB a plane and 31.9 GiB in all: on the
  Q8_0 `mv_id` and `mm_id` kernels, which existed and had never run a real checkpoint.
  The opt-in dual gate and up gather and `_t_hp` are Q4_K only.
- `token_embd` and `output`, `[248320, 2048]` Q8_0, 515 MiB each. The head was Q6_K on
  every earlier file.

## Timing observations, which are not figures

`pmset -g` read ` lowpowermode         2` throughout, on an unpinned binary.

- Decode printed 77.2 tok/s on a 41-token and a 400-token reply.
- Prefill of 34 tokens took 0.12 s and of 36 tokens 0.11 s.
- `/usr/bin/time -l` peak memory footprint was 10.6 GB for `logits-dump` at 58 to 82
  tokens and 11.7 GB for `xwen generate`; maximum RSS was 55 GB, which is the mapped
  weights. `footprint <pid>` was not run on a live process.
- A cold first load ran 23.6 s wall for a whole `logits-dump` run, a warm one 5.9 s.

## The follow-up

Commit 0cd7a8b, the same day. Five reviewers read d0e4d77 (two line-level, one semantic,
Codex and Gemini), a second agent fixed what they found outside the loader's files, and
the loader ran the correctness follow-ups. `pmset -g` read ` lowpowermode         2`
throughout.

### The indexer above 2048 tokens

`logits-dump --all-positions` against `llama-logits-all` on `bench-prefill-4k`, 3851 ids
from `tests/fixtures/qwen4-prompts.json`, the full vocabulary at every position. Near-tie
is a mismatch under a 1.0 logit oracle margin, hard one above it.

| pair | range | positions | argmax agree | near-tie | hard | mean KL | max KL |
| --- | --- | --- | --- | --- | --- | --- | --- |
| oracle vs xwen, chunk 2048 | 0..2048 | 2048 | 1980 | 68 | 0 | 0.00603 | 0.305 |
| oracle vs xwen, chunk 2048 | 2048..3851 | 1803 | 1743 | 59 | 1 | 0.00702 | 0.488 |
| oracle vs xwen, `XWEN_PREFILL_CHUNK=512` | 2048..3851 | 1803 | 1743 | 59 | 1 | 0.00702 | 0.488 |
| oracle vs xwen, `XWEN_PREFILL_CHUNK=256` | 2048..3851 | 1803 | 1743 | 59 | 1 | 0.00703 | 0.488 |
| oracle vs xwen, `XWEN_QSA_SPARSE_MIN_KV=2048` | 2048..3851 | 1803 | 1745 | 56 | 2 | 0.00687 | 0.437 |
| oracle Metal vs oracle CPU | 0..2048 | 2048 | 1952 | 96 | 0 | 0.01552 | 0.951 |
| oracle Metal vs oracle CPU | 2048..3851 | 1803 | 1713 | 87 | 3 | 0.01611 | 1.402 |

In finer ranges the mean KL of oracle against xwen reads 0.0084 at 2048..2176, 0.0081 at
2176..2560, 0.0076 at 2560..3072 and 0.0059 at 3072..3851, against 0.0085 at 1024..2048.
Parity above the budget is what it is below it and half the oracle's own backend
distance, so nothing in the indexer was changed for either checkpoint.

The control arms, xwen against xwen. `XWEN_QSA_SPARSE_MIN_KV=2048`, which forces the
sparse-tile route, is identical below 2048 and different above (1769 of 1803 argmax, mean
KL 0.0034) and as close to the oracle as the default route, so it is different code that
agrees. `XWEN_QSA_CLASSIC=1`, `XWEN_QSA_HOST_MASK=1` and `XWEN_PREFILL_CHUNK=512` are
bit-identical to the default at every position, above 2048 included, and prove nothing as
A/Bs. Chunk 256 differs slightly above 2048 (max KL 0.01) and not below. There is no
wrong-selection bracket: no switch changes which blocks are kept.

Two smaller checks. The n-gram table's `head_offsets` are asserted to be prefix sums on
the real file. A 189-id prompt carrying the audio specials 248070-248076 reads 182 of 189
argmax against the oracle with one hard position (58, margin 1.32) and mean KL 0.0185,
where the oracle's CPU against Metal reads 176 with six hard, position 58 among them, and
0.087.

### Decode against prefill was sampling noise

1500 steps, tokens 32..1532 of the same fixture decoded one at a time and compared with
the oracle's row. Margin delta is the change in the oracle's top-1 minus top-2 margin.

| against oracle Metal, 1500 positions | off argmax | hard | mean margin delta | max |
| --- | --- | --- | --- | --- |
| xwen decode, default | 52 | 0 | 0.169 | 1.92 |
| xwen prefill, same positions | 51 | 0 | 0.158 | 1.92 |
| oracle CPU | 66 | 0 | 0.269 | 4.72 |
| xwen decode `XWEN_ATTN_F32=1` | 48 | 0 | 0.165 | 1.87 |
| xwen decode `XWEN_ATTN_DEQUANT=1` | 49 | 0 | 0.158 | 1.85 |
| xwen decode `XWEN_DELTA_CLASSIC=1` | 50 | 0 | 0.168 | 2.12 |
| xwen decode `XWEN_MV_CLASSIC=1` | 51 | 1 | 0.170 | 1.92 |
| xwen decode `XWEN_HC_CLASSIC=1` | 55 | 0 | 0.159 | 2.22 |

Decode equals prefill, every arm is within 48 to 55, and all are inside the oracle's CPU
distance. On the 64-step `long-mixed` replay the same arms range from 6 to 12
mismatches, and two xwen arms differ from each other by up to 2.3 logits on a top-5
token. The checkpoint amplifies rounding through near-tie top-8 router flips, as Flint
does, and a 64-step count swings by about 3 on rounding alone. No kernel was changed.

### The fused gate never runs

`XWEN_HC_GATE_CLASSIC=1` is bit-identical to the default. `hc_gate_fused_supported`
needs the carrier to be a whole number of 160-block passes (`HC_GATE_THREADS`), fitted
to Flash-Next's 320 blocks, and this model's carrier is 4 x 2048 / 32 = 256 blocks. So
all 81 hyper-connection reads per token take the seven-dispatch split path, the Q8_0
attention-side pair included, and the dump's provenance still says `"hc_gate":"fused"`.
It is perf and not correctness; the fix is a thread partition that tiles 256 blocks, and
the BF16 FFN-side planes need a dtype arm on top. `XWEN_MV_EXT_CLASSIC=1` is
bit-identical too, one-token decode never reaching it.

### The replay gate

llama.cpp's CPU backend run as the candidate, teacher-forced along the Metal trajectory
and graded by the near-tie rule alone, beside xwen, as off / near-tie / hard:

| fixture | steps | CPU | xwen |
| --- | --- | --- | --- |
| code-short | 64 | 0 / 0 / 0 | 1 / 1 / 0 |
| text-mixed | 64 | 2 / 2 / 0 | 2 / 2 / 0 |
| long-mixed | 64 | 8 / 8 / 0 | 11 / 10 / 1 |
| code-short | 256 | 0 / 0 / 0 | 2 / 2 / 0 |
| text-mixed | 256 | 6 / 6 / 0 | 5 / 5 / 0 |
| long-mixed | 256 | 17 / 16 / 1 | 19 / 18 / 1 |
| total at 256 | 768 | 23 / 22 / 1 | 26 / 25 / 1 |

The CPU backend's hard step is 125 (margin 1.19). xwen's is 38 (margin 1.48), where the
CPU backend holds the oracle's token by only 0.49. Taken literally, "xwen at most the CPU
backend" holds on hard steps and fails on near ties by 3 of 768, and on the 1500-step
sample above the order is the other way, 52 against 66. The rule that shipped and the
argument for it are in decisions/qwen4.md "The Qwen4 replay gate grades xwen against
llama.cpp's CPU backend"; the runbook is docs/parity.md "The Qwen4 track". The documented
check passed: 254/256, 251/256 and 237/256 with 19 excused and none hard, 26 against 23,
allowance 14. Flash-Next's own gate against its own pin was rerun with the reworked
script and its control arm and reads the counts it had.

The script also keys its caches on the model path, reads `--name=value` like
`--name value` (it used to pass the flag check and silently grade Flash-Next), and no
longer crashes on `--rebuild-oracle`.

### What the review changed

- A file's vocabulary family comes from `tokenizer.ggml.pre`, and `Generator::load`
  identifies once. Before, an unnamed Qwen4 conversion ran as Flash-Next and a batch
  selection got the Qwen4 dialect on the 3.6 tokenizer.
- Usable context is capped at 262,144. Codex's claim about the sparse-tile bitmap was
  confirmed by reading: `ceil(n_kv / 4) > 65536` exactly when `n_kv >= 262,145`, so a
  multi-token chunk ending there fails with "blocks exceed the bitmap's 65536".
- One effort resolver, with an explicit effort turning thinking on for Qwen4.
- On the OpenAI route for Qwen4: tool results in the template's order across an
  intervening user or system message, the `reasoning` key, text parts concatenated
  (`pass` and `word` render `password`), a 400 on audio, video and unknown parts and
  on a tool that is not an object, and floats printed in full. A bare tool schema now
  types the reply on every dialect.
- The forced think close is tight on Qwen4. With `--max-think 40` the real model reads
  `…directly now.</think>` and answers correctly.
- The merged-tensor split checks its row arithmetic, refuses an empty half and an
  unaligned second half, and looks in the raw-dtype table for a file storing both forms.
  A merged file whose first half is not a multiple of 32 bytes is refused where it used
  to load; the real file's halves are all aligned.
- The grammar-trie tests assert the Qwen4 factory by identity and not the 3.6 one, both
  being 248320 wide.

After it: `cargo test --release` lib 1640 passed, 0 failed, 42 ignored, and
`bun scripts/verify_chat_template_qwen4.ts` 42 of 42.

## Risks

- The indexer's selection is graded on one fixture of 3851 tokens, and there is no
  wrong-selection bracket. Nothing longer is compared.
- The replay gate's allowance is two standard errors and not a derivation; the plain
  counts are printed beside it.
- The dump's provenance says `"hc_gate":"fused"` on a checkpoint where the fused gate
  never runs.
- Memory admission's prefill transient (`96 B x chunk x ctx`) is Flash-Next's
  calibration at 24 heads, so an estimate at 16 heads and probably conservative. The
  registry's KV and snapshot figures are exact by formula and tested.
- A `qwen4exp` GGUF that names nothing and carries no `tokenizer.ggml.pre` still runs as
  Flash-Next, under the logged warning.
- The merged split's raw-dtype collision check has no test; the test writer cannot emit
  a raw-dtype tensor.

## Not taken now

- **Upstream's segment-wise ids for literal special-token text.** Kept xwen's policy;
  the sketch and the reopen condition are in decisions/qwen4.md "Literal special-token
  text in client content keeps xwen's policy".
- **One matmul per merged plane.** llama.cpp computes qkv with gate, beta with alpha and
  down with inject as one matmul each. The split keeps two launches a pair. Unpriced.
  Reopen in the perf arc, where the dispatch count per token is what ranks it.
- **A Q8_0 dual gate and up gather, and a Q8_0 `_t_hp` variant.** The Q4_K-only opt-in
  paths have no Q8_0 twin. Unpriced. Reopen once the perf arc's profile says what the
  expert kernels cost on this file.
- **Multimodal content parts and tool-result reordering off the OpenAI route.** Reopen
  when a client sends either.
- **The `special: true` flag on the think and tool markers.** xwen matches by text and
  ignores the flag on every vocabulary. Reopen if a consumer starts reading it.
- **A context above 262,144 tokens.** The model trains to 1,048,576 and is capped at a
  quarter of it. Lifting the cap needs the sparse-tile bitmap to hold more than 65,536
  blocks and one oracle comparison above 262,144, plus a memory fit at that length.
  Reopen when a user needs a longer prompt on this checkpoint.
- **`reasoning` as a list of parts on the OpenAI route.** The template accepts a list
  there and only a string is read. Reopen when a client sends one.
- **Flint's tool-call floats.** Flint's pin has the same Python-`repr` float printing, so
  its tool rendering on the CLI probably truncates floats to six digits. Not verified
  with a render and not changed. Reopen with Flint's tool-call parser, which is the
  first tools work Flint gets.
- **llama.cpp's ids for literal special-token text.** `<think>.` ends `[29, 13]` here
  and in the merged token 13867 in llama.cpp. Same policy question as the first bullet
  and the same reopen condition.
- **A wrong-selection bracket for the indexer.** It needs a switch that changes which
  blocks are kept. Reopen if an indexer change is made, which is when the bracket would
  say something the oracle comparison does not.
- **Serve refusing to start on a `--context-length` above the cap.** It clamps with a
  warning. Reopen if the warning is missed in practice.
- **Other scripts' `--name=value` handling.** Only the replay script was fixed. Reopen
  when one of them is next touched.

## Next

The perf arc, Front of TODO.md: a pinned bench for the first figures, a profile, and the
levers it ranks. The first by reading is the hyper-connection gate, which runs split on
all 81 reads per token here.
