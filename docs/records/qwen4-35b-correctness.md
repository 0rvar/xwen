# Qwen4-35B-A3B correctness: the file, the vocabulary and the oracle

The record of the arc that took Qwen4-35B-A3B (`ggml-org/Qwen4-35B-A3B-GGUF`, Q8_0, arch
`qwen4exp`) from a model card to a checkpoint that loads, generates from `xwen generate`
and sits inside llama.cpp's own backend spread on per-position logits, 2026-12-07. Serve
and batch are covered by unit tests, not by a run. The oracle pin landed as 48bf327 and
the code as d0e4d77. Decisions are in [docs/decisions/qwen4.md](../decisions/qwen4.md),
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
  comparison in this arc is under 2048 tokens, where selection is dense and the indexer
  decides nothing.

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
normalizer.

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
and xwen's decode disagreeing more than its prefill on the same positions is unexplained.
Both are the follow-up's.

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
replayed reasoning turn carries that newline into the next prompt was not checked.

## The slow-path planes

By reading the predicates, not by profiling:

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

## Risks

- The indexer's selection above 2048 tokens is unverified against this oracle.
- The replay gate fails on `long-mixed` at Flash-Next's thresholds.
- Memory admission's prefill transient (`96 B x chunk x ctx`) is Flash-Next's
  calibration at 24 heads, so an estimate at 16 heads and probably conservative. The
  registry's KV and snapshot figures are exact by formula and tested.
- An unidentified `qwen4exp` GGUF, a Qwen4 finetune under another name for one, runs as
  Flash-Next with the 3.6 tokenizer and the 3.8 dialect, under the logged warning.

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
- **An unnamed `qwen4exp` file is assumed to be Flash-Next.** Reopen if someone runs a
  Qwen4 finetune by path; the `tokenizer.ggml.pre` key (`qwen4`) would tell them apart.

## Next

The follow-up already running settles four things: the indexer above 2048 tokens on the
3851-token ids, which decode kernel carries the extra disagreement, the replay
thresholds for this checkpoint, and the tight think close. Then the perf arc, Front of
TODO.md: a pinned bench for the first figures, a profile, and the levers it ranks, the
BF16 hyper-connection planes first by reading.
