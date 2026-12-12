# Parity verification

Proves the engine computes what upstream llama.cpp computes for the identical GGUF.
This file is the single authoritative location for tiers, tap names, floors, and
runbook commands — other docs point here and do not restate the numbers.

## The oracle

Upstream `ggml-org/llama.cpp` master, NOT a vendored fork: Qwen 3.6 support is
in-tree (`src/models/qwen35.cpp`, `qwen35moe.cpp`, `delta-net-base.cpp`). The
checkout lives at `reference/llama.cpp` as a git SUBMODULE (shallow; see
.gitmodules) — the gitlink makes the oracle sha reviewable in the diff, and moving
the pin shows up as a staged change the owner must approve. Only
`reference/llama.cpp/build` is gitignored.

**Pinned commit: `6fe74980162af0ed5e559870d5deccafaa034e7c`** (2026-08-28,
"model: qwen4exp: reduce number of graph splits (#27880)") — bumped 2026-08-29
to get qwen4exp support into the one oracle. Previous pin
`e9fa0781f1c25fc4fe8c86be1edc6970661ad6f0` (2026-07-28, "model: Add
Laguna-S-2.1 LLM_TYPE (#26233)"), cloned and built 2026-07-28, where every floor
below was calibrated.

Re-confirmation at the new pin, 2026-08-29 — **the floors hold for all three
checkpoints; nothing was re-measured or moved.**

- **Qwen3.6-35B-A3B: ALL PASS**, six graded checks. strict cos 1.000000, top5
  5/5; mm cos 0.999631; decode 63/64, 63/64, 62/64 agreeing with 1/1/2 excused
  and 0 mismatch; ppl Δnll 0.000791.
- **Qwen3.6-27B: ALL PASS.** strict cos 1.000000; mm cos 1.000000; decode 64/64
  three times, 0 excused; ppl Δnll 0.000243.
- **Qwen3.8-27B: ALL PASS**, five graded checks — re-run via `--model <hub file>`
  with `--tiers strict,mm,decode`. strict cos 1.000000, top5 5/5; mm cos
  1.000000, top5 5/5; decode 64/64 agreeing on code-short, text-mixed and
  long-mixed, 0 excused, 0 mismatch. **The ppl tier was SKIPPED, not failed**:
  `tests/fixtures/reference-ppl-Qwen3.8-27B-Q4_K_M.json` does not exist and never
  has — the 3.8 checkpoint was never given one, and the first run bailed with
  "ppl reference fixture missing". A known gap, not a regression (TODO.md); the
  fix is `--regen-ppl-ref` against the 3.8 file, then a ppl grade.

All three **re-passed again at xwen 643a411**, after the prefill-mask layout change
(one f16 plane broadcast across heads, on every checkpoint) and the rest of that fix
round — 35B-A3B and 27B six graded checks each, 3.8-27B five with the same ppl skip.

**Re-passed again at xwen fd46c7a** (2026-08-29), after the P3 Metal source changes —
the Q5_1 arm in the vendored `mm_id` and the four fused hyper-connection kernels:
**35B-A3B ALL PASS**, six graded checks (mm cos 0.999631, ppl Δnll 0.000791), and
**Qwen3.6-27B ALL PASS**, five graded. Nothing was re-measured or moved. The two
commits after it — 2c8d3b3 (the hc norm's split launch) and ac40526 (PLE row prefetch)
— were NOT re-gated, deliberately: the split path is reachable only from the qwen4exp
carrier and is bit-identical to the kernel it replaces even there, and the prefetch is
non-numeric (it faults pages early and changes no value). Neither touches a shipped
checkpoint's math.

**Re-passed again at xwen 0261e17** (2026-08-30), after the fused beta|alpha projection
(`kernel_delta_ba_fused`, which runs on the fused DeltaNet path at seq ≤ 32 and therefore
on every decode step of every checkpoint here): **35B-A3B ALL PASS**, six graded checks,
summaries byte-identical to the fd46c7a run; **Qwen3.6-27B ALL PASS**, five graded;
**Qwen3.8-27B ALL PASS**, five graded, with the same known ppl skip. All three re-gated
deliberately this time rather than argued past — unlike 2c8d3b3 and ac40526 above, this
kernel is bounded (2e-6) rather than bit-identical and it is on the decode path of every
shipped checkpoint, which is exactly the case the decode and ppl tiers exist for. The
intervening commit f89972f (`kernel_delta_scan_decode`) needs no gate of its own: it is
opt-in behind `XWEN_DELTA_DECODE_KERNEL` and unreachable in a gate run, which strips the
flag from the run env. The review polish that followed the fold (ab5b322 — a device
threadgroup-capability check inside the predicate, a tail geometry brought under test,
comment corrections) changes no arithmetic on any path, so the 0261e17 grade stands for
it.

**Re-passed again at the mm_id work-list grid + NR1 64 change** (2026-08-30, uncommitted
at the time of the run, on top of f949b1d; log.md "mm_id tiles"),
which rewrote `kernel_mul_mm_id_map0` (it now also emits the pass-2 work list, in a
threadgroup padded to whole simdgroups) and templated the `_t` kernel on its token-tile
width: **35B-A3B ALL PASS**, six graded checks, run twice (before and after the review
fix batch that touched map0), verbatim both times:
`PASS strict (classic mv fallback) code-short cos=1.000000 top5=5/5` ·
`PASS mm code-short cos=0.999631 top5=5/5` ·
`PASS decode code-short 63/64 agree, 1 excused, 0 mismatch` ·
`PASS decode text-mixed 63/64 agree, 1 excused, 0 mismatch` ·
`PASS decode long-mixed 62/64 agree, 2 excused, 0 mismatch` ·
`PASS ppl corpus Δnll=0.000791` · `ALL PASS (6 graded)`. Digit-identical to the
0261e17 run, as the bitwise test predicts (the grid and the width decide which
threadgroup owns a tile, not what it computes). Only the ppl tier ran the 64-wide kernel
(see the switch table above).

**Re-passed at the FFN-glue levers, 2026-08-30** (unstaged on cfc0f4f; log.md "FFN
glue" — the rescale-chain L2 fold plus the shexp/hc dense-gemm routes): **35B-A3B ALL
PASS**, six graded checks — and the first re-pass where graded numbers MOVED, because
two of the levers run on the mm/ppl candidates: mm cos 0.999631 → **0.999618**, ppl
Δnll 0.000791 → **0.001179**, both within the frozen floors, nothing loosened.
`PASS strict (classic mv fallback) code-short cos=1.000000 top5=5/5` ·
`PASS mm code-short cos=0.999618 top5=5/5` ·
`PASS decode code-short 63/64 agree, 1 excused, 0 mismatch` ·
`PASS decode text-mixed 62/64 agree, 2 excused, 0 mismatch` ·
`PASS decode long-mixed 61/64 agree, 3 excused, 0 mismatch` ·
`PASS ppl corpus Δnll=0.001179` · `ALL PASS (6 graded)`. strict stays bit-exact
because all three levers are structurally off it: the strict candidate runs
`XWEN_NO_MM_ID=1` (no rescale branch exists on mv_id) and both strict sides pin
`XWEN_DENSE_MM_CLASSIC=1` (which `QLinear::forward_gemm` honours). The movers are
the L2 fold and the shexp gemm — the 35B has no hyper-connections.

```bash
just init                               # git submodule update --init --recursive
bash scripts/build-llamacpp.sh          # cmake from an ephemeral nix shell, system CLT SDK
```

Moving the pin is a deliberate act, not a `git pull`: a different oracle build can
move the achieved cosines, so re-record the sha here and re-run the calibration in
"Floors" below. `scripts/build-llamacpp.sh` documents the fetch/checkout pair.

Binaries the harness uses, all in `reference/llama.cpp/build/bin`:
`llama-eval-callback` (Track A), `llama-tokenize` (fixture ids + cross-check),
`llama-server` (raw greedy oracle), `llama-cli` (chat-wrapped continuation only —
see "Raw greedy oracle").

## Two tracks

**Track A — first-divergence bisection (`scripts/parity.ts` vs
`llama-eval-callback`).** eval-callback runs the real graph and prints, for every
node, a full-tensor `sum` plus first-3/last-3 sampled values. That is enough to walk
the graph in execution order and find the *first* node where our intermediate math
drifts. It is not enough for a real full-vector cosine on the logits.

**Track B — full-logit gate (`tests/parity.rs`, dump vs dump).** Two `logits-dump`
JSON files in the same schema compared on the full last-position logit vector:
cosine, top-1, top-5, plus scale and finiteness guards.

Neither track needs the other: run Track A to *locate* a bug, Track B to *gate* a
release.

## The dump format (`logits-dump`)

`src/bin/logits-dump.rs` feeds raw token ids through one forward pass and writes
JSON. Unchanged from the Laguna original except for what the model itself supplies
(vocab 248320, the Qwen tap set, `attn_decode: "q8"` on both official files).

```jsonc
{
  "model": "…/Qwen3.6-35B-A3B-Q4_K_M.gguf",
  "prompt": "def fibonacci(n):",     // provenance only; may be null. The tool never tokenizes.
  "moe_impl": "reference",           // reference (oracle) or fused
  "provenance": { … },               // how the dump was produced — see "Provenance"
  "tokens": [727, 73111, …],         // input token ids (u32); NO BOS, ever
  "n_tokens": 58,
  "vocab": 248320,
  "logits": [ …vocab f32… ],         // FULL last-position logits
  "top1": 248044,
  "top5": [[248044, 21.02], …],      // (token_id, logit), descending
  "taps": [
    {
      "name": "attn_norm-0",         // OUR tap name — see the mapping table below
      "shape": [58, 2048],           // candle dims, outer..inner (last dim = feature)
      "sum": -112.58,                // whole-tensor sum — comparable to eval-callback `sum`
      "mean": …, "std": …, "l2": …,
      "first8": [ … ],               // first 8 of the last-position row
      "last_row": [ …feature f32… ] | null   // full last-position row; null above 16384 elems
    }
  ]
}
```

Why "last-position row": eval-callback truncates every tensor to first-3/last-3
along each dim, and its last printed row is the last token. So the last-position
feature vector is the one row comparable in detail on both sides.

Vocab note: 248320 is the PADDED logits width; real tokens end at 248076. The
padding rows are part of the compared vector on both sides (llama.cpp computes them
too), so no masking is applied anywhere in the gate.

## Tap names

Our taps are the engine's own names; llama.cpp names its graph nodes with
`cb(tensor, name, il)` and eval-callback prints `"{name}-{il}"` for `il >= 0`, bare
`"{name}"` for `il == -1` (`src/llama-context.cpp:2469-2475`). `scripts/parity.ts`
translates between them (`refTapNames`); nothing in the engine is renamed.

| our tap | llama.cpp node | layers | what it is |
|---|---|---|---|
| `attn_norm-{il}` | `attn_norm-{il}` | all | pre-mixer RMSNorm output |
| `attn_o_proj-{il}` | `attn_output-{il}` | full-attn only (`(il+1) % 4 == 0`) | attention out after the sigmoid gate and `wo` |
| `attn_o_proj-{il}` | `linear_attn_out-{il}` | DeltaNet only | DeltaNet out after the gated norm and `ssm_out` |
| `ffn_inp-{il}` | `attn_residual-{il}` | all | `x + mixer(...)`, the residual feeding the FFN block |
| `ffn_norm-{il}` | `attn_post_norm-{il}` | all | the PRE-MLP norm (there is no `ffn_norm` tensor) |
| `ffn_out-{il}` | `ffn_out-{il}` | all | dense SwiGLU (27B) or `moe_out + gated shexp` (35B) |
| `l_out-{il}` | `l_out-{il}` | all | layer output (post-FFN residual) |
| `result_norm` | `result_norm` | — | final RMSNorm output at the last position |
| `result_output` | `result_output` | — | final logits |

**`attn_o_proj` must be resolved by layer kind, not by name presence.**
`attn_output-{il}` exists on a DeltaNet layer too, where it names the *pre-gate
DeltaNet core output* (`delta-net-base.cpp:552`) — a different tensor of a different
shape. Matching it there reports a bogus first divergence (measured: `sumRelErr`
0.95 on `attn_output-0`).

**`h_nextn` is deliberately NOT mapped.** Ours is the pre-final-norm residual
stream (the DFlash capture point); llama.cpp's `h_nextn` is the POST-final-norm
hidden state (`qwen35.cpp:211` cbs the norm's `MUL`). The post-norm value is
compared as `result_norm` instead.

Nodes llama.cpp emits that we have no tap for (so `parity.ts` skips them): the
attention internals `Qcur_full` / `Qcur_normed` / `Kcur_normed` / `gate_reshaped` /
`attn_pregate` / `gate_sigmoid` / `attn_gated`; the DeltaNet internals
`linear_attn_qkv_mixed`, `z`, `beta`/`beta_sigmoid`, `alpha`/`a_softplus`/`gate`,
`conv_states*`, `conv_output_raw`/`conv_output_silu`, `q_conv`/`k_conv`/`v_conv`
and their `*_predelta` forms, `state_predelta`, `new_state`, `final_output`; the MoE
internals `ffn_moe_logits` / `ffn_moe_probs` / `ffn_moe_topk` /
`ffn_moe_weights{,_sum,_sum_clamped,_norm}` / `ffn_moe_{gate,up,swiglu,down,weighted,out}`;
and the shared-expert set `ffn_shexp`, `shared_expert_gate`,
`shared_expert_gate_sigmoid`, `ffn_shexp_gated`. Adding taps for the DeltaNet core
output, the router logits and the shared-expert gate scalar would let Track A
localize *inside* a layer instead of only between layers; it needs tap plumbing in
`linear_attn.rs` / `moe.rs` and is a TODO.md ledger item, not a gap in the gate.

Two more llama.cpp facts worth knowing when reading a trace: the fused
`GATED_DELTA_NET` op is NOT cb'd (it prints as `node_N`), so the whole DeltaNet
recurrence is one opaque node; and `norm-{il}` names three or four *different*
nodes per layer (mixer norm, q-norm, k-norm, post norm) — only stream position
disambiguates them, which is why our tap set uses the scaled `attn_norm` instead.

## eval-callback output format

`common_debug_cb_eval` (`common/debug.cpp:171`) prints, per node:

```
common_debug_cb_eval:              attn_norm-0 = (f32)        MUL(norm-0{2048, 58, 1, 1}, blk.0.attn_norm.weight{2048, 1, 1, 1}}) = {2048, 58, 1, 1}
    [
        [
            [     -0.1063,       0.8386,      -1.9896,    ...,      -0.5064,      -0.2383,       1.3577  ],
            ...,
            [      0.6019,       0.1526,       1.4085,    ...,       1.5960,      -0.4132,      -0.3865  ],
        ],
    ]
    sum = -112.476746
```

- **Header:** `<fn>: <name> = (<dtype>) <OP>(<src0>{ne}, <src1>{ne}}) = {ne}`. `ne` is
  ggml order — `ne[0]` is the innermost/feature dim, `ne[1]` the token dim (the
  transpose of our candle `shape`).
- **`sum`** is over the *entire* tensor, computed before the truncated print, so it
  is a real full-tensor signal. It is the backbone of the divergence walk.
- **Values are truncated** to first-3/last-3 along each dim (`n = 3`, hardcoded at
  `common/debug.cpp:186`). The final printed innermost row is the last position.
- **Token ids are echoed.** eval-callback prints `number of input tokens = N`
  followed by N id lines; `ref-dump.sh` extracts them, so our dump runs on the
  identical sequence.
- Everything goes to stdout+stderr via the common logger — capture with `2>&1`.

Two parser traps, both found and fixed in `scripts/parity.ts` on 2026-07-28 (they
were latent in the inherited Laguna version and each silently corrupted the walk):

1. **Node names contain spaces and parentheses** (`cache_r_l0 (reshaped)`,
   `(view)`). A `(\S+)` name capture drops those headers, and every value row under
   them is then attributed to the PREVIOUS node — which keeps that node's `sum`
   (first-wins) but replaces its sampled row with an unrelated tensor's. Symptom:
   `attn_norm-0` reporting `rowRelL2 = 2.29e+6` while its `sum` was fine and its
   values were in fact digit-identical to ours.
2. **`FLOAT_RE.test(line)` on a shared `/g` regex** advances `lastIndex`, so every
   other value row was skipped and `lastRowSamples` ended up on an arbitrary earlier
   row. The row test now goes through `parseFloats` alone.

## Runbook

Prerequisites: the oracle is built (above) and the checkpoint is in the Hugging Face
cache (`xwen fetch --model 27b|35b`, or `bun scripts/hf.ts model 27b` to print
the path).

**The one-command path: `scripts/parity-gate.ts`.** It produces the Reference dumps,
produces the Fused candidate dumps, and runs every tiered gate:

```bash
bun scripts/parity-gate.ts                                   # 35B, all tiers
bun scripts/parity-gate.ts --model 27b                       # 27B dense
bun scripts/parity-gate.ts --tiers strict,mm                 # just the full-logit gates
bun scripts/parity-gate.ts --tiers decode --fixtures long-mixed
bun scripts/parity-gate.ts --regen-ref                       # rebuild the Reference dumps too
bun scripts/parity-gate.ts --tiers ppl --regen-ppl-ref       # re-freeze the committed ppl reference
```

Flags: `--tiers strict,mm,decode,ppl` (default all); `--fixtures
code-short,text-mixed,long-mixed` (default all; strict/mm always grade code-short,
decode grades all three, ppl has no fixture axis); `--model 27b|35b` (default
`35b`) or `--model <path>` for a file not in the hub, `$XWEN_MODEL` being the same
value off the command line; `--regen-ref`; `--regen-ppl-ref`; `--parity-dir DIR`;
the experiment hooks `--sdpa-f32` / `--attn-mm-classic` / `--flash-classic`; and
`--expect-attn-decode f16|q8` (default `q8` — both ggml-org Q4_K_M files store
attention weights q8_0).

**Everything is namespaced by checkpoint basename.** The parity dir defaults to
`/tmp/xwen-parity-<basename>` and the frozen ppl reference to
`tests/fixtures/reference-ppl-<basename>.json`. The two official checkpoints are
different architectures with different floors; their artifacts must never mix.

The script enforces the model-run hazards: it `pgrep`s for a running model process
before every model invocation, runs strictly serial (ONE large process at a time),
streams all model output to log files under the parity dir, and never pipes through
a pager. Candidate dumps are always regenerated (the thing under test); Reference
dumps are reused when their provenance proves the pinned oracle environment. It
prints a per-tier PASS/FAIL summary with the key metric and exits nonzero on any
failure.

The preflight exits 3 and names the offending process — including your own
`xwen generate` in another terminal, which is the common case. It deliberately does
NOT kill anything.

**The preflight tests `argv[0]`, not the command line.** `pgrep -f` matches the whole
argv, so any wrapper that merely QUOTES one of these commands — an `until …; do sleep;
done; ./target/release/logits-dump …` waiter, a `zsh -c` one-liner, even
`git diff -- src/bin/logits-dump.rs` — used to abort a run over a model process that
did not exist. Both agents working this repo hit it within an hour of each other, so
it is a footgun rather than a curiosity. A wrapper's `argv[0]` is `/bin/zsh`, so
matching on the executable actually being run rejects it structurally instead of
guessing at shell syntax. `isModelProcess` is exported and unit-tested offline against
captured `pgrep -fl` lines, both the real processes it must catch and the wrappers it
must ignore. (`pgrep -x` gets the same structural property and does work here —
measured, `pgrep -x bun` returns 3 against `pgrep -f bun`'s 15. argv[0] is preferred
only because it is a pure function of a `pgrep -fl` line, so the matcher is testable
offline against captured incidents, which a `pgrep` invocation is not.)

**`main()` is behind `import.meta.main`.** Without it, importing anything from
`parity-gate.ts` runs the entire gate as an import side effect — ~40 s of model time
warm, and cold it would launch 20 GB loads nobody asked for. Found by doing exactly
that while unit-testing the matcher.

**Which cargo commands are safe while a gate is running:** `cargo test --lib` /
`--no-run --lib` do NOT relink the binaries and are safe. `cargo test --test <name>`,
`--tests`, and bare `cargo test` DO pull in the bin targets and relink
`target/release/{xwen,logits-dump}` under a running gate, splitting its dumps across
two builds. Verified by mtime on both sides. Treat the shared `target/` dir as part of
whoever holds the GPU, not just the GPU itself.

The manual per-step commands below are what the script automates; they remain the
reference and the fallback.

**1. Produce the reference side** (per prompt). `ref-dump.sh` runs eval-callback,
extracts the authoritative token ids, cross-checks against `llama-tokenize`, and
optionally greedy-decodes:

```bash
scripts/ref-dump.sh -m "$(bun scripts/hf.ts model)" --fixture code-short -o /tmp/ref-code --gen 24
scripts/ref-dump.sh -m "$(bun scripts/hf.ts model 27b)" -p "def fib(n):" -o /tmp/ref-27b
```

Outputs in the out dir: `eval-callback.txt` (the trace, ~5 MB for a 58-token prompt
on the 35B), `tokens.txt` (authoritative ids, comma-separated), `llama-cli.txt`
(chat-wrapped continuation, with `--gen`), `ref-cmd.txt` (the exact next commands).

Fixture texts must NOT end in a newline: `ref-dump.sh` passes the text through a
shell command substitution, which strips trailing newlines, so a fixture ending in
one tokenizes to a different sequence than the oracle's own echo.

**2. Produce our side** on the identical ids:

```bash
./target/release/logits-dump \
  --model "$(bun scripts/hf.ts model)" \
  --tokens "$(cat /tmp/ref-code/tokens.txt)" \
  --taps \
  --output /tmp/ref-code/ours.json
```

**3a. Track A — bisection:**

```bash
bun scripts/parity.ts \
  --ours /tmp/ref-code/ours.json \
  --ref  /tmp/ref-code/eval-callback.txt \
  --report /tmp/ref-code/parity-report.json
```

Prints the first divergent node (with `sumRelErr` / `rowRelL2`), the final-logits sum
and a sampled cosine. `--threshold` defaults to rel error `1e-2`. The report JSON
carries the WHOLE walk under `comparisons`, in graph order — read that, not just
`firstDivergence`: what disqualifies is a cliff, not a single number over the line
(see "Pass criteria").

**3b. Track B — full-logit gate:** put `candidate.json` and `reference.json` in a
directory and run the tier matching how the candidate was produced:

```bash
# strict — candidate is the CLASSIC mv fallback path with legacy f32 attention
XWEN_PARITY_DIR=/tmp/ref-code XWEN_PARITY_TIER=strict \
  cargo test --release --test parity logit_parity -- --exact --ignored --nocapture
# mm — candidate is the default tiled mm_id prefill path
XWEN_PARITY_DIR=/tmp/ref-code XWEN_PARITY_TIER=mm \
  cargo test --release --test parity logit_parity -- --exact --ignored --nocapture
```

Env combinations that define each side (what `parity-gate.ts` sets for you):

| side | env |
|---|---|
| Reference (all tiers) | `XWEN_ATTN_F32=1 XWEN_ATTN_MM_CLASSIC=1 XWEN_COMBINE_CLASSIC=1 XWEN_ATTN_GLUE_CLASSIC=1 XWEN_FLASH_CLASSIC=1 XWEN_ACT_CLASSIC=1 XWEN_DELTA_CLASSIC=1 XWEN_DENSE_MM_CLASSIC=1 XWEN_MV_EXT_CLASSIC=1 XWEN_MOE_GLUE_CLASSIC=1 XWEN_MOE_SHEXP_CLASSIC=1 XWEN_ROUTER_MV_CLASSIC=1`, `--moe-impl reference` |
| strict candidate | the first eight, PLUS `XWEN_MV_EXT_CLASSIC=1 XWEN_MOE_SHEXP_CLASSIC=1 XWEN_ROUTER_MV_CLASSIC=1 XWEN_NO_MM_ID=1 XWEN_MV_CLASSIC=1`, `--moe-impl fused` — i.e. every switch of the Reference row except `XWEN_MOE_GLUE_CLASSIC` (the fused glue is bit-identical and is what strict grades), plus the two that force the classic expert mat-vec |
| mm / decode / ppl candidate | none (the shipped defaults), `--moe-impl fused` |

`XWEN_DELTA_CLASSIC=1` and `XWEN_DENSE_MM_CLASSIC=1` are the load-bearing ones in that
list — the gate checks both as provenance on both sides of the strict tier (see
"Provenance pins"), so a manual dump that omits either fails the tier rather than
merely shifting numbers.

`XWEN_DELTA_DECODE_KERNEL=1` appears in no row and is not a tier switch: it is an
OPT-IN A/B arm that sends the seq == 1 step to `kernel_delta_scan_decode` instead of the
general `kernel_delta_scan` the gates grade. The two are bounded against the reference in
the same class and differ only in the order one cross-thread fold sums, and it changes no
prefill arithmetic at all. Like `XWEN_DELTA_SCAN_V2` it has no provenance field, so
`parity-gate.ts` strips it from the run env (`baseEnv()`) — an inherited one would grade
a kernel the report does not name. Setting it deliberately is fine for an A/B; both sides
must then set it, and the decode tier is the one it can move.
`XWEN_DELTA_BA_CLASSIC=1` appears in no row either, and for a different reason: it is
inside the arm `XWEN_DELTA_CLASSIC=1` already switches away from. It splits the fused
beta|alpha projection back into the candle gemv plus `kernel_delta_ba` it replaced, so
it only ever moves the *fused* DeltaNet path — which the reference and strict sides do
not run — and only at small token counts (`dispatch::DELTA_BA_MAX_SEQ`; a prefill chunk
takes the gemv either way, so a prefill-only tier could not see it at all). It is a real
kill switch and NOT a bit-identity anchor: the fused kernel sums each dot product as
per-thread partials folded in a tree where candle's gemv sums in its own order, so the
two arms agree to ~1e-6, the same class as `XWEN_DELTA_CLASSIC`. The decode and ppl
tiers are where it would show. `parity-gate.ts` strips it from the run env with the
others.

`XWEN_PREFILL_CHUNK=<n>` appears in no row and is not a kernel switch at all: it is the
prefill chunk every surface feeds the model in (`XwenModel::prefill_chunk`: per
architecture since 2026-08-30 — 2048 on the MoE checkpoints, 512 on the dense ones; a
flat 512 before; since ff87aa3 an official Qwen4-35B-A3B takes 4096 while its cache
holds at most 16,384 tokens, `XwenModel::prefill_chunk_at`), and the logits-dump ppl pass reads the same accessor so that the ppl
tier scores the chunk shape generate really runs. It moves numbers only through
chunk-boundary accumulation order, not arithmetic, but a candidate dumped at a different
chunk than its reference is comparing two shapes the report does not name, so
`parity-gate.ts` strips it from the run env (`baseEnv()`) like the others. (One name-space
caveat, noted 2026-08-30: `baseEnv()` strips only `XWEN_*` names, so an ambient
`CANDLE_*` variable — e.g. `CANDLE_METAL_COMPUTE_PER_BUFFER` — WOULD leak into gate
runs. Nothing sets one today and the knob is refuted anyway; if candle env tuning ever
returns, extend the strip list first.) The 35B's
2048 default was graded the same day (7378bb1, 2026-08-30): ALL PASS, 6 tiers, ppl
Δnll 0.000791 with the candidate provenance recording `seq_len: 2048` — digit-identical
to the 512-era figure, so the chunk moves the ppl tier by less than the printed precision.

More switches exist and appear in NO row of that table, because they affect
**qwen4exp (Qwen3.8-Flash-Next) only** — a checkpoint the harness cannot yet run at all
(see "Limitations"). They are listed here so a future gate extension does not rediscover
them, and because `parity-gate.ts` explicitly strips `XWEN_HC_CLASSIC`,
`XWEN_HC_GATE_CLASSIC`, `XWEN_HC_GATE_FUSED_MAX_N`, `XWEN_HC_BF16_CLASSIC`, `XWEN_HC_BF16_PREFILL`,
`XWEN_QSA_CLASSIC`, `XWEN_QSA_HOST_TOPK`, `XWEN_QSA_HOST_MASK`, `XWEN_QSA_TIMER`, `XWEN_QSA_ATTN_CLASSIC`, `XWEN_QSA_TILE`, `XWEN_QSA_SPARSE_MIN_KV`, `XWEN_QSA_UNION_STATS`, `XWEN_HOST_MASK` and `XWEN_PLE_PROFILE` from the run env (6eaf980 for the first;
the others followed): inheriting one from the caller's shell would grade a path the
report does not name.

| switch | what it does | why it is not a gate row |
|---|---|---|
| `XWEN_HC_CLASSIC=1` | reverts all nine fused hyper-connection kernels — `kernel_hc_norm`, `_norm_inject`, `_norm_split`, `_inject`, `_silu_quarter`, `_mix`, `_write` and the decode gate's `_gate_down` / `_gate_up_mix`, counting entry points in hc.metal rather than logical steps — to the candle chains they replace — it is the outer of the two hc switches, and `XWEN_HC_GATE_CLASSIC` reverts the gate alone | a real kill switch, and the one to pin on a reference side once qwen4exp is gradeable: `hc_silu_quarter` and `hc_write` are bit-identical to the chains but `hc_norm`, `hc_mix` and both gate kernels are BOUNDED, the same class as `XWEN_DELTA_CLASSIC` |
| `XWEN_QSA_CLASSIC=1` | reverts the QSA indexer's decode fast path — the cached block-key plane (`IndexerCache::blocks`) and the fused K/V row gather (`ops::qsa_gather`) — to the per-call full recompute and the per-head `index_select` chain | a real kill switch, but both arms are BIT-IDENTICAL by construction (the pool replays candle's two-thread strided-reduce order, the gather is a copy; `cached_block_keys_match_the_classic_recompute`, `f16_matches_the_index_select_chain_bitwise`), so it can never move a parity number; it only matters above the 2048-token indexer budget |
| `XWEN_QSA_HOST_TOPK=1` | reverts the QSA indexer's device-side block selection at decode (`ops::qsa_select`, `kernel_qsa_select`: radix top-k over the score bits plus the block-to-row expansion, one dispatch per layer) to the per-layer score readback and the host `top_blocks` + `expand_into` — the readback that drained the pipeline 12 times per step; `XWEN_QSA_CLASSIC` implies it | a real kill switch, but both arms produce the SAME ROWS by construction for EVERY input, contract or not: host and kernel rank through one `score_key` (bit pattern of a non-negative float; sign bit or NaN → 0), score descending then block index ascending (`device_select_matches_host_top_blocks_bitwise`, `device_select_tie_quota_spans_stripes`, `device_select_matches_host_on_nan_and_negative_scores`, and the three-arm `cached_block_keys_match_the_classic_recompute`), so it can never move a parity number; it only matters above the 2048-token indexer budget |
| `XWEN_QSA_HOST_MASK=1` | reverts the QSA indexer's device-side prefill selection and mask (`ops::qsa_select::select_mask`, `kernel_qsa_select_mask`: one threadgroup per query, the decode kernel's radix top-k per row, the `[n, n_kv]` additive mask written in place) to the score-plane readback, host top-k and host-filled mask upload it replaced on 2026-09-06; `XWEN_QSA_CLASSIC` implies it | non-numeric: the same mask bits, pinned by `device_mask_matches_host_mask_bitwise`; `bun scripts/flashnext-replay.ts --control XWEN_QSA_HOST_MASK=1` is its replay |
| `XWEN_QSA_TIMER=1` | times the host arm's round trip (readback, selection, fill, upload) per above-budget prefill chunk per QSA layer and prints the totals after the prefill; inert on the device arm | instrumentation; adds a sync per round trip on the host arm |
| `XWEN_QSA_ATTN_CLASSIC=1` | reverts the tile-batched sparse prefill attention on QSA layers (`ops::qsa_tiles`, `qsa_tiles.metal`: per tile of `XWEN_QSA_TILE` queries the union of selected blocks, its K/V rows and mask gathered, one batched sdpa over the tiles) to dense sdpa over the whole cache under the `[n, n_kv]` mask, the route until 2026-09-06; implied by `XWEN_QSA_CLASSIC` and `XWEN_QSA_HOST_MASK` | NUMERIC, and it belongs in a gate row once the harness runs Flash-Next: the sparse route sums the same terms in a different order, so it is held to the dense route at f16 output tolerance (`sparse_tiles_reproduce_the_dense_mask_route`) and to llama.cpp by the forced replay, not bitwise |
| `XWEN_QSA_TILE=<n>` | queries per tile on that route (multiple of 32; default `ops::QSA_TILE_DEFAULT`) | a shape knob: any value is the same math to summation order |
| `XWEN_QSA_SPARSE_MIN_KV=<n>` | cache length at or above which the sparse tile route runs (default `ops::QSA_SPARSE_MIN_KV_DEFAULT`, 49152; `0` everywhere above budget) | a length gate between two routes that agree to summation order; below it the dense route, which is the bitwise one |
| `XWEN_QSA_UNION_STATS=1` | one stderr line per above-budget prefill chunk per QSA layer with the union sizes per tile size (the instrument that chose the tile) | instrumentation; reads the mask back |
| `XWEN_HC_SPLIT_MAX_N=<n>` | token-count ceiling below which the hc norm takes the split launch (default 32; `0` pins the single kernel, a large value pins the split pair) | an A/B knob, not a kill switch — both launch shapes compute the SAME BITS (`split_matches_single_bitwise`), so it can never move a parity number |
| `XWEN_HC_GATE_CLASSIC=1` | reverts the FUSED DECODE GATE — `kernel_hc_gate_down` and `kernel_hc_gate_up_mix`, which fold the grouped norm, the injection head, BOTH q8_0 bottleneck projections, the activation and the mix into two dispatches (three per gate with the write-back, two on the tail mixer) — to the seven-dispatch split path: the split norm pair, the two `QLinear` matmuls, `hc_silu_quarter` and `hc_mix`. Taken at `n <= XWEN_HC_GATE_FUSED_MAX_N` only, so prefill is untouched either way | a real kill switch, bounded class like `XWEN_HC_CLASSIC`, and the `--control` arm for `scripts/flashnext-replay.ts`. Both fused dots reassociate: the down rows fold per-thread `simd_sum` partials where the gemv folds its own partition, the stream mean is a `simd_shuffle_xor` butterfly where `hc_mix` runs a serial loop, and the per-stream statistics are partitioned per q8_0 block. The REFERENCE bound is what holds it: rel_l2 <= 1e-5 against `ref_hc` (`gate_fused_matches_reference`, `gate_fused_covers_every_admitted_shape`). Against the split path the same tests grade 1e-6 at one token and 5e-5 above it, looser only because the split path's `QMatMul` stages half activation tiles past one row and sits ~1.7e-5 from the oracle where the gate sits ~1.6e-7. Flash-Next only and not gradeable until qwen4exp has a tier. Provenance `hc_gate` (schema v10, grandfather "classic"); no tier pins it — pin it with `XWEN_HC_CLASSIC` when the checkpoint becomes gradeable. Stripped by name |
| `XWEN_HC_GATE_FUSED_MAX_N=<n>` | token count at or below which a hyper-connection read takes the fused decode gate (default 8; `0` keeps every batch on the split path, a large value pushes the fused gate into prefill counts it was not shaped for). INCLUSIVE, unlike `XWEN_HC_SPLIT_MAX_N` — the gate covers `n == 1`. `0` is a second kill switch by another name, and provenance `hc_gate` reads "classic" for it: the label and the read path ask one predicate (`ops::hc_gate_fused_enabled`) | an A/B knob for the threshold, but NOT a neutral one the way `XWEN_HC_SPLIT_MAX_N` is: the two arms it chooses between are bounded-close, not bit-identical, so moving it moves the same numbers `XWEN_HC_GATE_CLASSIC` does. Stripped by name |
| `XWEN_HC_BF16_CLASSIC=1` | loads no 16-bit plane for a BF16-stored hyper-connection projection (Qwen4-35B-A3B's `hc_ffn_down/up` and `output_hc_down/up`, 41 gates; Flash-Next has none). Those gates then run on the f32 `QMatMul` everywhere and decode on the seven-dispatch split path, as before 4597170 | a real kill switch at DECODE on Qwen4-35B-A3B and a no-op at prefill, the default prefill being the same exact f32 path. Together with `XWEN_HC_GATE_CLASSIC=1` it is the pre-4597170 path; alone it leaves the 40 Q8_0 gates fused, which the dump reports as `mixed 40/81`. Read once per process. Stripped by name |
| `XWEN_HC_BF16_PREFILL=1` | OPT-IN, off by default: BF16-stored hyper-connection projections take the bf16 tensor gemm at prefill (above the dense gemm's row threshold), which stages the weight tile to half, where the default is the exact f32 `QMatMul`. `XWEN_DENSE_MM_CLASSIC` revokes it and `XWEN_HC_GEMM_QMATMUL` revokes it per arm | not a kill switch but a refused default: +4.3% of prefill on Qwen4-35B-A3B, +7% mean KL at 3851 tokens and a hard replay step (decisions.md "The hyper-connection prefill matmuls stay exact f32 on Qwen4-35B-A3B"). Grade it as the candidate, `--candidate XWEN_HC_BF16_PREFILL=1`. Stripped by name |
| `XWEN_PLE_PROFILE=1` | one stderr line per forward with the PLE layer's sub-step timings | instrumentation; zero cost unset, and it adds syncs that inflate decode |
| `XWEN_PLE_TAIL_CLASSIC=1` | restores the host f32 PLE gate, signed sqrt, gated norm, dilated conv and silu for Metal forwards with `n > 1`, in place of the device kernels (`ops/ple.metal`, the default since 2026-09-05); decode always runs the host tail | a real kill switch and the `--control` arm for `scripts/flashnext-replay.ts`. Bounded, not bitwise: the simdgroup-partitioned f32 reductions differ from the host's sequential/f64 sums at ulp scale (6e-7 abs on real inputs). Stripped by `parity-gate.ts`. On long-mixed step 4 the device tail flips a decision the host tail held by 0.31 logit, which the engine near-tie rule excuses (log.md 2026-09-05, gate and conv) |
| `XWEN_PLE_READBACK_CLASSIC=1` | restores PLE decode's three separate staging transfers and waits instead of one batched blit and wait; multi-token prefill always stays classic | non-numeric: identical f32 bytes, tested at decode and full 2048-token chunk sizes, with unequal plane lengths, strided/offset views, dtype conversion and empty inputs (`batched_readback_matches_independent_copies_bitwise`). Flash-Next only; stripped by name |
| `XWEN_PLE_NO_PREFETCH=1` | disables the advisory PLE row prefetch thread | non-numeric — the prefetch only faults pages early |
| `XWEN_HOST_MASK=1` | restores the HOST-built causal prefill mask — the scalar double loop over `seq x (pos + seq)` plus its upload — in place of the device build (`PrefillMask::causal_on_device`, the default since 2026-09-06). A non-Metal device takes the host path whether or not this is set | a real kill switch and the `--control` arm for `scripts/flashnext-replay.ts`, but the two arms are BIT-IDENTICAL by construction and by test (`the_device_built_causal_mask_equals_the_host_fill` compares both the additive f32 plane and the f16 sdpa copy at every chunk shape the prefill walk produces), so it can never move a parity number. Every checkpoint. Stripped by `parity-gate.ts` by name |
| `XWEN_PLE_NO_RANDOM=1` | skips `MADV_RANDOM` on the PLE table's byte range | non-numeric, same reason |
| `XWEN_MM_ID_FULL_GRID=1` | launches mm_id pass 2 on the full ggml grid (one column of token tiles per expert, sized for the whole chunk; ~97% of threadgroups early-return) instead of the flat (expert, tile) work list map0 now emits | a real kill switch for the work-list grid, but both arms compute the SAME BITS (`work_list_and_nr1_64_match_full_grid_nr1_32_bitwise`) — the grid only decides which threadgroup owns a tile; it applies to every MoE checkpoint, and `parity-gate.ts` strips it via its `XWEN_MM_ID` prefix match |
| `XWEN_MM_ID_NR1=32\|64` | forces the mm_id tensor-path token-tile width (default: 64 when `t*top_k/n_expert >= 24`, else 32; the `_t64` kernels dequantize each expert tile half as often) | an A/B knob. The 32/64 identity is MEASURED and test-pinned (the same test, on FN gate/up and down geometries with partial tiles and on a production-mean routing where the auto rule picks 64), NOT structural: the two widths are different `matmul2d` instantiations and the reduction order inside each is the toolchain's, so a future Metal toolchain could separate them and the test would say so. Note that the strict/mm/decode tiers grade a 58-token prompt (mean rows per expert far below 24, so NR1 32) and only the ppl tier (4218-token corpus at the 2048 chunk) exercises NR1 64 — a long-prompt mm tier is ledgered in TODO.md. Stripped by the same prefix match |
| `XWEN_ACT_L2_CLASSIC=1` | reverts the f16-tile prefill branch's activation glue — `silu(gate)*up`, its per-row L2 norm, the clamp and the 32768 headroom scale, one pass (`ops::silu_mul_l2`, `kernel_moe_silu_mul_l2`) — to the seven-dispatch candle chain (`silu_mul`, sqr, sum_keepdim, sqrt, clamp, affine, broadcast_div) | a real kill switch and NOT a bit-identity anchor: the sum of squares runs sequential-per-thread then a fixed 256→1 tree where candle's `sum_keepdim` runs its own order, so the two arms agree to ~4e-7 relative (`l2_fold_matches_candle_chain`, bound 1e-5). It never reaches the strict tier: that candidate runs `XWEN_NO_MM_ID=1`, and the rescale branch exists only under mm_id with an f16-staged activation. mm / decode / ppl grade it where it runs by default — and those tiers run the 3.6 files, so the 35B is what grades the fold; NO tier grades Flash-Next, the checkpoint with the most fold traffic, like the rest of qwen4exp. `XWEN_ACT_CLASSIC=1` also disables it. Provenance `act_l2` (schema v9, grandfather "classic"). Stripped by name |
| `XWEN_SHEXP_QMATMUL=1` | keeps the MoE shared expert's three q8_0 projections on candle's `QMatMul` at every token count, instead of the vendored dense cooperative-tensor gemm (`QLinear::forward_gemm` → `ops::matmul_dense_q`) above `dense_mm_min_seq`. Since the fused shared expert landed this moves nothing at 1..=8 tokens, the same way `XWEN_HC_GEMM_QMATMUL` moves nothing there: inside `XWEN_MOE_SHEXP_FUSED_MAX_N` the pair computes all three projections itself and reads none of them through `QLinear`, so this switch reaches the shexp planes only above the ceiling or with `XWEN_MOE_SHEXP_CLASSIC` set — which is also where its prefill target lives, so the switch loses nothing it was for | the same kernel and precision class as the 27B's dense FFN (~3.7e-4 rel_l2 from the `QMatMul` route at the shexp shapes, `forward_gemm_matches_qmatmul_at_prefill_and_is_forward_below`), and pinned off the same way: `forward_gemm` honours `XWEN_DENSE_MM_CLASSIC`, which both sides of **strict** already set, so strict never sees it and mm / decode / ppl grade it. `XWEN_SHEXP_QMATMUL=1` restores exactly the immediate pre-change route — which already included the mv_ext 2..=8-token window, the shexp planes predating this change. Provenance `shexp_gemm` (schema v9, grandfather "classic"). Stripped by name |
| `XWEN_MOE_SHEXP_CLASSIC=1` | reverts the FUSED SHARED EXPERT — `kernel_moe_shexp_gate_up` (gate gemv + up gemv + SwiGLU + the `ffn_gate_inp_shexp` logit, one dispatch) and `kernel_moe_epilogue_shexp` (the block epilogue with the shexp DOWN gemv folded in) — to the five-dispatch chain: two `QLinear` gemvs, `ops::silu_mul`, a third gemv and a candle f32 gemv, feeding the plain `ops::moe_epilogue`. Four launches per MoE layer, so 192 of a Flash-Next decode token's ~1356 and 160 on the 35B-A3B. Taken at `n <= XWEN_MOE_SHEXP_FUSED_MAX_N` only, so prefill is untouched either way | a real kill switch and NOT a bit-identity anchor, unlike the rest of the moe_glue family: all three fused dots reassociate (the gate/up rows fold per-thread `simd_sum` partials where `QMatMul`'s gemv folds its own partition, and the shexp-aware epilogue's routed combine folds over a full simdgroup where `kernel_moe_epilogue` folds over `next_pow2(top_k/2)` lanes). `kernel_moe_epilogue` ITSELF is untouched and still bitwise wherever this path is off, which is what keeps strict's anchor intact. Bound: rel_l2 <= 1e-5 against an f32 host reference and 1e-6 / 2e-6 (n = 1 / n > 1) against the classic chain (`shexp_fused_matches_reference`, four geometries including the two that make the kernels' strided partitions run, measured maxima 3.1e-7 and 5.9e-7). The cross-path gap is that small because the classic arm never reaches `QMatMul`'s f16-tile matmul inside this window: the shexp projections are planed, so they run `QMatMul`'s f32 gemv at one token and the vendored `ops::matmul_mv_ext` at 2..=8, and both arms are f32 reassociations of the same dots — they sit LEVEL against the f32 oracle (ratio 0.95..1.11), which is why the test asserts levelness rather than an ordering. Pinned "classic" on both sides of **strict** (referenceEnv and the strict candidate env), and DECODE is the tier that grades it — mm and ppl are prefill and run above the ceiling, where provenance labels the configured route the way `dense_mm` does on the 35B. `XWEN_MOE_GLUE_CLASSIC=1` disables it too: that switch takes the block off the epilogue path this lives in. The `moe_shexp` label comes from the ENVIRONMENT predicate (`ops::moe_shexp_fused_enabled`) and not from a dispatch count, so a run where the expert runner declined to hand its projection over — `ExpertFfn::project` returning `None`, as the f16-staging rescale branch does under an `XWEN_MM_ID_MIN_SEQ` override — is labelled "fused" while the shared expert actually ran classic; the default tiers never take that branch at or below the ceiling. Provenance `moe_shexp` (schema v11, grandfather "classic"). Stripped by name |
| `XWEN_MOE_SHEXP_FUSED_MAX_N=<n>` | token count at or below which an MoE block's shared expert takes the fused pair (default 8; `0` keeps every batch on the five-dispatch chain, a large value pushes the pair into prefill counts it was not shaped for — where the three projections would otherwise take the dense cooperative-tensor gemm). INCLUSIVE, like `XWEN_HC_GATE_FUSED_MAX_N`: the pair covers `n == 1`. `0` is a second kill switch by another name, and provenance `moe_shexp` reads "classic" for it: the label and `MoeBlock::forward` ask one predicate (`ops::moe_shexp_fused_enabled`) | an A/B knob for the threshold, but NOT a neutral one: the two arms it chooses between are bounded-close, not bit-identical, so moving it moves the same numbers `XWEN_MOE_SHEXP_CLASSIC` does. Stripped by name |
| `XWEN_ROUTER_MV_CLASSIC=1` | reverts the MoE ROUTER PROJECTION — the vendored f32 gemv (`ops::matmul_f32`, `kernel_mul_mv_f32_f32_v` in `src/ops/f32.metal`) over the `[n_expert, hidden]` `ffn_gate_inp` plane — to candle's `Tensor::matmul` over the `[hidden, n_expert]` transpose the block also holds. What it buys: candle's mlx `gemv_t` tile pick gives a one-token router product EIGHT threadgroups for the whole 5.24 MB plane on Flash-Next (the 35B-A3B's 2048 x 256 lands on 8 as well), where the gemv runs `ceil(n_expert/2) x t`, 256 at 512 experts — 252 MB of router weight per Flash-Next decode token moved on an occupied kernel instead of an idle one. Taken at `n <= XWEN_ROUTER_MV_MAX_N` only, so prefill is untouched either way | a real kill switch and NOT a bit-identity anchor. Both arms multiply the same f32 operands and accumulate in f32 — only the SUMMATION ORDER differs (four simdgroups' partials folded through threadgroup memory, against mlx's 8-lane shuffle ladder over 320-term serial partials) — so the logits are bounded-close (rel_l2 <= 1e-5 against a sequential host f32 dot AND against the candle arm, `matmul_f32_matches_host_reference`, measured 2026-09-06 at both production geometries and t = 1/3/8: 8.0e-7..9.8e-7 against the host dot, 3.1e-7..9.3e-7 against candle's METAL matmul — the arm the kernel actually replaces, which is what that test now builds both operands on). The reason it still cannot sit under a bitwise tier is downstream, not upstream: routing is top-k over those logits and top-k is DISCRETE, so a near-tie between two experts can flip the selection outright. UNLIKE the `moe_shexp` row, no outer switch covers this one — the router projection runs BEFORE the routing decision, so `--moe-impl reference` and `XWEN_MOE_GLUE_CLASSIC` both still dispatch it, which is why the oracle's env pins this switch explicitly. Pinned "classic" on both sides of **strict** (referenceEnv and the strict candidate env); mm / decode / ppl grade the gemv, decode being the tier that dispatches it at its production token count. Provenance `router_mv` (schema v12, grandfather "classic"; values mv/classic). Stripped by name |
| `XWEN_ROUTER_MV_MAX_N=<n>` | token count at or below which an MoE block's router projection takes the vendored f32 gemv (default 8; `0` keeps every batch on candle's matmul). INCLUSIVE, like `XWEN_MOE_SHEXP_FUSED_MAX_N`: the gemv covers `n == 1`. A value ABOVE 8 cannot widen the window — the kernel re-reads the whole plane per token row, so `ops::matmul_f32` refuses past 8 and `MoeBlock::router_mv` keeps candle there. `0` is a second kill switch by another name, and provenance `router_mv` reads "classic" for it: the label and `MoeBlock::route` ask one predicate (`ops::router_mv_enabled`) | an A/B knob for the threshold, but NOT a neutral one: the two arms it chooses between are bounded-close, not bit-identical, so moving it moves the same numbers `XWEN_ROUTER_MV_CLASSIC` does. Stripped by name |
| `XWEN_MOE_ROUTER_SORT_CLASSIC=1` | the fused MoE router (`kernel_moe_router`) orders every token on the bitonic network and skips the counting selection, the default since 2d8529a. It runs inside the new kernel, which declares 4.4 KB more threadgroup memory and stores one arm flag per token, so it is the old path and not the old binary | NOT a control arm for output: counting is bit-identical to the network by contract (`router_counting_matches_the_network_bitwise`, which asserts the per-token arm flag as well), so an A/B with it compares one result with itself. It is a timing arm, and a "before" timing wants a pinned binary. Provenance `moe_router_sort`, observed from launch counters (counting / network / mixed / none), in no tier and not in the schema table. Stripped by name |
| `XWEN_MOE_ROUTER_ARM_STATS=1` | reads the router's per-token arm flags back after every launch and counts the tokens the counting arm sent to the network, reported under `decode_routes` in `logits-dump` (1 of 34,733 on Flint, 0 of 29,560 on Qwen4-35B-A3B over 128 greedy steps) | instrumentation: a readback per launch, so it slows decode and changes no value. Stripped by name |
| `XWEN_MV_ID_Q8_ROWS_CLASSIC=1` | keeps a Q8_0 expert gather with rows of at most 512 inputs on `kernel_mul_mv_id_q8_0_f32_v` instead of the row-group kernel `kernel_mul_mv_id_q8_0_f32_r1` (one simdgroup per row, the default since 2d8529a). Among the cached files only Qwen4-35B-A3B's down projection is such a plane | a real kill switch at DECODE on Qwen4-35B-A3B, bounded class: the summation order differs above 256 inputs, and with the switch set 128 greedy steps are bit-identical to 4597170. A no-op on the two gate checkpoints (their experts are Q4_K) and on Flash-Next and Flint. A prefill chunk under mm_id's minimum length reaches it too. Provenance `mv_id_q8_rows`, observed (rows / classic / mixed / none), in no tier. Stripped by name |
| `XWEN_ATTN_TENSOR_CLASSIC=1` | keeps a multi-row full-attention prefill chunk on candle's steel attention instead of the Metal-4 tensor kernel of `flash_tc.metal` (`ops::flash_attn_causal_tensor`, and `ops::flash_attn_tiles_tensor` for the sparse tiles), the default on the `qwen4exp` checkpoints since 03325f1. Read once, by the attention block at load. `XWEN_SDPA_F32` closes the route too. `XWEN_ATTN_F32` does NOT: it widens the projection weights and leaves the kernel alone | a real kill switch at PREFILL on Qwen4-35B-A3B and Flash-Next, bounded class: both kernels accumulate in f32, steel stores its output as half and the tensor kernel rounds the softmax weights to half, so the arms are not bitwise. With it set the 3851-token dump matches the 2d8529a binary to the bit at every position. The same code as the default on every other checkpoint and at one-row decode. Stripped by name |
| `XWEN_HC_BF16_SPLIT_CLASSIC=1` | keeps the BF16-stored hyper-connection projections (Qwen4-35B-A3B's 41 `hc_ffn_*` and `output_hc_*` gates) on candle's f32 matmul at prefill instead of the split-activation tensor gemm of `bf16_split.metal` (`ops::matmul_bf16_split`, above 32 rows), the default since 61c4c81. Under it the load does not compute the admission bounds. `XWEN_DENSE_MM_CLASSIC` closes the route too; `XWEN_ATTN_MM_CLASSIC` does not | a real kill switch and a real control arm at PREFILL on Qwen4-35B-A3B: different code, bounded and not bitwise (1.9e-7 to 1.1e-6 against f64 on captured inputs, candle 2.5e-7 to 1.5e-6). Bit-identical to 03325f1 at every position at 3851 tokens. The same code at decode and on every other checkpoint |
| `XWEN_ATTN_QG_SPLIT_CLASSIC=1` | splits the double-width `attn_q` output with the two strided copies and the gate permute instead of the one-pass kernel `ops::qg_split`, the default at more than one row since 96e45e7 on every graph that runs `AttnBlock` (3.6, 3.8, Flash-Next, Qwen4-35B-A3B, the 3.8 MTP head). `XWEN_ATTN_GLUE_CLASSIC` closes the fold too. A source past the kernel's 32-bit index keeps the copies without the switch | a timing arm, NOT a control: the kernel is a pure copy and both arms compute the SAME BITS (tested at production and ragged shapes; Qwen3.8-27B at 600 tokens and Qwen4-35B-A3B at 3851, every position) |
| `XWEN_MOE_SHEXP_ADD_CLASSIC=1` | computes the MoE classic tail `routed + sigmoid(gate) * shared` as candle's broadcast multiply and add instead of the one-pass kernel `ops::gated_residual_rows`, the default since 96e45e7 wherever the shared expert is gated. `XWEN_MOE_GLUE_CLASSIC` closes the fold too, and a block holding `ReferenceExperts` never takes it. Flint (ungated shared expert) and the dense files never reach it | a timing arm, NOT a control: contraction and reassociation are pinned off in the kernel, so both arms compute the SAME BITS (tested; Qwen4-35B-A3B at 3851 tokens, every position) |
| `XWEN_HC_WRITE_NORM_CLASSIC=1` | keeps a prefill hyper-connection write-back and the next gate's norm as two launches (`hc_write`, then the read) instead of the one-pass kernels `kernel_hc_write_norm` and `kernel_hc_write_norm_inject`, the default from `XWEN_HC_SPLIT_MAX_N` rows (32) up on both `qwen4exp` checkpoints since 652e873. A one-row step never folds, and the write ahead of a PLE layer is alone on both arms | a real kill switch for the fold and a TIMING arm: bit-identical to the default at every position (Qwen4-35B-A3B at 3851 tokens, Flash-Next at 600), so an A/B with it proves nothing about output. `logits-dump` reports `hc_write_norm` from counters: `mixed 158/160` by default on Qwen4-35B-A3B at 3851 and `classic` under the switch. Stripped by name |
| `XWEN_HC_UP_MIX_CLASSIC=1` | keeps a prefill hyper-connection up projection and `hc_mix` as two launches instead of the one-dispatch kernels of `hc_up_mix.metal` (`kernel_hc_up_mix_q8_0`, `kernel_hc_up_mix_bf16`), the default on both `qwen4exp` checkpoints since 354a75e wherever the up route is the dense Q8_0 gemm or the split-activation gemm, the geometry tiles, the operands bind and the device gives a thread at most 64 elements of the tile. A read of 8 rows or fewer never folds on either arm, and the fused decode gate is not touched. `XWEN_HC_GEMM_QMATMUL=up` or `both` closes the fold too; `down` does not | a real kill switch for the fold and a TIMING arm: bit-identical to the default at every position (Qwen4-35B-A3B at 3851 tokens, Flash-Next at 600), so an A/B with it proves nothing about output. `logits-dump` reports `hc_up_mix` from counters, `fused` by default and `classic` under the switch, and `hc_routes` counts a folded up projection as `gemm_mix` or `bf16_split_mix`. Stripped by name |
| `XWEN_GDN_Z_FIRST_CLASSIC=1` | issues the DeltaNet z projection (`attn_gate`) before the scan at every width, the order every forward ran before 5a921d9. By default a forward of more than 16 rows issues it after the scan (`ops::gdn_z_first`); decode and verify spans of up to 16 rows take the old order on both arms. Every GDN checkpoint | a TIMING arm: both orders run the same kernels on the same inputs, so it is bit-identical to the default at every position (Qwen4-35B-A3B and Qwen3.8-27B at 3851 tokens) and an A/B with it proves nothing about output. No provenance field. `parity-gate.ts` does not strip it by name |
| `XWEN_VERIFY_ROWWISE=1` | the EXACT verify arm: an armed verify span is forwarded as one-token decode steps (`forward_span_as_steps`), on every architecture, so its logits and post-rollback state are bitwise plain decode's and a drafted greedy run is byte-identical to `--no-draft`. Read by VALUE (`1`, `true`, `t`, `yes`, `y`; empty and `0` are off) and latched at load, which prints one line. Different code from the default batch arm, at a plain step per row; the equivalence gate's strict arm, never a shipping configuration |
| `XWEN_VERIFY_ATTN_CLASSIC=1` | keeps a 2..8-row armed verify span's QSA attention and indexer on the multi-row prefill route on the `qwen4exp` checkpoints, instead of the row-by-row decode path that is the default since 35d01ca. Different code on a verify span (drift against the decode step 0.0006 / 0.334 / 0.956 median / p99 / max over plain's top five logits, against 0.0004 / 0.185 / 0.735 by default); plain decode and prefill never reach it, so an A/B on either proves nothing |
| `XWEN_MTP_SYNC_EAGER=1` | syncs a chain head (the 3.8 and Qwen4 MTP heads) with one row after every plain step, the form before 3afe3aa, instead of paying owed rows as one batched forward before the next drafting round. A timing arm: 0.82-0.85 ms a row against 0.14-0.20 batched on Qwen4-35B-A3B. Drafted text with auto-pause off was held identical across the change on Qwen3.8-27B; with the controller on, pause counts can differ |
| `XWEN_PICK_TRACE=<file>` | instrument: appends one JSON line per draw, the pick and the 20 largest values of its row after controls (logits on greedy, probabilities on sampled). Output is unaffected. `spec-equivalence.ts` sets it per run and drops an inherited one |
| `XWEN_HC_GEMM_QMATMUL=down\|up\|both` | keeps the named hyper-connection bottleneck projection(s) (`hc_*_down` [320,10240] and `hc_*_up` [10240,320], q8_0) on `QMatMul` at prefill instead of the dense gemm; unset routes both above `dense_mm_min_seq`, from the fused hc read only. The hc planes are dense_mm-only (`QLinear::without_mv_ext`, decisions.md), so at 2..=8 tokens no hc path opens the mv_ext window; that leaves those tokens bitwise on QMatMul only when the fused decode gate is off (`XWEN_HC_CLASSIC`, `XWEN_HC_GATE_CLASSIC`, or `XWEN_HC_GATE_FUSED_MAX_N` below the token count) — by default 1..=8 tokens take the gate, which computes both projections itself and reads neither through `QLinear` | two arms because `up` is a ten-NK-step shape whose win is a measurement; the same precision class and the same `XWEN_DENSE_MM_CLASSIC` pin as the shexp row (~3.7e-4 rel_l2 at both shapes, same test). Not gradeable until qwen4exp has a tier. Provenance `hc_gemm` (schema v9, grandfather "classic"; values classic/fused/down-only/up-only). Stripped by name |
| `XWEN_DUP_STAGE=<names>` / `XWEN_DUP_REPS=<n>` | duplicate-dispatch probe: re-encodes the named stages' kernel launches `XWEN_DUP_REPS` extra times (default 1) on every multi-token call, dropping the copies' results, so the prefill wall-clock difference against a plain run is that stage's GPU time IN SITU, divided by the rep count. `<names>` is a comma-separated list of `experts`, `experts_down`, `router_proj`, `moe_glue`, `shexp`, `hc`, `hc_gemm`, `gdn`, `gdn_scan`, `sdpa` (the multi-token attention kernel, both architectures), `qsa_score`, `qsa_mask` (the QSA block scoring, and the device mask plus its f16 copy); an unknown name is a hard error at the first probed dispatch, never an ignored entry. NOTE on `shexp` with the fused shared expert (`XWEN_MOE_SHEXP_CLASSIC` unset, token count within `XWEN_MOE_SHEXP_FUSED_MAX_N`): the shared expert's DOWN projection is inside `kernel_moe_epilogue_shexp`, so its cost is priced under `moe_glue`, not `shexp`, and `shexp` covers only the gate/up/SwiGLU/logit kernel; a probe above the ceiling still sees the classic five-dispatch split. Decode (`n == 1`) never repeats unless `XWEN_DUP_DECODE` is also set, which prices a decode stage by the same difference (with more room under the lower bound: a decode chain leaves the GPU idle more often). Read the delta as a LOWER bound for a stage that leaves the GPU idle: the copies write fresh buffers and candle's encoder barriers only on hazards, so they can overlap the original. At decode that bound is the rule rather than the corner case (measured 2026-09-06, log.md): a delta above zero is a FLOOR for the stage and a delta of about zero means it overlaps its own copy, never that it is free, so the probe cannot price a latency-bound decode stage | a measurement INSTRUMENT, not a kill switch: the wrapped launchers are pure functions of tensors the caller already holds, the first (real) result is the one returned, and every copy is discarded, so the arithmetic is identical set or unset. Unlike the profilers it adds no syncs. Stripped by `parity-gate.ts` via an `XWEN_DUP_` prefix match, and by `flashnext-replay.ts`'s blanket `XWEN_*` strip; a stray one would only multiply a gate run's prefill time |

`XWEN_MOE_GLUE_CLASSIC=1` is the opposite case and is deliberately NOT on the strict
candidate: the fused MoE router and block epilogue are bit-identical to the candle
chains, so the strict tier grades the FUSED glue against a reference that ran the
unfused one, and that is the point. Regenerating the reference under this pin and
re-running the gate returns `cos=1.000000 top5=5/5` with every other tier's number
unchanged, which is the full-model confirmation of the ops-level bitwise tests. A
reference cached before the pin existed is still valid for the same reason (2026-07-29).

**3c. Decode gate — greedy agreement under forced replay:**

```bash
DIR=/tmp/decode-code-short; mkdir -p "$DIR"
TOKENS="$(bun -e 'const j=await Bun.file("tests/fixtures/parity-prompts.json").json();
  console.log(j.prompts.find(p=>p.id==="code-short").tokens.join(","))')"

# the reference side runs under the oracle env of the 3b table, in full:
XWEN_ATTN_F32=1 XWEN_ATTN_MM_CLASSIC=1 XWEN_COMBINE_CLASSIC=1 XWEN_ATTN_GLUE_CLASSIC=1 \
XWEN_FLASH_CLASSIC=1 XWEN_ACT_CLASSIC=1 XWEN_DELTA_CLASSIC=1 XWEN_DENSE_MM_CLASSIC=1 \
XWEN_MV_EXT_CLASSIC=1 XWEN_MOE_GLUE_CLASSIC=1 XWEN_MOE_SHEXP_CLASSIC=1 \
XWEN_ROUTER_MV_CLASSIC=1 ./target/release/logits-dump --model "$M" --moe-impl reference \
  --tokens "$TOKENS" --greedy 64 --output "$DIR/reference-greedy.json"
# the candidate runs the shipped defaults — no env
./target/release/logits-dump --model "$M" --moe-impl fused \
  --replay "$DIR/reference-greedy.json" --output "$DIR/candidate-greedy.json"

XWEN_PARITY_DIR="$DIR" XWEN_PARITY_TIER=decode \
  cargo test --release --test parity greedy_parity -- --exact --ignored --nocapture
```

The reference free-runs greedy N tokens; the candidate is teacher-forced along that
exact sequence, recording its OWN argmax at each step before being forced. Free-run
comparison is useless here — the moment the two engines pick different tokens their
histories diverge and every later position is incomparable.

## Pass criteria

**Track A**: what disqualifies is a divergence *cliff* — one node whose deviation
jumps orders of magnitude above its layer neighbourhood. Smooth monotonic drift
across layers is expected candle-Metal vs ggml-Metal kernel noise on identical
Q4_K_M weights.

Measured drift profile, 35B-A3B, code-short, shipped fused path vs the pinned oracle
(2026-07-28) — `rowRelL2` of the sampled last-position row:

| tap | L0 | L3 | L7 | L15 | L23 | L31 | L39 |
|---|---|---|---|---|---|---|---|
| `attn_norm` | 8.1e-5 | 1.1e-4 | 1.1e-3 | 2.2e-2 | 1.7e-2 | 1.8e-2 | 1.0e-2 |
| `attn_residual` | 5.0e-3 | 2.2e-3 | 2.8e-3 | 2.8e-2 | 2.7e-2 | 2.1e-2 | 1.0e-2 |
| `ffn_out` | 5.9e-3 | 8.9e-3 | 3.3e-3 | 9.1e-3 | 1.9e-2 | 2.9e-2 | 1.8e-2 |
| `l_out` | 1.8e-3 | 2.3e-3 | 1.2e-3 | 1.3e-2 | 2.4e-2 | 2.2e-2 | 1.4e-2 |

Smooth, no cliff, and it flattens rather than compounding. `sumRelErr` is noisier
(single values up to ~1.9e-1 at `attn_output-23` and ~1.5e-1 at `l_out-31`) because
these residual sums nearly cancel — judge a sum outlier against its own
neighbourhood and against the same node's `rowRelL2`, never alone. Final-logits
sampled cosine on the same run: **0.999995**.

Same measurement on the 27B dense (386 taps compared over 64 layers) is flatter still —
the whole profile stays inside one band with no depth trend at all:

| tap | L0 | L3 | L15 | L31 | L47 | L63 |
|---|---|---|---|---|---|---|
| `attn_norm` | 3.3e-4 | 8.9e-4 | 6.9e-4 | 8.1e-4 | 1.0e-3 | 2.7e-4 |
| `attn_residual` | 1.6e-3 | 1.6e-3 | 6.4e-4 | 7.5e-4 | 1.2e-3 | 5.1e-4 |
| `ffn_out` | 3.9e-3 | 2.2e-3 | 1.4e-3 | 1.5e-3 | 1.0e-3 | 7.6e-4 |
| `l_out` | 1.2e-3 | 2.7e-3 | 4.4e-4 | 7.6e-4 | 5.0e-4 | 4.9e-4 |

Worst `rowRelL2` anywhere in the 27B walk is 8.95e-3 (`ffn_out-2`); worst `sumRelErr`
is 1.69e-1 (`attn_post_norm-35`, again a cancelling sum whose own row error is
~1e-3). Final-logits sampled cosine 1.000000, `result_output` sum rel error 2.02e-3.
The dense model drifting less than the MoE one is expected: no router, so no
top-8 selection that a ulp-level difference could flip.

**Track B** is three tiers keyed by change kind via `XWEN_PARITY_TIER`:

- **strict** (classic fallback path, `XWEN_NO_MM_ID=1 XWEN_MV_CLASSIC=1
  XWEN_ATTN_F32=1` + the classic pins): cosine at or above the strict floor, top-1
  agreement, top-5 overlap `>= 4/5`. Gates the legacy kill-switch mat-vec path,
  whose per-(token,slot) matvec accumulates in the same order as the oracle's
  per-row matmul, so it tracks the oracle tightly with near-zero headroom.
- **mm** (the shipped tiled prefill): cosine at or above the mm floor, top-5 overlap
  `>= 4/5`, and top-1 matches the Reference OR the candidate's top-1 is the
  Reference's top-1/top-2 while the Reference's own top-1/top-2 margin is `< 0.5`
  logit (a genuine near-tie). mm_id sums over K in 8x8 simdgroup tiles — a different
  but equally valid f32 accumulation ORDER — so it drifts further than strict.
- **decode** (the shipped decode kernels): greedy agreement vs the Reference oracle
  under teacher-forced replay, plus the perplexity-delta bound. Full-logit cosine is
  reported as a diagnostic only: every decode lever reorders f32 accumulation and
  strict passes with essentially zero headroom, so no correct decode change could
  clear the strict cosine.

**Scale-sensitive hard checks (every tier).** Cosine, top-1 and top-5 overlap are all
scale-INVARIANT — a uniform rescale sails through at cosine 1.0, and a NaN slips past
(`NaN < cos_min` is false). So the gate additionally hard-fails on any non-finite
candidate logit and on a candidate/reference L2-norm ratio outside
`[1/NORM_RATIO_MAX, NORM_RATIO_MAX]`.

**Provenance pins.** The tier is caller-selected with no cross-check against how the
dump was produced, so every dump carries a `provenance` object and the gate pins each
field per side and tier: `moe_impl`, `attn_dtype`, `attn_mm`, `attn_glue`, `sdpa`,
`flash`, `act`, `combine`, `attn_decode`, `delta`, `dense_mm`, `mv_ext`, plus
`seq_len`/`mm_min_seq`/`no_mm_id` for
"was the mm_id path actually active". A field missing at or after its introduction
version is a stale binary and hard-fails; `src/parity_schema.rs` is the single source
of truth for the version and the grandfather table. What the Qwen checkpoints report
on the shipped path: `attn_dtype f16`, `attn_mm tensor`, `attn_decode q8`,
`combine fused`, `attn_glue fused`, `sdpa f16`, `flash fused`, `act fused`,
`delta fused`, `dense_mm fused`, `mv_ext fused`, `mm_variant tensor`.

**`delta` and `dense_mm` are the two path pins that are load-bearing rather than
blessed-anchor discipline.** The other `*_CLASSIC` kernels are bit-identical to the candle chains
they replace, so pinning them on the reference side only anchors provenance. The
fused gated-DeltaNet scan is not: it partitions the k- and q-contractions across
threads and folds the q/k L2 norm through `simd_sum` where the reference runs a
candle gemm and a candle reduce, so it is bounded-close, not bitwise. Two
consequences. (1) `XWEN_DELTA_CLASSIC=1` is pinned on BOTH sides of the **strict**
tier — with the fused scan on, strict is not a bitwise tier at all. (2) The oracle
must never run it, or the bounded tiers would compare the kernels to themselves; the
`delta` field is what proves it did not. Introduced at schema version 6 with
grandfather `classic`, so every cached pre-v6 reference dump stays valid without
regeneration (no binary of that era had a fused path). The fused kernels are graded
by **mm**, **decode** and **ppl**, where they run by default.

`dense_mm` is the same story with a different mechanism, and the arithmetic is worth
stating because it is the one place where a shipped kernel is knowingly less accurate
than what it replaced. The vendored dense-FFN prefill gemm (`src/ops/dense_mm.metal`,
seq > 32 on the dense checkpoint) runs matmul2d's reduced-precision tensor-core path:
against a dequantize-then-f32 oracle at the 27B FFN shapes it lands ~4.1e-4 rel_l2
where candle's `kernel_mul_mm_q4_K_f32` lands ~1.9e-4, and the two differ from each
other by ~3.7e-4. That is the same ~2e-4 band §3b already names for the attention
prefill gemm, and llama.cpp sets the same descriptor flag for its own dense FFN — so
it is fork-equivalent, not novel. It is still bounded rather than bitwise, so
`XWEN_DENSE_MM_CLASSIC=1` is pinned on both sides of **strict** and the fused gemm is
graded by **mm**, **decode** and **ppl** against frozen floors. Introduced at schema
version 7 with grandfather `classic` (no pre-v7 binary had the gemm), so cached
references stay valid. Note the field is env-derived and the 35B-A3B has no dense FFN
layer at all — on that checkpoint `dense_mm` labels the configured path, not an
executed one, exactly as `flash` does below.

**`mv_ext` is pinned even though no gate fixture can exercise it, and the reason is
worth writing down.** The vendored multi-row mat-vec (`src/ops/mv_ext.metal`, routed at
seq 2..=8 from `QLinear::forward` and, since 2026-08-08, from `Proj::DenseF16Q8` for the
q8_0 attention and DeltaNet projections) never runs during a gate: prefill chunks are 512 tokens
and decode is a single token, so no fixture produces a forward inside the window. One
`QLinear` site left that window when the fused shared expert landed: at 1..=8 tokens the
pair computes the shexp gate/up/down itself and reads none of the three through
`QLinear`, so `XWEN_MV_EXT_CLASSIC` moves those planes only with `XWEN_MOE_SHEXP_CLASSIC`
set or above `XWEN_MOE_SHEXP_FUSED_MAX_N` — the same carve-out the
`XWEN_HC_GEMM_QMATMUL` row states for the hc planes, and for the same reason. The
tiers are structurally blind to this kernel, and its correctness claim rests entirely on
the `mv_ext.rs` oracle tests against `QTensor::dequantize` at production reduction
lengths — not on anything in this document. It still gets the full treatment:
`XWEN_MV_EXT_CLASSIC=1` pinned on both sides of **strict**, an `mv_ext` field at schema
version 8 with grandfather `classic` (no pre-v8 binary had the kernel), so cached
references stay valid. Three reasons the pin earns its place despite the blindness: it
costs nothing, it becomes load-bearing the moment a fixture or a serve path does enter
the window, and a dump that cannot say which path produced it is worth less than one
that can. Note the accuracy direction depends on which path a site displaces, so it is
not a property of the kernel. Against the `QMatMul` mm at the `QLinear` sites this kernel
is the opposite of `dense_mm` — f32 end to end, 4e-7..8e-6 rel_l2 against ~1.8e-4, 20-400x
BETTER, and the oracle tests assert `rel <= rel_classic` rather than an absolute band.
Against the vendored q8_0 gemv at the `Proj` sites the two are LEVEL (both ~1e-6, within
1-2% of each other, the better one varying by shape), which is why that comparison gets
its own 2x band. Either way the pin is provenance discipline rather than a bounded-kernel
guard.

**`flash: "fused"` is currently a provenance label, not a fact, on these
checkpoints.** The field is env-derived, and `flash.metal` is compiled at head dim
128 while Qwen 3.6 is 256 — so the vendored flash kernel is unreachable and prefill
actually runs candle sdpa with a materialized mask. The label is still *consistent*
(reference and strict pin `classic`, candidates report `fused`), so no gate is
weakened, but do not read it as evidence the flash kernel ran. Tracked in TODO.md.

## Floors

Floors are a property of the CHECKPOINT'S QUANT MIX as much as of our kernels, so they
never carry across a quant mix. Laguna's floors do not transfer and were not reused.

The gate constants are GLOBAL — one `COS_MIN_MM` applies to whatever file is gated —
so they are measured on every checkpoint and every fixture and then set below the
WORST observed value. Calibrating on one checkpoint or one prompt would be a coin flip
on the others.

Derivation discipline, inherited from laguna: **strict** is anchored just under the
worst achieved classic-path value (a regression detector, near-zero headroom by
design); **mm** sits far enough under its worst achieved to absorb prompt-to-prompt
and run-to-run variation without accepting a real regression; the perplexity bound is
`max(3 x |measured delta|, 0.002)` nats.

### Calibration record — 2026-07-28, oracle `e9fa0781`, ggml-org Q4_K_M

**Still the live record, and still an `e9fa0781` measurement**: the submodule was
bumped to `6fe749801` on 2026-08-29 and the 3.6 pair re-passed these floors
unchanged there (see "The oracle"). The numbers below were not re-derived.

**Measured with the REFERENCE DeltaNet scan on both sides**, before the fused delta
kernels existed (`src/ops/delta.metal` postdates the last dump in this table by half
an hour). Every dump below is `delta: "classic"` in the schema-v6 sense — they predate
the field, so they carry no `delta` key and grandfather to exactly that value.

This matters for reading the table now that the fused scan is the mm/decode/ppl
default. The **strict** anchors stay directly comparable, because
`XWEN_DELTA_CLASSIC=1` is pinned on both sides of that tier (see "Provenance pins") —
so a strict number that moves means something OTHER than the delta kernel changed. The
**mm / decode / ppl** rows are the pre-fused BASELINE: the fused scan is bounded-close
rather than bitwise, so it will drift against these, and the drift is the measurement.
Note the 35B mm headroom is only 5.4e-4 (achieved 0.999540 against a 0.999 floor), so
that cell is where a fused-scan regression surfaces first.

Re-deriving these floors from a run of the change under test would be circular — the
floor is what the new kernel has to clear. If a fused-path tier cannot clear one, the
options are to fix the kernel or to re-run this whole cross-checkpoint sweep and record
the widening WITH its evidence here; not to relax the constant in `tests/parity.rs`.

Raw last-position cosine of each candidate against the f32 Reference oracle, all
three fixtures, both checkpoints:

| fixture | 35B strict | 35B mm | 27B strict | 27B mm |
|---|---|---|---|---|
| code-short | 0.999999861 | 0.999539782 | 1.000000000 | 0.999999806 |
| text-mixed | 0.999983987 | 0.999723867 | 1.000000000 | 0.999999765 |
| long-mixed | 0.999894418 | 0.999862836 | 1.000000000 | 0.999993294 |

Top-1 matched the Reference on every cell, top-5 overlap 5/5 on every cell. The
candidate/reference L2-norm ratio stayed in `[0.996937, 1.003992]`.

**Floors set from this table** (`tests/parity.rs`):

| constant | value | derivation |
|---|---|---|
| `COS_MIN_STRICT` | `0.9998` | ~1e-4 under the worst achieved 0.999894 (35B long-mixed) |
| `COS_MIN_MM` | `0.999` | ~5.4e-4 under the worst achieved 0.999540 (35B code-short), ~1.7x the observed 0.99954..0.99986 spread |

Both are an order of magnitude tighter than laguna's (0.9955 / 0.985): these kernels
track the oracle much more closely on this architecture, largely because the Qwen
Q4_K_M mix keeps attention, ssm and shared-expert weights at q8_0 rather than pushing
everything to q4_K.

**The 27B column is near-vacuous for STRICT by construction.** The dense model has no
routed experts, so `--moe-impl reference` and `--moe-impl fused` run the same
`DenseMlp`, and the strict env pins everything else classic on both sides — the
bitwise 1.000000000 confirms determinism, not expert-kernel fidelity. The 27B's real
signal is the mm tier (f16 attention path + fused glue) and the decode/ppl tiers.

**Decode tier, 64 forced-replay steps per fixture:**

| fixture | 35B agreements | 35B excused | 27B agreements | 27B excused |
|---|---|---|---|---|
| code-short | 63/64 | 1 (candidate 3555 vs reference 36497, 0.0040 logit below top1) | 64/64 | 0 |
| text-mixed | 62/64 | 2 (0.5567 and 0.2606 below top1) | 64/64 | 0 |
| long-mixed | 64/64 | 0 | 64/64 | 0 |

Zero non-excused mismatches anywhere. Worst per-step candidate/reference L2 deviation
across the 35B's three fixtures: **1.0211**.

Two notes on the inherited `_Q8` widened bands, which fire on every Qwen candidate
(`attn_decode == "q8"`). `NEAR_TIE_MARGIN_Q8 = 1.0` is load-bearing: text-mixed step
15 excused at 0.5567 and would have hard-failed at the standard 0.5. `NORM_RATIO_MAX_Q8
= 1.5` is not: the measured worst deviation is 1.0211, so the band has ~24x more
headroom than the data needs. Neither was re-derived here — see the TODO.md ledger
item.

**Perplexity tier, 4218-token corpus (4217 scored), all runs `nonfinite == 0`.** The
candidate's DeltaNet path is called out because it moved the number:

| checkpoint | candidate delta path | reference NLL | candidate NLL | signed delta |
|---|---|---|---|---|
| 35B-A3B | classic (reference scan) | 1.693659 | 1.694170 | +0.000511 |
| 35B-A3B | fused | 1.693659 | 1.694450 | +0.000791 |
| 27B | classic (reference scan) | 1.747872 | 1.748093 | +0.000221 |
| 27B | fused | 1.747872 | 1.748201 | +0.000330 |

**The sign is the finding, not the magnitude.** The candidate is worse — higher NLL —
in all four measurements, across two architectures and two different candidate
implementations. This is a systematic bias, not symmetric rounding noise, and it is
what a scale-sensitive instrument is supposed to expose. Switching the delta path from
the reference scan to the fused kernels widened the gap by **+55% on the 35B and +49%
on the 27B** — proportionally the same on both models, which is what makes it credible
as a real fidelity cost of the fused scan rather than run-to-run variation. Everything
else about the two candidates was identical, so the attribution is clean.

**`PPL_NLL_DELTA_MAX` stays at 0.002, anchored to the REFERENCE-SCAN baseline.** The
recipe `max(3 x |measured|, 0.002)` was applied once, to the classic-scan measurement
(`max(3 x 0.000511, 0.002)` = 0.002, the floor binding). Re-applying it to the fused
measurement would give `3 x 0.000791` = 0.00237 and widen the bound — but that fits the
bound to the change under test, and a bound re-fitted to each new implementation
ratchets outward forever and catches nothing. The recipe is a one-time floor-SETTING
heuristic against the oracle, not an invariant to maintain against the candidate.

So the constant deliberately no longer reproduces from `3 x measured`, and that is the
correct state: it is now a TIGHTER bound than the recipe would give, which makes it
more sensitive, and the fused path still clears it with 2.5x headroom. Widening it
later requires evidence that the increase is benign — which perplexity alone cannot
show, so corroborate with greedy agreement and the cosine tiers before touching it.

**Trip-wire for future kernel work:** the fused scan sat at 0.000791 on the 35B
through 2026-08-30, when the FFN-glue levers (the L2 fold and the shexp gemm; see the
re-pass record in §1) moved the shipped path to 0.001179 — the budget is now shared,
not the scan's alone. A further ~2x rise fails the gate. Read that as the instrument working; the cosine
tiers are much less sensitive here (the 35B mm cosine actually *improved* with the
fused scan, 0.999540 → 0.999631), so perplexity is the number to watch.

Runtime, for planning a gate run. The expensive half is the Reference oracle, and it
is cached: a COLD four-tier run (every reference generated) is 10-15 min per
checkpoint — the 35B ppl reference pass alone is 3.3 min, and each decode reference is
~80 s. A WARM run reuses every reference and only regenerates the candidates, which is
**42 s for the 35B and 2.0 min for the 27B** across all six graded tiers. That is the
number that matters, because it is what re-gating a model-math change actually costs.
`--regen-ref` forces the cold path.


Re-calibrate whenever the anchor checkpoint, its quant mix, or the oracle pin
changes. The floors are global constants in `tests/parity.rs` applied to whatever
file is gated — per-checkpoint applicability is enforced by THIS procedure, not by
code.

## Raw greedy oracle

`llama-cli -st -no-cnv` APPLIES THE CHAT TEMPLATE. On these checkpoints its output
opens with the Qwen thinking block (`[Start thinking]`), so `llama-cli.txt` is a
chat-wrapped continuation, not a raw-completion oracle, and it will "diverge" at
token 1 against a raw run. For raw greedy parity use `llama-server /completion` with
a token-id ARRAY as the prompt (no template, no tokenizer):

```bash
reference/llama.cpp/build/bin/llama-server -m "$(bun scripts/hf.ts model)" -ngl 999 -c 4096
curl -s localhost:8080/completion -d '{
  "prompt": [727, 73111, 1393, …], "n_predict": 64, "temperature": 0, "top_k": 1
}'
```

Force `top_k: 1` (or ignore the emitted tokens and read the argmax from `n_probs`
logprobs): a `temperature: 0` request has historically still dist-sampled the emitted
token on some builds.

## Perplexity gate

Greedy agreement catches token flips but is blind to how the fused path reshapes the
*distribution*. The perplexity-delta bound over a frozen held-out corpus is the
scale-sensitive complement: mean next-token NLL of the Fused runner against the
Reference oracle on the identical corpus, failing if they drift past the frozen
bound.

**Corpus** (`tests/fixtures/ppl-corpus.txt`, attribution in
`ppl-corpus-README.md`): the head of the WikiText-2 raw *test* split — held out (not
the parity prompts), mixed-register prose, truncated at a paragraph boundary.
**4218 tokens under the Qwen tokenizer** (`add_special_tokens=false`, nothing
prepended — the vocabulary has no BOS), 4217 scored.

**Protocol** (identical on both runners, so protocol quirks cancel in the delta): one
continuous chunked-prefill pass, 512-token chunks, positions continuous, KV cache
fresh at the start and never reset between chunks. At every position `p`,
`log_softmax(logits[p])[tokens[p+1]]` in f64 with a stable logsumexp;
`mean_NLL = -mean(logprob)`.

**Gate** (`ppl_parity`): enforces runner provenance on both sides, zero non-finite
logprobs, identical scored token streams (count + FNV `token_hash` + full ids), then
`|mean_NLL(fused) - mean_NLL(reference)| <= PPL_NLL_DELTA_MAX`.

The reference dump is a keepable artifact: the blessed copy is
`tests/fixtures/reference-ppl-<basename>.json` per checkpoint, so a routine check
only regenerates the fused side. Resizing or regenerating the corpus invalidates both
the fixture and the frozen bound — recalibrate.

## The Qwen3 dense track

Everything above grades a GGUF checkpoint against llama.cpp on the identical file. Dense
Qwen3-4B is neither GGUF nor hybrid, so it gets its own track rather than an arm of the
existing one. Architecture and bars: [qwen3-dense.md](qwen3-dense.md). As of 2026-09-07
every stage has run at least once and every stage passes under bars decided the same
day, stated at the end of this section.

**Tokenizer round trip.** `tests/fixtures/qwen3-prompts.json` holds 20 prompts (longest
3890 tokens) with ids from `llama-tokenize --ids --no-bos` on
`unsloth/Qwen3-4B-GGUF/Qwen3-4B-BF16.gguf`, generated by `bun scripts/qwen3-fixtures.ts`.
The test asserts xwen's ids equal the oracle's and that `decode(ids)` returns the text.
It runs under `cargo test`, CPU-only, and self-skips when the HF cache has no Qwen3
tokenizer. Valid only for NFC input, which the generator enforces (decisions.md "The HF
tokenizer normalizes to NFC").

**Chat template.** `bun scripts/verify_chat_template_qwen3.ts` starts its own
`llama-server --jinja -ngl 0`, posts to `/apply-template` and compares byte for byte:
16/16 on 2026-09-06 and still 16/16 after the model-opened-thinking work, 12 base-dialect
cases and 4 Instruct. Two branches the endpoint cannot reach, because llama-server
preprocesses the conversation before the template sees it: a conversation ending in an
assistant message is treated as a prefill, and assistant content holding an inline
`<think>` block is eaten by the server's own reasoning parser. Both are covered by named
tests in `src/chat.rs` against the vendored jinja instead.

### The Stage 1 oracle

`scripts/llama-logits-all.cpp`, built by `scripts/build-llamacpp.sh` beside the other
oracle binaries, links libllama and decodes an id file with `batch.logits[i]` set on
every token, streaming raw f32 `[n_tokens, n_vocab]` to disk. Neither existing oracle
gives per-position logits: eval-callback computes them for the last position only, and
`--kl-divergence-base` is uint16-compressed with a 16-logit floor. A JSON sidecar records
backend, `n_gpu_layers`, KV types, batch geometry, flash-attn, threads, the GGUF sha256
and the llama.cpp commit, plus llama.cpp's own `load_tensors:` lines, since no public API
reports which devices a loaded model actually used. `bun scripts/qwen3-ref-logits.ts`
drives it over the fixture prompts into a manifest and asserts each output's size. The
20-prompt CPU run took 55.6 s and produced 3.83 GB.

```
bash scripts/build-llamacpp.sh          # builds llama-logits-all with the rest
bun scripts/qwen3-ref-logits.ts --out-dir /tmp/qwen3-ref-logits-cpu   --n-gpu-layers 0
bun scripts/qwen3-ref-logits.ts --out-dir /tmp/qwen3-ref-logits-metal --n-gpu-layers 99
```

Both arms exist and both are graded against, because they are not the same computation.
llama.cpp's CPU path narrows F32 activations to BF16 before every BF16 matmul: the type
traits set `vec_dot_type = GGML_TYPE_BF16`, `ggml_compute_forward_mul_mat` converts src1
through `from_float` whenever the types differ, and the llamafile fast path has no ARM
branch, so it declines and the narrowing always runs. The Metal path keeps F32
activations against BF16 weights, which is what xwen does, so the Metal arm is the closer
reference. KV type f16 on both sides. How far apart the two arms are is measured below,
and it turned out to be the most important number in the track.

### Running the three gates

Stage 1, the full-vocabulary logits, `#[ignore]` and env-keyed:

```
XWEN_QWEN3_PARITY_DIR=/tmp/qwen3-ref-logits-metal \
  cargo test --release --test qwen3_parity -- --ignored --nocapture
```

`--nocapture` is load bearing: the per-prompt table prints on a pass too, and cargo
swallows a passing test's stdout. A failure repeats the table inside the panic. Cheap
subset, prompts 8, 11 and 10 being 1, 8 and 16 tokens:
`XWEN_QWEN3_PARITY_ONLY=8,10,11`.

| variable | meaning |
| --- | --- |
| `XWEN_QWEN3_PARITY_DIR` | required, the oracle directory (manifest plus `prompt-N.f32` and `.json`) |
| `XWEN_QWEN3_DIR` | a safetensors directory, or the `config.json` in one. Unset resolves the cached `Qwen/Qwen3-4B` OFFLINE; a cache miss errors naming `xwen fetch` and never downloads |
| `XWEN_QWEN3_ENTRY` | registry entry as a `--model` alias, default `qwen3-4b`; it is what tells the loader where the tokenizer is and which planes may be zero-filled |
| `XWEN_QWEN3_PARITY_ONLY` | comma-separated manifest indices |
| `XWEN_QWEN3_PARITY_VERIFY_SHA=1` | re-hash each `.f32` against the manifest digest, off by default (reads several GB) |
| `XWEN_QWEN3_PARITY_CHUNK` | prefill chunk, default 512; changes peak host allocation only |
| `XWEN_QWEN3_PARITY_MAX_CTX` | default is the longest selected prompt; a lower value is refused, the gate never truncates |
| `XWEN_QWEN3_PARITY_LIST` | how many failing positions the panic spells out, default 50 |

Stage 2, the encoder hidden states:

```
XWEN_ZIMAGE_REF_DIR=/tmp/zimage-ref \
  cargo test --release --test qwen3_encoder -- --ignored --nocapture
```

`XWEN_ZIMAGE_DIR` overrides the `text_encoder/` directory (default the entry's cached
snapshot), `XWEN_ZIMAGE_ONLY` selects prompt indices, `XWEN_ZIMAGE_VERIFY_SHA=1` checks
each dump against the fixture digest. The gate is ordered and stops at the first failing
step, because a later step's number would be meaningless: rendered string byte-equal,
then ids after the 512 truncation, then `encode(ids, 35)` against the fp32 reference. It
loads through `load_encoder`, the entry that accepts an encode-only set, since the LM load
refuses the Z-Image zero-filled planes.

Stages 3 and 4, the Z-Image transformer and the decoded image, need no environment
variable and no dump directory: the fixture is committed.

```
cargo test --release --test zimage_parity -- --ignored --nocapture
```

One pipeline load and 13-14 s. It grades every case directory under
`tests/fixtures/zimage-transformer/`, gates the step-0 velocity (cosine >= 0.998, mean
relative error <= 0.04, two wrong-graph brackets asserted outside the bar every run) and
the VAE alone (the reference latent through xwen's decoder, PSNR >= 60 dB), and reports the
final latent and the image PSNR after eight steps. `XWEN_ZIMAGE_DIR` here points at the
snapshot ROOT, not `text_encoder/`, because the encoder is not loaded: both inputs come
from the fixture. Regenerating the fixture, or adding a case at another size, is
`scripts/zimage-ref-dump.py --stage transformer --dtype fp32` then `--dtype bf16` in the
Stage 2 venv plus `diffusers accelerate` (its header has the lines), about two minutes.
The same comparison by hand is `xwen image --latents <case>/latents0.safetensors
--cap-feats <case>/cap_feats.safetensors --dump <dir>` (docs/zimage.md "The transformer
reference dump, Stages 3 and 4"). Two bisect arms run the gate on different code.
`XWEN_ZIMAGE_ATTN` names three of them since 2026-09-08: `flash` (unset, the shipped
`ops::flash_attn_bidirectional`), `fused` (candle's Metal SDPA, the default before that
date) and `basic` (an explicit matmul chain). And `XWEN_ZIMAGE_LINEAR=candle` swaps
xwen's tensor gemm and its f32 activation stream for candle's gemm over bf16 activations,
which is where the pre-2026-09-07 velocity figures came from.

### Image-edit reference

Generate the img2img and inpaint reference with the existing manual venv, then
run the Rust gate. Both pipelines read saved posterior and diffusion noise, so
the comparison does not assume torch and Rust share an RNG.

```bash
/tmp/zimage-venv/bin/python scripts/zimage-ref-dump.py --stage edits --out-dir /tmp/xwen-image-control-ref
XWEN_IMAGE_EDIT_REF=/tmp/xwen-image-control-ref/edits cargo test --release --test zimage_edits -- --ignored --nocapture
```

The VAE encoding gate requires cosine >= 0.99999 and mean relative error < 0.001.
The first velocity uses the existing transformer bars, cosine >= 0.998 and mean
relative error <= 0.04. Final latent differences are reported; preserved image
pixels must match the source exactly. Strength 0.6 at eight steps must start at
index 3 and run five steps. [The record](records/zimage-img2img.md) holds results
and the boundary between reference behavior and pixel compositing.

### Adapter and ControlNet references

The adapter fixture uses diffusers' actual load/set/fuse APIs. The control fixture
imports the checkpoint author's SHA-pinned VideoX-Fun modules; a diffusers control
dump is not interchangeable because it omits the generator's refiner injections.
The manual reference environment and checkpoint revisions are recorded in the
[adapter](records/zimage-lora.md) and [control](records/zimage-controlnet.md) records.

```bash
/tmp/zimage-venv/bin/python scripts/zimage-ref-dump.py --stage lora --lora-file "$adapter_file" --lora-weight 0.8 --out-dir /tmp/xwen-image-control-ref
XWEN_LORA_REF=/tmp/xwen-image-control-ref/lora cargo test --release --test zimage_lora -- --ignored --nocapture
/tmp/zimage-venv/bin/python scripts/zimage-ref-dump.py --stage control --author-source /tmp/xwen-videox-author --control-file "$control_file" --control-image "$control_image" --out-dir /tmp/xwen-image-control-ref
XWEN_CONTROLNET_FILE="$control_file" XWEN_CONTROL_REF=/tmp/xwen-image-control-ref/control cargo test --release --test zimage_control -- --ignored --nocapture
```

Set `adapter_file`, `control_file` and `control_image` to existing files. Run full
and lite in separate output directories. Both tests apply the existing first-velocity
bar (cosine >= 0.998, mean relative error <= 0.04). The adapter test also compares a
merged plane and its delta. Control applies the VAE decode bar (PSNR >= 60 dB), compares the
33-channel context, covers plain and trained inpaint, and requires zero-scale velocity
to match base exactly. Final latent and generated-image differences are reported under
the same policy as the original image gate; they are not substituted for local graph
checks. CPU tests pin the schedule, mask restoration, control window and residual
recurrence separately.

Decode consistency, which needs no oracle at all:

```
cargo test --release --test qwen3_consistency -- --ignored --nocapture
```

It teacher-forces the same ids at chunks 1, 7, 8, 9 and 16 against one single-pass
prefill, on the fused arm and then again under `XWEN_QWEN3_ATTN=sdpa`, and also compares
the two attention arms directly. All-position prefill never exercises the one-token sdpa
path or the gemv below 8 rows, so this is where the gemv-versus-gemm split shows, and it
does: the whole spread is chunks 1/7/8, the gemv path with f32 activations, against 9/16
and the single pass, which are the tensor gemm with activations staged to half. Numbers
in [records/qwen3-dense.md](records/qwen3-dense.md). The bar is 0.2 max-abs with an
identical argmax at every position (`XWEN_QWEN3_CONSISTENCY_MAX_ABS` overrides it,
`XWEN_QWEN3_DIR` the checkpoint). It tabulates every comparison before asserting, so one
run reports all of them rather than stopping at the first failure.

**Running the suite honestly on this machine.** A great many tests read the real
checkpoints and self-skip when the HF cache lacks them, which means a green run can mean
they did not execute. `crate::test_support` routes every one of those skips through one
place, printing a SKIPPED line naming the file and the fetch that would supply it, and
`XWEN_REQUIRE_HF_CACHE=1` turns every skip into a failure. Use it when a green run has to
mean the cache-backed paths really ran:

```
XWEN_REQUIRE_HF_CACHE=1 cargo test --release
```

Track A bisection is implemented and source-verified: `scripts/parity.ts --arch qwen3`
(and `scripts/ref-dump.sh --arch qwen3`, which also switches the fixture file) maps our
taps onto `qwen3.cpp`'s as the identity plus the pre-o_proj `kqv_out-{il}`, and skips
`attn_o_proj`. The deciding fact, read in the source rather than inferred: in
`llm_graph_context::build_attn`, `cb(cur, "kqv_out", il)` fires on the output of
`build_attn_mha`, BEFORE `build_lora_mm(wo, ...)`, and the only cb after `wo` is
commented out. llama.cpp never names the post-o_proj value on this architecture, so our
`attn_o_proj` tap has no counterpart and must be skipped rather than matched.

### What the gates measured, 2026-09-07

`pmset -g` read `lowpowermode 2`; no high-power claim is made.

Stage 2 passes: minimum cosine 0.99999449 and maximum relative error 0.00388 over
positions 1 and up, position 0 at 0.99999955 and 0.00089, all twelve rendered templates
and id sequences byte-equal first. For scale, the pipeline's own bf16 execution scores
0.99960 and 0.03236 against the same reference, and the bf16 output cast alone accounts
for 0.003784 of xwen's 0.00388.

Stage 1 over all 20 prompts, 6307 positions:

| arm | pooled max-abs | argmax | pooled top-5 |
| --- | --- | --- | --- |
| xwen vs the CPU oracle | 0.379 | 6300/6307 | 99.9176% |
| xwen vs the Metal oracle | 0.222 | 6304/6307 | 99.9239% |
| the CPU oracle vs the Metal oracle | 0.358 | 6303/6307 | 99.9239% |

Every argmax flip on every arm is inside the 2e-2 near-tie band. Error does not grow with
position: per prompt the max-abs runs 1.8e-5 at 1 token, 6.3e-3 at 8, 9.6e-3 at 16,
2.5e-2 at 53, 7.3e-2 at 199, 5.3e-2 at 610 and 0.222 at 3890, and within the 3890-token
prompt the failing fraction is about 7% in every position bucket with a median of 2.3e-2,
the outliers at positions 853 and 1084 being isolated. One ablation against the Metal oracle
on six prompts holds: `XWEN_ATTN_MM_CLASSIC=1` is worse (pooled 0.337 against 0.222), so
the tensor gemm is the more accurate path here. The earlier `XWEN_QWEN3_ATTN=sdpa`
ablation was withdrawn as vacuous (both arms were candle's steel kernel, which
`flash.metal` is a copy of); the arm is a real f32 chain since 30995b9 and the ablation
against it ran 2026-09-07 over all 20 prompts against the Metal oracle:

| arm vs the Metal oracle | pooled max-abs | argmax | near-tie flips | pooled top-5 |
| --- | --- | --- | --- | --- |
| fused (shipped: flash kernel, f16 cache, f16 vector sdpa) | 0.222 | 6304/6307 | 3 | 99.9239% |
| `sdpa` (f32 Q·Kᵀ, softmax and ·V over the f32 cache) | 0.309 | 6303/6307 | 4 | 99.9556% |

Neither dominates. The f32 arm reads lower on most short prompts (corpus-middle 0.052
against 0.073, code-short 0.020 against 0.025) and higher on the two long ones
(bench-decode-630 0.229 against 0.121, bench-prefill-4k 0.309 against 0.222), which is
the oracle's own arithmetic showing: `llama-logits-all` ran with `type_k`/`type_v` f16
and flash attention, so the fused arm shares its cache precision and its kernel lineage,
and the difference grows where the cache is long. The attention kernel is not a source of
systematic error; both arms sit inside the oracle's backend spread and every flip on
both is a near tie.

Decode consistency, tabulated on both arms 2026-09-07 (three prompts, 862 positions per
arm): every chunking agrees on the argmax at every position; the gemv chunkings 1/7/8
peak at 0.149 (fused) and 0.187 (`sdpa`) at position 76 of corpus-middle, the gemm
chunkings 9/16 at 0.021 and 0.051, and the two arms against each other at 0.028.

**The bars, decided 2026-09-07.** Stage 1 gates two things: pooled top-5 at 99.9%, and
argmax as "no flip outside the near-tie band", a flip the reference itself decided by
less than 2e-2 being counted and printed but not failed. Max-abs is reported against the
oracle's own CPU-versus-Metal spread, 0.358 (`metrics::ORACLE_BACKEND_SPREAD` in the
test, re-measured when the fixtures or the llama.cpp pin change), and is not gated. The
consistency bar is 0.2 max-abs with an identical argmax. Under them both Stage 1 arms
pass (Metal: 0 hard flips, 99.9239%, max-abs inside the spread; CPU: 0 hard flips,
99.9176%, max-abs 0.379 above the spread and printed as such) and consistency passes.
What the bar does not certify is stated once, in [qwen3-dense.md](qwen3-dense.md): a
systematic error under 0.358 that leaves the top-5 set and every decided argmax alone
would pass it. Decision paragraph in
[decisions/ground-truth-and-parity.md](decisions/ground-truth-and-parity.md), the
argument in [records/qwen3-dense.md](records/qwen3-dense.md).

## The Flint track

Flint is GGUF like the Qwen checkpoints, but the main oracle pin predates it, so its oracle
is a second checkout, `reference/llama.cpp-flint` at a37cc461 (the Flint merge), and its
gate grades per-position logits the way the Qwen3 track's Stage 1 does. Decisions and the
argument for the bars: [decisions/flint.md](decisions/flint.md); the numbers and the
brackets: [records/flint-correctness.md](records/flint-correctness.md).

**The oracle build.** `just init` fetches both submodules. This llama.cpp revision only
builds the server and cli with `LLAMA_UI_GZIP=OFF`, which the script passes:

```
bash scripts/build-llamacpp.sh reference/llama.cpp-flint
```

Every Flint script defaults to `reference/llama.cpp-flint/build/bin` and
`XWEN_LLAMACPP_BIN` overrides it. `scripts/ref-dump.sh --arch flint` runs eval-callback
against it for per-layer taps; the `flint` tap table in `scripts/parity.ts` maps every
tap by name except `attn_o_proj`, which has no match.

**Tokenizer and template.** `bun scripts/flint-fixtures.ts` regenerates
`tests/fixtures/flint-prompts.json` (25 prompts) from `llama-tokenize`, and
`src/tokenizer.rs` asserts the embedded tokenizer reproduces every id. Flint's tokenizer
has no normalizer, so the fixtures are valid for any input. `bun
scripts/verify_chat_template_flint.ts` checks `tests/fixtures/flint-chat.json` (14
conversations) byte for byte through llama-server's `/apply-template`, on the GGUF's own
template and on the vendored copy. The developer-turn case is marked `template_only` and
skipped there, because llama-server rewrites `developer` to `system` before the template
runs; `src/chat.rs` grades it against the jinja.

**The logits gate.** The fixture `tests/fixtures/flint-parity.json` holds llama.cpp
Metal's top-10 ids and logits at every position of seven prompts, 2562 positions, and
records its backend; the test refuses a fixture not made on Metal. Regenerate with:

```
bun scripts/flint-ref-logits.ts --out-dir /tmp/flint-ref-metal
XWEN_REQUIRE_HF_CACHE=1 cargo test --release --test flint_parity -- --ignored --nocapture
```

The script defaults to `--n-gpu-layers 99`. The gate prefills every prompt at chunk 512
and at the shipped 2048, then prefills one prompt to 300 and decodes it one token at a
time to 602, across the 513-slot ring. Pooled bars, argmax / top-5 / mean |Δlogit|:

| bar | argmax | top-5 | mean | measured |
| --- | --- | --- | --- | --- |
| acceptance | ≥ 0.88 | ≥ 0.85 | ≤ 0.65 | |
| regression, prefill | ≥ 0.955 | ≥ 0.93 | ≤ 0.26 | 0.9696 / 0.9461 / 0.2163 at 512, 0.9711 / 0.9461 / 0.2140 at 2048 (2026-10-26) |
| regression, decode | ≥ 0.92 | ≥ 0.90 | ≤ 0.30 | 0.9485 / 0.9219 / 0.2366 (2026-10-26) |
| worst 64-position window | ≥ 0.82 | ≥ 0.82 | ≤ 0.75 | 0.922 / 0.894 / 0.638 prefill, 0.891 / 0.866 / 0.445 decode (2026-10-25) |

The acceptance bar is llama.cpp CPU against Metal on the same fixture (0.907 / 0.863 /
0.613): a bar tighter than the oracle's own backends would grade the backend. Three wrong
graphs run over every prompt through `XwenModel::load_flint_wrong_graph`. Sinks dropped
and rope on every layer must fail every bar, and do by a wide margin. A window one short
(512) is reported and not asserted, because it reads argmax 0.97, inside the noise. Since
the kernel arc (2026-10-26) the brackets read argmax 0.029 with sinks dropped and 0.42
with rope everywhere. The window is held exactly by
`flint::attention::tests::the_sliding_ring_attends_exactly_the_window` (the reference arm
on the CPU) and its `_on_metal` twin (both arms), which drive the ring, the mask and the
shipped `visibility()` helper against the definition at 1e-5 and assert they see 512.
The production arm takes no mask, so the helper is the only place the window lives. Per-prompt lines that print `regress FAIL` on short prompts are informational; only
the pooled lines gate. `XWEN_FLINT_PARITY_QUICK=<n>` scores the first `n` prompts for
bisecting and never passes.

**Chunk invariance.** `tests/flint_chunks.rs` runs a 2200-token prompt once in one chunk
and again under single rows, 7, 512, 513, 514 and 2048, and one-token decode from 400,
grading the hidden states from `attn_norm-0` to `ffn_norm-2` by worst per-position
relative L2. Multi-row schedules are held to 4e-3 (worst measured 1.7e-3). Single-row
schedules get 3e-3 through `ffn_norm-0` and 0.35 after it: a single row runs the exact
gemv where the one-shot run's matmul stages weights as f16, a 2-4% per-layer gap on this
model. Past the first router nothing is chunk-invariant even on the f32 path, so the test
stops there.

```
XWEN_REQUIRE_HF_CACHE=1 cargo test --release --test flint_chunks -- --ignored --nocapture
```

**The kernel arc's oracle.** `XWEN_FLINT_ATTN=reference` runs the frozen f32 attention
with the sink column; the production arm is what a kernel replaces, and a kernel is graded
against the reference on captured activations before it is graded end to end here.

## The Qwen4 track

Qwen4-35B-A3B runs on the `qwen4exp` graph, so like Flash-Next it cannot run the tap
harness and is graded by forced replay and by per-position logits. Its file stores merged
tensors and a `qwen4` pre-tokenizer that neither older pin reads, so its oracle is a
third checkout, `reference/llama.cpp-qwen4` at aace1f5. Decisions:
[decisions/qwen4.md](decisions/qwen4.md); the tables and the oracle diff:
[records/qwen4-35b-correctness.md](records/qwen4-35b-correctness.md).

**The oracle build.** `just init` fetches all three submodules.

```
bash scripts/build-llamacpp.sh reference/llama.cpp-qwen4
```

**Tokenizer and template.** `bun scripts/qwen4-fixtures.ts` regenerates
`tests/fixtures/qwen4-prompts.json` (25 prompts, the longest 3851 tokens) from
`llama-tokenize`, and `src/tokenizer.rs` asserts the embedded tokenizer reproduces every
id. llama.cpp refuses a split shard without its siblings, so the script copies the
metadata shard with its `split.*` keys renamed. This tokenizer has no normalizer, so the
fixtures are valid for any input. `bun scripts/verify_chat_template_qwen4.ts` checks
`tests/fixtures/qwen4-chat.json` (42 conversations, five of which must raise) against
the upstream Jinja template, rendered by `scripts/llama-jinja-render.cpp`, a small
harness over llama.cpp's `common/jinja` that the script compiles on first use, because
llama-server cannot load a vocab-only file. `XWEN_LLAMACPP_QWEN4` names the checkout and
`XWEN_JINJA_RENDER` the built harness.

**Per-position logits.** The same ids go to both sides and a comparison script reads
argmax agreement, hard mismatches (the oracle's margin over xwen's pick above 1.0 logit)
and KL:

```
target/release/logits-dump --model qwen4-35b --moe-impl fused --all-positions \
  --ids <ids file> --out <prefix>.xwen
reference/llama.cpp-qwen4/build/bin/llama-logits-all --model <shard 1> \
  --ids <ids file> --out <prefix>.oracle -ngl 999
bun scripts/qwen4-logits-compare.ts <prefix>.oracle <prefix>.xwen --split 2048
```

The first prefix is the reference side. `--split 2048` reports the positions below the
indexer's budget and the ones above it as two rows; without it there is one row. The
script reads the dumps a row at a time, a 3851-token dump being 3.8 GB a side. For the
witness row run `llama-logits-all` again with `-ngl 0` into `<prefix>.oraclecpu` and
compare the two oracle dumps. A perf lever re-runs this beside the replay gate.

The bar is the Flint one: at least as close to llama.cpp Metal as llama.cpp's own CPU
backend is on the same ids. Measured 2026-12-07, hard meaning a mismatch past a 1.0 logit
margin:

| ids | range | positions | pair | argmax agree | hard | mean KL |
| --- | --- | --- | --- | --- | --- | --- |
| long-mixed | all | 612 | oracle vs xwen | 589 | 0 | 0.0106 |
| long-mixed | all | 612 | oracle Metal vs CPU | 574 | 2 | 0.0207 |
| bench-prefill-4k | 0..2048 | 2048 | oracle vs xwen | 1980 | 0 | 0.0060 |
| bench-prefill-4k | 2048..3851 | 1803 | oracle vs xwen | 1743 | 1 | 0.0070 |
| bench-prefill-4k | 0..2048 | 2048 | oracle Metal vs CPU | 1952 | 0 | 0.0155 |
| bench-prefill-4k | 2048..3851 | 1803 | oracle Metal vs CPU | 1713 | 3 | 0.0161 |

The second fixture is the one that crosses the indexer's 2048-token budget, where block
selection starts deciding something, and xwen is as close above it as below. The same
rows at `XWEN_PREFILL_CHUNK=512` and `256` and on the forced sparse-tile route
(`XWEN_QSA_SPARSE_MIN_KV=2048`) are in the record, with a 189-id prompt carrying the
audio specials 248070-248076. These comparisons are a hand run. The comparison script is
`scripts/qwen4-logits-compare.ts` since the perf baseline; the dumps are scratch and not
in the tree, and nothing asserts on the script's output, so the committed gate is the
replay below.

**The chunk on this checkpoint since ff87aa3.** An official Qwen4-35B-A3B prefills in
4096-token chunks while its cache holds at most 16,384 tokens, so the command above
dumps the 3851-token prompt in one forward where it used to take two. `logits-dump`
reads the logits back in 2048-row slices, and its sidecar key `prefill_chunk` is the
configured width: 4096 by default here, the pinned value under `XWEN_PREFILL_CHUNK`, the
architecture's on every other file. It is the width a prefill from position 0 starts
with and not a per-prompt fact. A reference dumped before ff87aa3 says 2048 and compares
equal to the bit at 3851 and at 16,415 tokens. The replay gate prefills each fixture in
one forward, so it never runs a chunk walk and these dumps are what cover the wide chunk
([record](records/qwen4-35b-prefill-round2.md)).

**Which control arms are real.** On this checkpoint `XWEN_QSA_CLASSIC=1` and
`XWEN_QSA_HOST_MASK=1` are bit-identical to the default, and so is
`XWEN_PREFILL_CHUNK=512` at 3851 tokens and `XWEN_MV_EXT_CLASSIC=1` at one-token
decode. An A/B against any of them compares a path with itself. The arms that are
different code are `XWEN_QSA_SPARSE_MIN_KV=2048` at prefill and `XWEN_ATTN_F32`,
`XWEN_ATTN_DEQUANT`, `XWEN_DELTA_CLASSIC`, `XWEN_MV_CLASSIC` and `XWEN_HC_CLASSIC` at
decode.

Two more since 2d8529a. `XWEN_MOE_ROUTER_SORT_CLASSIC=1` is bit-identical to the default
on every checkpoint, by the router kernel's contract, so it joins the first list: it is a
timing arm and proves nothing about output. `XWEN_MV_ID_Q8_ROWS_CLASSIC=1` is different
code at decode on this checkpoint, and with it set 128 greedy steps match the 4597170
binary to the bit ([record](records/qwen4-35b-decode-kernels.md)).

One more since 03325f1, and it changes what the gate's control arm covers.
`XWEN_ATTN_TENSOR_CLASSIC=1` is different code at PREFILL on this checkpoint: it keeps
full attention on candle's steel kernel where the default runs the tensor kernel of
`flash_tc.metal`. `XWEN_ATTN_F32=1`, the control the gate command below names, widens
the attention projection weights and does not close that route, so the control arm of
that command runs the same prefill attention kernel as the candidate and is a control
for the projections only. The control that covers the kernel is

```
bun scripts/flashnext-replay.ts --model qwen4-35b --control XWEN_ATTN_TENSOR_CLASSIC=1
```

and a change to prefill attention runs both. Both passed on 03325f1 with the same
counts, 25 against 23. Two limits on what either says about this kernel: the graded
steps are one-row decodes, so the kernel is graded through the prefilled cache alone,
and the fixtures are too short to reach the sparse tiles. The direct grade is the
per-position dump at 3851 tokens, with `XWEN_QSA_SPARSE_MIN_KV=2048` as the tiles arm.
On that dump the default reads one hard position, 2400, which the steel arm reads hard
too (decisions.md "The tensor prefill attention ships as the default with one hard dump
position"). Mean KL on the dump does not rank attention kernels: the oracle is 0.0074
and 0.0097 from itself with its tensor kernels off (decisions.md "Mean KL against the
Metal oracle does not rank kernels on Qwen4-35B-A3B"). The dump's `attn_prefill` key
says which kernel ran, from call counters: `tensor`, `steel`, `mixed`, or `none` on a
one-token dump ([record](records/qwen4-35b-prefill-attention.md)).

Three more since 61c4c81 and 96e45e7. `XWEN_HC_BF16_SPLIT_CLASSIC=1` is different code
at PREFILL on this checkpoint: the 41 BF16 hyper-connection gates run candle's f32
matmul where the default runs the split-activation gemm of `bf16_split.metal`. It is
bounded and not bitwise, and with it set the 3851-token dump matches 03325f1 to the bit
at every position. `XWEN_ATTN_QG_SPLIT_CLASSIC=1` and `XWEN_MOE_SHEXP_ADD_CLASSIC=1`
are bit-identical to the default on every checkpoint, so they join the first list:
timing arms that prove nothing about output. The dump says which ran: `hc_bf16` reads
`split`, and `attn_qg_split` and `moe_shexp_add` read `fused`, `classic`, `mixed` or
`none`, from counters ([record](records/qwen4-35b-prefill-gemm-and-folds.md)).

One more since 652e873. `XWEN_HC_WRITE_NORM_CLASSIC=1` keeps the prefill carrier
write-back and the next gate's norm as two launches. It is bit-identical to the default
at every position, on this checkpoint and on Flash-Next, so it joins the first list. The
dump key `hc_write_norm` counts every multi-row write-back, the plain ones included, and
reads `mixed f/t` by default on a file with a PLE layer, the write ahead of that layer
never folding: `mixed 158/160` at 3851 tokens here, `mixed 95/96` on Flash-Next at 600
([record](records/qwen4-35b-prefill-hc-write-norm.md)).

And one since 354a75e. `XWEN_HC_UP_MIX_CLASSIC=1` keeps the prefill up projection and
`hc_mix` as two launches. It is bit-identical to the default at every position, on this
checkpoint and on Flash-Next, so it joins the first list too. The dump key `hc_up_mix`
counts every multi-row gate read on every path and reads `fused`, `classic`,
`mixed f/t` or `none`: `fused` by default here at 3851 tokens and on Flash-Next at 600.
In `hc_routes` a folded up projection is counted under its own route, `gemm_mix` for
the Q8_0 kernel and `bf16_split_mix` for the bf16 one, and `hc_gemm` and `hc_bf16` read
as they did ([record](records/qwen4-35b-prefill-hc-up-mix.md)).

Two changes since ff87aa3. `XWEN_PREFILL_CHUNK=512` in the first list was bit-identical
on the kernels of that day and is not a contract: a width decides which rows share a
forward, and a row that lands alone runs the one-row kernels. `XWEN_PREFILL_CHUNK=2048`
is now different chunking from the default here. It is equal to the bit at every
position at 3851 and 16,415 tokens, where both walks end in a multi-row chunk. At 2049
tokens the 2048 walk ends in one row, and that row differs by 0.0079 of a logit at most
with the same argmax. And `XWEN_GDN_Z_FIRST_CLASSIC=1` (5a921d9) is bit-identical on
every GDN checkpoint by construction, so it joins the first list as a timing arm
([record](records/qwen4-35b-prefill-round2.md)).

**The noise floor of the hard rule on this checkpoint (2026-12-08).** Nine fixtures of
256 steps, the three committed ones and six more, graded under the
`XWEN_ATTN_TENSOR_CLASSIC` control: 03325f1 is off the oracle's trajectory on 63 steps
with ONE hard step (`wiki-late` 72, held by 1.69, 1.05 and 1.60 logits by the oracle,
the control and the witness), the split-activation gemm on 63 and 64 in its two
accumulation orders with none, the one-term `XWEN_HC_BF16_PREFILL=1` route on 70 with
one (`long-mixed` 117, held by 3.42, 2.92 and 2.29), and the CPU witness on 83. Two
orders of one kernel that agree to 1e-7 also got opposite verdicts on `code-short` step
87 under the `XWEN_ATTN_F32` control. So one hard step over the three committed
fixtures is inside the noise, and a pass is one draw too. The rule is NOT changed: the
gate still fails on a hard step. What a failure or a pass means for a precision change
is settled by a host reference of the plane's own product, in f64, on inputs captured
from a real prefill, which is the instrument that told the split kernel (1.9e-7 to
1.1e-6) from the one-term route (3.5e-4 to 4.1e-4) when the gate could not. The six
extra fixtures are not committed; adopting them into `tests/fixtures` triples the
gate's time (decisions.md "One hard replay step over three fixtures is inside
Qwen4-35B-A3B's noise floor",
[record](records/qwen4-35b-prefill-gemm-and-folds.md)).

The hyper-connection switches changed with 4597170, when the fused decode gate started
running here. `XWEN_HC_GATE_CLASSIC=1` was bit-identical to the default before it and
is different code at DECODE now: the gates leave the fused kernels, the Q8_0 ones for
the split path's `QMatMul` and the BF16 ones for the bf16 gemv. At PREFILL it is still
the default's own code, so a prefill A/B with it proves nothing.
`XWEN_HC_BF16_CLASSIC=1` is different code at decode too and the same code at prefill.
The path as it was before the lever needs BOTH, and both together are bit-identical to
the 0cd7a8b binary on 256 of 256 replay steps. `XWEN_HC_BF16_PREFILL=1` is the one
switch of the three that changes prefill, and it is an opt-in that fails the gate
(below), not a control arm.

**What the dump says about the hyper-connections.** On a checkpoint that has them,
`logits-dump` reports the routes that ran, from counters in the read path and not from
the environment:

- `hc_gate`, the one-token reads: `fused`, `classic`, `mixed f/t`, or `none` when the
  dump ran no decode step. A prefill-only dump reads `none`.
- `hc_gate_prefill`, the same for multi-token reads.
- `hc_bf16`: `none`, `decode` or `prefill`, where the 16-bit planes were read.
- `hc_gemm`: `classic`, `fused`, `down-only`, `up-only` or `mixed`. Qwen4-35B-A3B's
  default prefill reads `mixed`, 40 gates on the dense gemm and 41 on `QMatMul`.
- `hc_routes`: the raw counts per phase and route. Since 354a75e a folded up
  projection is its own route, `gemm_mix` or `bf16_split_mix`.
- `hc_write_norm` (652e873) and `hc_up_mix` (354a75e), the two prefill folds: `fused`,
  `classic`, `mixed f/t` or `none`, each counted over every multi-row write-back or
  read. The default at 3851 tokens reads `hc_write_norm mixed 158/160` and
  `hc_up_mix fused`.

The default reads `hc_gate fused`, `hc_gate_prefill classic`, `hc_bf16 decode`.
Flash-Next still reads `fused`. The schema version was not bumped, the keys being
additive. `logits-dump --top-n N` (default 5) sets how many candidates a replay step
records.

**Forced replay, the gate.**

```
bun scripts/flashnext-replay.ts --model qwen4-35b --control XWEN_ATTN_F32=1
```

It needs the oracle built and the GPU to itself. The script takes this checkpoint's own
oracle checkout and caches under `/tmp/xwen-qwen4-replay`; `--oracle` and `--dir`
override both, and the caches are keyed on the model path as well as the pin, the fixture
ids, the step count and the list width. Every arm records its top 20 candidates on this
checkpoint, where Flash-Next records 5, so a pick below fifth place has a gap on every
list (decisions.md "The Qwen4 replay records the top 20 candidates on every arm").
`--bin <path to a logits-dump>` grades another build, a pinned one for instance, against the same caches, and
`--candidate KEY=VAL` sets switches on the candidate arm, which is how an opt-in is
graded:

```
bun scripts/flashnext-replay.ts --model qwen4-35b --control XWEN_ATTN_F32=1 \
  --candidate XWEN_HC_BF16_PREFILL=1
```

That run FAILS on `long-mixed` step 114, by design of the record: it is the evidence
the opt-in stays off. The rules are this checkpoint's own and Flash-Next's are
unchanged (decisions.md "The Qwen4 replay gate grades xwen against llama.cpp's CPU
backend"):

- The fixtures are `parity-code-short`, `parity-text-mixed` and `parity-long-mixed` of
  `tests/fixtures/qwen4-prompts.json`, ids from this model's tokenizer.
- Each runs 256 steps. The oracle free-runs greedy on Metal and xwen is teacher-forced
  along that trajectory.
- llama.cpp's CPU backend (`-ngl 0`) is teacher-forced along the same trajectory as a
  witness, cached as `<id>.oraclecpu.json`.
- A mismatch is excused when the oracle's own margin over xwen's pick is under the 1.0
  band, when the control arm held the oracle's token by less than the band, or when the
  witness did. Anything else is hard and fails the fixture, as does a non-finite logit.
- There is no cap on excused steps. The run fails when xwen is off the trajectory on
  more steps than the witness by over `2 * sqrt(xwen + cpu)`, summed over the fixtures.
  Both counts are printed.

Measured on 0cd7a8b, 2026-12-07, PASS:

| fixture | agree | excused | hard | witness off trajectory |
| --- | --- | --- | --- | --- |
| code-short | 254/256 | 2 | 0 | 0 |
| text-mixed | 251/256 | 5 | 0 | 6 |
| long-mixed | 237/256 | 19 | 0 | 17 |
| total | 742/768 | 26 | 0 | 23 |

The spread line reads xwen 26, CPU 23, allowance 14.

Measured on 4597170, 2026-12-07, top-20 lists, PASS (run twice, the second from the main
tree before the commit):

| fixture | agree | excused | hard | witness off trajectory |
| --- | --- | --- | --- | --- |
| code-short | 255/256 | 1 | 0 | 0 |
| text-mixed | 251/256 | 5 | 0 | 6 |
| long-mixed | 237/256 | 19 | 0 | 17 |
| total | 743/768 | 25 | 0 | 23 |

Measured on 88b809b, 2026-12-12, a pinned build, PASS under both controls
(`XWEN_ATTN_F32=1` and `XWEN_ATTN_TENSOR_CLASSIC=1`) with the same counts:

| fixture | agree | excused | hard | witness off trajectory |
| --- | --- | --- | --- | --- |
| code-short | 254/256 | 2 | 0 | 0 |
| text-mixed | 249/256 | 7 | 0 | 6 |
| long-mixed | 241/256 | 15 | 0 | 17 |
| total | 744/768 | 24 | 0 | 23 |

The spread line reads xwen 24, CPU 23, allowance 13.7.

The spread line of the 4597170 table reads xwen 25, CPU 23, allowance 13.9. The 0cd7a8b binary graded at
top-20 gives the table above it unchanged. A 64-step count on this checkpoint
is noise: it swings by about 3 on rounding alone, which is what the first arc's
11-against-6 decode-against-prefill gap was. Over 1500 teacher-forced steps xwen's decode
is off the oracle's argmax on 52, its prefill on 51 and the CPU backend on 66, with no
hard step on any of them, and five decode kill switches read 48 to 55.

**Not covered.** There is no wrong-selection bracket for the indexer, no switch changing
which blocks are kept, so the table shows xwen with selection matching the oracle with
selection and not how far a wrong selection would move it. Nothing past 3851 tokens is
compared, and the checkpoint is capped at 262,144 tokens of its trained 1,048,576 for
that reason among others. Serve and batch were not run on the checkpoint.

## The drafting equivalence gate

`bun scripts/spec-equivalence.ts` checks that drafting does not change what a checkpoint
says. It is separate from the oracle gates above: it compares xwen with itself, drafted
against `--no-draft`, and needs no llama.cpp build. It grades text and never speed, and
its drafted runs pass `--draft official`, so it covers Qwen4-35B-A3B although that
checkpoint does not draft by default. Default list `27b,35b,3.8-27b,qwen4-35b`;
`--models` takes any spelling the binary takes and refuses a path. A default-list
checkpoint whose model or sidecar is not cached is skipped with a line, one named with
`--models` is not, and a run in which no comparison ran exits nonzero. It builds release
first and refuses to start beside another model process.

Two modes, auto-pause off in both (`--draft-pause-margin 0`):

- **Greedy is the gate**, 128 tokens at `--draft-p-min 0.3`, over a code and a chat prompt
  and, on `qwen4-35b`, a 3851-token document so that rounds run past the indexer's
  2048-token budget. Every prompt runs three ways: plain, the exact arm
  (`XWEN_VERIFY_ROWWISE=1`) and the batch arm, which is what ships.
- Sampled mode runs under the exact arm at `--draft-p-min 0` and is a diagnostic. It is
  not exact: the verified rows' softmax runs on the host and plain's on the device, so a
  draw within a last place of a cumulative boundary can differ. A divergence prints what
  each run gave both picks at the fork; equal rows mean the sampler stream slipped, rows
  that differ in the last place mean the boundary case.

Pass rules:

1. The exact arm's text is byte-identical to plain, with no excuse.
2. The batch arm passes when identical. A fork is excused when plain held its pick at
   the first differing token by less than 0.5 logit (`BATCH_BAND`, the replay gate's
   band), read from the `XWEN_PICK_TRACE` files of the two runs. It fails at or above
   the band, or when the drafted pick is outside plain's top 20. Excuses are not capped;
   each prints its fork and margin and the last line counts them.
3. Each run must have drafted and verified, and its `verify arms` line from `--stats`
   must show the asked arm only, or the run is `WRONG ARM`.
4. Per checkpoint and per arm the greedy prompts must show a full, a partial and a zero
   accept, and on `qwen4-35b` a round whose deepest position is past 2048, or the run is
   `NO COVERAGE`.

The batch arm cannot be held to identity. A span forward and a one-token forward are
different kernels, and on Qwen4-35B-A3B a near-tie router pick moves a logit by tenths.
On the tree at [5476de7](https://github.com/0rvar/xwen/commit/5476de7) plus the default
flip, `--models qwen4-35b,3.8-27b` exits 0 with 14 comparisons and two excused:
`qwen4-35b` greedy code forks at token 37 where plain held by 0.254, and `3.8-27b` greedy
chat at token 67, held by 0.014. Coverage on `qwen4-35b`: 68 full, 36 partial and 19 zero
accepts on the exact arm, 66, 39 and 22 on the batch arm, deepest position 4018. The 3.6
pair has not been run under these rules, its files not being cached
(decisions.md "The equivalence gate is an exact arm held strictly and the batch arm held
to a 0.5-logit band").

The Qwen4 batch arithmetic is also graded row by row against decode steps, and the head
against llama.cpp, by nine ignored real-checkpoint tests in `src/qwen4exp/mtp.rs`
(`verify_rows_are_plain_steps*`, `a_batched_verify_rolls_back*`,
`the_head_matches_llama_cpp*`). They need the cached checkpoint, the sidecar and the
oracle dumps of `scripts/qwen4-mtp-ref.ts` (`XWEN_QWEN4_MTP_REF_DIR`) and fail without
them. `scripts/parity-gate.ts` does not strip the four verify and sync switches in the
table above from its environment, and `scripts/flashnext-replay.ts` strips every
`XWEN_*`.

## Limitations

- The gate compares against llama.cpp's implementation, not against HF transformers;
  the two differ by design in conversion-baked forms (norm +1, tiled V-heads — see
  decisions.md "Ground truth"). Bugs shared with llama.cpp's qwen35 implementation
  are invisible to this gate.
- fp32-state DeltaNet means chunked-vs-recurrent prefill equivalence is numeric, not
  bitwise; the chunked kernel gets its own reference-vs-kernel test independent of
  llama.cpp (P8).
- Track A's per-layer resolution stops at the layer boundary: with no taps inside the
  DeltaNet or MoE blocks, a divergence localizes to a layer and a stage
  (mixer / FFN), not to a sub-op. llama.cpp does not cb() the fused
  `GATED_DELTA_NET` node either, so even the oracle side is opaque there unless the
  fused op is disabled.
- eval-callback exposes only per-node sums plus first-3/last-3 samples, so Track A's
  logit comparison is coarse. Full-vector cosine is Track B's job.
- eval-callback's samples are the last *innermost* row. For rank-2 tensors that is
  the whole last-position vector; for rank > 2 it is one head of the last position,
  so `parity.ts` skips the sampled-row check there and relies on the exact
  full-tensor `sum`.
- eval-callback computes logits for the last position only, so per-position logit
  parity is not available; both tracks compare the last position.
- Run eval-callback with `-ngl 999` (the `ref-dump.sh` default) so the oracle uses
  the Metal path, closest to our engine.
- **The harness cannot run on Qwen3.8-Flash-Next (`qwen4exp`) at all** (2026-08-29).
  Every tier's reference side is `--moe-impl reference` and `ReferenceExperts::forward`
  panics on that checkpoint's 512-expert / top-10 geometry (`src/moe.rs:198`), so no
  tier reaches a grade; the fused runner is unaffected. Until one fix unblocks all
  four, that checkpoint's math is graded by **forced replay against llama.cpp**
  (`logits-dump --replay` along the oracle's own greedy trajectory — the decode tier's
  methodology with llama.cpp standing in for the blocked reference runner; method and
  numbers in docs/qwen4exp-parity-2026-08-29.md). **Codified 2026-09-05 as
  `bun scripts/flashnext-replay.ts [--control <switch>=1]`**: it builds or reuses the
  llama-server oracle over the three committed fixtures, replays the candidate (and,
  with `--control`, the same binary with the change under test switched off), and
  grades 64 steps per fixture. A mismatch is excused as a near-tie when the ORACLE's
  margin over the candidate's pick is under the band (1.0 at q8 decode), OR when the
  CONTROL arm holds the oracle's token over the candidate's pick by under the band:
  the pre-change engine did not confidently make that decision either, so the flip
  is reassociation crossing a boundary. That second rule exists because on
  long-mixed step 4 (oracle margin 1.83) reversing the summation order of one host
  f32 dot product, with no other change, produced the identical hard mismatch
  (log.md 2026-09-05, gate and conv). Excuses cap at 8 per fixture; anything else
  is hard and fails. Two things follow even after the
  panic is fixed: the floors here are calibrated on the ggml-org Q4_K_M mix and that
  file is unsloth UD-Q4_K_XL, so they need re-deriving for it, and it has no
  reference-ppl fixture. All ledgered in TODO.md.
- **The Qwen3 track does not compare against the identical file** (2026-09-06). Every
  tier above runs the oracle on the same GGUF the engine loads; there is no `qwen3` GGUF
  in xwen, so the oracle runs a BF16 GGUF conversion of the same upstream weights while
  the engine loads the HF safetensors. BF16 survives that conversion, so the tensors
  should be identical, but "should be" is the point: the conversion's faithfulness is
  assumed and not verified, and it is one of the things a Stage 1 failure could be. The
  encoder's Stage 2 reference has no such gap, being dumped from the safetensors
  themselves.

### Image-preprocessor reference

Populate the cache, then run all preprocessor tests, including the real-model
checks. These run on CPU and use the committed fixture at
`tests/fixtures/zimage-preprocess`; missing weights fail with a fetch command.

```bash
bun scripts/hf-fetch.ts jeroenvlek/depth-anything-v2-safetensors depth_anything_v2_vits.safetensors
bun scripts/hf-fetch.ts yzd-v/DWPose yolox_l.onnx dw-ll_ucoco_384.onnx --jobs 2
cargo test --release --lib zimage::preprocess -- --include-ignored --nocapture --test-threads=1
```

The depth gate compares the raw output on a shared normalized 518x518 input and
requires relative L2 < 0.001. The pose gate requires the same person count,
maximum visible-point distance < 3 pixels, maximum confidence difference < 0.1
and rendered foreground intersection over union > 0.7. `XWEN_PREPROCESS_REF_DIR`
overrides the fixture directory; `XWEN_PREPROCESS_TEST_IMAGE` overrides the source
photograph. The overrides must refer to a matching image/reference pair.
[The preprocessor record](records/zimage-preprocessors.md) holds the results,
model revisions and the square-depth and approximate-rasterization limits.

To regenerate the reference, use the existing manual venv with
`opencv-python-headless`, `onnxruntime`, `matplotlib` and a torchvision version
matching its torch. Put the pinned Depth Anything V2 repository at
`/tmp/xwen-depth-source`, and the pinned DWPose ONNX branch's
`ControlNet-v1-1-nightly/annotator/dwpose` directory at
`/tmp/xwen-dwpose-author/dwpose`. Each root's optional `revision` text file is
copied into provenance; source files are hashed regardless.

```bash
/tmp/zimage-venv/bin/python scripts/zimage-ref-dump.py --stage preprocess --depth-author-source /tmp/xwen-depth-source --dwpose-author-source /tmp/xwen-dwpose-author --control-image tests/fixtures/zimage-transformer/512x512-p1-s0/image-fp32.png --out-dir /tmp/xwen-preprocess-author --threads 8
XWEN_PREPROCESS_REF_DIR=/tmp/xwen-preprocess-author/preprocess cargo test --release --lib zimage::preprocess -- --include-ignored --nocapture --test-threads=1
```

`--preprocess-input <safetensors>` reuses a saved normalized tensor named `input`
instead of OpenCV's square resize. The script writes depth tensors, pose points,
a rendered pose PNG and version/source/model/output hashes. It does not copy the
new files into the committed fixture automatically.
