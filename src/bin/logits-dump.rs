//! Parity harness: feed raw token ids, run one forward pass, and dump the
//! final-position logits (plus, optionally, the per-layer intermediate taps) as
//! JSON for comparison against upstream llama.cpp.
//!
//! Two consumers read this JSON:
//!   * `scripts/parity.ts` cross-checks it against `llama-eval-callback` output
//!     (per-node sums + samples) to localize the first divergent layer. It maps
//!     our tap names onto llama.cpp's `cb()` node names — the mapping table is in
//!     docs/parity.md "Tap names", and the two name sets are NOT identical.
//!   * `tests/parity.rs` compares two of these dumps (candidate vs blessed
//!     reference) on the full logit vectors (cosine / top-1 / top-5).
//!
//! Schema (see `docs/parity.md` for the authoritative description):
//! ```json
//! {
//!   "model": "…/Qwen3.6-35B-A3B-Q4_K_M.gguf",
//!   "prompt": "def fib(n):",          // optional provenance, null when omitted
//!   "moe_impl": "reference",
//!   "tokens": [727, 73111, ...],       // input token ids (u32); the vocab has NO BOS
//!   "n_tokens": 58,
//!   "vocab": 248320,                   // padded logits width; real tokens end at 248076
//!   "logits": [ ...vocab f32... ],     // FULL last-position logits
//!   "top1": 248044,
//!   "top5": [[248044, 21.0], ...],     // (token_id, logit), descending
//!   "taps": [
//!     {
//!       "name": "attn_norm-0",         // our tap name + "-{layer}"; global taps are bare
//!       "shape": [58, 2048],           // candle dims, outer..inner; last dim = feature
//!       "sum": 12.34,                  // whole-tensor sum (matches eval-callback `sum`)
//!       "mean": 0.001, "std": 0.98, "l2": 34.2,
//!       "first8": [ ...<=8 f32... ],    // first 8 of the last-position row
//!       "last_row": [ ...feature f32... ] | null  // full last-position row, null if > CAP
//!     }, ...
//!   ]
//! }
//! ```

// The provenance object is one `json!` literal with more keys than the
// macro's expansion fits in the default recursion limit.
#![recursion_limit = "256"]

use std::path::PathBuf;

use anyhow::{Context, Result};
use candle_core::{DType, Device, Tensor};
use clap::Parser;
use serde_json::{Value, json};

use xwen::checkpoint::CheckpointSource;
use xwen::gguf;
use xwen::hub::ModelRef;
use xwen::model::XwenModel;
use xwen::ops::ExpertRunner;
use xwen::tokenizer::LagunaTokenizer;

/// Full `last_row` arrays above this many elements are dropped (summary stats
/// only). 16384 keeps hidden-sized rows (~3072) but drops vocab-sized rows;
/// the full last-position logits live in the top-level `logits` field anyway.
const LAST_ROW_CAP: usize = 16384;

#[derive(Parser)]
#[command(
    name = "logits-dump",
    about = "Dump Qwen 3.6 logits + taps as JSON for parity checks"
)]
struct Cli {
    /// The checkpoint, by registry name (an alias such as `27b`, or a full
    /// name; taken from the Hugging Face cache, fetched on first use) or by
    /// path: a GGUF, or the Hugging Face safetensors directory of a checkpoint
    /// stored that way. A file or directory named like an alias is reachable
    /// as `./name`.
    #[arg(short, long, value_name = "NAME|PATH")]
    model: ModelRef,

    /// Per-position logits for the whole prompt, in the oracle tool's format
    /// (scripts/llama-logits-all.cpp): raw little-endian f32 `[n_tokens,
    /// n_vocab]` at `<out>.f32`, a `<out>.json` sidecar with the run facts, and
    /// `<out>.argmax.json` with the argmax per position plus the last
    /// position's top-5. Takes its ids from --ids and its prefix from --out;
    /// one chunked prefill pass, never the KV-less single-forward path.
    #[arg(long, requires = "ids", requires = "out")]
    all_positions: bool,

    /// Whitespace-separated token ids for --all-positions (the oracle's own
    /// input file; no BOS is added).
    #[arg(long)]
    ids: Option<PathBuf>,

    /// Output PREFIX for --all-positions.
    #[arg(long)]
    out: Option<PathBuf>,

    /// Token ids: comma- or space-separated, brackets optional, so the output
    /// of `llama-tokenize --ids` or the token echo of `llama-eval-callback`
    /// can be pasted straight through (e.g. "[2, 1288, 40]" or "2 1288 40").
    /// Required except in `--replay` mode, where the prompt is taken from the
    /// greedy dump being replayed.
    #[arg(short, long)]
    tokens: Option<String>,

    /// Optional prompt text, recorded in the dump for provenance only (this
    /// tool never tokenizes — feed ids via --tokens so both sides agree).
    #[arg(short, long)]
    prompt: Option<String>,

    /// Also capture the per-layer intermediate taps (docs/parity.md "Tap names").
    #[arg(long)]
    taps: bool,

    /// Decode-parity gate, reference side: after prefill, free-run greedy decode
    /// N tokens (argmax over logits, no sampling) and emit a `kind:"greedy"`
    /// dump. Never stops early on EOG — always emits exactly N steps so the gate
    /// can compare equal-length sequences. Ignores --taps.
    #[arg(long, value_name = "N")]
    greedy: Option<usize>,

    /// Decode-parity gate, candidate side: load a `kind:"greedy"` dump, prefill
    /// its prompt, then teacher-force its step tokens one at a time — recording
    /// THIS runner's own argmax (top-1/top-2) at each step BEFORE forcing the
    /// reference token. Emits a `kind:"replay"` dump. The prompt comes from the
    /// dump, so --tokens is not needed (and is ignored if given).
    #[arg(long, value_name = "GREEDY_DUMP")]
    replay: Option<PathBuf>,

    /// How many (token id, logit) pairs each greedy/replay step records under
    /// `top5`. The key keeps its name at every width; a grader that needs the
    /// gap to a pick outside the top 5 asks for more.
    #[arg(long, value_name = "N", default_value_t = 5)]
    top_n: usize,

    /// Perplexity-parity gate: tokenize the given raw-text corpus (via the
    /// crate tokenizer, add_special_tokens=false and nothing prepended — the
    /// vocabulary has no BOS), score the
    /// whole corpus in a single continuous chunked-prefill pass, and emit a
    /// `kind:"ppl"` dump (mean next-token NLL + per-chunk means). Mutually
    /// exclusive with --greedy/--replay; ignores --taps/--tokens. See
    /// docs/parity.md "Perplexity gate".
    #[arg(long, value_name = "CORPUS")]
    ppl: Option<PathBuf>,

    /// Custom tokenizer JSON for --ppl (default: the checkpoint tokenizer
    /// embedded in the binary).
    #[arg(long)]
    tokenizer: Option<PathBuf>,

    /// Expert FFN implementation: "reference" (correctness oracle) or "fused".
    #[arg(long, default_value = "reference")]
    moe_impl: String,

    /// KV-cache context budget; must exceed the longest parity prompt.
    #[arg(long, default_value_t = 4096)]
    max_ctx: usize,

    /// The JSON dump every mode but --all-positions writes.
    #[arg(short, long, required_unless_present = "all_positions")]
    output: Option<PathBuf>,
}

impl Cli {
    /// The JSON output path of the single-dump modes, which require it.
    fn output(&self) -> Result<&std::path::Path> {
        self.output
            .as_deref()
            .context("--output is required (every mode but --all-positions writes one JSON dump)")
    }

    /// `output` for an error message, where a missing path is already the
    /// error being reported.
    fn output_label(&self) -> String {
        self.output
            .as_deref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "<no --output>".to_string())
    }

    /// What the dump records as its model: the path given, else the official
    /// checkpoint named (`main` resolves that to a path before loading, but
    /// the dump keeps what the run was asked for).
    fn model_label(&self) -> String {
        match &self.model {
            ModelRef::Path(path) => path.display().to_string(),
            ModelRef::Registry(named) => named.full_name().to_string(),
        }
    }
}

fn parse_tokens(s: &str) -> Result<Vec<u32>> {
    s.trim()
        .trim_start_matches('[')
        .trim_end_matches(']')
        .split([',', ' ', '\n', '\t'])
        .map(str::trim)
        .filter(|t| !t.is_empty())
        .map(|t| {
            t.parse::<u32>()
                .with_context(|| format!("bad token id {t:?}"))
        })
        .collect()
}

fn expert_runner(name: &str) -> Result<ExpertRunner> {
    match name {
        "reference" | "ref" => Ok(ExpertRunner::Reference),
        "fused" => Ok(ExpertRunner::Fused),
        other => anyhow::bail!("unknown --moe-impl {other:?} (expected reference|fused)"),
    }
}

/// Top-`k` (token id, logit) pairs, descending by logit.
fn topk(logits: &[f32], k: usize) -> Vec<(u32, f32)> {
    let mut idx: Vec<u32> = (0..logits.len() as u32).collect();
    idx.sort_unstable_by(|&a, &b| logits[b as usize].total_cmp(&logits[a as usize]));
    idx.into_iter()
        .take(k)
        .map(|i| (i, logits[i as usize]))
        .collect()
}

/// Whole-tensor stats + the full last-position row, as a JSON tap object.
/// Treats dim 0 as the token/position axis: the "last row" is every feature at
/// the final position (for [seq, hidden] -> [hidden]; for [seq, n_head,
/// head_dim] -> flattened head features). Matches the last printed row of
/// `llama-eval-callback`, whose ggml layout is the transpose (ne[0]=feature
/// innermost, ne[1]=token).
fn tap_value(name: &str, t: &Tensor) -> Result<Value> {
    let t = t.to_dtype(DType::F32)?.to_device(&Device::Cpu)?;
    let shape = t.dims().to_vec();
    let flat = t.flatten_all()?.to_vec1::<f32>()?;
    let n = flat.len().max(1);

    let sum: f32 = flat.iter().copied().sum();
    let mean = sum / n as f32;
    let var = flat.iter().map(|&x| (x - mean) * (x - mean)).sum::<f32>() / n as f32;
    let std = var.sqrt();
    let l2 = flat.iter().map(|&x| x * x).sum::<f32>().sqrt();

    let row: Vec<f32> = if shape.len() <= 1 || shape[0] <= 1 {
        flat.clone()
    } else {
        let row_len = flat.len() / shape[0];
        flat[(shape[0] - 1) * row_len..].to_vec()
    };
    let first8: Vec<f32> = row.iter().take(8).copied().collect();
    let last_row = if row.len() <= LAST_ROW_CAP {
        Value::from(row)
    } else {
        Value::Null
    };

    Ok(json!({
        "name": name,
        "shape": shape,
        "sum": sum,
        "mean": mean,
        "std": std,
        "l2": l2,
        "first8": first8,
        "last_row": last_row,
    }))
}

/// A decode step's top-5 (token id, logit) pairs, descending — the greedy/replay
/// dumps' per-step top-k, mirroring the full-logit dump's `top5`. The argmax is
/// `t[0].0`, and the k-way near-tie excusal reads the whole list; `top1`/`top2`
/// are recorded alongside from `t[0]`/`t[1]` so pre-top5 readers still parse.
/// Fewer than 5 entries only when the vocab is smaller; `logits.len() >= 2` is
/// guaranteed (checked once against `vocab` in `main`), so `t[0]`/`t[1]` exist.
fn step_top5(logits: &[f32], n: usize) -> Vec<(u32, f32)> {
    topk(logits, n.max(2))
}

/// (L2 norm in f64, count of non-finite entries) over a full logit vector. The
/// greedy/replay dumps carry no full logits, so these per-step scalars are the
/// only scale/finiteness signal the decode gate has. Non-finite entries are
/// excluded from the norm (so `l2` stays finite and usable) and reported
/// separately via the count.
fn logit_scale(logits: &[f32]) -> (f64, u64) {
    let mut sumsq = 0.0f64;
    let mut nonfinite = 0u64;
    for &x in logits {
        if x.is_finite() {
            sumsq += x as f64 * x as f64;
        } else {
            nonfinite += 1;
        }
    }
    (sumsq.sqrt(), nonfinite)
}

/// Read a forward's last-position logits back to a host `Vec<f32>`.
fn logits_to_host(t: &Tensor) -> Result<Vec<f32>> {
    Ok(t.to_dtype(DType::F32)?
        .to_device(&Device::Cpu)?
        .flatten_all()?
        .to_vec1::<f32>()?)
}

/// Records HOW a dump was produced so the parity gate can validate the tier it is
/// graded under (a decode/mv_id candidate graded under the loose mm tier would
/// mask a regression). `seq_len` is the prefill length; `mm_min_seq` /
/// `mm_variant` / `no_mm_id` are the fused-MoE kernel-selection state, so
/// "mm_id path active" is derivable as `moe_impl == "fused" && seq_len >=
/// mm_min_seq && !no_mm_id`. `attn_dtype` is the attention weight dtype the
/// model resolved at load ("f16" default, "f32" under XWEN_ATTN_F32) — the
/// gate enforces it per side/tier, so a dump from a binary that predates the
/// f16 attention path (and thus omits the field) cannot pass as current.
/// `attn_mm` records the attention prefill gemm path the model resolved at load
/// ("tensor" default, "classic" under XWEN_ATTN_MM_CLASSIC, "f32-bypass"
/// under XWEN_ATTN_F32); the gate enforces it per side/tier like `attn_dtype`.
/// `combine` records the routed-expert combine path: "reference" for the
/// Reference-oracle runner (which never touches `ops::combine` — it combines via
/// its own per-expert index_add), else "fused" (default) or "classic" (under
/// XWEN_COMBINE_CLASSIC) for the fused runner. The gate enforces it per
/// side/tier (like `attn_dtype`), so a dump predating the field cannot pass as
/// current. `attn_glue` records the attention-glue path (softplus gate /
/// permute-cast copies / partial-rotary rope): "fused" (the shipped vendored
/// kernels, default) or "classic" (the candle chains, under
/// XWEN_ATTN_GLUE_CLASSIC). Unlike `combine`, BOTH runners execute the
/// attention glue — the Reference oracle's anchor is the env pin, not a
/// separate code path — so the value is env-derived for every runner and the
/// gate expects "classic" on reference dumps. `sdpa` records the sdpa compute
/// dtype: "f16" (the shipped kernel) or "f32" (the `XWEN_SDPA_F32`
/// experiment hook); env-derived for every runner, like `attn_glue`.
/// `flash` records the prefill attention kernel: "fused" (the vendored flash
/// kernel, the Metal default) or "classic" (the candle sdpa chain, under
/// `XWEN_FLASH_CLASSIC`); env-derived for every runner, like `attn_glue`.
/// `act` records the routed-expert SwiGLU activation path: "classic" for the
/// Reference oracle (its ReferenceExperts always runs the candle `silu(gate) * up`
/// chain — the same math the fused runner's classic path uses, so "classic" is the
/// honest label, unlike `combine`'s distinct "reference" index_add path), else
/// "fused" (the shipped vendored `ops::silu_mul` kernel) or "classic" (under
/// `XWEN_ACT_CLASSIC`) for the fused runner.
/// `delta` records the gated-DeltaNet layer path: "fused" (the vendored
/// conv/beta-decay/scan/gated-norm kernels, the Metal default) or "classic"
/// (the frozen reference scan, under `XWEN_DELTA_CLASSIC`). The same value for
/// every runner, since the DeltaNet layers sit outside the MoE runner split —
/// but unlike its env-derived siblings this one is OBSERVED, from the layer
/// counters (`observed_delta_path`), because `forward` also falls back on
/// grounds the environment cannot show.
/// `mv_ext` records the small-batch (2..=8 token) matmul window: "fused" (the
/// vendored `mul_mv_ext` kernels, the Metal default) or "classic" (under
/// `XWEN_MV_EXT_CLASSIC`); env-derived for every runner, like `dense_mm`.
/// `dense_mm` records the DENSE checkpoint's SwiGLU FFN prefill gemm: "fused"
/// (the vendored cooperative-tensor kernel, the Metal default) or "classic"
/// (candle's `QMatMul` chain, under `XWEN_DENSE_MM_CLASSIC`); env-derived for
/// every runner, like `flash`. The 35B-A3B has no dense FFN, so on that model
/// the field labels the configured path rather than an executed one.
/// `schema_version` stamps which field set this dump carries
/// (`xwen::parity_schema`): the gate resolves a field missing from an older
/// dump to its grandfather value instead of hard-failing, so adding a field
/// no longer invalidates cached/committed references. Additive: readers that
/// ignore these still parse older/newer dumps.
/// The label of a two-armed route from its launch counts: the arm that ran,
/// "mixed" when both did, "none" when neither.
fn observed_arm(
    first: u64,
    second: u64,
    first_name: &'static str,
    second_name: &'static str,
) -> &'static str {
    match (first > 0, second > 0) {
        (true, false) => first_name,
        (false, true) => second_name,
        (true, true) => "mixed",
        (false, false) => "none",
    }
}

/// The provenance label of a prefill fold for `(folded, separate launches)`
/// counts: `fused`, `classic`, `mixed f/t` for f folded of t, or `none`.
fn fold_label((fused, classic): (u64, u64)) -> String {
    match (fused, classic) {
        (0, 0) => "none".to_string(),
        (_, 0) => "fused".to_string(),
        (0, _) => "classic".to_string(),
        _ => format!("mixed {fused}/{}", fused + classic),
    }
}

fn provenance(model: &XwenModel, moe_impl: &str, seq_len: usize) -> Result<Value> {
    let attn_dtype = match model.attn_dtype() {
        DType::F32 => "f32",
        DType::F16 => "f16",
        // The qwen3 stack's BF16 planes; never reaches the parity gate's
        // tiers, which are GGUF-only.
        DType::BF16 => "bf16",
        other => unreachable!("attention computes in bf16, f16 or f32, not {other:?}"),
    };
    let hc = hc_provenance(model);
    let (router_counting, router_network, q8_rows, q8_classic) = xwen::ops::decode_route_counts();
    let (router_tokens, router_sorted) = xwen::ops::router_arm_stats();
    let (attn_tensor, attn_steel) = xwen::ops::attn_prefill_route_counts();
    let ((qg_fused, qg_chain), (shexp_fused, shexp_chain)) = xwen::ops::prefill_fold_counts();
    let verify_spans = {
        let v = xwen::ops::verify_span_routes();
        json!({ "rows": v.rows, "wide": v.wide, "closed": v.closed })
    };
    Ok(json!({
        "schema_version": xwen::parity_schema::PROVENANCE_SCHEMA_VERSION,
        "moe_impl": moe_impl,
        "seq_len": seq_len,
        "mm_variant": xwen::ops::active_mm_variant_name(),
        "no_mm_id": xwen::ops::no_mm_id_forced(),
        "mm_min_seq": xwen::ops::mm_id_min_seq(),
        "attn_dtype": attn_dtype,
        // Attention prefill gemm path: "tensor" (shipped cooperative-tensor
        // default), "classic" (XWEN_ATTN_MM_CLASSIC), or "f32-bypass"
        // (XWEN_ATTN_F32).
        // The gate enforces it per side/tier (like attn_dtype), so a dump
        // predating the field cannot pass as current.
        "attn_mm": model.attn_mm(),
        // Attention decode-projection path: "q8" (a q8_0-attention checkpoint's
        // vendored decode gemv), "f16" (the dense f16 gemv — the official
        // checkpoint, or a q8_0 file under XWEN_ATTN_DEQUANT), or "f32-bypass"
        // (XWEN_ATTN_F32). Env/model-derived. The gate pins it per side/tier
        // (reference/strict: "f32-bypass"; mm/decode: "f16" or "q8", pinnable via
        // XWEN_PARITY_EXPECT_ATTN_DECODE); parity_schema v5 grandfathers a
        // pre-field dump to "f32-bypass" (the oracle's value), keeping cached
        // references valid.
        "attn_decode": model.attn_decode(),
        // Reference runner never dispatches ops::combine, so it is neither
        // "fused" nor "classic" — mirror how moe_impl distinguishes reference.
        "combine": if matches!(moe_impl, "reference" | "ref") {
            "reference"
        } else if xwen::ops::combine_classic() {
            "classic"
        } else {
            "fused"
        },
        // Attention glue runs in BOTH runners (the oracle is anchored by the
        // env pin, not a separate code path), so this is env-derived for every
        // runner; parity-gate.ts pins "classic" for reference and strict dumps.
        "attn_glue": if xwen::ops::attn_glue_classic() { "classic" } else { "fused" },
        // sdpa compute dtype: like attn_glue, env-derived for every runner
        // (both runners execute the same sdpa kernel); "f32" only under the
        // XWEN_SDPA_F32 experiment hook.
        "sdpa": if xwen::ops::sdpa_f32() { "f32" } else { "f16" },
        // Prefill attention kernel: "fused" (the vendored flash kernel,
        // default on Metal) or "classic" (the candle sdpa chain, under
        // XWEN_FLASH_CLASSIC). Env-derived for every runner, like attn_glue;
        // parity-gate.ts pins "classic" for reference and strict dumps.
        "flash": if xwen::ops::flash_classic() { "classic" } else { "fused" },
        // Routed-expert SwiGLU activation path. The Reference oracle's
        // ReferenceExperts always runs the candle silu*mul chain (it never
        // dispatches ops::silu_mul), so it is "classic" unconditionally — the same
        // value the grandfather resolves pre-v4 dumps to, keeping cached references
        // valid. The fused runner is env-derived ("classic" under XWEN_ACT_CLASSIC,
        // else the shipped fused kernel).
        "act": if matches!(moe_impl, "reference" | "ref") {
            "classic"
        } else if xwen::ops::act_classic() {
            "classic"
        } else {
            "fused"
        },
        // Gated-DeltaNet layer path: "fused" (the vendored conv / beta-decay /
        // scan / gated-norm kernels, the Metal default) or "classic" (the frozen
        // reference scan, under XWEN_DELTA_CLASSIC). Env-derived for every
        // runner — the DeltaNet layers are outside the MoE runner split, so both
        // runners take the same path. This pin carries more weight than its
        // siblings: the fused scan is the only vendored family that is not
        // bit-identical to the chain it replaces, so parity-gate.ts pins
        // "classic" for reference and strict dumps and the bounded tiers grade
        // "fused" against it.
        "delta": observed_delta_path(model.config())?,
        // Dense-checkpoint SwiGLU FFN prefill gemm: "fused" (the vendored
        // cooperative-tensor kernel, the Metal default) or "classic" (candle's
        // QMatMul chain, under XWEN_DENSE_MM_CLASSIC). Env-derived for every
        // runner — the dense FFN is outside the MoE runner split. Deliberately
        // NOT observed like `delta`: the 35B-A3B has no dense FFN layer, so an
        // observed field would have nothing to report there and would hard-fail
        // every MoE dump. On that model the label therefore describes the
        // configured path rather than an executed one, exactly as `flash` does
        // for a decode-only dump. Like `delta`, the fused gemm is not
        // bit-identical to what it replaces, so parity-gate.ts pins "classic"
        // for reference and strict dumps and the bounded tiers grade "fused"
        // against it.
        "dense_mm": if xwen::ops::dense_mm_classic() { "classic" } else { "fused" },
        // Small-batch (2..=8 token) matmul window: "fused" (the vendored
        // mul_mv_ext kernels, the Metal default) or "classic" (the path each
        // routing site had before — candle's QMatMul, under
        // XWEN_MV_EXT_CLASSIC). Env-derived for every runner, like `dense_mm`:
        // the window is decided inside `QLinear::forward`, which sits under both
        // MoE runners. Not bit-identical to what it replaces (a different
        // K-reduction order), so parity-gate.ts pins "classic" for reference and
        // strict dumps; unlike its siblings it is the CLOSER of the two paths to
        // the f32 oracle, which changes nothing about the pin.
        "mv_ext": if xwen::ops::mv_ext_classic() { "classic" } else { "fused" },
        // The f16-tile rescale branch's fused activation glue (silu*mul + L2
        // norm + clamp + headroom scale in one pass, ops::silu_mul_l2):
        // "classic" for the seven-dispatch candle chain, "fused" for the
        // kernel. Like `act`, the Reference oracle's ReferenceExperts never
        // reaches it ("classic" unconditionally, also the v9 grandfather);
        // XWEN_ACT_CLASSIC disables it along with XWEN_ACT_L2_CLASSIC. It only
        // executes on the mm_id f16-staged rescale branch, so on other configs
        // it labels the configured path, exactly as `dense_mm` does on the 35B.
        "act_l2": if matches!(moe_impl, "reference" | "ref") {
            "classic"
        } else if xwen::ops::act_classic() || xwen::ops::act_l2_classic() {
            "classic"
        } else {
            "fused"
        },
        // The MoE shared expert's three projections at prefill: "fused" for the
        // dense cooperative-tensor gemm route (QLinear::forward_gemm above
        // dense_mm_min_seq), "classic" for QMatMul at every token count (under
        // XWEN_SHEXP_QMATMUL, or XWEN_DENSE_MM_CLASSIC which forward_gemm
        // honours). Env-derived for every runner, like `dense_mm`, and like it
        // a configured-path label where no MoE/shexp layer runs.
        "shexp_gemm": if xwen::ops::dense_mm_classic() || xwen::ops::shexp_qmatmul() {
            "classic"
        } else {
            "fused"
        },
        // The hyper-connection gate's DECODE route, one-token reads: "fused"
        // for the two kernels that fold the norm, the head, both bottleneck
        // projections, the activation and the mix into two dispatches,
        // "classic" for the seven-dispatch split path, "mixed f/t" when only
        // some gates fuse, "none" when this dump ran no one-token read. On a
        // checkpoint with hyper-connections it is OBSERVED, from the read
        // path's own counters, so a carrier, a weight dtype or a pipeline the
        // kernels do not cover cannot read "fused". Without hyper-connections
        // it is the configured-path label, from `hc_gate_fused_enabled`.
        "hc_gate": hc.gate_decode,
        // The same for multi-token reads. A chunk inside the fused gate's row
        // window takes it, so a short prompt reads "fused" here too.
        "hc_gate_prefill": hc.gate_prefill,
        // Which bf16 routes a BF16-stored bottleneck projection has: "none"
        // (no plane held: a Q8_0 file, XWEN_HC_BF16_CLASSIC, or a plane the
        // kernels cannot read), "decode" (the fused gate's bf16 kernels and the
        // bf16 gemv; prefill on exact f32), "split" (as "decode", and a
        // prefill matmul of this dump ran the split-activation bf16 gemm, the
        // default above the dense gemm's row threshold; OBSERVED from the
        // route counts) or "prefill" (XWEN_HC_BF16_PREFILL puts prefill on the
        // one-term bf16 tensor gemm, and nothing revokes it).
        "hc_bf16": hc.bf16,
        // Raw read and bottleneck-matmul counts per route and phase, which the
        // three labels above and `hc_gemm` are derived from.
        "hc_routes": hc.routes,
        // How the multi-row hyper-connection write-backs of this dump ran,
        // OBSERVED from the launch counts: "fused" when every one ran inside
        // the next gate's norm (ops::hc_write_norm), "classic" when every one
        // was its own launch (XWEN_HC_WRITE_NORM_CLASSIC, XWEN_HC_CLASSIC),
        // "mixed f/t" for f folded of t, "none" when no multi-row forward ran
        // or the graph has no carrier. Mixed is the default's reading on a
        // file with a PLE layer, the write ahead of one never folding (79 of
        // 80 per chunk on Qwen4-35B-A3B), and a chunk under
        // XWEN_HC_SPLIT_MAX_N rows (32) folds nothing, so a short last chunk
        // lowers f. Bit-identical either way.
        "hc_write_norm": fold_label(xwen::ops::hc_write_norm_counts()),
        // How the QSA layers of this dump's armed verify spans ran, OBSERVED:
        // "fused" when every one ran row by row on the one-token path
        // (ops::verify_attn_rows), "classic" on the multi-row route
        // (XWEN_VERIFY_ATTN_CLASSIC, or a span past 8 rows), "none" when the
        // dump armed no checkpoint, which is every dump this tool writes today.
        "verify_attn": fold_label(xwen::ops::verify_attn_counts()),
        // The same, counted per armed verify span forward rather than per QSA
        // layer, with the reason a span stayed on the multi-row route:
        // `rows` took the row route, `wide` was past 8 rows, `closed` would
        // have taken it but XWEN_VERIFY_ATTN_CLASSIC is set. All zero when the
        // dump armed no checkpoint.
        "verify_spans": verify_spans,
        // How the mix-and-collapse of this dump's multi-row gate reads ran,
        // OBSERVED from the launch counts: "fused" when every one ran inside
        // the up projection's gemm (ops::hc_up_mix), "classic" when every one
        // did not (XWEN_HC_UP_MIX_CLASSIC, an up projection on another route,
        // the fused decode gate inside its row window, the candle chain under
        // XWEN_HC_CLASSIC), "mixed f/t" for f folded of t, "none" when the
        // dump ran no multi-row read. A chunk of at most
        // XWEN_DENSE_MM_MIN_SEQ rows (32) has no up gemm to fold into, so a
        // short last chunk lowers f. Bit-identical either way.
        "hc_up_mix": fold_label(xwen::ops::hc_up_mix_counts()),
        // The MoE shared expert's DECODE route: "fused" for the pair that folds
        // the gate gemv, the up gemv, the SwiGLU activation, the
        // ffn_gate_inp_shexp logit and the down gemv into one dispatch plus a
        // shexp-aware epilogue, "classic" for the five-dispatch chain. The
        // Reference oracle never reaches it — its ReferenceExperts hands out no
        // uncombined projection, so the whole epilogue path is off — and
        // XWEN_MOE_GLUE_CLASSIC closes it for the same reason;
        // `moe_shexp_fused_enabled` is the SAME predicate MoeBlock::forward
        // gates on, so a ceiling of zero reads "classic" here rather than
        // labelling a run that never dispatched the kernels.
        "moe_shexp": if matches!(moe_impl, "reference" | "ref") {
            "classic"
        } else if xwen::ops::moe_shexp_fused_enabled() {
            "fused"
        } else {
            "classic"
        },
        // The MoE ROUTER PROJECTION's route: "mv" for the vendored f32 gemv
        // over the [n_expert, hidden] ffn_gate_inp plane, "classic" for candle's
        // matmul over the [hidden, n_expert] transpose. UNLIKE `moe_shexp` this
        // is NOT keyed on the expert runner: the router projection happens
        // before the routing decision, so the Reference oracle dispatches it
        // too and only XWEN_ROUTER_MV_CLASSIC (which the gate pins on the
        // oracle's side) takes it back to candle. `router_mv_enabled` is the
        // SAME predicate MoeBlock::route gates on, so a ceiling of zero reads
        // "classic" here rather than labelling a run that never dispatched the
        // kernel.
        "router_mv": if xwen::ops::router_mv_enabled() {
            "mv"
        } else {
            "classic"
        },
        // OBSERVED, from this process's launch counters, like the hc fields:
        // what the fused router kernel was launched with. "counting" selects
        // the top_k by counting over a shortlist (a token with a tie inside its
        // top_k still falls to the network inside the kernel), "network" is the
        // bitonic network alone (XWEN_MOE_ROUTER_SORT_CLASSIC, or a shape
        // counting cannot bound), "mixed" is both, and "none" means the kernel
        // never ran: a dense file, XWEN_MOE_GLUE_CLASSIC, or a block the candle
        // chain routes. The arms are bit-identical.
        "moe_router_sort": observed_arm(router_counting, router_network, "counting", "network"),
        // OBSERVED the same way: the kernel the vendored q8_0 expert gather
        // took for rows of at most 512 inputs. "rows" is the row-group kernel,
        // "classic" kernel_mul_mv_id_q8_0_f32_v (XWEN_MV_ID_Q8_ROWS_CLASSIC),
        // and "none" means no such gather ran: experts that are not q8_0 or
        // are wider, a prefill-only dump whose chunks all reach mm_id (a chunk
        // under its minimum length gathers through mv_id and counts here), the
        // Reference runner, or XWEN_MV_CLASSIC (candle's baked gather). NOT
        // bit-identical: the summation order differs.
        "mv_id_q8_rows": observed_arm(q8_rows, q8_classic, "rows", "classic"),
        // OBSERVED from its own two call counters: the kernel a multi-row
        // full-attention call took. "tensor" is the cooperative-tensor kernel
        // of flash_tc.metal (the qwen4exp checkpoints), "steel" candle's sdpa
        // (XWEN_ATTN_TENSOR_CLASSIC, the 3.6 and 3.8 graphs, a chunk whose
        // mask is not the plain causal one; under XWEN_SDPA_F32 that is
        // candle's f32 kernel on the dense and mask routes, which is what
        // the `sdpa` field reports from the switch, while a sparse-tile
        // chunk on steel stays f16 whatever that field says), and "none" means
        // no such call ran: a single-token dump, or a checkpoint whose prefill
        // attention is its own kernel (Flint, the dense Qwen3). NOT
        // bit-identical: the two kernels round differently. XWEN_ATTN_F32
        // changes the projection weights and not this route, so a dump under
        // it still reads "tensor".
        "attn_prefill": observed_arm(attn_tensor, attn_steel, "tensor", "steel"),
        // How a multi-row forward split the double-width attn_q projection
        // into q and the output gate, OBSERVED: "fused" for the one-pass
        // ops::qg_split, "classic" for candle's two strided copies and the
        // gate's permute (XWEN_ATTN_QG_SPLIT_CLASSIC, XWEN_ATTN_GLUE_CLASSIC),
        // "none" when no such forward ran. Bit-identical either way.
        "attn_qg_split": observed_arm(qg_fused, qg_chain, "fused", "classic"),
        // The tail of the classic MoE chain on a gated shared expert,
        // routed + sigmoid(gate) * shared, OBSERVED: "fused" for the one-pass
        // ops::gated_residual_rows, "classic" for candle's broadcast multiply
        // and add (XWEN_MOE_SHEXP_ADD_CLASSIC, XWEN_MOE_GLUE_CLASSIC), "none"
        // when no block ran that tail: every block took the fused epilogue,
        // the shared expert is ungated (Flint), the file has no MoE (the dense
        // checkpoints) or the experts are the reference oracle. Bit-identical
        // either way.
        "moe_shexp_add": observed_arm(shexp_fused, shexp_chain, "fused", "classic"),
        // The launch counts the two labels above are derived from.
        "decode_routes": json!({
            // Zero unless XWEN_MOE_ROUTER_ARM_STATS is set: tokens routed on
            // the counting arm, and how many of them fell to the network.
            "router_counting_tokens": router_tokens,
            "router_counting_tokens_sorted": router_sorted,
            "router_counting": router_counting,
            "router_network": router_network,
            "q8_short_gather_rows": q8_rows,
            "q8_short_gather_classic": q8_classic,
        }),
        // The hyper-connection bottleneck's two projections at prefill:
        // "classic" when both stay on QMatMul (XWEN_HC_GEMM_QMATMUL=both, or
        // XWEN_DENSE_MM_CLASSIC), "fused" when both take the dense gemm,
        // "down-only" / "up-only" for the split A/B arms, and "mixed" when the
        // gates differ or a bf16 route ran (`hc_routes` has the counts).
        // Observed from the read path's counters when this dump ran a
        // multi-token split read; otherwise the configured-path label, as on
        // checkpoints without hyper-connections.
        "hc_gemm": hc.gemm,
    }))
}

/// The hyper-connection provenance fields, from what the reads of this process
/// ran (`hc_route_counts`) wherever something ran, and from the switches
/// where nothing did.
struct HcProvenance {
    gate_decode: String,
    gate_prefill: String,
    bf16: &'static str,
    gemm: &'static str,
    routes: Value,
}

fn hc_provenance(model: &XwenModel) -> HcProvenance {
    let configured_gate = if xwen::ops::hc_gate_fused_enabled() {
        "fused"
    } else {
        "classic"
    };
    let configured_gemm = if xwen::ops::dense_mm_classic() {
        "classic"
    } else {
        match xwen::ops::hc_gemm_qmatmul() {
            xwen::ops::HcGemmQmatmul::Both => "classic",
            xwen::ops::HcGemmQmatmul::Neither => "fused",
            xwen::ops::HcGemmQmatmul::Down => "up-only",
            xwen::ops::HcGemmQmatmul::Up => "down-only",
        }
    };
    let Some(planes) = model.hc_bf16_planes() else {
        return HcProvenance {
            gate_decode: configured_gate.to_string(),
            gate_prefill: configured_gate.to_string(),
            bf16: "none",
            gemm: configured_gemm,
            routes: Value::Null,
        };
    };
    let (decode, prefill) = xwen::qwen4exp::hc::hc_route_counts();
    let phase = |c: &xwen::qwen4exp::hc::HcRouteCounts| {
        let arm = |r: &[u64; xwen::qwen4exp::hc::HC_MATMUL_ROUTES]| {
            json!({
                "qmatmul": r[0],
                "gemm": r[1],
                "bf16_gemv": r[2],
                "bf16_gemm": r[3],
                "bf16_split": r[4],
                "gemm_mix": r[5],
                "bf16_split_mix": r[6],
            })
        };
        json!({
            "gate_fused": c.gate_fused,
            "gate_split": c.gate_split,
            "gate_candle": c.gate_candle,
            "down": arm(&c.down),
            "up": arm(&c.up),
        })
    };
    // Observed: a prefill matmul of this process ran the split-activation gemm.
    // The up-and-mix on a BF16 plane is that gemm's arithmetic.
    let split_ran = {
        let r = xwen::qwen4exp::hc::HcMatmul::Bf16Split as usize;
        let folded = xwen::qwen4exp::hc::HcMatmul::Bf16SplitMix as usize;
        prefill.down[r] + prefill.up[r] + prefill.up[folded] > 0
    };
    HcProvenance {
        gate_decode: decode.gate_label(),
        gate_prefill: prefill.gate_label(),
        bf16: if planes == 0 {
            "none"
        } else if xwen::ops::hc_bf16_prefill()
            && !xwen::ops::dense_mm_classic()
            && xwen::ops::hc_gemm_qmatmul() != xwen::ops::HcGemmQmatmul::Both
        {
            "prefill"
        } else if split_ran {
            "split"
        } else {
            "decode"
        },
        gemm: prefill.gemm_label().unwrap_or(configured_gemm),
        routes: json!({"decode": phase(&decode), "prefill": phase(&prefill)}),
    }
}

/// The gated-DeltaNet path this process actually ran, from the per-layer
/// counters rather than from `XWEN_DELTA_CLASSIC`.
///
/// `LinearAttnBlock::forward` takes the reference scan on more than the
/// kill-switch: a non-production head dim or a non-Metal device fall back too.
/// An env-derived field
/// could therefore stamp "fused" on a dump that never dispatched a delta
/// kernel, and the bounded tiers — the only ones that grade the fused scan —
/// would compare the reference against itself and pass on nothing. So the dump
/// records what ran, and refuses to be written at all when that contradicts the
/// environment or splits across both paths (one dump carries one label; a mixed
/// run has no honest one).
fn observed_delta_path(cfg: &xwen::XwenConfig) -> Result<&'static str> {
    // An all-attention checkpoint (the Qwen3 dense stack, Flint) has no
    // DeltaNet layer to observe: the field says so rather than claiming a
    // path, and the counters below stay zero by construction.
    if !(0..cfg.n_layer).any(|il| cfg.layer_kind(il) == xwen::config::LayerKind::Linear) {
        return Ok("n/a");
    }
    let (fused, classic) = xwen::linear_attn::delta_path_counts();
    let expected = if xwen::ops::delta_classic() {
        "classic"
    } else {
        "fused"
    };
    let observed = match (fused, classic) {
        (0, 0) => anyhow::bail!(
            "no gated-DeltaNet layer forward ran, so provenance `delta` would claim \
             {expected:?} for a path this dump never exercised"
        ),
        (_, 0) => "fused",
        (0, _) => "classic",
        _ => anyhow::bail!(
            "gated-DeltaNet layers split across both paths ({fused} fused, {classic} classic); \
             a dump records ONE `delta` provenance and neither label would be true"
        ),
    };
    anyhow::ensure!(
        observed == expected,
        "the environment implies delta={expected:?} but {fused} fused / {classic} classic \
         DeltaNet layer forwards ran (observed {observed:?})"
    );
    Ok(observed)
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let _residency = xwen::memory::acquire("logits-dump", &|| Ok(()))?;
    let runner = expert_runner(&cli.moe_impl)?;

    let device = gguf::metal_device()?;
    let _drain = xwen::memory::DeviceDrain(device.clone());
    // The path decides what it is (a GGUF, a safetensors directory), exactly
    // as on every other surface; a registry name resolves to the registry's
    // own file and carries its entry's documented zero-run allowlist.
    let named = cli.model.registry();
    let path = match &cli.model {
        ModelRef::Path(path) => path.clone(),
        ModelRef::Registry(named) => xwen::hub::ensure_model(*named)?,
    };
    let source = CheckpointSource::open(&path, &device, named)?;
    let cfg = source.config()?;
    let identity = source.identify(&cfg, named, "--model")?;
    let family = identity.model().vocab_family();
    // The checkpoint's own tokenizer, when it ships one (a safetensors set);
    // captured before the load consumes the source.
    let checkpoint_tokenizer = source.tokenizer_path().map(std::path::Path::to_path_buf);
    let vocab = cfg.vocab;
    // The greedy/replay decode dumps record each step's top1/top2 from
    // `step_top5`, which indexes `top5[0]`/`top5[1]`; a degenerate vocab would
    // panic there. Fail with a clear error instead.
    anyhow::ensure!(
        vocab >= 2,
        "vocab {vocab} < 2: cannot form a top-2 for the parity dumps"
    );
    let model = XwenModel::load_identified(source, identity, runner, cli.max_ctx)?;

    if cli.all_positions {
        anyhow::ensure!(
            cli.greedy.is_none() && cli.replay.is_none() && cli.ppl.is_none(),
            "--all-positions is mutually exclusive with --greedy/--replay/--ppl"
        );
        let ids = cli.ids.as_deref().context("--all-positions needs --ids")?;
        let out = cli.out.as_deref().context("--all-positions needs --out")?;
        return run_all_positions(&cli, model, &device, vocab, &path, ids, out);
    }

    if let Some(corpus) = cli.ppl.clone() {
        anyhow::ensure!(
            cli.greedy.is_none() && cli.replay.is_none(),
            "--ppl is mutually exclusive with --greedy/--replay"
        );
        return run_ppl(
            &cli,
            model,
            &device,
            vocab,
            &corpus,
            checkpoint_tokenizer.as_deref(),
            family,
        );
    }

    match (cli.greedy, &cli.replay) {
        (Some(_), Some(_)) => anyhow::bail!("--greedy and --replay are mutually exclusive"),
        (Some(n), None) => run_greedy(&cli, model, &device, vocab, n),
        (None, Some(path)) => run_replay(&cli, model, &device, vocab, &path.clone()),
        (None, None) => run_single(&cli, model, &device, vocab),
    }
}

/// FNV-1a 64-bit over the little-endian token bytes: a stable, dependency-free
/// digest of the exact scored token stream, so the gate can re-verify alignment
/// even against a stored reference dump whose full `tokens` array was trimmed.
fn token_hash(tokens: &[u32]) -> String {
    let mut h: u64 = 0xcbf29ce484222325;
    for &t in tokens {
        for b in t.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    format!("{h:016x}")
}

/// `--ppl <corpus>`: single continuous chunked-prefill pass over the corpus,
/// gathering the next-token log-probability at every position. Perplexity is
/// blind to argmax flips (the greedy gate's job) but sensitive to how the fused
/// path reshapes the whole distribution's tails, so it is the scale-sensitive
/// complement to the decode greedy gate. Both the Reference and Fused runners
/// use this identical protocol, so protocol quirks cancel in the fused−reference
/// delta the gate bounds.
///
/// Scoring convention: `logits[p]` predicts `tokens[p+1]`; we score every
/// position `p` in `0..T-1` (each target is a real corpus token). The BOS token
/// (`tokens[0]`) is never itself a target — there is no position predicting it —
/// so it drops out naturally. The final position has no successor and is skipped.
fn run_ppl(
    cli: &Cli,
    mut model: XwenModel,
    device: &Device,
    vocab: usize,
    corpus: &std::path::Path,
    checkpoint_tokenizer: Option<&std::path::Path>,
    family: xwen::hub::VocabFamily,
) -> Result<()> {
    // The flag, else the checkpoint's own tokenizer.json (a safetensors set
    // ships one and it is a different vocabulary from the embedded Qwen 3.6
    // one), else the tokenizer embedded for the checkpoint's vocabulary — the
    // rule `Generator::load` applies.
    let tokenizer = match (cli.tokenizer.as_deref(), checkpoint_tokenizer) {
        (Some(path), _) | (None, Some(path)) => LagunaTokenizer::from_file(path)
            .with_context(|| format!("loading tokenizer {}", path.display()))?,
        (None, None) => LagunaTokenizer::embedded_for(family)?
            .context("this checkpoint ships its tokenizer.json beside its weights")?,
    };
    let text = std::fs::read_to_string(corpus)
        .with_context(|| format!("reading corpus {}", corpus.display()))?;

    // add_special_tokens=false (the crate default) and nothing prepended: the
    // vocabulary has no BOS, so the corpus is scored exactly as it reads. Both
    // runners see the same stream.
    let tokens = tokenizer.encode(&text)?;
    let n_tokens = tokens.len();
    anyhow::ensure!(
        n_tokens >= 2,
        "corpus tokenized to {n_tokens} tokens: need at least 2 to score one prediction"
    );
    anyhow::ensure!(
        n_tokens <= model.max_ctx(),
        "corpus is {n_tokens} tokens but max_ctx is {} — raise --max-ctx to cover the whole corpus \
         (the pass is one continuous context, never truncated)",
        model.max_ctx()
    );

    // Continuous pass: feed 512-token chunks with a monotonically advancing
    // absolute position and never reset the KV cache (the model was just loaded,
    // so it starts empty). Positions are one unbroken context across chunks.
    let mut logprobs: Vec<f64> = Vec::with_capacity(n_tokens.saturating_sub(1));
    let mut per_chunk_means: Vec<f64> = Vec::new();
    let mut nonfinite: u64 = 0;
    let mut pos = 0usize;
    // The real prefill chunks (`XwenModel::oneshot_chunks`), so the fused side
    // exercises the mm_id prefill kernel at the shapes the generate path runs
    // (and `>= MM_ID_MIN_SEQ`, so the mm_id path is active); `XWEN_PREFILL_CHUNK`
    // moves both together.
    let chunks = model.oneshot_chunks(&tokens[..]);
    let ppl_chunk = model.prefill_chunk_at(0);
    for chunk in chunks {
        let input = Tensor::new(chunk, device)?;
        let chunk_logits = model.forward_all_logits(&input, pos)?; // [chunk, vocab]

        let mut chunk_sum = 0.0f64;
        let mut chunk_scored = 0usize;
        // Read back in slices of HOST_READBACK_ROWS, so the host copy stays
        // the size it was at the narrowest chunk whatever the model is fed.
        for off in (0..chunk.len()).step_by(HOST_READBACK_ROWS) {
            let n = HOST_READBACK_ROWS.min(chunk.len() - off);
            let host = chunk_logits
                .narrow(0, off, n)?
                .to_dtype(DType::F32)?
                .to_device(&Device::Cpu)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            for i in 0..n {
                let p = pos + off + i; // absolute position whose logits predict tokens[p+1]
                if p + 1 >= n_tokens {
                    break; // final corpus position: no successor to score
                }
                let target = tokens[p + 1] as usize;
                let row = &host[i * vocab..(i + 1) * vocab];
                let lp = target_logprob(row, target);
                if lp.is_finite() {
                    logprobs.push(lp);
                    chunk_sum += lp;
                    chunk_scored += 1;
                } else {
                    nonfinite += 1;
                }
            }
        }
        if chunk_scored > 0 {
            per_chunk_means.push(-chunk_sum / chunk_scored as f64);
        }
        pos += chunk.len();
    }

    let n_scored = logprobs.len();
    anyhow::ensure!(n_scored > 0, "no positions scored (corpus too short?)");
    let mean_nll = -logprobs.iter().sum::<f64>() / n_scored as f64;

    let seq_len = n_tokens.min(ppl_chunk); // the prefill chunk length the runner actually saw
    let dump = json!({
        "kind": "ppl",
        "model": cli.model_label(),
        "corpus": corpus.display().to_string(),
        "moe_impl": cli.moe_impl,
        "provenance": provenance(&model, &cli.moe_impl, seq_len)?,
        "tokens": tokens,
        "n_tokens": n_tokens,
        "token_hash": token_hash(&tokens),
        "n_scored": n_scored,
        "vocab": vocab,
        "nonfinite": nonfinite,
        "mean_nll": mean_nll,
        "per_chunk_means": per_chunk_means,
    });
    std::fs::write(cli.output()?, serde_json::to_string(&dump)?)
        .with_context(|| format!("writing {}", cli.output_label()))?;
    eprintln!(
        "wrote {} (ppl, runner {}, {} tokens, {} scored, mean_nll {:.6}, {} nonfinite)",
        cli.output()?.display(),
        cli.moe_impl,
        n_tokens,
        n_scored,
        mean_nll,
        nonfinite,
    );
    Ok(())
}

/// Next-token log-probability `log_softmax(row)[target]` in f64. A numerically
/// stable logsumexp (subtract the row max). Returns a non-finite value if the
/// row itself contains non-finite logits, so the caller counts and excludes it.
fn target_logprob(row: &[f32], target: usize) -> f64 {
    let mut max = f32::NEG_INFINITY;
    for &x in row {
        if x > max {
            max = x;
        }
    }
    if !max.is_finite() {
        return f64::NAN;
    }
    let m = max as f64;
    let mut sumexp = 0.0f64;
    for &x in row {
        sumexp += (x as f64 - m).exp();
    }
    let lse = m + sumexp.ln();
    row[target] as f64 - lse
}

/// Default mode: one forward pass, dump the full last-position logits + taps.
fn run_single(cli: &Cli, mut model: XwenModel, device: &Device, vocab: usize) -> Result<()> {
    let tokens = parse_tokens(cli.tokens.as_deref().context("--tokens is required")?)?;
    anyhow::ensure!(!tokens.is_empty(), "no token ids parsed from --tokens");
    if cli.taps {
        model.set_tap_capture(true);
    }

    let input = Tensor::new(tokens.as_slice(), device)?;
    let logits_t = model.forward(&input, 0)?;
    let logits = logits_to_host(&logits_t)?;

    let top5 = topk(&logits, 5);
    let top1 = top5.first().map(|&(id, _)| id).unwrap_or(0);
    let top5_json: Vec<Value> = top5.iter().map(|&(id, v)| json!([id, v])).collect();

    let taps: Vec<Value> = if cli.taps {
        model
            .take_taps()
            .iter()
            .map(|(name, t)| tap_value(name, t))
            .collect::<Result<_>>()?
    } else {
        Vec::new()
    };

    let dump = json!({
        "model": cli.model_label(),
        "prompt": cli.prompt,
        "moe_impl": cli.moe_impl,
        "provenance": provenance(&model, &cli.moe_impl, tokens.len())?,
        "tokens": tokens,
        "n_tokens": tokens.len(),
        "vocab": vocab,
        "logits": logits,
        "top1": top1,
        "top5": top5_json,
        "taps": taps,
    });

    std::fs::write(cli.output()?, serde_json::to_string(&dump)?)
        .with_context(|| format!("writing {}", cli.output_label()))?;
    eprintln!(
        "wrote {} ({} tokens, vocab {}, {} taps) -> top1={}",
        cli.output()?.display(),
        tokens.len(),
        vocab,
        taps.len(),
        top1
    );
    Ok(())
}

/// Prefill `prompt` in one forward at position 0 and return the last-position
/// logits plus the next decode position. Mirrors `run_single`'s single-shot
/// prefill so the first decode step sees the same logits the strict gate does.
fn prefill(model: &mut XwenModel, device: &Device, prompt: &[u32]) -> Result<(Vec<f32>, usize)> {
    anyhow::ensure!(!prompt.is_empty(), "empty prompt");
    let input = Tensor::new(prompt, device)?;
    let logits = logits_to_host(&model.forward(&input, 0)?)?;
    Ok((logits, prompt.len()))
}

/// `--greedy N`: free-run greedy decode, recording at each step the token
/// produced (argmax) and the top-5 of the logits that produced it (with top-1/
/// top-2 alongside for pre-top5 readers). Runs the full N steps regardless of EOG
/// so the gate compares equal lengths.
fn run_greedy(
    cli: &Cli,
    mut model: XwenModel,
    device: &Device,
    vocab: usize,
    n: usize,
) -> Result<()> {
    let tokens = parse_tokens(
        cli.tokens
            .as_deref()
            .context("--tokens is required for --greedy")?,
    )?;
    let (mut logits, mut pos) = prefill(&mut model, device, &tokens)?;

    let mut steps: Vec<Value> = Vec::with_capacity(n);
    for i in 0..n {
        let top5 = step_top5(&logits, cli.top_n);
        let token = top5[0].0;
        let (l2, nonfinite) = logit_scale(&logits);
        let top5_json: Vec<Value> = top5.iter().map(|&(id, v)| json!([id, v])).collect();
        steps.push(json!({
            "token": token,
            "top1": [top5[0].0, top5[0].1],
            "top2": [top5[1].0, top5[1].1],
            "top5": top5_json,
            "l2": l2,
            "nonfinite": nonfinite,
        }));
        // Skip the trailing forward: the logits after the last emitted token are
        // never inspected.
        if i + 1 < n {
            let input = Tensor::new(&[token], device)?;
            logits = logits_to_host(&model.forward(&input, pos)?)?;
            pos += 1;
        }
    }

    let dump = json!({
        "kind": "greedy",
        "model": cli.model_label(),
        "prompt": cli.prompt,
        "moe_impl": cli.moe_impl,
        "provenance": provenance(&model, &cli.moe_impl, tokens.len())?,
        "tokens": tokens,
        "n_tokens": tokens.len(),
        "vocab": vocab,
        "steps": steps,
    });
    std::fs::write(cli.output()?, serde_json::to_string(&dump)?)
        .with_context(|| format!("writing {}", cli.output_label()))?;
    eprintln!(
        "wrote {} (greedy, {} prompt tokens, {} steps, runner {})",
        cli.output()?.display(),
        tokens.len(),
        n,
        cli.moe_impl
    );
    Ok(())
}

/// `--replay <greedy-dump>`: teacher-force the dump's step tokens, recording at
/// each step THIS runner's own argmax (top-1/top-2) BEFORE forcing the
/// reference token. The prompt is the greedy dump's prompt.
fn run_replay(
    cli: &Cli,
    mut model: XwenModel,
    device: &Device,
    vocab: usize,
    dump_path: &std::path::Path,
) -> Result<()> {
    let text = std::fs::read_to_string(dump_path)
        .with_context(|| format!("reading greedy dump {}", dump_path.display()))?;
    let ref_dump: Value = serde_json::from_str(&text)
        .with_context(|| format!("parsing greedy dump {}", dump_path.display()))?;
    anyhow::ensure!(
        ref_dump["kind"].as_str() == Some("greedy"),
        "--replay expects a kind:\"greedy\" dump, got kind={:?}",
        ref_dump["kind"]
    );

    let prompt: Vec<u32> = ref_dump["tokens"]
        .as_array()
        .context("greedy dump missing `tokens`")?
        .iter()
        .map(|x| {
            let n = x.as_u64().context("non-integer prompt token")?;
            u32::try_from(n).with_context(|| format!("prompt token {n} exceeds u32"))
        })
        .collect::<Result<_>>()?;
    let ref_steps = ref_dump["steps"]
        .as_array()
        .context("greedy dump missing `steps`")?;

    let (mut logits, mut pos) = prefill(&mut model, device, &prompt)?;

    let mut steps: Vec<Value> = Vec::with_capacity(ref_steps.len());
    for (i, step) in ref_steps.iter().enumerate() {
        let forced_raw = step["token"]
            .as_u64()
            .with_context(|| format!("step {i} missing `token`"))?;
        let forced = u32::try_from(forced_raw)
            .with_context(|| format!("step {i} token {forced_raw} exceeds u32"))?;
        let top5 = step_top5(&logits, cli.top_n);
        let (l2, nonfinite) = logit_scale(&logits);
        let top5_json: Vec<Value> = top5.iter().map(|&(id, v)| json!([id, v])).collect();
        steps.push(json!({
            "top1": [top5[0].0, top5[0].1],
            "top2": [top5[1].0, top5[1].1],
            "top5": top5_json,
            "forced_token": forced,
            "l2": l2,
            "nonfinite": nonfinite,
        }));
        // Force the reference token to keep the two sequences aligned. The
        // trailing force is still executed only when another step follows.
        if i + 1 < ref_steps.len() {
            let input = Tensor::new(&[forced], device)?;
            logits = logits_to_host(&model.forward(&input, pos)?)?;
            pos += 1;
        }
    }

    let dump = json!({
        "kind": "replay",
        "model": cli.model_label(),
        "prompt": cli.prompt,
        "moe_impl": cli.moe_impl,
        "provenance": provenance(&model, &cli.moe_impl, prompt.len())?,
        "tokens": prompt,
        "n_tokens": prompt.len(),
        "vocab": vocab,
        "steps": steps,
    });
    std::fs::write(cli.output()?, serde_json::to_string(&dump)?)
        .with_context(|| format!("writing {}", cli.output_label()))?;
    eprintln!(
        "wrote {} (replay of {}, {} prompt tokens, {} steps, runner {})",
        cli.output()?.display(),
        dump_path.display(),
        prompt.len(),
        ref_steps.len(),
        cli.moe_impl
    );
    Ok(())
}

/// Rows of logits copied to the host at a time by the modes that read every
/// position. A wide prefill chunk is still fed to the model whole; only the
/// readback is sliced, at the widest chunk the dumps ran before any checkpoint
/// took a wider one.
const HOST_READBACK_ROWS: usize = 2048;

/// `--all-positions`: the xwen side of the per-position parity comparison
/// (docs/parity.md), in the format `scripts/llama-logits-all.cpp` writes so one
/// comparison reads both. One chunked prefill over the ids at the model's own
/// prefill chunk (positions continuous, cache never reset), `forward_all_logits`
/// per chunk; rows stream to `<out>.f32` as they are produced, so a long prompt
/// never needs its `[n, vocab]` f32 in memory at once.
fn run_all_positions(
    cli: &Cli,
    mut model: XwenModel,
    device: &Device,
    vocab: usize,
    model_path: &std::path::Path,
    ids_path: &std::path::Path,
    out: &std::path::Path,
) -> Result<()> {
    use std::io::Write;

    let text = std::fs::read_to_string(ids_path)
        .with_context(|| format!("reading the id file {}", ids_path.display()))?;
    let tokens = parse_tokens(&text)?;
    let n_tokens = tokens.len();
    anyhow::ensure!(n_tokens >= 1, "{} holds no token ids", ids_path.display());
    anyhow::ensure!(
        n_tokens <= model.max_ctx(),
        "{n_tokens} tokens but max_ctx is {} — raise --max-ctx (the pass is one continuous \
         context, never truncated)",
        model.max_ctx()
    );
    if let Some(&bad) = tokens.iter().find(|&&t| t as usize >= vocab) {
        anyhow::bail!("token id {bad} is outside the vocabulary of {vocab}");
    }

    let with_ext = |ext: &str| {
        let mut s = out.as_os_str().to_owned();
        s.push(ext);
        PathBuf::from(s)
    };
    let f32_path = with_ext(".f32");
    let mut f32_out = std::io::BufWriter::new(
        std::fs::File::create(&f32_path)
            .with_context(|| format!("creating {}", f32_path.display()))?,
    );

    // The generate path's own chunks. The sidecar records the configured
    // width, the one a prefill from position 0 starts with, whatever the
    // prompt's length: a pinned width, the checkpoint's wide chunk, or the
    // architecture's.
    let chunks = model.oneshot_chunks(&tokens[..]);
    let chunk = model.prefill_chunk_at(0);
    let mut argmax: Vec<u32> = Vec::with_capacity(n_tokens);
    let mut last_row: Vec<f32> = Vec::new();
    let mut nonfinite: u64 = 0;
    let mut pos = 0usize;
    let started = std::time::Instant::now();
    for c in chunks {
        let input = Tensor::new(c, device)?;
        let logits = model.forward_all_logits(&input, pos)?; // [chunk, vocab]
        anyhow::ensure!(
            logits.dims() == [c.len(), vocab],
            "forward_all_logits returned {:?} for a {}-token chunk at vocab {vocab}",
            logits.dims(),
            c.len()
        );
        // Read back in slices of HOST_READBACK_ROWS: the model is fed the
        // generate path's chunk and the host holds no more than it did at the
        // narrowest one.
        for off in (0..c.len()).step_by(HOST_READBACK_ROWS) {
            let n = HOST_READBACK_ROWS.min(c.len() - off);
            let host = logits
                .narrow(0, off, n)?
                .to_dtype(DType::F32)?
                .to_device(&Device::Cpu)?;
            let rows = host.to_vec2::<f32>()?;
            for row in &rows {
                let mut bytes = Vec::with_capacity(row.len() * 4);
                for &x in row {
                    if !x.is_finite() {
                        nonfinite += 1;
                    }
                    bytes.extend_from_slice(&x.to_le_bytes());
                }
                f32_out.write_all(&bytes)?;
                argmax.push(topk(row, 1)[0].0);
            }
            last_row = rows.into_iter().last().unwrap_or_default();
        }
        pos += c.len();
    }
    f32_out.flush()?;
    drop(f32_out);
    let elapsed = started.elapsed().as_secs_f64();

    let top5 = topk(&last_row, 5.min(vocab));
    let argmax_json = json!({
        "n_tokens": n_tokens,
        "argmax": argmax,
        "top5_last": top5.iter().map(|&(id, logit)| json!({"id": id, "logit": logit})).collect::<Vec<_>>(),
    });
    let am_path = with_ext(".argmax.json");
    std::fs::write(&am_path, serde_json::to_string_pretty(&argmax_json)?)
        .with_context(|| format!("writing {}", am_path.display()))?;

    let attn = model
        .qwen3_parts()
        .map(|p| p.attn_impl().label())
        .unwrap_or("trunk");
    let checkpoint = model.checkpoint_id();
    let meta = json!({
        "tool": "logits-dump",
        "mode": "all-positions",
        "n_tokens": n_tokens,
        "n_vocab": vocab,
        "dtype": "f32",
        "layout": "[n_tokens, n_vocab] row-major little-endian",
        "backend": "xwen-metal",
        "model_path": model_path.display().to_string(),
        "model_name": cli.model.registry().map(|m| m.full_name()),
        "checkpoint_id": format!("{}:{}", checkpoint.dir_name(), checkpoint.file_len()),
        "ids_path": ids_path.display().to_string(),
        "prefill_chunk": chunk,
        "kv_type": "f16",
        "attn": attn,
        "attn_mm": model.attn_mm(),
        "moe_impl": cli.moe_impl,
        "nonfinite": nonfinite,
        "seconds": elapsed,
        "provenance": provenance(&model, &cli.moe_impl, n_tokens)?,
    });
    let meta_path = with_ext(".json");
    std::fs::write(&meta_path, serde_json::to_string_pretty(&meta)?)
        .with_context(|| format!("writing {}", meta_path.display()))?;
    eprintln!(
        "logits-dump: {n_tokens} positions x {vocab} logits in {elapsed:.2}s -> {} (+ .json, .argmax.json)",
        f32_path.display()
    );
    Ok(())
}
