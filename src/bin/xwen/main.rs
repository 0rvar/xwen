mod repl;

use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use clap::{Parser, Subcommand};

use xwen::batch::{BatchRequest, BatchResponse};
use xwen::chat::{ChatOptions, Message, ReasoningEffort, ThinkingEntry, build_prompt_with_spans};
use xwen::checkpoint::CheckpointSource;
use xwen::config::Identity;
use xwen::dflash::DflashDrafter;
use xwen::generate::{Generator, SpecParams};
use xwen::gguf;
use xwen::hub::{Model, ModelRef};
use xwen::metrics::{self, RunRecord};
use xwen::mtp::MtpDrafter;
use xwen::ops::ExpertRunner;
use xwen::sampler::SamplerOptions;
use xwen::serve::config::{CliOverrides, DraftMode, ServeToml};

/// The `--max-ctx` default on every one-shot surface — `generate`, `chat` and
/// `batch` — which had three separate copies of the number and no way to keep
/// them agreeing. A ceiling, not an allocation: the KV cache starts at
/// `KV_INITIAL_CTX` positions and doubles on demand, so this costs memory only
/// when a prompt actually reaches it.
///
/// It is deliberately BELOW the 262144 the blessed checkpoints were converted
/// with, and below serve's own default: a one-shot run has no operator watching
/// a dashboard, and 131072 is the length the envelope has been measured at
/// (docs/perf-state.md, "Long context"). `XwenModel::load` clamps whatever this
/// resolves to against the file's `n_ctx_train`, so a checkpoint converted
/// smaller is trimmed rather than run past its rope table.
const DEFAULT_MAX_CTX: usize = 131072;

#[derive(Parser)]
#[command(
    name = "xwen",
    about = "Qwen inference on Metal, defaulting to Qwen3.8-Flash-Next. Bare \
             `xwen` serves over HTTP with the live dashboard; subcommands cover \
             everything else.",
    args_conflicts_with_subcommands = true
)]
struct Cli {
    #[command(subcommand)]
    cmd: Option<Cmd>,
    /// A bare `xwen` is `xwen serve`, so serve's flags parse at the top
    /// level too (`xwen --no-tui`, `xwen --port 8080`).
    #[command(flatten)]
    serve: ServeArgs,
}

/// Which checkpoint to run.
#[derive(Parser)]
struct ModelArgs {
    /// The checkpoint: a registry name, or a path. Names are the aliases
    /// `flash-next` (Qwen3.8-Flash-Next, EXPERIMENTAL and without a drafter),
    /// `27b`, `35b`, `35b-uncensored`, `3.8-27b`, `qwen3-4b` (hybrid thinking),
    /// `qwen3-4b-instruct-2507` (no thinking), `flint` (Recursive's Flint,
    /// without a drafter) and `qwen4-35b` (Qwen4-35B-A3B at Q8_0, drafted by its
    /// MTP head on `--draft official`), plus `zimage-turbo-encoder` and
    /// `qwen-image-2.1-encoder` (text encoders: `xwen encode-text` only) and
    /// `zimage-turbo` and `qwen-image-2.1` (diffusion pipelines: `xwen image`).
    /// Each checkpoint's full name works too. A named checkpoint is ensured in
    /// the Hugging Face cache, downloaded on first use and cached forever after.
    /// Anything else is a path, to a GGUF or to a safetensors directory, and then
    /// the CHECKPOINT says which one it is. A file or directory named like an
    /// alias is reachable as `./name`.
    #[arg(short, long, value_name = "NAME|PATH")]
    model: Option<ModelRef>,
}

impl ModelArgs {
    /// The registry checkpoint `--model` named, when it named one. `None` for
    /// a path as much as for silence: a path's identity is the file's to state.
    fn named(&self) -> Option<Model> {
        self.model.as_ref().and_then(ModelRef::registry)
    }

    /// The path `--model` named, when it named one.
    fn path(&self) -> Option<PathBuf> {
        self.model
            .as_ref()
            .and_then(ModelRef::path)
            .map(Path::to_path_buf)
    }
}

/// Shared sampling knobs. The model card keys its recommended sampling to
/// thinking on/off, so the defaults are mode-dependent and cannot live on the
/// flags themselves (the same rationale as DraftArgs' per-model defaults):
/// each unset flag resolves against `SamplerOptions::recommended` for the
/// run's thinking mode.
#[derive(Parser)]
struct SamplingArgs {
    /// Sampling temperature (default: 1.0 with thinking, 0.7 with --no-think).
    #[arg(long)]
    temp: Option<f64>,
    /// Top-k truncation (default: 20 in both modes).
    #[arg(long)]
    top_k: Option<usize>,
    /// Top-p nucleus truncation (default: 0.95 with thinking, 0.80 with
    /// --no-think).
    #[arg(long)]
    top_p: Option<f64>,
    /// Presence penalty: subtracted from the logit of every token the reply has
    /// already produced, once per distinct token, and 0 to turn it off. The
    /// default is the checkpoint's own — 1.5 with --no-think everywhere; with
    /// thinking, 1.5 on Qwen3.6-35B-A3B and 0 on the rest.
    #[arg(long)]
    presence_penalty: Option<f64>,
    #[arg(long, default_value_t = 42)]
    seed: u64,
}

impl SamplingArgs {
    /// Resolve the flags over the recommended set for `model` in `thinking`
    /// mode. A caller with no chat mode at all (a raw prompt) passes `true`:
    /// the thinking set is the historical default, so those paths sample as
    /// they always have.
    ///
    /// The checkpoint is a parameter because one of the card values — the
    /// presence penalty — differs between them; the other three do not.
    fn options(&self, model: Model, thinking: bool) -> SamplerOptions {
        let recommended = SamplerOptions::recommended_for(model, thinking);
        SamplerOptions {
            temperature: self.temp.unwrap_or(recommended.temperature),
            top_k: self.top_k.unwrap_or(recommended.top_k),
            top_p: self.top_p.unwrap_or(recommended.top_p),
            presence_penalty: self
                .presence_penalty
                .unwrap_or(recommended.presence_penalty),
            seed: self.seed,
        }
    }
}

/// A [`ReasoningEffort`] as a CLI value: the levels the 3.8 and Qwen4 templates
/// take between them. Which of them a checkpoint's own template has is checked
/// once the checkpoint is known ([`ThinkArgs::chat_options`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
enum EffortArg {
    Low,
    Medium,
    High,
    Xhigh,
}

impl From<EffortArg> for ReasoningEffort {
    fn from(effort: EffortArg) -> Self {
        match effort {
            EffortArg::Low => Self::Low,
            EffortArg::Medium => Self::Medium,
            EffortArg::High => Self::High,
            EffortArg::Xhigh => Self::Xhigh,
        }
    }
}

/// Chat-template knobs shared by the chat-mode commands (generate and chat).
#[derive(Parser)]
struct ThinkArgs {
    /// Answer without thinking: the prompt closes an empty <think> block ahead
    /// of the reply, and sampling switches to the instruct defaults
    /// (temp 0.7 / top_p 0.80).
    #[arg(long)]
    no_think: bool,
    /// Reasoning-effort level rendered into the chat template (default: the
    /// template's own, xhigh on Qwen 3.8 and high on Qwen4). A system-preamble
    /// instruction with no budget semantics. Qwen 3.8 takes low, medium and
    /// xhigh; Qwen4 takes low, high and xhigh, and refuses a level together
    /// with --no-think. The 3.6 template has no such parameter, so the flag is
    /// a startup error on a 3.6 checkpoint.
    #[arg(long, value_name = "low|medium|high|xhigh")]
    reasoning_effort: Option<EffortArg>,
}

impl ThinkArgs {
    /// The checkpoint's [`ChatOptions`] with these knobs applied.
    ///
    /// A supplied `--reasoning-effort` on a checkpoint whose template has no
    /// such parameter is refused rather than ignored — the flag would change
    /// nothing, and this repo's flags cross-check instead of shrugging. Unset, the default level renders nothing on 3.6
    /// anyway, so there is nothing to refuse.
    ///
    /// On a template that does take one, the two things it raises on are
    /// startup errors here: a level outside its own set (`high` on 3.8,
    /// `medium` on Qwen4), and on Qwen4 a level together with `--no-think`,
    /// which that template renders as the effort `off`.
    fn chat_options(&self, size: Model) -> Result<ChatOptions> {
        self.chat_options_for(size.chat_dialect(), size.full_name())
    }

    /// [`ThinkArgs::chat_options`] for a dialect, `name` being the checkpoint
    /// the errors name.
    fn chat_options_for(
        &self,
        dialect: xwen::chat::ChatDialect,
        name: &str,
    ) -> Result<ChatOptions> {
        use xwen::chat::{EffortDefaults, EffortRefusal, EffortRequest};
        let mut opts = ChatOptions::for_dialect(dialect);
        let effort = self.reasoning_effort.map(ReasoningEffort::from);
        // The flags are the request: `--no-think` is an explicit off, its
        // absence says nothing, and the CLI's own default is thinking on.
        let resolved = dialect
            .resolve_effort(
                self.no_think.then_some(false),
                effort.map(EffortRequest::Level),
                EffortDefaults {
                    thinking: true,
                    effort: None,
                },
            )
            .map_err(|refusal| {
                let effort = effort.map(|e| e.to_string()).unwrap_or_default();
                match refusal {
                    EffortRefusal::NoParameter => anyhow::anyhow!(
                        "--reasoning-effort {effort}: {name} renders a chat template with no \
                         reasoning_effort parameter (it is a Qwen 3.8 template feature, and \
                         Qwen4's)",
                    ),
                    EffortRefusal::LevelWithThinkingOff(error) => anyhow::Error::new(error)
                        .context(format!(
                            "--reasoning-effort {effort} with --no-think on {name}"
                        )),
                    other => anyhow::Error::new(other)
                        .context(format!("--reasoning-effort {effort} on {name}")),
                }
            })?;
        opts.enable_thinking = resolved.thinking;
        if let Some(effort) = resolved.effort {
            opts.reasoning_effort = effort;
        }
        Ok(opts)
    }

    /// Cross-check the think-budget flags against `--no-think`.
    ///
    /// Both budgets govern the open `<think>` block, which a no-think prompt
    /// closes itself before the reply begins. The floor would then just ban the
    /// EOG ids and suppress stopping, and the armed ceiling would wait for a
    /// decoded `</think>` that never comes, eventually forcing its wrap-up
    /// sentence and a stray `</think>` into the answer (serve guards the same
    /// hazard by dropping the budget when the prompt does not start in
    /// thinking) — so the combination is a startup error, same rule as the
    /// `--raw` combos.
    fn check_think_budgets(&self, min_think: usize, max_think: usize) -> Result<()> {
        if !self.no_think {
            return Ok(());
        }
        if min_think > 0 {
            bail!(
                "--min-think {min_think} is meaningless with --no-think: the floor holds the \
                 model inside the chat template's <think> block, which --no-think closes before \
                 the reply begins"
            );
        }
        if max_think > 0 {
            bail!(
                "--max-think {max_think} is meaningless with --no-think: the ceiling steers the \
                 model out of the chat template's <think> block, which --no-think closes before \
                 the reply begins"
            );
        }
        Ok(())
    }
}

/// DFlash speculative-decode knobs. Speculation is opt-OUT on xwen: decoding
/// speculates with the checkpoint's official drafter unless `--no-draft` says
/// otherwise, and `--draft <gguf>` swaps in a custom one. Per checkpoint,
/// though — [`Model::draft_default_on`] decides what silence means, and it is
/// false on the 35B-A3B, where `--draft official` is the opt-IN.
#[derive(Parser)]
struct DraftArgs {
    /// Speculate with a custom drafter GGUF — either kind, a DFlash sidecar or
    /// an MTP head — instead of the checkpoint's official one (which the literal
    /// `official`, and the default, select).
    #[arg(long, value_name = "GGUF", conflicts_with = "no_draft")]
    draft: Option<PathBuf>,
    /// Decode without speculation. Drafting is on by default on the 27B (+46 to
    /// +52%, 2026-08-08) and the 3.8-27B (+44 to +45% on code, +37 to +38% on
    /// chat, 2026-08-15), each at its own fitted defaults. NOT on the 35B-A3B
    /// since 2026-09-06: its drafted arm now reads below plain at every length,
    /// the router gemv having lifted plain decode past what the drafting
    /// defaults were fitted against, so `--draft official` is what turns it on
    /// there. Not on qwen4-35b either, whose MTP head attaches on the same
    /// flag: greedy it reads at or above plain (+0.6% at worst over 18 prompts,
    /// class medians +2.5 to +15.0%), and at the default sampling below plain
    /// on most prompts (2026-12-12).
    /// See docs/decisions.md, "Speculative decoding".
    #[arg(long)]
    no_draft: bool,
    /// Max draft tokens proposed per verify round. The default is per-model,
    /// because the two drafter kinds have opposite economics: 15 on the DFlash
    /// checkpoints, whose sidecar proposes a whole block in one forward (and
    /// where this is clamped to block_size-1 anyway), and 4 on 3.8-27b, whose
    /// MTP head pays a forward per step (fitted 2026-08-15; depths 5, 6 and 8
    /// all measured worse), and 3 on qwen4-35b (fitted 2026-12-11 over depths
    /// 1 to 4; it is llama.cpp's chain default too).
    #[arg(long)]
    draft_max: Option<usize>,
    /// Discard a round's whole draft if fewer than this many are collected.
    #[arg(long, default_value_t = 0)]
    draft_min: usize,
    /// Stop drafting at the first token whose full-vocab softmax prob is below
    /// this. Adaptive draft length; the default is per-model — 0.5 for 27b, 0.3
    /// for 35b (both fitted 2026-08-08), 0.7 for 3.8-27b, 0.5 for qwen4-35b.
    #[arg(long)]
    draft_p_min: Option<f32>,
    /// Auto-pause speculation when its wall-clock cost per committed token
    /// exceeds a plain decode step's cost times this factor (keeps `--draft`
    /// from losing to plain decode on low-acceptance text). With auto-pause on,
    /// temperature>0 runs are not run-to-run reproducible for a fixed seed
    /// (which rounds batch-verify depends on wall-clock timing, and batched
    /// rounds differ from plain at near-ties); `0` disables auto-pause (always
    /// draft) and restores fully deterministic fixed-seed behavior. The
    /// default is per-model: 1.0, and 0 on qwen4-35b, where greedy runs
    /// measured pausing slower than never pausing on every prompt class.
    #[arg(long)]
    draft_pause_margin: Option<f32>,
    /// Positions the drafter's KV cache is sized for (capped at --max-ctx),
    /// which is also the drafting depth limit: past this many tokens of
    /// context, decode continues plain. The drafter forward's cost grows
    /// linearly with depth while its proposal quality collapses, so beyond
    /// the default drafting is a pure loss on every text. Default: 8192, and
    /// the checkpoint's whole usable context on Qwen4-35B-A3B, whose head is a
    /// trunk layer and costs 896 bytes a position up front.
    #[arg(long, value_name = "TOKENS")]
    draft_ctx: Option<usize>,
}

impl DraftArgs {
    /// `size` supplies the drafting floor for a run that did not pass
    /// `--draft-p-min`: it is fitted per checkpoint, so the flag's default
    /// cannot live on the flag itself. A checkpoint that ships no sidecar has
    /// no fitted floor either — only a custom `--draft` reaches this for one —
    /// so that falls back to the shared base.
    fn params(&self, size: Model) -> SpecParams {
        let base = SpecParams::default();
        SpecParams {
            draft_max: self
                .draft_max
                .or_else(|| size.draft_max_default())
                .unwrap_or(base.draft_max),
            draft_min: self.draft_min,
            draft_p_min: self
                .draft_p_min
                .or_else(|| size.draft_p_min_default())
                .unwrap_or(base.draft_p_min),
            pause_margin: self
                .draft_pause_margin
                .unwrap_or(size.draft_pause_margin_default()),
        }
    }
}

#[derive(Subcommand)]
enum Cmd {
    /// Ensure the official model + drafter sidecar are in the Hugging Face
    /// cache (idempotent: anything already cached is not touched), then print
    /// their paths. Every command does this lazily for whatever it needs; this
    /// just prefetches. With no --model that is the default checkpoint,
    /// Qwen3.8-Flash-Next: four shards and 111 GB, so name one for anything
    /// smaller. Takes a registry name only: a path is already on disk.
    Fetch {
        #[command(flatten)]
        select: ModelArgs,
    },
    /// Download a registered model into the Hugging Face cache, sharing the
    /// same resumable transfer path as Hugging Face LoRA downloads.
    FetchModel {
        /// Registry model name or CLI alias. Downloads weights only into the HF cache.
        model: Model,
    },
    /// Download a LoRA into `$XWEN_LORA_DIR` (or the default local LoRA
    /// directory). Accepts an HTTPS `.safetensors` URL or a Hugging Face
    /// `owner/repository` containing exactly one root-level adapter.
    FetchLora {
        /// Direct HTTPS URL or Hugging Face `owner/repository`.
        source: String,
    },
    /// Summarize the per-run metrics history: what every generate, chat, batch
    /// and served request cost, grouped and totalled.
    ///
    /// Every surface appends one record per run to
    /// `$HOME/.local/state/xwen/metrics.jsonl`. `XWEN_METRICS_FILE` names
    /// another file, or says `off` (in any casing) to record nothing at all;
    /// setting it to an empty string counts as not setting it.
    ///
    /// A run recorded under `XWEN_METRICS_TAG` was driven by a harness rather
    /// than asked for: the bench and parity scripts set it, and those runs go
    /// to `metrics-<tag>.jsonl` beside the default file. So this report covers
    /// real use, `--tag <name>` reads one harness's file and `--all-tags`
    /// reads every history in the directory at once.
    Stats {
        /// What a row covers: day|week|month|model|surface|client|session|agent|all.
        #[arg(long, default_value = "day")]
        by: String,
        /// Only runs since this point: `24h`, `7d`, `4w`, or `YYYY-MM-DD`
        /// (local midnight of that day).
        #[arg(long)]
        since: Option<String>,
        /// Only runs on this checkpoint, named exactly as the table spells it.
        #[arg(long)]
        model: Option<String>,
        /// Only runs on this surface, e.g. `generate` or `serve:openai`.
        #[arg(long)]
        surface: Option<String>,
        /// Only runs whose client id contains this text. A substring, because
        /// the raw ids are long.
        #[arg(long)]
        client: Option<String>,
        /// Only runs whose session id contains this text.
        #[arg(long)]
        session: Option<String>,
        /// Read the runs a harness recorded under this tag (`bench`,
        /// `parity`), instead of the real use the default report covers.
        #[arg(long, conflicts_with = "all_tags")]
        tag: Option<String>,
        /// Report on real use and every harness at once. With no `--file` and
        /// no `XWEN_METRICS_FILE` that is every history in the state directory;
        /// where either names a file, that one file is what is read and this
        /// asks for all of it.
        #[arg(long)]
        all_tags: bool,
        /// Print the rows as JSON instead of a table.
        #[arg(long)]
        json: bool,
        /// Read this history instead of the configured one. Reading only —
        /// nothing is ever recorded to it.
        #[arg(long)]
        file: Option<PathBuf>,
    },
    /// Dump GGUF metadata and tensor listing.
    Inspect {
        #[command(flatten)]
        select: ModelArgs,
    },
    /// One-shot generation from a prompt.
    Generate {
        #[command(flatten)]
        select: ModelArgs,
        #[arg(short, long)]
        prompt: String,
        /// Custom tokenizer.json (default: the checkpoint tokenizer embedded
        /// in the binary).
        #[arg(long)]
        tokenizer: Option<PathBuf>,
        #[arg(short = 'n', long, default_value_t = 512)]
        max_tokens: usize,
        #[arg(long, default_value = "fused")]
        moe_impl: String,
        /// Context ceiling in tokens. A ceiling, not an allocation: the KV
        /// cache starts small and grows on demand, so a large value costs
        /// memory only when a prompt actually reaches it.
        #[arg(long, default_value_t = DEFAULT_MAX_CTX)]
        max_ctx: usize,
        /// Skip the chat template and feed the prompt raw (no BOS — Qwen never
        /// prepends one).
        #[arg(long)]
        raw: bool,
        #[arg(long)]
        stats: bool,
        /// Force at least this many decode tokens of <think> reasoning before
        /// `</think>` (or an EOG) may be sampled; 0 lets the model decide.
        /// Meaningful only without --raw (the chat template ends the prompt
        /// inside an open <think> block).
        #[arg(long, default_value_t = 0)]
        min_think: usize,
        /// Steer the model out of its <think> block within about this many
        /// decode tokens: wait words are biased down from 70% of the budget,
        /// `</think>` is pulled up from 80%, and past the budget a transition
        /// sentence plus `</think>` are injected at the next sentence boundary.
        /// 0 lets the model reason as long as it likes.
        #[arg(long, default_value_t = 0)]
        max_think: usize,
        /// Ban every token whose text contains this string (repeatable).
        /// Byte-level BPE can still spell a banned glyph out of raw byte
        /// tokens, so this suppresses the common spellings, not every possible
        /// one. Structural tokens are never banned, and the sentences
        /// --max-think injects bypass the ban.
        #[arg(long)]
        ban_string: Vec<String>,
        #[command(flatten)]
        think: ThinkArgs,
        #[command(flatten)]
        sampling: SamplingArgs,
        #[command(flatten)]
        draft: DraftArgs,
    },
    /// Interactive chat REPL.
    Chat {
        #[command(flatten)]
        select: ModelArgs,
        /// Custom tokenizer.json (default: the checkpoint tokenizer embedded
        /// in the binary).
        #[arg(long)]
        tokenizer: Option<PathBuf>,
        #[arg(short = 'n', long, default_value_t = 2048)]
        max_tokens: usize,
        #[arg(long, default_value = "fused")]
        moe_impl: String,
        /// Context ceiling in tokens. A ceiling, not an allocation: the KV
        /// cache starts small and grows on demand, so a large value costs
        /// memory only when a prompt actually reaches it.
        #[arg(long, default_value_t = DEFAULT_MAX_CTX)]
        max_ctx: usize,
        /// Show the model's <think> reasoning (dimmed) instead of hiding it.
        #[arg(long)]
        show_thinking: bool,
        /// Force at least this many decode tokens of <think> reasoning per
        /// turn before `</think>` (or an EOG) may be sampled; 0 lets the
        /// model decide (it skips reasoning on conversational prompts).
        #[arg(long, default_value_t = 0)]
        min_think: usize,
        /// Steer the model out of its <think> block within about this many
        /// decode tokens per turn: wait words are biased down from 70% of the
        /// budget, `</think>` is pulled up from 80%, and past the budget a
        /// transition sentence plus `</think>` are injected at the next
        /// sentence boundary. 0 lets the model reason as long as it likes.
        #[arg(long, default_value_t = 0)]
        max_think: usize,
        /// Ban every token whose text contains this string, for the whole
        /// session (repeatable). Byte-level BPE can still spell a banned glyph
        /// out of raw byte tokens, so this suppresses the common spellings, not
        /// every possible one. Structural tokens are never banned, and the
        /// sentences --max-think injects bypass the ban.
        #[arg(long)]
        ban_string: Vec<String>,
        #[command(flatten)]
        think: ThinkArgs,
        #[command(flatten)]
        sampling: SamplingArgs,
        #[command(flatten)]
        draft: DraftArgs,
    },
    /// Answer a batch of chat items that share a prompt prefix: one JSON
    /// request on stdin, one JSON response on stdout.
    ///
    /// The items' shared prefix is prefilled once and the KV cache snapshotted
    /// there; every item then restores that snapshot and prefills only its own
    /// tail, so a run of N questions about the same document costs one prefill
    /// of it rather than N. Which checkpoint to run comes from the payload
    /// (`"model": "27b"` / `"35b"`), not from a flag — one request is one
    /// model's work — or from the `-m` file's own identity when one is given.
    /// A payload naming nothing gets the same zero-flag checkpoint `xwen serve`
    /// resolves, the two surfaces moving cache state for the same reasons.
    /// Sampling defaults to greedy and thinking to off, so a batch is
    /// reproducible and a tight token budget goes to the answer.
    ///
    /// Progress lines go to stderr; stdout carries the JSON alone. Setting
    /// XWEN_BATCH_NO_CACHE runs every item from a reset cache instead, which is
    /// the A/B lever for what the snapshot actually saves. The two arms decode
    /// the same answer but not always the same bytes: an item's short tail
    /// prefill takes a different MoE matmul kernel than one long prefill does,
    /// which flips the occasional near-tie (see the batch module's docs).
    Batch {
        /// The checkpoint, by registry name or by path (a GGUF, or a safetensors
        /// directory). Default: the checkpoint the payload names, ensured in the
        /// Hugging Face cache, downloaded on first use and cached forever after.
        /// The payload's `model` is the cross-check either way: it must agree
        /// with the name given here, or with what the file at the path says it
        /// is. A file or directory named like an alias is reachable as `./name`.
        #[arg(short, long, value_name = "NAME|PATH")]
        model: Option<ModelRef>,
        /// Custom tokenizer.json (default: the checkpoint tokenizer embedded
        /// in the binary).
        #[arg(long)]
        tokenizer: Option<PathBuf>,
        #[arg(long, default_value = "fused")]
        moe_impl: String,
        /// Context ceiling in tokens. A ceiling, not an allocation: the KV
        /// cache starts small and grows on demand, so a large value costs
        /// memory only when a prompt actually reaches it.
        #[arg(long, default_value_t = DEFAULT_MAX_CTX)]
        max_ctx: usize,
        #[command(flatten)]
        draft: DraftArgs,
    },
    /// Serve the model over HTTP (Anthropic Messages + OpenAI Chat Completions).
    Serve(ServeArgs),
    /// Encode a prompt into hidden states, as a diffusion pipeline's text
    /// encoder does: render it as one user turn in the checkpoint's chat
    /// template, tokenize with the checkpoint's own tokenizer, run the
    /// layers up to the requested hidden state and write `hidden` [T, hidden]
    /// bf16 plus `input_ids` [T] i64 to a safetensors file.
    EncodeText {
        /// The Qwen3 checkpoint to encode with, by registry name or by path.
        /// Names: zimage-turbo-encoder (the Z-Image text encoder; the default
        /// here, unlike every other command), qwen-image-2.1-encoder (the
        /// Qwen-Image 2.1 text encoder), qwen3-4b or qwen3-4b-instruct-2507, each
        /// ensured in the Hugging Face cache. `zimage-turbo` and
        /// `qwen-image-2.1`, the whole diffusion pipelines, encode with their
        /// text encoder. A path is a Hugging Face safetensors directory, or a
        /// diffusion snapshot root, which means the `text_encoder/` inside it; a
        /// directory named like an alias is reachable as `./name`. A GGUF
        /// checkpoint has no hidden-state encoder.
        #[arg(short, long, value_name = "NAME|PATH")]
        model: Option<ModelRef>,
        /// The HF `hidden_states` index to return: 0 is the embedding output,
        /// N the residual after layer N-1 (before the final norm), and 36 the
        /// output of the whole stack: normed, except on qwen-image-2.1-encoder,
        /// whose pipeline reads it BEFORE the final norm. Default: what the
        /// checkpoint's pipeline reads (35 on zimage-turbo-encoder, 36 on
        /// qwen-image-2.1-encoder), or the normed output on a plain language
        /// model.
        #[arg(long)]
        layer: Option<usize>,
        /// The prompt text.
        #[arg(long, conflicts_with = "prompt_file")]
        prompt: Option<String>,
        /// Read the prompt from this file instead, verbatim.
        #[arg(long)]
        prompt_file: Option<PathBuf>,
        /// The safetensors file to write.
        #[arg(short, long)]
        output: PathBuf,
        /// Context ceiling in tokens (the prompt must fit; an encoder entry
        /// truncates to its pipeline's own limit first).
        #[arg(long, default_value_t = DEFAULT_MAX_CTX)]
        max_ctx: usize,
        /// Also print the rendered prompt and the token ids to stderr.
        #[arg(long)]
        verbose: bool,
    },
    /// Generate an image with Z-Image-Turbo (the default) or Qwen-Image 2.1
    /// (`--model qwen-image-2.1`): encode the prompt with the pipeline's text
    /// encoder (the same render and hidden state `encode-text` produces), run
    /// the diffusion transformer for `--steps` flow-matching steps from seeded
    /// noise, decode with the VAE and write a PNG, all on the Metal device.
    /// Z-Image keeps its encoder resident; Qwen-Image 2.1 frees its 15 GB
    /// encoder before the transformer loads.
    Image {
        /// The prompt text.
        #[arg(long)]
        prompt: String,
        /// Output width in pixels. Z-Image: a multiple of 16 whose cell count
        /// with the height is a multiple of 32 (1024x1024, 1024x768, 512x512,
        /// ...). Qwen-Image 2.1: a multiple of 32. Both default to 1024x1024.
        #[arg(long)]
        width: Option<usize>,
        /// Output height in pixels (same rule as --width).
        #[arg(long)]
        height: Option<usize>,
        /// Denoising steps. The default is the pipeline's own: 8 on Z-Image,
        /// which is what the Turbo release is fitted for, and 40 on Qwen-Image
        /// 2.1, which is what its reference pipeline samples with.
        #[arg(long)]
        steps: Option<usize>,
        /// Noise seed; a random one is drawn and printed when omitted. A seed
        /// here is xwen's own draw, unrelated to a torch seed.
        #[arg(long)]
        seed: Option<u64>,
        /// The PNG to write.
        #[arg(short, long, default_value = "out.png")]
        out: PathBuf,
        /// The text-to-image checkpoint, by registry name (zimage-turbo, the
        /// default, or qwen-image-2.1) or by path: a snapshot root, the
        /// directory holding `model_index.json`, `transformer/`, `vae/` and
        /// `text_encoder/`, whose `model_index.json` says which pipeline it is.
        /// A directory named like an alias is reachable as `./name`.
        #[arg(short, long, value_name = "NAME|PATH")]
        model: Option<ModelRef>,
        /// A safetensors file whose `latents` tensor, `[1, 16, H/8, W/8]` f32
        /// (`[1, 64, H/16, W/16]` on Qwen-Image 2.1), replaces the seeded
        /// noise — for comparing against a reference run that started from the
        /// same latent.
        #[arg(long)]
        latents: Option<PathBuf>,
        /// A safetensors file whose `cap_feats` tensor, `[T, 2560]` (`[T, 4096]`
        /// on Qwen-Image 2.1), replaces the text encoder's output; the encoder is not loaded and the prompt
        /// is ignored. With `--latents` this makes the run a pure transformer
        /// comparison against a reference that read the same two files.
        #[arg(long)]
        cap_feats: Option<PathBuf>,
        /// A directory to write the run's step-0 velocity
        /// (`velocity0.safetensors`, key `velocity`) and final latent
        /// (`latents-final.safetensors`, key `latents`) into, both f32 in the
        /// shape `--latents` takes, for grading against a reference dump.
        #[arg(long)]
        dump: Option<PathBuf>,
        #[command(flatten)]
        controls: ImageControlArgs,
    },
}

/// `xwen serve` flags. Every value is optional so the config merge can tell a
/// flag that was passed from one that was left alone; the `--no-*` switches are
/// present-means-false.
#[derive(Parser)]
#[command(next_help_heading = "Serve options (the default command)")]
struct ServeArgs {
    /// Config file to read (default: ~/.config/xwen/serve.toml).
    #[arg(long)]
    config: Option<PathBuf>,
    /// Write a commented config template to the config path and exit. Refuses
    /// to overwrite an existing file.
    #[arg(long)]
    init: bool,
    /// The checkpoint to serve (default: the config file's `model`, else the
    /// server's default checkpoint from the Hugging Face cache).
    #[command(flatten)]
    select: ModelArgs,
    /// Address to bind.
    #[arg(long)]
    host: Option<String>,
    /// TCP port to bind.
    #[arg(long)]
    port: Option<u16>,
    /// Context length in tokens — a ceiling, not an allocation: the
    /// full-attention KV cache starts small and grows on demand, and an idle
    /// unload shrinks it back by dropping the model.
    #[arg(long)]
    ctx: Option<usize>,
    /// Unload the model after this long without a request: an integer with an
    /// s/m/h suffix, or "off" to keep it loaded forever.
    #[arg(long)]
    idle_unload: Option<String>,
    /// Do not serve the Anthropic Messages API.
    #[arg(long)]
    no_anthropic: bool,
    /// Do not serve the OpenAI Chat Completions API.
    #[arg(long)]
    no_openai: bool,
    /// Require this key via `x-api-key` or `Authorization: Bearer`.
    #[arg(long)]
    api_key: Option<String>,
    /// What to do with a request carrying tool definitions: serve them
    /// ("native"), "reject" the request, or "strip" the definitions and answer
    /// as if it had none.
    #[arg(long, value_name = "native|reject|strip")]
    tools_mode: Option<String>,
    /// Requests that may wait behind the one running generation; at capacity
    /// the server answers 429 with Retry-After: 1.
    #[arg(long)]
    queue_capacity: Option<usize>,
    /// Drop a request that has waited this long in the queue, in seconds.
    #[arg(long, value_name = "SECS")]
    queue_timeout: Option<u64>,
    /// Watchdog prefill floor (tokens/second) for the per-request wall-clock
    /// ceiling — a loose bound that catches wedged generations, not a perf
    /// target. 0 disables the deadline.
    #[arg(long, value_name = "TOK/S")]
    request_prefill_rate: Option<u64>,
    /// Watchdog decode floor (tokens/second); 0 disables the deadline.
    #[arg(long, value_name = "TOK/S")]
    request_decode_rate: Option<u64>,
    /// Fixed allowance in seconds on top of the ceiling's throughput terms:
    /// model load, scheduling, cache paging.
    #[arg(long, value_name = "SECS")]
    request_slack: Option<u64>,
    /// Queue order: "shortest-prefill" runs the job needing the least prefill
    /// (prompt minus cached prefix) first; "fifo" restores arrival order.
    #[arg(long, value_name = "shortest-prefill|fifo")]
    schedule: Option<String>,
    /// Starvation guard in seconds: a queued request that has waited this long
    /// wins over any cheaper newcomer.
    #[arg(long, value_name = "SECS")]
    schedule_age_limit: Option<u64>,
    /// Draw the live dashboard — current request, queue, cache slots, history
    /// and log — overriding a config file that turned it off. The dashboard is
    /// already the default on a terminal; quit with q or Ctrl-C.
    #[arg(long, conflicts_with = "no_tui")]
    tui: bool,
    /// Print plain log lines to stderr instead of drawing the dashboard.
    #[arg(long)]
    no_tui: bool,
    /// Default sampling temperature for requests that omit one. Unset, each
    /// request uses the mode default for its resolved thinking state (1.0
    /// thinking / 0.7 not); setting this pins one value for both modes.
    #[arg(long)]
    temp: Option<f64>,
    /// Default top-k for requests that omit one (mode default: 20 either way).
    #[arg(long)]
    top_k: Option<usize>,
    /// Default top-p for requests that omit one. Unset, the mode default
    /// applies (0.95 thinking / 0.80 not); setting this pins both modes.
    #[arg(long)]
    top_p: Option<f64>,
    /// Default presence penalty for requests that omit one. Unset, the
    /// checkpoint's own mode default applies (1.5 without thinking on every
    /// checkpoint; with thinking, 1.5 on Qwen3.6-35B-A3B and 0 on the rest);
    /// setting this pins both modes.
    #[arg(long)]
    presence_penalty: Option<f64>,
    /// Default template reasoning-effort for requests that name none
    /// (low|medium|high|xhigh; default: the template's own, xhigh on Qwen 3.8
    /// and high on Qwen4). Rendered by the Qwen 3.8 and Qwen4 chat templates,
    /// each as the nearest level it has; inert on the 3.6 checkpoints.
    #[arg(long, value_name = "low|medium|high|xhigh")]
    reasoning_effort: Option<String>,
    /// KV snapshots kept for turn-boundary prefix reuse.
    #[arg(long)]
    cache_snapshots: Option<usize>,
    /// Hard cap on conversations kept warm at once, so clients talking in turn
    /// stop evicting each other. One lives in the GPU cache and the rest are
    /// host-RAM images; --cache-budget is what bounds their total size, this
    /// only caps their number (default 8). 1 keeps a single conversation warm.
    #[arg(long)]
    cache_slots: Option<usize>,
    /// Host RAM the warm cache images may add up to, in GiB (default 8).
    /// Images cost per cached token what the checkpoint's full-attention
    /// layers cost — 30 KiB on Flash-Next, 20 KiB on the 35B-A3B, 64 KiB on
    /// the 27B — plus one snapshot's DeltaNet state per snapshot kept
    /// (113 / 62.8 / 149.6 MiB), plus drafter planes while speculation is
    /// on. When the total goes over, the least recently used cold
    /// conversations are dropped; the live one and the one that just left
    /// the cache always stay, so one image larger than the budget is kept
    /// rather than thrown away. 0 means unbounded: --cache-slots alone then
    /// caps the set, at up to eight full-context images (about 64 GiB on
    /// Flash-Next).
    #[arg(long, value_name = "GIB")]
    cache_budget: Option<u64>,
    /// Where the on-disk prefix cache keeps its images, under <DIR>/kv/
    /// (default: ~/.cache/xwen).
    #[arg(long, value_name = "DIR")]
    cache_dir: Option<PathBuf>,
    /// Keep warm conversations on disk, so a restart resumes them instead of
    /// re-prefilling. Off by default (a Flash-Next image is gigabytes per
    /// conversation, which is SSD wear nobody asked for); this flag overrides a
    /// config file that turns it off.
    #[arg(long, conflicts_with = "no_disk_cache")]
    disk_cache: bool,
    /// Do not keep warm conversations on disk.
    #[arg(long)]
    no_disk_cache: bool,
    /// Ceiling in GiB on everything under <cache-dir>/kv/, every checkpoint
    /// included, enforced by deleting the least recently used image.
    #[arg(long, value_name = "GIB")]
    disk_max_gib: Option<u64>,
    /// Do not store conversations shorter than this: an image's cost is
    /// dominated by its snapshots whatever its length, while the prefill it
    /// saves grows with the token count.
    #[arg(long, value_name = "TOKENS")]
    disk_min_tokens: Option<usize>,
    /// Custom drafter GGUF to speculate with — either kind, a DFlash sidecar or
    /// an MTP head — in place of the checkpoint's official one (which the
    /// literal `official`, and the default, select — fetched into the Hugging
    /// Face cache on first use).
    /// Greedy output matches decoding without it except where a near-tie lands
    /// differently.
    #[arg(long, value_name = "GGUF", conflicts_with = "no_draft")]
    draft: Option<PathBuf>,
    /// Decode without speculation. Drafting is on by default on the 27B (+46 to
    /// +52%, 2026-08-08) and the 3.8-27B (+44 to +45% on code, +37 to +38% on
    /// chat, 2026-08-15), each at its own fitted defaults, and NOT on the
    /// 35B-A3B since 2026-09-06, whose drafted arm now reads below plain at
    /// every length (`--draft official` turns it on there). Where it is on it
    /// costs a sidecar load per run (3.5 GB on the 27B, 0.8 GB on the 35B-A3B,
    /// 3.2 GB on the 3.8-27B) plus drafter planes per cache slot (see
    /// --draft-ctx).
    #[arg(long)]
    no_draft: bool,
    /// Max draft tokens proposed per verify round.
    #[arg(long)]
    draft_max: Option<usize>,
    /// Stop drafting at the first token whose probability falls below this.
    #[arg(long)]
    draft_p_min: Option<f32>,
    /// Pause speculation when its wall-clock cost per committed token exceeds a
    /// plain decode step's times this factor; 0 always drafts. With pausing on, a
    /// temperature>0 reply is not reproducible from a fixed seed (greedy output
    /// is unaffected).
    #[arg(long)]
    draft_pause_margin: Option<f32>,
    /// Positions the drafter's KV cache is sized for, and equally how far into a
    /// conversation speculation stays active — past it decode continues plain
    /// (the drafter's proposal quality collapses with context depth, so deep
    /// drafting is a pure loss). What the cache costs depends on the sidecar's
    /// kind: f32 at 40 KiB per token on the 27B DFlash sidecar and 48 on the
    /// 35B-A3B — about 0.4 GB at the default 8192 — against f16 at 4 KiB on the
    /// 3.8's single-layer MTP head, an order of magnitude less. And that again
    /// per warm conversation, since each cache slot images its own drafter
    /// planes (see --cache-slots). Default: 8192, and the whole usable context
    /// on Qwen4-35B-A3B, whose head images no planes and costs 896 bytes a
    /// position up front.
    #[arg(long)]
    draft_ctx: Option<usize>,
    /// Denoising steps `POST /v1/images/generations` renders at when a request
    /// names no count of its own (1 to 50; default: Z-Image-Turbo's own 8). A
    /// request's `steps` / `num_inference_steps` wins over this; the flag is
    /// for the clients that cannot send one, ComfyUI's stock OpenAI image node
    /// among them.
    #[arg(long, value_name = "STEPS")]
    image_steps: Option<usize>,
    /// Prompt tokens per prefill forward. Unset, the width adapts to the
    /// conversation: the architecture's fitted chunk up to 48k tokens of
    /// context, halved for each doubling past it, so a forward's GPU
    /// transients stay inside the working set the weights and the KV cache
    /// leave. Qwen4-35B-A3B takes 4096 while its cache holds at most 16,384
    /// tokens. A value pins one width at every position; 0 means unset.
    #[arg(long, value_name = "TOKENS")]
    prefill_chunk: Option<usize>,
}

impl ServeArgs {
    fn overrides(&self) -> CliOverrides {
        CliOverrides {
            model: self.select.path(),
            host: self.host.clone(),
            port: self.port,
            context_length: self.ctx,
            prefill_chunk: self.prefill_chunk,
            idle_unload: self.idle_unload.clone(),
            anthropic: self.no_anthropic.then_some(false),
            openai: self.no_openai.then_some(false),
            api_key: self.api_key.clone(),
            tools_mode: self.tools_mode.clone(),
            queue_capacity: self.queue_capacity,
            queue_timeout: self.queue_timeout,
            request_prefill_rate: self.request_prefill_rate,
            request_decode_rate: self.request_decode_rate,
            request_slack: self.request_slack,
            schedule: self.schedule.clone(),
            schedule_age_limit: self.schedule_age_limit,
            // The one setting with a switch each way, so a config file can be
            // overridden in either direction for a single run.
            tui: self.tui.then_some(true).or(self.no_tui.then_some(false)),
            temperature: self.temp,
            top_k: self.top_k,
            top_p: self.top_p,
            presence_penalty: self.presence_penalty,
            reasoning_effort: self.reasoning_effort.clone(),
            cache_snapshots: self.cache_snapshots,
            cache_slots: self.cache_slots,
            cache_budget: self.cache_budget,
            cache_dir: self.cache_dir.clone(),
            // Naming a drafter is itself a request for one, so an explicit
            // --draft beats a config file that set `enabled = false` (clap
            // rejects combining it with --no-draft).
            draft_enabled: self
                .no_draft
                .then_some(false)
                .or(self.draft.is_some().then_some(true)),
            // The second setting with a switch each way, and the one that defaults
            // on, so the enabling flag is there for a config file that turns it off.
            disk_cache: self
                .disk_cache
                .then_some(true)
                .or(self.no_disk_cache.then_some(false)),
            disk_max_gib: self.disk_max_gib,
            disk_min_tokens: self.disk_min_tokens,
            draft: self.draft.clone(),
            draft_max: self.draft_max,
            draft_p_min: self.draft_p_min,
            draft_pause_margin: self.draft_pause_margin,
            draft_ctx: self.draft_ctx,
            image_steps: self.image_steps,
        }
    }
}

/// Resolve the config, then hand the settings to the server. `--init` short-
/// circuits into writing the template.
fn run_serve(args: ServeArgs) -> Result<()> {
    let explicit_config = args.config.is_some();
    let path = match &args.config {
        Some(path) => path.clone(),
        None => xwen::serve::config::default_config_path()?,
    };

    if args.init {
        xwen::serve::config::write_init_template(&path)?;
        println!("xwen: wrote config template to {}", path.display());
        return Ok(());
    }

    // A missing default config just means "all defaults", but a --config path
    // that does not exist is a typo worth failing on.
    let file = match xwen::serve::config::load(&path)? {
        Some(file) => Some(file),
        None if explicit_config => bail!("config file {} does not exist", path.display()),
        None => None,
    };
    let source = file.as_ref().map(|_| path.as_path());
    let file = file.unwrap_or_else(ServeToml::default);

    let mut file = file;
    let mut overrides = args.overrides();
    // BEFORE `resolve_model`, which fetches. A checkpoint this build cannot
    // serve must be refused while the refusal is still free: downloading 8 GB,
    // starting the server, listing the model and then dying on the first
    // request is the worst possible order to learn it in.
    (overrides.model, file.model) =
        serve_model_sides(args.select.model.as_ref(), file.model.as_deref(), |size| {
            ensure_servable(size)?;
            resolve_model(None, size)
        })?;

    // The registry checkpoint the server was started on by name, if it was:
    // its path is a reading of the hub cache, taken again once every fetch of
    // the start is done.
    let named = serve_named_model(args.select.model.as_ref(), file.model.as_deref());

    let (mut settings, warnings) = xwen::serve::config::resolve(&file, source, &overrides)?;
    for warning in &warnings {
        eprintln!("{warning}");
    }
    // `exists`, not `is_file`: a checkpoint is a GGUF file or a safetensors
    // directory, and `CheckpointSource::open` is what decides which.
    if !settings.model.exists() {
        bail!("model {} does not exist", settings.model.display());
    }

    // The served CHECKPOINT decides which one this is, not the name: it settles
    // the chat dialect, the drafter and the label. Read once here and reused by
    // the drafter prefetch below.
    let served_cfg = CheckpointSource::open(&settings.model, &candle_core::Device::Cpu, None)?
        .config()
        .with_context(|| format!("reading {}", settings.model.display()))?;
    let (served_target, _) = xwen::serve::engine::identify_checkpoint(&settings, &served_cfg)?;
    // The second gate, and it catches a different case from the first: a
    // `--model` path whose IDENTITY is a checkpoint this build cannot serve.
    // A safetensors directory nobody named resolves to `Assumed(Qwen3-4B)`, so
    // it arrives here having downloaded nothing and passed every earlier check.
    ensure_servable(served_target.model)?;

    match &settings.draft {
        DraftMode::Off => {}
        DraftMode::Custom(path) => {
            if !path.is_file() {
                bail!("drafter {} does not exist", path.display());
            }
        }
        // Nothing in the config asked, and the checkpoint being served does not
        // draft unasked: nothing to prefetch, and the engine says so when it
        // loads. Other checkpoints this server may load resolve their own
        // defaults then, exactly as they resolve their own sidecars.
        DraftMode::Default if !served_target.model.draft_default_on() => {}
        DraftMode::Official | DraftMode::Default => {
            // Each checkpoint drafts with its own sidecar, resolved when it
            // loads — this only prefetches the one for the checkpoint being
            // SERVED, so a first request does not stall behind a 3.5 GB
            // download. Which checkpoint that is comes from the file, through
            // the same call the server itself uses a moment later: identifying
            // it here by any other rule would mean prefetching for one
            // checkpoint and serving another, and would report a checkpoint the
            // server is about to refuse.
            let served = served_target.model;
            // The official drafter asked for by name cannot be honored for a
            // checkpoint that ships no sidecar; the opt-out default asked for
            // nothing and degrades with a line, since drafting is otherwise on
            // and its absence would show up only as slower decoding. The name
            // is the same request wherever it was written, so this reads the
            // merged settings: `--draft official` on the command line and
            // `path = "official"` or `enabled = true` under `[draft]` in the
            // config file all resolve to `DraftMode::Official`.
            let by_name = official_drafter_asked_by_name(&settings.draft);
            // A sidecar that cannot be fetched fails the start only when it
            // was asked for by name; otherwise the fetch says why and the
            // server starts, as a lazy load of the same checkpoint would.
            if ensure_drafter_explicit(served, by_name)?.is_none() {
                eprintln!(
                    "xwen: no drafter available for {}; serving it without speculative decoding \
                     (other checkpoints this server loads still draft with their own)",
                    served.full_name()
                );
            }
            // Fetching a sidecar can move the repo's `refs/main`, and the
            // server reads the sidecar from the snapshot the ref names. The
            // model path was resolved before that, so a checkpoint named by
            // registry name is resolved again here, as the one-shot commands
            // resolve theirs after the sidecar: the trunk and the head then
            // come from one snapshot. A `model` given as a path stays the
            // file it names.
            if let Some(named) = named {
                settings.model = resolve_model(None, named)?;
            }
        }
    }

    xwen::serve::run(settings)
}

/// The registry checkpoint that serve's `model` merge resolves by NAME, or
/// `None` when the side that decides is a path (or a config value that reads
/// as neither, which [`serve_model_sides`] reports). The flag decides when it
/// is given, the config when the flag is silent, and silence on both is the
/// servable default.
fn serve_named_model(flag: Option<&ModelRef>, configured: Option<&Path>) -> Option<Model> {
    match (flag, configured) {
        (Some(ModelRef::Registry(size)), _) => Some(*size),
        (Some(ModelRef::Path(_)), _) => None,
        (None, None) => Some(Model::default_servable()),
        (None, Some(value)) => match value.to_string_lossy().parse::<ModelRef>() {
            Ok(ModelRef::Registry(size)) => Some(size),
            Ok(ModelRef::Path(_)) | Err(_) => None,
        },
    }
}

/// Whether serve's merged draft setting names the official drafter, which
/// makes a sidecar that cannot be fetched fail the start. The default names
/// nothing and a custom path names a file of its own.
fn official_drafter_asked_by_name(draft: &DraftMode) -> bool {
    matches!(draft, DraftMode::Official)
}

/// The two sides of serve's `model` merge, `(--model, the config's model)`, each
/// as the PATH the merge compares and the server opens.
///
/// The config's `model` reads exactly as `--model` does, a registry name or a
/// path, and only the flag's silence lets it speak. A registry name on the side
/// that decides goes through `resolve` (the servable gate, then the hub). The
/// config's side is resolved the same way when the flag decides and both name
/// the SAME checkpoint, so the merge sees two equal paths and does not report an
/// override that is not one; a config naming something else stays as written,
/// and the merge's warning quotes it. Nothing named on either side is the
/// servable default, on the flag's side.
///
/// Done here rather than inside `config::resolve` so that stays pure: no hub, no
/// disk.
fn serve_model_sides(
    flag: Option<&ModelRef>,
    configured: Option<&Path>,
    resolve: impl Fn(Model) -> Result<PathBuf>,
) -> Result<(Option<PathBuf>, Option<PathBuf>)> {
    let parsed = configured.map(|value| value.to_string_lossy().parse::<ModelRef>());
    match flag {
        Some(flag) => {
            let path = match flag {
                ModelRef::Registry(size) => resolve(*size)?,
                ModelRef::Path(path) => path.clone(),
            };
            // An unreadable config value is not an error here: the flag
            // overrides it, and the merge says so quoting it as written.
            let same = matches!(
                (&parsed, flag),
                (Some(Ok(ModelRef::Registry(theirs))), ModelRef::Registry(ours)) if theirs == ours
            );
            let configured = if same {
                Some(path.clone())
            } else {
                configured.map(Path::to_path_buf)
            };
            Ok((Some(path), configured))
        }
        None => match parsed {
            // `default_servable` rather than `default`, because this surface
            // moves cache state and that is the question the rule answers.
            None => Ok((Some(resolve(Model::default_servable())?), None)),
            Some(parsed) => match parsed.map_err(|e| anyhow::anyhow!("config model: {e}"))? {
                ModelRef::Registry(size) => Ok((None, Some(resolve(size)?))),
                ModelRef::Path(path) => Ok((None, Some(path))),
            },
        },
    }
}

/// Which checkpoint a one-shot run (`generate`, `chat`, `batch`) is against.
///
/// The FILE decides whenever there is one. `--model <gguf>` names a file whose
/// identity is a fact about its metadata, and reading it here is what keeps the
/// chat dialect, the drafter sidecar and the label the run reports agreeing with
/// what actually loaded — the same rule `xwen serve` applies to the file it
/// serves (`XwenConfig::identify`), so a custom GGUF is not one checkpoint on
/// one surface and another on the next.
///
/// `selected` is the registry checkpoint the run named: `--model <name>` on
/// `generate` and `chat`, where a path and a name are one flag and so never
/// arrive together, and the payload's `"model"` on `batch`, where they can.
/// There it is a cross-check, not an override: it must agree with a file that
/// identifies itself, and settles one that identifies as nothing. `selector` is
/// what to call it in an error, and `default` is what a run that named nothing
/// gets when there is also no file to read.
///
/// Metadata only: a second cheap open of a file the loader is about to mmap
/// anyway, done BEFORE the load so a contradicting payload fails in
/// milliseconds rather than after 20 GB (111 on the default) is resident.
fn one_shot_checkpoint(
    model: Option<&Path>,
    selected: Option<Model>,
    selector: &str,
    default: Model,
) -> Result<Checkpoint> {
    let Some(path) = model else {
        let model = selected.unwrap_or(default);
        return Ok(Checkpoint::official(model));
    };
    let source = CheckpointSource::open(path, &candle_core::Device::Cpu, selected)
        .with_context(|| format!("reading {}", path.display()))?;
    let cfg = source
        .config()
        .with_context(|| format!("reading {}", path.display()))?;
    Ok(match source.identify(&cfg, selected, selector)? {
        Identity::Official(model) => Checkpoint::official(model),
        Identity::Assumed(assumed) => {
            // Said out loud because it decides the chat template dialect and the
            // drafter, and on the dense architecture the two 27B releases are a
            // coin-flip the file did not settle.
            eprintln!(
                "xwen: {} names no official checkpoint; running it as {}",
                path.display(),
                assumed.full_name()
            );
            // The label is the path the OPERATOR named, not one read back off
            // the opened checkpoint: a `GgufFile` knows only shard 0, so a run
            // started on shard 2 of a split set would otherwise file itself
            // under shard 0's name while the server reports shard 2's.
            Checkpoint::assumed(assumed, &xwen::checkpoint::label_for(path))
        }
    })
}

/// The checkpoint a one-shot run is against, and what to call it.
///
/// The two are not the same answer for a file that identifies as nothing: it
/// RUNS as some official checkpoint's graph, but it is not that checkpoint, and
/// a history that filed someone's finetune under `Qwen3.6-27B` would be wrong in
/// a way nothing downstream could undo. `serve` already draws this distinction
/// (`serve::model_id`), and the label here is the same string for the same file.
struct Checkpoint {
    /// What the run executes as: geometry, chat dialect, drafter sidecar.
    model: Model,
    /// What the metrics history calls it.
    label: String,
}

impl Checkpoint {
    fn official(model: Model) -> Self {
        Self {
            model,
            label: model.full_name().to_string(),
        }
    }

    /// A checkpoint that named none of the official ones answers under its own
    /// name — a GGUF's file stem, a safetensors set's directory name — as it
    /// does on the wire when a server is started with it.
    /// `CheckpointSource::label` is where that name comes from, so the two
    /// surfaces cannot spell the same checkpoint differently.
    fn assumed(model: Model, label: &str) -> Self {
        Self {
            model,
            label: label.to_string(),
        }
    }
}

/// What `xwen inspect` prints for a safetensors checkpoint, in place of the
/// GGUF tensor listing.
///
/// The zero-run report is the part worth having on stdout. The loader already
/// logs it as an operational line, but that goes to stderr with everything else
/// a load says, and `inspect` exists to answer "what IS this file" — for the
/// Z-Image encoder the answer includes "two of its planes are zero-filled and
/// this build knows it", which is not a footnote.
fn describe_safetensors_set(set: &xwen::qwen3::Qwen3Set) {
    println!("safetensors set: {}", set.dir().display());
    println!("tokenizer: {}", set.tokenizer_path().display());
    for shard in set.shard_paths() {
        println!("shard: {}", shard.display());
    }
    let scan = set.range_scan();
    println!(
        "bf16 range: {} of {} projection values below f16's subnormal floor, {} above f16 max",
        scan.below_f16_subnormal, scan.elements, scan.above_f16_max
    );
    match set.zero_runs() {
        [] => println!("zero-filled planes: none"),
        runs => {
            println!(
                "zero-filled planes (allowlisted for this checkpoint, so this build accepts \
                 them; any other plane would be an error):"
            );
            for (name, run) in runs {
                println!("  {name}: {} zeros from element {}", run.len, run.start);
            }
        }
    }
}

/// The gate every surface that GENERATES applies before it commits to a
/// checkpoint: `generate`, `chat`, `serve` and `batch`.
///
/// All four would otherwise learn that this build cannot run one only at the
/// lazy load, behind a download and — on the server — a started process. And on
/// the Z-Image encoder the load would SUCCEED: its weights parse, its config is
/// a language model's, and layer 35 is zero-filled, so a run would produce
/// fluent-looking output from a corrupt layer rather than fail. `xwen
/// encode-text` is the surface that entry exists for and the only one that never
/// evaluates that layer.
///
/// The message is [`Model::not_servable_message`], the same sentence the HTTP
/// APIs answer a request for an unrunnable checkpoint with, so the CLI and the
/// wire cannot drift into explaining the same refusal differently.
fn ensure_servable(size: Model) -> Result<()> {
    ensure!(size.servable(), "{}", size.not_servable_message());
    Ok(())
}

/// `-m` given: use it verbatim. Omitted: the selected official checkpoint,
/// ensured in the standard Hugging Face cache (idempotent — the cached path
/// comes back without a request; only a missing file is downloaded, with
/// progress).
fn resolve_model(model: Option<PathBuf>, size: Model) -> Result<PathBuf> {
    match model {
        Some(path) => Ok(path),
        None => {
            if xwen::hub::cached_model(size).is_none() {
                // A checkpoint that is more than one file needs all of them
                // beside the one the loader opens, and the size quoted is the
                // WHOLE set's — so say how many files that is, and say "total"
                // next to the figure, rather than naming one file and leaving
                // the size looking like that file's.
                //
                // A gguf-split set is counted in shards because that is what its
                // files are. A safetensors checkpoint is not: six files, of
                // which three are weight shards and three are a config, an index
                // and a tokenizer, so calling any of those a shard would be
                // wrong about most of them.
                //
                // The repo goes INSIDE the subject rather than being prefixed
                // onto it, because only two of the three shapes end in a file
                // name: "Qwen/Qwen3-4B/6 files" is not a path and does not read
                // as one.
                let (what, total) =
                    match (size.files(), size.is_safetensors() || size.is_diffusion()) {
                        ([one], _) => (format!("{}/{one}", size.repo()), ""),
                        (files, true) => {
                            (format!("{} ({} files)", size.repo(), files.len()), " total")
                        }
                        (shards, false) => (
                            format!("{}/{} ({} shards)", size.repo(), shards[0], shards.len()),
                            " total",
                        ),
                    };
                eprintln!(
                    "xwen: {what} is not in the Hugging Face cache; downloading ({}{total}, resumes in place)",
                    size.size(),
                );
            }
            xwen::hub::ensure_model(size)
        }
    }
}

/// Whether a run that named no drafter decodes plain because the CHECKPOINT's
/// default says so.
///
/// The one outcome that is neither "asked for a drafter and got one" nor "there
/// was never a drafter to get", and so the one that needs a line of its own: the
/// sidecar is sitting in the cache, `--draft official` would attach it, and
/// silence about it would read as a missing file rather than a policy. False
/// once the run asks by name — an explicit request is honored on every
/// checkpoint whose graph has a verify seam, whatever its default is.
///
/// Extracted from [`configure_generator`] so the rule is testable without a
/// Metal device or a sidecar on disk.
fn draft_defaults_off(size: Model, explicit: bool) -> bool {
    !explicit && size.drafter_kind().is_some() && !size.draft_default_on()
}

/// A draft path of literally `official` (the serve config's opt-out default)
/// means the selected model's drafter, ensured in the Hugging Face cache like
/// the model itself. `None` when that checkpoint ships no sidecar — decoding
/// then runs plain, which is the only thing it could do.
fn resolve_draft(path: &std::path::Path, size: Model, explicit: bool) -> Result<Option<PathBuf>> {
    // A checkpoint whose graph has no verify seam cannot be drafted for by any
    // sidecar, so a custom `--draft <gguf>` is refused here rather than loaded
    // and rejected later by `attach_drafter`. The opt-out default asked for
    // nothing and degrades to plain decoding with a line, as it does for a
    // checkpoint that merely ships no sidecar.
    if !size.supports_drafting() {
        ensure!(!explicit, "{}", size.no_drafting_message());
        return Ok(None);
    }
    if path != std::path::Path::new("official") {
        return Ok(Some(path.to_path_buf()));
    }
    ensure_drafter_explicit(size, explicit)
}

/// The checkpoint's official sidecar, fetched on first use.
///
/// `explicit` is whether the run asked for it BY NAME (`--draft official`, as
/// opposed to the opt-out default, which asks for nothing). A named request that
/// cannot be honored is an error: answering it with a warning would leave a run
/// that was told to speculate quietly not doing so. The default degrades to
/// plain decoding instead, and says so. That covers a sidecar that cannot be
/// fetched as well as one that does not exist: a hub that is unreachable
/// costs a default run its drafts and not the run, which is what a server
/// does when it loads a checkpoint lazily ([`drafter_or_plain`]).
/// No checkpoint currently reaches the refusal: every shipped one names a
/// sidecar. It stays because the POLICY is what matters and it is not about
/// today's registry — a named request that cannot be honored must fail rather
/// than warn — and because the alternative, deleting it, would have to be
/// rewritten the first time a release ships without one.
fn ensure_drafter_explicit(size: Model, explicit: bool) -> Result<Option<PathBuf>> {
    if explicit && size.drafter_file().is_none() {
        bail!(
            "--draft official: {} ships no drafter sidecar. Decode plain (drop the flag, \
             or --no-draft), or pass a drafter GGUF of your own",
            size.full_name()
        );
    }
    drafter_or_plain(size, explicit, ensure_drafter(size))
}

/// What a sidecar fetch that ended in `fetched` means for the run. A fetch
/// that failed is the run's error only when the drafter was asked for by
/// name; unasked, it is a line and no drafter.
fn drafter_or_plain(
    size: Model,
    explicit: bool,
    fetched: Result<Option<PathBuf>>,
) -> Result<Option<PathBuf>> {
    match fetched {
        Err(error) if !explicit => {
            eprintln!(
                "xwen: the drafter for {} could not be fetched, so it decodes without \
                 speculation: {error:#}",
                size.full_name()
            );
            Ok(None)
        }
        other => other,
    }
}

/// The selected model's drafter sidecar, with the same download notice the
/// target gets — the sidecar belongs to one checkpoint and never transfers.
/// `None` for a checkpoint that ships none; saying what that costs is the
/// caller's, since only the caller knows whether it was about to decode with it.
fn ensure_drafter(size: Model) -> Result<Option<PathBuf>> {
    let Some(file) = size.drafter_file() else {
        return Ok(None);
    };
    if xwen::hub::cached_drafter(size).is_none() {
        eprintln!(
            "xwen: {}/{file} is not in the Hugging Face cache; downloading ({})",
            size.repo(),
            size.drafter_size().unwrap_or("unknown size"),
        );
    }
    xwen::hub::ensure_drafter(size)
}

/// `xwen batch`: read one request from stdin, run it, write one JSON document
/// to stdout.
///
/// Stdout is JSON on every exit, success or not — a caller reading the pipe
/// parses one document either way — so a whole-request failure is caught here,
/// printed as `{"error": ...}` and reported by the exit status rather than by
/// anyhow's stderr message. Per-item failures never reach this: they ride the
/// response as an `error` on their own item.
fn run_batch(
    model: Option<ModelRef>,
    tokenizer: Option<PathBuf>,
    moe_impl: &str,
    max_ctx: usize,
    draft: &DraftArgs,
) -> Result<()> {
    match batch_request(model, tokenizer, moe_impl, max_ctx, draft) {
        Ok((response, label)) => {
            metrics::record_quietly(&batch_run_record(&response, &label));
            let mut stdout = std::io::stdout();
            writeln!(stdout, "{}", serde_json::to_string_pretty(&response)?)?;
            stdout.flush()?;
            Ok(())
        }
        Err(error) => {
            // A whole-request failure is a run that happened and produced
            // nothing, which is worth more in the history than a gap: the
            // counts are zero because none were ever measured.
            // The checkpoint is unknown here: most whole-request failures
            // happen before the payload has been read far enough to name one.
            let mut run = RunRecord::new("batch", "-");
            run.ok = false;
            metrics::record_quietly(&run);

            let document = serde_json::json!({ "error": format!("{error:#}") });
            let mut stdout = std::io::stdout();
            // Written and flushed before the exit: `process::exit` runs no
            // destructors, so a buffered document would be lost.
            writeln!(stdout, "{}", serde_json::to_string_pretty(&document)?)?;
            stdout.flush()?;
            std::process::exit(1);
        }
    }
}

/// `xwen stats`: read the metrics history, group it, print it.
///
/// The table goes to stdout and everything about it — where it was read from,
/// how much of it the filters kept, what did not parse — to stderr, so a piped
/// table is nothing but its own rows.
fn run_stats(query: &metrics::StatsQuery, json: bool) -> Result<()> {
    let Some(report) = metrics::report(query)? else {
        // Stdout stays machine-readable whatever happened: a caller parsing
        // `--json` gets an empty array rather than a sentence, and the reason
        // there is nothing to show goes to stderr with the rest of the notes.
        let note = match metrics::query_source(query)? {
            metrics::StatsTarget::Read(source) => {
                format!("no metrics recorded yet ({})", source.path().display())
            }
            metrics::StatsTarget::RecordingOff => {
                format!("metrics recording is off ({}=off)", metrics::METRICS_ENV)
            }
            // Not the same as recording being off, and answered differently:
            // there is nowhere to resolve the default path, so the report needs
            // to be pointed at a file rather than turned back on.
            metrics::StatsTarget::NoHome => format!(
                "no HOME to resolve the metrics history under (set {} or --file)",
                metrics::METRICS_ENV
            ),
        };
        if json {
            println!("[]");
            eprintln!("{note}");
        } else {
            println!("{note}");
        }
        return Ok(());
    };

    let mut stdout = std::io::stdout();
    if json {
        let rows = metrics::rows_json(&report.rows);
        writeln!(stdout, "{}", serde_json::to_string_pretty(&rows)?)?;
    } else if report.rows.is_empty() {
        writeln!(stdout, "no runs match")?;
    } else {
        write!(stdout, "{}", metrics::render_table(&report.rows, report.by))?;
    }
    stdout.flush()?;

    // Under `--all-tags` the report is several files read as one, so the footer
    // names the directory they came out of and how many there were: naming one
    // of them would misattribute every row that came from another.
    let mut footer = match &report.source {
        metrics::StatsSource::File(path) => format!("\n{}", path.display()),
        metrics::StatsSource::Directory { dir, files } => format!(
            "\n{} \u{b7} {} file{}",
            dir.display(),
            files.len(),
            plural(files.len())
        ),
    };
    footer.push_str(&format!(
        " \u{b7} {} run{}",
        report.matched,
        plural(report.matched)
    ));
    if report.matched != report.records {
        footer.push_str(&format!(" of {}", report.records));
    }
    if report.excluded_by_tag > 0 {
        // Never silent: a history a sweep has run through holds hundreds of
        // records this report is not counting, and a reader comparing the
        // matched count against the file would otherwise have no way to know
        // why they disagree. What was left out depends on which way the filter
        // was pointed — under `--tag` the excluded runs are mostly real use —
        // so the line names the population rather than always saying "harness".
        let excluded = match &query.tag {
            metrics::TagFilter::Untagged => format!(
                "{} harness run{} excluded (--all-tags to include)",
                report.excluded_by_tag,
                plural(report.excluded_by_tag)
            ),
            metrics::TagFilter::Only(tag) => format!(
                "{} run{} outside --tag {tag} excluded",
                report.excluded_by_tag,
                plural(report.excluded_by_tag)
            ),
            // Nothing is excluded by tag under `--all-tags`, so this arm is
            // unreachable while `excluded_by_tag` is above zero.
            metrics::TagFilter::All => String::new(),
        };
        if !excluded.is_empty() {
            footer.push_str(&format!(" \u{b7} {excluded}"));
        }
    }
    if report.skipped > 0 {
        footer.push_str(&format!(
            " \u{b7} {} unreadable line{}",
            report.skipped,
            plural(report.skipped)
        ));
    }
    if !report.local_offset_known {
        // Otherwise a report bucketed in UTC because the offset could not be
        // read is indistinguishable from one on a machine that really is UTC.
        footer.push_str(" \u{b7} dates in UTC (local offset unavailable)");
    }
    eprintln!("{footer}");
    Ok(())
}

fn plural(count: usize) -> &'static str {
    if count == 1 { "" } else { "s" }
}

/// One whole batch run as the metrics history records it — one record for the
/// run, not one per item.
///
/// The three token counts are measured independently, because on a batch they
/// are not each other's complement.
///
/// The prompt is what the items logically asked for. The prefill is everything
/// the engine actually FORWARDED, which is `stats.prefill_tokens` plus the
/// shared prefix: the runner opens its own prefill accounting after the prefix
/// is already resident and reports that span separately as
/// `shared_prefix_tokens`/`snapshot_ms`. The seconds are folded the same way, so
/// the pair still describes a rate that was observed. On a SCORED batch this
/// exceeds the prompt outright — every teacher-forced trial is real forwarded
/// work against no prompt token — which is why the cache figure cannot be the
/// difference between the two and is summed from the items instead: the shared
/// prefix is prefilled once and restored for each item after, so the sum of the
/// items' own `cached_prefix_tokens` counts it one time too many.
fn batch_run_record(response: &BatchResponse, label: &str) -> RunRecord {
    let mut run = RunRecord::new("batch", label);
    run.prompt_tokens = response
        .items
        .iter()
        .map(|item| item.usage.prompt_tokens)
        .sum();
    let cached_per_item: usize = response
        .items
        .iter()
        .map(|item| item.usage.cached_prefix_tokens)
        .sum();
    run.cached_tokens = cached_per_item.saturating_sub(response.stats.shared_prefix_tokens);
    run.prefill_tokens = response.stats.prefill_tokens + response.stats.shared_prefix_tokens;
    run.prefill_secs = (response.stats.prefill_ms + response.stats.snapshot_ms) / 1000.0;
    run.decode_tokens = response.stats.decode_tokens;
    run.decode_secs = response.stats.decode_ms / 1000.0;
    run.items = Some(response.stats.items);
    // Every item failing is a failed run, however cleanly the machinery around
    // them worked. A batch that lost some of its items still did the rest.
    let failed = response
        .items
        .iter()
        .filter(|item| item.error.is_some())
        .count();
    run.ok = response.items.is_empty() || failed < response.items.len();
    run
}

/// Everything `run_batch` does that can fail as a whole request: parse stdin,
/// resolve the checkpoint the payload names, load it, run the batch.
///
/// The metrics label comes back beside the response because the two names can
/// differ: the response is labelled with the checkpoint the run answers AS,
/// while a custom GGUF is recorded under its own file name.
fn batch_request(
    model: Option<ModelRef>,
    tokenizer: Option<PathBuf>,
    moe_impl: &str,
    max_ctx: usize,
    draft: &DraftArgs,
) -> Result<(BatchResponse, String)> {
    let mut input = String::new();
    std::io::Read::read_to_string(&mut std::io::stdin(), &mut input)?;
    let request: BatchRequest = serde_json::from_str(&input)
        .context("the request on stdin is not a valid batch request")?;
    // Checked here as well as in `run_batch`, because between the two sits a
    // 20 GB load: a request with nothing to answer must be refused in
    // milliseconds rather than after the checkpoint is resident.
    ensure!(
        !request.items.is_empty(),
        "batch: the request holds no items"
    );
    // The payload names the checkpoint. `--model <path>` still overrides the
    // FILE, and then that file's own identity is what the run is against, the
    // payload's name (or its absence) being only the cross-check. `--model
    // <name>` is what a payload that names nothing runs, and one that names
    // something else is the same contradiction.
    let named = request
        .model
        .is_some()
        .then(|| request.model())
        .transpose()?;
    let flagged = model.as_ref().and_then(ModelRef::registry);
    if let (Some(named), Some(flagged)) = (named, flagged) {
        ensure!(
            named == flagged,
            "{named} (from the request's \"model\" field) contradicts --model {flagged}; drop \
             one or make them agree"
        );
    }
    let named = named.or(flagged);
    let model = model
        .as_ref()
        .and_then(ModelRef::path)
        .map(Path::to_path_buf);
    // `default_servable` rather than `default`, because batch moves cache state
    // and that is the question the rule answers. The two agree today.
    let checkpoint = one_shot_checkpoint(
        model.as_deref(),
        named,
        "the request's \"model\" field",
        Model::default_servable(),
    )?;
    let size = checkpoint.model;
    // Batch snapshots the shared prefix and restores per item, so it moves cache
    // state exactly as the server does and answers the same question about a
    // checkpoint. Gated here, BEFORE `resolve_model` fetches: the refusal costs
    // nothing now and a download later.
    ensure_servable(size)?;
    // A level the checkpoint's template does not have fails every item that
    // carries it, and the checkpoint is known before the load, so the request
    // is refused here instead of after it.
    request.check_reasoning_efforts(size.chat_dialect(), size.full_name())?;

    let load_start = std::time::Instant::now();
    let mut generator = build_generator(
        model,
        size,
        tokenizer.as_deref(),
        moe_impl,
        max_ctx,
        // Batch sampling is per item and resolved inside the batch runner; this
        // is only what the generator is constructed with.
        xwen::batch::BATCH_SAMPLING,
        Some(draft),
    )?;
    let load_ms = load_start.elapsed().as_secs_f64() * 1000.0;

    // Progress to stderr in the command's own format; a batch process is never
    // cancelled from inside — it runs to completion or is killed whole.
    let mut progress = |report: xwen::batch::BatchProgress| match report {
        xwen::batch::BatchProgress::SharedPrefix { tokens, ms } => {
            eprintln!("xwen: shared prefix {tokens} tokens prefilled in {ms:.0}ms");
        }
        xwen::batch::BatchProgress::Item {
            id,
            completion_tokens,
            ms,
        } => {
            eprintln!("xwen: item {id:?} {completion_tokens} tokens in {ms:.0}ms");
        }
    };
    let mut never = || false;
    let response = xwen::batch::run_batch(
        &mut generator,
        &request,
        load_ms,
        // The checkpoint the payload named, under its canonical name whichever
        // spelling the document used.
        size.full_name(),
        size,
        &mut xwen::batch::BatchHooks {
            progress: &mut progress,
            cancelled: &mut never,
        },
    )?;
    Ok((response, checkpoint.label))
}

fn expert_runner(name: &str) -> Result<ExpertRunner> {
    match name {
        "reference" | "ref" => Ok(ExpertRunner::Reference),
        "fused" => Ok(ExpertRunner::Fused),
        other => bail!("unknown --moe-impl {other:?} (expected reference|fused)"),
    }
}

/// The drafter a run attaches, ensured in the Hugging Face cache, or `None`
/// when it decodes plain, with the line that says why.
///
/// Speculation is opt-out per checkpoint: a zero-flag run speculates with the
/// official drafter on a checkpoint whose `draft_default_on` is true, which a
/// first run fetches into the Hugging Face cache (3.5 GB on the 27B, 3.2 GB
/// on the 3.8-27B, with the same download notice the target gets).
/// `--no-draft` decodes plain, and so does a checkpoint that ships no sidecar
/// — with a line saying so, unless the run asked for one by name.
fn run_draft_path(size: Model, draft: &DraftArgs) -> Result<Option<PathBuf>> {
    // resolve_draft keeps `--draft official` — and the default, which is
    // that same symbolic path — meaning the same thing here as in the serve
    // config.
    let explicit = draft.draft.is_some();
    // Asked for nothing, on a checkpoint that ships a drafter it does not
    // attach unasked (the 35B-A3B since 2026-09-06). Decided BEFORE
    // `resolve_draft` so a default run does not fetch a sidecar it will not
    // load. A checkpoint with no sidecar at all falls through instead, so it
    // keeps saying the other, truer thing about itself below.
    if draft_defaults_off(size, explicit) {
        eprintln!(
            "xwen: {}",
            size.draft_default_off_message("pass --draft official")
        );
        return Ok(None);
    }
    let requested = draft
        .draft
        .clone()
        .unwrap_or_else(|| PathBuf::from("official"));
    let Some(path) = resolve_draft(&requested, size, explicit)? else {
        // Two different facts, and the zero-flag default run hits the first
        // one: a checkpoint with no verify seam was never going to
        // speculate, so that is a statement of how it decodes, not a
        // warning that something went missing.
        if !size.supports_drafting() {
            eprintln!(
                "xwen: {} decodes without speculation (no drafter exists for its graph yet)",
                size.full_name()
            );
        } else {
            eprintln!(
                "xwen: no drafter available for {}; decoding without speculation",
                size.full_name()
            );
        }
        return Ok(None);
    };
    Ok(Some(path))
}

/// Load the model + tokenizer + sampler and assemble a Generator on Metal.
/// Speculation is opt-out: with `draft` present and not `--no-draft`, the
/// drafter (custom `--draft` path, else the hub-ensured official one)
/// is loaded on the SAME Metal device (its ops interleave with the target's
/// shared embeddings/lm_head, so they must share a device) and attached.
///
/// `model` is `-m`'s path, or `None` for the official checkpoint
/// ([`resolve_model`]). The drafter is ensured in the cache BEFORE the model
/// is resolved: fetching a sidecar can move the repo's `refs/main`, and the
/// model path has to come from the snapshot the cache names once every fetch
/// of the run is done.
fn build_generator(
    model: Option<PathBuf>,
    size: Model,
    tokenizer: Option<&Path>,
    moe_impl: &str,
    max_ctx: usize,
    sampling: SamplerOptions,
    draft: Option<&DraftArgs>,
) -> Result<Generator> {
    let runner = expert_runner(moe_impl)?;
    let draft = draft.filter(|d| !d.no_draft);
    let draft_path = match draft {
        Some(draft) => run_draft_path(size, draft)?,
        None => None,
    };
    let model = resolve_model(model, size)?;
    let device = gguf::metal_device()?;
    let _drain = xwen::memory::DeviceDrain(device.clone());

    let load_start = std::time::Instant::now();
    let mut generator = Generator::load(
        &device,
        &model,
        Some(size),
        tokenizer,
        runner,
        max_ctx,
        sampling,
    )?;
    eprintln!(
        "xwen: model loaded in {:.1}s",
        load_start.elapsed().as_secs_f64()
    );

    if let (Some(draft), Some(path)) = (draft, draft_path) {
        let draft_start = std::time::Instant::now();
        // The whole attach is one fallible step: the drafter is built in full
        // before the generator takes it, and `attach_drafter` checks it against
        // the target before it changes anything, so a failure anywhere in here
        // leaves a generator that decodes plain.
        let attached = (|| -> Result<()> {
            let dgguf = gguf::open(&path, &device)?;
            // The drafter's cache is sized by --draft-ctx (capped at the target's
            // context), which is also the drafting depth limit — the same rule the
            // serve engine applies. Sizing it at the target's max_ctx would buy
            // 4-48 KiB/token of cache for depths where drafting never pays (and
            // OOMs outright at 262k alongside the 68 GB target).
            let draft_ctx = draft
                .draft_ctx
                .unwrap_or(size.draft_ctx_default())
                .min(generator.max_ctx());
            let drafter = load_drafter(&dgguf, &generator, runner, &device, draft_ctx)
                .with_context(|| format!("loading the drafter {}", path.display()))?;
            generator.attach_drafter(drafter, draft.params(size))
        })();
        // A drafter this run did not ask for must never cost it a prompt plain
        // decoding would have run.
        generator.set_drafter_asked(draft.draft.is_some());
        if unasked_drafter_or_plain(size, draft.draft.is_some(), attached)? {
            eprintln!(
                "xwen: drafter loaded in {:.1}s",
                draft_start.elapsed().as_secs_f64()
            );
        }
    }

    Ok(generator)
}

/// What a drafter attach that ended in `attached` means for the run, and
/// whether the run drafts. The rule is [`drafter_or_plain`]'s, one step later:
/// a sidecar that is in the cache and cannot be opened, loaded or attached is
/// the run's error only when the run asked for a drafter (`--draft`, by name or
/// by path). A run that asked for nothing loses its drafts and says why, which
/// is what a server does when a lazy load of the same sidecar fails.
fn unasked_drafter_or_plain(size: Model, explicit: bool, attached: Result<()>) -> Result<bool> {
    match attached {
        Ok(()) => Ok(true),
        Err(error) if !explicit => {
            eprintln!(
                "xwen: the drafter for {} could not be attached, so it decodes without \
                 speculation: {error:#}",
                size.full_name()
            );
            Ok(false)
        }
        Err(error) => Err(error),
    }
}

/// Build the drafter an opened sidecar holds, whichever kind that is.
///
/// The kind comes from `drafter::classify`, the same classifier the server's
/// startup preflight uses — one classifier, so a file cannot be judged one kind
/// by the server and loaded as another here. `MtpDrafter::load` additionally
/// needs the target's config, because the head has no geometry of its own: it is
/// an extra trunk layer and reads its shapes from the trunk.
///
/// The full validation — that this sidecar actually fits this checkpoint — is
/// each kind's own `check_against_target`, which `Generator::attach_drafter`
/// runs on the way in.
fn load_drafter(
    gguf: &std::sync::Arc<xwen::gguf::GgufFile>,
    generator: &Generator,
    runner: ExpertRunner,
    device: &candle_core::Device,
    draft_ctx: usize,
) -> Result<xwen::drafter::AttachedDrafter> {
    let kind = xwen::drafter::classify(&gguf.content)?;
    // Refused before the load, so a sidecar of the wrong kind costs no upload.
    kind.check_target_arch(generator.model_config().arch)?;
    Ok(match kind {
        xwen::drafter::DrafterKind::Dflash => {
            xwen::drafter::AttachedDrafter::Dflash(DflashDrafter::load(gguf, device, draft_ctx)?)
        }
        xwen::drafter::DrafterKind::Mtp => xwen::drafter::AttachedDrafter::Mtp(MtpDrafter::load(
            gguf,
            generator.model_config(),
            device,
            draft_ctx,
        )?),
        // Its experts run on the runner the target was loaded with.
        xwen::drafter::DrafterKind::Qwen4Mtp => {
            xwen::drafter::AttachedDrafter::Qwen4Mtp(xwen::qwen4exp::mtp::Qwen4MtpHead::load(
                gguf,
                generator.model_config(),
                runner,
                device,
                draft_ctx,
            )?)
        }
    })
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    // The server acquires ownership for each resident engine. One-shot commands
    // keep it until their model and device have been destroyed.
    let _residency = if matches!(
        &cli.cmd,
        Some(
            Cmd::Generate { .. }
                | Cmd::Chat { .. }
                | Cmd::Batch { .. }
                | Cmd::EncodeText { .. }
                | Cmd::Image { .. }
        )
    ) {
        Some(xwen::memory::acquire("cli", &|| Ok(()))?)
    } else {
        None
    };
    match cli.cmd {
        // No subcommand: serve, with whatever serve flags were passed at the
        // top level.
        None => run_serve(cli.serve),
        Some(Cmd::Fetch { select }) => {
            // Fetch is the registry's surface: a path is already on disk, and
            // quietly fetching the default beside it would be the wrong answer.
            if let Some(path) = select.path() {
                bail!(
                    "xwen fetch takes a checkpoint name, and {} is a path: there is nothing \
                     to fetch for a checkpoint that is already on disk",
                    path.display()
                );
            }
            let size = select.named().unwrap_or_default();
            // The sidecar first: its fetch can move the repo's `refs/main`,
            // and the model path printed has to be the one the cache
            // resolves to when the command is done.
            let drafter = ensure_drafter(size)?;
            let model = resolve_model(None, size)?;
            println!("model    {}", model.display());
            match drafter {
                Some(drafter) => println!("drafter  {}", drafter.display()),
                None => println!("drafter  none ({} ships no sidecar)", size.full_name()),
            }
            Ok(())
        }
        Some(Cmd::FetchModel { model }) => {
            let path = resolve_model(None, model)?;
            println!("model    {}", path.display());
            Ok(())
        }
        Some(Cmd::FetchLora { source }) => {
            let directory = xwen::zimage::lora::configured_dir()?;
            let path = xwen::hub::ensure_lora(&source, &directory)?;
            println!("lora    {}", path.display());
            Ok(())
        }
        Some(Cmd::Stats {
            by,
            since,
            model,
            surface,
            client,
            session,
            tag,
            all_tags,
            json,
            file,
        }) => {
            let query = metrics::StatsQuery {
                by: by.parse()?,
                since,
                model,
                surface,
                client,
                session,
                tag: match (tag, all_tags) {
                    (Some(tag), _) => metrics::TagFilter::only(&tag)?,
                    (None, true) => metrics::TagFilter::All,
                    (None, false) => metrics::TagFilter::Untagged,
                },
                file,
            };
            run_stats(&query, json)
        }
        Some(Cmd::Inspect { select }) => {
            let model = select.path();
            let selected = select.named();
            // Ahead of `resolve_model`, which fetches. A diffusion entry's
            // first file is `model_index.json`, so without this the run
            // downloaded 32.9 GB and then handed a JSON index to the GGUF
            // parser. `servable()` is the wrong question for inspect — the
            // Z-Image text encoder is unservable and inspecting it is exactly
            // what someone wants — so the gate is the format, and the sentence
            // is the entry's own.
            let requested = selected.unwrap_or_default();
            ensure!(
                !requested.is_diffusion(),
                "{}",
                requested.not_servable_message()
            );
            let path = resolve_model(model, requested)?;
            let device = candle_core::Device::Cpu;
            let source = CheckpointSource::open_for_inspection(&path, &device, selected)?;
            // A sidecar names its target's architecture and, on Qwen4, its
            // target's name, so an identity line would call it that
            // checkpoint. It gets its tables and what it is instead.
            if let Some((gguf, kind)) = source.gguf().and_then(|gguf| {
                xwen::drafter::sidecar_kind_name(&gguf.content).map(|kind| (gguf, kind))
            }) {
                print!("{}", gguf::describe_file(gguf));
                println!(
                    "\na {kind} drafter sidecar: pass it to --draft beside the checkpoint it \
                     drafts for"
                );
                match xwen::drafter::classify(&gguf.content) {
                    Ok(kind) => println!("drafter kind: {kind:?}"),
                    Err(e) => println!("drafter kind: unreadable ({e:#})"),
                }
                return Ok(());
            }
            let cfg = source.config()?;
            let identity = source.identify(&cfg, selected, "--model")?;
            // The tensor listing is a GGUF rendering of a GGUF file table; a
            // safetensors set has its own and no describer yet, so it prints
            // what a set knows about itself instead.
            if let Some(gguf) = source.gguf() {
                print!("{}", gguf::describe_file(gguf));
            }
            if let Some(set) = source.safetensors() {
                describe_safetensors_set(set);
            }
            println!(
                "\nidentifies as: {}",
                match identity {
                    Identity::Official(model) => format!("{} (official)", model.full_name()),
                    Identity::Assumed(model) => format!(
                        "{} — assumed, nothing in {} names a checkpoint",
                        model.full_name(),
                        path.display()
                    ),
                }
            );
            println!("\nparsed config: {cfg:#?}");
            Ok(())
        }
        Some(Cmd::Generate {
            select,
            prompt,
            tokenizer,
            max_tokens,
            moe_impl,
            max_ctx,
            raw,
            stats,
            min_think,
            max_think,
            ban_string,
            think,
            sampling,
            draft,
        }) => {
            // The floor bans `</think>` and the EOG ids for its first `min_think`
            // tokens, which only means "keep reasoning" when the prompt ends inside
            // the open `<think>` block the chat template writes. A raw prompt has no
            // such block, so the flag would just suppress stopping — reject it
            // rather than silently distort the generation.
            if raw && min_think > 0 {
                bail!(
                    "--min-think {min_think} is meaningless with --raw: the floor holds the model \
                     inside the chat template's <think> block, which a raw prompt never opens"
                );
            }
            // Same reasoning for the ceiling: with no open <think> block there is
            // nothing to steer out of, and the schedule would inject a transition
            // sentence and a stray `</think>` into ordinary text.
            if raw && max_think > 0 {
                bail!(
                    "--max-think {max_think} is meaningless with --raw: the ceiling steers the \
                     model out of the chat template's <think> block, which a raw prompt never opens"
                );
            }
            // Both template knobs describe the chat template, which a raw
            // prompt never renders.
            if raw && think.no_think {
                bail!(
                    "--no-think is meaningless with --raw: it closes the chat template's \
                     <think> block, which a raw prompt never opens"
                );
            }
            if raw && think.reasoning_effort.is_some() {
                bail!(
                    "--reasoning-effort is meaningless with --raw: it selects the chat \
                     template's system preamble, which a raw prompt never renders"
                );
            }
            // Validated whether or not thinking is on, so a 3.6 run learns
            // about a useless flag at startup rather than never.
            think.check_think_budgets(min_think, max_think)?;
            // Read before the template knobs are resolved: with `--model` the
            // FILE decides which checkpoint this is, and the dialect, the
            // drafter and the effort preamble all key off that answer.
            let model = select.path();
            let checkpoint = one_shot_checkpoint(
                model.as_deref(),
                select.named(),
                "--model",
                Model::default(),
            )?;
            let size = checkpoint.model;
            // Before `resolve_model` fetches, and before a load that on the
            // encoder would SUCCEED and generate from a corrupt layer.
            ensure_servable(size)?;
            let chat_opts = think.chat_options(size)?;
            let mut generator = build_generator(
                model,
                size,
                tokenizer.as_deref(),
                &moe_impl,
                max_ctx,
                // The mode-dependent sampling defaults follow the resolved
                // thinking state; a raw prompt has no mode and keeps the
                // (thinking-set) historical default, --no-think being rejected
                // above. The checkpoint is threaded in for the one default that
                // is keyed to it, the presence penalty.
                sampling.options(size, !think.no_think),
                Some(&draft),
            )?;
            generator.set_min_think(min_think);
            generator.set_max_think(max_think)?;
            generator.set_banned_strings(&ban_string)?;

            // Qwen has no BOS; raw mode feeds the prompt bytes verbatim.
            // Raw prompts are trusted whole (no content ranges); chat prompts
            // carry the user text's ranges so literal control-token strings in
            // it encode as plain text.
            let (text, content_ranges, entry) = if raw {
                // A raw prompt has no template and so no reasoning block.
                (prompt.clone(), Vec::new(), ThinkingEntry::Answer)
            } else {
                // The checkpoint's own template dialect, with the run's
                // thinking and effort knobs applied.
                build_prompt_with_spans(&[Message::User(prompt)], &chat_opts)?
            };

            let mut stdout = std::io::stdout();
            let gstats = generator.generate_with_content_ranges(
                &text,
                &content_ranges,
                entry,
                max_tokens,
                &mut |chunk| {
                    print!("{chunk}");
                    let _ = stdout.flush();
                },
                &mut || false,
            );
            // A failure is a run that happened and produced nothing, recorded
            // like the other surfaces record theirs before the error goes on.
            let gstats = match gstats {
                Ok(stats) => stats,
                Err(error) => {
                    let mut run = RunRecord::new("generate", checkpoint.label.clone());
                    run.ok = false;
                    metrics::record_quietly(&run);
                    return Err(error);
                }
            };
            println!();

            // Past here generation returned, which on this command means an EOG
            // token or the token cap: it polls no cancel, so Ctrl-C kills the
            // process outright and an interrupted run leaves no record at all.
            let mut run = RunRecord::new("generate", checkpoint.label.clone());
            // `generate` prefills from a reset cache, so nothing is ever read
            // back and the whole prompt is prefill.
            run.prompt_tokens = gstats.prefill_tokens;
            run.prefill_tokens = gstats.prefill_tokens;
            run.prefill_secs = gstats.prefill_secs;
            run.decode_tokens = gstats.decode_tokens;
            run.decode_secs = gstats.decode_secs;
            run.thinking_tokens = gstats.think.map(|think| think.tokens);
            run.drafted = gstats.spec.map(|spec| spec.drafted);
            run.accepted = gstats.spec.map(|spec| spec.accepted);
            metrics::record_quietly(&run);

            if stats {
                eprintln!(
                    "\nprefill: {} tokens in {:.2}s ({:.1} tok/s)\ndecode:  {} tokens in {:.2}s ({:.1} tok/s)",
                    gstats.prefill_tokens,
                    gstats.prefill_secs,
                    gstats.prefill_tps(),
                    gstats.decode_tokens,
                    gstats.decode_secs,
                    gstats.decode_tps(),
                );
                if let Some(spec) = &gstats.spec {
                    // Per-round-class tok/s: did drafting pay off within THIS
                    // run? Buckets with zero rounds are skipped (a margin-0 run
                    // can have no plain rounds; a paused run no drafted ones).
                    if spec.plain_rounds > 0 && spec.plain_ms > 0.0 {
                        eprintln!(
                            "         plain:       {:>5} tok in {:.2}s ({:.1} tok/s over {} rounds)",
                            spec.plain_rounds,
                            spec.plain_ms / 1000.0,
                            spec.plain_rounds as f64 / (spec.plain_ms / 1000.0),
                            spec.plain_rounds,
                        );
                    }
                    if spec.spec_rounds > 0 && spec.spec_ms > 0.0 {
                        eprintln!(
                            "         drafted:     {:>5} tok in {:.2}s ({:.1} tok/s over {} rounds, {:.1} tok/round)",
                            spec.spec_tokens,
                            spec.spec_ms / 1000.0,
                            spec.spec_tokens as f64 / (spec.spec_ms / 1000.0),
                            spec.spec_rounds,
                            spec.spec_tokens as f64 / spec.spec_rounds as f64,
                        );
                    }
                    if spec.full_accept_rounds > 0 && spec.full_accept_ms > 0.0 {
                        eprintln!(
                            "         full-accept: {:>5} tok in {:.2}s ({:.1} tok/s over {} rounds)",
                            spec.full_accept_tokens,
                            spec.full_accept_ms / 1000.0,
                            spec.full_accept_tokens as f64 / (spec.full_accept_ms / 1000.0),
                            spec.full_accept_rounds,
                        );
                    }
                    // The comparison needs a stable plain baseline; a handful
                    // of plain rounds is noise, not a rate.
                    if spec.plain_rounds >= 8
                        && spec.spec_rounds > 0
                        && spec.plain_ms > 0.0
                        && spec.spec_ms > 0.0
                    {
                        let plain_rate = spec.plain_rounds as f64 / (spec.plain_ms / 1000.0);
                        let drafted_rate = spec.spec_tokens as f64 / (spec.spec_ms / 1000.0);
                        // Estimated net effect over the whole run: what the
                        // run's own plain rate would have cost for every
                        // committed token, vs the model time actually spent —
                        // plain forwards + full speculative rounds + drafter
                        // time wasted on rounds that ended plain + the chain
                        // head's deferred syncs, which run between rounds and
                        // which a plain run would not pay. Those four
                        // partition decode-loop model time with no double
                        // counting.
                        let total_tokens = (spec.plain_rounds + spec.spec_tokens) as f64;
                        let baseline_secs = total_tokens / plain_rate;
                        let actual_secs = (spec.plain_ms
                            + spec.spec_ms
                            + (spec.draft_ms - spec.spec_draft_ms).max(0.0)
                            + spec.sync_ms)
                            / 1000.0;
                        eprintln!(
                            "         drafting:    {:.2}x vs plain on drafted rounds; est. net {:+.1}% overall",
                            drafted_rate / plain_rate,
                            (baseline_secs / actual_secs - 1.0) * 100.0,
                        );
                    }
                }
                if let Some(think) = &gstats.think {
                    let exit = match (think.closed, think.forced) {
                        (true, true) => "forced",
                        (true, false) => "closed on its own",
                        (false, _) => "never closed",
                    };
                    eprintln!(
                        "think:   {} tokens of {max_think} budget, {exit}; wrap-up {}",
                        think.tokens,
                        if think.wrapup_fired {
                            "injected"
                        } else {
                            "not needed"
                        },
                    );
                }
                if let Some(spec) = &gstats.spec {
                    let paused = if spec.paused_rounds > 0 {
                        format!(" ({} paused)", spec.paused_rounds)
                    } else {
                        String::new()
                    };
                    eprintln!(
                        "spec:    {} rounds{paused}, {} drafted, {} accepted ({:.1}%), {} rejected",
                        spec.rounds,
                        spec.drafted,
                        spec.accepted,
                        spec.acceptance_rate() * 100.0,
                        spec.rejected(),
                    );
                    // Verify averages over all rounds (>= 1 here since a spec
                    // line only prints after decode ran); draft averages over
                    // the rounds the drafter actually ran — draft_ms accrues
                    // only on those, so dividing by all rounds would understate
                    // the per-draft cost whenever auto-pause skipped drafting.
                    let rounds = spec.rounds.max(1) as f64;
                    let draft_rounds = spec.draft_rounds.max(1) as f64;
                    eprintln!(
                        "         {} verified positions; draft {:.1}s ({:.0}ms/draft), verify {:.1}s ({:.0}ms/round)",
                        spec.verify_positions,
                        spec.draft_ms / 1000.0,
                        spec.draft_ms / draft_rounds,
                        spec.verify_ms / 1000.0,
                        spec.verify_ms / rounds,
                    );
                    eprintln!(
                        "         accept shapes: {} full, {} partial, {} zero; deepest at position {}",
                        spec.full_accept_rounds,
                        spec.partial_accept_rounds,
                        spec.zero_accept_rounds,
                        spec.deepest_spec_pos,
                    );
                    if spec.sync_rows > 0 {
                        let batched = if spec.sync_batched_rows > 0 {
                            format!(
                                "; {} of them in batches at {:.2}ms/row",
                                spec.sync_batched_rows,
                                spec.sync_batched_ms / spec.sync_batched_rows as f64,
                            )
                        } else {
                            String::new()
                        };
                        eprintln!(
                            "         head sync: {} rows in {:.1}ms ({:.2}ms/row{batched}), outside the rounds",
                            spec.sync_rows,
                            spec.sync_ms,
                            spec.sync_ms / spec.sync_rows as f64,
                        );
                    }
                    let (as_steps, batched) = xwen::ops::verify_span_arms();
                    if as_steps + batched > 0 {
                        eprintln!(
                            "         verify arms: {batched} spans batched, {as_steps} as decode steps",
                        );
                    }
                    let routes = xwen::ops::verify_span_routes();
                    if routes != xwen::ops::VerifySpanRoutes::default() {
                        eprintln!(
                            "         verify spans: {} on the row route, {} too wide for it, {} with it closed",
                            routes.rows, routes.wide, routes.closed,
                        );
                    }
                }
            }
            Ok(())
        }
        Some(Cmd::Chat {
            select,
            tokenizer,
            max_tokens,
            moe_impl,
            max_ctx,
            show_thinking,
            min_think,
            max_think,
            ban_string,
            think,
            sampling,
            draft,
        }) => {
            // Validated before the 20 GB load, like every startup cross-check.
            think.check_think_budgets(min_think, max_think)?;
            let model = select.path();
            let checkpoint = one_shot_checkpoint(
                model.as_deref(),
                select.named(),
                "--model",
                Model::default(),
            )?;
            let size = checkpoint.model;
            // Before `resolve_model` fetches, and before a load that on the
            // encoder would SUCCEED and generate from a corrupt layer.
            ensure_servable(size)?;
            let chat_opts = think.chat_options(size)?;
            let mut generator = build_generator(
                model,
                size,
                tokenizer.as_deref(),
                &moe_impl,
                max_ctx,
                sampling.options(size, !think.no_think),
                Some(&draft),
            )?;
            generator.set_min_think(min_think);
            generator.set_max_think(max_think)?;
            generator.set_banned_strings(&ban_string)?;
            repl::run(
                &mut generator,
                max_tokens,
                show_thinking,
                chat_opts,
                &checkpoint.label,
            )
        }
        Some(Cmd::Batch {
            model,
            tokenizer,
            moe_impl,
            max_ctx,
            draft,
        }) => run_batch(model, tokenizer, &moe_impl, max_ctx, &draft),
        Some(Cmd::Serve(args)) => run_serve(args),
        Some(Cmd::EncodeText {
            model,
            layer,
            prompt,
            prompt_file,
            output,
            max_ctx,
            verbose,
        }) => run_encode_text(model, layer, prompt, prompt_file, &output, max_ctx, verbose),
        Some(Cmd::Image {
            prompt,
            width,
            height,
            steps,
            seed,
            out,
            model,
            latents,
            cap_feats,
            dump,
            controls,
        }) => run_image(ImageArgs {
            prompt,
            width,
            height,
            steps,
            seed,
            out,
            model,
            latents,
            cap_feats,
            dump,
            controls,
        }),
    }
}

/// Which registry pipeline the snapshot at `root` holds, read off the
/// `_class_name` its `model_index.json` declares. A snapshot is a directory of
/// component directories with no name of its own, and the pipeline class is the
/// one thing in it that says which graph the components belong to.
fn pipeline_at(root: &Path) -> Result<Model> {
    let index = root.join("model_index.json");
    let text =
        std::fs::read_to_string(&index).with_context(|| format!("reading {}", index.display()))?;
    let parsed: serde_json::Value =
        serde_json::from_str(&text).with_context(|| format!("parsing {}", index.display()))?;
    match parsed.get("_class_name").and_then(|name| name.as_str()) {
        Some("ZImagePipeline") => Ok(Model::ZImageTurbo),
        Some("QwenImage21Pipeline") => Ok(Model::QwenImage21),
        other => bail!(
            "{} declares the pipeline class {other:?}, which is none this build knows \
             (ZImagePipeline, QwenImage21Pipeline)",
            index.display()
        ),
    }
}

/// `xwen encode-text`: the text-encoder reading of a Qwen3 checkpoint.
///
/// The prompt is rendered exactly as diffusers' `ZImagePipeline._encode_prompt`
/// renders it — one user turn, generation prompt appended, thinking enabled,
/// which on the Qwen3 dialect opens no `<think>` block — through the same
/// renderer the chat surfaces use, so the two cannot drift. Tokenized with the
/// checkpoint's OWN `tokenizer.json` (never the embedded Qwen 3.6 one: a
/// different vocabulary), truncated to the encoder entry's `max_tokens` when it
/// has one (the pipeline's `max_length`), then run through
/// `XwenModel::encode` at the requested hidden-state index.
///
/// The load goes through `XwenModel::load_encoder`, the one entry that accepts
/// a checkpoint with zero-filled planes, because the layer such a plane sits in
/// is never run: `--layer` above the entry's `max_layer` is refused here, naming
/// the planes.
#[allow(clippy::too_many_arguments)]
fn run_encode_text(
    model: Option<ModelRef>,
    layer: Option<usize>,
    prompt: Option<String>,
    prompt_file: Option<PathBuf>,
    output: &Path,
    max_ctx: usize,
    verbose: bool,
) -> Result<()> {
    let prompt = match (prompt, prompt_file) {
        (Some(text), None) => text,
        (None, Some(path)) => std::fs::read_to_string(&path)
            .with_context(|| format!("reading the prompt file {}", path.display()))?,
        (None, None) => {
            bail!("encode-text needs a prompt: pass --prompt <text> or --prompt-file <path>")
        }
        (Some(_), Some(_)) => bail!("--prompt and --prompt-file are mutually exclusive"),
    };
    // A whole diffusion pipeline, named or pointed at, means the part of it
    // that encodes: its text encoder entry, the same repo one subdirectory
    // down. The remap happens here rather than being a second name for the
    // encoder entry, because `xwen image` wants the pipeline under that alias.
    let (named, model) = match model {
        Some(ModelRef::Registry(pipeline)) if pipeline.is_diffusion() => {
            let encoder = pipeline
                .text_encoder()
                .with_context(|| format!("{} names no text encoder", pipeline.full_name()))?;
            (Some(encoder), None)
        }
        Some(ModelRef::Registry(named)) => (Some(named), None),
        // Either spelling of a snapshot counts, the directory or its
        // `model_index.json`, which is what `xwen fetch` prints, and the rule is
        // `checkpoint::diffusion_snapshot_root`'s, the same one the loader
        // refuses that path by. Written twice they drift, and the drift is this
        // command accepting a shape the loader then refuses. Every pipeline in
        // the registry keeps its encoder in the same place, so the first one
        // whose subdirectory is there answers for a snapshot nobody named.
        Some(ModelRef::Path(path)) => match xwen::checkpoint::diffusion_snapshot_root(&path) {
            Some(root) => {
                let inside = xwen::hub::MODELS
                    .iter()
                    .filter_map(|pipeline| pipeline.text_encoder())
                    .filter_map(|encoder| Path::new(encoder.file()).parent())
                    .map(|subdir| root.join(subdir))
                    .find(|dir| dir.is_dir())
                    .with_context(|| {
                        format!("{} holds no text encoder directory", root.display())
                    })?;
                (None, Some(inside))
            }
            None => (None, Some(path)),
        },
        None => (None, None),
    };
    // Unlike every other command, the zero-flag default is the encoder entry:
    // encoding is what that checkpoint is for, and the global default
    // (Flash-Next, a GGUF) has no hidden-state encoder at all.
    let checkpoint = one_shot_checkpoint(
        model.as_deref(),
        named,
        "--model",
        Model::ZImageTurboEncoder,
    )?;
    let size = checkpoint.model;
    // Kept even though the remap above makes it unreachable from the flag: it
    // is the sentence a future route into here would need, and it must not be
    // the GGUF one, a diffusion pipeline being neither.
    ensure!(
        !size.is_diffusion(),
        "{} is a text-to-image pipeline rather than a language model; its text encoder is \
         --model {}, and `xwen image` runs the pipeline itself",
        size.full_name(),
        Model::ZImageTurboEncoder
    );
    ensure!(
        size.is_safetensors(),
        "{} is a GGUF checkpoint; the hidden-state encoder runs the Qwen3 dense safetensors \
         checkpoints only (--model zimage-turbo-encoder, qwen-image-2.1-encoder, qwen3-4b \
         or qwen3-4b-instruct-2507)",
        size.full_name()
    );
    let path = resolve_model(model, size)?;
    let device = gguf::metal_device()?;
    let _drain = xwen::memory::DeviceDrain(device.clone());
    let source = CheckpointSource::open(&path, &device, Some(size))?;
    let set = source
        .safetensors()
        .with_context(|| format!("{} did not open as a safetensors set", path.display()))?
        .clone();
    let n_layer = set.config().n_layer;

    // The hidden-state index: the flag, else the entry's pipeline reading,
    // else the normed output of a plain language model.
    let spec = size.encoder_spec();
    let layer = layer.unwrap_or_else(|| spec.map(|s| s.layer).unwrap_or(n_layer));
    ensure!(
        layer <= n_layer,
        "--layer {layer} is past the last hidden state: {} has {n_layer} layers, so its \
         indices run 0 (the embeddings) through {n_layer} (after the final norm)",
        size.full_name()
    );
    if let Some(spec) = spec {
        ensure!(
            layer <= spec.max_layer,
            "--layer {layer} would evaluate layers this checkpoint cannot compute: {} ships {} \
             zero-filled ({}), so its hidden states are trustworthy only through index {}",
            size.full_name(),
            if set.zero_runs().len() == 1 {
                "one plane"
            } else {
                "planes"
            },
            set.zero_runs()
                .iter()
                .map(|(name, _)| name.as_str())
                .collect::<Vec<_>>()
                .join(", "),
            spec.max_layer
        );
    }

    // What the last index means is the entry's to say: a pipeline that reads
    // the un-normed residual there gets it, everything else gets transformers'
    // numbering, in which the last entry is the normed output.
    let read = spec.map(|s| xwen::hub::EncoderSpec { layer, ..s });
    let pre_norm = read.is_some_and(|s| !s.final_norm);
    let (text, ids, dropped) = encoder_prompt_ids(size, set.tokenizer_path(), prompt)?;
    if verbose {
        eprintln!("xwen: rendered prompt ({} bytes):\n{text}", text.len());
        eprintln!("xwen: {} token ids: {ids:?}", ids.len());
        eprintln!(
            "xwen: hidden-state index {layer} of 0..={n_layer}{}",
            if layer == n_layer && pre_norm {
                ", before the final norm"
            } else {
                ""
            }
        );
        if dropped > 0 {
            eprintln!("xwen: the first {dropped} rows are the system turn and are not written");
        }
    }

    let load_start = std::time::Instant::now();
    let mut model = xwen::model::XwenModel::load_encoder(source, max_ctx)?;
    eprintln!(
        "xwen: model loaded in {:.1}s",
        load_start.elapsed().as_secs_f64()
    );
    let encode_start = std::time::Instant::now();
    let (hidden, n_tokens) = match read {
        Some(spec) => model.encode_spec(&ids, &spec)?,
        None => model.encode(&ids, layer)?,
    };
    // The pipeline's own cut: the encoder reads the whole sequence, and the
    // rows of the fixed system turn are not part of the conditioning.
    let n_tokens = n_tokens - dropped;
    let hidden = hidden.narrow(0, dropped, n_tokens)?.contiguous()?;
    let encode_ms = encode_start.elapsed().as_secs_f64() * 1000.0;

    // `input_ids` as i64, the dtype a torch-side consumer expects for ids: the
    // ids of the rows written, so the two tensors stay row for row.
    let input_ids: Vec<i64> = ids[dropped..].iter().map(|&id| i64::from(id)).collect();
    let input_ids = candle_core::Tensor::new(input_ids.as_slice(), &candle_core::Device::Cpu)?;
    let tensors: std::collections::HashMap<&str, candle_core::Tensor> =
        [("hidden", hidden), ("input_ids", input_ids)]
            .into_iter()
            .collect();
    candle_core::safetensors::save(&tensors, output)
        .with_context(|| format!("writing {}", output.display()))?;
    println!(
        "{n_tokens} tokens, hidden state {layer} [{n_tokens}, {}] bf16 written to {} ({encode_ms:.0}ms)",
        set.config().hidden_size,
        output.display()
    );
    Ok(())
}

/// The prompt as `size`'s pipeline renders it: the text, every id the encoder
/// reads, and how many leading rows of its output the pipeline drops.
///
/// Z-Image's is [`xwen::zimage::conditioning::prompt_ids`] with the truncation
/// said out loud: the pipeline cuts a long prompt silently, and a CLI user
/// should hear that the text past the limit was not encoded. Qwen-Image's is
/// its own raw template ([`xwen::qwen_image::conditioning`]), whose system turn
/// is encoded and then dropped.
fn encoder_prompt_ids(
    size: Model,
    tokenizer_path: &Path,
    prompt: String,
) -> Result<(String, Vec<u32>, usize)> {
    if size == Model::QwenImage21Encoder {
        let rendered =
            xwen::qwen_image::conditioning::prompt_ids(size, tokenizer_path, &prompt, &[])?;
        return Ok((rendered.text, rendered.ids, rendered.drop));
    }
    let rendered = xwen::zimage::conditioning::prompt_ids(size, tokenizer_path, &prompt)?;
    if let Some(from) = rendered.truncated_from {
        eprintln!(
            "xwen: prompt is {from} tokens, truncated to {}'s pipeline limit of {} (the text \
             past that is not encoded)",
            size.full_name(),
            rendered.ids.len()
        );
    }
    Ok((rendered.text, rendered.ids, 0))
}

/// `xwen image`'s flags, gathered so the run function has a name per field.
#[derive(clap::Args, Debug)]
struct ImageControlArgs {
    /// Source image for img2img or masked editing.
    #[arg(long)]
    init: Option<PathBuf>,
    /// Amount of denoising, from zero to one.
    #[arg(long, requires = "init")]
    strength: Option<f64>,
    /// Repaint mask: white repaints and black preserves.
    #[arg(long, requires = "init")]
    mask: Option<PathBuf>,
    /// Gaussian mask blur in output pixels.
    #[arg(long, requires = "mask")]
    mask_blur: Option<f32>,
    /// Transformer adapter file or name, optionally followed by :weight.
    #[arg(long = "lora")]
    loras: Vec<String>,
    /// Control map or photograph to preprocess.
    #[arg(long)]
    control: Option<PathBuf>,
    /// Control-map preparation: none, canny, pose, depth.
    #[arg(long, requires = "control")]
    control_type: Option<String>,
    /// Control residual scale (default 0.75).
    #[arg(long, requires = "control")]
    control_scale: Option<f64>,
    /// Schedule fractions start:end (default 0:0.8).
    #[arg(long, requires = "control")]
    control_window: Option<String>,
}

struct ImageArgs {
    prompt: String,
    width: Option<usize>,
    height: Option<usize>,
    controls: ImageControlArgs,
    steps: Option<usize>,
    seed: Option<u64>,
    out: PathBuf,
    model: Option<ModelRef>,
    latents: Option<PathBuf>,
    cap_feats: Option<PathBuf>,
    dump: Option<PathBuf>,
}

/// The files of a diffusion entry that its PIPELINE loads: what the entry
/// lists minus what its text encoder's entry lists. A run whose caption came in
/// as a file opens none of the encoder's, and must not fetch them.
fn pipeline_files(size: Model) -> Vec<&'static str> {
    let encoder = size.text_encoder().map(Model::files).unwrap_or(&[]);
    size.files()
        .iter()
        .copied()
        .filter(|file| !encoder.contains(file))
        .collect()
}

/// The snapshot root of the cached pipeline `size`, fetching what is missing:
/// the whole entry, or with `with_encoder` false only [`pipeline_files`].
fn resolve_pipeline_root(size: Model, with_encoder: bool) -> Result<PathBuf> {
    let index = if with_encoder {
        resolve_model(None, size)?
    } else {
        let files = pipeline_files(size);
        let missing = files
            .iter()
            .filter(|file| xwen::hub::cached_file(size.repo(), file).is_none())
            .count();
        if missing > 0 {
            eprintln!(
                "xwen: {} ({missing} of its {} pipeline files) is not in the Hugging Face cache; \
                 downloading (resumes in place; the text encoder is not fetched, the caption \
                 being injected)",
                size.repo(),
                files.len()
            );
        }
        let mut first = None;
        for file in files {
            let path = xwen::hub::ensure_file(size.repo(), file)?;
            first.get_or_insert(path);
        }
        first.context("the pipeline entry lists no file of its own")?
    };
    Ok(index
        .parent()
        .context("the cached model_index.json has no parent directory")?
        .to_path_buf())
}

/// Why `xwen image` does not run `size`, naming what it does run. The
/// pipelines are read off the registry, the entries that name a text encoder,
/// so a new one is offered here without this sentence being edited. An entry
/// that IS such an encoder is pointed at the command that runs it.
fn not_an_image_pipeline(size: Model) -> String {
    let pipelines: Vec<String> = xwen::hub::MODELS
        .into_iter()
        .filter(|entry| entry.text_encoder().is_some())
        .map(|entry| format!("{} (--model {entry})", entry.full_name()))
        .collect();
    let owner = xwen::hub::MODELS
        .into_iter()
        .find(|entry| entry.text_encoder() == Some(size));
    let encoder_note = match owner {
        Some(owner) => format!(
            "; it is the text encoder of {}, and `xwen encode-text --model {size}` runs it \
             alone",
            owner.full_name()
        ),
        None => String::new(),
    };
    format!(
        "{} is not a text-to-image checkpoint; `xwen image` runs {}{encoder_note}",
        size.full_name(),
        pipelines.join(" and ")
    )
}

/// The flags of `xwen image` that Qwen-Image 2.1 has no counterpart for, as the
/// user typed them. Img2img, masks, ControlNet and LoRA are Z-Image mechanisms:
/// their weights and their latent space are that model's.
fn flags_qwen_image_lacks(controls: &ImageControlArgs) -> Vec<&'static str> {
    let ImageControlArgs {
        init,
        strength,
        mask,
        mask_blur,
        loras,
        control,
        control_type,
        control_scale,
        control_window,
    } = controls;
    [
        (init.is_some(), "--init"),
        (strength.is_some(), "--strength"),
        (mask.is_some(), "--mask"),
        (mask_blur.is_some(), "--mask-blur"),
        (!loras.is_empty(), "--lora"),
        (control.is_some(), "--control"),
        (control_type.is_some(), "--control-type"),
        (control_scale.is_some(), "--control-scale"),
        (control_window.is_some(), "--control-window"),
    ]
    .into_iter()
    .filter_map(|(given, flag)| given.then_some(flag))
    .collect()
}

/// `xwen image --model qwen-image-2.1`: prompt to PNG through
/// `qwen_image::QwenImagePipeline`.
///
/// The text encoder is the pipeline entry's `text_encoder()`, opened as its own
/// registry entry and read before the final norm as its spec says, the prompt
/// rendered by `qwen_image::conditioning` and the system turn's rows dropped.
/// Unlike Z-Image's, this encoder does NOT stay resident: it is 15 GB beside a
/// 14 GB transformer, its one forward is over before the first denoising step,
/// and so it is dropped and the device drained before the transformer loads.
fn run_qwen_image(args: ImageArgs, root: Option<PathBuf>) -> Result<()> {
    use xwen::qwen_image::pipeline::{DEFAULT_STEPS, ImageOptions, QwenImagePipeline, write_png};

    let size = Model::QwenImage21;
    let encoder_entry = size
        .text_encoder()
        .context("the Qwen-Image 2.1 entry names no text encoder")?;
    let spec = encoder_entry
        .encoder_spec()
        .context("the pipeline's text encoder entry carries no encoder spec")?;
    // Everything the run can be wrong about is checked before a byte loads.
    let lacking = flags_qwen_image_lacks(&args.controls);
    ensure!(
        lacking.is_empty(),
        "{} takes a prompt and nothing else: {} {} Z-Image-Turbo's (--model {})",
        size.full_name(),
        lacking.join(", "),
        if lacking.len() == 1 { "is" } else { "are" },
        Model::ZImageTurbo
    );
    xwen::qwen_image::transformer::Arms::from_env()?;
    xwen::qwen_image::vae::VaeImpl::from_env()?;
    xwen::qwen_image::pipeline::CacheArm::from_env()?;
    if args.cap_feats.is_none() {
        xwen::qwen3::AttnImpl::from_env()?;
    }
    let (width, height) = match (args.width, args.height) {
        (Some(w), Some(h)) => (w, h),
        (None, None) => (1024, 1024),
        _ => anyhow::bail!("--width and --height must be supplied together"),
    };
    QwenImagePipeline::check_size(width, height)?;
    let steps = args.steps.unwrap_or(DEFAULT_STEPS);
    ensure!(steps >= 1, "--steps must be at least 1");
    let peak = xwen::memory::qwen_image_peak(u32::try_from(width)?, u32::try_from(height)?)?;
    xwen::memory::admit("cli image", peak)?;
    let latents = match &args.latents {
        Some(path) => Some(QwenImagePipeline::read_latents(path, width, height)?),
        None => None,
    };
    let injected_cap = match &args.cap_feats {
        Some(path) => {
            let cap = QwenImagePipeline::read_cap_feats(path)?;
            QwenImagePipeline::check_layout(cap.dim(0)?, width, height)?;
            Some(cap)
        }
        None => None,
    };
    if let Some(dir) = &args.dump {
        std::fs::create_dir_all(dir)
            .with_context(|| format!("creating the dump directory {}", dir.display()))?;
    }

    // The prompt is rendered from the tokenizer alone, a few megabytes, before
    // any weight is resolved: one that is too long, or that overruns the rope
    // beside this image, is refused for the price of that one file.
    let prompt = match &injected_cap {
        Some(_) => None,
        None => {
            let relative = encoder_entry
                .safetensors_tokenizer()
                .context("the encoder entry names no tokenizer")?;
            let tokenizer_path = match &root {
                Some(root) => root.join(relative),
                None => {
                    if xwen::hub::cached_file(size.repo(), relative).is_none() {
                        eprintln!(
                            "xwen: {}/{relative} is not in the Hugging Face cache; downloading \
                             (11 MB, read before the weights so the prompt is checked first)",
                            size.repo()
                        );
                    }
                    xwen::hub::ensure_file(size.repo(), relative)?
                }
            };
            let (_text, ids, dropped) =
                encoder_prompt_ids(encoder_entry, &tokenizer_path, args.prompt.clone())?;
            QwenImagePipeline::check_layout(ids.len() - dropped, width, height)?;
            Some((ids, dropped))
        }
    };

    let root = match root {
        Some(root) => root,
        None => resolve_pipeline_root(size, prompt.is_some())?,
    };
    let encoder_dir = root.join(
        Path::new(encoder_entry.file())
            .parent()
            .context("the encoder entry's config has no parent directory")?,
    );

    let device = gguf::metal_device()?;
    let _drain = xwen::memory::DeviceDrain(device.clone());
    let total_start = std::time::Instant::now();
    // What Metal has allocated for this process, in GB: the figure that shows
    // the encoder really left before the transformer arrived.
    let held = |device: &candle_core::Device| {
        xwen::memory::sample("", Some(device))
            .metal_allocated_bytes
            .unwrap_or(0) as f64
            / 1e9
    };

    let cap_feats = match injected_cap {
        Some(cap) => {
            let (t, dim) = cap.dims2()?;
            eprintln!(
                "xwen: caption features from {} ({t} tokens x {dim}, {:?}); the prompt is ignored",
                args.cap_feats.as_deref().unwrap_or(Path::new("")).display(),
                cap.dtype()
            );
            cap
        }
        None => {
            let load_start = std::time::Instant::now();
            let (ids, dropped) = prompt.context("the prompt was rendered before the load")?;
            let source = CheckpointSource::open(&encoder_dir, &device, Some(encoder_entry))?;
            let mut encoder = xwen::model::XwenModel::load_encoder(source, spec.max_tokens)?;
            eprintln!(
                "xwen: text encoder loaded in {:.1}s",
                load_start.elapsed().as_secs_f64()
            );
            let encode_start = std::time::Instant::now();
            let (hidden, n_tokens) = encoder.encode_spec(&ids, &spec)?;
            let n_tokens = n_tokens - dropped;
            // Onto the CPU, so nothing of the encoder's is referenced from the
            // device once it goes: the rows are a few hundred kilobytes.
            let cap_feats = hidden
                .narrow(0, dropped, n_tokens)?
                .to_device(&candle_core::Device::Cpu)?
                .contiguous()?;
            eprintln!(
                "xwen: {n_tokens} prompt tokens encoded in {:.0}ms ({dropped} system rows dropped)",
                encode_start.elapsed().as_secs_f64() * 1000.0
            );
            xwen::memory::log_event("cli Qwen-Image 2.1 encoder resident", Some(&device));
            // Drained before the drop, a buffer freed under work still queued
            // against it being the one way this goes wrong.
            device.synchronize()?;
            let before = held(&device);
            drop(hidden);
            drop(encoder);
            device.synchronize()?;
            eprintln!(
                "xwen: text encoder released, the device holds {:.1} GB (was {before:.1})",
                held(&device)
            );
            xwen::memory::log_event("cli Qwen-Image 2.1 encoder released", Some(&device));
            cap_feats
        }
    };

    let load_start = std::time::Instant::now();
    let pipeline = QwenImagePipeline::load(&root, &device)?;
    // Admission ran on the arm the environment names; the pipeline knows the
    // one it resolved to, and a taller estimate is admitted before it renders.
    let loaded_peak = pipeline.loaded_peak_bytes(width, height)?;
    if loaded_peak > peak {
        xwen::memory::admit("cli image", loaded_peak)?;
    }
    xwen::memory::log_event("cli Qwen-Image 2.1 loaded", Some(&device));
    device.synchronize()?;
    eprintln!(
        "xwen: transformer and VAE loaded in {:.1}s, the device holds {:.1} GB",
        load_start.elapsed().as_secs_f64(),
        held(&device)
    );

    let seed = args.seed.unwrap_or_else(rand::random::<u64>);
    let noise_source = match &args.latents {
        Some(path) => format!("latents from {}", path.display()),
        None => format!("seed {seed}"),
    };
    eprintln!("xwen: {noise_source}");

    let opts = ImageOptions {
        width,
        height,
        steps,
        seed,
        latents,
    };
    let rendered = pipeline.generate(&cap_feats, &opts)?;
    xwen::memory::log_event(
        &format!("cli image finished: {width}x{height}, {steps} steps"),
        Some(&device),
    );
    let timings = &rendered.timings;
    for (i, secs) in timings.steps.iter().enumerate() {
        eprintln!("xwen: step {}/{steps} {:.2}s", i + 1, secs);
    }
    eprintln!(
        "xwen: VAE decode {:.2}s, the device holds {:.1} GB",
        timings.vae_decode,
        held(&device)
    );
    let channels = rendered.image.dim(0)?;
    eprintln!(
        "xwen: alpha min {} of 255, {} clear pixels (alpha <= {}); written as {} ({} clear \
         pixels keep the alpha plane)",
        rendered.alpha_min,
        rendered.clear_pixels,
        xwen::qwen_image::pipeline::CLEAR_ALPHA_MAX,
        if channels == 4 { "RGBA" } else { "RGB" },
        xwen::qwen_image::pipeline::CLEAR_PIXELS_MIN
    );
    write_png(&rendered.image, &args.out)?;
    if let Some(dir) = &args.dump {
        let cpu = |t: &candle_core::Tensor| t.to_device(&candle_core::Device::Cpu);
        candle_core::safetensors::save(
            &std::collections::HashMap::from([(
                "velocity".to_string(),
                cpu(rendered
                    .velocity0
                    .as_ref()
                    .context("no velocity: no denoising step ran")?)?,
            )]),
            dir.join("velocity0.safetensors"),
        )?;
        candle_core::safetensors::save(
            &std::collections::HashMap::from([(
                "latents".to_string(),
                cpu(&rendered.final_latents)?,
            )]),
            dir.join("latents-final.safetensors"),
        )?;
        eprintln!(
            "xwen: velocity0 and final latents written under {}",
            dir.display()
        );
    }
    println!(
        "{}x{}, {} steps, {noise_source}, written to {} ({:.1}s total)",
        width,
        height,
        steps,
        args.out.display(),
        total_start.elapsed().as_secs_f64()
    );
    Ok(())
}

/// `xwen image`: prompt to PNG. This is Z-Image-Turbo's run; Qwen-Image 2.1
/// branches off into [`run_qwen_image`] as soon as the pipeline is known.
///
/// The text encoder is opened as its OWN registry entry — the pipeline entry's
/// `text_encoder()` — through `CheckpointSource` and `XwenModel::load_encoder`,
/// so it gets the zero-run allowlist and the tokenizer path that entry
/// carries, and its hidden state is the one `encode-text` writes. The
/// transformer and the VAE load through `zimage::ZImagePipeline`. Everything
/// stays resident for the run.
fn run_image(args: ImageArgs) -> Result<()> {
    use xwen::zimage::pipeline::{ImageOptions, ZImagePipeline, write_png};

    // A name is the registry's; a path is a snapshot root, and its
    // `model_index.json` says which pipeline it holds.
    let (size, root) = match &args.model {
        None => (Model::ZImageTurbo, None),
        Some(ModelRef::Registry(named)) => (*named, None),
        Some(ModelRef::Path(path)) => {
            let root = xwen::checkpoint::diffusion_snapshot_root(path).with_context(|| {
                format!(
                    "{} is not a diffusion snapshot root (no model_index.json in it)",
                    path.display()
                )
            })?;
            (pipeline_at(&root)?, Some(root))
        }
    };
    // Everything below is Z-Image's pipeline: its transformer, its scheduler,
    // its VAE. Another pipeline's entry must not fall through into it, where it
    // would fail deep inside a load, or worse, half succeed.
    if size == Model::QwenImage21 {
        return run_qwen_image(args, root);
    }
    let steps = args.steps.unwrap_or(xwen::zimage::pipeline::DEFAULT_STEPS);
    let encoder_entry = size
        .text_encoder()
        .with_context(|| not_an_image_pipeline(size))?;
    let spec = encoder_entry
        .encoder_spec()
        .context("the pipeline's text encoder entry carries no encoder spec")?;
    // Every input the run can be wrong about is checked before a byte loads:
    // the size rule, the step count, all three bisect switches, and the
    // injected latent, which is a file and therefore the one that can be
    // missing or misshapen. `ZImagePipeline::load` re-reads the switches for
    // its library callers, but by then the 7.6 GB encoder is already resident,
    // and a typo in a bisect run should cost nothing.
    xwen::zimage::AttnImpl::from_env()?;
    xwen::zimage::LinearImpl::from_env()?;
    xwen::zimage::VaeImpl::from_env()?;
    if args.cap_feats.is_none() {
        xwen::qwen3::AttnImpl::from_env()?;
    }
    ensure!(
        args.controls.init.is_none() || args.latents.is_none(),
        "--init conflicts with --latents; injected edit noise is a library parity instrument"
    );
    let requested_size = match (args.width, args.height) {
        (Some(w), Some(h)) => Some((w, h)),
        (None, None) => None,
        _ => anyhow::bail!("--width and --height must be supplied together"),
    };
    let source = args
        .controls
        .init
        .as_ref()
        .map(|path| xwen::zimage::inputs::prepare_image(&std::fs::read(path)?, requested_size))
        .transpose()?;
    let (width, height) = match &source {
        Some(image) => (image.dim(2)?, image.dim(1)?),
        None => requested_size.unwrap_or((1024, 1024)),
    };
    ZImagePipeline::check_size(width, height)?;
    let peak = xwen::memory::image_peak(
        u32::try_from(width)?,
        u32::try_from(height)?,
        args.controls.control.is_some(),
        args.controls.loras.len(),
    )?;
    xwen::memory::admit("cli image", peak)?;
    let edit = source
        .map(|source| -> Result<_> {
            let mask = args
                .controls
                .mask
                .as_ref()
                .map(|path| {
                    xwen::zimage::inputs::prepare_mask(
                        &std::fs::read(path)?,
                        width,
                        height,
                        args.controls.mask_blur.unwrap_or(0.),
                    )
                })
                .transpose()?;
            let edit = xwen::zimage::pipeline::ImageEdit {
                init_image: source,
                mask,
                strength: args
                    .controls
                    .strength
                    .unwrap_or(if args.controls.mask.is_some() {
                        1.0
                    } else {
                        0.6
                    }),
                posterior_noise: None,
            };
            edit.validate(width, height)?;
            Ok(edit)
        })
        .transpose()?;
    let lora_specs = args
        .controls
        .loras
        .iter()
        .map(|text| -> Result<_> {
            let (name, weight) = match text.rsplit_once(':') {
                Some((name, weight)) => (
                    name,
                    weight
                        .parse::<f64>()
                        .context("LoRA weight must be a number")?,
                ),
                None => (text.as_str(), 1.0),
            };
            Ok(xwen::zimage::lora::LoraSpec {
                name: name.to_owned(),
                weight,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let adapters = xwen::zimage::lora::PreparedLoras::prepare(&lora_specs)?;
    let mut control = args
        .controls
        .control
        .as_ref()
        .map(|path| -> Result<_> {
            let image =
                xwen::zimage::inputs::prepare_image(&std::fs::read(path)?, Some((width, height)))?;
            let (start, end) = match &args.controls.control_window {
                Some(window) => {
                    let (start, end) = window
                        .split_once(':')
                        .context("--control-window must be start:end")?;
                    (start.parse::<f64>()?, end.parse::<f64>()?)
                }
                None => (0., 0.8),
            };
            let control = xwen::zimage::pipeline::ImageControl {
                image,
                scale: args.controls.control_scale.unwrap_or(0.75),
                start,
                end,
            };
            control.validate(width, height)?;
            Ok(control)
        })
        .transpose()?;
    let control_kind = args
        .controls
        .control_type
        .as_deref()
        .unwrap_or("none")
        .parse::<xwen::zimage::preprocess::Kind>()?;
    let control_path = control
        .as_ref()
        .map(|_| xwen::zimage::controlnet::cached_default())
        .transpose()?;
    ensure!(steps >= 1, "--steps must be at least 1");
    let latents = match &args.latents {
        Some(path) => Some(ZImagePipeline::read_latents(path, width, height)?),
        None => None,
    };
    let injected_cap = match &args.cap_feats {
        Some(path) => Some(ZImagePipeline::read_cap_feats(path)?),
        None => None,
    };
    if let Some(dir) = &args.dump {
        std::fs::create_dir_all(dir)
            .with_context(|| format!("creating the dump directory {}", dir.display()))?;
    }

    let root = match root {
        Some(root) => root,
        None => resolve_pipeline_root(size, injected_cap.is_none())?,
    };
    ensure!(
        root.join("model_index.json").is_file(),
        "{} is not a Z-Image snapshot root (no model_index.json in it)",
        root.display()
    );
    let encoder_dir = root.join(
        Path::new(encoder_entry.file())
            .parent()
            .context("the encoder entry's config has no parent directory")?,
    );

    let device = gguf::metal_device()?;
    let _drain = xwen::memory::DeviceDrain(device.clone());
    let total_start = std::time::Instant::now();
    adapters.validate_base(&root)?;
    if let Some(control) = &mut control {
        control.image =
            xwen::zimage::preprocess::Preprocessor::new().run(&control.image, control_kind)?;
    }

    // The text encoder, and the prompt as the pipeline renders it — unless
    // the caption came in as a file, in which case the encoder is not opened
    // at all: that run is a transformer comparison and the prompt has no say.
    let cap_feats = match injected_cap {
        Some(cap) => {
            let (t, dim) = cap.dims2()?;
            eprintln!(
                "xwen: caption features from {} ({t} tokens x {dim}, {:?}); the prompt is ignored",
                args.cap_feats.as_deref().unwrap_or(Path::new("")).display(),
                cap.dtype()
            );
            cap
        }
        None => {
            let load_start = std::time::Instant::now();
            let source = CheckpointSource::open(&encoder_dir, &device, Some(encoder_entry))?;
            let set = source
                .safetensors()
                .with_context(|| {
                    format!(
                        "{} did not open as a safetensors set",
                        encoder_dir.display()
                    )
                })?
                .clone();
            let (_text, ids, dropped) =
                encoder_prompt_ids(encoder_entry, set.tokenizer_path(), args.prompt)?;
            let mut encoder = xwen::model::XwenModel::load_encoder(source, spec.max_tokens)?;
            eprintln!(
                "xwen: text encoder loaded in {:.1}s",
                load_start.elapsed().as_secs_f64()
            );
            let encode_start = std::time::Instant::now();
            let (cap_feats, n_tokens) = encoder.encode_spec(&ids, &spec)?;
            // The rows of a fixed system turn the pipeline encodes and does not
            // condition on; none on a pipeline that renders no such turn.
            let n_tokens = n_tokens - dropped;
            let cap_feats = cap_feats.narrow(0, dropped, n_tokens)?.contiguous()?;
            eprintln!(
                "xwen: {n_tokens} prompt tokens encoded in {:.0}ms",
                encode_start.elapsed().as_secs_f64() * 1000.0
            );
            cap_feats
        }
    };

    let load_start = std::time::Instant::now();
    let pipeline = ZImagePipeline::load_with_loras_and_control(
        &root,
        &device,
        &adapters,
        control_path.as_deref(),
    )?;
    xwen::memory::log_event("cli Z-Image-Turbo loaded", Some(&device));
    eprintln!(
        "xwen: transformer and VAE loaded in {:.1}s",
        load_start.elapsed().as_secs_f64()
    );

    // Drawn even when a latent was injected, `ImageOptions` wanting a value,
    // but then it decides nothing and is reported as deciding nothing: a run
    // that printed a seed it did not use would be a reference comparison
    // nobody could reproduce from its own log line.
    let seed = args.seed.unwrap_or_else(rand::random::<u64>);
    let noise_source = match &args.latents {
        Some(path) => format!("latents from {}", path.display()),
        None => format!("seed {seed}"),
    };
    eprintln!("xwen: {noise_source}");

    let opts = ImageOptions {
        width,
        height,
        steps,
        seed,
        latents,
    };
    let rendered = match (&edit, &control) {
        (edit, Some(control)) => {
            pipeline.generate_controlled(&cap_feats, &opts, edit.as_ref(), control)?
        }
        (Some(edit), None) => pipeline.generate_edited(&cap_feats, &opts, edit)?,
        (None, None) => pipeline.generate(&cap_feats, &opts)?,
    };
    xwen::memory::log_event(
        &format!("cli image finished: {width}x{height}, {steps} steps"),
        Some(&device),
    );
    eprintln!(
        "xwen: schedule starts at step {} of {steps}",
        rendered.start_step
    );
    let timings = &rendered.timings;
    for (i, secs) in timings.steps.iter().enumerate() {
        eprintln!("xwen: step {}/{steps} {:.2}s", i + 1, secs);
    }
    eprintln!("xwen: VAE decode {:.2}s", timings.vae_decode);
    write_png(&rendered.image, &args.out)?;
    if let Some(dir) = &args.dump {
        let cpu = |t: &candle_core::Tensor| t.to_device(&candle_core::Device::Cpu);
        candle_core::safetensors::save(
            &std::collections::HashMap::from([(
                "velocity".to_string(),
                cpu(rendered
                    .velocity0
                    .as_ref()
                    .context("no velocity: no denoising step ran")?)?,
            )]),
            dir.join("velocity0.safetensors"),
        )?;
        candle_core::safetensors::save(
            &std::collections::HashMap::from([(
                "latents".to_string(),
                cpu(&rendered.final_latents)?,
            )]),
            dir.join("latents-final.safetensors"),
        )?;
        eprintln!(
            "xwen: velocity0 and final latents written under {}",
            dir.display()
        );
    }
    println!(
        "{}x{}, {} steps, {noise_source}, written to {} ({:.1}s total)",
        width,
        height,
        steps,
        args.out.display(),
        total_start.elapsed().as_secs_f64()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use xwen::batch::{BatchStats, FinishReason, ItemResponse, Usage};
    use xwen::chat::ChatDialect;

    /// A run with an injected caption fetches the pipeline's own files and
    /// none of its text encoder's, tokenizer included, on every diffusion entry.
    #[test]
    fn an_injected_caption_needs_none_of_the_encoders_files() {
        let pipelines: Vec<Model> = xwen::hub::MODELS
            .into_iter()
            .filter(|entry| entry.text_encoder().is_some())
            .collect();
        assert!(pipelines.contains(&Model::ZImageTurbo));
        assert!(pipelines.contains(&Model::QwenImage21));
        for size in pipelines {
            let files = pipeline_files(size);
            assert_eq!(files.first(), Some(&"model_index.json"), "{size}");
            for prefix in ["transformer/", "vae/", "scheduler/"] {
                assert!(
                    files.iter().any(|f| f.starts_with(prefix)),
                    "{size}: {prefix}"
                );
            }
            for file in &files {
                assert!(
                    !["text_encoder/", "processor/", "tokenizer/"]
                        .iter()
                        .any(|prefix| file.starts_with(prefix)),
                    "{size}: {file} is the encoder's"
                );
            }
            let encoder = size.text_encoder().unwrap();
            assert_eq!(
                files.len() + encoder.files().len(),
                size.files().len(),
                "{size}"
            );
        }
    }

    #[test]
    fn fetch_model_accepts_registry_names_and_aliases() {
        for name in ["35b-uncensored", "Qwen3.6-35B-A3B-uncensored"] {
            let cli = Cli::try_parse_from(["xwen", "fetch-model", name]).unwrap();
            assert!(matches!(
                cli.cmd,
                Some(Cmd::FetchModel {
                    model: Model::Qwen35BA3BUncensored
                })
            ));
        }
        assert!(Cli::try_parse_from(["xwen", "fetch-model", "unknown"]).is_err());
    }

    #[test]
    fn image_control_flags_require_their_inputs() {
        for flags in [
            vec!["--strength", "0.5"],
            vec!["--mask", "mask.png"],
            vec!["--mask-blur", "2"],
            vec!["--control-scale", "0.75"],
            vec!["--control-window", "0:1"],
        ] {
            let mut args = vec!["xwen", "image", "--prompt", "x"];
            args.extend(flags);
            assert!(Cli::try_parse_from(args).is_err());
        }
        assert!(
            Cli::try_parse_from([
                "xwen",
                "image",
                "--prompt",
                "x",
                "--init",
                "source.png",
                "--strength",
                "0.5",
                "--lora",
                "identity:0.8",
                "--control",
                "map.png",
                "--control-type",
                "canny"
            ])
            .is_ok()
        );
    }

    /// The prefill a batch record reports is the whole prefill phase, which is
    /// the runner's own figure PLUS the shared prefix: the runner opens its
    /// accounting after the prefix is already resident and reports that span
    /// separately. Everything the prompt asked for beyond what was forwarded
    /// came back out of the snapshot.
    ///
    /// Eight items over a 1000-token shared prefix, each with a 500-token tail:
    /// 12,000 prompt tokens, the prefix prefilled once and read back seven
    /// times. The caller sets `stats.prefill_tokens` to whatever forwarded work
    /// it wants to describe.
    fn scored_response() -> BatchResponse {
        let item = |id: &str| ItemResponse {
            id: id.to_string(),
            content: String::new(),
            text: String::new(),
            json: None,
            finish_reason: FinishReason::Stop,
            usage: Usage {
                prompt_tokens: 1_500,
                cached_prefix_tokens: 1_000,
                completion_tokens: 150,
            },
            error: None,
        };
        BatchResponse {
            model: "Qwen3.6-35B-A3B".to_string(),
            stats: BatchStats {
                shared_prefix_tokens: 1_000,
                snapshot_ms: 4_000.0,
                items: 8,
                prefill_tokens: 4_000,
                prefill_ms: 16_000.0,
                decode_tokens: 1_200,
                decode_ms: 10_000.0,
                load_ms: 3_000.0,
                total_ms: 40_000.0,
            },
            items: (0..8).map(|n| item(&format!("item-{n}"))).collect(),
        }
    }

    #[test]
    fn a_batch_record_counts_the_shared_prefix_as_prefill_exactly_once() {
        // The unscored case: forwarded work is the tails and the prefix, and
        // nothing else, so it comes to exactly what the prompt asked for.
        let response = scored_response();
        let run = batch_run_record(&response, "Qwen3.6-35B-A3B");
        assert_eq!(run.surface, "batch");
        assert_eq!(run.items, Some(8));
        assert_eq!(run.prompt_tokens, 12_000);
        assert_eq!(
            run.prefill_tokens, 5_000,
            "the shared prefix once, plus every item's own tail"
        );
        assert_eq!(
            run.cached_tokens, 7_000,
            "the shared prefix read back once per item past the first"
        );
        assert_eq!(
            run.prompt_tokens,
            run.cached_tokens + run.prefill_tokens,
            "a batch that ran to completion read its whole prompt"
        );
        assert_eq!(
            run.prefill_secs, 20.0,
            "the shared prefill's seconds ride with its tokens"
        );
        assert_eq!(run.decode_tokens, 1_200);
        assert_eq!(run.decode_secs, 10.0);
    }

    /// A SCORED batch forwards more than its prompt: every teacher-forced trial
    /// runs through the model against no prompt token. The cache figure is
    /// summed from the items rather than taken as the difference, which would
    /// saturate to zero and hide a real cache hit. Same arithmetic the engine
    /// records for the same run.
    #[test]
    fn a_scored_batch_records_more_prefill_than_prompt() {
        let mut response = scored_response();
        // Engine work: the tails plus every teacher-forced trial, the shared
        // prefix excluded as the runner reports it.
        response.stats.prefill_tokens = 39_000;
        let run = batch_run_record(&response, "Qwen3.6-35B-A3B");
        assert_eq!(run.prompt_tokens, 12_000);
        assert_eq!(run.cached_tokens, 7_000, "the cache hit is unchanged");
        assert_eq!(run.prefill_tokens, 40_000, "39,000 plus the shared prefix");
        assert!(
            run.prefill_tokens > run.prompt_tokens,
            "scored work exceeds the prompt"
        );
    }

    /// Every item failing is a failed run. A batch that lost some of its items
    /// still did the rest, and its counts are real.
    #[test]
    fn a_batch_is_a_failure_only_when_every_item_failed() {
        let fail = |response: &mut BatchResponse, count: usize| {
            for item in response.items.iter_mut().take(count) {
                item.error = Some("no".to_string());
            }
        };
        let mut none_failed = scored_response();
        fail(&mut none_failed, 0);
        assert!(batch_run_record(&none_failed, "m").ok);

        let mut some_failed = scored_response();
        fail(&mut some_failed, 7);
        assert!(
            batch_run_record(&some_failed, "m").ok,
            "seven of eight failing still ran one"
        );

        let mut all_failed = scored_response();
        fail(&mut all_failed, 8);
        assert!(!batch_run_record(&all_failed, "m").ok);
    }

    /// The record is labelled with the checkpoint the run is against, which for
    /// a custom GGUF is not the name the response is labelled with: the
    /// response answers AS the official checkpoint whose graph ran.
    #[test]
    fn a_batch_record_takes_the_metrics_label_not_the_response_label() {
        let response = BatchResponse {
            model: "Qwen3.6-27B".to_string(),
            stats: BatchStats::default(),
            items: Vec::new(),
        };
        let run = batch_run_record(&response, "laguna-s-2.1-Q4_K_M");
        assert_eq!(run.model, "laguna-s-2.1-Q4_K_M");
        assert_eq!(
            response.model, "Qwen3.6-27B",
            "the wire document is untouched"
        );
    }

    /// Serve resolves its model again after the sidecar prefetch only when it
    /// was started on a registry name. A path is the file it names, whichever
    /// side gave it.
    #[test]
    fn only_a_model_named_by_registry_name_is_resolved_again() {
        let name = ModelRef::Registry(Model::Qwen3827B);
        let path = ModelRef::Path(PathBuf::from("/"));
        assert_eq!(serve_named_model(Some(&name), None), Some(Model::Qwen3827B));
        // The flag decides over whatever the config says.
        assert_eq!(
            serve_named_model(Some(&name), Some(Path::new("/"))),
            Some(Model::Qwen3827B)
        );
        assert_eq!(serve_named_model(Some(&path), Some(Path::new("27b"))), None);
        // The flag silent: the config's name, the config's path, or neither.
        assert_eq!(
            serve_named_model(None, Some(Path::new("27b"))),
            Some(Model::Qwen27B)
        );
        assert_eq!(serve_named_model(None, Some(Path::new("/"))), None);
        assert_eq!(
            serve_named_model(None, Some(Path::new("/no/such.gguf"))),
            None
        );
        assert_eq!(
            serve_named_model(None, None),
            Some(Model::default_servable())
        );
    }

    /// `--model 27b` over a config that also says `model = "27b"` is not an
    /// override, and the merge must not be handed two spellings of one
    /// checkpoint to call different. A config naming something else IS
    /// overridden and stays as written for the warning to quote.
    #[test]
    fn a_flag_and_a_config_naming_one_checkpoint_resolve_to_one_path() {
        let resolve = |size: Model| Ok(PathBuf::from(format!("/hub/{size}.gguf")));
        let flag = ModelRef::Registry(Model::Qwen27B);

        for spelling in ["27b", "Qwen3.6-27B"] {
            let (cli, file) =
                serve_model_sides(Some(&flag), Some(Path::new(spelling)), resolve).unwrap();
            assert_eq!(cli, Some(PathBuf::from("/hub/27b.gguf")));
            assert_eq!(file, cli, "{spelling} names the same checkpoint");
        }
        let (cli, file) = serve_model_sides(Some(&flag), Some(Path::new("35b")), resolve).unwrap();
        assert_eq!(cli, Some(PathBuf::from("/hub/27b.gguf")));
        assert_eq!(file, Some(PathBuf::from("35b")));

        // The flag silent: the config decides, by name or by path, and a value
        // that is neither is an error naming the key.
        let (cli, file) = serve_model_sides(None, Some(Path::new("35b")), resolve).unwrap();
        assert_eq!((cli, file), (None, Some(PathBuf::from("/hub/35b.gguf"))));
        let (cli, file) = serve_model_sides(None, Some(Path::new("/")), resolve).unwrap();
        assert_eq!((cli, file), (None, Some(PathBuf::from("/"))));
        let err = serve_model_sides(None, Some(Path::new("/no/such.gguf")), resolve)
            .unwrap_err()
            .to_string();
        assert!(err.contains("config model"), "{err}");
        // Overridden, the same unreadable value is only quoted.
        assert!(serve_model_sides(Some(&flag), Some(Path::new("/no/such.gguf")), resolve).is_ok());

        // Nothing named anywhere is the servable default, on the flag's side.
        let (cli, file) = serve_model_sides(None, None, resolve).unwrap();
        assert_eq!(
            cli,
            Some(PathBuf::from(format!(
                "/hub/{}.gguf",
                Model::default_servable()
            )))
        );
        assert_eq!(file, None);
    }

    /// With no `--model` file there is nothing to identify, so a one-shot runs
    /// what it was told to — and what "told to nothing" means differs per
    /// command, which is the whole reason the fallback is a parameter:
    /// `generate` and `chat` get the plain default, `batch` gets the one it can
    /// actually snapshot its way through.
    ///
    /// The file branch is the same rule serve applies and is pinned where that
    /// rule lives (`XwenConfig::identify`); it needs a real GGUF and is not
    /// re-tested here.
    #[test]
    fn without_a_file_a_one_shot_runs_what_it_was_told_to() {
        let resolved =
            |selected, default| one_shot_checkpoint(None, selected, "--model", default).unwrap();
        assert_eq!(resolved(None, Model::default()).model, Model::default());
        assert_eq!(
            resolved(None, Model::default_servable()).model,
            Model::default_servable()
        );
        // An explicit selection wins over either fallback.
        for default in [Model::default(), Model::default_servable()] {
            assert_eq!(
                resolved(Some(Model::Qwen27B), default).model,
                Model::Qwen27B
            );
        }
        // With no file to read, the label is the checkpoint the run is against.
        assert_eq!(
            resolved(Some(Model::Qwen27B), Model::default()).label,
            Model::Qwen27B.full_name()
        );
    }

    /// A GGUF that identifies as none of the official checkpoints RUNS as one
    /// of them, but the history must not file it under that name: it answers
    /// under its own file name, the same string `serve` reports for the same
    /// file. The identity rule itself needs a real GGUF and is pinned where it
    /// lives; this covers only the naming.
    #[test]
    fn a_file_that_names_no_checkpoint_is_recorded_under_its_own_name() {
        // Through the extraction the command itself uses, from the path the
        // operator typed — handing in the finished string would have tested
        // that a struct stores what it is given.
        let assumed = |path: &str| {
            Checkpoint::assumed(
                Model::Qwen27B,
                &xwen::checkpoint::label_for(Path::new(path)),
            )
        };
        let laguna = assumed("/models/laguna-s-2.1-Q4_K_M.gguf");
        assert_eq!(laguna.model, Model::Qwen27B);
        assert_eq!(laguna.label, "laguna-s-2.1-Q4_K_M");
        // A safetensors checkpoint answers under its directory's name.
        assert_eq!(assumed("/models/my-qwen3-4b").label, "my-qwen3-4b");
        // And a split set answers under the shard the operator named, which is
        // what `serve::model_id` reports for the same path — the reason both
        // resolve through one function.
        assert_eq!(
            assumed("/m/Qwen3.8-Flash-Next-UD-Q4_K_XL-00002-of-00004.gguf").label,
            "Qwen3.8-Flash-Next-UD-Q4_K_XL-00002-of-00004"
        );
        assert_eq!(
            Checkpoint::official(Model::Qwen27B).label,
            Model::Qwen27B.full_name()
        );
    }

    /// `xwen serve` and `xwen batch` refuse a checkpoint this build cannot run
    /// BEFORE anything is downloaded, and say which one and why.
    ///
    /// The gate is a function rather than an inline `ensure!` precisely so this
    /// can be asserted without a server, a network or 8 GB — but it is the same
    /// function both startup paths call, sitting ahead of `resolve_model` in
    /// each.
    #[test]
    fn the_cache_moving_surfaces_refuse_a_checkpoint_they_cannot_run() {
        // The two Qwen3-4B language models are runnable now, so the gate has
        // nothing to say about them. Asserted rather than dropped: a gate that
        // silently kept refusing a checkpoint whose stack had landed would look
        // exactly like a checkpoint that had not landed.
        for model in [Model::Qwen34B, Model::Qwen34BInstruct2507] {
            assert!(ensure_servable(model).is_ok(), "{model:?}");
        }
        // Two entries are still refused, and neither reason lifts when a build
        // lands: the operator's next move is a different command, not a
        // different version. Which command is the part worth asserting —
        // sending someone from the pipeline to `encode-text` would still pass
        // a test for "was refused".
        let err = ensure_servable(Model::ZImageTurboEncoder)
            .unwrap_err()
            .to_string();
        assert!(err.contains(Model::ZImageTurboEncoder.full_name()), "{err}");
        assert!(err.contains("encode-only"), "{err}");
        assert!(err.contains("zero-filled"), "{err}");
        assert!(err.contains("encode-text"), "{err}");

        let err = ensure_servable(Model::ZImageTurbo).unwrap_err().to_string();
        assert!(err.contains(Model::ZImageTurbo.full_name()), "{err}");
        assert!(err.contains("text-to-image"), "{err}");
        assert!(err.contains("xwen image"), "{err}");
        assert!(!err.contains("encode-text"), "{err}");

        for model in xwen::hub::MODELS {
            assert_eq!(
                ensure_servable(model).is_ok(),
                model.servable(),
                "{model:?}"
            );
        }
    }

    /// A checkpoint whose graph has no speculative verify seam refuses a drafter
    /// it was ASKED for, and quietly decodes plain when it was not.
    ///
    /// The refusal has to happen at the flag, not at load: a custom sidecar
    /// would otherwise be fetched, opened and classified before
    /// `attach_drafter` rejected it, and the error would name a mismatch rather
    /// than the fact that this target cannot be drafted for at all.
    #[test]
    fn a_checkpoint_with_no_verify_seam_refuses_a_drafter_it_was_asked_for() {
        let official = std::path::Path::new("official");
        let custom = std::path::Path::new("/somebody/sidecar.gguf");

        // Asked by name, either spelling: an error naming the target.
        for path in [official, custom] {
            let err = resolve_draft(path, Model::Qwen38FlashNext, true)
                .unwrap_err()
                .to_string();
            assert!(err.contains("no drafter kind is supported"), "{err}");
            assert!(err.contains("Qwen3.8-Flash-Next"), "{err}");
        }

        // Not asked (the opt-out default): no drafter, no error — the caller
        // prints the "decoding without speculation" line.
        assert!(
            resolve_draft(official, Model::Qwen38FlashNext, false)
                .unwrap()
                .is_none()
        );

        // The drafting checkpoints are untouched by the same call: a custom
        // path is handed straight back, and `official` resolves to the sidecar.
        assert_eq!(
            resolve_draft(custom, Model::Qwen27B, true).unwrap(),
            Some(custom.to_path_buf())
        );
        assert!(Model::Qwen27B.supports_drafting());
    }

    /// A sidecar fetch that fails costs an unasked run its drafts and a run
    /// that named the drafter the run; a fetch that worked, or found that the
    /// checkpoint ships none, is passed through either way.
    /// The official drafter is asked for by name wherever the name is written:
    /// the flag, `path = "official"` and `enabled = true` in the config file
    /// all make a sidecar that cannot be fetched fail the start. Saying nothing,
    /// and naming a file of one's own, do not.
    #[test]
    fn the_config_file_names_the_official_drafter_as_the_flag_does() {
        let asked = |toml: &str, flag: Option<&str>| {
            let file: ServeToml = toml::from_str(toml).unwrap();
            let cli = CliOverrides {
                model: Some(PathBuf::from("/models/served.gguf")),
                draft: flag.map(PathBuf::from),
                ..CliOverrides::default()
            };
            let (settings, _) = xwen::serve::config::resolve(&file, None, &cli).unwrap();
            official_drafter_asked_by_name(&settings.draft)
        };
        assert!(asked("", Some("official")));
        assert!(asked("[draft]\npath = \"official\"\n", None));
        assert!(asked("[draft]\nenabled = true\n", None));
        assert!(!asked("", None));
        assert!(!asked("[draft]\npath = \"/drafters/mine.gguf\"\n", None));
        assert!(!asked("[draft]\nenabled = false\n", None));
    }

    /// A cached sidecar that cannot be attached is the fetch rule one step
    /// later: fatal for a run that asked for a drafter, a line and a plain run
    /// for one that asked for nothing.
    #[test]
    fn a_failed_drafter_attach_fails_only_a_run_that_asked() {
        let failed = || {
            Err(anyhow::anyhow!(
                "the sidecar's geometry is not the target's"
            ))
        };
        assert!(unasked_drafter_or_plain(Model::Qwen27B, true, failed()).is_err());
        assert!(!unasked_drafter_or_plain(Model::Qwen27B, false, failed()).unwrap());
        for explicit in [true, false] {
            assert!(unasked_drafter_or_plain(Model::Qwen27B, explicit, Ok(())).unwrap());
        }
    }

    #[test]
    fn a_failed_sidecar_fetch_fails_only_a_request_by_name() {
        let model = Model::Qwen3827B;
        let offline = || -> Result<Option<PathBuf>> { bail!("the hub is unreachable") };
        assert_eq!(drafter_or_plain(model, false, offline()).unwrap(), None);
        let refused = drafter_or_plain(model, true, offline()).unwrap_err();
        assert_eq!(refused.to_string(), "the hub is unreachable");
        let path = PathBuf::from("/hub/mtp.gguf");
        for explicit in [false, true] {
            assert_eq!(
                drafter_or_plain(model, explicit, Ok(Some(path.clone()))).unwrap(),
                Some(path.clone())
            );
            assert_eq!(drafter_or_plain(model, explicit, Ok(None)).unwrap(), None);
        }
    }

    /// What a zero-flag `generate`/`chat` run does per checkpoint, and what an
    /// explicit `--draft` does to that.
    ///
    /// The 35B-A3B is the interesting row: it ships a sidecar, `--draft
    /// official` still attaches it, and a run that asks for nothing decodes
    /// plain with a line — since 2026-09-06, when its drafted arm read below
    /// plain at every length.
    #[test]
    fn a_zero_flag_run_follows_the_checkpoints_own_drafting_default() {
        assert!(draft_defaults_off(Model::Qwen35BA3B, false));
        assert!(!draft_defaults_off(Model::Qwen27B, false));
        assert!(!draft_defaults_off(Model::Qwen3827B, false));
        // No sidecar at all: this is not the case that gets the line, because
        // the caller has a truer thing to say about a graph with no verify seam.
        assert!(!draft_defaults_off(Model::Qwen38FlashNext, false));

        // Asking by name is honored on every checkpoint, whatever its default.
        for model in [
            Model::Qwen27B,
            Model::Qwen35BA3B,
            Model::Qwen3827B,
            Model::Qwen38FlashNext,
        ] {
            assert!(!draft_defaults_off(model, true), "{model:?}");
        }

        // The line names the checkpoint and the flag that turns it back on, so
        // an operator who wanted the old behaviour can get it from the line
        // alone.
        let line = Model::Qwen35BA3B.draft_default_off_message("pass --draft official");
        assert!(line.contains("Qwen3.6-35B-A3B"), "{line}");
        assert!(line.contains("--draft official"), "{line}");
    }

    // Unset sampling flags resolve to the recommended set for the run's
    // thinking mode — 1.0/20/0.95 thinking, 0.7/20/0.80 with --no-think — and
    // a flag that was passed wins in either mode.
    #[test]
    fn sampling_flags_resolve_against_the_modes_recommendation() {
        let unset = SamplingArgs {
            temp: None,
            top_k: None,
            top_p: None,
            presence_penalty: None,
            seed: 42,
        };
        let thinking = unset.options(Model::Qwen27B, true);
        assert_eq!(
            (thinking.temperature, thinking.top_k, thinking.top_p),
            (1.0, 20, 0.95)
        );
        let instruct = unset.options(Model::Qwen27B, false);
        assert_eq!(
            (instruct.temperature, instruct.top_k, instruct.top_p),
            (0.7, 20, 0.80)
        );

        let pinned = SamplingArgs {
            temp: Some(0.5),
            top_k: None,
            top_p: Some(0.9),
            presence_penalty: None,
            seed: 7,
        };
        let resolved = pinned.options(Model::Qwen27B, false);
        assert_eq!(resolved.temperature, 0.5);
        assert_eq!(resolved.top_k, 20, "an unset flag keeps the mode default");
        assert_eq!(resolved.top_p, 0.9);
        assert_eq!(resolved.seed, 7);
    }

    // The presence penalty is the one card value keyed to the CHECKPOINT as
    // well as the mode, so the same unset flags resolve differently per model.
    #[test]
    fn the_presence_penalty_default_follows_the_checkpoint_and_the_mode() {
        let unset = SamplingArgs {
            temp: None,
            top_k: None,
            top_p: None,
            presence_penalty: None,
            seed: 42,
        };
        for size in [Model::Qwen27B, Model::Qwen3827B, Model::Qwen38FlashNext] {
            assert_eq!(
                unset.options(size, true).presence_penalty,
                0.0,
                "{size:?} asks for no penalty while thinking"
            );
            assert_eq!(unset.options(size, false).presence_penalty, 1.5, "{size:?}");
        }
        // The 35B-A3B card is the one that asks for a penalty in both modes.
        assert_eq!(unset.options(Model::Qwen35BA3B, true).presence_penalty, 1.5);

        // An explicit flag wins over the card, a zero included.
        let off = SamplingArgs {
            temp: None,
            top_k: None,
            top_p: None,
            presence_penalty: Some(0.0),
            seed: 42,
        };
        assert_eq!(off.options(Model::Qwen35BA3B, true).presence_penalty, 0.0);
    }

    // --reasoning-effort is a 3.8 template parameter: supplied on a 3.6
    // checkpoint it is a startup error naming the checkpoint, on the 3.8 it
    // lands in the options, and unset it is the template default everywhere.
    #[test]
    fn reasoning_effort_is_refused_on_a_36_checkpoint() {
        let supplied = ThinkArgs {
            no_think: false,
            reasoning_effort: Some(EffortArg::Low),
        };
        for size in [Model::Qwen27B, Model::Qwen35BA3B] {
            let error = supplied.chat_options(size).unwrap_err().to_string();
            assert!(error.contains(size.full_name()), "{error}");
            assert!(error.contains("Qwen 3.8 template feature"), "{error}");
        }
        let opts = supplied.chat_options(Model::Qwen3827B).unwrap();
        assert_eq!(opts.dialect, ChatDialect::Qwen38);
        assert_eq!(opts.reasoning_effort, ReasoningEffort::Low);
        assert!(opts.enable_thinking);

        let unset = ThinkArgs {
            no_think: true,
            reasoning_effort: None,
        };
        let opts = unset
            .chat_options(Model::Qwen27B)
            .expect("the default level renders nothing on 3.6, so nothing to refuse");
        assert!(!opts.enable_thinking);
        assert_eq!(opts.reasoning_effort, ReasoningEffort::Xhigh);
    }

    // Each template takes its own levels and raises on the other's: `high` is
    // Qwen4's and `medium` is 3.8's. Qwen4 also raises on a level together with
    // thinking off, which it renders as the effort `off`; 3.8 drops the level.
    #[test]
    fn reasoning_effort_is_checked_against_the_templates_own_levels() {
        let args = |effort, no_think| ThinkArgs {
            no_think,
            reasoning_effort: Some(effort),
        };
        let qwen4 = |args: ThinkArgs| args.chat_options_for(ChatDialect::Qwen4, "Qwen4-35B-A3B");
        let qwen38 = |args: ThinkArgs| args.chat_options_for(ChatDialect::Qwen38, "Qwen3.8-27B");

        for effort in [EffortArg::Low, EffortArg::High, EffortArg::Xhigh] {
            let opts = qwen4(args(effort, false)).unwrap();
            assert_eq!(opts.reasoning_effort, ReasoningEffort::from(effort));
        }
        let error = format!("{:#}", qwen4(args(EffortArg::Medium, false)).unwrap_err());
        assert!(error.contains("Qwen4-35B-A3B"), "{error}");
        assert!(
            error.contains("\"high\""),
            "names the levels it takes: {error}"
        );

        let error = format!("{:#}", qwen38(args(EffortArg::High, false)).unwrap_err());
        assert!(error.contains("\"medium\""), "{error}");

        let error = format!("{:#}", qwen4(args(EffortArg::Low, true)).unwrap_err());
        assert!(error.contains("--no-think"), "{error}");
        assert!(error.contains("conflicting"), "{error}");
        qwen38(args(EffortArg::Low, true)).expect("3.8 renders no preamble with thinking off");

        let unset = ThinkArgs {
            no_think: false,
            reasoning_effort: None,
        };
        let opts = unset
            .chat_options_for(ChatDialect::Qwen4, "Qwen4-35B-A3B")
            .unwrap();
        assert_eq!(opts.reasoning_effort, ReasoningEffort::High);
        assert!(opts.preserve_thinking);
    }

    // The think budgets govern the <think> block that --no-think closes before
    // the reply begins, so arming either alongside it is a startup error;
    // either side alone is fine.
    #[test]
    fn think_budgets_are_refused_with_no_think() {
        let no_think = ThinkArgs {
            no_think: true,
            reasoning_effort: None,
        };
        let error = no_think
            .check_think_budgets(128, 0)
            .unwrap_err()
            .to_string();
        assert!(error.contains("--min-think"), "{error}");
        let error = no_think
            .check_think_budgets(0, 4096)
            .unwrap_err()
            .to_string();
        assert!(error.contains("--max-think"), "{error}");
        no_think
            .check_think_budgets(0, 0)
            .expect("no armed budget, nothing to refuse");

        let thinking = ThinkArgs {
            no_think: false,
            reasoning_effort: None,
        };
        thinking
            .check_think_budgets(128, 4096)
            .expect("with thinking on the budgets govern a real block");
    }
}
