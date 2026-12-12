//! Resolution of the official checkpoints via the standard Hugging Face hub
//! cache (`~/.cache/huggingface/hub` layout: content-addressed `blobs/`,
//! `snapshots/<commit>/<file>` symlinks into them, `refs/main` naming the
//! current commit).
//!
//! Two tiers, deliberately separate: the `cached_*`/`official_*` lookups are
//! offline (never touch the network — safe anywhere, including tests), and
//! the `ensure_*` calls are idempotent downloads via hf-hub's cache-first
//! `get`: the cached path comes back without a request, only a missing file
//! is downloaded. `xwen fetch` prefetches; every default-model code path
//! ensures lazily.
//!
//! hf-hub reads `refs/main` verbatim (no trim), so anything else that writes
//! the cache must store the bare commit hash — `hf download` and hf-hub both
//! do.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use hf_hub::Cache;
use hf_hub::api::sync::ApiBuilder;

use crate::config::Arch;
use crate::drafter::DrafterKind;

/// Which registered checkpoint to run. Hub coordinates retain upstream names;
/// API names and CLI aliases are defined by the registry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Model {
    /// Qwen3.6-27B, dense (`qwen35`).
    Qwen27B,
    /// Qwen3.6-35B-A3B, MoE (`qwen35moe`) — the bring-up model, and the
    /// checkpoint [`Model::default_servable`] names as its fallback for a plain
    /// default a cache-moving surface cannot run. Nothing takes that branch
    /// today.
    Qwen35BA3B,
    /// HauhauCS aggressive Qwen3.5 fine-tune, served under the 35B uncensored alias.
    Qwen35BA3BUncensored,
    /// Qwen3.8-27B, dense (`qwen35`). The 3.8 release's config is byte-identical
    /// to [`Model::Qwen27B`]'s, so the two run the same graph at the same
    /// geometry and differ only in weights, repo — and drafter KIND: 3.8 ships an
    /// MTP head where the 3.6 checkpoints ship DFlash sidecars.
    Qwen3827B,
    /// Qwen3.8-Flash-Next (`qwen4exp`) — 512 routed experts, hyper-connection
    /// residuals, QSA attention and a PLE n-gram table. The first checkpoint
    /// here whose GGUF is a gguf-split SET rather than one file, the first
    /// that is not a ggml-org conversion (Qwen published no GGUF; Unsloth's
    /// UD-Q4_K_XL is the de-facto default), and the first that ships no drafter
    /// sidecar at all.
    ///
    /// The default checkpoint, on every surface: it is the best model here and a
    /// zero-flag run of any mode runs it. `xwen serve` and `xwen batch` joined
    /// the rest in P4 (2026-08-30), when the cache images learned to carry the
    /// QSA indexer rows and the PLE state. What it still does NOT do is download
    /// itself inside a request ([`Model::auto_fetch`]) or draft
    /// ([`Model::supports_drafting`]).
    #[default]
    Qwen38FlashNext,
    /// Qwen3-4B, dense (`qwen3`) — the base release, hybrid thinking. The first
    /// checkpoint here whose weights are Hugging Face BF16 safetensors rather
    /// than a GGUF, and the first on a second vocabulary (151936 against the
    /// 3.6 family's 248320).
    ///
    /// Not listed and not fetchable on its own yet ([`Model::servable`],
    /// [`Model::auto_fetch`]): the `qwen3` layer stack is not implemented, so
    /// nothing can run it. `generate`/`chat` flip both in the stack arc, serve
    /// after that.
    Qwen34B,
    /// Qwen3-4B-Instruct-2507, dense (`qwen3`). The same graph and geometry as
    /// [`Model::Qwen34B`]; its `config.json` differs in exactly two values,
    /// `rope_theta` 5e6 (against 1e6) and `max_position_embeddings` 262144
    /// (against 40960), and its chat template has no thinking mode at all.
    Qwen34BInstruct2507,
    /// The Z-Image-Turbo text encoder — `Tongyi-MAI/Z-Image-Turbo`'s
    /// `text_encoder/` directory, which is Qwen3-4B's config and (for layers
    /// 0-34) its weights, shipped inside a diffusion pipeline.
    ///
    /// ENCODE-ONLY, and the one entry here that is not a language model anyone
    /// should generate from: its third shard is corrupt. Two planes of layer 35
    /// — `mlp.up_proj` and `mlp.down_proj` — arrive as long runs of exact zeros
    /// that the base model's identical shard does not have. Harmless for what
    /// this entry is for, because the pipeline reads the hidden state after
    /// layer 34 ([`EncoderSpec::layer`]) and never evaluates layer 35's MLP;
    /// fatal for generation, which runs the whole stack. The loader knows the
    /// two planes by name ([`Model::safetensors_allowed_zero_runs`]) and
    /// refuses any OTHER zero-filled plane in any set.
    ZImageTurboEncoder,
    /// Z-Image-Turbo, the whole text-to-image pipeline: `Tongyi-MAI/Z-Image-Turbo`
    /// at its snapshot ROOT — the 6B single-stream diffusion transformer
    /// (`transformer/`, fp32 on disk), the Flux VAE (`vae/`), the flow-match
    /// scheduler config, and the same `text_encoder/` and `tokenizer/` the
    /// encoder entry names, listed again here so that fetching this entry
    /// fetches everything an image needs.
    ///
    /// The first checkpoint here that is not a language model at all: it runs
    /// on `xwen image` and nowhere else. Its conditioning encoder IS
    /// [`Model::ZImageTurboEncoder`] ([`Model::text_encoder`]), opened through
    /// the same loader with the same zero-run allowlist; the transformer and
    /// the VAE are opened by [`crate::zimage`] directly, which is why this
    /// entry's [`Format`] is neither a GGUF nor a Qwen3 safetensors set.
    ZImageTurbo,
    /// The Qwen-Image 2.1 text encoder — `Qwen/Qwen-Image-2.1`'s
    /// `text_encoder/` directory, a whole Qwen3-VL-8B (`qwen3_vl`) of which
    /// this entry runs the language model alone: the dense `qwen3` graph at
    /// hidden 4096, under the tensor prefix `model.language_model.`, with a
    /// vision tower beside it that text-to-image conditioning never evaluates.
    ///
    /// ENCODE-ONLY, for a different reason than [`Model::ZImageTurboEncoder`]:
    /// the weights are intact, but the checkpoint's LM head is untied and this
    /// stack holds one vocabulary plane for both ends, so generating from it
    /// would read the embedding where the head belongs. The pipeline conditions
    /// on the residual after ALL 36 layers and BEFORE the final norm
    /// ([`EncoderSpec::final_norm`]), which no head is involved in.
    QwenImage21Encoder,
    /// Qwen-Image 2.1, the whole image pipeline: `Qwen/Qwen-Image-2.1` at its
    /// snapshot ROOT — the 7B single-stream diffusion transformer
    /// (`transformer/`), its VAE (`vae/`), the flow-match scheduler config, and
    /// the `text_encoder/` and `processor/` files the encoder entry names,
    /// listed again so that fetching this entry fetches everything an image
    /// needs. Its conditioning encoder is [`Model::QwenImage21Encoder`].
    ///
    /// Released under the Qwen Research License (non-commercial), which binds
    /// the weights and not the images made with them.
    QwenImage21,
    /// Flint (`flint`), Recursive's 40B-A2.5B coding-agent MoE, as ggml-org's
    /// Q4_K_M conversion. Trained from scratch: no Qwen weights, its own
    /// 150144-token vocabulary ([`VocabFamily::Flint`]) and a GLM-style chat
    /// format ([`crate::chat::ChatDialect::Flint`]). Every layer is softmax
    /// attention, 35 of them sliding at window 513, so a conversation's state
    /// is its 14 full layers' KV rows plus 35 fixed-size rings. Ships no drafter.
    Flint,
    /// Qwen4-35B-A3B (`qwen4exp`), as ggml-org's Q8_0 conversion: the
    /// Flash-Next graph at the 35B-A3B's size. 40 layers at hidden 2048, 256
    /// routed experts of 512 with eight used, four hyper-connection streams at
    /// rank 256, QSA attention on every fourth layer and a 128-wide PLE n-gram
    /// table on layer 1. A gguf-split set of three, whose first shard holds
    /// the metadata alone.
    ///
    /// The first file here that stores MERGED projections
    /// (`attn_qkv_gate`, `ssm_beta_alpha`, `hc_*_down_inject`), which
    /// [`crate::gguf`] presents as the halves every loader already asks for.
    /// Not fetched inside a request and not drafted for
    /// ([`Model::auto_fetch`], [`Model::supports_drafting`]).
    Qwen4_35BA3B,
}

/// Which tokenizer vocabulary a checkpoint speaks — see
/// [`Model::vocab_family`]. Two families ship here, and nothing about one
/// transfers to the other: not the ids, not the width, not the specials.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VocabFamily {
    /// Qwen 3.6/3.8 — 248320 ids padded, real tokens to 248076.
    Qwen36,
    /// Qwen3 — 151936 ids padded, real tokens to 151668.
    ///
    /// One `tokenizer.json`, shared by all three `qwen3` releases: the file is
    /// sha256-identical in `Qwen/Qwen3-4B`, `Qwen/Qwen3-4B-Instruct-2507` and
    /// `Tongyi-MAI/Z-Image-Turbo` — and in `Qwen/Qwen-Image-2.1`'s `processor/`,
    /// whose Qwen3-VL encoder adds no vocabulary: the vision specials are among
    /// this file's added tokens already. `serve::vocab::Vocabularies` relies on it —
    /// asked for this family it answers with whichever release happens to be
    /// cached — and would encode one release's conversation with another's ids
    /// if it stopped being true, silently.
    /// `serve::vocab::tests::every_qwen3_release_ships_the_same_tokenizer`
    /// compares the bytes rather than leaving that believed.
    Qwen3,
    /// Flint — 150144 ids, every one of them a real token (150000 byte-level
    /// BPE entries plus 144 added ones, 150019 onward reserved). Its own
    /// vocabulary, its own pre-tokenizer and GLM-style role markers in place
    /// of ChatML; nothing is shared with either Qwen family. The tokenizer is
    /// compiled into the binary (reference/flint/tokenizer.json), because the
    /// checkpoint ships as a GGUF and a GGUF carries no `tokenizer.json`.
    Flint,
    /// Qwen4 — 248320 ids padded, real tokens to 248076. The Qwen 3.6 base
    /// vocabulary, merge table and marker ids, and still a family of its own,
    /// because the same text does not encode to the same ids: this tokenizer
    /// ignores merges for a pre-token that is a whole vocabulary entry and
    /// applies no NFC normalizer, where 3.6 does neither. A prompt encoded with
    /// the other family's tokenizer runs and reads as a slightly different
    /// prompt, with no error. The tokenizer is compiled into the binary
    /// (reference/qwen4/tokenizer.json) for the reason Flint's is.
    Qwen4,
}

impl VocabFamily {
    /// The LOGIT width of every checkpoint in this family — the number of
    /// columns its output layer produces, which is what a constrained-decoding
    /// mask has to be exactly as wide as.
    ///
    /// Not the tokenizer's id count, which is smaller on both families
    /// (248320 against 248076, 151936 against 151669): the tail is padding, and
    /// the mask is indexed by logit. A mask sized to the tokenizer would
    /// silently ban every id past its end, which the sampler refuses.
    ///
    /// A registry constant rather than a value read from a checkpoint, for the
    /// same reason [`CacheGeometry`] is: this is asked before any file is open —
    /// the grammar trie for a family is built once, off the family's own
    /// `tokenizer.json`, and no checkpoint need be resident to answer a
    /// request that names one.
    pub const fn logit_width(self) -> usize {
        match self {
            VocabFamily::Qwen36 => crate::tokenizer::LagunaTokenizer::PADDED_VOCAB,
            // `vocab_size` in every Qwen3-4B `config.json`, and the first
            // dimension of `model.embed_tokens.weight` in every shard set.
            VocabFamily::Qwen3 => 151_936,
            // `vocab_size` in Flint's `config.json` and the row count of its
            // `output.weight`: unpadded, so the mask and the tokenizer agree.
            VocabFamily::Flint => 150_144,
            // `vocab_size` in Qwen4's `config.json`: the 3.6 width, with the
            // same padded tail past the last added token.
            VocabFamily::Qwen4 => 248_320,
        }
    }
}

/// Every checkpoint this build knows, in the order surfaces that enumerate them
/// (`/v1/models`, an unknown-model error's list of valid names) print them.
pub const MODELS: [Model; 13] = [
    Model::Qwen27B,
    Model::Qwen35BA3B,
    Model::Qwen35BA3BUncensored,
    Model::Qwen3827B,
    Model::Qwen38FlashNext,
    Model::Qwen34B,
    Model::Qwen34BInstruct2507,
    Model::ZImageTurboEncoder,
    Model::ZImageTurbo,
    Model::QwenImage21Encoder,
    Model::QwenImage21,
    Model::Flint,
    Model::Qwen4_35BA3B,
];

/// The hub coordinates of one checkpoint: the repo, the Q4_K_M target (the
/// quant this machine is built around), and its drafter sidecar — of whichever
/// kind the release ships — when it ships one. The sizes are the hub's own byte counts, rounded, and
/// exist only for the "this is about to download" notice.
struct Checkpoint {
    repo: &'static str,
    /// The target GGUF: one file, or — for a gguf-split checkpoint — every
    /// shard in shard order, whose FIRST entry is the path the loader is
    /// handed (`gguf::open` reads the sibling set off that name). Every entry
    /// is a path within the repo, so a quant that lives in a subfolder (the
    /// Unsloth layout) resolves into the same snapshot directory and the
    /// siblings sit next to each other, which is what the split open needs.
    files: &'static [&'static str],
    /// The model's own name, as the repo and the GGUF's `general.name` spell it.
    full_name: &'static str,
    /// Which graph the GGUF holds. Dense is no longer one-to-one with a
    /// checkpoint — two releases share it — so this identifies the arch alone.
    arch: Arch,
    model_size: &'static str,
    /// The drafter sidecar, of whichever kind the release ships, or `None` for
    /// one that ships none. Everything speculation needs is in here together: a
    /// checkpoint either drafts or it does not.
    drafter: Option<Drafter>,
    geometry: CacheGeometry,
    /// What the weights ARE on disk, which decides which loader opens them —
    /// and, for a safetensors set, everything the loader needs beyond the file
    /// list.
    format: Format,
}

/// How a checkpoint's weights are stored, and what opening them needs.
///
/// The distinction the registry has to carry rather than infer: `files()` is
/// just a list of names either way, but a GGUF is opened as a FILE and a
/// safetensors checkpoint as a DIRECTORY, with a separate tokenizer, a shard
/// index, and per-checkpoint knowledge of which planes are allowed to be
/// zero-filled. `crate::checkpoint::CheckpointSource` is what reads this.
///
/// Every path here is relative to the REPO root, like [`Checkpoint::files`],
/// which is not always the checkpoint directory: the Z-Image encoder lives in a
/// `text_encoder/` subdirectory with its tokenizer in a sibling one.
pub enum Format {
    Gguf,
    SafeTensors {
        /// `config.json` — the file `files()` lists first, so `cached_model`
        /// and `ensure_model` hand back a path inside the checkpoint directory.
        config: &'static str,
        index: &'static str,
        tokenizer: &'static str,
        /// Tensors whose long runs of exact zeros are known and tolerated. Any
        /// other plane with such a run fails the load: a run that long is a
        /// truncated or mis-uploaded shard, and it produces a model that runs
        /// and returns wrong numbers rather than one that fails.
        allow_zero_runs: &'static [&'static str],
        /// Present when this checkpoint is (also) a conditioning encoder, and
        /// says which hidden state its pipeline reads. `None` on a plain LM,
        /// which encodes from its last layer and caps nothing.
        encoder: Option<EncoderSpec>,
    },
    /// A diffusion pipeline repo at its snapshot root: a text encoder that is
    /// its own registry entry, plus a transformer, a VAE and a scheduler
    /// config that the pipeline's own module ([`crate::zimage`],
    /// [`crate::qwen_image`]) opens straight from their diffusers-format
    /// `config.json` and safetensors. Not a language model; no surface but
    /// `xwen image` opens it.
    ///
    /// The internal layout — `transformer/`, `vae/`,
    /// `scheduler/scheduler_config.json` — is stated once, in
    /// `ZImagePipeline::load`, and not repeated here. It is a property of the
    /// diffusers format rather than of this registry, `load` has to work
    /// against an operator's own `--model <root>` that no entry describes, and
    /// two copies of a path list is how they come to disagree. What this entry
    /// owns is which files a FETCH pulls, which is [`Checkpoint::files`].
    Diffusion {
        /// The registry entry for the `text_encoder/` set inside this repo —
        /// what supplies its tokenizer path, its zero-run allowlist and its
        /// [`EncoderSpec`]. Opened with that entry, never with this one.
        text_encoder: Model,
    },
}

/// Where a conditioning encoder's pipeline takes its hidden state, and how much
/// text it feeds in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EncoderSpec {
    /// The `hidden_states` index the pipeline reads, in HF's numbering: 0 is the
    /// embedding output, N is the residual after `layers[N-1]`, before the final
    /// norm. Z-Image takes `hidden_states[-2]` of 37 entries, which is 35.
    pub layer: usize,
    /// The pipeline's own `max_length`, which it pads and truncates every prompt
    /// to. Z-Image's is 512; longer prompts are truncated, exactly as the
    /// pipeline truncates them.
    pub max_tokens: usize,
    /// The deepest layer this checkpoint's weights can be trusted to compute —
    /// the ceiling on `--layer`. Equal to [`EncoderSpec::layer`] on Z-Image,
    /// because layer 35's MLP is the corrupt plane and asking for a deeper
    /// hidden state would evaluate it.
    pub max_layer: usize,
    /// What [`EncoderSpec::layer`] means when it is the whole stack: `true` is
    /// transformers' numbering, where the last `hidden_states` entry is the
    /// output of the final norm; `false` is the residual after the last layer
    /// with the norm NOT applied. Below the last index no norm applies and this
    /// says nothing.
    ///
    /// Qwen-Image 2.1 is the `false` case: its pipeline hooks the final norm
    /// out of the encoder call, because the checkpoint was trained on the
    /// un-normed state. The normed tensor has the same shape and a third of the
    /// magnitude, so reading it renders a plausible image with broken text
    /// rather than failing.
    pub final_norm: bool,
}

impl EncoderSpec {
    /// The hidden state this spec reads, in the stack's own terms.
    pub const fn tap(self) -> crate::qwen3::HiddenTap {
        crate::qwen3::HiddenTap {
            depth: self.layer,
            final_norm: self.final_norm,
        }
    }
}

/// One checkpoint's drafter sidecar.
/// The auto-pause margin of a checkpoint with no fitted one of its own.
pub const SHARED_DRAFT_PAUSE_MARGIN: f32 = 1.0;

struct Drafter {
    kind: DrafterKind,
    file: &'static str,
    size: &'static str,
    /// Layers in the sidecar the cache is sized over: `dflash.block_count` for a
    /// DFlash sidecar, and one for an MTP head, which is a single block however
    /// many the file declares. Within a kind it is the only dimension the
    /// shipped sidecars differ in, so it alone decides what a drafter cache
    /// costs.
    layers: usize,
    /// The drafting confidence floor this checkpoint decodes fastest at; see
    /// [`Model::draft_p_min_default`].
    p_min: f32,
    /// How many tokens a round asks this drafter for; see
    /// [`Model::draft_max_default`].
    depth: usize,
    /// The auto-pause margin this checkpoint drafts under; see
    /// [`Model::draft_pause_margin_default`].
    pause_margin: f32,
}

/// The parts of a checkpoint's shape that decide what its caches cost, so a
/// sizing estimate can be quoted before the GGUF is open.
///
/// This duplicates what [`crate::XwenConfig`] reads from the file, and is only
/// for the estimates written before a model is loaded — `xwen serve --init`
/// writes its template with no checkpoint in hand. Anything holding a real
/// `XwenConfig` should measure from that instead of quoting these.
struct CacheGeometry {
    /// Layers whose KV cache grows with context. The rest are DeltaNet, whose
    /// state is a fixed size no matter how long the context is.
    full_attn_layers: usize,
    /// DeltaNet layers, which carry the recurrent state a snapshot copies.
    linear_layers: usize,
    n_kv_head: usize,
    /// Full-attention head dim (256 on both checkpoints).
    head_dim: usize,
    /// DeltaNet K-heads and V-heads, and the head dim shared by q, k and v.
    linear_k_heads: usize,
    linear_v_heads: usize,
    linear_head_dim: usize,
    /// Depthwise conv kernel over the fused DeltaNet qkv stream.
    conv_kernel: usize,
    /// The caches only the qwen4exp trunk carries, `None` on the qwen35 pair.
    extras: Option<Qwen4ExpCaches>,
    /// Sliding-window attention layers and their window (Flint's 35 at 513).
    /// Each holds a ring of `swa_window` K/V rows at `n_kv_head` x `head_dim`
    /// f16: fixed-size state, so it is in [`Model::snapshot_bytes`] and not in
    /// [`Model::kv_bytes_per_token`]. Zero on every Qwen checkpoint.
    swa_layers: usize,
    swa_window: usize,
}

/// The two extra caches a qwen4exp checkpoint carries beyond the KV rows and
/// the DeltaNet state every checkpoint has: the QSA indexer's own key plane
/// (per-token, so it grows with context alongside the KV rows) and the PLE
/// layer's dilated conv window (fixed-size recurrent state, so it rides in a
/// snapshot alongside the DeltaNet state).
///
/// Shapes only. Neither figure's DTYPE is decided here — the indexer plane is
/// sized by [`crate::qwen4exp::indexer::indexer_bytes_per_token`] and the conv
/// window by the f32 the PLE block allocates — because the graph units own that
/// and this table got it wrong once by assuming (f16 keys, matching the trunk's
/// KV rows; they are f32, and MQA besides).
struct Qwen4ExpCaches {
    /// Lightning-indexer key dim per full-attention layer
    /// (`attention.indexer.key_length` = 128). Keys only, and one head only:
    /// the indexer is MQA and it scores positions, it does not attend over
    /// values — so its 4 query heads (`head_count`) cost nothing per token and
    /// are not recorded here.
    indexer_head_dim: usize,
    /// Tokens per indexer block (`attention.indexer.compress_ratio` = 4): the
    /// derived block-key plane holds one key per this many tokens.
    indexer_compress_ratio: usize,
    /// Layers carrying a PLE block (`ple.layers` — a single layer today).
    ple_layers: usize,
    /// Columns of history the PLE conv keeps: kernel 4 at dilation 3 spans 10
    /// positions, so 9 previous columns are state.
    ple_conv_cols: usize,
    /// Width of that conv — the hyper-connection carrier, `hyper_connection.count`
    /// x `embedding_length` (4 x 2560), NOT the DeltaNet `conv_dim` it happens
    /// to equal on this checkpoint.
    ple_conv_width: usize,
}

/// 64 layers, full attention every fourth. Shared by both dense checkpoints:
/// Qwen3.8-27B's config is byte-identical to Qwen3.6-27B's.
const DENSE_27B_GEOMETRY: CacheGeometry = CacheGeometry {
    full_attn_layers: 16,
    linear_layers: 48,
    n_kv_head: 4,
    head_dim: 256,
    linear_k_heads: 16,
    linear_v_heads: 48,
    linear_head_dim: 128,
    conv_kernel: 4,
    swa_layers: 0,
    swa_window: 0,
    extras: None,
};

const QWEN_27B: Checkpoint = Checkpoint {
    repo: "ggml-org/Qwen3.6-27B-GGUF",
    files: &["Qwen3.6-27B-Q4_K_M.gguf"],
    full_name: "Qwen3.6-27B",
    arch: Arch::Dense,
    model_size: "19.1 GB",
    drafter: Some(Drafter {
        kind: DrafterKind::Dflash,
        file: "dflash-Qwen3.6-27B-BF16.gguf",
        size: "3.5 GB",
        layers: 5,
        p_min: 0.5,
        depth: 15,
        pause_margin: 1.0,
    }),
    geometry: DENSE_27B_GEOMETRY,
    format: Format::Gguf,
};

const QWEN_35B_A3B: Checkpoint = Checkpoint {
    repo: "ggml-org/Qwen3.6-35B-A3B-GGUF",
    files: &["Qwen3.6-35B-A3B-Q4_K_M.gguf"],
    full_name: "Qwen3.6-35B-A3B",
    arch: Arch::Moe,
    model_size: "20.4 GB",
    drafter: Some(Drafter {
        kind: DrafterKind::Dflash,
        file: "dflash-Qwen3.6-35B-A3B-BF16.gguf",
        size: "0.8 GB",
        layers: 6,
        p_min: 0.3,
        depth: 15,
        pause_margin: 1.0,
    }),
    // 40 layers, full attention every fourth.
    geometry: CacheGeometry {
        full_attn_layers: 10,
        linear_layers: 30,
        n_kv_head: 2,
        head_dim: 256,
        linear_k_heads: 16,
        linear_v_heads: 32,
        linear_head_dim: 128,
        conv_kernel: 4,
        swa_layers: 0,
        swa_window: 0,
        extras: None,
    },
    format: Format::Gguf,
};

const HAUHAU_35B_NAME: &str = "Qwen3.5-35B-A3B-Uncensored-HauhauCS-Aggressive";

const QWEN_35B_A3B_UNCENSORED: Checkpoint = Checkpoint {
    repo: "HauhauCS/Qwen3.5-35B-A3B-Uncensored-HauhauCS-Aggressive",
    files: &["Qwen3.5-35B-A3B-Uncensored-HauhauCS-Aggressive-Q4_K_M.gguf"],
    full_name: "Qwen3.6-35B-A3B-uncensored",
    arch: Arch::Moe,
    model_size: "21.2 GB",
    drafter: None,
    geometry: QWEN_35B_A3B.geometry,
    format: Format::Gguf,
};

/// The 3.8 release ships no DFlash sidecar. It ships an MTP head instead — one
/// extra trunk-flavour layer, chained rather than blocked — which is why this is
/// the one checkpoint whose speculation is a different shape from the other two.
const QWEN_38_27B: Checkpoint = Checkpoint {
    repo: "ggml-org/Qwen3.8-27B-GGUF",
    files: &["Qwen3.8-27B-Q4_K_M.gguf"],
    full_name: "Qwen3.8-27B",
    arch: Arch::Dense,
    model_size: "19.0 GB",
    drafter: Some(Drafter {
        kind: DrafterKind::Mtp,
        file: "mtp-Qwen3.8-27B-Q8_0.gguf",
        size: "3.2 GB",
        // The sidecar declares 65 blocks — the trunk's 64 plus the head — but
        // only the head's one is ever cached.
        layers: 1,
        p_min: 0.7,
        depth: 4,
        pause_margin: 1.0,
    }),
    geometry: DENSE_27B_GEOMETRY,
    format: Format::Gguf,
};

/// Qwen4-35B-A3B, the second `qwen4exp` checkpoint: `ggml-org/Qwen4-35B-A3B-GGUF`
/// at Q8_0, the repo the release announcement points llama.cpp users at (Qwen
/// published no GGUF of its own). `general.file_type` 7.
///
/// Three shards, and the first carries no tensor at all: the metadata and the
/// tokenizer, 10.9 MB. Nearly a quarter of the 49.0 GB is not Q8_0 and never
/// reaches the device: the PLE n-gram table, `[128, 160003584]` at IQ4_NL,
/// 11.5 GB, mapped and read a row at a time.
///
/// The drafter is the release's MTP block at Q8_0, one QSA and MoE layer over
/// the trunk's carrier. It reuses the trunk's embedding and head, so of its
/// 2.0 GB the duplicated `token_embd` is never read.
const QWEN4_35B_A3B: Checkpoint = Checkpoint {
    repo: "ggml-org/Qwen4-35B-A3B-GGUF",
    files: &[
        "Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf",
        "Qwen4-35B-A3B-Q8_0-00002-of-00003.gguf",
        "Qwen4-35B-A3B-Q8_0-00003-of-00003.gguf",
    ],
    full_name: "Qwen4-35B-A3B",
    arch: Arch::Qwen4Exp,
    model_size: "49.00 GB",
    drafter: Some(Drafter {
        kind: DrafterKind::Qwen4Mtp,
        file: "mtp-Qwen4-35B-A3B-Q8_0.gguf",
        size: "2.0 GB",
        // The sidecar declares 41 blocks, the trunk's 40 plus the head, and
        // only the head's one is cached.
        layers: 1,
        // Depth fitted 2026-12-11 over 2, 3, 4; 3 is also llama.cpp's. The
        // floor was settled 2026-12-12 by a paired reading at depth 3, 0.5
        // against 0.3, at about 80 and about 4000 prompt tokens: 0.3 is ahead
        // on code (+29 against +24% of plain, +8.3 against +7.7) and behind on
        // chat (+6.8 against +7.5, +6.9 against +9.4), and a floor is kept
        // only when it does not lose a prompt class.
        p_min: 0.5,
        depth: 3,
        // Never pause. Read 2026-12-12 over twenty frozen prompts (code and
        // chat at about 80, 4000 and 16,000 prompt tokens). Greedy: at margin
        // 0 the arm is at or above plain decode on every valid prompt in two
        // rounds of 18, +0.8% and +0.6% at worst, and its class medians are
        // +2.5 to +15.0%; at the shared 1.0 it pauses 60 to 95% of the rounds
        // on most prompts, reads -3.6% at worst and +2.4 to +10.0% by class.
        // At the default sampling 1.0 is the better margin with thinking on
        // (below plain on 8 of 13 prompts, -3.8% at worst, against 10 of 13
        // and -13.1% at margin 0) and the worse one with thinking off, where
        // it halves what short code gains (class median +9.5% against
        // +19.0%). Neither keeps every prompt at or above plain, and a margin
        // is changed only when it is better in both modes.
        pause_margin: 0.0,
    }),
    // 40 layers, full attention every fourth. The ssm keys mislead as they do
    // everywhere: `group_count` 16 is K-heads, `time_step_rank` 32 is V-heads,
    // `state_size` 128 is the head dim.
    geometry: CacheGeometry {
        full_attn_layers: 10,
        linear_layers: 30,
        n_kv_head: 2,
        head_dim: 256,
        linear_k_heads: 16,
        linear_v_heads: 32,
        linear_head_dim: 128,
        conv_kernel: 4,
        swa_layers: 0,
        swa_window: 0,
        extras: Some(Qwen4ExpCaches {
            indexer_head_dim: 128,
            indexer_compress_ratio: 4,
            ple_layers: 1,
            ple_conv_cols: 9,
            ple_conv_width: 4 * 2048,
        }),
    },
    format: Format::Gguf,
};

/// Qwen3.8-Flash-Next, the `qwen4exp` checkpoint — and the one entry in this
/// table that is nobody's official conversion. Qwen published no GGUF at all;
/// `unsloth/Qwen3.8-Flash-Next-GGUF` is the only full quant ladder, and its
/// UD-Q4_K_XL mix is the de-facto default (`general.file_type` 15, the same
/// Q4_K_M family value the ggml-org files carry — the mix is an imatrix "XL"
/// override, so nothing should assert on which plane got which quant). The
/// ggml-org repo has Q8_0 only, which does not fit this machine.
///
/// Four shards, and the loader is handed the first: `gguf::open` reads
/// `split.count` and locates the siblings by the `-000NN-of-000MM` convention,
/// so all four must be in the cache — [`ensure_model`] fetches every one and
/// [`cached_model`] counts a partial set as a miss.
///
/// No drafter: the release ships an MTP head, which is not ported yet (the
/// sidecar-less shape every `Option` accessor here was written for, and which
/// no shipped checkpoint had exercised until now).
const QWEN_38_FLASH_NEXT: Checkpoint = Checkpoint {
    repo: "unsloth/Qwen3.8-Flash-Next-GGUF",
    files: &[
        "UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf",
        "UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00002-of-00004.gguf",
        "UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00003-of-00004.gguf",
        "UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00004-of-00004.gguf",
    ],
    full_name: "Qwen3.8-Flash-Next",
    arch: Arch::Qwen4Exp,
    model_size: "111.33 GB",
    drafter: None,
    // 48 layers, full attention every fourth (`full_attention_interval` 4, and
    // the `attention.compress_ratios` array marks the same twelve). The ssm
    // keys mislead exactly as they do on the qwen35 pair: `group_count` 16 is
    // K-heads, `time_step_rank` 48 is V-heads, `state_size` 128 is the head dim.
    geometry: CacheGeometry {
        full_attn_layers: 12,
        linear_layers: 36,
        n_kv_head: 2,
        head_dim: 256,
        linear_k_heads: 16,
        linear_v_heads: 48,
        linear_head_dim: 128,
        conv_kernel: 4,
        swa_layers: 0,
        swa_window: 0,
        extras: Some(Qwen4ExpCaches {
            indexer_head_dim: 128,
            indexer_compress_ratio: 4,
            ple_layers: 1,
            ple_conv_cols: 9,
            ple_conv_width: 4 * 2560,
        }),
    },
    format: Format::Gguf,
};

/// 36 layers, ALL full attention, 8 KV heads at head_dim 128. Shared by every
/// `qwen3` checkpoint: the three releases differ only in `rope_theta` and
/// `max_position_embeddings`, neither of which a cache is sized by.
///
/// The `linear_*` and `conv_kernel` fields are zero because this architecture
/// has no recurrent layers at all — which is also why its snapshots cost
/// nothing: a `qwen3` conversation's whole state is its KV rows.
const QWEN3_4B_GEOMETRY: CacheGeometry = CacheGeometry {
    full_attn_layers: 36,
    linear_layers: 0,
    n_kv_head: 8,
    head_dim: 128,
    linear_k_heads: 0,
    linear_v_heads: 0,
    linear_head_dim: 0,
    conv_kernel: 0,
    swa_layers: 0,
    swa_window: 0,
    extras: None,
};

/// The three shards and the two JSON files of a Qwen3-4B safetensors set, as
/// the Hugging Face repos lay them out at the repo root. The Z-Image encoder
/// ships the same five under `text_encoder/`.
const QWEN3_4B_SHARDS: [&str; 3] = [
    "model-00001-of-00003.safetensors",
    "model-00002-of-00003.safetensors",
    "model-00003-of-00003.safetensors",
];

const QWEN3_4B: Checkpoint = Checkpoint {
    repo: "Qwen/Qwen3-4B",
    files: &[
        "config.json",
        "model.safetensors.index.json",
        QWEN3_4B_SHARDS[0],
        QWEN3_4B_SHARDS[1],
        QWEN3_4B_SHARDS[2],
        "tokenizer.json",
    ],
    full_name: "Qwen3-4B",
    arch: Arch::Qwen3,
    // Measured with `stat -L` over the six files above: 8,056,438,199 bytes,
    // of which 8,044,981,999 is the three shards.
    model_size: "8.06 GB",
    drafter: None,
    geometry: QWEN3_4B_GEOMETRY,
    format: Format::SafeTensors {
        config: "config.json",
        index: "model.safetensors.index.json",
        tokenizer: "tokenizer.json",
        allow_zero_runs: &[],
        encoder: None,
    },
};

const QWEN3_4B_INSTRUCT_2507: Checkpoint = Checkpoint {
    repo: "Qwen/Qwen3-4B-Instruct-2507",
    files: &[
        "config.json",
        "model.safetensors.index.json",
        QWEN3_4B_SHARDS[0],
        QWEN3_4B_SHARDS[1],
        QWEN3_4B_SHARDS[2],
        "tokenizer.json",
    ],
    full_name: "Qwen3-4B-Instruct-2507",
    arch: Arch::Qwen3,
    model_size: "8.06 GB",
    drafter: None,
    geometry: QWEN3_4B_GEOMETRY,
    format: Format::SafeTensors {
        config: "config.json",
        index: "model.safetensors.index.json",
        tokenizer: "tokenizer.json",
        allow_zero_runs: &[],
        encoder: None,
    },
};

/// The Z-Image-Turbo text encoder: one subdirectory of a diffusion repo, with
/// its tokenizer in a sibling subdirectory — the reason [`Checkpoint::files`]
/// and [`Format::SafeTensors`] name paths relative to the REPO rather than to
/// the checkpoint directory.
///
/// The two allowlisted planes are the corrupt ones (see
/// [`Model::ZImageTurboEncoder`]), and `max_layer` is the encoder's own layer
/// for the same reason: 35 is as deep as these weights can be trusted.
const Z_IMAGE_TURBO_ENCODER: Checkpoint = Checkpoint {
    repo: "Tongyi-MAI/Z-Image-Turbo",
    files: &[
        "text_encoder/config.json",
        "text_encoder/model.safetensors.index.json",
        "text_encoder/model-00001-of-00003.safetensors",
        "text_encoder/model-00002-of-00003.safetensors",
        "text_encoder/model-00003-of-00003.safetensors",
        "tokenizer/tokenizer.json",
    ],
    full_name: "Z-Image-Turbo-text-encoder",
    arch: Arch::Qwen3,
    model_size: "8.06 GB",
    drafter: None,
    geometry: QWEN3_4B_GEOMETRY,
    format: Format::SafeTensors {
        config: "text_encoder/config.json",
        index: "text_encoder/model.safetensors.index.json",
        tokenizer: "tokenizer/tokenizer.json",
        allow_zero_runs: &[
            "model.layers.35.mlp.up_proj.weight",
            "model.layers.35.mlp.down_proj.weight",
        ],
        encoder: Some(EncoderSpec {
            layer: 35,
            max_tokens: 512,
            max_layer: 35,
            final_norm: true,
        }),
    },
};

/// The whole Z-Image-Turbo pipeline, at the repo root. `model_index.json` is
/// listed first so that `cached_model` and `ensure_model` hand back a path
/// whose parent is the snapshot root, which is what `xwen image` opens; the
/// text encoder's files are the encoder entry's, repeated, so that one fetch
/// of this entry leaves nothing to download.
///
/// The transformer ships fp32 (24.6 GB in three shards) and is run in bf16;
/// the VAE ships bf16 and is run in fp32, as diffusers' `force_upcast` does.
const Z_IMAGE_TURBO: Checkpoint = Checkpoint {
    repo: "Tongyi-MAI/Z-Image-Turbo",
    files: &[
        "model_index.json",
        "text_encoder/config.json",
        "text_encoder/model.safetensors.index.json",
        "text_encoder/model-00001-of-00003.safetensors",
        "text_encoder/model-00002-of-00003.safetensors",
        "text_encoder/model-00003-of-00003.safetensors",
        "tokenizer/tokenizer.json",
        "transformer/config.json",
        "transformer/diffusion_pytorch_model.safetensors.index.json",
        "transformer/diffusion_pytorch_model-00001-of-00003.safetensors",
        "transformer/diffusion_pytorch_model-00002-of-00003.safetensors",
        "transformer/diffusion_pytorch_model-00003-of-00003.safetensors",
        "vae/config.json",
        "vae/diffusion_pytorch_model.safetensors",
        "scheduler/scheduler_config.json",
    ],
    full_name: "Z-Image-Turbo",
    // The architecture of the one piece of this pipeline `Arch` can name — its
    // text encoder. The transformer is not a graph this enum describes.
    arch: Arch::Qwen3,
    model_size: "32.9 GB",
    drafter: None,
    geometry: QWEN3_4B_GEOMETRY,
    format: Format::Diffusion {
        text_encoder: Model::ZImageTurboEncoder,
    },
};

/// The Qwen-Image 2.1 text encoder: the `text_encoder/` subdirectory of the
/// pipeline repo, with its tokenizer under `processor/` — the `Qwen3VLProcessor`
/// layout, where Z-Image's is `tokenizer/`. That `tokenizer.json` is the Qwen3
/// family's file byte for byte, vision specials included.
///
/// The geometry is the 4B's because the KV shape is: 36 full-attention layers,
/// 8 KV heads of 128. The residual is wider (4096 against 2560), which no cache
/// row holds.
///
/// `max_tokens` is a ceiling of this runtime's, not a pipeline constant: the
/// reference pipeline has no `max_sequence_length` and pads nothing, so there
/// is no value to mirror. 4096 tokens is far past any prompt a person writes
/// and keeps one encode within one prefill's working set; a longer prompt is
/// refused rather than truncated ([`crate::qwen_image::conditioning`]).
const QWEN_IMAGE_21_ENCODER: Checkpoint = Checkpoint {
    repo: "Qwen/Qwen-Image-2.1",
    files: &[
        "text_encoder/config.json",
        "text_encoder/model.safetensors.index.json",
        "text_encoder/model-00001-of-00004.safetensors",
        "text_encoder/model-00002-of-00004.safetensors",
        "text_encoder/model-00003-of-00004.safetensors",
        "text_encoder/model-00004-of-00004.safetensors",
        "processor/tokenizer.json",
    ],
    full_name: "Qwen-Image-2.1-text-encoder",
    arch: Arch::Qwen3,
    // The hub's byte counts: 17,534,339,488 in the four shards, which hold the
    // vision tower and the untied head as well as the planes this entry loads.
    model_size: "17.5 GB",
    drafter: None,
    geometry: QWEN3_4B_GEOMETRY,
    format: Format::SafeTensors {
        config: "text_encoder/config.json",
        index: "text_encoder/model.safetensors.index.json",
        tokenizer: "processor/tokenizer.json",
        allow_zero_runs: &[],
        encoder: Some(EncoderSpec {
            layer: 36,
            max_tokens: 4096,
            max_layer: 36,
            final_norm: false,
        }),
    },
};

/// The whole Qwen-Image 2.1 pipeline, at the repo root, laid out as
/// [`Z_IMAGE_TURBO`] is: `model_index.json` first so the resolved path's parent
/// is the snapshot root, and the encoder entry's files repeated so one fetch
/// leaves nothing to download.
///
/// The transformer ships bf16 (14.2 GB in two shards) and the VAE 1.35 GB.
const QWEN_IMAGE_21: Checkpoint = Checkpoint {
    repo: "Qwen/Qwen-Image-2.1",
    files: &[
        "model_index.json",
        "text_encoder/config.json",
        "text_encoder/model.safetensors.index.json",
        "text_encoder/model-00001-of-00004.safetensors",
        "text_encoder/model-00002-of-00004.safetensors",
        "text_encoder/model-00003-of-00004.safetensors",
        "text_encoder/model-00004-of-00004.safetensors",
        "processor/tokenizer.json",
        "transformer/config.json",
        "transformer/diffusion_pytorch_model.safetensors.index.json",
        "transformer/diffusion_pytorch_model-00001-of-00002.safetensors",
        "transformer/diffusion_pytorch_model-00002-of-00002.safetensors",
        "vae/config.json",
        "vae/diffusion_pytorch_model.safetensors",
        "scheduler/scheduler_config.json",
    ],
    full_name: "Qwen-Image-2.1",
    // As on Z-Image: the one piece of the pipeline `Arch` can name.
    arch: Arch::Qwen3,
    model_size: "33.1 GB",
    drafter: None,
    geometry: QWEN3_4B_GEOMETRY,
    format: Format::Diffusion {
        text_encoder: Model::QwenImage21Encoder,
    },
};

/// ggml-org's conversion of `RecursiveSI/flint` at 2a247be (its `.src_sha`),
/// Q4_K_M: Q8_0 attention, shared expert, embedding and head; Q4_K routed
/// experts and dense FFN; F32 norms, router and sinks.
const FLINT: Checkpoint = Checkpoint {
    repo: "ggml-org/Flint-GGUF",
    files: &["Flint-Q4_K_M.gguf"],
    full_name: "Flint",
    arch: Arch::Flint,
    model_size: "23.4 GB",
    drafter: None,
    // 49 layers: 14 full attention (0, 1, 5, 9, ..., 45, 48) whose KV grows
    // with context, 35 sliding at window 513 whose rings do not.
    geometry: CacheGeometry {
        full_attn_layers: 14,
        linear_layers: 0,
        n_kv_head: 4,
        head_dim: 128,
        linear_k_heads: 0,
        linear_v_heads: 0,
        linear_head_dim: 0,
        conv_kernel: 0,
        extras: None,
        swa_layers: 35,
        swa_window: 513,
    },
    format: Format::Gguf,
};

/// A checkpoint's wide prefill chunk ([`Model::wide_prefill_chunk`]): `width`
/// tokens per forward for as long as the cache holds at most `below` tokens
/// once the forward has landed (its last row is then at position
/// `below - 1` or earlier), and the architecture's own width after that.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WidePrefillChunk {
    pub width: usize,
    pub below: usize,
}

impl WidePrefillChunk {
    /// The width of a forward that starts at `pos`, given what the
    /// architecture would take there (`narrow`). Never narrower than `narrow`,
    /// and non-increasing in `pos` wherever `narrow` is, so a span that
    /// re-asks at each chunk's start never widens mid-prompt.
    pub fn at(wide: Option<Self>, pos: usize, narrow: usize) -> usize {
        match wide {
            Some(wide) if pos.saturating_add(wide.width) <= wide.below => wide.width.max(narrow),
            _ => narrow,
        }
    }
}

impl Model {
    const fn checkpoint(self) -> &'static Checkpoint {
        match self {
            Model::Qwen27B => &QWEN_27B,
            Model::Qwen35BA3B => &QWEN_35B_A3B,
            Model::Qwen35BA3BUncensored => &QWEN_35B_A3B_UNCENSORED,
            Model::Qwen3827B => &QWEN_38_27B,
            Model::Qwen38FlashNext => &QWEN_38_FLASH_NEXT,
            Model::Qwen34B => &QWEN3_4B,
            Model::Qwen34BInstruct2507 => &QWEN3_4B_INSTRUCT_2507,
            Model::ZImageTurboEncoder => &Z_IMAGE_TURBO_ENCODER,
            Model::ZImageTurbo => &Z_IMAGE_TURBO,
            Model::QwenImage21Encoder => &QWEN_IMAGE_21_ENCODER,
            Model::QwenImage21 => &QWEN_IMAGE_21,
            Model::Flint => &FLINT,
            Model::Qwen4_35BA3B => &QWEN4_35B_A3B,
        }
    }

    /// Whether this checkpoint's weights are a Hugging Face safetensors
    /// DIRECTORY holding a Qwen3 language-model set rather than a GGUF file —
    /// which decides which loader opens it and, on the surfaces that name a
    /// file, what `--model` may point at. False for a diffusion pipeline,
    /// whose root directory is not a set the Qwen3 loader can open.
    pub const fn is_safetensors(self) -> bool {
        matches!(self.checkpoint().format, Format::SafeTensors { .. })
    }

    /// Whether this checkpoint is a GGUF file (one, or a gguf-split set).
    pub const fn is_gguf(self) -> bool {
        matches!(self.checkpoint().format, Format::Gguf)
    }

    /// Whether this checkpoint is a diffusion pipeline — an image model, run
    /// by `xwen image` and refused by every language-model surface.
    pub const fn is_diffusion(self) -> bool {
        matches!(self.checkpoint().format, Format::Diffusion { .. })
    }

    /// The registry entry of this pipeline's text encoder, or `None` for a
    /// checkpoint that is not a diffusion pipeline.
    pub const fn text_encoder(self) -> Option<Model> {
        match &self.checkpoint().format {
            Format::Diffusion { text_encoder, .. } => Some(*text_encoder),
            Format::SafeTensors { .. } | Format::Gguf => None,
        }
    }

    /// The repo-relative path of this checkpoint's `tokenizer.json`, or `None`
    /// for a GGUF, whose tokenizer is embedded in the file — and for a
    /// diffusion pipeline, whose tokenizer belongs to its text encoder's entry.
    pub const fn safetensors_tokenizer(self) -> Option<&'static str> {
        match &self.checkpoint().format {
            Format::SafeTensors { tokenizer, .. } => Some(tokenizer),
            Format::Gguf | Format::Diffusion { .. } => None,
        }
    }

    /// The tensors this checkpoint is allowed to ship zero-filled. Empty for
    /// every checkpoint but the Z-Image encoder, and empty for a GGUF, whose
    /// loader does not scan.
    pub const fn safetensors_allowed_zero_runs(self) -> &'static [&'static str] {
        match &self.checkpoint().format {
            Format::SafeTensors {
                allow_zero_runs, ..
            } => allow_zero_runs,
            Format::Gguf | Format::Diffusion { .. } => &[],
        }
    }

    /// Where this checkpoint's conditioning-encoder pipeline reads its hidden
    /// state, or `None` for a checkpoint that is only a language model.
    pub const fn encoder_spec(self) -> Option<EncoderSpec> {
        match &self.checkpoint().format {
            Format::SafeTensors {
                encoder: Some(spec),
                ..
            } => Some(*spec),
            Format::SafeTensors { .. } | Format::Gguf | Format::Diffusion { .. } => None,
        }
    }

    /// The `rope_theta` this checkpoint's `config.json` carries, or `None` for a
    /// GGUF checkpoint, whose release is named in the file instead.
    ///
    /// This is the cross-check a safetensors set gets in place of the name one:
    /// a directory says nothing about which release it is, but the two `qwen3`
    /// releases in this registry disagree here, so a `xwen batch` payload naming one
    /// of them against a directory carrying the other's theta is refused
    /// ([`crate::XwenConfig::identify`]).
    pub const fn safetensors_rope_theta(self) -> Option<f32> {
        match self {
            Model::Qwen34B | Model::ZImageTurboEncoder => Some(1e6),
            Model::Qwen34BInstruct2507 | Model::QwenImage21Encoder => Some(5e6),
            // The pipeline root carries no `config.json` of its own; its text
            // encoder's entry answers for the set it holds.
            Model::Qwen27B
            | Model::Qwen35BA3B
            | Model::Qwen35BA3BUncensored
            | Model::Qwen3827B
            | Model::Qwen38FlashNext
            | Model::ZImageTurbo
            | Model::QwenImage21
            | Model::Flint
            | Model::Qwen4_35BA3B => None,
        }
    }

    /// Which `qwen3` release a `rope_theta` names, for a directory that
    /// identifies as nothing else.
    ///
    /// 5e6 is Instruct-2507's, and the Qwen-Image 2.1 encoder's too — which
    /// never answers here: it is an 8B under another tensor layout that only
    /// `xwen encode-text` can run, so a language-model surface assuming it
    /// would assume something it must then refuse. It is reached by provenance
    /// or by naming it. 1e6 is shared by the base model and the
    /// Z-Image text encoder, whose configs are byte-identical, and the tie goes
    /// to the base model: it is the language model, it is what an unpacked copy
    /// of these weights most likely is, and the encoder entry is reachable by
    /// naming it (`--model zimage-turbo-encoder`) where the LM is what silence
    /// gets. A theta neither release uses answers `None`.
    pub fn by_safetensors_rope_theta(theta: f32) -> Option<Model> {
        [Model::Qwen34B, Model::Qwen34BInstruct2507]
            .into_iter()
            .find(|model| model.safetensors_rope_theta() == Some(theta))
    }

    /// The `qwen4exp` checkpoint that runs on `family`, for a file that names
    /// no checkpoint and declares its vocabulary in `tokenizer.ggml.pre`. Two
    /// checkpoints share the architecture and each has its own vocabulary, so
    /// the family picks one; a family neither uses answers `None`.
    pub fn by_qwen4exp_vocab_family(family: VocabFamily) -> Option<Model> {
        [Model::Qwen38FlashNext, Model::Qwen4_35BA3B]
            .into_iter()
            .find(|model| model.vocab_family() == family)
    }

    /// A prefill chunk wider than the architecture's fitted one, taken while
    /// the cache is short. `None` on every checkpoint but Qwen4-35B-A3B, which
    /// keeps the architecture's width and tiering exactly.
    ///
    /// Per checkpoint and not per architecture because the two `qwen4exp`
    /// files do not have the same room: Flash-Next holds 93 GB of weights
    /// resident against a 107.5 GiB working set and keeps its 2048, where
    /// Qwen4-35B-A3B holds 34.9 GB. Measured 2026-12-11 on Qwen4-35B-A3B
    /// (decisions.md "The prefill chunk is per architecture"), valid paired
    /// quads only: 4096 against 2048 is +7.6% prefill at 3851 tokens and +7.4%
    /// at 15,864. Every-position logits are bit-identical to the 2048 walk on
    /// the prompts dumped, 3851 and 16,415 tokens, whose 2048 walk ends in a
    /// multi-row chunk. A prompt the 2048 walk ends in ONE row (2049 tokens)
    /// differs in that row alone, by 0.008 of a logit at most, because the row
    /// moves from the one-row kernels to the batched ones. The gain is
    /// measured and its mechanism is not established; the routed-expert tiles
    /// are fuller at the wide chunk (0.79 of their rows used against 0.65),
    /// which is a candidate and not a demonstrated cause. The bound is measured
    /// too. On a 16,415-token prompt the wide chunk below 16,384 is +6.7%,
    /// about half of it from each 8k. Above 16,384 there is no gain: widening
    /// the 16k-to-32k stretch of a 32k prompt as well reads -0.49%, +0.13% and
    /// -0.91%, and widening only up to 24,576 reads -0.43%. So past 16,384
    /// the architecture's width stands. The peak footprint beyond the mapped
    /// weights moves from 11.9 to 14.1 GB at 3851 tokens.
    pub fn wide_prefill_chunk(self) -> Option<WidePrefillChunk> {
        match self {
            Model::Qwen4_35BA3B => Some(WidePrefillChunk {
                width: 4096,
                below: 16_384,
            }),
            _ => None,
        }
    }

    /// The longest context this build will run the checkpoint at, which is its
    /// trained context except where less than that has been verified.
    ///
    /// The cap is the architecture's ([`Arch::verified_context`]), because what
    /// is unverified is a code path and not a set of weights. It bites on
    /// Qwen4-35B-A3B alone, which trains to 1,048,576 on the `qwen4exp` path
    /// that is checked to 262,144. [`XwenConfig::usable_context`] is the same
    /// rule for an opened file, and the two agree on every official checkpoint.
    pub fn usable_context(self) -> usize {
        let trained = self.trained_context();
        match self.arch().verified_context() {
            Some(verified) => trained.min(verified),
            None => trained,
        }
    }

    /// Why [`Model::usable_context`] is below the trained context, as the one
    /// sentence a refusal prints. `None` on a checkpoint that runs to its
    /// trained context.
    pub fn context_cap_reason(self) -> Option<String> {
        let (usable, trained) = (self.usable_context(), self.trained_context());
        (usable < trained).then(|| crate::config::context_cap_sentence(usable, trained))
    }

    /// The context length this checkpoint was converted with — its
    /// `<arch>.context_length` in a GGUF, its `max_position_embeddings` in a
    /// safetensors `config.json`.
    ///
    /// A registry constant for the same reason [`CacheGeometry`] is: it is
    /// asked BEFORE the checkpoint is open, and on the request path. A server
    /// admits a prompt against the context of the checkpoint that will answer
    /// it, which is not always the one it was started on — and re-reading a
    /// config per request is a metadata read for a GGUF and an eight-gigabyte
    /// scan for a safetensors set.
    ///
    /// 262144 on every checkpoint here but two: `Qwen/Qwen3-4B` trains to 40960
    /// and the Z-Image encoder is its byte-identical config. That gap is the
    /// whole reason this exists — a 50k prompt is servable by one Qwen3 release
    /// and not by the other.
    ///
    /// Authoritative only for the OFFICIAL file. A served checkpoint's own
    /// config is read at startup and that measurement wins for it, because a
    /// custom file's context is a fact about the file rather than about the
    /// checkpoint it runs as.
    pub const fn trained_context(self) -> usize {
        match self {
            Model::Qwen27B
            | Model::Qwen35BA3B
            | Model::Qwen35BA3BUncensored
            | Model::Qwen3827B
            | Model::Qwen38FlashNext
            | Model::Qwen34BInstruct2507
            | Model::QwenImage21Encoder
            | Model::QwenImage21
            | Model::Flint => 262_144,
            Model::Qwen34B | Model::ZImageTurboEncoder | Model::ZImageTurbo => 40_960,
            Model::Qwen4_35BA3B => 1_048_576,
        }
    }

    /// Which tokenizer vocabulary this checkpoint speaks.
    ///
    /// A checkpoint's ids only mean anything inside its own family: the Qwen 3.6
    /// vocabulary is 248320 wide with `<|im_end|>` at 248046, the Qwen3 one is
    /// 151936 wide with it at 151645. Anything holding a tokenizer, a grammar
    /// trie or a hardcoded special id per checkpoint keys on this rather than on
    /// the checkpoint, because every member of a family shares all of it.
    pub const fn vocab_family(self) -> VocabFamily {
        match self {
            Model::Qwen27B
            | Model::Qwen35BA3B
            | Model::Qwen35BA3BUncensored
            | Model::Qwen3827B
            | Model::Qwen38FlashNext => VocabFamily::Qwen36,
            Model::Qwen4_35BA3B => VocabFamily::Qwen4,
            Model::Qwen34B
            | Model::Qwen34BInstruct2507
            | Model::ZImageTurboEncoder
            | Model::ZImageTurbo
            | Model::QwenImage21Encoder
            | Model::QwenImage21 => VocabFamily::Qwen3,
            Model::Flint => VocabFamily::Flint,
        }
    }

    /// The Hugging Face repo holding both the target and its drafter.
    pub const fn repo(self) -> &'static str {
        self.checkpoint().repo
    }

    /// The target GGUF the loader is handed: the file itself for a single-file
    /// checkpoint, and the FIRST SHARD for a split one — which is what
    /// `gguf::open` wants, since it reads `split.count` there and locates the
    /// siblings by name. Callers that need every byte on disk (a cache check, a
    /// fetch) want [`Model::files`] instead.
    pub const fn file(self) -> &'static str {
        self.checkpoint().files[0]
    }

    /// Every file of the target GGUF, in shard order — one entry for a
    /// single-file checkpoint, four for Qwen3.8-Flash-Next. A split checkpoint
    /// is only usable with all of them present, so anything that decides
    /// "is it here?" or "fetch it" iterates this rather than [`Model::file`].
    pub const fn files(self) -> &'static [&'static str] {
        self.checkpoint().files
    }

    /// The checkpoint's own name — what ggml-org calls the repo, what the GGUF
    /// carries as `general.name`, and the only spelling the HTTP APIs accept or
    /// echo. Quant-independent: one name covers every quantization of the
    /// checkpoint. The short aliases ([`Model::to_string`]) are the CLI's.
    pub const fn full_name(self) -> &'static str {
        self.checkpoint().full_name
    }

    /// Which graph this checkpoint's GGUF holds.
    pub const fn arch(self) -> Arch {
        self.checkpoint().arch
    }

    /// Which release's chat template renders this checkpoint's conversations.
    /// The 3.8 release ships its own template (a `reasoning_effort` system
    /// preamble, a flipped `preserve_thinking` default); the 3.6 pair share
    /// the original. Everything that builds a prompt for a checkpoint reaches
    /// its [`crate::chat::ChatOptions`] through this, usually via
    /// [`crate::chat::ChatOptions::for_dialect`].
    ///
    /// Qwen3.8-Flash-Next renders as Qwen38 too: its embedded template is the
    /// 3.8 one with Unsloth's own packaging fixes on top (a `developer` role,
    /// leading system/developer messages merged instead of refused, `high`
    /// aliased onto `xhigh`, tool-call arguments validated). None of those
    /// touch what this dialect decides — the reasoning_effort preamble and its
    /// levels, the preserve_thinking default, the open `<think>` generation
    /// prompt and the no-inline-split rule are character-for-character the 3.8
    /// template's.
    pub const fn chat_dialect(self) -> crate::chat::ChatDialect {
        match self {
            Model::Qwen27B | Model::Qwen35BA3B | Model::Qwen35BA3BUncensored => {
                crate::chat::ChatDialect::Qwen36
            }
            Model::Qwen3827B | Model::Qwen38FlashNext => crate::chat::ChatDialect::Qwen38,
            Model::Qwen4_35BA3B => crate::chat::ChatDialect::Qwen4,
            // The encoder renders the base template: Z-Image's own
            // `tokenizer_config.json` carries Qwen3-4B's chat template
            // character for character, and the pipeline renders one user turn
            // through it with `add_generation_prompt`.
            Model::Qwen34B | Model::ZImageTurboEncoder | Model::ZImageTurbo => {
                crate::chat::ChatDialect::Qwen3
            }
            // Never rendered through: the Qwen-Image pipeline hands its encoder
            // a raw template string of its own
            // ([`crate::qwen_image::conditioning`]), and no chat surface runs
            // either entry. The dialect named is the one whose ChatML specials
            // that string uses.
            Model::Qwen34BInstruct2507 | Model::QwenImage21Encoder | Model::QwenImage21 => {
                crate::chat::ChatDialect::Qwen3Instruct
            }
            Model::Flint => crate::chat::ChatDialect::Flint,
        }
    }

    /// The presence penalty this checkpoint's model card asks for in the given
    /// chat mode. On the four Qwen 3.6/3.8 checkpoints non-thinking is 1.5 and
    /// thinking is 1.5 on Qwen3.6-35B-A3B alone, 0.0 on the other three. Zero
    /// on every `qwen3` checkpoint: those cards list `presence_penalty` as an
    /// optional 0-2 knob for reducing repetition, not as a recommended default,
    /// so applying one would be this runtime's opinion rather than the card's.
    ///
    /// This is the one card value that is NOT shared across the checkpoints,
    /// which is why it sits here on `Model` rather than beside temperature and
    /// top-p on `SamplerOptions::recommended`. Everything that resolves a
    /// request's sampling reads it through
    /// [`crate::sampler::SamplerOptions::recommended_for`], which is the single
    /// place the checkpoint and the mode meet.
    ///
    /// Hardcoded here for the same reason the second stop id is: the GGUF
    /// converters only know `repetition_penalty`, so no converted file carries
    /// a presence-penalty key at any spelling, and a value read from the file
    /// would be a value that is never there.
    /// Exhaustive on purpose, with no `_` arm: a wildcard here handed every new
    /// checkpoint the 3.6 family's 1.5 without anyone deciding it.
    pub const fn recommended_presence_penalty(self, thinking: bool) -> f64 {
        match self {
            Model::Qwen35BA3B | Model::Qwen35BA3BUncensored => 1.5,
            Model::Qwen27B | Model::Qwen3827B | Model::Qwen38FlashNext | Model::Qwen4_35BA3B => {
                if thinking {
                    0.0
                } else {
                    1.5
                }
            }
            Model::Qwen34B
            | Model::Qwen34BInstruct2507
            | Model::ZImageTurboEncoder
            | Model::ZImageTurbo
            | Model::QwenImage21Encoder
            | Model::QwenImage21 => 0.0,
            // The card recommends temperature, top-p and top-k only.
            Model::Flint => 0.0,
        }
    }

    /// The drafter sidecar for speculative decoding, or `None` for a checkpoint
    /// that ships none — which decodes plain. Which KIND of drafter the file
    /// holds is [`Model::drafter_kind`], and the file itself is the authority
    /// once opened (`drafter::classify`).
    pub const fn drafter_file(self) -> Option<&'static str> {
        match &self.checkpoint().drafter {
            Some(drafter) => Some(drafter.file),
            None => None,
        }
    }

    /// Human-readable download size of the target, for the fetch notice.
    pub const fn size(self) -> &'static str {
        self.checkpoint().model_size
    }

    /// Whether this checkpoint may be downloaded as a side effect of something
    /// else — a serve request that names it, say — or only when an operator
    /// asked for it in so many words.
    ///
    /// True for every checkpoint but Qwen3.8-Flash-Next. The rule is a size one:
    /// a fetch over 100 GB is explicit-only. The three ~20 GB files are a
    /// download someone can absorb inside a request that stalls for a few
    /// minutes; 111 GB across four shards is not — it is most of a disk and the
    /// better part of an hour, started by a client that only misspelled which
    /// model it wanted. `xwen fetch` and the CLI one-shots still fetch it,
    /// because there the operator named it.
    ///
    /// Not a per-checkpoint policy knob and not read from the table's size
    /// string: it is spelled out here so that adding a big checkpoint is a
    /// decision someone makes rather than one they inherit.
    /// False on the three `qwen3` checkpoints for a different reason than the
    /// size one: nothing can RUN them yet, so a fetch triggered on their behalf
    /// would download 8 GB for a load that fails. Flipped to true by the arc
    /// that lands the `qwen3` layer stack.
    pub const fn auto_fetch(self) -> bool {
        match self {
            Model::Qwen27B | Model::Qwen35BA3B | Model::Qwen3827B => true,
            Model::Qwen35BA3BUncensored => false,
            Model::Qwen38FlashNext => false,
            Model::Qwen34B | Model::Qwen34BInstruct2507 | Model::ZImageTurboEncoder => false,
            // 32.9 GB, and nothing but `xwen image` can use it.
            Model::ZImageTurbo => false,
            // 17.5 and 33.1 GB, for `xwen encode-text` and `xwen image` alone.
            Model::QwenImage21Encoder | Model::QwenImage21 => false,
            // 23.4 GB, and a new architecture: fetched when an operator names it.
            Model::Flint => false,
            // 49.0 GB: listed and selectable when it is in the cache.
            Model::Qwen4_35BA3B => false,
        }
    }

    /// Whether the surfaces that MOVE cache state can run this checkpoint at
    /// all: `xwen serve` and `xwen batch`.
    ///
    /// False on the three `qwen3` checkpoints, which is the first time this
    /// seam has actually said no since it was kept for the purpose: that
    /// architecture is half-ported — its config and its weights load, its layer
    /// stack does not exist — so serve and batch refuse it rather than
    /// accepting a job they cannot finish. The two language models flip to true
    /// in the serve arc; `ZImageTurboEncoder` stays false permanently, because
    /// it is an encoder and generating from it would run its corrupt layer.
    ///
    /// True for every GGUF checkpoint, and has been since the
    /// qwen4exp cache images landed (2026-08-30): the QSA indexers' raw keys
    /// travel with the full-attention rows in a `HostFullKv` and the PLE conv
    /// window and n-gram history ride on their layer's snapshot entry, so a
    /// snapshot, a rewind, a page-out and a stored image all carry the whole
    /// conversation on qwen4exp exactly as they do on the DeltaNet trunk.
    ///
    /// Kept as a method rather than deleted because it is the question those
    /// surfaces actually ask, and the next architecture that arrives half-ported
    /// needs somewhere to say no. It is not a policy knob: a checkpoint answers
    /// false here only while some part of its state has no image.
    pub const fn servable(self) -> bool {
        self.not_servable_reason().is_none()
    }

    /// WHY this checkpoint cannot be RUN, in a clause that completes
    /// "…cannot be run: ", or `None` for one that can.
    ///
    /// [`Model::servable`] is derived from this rather than the other way
    /// round, so a checkpoint cannot be refused without saying why. The reasons
    /// are genuinely different and so is the operator's next move — one is a
    /// build away, the other is permanent and has a different command to
    /// reach for — and a single "not supported" would send them both nowhere.
    pub const fn not_servable_reason(self) -> Option<&'static str> {
        match self {
            Model::Qwen27B
            | Model::Qwen35BA3B
            | Model::Qwen35BA3BUncensored
            | Model::Qwen3827B
            | Model::Qwen38FlashNext
            | Model::Qwen4_35BA3B => None,
            // Every layer is softmax attention, and both kinds of cache it
            // holds (the full layers' rows, the sliding layers' rings) already
            // had snapshot, rewind, page-out and disk images.
            Model::Flint => None,
            // Servable since the qwen3 layer stack landed: every layer is full
            // attention, so a conversation's whole state is its KV rows and the
            // snapshot, rewind, page-out and disk-tier paths carry it with the
            // machinery they already had. What still gates them is
            // [`Model::auto_fetch`], which is about the download and not the
            // graph.
            Model::Qwen34B | Model::Qwen34BInstruct2507 => None,
            Model::ZImageTurboEncoder => Some(
                "it is an encode-only conditioning encoder, and its weights are not a \
                 faithful language model — layer 35's MLP arrives zero-filled in the \
                 Z-Image copy, which generation would run and encoding never reaches; use \
                 `xwen encode-text`",
            ),
            Model::ZImageTurbo => Some(
                "it is a text-to-image diffusion pipeline, not a language model; use \
                 `xwen image`",
            ),
            Model::QwenImage21Encoder => Some(
                "it is an encode-only conditioning encoder: the language model of a \
                 Qwen3-VL-8B whose LM head is untied, which this stack cannot generate \
                 through; use `xwen encode-text`",
            ),
            Model::QwenImage21 => Some(
                "it is an image generation and editing diffusion pipeline, not a language \
                 model; use `xwen image`",
            ),
        }
    }

    /// The one sentence every surface says when it is asked for a checkpoint it
    /// cannot run — `generate`, `chat`, `serve` and `batch` at startup, before a
    /// byte is downloaded, and the HTTP APIs as the body of a 400.
    ///
    /// Phrased for all of them, because they are refusing the same thing for the
    /// same reason and five wordings would be five things to keep true. It says
    /// "run" rather than "serve": the encoder is not a language model on any
    /// surface, and a message that only mentioned serving would read as though
    /// `xwen generate` were the way around it.
    pub fn not_servable_message(self) -> String {
        match self.not_servable_reason() {
            Some(reason) => format!("{} cannot be run: {reason}", self.full_name()),
            None => format!("{} can be run", self.full_name()),
        }
    }

    /// The checkpoint the cache-moving surfaces run when nothing named one:
    /// [`Model::default`] when they can run it, and otherwise the best one they
    /// can. Both `xwen serve` (no `--model`, no config `model`)
    /// and `xwen batch` (no `"model"` in the payload) resolve their zero-flag
    /// default through here, so the two cannot drift into answering with
    /// different checkpoints.
    ///
    /// Separate from `default` because the two answer different questions.
    /// `default` is "the best checkpoint here", which `xwen generate` and
    /// `xwen chat` run with no flags; this is "the best one a surface that moves
    /// cache state can run". Every registry checkpoint is servable as of
    /// 2026-08-30, so the two answer the same today and the fallback below is
    /// never taken — it is kept for the next architecture that arrives before
    /// its cache images do.
    ///
    /// The fallback is NAMED rather than derived from [`MODELS`], because that
    /// array's order is the one `/v1/models` prints in — a display order, not a
    /// preference order. Taking its first servable entry would hand the server
    /// the 27B, which decodes at a quarter of the 35B-A3B's rate: a silent
    /// regression for everyone already serving, dressed up as a derivation.
    pub fn default_servable() -> Model {
        let default = Model::default();
        if default.servable() {
            return default;
        }
        Model::Qwen35BA3B
    }

    /// Whether this checkpoint's graph can be drafted for at all — by its own
    /// sidecar or by anyone's.
    ///
    /// Distinct from [`Model::drafter_kind`] being `None`, which only says the
    /// release ships no sidecar; a checkpoint like that could still be handed a
    /// drafter GGUF of someone's own, and `--draft <path>` is the flag for it.
    /// This is about the TARGET side: Flash-Next has no drafter for its graph
    /// (D6), so no sidecar of any kind could be attached to it, and a run that
    /// asked for one is told so instead of being handed a file that will not
    /// load. Qwen4-35B-A3B runs the same graph and does have one: the head is
    /// loaded against its target's shapes, and nobody has loaded one against
    /// Flash-Next's.
    pub const fn supports_drafting(self) -> bool {
        match self {
            Model::Qwen27B | Model::Qwen35BA3B | Model::Qwen3827B | Model::Qwen4_35BA3B => true,
            Model::Qwen35BA3BUncensored => false,
            Model::Qwen38FlashNext => false,
            // No drafter of any kind exists for the qwen3 graph, and no release
            // ships one: there is nothing to attach and nothing to verify with.
            Model::Qwen34B
            | Model::Qwen34BInstruct2507
            | Model::ZImageTurboEncoder
            | Model::ZImageTurbo
            | Model::QwenImage21Encoder
            | Model::QwenImage21
            | Model::Flint => false,
        }
    }

    /// Whether a run that said nothing about drafting speculates on this
    /// checkpoint. Not whether it CAN (that is
    /// [`Model::supports_drafting`]) and not whether a sidecar exists (that is
    /// [`Model::drafter_kind`]) — only what silence means. An explicit
    /// `--draft official` (or the serve config's `draft.path`/`draft.enabled`)
    /// still attaches the sidecar where this is false, and `--no-draft` still
    /// declines it where this is true.
    ///
    /// True on the 27B and the 3.8-27B, whose drafted arms were measured well
    /// above plain at their fitted defaults — +46 to +52% and +44 to +45% on
    /// code — and stay there.
    ///
    /// False on the 35B-A3B since 2026-09-06. Two independent measurements that
    /// day read its drafted arm BELOW plain at every length: -8% at 1k tokens
    /// deepening to -37% at 16k, and -4% on a 256-token code prompt. The cause
    /// is not the drafter: the router gemv lifted PLAIN decode on this
    /// checkpoint by 10.3%, and the drafting defaults were fitted against the
    /// old plain level, so what used to be a +26 to +28% win is now a loss. The
    /// fitted floor and depth below are deliberately untouched — refitting them
    /// is the experiment that decides whether this arm goes back to true.
    /// See docs/decisions/speculative-decoding.md and docs/log.md, 2026-09-06.
    ///
    /// False on Qwen4-35B-A3B, on two readings of 2026-12-12 over the frozen
    /// wide set (code and chat at about 80, 4000 and 16,000 prompt tokens, 256
    /// tokens a reply, `p_min` 0.5, depth 3, never pausing). Greedy, the
    /// drafted arm was at or above plain on every valid prompt in two rounds
    /// of 18, +0.8% and +0.6% at worst, class medians +2.5 to +15.0%, and the
    /// default went on for a day on that. But a run that says nothing does
    /// not decode greedy. At the default sampling with thinking on (1.0 /
    /// 0.95 / 20) the same arm read below plain on 12 of 17 valid prompts,
    /// -14.5% at worst, its drafts accepted 48 to 71% of the time where greedy
    /// accepts 80% and up. With thinking off (0.7 / 0.80 / 20, presence
    /// penalty 1.5) short code read +11.9 to +29.2% and two of three short
    /// chat prompts -7.9% and -9.7%. The rule for on is every valid prompt at
    /// or above plain in both modes, so it is off, and `--draft official` is
    /// the opt-in. A pause margin of 1.0 does not rescue it
    /// ([`Model::draft_pause_margin_default`]).
    ///
    /// False for a checkpoint that cannot be drafted for at all, which has
    /// nothing for silence to turn on.
    pub const fn draft_default_on(self) -> bool {
        match self {
            Model::Qwen27B | Model::Qwen3827B => true,
            Model::Qwen35BA3B | Model::Qwen35BA3BUncensored => false,
            Model::Qwen38FlashNext => false,
            // Off until its drafted arm reads at or above plain on every prompt
            // at the default sampling, thinking on and off.
            Model::Qwen4_35BA3B => false,
            Model::Qwen34B
            | Model::Qwen34BInstruct2507
            | Model::ZImageTurboEncoder
            | Model::ZImageTurbo
            | Model::QwenImage21Encoder
            | Model::QwenImage21
            | Model::Flint => false,
        }
    }

    /// The one sentence every surface says when a run that asked for nothing
    /// decodes plain only because this checkpoint's default is off. It ships a
    /// drafter, so saying nothing would read as a missing sidecar.
    ///
    /// `opt_in` is the surface's own spelling of the flag that turns it on,
    /// because the CLI and a config file spell it differently and a line that
    /// named the wrong one would be worse than no line.
    pub fn draft_default_off_message(self, opt_in: &str) -> String {
        let why = match self {
            Model::Qwen4_35BA3B => {
                "it read below plain on most prompts at the default sampling on 2026-12-12"
            }
            _ => "it read below plain on 2026-09-06",
        };
        format!(
            "drafting is off by default on {} ({why}); {opt_in} to enable",
            self.full_name()
        )
    }

    /// The one sentence every surface says when a run asks a checkpoint that
    /// cannot be drafted for to draft.
    pub fn no_drafting_message(self) -> String {
        if self == Model::Qwen35BA3BUncensored {
            return format!(
                "{} has no validated drafter; decode plain with --no-draft",
                self.full_name()
            );
        }
        format!(
            "no drafter kind is supported for {} yet: its graph has no speculative verify \
             seam, so neither an official sidecar nor a drafter GGUF of your own can be \
             attached. Decode plain — drop the flag, or pass --no-draft",
            self.full_name()
        )
    }

    /// Human-readable download size of the drafter, for the fetch notice.
    pub const fn drafter_size(self) -> Option<&'static str> {
        match &self.checkpoint().drafter {
            Some(drafter) => Some(drafter.size),
            None => None,
        }
    }

    /// The checkpoint a full name selects, case-insensitively — the API's whole
    /// model vocabulary. Deliberately narrower than [`std::str::FromStr`]: the
    /// short aliases are a CLI convenience, and honoring them on the wire made
    /// one checkpoint answer to several ids.
    pub fn from_api_name(name: &str) -> Option<Self> {
        MODELS
            .into_iter()
            .find(|model| model.full_name().eq_ignore_ascii_case(name.trim()))
    }

    /// Which official checkpoint a GGUF is, from what the file says about
    /// itself: `general.name` first, then the file name, and `None` when
    /// neither identifies one.
    ///
    /// A name, not an architecture, because the architecture answers neither
    /// question it is asked here. It cannot tell the 3.6 and 3.8 dense releases
    /// apart — they share the graph and every hyperparameter — and it cannot
    /// tell an official checkpoint from someone's conversion of something else
    /// onto the same graph, which is the difference between reporting a served
    /// file under a checkpoint's name and reporting it under its own. The
    /// architecture only narrows the candidates.
    ///
    /// One rule for both sources: an exact full-name match, then a full name
    /// found INSIDE the name (case-insensitive). The substring form is what
    /// accepts the shapes real files take — `Qwen3.8-27B-Q8_0.gguf` with its
    /// quant suffix, `Qwen3.6-27B-Instruct` from a re-quantized conversion — and
    /// the requirement that a WHOLE checkpoint name appear is what keeps it
    /// honest. A looser rule was tried and refused: matching a bare release
    /// series ("3.6"/"3.8") identifies `My-Qwen3.6-14B-finetune.gguf` as the
    /// official 27B, and `MyMoE-3.6` as Qwen3.6-35B-A3B — and since the MoE
    /// architecture has exactly one candidate, that second one needs no
    /// ambiguity to go wrong. Both would answer an official name with weights
    /// nobody checked, which is the one thing this function exists to prevent.
    ///
    /// The two passes compare differently, and deliberately. The EXACT pass
    /// folds spaces to hyphens (`hyphenate`) so that the space spelling a GGUF
    /// carries — "Qwen3.8 Flash Next" — still names the checkpoint the repo and
    /// the API hyphenate. The SUBSTRING pass does not fold: it asks whether the
    /// name literally spells a checkpoint. Folding it too would make
    /// "Qwen3.6 27B MyFinetune" — a finetune that says whose 27B it started from
    /// and is not that checkpoint — identify as the official Qwen3.6-27B, which
    /// is the failure the whole-name requirement exists to prevent. A file whose
    /// name really is the checkpoint plus a suffix spells it with hyphens,
    /// because that is how the release spells it.
    ///
    /// The HauhauCS checkpoint also recognizes its upstream Qwen3.5 name; its
    /// API name follows xwen's 35B naming convention. A shorter name wholly
    /// contained in a longer match is the same occurrence, so the uncensored
    /// suffix does not also identify the base model. Separate occurrences
    /// naming different checkpoints remain ambiguous and identify as none.
    ///
    /// `general.name` is tried before the file name because it is what the
    /// converter wrote INTO the file about the model it holds, where a file name
    /// is only what somebody called the file. Both blessed checkpoints carry
    /// their exact full name there, so the substring pass is a courtesy to
    /// re-quantizers rather than something the shipped files need.
    ///
    /// Callers that need an answer regardless fall back to [`Arch::model`] and
    /// say so.
    pub fn identify(arch: Arch, general_name: Option<&str>, file: Option<&Path>) -> Option<Self> {
        // A safetensors checkpoint answers a different question, because it has
        // no name to read: see `identify_cached_dir`.
        if arch == Arch::Qwen3 {
            return file.and_then(Self::identify_cached_dir);
        }
        let candidates = || {
            MODELS
                .into_iter()
                .filter(|model| model.arch() == arch)
                .flat_map(|model| {
                    let upstream =
                        (model == Model::Qwen35BA3BUncensored).then_some(HAUHAU_35B_NAME);
                    std::iter::once((model, model.full_name()))
                        .chain(upstream.map(|name| (model, name)))
                })
        };
        // Only one candidate can match, or none does.
        let sole = |mut hits: Vec<Model>| -> Option<Model> {
            hits.sort_by_key(|model| model.full_name());
            hits.dedup();
            match hits.as_slice() {
                [only] => Some(*only),
                _ => None,
            }
        };
        let by_name = |name: &str| -> Option<Model> {
            let name = name.trim();
            if name.is_empty() {
                return None;
            }
            let folded = hyphenate(name);
            sole(
                candidates()
                    .filter(|(_, candidate)| hyphenate(candidate) == folded)
                    .map(|(model, _)| model)
                    .collect(),
            )
            .or_else(|| {
                let lowercase = name.to_ascii_lowercase();
                let hits: Vec<_> = candidates()
                    .flat_map(|(model, candidate)| {
                        lowercase
                            .match_indices(&candidate.to_ascii_lowercase())
                            .map(|(start, matched)| (model, start, start + matched.len()))
                            .collect::<Vec<_>>()
                    })
                    .collect();
                // A base name contained in a longer checkpoint name is one occurrence.
                // Separate occurrences still identify different checkpoints ambiguously.
                sole(
                    hits.iter()
                        .filter(|(_, start, end)| {
                            !hits.iter().any(|(_, other_start, other_end)| {
                                other_start <= start
                                    && other_end >= end
                                    && (other_start < start || other_end > end)
                            })
                        })
                        .map(|(model, _, _)| *model)
                        .collect(),
                )
            })
        };
        if let Some(model) = general_name.and_then(by_name) {
            return Some(model);
        }
        let stem = file.and_then(Path::file_stem)?.to_string_lossy();
        by_name(&stem)
    }

    /// Which official checkpoint a safetensors DIRECTORY is: the one whose own
    /// cached snapshot it IS, and otherwise none.
    ///
    /// The GGUF rule cannot be reused, because it reads a name and there is no
    /// name to read. A `config.json` says what the ARCHITECTURE is and (through
    /// `rope_theta`) which release, but it says nothing about whose weights sit
    /// beside it — and two of the three checkpoints on this architecture,
    /// `Qwen/Qwen3-4B` and the Z-Image text encoder, have byte-identical
    /// configs while shipping different weights (one of the encoder's shards is
    /// corrupt). A directory name is worse still: in the Hugging Face cache it
    /// is a commit hash, and anywhere else it is whatever somebody called the
    /// folder.
    ///
    /// So the only thing that can honestly say "these are the official
    /// weights" is provenance: this directory is the one the hub cache holds
    /// for that entry. Anything else identifies as nothing, runs under its own
    /// directory name as [`crate::Identity::Assumed`] — which is exactly the
    /// shape of the GGUF rule, for the same reason.
    ///
    /// Provenance is measured against the entry's REPO directory, not against
    /// whichever snapshot `refs/main` currently points at. A cache holds every
    /// commit it has ever fetched, and an older snapshot of `Qwen/Qwen3-4B` is
    /// still `Qwen/Qwen3-4B` — the ref only says which one is current. Matching
    /// the current snapshot alone made a perfectly good checkpoint identify as
    /// nothing the moment upstream pushed a README.
    ///
    /// Within a snapshot the SUBDIRECTORY has to match too, and that is what
    /// keeps the two theta-1e6 checkpoints apart from each other rather than
    /// merely apart from Instruct-2507: the Z-Image encoder is
    /// `snapshots/<commit>/text_encoder` and a Qwen3-4B checkpoint is
    /// `snapshots/<commit>` itself. They are in different repos as well, so
    /// this is belt and braces — but the config cannot tell them apart at all,
    /// and this is the only thing that can.
    ///
    /// `path` may be the directory or a file inside it (`ensure_model` hands
    /// back `config.json`), and only DIRECTORIES are canonicalized: the cache's
    /// files are symlinks into a shared `blobs/` store, so resolving one would
    /// compare the blob directory against itself for every entry.
    fn identify_cached_dir(path: &Path) -> Option<Model> {
        Self::identify_cached_dir_in(&hub_cache_root()?, path)
    }

    /// [`Model::identify_cached_dir`] against an explicit cache root — the same
    /// split as `cached_file_in` in this module's tests, and for the same
    /// reason: the rule is what matters and the environment variable it
    /// normally reads is not something a test may change out from under the
    /// threads it shares a process with.
    pub(crate) fn identify_cached_dir_in(root: &Path, path: &Path) -> Option<Model> {
        let dir = canonical_checkpoint_dir(path)?;
        MODELS
            .into_iter()
            .filter(|model| model.is_safetensors())
            .find(|model| model.is_cached_snapshot_in(root, &dir))
    }

    /// Whether `dir` — already canonicalized — is one of this entry's snapshots
    /// under the cache at `root`, at the subdirectory this entry's files live
    /// in.
    ///
    /// The last clause is not a formality: an interrupted download leaves the
    /// config and the index in place and the shards missing, and a directory
    /// like that is not the official weights however official its provenance.
    /// So every file the entry names has to be there before this says yes.
    fn is_cached_snapshot_in(self, root: &Path, dir: &Path) -> bool {
        let Some(snapshots) = self.cached_snapshots_dir_in(root) else {
            return false;
        };
        let Ok(within) = dir.strip_prefix(&snapshots) else {
            return false;
        };
        let mut parts = within.components();
        // The first component is the commit; whatever follows must be exactly
        // the subdirectory this checkpoint sits in — empty for the two language
        // models, `text_encoder` for the encoder.
        let Some(commit) = parts.next() else {
            return false;
        };
        if parts.as_path() != self.snapshot_subdir() {
            return false;
        }
        let snapshot = snapshots.join(commit);
        self.files().iter().all(|file| snapshot.join(file).exists())
    }

    /// This entry's `snapshots/` directory under the cache at `root`,
    /// canonicalized, or `None` when the repo has never been fetched there.
    fn cached_snapshots_dir_in(self, root: &Path) -> Option<PathBuf> {
        let repo = format!("models--{}", self.repo().replace('/', "--"));
        std::fs::canonicalize(root.join(repo).join("snapshots")).ok()
    }

    /// Where inside one snapshot this checkpoint's directory sits, derived from
    /// the config path the entry already lists rather than stated twice: empty
    /// for a repo whose files are at its root, `text_encoder` for the Z-Image
    /// encoder.
    fn snapshot_subdir(self) -> &'static Path {
        Path::new(self.file()).parent().unwrap_or(Path::new(""))
    }

    /// The deepest draft this checkpoint's drafter is asked for when the run did
    /// not pin `--draft-max`, or `None` for one that ships no sidecar.
    ///
    /// Per-checkpoint because the two kinds have opposite economics and read the
    /// same flag. A DFlash sidecar proposes its whole block in ONE forward, so
    /// widening it is nearly free and its structural ceiling (`block_size - 1`,
    /// 15 on both shipped sidecars) is the sensible ask. An MTP head pays a
    /// forward per step AND compounds k-1 of its own guesses into step k, so
    /// depth costs linearly and pays off geometrically less.
    ///
    /// The MTP arm is 4, FITTED 2026-08-15 (Stage C) rather than inherited:
    /// llama.cpp's default for this head is 3, and a 3x3 p_min-by-depth sweep on
    /// this machine had every depth-4 arm ahead of its depth-3 sibling, almost
    /// entirely on the chat fixture (+36.7 to +39.2% over plain against +27.5 to
    /// +32.9%) while code was a wash. The optimum is bracketed, not merely the
    /// grid edge: a follow-up probe at p_min 0.7 read 34.9 / 34.0 / 32.6 / 25.4
    /// mean-of-medians at depths 4 / 5 / 6 / 8, so it falls away on both sides.
    /// Depth 8 is where the auto-pause controller starts firing (34-80 rounds
    /// paused) and drafting stops paying at all — the ceiling is real and the
    /// controller finds it.
    ///
    /// Qwen4-35B-A3B's head is 3, fitted 2026-12-11 over depths 1 to 4 at
    /// floors 0.3, 0.5 and 0.7 with pausing off, and llama.cpp's default for a
    /// chain as well: code wants 3 (+30.1 to +32.6% of plain against +25.2 to
    /// +30.4% at depth 2 and +25.4 to +27.3% at 4) and depth 4 loses on chat at
    /// every floor. Its verify forward costs more per row than the dense
    /// 27B's, so the 3.8 arm's 4 does not transfer. That is why the depth is a
    /// field of the checkpoint's drafter and not a property of the kind.
    ///
    /// A default only. `--draft-max` and the serve config's `draft.max` override
    /// it, which is what lets a sweep explore depth without a rebuild — the
    /// reason this stopped being a constant inside the head.
    pub const fn draft_max_default(self) -> Option<usize> {
        match &self.checkpoint().drafter {
            Some(drafter) => Some(drafter.depth),
            None => None,
        }
    }

    /// How many positions this checkpoint's drafter is given when nothing says
    /// (`--draft-ctx`, the serve config's `draft.ctx`), which is also how far
    /// into a conversation speculation stays active.
    ///
    /// The two block and chain drafters of the 3.6 and 3.8 files keep the shared
    /// 8192: their proposal quality falls with depth and their planes are
    /// imaged per cache slot. The Qwen4 head is a trunk-flavour layer with the
    /// trunk's own indexer, so its default is the checkpoint's whole usable
    /// context and drafting never stops silently partway into a conversation.
    /// That costs 896 bytes a position up front (the indexer's raw and block
    /// keys, 640, and the rope table, 256), 0.23 GB at 262,144; the head's K and
    /// V, 2048 bytes a position, grow with the conversation and reach 0.54 GB
    /// only at the full context. The caller caps it at the target's context.
    pub fn draft_ctx_default(self) -> usize {
        match self.drafter_kind() {
            Some(DrafterKind::Qwen4Mtp) => self.usable_context(),
            Some(DrafterKind::Dflash | DrafterKind::Mtp) | None => crate::dflash::DEFAULT_DRAFT_CTX,
        }
    }

    /// The drafting confidence floor (`--draft-p-min`) this checkpoint decodes
    /// fastest at: a round stops proposing at the first drafter token whose
    /// full-vocab probability falls below it, so a higher floor drafts shorter
    /// at higher acceptance.
    ///
    /// The drafting checkpoints sit at different points on that trade, which is
    /// why this is per-model rather than one shipped constant. Fitted 2026-08-08
    /// by two independent 120-run sweeps (`scripts/retune-draft.ts`) that picked
    /// the same winner each time: 0.5 on the 27B — 37.2-37.3 tok/s
    /// mean-of-medians against 33.0-33.5 at 0.3, where the shorter drafts run
    /// 78-86% acceptance and the chat prompt stops auto-pausing altogether —
    /// and 0.3 on the 35B-A3B, whose cheaper target forward still profits from
    /// drafting deeper at lower acceptance. `pause_margin` was swept alongside
    /// and stayed a shared 1.0.
    ///
    /// 0.7 on the 3.8-27B, fitted 2026-08-15 (Stage C) crossed with depth. This
    /// is the WEAKEST-held of the three arms and should be read as such: across
    /// the 3x3 grid the floor moved the mean-of-medians by at most 1.8% at a
    /// fixed depth (33.5 / 33.2 / 33.8 at depth 4 for 0.3 / 0.5 / 0.7), where
    /// depth moved it by 12%. What the floor clearly does change is wasted work
    /// — acceptance at depth 4 runs 65.5% at 0.3 against 80.0% at 0.7 — which
    /// costs nothing measurable at batch 1 on this machine because the target
    /// forward dominates, but would matter anywhere the drafter competes for the
    /// same silicon. 0.7 won every comparison it was in; it did not win by much.
    ///
    /// `None` for a checkpoint that ships no sidecar: there was nothing to fit a
    /// floor with, and nothing that reads one.
    ///
    /// This is the default only: `--draft-p-min` and the serve config's
    /// `draft.p_min` override it as before.
    pub const fn draft_p_min_default(self) -> Option<f32> {
        match &self.checkpoint().drafter {
            Some(drafter) => Some(drafter.p_min),
            None => None,
        }
    }

    /// The auto-pause margin a checkpoint drafts under when nobody set one:
    /// speculation pauses while a drafted round costs more per committed token
    /// than a plain step times this, and 0 never pauses.
    ///
    /// 1.0 everywhere but Qwen4-35B-A3B, where on greedy runs the controller
    /// costs more than it saves and the margin is 0 (the registry entry has
    /// the readings, the sampled one included). A
    /// checkpoint that ships no sidecar takes the shared 1.0: only a custom
    /// `--draft` reaches this for one, and nothing was fitted for it.
    ///
    /// This is the default only: `--draft-pause-margin` and the serve config's
    /// `draft.pause_margin` override it for every checkpoint.
    pub const fn draft_pause_margin_default(self) -> f32 {
        match &self.checkpoint().drafter {
            Some(drafter) => drafter.pause_margin,
            None => SHARED_DRAFT_PAUSE_MARGIN,
        }
    }

    /// Bytes of KV cache one more token of context costs.
    ///
    /// Only the full-attention layers grow with context; the DeltaNet layers
    /// carry a fixed recurrent state instead, which is what
    /// [`Model::snapshot_bytes`] accounts for. K and V are stored f16, matching
    /// what `LayerCache::new` allocates.
    ///
    /// A qwen4exp checkpoint's full-attention layers carry a SECOND per-token
    /// plane: the QSA lightning indexer's raw keys, which have to be kept for
    /// every position because that is what the indexer scores. It is one MQA
    /// key head at 128, held f32 — 512 B/token/layer against the trunk's 2048,
    /// plus 128 for the derived block-key plane (one f32 key per 4 tokens) —
    /// so leaving it out would under-size an operator's context budget by
    /// nearly a quarter. The per-token figure comes from
    /// [`crate::qwen4exp::indexer::indexer_bytes_per_token`], the same function
    /// the allocation itself is sized with, rather than being restated here:
    /// the head count and the dtype are both easy to get wrong from the outside
    /// (4 query heads and the trunk's f16 would give 1024).
    pub const fn kv_bytes_per_token(self) -> usize {
        let g = &self.checkpoint().geometry;
        let trunk = g.n_kv_head * g.head_dim * 2 * 2;
        let indexer = match &g.extras {
            Some(extras) => crate::qwen4exp::indexer::indexer_bytes_per_token(
                extras.indexer_head_dim,
                extras.indexer_compress_ratio,
            ),
            None => 0,
        };
        g.full_attn_layers * (trunk + indexer)
    }

    /// Bytes of drafter KV cache one more token of context costs, when a
    /// drafter is attached, or `None` for a checkpoint with no sidecar to size.
    ///
    /// The two kinds differ in heads, head dim AND dtype, so neither figure is
    /// the other's with a different layer count. A DFlash sidecar has a geometry
    /// of its OWN — 8 KV heads at head_dim 128 — and stores its cache f32,
    /// because the drafter is tiny and the exactness keeps its export/import
    /// round trip free of rounding (see `DrafterImage`). An MTP head has no
    /// geometry of its own at all: it reuses the trunk's full-attention
    /// `LayerCache`, so it inherits the trunk's heads, head dim and f16 dtype,
    /// and is read off the same [`CacheGeometry`] the target's own
    /// [`Model::kv_bytes_per_token`] is read from rather than restated here.
    ///
    /// 40 KiB/token on the 27B's five DFlash layers, 48 on the 35B-A3B's six,
    /// and 4 KiB on the 3.8's single-layer MTP head — an order of magnitude
    /// cheaper to give context to than either block drafter. The Qwen4 head is
    /// one trunk attention layer's worth, indexer keys included: 2688 B/token.
    pub const fn draft_kv_bytes_per_token(self) -> Option<usize> {
        let checkpoint = self.checkpoint();
        let g = &checkpoint.geometry;
        match &checkpoint.drafter {
            Some(drafter) => Some(match drafter.kind {
                DrafterKind::Dflash => drafter.layers * 2 * 8 * 128 * 4,
                DrafterKind::Mtp => drafter.layers * g.n_kv_head * g.head_dim * 2 * 2,
                // The head's layer is a QSA layer, so it keeps the indexer's
                // keys beside K and V exactly as a trunk attention layer does.
                DrafterKind::Qwen4Mtp => {
                    drafter.layers * self.kv_bytes_per_token() / g.full_attn_layers
                }
            }),
            None => None,
        }
    }

    /// Which shape of drafter this checkpoint ships, or `None` for one that
    /// ships none. Asked before a sidecar is opened — the two kinds are loaded
    /// and driven by different code, and the file itself is the authority once
    /// it is open (an operator's own `--draft <path>` need not be this one).
    pub const fn drafter_kind(self) -> Option<DrafterKind> {
        match &self.checkpoint().drafter {
            Some(drafter) => Some(drafter.kind),
            None => None,
        }
    }

    /// Bytes one prefix-cache snapshot costs, whatever position it covers.
    ///
    /// A snapshot deep-copies every DeltaNet layer's recurrent state — the conv
    /// window over the fused qkv stream and the delta state — both f32. Unlike
    /// the KV rows this is a fixed cost per snapshot, not a per-token one: the
    /// recurrent state is the same size at position 10 as at position 100000.
    ///
    /// A qwen4exp checkpoint adds its PLE layer's dilated conv window to that —
    /// small beside the DeltaNet state, but state all the same, and a snapshot
    /// that skipped it would resume mid-n-gram. (The PLE block's two-id token
    /// history is state too, and at 8 bytes is not worth a term here.)
    pub const fn snapshot_bytes(self) -> usize {
        let g = &self.checkpoint().geometry;
        let conv_dim = (2 * g.linear_k_heads + g.linear_v_heads) * g.linear_head_dim;
        // Saturating because an architecture with no recurrent layers declares
        // no conv either (`conv_kernel` 0, as `qwen3` does), and `0 - 1` on a
        // usize is a panic rather than the zero the whole term multiplies out
        // to.
        let conv = g.conv_kernel.saturating_sub(1) * conv_dim * 4;
        let delta = g.linear_v_heads * g.linear_head_dim * g.linear_head_dim * 4;
        let ple = match &g.extras {
            Some(extras) => extras.ple_layers * extras.ple_conv_cols * extras.ple_conv_width * 4,
            None => 0,
        };
        // A sliding layer's ring is copied whole whatever position it covers.
        let rings = g.swa_layers * g.swa_window * g.n_kv_head * g.head_dim * 2 * 2;
        g.linear_layers * (conv + delta) + ple + rings
    }
}

/// The CLI's short alias for the checkpoint — what `--model` takes and what a
/// log line names it by. The APIs speak [`Model::full_name`] instead.
impl std::fmt::Display for Model {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Model::Qwen27B => "27b",
            Model::Qwen35BA3B => "35b",
            Model::Qwen35BA3BUncensored => "35b-uncensored",
            Model::Qwen3827B => "3.8-27b",
            Model::Qwen38FlashNext => "flash-next",
            Model::Qwen34B => "qwen3-4b",
            Model::Qwen34BInstruct2507 => "qwen3-4b-instruct-2507",
            Model::ZImageTurboEncoder => "zimage-turbo-encoder",
            Model::ZImageTurbo => "zimage-turbo",
            Model::QwenImage21Encoder => "qwen-image-2.1-encoder",
            Model::QwenImage21 => "qwen-image-2.1",
            Model::Flint => "flint",
            Model::Qwen4_35BA3B => "qwen4-35b",
        })
    }
}

/// The CLI spelling: the short aliases above, plus each checkpoint's full name,
/// so anything a `/v1/models` listing shows also works as a `--model`. The
/// bare `27b`/`35b` keep meaning the 3.6 checkpoints they always did.
impl std::str::FromStr for Model {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        if let Some(model) = Model::from_api_name(s) {
            return Ok(model);
        }
        let spelled = s.trim().to_ascii_lowercase();
        ALIASES
            .iter()
            .find(|(alias, _)| *alias == spelled)
            .map(|(_, model)| *model)
            .ok_or_else(|| format!("unknown model {spelled:?} (expected {})", alias_list()))
    }
}

/// Every short spelling [`Model`]'s `FromStr` answers to, lowercase. The first
/// one listed for a checkpoint is its canonical alias, the one `Display` writes.
/// `scripts/hf.ts` carries the same table for the bun scripts' `--model`, and a
/// test here reads that file so the two cannot drift.
pub const ALIASES: &[(&str, Model)] = &[
    ("27b", Model::Qwen27B),
    ("27", Model::Qwen27B),
    ("35b", Model::Qwen35BA3B),
    ("35", Model::Qwen35BA3B),
    ("35b-a3b", Model::Qwen35BA3B),
    ("35b-uncensored", Model::Qwen35BA3BUncensored),
    ("3.8-27b", Model::Qwen3827B),
    ("38", Model::Qwen3827B),
    ("3.8", Model::Qwen3827B),
    ("flash-next", Model::Qwen38FlashNext),
    ("3.8-flash-next", Model::Qwen38FlashNext),
    ("qwen3-4b", Model::Qwen34B),
    ("4b", Model::Qwen34B),
    ("qwen3-4b-instruct-2507", Model::Qwen34BInstruct2507),
    ("4b-instruct", Model::Qwen34BInstruct2507),
    ("zimage-turbo-encoder", Model::ZImageTurboEncoder),
    ("z-image-turbo-encoder", Model::ZImageTurboEncoder),
    ("zimage-turbo", Model::ZImageTurbo),
    ("z-image-turbo", Model::ZImageTurbo),
    ("qwen-image-2.1-encoder", Model::QwenImage21Encoder),
    ("qwen-image-2.1", Model::QwenImage21),
    ("flint", Model::Flint),
    ("qwen4-35b", Model::Qwen4_35BA3B),
    ("qwen4-35b-a3b", Model::Qwen4_35BA3B),
];

/// The aliases [`Model`]'s `FromStr` answers to, one per checkpoint, in
/// registry order: what an error lists when a `--model` value is no checkpoint.
fn alias_list() -> String {
    MODELS
        .iter()
        .map(|model| model.to_string())
        .collect::<Vec<_>>()
        .join(", ")
}

/// What `--model` (and `xwen serve`'s config `model` key) names: a registry
/// checkpoint by alias or full name, or a checkpoint on disk by path.
///
/// One value, read in that order. A name the registry knows is the registry's,
/// fetched into the Hugging Face cache on first use; anything else is a path,
/// and a path that does not exist is an error that says both readings failed,
/// because a typo in an alias and a typo in a path look the same from here. A
/// file or directory that happens to be NAMED like an alias is still reachable,
/// as `./27b`: the registry has no name with a path separator in it.
///
/// A path carries no registry entry with it. The checkpoint at the path says
/// what it is ([`crate::config::XwenConfig::identify`]), and nothing on the
/// command line can say otherwise.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelRef {
    Registry(Model),
    Path(PathBuf),
}

impl ModelRef {
    /// The registry checkpoint this names, when it names one.
    pub fn registry(&self) -> Option<Model> {
        match self {
            ModelRef::Registry(model) => Some(*model),
            ModelRef::Path(_) => None,
        }
    }

    /// The path this names, when it names one.
    pub fn path(&self) -> Option<&Path> {
        match self {
            ModelRef::Registry(_) => None,
            ModelRef::Path(path) => Some(path),
        }
    }
}

impl std::str::FromStr for ModelRef {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        if let Ok(model) = s.parse::<Model>() {
            return Ok(ModelRef::Registry(model));
        }
        let path = PathBuf::from(s);
        if path.exists() {
            return Ok(ModelRef::Path(path));
        }
        Err(format!(
            "{s:?} is not a checkpoint name (aliases: {}; full names work too) and no such file \
             or directory exists",
            alias_list()
        ))
    }
}

/// The form the EXACT name comparison in [`Model::identify`] runs in:
/// ASCII-lowercased, with spaces folded onto the hyphens the canonical spellings
/// use. Every checkpoint name is ASCII, and a file that spells one in another
/// case is still spelling it.
///
/// The space fold is what lets one entry answer to both of its spellings, which
/// Qwen3.8-Flash-Next needs: the repo and the API name hyphenate it, but the
/// GGUF's own `general.name` is "Qwen3.8 Flash Next". Only the whole-name
/// comparison folds — the substring pass stays literal, so a name that merely
/// mentions a checkpoint in prose ("Qwen3.6 27B MyFinetune") is not that
/// checkpoint. See [`Model::identify`] for why the two passes differ.
fn hyphenate(s: &str) -> String {
    s.trim()
        .chars()
        .map(|c| {
            if c == ' ' {
                '-'
            } else {
                c.to_ascii_lowercase()
            }
        })
        .collect()
}

/// The checkpoint directory `path` names, resolved through symlinks: `path`
/// itself when it is a directory, otherwise its parent.
///
/// The directory is what gets canonicalized, never the file. A Hugging Face
/// cache snapshot is a tree of real directories holding symlinks into a shared
/// `blobs/` store, so canonicalizing `snapshots/<commit>/config.json` yields a
/// path in `blobs/` whose parent is the same for every checkpoint in the cache.
pub fn canonical_checkpoint_dir(path: &Path) -> Option<PathBuf> {
    let dir = if path.is_dir() { path } else { path.parent()? };
    // A bare file name has an EMPTY parent, which is the working directory and
    // not "no directory": `--model config.json` from inside a cached snapshot
    // names that snapshot as much as its absolute path does.
    let dir = if dir.as_os_str().is_empty() {
        Path::new(".")
    } else {
        dir
    };
    std::fs::canonicalize(dir).ok()
}

/// The hub cache root, following the python tooling's precedence:
/// `$HF_HUB_CACHE` > `$HF_HOME/hub` > `~/.cache/huggingface/hub`.
/// (A superset of hf-hub's own `Cache::from_env`, which skips `HF_HUB_CACHE`.)
pub fn hub_cache_root() -> Option<PathBuf> {
    if let Some(cache) = std::env::var_os("HF_HUB_CACHE") {
        return Some(PathBuf::from(cache));
    }
    if let Some(home) = std::env::var_os("HF_HOME") {
        return Some(PathBuf::from(home).join("hub"));
    }
    let home = std::env::var_os("HOME")?;
    Some(PathBuf::from(home).join(".cache/huggingface/hub"))
}

fn cache() -> Option<Cache> {
    hub_cache_root().map(Cache::new)
}

/// The cached path of `file` in `repo` at the `main` ref, or `None` when it
/// is not present. Offline — never downloads.
pub fn cached_file(repo: &str, file: &str) -> Option<PathBuf> {
    cached_file_at(&hub_cache_root()?, repo, file)
}

/// [`cached_file`] against the cache at `root`. The ref is held to the rule
/// every other lookup holds it to ([`ref_commit`]): only a bare commit name
/// is ever joined onto a cache path.
fn cached_file_at(root: &Path, repo: &str, file: &str) -> Option<PathBuf> {
    cached_set_in(&repo_cache_dir(root, repo), &[file])?.pop()
}

/// The cached target GGUF for `model`, or `None`. Offline.
///
/// A split checkpoint is cached only when EVERY shard is: the path handed back
/// is the first shard's, and opening it would fail on the first missing sibling
/// — so a half-downloaded set has to read as a miss here, or the fetch that a
/// miss triggers would never run.
///
/// Every shard is looked up in the ONE snapshot `refs/main` names when the
/// lookup starts, read once: a set whose shards sit in two snapshots is not a
/// set the loader can open from the first shard's directory.
pub fn cached_model(model: Model) -> Option<PathBuf> {
    let repo_dir = repo_cache_dir(&hub_cache_root()?, model.repo());
    cached_set_in(&repo_dir, model.files())?.into_iter().next()
}

/// The hub's on-disk directory for `repo` under the cache at `root`.
fn repo_cache_dir(root: &Path, repo: &str) -> PathBuf {
    root.join(format!("models--{}", repo.replace('/', "--")))
}

/// Whether `name` can stand for a commit or a blob in the hub cache: a
/// non-empty run of ASCII letters and digits, which every commit hash and
/// every etag the hub serves is. Anything else (a trailing newline, a `/`, a
/// `..`) would name a path other than the one entry it stands for, so it is
/// never joined onto a cache path.
fn is_cache_name(name: &str) -> bool {
    !name.is_empty() && name.bytes().all(|b| b.is_ascii_alphanumeric())
}

/// The commit `refs/main` names, read verbatim as hf-hub reads it, or `None`
/// when the ref is absent or is not a bare commit name. A ref hf-hub could not
/// resolve either is a miss here too, never a value trimmed into one.
fn ref_commit(repo_dir: &Path) -> Option<String> {
    let commit = std::fs::read_to_string(repo_dir.join("refs/main")).ok()?;
    is_cache_name(&commit).then_some(commit)
}

/// Every one of `files` in the snapshot `refs/main` names, in order, or
/// `None` when any of them is missing there. The ref is read once, so the
/// answer is always one snapshot's.
fn cached_set_in(repo_dir: &Path, files: &[&str]) -> Option<Vec<PathBuf>> {
    let snapshot = repo_dir.join("snapshots").join(ref_commit(repo_dir)?);
    if files.is_empty() {
        return None;
    }
    files
        .iter()
        .map(|file| {
            let path = snapshot.join(relative_file(file)?);
            path.exists().then_some(path)
        })
        .collect()
}

/// `name` as a path relative to a snapshot root, or `None` when it would
/// leave the root (an absolute path, a `..`, a `.`) or names nothing.
fn relative_file(name: &str) -> Option<PathBuf> {
    let path = Path::new(name);
    let mut components = 0;
    for component in path.components() {
        match component {
            std::path::Component::Normal(_) => components += 1,
            _ => return None,
        }
    }
    (components > 0).then(|| path.to_path_buf())
}

/// The link hf-hub writes for a file at `rel` inside a snapshot: relative, up
/// from the pointer's directory to the repo directory, then into `blobs/`.
/// A snapshot root is two levels below the repo directory and every
/// subdirectory of `rel` adds one, so `config.json` gets `../../blobs/<etag>`
/// and `text_encoder/config.json` gets `../../../blobs/<etag>`.
fn pointer_target(rel: &Path, etag: &str) -> PathBuf {
    let mut target = PathBuf::new();
    for _ in 0..rel.components().count() + 1 {
        target.push("..");
    }
    target.join("blobs").join(etag)
}

/// `blobs/<etag>` under the canonical repo directory `repo_canon` when it is
/// a regular file reached without leaving that directory, else `None`. A
/// symlinked `blobs/` or a blob that is itself a link is refused: either can
/// point anywhere on the disk.
fn verified_blob(repo_canon: &Path, etag: &str) -> Option<PathBuf> {
    if !is_cache_name(etag) {
        return None;
    }
    let blobs = repo_canon.join("blobs");
    if std::fs::canonicalize(&blobs).ok()? != blobs {
        return None;
    }
    let blob = blobs.join(etag);
    std::fs::symlink_metadata(&blob)
        .ok()?
        .file_type()
        .is_file()
        .then_some(blob)
}

/// What [`link_pointer`] found at the destination.
#[derive(Debug, PartialEq, Eq)]
enum LinkOutcome {
    /// The pointer was written.
    Linked,
    /// A pointer resolving to the same blob was already there, written by
    /// another process or an earlier pass.
    AlreadyThere,
    /// Something else is at the destination, a file or a pointer that
    /// resolves somewhere; it is left alone.
    Occupied,
}

/// Write the pointer for `rel` in snapshot `commit` to `blob`, which must
/// come from [`verified_blob`] on the same `repo_canon`.
///
/// Every directory between the repo directory and the pointer is created one
/// component at a time and must be a real directory, so a symlinked
/// `snapshots/`, snapshot or subdirectory never carries the write outside the
/// repo. The link text is [`pointer_target`]'s, the form hf-hub writes, and
/// a link that does not then resolve to `blob` is removed and reported.
///
/// A dangling symlink at the destination is replaced. No lookup can read
/// through it, so nothing is lost, and no hub client leaves one behind on its
/// way to a good state: hf-hub and `huggingface_hub` both move the finished
/// blob into place before they write its pointer. Leaving it would block the
/// file for good, a retry meeting the same dead link every time. The new
/// pointer is written beside it and renamed over it, so a reader sees the old
/// link or the new one and never a gap.
fn link_pointer(repo_canon: &Path, commit: &str, rel: &Path, blob: &Path) -> Result<LinkOutcome> {
    ensure!(is_cache_name(commit), "{commit:?} is not a commit name");
    ensure!(
        relative_file(rel.to_str().unwrap_or_default()).is_some(),
        "{} is not a path inside a snapshot",
        rel.display()
    );
    let etag = blob
        .file_name()
        .and_then(|name| name.to_str())
        .context("blob path has no name")?;
    let mut dir = repo_canon.to_path_buf();
    let parents = Path::new("snapshots")
        .join(commit)
        .join(rel.parent().unwrap_or(Path::new("")));
    for component in parents.components() {
        dir.push(component);
        match std::fs::create_dir(&dir) {
            Ok(()) => {}
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(err) => {
                return Err(err).with_context(|| format!("creating {}", dir.display()));
            }
        }
        let kind = std::fs::symlink_metadata(&dir)
            .with_context(|| format!("inspecting {}", dir.display()))?
            .file_type();
        ensure!(
            kind.is_dir(),
            "{} is not a directory inside the cache",
            dir.display()
        );
    }
    let destination = dir.join(rel.file_name().context("empty file name")?);
    let resolves_to_blob =
        |path: &Path| std::fs::canonicalize(path).is_ok_and(|resolved| resolved == blob);
    match std::os::unix::fs::symlink(pointer_target(rel, etag), &destination) {
        Ok(()) if resolves_to_blob(&destination) => Ok(LinkOutcome::Linked),
        Ok(()) => {
            std::fs::remove_file(&destination).ok();
            anyhow::bail!(
                "{} did not resolve to {} once linked",
                destination.display(),
                blob.display()
            )
        }
        Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {
            if resolves_to_blob(&destination) {
                return Ok(LinkOutcome::AlreadyThere);
            }
            if !is_dangling_link(&destination) {
                return Ok(LinkOutcome::Occupied);
            }
            let name = destination
                .file_name()
                .and_then(|name| name.to_str())
                .context("empty file name")?;
            let staged = dir.join(format!(".{name}.{}.relink", std::process::id()));
            std::fs::remove_file(&staged).ok();
            std::os::unix::fs::symlink(pointer_target(rel, etag), &staged)
                .with_context(|| format!("linking {}", staged.display()))?;
            if let Err(err) = std::fs::rename(&staged, &destination) {
                std::fs::remove_file(&staged).ok();
                return Err(err)
                    .with_context(|| format!("replacing the dead link {}", destination.display()));
            }
            ensure!(
                resolves_to_blob(&destination),
                "{} did not resolve to {} once relinked",
                destination.display(),
                blob.display()
            );
            Ok(LinkOutcome::Linked)
        }
        Err(err) => Err(err).with_context(|| format!("linking {}", destination.display())),
    }
}

/// Whether `path` is a symlink whose target does not exist.
fn is_dangling_link(path: &Path) -> bool {
    let is_link = std::fs::symlink_metadata(path).is_ok_and(|meta| meta.file_type().is_symlink());
    is_link && std::fs::metadata(path).is_err_and(|err| err.kind() == std::io::ErrorKind::NotFound)
}

/// The cached drafter sidecar for `model`, or `None` — which is also the answer
/// for a checkpoint that ships none at all. Offline.
pub fn cached_drafter(model: Model) -> Option<PathBuf> {
    cached_file(model.repo(), model.drafter_file()?)
}

/// Idempotent ensure: the cached path when present (no network), otherwise a
/// progress-bar download into the hub cache. Honors `$HF_ENDPOINT` and a
/// `huggingface-cli login` token, like the python tooling.
///
/// Concurrent-safe: hf-hub guards each blob with a non-blocking flock and
/// gives up after ~5s, so a second process starting mid-download would error.
/// Instead of surfacing that, wait and re-check the cache — when the other
/// process finishes, its snapshot is our answer.
///
/// A miss is not a download yet. The hub cache keeps every file once under
/// `blobs/<etag>`, and a snapshot is a directory of links into it, so when
/// `refs/main` has moved to a commit whose snapshot lacks files that earlier
/// commits fetched, their bytes are usually still on disk. Every miss first
/// asks the hub which commit `main` is at and which blob the file is there,
/// and downloads only when that blob is not in `blobs/`. A file is never
/// downloaded whose blob is already cached under the etag the hub reports.
///
/// `refs/main` moves last ([`publish_commit`]): after the file is in the
/// commit's snapshot and every other cached file the hub vouches for at that
/// commit is linked beside it. When that cannot be established for a file of
/// the snapshot `refs/main` names now, the fetch is an error and the ref
/// stays put, so a fetch of one file never hides the rest of the repo from
/// the lookups. With one exception: a cached file whose bytes changed
/// upstream cannot be carried, the new commit's copy being a different blob.
/// The ref moves all the same, the fetch prints which files those are, and
/// the next lookup of one downloads it.
pub fn ensure_file(repo: &str, file: &str) -> Result<PathBuf> {
    if let Some(path) = cached_file(repo, file) {
        return Ok(path);
    }
    let cache = cache().context("cannot locate the Hugging Face cache (HOME is unset)")?;
    fetch_file(cache, std::env::var("HF_ENDPOINT").ok(), true, repo, file)
}

/// The network half of [`ensure_file`], against an explicit cache and
/// endpoint.
fn fetch_file(
    cache: Cache,
    endpoint: Option<String>,
    progress: bool,
    repo: &str,
    file: &str,
) -> Result<PathBuf> {
    let root = cache.path().clone();
    let repo_dir = repo_cache_dir(&root, repo);
    let cache_repo = cache.model(repo.to_string());
    let mut builder = ApiBuilder::from_cache(cache).with_progress(progress);
    if let Some(endpoint) = endpoint {
        builder = builder.with_endpoint(endpoint);
    }
    let api = builder
        .build()
        .context("building the Hugging Face client")?;
    let fetching = || format!("fetching {repo}/{file} into the Hugging Face cache");
    let mut waiting = false;
    loop {
        // The snapshot the lookups resolve before this fetch moves anything.
        let live = ref_commit(&repo_dir);
        // What `main` serves now. A hub that cannot answer this cannot serve
        // the file either, so its error is the fetch's.
        let meta = api
            .metadata(&api.model(repo.to_string()).url(file))
            .with_context(fetching)?;
        let commit = meta.commit_hash().to_string();
        // Every request from here on names the commit, never the branch: the
        // blob is filed under the etag of one response and must hold the
        // bytes of that same revision, whatever `main` does meanwhile.
        let downloaded = if !is_cache_name(&commit) {
            eprintln!(
                "xwen: the hub named {repo}'s revision {commit:?}, which is not a commit name; \
                 downloading {file} without reusing cached files"
            );
            api.model(repo.to_string()).get(file)
        } else if let Some(path) = adopt_cached_blob(&repo_dir, &commit, file, meta.etag()) {
            Ok(path)
        } else {
            let pinned = api.repo(hf_hub::Repo::with_revision(
                repo.to_string(),
                hf_hub::RepoType::Model,
                commit.clone(),
            ));
            // hf-hub records a ref under the revision it was asked for; the
            // cache keeps refs for branches only. One that was there before
            // this fetch is some other client's and stays.
            let commit_ref = repo_dir.join("refs").join(&commit);
            let was_there = commit_ref.symlink_metadata().is_ok();
            let fetched = pinned.get(file);
            if commit != "main" && !was_there {
                std::fs::remove_file(commit_ref).ok();
            }
            fetched
        };
        match downloaded {
            Ok(path) if is_cache_name(&commit) => {
                ensure!(
                    path.starts_with(repo_dir.join("snapshots").join(&commit)),
                    "{repo}/{file} was fetched at revision {commit} and landed at {}",
                    path.display()
                );
                publish_commit(
                    &cache_repo,
                    repo,
                    &repo_dir,
                    &commit,
                    live.as_deref(),
                    hub_etag_at(&api, repo, &commit),
                )?;
                return Ok(path);
            }
            Ok(path) => {
                // The unpinned download published its own commit.
                if let Some(now) = ref_commit(&repo_dir) {
                    let etag_at = hub_etag_at(&api, repo, &now);
                    carry_settled(repo, &repo_dir, &now, live.as_deref(), etag_at).with_context(
                        || {
                            format!(
                                "{file} is downloaded, and {repo}'s refs/main is at {now} \
                                 without them; run the command again, nothing is downloaded twice"
                            )
                        },
                    )?;
                }
                return Ok(path);
            }
            Err(hf_hub::api::sync::ApiError::LockAcquisition(_)) => {
                if !waiting {
                    eprintln!("xwen: another process is downloading {repo}/{file}; waiting for it");
                    waiting = true;
                }
                std::thread::sleep(std::time::Duration::from_secs(3));
                if let Some(path) = cached_file_at(&root, repo, file) {
                    return Ok(path);
                }
            }
            Err(err) => return Err(err).with_context(fetching),
        }
    }
}

/// Point `refs/main` at `commit`, once its snapshot holds every cached file
/// the hub vouches for there ([`carry_settled`]); `live` is the snapshot
/// the ref names until then. A carry that cannot be completed for a file of
/// `live`, or a ref that cannot be written, is an error and leaves the ref
/// where it was: the lookups keep resolving the snapshot they resolved
/// before, and what was fetched into `commit`'s snapshot is adopted, not
/// downloaded, by the next fetch.
fn publish_commit(
    cache_repo: &hf_hub::CacheRepo,
    repo: &str,
    repo_dir: &Path,
    commit: &str,
    live: Option<&str>,
    etag_at: impl FnMut(&str) -> std::result::Result<Option<String>, String>,
) -> Result<()> {
    carry_settled(repo, repo_dir, commit, live, etag_at).with_context(|| {
        format!(
            "{repo}'s refs/main was left where it was; run the command again, nothing is \
             downloaded twice"
        )
    })?;
    cache_repo
        .create_ref(commit)
        .with_context(|| format!("pointing {repo}'s refs/main at {commit}"))
}

/// The snapshot path of `file` at `commit` when the hub's `etag` for it is a
/// blob already in the cache, linked into that snapshot if it was not
/// already; `None` when the blob is absent or the link cannot be made, which
/// leaves the file to be downloaded.
fn adopt_cached_blob(repo_dir: &Path, commit: &str, file: &str, etag: &str) -> Option<PathBuf> {
    let repo_canon = std::fs::canonicalize(repo_dir).ok()?;
    let blob = verified_blob(&repo_canon, etag)?;
    let rel = relative_file(file)?;
    match link_pointer(&repo_canon, commit, &rel, &blob) {
        Ok(LinkOutcome::Linked | LinkOutcome::AlreadyThere) => {
            Some(repo_dir.join("snapshots").join(commit).join(rel))
        }
        Ok(LinkOutcome::Occupied) => None,
        Err(err) => {
            eprintln!("xwen: could not reuse the cached blob for {file}: {err:#}");
            None
        }
    }
}

/// What the hub says of one file at `commit`, for [`carry_into`]: its etag,
/// or `None` when the commit has no such file. Every question is pinned to
/// the commit, so a `main` that moves mid-carry cannot change the answers.
fn hub_etag_at(
    api: &hf_hub::api::sync::Api,
    repo: &str,
    commit: &str,
) -> impl FnMut(&str) -> std::result::Result<Option<String>, String> {
    let pinned = api.repo(hf_hub::Repo::with_revision(
        repo.to_string(),
        hf_hub::RepoType::Model,
        commit.to_string(),
    ));
    move |name| {
        let meta = match api.metadata(&pinned.url(name)) {
            Ok(meta) => meta,
            Err(hf_hub::api::sync::ApiError::RequestError(err))
                if matches!(*err, ureq::Error::StatusCode(404)) =>
            {
                return Ok(None);
            }
            Err(err) => return Err(err.to_string()),
        };
        if meta.commit_hash() != commit {
            return Err(format!(
                "the hub answered for {:?}, not {commit}",
                meta.commit_hash()
            ));
        }
        Ok(Some(meta.etag().to_string()))
    }
}

/// [`carry_into`] until nothing is left unanswered: a pass that could not
/// establish some file is run once more. What is still unestablished after
/// that is an error naming the first file when it is a file of `live`, the
/// snapshot the lookups resolve now, and a printed line when only an older
/// snapshot holds it: the lookups could not find that one before the fetch
/// either. A snapshot is only fit to be the one `refs/main` names when this
/// returns `Ok`.
fn carry_settled(
    repo: &str,
    repo_dir: &Path,
    commit: &str,
    live: Option<&str>,
    mut etag_at: impl FnMut(&str) -> std::result::Result<Option<String>, String>,
) -> Result<()> {
    let mut report = carry_into(repo_dir, commit, live, &mut etag_at);
    let mut carried = report.carried.len();
    if !report.failed.is_empty() || !report.unchecked.is_empty() {
        report = carry_into(repo_dir, commit, live, &mut etag_at);
        carried += report.carried.len();
    }
    if carried > 0 {
        eprintln!(
            "xwen: {carried} cached file(s) of {repo} are unchanged at revision {commit} and \
             were kept"
        );
    }
    if !report.changed.is_empty() {
        eprintln!(
            "xwen: {} cached file(s) of {repo} changed upstream at revision {commit} and will \
             be downloaded again when next used: {}",
            report.changed.len(),
            report.changed.join(", ")
        );
    }
    if let Some((name, err)) = report.unchecked.first() {
        eprintln!(
            "xwen: {} file(s) from older snapshots of {repo} were not checked against revision \
             {commit} and stay where they are (first: {name}: {err})",
            report.unchecked.len()
        );
    }
    if let Some((name, err)) = report.failed.first() {
        anyhow::bail!(
            "could not check {} cached file(s) of {repo} against revision {commit} \
             (first: {name}: {err})",
            report.failed.len()
        );
    }
    Ok(())
}

/// What one [`carry_into`] pass did.
#[derive(Debug, Default)]
struct CarryReport {
    /// Files linked into the snapshot, or found already linked to the right
    /// blob, sorted.
    carried: Vec<String>,
    /// Files of the live snapshot whose blob at the commit could not be
    /// established or linked, with the reason.
    failed: Vec<(String, String)>,
    /// The same for files that only older snapshots hold.
    unchecked: Vec<(String, String)>,
    /// Files of the live snapshot that are another blob at the commit, one
    /// the cache does not have, sorted. They are left out of the snapshot.
    changed: Vec<String>,
}

/// Link into snapshot `commit` every file that some other snapshot of the
/// repo points to, that `commit` lacks, and whose blob at `commit` is
/// already in `blobs/`.
///
/// `etag_at` answers with the blob a file is at `commit`, or `None` when the
/// commit has no such file, which leaves it out. The other snapshots
/// only supply the candidate names: what is linked is the blob the answer
/// names, verified on disk, so nothing is linked on the strength of a name or
/// an old pointer alone, and a file that changed is left missing for the next
/// lookup to download. Best-effort: a failed question or link is recorded in
/// the report and the pass continues. So is a destination that came to
/// hold something else while the pass ran; a dangling pointer there is
/// replaced ([`link_pointer`]).
///
/// `live` is the snapshot `refs/main` names, when it names one other than
/// `commit`. Its files are the ones the lookups can find now, so the report
/// keeps what went wrong with them apart from the rest.
fn carry_into(
    repo_dir: &Path,
    commit: &str,
    live: Option<&str>,
    mut etag_at: impl FnMut(&str) -> std::result::Result<Option<String>, String>,
) -> CarryReport {
    let mut report = CarryReport::default();
    let Ok(repo_canon) = std::fs::canonicalize(repo_dir) else {
        return report;
    };
    if !is_cache_name(commit) {
        return report;
    }
    let snapshots = repo_canon.join("snapshots");
    let target = snapshots.join(commit);
    let live_files: std::collections::HashSet<String> = live
        .filter(|live| *live != commit && is_cache_name(live))
        .map(|live| snapshot_pointers(&snapshots.join(live)))
        .unwrap_or_default()
        .into_iter()
        .collect();
    for name in carry_candidates(&snapshots, commit) {
        let Some(rel) = relative_file(&name) else {
            continue;
        };
        if target.join(&rel).exists() {
            continue;
        }
        let is_live = live_files.contains(&name);
        let mut fail = |report: &mut CarryReport, name: String, why: String| {
            if is_live {
                report.failed.push((name, why));
            } else {
                report.unchecked.push((name, why));
            }
        };
        let etag = match etag_at(&name) {
            Ok(Some(etag)) => etag,
            Ok(None) => continue,
            Err(err) => {
                fail(&mut report, name, err);
                continue;
            }
        };
        let Some(blob) = verified_blob(&repo_canon, &etag) else {
            if is_live {
                report.changed.push(name);
            }
            continue;
        };
        match link_pointer(&repo_canon, commit, &rel, &blob) {
            Ok(LinkOutcome::Linked | LinkOutcome::AlreadyThere) => report.carried.push(name),
            Ok(LinkOutcome::Occupied) => fail(
                &mut report,
                name,
                format!(
                    "{} holds something other than its pointer; remove it",
                    target.join(&rel).display()
                ),
            ),
            Err(err) => fail(&mut report, name, format!("{err:#}")),
        }
    }
    report.carried.sort();
    report.changed.sort();
    report
}

/// The names, relative to a snapshot root and `/`-separated, of every
/// pointer in every snapshot under `snapshots` other than `commit`, sorted
/// and deduplicated. A pointer is a symlink; a plain file in a snapshot was
/// not put there by a hub client. Symlinked directories are not descended,
/// and a snapshot whose name is not a commit name is skipped.
fn carry_candidates(snapshots: &Path, commit: &str) -> Vec<String> {
    let mut names = Vec::new();
    let Ok(entries) = std::fs::read_dir(snapshots) else {
        return names;
    };
    for entry in entries.flatten() {
        let Some(snapshot) = entry.file_name().to_str().map(str::to_string) else {
            continue;
        };
        if snapshot == commit
            || !is_cache_name(&snapshot)
            || !entry.file_type().is_ok_and(|kind| kind.is_dir())
        {
            continue;
        }
        names.extend(snapshot_pointers(&entry.path()));
    }
    names.sort();
    names.dedup();
    names
}

/// The name of every pointer under one snapshot directory, relative to it
/// and `/`-separated, in no order.
fn snapshot_pointers(root: &Path) -> Vec<String> {
    let mut names = Vec::new();
    let mut pending = vec![PathBuf::new()];
    while let Some(rel_dir) = pending.pop() {
        let Ok(entries) = std::fs::read_dir(root.join(&rel_dir)) else {
            continue;
        };
        for entry in entries.flatten() {
            let rel = rel_dir.join(entry.file_name());
            let Ok(kind) = entry.file_type() else {
                continue;
            };
            if kind.is_dir() {
                pending.push(rel);
            } else if kind.is_symlink()
                && let Some(name) = rel.to_str()
            {
                names.push(name.to_string());
            }
        }
    }
    names
}

/// The target GGUF for `model`, downloaded on first use — every shard of it for
/// a split checkpoint, since the loader needs the whole set beside the first
/// shard it is handed. The path returned is that first shard's.
///
/// Every shard comes from the one snapshot `refs/main` names once the fetches
/// are done. A fetch can move the ref, so the set is re-resolved after them
/// and fetched again (each shard already cached at the new commit being a
/// link, not a download) until one snapshot holds all of it.
pub fn ensure_model(model: Model) -> Result<PathBuf> {
    ensure!(
        !model.files().is_empty(),
        "checkpoint table lists no file for this model"
    );
    let root = hub_cache_root().context("cannot locate the Hugging Face cache (HOME is unset)")?;
    let repo_dir = repo_cache_dir(&root, model.repo());
    const ATTEMPTS: usize = 3;
    for _ in 0..ATTEMPTS {
        for file in model.files() {
            ensure_file(model.repo(), file)?;
        }
        if let Some(set) = cached_set_in(&repo_dir, model.files()) {
            return Ok(set.into_iter().next().expect("the set is not empty"));
        }
    }
    anyhow::bail!(
        "{}'s revision kept moving while its files were fetched; run the command again",
        model.repo()
    )
}

/// The drafter sidecar for `model`, downloaded on first use, or `None` for a
/// checkpoint that ships none — which is not an error anywhere: it decodes
/// plain.
pub fn ensure_drafter(model: Model) -> Result<Option<PathBuf>> {
    match model.drafter_file() {
        Some(file) => ensure_file(model.repo(), file).map(Some),
        None => Ok(None),
    }
}

/// Download one LoRA into the configured directory, returning its final path.
/// A source is either a direct HTTPS URL ending in `.safetensors` or a
/// Hugging Face `owner/repository` containing exactly one root-level adapter.
/// Existing files are returned without contacting the network.
pub fn ensure_lora(source: &str, directory: &Path) -> Result<PathBuf> {
    ensure!(!source.is_empty(), "LoRA source must not be empty");
    std::fs::create_dir_all(directory)
        .with_context(|| format!("creating LoRA directory {}", directory.display()))?;

    if source.starts_with("https://") {
        let url = url::Url::parse(source).context("parsing LoRA URL")?;
        ensure!(url.scheme() == "https", "LoRA URL must use HTTPS");
        let filename = url
            .path_segments()
            .and_then(|segments| segments.last())
            .filter(|name| !name.is_empty())
            .context("LoRA URL has no filename")?;
        validate_lora_filename(filename)?;
        let destination = directory.join(filename);
        if destination.is_file() {
            crate::zimage::lora::validate_file(&destination)
                .with_context(|| format!("validating existing LoRA {filename}"))?;
            return Ok(destination);
        }
        return download_lora_url(source, &destination);
    }

    let mut parts = source.split('/');
    let owner = parts.next().unwrap_or_default();
    let repo = parts.next().unwrap_or_default();
    ensure!(
        parts.next().is_none() && !owner.is_empty() && !repo.is_empty(),
        "LoRA source must be an HTTPS URL or a Hugging Face owner/repository identifier"
    );

    let cache = cache().context("cannot locate the Hugging Face cache (HOME is unset)")?;
    let mut builder = ApiBuilder::from_cache(cache).with_progress(true);
    if let Ok(endpoint) = std::env::var("HF_ENDPOINT") {
        builder = builder.with_endpoint(endpoint);
    }
    let api = builder
        .build()
        .context("building the Hugging Face client")?;
    let repo_id = format!("{owner}/{repo}");
    let files = api
        .model(repo_id.clone())
        .info()
        .with_context(|| format!("looking up Hugging Face repository {repo_id}"))?
        .siblings
        .into_iter()
        .map(|file| file.rfilename)
        .filter(|file| Path::new(file).parent() == Some(Path::new("")))
        .filter(|file| file.ends_with(".safetensors"))
        .collect::<Vec<_>>();
    ensure!(
        files.len() == 1,
        "Hugging Face repository {repo_id} must contain exactly one root-level .safetensors file (found {})",
        files.len()
    );
    let filename = &files[0];
    validate_lora_filename(filename)?;
    let destination = directory.join(filename);
    if destination.is_file() {
        crate::zimage::lora::validate_file(&destination)
            .with_context(|| format!("validating existing LoRA {filename}"))?;
        return Ok(destination);
    }
    ensure_file(&repo_id, filename).map(|cached| {
        if destination.exists() {
            std::fs::remove_file(&destination).ok();
        }
        std::os::unix::fs::symlink(cached, &destination)
            .with_context(|| format!("linking LoRA into {}", destination.display()))
            .map(|_| destination.clone())
    })??;
    if let Err(error) = crate::zimage::lora::validate_file(&destination) {
        std::fs::remove_file(&destination).ok();
        return Err(error).with_context(|| format!("validating downloaded LoRA {filename}"));
    }
    Ok(destination)
}

fn validate_lora_filename(filename: &str) -> Result<()> {
    ensure!(
        filename.ends_with(".safetensors"),
        "LoRA filename must end in .safetensors"
    );
    ensure!(
        Path::new(filename)
            .file_name()
            .and_then(|name| name.to_str())
            == Some(filename),
        "LoRA filename must not contain directories"
    );
    Ok(())
}

fn download_lora_url(source: &str, destination: &Path) -> Result<PathBuf> {
    if destination.is_file() {
        return Ok(destination.to_path_buf());
    }
    let temporary = destination.with_extension("safetensors.part");
    let result = (|| -> Result<()> {
        let mut response = ureq::get(source)
            .call()
            .with_context(|| format!("downloading LoRA from {source}"))?;
        let mut output = std::fs::File::create(&temporary)
            .with_context(|| format!("creating {}", temporary.display()))?;
        std::io::copy(&mut response.body_mut().as_reader(), &mut output)
            .with_context(|| format!("writing {}", temporary.display()))?;
        output.sync_all().context("flushing downloaded LoRA")?;
        std::fs::rename(&temporary, destination)
            .with_context(|| format!("installing {}", destination.display()))?;
        if let Err(error) = crate::zimage::lora::validate_file(destination) {
            std::fs::remove_file(destination).ok();
            return Err(error).with_context(|| format!("validating downloaded LoRA {source}"));
        }
        Ok(())
    })();
    if result.is_err() {
        std::fs::remove_file(&temporary).ok();
    }
    result.map(|_| destination.to_path_buf())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    /// The alias table is what `Display` and the bun scripts both lean on: every
    /// checkpoint's canonical alias is its first entry, and `scripts/hf.ts` spells
    /// every alias and every full name, so a script's `--model` takes what the
    /// binary's does.
    #[test]
    fn the_alias_table_matches_display_and_the_scripts() {
        for model in MODELS {
            let first = ALIASES.iter().find(|(_, m)| *m == model).unwrap().0;
            assert_eq!(first, model.to_string(), "{model:?}");
        }
        let script =
            std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("scripts/hf.ts"))
                .unwrap();
        let table = script
            .split("export const SPELLINGS")
            .nth(1)
            .and_then(|rest| rest.split("};").next())
            .expect("scripts/hf.ts declares SPELLINGS");
        for (alias, model) in ALIASES {
            let row = format!("\"{alias}\": \"{model}\"");
            assert!(table.contains(&row), "scripts/hf.ts SPELLINGS lacks {row}");
        }
        for model in MODELS {
            let row = format!(
                "\"{}\": \"{model}\"",
                model.full_name().to_ascii_lowercase()
            );
            assert!(table.contains(&row), "scripts/hf.ts SPELLINGS lacks {row}");
        }
    }

    /// A bare file name names its own directory: its parent is empty, which is
    /// the working directory, and identity by provenance has to see that
    /// directory or a run started inside a cached snapshot identifies as nothing.
    #[test]
    fn a_bare_file_name_resolves_to_the_working_directory() {
        let here = std::fs::canonicalize(".").unwrap();
        assert_eq!(
            canonical_checkpoint_dir(Path::new("Cargo.toml")),
            Some(here.clone())
        );
        assert_eq!(
            canonical_checkpoint_dir(Path::new("./Cargo.toml")),
            Some(here)
        );
    }

    /// `--model` reads a value as a registry name first and a path second, and
    /// a value that is neither fails saying so for both readings, because a
    /// typo in an alias and a typo in a path are the same string from here.
    #[test]
    fn a_model_ref_is_a_name_first_and_a_path_second() {
        for model in MODELS {
            assert_eq!(
                model.to_string().parse::<ModelRef>().unwrap(),
                ModelRef::Registry(model),
                "the alias"
            );
            assert_eq!(
                model.full_name().parse::<ModelRef>().unwrap(),
                ModelRef::Registry(model),
                "the full name"
            );
        }

        // A directory named like an alias is the alias bare and the directory
        // behind a path separator, which no registry name contains.
        let dir = scratch("model_ref");
        let shadow = dir.join("27b");
        std::fs::create_dir_all(&shadow).unwrap();
        let spelled = shadow.to_string_lossy().to_string();
        assert_eq!(
            spelled.parse::<ModelRef>().unwrap(),
            ModelRef::Path(shadow.clone())
        );
        assert_eq!(spelled.parse::<ModelRef>().unwrap().registry(), None);
        assert_eq!(
            "27b".parse::<ModelRef>().unwrap(),
            ModelRef::Registry(Model::Qwen27B)
        );

        let missing = dir.join("no-such.gguf").to_string_lossy().to_string();
        let err = missing.parse::<ModelRef>().unwrap_err();
        assert!(err.contains("not a checkpoint name"), "{err}");
        assert!(err.contains("no such file or directory"), "{err}");
        for model in MODELS {
            assert!(err.contains(&model.to_string()), "{err} omits {model}");
        }
    }

    #[test]
    fn uncensored_registry_and_identity() {
        let model = Model::Qwen35BA3BUncensored;
        assert_eq!(model.full_name().parse::<Model>().unwrap(), model);
        assert_eq!("35b-uncensored".parse::<Model>().unwrap(), model);
        assert_eq!(Model::from_api_name("35b-uncensored"), None);
        assert!(!model.auto_fetch());
        assert!(model.servable());
        assert!(!model.supports_drafting());
        assert!(!model.draft_default_on());
        assert_eq!(model.drafter_file(), None);
        assert_eq!(model.arch(), Arch::Moe);
        assert_eq!(
            model.kv_bytes_per_token(),
            Model::Qwen35BA3B.kv_bytes_per_token()
        );
        for name in [
            HAUHAU_35B_NAME,
            model.full_name(),
            model.file(),
            "Qwen3.6-35B-A3B-uncensored-Q4_K_M",
        ] {
            assert_eq!(
                Model::identify(Arch::Moe, Some(name), None),
                Some(model),
                "{name}"
            );
            let file = if name.ends_with(".gguf") {
                name.to_string()
            } else {
                format!("{name}.gguf")
            };
            assert_eq!(
                Model::identify(Arch::Moe, None, Some(Path::new(&file))),
                Some(model),
                "{name}"
            );
        }
        assert_eq!(
            Model::identify(Arch::Moe, Some("Qwen3.6-35B-A3B-Q4_K_M"), None),
            Some(Model::Qwen35BA3B)
        );
        for name in [
            "Qwen3.6-35B-A3B-uncensored + Qwen3.6-35B-A3B",
            "Qwen3.6-35B-A3B + Qwen3.6-35B-A3B-uncensored",
            "Qwen3.5-35B-A3B-Uncensored-HauhauCS-Aggressive + Qwen3.6-35B-A3B",
        ] {
            assert_eq!(Model::identify(Arch::Moe, Some(name), None), None, "{name}");
        }
        assert_eq!(
            Model::identify(Arch::Dense, Some(HAUHAU_35B_NAME), None),
            None
        );
    }

    /// Offline lookup against an explicit cache root — the same call
    /// `cached_file` makes, minus the env-derived root.
    fn cached_file_in(root: &Path, repo: &str, file: &str) -> Option<PathBuf> {
        cached_file_at(root, repo, file)
    }

    /// The cache figures, spelled out so a typo in the geometry table is a test
    /// failure rather than a wrong number in an operator's config file.
    ///
    /// Both are derived per the architecture cheat sheet in CLAUDE.md: KV rows
    /// are f16 over the full-attention layers only, and a snapshot is f32 conv
    /// window plus f32 delta state over the DeltaNet layers.
    #[test]
    fn the_cache_figures_match_each_checkpoints_geometry() {
        // 10 full-attn layers x 2 KV heads x 256 head_dim x (K and V) x 2 bytes.
        assert_eq!(Model::Qwen35BA3B.kv_bytes_per_token(), 20 * 1024);
        // 16 x 4 x 256 x 2 x 2.
        assert_eq!(Model::Qwen27B.kv_bytes_per_token(), 64 * 1024);

        // 30 DeltaNet layers x (3 x 8192 conv + 32 x 128 x 128 delta) x 4 bytes.
        assert_eq!(Model::Qwen35BA3B.snapshot_bytes(), 65_863_680);
        // 48 x (3 x 10240 conv + 48 x 128 x 128 delta) x 4 bytes.
        assert_eq!(Model::Qwen27B.snapshot_bytes(), 156_893_184);

        // The 27B is the expensive one on both axes among the qwen35 pair,
        // which is what the sizing prose that quotes a worst case has to be
        // read against.
        assert!(Model::Qwen27B.kv_bytes_per_token() > Model::Qwen35BA3B.kv_bytes_per_token());
        assert!(Model::Qwen27B.snapshot_bytes() > Model::Qwen35BA3B.snapshot_bytes());

        // Flint: only its 14 full layers grow, 4 KV heads x 128 x 2 x 2 each;
        // its 35 sliding layers are 513-slot rings at the same width, copied
        // whole into every snapshot.
        assert_eq!(Model::Flint.kv_bytes_per_token(), 14 * 4 * 128 * 2 * 2);
        assert_eq!(Model::Flint.snapshot_bytes(), 35 * 513 * 4 * 128 * 2 * 2);
    }

    /// The qwen4exp checkpoint's figures, which carry two terms no other
    /// checkpoint has.
    ///
    /// The indexer term is asserted against the function the ALLOCATION is
    /// sized with, not against a formula restated here. A restated formula is
    /// how this figure was wrong in the first place — it read the 4 query heads
    /// and the trunk's f16 off the table and got 1024 B/token/layer for a plane
    /// that is one MQA head at f32, four times over.
    #[test]
    fn the_qwen4exp_figures_count_its_indexer_and_ple_state() {
        use crate::qwen4exp::indexer::indexer_bytes_per_token;

        // 12 full-attn layers x (2 KV heads x 256 head_dim x K-and-V x 2 bytes
        // f16 = 2048, plus the indexer's one 128-wide f32 key row = 512, plus
        // that row's share of the block-key plane, 512 / ratio 4 = 128).
        assert_eq!(Model::Qwen38FlashNext.kv_bytes_per_token(), 12 * 2688);
        let trunk_only = 12 * 2 * 256 * 2 * 2;
        assert_eq!(
            Model::Qwen38FlashNext.kv_bytes_per_token(),
            trunk_only + 12 * indexer_bytes_per_token(128, 4)
        );
        // Over a quarter more than the trunk's rows, not a rounding error:
        // dropping it would under-size a context budget by almost a quarter.
        assert_eq!(indexer_bytes_per_token(128, 4), 640);
        assert_eq!(
            trunk_only * 21 / 16,
            Model::Qwen38FlashNext.kv_bytes_per_token()
        );

        // 36 DeltaNet layers x (3 x 10240 conv + 48 x 128 x 128 delta) x 4
        // bytes, plus one PLE layer's 9 x 10240 conv window at f32.
        let delta_net = 36 * (3 * 10240 + 48 * 128 * 128) * 4;
        assert_eq!(
            Model::Qwen38FlashNext.snapshot_bytes(),
            delta_net + 9 * 10240 * 4
        );
        assert_eq!(Model::Qwen38FlashNext.snapshot_bytes(), 118_038_528);

        // Qwen4-35B-A3B is the same graph at 10 full-attention layers and 30
        // DeltaNet layers of 32 V-heads over a conv width of 8192.
        assert_eq!(Model::Qwen4_35BA3B.kv_bytes_per_token(), 10 * 2688);
        assert_eq!(
            Model::Qwen4_35BA3B.snapshot_bytes(),
            30 * (3 * 8192 + 32 * 128 * 128) * 4 + 9 * 8192 * 4
        );
    }

    /// The second qwen4exp checkpoint is registered beside the first, on the
    /// same gates, and is told apart from it by the name its file carries: the
    /// architecture alone names Flash-Next (`Arch::model`), so a Qwen4 file
    /// that lost its name would run as an assumed Flash-Next, never the
    /// reverse.
    #[test]
    fn only_the_qwen4_checkpoint_runs_short_of_its_trained_context() {
        for model in MODELS {
            if model == Model::Qwen4_35BA3B {
                continue;
            }
            assert_eq!(model.usable_context(), model.trained_context(), "{model}");
            assert_eq!(model.context_cap_reason(), None, "{model}");
        }
        let m = Model::Qwen4_35BA3B;
        assert_eq!(m.trained_context(), 1_048_576);
        assert_eq!(m.usable_context(), 262_144);
        let reason = m.context_cap_reason().unwrap();
        assert!(
            reason.contains("262144") && reason.contains("verified"),
            "{reason}"
        );

        assert_eq!(
            Model::by_qwen4exp_vocab_family(VocabFamily::Qwen4),
            Some(Model::Qwen4_35BA3B)
        );
        assert_eq!(
            Model::by_qwen4exp_vocab_family(VocabFamily::Qwen36),
            Some(Model::Qwen38FlashNext)
        );
        assert_eq!(Model::by_qwen4exp_vocab_family(VocabFamily::Flint), None);
    }

    /// The reverse of the gate below: nothing about the checkpoint leaks the
    /// other way.
    #[test]
    fn the_qwen4_checkpoint_is_registered_on_the_flash_next_gates() {
        let m = Model::Qwen4_35BA3B;
        assert_eq!(m.arch(), Arch::Qwen4Exp);
        assert_eq!(m.full_name(), "Qwen4-35B-A3B");
        assert_eq!(m.to_string(), "qwen4-35b");
        assert_eq!(m.repo(), "ggml-org/Qwen4-35B-A3B-GGUF");
        assert_eq!(m.trained_context(), 1_048_576);
        assert!(m.servable() && !m.auto_fetch());
        // It drafts with its own MTP head, on request: the default is off
        // until the drafted arm is measured at or above plain.
        assert!(m.supports_drafting() && !m.draft_default_on());
        assert_eq!(m.drafter_kind(), Some(DrafterKind::Qwen4Mtp));
        assert_eq!(m.drafter_file(), Some("mtp-Qwen4-35B-A3B-Q8_0.gguf"));
        assert_eq!(m.draft_max_default(), Some(3));
        assert_eq!(m.draft_p_min_default(), Some(0.5));
        // One QSA layer: K and V at f16 over 2 heads of 256, plus the indexer's
        // 640 bytes of keys.
        assert_eq!(m.draft_kv_bytes_per_token(), Some(2048 + 640));
        // Its head drafts over the whole usable context unless told otherwise;
        // every other drafter keeps the shared horizon.
        assert_eq!(m.draft_ctx_default(), 262_144);
        assert_eq!(Model::Qwen3827B.draft_ctx_default(), 8192);
        assert_eq!(Model::Qwen27B.draft_ctx_default(), 8192);
        assert_eq!(Model::Qwen38FlashNext.draft_ctx_default(), 8192);
        assert!(
            m.draft_default_off_message("pass --draft official")
                .contains("below plain on most prompts at the default sampling")
        );
        // The graph's other checkpoint has no head loaded against it.
        assert!(!Model::Qwen38FlashNext.supports_drafting());
        assert_ne!(Model::default(), m);
        assert_eq!(Arch::Qwen4Exp.model(), Some(Model::Qwen38FlashNext));
        // The 3.8 card: the penalty is for the non-thinking mode alone.
        assert_eq!(m.recommended_presence_penalty(true), 0.0);
        assert_eq!(m.recommended_presence_penalty(false), 1.5);

        let shard = Path::new("Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf");
        assert_eq!(
            Model::identify(Arch::Qwen4Exp, Some("Qwen4-35B-A3B"), Some(shard)),
            Some(m)
        );
        // The file name alone is enough, and so is the name alone.
        assert_eq!(Model::identify(Arch::Qwen4Exp, None, Some(shard)), Some(m));
        assert_eq!(
            Model::identify(Arch::Qwen4Exp, Some("Qwen4-35B-A3B"), None),
            Some(m)
        );
        // Flash-Next still identifies as itself under both of its spellings,
        // and neither name reaches the other entry.
        for name in ["Qwen3.8 Flash Next", "Qwen3.8-Flash-Next"] {
            assert_eq!(
                Model::identify(Arch::Qwen4Exp, Some(name), None),
                Some(Model::Qwen38FlashNext)
            );
        }
        // A name is read within its architecture: the 3.6 35B-A3B is a
        // different graph, and a qwen4exp file named after it is nobody's.
        assert_eq!(
            Model::identify(Arch::Qwen4Exp, Some("Qwen3.6-35B-A3B"), None),
            None
        );
        assert_eq!(
            Model::identify(Arch::Moe, Some("Qwen4-35B-A3B"), None),
            None
        );
    }

    /// The two remaining capability gates on the qwen4exp checkpoint, and the
    /// fact that they are gates rather than the table's shape: every other
    /// checkpoint answers yes to both, so a predicate that stopped consulting
    /// `self` would still pass the rest of the suite.
    ///
    /// Each is a different limitation with a different lifetime, which is why
    /// they are two predicates and not one "experimental" flag: `auto_fetch` is
    /// about a 111 GB download and would stay false even after everything else
    /// is finished, while `supports_drafting` is D6's missing verify seam.
    /// `servable` used to be a third and no longer is — the cache images carry
    /// the QSA raw keys and the PLE state as of 2026-08-30, so `xwen serve` and
    /// `xwen batch` run this checkpoint like any other.
    #[test]
    fn the_qwen4exp_checkpoint_is_gated_out_of_fetching_and_drafting() {
        assert!(!Model::Qwen38FlashNext.auto_fetch());
        assert!(!Model::Qwen38FlashNext.supports_drafting());
        assert!(Model::Qwen38FlashNext.servable());

        for model in [Model::Qwen27B, Model::Qwen35BA3B, Model::Qwen3827B] {
            assert!(model.auto_fetch(), "{model}");
            assert!(model.supports_drafting(), "{model}");
        }
        // Every GGUF checkpoint's state has a cache image, so serve and batch
        // run all four. The qwen3 entries are the ones this seam now says no
        // to, and they are covered in
        // `the_qwen3_checkpoints_are_registered_but_not_runnable_yet`.
        for model in MODELS.into_iter().filter(|m| m.is_gguf()) {
            assert!(model.servable(), "{model}");
        }

        // The message names the checkpoint and points somewhere the operator can
        // actually go — a message that only says "no" is a dead end.
        let undraftable = Model::Qwen38FlashNext.no_drafting_message();
        assert!(undraftable.contains("Qwen3.8-Flash-Next"), "{undraftable}");
        assert!(undraftable.contains("--no-draft"), "{undraftable}");
    }

    /// The drafter cache figure, pinned for the same reason as the target's: it is
    /// quoted in the `serve --init` template and in `--draft-ctx`'s help, where a
    /// wrong number becomes an operator's wrong memory budget.
    ///
    /// Within the DFlash kind the two sidecars differ only in layer count — both
    /// are 32 Q / 8 KV heads at head_dim 128 — so that is the only factor that
    /// varies. K and V are stored f32, not f16 like the target's: the drafter is
    /// tiny and the exactness keeps its export/import round trip free of
    /// rounding. The MTP head is the other kind entirely and is pinned in
    /// `the_mtp_head_costs_an_order_of_magnitude_less_to_cache`.
    #[test]
    fn the_drafter_cache_figure_follows_each_sidecars_layer_count() {
        // 5 drafter layers x (K and V) x 8 KV heads x 128 head_dim x 4 bytes.
        assert_eq!(Model::Qwen27B.draft_kv_bytes_per_token(), Some(40 * 1024));
        // 6 x 2 x 8 x 128 x 4.
        assert_eq!(
            Model::Qwen35BA3B.draft_kv_bytes_per_token(),
            Some(48 * 1024)
        );

        // The drafter ordering is the OPPOSITE of the target's: the 27B has the
        // bigger KV cache and the smaller drafter cache, so neither model is the
        // worst case on both and a sizing estimate has to name which it means.
        assert!(
            Model::Qwen27B.draft_kv_bytes_per_token()
                < Model::Qwen35BA3B.draft_kv_bytes_per_token()
        );
    }

    /// The fitted drafting floors, pinned so changing either one is a deliberate
    /// act with a sweep behind it — these are the values `--draft-p-min` and the
    /// serve config fall back to, and they came out of the 2026-08-08 retune.
    #[test]
    fn the_draft_depth_default_is_per_kind() {
        // A block drafter proposes its whole block in one forward, so the ask is
        // the structural ceiling both shipped sidecars have.
        assert_eq!(Model::Qwen27B.draft_max_default(), Some(15));
        assert_eq!(Model::Qwen35BA3B.draft_max_default(), Some(15));
        // A chain pays a forward per step, so it is asked for far less. Fitted
        // by the Stage C sweep (2026-08-15), which moved it off llama.cpp's 3
        // and bracketed the optimum on both sides.
        assert_eq!(Model::Qwen3827B.draft_max_default(), Some(4));
    }

    /// What a zero-flag run does per checkpoint, pinned because it is a policy
    /// and not a fitted value: the 35B-A3B arm went false on 2026-09-06 after
    /// its drafted arm read below plain at every length, and it goes back to
    /// true only on a retune that reads above plain again. The other two arms
    /// are the measured wins they always were.
    ///
    /// Deliberately independent of `drafter_kind`: the 35B-A3B still SHIPS a
    /// sidecar and still attaches it on `--draft official`. What changed is
    /// what silence means.
    #[test]
    fn drafting_defaults_on_per_checkpoint() {
        assert!(Model::Qwen27B.draft_default_on());
        assert!(Model::Qwen3827B.draft_default_on());
        assert!(!Model::Qwen35BA3B.draft_default_on());
        // Nothing to default on: no verify seam, and no sidecar.
        assert!(!Model::Qwen38FlashNext.draft_default_on());

        // The 35B-A3B is the one checkpoint where the two questions part ways,
        // which is the whole reason this accessor exists rather than being read
        // off the registry.
        assert!(Model::Qwen35BA3B.drafter_kind().is_some());
        assert!(Model::Qwen35BA3B.supports_drafting());

        // A checkpoint nothing can draft for cannot default to drafting.
        for model in MODELS {
            if !model.supports_drafting() {
                assert!(!model.draft_default_on(), "{model:?}");
            }
        }
    }

    #[test]
    fn the_drafting_floor_is_per_checkpoint() {
        assert_eq!(Model::Qwen27B.draft_p_min_default(), Some(0.5));
        assert_eq!(Model::Qwen35BA3B.draft_p_min_default(), Some(0.3));
        // Fitted by the Stage C sweep (2026-08-15), crossed with depth, which
        // moved it off llama.cpp's 0.5 — by a small margin on this axis; see
        // `draft_p_min_default` for how weakly this arm is held.
        assert_eq!(Model::Qwen3827B.draft_p_min_default(), Some(0.7));
    }

    /// Qwen4-35B-A3B never pauses and every other checkpoint drafts under the
    /// shared margin, a sidecar-less one included.
    #[test]
    fn the_pause_margin_is_per_checkpoint() {
        for model in MODELS {
            let want = if model == Model::Qwen4_35BA3B {
                0.0
            } else {
                SHARED_DRAFT_PAUSE_MARGIN
            };
            assert_eq!(model.draft_pause_margin_default(), want, "{model:?}");
        }
        assert_eq!(SHARED_DRAFT_PAUSE_MARGIN, 1.0);
    }

    /// The MTP head caches an order of magnitude cheaper than either block
    /// drafter, which is what makes `--draft-ctx` a different decision on this
    /// checkpoint: the same context budget buys ten times the drafting depth.
    ///
    /// The figure is quoted wherever an operator sizes memory, so it is pinned
    /// with its arithmetic rather than as a number somebody would have to
    /// re-derive to check.
    #[test]
    fn the_mtp_head_costs_an_order_of_magnitude_less_to_cache() {
        // 1 head layer x (K and V) x 4 KV heads x 256 head_dim x 2 bytes (f16,
        // the trunk's own full-attention cache dtype, which the head reuses).
        assert_eq!(Model::Qwen3827B.draft_kv_bytes_per_token(), Some(4 * 1024));
        assert!(
            Model::Qwen3827B.draft_kv_bytes_per_token() < Model::Qwen27B.draft_kv_bytes_per_token()
        );
    }

    /// One checkpoint takes a wide prefill chunk and every other one keeps its
    /// architecture's width and tiering at every position, Flash-Next
    /// included: it shares Qwen4-35B-A3B's architecture and not its headroom.
    #[test]
    fn only_qwen4_35b_takes_a_wide_prefill_chunk() {
        let positions = [
            0usize, 1, 2048, 4096, 8192, 16_384, 32_768, 49_152, 49_153, 65_536, 98_305, 262_144,
        ];
        for model in MODELS {
            if model == Model::Qwen4_35BA3B {
                continue;
            }
            assert_eq!(model.wide_prefill_chunk(), None, "{model}");
            let arch = model.arch();
            for pos in positions {
                assert_eq!(
                    WidePrefillChunk::at(
                        model.wide_prefill_chunk(),
                        pos,
                        arch.prefill_chunk_at(pos)
                    ),
                    arch.prefill_chunk_at(pos),
                    "{model} at {pos}"
                );
            }
        }
        // Flash-Next by name, because it is the one that could inherit the
        // width through the shared architecture: 2048 to the sparse gate, then
        // the taper.
        let flash = Model::Qwen38FlashNext;
        let at = |pos| {
            WidePrefillChunk::at(
                flash.wide_prefill_chunk(),
                pos,
                flash.arch().prefill_chunk_at(pos),
            )
        };
        assert_eq!(
            [at(0), at(49_152), at(49_153), at(98_305)],
            [2048, 2048, 1024, 512]
        );

        let wide = Model::Qwen4_35BA3B.wide_prefill_chunk().unwrap();
        assert_eq!(
            wide,
            WidePrefillChunk {
                width: 4096,
                below: 16_384
            }
        );
        let arch = Model::Qwen4_35BA3B.arch();
        let at = |pos| WidePrefillChunk::at(Some(wide), pos, arch.prefill_chunk_at(pos));
        // Wide while the forward's last row stays inside the bound, and the
        // architecture's own answer from the first forward that would cross it.
        assert_eq!(at(0), 4096);
        assert_eq!(at(wide.below - 4096), 4096);
        assert_eq!(at(wide.below - 4095), 2048);
        for pos in positions.into_iter().filter(|&pos| pos + 4096 > wide.below) {
            assert_eq!(at(pos), arch.prefill_chunk_at(pos), "at {pos}");
        }
        // The bound sits below the first taper boundary, so the width goes
        // 4096, 2048, 1024, 512 and never back up.
        assert!(wide.below <= crate::ops::QSA_SPARSE_MIN_KV_DEFAULT);
        let mut previous = at(0);
        for pos in (0..300_000).step_by(512) {
            assert!(at(pos) <= previous, "chunk widened at {pos}");
            previous = at(pos);
        }
        // No wide chunk leaves the narrow width alone, and a wide chunk
        // narrower than the architecture's never narrows it.
        assert_eq!(WidePrefillChunk::at(None, 0, 2048), 2048);
        let thin = WidePrefillChunk {
            width: 1024,
            below: 8192,
        };
        assert_eq!(WidePrefillChunk::at(Some(thin), 0, 2048), 2048);
    }

    /// Everything speculation needs travels together, so a checkpoint either
    /// offers all of it or none — and both answers are live: the three Qwen 3.6
    /// and 3.8 dense/MoE checkpoints each name their own kind, file and fitted
    /// floor, while Qwen3.8-Flash-Next answers `None` to every one of them.
    /// A checkpoint that answered some and not others would have a drafter
    /// nothing could size or fetch, which is what this pins against.
    #[test]
    fn every_checkpoint_answers_the_whole_drafter_question() {
        for model in MODELS {
            let Some(kind) = model.drafter_kind() else {
                assert!(model.drafter_file().is_none(), "{model:?} names a file");
                assert!(model.drafter_size().is_none(), "{model:?} names a size");
                assert!(
                    model.draft_kv_bytes_per_token().is_none(),
                    "{model:?} sizes a drafter cache"
                );
                assert!(
                    model.draft_p_min_default().is_none(),
                    "{model:?} has a fitted floor"
                );
                assert!(
                    model.draft_max_default().is_none(),
                    "{model:?} has a draft depth"
                );
                continue;
            };
            assert!(model.drafter_file().is_some(), "{model:?} names no file");
            assert!(model.drafter_size().is_some(), "{model:?} names no size");
            assert!(
                model.draft_kv_bytes_per_token().is_some(),
                "{model:?} sizes no drafter cache"
            );
            assert!(
                model.draft_p_min_default().is_some(),
                "{model:?} has no fitted floor"
            );
            // The file name says which kind it is, and it had better be the kind
            // the checkpoint claims: everything that loads one branches on this.
            let file = model.drafter_file().unwrap();
            let expected = match kind {
                DrafterKind::Dflash => "dflash-",
                DrafterKind::Mtp | DrafterKind::Qwen4Mtp => "mtp-",
            };
            assert!(
                file.starts_with(expected),
                "{model:?} claims {kind:?} but its sidecar is named {file}"
            );
        }
        assert_eq!(Model::Qwen3827B.drafter_kind(), Some(DrafterKind::Mtp));
        assert_eq!(Model::Qwen27B.drafter_kind(), Some(DrafterKind::Dflash));
        // Qwen3.8-Flash-Next decodes plain: the release's MTP head is not
        // ported, and every drafter accessor's `Option` shape — written for a
        // checkpoint that ships none, and unexercised until now — is why that
        // costs nothing downstream.
        assert_eq!(Model::Qwen38FlashNext.drafter_kind(), None);
    }

    /// The one card value that is not shared across the checkpoints, and the
    /// only sampling default that has to be resolved with a checkpoint in hand.
    #[test]
    fn the_presence_penalty_is_per_checkpoint_and_per_mode() {
        let qwen36 = || {
            MODELS
                .into_iter()
                .filter(|m| m.is_gguf() && m.vocab_family() == VocabFamily::Qwen36)
        };
        // Flint's card recommends temperature, top-p and top-k only.
        assert_eq!(Model::Flint.recommended_presence_penalty(false), 0.0);
        assert_eq!(Model::Flint.recommended_presence_penalty(true), 0.0);
        // Every Qwen 3.6/3.8 card asks for 1.5 in non-thinking mode.
        for model in qwen36() {
            assert_eq!(model.recommended_presence_penalty(false), 1.5, "{model:?}");
        }
        // Thinking mode is where they part: only the 35B-A3B card carries one.
        assert_eq!(Model::Qwen35BA3B.recommended_presence_penalty(true), 1.5);
        for model in qwen36() {
            if !matches!(model, Model::Qwen35BA3B | Model::Qwen35BA3BUncensored) {
                assert_eq!(model.recommended_presence_penalty(true), 0.0, "{model:?}");
            }
        }
        // The Qwen3 cards recommend none in either mode: they list
        // `presence_penalty` as an optional 0-2 knob against repetition, and
        // applying 1.5 unasked would be this runtime's opinion, not the card's.
        for model in MODELS.into_iter().filter(|m| m.is_safetensors()) {
            for thinking in [true, false] {
                assert_eq!(
                    model.recommended_presence_penalty(thinking),
                    0.0,
                    "{model:?} thinking={thinking}"
                );
            }
        }
    }

    /// The split checkpoints' hub coordinates: every shard named the way
    /// `gguf::open` expects to find their siblings, with `file()` handing back
    /// the first — the only one the loader is ever opened on.
    #[test]
    fn the_split_checkpoint_names_every_shard_in_order() {
        let split = [(Model::Qwen38FlashNext, 4), (Model::Qwen4_35BA3B, 3)];
        for (model, count) in split {
            let files = model.files();
            assert_eq!(files.len(), count, "{model:?}");
            assert_eq!(model.file(), files[0]);
            for (i, file) in files.iter().enumerate() {
                assert!(
                    file.ends_with(&format!("-{:05}-of-{count:05}.gguf", i + 1)),
                    "{model:?} shard {i} is named {file}"
                );
            }
        }
        // Every other GGUF checkpoint is one file, and `file()` is that file.
        // A safetensors set is many files by nature and is covered by
        // `the_qwen3_entries_name_every_file_of_their_set`.
        for model in MODELS {
            if split.iter().all(|(s, _)| *s != model) && model.is_gguf() {
                assert_eq!(model.files(), &[model.file()], "{model:?}");
            }
        }
    }

    /// A safetensors checkpoint is a DIRECTORY, and what the registry lists is
    /// every file that has to be in it: the config the loader opens, the shard
    /// index, the shards (three on a 4B, four on the Qwen-Image 2.1 encoder's
    /// 8B) and the tokenizer. `file()` is the config,
    /// deliberately — it is the entry `cached_model` and `ensure_model` hand
    /// back, and `CheckpointSource::open` resolves the directory from it.
    #[test]
    fn the_qwen3_entries_name_every_file_of_their_set() {
        for model in MODELS.into_iter().filter(|m| m.is_safetensors()) {
            let files = model.files();
            let shards = if model == Model::QwenImage21Encoder {
                4
            } else {
                3
            };
            assert_eq!(files.len(), shards + 3, "{model:?}");
            assert!(files[0].ends_with("config.json"), "{model:?}: {}", files[0]);
            assert_eq!(model.file(), files[0], "{model:?}");
            assert_eq!(
                files.iter().filter(|f| f.ends_with(".safetensors")).count(),
                shards,
                "{model:?}"
            );
            assert!(
                files.contains(&model.safetensors_tokenizer().unwrap()),
                "{model:?} does not list the tokenizer it names"
            );
            // Every path is repo-relative, never absolute and never a parent
            // escape: `cached_file` joins them onto a snapshot directory.
            for file in files {
                assert!(
                    !file.starts_with('/') && !file.contains(".."),
                    "{model:?}: {file}"
                );
            }
            // The two JSON files the format names are files the entry lists.
            let Format::SafeTensors { config, index, .. } = &model.checkpoint().format else {
                panic!("{model:?} is not a safetensors entry");
            };
            assert_eq!(*config, files[0], "{model:?}");
            assert!(files.contains(index), "{model:?}");
        }

        // The encoder is the one whose files live in subdirectories, which is
        // why the paths are relative to the REPO rather than to the checkpoint.
        assert_eq!(Model::ZImageTurboEncoder.file(), "text_encoder/config.json");
        assert_eq!(
            Model::ZImageTurboEncoder.safetensors_tokenizer(),
            Some("tokenizer/tokenizer.json")
        );
        // And a GGUF checkpoint names no tokenizer at all: its vocabulary is in
        // the file.
        for model in MODELS.into_iter().filter(|m| m.is_gguf()) {
            assert_eq!(model.safetensors_tokenizer(), None, "{model:?}");
            assert!(
                model.safetensors_allowed_zero_runs().is_empty(),
                "{model:?}"
            );
            assert_eq!(model.encoder_spec(), None, "{model:?}");
            assert_eq!(model.safetensors_rope_theta(), None, "{model:?}");
        }
    }

    /// What the three qwen3 entries answer now that their layer stack exists:
    /// the two language models are served and batched like any other
    /// checkpoint, and the encoder is not.
    ///
    /// The encoder's refusal is the permanent one. It is an encode-only entry
    /// over weights with a zero-filled layer, and generating from it would
    /// evaluate exactly that layer — nothing a later build changes.
    ///
    /// `auto_fetch` stays false on all three, which is a different question
    /// with a different answer: they can be RUN, and they are still not
    /// downloaded as a side effect of a request that named one.
    #[test]
    fn the_qwen3_language_models_are_served_and_the_encoder_is_not() {
        for model in [
            Model::Qwen34B,
            Model::Qwen34BInstruct2507,
            Model::ZImageTurboEncoder,
        ] {
            assert!(model.is_safetensors(), "{model:?}");
            assert_eq!(model.arch(), Arch::Qwen3, "{model:?}");
            assert!(!model.auto_fetch(), "{model:?}");
            // No drafter exists for this graph and no release ships one, so
            // every speculation question answers the same way.
            assert!(!model.supports_drafting(), "{model:?}");
            assert!(!model.draft_default_on(), "{model:?}");
            assert_eq!(model.drafter_kind(), None, "{model:?}");
            assert_eq!(model.vocab_family(), VocabFamily::Qwen3, "{model:?}");
        }
        for model in [Model::Qwen34B, Model::Qwen34BInstruct2507] {
            assert!(model.servable(), "{model:?}");
            // Selectable exactly when the weights are really here: with
            // `auto_fetch` false the cache is the whole gate.
            assert_eq!(
                crate::serve::checkpoint_selectable(model),
                cached_model(model).is_some(),
                "{model:?}"
            );
        }
        // The encoder is never servable and therefore never selectable, cached
        // or not.
        assert!(!Model::ZImageTurboEncoder.servable());
        assert!(!crate::serve::checkpoint_selectable(
            Model::ZImageTurboEncoder
        ));
        // Nothing else moved family: the Qwen 3.6 and 3.8 GGUF checkpoints
        // speak the 3.6 vocabulary, which is what makes this a checkpoint
        // property worth keying a tokenizer on rather than a constant. Flint is
        // a GGUF with a vocabulary of its own, and Qwen4-35B-A3B shares its
        // architecture with Flash-Next and its tokenizer with nothing.
        for model in MODELS.into_iter().filter(|m| m.is_gguf()) {
            let want = match model {
                Model::Flint => VocabFamily::Flint,
                Model::Qwen4_35BA3B => VocabFamily::Qwen4,
                _ => VocabFamily::Qwen36,
            };
            assert_eq!(model.vocab_family(), want, "{model:?}");
        }

        // The encoder is the entry with an encode spec, and its ceiling is its
        // own layer: 35's MLP is the corrupt plane, so nothing deeper can be
        // asked for.
        let spec = Model::ZImageTurboEncoder.encoder_spec().unwrap();
        assert_eq!(spec.layer, 35);
        assert_eq!(spec.max_layer, 35);
        assert_eq!(spec.max_tokens, 512);
        assert_eq!(Model::Qwen34B.encoder_spec(), None);
        assert_eq!(Model::Qwen34BInstruct2507.encoder_spec(), None);

        // And the entry that allowlists the two zero-filled planes is the
        // encoder alone: the same tensors in `Qwen/Qwen3-4B` have no zero runs,
        // so an allowlist there would hide a real corruption.
        assert_eq!(
            Model::ZImageTurboEncoder.safetensors_allowed_zero_runs(),
            [
                "model.layers.35.mlp.up_proj.weight",
                "model.layers.35.mlp.down_proj.weight"
            ]
        );
        assert!(Model::Qwen34B.safetensors_allowed_zero_runs().is_empty());
        assert!(
            Model::Qwen34BInstruct2507
                .safetensors_allowed_zero_runs()
                .is_empty()
        );
    }

    /// A checkpoint is never refused without a reason, and the reasons are
    /// different reasons: `servable` is DERIVED from the explanation, so the two
    /// cannot fall out of step.
    ///
    /// The distinction earns its keep because the operator's next move differs.
    /// The two language models are waiting on a build. The encoder is not
    /// waiting on anything — it is an encoder, its weights are not a working
    /// language model, and the answer is a different command.
    #[test]
    fn a_refused_checkpoint_says_which_refusal_it_is() {
        for model in MODELS {
            assert_eq!(
                model.not_servable_reason().is_none(),
                model.servable(),
                "{model:?}"
            );
        }

        // The two language models are servable, so they have no refusal at
        // all — which is the half of this rule that changed when their stack
        // landed, and the half a stale reason would have silently kept.
        for model in [Model::Qwen34B, Model::Qwen34BInstruct2507] {
            assert_eq!(model.not_servable_reason(), None, "{model:?}");
        }

        let encoder = Model::ZImageTurboEncoder.not_servable_message();
        assert!(encoder.contains("encode-only"), "{encoder}");
        // Names the actual defect and the command that does work, because
        // "not supported" would leave someone holding these weights nowhere.
        assert!(encoder.contains("zero-filled"), "{encoder}");
        assert!(encoder.contains("encode-text"), "{encoder}");
        assert!(
            !encoder.contains("layer stack"),
            "the encoder's refusal must not read as one a later build lifts: {encoder}"
        );

        // The pipeline is refused for a different reason and points at a
        // different command, which is the whole argument for two entries
        // rather than one.
        let pipeline = Model::ZImageTurbo.not_servable_message();
        assert!(pipeline.contains("text-to-image"), "{pipeline}");
        assert!(pipeline.contains("xwen image"), "{pipeline}");
        assert!(
            !pipeline.contains("encode-text"),
            "the pipeline's refusal must not send someone to the encoder's command: {pipeline}"
        );
        assert_ne!(pipeline, encoder);

        // The wire says the same thing the CLI does, for both of them.
        for model in [Model::ZImageTurboEncoder, Model::ZImageTurbo] {
            assert_eq!(
                crate::serve::unselectable_model_message(model),
                model.not_servable_message(),
                "{model:?}"
            );
        }
    }

    /// The qwen3 cache figures. All three checkpoints share one geometry — the
    /// releases differ only in `rope_theta` and context length — and its
    /// snapshot cost is genuinely zero: every layer is full attention, so the
    /// whole conversation is in the KV rows and there is no recurrent state for
    /// a snapshot to copy.
    #[test]
    fn the_qwen3_geometry_is_all_attention_and_no_recurrent_state() {
        // 36 layers x 8 KV heads x 128 head_dim x (K and V) x 2 bytes f16.
        assert_eq!(Model::Qwen34B.kv_bytes_per_token(), 144 * 1024);
        for model in MODELS.into_iter().filter(|m| m.is_safetensors()) {
            assert_eq!(
                model.kv_bytes_per_token(),
                Model::Qwen34B.kv_bytes_per_token(),
                "{model:?}"
            );
            // No DeltaNet layers, so nothing to snapshot — and the formula has
            // to reach that answer rather than underflow on a conv kernel of 0.
            assert_eq!(model.snapshot_bytes(), 0, "{model:?}");
        }
        // And the counter-intuitive half of it, worth pinning because a sizing
        // estimate that assumed "small model, small cache" would be wrong by
        // more than a factor of two: the 4B model's KV rows cost MORE per token
        // than the 27B's. Being a hybrid is what makes the 27B cheap — only 16
        // of its 64 layers hold KV at all — while every one of these 36 does.
        assert_eq!(Model::Qwen27B.kv_bytes_per_token(), 64 * 1024);
        assert!(Model::Qwen34B.kv_bytes_per_token() > Model::Qwen27B.kv_bytes_per_token());
        // Snapshots go the other way, and to the limit: a 27B prefix snapshot
        // is 150 MB of recurrent state and a qwen3 one is nothing at all.
        assert!(Model::Qwen27B.snapshot_bytes() > 0);
    }

    /// A safetensors directory has no name to read, so identity is provenance:
    /// the directory the hub cache holds for an entry IS that entry, and every
    /// other directory identifies as nothing and runs under its own name.
    ///
    /// The `Assumed` fallback is then the one config value that separates the
    /// releases, `rope_theta` — which is also the cross-check a selection gets in
    /// place of the name one.
    #[test]
    fn a_safetensors_directory_identifies_by_provenance_then_by_rope_theta() {
        use crate::config::{Identity, RopeKind};

        // A directory nobody's cache knows is nobody's checkpoint.
        let scratch = scratch("identify_dir");
        assert_eq!(
            Model::identify(Arch::Qwen3, None, Some(&scratch)),
            None,
            "an arbitrary directory must not claim an official checkpoint"
        );
        // Not even one whose NAME spells a checkpoint: a name is exactly what a
        // directory cannot be trusted about.
        let named = scratch.join("Qwen3-4B");
        std::fs::create_dir_all(&named).unwrap();
        assert_eq!(Model::identify(Arch::Qwen3, None, Some(&named)), None);
        // A general.name is not consulted on this architecture either — there
        // is nowhere in a safetensors set for one to come from.
        assert_eq!(
            Model::identify(Arch::Qwen3, Some("Qwen3-4B"), Some(&named)),
            None
        );

        // The release cross-check. A selection naming a release whose theta
        // the directory does not carry is refused, both ways round.
        let base = qwen3_config_at(1e6);
        let instruct = qwen3_config_at(5e6);
        assert!(
            instruct
                .identify(&scratch, Some(Model::Qwen34B), "the payload")
                .is_err(),
            "a 5e6 directory is not the base release"
        );
        assert!(
            base.identify(&scratch, Some(Model::Qwen34BInstruct2507), "the payload")
                .is_err(),
            "a 1e6 directory is not Instruct-2507"
        );
        // The encoder shares the base config exactly, so naming it against an
        // unidentified 1e6 directory is allowed — that is the case where the
        // flag settles what the files cannot.
        assert_eq!(
            base.identify(&scratch, Some(Model::ZImageTurboEncoder), "the payload")
                .unwrap(),
            Identity::Official(Model::ZImageTurboEncoder)
        );
        assert_eq!(
            base.identify(&scratch, Some(Model::Qwen34B), "the payload")
                .unwrap(),
            Identity::Official(Model::Qwen34B)
        );

        // With no flag, theta alone decides, and the base model wins the 1e6
        // tie it shares with the encoder.
        assert_eq!(
            base.identify(&scratch, None, "the payload").unwrap(),
            Identity::Assumed(Model::Qwen34B)
        );
        assert_eq!(
            instruct.identify(&scratch, None, "the payload").unwrap(),
            Identity::Assumed(Model::Qwen34BInstruct2507)
        );
        assert_eq!(Model::by_safetensors_rope_theta(1e6), Some(Model::Qwen34B));
        assert_eq!(
            Model::by_safetensors_rope_theta(5e6),
            Some(Model::Qwen34BInstruct2507)
        );
        // A theta no release uses names none of them, and the architecture's
        // registry entry is what such a file falls back to.
        assert_eq!(Model::by_safetensors_rope_theta(1e4), None);
        assert_eq!(
            qwen3_config_at(1e4)
                .identify(&scratch, None, "the payload")
                .unwrap(),
            Identity::Assumed(Model::Qwen34B)
        );

        // The architecture still narrows first: a qwen3 selection against a
        // GGUF architecture is the same error it has always been.
        assert!(
            base.identify(&scratch, Some(Model::Qwen27B), "the payload")
                .is_err()
        );
        assert!(matches!(base.rope(), RopeKind::Plain { n_rot: 128, .. }));

        std::fs::remove_dir_all(&scratch).unwrap();
    }

    /// The provenance half of the rule, against the real cache. Self-skips when
    /// the checkpoint is not downloaded — there is nothing to have provenance
    /// from.
    #[test]
    fn the_cached_snapshot_of_an_entry_identifies_as_that_entry() {
        for model in MODELS.into_iter().filter(|m| m.is_safetensors()) {
            let Some(config) = crate::test_support::checkpoint_or_skip(model) else {
                continue;
            };
            let dir = config.parent().unwrap();
            // Both spellings the callers have: the directory, and the
            // `config.json` inside it that `ensure_model` hands back.
            assert_eq!(
                Model::identify(Arch::Qwen3, None, Some(dir)),
                Some(model),
                "{model:?} at {}",
                dir.display()
            );
            assert_eq!(
                Model::identify(Arch::Qwen3, None, Some(&config)),
                Some(model),
                "{model:?} via its config.json"
            );
        }
    }

    /// Provenance is the entry's REPO in the cache, not the snapshot `refs/main`
    /// happens to point at today, and within a snapshot the SUBDIRECTORY has to
    /// match too.
    ///
    /// Built against a synthetic cache rather than this machine's, so it can
    /// hold two snapshots of one repo and a half-downloaded third — states a
    /// real cache reaches and a test cannot wait around for.
    #[test]
    fn every_intact_snapshot_of_an_entrys_repo_identifies_as_that_entry() {
        let root = scratch("snapshots");
        // Two commits of Qwen/Qwen3-4B, as a cache that has fetched the repo
        // twice holds. Neither is "current" here — there is no refs/main at all,
        // which is the point: the ref says which snapshot is newest, not which
        // ones are that repo.
        let base_old = install_set(&root, Model::Qwen34B, "aaa111");
        let base_new = install_set(&root, Model::Qwen34B, "bbb222");
        let encoder = install_set(&root, Model::ZImageTurboEncoder, "ccc333");

        let identify = |dir: &Path| Model::identify_cached_dir_in(&root, dir);

        // Both snapshots are Qwen3-4B. Matching only the current one made an
        // intact checkpoint identify as nothing the moment upstream pushed a
        // README.
        assert_eq!(identify(&base_old), Some(Model::Qwen34B));
        assert_eq!(identify(&base_new), Some(Model::Qwen34B));
        // And so is the config.json inside one, which is the path
        // `ensure_model` hands back.
        assert_eq!(
            identify(&base_new.join("config.json")),
            Some(Model::Qwen34B)
        );

        // The encoder is its own entry, and the two are never each other —
        // which nothing else can decide, since their configs are identical
        // down to the byte.
        assert_eq!(identify(&encoder), Some(Model::ZImageTurboEncoder));
        assert_ne!(identify(&encoder), Some(Model::Qwen34B));
        assert_ne!(identify(&base_new), Some(Model::ZImageTurboEncoder));

        // The SNAPSHOT ROOT of the encoder's repo is not the encoder: the
        // checkpoint is `text_encoder/` inside it, and the root holds a
        // tokenizer and nothing else this build can run.
        assert_eq!(identify(encoder.parent().unwrap()), None);

        // A whole PIPELINE snapshot — all fifteen files, the encoder's six
        // among them — which is the state `xwen fetch --model
        // zimage-turbo` leaves behind and the one an operator actually has.
        //
        // Its root identifies as NOTHING, and that is load-bearing twice
        // over: `identify_cached_dir` iterates the safetensors entries and
        // `Format::Diffusion` is not one, and the encoder's own rule wants
        // the `text_encoder` subdirectory rather than the root. Make
        // `is_safetensors()` true for the pipeline — the obvious "but it IS
        // safetensors" edit — and the root starts identifying as a language
        // model that every generating surface then refuses.
        let pipeline = install_set(&root, Model::ZImageTurbo, "eee555");
        assert_eq!(identify(&pipeline), None);
        assert!(pipeline.join("model_index.json").is_file());
        // The encoder inside it does resolve, so one pipeline fetch supplies
        // `encode-text`, `xwen image` and serve's Qwen3 vocabulary. A `Some`
        // here is what `XwenConfig::identify` turns into
        // `Identity::Official`, that being its whole rule for a directory
        // whose files name no release (config.rs).
        assert_eq!(
            identify(&pipeline.join("text_encoder")),
            Some(Model::ZImageTurboEncoder)
        );

        // A half-downloaded snapshot is not the official weights, however
        // official its provenance: the config and the index arrive first and
        // the shards do not.
        let partial = install_set(&root, Model::Qwen34B, "ddd444");
        std::fs::remove_file(partial.join("model-00002-of-00003.safetensors")).unwrap();
        assert_eq!(identify(&partial), None);

        // A directory outside the cache is nobody's checkpoint, whatever it is
        // called.
        let outside = root.join("Qwen3-4B");
        std::fs::create_dir_all(&outside).unwrap();
        assert_eq!(identify(&outside), None);

        std::fs::remove_dir_all(&root).unwrap();
    }

    /// The Qwen-Image 2.1 pair, as the registry states them: an encode-only
    /// entry reading the un-normed residual after all 36 layers, and a pipeline
    /// entry whose encoder it is.
    #[test]
    fn the_qwen_image_entries_are_an_encoder_and_its_pipeline() {
        let encoder = Model::QwenImage21Encoder;
        let pipeline = Model::QwenImage21;
        assert!(encoder.is_safetensors() && !encoder.is_diffusion());
        assert!(pipeline.is_diffusion() && !pipeline.is_safetensors());
        assert_eq!(pipeline.text_encoder(), Some(encoder));
        assert_eq!(pipeline.repo(), encoder.repo());
        assert_eq!(pipeline.file(), "model_index.json");
        assert_eq!(encoder.file(), "text_encoder/config.json");
        assert_eq!(
            encoder.safetensors_tokenizer(),
            Some("processor/tokenizer.json")
        );
        // One fetch of the pipeline leaves the encoder nothing to download.
        for file in encoder.files() {
            assert!(pipeline.files().contains(file), "{file}");
        }
        let spec = encoder.encoder_spec().unwrap();
        assert_eq!((spec.layer, spec.max_layer), (36, 36));
        assert!(!spec.final_norm);
        assert_eq!(
            spec.tap(),
            crate::qwen3::HiddenTap {
                depth: 36,
                final_norm: false
            }
        );
        // Z-Image's reading is below the last index, where the norm question
        // does not arise, and its spec keeps transformers' numbering.
        assert!(Model::ZImageTurboEncoder.encoder_spec().unwrap().final_norm);
        assert!(encoder.safetensors_allowed_zero_runs().is_empty());
        for model in [encoder, pipeline] {
            assert!(!model.servable(), "{model}");
            assert!(!model.auto_fetch(), "{model}");
            assert!(!crate::serve::checkpoint_selectable(model), "{model}");
            assert_eq!(model.vocab_family(), VocabFamily::Qwen3, "{model}");
            assert_eq!(model.trained_context(), 262_144, "{model}");
            assert_eq!(model.to_string().parse::<Model>(), Ok(model));
            assert_eq!(Model::from_api_name(model.full_name()), Some(model));
        }
        assert!(encoder.not_servable_message().contains("xwen encode-text"));
        assert!(pipeline.not_servable_message().contains("xwen image"));
    }

    /// The encoder shares its `rope_theta` with Instruct-2507 and its
    /// subdirectory name with the Z-Image encoder, and is confused with
    /// neither: a directory that identifies as nothing is ASSUMED to be the
    /// language model, never the 8B encoder, and provenance tells the two
    /// `text_encoder/` directories apart by the repo they sit under.
    #[test]
    fn the_qwen_image_encoder_is_reached_by_provenance_or_by_name_only() {
        assert_eq!(
            Model::QwenImage21Encoder.safetensors_rope_theta(),
            Model::Qwen34BInstruct2507.safetensors_rope_theta()
        );
        assert_eq!(
            Model::by_safetensors_rope_theta(5e6),
            Some(Model::Qwen34BInstruct2507)
        );

        let root = scratch("qwen-image-snapshots");
        let identify = |dir: &Path| Model::identify_cached_dir_in(&root, dir);
        let pipeline = install_set(&root, Model::QwenImage21, "fff666");
        let zimage = install_set(&root, Model::ZImageTurbo, "eee555");
        assert_eq!(identify(&pipeline), None);
        assert_eq!(
            identify(&pipeline.join("text_encoder")),
            Some(Model::QwenImage21Encoder)
        );
        assert_eq!(
            identify(&zimage.join("text_encoder")),
            Some(Model::ZImageTurboEncoder)
        );
        // `processor/` holds a tokenizer and nothing this build can run.
        assert_eq!(identify(&pipeline.join("processor")), None);
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// One snapshot of `model` under the cache at `root`, with every file the
    /// registry says the checkpoint has. Returns the CHECKPOINT directory,
    /// which for the encoder is a subdirectory of the snapshot.
    fn install_set(root: &Path, model: Model, commit: &str) -> PathBuf {
        let snapshot = repo_dir(root, model.repo()).join("snapshots").join(commit);
        for file in model.files() {
            let path = snapshot.join(file);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(&path, b"x").unwrap();
        }
        snapshot.join(model.snapshot_subdir())
    }

    /// A synthetic `XwenConfig` on the qwen3 architecture at a given rope base.
    /// Built through `from_qwen3` from a hand-written `config.json`, so it is
    /// the real constructor under test and not a struct literal that could
    /// drift from it.
    fn qwen3_config_at(theta: f32) -> crate::XwenConfig {
        let json = format!(
            r#"{{"model_type":"qwen3","hidden_size":2560,"intermediate_size":9728,
               "num_hidden_layers":36,"num_attention_heads":32,"num_key_value_heads":8,
               "head_dim":128,"rms_norm_eps":1e-6,"rope_theta":{theta},
               "max_position_embeddings":40960,"vocab_size":151936,
               "tie_word_embeddings":true,"attention_bias":false,
               "use_sliding_window":false,"hidden_act":"silu","rope_scaling":null}}"#
        );
        let cfg = crate::qwen3::Qwen3Config::from_json_bytes(json.as_bytes()).unwrap();
        crate::XwenConfig::from_qwen3(&cfg, None)
    }

    /// The two dense checkpoints share a graph and a geometry — 3.8's config is
    /// byte-identical to 3.6's — so every cache figure is shared too, and only
    /// the hub coordinates and the drafter tell them apart.
    #[test]
    fn the_two_dense_checkpoints_differ_only_off_the_graph() {
        assert_eq!(
            Model::Qwen3827B.kv_bytes_per_token(),
            Model::Qwen27B.kv_bytes_per_token()
        );
        assert_eq!(
            Model::Qwen3827B.snapshot_bytes(),
            Model::Qwen27B.snapshot_bytes()
        );
        assert_eq!(Model::Qwen3827B.arch(), Model::Qwen27B.arch());
        assert_ne!(Model::Qwen3827B.repo(), Model::Qwen27B.repo());
    }

    /// The API's model vocabulary is the full names and nothing else: the CLI's
    /// short aliases are refused on the wire, where one checkpoint answering to
    /// several ids is what listing them all duplicated in the first place.
    #[test]
    fn the_api_speaks_full_names_only() {
        assert_eq!(Model::from_api_name("Qwen3.6-27B"), Some(Model::Qwen27B));
        assert_eq!(
            Model::from_api_name("qwen3.6-35b-a3b"),
            Some(Model::Qwen35BA3B)
        );
        assert_eq!(Model::from_api_name("QWEN3.8-27B"), Some(Model::Qwen3827B));
        assert_eq!(
            Model::from_api_name("qwen3.8-flash-next"),
            Some(Model::Qwen38FlashNext)
        );
        assert_eq!(Model::from_api_name("35b"), None);
        assert_eq!(Model::from_api_name("3.8"), None);
        assert_eq!(Model::from_api_name("flash-next"), None);
        // The API vocabulary is the hyphenated names exactly: the space
        // spelling the qwen4exp GGUF carries identifies a FILE (`identify`),
        // but it is not a second id this server answers to.
        assert_eq!(Model::from_api_name("Qwen3.8 Flash Next"), None);
        assert_eq!(Model::from_api_name(""), None);

        // Every full name is distinct and round-trips.
        for model in MODELS {
            assert_eq!(Model::from_api_name(model.full_name()), Some(model));
        }
    }

    /// What a GGUF says about itself decides which checkpoint it is: a file that
    /// names none identifies as nothing and the caller falls back with a warning
    /// rather than reporting someone's conversion under a checkpoint's name.
    #[test]
    fn a_gguf_identifies_itself_by_name_then_by_file_name() {
        use std::path::Path;

        // `general.name` outranks the file name, which the blessed files make
        // moot and a renamed copy does not.
        let moe = Path::new("some-other-name.gguf");
        assert_eq!(
            Model::identify(Arch::Moe, Some("Qwen3.6-35B-A3B"), Some(moe)),
            Some(Model::Qwen35BA3B)
        );
        // A conversion onto the MoE graph that names no checkpoint is not one:
        // the arch is shared by anything converted to it, so it identifies
        // nothing on its own and the file keeps reporting under its own name.
        assert_eq!(Model::identify(Arch::Moe, None, None), None);
        assert_eq!(
            Model::identify(Arch::Moe, Some("my-finetune"), Some(moe)),
            None
        );
        // The arch narrows the candidates before any name is read, so a dense
        // file claiming the MoE checkpoint's name matches nothing: a name cannot
        // make a file the other graph, and the dense names are not in it.
        assert_eq!(
            Model::identify(Arch::Dense, Some("Qwen3.6-35B-A3B"), None),
            None
        );

        // A whole checkpoint name is required — a bare release series is not one.
        // The MoE case is the sharp one: that architecture has a single
        // candidate, so a stray "3.6" needs no ambiguity to hand someone's
        // finetune an official checkpoint's identity.
        for stray in ["MyMoE-3.6", "3.6", "my-3.6-merge", "Qwen3.6"] {
            assert_eq!(
                Model::identify(Arch::Moe, Some(stray), None),
                None,
                "{stray}"
            );
        }
        for stray in ["Qwen3.6-14B", "some-3.8-thing", "3.8-27b"] {
            assert_eq!(
                Model::identify(Arch::Dense, Some(stray), None),
                None,
                "{stray}"
            );
        }
        // The real MoE name still identifies, in any case.
        assert_eq!(
            Model::identify(Arch::Moe, Some("qwen3.6-35b-a3b (Q8_0)"), None),
            Some(Model::Qwen35BA3B)
        );

        // general.name as both blessed dense files carry it.
        assert_eq!(
            Model::identify(Arch::Dense, Some("Qwen3.6-27B"), None),
            Some(Model::Qwen27B)
        );
        assert_eq!(
            Model::identify(Arch::Dense, Some("Qwen3.8-27B"), None),
            Some(Model::Qwen3827B)
        );
        // A re-quantized conversion that kept the whole name inside its own.
        assert_eq!(
            Model::identify(Arch::Dense, Some("Qwen3.6-27B-Instruct"), None),
            Some(Model::Qwen27B)
        );
        assert_eq!(
            Model::identify(Arch::Dense, Some("Qwen3.8-27B-Instruct (imatrix)"), None),
            Some(Model::Qwen3827B)
        );
        // No general.name: the file name answers instead — but only when it
        // spells a whole checkpoint name, quant suffix and directories aside.
        for (path, expected) in [
            ("/models/Qwen3.8-27B-Q8_0.gguf", Some(Model::Qwen3827B)),
            ("/models/Qwen3.6-27B-Q4_K_M.gguf", Some(Model::Qwen27B)),
            ("qwen3.8-27b.gguf", Some(Model::Qwen3827B)),
            // A release digit is NOT a checkpoint name: this is somebody's 14B
            // finetune, and calling it the official 27B would serve unchecked
            // weights under an official name.
            ("My-Qwen3.6-14B-finetune.gguf", None),
            ("qwen-3.8-something.gguf", None),
        ] {
            assert_eq!(
                Model::identify(Arch::Dense, None, Some(Path::new(path))),
                expected,
                "{path}"
            );
        }
        // The MoE file name identifies its own checkpoint, and never a dense one.
        assert_eq!(
            Model::identify(
                Arch::Moe,
                None,
                Some(Path::new("Qwen3.6-35B-A3B-Q4_K_M.gguf"))
            ),
            Some(Model::Qwen35BA3B)
        );

        // A name that spells two checkpoints identifies as neither: an ambiguous
        // name is where guessing by table order is worst.
        assert_eq!(
            Model::identify(
                Arch::Dense,
                None,
                Some(Path::new("Qwen3.6-27B-vs-Qwen3.8-27B.gguf"))
            ),
            None
        );
        assert_eq!(
            Model::identify(Arch::Dense, Some("Qwen3.6 and Qwen3.8 merge"), None),
            None
        );
        // A dense file that names no release is not guessed at.
        assert_eq!(
            Model::identify(
                Arch::Dense,
                Some("mymodel"),
                Some(Path::new("mymodel.gguf"))
            ),
            None
        );
    }

    /// Qwen3.8-Flash-Next is the one checkpoint whose file spells its name
    /// differently from its repo and its API id: the GGUF's `general.name` is
    /// "Qwen3.8 Flash Next" with spaces. Both spellings identify it — names are
    /// compared with spaces folded onto hyphens — and the fold buys no
    /// looseness anywhere else: a whole checkpoint name must still appear.
    #[test]
    fn the_qwen4exp_checkpoint_identifies_under_both_of_its_spellings() {
        use std::path::Path;

        for name in [
            "Qwen3.8 Flash Next",
            "Qwen3.8-Flash-Next",
            "qwen3.8 flash next",
            // Unsloth's own file names, as the quant folder spells them.
            "Qwen3.8-Flash-Next-UD-Q4_K_XL",
        ] {
            assert_eq!(
                Model::identify(Arch::Qwen4Exp, Some(name), None),
                Some(Model::Qwen38FlashNext),
                "{name}"
            );
        }
        // The shipped first shard, by file name alone.
        assert_eq!(
            Model::identify(
                Arch::Qwen4Exp,
                None,
                Some(Path::new(
                    "/hub/UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf"
                ))
            ),
            Some(Model::Qwen38FlashNext)
        );

        // Somebody else's qwen4exp conversion is not this checkpoint, however
        // much of the release series or the word "Flash" its name borrows.
        // qwen4exp has a single candidate, so — as with the MoE graph — a
        // stray fragment needs no ambiguity to hand a finetune an official
        // identity.
        for stray in [
            "3.8",
            "Qwen3.8",
            "Flash Next",
            "flash next",
            "My-Qwen3.8-Flash-14B",
            "Qwen4-Next",
        ] {
            assert_eq!(
                Model::identify(Arch::Qwen4Exp, Some(stray), None),
                None,
                "{stray}"
            );
        }
        // A re-quantizer that kept the whole name inside its own still
        // identifies, which is what the substring pass exists for — spelled the
        // way the release spells it, with hyphens.
        assert_eq!(
            Model::identify(Arch::Qwen4Exp, Some("Qwen3.8-Flash-Next (imatrix)"), None),
            Some(Model::Qwen38FlashNext)
        );
        // The SPACE spelling plus a suffix is not the same thing: only the
        // whole-name comparison folds spaces, so this reads as prose mentioning
        // the checkpoint rather than as the checkpoint. Deliberate — the
        // alternative makes "Qwen3.6 27B MyFinetune" the official 27B.
        assert_eq!(
            Model::identify(Arch::Qwen4Exp, Some("Qwen3.8 Flash Next (imatrix)"), None),
            None
        );

        // The arch narrows first, so the qwen4exp name never lands on a dense
        // or MoE file, and the dense names never land on this one.
        assert_eq!(
            Model::identify(Arch::Dense, Some("Qwen3.8 Flash Next"), None),
            None
        );
        assert_eq!(
            Model::identify(Arch::Qwen4Exp, Some("Qwen3.8-27B"), None),
            None
        );
        // A qwen4exp file that names nothing identifies as nothing; the caller
        // falls back to `Arch::model` with a warning.
        assert_eq!(Model::identify(Arch::Qwen4Exp, Some("mymodel"), None), None);
    }

    /// Only the WHOLE-name comparison folds spaces onto hyphens. The substring
    /// pass stays literal, so a name that merely mentions the checkpoint it was
    /// derived from — spelled the way prose spells it, with spaces — is not that
    /// checkpoint. Folding both passes would hand every "<official> <suffix>"
    /// finetune an official identity, which is the failure the whole-name
    /// requirement exists to prevent.
    #[test]
    fn the_space_fold_applies_to_the_whole_name_comparison_only() {
        use std::path::Path;

        // Space-spelled prose around a checkpoint name: a mention, not a claim.
        for stray in [
            "Qwen3.6 27B MyFinetune",
            "Qwen3.8 27B Coder",
            "distilled from Qwen3.6 27B",
        ] {
            assert_eq!(
                Model::identify(Arch::Dense, Some(stray), None),
                None,
                "{stray}"
            );
            let file = format!("{stray}.gguf");
            assert_eq!(
                Model::identify(Arch::Dense, None, Some(Path::new(&file))),
                None,
                "{stray}"
            );
        }

        // The fold still does its one job: the qwen4exp GGUF's space-spelled
        // `general.name` is the checkpoint's name exactly, so it identifies.
        assert_eq!(
            Model::identify(Arch::Qwen4Exp, Some("Qwen3.8 Flash Next"), None),
            Some(Model::Qwen38FlashNext)
        );
        // And a real file name — which spells the release the way the release
        // spells it, with hyphens — identifies through the literal pass.
        assert_eq!(
            Model::identify(
                Arch::Qwen4Exp,
                None,
                Some(Path::new(
                    "Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf"
                ))
            ),
            Some(Model::Qwen38FlashNext)
        );
    }

    fn scratch(label: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("xwen_hub_{}_{label}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// The hub's on-disk folder for a repo: `/` becomes `--` under a
    /// `models--` prefix.
    fn repo_dir(root: &Path, repo: &str) -> PathBuf {
        root.join(format!("models--{}", repo.replace('/', "--")))
    }

    fn install(root: &Path, commit: &str, repo_id: &str, file: &str) {
        let repo = repo_dir(root, repo_id);
        let blobs = repo.join("blobs");
        let snap = repo.join("snapshots").join(commit);
        std::fs::create_dir_all(&blobs).unwrap();
        std::fs::create_dir_all(&snap).unwrap();
        std::fs::create_dir_all(repo.join("refs")).unwrap();
        std::fs::write(blobs.join("aa00"), b"gguf bytes").unwrap();
        std::os::unix::fs::symlink(Path::new("../../blobs/aa00"), snap.join(file)).unwrap();
        // Bare hash, no trailing newline: hf-hub reads this verbatim.
        std::fs::write(repo.join("refs/main"), commit).unwrap();
    }

    /// A commit that moved `refs/main` must not orphan what was already
    /// cached: the files the hub reports unchanged at the new commit are linked
    /// into its snapshot from any older snapshot, and nothing else is. Without
    /// this a 2 GB sidecar fetched into a repo whose branch had moved cost a
    /// second download of the 49 GB trunk beside it.
    #[test]
    fn a_moved_ref_carries_the_unchanged_files_forward() {
        let root = scratch("carry");
        let repo = repo_dir(&root, "owner/repo");
        let blobs = repo.join("blobs");
        let old = repo.join("snapshots/old1");
        let older = repo.join("snapshots/old0");
        let new = repo.join("snapshots/new2");
        for dir in [&blobs, &old.join("sub"), &older, &new] {
            std::fs::create_dir_all(dir).unwrap();
        }
        let pointer = |snap: &Path, file: &str, blob: &str, up: &str| {
            std::fs::write(blobs.join(blob), blob.as_bytes()).unwrap();
            std::os::unix::fs::symlink(format!("{up}blobs/{blob}"), snap.join(file)).unwrap();
        };
        pointer(&old, "trunk-1.gguf", "aa", "../../");
        pointer(&old, "changed.gguf", "cc", "../../");
        pointer(&old, "gone.gguf", "dd", "../../");
        pointer(&old, "sidecar.gguf", "ee", "../../");
        pointer(&old.join("sub"), "nested.json", "ff", "../../../");
        // A file only an older snapshot still holds is a candidate too.
        pointer(&older, "trunk-2.gguf", "bb", "../../");
        // A plain file in a snapshot is nobody's pointer and stays put.
        std::fs::write(old.join("stray.txt"), b"x").unwrap();
        // What the fetch itself just wrote: the new sidecar, a different blob.
        pointer(&new, "sidecar.gguf", "e2", "../../");

        // A file only the older snapshot holds, which the hub cannot answer
        // for, and one whose place in the new snapshot is a dead pointer.
        pointer(&older, "stale.gguf", "9a", "../../");
        pointer(&old, "relinked.gguf", "ab", "../../");
        std::os::unix::fs::symlink("../../blobs/absent", new.join("relinked.gguf")).unwrap();

        let asked = std::cell::RefCell::new(Vec::new());
        let report = carry_into(&repo, "new2", Some("old1"), |name| {
            asked.borrow_mut().push(name.to_string());
            match name {
                "trunk-1.gguf" => Ok(Some("aa".into())),
                "trunk-2.gguf" => Ok(Some("bb".into())),
                "changed.gguf" => Ok(Some("c9".into())),
                "sub/nested.json" => Ok(Some("ff".into())),
                "relinked.gguf" => Ok(Some("ab".into())),
                _ => Err("offline".into()),
            }
        });
        // A dead pointer in a file's place is replaced, not a failure: a
        // retry would meet the same dead pointer.
        assert_eq!(
            report.carried,
            [
                "relinked.gguf",
                "sub/nested.json",
                "trunk-1.gguf",
                "trunk-2.gguf"
            ]
        );
        // What went wrong with a file of the live snapshot is a failure; with
        // a file only an older snapshot holds it is a note.
        assert_eq!(report.failed, [("gone.gguf".into(), "offline".into())]);
        assert_eq!(report.unchecked, [("stale.gguf".into(), "offline".into())]);
        // A live file that is another blob upstream is named, not failed.
        assert_eq!(report.changed, ["changed.gguf"]);
        std::fs::remove_file(older.join("stale.gguf")).unwrap();
        // Nothing of the relink is left beside the pointer.
        let names: Vec<_> = std::fs::read_dir(&new)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().into_string().unwrap())
            .filter(|name| name.contains("relink"))
            .collect();
        assert_eq!(names, ["relinked.gguf"]);
        for (file, blob) in [
            ("relinked.gguf", "ab"),
            ("trunk-1.gguf", "aa"),
            ("trunk-2.gguf", "bb"),
            ("sub/nested.json", "ff"),
            // Untouched: the fetch's own file is not replaced by the old one.
            ("sidecar.gguf", "e2"),
        ] {
            assert_eq!(
                std::fs::read(new.join(file)).unwrap(),
                blob.as_bytes(),
                "{file}"
            );
        }
        // The links are hf-hub's own form, built from the blob and the depth.
        assert_eq!(
            std::fs::read_link(new.join("trunk-1.gguf")).unwrap(),
            Path::new("../../blobs/aa")
        );
        assert_eq!(
            std::fs::read_link(new.join("sub/nested.json")).unwrap(),
            Path::new("../../../blobs/ff")
        );
        // A file that changed, or that the hub could not vouch for, stays
        // missing so the next lookup fetches the real one.
        for file in ["changed.gguf", "gone.gguf", "stray.txt"] {
            assert!(new.join(file).symlink_metadata().is_err(), "{file}");
        }
        // Nothing is asked about a file the new snapshot already has.
        assert!(!asked.borrow().iter().any(|name| name == "sidecar.gguf"));

        // A later pass retries exactly what is still missing, so a failed
        // question is not the end of it.
        asked.borrow_mut().clear();
        let again = carry_into(&repo, "new2", Some("old1"), |name| {
            asked.borrow_mut().push(name.to_string());
            match name {
                "gone.gguf" => Ok(Some("dd".into())),
                _ => Err("offline".into()),
            }
        });
        assert_eq!(again.carried, ["gone.gguf"]);
        let mut asked = asked.into_inner();
        asked.sort();
        assert_eq!(asked, ["changed.gguf", "gone.gguf"]);
        // A repo that is not there, or a commit that is not a commit name, is
        // nothing to carry and not an error.
        assert!(
            carry_into(&root.join("absent"), "new2", None, |_| Ok(Some(
                "aa".into()
            )))
            .carried
            .is_empty()
        );
        assert!(
            carry_into(&repo, "../new2", None, |_| Ok(Some("aa".into())))
                .carried
                .is_empty()
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    /// Two processes carrying the same file race on one link. The loser finds
    /// the winner's pointer and it counts as carried when it names the same
    /// blob; a pointer to another blob is left alone and never overwritten.
    #[test]
    fn an_existing_pointer_to_the_same_blob_is_success() {
        let root = scratch("link-exists");
        let repo = repo_dir(&root, "owner/repo");
        std::fs::create_dir_all(repo.join("blobs")).unwrap();
        std::fs::write(repo.join("blobs/aa"), b"a").unwrap();
        std::fs::write(repo.join("blobs/bb"), b"b").unwrap();
        let canon = std::fs::canonicalize(&repo).unwrap();
        let blob = verified_blob(&canon, "aa").unwrap();
        let rel = Path::new("x.gguf");
        assert_eq!(
            link_pointer(&canon, "c1", rel, &blob).unwrap(),
            LinkOutcome::Linked
        );
        assert_eq!(
            link_pointer(&canon, "c1", rel, &blob).unwrap(),
            LinkOutcome::AlreadyThere
        );
        let other = verified_blob(&canon, "bb").unwrap();
        assert_eq!(
            link_pointer(&canon, "c1", rel, &other).unwrap(),
            LinkOutcome::Occupied
        );
        assert_eq!(
            std::fs::read(repo.join("snapshots/c1/x.gguf")).unwrap(),
            b"a"
        );
        // A plain file in the pointer's place is left alone too.
        std::fs::write(repo.join("snapshots/c1/plain.gguf"), b"p").unwrap();
        assert_eq!(
            link_pointer(&canon, "c1", Path::new("plain.gguf"), &other).unwrap(),
            LinkOutcome::Occupied
        );
        assert_eq!(
            std::fs::read(repo.join("snapshots/c1/plain.gguf")).unwrap(),
            b"p"
        );
        // A link to a blob that is gone is the one thing replaced.
        std::os::unix::fs::symlink("../../blobs/gone", repo.join("snapshots/c1/dead.gguf"))
            .unwrap();
        assert_eq!(
            link_pointer(&canon, "c1", Path::new("dead.gguf"), &other).unwrap(),
            LinkOutcome::Linked
        );
        assert_eq!(
            std::fs::read_link(repo.join("snapshots/c1/dead.gguf")).unwrap(),
            Path::new("../../blobs/bb")
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    /// Neither end of a carried link may leave the repo directory: not a blob
    /// that is itself a link, not a symlinked `blobs/`, and not a write
    /// through a symlinked snapshot directory.
    #[test]
    fn a_link_never_leaves_the_repo_directory() {
        let root = scratch("link-escape");
        let repo = repo_dir(&root, "owner/repo");
        let outside = root.join("outside");
        std::fs::create_dir_all(&outside).unwrap();
        std::fs::write(outside.join("aa"), b"elsewhere").unwrap();
        std::fs::create_dir_all(repo.join("blobs")).unwrap();
        std::os::unix::fs::symlink(outside.join("aa"), repo.join("blobs/aa")).unwrap();
        let canon = std::fs::canonicalize(&repo).unwrap();
        assert!(verified_blob(&canon, "aa").is_none(), "a linked blob");
        assert!(verified_blob(&canon, "..").is_none(), "a path for an etag");
        std::fs::write(repo.join("blobs/bb"), b"b").unwrap();
        let blob = verified_blob(&canon, "bb").unwrap();

        std::fs::create_dir_all(repo.join("snapshots")).unwrap();
        std::os::unix::fs::symlink(&outside, repo.join("snapshots/c1")).unwrap();
        assert!(link_pointer(&canon, "c1", Path::new("x.gguf"), &blob).is_err());
        assert!(outside.join("x.gguf").symlink_metadata().is_err());
        assert!(link_pointer(&canon, "c2", Path::new("../x.gguf"), &blob).is_err());

        let linked = scratch("link-escape-blobs");
        let repo = repo_dir(&linked, "owner/repo");
        std::fs::create_dir_all(&repo).unwrap();
        std::os::unix::fs::symlink(&outside, repo.join("blobs")).unwrap();
        let canon = std::fs::canonicalize(&repo).unwrap();
        assert!(verified_blob(&canon, "aa").is_none(), "a symlinked blobs/");
        let _ = std::fs::remove_dir_all(&root);
        let _ = std::fs::remove_dir_all(&linked);
    }

    #[test]
    fn pointer_targets_follow_hf_hubs_depth() {
        assert_eq!(
            pointer_target(Path::new("a.gguf"), "e1"),
            Path::new("../../blobs/e1")
        );
        assert_eq!(
            pointer_target(Path::new("text_encoder/model.safetensors"), "e1"),
            Path::new("../../../blobs/e1")
        );
        assert_eq!(relative_file("a/b.json"), Some(PathBuf::from("a/b.json")));
        for bad in ["", "/etc/passwd", "../a", "a/../b", "./a"] {
            assert_eq!(relative_file(bad), None, "{bad:?}");
        }
    }

    /// The ref is read verbatim, as hf-hub reads it, and only a bare commit
    /// name is ever walked: a value hf-hub could not resolve is a miss here
    /// too, and a path-like value never becomes a path.
    #[test]
    fn the_ref_is_a_bare_commit_name_or_nothing() {
        let root = scratch("ref-shape");
        let repo = repo_dir(&root, "owner/repo");
        std::fs::create_dir_all(repo.join("refs")).unwrap();
        assert_eq!(ref_commit(&repo), None);
        for (text, want) in [
            ("cafe01", Some("cafe01")),
            ("cafe01\n", None),
            ("", None),
            ("..", None),
            ("a/b", None),
            ("../../etc", None),
        ] {
            std::fs::write(repo.join("refs/main"), text).unwrap();
            assert_eq!(ref_commit(&repo).as_deref(), want, "{text:?}");
        }
        // Reading never rewrites it.
        assert_eq!(std::fs::read(repo.join("refs/main")).unwrap(), b"../../etc");
        let _ = std::fs::remove_dir_all(&root);
    }

    /// A miss whose blob the hub names is already cached is a link, not a
    /// download, and the path handed back is the snapshot's.
    #[test]
    fn a_cached_blob_is_adopted_instead_of_downloaded() {
        let root = scratch("adopt");
        let repo = repo_dir(&root, "owner/repo");
        std::fs::create_dir_all(repo.join("blobs")).unwrap();
        std::fs::write(repo.join("blobs/aa"), b"trunk").unwrap();
        let path = adopt_cached_blob(&repo, "c2", "sub/t.gguf", "aa").unwrap();
        assert_eq!(path, repo.join("snapshots/c2/sub/t.gguf"));
        assert_eq!(std::fs::read(&path).unwrap(), b"trunk");
        // Adopting again is the same answer, not an error.
        assert_eq!(
            adopt_cached_blob(&repo, "c2", "sub/t.gguf", "aa").unwrap(),
            path
        );
        // A blob that is not cached leaves the file to the download.
        assert!(adopt_cached_blob(&repo, "c2", "u.gguf", "bb").is_none());
        assert!(repo.join("snapshots/c2/u.gguf").symlink_metadata().is_err());
        assert!(adopt_cached_blob(&repo, "c2/..", "u.gguf", "aa").is_none());
        let _ = std::fs::remove_dir_all(&root);
    }

    /// A hub on the loopback interface, serving what hf-hub asks of the real
    /// one: `GET /<repo>/resolve/<revision>/<file>` with a `Range`, answered
    /// with the commit, the etag and the size of the file at that revision.
    struct FakeHub {
        endpoint: String,
        state: std::sync::Arc<std::sync::Mutex<FakeHubState>>,
    }

    #[derive(Default)]
    struct FakeHubState {
        /// The commit `main` is at.
        main: String,
        /// `(commit, file)` to `(etag, bytes)`.
        files: std::collections::HashMap<(String, String), (String, Vec<u8>)>,
        /// `(revision as asked, file)` pairs answered with a 500.
        failing: std::collections::HashSet<(String, String)>,
        /// Every request served: revision as asked, file, `Range` value.
        requests: Vec<(String, String, String)>,
    }

    impl FakeHub {
        fn start(main: &str) -> Self {
            use std::io::{Read, Write};
            let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let endpoint = format!("http://{}", listener.local_addr().unwrap());
            let state = std::sync::Arc::new(std::sync::Mutex::new(FakeHubState {
                main: main.to_string(),
                ..Default::default()
            }));
            let served = state.clone();
            std::thread::spawn(move || {
                for stream in listener.incoming() {
                    let Ok(mut stream) = stream else { continue };
                    let mut head = Vec::new();
                    let mut byte = [0u8; 1];
                    while !head.ends_with(b"\r\n\r\n") {
                        match stream.read(&mut byte) {
                            Ok(1) => head.push(byte[0]),
                            _ => break,
                        }
                    }
                    let head = String::from_utf8_lossy(&head).to_string();
                    let path = head.split_whitespace().nth(1).unwrap_or_default();
                    let range = head
                        .lines()
                        .find_map(|line| {
                            let (name, value) = line.split_once(':')?;
                            name.eq_ignore_ascii_case("range")
                                .then(|| value.trim().to_string())
                        })
                        .unwrap_or_default();
                    let (revision, file) = path
                        .split_once("/resolve/")
                        .and_then(|(_, rest)| rest.split_once('/'))
                        .unwrap_or_default();
                    let mut state = served.lock().unwrap();
                    state
                        .requests
                        .push((revision.to_string(), file.to_string(), range.clone()));
                    let commit = if revision == "main" {
                        state.main.clone()
                    } else {
                        revision.to_string()
                    };
                    let failing = state
                        .failing
                        .contains(&(revision.to_string(), file.to_string()));
                    let found = state.files.get(&(commit.clone(), file.to_string()));
                    let response = match found {
                        _ if failing => b"HTTP/1.1 500 Internal Server Error\r\n\
                              content-length: 0\r\nconnection: close\r\n\r\n"
                            .to_vec(),
                        None => b"HTTP/1.1 404 Not Found\r\n\
                              content-length: 0\r\nconnection: close\r\n\r\n"
                            .to_vec(),
                        Some((etag, bytes)) => {
                            let (from, to) = range
                                .trim_start_matches("bytes=")
                                .split_once('-')
                                .unwrap_or_default();
                            let from: usize = from.parse().unwrap_or(0);
                            let to = to.parse().unwrap_or(bytes.len() - 1).min(bytes.len() - 1);
                            let body = &bytes[from..=to];
                            let mut response = format!(
                                "HTTP/1.1 206 Partial Content\r\nx-repo-commit: {commit}\r\n\
                                 etag: \"{etag}\"\r\ncontent-range: bytes {from}-{to}/{}\r\n\
                                 content-length: {}\r\nconnection: close\r\n\r\n",
                                bytes.len(),
                                body.len()
                            )
                            .into_bytes();
                            response.extend_from_slice(body);
                            response
                        }
                    };
                    drop(state);
                    let _ = stream.write_all(&response);
                }
            });
            Self { endpoint, state }
        }

        fn publish(&self, commit: &str, file: &str, etag: &str, bytes: &[u8]) {
            self.state.lock().unwrap().files.insert(
                (commit.to_string(), file.to_string()),
                (etag.to_string(), bytes.to_vec()),
            );
        }

        fn fail(&self, revision: &str, file: &str, failing: bool) {
            let key = (revision.to_string(), file.to_string());
            let mut state = self.state.lock().unwrap();
            if failing {
                state.failing.insert(key);
            } else {
                state.failing.remove(&key);
            }
        }

        /// The requests served since the last call, oldest first.
        fn take_requests(&self) -> Vec<(String, String, String)> {
            std::mem::take(&mut self.state.lock().unwrap().requests)
        }

        fn fetch(&self, root: &Path, file: &str) -> Result<PathBuf> {
            fetch_file(
                Cache::new(root.to_path_buf()),
                Some(self.endpoint.clone()),
                false,
                "owner/repo",
                file,
            )
        }
    }

    /// A cache holding a two-shard trunk and a file the hub has since
    /// deleted at commit `c1`, and a hub whose `main` is at `c2` with the
    /// trunk unchanged and a sidecar the cache does not have.
    fn trunk_cached_sidecar_upstream(label: &str) -> (PathBuf, PathBuf, FakeHub) {
        // The cache root sits one level down, so the token hf-hub looks for
        // beside it is inside the scratch directory too.
        let root = scratch(label).join("hub");
        let repo = repo_dir(&root, "owner/repo");
        let old = repo.join("snapshots/c1");
        for dir in [repo.join("blobs"), repo.join("refs"), old.clone()] {
            std::fs::create_dir_all(dir).unwrap();
        }
        for (file, blob) in [("m-1.gguf", "aa"), ("m-2.gguf", "bb"), ("gone.gguf", "dd")] {
            std::fs::write(repo.join("blobs").join(blob), blob.as_bytes()).unwrap();
            std::os::unix::fs::symlink(format!("../../blobs/{blob}"), old.join(file)).unwrap();
        }
        std::fs::write(repo.join("refs/main"), "c1").unwrap();
        let hub = FakeHub::start("c2");
        hub.publish("c2", "m-1.gguf", "aa", b"aa");
        hub.publish("c2", "m-2.gguf", "bb", b"bb");
        hub.publish("c2", "side.gguf", "e2", b"the sidecar");
        (root, repo, hub)
    }

    /// Fetching a sidecar at a commit the trunk has not been carried to must
    /// not leave the trunk unfindable. When the hub cannot say what one shard
    /// is at the new commit, the fetch is an error after one more try, the
    /// ref stays on the snapshot that holds the whole trunk, and the sidecar
    /// stays downloaded; the next fetch finishes without downloading anything.
    #[test]
    fn a_sidecar_fetch_never_hides_a_trunk_it_could_not_carry() {
        let (root, repo, hub) = trunk_cached_sidecar_upstream("sidecar-carry");
        let shards = ["m-1.gguf", "m-2.gguf"];
        hub.fail("c2", "m-2.gguf", true);

        let err = hub.fetch(&root, "side.gguf").unwrap_err();
        let text = format!("{err:#}");
        assert!(text.contains("m-2.gguf"), "{text}");
        assert!(text.contains("refs/main was left where it was"), "{text}");
        // The trunk still resolves, from the snapshot it was in.
        assert_eq!(ref_commit(&repo).as_deref(), Some("c1"));
        let set = cached_set_in(&repo, &shards).unwrap();
        assert!(
            set.iter()
                .all(|path| path.starts_with(repo.join("snapshots/c1")))
        );
        // The download is kept, in the snapshot of the commit it came from.
        assert_eq!(
            std::fs::read(repo.join("snapshots/c2/side.gguf")).unwrap(),
            b"the sidecar"
        );
        // Only a branch has a ref.
        assert_eq!(std::fs::read_dir(repo.join("refs")).unwrap().count(), 1);
        let requests = hub.take_requests();
        // `main` is asked once, for the commit; the bytes come from the commit.
        let on_main: Vec<_> = requests.iter().filter(|r| r.0 == "main").collect();
        assert_eq!(on_main.len(), 1, "{requests:?}");
        assert_eq!(on_main[0].2, "bytes=0-0");
        let bodies: Vec<_> = requests.iter().filter(|r| r.2 != "bytes=0-0").collect();
        assert_eq!(bodies.len(), 1, "{requests:?}");
        assert_eq!(
            (bodies[0].0.as_str(), bodies[0].1.as_str()),
            ("c2", "side.gguf")
        );
        // The shard that could not be checked was asked about twice.
        let asked = |file: &str| requests.iter().filter(|r| r.1 == file).count();
        assert_eq!(asked("m-2.gguf"), 2, "{requests:?}");

        // The hub answers again: the sidecar is adopted, the trunk carried,
        // and only then does the ref move. Nothing is downloaded.
        hub.fail("c2", "m-2.gguf", false);
        let path = hub.fetch(&root, "side.gguf").unwrap();
        assert_eq!(path, repo.join("snapshots/c2/side.gguf"));
        assert_eq!(ref_commit(&repo).as_deref(), Some("c2"));
        let set = cached_set_in(&repo, &shards).unwrap();
        assert!(
            set.iter()
                .all(|path| path.starts_with(repo.join("snapshots/c2")))
        );
        assert_eq!(cached_file_at(&root, "owner/repo", "side.gguf"), Some(path));
        let requests = hub.take_requests();
        assert!(requests.iter().all(|r| r.2 == "bytes=0-0"), "{requests:?}");
        // A file the commit no longer has is not carried and not a failure.
        assert!(
            repo.join("snapshots/c2/gone.gguf")
                .symlink_metadata()
                .is_err()
        );
        let _ = std::fs::remove_dir_all(root.parent().unwrap());
    }

    /// A miss downloads from the commit `main` named when it was asked, and
    /// the lookups find the file once the fetch returns.
    #[test]
    fn a_miss_downloads_at_the_commit_and_publishes_it() {
        let (root, repo, hub) = trunk_cached_sidecar_upstream("pinned-download");
        let path = hub.fetch(&root, "side.gguf").unwrap();
        assert_eq!(path, repo.join("snapshots/c2/side.gguf"));
        assert_eq!(std::fs::read(&path).unwrap(), b"the sidecar");
        assert_eq!(std::fs::read(repo.join("refs/main")).unwrap(), b"c2");
        assert_eq!(std::fs::read_dir(repo.join("refs")).unwrap().count(), 1);
        assert!(cached_set_in(&repo, &["m-1.gguf", "m-2.gguf", "side.gguf"]).is_some());
        let requests = hub.take_requests();
        assert_eq!(
            requests.iter().filter(|r| r.0 == "main").count(),
            1,
            "{requests:?}"
        );
        let _ = std::fs::remove_dir_all(root.parent().unwrap());
    }

    /// Only a file of the snapshot the ref names can fail a fetch. A file that
    /// just an older snapshot holds, and that the hub cannot answer for, is
    /// left where it is: the lookups could not find it before the fetch
    /// either. A trunk shard that is another blob upstream is left behind
    /// with the ref moved, and a commit ref that was in the cache before the
    /// fetch is still there after it.
    #[test]
    fn only_the_live_snapshots_files_can_fail_a_fetch() {
        let (root, repo, hub) = trunk_cached_sidecar_upstream("older-snapshot");
        let older = repo.join("snapshots/c0");
        std::fs::create_dir_all(&older).unwrap();
        std::fs::write(repo.join("blobs/9a"), b"9a").unwrap();
        std::os::unix::fs::symlink("../../blobs/9a", older.join("stale.gguf")).unwrap();
        hub.fail("c2", "stale.gguf", true);
        hub.publish("c2", "m-2.gguf", "b9", b"other bytes");
        std::fs::write(repo.join("refs/c2"), "c2").unwrap();

        let path = hub.fetch(&root, "side.gguf").unwrap();
        assert_eq!(path, repo.join("snapshots/c2/side.gguf"));
        assert_eq!(ref_commit(&repo).as_deref(), Some("c2"));
        assert!(cached_set_in(&repo, &["m-1.gguf", "side.gguf"]).is_some());
        for left in ["m-2.gguf", "stale.gguf"] {
            assert!(
                repo.join("snapshots/c2")
                    .join(left)
                    .symlink_metadata()
                    .is_err(),
                "{left}"
            );
        }
        assert_eq!(std::fs::read(repo.join("refs/c2")).unwrap(), b"c2");
        let _ = std::fs::remove_dir_all(root.parent().unwrap());
    }

    /// A hub that cannot say what `main` is fails the fetch on that one
    /// request, and the cache is as it was.
    #[test]
    fn a_hub_that_cannot_answer_is_asked_once() {
        let (root, repo, hub) = trunk_cached_sidecar_upstream("asked-once");
        hub.fail("main", "side.gguf", true);
        let err = hub.fetch(&root, "side.gguf").unwrap_err();
        assert!(format!("{err:#}").contains("fetching owner/repo/side.gguf"));
        assert_eq!(hub.take_requests().len(), 1);
        assert_eq!(ref_commit(&repo).as_deref(), Some("c1"));
        assert!(repo.join("snapshots/c2").symlink_metadata().is_err());
        let _ = std::fs::remove_dir_all(root.parent().unwrap());
    }

    /// A ref that cannot be written is the fetch's error: a fetch that
    /// returned a path the lookups cannot find would be asked for again on
    /// every run.
    #[test]
    fn a_ref_that_cannot_be_written_fails_the_fetch() {
        let root = scratch("ref-unwritable");
        let repo = repo_dir(&root, "owner/repo");
        std::fs::create_dir_all(repo.join("snapshots/c2")).unwrap();
        // A plain file where the `refs` directory belongs.
        std::fs::write(repo.join("refs"), b"").unwrap();
        let cache_repo = Cache::new(root.clone()).model("owner/repo".to_string());
        let err =
            publish_commit(&cache_repo, "owner/repo", &repo, "c2", None, |_| Ok(None)).unwrap_err();
        assert!(format!("{err:#}").contains("refs/main at c2"), "{err:#}");
        let _ = std::fs::remove_dir_all(&root);
    }

    /// One file's lookup holds the ref to the rule a set's does: a ref that
    /// is not a bare commit name is a miss, even where joining it onto the
    /// snapshot directory would land on a file.
    #[test]
    fn a_lookup_never_walks_a_ref_that_is_not_a_commit_name() {
        let root = scratch("ref-walk");
        install(&root, "cafe01", "owner/repo", "m.gguf");
        assert!(cached_file_in(&root, "owner/repo", "m.gguf").is_some());
        let repo = repo_dir(&root, "owner/repo");
        for text in ["../snapshots/cafe01", "cafe01/", "cafe01\n"] {
            std::fs::write(repo.join("refs/main"), text).unwrap();
            assert_eq!(
                cached_file_in(&root, "owner/repo", "m.gguf"),
                None,
                "{text:?}"
            );
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    /// A split checkpoint resolves from the ONE snapshot the ref names: shards
    /// spread over two snapshots are not a set, whichever of them the ref
    /// points at.
    #[test]
    fn a_shard_set_resolves_from_one_snapshot() {
        let root = scratch("one-snapshot");
        let repo = repo_dir(&root, "owner/repo");
        let files = ["m-1.gguf", "m-2.gguf"];
        install(&root, "c1", "owner/repo", files[0]);
        install(&root, "c1", "owner/repo", files[1]);
        let set = cached_set_in(&repo, &files).unwrap();
        assert_eq!(
            set,
            [
                repo.join("snapshots/c1/m-1.gguf"),
                repo.join("snapshots/c1/m-2.gguf")
            ]
        );
        // The ref moved and only shard 1 is at the new commit so far.
        install(&root, "c2", "owner/repo", files[0]);
        assert!(cached_set_in(&repo, &files).is_none());
        // Carrying shard 2 forward completes the set at the new commit.
        let report = carry_into(&repo, "c2", None, |_| Ok(Some("aa00".into())));
        assert_eq!(report.carried, ["m-2.gguf"]);
        let set = cached_set_in(&repo, &files).unwrap();
        assert!(
            set.iter()
                .all(|path| path.starts_with(repo.join("snapshots/c2")))
        );
        assert!(cached_set_in(&repo, &[]).is_none());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn resolves_through_refs_main() {
        let root = scratch("refs");
        let model = Model::Qwen35BA3B;
        install(&root, "cafe01", model.repo(), model.file());
        let path = cached_file_in(&root, model.repo(), model.file()).unwrap();
        assert!(
            path.ends_with("snapshots/cafe01/Qwen3.6-35B-A3B-Q4_K_M.gguf"),
            "{path:?}"
        );
        assert!(cached_file_in(&root, model.repo(), model.drafter_file().unwrap()).is_none());
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn a_dangling_blob_symlink_is_a_miss() {
        let root = scratch("dangling");
        let model = Model::Qwen35BA3B;
        install(&root, "cafe03", model.repo(), model.file());
        std::fs::remove_file(repo_dir(&root, model.repo()).join("blobs/aa00")).unwrap();
        assert!(cached_file_in(&root, model.repo(), model.file()).is_none());
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn a_missing_repo_is_a_miss() {
        let root = scratch("missing");
        let model = Model::Qwen35BA3B;
        assert!(cached_file_in(&root, model.repo(), model.file()).is_none());
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// The two checkpoints resolve to different repos, so a cached 35B never
    /// satisfies a 27B request.
    #[test]
    fn the_two_models_live_in_separate_repos() {
        let root = scratch("separate");
        install(
            &root,
            "cafe05",
            Model::Qwen35BA3B.repo(),
            Model::Qwen35BA3B.file(),
        );
        assert!(
            cached_file_in(&root, Model::Qwen35BA3B.repo(), Model::Qwen35BA3B.file()).is_some()
        );
        assert!(cached_file_in(&root, Model::Qwen27B.repo(), Model::Qwen27B.file()).is_none());
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// A zero-flag run gets the best checkpoint here, not the one bring-up
    /// started on. Pinned because the default is a product decision that lives
    /// in one derive attribute, where nothing else would notice it moving.
    #[test]
    fn the_default_is_flash_next() {
        assert_eq!(Model::default(), Model::Qwen38FlashNext);
        assert_eq!(Model::default().full_name(), "Qwen3.8-Flash-Next");
    }

    /// Serve answers with a checkpoint it can actually run — which, now that
    /// every checkpoint's state has a cache image, is the plain default. The
    /// fallback rule stays because the question it answers stays; what changed
    /// is that nothing takes the fallback branch.
    #[test]
    fn serve_default_is_the_first_servable_checkpoint() {
        let fallback = Model::default_servable();
        assert!(fallback.servable(), "{fallback}");
        // A server must not keep serving an older model for a reason nobody
        // wrote down: while the default is servable the two converge.
        assert_eq!(fallback, Model::default());
    }

    /// `xwen batch` answers with the same zero-flag checkpoint the server does:
    /// both move cache state on their ordinary path — batch snapshots the items'
    /// shared prefix and restores per item, and snapshots again around every
    /// enum-scored option — so both resolve through the same rule.
    ///
    /// Pinned across the two modules rather than inside either: the two defaults
    /// are resolved by different code (`BatchRequest::model`, `run_serve`), and
    /// a batch document written for a server — or resubmitted from one — must
    /// not quietly run on a different checkpoint than the server would have used.
    #[test]
    fn the_batch_default_is_the_serve_default() {
        let absent: crate::batch::BatchRequest =
            serde_json::from_str(r#"{ "items": [] }"#).unwrap();
        assert_eq!(absent.model().unwrap(), Model::default_servable());
        assert_eq!(absent.model().unwrap(), Model::default());
        assert!(absent.model().unwrap().servable());
    }

    #[test]
    fn model_names_round_trip_through_the_cli_spelling() {
        for model in MODELS {
            assert_eq!(model.to_string().parse::<Model>().unwrap(), model);
            // A name a `/v1/models` listing shows is also a `--model`.
            assert_eq!(model.full_name().parse::<Model>().unwrap(), model);
        }
        assert_eq!("35B-A3B".parse::<Model>().unwrap(), Model::Qwen35BA3B);
        assert_eq!("38".parse::<Model>().unwrap(), Model::Qwen3827B);
        assert_eq!("3.8".parse::<Model>().unwrap(), Model::Qwen3827B);
        assert!("70b".parse::<Model>().is_err());
    }
}
