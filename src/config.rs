use anyhow::{Context, Result, bail, ensure};
use candle_core::quantized::gguf_file::{Content, Value};

use crate::tokenizer::LagunaTokenizer;

/// RoPE parameters for one layer type.
#[derive(Debug, Clone)]
pub enum RopeKind {
    /// YaRN-scaled partial rotary. Qwen 3.6 ships no scaling keys, so nothing
    /// builds this today; it is retained for the opt-in long-context work
    /// (TODO P13) and exercised only by rope.rs's own tests.
    Yarn {
        freq_base: f32,
        factor: f32,
        original_ctx: usize,
        beta_fast: f32,
        beta_slow: f32,
        /// mscale applied to cos/sin (config.json `attention_factor`).
        attn_factor: f32,
        n_rot: usize,
    },
    /// Unscaled rope over the first `n_rot` dims; dims `n_rot..head_dim` pass
    /// through unrotated.
    Plain { freq_base: f32, n_rot: usize },
}

/// Which attention a layer runs. Qwen 3.6 is a hybrid: full attention at layer
/// indices where `(il + 1) % full_attention_interval == 0` — 3, 7, 11, … on both
/// shipped checkpoints — and gated DeltaNet everywhere else. Flint mixes the
/// first kind with the third: sliding-window attention on 35 of its 49 layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerKind {
    /// Softmax attention over a KV cache.
    Full,
    /// Gated DeltaNet (linear attention) over a recurrent state.
    Linear,
    /// Softmax attention over the last `window` positions, the current one
    /// included (llama.cpp's `LLAMA_SWA_TYPE_STANDARD`: a key is masked when
    /// `q - k >= window`). Its cache is a ring of `window` slots, a fixed size
    /// whatever the context, so it is state a snapshot copies rather than rows
    /// that grow.
    Swa { window: usize },
}

/// Which graph a checkpoint holds. `qwen35` and `qwen35moe` differ only in the
/// FFN (dense SwiGLU vs MoE on every layer) and share attention, DeltaNet and
/// norms. `qwen4exp` composes the same attention/DeltaNet/MoE blocks under a
/// hyper-connection residual carrier, with sparse (QSA) full-attention layers
/// and an optional per-layer n-gram embedding table (PLE) —
/// see docs/qwen4exp-port.md.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Arch {
    /// Dense FFN — Qwen3.6-27B and Qwen3.8-27B both.
    Dense,
    /// Qwen3.6-35B-A3B — 256 routed experts + one shared expert.
    Moe,
    /// Qwen3.8-Flash-Next — 512 routed experts + one shared expert on every
    /// layer, hyper-connection residuals, QSA attention, PLE.
    Qwen4Exp,
    /// Flint (`flint`) — Recursive's 40B-A2.5B MoE, trained from scratch on a
    /// Qwen3-MoE skeleton. Plain softmax attention on every layer (35 sliding
    /// at window 513 with NEoX rope over the whole 128-wide head, 14 full with
    /// no positional encoding at all), learned per-head attention sinks, two
    /// leading dense SwiGLU layers and 47 MoE layers routed by a SIGMOID with
    /// an ungated shared expert. See [`FlintConfig`] and `src/flint/`.
    Flint,
    /// Qwen3-4B dense (`qwen3`) — the one architecture here that is NOT a
    /// hybrid: full softmax attention on every layer, a dense SwiGLU FFN, no
    /// DeltaNet, no experts, and full NEoX rope over the whole 128-wide head.
    ///
    /// Also the one architecture whose weights are not a GGUF. It is loaded
    /// from a Hugging Face BF16 safetensors directory ([`crate::qwen3`]), so
    /// its config arrives through [`XwenConfig::from_qwen3`] rather than
    /// through [`XwenConfig::from_gguf`].
    Qwen3,
}

/// What a GGUF file turned out to be, from [`XwenConfig::identify`].
///
/// Two variants rather than a bare `Model` because the two carry different
/// authority and every surface reports them differently: one is what the file
/// says it is, the other is a guess the caller has to admit to making. Serve
/// also labels its API model id from the difference — an assumed file answers
/// under its own file name, never under the checkpoint's, so a response cannot
/// claim official weights ran.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Identity {
    /// The file names an official checkpoint — or a `xwen batch` payload named
    /// one and the file did not contradict it.
    Official(crate::hub::Model),
    /// Nothing names a checkpoint, so the architecture's registry entry is
    /// assumed. Callers say so out loud: it decides the chat dialect and the
    /// drafter, and on the dense architecture the two 27B releases are a
    /// coin-flip.
    Assumed(crate::hub::Model),
}

impl Identity {
    /// The checkpoint either way, for the callers that only need to run it.
    pub fn model(self) -> crate::hub::Model {
        match self {
            Identity::Official(model) | Identity::Assumed(model) => model,
        }
    }

    /// The wide prefill chunk this load takes
    /// ([`crate::hub::Model::wide_prefill_chunk`]): the checkpoint's, when the
    /// file is that checkpoint by its name or by the caller's selection. An
    /// ASSUMED file takes none. The width is fitted to the registry file's
    /// memory, and a file that only shares the architecture and the
    /// vocabulary can be any size at any quantization.
    pub fn wide_prefill_chunk(self) -> Option<crate::hub::WidePrefillChunk> {
        match self {
            Identity::Official(model) => model.wide_prefill_chunk(),
            Identity::Assumed(_) => None,
        }
    }
}

/// Activation applied to the DeltaNet z-gate (`attn_gate`'s output) before the
/// gated RMSNorm's final multiply. Resolved at construction — the block never
/// branches per token — because swapping it yields a graph that runs and
/// generates garbage rather than one that fails.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ZGate {
    Silu,
    Sigmoid,
}

/// The floor the renormalized top-k router weight sum is clamped to (2^-14),
/// llama.cpp's clamp and the parity ground truth for the qwen35moe checkpoint.
/// moe.rs's candle-chain fallback applies the same value.
pub const MOE_SUM_FLOOR: f32 = 6.103515625e-5;

/// The narrowest prefill chunk [`Arch::prefill_chunk_at`] will taper to. It is
/// the dense architectures' own fitted width, so a chunk at the floor is one
/// this machine has measured rather than a width nothing has run.
pub const MIN_PREFILL_CHUNK: usize = 512;

/// The chunk widths a prefill span of `len` tokens starting at absolute
/// position `start` is fed in, in order and summing to `len`.
///
/// `chunk_at` answers, for a position, what one forward there may take: usually
/// [`Arch::prefill_chunk_at`], or a pinned width that answers the same at every
/// position. It is asked at each chunk's OWN start, so a span that crosses a
/// tier boundary narrows inside itself, and the last chunk is whatever is left.
/// Every prefill loop in the tree goes through this, so the width a span is fed
/// in cannot differ between the surface that splits it and the one that runs it.
pub fn prefill_span_chunks(
    chunk_at: impl Fn(usize) -> usize,
    start: usize,
    len: usize,
) -> Vec<usize> {
    let mut widths = Vec::new();
    let mut done = 0usize;
    while done < len {
        // A width of zero would not terminate, and one past the end would
        // overrun the span: the tail chunk is the remainder.
        let width = chunk_at(start + done).clamp(1, len - done);
        widths.push(width);
        done += width;
    }
    widths
}

impl Arch {
    /// The prefill chunk for a forward that starts at absolute position `pos`
    /// on a load that holds `wide`: the wide chunk while it applies, else the
    /// architecture's context tiering ([`Arch::prefill_chunk_at`]).
    pub fn wide_chunk_at(&self, wide: Option<crate::hub::WidePrefillChunk>, pos: usize) -> usize {
        crate::hub::WidePrefillChunk::at(wide, pos, self.prefill_chunk_at(pos))
    }

    /// The same for the one-shot paths, which do not tier: the wide chunk
    /// while it applies, else the architecture's fitted width at every
    /// position ([`Arch::prefill_chunk_default`]).
    pub fn wide_chunk_untiered_at(
        &self,
        wide: Option<crate::hub::WidePrefillChunk>,
        pos: usize,
    ) -> usize {
        crate::hub::WidePrefillChunk::at(wide, pos, self.prefill_chunk_default())
    }

    /// The chunk widths a tiered prefill span of `len` tokens starting at
    /// `start` is fed in ([`prefill_span_chunks`] over
    /// [`Arch::wide_chunk_at`]). `pinned` is a width the operator set
    /// (`XWEN_PREFILL_CHUNK`), used at every position when present.
    pub fn span_chunk_widths(
        &self,
        wide: Option<crate::hub::WidePrefillChunk>,
        pinned: Option<usize>,
        start: usize,
        len: usize,
    ) -> Vec<usize> {
        prefill_span_chunks(
            |pos| pinned.unwrap_or_else(|| self.wide_chunk_at(wide, pos)),
            start,
            len,
        )
    }

    /// The chunk widths a one-shot prefill of `len` tokens from position 0 is
    /// fed in ([`prefill_span_chunks`] over [`Arch::wide_chunk_untiered_at`]),
    /// or `pinned` throughout.
    pub fn oneshot_chunk_widths(
        &self,
        wide: Option<crate::hub::WidePrefillChunk>,
        pinned: Option<usize>,
        len: usize,
    ) -> Vec<usize> {
        prefill_span_chunks(
            |pos| pinned.unwrap_or_else(|| self.wide_chunk_untiered_at(wide, pos)),
            0,
            len,
        )
    }

    /// The GGUF `general.architecture` string this variant is parsed from, which
    /// is also the prefix every other metadata key carries.
    pub fn key(&self) -> &'static str {
        match self {
            Arch::Dense => "qwen35",
            Arch::Moe => "qwen35moe",
            Arch::Qwen4Exp => "qwen4exp",
            // Qwen3-4B's own `model_type`, and the string llama.cpp's
            // `qwen3.cpp` registers. Nothing here reads GGUF metadata under it
            // — this build loads the arch from safetensors — but the key is
            // what a GGUF of it would carry, and `from_gguf` names it when it
            // refuses one.
            Arch::Qwen3 => "qwen3",
            Arch::Flint => "flint",
        }
    }

    /// Prompt tokens per prefill forward. The chunk bounds the attention working
    /// set (the sdpa mask and score tile grow with its square) while amortizing
    /// per-forward overhead, and on an MoE checkpoint it is also the expert
    /// batch: the rows each routed expert sees per gemm. Fitted 2026-08-30
    /// (docs/decisions.md "The prefill chunk is per architecture"): 2048 is +10% prefill over 512 on
    /// Flash-Next and +8% on the 35B-A3B at 3.9k tokens, where the dense 27B
    /// has no expert batch to feed and reads 5-6% SLOWER at 2048, so it keeps
    /// 512. 4096 lost on both counts THEN, under an attention kernel whose mask
    /// and score tile grew with the chunk squared; one checkpoint takes it
    /// back on the tensor attention kernel while its cache is short
    /// ([`crate::hub::Model::wide_prefill_chunk`]). `XWEN_PREFILL_CHUNK` overrides.
    ///
    /// Qwen3-4B takes the dense arm unmeasured, for the reason the dense 27B is
    /// on it: with no experts, a wider chunk buys no expert batch and pays the
    /// attention working set for nothing, which is what made 2048 read SLOWER on
    /// the dense 27B. The expert batch is what 2048 wins on the other two.
    pub fn prefill_chunk_default(&self) -> usize {
        match self {
            Arch::Dense | Arch::Qwen3 => 512,
            // Flint takes the MoE arm unmeasured, for the reason the two MoE
            // checkpoints won at 2048: the chunk is the expert batch.
            Arch::Moe | Arch::Qwen4Exp | Arch::Flint => 2048,
        }
    }

    /// Whether this architecture's prefill chunk narrows as the cache grows.
    ///
    /// `qwen4exp` alone. It is the architecture whose long-context prefill runs
    /// out of GPU working set: 93.2 GB of its weights are resident against a
    /// 107.5 GiB set, and above the indexer budget its sparse route gathers key
    /// and value columns on top of the mask planes every architecture pays
    /// (records/gpu-working-set.md). The 35B-A3B has the same fitted chunk and
    /// none of that: 20.4 GB of weights, no indexer, no gathers, and a 17 GB
    /// peak at 131k tokens measured with room to spare (perf-state.md). It is
    /// also a declared tok/s target, so a narrower chunk there would cost
    /// prefill rate to buy headroom it already has.
    pub fn tapers_prefill_chunk(&self) -> bool {
        matches!(self, Arch::Qwen4Exp)
    }

    /// The longest context this architecture's path has been verified at, where
    /// that is a limit of its own and not simply a checkpoint's trained context.
    ///
    /// `qwen4exp` is checked to 262,144 positions: that is as far as its sparse
    /// attention has been compared with the reference, and the sparse-tile
    /// block bitmap is sized for 65,536 blocks of four tokens. A checkpoint on
    /// this architecture that trains past it, as Qwen4-35B-A3B does at
    /// 1,048,576, runs to the verified length and no further. The cap is about
    /// what has been checked, not about what the weights can do, and every
    /// refusal that cites it says so ([`XwenConfig::context_cap_reason`]).
    pub const fn verified_context(self) -> Option<usize> {
        match self {
            Arch::Qwen4Exp => Some(262_144),
            Arch::Dense | Arch::Moe | Arch::Qwen3 | Arch::Flint => None,
        }
    }

    /// The prefill chunk for a forward that starts at absolute position `pos`:
    /// the fitted default, then — on an architecture that tapers
    /// ([`Arch::tapers_prefill_chunk`]) — halved for each doubling of the cache
    /// past [`ops::QSA_SPARSE_MIN_KV_DEFAULT`], down to [`MIN_PREFILL_CHUNK`].
    ///
    /// A chunk's attention transients — the mask planes, the score tile, and on
    /// the sparse route the gathered key and value columns — are all
    /// `chunk x n_kv`, so a constant chunk makes the peak grow linearly with
    /// the conversation while the space left over for it does not: the weights
    /// and the KV cache hold their share of the Metal working set whatever the
    /// position is. Halving the chunk per doubling holds that product flat while
    /// there is width to give up, and on Flash-Next it costs prefill rate only
    /// past the point where the sparse route has taken over from dense
    /// attention. Past the floor the product grows again, at a quarter of the
    /// slope: this buys headroom, it does not bound the transients.
    ///
    /// The boundary is the sparse gate's SHIPPED constant and deliberately not
    /// `ops::qsa_sparse_min_kv()`, which the env var moves: on Flash-Next the
    /// two describe the same crossover from one side each — past it attention
    /// stops reading the whole prefix, and past it a chunk's transients stop
    /// fitting beside everything resident — but an A/B on the route is not a
    /// request to change how much memory a forward takes. `XWEN_PREFILL_CHUNK`
    /// and `--prefill-chunk` pin a width instead
    /// (`XwenModel::prefill_chunk_at`).
    pub fn prefill_chunk_at(&self, pos: usize) -> usize {
        let mut chunk = self.prefill_chunk_default();
        if !self.tapers_prefill_chunk() {
            return chunk;
        }
        let mut ceiling = crate::ops::QSA_SPARSE_MIN_KV_DEFAULT;
        while pos > ceiling && chunk > MIN_PREFILL_CHUNK {
            chunk /= 2;
            ceiling = ceiling.saturating_mul(2);
        }
        chunk.max(MIN_PREFILL_CHUNK)
    }

    /// The checkpoint to assume for this architecture when nothing else
    /// identifies the file. Unambiguous for `qwen35moe`, which only one official
    /// checkpoint ships; a coin-flip for `qwen35`, which the Qwen3.6-27B and
    /// Qwen3.8-27B releases share graph-for-graph; and a convention for
    /// `qwen4exp`, which Qwen3.8-Flash-Next and Qwen4-35B-A3B both ship at
    /// different sizes: the first one entered answers. Ask
    /// [`XwenConfig::checkpoint`] first — it reads what the file says about
    /// itself — and reach for this only when that comes back `None`, which is a
    /// conversion that names no checkpoint, and say so when you do.
    ///
    /// Still an `Option`: the answer is a fact about the registry, and an
    /// architecture with no checkpoint in it is a state this has been in and
    /// will be again (`qwen4exp` was exactly that until the Unsloth file was
    /// entered).
    pub fn model(&self) -> Option<crate::hub::Model> {
        match self {
            Arch::Dense => Some(crate::hub::Model::Qwen27B),
            Arch::Moe => Some(crate::hub::Model::Qwen35BA3B),
            Arch::Qwen4Exp => Some(crate::hub::Model::Qwen38FlashNext),
            // Three checkpoints share this graph, and two of them (the base
            // model and the Z-Image text encoder) have byte-identical configs,
            // so the architecture alone is worth even less here than it is on
            // `qwen35`. [`XwenConfig::assumed_model`] reads `rope_theta` to at
            // least tell the Instruct release apart before falling back here.
            Arch::Qwen3 => Some(crate::hub::Model::Qwen34B),
            Arch::Flint => Some(crate::hub::Model::Flint),
        }
    }

    /// The DeltaNet z-gate activation: `silu(z)` on the Qwen 3.6/3.8 graphs,
    /// `sigmoid(z)` on qwen4exp (HF `output_gate_type: "sigmoid"`).
    ///
    /// `qwen3` answers with the dense value and never uses it: no layer of that
    /// architecture is a DeltaNet layer, so there is no z-gate to activate.
    pub fn z_gate(&self) -> ZGate {
        match self {
            Arch::Dense | Arch::Moe | Arch::Qwen3 | Arch::Flint => ZGate::Silu,
            Arch::Qwen4Exp => ZGate::Sigmoid,
        }
    }

    /// The clamp floor for the renormalized routed-expert weight sum. The
    /// qwen4exp HF math has no clamp (llama.cpp applies [`MOE_SUM_FLOOR`]
    /// unconditionally there too — a recorded divergence, practically a no-op
    /// since top-10 softmax sums are far larger).
    ///
    /// `qwen3` answers with the dense value and never uses it: that
    /// architecture has no router and no experts to renormalize.
    pub fn moe_sum_floor(&self) -> f32 {
        match self {
            // Flint's renormalization runs over sigmoid scores and llama.cpp
            // clamps it at the same floor (build_moe_ffn), where it is a no-op:
            // six sigmoids never sum below 2^-14 in practice.
            Arch::Dense | Arch::Moe | Arch::Qwen3 | Arch::Flint => MOE_SUM_FLOOR,
            Arch::Qwen4Exp => 0.0,
        }
    }
}

/// The IMROPE section layout both checkpoints declare. For text-only input every
/// position feeds all three sections the same index, which makes IMROPE provably
/// identical to plain NEoX over `n_rot = 64` — the form rope.rs implements. The
/// value is validated at load so a checkpoint with a different sectioning (a
/// vision-enabled conversion, say) is refused rather than silently mis-roped.
const ROPE_SECTIONS: [usize; 4] = [11, 11, 10, 0];

#[derive(Debug, Clone)]
pub struct XwenConfig {
    pub arch: Arch,
    /// `general.name` — what the file calls the model it holds
    /// ("Qwen3.6-27B", "Qwen3.8-27B", …). Optional in GGUF, and the only thing
    /// in a dense file that says which release it is; see
    /// [`XwenConfig::checkpoint`].
    pub general_name: Option<String>,
    pub n_layer: usize,
    pub hidden: usize,
    pub vocab: usize,
    /// Per-layer query-head counts. Uniform on both checkpoints, kept as a vec so
    /// the per-layer-heterogeneous machinery inherited from laguna stays intact.
    pub n_head: Vec<usize>,
    pub n_kv_head: usize,
    /// Full-attention head dim (256 on both checkpoints) — NOT the DeltaNet head
    /// dim, which is `linear_head_dim`.
    pub head_dim: usize,
    /// Attention kind per layer, in layer order.
    pub layer_kind: Vec<LayerKind>,
    /// DeltaNet K-heads (also the Q-head count of the linear layers).
    pub linear_k_heads: usize,
    /// DeltaNet V-heads. A multiple of `linear_k_heads`; q/k are broadcast up to
    /// it by tiled repeat.
    pub linear_v_heads: usize,
    /// DeltaNet head dim, for q, k and v alike (128 on both checkpoints).
    pub linear_head_dim: usize,
    /// Depthwise conv kernel width over the fused DeltaNet qkv stream (4).
    pub conv_kernel: usize,
    /// Dense-FFN intermediate size. `qwen35` only; 0 on the MoE checkpoint.
    pub dense_ff: usize,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub expert_ff: usize,
    pub shared_expert_ff: usize,
    pub rms_eps: f64,
    pub n_ctx_train: usize,
    pub rope: RopeKind,
    /// All end-of-generation tokens (Qwen: `<|im_end|>` and `<|endoftext|>`).
    pub eog_tokens: Vec<u32>,
    /// The `qwen4exp` subsystems (hyper-connections, QSA indexer, PLE);
    /// `None` on the qwen35/qwen35moe arms.
    pub qwen4exp: Option<Qwen4ExpConfig>,
    /// What the `flint` graph carries beyond the shared geometry; `None` on
    /// every other architecture.
    pub flint: Option<FlintConfig>,
}

/// Config the `flint` architecture carries beyond the shared geometry. The
/// sliding window itself lives in [`LayerKind::Swa`], per layer.
#[derive(Debug, Clone)]
pub struct FlintConfig {
    /// `flint.attention.rope_pattern`, per layer: whether the layer rotates
    /// q and k at all. True exactly on the sliding layers of the shipped file;
    /// the 14 full-attention layers are NoPE. Read rather than derived from the
    /// window pattern because llama.cpp reads the two as separate keys.
    pub roped: Vec<bool>,
    /// `flint.leading_dense_block_count`: layers `0..n_dense_lead` run a dense
    /// SwiGLU of width `dense_ff`, every later one the MoE block.
    pub n_dense_lead: usize,
}

/// The sentence that explains a context cap below the trained context. One
/// wording for the file-level and the registry-level rule, so the CLI error,
/// the serve clamp warning and the 400 read the same.
pub fn context_cap_sentence(usable: usize, trained: usize) -> String {
    format!(
        "this checkpoint trains to {trained} tokens and is capped at {usable} here, because \
         nothing above {usable} has been verified against the reference yet"
    )
}

/// Config the `qwen4exp` architecture carries beyond the shared geometry.
#[derive(Debug, Clone)]
pub struct Qwen4ExpConfig {
    /// Hyper-connection stream count: the residual carrier is
    /// `hc_count × hidden` wide, seeded by repeating the token embedding.
    pub hc_count: usize,
    /// Bottleneck width of the hyper-connection gate MLP
    /// (down: `hc_count × hidden` → this, up: this → `hc_count × hidden`).
    pub hc_low_rank: usize,
    /// QSA indexer query-head count (its K side is MQA: one head).
    pub indexer_heads: usize,
    /// Indexer head dim — the width its q/k projections, norms and partial
    /// rope all run at.
    pub indexer_head_dim: usize,
    /// Sparse-attention token budget: each query attends to the
    /// top-(`top_k / compress_ratio`) scored key blocks.
    pub indexer_top_k: usize,
    /// Tokens per indexer key block, uniform across the full-attention layers
    /// (reduced from the per-layer `attention.compress_ratios` array).
    pub indexer_compress_ratio: usize,
    /// The per-layer n-gram embedding table; `None` when the checkpoint ships
    /// none.
    pub ple: Option<PleConfig>,
    /// `tokenizer.ggml.pre`, the pre-tokenizer the file was converted with.
    /// Two vocabularies ship on this architecture and this key is what the
    /// file itself says about which one its ids were made by: `qwen4` is the
    /// Qwen4 vocabulary (whole-word lookup before BPE, no NFC), anything else
    /// the Qwen 3.6 one. `None` when the file carries no such key.
    pub vocab_pre: Option<String>,
}

/// The PLE n-gram table: hash constants and injection geometry. Everything
/// here is read from the file, never recomputed — the multipliers exceed f32
/// precision and a recomputation that rounds them corrupts every lookup.
#[derive(Debug, Clone)]
pub struct PleConfig {
    /// Decoder layer indices carrying a PLE injection. 0-based in the GGUF —
    /// the converter shifts config.json's one-indexed `ple_layer_ids`.
    pub layers: Vec<usize>,
    /// Maximum n-gram order (3: bigram and trigram heads, no unigrams).
    pub ngram_size: usize,
    /// Hash heads per n-gram order; total heads = `(ngram_size - 1) *
    /// heads_per_ngram`.
    pub heads_per_ngram: usize,
    /// Depthwise conv kernel width of the PLE output conv (run at dilation 3).
    pub conv_kernel: usize,
    /// The boundary id n-gram windows never cross: `<|endoftext|>` 248044,
    /// NOT the chat stop 248046 — the wrong id silently corrupts lookups at
    /// every turn boundary.
    pub eos_token_id: u32,
    /// Vision placeholder id; absent on a text-only conversion.
    pub image_token_id: Option<u32>,
    /// Table row width; one row per head, concatenated into the injection
    /// input.
    pub row_dim: usize,
    /// Per-position hash multipliers (`mixed = t₀·m₀ ⊕ t₁·m₁ ⊕ …`), ~45-bit
    /// values shipped as an I64/U64 buffer.
    pub layer_multipliers: Vec<u64>,
    /// Per-head prime table sizes; row = `mixed % vocab + offset`.
    pub head_vocab_sizes: Vec<u64>,
    /// Per-head base offsets into the flat table, paired 1:1 with
    /// `head_vocab_sizes`.
    pub head_offsets: Vec<u64>,
}

impl XwenConfig {
    /// Which official checkpoint this file is, or `None` when nothing in it
    /// says. `path` is where the file was read from, consulted only when
    /// `general.name` does not answer.
    ///
    /// Not the same question as [`Arch::model`]: two releases ship the dense
    /// architecture, so the graph alone no longer names a checkpoint. A caller
    /// that must have an answer falls back to `arch.model()` and says so.
    pub fn checkpoint(&self, path: &std::path::Path) -> Option<crate::hub::Model> {
        crate::hub::Model::identify(self.arch, self.general_name.as_deref(), Some(path))
    }

    /// The checkpoint to run when nothing identifies the file: the
    /// architecture's registry entry, except on `qwen3`, where one config value
    /// narrows it first.
    ///
    /// A safetensors set carries no `general.name`, so the name rule that
    /// settles a GGUF has nothing to read. What the three `qwen3` checkpoints
    /// do differ in is `rope_theta` — 5e6 on Qwen3-4B-Instruct-2507, 1e6 on the
    /// base model and on the Z-Image text encoder, which are config-identical
    /// to each other. Reading it here means an unpacked copy of the Instruct
    /// release runs with its own chat dialect and context length rather than
    /// the base model's, which is what falling straight to [`Arch::model`]
    /// would have done.
    ///
    /// `qwen4exp` narrows the same way on the vocabulary the file declares.
    /// Two checkpoints share that architecture and differ in tokenizer, chat
    /// dialect and sampling card, so a renamed Qwen4 conversion that fell to
    /// [`Arch::model`] would be encoded with the Qwen 3.6 tokenizer and answer
    /// fluently from slightly wrong ids.
    fn assumed_model(&self) -> Option<crate::hub::Model> {
        if self.arch == Arch::Qwen3
            && let RopeKind::Plain { freq_base, .. } = &self.rope
            && let Some(model) = crate::hub::Model::by_safetensors_rope_theta(*freq_base)
        {
            return Some(model);
        }
        if let Some(family) = self.declared_vocab_family()
            && let Some(model) = crate::hub::Model::by_qwen4exp_vocab_family(family)
        {
            return Some(model);
        }
        self.arch.model()
    }

    /// The longest context this file runs at: what it was converted with,
    /// under the length its architecture's path is verified to
    /// ([`Arch::verified_context`]). Every surface that turns a context
    /// request into a limit reads this, never `n_ctx_train` directly.
    pub fn usable_context(&self) -> usize {
        match self.arch.verified_context() {
            Some(verified) => self.n_ctx_train.min(verified),
            None => self.n_ctx_train,
        }
    }

    /// Why [`XwenConfig::usable_context`] is below the trained context, as the
    /// one sentence a refusal or a clamp warning prints. `None` on a file that
    /// runs to its trained context.
    pub fn context_cap_reason(&self) -> Option<String> {
        let (usable, trained) = (self.usable_context(), self.n_ctx_train);
        (usable < trained).then(|| context_cap_sentence(usable, trained))
    }

    /// The vocabulary a `qwen4exp` file says its ids were made by, read from
    /// `tokenizer.ggml.pre`. `None` on every other architecture, where one
    /// vocabulary ships per architecture, and on a file without the key.
    pub fn declared_vocab_family(&self) -> Option<crate::hub::VocabFamily> {
        let pre = self.qwen4exp.as_ref()?.vocab_pre.as_deref()?;
        Some(if pre == "qwen4" {
            crate::hub::VocabFamily::Qwen4
        } else {
            crate::hub::VocabFamily::Qwen36
        })
    }

    /// Refuses a checkpoint whose vocabulary is not the one the file declares.
    /// A name is a label, and the pre-tokenizer key is what the ids were made
    /// by: running one under the other's tokenizer produces wrong ids on a
    /// minority of words and no error.
    fn check_declared_vocab(
        &self,
        path: &std::path::Path,
        model: crate::hub::Model,
        named_by: &str,
    ) -> Result<()> {
        let Some(declared) = self.declared_vocab_family() else {
            return Ok(());
        };
        let pre = self
            .qwen4exp
            .as_ref()
            .and_then(|q| q.vocab_pre.as_deref())
            .unwrap_or_default();
        ensure!(
            model.vocab_family() == declared,
            "{} is {} according to {named_by}, which runs on the {:?} vocabulary, but its \
             tokenizer.ggml.pre is `{pre}`, the {declared:?} vocabulary; the name and the \
             tokenizer disagree, so it cannot be run",
            path.display(),
            model.full_name(),
            model.vocab_family(),
        );
        Ok(())
    }

    /// Which checkpoint to RUN this file as, cross-checked against an explicit
    /// selection. The whole `--model <gguf>` rule in one place, because every
    /// surface that opens a file someone named has to apply the same one: the
    /// server, and the one-shot commands (`generate`, `chat`, `batch`), which
    /// otherwise disagree about what a custom GGUF is and render it with a
    /// different chat dialect than the server would.
    ///
    /// `selected` is a CROSS-CHECK, never an override. It must agree with a file
    /// that identifies itself — disagreement about the architecture or about the
    /// release is an error, not a silent reinterpretation — and it settles a file
    /// that identifies as nothing, which is the only case where it decides
    /// anything. A file that still says nothing falls back to the architecture's
    /// registry entry as [`Identity::Assumed`], which every caller reports.
    ///
    /// Exactly one surface has a selection to make beside a file: `xwen batch`,
    /// whose payload names a checkpoint while `--model <path>` names the file.
    /// Every other surface names ONE thing with `--model`, a registry entry or a
    /// path, and passes `None` here, so a path is whatever its file says.
    /// `selector` is where the selection came from, for the error to name.
    pub fn identify(
        &self,
        path: &std::path::Path,
        selected: Option<crate::hub::Model>,
        selector: &str,
    ) -> Result<Identity> {
        let identified = self.checkpoint(path);
        if let Some(selected) = selected {
            ensure!(
                self.arch == selected.arch(),
                "{selected} (from {selector}) names a {} model, but {} holds a {} model",
                selected.arch().key(),
                path.display(),
                self.arch.key()
            );
            if let Some(identified) = identified {
                ensure!(
                    identified == selected,
                    "{selected} (from {selector}) contradicts {}, which says it is {}; drop it \
                     to run what the file says it is",
                    path.display(),
                    identified.full_name()
                );
            }
            // A safetensors set has no name to contradict, so the release
            // cross-check falls to the one config value that separates the
            // `qwen3` releases. Without this a payload naming
            // `Qwen3-4B-Instruct-2507` over an unpacked base model would
            // be honored silently and run at the wrong context length under the
            // wrong chat dialect.
            if let Some(expected) = selected.safetensors_rope_theta()
                && let RopeKind::Plain { freq_base, .. } = &self.rope
            {
                let freq_base = *freq_base;
                ensure!(
                    freq_base == expected,
                    "{selected} (from {selector}) has rope_theta {expected:e}, but {} has \
                     rope_theta {freq_base:e}; that is a different release",
                    path.display()
                );
            }
            self.check_declared_vocab(path, selected, selector)?;
            // The file said nothing, so the flag settles it: an official
            // checkpoint in a file the operator vouched for.
            return Ok(Identity::Official(selected));
        }
        match identified {
            Some(model) => {
                self.check_declared_vocab(path, model, "its name")?;
                Ok(Identity::Official(model))
            }
            None => {
                let assumed = self.assumed_model().with_context(|| {
                    format!(
                        "{} names no official checkpoint and its architecture has no registry \
                         checkpoint to assume; it cannot be run",
                        path.display()
                    )
                })?;
                Ok(Identity::Assumed(assumed))
            }
        }
    }

    pub fn is_full_attn(&self, il: usize) -> bool {
        self.layer_kind[il] == LayerKind::Full
    }

    pub fn layer_kind(&self, il: usize) -> LayerKind {
        self.layer_kind[il]
    }

    pub fn n_head(&self, il: usize) -> usize {
        self.n_head[il]
    }

    pub fn rope(&self) -> &RopeKind {
        &self.rope
    }

    /// Width of the fused DeltaNet qkv stream (`attn_qkv`'s output, and the
    /// number of depthwise conv channels): q and k at K-head count, v at V-head
    /// count, all at `linear_head_dim`.
    pub fn conv_dim(&self) -> usize {
        (2 * self.linear_k_heads + self.linear_v_heads) * self.linear_head_dim
    }

    /// Width of the DeltaNet value stream — `attn_gate`'s output, `ssm_out`'s
    /// input, and the flattened per-token DeltaNet output.
    pub fn linear_v_dim(&self) -> usize {
        self.linear_v_heads * self.linear_head_dim
    }

    pub fn from_gguf(content: &Content) -> Result<Self> {
        let md = Meta(content);
        let arch = match md.str("general.architecture")? {
            "qwen35" => Arch::Dense,
            "qwen35moe" => Arch::Moe,
            "qwen4exp" => Arch::Qwen4Exp,
            "flint" => Arch::Flint,
            // A real architecture here, just not one this build reads from a
            // GGUF: Qwen3-4B is loaded from its Hugging Face BF16 safetensors
            // directory. Named explicitly rather than falling into the generic
            // refusal below, because "expected a Qwen GGUF" is a wrong and
            // discouraging thing to tell someone holding a Qwen3 GGUF.
            "qwen3" => bail!(
                "this is a qwen3 (Qwen3-4B) GGUF, which this build does not read: point \
                 --model at the Hugging Face safetensors directory instead (or use \
                 --model qwen3-4b / qwen3-4b-instruct-2507 / zimage-turbo-encoder)"
            ),
            other => bail!(
                "expected a Qwen or Flint GGUF (architecture \"qwen35\", \"qwen35moe\", \
                 \"qwen4exp\" or \"flint\"), got {other:?}"
            ),
        };
        let a = arch.key();

        let n_layer = md.usize(&format!("{a}.block_count"))?;
        let hidden = md.usize(&format!("{a}.embedding_length"))?;
        let head_dim = md.usize(&format!("{a}.attention.key_length"))?;
        // Currently always equal to key_length; asserted rather than assumed so a
        // non-square conversion fails at load instead of at the first sdpa.
        let value_length = md.usize_or(&format!("{a}.attention.value_length"), head_dim);
        ensure!(
            value_length == head_dim,
            "{a}.attention.value_length is {value_length} but key_length is {head_dim}; this \
             build assumes one attention head dim"
        );
        if arch == Arch::Flint {
            return Self::flint_from_gguf(&md, content, n_layer, hidden, head_dim);
        }

        // Partial NEoX rope over the first n_rot dims at theta 1e7. The GGUF
        // declares IMROPE sections; text-only positions make that identical to
        // NEoX, but only for THIS sectioning, so it is checked rather than
        // assumed.
        md.check_sections(&format!("{a}.rope.dimension_sections"))?;
        let rope = RopeKind::Plain {
            freq_base: md.f32_or(&format!("{a}.rope.freq_base"), 1e7),
            n_rot: md.usize_or(&format!("{a}.rope.dimension_count"), 64),
        };

        // The ssm.* key names describe a Mamba-style SSM and mean something else
        // here: `time_step_rank` is the V-head count, `group_count` the K-head
        // count, `state_size` the per-head dim, `inner_size` the value width
        // (V-heads x head dim). Read them under their real meanings and check
        // that the two redundant ones agree.
        let linear_head_dim = md.usize(&format!("{a}.ssm.state_size"))?;
        let linear_v_heads = md.usize(&format!("{a}.ssm.time_step_rank"))?;
        let linear_k_heads = md.usize(&format!("{a}.ssm.group_count"))?;
        let inner = md.usize(&format!("{a}.ssm.inner_size"))?;
        ensure!(
            inner == linear_v_heads * linear_head_dim,
            "{a}.ssm.inner_size is {inner} but time_step_rank x state_size is {}",
            linear_v_heads * linear_head_dim
        );
        ensure!(
            linear_k_heads > 0 && linear_v_heads.is_multiple_of(linear_k_heads),
            "DeltaNet has {linear_v_heads} V-heads over {linear_k_heads} K-heads, which do not \
             divide: the k/q broadcast needs a whole number of V-heads per K-head"
        );

        let layer_kind = layer_kinds(&md, a, n_layer)?;

        let (dense_ff, n_expert, n_expert_used, expert_ff, shared_expert_ff) = match arch {
            // `Arch::Qwen3` never reaches here: `from_gguf` refuses that
            // architecture string above, and its config is built by
            // [`XwenConfig::from_qwen3`] from a safetensors directory.
            Arch::Dense | Arch::Qwen3 => {
                (md.usize(&format!("{a}.feed_forward_length"))?, 0, 0, 0, 0)
            }
            // `Arch::Flint` never reaches here either: it returned through
            // `flint_from_gguf` above. Its FFN keys have the MoE spelling.
            Arch::Moe | Arch::Qwen4Exp | Arch::Flint => (
                0,
                md.usize(&format!("{a}.expert_count"))?,
                md.usize(&format!("{a}.expert_used_count"))?,
                md.usize(&format!("{a}.expert_feed_forward_length"))?,
                md.usize(&format!("{a}.expert_shared_feed_forward_length"))?,
            ),
        };

        // `<arch>.vocab_size` is optional in GGUF; the embedding table is not, and
        // it is the number the lm head actually produces.
        let vocab = match md.usize(&format!("{a}.vocab_size")) {
            Ok(v) => v,
            Err(_) => content
                .tensor_infos
                .get("token_embd.weight")
                .and_then(|info| info.shape.dims().first().copied())
                .context("neither a vocab_size key nor a token_embd.weight to read it from")?,
        };

        // Chat stops on <|im_end|> as well as <|endoftext|>, and a GGUF
        // advertises only one of them: `generation_config.json` lists both, but
        // the metadata carries a single eos id (the 3.6/3.8 files say 248046;
        // 248044 appears solely as `bos_token_id` and `padding_token_id`,
        // neither of which means "stop"). There is no second-stop key of any
        // kind — no eot, no eom — so the missing ids come from the tokenizer,
        // which owns every token id in this crate, rather than from a lookup
        // that would silently find nothing. Both known stops are DELIBERATELY
        // guaranteed regardless of which one the file names — even a file
        // advertising some other eos entirely keeps both, because the two ids
        // are properties of the Qwen tokenizer family, not of a checkpoint: a
        // loop watching only the advertised eos runs straight through turn
        // boundaries and looks like a model that will not stop.
        let mut eog_tokens = vec![md.u32("tokenizer.ggml.eos_token_id")?];
        for id in LagunaTokenizer::EOG {
            if !eog_tokens.contains(&id) {
                eog_tokens.push(id);
            }
        }

        let qwen4exp = match arch {
            Arch::Qwen4Exp => Some(Qwen4ExpConfig::from_gguf(&md, a, &layer_kind)?),
            Arch::Dense | Arch::Moe | Arch::Qwen3 | Arch::Flint => None,
        };

        Ok(Self {
            arch,
            general_name: md.str("general.name").ok().map(str::to_string),
            n_layer,
            hidden,
            vocab,
            n_head: md.usize_per_layer(&format!("{a}.attention.head_count"), n_layer)?,
            n_kv_head: md.usize(&format!("{a}.attention.head_count_kv"))?,
            head_dim,
            layer_kind,
            linear_k_heads,
            linear_v_heads,
            linear_head_dim,
            conv_kernel: md.usize_or(&format!("{a}.ssm.conv_kernel"), 4),
            dense_ff,
            n_expert,
            n_expert_used,
            expert_ff,
            shared_expert_ff,
            rms_eps: md.f32_or(&format!("{a}.attention.layer_norm_rms_epsilon"), 1e-6) as f64,
            n_ctx_train: md.usize(&format!("{a}.context_length"))?,
            rope,
            eog_tokens,
            qwen4exp,
            flint: None,
        })
    }

    /// The `flint` arm of [`XwenConfig::from_gguf`], from the point where the
    /// two stop sharing keys: no DeltaNet (`ssm.*` is absent and nothing reads
    /// it), a per-layer window and rope pattern instead of an interval, a
    /// leading-dense count, and stop tokens that are this vocabulary's own.
    ///
    /// The graph is llama.cpp's `src/models/flint.cpp` at a37cc4610, and the
    /// routing keys it hands `build_moe_ffn` are checked rather than assumed:
    /// `expert_gating_func` 2 (sigmoid), `expert_weights_norm` true and
    /// `expert_weights_scale` 1.0 are what `src/flint/` implements, so a file
    /// declaring anything else is refused instead of routed wrongly.
    fn flint_from_gguf(
        md: &Meta,
        content: &Content,
        n_layer: usize,
        hidden: usize,
        head_dim: usize,
    ) -> Result<Self> {
        let a = Arch::Flint.key();
        let window = md.usize(&format!("{a}.attention.sliding_window"))?;
        ensure!(window > 0, "{a}.attention.sliding_window is 0");
        let sliding = md.bool_array(&format!("{a}.attention.sliding_window_pattern"), n_layer)?;
        let roped = md.bool_array(&format!("{a}.attention.rope_pattern"), n_layer)?;
        let layer_kind = sliding
            .iter()
            .map(|&s| {
                if s {
                    LayerKind::Swa { window }
                } else {
                    LayerKind::Full
                }
            })
            .collect();

        let gating = md.usize(&format!("{a}.expert_gating_func"))?;
        ensure!(
            gating == 2,
            "{a}.expert_gating_func is {gating}; this build implements Flint's sigmoid router \
             (2) only"
        );
        let norm = md.get(&format!("{a}.expert_weights_norm"))?.to_bool()?;
        ensure!(
            norm,
            "{a}.expert_weights_norm is false; Flint renormalizes its top-k weights"
        );
        let scale = md.f32_or(&format!("{a}.expert_weights_scale"), 1.0);
        ensure!(
            scale == 1.0,
            "{a}.expert_weights_scale is {scale}; this build applies no routed-weight scale"
        );
        let n_dense_lead = md.usize(&format!("{a}.leading_dense_block_count"))?;
        ensure!(
            n_dense_lead <= n_layer,
            "{a}.leading_dense_block_count {n_dense_lead} exceeds the {n_layer} layers"
        );
        // An expert-selection bias would rank experts differently from what
        // the sigmoid scores alone say; the shipped file has none, and the
        // router here applies none.
        ensure!(
            !content
                .tensor_infos
                .keys()
                .any(|name| name.ends_with(".exp_probs_b.bias")),
            "this Flint file carries an expert-selection bias (exp_probs_b), which this \
             build does not apply"
        );

        // The rope is full NEoX over the whole head: llama.cpp asserts
        // `n_rot == n_embd_head` for this graph, and the file writes no
        // dimension_count, so the head dim is the rotated width.
        let n_rot = md.usize_or(&format!("{a}.rope.dimension_count"), head_dim);
        ensure!(
            n_rot == head_dim,
            "{a}.rope.dimension_count is {n_rot} but the head dim is {head_dim}; Flint rotates \
             the whole head"
        );
        let rope = RopeKind::Plain {
            freq_base: md.f32(&format!("{a}.rope.freq_base"))?,
            n_rot,
        };

        let vocab = content
            .tensor_infos
            .get("token_embd.weight")
            .and_then(|info| info.shape.dims().first().copied())
            .context("no token_embd.weight to read the vocabulary width from")?;

        // The file advertises one eos (`<|end_of_text|>`). The checkpoint's
        // `generation_config.json` stops on four ids: that one plus the three
        // role markers that open the NEXT turn (`<|user|>`, `<|observation|>`,
        // `<|developer|>`), since this template closes a turn by starting
        // another rather than with an end-of-turn token. llama.cpp marks two of
        // those EOG by text at vocab load. They are resolved here by text from
        // the file's own token list, not hardcoded, and a file missing any of
        // them is refused: a loop that did not stop on `<|user|>` would write
        // the user's next turn itself.
        let eog_tokens = flint_stop_ids(md)?;
        ensure!(
            eog_tokens[0] == md.u32("tokenizer.ggml.eos_token_id")?,
            "tokenizer.ggml.eos_token_id is not <|end_of_text|> in this Flint file"
        );

        Ok(Self {
            arch: Arch::Flint,
            general_name: md.str("general.name").ok().map(str::to_string),
            n_layer,
            hidden,
            vocab,
            n_head: md.usize_per_layer(&format!("{a}.attention.head_count"), n_layer)?,
            n_kv_head: md.usize(&format!("{a}.attention.head_count_kv"))?,
            head_dim,
            layer_kind,
            linear_k_heads: 0,
            linear_v_heads: 0,
            linear_head_dim: 0,
            conv_kernel: 0,
            dense_ff: md.usize(&format!("{a}.feed_forward_length"))?,
            n_expert: md.usize(&format!("{a}.expert_count"))?,
            n_expert_used: md.usize(&format!("{a}.expert_used_count"))?,
            expert_ff: md.usize(&format!("{a}.expert_feed_forward_length"))?,
            shared_expert_ff: md.usize(&format!("{a}.expert_shared_feed_forward_length"))?,
            rms_eps: md.f32_or(&format!("{a}.attention.layer_norm_rms_epsilon"), 1e-6) as f64,
            n_ctx_train: md.usize(&format!("{a}.context_length"))?,
            rope,
            eog_tokens,
            qwen4exp: None,
            flint: Some(FlintConfig {
                roped,
                n_dense_lead,
            }),
        })
    }

    /// The runtime config for a Qwen3-4B safetensors checkpoint, from the
    /// validated [`crate::qwen3::Qwen3Config`] its `config.json` produced.
    ///
    /// The second constructor, and infallible: every value that could be wrong
    /// was already refused by `Qwen3Config::from_hf`, so this is a projection of
    /// one shape onto another rather than a second parse. What it says about
    /// this architecture, in the fields a hybrid checkpoint uses and this one
    /// does not:
    ///
    /// - every layer is [`LayerKind::Full`] — there is no DeltaNet here, so
    ///   `linear_*` and `conv_kernel` are zero and nothing reads them.
    /// - the FFN is dense on every layer, so `dense_ff` carries
    ///   `intermediate_size` and every expert field is zero.
    /// - rope is plain NEoX over the WHOLE head (`n_rot == head_dim == 128`),
    ///   not the partial 64 of the 3.6/3.8 graphs, and its base is the file's
    ///   own `rope_theta` — 1e6 on the base model and the Z-Image encoder, 5e6
    ///   on Instruct-2507.
    /// - `eog_tokens` is [`crate::qwen3::QWEN3_EOG`] verbatim. It deliberately
    ///   does NOT go through the `LagunaTokenizer::EOG` union `from_gguf`
    ///   applies: those are the Qwen 3.6 vocabulary's ids, and folding them in
    ///   here would make two arbitrary Qwen3 tokens stop generation.
    ///
    /// `general_name` is what the caller wants this checkpoint reported as.
    /// A safetensors directory carries no such field, so it is `None` on every
    /// production path; it exists because [`XwenConfig`] has the field and a
    /// caller with a better name than the directory's should be able to use it.
    pub fn from_qwen3(cfg: &crate::qwen3::Qwen3Config, general_name: Option<String>) -> Self {
        Self {
            arch: Arch::Qwen3,
            general_name,
            n_layer: cfg.n_layer,
            hidden: cfg.hidden_size,
            vocab: cfg.vocab_size,
            n_head: vec![cfg.n_head; cfg.n_layer],
            n_kv_head: cfg.n_kv_head,
            head_dim: cfg.head_dim(),
            layer_kind: vec![LayerKind::Full; cfg.n_layer],
            linear_k_heads: 0,
            linear_v_heads: 0,
            linear_head_dim: 0,
            conv_kernel: 0,
            dense_ff: cfg.intermediate_size,
            n_expert: 0,
            n_expert_used: 0,
            expert_ff: 0,
            shared_expert_ff: 0,
            rms_eps: cfg.rms_norm_eps,
            n_ctx_train: cfg.max_position_embeddings,
            rope: RopeKind::Plain {
                freq_base: cfg.rope.theta as f32,
                n_rot: cfg.rope.rotary_dim,
            },
            eog_tokens: cfg.eog.to_vec(),
            qwen4exp: None,
            flint: None,
        }
    }
}

impl Qwen4ExpConfig {
    fn from_gguf(md: &Meta, a: &str, layer_kind: &[LayerKind]) -> Result<Self> {
        let hc_count = md.usize(&format!("{a}.hyper_connection.count"))?;
        ensure!(
            hc_count > 0,
            "{a}.hyper_connection.count is 0; the residual carrier needs at least one stream"
        );
        Ok(Self {
            hc_count,
            hc_low_rank: md.usize(&format!("{a}.hyper_connection.low_rank"))?,
            indexer_heads: md.usize(&format!("{a}.attention.indexer.head_count"))?,
            indexer_head_dim: md.usize(&format!("{a}.attention.indexer.key_length"))?,
            indexer_top_k: md.usize(&format!("{a}.attention.indexer.top_k"))?,
            indexer_compress_ratio: indexer_compress_ratio(md, a, layer_kind)?,
            ple: PleConfig::from_gguf(md, a, layer_kind.len())?,
            vocab_pre: md.str("tokenizer.ggml.pre").ok().map(str::to_string),
        })
    }
}

impl PleConfig {
    /// `None` when `<arch>.ple.layers` is absent or empty — a checkpoint
    /// without the table. A present list makes every other PLE key required.
    fn from_gguf(md: &Meta, a: &str, n_layer: usize) -> Result<Option<Self>> {
        let layers_key = format!("{a}.ple.layers");
        if md.get(&layers_key).is_err() {
            return Ok(None);
        }
        let layers = md.usize_array(&layers_key)?;
        if layers.is_empty() {
            return Ok(None);
        }
        for &il in &layers {
            ensure!(
                il < n_layer,
                "GGUF key {layers_key} names layer {il}, but the model has {n_layer} layers \
                 (the GGUF list is 0-based; a value at or past the layer count suggests a \
                 conversion that kept config.json's one-indexed ids)"
            );
        }
        let ngram_size = md.usize(&format!("{a}.ple.ngram_size"))?;
        ensure!(
            ngram_size >= 2,
            "{a}.ple.ngram_size is {ngram_size}; the table holds heads for n-gram orders \
             2..=ngram_size, so anything below 2 describes no heads at all"
        );
        let heads_per_ngram = md.usize(&format!("{a}.ple.heads_per_ngram"))?;
        // The hash addresses head `(order - 2) * heads_per_ngram + g`, so the
        // flat per-head tables must cover exactly this many heads.
        let n_heads = (ngram_size - 1) * heads_per_ngram;
        let head_vocab_sizes = md.u64_array(&format!("{a}.ple.head_vocab_sizes"))?;
        ensure!(
            head_vocab_sizes.len() == n_heads,
            "{a}.ple.head_vocab_sizes has {} entries, expected {n_heads} ((ngram_size \
             {ngram_size} - 1) x heads_per_ngram {heads_per_ngram}): one table slice per hash \
             head of each order 2..=ngram_size",
            head_vocab_sizes.len(),
        );
        let head_offsets = md.u64_array(&format!("{a}.ple.head_offsets"))?;
        ensure!(
            head_offsets.len() == n_heads,
            "{a}.ple.head_offsets has {} entries, expected {n_heads}, pairing one flat-table \
             offset with each of {a}.ple.head_vocab_sizes' entries",
            head_offsets.len(),
        );
        // Rows are addressed `hash % vocab + offset` into one flat table: every
        // head needs a nonzero modulus, and each head's slice must start where
        // the previous one ends or two heads would read each other's rows.
        let mut running_sum = 0u64;
        for (h, (&size, &offset)) in head_vocab_sizes.iter().zip(&head_offsets).enumerate() {
            ensure!(
                size > 0,
                "{a}.ple.head_vocab_sizes is 0 at head {h}; the row lookup is `hash % vocab`, \
                 so a zero-sized head addresses nothing"
            );
            ensure!(
                offset == running_sum,
                "{a}.ple.head_offsets is {offset} at head {h}, expected {running_sum} (the \
                 running sum of head_vocab_sizes): the heads tile one flat table"
            );
            running_sum = running_sum.checked_add(size).with_context(|| {
                format!("{a}.ple.head_vocab_sizes overflows u64 summed through head {h}")
            })?;
        }
        let layer_multipliers = md.u64_array(&format!("{a}.ple.layer_multipliers"))?;
        ensure!(
            layer_multipliers.len() == ngram_size,
            "{a}.ple.layer_multipliers has {} entries, expected ngram_size ({ngram_size}): the \
             hash mixes one multiplier per token position of the longest n-gram \
             (`mixed = t0*m0 ^ t1*m1 ^ ...` in the reference)",
            layer_multipliers.len()
        );
        // Absent means a text-only conversion; a present-but-malformed value is
        // a broken file, not an absent key.
        let image_key = format!("{a}.ple.image_token_id");
        let image_token_id = match md.get(&image_key) {
            Err(_) => None,
            Ok(_) => Some(md.u32_checked(&image_key)?),
        };
        Ok(Some(Self {
            layers,
            ngram_size,
            heads_per_ngram,
            conv_kernel: md.usize_or(&format!("{a}.ple.conv_kernel"), 4),
            eos_token_id: md.u32_checked(&format!("{a}.ple.eos_token_id"))?,
            image_token_id,
            row_dim: md.usize(&format!("{a}.embedding_length_per_layer_input"))?,
            layer_multipliers,
            head_vocab_sizes,
            head_offsets,
        }))
    }
}

/// The QSA block width, one uniform value reduced from the per-layer
/// `<arch>.attention.compress_ratios` array the converter writes: the ratio on
/// every full-attention layer, zero on every DeltaNet layer. Deliberately
/// validated against the FILE's declared cadence (`layer_kinds`, from
/// `full_attention_interval` or a `recurrent_layers` array), never a hardcoded
/// interval-4, so a file whose sparse layers sit elsewhere — or that mixes
/// ratios — is refused rather than masked wrongly.
fn indexer_compress_ratio(md: &Meta, arch: &str, layer_kind: &[LayerKind]) -> Result<usize> {
    let key = format!("{arch}.attention.compress_ratios");
    let ratios = md.usize_array(&key)?;
    ensure!(
        ratios.len() == layer_kind.len(),
        "GGUF key {key} has {} entries, expected {}",
        ratios.len(),
        layer_kind.len()
    );
    let mut ratio = None;
    for (il, (&r, kind)) in ratios.iter().zip(layer_kind).enumerate() {
        match kind {
            LayerKind::Full => {
                ensure!(
                    r > 0,
                    "GGUF key {key} is 0 at layer {il}, a full-attention layer that needs a \
                     compression ratio"
                );
                match ratio {
                    None => ratio = Some(r),
                    Some(prev) => ensure!(
                        prev == r,
                        "GGUF key {key} mixes ratios {prev} and {r}; this build assumes one \
                         indexer geometry across the attention layers"
                    ),
                }
            }
            LayerKind::Linear => ensure!(
                r == 0,
                "GGUF key {key} is {r} at layer {il}, a DeltaNet layer that runs no indexer"
            ),
            // `layer_kinds` builds no sliding layer for qwen4exp.
            LayerKind::Swa { .. } => bail!("qwen4exp has no sliding-window layers (layer {il})"),
        }
    }
    ratio.with_context(|| format!("GGUF key {key} covers no full-attention layer"))
}

/// The per-layer attention kind. Both published checkpoints describe this with
/// `<arch>.full_attention_interval` (= 4), which places full attention at every
/// layer where `(il + 1) % interval == 0` — 3, 7, 11, … — and gated DeltaNet
/// everywhere else. Read rather than hardcoded, so a conversion with a different
/// interval types its layers correctly instead of quietly wrongly.
///
/// A `<arch>.attention.recurrent_layers` bool array overrides it when present.
/// Neither shipped file has one; the branch exists because an explicit per-layer
/// map is the checkpoint describing itself, and it would be the only thing that
/// could express a non-periodic stack.
fn layer_kinds(md: &Meta, arch: &str, n_layer: usize) -> Result<Vec<LayerKind>> {
    let key = format!("{arch}.attention.recurrent_layers");
    if let Ok(Value::Array(vals)) = md.get(&key) {
        ensure!(
            vals.len() == n_layer,
            "GGUF key {key} has {} entries, expected {n_layer}",
            vals.len()
        );
        return vals
            .iter()
            .map(|v| {
                let recurrent = v
                    .to_bool()
                    .map(|b| b)
                    .or_else(|_| value_as_usize(v).map(|n| n != 0))
                    .with_context(|| format!("GGUF key {key} has a non-boolean entry"))?;
                Ok(if recurrent {
                    LayerKind::Linear
                } else {
                    LayerKind::Full
                })
            })
            .collect();
    }
    let interval = md.usize_or(&format!("{arch}.full_attention_interval"), 4);
    ensure!(
        interval > 0,
        "{arch}.full_attention_interval is 0, which places no attention layers at all"
    );
    Ok((0..n_layer)
        .map(|il| {
            if (il + 1).is_multiple_of(interval) {
                LayerKind::Full
            } else {
                LayerKind::Linear
            }
        })
        .collect())
}

/// The texts of Flint's four stop tokens, `<|end_of_text|>` first.
pub const FLINT_STOP_TEXTS: [&str; 4] = [
    "<|end_of_text|>",
    "<|user|>",
    "<|observation|>",
    "<|developer|>",
];

/// Flint's stop ids, resolved by text from `tokenizer.ggml.tokens` in
/// [`FLINT_STOP_TEXTS`] order.
fn flint_stop_ids(md: &Meta) -> Result<Vec<u32>> {
    let Value::Array(tokens) = md.get("tokenizer.ggml.tokens")? else {
        bail!("tokenizer.ggml.tokens is not an array");
    };
    FLINT_STOP_TEXTS
        .iter()
        .map(|text| {
            tokens
                .iter()
                .position(|t| t.to_string().is_ok_and(|s| s == text))
                .map(|id| id as u32)
                .with_context(|| format!("this Flint file's vocabulary has no {text} token"))
        })
        .collect()
}

/// Tolerant typed accessors over GGUF metadata.
struct Meta<'a>(&'a Content);

impl Meta<'_> {
    fn get(&self, key: &str) -> Result<&Value> {
        self.0
            .metadata
            .get(key)
            .with_context(|| format!("missing GGUF key {key}"))
    }

    fn str(&self, key: &str) -> Result<&str> {
        Ok(self.get(key)?.to_string()?.as_str())
    }

    fn usize(&self, key: &str) -> Result<usize> {
        value_as_usize(self.get(key)?)
            .with_context(|| format!("GGUF key {key} is not a non-negative integer"))
    }

    fn u32(&self, key: &str) -> Result<u32> {
        Ok(self.usize(key)? as u32)
    }

    /// Like [`Self::u32`], but refusing a value that does not fit instead of
    /// truncating it — for token ids, where a wrapped value is a different,
    /// valid-looking id rather than an obvious error.
    fn u32_checked(&self, key: &str) -> Result<u32> {
        let v = value_as_u64(self.get(key)?)
            .with_context(|| format!("GGUF key {key} is not a non-negative integer"))?;
        u32::try_from(v).with_context(|| format!("GGUF key {key} is {v}, which exceeds u32"))
    }

    fn f32(&self, key: &str) -> Result<f32> {
        let v = self.get(key)?;
        v.to_f32()
            .or_else(|_| v.to_f64().map(|v| v as f32))
            .with_context(|| format!("GGUF key {key} is not a float"))
    }

    fn usize_or(&self, key: &str, default: usize) -> usize {
        self.usize(key).unwrap_or(default)
    }

    fn f32_or(&self, key: &str, default: f32) -> f32 {
        self.f32(key).unwrap_or(default)
    }

    /// The rope sectioning, when the key is present, must be the one whose
    /// text-only behavior equals plain NEoX over `n_rot`. An absent key is a
    /// non-IMROPE conversion and needs no check.
    fn check_sections(&self, key: &str) -> Result<()> {
        let Ok(Value::Array(vals)) = self.get(key) else {
            return Ok(());
        };
        let got: Vec<usize> = vals.iter().map(value_as_usize).collect::<Result<_>>()?;
        ensure!(
            got == ROPE_SECTIONS,
            "GGUF key {key} is {got:?}; this build implements only the text-only sectioning \
             {ROPE_SECTIONS:?}, for which IMROPE reduces to NEoX"
        );
        Ok(())
    }

    /// An array of non-negative integers, whatever width and signedness each
    /// entry was written with.
    fn usize_array(&self, key: &str) -> Result<Vec<usize>> {
        match self.get(key)? {
            Value::Array(vals) => vals
                .iter()
                .map(value_as_usize)
                .collect::<Result<_>>()
                .with_context(|| format!("GGUF key {key} has non-integer entries")),
            _ => bail!("GGUF key {key} is not an array"),
        }
    }

    /// An array of non-negative integers read at full u64 width — for values
    /// (the PLE hash multipliers) too wide for f32 round-trips and written as
    /// I64 or U64 buffers interchangeably. Negative entries are refused.
    fn u64_array(&self, key: &str) -> Result<Vec<u64>> {
        match self.get(key)? {
            Value::Array(vals) => vals
                .iter()
                .map(value_as_u64)
                .collect::<Result<_>>()
                .with_context(|| format!("GGUF key {key} has non-integer entries")),
            _ => bail!("GGUF key {key} is not an array"),
        }
    }

    /// A per-layer boolean array of exactly `n_layer` entries (integers are
    /// read as nonzero-is-true, as llama.cpp's `get_arr` does).
    fn bool_array(&self, key: &str, n_layer: usize) -> Result<Vec<bool>> {
        let Value::Array(vals) = self.get(key)? else {
            bail!("GGUF key {key} is not an array");
        };
        ensure!(
            vals.len() == n_layer,
            "GGUF key {key} has {} entries, expected {n_layer}",
            vals.len()
        );
        vals.iter()
            .map(|v| {
                v.to_bool()
                    .or_else(|_| value_as_usize(v).map(|n| n != 0))
                    .with_context(|| format!("GGUF key {key} has a non-boolean entry"))
            })
            .collect()
    }

    /// A per-layer array key, expanding a scalar to a uniform vec.
    fn usize_per_layer(&self, key: &str, n_layer: usize) -> Result<Vec<usize>> {
        match self.get(key)? {
            Value::Array(vals) => {
                let out: Vec<usize> = vals
                    .iter()
                    .map(value_as_usize)
                    .collect::<Result<_>>()
                    .with_context(|| format!("GGUF key {key} has non-integer entries"))?;
                if out.len() != n_layer {
                    bail!(
                        "GGUF key {key} has {} entries, expected {n_layer}",
                        out.len()
                    );
                }
                Ok(out)
            }
            _ => Ok(vec![self.usize(key)?; n_layer]),
        }
    }
}

/// GGUF writers emit integers as any width and signedness (the per-layer head
/// counts are i32, most scalars u32); accept them all as long as they fit.
fn value_as_usize(v: &Value) -> Result<usize> {
    Ok(value_as_u64(v)? as usize)
}

/// Like [`value_as_usize`], preserving the full u64 range. A Bool is refused
/// up front: candle's `to_u64` upcasts it to 0/1, which would read a boolean
/// key silently as an integer.
fn value_as_u64(v: &Value) -> Result<u64> {
    if matches!(v, Value::Bool(_)) {
        bail!("boolean where an integer is expected");
    }
    // `to_u64` also upcasts U8/U16/U32; the signed widths each need their own
    // accessor.
    if let Ok(u) = v.to_u64() {
        return Ok(u);
    }
    let i = v
        .to_i64()
        .or_else(|_| v.to_i32().map(i64::from))
        .or_else(|_| v.to_i16().map(i64::from))
        .or_else(|_| v.to_i8().map(i64::from))?;
    if i < 0 {
        bail!("negative integer {i}");
    }
    Ok(i as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The published checkpoints carry no `recurrent_layers` array, so the
    /// pattern is what places every layer: full attention at 3, 7, 11, ...
    #[test]
    fn layer_pattern_puts_full_attention_every_fourth_layer() {
        let content = Content {
            magic: candle_core::quantized::gguf_file::VersionedMagic::GgufV3,
            metadata: std::collections::HashMap::new(),
            tensor_infos: std::collections::HashMap::new(),
            tensor_data_offset: 0,
        };
        let kinds = layer_kinds(&Meta(&content), "qwen35moe", 40).unwrap();
        assert_eq!(kinds.len(), 40);
        let full: Vec<usize> = kinds
            .iter()
            .enumerate()
            .filter(|(_, k)| **k == LayerKind::Full)
            .map(|(i, _)| i)
            .collect();
        assert_eq!(full, vec![3, 7, 11, 15, 19, 23, 27, 31, 35, 39]);
        assert_eq!(full.len(), 10, "35B-A3B has 10 full-attention layers");
    }

    /// The interval comes from the checkpoint, not from a hardcoded 4, so a
    /// conversion with a different one types its layers correctly.
    #[test]
    fn full_attention_interval_drives_the_pattern() {
        let mut metadata = std::collections::HashMap::new();
        metadata.insert("qwen35.full_attention_interval".to_string(), Value::U32(3));
        let content = Content {
            magic: candle_core::quantized::gguf_file::VersionedMagic::GgufV3,
            metadata,
            tensor_infos: std::collections::HashMap::new(),
            tensor_data_offset: 0,
        };
        let kinds = layer_kinds(&Meta(&content), "qwen35", 9).unwrap();
        let full: Vec<usize> = kinds
            .iter()
            .enumerate()
            .filter(|(_, k)| **k == LayerKind::Full)
            .map(|(i, _)| i)
            .collect();
        assert_eq!(full, vec![2, 5, 8]);
    }

    /// A checkpoint that describes its own layer pattern overrides the rule.
    #[test]
    fn recurrent_layers_array_overrides_the_pattern() {
        let mut metadata = std::collections::HashMap::new();
        metadata.insert(
            "qwen35.attention.recurrent_layers".to_string(),
            Value::Array(vec![
                Value::Bool(true),
                Value::Bool(false),
                Value::Bool(false),
                Value::Bool(true),
            ]),
        );
        let content = Content {
            magic: candle_core::quantized::gguf_file::VersionedMagic::GgufV3,
            metadata,
            tensor_infos: std::collections::HashMap::new(),
            tensor_data_offset: 0,
        };
        let kinds = layer_kinds(&Meta(&content), "qwen35", 4).unwrap();
        assert_eq!(
            kinds,
            vec![
                LayerKind::Linear,
                LayerKind::Full,
                LayerKind::Full,
                LayerKind::Linear
            ]
        );
    }

    /// An array that does not cover the stack is a malformed checkpoint, not a
    /// reason to fall back to the pattern: falling back would place the layers
    /// differently from the file that is being loaded.
    #[test]
    fn short_recurrent_layers_array_is_refused() {
        let mut metadata = std::collections::HashMap::new();
        metadata.insert(
            "qwen35.attention.recurrent_layers".to_string(),
            Value::Array(vec![Value::Bool(true), Value::Bool(false)]),
        );
        let content = Content {
            magic: candle_core::quantized::gguf_file::VersionedMagic::GgufV3,
            metadata,
            tensor_infos: std::collections::HashMap::new(),
            tensor_data_offset: 0,
        };
        assert!(layer_kinds(&Meta(&content), "qwen35", 4).is_err());
    }

    /// Only the text-only sectioning reduces to the NEoX rope rope.rs builds.
    #[test]
    fn rope_sections_are_validated() {
        let sections = |v: Vec<i32>| {
            let mut metadata = std::collections::HashMap::new();
            metadata.insert(
                "qwen35.rope.dimension_sections".to_string(),
                Value::Array(v.into_iter().map(Value::I32).collect()),
            );
            Content {
                magic: candle_core::quantized::gguf_file::VersionedMagic::GgufV3,
                metadata,
                tensor_infos: std::collections::HashMap::new(),
                tensor_data_offset: 0,
            }
        };
        let ok = sections(vec![11, 11, 10, 0]);
        Meta(&ok)
            .check_sections("qwen35.rope.dimension_sections")
            .unwrap();
        let bad = sections(vec![16, 24, 24, 0]);
        assert!(
            Meta(&bad)
                .check_sections("qwen35.rope.dimension_sections")
                .is_err()
        );
    }

    /// A DeltaNet geometry whose V-heads are not a whole multiple of its K-heads
    /// has no tiled broadcast, so it must be refused rather than truncated.
    #[test]
    fn conv_and_value_widths_follow_the_head_counts() {
        let cfg = XwenConfig {
            arch: Arch::Moe,
            general_name: None,
            n_layer: 40,
            hidden: 2048,
            vocab: 248320,
            n_head: vec![16; 40],
            n_kv_head: 2,
            head_dim: 256,
            layer_kind: vec![LayerKind::Linear; 40],
            linear_k_heads: 16,
            linear_v_heads: 32,
            linear_head_dim: 128,
            conv_kernel: 4,
            dense_ff: 0,
            n_expert: 256,
            n_expert_used: 8,
            expert_ff: 512,
            shared_expert_ff: 512,
            rms_eps: 1e-6,
            n_ctx_train: 262144,
            rope: RopeKind::Plain {
                freq_base: 1e7,
                n_rot: 64,
            },
            eog_tokens: vec![248046, 248044],
            qwen4exp: None,
            flint: None,
        };
        assert_eq!(cfg.conv_dim(), (2 * 16 + 32) * 128);
        assert_eq!(cfg.conv_dim(), 8192);
        assert_eq!(cfg.linear_v_dim(), 4096);
    }

    /// A config at the given architecture and `general.name`, for the
    /// identification rules. Only those two fields and the path participate; the
    /// geometry is filler.
    fn named(arch: Arch, general_name: Option<&str>) -> XwenConfig {
        XwenConfig {
            arch,
            general_name: general_name.map(str::to_string),
            n_layer: 1,
            hidden: 2048,
            vocab: 248320,
            n_head: vec![16],
            n_kv_head: 2,
            head_dim: 256,
            layer_kind: vec![LayerKind::Linear],
            linear_k_heads: 16,
            linear_v_heads: 32,
            linear_head_dim: 128,
            conv_kernel: 4,
            dense_ff: 0,
            n_expert: 256,
            n_expert_used: 8,
            expert_ff: 512,
            shared_expert_ff: 512,
            rms_eps: 1e-6,
            n_ctx_train: 262144,
            rope: RopeKind::Plain {
                freq_base: 1e7,
                n_rot: 64,
            },
            eog_tokens: vec![248046, 248044],
            qwen4exp: None,
            flint: None,
        }
    }

    /// A file someone points `--model` at decides which checkpoint it is, with
    /// nothing else named — and a custom conversion that names no
    /// release still lands on its own ARCHITECTURE's checkpoint, not on whatever
    /// the CLI's compile-time default happens to be.
    ///
    /// That last case is the one this rule exists for: the plain default is
    /// qwen4exp, so before the file was consulted a custom MoE GGUF was rendered
    /// with Flash-Next's chat dialect and offered Flash-Next's (nonexistent)
    /// drafter, silently.
    #[test]
    fn a_named_file_identifies_itself_without_a_flag() {
        let path = std::path::Path::new("/models/my-finetune-Q4_K_M.gguf");
        assert_eq!(
            named(Arch::Moe, Some("Qwen3.6-35B-A3B"))
                .identify(path, None, "the payload")
                .unwrap(),
            Identity::Official(crate::hub::Model::Qwen35BA3B)
        );
        // Nothing names a checkpoint: the architecture's registry entry is
        // assumed, and `Assumed` is what makes every caller say so.
        assert_eq!(
            named(Arch::Moe, Some("my-finetune"))
                .identify(path, None, "the payload")
                .unwrap(),
            Identity::Assumed(crate::hub::Model::Qwen35BA3B)
        );
        // The file NAME answers when the metadata does not.
        assert_eq!(
            named(Arch::Moe, None)
                .identify(
                    std::path::Path::new("/models/Qwen3.6-35B-A3B-Q4_K_M.gguf"),
                    None,
                    "the payload",
                )
                .unwrap(),
            Identity::Official(crate::hub::Model::Qwen35BA3B)
        );
    }

    /// A selection is a cross-check, never an override: it settles a file
    /// that says nothing, and contradicting one that does is a startup error
    /// naming both sides rather than a silent reinterpretation of the weights.
    #[test]
    fn a_selection_that_contradicts_the_file_is_an_error() {
        let path = std::path::Path::new("/models/custom.gguf");
        let moe = named(Arch::Moe, Some("Qwen3.6-35B-A3B"));

        // Right architecture, wrong release — the case the architecture check
        // cannot catch, since the two 27B releases share the dense graph.
        let err = named(Arch::Dense, Some("Qwen3.6-27B"))
            .identify(path, Some(crate::hub::Model::Qwen3827B), "the payload")
            .unwrap_err()
            .to_string();
        assert!(err.contains("Qwen3.6-27B"), "{err}");
        assert!(err.contains("3.8-27b"), "{err}");
        assert!(err.contains("the payload"), "{err}");

        // Where the selection came from is the CALLER's word, because batch has
        // no size flag and takes its checkpoint from the payload.
        let err = named(Arch::Dense, Some("Qwen3.6-27B"))
            .identify(
                path,
                Some(crate::hub::Model::Qwen3827B),
                "the request's \"model\" field",
            )
            .unwrap_err()
            .to_string();
        assert!(err.contains("the request's \"model\" field"), "{err}");

        // Wrong architecture, which no name can change: caught before the
        // release check, and naming the two architectures.
        let err = named(Arch::Dense, None)
            .identify(path, Some(crate::hub::Model::Qwen35BA3B), "the payload")
            .unwrap_err()
            .to_string();
        assert!(err.contains("qwen35moe") && err.contains("qwen35"), "{err}");

        // The file says nothing, so the flag settles it — the one case where a
        // selection decides anything.
        assert_eq!(
            named(Arch::Dense, Some("my-finetune"))
                .identify(path, Some(crate::hub::Model::Qwen3827B), "the payload")
                .unwrap(),
            Identity::Official(crate::hub::Model::Qwen3827B)
        );
        // Agreeing with the file is not a contradiction.
        assert_eq!(
            moe.identify(path, Some(crate::hub::Model::Qwen35BA3B), "the payload")
                .unwrap(),
            Identity::Official(crate::hub::Model::Qwen35BA3B)
        );
    }

    fn content(metadata: std::collections::HashMap<String, Value>) -> Content {
        Content {
            magic: candle_core::quantized::gguf_file::VersionedMagic::GgufV3,
            metadata,
            tensor_infos: std::collections::HashMap::new(),
            tensor_data_offset: 0,
        }
    }

    /// Metadata mirroring the real Qwen3.8-Flash-Next GGUF (values read from
    /// the file 2026-08-26), with the integer typing its converter uses:
    /// I32 for the per-layer ratio array, I64 for the PLE layer list, U64 for
    /// the hash-constant buffers.
    fn qwen4exp_metadata() -> std::collections::HashMap<String, Value> {
        let mut m = std::collections::HashMap::new();
        let compress: Vec<Value> = (0..48)
            .map(|il| Value::I32(if (il + 1) % 4 == 0 { 4 } else { 0 }))
            .collect();
        let scalars: &[(&str, u32)] = &[
            ("qwen4exp.block_count", 48),
            ("qwen4exp.embedding_length", 2560),
            ("qwen4exp.attention.head_count", 24),
            ("qwen4exp.attention.head_count_kv", 2),
            ("qwen4exp.attention.key_length", 256),
            ("qwen4exp.rope.dimension_count", 64),
            ("qwen4exp.context_length", 262144),
            ("qwen4exp.vocab_size", 248320),
            ("qwen4exp.full_attention_interval", 4),
            ("qwen4exp.ssm.state_size", 128),
            ("qwen4exp.ssm.time_step_rank", 48),
            ("qwen4exp.ssm.group_count", 16),
            ("qwen4exp.ssm.inner_size", 6144),
            ("qwen4exp.ssm.conv_kernel", 4),
            ("qwen4exp.expert_count", 512),
            ("qwen4exp.expert_used_count", 10),
            ("qwen4exp.expert_feed_forward_length", 640),
            ("qwen4exp.expert_shared_feed_forward_length", 640),
            ("tokenizer.ggml.eos_token_id", 248044),
            ("qwen4exp.hyper_connection.count", 4),
            ("qwen4exp.hyper_connection.low_rank", 320),
            ("qwen4exp.attention.indexer.head_count", 4),
            ("qwen4exp.attention.indexer.key_length", 128),
            ("qwen4exp.attention.indexer.top_k", 2048),
            ("qwen4exp.embedding_length_per_layer_input", 160),
            ("qwen4exp.ple.ngram_size", 3),
            ("qwen4exp.ple.heads_per_ngram", 8),
            ("qwen4exp.ple.conv_kernel", 4),
            ("qwen4exp.ple.eos_token_id", 248044),
        ];
        for &(k, v) in scalars {
            m.insert(k.to_string(), Value::U32(v));
        }
        m.insert(
            "general.architecture".to_string(),
            Value::String("qwen4exp".to_string()),
        );
        m.insert(
            "general.name".to_string(),
            Value::String("Qwen3.8 Flash Next".to_string()),
        );
        m.insert(
            "qwen4exp.attention.layer_norm_rms_epsilon".to_string(),
            Value::F32(1e-6),
        );
        m.insert("qwen4exp.rope.freq_base".to_string(), Value::F32(1e7));
        m.insert(
            "qwen4exp.rope.dimension_sections".to_string(),
            Value::Array(vec![11, 11, 10, 0].into_iter().map(Value::I32).collect()),
        );
        m.insert(
            "qwen4exp.attention.compress_ratios".to_string(),
            Value::Array(compress),
        );
        m.insert(
            "qwen4exp.ple.layers".to_string(),
            Value::Array(vec![Value::I64(1)]),
        );
        // Hash multipliers are ~45-bit values; anything that survives only as
        // f32 would round them, so the fixture keeps them above u32 range.
        m.insert(
            "qwen4exp.ple.layer_multipliers".to_string(),
            Value::Array(
                vec![25_214_903_917_u64, 22_695_477_037, 30_268_512_953]
                    .into_iter()
                    .map(Value::U64)
                    .collect(),
            ),
        );
        // Offsets are the running sum of the vocab sizes — the flat-table
        // tiling the real file ships and the parser requires.
        let sizes: Vec<u64> = (0..16).map(|i| 20_000_003 + 6 * i).collect();
        let offsets: Vec<u64> = sizes
            .iter()
            .scan(0u64, |acc, &v| {
                let offset = *acc;
                *acc += v;
                Some(offset)
            })
            .collect();
        m.insert(
            "qwen4exp.ple.head_vocab_sizes".to_string(),
            Value::Array(sizes.into_iter().map(Value::U64).collect()),
        );
        m.insert(
            "qwen4exp.ple.head_offsets".to_string(),
            Value::Array(offsets.into_iter().map(Value::U64).collect()),
        );
        m
    }

    /// A qwen4exp config with the given name and `tokenizer.ggml.pre`.
    fn qwen4exp_named(name: &str, pre: Option<&str>) -> XwenConfig {
        let mut metadata = qwen4exp_metadata();
        metadata.insert("general.name".to_string(), Value::String(name.to_string()));
        match pre {
            Some(pre) => {
                metadata.insert(
                    "tokenizer.ggml.pre".to_string(),
                    Value::String(pre.to_string()),
                );
            }
            None => {
                metadata.remove("tokenizer.ggml.pre");
            }
        }
        XwenConfig::from_gguf(&content(metadata)).unwrap()
    }

    /// The wide prefill chunk follows the ONE identity a load resolves, and
    /// only an official one: a file named Qwen4-35B-A3B, or an unnamed file
    /// the caller selected as it. A file that is merely ASSUMED to be it, by
    /// its declared vocabulary, keeps the architecture's width, its size and
    /// quantization being anyone's; so does Flash-Next under any name, and so
    /// does every other architecture.
    #[test]
    fn the_wide_prefill_chunk_follows_the_identified_checkpoint() {
        use crate::hub::Model;
        let path = std::path::Path::new("/models/custom.gguf");
        let wide = Model::Qwen4_35BA3B.wide_prefill_chunk();
        assert!(wide.is_some());

        let named = qwen4exp_named("Qwen4-35B-A3B", Some("qwen4"));
        let identity = named.identify(path, None, "--model").unwrap();
        assert_eq!(identity, Identity::Official(Model::Qwen4_35BA3B));
        assert_eq!(identity.wide_prefill_chunk(), wide);

        // Unnamed, selected by the caller: official, so wide.
        let unnamed = qwen4exp_named("Somebody's finetune", Some("qwen4"));
        let selected = unnamed
            .identify(path, Some(Model::Qwen4_35BA3B), "the selection")
            .unwrap();
        assert_eq!(selected, Identity::Official(Model::Qwen4_35BA3B));
        assert_eq!(selected.wide_prefill_chunk(), wide);

        // Unnamed and unselected: assumed by its vocabulary, and narrow.
        let assumed = unnamed.identify(path, None, "--model").unwrap();
        assert_eq!(assumed, Identity::Assumed(Model::Qwen4_35BA3B));
        assert_eq!(assumed.wide_prefill_chunk(), None);

        for (name, pre) in [
            ("Qwen3.8-Flash-Next", Some("qwen35")),
            ("Somebody's finetune", Some("qwen35")),
            ("Somebody's finetune", None),
        ] {
            let identity = qwen4exp_named(name, pre)
                .identify(path, None, "--model")
                .unwrap();
            assert_eq!(identity.model(), Model::Qwen38FlashNext, "{name} {pre:?}");
            assert_eq!(identity.wide_prefill_chunk(), None, "{name} {pre:?}");
        }
        for model in crate::hub::MODELS {
            let official = Identity::Official(model).wide_prefill_chunk();
            assert_eq!(official, model.wide_prefill_chunk(), "{model}");
            assert_eq!(
                Identity::Assumed(model).wide_prefill_chunk(),
                None,
                "{model}"
            );
            if model != Model::Qwen4_35BA3B {
                assert_eq!(official, None, "{model}");
            }
        }

        // Without a wide chunk every architecture walks as it always did.
        for arch in [Arch::Dense, Arch::Moe, Arch::Flint, Arch::Qwen4Exp] {
            for pos in [0usize, 4096, 49_152, 49_153, 131_072] {
                assert_eq!(arch.wide_chunk_at(None, pos), arch.prefill_chunk_at(pos));
                assert_eq!(
                    arch.wide_chunk_untiered_at(None, pos),
                    arch.prefill_chunk_default()
                );
            }
        }
    }

    /// The chunk walks on Qwen4-35B-A3B at the bound's edges. A forward is
    /// 4096 wide exactly while the cache holds at most 16,384 tokens once it
    /// has landed; a resume takes the width its own position allows and never
    /// widens later; a pinned width replaces every rule on both walks; and
    /// Flash-Next, on the same architecture, walks as it always did.
    #[test]
    fn the_chunk_walks_hold_at_the_wide_bound() {
        let arch = Arch::Qwen4Exp;
        let wide = crate::hub::Model::Qwen4_35BA3B.wide_prefill_chunk();
        let flash = crate::hub::Model::Qwen38FlashNext.wide_prefill_chunk();
        assert_eq!(flash, None);

        // (prompt length, one-shot widths on Qwen4-35B-A3B)
        let oneshot: [(usize, &[usize]); 8] = [
            (1, &[1]),
            (4096, &[4096]),
            (4097, &[4096, 1]),
            (16_000, &[4096, 4096, 4096, 3712]),
            (16_384, &[4096, 4096, 4096, 4096]),
            (16_385, &[4096, 4096, 4096, 4096, 1]),
            (20_000, &[4096, 4096, 4096, 4096, 2048, 1568]),
            (0, &[]),
        ];
        for (len, want) in oneshot {
            assert_eq!(
                arch.oneshot_chunk_widths(wide, None, len),
                want,
                "one-shot {len}"
            );
            // Below the first tier boundary the tiered walk is the same walk.
            assert_eq!(
                arch.span_chunk_widths(wide, None, 0, len),
                want,
                "span {len}"
            );
            let narrow: Vec<usize> = prefill_span_chunks(|_| 2048, 0, len);
            assert_eq!(
                arch.oneshot_chunk_widths(flash, None, len),
                narrow,
                "Flash-Next {len}"
            );
            assert_eq!(
                arch.span_chunk_widths(flash, None, 0, len),
                narrow,
                "Flash-Next {len}"
            );
        }

        // The width of the forward at each start position.
        for (pos, width) in [
            (0usize, 4096usize),
            (4096, 4096),
            (4097, 4096),
            (12_288, 4096),
            (12_289, 2048),
            (16_000, 2048),
            (16_383, 2048),
            (16_384, 2048),
            (16_385, 2048),
            (49_151, 2048),
        ] {
            assert_eq!(arch.wide_chunk_at(wide, pos), width, "tiered at {pos}");
            assert_eq!(
                arch.wide_chunk_untiered_at(wide, pos),
                width,
                "one-shot at {pos}"
            );
        }

        // A resume at an arbitrary position: wide while a whole wide chunk
        // still lands inside the bound, then the architecture's width, with
        // the cache never past 16,384 at the end of a wide forward.
        assert_eq!(
            arch.span_chunk_widths(wide, None, 5000, 14_000),
            vec![4096, 4096, 2048, 2048, 1712]
        );
        assert_eq!(
            arch.span_chunk_widths(wide, None, 12_289, 5000),
            vec![2048, 2048, 904]
        );
        for start in [0usize, 1, 777, 5000, 9001, 12_288, 12_289, 16_383, 40_000] {
            let mut pos = start;
            let mut last = usize::MAX;
            for width in arch.span_chunk_widths(wide, None, start, 60_000) {
                assert!(width <= last, "a span from {start} widened at {pos}");
                assert!(
                    width < 4096 || pos + width <= 16_384,
                    "wide past the bound at {pos}"
                );
                last = width;
                pos += width;
            }
            assert_eq!(pos, start + 60_000);
        }
        // Deep in the context the two walks part: the span tapers.
        assert_eq!(
            arch.span_chunk_widths(wide, None, 65_536, 3000),
            vec![1024, 1024, 952]
        );

        // A pinned width is used at every position, on both walks, inside the
        // bound and past it.
        for pinned in [512usize, 2048, 4096, 8192] {
            let want = prefill_span_chunks(|_| pinned, 0, 70_000);
            assert_eq!(arch.oneshot_chunk_widths(wide, Some(pinned), 70_000), want);
            assert_eq!(arch.span_chunk_widths(wide, Some(pinned), 0, 70_000), want);
            assert_eq!(
                arch.span_chunk_widths(wide, Some(pinned), 12_345, 9000),
                prefill_span_chunks(|_| pinned, 12_345, 9000)
            );
        }
    }

    /// Two checkpoints share the qwen4exp graph and differ in vocabulary, and
    /// the file says which in `tokenizer.ggml.pre`. A file whose name
    /// identifies nothing is assumed to be the checkpoint of the vocabulary it
    /// declares, so a renamed Qwen4 conversion keeps the Qwen4 tokenizer and
    /// chat dialect; without the key the architecture's entry stands.
    #[test]
    fn an_unnamed_qwen4exp_file_is_assumed_by_the_vocabulary_it_declares() {
        use crate::hub::{Model, VocabFamily};
        let path = std::path::Path::new("/models/custom.gguf");
        let identify = |pre| {
            qwen4exp_named("Somebody's finetune", pre)
                .identify(path, None, "--model")
                .unwrap()
        };
        assert_eq!(
            identify(Some("qwen4")),
            Identity::Assumed(Model::Qwen4_35BA3B)
        );
        assert_eq!(
            identify(Some("qwen35")),
            Identity::Assumed(Model::Qwen38FlashNext)
        );
        assert_eq!(identify(None), Identity::Assumed(Model::Qwen38FlashNext));

        assert_eq!(
            qwen4exp_named("x", Some("qwen4")).declared_vocab_family(),
            Some(VocabFamily::Qwen4)
        );
        assert_eq!(
            qwen4exp_named("x", Some("qwen35")).declared_vocab_family(),
            Some(VocabFamily::Qwen36)
        );
        assert_eq!(qwen4exp_named("x", None).declared_vocab_family(), None);
        // Other architectures ship one vocabulary each and declare nothing.
        assert_eq!(named(Arch::Moe, None).declared_vocab_family(), None);
    }

    /// A name and a pre-tokenizer that point at different vocabularies are a
    /// load error naming both, whether the name is the file's own or a
    /// selection made beside it. Agreement is accepted either way round.
    #[test]
    fn a_qwen4exp_name_that_contradicts_the_declared_vocabulary_is_an_error() {
        use crate::hub::Model;
        let path = std::path::Path::new("/models/custom.gguf");
        for (name, pre) in [("Qwen4-35B-A3B", "qwen35"), ("Qwen3.8 Flash Next", "qwen4")] {
            let err = qwen4exp_named(name, Some(pre))
                .identify(path, None, "--model")
                .unwrap_err()
                .to_string();
            assert!(err.contains(&format!("`{pre}`")), "{err}");
            assert!(err.contains("disagree"), "{err}");
        }
        let err = qwen4exp_named("Qwen4-35B-A3B", Some("qwen35"))
            .identify(path, None, "--model")
            .unwrap_err()
            .to_string();
        assert!(err.contains("Qwen4-35B-A3B"), "{err}");

        // A selection settles a file that names nothing, and must agree with
        // what the file declares.
        let unnamed = qwen4exp_named("Somebody's finetune", Some("qwen4"));
        let err = unnamed
            .identify(path, Some(Model::Qwen38FlashNext), "the payload")
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("the payload") && err.contains("`qwen4`"),
            "{err}"
        );
        assert_eq!(
            unnamed
                .identify(path, Some(Model::Qwen4_35BA3B), "the payload")
                .unwrap(),
            Identity::Official(Model::Qwen4_35BA3B)
        );

        assert_eq!(
            qwen4exp_named("Qwen4-35B-A3B", Some("qwen4"))
                .identify(path, None, "--model")
                .unwrap(),
            Identity::Official(Model::Qwen4_35BA3B)
        );
        assert_eq!(
            qwen4exp_named("Qwen3.8 Flash Next", Some("qwen35"))
                .identify(path, None, "--model")
                .unwrap(),
            Identity::Official(Model::Qwen38FlashNext)
        );
    }

    /// A qwen4exp file runs to 262,144 tokens however far it was trained, and
    /// says why; a file trained to that or less, and every other architecture,
    /// runs to its trained context with nothing to say.
    #[test]
    fn the_usable_context_is_capped_where_the_path_is_verified_to() {
        let mut long = qwen4exp_named("Qwen4-35B-A3B", Some("qwen4"));
        long.n_ctx_train = 1_048_576;
        assert_eq!(long.usable_context(), 262_144);
        let reason = long.context_cap_reason().expect("the cap applies");
        assert!(
            reason.contains("262144") && reason.contains("1048576") && reason.contains("verified"),
            "{reason}"
        );

        let mut flash = qwen4exp_named("Qwen3.8 Flash Next", Some("qwen35"));
        flash.n_ctx_train = 262_144;
        assert_eq!(flash.usable_context(), 262_144);
        assert_eq!(flash.context_cap_reason(), None);

        let mut moe = named(Arch::Moe, None);
        moe.n_ctx_train = 1_048_576;
        assert_eq!(moe.usable_context(), 1_048_576);
        assert_eq!(moe.context_cap_reason(), None);
    }

    /// The full qwen4exp parse against the real file's values: shared geometry
    /// through the existing paths, plus the hyper-connection, indexer and PLE
    /// groups in the arch-specific sub-config.
    #[test]
    fn qwen4exp_parses_the_real_files_values() {
        let cfg = XwenConfig::from_gguf(&content(qwen4exp_metadata())).unwrap();
        assert_eq!(cfg.arch, Arch::Qwen4Exp);
        assert_eq!(cfg.general_name.as_deref(), Some("Qwen3.8 Flash Next"));
        assert_eq!(cfg.n_layer, 48);
        assert_eq!(cfg.hidden, 2560);
        assert_eq!(cfg.n_head(0), 24);
        assert_eq!(cfg.n_kv_head, 2);
        assert_eq!(cfg.head_dim, 256);
        assert_eq!(cfg.dense_ff, 0);
        assert_eq!(cfg.n_expert, 512);
        assert_eq!(cfg.n_expert_used, 10);
        assert_eq!(cfg.expert_ff, 640);
        assert_eq!(cfg.shared_expert_ff, 640);
        assert_eq!(cfg.linear_k_heads, 16);
        assert_eq!(cfg.linear_v_heads, 48);
        assert_eq!(cfg.linear_head_dim, 128);
        assert_eq!(cfg.n_ctx_train, 262144);
        assert!(cfg.is_full_attn(3) && cfg.is_full_attn(47));
        assert!(!cfg.is_full_attn(0) && !cfg.is_full_attn(46));
        // Both chat stops, whichever one the file advertised as eos.
        assert!(cfg.eog_tokens.contains(&248046) && cfg.eog_tokens.contains(&248044));

        let q4 = cfg.qwen4exp.as_ref().unwrap();
        assert_eq!(q4.hc_count, 4);
        assert_eq!(q4.hc_low_rank, 320);
        assert_eq!(q4.indexer_heads, 4);
        assert_eq!(q4.indexer_head_dim, 128);
        assert_eq!(q4.indexer_top_k, 2048);
        assert_eq!(q4.indexer_compress_ratio, 4);

        let ple = q4.ple.as_ref().unwrap();
        assert_eq!(ple.layers, vec![1]);
        assert_eq!(ple.ngram_size, 3);
        assert_eq!(ple.heads_per_ngram, 8);
        assert_eq!(ple.conv_kernel, 4);
        assert_eq!(ple.eos_token_id, 248044);
        assert_eq!(ple.image_token_id, None);
        assert_eq!(ple.row_dim, 160);
        // Read back at full width: these exceed u32 and must not round.
        assert_eq!(
            ple.layer_multipliers,
            vec![25_214_903_917, 22_695_477_037, 30_268_512_953]
        );
        assert_eq!(ple.head_vocab_sizes.len(), 16);
        assert_eq!(ple.head_offsets.len(), 16);
        assert_eq!(ple.head_vocab_sizes[0], 20_000_003);
        assert_eq!(ple.head_offsets[0], 0);
        assert_eq!(ple.head_offsets[1], 20_000_003);
    }

    /// The per-layer ratio array must agree with the layer cadence: nonzero
    /// exactly on the full-attention layers, one uniform value across them.
    #[test]
    fn qwen4exp_compress_ratios_must_match_the_cadence() {
        let key = "qwen4exp.attention.compress_ratios";
        let with_ratios = |f: &dyn Fn(usize) -> i32| {
            let mut m = qwen4exp_metadata();
            m.insert(
                key.to_string(),
                Value::Array((0..48).map(|il| Value::I32(f(il))).collect()),
            );
            content(m)
        };
        // A ratio on a DeltaNet layer.
        let bad = with_ratios(&|il| if (il + 1) % 4 == 0 || il == 0 { 4 } else { 0 });
        assert!(XwenConfig::from_gguf(&bad).is_err());
        // A full-attention layer without one.
        let bad = with_ratios(&|il| if (il + 1) % 4 == 0 && il != 3 { 4 } else { 0 });
        assert!(XwenConfig::from_gguf(&bad).is_err());
        // Mixed nonzero values have no single indexer geometry.
        let bad = with_ratios(&|il| match il {
            il if (il + 1) % 4 != 0 => 0,
            7 => 8,
            _ => 4,
        });
        assert!(XwenConfig::from_gguf(&bad).is_err());
        // An array that does not cover the stack.
        let mut m = qwen4exp_metadata();
        m.insert(key.to_string(), Value::Array(vec![Value::I32(4)]));
        assert!(XwenConfig::from_gguf(&content(m)).is_err());
    }

    /// Hyper-connections are structural on this arch — a file without the keys
    /// cannot be sized, so it is refused rather than defaulted.
    #[test]
    fn qwen4exp_requires_the_hyper_connection_keys() {
        for key in [
            "qwen4exp.hyper_connection.count",
            "qwen4exp.hyper_connection.low_rank",
        ] {
            let mut m = qwen4exp_metadata();
            m.remove(key);
            assert!(
                XwenConfig::from_gguf(&content(m)).is_err(),
                "parse succeeded without {key}"
            );
        }
    }

    /// A checkpoint without `ple.layers` — or with an empty list — ships no
    /// n-gram table; the rest of the config still parses.
    #[test]
    fn absent_or_empty_ple_layers_means_no_ple() {
        let mut m = qwen4exp_metadata();
        m.remove("qwen4exp.ple.layers");
        let cfg = XwenConfig::from_gguf(&content(m)).unwrap();
        assert!(cfg.qwen4exp.as_ref().unwrap().ple.is_none());

        let mut m = qwen4exp_metadata();
        m.insert("qwen4exp.ple.layers".to_string(), Value::Array(vec![]));
        let cfg = XwenConfig::from_gguf(&content(m)).unwrap();
        assert!(cfg.qwen4exp.as_ref().unwrap().ple.is_none());
    }

    /// A present PLE group must describe a coherent flat table: head counts
    /// tied to the n-gram geometry, one hash multiplier per token position,
    /// a nonzero modulus per head, and offsets tiling the table.
    #[test]
    fn ple_geometry_is_validated() {
        let with = |key: &str, v: Value| {
            let mut m = qwen4exp_metadata();
            m.insert(key.to_string(), v);
            content(m)
        };
        let u64s = |vals: Vec<u64>| Value::Array(vals.into_iter().map(Value::U64).collect());

        // 15 vocab sizes for (ngram_size 3 - 1) x heads_per_ngram 8 = 16 heads.
        let bad = with(
            "qwen4exp.ple.head_vocab_sizes",
            u64s((0..15).map(|i| 20_000_003 + 6 * i).collect()),
        );
        assert!(XwenConfig::from_gguf(&bad).is_err());
        // Offsets not covering every head.
        let bad = with("qwen4exp.ple.head_offsets", u64s(vec![0]));
        assert!(XwenConfig::from_gguf(&bad).is_err());
        // Two multipliers cannot hash the trigram head's third position.
        let bad = with(
            "qwen4exp.ple.layer_multipliers",
            u64s(vec![25_214_903_917, 22_695_477_037]),
        );
        assert!(XwenConfig::from_gguf(&bad).is_err());
        // A zero vocab size is a future modulo-by-zero. Zeroing the LAST head
        // keeps the fixture's offsets a valid running sum, so this trips the
        // zero check specifically.
        let bad = with(
            "qwen4exp.ple.head_vocab_sizes",
            u64s(
                (0..16)
                    .map(|i| if i == 15 { 0 } else { 20_000_003 + 6 * i })
                    .collect(),
            ),
        );
        assert!(XwenConfig::from_gguf(&bad).is_err());
        // Offsets that are not the running sum of the vocab sizes (the
        // fixture's former uniform-stride values) make heads overlap.
        let bad = with(
            "qwen4exp.ple.head_offsets",
            u64s((0..16).map(|i| i * 20_000_096).collect()),
        );
        assert!(XwenConfig::from_gguf(&bad).is_err());
        // An order below 2 describes no n-gram heads at all.
        let bad = with("qwen4exp.ple.ngram_size", Value::U32(1));
        assert!(XwenConfig::from_gguf(&bad).is_err());
    }

    /// The PLE token ids are exact u32s: a value past u32::MAX is refused, not
    /// truncated to a different valid-looking id. And an absent image id (a
    /// text-only conversion) is `None`, while a present-but-malformed one is
    /// an error — never collapsed into absence.
    #[test]
    fn ple_token_ids_are_checked_not_truncated() {
        let with = |key: &str, v: Value| {
            let mut m = qwen4exp_metadata();
            m.insert(key.to_string(), v);
            content(m)
        };
        let bad = with("qwen4exp.ple.eos_token_id", Value::U64(1 << 33));
        assert!(XwenConfig::from_gguf(&bad).is_err());

        let bad = with("qwen4exp.ple.image_token_id", Value::U64(u64::MAX));
        assert!(XwenConfig::from_gguf(&bad).is_err());
        let bad = with(
            "qwen4exp.ple.image_token_id",
            Value::String("nope".to_string()),
        );
        assert!(XwenConfig::from_gguf(&bad).is_err());
        let ok = with("qwen4exp.ple.image_token_id", Value::U32(248047));
        let cfg = XwenConfig::from_gguf(&ok).unwrap();
        let ple = cfg.qwen4exp.unwrap().ple.unwrap();
        assert_eq!(ple.image_token_id, Some(248047));
        // The absent-key => None case is pinned by
        // `qwen4exp_parses_the_real_files_values`.
    }

    /// GGUF writers emit integer arrays at any width and signedness; the u64
    /// reader accepts every non-negative integer entry — the narrow signed
    /// widths included — and refuses negatives, booleans (candle's `to_u64`
    /// would upcast them to 0/1) and non-arrays.
    #[test]
    fn u64_arrays_accept_every_integer_width_and_refuse_non_integers() {
        let with = |v: Value| {
            let mut m = std::collections::HashMap::new();
            m.insert("k".to_string(), v);
            content(m)
        };
        let big = 30_268_512_953_u64;
        let ok = with(Value::Array(vec![Value::I64(big as i64), Value::U32(7)]));
        assert_eq!(Meta(&ok).u64_array("k").unwrap(), vec![big, 7]);
        let ok = with(Value::Array(vec![Value::U64(u64::MAX)]));
        assert_eq!(Meta(&ok).u64_array("k").unwrap(), vec![u64::MAX]);
        let ok = with(Value::Array(vec![
            Value::I8(7),
            Value::I16(300),
            Value::U8(9),
            Value::U16(70),
        ]));
        assert_eq!(Meta(&ok).u64_array("k").unwrap(), vec![7, 300, 9, 70]);
        let negative = with(Value::Array(vec![Value::I64(-1)]));
        assert!(Meta(&negative).u64_array("k").is_err());
        let negative = with(Value::Array(vec![Value::I8(-1)]));
        assert!(Meta(&negative).u64_array("k").is_err());
        let boolean = with(Value::Array(vec![Value::Bool(true)]));
        assert!(Meta(&boolean).u64_array("k").is_err());
        let scalar = with(Value::U64(3));
        assert!(Meta(&scalar).u64_array("k").is_err());
        let missing = with(Value::U64(3));
        assert!(Meta(&missing).u64_array("absent").is_err());
    }

    /// The per-arch construction-time knobs: z-gate activation and the MoE
    /// renorm floor. Divergence lives here, never in a per-token branch.
    #[test]
    fn per_arch_gates_and_floors() {
        assert_eq!(Arch::Dense.z_gate(), ZGate::Silu);
        assert_eq!(Arch::Moe.z_gate(), ZGate::Silu);
        assert_eq!(Arch::Qwen4Exp.z_gate(), ZGate::Sigmoid);
        assert_eq!(Arch::Dense.moe_sum_floor(), MOE_SUM_FLOOR);
        assert_eq!(Arch::Moe.moe_sum_floor(), 6.103515625e-5);
        assert_eq!(Arch::Qwen4Exp.moe_sum_floor(), 0.0);
        assert_eq!(Arch::Qwen4Exp.key(), "qwen4exp");
        assert_eq!(
            Arch::Qwen4Exp.model(),
            Some(crate::hub::Model::Qwen38FlashNext)
        );
        assert!(Arch::Dense.model().is_some() && Arch::Moe.model().is_some());
    }

    /// The real `Qwen/Qwen3-4B` config.json, through the whole path a
    /// safetensors checkpoint takes: `Qwen3Config::from_hf` and then
    /// `from_qwen3`. Self-skips when the checkpoint is not in the local cache.
    ///
    /// Pinned as a whole config rather than field by field somewhere else,
    /// because the fields that matter most here are the ones that are ZERO —
    /// the DeltaNet and expert geometry a hybrid checkpoint fills in. A
    /// nonzero `linear_v_heads` would have the stack allocate recurrent state
    /// for an architecture that has none, and nothing else would notice.
    #[test]
    fn the_real_qwen3_config_round_trips_into_an_xwen_config() {
        let Some(config) = crate::test_support::checkpoint_or_skip(crate::hub::Model::Qwen34B)
        else {
            return;
        };
        let bytes = std::fs::read(&config).unwrap();
        let qwen3 = crate::qwen3::Qwen3Config::from_json_bytes(&bytes).unwrap();
        let cfg = XwenConfig::from_qwen3(&qwen3, None);

        assert_eq!(cfg.arch, Arch::Qwen3);
        assert_eq!(cfg.general_name, None);
        assert_eq!(cfg.n_layer, 36);
        assert_eq!(cfg.hidden, 2560);
        assert_eq!(cfg.vocab, 151936);
        assert_eq!(cfg.n_head, vec![32; 36]);
        assert_eq!(cfg.n_kv_head, 8);
        assert_eq!(cfg.head_dim, 128);
        assert_eq!(cfg.dense_ff, 9728);
        assert_eq!(cfg.rms_eps, 1e-6);
        assert_eq!(cfg.n_ctx_train, 40960);

        // Every layer is full attention: there is no hybrid cadence here, and
        // `is_full_attn` is what the KV allocation walks.
        assert_eq!(cfg.layer_kind, vec![LayerKind::Full; 36]);
        assert!((0..cfg.n_layer).all(|il| cfg.is_full_attn(il)));

        // Nothing recurrent and nothing routed, so both derived widths are zero
        // and no state is sized from them.
        assert_eq!(
            (
                cfg.linear_k_heads,
                cfg.linear_v_heads,
                cfg.linear_head_dim,
                cfg.conv_kernel
            ),
            (0, 0, 0, 0)
        );
        assert_eq!(cfg.conv_dim(), 0);
        assert_eq!(cfg.linear_v_dim(), 0);
        assert_eq!(
            (
                cfg.n_expert,
                cfg.n_expert_used,
                cfg.expert_ff,
                cfg.shared_expert_ff
            ),
            (0, 0, 0, 0)
        );
        assert!(cfg.qwen4exp.is_none());

        // Full NEoX rope over the whole 128-wide head at the file's own base —
        // NOT the partial 64 at 1e7 the 3.6/3.8 graphs use.
        assert!(
            matches!(cfg.rope(), RopeKind::Plain { freq_base, n_rot } if *freq_base == 1e6 && *n_rot == 128),
            "{:?}",
            cfg.rope()
        );

        // The Qwen3 stops, and only those: the 3.6 ids `from_gguf` unions in
        // are two arbitrary tokens in this vocabulary.
        assert_eq!(cfg.eog_tokens, crate::qwen3::QWEN3_EOG.to_vec());
        assert_eq!(cfg.eog_tokens, vec![151645, 151643]);
        for id in LagunaTokenizer::EOG {
            assert!(!cfg.eog_tokens.contains(&id), "{id} is a Qwen 3.6 stop");
        }
    }

    /// Instruct-2507 differs from the base release in exactly the two values
    /// its config.json differs in, and `from_qwen3` carries both: the rope base
    /// the identity rule reads, and the context length everything sizes against.
    #[test]
    fn the_instruct_release_carries_its_own_theta_and_context() {
        let Some(config) =
            crate::test_support::checkpoint_or_skip(crate::hub::Model::Qwen34BInstruct2507)
        else {
            return;
        };
        let bytes = std::fs::read(&config).unwrap();
        let qwen3 = crate::qwen3::Qwen3Config::from_json_bytes(&bytes).unwrap();
        let cfg = XwenConfig::from_qwen3(&qwen3, None);
        assert_eq!(cfg.n_ctx_train, 262144);
        assert!(
            matches!(cfg.rope(), RopeKind::Plain { freq_base, .. } if *freq_base == 5e6),
            "{:?}",
            cfg.rope()
        );
    }

    /// A qwen3 GGUF is refused by name rather than by the generic
    /// "expected a Qwen GGUF" message, because it IS a Qwen model this build
    /// knows — it just does not read it from a GGUF.
    #[test]
    fn a_qwen3_gguf_is_refused_by_pointing_at_the_safetensors_form() {
        let mut md = std::collections::HashMap::new();
        md.insert(
            "general.architecture".to_string(),
            Value::String("qwen3".to_string()),
        );
        let err = XwenConfig::from_gguf(&content(md)).unwrap_err().to_string();
        assert!(err.contains("qwen3"), "{err}");
        assert!(err.contains("safetensors"), "{err}");
        assert!(err.contains("qwen3-4b"), "{err}");
    }
    /// The prefill chunk holds the fitted width through the short-context
    /// regime and halves once per doubling of the cache past the sparse gate,
    /// down to the floor. What it keeps flat is the product the transients are
    /// proportional to: chunk times cache length.
    #[test]
    fn the_prefill_chunk_halves_once_per_doubling_past_the_sparse_gate() {
        let gate = crate::ops::QSA_SPARSE_MIN_KV_DEFAULT;
        assert_eq!(gate, 49152, "the tiering's boundaries are quoted from this");

        for &pos in &[0, 1, 8192, 49151, gate] {
            assert_eq!(
                Arch::Qwen4Exp.prefill_chunk_at(pos),
                2048,
                "at {pos} the fitted chunk still fits"
            );
        }
        for &pos in &[gate + 1, 65536, 2 * gate] {
            assert_eq!(Arch::Qwen4Exp.prefill_chunk_at(pos), 1024, "at {pos}");
        }
        for &pos in &[2 * gate + 1, 131072, 262144, usize::MAX] {
            assert_eq!(
                Arch::Qwen4Exp.prefill_chunk_at(pos),
                MIN_PREFILL_CHUNK,
                "at {pos} the chunk is at the floor"
            );
        }

        // The dense architectures start at the floor, so context changes nothing.
        for arch in [Arch::Dense, Arch::Qwen3] {
            for &pos in &[0, gate, 262144] {
                assert_eq!(arch.prefill_chunk_at(pos), MIN_PREFILL_CHUNK);
            }
        }

        // The 35B-A3B shares the fitted 2048 and does NOT taper: no indexer, no
        // gathered columns, 20.4 GB of weights, and a tok/s target to protect.
        assert!(!Arch::Moe.tapers_prefill_chunk());
        assert!(Arch::Qwen4Exp.tapers_prefill_chunk());
        for &pos in &[0, gate, 98_304, 262_144] {
            assert_eq!(Arch::Moe.prefill_chunk_at(pos), 2048, "at {pos}");
        }

        // A narrowing is never a widening: the width is monotonically
        // non-increasing in position, which is what lets a span re-ask for it at
        // each chunk without a chunk ever growing mid-prompt.
        let mut previous = Arch::Qwen4Exp.prefill_chunk_at(0);
        for pos in (0..300_000).step_by(1024) {
            let now = Arch::Qwen4Exp.prefill_chunk_at(pos);
            assert!(now <= previous, "chunk widened at {pos}");
            previous = now;
        }
    }
    /// Every prefill loop feeds a span through `prefill_span_chunks`, so the
    /// sequence it produces is the one the GPU actually sees: each width asked
    /// for at its own chunk's start, the tail whatever is left, and the widths
    /// summing to the span.
    #[test]
    fn a_span_narrows_inside_itself_at_the_tier_boundaries() {
        let arch = Arch::Qwen4Exp;
        let at = |pos: usize| arch.prefill_chunk_at(pos);
        let gate = crate::ops::QSA_SPARSE_MIN_KV_DEFAULT;

        // A span that crosses the first boundary: 2048 while the START of a
        // chunk is at or below the gate, 1024 once a start is past it.
        let widths = prefill_span_chunks(at, gate - 1024, 4096);
        assert_eq!(widths, vec![2048, 1024, 1024]);

        // A chunk starting exactly ON the gate is still the wide one — the tier
        // test is `pos > gate` — so this span does not narrow at all.
        assert_eq!(prefill_span_chunks(at, gate - 2048, 4096), vec![2048, 2048]);

        // And the second boundary, from 1024 down to the floor.
        let widths = prefill_span_chunks(at, 97_792, 2048);
        assert_eq!(widths, vec![1024, 512, 512]);

        // A short span is one chunk, however wide the tier is.
        assert_eq!(prefill_span_chunks(at, 0, 7), vec![7]);
        assert_eq!(prefill_span_chunks(at, 200_000, 100), vec![100]);
        // Nothing to prefill is no forwards.
        assert!(prefill_span_chunks(at, 0, 0).is_empty());

        // The widths always sum to the span and never exceed the tier's width.
        for &(start, len) in &[(0usize, 5000usize), (gate, 9000), (120_000, 3000)] {
            let widths = prefill_span_chunks(at, start, len);
            assert_eq!(widths.iter().sum::<usize>(), len, "{start}+{len}");
            let mut pos = start;
            for w in widths {
                assert!(w <= at(pos), "{start}+{len}: {w} at {pos}");
                pos += w;
            }
        }

        // A pinned width is used at every position, boundaries and all.
        let pinned = prefill_span_chunks(|_| 2048, gate - 1024, 5120);
        assert_eq!(pinned, vec![2048, 2048, 1024]);
    }
}
