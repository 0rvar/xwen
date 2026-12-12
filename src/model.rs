use std::sync::Arc;

use anyhow::{Context, Result, bail, ensure};
use candle_core::{DType, Device, Module, Tensor};
use candle_nn::RmsNorm;

use crate::attention::{AttnBlock, AttnWeights, PrefillMask};
use crate::config::{Arch, LayerKind, XwenConfig};
use crate::gguf::{GgufFile, QLinear, Weights};
use crate::kv_cache::{
    CacheSnapshot, HostFullKv, HostSnapshot, KvCheckpoint, LayerCache, LayerCheckpoint,
    LayerSnapshot, MaskKind,
};
use crate::linear_attn::LinearAttnBlock;
use crate::moe::{DenseMlp, MoeBlock};
use crate::ops::ExpertRunner;
use crate::rope::Rope;
use crate::stack_profile::Stage;

/// Warn at load if the worst-case resident footprint (weights mmap-uploaded to
/// the device plus the KV cache grown to its `max_ctx` ceiling) exceeds this.
/// The Q4_K_M checkpoints are 19-20GB and the largest blessed file (27B Q8_0)
/// 28.6GB, with a 17GB KV ceiling at the 27B's full 256k window — so this
/// fires only on a `--max-ctx` far past anything the checkpoints support.
const MEMORY_WARN_BYTES: u64 = 90 * 1024 * 1024 * 1024;

/// The context ceiling a load will honour: what the caller asked for, capped at
/// what the checkpoint was converted with. Going past the trained context needs
/// a rope override at load, which nothing here does, so a larger request is
/// trimmed rather than honoured into gibberish.
///
/// `serve` has always done this in `resolve_context_length`, which additionally
/// reports the clamp through the server log; the one-shot surfaces never did,
/// and their `--max-ctx` default is a number a converted-smaller checkpoint can
/// be well below. So the rule lives HERE, at the one place every surface passes
/// through, and serve's own resolve runs first and makes this a no-op there —
/// which is why a served clamp is still reported once, through `ServeLog`.
///
/// `usable` is [`XwenConfig::usable_context`], which on one architecture is
/// below the trained context because the path is verified no further. That
/// case is refused, not trimmed: `capped` carries the sentence saying why, and
/// a request past such a cap can only have been typed (every default sits
/// under it), so it gets an answer instead of a quieter run than was asked for.
fn clamp_context_length(requested: usize, usable: usize, capped: Option<String>) -> Result<usize> {
    anyhow::ensure!(requested > 0, "--max-ctx must be at least 1");
    if requested <= usable {
        return Ok(requested);
    }
    if let Some(reason) = capped {
        anyhow::bail!("--max-ctx {requested} is refused: {reason}");
    }
    eprintln!(
        "xwen: --max-ctx {requested} is past this checkpoint's trained context \
         {usable}; running at {usable}",
    );
    Ok(usable)
}

/// Initial full-attention KV allocation, in positions. `max_ctx` is a CEILING,
/// not an allocation: each full-attention layer starts at this many slots
/// (or `max_ctx`, if smaller) and doubles on demand as a sequence grows into
/// it (`grow_kv_capacity`), so a 128k+ context budget costs memory only when a
/// conversation actually reaches it — and costs it only until the model is
/// dropped, which is what shrinks a grown cache back down (the serve engine's
/// idle unload rides this). 8192 positions are 0.5 GiB across the 27B's 16
/// full layers (64 KiB/token, `Model::kv_bytes_per_token`) and 0.16 GiB
/// across the 35B's 10 (20 KiB/token).
const KV_INITIAL_CTX: usize = 8192;

/// What a stack run hands back: the pre-lm_head hidden states `[seq, hidden]`
/// for every position, the named parity taps collected when capture is on, and
/// the `(layer, l_out)` spec-decode taps the drafter reads.
pub(crate) type StackOutput = (Tensor, Vec<(String, Tensor)>, Vec<(usize, Tensor)>);

/// The per-layer FFN: a plain SwiGLU MLP on the dense checkpoint, the
/// softmax-routed MoE block (routed experts + gated shared expert) on both MoE
/// ones. Flint mixes the two per layer: dense on its leading layers, a
/// sigmoid-routed MoE block with an ungated shared expert on the rest.
///
/// `pub(crate)` because `qwen4exp::stack` runs the same blocks through a
/// different residual (D14) and therefore has to match on this.
pub(crate) enum Ffn {
    Dense(DenseMlp),
    Moe(MoeBlock),
}

/// The per-layer sequence mixer: softmax attention over a KV cache on the
/// `(il + 1) % 4 == 0` layers, gated DeltaNet over a recurrent state on the
/// other three in four.
pub(crate) enum Mixer {
    Full(AttnBlock),
    Linear(LinearAttnBlock),
    /// Flint's attention (full or sliding, roped or not, with sinks), which
    /// owns its own mask: [`crate::flint::FlintAttn`].
    Flint(crate::flint::FlintAttn),
}

/// The output projection `[seq, hidden] -> [seq, vocab]`, in whichever form
/// the checkpoint stores it: a quantized `output.weight` on every GGUF
/// checkpoint, or the BF16 token embedding itself on a tied-head safetensors
/// checkpoint (Qwen3-4B ships no separate head; `Bf16` is the very tensor
/// `XwenModel::embed` gathers rows from, shared by handle, never copied).
pub(crate) enum LmHead {
    Quant(QLinear),
    Bf16(Tensor),
}

impl LmHead {
    /// The raw projection over every row of `h`. The quantized arm is the
    /// QMatMul path (with the small-batch window `QLinear::forward` owns); the
    /// BF16 arm is `ops::matmul_bf16`, whose own host split runs the gemv at
    /// `seq <= 8` and the tensor gemm above, so a one-row decode never pays the
    /// gemm here either.
    fn forward(&self, h: &Tensor) -> Result<Tensor> {
        match self {
            Self::Quant(q) => Ok(q.forward(h)?),
            Self::Bf16(w) => crate::ops::matmul_bf16(w, h),
        }
    }
}

/// One transformer layer: pre-attention norm + mixer, pre-FFN norm + FFN. Both
/// residual adds are owned by `XwenModel::forward`, not here.
///
/// `ffn_norm` is loaded from `post_attention_norm` — there is no `ffn_norm`
/// tensor, and despite the name it is the PRE-MLP norm (HF semantics), not a
/// Gemma-style post-norm.
///
/// Both norms are `None` on qwen4exp, whose file carries neither: there the
/// normalization lives inside the hyper-connection gate that reads the residual
/// carrier, and `qwen4exp::stack::run_stack_hc` — the only code that runs those
/// layers — never looks at these fields.
pub(crate) struct Layer {
    attn_norm: Option<RmsNorm>,
    pub(crate) mixer: Mixer,
    ffn_norm: Option<RmsNorm>,
    pub(crate) ffn: Ffn,
}

/// The assembled model: embeddings, the layer stack (attention/DeltaNet +
/// dense/MoE FFN), final norm, lm_head. Holds the per-layer KV and recurrent
/// caches; batch=1 by design. Exposes per-layer residual taps for the parity
/// harness and the DFlash drafter.
pub struct XwenModel {
    pub(crate) cfg: XwenConfig,
    /// The wide prefill chunk this load takes, from the identity it was
    /// loaded under ([`crate::config::Identity::wide_prefill_chunk`]). `None`
    /// on a load nobody identified.
    pub(crate) wide_prefill: Option<crate::hub::WidePrefillChunk>,
    pub(crate) device: Device,
    /// Dequantized token embeddings `[vocab, hidden]`, f16 on Metal (halves the
    /// 1.2GB f32 footprint) or f32 elsewhere. Rows are gathered per forward.
    embed: Tensor,
    pub(crate) layers: Vec<Layer>,
    pub(crate) caches: Vec<LayerCache>,
    /// The qwen4exp subsystems: per-layer hyper-connection gates, QSA indexers
    /// with their raw-key caches, the PLE layer with its own recurrent state,
    /// and the tail mixer. `Some` exactly on `Arch::Qwen4Exp`, and its presence
    /// is what routes `run_stack` to the second graph (D14).
    pub(crate) qwen4exp: Option<crate::qwen4exp::stack::Qwen4ExpParts>,
    /// The Qwen3 dense layer stack: per-layer BF16 projections and F32 norms
    /// plus the shared rope table. `Some` exactly on `Arch::Qwen3`, and its
    /// presence is what routes `run_stack` to `qwen3::stack::run_stack`. The
    /// layers live here rather than in `layers` (which is empty on this
    /// architecture) because they are neither an `AttnBlock` nor a
    /// `DenseMlp`: no output gate, no quantized planes.
    pub(crate) qwen3: Option<crate::qwen3::Qwen3Parts>,
    /// `None` on qwen4exp, which has no `output_norm` tensor — its tail mixer
    /// (`Qwen4ExpParts::output_hc`) is the final normalization.
    pub(crate) output_norm: Option<RmsNorm>,
    lm_head: LmHead,
    /// Retained handle to the lm_head weight's Metal buffer, shared with
    /// `lm_head`'s QTensor (zero-copy). Present only on Metal for the vendored
    /// plain mat-vec (`mv_vendored_supported` — q8_0 on the current official
    /// file, q6_K on the retired original); `None` off Metal or for an
    /// unsupported dtype, in which
    /// case the decode path stays on `lm_head.forward`.
    lm_head_buffer: Option<Arc<candle_metal_kernels::metal::Buffer>>,
    lm_head_dtype: candle_core::quantized::GgmlDType,
    /// Attention weight dtype resolved once at load (F16 default, F32 under
    /// XWEN_ATTN_F32); activations are f32 either way. Surfaced so dump
    /// provenance can record which path ran.
    attn_dtype: DType,
    /// Attention PREFILL gemm path resolved once at load, for dump provenance:
    /// "f32-bypass" when XWEN_ATTN_F32 sends attention through the legacy
    /// dequant-f32 QMatMul (the f16 library, and thus its mm branch, never runs),
    /// else the f16 library's mm-branch kernel — "tensor" (the shipped Metal-4
    /// cooperative-tensor default) or "classic" (the simdgroup kernel, under the
    /// XWEN_ATTN_MM_CLASSIC kill-switch).
    attn_mm: &'static str,
    /// Attention DECODE-projection path resolved once at load, for dump
    /// provenance: "f32-bypass" under XWEN_ATTN_F32 (the whole block is the
    /// legacy dequant-f32 QMatMul), "q8" when the checkpoint stores its attention
    /// weights q8_0 and the vendored decode gemv is active (the current official
    /// file — the production default), else "f16" (the dense f16 gemv — an
    /// f16-attention checkpoint like the retired original, or a q8_0 file under
    /// XWEN_ATTN_DEQUANT).
    attn_decode: &'static str,
    pub(crate) max_ctx: usize,
    /// Positions every full-attention layer currently has allocated — the lazy
    /// KV allocation's high-water mark, `KV_INITIAL_CTX` at load and grown in
    /// lockstep by `grow_kv_capacity` up to the `max_ctx` ceiling.
    kv_slots: usize,
    pub(crate) tap_enabled: bool,
    taps: Vec<(String, Tensor)>,
    /// DFlash spec-decode residual-stream taps: the `l_out` layer indices the
    /// drafter reads (e.g. `[1,10,19,29,38,47]`), or `None` (default). Separate
    /// from the heavyweight parity `taps` above — a single `Option` check per
    /// layer when unset, and only the configured layers' handles are cloned when
    /// set (a cheap Arc bump each, no dtype conversion).
    pub(crate) spec_tap_layers: Option<Vec<usize>>,
    /// The most recent forward's spec taps, in configured order, drained by
    /// `take_spec_taps`.
    spec_taps: Vec<Tensor>,
    /// Whether to retain the post-final-norm hidden for the MTP draft head.
    /// Off by default: a forward that nobody is drafting from should not hold a
    /// `[seq, hidden]` handle alive past its own scope.
    pub(crate) keep_post_norm: bool,
    /// The most recent forward's post-final-norm hidden `[seq, hidden]` f32,
    /// drained by `take_post_norm_hidden`. This is what the MTP head's `h` input
    /// is — NOT the pre-norm residual `spec_taps` carries.
    pub(crate) post_norm_hidden: Option<Tensor>,
    /// Whether to retain the hyper-connection carrier for the `qwen4exp` MTP
    /// draft head. Off by default, for the reason `keep_post_norm` is.
    pub(crate) keep_carrier: bool,
    /// The most recent forward's carrier `[seq, hc_count * hidden]` f32 as it
    /// stands after the last layer and BEFORE the tail mixer, drained by
    /// `take_carrier`. Only the `qwen4exp` stack sets it.
    pub(crate) carrier: Option<Tensor>,
    /// The span the last `kv_checkpoint` armed, `(cache length, tokens)`,
    /// until its `kv_rollback`.
    armed_span: Option<(usize, usize)>,
    /// Whether an armed span is forwarded as one-token decode steps
    /// (`XWEN_VERIFY_ROWWISE`, [`Self::set_verify_rowwise`]).
    verify_rowwise: bool,
    /// Per-stage forward timing, present only under `XWEN_STACK_PROFILE`
    /// (`ops::stack_profile`). `None` — the normal case — costs one `Option`
    /// check per instrumented site; `Some` brackets every stage with device
    /// syncs, which serializes the pipeline and makes the run's throughput
    /// meaningless. Diagnosis only: no arithmetic depends on it.
    pub(crate) profile: Option<crate::stack_profile::StackProfiler>,
    /// Keeps the GGUF mapping (and its Metal view buffers' residency set) alive
    /// for the model's lifetime on the mmap alias load: the aliased attention
    /// f16 planes are plain `Tensor`s that cannot carry the mapping themselves,
    /// so dropping it while the model lives would leave their view buffers (and
    /// the GPU) reading unmapped pages (`gguf::MmapSource`'s lifetime
    /// invariant; expert stacks additionally hold their own clones). One
    /// mapping per shard of a split GGUF — a tensor aliases whichever shard
    /// holds it, so all must stay alive. Empty on the classic copying load.
    _weights_mmap: Vec<Arc<crate::gguf::MmapSource>>,
    /// Identity of the checkpoint this model was loaded from, carried so that
    /// anything persisted from a running model (cache images) can be stamped with
    /// it and refused against a different one. The `GgufFile` it came from is
    /// dropped once loading is done, so the id is copied in here.
    checkpoint: crate::gguf::CheckpointId,
}

impl Drop for XwenModel {
    fn drop(&mut self) {
        // A returned model outlives its loader's guard, including on CLI error
        // paths. Complete submitted work before releasing its weight owners.
        let _drain = crate::memory::DeviceDrain(self.device.clone());
    }
}

impl XwenModel {
    /// Preconditions this stack cannot recover from, checked on the parsed
    /// config before the rope table and the ~1.2 GB token-embedding dequant
    /// materialize anything.
    ///
    /// Only one such precondition exists: a qwen4exp file whose metadata carries
    /// no `qwen4exp` config section. Every hyper-connection gate, indexer and
    /// PLE layer is sized from that section, so its absence is a broken
    /// conversion rather than a checkpoint variant — and failing here rather
    /// than at the first `HcRead::load` keeps the ~1.2 GB dequant out of a run
    /// that cannot finish.
    fn check_arch(cfg: &XwenConfig) -> Result<()> {
        match cfg.arch {
            Arch::Dense | Arch::Moe => Ok(()),
            Arch::Flint => {
                ensure!(
                    cfg.flint.is_some(),
                    "this file declares architecture flint but its config carries no flint \
                     section"
                );
                Ok(())
            }
            // Every precondition of the qwen3 graph is already a `Qwen3Config`
            // validation (head_dim 128, no bias, no sliding window, tied head).
            Arch::Qwen3 => Ok(()),
            Arch::Qwen4Exp => {
                ensure!(
                    cfg.qwen4exp.is_some(),
                    "this file declares architecture qwen4exp but carries no \
                     qwen4exp.hyper_connection.* metadata: the residual carrier, the QSA \
                     indexers and the PLE table are all sized from it, so the graph cannot \
                     be built"
                );
                Ok(())
            }
        }
    }

    /// Assemble the model from an opened checkpoint, as a LANGUAGE MODEL: the
    /// graph every surface that generates from it runs. A GGUF goes through
    /// the trunk loader; a safetensors set through the qwen3 one.
    ///
    /// A set whose loader tolerated zero-filled planes is refused here. Those
    /// planes are tolerated only on an entry that documents them (the Z-Image
    /// text encoder, whose layer 35 MLP is corrupt in the shipped shards), and
    /// such an entry is an ENCODER: its usable hidden states stop below the
    /// corrupt layer, and a forward that ran through it would produce logits
    /// from noise without a single error. [`XwenModel::load_encoder`] is the
    /// entry that accepts it, for `XwenModel::encode` only. Refused here, at
    /// the one place every generating surface passes through, rather than at
    /// each of them.
    pub fn load(
        source: crate::checkpoint::CheckpointSource,
        runner: ExpertRunner,
        max_ctx: usize,
    ) -> Result<Self> {
        Self::load_wide(source, None, runner, max_ctx)
    }

    /// [`XwenModel::load`] under the identity the caller resolved for the
    /// file, which is what grants a checkpoint's wide prefill chunk
    /// ([`crate::config::Identity::wide_prefill_chunk`]) and the admission
    /// that goes with it. `load` is this with no identity: the architecture's
    /// widths.
    pub fn load_identified(
        source: crate::checkpoint::CheckpointSource,
        identity: crate::config::Identity,
        runner: ExpertRunner,
        max_ctx: usize,
    ) -> Result<Self> {
        Self::load_wide(source, identity.wide_prefill_chunk(), runner, max_ctx)
    }

    fn load_wide(
        source: crate::checkpoint::CheckpointSource,
        wide: Option<crate::hub::WidePrefillChunk>,
        runner: ExpertRunner,
        max_ctx: usize,
    ) -> Result<Self> {
        match source {
            crate::checkpoint::CheckpointSource::Gguf(gguf) => {
                Self::load_gguf(gguf, runner, max_ctx, None, wide)
            }
            crate::checkpoint::CheckpointSource::SafeTensors(set, device) => {
                set.config()
                    .ensure_tied_head()
                    .with_context(|| format!("in {}", set.dir().display()))?;
                let zero_runs = set.zero_runs();
                ensure!(
                    zero_runs.is_empty(),
                    "{} is an encoder, not a language model: {} of its planes ship zero-filled \
                     ({}), so its hidden states are usable only below that layer and it can \
                     run under `xwen encode-text` alone, never generate, chat, serve or batch",
                    set.dir().display(),
                    zero_runs.len(),
                    zero_runs
                        .iter()
                        .map(|(name, run)| format!("{name}: {} zeros at {}", run.len, run.start))
                        .collect::<Vec<_>>()
                        .join(", ")
                );
                Self::load_qwen3(&set, &device, max_ctx)
            }
        }
    }

    /// Assemble a safetensors checkpoint for [`XwenModel::encode`]: the same
    /// graph as [`XwenModel::load`] builds, minus the refusal of zero-filled
    /// planes, because an encoder never runs the layers above the hidden
    /// state it reads (the CLI refuses a `--layer` that would), and minus the
    /// refusal of an untied head, because an encoder never projects to logits:
    /// the model this returns holds the embedding where a head would be, and
    /// only [`XwenModel::load`]'s check keeps that away from generation. A GGUF cannot
    /// be an encoder here — the hidden-state accessor is a qwen3 stack
    /// feature — and says so.
    pub fn load_encoder(
        source: crate::checkpoint::CheckpointSource,
        max_ctx: usize,
    ) -> Result<Self> {
        match source {
            crate::checkpoint::CheckpointSource::SafeTensors(set, device) => {
                Self::load_qwen3(&set, &device, max_ctx)
            }
            crate::checkpoint::CheckpointSource::Gguf(gguf) => bail!(
                "{} is a GGUF checkpoint; the hidden-state encoder runs the Qwen3 dense \
                 safetensors checkpoints only (--model zimage-turbo-encoder, \
                 qwen-image-2.1-encoder, qwen3-4b or qwen3-4b-instruct-2507)",
                gguf.checkpoint_path().display()
            ),
        }
    }

    /// The qwen3 load: read every plane onto `device` through the loader,
    /// build the stack and hand it to `assemble_qwen3`. `device` is the
    /// caller's, never a fresh one — the surfaces that drive this model build
    /// their own tensors on theirs, and candle treats two `new_metal(0)`
    /// devices as different devices.
    fn load_qwen3(set: &crate::qwen3::Qwen3Set, device: &Device, max_ctx: usize) -> Result<Self> {
        let _drain = crate::memory::DeviceDrain(device.clone());
        let qcfg = set.config().clone();
        let cfg = XwenConfig::from_qwen3(&qcfg, None);
        Self::check_arch(&cfg)?;
        let max_ctx =
            clamp_context_length(max_ctx, cfg.usable_context(), cfg.context_cap_reason())?;
        ensure!(
            matches!(device, Device::Metal(_)),
            "the qwen3 stack runs on Metal only: its projections (matmul_bf16), attention \
             (flash_attn) and activation (silu_mul) are vendored Metal kernels"
        );
        let attn = crate::qwen3::AttnImpl::from_env()?;
        // An infinity or a NaN in a weight is not a precision question: on the
        // gemv it reaches the output as itself, on the tensor gemm as inf, and
        // neither kernel reports it. The subnormal tail is different in kind —
        // it flushes on one path and survives on the other, a documented
        // asymmetry the loader logs as a count — so it stays a warning.
        let nonfinite = set.nonfinite_planes();
        ensure!(
            nonfinite.is_empty(),
            "{} carries non-finite BF16 weights and cannot run: {}",
            set.dir().display(),
            nonfinite
                .iter()
                .map(|(name, count)| format!("{name} ({count} inf/NaN)"))
                .collect::<Vec<_>>()
                .join(", ")
        );

        let load_start = std::time::Instant::now();
        if crate::memory::is_managed() {
            let weight_bytes = set
                .shard_paths()
                .into_iter()
                .try_fold(0u64, |total, path| {
                    anyhow::Ok(total.saturating_add(std::fs::metadata(path)?.len()))
                })?;
            crate::memory::admit(
                "qwen3 load",
                language_peak_bytes(
                    weight_bytes,
                    0,
                    &cfg,
                    None,
                    max_ctx.min(KV_INITIAL_CTX),
                    max_ctx,
                ),
            )?;
        }
        let crate::qwen3::Qwen3Weights {
            embed_tokens,
            layers,
            norm,
            lm_head,
        } = set.load_all(device)?;
        // The loader never materializes a separate head: a tied one is proven
        // byte-equal to the embedding and struck off without a read, and an
        // untied one is set aside at open, its set being loadable as an encoder
        // alone. So an explicit head here is a loader contract change this
        // stack has not been taught, not a tensor to quietly prefer.
        ensure!(
            lm_head.is_none(),
            "the qwen3 loader handed over a separate lm_head plane; this stack ties the head \
             to the embedding and has no arm for an untied one"
        );
        crate::host_log::host_line(format!(
            "xwen: qwen3 weights on the device in {:.1}s ({} layers, attention {}{})",
            load_start.elapsed().as_secs_f64(),
            layers.len(),
            attn.label(),
            if attn == crate::qwen3::AttnImpl::Fused {
                ""
            } else {
                ", the bisect arm"
            },
        ));

        // One rope table over the full head, at the runtime context budget. A
        // multimodal text tower's three-axis split (`qcfg.rope.mrope`) needs no
        // other table while every token is text: its three ids are equal, and
        // `rope::mrope_interleaved_tables` yields these rows bit for bit.
        let rope = Arc::new(Rope::new(cfg.rope(), max_ctx, device)?);
        let parts = crate::qwen3::Qwen3Parts::new(qcfg, layers, rope, attn)?;
        Self::assemble_qwen3(
            parts,
            embed_tokens,
            norm,
            set.checkpoint_id(),
            max_ctx,
            device.clone(),
        )
    }

    /// Put a qwen3 stack, its embedding `[vocab, hidden]` BF16 and its final
    /// norm weight `[hidden]` F32 together into a model, with one empty
    /// `LayerCache::Full` per layer. The lm head is the embedding (tied):
    /// the same handle, no second copy. Shared by the real load and by the
    /// stack's own tests, which assemble a tiny model over random weights.
    pub(crate) fn assemble_qwen3(
        parts: crate::qwen3::Qwen3Parts,
        embed: Tensor,
        norm: Tensor,
        checkpoint: crate::gguf::CheckpointId,
        max_ctx: usize,
        device: Device,
    ) -> Result<Self> {
        let cfg = XwenConfig::from_qwen3(parts.config(), None);
        ensure!(
            embed.dims() == [cfg.vocab, cfg.hidden] && embed.dtype() == DType::BF16,
            "qwen3 embedding: expected a BF16 [{}, {}] plane, got {:?} {:?}",
            cfg.vocab,
            cfg.hidden,
            embed.dtype(),
            embed.dims()
        );
        ensure!(
            norm.dims() == [cfg.hidden] && norm.dtype() == DType::F32,
            "qwen3 final norm: expected an F32 [{}] vector, got {:?} {:?}",
            cfg.hidden,
            norm.dtype(),
            norm.dims()
        );
        ensure!(max_ctx > 0, "max_ctx must be at least 1");
        let kv_slots = max_ctx.min(KV_INITIAL_CTX);
        let caches = (0..cfg.n_layer)
            .map(|il| LayerCache::new(&cfg, il, kv_slots, &device))
            .collect::<Result<Vec<_>>>()?;
        let weight_bytes =
            parts.weight_bytes() + (embed.elem_count() * embed.dtype().size_in_bytes()) as u64;
        report_footprint(weight_bytes, 0, &cfg, kv_slots, max_ctx);
        let attn_mm = if crate::ops::attn_mm_classic() {
            "classic"
        } else {
            "tensor"
        };
        let cfg_eps = cfg.rms_eps;
        Ok(Self {
            cfg,
            wide_prefill: None,
            device,
            lm_head: LmHead::Bf16(embed.clone()),
            embed,
            layers: Vec::new(),
            caches,
            qwen4exp: None,
            qwen3: Some(parts),
            output_norm: Some(RmsNorm::new(norm, cfg_eps)),
            lm_head_buffer: None,
            lm_head_dtype: candle_core::quantized::GgmlDType::BF16,
            attn_dtype: DType::BF16,
            attn_mm,
            attn_decode: "bf16",
            max_ctx,
            kv_slots,
            tap_enabled: false,
            taps: Vec::new(),
            spec_tap_layers: None,
            spec_taps: Vec::new(),
            keep_post_norm: false,
            post_norm_hidden: None,
            keep_carrier: false,
            carrier: None,
            armed_span: None,
            verify_rowwise: crate::ops::verify_rowwise(),
            profile: crate::ops::stack_profile().then(crate::stack_profile::StackProfiler::new),
            _weights_mmap: Vec::new(),
            checkpoint,
        })
    }

    /// A Flint model built as a deliberately WRONG graph, for the parity gate's
    /// brackets (tests/flint_parity.rs) and nothing else: the bars have to fail
    /// it, or they cannot tell this model from a broken one. A load option
    /// rather than an environment switch, so no surface can build one by
    /// accident.
    #[doc(hidden)]
    pub fn load_flint_wrong_graph(
        source: crate::checkpoint::CheckpointSource,
        runner: ExpertRunner,
        max_ctx: usize,
        wrong: crate::flint::attention::WrongGraph,
    ) -> Result<Self> {
        let crate::checkpoint::CheckpointSource::Gguf(gguf) = source else {
            bail!("a wrong Flint graph is built from the Flint GGUF");
        };
        let model = Self::load_gguf(gguf, runner, max_ctx, Some(wrong), None)?;
        ensure!(
            model.cfg.arch == Arch::Flint,
            "a wrong Flint graph needs a Flint checkpoint"
        );
        Ok(model)
    }

    fn load_gguf(
        gguf: Arc<GgufFile>,
        runner: ExpertRunner,
        max_ctx: usize,
        wrong: Option<crate::flint::attention::WrongGraph>,
        wide: Option<crate::hub::WidePrefillChunk>,
    ) -> Result<Self> {
        let mut cfg = XwenConfig::from_gguf(&gguf.content)?;
        Self::check_arch(&cfg)?;
        if wrong == Some(crate::flint::attention::WrongGraph::Window512) {
            for kind in &mut cfg.layer_kind {
                if let LayerKind::Swa { window } = kind {
                    *window -= 1;
                }
            }
        }
        let cfg = cfg;
        let max_ctx =
            clamp_context_length(max_ctx, cfg.usable_context(), cfg.context_cap_reason())?;
        let device = gguf.device.clone();
        let _drain = crate::memory::DeviceDrain(device.clone());
        if crate::memory::is_managed() {
            let (weights, ple) = gguf_weight_bytes(&gguf);
            crate::memory::admit(
                "language load",
                language_peak_bytes(
                    weights,
                    ple,
                    &cfg,
                    wide,
                    max_ctx.min(KV_INITIAL_CTX),
                    max_ctx,
                ),
            )?;
        }
        let w = Weights::from_gguf(gguf.clone());

        // Attention WEIGHT dtype, read ONCE at load: f16 by default — the GGUF
        // stores the attention weights as F16, so the default keeps them dense
        // f16 and runs each projection through the vendored mixed-dtype kernels
        // (ops::matmul_f16: f16 weights x f32 activations, f32 accumulate and
        // output — the fork's exact mul_mat precision structure, with the
        // stored weights as the only f16 rounding). XWEN_ATTN_F32
        // (presence-based, like the other XWEN_* switches) dequantizes them
        // to dense f32 instead — the fully legacy path, which the strict
        // parity tier gates.
        let attn_dtype = if std::env::var_os("XWEN_ATTN_F32").is_some() {
            DType::F32
        } else {
            DType::F16
        };
        let attn_weights = match attn_dtype {
            DType::F32 => AttnWeights::DequantF32,
            _ => AttnWeights::F16,
        };

        // The attention prefill gemm path, for dump provenance. XWEN_ATTN_F32
        // routes the whole attention block through the legacy dequant-f32 QMatMul,
        // so the f16 library's mm branch never runs ("f32-bypass"). Otherwise the
        // mm branch runs, defaulting to the Metal-4 cooperative-tensor kernel, or
        // the classic simdgroup kernel under XWEN_ATTN_MM_CLASSIC. Resolved
        // once here (single source of truth is the cached `attn_mm_classic` switch
        // the dispatch reads).
        let attn_mm = if attn_dtype == DType::F32 {
            "f32-bypass"
        } else if crate::ops::attn_mm_classic() {
            "classic"
        } else {
            "tensor"
        };

        // One RoPE table, Arc-shared into every attention layer: the DeltaNet
        // layers have no positional encoding at all. Built to the runtime context
        // budget, not n_ctx_train, and only over the rotated dims (n_rot 64 of
        // head_dim 256), so it is small at any context.
        let rope = Arc::new(Rope::new(cfg.rope(), max_ctx, &device)?);

        // Token embeddings: dequantize once. On Metal the f32 table is 1.2GB, so
        // keep it as f16 (halved) and upcast the gathered rows to f32 per forward.
        let embed = w.qtensor("token_embd")?.dequantize(&device)?;
        let embed = if matches!(device, Device::Metal(_)) {
            embed.to_dtype(DType::F16)?
        } else {
            embed.to_dtype(DType::F32)?
        };

        // qwen4exp shares every block with qwen35moe and differs only in what
        // sits BETWEEN them: a 4-stream residual carrier instead of a single
        // one, which is why its file has no `attn_norm`, no
        // `post_attention_norm` and no `output_norm` (D14). So the block
        // construction below is not branched — only the norms are, and the
        // gates/indexers/PLE are loaded alongside afterwards.
        let hc = cfg.arch == Arch::Qwen4Exp;

        // Flint's attention arm, resolved once for every layer of this load.
        let flint_attn = if cfg.arch == Arch::Flint {
            let arm = crate::flint::attention::AttnImpl::from_env()?;
            if arm != crate::flint::attention::AttnImpl::SHIPPED {
                crate::host_log::host_line(format!(
                    "flint: attention arm {arm:?} ({})",
                    crate::flint::attention::ATTN_ENV
                ));
            }
            arm
        } else {
            crate::flint::attention::AttnImpl::SHIPPED
        };

        let kv_slots = max_ctx.min(KV_INITIAL_CTX);
        let mut layers = Vec::with_capacity(cfg.n_layer);
        let mut caches = Vec::with_capacity(cfg.n_layer);
        for il in 0..cfg.n_layer {
            let lw = w.pp(format!("blk.{il}"));
            let mixer = match (cfg.arch, cfg.layer_kind(il)) {
                (Arch::Flint, LayerKind::Full | LayerKind::Swa { .. }) => {
                    Mixer::Flint(crate::flint::FlintAttn::new(
                        &lw,
                        &cfg,
                        il,
                        rope.clone(),
                        attn_weights,
                        flint_attn,
                        wrong,
                    )?)
                }
                (_, LayerKind::Full) => {
                    Mixer::Full(AttnBlock::new(&lw, &cfg, il, rope.clone(), attn_weights)?)
                }
                (_, LayerKind::Linear) => {
                    Mixer::Linear(LinearAttnBlock::new(&lw, &cfg, attn_weights)?)
                }
                (_, LayerKind::Swa { .. }) => {
                    bail!("layer {il}: only Flint has sliding-window layers")
                }
            };
            let ffn = match cfg.arch {
                // `Arch::Qwen3` is unreachable here — this is the GGUF layer
                // loader, and that architecture has no GGUF path — but its FFN
                // is the same dense SwiGLU under different tensor names, so
                // there is no other arm it could take.
                Arch::Dense | Arch::Qwen3 => Ffn::Dense(DenseMlp::new(&lw)?),
                Arch::Moe | Arch::Qwen4Exp => Ffn::Moe(MoeBlock::new(&lw, &cfg, runner)?),
                Arch::Flint => {
                    let lead = cfg.flint.as_ref().map_or(0, |f| f.n_dense_lead);
                    if il < lead {
                        Ffn::Dense(DenseMlp::new(&lw)?)
                    } else {
                        Ffn::Moe(MoeBlock::new(&lw, &cfg, runner)?)
                    }
                }
            };
            // The pre-MLP norm: `post_attention_norm` on the Qwen files,
            // `ffn_norm` on Flint's (llama.cpp's own name for it).
            let ffn_norm_name = if cfg.arch == Arch::Flint {
                "ffn_norm"
            } else {
                "post_attention_norm"
            };
            layers.push(Layer {
                attn_norm: if hc {
                    None
                } else {
                    Some(lw.rms_norm("attn_norm", cfg.rms_eps)?)
                },
                mixer,
                // There is no `ffn_norm` tensor; `post_attention_norm` is the
                // pre-MLP norm.
                ffn_norm: if hc {
                    None
                } else {
                    Some(lw.rms_norm(ffn_norm_name, cfg.rms_eps)?)
                },
                ffn,
            });
            caches.push(LayerCache::new(&cfg, il, kv_slots, &device)?);
        }

        // The hyper-connection gates, the per-attention-layer QSA indexers with
        // their raw-key caches, and the one PLE layer with its conv window and
        // n-gram history. Their presence is what routes `run_stack` to the
        // second graph.
        let qwen4exp = if hc {
            Some(crate::qwen4exp::stack::Qwen4ExpParts::load(
                &w, &gguf, &cfg, &rope, max_ctx, &device,
            )?)
        } else {
            None
        };

        // Attention decode-projection path, for dump provenance. XWEN_ATTN_F32
        // routes the whole block through the dequant-f32 QMatMul ("f32-bypass",
        // like attn_mm). Otherwise a q8_0-attention checkpoint runs the vendored
        // decode gemv ("q8") unless XWEN_ATTN_DEQUANT forces the f16 plane, and
        // an f16-attention checkpoint always decodes through the f16 gemv ("f16").
        let attn_decode = if attn_dtype == DType::F32 {
            "f32-bypass"
        } else if !crate::ops::attn_dequant()
            && layers.iter().any(|l| match &l.mixer {
                Mixer::Full(attn) => attn.uses_q8_decode(),
                Mixer::Flint(attn) => attn.uses_q8_decode(),
                Mixer::Linear(_) => false,
            })
        {
            "q8"
        } else {
            "f16"
        };

        // No `output_norm` on qwen4exp: `Qwen4ExpParts::output_hc` is its final
        // normalization, and reading a tensor that does not exist would fail
        // the load of a perfectly good file.
        let output_norm = if hc {
            None
        } else {
            Some(w.rms_norm("output_norm", cfg.rms_eps)?)
        };
        let (lm_head, lm_head_buffer, lm_head_dtype) = w.qlinear_with_buffer("output")?;

        // Batch-register every mmap weight view in candle's queue-attached
        // residency set (one commit per shard mapping); MmapSource::drop
        // unregisters them, so load→drop cycles are leak-free.
        for src in gguf.mmap_sources() {
            src.register_views();
        }
        warn_if_over_budget(&gguf, &cfg, kv_slots, max_ctx);

        Ok(Self {
            cfg,
            wide_prefill: wide,
            device,
            embed,
            layers,
            caches,
            qwen4exp,
            qwen3: None,
            output_norm,
            lm_head: LmHead::Quant(lm_head),
            lm_head_buffer,
            lm_head_dtype,
            attn_dtype,
            attn_mm,
            attn_decode,
            max_ctx,
            kv_slots,
            tap_enabled: false,
            taps: Vec::new(),
            spec_tap_layers: None,
            spec_taps: Vec::new(),
            keep_post_norm: false,
            post_norm_hidden: None,
            keep_carrier: false,
            carrier: None,
            armed_span: None,
            verify_rowwise: crate::ops::verify_rowwise(),
            profile: crate::ops::stack_profile().then(crate::stack_profile::StackProfiler::new),
            _weights_mmap: gguf.mmap_sources(),
            checkpoint: gguf.checkpoint_id(),
        })
    }

    pub fn config(&self) -> &XwenConfig {
        &self.cfg
    }

    /// The architecture's fitted prefill chunk (`Arch::prefill_chunk_default`)
    /// unless `XWEN_PREFILL_CHUNK` overrides it. A prefill loop does not read
    /// this: it asks [`XwenModel::oneshot_chunks`] or
    /// [`XwenModel::prefill_span_chunks`], which know the checkpoint's wide
    /// chunk and the context tiering. This is the encoder's width and the
    /// number the parity tests pin.
    pub fn prefill_chunk(&self) -> usize {
        crate::ops::prefill_chunk_override().unwrap_or(self.cfg.arch.prefill_chunk_default())
    }

    /// Prompt tokens for the prefill forward that starts at absolute position
    /// `pos`: this load's wide chunk while it applies
    /// ([`crate::hub::Model::wide_prefill_chunk`]), else the architecture's
    /// context tiering (`Arch::prefill_chunk_at`); or the pinned width, which
    /// is used at every position. A caller that re-chunks a span asks again at
    /// each chunk's own start, so a span that crosses the wide bound or a tier
    /// boundary narrows inside itself.
    pub fn prefill_chunk_at(&self, pos: usize) -> usize {
        crate::ops::prefill_chunk_override()
            .unwrap_or_else(|| self.cfg.arch.wide_chunk_at(self.wide_prefill, pos))
    }

    /// A whole prompt split into the chunks a one-shot prefill from position 0
    /// feeds: the checkpoint's wide chunk while it applies
    /// ([`crate::hub::Model::wide_prefill_chunk`]), then the architecture's
    /// fitted width at every position. The one-shot paths do not tier with the
    /// context, which is what separates this from
    /// [`XwenModel::prefill_span_chunks`]. A pinned width is used throughout.
    pub fn oneshot_chunks<'a>(&self, tokens: &'a [u32]) -> Vec<&'a [u32]> {
        let widths = self.cfg.arch.oneshot_chunk_widths(
            self.wide_prefill,
            crate::ops::prefill_chunk_override(),
            tokens.len(),
        );
        let mut rest = tokens;
        let mut chunks = Vec::with_capacity(widths.len());
        for width in widths {
            let (chunk, tail) = rest.split_at(width);
            chunks.push(chunk);
            rest = tail;
        }
        chunks
    }

    /// The chunk widths a prefill span of `len` tokens starting at `start` is
    /// fed in ([`crate::config::prefill_span_chunks`] over this model's own
    /// width), so a caller that splits a span itself hands over chunks this
    /// would not re-split.
    pub fn prefill_span_chunks(&self, start: usize, len: usize) -> Vec<usize> {
        self.cfg.arch.span_chunk_widths(
            self.wide_prefill,
            crate::ops::prefill_chunk_override(),
            start,
            len,
        )
    }

    /// Admit what a DRAFTED one-shot prefill of `len` tokens takes: the whole
    /// transient of its widest forward ([`drafted_oneshot_ask`]), on top of
    /// what the host holds now. `head_layers` is how many attention layers a
    /// chain head syncs beside each chunk, zero for a drafter that has none,
    /// and `head_ctx` the positions that head holds, past which it syncs
    /// nothing.
    ///
    /// The load prices the tiered walk a server feeds
    /// ([`peak_prefill_transient_bytes`]) and reserves nothing: admission is a
    /// reading of the host at one moment, and the pool allocates scratch only
    /// when a forward runs, so none of it is in use when this is asked. The
    /// one-shot walk does not tier, so the ask is its own peak and not a
    /// difference against the load's. Call it where the prompt's length is
    /// known and before any chunk goes in, a warm-up's included.
    pub fn admit_oneshot_prefill(
        &self,
        len: usize,
        head_layers: usize,
        head_ctx: usize,
    ) -> Result<()> {
        if !crate::memory::is_managed() || !self.cfg.arch.tapers_prefill_chunk() {
            return Ok(());
        }
        let attn_layers = (0..self.cfg.n_layer)
            .filter(|il| self.cfg.is_full_attn(*il))
            .count();
        let need = drafted_oneshot_ask(
            self.cfg.arch,
            self.wide_prefill,
            crate::ops::prefill_chunk_override(),
            len,
            attn_layers,
            head_layers,
            head_ctx,
        );
        if need > 0 {
            crate::memory::admit_additional("one-shot prefill", need)?;
        }
        Ok(())
    }

    /// Whether a caller feeding a span chunk by chunk should drain the device
    /// after a chunk that starts at `pos` instead of letting the next one
    /// pipeline behind it.
    ///
    /// Pooled buffers count against the GPU working set until a wait prunes
    /// them, so two pipelined forwards hold two chunks' transients at once. That
    /// is worth bounding exactly where one chunk's transients are already a
    /// large share of what is free, which is the same architecture and the same
    /// crossover the chunk taper keys on ([`crate::config::Arch::prefill_chunk_at`]);
    /// everywhere else the pipelining is free and is kept.
    pub fn prefill_drains_between_chunks(&self, pos: usize) -> bool {
        self.cfg.arch.tapers_prefill_chunk() && pos >= crate::ops::QSA_SPARSE_MIN_KV_DEFAULT
    }

    /// Identity of the checkpoint this model was loaded from — what a persisted
    /// cache image is stamped with and validated against.
    pub fn checkpoint_id(&self) -> crate::gguf::CheckpointId {
        self.checkpoint
    }

    pub fn max_ctx(&self) -> usize {
        self.max_ctx
    }

    /// The attention WEIGHT dtype `load` resolved: `F16` (dense f16 weight
    /// planes — GGUF-stored f16 or dequantized from q8_0 storage — through
    /// the vendored mixed-dtype kernels; the shipped default)
    /// or `F32` (dequantized dense f32, the legacy path selected by
    /// `XWEN_ATTN_F32`). Activations are f32 in both modes.
    pub fn attn_dtype(&self) -> DType {
        self.attn_dtype
    }

    /// The attention PREFILL gemm path `load` resolved, for dump provenance:
    /// "tensor" (the shipped Metal-4 cooperative-tensor default), "classic" (the
    /// simdgroup kernel, under the `XWEN_ATTN_MM_CLASSIC` kill-switch), or
    /// "f32-bypass" (`XWEN_ATTN_F32` — the f16 library, and thus its mm
    /// branch, is bypassed entirely).
    pub fn attn_mm(&self) -> &'static str {
        self.attn_mm
    }

    /// The attention DECODE-projection path `load` resolved, for dump provenance:
    /// "f32-bypass" (XWEN_ATTN_F32), "q8" (a q8_0-attention checkpoint's
    /// vendored decode gemv), or "f16" (the dense f16 gemv — the official
    /// checkpoint, or a q8_0 file under XWEN_ATTN_DEQUANT).
    pub fn attn_decode(&self) -> &'static str {
        self.attn_decode
    }

    /// Whether every hyper-connection gate takes the fused decode gate at one
    /// token; `None` on a checkpoint with no hyper-connections.
    pub fn hc_gates_decode_fused(&self) -> Option<bool> {
        self.qwen4exp.as_ref().map(|p| p.hc_gates_decode_fused())
    }

    /// `(fused, total)` over the hyper-connection gates at one token; `None`
    /// on a checkpoint with no hyper-connections.
    pub fn hc_gates_decode_fused_count(&self) -> Option<(usize, usize)> {
        self.qwen4exp
            .as_ref()
            .map(|p| p.hc_gates_decode_fused_count())
    }

    /// How many hyper-connection bottleneck projections are held as BF16
    /// planes; `None` on a checkpoint with no hyper-connections.
    pub fn hc_bf16_planes(&self) -> Option<usize> {
        self.qwen4exp.as_ref().map(|p| p.hc_bf16_planes())
    }

    /// Ask every PLE layer to fault in the n-gram table rows a LATER forward
    /// over `tokens` will gather, given the state each layer is in right now.
    ///
    /// A no-op on every architecture but qwen4exp, and advisory even there: the
    /// hint moves no state and is dropped outright if the prefetch thread is
    /// behind, so a caller can issue it for a token that an EOG or a rejected
    /// speculative block then discards. The gather it is running ahead of is
    /// 16 unrelated 90-byte reads over a 28.8 GB mapping, i.e. page faults
    /// rather than arithmetic (`qwen4exp::ple::PlePrefetcher`). The rows are
    /// chosen from the token history alone and NEVER gated on the PLE gate
    /// value — the gate is a mid-forward quantity, so waiting for it would put
    /// the prefetch behind the gather it exists to run ahead of
    /// (`qwen4exp::ple::PleLayer::prefetch`).
    ///
    /// Callers: the decode loop, the moment a token is sampled and before the
    /// forward that consumes it starts, and the qwen4exp prefill chunk.
    pub fn ple_prefetch(&self, tokens: &[u32]) {
        let Some(parts) = self.qwen4exp.as_ref() else {
            return;
        };
        for layer in &parts.layers {
            if let (Some(ple), Some(state)) = (layer.ple.as_ref(), layer.ple_state.as_ref()) {
                ple.prefetch(state.history(), tokens);
            }
        }
    }

    /// Run the transformer stack (embedding → 48 layers → final norm) and return
    /// the post-final-norm hidden states `[seq, hidden]` for EVERY position,
    /// together with the per-layer taps collected when capture is enabled.
    /// Shared by `forward` (which narrows to the last position for the lm head)
    /// and `forward_all_logits` (which keeps every position). Advances the KV
    /// caches, so callers feeding chunks must pass a monotonically increasing
    /// `pos`.
    fn run_stack(&mut self, tokens: &Tensor, pos: usize) -> Result<StackOutput> {
        // qwen4exp is a second graph over the same blocks (D14): a 4-stream
        // residual carrier, a QSA overlay on the attention layers and a PLE
        // injection, none of which fit as a branch inside the loop below.
        if self.qwen4exp.is_some() {
            return crate::qwen4exp::stack::run_stack_hc(self, tokens, pos);
        }
        // The Qwen3 dense graph: plain pre-norm layers over BF16 planes with
        // no output gate, run over this model's caches by its own module.
        if self.qwen3.is_some() {
            return crate::qwen3::stack::run_stack(self, tokens, pos, None);
        }

        let seq = tokens.elem_count();
        ensure!(
            pos + seq <= self.max_ctx,
            "context overflow: position {pos} + {seq} tokens exceeds max_ctx {} \
             (raise --max-ctx or shorten the prompt)",
            self.max_ctx
        );
        self.grow_kv_capacity(pos + seq)?;

        // Per-stage timing hooks (`XWEN_STACK_PROFILE`). Off — the normal case —
        // each is one `Option` check; on, each brackets its stage with device
        // syncs so the stage totals and the chunk's own wall clock are measured
        // the same way and their difference is meaningful.
        macro_rules! stage {
            ($stage:expr, $e:expr) => {{
                crate::stack_profile::stage_begin(&mut self.profile, &self.device)?;
                let out = $e;
                crate::stack_profile::stage_end(&mut self.profile, &self.device, $stage)?;
                out
            }};
        }
        crate::stack_profile::chunk_begin(&mut self.profile, &self.device, seq)?;

        // Embedding lookup, upcast to the f32 residual stream (shared with the
        // drafter via `embed_ids`).
        let mut x = stage!(Stage::Embed, self.embed_tokens(tokens)?); // [seq, hidden] f32

        // Taps are collected into a local vec (no self-borrow tangle with the
        // per-layer cache mutation) and published by the caller when enabled.
        let mut taps: Vec<(String, Tensor)> = Vec::new();
        // Lightweight spec-decode taps: cloned per configured layer only. Read
        // the config into a local so the per-layer cache mutation below does not
        // tangle with the immutable borrow of `self.spec_tap_layers`.
        let spec_layers = self.spec_tap_layers.clone();
        let mut spec_captured: Vec<(usize, Tensor)> = Vec::new();
        macro_rules! tap {
            ($name:expr, $il:expr, $t:expr) => {
                if self.tap_enabled {
                    taps.push((format!("{}-{}", $name, $il), $t.clone()));
                }
            };
        }

        // Hoist the prefill mask out of the per-layer loop: it is a pure function
        // of (kind, pos, seq_len), every attention layer here is plain causal at
        // the same head count, and the DeltaNet layers take no mask at all — so
        // one build serves the whole stack instead of one per attention layer.
        // Only at prefill (seq > 1); decode builds no mask and the layers see
        // None. The vendored flash kernel, which would compute the mask
        // in-kernel and skip this allocation entirely, is compiled at head dim
        // 128 and cannot serve this architecture's 256.
        // Flint's production arm computes visibility in-kernel and takes no
        // mask; its reference arm takes the mask of the layer's cache kind
        // (full or sliding), built at most once per kind per forward below.
        let full_mask = if seq > 1 {
            let n_head = (0..self.cfg.n_layer)
                .find(|&il| matches!(self.layers[il].mixer, Mixer::Full(_)))
                .map(|il| self.cfg.n_head(il));
            match n_head {
                Some(n) => self.build_prefill_mask(n, seq, pos)?,
                None => None,
            }
        } else {
            None
        };

        let mut flint_masks: Vec<(MaskKind, Option<Tensor>)> = Vec::new();

        for il in 0..self.layers.len() {
            let layer = &self.layers[il];
            let cache = &mut self.caches[il];

            let normed = stage!(
                Stage::AttnNorm,
                norm_of(&layer.attn_norm, "attn_norm")?.forward(&x)?
            );
            tap!("attn_norm", il, normed);

            // x += mixer(attn_norm(x)) — post-o_proj for an attention layer,
            // post-ssm_out for a DeltaNet one. Both advance their layer's cache.
            let attn = match &layer.mixer {
                Mixer::Full(block) => stage!(
                    Stage::MixerFullAttn,
                    block.forward(&normed, cache, pos, full_mask.as_ref(), None)?
                ),
                Mixer::Linear(block) => {
                    stage!(Stage::MixerDelta, block.forward(&normed, cache)?)
                }
                Mixer::Flint(block) if !block.needs_mask() => stage!(
                    Stage::MixerFullAttn,
                    block.forward(&normed, cache, pos, None)?
                ),
                Mixer::Flint(block) => {
                    let kind = cache.mask_kind();
                    let at = match flint_masks.iter().position(|(k, _)| *k == kind) {
                        Some(at) => at,
                        None => {
                            flint_masks.push((
                                kind,
                                crate::kv_cache::attn_mask_for(kind, seq, pos, x.device())?,
                            ));
                            flint_masks.len() - 1
                        }
                    };
                    stage!(
                        Stage::MixerFullAttn,
                        block.forward(&normed, cache, pos, flint_masks[at].1.as_ref())?
                    )
                }
            };
            tap!("attn_o_proj", il, attn);
            let ffn_inp = stage!(Stage::ResidualAttn, (&x + &attn)?);
            tap!("ffn_inp", il, ffn_inp);

            let ffn_normed = stage!(
                Stage::FfnNorm,
                norm_of(&layer.ffn_norm, "post_attention_norm")?.forward(&ffn_inp)?
            );
            tap!("ffn_norm", il, ffn_normed);

            // x += ffn(ffn_norm(x)).
            let ffn_out = match &layer.ffn {
                Ffn::Dense(mlp) => stage!(Stage::Ffn, mlp.forward(&ffn_normed)?),
                Ffn::Moe(moe) => stage!(Stage::Ffn, moe.forward(&ffn_normed)?),
            };
            tap!("ffn_out", il, ffn_out);

            x = stage!(Stage::ResidualFfn, (&ffn_inp + &ffn_out)?);
            tap!("l_out", il, x);

            // Spec-decode capture: the same post-FFN-residual `l_out` value, held
            // as a cheap Arc clone (f32 already — the residual stream never leaves
            // f32 on the fused path). Ordered into configured order by the caller.
            if let Some(layers) = &spec_layers {
                if layers.contains(&il) {
                    spec_captured.push((il, x.clone()));
                }
            }
        }

        // Pre-final-norm residual stream (DFlash drafter's last capture point).
        if self.tap_enabled {
            taps.push(("h_nextn".to_string(), x.clone()));
        }

        let normed = stage!(
            Stage::FinalNorm,
            norm_of(&self.output_norm, "output_norm")?.forward(&x)?
        ); // [seq, hidden]
        // The MTP draft head consumes the POST-final-norm hidden, per position —
        // deliberately not the pre-norm residual the DFlash taps above capture.
        // A handle clone when armed, an `Option` check when not; the tensor is
        // returned unchanged either way, so no forward computes anything
        // differently for being observed.
        if self.keep_post_norm {
            self.post_norm_hidden = Some(normed.clone());
        }
        Ok((normed, taps, spec_captured))
    }

    /// Build the hoisted prefill mask.
    ///
    /// The device build is the shipped path and the host fill is the control arm
    /// behind `XWEN_HOST_MASK` (`ops::host_mask`), which a non-Metal device also
    /// takes — candle's other backends run the same tensor ops, but the point of
    /// the device build is that the compare lands on the GPU, and off Metal the
    /// host loop is the honest thing to do. Both produce the same tensors.
    ///
    /// Under the profiler the host arm still splits the CPU fill from the upload
    /// so the two get separate stages. The device build has no host half, so it
    /// is charged whole to `MaskUploadAndBroadcast` and `MaskFillHost` reads
    /// zero — which is the shape of the change, and keeps the `mask_upload`
    /// bucket name that earlier records quote.
    pub(crate) fn build_prefill_mask(
        &mut self,
        n_head: usize,
        seq: usize,
        pos: usize,
    ) -> Result<Option<PrefillMask>> {
        let host_build = crate::ops::host_mask() || !matches!(self.device, Device::Metal(_));
        if !host_build {
            if self.profile.is_none() {
                return PrefillMask::causal_on_device(n_head, seq, pos, &self.device);
            }
            crate::stack_profile::stage_begin(&mut self.profile, &self.device)?;
            let mask = PrefillMask::causal_on_device(n_head, seq, pos, &self.device)?;
            crate::stack_profile::stage_end(
                &mut self.profile,
                &self.device,
                Stage::MaskUploadAndBroadcast,
            )?;
            return Ok(mask);
        }
        if self.profile.is_none() {
            return PrefillMask::build(MaskKind::Full, n_head, seq, pos, &self.device);
        }
        let started = crate::stack_profile::host_begin(&mut self.profile);
        let host = crate::kv_cache::attn_mask_data(MaskKind::Full, seq, pos);
        crate::stack_profile::host_end(&mut self.profile, Stage::MaskFillHost, started);
        let Some(host) = host else { return Ok(None) };

        crate::stack_profile::stage_begin(&mut self.profile, &self.device)?;
        let mask = PrefillMask::causal_from_host(host, n_head, &self.device)?;
        crate::stack_profile::stage_end(
            &mut self.profile,
            &self.device,
            Stage::MaskUploadAndBroadcast,
        )?;
        Ok(Some(mask))
    }

    /// tokens: [seq] u32 at absolute position pos. Returns last-position
    /// logits [vocab] f32.
    pub fn forward(&mut self, tokens: &Tensor, pos: usize) -> Result<Tensor> {
        let seq = tokens.elem_count();
        #[cfg(test)]
        FORWARD_LOG.with(|log| {
            if let Some(log) = log.borrow_mut().as_mut() {
                log.push((pos, seq));
            }
        });
        let (normed, mut taps, spec_captured) = self.run_stack(tokens, pos)?;
        self.publish_spec_taps(spec_captured);

        // Final norm over the full sequence, then the lm head on the LAST
        // position only — never run the vocab matmul over the whole prefill
        // chunk. `result_norm` matches the fork, which captures it after the
        // last-position gather, so it is last-position-only too.
        crate::stack_profile::stage_begin(&mut self.profile, &self.device)?;
        let last = normed.narrow(0, seq - 1, 1)?.contiguous()?; // [1, hidden]
        // Decode bypass at one query position; a prefill chunk (seq > 1) keeps
        // the QMatMul path, which is the numerics the whole prefill shares.
        let logits = if seq == 1 {
            self.lm_head_row(&last)?
        } else {
            self.lm_head(&last)? // [1, vocab] — shared raw projection
        };
        let logits = logits.flatten_all()?; // [vocab]
        crate::stack_profile::stage_end(&mut self.profile, &self.device, Stage::LmHead)?;
        crate::stack_profile::chunk_end(&mut self.profile, &self.device)?;
        // One `XWEN_GDN_PROFILE` line per forward, holding every DeltaNet
        // layer's sub-steps folded together. Here rather than in the block
        // because the block does not know where a forward ends, and a line per
        // layer would be 36 lines a token.
        crate::gdn_profile::report();
        if self.tap_enabled {
            taps.push(("result_norm".to_string(), last));
            taps.push(("result_output".to_string(), logits.clone()));
            self.taps = taps;
        }

        Ok(logits)
    }

    /// All-position logits `[seq, vocab]` f32 for offline scoring (perplexity
    /// parity). Runs the identical transformer stack as `forward` but keeps the
    /// lm head over EVERY position instead of narrowing to the last, so the
    /// caller can gather a next-token log-probability at every prefill position.
    ///
    /// The lm head runs through the plain QMatMul path (`lm_head.forward`) over
    /// the full `[seq, hidden]` — the same path `forward` uses for a seq > 1
    /// prefill chunk — so this shares the default prefill numerics and never
    /// touches the decode-only vendored mat-vec bypass. Offline tooling only;
    /// `forward`/`generate` are unaffected. Advances the KV caches like
    /// `forward`, so a chunked continuous pass must feed a monotonic `pos`.
    pub fn forward_all_logits(&mut self, tokens: &Tensor, pos: usize) -> Result<Tensor> {
        let seq = tokens.elem_count();
        if seq > 1 && self.armed_span == Some((pos, seq)) {
            crate::ops::count_verify_arm(self.verify_rowwise);
            if self.verify_rowwise {
                return self.forward_span_as_steps(tokens, pos);
            }
        }
        let (normed, _taps, spec_captured) = self.run_stack(tokens, pos)?;
        self.publish_spec_taps(spec_captured);
        // This method publishes NO parity taps: the set `run_stack` produced is
        // incomplete here (`result_norm`/`result_output` are last-position-only and
        // belong to `forward`), so handing it to `take_taps` would misreport. Drop
        // the previous forward's taps rather than leave them readable — otherwise a
        // `take_taps()` after this call silently returns a stale, wrong-position
        // capture instead of nothing. Spec taps ARE published above: those are
        // whole-sequence `l_out` residuals, valid at every position, and the
        // speculative verify path depends on them.
        self.taps.clear();
        crate::stack_profile::stage_begin(&mut self.profile, &self.device)?;
        let logits = self.lm_head(&normed)?; // [seq, vocab] — QMatMul path (seq > 1)
        crate::stack_profile::stage_end(&mut self.profile, &self.device, Stage::LmHead)?;
        crate::stack_profile::chunk_end(&mut self.profile, &self.device)?;
        crate::gdn_profile::report();
        Ok(logits)
    }

    /// Forward every later verify span as one-token decode steps, or as one
    /// batch: the switch `XWEN_VERIFY_ROWWISE` sets at load, for a caller that
    /// needs the exact arm without the environment.
    pub fn set_verify_rowwise(&mut self, on: bool) {
        self.verify_rowwise = on;
    }

    /// Whether verify spans are forwarded as decode steps, the exact arm.
    pub fn verify_rowwise(&self) -> bool {
        self.verify_rowwise
    }

    /// The verify span a `kv_checkpoint` armed, forwarded as `seq` one-token
    /// decode steps: [`Self::forward`] per row, in order, with nothing read
    /// back between them. Returns the rows' logits `[seq, vocab]` and leaves
    /// the spec taps, the post-norm hidden and the carrier holding every row,
    /// as the batched forward does.
    ///
    /// Each row is the arithmetic of a plain decode step from the state the
    /// row before it left, so the logits and the state a rollback keeps are
    /// bit for bit what plain decode over the same tokens produces. That is
    /// what makes a drafted greedy run under `XWEN_VERIFY_ROWWISE` equal to an
    /// undrafted one, and it costs a plain step per row.
    fn forward_span_as_steps(&mut self, tokens: &Tensor, pos: usize) -> Result<Tensor> {
        let seq = tokens.elem_count();
        let tokens = tokens.flatten_all()?;
        let mut logits = Vec::with_capacity(seq);
        let mut spec_taps: Vec<Vec<Tensor>> = Vec::new();
        let mut post_norm = Vec::new();
        let mut carriers = Vec::new();
        for i in 0..seq {
            let token = tokens.narrow(0, i, 1)?.contiguous()?;
            logits.push(self.forward(&token, pos + i)?.unsqueeze(0)?);
            for (layer, tap) in self.take_spec_taps().into_iter().enumerate() {
                if spec_taps.len() <= layer {
                    spec_taps.push(Vec::with_capacity(seq));
                }
                spec_taps[layer].push(tap);
            }
            post_norm.extend(self.take_post_norm_hidden());
            carriers.extend(self.take_carrier());
        }
        self.taps.clear();
        self.spec_taps = spec_taps
            .iter()
            .map(|rows| Tensor::cat(rows, 0))
            .collect::<candle_core::Result<_>>()?;
        self.post_norm_hidden = match post_norm.len() {
            0 => None,
            _ => Some(Tensor::cat(&post_norm, 0)?),
        };
        self.carrier = match carriers.len() {
            0 => None,
            _ => Some(Tensor::cat(&carriers, 0)?),
        };
        Ok(Tensor::cat(&logits, 0)?)
    }

    /// Report the per-stage forward timing collected under `XWEN_STACK_PROFILE`,
    /// tagging every line with `label` (the call site — a generation reports once
    /// after prefill and once at the end). No-op when profiling is off. The
    /// accumulators are cumulative and per-phase, so a later dump repeats the
    /// earlier one's phases unchanged and adds whatever has run since.
    pub fn dump_stack_profile(&self, label: &str) {
        if let Some(p) = &self.profile {
            p.dump(label);
        }
        crate::qwen4exp::indexer::qsa_timer::report(label);
    }

    /// Declare which phase the forwards from here on belong to, for the
    /// `XWEN_STACK_PROFILE` accumulators. No-op when profiling is off. Only the
    /// generation loop knows this: neither the token count nor the entry point
    /// distinguishes a one-token tail of a prompt from a decode step, or a
    /// speculative verify span from a prefill chunk. Unset means prefill, which
    /// is what a pure scoring pass wants.
    pub fn set_phase(&mut self, phase: crate::stack_profile::Phase) {
        if let Some(p) = self.profile.as_mut() {
            p.set_phase(phase);
        }
    }

    /// Drop everything the `XWEN_STACK_PROFILE` accumulators hold. No-op when
    /// profiling is off. A throwaway warm-up pass calls this so the page-in and
    /// pipeline-compile costs it exists to absorb stay out of the report.
    pub fn reset_stack_profile(&mut self) {
        if let Some(p) = self.profile.as_mut() {
            p.reset();
        }
    }

    /// Enable capture of named intermediate tensors (parity bisection).
    pub fn set_tap_capture(&mut self, enabled: bool) {
        self.tap_enabled = enabled;
        if !enabled {
            self.taps.clear();
        }
    }

    pub fn take_taps(&mut self) -> Vec<(String, Tensor)> {
        std::mem::take(&mut self.taps)
    }

    /// Configure the lightweight spec-decode taps: `Some(layers)` captures each
    /// listed layer's `l_out` residual on subsequent forwards (in the given
    /// order); `None` disables capture and drops any pending taps. Unset is the
    /// default and costs a single `Option` check per layer.
    ///
    /// Indices are `l_out` (post-FFN residual) layer indices and must be in
    /// range — note the drafter's `dflash.target_layers` names layer INPUTS,
    /// so use `DflashConfig::spec_tap_layers()` for the `t - 1` translation
    /// rather than wiring `target_layers` through raw.
    pub fn set_spec_taps(&mut self, layers: Option<Vec<usize>>) {
        if let Some(layers) = &layers {
            for &il in layers {
                assert!(
                    il < self.layer_count(),
                    "spec tap layer {il} out of range (model has {} layers); \
                     dflash target_layers must be translated via DflashConfig::spec_tap_layers()",
                    self.layer_count()
                );
            }
        }
        self.spec_tap_layers = layers;
        // Unconditional: a Some -> Some reconfigure must not leave the old
        // config's tensors readable until the next forward.
        self.spec_taps.clear();
    }

    /// Drain the most recent forward's spec taps, one `f32 [seq, hidden]` tensor
    /// per configured layer, in the order `set_spec_taps` was given. Empty if no
    /// forward has run since taps were configured (or if taps are unset).
    pub fn take_spec_taps(&mut self) -> Vec<Tensor> {
        std::mem::take(&mut self.spec_taps)
    }

    /// Retain the post-final-norm hidden on every forward, for the MTP draft
    /// head. Its `h` input is the tensor AFTER `output_norm` — the one the trunk
    /// otherwise feeds straight to its lm_head — which is a different tensor from
    /// the pre-norm residual [`XwenModel::set_spec_taps`] captures, and using the
    /// wrong one drafts plausible noise rather than failing.
    pub fn set_keep_post_norm(&mut self, on: bool) {
        self.keep_post_norm = on;
        // Unconditional, like the spec-tap reconfigure: turning capture off must
        // not leave the last forward's tensor readable.
        self.post_norm_hidden = None;
    }

    /// Drain the most recent forward's post-final-norm hidden `[seq, hidden]`
    /// f32, or `None` if capture is off or no forward has run since it was armed.
    pub fn take_post_norm_hidden(&mut self) -> Option<Tensor> {
        self.post_norm_hidden.take()
    }

    /// Retain the hyper-connection carrier on every forward, for the `qwen4exp`
    /// MTP draft head. Its `h` input is the carrier BEFORE the tail mixer, all
    /// `hc_count` streams of it, which is neither the tail mixer's output
    /// ([`XwenModel::set_keep_post_norm`]) nor any layer tap.
    pub fn set_keep_carrier(&mut self, on: bool) {
        self.keep_carrier = on;
        self.carrier = None;
    }

    /// Drain the most recent forward's carrier `[seq, hc_count * hidden]` f32,
    /// or `None` if capture is off, no forward has run since it was armed, or
    /// the architecture has no carrier.
    pub fn take_carrier(&mut self) -> Option<Tensor> {
        self.carrier.take()
    }

    /// Reorder a forward's loop-captured spec taps into the configured order and
    /// stash them for `take_spec_taps`. No-op when taps are unset.
    fn publish_spec_taps(&mut self, captured: Vec<(usize, Tensor)>) {
        let ordered = match &self.spec_tap_layers {
            Some(cfg) => order_spec_taps(cfg, captured),
            None => return,
        };
        self.spec_taps = ordered;
    }

    /// Gather token embeddings for `ids`, upcast to the f32 residual stream —
    /// `[ids.len(), hidden]`. The drafter shares the target's embeddings through
    /// this; identical to the lookup `run_stack` runs at the top of a forward.
    pub fn embed_ids(&self, ids: &[u32]) -> Result<Tensor> {
        let tokens = Tensor::new(ids, &self.device)?;
        self.embed_tokens(&tokens)
    }

    /// [`XwenModel::embed_ids`] for ids that are already a device tensor `[n]`.
    ///
    /// What this buys over the slice form is that the ids never have to be
    /// known on the host. A draft chain picks each step's token with a device
    /// argmax and immediately needs that token's embedding row for the next
    /// step; going through `embed_ids` would mean reading the id back, and a
    /// per-step readback is a per-step device sync — the cost the whole chain
    /// is shaped to avoid.
    pub fn embed_rows(&self, ids: &Tensor) -> Result<Tensor> {
        self.embed_tokens(ids)
    }

    /// The embedding lookup `run_stack` uses: gather rows and upcast to f32.
    pub(crate) fn embed_tokens(&self, tokens: &Tensor) -> Result<Tensor> {
        let tokens = tokens.to_dtype(DType::U32)?;
        Ok(self.embed.index_select(&tokens, 0)?.to_dtype(DType::F32)?)
    }

    /// The RAW output projection: `[seq, hidden] -> [seq, vocab]`, no final norm
    /// (the caller applies `output_norm` itself). This is the QMatMul/dequant
    /// path `forward` uses for a prefill chunk and `forward_all_logits` uses for
    /// every position; the drafter shares the target's lm_head through it. The
    /// decode-only vendored mat-vec bypass stays inline in `forward` (a perf
    /// path, numerically equivalent).
    pub fn lm_head(&self, h: &Tensor) -> Result<Tensor> {
        // Offset/non-contiguous views are materialized inside QLinear::forward
        // (the Metal quantized matmul silently drops the input start_offset);
        // the bf16 kernel binds the view's own offset and needs no such care.
        self.lm_head.forward(h)
    }

    /// The output projection at ONE query position: `[1, hidden] -> [1, vocab]`,
    /// no final norm.
    ///
    /// This is the vendored ggml-geometry plain mat-vec over the shared lm_head
    /// buffer — candle's baked quantized mat-vec kernels run ~15x under
    /// bandwidth here, measured on the retired q6_K lm_head — falling back to
    /// [`XwenModel::lm_head`] off Metal, on an unsupported dtype, or under
    /// `XWEN_MV_CLASSIC`. Numerically equivalent to that fallback, so which one
    /// runs is a perf question and not an output one.
    ///
    /// Decode reads it through `forward`; the MTP draft chain reads it directly,
    /// because a chain step is exactly one query position and going through the
    /// quantized matmul instead would spend the chain's whole budget on the
    /// vocab projection.
    pub fn lm_head_row(&self, h: &Tensor) -> Result<Tensor> {
        match (&self.lm_head, &self.lm_head_buffer) {
            (LmHead::Quant(q), Some(buf))
                if !crate::ops::mv_classic()
                    && crate::ops::mv_vendored_supported(self.lm_head_dtype) =>
            {
                Ok(crate::ops::mul_mv(
                    buf,
                    self.lm_head_dtype,
                    q.out_dim,
                    q.in_dim,
                    h,
                )?)
            }
            // The BF16 head has no quantized buffer to bypass through; its
            // one-row call is already the bf16 gemv (`LmHead::forward`).
            _ => self.lm_head(h),
        }
    }

    /// The final `output_norm` over `h` `[seq, hidden]` f32 — what the stack
    /// applies after its last layer. Public so a caller holding a pre-norm
    /// residual (an `l_out` tap, an `encode` at `n_layer - 1`) can normalize it
    /// exactly as the model would.
    pub fn final_norm(&self, h: &Tensor) -> Result<Tensor> {
        let norm = norm_of(&self.output_norm, "output_norm")?;
        crate::qwen3::stack::final_rms_norm(h, norm)
    }

    /// The number of layers this model runs, whichever field holds them: the
    /// trunk's `layers`, or the qwen3 stack's own.
    fn layer_count(&self) -> usize {
        self.qwen3
            .as_ref()
            .map(|parts| parts.n_layer())
            .unwrap_or(self.layers.len())
    }

    /// The qwen3 stack this model runs, or `None` on every other architecture.
    /// For dump provenance (which attention arm loaded) and nothing else.
    pub fn qwen3_parts(&self) -> Option<&crate::qwen3::Qwen3Parts> {
        self.qwen3.as_ref()
    }

    /// Hidden states of `ids` at HF `hidden_states` index `n_layers`, as a
    /// conditioning encoder would read them: `[T, hidden]` bf16 and `T`.
    ///
    /// The index is transformers' numbering, `output_hidden_states=True` with
    /// `tie_last_hidden_states`: 0 is the embedding output, `n` is the residual
    /// after `layers[n - 1]` BEFORE the final norm, and `n == n_layer` is the
    /// normed output the lm head reads. Z-Image reads `hidden_states[-2]` of
    /// 37, i.e. 35. Layers at or above `n` are never run, which is what lets
    /// an encoder-only checkpoint with a corrupt last layer serve at 35. Past
    /// `n_layer` is an error.
    ///
    /// Batch 1, one prefill over all of `ids` (chunked at `prefill_chunk` only
    /// above it, positions continuous), the cache reset before AND after, so
    /// the call leaves no state behind and depends on none. Activations stay
    /// f32 end to end; the cast to bf16 is the last thing that happens.
    /// Truncation is the caller's: this encodes exactly the ids it is given.
    /// Only a qwen3-backed model has a hidden-state encoder.
    pub fn encode(&mut self, ids: &[u32], n_layers: usize) -> Result<(Tensor, usize)> {
        self.encode_tap(ids, crate::qwen3::HiddenTap::hf(n_layers))
    }

    /// The hidden state a registry entry's pipeline conditions on: its layer,
    /// and its reading of the last index. Every call site that encodes FOR a
    /// pipeline goes through here, so an entry whose spec says "before the
    /// final norm" cannot be encoded with the norm applied by a caller that
    /// passed the layer alone.
    pub fn encode_spec(
        &mut self,
        ids: &[u32],
        spec: &crate::hub::EncoderSpec,
    ) -> Result<(Tensor, usize)> {
        self.encode_tap(ids, spec.tap())
    }

    /// [`XwenModel::encode`] with the meaning of the last index stated rather
    /// than assumed: a tap whose `final_norm` is false reads the residual after
    /// every layer WITHOUT the final norm, which is what a pipeline that hooks
    /// the norm out of its encoder call conditions on (Qwen-Image 2.1).
    pub fn encode_tap(
        &mut self,
        ids: &[u32],
        tap: crate::qwen3::HiddenTap,
    ) -> Result<(Tensor, usize)> {
        ensure!(
            self.qwen3.is_some(),
            "encode: this model runs the {:?} graph, which has no hidden-state encoder; only \
             the Qwen3 dense safetensors checkpoints do",
            self.cfg.arch
        );
        ensure!(!ids.is_empty(), "encode: no tokens to encode");
        ensure!(
            ids.len() <= self.max_ctx,
            "encode: {} tokens exceed max_ctx {} (raise --max-ctx or truncate the prompt)",
            ids.len(),
            self.max_ctx
        );
        // Validated up front so an out-of-range index fails before the reset.
        crate::qwen3::stack::plan(Some(tap), self.cfg.n_layer)?;
        self.reset_cache()?;
        let hidden = self.encode_chunks(ids, tap);
        // Reset whatever the pass left, on success and on failure alike.
        self.reset_cache()?;
        // This call publishes nothing: the parity taps it would have collected
        // stop short of `result_norm`/`result_output`, and its spec taps are
        // at an unrelated position for any drafter. Clear rather than leave a
        // previous forward's readable.
        self.taps.clear();
        self.spec_taps.clear();
        self.post_norm_hidden = None;
        self.carrier = None;
        let hidden = hidden?.to_dtype(DType::BF16)?;
        Ok((hidden, ids.len()))
    }

    /// The prefill of `encode`, split out so its caller can reset the cache
    /// whether or not it returned.
    fn encode_chunks(&mut self, ids: &[u32], tap: crate::qwen3::HiddenTap) -> Result<Tensor> {
        let chunk = self.prefill_chunk();
        let mut parts = Vec::with_capacity(ids.len().div_ceil(chunk));
        let mut pos = 0;
        for c in ids.chunks(chunk) {
            let tokens = Tensor::new(c, &self.device)?;
            let (hidden, _taps, _spec) =
                crate::qwen3::stack::run_stack(self, &tokens, pos, Some(tap))?;
            parts.push(hidden);
            pos += c.len();
        }
        Ok(match parts.len() {
            1 => parts.remove(0),
            _ => Tensor::cat(&parts, 0)?,
        })
    }

    /// Snapshot the KV caches BEFORE a `span`-token verify forward, so a partial
    /// accept can roll back to the committed prefix. `span` must be >= 1 and fit
    /// the remaining context. See `kv_rollback`.
    /// Takes `&mut self` because a DeltaNet layer cannot be checkpointed by
    /// copying anything: its state is overwritten every step, so the checkpoint
    /// ARMS the layer and the verify forward records the state after each token
    /// as it runs. See `LayerCache::checkpoint`.
    pub fn kv_checkpoint(&mut self, span: usize) -> Result<KvCheckpoint> {
        ensure!(span >= 1, "kv_checkpoint: span must be >= 1");
        let len0 = self.caches.first().map(LayerCache::len).unwrap_or(0);
        ensure!(
            len0 + span <= self.max_ctx,
            "kv_checkpoint: len {len0} + span {span} exceeds max_ctx {}",
            self.max_ctx
        );
        let layers: Vec<LayerCheckpoint> = self
            .caches
            .iter_mut()
            .map(|c| c.checkpoint(span))
            .collect::<Result<_>>()?;
        // The qwen4exp indexer caches and PLE state arm alongside, and are
        // rolled back from `kv_rollback` — they are not carried in
        // `KvCheckpoint` because `kv_cache.rs` stays out of P2 (D15).
        if let Some(parts) = self.qwen4exp.as_mut() {
            parts.checkpoint(len0, span)?;
        }
        self.armed_span = Some((len0, span));
        Ok(KvCheckpoint::new(len0, span, layers))
    }

    /// Roll the KV caches back to `len0 + commit` (0 <= commit <= the
    /// checkpoint's span), where `len0` is the length captured by `kv_checkpoint`.
    /// The restore is bit-exact: every layer holds exactly the bytes it recorded
    /// when the committed tokens were written in THIS run. That is deliberately
    /// weaker than bitwise identity with a differently-partitioned run over the
    /// same tokens: projections switch weight representation across the
    /// `Q8_DECODE_MAX_SEQ` batch boundary (dual storage, see gguf.rs), so a
    /// verify batch of 9+ tokens writes state that differs in low bits from
    /// one-token decode. Cross-partition agreement is numeric (parity-gated),
    /// not bitwise; `XWEN_ATTN_DEQUANT` pins the single f16 representation when
    /// bitwise partition-independence is required.
    pub fn kv_rollback(&mut self, ckpt: &KvCheckpoint, commit: usize) -> Result<()> {
        ensure!(
            commit <= ckpt.span(),
            "kv_rollback: commit {commit} exceeds span {}",
            ckpt.span()
        );
        ensure!(
            ckpt.layers.len() == self.caches.len(),
            "kv_rollback: checkpoint covers {} layers, model has {}",
            ckpt.layers.len(),
            self.caches.len()
        );
        self.armed_span = None;
        for (cache, lc) in self.caches.iter_mut().zip(&ckpt.layers) {
            cache.rollback(lc, ckpt.len0, ckpt.span, commit)?;
        }
        if let Some(parts) = self.qwen4exp.as_mut() {
            parts.rollback(ckpt.len0, ckpt.span, commit)?;
        }
        Ok(())
    }

    /// Tokens currently committed to the KV cache. Every layer is driven in
    /// lockstep, so any layer's length is the model's.
    pub fn cache_len(&self) -> usize {
        self.caches.first().map(LayerCache::len).unwrap_or(0)
    }

    /// Capture the cache state so a later `restore_cache_snapshot` returns to
    /// exactly the `cache_len()` tokens committed right now. Deep-copies the SWA
    /// rings (~72 MiB on the shipped checkpoint, independent of context length);
    /// full-attention layers need no data, their positions keep their slots.
    pub fn take_cache_snapshot(&self) -> Result<CacheSnapshot> {
        let mut layers: Vec<LayerSnapshot> = self
            .caches
            .iter()
            .map(LayerCache::snapshot)
            .collect::<Result<_>>()?;
        // On qwen4exp the PLE injection layer carries a second recurrent state
        // that lives in `Qwen4ExpParts` rather than in a `LayerCache` — the
        // dilated conv window and the n-gram token history, neither of which has
        // an inverse. It rides on that layer's own snapshot entry, so the vector
        // still has one entry per layer and the pairing needs no layer ids. The
        // QSA indexers carry nothing here: their raw keys are position-indexed
        // like a full-attention layer's K/V, so a restore truncates them.
        if let Some(parts) = self.qwen4exp.as_ref() {
            let images = parts.ple_images();
            ensure!(
                images.len() == layers.len(),
                "take_cache_snapshot: the qwen4exp parts cover {} layers, the cache stack has {}",
                images.len(),
                layers.len()
            );
            for (layer, image) in layers.iter_mut().zip(images) {
                if let Some(image) = image {
                    let taken = std::mem::replace(layer, LayerSnapshot::Full);
                    *layer = taken.with_ple(image)?;
                }
            }
        }
        Ok(CacheSnapshot::new(self.cache_len(), layers))
    }

    /// Rewind the cache to `snapshot`. SWA rings are overwritten with the
    /// captured contents; full-attention layers are shortened to the snapshot's
    /// position, which restores them only if their slots below that position
    /// still hold the same keys — i.e. the caller must not have rewritten
    /// positions `[0, pos)` with a different token sequence since. Callers that
    /// diverge inside the snapshot's prefix must reset the cache instead.
    pub fn restore_cache_snapshot(&mut self, snapshot: &CacheSnapshot) -> Result<()> {
        ensure!(
            snapshot.layers().len() == self.caches.len(),
            "restore_cache_snapshot: snapshot covers {} layers, model has {}",
            snapshot.layers().len(),
            self.caches.len()
        );
        ensure!(
            snapshot.pos() <= self.max_ctx,
            "restore_cache_snapshot: pos {} exceeds max_ctx {}",
            snapshot.pos(),
            self.max_ctx
        );
        // Asked of every half before ANY of them is written, and that has to
        // include the trunk layers themselves. `LayerCache::restore` re-checks
        // each layer inline, which refuses the bad layer but not the ones before
        // it: a kind mismatch at layer five leaves four already overwritten and
        // the rest holding the previous conversation, at lengths that still
        // agree. Nothing downstream can see that, so the preflight is a separate
        // immutable pass over the same rule rather than a comment claiming the
        // inline checks add up to one.
        self.check_ple_images(&snapshot.ple_shapes(), snapshot.pos())?;
        for (cache, layer) in self.caches.iter().zip(snapshot.layers()) {
            cache.check_restorable(layer, snapshot.pos())?;
        }
        if let Some(parts) = self.qwen4exp.as_ref() {
            parts.check_restore_at(snapshot.pos())?;
        }
        for (cache, layer) in self.caches.iter_mut().zip(snapshot.layers()) {
            cache.restore(layer, snapshot.pos())?;
        }
        if let Some(parts) = self.qwen4exp.as_mut() {
            parts.restore(&snapshot.ple_images(), snapshot.pos())?;
        }
        // A checkpoint taken before this restore describes a cache that is gone.
        self.armed_span = None;
        Ok(())
    }

    /// Copy the full-attention layers' committed rows `[0, cache_len())` to host
    /// RAM. Together with a `take_cache_snapshot().to_host()` this is the whole
    /// cache state of the current conversation, so the GPU stack can be handed to
    /// a different one and this conversation resumed later without re-prefilling.
    ///
    /// Cost is 48 KiB per token on the shipped checkpoint (see
    /// `HostFullKv::byte_len`) plus the device-to-host copy; unlike a snapshot it
    /// scales with context length.
    pub fn export_full_kv(&self) -> Result<HostFullKv> {
        let qsa = self
            .qwen4exp
            .as_ref()
            .map(|parts| parts.indexer_caches())
            .unwrap_or_default();
        crate::kv_cache::export_full_kv_from(&self.caches, &qsa)
    }

    /// Whether this model could take `image` and `rings` at `pos`, decided without
    /// changing anything.
    ///
    /// Every rule the two imports below apply, asked in advance. A caller that has to
    /// give the cache to somebody else before it can attempt an import — the server
    /// pages the resident conversation out first — would otherwise learn that the state
    /// does not fit only once the conversation it displaced is gone, and a restore that
    /// fails at layer five has already overwritten four. The checks come from the import
    /// paths themselves rather than a second copy of the geometry.
    pub fn check_importable(
        &self,
        image: &HostFullKv,
        rings: &HostSnapshot,
        pos: usize,
    ) -> Result<()> {
        ensure!(
            pos <= self.max_ctx,
            "check_importable: pos {pos} exceeds max_ctx {}",
            self.max_ctx
        );
        let qsa = self
            .qwen4exp
            .as_ref()
            .map(|parts| parts.indexer_caches())
            .unwrap_or_default();
        crate::kv_cache::check_full_kv_importable(&self.caches, &qsa, image, pos)?;
        rings.check_restorable(&self.caches, pos)?;
        self.check_ple_images(&rings.ple_shapes(), pos)?;
        Ok(())
    }

    /// Upload `image`'s rows `[0, pos)` into every full-attention layer and set
    /// their length to `pos`. `pos` may be shorter than the image (resuming a
    /// conversation at an earlier turn boundary keeps the longer image intact).
    ///
    /// The SWA rings are NOT touched — they cannot be reconstructed from a row
    /// image, so the caller restores them from the `HostSnapshot` taken at the
    /// same `pos`, and until it does the cache stack is inconsistent.
    ///
    /// This is the write side of the invariant `restore_cache_snapshot` documents:
    /// full-attention layers hold each position in its own slot, so a cache is
    /// only correct at length `pos` if slots `[0, pos)` hold that conversation's
    /// keys. Importing establishes exactly that, which is why a snapshot restore
    /// is sound after another conversation has run over those slots.
    pub fn import_full_kv(&mut self, image: &HostFullKv, pos: usize) -> Result<()> {
        // Only the positions actually being imported have to fit: an image longer
        // than this model's context is still a valid source for a shorter resume
        // (an on-disk record written by a larger-context server, say).
        ensure!(
            pos <= self.max_ctx,
            "import_full_kv: pos {pos} exceeds max_ctx {}",
            self.max_ctx
        );
        // A paged-in conversation can be longer than anything this instance has
        // run yet, so the import grows the buffers exactly as a prefill would.
        self.grow_kv_capacity(pos)?;
        // The QSA indexer planes travel with the K/V rows and are imported with
        // them: their rows are position-indexed, so they are the half of the
        // qwen4exp state that grows with the conversation and cannot be carried
        // by a fixed-size snapshot.
        let mut qsa = self
            .qwen4exp
            .as_mut()
            .map(|parts| parts.indexer_caches_mut())
            .unwrap_or_default();
        crate::kv_cache::import_full_kv_into(&mut self.caches, &mut qsa, image, pos)?;
        // A checkpoint taken before this import describes a cache that is gone:
        // the armed span, every recurrent layer's trail and the qwen4exp parts'
        // pending checkpoint go together.
        self.armed_span = None;
        for cache in &mut self.caches {
            cache.abandon_checkpoint();
        }
        if let Some(parts) = self.qwen4exp.as_mut() {
            parts.abandon_checkpoint();
        }
        Ok(())
    }

    /// Whether any part of a verify checkpoint is still live: the armed
    /// span, a recurrent layer's trail, or the qwen4exp parts' own.
    #[cfg(test)]
    pub(crate) fn checkpoint_is_live(&self) -> bool {
        self.armed_span.is_some()
            || self.caches.iter().any(LayerCache::linear_trail_armed)
            || self
                .qwen4exp
                .as_ref()
                .is_some_and(|parts| parts.checkpoint_is_live())
    }

    /// Whether the PLE images a snapshot carries — one entry per layer, `None`
    /// where a layer carries none — describe states this model could hold.
    ///
    /// The `None` arm is the one worth spelling out: a model with no PLE layers
    /// at all must REFUSE an image that carries one rather than quietly ignore
    /// it. A dropped PLE window is not a missing optimization, it is a
    /// conversation resuming mid-n-gram against a window of somebody else's
    /// activations — which runs, answers, and attends to the wrong tokens. The
    /// checkpoint binding makes this unreachable through the disk tier, and no
    /// in-process path can cross two architectures either; it is checked anyway
    /// because the cost of being wrong here is silent.
    fn check_ple_images(
        &self,
        shapes: &[Option<crate::qwen4exp::ple::PleShape>],
        pos: usize,
    ) -> Result<()> {
        match self.qwen4exp.as_ref() {
            Some(parts) => parts.check_ple_restorable(shapes, pos),
            None => {
                ensure!(
                    shapes.iter().all(Option::is_none),
                    "cache image: the snapshot carries a PLE state, this model has no PLE layer"
                );
                Ok(())
            }
        }
    }

    pub fn reset_cache(&mut self) -> Result<()> {
        for cache in &mut self.caches {
            cache.reset()?;
        }
        if let Some(parts) = self.qwen4exp.as_mut() {
            parts.reset();
        }
        // A checkpoint taken before this reset describes a cache that is gone.
        self.armed_span = None;
        Ok(())
    }

    /// The span a `kv_checkpoint` armed and no rollback has consumed.
    #[cfg(test)]
    pub(crate) fn armed_span(&self) -> Option<(usize, usize)> {
        self.armed_span
    }

    /// Grow every full-attention layer to hold at least `needed` positions,
    /// `max_ctx` staying the hard ceiling (the callers' own overflow checks run
    /// first, so hitting the ceiling here is a bug, not a user error). Growth is
    /// lockstep across layers and monotonic for the model's lifetime — nothing
    /// shrinks a cache but dropping the model — and each step is logged because
    /// it is a real memory event the operator sized the machine around.
    ///
    /// An allocation failure partway (a device OOM growing toward a large
    /// ceiling) leaves some layers grown and others not, and that state is
    /// SAFE: `kv_slots` is only advanced after every layer succeeded, each
    /// layer's own `ensure_full_capacity` re-checks its real allocation and is
    /// idempotent, so a retried forward re-runs the growth and converges —
    /// already-grown layers no-op, the failed one retries.
    pub(crate) fn grow_kv_capacity(&mut self, needed: usize) -> Result<()> {
        if needed <= self.kv_slots {
            return Ok(());
        }
        if crate::memory::is_managed() {
            let capacity = kv_growth_capacity(self.kv_slots, needed, self.max_ctx);
            // The new planes coexist with the old ones until the copy completes.
            crate::memory::admit_additional(
                "KV growth",
                kv_bytes(&self.cfg, capacity)
                    + flint_scratch_bytes(self.cfg.arch, capacity)
                        .saturating_sub(flint_scratch_bytes(self.cfg.arch, self.kv_slots)),
            )?;
        }
        let mut grown = self.kv_slots;
        for cache in &mut self.caches {
            grown = grown.max(cache.ensure_full_capacity(needed, self.max_ctx)?);
        }
        // Candle's Metal pool frees dropped buffers only at a device sync, so
        // without one every layer's OLD allocation stays resident beside its
        // replacement until whenever the next sync happens to run — ~1.5x the
        // new KV size at the top doubling step. Growth is rare (O(log) per
        // lifetime), so one sync here is cheap and bounds the peak; it also
        // waits for the copy blits above, which it must anyway.
        if let Device::Metal(mdev) = &self.device {
            mdev.wait_until_completed()?;
        }
        self.kv_slots = grown.max(needed);
        crate::host_log::host_line(format!(
            "xwen: KV cache grew to {} of {} positions ({:.1}GB)",
            self.kv_slots,
            self.max_ctx,
            gb(kv_bytes(&self.cfg, self.kv_slots)),
        ));
        Ok(())
    }

    pub fn device(&self) -> &Device {
        &self.device
    }
}

/// The norm a qwen35/qwen35moe layer must have.
///
/// These three tensors exist on every architecture this stack runs and on none
/// that `run_stack_hc` runs, so the `Option` never fails here — it is what lets
/// one `Layer` type carry both graphs' layers. An error rather than an unwrap so
/// a future architecture that reaches the wrong loop says which tensor it was
/// missing instead of panicking mid-forward.
fn norm_of<'a>(norm: &'a Option<RmsNorm>, name: &str) -> Result<&'a RmsNorm> {
    norm.as_ref()
        .with_context(|| format!("this layer carries no {name}: it belongs to the qwen4exp graph"))
}

/// Reorder the forward's loop-captured `(layer, l_out)` spec taps (captured in
/// ascending layer order) into the caller's configured order. A configured layer
/// with no capture is skipped (it never happens — every configured layer runs
/// every forward); a repeated layer yields the same handle again.
fn order_spec_taps(config: &[usize], captured: Vec<(usize, Tensor)>) -> Vec<Tensor> {
    config
        .iter()
        .filter_map(|&il| {
            captured
                .iter()
                .find(|(c, _)| *c == il)
                .map(|(_, t)| t.clone())
        })
        .collect()
}

/// KV bytes at `slots` allocated positions: k and v, f16 (2 bytes),
/// `[n_kv_head, slots, head_dim]` per full-attention layer. A DeltaNet layer
/// has no K/V.
fn kv_bytes(cfg: &XwenConfig, slots: usize) -> u64 {
    let n_full = (0..cfg.n_layer).filter(|&il| cfg.is_full_attn(il)).count() as u64;
    n_full * 2 * cfg.n_kv_head as u64 * slots as u64 * cfg.head_dim as u64 * 2
}

/// Bytes of the sliding layers' K/V rings: f16, `[n_kv_head, window,
/// head_dim]` twice per layer, allocated whole at load whatever the context.
fn swa_ring_bytes(cfg: &XwenConfig) -> u64 {
    (0..cfg.n_layer)
        .map(|il| match cfg.layer_kind(il) {
            LayerKind::Swa { window } => {
                2 * cfg.n_kv_head as u64 * window as u64 * cfg.head_dim as u64 * 2
            }
            LayerKind::Full | LayerKind::Linear => 0,
        })
        .sum()
}

pub(crate) fn kv_growth_capacity(slots: usize, needed: usize, cap: usize) -> usize {
    let mut grown = slots.max(1);
    while grown < needed {
        grown = grown.saturating_mul(2);
    }
    grown.min(cap)
}

fn gb(bytes: u64) -> f64 {
    bytes as f64 / (1024.0 * 1024.0 * 1024.0)
}

/// Sum the resident bytes (weights + KV cache + recurrent state), say what the
/// KV can grow to, and warn if the worst case clears the budget. Only
/// full-attention layers hold context-scaled state, and they allocate lazily
/// (`grow_kv_capacity`), so what is resident at load is the initial allocation;
/// `max_ctx` is the ceiling a long conversation can grow it to.
fn warn_if_over_budget(gguf: &GgufFile, cfg: &XwenConfig, kv_slots: usize, max_ctx: usize) {
    let (weight_bytes, ple_table_bytes) = gguf_weight_bytes(gguf);
    report_footprint(weight_bytes, ple_table_bytes, cfg, kv_slots, max_ctx);
}

fn gguf_weight_bytes(gguf: &GgufFile) -> (u64, u64) {
    let tensor_bytes = |info: &candle_core::quantized::gguf_file::TensorInfo| -> u64 {
        let elems = info.shape.elem_count() as u64;
        let dt = info.ggml_dtype;
        elems / dt.block_size() as u64 * dt.type_size() as u64
    };
    let weight_bytes: u64 = gguf.content.tensor_infos.values().map(tensor_bytes).sum();

    // The PLE n-gram table is the one weight nothing uploads: its rows are
    // hashed and gathered from the host mapping, sixteen per token (D17). At
    // 28.8 GB on the shipped file it would dominate — and misreport — a
    // "resident" figure, so it is reported as what it is.
    let ple_table_bytes = gguf
        .content
        .tensor_infos
        .get("per_layer_token_embd.weight")
        .map(tensor_bytes)
        .unwrap_or(0);
    let weight_bytes = weight_bytes - ple_table_bytes;
    (weight_bytes, ple_table_bytes)
}

/// Admission estimate, not a measured peak. PLE is demand-paged: reserve a
/// working window, then monitor actual pressure as pages are touched. Scratch
/// covers dequantized planes and prefill temporaries beside persistent state.
///
/// The prefill term is the flat 8 GiB that has always covered dequantized
/// planes and short-context prefills, except on the architecture whose
/// transients outgrow it (`Arch::tapers_prefill_chunk`), where it is the widest
/// forward the load can reach: the largest `chunk x cache length` any chunk of a
/// full-window walk takes ([`peak_prefill_transient_bytes`]), and NOT the width
/// at `max_ctx` — the last wide chunk before a tier boundary beats the narrow
/// one at the end. The 8 GiB stays the floor there too.
///
/// Arch-gated because this estimate REFUSES: 96 bytes per element is calibrated
/// on Flash-Next's sparse route, where a forward gathers key and value columns
/// beside the mask planes every architecture pays, and applying it to a
/// checkpoint whose real transient is about a gigabyte would deny admission for
/// memory nothing asks for.
fn language_peak_bytes(
    weights: u64,
    ple: u64,
    cfg: &XwenConfig,
    wide: Option<crate::hub::WidePrefillChunk>,
    slots: usize,
    max_ctx: usize,
) -> u64 {
    const GIB: u64 = 1024 * 1024 * 1024;
    let n_full = (0..cfg.n_layer).filter(|&il| cfg.is_full_attn(il)).count() as u64;
    let n_linear = cfg.n_layer as u64 - n_full;
    let hd = cfg.linear_head_dim as u64;
    let state = n_linear
        * 4
        * ((cfg.conv_kernel as u64).saturating_sub(1) * cfg.conv_dim() as u64
            + cfg.linear_v_heads as u64 * hd * hd)
        + crate::qwen4exp::stack::extra_state_bytes(cfg, max_ctx)
        + swa_ring_bytes(cfg);
    weights
        .saturating_add(ple.min(4 * GIB))
        .saturating_add(kv_bytes(cfg, slots))
        .saturating_add(state)
        .saturating_add(language_scratch_bytes(cfg, wide, slots, max_ctx))
}

/// The scratch term of [`language_peak_bytes`]: what a prefill holds beyond
/// the mapped weights, the KV and the recurrent state.
///
/// The floor is 8 GiB except on a checkpoint with a wide prefill chunk, where
/// it is [`WIDE_CHUNK_SCRATCH_FLOOR`], fitted to that checkpoint's measured
/// peaks: the per-element transient constant is calibrated on Flash-Next's
/// sparse route and reads 6 GiB for a 4096-row forward that measures 14 GB.
fn language_scratch_bytes(
    cfg: &XwenConfig,
    wide: Option<crate::hub::WidePrefillChunk>,
    slots: usize,
    max_ctx: usize,
) -> u64 {
    if cfg.arch.tapers_prefill_chunk() {
        tapering_scratch_bytes(cfg.arch, wide, max_ctx)
    } else {
        flint_scratch_bytes(cfg.arch, slots).max(8 * (1u64 << 30))
    }
}

/// [`language_scratch_bytes`] on an architecture that tapers its chunk: the
/// widest forward of a full-window walk, over the floor.
fn tapering_scratch_bytes(
    arch: crate::config::Arch,
    wide: Option<crate::hub::WidePrefillChunk>,
    max_ctx: usize,
) -> u64 {
    let floor = if wide.is_some() {
        WIDE_CHUNK_SCRATCH_FLOOR
    } else {
        8 * (1u64 << 30)
    };
    peak_prefill_transient_bytes(arch, wide, max_ctx).max(floor)
}

/// The scratch floor of a checkpoint that prefills in a wide chunk, which is
/// Qwen4-35B-A3B alone: 15 GiB (16.1 GB). Fitted to `xwen generate` peak
/// footprints (`/usr/bin/time -l`, which leaves out the mapped weights),
/// 2026-12-11 and 12: 11.7 GB at 596 tokens, 14.1 GB at 3851, 13.5 GB at
/// 15,864 and 14.2 GB at 31,967, the last three with the 4096-row chunk.
/// The figures include the KV and the state, which the estimate adds on top,
/// so the margin is at least 13%. Re-fit it when the chunk or the bound moves;
/// a test holds it above the measured peaks.
const WIDE_CHUNK_SCRATCH_FLOOR: u64 = 15 * 1024 * 1024 * 1024;

/// What a Flint prefill holds beyond its file-backed weights once its cache
/// reaches `n_kv` positions: the dequantized planes, the KV, and the attention's
/// transients. Zero on every other architecture, whose scratch is the flat 8 GiB.
///
/// Linear in the cache: a fixed base for the dequantized planes and the chunk's
/// transients, plus a per-position term that covers the KV planes, old and new
/// coexisting while a growth copies (1.5x the cache at the grown capacity). Fitted
/// to `xwen generate --model flint` peak footprints (`/usr/bin/time -l`, which
/// leaves out the mapped weights) at the default 2048 chunk on the kernel
/// attention, 2026-10-26: 7.26 GB at 544 tokens, 7.93 at 56,028, 10.43 at 98,617
/// and 16.33 at 198,401; then 5% on top. The load prices it at the KV capacity it
/// allocates and every KV growth prices the step to the new capacity
/// (`grow_kv_capacity`), so a prompt too long for the machine is refused where
/// its cache grows rather than failing in a GPU out-of-memory mid-prefill. At
/// the trained 262,144 positions it reads 21.4 GB.
fn flint_scratch_bytes(arch: Arch, n_kv: usize) -> u64 {
    if arch != Arch::Flint {
        return 0;
    }
    let fitted = 7 * (1u64 << 30) + 48 * 1024 * n_kv as u64;
    fitted + fitted / 20
}

/// The largest transient a ONE-SHOT prefill of `len` tokens takes: the same
/// `chunk x cache length` product as [`peak_prefill_transient_bytes`], over the
/// walk the one-shot paths feed, which keeps the architecture's fitted width at
/// every position (`XwenConfig::oneshot_chunk_widths`). Its last forward is
/// its widest. What a drafted run is admitted for is [`drafted_oneshot_ask`],
/// which is this figure when no head syncs beside the trunk; the tests hold
/// the two together.
#[cfg(test)]
fn oneshot_peak_transient_bytes(
    arch: crate::config::Arch,
    wide: Option<crate::hub::WidePrefillChunk>,
    pinned: Option<usize>,
    len: usize,
) -> u64 {
    let mut pos = 0usize;
    let mut peak = 0u64;
    for chunk in arch.oneshot_chunk_widths(wide, pinned, len) {
        pos += chunk;
        peak = peak.max(crate::memory::prefill_transient_bytes(chunk, pos));
    }
    peak
}

/// What a drafted one-shot prefill of `len` tokens is admitted for: the
/// most any one chunk of the walk takes, the trunk's forward
/// ([`oneshot_peak_transient_bytes`] is its peak) plus a chain head's sync of
/// the rows of that chunk the head holds.
///
/// The head's forward is issued behind the trunk's and its transients sit in
/// the same pool until the next drain. It is `head_layers` attention layers
/// where the trunk's estimate covers `attn_layers`, so it is priced as that
/// share of a trunk forward over the same rows, rounded up. The head takes
/// rows only below `head_ctx`, its own context: a chunk that straddles it is
/// priced for the rows under it, and one wholly past it adds nothing, so a
/// head with a short `--draft-ctx` is not charged for the deep chunks it
/// never sees.
fn drafted_oneshot_ask(
    arch: crate::config::Arch,
    wide: Option<crate::hub::WidePrefillChunk>,
    pinned: Option<usize>,
    len: usize,
    attn_layers: usize,
    head_layers: usize,
    head_ctx: usize,
) -> u64 {
    let mut pos = 0usize;
    let mut peak = 0u64;
    for chunk in arch.oneshot_chunk_widths(wide, pinned, len) {
        let start = pos;
        pos += chunk;
        let trunk = crate::memory::prefill_transient_bytes(chunk, pos);
        let head_rows = pos.min(head_ctx).saturating_sub(start);
        let head = (crate::memory::prefill_transient_bytes(head_rows, start + head_rows)
            * head_layers as u64)
            .div_ceil(attn_layers.max(1) as u64);
        peak = peak.max(trunk + head);
    }
    peak
}

#[cfg(test)]
thread_local! {
    /// `(pos, rows)` of every [`XwenModel::forward`] on this thread while a
    /// test has it switched on.
    pub(crate) static FORWARD_LOG: std::cell::RefCell<Option<Vec<(usize, usize)>>> =
        const { std::cell::RefCell::new(None) };
}

/// The largest transient a prefill forward on this config can take, over a walk
/// that fills the whole window: each chunk is asked for at its own start
/// position and priced at `chunk x cache length`, and the peak is the maximum.
///
/// The peak is NOT the last chunk. Widths taper in steps while the cache grows
/// continuously, so the widest forward is the last one before a tier boundary:
/// at a 65,536 window the 2048-wide chunk ending at 51,200 takes 10.1 GB where
/// the 1024-wide chunk ending at 65,536 takes 6.4. A pinned chunk is used at
/// every position and makes the last forward the peak after all.
fn peak_prefill_transient_bytes(
    arch: crate::config::Arch,
    wide: Option<crate::hub::WidePrefillChunk>,
    max_ctx: usize,
) -> u64 {
    let pinned = crate::ops::prefill_chunk_override();
    let mut pos = 0usize;
    let mut peak = 0u64;
    for chunk in crate::config::prefill_span_chunks(
        |at| {
            pinned.unwrap_or_else(|| {
                crate::hub::WidePrefillChunk::at(wide, at, arch.prefill_chunk_at(at))
            })
        },
        0,
        max_ctx,
    ) {
        pos += chunk;
        peak = peak.max(crate::memory::prefill_transient_bytes(chunk, pos));
    }
    peak
}

/// The resident-memory lines of `warn_if_over_budget`, over an already-summed
/// weight figure: the GGUF loader sums its tensor table (minus the PLE table,
/// which is passed separately because it is reported and never uploaded), the
/// qwen3 loader sums its device planes and passes no PLE table at all.
fn report_footprint(
    weight_bytes: u64,
    ple_table_bytes: u64,
    cfg: &XwenConfig,
    kv_slots: usize,
    max_ctx: usize,
) {
    // Conv window + delta state, f32, per DeltaNet layer — context-independent.
    // `saturating_sub`: an all-attention checkpoint carries `conv_kernel` 0 and
    // no DeltaNet layer, so the term is multiplied by zero either way.
    let n_full = (0..cfg.n_layer).filter(|&il| cfg.is_full_attn(il)).count() as u64;
    let n_linear = cfg.n_layer as u64 - n_full;
    let hd = cfg.linear_head_dim as u64;
    let state_bytes = n_linear
        * 4
        * ((cfg.conv_kernel as u64).saturating_sub(1) * cfg.conv_dim() as u64
            + cfg.linear_v_heads as u64 * hd * hd)
        // qwen4exp only: the QSA raw-key planes (allocated at max_ctx, not
        // grown) and the PLE conv window. Zero on the other checkpoints.
        + crate::qwen4exp::stack::extra_state_bytes(cfg, max_ctx)
        // Flint only: the sliding layers' rings.
        + swa_ring_bytes(cfg);

    let total = weight_bytes + kv_bytes(cfg, kv_slots) + state_bytes;
    let ceiling = weight_bytes + kv_bytes(cfg, max_ctx) + state_bytes;
    crate::host_log::host_line(format!(
        "xwen: weights {:.1}GB + KV {:.1}GB + state {:.1}GB = {:.1}GB resident \
         (KV grows to {:.1}GB at max_ctx {max_ctx})",
        gb(weight_bytes),
        gb(kv_bytes(cfg, kv_slots)),
        gb(state_bytes),
        gb(total),
        gb(kv_bytes(cfg, max_ctx)),
    ));
    if ple_table_bytes > 0 {
        crate::host_log::host_line(format!(
            "xwen: PLE n-gram table {:.1}GB mapped, read from the host per token — not \
             uploaded, and not counted above",
            gb(ple_table_bytes)
        ));
    }
    if ceiling > MEMORY_WARN_BYTES {
        crate::host_log::host_line(format!(
            "xwen: WARNING footprint can reach {:.1}GB at full context, over the {:.0}GB budget",
            gb(ceiling),
            gb(MEMORY_WARN_BYTES)
        ));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The Flint scratch estimate sits above every footprint it was fitted to,
    /// priced at the prompt length rather than the larger capacity admission
    /// asks for, and grows with the cache, so a KV growth always admits a
    /// positive step.
    #[test]
    fn the_flint_scratch_estimate_covers_its_measurements() {
        assert_eq!(flint_scratch_bytes(Arch::Moe, 100_000), 0, "not Flint");
        for (n_kv, measured) in [
            (544usize, 7_257_870_304u64),
            (10_043, 7_481_429_120),
            (28_392, 7_921_470_952),
            (56_028, 7_930_990_080),
            (98_617, 10_426_648_984),
            (198_401, 16_328_411_520),
        ] {
            let estimate = flint_scratch_bytes(Arch::Flint, n_kv);
            assert!(
                estimate > measured,
                "{n_kv} positions: estimate {estimate} under the measured {measured}"
            );
        }
        assert!(flint_scratch_bytes(Arch::Flint, 16_384) > flint_scratch_bytes(Arch::Flint, 8_192));
        assert_eq!(flint_scratch_bytes(Arch::Flint, 262_144), 21_421_149_388);
    }

    #[test]
    fn memory_admission_reserves_every_doubling_needed_by_a_long_prefill() {
        assert_eq!(kv_growth_capacity(8192, 20000, 131072), 32768);
        assert_eq!(kv_growth_capacity(8192, 20000, 24000), 24000);
        assert_eq!(kv_growth_capacity(8192, 8193, 131072), 16384);
    }
    use crate::config::RopeKind;

    /// Every surface's context ceiling is trimmed to what the file was converted
    /// with. `serve` has always done this in its own `resolve_context_length`;
    /// the one-shot surfaces default `--max-ctx` to 131072 and used to hand that
    /// straight to a rope table built for whatever the checkpoint says, which is
    /// silently past-window on a checkpoint converted smaller.
    #[test]
    fn the_context_ceiling_is_trimmed_to_the_trained_context() {
        assert_eq!(clamp_context_length(4096, 262144, None).unwrap(), 4096);
        assert_eq!(clamp_context_length(262144, 262144, None).unwrap(), 262144);
        // A blessed 262144-window file leaves the CLI default untouched.
        assert_eq!(clamp_context_length(131072, 262144, None).unwrap(), 131072);
        // A checkpoint converted to 32768 gets 32768, not the flag's 131072.
        assert_eq!(clamp_context_length(131072, 32768, None).unwrap(), 32768);
        assert!(clamp_context_length(0, 262144, None).is_err());
        // A cap below the trained context refuses what is past it and names
        // the reason; at or under the cap nothing changes.
        let reason = crate::config::context_cap_sentence(262_144, 1_048_576);
        assert_eq!(
            clamp_context_length(262_144, 262_144, Some(reason.clone())).unwrap(),
            262_144
        );
        let err = clamp_context_length(300_000, 262_144, Some(reason))
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("capped at 262144") && err.contains("verified"),
            "{err}"
        );
    }

    /// A qwen4exp file with no `qwen4exp.*` metadata is refused up front:
    /// `load` runs `check_arch` on the parsed config before the rope table and
    /// the token-embedding dequant, so the refusal materializes no tensors. A
    /// file that carries the section passes, as do both qwen35 arms.
    #[test]
    fn qwen4exp_without_its_config_section_is_refused_before_any_tensor_work() {
        let cfg = |arch: Arch| XwenConfig {
            arch,
            general_name: None,
            n_layer: 48,
            hidden: 2560,
            vocab: 248320,
            n_head: vec![24; 48],
            n_kv_head: 2,
            head_dim: 256,
            layer_kind: vec![LayerKind::Linear; 48],
            linear_k_heads: 16,
            linear_v_heads: 48,
            linear_head_dim: 128,
            conv_kernel: 4,
            dense_ff: 0,
            n_expert: 512,
            n_expert_used: 10,
            expert_ff: 640,
            shared_expert_ff: 640,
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
        let err = XwenModel::check_arch(&cfg(Arch::Qwen4Exp))
            .unwrap_err()
            .to_string();
        // The message names what the file is missing, so the operator can tell
        // a broken conversion from an unsupported checkpoint.
        assert!(err.contains("qwen4exp.hyper_connection"), "{err}");
        assert!(XwenModel::check_arch(&cfg(Arch::Dense)).is_ok());
        assert!(XwenModel::check_arch(&cfg(Arch::Moe)).is_ok());

        // With the section present the arch is built, not refused.
        let mut ok = cfg(Arch::Qwen4Exp);
        ok.qwen4exp = Some(crate::config::Qwen4ExpConfig {
            hc_count: 4,
            hc_low_rank: 320,
            indexer_heads: 4,
            indexer_head_dim: 128,
            indexer_top_k: 2048,
            indexer_compress_ratio: 4,
            ple: None,
            vocab_pre: None,
        });
        assert!(XwenModel::check_arch(&ok).is_ok());
    }

    fn probe(id: usize) -> Tensor {
        // Distinct 1x3 f32 tensor per layer id, so ordering is observable.
        Tensor::from_vec(
            vec![id as f32, id as f32 + 0.5, id as f32 + 0.25],
            (1, 3),
            &Device::Cpu,
        )
        .unwrap()
    }

    fn first(t: &Tensor) -> f32 {
        t.flatten_all().unwrap().to_vec1::<f32>().unwrap()[0]
    }

    /// The captured `(layer, tensor)` pairs arrive in ascending layer order (loop
    /// order); `order_spec_taps` re-emits them in the caller's configured order,
    /// including a non-ascending config and a subset of the run layers.
    #[test]
    fn spec_taps_follow_configured_order() {
        // Forward captured layers 1, 10, 19, 38, 47 (ascending, as the loop runs).
        let captured: Vec<(usize, Tensor)> = [1, 10, 19, 38, 47]
            .iter()
            .map(|&il| (il, probe(il)))
            .collect();

        // Configured out of order and as a subset.
        let cfg = vec![47usize, 1, 38];
        let ordered = order_spec_taps(&cfg, captured);
        let got: Vec<usize> = ordered.iter().map(|t| first(t) as usize).collect();
        assert_eq!(got, vec![47, 1, 38]);
    }

    /// A configured layer with no matching capture is skipped (defensive — every
    /// configured layer runs in practice), and a repeated layer repeats its tap.
    #[test]
    fn spec_taps_skip_missing_and_repeat() {
        let captured: Vec<(usize, Tensor)> =
            [1usize, 2].iter().map(|&il| (il, probe(il))).collect();
        let cfg = vec![2usize, 99, 2];
        let ordered = order_spec_taps(&cfg, captured);
        let got: Vec<usize> = ordered.iter().map(|t| first(t) as usize).collect();
        assert_eq!(got, vec![2, 2]);
    }
    /// The scratch admitted for Qwen4-35B-A3B covers every peak footprint
    /// measured on it with 5% to spare, at the window each was measured under
    /// and at the default one. The footprints leave out the mapped weights and
    /// include the KV and the state, which the estimate adds separately, so
    /// the scratch alone covering them is the strict form. Every other
    /// `qwen4exp` file keeps the 8 GiB floor.
    #[test]
    fn the_qwen4_scratch_covers_its_measured_peak_footprints() {
        use crate::config::Arch;
        let wide = crate::hub::Model::Qwen4_35BA3B.wide_prefill_chunk();
        assert!(wide.is_some());
        // (prompt tokens, --max-ctx of the run, peak footprint in bytes)
        let measured: [(usize, usize, u64); 4] = [
            (596, 131_072, 11_752_856_192),
            (3851, 131_072, 14_080_000_000),
            (15_864, 17_536, 13_540_000_000),
            (31_967, 34_816, 14_244_200_000),
        ];
        for (tokens, max_ctx, footprint) in measured {
            for ctx in [max_ctx, 262_144] {
                let scratch = tapering_scratch_bytes(Arch::Qwen4Exp, wide, ctx);
                assert!(
                    scratch >= footprint + footprint / 20,
                    "{tokens} tokens at max_ctx {ctx}: scratch {scratch} under the measured \
                     {footprint} plus 5%"
                );
            }
        }
        assert_eq!(
            tapering_scratch_bytes(Arch::Qwen4Exp, None, 8192),
            8 * (1u64 << 30)
        );
    }

    /// The admission scratch is the widest forward a full-window walk takes, and
    /// that is the last chunk before a tier boundary rather than the last chunk
    /// of the window: the width steps down while the cache keeps growing.
    #[test]
    fn the_admission_peak_is_the_widest_forward_and_not_the_last_one() {
        use crate::config::Arch;
        let per = crate::memory::TRANSIENT_BYTES_PER_CHUNK_CONTEXT_TOKEN;

        // A checkpoint's wide chunk is priced where it is the widest forward:
        // its last wide chunk ends at the bound, and past the point where the
        // tiered walk's own peak overtakes it the estimate is the walk's.
        let wide = crate::hub::Model::Qwen4_35BA3B
            .wide_prefill_chunk()
            .unwrap();
        assert_eq!(
            peak_prefill_transient_bytes(Arch::Qwen4Exp, Some(wide), wide.below),
            per * (wide.width * wide.below) as u64
        );
        // Inside a window where the wide chunk is the widest forward it
        // raises the peak; at the default window the floor tier's last
        // forward is wider than either and the two walks price the same.
        assert_eq!(
            peak_prefill_transient_bytes(Arch::Qwen4Exp, Some(wide), 20_000),
            per * (wide.width * wide.below) as u64
        );
        assert!(
            peak_prefill_transient_bytes(Arch::Qwen4Exp, Some(wide), 20_000)
                > peak_prefill_transient_bytes(Arch::Qwen4Exp, None, 20_000)
        );
        assert_eq!(
            peak_prefill_transient_bytes(Arch::Qwen4Exp, Some(wide), 262_144),
            peak_prefill_transient_bytes(Arch::Qwen4Exp, None, 262_144)
        );

        // A 64k window ends inside the 1024 tier, and the 2048-wide chunk that
        // ends at 51,200 is half again larger than anything after it.
        assert_eq!(
            peak_prefill_transient_bytes(Arch::Qwen4Exp, None, 65536),
            per * 2048 * 51_200
        );
        // At the default window the floor tier runs long enough to win.
        assert_eq!(
            peak_prefill_transient_bytes(Arch::Qwen4Exp, None, 262_144),
            per * 512 * 262_144
        );
        // A window inside the first tier is one flat walk.
        assert_eq!(
            peak_prefill_transient_bytes(Arch::Qwen4Exp, None, 8192),
            per * 2048 * 8192
        );
        // A window shorter than one chunk is that one short forward.
        assert_eq!(
            peak_prefill_transient_bytes(Arch::Qwen4Exp, None, 100),
            per * 100 * 100
        );

        // The one-shot walk does not tier, so past the taper it is wider than
        // the tiered walk the load prices: four times at the full window, the
        // same below the first tier boundary.
        assert_eq!(
            oneshot_peak_transient_bytes(Arch::Qwen4Exp, None, None, 262_144),
            per * 2048 * 262_144
        );
        assert_eq!(
            oneshot_peak_transient_bytes(Arch::Qwen4Exp, None, None, 262_144),
            4 * peak_prefill_transient_bytes(Arch::Qwen4Exp, None, 262_144)
        );
        assert_eq!(
            oneshot_peak_transient_bytes(Arch::Qwen4Exp, None, None, 8192),
            peak_prefill_transient_bytes(Arch::Qwen4Exp, None, 8192)
        );
        // A pinned width is the walk at every position.
        assert_eq!(
            oneshot_peak_transient_bytes(Arch::Qwen4Exp, Some(wide), Some(512), 102_400),
            per * 512 * 102_400
        );
        // A drafted one-shot prefill is admitted for the whole of that, and a
        // chain head of one attention layer beside a trunk of ten adds a tenth.
        let trunk = oneshot_peak_transient_bytes(Arch::Qwen4Exp, None, None, 131_072);
        let whole = usize::MAX;
        assert_eq!(
            drafted_oneshot_ask(Arch::Qwen4Exp, None, None, 131_072, 10, 0, whole),
            trunk
        );
        assert_eq!(
            drafted_oneshot_ask(Arch::Qwen4Exp, None, None, 131_072, 10, 1, whole),
            trunk + trunk.div_ceil(10)
        );
        // A head whose context ends before the prompt does syncs none of the
        // deep chunks, where the peak is, so the ask is the trunk's alone.
        assert_eq!(
            drafted_oneshot_ask(Arch::Qwen4Exp, None, None, 131_072, 10, 1, 8192),
            trunk
        );
        // The chunk that straddles the head's context is priced for the rows
        // under it: a 2048-token prompt in one chunk, a head of 1000 rows.
        assert_eq!(
            drafted_oneshot_ask(Arch::Qwen4Exp, None, None, 2048, 10, 1, 1000),
            per * 2048 * 2048 + (per * 1000 * 1000).div_ceil(10)
        );
        // No head rows at all is the plain walk's figure.
        assert_eq!(
            drafted_oneshot_ask(Arch::Qwen4Exp, None, None, 2048, 10, 1, 0),
            per * 2048 * 2048
        );

        // An architecture that does not taper feeds a constant chunk, so its
        // last forward is its widest — and `language_peak_bytes` does not apply
        // this term to it at all, the 96 bytes being Flash-Next's sparse route.
        assert_eq!(
            peak_prefill_transient_bytes(Arch::Moe, None, 262_144),
            per * 2048 * 262_144
        );
        assert!(!Arch::Moe.tapers_prefill_chunk());
    }
}
