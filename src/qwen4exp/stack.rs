//! The qwen4exp forward graph: the hyper-connection carrier, the QSA overlay
//! and the PLE injection, assembled around the SAME attention, DeltaNet and MoE
//! blocks the qwen35 stack runs (D14).
//!
//! What makes this a second stack rather than a branch inside
//! [`XwenModel::run_stack`] is the residual: qwen4exp carries `hc_count`
//! parallel streams concatenated into one `hc_count * hidden` row and has no
//! `attn_norm` / `post_attention_norm` / `output_norm` tensors at all. Every
//! block reads a `hidden`-wide vector out of that carrier through its own gate
//! and writes its output back into all streams; the tail collapses the carrier
//! with one more read. Everything else — the blocks, the KV caches, the taps,
//! the profiler stages, the lm head — is the trunk's, unchanged.
//!
//! Layer order, mirroring `reference/llama.cpp/src/models/qwen4exp.cpp`
//! (`llama_model_qwen4exp::graph::build_graph`, lines 322-392):
//!
//! ```text
//!   res_hc = repeat(embed, hc_count)                          :322-327
//!   for il in 0..n_layer:
//!       if is_ple(il): res_hc += ple(tokens, res_hc)          :332-334
//!       (cur, inject) = hc_mix(res_hc, hc_attn_*)             :337-343
//!       cur           = attn(cur) | delta_net(cur)            :347-350
//!       res_hc        = hc_combine(res_hc, cur, inject)       :362
//!       (cur, inject) = hc_mix(res_hc, hc_ffn_*)              :364-370
//!       cur           = ffn(cur)                              :371
//!       res_hc        = hc_combine(res_hc, cur, inject)       :374
//!   h = hc_mix(res_hc, output_hc_*)   // no inject head       :381-386
//!   logits = output(h)                                        :388
//! ```
//!
//! The PLE addend lands on the carrier BEFORE the attention gate reads it, and
//! both write-backs land on the RAW carrier — the normed copy feeds the
//! bottleneck and the injection head and nothing else (port-doc trap #6).
//!
//! Correctness first, per the P2 plan: the PLE layer is a host hybrid (D17) and
//! the QSA selection is candle ops rather than a top-k kernel (D16). Neither
//! shape is a perf claim.

use std::sync::Arc;

use anyhow::{Context, Result, bail, ensure};
use candle_core::{DType, Device, Tensor};

use crate::config::{LayerKind, XwenConfig};
use crate::gguf::{GgufFile, Weights};
use crate::model::{Ffn, Mixer, XwenModel};
use crate::rope::Rope;
use crate::stack_profile::Stage;

use super::hc::{HcRead, hc_write, seed_stream};
use super::indexer::{IndexerCache, IndexerCheckpoint, QsaIndexer};
use super::ple::{PleImage, PleLayer, PleShape, PleSnapshot, PleState};

/// Everything one qwen4exp layer has that a qwen35 layer does not. The block
/// itself (attention / DeltaNet / MoE) lives in `XwenModel::layers` beside its
/// KV cache, exactly as on the other checkpoints; this is the parallel vector.
pub struct Qwen4ExpLayer {
    /// The gate the mixer reads through, and writes its output back through.
    pub hc_attn: HcRead,
    /// The gate the FFN reads through.
    pub hc_ffn: HcRead,
    /// `Some` on a full-attention (QSA) layer, `None` on a DeltaNet one.
    pub indexer: Option<QsaIndexer>,
    /// The indexer's raw-key cache, present exactly when `indexer` is.
    pub indexer_cache: Option<IndexerCache>,
    /// `Some` on the one layer `ple.layers` names.
    pub ple: Option<PleLayer>,
    /// The PLE conv window and n-gram token history, present exactly when
    /// `ple` is.
    pub ple_state: Option<PleState>,
}

/// The qwen4exp additions to `XwenModel`: the per-layer gates and extra
/// recurrent state, plus the tail mixer that replaces `output_norm`.
///
/// The new recurrent state LIVES here rather than in `LayerCache` (D15): the
/// indexer's raw keys and the PLE's two states have their own
/// checkpoint/rollback/reset in this file, driven from the existing `XwenModel`
/// cache methods.
///
/// What changed in P4 is the IMAGES, not the ownership. A conversation that
/// leaves the GPU cache and comes back has to take both of these with it, so
/// `kv_cache.rs` now carries them — the indexer's raw keys as a plane set in a
/// `HostFullKv`, since they are position-indexed like a full-attention layer's
/// K/V, and the PLE state as a `PleImage` riding on its layer's snapshot entry,
/// since it is a recurrent summary with no inverse. The state still belongs to
/// this struct; `XwenModel` is what pairs it with the cache stack.
pub struct Qwen4ExpParts {
    pub layers: Vec<Qwen4ExpLayer>,
    /// The tail mixer (`output_hc_*`): the same read path with no injection
    /// head, collapsing the carrier to `hidden` for the lm head. There is no
    /// `output_norm` tensor on this architecture — this is it.
    pub output_hc: HcRead,
    pub hc_count: usize,
    pub hidden: usize,
    /// The state a `kv_checkpoint` armed, consumed by `kv_rollback`. Held here
    /// rather than in `KvCheckpoint` for the same reason the rest of this struct
    /// exists: a speculative rollback is not a cache image, and the pairing is
    /// stamped with `(len0, span)` instead of carried by the type system.
    pending: Option<Qwen4ExpCheckpoint>,
}

/// What a checkpoint of the qwen4exp-only state costs: nothing per QSA layer
/// (its raw-key cache rolls back by truncation, like a `Full` KV layer) and one
/// `PleState` clone (~360 KB at the shipped geometry) for the PLE layer.
struct Qwen4ExpCheckpoint {
    /// One entry per model layer; `Some` on the QSA layers.
    indexer: Vec<Option<IndexerCheckpoint>>,
    /// One entry per model layer; `Some` on the PLE layer.
    ple: Vec<Option<PleSnapshot>>,
    /// The `(len0, span)` the matching [`crate::kv_cache::KvCheckpoint`] was
    /// taken at, so a rollback can prove the two are the same checkpoint.
    ///
    /// These parts are armed and rolled back BESIDE the `KvCheckpoint` rather
    /// than inside it (D15), which means nothing
    /// in the type system ties one to the other: a caller holding two
    /// checkpoints could roll the KV back against one and these against the
    /// other, and every state would be self-consistently wrong. Stamping the
    /// pair and checking it turns that into a loud error.
    len0: usize,
    span: usize,
}

impl Qwen4ExpParts {
    /// Load the gates, indexers and PLE layer for every layer of a qwen4exp
    /// file. `w` is the root weights handle; `gguf` is needed for the PLE
    /// table, which is read from the mapping rather than uploaded.
    pub fn load(
        w: &Weights,
        gguf: &GgufFile,
        cfg: &XwenConfig,
        rope: &Arc<Rope>,
        max_ctx: usize,
        device: &Device,
    ) -> Result<Self> {
        let q4 = cfg
            .qwen4exp
            .as_ref()
            .context("qwen4exp parts on a config with no qwen4exp section")?;
        let ple_layers = q4
            .ple
            .as_ref()
            .map(|p| p.layers.clone())
            .unwrap_or_default();

        let mut layers = Vec::with_capacity(cfg.n_layer);
        for il in 0..cfg.n_layer {
            let lw = w.pp(format!("blk.{il}"));
            let (indexer, indexer_cache) = match cfg.layer_kind(il) {
                LayerKind::Full => {
                    let idx = QsaIndexer::load(&lw, cfg, rope.clone())?;
                    let cache = idx.new_cache(max_ctx, device)?;
                    (Some(idx), Some(cache))
                }
                LayerKind::Linear => (None, None),
                LayerKind::Swa { .. } => bail!("qwen4exp has no sliding-window layers"),
            };
            // The PLE layer list is 0-based in the GGUF (the converter shifts
            // config.json's one-indexed ids) and is treated as data: this
            // checkpoint carries one, a later one may carry another.
            let (ple, ple_state) = if ple_layers.contains(&il) {
                let layer = PleLayer::load(&lw, gguf, cfg)?;
                let state = layer.new_state();
                (Some(layer), Some(state))
            } else {
                (None, None)
            };
            layers.push(Qwen4ExpLayer {
                hc_attn: HcRead::load(&lw, "hc_attn", cfg, true)?,
                hc_ffn: HcRead::load(&lw, "hc_ffn", cfg, true)?,
                indexer,
                indexer_cache,
                ple,
                ple_state,
            });
        }

        let parts = Self {
            layers,
            output_hc: HcRead::load(w, "output_hc", cfg, false)?,
            hc_count: q4.hc_count,
            hidden: cfg.hidden,
            pending: None,
        };
        // A gate off the fused decode gate costs four launches a token and
        // nothing else says so: the model runs, slower. Silent only when the
        // operator turned the gate off, or there is no Metal device to ask.
        let (fused, total) = parts.hc_gates_decode_fused_count();
        if fused < total && device.is_metal() && crate::ops::hc_gate_fused_enabled() {
            eprintln!(
                "xwen: {fused} of {total} hyper-connection gates take the fused decode gate; \
                 the other {} decode on the split path (carrier {} x {}, bottleneck {}: a \
                 carrier size, a projection dtype or a pipeline the fused kernels do not cover)",
                total - fused,
                parts.hc_count,
                parts.hidden,
                parts.output_hc.low_rank,
            );
        }
        // A BF16 plane the split-activation gemm may not take prefills on the
        // route it had before: correct, slower, and otherwise silent. Which
        // route the admitted ones take is the switches' to say, not this
        // line's.
        let (split, planes) = (parts.hc_split_planes(), parts.hc_bf16_planes());
        if split < planes && !crate::ops::hc_bf16_split_classic() {
            eprintln!(
                "xwen: {} of {planes} BF16 hyper-connection projections are outside the \
                 split-activation gemm's bounds (activation range or weight floor) and \
                 will not take it at prefill",
                planes - split,
            );
        }
        Ok(parts)
    }

    fn hc_gates(&self) -> impl Iterator<Item = &HcRead> {
        self.layers
            .iter()
            .flat_map(|l| [&l.hc_attn, &l.hc_ffn])
            .chain(std::iter::once(&self.output_hc))
    }

    /// `(fused, total)`: how many hyper-connection gates take the fused decode
    /// gate at one token, of both gates of each layer and the tail mixer.
    pub fn hc_gates_decode_fused_count(&self) -> (usize, usize) {
        let gates = self.hc_gates();
        gates.fold((0, 0), |(f, t), g| {
            (f + usize::from(g.decodes_fused()), t + 1)
        })
    }

    /// Whether EVERY hyper-connection gate takes the fused decode gate at one
    /// token.
    pub fn hc_gates_decode_fused(&self) -> bool {
        let (fused, total) = self.hc_gates_decode_fused_count();
        fused == total
    }

    /// How many bottleneck projections are held as BF16 planes, of two per
    /// gate.
    pub fn hc_bf16_planes(&self) -> usize {
        self.hc_gates().map(HcRead::bf16_planes).sum()
    }

    /// How many of those planes may take the split-activation gemm at prefill.
    pub fn hc_split_planes(&self) -> usize {
        self.hc_gates().map(HcRead::split_planes).sum()
    }

    /// Width of the residual carrier.
    pub fn width(&self) -> usize {
        self.hc_count * self.hidden
    }

    /// Drop a pending checkpoint that will never be rolled back to, and the
    /// PLE trails it armed, because the history it was taken against is
    /// being replaced.
    pub fn abandon_checkpoint(&mut self) {
        self.pending = None;
        for layer in &mut self.layers {
            if let Some(state) = layer.ple_state.as_mut() {
                state.abandon_checkpoint();
            }
        }
    }

    /// Whether any checkpoint state is live: a pending checkpoint or an
    /// armed PLE trail.
    #[cfg(test)]
    pub(crate) fn checkpoint_is_live(&self) -> bool {
        self.pending.is_some()
            || self
                .layers
                .iter()
                .any(|layer| layer.ple_state.as_ref().is_some_and(PleState::trail_armed))
    }

    /// Whether a checkpoint is pending for exactly the span `[pos, pos + seq)`.
    pub fn armed_for(&self, pos: usize, seq: usize) -> bool {
        span_is_armed(self.pending.as_ref().map(|c| (c.len0, c.span)), pos, seq)
    }

    /// Arm a rollback over the next `span` tokens starting at cache length
    /// `len0`, alongside `LayerCache::checkpoint`.
    pub fn checkpoint(&mut self, len0: usize, span: usize) -> Result<()> {
        let mut indexer = Vec::with_capacity(self.layers.len());
        let mut ple = Vec::with_capacity(self.layers.len());
        for layer in &mut self.layers {
            indexer.push(match &mut layer.indexer_cache {
                Some(c) => Some(c.checkpoint(span)?),
                None => None,
            });
            ple.push(layer.ple_state.as_mut().map(|s| s.checkpoint(span)));
        }
        self.pending = Some(Qwen4ExpCheckpoint {
            indexer,
            ple,
            len0,
            span,
        });
        Ok(())
    }

    /// Roll back to `len0 + commit`, alongside `LayerCache::rollback`.
    ///
    /// The checkpoint is TAKEN, not kept, because one is all it is good for: a
    /// PLE state and a DeltaNet layer both answer a partial accept from a trail
    /// their checkpoint armed, and both clear that trail as they roll back. A
    /// second rollback against the same `KvCheckpoint` already fails in
    /// `kv_cache.rs` for exactly that reason, so keeping `pending` alive would
    /// only mean these parts silently accepted a call the KV path refuses.
    ///
    /// `len0` and `span` are checked against the ones the checkpoint was armed
    /// with. Nothing else enforces that pairing: these parts are armed beside
    /// the `KvCheckpoint` rather than inside it (D15), so a caller holding two
    /// checkpoints could roll the KV back against one and these against the
    /// other, and every state would be self-consistently wrong.
    pub fn rollback(&mut self, len0: usize, span: usize, commit: usize) -> Result<()> {
        // Validated before the checkpoint is consumed, so a caller that named
        // the wrong one has changed nothing and can still name the right one.
        match self.pending.as_ref() {
            None => bail!(
                "qwen4exp rollback without a checkpoint: the indexer caches and the PLE \
                 state are only recoverable through kv_checkpoint, and one checkpoint \
                 answers one rollback"
            ),
            Some(ckpt) => ensure!(
                ckpt.len0 == len0 && ckpt.span == span,
                "qwen4exp rollback against the wrong checkpoint: these parts were armed at \
                 len0 {} span {}, the KV checkpoint being rolled back is len0 {len0} \
                 span {span}",
                ckpt.len0,
                ckpt.span
            ),
        }
        let ckpt = self.pending.take().expect("checked just above");
        for (il, layer) in self.layers.iter_mut().enumerate() {
            if let (Some(cache), Some(c)) =
                (layer.indexer_cache.as_mut(), ckpt.indexer[il].as_ref())
            {
                cache.rollback(c, len0, span, commit)?;
            }
            if let (Some(state), Some(snap)) = (layer.ple_state.as_mut(), ckpt.ple[il].as_ref()) {
                state.rollback(snap, span, commit)?;
            }
        }
        Ok(())
    }

    /// The PLE images to store beside a cache snapshot: one entry per trunk
    /// layer, in layer order, `Some` exactly on the layers that carry a PLE
    /// state.
    ///
    /// One entry per layer rather than one per PLE layer, so the vector lines up
    /// with the snapshot's `layers` and with `self.layers` at the same index —
    /// the alignment is what lets a restore pair an image with the state it came
    /// from without carrying a layer id in the record.
    pub fn ple_images(&self) -> Vec<Option<PleImage>> {
        self.layers
            .iter()
            .map(|layer| layer.ple_state.as_ref().map(PleState::image))
            .collect()
    }

    /// Whether `shapes` — one entry per trunk layer, as [`Self::ple_images`]
    /// produces — describes states this model could hold at `pos` committed
    /// tokens.
    ///
    /// Checked before anything is written, for the reason every other
    /// `check_*` on this path exists: the restore walks layers, and one that
    /// fails at layer twenty has already replaced nineteen.
    ///
    /// `pos` is not decoration: it is what tells an empty history apart from a
    /// state that has stepped tokens and lost its history somewhere. See
    /// [`PleState::accepts`].
    pub fn check_ple_restorable(&self, shapes: &[Option<PleShape>], pos: usize) -> Result<()> {
        ensure!(
            shapes.len() == self.layers.len(),
            "qwen4exp restore: the image covers {} layers, the model has {}",
            shapes.len(),
            self.layers.len()
        );
        for (il, (layer, shape)) in self.layers.iter().zip(shapes).enumerate() {
            match (layer.ple_state.as_ref(), shape) {
                (None, None) => {}
                (Some(state), Some(shape)) => state
                    .accepts(*shape, pos)
                    .with_context(|| format!("qwen4exp restore: layer {il}"))?,
                (Some(_), None) => bail!(
                    "qwen4exp restore: layer {il} holds a PLE state and the image carries none"
                ),
                (None, Some(_)) => bail!(
                    "qwen4exp restore: the image carries a PLE state for layer {il}, which has \
                     none"
                ),
            }
        }
        Ok(())
    }

    /// Put the qwen4exp-only state back to what a snapshot at `pos` captured:
    /// every indexer cache truncated to `pos`, every PLE state replaced by its
    /// image.
    ///
    /// The two halves rewind differently and both are exact. The indexer's raw
    /// keys are position-indexed like a full-attention layer's K/V — every token
    /// writes its own row — so dropping the tail IS the rewind. The PLE state is
    /// a recurrent summary with no inverse, which is why it travels as data:
    /// there is nothing to compute it back from.
    pub fn restore(&mut self, images: &[Option<&PleImage>], pos: usize) -> Result<()> {
        ensure!(
            images.len() == self.layers.len(),
            "qwen4exp restore: the image covers {} layers, the model has {}",
            images.len(),
            self.layers.len()
        );
        for (il, (layer, image)) in self.layers.iter_mut().zip(images).enumerate() {
            if let Some(cache) = layer.indexer_cache.as_mut() {
                cache
                    .truncate(pos)
                    .with_context(|| format!("qwen4exp restore: layer {il} indexer"))?;
            }
            match (layer.ple_state.as_mut(), image) {
                (None, None) => {}
                (Some(state), Some(image)) => state
                    .restore(image, pos)
                    .with_context(|| format!("qwen4exp restore: layer {il}"))?,
                _ => bail!(
                    "qwen4exp restore: layer {il}'s PLE state and the image disagree about \
                     whether it has one"
                ),
            }
        }
        // A restore replaces the history any armed checkpoint was taken against,
        // exactly as `PleState::restore` and `LayerCache::restore` clear their own
        // trails. Leaving it would let a rollback answer from a sequence this
        // model is no longer running.
        self.pending = None;
        Ok(())
    }

    /// Every QSA layer's indexer cache, in layer order — the planes a
    /// `HostFullKv` carries alongside the full-attention K/V rows.
    /// Whether every indexer cache holds at least `pos` keys, which is what
    /// [`Self::restore`]'s truncation requires of them.
    ///
    /// Separate from [`Self::check_ple_restorable`] because it is not a property
    /// of the IMAGE, it is a property of the cache the image is landing in, and
    /// only one caller is really constrained by it. Both paths run it — it sits
    /// inside `restore_cache_snapshot`, which a page-in reaches too — but a
    /// page-in has already run `import_full_kv` by then, and that set every
    /// indexer's length to exactly the position being restored, so the check is
    /// trivially true there. The rewind is what it is FOR: rewinding into a cache
    /// that never held those positions would extend an indexer over rows nothing
    /// wrote, and `truncate` refuses rather than inventing them.
    ///
    /// Which is why it is deliberately NOT part of `check_importable`: that runs
    /// BEFORE the import, where the lengths legitimately do not agree yet, and
    /// demanding it there would refuse every page-in.
    pub fn check_restore_at(&self, pos: usize) -> Result<()> {
        for (il, layer) in self.layers.iter().enumerate() {
            if let Some(cache) = layer.indexer_cache.as_ref() {
                ensure!(
                    pos <= cache.len(),
                    "qwen4exp restore: layer {il}'s indexer holds {} keys, and a restore to \
                     {pos} would extend it over rows nothing wrote — import the rows first",
                    cache.len()
                );
            }
        }
        Ok(())
    }

    pub fn indexer_caches(&self) -> Vec<&IndexerCache> {
        self.layers
            .iter()
            .filter_map(|layer| layer.indexer_cache.as_ref())
            .collect()
    }

    pub fn indexer_caches_mut(&mut self) -> Vec<&mut IndexerCache> {
        self.layers
            .iter_mut()
            .filter_map(|layer| layer.indexer_cache.as_mut())
            .collect()
    }

    /// Drop every sequence-scoped state, alongside `LayerCache::reset`.
    pub fn reset(&mut self) {
        for layer in &mut self.layers {
            if let Some(cache) = layer.indexer_cache.as_mut() {
                cache.reset();
            }
            if let Some(state) = layer.ple_state.as_mut() {
                state.reset();
            }
        }
        self.pending = None;
    }

    /// Force every QSA layer to attend densely, by dropping its indexer.
    ///
    /// The equivalence this exists to test is the one D16 rests on: below the
    /// token budget the indexer's answer IS dense attention, so a model with no
    /// indexer at all must produce the same logits bit for bit.
    #[cfg(test)]
    pub(crate) fn force_dense_qsa(&mut self) {
        for layer in &mut self.layers {
            layer.indexer = None;
            layer.indexer_cache = None;
        }
    }
}

/// Bytes of qwen4exp-only recurrent state a load will hold: the indexers' raw
/// key planes plus the PLE conv window. Read by `warn_if_over_budget`.
///
/// The indexer planes are allocated at `max_ctx` up front rather than grown
/// with the KV cache (`IndexerCache` has no growth path in P2) — 5 MB per QSA
/// layer at 8k positions (raw rows plus the block-key plane), and the reason
/// this term is reported rather than assumed small.
pub fn extra_state_bytes(cfg: &XwenConfig, max_ctx: usize) -> u64 {
    let Some(q4) = cfg.qwen4exp.as_ref() else {
        return 0;
    };
    let n_full = (0..cfg.n_layer).filter(|&il| cfg.is_full_attn(il)).count() as u64;
    let indexer = n_full
        * super::indexer::indexer_plane_bytes(
            q4.indexer_head_dim,
            q4.indexer_compress_ratio,
            max_ctx,
        ) as u64;
    let ple = match q4.ple.as_ref() {
        // conv window: `[hc_count * hidden, (kernel - 1) * ngram_size]` f32.
        Some(p) => {
            p.layers.len() as u64
                * (q4.hc_count * cfg.hidden) as u64
                * ((p.conv_kernel.saturating_sub(1)) * p.ngram_size) as u64
                * 4
        }
        None => 0,
    };
    indexer + ple
}

/// Whether a prefill forward at `(pos, seq)` has a reader for the hoisted
/// causal mask, given one entry per FULL-ATTENTION layer: `None` for a layer
/// with no indexer, `Some(budget)` for a QSA layer.
///
/// A layer without an indexer always attends densely over the caller's mask. A
/// QSA layer reads it only while the whole cache fits its token budget, where
/// selection is the causal prefix itself (`QsaSelection::Dense`); above the
/// budget it attends over its own per-query mask or over the tile route's
/// column union, and the caller's mask reaches neither. The linear layers never
/// take a mask at all, so a stack whose every full-attention layer is above
/// budget reads none of it.
pub fn causal_mask_has_reader(
    per_full_attn_budget: impl IntoIterator<Item = Option<usize>>,
    pos: usize,
    seq: usize,
) -> bool {
    per_full_attn_budget.into_iter().any(|budget| match budget {
        None => true,
        Some(budget) => pos + seq <= budget,
    })
}

/// Run the qwen4exp stack over `tokens` at absolute position `pos` and return
/// `(h, taps, spec_taps)` — the same triple [`XwenModel::run_stack`] returns,
/// so `forward` and `forward_all_logits` are shared unchanged.
///
/// `h` is `[seq, hidden]`: the tail mixer's output, which is what feeds the lm
/// head and therefore what `post_norm_hidden` means on this architecture (there
/// is no `output_norm`). Spec taps are empty — qwen4exp ships no drafter (D6).
pub fn run_stack_hc(
    model: &mut XwenModel,
    tokens: &Tensor,
    pos: usize,
) -> Result<crate::model::StackOutput> {
    let seq = tokens.elem_count();
    ensure!(
        pos + seq <= model.max_ctx,
        "context overflow: position {pos} + {seq} tokens exceeds max_ctx {} \
         (raise --max-ctx or shorten the prompt)",
        model.max_ctx
    );
    model.grow_kv_capacity(pos + seq)?;

    // The profiler hooks the trunk uses, spelled against `model` instead of
    // `self`. Off — the normal case — each is one `Option` check.
    macro_rules! stage {
        ($stage:expr, $e:expr) => {{
            crate::stack_profile::stage_begin(&mut model.profile, &model.device)?;
            let out = $e;
            crate::stack_profile::stage_end(&mut model.profile, &model.device, $stage)?;
            out
        }};
    }
    crate::stack_profile::chunk_begin(&mut model.profile, &model.device, seq)?;

    let hc_count = model
        .qwen4exp
        .as_ref()
        .context("run_stack_hc on a model with no qwen4exp parts")?
        .hc_count;

    // The carrier is seeded by TILING the embedding, `[x, x, x, x]` — not
    // interleaving it (port-doc trap #15).
    let embedded = stage!(Stage::Embed, model.embed_tokens(tokens)?); // [seq, hidden] f32
    // The carrier seed shares the `Embed` bucket: it is the same one-shot
    // per-chunk device work, and left unbracketed its kernels would drain into
    // whichever later stage's sync caught them.
    let mut stream = stage!(Stage::Embed, seed_stream(&embedded, hc_count)?); // [seq, hc_count * hidden]

    // The PLE hash runs on raw token ids on the host, so this chunk's ids have
    // to come back off the device — once per forward, and only when the
    // checkpoint carries a PLE layer at all.
    let wants_ids = model
        .qwen4exp
        .as_ref()
        .is_some_and(|p| p.layers.iter().any(|l| l.ple.is_some()));
    let token_ids: Vec<u32> = if wants_ids {
        stage!(
            Stage::TokenReadback,
            tokens.to_dtype(DType::U32)?.flatten_all()?.to_vec1()?
        )
    } else {
        Vec::new()
    };

    // PLE prefetch, prefill only (TODO.md P3 (6)). Every row address this
    // chunk will gather is a pure function of the ids that just came back, so
    // hand them to the table's background thread here and let its page faults
    // overlap the embed, layer 0 and this chunk's own gather. Skipped at
    // `seq == 1`: the decode gather is one layer away by the time this runs, far
    // too late to help, and generate.rs hints position t + 1 the moment t is
    // sampled instead.
    if seq > 1 && !token_ids.is_empty() {
        model.ple_prefetch(&token_ids);
    }

    let mut taps: Vec<(String, Tensor)> = Vec::new();
    macro_rules! tap {
        ($name:expr, $il:expr, $t:expr) => {
            if model.tap_enabled {
                taps.push((format!("{}-{}", $name, $il), $t.clone()));
            }
        };
    }

    // The hoisted causal prefill mask, as on the trunk: a pure function of
    // (pos, seq) shared by every attention layer. A QSA layer that selects
    // above budget REPLACES it with the indexer's own mask inside `AttnBlock`
    // (the selected set is already causal); one that is below budget uses it.
    //
    // Built only when some full-attention layer will read it
    // (`causal_mask_has_reader`). The mask is three planes that grow with
    // absolute position — f32 `[seq, pos + seq]`, its u8 predicate and the f16
    // sdpa copy, 1.75 GiB together at a 2048-token chunk 92k tokens in — and
    // they stay resident across every layer of the forward, so a forward where
    // no layer can consume them is worth not allocating.
    // Whether this forward is the verify span a `kv_checkpoint` armed, and
    // whether its QSA layers take the one-token path row by row
    // (`ops::verify_attn_rows`). Nothing but a verify round forwards the exact
    // span of a pending checkpoint, so a prefill chunk never reads true here.
    let armed_span = seq > 1
        && model
            .qwen4exp
            .as_ref()
            .is_some_and(|parts| parts.armed_for(pos, seq));
    let span_route = verify_span_route(armed_span, seq, verify_attn_open());
    if let Some(route) = span_route {
        crate::ops::count_verify_span(route);
    }
    let verify_rows = span_route == Some(crate::ops::VerifySpanRoute::Rows);
    let full_mask = if seq > 1 && !verify_rows {
        let parts = model
            .qwen4exp
            .as_ref()
            .context("run_stack_hc on a model with no qwen4exp parts")?;
        let mut n_head = None;
        let mut budgets = Vec::new();
        for il in 0..model.cfg.n_layer {
            if !model.cfg.is_full_attn(il) {
                continue;
            }
            n_head = n_head.or_else(|| Some(model.cfg.n_head(il)));
            // Keyed on the PAIR, which is what the layer's own selection below
            // is keyed on: a layer holding an indexer without its cache runs
            // dense and reads the mask. The two are built together, so the
            // difference is unreachable — and it is the difference between a
            // mask and no mask at all, which would let a query see its future
            // with nothing to raise.
            let selects = parts.layers[il]
                .indexer
                .as_ref()
                .zip(parts.layers[il].indexer_cache.as_ref());
            budgets.push(selects.map(|(idx, _)| idx.budget()));
        }
        match n_head.filter(|_| causal_mask_has_reader(budgets, pos, seq)) {
            Some(n) => model.build_prefill_mask(n, seq, pos)?,
            None => None,
        }
    } else {
        None
    };

    // A write-back onto the carrier and the read of the gate that takes the
    // carrier next: `(mixed, inject)`, with `stream` left holding the written
    // carrier. One dispatch for the write and that gate's norm where the gate
    // folds them (`HcRead::write_read`, prefill), and otherwise two launches,
    // each in its own profile stage. `stream` is the current carrier at every
    // statement outside this macro; nothing is deferred.
    macro_rules! write_read {
        ($gate:expr, $write_stage:expr, $read_stage:expr, $out:expr, $strength:expr) => {{
            let gate: &super::hc::HcRead = $gate;
            if gate.folds_write(&stream, &$out, &$strength) {
                let (written, x, inject) =
                    stage!($read_stage, gate.write_read(stream, $out, $strength)?);
                stream = written;
                (x, inject)
            } else {
                stream = stage!($write_stage, hc_write(&stream, &$out, &$strength)?);
                stage!($read_stage, gate.read(&stream)?)
            }
        }};
    }

    // The attention gate's read for the layer about to run, when the layer
    // before it made that read together with its FFN write-back.
    let mut read_ahead: Option<(Tensor, Option<Tensor>)> = None;
    // The tail mixer's output, read the same way by the last layer.
    let mut tail: Option<Tensor> = None;
    let n_layers = model.layers.len();
    for il in 0..n_layers {
        // Disjoint field borrows: the blocks are read, the caches and the
        // qwen4exp state are written, and the profiler is a third field again.
        let layer = &model.layers[il];
        let cache = &mut model.caches[il];
        let parts = model
            .qwen4exp
            .as_mut()
            .context("run_stack_hc on a model with no qwen4exp parts")?;
        let p = &mut parts.layers[il];

        // PLE injection, onto the carrier and BEFORE the attention gate reads
        // it (qwen4exp.cpp:332-334). Bracketed as `Stage::Ple`, which covers
        // both halves of the hybrid: the host-side n-gram hash and the device
        // work that follows it.
        if let (Some(ple), Some(state)) = (p.ple.as_ref(), p.ple_state.as_mut()) {
            // The addend lands between the write-back and the gate, so the
            // layer before a PLE layer never reads ahead.
            ensure!(
                read_ahead.is_none(),
                "layer {il}'s attention gate was read before its PLE addend landed"
            );
            stream = stage!(Stage::Ple, {
                let addend = ple.forward(&token_ids, &stream, state)?;
                (&stream + &addend)?
            });
        }

        // --- attention half.
        let (x, inject) = match read_ahead.take() {
            Some(read) => read,
            None => stage!(Stage::AttnNorm, p.hc_attn.read(&stream)?),
        };
        let inject = inject.context("the hc_attn gate has no injection head")?;
        tap!("hc_mixed_attn", il, x);

        let out = match &layer.mixer {
            // A short verify span: each row through the layer's one-token
            // path, in order, so row `i` selects and attends over exactly the
            // keys a decode step at `pos + i` would.
            Mixer::Full(block) if verify_rows => {
                crate::ops::count_verify_attn(true);
                let mut rows = Vec::with_capacity(seq);
                for i in 0..seq {
                    let xi = x.narrow(0, i, 1)?.contiguous()?;
                    let qsa = match (p.indexer.as_ref(), p.indexer_cache.as_mut()) {
                        (Some(idx), Some(cache)) => {
                            Some(stage!(Stage::QsaSelect, idx.select(&xi, cache, pos + i)?))
                        }
                        _ => None,
                    };
                    rows.push(stage!(
                        Stage::MixerFullAttn,
                        block.forward(&xi, cache, pos + i, None, qsa.as_ref())?
                    ));
                }
                stage!(Stage::MixerFullAttn, Tensor::cat(&rows, 0)?)
            }
            Mixer::Full(block) => {
                if armed_span {
                    crate::ops::count_verify_attn(false);
                }
                // Selection first: it appends this chunk's raw indexer keys, so
                // it must run at the same `pos` the K/V append below does.
                let qsa = match (p.indexer.as_ref(), p.indexer_cache.as_mut()) {
                    (Some(idx), Some(cache)) => {
                        Some(stage!(Stage::QsaSelect, idx.select(&x, cache, pos)?))
                    }
                    _ => None,
                };
                stage!(
                    Stage::MixerFullAttn,
                    block.forward(&x, cache, pos, full_mask.as_ref(), qsa.as_ref())?
                )
            }
            Mixer::Linear(block) => stage!(Stage::MixerDelta, block.forward(&x, cache)?),
            Mixer::Flint(_) => bail!(
                "layer {il} carries Flint attention, but this is the qwen4exp graph; this model \
                 was assembled from the wrong architecture arm"
            ),
        };
        tap!("attn_o_proj", il, out);
        // --- FFN half, its gate reading the attention write-back.
        let (x, inject) = write_read!(&p.hc_ffn, Stage::ResidualAttn, Stage::FfnNorm, out, inject);
        let inject = inject.context("the hc_ffn gate has no injection head")?;
        tap!("hc_mixed_ffn", il, x);

        let out = match &layer.ffn {
            Ffn::Moe(moe) => stage!(Stage::Ffn, moe.forward(&x)?),
            Ffn::Dense(_) => bail!(
                "layer {il} carries a dense FFN, but every qwen4exp layer is MoE; this model \
                 was assembled from the wrong architecture arm"
            ),
        };
        tap!("ffn_out", il, out);
        // The FFN write-back, together with the read of whichever gate takes
        // the carrier next: the next layer's attention gate, or the tail
        // mixer after the last layer. A PLE layer's addend comes between the
        // two, so ahead of one the write stands alone.
        if il + 1 == n_layers {
            let (h, strengths) = write_read!(
                &parts.output_hc,
                Stage::ResidualFfn,
                Stage::FinalNorm,
                out,
                inject
            );
            ensure!(strengths.is_none(), "the tail mixer has an injection head");
            tail = Some(h);
        } else if parts.layers[il + 1].ple.is_some() && parts.layers[il + 1].ple_state.is_some() {
            stream = stage!(Stage::ResidualFfn, hc_write(&stream, &out, &inject)?);
        } else {
            read_ahead = Some(write_read!(
                &parts.layers[il + 1].hc_attn,
                Stage::ResidualFfn,
                Stage::AttnNorm,
                out,
                inject
            ));
        }
        // Deliberately NOT named `l_out`: the trunk's `l_out` is a
        // `hidden`-wide residual and this is the `hc_count * hidden` carrier, so
        // sharing the name would hand the parity harness two tensors of
        // different width under one key. `attn_o_proj` and `ffn_out` above DO
        // keep their trunk names — those are the block outputs, and they mean
        // exactly what they mean on qwen35.
        tap!("hc_carrier", il, stream);
    }

    // The pre-tail carrier, the analogue of the trunk's pre-final-norm residual.
    if model.tap_enabled {
        taps.push(("h_nextn".to_string(), stream.clone()));
    }
    // What the MTP head reads as `h` (qwen4exp.cpp:565-568): this carrier, not
    // the tail mixer's output below.
    if model.keep_carrier {
        model.carrier = Some(stream.clone());
    }

    // The tail mixer replaces `output_norm`: same read path, no injection
    // head. [seq, hidden]. The last layer read it with its write-back; a
    // stack with no layers reads the seed.
    let h = match tail {
        Some(h) => h,
        None => stage!(
            Stage::FinalNorm,
            model
                .qwen4exp
                .as_ref()
                .context("run_stack_hc on a model with no qwen4exp parts")?
                .output_hc
                .mix(&stream)?
        ),
    };

    // The lm head's input, and therefore what `post_norm_hidden` means here:
    // there is no `output_norm` on this architecture, the tail mixer is it.
    if model.keep_post_norm {
        model.post_norm_hidden = Some(h.clone());
    }
    Ok((h, taps, Vec::new()))
}

/// Whether a forward of `seq` rows at `pos` is the span a pending checkpoint
/// `(len0, span)` was armed for. Exact on both ends: a prefill chunk that
/// merely starts where a checkpoint did is not a verify round.
fn span_is_armed(pending: Option<(usize, usize)>, pos: usize, seq: usize) -> bool {
    pending == Some((pos, seq))
}

/// Which route a forward's QSA layers take. Row by row on the one-token path
/// (`Rows`) is only for an armed span of 2 to
/// [`crate::ops::VERIFY_ATTN_ROWS_MAX`] rows, and only with the route open.
/// One row is a decode step already, and a longer span is cheaper per row on
/// the multi-row route.
///
/// The other answers say why a span stays on the multi-row route: `None` for a
/// forward that is not an armed span of at least two rows, `Wide` for one past
/// the maximum whatever `open` says, `Closed` for one the closed switch keeps
/// there, `Rows` for the row route.
fn verify_span_route(
    armed_span: bool,
    seq: usize,
    open: bool,
) -> Option<crate::ops::VerifySpanRoute> {
    use crate::ops::VerifySpanRoute;
    if !armed_span || seq < 2 {
        None
    } else if seq > crate::ops::VERIFY_ATTN_ROWS_MAX {
        Some(VerifySpanRoute::Wide)
    } else if !open {
        Some(VerifySpanRoute::Closed)
    } else {
        Some(VerifySpanRoute::Rows)
    }
}

/// Whether the row route is open: [`crate::ops::verify_attn_rows`], which a
/// test can close on its own thread without touching the process environment.
fn verify_attn_open() -> bool {
    #[cfg(test)]
    if CLOSE_VERIFY_ATTN_ROWS.with(std::cell::Cell::get) {
        return false;
    }
    crate::ops::verify_attn_rows()
}

#[cfg(test)]
thread_local! {
    /// The calling thread's stand-in for `XWEN_VERIFY_ATTN_CLASSIC`.
    static CLOSE_VERIFY_ATTN_ROWS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The row-by-row verify route opens for nothing but a short span forwarded
    /// under the checkpoint armed for exactly it, so no prefill chunk and no
    /// decode step can change route.
    #[test]
    fn only_a_short_armed_span_takes_the_row_route() {
        let max = crate::ops::VERIFY_ATTN_ROWS_MAX;
        // The span a checkpoint names, and nothing that only overlaps it.
        assert!(span_is_armed(Some((600, 3)), 600, 3));
        assert!(!span_is_armed(None, 600, 3));
        assert!(!span_is_armed(Some((600, 3)), 600, 2));
        assert!(!span_is_armed(Some((600, 3)), 600, 2048));
        assert!(!span_is_armed(Some((600, 3)), 601, 3));
        assert!(!span_is_armed(Some((600, 3)), 0, 3));

        use crate::ops::VerifySpanRoute::{Closed, Rows, Wide};
        for seq in 0..=2 * max {
            let (open, closed) = match seq {
                0 | 1 => (None, None),
                s if s <= max => (Some(Rows), Some(Closed)),
                _ => (Some(Wide), Some(Wide)),
            };
            assert_eq!(verify_span_route(true, seq, true), open, "{seq} rows");
            // The closed switch moves only the spans the row route would take.
            assert_eq!(
                verify_span_route(true, seq, false),
                closed,
                "{seq} rows closed"
            );
            // Not armed: no route to count, at any width.
            assert_eq!(
                verify_span_route(false, seq, true),
                None,
                "{seq} rows unarmed"
            );
            assert_eq!(
                verify_span_route(false, seq, false),
                None,
                "{seq} rows unarmed"
            );
        }
    }
    use crate::checkpoint::CheckpointSource;
    use crate::gguf::metal_device;
    use crate::ops::ExpertRunner;
    use crate::qwen4exp::tiny_gguf::{TinyGeometry, write_tiny_qwen4exp};
    use std::path::PathBuf;

    /// The tiny fixture needs a Metal device: the PLE table is read from the
    /// GGUF MAPPING rather than uploaded (D17), and `gguf::open` only builds a
    /// mapping on Metal. A machine without one skips rather than fails — the
    /// design target is this machine.
    fn device_or_skip(what: &str) -> Option<Device> {
        match metal_device() {
            Ok(d) => Some(d),
            Err(e) => {
                eprintln!("skipping {what}: no Metal device ({e})");
                None
            }
        }
    }

    /// A fresh directory per test, so one test's fixture never shadows another's.
    fn fixture_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("xwen_stack_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// Which synthetic file a test runs against.
    ///
    /// `Exact` stores every tensor F32, so the fixture introduces no rounding of
    /// its own and a failure is the graph's. `Mixed` stores the REAL file's
    /// dtype spread — BF16 indexer projections, Q8_0 planes, Q4_K/Q5_K experts,
    /// Q5_1 and Q8_0 `down_exps`, and the IQ4_NL PLE table that candle cannot
    /// name at all. The graph tests below run on both, because every one of
    /// those is a separate load-time dispatch arm and the exact fixture reaches
    /// none of them.
    #[derive(Clone, Copy, Debug)]
    enum Fixture {
        Exact,
        Mixed,
    }

    impl Fixture {
        fn label(self) -> &'static str {
            match self {
                Fixture::Exact => "f32",
                Fixture::Mixed => "mixed",
            }
        }
    }

    /// Build the tiny qwen4exp model, at `max_ctx` positions.
    fn tiny_model(tag: &str, device: &Device, max_ctx: usize) -> (XwenModel, PathBuf) {
        tiny_model_of(Fixture::Exact, tag, device, max_ctx)
    }

    fn tiny_model_of(
        fixture: Fixture,
        tag: &str,
        device: &Device,
        max_ctx: usize,
    ) -> (XwenModel, PathBuf) {
        tiny_model_layers(fixture, 4, tag, device, max_ctx)
    }

    /// [`tiny_model_of`] at `n_layer` layers, QSA at every fourth: at 8 the
    /// first QSA layer (index 3) feeds four more layers and the second QSA
    /// layer's cache, so what its attention returns for a row reaches state a
    /// later forward reads. At 4 it reaches only the logits.
    fn tiny_model_layers(
        fixture: Fixture,
        n_layer: usize,
        tag: &str,
        device: &Device,
        max_ctx: usize,
    ) -> (XwenModel, PathBuf) {
        let dir = fixture_dir(&format!("{tag}_{}_{n_layer}", fixture.label()));
        let path = dir.join("tiny-qwen4exp.gguf");
        match fixture {
            Fixture::Exact => write_tiny_qwen4exp(
                &path,
                &TinyGeometry {
                    n_layer,
                    ..TinyGeometry::default()
                },
            )
            .unwrap(),
            // The quantizable geometry, not the default: ggml quantizes along
            // the row, so every quantized plane's row has to be a whole number
            // of blocks (see `TinyGeometry::quantizable`).
            Fixture::Mixed => {
                super::super::tiny_gguf::write_tiny_qwen4exp_mixed(
                    &path,
                    &TinyGeometry {
                        n_layer,
                        ..TinyGeometry::quantizable()
                    },
                )
                .unwrap();
            }
        }
        let gguf = crate::gguf::open(&path, device).unwrap();
        let model = XwenModel::load(
            CheckpointSource::Gguf(gguf),
            ExpertRunner::Reference,
            max_ctx,
        )
        .unwrap();
        (model, dir)
    }

    fn ids(device: &Device, tokens: &[u32]) -> Tensor {
        Tensor::new(tokens, device).unwrap()
    }

    fn host(t: &Tensor) -> Vec<f32> {
        t.flatten_all().unwrap().to_vec1::<f32>().unwrap()
    }

    /// Relative L2 distance, the measure the parity harness grades with.
    fn rel_l2(got: &[f32], want: &[f32]) -> f64 {
        assert_eq!(got.len(), want.len());
        let (mut num, mut den) = (0f64, 0f64);
        for (g, w) in got.iter().zip(want) {
            num += (*g as f64 - *w as f64).powi(2);
            den += (*w as f64).powi(2);
        }
        (num / den.max(1e-30)).sqrt()
    }

    /// The 15 ids both chunking tests run, including the PLE segment separator
    /// (id 3, the fixture's `ple.eos_token_id`) in the middle: the n-gram window
    /// must not reach across it, and a chunk boundary must not change where it
    /// stops.
    const SEQ: [u32; 15] = [7, 91, 12, 200, 3, 44, 44, 8, 130, 17, 3, 61, 5, 249, 33];

    /// A 12-token prefill plus three decode steps against a single 15-token
    /// prefill, measured with the QSA indexers live and again with them removed.
    ///
    /// Every piece of per-sequence state has to be right for the two to agree:
    /// the PLE conv window and its two-token n-gram history carry across the
    /// boundary, the DeltaNet recurrent state advances token by token, and the
    /// QSA indexer cuts its key blocks from the SEQUENCE rather than the chunk
    /// (15 tokens over a budget of 8 means selection is really running, not
    /// degenerating to dense).
    ///
    /// Agreement here is NUMERIC, not bitwise, and the floor is the trunk's,
    /// not this graph's: prefill and decode take different attention projection
    /// routes (a batched f16 mm against a decode gemv), so the K/V rows they
    /// round into the f16 cache differ in low bits — the same cross-partition
    /// caveat [`XwenModel::kv_rollback`] documents. That floor is what the
    /// forced-dense arm measures, which is why the tolerance is compared
    /// against a control rather than picked: under `XWEN_ATTN_F32`, which pins
    /// one weight representation across both routes, both arms drop to ~3e-5.
    #[test]
    fn chunked_prefill_and_decode_match_a_single_prefill() {
        let Some(device) = device_or_skip("chunked_prefill_and_decode_match_a_single_prefill")
        else {
            return;
        };

        // `dense` removes the indexers, so the arm exercises the identical
        // graph with plain causal attention.
        let split = |fixture: Fixture, tag: &str, dense: bool| -> f64 {
            let (mut one_shot, dir_a) = tiny_model_of(fixture, tag, &device, 128);
            let (mut chunked, dir_b) = tiny_model_of(fixture, &format!("{tag}_b"), &device, 128);
            if dense {
                one_shot.qwen4exp.as_mut().unwrap().force_dense_qsa();
                chunked.qwen4exp.as_mut().unwrap().force_dense_qsa();
            }
            let want = host(&one_shot.forward(&ids(&device, &SEQ), 0).unwrap());

            chunked.forward(&ids(&device, &SEQ[..12]), 0).unwrap();
            let mut got = Vec::new();
            for (i, &tok) in SEQ[12..].iter().enumerate() {
                got = host(&chunked.forward(&ids(&device, &[tok]), 12 + i).unwrap());
            }
            let _ = std::fs::remove_dir_all(&dir_a);
            let _ = std::fs::remove_dir_all(&dir_b);
            rel_l2(&got, &want)
        };

        // Run on both fixtures: the mixed one is the only thing in the suite
        // that puts a BF16 indexer projection, a Q4_K expert or an IQ4_NL PLE
        // table through a whole forward.
        for fixture in [Fixture::Exact, Fixture::Mixed] {
            let qsa = split(fixture, "chunk_qsa", false);
            let dense = split(fixture, "chunk_dense", true);
            assert_chunking_agrees(fixture, qsa, dense);
        }
    }

    /// The tensor layout ggml-org's Qwen4-35B-A3B file uses (`attn_qkv_gate`,
    /// `ssm_beta_alpha`, `hc_*_down_inject`, each `[a | b]`) computes exactly
    /// what the separate layout computes: the two fixtures hold byte-identical
    /// weights, so the logits agree to the bit, through a prefill and through
    /// single-token decode.
    ///
    /// Bitwise is the bar because it is the claim: the split hands every
    /// loader the same bytes under the names it already asks for. A half taken
    /// from the wrong end, or a split one row off, is a model that runs and is
    /// wrong, and no tolerance would be tight enough to mean anything on
    /// random weights. The fixture is also the only thing in the suite that
    /// runs this file's dtype spread: Q8_0 routed experts, BF16 `hc_ffn` and
    /// tail gates, a quantized injection head.
    #[test]
    fn the_merged_tensor_layout_computes_what_the_separate_one_does() {
        use crate::qwen4exp::tiny_gguf::{Layout, write_tiny_qwen4exp_qwen4};
        let Some(device) = device_or_skip("the_merged_tensor_layout") else {
            return;
        };
        let run = |layout: Layout, tag: &str| -> (Vec<f32>, Vec<Vec<f32>>, usize) {
            let dir = fixture_dir(tag);
            let path = dir.join("tiny-qwen4.gguf");
            write_tiny_qwen4exp_qwen4(&path, &TinyGeometry::quantizable(), layout).unwrap();
            let gguf = crate::gguf::open(&path, &device).unwrap();
            let merged = gguf.merged_tensors().len();
            let mut model =
                XwenModel::load(CheckpointSource::Gguf(gguf), ExpertRunner::Reference, 128)
                    .unwrap();
            let prefill = host(&model.forward(&ids(&device, &SEQ[..12]), 0).unwrap());
            let decode = decode_from(&mut model, &device, 12, &SEQ[12..]);
            let _ = std::fs::remove_dir_all(&dir);
            (prefill, decode, merged)
        };
        let (want_prefill, want_decode, none) = run(Layout::Separate, "layout_separate");
        let (got_prefill, got_decode, merged) = run(Layout::Merged, "layout_merged");
        assert_eq!(none, 0);
        // Three DeltaNet layers carry four merged tensors each, the one
        // full-attention layer its two hyper-connection pairs.
        assert_eq!(merged, 3 * 4 + 2);
        assert!(want_prefill.iter().all(|v| v.is_finite()));
        assert_eq!(got_prefill, want_prefill, "prefill logits");
        assert_eq!(got_decode, want_decode, "decode logits");
    }

    /// A multi-row prefill is chunk-invariant to the bit on this graph: the
    /// last row's logits after 192 tokens are the same whether they arrive
    /// in one forward or in two or three, on both fixtures. Every chunk here
    /// is wide enough to take the batched kernels, which is what separates
    /// this from the decode comparison above and why it can be exact. It is
    /// the property a wider prefill chunk rests on.
    #[test]
    fn a_prefill_split_into_wide_chunks_matches_one_chunk() {
        let Some(device) = device_or_skip("a_prefill_split_into_wide_chunks_matches_one_chunk")
        else {
            return;
        };
        let mut s = 0x9e3779b97f4a7c15u64;
        let seq: Vec<u32> = (0..192)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s % 256) as u32
            })
            .collect();
        for fixture in [Fixture::Exact, Fixture::Mixed] {
            let run = |tag: &str, widths: &[usize]| -> Vec<f32> {
                let (mut model, dir) = tiny_model_of(fixture, tag, &device, 512);
                let (mut pos, mut out) = (0usize, Vec::new());
                for &w in widths {
                    out = host(
                        &model
                            .forward(&ids(&device, &seq[pos..pos + w]), pos)
                            .unwrap(),
                    );
                    pos += w;
                }
                let _ = std::fs::remove_dir_all(&dir);
                out
            };
            let want = run("wide_one", &[192]);
            assert!(want.iter().all(|v| v.is_finite()));
            for (i, widths) in [&[96usize, 96][..], &[64, 128], &[128, 64], &[48, 48, 96]]
                .iter()
                .enumerate()
            {
                let got = run(&format!("wide_split_{i}"), widths);
                let same = got
                    .iter()
                    .zip(&want)
                    .all(|(a, b)| a.to_bits() == b.to_bits());
                assert!(
                    same,
                    "{} {widths:?}: chunked prefill differs from one chunk, rel_l2 {:e}",
                    fixture.label(),
                    rel_l2(&got, &want)
                );
            }
            // The comparison has teeth: the same last chunk on an empty cache
            // answers differently, so the earlier chunks' state is what the
            // equal logits carry.
            let (mut cold, dir) = tiny_model_of(fixture, "wide_cold", &device, 512);
            let alone = host(&cold.forward(&ids(&device, &seq[96..]), 0).unwrap());
            let _ = std::fs::remove_dir_all(&dir);
            assert!(rel_l2(&alone, &want) > 1e-3, "{}", fixture.label());
        }
    }

    /// The two bounds `chunked_prefill_and_decode_match_a_single_prefill`
    /// applies, factored out so both fixtures are graded by exactly the same
    /// rule rather than by two copies of it that could drift.
    fn assert_chunking_agrees(fixture: Fixture, qsa: f64, dense: f64) {
        let what = fixture.label();
        // The absolute bound: an order of magnitude above the measured floor,
        // and far below anything a wrong carried state produces (a dropped PLE
        // history or a chunk-local block cut moves this into the 1e-1 range).
        assert!(
            qsa < 2e-3,
            "{what}: chunked decode diverged from one-shot prefill: rel_l2 {qsa}"
        );
        // The claim that is actually about this graph: running the sparse
        // overlay across a chunk boundary costs nothing over running dense
        // attention across the same boundary — i.e. the two partitions select
        // the same blocks.
        assert!(
            qsa <= dense * 1.5,
            "{what}: the QSA overlay chunked worse than dense attention did \
             (qsa {qsa} vs dense {dense}): the two partitions are selecting \
             different key blocks"
        );
    }

    /// A rejected speculative span leaves no trace: checkpoint, decode two
    /// tokens, roll back to zero committed, decode the same two again, and the
    /// logits are the ones the first attempt produced.
    ///
    /// The qwen4exp-only state is what this pins — the QSA raw-key caches roll
    /// back by truncation and the PLE conv window and token history by an exact
    /// clone, both driven from `kv_checkpoint`/`kv_rollback` alongside the KV
    /// caches (D15).
    #[test]
    fn checkpoint_and_rollback_reproduce_the_rolled_back_decode() {
        let Some(device) =
            device_or_skip("checkpoint_and_rollback_reproduce_the_rolled_back_decode")
        else {
            return;
        };
        for fixture in [Fixture::Exact, Fixture::Mixed] {
            let what = fixture.label();
            let (mut model, dir) = tiny_model_of(fixture, "rollback", &device, 128);

            model.forward(&ids(&device, &SEQ[..10]), 0).unwrap();

            let mut first = Vec::new();
            let ckpt = model.kv_checkpoint(2).unwrap();
            for (i, &tok) in SEQ[10..12].iter().enumerate() {
                first = host(&model.forward(&ids(&device, &[tok]), 10 + i).unwrap());
            }
            model.kv_rollback(&ckpt, 0).unwrap();
            assert_eq!(
                model.cache_len(),
                10,
                "{what}: rollback did not restore the length"
            );

            let mut second = Vec::new();
            for (i, &tok) in SEQ[10..12].iter().enumerate() {
                second = host(&model.forward(&ids(&device, &[tok]), 10 + i).unwrap());
            }
            assert_eq!(
                first, second,
                "{what}: a rolled-back span replayed to different logits"
            );

            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    /// A PARTIAL accept is the ordinary case, not the edge one: every
    /// speculative round keeps at least one token, so `commit > 0` is what a
    /// generation actually runs. Every piece of qwen4exp state has to land on
    /// the accepted prefix — the QSA raw-key caches, and the PLE conv window and
    /// n-gram history, which rewind through a per-token trail rather than to the
    /// checkpoint.
    ///
    /// Graded against the straight line: decode `span` tokens under a
    /// checkpoint, roll back to `commit`, and the next token's logits must be
    /// the ones a run that only ever decoded those `commit` tokens produces.
    /// A state that rewound too far does not error anywhere — it just keeps
    /// conditioning on a history that never happened, for the rest of the
    /// generation — so this comparison is the only thing that sees it.
    #[test]
    fn a_partial_commit_leaves_every_state_on_the_accepted_prefix() {
        let Some(device) =
            device_or_skip("a_partial_commit_leaves_every_state_on_the_accepted_prefix")
        else {
            return;
        };

        let base = 10usize;
        let span = 3usize;
        // The token decoded AFTER the rollback. Its logits depend on every
        // carried state, which is what makes them the probe.
        let probe = SEQ[14];

        for commit in 0..=span {
            // Straight line: prefill, decode only the accepted tokens, probe.
            let (mut want_model, dir_a) = tiny_model("commit_want", &device, 128);
            want_model.forward(&ids(&device, &SEQ[..base]), 0).unwrap();
            for (i, &tok) in SEQ[base..base + commit].iter().enumerate() {
                want_model.forward(&ids(&device, &[tok]), base + i).unwrap();
            }
            let want = host(
                &want_model
                    .forward(&ids(&device, &[probe]), base + commit)
                    .unwrap(),
            );

            // Speculative: prefill, checkpoint, decode the whole span, roll back
            // to `commit`, probe.
            let (mut got_model, dir_b) = tiny_model("commit_got", &device, 128);
            got_model.forward(&ids(&device, &SEQ[..base]), 0).unwrap();
            let ckpt = got_model.kv_checkpoint(span).unwrap();
            for (i, &tok) in SEQ[base..base + span].iter().enumerate() {
                got_model.forward(&ids(&device, &[tok]), base + i).unwrap();
            }
            got_model.kv_rollback(&ckpt, commit).unwrap();
            assert_eq!(
                got_model.cache_len(),
                base + commit,
                "commit {commit}: rollback did not restore the length"
            );
            let got = host(
                &got_model
                    .forward(&ids(&device, &[probe]), base + commit)
                    .unwrap(),
            );

            // Bitwise: both sides reach the probe by the same one-token decode
            // route over states that were written by the same one-token decodes,
            // so there is no cross-partition rounding to allow for here.
            assert_eq!(got, want, "commit {commit}: the probe token's logits");

            let _ = std::fs::remove_dir_all(&dir_a);
            let _ = std::fs::remove_dir_all(&dir_b);
        }
    }

    /// The model the rollback tests below run: eight layers, so the first QSA
    /// layer's output for a verify row reaches the DeltaNet states, the gates
    /// and the second QSA layer's cache that a probe after the rollback reads.
    fn rollback_model(fixture: Fixture, tag: &str, device: &Device) -> (XwenModel, PathBuf) {
        tiny_model_layers(fixture, 8, tag, device, 128)
    }

    /// What a drafted round does to the caches: checkpoint, ONE batched forward
    /// over the whole span, roll back to the accepted prefix. Probed with the
    /// next two tokens' logits, which read every carried state. `closed` keeps
    /// the span's QSA layers on the multi-row route, as
    /// `XWEN_VERIFY_ATTN_CLASSIC` does; the span routes this thread counted
    /// during the forward come back beside the probe.
    fn probe_after_batched_verify(
        fixture: Fixture,
        device: &Device,
        base: usize,
        span: usize,
        commit: usize,
        closed: bool,
    ) -> (Vec<f32>, crate::ops::VerifySpanRoutes) {
        let (mut model, dir) = rollback_model(fixture, "verify_got", device);
        model.forward(&ids(device, &LONG[..base]), 0).unwrap();
        let ckpt = model.kv_checkpoint(span).unwrap();
        let before = crate::ops::thread_verify_span_routes();
        {
            let _closed = closed.then(RowsClosed::new);
            model
                .forward_all_logits(&ids(device, &LONG[base..base + span]), base)
                .unwrap();
        }
        let after = crate::ops::thread_verify_span_routes();
        model.kv_rollback(&ckpt, commit).unwrap();
        assert_eq!(model.cache_len(), base + commit);
        let out = probe(&mut model, device, base + commit);
        let _ = std::fs::remove_dir_all(&dir);
        let moved = crate::ops::VerifySpanRoutes {
            rows: after.rows - before.rows,
            wide: after.wide - before.wide,
            closed: after.closed - before.closed,
        };
        (out, moved)
    }

    /// The logits of the two tokens after `pos`, decoded one at a time.
    fn probe(model: &mut XwenModel, device: &Device, pos: usize) -> Vec<f32> {
        let mut out = host(
            &model
                .forward(&ids(device, &LONG[pos..pos + 1]), pos)
                .unwrap(),
        );
        out.extend(host(
            &model
                .forward(&ids(device, &LONG[pos + 1..pos + 2]), pos + 1)
                .unwrap(),
        ));
        out
    }

    /// A batched verify forward followed by a partial commit leaves every
    /// state where a run that only ever saw the accepted tokens leaves it, for
    /// every span a draft chain produces and every prefix of it: spans of 2 to
    /// 5 rows on the row route, and a span of 9, past
    /// [`crate::ops::VERIFY_ATTN_ROWS_MAX`], on the multi-row route.
    ///
    /// The rollback restores exactly what the span's own forward wrote, so
    /// the two ends are bitwise against a straight line that ran the same
    /// route: nothing kept is the run that never forwarded the span, and
    /// everything kept is the run that forwarded it with no checkpoint, which
    /// takes the multi-row route. A full accept is therefore graded bitwise on
    /// the multi-row route (the 9-row span, and the shorter ones with the row
    /// route closed) and to the bound below on the row route, whose rows round
    /// otherwise. In between the straight lines are a batch of the accepted
    /// tokens alone and their one-token decode, and neither is bitwise, because
    /// a row's rounding depends on how many rows its batch holds and a decode
    /// step runs other kernels. Those are held to the chunking bound, which a
    /// state rewound one token too far or too short misses by orders of
    /// magnitude (asserted on the last line).
    #[test]
    fn a_batched_verify_rolls_back_to_every_accepted_prefix() {
        let Some(device) = device_or_skip("a_batched_verify_rolls_back_to_every_accepted_prefix")
        else {
            return;
        };
        let base = 8usize;
        let routes =
            |rows: u64, wide: u64, closed: u64| crate::ops::VerifySpanRoutes { rows, wide, closed };
        for fixture in [Fixture::Exact, Fixture::Mixed] {
            let what = fixture.label();
            for span in [2usize, 3, 4, 5, 9] {
                let on_rows = span <= crate::ops::VERIFY_ATTN_ROWS_MAX;
                let commits: Vec<usize> = if on_rows {
                    (0..=span).collect()
                } else {
                    vec![0, 1, span / 2, span - 1, span]
                };
                for commit in commits {
                    let (got, moved) =
                        probe_after_batched_verify(fixture, &device, base, span, commit, false);
                    let want_moved = if on_rows {
                        routes(1, 0, 0)
                    } else {
                        routes(0, 1, 0)
                    };
                    assert_eq!(moved, want_moved, "{what}: span {span}: the route counted");

                    let (mut batch, dir_a) = rollback_model(fixture, "verify_batch", &device);
                    batch.forward(&ids(&device, &LONG[..base]), 0).unwrap();
                    if commit > 0 {
                        batch
                            .forward_all_logits(&ids(&device, &LONG[base..base + commit]), base)
                            .unwrap();
                    }
                    let want_batch = probe(&mut batch, &device, base + commit);
                    let _ = std::fs::remove_dir_all(&dir_a);

                    let (mut plain, dir_b) = rollback_model(fixture, "verify_plain", &device);
                    plain.forward(&ids(&device, &LONG[..base]), 0).unwrap();
                    for (i, &tok) in LONG[base..base + commit].iter().enumerate() {
                        plain.forward(&ids(&device, &[tok]), base + i).unwrap();
                    }
                    let want_plain = probe(&mut plain, &device, base + commit);
                    let _ = std::fs::remove_dir_all(&dir_b);

                    assert!(got.iter().all(|v| v.is_finite()));
                    if commit == 0 {
                        assert!(
                            got == want_plain,
                            "{what}: span {span}: a fully rejected span left a trace"
                        );
                    }
                    if commit == span {
                        // The unarmed straight line runs the multi-row route,
                        // so the armed run is graded on the same one.
                        let same_route = if on_rows {
                            let (closed, moved) = probe_after_batched_verify(
                                fixture, &device, base, span, span, true,
                            );
                            assert_eq!(
                                moved,
                                routes(0, 0, 1),
                                "{what}: span {span}: the closed route counted"
                            );
                            closed
                        } else {
                            got.clone()
                        };
                        assert!(
                            same_route == want_batch,
                            "{what}: span {span}: a fully accepted span differs from the \
                             same forward with no checkpoint"
                        );
                    }
                    // The chunking bound for a span of at most 8 rows. A 9-row
                    // span's own forward is past the 8-row ceiling of the
                    // small-batch projections (`ops::MV_EXT_MAX_SEQ`, and the
                    // Q8_0 decode representation in attention.rs), so the rows
                    // it keeps round further from either straight line. Read
                    // 2026-12-12: at most 5.7e-5 (f32) and 1.3e-4 (mixed) over
                    // spans 2 to 5, and 1.6e-3 and 2.0e-3 over the 9-row span.
                    let bound = if on_rows { 2e-3 } else { 5e-3 };
                    for (line, want) in
                        [("a batch", &want_batch), ("one-token decode", &want_plain)]
                    {
                        let e = rel_l2(&got, want);
                        assert!(
                            e < bound,
                            "{what}: span {span} commit {commit}: the probe after a rollback \
                             is {e} from {line} of the accepted tokens (bound {bound})"
                        );
                    }
                    // The bracket: the same probe tokens over a state one token
                    // short of the accepted prefix. Read 2026-12-12: 1.23 to
                    // 1.45 on every span and fixture.
                    if commit > 0 {
                        let (mut shifted, dir_c) = rollback_model(fixture, "verify_short", &device);
                        shifted.forward(&ids(&device, &LONG[..base]), 0).unwrap();
                        for (i, &tok) in LONG[base..base + commit - 1].iter().enumerate() {
                            shifted.forward(&ids(&device, &[tok]), base + i).unwrap();
                        }
                        // Probed with the tokens the full prefix is probed with,
                        // one position early.
                        let mut wrong = host(
                            &shifted
                                .forward(
                                    &ids(&device, &LONG[base + commit..base + commit + 1]),
                                    base + commit - 1,
                                )
                                .unwrap(),
                        );
                        wrong.extend(host(
                            &shifted
                                .forward(
                                    &ids(&device, &LONG[base + commit + 1..base + commit + 2]),
                                    base + commit,
                                )
                                .unwrap(),
                        ));
                        let _ = std::fs::remove_dir_all(&dir_c);
                        let far = rel_l2(&wrong, &want_plain);
                        assert!(
                            far > 2e-2,
                            "{what}: span {span} commit {commit}: a prefix one token short \
                             reads only {far} away, so the bound above proves nothing"
                        );
                    }
                }
            }
        }
    }

    /// A checkpoint is dropped with the cache it was taken on, by a reset and
    /// by a restore, so a later forward of the same span is an ordinary one.
    #[test]
    fn a_checkpoint_does_not_outlive_the_cache_it_was_taken_on() {
        let Some(device) =
            device_or_skip("a_checkpoint_does_not_outlive_the_cache_it_was_taken_on")
        else {
            return;
        };
        let base = 8usize;
        let (mut model, dir) = tiny_model_of(Fixture::Exact, "armed_reset", &device, 128);
        model.forward(&ids(&device, &SEQ[..base]), 0).unwrap();
        let snapshot = model.take_cache_snapshot().unwrap();

        // Abandoned by a reset: the same span forwarded on the new cache is
        // not a verify span.
        model.kv_checkpoint(3).unwrap();
        assert_eq!(model.armed_span(), Some((base, 3)));
        model.reset_cache().unwrap();
        assert_eq!(model.armed_span(), None);

        // Abandoned by a restore.
        model.forward(&ids(&device, &SEQ[..base]), 0).unwrap();
        model.kv_checkpoint(3).unwrap();
        model.restore_cache_snapshot(&snapshot).unwrap();
        assert_eq!(model.armed_span(), None);
        assert_eq!(model.cache_len(), base);

        // The cache is whole after both: a checkpoint, a span and a rollback
        // run as they do on a fresh one.
        let ckpt = model.kv_checkpoint(3).unwrap();
        model
            .forward_all_logits(&ids(&device, &SEQ[base..base + 3]), base)
            .unwrap();
        model.kv_rollback(&ckpt, 2).unwrap();
        assert_eq!(model.cache_len(), base + 2);
        assert_eq!(model.armed_span(), None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Under the row-wise verify arm a span is one-token decode steps, so
    /// everything a round reads or keeps is plain decode's to the bit: the
    /// span's logits row by row, the carrier the draft head syncs from, and
    /// the state after a rollback to any accepted prefix. This is the equality
    /// the drafted-against-plain gate rests on, for any accept length.
    #[test]
    fn a_rowwise_verify_is_plain_decode_to_the_bit() {
        let Some(device) = device_or_skip("a_rowwise_verify_is_plain_decode_to_the_bit") else {
            return;
        };
        let base = 8usize;
        for fixture in [Fixture::Exact, Fixture::Mixed] {
            let what = fixture.label();
            for span in 2..=5usize {
                // Plain decode over the span: each step's logits and carrier.
                let (mut plain, dir) = tiny_model_of(fixture, "rowwise_plain", &device, 128);
                plain.set_keep_carrier(true);
                plain.forward(&ids(&device, &SEQ[..base]), 0).unwrap();
                plain.take_carrier();
                let mut want_logits = Vec::new();
                let mut want_carrier = Vec::new();
                for (i, &tok) in SEQ[base..base + span].iter().enumerate() {
                    want_logits.extend(host(
                        &plain.forward(&ids(&device, &[tok]), base + i).unwrap(),
                    ));
                    want_carrier.extend(host(&plain.take_carrier().unwrap()));
                }
                let _ = std::fs::remove_dir_all(&dir);

                for commit in 0..=span {
                    let (mut model, dir) = tiny_model_of(fixture, "rowwise_got", &device, 128);
                    model.set_verify_rowwise(true);
                    model.set_keep_carrier(true);
                    model.forward(&ids(&device, &SEQ[..base]), 0).unwrap();
                    model.take_carrier();
                    let ckpt = model.kv_checkpoint(span).unwrap();
                    let logits = model
                        .forward_all_logits(&ids(&device, &SEQ[base..base + span]), base)
                        .unwrap();
                    assert_eq!(logits.dims()[0], span);
                    assert!(
                        host(&logits) == want_logits,
                        "{what}: span {span}: a verify row is not the plain step's logits"
                    );
                    let carrier = model.take_carrier().unwrap();
                    assert_eq!(carrier.dims()[0], span);
                    assert!(
                        host(&carrier) == want_carrier,
                        "{what}: span {span}: a verify row's carrier is not the plain step's"
                    );
                    model.kv_rollback(&ckpt, commit).unwrap();
                    assert_eq!(model.cache_len(), base + commit);
                    let got = probe(&mut model, &device, base + commit);
                    let _ = std::fs::remove_dir_all(&dir);

                    let (mut plain, dir) = tiny_model_of(fixture, "rowwise_want", &device, 128);
                    plain.forward(&ids(&device, &SEQ[..base]), 0).unwrap();
                    for (i, &tok) in SEQ[base..base + commit].iter().enumerate() {
                        plain.forward(&ids(&device, &[tok]), base + i).unwrap();
                    }
                    let want = probe(&mut plain, &device, base + commit);
                    let _ = std::fs::remove_dir_all(&dir);
                    assert!(
                        got == want,
                        "{what}: span {span} commit {commit}: the state after a row-wise \
                         verify and rollback is not plain decode's"
                    );
                }
            }
        }
    }

    /// Closes the row route on this thread until dropped.
    struct RowsClosed;

    impl RowsClosed {
        fn new() -> Self {
            CLOSE_VERIFY_ATTN_ROWS.with(|c| c.set(true));
            RowsClosed
        }
    }

    impl Drop for RowsClosed {
        fn drop(&mut self) {
            CLOSE_VERIFY_ATTN_ROWS.with(|c| c.set(false));
        }
    }

    /// [`SEQ`] and five more ids, for a verify span past
    /// [`crate::ops::VERIFY_ATTN_ROWS_MAX`] rows with tokens left to probe.
    const LONG: [u32; 20] = [
        7, 91, 12, 200, 3, 44, 44, 8, 130, 17, 3, 61, 5, 249, 33, 52, 9, 140, 23, 77,
    ];

    /// One verify forward of `tokens` at `base` under a checkpoint armed for
    /// it, from a fresh 8-layer model prefilled with `LONG[..base]`: the
    /// logits per row, and the span routes this thread counted during it.
    fn armed_verify_rows(
        fixture: Fixture,
        device: &Device,
        base: usize,
        tokens: &[u32],
        tag: &str,
    ) -> (Vec<Vec<f32>>, crate::ops::VerifySpanRoutes) {
        let (mut model, dir) = tiny_model_layers(fixture, 8, tag, device, 128);
        model.forward(&ids(device, &LONG[..base]), 0).unwrap();
        let ckpt = model.kv_checkpoint(tokens.len()).unwrap();
        let before = crate::ops::thread_verify_span_routes();
        let logits = model
            .forward_all_logits(&ids(device, tokens), base)
            .unwrap();
        let after = crate::ops::thread_verify_span_routes();
        model.kv_rollback(&ckpt, 0).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        let vocab = logits.dims()[1];
        let rows = host(&logits).chunks(vocab).map(<[f32]>::to_vec).collect();
        let moved = crate::ops::VerifySpanRoutes {
            rows: after.rows - before.rows,
            wide: after.wide - before.wide,
            closed: after.closed - before.closed,
        };
        (rows, moved)
    }

    /// Relative L2 over whole spans of rows, the rows taken in pairs.
    fn span_rel_l2(got: &[Vec<f32>], want: &[Vec<f32>]) -> f64 {
        assert_eq!(got.len(), want.len());
        rel_l2(&got.concat(), &want.concat())
    }

    /// A verify span on the row route is plain decode over the same tokens: row
    /// `i`'s logits are the one-token step's at `pos + i`, to rounding, on a
    /// model whose first QSA layer feeds four more layers and a second QSA
    /// layer. The spans start one token below the indexer's budget of 8, so
    /// every one crosses it and its later rows select.
    ///
    /// Not bitwise: the QSA layers run the decode path given the same input,
    /// but the DeltaNet layers, the gates and the experts run the span as one
    /// multi-row batch, so each row's input to the first QSA layer differs from
    /// the decode step's in low bits. The bar is per fixture, taken from what
    /// the row route reads, and two wrong graphs are asserted outside it: the
    /// span's tokens fed in reverse, and the right rows compared one step
    /// apart. Widths 2 and 8 take the row route and 9 does not, read from the
    /// route counter.
    #[test]
    fn verify_rows_on_the_row_route_are_plain_decode_steps() {
        let Some(device) = device_or_skip("verify_rows_on_the_row_route_are_plain_decode_steps")
        else {
            return;
        };
        let base = 7usize;
        for fixture in [Fixture::Exact, Fixture::Mixed] {
            let what = fixture.label();
            for span in [2usize, 3, 5, 8, 9] {
                let tokens = &LONG[base..base + span];

                let (mut plain, dir) = tiny_model_layers(fixture, 8, "rows_plain", &device, 128);
                plain.forward(&ids(&device, &LONG[..base]), 0).unwrap();
                let want: Vec<Vec<f32>> = tokens
                    .iter()
                    .enumerate()
                    .map(|(i, &tok)| host(&plain.forward(&ids(&device, &[tok]), base + i).unwrap()))
                    .collect();
                let _ = std::fs::remove_dir_all(&dir);

                let (got, moved) = armed_verify_rows(fixture, &device, base, tokens, "rows_got");
                assert!(got.iter().flatten().all(|v| v.is_finite()));
                let on_rows = span <= crate::ops::VERIFY_ATTN_ROWS_MAX;
                let want_moved = crate::ops::VerifySpanRoutes {
                    rows: u64::from(on_rows),
                    wide: u64::from(!on_rows),
                    closed: 0,
                };
                assert_eq!(moved, want_moved, "{what}: span {span}: the route counted");
                // The worst row's distance from its decode step. Read
                // 2026-12-12: on the row route 2.4e-7 to 3.2e-5 (f32) and
                // 9.6e-5 to 2.0e-4 (mixed) over widths 2 to 8; at width 9, on
                // the multi-row route, 1.2e-3 and 2.0e-3 per row (8.1e-4 and
                // 1.3e-3 over the span).
                let worst = got
                    .iter()
                    .zip(&want)
                    .map(|(g, w)| rel_l2(g, w))
                    .fold(0f64, f64::max);
                let bar = match (fixture, on_rows) {
                    (Fixture::Exact, true) => 1e-4,
                    (Fixture::Mixed, true) => 5e-4,
                    // The multi-row kernels round each row unlike a decode
                    // step does, so a wide span is held to a looser bar.
                    (_, false) => 5e-3,
                };
                assert!(
                    worst < bar,
                    "{what}: span {span}: a verify row is {worst} from its decode step (bar {bar})"
                );

                // Wrong graph 1: the span's tokens in reverse, so every row
                // but a middle one reads another token, and that one another
                // history. Read 2026-12-12: 0.69 to 1.26 over the span.
                let reversed: Vec<u32> = tokens.iter().rev().copied().collect();
                let (rev, _) = armed_verify_rows(fixture, &device, base, &reversed, "rows_rev");
                let far_rev = span_rel_l2(&rev, &want);
                // Wrong graph 2: the right rows, each graded against the step
                // after it, as a route that attended one position late would
                // return them. Read 2026-12-12: 1.15 to 1.45.
                let far_shift = span_rel_l2(&got[..span - 1], &want[1..]);
                for (wrong, far) in [("reversed", far_rev), ("shifted", far_shift)] {
                    assert!(
                        far > 20.0 * bar,
                        "{what}: span {span}: the {wrong} span reads only {far} away, \
                         so the bar {bar} proves nothing"
                    );
                }

                // The same span with the route closed: the multi-row route,
                // counted as closed and not as wide. Read 2026-12-12: 4.2e-5 to
                // 5.4e-5 (f32) and 1.1e-4 to 1.6e-4 (mixed) over the span,
                // where the row route reads 2.3e-7 to 2.0e-5 and 7.7e-5 to
                // 1.3e-4.
                if on_rows {
                    let _closed = RowsClosed::new();
                    let (multi, moved) =
                        armed_verify_rows(fixture, &device, base, tokens, "rows_closed");
                    assert_eq!(
                        moved,
                        crate::ops::VerifySpanRoutes {
                            rows: 0,
                            wide: 0,
                            closed: 1
                        },
                        "{what}: span {span}: the closed route counted"
                    );
                    let e = span_rel_l2(&multi, &want);
                    assert!(
                        e < bar,
                        "{what}: span {span}: the closed route is {e} from decode (bar {bar})"
                    );
                }
            }
        }
    }

    /// One checkpoint answers one rollback, and only the rollback it was armed
    /// for. The qwen4exp parts are armed BESIDE the `KvCheckpoint` rather than
    /// inside it (D15), so nothing in the type system pairs them — a caller
    /// holding two checkpoints could roll the KV back against one and these
    /// against the other, and every state would be self-consistently wrong.
    #[test]
    fn a_rollback_is_refused_against_a_checkpoint_it_was_not_armed_for() {
        let Some(device) =
            device_or_skip("a_rollback_is_refused_against_a_checkpoint_it_was_not_armed_for")
        else {
            return;
        };
        let (mut model, dir) = tiny_model("ckpt_pairing", &device, 128);
        model.forward(&ids(&device, &SEQ[..8]), 0).unwrap();

        // Driven directly rather than through `XwenModel::kv_rollback`, because
        // that rolls the KV caches FIRST: by the time these parts saw a
        // mismatched checkpoint the caches would already have acted on it, and
        // the test would be measuring the order of two loops rather than the
        // guard. Both refusals below happen before anything is touched.
        model.qwen4exp.as_mut().unwrap().checkpoint(8, 2).unwrap();
        // Step the reserved span, so the trails can answer a rollback at all and
        // the only thing left to refuse is the checkpoint's identity.
        for (i, &tok) in SEQ[8..10].iter().enumerate() {
            model.forward(&ids(&device, &[tok]), 8 + i).unwrap();
        }
        let parts = model.qwen4exp.as_mut().unwrap();

        // A checkpoint armed at a different length answers nothing.
        let err = parts.rollback(9, 2, 0).unwrap_err().to_string();
        assert!(err.contains("wrong checkpoint"), "{err}");
        let err = parts.rollback(8, 3, 0).unwrap_err().to_string();
        assert!(err.contains("wrong checkpoint"), "{err}");

        // Refusing left it armed, so the right call still works — once.
        parts.rollback(8, 2, 0).unwrap();
        let err = parts.rollback(8, 2, 0).unwrap_err().to_string();
        assert!(err.contains("without a checkpoint"), "{err}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Below the indexer's token budget, sparse attention IS dense attention:
    /// every complete block fits and the incomplete tail is always visible, so
    /// `QsaSelection::Dense` is the answer rather than an approximation of one.
    /// A model with the indexers removed entirely must therefore agree bit for
    /// bit (D16 — and the cheap dev-time equivalence check the port doc names).
    #[test]
    fn below_budget_qsa_is_bit_identical_to_dense_attention() {
        let Some(device) = device_or_skip("below_budget_qsa_is_bit_identical_to_dense_attention")
        else {
            return;
        };

        // The fixture's budget is 8 tokens; 8 is the last length that fits.
        let below = &SEQ[..8];

        for fixture in [Fixture::Exact, Fixture::Mixed] {
            let (mut sparse, dir_a) = tiny_model_of(fixture, "qsa", &device, 128);
            let with_indexer = host(&sparse.forward(&ids(&device, below), 0).unwrap());

            let (mut dense, dir_b) = tiny_model_of(fixture, "dense", &device, 128);
            dense.qwen4exp.as_mut().unwrap().force_dense_qsa();
            let without_indexer = host(&dense.forward(&ids(&device, below), 0).unwrap());

            assert_eq!(
                with_indexer,
                without_indexer,
                "{}: a below-budget QSA prefill differs from the same model with no indexer",
                fixture.label()
            );

            let _ = std::fs::remove_dir_all(&dir_a);
            let _ = std::fs::remove_dir_all(&dir_b);
        }
    }

    /// The real Qwen3.8-Flash-Next file: it loads, reports the geometry the port
    /// doc pins, and prefills to finite logits.
    ///
    /// Opt-in twice over — the checkpoint has to be in the HF cache AND
    /// `XWEN_QWEN4EXP_SMOKE` set — because this machine runs one large model
    /// process at a time (CLAUDE.md, "Operational hazards") and a plain
    /// `cargo test` must not page a 20 GB checkpoint onto the GPU behind
    /// whoever else is using it.
    #[test]
    fn real_flash_next_file_loads_and_prefills() {
        if std::env::var_os("XWEN_QWEN4EXP_SMOKE").is_none() {
            eprintln!(
                "skipping real_flash_next_file_loads_and_prefills: set XWEN_QWEN4EXP_SMOKE to run it"
            );
            return;
        }
        let Some(path) = crate::hub::cached_model(crate::hub::Model::Qwen38FlashNext) else {
            eprintln!(
                "skipping real_flash_next_file_loads_and_prefills: checkpoint not in the HF cache"
            );
            return;
        };
        let Some(device) = device_or_skip("real_flash_next_file_loads_and_prefills") else {
            return;
        };

        let gguf = crate::gguf::open(&path, &device).unwrap();
        let mut model =
            XwenModel::load(CheckpointSource::Gguf(gguf), ExpertRunner::Fused, 8192).unwrap();

        let cfg = model.config();
        assert_eq!(cfg.n_layer, 48);
        assert_eq!(
            (0..cfg.n_layer).filter(|&il| cfg.is_full_attn(il)).count(),
            12,
            "12 of the 48 layers are QSA attention, the rest gated DeltaNet"
        );
        let ple = cfg
            .qwen4exp
            .as_ref()
            .expect("the real file carries a qwen4exp config section")
            .ple
            .as_ref()
            .expect("the real file ships the PLE table");
        assert_eq!(ple.layers.len(), 1, "one PLE layer, 0-based in the GGUF");

        let vocab = cfg.vocab;
        let prompt: Vec<u32> = vec![9707, 11, 1879, 0, 358, 1079, 264, 1273];
        let logits = model.forward(&ids(&device, &prompt), 0).unwrap();
        let logits = host(&logits);
        assert_eq!(logits.len(), vocab);
        assert!(
            logits.iter().all(|v| v.is_finite()),
            "the prefill produced non-finite logits"
        );
        let top = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
            .unwrap();
        assert!(top < vocab, "argmax {top} is outside the vocabulary");
    }

    /// The shipped Qwen4-35B-A3B file is what the registry and the loaders
    /// take it for: the geometry in its metadata, the tensor layout (every
    /// DeltaNet layer's two merged projections and every layer's two merged
    /// hyper-connection pairs, presented as halves), the dtype of each kind of
    /// plane, and a name that identifies it as itself and not as Flash-Next.
    ///
    /// Opened on the CPU device, so nothing is mapped or uploaded: this reads
    /// three headers and runs wherever the checkpoint is cached.
    #[test]
    fn the_real_qwen4_file_is_laid_out_as_the_loaders_expect() {
        use crate::gguf::{RawDtype, StoredDtype};
        use candle_core::quantized::GgmlDType;
        let model = crate::hub::Model::Qwen4_35BA3B;
        let Some(path) = crate::test_support::checkpoint_or_skip(model) else {
            return;
        };
        let gguf = crate::gguf::open(&path, &Device::Cpu).unwrap();
        let cfg = XwenConfig::from_gguf(&gguf.content).unwrap();
        assert_eq!(cfg.arch, crate::config::Arch::Qwen4Exp);
        assert_eq!(cfg.checkpoint(&path), Some(model));
        assert_eq!(
            (
                cfg.n_layer,
                cfg.hidden,
                cfg.n_head(3),
                cfg.n_kv_head,
                cfg.head_dim
            ),
            (40, 2048, 16, 2, 256)
        );
        assert_eq!(
            (
                cfg.n_expert,
                cfg.n_expert_used,
                cfg.expert_ff,
                cfg.shared_expert_ff
            ),
            (256, 8, 512, 512)
        );
        assert_eq!(
            (
                cfg.linear_k_heads,
                cfg.linear_v_heads,
                cfg.linear_head_dim,
                cfg.conv_dim()
            ),
            (16, 32, 128, 8192)
        );
        assert_eq!(cfg.n_ctx_train, model.trained_context());
        assert_eq!(cfg.vocab, 248_320);
        assert_eq!((0..40).filter(|&il| cfg.is_full_attn(il)).count(), 10);
        assert!(cfg.eog_tokens.contains(&248046) && cfg.eog_tokens.contains(&248044));
        let q4 = cfg.qwen4exp.as_ref().unwrap();
        assert_eq!((q4.hc_count, q4.hc_low_rank), (4, 256));
        assert_eq!(
            (
                q4.indexer_heads,
                q4.indexer_head_dim,
                q4.indexer_top_k,
                q4.indexer_compress_ratio
            ),
            (4, 128, 2048, 4)
        );
        let ple = q4.ple.as_ref().unwrap();
        assert_eq!(
            (ple.layers.as_slice(), ple.row_dim, ple.ngram_size),
            (&[1][..], 128, 3)
        );
        assert_eq!(ple.head_vocab_sizes.len(), 16);
        assert_eq!(ple.head_vocab_sizes[0], 10_000_019);
        // The heads tile the table in order: each one starts where the last
        // ended, and the table holds them all plus the converter's padding.
        let mut next = 0u64;
        for (head, (&offset, &size)) in ple
            .head_offsets
            .iter()
            .zip(&ple.head_vocab_sizes)
            .enumerate()
        {
            assert_eq!(offset, next, "head {head}");
            next += size;
        }
        assert_eq!(ple.head_offsets.len(), ple.head_vocab_sizes.len());
        assert!(next <= 160_003_584, "{next}");

        assert_eq!(gguf.tensor_count(), 882);
        // 30 DeltaNet layers x (qkv|gate, beta|alpha) + 40 layers x 2 gates.
        assert_eq!(gguf.merged_tensors().len(), 30 * 2 + 40 * 2);
        let dtype = |name: &str| gguf.stored_dtype_of(name).unwrap();
        let q8 = StoredDtype::Ggml(GgmlDType::Q8_0);
        let bf16 = StoredDtype::Ggml(GgmlDType::BF16);
        for name in [
            "token_embd.weight",
            "output.weight",
            "blk.0.attn_qkv.weight",
            "blk.0.attn_gate.weight",
            "blk.0.ssm_out.weight",
            "blk.0.ffn_gate_exps.weight",
            "blk.0.ffn_up_exps.weight",
            "blk.0.ffn_down_exps.weight",
            "blk.0.ffn_gate_shexp.weight",
            "blk.0.hc_attn_down.weight",
            "blk.0.hc_attn_inject.weight",
            "blk.0.hc_attn_up.weight",
            "blk.1.ple_key.weight",
            "blk.1.ple_value.weight",
            "blk.3.attn_q.weight",
            "blk.3.attn_output.weight",
        ] {
            assert_eq!(dtype(name), q8, "{name}");
        }
        for name in [
            "blk.0.hc_ffn_down.weight",
            "blk.0.hc_ffn_inject.weight",
            "blk.0.hc_ffn_up.weight",
            "output_hc_down.weight",
            "output_hc_up.weight",
            "blk.0.ssm_beta.weight",
            "blk.0.ssm_alpha.weight",
            "blk.1.ple_conv1d.weight",
            "blk.3.indexer.q_proj.weight",
            "blk.3.indexer.k_proj.weight",
        ] {
            assert_eq!(dtype(name), bf16, "{name}");
        }
        assert_eq!(
            dtype("per_layer_token_embd.weight"),
            StoredDtype::Raw(RawDtype::Iq4Nl)
        );
        let info = |name: &str| gguf.content.tensor_infos[name].shape.dims().to_vec();
        assert_eq!(info("blk.0.attn_qkv.weight"), [8192, 2048]);
        assert_eq!(info("blk.0.attn_gate.weight"), [4096, 2048]);
        assert_eq!(info("blk.0.ssm_beta.weight"), [32, 2048]);
        assert_eq!(info("blk.0.hc_ffn_down.weight"), [256, 8192]);
        assert_eq!(info("blk.0.hc_ffn_inject.weight"), [4, 8192]);
    }

    /// The Qwen4-35B-A3B twin of `real_flash_next_file_loads_and_prefills`, on
    /// the same double opt-in.
    #[test]
    fn real_qwen4_35b_file_loads_and_prefills() {
        if std::env::var_os("XWEN_QWEN4EXP_SMOKE").is_none() {
            eprintln!(
                "skipping real_qwen4_35b_file_loads_and_prefills: set XWEN_QWEN4EXP_SMOKE to run it"
            );
            return;
        }
        let Some(path) = crate::test_support::checkpoint_or_skip(crate::hub::Model::Qwen4_35BA3B)
        else {
            return;
        };
        let Some(device) = device_or_skip("real_qwen4_35b_file_loads_and_prefills") else {
            return;
        };
        let gguf = crate::gguf::open(&path, &device).unwrap();
        let mut model =
            XwenModel::load(CheckpointSource::Gguf(gguf), ExpertRunner::Fused, 8192).unwrap();
        let vocab = model.config().vocab;
        let prompt: Vec<u32> = vec![9707, 11, 1879, 0, 358, 1079, 264, 1273];
        let prefill = host(&model.forward(&ids(&device, &prompt), 0).unwrap());
        assert_eq!(prefill.len(), vocab);
        assert!(
            prefill.iter().all(|v| v.is_finite()),
            "non-finite prefill logits"
        );
        let step = host(&model.forward(&ids(&device, &[1879]), prompt.len()).unwrap());
        assert!(
            step.iter().all(|v| v.is_finite()),
            "non-finite decode logits"
        );
    }

    // ---------------------------------------------------- cache images (P4) ---

    /// A model at a geometry of the caller's choosing, so a test can build a
    /// SECOND model that differs in exactly the one dimension it is about.
    fn tiny_model_at(
        geo: &TinyGeometry,
        tag: &str,
        device: &Device,
        max_ctx: usize,
    ) -> (XwenModel, PathBuf) {
        let dir = fixture_dir(tag);
        let path = dir.join("tiny-qwen4exp.gguf");
        write_tiny_qwen4exp(&path, geo).unwrap();
        let gguf = crate::gguf::open(&path, device).unwrap();
        let model = XwenModel::load(
            CheckpointSource::Gguf(gguf),
            ExpertRunner::Reference,
            max_ctx,
        )
        .unwrap();
        (model, dir)
    }

    /// Decode `tokens` one at a time from `pos`, returning each step's logits.
    fn decode_from(
        model: &mut XwenModel,
        device: &Device,
        pos: usize,
        tokens: &[u32],
    ) -> Vec<Vec<f32>> {
        tokens
            .iter()
            .enumerate()
            .map(|(i, &tok)| host(&model.forward(&ids(device, &[tok]), pos + i).unwrap()))
            .collect()
    }

    /// A snapshot taken between forwards restores the whole conversation — the
    /// KV caches, the QSA indexers' raw keys, and the PLE conv window and n-gram
    /// history — so the continuation off a restore is the continuation off the
    /// original, token for token and logit for logit.
    ///
    /// The rewind arm is the harder one and the reason the two states travel
    /// differently. Restoring to a SHORTER position truncates the indexer caches
    /// (their rows are position-indexed, so the tail is simply dropped) and
    /// installs the PLE image (a recurrent summary with no inverse, so it has to
    /// have been copied). Getting either wrong yields a model that runs and
    /// answers while attending to the wrong tokens, which is why this compares
    /// logits rather than checking that nothing errored.
    #[test]
    fn a_snapshot_restores_the_whole_qwen4exp_conversation() {
        let Some(device) = device_or_skip("a_snapshot_restores_the_whole_qwen4exp_conversation")
        else {
            return;
        };
        for fixture in [Fixture::Exact, Fixture::Mixed] {
            let what = fixture.label();
            let (mut model, dir) = tiny_model_of(fixture, "snapshot_restore", &device, 128);

            model.forward(&ids(&device, &SEQ[..5]), 0).unwrap();
            let early = model.take_cache_snapshot().unwrap();
            assert_eq!(early.pos(), 5);
            let want_early = decode_from(&mut model, &device, 5, &SEQ[5..8]);

            model.forward(&ids(&device, &SEQ[8..10]), 8).unwrap();
            let late = model.take_cache_snapshot().unwrap();
            let want_late = decode_from(&mut model, &device, 10, &SEQ[10..13]);

            // Rewind to the tip: the ordinary rewind, at the position the cache
            // is already at.
            model.restore_cache_snapshot(&late).unwrap();
            assert_eq!(model.cache_len(), 10, "{what}: tip restore length");
            assert_eq!(
                decode_from(&mut model, &device, 10, &SEQ[10..13]),
                want_late,
                "{what}: a restore at the tip changed the continuation"
            );

            // Rewind to a SHORTER position, past which a different continuation
            // has already been written into the caches.
            model.restore_cache_snapshot(&early).unwrap();
            assert_eq!(model.cache_len(), 5, "{what}: rewind length");
            assert_eq!(
                decode_from(&mut model, &device, 5, &SEQ[5..8]),
                want_early,
                "{what}: a rewind to a shorter position changed the continuation"
            );

            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    /// The page-out/page-in pair: everything a conversation needs to leave the
    /// GPU cache and come back is `export_full_kv` plus a host snapshot, and on
    /// qwen4exp that means the QSA indexer planes travel with the full-attention
    /// rows while the PLE state travels in the snapshot.
    ///
    /// The displaced conversation is really run over the cache in between, so a
    /// half that failed to travel would be answered from ITS state rather than
    /// from stale-but-harmless zeros — which is what makes this test able to
    /// fail.
    #[test]
    fn an_exported_image_pages_a_qwen4exp_conversation_back_in() {
        let Some(device) =
            device_or_skip("an_exported_image_pages_a_qwen4exp_conversation_back_in")
        else {
            return;
        };
        let (mut model, dir) = tiny_model("page_out_in", &device, 128);

        model.forward(&ids(&device, &SEQ[..10]), 0).unwrap();
        let want = decode_from(&mut model, &device, 10, &SEQ[10..13]);

        // Back to the paged-out position, and image it there.
        model.reset_cache().unwrap();
        model.forward(&ids(&device, &SEQ[..10]), 0).unwrap();
        let image = model.export_full_kv().unwrap();
        let rings = model.take_cache_snapshot().unwrap().to_host().unwrap();
        assert_eq!(image.pos, 10);
        assert_eq!(rings.pos, 10);

        // Another conversation takes the cache over, writing its own keys into
        // every slot the first one held.
        model.reset_cache().unwrap();
        let intruder: Vec<u32> = SEQ.iter().rev().copied().collect();
        model.forward(&ids(&device, &intruder[..12]), 0).unwrap();

        // And the first one comes back, in the order the server pages in. A
        // checkpoint the intruder left armed describes a cache the import
        // replaces, so the import alone drops every part of it.
        model.kv_checkpoint(2).unwrap();
        assert!(model.checkpoint_is_live());
        model.check_importable(&image, &rings, 10).unwrap();
        model.import_full_kv(&image, 10).unwrap();
        assert!(!model.checkpoint_is_live());
        model
            .restore_cache_snapshot(&rings.to_snapshot(&device).unwrap())
            .unwrap();
        assert_eq!(model.cache_len(), 10);
        assert_eq!(
            decode_from(&mut model, &device, 10, &SEQ[10..13]),
            want,
            "a paged-in conversation continued differently than it would have"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// An image from a differently-shaped model is refused loudly, by the half
    /// that disagrees, before a byte of it is written.
    ///
    /// Two shapes, because the two halves are checked by different code and a
    /// test that only covered one would leave the other free to accept anything:
    /// the QSA indexer's head dim is checked against the live indexer cache on
    /// the `HostFullKv` path, and the PLE conv window against the live PLE state
    /// on the snapshot path.
    #[test]
    fn an_image_from_another_geometry_is_refused_by_the_half_that_disagrees() {
        let Some(device) =
            device_or_skip("an_image_from_another_geometry_is_refused_by_the_half_that_disagrees")
        else {
            return;
        };
        let (mut model, dir) = tiny_model("shape_mismatch_a", &device, 64);
        model.forward(&ids(&device, &SEQ[..6]), 0).unwrap();
        let image = model.export_full_kv().unwrap();
        let rings = model.take_cache_snapshot().unwrap().to_host().unwrap();
        let snapshot = model.take_cache_snapshot().unwrap();

        // A narrower indexer: the same layers, the same KV rows, a different
        // raw-key plane. Byte counts alone would not catch this — the planes
        // would simply be shorter — so the head dim is compared directly.
        let narrow_qsa = TinyGeometry {
            indexer_head_dim: 8,
            ..TinyGeometry::default()
        };
        let (other, other_dir) = tiny_model_at(&narrow_qsa, "shape_mismatch_qsa", &device, 64);
        let err = other
            .check_importable(&image, &rings, 6)
            .unwrap_err()
            .to_string();
        assert!(err.contains("QSA image is"), "{err}");

        // A narrower carrier: the PLE conv window is `hc_count * hidden` wide,
        // so halving the streams halves the window the image carries.
        let narrow_carrier = TinyGeometry {
            hc_count: 2,
            ..TinyGeometry::default()
        };
        let (mut third, third_dir) =
            tiny_model_at(&narrow_carrier, "shape_mismatch_ple", &device, 64);
        // `{:#}` so the whole chain shows: the outer context names the layer,
        // the cause names the shapes.
        let err = format!("{:#}", third.restore_cache_snapshot(&snapshot).unwrap_err());
        assert!(err.contains("PLE image is"), "{err}");
        assert!(err.contains("layer 1"), "{err}");
        // Refused BEFORE anything was written: the model still runs.
        third.forward(&ids(&device, &SEQ[..3]), 0).unwrap();

        for dir in [dir, other_dir, third_dir] {
            let _ = std::fs::remove_dir_all(&dir);
        }
    }
    /// The three tiny files the prefill-fold tests run: 0 the all-f32 one, 1
    /// the mixed-dtype one (Q8_0 hyper-connection planes), 2 the Qwen4 merged
    /// layout (Q8_0 attention-side gates, BF16 FFN-side and tail gates).
    fn three_fixtures(kind: usize, tag: &str, device: &Device) -> (XwenModel, PathBuf) {
        use crate::qwen4exp::tiny_gguf::{Layout, write_tiny_qwen4exp_qwen4};
        match kind {
            0 => tiny_model_of(Fixture::Exact, tag, device, 128),
            1 => tiny_model_of(Fixture::Mixed, tag, device, 128),
            _ => {
                let dir = fixture_dir(tag);
                let path = dir.join("tiny-qwen4.gguf");
                write_tiny_qwen4exp_qwen4(&path, &TinyGeometry::quantizable(), Layout::Merged)
                    .unwrap();
                let gguf = crate::gguf::open(&path, device).unwrap();
                let model =
                    XwenModel::load(CheckpointSource::Gguf(gguf), ExpertRunner::Reference, 128)
                        .unwrap();
                (model, dir)
            }
        }
    }

    /// The mix-and-collapse of every gate of a prefill, folded into the up
    /// gemm or launched after it: the same logits and the same taps, bit for
    /// bit, with the launch counts the graph implies. 48 tokens, above the
    /// dense gemm's 32-row threshold so the up gemm really runs. A stack of
    /// `n` layers reads `2n + 1` gates. On the all-f32 file no up projection
    /// has a plane and nothing folds; on the mixed file every gate's up
    /// projection is a Q8_0 plane and all of them fold; on the Qwen4 layout
    /// the attention-side gates fold on the Q8_0 kernel and the FFN-side and
    /// tail gates on the bf16 one. A tapped forward takes the same route, and
    /// the forced kill switch folds nothing.
    #[test]
    fn the_mix_folds_into_the_up_gemm_and_changes_no_bit() {
        let Some(device) = device_or_skip("the_mix_folds_into_the_up_gemm") else {
            return;
        };
        let tokens: Vec<u32> = (0..48u32)
            .map(|i| if i % 13 == 6 { 3 } else { (i * 53 + 7) % 251 })
            .collect();
        let bits = |t: &Tensor| -> Vec<u32> { host(t).iter().map(|v| v.to_bits()).collect() };
        let defaults = std::env::vars_os().all(|(k, _)| {
            let k = k.to_string_lossy();
            !(k.starts_with("XWEN_HC_") || k.starts_with("XWEN_DENSE_MM"))
        });

        for kind in 0..3usize {
            let run = |classic: bool, taps: bool, tag: &str| {
                let (mut model, dir) = three_fixtures(kind, &format!("um{kind}_{tag}"), &device);
                let reads = 2 * model.layers.len() as u64 + 1;
                model.set_tap_capture(taps);
                crate::ops::force_hc_up_mix_classic(Some(classic));
                let before = crate::ops::hc_up_mix_counts_local();
                let logits = model.forward(&ids(&device, &tokens), 0).unwrap();
                let after = crate::ops::hc_up_mix_counts_local();
                crate::ops::force_hc_up_mix_classic(None);
                let taps = model.take_taps();
                let _ = std::fs::remove_dir_all(&dir);
                (
                    bits(&logits),
                    taps,
                    (after.0 - before.0, after.1 - before.1),
                    reads,
                )
            };
            let (plain, _, plain_counts, reads) = run(false, false, "plain");
            let (tapped, taps, tapped_counts, _) = run(false, true, "tapped");
            let (classic, classic_taps, classic_counts, _) = run(true, true, "classic");

            assert_eq!(plain_counts.0 + plain_counts.1, reads, "fixture {kind}");
            assert_eq!(tapped_counts, plain_counts, "fixture {kind}: tapped route");
            assert_eq!(classic_counts, (0, reads), "fixture {kind}: kill switch");
            if defaults {
                let want = if kind == 0 { (0, reads) } else { (reads, 0) };
                assert_eq!(plain_counts, want, "fixture {kind}: the default's route");
            }

            assert_eq!(plain, tapped, "fixture {kind}: taps changed the logits");
            assert_eq!(plain, classic, "fixture {kind}: folded against separate");
            assert_eq!(taps.len(), classic_taps.len());
            assert!(taps.iter().any(|(n, _)| n.starts_with("hc_mixed_ffn")));
            for ((name, got), (classic_name, want)) in taps.iter().zip(&classic_taps) {
                assert_eq!(name, classic_name);
                assert_eq!(bits(got), bits(want), "fixture {kind}: tap {name}");
            }
        }
    }

    /// The carrier write-backs of a prefill, held to the wiring and not only to
    /// the logits. On each fixture, over 48 tokens (a PLE separator among
    /// them, and above the 32-row split ceiling so the folds really run):
    ///
    /// * every write-back is counted, and the counts are the graph's: one
    ///   attention write per layer folded into the FFN gate's norm, one FFN
    ///   write per layer folded into the next attention gate's norm or the
    ///   tail mixer's, and the write ahead of a PLE layer standing alone;
    /// * a tapped forward takes the same route as an untapped one and returns
    ///   the same bits;
    /// * the kill switch's two-launch arm returns the same bits on the logits
    ///   and on every tap, with no fold counted;
    /// * each `hc_carrier` tap is the carrier recomputed on the host from the
    ///   tapped block outputs, `x + out * strength` twice per layer, with the
    ///   strengths read off a second model's gates and the PLE addend from its
    ///   PLE layer. A write that landed late, twice, or on the wrong carrier
    ///   fails here whatever the logits say.
    #[test]
    fn carrier_write_backs_fold_into_the_next_gate_and_leave_the_same_carrier() {
        let Some(device) = device_or_skip("carrier_write_backs_fold_into_the_next_gate") else {
            return;
        };
        let tokens: Vec<u32> = (0..48u32)
            .map(|i| if i % 13 == 6 { 3 } else { (i * 53 + 7) % 251 })
            .collect();
        let rows = tokens.len();
        let bits = |t: &Tensor| -> Vec<u32> { host(t).iter().map(|v| v.to_bits()).collect() };

        let build = |kind: usize, tag: &str| three_fixtures(kind, tag, &device);

        for kind in 0..3usize {
            // (logits, taps, (folded, own launch)) of one fresh forward.
            let run = |classic: bool, taps: bool, tag: &str| {
                let (mut model, dir) = build(kind, &format!("wb{kind}_{tag}"));
                model.set_tap_capture(taps);
                crate::ops::force_hc_write_norm_classic(Some(classic));
                let before = crate::ops::hc_write_norm_counts_local();
                let logits = model.forward(&ids(&device, &tokens), 0).unwrap();
                let after = crate::ops::hc_write_norm_counts_local();
                crate::ops::force_hc_write_norm_classic(None);
                let taps = model.take_taps();
                let _ = std::fs::remove_dir_all(&dir);
                (
                    bits(&logits),
                    taps,
                    (after.0 - before.0, after.1 - before.1),
                )
            };
            let (plain, _, plain_counts) = run(false, false, "plain");
            let (tapped, taps, tapped_counts) = run(false, true, "tapped");
            let (classic, classic_taps, classic_counts) = run(true, true, "classic");

            let (mut aux, aux_dir) = build(kind, &format!("wb{kind}_aux"));
            let parts = aux.qwen4exp.as_ref().unwrap();
            let (n_layer, hc_count) = (parts.layers.len(), parts.hc_count);
            let hidden = parts.output_hc.hidden;
            let ple_layers: Vec<usize> = (0..n_layer)
                .filter(|&il| parts.layers[il].ple.is_some())
                .collect();
            assert!(
                ple_layers.iter().any(|&il| il > 0),
                "fixture {kind} has no PLE layer behind a write-back"
            );
            let alone = ple_layers.iter().filter(|&&il| il > 0).count() as u64;
            let writes = 2 * n_layer as u64;

            // The route. Whether a 48-row read folds at all is the process's
            // configuration; under the defaults it does.
            let folds = !crate::ops::hc_classic()
                && crate::ops::hc_write_norm_rows_ok(rows)
                && rows > crate::ops::hc_gate_fused_max_n();
            if std::env::var_os("XWEN_HC_SPLIT_MAX_N").is_none()
                && std::env::var_os("XWEN_HC_CLASSIC").is_none()
                && std::env::var_os("XWEN_HC_GATE_FUSED_MAX_N").is_none()
            {
                assert!(folds, "a {rows}-row prefill folds under the defaults");
            }
            let want = if folds {
                (writes - alone, alone)
            } else {
                (0, writes)
            };
            assert_eq!(plain_counts, want, "fixture {kind}: untapped route");
            assert_eq!(tapped_counts, want, "fixture {kind}: tapped route");
            assert_eq!(classic_counts, (0, writes), "fixture {kind}: kill switch");

            assert_eq!(plain, tapped, "fixture {kind}: taps changed the logits");
            assert_eq!(plain, classic, "fixture {kind}: fused against two launches");
            assert_eq!(taps.len(), classic_taps.len());
            for ((name, got), (classic_name, want)) in taps.iter().zip(&classic_taps) {
                assert_eq!(name, classic_name);
                assert_eq!(bits(got), bits(want), "fixture {kind}: tap {name}");
            }

            // The carrier, recomputed.
            let tap = |name: String| -> &Tensor {
                &taps
                    .iter()
                    .find(|(n, _)| *n == name)
                    .unwrap_or_else(|| panic!("no tap {name}"))
                    .1
            };
            let width = hc_count * hidden;
            let host_write = |carrier: &Tensor, out: &Tensor, strength: &Tensor| -> Tensor {
                let (x, o, st) = (host(carrier), host(out), host(strength));
                assert_eq!(o.len(), rows * hidden);
                assert_eq!(st.len(), rows * hc_count);
                let mut y = vec![0f32; rows * width];
                for r in 0..rows {
                    for s in 0..hc_count {
                        for j in 0..hidden {
                            let scaled = o[r * hidden + j] * st[r * hc_count + s];
                            y[r * width + s * hidden + j] = x[r * width + s * hidden + j] + scaled;
                        }
                    }
                }
                Tensor::from_vec(y, (rows, width), &Device::Cpu)
                    .unwrap()
                    .to_device(&device)
                    .unwrap()
            };
            let embedded = aux.embed_tokens(&ids(&device, &tokens)).unwrap();
            let mut carrier = seed_stream(&embedded, hc_count).unwrap();
            let parts = aux.qwen4exp.as_mut().unwrap();
            let mut moved = 0usize;
            for il in 0..n_layer {
                let p = &mut parts.layers[il];
                if let (Some(ple), Some(state)) = (p.ple.as_ref(), p.ple_state.as_mut()) {
                    let addend = ple.forward(&tokens, &carrier, state).unwrap();
                    carrier = (&carrier + &addend).unwrap();
                }
                let (_, strength) = p.hc_attn.read(&carrier).unwrap();
                let mid = host_write(
                    &carrier,
                    tap(format!("attn_o_proj-{il}")),
                    &strength.unwrap(),
                );
                let (_, strength) = p.hc_ffn.read(&mid).unwrap();
                let next = host_write(&mid, tap(format!("ffn_out-{il}")), &strength.unwrap());
                assert_eq!(
                    bits(&next),
                    bits(tap(format!("hc_carrier-{il}"))),
                    "fixture {kind}: the carrier after layer {il}"
                );
                moved += usize::from(bits(&next) != bits(&carrier));
                carrier = next;
            }
            assert_eq!(moved, n_layer, "fixture {kind}: a layer wrote nothing");
            assert_eq!(
                bits(&carrier),
                bits(tap("h_nextn".to_string())),
                "fixture {kind}: the pre-tail carrier"
            );
            let _ = std::fs::remove_dir_all(&aux_dir);
        }
    }

    /// The hoisted causal mask is built only for a forward some full-attention
    /// layer can read: below the indexer's budget, where selection IS the causal
    /// prefix, or on a layer carrying no indexer at all. Above budget every QSA
    /// layer brings its own mask or its own column union, and the hoisted one
    /// would be allocated, held across the whole stack and read by nobody.
    #[test]
    fn the_hoisted_mask_is_built_only_where_a_layer_can_read_it() {
        const BUDGET: usize = 2048;
        let shipped = || [Some(BUDGET); 12];

        // The whole chunk inside the budget: every layer selects densely.
        assert!(causal_mask_has_reader(shipped(), 0, 1500));
        // Exactly at the budget is still inside it — selection is `<=`.
        assert!(causal_mask_has_reader(shipped(), 1048, 1000));
        // One token past, and every layer replaces the mask with its own.
        assert!(!causal_mask_has_reader(shipped(), 1048, 1001));
        assert!(!causal_mask_has_reader(shipped(), 91_000, 2048));

        // A full-attention layer with no indexer always attends densely over the
        // caller's mask, so one of them keeps the mask alive at any depth.
        let mixed = [Some(BUDGET), None, Some(BUDGET)];
        assert!(causal_mask_has_reader(mixed, 91_000, 2048));
        assert!(causal_mask_has_reader([None], 1_000_000, 2048));

        // No full-attention layer at all: nothing takes a mask.
        assert!(!causal_mask_has_reader([], 0, 1500));
    }
}
