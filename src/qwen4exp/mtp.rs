//! The `qwen4exp` MTP (multi-token prediction) draft head: one extra QSA and
//! MoE layer over the hyper-connection carrier, which predicts the token after
//! next.
//!
//! Ground truth is `reference/llama.cpp-qwen4/src/models/qwen4exp.cpp`,
//! `graph_mtp` (lines 590-683 at aace1f5), and the chain semantics are the
//! `draft-mtp` driver in `common/speculative.cpp`. It ships as a sidecar GGUF
//! of 32 stored tensors: `blk.40.*` (the layer, its two gates, its indexer and
//! the six `nextn.*` tensors) plus `token_embd` and `output`, which are
//! byte-identical to the target's and which this module never reads: the
//! caller passes the target's embedding rows in and runs the target's lm head
//! on what comes out.
//!
//! This is NOT the Qwen 3.8 head of [`crate::mtp`], though the tensor names
//! overlap. Four things differ, and each one is a graph that still runs when
//! it is got wrong:
//!
//! 1. **The `h` input is the hyper-connection CARRIER, before the tail
//!    mixer**: `hc_count * hidden` wide, the tensor the trunk taps as
//!    `h_nextn` (qwen4exp.cpp:565-568). The 3.8 head reads the hidden AFTER
//!    its final norm; this architecture's analogue of that, the tail mixer's
//!    output, is the wrong tensor here and is a quarter of the width.
//! 2. **`hnorm` is ONE RMS over the whole carrier row**, not one per stream
//!    (qwen4exp.cpp:329, 642). The streams are split apart only after it.
//! 3. **`eh_proj` runs once per stream**, on `[enorm(e) ; hnorm(h)_s]` with
//!    the EMBEDDING IN THE LOW HALF and the same normed embedding in every
//!    stream (qwen4exp.cpp:646-653; the converter builds the plane as
//!    `cat[fc_embedding, fc_hidden]`). Its output IS the head's carrier:
//!    there is no outer residual re-adding the embedding or the incoming
//!    hidden, and both write-backs land on it.
//! 4. **A chain step feeds the head's own CARRIER forward** (qwen4exp.cpp:
//!    666-671), not the vector its lm head read. The two are different
//!    tensors here: the lm head reads `nextn.hc_head`'s mix of the carrier.
//!
//! The layer between the fusion and the head mixer is a trunk layer exactly:
//! gate, QSA attention with its own indexer, write-back, gate, MoE,
//! write-back. So it is built from the trunk's blocks ([`HcRead`],
//! [`AttnBlock`], [`QsaIndexer`], [`MoeBlock`]) and restates none of them. It
//! has no PLE and no DeltaNet state.
//!
//! The sync rule is the 3.8 head's: the row for position `p` is built from
//! `(token_p, carrier_{p-1})`, position 0 taking a zero carrier, and that row's
//! logits predict token `p + 1`.

use std::sync::Arc;

use anyhow::{Context, Result, bail, ensure};
use candle_core::quantized::gguf_file::Content;
use candle_core::{DType, Device, Module, Tensor};
use candle_nn::RmsNorm;

use crate::attention::{AttnBlock, AttnWeights};
use crate::config::{Arch, LayerKind, RopeKind, XwenConfig};
use crate::gguf::{GgufFile, QLinear, Weights};
use crate::kv_cache::LayerCache;
use crate::moe::MoeBlock;
use crate::ops::ExpertRunner;
use crate::rope::Rope;

use super::hc::{HcRead, hc_write};
use super::indexer::{IndexerCache, QsaIndexer};
use super::stack::causal_mask_has_reader;

/// How the two inputs are fused. `Shipped` is the graph; the others are the
/// wrong graphs a test brackets it with, each of which runs without an error.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Fusion {
    Shipped,
    /// The carrier in the low half of `eh_proj`'s input.
    #[cfg(test)]
    HiddenFirst,
    /// `hnorm` as one RMS per stream instead of one over the row.
    #[cfg(test)]
    PerStreamNorm,
}

/// What one head forward produces.
pub struct MtpStep {
    /// `[seq, hidden]`: the head mixer's output, which the target's lm head
    /// turns into logits.
    pub head: Tensor,
    /// `[seq, hc_count * hidden]`: the head's carrier, which the NEXT chain
    /// step takes as its `h`.
    pub carrier: Tensor,
}

/// Positions the head's K and V planes are allocated for at load; they double
/// from here as the conversation grows.
const INITIAL_KV_SLOTS: usize = 1024;

/// How far a head whose K/V planes hold `slots` rows may write when asked for
/// room up to `upto` under a context of `max_ctx`: `Ok` with the rows the
/// planes must hold, after `admit` agreed to the planes a growth allocates
/// (asked with their slot count), or `Err` with its refusal, on which the head
/// stays at `slots`. `admit` is not asked when the planes already reach.
fn admitted_ctx(
    slots: usize,
    upto: usize,
    max_ctx: usize,
    admit: impl FnOnce(usize) -> Result<()>,
) -> Result<usize> {
    let needed = upto.min(max_ctx);
    if needed > slots {
        admit(crate::model::kv_growth_capacity(slots, needed, max_ctx))?;
    }
    Ok(needed)
}

/// Bytes the head allocates whole at load for a context of `max_ctx`
/// positions: its indexer's raw and block key planes and its rope table, two
/// f32 per rotated pair.
fn context_bytes(cfg: &XwenConfig, max_ctx: usize) -> u64 {
    let indexer = cfg.qwen4exp.as_ref().map_or(0, |q4| {
        super::indexer::indexer_plane_bytes(q4.indexer_head_dim, q4.indexer_compress_ratio, max_ctx)
    });
    let n_rot = match cfg.rope() {
        crate::config::RopeKind::Plain { n_rot, .. }
        | crate::config::RopeKind::Yarn { n_rot, .. } => *n_rot,
    };
    (indexer + max_ctx * n_rot * 4) as u64
}

/// Bytes the head's weights take on the device, by their size in the
/// sidecar: every tensor of the head's layer, `blk.{layer}.*`, which is all
/// the head reads. The sidecar's own `token_embd` and `output` are copies of
/// the target's that nothing loads, and they are most of the file.
fn head_weight_bytes<'a>(tensors: impl Iterator<Item = (&'a str, u64)>, layer: usize) -> u64 {
    let prefix = format!("blk.{layer}.");
    tensors
        .filter(|(name, _)| name.starts_with(&prefix))
        .map(|(_, bytes)| bytes)
        .sum()
}

/// Bytes of the head's K and V planes at `slots` positions: one layer, f16.
fn kv_bytes(cfg: &XwenConfig, slots: usize) -> u64 {
    2 * cfg.n_kv_head as u64 * slots as u64 * cfg.head_dim as u64 * 2
}

/// Row `row` of `carriers` in storage of its own.
///
/// A `narrow` of one row is already contiguous, so `contiguous()` hands back a
/// view, and a view kept as the head's carry would hold the whole buffer it was
/// cut from for as long as the head keeps it: every carrier row of a prefill
/// chunk, for one row of use.
fn carry_row(carriers: &Tensor, row: usize) -> Result<Tensor> {
    crate::kv_cache::materialize(&carriers.narrow(0, row, 1)?)
}

/// The loaded head, with its own KV and indexer cache for its single layer.
pub struct Qwen4MtpHead {
    /// The sidecar's own config: 41 layers, of which the head is the last.
    cfg: XwenConfig,
    hc_count: usize,
    input: InputFusion,
    hc_attn: HcRead,
    attn: AttnBlock,
    indexer: QsaIndexer,
    hc_ffn: HcRead,
    moe: MoeBlock,
    /// `nextn.hc_head_*`: the head's own tail mixer. The target's
    /// `output_hc_*` is a different set of weights and is never read here.
    hc_head: HcRead,
    cache: LayerCache,
    indexer_cache: IndexerCache,
    committed: usize,
    /// Positions the head may hold now: the loaded context, or the length of
    /// its K/V planes after a growth the host refused (`reserve`).
    max_ctx: usize,
    /// The context the head was loaded with, which a reset goes back to.
    loaded_ctx: usize,
    /// The target's carrier at position `committed - 1`, `[1, hc_count *
    /// hidden]`; zeros at `committed == 0`.
    carry: Tensor,
    device: Device,
}

impl Qwen4MtpHead {
    /// Load the head from its sidecar. `target` is the checkpoint it will draft
    /// for; a sidecar whose geometry disagrees with it is refused here, by
    /// field, instead of failing in the first round.
    pub fn load(
        gguf: &Arc<GgufFile>,
        target: &XwenConfig,
        runner: ExpertRunner,
        device: &Device,
        max_ctx: usize,
    ) -> Result<Self> {
        ensure!(max_ctx >= 1, "the MTP head needs at least one cache slot");
        let cfg = XwenConfig::from_gguf(&gguf.content)?;
        check_sidecar_file(&gguf.content, &cfg, target)?;
        let il = target.n_layer;
        let q4 = cfg
            .qwen4exp
            .as_ref()
            .context("the MTP sidecar carries no qwen4exp section")?;
        let hc_count = q4.hc_count;

        let w = Weights::from_gguf(gguf.clone());
        let blk = w.pp(format!("blk.{il}"));
        let norm = |name: &str, width: usize| -> Result<RmsNorm> {
            let weight = blk.dense_f32(name)?;
            ensure!(
                weight.dims() == [width],
                "{name} is {:?}, expected [{width}]",
                weight.dims()
            );
            Ok(RmsNorm::new(weight, cfg.rms_eps))
        };

        let attn_weights = if std::env::var_os("XWEN_ATTN_F32").is_some() {
            AttnWeights::DequantF32
        } else {
            AttnWeights::F16
        };
        // The head's weights and the planes sized by the context are all
        // allocated here, and the trunk's admission priced none of them.
        if crate::memory::is_managed() {
            let tensors = gguf.content.tensor_infos.iter().map(|(name, info)| {
                let dtype = info.ggml_dtype;
                let bytes = info.shape.elem_count() / dtype.block_size() * dtype.type_size();
                (name.as_str(), bytes as u64)
            });
            crate::memory::admit_additional(
                "MTP head",
                head_weight_bytes(tensors, il)
                    + context_bytes(&cfg, max_ctx)
                    + kv_bytes(&cfg, max_ctx.min(INITIAL_KV_SLOTS)),
            )?;
        }
        let rope = Arc::new(Rope::new(cfg.rope(), max_ctx, device)?);
        let indexer = QsaIndexer::load(&blk, &cfg, rope.clone())?;
        let indexer_cache = indexer.new_cache(max_ctx, device)?;

        Ok(Self {
            input: InputFusion {
                #[cfg(test)]
                hnorm_w: blk.dense_f32("nextn.hnorm")?,
                enorm: norm("nextn.enorm", cfg.hidden)?,
                hnorm: norm("nextn.hnorm", hc_count * cfg.hidden)?,
                eh_proj: blk.qlinear("nextn.eh_proj")?,
                hc_count,
                hidden: cfg.hidden,
                #[cfg(test)]
                eps: cfg.rms_eps,
            },
            hc_attn: HcRead::load(&blk, "hc_attn", &cfg, true)?,
            attn: AttnBlock::new(&blk, &cfg, il, rope, attn_weights)?,
            indexer,
            hc_ffn: HcRead::load(&blk, "hc_ffn", &cfg, true)?,
            moe: MoeBlock::new(&blk, &cfg, runner)?,
            hc_head: HcRead::load(&blk, "nextn.hc_head", &cfg, false)?,
            cache: LayerCache::new(&cfg, il, max_ctx.min(INITIAL_KV_SLOTS), device)?,
            indexer_cache,
            committed: 0,
            max_ctx,
            loaded_ctx: max_ctx,
            carry: Tensor::zeros((1, hc_count * cfg.hidden), DType::F32, device)?,
            device: device.clone(),
            hc_count,
            cfg,
        })
    }

    /// Positions the head's caches hold. A draft chain never advances it.
    pub fn committed_len(&self) -> usize {
        self.committed
    }

    pub fn max_ctx(&self) -> usize {
        self.max_ctx
    }

    /// Make room for rows up to position `upto`, or as far toward it as the
    /// head's context goes, growing the K/V planes when they are short.
    ///
    /// A growth the host has no memory for is not an error. The head keeps the
    /// planes it has, its context becomes their length, and one line says so:
    /// a drafter only ever speeds a reply up, so it stops drafting there and
    /// the reply goes on plain. [`Self::max_ctx`] is the answer afterwards,
    /// and [`Self::reset`] gives the loaded context back, a new conversation
    /// being a new question to the host.
    pub fn reserve(&mut self, upto: usize) -> Result<()> {
        let per_slot = kv_bytes(&self.cfg, 1);
        self.reserve_with(upto, |grown| {
            if !crate::memory::is_managed() {
                return Ok(());
            }
            // The new planes coexist with the old ones until the copy completes.
            crate::memory::admit_additional("MTP head KV growth", per_slot * grown as u64)
        })
    }

    /// [`Self::reserve`] with the host's answer as a parameter: `admit` is
    /// asked with the slot count of the planes a growth allocates.
    fn reserve_with(&mut self, upto: usize, admit: impl FnOnce(usize) -> Result<()>) -> Result<()> {
        let slots = self.cache.full_slots();
        let room = admitted_ctx(slots, upto, self.max_ctx, admit);
        match room {
            Ok(needed) => {
                self.cache.ensure_full_capacity(needed, self.max_ctx)?;
            }
            Err(refused) => {
                crate::host_log::host_line(format!(
                    "xwen: the MTP head stays at {slots} positions and drafting stops there, \
                     decoding plain past it: {refused:#}"
                ));
                self.max_ctx = slots;
            }
        }
        Ok(())
    }

    /// A sanity ceiling on chain depth, the Qwen 3.8 head's: there is no
    /// structural bound, a step being one more forward of the same layer, and
    /// what a round asks for is `--draft-max`.
    pub fn max_chain_len(&self) -> usize {
        16
    }

    /// Whether the sidecar behind `content` fits `target`, from its metadata
    /// and tensor table alone: the check [`Qwen4MtpHead::load`] opens with, for
    /// a caller that wants the answer before anything is uploaded.
    pub fn check_sidecar(content: &Content, target: &XwenConfig) -> Result<()> {
        check_sidecar_file(content, &XwenConfig::from_gguf(content)?, target)
    }

    /// Refuse a target this head was not loaded for. The load already checked
    /// the one it was given; an attach asks again against the model it is
    /// actually handed to.
    pub fn check_against_target(&self, target: &XwenConfig) -> Result<()> {
        check_against_target(&self.cfg, target)
    }

    /// Width of the `h` input and of [`MtpStep::carrier`].
    pub fn carrier_width(&self) -> usize {
        self.hc_count * self.cfg.hidden
    }

    /// The carrier the next synced row will be built from: the target's at
    /// position `committed - 1`, which is also what a chain's first step reads.
    pub fn carry(&self) -> &Tensor {
        &self.carry
    }

    /// Drop the head's context, so it resynchronizes from position 0. The zero
    /// carry is allocated before anything is cleared: failing with the head
    /// untouched is the only state a caller can reason about.
    pub fn reset(&mut self) -> Result<()> {
        let carry = Tensor::zeros((1, self.carrier_width()), DType::F32, &self.device)?;
        self.cache.reset()?;
        self.indexer_cache.reset();
        self.committed = 0;
        self.carry = carry;
        self.max_ctx = self.loaded_ctx;
        Ok(())
    }

    /// Give context back after a rewind. Anything shorter than what the head
    /// holds drops it entirely, for the reason [`crate::mtp::MtpDrafter::truncate`]
    /// gives: the row at `len` needs the target's carrier at `len - 1`, and the
    /// head keeps exactly one.
    pub fn truncate(&mut self, len: usize) -> Result<()> {
        ensure!(
            len <= self.committed,
            "truncate: cannot grow the MTP context from {} to {len}",
            self.committed
        );
        if len == self.committed {
            return Ok(());
        }
        self.reset()
    }

    /// One head forward over `seq` rows at absolute position `pos`.
    ///
    /// `embed` is the TARGET's embedding of the token at each position,
    /// `[seq, hidden]` f32, and `h` the carrier of the position BEFORE each of
    /// them, `[seq, hc_count * hidden]` f32: the target's for a committed row,
    /// the head's own previous [`MtpStep::carrier`] inside a chain.
    ///
    /// Appends `seq` rows to the head's KV and indexer caches and does NOT
    /// advance `committed`: [`Self::sync`] commits them,
    /// [`Self::draft_rollback`] gives them back.
    pub fn step(&mut self, embed: &Tensor, h: &Tensor, pos: usize) -> Result<MtpStep> {
        self.step_with(embed, h, pos, Fusion::Shipped)
    }

    pub(crate) fn step_with(
        &mut self,
        embed: &Tensor,
        h: &Tensor,
        pos: usize,
        fusion: Fusion,
    ) -> Result<MtpStep> {
        let (seq, _) = embed.dims2()?;
        // A caller sizes its batch from `max_ctx` after asking for the room
        // (`reserve`), so a batch past it here was sized without asking.
        self.reserve(pos + seq)?;
        ensure!(
            pos + seq <= self.max_ctx,
            "step: positions {pos}..{} exceed the head's context {}",
            pos + seq,
            self.max_ctx
        );
        ensure!(
            pos == self.cache.len() && pos == self.indexer_cache.len(),
            "step: the head's caches hold {} and {} rows but the batch starts at {pos}",
            self.cache.len(),
            self.indexer_cache.len()
        );

        // The fusion's output is the head's carrier. Nothing below re-adds
        // `embed` or `h`.
        let stream = self.fuse(embed, h, fusion)?;

        // A trunk layer from here to the head mixer (qwen4exp.cpp:656-664).
        let (x, inject) = self.hc_attn.read(&stream)?;
        let inject = inject.context("the head's hc_attn gate has no injection head")?;
        // Selection first: it appends this batch's raw indexer keys, at the
        // same `pos` the K/V append below does.
        let qsa = self.indexer.select(&x, &mut self.indexer_cache, pos)?;
        // The causal mask has a reader only while the whole cache fits the
        // indexer's budget, where selection is the causal prefix itself. Above
        // it attention reads the indexer's own mask, so none is built: the
        // trunk's rule (`causal_mask_has_reader`).
        let mask = if causal_mask_has_reader([Some(self.indexer.budget())], pos, seq) {
            self.attn.prefill_mask(&self.cache, seq, pos)?
        } else {
            None
        };
        let out = self
            .attn
            .forward(&x, &mut self.cache, pos, mask.as_ref(), Some(&qsa))?;
        let stream = hc_write(&stream, &out, &inject)?;

        let (x, inject) = self.hc_ffn.read(&stream)?;
        let inject = inject.context("the head's hc_ffn gate has no injection head")?;
        let out = self.moe.forward(&x)?;
        let carrier = hc_write(&stream, &out, &inject)?;

        // The head's own tail mixer, not the target's `output_hc`.
        let head = self.hc_head.mix(&carrier)?;
        Ok(MtpStep { head, carrier })
    }

    fn fuse(&self, embed: &Tensor, h: &Tensor, fusion: Fusion) -> Result<Tensor> {
        self.input.forward(embed, h, fusion)
    }

    /// Commit `seq` synced rows. `embed` is the target's embedding of the
    /// tokens AT `[pos, pos + seq)` and `carriers` the target's carrier at
    /// those SAME positions, neither shifted by the caller: the shift right by
    /// one happens here, the row at `pos` taking the carry.
    pub fn sync(&mut self, embed: &Tensor, carriers: &Tensor, pos: usize) -> Result<MtpStep> {
        ensure!(
            pos == self.committed,
            "sync: the head holds {} positions but the batch starts at {pos}",
            self.committed
        );
        let (seq, _) = embed.dims2()?;
        let (h_seq, h_width) = carriers.dims2()?;
        ensure!(
            seq == h_seq,
            "sync: {seq} embedding rows but {h_seq} carrier rows"
        );
        ensure!(
            h_width == self.carrier_width(),
            "sync: the carrier is {h_width} wide, the head's is {}",
            self.carrier_width()
        );
        ensure!(seq >= 1, "sync: nothing to sync");
        let shifted = if seq == 1 {
            self.carry.clone()
        } else {
            Tensor::cat(&[&self.carry, &carriers.narrow(0, 0, seq - 1)?], 0)?.contiguous()?
        };
        let out = self.step(embed, &shifted, pos)?;
        self.committed += seq;
        self.carry = carry_row(carriers, seq - 1)?;
        Ok(out)
    }

    /// Discard whatever a draft chain appended, back to the committed context.
    pub fn draft_rollback(&mut self) -> Result<()> {
        let held = self.cache.len();
        ensure!(
            self.committed <= held,
            "draft_rollback: the cache holds {held} rows, fewer than the {} committed",
            self.committed
        );
        if held > self.committed {
            let span = held - self.committed;
            let ckpt = self.cache.checkpoint(0)?;
            self.cache.rollback(&ckpt, self.committed, span, 0)?;
        }
        if self.indexer_cache.len() > self.committed {
            self.indexer_cache.truncate(self.committed)?;
        }
        Ok(())
    }
}

/// The head's input fusion and its weights: `eh_proj([enorm(e) ; hnorm(h)_s])`
/// for every stream `s` of the carrier.
struct InputFusion {
    /// `nextn.enorm` `[hidden]`, on the token embedding.
    enorm: RmsNorm,
    /// `nextn.hnorm` `[hc_count * hidden]`, one RMS over the carrier row.
    hnorm: RmsNorm,
    #[cfg(test)]
    hnorm_w: Tensor,
    /// `nextn.eh_proj` `[hidden, 2 * hidden]`, applied per stream.
    eh_proj: QLinear,
    hc_count: usize,
    hidden: usize,
    /// The RMS epsilon, for the per-stream wrong graph.
    #[cfg(test)]
    eps: f64,
}

impl InputFusion {
    /// The input fusion: `eh_proj([enorm(e) ; hnorm(h)_s])` for every stream
    /// `s`, concatenated back into a carrier row.
    fn forward(&self, embed: &Tensor, h: &Tensor, fusion: Fusion) -> Result<Tensor> {
        let (seq, hidden) = embed.dims2()?;
        let (h_seq, h_width) = h.dims2()?;
        ensure!(
            hidden == self.hidden,
            "fuse: the embedding is {hidden} wide, the head's hidden is {}",
            self.hidden
        );
        ensure!(
            h_width == self.hc_count * self.hidden,
            "fuse: the hidden is {h_width} wide but the head reads the {}-wide carrier ({} \
             streams of {}), the tensor before the tail mixer",
            self.hc_count * self.hidden,
            self.hc_count,
            self.hidden
        );
        ensure!(
            seq == h_seq,
            "fuse: {seq} embedding rows but {h_seq} carrier rows"
        );
        let hc = self.hc_count;

        let e = self.enorm.forward(embed)?; // [seq, hidden]
        let hn = match fusion {
            // ONE RMS over the whole row, then the streams are split apart.
            Fusion::Shipped => self.hnorm.forward(h)?,
            #[cfg(test)]
            Fusion::HiddenFirst => self.hnorm.forward(h)?,
            #[cfg(test)]
            Fusion::PerStreamNorm => {
                per_stream_rms(h, hc, hidden, self.eps)?.broadcast_mul(&self.hnorm_w)?
            }
        };
        let hn = hn.reshape((seq, hc, hidden))?;
        // The same normed embedding beside every stream.
        let e = e.unsqueeze(1)?.broadcast_as((seq, hc, hidden))?;
        let cat = match fusion {
            Fusion::Shipped => Tensor::cat(&[&e, &hn], 2)?,
            #[cfg(test)]
            Fusion::PerStreamNorm => Tensor::cat(&[&e, &hn], 2)?,
            #[cfg(test)]
            Fusion::HiddenFirst => Tensor::cat(&[&hn, &e], 2)?,
        };
        let cat = cat.reshape((seq * hc, 2 * hidden))?.contiguous()?;
        let out = self.eh_proj.forward(&cat)?; // [seq * hc, hidden]
        Ok(out.reshape((seq, hc * hidden))?.contiguous()?)
    }
}

/// Whether the sidecar file behind `content`, whose config is `sidecar`, can
/// serve `target`: everything [`check_against_target`] asks, plus what only
/// the file says. It declares exactly one MTP block, as llama.cpp's graph
/// requires, and stores that block at `blk.<target layers>` and no other block
/// at all, which is where the head's loader reads it.
fn check_sidecar_file(content: &Content, sidecar: &XwenConfig, target: &XwenConfig) -> Result<()> {
    check_against_target(sidecar, target)?;
    let key = format!("{}.nextn_predict_layers", Arch::Qwen4Exp.key());
    let declared = content.metadata.get(&key).and_then(|v| v.to_u32().ok());
    ensure!(
        declared == Some(1),
        "the MTP sidecar declares {} in {key}; the qwen4exp head is exactly one block",
        match declared {
            Some(n) => format!("{n} predict layers"),
            None => "no predict-layer count".to_string(),
        }
    );
    let il = target.n_layer;
    let head = format!("blk.{il}.");
    let stray = content
        .tensor_infos
        .keys()
        .filter(|name| name.starts_with("blk.") && !name.starts_with(&head))
        .min();
    if let Some(stray) = stray {
        bail!(
            "the MTP sidecar stores {stray}, outside block {il}: the head of a {il}-layer target \
             is blk.{il} and the sidecar carries no other block"
        );
    }
    let eh_proj = format!("{head}nextn.eh_proj.weight");
    ensure!(
        content.tensor_infos.contains_key(&eh_proj),
        "the MTP sidecar has no {eh_proj}: the head of a {il}-layer target is blk.{il}"
    );
    Ok(())
}

/// Whether `sidecar` can serve `target`: the head appends one layer to the
/// target's stack and reads its carrier, so every shape they share has to
/// agree.
fn check_against_target(sidecar: &XwenConfig, target: &XwenConfig) -> Result<()> {
    ensure!(
        sidecar.arch == Arch::Qwen4Exp && target.arch == Arch::Qwen4Exp,
        "the qwen4exp MTP head drafts for a qwen4exp target: the sidecar is {:?} and the target \
         {:?}",
        sidecar.arch,
        target.arch
    );
    ensure!(
        sidecar.n_layer == target.n_layer + 1,
        "the MTP sidecar declares {} blocks for a {}-layer target; the head is the trunk's \
         layers plus one",
        sidecar.n_layer,
        target.n_layer
    );
    let il = target.n_layer;
    ensure!(
        sidecar.layer_kind(il) == LayerKind::Full,
        "the MTP sidecar's block {il} is not a full-attention layer"
    );
    ensure!(
        sidecar.rms_eps == target.rms_eps,
        "the MTP sidecar's RMSNorm epsilon is {} but the target's is {}: this sidecar was built \
         for a different checkpoint",
        sidecar.rms_eps,
        target.rms_eps
    );
    // The head builds its rope from the sidecar's own keys, and its keys sit
    // at the target's positions, so the two ropes have to be one rope. The
    // section key needs no comparison here: the config refuses every
    // sectioning but the one that reduces to plain NEoX.
    let same_rope = match (sidecar.rope(), target.rope()) {
        (
            RopeKind::Plain {
                freq_base: a,
                n_rot: x,
            },
            RopeKind::Plain {
                freq_base: b,
                n_rot: y,
            },
        ) => a == b && x == y,
        (a, b) => format!("{a:?}") == format!("{b:?}"),
    };
    ensure!(
        same_rope,
        "the MTP sidecar's rope is {:?} but the target's is {:?}: this sidecar was built for a \
         different checkpoint",
        sidecar.rope(),
        target.rope()
    );
    let full = (0..target.n_layer)
        .find(|l| target.layer_kind(*l) == LayerKind::Full)
        .context("the target has no full-attention layer")?;
    let (s4, t4) = match (sidecar.qwen4exp.as_ref(), target.qwen4exp.as_ref()) {
        (Some(s), Some(t)) => (s, t),
        _ => bail!("a qwen4exp config is missing its qwen4exp section"),
    };
    for (what, got, want) in [
        ("hidden size", sidecar.hidden, target.hidden),
        ("vocabulary", sidecar.vocab, target.vocab),
        ("head count", sidecar.n_head(il), target.n_head(full)),
        ("KV head count", sidecar.n_kv_head, target.n_kv_head),
        ("head dim", sidecar.head_dim, target.head_dim),
        ("expert count", sidecar.n_expert, target.n_expert),
        ("experts used", sidecar.n_expert_used, target.n_expert_used),
        ("expert width", sidecar.expert_ff, target.expert_ff),
        (
            "shared expert width",
            sidecar.shared_expert_ff,
            target.shared_expert_ff,
        ),
        ("hyper-connection streams", s4.hc_count, t4.hc_count),
        ("hyper-connection rank", s4.hc_low_rank, t4.hc_low_rank),
        ("indexer heads", s4.indexer_heads, t4.indexer_heads),
        ("indexer head dim", s4.indexer_head_dim, t4.indexer_head_dim),
        ("indexer budget", s4.indexer_top_k, t4.indexer_top_k),
        (
            "indexer block width",
            s4.indexer_compress_ratio,
            t4.indexer_compress_ratio,
        ),
    ] {
        ensure!(
            got == want,
            "the MTP sidecar's {what} is {got} but the target's is {want}: this sidecar was \
             built for a different checkpoint"
        );
    }
    ensure!(
        s4.vocab_pre == t4.vocab_pre,
        "the MTP sidecar was converted with the {:?} pre-tokenizer and the target with {:?}: \
         they do not share a vocabulary",
        s4.vocab_pre,
        t4.vocab_pre
    );
    Ok(())
}

#[cfg(test)]
fn per_stream_rms(h: &Tensor, hc: usize, hidden: usize, eps: f64) -> Result<Tensor> {
    let (seq, _) = h.dims2()?;
    let x = h.reshape((seq, hc, hidden))?;
    let ms = x.sqr()?.mean_keepdim(2)?;
    let scale = (ms + eps)?.sqrt()?.recip()?;
    Ok(x.broadcast_mul(&scale)?.reshape((seq, hc * hidden))?)
}

#[cfg(test)]
mod tests {
    //! The head is graded against llama.cpp at the Qwen4 pin, on dumps made by
    //! `scripts/llama-mtp-logits.cpp`, which `bun scripts/qwen4-mtp-ref.ts` runs. Every
    //! such test is `#[ignore]`d, reads the real sidecar, and FAILS rather than
    //! skips when the sidecar or a dump is missing. The sidecar checks and the
    //! input fusion are graded on synthetic files and weights and run by default.

    use super::*;
    use crate::hub::{self, Model};

    const SIDECAR: &str = "mtp-Qwen4-35B-A3B-Q8_0.gguf";
    const REF_ENV: &str = "XWEN_QWEN4_MTP_REF_DIR";
    /// The trajectories the oracle is dumped on: a fixture's ids followed by
    /// llama.cpp's own greedy continuation of it.
    const TRAJECTORIES: [&str; 2] = ["code-short", "text-mixed"];
    /// The dump the tests above the indexer's budget read: 3851 tokens of
    /// prompt text (`bun scripts/qwen4-mtp-ref.ts --ids long-4k=<ids file>`),
    /// so 1803 positions past the 2048 the indexer keeps whole.
    const LONG: &str = "long-4k";
    /// The indexer's budget on this checkpoint, in tokens.
    const BUDGET: usize = 2048;
    /// The bars a run of rows is held to against the oracle's. Read on
    /// 2026-12-08 with the oracle's own inputs: every argmax the oracle's,
    /// mean cosine 0.99999 or better and mean KL 3e-5 at worst (the text
    /// trajectory's batched rows). The nearest wrong graph, `hnorm` per
    /// stream, reads mean cosine 0.9916 and mean KL 0.0066 and still agrees on
    /// 126 argmaxes of 128, so an argmax bar alone would pass it.
    const ARGMAX_BAR: f64 = 0.99;
    const COS_BAR: f64 = 0.9999;
    const KL_BAR: f64 = 5e-4;

    struct Reference {
        ids: Vec<u32>,
        vocab: usize,
        width: usize,
        /// Target carrier rows, `[n, width]`.
        h: Vec<f32>,
        /// Head logits of the row at every position, `[n, vocab]`.
        logits: Vec<f32>,
        /// Head carrier of the same rows, `[n, width]`.
        carrier: Vec<f32>,
        /// Head logits of the second chain step from every position, or why
        /// the dump has none.
        logits2: std::result::Result<Vec<f32>, String>,
    }

    impl Reference {
        fn logits2(&self) -> &[f32] {
            self.logits2
                .as_deref()
                .unwrap_or_else(|why| panic!("{why}"))
        }
    }

    fn f32_file(path: &std::path::Path) -> Vec<f32> {
        let bytes =
            std::fs::read(path).unwrap_or_else(|e| panic!("reading {}: {e}", path.display()));
        bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect()
    }

    /// A dump's token ids and vocabulary width, without its logits.
    fn reference_ids(name: &str) -> (Vec<u32>, usize) {
        let dir = std::env::var_os(REF_ENV).unwrap_or_else(|| {
            panic!("{REF_ENV} is unset: point it at the directory llama-mtp-logits wrote to")
        });
        let json = std::path::Path::new(&dir).join(name).with_extension("json");
        let meta: serde_json::Value = serde_json::from_slice(
            &std::fs::read(&json).unwrap_or_else(|e| panic!("reading {}: {e}", json.display())),
        )
        .unwrap();
        let ids = meta["positions"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| p["id"].as_u64().unwrap() as u32)
            .collect();
        (ids, meta["n_vocab"].as_u64().unwrap() as usize)
    }

    /// The oracle's own chains at every position of a dump: the ids it would
    /// draft from there.
    fn reference_chains(name: &str) -> Vec<Vec<u32>> {
        let dir = std::env::var_os(REF_ENV).expect("the oracle dump directory");
        let json = std::path::Path::new(&dir).join(name).with_extension("json");
        let meta: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&json).unwrap()).unwrap();
        meta["positions"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| {
                p["chain"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|c| c["id"].as_u64().unwrap() as u32)
                    .collect()
            })
            .collect()
    }

    fn reference(name: &str) -> Reference {
        let dir = std::env::var_os(REF_ENV).unwrap_or_else(|| {
            panic!("{REF_ENV} is unset: point it at the directory llama-mtp-logits wrote to")
        });
        let prefix = std::path::Path::new(&dir).join(name);
        let with = |ext: &str| prefix.with_extension(ext);
        let meta: serde_json::Value =
            serde_json::from_slice(&std::fs::read(with("json")).expect("the oracle's JSON"))
                .unwrap();
        let json = with("json");
        let positions = meta["positions"].as_array().unwrap();
        let ids: Vec<u32> = positions
            .iter()
            .map(|p| p["id"].as_u64().unwrap() as u32)
            .collect();
        let vocab = meta["n_vocab"].as_u64().unwrap() as usize;
        let width = meta["n_embd_out"].as_u64().unwrap() as usize;
        let n = ids.len();
        assert_eq!(
            meta["n_tokens"].as_u64(),
            Some(n as u64),
            "{} records n_tokens {} beside {n} positions",
            json.display(),
            meta["n_tokens"]
        );
        // The depth the dump was made at decides which files are its own:
        // `.mtp2.f32` is written only at depth 2 or more, so beside a
        // shallower JSON it is left over from an earlier dump.
        let depth = meta["depth"].as_u64().unwrap_or_else(|| {
            panic!(
                "{} records no depth, so its chain files cannot be told from an earlier dump's",
                json.display()
            )
        }) as usize;
        for (p, pos) in positions.iter().enumerate() {
            let chain = pos["chain"].as_array().map_or(0, |c| c.len());
            assert_eq!(
                chain,
                depth,
                "{} records depth {depth} but a chain of {chain} at position {p}",
                json.display()
            );
        }
        // `bun scripts/qwen4-mtp-ref.ts` writes the ids it dumps beside the
        // dump; a JSON on other ids is from another trajectory.
        let ids_txt = with("ids.txt");
        if let Ok(text) = std::fs::read_to_string(&ids_txt) {
            let want: Vec<u32> = text
                .split_whitespace()
                .map(|t| t.parse().unwrap())
                .collect();
            assert!(
                want == ids,
                "{} is not the dump of {}: rerun bun scripts/qwen4-mtp-ref.ts",
                json.display(),
                ids_txt.display()
            );
        }
        let mtp2 = with("mtp2.f32");
        let logits2 = if depth >= 2 {
            let v = f32_file(&mtp2);
            assert_eq!(v.len(), n * vocab, "{} is the wrong size", mtp2.display());
            Ok(v)
        } else if mtp2.exists() {
            Err(format!(
                "{} is stale: {} records depth {depth}, and a dump that shallow writes no second \
                 chain step; rerun bun scripts/qwen4-mtp-ref.ts with --depth 2 or more",
                mtp2.display(),
                json.display()
            ))
        } else {
            Err(format!(
                "{} records depth {depth}: this test needs the second chain step, so rerun bun \
                 scripts/qwen4-mtp-ref.ts with --depth 2 or more",
                json.display()
            ))
        };
        let r = Reference {
            h: f32_file(&with("h.f32")),
            logits: f32_file(&with("mtp.f32")),
            carrier: f32_file(&with("mtp_h.f32")),
            logits2,
            ids,
            vocab,
            width,
        };
        assert_eq!(r.h.len(), n * width);
        assert_eq!(r.logits.len(), n * vocab);
        assert_eq!(r.carrier.len(), n * width);
        r
    }

    /// The head with the embedding table and the lm head it is driven with.
    /// Both come from the SIDECAR here, whose copies are byte-identical to the
    /// target's, so this harness loads 2 GB and not the 35 GB trunk.
    struct Rig {
        head: Qwen4MtpHead,
        embed: Tensor,
        lm_head: QLinear,
        device: Device,
    }

    fn rig() -> Rig {
        let device = Device::new_metal(0).expect("a Metal device");
        let repo = Model::Qwen4_35BA3B.repo();
        let sidecar = hub::cached_file(repo, SIDECAR)
            .unwrap_or_else(|| panic!("{repo}/{SIDECAR} is not in the Hugging Face cache"));
        let trunk = hub::cached_model(Model::Qwen4_35BA3B)
            .expect("the Qwen4-35B-A3B checkpoint is not in the Hugging Face cache");
        let target =
            XwenConfig::from_gguf(&crate::gguf::open(&trunk, &device).unwrap().content).unwrap();
        let gguf = crate::gguf::open(&sidecar, &device).unwrap();
        let head = Qwen4MtpHead::load(&gguf, &target, ExpertRunner::Fused, &device, 4096).unwrap();
        let w = Weights::from_gguf(gguf);
        let embed = w
            .qtensor("token_embd")
            .unwrap()
            .dequantize(&device)
            .unwrap()
            .to_dtype(DType::F16)
            .unwrap();
        let lm_head = w.qlinear("output").unwrap();
        Rig {
            head,
            embed,
            lm_head,
            device,
        }
    }

    impl Rig {
        fn embed(&self, ids: &[u32]) -> Tensor {
            let ids = Tensor::new(ids, &self.device).unwrap();
            self.embed
                .index_select(&ids, 0)
                .unwrap()
                .to_dtype(DType::F32)
                .unwrap()
        }

        fn rows(&self, data: &[f32], width: usize) -> Tensor {
            Tensor::from_slice(data, (data.len() / width, width), &self.device).unwrap()
        }

        fn logits(&self, head: &Tensor) -> Vec<f32> {
            host(&self.lm_head.forward(head).unwrap())
        }
    }

    fn host(t: &Tensor) -> Vec<f32> {
        t.flatten_all()
            .unwrap()
            .to_device(&Device::Cpu)
            .unwrap()
            .to_vec1()
            .unwrap()
    }

    fn argmax(row: &[f32]) -> usize {
        let mut best = 0;
        for (i, v) in row.iter().enumerate() {
            if *v > row[best] {
                best = i;
            }
        }
        best
    }

    fn cosine(a: &[f32], b: &[f32]) -> f64 {
        let (mut ab, mut aa, mut bb) = (0f64, 0f64, 0f64);
        for (x, y) in a.iter().zip(b) {
            ab += *x as f64 * *y as f64;
            aa += *x as f64 * *x as f64;
            bb += *y as f64 * *y as f64;
        }
        ab / (aa.sqrt() * bb.sqrt())
    }

    fn rel_l2(got: &[f32], want: &[f32]) -> f64 {
        let (mut d, mut w) = (0f64, 0f64);
        for (x, y) in got.iter().zip(want) {
            d += (*x as f64 - *y as f64).powi(2);
            w += (*y as f64).powi(2);
        }
        (d / w).sqrt()
    }

    /// KL(want || got) over the softmax of two logit rows.
    fn kl(want: &[f32], got: &[f32]) -> f64 {
        let lsm = |row: &[f32]| -> Vec<f64> {
            let mx = row.iter().cloned().fold(f32::MIN, f32::max) as f64;
            let z: f64 = row.iter().map(|v| (*v as f64 - mx).exp()).sum();
            row.iter().map(|v| *v as f64 - mx - z.ln()).collect()
        };
        let (p, q) = (lsm(want), lsm(got));
        p.iter().zip(&q).map(|(a, b)| a.exp() * (a - b)).sum()
    }

    /// What a run of rows reads against the oracle's.
    #[derive(Debug, Default)]
    struct Grade {
        rows: usize,
        argmax_same: usize,
        cos_min: f64,
        cos_mean: f64,
        kl_mean: f64,
        kl_max: f64,
    }

    impl Grade {
        fn argmax_share(&self) -> f64 {
            self.argmax_same as f64 / self.rows as f64
        }
    }

    fn grade(got: &[f32], want: &[f32], vocab: usize) -> Grade {
        let mut g = Grade {
            cos_min: 1.0,
            ..Default::default()
        };
        for (a, b) in got.chunks_exact(vocab).zip(want.chunks_exact(vocab)) {
            let c = cosine(a, b);
            let k = kl(b, a);
            g.rows += 1;
            g.argmax_same += usize::from(argmax(a) == argmax(b));
            g.cos_min = g.cos_min.min(c);
            g.cos_mean += c;
            g.kl_mean += k;
            g.kl_max = g.kl_max.max(k);
        }
        g.cos_mean /= g.rows as f64;
        g.kl_mean /= g.rows as f64;
        g
    }

    /// The head's logits for rows `[0, n)` of `r`, fed the ORACLE's target
    /// carriers in batches of `chunk`, and its carrier for the same rows.
    fn synced(
        rig: &mut Rig,
        r: &Reference,
        n: usize,
        chunk: usize,
        fusion: Fusion,
        shift: usize,
    ) -> (Vec<f32>, Vec<f32>) {
        rig.head.reset().unwrap();
        let (mut logits, mut carrier) = (Vec::new(), Vec::new());
        let mut pos = 0;
        while pos < n {
            let m = chunk.min(n - pos);
            let embed = rig.embed(&r.ids[pos..pos + m]);
            // Row p reads the target's carrier at p - 1, zeros at position 0.
            // `shift` moves that by whole positions, for the wrong-graph arm.
            let mut h = vec![0f32; m * r.width];
            for i in 0..m {
                let p = pos + i + shift;
                if p >= 1 {
                    h[i * r.width..(i + 1) * r.width]
                        .copy_from_slice(&r.h[(p - 1) * r.width..p * r.width]);
                }
            }
            let h = rig.rows(&h, r.width);
            let out = rig.head.step_with(&embed, &h, pos, fusion).unwrap();
            logits.extend(rig.logits(&out.head));
            carrier.extend(host(&out.carrier));
            pos += m;
        }
        (logits, carrier)
    }

    /// The head alone, on the oracle's own inputs: its logits and its carrier
    /// at every position of both trajectories, as one batch of rows (the
    /// prefill sync) and one row at a time (the decode sync and the chain), and
    /// the second chain step from every position.
    #[test]
    #[ignore = "needs the cached sidecar and an oracle dump"]
    fn the_head_matches_llama_cpp_on_the_oracles_own_inputs() {
        let mut rig = rig();
        for name in TRAJECTORIES {
            let r = reference(name);
            let n = r.ids.len();

            let (logits, carrier) = synced(&mut rig, &r, n, 64, Fusion::Shipped, 0);
            let batched = grade(&logits, &r.logits, r.vocab);
            let carrier_err = rel_l2(&carrier, &r.carrier);
            eprintln!("{name}: batched rows {batched:?}, carrier rel L2 {carrier_err:.5}");

            // One row at a time, each followed by a second chain step built from
            // the head's own carrier and the oracle's own first token, then
            // rolled back.
            rig.head.reset().unwrap();
            let rows = n.min(128);
            let (mut single, mut second) = (Vec::new(), Vec::new());
            for p in 0..rows {
                let embed = rig.embed(&r.ids[p..p + 1]);
                let h = rig.rows(&r.h[p * r.width..(p + 1) * r.width], r.width);
                let out = rig.head.sync(&embed, &h, p).unwrap();
                single.extend(rig.logits(&out.head));
                let first = argmax(&r.logits[p * r.vocab..(p + 1) * r.vocab]) as u32;
                let step = rig
                    .head
                    .step(&rig.embed(&[first]), &out.carrier, p + 1)
                    .unwrap();
                second.extend(rig.logits(&step.head));
                rig.head.draft_rollback().unwrap();
                assert_eq!(rig.head.committed_len(), p + 1);
            }
            let single = grade(&single, &r.logits[..rows * r.vocab], r.vocab);
            let second = grade(&second, &r.logits2()[..rows * r.vocab], r.vocab);
            eprintln!("{name}: single rows {single:?}");
            eprintln!("{name}: chain step 2 {second:?}");

            for (what, g) in [
                ("batched", &batched),
                ("single", &single),
                ("chain step 2", &second),
            ] {
                assert!(
                    g.argmax_share() >= ARGMAX_BAR,
                    "{name} {what}: argmax agreement {:.3}",
                    g.argmax_share()
                );
                assert!(
                    g.cos_mean >= COS_BAR,
                    "{name} {what}: mean cosine {:.6}",
                    g.cos_mean
                );
                assert!(
                    g.kl_mean <= KL_BAR,
                    "{name} {what}: mean KL {:.6}",
                    g.kl_mean
                );
            }
            // 0.0067 at worst on that date.
            assert!(
                carrier_err <= 0.02,
                "{name}: carrier rel L2 {carrier_err:.5}"
            );
        }
    }

    /// Three graphs that run without an error and are not the head: the
    /// carrier in the low half of `eh_proj`'s input, `hnorm` taken per stream,
    /// and each row paired with the carrier of its OWN position instead of the
    /// one before it. Each must read outside the bars the right graph is held
    /// to, by a factor of four on the KL and by 0.005 of cosine.
    #[test]
    #[ignore = "needs the cached sidecar and an oracle dump"]
    fn the_wrong_graphs_read_far_from_the_oracle() {
        let mut rig = rig();
        let r = reference(TRAJECTORIES[0]);
        let n = r.ids.len().min(128);
        let want = &r.logits[..n * r.vocab];
        let right = grade(
            &synced(&mut rig, &r, n, 64, Fusion::Shipped, 0).0,
            want,
            r.vocab,
        );
        eprintln!("shipped: {right:?}");
        assert!(
            right.argmax_share() >= ARGMAX_BAR
                && right.cos_mean >= COS_BAR
                && right.kl_mean <= KL_BAR,
            "the shipped graph itself is off: {right:?}"
        );
        for (what, fusion, shift) in [
            ("hidden first", Fusion::HiddenFirst, 0),
            ("per-stream hnorm", Fusion::PerStreamNorm, 0),
            ("unshifted carrier", Fusion::Shipped, 1),
        ] {
            let g = grade(&synced(&mut rig, &r, n, 64, fusion, shift).0, want, r.vocab);
            eprintln!("{what}: {g:?}");
            assert!(
                g.kl_mean >= 4.0 * KL_BAR && g.cos_mean <= COS_BAR - 0.005,
                "{what} reads inside or near the shipped graph's bars: {g:?} against {right:?}"
            );
        }
    }

    /// The whole pipeline: xwen's own trunk carrier against the oracle's, and
    /// the head driven from it. Loads the 35 GB trunk.
    ///
    /// The bars are the trunk's, not the head's: this checkpoint amplifies
    /// rounding, and the oracle's own CPU backend reads the Metal one's carrier
    /// at relative L2 0.130 and its head logits at mean cosine 0.9955, mean KL
    /// 0.0055 and 310 argmaxes of 314 on the code trajectory. Each bar here sits
    /// outside that spread, and xwen read inside it on 2026-12-08.
    #[test]
    #[ignore = "needs the cached checkpoint, its sidecar and an oracle dump"]
    fn the_trunks_carrier_drives_the_head_to_the_oracles_logits() {
        let device = Device::new_metal(0).expect("a Metal device");
        let repo = Model::Qwen4_35BA3B.repo();
        let sidecar = hub::cached_file(repo, SIDECAR)
            .unwrap_or_else(|| panic!("{repo}/{SIDECAR} is not in the Hugging Face cache"));
        let trunk = hub::cached_model(Model::Qwen4_35BA3B)
            .expect("the Qwen4-35B-A3B checkpoint is not in the Hugging Face cache");
        let gguf = crate::gguf::open(&trunk, &device).unwrap();
        let mut model = crate::model::XwenModel::load(
            crate::checkpoint::CheckpointSource::Gguf(gguf),
            ExpertRunner::Fused,
            4096,
        )
        .unwrap();
        model.set_keep_carrier(true);
        let mut head = Qwen4MtpHead::load(
            &crate::gguf::open(&sidecar, &device).unwrap(),
            model.config(),
            ExpertRunner::Fused,
            &device,
            4096,
        )
        .unwrap();

        for name in TRAJECTORIES {
            let r = reference(name);
            let n = r.ids.len();
            model.reset_cache().unwrap();
            head.reset().unwrap();
            // The prompt as one prefill chunk, the rest one token at a time,
            // which is how a generation reaches the head.
            let prompt = n / 2;
            let (mut logits, mut carriers) = (Vec::new(), Vec::new());
            let mut pos = 0;
            while pos < n {
                let m = if pos == 0 { prompt } else { 1 };
                let ids = &r.ids[pos..pos + m];
                model
                    .forward(&Tensor::new(ids, &device).unwrap(), pos)
                    .unwrap();
                let carrier = model.take_carrier().expect("the forward kept no carrier");
                assert_eq!(carrier.dims(), [m, r.width]);
                let out = head
                    .sync(&model.embed_ids(ids).unwrap(), &carrier, pos)
                    .unwrap();
                logits.extend(host(&model.lm_head(&out.head).unwrap()));
                carriers.extend(host(&carrier));
                pos += m;
            }
            let carrier_err = rel_l2(&carriers, &r.h);
            let g = grade(&logits, &r.logits, r.vocab);
            eprintln!("{name}: trunk carrier rel L2 {carrier_err:.5}, head rows {g:?}");
            assert!(
                carrier_err <= 0.25,
                "{name}: trunk carrier rel L2 {carrier_err:.5}"
            );
            assert!(
                g.argmax_share() >= 0.95,
                "{name}: argmax agreement {:.3}",
                g.argmax_share()
            );
            assert!(g.cos_mean >= 0.99, "{name}: mean cosine {:.6}", g.cos_mean);
            assert!(g.kl_mean <= 0.02, "{name}: mean KL {:.6}", g.kl_mean);
        }
    }

    /// The trunk's side of a drafted round on the real checkpoint: checkpoint,
    /// one batched forward over the span, roll back to an accepted prefix, for
    /// every prefix of every span a chain produces. Probed with the logits of
    /// the next three tokens, decoded one at a time.
    ///
    /// Nothing kept is bitwise the run that never forwarded the span. A kept
    /// prefix is graded against one-token decode of the same tokens, which is
    /// not bitwise by design (a batch and a decode step write the same state
    /// through different kernels, and this checkpoint amplifies rounding): it
    /// must pick the same tokens wherever plain decode's own margin is clear and
    /// stay inside the bar, and a state one token short of the prefix must read
    /// far outside it.
    #[test]
    #[ignore = "needs the cached checkpoint and an oracle dump"]
    fn a_batched_verify_rolls_back_to_every_accepted_prefix_on_the_real_checkpoint() {
        rollbacks_land_on_the_accepted_prefix(TRAJECTORIES[0], 200, 0.999, 1e-4, 0.95, 4e-4);
    }

    /// The same with the span past the indexer's budget, where a decode step
    /// attends over the 2048 rows the indexer selects and the rollback has
    /// the indexer's cache and its block plane to restore as well.
    #[test]
    #[ignore = "needs the cached checkpoint and the long oracle dump"]
    fn a_batched_verify_rolls_back_above_the_indexers_budget() {
        rollbacks_land_on_the_accepted_prefix(
            LONG,
            BUDGET + 52,
            ABOVE_COS_BAR,
            ABOVE_KL_BAR,
            ABOVE_WRONG_BAR,
            ABOVE_WRONG_KL,
        );
    }

    fn rollbacks_land_on_the_accepted_prefix(
        name: &str,
        base: usize,
        cos_bar: f64,
        kl_bar: f64,
        wrong_bar: f64,
        wrong_kl: f64,
    ) {
        let device = Device::new_metal(0).expect("a Metal device");
        let trunk = hub::cached_model(Model::Qwen4_35BA3B)
            .expect("the Qwen4-35B-A3B checkpoint is not in the Hugging Face cache");
        let mut model = crate::model::XwenModel::load(
            crate::checkpoint::CheckpointSource::Gguf(crate::gguf::open(&trunk, &device).unwrap()),
            ExpertRunner::Fused,
            4096,
        )
        .unwrap();
        let (ids, vocab) = reference_ids(name);
        const PROBES: usize = 3;
        let toks = |a: usize, b: usize| Tensor::new(&ids[a..b], &device).unwrap();
        let probe = |model: &mut crate::model::XwenModel, first: usize, pos: usize| -> Vec<f32> {
            let mut out = Vec::new();
            for i in 0..PROBES {
                out.extend(host(
                    &model
                        .forward(&toks(first + i, first + i + 1), pos + i)
                        .unwrap(),
                ));
            }
            out
        };
        // The prompt once; every case below starts from this snapshot.
        model.forward(&toks(0, base), 0).unwrap();
        let start = model.take_cache_snapshot().unwrap();

        let (mut worst, mut worst_kl, mut nearest_wrong) = (1f64, 0f64, 0f64);
        let mut nearest_wrong_kl = f64::INFINITY;
        let mut outside = Vec::new();
        for span in 2..=5usize {
            for commit in 0..=span {
                model.restore_cache_snapshot(&start).unwrap();
                for p in base..base + commit {
                    model.forward(&toks(p, p + 1), p).unwrap();
                }
                let want = probe(&mut model, base + commit, base + commit);

                model.restore_cache_snapshot(&start).unwrap();
                let ckpt = model.kv_checkpoint(span).unwrap();
                let arms = crate::ops::thread_verify_span_arms();
                model
                    .forward_all_logits(&toks(base, base + span), base)
                    .unwrap();
                assert_eq!(
                    crate::ops::thread_verify_span_arms(),
                    (arms.0, arms.1 + 1),
                    "the span was forwarded as one batch, the arm this test grades"
                );
                model.kv_rollback(&ckpt, commit).unwrap();
                assert_eq!(model.cache_len(), base + commit);
                let got = probe(&mut model, base + commit, base + commit);

                if commit == 0 {
                    assert!(
                        got == want,
                        "span {span}: a fully rejected span left a trace"
                    );
                }
                let g = grade(&got, &want, vocab);
                worst = worst.min(g.cos_min);
                worst_kl = worst_kl.max(g.kl_max);
                eprintln!("span {span} commit {commit}: {g:?}");
                if !(g.argmax_same == g.rows && g.cos_min >= cos_bar && g.kl_max <= kl_bar) {
                    outside.push(format!("span {span} commit {commit}: {g:?}"));
                }

                // The bracket: the accepted prefix one token short, probed with
                // the same tokens one position early.
                if commit > 0 {
                    model.restore_cache_snapshot(&start).unwrap();
                    for p in base..base + commit - 1 {
                        model.forward(&toks(p, p + 1), p).unwrap();
                    }
                    let wrong = probe(&mut model, base + commit, base + commit - 1);
                    let w = grade(&wrong, &want, vocab);
                    nearest_wrong = nearest_wrong.max(w.cos_min);
                    nearest_wrong_kl = nearest_wrong_kl.min(w.kl_max);
                    // Outside on both measures: on a text that repeats itself
                    // a prefix one token short keeps a high cosine, and the
                    // divergence is what still tells it from the right one.
                    if w.cos_min > wrong_bar || w.kl_max < wrong_kl {
                        outside.push(format!(
                            "span {span} commit {commit}: a prefix one token short reads {w:?}"
                        ));
                    }
                }
            }
        }
        eprintln!(
            "{name} from {base}: lowest cosine after a rollback {worst:.6}, largest KL \
             {worst_kl:.2e}; nearest wrong prefix cosine {nearest_wrong:.3}, KL \
             {nearest_wrong_kl:.2e}"
        );
        assert!(
            outside.is_empty(),
            "outside cosine {cos_bar} or KL {kl_bar}, or a wrong prefix above cosine {wrong_bar} \
             or below KL {wrong_kl}:\n{}",
            outside.join("\n")
        );
    }

    /// What a verify row is against the plain step it stands in for: the two
    /// arms of a greedy equivalence check, row by row. Spans are tiled over a
    /// trajectory and fully committed, and every span is also decoded one
    /// token at a time FROM THE SAME STATE, so a row is compared with the step
    /// plain decode would have taken there and not with a run that parted ways
    /// earlier.
    ///
    /// A row is not bitwise its plain step and is not meant to be: a batch and
    /// a decode step are different kernels, and on this checkpoint a near-tie
    /// in a top-8 router moves a top-five logit by tenths. What this holds is
    /// that it is rounding and nothing positional: the typical row within a
    /// few thousandths of a logit at every place in a span, the rows that
    /// parted on a near tie within the bars, and no argmax overturned where
    /// plain decode's margin was outside the replay gate's band.
    ///
    /// The drift it prints is the other half of why a drafted run is not
    /// token-identical to a plain one here: the same rows against a run that
    /// decoded plainly from the prompt on. Every batch leaves state a rounding
    /// away from what decode steps would have left, and the difference
    /// compounds.
    #[test]
    #[ignore = "needs the cached checkpoint and an oracle dump"]
    fn verify_rows_are_plain_steps_to_rounding_on_the_real_checkpoint() {
        verify_rows_against_plain_steps(&TRAJECTORIES, 64, 240, ROW_BARS);
    }

    /// The same rows past the indexer's budget.
    #[test]
    #[ignore = "needs the cached checkpoint and the long oracle dump"]
    fn verify_rows_are_plain_steps_above_the_indexers_budget() {
        verify_rows_against_plain_steps(&[LONG], BUDGET + 52, 240, LONG_ROW_BARS);
    }

    /// The long text again with the span below the budget, on a stretch where
    /// few rows part from their plain step: it reads inside the short
    /// fixtures' bars and is held to them.
    #[test]
    #[ignore = "needs the cached checkpoint and the long oracle dump"]
    fn verify_rows_are_plain_steps_on_the_long_text_below_the_budget() {
        verify_rows_against_plain_steps(&[LONG], 600, 240, ROW_BARS);
    }

    /// Bars for a verify row against the plain step from the same state, as
    /// the largest difference over plain's top five logits. Read on
    /// 2026-12-11 over 1920 rows: median 0.0004, p99 0.19, largest 0.74. The
    /// median bar is what a wrong kernel or a misplaced row breaks; the p99
    /// bar is the width of this checkpoint's router near-ties.
    const ROW_BARS: RowBars = RowBars {
        median: 0.002,
        p99: 0.4,
        max: 2.0,
    };

    /// What a run of verify rows is held to, as the largest difference over
    /// plain's top five logits: the typical row, the width of the rows that
    /// parted from their step on a near tie, and a ceiling no near tie
    /// reaches and a misplaced row passes at once.
    #[derive(Clone, Copy)]
    struct RowBars {
        median: f32,
        p99: f32,
        max: f32,
    }
    /// Hard mismatches allowed: a row whose argmax is not the plain step's
    /// although plain held its pick by the band or more. None was seen in 1920
    /// rows; the largest single delta seen is above the band, so one can occur
    /// on rounding alone and two in a run is the first count that is not that.
    const ROW_HARD_ALLOWED: usize = 1;
    /// The row bars on the long text from position 2100. Read on 2026-12-12
    /// over 960 rows: median 0.0016, p99 0.87, largest 2.14, no argmax change.
    /// The same text from position 600 reads 0.0006 and 0.093 and takes the
    /// short fixtures' bars.
    ///
    /// The indexer's budget is not what separates the two. Spans of five rows
    /// every 20 positions from 600 to 3820 read alike on both sides of it: rows
    /// after a span's first at median 0.0015 and p99 0.98 below the budget (288
    /// rows) and 0.0017 and 0.76 above it (356), a quarter of them parting from
    /// their plain step by more than rounding on either side; the stretch from
    /// 600 is a quiet one. Handing a batched row the blocks its plain step
    /// kept moves none of those figures, so the indexer's cut is one more near
    /// tie beside the routers' and not a second rule.
    ///
    /// Rows after a span's first carry the width because a row that parts
    /// leaves DeltaNet state and keys the later rows of its span read: a first
    /// row parts on one span in twenty to one in ten, a later row on one in
    /// four.
    const LONG_ROW_BARS: RowBars = RowBars {
        median: 0.004,
        p99: 1.5,
        max: 4.0,
    };
    /// The rollback bars past the budget, on a text that repeats itself, where
    /// a prefix one token short reads close: cosine 0.9949 at worst for the
    /// right prefix with KL at most 1.9e-7, and 0.956 for the nearest wrong
    /// one with KL 8e-5.
    const ABOVE_COS_BAR: f64 = 0.99;
    const ABOVE_KL_BAR: f64 = 1e-5;
    const ABOVE_WRONG_BAR: f64 = 0.98;
    const ABOVE_WRONG_KL: f64 = 4e-5;

    fn verify_rows_against_plain_steps(names: &[&str], base: usize, tokens: usize, bars: RowBars) {
        let device = Device::new_metal(0).expect("a Metal device");
        let trunk = hub::cached_model(Model::Qwen4_35BA3B)
            .expect("the Qwen4-35B-A3B checkpoint is not in the Hugging Face cache");
        let mut model = crate::model::XwenModel::load(
            crate::checkpoint::CheckpointSource::Gguf(crate::gguf::open(&trunk, &device).unwrap()),
            ExpertRunner::Fused,
            4096,
        )
        .unwrap();
        const BAND: f32 = 0.5;
        let top5 = |row: &[f32]| -> Vec<usize> {
            let mut idx: Vec<usize> = (0..row.len()).collect();
            idx.sort_by(|a, b| row[*b].total_cmp(&row[*a]));
            idx.truncate(5);
            idx
        };
        let delta = |got: &[f32], want: &[f32]| -> f32 {
            top5(want)
                .iter()
                .map(|&t| (got[t] - want[t]).abs())
                .fold(0f32, f32::max)
        };
        let (mut flips, mut clear_flips) = (0usize, 0usize);
        let mut local: Vec<(usize, f32)> = Vec::new();
        let mut drift: Vec<f32> = Vec::new();
        for name in names {
            let (ids, vocab) = reference_ids(name);
            let n = (ids.len() - base).min(tokens) / 60 * 60;
            let toks = |a: usize, b: usize| Tensor::new(&ids[a..b], &device).unwrap();
            model.reset_cache().unwrap();
            model.forward(&toks(0, base), 0).unwrap();
            let start = model.take_cache_snapshot().unwrap();
            let from_the_prompt: Vec<Vec<f32>> = (base..base + n)
                .map(|p| host(&model.forward(&toks(p, p + 1), p).unwrap()))
                .collect();
            for span in [2usize, 3, 4, 5] {
                model.restore_cache_snapshot(&start).unwrap();
                for first in (base..base + n).step_by(span) {
                    let here = model.take_cache_snapshot().unwrap();
                    let plain: Vec<Vec<f32>> = (first..first + span)
                        .map(|p| host(&model.forward(&toks(p, p + 1), p).unwrap()))
                        .collect();
                    model.restore_cache_snapshot(&here).unwrap();
                    let ckpt = model.kv_checkpoint(span).unwrap();
                    let arms = crate::ops::thread_verify_span_arms();
                    let rows = host(
                        &model
                            .forward_all_logits(&toks(first, first + span), first)
                            .unwrap(),
                    );
                    assert_eq!(
                        crate::ops::thread_verify_span_arms(),
                        (arms.0, arms.1 + 1),
                        "the span was forwarded as one batch, the arm this test grades"
                    );
                    model.kv_rollback(&ckpt, span).unwrap();
                    for (i, got) in rows.chunks(vocab).enumerate() {
                        let want = &plain[i];
                        local.push((i, delta(got, want)));
                        drift.push(delta(got, &from_the_prompt[first - base + i]));
                        if argmax(got) != argmax(want) {
                            flips += 1;
                            let margin = want[argmax(want)] - want[argmax(got)];
                            eprintln!(
                                "{name} span {span} row {i} at {}: argmax differs, plain margin \
                                 {margin:.3}",
                                first + i
                            );
                            if margin >= BAND {
                                clear_flips += 1;
                            }
                        }
                    }
                }
            }
        }
        let quantile = |v: &mut Vec<f32>, q: f64| -> f32 {
            v.sort_by(f32::total_cmp);
            v[((v.len() - 1) as f64 * q) as usize]
        };
        let mut every: Vec<f32> = local.iter().map(|d| d.1).collect();
        let (median, p99) = (quantile(&mut every, 0.5), quantile(&mut every, 0.99));
        eprintln!(
            "{} rows against plain steps from the same state: median delta {median:.4}, p99 \
             {p99:.4}, max {:.4}; {flips} argmax changes, {clear_flips} against a plain margin of \
             {BAND} or more",
            every.len(),
            every[every.len() - 1]
        );
        eprintln!(
            "the same rows against plain decode from the prompt on: median {:.4}, p99 {:.4}",
            quantile(&mut drift, 0.5),
            quantile(&mut drift, 0.99)
        );
        let mut medians = Vec::new();
        for row in 0..5usize {
            let mut at: Vec<f32> = local.iter().filter(|d| d.0 == row).map(|d| d.1).collect();
            medians.push(quantile(&mut at, 0.5));
            eprintln!(
                "row {row}: {} rows, median {:.4}, p90 {:.4}",
                at.len(),
                medians[row],
                quantile(&mut at, 0.9)
            );
        }
        let max = every[every.len() - 1];
        assert!(
            median <= bars.median,
            "median top-five delta {median}, bar {}",
            bars.median
        );
        assert!(
            p99 <= bars.p99,
            "p99 top-five delta {p99}, bar {}",
            bars.p99
        );
        assert!(
            max <= bars.max,
            "largest top-five delta {max}, bar {}",
            bars.max
        );
        // The TYPICAL row at each place in a span is rounding, like the first:
        // each later place's median within three times the first's. The tail
        // is another matter and the p99 bar's: a later row inherits the state
        // of any earlier row of its span that parted on a near tie.
        assert!(
            medians.iter().all(|m| *m <= 3.0 * medians[0].max(0.0005)),
            "the median row at a later place in a span is over three times the first place's: \
             {medians:?}"
        );
        // The replay gate's form, with the plain step as the trajectory: a
        // mismatch is excused when plain held its pick by less than the band,
        // and hard otherwise.
        eprintln!(
            "teacher-forced along plain decode: {flips} mismatches in {} rows, {} excused under \
             the band, {clear_flips} hard",
            every.len(),
            flips - clear_flips
        );
        assert!(
            clear_flips <= ROW_HARD_ALLOWED,
            "{clear_flips} verify rows overturned a plain decision held by {BAND} or more"
        );
    }

    /// The head past the indexer's budget, against the oracle: its rows as the
    /// prefill sync batches them, and single rows with a second chain step,
    /// graded below 2048 tokens and above it apart and held to the same bars.
    /// Its own indexer selects from 2048 on, so a selection that differed from
    /// the reference's would show as the upper half reading worse than the
    /// lower. The oracle's chains are counted against the text as well, by
    /// half, so acceptance that falls with depth can be told from a head that
    /// is wrong there.
    #[test]
    #[ignore = "needs the cached sidecar and the long oracle dump"]
    fn the_head_matches_llama_cpp_above_the_indexers_budget() {
        let mut rig = rig();
        let r = reference(LONG);
        let n = r.ids.len();
        assert!(
            n > BUDGET + 256,
            "{LONG} holds {n} tokens, too few past {BUDGET}"
        );

        let (logits, carrier) = synced(&mut rig, &r, n, 64, Fusion::Shipped, 0);
        let cut = BUDGET * r.vocab;
        let below = grade(&logits[..cut], &r.logits[..cut], r.vocab);
        let above = grade(&logits[cut..], &r.logits[cut..], r.vocab);
        let wcut = BUDGET * r.width;
        let (c_below, c_above) = (
            rel_l2(&carrier[..wcut], &r.carrier[..wcut]),
            rel_l2(&carrier[wcut..], &r.carrier[wcut..]),
        );
        eprintln!("batched rows below {BUDGET}: {below:?}, carrier rel L2 {c_below:.5}");
        eprintln!("batched rows from {BUDGET}: {above:?}, carrier rel L2 {c_above:.5}");

        // Single rows and the second chain step, from the head as the batches
        // above left it at the budget.
        rig.head.reset().unwrap();
        let mut pos = 0;
        while pos < BUDGET {
            let m = 64.min(BUDGET - pos);
            let embed = rig.embed(&r.ids[pos..pos + m]);
            let h = rig.rows(&r.h[pos * r.width..(pos + m) * r.width], r.width);
            rig.head.sync(&embed, &h, pos).unwrap();
            pos += m;
        }
        let rows = 128usize;
        let (mut single, mut second) = (Vec::new(), Vec::new());
        for p in BUDGET..BUDGET + rows {
            let embed = rig.embed(&r.ids[p..p + 1]);
            let h = rig.rows(&r.h[p * r.width..(p + 1) * r.width], r.width);
            let out = rig.head.sync(&embed, &h, p).unwrap();
            single.extend(rig.logits(&out.head));
            let first = argmax(&r.logits[p * r.vocab..(p + 1) * r.vocab]) as u32;
            let step = rig
                .head
                .step(&rig.embed(&[first]), &out.carrier, p + 1)
                .unwrap();
            second.extend(rig.logits(&step.head));
            rig.head.draft_rollback().unwrap();
        }
        let at = BUDGET * r.vocab..(BUDGET + rows) * r.vocab;
        let single = grade(&single, &r.logits[at.clone()], r.vocab);
        let second = grade(&second, &r.logits2()[at], r.vocab);
        eprintln!("single rows from {BUDGET}: {single:?}");
        eprintln!("chain step 2 from {BUDGET}: {second:?}");

        // The oracle's own chains against the text, by half.
        let chains = reference_chains(LONG);
        for (what, range) in [("below", 0..BUDGET), ("from", BUDGET..n - 4)] {
            let (mut first, mut accepted, mut count) = (0usize, 0usize, 0usize);
            for p in range {
                let run = chains[p]
                    .iter()
                    .zip(&r.ids[p + 1..])
                    .take_while(|(a, b)| a == b)
                    .count();
                first += usize::from(run >= 1);
                accepted += run.min(3);
                count += 1;
            }
            eprintln!(
                "the oracle's chains {what} {BUDGET}: first token right at {:.3} of {count} \
                 positions, {:.3} accepted per depth-3 chain",
                first as f64 / count as f64,
                accepted as f64 / count as f64
            );
        }

        for (what, g) in [
            ("batched below the budget", &below),
            ("batched above the budget", &above),
            ("single above the budget", &single),
            ("chain step 2 above the budget", &second),
        ] {
            assert!(
                g.argmax_share() >= ARGMAX_BAR && g.cos_mean >= COS_BAR && g.kl_mean <= KL_BAR,
                "{what}: {g:?}"
            );
        }
        assert!(
            c_below <= 0.02 && c_above <= 0.02,
            "carrier rel L2 {c_below:.5} below the budget, {c_above:.5} above"
        );
    }

    /// What a drafted round's parts cost against one plain decode step, timed
    /// inside one process and interleaved along a trajectory: the plain step,
    /// a verify forward of k rows with its checkpoint, readback and rollback,
    /// a chain of d head steps with the lm head at each, and a head sync of n
    /// rows. An instrument, not a gate: it asserts nothing and prints medians.
    /// Run it from a pinned build, alone, under the GPU lock.
    #[test]
    #[ignore = "an instrument: needs the cached checkpoint, its sidecar and an oracle dump"]
    fn bench_round_costs() {
        use std::time::Instant;
        let device = Device::new_metal(0).expect("a Metal device");
        let repo = Model::Qwen4_35BA3B.repo();
        let sidecar = hub::cached_file(repo, SIDECAR).expect("the sidecar is not cached");
        let trunk = hub::cached_model(Model::Qwen4_35BA3B).expect("the checkpoint is not cached");
        let mut model = crate::model::XwenModel::load(
            crate::checkpoint::CheckpointSource::Gguf(crate::gguf::open(&trunk, &device).unwrap()),
            ExpertRunner::Fused,
            4096,
        )
        .unwrap();
        model.set_keep_carrier(true);
        let mut head = Qwen4MtpHead::load(
            &crate::gguf::open(&sidecar, &device).unwrap(),
            model.config(),
            ExpertRunner::Fused,
            &device,
            4096,
        )
        .unwrap();

        let name =
            std::env::var("XWEN_QWEN4_MTP_BENCH").unwrap_or_else(|_| "long-mixed".to_string());
        let r = reference(&name);
        let n = r.ids.len();
        let steps: usize = 200;
        let max_k = 5;
        let prompt = n - steps - max_k;
        let ids = |a: usize, b: usize| Tensor::new(&r.ids[a..b], &device).unwrap();
        let top = |logits: &Tensor| -> u32 {
            let id = logits.argmax_keepdim(candle_core::D::Minus1).unwrap();
            id.flatten_all()
                .unwrap()
                .to_dtype(DType::U32)
                .unwrap()
                .to_device(&Device::Cpu)
                .unwrap()
                .to_vec1::<u32>()
                .unwrap()[0]
        };

        // Prefill, and bring the head level with the trunk.
        model.forward(&ids(0, prompt), 0).unwrap();
        let carrier = model.take_carrier().unwrap();
        head.sync(&model.embed_ids(&r.ids[..prompt]).unwrap(), &carrier, 0)
            .unwrap();
        device.synchronize().unwrap();

        let mut plain = Vec::new();
        let mut verify = vec![Vec::new(); max_k + 1];
        let mut chain = vec![Vec::new(); 5];
        let mut sync = vec![Vec::new(); max_k + 1];
        let mut head_only = Vec::new();
        let mut lm_only = Vec::new();
        let ms = |t: Instant| t.elapsed().as_secs_f64() * 1000.0;

        for step in 0..steps {
            let p = prompt + step;
            // The two speculative arms swap places every step; the plain step
            // comes last because it is what moves the caches on.
            let arms = if step % 2 == 0 { [0, 1, 2] } else { [1, 0, 2] };
            for arm in arms {
                match arm {
                    // A verify forward of k rows, as a drafted round runs it.
                    0 => {
                        for k in 2..=max_k {
                            let t = Instant::now();
                            let ckpt = model.kv_checkpoint(k).unwrap();
                            let logits = model.forward_all_logits(&ids(p, p + k), p).unwrap();
                            let _host = logits
                                .to_dtype(DType::F32)
                                .unwrap()
                                .to_device(&Device::Cpu)
                                .unwrap();
                            let rows = model.take_carrier().unwrap();
                            model.kv_rollback(&ckpt, 0).unwrap();
                            device.synchronize().unwrap();
                            verify[k].push(ms(t));
                            // The head's sync of the kept rows, timed apart and rolled back.
                            let t = Instant::now();
                            let shifted =
                                Tensor::cat(&[head.carry(), &rows.narrow(0, 0, k - 1).unwrap()], 0)
                                    .unwrap();
                            head.step(&model.embed_ids(&r.ids[p..p + k]).unwrap(), &shifted, p)
                                .unwrap();
                            device.synchronize().unwrap();
                            sync[k].push(ms(t));
                            head.draft_rollback().unwrap();
                        }
                    }
                    // A chain of d head steps, lm head and device argmax at each,
                    // one readback at the end.
                    1 => {
                        for d in 1..=4usize {
                            let t = Instant::now();
                            let mut embed = model.embed_ids(&r.ids[p..p + 1]).unwrap();
                            let mut h = head.carry().clone();
                            let mut picks = Vec::new();
                            for s in 0..d {
                                let out = head.step(&embed, &h, p + s).unwrap();
                                let id = model
                                    .lm_head_row(&out.head)
                                    .unwrap()
                                    .argmax_keepdim(candle_core::D::Minus1)
                                    .unwrap();
                                embed = model.embed_rows(&id.flatten_all().unwrap()).unwrap();
                                h = out.carrier;
                                picks.push(id);
                            }
                            let _ids: Vec<u32> = Tensor::cat(&picks, 0)
                                .unwrap()
                                .flatten_all()
                                .unwrap()
                                .to_dtype(DType::U32)
                                .unwrap()
                                .to_device(&Device::Cpu)
                                .unwrap()
                                .to_vec1()
                                .unwrap();
                            chain[d].push(ms(t));
                            head.draft_rollback().unwrap();
                        }
                        // One chain step in its two halves, each drained on its
                        // own: the head layer, then the lm head with its argmax
                        // and readback. What a draft head that scored a
                        // shortlist instead of the vocabulary could save is the
                        // second figure, less the shortlist's own cost.
                        let embed = model.embed_ids(&r.ids[p..p + 1]).unwrap();
                        let h = head.carry().clone();
                        let t = Instant::now();
                        let out = head.step(&embed, &h, p).unwrap();
                        device.synchronize().unwrap();
                        head_only.push(ms(t));
                        head.draft_rollback().unwrap();
                        let t = Instant::now();
                        let _ = top(&model.lm_head_row(&out.head).unwrap());
                        lm_only.push(ms(t));
                    }
                    // The plain step, which also moves the trajectory on.
                    _ => {
                        let t = Instant::now();
                        let logits = model.forward(&ids(p, p + 1), p).unwrap();
                        let _ = top(&logits);
                        plain.push(ms(t));
                        let carrier = model.take_carrier().unwrap();
                        let t = Instant::now();
                        head.sync(&model.embed_ids(&r.ids[p..p + 1]).unwrap(), &carrier, p)
                            .unwrap();
                        device.synchronize().unwrap();
                        sync[1].push(ms(t));
                    }
                }
            }
        }

        let median = |v: &mut Vec<f64>| -> f64 {
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            v[v.len() / 2]
        };
        let t1 = median(&mut plain);
        println!(
            "BENCH trajectory {name}, context {prompt}..{}, {steps} steps",
            prompt + steps
        );
        println!("BENCH plain step: {t1:.3} ms (1.000)");
        for k in 2..=max_k {
            let v = median(&mut verify[k]);
            println!(
                "BENCH verify {k} rows: {v:.3} ms ({:.3} of a plain step)",
                v / t1
            );
        }
        for d in 1..=4 {
            let v = median(&mut chain[d]);
            println!(
                "BENCH chain depth {d}: {v:.3} ms ({:.3} of a plain step)",
                v / t1
            );
        }
        for (what, v) in [
            ("head layer alone", median(&mut head_only)),
            (
                "lm head, device argmax and readback alone (argmax only, no sampler)",
                median(&mut lm_only),
            ),
        ] {
            println!(
                "BENCH chain step, {what}: {v:.3} ms ({:.3} of a plain step)",
                v / t1
            );
        }
        for k in 1..=max_k {
            let v = median(&mut sync[k]);
            println!(
                "BENCH head sync {k} rows: {v:.3} ms ({:.3} of a plain step)",
                v / t1
            );
        }
    }

    // The sidecar checks and the input fusion, on synthetic files and weights.

    use super::super::tiny_gguf::{TinyGeometry, write_tiny_qwen4exp};
    use candle_core::quantized::gguf_file::{TensorInfo, Value};
    use candle_core::quantized::{GgmlDType, QTensor};

    /// A tiny target's config and the content of a sidecar made for it: the
    /// target's root tensors, `block_count` one higher with that last block
    /// full attention, one predict layer, and the head's tensors at
    /// `blk.<target layers>`. Metadata and tensor table only, which is all the
    /// checks read.
    fn tiny_pair(tag: &str) -> (XwenConfig, Content) {
        let dir = std::env::temp_dir().join(format!("xwen-qwen4-mtp-{}-{tag}", std::process::id()));
        let path = dir.join("tiny-qwen4exp.gguf");
        write_tiny_qwen4exp(&path, &TinyGeometry::default()).unwrap();
        let read = || Content::read(&mut std::fs::File::open(&path).unwrap()).unwrap();
        let target = XwenConfig::from_gguf(&read()).unwrap();
        let mut sidecar = read();
        std::fs::remove_dir_all(&dir).unwrap();

        let n = target.n_layer;
        let a = Arch::Qwen4Exp.key();
        let md = &mut sidecar.metadata;
        md.insert(format!("{a}.block_count"), Value::U32(n as u32 + 1));
        let recurrent = (0..=n)
            .map(|il| Value::Bool(il < n && target.layer_kind(il) != LayerKind::Full))
            .collect();
        md.insert(
            format!("{a}.attention.recurrent_layers"),
            Value::Array(recurrent),
        );
        let ratio = target.qwen4exp.as_ref().unwrap().indexer_compress_ratio;
        let Some(Value::Array(ratios)) = md.get_mut(&format!("{a}.attention.compress_ratios"))
        else {
            panic!("the tiny file writes no compress_ratios array");
        };
        ratios.push(Value::U32(ratio as u32));
        md.insert(format!("{a}.nextn_predict_layers"), Value::U32(1));

        sidecar
            .tensor_infos
            .retain(|name, _| !name.starts_with("blk."));
        for name in [
            "attn_norm.weight",
            "nextn.eh_proj.weight",
            "nextn.enorm.weight",
            "nextn.hnorm.weight",
        ] {
            add_tensor(&mut sidecar, &format!("blk.{n}.{name}"));
        }
        (target, sidecar)
    }

    fn add_tensor(content: &mut Content, name: &str) {
        content.tensor_infos.insert(
            name.to_string(),
            TensorInfo {
                ggml_dtype: GgmlDType::F32,
                shape: candle_core::Shape::from(vec![1usize]),
                offset: 0,
            },
        );
    }

    fn refusal(sidecar: &Content, target: &XwenConfig) -> String {
        match Qwen4MtpHead::check_sidecar(sidecar, target) {
            Ok(()) => panic!("the sidecar passed its checks"),
            Err(e) => format!("{e:#}"),
        }
    }

    /// The carry a sync keeps is one row in a buffer of one row, whatever the
    /// chunk it was cut from, and holds that row's values.
    #[test]
    fn the_kept_carry_does_not_hold_its_chunk() {
        let Some(device) = crate::test_support::metal_or_skip() else {
            return;
        };
        let (rows, width) = (512usize, 8192usize);
        let values: Vec<f32> = (0..rows * width)
            .map(|i| (i % 977) as f32 - 400.0)
            .collect();
        let carriers = Tensor::from_vec(values.clone(), (rows, width), &device).unwrap();
        let carry = carry_row(&carriers, rows - 1).unwrap();
        assert_eq!(carry.dims(), [1, width]);
        assert_eq!(
            carry.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
            values[(rows - 1) * width..]
        );
        let (guard, _) = carry.storage_and_layout();
        let candle_core::Storage::Metal(storage) = &*guard else {
            panic!("the carry is not on the Metal device");
        };
        let held = storage.buffer().length() as usize;
        assert!(
            held < 2 * width * 4,
            "the carry sits in a {held}-byte buffer; a row is {} bytes and the chunk {}",
            width * 4,
            rows * width * 4
        );
    }

    /// What the head asks admission for follows its geometry: every position
    /// costs the indexer's key planes and a rope row up front, and a K and a V
    /// row once the conversation reaches it. On the shipped geometry (one
    /// 128-wide key head in blocks of 4, 64 rotated dims, 2 KV heads of 256)
    /// that is 896 and 2048 bytes a position.
    /// The head's price is what a loaded head allocates: the K/V planes at
    /// the slots its cache starts with, and the indexer planes and the rope
    /// table at its context. Read off the tensors of a tiny head, at a
    /// context the block plane divides and at one it does not.
    #[test]
    fn the_heads_memory_is_priced_from_what_it_allocates() {
        let n = 262_144usize;
        assert_eq!(
            crate::qwen4exp::indexer::indexer_plane_bytes(128, 4, n) + n * 64 * 4,
            896 * n
        );
        let Some(device) = crate::test_support::metal_or_skip() else {
            return;
        };
        use super::super::tiny_gguf::write_tiny_qwen4exp_mtp_sidecar;
        let dir = std::env::temp_dir().join(format!("xwen-qwen4-mtp-{}-price", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let geo = TinyGeometry::default();
        let (trunk, sidecar) = (dir.join("tiny-qwen4exp.gguf"), dir.join("mtp-tiny.gguf"));
        write_tiny_qwen4exp(&trunk, &geo).unwrap();
        write_tiny_qwen4exp_mtp_sidecar(&sidecar, &geo).unwrap();
        let target =
            XwenConfig::from_gguf(&crate::gguf::open(&trunk, &device).unwrap().content).unwrap();
        let gguf = crate::gguf::open(&sidecar, &device).unwrap();
        let bytes = |t: &Tensor| (t.elem_count() * t.dtype().size_in_bytes()) as u64;
        // The last context is past the slots a head starts with: its K/V
        // planes stop at those, and only the context planes follow it.
        for max_ctx in [24usize, 41, INITIAL_KV_SLOTS + 500] {
            let head =
                Qwen4MtpHead::load(&gguf, &target, ExpertRunner::Reference, &device, max_ctx)
                    .unwrap();
            let LayerCache::Full { k, v, .. } = &head.cache else {
                panic!("the head's cache is a full-attention layer's");
            };
            let slots = head.cache.full_slots();
            assert_eq!(slots, max_ctx.min(INITIAL_KV_SLOTS));
            assert_eq!(bytes(k) + bytes(v), kv_bytes(&head.cfg, slots), "{max_ctx}");
            assert_eq!(
                (head.indexer_cache.plane_bytes() + head.attn.rope_table_bytes()) as u64,
                context_bytes(&head.cfg, max_ctx),
                "{max_ctx}"
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The head's weights are priced as the tensors of its own layer and
    /// nothing else in the sidecar: not the embedding and the head it copies
    /// from the target, and not a block whose index merely starts the same.
    #[test]
    fn the_heads_weights_are_its_own_layers_tensors() {
        let tensors = [
            ("token_embd.weight", 500u64),
            ("blk.40.attn_q.weight", 7),
            ("blk.40.nextn.eh_proj.weight", 11),
            ("blk.4.attn_q.weight", 100),
            ("blk.400.attn_q.weight", 1000),
            ("output.weight", 900),
        ];
        assert_eq!(head_weight_bytes(tensors.into_iter(), 40), 18);
        assert_eq!(head_weight_bytes(tensors.into_iter(), 41), 0);
    }

    #[test]
    fn a_sidecar_made_for_the_target_passes_its_checks() {
        let (target, sidecar) = tiny_pair("fits");
        Qwen4MtpHead::check_sidecar(&sidecar, &target).unwrap();
    }

    /// A growth the host refuses caps the head where its planes end, and is
    /// asked for only when the planes are short of the rows wanted.
    #[test]
    fn a_refused_growth_leaves_the_head_at_its_slots() {
        let never = |_: usize| -> Result<()> { panic!("no growth, nothing to admit") };
        assert_eq!(admitted_ctx(1024, 1000, 8192, never).unwrap(), 1000);
        assert_eq!(admitted_ctx(1024, 1024, 8192, never).unwrap(), 1024);
        // A context no longer than the planes is never a growth either.
        assert_eq!(admitted_ctx(1024, 5000, 1024, never).unwrap(), 1024);

        // One row past the planes doubles them, and the ask is for the
        // doubled planes, capped at the context.
        let mut asked = None;
        let grown = admitted_ctx(1024, 1025, 8192, |slots| {
            asked = Some(slots);
            Ok(())
        });
        assert_eq!((grown.unwrap(), asked), (1025, Some(2048)));
        let mut asked = None;
        let capped = admitted_ctx(1024, 4000, 1500, |slots| {
            asked = Some(slots);
            Ok(())
        });
        assert_eq!((capped.unwrap(), asked), (1500, Some(1500)));

        let refused = admitted_ctx(1024, 1025, 8192, |_| anyhow::bail!("no memory"));
        assert_eq!(refused.unwrap_err().to_string(), "no memory");
    }

    /// The head itself under a refusal, not only the arithmetic: it keeps its
    /// planes, its context becomes their length, asking again costs nothing,
    /// and a reset gives the loaded context back so the next conversation
    /// asks the host afresh and can grow.
    #[test]
    fn a_head_the_host_refuses_stops_at_its_planes_until_reset() {
        let Some(device) = crate::test_support::metal_or_skip() else {
            return;
        };
        use super::super::tiny_gguf::write_tiny_qwen4exp_mtp_sidecar;
        let dir =
            std::env::temp_dir().join(format!("xwen-qwen4-mtp-{}-refused", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let geo = TinyGeometry::default();
        let (trunk, sidecar) = (dir.join("tiny-qwen4exp.gguf"), dir.join("mtp-tiny.gguf"));
        write_tiny_qwen4exp(&trunk, &geo).unwrap();
        write_tiny_qwen4exp_mtp_sidecar(&sidecar, &geo).unwrap();
        let target =
            XwenConfig::from_gguf(&crate::gguf::open(&trunk, &device).unwrap().content).unwrap();
        let gguf = crate::gguf::open(&sidecar, &device).unwrap();
        let loaded = INITIAL_KV_SLOTS + 500;
        let mut head =
            Qwen4MtpHead::load(&gguf, &target, ExpertRunner::Reference, &device, loaded).unwrap();
        assert_eq!(
            (head.max_ctx(), head.cache.full_slots()),
            (loaded, INITIAL_KV_SLOTS)
        );

        // Room inside the planes is never a question to the host.
        head.reserve_with(INITIAL_KV_SLOTS, |_| panic!("no growth, nothing to admit"))
            .unwrap();
        assert_eq!(head.max_ctx(), loaded);

        // One row past them is, and a refusal is not an error.
        head.reserve_with(INITIAL_KV_SLOTS + 1, |_| anyhow::bail!("no memory"))
            .unwrap();
        assert_eq!(
            (head.max_ctx(), head.cache.full_slots()),
            (INITIAL_KV_SLOTS, INITIAL_KV_SLOTS)
        );
        // Capped, it does not ask again however far the target runs.
        head.reserve_with(loaded, |_| panic!("a capped head asked for memory"))
            .unwrap();
        assert_eq!(head.max_ctx(), INITIAL_KV_SLOTS);

        // A reset is a new conversation: the loaded context is back, and a
        // host with room now grows the planes to it.
        head.reset().unwrap();
        assert_eq!(head.max_ctx(), loaded);
        let mut asked = None;
        head.reserve_with(INITIAL_KV_SLOTS + 1, |slots| {
            asked = Some(slots);
            Ok(())
        })
        .unwrap();
        assert_eq!(asked, Some(loaded));
        assert_eq!((head.max_ctx(), head.cache.full_slots()), (loaded, loaded));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_sidecar_declares_exactly_one_predict_layer() {
        let key = "qwen4exp.nextn_predict_layers";
        let (target, mut sidecar) = tiny_pair("nextn");
        sidecar.metadata.insert(key.to_string(), Value::U32(2));
        let e = refusal(&sidecar, &target);
        assert!(e.contains("declares 2 predict layers"), "{e}");
        sidecar.metadata.remove(key);
        let e = refusal(&sidecar, &target);
        assert!(e.contains("no predict-layer count"), "{e}");
    }

    #[test]
    fn a_sidecar_stores_its_head_at_the_targets_block_and_no_other() {
        let (target, mut sidecar) = tiny_pair("block");
        let n = target.n_layer;
        // The whole head one block early, where its loader would not find it.
        let moved: Vec<String> = sidecar
            .tensor_infos
            .keys()
            .filter(|name| name.starts_with("blk."))
            .cloned()
            .collect();
        for name in &moved {
            sidecar.tensor_infos.remove(name);
            let early = name.replacen(&format!("blk.{n}."), &format!("blk.{}.", n - 1), 1);
            add_tensor(&mut sidecar, &early);
        }
        let e = refusal(&sidecar, &target);
        assert!(
            e.contains(&format!(
                "blk.{}.attn_norm.weight, outside block {n}",
                n - 1
            )),
            "{e}"
        );

        // The head where it belongs, beside a trunk block.
        let (target, mut sidecar) = tiny_pair("stray");
        add_tensor(&mut sidecar, "blk.0.attn_norm.weight");
        let e = refusal(&sidecar, &target);
        assert!(e.contains("blk.0.attn_norm.weight, outside block"), "{e}");

        // A block of the right index without the fusion's projection.
        let (target, mut sidecar) = tiny_pair("no-eh-proj");
        sidecar
            .tensor_infos
            .remove(&format!("blk.{n}.nextn.eh_proj.weight"));
        let e = refusal(&sidecar, &target);
        assert!(
            e.contains(&format!("has no blk.{n}.nextn.eh_proj.weight")),
            "{e}"
        );
    }

    #[test]
    fn a_sidecar_with_another_rope_is_refused() {
        for (tag, key, value) in [
            ("rope-base", "qwen4exp.rope.freq_base", Value::F32(1e6)),
            ("rope-dims", "qwen4exp.rope.dimension_count", Value::U32(8)),
        ] {
            let (target, mut sidecar) = tiny_pair(tag);
            sidecar.metadata.insert(key.to_string(), value);
            let e = refusal(&sidecar, &target);
            assert!(e.contains("the MTP sidecar's rope is"), "{key}: {e}");
        }
    }

    /// Uniform values in `[lo, hi)` from a fixed seed.
    fn uniform(seed: u64, n: usize, lo: f32, hi: f32) -> Vec<f32> {
        let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        (0..n)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                lo + (hi - lo) * ((state >> 40) as f32 / (1u64 << 24) as f32)
            })
            .collect()
    }

    /// The fusion against a host reference of the graph (qwen4exp.cpp:642-653):
    /// `enorm` on the embedding, ONE RMS over the whole carrier row, and per
    /// stream `eh_proj` over the normed embedding FIRST and that stream's
    /// slice of the normed carrier second. Both wrong graphs run without an
    /// error, and each must read far from the reference.
    #[test]
    fn the_input_fusion_is_embedding_first_over_one_rms_of_the_carrier() {
        let dev = Device::Cpu;
        let (hidden, hc, seq, eps) = (8usize, 4usize, 3usize, 1e-6f64);
        let we = uniform(1, hidden, 0.5, 1.5);
        let wh = uniform(2, hc * hidden, 0.5, 1.5);
        let w = uniform(3, hidden * 2 * hidden, -0.5, 0.5);
        let e = uniform(4, seq * hidden, -3.0, 3.0);
        // Streams at scales 1, 5, 9 and 13, so one RMS per stream reads far
        // from one over the row.
        let mut h = uniform(5, seq * hc * hidden, -1.0, 1.0);
        for (i, v) in h.iter_mut().enumerate() {
            *v *= 1.0 + 4.0 * ((i / hidden) % hc) as f32;
        }

        let rows = |v: &[f32], shape: (usize, usize)| Tensor::from_slice(v, shape, &dev).unwrap();
        let vector = |v: &[f32]| Tensor::from_slice(v, v.len(), &dev).unwrap();
        let fusion = InputFusion {
            enorm: RmsNorm::new(vector(&we), eps),
            hnorm: RmsNorm::new(vector(&wh), eps),
            hnorm_w: vector(&wh),
            eh_proj: QLinear::from_qtensor(Arc::new(
                QTensor::quantize(&rows(&w, (hidden, 2 * hidden)), GgmlDType::F32).unwrap(),
            ))
            .unwrap(),
            hc_count: hc,
            hidden,
            eps,
        };

        let rms = |x: &[f32], g: &[f32]| -> Vec<f64> {
            let ms = x.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / x.len() as f64;
            let r = 1.0 / (ms + eps).sqrt();
            x.iter()
                .zip(g)
                .map(|(v, g)| *v as f64 * r * *g as f64)
                .collect()
        };
        let mut want = vec![0f32; seq * hc * hidden];
        for r in 0..seq {
            let en = rms(&e[r * hidden..(r + 1) * hidden], &we);
            let hn = rms(&h[r * hc * hidden..(r + 1) * hc * hidden], &wh);
            for s in 0..hc {
                let cat: Vec<f64> = en
                    .iter()
                    .chain(&hn[s * hidden..(s + 1) * hidden])
                    .copied()
                    .collect();
                for o in 0..hidden {
                    let acc: f64 = (0..2 * hidden)
                        .map(|j| w[o * 2 * hidden + j] as f64 * cat[j])
                        .sum();
                    want[(r * hc + s) * hidden + o] = acc as f32;
                }
            }
        }

        let run = |f: Fusion| {
            host(
                &fusion
                    .forward(&rows(&e, (seq, hidden)), &rows(&h, (seq, hc * hidden)), f)
                    .unwrap(),
            )
        };
        let shipped = rel_l2(&run(Fusion::Shipped), &want);
        assert!(
            shipped < 1e-5,
            "the fusion reads {shipped:e} from the host graph"
        );
        for (what, f) in [
            ("hidden first", Fusion::HiddenFirst),
            ("per-stream hnorm", Fusion::PerStreamNorm),
        ] {
            let err = rel_l2(&run(f), &want);
            eprintln!("{what}: rel L2 {err:.4} from the host graph");
            assert!(err > 0.1, "{what} reads only {err:e} from the host graph");
        }
    }
}
