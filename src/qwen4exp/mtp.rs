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
use candle_core::{DType, Device, Module, Tensor};
use candle_nn::RmsNorm;

use crate::attention::{AttnBlock, AttnWeights};
use crate::config::{Arch, LayerKind, XwenConfig};
use crate::gguf::{GgufFile, QLinear, Weights};
use crate::kv_cache::LayerCache;
use crate::moe::MoeBlock;
use crate::ops::ExpertRunner;
use crate::rope::Rope;

use super::hc::{HcRead, hc_write};
use super::indexer::{IndexerCache, QsaIndexer};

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

/// The loaded head, with its own KV and indexer cache for its single layer.
pub struct Qwen4MtpHead {
    /// The sidecar's own config: 41 layers, of which the head is the last.
    cfg: XwenConfig,
    hc_count: usize,
    /// `nextn.enorm` `[hidden]`, on the token embedding.
    enorm: RmsNorm,
    /// `nextn.hnorm` `[hc_count * hidden]`, one RMS over the carrier row.
    hnorm: RmsNorm,
    #[cfg(test)]
    hnorm_w: Tensor,
    /// `nextn.eh_proj` `[hidden, 2 * hidden]`, applied per stream.
    eh_proj: QLinear,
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
    max_ctx: usize,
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
        check_against_target(&cfg, target)?;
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
        let rope = Arc::new(Rope::new(cfg.rope(), max_ctx, device)?);
        let indexer = QsaIndexer::load(&blk, &cfg, rope.clone())?;
        let indexer_cache = indexer.new_cache(max_ctx, device)?;

        Ok(Self {
            #[cfg(test)]
            hnorm_w: blk.dense_f32("nextn.hnorm")?,
            enorm: norm("nextn.enorm", cfg.hidden)?,
            hnorm: norm("nextn.hnorm", hc_count * cfg.hidden)?,
            eh_proj: blk.qlinear("nextn.eh_proj")?,
            hc_attn: HcRead::load(&blk, "hc_attn", &cfg, true)?,
            attn: AttnBlock::new(&blk, &cfg, il, rope, attn_weights)?,
            indexer,
            hc_ffn: HcRead::load(&blk, "hc_ffn", &cfg, true)?,
            moe: MoeBlock::new(&blk, &cfg, runner)?,
            hc_head: HcRead::load(&blk, "nextn.hc_head", &cfg, false)?,
            cache: LayerCache::new(&cfg, il, max_ctx.min(1024), device)?,
            indexer_cache,
            committed: 0,
            max_ctx,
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
        self.cache.ensure_full_capacity(pos + seq, self.max_ctx)?;

        // The fusion's output is the head's carrier. Nothing below re-adds
        // `embed` or `h`.
        let stream = self.fuse(embed, h, fusion)?;

        // A trunk layer from here to the head mixer (qwen4exp.cpp:656-664).
        let (x, inject) = self.hc_attn.read(&stream)?;
        let inject = inject.context("the head's hc_attn gate has no injection head")?;
        // Selection first: it appends this batch's raw indexer keys, at the
        // same `pos` the K/V append below does.
        let qsa = self.indexer.select(&x, &mut self.indexer_cache, pos)?;
        let mask = self.attn.prefill_mask(&self.cache, seq, pos)?;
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

    /// The input fusion: `eh_proj([enorm(e) ; hnorm(h)_s])` for every stream
    /// `s`, concatenated back into a carrier row.
    fn fuse(&self, embed: &Tensor, h: &Tensor, fusion: Fusion) -> Result<Tensor> {
        let (seq, hidden) = embed.dims2()?;
        let (h_seq, h_width) = h.dims2()?;
        ensure!(
            hidden == self.cfg.hidden,
            "fuse: the embedding is {hidden} wide, the head's hidden is {}",
            self.cfg.hidden
        );
        ensure!(
            h_width == self.carrier_width(),
            "fuse: the hidden is {h_width} wide but the head reads the {}-wide carrier ({} \
             streams of {}), the tensor before the tail mixer",
            self.carrier_width(),
            self.hc_count,
            self.cfg.hidden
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
                per_stream_rms(h, hc, hidden, self.cfg.rms_eps)?.broadcast_mul(&self.hnorm_w)?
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
        self.carry = carriers.narrow(0, seq - 1, 1)?.contiguous()?;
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
    //! test here is `#[ignore]`d, reads the real sidecar, and FAILS rather than
    //! skips when the sidecar or a dump is missing.

    use super::*;
    use crate::hub::{self, Model};

    const SIDECAR: &str = "mtp-Qwen4-35B-A3B-Q8_0.gguf";
    const REF_ENV: &str = "XWEN_QWEN4_MTP_REF_DIR";
    /// The trajectories the oracle is dumped on: a fixture's ids followed by
    /// llama.cpp's own greedy continuation of it.
    const TRAJECTORIES: [&str; 2] = ["code-short", "text-mixed"];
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
        /// Head logits of the second chain step from every position.
        logits2: Vec<f32>,
    }

    fn f32_file(path: &std::path::Path) -> Vec<f32> {
        let bytes =
            std::fs::read(path).unwrap_or_else(|e| panic!("reading {}: {e}", path.display()));
        bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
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
        let ids: Vec<u32> = meta["positions"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| p["id"].as_u64().unwrap() as u32)
            .collect();
        let vocab = meta["n_vocab"].as_u64().unwrap() as usize;
        let width = meta["n_embd_out"].as_u64().unwrap() as usize;
        let r = Reference {
            h: f32_file(&with("h.f32")),
            logits: f32_file(&with("mtp.f32")),
            carrier: f32_file(&with("mtp_h.f32")),
            logits2: f32_file(&with("mtp2.f32")),
            ids,
            vocab,
            width,
        };
        let n = r.ids.len();
        assert_eq!(r.h.len(), n * width);
        assert_eq!(r.logits.len(), n * vocab);
        assert_eq!(r.carrier.len(), n * width);
        assert_eq!(r.logits2.len(), n * vocab);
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
            let second = grade(&second, &r.logits2[..rows * r.vocab], r.vocab);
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
        for k in 1..=max_k {
            let v = median(&mut sync[k]);
            println!(
                "BENCH head sync {k} rows: {v:.3} ms ({:.3} of a plain step)",
                v / t1
            );
        }
    }
}
