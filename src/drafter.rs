//! The drafter seam: what the decode loops know about a speculative drafter,
//! independent of which kind is attached.
//!
//! Two kinds ship, and they are genuinely different shapes rather than two
//! implementations of one idea. DFlash is a block-diffusion drafter: it takes a
//! noise block of `block_size` masked positions and denoises them in one
//! non-causal forward, so its whole draft arrives at once and its context is fed
//! by the target's PRE-norm residual taps. MTP is a chain drafter: one extra
//! trunk-flavour layer stepped repeatedly, each step consuming its own previous
//! token and hidden, fed by the target's POST-final-norm hidden.
//!
//! The chain shape has two heads, one per graph: the Qwen 3.8 head over the dense
//! `qwen35` trunk and the Qwen4 head over the `qwen4exp` hyper-connection
//! carrier. They share a round ([`ChainHead`] is what it reads) and differ in
//! which of the target's hidden states feeds them and in what a step hands on.
//!
//! So this trait deliberately carries only what a decode loop needs to know
//! WITHOUT knowing which is attached — context length, rollback, capacity — and
//! the round itself branches on the enum. A trait wide enough to cover both
//! rounds would have to be a union of their inputs, and every caller would then
//! have to know which half applied, which is the knowledge it was supposed to
//! hide.

use anyhow::{Context, Result, anyhow};
use candle_core::Tensor;
use candle_core::quantized::gguf_file::Content;

use crate::config::Arch;
use crate::dflash::{DflashDrafter, DrafterImage, DrafterImageKind};
use crate::model::XwenModel;
use crate::mtp::MtpDrafter;
use crate::qwen4exp::mtp::Qwen4MtpHead;

/// Which shape of drafter a sidecar holds.
///
/// Named separately from the drafters themselves because it is asked before
/// either is loaded — by the hub, which sizes a cache from it, and by both
/// attach paths, which decide from it which graph to build.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DrafterKind {
    /// A DFlash block-diffusion sidecar: a small model of its own that proposes
    /// a whole block per forward.
    Dflash,
    /// A Qwen MTP head: one extra trunk-flavour layer, chained a few steps at a
    /// time.
    Mtp,
    /// The MTP head of a `qwen4exp` checkpoint: the same chain over the
    /// hyper-connection carrier, with a QSA indexer of its own.
    Qwen4Mtp,
}

impl DrafterKind {
    /// The name an error or a log line uses.
    pub fn name(self) -> &'static str {
        match self {
            DrafterKind::Dflash => "DFlash",
            DrafterKind::Mtp | DrafterKind::Qwen4Mtp => "MTP",
        }
    }

    /// The tag a cache image written by this kind carries, for a caller asking
    /// whether a stored record belongs to the drafter it has. `None` for a kind
    /// that writes no image: no stored record is its own, and a conversation
    /// restored from one re-syncs its head from a prefill.
    pub fn image_kind(self) -> Option<DrafterImageKind> {
        match self {
            DrafterKind::Dflash => Some(DrafterImageKind::Dflash),
            DrafterKind::Mtp => Some(DrafterImageKind::Mtp),
            DrafterKind::Qwen4Mtp => None,
        }
    }

    /// Refuse a drafter of this kind for a target of architecture `arch`.
    ///
    /// Asked of the file's KIND, before any geometry: a sidecar of the wrong
    /// kind can agree with a target on every width a geometry check compares
    /// (the Qwen3.6-35B-A3B DFlash sidecar and Qwen4-35B-A3B share the hidden
    /// size, the layer count its taps index and the vocabulary), and then
    /// fails every request at the first prefill, because the graph does not
    /// produce what that kind reads. DFlash reads PRE-norm residual taps and
    /// the 3.8 MTP head the post-final-norm hidden, which only the `qwen35` and
    /// `qwen35moe` stacks emit; the Qwen4 head reads the hyper-connection
    /// carrier, which only the `qwen4exp` stack has.
    ///
    /// The one rule for every attach path: the CLI's, serve's startup preflight
    /// and serve's per-load attach all reach it, so no path can accept a
    /// pairing another refuses.
    pub fn check_target_arch(self, arch: Arch) -> Result<()> {
        let fits = match self {
            DrafterKind::Dflash | DrafterKind::Mtp => matches!(arch, Arch::Dense | Arch::Moe),
            DrafterKind::Qwen4Mtp => arch == Arch::Qwen4Exp,
        };
        let drafter = match self {
            DrafterKind::Dflash => "a DFlash sidecar",
            DrafterKind::Mtp => "a qwen35 MTP head",
            DrafterKind::Qwen4Mtp => "a qwen4exp MTP head",
        };
        anyhow::ensure!(
            fits,
            "{drafter} cannot draft for a {} target, whose graph does not produce the hidden \
             state it reads",
            arch.key()
        );
        Ok(())
    }
}

/// Which kind of drafter an opened sidecar GGUF holds, or why it is not a
/// drafter at all.
///
/// The kind is decided by the FILE, never by the checkpoint being served: an
/// operator's `--draft <path>` may be either kind against any checkpoint, and a
/// classifier that consulted `hub::Model::drafter_kind` would build the wrong
/// graph for a file that says plainly what it is.
///
/// One function rather than one per entry point. The CLI and the server both
/// reach this, and two classifiers that disagreed would mean a sidecar accepted
/// at startup and refused at attach, or worse, loaded as the wrong kind by one
/// of them.
///
/// The archs identify themselves differently, which is the whole reason this
/// needs more than one line. A DFlash sidecar is its own architecture. An MTP
/// sidecar declares the arch of the model it EXTENDS, `qwen35` or `qwen4exp`,
/// so the arch alone does not identify one — the checkpoint it drafts for says
/// exactly the same thing, and a Qwen4 sidecar even carries its target's
/// `general.name` — and
/// what separates a sidecar from a target somebody pointed `--draft` at by
/// mistake is the head's own presence. Both the declared count and the head
/// tensor must be there: a file declaring `nextn_predict_layers` without the
/// tensors would pass a metadata-only check at startup and then fail at every
/// attach, which is the failure this refuses up front.
///
/// A checkpoint that keeps its head inside the trunk file passes both of those
/// and is still not a sidecar. It is refused here by its first trunk block,
/// the test [`is_mtp_sidecar`] applies, so the two cannot disagree about a
/// file: the head loaders read a sidecar's layout, and a whole checkpoint
/// named as the drafter is a wrong path, not a second way to ship a head.
pub fn classify(content: &Content) -> Result<DrafterKind> {
    let arch = content
        .metadata
        .get("general.architecture")
        .and_then(|v| v.to_string().ok())
        .cloned()
        .context("the drafter GGUF declares no general.architecture")?;
    match arch.as_str() {
        "dflash" => Ok(DrafterKind::Dflash),
        "qwen35" | "qwen4exp" => {
            if !declares_mtp_head(content, &arch) {
                let what = if arch == "qwen35" {
                    "dense qwen35"
                } else {
                    "qwen4exp"
                };
                anyhow::bail!(
                    "this GGUF is a {what} model, not a drafter: it declares no MTP head \
                     ({arch}.nextn_predict_layers)"
                );
            }
            anyhow::ensure!(
                carries_mtp_head(content),
                "this GGUF declares an MTP head ({arch}.nextn_predict_layers) but carries none of \
                 its tensors: no blk.N.nextn.eh_proj.weight is present"
            );
            anyhow::ensure!(
                !carries_trunk(content),
                "this GGUF is a {arch} checkpoint that carries its own MTP head, not a drafter \
                 sidecar: it holds the trunk from blk.0 on. A drafter is the sidecar file, the \
                 head's block alone (mtp-*.gguf)"
            );
            Ok(if arch == "qwen35" {
                DrafterKind::Mtp
            } else {
                DrafterKind::Qwen4Mtp
            })
        }
        other => anyhow::bail!(
            "a drafter must be a DFlash sidecar (\"dflash\") or an MTP sidecar (\"qwen35\" or \
             \"qwen4exp\" with an MTP head); this GGUF declares {other:?}"
        ),
    }
}

/// Whether the file declares an MTP head for the architecture it names.
fn declares_mtp_head(content: &Content, arch: &str) -> bool {
    content
        .metadata
        .get(&format!("{arch}.nextn_predict_layers"))
        .and_then(|v| v.to_u32().ok())
        .is_some_and(|n| n >= 1)
}

/// Whether this GGUF is an MTP sidecar rather than a checkpoint: it declares a
/// head, carries the head's tensors, and carries no trunk.
///
/// Asked of a file somebody named as the MODEL. A sidecar declares its
/// target's architecture, and the Qwen4 one its target's `general.name` too,
/// so every identity rule reads it as the checkpoint it extends; without this
/// the load fails late, on whichever trunk tensor it looks for first.
///
/// The trunk is what separates the two files that carry a head: a sidecar
/// holds only the head's block (and the embedding and lm head it shares),
/// while a conversion that kept the head INSIDE the checkpoint (llama.cpp's
/// converter without `--no-nextn`) also holds `blk.0` onward, and is a
/// checkpoint that happens to bring its own head.
pub fn is_mtp_sidecar(content: &Content) -> bool {
    let arch = content
        .metadata
        .get("general.architecture")
        .and_then(|v| v.to_string().ok());
    arch.is_some_and(|arch| declares_mtp_head(content, arch))
        && carries_mtp_head(content)
        && !carries_trunk(content)
}

/// What kind of drafter sidecar this GGUF is, by the name a person reads, or
/// `None` for a checkpoint or anything else.
///
/// Asked by `xwen inspect`, which describes a sidecar as a sidecar and never
/// by the identity rules of the checkpoint it drafts for: an MTP one would
/// read as its target, and a DFlash one is no architecture those rules know.
pub fn sidecar_kind_name(content: &Content) -> Option<&'static str> {
    let arch = content
        .metadata
        .get("general.architecture")
        .and_then(|v| v.to_string().ok());
    if arch.is_some_and(|arch| arch == "dflash") {
        Some("DFlash")
    } else if is_mtp_sidecar(content) {
        Some("MTP")
    } else {
        None
    }
}

/// Whether the file holds the first trunk block, which every checkpoint has
/// and no sidecar does.
fn carries_trunk(content: &Content) -> bool {
    content
        .tensor_infos
        .keys()
        .any(|name| name.starts_with("blk.0."))
}

/// Whether the head's own tensors are in the file.
///
/// The suffix is `.nextn.eh_proj.weight`, not `.nextn.eh_proj`: GGUF names a
/// projection's weight plane with the `.weight` on the end, and a probe without
/// it matches nothing at all — which is a check that silently always says no.
fn carries_mtp_head(content: &Content) -> bool {
    content
        .tensor_infos
        .keys()
        .any(|name| name.starts_with("blk.") && name.ends_with(".nextn.eh_proj.weight"))
}

/// The operations a decode loop performs on a drafter without caring which kind
/// it is: how much context it holds, how to give some back, and how far it can
/// draft.
pub(crate) trait DrafterOps {
    /// Positions the drafter's own cache holds — never advanced by drafting
    /// itself, only by the sync that commits accepted tokens.
    fn committed_len(&self) -> usize;
    /// Give back context after a partial accept. Cheap on both kinds: the
    /// rejected rows sit past the length and the next write overwrites them.
    fn truncate(&mut self, len: usize) -> Result<()>;
    /// Drop all context (a new conversation, or a cache the engine reset).
    fn reset(&mut self) -> Result<()>;
    /// Positions the drafter's cache is sized for, which is also the depth past
    /// which speculation stops.
    fn max_ctx(&self) -> usize;
}

/// What one step of a chain head hands back.
pub(crate) struct ChainStep {
    /// The row the lm head reads, `[seq, hidden]`.
    pub head: Tensor,
    /// What the next chain step takes as its `h`.
    pub next: Tensor,
}

/// A chain drafter as the MTP round sees it: one extra trunk layer stepped from
/// the target's last committed state, fed by ONE of the target's hidden states.
///
/// The two heads differ in exactly the things this names. The Qwen 3.8 head
/// reads the post-final-norm hidden and feeds a step's output to both the lm
/// head and the next step; the Qwen4 head reads the hyper-connection carrier
/// from before the tail mixer, and a step yields a mixed row for the lm head
/// beside the carrier the next step continues from.
pub(crate) trait ChainHead {
    fn committed_len(&self) -> usize;
    /// Positions the head can hold. Read it after [`Self::reserve`], which
    /// can lower it.
    fn max_ctx(&self) -> usize;
    /// Ask for room for rows up to position `upto` before sizing a batch from
    /// [`Self::max_ctx`]. A head that grows its cache on demand does it here,
    /// and one the host refuses the memory for lowers its context to what it
    /// holds instead of failing: the reply goes on without drafts past it.
    fn reserve(&mut self, _upto: usize) -> Result<()> {
        Ok(())
    }
    /// A sanity ceiling on chain depth, whatever `--draft-max` says.
    fn max_chain_len(&self) -> usize;
    /// The target's hidden at the last committed position, which a chain's
    /// first step reads.
    fn carry(&self) -> &Tensor;
    /// One step at `pos`. The rows it writes are scratch until a sync.
    fn chain_step(&mut self, embed: &Tensor, h: &Tensor, pos: usize) -> Result<ChainStep>;
    /// Commit rows for tokens at `[pos, pos + n)` from the target's hiddens at
    /// those same positions; the head owns the shift by one.
    fn chain_sync(&mut self, embed: &Tensor, hiddens: &Tensor, pos: usize) -> Result<()>;
    /// Give back every row a chain wrote past the committed length.
    fn draft_rollback(&mut self) -> Result<()>;
    /// The hidden this head is fed, taken from the forward that just ran:
    /// `[seq, width]` f32. Absent means the capture was never armed, which with
    /// a head attached is a wiring bug and not a state a round can carry on
    /// from: the head would sync against nothing.
    fn take_target_hidden(&self, model: &mut XwenModel) -> Result<Tensor>;
}

impl ChainHead for MtpDrafter {
    fn committed_len(&self) -> usize {
        MtpDrafter::committed_len(self)
    }
    fn max_ctx(&self) -> usize {
        MtpDrafter::max_ctx(self)
    }
    fn max_chain_len(&self) -> usize {
        MtpDrafter::max_chain_len(self)
    }
    fn carry(&self) -> &Tensor {
        MtpDrafter::carry(self)
    }
    fn chain_step(&mut self, embed: &Tensor, h: &Tensor, pos: usize) -> Result<ChainStep> {
        let out = self.step(embed, h, pos)?;
        Ok(ChainStep {
            head: out.clone(),
            next: out,
        })
    }
    fn chain_sync(&mut self, embed: &Tensor, hiddens: &Tensor, pos: usize) -> Result<()> {
        self.sync(embed, hiddens, pos).map(|_| ())
    }
    fn draft_rollback(&mut self) -> Result<()> {
        MtpDrafter::draft_rollback(self)
    }
    fn take_target_hidden(&self, model: &mut XwenModel) -> Result<Tensor> {
        model.take_post_norm_hidden().ok_or_else(|| {
            anyhow!(
                "an MTP head is attached but the last forward kept no post-final-norm hidden; \
                 the capture was not armed"
            )
        })
    }
}

impl ChainHead for Qwen4MtpHead {
    fn committed_len(&self) -> usize {
        Qwen4MtpHead::committed_len(self)
    }
    fn max_ctx(&self) -> usize {
        Qwen4MtpHead::max_ctx(self)
    }
    fn reserve(&mut self, upto: usize) -> Result<()> {
        Qwen4MtpHead::reserve(self, upto)
    }
    fn max_chain_len(&self) -> usize {
        Qwen4MtpHead::max_chain_len(self)
    }
    fn carry(&self) -> &Tensor {
        Qwen4MtpHead::carry(self)
    }
    fn chain_step(&mut self, embed: &Tensor, h: &Tensor, pos: usize) -> Result<ChainStep> {
        let out = self.step(embed, h, pos)?;
        Ok(ChainStep {
            head: out.head,
            next: out.carrier,
        })
    }
    fn chain_sync(&mut self, embed: &Tensor, hiddens: &Tensor, pos: usize) -> Result<()> {
        self.sync(embed, hiddens, pos).map(|_| ())
    }
    fn draft_rollback(&mut self) -> Result<()> {
        Qwen4MtpHead::draft_rollback(self)
    }
    fn take_target_hidden(&self, model: &mut XwenModel) -> Result<Tensor> {
        model.take_carrier().ok_or_else(|| {
            anyhow!(
                "a qwen4exp MTP head is attached but the last forward kept no carrier; the \
                 capture was not armed"
            )
        })
    }
}

/// The drafter a generator has attached, if any.
pub enum AttachedDrafter {
    /// The DFlash block-diffusion sidecar (both Qwen 3.6 checkpoints).
    Dflash(DflashDrafter),
    /// The Qwen 3.8 MTP head.
    Mtp(MtpDrafter),
    /// The Qwen4-35B-A3B MTP head.
    Qwen4Mtp(Qwen4MtpHead),
}

impl AttachedDrafter {
    /// Which kind this is: for log lines and stats that name it, and for a
    /// caller deciding whether a stored cache image belongs to this drafter.
    pub fn kind(&self) -> DrafterKind {
        match self {
            AttachedDrafter::Dflash(_) => DrafterKind::Dflash,
            AttachedDrafter::Mtp(_) => DrafterKind::Mtp,
            AttachedDrafter::Qwen4Mtp(_) => DrafterKind::Qwen4Mtp,
        }
    }

    /// The DFlash drafter, for the round code that speaks its block-diffusion
    /// shape (noise blocks, tap injection).
    pub(crate) fn as_dflash_mut(&mut self) -> Option<&mut DflashDrafter> {
        match self {
            AttachedDrafter::Dflash(d) => Some(d),
            AttachedDrafter::Mtp(_) | AttachedDrafter::Qwen4Mtp(_) => None,
        }
    }

    /// The chain head, for the round code that speaks the chain shape,
    /// whichever graph it runs.
    pub(crate) fn as_chain_mut(&mut self) -> Option<&mut dyn ChainHead> {
        match self {
            AttachedDrafter::Mtp(m) => Some(m),
            AttachedDrafter::Qwen4Mtp(m) => Some(m),
            AttachedDrafter::Dflash(_) => None,
        }
    }

    /// Whether the attached drafter chains, and so takes the MTP round.
    pub(crate) fn is_chain(&self) -> bool {
        match self {
            AttachedDrafter::Mtp(_) | AttachedDrafter::Qwen4Mtp(_) => true,
            AttachedDrafter::Dflash(_) => false,
        }
    }

    /// Export the drafter's cache for the prefix-cache tier. Both kinds write a
    /// [`DrafterImage`], which carries the kind that wrote it — the two records
    /// share a tag (`serve::disk_cache`'s `TAG_DRAFTER`) and not a layout, so an
    /// image can only ever be imported back into its own kind.
    pub fn export_cache(&self) -> Result<Option<DrafterImage>> {
        match self {
            AttachedDrafter::Dflash(d) => d.export_cache().map(Some),
            AttachedDrafter::Mtp(m) => m.export_cache().map(Some),
            // No image: a conversation restored without one re-syncs this
            // head from a prefill.
            AttachedDrafter::Qwen4Mtp(_) => Ok(None),
        }
    }

    /// Host bytes one committed position adds to [`Self::export_cache`]'s
    /// image, or `None` for a kind that writes none. Read off the attached
    /// drafter's own geometry, which is the file's: a sidecar attached by path
    /// need not be the kind or the size the target's registry entry names.
    pub fn image_bytes_per_token(&self) -> Option<usize> {
        match self {
            AttachedDrafter::Dflash(d) => Some(d.image_bytes_per_token()),
            AttachedDrafter::Mtp(m) => Some(m.image_bytes_per_token()),
            AttachedDrafter::Qwen4Mtp(_) => None,
        }
    }

    /// Import a stored cache prefix.
    ///
    /// The two kinds differ in what a PARTIAL import means. A block drafter's
    /// rows are each a function of their own position's taps, so any prefix of
    /// an image restores a usable drafter. The MTP head's next row needs the
    /// target hidden at the position before it, and an image carries exactly one
    /// such hidden — the one at its own end — so it resumes at that position or
    /// not at all, and says so.
    pub fn import_cache(&mut self, image: &DrafterImage, pos: usize) -> Result<()> {
        match self {
            AttachedDrafter::Dflash(d) => d.import_cache(image, pos),
            AttachedDrafter::Mtp(m) => m.import_cache(image, pos),
            AttachedDrafter::Qwen4Mtp(_) => anyhow::bail!(
                "the qwen4exp MTP head writes no cache image and cannot import a {} one",
                image.kind().name()
            ),
        }
    }
}

impl DrafterOps for AttachedDrafter {
    fn committed_len(&self) -> usize {
        match self {
            AttachedDrafter::Dflash(d) => d.committed_len(),
            AttachedDrafter::Mtp(m) => m.committed_len(),
            AttachedDrafter::Qwen4Mtp(m) => m.committed_len(),
        }
    }

    fn truncate(&mut self, len: usize) -> Result<()> {
        match self {
            AttachedDrafter::Dflash(d) => d.truncate(len),
            AttachedDrafter::Mtp(m) => m.truncate(len),
            AttachedDrafter::Qwen4Mtp(m) => m.truncate(len),
        }
    }

    fn reset(&mut self) -> Result<()> {
        match self {
            AttachedDrafter::Dflash(d) => {
                d.reset();
                Ok(())
            }
            AttachedDrafter::Mtp(m) => m.reset(),
            AttachedDrafter::Qwen4Mtp(m) => m.reset(),
        }
    }

    fn max_ctx(&self) -> usize {
        match self {
            AttachedDrafter::Dflash(d) => d.max_ctx(),
            AttachedDrafter::Mtp(m) => m.max_ctx(),
            AttachedDrafter::Qwen4Mtp(m) => m.max_ctx(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::quantized::GgmlDType;
    use candle_core::quantized::gguf_file::{TensorInfo, Value, VersionedMagic};
    use std::collections::HashMap;

    /// A GGUF header with chosen metadata and tensor names, which is all the
    /// classifier reads. Cheap enough that every arm gets its own — no file, no
    /// device, no weights.
    fn header(
        arch: &str,
        nextn: Option<u32>,
        tensors: &[&str],
    ) -> candle_core::quantized::gguf_file::Content {
        let mut metadata = HashMap::new();
        metadata.insert(
            "general.architecture".to_string(),
            Value::String(arch.to_string()),
        );
        if let Some(n) = nextn {
            metadata.insert(format!("{arch}.nextn_predict_layers"), Value::U32(n));
        }
        let tensor_infos = tensors
            .iter()
            .map(|name| {
                (
                    name.to_string(),
                    TensorInfo {
                        ggml_dtype: GgmlDType::F32,
                        shape: candle_core::Shape::from(1),
                        offset: 0,
                    },
                )
            })
            .collect();
        candle_core::quantized::gguf_file::Content {
            magic: VersionedMagic::GgufV3,
            metadata,
            tensor_infos,
            tensor_data_offset: 0,
        }
    }

    /// A Qwen4 sidecar is told from its own target the way the Qwen 3.8 one is,
    /// by the declaration and the tensors together, under its own
    /// architecture's key. The target declares the same architecture and the
    /// sidecar carries the target's name, so nothing else separates them.
    #[test]
    fn a_qwen4exp_sidecar_is_its_own_kind_and_its_trunk_is_not_a_drafter() {
        let sidecar = header("qwen4exp", Some(1), &["blk.40.nextn.eh_proj.weight"]);
        assert_eq!(classify(&sidecar).unwrap(), DrafterKind::Qwen4Mtp);
        assert!(is_mtp_sidecar(&sidecar));

        let trunk = header("qwen4exp", None, &["blk.0.attn_norm.weight"]);
        let err = classify(&trunk)
            .expect_err("a trunk is not a drafter")
            .to_string();
        assert!(err.contains("qwen4exp model, not a drafter"), "{err}");
        assert!(!is_mtp_sidecar(&trunk));

        // The declaration is read under the file's own architecture: a
        // qwen4exp file is not a drafter for carrying the qwen35 key's name.
        let undeclared = header("qwen4exp", None, &["blk.40.nextn.eh_proj.weight"]);
        assert!(classify(&undeclared).is_err());
        assert!(!is_mtp_sidecar(&undeclared));
        let hollow = header("qwen4exp", Some(1), &["blk.0.attn_norm.weight"]);
        let err = classify(&hollow)
            .expect_err("no tensors, no drafter")
            .to_string();
        assert!(err.contains("carries none of its tensors"), "{err}");
        assert!(!is_mtp_sidecar(&hollow));

        assert!(is_mtp_sidecar(&header(
            "qwen35",
            Some(1),
            &["blk.64.nextn.eh_proj.weight"]
        )));
        assert!(!is_mtp_sidecar(&header("dflash", None, &[])));
        // What inspect calls each file.
        assert_eq!(sidecar_kind_name(&sidecar), Some("MTP"));
        assert_eq!(
            sidecar_kind_name(&header("dflash", None, &[])),
            Some("DFlash")
        );
        assert_eq!(sidecar_kind_name(&trunk), None);
        // The Qwen4 kind writes no cache image, so no stored record is its own.
        assert_eq!(DrafterKind::Qwen4Mtp.image_kind(), None);
    }

    /// A checkpoint that keeps its MTP head inside the trunk file declares and
    /// carries the head exactly as a sidecar does, and is still a checkpoint:
    /// the trunk's first block is what tells them apart.
    #[test]
    fn a_trunk_that_carries_its_own_head_is_not_a_sidecar() {
        for (arch, head) in [
            ("qwen4exp", "blk.40.nextn.eh_proj.weight"),
            ("qwen35", "blk.64.nextn.eh_proj.weight"),
        ] {
            let combined = header(arch, Some(1), &["blk.0.attn_norm.weight", head]);
            assert!(!is_mtp_sidecar(&combined), "{arch}");
            let err = classify(&combined)
                .expect_err("a checkpoint is not a drafter for carrying a head")
                .to_string();
            assert!(
                err.contains("carries its own MTP head") && err.contains("sidecar"),
                "{arch}: {err}"
            );
            assert!(classify(&header(arch, Some(1), &[head])).is_ok(), "{arch}");
            assert!(is_mtp_sidecar(&header(arch, Some(1), &[head])), "{arch}");
        }
    }

    /// A DFlash sidecar is refused on a `qwen4exp` target, whose stack emits
    /// none of the residual taps it reads, even where every width agrees.
    #[test]
    fn a_dflash_sidecar_is_refused_on_a_qwen4exp_target() {
        let err = DrafterKind::Dflash
            .check_target_arch(Arch::Qwen4Exp)
            .expect_err("DFlash reads taps the qwen4exp stack does not produce")
            .to_string();
        assert!(err.contains("DFlash") && err.contains("qwen4exp"), "{err}");
        DrafterKind::Dflash.check_target_arch(Arch::Dense).unwrap();
        DrafterKind::Dflash.check_target_arch(Arch::Moe).unwrap();
    }

    /// The Qwen4 head reads the hyper-connection carrier, which only the
    /// `qwen4exp` stack has.
    #[test]
    fn a_qwen4exp_mtp_head_is_refused_on_a_qwen35_target() {
        for arch in [Arch::Dense, Arch::Moe] {
            let err = DrafterKind::Qwen4Mtp
                .check_target_arch(arch)
                .expect_err("the qwen4exp head reads a carrier qwen35 has not got")
                .to_string();
            assert!(err.contains("qwen4exp MTP head"), "{err}");
            assert!(err.contains(arch.key()), "{err}");
        }
        DrafterKind::Qwen4Mtp
            .check_target_arch(Arch::Qwen4Exp)
            .unwrap();
    }

    /// The 3.8 head reads the post-final-norm hidden of a `qwen35` stack, which
    /// the `qwen4exp` stack does not keep.
    #[test]
    fn a_qwen35_mtp_head_is_refused_on_a_qwen4exp_target() {
        let err = DrafterKind::Mtp
            .check_target_arch(Arch::Qwen4Exp)
            .expect_err("the qwen35 head does not draft for qwen4exp")
            .to_string();
        assert!(
            err.contains("qwen35 MTP head") && err.contains("qwen4exp"),
            "{err}"
        );
        DrafterKind::Mtp.check_target_arch(Arch::Dense).unwrap();
    }

    /// No kind drafts for a graph with no speculative verify seam.
    #[test]
    fn no_drafter_kind_fits_flint_or_qwen3() {
        for kind in [DrafterKind::Dflash, DrafterKind::Mtp, DrafterKind::Qwen4Mtp] {
            for arch in [Arch::Flint, Arch::Qwen3] {
                assert!(
                    kind.check_target_arch(arch).is_err(),
                    "{kind:?} on {arch:?}"
                );
            }
        }
    }

    /// A DFlash sidecar is its own architecture and says so.
    #[test]
    fn a_dflash_sidecar_is_classified_by_its_architecture() {
        assert_eq!(
            classify(&header("dflash", None, &[])).unwrap(),
            DrafterKind::Dflash
        );
    }

    /// An MTP sidecar declares the arch of the model it EXTENDS, so it takes both
    /// the declared head count AND the head's own tensors to tell one from the
    /// dense target that declares exactly the same architecture.
    ///
    /// The tensor name is the part that has already been wrong once: GGUF names a
    /// projection's weight plane with `.weight` on the end, so a probe for a bare
    /// `.nextn.eh_proj` matches nothing at all — a check that silently always says
    /// no, leaving the metadata key deciding alone.
    #[test]
    fn an_mtp_sidecar_needs_both_the_declaration_and_the_tensors() {
        let sidecar = header(
            "qwen35",
            Some(1),
            &["blk.64.nextn.eh_proj.weight", "blk.64.attn_norm.weight"],
        );
        assert_eq!(classify(&sidecar).unwrap(), DrafterKind::Mtp);

        // Declared, but the tensors are not there: this file cannot draft
        // whatever it says about itself, and it fails at startup rather than at
        // every attach for the rest of the process's life.
        let err = classify(&header("qwen35", Some(1), &["blk.0.attn_norm.weight"]))
            .expect_err("a declaration without tensors is not a drafter")
            .to_string();
        assert!(err.contains("carries none of its tensors"), "{err}");

        // The tensors without the declaration is the same answer, reported as
        // what it most likely is: somebody pointed --draft at a target GGUF.
        let err = classify(&header("qwen35", None, &["blk.64.nextn.eh_proj.weight"]))
            .expect_err("an undeclared head is not a drafter")
            .to_string();
        assert!(err.contains("dense qwen35 model, not a drafter"), "{err}");

        // And a plain dense checkpoint, which declares the identical
        // architecture and is the file this check exists to separate out.
        let err = classify(&header("qwen35", None, &["blk.0.attn_norm.weight"]))
            .expect_err("a dense target is not a drafter")
            .to_string();
        assert!(err.contains("dense qwen35 model, not a drafter"), "{err}");
    }

    /// Anything else names what it found and what it would have accepted, since
    /// the operator who reaches this passed a path by hand.
    #[test]
    fn any_other_architecture_is_refused_by_name() {
        let err = classify(&header("llama", None, &[]))
            .expect_err("an unrelated arch is not a drafter")
            .to_string();
        assert!(err.contains("llama"), "{err}");
        assert!(err.contains("dflash"), "{err}");

        let mut headless = header("dflash", None, &[]);
        headless.metadata.remove("general.architecture");
        let err = classify(&headless)
            .expect_err("a GGUF with no architecture at all is not a drafter")
            .to_string();
        assert!(err.contains("no general.architecture"), "{err}");
    }
}
