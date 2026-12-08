//! Device-side hyper-connections: the residual carrier that replaces the
//! `attn_norm` / `post_attention_norm` / `output_norm` chain in qwen4exp.
//!
//! qwen4exp carries `hc_count` parallel residual streams concatenated into one
//! `hc_count * hidden` row instead of a single `hidden`-wide residual. Every
//! attention and every MLP block sits behind one of these gates: it READS a
//! single `hidden`-wide vector out of the carrier ([`HcRead::read`]) and WRITES
//! its output back into all streams with a per-stream strength
//! ([`hc_write`]). The model tail runs the same read path with no injection
//! head to collapse the carrier down to `hidden` for the lm_head.
//!
//! [`crate::qwen4exp::ref_hc`] is the frozen CPU f32 oracle for all of this and
//! the tests below grade against it; llama.cpp's `build_hc_mix` /
//! `build_hc_combine` (`reference/llama.cpp/src/models/qwen4exp.cpp`) is the
//! executable ground truth both follow.
//!
//! Three implementations live here. The CLASSIC one is a plain candle op per
//! step — three dispatched matmuls plus a dozen elementwise passes per read,
//! three more per write — and is kept verbatim as the `XWEN_HC_CLASSIC`
//! kill-switch and provenance anchor. The DEFAULT one keeps the two Q8_0
//! bottleneck matmuls on `QLinear` and replaces everything around them with the
//! four vendored kernels in `src/ops/hc.metal`: the grouped norm and the
//! injection head in one threadgroup per token, the bottleneck activation, the
//! mix-and-collapse, and the write-back. Four gates per layer over 48 layers is
//! why: the candle chain is 34% of prefill wall.
//!
//! The third is the FUSED DECODE GATE, taken at the small token counts where
//! launch latency and not bandwidth is what the gate costs: two kernels
//! (`ops::hc_gate_down`, `ops::hc_gate_up_mix`) that swallow the bottleneck
//! matmuls as well, three dispatches per gate with the write-back instead of
//! seven. `XWEN_HC_GATE_CLASSIC` restores the seven.
//!
//! A file may store a bottleneck projection BF16 instead of Q8_0
//! (Qwen4-35B-A3B's `hc_ffn_*` and `output_hc_*`). `QMatMul` holds it as
//! f32, and that exact f32 matmul is what such a projection runs at prefill.
//! The gate ALSO keeps it as a dense BF16 plane, which the small-batch paths
//! widen to f32 exactly: the fused decode gate has bf16 kernels, and the
//! split path runs the bf16 gemv up to its 8 rows. At prefill the plane runs
//! the split-activation tensor gemm (`ops::matmul_bf16_split`), which carries
//! the activation as two half terms and sits as close to an f64 reference as
//! the f32 matmul does, for a gate whose activations are provably inside
//! f16's range ([`HcRead::split_bounds`]); `XWEN_HC_BF16_SPLIT_CLASSIC`
//! returns those matmuls to the f32 `QMatMul`. The one-term bf16 tensor gemm
//! consumes the f32 activation at reduced precision, so it stays the opt-in
//! (`XWEN_HC_BF16_PREFILL`). Both are off under `XWEN_DENSE_MM_CLASSIC`.
//! `XWEN_HC_BF16_CLASSIC` drops the planes and with them every bf16 route.
//!
//! Each fused path is taken only for a geometry its kernels cover
//! (`ops::hc_norm_supported`, `ops::hc_gate_fused_supported`), weights they
//! can read and pipelines this device can launch; anything else falls back
//! rather than failing, a BF16 plane the bf16 kernels would refuse included.

use anyhow::{Context, Result, bail, ensure};
use candle_core::quantized::GgmlDType;
use candle_core::{DType, Tensor};
use candle_nn::ops::{sigmoid, silu};

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::config::XwenConfig;
use crate::gguf::{QLinear, Weights};

/// What one bottleneck matmul of the split read path ran on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HcMatmul {
    /// candle's `QMatMul`: exact f32 over the dequantized weight.
    QMatMul,
    /// The vendored dense gemm over a quantized plane (`ops::matmul_dense_q`).
    Gemm,
    /// The widening bf16 gemv (`ops::matmul_bf16` up to 8 rows).
    Bf16Gemv,
    /// The bf16 tensor gemm (`ops::matmul_bf16` above 8 rows).
    Bf16Gemm,
    /// The split-activation bf16 tensor gemm (`ops::matmul_bf16_split` above
    /// 8 rows).
    Bf16Split,
    /// The fused up-and-mix on a Q8_0 plane (`ops::hc_up_mix`): the dense
    /// gemm's arithmetic with the mix in its store. Up projections only.
    GemmMix,
    /// The fused up-and-mix on a BF16 plane: the split-activation gemm's
    /// arithmetic with the mix in its store. Up projections only.
    Bf16SplitMix,
}

/// Number of [`HcMatmul`] routes, the width of a per-projection count.
pub const HC_MATMUL_ROUTES: usize = 7;

/// Reads and bottleneck matmuls per route since process start, for one phase:
/// one-token reads (decode) or multi-token ones (prefill).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HcRouteCounts {
    /// Reads that took the fused decode gate.
    pub gate_fused: u64,
    /// Reads that took the vendored split path.
    pub gate_split: u64,
    /// Reads that took the candle chain (`XWEN_HC_CLASSIC`, or a gate the norm
    /// kernel does not cover).
    pub gate_candle: u64,
    /// Split-path down projections, indexed by [`HcMatmul`] in declaration
    /// order.
    pub down: [u64; HC_MATMUL_ROUTES],
    /// Split-path up projections, likewise.
    pub up: [u64; HC_MATMUL_ROUTES],
}

impl HcRouteCounts {
    /// `fused`, `classic`, `mixed f/t` in lowest terms, or `none` when no read
    /// of this phase ran.
    pub fn gate_label(&self) -> String {
        let total = self.gate_fused + self.gate_split + self.gate_candle;
        if total == 0 {
            "none".to_string()
        } else if self.gate_fused == total {
            "fused".to_string()
        } else if self.gate_fused == 0 {
            "classic".to_string()
        } else {
            let gcd = |mut a: u64, mut b: u64| {
                while b != 0 {
                    (a, b) = (b, a % b);
                }
                a
            };
            let g = gcd(self.gate_fused, total);
            format!("mixed {}/{}", self.gate_fused / g, total / g)
        }
    }

    /// The parity dump's `hc_gemm` value for the split path's matmuls of this
    /// phase: `classic` when every one ran on `QMatMul`, `fused` when every one
    /// ran the dense gemm, `down-only` / `up-only` for the two per-arm cases,
    /// `mixed` for anything else (a bf16 route, or gates that differ), and
    /// `None` when the phase ran no split matmul. An up projection folded
    /// into the mix on the dense gemm's arithmetic counts as that gemm here;
    /// the dump's `hc_up_mix` key and the route counts say which launched.
    pub fn gemm_label(&self) -> Option<&'static str> {
        let all = |c: &[u64; HC_MATMUL_ROUTES], r: HcMatmul| {
            let folded = if r == HcMatmul::Gemm {
                c[HcMatmul::GemmMix as usize]
            } else {
                0
            };
            c.iter().sum::<u64>() == c[r as usize] + folded
        };
        if self.down.iter().chain(&self.up).sum::<u64>() == 0 {
            return None;
        }
        let (dq, dg) = (
            all(&self.down, HcMatmul::QMatMul),
            all(&self.down, HcMatmul::Gemm),
        );
        let (uq, ug) = (
            all(&self.up, HcMatmul::QMatMul),
            all(&self.up, HcMatmul::Gemm),
        );
        Some(match (dq, dg, uq, ug) {
            (true, _, true, _) => "classic",
            (_, true, _, true) => "fused",
            (_, true, true, _) => "down-only",
            (true, _, _, true) => "up-only",
            _ => "mixed",
        })
    }
}

const ROUTE_SLOTS: usize = 3 + 2 * HC_MATMUL_ROUTES;
static ROUTES: [[AtomicU64; ROUTE_SLOTS]; 2] =
    [const { [const { AtomicU64::new(0) }; ROUTE_SLOTS] }; 2];

#[cfg(test)]
thread_local! {
    static ROUTES_LOCAL: std::cell::RefCell<[[u64; ROUTE_SLOTS]; 2]> =
        const { std::cell::RefCell::new([[0; ROUTE_SLOTS]; 2]) };
}

fn count_route(rows: usize, slot: usize) {
    ROUTES[usize::from(rows > 1)][slot].fetch_add(1, Ordering::Relaxed);
    #[cfg(test)]
    ROUTES_LOCAL.with(|l| l.borrow_mut()[usize::from(rows > 1)][slot] += 1);
}

/// [`hc_route_counts`] for the calling thread alone.
#[cfg(test)]
pub(crate) fn hc_route_counts_local() -> (HcRouteCounts, HcRouteCounts) {
    let phase = |p: usize| {
        let v = |i: usize| ROUTES_LOCAL.with(|l| l.borrow()[p][i]);
        HcRouteCounts {
            gate_fused: v(0),
            gate_split: v(1),
            gate_candle: v(2),
            down: std::array::from_fn(|i| v(3 + i)),
            up: std::array::from_fn(|i| v(3 + HC_MATMUL_ROUTES + i)),
        }
    };
    (phase(0), phase(1))
}

/// `(decode, prefill)` route counts since process start: what the
/// hyper-connection reads of this process actually ran, which is what the
/// parity dump records. Process-global, like `delta_path_counts`.
pub fn hc_route_counts() -> (HcRouteCounts, HcRouteCounts) {
    let phase = |p: usize| {
        let v = |i: usize| ROUTES[p][i].load(Ordering::Relaxed);
        HcRouteCounts {
            gate_fused: v(0),
            gate_split: v(1),
            gate_candle: v(2),
            down: std::array::from_fn(|i| v(3 + i)),
            up: std::array::from_fn(|i| v(3 + HC_MATMUL_ROUTES + i)),
        }
    };
    (phase(0), phase(1))
}

/// The process switches a BF16 plane's prefill route depends on.
#[derive(Clone, Copy, Debug)]
struct Bf16Switches {
    /// This arm's `XWEN_HC_GEMM_QMATMUL`.
    on_qmatmul: bool,
    dense_mm_classic: bool,
    dense_mm_min_seq: usize,
    /// `XWEN_HC_BF16_PREFILL`.
    one_term: bool,
    /// `XWEN_HC_BF16_SPLIT_CLASSIC`.
    split_classic: bool,
}

/// One hyper-connection read gate: the grouped norm, the low-rank mix-weight
/// bottleneck, and — for a block gate, but not for the tail mixer — the
/// injection head that scores how strongly each stream takes the block output.
///
/// GGUF tensors, per `reference/llama.cpp/src/llama-arch.cpp`:
/// `blk.N.hc_attn_{norm,down,up,inject}.weight`,
/// `blk.N.hc_ffn_{norm,down,up,inject}.weight` and the tail's
/// `output_hc_{norm,down,up}.weight` (no inject — there is no
/// `output_norm` on this architecture; the tail mixer carries it).
pub struct HcRead {
    /// Number of parallel residual streams.
    pub hc_count: usize,
    /// Width of one stream — the model's hidden size.
    pub hidden: usize,
    /// Width of the mix-weight bottleneck.
    pub low_rank: usize,
    /// Grouped-norm weight, `[hc_count * hidden]` f32, multiply-ready (the GGUF
    /// converter already baked the `1 +` in — never add it here).
    norm_w: Tensor,
    /// `[low_rank, hc_count * hidden]`.
    down: QLinear,
    /// `[hc_count * hidden, low_rank]`.
    up: QLinear,
    /// `down` and `up` again as dense BF16 planes, each present when the file
    /// stores it BF16, `XWEN_HC_BF16_CLASSIC` is unset and the bf16 kernels
    /// can read it ([`bf16_plane`](Self::bf16_plane)). `QMatMul` holds such a
    /// weight as f32, twice the bytes per read; the small-batch paths read
    /// these instead (the fused decode gate's bf16 kernels, the bf16 gemv on
    /// the split path), and the prefill tensor gemm when opted in. The f32
    /// copy stays loaded for prefill, so on an mmap load these are the file's
    /// own pages made resident beside it: about 0.33 GB on Qwen4-35B-A3B.
    down_bf16: Option<Tensor>,
    up_bf16: Option<Tensor>,
    /// Whether each BF16 plane may take the split-activation gemm at prefill:
    /// the plane is held and every activation it can be handed is provably
    /// inside f16's range ([`split_bounds`](Self::split_bounds)).
    down_split: bool,
    up_split: bool,
    /// Whether this device can launch the fused gate's two kernels for this
    /// gate's weights, asked once.
    gate_launches: OnceLock<bool>,
    /// Whether this device can launch the fused write-and-norm for this gate
    /// (`ops::hc_write_norm_pipelines_ok`), asked once; a gate it cannot
    /// keeps the write-back and the norm as two launches.
    write_norm_launches: OnceLock<bool>,
    /// Whether this device can launch the fused up-and-mix
    /// (`ops::hc_up_mix_pipelines_ok`), asked once for each form the up
    /// projection can be read in, Q8_0 then BF16, the two being different
    /// kernels; a gate it cannot keeps the up gemm and the mix as two
    /// launches.
    up_mix_launches: [OnceLock<bool>; 2],
    /// `[hc_count, hc_count * hidden]`; absent on the tail mixer.
    inject: Option<QLinear>,
    /// The same injection head as a dense f32 `[hc_count, hc_count * hidden]`
    /// tensor, which is what the fused norm kernel contracts against (it reads
    /// raw f32 rows, not a `QMatMul`). Present exactly when `inject` is.
    ///
    /// A deliberate duplicate rather than a replacement: the classic path must
    /// keep the exact `QLinear` chain it was blessed with, whatever the file
    /// stored the head at. The head is the smallest weight in the gate —
    /// `hc_count * hc_count * hidden` f32, 160 KiB at the real geometry, ~16 MiB
    /// across the whole stack.
    inject_dense: Option<Tensor>,
    /// RMS epsilon, the model-wide `rms_norm_eps`.
    eps: f64,
}

impl HcRead {
    /// Width of the residual carrier, `hc_count * hidden`.
    pub fn width(&self) -> usize {
        self.hc_count * self.hidden
    }

    /// Whether this gate has an injection head — true for a block gate, false
    /// for the tail mixer.
    pub fn has_inject(&self) -> bool {
        self.inject.is_some()
    }

    /// Loads `{prefix}_{norm,down,up[,inject]}.weight` from `w`, which the
    /// caller has already prefixed (`w.pp("blk.7")` for a block gate, the root
    /// handle for the tail).
    ///
    /// `prefix` is `"hc_attn"`, `"hc_ffn"` or `"output_hc"`. `with_inject` is
    /// false only for the tail mixer.
    pub fn load(w: &Weights, prefix: &str, cfg: &XwenConfig, with_inject: bool) -> Result<Self> {
        let hc = cfg
            .qwen4exp
            .as_ref()
            .context("hyper-connections need the qwen4exp config block")?;
        let hc_count = hc.hc_count;
        let low_rank = hc.hc_low_rank;
        let hidden = cfg.hidden;

        let norm_w = w.dense_f32(&format!("{prefix}_norm"))?;
        // Loaded through the buffer-retaining path so each carries a plane the
        // fused read reads two ways: the prefill gemm (`forward_gemm`) and the
        // fused decode gate, which walks the q8_0 blocks itself. The plane views
        // the QMatMul allocation, so it costs no device memory (each of the two
        // q8_0 tensors is ~3.3 MB).
        //
        // `without_mv_ext` keeps `forward` off the small-batch window the plane
        // would otherwise open at 2..8 tokens. That window is the fused decode
        // gate's by default now, but the fence still holds where it matters: no
        // hc path reaches `matmul_mv_ext`, so turning the gate off
        // (`XWEN_HC_CLASSIC`, `XWEN_HC_GATE_CLASSIC`, or a lower
        // `XWEN_HC_GATE_FUSED_MAX_N`) lands back on exactly the QMatMul the
        // switches promise rather than on a third path.
        let down = w
            .qlinear_with_buffer(&format!("{prefix}_down"))?
            .0
            .without_mv_ext();
        let up = w
            .qlinear_with_buffer(&format!("{prefix}_up"))?
            .0
            .without_mv_ext();
        let down_bf16 = Self::bf16_plane(w, &format!("{prefix}_down"))?;
        let up_bf16 = Self::bf16_plane(w, &format!("{prefix}_up"))?;
        let inject = if with_inject {
            Some(w.qlinear(&format!("{prefix}_inject"))?)
        } else {
            None
        };
        // Same tensor name the `QLinear` above resolved, dequantized once for
        // the fused kernel. `dense_f32` yields f32 whatever the file stored.
        let inject_dense = if with_inject {
            Some(w.dense_f32(&format!("{prefix}_inject"))?)
        } else {
            None
        };

        let mut gate = Self::assemble(
            hc_count,
            hidden,
            low_rank,
            cfg.rms_eps,
            norm_w,
            down,
            up,
            inject,
            inject_dense,
        )?;
        gate.down_bf16 = down_bf16;
        gate.up_bf16 = up_bf16;
        // Under its kill switch the split route is never taken, so its
        // bounds are not computed.
        if !crate::ops::hc_bf16_split_classic() {
            (gate.down_split, gate.up_split) = gate.split_bounds()?;
        }
        Ok(gate)
    }

    /// `name` as a dense BF16 plane when the file stores it BF16, the weights
    /// are on Metal, neither `XWEN_HC_BF16_CLASSIC` nor `XWEN_HC_CLASSIC` is
    /// set and the bf16 kernels can
    /// read it; `None` otherwise, and the projection then runs on its
    /// `QLinear` everywhere.
    ///
    /// "Can read it" is the union of what the routes need, so that one plane
    /// serves all of them: a shape `ops::matmul_bf16` accepts, and every value
    /// inside f16's range, which the opt-in tensor gemm stages to. A plane
    /// that fails either leaves THIS projection on `QMatMul`, on a mapped
    /// and on a copying load alike, where before these planes existed it ran.
    fn bf16_plane(w: &Weights, name: &str) -> Result<Option<Tensor>> {
        // `XWEN_HC_CLASSIC` promises the candle chain, which reads no plane.
        if crate::ops::hc_bf16_classic()
            || crate::ops::hc_classic()
            || !w.device().is_metal()
            || w.stored_dtype(name)? != GgmlDType::BF16
        {
            return Ok(None);
        }
        Ok(w.dense_bf16_in_f16_range(name)?.filter(Self::bf16_readable))
    }

    /// Whether the bf16 kernels take `plane` as an `[out, in]` weight.
    fn bf16_readable(plane: &Tensor) -> bool {
        plane.dtype() == DType::BF16
            && plane.is_contiguous()
            && plane
                .dims2()
                .is_ok_and(|(n_out, k)| crate::ops::matmul_bf16_shape_ok(n_out, k))
    }

    /// The same gate with projections replaced by dense BF16 planes of the
    /// same values, as a file that stores them BF16 loads; `None` leaves that
    /// projection on its `QLinear`. A plane the bf16 kernels cannot read is
    /// dropped, as the loader drops it. For tests.
    #[cfg(test)]
    pub(crate) fn with_bf16_planes(mut self, down: Option<Tensor>, up: Option<Tensor>) -> Self {
        self.down_bf16 = down.filter(Self::bf16_readable);
        self.up_bf16 = up.filter(Self::bf16_readable);
        (self.down_split, self.up_split) = self.split_bounds().expect("split bounds");
        self.gate_launches = OnceLock::new();
        self.up_mix_launches = Default::default();
        self
    }

    /// How many of the two projections are held as BF16 planes.
    pub fn bf16_planes(&self) -> usize {
        usize::from(self.down_bf16.is_some()) + usize::from(self.up_bf16.is_some())
    }

    /// The projection the fused decode gate reads: the BF16 plane when there
    /// is one, else the `QLinear`'s raw plane when that is q8_0, else nothing.
    fn gate_weight<'a>(
        lin: &'a QLinear,
        bf16: &'a Option<Tensor>,
    ) -> Option<crate::ops::HcGateWeight<'a>> {
        match bf16 {
            Some(t) => Some(crate::ops::HcGateWeight::Bf16(t)),
            None => lin
                .plane()
                .filter(|p| p.dtype == GgmlDType::Q8_0)
                .map(crate::ops::HcGateWeight::Q8),
        }
    }

    /// Largest proven activation magnitude a gate may hand the split-activation
    /// gemm: half of f16's largest finite value (65504), past which its
    /// `half(x)` is infinity. The factor of two is room for the f32 rounding
    /// of the norm and the matmul the bound is derived over.
    const SPLIT_ACTIVATION_MAX: f64 = 32752.0;

    /// Largest share of a plane's energy the split-activation gemm may lose by
    /// staging it as half: `||w - half(w)|| / ||w||`, which is what weights in
    /// half's subnormal range and below it cost. The shipped Qwen4-35B-A3B
    /// planes read at most 7e-9 (held under 2e-8 with the file in the cache); a plane
    /// past this keeps the f32 matmul, which reads its weights whole.
    const SPLIT_WEIGHT_FLOOR_MAX: f64 = 1e-7;

    /// Whether the down and the up projection may take the split-activation
    /// gemm: `(down, up)`, each true when its BF16 plane is held and no input
    /// it can be handed leaves f16's range. The kernel cannot report an
    /// activation it staged as infinity, so the bound is proved here, from
    /// the weights alone, and a gate that fails it keeps the f32 matmul.
    ///
    /// The down projection reads the grouped-normed carrier. Within a stream
    /// `|x_i| / rms(x) <= sqrt(hidden)`, so every element is at most
    /// `sqrt(hidden) * max|norm_w|` and the row's L2 norm at most
    /// `sqrt(hc_count * hidden) * max|norm_w|`. The up projection reads
    /// `silu(z / hc_count)` with `z` the down projection's output, and
    /// `|silu(t)| <= |t|`, so by Cauchy-Schwarz it is at most the largest
    /// down row's L2 norm times that carrier norm, over `hc_count`. The
    /// first step needs an RMS norm that divides by something positive, so a
    /// gate whose eps is not positive and finite takes neither.
    ///
    /// Each plane must also lose little to half's floor
    /// ([`SPLIT_WEIGHT_FLOOR_MAX`](Self::SPLIT_WEIGHT_FLOOR_MAX)). Its range is
    /// already established: a plane is held only when every weight is inside
    /// f16's (`bf16_plane`).
    fn split_bounds(&self) -> Result<(bool, bool)> {
        if self.down_bf16.is_none() && self.up_bf16.is_none() {
            return Ok((false, false));
        }
        if !(self.eps.is_finite() && self.eps > 0.0) {
            return Ok((false, false));
        }
        let (down_in, up_in) = self.activation_bounds()?;
        let inside = |b: f64| b <= Self::SPLIT_ACTIVATION_MAX;
        let keeps = |plane: &Option<Tensor>| -> Result<bool> {
            Ok(match plane {
                Some(p) => Self::weight_floor_loss(p)? <= Self::SPLIT_WEIGHT_FLOOR_MAX,
                None => false,
            })
        };
        Ok((
            inside(down_in) && keeps(&self.down_bf16)?,
            up_in.is_some_and(inside) && keeps(&self.up_bf16)?,
        ))
    }

    /// A BF16 plane's values on the host.
    fn plane_host(plane: &Tensor) -> Result<Vec<f32>> {
        Ok(plane
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?)
    }

    /// `||w - half(w)|| / ||w||` for a plane, in f64: what staging it as half
    /// loses. Zero for an all-zero plane, infinite for one holding a value
    /// that is not finite, which no bound can be proved over.
    fn weight_floor_loss(plane: &Tensor) -> Result<f64> {
        let (mut lost, mut all) = (0f64, 0f64);
        for v in Self::plane_host(plane)? {
            if !v.is_finite() {
                return Ok(f64::INFINITY);
            }
            let d = v as f64 - half::f16::from_f32(v).to_f64();
            lost += d * d;
            all += v as f64 * v as f64;
        }
        Ok(if all > 0.0 { (lost / all).sqrt() } else { 0.0 })
    }

    /// The largest of `values`, or infinity when any of them is not finite: a
    /// maximum that a NaN cannot hide in.
    fn max_or_unbounded(values: impl Iterator<Item = f64>) -> f64 {
        let mut m = 0f64;
        for v in values {
            if !v.is_finite() {
                return f64::INFINITY;
            }
            m = m.max(v);
        }
        m
    }

    /// The largest magnitude the down projection's input can take, and the up
    /// projection's when it can be bounded: [`split_bounds`](Self::split_bounds)
    /// has the argument. The up bound needs the down projection's rows, and
    /// reads them from the BF16 plane; without one it is `None`, a gate with
    /// only its up projection BF16 being a shape no file here has.
    ///
    /// Summed on the host in f64: an f32 square of a small weight underflows,
    /// and a bound must not come out low. A norm weight or a down weight that
    /// is not finite gives an infinite bound, which is outside.
    fn activation_bounds(&self) -> Result<(f64, Option<f64>)> {
        let max_norm_w = Self::max_or_unbounded(
            self.norm_w
                .flatten_all()?
                .to_vec1::<f32>()?
                .iter()
                .map(|v| v.abs() as f64),
        );
        let down_in = (self.hidden as f64).sqrt() * max_norm_w;
        let up_in = match &self.down_bf16 {
            Some(down) => {
                let k = down.dim(1)?;
                let row_sq = Self::max_or_unbounded(
                    Self::plane_host(down)?
                        .chunks_exact(k)
                        .map(|row| row.iter().map(|v| *v as f64 * *v as f64).sum::<f64>()),
                );
                let carrier_l2 = ((self.hc_count * self.hidden) as f64).sqrt() * max_norm_w;
                Some(row_sq.sqrt() * carrier_l2 / self.hc_count as f64)
            }
            None => None,
        };
        Ok((down_in, up_in))
    }

    /// How many of the two projections may take the split-activation gemm.
    pub fn split_planes(&self) -> usize {
        usize::from(self.down_split) + usize::from(self.up_split)
    }

    /// The route a BF16 plane's split-path matmul of `rows` rows takes, when
    /// it reads the plane at all: the widening gemv inside its row window; above
    /// it the one-term tensor gemm when that is opted in, else the
    /// split-activation gemm when this projection's bound holds (`split_ok`)
    /// and `XWEN_HC_BF16_SPLIT_CLASSIC` is unset. Both gemms need a batch the
    /// dense gemm would also take and no switch revoking it (`on_qmatmul` is
    /// this arm's `XWEN_HC_GEMM_QMATMUL`).
    fn bf16_route(rows: usize, on_qmatmul: bool, split_ok: bool) -> Option<HcMatmul> {
        Self::bf16_route_under(
            rows,
            split_ok,
            Bf16Switches {
                on_qmatmul,
                dense_mm_classic: crate::ops::dense_mm_classic(),
                dense_mm_min_seq: crate::ops::dense_mm_min_seq(),
                one_term: crate::ops::hc_bf16_prefill(),
                split_classic: crate::ops::hc_bf16_split_classic(),
            },
        )
    }

    /// [`bf16_route`](Self::bf16_route) as a function of the switches, which
    /// the process reads once.
    fn bf16_route_under(rows: usize, split_ok: bool, s: Bf16Switches) -> Option<HcMatmul> {
        if rows <= crate::ops::MATMUL_BF16_GEMV_MAX_ROWS {
            return Some(HcMatmul::Bf16Gemv);
        }
        if s.on_qmatmul || s.dense_mm_classic || rows <= s.dense_mm_min_seq {
            return None;
        }
        if s.one_term {
            Some(HcMatmul::Bf16Gemm)
        } else if split_ok && !s.split_classic {
            Some(HcMatmul::Bf16Split)
        } else {
            None
        }
    }

    /// The route one bottleneck matmul of the split path takes at `rows`.
    fn matmul_route(
        lin: &QLinear,
        bf16: &Option<Tensor>,
        split_ok: bool,
        rows: usize,
        on_qmatmul: bool,
    ) -> HcMatmul {
        let held = bf16
            .as_ref()
            .and_then(|_| Self::bf16_route(rows, on_qmatmul, split_ok));
        match held {
            Some(route) => route,
            None if !on_qmatmul && lin.gemm_at(rows) => HcMatmul::Gemm,
            None => HcMatmul::QMatMul,
        }
    }

    /// One bottleneck matmul of the split path, and the route it took.
    fn bottleneck(
        lin: &QLinear,
        bf16: &Option<Tensor>,
        split_ok: bool,
        x: &Tensor,
        rows: usize,
        on_qmatmul: bool,
    ) -> Result<(Tensor, HcMatmul)> {
        let route = Self::matmul_route(lin, bf16, split_ok, rows, on_qmatmul);
        let out = match (route, bf16) {
            (HcMatmul::Bf16Split, Some(w)) => crate::ops::matmul_bf16_split(w, x)?,
            (HcMatmul::Bf16Gemv | HcMatmul::Bf16Gemm, Some(w)) => crate::ops::matmul_bf16(w, x)?,
            (HcMatmul::QMatMul, _) if on_qmatmul => lin.forward(x)?,
            _ => lin.forward_gemm(x)?,
        };
        Ok((out, route))
    }

    /// The up projection as the fused up-and-mix takes it, when the mix of
    /// this read folds into the up gemm: the route is one of the two gemms
    /// the kernel copies (the dense Q8_0 gemm, the split-activation bf16
    /// gemm), the read is past the bf16 gemv's row window, the geometry
    /// tiles, the operands and the weight bind, this device launches the
    /// kernel, and `XWEN_HC_UP_MIX_CLASSIC` is unset. `None` keeps the gemm
    /// and `ops::hc_mix` as two launches.
    ///
    /// The row floor is the window's for both forms. A BF16 projection is a
    /// gemv inside it, which the kernel does not copy; a Q8_0 one reaches the
    /// dense gemm there only under `XWEN_DENSE_MM_MIN_SEQ` below its default,
    /// and a one-token read under `XWEN_HC_GATE_CLASSIC` with it would be a
    /// decode step on a prefill kernel.
    fn up_mix_weight(
        &self,
        route: HcMatmul,
        low: &Tensor,
        normed: &Tensor,
    ) -> Option<(crate::ops::HcGateWeight<'_>, HcMatmul)> {
        if crate::ops::hc_up_mix_classic() {
            return None;
        }
        let (weight, folded, slot) = match route {
            HcMatmul::Bf16Split => (
                crate::ops::HcGateWeight::Bf16(self.up_bf16.as_ref()?),
                HcMatmul::Bf16SplitMix,
                1,
            ),
            HcMatmul::Gemm => (
                crate::ops::HcGateWeight::Q8(
                    self.up.plane().filter(|p| p.dtype == GgmlDType::Q8_0)?,
                ),
                HcMatmul::GemmMix,
                0,
            ),
            _ => return None,
        };
        let rows = normed.dim(0).ok()?;
        if rows <= crate::ops::MATMUL_BF16_GEMV_MAX_ROWS {
            return None;
        }
        let covered = crate::ops::hc_up_mix_supported(
            weight.dtype(),
            self.hc_count,
            self.hidden,
            self.low_rank,
        ) && Self::bindable(low, normed)
            && Self::bindable(normed, normed)
            && low.dims() == [rows, self.low_rank]
            && normed.dims() == [rows, self.width()]
            // The kernels read the activation through 16-byte vector types.
            && low.layout().start_offset().is_multiple_of(4)
            && crate::ops::hc_up_mix_weight_binds(&weight, normed)
            && *self.up_mix_launches[slot].get_or_init(|| {
                crate::ops::hc_up_mix_pipelines_ok(self.norm_w.device(), weight.dtype())
            });
        covered.then_some((weight, folded))
    }

    /// Whether a one-token read of a carrier on the weights' own device takes
    /// the fused decode gate, asked of the same predicates [`read`](Self::read)
    /// branches on. For the parity dump's provenance, which has to name the
    /// path that ran and not the one the switches allow.
    pub fn decodes_fused(&self) -> bool {
        // The norm weight stands in for the carrier: `fused` asks only for a
        // contiguous Metal tensor the operands share a device with.
        self.fused(&self.norm_w) && self.gate_weights(1).is_some()
    }

    /// The two projections as the fused decode gate takes them, when it covers
    /// this gate at `rows` tokens.
    fn gate_weights(
        &self,
        rows: usize,
    ) -> Option<(crate::ops::HcGateWeight<'_>, crate::ops::HcGateWeight<'_>)> {
        if !crate::ops::hc_gate_fused_enabled() || rows > crate::ops::hc_gate_fused_max_n() {
            return None;
        }
        let down = Self::gate_weight(&self.down, &self.down_bf16)?;
        let up = Self::gate_weight(&self.up, &self.up_bf16)?;
        let covered = |w: &crate::ops::HcGateWeight| {
            crate::ops::hc_gate_fused_supported(
                self.hc_count,
                self.hidden,
                self.low_rank,
                w.dtype(),
            )
        };
        if !(covered(&down) && covered(&up)) {
            return None;
        }
        let launches = *self.gate_launches.get_or_init(|| {
            crate::ops::hc_gate_pipelines_ok(
                self.norm_w.device(),
                self.hc_count,
                self.hidden,
                down.dtype(),
                up.dtype(),
            )
        });
        launches.then_some((down, up))
    }

    /// A gate over weights the caller already holds as dense f32 device tensors
    /// (`[out, in]` row-major, the layout GGUF yields and `ref_hc` documents),
    /// for tests and fixtures rather than a GGUF.
    ///
    /// The projections go through the same [`QLinear`] the GGUF path uses: an
    /// F32-typed `QTensor` is a memcpy of the source and `QMatMul` dequantizes
    /// it straight back to a dense f32 matmul, so the only difference from a
    /// loaded gate is the stored precision of the weights.
    // Four weights and four dimensions is what the gate is; bundling them into a
    // struct would only move the same list one level out.
    #[allow(clippy::too_many_arguments)]
    pub fn from_tensors(
        hc_count: usize,
        hidden: usize,
        low_rank: usize,
        eps: f64,
        norm_w: Tensor,
        down_w: &Tensor,
        up_w: &Tensor,
        inject_w: Option<&Tensor>,
    ) -> Result<Self> {
        let lin = |t: &Tensor| -> Result<QLinear> {
            let qt = candle_core::quantized::QTensor::quantize(
                &t.to_dtype(DType::F32)?,
                candle_core::quantized::GgmlDType::F32,
            )?;
            QLinear::from_qtensor(std::sync::Arc::new(qt))
        };
        let inject = inject_w.map(lin).transpose()?;
        let inject_dense = inject_w
            .map(|t| t.to_dtype(DType::F32)?.contiguous())
            .transpose()?;
        Self::assemble(
            hc_count,
            hidden,
            low_rank,
            eps,
            norm_w,
            lin(down_w)?,
            lin(up_w)?,
            inject,
            inject_dense,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn assemble(
        hc_count: usize,
        hidden: usize,
        low_rank: usize,
        eps: f64,
        norm_w: Tensor,
        down: QLinear,
        up: QLinear,
        inject: Option<QLinear>,
        inject_dense: Option<Tensor>,
    ) -> Result<Self> {
        ensure!(
            hc_count > 0 && hidden > 0 && low_rank > 0,
            "hyper-connection geometry must be positive, got hc_count {hc_count}, \
             hidden {hidden}, low_rank {low_rank}"
        );
        let width = hc_count * hidden;
        let norm_w = norm_w.to_dtype(DType::F32)?.flatten_all()?;
        ensure!(
            norm_w.elem_count() == width,
            "hyper-connection norm weight is {} wide, expected hc_count * hidden = {width}",
            norm_w.elem_count()
        );
        // Orientation guards. A transposed read of `up` would be undetectable by
        // element count alone unless low_rank == width, and the down/inject pair
        // share an input width, so check every axis explicitly.
        ensure!(
            down.in_dim == width && down.out_dim == low_rank,
            "hyper-connection down projection is [{}, {}], expected [{low_rank}, {width}]",
            down.out_dim,
            down.in_dim
        );
        ensure!(
            up.in_dim == low_rank && up.out_dim == width,
            "hyper-connection up projection is [{}, {}], expected [{width}, {low_rank}]",
            up.out_dim,
            up.in_dim
        );
        if let Some(inject) = &inject {
            ensure!(
                inject.in_dim == width && inject.out_dim == hc_count,
                "hyper-connection injection head is [{}, {}], expected [{hc_count}, {width}]",
                inject.out_dim,
                inject.in_dim
            );
        }
        ensure!(
            inject.is_some() == inject_dense.is_some(),
            "the injection head and its dense copy must be present together"
        );
        if let Some(dense) = &inject_dense {
            ensure!(
                dense.dims() == [hc_count, width],
                "the dense injection head is {:?}, expected [{hc_count}, {width}]",
                dense.dims()
            );
        }
        Ok(Self {
            hc_count,
            hidden,
            low_rank,
            norm_w,
            down,
            up,
            down_bf16: None,
            up_bf16: None,
            down_split: false,
            up_split: false,
            gate_launches: OnceLock::new(),
            write_norm_launches: OnceLock::new(),
            up_mix_launches: Default::default(),
            inject,
            inject_dense,
            eps,
        })
    }

    /// RMS norm whose statistics are taken per stream, with the weight applied
    /// over the FULL carrier width.
    ///
    /// Grouping is load-bearing: the streams can sit decades apart in scale and
    /// one set of statistics over the whole row would flatten that (the
    /// `grouped_rmsnorm` fixture pins the divergence). llama.cpp gets the same
    /// effect by keeping the carrier as `[n_embd, hc, nt]` and letting
    /// `ggml_rms_norm` reduce over `ne[0]`; the reshape here is that view.
    ///
    /// Statistics accumulate in f32 on device where `ref_hc` uses f64. The two
    /// agree to well inside the fixture tolerances at these widths; the f64 is
    /// the oracle's insurance, not a requirement of the math.
    fn grouped_norm(&self, stream: &Tensor) -> Result<Tensor> {
        let (n, width) = stream.dims2()?;
        ensure!(
            width == self.width(),
            "carrier is {width} wide, expected hc_count * hidden = {}",
            self.width()
        );
        let grouped = stream.reshape((n, self.hc_count, self.hidden))?;
        let inv_rms = grouped
            .sqr()?
            .mean_keepdim(2)?
            .affine(1.0, self.eps)?
            .sqrt()?
            .recip()?;
        Ok(grouped
            .broadcast_mul(&inv_rms)?
            .reshape((n, width))?
            .broadcast_mul(&self.norm_w)?)
    }

    /// The read path: grouped-norm the carrier, build the per-element mix
    /// weights through the low-rank bottleneck, and take the MEAN over streams.
    ///
    /// `stream` is `[n, hc_count * hidden]` f32. Returns `(mixed [n, hidden],
    /// inject [n, hc_count])`, where `mixed` is the vector the block runs on and
    /// `inject` — `Some` exactly when this gate has an injection head — is the
    /// per-stream write strength [`hc_write`] scales the block output by. It is
    /// `2·sigmoid(·)`, so it spans `(0, 2)` and is centered on 1: an untrained
    /// gate leaves the carrier's scale alone.
    ///
    /// The normed carrier is deliberately not returned. It feeds the bottleneck
    /// and the injection head and nothing else — the write-back lands on the RAW
    /// stream, because normalization feeds the block, it does not replace the
    /// residual.
    pub fn read(&self, stream: &Tensor) -> Result<(Tensor, Option<Tensor>)> {
        ensure!(
            stream.dtype() == DType::F32,
            "the hyper-connection carrier is f32, got {:?}",
            stream.dtype()
        );
        let (n, _) = stream.dims2()?;
        if self.fused(stream) {
            return self.read_fused(stream);
        }
        count_route(n, 2);
        if n > 1 {
            crate::ops::count_hc_up_mix(false);
        }
        let normed = self.grouped_norm(stream)?;

        // Low-rank bottleneck. The 1/hc_count scale is on the bottleneck
        // ACTIVATION, before the silu — the carrier is a sum over hc_count
        // streams, so the projection's output grows with the stream count.
        let low = silu(
            &self
                .down
                .forward(&normed)?
                .affine(1.0 / self.hc_count as f64, 0.0)?,
        )?;
        let mix = sigmoid(&self.up.forward(&low)?)?;

        let mixed = (mix * &normed)?
            .reshape((n, self.hc_count, self.hidden))?
            .sum(1)?
            .affine(1.0 / self.hc_count as f64, 0.0)?;

        let inject = match &self.inject {
            Some(head) => Some(
                sigmoid(
                    &head
                        .forward(&normed)?
                        .affine(1.0 / self.hc_count as f64, 0.0)?,
                )?
                .affine(2.0, 0.0)?,
            ),
            None => None,
        };
        Ok((mixed, inject))
    }

    /// Whether this gate takes the vendored kernels rather than the candle
    /// chain: a Metal device, the kill-switch unset, a geometry the norm
    /// kernel's launch covers, and WEIGHTS the kernel can bind. The bounds are
    /// the kernel's, so a gate outside them falls back rather than failing —
    /// which means every condition `hc_norm` hard-errors on has to be asked
    /// here, the operands included. The carrier alone is not enough: the norm
    /// weight and the dense injection head are bound the same way and are the
    /// two operands the constructor validates by shape but not by dtype,
    /// contiguity, or device.
    fn fused(&self, stream: &Tensor) -> bool {
        !crate::ops::hc_classic()
            && stream.device().is_metal()
            && stream.is_contiguous()
            && crate::ops::hc_norm_supported(self.hc_count, self.hidden)
            && Self::bindable(&self.norm_w, stream)
            && self
                .inject_dense
                .as_ref()
                .is_none_or(|head| Self::bindable(head, stream))
    }

    /// An operand `hc_norm` can bind: contiguous f32 on the carrier's own
    /// device. Shape is not re-checked — the constructor pins it, and the
    /// dispatch would catch a mismatch as an error rather than as garbage.
    fn bindable(t: &Tensor, stream: &Tensor) -> bool {
        t.dtype() == DType::F32 && t.is_contiguous() && stream.device().same_device(t.device())
    }

    /// [`read`](Self::read) through the vendored kernels: one threadgroup per
    /// token does the grouped norm and the injection head together, the
    /// bottleneck keeps its two `QLinear` matmuls, and the mix-and-collapse is
    /// one pass over the up projection's RAW logits (the sigmoid is folded into
    /// it, so no full-width sigmoid pass is materialized).
    fn read_fused(&self, stream: &Tensor) -> Result<(Tensor, Option<Tensor>)> {
        let rows = stream.dim(0)?;
        // At the token counts a decode step runs, the seven launch latencies
        // below cost more than the bytes they save: the fused gate folds all of
        // them, both bottleneck matmuls included, into two dispatches. It needs
        // the projections as raw q8_0 or bf16 planes and a geometry that tiles
        // one of its thread partitions; anything else keeps the split path.
        //
        // Both calls sit under the `dup` probe like the split path's, so a
        // probed run in the 2..8-token window prices whichever arm it took. The
        // bottleneck gemms have no `HcGemm` bracket of their own here — they are
        // inside these two kernels, and there is no dispatch to repeat
        // separately.
        if let Some((down, up)) = self.gate_weights(rows) {
            count_route(rows, 0);
            if rows > 1 {
                crate::ops::count_hc_up_mix(false);
            }
            let (low, inject, scales) = crate::ops::dup(crate::ops::DupStage::Hc, rows, || {
                crate::ops::hc_gate_down(
                    stream,
                    &self.norm_w,
                    self.inject_dense.as_ref(),
                    down,
                    self.hc_count,
                    self.hidden,
                    self.low_rank,
                    self.eps as f32,
                )
            })?;
            let mixed = crate::ops::dup(crate::ops::DupStage::Hc, rows, || {
                crate::ops::hc_gate_up_mix(
                    &low,
                    up,
                    stream,
                    &self.norm_w,
                    &scales,
                    self.hc_count,
                    self.hidden,
                    self.low_rank,
                )
            })?;
            return Ok((mixed, inject));
        }
        count_route(rows, 1);
        let (normed, inject) = crate::ops::dup(crate::ops::DupStage::Hc, rows, || {
            crate::ops::hc_norm(
                stream,
                &self.norm_w,
                self.inject_dense.as_ref(),
                self.hc_count,
                self.hidden,
                self.eps as f32,
            )
        })?;
        Ok((self.bottleneck_mix(&normed, rows)?, inject))
    }

    /// The split read path after the grouped norm: the bottleneck's two
    /// matmuls around the activation, then the mix-and-collapse against the
    /// normed carrier.
    fn bottleneck_mix(&self, normed: &Tensor, rows: usize) -> Result<Tensor> {
        // The bottleneck's two matmuls take the vendored dense gemm at prefill
        // (`QLinear::forward_gemm`, above `dense_mm_min_seq()`), each arm
        // separately revocable by `XWEN_HC_GEMM_QMATMUL` because their shapes
        // differ (down k = hc_count*hidden, up k = low_rank). Below the gemm's
        // row threshold a Q8_0 projection is the same `QMatMul` gemv either
        // way. A projection held as a BF16 plane takes the route
        // `bf16_route` names: the bf16 gemv inside its row window, the
        // split-activation gemm above the dense gemm's threshold, the
        // one-term tensor gemm there when it is opted in, and the exact f32
        // `QMatMul` otherwise.
        let arms = crate::ops::hc_gemm_qmatmul();
        let (low_in, down_route) = crate::ops::dup(crate::ops::DupStage::Hc, rows, || {
            crate::ops::dup(crate::ops::DupStage::HcGemm, rows, || {
                Self::bottleneck(
                    &self.down,
                    &self.down_bf16,
                    self.down_split,
                    normed,
                    rows,
                    arms.down_on_qmatmul(),
                )
            })
        })?;
        count_route(rows, 3 + down_route as usize);
        let low = crate::ops::dup(crate::ops::DupStage::Hc, rows, || {
            crate::ops::hc_silu_quarter(&low_in, self.hc_count)
        })?;
        // The up projection and the mix as one dispatch where the up gemm is
        // one the fused kernel copies; the projection's output is then never
        // written to memory. It is counted as its own route, the gemm's
        // kernel not having launched, and sits under the gemm's probe, which
        // on this arm repeats the mix with it.
        let route = Self::matmul_route(
            &self.up,
            &self.up_bf16,
            self.up_split,
            rows,
            arms.up_on_qmatmul(),
        );
        let fold = self.up_mix_weight(route, &low, normed);
        if rows > 1 {
            crate::ops::count_hc_up_mix(fold.is_some());
        }
        if let Some((weight, folded)) = fold {
            count_route(rows, 3 + HC_MATMUL_ROUTES + folded as usize);
            return crate::ops::dup(crate::ops::DupStage::Hc, rows, || {
                crate::ops::dup(crate::ops::DupStage::HcGemm, rows, || {
                    crate::ops::hc_up_mix(weight, &low, normed, self.hc_count, self.hidden)
                })
            });
        }
        let (up, up_route) = crate::ops::dup(crate::ops::DupStage::Hc, rows, || {
            crate::ops::dup(crate::ops::DupStage::HcGemm, rows, || {
                Self::bottleneck(
                    &self.up,
                    &self.up_bf16,
                    self.up_split,
                    &low,
                    rows,
                    arms.up_on_qmatmul(),
                )
            })
        })?;
        count_route(rows, 3 + HC_MATMUL_ROUTES + up_route as usize);
        crate::ops::dup(crate::ops::DupStage::Hc, rows, || {
            crate::ops::hc_mix(&up, normed, self.hc_count, self.hidden)
        })
    }

    /// Whether [`write_read`](Self::write_read) runs the write-back and this
    /// gate's norm as one dispatch for these operands. It does wherever the
    /// read would start with the single-threadgroup norm: more than one row
    /// and at least `XWEN_HC_SPLIT_MAX_N` of them, outside the fused decode
    /// gate's row window, on the vendored kernels, with operands the kernel
    /// can bind and a pipeline this device launches. Anywhere else, and under
    /// `XWEN_HC_WRITE_NORM_CLASSIC`, it is the two calls.
    pub fn folds_write(&self, stream: &Tensor, block_out: &Tensor, strength: &Tensor) -> bool {
        let Ok(rows) = stream.dim(0) else {
            return false;
        };
        !crate::ops::hc_write_norm_classic()
            && crate::ops::hc_write_norm_rows_ok(rows)
            && stream.dtype() == DType::F32
            && self.fused(stream)
            && self.gate_weights(rows).is_none()
            && Self::bindable(block_out, stream)
            && Self::bindable(strength, stream)
            && block_out.dims() == [rows, self.hidden]
            && strength.dims() == [rows, self.hc_count]
            && *self.write_norm_launches.get_or_init(|| {
                crate::ops::hc_write_norm_pipelines_ok(
                    self.norm_w.device(),
                    self.hidden,
                    self.inject_dense.is_some(),
                )
            })
    }

    /// [`hc_write`] of a block's output and then this gate's
    /// [`read`](Self::read) of the carrier it leaves: `(carrier, mixed,
    /// inject)`. At prefill the write-back and the grouped norm run as one
    /// dispatch (`ops::hc_write_norm`), the carrier being formed in the norm's
    /// own threadgroup and never read back, which is every value the two calls
    /// return bit for bit. Where [`folds_write`](Self::folds_write) says no it
    /// is the two calls.
    ///
    /// The operands are taken by value and released as soon as the write is
    /// encoded, so the old carrier's buffer is free for the bottleneck's
    /// intermediates, as it is when the write is its own launch.
    pub fn write_read(
        &self,
        stream: Tensor,
        block_out: Tensor,
        strength: Tensor,
    ) -> Result<(Tensor, Tensor, Option<Tensor>)> {
        if !self.folds_write(&stream, &block_out, &strength) {
            let written = hc_write(&stream, &block_out, &strength)?;
            drop((stream, block_out, strength));
            let (mixed, inject) = self.read(&written)?;
            return Ok((written, mixed, inject));
        }
        let rows = stream.dim(0)?;
        crate::ops::count_hc_write_norm(true);
        count_route(rows, 1);
        let (written, normed, inject) = crate::ops::dup(crate::ops::DupStage::Hc, rows, || {
            crate::ops::hc_write_norm(
                &stream,
                &block_out,
                &strength,
                &self.norm_w,
                self.inject_dense.as_ref(),
                self.hc_count,
                self.hidden,
                self.eps as f32,
            )
        })?;
        drop((stream, block_out, strength));
        Ok((written, self.bottleneck_mix(&normed, rows)?, inject))
    }

    /// [`read`](Self::read) for the tail mixer, where there is no injection head
    /// and the caller wants the `[n, hidden]` vector alone.
    pub fn mix(&self, stream: &Tensor) -> Result<Tensor> {
        let (mixed, inject) = self.read(stream)?;
        if inject.is_some() {
            bail!("mix() called on a gate that has an injection head; use read()");
        }
        Ok(mixed)
    }
}

/// Writes one block's output back into the RAW carrier:
/// `stream[s] += block_out * inject[s]` for every stream `s`.
///
/// `stream` is `[n, hc_count * hidden]`, `block_out` is `[n, hidden]` and
/// `inject` is `[n, hc_count]` — the `2·sigmoid` strengths [`HcRead::read`]
/// returned. The write is purely additive, so a zero block output leaves the
/// carrier bit-identical whatever the strengths are.
///
/// A free function rather than a method: the write consumes the injection
/// weights the read produced, and takes nothing else from the gate.
///
/// A multi-row call is counted as a write-back launched on its own
/// (`ops::hc_write_norm_counts`), which is every one
/// [`HcRead::write_read`] did not fold into a norm.
pub fn hc_write(stream: &Tensor, block_out: &Tensor, inject: &Tensor) -> Result<Tensor> {
    let (n, width) = stream.dims2()?;
    let (n_out, hidden) = block_out.dims2()?;
    let (n_inj, hc_count) = inject.dims2()?;
    ensure!(
        n == n_out && n == n_inj,
        "row counts differ: carrier {n}, block output {n_out}, injection {n_inj}"
    );
    ensure!(
        hc_count * hidden == width,
        "carrier is {width} wide but the block output ({hidden}) times the stream \
         count ({hc_count}) is {}",
        hc_count * hidden
    );
    if n > 1 {
        crate::ops::count_hc_write_norm(false);
    }
    // One pass, out of place, bit-identical to the chain below. The kernel
    // takes contiguous f32 operands only; anything else keeps the chain rather
    // than failing.
    if !crate::ops::hc_classic()
        && stream.device().is_metal()
        && [stream, block_out, inject]
            .iter()
            .all(|t| t.dtype() == DType::F32 && t.is_contiguous())
    {
        return crate::ops::dup(crate::ops::DupStage::Hc, n, || {
            crate::ops::hc_write(stream, block_out, inject)
        });
    }
    let scaled = block_out
        .reshape((n, 1, hidden))?
        .broadcast_mul(&inject.reshape((n, hc_count, 1))?)?;
    Ok((stream.reshape((n, hc_count, hidden))? + scaled)?.reshape((n, width))?)
}

/// Seeds the residual carrier from the token embeddings: `[n, hidden]` becomes
/// `[n, hc_count * hidden]` by TILING the embedding, `[x, x, x, x]`.
///
/// Tiling, not interleaving. Every consumer downstream reads stream `s` as the
/// contiguous slice `s * hidden .. (s + 1) * hidden`, so an interleaved seed
/// would put one element of every stream where the first stream belongs and
/// still typecheck all the way to the logits.
pub fn seed_stream(embed: &Tensor, hc_count: usize) -> Result<Tensor> {
    ensure!(hc_count > 0, "the carrier needs at least one stream");
    let (_n, _hidden) = embed.dims2()?;
    let copies = vec![embed; hc_count];
    Ok(Tensor::cat(&copies, 1)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen4exp::ref_hc::{GatedResidualRef, HcMixerRef};
    use candle_core::Device;
    use serde_json::Value;

    const FIXTURE_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/qwen4exp/");

    /// The ops here are device ops; Metal is the target and the only place the
    /// production path runs, so a machine without it cannot grade this.
    fn dev() -> Device {
        Device::new_metal(0).expect("qwen4exp hc tests need the Metal device")
    }

    fn fixture(name: &str) -> Value {
        let path = format!("{FIXTURE_DIR}{name}");
        let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
        serde_json::from_str(&text).unwrap_or_else(|e| panic!("{path}: {e}"))
    }

    /// Fixture floats are the shortest f64 repr of an exact f32, so parsing as
    /// f64 and casting recovers the original bits.
    fn vec1(v: &Value) -> Vec<f32> {
        v.as_array()
            .expect("expected an array")
            .iter()
            .map(|x| x.as_f64().expect("expected a number") as f32)
            .collect()
    }

    /// A `[rows][cols]` fixture array flattened row-major.
    fn vec2(v: &Value) -> Vec<f32> {
        v.as_array()
            .expect("expected an array of rows")
            .iter()
            .flat_map(vec1)
            .collect()
    }

    fn f32_field(v: &Value, key: &str) -> f32 {
        v[key]
            .as_f64()
            .unwrap_or_else(|| panic!("missing float field {key}")) as f32
    }

    fn tensor2(data: &[f32], rows: usize, cols: usize, dev: &Device) -> Tensor {
        assert_eq!(data.len(), rows * cols, "tensor2 shape mismatch");
        Tensor::from_slice(data, (rows, cols), dev).unwrap()
    }

    fn flat(t: &Tensor) -> Vec<f32> {
        t.flatten_all().unwrap().to_vec1::<f32>().unwrap()
    }

    fn assert_close(got: &[f32], want: &[f32], tol: f32, what: &str) {
        assert_eq!(got.len(), want.len(), "{what}: length mismatch");
        let mut worst = 0.0f32;
        let mut worst_at = 0usize;
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            let d = (g - w).abs();
            if d > worst {
                worst = d;
                worst_at = i;
            }
        }
        assert!(
            worst <= tol,
            "{what}: max abs deviation {worst} > {tol} at index {worst_at} \
             (got {}, want {})",
            got[worst_at],
            want[worst_at]
        );
    }

    /// Relative L2 error, the measure the ops tests grade device kernels by.
    fn rel_l2(got: &[f32], want: &[f32]) -> f32 {
        assert_eq!(got.len(), want.len(), "rel_l2: length mismatch");
        let num: f64 = got
            .iter()
            .zip(want)
            .map(|(g, w)| ((g - w) as f64).powi(2))
            .sum();
        let den: f64 = want.iter().map(|w| (*w as f64).powi(2)).sum();
        (num.sqrt() / den.sqrt().max(f64::MIN_POSITIVE)) as f32
    }

    /// Deterministic pseudo-random f32s (LCG, no deps), in roughly [-0.5, 0.5].
    fn seeded(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (0..n)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((s >> 33) as f32 / (1u64 << 31) as f32) - 0.5
            })
            .collect()
    }

    /// The elementwise floor the fixture reports, widened as its README
    /// suggests.
    fn suggested_tol(floor: f32) -> f32 {
        (10.0 * floor).max(1e-6)
    }

    fn block_gate_from_fixture(f: &Value, dev: &Device) -> HcRead {
        let cfg = &f["config"];
        let hc_count = cfg["hc_count"].as_u64().unwrap() as usize;
        let hidden = cfg["hidden_size"].as_u64().unwrap() as usize;
        let low_rank = cfg["hc_lowrank"].as_u64().unwrap() as usize;
        let eps = cfg["rms_norm_eps"].as_f64().unwrap();
        let width = hc_count * hidden;
        let w = &f["weights"];
        HcRead::from_tensors(
            hc_count,
            hidden,
            low_rank,
            eps,
            Tensor::from_slice(&vec1(&w["hc_norm_weight_mult"]), width, dev).unwrap(),
            &tensor2(&vec2(&w["input_mix_weight_down"]), low_rank, width, dev),
            &tensor2(&vec2(&w["input_mix_weight_up"]), width, low_rank, dev),
            Some(&tensor2(
                &vec2(&w["block_inject_weight"]),
                hc_count,
                width,
                dev,
            )),
        )
        .unwrap()
    }

    /// The whole gate against the transformers-generated fixture: read (mixed
    /// vector and injection weights), write-back with an identity block, and the
    /// injection-head-less tail mixer.
    #[test]
    fn hc_read_write_matches_fixture() {
        let dev = dev();
        let f = fixture("gated_residual.json");
        let gate = block_gate_from_fixture(&f, &dev);
        let n = f["input_stream"].as_array().unwrap().len();
        let stream = tensor2(&vec2(&f["input_stream"]), n, gate.width(), &dev);

        let (mixed, inject) = gate.read(&stream).unwrap();
        let inject = inject.expect("a block gate has an injection head");
        assert_eq!(mixed.dims(), &[n, gate.hidden]);
        assert_eq!(inject.dims(), &[n, gate.hc_count]);
        assert_close(
            &flat(&mixed),
            &vec2(&f["mixed_output"]),
            suggested_tol(f32_field(&f, "f64_delta_mixed")),
            "hc read mixed_output",
        );
        assert_close(
            &flat(&inject),
            &vec2(&f["injection_weights"]),
            suggested_tol(f32_field(&f, "f64_delta_injection")),
            "hc read injection_weights",
        );

        // The fixture's block is the identity, so the block output is the mixed
        // vector itself, and the write lands on the RAW carrier.
        let written = hc_write(&stream, &mixed, &inject).unwrap();
        assert_close(
            &flat(&written),
            &vec2(&f["stream_out_identity_block"]),
            suggested_tol(f32_field(&f, "f64_delta_stream_out")),
            "hc_write stream_out_identity_block",
        );

        let tm = &f["tail_mixer"];
        let cfg = &f["config"];
        let hc_count = cfg["hc_count"].as_u64().unwrap() as usize;
        let hidden = cfg["hidden_size"].as_u64().unwrap() as usize;
        let low_rank = cfg["hc_lowrank"].as_u64().unwrap() as usize;
        let width = hc_count * hidden;
        let tw = &tm["weights"];
        let mixer = HcRead::from_tensors(
            hc_count,
            hidden,
            low_rank,
            cfg["rms_norm_eps"].as_f64().unwrap(),
            Tensor::from_slice(&vec1(&tw["hc_norm_weight_mult"]), width, &dev).unwrap(),
            &tensor2(&vec2(&tw["input_mix_weight_down"]), low_rank, width, &dev),
            &tensor2(&vec2(&tw["input_mix_weight_up"]), width, low_rank, &dev),
            None,
        )
        .unwrap();
        assert!(!mixer.has_inject());
        let tn = tm["input_stream"].as_array().unwrap().len();
        let tail_in = tensor2(&vec2(&tm["input_stream"]), tn, width, &dev);
        assert_close(
            &flat(&mixer.mix(&tail_in).unwrap()),
            &vec2(&tm["mixed_output"]),
            suggested_tol(f32_field(&f, "f64_delta_tail_mixed")),
            "tail mixer mixed_output",
        );
    }

    /// A zero block output leaves the carrier bit-identical no matter what the
    /// injection weights say — the write is purely additive.
    #[test]
    fn hc_write_of_zero_is_identity() {
        let dev = dev();
        let f = fixture("gated_residual.json");
        let gate = block_gate_from_fixture(&f, &dev);
        let n = f["input_stream"].as_array().unwrap().len();
        let stream = tensor2(&vec2(&f["input_stream"]), n, gate.width(), &dev);
        let (_, inject) = gate.read(&stream).unwrap();
        let zeros = Tensor::zeros((n, gate.hidden), DType::F32, &dev).unwrap();
        let out = hc_write(&stream, &zeros, &inject.unwrap()).unwrap();
        assert_eq!(flat(&out), flat(&stream));
    }

    /// The device path against the frozen CPU oracle at the checkpoint's real
    /// geometry (hidden 2560, hc_count 4, low_rank 320), where the bottleneck
    /// reduces over 10240 elements and any accumulation difference would show.
    #[test]
    fn hc_matches_reference_at_real_geometry() {
        let dev = dev();
        let (hc_count, hidden, low_rank, n) = (4usize, 2560usize, 320usize, 5usize);
        let width = hc_count * hidden;
        let eps = 1e-6f64;

        // Norm weights sit near 1 (the converter's baked `1 + w`), everything
        // else is zero-centered.
        let norm_w: Vec<f32> = seeded(width, 11).iter().map(|v| 1.0 + 0.1 * v).collect();
        let down_w = seeded(low_rank * width, 22);
        let up_w = seeded(width * low_rank, 33);
        let inject_w = seeded(hc_count * width, 44);
        let stream_v = seeded(n * width, 55);
        let block_out_v = seeded(n * hidden, 66);

        let reference = GatedResidualRef {
            hc_count,
            hidden,
            low_rank,
            norm_w: norm_w.clone(),
            down_w: down_w.clone(),
            up_w: up_w.clone(),
            inject_w: inject_w.clone(),
        };
        let (want_mixed, want_inject) = reference.read_batch(&stream_v, eps as f32);
        let mut want_stream = stream_v.clone();
        reference.write_batch(&mut want_stream, &block_out_v, &want_inject);

        let gate = HcRead::from_tensors(
            hc_count,
            hidden,
            low_rank,
            eps,
            Tensor::from_slice(&norm_w, width, &dev).unwrap(),
            &tensor2(&down_w, low_rank, width, &dev),
            &tensor2(&up_w, width, low_rank, &dev),
            Some(&tensor2(&inject_w, hc_count, width, &dev)),
        )
        .unwrap();

        let stream = tensor2(&stream_v, n, width, &dev);
        let (mixed, inject) = gate.read(&stream).unwrap();
        let inject = inject.unwrap();
        let got_mixed = flat(&mixed);
        let got_inject = flat(&inject);
        assert!(
            rel_l2(&got_mixed, &want_mixed) <= 1e-5,
            "mixed rel_l2 {} > 1e-5",
            rel_l2(&got_mixed, &want_mixed)
        );
        assert!(
            rel_l2(&got_inject, &want_inject) <= 1e-5,
            "inject rel_l2 {} > 1e-5",
            rel_l2(&got_inject, &want_inject)
        );

        let block_out = tensor2(&block_out_v, n, hidden, &dev);
        let got_stream = flat(&hc_write(&stream, &block_out, &inject).unwrap());
        assert!(
            rel_l2(&got_stream, &want_stream) <= 1e-5,
            "written carrier rel_l2 {} > 1e-5",
            rel_l2(&got_stream, &want_stream)
        );

        // The same weights with the injection head dropped are the tail mixer,
        // and its mixed vector is the block gate's — the inject head is the only
        // difference between the two.
        let mixer_ref = HcMixerRef {
            hc_count,
            hidden,
            low_rank,
            norm_w,
            down_w: down_w.clone(),
            up_w: up_w.clone(),
        };
        let mixer = HcRead::from_tensors(
            hc_count,
            hidden,
            low_rank,
            eps,
            Tensor::from_slice(&mixer_ref.norm_w, width, &dev).unwrap(),
            &tensor2(&down_w, low_rank, width, &dev),
            &tensor2(&up_w, width, low_rank, &dev),
            None,
        )
        .unwrap();
        let want_tail = mixer_ref.mix_batch(&stream_v, eps as f32);
        let got_tail = flat(&mixer.mix(&stream).unwrap());
        assert!(
            rel_l2(&got_tail, &want_tail) <= 1e-5,
            "tail mixer rel_l2 {} > 1e-5",
            rel_l2(&got_tail, &want_tail)
        );
    }

    /// The live read path against the candle chain it replaces, at the real
    /// geometry and over the same gate weights.
    ///
    /// The chain here is spelled out rather than called, so that an edit to
    /// either implementation shows up as a failure instead of silently moving
    /// the target. Under `XWEN_HC_CLASSIC` the two sides are the same code and
    /// this only re-proves the transcription; under the default it is what pins
    /// the vendored kernels to the chain. The norm and the mix partition
    /// reductions the chain runs in one order, so it grades at 1e-6 rather than
    /// bitwise.
    #[test]
    fn read_matches_the_candle_chain() {
        let dev = dev();
        let (hc_count, hidden, low_rank, n) = (4usize, 2560usize, 320usize, 5usize);
        let width = hc_count * hidden;
        let eps = 1e-6f64;

        let norm_w: Vec<f32> = seeded(width, 111).iter().map(|v| 1.0 + 0.1 * v).collect();
        let gate = HcRead::from_tensors(
            hc_count,
            hidden,
            low_rank,
            eps,
            Tensor::from_slice(&norm_w, width, &dev).unwrap(),
            &tensor2(&seeded(low_rank * width, 222), low_rank, width, &dev),
            &tensor2(&seeded(width * low_rank, 333), width, low_rank, &dev),
            Some(&tensor2(
                &seeded(hc_count * width, 444),
                hc_count,
                width,
                &dev,
            )),
        )
        .unwrap();
        let stream = tensor2(&seeded(n * width, 555), n, width, &dev);

        let (mixed, inject) = gate.read(&stream).unwrap();
        let inject = inject.expect("a block gate has an injection head");

        let inv_hc = 1.0 / hc_count as f64;
        let normed = gate.grouped_norm(&stream).unwrap();
        let low = silu(
            &gate
                .down
                .forward(&normed)
                .unwrap()
                .affine(inv_hc, 0.0)
                .unwrap(),
        )
        .unwrap();
        let mix = sigmoid(&gate.up.forward(&low).unwrap()).unwrap();
        let want_mixed = (mix * &normed)
            .unwrap()
            .reshape((n, hc_count, hidden))
            .unwrap()
            .sum(1)
            .unwrap()
            .affine(inv_hc, 0.0)
            .unwrap();
        let want_inject = sigmoid(
            &gate
                .inject
                .as_ref()
                .unwrap()
                .forward(&normed)
                .unwrap()
                .affine(inv_hc, 0.0)
                .unwrap(),
        )
        .unwrap()
        .affine(2.0, 0.0)
        .unwrap();

        let e = rel_l2(&flat(&mixed), &flat(&want_mixed));
        assert!(e <= 1e-6, "mixed vs the candle chain: rel_l2 {e} > 1e-6");
        let e = rel_l2(&flat(&inject), &flat(&want_inject));
        assert!(e <= 1e-6, "inject vs the candle chain: rel_l2 {e} > 1e-6");

        // The write-back is a multiply and an add in a fixed order on both
        // paths, so it is held to bits, not a tolerance.
        let block_out = tensor2(&seeded(n * hidden, 666), n, hidden, &dev);
        let got = hc_write(&stream, &block_out, &inject).unwrap();
        let scaled = block_out
            .reshape((n, 1, hidden))
            .unwrap()
            .broadcast_mul(&inject.reshape((n, hc_count, 1)).unwrap())
            .unwrap();
        let want = (stream.reshape((n, hc_count, hidden)).unwrap() + scaled)
            .unwrap()
            .reshape((n, width))
            .unwrap();
        for (i, (g, w)) in flat(&got).iter().zip(flat(&want).iter()).enumerate() {
            assert_eq!(
                g.to_bits(),
                w.to_bits(),
                "hc_write element {i} differs (got {g:?}, want {w:?})"
            );
        }
    }

    /// A gate weight quantized q8_0 the way the checkpoint stores it, as a
    /// `QLinear` that also carries the raw plane the fused decode gate reads.
    fn q8_linear(dev: &Device, out_dim: usize, in_dim: usize, data: &[f32]) -> QLinear {
        use candle_core::quantized::{GgmlDType, QStorage, QTensor};
        use std::sync::Arc;
        let dense = Tensor::from_vec(data.to_vec(), (out_dim, in_dim), &Device::Cpu).unwrap();
        let qcpu = QTensor::quantize(&dense, GgmlDType::Q8_0).unwrap();
        // One upload, two views — the plane and the QMatMul read identical
        // bytes, exactly as `Weights::qlinear_with_buffer` pairs them.
        let storage = QStorage::from_data(qcpu.data().unwrap(), dev, GgmlDType::Q8_0).unwrap();
        let QStorage::Metal(qms) = &storage else {
            panic!("expected Metal quantized storage")
        };
        let buffer = Arc::new(qms.buffer().clone());
        let qt = Arc::new(QTensor::new(storage, (out_dim, in_dim)).unwrap());
        QLinear::from_qtensor_with_buffer(qt, buffer)
            .unwrap()
            .without_mv_ext()
    }

    /// The live read path at a DECODE token count, where it takes the fused
    /// gate: two dispatches for the grouped norm, the injection head, both q8_0
    /// bottleneck projections, the activation and the mix, where the split path
    /// spends six.
    ///
    /// The expected value is the CANDLE chain over the same quantized bytes —
    /// `grouped_norm`, both projections through `QLinear`/`QMatMul`, candle's
    /// silu and sigmoid — not the vendored split kernels. That is the classic
    /// path `XWEN_HC_CLASSIC` restores, and grading against it holds the fused
    /// gate to the same target the four-kernel read gate is held to by
    /// `read_matches_the_candle_chain` one test above. It is spelled out rather
    /// than called so an edit to either shows up as a failure instead of
    /// silently moving the target. The fused kernels reassociate both dot
    /// products, so this is 1e-5 and not the 1e-6 that test grades at. Under
    /// `XWEN_HC_GATE_CLASSIC` (or `XWEN_HC_CLASSIC`) the two sides are nearly
    /// the same code and this mostly re-proves the transcription, which is why
    /// the reachability assertions below are not optional.
    #[test]
    fn read_fuses_the_gate_at_decode() {
        let dev = dev();
        let (hc_count, hidden, low_rank, n) = (4usize, 2560usize, 320usize, 1usize);
        let width = hc_count * hidden;
        let eps = 1e-6f64;

        let norm_w: Vec<f32> = seeded(width, 777).iter().map(|v| 1.0 + 0.1 * v).collect();
        let inject_v = seeded(hc_count * width, 888);
        let inject_dense = tensor2(&inject_v, hc_count, width, &dev);
        let inject_lin = QLinear::from_qtensor(std::sync::Arc::new(
            candle_core::quantized::QTensor::quantize(
                &inject_dense,
                candle_core::quantized::GgmlDType::F32,
            )
            .unwrap(),
        ))
        .unwrap();
        let gate = HcRead::assemble(
            hc_count,
            hidden,
            low_rank,
            eps,
            Tensor::from_slice(&norm_w, width, &dev).unwrap(),
            q8_linear(&dev, low_rank, width, &seeded(low_rank * width, 999)),
            q8_linear(&dev, width, low_rank, &seeded(width * low_rank, 1010)),
            Some(inject_lin),
            Some(inject_dense),
        )
        .unwrap();
        // The branch under test is reachable only with both projections planed
        // and the geometry covered; without that this test would grade the
        // candle chain against itself. The token count is checked against the
        // SHIPPED ceiling rather than the effective one, so pinning the classic
        // arm through `XWEN_HC_GATE_FUSED_MAX_N=0` leaves the transcription
        // check standing exactly as the kill switch does.
        assert!(gate.down.plane().is_some() && gate.up.plane().is_some());
        assert!(crate::ops::hc_gate_fused_supported(
            hc_count,
            hidden,
            low_rank,
            gate.down.plane().unwrap().dtype,
        ));
        assert!(n <= crate::ops::HC_GATE_FUSED_MAX_N);

        let stream = tensor2(&seeded(n * width, 1111), n, width, &dev);
        // ... and the fused READ path has to be taken at all, since the gate is
        // a branch inside it. `fused` covers the kill switch, the device, the
        // carrier's contiguity and the norm kernel's own geometry bound; it says
        // nothing about the planes or the gate's geometry, so it stands
        // alongside the three assertions above rather than replacing them.
        assert!(
            gate.fused(&stream),
            "the fused read path must be reachable, or this grades the candle \
             chain against itself"
        );
        let (mixed, inject) = gate.read(&stream).unwrap();
        let inject = inject.expect("a block gate has an injection head");

        let inv_hc = 1.0 / hc_count as f64;
        let normed = gate.grouped_norm(&stream).unwrap();
        let low = silu(
            &gate
                .down
                .forward(&normed)
                .unwrap()
                .affine(inv_hc, 0.0)
                .unwrap(),
        )
        .unwrap();
        let mix = sigmoid(&gate.up.forward(&low).unwrap()).unwrap();
        let want_mixed = (mix * &normed)
            .unwrap()
            .reshape((n, hc_count, hidden))
            .unwrap()
            .sum(1)
            .unwrap()
            .affine(inv_hc, 0.0)
            .unwrap();
        let want_inject = sigmoid(
            &gate
                .inject
                .as_ref()
                .unwrap()
                .forward(&normed)
                .unwrap()
                .affine(inv_hc, 0.0)
                .unwrap(),
        )
        .unwrap()
        .affine(2.0, 0.0)
        .unwrap();

        let e = rel_l2(&flat(&mixed), &flat(&want_mixed));
        assert!(e <= 1e-5, "fused gate mixed vs the split path: rel_l2 {e}");
        let e = rel_l2(&flat(&inject), &flat(&want_inject));
        assert!(e <= 1e-5, "fused gate inject vs the split path: rel_l2 {e}");

        // The tail mixer takes the same kernels with no head threadgroup.
        let tail = HcRead::assemble(
            hc_count,
            hidden,
            low_rank,
            eps,
            Tensor::from_slice(&norm_w, width, &dev).unwrap(),
            q8_linear(&dev, low_rank, width, &seeded(low_rank * width, 999)),
            q8_linear(&dev, width, low_rank, &seeded(width * low_rank, 1010)),
            None,
            None,
        )
        .unwrap();
        let e = rel_l2(&flat(&tail.mix(&stream).unwrap()), &flat(&want_mixed));
        assert!(e <= 1e-5, "fused tail mixer vs the split path: rel_l2 {e}");
    }

    /// The ceiling is a real edge, not a comment: at
    /// `HC_GATE_FUSED_MAX_N` tokens the read takes the fused gate, and at one
    /// more it takes the split path.
    ///
    /// Both sides are pinned BITWISE against the arm they should have taken,
    /// recomputed here from the same gate. That is the cleanest reachability
    /// signal available — the two arms agree only to a tolerance, so a bitwise
    /// match with one of them is proof of which ran, where a tolerance check
    /// would pass either way. It also means the test says nothing about
    /// numerics; `gate_fused_matches_reference` owns that.
    #[test]
    fn the_fused_gate_ends_at_its_ceiling() {
        let dev = dev();
        let (hc_count, hidden, low_rank) = (4usize, 2560usize, 320usize);
        let width = hc_count * hidden;
        let eps = 1e-6f64;
        let ceiling = crate::ops::HC_GATE_FUSED_MAX_N;

        let norm_w: Vec<f32> = seeded(width, 1212).iter().map(|v| 1.0 + 0.1 * v).collect();
        let inject_dense = tensor2(&seeded(hc_count * width, 1313), hc_count, width, &dev);
        let inject_lin = QLinear::from_qtensor(std::sync::Arc::new(
            candle_core::quantized::QTensor::quantize(
                &inject_dense,
                candle_core::quantized::GgmlDType::F32,
            )
            .unwrap(),
        ))
        .unwrap();
        let gate = HcRead::assemble(
            hc_count,
            hidden,
            low_rank,
            eps,
            Tensor::from_slice(&norm_w, width, &dev).unwrap(),
            q8_linear(&dev, low_rank, width, &seeded(low_rank * width, 1414)),
            q8_linear(&dev, width, low_rank, &seeded(width * low_rank, 1515)),
            Some(inject_lin),
            Some(inject_dense),
        )
        .unwrap();

        let bits = |t: &Tensor| -> Vec<u32> { flat(t).iter().map(|v| v.to_bits()).collect() };

        // At the ceiling: the two gate kernels, called directly with what
        // `read_fused` would pass them.
        let stream = tensor2(&seeded(ceiling * width, 1616), ceiling, width, &dev);
        assert!(gate.fused(&stream));
        let (mixed, _) = gate.read(&stream).unwrap();
        let (low, _, scales) = crate::ops::hc_gate_down(
            &stream,
            &gate.norm_w,
            gate.inject_dense.as_ref(),
            crate::ops::HcGateWeight::Q8(gate.down.plane().unwrap()),
            hc_count,
            hidden,
            low_rank,
            eps as f32,
        )
        .unwrap();
        let want = crate::ops::hc_gate_up_mix(
            &low,
            crate::ops::HcGateWeight::Q8(gate.up.plane().unwrap()),
            &stream,
            &gate.norm_w,
            &scales,
            hc_count,
            hidden,
            low_rank,
        )
        .unwrap();
        assert_eq!(
            bits(&mixed),
            bits(&want),
            "at n = {ceiling} the read must be the fused gate, bit for bit"
        );

        // One token past it: the split path. `forward` rather than
        // `forward_gemm` because the two are the same call below
        // `dense_mm_min_seq`, which makes this transcription independent of
        // XWEN_HC_GEMM_QMATMUL.
        let n = ceiling + 1;
        let stream = tensor2(&seeded(n * width, 1717), n, width, &dev);
        let (mixed, _) = gate.read(&stream).unwrap();
        let (normed, _) = crate::ops::hc_norm(
            &stream,
            &gate.norm_w,
            gate.inject_dense.as_ref(),
            hc_count,
            hidden,
            eps as f32,
        )
        .unwrap();
        let low =
            crate::ops::hc_silu_quarter(&gate.down.forward(&normed).unwrap(), hc_count).unwrap();
        let want =
            crate::ops::hc_mix(&gate.up.forward(&low).unwrap(), &normed, hc_count, hidden).unwrap();
        assert_eq!(
            bits(&mixed),
            bits(&want),
            "at n = {n} the read must be the split path, bit for bit"
        );
    }

    /// bf16-rounded values three ways: the dense BF16 plane, the same values
    /// as dense f32 on the device, and on the host.
    fn bf16_rounded(
        dev: &Device,
        v: Vec<f32>,
        rows: usize,
        cols: usize,
    ) -> (Tensor, Tensor, Vec<f32>) {
        let bf = Tensor::from_vec(v, (rows, cols), &Device::Cpu)
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap();
        let f = bf.to_dtype(DType::F32).unwrap();
        (
            bf.to_device(dev).unwrap(),
            f.to_device(dev).unwrap(),
            flat(&f),
        )
    }

    fn bits(t: &Tensor) -> Vec<u32> {
        flat(t).iter().map(|v| v.to_bits()).collect()
    }

    /// A gate whose projections the file stores BF16, at Qwen4-35B-A3B's
    /// geometry (four streams of 2048, bottleneck 256, a 256-run carrier). It
    /// decodes on the fused gate's bf16 kernels, takes the bf16 gemv on the
    /// split path inside that kernel's row window, runs the exact f32
    /// `QMatMul` from there to the dense gemm's row threshold, and above that
    /// the split-activation gemm (or the one-term tensor gemm when the prefill
    /// opt-in is on, or `QMatMul` again under a switch that revokes both).
    /// Each arm is pinned BITWISE against the kernels it should have called,
    /// which is what proves the route; the oracle bound is what proves the
    /// numbers, and the split-activation gemm is held to the f32 bound.
    #[test]
    fn a_bf16_gate_decodes_on_bf16_kernels_and_prefills_on_the_split_gemm() {
        let dev = dev();
        let (hc_count, hidden, low_rank) = (4usize, 2048usize, 256usize);
        let width = hc_count * hidden;
        let eps = 1e-6f64;
        let ceiling = if crate::ops::hc_gate_fused_enabled() {
            crate::ops::hc_gate_fused_max_n()
        } else {
            0
        };
        let gemv_rows = crate::ops::MATMUL_BF16_GEMV_MAX_ROWS;
        let arms = crate::ops::hc_gemm_qmatmul();

        let norm_w: Vec<f32> = seeded(width, 2121).iter().map(|v| 1.0 + 0.1 * v).collect();
        let inject_v: Vec<f32> = seeded(hc_count * width, 2222)
            .iter()
            .map(|v| 0.04 * v)
            .collect();
        let down_src: Vec<f32> = seeded(low_rank * width, 2323)
            .iter()
            .map(|v| 0.06 * v)
            .collect();
        let up_src: Vec<f32> = seeded(width * low_rank, 2424)
            .iter()
            .map(|v| 0.1 * v)
            .collect();
        let (down_bf, down_f, down_v) = bf16_rounded(&dev, down_src, low_rank, width);
        let (up_bf, up_f, up_v) = bf16_rounded(&dev, up_src, width, low_rank);
        let inject_t = tensor2(&inject_v, hc_count, width, &dev);

        let f32_gate = HcRead::from_tensors(
            hc_count,
            hidden,
            low_rank,
            eps,
            Tensor::from_slice(&norm_w, width, &dev).unwrap(),
            &down_f,
            &up_f,
            Some(&inject_t),
        )
        .unwrap();
        // Without planes there is nothing for the gate kernels to read: this
        // is the state of a BF16 file under XWEN_HC_BF16_CLASSIC, and of this
        // checkpoint before the planes existed.
        assert!(!f32_gate.decodes_fused());
        assert_eq!(f32_gate.bf16_planes(), 0);
        let gate = f32_gate.with_bf16_planes(Some(down_bf.clone()), Some(up_bf.clone()));
        assert_eq!(gate.bf16_planes(), 2);
        assert_eq!(
            gate.split_planes(),
            2,
            "these weights bound both activations far inside f16's range"
        );
        assert_eq!(
            gate.decodes_fused(),
            ceiling >= 1,
            "a bf16 gate at this geometry takes the fused decode gate when it is on"
        );

        let reference = GatedResidualRef {
            hc_count,
            hidden,
            low_rank,
            norm_w: norm_w.clone(),
            down_w: down_v,
            up_w: up_v,
            inject_w: inject_v,
        };

        // 32 is the last row count below the dense gemm's default threshold,
        // 64 and 200 are above it, 200 with a partial token tile.
        let mut sizes = vec![1usize, gemv_rows, gemv_rows + 1, 32, 64, 200];
        if ceiling >= 1 {
            sizes.extend([ceiling, ceiling + 1]);
        }
        for n in sizes {
            let stream_v: Vec<f32> = seeded(n * width, 2525 + n as u64)
                .iter()
                .map(|v| 4.0 * v)
                .collect();
            let stream = tensor2(&stream_v, n, width, &dev);
            assert!(gate.fused(&stream));
            let (mixed, inject) = gate.read(&stream).unwrap();
            let inject = inject.expect("a block gate has an injection head");

            let chain = |down_route: Option<HcMatmul>, up_route: Option<HcMatmul>, forced: bool| {
                let (normed, _) = crate::ops::hc_norm(
                    &stream,
                    &gate.norm_w,
                    gate.inject_dense.as_ref(),
                    hc_count,
                    hidden,
                    eps as f32,
                )
                .unwrap();
                // The entry points production calls, so the pin below is
                // on its route, except the one-term gemm, which is named:
                // above the gemv's window `matmul_bf16` is the classic
                // float-tile gemm under XWEN_ATTN_MM_CLASSIC.
                let mm =
                    |route: Option<HcMatmul>, w: &Tensor, lin: &QLinear, x: &Tensor| match route {
                        Some(HcMatmul::Bf16Split) => crate::ops::matmul_bf16_split(w, x).unwrap(),
                        Some(HcMatmul::Bf16Gemm) if forced => {
                            crate::ops::bf16::matmul_bf16_one_term(w, x).unwrap()
                        }
                        Some(_) => crate::ops::matmul_bf16(w, x).unwrap(),
                        None => lin.forward(x).unwrap(),
                    };
                let low_in = mm(down_route, &down_bf, &gate.down, &normed);
                let low = crate::ops::hc_silu_quarter(&low_in, hc_count).unwrap();
                let up = mm(up_route, &up_bf, &gate.up, &low);
                crate::ops::hc_mix(&up, &normed, hc_count, hidden).unwrap()
            };
            // The gemm above the gemv's window, with everything that revokes
            // it: the one-term opt-in, else the split-activation default.
            let gemm = |on_qmatmul: bool| {
                let on = !on_qmatmul
                    && !crate::ops::dense_mm_classic()
                    && n > crate::ops::dense_mm_min_seq();
                if on && crate::ops::hc_bf16_prefill() {
                    Some(HcMatmul::Bf16Gemm)
                } else if on && !crate::ops::hc_bf16_split_classic() {
                    Some(HcMatmul::Bf16Split)
                } else {
                    None
                }
            };
            let gemv = Some(HcMatmul::Bf16Gemv);
            let split = |d, u| chain(d, u, false);
            let (want, exact) = if n <= ceiling {
                let (low, _, scales) = crate::ops::hc_gate_down(
                    &stream,
                    &gate.norm_w,
                    gate.inject_dense.as_ref(),
                    crate::ops::HcGateWeight::Bf16(&down_bf),
                    hc_count,
                    hidden,
                    low_rank,
                    eps as f32,
                )
                .unwrap();
                let mixed = crate::ops::hc_gate_up_mix(
                    &low,
                    crate::ops::HcGateWeight::Bf16(&up_bf),
                    &stream,
                    &gate.norm_w,
                    &scales,
                    hc_count,
                    hidden,
                    low_rank,
                )
                .unwrap();
                (mixed, true)
            } else if n <= gemv_rows {
                (split(gemv, gemv), true)
            } else {
                let (d, u) = (gemm(arms.down_on_qmatmul()), gemm(arms.up_on_qmatmul()));
                let one_term = |r| r == Some(HcMatmul::Bf16Gemm);
                (split(d, u), !(one_term(d) || one_term(u)))
            };
            assert_eq!(
                bits(&mixed),
                bits(&want),
                "n = {n}: the read took another route"
            );
            if n > gemv_rows {
                // The three prefill routes are different code with different
                // numbers, so the pin above is not one chain compared with
                // itself. The gemv's window ends at 8 rows, so from 9 up the
                // one-term and the split-activation gemm are both tensor
                // kernels, named here whatever the process's switches route.
                let f32_route = split(None, None);
                let one_term = chain(Some(HcMatmul::Bf16Gemm), Some(HcMatmul::Bf16Gemm), true);
                let two_term = chain(Some(HcMatmul::Bf16Split), Some(HcMatmul::Bf16Split), true);
                assert_ne!(
                    bits(&f32_route),
                    bits(&one_term),
                    "n = {n}: the f32 route and the bf16 tensor gemm must differ"
                );
                {
                    assert_ne!(
                        bits(&f32_route),
                        bits(&two_term),
                        "n = {n}: the f32 route and the split-activation gemm must differ"
                    );
                    assert_ne!(
                        bits(&one_term),
                        bits(&two_term),
                        "n = {n}: the one-term and the split-activation gemm must differ"
                    );
                    // The split-activation gemm is in the f32 class and the
                    // one-term gemm is not, on the same inputs.
                    let (want_mixed, _) = reference.read_batch(&stream_v, eps as f32);
                    let e2 = rel_l2(&flat(&two_term), &want_mixed);
                    let e1 = rel_l2(&flat(&one_term), &want_mixed);
                    assert!(e2 <= 1e-5, "n = {n}: split-activation gemm rel_l2 {e2}");
                    assert!(
                        e1 > 4.0 * e2,
                        "n = {n}: the one-term gemm ({e1}) should sit well outside \
                         the split-activation gemm ({e2})"
                    );
                }
            }

            // 1e-5 wherever every product is f32 over exactly widened weights,
            // which the split-activation gemm holds too; the one-term bf16
            // tensor gemm consumes the activation at reduced precision, the
            // class every other prefill gemm here is in.
            let tol = if exact { 1e-5 } else { 2e-3 };
            let (want_mixed, want_inject) = reference.read_batch(&stream_v, eps as f32);
            let e = rel_l2(&flat(&mixed), &want_mixed);
            assert!(e <= tol, "n = {n}: mixed vs ref_hc rel_l2 {e}");
            let e = rel_l2(&flat(&inject), &want_inject);
            assert!(e <= 1e-5, "n = {n}: inject vs ref_hc rel_l2 {e}");
        }
    }

    /// One gate may hold its two projections in different forms; each kernel
    /// is picked from its own weight. BF16 down and Q8_0 up here, checked
    /// against the kernels called by hand and against the candle chain over
    /// the same weights.
    #[test]
    fn a_gate_with_a_bf16_down_and_a_q8_up_decodes_fused() {
        let dev = dev();
        let (hc_count, hidden, low_rank) = (4usize, 2048usize, 256usize);
        let width = hc_count * hidden;
        let eps = 1e-6f64;
        let norm_w: Vec<f32> = seeded(width, 3131).iter().map(|v| 1.0 + 0.1 * v).collect();
        let inject_v = seeded(hc_count * width, 3232);
        let inject_dense = tensor2(&inject_v, hc_count, width, &dev);
        let f32_lin = |t: &Tensor| {
            QLinear::from_qtensor(std::sync::Arc::new(
                candle_core::quantized::QTensor::quantize(t, GgmlDType::F32).unwrap(),
            ))
            .unwrap()
        };
        let down_src: Vec<f32> = seeded(low_rank * width, 3333)
            .iter()
            .map(|v| 0.06 * v)
            .collect();
        let (down_bf, down_f, _) = bf16_rounded(&dev, down_src, low_rank, width);
        let gate = HcRead::assemble(
            hc_count,
            hidden,
            low_rank,
            eps,
            Tensor::from_slice(&norm_w, width, &dev).unwrap(),
            f32_lin(&down_f),
            q8_linear(&dev, width, low_rank, &seeded(width * low_rank, 3434)),
            Some(f32_lin(&inject_dense)),
            Some(inject_dense),
        )
        .unwrap()
        .with_bf16_planes(Some(down_bf.clone()), None);
        assert_eq!(gate.bf16_planes(), 1);
        if !crate::ops::hc_gate_fused_enabled() {
            assert!(!gate.decodes_fused());
            return;
        }
        let (down, up) = gate.gate_weights(1).expect("both forms are covered");
        assert_eq!(
            (down.dtype(), up.dtype()),
            (GgmlDType::BF16, GgmlDType::Q8_0)
        );
        assert!(gate.decodes_fused());

        let stream = tensor2(&seeded(width, 3535), 1, width, &dev);
        let (mixed, inject) = gate.read(&stream).unwrap();
        let (low, want_inject, scales) = crate::ops::hc_gate_down(
            &stream,
            &gate.norm_w,
            gate.inject_dense.as_ref(),
            crate::ops::HcGateWeight::Bf16(&down_bf),
            hc_count,
            hidden,
            low_rank,
            eps as f32,
        )
        .unwrap();
        let want = crate::ops::hc_gate_up_mix(
            &low,
            crate::ops::HcGateWeight::Q8(gate.up.plane().unwrap()),
            &stream,
            &gate.norm_w,
            &scales,
            hc_count,
            hidden,
            low_rank,
        )
        .unwrap();
        assert_eq!(bits(&mixed), bits(&want), "the read took another route");
        assert_eq!(
            bits(&inject.unwrap()),
            bits(&want_inject.unwrap()),
            "the write strengths took another route"
        );

        let normed = gate.grouped_norm(&stream).unwrap();
        let low = silu(
            &gate
                .down
                .forward(&normed)
                .unwrap()
                .affine(1.0 / hc_count as f64, 0.0)
                .unwrap(),
        )
        .unwrap();
        let mix = sigmoid(&gate.up.forward(&low).unwrap()).unwrap();
        let chain = (mix * &normed)
            .unwrap()
            .reshape((1, hc_count, hidden))
            .unwrap()
            .sum(1)
            .unwrap()
            .affine(1.0 / hc_count as f64, 0.0)
            .unwrap();
        let e = rel_l2(&flat(&mixed), &flat(&chain));
        assert!(e > 0.0 && e <= 1e-5, "mixed vs the candle chain rel_l2 {e}");
    }

    /// A BF16 projection the bf16 kernels would refuse keeps its `QLinear`
    /// instead of failing the read. A bottleneck of 48 is not a whole number of
    /// 32-wide runs, which the up projection's kernels need, so that plane is
    /// dropped as the loader drops it; the down plane is fine and stays. The
    /// gate then reads on the split path, bf16 gemv down and `QMatMul` up, and
    /// still agrees with the oracle.
    #[test]
    fn a_bf16_plane_the_kernels_refuse_leaves_that_projection_on_qmatmul() {
        let dev = dev();
        let (hc_count, hidden, low_rank) = (4usize, 512usize, 48usize);
        let width = hc_count * hidden;
        let eps = 1e-6f64;
        let norm_w: Vec<f32> = seeded(width, 4141).iter().map(|v| 1.0 + 0.1 * v).collect();
        let inject_v: Vec<f32> = seeded(hc_count * width, 4242)
            .iter()
            .map(|v| 0.04 * v)
            .collect();
        let down_src: Vec<f32> = seeded(low_rank * width, 4343)
            .iter()
            .map(|v| 0.06 * v)
            .collect();
        let up_src: Vec<f32> = seeded(width * low_rank, 4444)
            .iter()
            .map(|v| 0.1 * v)
            .collect();
        let (down_bf, down_f, down_v) = bf16_rounded(&dev, down_src, low_rank, width);
        let (up_bf, up_f, up_v) = bf16_rounded(&dev, up_src, width, low_rank);
        let inject_t = tensor2(&inject_v, hc_count, width, &dev);
        let gate = HcRead::from_tensors(
            hc_count,
            hidden,
            low_rank,
            eps,
            Tensor::from_slice(&norm_w, width, &dev).unwrap(),
            &down_f,
            &up_f,
            Some(&inject_t),
        )
        .unwrap()
        .with_bf16_planes(Some(down_bf), Some(up_bf));
        assert!(gate.down_bf16.is_some(), "the down plane is readable");
        assert!(
            gate.up_bf16.is_none(),
            "an up plane with k = 48 is not one the bf16 kernels read"
        );
        assert!(!gate.decodes_fused());
        // A plane of another dtype is no plane either.
        let f32_plane = HcRead::from_tensors(
            hc_count,
            hidden,
            low_rank,
            eps,
            Tensor::from_slice(&norm_w, width, &dev).unwrap(),
            &down_f,
            &up_f,
            Some(&inject_t),
        )
        .unwrap()
        .with_bf16_planes(Some(down_f.clone()), None);
        assert_eq!(f32_plane.bf16_planes(), 0);

        let reference = GatedResidualRef {
            hc_count,
            hidden,
            low_rank,
            norm_w,
            down_w: down_v,
            up_w: up_v,
            inject_w: inject_v,
        };
        for n in [1usize, 5, 40] {
            let stream_v: Vec<f32> = seeded(n * width, 4545 + n as u64)
                .iter()
                .map(|v| 4.0 * v)
                .collect();
            let stream = tensor2(&stream_v, n, width, &dev);
            let (mixed, _) = gate.read(&stream).unwrap();
            let (want_mixed, _) = reference.read_batch(&stream_v, eps as f32);
            let tol = if crate::ops::hc_bf16_prefill() && n > 8 {
                2e-3
            } else {
                1e-5
            };
            let e = rel_l2(&flat(&mixed), &want_mixed);
            assert!(e <= tol, "n = {n}: mixed vs ref_hc rel_l2 {e}");
        }
    }

    /// The split-activation gemm stages each activation as half, so a gate
    /// takes it only where its weights prove no activation leaves f16's range.
    /// A norm weight large enough to break the down projection's bound closes
    /// both projections; a down projection whose rows are long enough to break
    /// the up projection's bound closes that one alone. A closed projection
    /// runs the f32 `QMatMul`, bit for bit.
    #[test]
    fn a_gate_outside_the_activation_bound_keeps_the_f32_matmul() {
        let dev = dev();
        let (hc_count, hidden, low_rank) = (4usize, 2048usize, 256usize);
        let width = hc_count * hidden;
        let eps = 1e-6f64;
        let n = 64usize;
        assert!(n > crate::ops::dense_mm_min_seq() || crate::ops::dense_mm_min_seq() != 32);
        let inject_v: Vec<f32> = seeded(hc_count * width, 3222)
            .iter()
            .map(|v| 0.04 * v)
            .collect();
        let inject_t = tensor2(&inject_v, hc_count, width, &dev);
        let up_src: Vec<f32> = seeded(width * low_rank, 3424)
            .iter()
            .map(|v| 0.1 * v)
            .collect();
        let (up_bf, up_f, _) = bf16_rounded(&dev, up_src, width, low_rank);
        let stream_v: Vec<f32> = seeded(n * width, 3525).iter().map(|v| 4.0 * v).collect();
        let stream = tensor2(&stream_v, n, width, &dev);

        // (norm weight scale, down weight scale, expected (down, up)).
        // sqrt(2048) = 45.3: a norm weight near 2000 puts the normed carrier
        // past the bound. A down row of 8192 weights of scale 200 has an L2 norm
        // in the thousands, and that times sqrt(8192) * 1.1 / 4 is past it too.
        let cases = [
            (1.0f32, 0.06f32, (true, true)),
            (2000.0, 0.06, (false, false)),
            (1.0, 200.0, (true, false)),
        ];
        for (norm_scale, down_scale, (down_ok, up_ok)) in cases {
            let norm_w: Vec<f32> = seeded(width, 3121)
                .iter()
                .map(|v| norm_scale * (1.0 + 0.1 * v))
                .collect();
            let down_src: Vec<f32> = seeded(low_rank * width, 3323)
                .iter()
                .map(|v| down_scale * v)
                .collect();
            let (down_bf, down_f, _) = bf16_rounded(&dev, down_src, low_rank, width);
            let build = || {
                HcRead::from_tensors(
                    hc_count,
                    hidden,
                    low_rank,
                    eps,
                    Tensor::from_slice(&norm_w, width, &dev).unwrap(),
                    &down_f,
                    &up_f,
                    Some(&inject_t),
                )
                .unwrap()
            };
            let gate = build().with_bf16_planes(Some(down_bf.clone()), Some(up_bf.clone()));
            assert_eq!(
                (gate.down_split, gate.up_split),
                (down_ok, up_ok),
                "norm x{norm_scale}, down x{down_scale}"
            );
            assert_eq!(
                gate.split_planes(),
                usize::from(down_ok) + usize::from(up_ok)
            );

            let (mixed, _) = gate.read(&stream).unwrap();
            let (f32_mixed, _) = build().read(&stream).unwrap();
            let revoked = crate::ops::hc_bf16_split_classic()
                || crate::ops::hc_bf16_prefill()
                || crate::ops::dense_mm_classic()
                || crate::ops::hc_gemm_qmatmul() != crate::ops::HcGemmQmatmul::Neither
                || n <= crate::ops::dense_mm_min_seq()
                || !gate.fused(&stream);
            if revoked {
                continue;
            }
            // The exact mix the bounds name: each projection on the split
            // gemm when it is open and on the f32 `QMatMul` when it is not.
            let (normed, _) = crate::ops::hc_norm(
                &stream,
                &gate.norm_w,
                gate.inject_dense.as_ref(),
                hc_count,
                hidden,
                eps as f32,
            )
            .unwrap();
            let mm = |open: bool, w: &Tensor, lin: &QLinear, x: &Tensor| {
                if open {
                    crate::ops::matmul_bf16_split(w, x).unwrap()
                } else {
                    lin.forward(x).unwrap()
                }
            };
            let low_in = mm(down_ok, &down_bf, &gate.down, &normed);
            let low = crate::ops::hc_silu_quarter(&low_in, hc_count).unwrap();
            let up = mm(up_ok, &up_bf, &gate.up, &low);
            let want = crate::ops::hc_mix(&up, &normed, hc_count, hidden).unwrap();
            assert_eq!(
                bits(&mixed),
                bits(&want),
                "norm x{norm_scale}, down x{down_scale}: not the mix the bounds name"
            );
            if down_ok || up_ok {
                assert_ne!(
                    bits(&mixed),
                    bits(&f32_mixed),
                    "norm x{norm_scale}, down x{down_scale}: an open projection runs the split gemm"
                );
            } else {
                assert_eq!(
                    bits(&mixed),
                    bits(&f32_mixed),
                    "norm x{norm_scale}, down x{down_scale}: a closed gate is the f32 matmul"
                );
            }
        }
    }

    /// Two more things close the split-activation gemm for a gate, each
    /// leaving it on the f32 matmul: an RMS eps that is not positive and
    /// finite, under which the activation bound proves nothing, and a plane
    /// that would lose too much of itself to half's subnormal range. The
    /// second is per projection.
    #[test]
    fn a_bad_eps_or_a_plane_under_the_half_floor_closes_the_split_gemm() {
        let dev = dev();
        let (hc_count, hidden, low_rank) = (2usize, 64usize, 32usize);
        let width = hc_count * hidden;
        let norm_w: Vec<f32> = seeded(width, 4121).iter().map(|v| 1.0 + 0.1 * v).collect();
        let plane = |rows: usize, cols: usize, seed: u64, scale: f32| {
            let v: Vec<f32> = seeded(rows * cols, seed)
                .iter()
                .map(|v| scale * v)
                .collect();
            bf16_rounded(&dev, v, rows, cols)
        };
        let build = |eps: f64, down_scale: f32, up_scale: f32| {
            let (down_bf, down_f, _) = plane(low_rank, width, 4323, down_scale);
            let (up_bf, up_f, _) = plane(width, low_rank, 4424, up_scale);
            HcRead::from_tensors(
                hc_count,
                hidden,
                low_rank,
                eps,
                Tensor::from_slice(&norm_w, width, &dev).unwrap(),
                &down_f,
                &up_f,
                None,
            )
            .unwrap()
            .with_bf16_planes(Some(down_bf), Some(up_bf))
        };
        let split = |g: &HcRead| (g.down_split, g.up_split);
        assert_eq!(split(&build(1e-6, 0.06, 0.1)), (true, true));
        for eps in [0.0, -1e-6, f64::NAN, f64::INFINITY] {
            let gate = build(eps, 0.06, 0.1);
            assert_eq!(gate.bf16_planes(), 2);
            assert_eq!(split(&gate), (false, false), "eps {eps}");
        }
        // Weights of 1e-6 are all in half's subnormal range, whose step is
        // 6e-8: a twentieth of each is rounding.
        assert_eq!(split(&build(1e-6, 1e-6, 0.1)), (false, true));
        assert_eq!(split(&build(1e-6, 0.06, 1e-6)), (true, false));
        // A value that is not finite refuses, wherever it sits: in the norm
        // weight or a down row it voids the activation bound, in a plane its
        // floor loss. Each is planted FIRST, with finite values after it.
        let planted = |mut v: Vec<f32>, bad: f32| {
            v[0] = bad;
            v
        };
        for bad in [f32::NAN, f32::INFINITY] {
            let (down_bf, down_f, _) = plane(low_rank, width, 4323, 0.06);
            let (up_bf, up_f, _) = plane(width, low_rank, 4424, 0.1);
            let gate = |norm: Vec<f32>, down: Tensor, up: Tensor| {
                HcRead::from_tensors(
                    hc_count,
                    hidden,
                    low_rank,
                    1e-6,
                    Tensor::from_slice(&norm, width, &dev).unwrap(),
                    &down_f,
                    &up_f,
                    None,
                )
                .unwrap()
                .with_bf16_planes(Some(down), Some(up))
            };
            let poisoned = |t: &Tensor| {
                let (r, c) = t.dims2().unwrap();
                let v = planted(flat(&t.to_dtype(DType::F32).unwrap()), bad);
                Tensor::from_vec(v, (r, c), &dev)
                    .unwrap()
                    .to_dtype(DType::BF16)
                    .unwrap()
            };
            let bad_norm = gate(planted(norm_w.clone(), bad), down_bf.clone(), up_bf.clone());
            assert_eq!(split(&bad_norm), (false, false), "norm weight {bad}");
            let bad_down = gate(norm_w.clone(), poisoned(&down_bf), up_bf.clone());
            assert_eq!(split(&bad_down), (false, false), "down weight {bad}");
            let bad_up = gate(norm_w.clone(), down_bf.clone(), poisoned(&up_bf));
            assert_eq!(split(&bad_up), (true, false), "up weight {bad}");
            assert_eq!(
                HcRead::weight_floor_loss(&poisoned(&up_bf)).unwrap(),
                f64::INFINITY
            );
        }
        let (tiny, _, _) = plane(low_rank, width, 4525, 1e-6);
        let (fine, _, _) = plane(low_rank, width, 4525, 0.06);
        assert!(HcRead::weight_floor_loss(&tiny).unwrap() > 1e-3);
        assert!(HcRead::weight_floor_loss(&fine).unwrap() < HcRead::SPLIT_WEIGHT_FLOOR_MAX);
    }

    /// A write-back followed by a gate's read is that pair of calls bit for
    /// bit, on every output, whichever route it takes: one dispatch for the
    /// write and the norm from the split launch's ceiling up, the two calls
    /// below it, at one row and inside the fused decode gate's window. The
    /// route is read from this thread's launch counter and held to
    /// `folds_write`, so a gate that silently kept two launches at prefill
    /// fails here; the row counts are taken from the configured ceiling, so
    /// the test means the same under any `XWEN_HC_SPLIT_MAX_N`. Both arms of
    /// the kill switch run. A gate with a head and the tail mixer's shape,
    /// without one.
    #[test]
    fn a_write_then_read_is_the_two_calls_bitwise() {
        let dev = dev();
        let (hc_count, hidden, low_rank) = (4usize, 2048usize, 256usize);
        let width = hc_count * hidden;
        let norm_w: Vec<f32> = seeded(width, 5121).iter().map(|v| 1.0 + 0.1 * v).collect();
        let down: Vec<f32> = seeded(low_rank * width, 5323)
            .iter()
            .map(|v| 0.06 * v)
            .collect();
        let up: Vec<f32> = seeded(width * low_rank, 5424)
            .iter()
            .map(|v| 0.1 * v)
            .collect();
        let (down_bf, down_f, _) = bf16_rounded(&dev, down, low_rank, width);
        let (up_bf, up_f, _) = bf16_rounded(&dev, up, width, low_rank);
        let inject_v: Vec<f32> = seeded(hc_count * width, 5222)
            .iter()
            .map(|v| 0.04 * v)
            .collect();
        let inject_t = tensor2(&inject_v, hc_count, width, &dev);
        for head in [Some(&inject_t), None] {
            let gate = HcRead::from_tensors(
                hc_count,
                hidden,
                low_rank,
                1e-6,
                Tensor::from_slice(&norm_w, width, &dev).unwrap(),
                &down_f,
                &up_f,
                head,
            )
            .unwrap()
            .with_bf16_planes(Some(down_bf.clone()), Some(up_bf.clone()));
            let floor = crate::ops::hc_split_max_n().max(2);
            let prefill = floor.max(crate::ops::hc_gate_fused_max_n() + 1);
            for (n, classic) in [
                1usize,
                2,
                floor - 1,
                floor,
                floor + 1,
                prefill,
                prefill + 168,
            ]
            .into_iter()
            .flat_map(|n| [(n, false), (n, true)])
            {
                crate::ops::force_hc_write_norm_classic(Some(classic));
                let t = |len: usize, cols: usize, seed: u64, scale: f32| {
                    let v: Vec<f32> = seeded(len, seed).iter().map(|v| scale * v).collect();
                    tensor2(&v, len / cols, cols, &dev)
                };
                let stream = t(n * width, width, 5525 + n as u64, 4.0);
                let block_out = t(n * hidden, hidden, 5626 + n as u64, 2.0);
                let strength = t(n * hc_count, hc_count, 5727 + n as u64, 1.0);

                let folds = gate.folds_write(&stream, &block_out, &strength);
                let before = crate::ops::hc_write_norm_counts_local();
                let (written, mixed, inject) = gate
                    .write_read(stream.clone(), block_out.clone(), strength.clone())
                    .unwrap();
                let after = crate::ops::hc_write_norm_counts_local();
                let want_counts = match (n > 1, folds) {
                    (false, _) => before,
                    (true, true) => (before.0 + 1, before.1),
                    (true, false) => (before.0, before.1 + 1),
                };
                assert_eq!(after, want_counts, "n = {n}: the route counter");
                assert!(!(folds && (classic || n == 1 || n < floor)), "n = {n}");
                if n >= prefill && !classic && !crate::ops::hc_classic() {
                    assert!(
                        folds,
                        "n = {n}: a prefill-sized batch must take the fused launch"
                    );
                }
                crate::ops::force_hc_write_norm_classic(None);

                let want_written = hc_write(&stream, &block_out, &strength).unwrap();
                let (want_mixed, want_inject) = gate.read(&want_written).unwrap();
                assert_eq!(bits(&written), bits(&want_written), "n = {n}: carrier");
                assert_eq!(bits(&mixed), bits(&want_mixed), "n = {n}: mixed");
                assert_eq!(inject.is_some(), head.is_some());
                if let (Some(got), Some(want)) = (&inject, &want_inject) {
                    assert_eq!(bits(got), bits(want), "n = {n}: inject");
                }
                // The write-back is live: the gate did not read the old carrier.
                let (stale, _) = gate.read(&stream).unwrap();
                assert_ne!(bits(&mixed), bits(&stale), "n = {n}: read the old carrier");
            }
        }
    }

    /// A prefill read with the mix folded into the up gemm is the read with
    /// the two launched separately, bit for bit, for both up projections the
    /// fold takes: a Q8_0 plane on the dense gemm and a BF16 plane on the
    /// split-activation gemm. Both arms of the kill switch run in this
    /// process, and the route is read from this thread's counter, so a gate
    /// that silently kept two launches fails here. Row counts are taken from
    /// the dense gemm's configured threshold: at or below it, and inside the
    /// bf16 gemv's row window whatever the threshold is set to, there is no
    /// up gemm to fold into and the read must not fold. An up projection with
    /// no plane (f32 on `QMatMul`) never folds. Every multi-row read is
    /// counted once, on whichever path it took, and a folded one is counted
    /// as its own up route and not as the gemm it replaced. With the DOWN arm
    /// alone sent to `QMatMul` the up still folds; with the up arm sent there
    /// it does not.
    #[test]
    fn a_read_with_the_mix_in_the_up_gemm_is_the_separate_read_bitwise() {
        let dev = dev();
        let (hc_count, hidden, low_rank) = (4usize, 2048usize, 256usize);
        let width = hc_count * hidden;
        let norm_w: Vec<f32> = seeded(width, 6121).iter().map(|v| 1.0 + 0.1 * v).collect();
        let down: Vec<f32> = seeded(low_rank * width, 6323)
            .iter()
            .map(|v| 0.06 * v)
            .collect();
        let up: Vec<f32> = seeded(width * low_rank, 6424)
            .iter()
            .map(|v| 0.6 * v)
            .collect();
        let norm = || Tensor::from_slice(&norm_w, width, &dev).unwrap();

        let (down_bf, down_f, _) = bf16_rounded(&dev, down.clone(), low_rank, width);
        let (up_bf, up_f, _) = bf16_rounded(&dev, up.clone(), width, low_rank);
        let bf16 = HcRead::from_tensors(
            hc_count,
            hidden,
            low_rank,
            1e-6,
            norm(),
            &down_f,
            &up_f,
            None,
        )
        .unwrap()
        .with_bf16_planes(Some(down_bf), Some(up_bf));
        let q8 = HcRead::assemble(
            hc_count,
            hidden,
            low_rank,
            1e-6,
            norm(),
            q8_linear(&dev, low_rank, width, &down),
            q8_linear(&dev, width, low_rank, &up),
            None,
            None,
        )
        .unwrap();
        let plain = HcRead::from_tensors(
            hc_count,
            hidden,
            low_rank,
            1e-6,
            norm(),
            &down_f,
            &up_f,
            None,
        )
        .unwrap();

        let gemm_floor = crate::ops::dense_mm_min_seq();
        let fold_floor = gemm_floor.max(crate::ops::MATMUL_BF16_GEMV_MAX_ROWS);
        use crate::ops::HcGemmQmatmul;
        for arm in [None, Some(HcGemmQmatmul::Down), Some(HcGemmQmatmul::Up)] {
            crate::ops::force_hc_gemm_qmatmul(arm);
            let gemm_live = !crate::ops::dense_mm_classic()
                && !crate::ops::hc_classic()
                && !crate::ops::hc_gemm_qmatmul().up_on_qmatmul();
            if arm == Some(HcGemmQmatmul::Down) {
                assert!(crate::ops::hc_gemm_qmatmul().down_on_qmatmul());
                assert!(!crate::ops::hc_gemm_qmatmul().up_on_qmatmul());
            }
            if arm == Some(HcGemmQmatmul::Up) {
                assert!(!gemm_live);
            }
            for (name, gate, takes) in [
                (
                    "bf16",
                    &bf16,
                    gemm_live
                        && bf16.up_split
                        && !crate::ops::hc_bf16_prefill()
                        && !crate::ops::hc_bf16_split_classic(),
                ),
                ("q8_0", &q8, gemm_live),
                ("f32", &plain, false),
            ] {
                for n in [
                    2usize,
                    gemm_floor.max(2),
                    gemm_floor + 1,
                    gemm_floor + 137,
                    1803,
                ] {
                    let v: Vec<f32> = seeded(n * width, 6525 + n as u64)
                        .iter()
                        .map(|v| 4.0 * v)
                        .collect();
                    let stream = tensor2(&v, n, width, &dev);
                    let read = |classic: bool| {
                        crate::ops::force_hc_up_mix_classic(Some(classic));
                        let before = crate::ops::hc_up_mix_counts_local();
                        let routes = hc_route_counts_local().1;
                        let (mixed, inject) = gate.read(&stream).unwrap();
                        let after = crate::ops::hc_up_mix_counts_local();
                        let ran = hc_route_counts_local().1;
                        crate::ops::force_hc_up_mix_classic(None);
                        assert!(inject.is_none());
                        let up: Vec<u64> =
                            ran.up.iter().zip(&routes.up).map(|(a, b)| a - b).collect();
                        (bits(&mixed), (after.0 - before.0, after.1 - before.1), up)
                    };
                    let (fused, fused_counts, fused_up) = read(false);
                    let (separate, separate_counts, separate_up) = read(true);
                    let what = format!("{name} n = {n} arm = {arm:?}");
                    assert_eq!(fused, separate, "{what}: the two arms");
                    let split_path = gate.fused(&stream) && gate.gate_weights(n).is_none();
                    let folds = takes && split_path && n > fold_floor;
                    assert_eq!(
                        fused_counts,
                        if folds { (1, 0) } else { (0, 1) },
                        "{what}: the default's route"
                    );
                    assert_eq!(separate_counts, (0, 1), "{what}: the kill switch's route");
                    let mix_routes = |up: &[u64]| {
                        up[HcMatmul::GemmMix as usize] + up[HcMatmul::Bf16SplitMix as usize]
                    };
                    let folded_route = if name == "bf16" {
                        HcMatmul::Bf16SplitMix
                    } else {
                        HcMatmul::GemmMix
                    };
                    if folds {
                        assert_eq!(fused_up.iter().sum::<u64>(), 1, "{what}");
                        assert_eq!(fused_up[folded_route as usize], 1, "{what}: {fused_up:?}");
                    } else {
                        assert_eq!(mix_routes(&fused_up), 0, "{what}: {fused_up:?}");
                    }
                    assert_eq!(mix_routes(&separate_up), 0, "{what}: {separate_up:?}");
                    assert_eq!(
                        separate_up.iter().sum::<u64>(),
                        u64::from(split_path),
                        "{what}: {separate_up:?}"
                    );
                }
            }
        }
        crate::ops::force_hc_gemm_qmatmul(None);

        // The fold's own row floor, asked of the admission directly: a Q8_0
        // up projection reaches the dense gemm inside the gemv's window only
        // under a lowered `XWEN_DENSE_MM_MIN_SEQ`, and must not fold there.
        if !crate::ops::hc_up_mix_classic() {
            let window = crate::ops::MATMUL_BF16_GEMV_MAX_ROWS;
            for (gate, route, folded) in [
                (&q8, HcMatmul::Gemm, HcMatmul::GemmMix),
                (&bf16, HcMatmul::Bf16Split, HcMatmul::Bf16SplitMix),
            ] {
                for n in [1usize, 2, window, window + 1, 40] {
                    let low = tensor2(&seeded(n * low_rank, 31), n, low_rank, &dev);
                    let normed = tensor2(&seeded(n * width, 32), n, width, &dev);
                    let fold = gate.up_mix_weight(route, &low, &normed).map(|(_, r)| r);
                    assert_eq!(fold, (n > window).then_some(folded), "n = {n} {route:?}");
                }
                let low = tensor2(&seeded(40 * low_rank, 31), 40, low_rank, &dev);
                let normed = tensor2(&seeded(40 * width, 32), 40, width, &dev);
                for other in [HcMatmul::QMatMul, HcMatmul::Bf16Gemv, HcMatmul::Bf16Gemm] {
                    assert!(gate.up_mix_weight(other, &low, &normed).is_none());
                }
            }
            assert!(
                plain
                    .up_mix_weight(
                        HcMatmul::Gemm,
                        &tensor2(&seeded(40 * low_rank, 31), 40, low_rank, &dev),
                        &tensor2(&seeded(40 * width, 32), 40, width, &dev),
                    )
                    .is_none()
            );
        }
        // Under the defaults both planed gates fold a prefill-sized read.
        if std::env::vars_os().all(|(k, _)| {
            let k = k.to_string_lossy();
            !(k.starts_with("XWEN_HC_") || k.starts_with("XWEN_DENSE_MM"))
        }) {
            assert!(
                bf16.up_split,
                "the test's bf16 up plane is outside the split bound"
            );
            let stream = tensor2(&seeded(64 * width, 77), 64, width, &dev);
            for gate in [&bf16, &q8] {
                let before = crate::ops::hc_up_mix_counts_local();
                gate.read(&stream).unwrap();
                let after = crate::ops::hc_up_mix_counts_local();
                assert_eq!((after.0 - before.0, after.1 - before.1), (1, 0));
            }
        }
    }

    /// The route table, over every setting of the switches in one run: the
    /// gemv inside its 8-row window whatever they say; nothing from there to
    /// the dense gemm's threshold; above it the one-term opt-in before the
    /// split-activation gemm, the split gemm only inside its bound and with
    /// its switch unset, and nothing at all under either revoking switch.
    #[test]
    fn the_bf16_route_table_holds_under_every_switch() {
        let gemv = crate::ops::MATMUL_BF16_GEMV_MAX_ROWS;
        assert_eq!(gemv, 8);
        for bits in 0u32..32 {
            let on = |i: u32| bits & (1 << i) != 0;
            let (on_qmatmul, dense_mm_classic, one_term, split_classic, split_ok) =
                (on(0), on(1), on(2), on(3), on(4));
            for min_seq in [32usize, 100] {
                let s = Bf16Switches {
                    on_qmatmul,
                    dense_mm_classic,
                    dense_mm_min_seq: min_seq,
                    one_term,
                    split_classic,
                };
                for rows in [1usize, gemv, gemv + 1, min_seq, min_seq + 1, 2048] {
                    let want = if rows <= gemv {
                        Some(HcMatmul::Bf16Gemv)
                    } else if on_qmatmul || dense_mm_classic || rows <= min_seq {
                        None
                    } else if one_term {
                        Some(HcMatmul::Bf16Gemm)
                    } else if split_ok && !split_classic {
                        Some(HcMatmul::Bf16Split)
                    } else {
                        None
                    };
                    assert_eq!(
                        HcRead::bf16_route_under(rows, split_ok, s),
                        want,
                        "rows {rows}, {s:?}, split_ok {split_ok}"
                    );
                }
            }
        }
        // The cases a precedence slip would change, spelled out.
        let s = |one_term, split_classic| Bf16Switches {
            on_qmatmul: false,
            dense_mm_classic: false,
            dense_mm_min_seq: 32,
            one_term,
            split_classic,
        };
        let route = |split_ok, sw| HcRead::bf16_route_under(2048, split_ok, sw);
        assert_eq!(route(true, s(false, false)), Some(HcMatmul::Bf16Split));
        assert_eq!(route(true, s(true, false)), Some(HcMatmul::Bf16Gemm));
        assert_eq!(route(true, s(true, true)), Some(HcMatmul::Bf16Gemm));
        assert_eq!(route(true, s(false, true)), None);
        assert_eq!(route(false, s(false, false)), None);
        assert_eq!(route(false, s(true, false)), Some(HcMatmul::Bf16Gemm));
        assert_eq!(HcRead::bf16_route_under(32, true, s(false, false)), None);
        assert_eq!(
            HcRead::bf16_route_under(33, true, s(false, false)),
            Some(HcMatmul::Bf16Split)
        );
    }

    /// The dump's labels over the route counters.
    #[test]
    fn route_counts_label_what_ran() {
        let none = HcRouteCounts::default();
        assert_eq!(none.gate_label(), "none");
        assert_eq!(none.gemm_label(), None);
        // The five routes a projection launches on its own; the two folded
        // up routes are zero unless a case below sets them.
        let wide = |r: [u64; 5]| -> [u64; HC_MATMUL_ROUTES] {
            std::array::from_fn(|i| r.get(i).copied().unwrap_or(0))
        };
        let c = |gate_fused, gate_split, down: [u64; 5], up: [u64; 5]| HcRouteCounts {
            gate_fused,
            gate_split,
            gate_candle: 0,
            down: wide(down),
            up: wide(up),
        };
        assert_eq!(c(162, 0, [0; 5], [0; 5]).gate_label(), "fused");
        assert_eq!(
            c(0, 162, [162, 0, 0, 0, 0], [162, 0, 0, 0, 0]).gate_label(),
            "classic"
        );
        assert_eq!(c(80, 82, [0; 5], [0; 5]).gate_label(), "mixed 40/81");
        let q = [5, 0, 0, 0, 0];
        let g = [0, 5, 0, 0, 0];
        assert_eq!(c(0, 5, q, q).gemm_label(), Some("classic"));
        assert_eq!(c(0, 5, g, g).gemm_label(), Some("fused"));
        assert_eq!(c(0, 5, g, q).gemm_label(), Some("down-only"));
        assert_eq!(c(0, 5, q, g).gemm_label(), Some("up-only"));
        // Qwen4-35B-A3B's default prefill: Q8_0 gates on the gemm, BF16 gates
        // on the split-activation gemm, and on QMatMul under its kill switch.
        assert_eq!(
            c(0, 81, [0, 40, 0, 0, 41], [0, 40, 0, 0, 41]).gemm_label(),
            Some("mixed")
        );
        assert_eq!(
            c(0, 81, [41, 40, 0, 0, 0], [41, 40, 0, 0, 0]).gemm_label(),
            Some("mixed")
        );
        assert_eq!(
            c(0, 5, [0, 0, 0, 5, 0], [0, 0, 0, 5, 0]).gemm_label(),
            Some("mixed")
        );
        // An up projection folded into the mix: on a Q8_0 plane it is the
        // dense gemm's arithmetic and reads as that gemm, alone or beside
        // unfolded ones; Qwen4-35B-A3B's default, with the BF16 gates folded
        // on the split gemm's, stays mixed.
        let folded = |down: [u64; 5], q8: u64, bf16: u64, up: [u64; 5]| {
            let mut counts = c(0, 5, down, up);
            counts.up[HcMatmul::GemmMix as usize] = q8;
            counts.up[HcMatmul::Bf16SplitMix as usize] = bf16;
            counts.gemm_label()
        };
        assert_eq!(folded(g, 5, 0, [0; 5]), Some("fused"));
        assert_eq!(folded(g, 3, 0, [0, 2, 0, 0, 0]), Some("fused"));
        assert_eq!(folded(q, 5, 0, [0; 5]), Some("up-only"));
        assert_eq!(folded(g, 3, 0, [2, 0, 0, 0, 0]), Some("mixed"));
        assert_eq!(folded([0, 40, 0, 0, 41], 40, 41, [0; 5]), Some("mixed"));
    }

    /// Every hyper-connection gate of both shipped qwen4exp files, through the
    /// real loader: each one decodes on the fused gate, Qwen4-35B-A3B's BF16
    /// planes hold exactly the weights `QMatMul` dequantizes (the down plane
    /// is the first rows of the merged `hc_ffn_down_inject` tensor, read as a
    /// view into the mapped file), and a real BF16 gate read on the bf16
    /// kernels agrees with the oracle over the file's own weights.
    #[test]
    fn every_gate_of_the_shipped_files_decodes_fused() {
        use crate::hub::Model;
        for model in [Model::Qwen4_35BA3B, Model::Qwen38FlashNext] {
            let Some(path) = crate::test_support::checkpoint_or_skip(model) else {
                continue;
            };
            let dev = dev();
            let gguf = crate::gguf::open(&path, &dev).unwrap();
            let cfg = XwenConfig::from_gguf(&gguf.content).unwrap();
            let w = Weights::from_gguf(gguf.clone());
            let q4 = cfg.qwen4exp.as_ref().unwrap();
            let (hc_count, hidden, low_rank) = (q4.hc_count, cfg.hidden, q4.hc_low_rank);
            let width = hc_count * hidden;

            let mut gates: Vec<(String, HcRead)> = Vec::new();
            for il in 0..cfg.n_layer {
                let lw = w.pp(format!("blk.{il}"));
                for prefix in ["hc_attn", "hc_ffn"] {
                    gates.push((
                        format!("blk.{il}.{prefix}"),
                        HcRead::load(&lw, prefix, &cfg, true).unwrap(),
                    ));
                }
            }
            gates.push((
                "output_hc".to_string(),
                HcRead::load(&w, "output_hc", &cfg, false).unwrap(),
            ));
            assert_eq!(gates.len(), 2 * cfg.n_layer + 1);

            if crate::ops::hc_gate_fused_enabled() {
                for (name, gate) in &gates {
                    assert!(
                        gate.decodes_fused(),
                        "{name} of {model:?} does not take the fused decode gate"
                    );
                }
            }
            let planes: usize = gates.iter().map(|(_, g)| g.bf16_planes()).sum();
            if model == Model::Qwen38FlashNext {
                assert_eq!(planes, 0, "Flash-Next stores every hc projection Q8_0");
                continue;
            }
            if crate::ops::hc_bf16_classic() {
                assert_eq!(planes, 0);
                continue;
            }
            // hc_ffn of every layer and the tail mixer, two projections each.
            assert_eq!(planes, 2 * (cfg.n_layer + 1));
            // Every one of them is inside the split-activation gemm's bound,
            // with room: the file's own weights cap what the gemm can be
            // handed two orders of magnitude below f16's largest value.
            let split: usize = gates.iter().map(|(_, g)| g.split_planes()).sum();
            if !crate::ops::hc_bf16_split_classic() {
                assert_eq!(
                    split, planes,
                    "a BF16 projection of {model:?} is outside the bounds"
                );
            }
            let mut worst_floor = 0f64;
            for (_, gate) in &gates {
                for plane in [&gate.down_bf16, &gate.up_bf16].into_iter().flatten() {
                    worst_floor = worst_floor.max(HcRead::weight_floor_loss(plane).unwrap());
                }
            }
            println!("{model:?}: worst weight floor loss {worst_floor:.3e}");
            assert!(worst_floor <= 2e-8);
            let (mut worst_down, mut worst_up) = (0f64, 0f64);
            for (_, gate) in gates.iter().filter(|(_, g)| g.bf16_planes() > 0) {
                let (d, u) = gate.activation_bounds().unwrap();
                worst_down = worst_down.max(d);
                worst_up = worst_up.max(u.unwrap());
            }
            println!("{model:?}: activation bounds, down {worst_down:.1}, up {worst_up:.1}");
            assert!(worst_down <= 1000.0 && worst_up <= 6000.0);

            let mut offset_views = 0;
            for il in [0usize, cfg.n_layer - 1] {
                let lw = w.pp(format!("blk.{il}"));
                let gate = &gates[2 * il + 1].1;
                for (plane, name) in [
                    (gate.down_bf16.as_ref().unwrap(), "hc_ffn_down"),
                    (gate.up_bf16.as_ref().unwrap(), "hc_ffn_up"),
                ] {
                    let start = {
                        let (_guard, layout) = plane.storage_and_layout();
                        layout.start_offset()
                    };
                    offset_views += usize::from(start != 0);
                    assert_eq!(
                        bits(&plane.to_dtype(DType::F32).unwrap()),
                        bits(&lw.dense_f32(name).unwrap()),
                        "blk.{il}.{name}: the BF16 plane is not the weight QMatMul holds"
                    );
                }
                let vec = |name: &str| flat(&lw.dense_f32(name).unwrap());
                let reference = GatedResidualRef {
                    hc_count,
                    hidden,
                    low_rank,
                    norm_w: vec("hc_ffn_norm"),
                    down_w: vec("hc_ffn_down"),
                    up_w: vec("hc_ffn_up"),
                    inject_w: vec("hc_ffn_inject"),
                };
                let stream_v: Vec<f32> = seeded(width, 5151 + il as u64)
                    .iter()
                    .map(|v| 4.0 * v)
                    .collect();
                let stream = tensor2(&stream_v, 1, width, &dev);
                let (mixed, inject) = gate.read(&stream).unwrap();
                let (want_mixed, want_inject) = reference.read_batch(&stream_v, cfg.rms_eps as f32);
                let e = rel_l2(&flat(&mixed), &want_mixed);
                assert!(e <= 1e-5, "blk.{il}.hc_ffn mixed vs ref_hc rel_l2 {e}");
                let e = rel_l2(&flat(&inject.unwrap()), &want_inject);
                assert!(e <= 1e-5, "blk.{il}.hc_ffn inject vs ref_hc rel_l2 {e}");
            }
            if !crate::gguf::load_classic() {
                assert!(
                    offset_views > 0,
                    "on a mapped load a BF16 plane is a view at an offset into its pages"
                );
            }
        }
    }

    /// The carrier is seeded by TILING the embedding — `[x, x, x, x]` — not by
    /// interleaving it. Distinct per-column values make the two orders
    /// distinguishable.
    #[test]
    fn seed_stream_tiles_rather_than_interleaves() {
        let dev = dev();
        let (n, hidden, hc_count) = (2usize, 3usize, 4usize);
        let embed_v: Vec<f32> = (0..n * hidden).map(|i| i as f32 + 1.0).collect();
        let embed = tensor2(&embed_v, n, hidden, &dev);

        let mut want = Vec::with_capacity(n * hc_count * hidden);
        for t in 0..n {
            for _ in 0..hc_count {
                want.extend_from_slice(&embed_v[t * hidden..(t + 1) * hidden]);
            }
        }
        let got = seed_stream(&embed, hc_count).unwrap();
        assert_eq!(got.dims(), &[n, hc_count * hidden]);
        assert_eq!(flat(&got), want);

        // What interleaving would have produced, so the assertion above is
        // pinning a real distinction and not a shape coincidence.
        let mut interleaved = Vec::with_capacity(n * hc_count * hidden);
        for t in 0..n {
            for j in 0..hidden {
                for _ in 0..hc_count {
                    interleaved.push(embed_v[t * hidden + j]);
                }
            }
        }
        assert_ne!(want, interleaved);
    }
}
