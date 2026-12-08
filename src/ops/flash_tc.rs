//! Host side of the causal and masked cooperative-tensor flash attention
//! kernel at head_dim 256 (flash_tc.metal): the language models'
//! full-attention prefill with both products, Q K^T and P V, on the Metal-4
//! tensor ops. It replaces candle's steel attention on that path, which runs
//! the same sums as simdgroup-matrix products.
//!
//! Numerics. Both kernels read Q as half and K and V as the cache's f16 and
//! both accumulate scores, softmax and output in f32. They differ in two
//! places: steel stores its output as half and this kernel as f32, and this
//! kernel rounds the softmax weights to half before the P V product (the
//! tensor core reads them at reduced precision either way) and sums the
//! denominator from the rounded weights. So the two arms are different code
//! with different rounding, and each is graded against a host reference at a
//! bound rather than against the other bitwise. Measured 2026-12-08 on
//! 2d8529a with this kernel, on inputs captured from a Qwen4-35B-A3B prefill
//! at 3851 tokens, every 16th query row: relative L2 7e-5 to 9e-5 against
//! that reference for this kernel and 2.6e-4 to 3.0e-4 for steel. The capture
//! hook is not in the tree; a test here holds the ordering on a synthetic
//! long-key shape.

use anyhow::Result;
use candle_core::Tensor;

use crate::ops::dispatch::{self, FlashTcVisibility};

pub use dispatch::FlashTcBlock;

/// The head width the kernel is compiled for.
pub const HEAD_DIM: usize = dispatch::FLASH_TC_BD;

/// The key-block width the shipped path dispatches.
pub const FLASH_TC_DEFAULT: FlashTcBlock = FlashTcBlock::K32;

/// Causal flash attention of a prefill chunk over the cache: `q` is
/// `[n_head, seq, 256]` f32 contiguous, `k`/`v` are `[n_kv, K, 256]` f16 cache
/// views (head-strided allowed) whose last `seq` rows are the chunk's own, and
/// query row `i` sees the first `K - seq + 1 + i` keys. With `mask`, a
/// `[seq, K]` f32 or f16 visibility plane, a row sees a key only when both
/// rules allow it: an entry with its sign bit set hides the key (-0.0
/// included) and nothing is added to a score. A row that sees no key is
/// zero. `[n_head, seq, 256]` f32.
pub fn flash_attn_causal_tensor(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    mask: Option<&Tensor>,
    scale: f32,
) -> Result<Tensor> {
    flash_attn_causal_tensor_with(q, k, v, mask, scale, FLASH_TC_DEFAULT)
}

/// [`flash_attn_causal_tensor`] on an explicit key-block width.
pub fn flash_attn_causal_tensor_with(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    mask: Option<&Tensor>,
    scale: f32,
    block: FlashTcBlock,
) -> Result<Tensor> {
    let seq = q.dim(1)?;
    let k_len = k.dim(1)?;
    anyhow::ensure!(
        k_len >= seq,
        "flash_attn_causal_tensor: {k_len} keys cannot hold a chunk of {seq} queries"
    );
    let vis = FlashTcVisibility {
        k_vis0: k_len - seq + 1,
        mask,
    };
    dispatch::run_flash_attn_tc(q, k, v, vis, None, scale, block)
}

/// Masked flash attention in tiles: query rows `[b * t, (b + 1) * t)` of `q`
/// (`[n_head, seq, 256]` f32) attend over batch `b` of `k`/`v`
/// (`[n_tiles, n_kv, S, 256]` f16 contiguous) under batch `b` of `mask`
/// (`[n_tiles, t, S]`, f32 or f16, an entry with its sign bit set hides the
/// key and nothing is added). There is no
/// causal rule here: the mask is the whole visibility. `t` is a multiple of
/// 16. `[n_head, seq, 256]` f32.
pub fn flash_attn_tiles_tensor(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    mask: &Tensor,
    t: usize,
    scale: f32,
) -> Result<Tensor> {
    let k_len = k.dim(2)?;
    let vis = FlashTcVisibility {
        k_vis0: k_len,
        mask: Some(mask),
    };
    dispatch::run_flash_attn_tc(q, k, v, vis, Some(t), scale, FLASH_TC_DEFAULT)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::metal_device;
    use candle_core::{DType, Device, Tensor};

    const HD: usize = 256;

    /// Deterministic pseudo-random f32s in [lo, hi] (xorshift, no deps).
    fn rand(seed: u64, n: usize, lo: f32, hi: f32) -> Vec<f32> {
        let mut s = seed.wrapping_mul(0x9E3779B97F4A7C15).wrapping_add(1);
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                let u = (s >> 11) as f64 / (1u64 << 53) as f64;
                lo + (hi - lo) * u as f32
            })
            .collect()
    }

    fn rand_t(seed: u64, dims: (usize, usize, usize), dev: &Device) -> Tensor {
        Tensor::from_vec(rand(seed, dims.0 * dims.1 * dims.2, -2.0, 2.0), dims, dev).unwrap()
    }

    fn rand_kv(seed: u64, dims: (usize, usize, usize), dev: &Device) -> Tensor {
        rand_t(seed, dims, dev).to_dtype(DType::F16).unwrap()
    }

    /// The additive `[seq, k_len]` mask of a causal chunk whose queries are
    /// the last `seq` keys, as host values.
    fn causal_host(seq: usize, k_len: usize) -> Vec<f32> {
        let first = k_len - seq;
        let mut m = vec![0f32; seq * k_len];
        for i in 0..seq {
            for j in first + i + 1..k_len {
                m[i * k_len + j] = f32::NEG_INFINITY;
            }
        }
        m
    }

    /// A selection mask of the QSA shape on top of causality: keys come in
    /// blocks of 4, each row keeps a pseudo-random subset of the blocks plus
    /// its own position, and a share of the rows drops everything in the
    /// first `skip` keys so their leading key blocks hold nothing they see.
    fn selection_host(seq: usize, k_len: usize, seed: u64, skip: usize) -> Vec<f32> {
        let mut m = causal_host(seq, k_len);
        let first = k_len - seq;
        let r = rand(seed, seq * k_len.div_ceil(4), 0.0, 1.0);
        let nb = k_len.div_ceil(4);
        for i in 0..seq {
            let me = first + i;
            for b in 0..nb {
                let keep = r[i * nb + b] < 0.3 && !(i % 3 == 0 && b * 4 < skip);
                if !keep {
                    for j in b * 4..(b * 4 + 4).min(k_len) {
                        if j != me {
                            m[i * k_len + j] = f32::NEG_INFINITY;
                        }
                    }
                }
            }
        }
        m
    }

    /// `softmax(q k^T scale) v` over the keys the mask shows, on the host,
    /// accumulated in f64 over the f32 query and the f16 key and value
    /// entries. The mask follows the kernel's contract: a set sign bit hides
    /// a key, nothing is added, and a row that sees no key is zero. Query
    /// head h reads kv head h / factor, as in the kernel. `mask` is
    /// `[seq, k_len]`.
    fn reference(q: &Tensor, k16: &Tensor, v16: &Tensor, mask: &[f32], scale: f32) -> Vec<f32> {
        let (n_head, seq, hd) = q.dims3().unwrap();
        let (n_kv, k_len, _) = k16.dims3().unwrap();
        let factor = n_head / n_kv;
        let qv: Vec<f32> = q.flatten_all().unwrap().to_vec1().unwrap();
        let host = |t: &Tensor| -> Vec<f32> {
            t.contiguous()
                .unwrap()
                .to_dtype(DType::F32)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1()
                .unwrap()
        };
        let kv = host(k16);
        let vv = host(v16);
        let mut out = vec![0f32; n_head * seq * hd];
        let mut w = vec![0f64; k_len];
        for h in 0..n_head {
            let hk = h / factor;
            for i in 0..seq {
                let qrow = &qv[(h * seq + i) * hd..(h * seq + i + 1) * hd];
                let mut best = f64::NEG_INFINITY;
                for j in 0..k_len {
                    if mask[i * k_len + j].is_sign_negative() {
                        w[j] = f64::NEG_INFINITY;
                        continue;
                    }
                    let krow = &kv[(hk * k_len + j) * hd..(hk * k_len + j + 1) * hd];
                    let s: f64 = qrow
                        .iter()
                        .zip(krow)
                        .map(|(a, b)| *a as f64 * *b as f64)
                        .sum();
                    w[j] = s * scale as f64;
                    best = best.max(w[j]);
                }
                let mut sum = 0f64;
                for x in w.iter_mut() {
                    *x = if x.is_finite() {
                        (*x - best).exp()
                    } else {
                        0.0
                    };
                    sum += *x;
                }
                let orow = &mut out[(h * seq + i) * hd..(h * seq + i + 1) * hd];
                let mut acc = vec![0f64; hd];
                for j in 0..k_len {
                    if w[j] == 0.0 {
                        continue;
                    }
                    let vrow = &vv[(hk * k_len + j) * hd..(hk * k_len + j + 1) * hd];
                    for (a, b) in acc.iter_mut().zip(vrow) {
                        *a += w[j] * *b as f64;
                    }
                }
                for (o, a) in orow.iter_mut().zip(acc) {
                    *o = if sum > 0.0 { (a / sum) as f32 } else { 0.0 };
                }
            }
        }
        out
    }

    fn flat(t: &Tensor) -> Vec<f32> {
        assert_eq!(t.dtype(), DType::F32, "dtype");
        t.flatten_all().unwrap().to_vec1().unwrap()
    }

    /// (relative L2 error, max abs error) of `got` against `want`.
    fn errors(got: &[f32], want: &[f32]) -> (f64, f32) {
        assert_eq!(got.len(), want.len(), "length");
        let mut num = 0f64;
        let mut den = 0f64;
        let mut max_abs = 0f32;
        for (a, b) in got.iter().zip(want.iter()) {
            assert!(a.is_finite(), "non-finite output {a}");
            let d = a - b;
            num += (d as f64) * (d as f64);
            den += (*b as f64) * (*b as f64);
            max_abs = max_abs.max(d.abs());
        }
        ((num / den.max(1e-30)).sqrt(), max_abs)
    }

    fn bitwise(a: &[f32], b: &[f32]) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
    }

    /// The bars of flash_t.rs, whose inputs these share (uniform on [-2, 2],
    /// scale 1/sqrt(head_dim)): relative L2 2e-3 over the output, max abs
    /// 2e-2. The measured values print beside them.
    const REL_L2_BAR: f64 = 2e-3;
    const MAX_ABS_BAR: f32 = 2e-2;

    /// Queries scaled so the logits spread the way a trained head's do
    /// (standard deviation near 2 rather than 0.25), which is what makes a
    /// masking mistake visible: with flat weights a wrongly visible key moves
    /// an output by 1/K.
    fn sharp_q(seed: u64, dims: (usize, usize, usize), dev: &Device) -> Tensor {
        rand_t(seed, dims, dev).affine(2.0, 0.0).unwrap()
    }

    /// The causal kernel matches an f32 host reference across the Qwen4 head
    /// layout (16 query heads over 2 key heads), a chunk deep in a cache, an
    /// unaligned length, the minimal one, and no grouping, at both key-block
    /// widths.
    #[test]
    fn flash_attn_causal_tensor_matches_the_f32_reference() {
        let dev = metal_device().unwrap();
        let scale = 1.0f32 / (HD as f32).sqrt();
        // (label, n_head, n_kv, seq, K).
        type Case = (&'static str, usize, usize, usize, usize);
        let cases: &[Case] = &[
            ("qwen4 heads, chunk from zero", 16, 2, 200, 200),
            ("chunk deep in a cache", 16, 2, 100, 357),
            ("unaligned", 4, 2, 77, 203),
            ("seq=2", 4, 4, 2, 2),
            ("two rows deep in a cache", 16, 2, 2, 131),
            ("one block of queries, many keys", 2, 1, 16, 400),
        ];
        for block in FlashTcBlock::ALL {
            for &(label, n_head, n_kv, seq, k_len) in cases {
                let seed = (n_head * 1000 + seq * 3 + k_len) as u64;
                let q = sharp_q(seed, (n_head, seq, HD), &dev);
                let k16 = rand_kv(seed + 1, (n_kv, k_len, HD), &dev);
                let v16 = rand_kv(seed + 2, (n_kv, k_len, HD), &dev);
                let got =
                    flash_attn_causal_tensor_with(&q, &k16, &v16, None, scale, block).unwrap();
                let want = reference(&q, &k16, &v16, &causal_host(seq, k_len), scale);
                let (rel_l2, max_abs) = errors(&flat(&got), &want);
                println!(
                    "{label} {block:?}: rel_l2 {rel_l2:.3e} (bar {REL_L2_BAR:.0e}), max abs \
                     {max_abs:.3e} (bar {MAX_ABS_BAR:.0e})"
                );
                assert!(
                    rel_l2 <= REL_L2_BAR,
                    "{label} {block:?}: rel_l2 {rel_l2:.3e}"
                );
                assert!(
                    max_abs <= MAX_ABS_BAR,
                    "{label} {block:?}: max abs {max_abs:.3e}"
                );
            }
        }
    }

    /// A row's output does not depend on any key in its future: rewriting the
    /// keys and values of the last 40 positions leaves every earlier row
    /// bitwise unchanged, and changes the rows that see them.
    #[test]
    fn flash_attn_causal_tensor_ignores_future_keys() {
        let dev = metal_device().unwrap();
        let (n_head, n_kv, seq, k_len) = (4usize, 2usize, 150usize, 190usize);
        let scale = 1.0f32 / (HD as f32).sqrt();
        let q = sharp_q(11, (n_head, seq, HD), &dev);
        let k16 = rand_kv(12, (n_kv, k_len, HD), &dev);
        let v16 = rand_kv(13, (n_kv, k_len, HD), &dev);
        let cut = k_len - 40;
        let swap = |t: &Tensor, seed: u64| {
            Tensor::cat(
                &[
                    &t.narrow(1, 0, cut).unwrap(),
                    &rand_kv(seed, (n_kv, 40, HD), &dev),
                ],
                1,
            )
            .unwrap()
        };
        let a = flat(&flash_attn_causal_tensor(&q, &k16, &v16, None, scale).unwrap());
        let b = flat(
            &flash_attn_causal_tensor(&q, &swap(&k16, 14), &swap(&v16, 15), None, scale).unwrap(),
        );
        // Query row i is key k_len - seq + i; rows before the cut see none of
        // the rewritten keys.
        let unaffected = cut - (k_len - seq);
        for h in 0..n_head {
            let at = |r: usize| (h * seq + r) * HD..(h * seq + r + 1) * HD;
            for r in 0..unaffected {
                assert!(
                    bitwise(&a[at(r)], &b[at(r)]),
                    "head {h} row {r} changed with a future key"
                );
            }
            for r in unaffected..seq {
                assert!(
                    !bitwise(&a[at(r)], &b[at(r)]),
                    "head {h} row {r} sees a rewritten key and must change"
                );
            }
        }
    }

    /// Under a selection mask on top of causality the kernel matches the f32
    /// reference, rows whose leading key blocks are wholly hidden included;
    /// the f16 form of the same mask gives the same bits; and the mask is
    /// really applied, the unmasked run differing well past the bar.
    #[test]
    fn flash_attn_causal_tensor_applies_a_selection_mask() {
        let dev = metal_device().unwrap();
        let scale = 1.0f32 / (HD as f32).sqrt();
        for block in FlashTcBlock::ALL {
            for &(n_head, n_kv, seq, k_len, skip) in &[
                (16usize, 2usize, 130usize, 420usize, 200usize),
                (4, 2, 77, 77, 40),
            ] {
                let seed = (seq * 31 + k_len) as u64;
                let q = sharp_q(seed, (n_head, seq, HD), &dev);
                let k16 = rand_kv(seed + 1, (n_kv, k_len, HD), &dev);
                let v16 = rand_kv(seed + 2, (n_kv, k_len, HD), &dev);
                let host = selection_host(seq, k_len, seed + 3, skip);
                let m32 = Tensor::from_vec(host.clone(), (seq, k_len), &dev).unwrap();
                let m16 = m32.to_dtype(DType::F16).unwrap();

                let got = flat(
                    &flash_attn_causal_tensor_with(&q, &k16, &v16, Some(&m32), scale, block)
                        .unwrap(),
                );
                let want = reference(&q, &k16, &v16, &host, scale);
                let (rel_l2, max_abs) = errors(&got, &want);
                println!(
                    "selection {seq}x{k_len} {block:?}: rel_l2 {rel_l2:.3e}, max abs {max_abs:.3e}"
                );
                assert!(rel_l2 <= REL_L2_BAR, "rel_l2 {rel_l2:.3e}");
                assert!(max_abs <= MAX_ABS_BAR, "max abs {max_abs:.3e}");

                let half = flat(
                    &flash_attn_causal_tensor_with(&q, &k16, &v16, Some(&m16), scale, block)
                        .unwrap(),
                );
                assert!(
                    bitwise(&got, &half),
                    "the f16 mask must give the f32 mask's bits"
                );

                let dense = flat(
                    &flash_attn_causal_tensor_with(&q, &k16, &v16, None, scale, block).unwrap(),
                );
                let (rel_dense, _) = errors(&dense, &want);
                assert!(
                    rel_dense > 50.0 * REL_L2_BAR,
                    "the unmasked run must be far from the masked reference, got {rel_dense:.3e}"
                );
            }
        }
    }

    /// A mask that says exactly what causality says changes nothing, bit for
    /// bit: the mask path skips and hides the same elements the causal
    /// arithmetic does.
    #[test]
    fn flash_attn_causal_tensor_causal_mask_is_a_no_op() {
        let dev = metal_device().unwrap();
        let (n_head, n_kv, seq, k_len) = (4usize, 2usize, 139usize, 300usize);
        let scale = 1.0f32 / (HD as f32).sqrt();
        let q = sharp_q(21, (n_head, seq, HD), &dev);
        let k16 = rand_kv(22, (n_kv, k_len, HD), &dev);
        let v16 = rand_kv(23, (n_kv, k_len, HD), &dev);
        let m = Tensor::from_vec(causal_host(seq, k_len), (seq, k_len), &dev).unwrap();
        let plain = flat(&flash_attn_causal_tensor(&q, &k16, &v16, None, scale).unwrap());
        let masked = flat(&flash_attn_causal_tensor(&q, &k16, &v16, Some(&m), scale).unwrap());
        assert!(bitwise(&plain, &masked));
    }

    /// The tensor kernel and candle's steel attention are different code:
    /// on the same causal inputs they agree inside the bars and are not
    /// bitwise equal.
    #[test]
    fn flash_attn_causal_tensor_differs_from_steel_within_the_bar() {
        let dev = metal_device().unwrap();
        let (n_head, n_kv, seq, k_len) = (16usize, 2usize, 96usize, 160usize);
        let scale = 1.0f32 / (HD as f32).sqrt();
        let q = sharp_q(31, (n_head, seq, HD), &dev);
        let k16 = rand_kv(32, (n_kv, k_len, HD), &dev);
        let v16 = rand_kv(33, (n_kv, k_len, HD), &dev);
        let host = causal_host(seq, k_len);
        let mask = Tensor::from_vec(host.clone(), (seq, k_len), &dev)
            .unwrap()
            .to_dtype(DType::F16)
            .unwrap()
            .reshape((1, 1, seq, k_len))
            .unwrap()
            .broadcast_as((1, n_head, seq, k_len))
            .unwrap()
            .contiguous()
            .unwrap();
        let steel = candle_nn::ops::sdpa(
            &q.to_dtype(DType::F16).unwrap().unsqueeze(0).unwrap(),
            &k16.unsqueeze(0).unwrap(),
            &v16.unsqueeze(0).unwrap(),
            Some(&mask),
            false,
            scale,
            1.0,
        )
        .unwrap()
        .squeeze(0)
        .unwrap()
        .to_dtype(DType::F32)
        .unwrap();
        let tensor = flat(&flash_attn_causal_tensor(&q, &k16, &v16, None, scale).unwrap());
        let steel = flat(&steel);
        let want = reference(&q, &k16, &v16, &host, scale);
        let (rel_t, _) = errors(&tensor, &want);
        let (rel_s, _) = errors(&steel, &want);
        println!("against f32: tensor rel_l2 {rel_t:.3e}, steel rel_l2 {rel_s:.3e}");
        assert!(rel_t <= REL_L2_BAR && rel_s <= 5.0 * REL_L2_BAR);
        assert!(
            !bitwise(&tensor, &steel),
            "the two arms must be different code"
        );
    }

    /// Head-strided k/v views (a nonzero start offset and a head-axis gap,
    /// different for k and for v) match the packed copy bitwise.
    #[test]
    fn flash_attn_causal_tensor_head_strided_views() {
        let dev = metal_device().unwrap();
        let (n_head, n_kv, seq) = (8usize, 2usize, 70usize);
        let (max_slots, off) = (130usize, 5usize);
        let scale = 1.0f32 / (HD as f32).sqrt();
        let q = sharp_q(90, (n_head, seq, HD), &dev);
        let k_big = rand_kv(91, (n_kv, max_slots, HD), &dev);
        let v_big = rand_kv(92, (n_kv, max_slots + 1, HD), &dev);
        let k_view = k_big.narrow(1, off, 100).unwrap();
        let v_view = v_big.narrow(1, off + 2, 100).unwrap();
        assert!(
            !k_view.is_contiguous(),
            "the view must exercise the strided path"
        );
        let strided = flat(&flash_attn_causal_tensor(&q, &k_view, &v_view, None, scale).unwrap());
        let packed = flat(
            &flash_attn_causal_tensor(
                &q,
                &k_view.contiguous().unwrap(),
                &v_view.contiguous().unwrap(),
                None,
                scale,
            )
            .unwrap(),
        );
        assert!(bitwise(&strided, &packed));
    }

    /// The tiled form attends each tile's rows over that tile's own k, v and
    /// mask: every tile, a partial last one included, is inside the bars
    /// against the host reference run on that tile alone, at both a tile of
    /// 32 (two tiles per threadgroup) and of 96 (a tile straddling
    /// threadgroups). Every row of the first tile hides its first 40 keys, so
    /// the leading key block is skipped for a whole row group.
    #[test]
    fn flash_attn_tiles_tensor_matches_per_tile_runs() {
        for t in [32usize, 96] {
            tiles_case(t);
        }
    }

    fn tiles_case(t: usize) {
        let dev = metal_device().unwrap();
        let (n_head, n_kv, seq, s) = (16usize, 2usize, 250usize, 128usize);
        let n_tiles = seq.div_ceil(t);
        let scale = 1.0f32 / (HD as f32).sqrt();
        let q = sharp_q(41, (n_head, seq, HD), &dev);
        let k = Tensor::from_vec(
            rand(42, n_tiles * n_kv * s * HD, -2.0, 2.0),
            (n_tiles, n_kv, s, HD),
            &dev,
        )
        .unwrap()
        .to_dtype(DType::F16)
        .unwrap();
        let v = Tensor::from_vec(
            rand(43, n_tiles * n_kv * s * HD, -2.0, 2.0),
            (n_tiles, n_kv, s, HD),
            &dev,
        )
        .unwrap()
        .to_dtype(DType::F16)
        .unwrap();
        // Every row keeps a third of the columns and always column
        // `40 + row % 80`; the first tile's rows hide columns 0..40.
        let r = rand(44, n_tiles * t * s, 0.0, 1.0);
        let mut mh = vec![0f32; n_tiles * t * s];
        for b in 0..n_tiles {
            for i in 0..t {
                for j in 0..s {
                    let at = (b * t + i) * s + j;
                    let lead = b == 0 && j < 40;
                    if lead || (r[at] > 0.33 && j != 40 + i % 80) {
                        mh[at] = f32::NEG_INFINITY;
                    }
                }
            }
        }
        let mask = Tensor::from_vec(mh.clone(), (n_tiles, t, s), &dev)
            .unwrap()
            .to_dtype(DType::F16)
            .unwrap();
        let got = flat(&flash_attn_tiles_tensor(&q, &k, &v, &mask, t, scale).unwrap());

        for b in 0..n_tiles {
            let rows = t.min(seq - b * t);
            let qb = q.narrow(1, b * t, rows).unwrap().contiguous().unwrap();
            let kb = k
                .narrow(0, b, 1)
                .unwrap()
                .squeeze(0)
                .unwrap()
                .contiguous()
                .unwrap();
            let vb = v
                .narrow(0, b, 1)
                .unwrap()
                .squeeze(0)
                .unwrap()
                .contiguous()
                .unwrap();
            let host: Vec<f32> = mh[b * t * s..(b * t + rows) * s].to_vec();
            let want = reference(&qb, &kb, &vb, &host, scale);
            for h in 0..n_head {
                let g = &got[(h * seq + b * t) * HD..(h * seq + b * t + rows) * HD];
                let w = &want[h * rows * HD..(h + 1) * rows * HD];
                let (rel_l2, max_abs) = errors(g, w);
                assert!(
                    rel_l2 <= REL_L2_BAR && max_abs <= MAX_ABS_BAR,
                    "tile of {t}, tile {b} head {h}: rel_l2 {rel_l2:.3e}, max abs {max_abs:.3e}"
                );
            }
        }
    }

    /// Rejection paths fail cleanly: an f32 k, a head width that is not 256,
    /// a query head count the kv heads do not divide, a chunk longer than its
    /// keys, a mask of the wrong shape, a tile size that is not a multiple of
    /// a simdgroup's 16 rows, and a scale past the kernel's bound.
    #[test]
    fn flash_attn_causal_tensor_rejects_bad_inputs() {
        let dev = metal_device().unwrap();
        let q = rand_t(50, (4, 6, HD), &dev);
        let k = rand_kv(51, (2, 9, HD), &dev);
        let v = rand_kv(52, (2, 9, HD), &dev);
        let scale = 0.1f32;
        flash_attn_causal_tensor(&q, &k, &v, None, scale).unwrap();
        let k32 = k.to_dtype(DType::F32).unwrap();
        assert!(flash_attn_causal_tensor(&q, &k32, &v, None, scale).is_err());
        let q128 = rand_t(53, (4, 6, 128), &dev);
        assert!(flash_attn_causal_tensor(&q128, &k, &v, None, scale).is_err());
        let k3 = rand_kv(55, (3, 9, HD), &dev);
        assert!(flash_attn_causal_tensor(&q, &k3, &k3, None, scale).is_err());
        let short = rand_kv(56, (2, 4, HD), &dev);
        assert!(flash_attn_causal_tensor(&q, &short, &short, None, scale).is_err());
        let bad_mask = Tensor::zeros((6, 8), DType::F32, &dev).unwrap();
        assert!(flash_attn_causal_tensor(&q, &k, &v, Some(&bad_mask), scale).is_err());
        let k4 = Tensor::zeros((1, 2, 9, HD), DType::F16, &dev).unwrap();
        let m3 = Tensor::zeros((1, 24, 9), DType::F16, &dev).unwrap();
        assert!(flash_attn_tiles_tensor(&q, &k4, &k4, &m3, 24, scale).is_err());
        assert!(flash_attn_causal_tensor(&q, &k, &v, None, 1.0e30).is_err());
        assert!(flash_attn_causal_tensor(&q, &k, &v, None, f32::MAX).is_err());
    }

    /// Prices the kernel against candle's steel attention at the two
    /// shapes a 3851-token Qwen4 prefill runs: a 2048-token chunk from zero
    /// (plain causal) and an 1803-token chunk over 3851 keys under a
    /// selection mask of the indexer's density. Prints ms per call; asserts
    /// nothing about speed.
    #[test]
    #[ignore = "GPU microbenchmark; run alone"]
    fn flash_attn_causal_tensor_microbench() {
        let dev = metal_device().unwrap();
        let (n_head, n_kv) = (16usize, 2usize);
        let scale = 1.0f32 / (HD as f32).sqrt();
        let time = |f: &dyn Fn() -> Tensor| -> f64 {
            for _ in 0..2 {
                let _ = f();
            }
            dev.synchronize().unwrap();
            let iters = 8;
            let start = std::time::Instant::now();
            for _ in 0..iters {
                let _ = f();
            }
            dev.synchronize().unwrap();
            start.elapsed().as_secs_f64() * 1e3 / iters as f64
        };
        for &(label, seq, k_len, select) in &[
            ("causal 2048 over 2048", 2048usize, 2048usize, false),
            ("selection 1803 over 3851", 1803, 3851, true),
            ("causal 1803 over 3851", 1803, 3851, false),
        ] {
            let q = sharp_q(1, (n_head, seq, HD), &dev);
            let k16 = rand_kv(2, (n_kv, k_len, HD), &dev);
            let v16 = rand_kv(3, (n_kv, k_len, HD), &dev);
            // The indexer keeps 512 blocks of 4 per query plus the recent
            // tail; neighbouring queries keep nearly the same blocks.
            let host = if select {
                let mut m = causal_host(seq, k_len);
                let first = k_len - seq;
                let r = rand(9, k_len.div_ceil(4) * 8, 0.0, 1.0);
                let nb = k_len.div_ceil(4);
                for i in 0..seq {
                    let me = first + i;
                    let epoch = i / 256;
                    for b in 0..nb {
                        let recent = b * 4 + 64 > me;
                        let keep = recent || r[epoch * nb + b] < 0.45;
                        if !keep {
                            for j in b * 4..(b * 4 + 4).min(k_len) {
                                m[i * k_len + j] = f32::NEG_INFINITY;
                            }
                        }
                    }
                }
                m
            } else {
                causal_host(seq, k_len)
            };
            let m32 = Tensor::from_vec(host, (seq, k_len), &dev).unwrap();
            let m_sdpa = m32
                .to_dtype(DType::F16)
                .unwrap()
                .reshape((1, 1, seq, k_len))
                .unwrap()
                .broadcast_as((1, n_head, seq, k_len))
                .unwrap()
                .contiguous()
                .unwrap();
            let q16 = q.to_dtype(DType::F16).unwrap().unsqueeze(0).unwrap();
            let (k4, v4) = (k16.unsqueeze(0).unwrap(), v16.unsqueeze(0).unwrap());
            let steel = time(&|| {
                candle_nn::ops::sdpa(&q16, &k4, &v4, Some(&m_sdpa), false, scale, 1.0).unwrap()
            });
            let mask = if select { Some(&m32) } else { None };
            print!("{label}: steel {steel:.2} ms");
            for block in FlashTcBlock::ALL {
                let ms = time(&|| {
                    flash_attn_causal_tensor_with(&q, &k16, &v16, mask, scale, block).unwrap()
                });
                print!(", tensor {block:?} {ms:.2} ms");
            }
            println!();
        }
    }

    /// The accuracy claim: over a long key range with a peaked softmax (the
    /// shape of a real prefill chunk, a few thousand keys and a long tail of
    /// small weights), the kernel is at least as close to the host reference
    /// as candle's steel attention, at every sharpness.
    #[test]
    fn flash_attn_causal_tensor_is_at_least_as_close_as_steel() {
        let dev = metal_device().unwrap();
        let (n_head, n_kv, seq, k_len) = (16usize, 2usize, 48usize, 3851usize);
        let scale = 1.0f32 / (HD as f32).sqrt();
        let host = causal_host(seq, k_len);
        let mask = Tensor::from_vec(host.clone(), (seq, k_len), &dev)
            .unwrap()
            .to_dtype(DType::F16)
            .unwrap()
            .reshape((1, 1, seq, k_len))
            .unwrap()
            .broadcast_as((1, n_head, seq, k_len))
            .unwrap()
            .contiguous()
            .unwrap();
        for &gain in &[1.0f64, 4.0, 16.0] {
            let q = rand_t(61, (n_head, seq, HD), &dev)
                .affine(gain, 0.0)
                .unwrap();
            let k16 = rand_kv(62, (n_kv, k_len, HD), &dev);
            let v16 = rand_kv(63, (n_kv, k_len, HD), &dev);
            let want = reference(&q, &k16, &v16, &host, scale);
            let steel = candle_nn::ops::sdpa(
                &q.to_dtype(DType::F16).unwrap().unsqueeze(0).unwrap(),
                &k16.unsqueeze(0).unwrap(),
                &v16.unsqueeze(0).unwrap(),
                Some(&mask),
                false,
                scale,
                1.0,
            )
            .unwrap()
            .squeeze(0)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap();
            let (rel_s, _) = errors(&flat(&steel), &want);
            let got = flash_attn_causal_tensor(&q, &k16, &v16, None, scale).unwrap();
            let (rel_t, _) = errors(&flat(&got), &want);
            println!("gain {gain}: tensor rel_l2 {rel_t:.3e}, steel rel_l2 {rel_s:.3e}");
            assert!(
                rel_t <= rel_s,
                "gain {gain}: tensor rel_l2 {rel_t:.3e} is past steel's {rel_s:.3e}"
            );
        }
    }

    /// A row whose mask hides every key gets a zero output, and the rows
    /// beside it, in the same row group, are unaffected.
    #[test]
    fn flash_attn_causal_tensor_zeroes_a_row_that_sees_no_key() {
        let dev = metal_device().unwrap();
        let (n_head, n_kv, seq, k_len) = (4usize, 2usize, 40usize, 100usize);
        let scale = 1.0f32 / (HD as f32).sqrt();
        let q = sharp_q(71, (n_head, seq, HD), &dev);
        let k16 = rand_kv(72, (n_kv, k_len, HD), &dev);
        let v16 = rand_kv(73, (n_kv, k_len, HD), &dev);
        let mut host = causal_host(seq, k_len);
        for row in [0usize, 17, 39] {
            host[row * k_len..(row + 1) * k_len].fill(f32::NEG_INFINITY);
        }
        let m = Tensor::from_vec(host.clone(), (seq, k_len), &dev).unwrap();
        let got = flat(&flash_attn_causal_tensor(&q, &k16, &v16, Some(&m), scale).unwrap());
        let plain = flat(&flash_attn_causal_tensor(&q, &k16, &v16, None, scale).unwrap());
        for h in 0..n_head {
            for i in 0..seq {
                let at = (h * seq + i) * HD;
                let (g, p) = (&got[at..at + HD], &plain[at..at + HD]);
                if [0usize, 17, 39].contains(&i) {
                    assert!(g.iter().all(|x| *x == 0.0), "head {h} row {i} is not zero");
                } else {
                    assert!(bitwise(g, p), "head {h} row {i} moved beside an empty row");
                }
            }
        }

        // The zero is written, not computed as 0 times V: with a NaN value
        // row at key 3, which every row hides, the empty rows are still
        // exactly zero. (The other rows read that value under a zero weight
        // and are NaN, which is the documented contract for a hidden key
        // inside a block the group runs, and the control that the NaN was
        // really read.)
        let mut vh: Vec<f32> = v16
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1()
            .unwrap();
        for kv in 0..n_kv {
            vh[(kv * k_len + 3) * HD..(kv * k_len + 4) * HD].fill(f32::NAN);
        }
        let v_nan = Tensor::from_vec(vh, (n_kv, k_len, HD), &dev)
            .unwrap()
            .to_dtype(DType::F16)
            .unwrap();
        for i in 0..seq {
            host[i * k_len + 3] = f32::NEG_INFINITY;
        }
        let m = Tensor::from_vec(host, (seq, k_len), &dev).unwrap();
        let got: Vec<f32> = flash_attn_causal_tensor(&q, &k16, &v_nan, Some(&m), scale)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1()
            .unwrap();
        let mut poisoned = 0usize;
        for h in 0..n_head {
            for i in 0..seq {
                let g = &got[(h * seq + i) * HD..(h * seq + i + 1) * HD];
                if [0usize, 17, 39].contains(&i) {
                    assert!(
                        g.iter().all(|x| *x == 0.0),
                        "head {h} row {i} is not zero over a NaN value"
                    );
                } else if g.iter().any(|x| x.is_nan()) {
                    poisoned += 1;
                }
            }
        }
        assert!(poisoned > 0, "the NaN value row was never read");
    }

    /// The mask contract is the sign bit: -0.0 hides a key as negative
    /// infinity does, and +0.0 shows it.
    #[test]
    fn flash_attn_causal_tensor_mask_reads_the_sign_bit() {
        let dev = metal_device().unwrap();
        let (n_head, n_kv, seq, k_len) = (4usize, 2usize, 20usize, 70usize);
        let scale = 1.0f32 / (HD as f32).sqrt();
        let q = sharp_q(81, (n_head, seq, HD), &dev);
        let k16 = rand_kv(82, (n_kv, k_len, HD), &dev);
        let v16 = rand_kv(83, (n_kv, k_len, HD), &dev);
        let hidden = |fill: f32| -> Vec<f32> {
            let mut m = vec![0f32; seq * k_len];
            for i in 0..seq {
                for j in (0..k_len).step_by(3) {
                    m[i * k_len + j] = fill;
                }
            }
            m
        };
        let run = |m: Vec<f32>| {
            let m = Tensor::from_vec(m, (seq, k_len), &dev).unwrap();
            flat(&flash_attn_causal_tensor(&q, &k16, &v16, Some(&m), scale).unwrap())
        };
        let inf = run(hidden(f32::NEG_INFINITY));
        let neg_zero = run(hidden(-0.0));
        let pos_zero = run(hidden(0.0));
        let plain = flat(&flash_attn_causal_tensor(&q, &k16, &v16, None, scale).unwrap());
        assert!(bitwise(&neg_zero, &inf), "-0.0 must hide a key");
        assert!(bitwise(&pos_zero, &plain), "+0.0 must show a key");
        assert!(!bitwise(&inf, &plain), "the hidden keys must matter");
    }

    /// A key block that every row of a 16-row group hides is skipped, and
    /// the rows' outputs are the reference's: all rows hide keys 0..128 and
    /// 192..256, so whole blocks drop out at either block width, with real
    /// keys before and after the second gap. The hidden keys carry NaN in k
    /// and v; the control at the end shows a NaN value row inside a block
    /// that does run reaches the output, so the test can fail. A NaN in k
    /// alone could not show a skipped block: a hidden score is overwritten.
    #[test]
    fn flash_attn_causal_tensor_skips_a_block_no_row_sees() {
        let dev = metal_device().unwrap();
        let (n_head, n_kv, seq, k_len) = (16usize, 2usize, 70usize, 400usize);
        let scale = 1.0f32 / (HD as f32).sqrt();
        let q = sharp_q(91, (n_head, seq, HD), &dev);
        let k16 = rand_kv(92, (n_kv, k_len, HD), &dev);
        let v16 = rand_kv(93, (n_kv, k_len, HD), &dev);
        let mut host = causal_host(seq, k_len);
        for i in 0..seq {
            for j in (0..128).chain(192..256) {
                host[i * k_len + j] = f32::NEG_INFINITY;
            }
        }
        let want = reference(&q, &k16, &v16, &host, scale);
        let m = Tensor::from_vec(host, (seq, k_len), &dev).unwrap();
        // The hidden keys carry NaN: a block that ran would poison the row
        // through a zero weight times NaN.
        let poison = |t: &Tensor| -> Tensor {
            let mut h: Vec<f32> = t
                .to_dtype(DType::F32)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1()
                .unwrap();
            for kv in 0..n_kv {
                for j in (0..128).chain(192..256) {
                    h[(kv * k_len + j) * HD..(kv * k_len + j + 1) * HD].fill(f32::NAN);
                }
            }
            Tensor::from_vec(h, (n_kv, k_len, HD), &dev)
                .unwrap()
                .to_dtype(DType::F16)
                .unwrap()
        };
        let (kp, vp) = (poison(&k16), poison(&v16));
        for block in FlashTcBlock::ALL {
            let got =
                flat(&flash_attn_causal_tensor_with(&q, &kp, &vp, Some(&m), scale, block).unwrap());
            let (rel_l2, max_abs) = errors(&got, &want);
            assert!(
                rel_l2 <= REL_L2_BAR && max_abs <= MAX_ABS_BAR,
                "{block:?}: rel_l2 {rel_l2:.3e}, max abs {max_abs:.3e}"
            );
        }
        // Control: the NaN value plane over finite keys, with nothing hidden
        // but the causal future, runs every block and the output is NaN. (A
        // NaN key is no control: what this fast-math kernel makes of a NaN
        // score is not defined.)
        let out: Vec<f32> = flash_attn_causal_tensor(&q, &k16, &vp, None, scale)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1()
            .unwrap();
        assert!(
            out.iter().any(|x| x.is_nan()),
            "a NaN in a block that ran left no trace"
        );
    }

    /// The kernel reads no key row past the length it was given: a view
    /// that ends mid-block over an allocation whose later rows are NaN gives
    /// the bits of the same keys in an allocation that ends there. This
    /// sees a VALUE row read past the length (the control at the end shows a
    /// NaN value row inside the length reaches the output). It cannot see a
    /// KEY row read past it: a score past the length is overwritten as
    /// hidden whatever was read.
    #[test]
    fn flash_attn_causal_tensor_reads_no_key_past_the_length() {
        let dev = metal_device().unwrap();
        let (n_head, n_kv, seq, k_len, cap) = (4usize, 1usize, 45usize, 77usize, 160usize);
        let scale = 1.0f32 / (HD as f32).sqrt();
        let q = sharp_q(101, (n_head, seq, HD), &dev);
        let exact_k = rand(102, n_kv * k_len * HD, -2.0, 2.0);
        let exact_v = rand(103, n_kv * k_len * HD, -2.0, 2.0);
        let wide = |exact: &[f32]| -> Tensor {
            let mut h = vec![f32::NAN; n_kv * cap * HD];
            h[..k_len * HD].copy_from_slice(exact);
            Tensor::from_vec(h, (n_kv, cap, HD), &dev)
                .unwrap()
                .to_dtype(DType::F16)
                .unwrap()
                .narrow(1, 0, k_len)
                .unwrap()
        };
        let tight = |exact: &[f32]| -> Tensor {
            Tensor::from_vec(exact.to_vec(), (n_kv, k_len, HD), &dev)
                .unwrap()
                .to_dtype(DType::F16)
                .unwrap()
        };
        for block in FlashTcBlock::ALL {
            let a = flat(
                &flash_attn_causal_tensor_with(
                    &q,
                    &wide(&exact_k),
                    &wide(&exact_v),
                    None,
                    scale,
                    block,
                )
                .unwrap(),
            );
            let b = flat(
                &flash_attn_causal_tensor_with(
                    &q,
                    &tight(&exact_k),
                    &tight(&exact_v),
                    None,
                    scale,
                    block,
                )
                .unwrap(),
            );
            assert!(
                a.iter().all(|x| x.is_finite()),
                "{block:?}: a key past the length was read"
            );
            assert!(
                bitwise(&a, &b),
                "{block:?}: the view and the exact allocation differ"
            );
        }
        // Control: the view one row longer takes in the row after the last,
        // a finite key with a NaN value, which the last query row sees.
        let longer = |exact: &[f32], fill: f32| -> Tensor {
            let mut h = vec![fill; n_kv * cap * HD];
            h[..k_len * HD].copy_from_slice(exact);
            Tensor::from_vec(h, (n_kv, cap, HD), &dev)
                .unwrap()
                .to_dtype(DType::F16)
                .unwrap()
                .narrow(1, 0, k_len + 1)
                .unwrap()
        };
        let out: Vec<f32> = flash_attn_causal_tensor(
            &q,
            &longer(&exact_k, 0.5),
            &longer(&exact_v, f32::NAN),
            None,
            scale,
        )
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1()
        .unwrap();
        assert!(
            out.iter().any(|x| x.is_nan()),
            "a NaN inside the length left no trace"
        );
    }
}
