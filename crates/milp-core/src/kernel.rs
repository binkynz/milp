//! Deterministic, pure-safe-Rust leaf micro-kernels for dense linear algebra and bitsets.
//!
//! All floating-point kernels use a fixed 4-lane `[f64; 4]` reduction tree with plain IEEE-754
//! `mul` + `add`/`sub` (never FMA and never `relaxed-simd`) so scalar and opt-in `simd`
//! backends produce bit-identical results across `x86_64`, `aarch64`, and `wasm32`.
//!
//! When `feature = "simd"` is enabled, slice loops dispatch through safe `pulp` vector traits
//! (`default-features = false, features = ["std", "x86-v3"]`, explicitly excluding
//! `relaxed-simd`) while preserving the exact 4-lane association order.

/// Deterministic 4-lane dot product `sum(a[i] * b[i])` over `0..min(a.len(), b.len())`.
///
/// Uses a fixed 4-lane accumulator reduced strictly as `(s0 + s1) + (s2 + s3)`.
#[must_use]
pub fn dot_det(a: &[f64], b: &[f64]) -> f64 {
    dot_det_scalar(a, b)
}

/// Scalar reference implementation of [`dot_det`].
#[must_use]
pub fn dot_det_scalar(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    let (Some(a), Some(b)) = (a.get(..n), b.get(..n)) else {
        return 0.0;
    };
    let (mut s0, mut s1, mut s2, mut s3) = (0.0, 0.0, 0.0, 0.0);
    let mut ac = a.chunks_exact(4);
    let mut bc = b.chunks_exact(4);
    for (xa, xb) in ac.by_ref().zip(bc.by_ref()) {
        if let ([a0, a1, a2, a3], [b0, b1, b2, b3]) = (xa, xb) {
            s0 += a0 * b0;
            s1 += a1 * b1;
            s2 += a2 * b2;
            s3 += a3 * b3;
        }
    }
    for (&x, &y) in ac.remainder().iter().zip(bc.remainder()) {
        s0 += x * y;
    }
    (s0 + s1) + (s2 + s3)
}

/// Deterministic 4-lane weighted dot product `sum((lhs[i] * rhs[i]) * diag[i])`.
///
/// Operates over `0..min(lhs.len(), rhs.len(), diag.len())` with a fixed 4-lane reduction tree.
#[must_use]
pub fn dot_weighted_det(lhs: &[f64], rhs: &[f64], diag: &[f64]) -> f64 {
    dot_weighted_det_scalar(lhs, rhs, diag)
}

/// Scalar reference implementation of [`dot_weighted_det`].
#[must_use]
pub fn dot_weighted_det_scalar(lhs: &[f64], rhs: &[f64], diag: &[f64]) -> f64 {
    let n = lhs.len().min(rhs.len()).min(diag.len());
    let (Some(lhs), Some(rhs), Some(diag)) = (lhs.get(..n), rhs.get(..n), diag.get(..n)) else {
        return 0.0;
    };
    let (mut s0, mut s1, mut s2, mut s3) = (0.0, 0.0, 0.0, 0.0);
    let mut lc = lhs.chunks_exact(4);
    let mut rc = rhs.chunks_exact(4);
    let mut dc = diag.chunks_exact(4);
    for ((xl, xr), xd) in lc.by_ref().zip(rc.by_ref()).zip(dc.by_ref()) {
        if let (([l0, l1, l2, l3], [r0, r1, r2, r3]), [d0, d1, d2, d3]) = ((xl, xr), xd) {
            s0 += (l0 * r0) * d0;
            s1 += (l1 * r1) * d1;
            s2 += (l2 * r2) * d2;
            s3 += (l3 * r3) * d3;
        }
    }
    for ((&l, &r), &d) in lc
        .remainder()
        .iter()
        .zip(rc.remainder())
        .zip(dc.remainder())
    {
        s0 += (l * r) * d;
    }
    (s0 + s1) + (s2 + s3)
}

/// In-place scaled subtraction `dst[i] -= alpha * src[i]` over `0..min(dst.len(), src.len())`.
pub fn axpy_sub(dst: &mut [f64], src: &[f64], alpha: f64) {
    let n = dst.len().min(src.len());
    let (Some(dst), Some(src)) = (dst.get_mut(..n), src.get(..n)) else {
        return;
    };
    #[cfg(feature = "simd")]
    {
        pulp::Arch::new().dispatch(AxpySubSimd { dst, src, alpha });
    }
    #[cfg(not(feature = "simd"))]
    {
        axpy_sub_scalar(dst, src, alpha);
    }
}

/// Scalar reference implementation of [`axpy_sub`].
pub fn axpy_sub_scalar(dst: &mut [f64], src: &[f64], alpha: f64) {
    let n = dst.len().min(src.len());
    let (Some(dst), Some(src)) = (dst.get_mut(..n), src.get(..n)) else {
        return;
    };
    let mut dc = dst.chunks_exact_mut(8);
    let mut sc = src.chunks_exact(8);
    for (d_blk, s_blk) in dc.by_ref().zip(sc.by_ref()) {
        for (d, &s) in d_blk.iter_mut().zip(s_blk) {
            *d -= alpha * s;
        }
    }
    for (d, &s) in dc.into_remainder().iter_mut().zip(sc.remainder()) {
        *d -= alpha * s;
    }
}

/// In-place batched scaled subtraction `dst[i][lane] -= alpha * src[i][lane]` for `0..active`.
pub fn batch_axpy_sub<const N: usize>(
    dst: &mut [f64; N],
    src: &[f64; N],
    alpha: f64,
    active: usize,
) {
    let n = active.min(N);
    if let (Some(d_slice), Some(s_slice)) = (dst.get_mut(..n), src.get(..n)) {
        for (d, &s) in d_slice.iter_mut().zip(s_slice) {
            *d -= alpha * s;
        }
    }
}

/// Scatters column `lane` of `batch` into `out` according to `perm`.
///
/// Returns `false` if slice lengths disagree, `lane >= N`, or any permutation index is out of
/// range for `out`.
#[must_use]
pub fn scatter_batch_lane<const N: usize>(
    batch: &[[f64; N]],
    perm: &[usize],
    lane: usize,
    out: &mut [f64],
) -> bool {
    if batch.len() != perm.len() || perm.len() != out.len() || lane >= N {
        return false;
    }
    for (arr, &old_i) in batch.iter().zip(perm) {
        let (Some(dst), Some(&val)) = (out.get_mut(old_i), arr.get(lane)) else {
            return false;
        };
        *dst = val;
    }
    true
}

/// Fused 4-column rank-k panel subtraction:
/// `dst[i] -= (c0[i]*s0 + c1[i]*s1) + (c2[i]*s2 + c3[i]*s3)` with fixed association order.
pub fn rank4_panel_sub(dst: &mut [f64], cols: [&[f64]; 4], scales: [f64; 4]) {
    #[cfg(feature = "simd")]
    {
        let n = dst
            .len()
            .min(cols[0].len())
            .min(cols[1].len())
            .min(cols[2].len())
            .min(cols[3].len());
        if let (Some(dst), Some(c0), Some(c1), Some(c2), Some(c3)) = (
            dst.get_mut(..n),
            cols[0].get(..n),
            cols[1].get(..n),
            cols[2].get(..n),
            cols[3].get(..n),
        ) {
            pulp::Arch::new().dispatch(Rank4PanelSimd {
                dst,
                cols: [c0, c1, c2, c3],
                scales,
                add: false,
            });
        }
    }
    #[cfg(not(feature = "simd"))]
    {
        let [c0, c1, c2, c3] = cols;
        let [s0, s1, s2, s3] = scales;
        for (d, (((&v0, &v1), &v2), &v3)) in dst.iter_mut().zip(c0.iter().zip(c1).zip(c2).zip(c3)) {
            *d -= (v0 * s0 + v1 * s1) + (v2 * s2 + v3 * s3);
        }
    }
}

/// Fused 4-column rank-k panel accumulation:
/// `acc[i] += (c0[i]*s0 + c1[i]*s1) + (c2[i]*s2 + c3[i]*s3)` with fixed association order.
pub fn rank4_panel_add(acc: &mut [f64], cols: [&[f64]; 4], scales: [f64; 4]) {
    #[cfg(feature = "simd")]
    {
        let n = acc
            .len()
            .min(cols[0].len())
            .min(cols[1].len())
            .min(cols[2].len())
            .min(cols[3].len());
        if let (Some(dst), Some(c0), Some(c1), Some(c2), Some(c3)) = (
            acc.get_mut(..n),
            cols[0].get(..n),
            cols[1].get(..n),
            cols[2].get(..n),
            cols[3].get(..n),
        ) {
            pulp::Arch::new().dispatch(Rank4PanelSimd {
                dst,
                cols: [c0, c1, c2, c3],
                scales,
                add: true,
            });
        }
    }
    #[cfg(not(feature = "simd"))]
    {
        let [c0, c1, c2, c3] = cols;
        let [s0, s1, s2, s3] = scales;
        for (d, (((&v0, &v1), &v2), &v3)) in acc.iter_mut().zip(c0.iter().zip(c1).zip(c2).zip(c3)) {
            *d += (v0 * s0 + v1 * s1) + (v2 * s2 + v3 * s3);
        }
    }
}

/// Counts set bits in `a[i] & b[i]` across `0..min(a.len(), b.len())`.
#[must_use]
pub fn bitset_and_count(a: &[u64], b: &[u64]) -> usize {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| (x & y).count_ones() as usize)
        .sum()
}

/// Computes `dst[i] |= src[i]` across `0..min(dst.len(), src.len())`.
pub fn bitset_or(dst: &mut [u64], src: &[u64]) {
    for (d, &s) in dst.iter_mut().zip(src) {
        *d |= s;
    }
}

#[cfg(feature = "simd")]
struct AxpySubSimd<'a> {
    dst: &'a mut [f64],
    src: &'a [f64],
    alpha: f64,
}

#[cfg(feature = "simd")]
impl pulp::WithSimd for AxpySubSimd<'_> {
    type Output = ();

    #[inline]
    fn with_simd<S: pulp::Simd>(self, simd: S) -> Self::Output {
        let (dst_head, dst_tail) = S::as_mut_simd_f64s(self.dst);
        let (src_head, src_tail) = S::as_simd_f64s(self.src);
        let alpha_v = simd.splat_f64s(self.alpha);
        for (d, &s) in dst_head.iter_mut().zip(src_head) {
            *d = simd.sub_f64s(*d, simd.mul_f64s(alpha_v, s));
        }
        for (d, &s) in dst_tail.iter_mut().zip(src_tail) {
            *d -= self.alpha * s;
        }
    }
}

#[cfg(feature = "simd")]
struct Rank4PanelSimd<'a> {
    dst: &'a mut [f64],
    cols: [&'a [f64]; 4],
    scales: [f64; 4],
    add: bool,
}

#[cfg(feature = "simd")]
impl pulp::WithSimd for Rank4PanelSimd<'_> {
    type Output = ();

    #[inline]
    fn with_simd<S: pulp::Simd>(self, simd: S) -> Self::Output {
        let [c0, c1, c2, c3] = self.cols;
        let [s0, s1, s2, s3] = self.scales;
        let (dst_h, dst_t) = S::as_mut_simd_f64s(self.dst);
        let (c0_h, c0_t) = S::as_simd_f64s(c0);
        let (c1_h, c1_t) = S::as_simd_f64s(c1);
        let (c2_h, c2_t) = S::as_simd_f64s(c2);
        let (c3_h, c3_t) = S::as_simd_f64s(c3);
        let (vs0, vs1, vs2, vs3) = (
            simd.splat_f64s(s0),
            simd.splat_f64s(s1),
            simd.splat_f64s(s2),
            simd.splat_f64s(s3),
        );
        if self.add {
            for (d, (((&v0, &v1), &v2), &v3)) in dst_h
                .iter_mut()
                .zip(c0_h.iter().zip(c1_h).zip(c2_h).zip(c3_h))
            {
                let p01 = simd.add_f64s(simd.mul_f64s(v0, vs0), simd.mul_f64s(v1, vs1));
                let p23 = simd.add_f64s(simd.mul_f64s(v2, vs2), simd.mul_f64s(v3, vs3));
                *d = simd.add_f64s(*d, simd.add_f64s(p01, p23));
            }
            for (d, (((&v0, &v1), &v2), &v3)) in dst_t
                .iter_mut()
                .zip(c0_t.iter().zip(c1_t).zip(c2_t).zip(c3_t))
            {
                *d += (v0 * s0 + v1 * s1) + (v2 * s2 + v3 * s3);
            }
        } else {
            for (d, (((&v0, &v1), &v2), &v3)) in dst_h
                .iter_mut()
                .zip(c0_h.iter().zip(c1_h).zip(c2_h).zip(c3_h))
            {
                let p01 = simd.add_f64s(simd.mul_f64s(v0, vs0), simd.mul_f64s(v1, vs1));
                let p23 = simd.add_f64s(simd.mul_f64s(v2, vs2), simd.mul_f64s(v3, vs3));
                *d = simd.sub_f64s(*d, simd.add_f64s(p01, p23));
            }
            for (d, (((&v0, &v1), &v2), &v3)) in dst_t
                .iter_mut()
                .zip(c0_t.iter().zip(c1_t).zip(c2_t).zip(c3_t))
            {
                *d -= (v0 * s0 + v1 * s1) + (v2 * s2 + v3 * s3);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        axpy_sub, axpy_sub_scalar, batch_axpy_sub, bitset_and_count, bitset_or, dot_det,
        dot_det_scalar, dot_weighted_det, dot_weighted_det_scalar, rank4_panel_add,
        rank4_panel_sub, scatter_batch_lane,
    };

    #[test]
    fn scalar_and_dispatch_are_bit_exact() {
        let a: Vec<f64> = (0..37).map(|i| f64::from(i) * 0.125 - 2.0).collect();
        let b: Vec<f64> = (0..37).map(|i| f64::from(i) * -0.25 + 3.0).collect();
        let w: Vec<f64> = (0..37).map(|i| f64::from(i + 1) * 0.5).collect();

        assert!(dot_det(&a, &b).total_cmp(&dot_det_scalar(&a, &b)).is_eq());
        assert!(
            dot_weighted_det(&a, &b, &w)
                .total_cmp(&dot_weighted_det_scalar(&a, &b, &w))
                .is_eq()
        );

        let mut d1 = a.clone();
        let mut d2 = a.clone();
        axpy_sub(&mut d1, &b, 1.75);
        axpy_sub_scalar(&mut d2, &b, 1.75);
        assert!(crate::util::total_eq_slice(&d1, &d2));

        let mut batch = [1.0, 2.0, 3.0, 4.0];
        batch_axpy_sub(&mut batch, &[0.5, 1.0, 1.5, 2.0], 2.0, 3);
        assert!(crate::util::total_eq_slice(&batch, &[0.0, 0.0, 0.0, 4.0]));

        let mut out = [0.0_f64; 3];
        assert!(scatter_batch_lane(
            &[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
            &[2, 0, 1],
            1,
            &mut out
        ));
        assert!(crate::util::total_eq_slice(&out, &[4.0, 6.0, 2.0]));
        assert!(!scatter_batch_lane(&[[1.0, 2.0]], &[5], 0, &mut [0.0]));

        let mut p = [10.0, 20.0];
        rank4_panel_sub(
            &mut p,
            [&[1.0, 2.0], &[1.0, 0.0], &[0.0, 1.0], &[2.0, 2.0]],
            [1.0, 2.0, 3.0, 0.5],
        );
        assert!(crate::util::total_eq_slice(&p, &[6.0, 14.0]));
        rank4_panel_add(
            &mut p,
            [&[1.0, 2.0], &[1.0, 0.0], &[0.0, 1.0], &[2.0, 2.0]],
            [1.0, 2.0, 3.0, 0.5],
        );
        assert!(crate::util::total_eq_slice(&p, &[10.0, 20.0]));

        assert_eq!(bitset_and_count(&[0b1011, 0b1100], &[0b0111, 0b1010]), 3);
        let mut bs = [0b1001_u64, 0b0010];
        bitset_or(&mut bs, &[0b0101, 0b1000]);
        assert_eq!(bs, [0b1101, 0b1010]);
    }
}
