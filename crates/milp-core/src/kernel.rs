//! Deterministic, pure-safe-Rust leaf micro-kernels for dense and sparse linear algebra.
//!
//! All floating-point dot kernels use a fixed 4-lane `[f64; 4]` reduction tree with plain IEEE-754
//! `mul` + `add`/`sub` (never FMA and never `relaxed-simd`) so scalar and opt-in `simd`
//! backends produce bit-identical results across `x86_64`, `aarch64`, and `wasm32`.
//!
//! When `feature = "simd"` is enabled, slice loops dispatch through [`KernelDispatch`], wrapping
//! `pulp::Arch` (`default-features = false, features = ["std", "x86-v3"]`, explicitly excluding
//! `relaxed-simd`) while preserving the exact 4-lane association order for both 4-lane (AVX2) and
//! 2-lane (SSE2 / NEON / `wasm32 +simd128`) vector widths.

#[cfg(feature = "simd")]
mod simd;

#[cfg(feature = "simd")]
use self::simd::{
    AxpySub8Simd, AxpySubMaxAbsSimd, AxpySubSimd, DotDetSimd, DotWeightedDetSimd, Rank4PanelSimd,
    ScaleSliceSimd,
};

/// Cached safe-SIMD dispatcher preserving deterministic non-FMA IEEE-754 semantics.
///
/// Wraps `pulp::Arch` when `feature = "simd"` is enabled, and is a zero-sized type otherwise.
#[expect(
    clippy::module_name_repetitions,
    reason = "canonical public type name required at crate::kernel"
)]
#[derive(Clone, Copy, Debug)]
pub struct KernelDispatch {
    #[cfg(feature = "simd")]
    arch: pulp::Arch,
}

impl Default for KernelDispatch {
    fn default() -> Self {
        Self::new()
    }
}

impl KernelDispatch {
    /// Detects the active runtime dispatch backend once.
    #[must_use]
    pub fn new() -> Self {
        Self {
            #[cfg(feature = "simd")]
            arch: pulp::Arch::new(),
        }
    }

    /// Deterministic 4-lane dot product `sum(a[i] * b[i])` over `0..min(a.len(), b.len())`.
    ///
    /// Uses a fixed 4-lane accumulator reduced strictly as `(s0 + s1) + (s2 + s3)`.
    #[must_use]
    pub fn dot_det(&self, a: &[f64], b: &[f64]) -> f64 {
        let n = a.len().min(b.len());
        let (Some(a), Some(b)) = (a.get(..n), b.get(..n)) else {
            return 0.0;
        };
        #[cfg(feature = "simd")]
        {
            let full_4 = (n / 4) * 4;
            let (Some(a_full), Some(a_rem), Some(b_full), Some(b_rem)) = (
                a.get(..full_4),
                a.get(full_4..),
                b.get(..full_4),
                b.get(full_4..),
            ) else {
                return 0.0;
            };
            self.arch.dispatch(DotDetSimd {
                a_full,
                b_full,
                a_rem,
                b_rem,
            })
        }
        #[cfg(not(feature = "simd"))]
        {
            dot_det_scalar(a, b)
        }
    }

    /// Deterministic 4-lane weighted dot product `sum((lhs[i] * rhs[i]) * diag[i])`.
    ///
    /// Operates over `0..min(lhs.len(), rhs.len(), diag.len())` with a fixed 4-lane reduction tree.
    #[must_use]
    pub fn dot_weighted_det(&self, lhs: &[f64], rhs: &[f64], diag: &[f64]) -> f64 {
        let n = lhs.len().min(rhs.len()).min(diag.len());
        let (Some(lhs), Some(rhs), Some(diag)) = (lhs.get(..n), rhs.get(..n), diag.get(..n)) else {
            return 0.0;
        };
        #[cfg(feature = "simd")]
        {
            let full_4 = (n / 4) * 4;
            let (Some(l_full), Some(l_rem), Some(r_full), Some(r_rem), Some(d_full), Some(d_rem)) = (
                lhs.get(..full_4),
                lhs.get(full_4..),
                rhs.get(..full_4),
                rhs.get(full_4..),
                diag.get(..full_4),
                diag.get(full_4..),
            ) else {
                return 0.0;
            };
            self.arch.dispatch(DotWeightedDetSimd {
                l_full,
                r_full,
                d_full,
                l_rem,
                r_rem,
                d_rem,
            })
        }
        #[cfg(not(feature = "simd"))]
        {
            dot_weighted_det_scalar(lhs, rhs, diag)
        }
    }

    /// In-place scaled subtraction `dst[i] -= alpha * src[i]` over `0..min(dst.len(), src.len())`.
    pub fn axpy_sub(&self, dst: &mut [f64], src: &[f64], alpha: f64) {
        let n = dst.len().min(src.len());
        let (Some(dst), Some(src)) = (dst.get_mut(..n), src.get(..n)) else {
            return;
        };
        #[cfg(feature = "simd")]
        {
            self.arch.dispatch(AxpySubSimd { dst, src, alpha });
        }
        #[cfg(not(feature = "simd"))]
        {
            axpy_sub_scalar(dst, src, alpha);
        }
    }

    /// Fused in-place scaled subtraction `dst[i] -= alpha * src[i]` returning the maximum
    /// absolute value of the updated `dst[0..n]`, or `None` if any updated entry is non-finite.
    #[must_use]
    pub fn axpy_sub_max_abs(&self, dst: &mut [f64], src: &[f64], alpha: f64) -> Option<f64> {
        let n = dst.len().min(src.len());
        let (Some(dst), Some(src)) = (dst.get_mut(..n), src.get(..n)) else {
            return Some(0.0);
        };
        #[cfg(feature = "simd")]
        {
            self.arch.dispatch(AxpySubMaxAbsSimd { dst, src, alpha })
        }
        #[cfg(not(feature = "simd"))]
        {
            axpy_sub_max_abs_scalar(dst, src, alpha)
        }
    }

    /// Fused 4-column rank-k panel subtraction:
    /// `dst[i] -= (c0[i]*s0 + c1[i]*s1) + (c2[i]*s2 + c3[i]*s3)` with fixed association order.
    pub fn rank4_panel_sub(&self, dst: &mut [f64], cols: [&[f64]; 4], scales: [f64; 4]) {
        let n = dst
            .len()
            .min(cols[0].len())
            .min(cols[1].len())
            .min(cols[2].len())
            .min(cols[3].len());
        let (Some(dst), Some(c0), Some(c1), Some(c2), Some(c3)) = (
            dst.get_mut(..n),
            cols[0].get(..n),
            cols[1].get(..n),
            cols[2].get(..n),
            cols[3].get(..n),
        ) else {
            return;
        };
        #[cfg(feature = "simd")]
        {
            self.arch.dispatch(Rank4PanelSimd {
                dst,
                cols: [c0, c1, c2, c3],
                scales,
                add: false,
            });
        }
        #[cfg(not(feature = "simd"))]
        {
            let [s0, s1, s2, s3] = scales;
            for (d, (((&v0, &v1), &v2), &v3)) in
                dst.iter_mut().zip(c0.iter().zip(c1).zip(c2).zip(c3))
            {
                *d -= (v0 * s0 + v1 * s1) + (v2 * s2 + v3 * s3);
            }
        }
    }

    /// Fused 4-column rank-k panel accumulation:
    /// `acc[i] += (c0[i]*s0 + c1[i]*s1) + (c2[i]*s2 + c3[i]*s3)` with fixed association order.
    pub fn rank4_panel_add(&self, acc: &mut [f64], cols: [&[f64]; 4], scales: [f64; 4]) {
        let n = acc
            .len()
            .min(cols[0].len())
            .min(cols[1].len())
            .min(cols[2].len())
            .min(cols[3].len());
        let (Some(dst), Some(c0), Some(c1), Some(c2), Some(c3)) = (
            acc.get_mut(..n),
            cols[0].get(..n),
            cols[1].get(..n),
            cols[2].get(..n),
            cols[3].get(..n),
        ) else {
            return;
        };
        #[cfg(feature = "simd")]
        {
            self.arch.dispatch(Rank4PanelSimd {
                dst,
                cols: [c0, c1, c2, c3],
                scales,
                add: true,
            });
        }
        #[cfg(not(feature = "simd"))]
        {
            let [s0, s1, s2, s3] = scales;
            for (d, (((&v0, &v1), &v2), &v3)) in
                dst.iter_mut().zip(c0.iter().zip(c1).zip(c2).zip(c3))
            {
                *d += (v0 * s0 + v1 * s1) + (v2 * s2 + v3 * s3);
            }
        }
    }

    /// In-place batched scaled subtraction `dst[i] -= alpha * src[i]` for `0..min(active, N)`.
    ///
    /// Specializes the full 8-lane case via safe SIMD when `feature = "simd"` is enabled.
    pub fn batch_axpy_sub<const N: usize>(
        &self,
        dst: &mut [f64; N],
        src: &[f64; N],
        alpha: f64,
        active: usize,
    ) {
        let n = active.min(N);
        #[cfg(feature = "simd")]
        if N == 8 && n == 8 {
            self.arch.dispatch(AxpySub8Simd {
                dst: dst.as_mut_slice(),
                src: src.as_slice(),
                alpha,
            });
            return;
        }
        if let (Some(d_slice), Some(s_slice)) = (dst.get_mut(..n), src.get(..n)) {
            for (d, &s) in d_slice.iter_mut().zip(s_slice) {
                *d -= alpha * s;
            }
        }
    }

    /// Scales every element in `dst` in place: `dst[i] *= alpha`.
    pub fn scale_slice(&self, dst: &mut [f64], alpha: f64) {
        #[cfg(feature = "simd")]
        {
            self.arch.dispatch(ScaleSliceSimd { dst, alpha });
        }
        #[cfg(not(feature = "simd"))]
        {
            for d in dst {
                *d *= alpha;
            }
        }
    }

    /// Applies `work[indices[k]] -= mult * vals[k]` after checking that lengths match and every
    /// index lies within `0..work.len()`.
    ///
    /// Returns `false` without mutating `work` if `indices.len() != vals.len()` or any index is
    /// out of bounds.
    #[must_use]
    pub fn sparse_axpy_sub_checked(
        &self,
        work: &mut [f64],
        indices: &[usize],
        vals: &[f64],
        mult: f64,
    ) -> bool {
        if indices.len() != vals.len() {
            return false;
        }
        let len = work.len();
        if indices.iter().any(|&idx| idx >= len) {
            return false;
        }
        for (&idx, &val) in indices.iter().zip(vals) {
            if let Some(slot) = work.get_mut(idx) {
                *slot -= mult * val;
            }
        }
        true
    }

    /// Computes a deterministic 4-lane sparse dot product `sum(dense[indices[k]] * vals[k])`.
    ///
    /// Returns `None` if `indices.len() != vals.len()` or any index is out of bounds for `dense`.
    #[must_use]
    pub fn sparse_dot_checked(
        &self,
        dense: &[f64],
        indices: &[usize],
        vals: &[f64],
    ) -> Option<f64> {
        if indices.len() != vals.len() {
            return None;
        }
        let (mut s0, mut s1, mut s2, mut s3) = (0.0, 0.0, 0.0, 0.0);
        let mut ic = indices.chunks_exact(4);
        let mut vc = vals.chunks_exact(4);
        for (xi, xv) in ic.by_ref().zip(vc.by_ref()) {
            if let ([i0, i1, i2, i3], [v0, v1, v2, v3]) = (xi, xv) {
                s0 += *dense.get(*i0)? * v0;
                s1 += *dense.get(*i1)? * v1;
                s2 += *dense.get(*i2)? * v2;
                s3 += *dense.get(*i3)? * v3;
            }
        }
        for (&i, &v) in ic.remainder().iter().zip(vc.remainder()) {
            s0 += *dense.get(i)? * v;
        }
        Some((s0 + s1) + (s2 + s3))
    }
}

/// Deterministic 4-lane dot product `sum(a[i] * b[i])` over `0..min(a.len(), b.len())`.
///
/// Uses a fixed 4-lane accumulator reduced strictly as `(s0 + s1) + (s2 + s3)`.
#[must_use]
pub fn dot_det(a: &[f64], b: &[f64]) -> f64 {
    KernelDispatch::new().dot_det(a, b)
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
    KernelDispatch::new().dot_weighted_det(lhs, rhs, diag)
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
    KernelDispatch::new().axpy_sub(dst, src, alpha);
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

#[cfg(not(feature = "simd"))]
fn axpy_sub_max_abs_scalar(dst: &mut [f64], src: &[f64], alpha: f64) -> Option<f64> {
    let mut peak = 0.0_f64;
    let mut all_finite = true;
    for (d, &s) in dst.iter_mut().zip(src) {
        let next = *d - alpha * s;
        *d = next;
        let abs = next.abs();
        if !next.is_finite() {
            all_finite = false;
        } else if abs.total_cmp(&peak).is_gt() {
            peak = abs;
        }
    }
    all_finite.then_some(peak)
}

/// In-place batched scaled subtraction `dst[i] -= alpha * src[i]` for `0..min(active, N)`.
pub fn batch_axpy_sub<const N: usize>(
    dst: &mut [f64; N],
    src: &[f64; N],
    alpha: f64,
    active: usize,
) {
    KernelDispatch::new().batch_axpy_sub(dst, src, alpha, active);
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
    KernelDispatch::new().rank4_panel_sub(dst, cols, scales);
}

/// Fused 4-column rank-k panel accumulation:
/// `acc[i] += (c0[i]*s0 + c1[i]*s1) + (c2[i]*s2 + c3[i]*s3)` with fixed association order.
pub fn rank4_panel_add(acc: &mut [f64], cols: [&[f64]; 4], scales: [f64; 4]) {
    KernelDispatch::new().rank4_panel_add(acc, cols, scales);
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::{
        KernelDispatch, axpy_sub, axpy_sub_scalar, batch_axpy_sub, dot_det, dot_det_scalar,
        dot_weighted_det, dot_weighted_det_scalar, rank4_panel_add, rank4_panel_sub,
        scatter_batch_lane,
    };

    fn edge_f64() -> impl Strategy<Value = f64> {
        prop_oneof![
            Just(0.0_f64),
            Just(-0.0_f64),
            Just(f64::MIN_POSITIVE),
            Just(-f64::MIN_POSITIVE),
            Just(f64::MIN_POSITIVE / 1024.0),
            Just(-(f64::MIN_POSITIVE / 1024.0)),
            Just(1e150_f64),
            Just(-1e150_f64),
            Just(1e-150_f64),
            Just(-1e-150_f64),
            (-1e6_f64..1e6_f64),
        ]
    }

    #[test]
    fn scalar_and_dispatch_are_bit_exact_across_lengths_and_edges() {
        let kd = KernelDispatch::new();
        let subnormal = f64::MIN_POSITIVE / 1024.0;
        let specials = [
            0.0_f64,
            -0.0,
            1.0,
            -1.0,
            subnormal,
            -subnormal,
            f64::MIN_POSITIVE,
            1e100,
            -1e100,
            1e-100,
            0.125,
            -0.375,
            3.5,
        ];
        for len in 0..131 {
            let a: Vec<f64> = (0..len)
                .map(|i| {
                    specials.get(i % specials.len()).copied().unwrap()
                        + f64::from(u32::try_from(i).unwrap()) * 0.01
                })
                .collect();
            let b: Vec<f64> = (0..len)
                .map(|i| specials.get((i * 7 + 3) % specials.len()).copied().unwrap())
                .collect();
            let w: Vec<f64> = (0..len)
                .map(|i| specials.get((i * 5 + 1) % specials.len()).copied().unwrap())
                .collect();

            assert!(
                kd.dot_det(&a, &b)
                    .total_cmp(&dot_det_scalar(&a, &b))
                    .is_eq(),
                "dot_det mismatch at len={len}"
            );
            assert!(
                dot_det(&a, &b).total_cmp(&dot_det_scalar(&a, &b)).is_eq(),
                "free dot_det mismatch at len={len}"
            );
            assert!(
                kd.dot_weighted_det(&a, &b, &w)
                    .total_cmp(&dot_weighted_det_scalar(&a, &b, &w))
                    .is_eq(),
                "dot_weighted_det mismatch at len={len}"
            );
            assert!(
                dot_weighted_det(&a, &b, &w)
                    .total_cmp(&dot_weighted_det_scalar(&a, &b, &w))
                    .is_eq(),
                "free dot_weighted_det mismatch at len={len}"
            );

            let mut d1 = a.clone();
            let mut d2 = a.clone();
            axpy_sub(&mut d1, &b, 1.75);
            axpy_sub_scalar(&mut d2, &b, 1.75);
            assert!(crate::util::total_eq_slice(&d1, &d2));

            let mut d3 = a.clone();
            let max_abs = kd.axpy_sub_max_abs(&mut d3, &b, 1.75);
            assert!(crate::util::total_eq_slice(&d3, &d2));
            let mut expected_peak = crate::units::Peak::ZERO;
            for &v in &d2 {
                expected_peak.raise_abs(v);
            }
            assert!(max_abs.is_some());
            assert!(max_abs.unwrap().total_cmp(&expected_peak.get()).is_eq());

            let mut scaled = a.clone();
            let mut scaled_ref = a.clone();
            kd.scale_slice(&mut scaled, -2.5);
            for v in &mut scaled_ref {
                *v *= -2.5;
            }
            assert!(crate::util::total_eq_slice(&scaled, &scaled_ref));
        }
    }

    #[test]
    fn negative_zero_subnormals_and_non_finite_edges() {
        let kd = KernelDispatch::new();
        let neg_z = [-0.0_f64; 17];
        let pos_z = [0.0_f64; 17];
        assert!(
            kd.dot_det(&neg_z, &pos_z)
                .total_cmp(&dot_det_scalar(&neg_z, &pos_z))
                .is_eq()
        );
        assert!(
            kd.dot_det(&neg_z, &neg_z)
                .total_cmp(&dot_det_scalar(&neg_z, &neg_z))
                .is_eq()
        );
        let sub = [f64::MIN_POSITIVE / 1024.0; 19];
        assert!(
            kd.dot_det(&sub, &sub)
                .total_cmp(&dot_det_scalar(&sub, &sub))
                .is_eq()
        );
        assert!(
            kd.dot_weighted_det(&sub, &sub, &sub)
                .total_cmp(&dot_weighted_det_scalar(&sub, &sub, &sub))
                .is_eq()
        );

        let mut dst = [1.0_f64; 9];
        let src = [f64::MAX; 9];
        assert_eq!(kd.axpy_sub_max_abs(&mut dst, &src, 2.0), None);

        let mut dst_nan = [1.0_f64; 5];
        assert_eq!(
            kd.axpy_sub_max_abs(&mut dst_nan, &[0.0; 5], f64::INFINITY),
            None
        );
    }

    #[test]
    fn batch_scatter_panel_and_sparse_helpers() {
        let kd = KernelDispatch::new();

        let mut batch8 = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let src8 = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0];
        kd.batch_axpy_sub(&mut batch8, &src8, 2.0, 8);
        assert!(crate::util::total_eq_slice(&batch8, &[0.0; 8]));

        let mut batch4 = [1.0, 2.0, 3.0, 4.0];
        batch_axpy_sub(&mut batch4, &[0.5, 1.0, 1.5, 2.0], 2.0, 3);
        assert!(crate::util::total_eq_slice(&batch4, &[0.0, 0.0, 0.0, 4.0]));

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

        let mut work = [10.0, 20.0, 30.0, 40.0, 50.0];
        assert!(kd.sparse_axpy_sub_checked(&mut work, &[0, 2, 4], &[1.0, 2.0, 3.0], 2.0));
        assert!(crate::util::total_eq_slice(
            &work,
            &[8.0, 20.0, 26.0, 40.0, 44.0]
        ));
        assert!(!kd.sparse_axpy_sub_checked(&mut work, &[0, 99], &[1.0, 2.0], 1.0));
        // Out-of-bounds check must not partially mutate `work`.
        assert!(crate::util::total_eq_slice(
            &work,
            &[8.0, 20.0, 26.0, 40.0, 44.0]
        ));
        assert!(!kd.sparse_axpy_sub_checked(&mut work, &[0], &[1.0, 2.0], 1.0));

        let dot = kd.sparse_dot_checked(&work, &[0, 1, 2, 3, 4], &[1.0, 0.5, 1.0, 0.25, 0.5]);
        let expected = ((8.0 + 10.0) + (26.0 + 10.0)) + 22.0;
        assert!(dot.is_some());
        assert!(dot.unwrap().total_cmp(&expected).is_eq());
        assert_eq!(kd.sparse_dot_checked(&work, &[5], &[1.0]), None);
        assert_eq!(kd.sparse_dot_checked(&work, &[0, 1], &[1.0]), None);
    }

    proptest! {
        #[test]
        fn proptest_dot_det_matches_scalar_bit_exact(
            a in prop::collection::vec(edge_f64(), 0..131),
            b in prop::collection::vec(edge_f64(), 0..131),
        ) {
            let kd = KernelDispatch::new();
            let got = kd.dot_det(&a, &b);
            let exp = dot_det_scalar(&a, &b);
            prop_assert!(got.total_cmp(&exp).is_eq());
        }

        #[test]
        fn proptest_dot_weighted_det_matches_scalar_bit_exact(
            l in prop::collection::vec(edge_f64(), 0..131),
            r in prop::collection::vec(edge_f64(), 0..131),
            d in prop::collection::vec(edge_f64(), 0..131),
        ) {
            let kd = KernelDispatch::new();
            let got = kd.dot_weighted_det(&l, &r, &d);
            let exp = dot_weighted_det_scalar(&l, &r, &d);
            prop_assert!(got.total_cmp(&exp).is_eq());
        }

        #[test]
        fn proptest_axpy_sub_matches_scalar_bit_exact(
            dst in prop::collection::vec(edge_f64(), 0..131),
            src in prop::collection::vec(edge_f64(), 0..131),
            alpha in edge_f64(),
        ) {
            let kd = KernelDispatch::new();
            let mut d1 = dst.clone();
            let mut d2 = dst;
            kd.axpy_sub(&mut d1, &src, alpha);
            axpy_sub_scalar(&mut d2, &src, alpha);
            prop_assert!(crate::util::total_eq_slice(&d1, &d2));
        }
    }
}
