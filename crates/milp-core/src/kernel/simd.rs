//! Safe `pulp` SIMD implementations preserving deterministic non-FMA IEEE-754 association order.

pub(super) struct DotDetSimd<'a> {
    pub(super) a_full: &'a [f64],
    pub(super) b_full: &'a [f64],
    pub(super) a_rem: &'a [f64],
    pub(super) b_rem: &'a [f64],
}

impl pulp::WithSimd for DotDetSimd<'_> {
    type Output = f64;

    #[inline]
    fn with_simd<S: pulp::Simd>(self, simd: S) -> Self::Output {
        let (mut s0, s1, s2, s3) = if S::F64_LANES == 4 {
            let (ah, _) = S::as_simd_f64s(self.a_full);
            let (bh, _) = S::as_simd_f64s(self.b_full);
            let mut acc = simd.splat_f64s(0.0);
            for (&xa, &xb) in ah.iter().zip(bh) {
                acc = simd.add_f64s(acc, simd.mul_f64s(xa, xb));
            }
            let mut lanes = [0.0_f64; 4];
            simd.partial_store_f64s(&mut lanes, acc);
            let [l0, l1, l2, l3] = lanes;
            (l0, l1, l2, l3)
        } else if S::F64_LANES == 2 {
            let (ah, _) = S::as_simd_f64s(self.a_full);
            let (bh, _) = S::as_simd_f64s(self.b_full);
            let mut acc01 = simd.splat_f64s(0.0);
            let mut acc23 = simd.splat_f64s(0.0);
            for (ap, bp) in ah.chunks_exact(2).zip(bh.chunks_exact(2)) {
                if let ([a01, a23], [b01, b23]) = (ap, bp) {
                    acc01 = simd.add_f64s(acc01, simd.mul_f64s(*a01, *b01));
                    acc23 = simd.add_f64s(acc23, simd.mul_f64s(*a23, *b23));
                }
            }
            let mut lo = [0.0_f64; 2];
            let mut hi = [0.0_f64; 2];
            simd.partial_store_f64s(&mut lo, acc01);
            simd.partial_store_f64s(&mut hi, acc23);
            let [l0, l1] = lo;
            let [l2, l3] = hi;
            (l0, l1, l2, l3)
        } else {
            let mut acc = (0.0, 0.0, 0.0, 0.0);
            for (xa, xb) in self.a_full.chunks_exact(4).zip(self.b_full.chunks_exact(4)) {
                if let ([a0, a1, a2, a3], [b0, b1, b2, b3]) = (xa, xb) {
                    acc.0 += a0 * b0;
                    acc.1 += a1 * b1;
                    acc.2 += a2 * b2;
                    acc.3 += a3 * b3;
                }
            }
            acc
        };
        for (&x, &y) in self.a_rem.iter().zip(self.b_rem) {
            s0 += x * y;
        }
        (s0 + s1) + (s2 + s3)
    }
}

pub(super) struct DotWeightedDetSimd<'a> {
    pub(super) l_full: &'a [f64],
    pub(super) r_full: &'a [f64],
    pub(super) d_full: &'a [f64],
    pub(super) l_rem: &'a [f64],
    pub(super) r_rem: &'a [f64],
    pub(super) d_rem: &'a [f64],
}

impl pulp::WithSimd for DotWeightedDetSimd<'_> {
    type Output = f64;

    #[inline]
    fn with_simd<S: pulp::Simd>(self, simd: S) -> Self::Output {
        let (mut s0, s1, s2, s3) = if S::F64_LANES == 4 {
            let (lh, _) = S::as_simd_f64s(self.l_full);
            let (rh, _) = S::as_simd_f64s(self.r_full);
            let (dh, _) = S::as_simd_f64s(self.d_full);
            let mut acc = simd.splat_f64s(0.0);
            for ((&xl, &xr), &xd) in lh.iter().zip(rh).zip(dh) {
                acc = simd.add_f64s(acc, simd.mul_f64s(simd.mul_f64s(xl, xr), xd));
            }
            let mut lanes = [0.0_f64; 4];
            simd.partial_store_f64s(&mut lanes, acc);
            let [l0, l1, l2, l3] = lanes;
            (l0, l1, l2, l3)
        } else if S::F64_LANES == 2 {
            let (lh, _) = S::as_simd_f64s(self.l_full);
            let (rh, _) = S::as_simd_f64s(self.r_full);
            let (dh, _) = S::as_simd_f64s(self.d_full);
            let mut acc01 = simd.splat_f64s(0.0);
            let mut acc23 = simd.splat_f64s(0.0);
            for ((lp, rp), dp) in lh
                .chunks_exact(2)
                .zip(rh.chunks_exact(2))
                .zip(dh.chunks_exact(2))
            {
                if let (([lhs_lo, lhs_hi], [rhs_lo, rhs_hi]), [diag_lo, diag_hi]) = ((lp, rp), dp) {
                    acc01 = simd.add_f64s(
                        acc01,
                        simd.mul_f64s(simd.mul_f64s(*lhs_lo, *rhs_lo), *diag_lo),
                    );
                    acc23 = simd.add_f64s(
                        acc23,
                        simd.mul_f64s(simd.mul_f64s(*lhs_hi, *rhs_hi), *diag_hi),
                    );
                }
            }
            let mut lo = [0.0_f64; 2];
            let mut hi = [0.0_f64; 2];
            simd.partial_store_f64s(&mut lo, acc01);
            simd.partial_store_f64s(&mut hi, acc23);
            let [l0, l1] = lo;
            let [l2, l3] = hi;
            (l0, l1, l2, l3)
        } else {
            let mut acc = (0.0, 0.0, 0.0, 0.0);
            for ((xl, xr), xd) in self
                .l_full
                .chunks_exact(4)
                .zip(self.r_full.chunks_exact(4))
                .zip(self.d_full.chunks_exact(4))
            {
                if let (([l0, l1, l2, l3], [r0, r1, r2, r3]), [d0, d1, d2, d3]) = ((xl, xr), xd) {
                    acc.0 += (l0 * r0) * d0;
                    acc.1 += (l1 * r1) * d1;
                    acc.2 += (l2 * r2) * d2;
                    acc.3 += (l3 * r3) * d3;
                }
            }
            acc
        };
        for ((&l, &r), &d) in self.l_rem.iter().zip(self.r_rem).zip(self.d_rem) {
            s0 += (l * r) * d;
        }
        (s0 + s1) + (s2 + s3)
    }
}

pub(super) struct AxpySubSimd<'a> {
    pub(super) dst: &'a mut [f64],
    pub(super) src: &'a [f64],
    pub(super) alpha: f64,
}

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

pub(super) struct AxpySub8Simd<'a> {
    pub(super) dst: &'a mut [f64],
    pub(super) src: &'a [f64],
    pub(super) alpha: f64,
}

impl pulp::WithSimd for AxpySub8Simd<'_> {
    type Output = ();

    #[inline]
    fn with_simd<S: pulp::Simd>(self, simd: S) -> Self::Output {
        let (dst_head, dst_tail) = S::as_mut_simd_f64s(self.dst);
        let (src_head, src_tail) = S::as_simd_f64s(self.src);
        let alpha_v = simd.splat_f64s(self.alpha);
        if S::F64_LANES == 4
            && let ([d0, d1], [s0, s1]) = (&mut *dst_head, src_head)
        {
            *d0 = simd.sub_f64s(*d0, simd.mul_f64s(alpha_v, *s0));
            *d1 = simd.sub_f64s(*d1, simd.mul_f64s(alpha_v, *s1));
            return;
        }
        if S::F64_LANES == 2
            && let ([d0, d1, d2, d3], [s0, s1, s2, s3]) = (&mut *dst_head, src_head)
        {
            *d0 = simd.sub_f64s(*d0, simd.mul_f64s(alpha_v, *s0));
            *d1 = simd.sub_f64s(*d1, simd.mul_f64s(alpha_v, *s1));
            *d2 = simd.sub_f64s(*d2, simd.mul_f64s(alpha_v, *s2));
            *d3 = simd.sub_f64s(*d3, simd.mul_f64s(alpha_v, *s3));
            return;
        }
        for (d, &s) in dst_head.iter_mut().zip(src_head) {
            *d = simd.sub_f64s(*d, simd.mul_f64s(alpha_v, s));
        }
        for (d, &s) in dst_tail.iter_mut().zip(src_tail) {
            *d -= self.alpha * s;
        }
    }
}

pub(super) struct AxpySubMaxAbsSimd<'a> {
    pub(super) dst: &'a mut [f64],
    pub(super) src: &'a [f64],
    pub(super) alpha: f64,
}

impl pulp::WithSimd for AxpySubMaxAbsSimd<'_> {
    type Output = Option<f64>;

    #[inline]
    fn with_simd<S: pulp::Simd>(self, simd: S) -> Self::Output {
        let (dst_head, dst_tail) = S::as_mut_simd_f64s(self.dst);
        let (src_head, src_tail) = S::as_simd_f64s(self.src);
        let alpha_v = simd.splat_f64s(self.alpha);
        let inf_v = simd.splat_f64s(f64::INFINITY);
        let all_true = simd.less_than_f64s(simd.splat_f64s(0.0), inf_v);
        let mut all_finite = all_true;
        let mut max_v = simd.splat_f64s(0.0);
        for (d, &s) in dst_head.iter_mut().zip(src_head) {
            let next = simd.sub_f64s(*d, simd.mul_f64s(alpha_v, s));
            *d = next;
            let abs = simd.abs_f64s(next);
            all_finite = simd.and_m64s(all_finite, simd.less_than_f64s(abs, inf_v));
            max_v = simd.max_f64s(max_v, abs);
        }
        let mut ok = simd.first_true_m64s(simd.xor_m64s(all_finite, all_true)) >= S::F64_LANES;
        let mut peak = if ok { simd.reduce_max_f64s(max_v) } else { 0.0 };
        for (d, &s) in dst_tail.iter_mut().zip(src_tail) {
            let next = *d - self.alpha * s;
            *d = next;
            let abs = next.abs();
            if !next.is_finite() {
                ok = false;
            } else if abs.total_cmp(&peak).is_gt() {
                peak = abs;
            }
        }
        ok.then_some(peak)
    }
}

pub(super) struct ScaleSliceSimd<'a> {
    pub(super) dst: &'a mut [f64],
    pub(super) alpha: f64,
}

impl pulp::WithSimd for ScaleSliceSimd<'_> {
    type Output = ();

    #[inline]
    fn with_simd<S: pulp::Simd>(self, simd: S) -> Self::Output {
        let (dst_head, dst_tail) = S::as_mut_simd_f64s(self.dst);
        let alpha_v = simd.splat_f64s(self.alpha);
        for d in dst_head {
            *d = simd.mul_f64s(*d, alpha_v);
        }
        for d in dst_tail {
            *d *= self.alpha;
        }
    }
}

pub(super) struct Rank4PanelSimd<'a> {
    pub(super) dst: &'a mut [f64],
    pub(super) cols: [&'a [f64]; 4],
    pub(super) scales: [f64; 4],
    pub(super) add: bool,
}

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
