use num_traits::{One as _, Zero as _};
use proptest::prelude::*;

use crate::rational;

fn euclid_biguint(a: &num_bigint::BigUint, b: &num_bigint::BigUint) -> num_bigint::BigUint {
    let mut ea = a.clone();
    let mut eb = b.clone();
    while !eb.is_zero() {
        let r = ea % &eb;
        ea = eb;
        eb = r;
    }
    ea
}

fn fib_pair(steps: usize) -> (num_bigint::BigUint, num_bigint::BigUint) {
    if steps == 0 {
        return (num_bigint::BigUint::zero(), num_bigint::BigUint::one());
    }
    let mut f0 = num_bigint::BigUint::zero();
    let mut f1 = num_bigint::BigUint::one();
    let highest_bit = usize::BITS - steps.leading_zeros();
    for shift in (0..highest_bit).rev() {
        let two_f1 = &f1 << 1_u32;
        let d = &f0 * (&two_f1 - &f0);
        let e = &f0 * &f0 + &f1 * &f1;
        if ((steps >> shift) & 1) == 1 {
            f0 = e.clone();
            f1 = d + e;
        } else {
            f0 = d;
            f1 = e;
        }
    }
    (f0, f1)
}

fn words_to_biguint(ws: &[u64]) -> num_bigint::BigUint {
    let mut u32s = Vec::with_capacity(ws.len() * 2);
    for &w in ws {
        let lo = u32::try_from(w & 0xffff_ffff).unwrap_or(0);
        let hi = u32::try_from(w >> 32).unwrap_or(0);
        u32s.push(lo);
        u32s.push(hi);
    }
    num_bigint::BigUint::from_slice(&u32s)
}

fn assert_hgcd_invariants(
    a: &num_bigint::BigUint,
    b: &num_bigint::BigUint,
    u: &num_bigint::BigUint,
    v: &num_bigint::BigUint,
    m: &super::hgcd::HgcdMatrix,
) {
    let one = num_bigint::BigUint::one();
    assert!(u >= v, "reduced pair must satisfy u >= v");
    assert_eq!(&m.m00 * u + &m.m01 * v, *a, "M[0] * (u, v) != a");
    assert_eq!(&m.m10 * u + &m.m11 * v, *b, "M[1] * (u, v) != b");
    let d_pos = &m.m00 * &m.m11;
    let d_neg = &m.m01 * &m.m10;
    if m.even {
        assert_eq!(d_pos, d_neg + &one, "expected det(M) = +1");
    } else {
        assert_eq!(d_neg, d_pos + &one, "expected det(M) = -1");
    }
    assert_eq!(
        euclid_biguint(u, v),
        euclid_biguint(a, b),
        "hgcd must preserve exact GCD"
    );
}

#[test]
fn hgcd_and_lehmer_match_boundary_bit_widths_and_fibonacci_pairs() {
    let one = num_bigint::BigUint::one();
    let zero = num_bigint::BigUint::zero();
    let mut scratch = rational::GcdScratch::new();

    // Core identities and u128::MAX.
    let umax = num_bigint::BigUint::from(u128::MAX);
    for (a, b) in [
        (zero.clone(), zero.clone()),
        (zero.clone(), one.clone()),
        (one.clone(), zero.clone()),
        (one.clone(), one.clone()),
        (zero.clone(), umax.clone()),
        (umax.clone(), zero.clone()),
        (umax.clone(), umax.clone()),
        (umax.clone(), &umax - 1_u64),
    ] {
        let expected = euclid_biguint(&a, &b);
        assert_eq!(
            super::gcd_biguint_ref_with_scratch(&a, &b, &mut scratch),
            expected
        );
        let mut fixed = super::FixedDenomGcd::new(&b);
        assert_eq!(fixed.gcd(&a), expected);
    }

    // Exact boundary widths covering 64/127/128/129/2048/4096/8192/24000/32768/36000 bits.
    for bits in [
        64_u32, 127, 128, 129, 512, 1024, 1025, 2047, 2048, 2049, 4096, 8192, 24000, 32768, 36000,
    ] {
        let p2 = &one << bits;
        let odd_a = &p2 + 37_u64;
        let odd_b = (&p2 - 19_u64) | &one;
        let g_p2 = super::gcd_biguint_ref_with_scratch(&p2, &(&p2 << 7_u32), &mut scratch);
        assert_eq!(g_p2, p2);
        let g_odd = super::gcd_biguint_ref_with_scratch(&odd_a, &odd_b, &mut scratch);
        let expected_odd = euclid_biguint(&odd_a, &odd_b);
        assert_eq!(g_odd, expected_odd, "bits={bits}");
        if bits >= 2048 {
            let g_hgcd =
                super::hgcd::gcd_odd_biguint_hgcd(odd_a.clone(), odd_b.clone(), 0, &mut scratch);
            assert_eq!(g_hgcd, expected_odd, "hgcd bits={bits}");
        }
        let mut fixed = super::FixedDenomGcd::new(&odd_b);
        assert_eq!(fixed.gcd(&odd_a), expected_odd, "fixed bits={bits}");

        // Huge gap between huge denom and small numerator.
        let small = num_bigint::BigUint::from(1_000_003_u64);
        assert_eq!(fixed.gcd(&small), euclid_biguint(&small, &odd_b));
    }

    // Worst-case Fibonacci pairs up to ~25,000 bits (~36,000 steps), testing both paths.
    for steps in [500_usize, 2000, 5000, 12000, 36000] {
        let (f0, f1) = fib_pair(steps);
        let mut fixed = super::FixedDenomGcd::new(&f1);
        assert_eq!(fixed.gcd(&f0), one, "fib steps={steps}");
        assert_eq!(
            super::gcd_biguint_ref_with_scratch(&f0, &f1, &mut scratch),
            one,
            "fib scratch steps={steps}"
        );
        if steps >= 5000 {
            let tz0 = f0.trailing_zeros().unwrap_or(0);
            let tz1 = f1.trailing_zeros().unwrap_or(0);
            let g_hgcd = super::hgcd::gcd_odd_biguint_hgcd(
                &f0 >> tz0,
                &f1 >> tz1,
                tz0.min(tz1),
                &mut scratch,
            );
            assert_eq!(g_hgcd, one, "fib hgcd steps={steps}");
        }
    }

    // Shared huge factor with coprime Fibonacci cofactors (~24,000 bits total).
    let (p, q) = fib_pair(17000);
    let shared = (&one << 12000_u32) + 123_456_789_u64;
    let ga = &p * &shared;
    let gb = &q * &shared;
    assert_eq!(
        super::gcd_biguint_ref_with_scratch(&ga, &gb, &mut scratch),
        shared
    );
    let tz_ga = ga.trailing_zeros().unwrap_or(0);
    let tz_gb = gb.trailing_zeros().unwrap_or(0);
    assert_eq!(
        super::hgcd::gcd_odd_biguint_hgcd(
            &ga >> tz_ga,
            &gb >> tz_gb,
            tz_ga.min(tz_gb),
            &mut scratch,
        ),
        shared
    );
    let mut fixed = super::FixedDenomGcd::new(&gb);
    assert_eq!(fixed.gcd(&ga), shared);
}

#[test]
fn hgcd_end_to_end_above_threshold_fib_coprime_and_shared_factor() {
    let one = num_bigint::BigUint::one();
    let mut scratch = rational::GcdScratch::new();
    let threshold = super::hgcd::HGCD_THRESHOLD;
    assert_eq!(threshold, 262_144);

    // 1. Odd Fibonacci pair > HGCD_THRESHOLD bits (384001 % 3 == 1 => both F(384001), F(384002) odd).
    let (f0, f1) = fib_pair(384_001);
    assert_eq!(f0.trailing_zeros(), Some(0));
    assert_eq!(f1.trailing_zeros(), Some(0));
    assert!(f0.bits() > threshold && f1.bits() > threshold);
    assert_eq!(
        super::hgcd::gcd_odd_biguint_hgcd(f0.clone(), f1.clone(), 0, &mut scratch),
        one
    );
    assert_eq!(
        super::gcd_biguint_ref_with_scratch(&f0, &f1, &mut scratch),
        one
    );
    let mut fixed_fib = super::FixedDenomGcd::new(&f1);
    assert_eq!(fixed_fib.gcd(&f0), one);
    assert_eq!(fixed_fib.gcd(&(&one << 130_u32)), one);

    // 2. Coprime large-difference odd pair > HGCD_THRESHOLD bits: 3^168000 and 5^114680 (~266,270 bits).
    let cp_a = num_bigint::BigUint::from(3_u64).pow(168_000);
    let cp_b = num_bigint::BigUint::from(5_u64).pow(114_680);
    assert_eq!(cp_a.trailing_zeros(), Some(0));
    assert_eq!(cp_b.trailing_zeros(), Some(0));
    assert!(cp_a.bits() > threshold && cp_b.bits() > threshold);
    let cp_diff = if cp_a >= cp_b {
        &cp_a - &cp_b
    } else {
        &cp_b - &cp_a
    };
    assert!(cp_diff.bits() > threshold / 2);
    assert_eq!(
        super::hgcd::gcd_odd_biguint_hgcd(cp_a.clone(), cp_b.clone(), 0, &mut scratch),
        one
    );
    assert_eq!(
        super::gcd_biguint_ref_with_scratch(&cp_a, &cp_b, &mut scratch),
        one
    );
    let mut fixed_cp = super::FixedDenomGcd::new(&cp_b);
    assert_eq!(fixed_cp.gcd(&cp_a), one);

    // 3. Shared-factor odd pair > HGCD_THRESHOLD bits: g * p, g * q (~269,600 bits each).
    let (p, q) = fib_pair(204_001);
    let shared = (&one << 128_000_u32) + 123_456_789_u64;
    let ga = &p * &shared;
    let gb = &q * &shared;
    assert_eq!(ga.trailing_zeros(), Some(0));
    assert_eq!(gb.trailing_zeros(), Some(0));
    assert!(ga.bits() > threshold && gb.bits() > threshold);
    assert_eq!(
        super::hgcd::gcd_odd_biguint_hgcd(ga.clone(), gb.clone(), 0, &mut scratch),
        shared
    );
    assert_eq!(
        super::gcd_biguint_ref_with_scratch(&ga, &gb, &mut scratch),
        shared
    );
    let mut fixed_shared = super::FixedDenomGcd::new(&gb);
    assert_eq!(fixed_shared.gcd(&ga), shared);
    // Exercises the `a_odd.is_one()` short-circuit against a > HGCD_THRESHOLD cached denom.
    assert_eq!(fixed_shared.gcd(&(&one << 200_u32)), one);
}

#[test]
fn diff_exceeds_pow2_boundary_and_counterexample() {
    let one = num_bigint::BigUint::one();
    // Exact counterexample from review: p = 10, u = 1024, v = 511 => u - v = 513 (bits = 10, not > 10).
    let u = num_bigint::BigUint::from(1024_u64);
    let v = num_bigint::BigUint::from(511_u64);
    assert!(!super::hgcd::diff_exceeds_pow2(&u, &v, 10));
    assert!(!super::hgcd::diff_exceeds_pow2(
        &num_bigint::BigUint::from(1024_u64),
        &num_bigint::BigUint::from(1_u64),
        10
    ));
    assert!(super::hgcd::diff_exceeds_pow2(
        &num_bigint::BigUint::from(1024_u64),
        &num_bigint::BigUint::from(0_u64),
        10
    ));

    for p in [0_u64, 1, 2, 10] {
        let pow = &one << p;
        let sat_sub_one = |x: &num_bigint::BigUint| {
            if x > &one {
                x - &one
            } else {
                num_bigint::BigUint::zero()
            }
        };
        let half = &pow >> 1_u32;
        let dbl = &pow << 1_u32;
        let candidates: Vec<num_bigint::BigUint> = vec![
            num_bigint::BigUint::zero(),
            one.clone(),
            sat_sub_one(&half),
            half.clone(),
            half + &one,
            sat_sub_one(&pow),
            pow.clone(),
            &pow + &one,
            sat_sub_one(&dbl),
            dbl.clone(),
            dbl + &one,
            &pow << 2_u32,
        ];
        for cu in &candidates {
            for cv in &candidates {
                let expected = cu > cv && (cu - cv).bits() > p;
                assert_eq!(
                    super::hgcd::diff_exceeds_pow2(cu, cv, p),
                    expected,
                    "p={p}, u={cu}, v={cv}"
                );
            }
        }
    }

    // Large bit widths near p = 1000.
    let p = 1000_u64;
    let p2 = &one << p;
    assert!(!super::hgcd::diff_exceeds_pow2(
        &p2,
        &((&one << (p - 1)) - &one),
        p
    ));
    assert!(!super::hgcd::diff_exceeds_pow2(&p2, &p2, p));
    assert!(super::hgcd::diff_exceeds_pow2(
        &(&p2 << 1_u32),
        &(&p2 - &one),
        p
    ));
    assert!(super::hgcd::diff_exceeds_pow2(&(&p2 << 1_u32), &p2, p));
}

#[test]
fn hgcd_direct_invariants_base_adjust_inv_and_edge_branches() {
    let one = num_bigint::BigUint::one();
    let zero = num_bigint::BigUint::zero();

    // HgcdMatrix identity, step_q, step_q_minus_one_swap, and mul.
    let mut m_odd = super::hgcd::HgcdMatrix::identity();
    assert!(m_odd.is_identity());
    m_odd.step_q(&num_bigint::BigUint::from(3_u64));
    assert!(!m_odd.is_identity());
    assert!(!m_odd.even);
    assert_eq!(m_odd.m00, num_bigint::BigUint::from(3_u64));
    assert_eq!(m_odd.m01, one);
    assert_eq!(m_odd.m10, one);
    assert_eq!(m_odd.m11, zero);

    let mut m_even = m_odd.clone();
    m_even.step_q(&num_bigint::BigUint::from(2_u64));
    assert!(m_even.even);
    assert_eq!(&m_even.m00 * &m_even.m11, &m_even.m01 * &m_even.m10 + &one);
    let mut m_swap = m_even.clone();
    m_swap.step_q_minus_one_swap(&num_bigint::BigUint::from(4_u64));
    assert_eq!(m_swap.even, m_even.even);
    assert_eq!(&m_swap.m00 * &m_swap.m11, &m_swap.m01 * &m_swap.m10 + &one);
    let prod = m_odd.mul(&m_even);
    assert_eq!(prod.even, m_odd.even == m_even.even);
    assert_eq!(
        m_odd.mul(&super::hgcd::HgcdMatrix::identity()).m00,
        m_odd.m00
    );
    assert_eq!(
        super::hgcd::HgcdMatrix::identity().mul(&m_odd).m00,
        m_odd.m00
    );

    let mut hs = super::hgcd::HgcdScratch::new();
    let mut low_buf = Vec::new();
    // adjust_inv acceptance and rejection paths (underflow for both parities and u < v).
    let p = 8_u64;
    let shift_a = num_bigint::BigUint::from(100_u64);
    let shift_b = num_bigint::BigUint::from(30_u64);
    let m_q3 = {
        let mut m = super::hgcd::HgcdMatrix::identity();
        m.step_q(&num_bigint::BigUint::from(3_u64));
        m
    };
    // M = [[3, 1], [1, 0]], even = false. M^{-1} = [[0, 1], [1, -3]].
    // Valid: a = 100 << 8 | 5, b = 30 << 8 | 200 => a1=100, b1=30, c=30, d=10.
    let a_ok = (&shift_a << p) + 5_u64;
    let b_ok = (&shift_b << p) + 200_u64;
    let (u_ok, v_ok, swapped_ok) = super::hgcd::adjust_inv(
        &m_q3,
        &a_ok,
        &b_ok,
        num_bigint::BigUint::from(30_u64),
        num_bigint::BigUint::from(10_u64),
        p,
        &mut low_buf,
    )
    .expect("valid adjust_inv for even=false");
    assert!(!swapped_ok);
    assert_eq!(&m_q3.m00 * &u_ok + &m_q3.m01 * &v_ok, a_ok);
    assert_eq!(&m_q3.m10 * &u_ok + &m_q3.m11 * &v_ok, b_ok);
    assert!(u_ok >= v_ok);
    // Reject even=false underflow on v: c=1, d=0, a0=10, b0=100 => d_hi + 1*a0 < 3*b0.
    assert!(
        super::hgcd::adjust_inv(
            &m_q3,
            &((&one << p) + 10_u64),
            &num_bigint::BigUint::from(100_u64),
            one.clone(),
            zero.clone(),
            p,
            &mut low_buf,
        )
        .is_none()
    );
    // Reject even=false underflow on u: m = [[10, 7], [3, 2]] (det = -1) with c=0, d=0, a0=20, b0=5
    // => u = 7*5 - 2*20 = -5 < 0.
    let mut m_odd_u = m_q3.clone();
    m_odd_u.step_q(&num_bigint::BigUint::from(2_u64));
    m_odd_u.step_q(&one);
    assert!(!m_odd_u.even);
    assert!(
        super::hgcd::adjust_inv(
            &m_odd_u,
            &num_bigint::BigUint::from(20_u64),
            &num_bigint::BigUint::from(5_u64),
            zero.clone(),
            zero.clone(),
            p,
            &mut low_buf,
        )
        .is_none()
    );
    // Swap even=false u < v: m = [[1, 1], [1, 0]] with c=0, d=2, a0=10, b0=200 => raw u=200, v=322 => (322, 200, true).
    let mut m_q1 = super::hgcd::HgcdMatrix::identity();
    m_q1.step_q(&one);
    let (u_sw, v_sw, sw_flag) = super::hgcd::adjust_inv(
        &m_q1,
        &num_bigint::BigUint::from(10_u64),
        &((&one << p) + 200_u64),
        zero.clone(),
        num_bigint::BigUint::from(2_u64),
        p,
        &mut low_buf,
    )
    .expect("even=false u < v should return swapped pair");
    assert!(sw_flag);
    assert_eq!(u_sw, num_bigint::BigUint::from(322_u64));
    assert_eq!(v_sw, num_bigint::BigUint::from(200_u64));
    // Even matrix M = [[5, 2], [2, 1]] (det = +1).
    let mut m_e = super::hgcd::HgcdMatrix::identity();
    m_e.step_q(&num_bigint::BigUint::from(2_u64));
    m_e.step_q(&num_bigint::BigUint::from(2_u64));
    assert!(m_e.even);
    // Reject even=true underflow on u: c=0, d=1, a0=1, b0=100 => u = 0 + 1*1 - 2*100 < 0.
    assert!(
        super::hgcd::adjust_inv(
            &m_e,
            &one,
            &num_bigint::BigUint::from(100_u64),
            zero.clone(),
            one.clone(),
            p,
            &mut low_buf,
        )
        .is_none()
    );
    // Reject even=true underflow on v: c=1, d=0, a0=100, b0=1 => v = 0 + 5*1 - 2*100 < 0.
    assert!(
        super::hgcd::adjust_inv(
            &m_e,
            &num_bigint::BigUint::from(100_u64),
            &one,
            one.clone(),
            zero.clone(),
            p,
            &mut low_buf,
        )
        .is_none()
    );
    // Swap even=true u < v: c=0, d=2, a0=1, b0=0 => raw u=1, v=510 => (510, 1, true).
    let (ue_sw, ve_sw, swe_flag) = super::hgcd::adjust_inv(
        &m_e,
        &one,
        &zero,
        zero.clone(),
        num_bigint::BigUint::from(2_u64),
        p,
        &mut low_buf,
    )
    .expect("even=true u < v should return swapped pair");
    assert!(swe_flag);
    assert_eq!(ue_sw, num_bigint::BigUint::from(510_u64));
    assert_eq!(ve_sw, one);

    // Direct hgcd_base tests including step_q_minus_one_swap.
    let (fb0, fb1) = fib_pair(2800);
    let stop_fb = fb1.bits().div_ceil(2);
    let (bu, bv, bm) = super::hgcd::hgcd_base(&fb1, &fb0, stop_fb, &mut hs);
    assert!(!bm.is_identity());
    assert_hgcd_invariants(&fb1, &fb0, &bu, &bv, &bm);

    // Construct a pair forcing hgcd_base directly into step_q_minus_one_swap (q = 3, r.bits <= stop).
    let base_v = (&one << 1100_u32) + 7_u64;
    let base_u = &base_v * 3_u64 + 5_u64;
    let (su, sv, sm) = super::hgcd::hgcd_base(&base_u, &base_v, 1024, &mut hs);
    assert_eq!(sm.m00, one);
    assert_eq!(sm.m01, num_bigint::BigUint::from(2_u64));
    assert_eq!(sm.m10, zero);
    assert_eq!(sm.m11, one);
    assert!(sm.even);
    assert_hgcd_invariants(&base_u, &base_v, &su, &sv, &sm);

    // Direct hgcd_inner tests above HGCD_BASE_BITS.
    // 1. a == b returns None.
    let eq_val = (&one << (super::hgcd::HGCD_BASE_BITS + 100)) + 17_u64;
    assert!(
        super::hgcd::hgcd_inner(&eq_val, &eq_val, super::hgcd::MatrixMode::Need, &mut hs).is_none()
    );

    // 2. Deterministic Fibonacci pairs spanning single- and multi-level recursion.
    let mut saw_odd_parity = false;
    for steps in [3200_usize, 4500, 6000, 9000, 18000] {
        let (f_lo, f_hi) = fib_pair(steps);
        let (u, v, mat) =
            super::hgcd::hgcd_inner(&f_hi, &f_lo, super::hgcd::MatrixMode::Need, &mut hs)
                .expect("fibonacci pair must make progress");
        let m = mat.expect("Need mode must return matrix");
        assert!(!m.is_identity());
        assert_hgcd_invariants(&f_hi, &f_lo, &u, &v, &m);
        if !m.even {
            saw_odd_parity = true;
        }
        let disc = super::hgcd::hgcd_inner(&f_hi, &f_lo, super::hgcd::MatrixMode::Discard, &mut hs)
            .expect("Discard mode must match Need progress");
        assert!(disc.2.is_none());
        assert_eq!(disc.0, u);
        assert_eq!(disc.1, v);
    }
    assert!(
        saw_odd_parity,
        "expected at least one Fibonacci run with even=false"
    );

    // 3. Direct hgcd_inner hitting step_q_minus_one_swap (r.bits <= p, b1.bits <= p1).
    let sw_b = (&one << 4300_u32) + 19_u64;
    let sw_q = &one << 4200_u32;
    let sw_a = &sw_b * &sw_q + 3_u64;
    assert!(sw_a.bits() > super::hgcd::HGCD_BASE_BITS);
    let (su, sv, smat) =
        super::hgcd::hgcd_inner(&sw_a, &sw_b, super::hgcd::MatrixMode::Need, &mut hs)
            .expect("step_q_minus_one_swap case must progress");
    let sm = smat.expect("Need mode must return matrix");
    assert_eq!(sm.m00, one);
    assert_eq!(sm.m01, sw_q - &one);
    assert_eq!(sm.m10, zero);
    assert_eq!(sm.m11, one);
    assert!(sm.even);
    assert_hgcd_invariants(&sw_a, &sw_b, &su, &sv, &sm);

    // 4. Direct hgcd_inner hitting single step_q with even == false (r.bits > p).
    let op_b = (&one << 4300_u32) + (&one << 40_u32);
    let op_q = (&one << 4200_u32) + &one;
    let op_a = &op_b * &op_q + ((&one << 4270_u32) + 11_u64);
    assert!(op_a.bits() > super::hgcd::HGCD_BASE_BITS);
    let (ou, ov, omat) =
        super::hgcd::hgcd_inner(&op_a, &op_b, super::hgcd::MatrixMode::Need, &mut hs)
            .expect("odd-parity step_q case must progress");
    let om = omat.expect("Need mode must return matrix");
    assert!(!om.even);
    assert_hgcd_invariants(&op_a, &op_b, &ou, &ov, &om);
}

#[test]
fn div_rem_small_matches_exact_quotient_and_remainder_across_bit_gaps() {
    let one = num_bigint::BigUint::one();
    for v_bits in [1_u32, 2, 31, 32, 33, 64, 128, 1024] {
        let v_bases = [
            &one << (v_bits - 1),
            (&one << v_bits) - &one,
            (&one << (v_bits - 1)) | num_bigint::BigUint::from(17_u64),
        ];
        for v in &v_bases {
            if v.is_zero() {
                continue;
            }
            for gap in 0_u32..=8 {
                let u_lo = if gap == 0 {
                    v.clone()
                } else {
                    &one << (v_bits + gap - 1)
                };
                let u_hi = (&one << (v_bits + gap)) - &one;
                let u_mid = (&u_lo + &u_hi) >> 1_u32;
                for u in [&u_lo, &u_mid, &u_hi] {
                    if u < v {
                        continue;
                    }
                    let (q, r) = super::hgcd::div_rem_small(u, v);
                    assert_eq!(&q * v + &r, *u, "v_bits={v_bits}, gap={gap}");
                    assert!(r < *v, "v_bits={v_bits}, gap={gap}");
                    assert_eq!(q, u / v, "v_bits={v_bits}, gap={gap}");
                }
            }
            // Exact multiples around gap == 1..=4 boundaries.
            for mult in 1_u64..=35 {
                let u = v * mult;
                let (q, r) = super::hgcd::div_rem_small(&u, v);
                assert_eq!(q, num_bigint::BigUint::from(mult));
                assert!(r.is_zero());
                if mult > 1 {
                    let u_m1 = &u - &one;
                    let (qm, rm) = super::hgcd::div_rem_small(&u_m1, v);
                    assert_eq!(qm, num_bigint::BigUint::from(mult - 1));
                    assert_eq!(rm, v - &one);
                }
            }
        }
    }
}

#[test]
fn limb_helpers_handle_equal_products_and_full_zero_low_limbs() {
    let mut out = vec![42_u64];
    let x = [0x1122_3344_5566_7788_u64, 0x99aa_bbcc_ddee_ff00_u64];
    super::fused_sub_mul_limbs(&x, 17, &x, 17, &mut out);
    assert!(out.is_empty());

    // Cross-limb borrow propagation where high product wins by a carry.
    let a = [0_u64, 1];
    let b = [1_u64, 0];
    super::fused_sub_mul_limbs(&a, 2, &b, 3, &mut out);
    assert_eq!(out, vec![u64::MAX - 2, 1]);

    let mut aligned = vec![0_u64, 0, 5, 1];
    super::strip_trailing_zeros_limbs(&mut aligned);
    assert_eq!(aligned, vec![5, 1]);

    let mut unaligned = vec![0_u64, 1_u64 << 7, 3];
    super::strip_trailing_zeros_limbs(&mut unaligned);
    assert_eq!(unaligned, vec![1_u64 | (3_u64 << 57)]);

    let mut all_zero = vec![0_u64, 0];
    super::strip_trailing_zeros_limbs(&mut all_zero);
    assert!(all_zero.is_empty());

    // Check `fused_add_mul_limbs` carry propagation across full u64 words.
    super::fused_add_mul_limbs(&[u64::MAX, u64::MAX], u64::MAX, &[1, 0], 1, &mut out);
    assert_eq!(out, vec![2, u64::MAX, u64::MAX - 1]);
}

#[test]
fn fixed_denom_gcd_matches_ref_across_edge_cases_and_wide_gaps() {
    let one = num_bigint::BigUint::one();
    let zero = num_bigint::BigUint::zero();
    let denoms = [
        zero.clone(),
        one.clone(),
        num_bigint::BigUint::from(16_u64),
        &one << 130_u32,
        ((&one << 200_u32) + 17_u64) * 3_u64,
        ((&one << 300_u32) + 123_456_789_u64) << 73_u32,
        ((&one << 1024_u32) - 1_u64) * 7_u64,
        ((&one << 3000_u32) + 17_u64) * 11_u64,
        ((&one << 4096_u32) - 3_u64) << 41_u32,
        ((&one << 33000_u32) + 19_u64) * 7_u64,
    ];
    let nums = [
        zero,
        one.clone(),
        num_bigint::BigUint::from(3_u64),
        num_bigint::BigUint::from(24_u64),
        &one << 12_u32,
        &one << 130_u32,
        &one << 350_u32,
        ((&one << 300_u32) + 123_456_789_u64) * 5_u64,
        ((&one << 1024_u32) - 1_u64) * 21_u64,
        ((&one << 3000_u32) + 17_u64) * 13_u64,
        ((&one << 4096_u32) - 3_u64) << 19_u32,
        ((&one << 33000_u32) + 19_u64) * 11_u64,
    ];
    for den in &denoms {
        let mut fixed = super::FixedDenomGcd::new(den);
        assert_eq!(fixed.denom(), den);
        for num in &nums {
            assert_eq!(
                fixed.gcd(num),
                euclid_biguint(num, den),
                "num={num}, den={den}"
            );
        }
    }
    // Confirm one fast path returns 1 without loading scratch limbs.
    let mut scratch = super::GcdScratch::new();
    let huge = (&one << 1000_u32) + 13_u64;
    assert_eq!(
        super::gcd_biguint_ref_with_scratch(&huge, &one, &mut scratch),
        one
    );
    assert_eq!(
        super::gcd_biguint_ref_with_scratch(&one, &huge, &mut scratch),
        one
    );
    assert!(scratch.a.is_empty());
    assert!(scratch.b.is_empty());
}

proptest! {
    #[test]
    fn prop_hgcd_inner_preserves_unimodular_invariants_above_base_bits(
        extra_limbs in 1_usize..48,
        gap_bits in 0_u64..1200,
        limbs_hi in prop::collection::vec(any::<u64>(), 129..180),
        limbs_lo in prop::collection::vec(any::<u64>(), 129..180),
        perturb in any::<u64>(),
    ) {
        let one = num_bigint::BigUint::one();
        let mut a = words_to_biguint(&limbs_hi);
        let top_bit = super::hgcd::HGCD_BASE_BITS + u64::try_from(extra_limbs).unwrap_or(1) * 16;
        if a.bits() <= super::hgcd::HGCD_BASE_BITS {
            a |= &one << top_bit;
        }
        let mut b = words_to_biguint(&limbs_lo);
        let a_bits = a.bits();
        if b.bits() > a_bits {
            b >>= b.bits() - a_bits;
        }
        if gap_bits > 0 && b.bits() > gap_bits + 1 {
            b >>= gap_bits;
        }
        if b.is_zero() {
            b = (&one << (a_bits / 2 + 1)) + (perturb | 1);
        }
        if a < b {
            std::mem::swap(&mut a, &mut b);
        }
        let mut hs = super::hgcd::HgcdScratch::new();
        if let Some((u, v, mat)) = super::hgcd::hgcd_inner(&a, &b, super::hgcd::MatrixMode::Need, &mut hs) {
            let m = mat.expect("Need mode must return matrix");
            prop_assert!(!m.is_identity());
            assert_hgcd_invariants(&a, &b, &u, &v, &m);
            let disc = super::hgcd::hgcd_inner(&a, &b, super::hgcd::MatrixMode::Discard, &mut hs);
            prop_assert!(disc.is_some());
            if let Some((du, dv, dmat)) = disc {
                prop_assert!(dmat.is_none());
                prop_assert_eq!(du, u);
                prop_assert_eq!(dv, v);
            }
        } else {
            let disc = super::hgcd::hgcd_inner(&a, &b, super::hgcd::MatrixMode::Discard, &mut hs);
            prop_assert!(disc.is_none());
        }
    }

    #[test]
    fn prop_gcd_u128_lehmer_and_hgcd_agree_with_euclidean(
        limbs_a in prop::collection::vec(any::<u64>(), 0..160),
        limbs_b in prop::collection::vec(any::<u64>(), 0..160),
        limbs_g in prop::collection::vec(any::<u64>(), 0..64),
        neg_a in any::<bool>(),
        neg_b in any::<bool>(),
    ) {
        let ua = words_to_biguint(&limbs_a);
        let ub = words_to_biguint(&limbs_b);
        let ug = words_to_biguint(&limbs_g);
        let mul_g = if ug.is_zero() { num_bigint::BigUint::one() } else { ug };
        let sign_a = if neg_a { num_bigint::Sign::Minus } else { num_bigint::Sign::Plus };
        let sign_b = if neg_b { num_bigint::Sign::Minus } else { num_bigint::Sign::Plus };
        let a = num_bigint::BigInt::from_biguint(sign_a, &ua * &mul_g);
        let b = num_bigint::BigInt::from_biguint(sign_b, &ub * &mul_g);
        let expected_u = euclid_biguint(a.magnitude(), b.magnitude());
        let expected = num_bigint::BigInt::from_biguint(num_bigint::Sign::Plus, expected_u.clone());
        let got = rational::Rational::gcd(a.clone(), b.clone());
        let mut scratch = super::GcdScratch::new();
        let got_scratch = super::gcd_biguint_ref_with_scratch(
            a.magnitude(),
            b.magnitude(),
            &mut scratch,
        );
        let mut fixed = super::FixedDenomGcd::new(b.magnitude());
        let got_fixed = fixed.gcd(a.magnitude());
        let got_int = crate::integer::gcd_bigint(&a, &b);
        prop_assert_eq!(&got, &expected);
        prop_assert_eq!(&got_scratch, &expected_u);
        prop_assert_eq!(&got_fixed, &expected_u);
        prop_assert_eq!(&got_int, &expected);
        if !a.is_zero() && !b.is_zero() {
            let tza = a.magnitude().trailing_zeros().unwrap_or(0);
            let tzb = b.magnitude().trailing_zeros().unwrap_or(0);
            let got_hgcd = super::hgcd::gcd_odd_biguint_hgcd(
                a.magnitude() >> tza,
                b.magnitude() >> tzb,
                tza.min(tzb),
                &mut scratch,
            );
            prop_assert_eq!(&got_hgcd, &expected_u);
        }
    }
}
