use num_traits::{One as _, Signed as _, Zero as _};
use proptest::prelude::*;

fn euclid(a: &num_bigint::BigUint, b: &num_bigint::BigUint) -> num_bigint::BigUint {
    let mut x = a.clone();
    let mut y = b.clone();
    while !y.is_zero() {
        let r = &x % &y;
        x = y;
        y = r;
    }
    x
}

fn from_words(ws: &[u64]) -> num_bigint::BigUint {
    ws.iter()
        .rev()
        .fold(num_bigint::BigUint::zero(), |acc, &w| {
            (acc << 64_u32) | num_bigint::BigUint::from(w)
        })
}

fn fib(n: usize) -> (num_bigint::BigUint, num_bigint::BigUint) {
    let mut a = num_bigint::BigUint::zero();
    let mut b = num_bigint::BigUint::one();
    for _ in 0..n {
        let next = &a + &b;
        a = b;
        b = next;
    }
    (b, a)
}

/// Magnitudes of both rows of `m` applied to `(a, b)`, in signed arithmetic.
fn rows_oracle(
    a: &num_bigint::BigUint,
    b: &num_bigint::BigUint,
    m: super::super::LehmerMatrix,
) -> (num_bigint::BigUint, num_bigint::BigUint) {
    let ai = num_bigint::BigInt::from(a.clone());
    let bi = num_bigint::BigInt::from(b.clone());
    let row = |x: u64, y: u64| {
        (&ai * num_bigint::BigInt::from(x) - &bi * num_bigint::BigInt::from(y))
            .abs()
            .magnitude()
            .clone()
    };
    (row(m.a, m.b), row(m.c, m.d))
}

fn combine(
    a: &num_bigint::BigUint,
    b: &num_bigint::BigUint,
    m: super::super::LehmerMatrix,
    stale: usize,
) -> (num_bigint::BigUint, num_bigint::BigUint) {
    let a_l = a.to_u64_digits();
    let b_l = b.to_u64_digits();
    let mut na = vec![u64::MAX; stale];
    let mut nb = vec![u64::MAX; stale];
    let (la, lb) = super::super::combine::lehmer_combine_pair(&a_l, &b_l, m, &mut na, &mut nb);
    (
        from_words(na.get(..la).unwrap_or(&[])),
        from_words(nb.get(..lb).unwrap_or(&[])),
    )
}

/// Checks the half-word matrix for `a >= b`: cofactors below `2^62`, `det = +/-1`, combined rows
/// equal to the signed oracle, and an unchanged GCD.
fn check_half(a: &num_bigint::BigUint, b: &num_bigint::BigUint) -> bool {
    let a_l = a.to_u64_digits();
    let b_l = b.to_u64_digits();
    let Some(m) = super::half_cofactors(&a_l, &b_l, a.bits()) else {
        return false;
    };
    assert!((m.a | m.b | m.c | m.d) < super::COFACTOR_LIMIT, "{m:?}");
    let det = i128::from(m.a) * i128::from(m.d) - i128::from(m.b) * i128::from(m.c);
    assert_eq!(det.abs(), 1, "{m:?}");
    let (na, nb) = combine(a, b, m, 0);
    assert_eq!((na.clone(), nb.clone()), rows_oracle(a, b, m));
    assert_eq!(euclid(&na, &nb), euclid(a, b));
    true
}

/// Single-word Euclid with the half-word stop rule in `u128`, forming cofactors only for kept steps.
fn euclid_u64_oracle(u: u64, v: u64, limit: u64) -> Option<super::super::LehmerMatrix> {
    let stop = u128::from(super::STAGE_STOP);
    let (mut u, mut v) = (u128::from(u), u128::from(v));
    let (mut a0, mut b0, mut a1, mut b1) = (1_u128, 0_u128, 0_u128, 1_u128);
    let mut steps = 0_u32;
    while v >= stop {
        let (q, r) = (u / v, u % v);
        if r < stop {
            break;
        }
        let (na, nb) = (a0 + q * a1, b0 + q * b1);
        // Same conservative `|` test as production, which is exact only for power-of-two limits.
        if (na | nb) >= u128::from(limit) {
            break;
        }
        (a0, b0, a1, b1, u, v) = (a1, b1, na, nb, v, r);
        steps += 1;
    }
    let word = |x: u128| u64::try_from(x).unwrap_or(u64::MAX);
    (steps > 0).then_some(super::super::LehmerMatrix {
        a: word(a0),
        b: word(b0),
        c: word(a1),
        d: word(b1),
        even: steps & 1 == 0,
    })
}

fn gcd_paths_match(a: &num_bigint::BigUint, b: &num_bigint::BigUint) {
    let expected = euclid(a, b);
    let mut scratch = super::super::GcdScratch::new();
    assert_eq!(
        super::super::gcd_biguint_ref_with_scratch(a, b, &mut scratch),
        expected
    );
    if !b.is_zero() {
        let mut fixed = super::super::FixedDenomGcd::new(b);
        assert_eq!(fixed.gcd(a), expected);
    }
}

#[test]
fn euclid_u64_matches_oracle_on_exit_steps_and_limits() {
    let stop = super::STAGE_STOP;
    // Exiting steps with quotients near `2^32` still form in-range cofactors.
    let (f1, f0) = fib(92);
    let (f1, f0) = (
        u64::try_from(f1).unwrap_or(0),
        u64::try_from(f0).unwrap_or(0),
    );
    let cases = [
        (u64::MAX, stop),
        (u64::MAX, stop + 1),
        (u64::MAX - 1, u64::MAX >> 31),
        (u64::MAX - stop, stop + 7),
        (u64::MAX, u64::MAX),
        (u64::MAX, u64::MAX - 1),
        (f1, f0),
        (1_483_340_746_209_466_571, 593_336_297_624_793_169),
    ];
    for (u, v) in cases {
        for limit in [u64::MAX, super::COFACTOR_LIMIT, 1_u64 << 20, 3, 2] {
            assert_eq!(
                super::euclid_u64(u, v, limit),
                euclid_u64_oracle(u, v, limit),
                "u={u} v={v} limit={limit}"
            );
        }
    }
}

#[test]
fn half_cofactors_reject_short_or_flat_pairs() {
    let one = num_bigint::BigUint::one();
    let a128 = (&one << 127_u32) | &one;
    let a_l = a128.to_u64_digits();
    assert!(super::half_cofactors(&a_l, &a_l, 128).is_none());
    // Equal leading words leave a zero first remainder, so no step survives the stop rule.
    let a = (&one << 300_u32) + 5_u32;
    let b = (&one << 300_u32) + 3_u32;
    assert!(super::half_cofactors(&a.to_u64_digits(), &b.to_u64_digits(), a.bits()).is_none());
    gcd_paths_match(&a, &b);
}

#[test]
fn half_cofactors_on_fibonacci_and_power_of_two_pairs() {
    // Consecutive Fibonacci numbers give all-one quotients, the slowest Euclid chain.
    for n in [190_usize, 191, 260, 700, 1500, 4000] {
        let (a, b) = fib(n);
        assert!(check_half(&a, &b), "fib {n}");
        gcd_paths_match(&a, &b);
    }
    let one = num_bigint::BigUint::one();
    for bits in [129_u32, 192, 193, 256, 1000, 4096] {
        let a = &one << bits;
        for b in [
            (&one << (bits - 1)) + 1_u32,
            (&one << bits) - 1_u32,
            (&one << (bits - 63)) * 3_u32 + 1_u32,
            (&one << (bits - 64)) * 5_u32 + 7_u32,
        ] {
            check_half(&a, &b);
            gcd_paths_match(&a, &b);
            gcd_paths_match(&(&a * 3_u32), &(&b * 3_u32));
        }
    }
}

#[test]
fn half_cofactors_across_two_stage_max_limbs_boundary() {
    let one = num_bigint::BigUint::one();
    for limbs in [256_usize, 257, 370] {
        let bits = u32::try_from(limbs * 64).unwrap_or(0);
        let a = (&one << (bits - 1)) | (&one << (bits - 17)) | &one;
        let b_near = (&a >> 1_u32) + (&one << (bits - 12)) + 3_u32;
        let b_close = (&a * 5_u32) / 8_u32 + 5_u32;
        for b in [b_near, b_close] {
            assert!(check_half(&a, &b), "limbs={limbs}");
            gcd_paths_match(&a, &b);
        }
        // Long unit-quotient Fibonacci pair straddling the 256-limb gate.
        let fib_n = limbs * 92;
        let (fa, fb) = fib(fib_n);
        assert!(check_half(&fa, &fb), "fib limbs={limbs}");
        gcd_paths_match(&fa, &fb);
    }
}

#[test]
fn combine_handles_negative_rows_unequal_lengths_and_stale_buffers() {
    let max = (1_u64 << 63) - 1;
    let ones = |n: usize| from_words(&vec![u64::MAX; n]);
    let cases = [
        (ones(6), ones(6)),
        (ones(7), ones(3)),
        (ones(2), ones(9)),
        (ones(5), num_bigint::BigUint::zero()),
        (num_bigint::BigUint::zero(), ones(4)),
        (num_bigint::BigUint::one() << 320_u32, ones(5)),
        (
            num_bigint::BigUint::zero(),
            num_bigint::BigUint::one() << 256_u32,
        ),
        (num_bigint::BigUint::zero(), num_bigint::BigUint::one()),
    ];
    for (a, b) in &cases {
        for even in [false, true] {
            for (ca, cb, cc, cd) in [(max, max, max, max), (1, max, max, 1), (max, 1, 1, max)] {
                let m = super::super::LehmerMatrix {
                    a: ca,
                    b: cb,
                    c: cc,
                    d: cd,
                    even,
                };
                assert_eq!(combine(a, b, m, 12), rows_oracle(a, b, m));
            }
        }
    }
}

proptest! {
    #[test]
    fn prop_euclid_u64_matches_oracle(
        x in any::<u64>(),
        y in any::<u64>(),
        shift in 0_u32..64,
        limit_bits in 1_u32..=64,
    ) {
        let (u, v) = (x.max(y >> shift), x.min(y >> shift));
        let limit = u64::MAX >> (64 - limit_bits);
        prop_assert_eq!(super::euclid_u64(u, v, limit), euclid_u64_oracle(u, v, limit));
    }

    #[test]
    fn prop_combine_matches_signed_oracle(
        a_w in prop::collection::vec(any::<u64>(), 0..12),
        b_w in prop::collection::vec(any::<u64>(), 0..12),
        cof in prop::array::uniform4(any::<u64>()),
        even in any::<bool>(),
        stale in 0_usize..16,
    ) {
        let a = from_words(&a_w);
        let b = from_words(&b_w);
        let m = super::super::LehmerMatrix {
            a: cof[0] >> 1,
            b: cof[1] >> 1,
            c: cof[2] >> 1,
            d: cof[3] >> 1,
            even,
        };
        prop_assert_eq!(combine(&a, &b, m, stale), rows_oracle(&a, &b, m));
    }

    #[test]
    fn prop_half_cofactors_unimodular_and_gcd_preserving(
        a_w in prop::collection::vec(any::<u64>(), 3..40),
        b_w in prop::collection::vec(any::<u64>(), 3..40),
        gap in 0_u64..=64,
        near in any::<bool>(),
        delta in any::<u64>(),
    ) {
        let mut a = from_words(&a_w) | (num_bigint::BigUint::one() << 129_u32);
        let target = a.bits().saturating_sub(gap).max(1);
        let mut b = if near {
            // Close operands force long runs of unit quotients.
            (&a >> gap) - (&a >> gap).min(num_bigint::BigUint::from(delta))
        } else {
            let raw = from_words(&b_w);
            let excess = raw.bits().saturating_sub(target);
            raw >> excess
        };
        if b.is_zero() {
            b = num_bigint::BigUint::from(delta | 1);
        }
        if a < b {
            std::mem::swap(&mut a, &mut b);
        }
        if a.bits() > 128 {
            check_half(&a, &b);
        }
        gcd_paths_match(&a, &b);
    }

    #[test]
    fn prop_gcd_with_shared_factor_and_exact_multiples(
        x_w in prop::collection::vec(any::<u64>(), 1..24),
        y_w in prop::collection::vec(any::<u64>(), 1..24),
        g_w in prop::collection::vec(any::<u64>(), 0..8),
        q in any::<u64>(),
        twos in 0_u32..130,
        fib_n in 0_usize..600,
    ) {
        let g = from_words(&g_w).max(num_bigint::BigUint::one()) << twos;
        let x = from_words(&x_w);
        let y = from_words(&y_w);
        gcd_paths_match(&(&x * &g), &(&y * &g));
        // Exact multiples drive a remainder to zero inside a reduction.
        gcd_paths_match(&(&x * q * &g), &(&x * &g));
        let (fa, fb) = fib(fib_n);
        gcd_paths_match(&(&fa * &g), &(&fb * &g));
    }
}
