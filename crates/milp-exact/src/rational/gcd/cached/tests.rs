use num_traits::{One as _, Zero as _};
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

fn oracle_reduce(
    n: &num_bigint::BigUint,
    d: &num_bigint::BigUint,
) -> (num_bigint::BigUint, num_bigint::BigUint) {
    let g = euclid(n, d);
    (n / &g, d / &g)
}

fn from_words(ws: &[u64]) -> num_bigint::BigUint {
    ws.iter()
        .rev()
        .fold(num_bigint::BigUint::zero(), |acc, &w| {
            (acc << 64_u32) | num_bigint::BigUint::from(w)
        })
}

#[test]
fn cached_factor_tracks_exact_divisors_small_index_shifts_and_misses() {
    let one = num_bigint::BigUint::one();
    let base_a = (&one << 300_u32) + 12_345_u64;
    let base_b = (&one << 290_u32) + 98_765_u64;
    // Construct a denominator with two large prime-like factors and small index multipliers.
    let f1 = (&base_a * 3_u64) * 5_u64 * 17_u64;
    let f2 = (&base_b * 7_u64) * 11_u64;
    let denom = &f1 * &f2;

    let sequence = [
        // Seed cache with a large factor `f1`.
        &f1 * 13_u64,
        // Exact multiple of cached factor (`r == 0`, `g_rem == 1`).
        &f1 * 19_u64,
        // Exact multiple with extra factor dividing cofactor (`r == 0`, `g_rem == 7`).
        &f1 * 7_u64 * 23_u64,
        // Small-index drop (`r > 0`, `e == 17`, `g_rem == 1`).
        (&base_a * 3_u64 * 5_u64) * 29_u64,
        // Small-index drop with `k == 0` (`n < factor`).
        (&base_a * 3_u64) * 2_u64,
        // Small-index drop with `g_rem > 1` (`e == 3`, `g_rem == 11`).
        (&base_a * 11_u64) * 31_u64,
        // Coprime numerator (`miss`, clears cache).
        num_bigint::BigUint::from(999_983_u64),
        // Re-seed with large factor `f2`.
        &f2 * 101_u64,
        // Exact hit `n == denom`.
        denom.clone(),
        // Small factor dropping cache below MIN_CACHED_FACTOR_BITS.
        &base_a * 2_u64,
        num_bigint::BigUint::from(77_u64),
        // Large miss jumping between completely disjoint large factors.
        &f1 * 37_u64,
        &f2 * 41_u64,
        // Factor `> 2^256` with `n < factor` and `r == 0` is impossible; test `n == factor`.
        f2.clone(),
        // `n` strictly smaller than `factor` sharing `(u, e)` with large `e` near 2^50.
        &f2 / 11_u64 * 3_u64,
    ];

    let mut fixed_pair = super::super::FixedDenomGcd::new(&denom);
    let mut fixed_gcd = super::super::FixedDenomGcd::new(&denom);
    for (idx, n) in sequence.iter().enumerate() {
        let want_g = euclid(n, &denom);
        let want_pair = oracle_reduce(n, &denom);
        assert_eq!(fixed_pair.reduce_pair(n.clone()), want_pair, "pair[{idx}]");
        assert_eq!(fixed_gcd.gcd(n), want_g, "gcd[{idx}]");
    }

    // Exercise `gcd` when cache drops below threshold via `e` (factor >= 256 bits, factor / e < 256 bits).
    let near_thresh = (&one << 249_u32) + 19_u64;
    let small_e = 1_000_003_u64;
    let big_factor = &near_thresh * small_e;
    let big_cof = (&one << 150_u32) + 3_u64;
    let d_thresh = &big_factor * &big_cof;
    let mut fg_pair = super::super::FixedDenomGcd::new(&d_thresh);
    let mut fg_gcd = super::super::FixedDenomGcd::new(&d_thresh);
    for n in [
        &big_factor * 2_u64,
        &near_thresh * 3_u64,
        &near_thresh * 5_u64,
        &big_factor * 7_u64,
    ] {
        assert_eq!(fg_pair.reduce_pair(n.clone()), oracle_reduce(&n, &d_thresh));
        assert_eq!(fg_gcd.gcd(&n), euclid(&n, &d_thresh));
    }
}

fn check_div_rem_factor(factor: &num_bigint::BigUint, n: &num_bigint::BigUint) {
    let Some(cf) =
        super::CachedFactor::from_factor_and_cofactor(factor.clone(), num_bigint::BigUint::one())
    else {
        return;
    };
    let mut scratch = super::super::GcdScratch::new();
    let got = cf.div_rem_factor(n, &mut scratch);
    assert_eq!(got, (n / factor, n % factor), "n={n} factor={factor}");
    // Stale scratch contents must not leak into a second, shorter division.
    let small = n >> 64_u32;
    assert_eq!(
        cf.div_rem_factor(&small, &mut scratch),
        (&small / factor, &small % factor)
    );
}

#[test]
fn div_rem_factor_matches_biguint_across_factor_widths() {
    let one = num_bigint::BigUint::one();
    // 4 and 7 limbs run one borrow chain; 8, 9, 48, and 185 limbs split it.
    for bits in [256_u32, 448, 511, 512, 576, 3_071, 11_800] {
        let all_ones = (&one << bits) - 1_u64;
        let sparse = (&one << bits) + 1_u64;
        let mixed = from_words(&[0x8000_0000_0000_0001; 200]) >> (200 * 64 - bits as usize - 1);
        for factor in [&all_ones, &sparse, &mixed] {
            let max_k = (&one << (bits + 64)) - 1_u64;
            for n in [
                factor - 1_u64,
                factor.clone(),
                factor + 1_u64,
                factor * 2_u64,
                factor * 3_u64 - 1_u64,
                factor * &max_k,
                factor * &max_k + (factor - 1_u64),
                factor * factor + 12_345_u64,
                (&one << (2 * bits + 129)) - 1_u64,
            ] {
                check_div_rem_factor(factor, &n);
            }
        }
    }
}

proptest! {
    #[test]
    fn prop_div_rem_factor_matches_biguint(
        factor_w in prop::collection::vec(any::<u64>(), 4..48),
        n_w in prop::collection::vec(any::<u64>(), 0..96),
        saturate in any::<bool>(),
    ) {
        let one = num_bigint::BigUint::one();
        let mut factor = from_words(&factor_w) | (&one << 256_u32);
        if saturate {
            factor = (&one << factor.bits()) - 1_u64;
        }
        let n = from_words(&n_w);
        check_div_rem_factor(&factor, &n);
        check_div_rem_factor(&factor, &(&n * &factor));
        check_div_rem_factor(&factor, &(&n * &factor + (&factor - 1_u64)));
    }

    #[test]
    fn prop_cached_factor_sequence_matches_euclidean_oracle(
        base_w in prop::collection::vec(any::<u64>(), 5..12),
        cof_w in prop::collection::vec(any::<u64>(), 1..10),
        steps in prop::collection::vec((1_u64..1_000_000, 1_u64..1_000_000, 0_u8..5), 1..20),
    ) {
        let base = from_words(&base_w) | (num_bigint::BigUint::one() << 260_u32);
        let extra_a = 17_u64 * 19_u64 * 23_u64;
        let extra_b = 29_u64 * 31_u64;
        let f_seed = &base * extra_a;
        let cof = (from_words(&cof_w).max(num_bigint::BigUint::one())) * extra_b;
        let denom = &f_seed * &cof;

        let mut fixed_pair = super::super::FixedDenomGcd::new(&denom);
        let mut fixed_gcd = super::super::FixedDenomGcd::new(&denom);

        for (p, q, mode) in steps {
            let n = match mode {
                0 => &f_seed * p,
                1 => (&base * (p % 100 + 1)) * (if q & 1 == 0 { extra_a } else { extra_b }),
                2 => (&base * (p % 50 + 1)) * (extra_a / 17),
                3 => (&base * (q % 1000 + 1)) * 19_u64,
                _ => (&cof * p) + q,
            };
            if n.is_zero() {
                continue;
            }
            prop_assert_eq!(fixed_pair.reduce_pair(n.clone()), oracle_reduce(&n, &denom));
            prop_assert_eq!(fixed_gcd.gcd(&n), euclid(&n, &denom));
        }
    }
}
