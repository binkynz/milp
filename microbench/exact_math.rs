//! Criterion microbenchmarks for `milp-exact` core arithmetic kernels.
//!
//! Covers 384-bit [`milp_exact::wide::Wide`] arithmetic, 3,584-bit [`milp_exact::vast::Vast`]
//! arithmetic and Lehmer GCD, Jebelean Hensel exact division ([`milp_exact::integer::Divisor`],
//! [`milp_exact::integer::Division`]), sparse modular-LU Dixon p-adic linear system solving
//! ([`milp_exact::dixon::solve_i64_scaled`], [`milp_exact::dixon::solve_pair_i64_scaled`]), and
//! exact decimal parsing ([`milp_exact::decimal::Decimal`]).
//!
//! # References
//!
//! - John D. Dixon (1982), "Exact solution of linear equations using p-adic expansions",
//!   Numerische Mathematik 40(1):137-141.
//! - Tudor Jebelean (1993), "An algorithm for exact division", Journal of Symbolic Computation
//!   15(2):169-180.
//! - Derrick H. Lehmer (1938), "Euclid's algorithm for large numbers", The American Mathematical
//!   Monthly 45(4):227-233.

use std::hint::black_box;
use std::str::FromStr as _;

use criterion::{BatchSize, Criterion, criterion_group, criterion_main};
use num_bigint::BigInt;
use rand::Rng as _;
use rand::SeedableRng as _;
use rand_chacha::ChaCha8Rng;

use milp_exact::integer::{self, Integer as _};
use milp_exact::{decimal, dixon, vast, wide};

struct SparseBasisSystem {
    rows: Vec<Vec<(u32, i64)>>,
    primal_rhs: Vec<BigInt>,
    dual_rhs: Vec<BigInt>,
}

/// Builds a deterministic sparse diagonally-dominant nonsingular `n x n` integer basis matrix
/// paired with primal and dual `BigInt` right-hand sides.
fn sparse_basis_system(seed: u64, n: usize) -> SparseBasisSystem {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut rows = Vec::with_capacity(n);
    let mut primal_rhs = Vec::with_capacity(n);
    let mut dual_rhs = Vec::with_capacity(n);

    for i in 0..n {
        let mut row = Vec::with_capacity(4);
        let mut off_sum = 0_i64;
        for step in 1..=3 {
            let col = (i + step * 5) % n;
            if col == i {
                continue;
            }
            let coeff = rng.gen_range(-7_i64..=7);
            if coeff != 0
                && let Ok(col_u32) = u32::try_from(col)
            {
                row.push((col_u32, coeff));
                off_sum += coeff.abs();
            }
        }
        let diag = off_sum + rng.gen_range(2_i64..=9);
        if let Ok(i_u32) = u32::try_from(i) {
            row.push((i_u32, diag));
        }
        row.sort_by_key(|&(c, _)| c);
        rows.push(row);
        primal_rhs.push(BigInt::from(rng.gen_range(-250_i64..=250)));
        dual_rhs.push(BigInt::from(rng.gen_range(-250_i64..=250)));
    }

    SparseBasisSystem {
        rows,
        primal_rhs,
        dual_rhs,
    }
}

fn bench_wide_arithmetic(c: &mut Criterion) {
    let mut group = c.benchmark_group("exact_math/wide_384");

    let a = wide::Wide::from_i128(9_876_543_210_987_654_321_098_765_432_i128);
    let b = wide::Wide::from_i128(-1_234_567_890_123_456_789_012_345_679_i128);
    let prod = a.checked_mul(b).unwrap_or(wide::Wide::ZERO);

    group.bench_function("mul_and_add", |bencher| {
        bencher.iter(|| {
            let p = black_box(a).checked_mul(black_box(b));
            let s = p.and_then(|v| v.checked_add(black_box(a)));
            black_box(s)
        });
    });

    group.bench_function("gcd_384", |bencher| {
        bencher.iter(|| black_box(black_box(a).gcd(black_box(b))));
    });

    group.bench_function("exact_division_384", |bencher| {
        bencher.iter(|| black_box(integer::Division::exact(black_box(&prod), black_box(&b))));
    });

    let divisor = integer::Divisor::new(&b);
    group.bench_function("hensel_divisor_exact_384", |bencher| {
        bencher.iter(|| black_box(divisor.as_ref().and_then(|d| d.exact(black_box(&prod)))));
    });

    group.finish();
}

fn bench_vast_arithmetic(c: &mut Criterion) {
    let mut group = c.benchmark_group("exact_math/vast_3584");

    let base_a = vast::Vast::from_i128(7_654_321_098_765_432_109_876_543_211_i128);
    let base_b = vast::Vast::from_i128(3_141_592_653_589_793_238_462_643_383_i128);
    let big_a = base_a
        .checked_mul(&base_a)
        .and_then(|v| v.checked_mul(&base_a))
        .unwrap_or(vast::Vast::ONE);
    let big_b = base_b
        .checked_mul(&base_b)
        .and_then(|v| v.checked_mul(&base_a))
        .unwrap_or(vast::Vast::ONE);
    let prod = big_a.checked_mul(&base_b).unwrap_or(vast::Vast::ONE);
    let divisor = integer::Divisor::new(&base_b);

    group.bench_function("mul_multi_limb", |bencher| {
        bencher.iter(|| black_box(black_box(&big_a).checked_mul(black_box(&big_b))));
    });

    group.bench_function("lehmer_gcd", |bencher| {
        bencher.iter(|| black_box(black_box(&big_a).gcd(black_box(&big_b))));
    });

    group.bench_function("hensel_exact_division", |bencher| {
        bencher.iter(|| black_box(divisor.as_ref().and_then(|d| d.exact(black_box(&prod)))));
    });

    group.finish();
}

fn bench_integer_and_fraction(c: &mut Criterion) {
    let mut group = c.benchmark_group("exact_math/integer_fraction");

    group.bench_function("gcd_u64_batch_64", |bencher| {
        bencher.iter(|| {
            let mut acc = 0_u64;
            for i in 1_u64..=64 {
                let x = black_box(i.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1));
                let y = black_box(i.wrapping_mul(1_442_695_040_888_963_407).wrapping_add(7));
                acc ^= integer::gcd_u64(x, y);
            }
            black_box(acc)
        });
    });

    let f1 = integer::Fraction::new(
        wide::Wide::from_i128(355_123_457),
        wide::Wide::from_i128(113_987_653),
    );
    let f2 = integer::Fraction::new(
        wide::Wide::from_i128(-271_828_183),
        wide::Wide::from_i128(100_000_007),
    );
    group.bench_function("fraction_wide_add_scale", |bencher| {
        bencher.iter(|| {
            let out = f1
                .zip(f2)
                .and_then(|(a, b)| black_box(a).checked_add(black_box(b)))
                .and_then(|sum| sum.scaled(black_box(37)));
            black_box(out)
        });
    });

    group.finish();
}

fn bench_dixon_padic(c: &mut Criterion) {
    let mut group = c.benchmark_group("exact_math/dixon");

    for size in [16_usize, 32_usize] {
        let SparseBasisSystem {
            rows,
            primal_rhs,
            dual_rhs,
        } = sparse_basis_system(42 + u64::try_from(size).unwrap_or(0), size);

        group.bench_function(format!("solve_i64_scaled_{size}x{size}"), |bencher| {
            bencher.iter(|| {
                black_box(dixon::solve_i64_scaled(
                    size,
                    black_box(&rows),
                    black_box(&primal_rhs),
                ))
            });
        });

        group.bench_function(format!("solve_pair_i64_scaled_{size}x{size}"), |bencher| {
            bencher.iter(|| {
                black_box(dixon::solve_pair_i64_scaled(
                    size,
                    black_box(&rows),
                    black_box(&primal_rhs),
                    black_box(&dual_rhs),
                ))
            });
        });
    }

    group.finish();
}

fn bench_decimal_parse(c: &mut Criterion) {
    let samples = [
        "0",
        "-1234567890.000125",
        "3.141592653589793238e-7",
        "9007199254740992",
        "-4.647531428571428571e+2",
    ];
    c.bench_function("exact_math/decimal_parse_and_rational", |bencher| {
        bencher.iter_batched(
            || samples,
            |inputs| {
                let mut count = 0_usize;
                for s in inputs {
                    if let Ok(dec) = decimal::Decimal::from_str(black_box(s)) {
                        let _ = black_box(dec.rational());
                        count += 1;
                    }
                }
                black_box(count)
            },
            BatchSize::SmallInput,
        );
    });
}

criterion_group!(
    exact_math_benches,
    bench_wide_arithmetic,
    bench_vast_arithmetic,
    bench_integer_and_fraction,
    bench_dixon_padic,
    bench_decimal_parse
);
criterion_main!(exact_math_benches);
