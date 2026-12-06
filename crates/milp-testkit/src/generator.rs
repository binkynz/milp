//! Deterministic random LP and MILP generators and tiered `proptest` strategies.
//!
//! All random generation uses [`rand_chacha::ChaCha8Rng`] seeded explicitly so failures are
//! 100% reproducible across machines and architectures. Tiered `proptest` configurations honor
//! the `PROPTEST_CASES` environment variable, defaulting to `64` for fast PR CI and scaling up
//! to `10_000` for nightly fuzzing sweeps.

use proptest::prelude::*;
use rand::{Rng as _, SeedableRng as _};
use rand_chacha::ChaCha8Rng;

use milp_core::model::column;
use milp_core::{domain, raw};
use milp_exact::decimal;

use crate::oracle;

/// Default number of `proptest` cases when `PROPTEST_CASES` is unset (fast PR CI tier).
pub const DEFAULT_PROPTEST_CASES: u32 = 64;

/// Nightly `proptest` case count tier.
pub const NIGHTLY_PROPTEST_CASES: u32 = 10_000;

/// Returns a [`proptest::test_runner::Config`] honoring `PROPTEST_CASES` (defaulting to
/// [`DEFAULT_PROPTEST_CASES`]).
pub fn proptest_config() -> proptest::test_runner::Config {
    let cases = std::env::var("PROPTEST_CASES")
        .ok()
        .and_then(|v| v.parse::<u32>().ok())
        .filter(|&n| n > 0)
        .unwrap_or(DEFAULT_PROPTEST_CASES);

    proptest::test_runner::Config {
        cases,
        ..proptest::test_runner::Config::default()
    }
}

/// Generates a deterministic bounded continuous LP [`raw::RawModel`] from `seed`.
pub fn random_lp(seed: u64, cols: usize, rows: usize) -> raw::RawModel {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let d = decimal::Decimal::integer;

    let mut feasible_point = Vec::with_capacity(cols);
    let mut raw_cols = Vec::with_capacity(cols);
    for c in 0..cols {
        let lower = rng.gen_range(-5_i64..=2);
        let upper = lower + rng.gen_range(1_i64..=12);
        let x = rng.gen_range(lower..=upper);
        feasible_point.push(x);
        raw_cols.push(raw::RawColumn::new(
            format!("x{c}"),
            raw::RawVarKind::Continuous,
            raw::RawBounds::new(Some(d(lower)), Some(d(upper))),
        ));
    }

    let mut raw_rows = Vec::with_capacity(rows);
    for r in 0..rows {
        let mut terms = Vec::new();
        let mut activity = 0_i64;
        for (c, &x) in feasible_point.iter().enumerate() {
            if rng.gen_bool(0.55) || (terms.is_empty() && c + 1 == cols) {
                let coeff = nonzero_small(&mut rng, 6);
                activity += coeff * x;
                terms.push((c, d(coeff)));
            }
        }
        let (lo, hi) = match rng.gen_range(0_u8..4) {
            0 => (None, Some(d(activity + rng.gen_range(0_i64..=6)))),
            1 => (Some(d(activity - rng.gen_range(0_i64..=6))), None),
            2 => (
                Some(d(activity - rng.gen_range(0_i64..=4))),
                Some(d(activity + rng.gen_range(0_i64..=4))),
            ),
            _ => (Some(d(activity)), Some(d(activity))),
        };
        raw_rows.push(
            raw::RawRow::new(format!("r{r}"), terms, lo, hi)
                .unwrap_or_else(|err| unreachable!("valid generated row: {err}")),
        );
    }

    let obj_terms: Vec<(usize, decimal::Decimal)> = (0..cols)
        .filter_map(|c| {
            let coeff = rng.gen_range(-8_i64..=8);
            (coeff != 0).then_some((c, d(coeff)))
        })
        .collect();
    let objectives = vec![raw::RawObjective::minimize("obj", obj_terms)];

    raw::RawModel::new(format!("rand_lp_{seed}"), raw_cols, raw_rows, objectives)
        .unwrap_or_else(|err| unreachable!("valid generated model: {err}"))
}

/// Generates a deterministic infeasible continuous LP [`raw::RawModel`] from `seed`.
pub fn random_infeasible_lp(seed: u64, cols: usize, rows: usize) -> raw::RawModel {
    let mut model = random_lp(seed, cols.max(2), rows.max(2));
    model.name = format!("rand_infeas_lp_{seed}");
    // Pick a cut point strictly inside the box activity range of x0 + x1 so each row is
    // individually reachable while the pair is jointly infeasible.
    let col_i64 = |col: Option<&raw::RawColumn>| -> (i64, i64) {
        col.and_then(|c| {
            let lo = c.bounds.lower()?.rational().numer().try_into().ok()?;
            let hi = c.bounds.upper()?.rational().numer().try_into().ok()?;
            Some((lo, hi))
        })
        .unwrap_or((0, 10))
    };
    let (lo0, hi0) = col_i64(model.columns.first());
    let (lo1, hi1) = col_i64(model.columns.get(1));
    let mid = (lo0 + lo1 + hi0 + hi1) / 2;
    let d = decimal::Decimal::integer;
    model.rows.push(raw::RawRow::at_least(
        "contradict_lo",
        vec![(0, d(1)), (1, d(1))],
        d(mid + 1),
    ));
    model.rows.push(raw::RawRow::at_most(
        "contradict_hi",
        vec![(0, d(1)), (1, d(1))],
        d(mid),
    ));
    model
}

/// Generates a deterministic small pure-integer or mixed-integer [`oracle::SmallMilp`] suitable for
/// differential checking against [`crate::oracle::BruteForce`].
pub fn random_small_milp(
    seed: u64,
    int_cols: usize,
    cont_cols: usize,
    rows: usize,
    levels: usize,
) -> oracle::SmallMilp {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let total_cols = int_cols + cont_cols;
    let mut columns = Vec::with_capacity(total_cols);

    for _ in 0..int_cols {
        let lower = rng.gen_range(-1_i64..=0);
        let upper = lower + rng.gen_range(1_i64..=3);
        columns.push(oracle::ColumnSpec {
            lower,
            upper,
            kind: column::Integrality::Integer,
        });
    }
    for _ in 0..cont_cols {
        let lower = rng.gen_range(0_i64..=1);
        let upper = lower + rng.gen_range(2_i64..=8);
        columns.push(oracle::ColumnSpec {
            lower,
            upper,
            kind: column::Integrality::Continuous,
        });
    }

    let mut row_specs = Vec::with_capacity(rows);
    for _ in 0..rows {
        let mut terms = Vec::new();
        for c in 0..total_cols {
            if rng.gen_bool(0.6) || (terms.is_empty() && c + 1 == total_cols) {
                terms.push((c, nonzero_small(&mut rng, 4)));
            }
        }
        let rhs = rng.gen_range(-4_i64..=8);
        let range = match rng.gen_range(0_u8..4) {
            0 => domain::Range::AtMost(rhs),
            1 => domain::Range::AtLeast(rhs),
            2 => domain::Range::between(
                rhs - rng.gen_range(1_i64..=4),
                rhs + rng.gen_range(1_i64..=4),
            )
            .unwrap_or(domain::Range::Equal(rhs)),
            _ => domain::Range::Equal(rhs),
        };
        row_specs.push(oracle::RowSpec { terms, range });
    }

    let level_count = levels.max(1);
    let mut objectives = Vec::with_capacity(level_count);
    for lvl in 0..level_count {
        let priced_cols = if lvl == 0 {
            total_cols
        } else {
            int_cols.max(1)
        };
        let terms: Vec<(usize, i64)> = (0..priced_cols)
            .filter_map(|c| {
                let coeff = rng.gen_range(-5_i64..=5);
                (coeff != 0).then_some((c, coeff))
            })
            .collect();
        objectives.push(terms);
    }

    oracle::SmallMilp {
        name: format!("rand_milp_{seed}"),
        columns,
        rows: row_specs,
        objectives,
    }
}

/// `proptest` strategy producing small bounded continuous LPs (2..=6 columns, 1..=6 rows).
pub fn arb_lp() -> impl Strategy<Value = raw::RawModel> {
    (any::<u64>(), 2_usize..=6, 1_usize..=6)
        .prop_map(|(seed, cols, rows)| random_lp(seed, cols, rows))
}

/// `proptest` strategy producing small pure-integer MILPs (2..=4 integer vars, 1..=5 rows, 1..=2
/// lexicographic levels) guaranteed to have tiny Cartesian products for fast brute-force checks.
pub fn arb_small_pure_milp() -> impl Strategy<Value = oracle::SmallMilp> {
    (any::<u64>(), 2_usize..=4, 1_usize..=5, 1_usize..=2).prop_map(
        |(seed, int_cols, rows, levels)| random_small_milp(seed, int_cols, 0, rows, levels),
    )
}

/// `proptest` strategy producing small mixed-integer MILPs (1..=3 integer vars, 1..=3 continuous
/// vars, 1..=5 rows, single objective).
pub fn arb_small_mixed_milp() -> impl Strategy<Value = oracle::SmallMilp> {
    (any::<u64>(), 1_usize..=3, 1_usize..=3, 1_usize..=5).prop_map(
        |(seed, int_cols, cont_cols, rows)| random_small_milp(seed, int_cols, cont_cols, rows, 1),
    )
}

fn nonzero_small(rng: &mut ChaCha8Rng, bound: i64) -> i64 {
    let mag = rng.gen_range(1_i64..=bound);
    if rng.gen_bool(0.5) { mag } else { -mag }
}
