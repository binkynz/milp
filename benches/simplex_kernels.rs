//! Criterion microbenchmarks for `milp-simplex` dual simplex kernels.
//!
//! Measures cold bounded LP solves (crash basis, sparse Markowitz LU factorization, dual
//! steepest-edge pivots, and exact safe dual bound verification), warm branch-and-undo cycles
//! (`mark` -> `tighten` -> warm re-solve -> `undo`), and in-place cutting-plane row appends.
//!
//! # References
//!
//! - John J. Forrest and Donald Goldfarb (1992), "Steepest-edge simplex algorithms for linear
//!   programming", Mathematical Programming 57(1):341-374.
//! - Achim Koberstein (2005), "The dual simplex method, techniques for a fast and stable
//!   implementation", Dissertation, Universität Paderborn.
//! - Arnold Neumaier and Oleg Shcherbina (2004), "Safe bounds in linear and mixed-integer linear
//!   programming", Mathematical Programming 99(2):283-296.

use std::hint::black_box;
use std::sync::Arc;

use criterion::{BatchSize, Criterion, criterion_group, criterion_main};
use rand::{Rng as _, SeedableRng as _};
use rand_chacha::ChaCha8Rng;

use milp_simplex::model::{builder, column, row, term};
use milp_simplex::{bound, policy, session, solve};

struct BuiltLp {
    model: Arc<milp_simplex::model::Model>,
    cols: Vec<column::Id>,
}

fn build_random_simplex_lp(seed: u64, rows: usize, cols: usize) -> Option<BuiltLp> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut b = builder::Builder::new();
    let mut col_ids = Vec::with_capacity(cols);
    let mut witness = Vec::with_capacity(cols);
    for _ in 0..cols {
        let lower = rng.gen_range(-2_i64..=1);
        let upper = lower + rng.gen_range(2_i64..=6);
        let w = rng.gen_range(lower..=upper);
        witness.push(w);
        col_ids.push(b.column(column::Bounds::new(lower, upper).ok()?).ok()?);
    }

    for _ in 0..rows {
        let mut pairs = Vec::new();
        let mut activity = 0_i128;
        for (idx, &cid) in col_ids.iter().enumerate() {
            if rng.gen_bool(0.45) || (pairs.is_empty() && idx + 1 == cols) {
                let mag = rng.gen_range(1_i64..=5);
                let coeff = if rng.gen_bool(0.5) { mag } else { -mag };
                pairs.push((cid, coeff));
                let w = witness.get(idx).copied().unwrap_or(0);
                activity += i128::from(coeff) * i128::from(w);
            }
        }
        let act = i64::try_from(activity).ok()?;
        let slack_lo = rng.gen_range(1_i64..=6);
        let slack_hi = rng.gen_range(1_i64..=6);
        let range = match rng.gen_range(0_u8..4) {
            0 => row::Range::AtMost(act.saturating_add(slack_hi)),
            1 => row::Range::AtLeast(act.saturating_sub(slack_lo)),
            2 => row::Range::between(act.saturating_sub(slack_lo), act.saturating_add(slack_hi))
                .ok()?,
            _ => row::Range::Equal(act),
        };
        let terms = term::Terms::from_values(pairs).ok()?;
        b.row(terms, range).ok()?;
    }

    let obj_pairs: Vec<(column::Id, i64)> = col_ids
        .iter()
        .filter_map(|&cid| {
            let cost = rng.gen_range(-6_i64..=6);
            (cost != 0).then_some((cid, cost))
        })
        .collect();
    let obj_terms = term::Terms::from_values(obj_pairs).ok()?;
    let (b, _) = b.objective(obj_terms).ok()?;

    Some(BuiltLp {
        model: Arc::new(b.build()),
        cols: col_ids,
    })
}

fn default_request(bound_mode: solve::Bound) -> solve::Request {
    solve::Request::new(solve::Budget::new(solve::Pivots::new(50_000))).with_bound(bound_mode)
}

fn bench_cold_solve(c: &mut Criterion) {
    let mut group = c.benchmark_group("simplex_kernels/cold_solve");

    for &(rows, cols, seed) in &[(20_usize, 30_usize, 11_u64), (40_usize, 60_usize, 29_u64)] {
        let Some(built) = build_random_simplex_lp(seed, rows, cols) else {
            continue;
        };

        group.bench_function(format!("cold_{rows}x{cols}_safe_each"), |bencher| {
            bencher.iter_batched(
                || {
                    session::Session::new(
                        Arc::clone(&built.model),
                        policy::SimplexPolicy::default(),
                    )
                },
                |mut eng| {
                    let res = eng.solve(default_request(solve::Bound::Each));
                    let safe = match res {
                        Ok(solve::Outcome::Optimal(view)) => {
                            view.safe().ok().flatten().map(|s| s.value().ceil())
                        }
                        _ => None,
                    };
                    black_box(safe)
                },
                BatchSize::SmallInput,
            );
        });
    }

    group.finish();
}

fn bench_warm_branch_and_undo(c: &mut Criterion) {
    let Some(built) = build_random_simplex_lp(17, 25, 40) else {
        return;
    };

    let mut eng = session::Session::new(Arc::clone(&built.model), policy::SimplexPolicy::default());
    let req = default_request(solve::Bound::Each);
    let branch_target = built.cols.iter().copied().find_map(|col| {
        let bnd = eng.bounds(bound::Target::Column(col))?;
        let mid = ((i128::from(bnd.lower()) + i128::from(bnd.upper())) / 2).clamp(
            i128::from(bnd.lower()),
            i128::from(bnd.upper()).saturating_sub(1),
        );
        let split = i64::try_from(mid).ok()?;
        if split >= bnd.lower() && split < bnd.upper() {
            Some((col, split))
        } else {
            None
        }
    });

    let Some((col, split)) = branch_target else {
        return;
    };

    c.bench_function("simplex_kernels/warm_branch_resolve_undo", |bencher| {
        bencher.iter(|| {
            let mark = eng.mark();
            let _ = eng.tighten(col, bound::Side::Upper, black_box(split));
            let res = eng.solve(req);
            let pivots = match res {
                Ok(solve::Outcome::Optimal(view)) => {
                    let _ = black_box(view.safe().ok().flatten());
                    eng.counters().pivots
                }
                _ => eng.counters().pivots,
            };
            let _ = eng.undo(mark);
            black_box(pivots)
        });
    });
}

fn bench_cut_append_and_resolve(c: &mut Criterion) {
    let Some(built) = build_random_simplex_lp(31, 20, 30) else {
        return;
    };
    let req = default_request(solve::Bound::Each);

    let cut_terms = term::Terms::from_values(
        built
            .cols
            .iter()
            .take(3)
            .enumerate()
            .map(|(idx, &col)| (col, i64::try_from(idx + 1).unwrap_or(1))),
    );
    let Ok(cut_terms) = cut_terms else {
        return;
    };

    c.bench_function("simplex_kernels/append_cut_and_resolve", |bencher| {
        bencher.iter_batched(
            || {
                let mut eng = session::Session::new(
                    Arc::clone(&built.model),
                    policy::SimplexPolicy::default(),
                );
                let _ = eng.solve(req);
                eng
            },
            |mut eng| {
                let _ = eng.append_row(cut_terms.clone(), row::Range::AtMost(12));
                let res = eng.solve(req);
                let ok = matches!(
                    res,
                    Ok(solve::Outcome::Optimal(_) | solve::Outcome::Infeasible(_))
                );
                black_box(ok)
            },
            BatchSize::SmallInput,
        );
    });
}

criterion_group!(
    simplex_kernel_benches,
    bench_cold_solve,
    bench_warm_branch_and_undo,
    bench_cut_append_and_resolve
);
criterion_main!(simplex_kernel_benches);
