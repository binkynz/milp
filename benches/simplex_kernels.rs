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

use milp_format::instance;
use milp_simplex::engine::{self, settings};
use milp_simplex::model::builder;
use milp_simplex::{bound, column, outcome, row, solve, term};
use milp_testkit::generator;

struct BuiltLp {
    model: Arc<milp_simplex::model::Model>,
    cols: Vec<column::Id>,
}

fn build_simplex_lp(inst: &instance::Instance) -> Option<BuiltLp> {
    let mut b = builder::Builder::new();
    let mut cols = Vec::with_capacity(inst.columns.len());
    for c in &inst.columns {
        cols.push(b.column(column::Bounds::new(c.lower, c.upper).ok()?).ok()?);
    }
    for r in &inst.rows {
        let terms = term::Terms::from_values(
            r.terms
                .iter()
                .filter_map(|t| cols.get(t.column as usize).map(|&id| (id, t.value))),
        )
        .ok()?;
        let range = match r.range {
            instance::Range::Equal(v) => row::Range::Equal(v),
            instance::Range::AtLeast(v) => row::Range::AtLeast(v),
            instance::Range::AtMost(v) => row::Range::AtMost(v),
            instance::Range::Between { lower, upper } => row::Range::between(lower, upper).ok()?,
        };
        b.row(terms, range).ok()?;
    }
    let obj_terms = term::Terms::from_values(
        inst.objectives
            .first()
            .into_iter()
            .flat_map(|o| &o.terms)
            .filter_map(|t| cols.get(t.column as usize).map(|&id| (id, t.value))),
    )
    .ok()?;
    let (b, _) = b.objective(obj_terms).ok()?;

    Some(BuiltLp {
        model: Arc::new(b.build()),
        cols,
    })
}

fn default_request(bound_mode: solve::Bound) -> solve::Request {
    solve::Request {
        budget: solve::Budget {
            pivots: solve::Pivots::new(50_000),
        },
        cutoff: None,
        bound: bound_mode,
    }
}

fn bench_cold_solve(c: &mut Criterion) {
    let mut group = c.benchmark_group("simplex_kernels/cold_solve");

    for &(rows, cols, seed) in &[(20_usize, 30_usize, 11_u64), (40_usize, 60_usize, 29_u64)] {
        let inst = generator::random_lp(seed, rows, cols);
        let Some(built) = build_simplex_lp(&inst) else {
            continue;
        };

        group.bench_function(format!("cold_{rows}x{cols}_safe_each"), |bencher| {
            bencher.iter_batched(
                || engine::Engine::new(Arc::clone(&built.model), settings::Settings::default()),
                |mut eng| {
                    let res = eng.solve(default_request(solve::Bound::Each));
                    let safe = match res {
                        Ok(outcome::Outcome::Optimal(view)) => {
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
    let inst = generator::random_lp(17, 25, 40);
    let Some(built) = build_simplex_lp(&inst) else {
        return;
    };

    let mut eng = engine::Engine::new(Arc::clone(&built.model), settings::Settings::default());
    let req = default_request(solve::Bound::Each);
    let solved_values: Vec<(column::Id, f64)> = match eng.solve(req) {
        Ok(outcome::Outcome::Optimal(view)) => built
            .cols
            .iter()
            .copied()
            .filter_map(|col| Some((col, view.value(col)?)))
            .collect(),
        _ => Vec::new(),
    };
    let branch_target = solved_values.into_iter().find_map(|(col, val)| {
        let bnd = eng.bounds(bound::Target::Column(col))?;
        let mid = val.floor() as i64;
        if mid >= bnd.lower() && mid < bnd.upper() {
            Some((col, mid))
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
                Ok(outcome::Outcome::Optimal(view)) => {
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
    let inst = generator::random_lp(31, 20, 30);
    let Some(built) = build_simplex_lp(&inst) else {
        return;
    };
    let req = default_request(solve::Bound::Each);

    // Prepare a valid cut term over the first three columns.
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
                let mut eng =
                    engine::Engine::new(Arc::clone(&built.model), settings::Settings::default());
                let _ = eng.solve(req);
                eng
            },
            |mut eng| {
                let _ = eng.append_row(cut_terms.clone(), row::Range::AtMost(12));
                let res = eng.solve(req);
                let ok = matches!(
                    res,
                    Ok(outcome::Outcome::Optimal(_) | outcome::Outcome::Infeasible(_))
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
