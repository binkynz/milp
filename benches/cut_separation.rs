//! Criterion microbenchmarks for `milp-cuts` separation rounds over [`node::NodeLp`].
//!
//! Measures root cutting-plane preparation and separation across standard cut families (lifted
//! knapsack cover, mixed-integer rounding, conflict-graph clique, and `{0, 1/2}` Chvatal-Gomory),
//! the full nine-family suite (adding flow cover, strong CG, Gomory mixed-integer tableau,
//! implied-bound, and CGLP cuts), and isolated Gomory tableau separation on deterministic
//! fractional roots.
//!
//! # References
//!
//! - Tobias Achterberg (2007), "Constraint Integer Programming", PhD thesis, Technische
//!   Universität Berlin, published by Cuvillier, Göttingen, 2009.
//! - Egon Balas, Sebastián Ceria, Gérard Cornuéjols, and N. Natraj (1996), "Gomory cuts
//!   revisited", Operations Research Letters 19(1):1-9.
//! - F. Wesselmann and U. H. Suhl (2012), "Implementing cutting plane management and selection
//!   techniques", Technical Report, University of Paderborn, Optimization Online 2012/12/3714.

use std::hint::black_box;
use std::sync::Arc;

use criterion::{BatchSize, Criterion, criterion_group, criterion_main};

use milp_core::model::{builder, column, level, problem, row};
use milp_core::{clock, domain};
use milp_cuts::{cut, pool, round, scheduler, settings};
use milp_lp::{node, solver, structure};

/// Deterministic multi-knapsack + parity + continuous-slack MILP with a strongly fractional LP
/// root that exercises multiple cut families cleanly.
fn build_cut_benchmark_problem(n_bin: usize) -> Option<Arc<problem::MipProblem>> {
    let mut b = builder::Builder::new();
    let mut bins = Vec::with_capacity(n_bin);
    for _ in 0..n_bin {
        bins.push(
            b.column_domain(
                domain::Bounds::new(0, 1).ok()?,
                column::Integrality::Integer,
            )
            .ok()?,
        );
    }
    let slack = b
        .column_domain(
            domain::Bounds::new(0, 4).ok()?,
            column::Integrality::Continuous,
        )
        .ok()?;

    let mut row_tag = 0_u32;
    let mut knap_a: Vec<(column::Id, i64)> = bins
        .iter()
        .enumerate()
        .map(|(i, &id)| (id, 7 + i64::try_from((i * 5) % 19).unwrap_or(0)))
        .collect();
    knap_a.push((slack, -2));
    b.row_domain(
        knap_a,
        domain::Range::AtMost(i64::try_from(n_bin * 6).unwrap_or(60)),
        row::Origin::Model(row::Tag::new(row_tag)),
    )
    .ok()?;
    row_tag += 1;

    let knap_b: Vec<(column::Id, i64)> = bins
        .iter()
        .enumerate()
        .map(|(i, &id)| (id, 5 + i64::try_from((i * 7 + 3) % 17).unwrap_or(0)))
        .collect();
    b.row_domain(
        knap_b,
        domain::Range::AtMost(i64::try_from(n_bin * 5 + 1).unwrap_or(51)),
        row::Origin::Model(row::Tag::new(row_tag)),
    )
    .ok()?;
    row_tag += 1;

    for i in 0..n_bin {
        let a = *bins.get(i)?;
        let b_col = *bins.get((i + 1) % n_bin)?;
        let c_col = *bins.get((i + 2) % n_bin)?;
        b.row_domain(
            vec![(a, 2), (b_col, 2), (c_col, 2)],
            domain::Range::AtMost(3),
            row::Origin::Model(row::Tag::new(row_tag)),
        )
        .ok()?;
        row_tag += 1;
    }

    let mut obj_terms: Vec<(column::Id, i64)> = bins
        .iter()
        .enumerate()
        .map(|(i, &id)| (id, -(11 + i64::try_from((i * 3) % 13).unwrap_or(0))))
        .collect();
    obj_terms.push((slack, 9));
    let obj_id = b.objective(obj_terms).ok()?;
    b.level(level::Level::new(
        obj_id,
        0,
        None,
        level::Rule::Exact,
        None,
        level::Position::Last,
    ))
    .ok()?;

    Some(Arc::new(b.build()))
}

struct RootState {
    lp: node::NodeLp,
    clock: clock::WorkClock,
    level: level::Id,
    stores: structure::Structure,
}

fn solve_root_state(problem: &Arc<problem::MipProblem>) -> Option<RootState> {
    let mut lp = node::NodeLp::new(Arc::clone(problem), solver::LpOptions::default()).ok()?;
    let mut clk = clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let outcome = lp
        .solve_with_cancel(node::NodeSolveRequest::default(), &mut clk, None)
        .ok()?;
    if !matches!(outcome, node::NodeOutcome::Optimal { .. }) {
        return None;
    }

    Some(RootState {
        lp,
        clock: clk,
        level: level::Id::new(0),
        stores: structure::Structure::new(),
    })
}

fn run_cut_loop(mut state: RootState, cut_settings: settings::CutSettings) -> usize {
    let validity = state.lp.problem().validity();
    let mut cut_pool = pool::CutPool::new();
    let mut cut_sched =
        scheduler::CutScheduler::new(16).with_node_entered(scheduler::ContextMode::Root);
    let driver = round::CutRound::new();

    for _ in 0..3 {
        let Ok(out) = driver.run(
            &mut state.lp,
            &mut cut_pool,
            &mut cut_sched,
            &mut state.clock,
            round::RoundRequest::new(state.level, validity, &state.stores, cut_settings),
        ) else {
            break;
        };
        if out.applied_refs.is_empty() {
            break;
        }
        if state
            .lp
            .solve_with_cancel(node::NodeSolveRequest::default(), &mut state.clock, None)
            .is_err()
        {
            break;
        }
    }

    state.lp.active_cuts_list().len()
}

fn bench_cut_separation(c: &mut Criterion) {
    let Some(problem) = build_cut_benchmark_problem(16) else {
        return;
    };

    let mut group = c.benchmark_group("cut_separation");

    let standard = settings::CutSettings::standard();
    group.bench_function("root_round_standard_4_families", |bencher| {
        bencher.iter_batched(
            || solve_root_state(&problem),
            |state| {
                let count = state.map_or(0, |s| run_cut_loop(s, standard));
                black_box(count)
            },
            BatchSize::SmallInput,
        );
    });

    let all_nine = settings::CutSettings::default();
    group.bench_function("root_round_all_9_families", |bencher| {
        bencher.iter_batched(
            || solve_root_state(&problem),
            |state| {
                let count = state.map_or(0, |s| run_cut_loop(s, all_nine));
                black_box(count)
            },
            BatchSize::SmallInput,
        );
    });

    let mut gomory_only = settings::CutSettings::default();
    gomory_only.families = settings::FamilyMask::empty().with(cut::SeparatorSlot::Gomory);
    group.bench_function("root_round_gomory_tableau", |bencher| {
        bencher.iter_batched(
            || solve_root_state(&problem),
            |state| {
                let count = state.map_or(0, |s| run_cut_loop(s, gomory_only));
                black_box(count)
            },
            BatchSize::SmallInput,
        );
    });

    group.finish();
}

criterion_group!(cut_separation_benches, bench_cut_separation);
criterion_main!(cut_separation_benches);
