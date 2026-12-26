//! Runs that end in, or are shaped by, the sequential opening LP.

use milp_core::problem::builder;
use milp_core::{domain, problem};
use milp_model::kernel::metrics;
use milp_model::policy;

use super::fixtures;
use crate as search;
use crate::par_root::{self, budgets};

#[test]
fn single_thread_par_root_records_the_pivots_of_the_opening_lp() {
    let ctx = fixtures::context(fixtures::covering_row(8, 7, |i| 2 + i % 3, |i| 3 + i % 5));
    let mip_policy = policy::MipPolicy::default();
    let run = fixtures::run_root(&ctx, &mip_policy, 1, None, &mut search::NullObserver);
    assert!(run.continues());
    assert!(run.delta.lp_solves >= 1);
    assert!(run.delta.simplex_pivots >= 1);
}

/// Blocks of one real and three binaries, with a singleton row and a parallel pair each so that
/// the root LP presolve finds reductions; also returns the sum of the objective.
fn reducible_blocks(n: usize) -> (problem::Problem, i64) {
    let mut mb = builder::Builder::new();
    let vars: Vec<_> = (0..n)
        .map(|i| {
            if i % 4 == 0 {
                fixtures::add_real(&mut mb, 0, 10)
            } else {
                mb.add_binary().expect("x")
            }
        })
        .collect();
    for chunk in vars.chunks(4) {
        if let [c0, c1, c2, c3] = *chunk {
            fixtures::add_row(&mut mb, vec![(c0, 2)], domain::Range::AtMost(14));
            fixtures::add_row(
                &mut mb,
                vec![(c0, 1), (c1, 1), (c2, 1)],
                domain::Range::AtLeast(1),
            );
            fixtures::add_row(
                &mut mb,
                vec![(c1, 2), (c2, 2), (c3, 1)],
                domain::Range::AtLeast(1),
            );
        }
    }
    let need = i64::try_from(n / 3).expect("small");
    let all = vars.iter().map(|&v| (v, 1_i64)).collect();
    fixtures::add_row(&mut mb, all, domain::Range::AtLeast(need));
    let obj: Vec<_> = (0..).zip(&vars).map(|(i, &v)| (v, 2 + i % 7)).collect();
    let sum = obj.iter().map(|&(_, cost)| cost).sum();

    (fixtures::minimize(mb, obj), sum)
}

#[test]
fn par_root_preserves_l_vs_2l_prefix_determinism_with_presolve_warm_start_across_ladder() {
    for n in [8_usize, 16, 32] {
        let (prob, obj_sum) = reducible_blocks(n);
        let ctx = fixtures::context(prob);
        // Without an incumbent the opening LP is capped by a burst; with one it is not.
        for (with_inc, workers) in [(false, 1_u16), (true, 1), (false, 2)] {
            let case = format!("n={n} inc={with_inc} w={workers}");
            let run_with = |limit: Option<u64>| {
                let mut mip_policy = policy::MipPolicy::default();
                mip_policy.execution.work_limit = limit.map(policy::DetBudget::from_sub_ticks);
                let carried = with_inc.then(|| fixtures::all_ones(n, obj_sum));
                let mut events = fixtures::EventTimes::default();
                let run = fixtures::run_root(&ctx, &mip_policy, workers, carried, &mut events);
                (run, events)
            };

            let (free, free_events) = run_with(None);
            assert!(free.continues(), "{case}");
            let burst = budgets::ticks(if workers > 1 {
                budgets::ROUNDS_START_TICKS
            } else {
                budgets::SINGLE_THREAD_BURST_TICKS
            });
            assert!(policy::DetBudget::from_sub_ticks(free.work).sub_ticks() < burst);

            // Any limit the run fits in leaves it unchanged.
            for limit in [free.work.max(1), (free.work * 2).max(2)] {
                let (same, events) = run_with(Some(limit));
                assert_eq!(same.work, free.work, "{case}");
                assert_eq!(same.delta.lp_solves, free.delta.lp_solves, "{case}");
                assert_eq!(
                    same.delta.simplex_pivots, free.delta.simplex_pivots,
                    "{case}"
                );
                assert_eq!(events.bounds, free_events.bounds, "{case}");
            }

            // A limit that cuts the run short leaves a prefix of the run under twice that limit.
            assert!(free.work > 4);
            let half = policy::DetBudget::from_sub_ticks(free.work / 2).sub_ticks();
            let (short, short_events) = run_with(Some(half));
            let (long, long_events) = run_with(Some(half * 2));
            assert!(matches!(
                short.out,
                par_root::ParRootOutcome::Stopped { .. }
            ));
            assert!(short.work <= long.work, "{case}");
            assert!(short.delta.lp_solves <= free.delta.lp_solves, "{case}");
            assert!(long_events.bounds.starts_with(&short_events.bounds));
        }
    }
}

/// A path of covering rows next to one fixed column, which is too little for the LP presolve to
/// pay off; also returns the sum of the objective.
fn irreducible_path(n: usize) -> (problem::Problem, i64) {
    let mut mb = builder::Builder::new();
    let mut vars = vec![fixtures::add_real(&mut mb, 1, 1)];
    vars.extend((0..n).map(|_| mb.add_binary().expect("x")));
    for pair in vars.windows(2).skip(1) {
        if let [a, b] = *pair {
            fixtures::add_row(&mut mb, vec![(a, 2), (b, 3)], domain::Range::AtLeast(2));
        }
    }
    let obj: Vec<_> = (0..).zip(&vars).map(|(i, &v)| (v, 2 + i % 7)).collect();
    let sum = obj.iter().map(|&(_, cost)| cost).sum();

    (fixtures::minimize(mb, obj), sum)
}

#[test]
fn par_root_with_carried_incumbent_bounds_warm_start_and_certifies_stopped_dual_bound() {
    for n in [20_usize, 40, 80] {
        let (prob, obj_sum) = irreducible_path(n);
        let ctx = fixtures::context(prob);
        let run_with = |limit: Option<u64>| {
            let mut mip_policy = policy::MipPolicy::default();
            mip_policy.execution.work_limit = limit.map(policy::DetBudget::from_sub_ticks);
            let carried = Some(fixtures::all_ones(n + 1, obj_sum));
            fixtures::run_root(&ctx, &mip_policy, 1, carried, &mut search::NullObserver)
        };

        let full = run_with(None);
        assert!(full.continues());

        // A limit inside the root LP must still leave a certified dual bound.
        let tight = run_with(Some((full.work * 2 / 3).max(1)));
        let bound = match tight.out {
            par_root::ParRootOutcome::Stopped {
                best_dual_bound, ..
            } => best_dual_bound,
            par_root::ParRootOutcome::ContinueToCuts(cont) => cont.safe_bound,
            _ => panic!("n={n}: the root LP is feasible and bounded"),
        };
        assert!(bound.is_some(), "n={n}");
    }
}

#[test]
fn par_root_budget_paused_without_single_thread_steering_applies_partial_basis_before_pass1() {
    for blocks in [6_usize, 10] {
        let ctx = fixtures::context(fixtures::coupled_blocks(blocks));
        let mut mip_policy = policy::MipPolicy::default();
        mip_policy.lp_bridge.pivot_floor = policy::PositiveCount::const_new(2);
        mip_policy.lp_bridge.max_node_pivots = policy::PositiveCount::const_new(2);
        mip_policy.search.par_root.max_rounds = policy::PositiveCount::const_new(1);

        let run = fixtures::run_root(&ctx, &mip_policy, 2, None, &mut search::NullObserver);
        assert!(run.continues());
        assert!(!run.lp.has_pending_presolve_warm());
        assert!(
            run.lp.snapshot().carried_weights().is_some(),
            "blocks={blocks}: the polish after a paused presolved LP must keep the edge weights"
        );
        assert!(run.phase(metrics::Phase::RootLp) > 0);
        assert!(run.delta.lp_solves >= 1, "blocks={blocks}");
        // Two pivots of the presolved LP and up to two of the polish.
        assert!(
            run.delta.simplex_pivots >= 3,
            "blocks={blocks}: got {} pivots",
            run.delta.simplex_pivots
        );
    }
}
