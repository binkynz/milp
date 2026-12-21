use std::sync::Arc;

use milp_core::index::Key as _;

use crate::model::{builder, column, fixture, row};
use crate::{policy, session};
use crate::{scale, slot, solve, state};

#[test]
fn crash_prefers_free_and_skips_fixed_steered_columns() {
    let mut builder = builder::Builder::new();
    let x0 = builder
        .steered(fixture::bounds(1, 1), column::Steering::BOTH)
        .unwrap();
    let x1 = builder.column(fixture::bounds(0, 5)).unwrap();
    let x2 = builder
        .steered(fixture::bounds(-100, 100), column::Steering::BOTH)
        .unwrap();
    builder
        .row(
            fixture::terms([(x0, 1), (x1, 1), (x2, 1)]),
            row::Range::Equal(4),
        )
        .unwrap();
    builder
        .row(fixture::terms([(x1, 1)]), row::Range::AtMost(3))
        .unwrap();
    let (builder, _) = builder
        .objective(fixture::terms([(x0, 1), (x1, 2), (x2, 3)]))
        .unwrap();
    let built = builder.build();
    let scaling = scale::Scaling::new(&built);

    let placed = super::crash(&built, &scaling);
    let placed_vars: Vec<_> = placed.iter().copied().flatten().collect();
    // Fixed steered x0 must never enter; free x2 enters ahead of bounded columns.
    assert!(!placed_vars.contains(&slot::Var::from(x0)));
    assert!(placed_vars.contains(&slot::Var::from(x2)));

    let partition = state::partition::Partition::crash(built.columns(), built.rows(), &placed);
    let mut nonbasic = state::nonbasic::Nonbasic::new(scaling.by_row(), built.columns());
    assert!(nonbasic.refill(&partition).is_ok());
    let crashed = state::State::try_crash(&built, &scaling).unwrap();
    assert!(
        !state::State::renewed(&built, &scaling, &crashed)
            .unwrap()
            .partition()
            .has_structurals(built.columns())
    );
}

#[test]
fn crash_bixby_pass_and_threshold_rejection_work_without_singletons() {
    let mut builder = builder::Builder::new();
    let x0 = builder.column(fixture::bounds(0, 10)).unwrap();
    let x1 = builder.column(fixture::bounds(0, 10)).unwrap();
    // Zero singletons: 2x2 non-singleton equality system with non-orthogonal columns, plus
    // one column whose smaller coefficient (1 vs 200 -> 0.005 < COL_PIVOT_REL = 0.01) is
    // rejected on row 0 by numerical pivot threshold.
    builder
        .row(fixture::terms([(x0, 1), (x1, 2)]), row::Range::Equal(4))
        .unwrap();
    builder
        .row(fixture::terms([(x0, 200), (x1, 3)]), row::Range::Equal(10))
        .unwrap();
    let (builder, _) = builder
        .objective(fixture::terms([(x0, -2), (x1, -3)]))
        .unwrap();
    let built = Arc::new(builder.build());
    let scaling = scale::Scaling::new(&built);

    let placed = super::crash(&built, &scaling);
    assert!(placed.iter().any(Option::is_some));

    let tri_settings = policy::SimplexPolicy {
        dispatch: policy::DispatchPolicy {
            crash: policy::Crash::Triangular,
            ..policy::DispatchPolicy::default()
        },
        ..policy::SimplexPolicy::default()
    };
    let mut tri_engine = session::Session::new(Arc::clone(&built), tri_settings);
    // Before solve: unweighed provenance is honest, never exact unit weights, and 0 upkeep.
    assert_eq!(tri_engine.counters().touched.linear.price, 0);
    assert_eq!(
        tri_engine.dual().pricing().weights().provenance(),
        crate::dual::devex_weight::Provenance::Unweighed
    );

    let request = solve::Request {
        budget: solve::Budget::new(solve::Pivots::new(100)),
        cutoff: None,
        bound: solve::Bound::Each,
    };
    let mut off_engine = session::Session::new(built, policy::SimplexPolicy::default());
    let off_out = off_engine.solve(request).unwrap();
    let tri_out = tri_engine.solve(request).unwrap();
    match (off_out, tri_out) {
        (solve::Outcome::Optimal(a), solve::Outcome::Optimal(b)) => {
            let a_safe = a.safe().unwrap().unwrap().value().approximate();
            let b_safe = b.safe().unwrap().unwrap().value().approximate();
            assert!((a_safe - b_safe).abs() < 1e-9, "{a_safe} vs {b_safe}");
            assert!(b_safe <= a_safe + 1e-9);
        }
        other => panic!("expected optimal solutions, got {other:?}"),
    }
    assert_eq!(
        tri_engine.dual().pricing().weights().provenance(),
        crate::dual::devex_weight::Provenance::Exact
    );
    // After solving on small LP, tableau edge weights are weighed exact norms (not stale 1.0).
    let tableau = tri_engine.tableau().unwrap();
    let mut any_non_unit = false;
    for (pos, _) in tableau.header() {
        let weight = tableau.edge_weight(&pos).unwrap();
        assert!(weight > 0.0 && weight.is_finite());
        if (weight - 1.0).abs() > 1e-6 {
            any_non_unit = true;
        }
    }
    assert!(any_non_unit);
}

#[test]
fn crash_triangular_handles_pre_solve_append_row() {
    let mut builder = builder::Builder::new();
    let x0 = builder.column(fixture::bounds(0, 10)).unwrap();
    let x1 = builder.column(fixture::bounds(0, 10)).unwrap();
    builder
        .row(fixture::terms([(x0, 1), (x1, 1)]), row::Range::Equal(6))
        .unwrap();
    let (builder, _) = builder
        .objective(fixture::terms([(x0, -1), (x1, -2)]))
        .unwrap();
    let built = Arc::new(builder.build());

    let mut engine = session::Session::new(
        built,
        policy::SimplexPolicy {
            dispatch: policy::DispatchPolicy {
                crash: policy::Crash::Triangular,
                ..policy::DispatchPolicy::default()
            },
            ..policy::SimplexPolicy::default()
        },
    );
    engine
        .append_row(fixture::terms([(x0, 1)]), row::Range::AtMost(4))
        .unwrap();
    assert_eq!(
        engine.dual().pricing().weights().provenance(),
        crate::dual::devex_weight::Provenance::Unweighed
    );

    let out = engine
        .solve(solve::Request {
            budget: solve::Budget::new(solve::Pivots::new(100)),
            cutoff: None,
            bound: solve::Bound::Each,
        })
        .unwrap();
    assert!(matches!(out, solve::Outcome::Optimal(_)));
    assert_eq!(
        engine.dual().pricing().weights().provenance(),
        crate::dual::devex_weight::Provenance::Exact
    );
}

#[test]
fn crash_pivot_zero_fallback_preserves_tightened_bounds_and_objective() {
    // Inject an initial Residual fault at pivot 0 on a crashed structural basis and verify
    // Session::solve falls back to slack cleanly while preserving caller tightenings, active
    // objective, work/diagnostic parity, and resetting proof multipliers.
    let mut builder = builder::Builder::new();
    let x0 = builder.column(fixture::bounds(0, 100)).unwrap();
    let x1 = builder.column(fixture::bounds(0, 100)).unwrap();
    builder
        .row(fixture::terms([(x0, 1), (x1, 1)]), row::Range::Equal(10))
        .unwrap();
    builder
        .row(fixture::terms([(x0, 1), (x1, -1)]), row::Range::AtLeast(2))
        .unwrap();
    let (mut builder, first) = builder
        .objective(fixture::terms([(x0, 1), (x1, 1)]))
        .unwrap();
    let second = builder
        .objective(fixture::terms([(x0, 2), (x1, 3)]))
        .unwrap();
    let built = Arc::new(builder.build());

    let settings = policy::SimplexPolicy {
        dispatch: policy::DispatchPolicy {
            crash: policy::Crash::Triangular,
            ..policy::DispatchPolicy::default()
        },
        ..policy::SimplexPolicy::default()
    };
    let mut crashed = session::Session::new(Arc::clone(&built), settings);
    let _ = crashed.tighten(x0, crate::bound::Side::Upper, 50).unwrap();
    let _ = crashed.tighten(x1, crate::bound::Side::Lower, 1).unwrap();
    crashed.activate(second).unwrap();
    assert_ne!(first, second);

    let mut baseline = session::Session::new(
        built,
        policy::SimplexPolicy {
            dispatch: policy::DispatchPolicy {
                crash: policy::Crash::Off,
                ..policy::DispatchPolicy::default()
            },
            ..policy::SimplexPolicy::default()
        },
    );
    let _ = baseline.tighten(x0, crate::bound::Side::Upper, 50).unwrap();
    let _ = baseline.tighten(x1, crate::bound::Side::Lower, 1).unwrap();
    baseline.activate(second).unwrap();

    let request = solve::Request {
        budget: solve::Budget::new(solve::Pivots::new(200)),
        cutoff: None,
        bound: solve::Bound::Each,
    };
    match (
        crashed.solve(request).unwrap(),
        baseline.solve(request).unwrap(),
    ) {
        (solve::Outcome::Optimal(a), solve::Outcome::Optimal(b)) => {
            let a_val = a.safe().unwrap().unwrap().value().approximate();
            let b_val = b.safe().unwrap().unwrap().value().approximate();
            assert!((a_val - b_val).abs() < 1e-9, "{a_val} vs {b_val}");
        }
        other => panic!("expected optimal solutions, got {other:?}"),
    }
    assert_eq!(crashed.counters().solves, 1);
    assert_eq!(
        crashed.counters().touched.linear.factor,
        crashed.diagnostics().algebra.factor
    );
    assert_eq!(
        crashed.counters().touched.passes.eliminated,
        crashed.diagnostics().algebra.eliminated
    );
    assert!(crashed.multipliers().is_none());
}

#[test]
fn crash_auto_places_triangular_blocks_without_steering_standins_across_ladder() {
    for k in [1_usize, 2, 3, 4, 8] {
        let mut builder = builder::Builder::new();
        let mut obj_terms = Vec::new();
        let mut xs = Vec::with_capacity(k);
        let mut frees = Vec::with_capacity(k);
        for idx in 0..k {
            let f = builder
                .steered(fixture::bounds(-10_000, 10_000), column::Steering::BOTH)
                .unwrap();
            let x = builder
                .steered(
                    fixture::bounds(1, 1000),
                    column::Steering::of(column::SideRole::Owned, column::SideRole::Steering),
                )
                .unwrap();
            let y = builder.column(fixture::bounds(0, 10)).unwrap();
            frees.push(f);
            xs.push(x);
            builder
                .row(fixture::terms([(f, 1), (x, 2)]), row::Range::Equal(8))
                .unwrap();
            builder
                .row(fixture::terms([(x, 1), (y, 1)]), row::Range::AtLeast(4))
                .unwrap();
            let w = i64::try_from(idx + 1).unwrap();
            obj_terms.extend([(f, 2), (x, 5 + (w % 3)), (y, 3)]);
        }
        let (builder, _) = builder.objective(fixture::terms(obj_terms)).unwrap();
        let built = Arc::new(builder.build());
        let scaling = scale::Scaling::new(&built);

        let placed = super::crash(&built, &scaling);
        let placed_count = placed.iter().filter(|e| e.is_some()).count();
        assert!(
            placed_count * 4 >= built.rows() as usize,
            "k={k} placed={placed_count} rows={}",
            built.rows()
        );

        let crashed_state = state::State::try_crash_auto(&built, &scaling).unwrap();
        // No nonbasic variable/logical should rest on a steering stand-in.
        for (var, status) in crashed_state.partition().statuses() {
            if matches!(status, state::partition::Status::Basic(_)) {
                continue;
            }
            let val = crashed_state.domain().rest(var, status).unwrap().unwrap();
            assert!(
                val.abs() < 1e12,
                "k={k} {var:?} at {status:?} rested on steering stand-in {val}"
            );
        }

        let req = solve::Request::new(solve::Budget::new(solve::Pivots::new(2_000)));
        let mut auto_eng = session::Session::new(
            Arc::clone(&built),
            policy::SimplexPolicy {
                dispatch: policy::DispatchPolicy {
                    crash: policy::Crash::Auto,
                    ..policy::DispatchPolicy::default()
                },
                ..policy::SimplexPolicy::default()
            },
        );
        let mut off_eng =
            session::Session::new(Arc::clone(&built), policy::SimplexPolicy::default());
        let solve::Outcome::Optimal(auto_view) = auto_eng.solve(req).unwrap() else {
            panic!("expected auto optimal for k={k}");
        };
        let solve::Outcome::Optimal(off_view) = off_eng.solve(req).unwrap() else {
            panic!("expected off optimal for k={k}");
        };
        assert_eq!(
            auto_view.safe().unwrap().unwrap().value(),
            off_view.safe().unwrap().unwrap().value()
        );
        assert!(
            auto_eng.counters().pivots <= off_eng.counters().pivots,
            "k={k} crash_auto pivots={} > off pivots={}",
            auto_eng.counters().pivots,
            off_eng.counters().pivots
        );
    }
}

#[test]
fn crash_bixby_skips_flip_inducing_boxed_placements_across_ladder() {
    for k in [1_usize, 2, 3, 4, 8] {
        let mut builder = builder::Builder::new();
        let mut obj_terms = Vec::new();
        for idx in 0..k {
            // Wide boxed block: positive-cost variable `c` alongside zero-cost boxed
            // neighbors in an equality row. Placing `c` with `cand_y > 0` would flip
            // zero-cost neighbors to Upper; dual-aware bixby_pass skips it.
            let c = builder.column(fixture::bounds(0, 10)).unwrap();
            let n1 = builder.column(fixture::bounds(0, 10)).unwrap();
            let n2 = builder.column(fixture::bounds(0, 10)).unwrap();
            let n3 = builder.column(fixture::bounds(0, 10)).unwrap();
            builder
                .row(
                    fixture::terms([(c, 1), (n1, 1), (n2, 1), (n3, 1)]),
                    row::Range::Equal(3),
                )
                .unwrap();
            builder
                .row(fixture::terms([(c, 1), (n1, 2)]), fixture::between(1, 15))
                .unwrap();
            let w = i64::try_from(idx + 1).unwrap();
            obj_terms.push((c, 5 + w));
        }
        let (builder, _) = builder.objective(fixture::terms(obj_terms)).unwrap();
        let built = builder.build();
        let scaling = scale::Scaling::new(&built);

        let mut state = state::State::try_crash(&built, &scaling).unwrap();
        let mut basis = crate::basis::Basis::new(&scaling, policy::SimplexPolicy::default());
        let mut dual = crate::dual::Dual::new(&scaling, policy::SimplexPolicy::default());
        let mut counters = crate::counter::Counters::default();
        let mut clk = milp_core::clock::DetClock::new(
            milp_core::clock::WorkerId::MAIN,
            milp_core::clock::FamilyWeights::default(),
        );
        dual.begin(&mut basis, solve::Pivots::new(100), None);
        dual.start(
            &mut basis,
            &mut state,
            &scaling,
            &mut counters,
            None,
            &mut clk,
        )
        .unwrap();
        let flips = state
            .placement()
            .flip_infeasible(policy::numerical::DUAL_FEASIBILITY)
            .unwrap();
        assert!(
            flips <= u32::try_from(k).unwrap(),
            "k={k} initial flips={flips} exceeded K"
        );
    }
}

#[test]
fn crash_from_placed_rests_displaced_at_most_logicals_at_finite_upper_bound() {
    let mut builder = builder::Builder::new();
    let f = builder
        .steered(fixture::bounds(-100, 100), column::Steering::BOTH)
        .unwrap();
    let x = builder.column(fixture::bounds(0, 10)).unwrap();
    builder
        .row(fixture::terms([(f, 1), (x, 1)]), row::Range::AtMost(5))
        .unwrap();
    builder
        .row(fixture::terms([(x, 1)]), row::Range::AtLeast(1))
        .unwrap();
    let (builder, _) = builder.objective(fixture::terms([(x, 3)])).unwrap();
    let built = builder.build();
    let scaling = scale::Scaling::new(&built);

    let crashed = state::State::try_crash(&built, &scaling).unwrap();
    // Row 0 logical (slot 2) is displaced by free column `f` (`c_f = 0`, `AtMost(5)`):
    // it must rest at Status::Upper (5), never Status::Lower (-2^53 steering).
    let logical0 = slot::Var::from_slot(2);
    assert_eq!(
        crashed.partition().status(logical0).unwrap(),
        state::partition::Status::Upper
    );
    assert_eq!(
        crashed
            .domain()
            .rest(logical0, state::partition::Status::Upper)
            .unwrap(),
        Some(5.0)
    );
}

#[test]
fn row_induces_bad_duals_handles_boxed_drift_and_bounded_scan_budget() {
    let mut builder = builder::Builder::new();
    let x0 = builder.column(fixture::bounds(0, 10)).unwrap();
    let x1 = builder.column(fixture::bounds(0, 10)).unwrap();
    builder
        .row(fixture::terms([(x0, 1), (x1, 1)]), row::Range::Equal(5))
        .unwrap();
    let (builder, _) = builder.objective(fixture::terms([(x0, 1)])).unwrap();
    let built = builder.build();
    let scaling = scale::Scaling::new(&built);

    let (profile, mut work) = super::Profile::build(&built, &scaling, 1, 2);
    // Slight negative drift within dual tolerance on a lower-rested boxed column should still
    // catch a push below -tol (not silently flip sign check to > tol).
    if let Some(d_slot) = work.d_est.get_mut(slot::Var::from(x1).slot()) {
        *d_slot = -0.5 * policy::numerical::DUAL_FEASIBILITY;
    }
    assert!(profile.row_induces_bad_duals(0, slot::Var::from(x0).slot(), 1.0, &mut work));

    // Exhausting scan budget fails closed in O(1) without scanning entries.
    work.dual_scan_budget = 0;
    assert!(profile.row_induces_bad_duals(0, slot::Var::from(x0).slot(), 1e-12, &mut work));
    assert_eq!(work.dual_scan_budget, 0);
}
