//! Unit tests for persistent [`Session`] orchestration, cuts, overlays, probes, barrier
//! crossover, and stopped dual bounds.

use milp_core::clock::{DetClock, FamilyWeights, RunControl, RunLimits, StopKind};
use milp_core::coord::{LpCol, LpRow, WorkerId};
use milp_core::domain::{BoundSide, Endpoint, Interval, ObjSense};
use milp_core::exec::Execution;
use milp_exact::value::Value;
use milp_exact::wide::Wide;

use super::Session;
use super::view::{ProbeBound, ProbeScratch};
use crate::basis::{NonbasicStatus, Status};
use crate::cert::{CertValue, DualFarkasCertificate, LpOutcome};
use crate::engine::ActiveRefs;
use crate::error::Error;
use crate::lp::{Col, CutRow, Model, SharedLpCore, WorkingView};
use crate::oneshot::solve;
use crate::policy::{Method, Policy, PresolveMode, ScalingMode};
use crate::simplex::{EdgeWeightEngine, EngineState, PhaseOutcome, SimplexWorkspace, SolveContext};

fn iv(lo: Option<i64>, hi: Option<i64>) -> Interval<i64> {
    let l = lo.map_or(Endpoint::Unbounded, Endpoint::Finite);
    let h = hi.map_or(Endpoint::Unbounded, Endpoint::Finite);
    Interval::new(l, h).expect("valid interval")
}

fn small_lp() -> Model {
    // min -x - y  s.t. 2x + y <= 4, x + 2y <= 4, x, y >= 0 -> opt (4/3, 4/3), obj = -8/3
    let mut b = Model::builder().with_sense(ObjSense::Minimize);
    let x = b.add_var(iv(Some(0), None), -1).expect("x");
    let y = b.add_var(iv(Some(0), None), -1).expect("y");
    let _ = b
        .add_row_with_entries(iv(None, Some(4)), &[(x, 2), (y, 1)])
        .expect("r0");
    let _ = b
        .add_row_with_entries(iv(None, Some(4)), &[(x, 1), (y, 2)])
        .expect("r1");
    b.build().expect("model")
}

fn infeasible_lp() -> Model {
    // x + y <= 1, x + y >= 3, x, y >= 0
    let mut b = Model::builder().with_sense(ObjSense::Minimize);
    let x = b.add_var(iv(Some(0), None), 1).expect("x");
    let y = b.add_var(iv(Some(0), None), 1).expect("y");
    let _ = b
        .add_row_with_entries(iv(None, Some(1)), &[(x, 1), (y, 1)])
        .expect("r0");
    let _ = b
        .add_row_with_entries(iv(Some(3), None), &[(x, 1), (y, 1)])
        .expect("r1");
    b.build().expect("model")
}

fn unbounded_lp() -> Model {
    // min -x  s.t. x - y <= 1, x, y >= 0 -> ray (1, 1)
    let mut b = Model::builder().with_sense(ObjSense::Minimize);
    let x = b.add_var(iv(Some(0), None), -1).expect("x");
    let y = b.add_var(iv(Some(0), None), 0).expect("y");
    let _ = b
        .add_row_with_entries(iv(None, Some(1)), &[(x, 1), (y, -1)])
        .expect("r0");
    b.build().expect("model")
}

fn run_control_unbounded(clock: &mut DetClock) -> RunControl<'_> {
    RunControl::new(clock, RunLimits::unbounded())
}

#[test]
fn session_solves_optimal_infeasible_unbounded_and_empty() {
    let policy = Policy::new();
    let mut clock = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut ctrl = run_control_unbounded(&mut clock);

    let opt_model = small_lp();
    let out = solve(&opt_model, &policy, &Execution::Inline, &mut ctrl).expect("opt");
    let LpOutcome::Optimal(cert) = out else {
        panic!("expected Optimal, got {out:?}");
    };
    cert.verify_against(&opt_model).expect("verify");
    let expected = CertValue::from_i64(-8)
        .checked_div(&CertValue::from_i64(3))
        .expect("-8/3");
    assert_eq!(cert.objective(), &expected);

    let inf_model = infeasible_lp();
    let out = solve(&inf_model, &policy, &Execution::Inline, &mut ctrl).expect("inf");
    let LpOutcome::Infeasible(cert) = out else {
        panic!("expected Infeasible, got {out:?}");
    };
    cert.verify_against(&inf_model).expect("verify");

    let unb_model = unbounded_lp();
    let out = solve(&unb_model, &policy, &Execution::Inline, &mut ctrl).expect("unb");
    let LpOutcome::Unbounded(cert) = out else {
        panic!("expected Unbounded, got {out:?}");
    };
    cert.verify_against(&unb_model).expect("verify");

    // Empty row model (m == 0)
    let mut b = Model::builder().with_sense(ObjSense::Minimize);
    let _ = b.add_var(iv(Some(2), Some(5)), 3).expect("x");
    let empty_rows = b.build().expect("m0");
    let out = solve(&empty_rows, &policy, &Execution::Inline, &mut ctrl).expect("m0 solve");
    let LpOutcome::Optimal(cert) = out else {
        panic!("expected Optimal for m=0, got {out:?}");
    };
    cert.verify_against(&empty_rows).expect("verify");
    assert_eq!(cert.objective(), &CertValue::from_i64(6));

    // Empty col model (n == 0), infeasible row
    let mut b = Model::builder().with_sense(ObjSense::Minimize);
    let _ = b.add_row(iv(Some(1), Some(2))).expect("r0");
    let empty_cols = b.build().expect("n0");
    let out = solve(&empty_cols, &policy, &Execution::Inline, &mut ctrl).expect("n0 solve");
    let LpOutcome::Infeasible(cert) = out else {
        panic!("expected Infeasible for n=0, got {out:?}");
    };
    cert.verify_against(&empty_cols).expect("verify");
}

#[test]
fn session_add_deactivate_compact_rows_enforce_cuts() {
    let model = small_lp();
    let mut session = Session::new(model, Policy::new().with_scaling(ScalingMode::Off)).expect("s");
    let mut clock = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut ctrl = run_control_unbounded(&mut clock);

    let root = session
        .solve(&Execution::Inline, &mut ctrl)
        .expect("root solve");
    assert_eq!(
        root.objective(),
        Some(
            &CertValue::from_i64(-8)
                .checked_div(&CertValue::from_i64(3))
                .expect("-8/3")
        )
    );

    let c1 = session
        .add_row(iv(None, Some(2)), &[(LpCol::new(0), 1), (LpCol::new(1), 1)])
        .expect("cut 1");
    let c2 = session
        .add_row(iv(None, Some(10)), &[(LpCol::new(0), 1)])
        .expect("cut 2");
    assert_eq!(session.active_cut_count(), 2);

    let cut_out = session
        .solve(&Execution::Inline, &mut ctrl)
        .expect("cut solve");
    assert_eq!(cut_out.objective(), Some(&CertValue::from_i64(-2)));

    assert!(session.deactivate_row(c1).expect("deactivate c1"));
    assert!(!session.deactivate_row(c1).expect("idempotent"));
    assert_eq!(session.active_cut_count(), 1);
    let removed = session.compact_rows();
    assert_eq!(removed, 1);
    assert_eq!(session.active_cuts(), vec![(LpRow::new(2), c2)]);

    let relaxed = session
        .solve(&Execution::Inline, &mut ctrl)
        .expect("relaxed solve");
    assert_eq!(
        relaxed.objective(),
        Some(
            &CertValue::from_i64(-8)
                .checked_div(&CertValue::from_i64(3))
                .expect("-8/3")
        )
    );
}

#[test]
fn session_fork_is_independent_and_preserves_parent() {
    let model = small_lp();
    let mut parent = Session::new(model, Policy::new()).expect("parent");
    let mut clock = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut ctrl = run_control_unbounded(&mut clock);
    let root = parent.solve(&Execution::Inline, &mut ctrl).expect("root");
    let root_obj = root.objective().cloned().expect("obj");

    let mut child = parent.fork();
    let _ = child
        .tighten_col(LpCol::new(0), BoundSide::Upper, Endpoint::Finite(1))
        .expect("tighten child");
    let child_out = child.solve(&Execution::Inline, &mut ctrl).expect("child");
    assert_eq!(
        child_out.objective(),
        Some(
            &CertValue::from_i64(-5)
                .checked_div(&CertValue::from_i64(2))
                .expect("-5/2")
        )
    );

    let parent_again = parent
        .solve(&Execution::Inline, &mut ctrl)
        .expect("parent again");
    assert_eq!(parent_again.objective(), Some(&root_obj));
}

#[test]
fn stopped_dual_bound_is_never_invalid() {
    let model = infeasible_lp();
    let mut session = Session::new(model, Policy::new()).expect("s");
    let mut clock = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut ctrl = RunControl::new(&mut clock, RunLimits::unbounded().with_iter_limit(0));
    let out = session
        .solve(&Execution::Inline, &mut ctrl)
        .expect("stopped");
    let LpOutcome::Stopped {
        kind: StopKind::IterLimit,
        dual_bound,
        ..
    } = out
    else {
        panic!("expected Stopped(IterLimit), got {out:?}");
    };
    if let Some(b) = dual_bound {
        // Weak duality holds even for infeasible LPs (finite lower bound is vacuous).
        let _ = b;
    }

    // Optimal model stopped after 0 iterations must satisfy dual_bound <= -8/3 if present.
    let opt = small_lp();
    let mut opt_session = Session::new(opt, Policy::new()).expect("opt");
    let mut clock2 = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut ctrl2 = RunControl::new(&mut clock2, RunLimits::unbounded().with_iter_limit(0));
    let expected_opt = CertValue::from_i64(-8)
        .checked_div(&CertValue::from_i64(3))
        .expect("-8/3");
    let out2 = opt_session
        .solve(&Execution::Inline, &mut ctrl2)
        .expect("opt stopped");
    match out2 {
        LpOutcome::Stopped { dual_bound, .. } => {
            if let Some(db) = dual_bound {
                assert!(
                    db <= expected_opt,
                    "invalid dual bound {db} > {expected_opt}"
                );
            }
        }
        LpOutcome::Optimal(cert) => assert_eq!(cert.objective(), &expected_opt),
        LpOutcome::Infeasible(_) | LpOutcome::Unbounded(_) | LpOutcome::DualInfeasible(_) => {
            panic!("unexpected outcome: {out2:?}");
        }
    }
}

#[test]
fn maximize_with_offset_stopped_dual_bound_is_sound() {
    // max 100 + x + y  s.t. 2x + y <= 4, x + 2y <= 4, x, y >= 0 -> opt 100 + 8/3 = 308/3
    let mut b = Model::builder().with_sense(ObjSense::Maximize);
    b.set_obj_offset(100).expect("offset");
    let x = b.add_var(iv(Some(0), None), 1).expect("x");
    let y = b.add_var(iv(Some(0), None), 1).expect("y");
    let _ = b
        .add_row_with_entries(iv(None, Some(4)), &[(x, 2), (y, 1)])
        .expect("r0");
    let _ = b
        .add_row_with_entries(iv(None, Some(4)), &[(x, 1), (y, 2)])
        .expect("r1");
    let model = b.build().expect("model");
    let expected_opt = CertValue::from_i64(308)
        .checked_div(&CertValue::from_i64(3))
        .expect("308/3");

    let mut session = Session::new(model, Policy::new()).expect("session");
    let mut clock = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut ctrl = RunControl::new(&mut clock, RunLimits::unbounded().with_iter_limit(0));
    let out = session.solve(&Execution::Inline, &mut ctrl).expect("solve");
    match out {
        LpOutcome::Stopped {
            dual_bound: Some(db),
            ..
        } => {
            // For Maximize, a valid dual bound is an UPPER bound (>= opt).
            assert!(
                db >= expected_opt,
                "invalid maximize dual bound {db} < {expected_opt}"
            );
        }
        LpOutcome::Stopped {
            dual_bound: None, ..
        } => {}
        LpOutcome::Optimal(cert) => assert_eq!(cert.objective(), &expected_opt),
        LpOutcome::Infeasible(_) | LpOutcome::Unbounded(_) | LpOutcome::DualInfeasible(_) => {
            panic!("unexpected outcome: {out:?}");
        }
    }
}

#[test]
fn probe_dual_restores_factor_and_state_on_stopped_infeasible_and_error() {
    let model = small_lp();
    let mut session = Session::new(model, Policy::new().with_scaling(ScalingMode::Off)).expect("s");
    let mut clock = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut ctrl = run_control_unbounded(&mut clock);
    let _ = session.solve(&Execution::Inline, &mut ctrl).expect("root");
    assert!(session.problem.warm().basis().has_factor());
    let snap = session.basis_snapshot().expect("snap");
    let p0 = session
        .tableau_view()
        .expect("tv")
        .unscaled_primal(LpCol::new(0))
        .expect("p0");

    // 1. Stopped probe (iter_limit = 0)
    let m = session.mark();
    let _ = session
        .tighten_col(LpCol::new(0), BoundSide::Upper, Endpoint::Finite(1))
        .expect("tighten");
    let mut stop_clock = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut stop_ctrl = RunControl::new(&mut stop_clock, RunLimits::unbounded().with_iter_limit(0));
    let stopped = session.probe_dual(&mut stop_ctrl).expect("stopped probe");
    assert!(matches!(stopped, LpOutcome::Stopped { .. }));
    assert!(session.problem.warm().basis().has_factor());
    assert_eq!(session.basis_snapshot().expect("snap"), snap);
    assert!(
        session
            .tableau_view()
            .expect("tv")
            .unscaled_primal(LpCol::new(0))
            .expect("p0 after stop")
            .total_cmp(&p0)
            .is_eq()
    );
    session.undo(m);

    // 2. Infeasible probe (x >= 2, y >= 2 violates 2x + y <= 4)
    let m2 = session.mark();
    let _ = session
        .tighten_col(LpCol::new(0), BoundSide::Lower, Endpoint::Finite(2))
        .expect("x>=2");
    let _ = session
        .tighten_col(LpCol::new(1), BoundSide::Lower, Endpoint::Finite(2))
        .expect("y>=2");
    let inf = session.probe_dual(&mut ctrl).expect("inf probe");
    assert!(matches!(inf, LpOutcome::Infeasible(_)));
    assert!(session.problem.warm().basis().has_factor());
    assert_eq!(session.basis_snapshot().expect("snap"), snap);
    assert!(
        session
            .tableau_view()
            .expect("tv")
            .unscaled_primal(LpCol::new(0))
            .expect("p0 after inf")
            .total_cmp(&p0)
            .is_eq()
    );
    session.undo(m2);
}

#[test]
fn restore_basis_rejects_dimension_mismatch_atomically() {
    let model = small_lp();
    let mut session = Session::new(model, Policy::new()).expect("s");
    let mut clock = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut ctrl = run_control_unbounded(&mut clock);
    let _ = session.solve(&Execution::Inline, &mut ctrl).expect("root");
    let stale_snap = session.basis_snapshot().expect("stale");

    let _ = session
        .add_row(iv(None, Some(2)), &[(LpCol::new(0), 1), (LpCol::new(1), 1)])
        .expect("cut");
    let _ = session
        .solve(&Execution::Inline, &mut ctrl)
        .expect("cut solve");
    let active_snap = session.basis_snapshot().expect("active");
    assert!(session.problem.warm().basis().has_factor());

    let err = session.restore_basis(&stale_snap);
    assert_eq!(err, Err(Error::DimensionMismatch));
    assert_eq!(session.basis_snapshot().expect("active2"), active_snap);
    assert!(session.problem.warm().basis().has_factor());
}

#[cfg(feature = "bigint")]
#[test]
fn session_certifies_with_bigint_escalation() {
    // 2x2 system with large coprime integer entries whose exact solution fits cleanly in
    // Rational while exercising bigint certification path cleanly.
    let big = 1_000_000_000_000_i64;
    let mut b = Model::builder().with_sense(ObjSense::Minimize);
    let x = b.add_var(iv(Some(0), None), -1).expect("x");
    let y = b.add_var(iv(Some(0), None), -1).expect("y");
    let _ = b
        .add_row_with_entries(iv(Some(big + 1), Some(big + 1)), &[(x, big), (y, 1)])
        .expect("r0");
    let _ = b
        .add_row_with_entries(iv(Some(big + 2), Some(big + 2)), &[(x, 1), (y, big + 1)])
        .expect("r1");
    let model = b.build().expect("model");
    let mut clock = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut ctrl = run_control_unbounded(&mut clock);
    let out = solve(&model, &Policy::new(), &Execution::Inline, &mut ctrl).expect("solve");
    let LpOutcome::Optimal(cert) = out else {
        panic!("expected Optimal, got {out:?}");
    };
    cert.verify_against(&model).expect("verify");
    assert_eq!(cert.objective(), &CertValue::from_i64(-2));
}

#[test]
fn barrier_strategy_certifies_optimal_infeasible_and_unbounded() {
    let barrier_pol = Policy::new().with_method(Method::Barrier);
    let exec = Execution::Inline;

    let mut clock = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut ctrl = run_control_unbounded(&mut clock);
    let opt = solve(&small_lp(), &barrier_pol, &exec, &mut ctrl).expect("opt");
    assert!(matches!(opt, LpOutcome::Optimal(_)));
    let expected = CertValue::from_value(
        Value::new(Wide::from_i64(-8), Wide::from_i64(3)).expect("valid -8/3"),
    );
    assert_eq!(opt.objective(), Some(&expected));

    let mut clock = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut ctrl = run_control_unbounded(&mut clock);
    let inf = solve(&infeasible_lp(), &barrier_pol, &exec, &mut ctrl).expect("inf");
    assert!(matches!(inf, LpOutcome::Infeasible(_)));

    let mut clock = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut ctrl = run_control_unbounded(&mut clock);
    let unb_model = unbounded_lp();
    let unb = solve(&unb_model, &barrier_pol, &exec, &mut ctrl).expect("unb");
    match unb {
        LpOutcome::Unbounded(cert) => cert.verify_against(&unb_model).expect("verify unb"),
        LpOutcome::DualInfeasible(cert) => cert.verify_against(&unb_model).expect("verify df"),
        other @ (LpOutcome::Optimal(_) | LpOutcome::Infeasible(_) | LpOutcome::Stopped { .. }) => {
            panic!("expected Unbounded/DualInfeasible, got {other:?}");
        }
    }
}

#[test]
fn solve_with_barrier_invalidates_stale_edge_weights() {
    let model = small_lp();
    let dual_pol = Policy::new().with_method(Method::Dual);
    let mut session = Session::new(model, dual_pol).expect("session");
    let exec = Execution::Inline;

    // Warm up session so dual/primal edge weights are initialized against a simplex basis.
    let mut c1 = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut ct1 = run_control_unbounded(&mut c1);
    let first = session.solve(&exec, &mut ct1).expect("first");
    assert!(matches!(first, LpOutcome::Optimal(_)));

    // Run barrier + crossover directly on the same session carrying stale initialized weights.
    let mut c2 = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut ct2 = run_control_unbounded(&mut c2);
    let barrier_pol = Policy::new().with_method(Method::Barrier);
    let (core, lp, view, warm) = session.problem.split_solve();
    let second = ActiveRefs {
        core,
        lp,
        view,
        has_cuts: false,
    }
    .run_barrier(warm, &mut session.ws, &barrier_pol, &mut ct2)
    .expect("barrier")
    .outcome;
    let expected = CertValue::from_value(
        Value::new(Wide::from_i64(-8), Wide::from_i64(3)).expect("valid -8/3"),
    );
    assert_eq!(second.objective(), Some(&expected));
}

#[test]
fn barrier_crossover_certifies_grid_and_dense_column_lps() {
    let barrier_pol = Policy::new().with_method(Method::Barrier);
    let exec = Execution::Inline;

    // 1. Medium sparse grid LP (10x10 nodes, 180 edge constraints):
    //    min -sum x_u  s.t. x_u + x_v <= 2 on edges, 0 <= x_u <= 2 -> exact opt = -100.
    let side = 10;
    let dim = side * side;
    let mut g = Model::builder().with_sense(ObjSense::Minimize);
    let xs: Vec<_> = (0..dim)
        .map(|_| g.add_var(iv(Some(0), Some(2)), -1).expect("x"))
        .collect();
    for r in 0..side {
        for c in 0..side {
            let u = r * side + c;
            if c + 1 < side {
                let _ = g
                    .add_row_with_entries(
                        iv(None, Some(2)),
                        &[(*xs.get(u).expect("u"), 1), (*xs.get(u + 1).expect("r"), 1)],
                    )
                    .expect("h");
            }
            if r + 1 < side {
                let _ = g
                    .add_row_with_entries(
                        iv(None, Some(2)),
                        &[
                            (*xs.get(u).expect("u"), 1),
                            (*xs.get(u + side).expect("d"), 1),
                        ],
                    )
                    .expect("v");
            }
        }
    }
    let grid = g.build().expect("grid");
    let mut clock = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut ctrl = run_control_unbounded(&mut clock);
    let LpOutcome::Optimal(grid_cert) =
        solve(&grid, &barrier_pol, &exec, &mut ctrl).expect("grid barrier+crossover")
    else {
        panic!("expected Optimal certificate on grid LP");
    };
    grid_cert.verify_against(&grid).expect("grid cert verify");
    assert_eq!(grid_cert.objective(), &CertValue::from_i64(-100));

    // 2. Dense-column LP (80 rows, 1 full dense linking column -> triggers DenseSplit + SMW):
    //    min -sum x_i - 2*d  s.t. x_i + x_{i-1} + d <= 5, 0 <= x_i, d <= 10 -> exact opt = -200.
    let rows = 80;
    let mut d = Model::builder().with_sense(ObjSense::Minimize);
    let mut vars = Vec::with_capacity(rows);
    for _ in 0..rows {
        vars.push(d.add_var(iv(Some(0), Some(10)), -1).expect("x"));
    }
    let dense = d.add_var(iv(Some(0), Some(10)), -2).expect("dense");
    for (i, &xi) in vars.iter().enumerate() {
        let mut entries = vec![(xi, 1), (dense, 1)];
        if let Some(prev) = i.checked_sub(1).and_then(|idx| vars.get(idx)) {
            entries.push((*prev, 1));
        }
        let _ = d
            .add_row_with_entries(iv(None, Some(5)), &entries)
            .expect("row");
    }
    let dense_model = d.build().expect("dense");
    let mut clock2 = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut ctrl2 = run_control_unbounded(&mut clock2);
    let LpOutcome::Optimal(dense_cert) =
        solve(&dense_model, &barrier_pol, &exec, &mut ctrl2).expect("dense barrier+crossover")
    else {
        panic!("expected Optimal certificate on dense-column LP");
    };
    dense_cert
        .verify_against(&dense_model)
        .expect("dense cert verify");
    assert_eq!(dense_cert.objective(), &CertValue::from_i64(-200));
}

#[test]
fn free_variable_unbounded_lp_certifies_all_modes() {
    let mut b = Model::builder().with_sense(ObjSense::Minimize);
    let unb_free = b.add_var(iv(None, None), -1).expect("free");
    let unb_x = b.add_var(iv(Some(0), None), -2).expect("x");
    let unb_y = b.add_var(iv(Some(0), None), 1).expect("y");
    let unb_box = b.add_var(iv(Some(1), Some(4)), -3).expect("box");
    let unb_hi = b.add_var(iv(None, Some(2)), 2).expect("hi");
    let _ = b
        .add_row_with_entries(
            iv(Some(2), Some(2)),
            &[(unb_free, 1), (unb_x, -1), (unb_y, 1)],
        )
        .expect("r0");
    let _ = b
        .add_row_with_entries(
            iv(Some(1), None),
            &[(unb_free, 1), (unb_x, 1), (unb_box, 1), (unb_hi, -1)],
        )
        .expect("r1");
    let model = b.build().expect("model");
    let exec = Execution::Inline;

    for (presolve, engine) in [
        (PresolveMode::Off, Method::Dual),
        (PresolveMode::Off, Method::Primal),
        (PresolveMode::Off, Method::Auto),
        (PresolveMode::Standard, Method::Auto),
    ] {
        let policy = Policy::new().with_presolve(presolve).with_method(engine);
        let mut clock = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
        let mut ctrl = run_control_unbounded(&mut clock);
        let out = solve(&model, &policy, &exec, &mut ctrl);
        assert!(
            matches!(out, Ok(LpOutcome::Unbounded(_))),
            "expected Unbounded for presolve={presolve:?}, engine={engine:?}, got {out:?}"
        );
    }

    // Warm handoff from Dual Phase-I exit into Primal must not freeze doubly-bounded box vars.
    let mut b2 = Model::builder().with_sense(ObjSense::Minimize);
    let z_free = b2.add_var(iv(None, None), -1).expect("z_free");
    let z_box = b2.add_var(iv(Some(0), Some(5)), -10).expect("z_box");
    let z_hi = b2.add_var(iv(None, Some(3)), 4).expect("z_hi");
    let _ = b2
        .add_row_with_entries(iv(Some(0), Some(0)), &[(z_free, 1), (z_hi, -1)])
        .expect("z_r0");
    let _ = b2
        .add_row_with_entries(iv(None, Some(6)), &[(z_box, 1)])
        .expect("z_r1");
    let m2 = b2.build().expect("m2");
    let policy = Policy::new().with_presolve(PresolveMode::Off);
    let core = SharedLpCore::new(m2, &policy).expect("core");
    let view = WorkingView::from_model(core.model());
    let mut state = EngineState::logical(view, &policy).expect("st");
    let row_count = state.basis.partition().row_count();
    let col_count = state.basis.partition().col_count();
    let col_u32 = state.basis.partition().col_count_u32();
    let mut dual_w = EdgeWeightEngine::new(
        policy.pricing(),
        row_count,
        col_u32,
        milp_core::units::PositiveFiniteF64::new(policy.min_edge_weight()).expect("floor"),
    )
    .expect("dw");
    let mut primal_w = EdgeWeightEngine::new(
        policy.pricing(),
        col_count,
        col_u32,
        milp_core::units::PositiveFiniteF64::new(policy.min_edge_weight()).expect("floor"),
    )
    .expect("pw");
    let mut ws = SimplexWorkspace::new();
    let mut clock = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut ctrl = run_control_unbounded(&mut clock);
    let ctx = SolveContext::new(core.scaled(), view, &policy);
    let d_out = state
        .solve_dual(ctx, &mut dual_w, &mut ws, &mut ctrl)
        .expect("dual");
    assert!(matches!(d_out, PhaseOutcome::DualInfeasible { .. }));
    let box_col = Col::structural(z_box);
    let hi_col = Col::structural(z_hi);
    assert_ne!(
        state.basis.partition().status(box_col),
        Some(Status::Nonbasic(NonbasicStatus::Fixed)),
        "non-fixed doubly-bounded column must not exit Phase-I as Status::Nonbasic(NonbasicStatus::Fixed)"
    );
    assert_ne!(
        state.basis.partition().status(hi_col),
        Some(Status::Nonbasic(NonbasicStatus::AtLower)),
        "(-inf, b] column must not exit Phase-I as Status::Nonbasic(NonbasicStatus::AtLower)"
    );
    let p_out = state
        .solve_primal(ctx, &mut primal_w, &mut ws, &mut ctrl)
        .expect("primal_handoff");
    assert!(matches!(p_out, PhaseOutcome::DualInfeasible { .. }));
}

#[test]
fn ensure_materialized_and_restore_basis_sanitize_nonbasic_statuses() {
    use crate::basis::Status;

    let mut b = Model::builder().with_sense(ObjSense::Minimize);
    let x = b.add_var(iv(Some(0), None), -1).expect("x");
    let y = b.add_var(iv(Some(0), Some(5)), -1).expect("y");
    let _ = b
        .add_row_with_entries(iv(None, Some(10)), &[(x, 1), (y, 1)])
        .expect("r0");
    let mut session = Session::new(
        b.build().expect("model"),
        Policy::new().with_scaling(ScalingMode::Off),
    )
    .expect("s");
    let set_status = |sess: &mut Session, col: Col, st: NonbasicStatus| {
        sess.problem.ensure_materialized(&sess.policy).expect("mat");
        let mut part = sess.problem.warm().basis().partition().clone();
        part.set_nonbasic_status(col, st).expect("set status");
        sess.restore_basis(&part.snapshot()).expect("install");
    };
    let status_of = |sess: &Session, col: LpCol| {
        sess.problem
            .warm()
            .basis()
            .partition()
            .status(Col::structural(col))
    };

    let m1 = session.mark();
    assert!(
        session
            .tighten_col(x, BoundSide::Upper, Endpoint::Finite(3))
            .expect("x <= 3")
    );
    set_status(&mut session, Col::structural(x), NonbasicStatus::AtUpper);
    let child_upper_snap = session.basis_snapshot().expect("upper");
    session.undo(m1);
    session
        .problem
        .ensure_materialized(&session.policy)
        .expect("mat undo1");
    assert_eq!(
        status_of(&session, x),
        Some(Status::Nonbasic(NonbasicStatus::AtLower))
    );

    let m2 = session.mark();
    assert!(
        session
            .tighten_col(y, BoundSide::Lower, Endpoint::Finite(2))
            .expect("y >= 2")
    );
    assert!(
        session
            .tighten_col(y, BoundSide::Upper, Endpoint::Finite(2))
            .expect("y <= 2")
    );
    set_status(&mut session, Col::structural(y), NonbasicStatus::Fixed);
    let child_fixed_snap = session.basis_snapshot().expect("fixed");
    session.undo(m2);
    session
        .problem
        .ensure_materialized(&session.policy)
        .expect("mat undo2");
    assert_eq!(
        status_of(&session, y),
        Some(Status::Nonbasic(NonbasicStatus::AtLower))
    );

    session
        .restore_basis(&child_upper_snap)
        .expect("restore upper snap");
    assert_eq!(
        status_of(&session, x),
        Some(Status::Nonbasic(NonbasicStatus::AtLower))
    );
    session
        .restore_basis(&child_fixed_snap)
        .expect("restore fixed snap");
    assert_eq!(
        status_of(&session, y),
        Some(Status::Nonbasic(NonbasicStatus::AtLower))
    );
    let mut cw = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut ctrl_warm = run_control_unbounded(&mut cw);
    session.policy = session.policy.with_method(Method::Dual);
    assert!(
        session
            .solve(&Execution::Inline, &mut ctrl_warm)
            .expect("dual")
            .is_certified_terminal()
    );
    session.policy = session.policy.with_method(Method::Primal);
    assert!(
        session
            .solve(&Execution::Inline, &mut ctrl_warm)
            .expect("primal")
            .is_certified_terminal()
    );

    let _ = session
        .add_row(iv(None, Some(8)), &[(x, 1)])
        .expect("add cut");
    session
        .problem
        .ensure_materialized(&session.policy)
        .expect("mat cut");
    session
        .problem
        .warm()
        .basis()
        .partition()
        .validate()
        .expect("migrated partition valid");
    assert!(matches!(
        status_of(&session, x),
        Some(
            Status::Basic(_) | Status::Nonbasic(NonbasicStatus::AtLower | NonbasicStatus::AtUpper)
        )
    ));
}

#[test]
fn ensure_materialized_sanitizes_free_to_bounded_status() {
    use crate::basis::Status;

    let mut bf = Model::builder().with_sense(ObjSense::Minimize);
    let fx = bf.add_var(iv(None, None), 0).expect("fx");
    let _ = bf
        .add_row_with_entries(iv(None, Some(5)), &[(fx, 1)])
        .expect("rf");
    let mut sf = Session::new(
        bf.build().expect("mf"),
        Policy::new().with_scaling(ScalingMode::Off),
    )
    .expect("sf");
    let mf = sf.mark();
    sf.problem.ensure_materialized(&sf.policy).expect("mat");
    let mut part = sf.problem.warm().basis().partition().clone();
    part.set_nonbasic_status(Col::structural(fx), NonbasicStatus::Free)
        .expect("free");
    sf.restore_basis(&part.snapshot()).expect("install");
    assert!(
        sf.tighten_col(fx, BoundSide::Lower, Endpoint::Finite(1))
            .expect("fx >= 1")
    );
    assert!(
        sf.tighten_col(fx, BoundSide::Upper, Endpoint::Finite(4))
            .expect("fx <= 4")
    );
    sf.problem.ensure_materialized(&sf.policy).expect("mat f1");
    assert_eq!(
        sf.problem
            .warm()
            .basis()
            .partition()
            .status(Col::structural(fx)),
        Some(Status::Nonbasic(NonbasicStatus::AtLower))
    );
    let mut cf = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut ctrlf = run_control_unbounded(&mut cf);
    sf.policy = sf.policy.with_method(Method::Dual);
    assert!(
        sf.solve(&Execution::Inline, &mut ctrlf)
            .expect("dual")
            .is_certified_terminal()
    );
    sf.policy = sf.policy.with_method(Method::Primal);
    assert!(
        sf.solve(&Execution::Inline, &mut ctrlf)
            .expect("primal")
            .is_certified_terminal()
    );
    sf.undo(mf);
    sf.problem
        .ensure_materialized(&sf.policy)
        .expect("mat f undo");
}

#[test]
fn bug1_mid_batch_cut_errors_leave_cuts_and_dirty_untouched() {
    let model = small_lp();
    let mut session = Session::new(model, Policy::new().with_scaling(ScalingMode::Off)).expect("s");
    let mut clk = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut ctrl = run_control_unbounded(&mut clk);
    let _ = session.solve(&Execution::Inline, &mut ctrl).expect("root");

    let c0 = session
        .add_row(iv(None, Some(2)), &[(LpCol::new(0), 1), (LpCol::new(1), 1)])
        .expect("c0");
    let _ = session
        .solve(&Execution::Inline, &mut ctrl)
        .expect("solve c0");
    assert_eq!(session.active_cut_count(), 1);
    assert_eq!(session.active_cuts(), vec![(LpRow::new(2), c0)]);

    // Mid-batch add_rows error (duplicate col in second row) leaves cut table unchanged.
    let valid_entries = [(LpCol::new(0), 1_i64)];
    let dup_entries = [(LpCol::new(0), 1_i64), (LpCol::new(0), 2_i64)];
    let add_err = session.add_rows(&[
        CutRow {
            bounds: iv(None, Some(5)),
            entries: &valid_entries,
        },
        CutRow {
            bounds: iv(None, Some(5)),
            entries: &dup_entries,
        },
    ]);
    assert!(add_err.is_err());
    assert_eq!(session.active_cut_count(), 1);
    assert_eq!(session.active_cuts(), vec![(LpRow::new(2), c0)]);

    // Mid-batch deactivate_rows error (unknown id in second position) leaves c0 active.
    let bogus = milp_core::coord::CutId::new(999);
    let deact_err = session.deactivate_rows(&[c0, bogus]);
    assert_eq!(deact_err, Err(Error::UnknownCut(bogus)));
    assert_eq!(session.active_cut_count(), 1);
    assert_eq!(session.active_cuts(), vec![(LpRow::new(2), c0)]);
}

#[test]
fn bug2_probe_dual_bound_includes_nonzero_obj_offset_for_min_and_max() {
    for (sense, offset, expected_approx) in [
        (ObjSense::Minimize, 100_i64, 100.0 - 8.0 / 3.0),
        (ObjSense::Maximize, 50_i64, 50.0 + 8.0 / 3.0),
    ] {
        let mut b = Model::builder().with_sense(sense);
        b.set_obj_offset(offset).expect("offset");
        let obj_coeff = match sense {
            ObjSense::Minimize => -1,
            ObjSense::Maximize => 1,
        };
        let x = b.add_var(iv(Some(0), None), obj_coeff).expect("x");
        let y = b.add_var(iv(Some(0), None), obj_coeff).expect("y");
        let _ = b
            .add_row_with_entries(iv(None, Some(4)), &[(x, 2), (y, 1)])
            .expect("r0");
        let _ = b
            .add_row_with_entries(iv(None, Some(4)), &[(x, 1), (y, 2)])
            .expect("r1");
        let model = b.build().expect("model");
        let mut session =
            Session::new(model, Policy::new().with_scaling(ScalingMode::Off)).expect("session");
        let mut pscratch = ProbeScratch::new();
        let mut clk = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
        let mut ctrl = run_control_unbounded(&mut clk);
        let bound = session
            .probe_dual_bound(&mut pscratch, &mut ctrl)
            .expect("probe");
        let ProbeBound::DualBound(val) = bound else {
            panic!("expected DualBound for {sense:?}, got {bound:?}");
        };
        assert!(
            (val.get() - expected_approx).abs() < 1e-6,
            "sense={sense:?}: got {}, expected {expected_approx}",
            val.get()
        );
    }
}

#[test]
fn sound1_dual_farkas_outcome_verifies_and_is_certified_terminal() {
    // Infeasible + improving recession ray: x0, x1 >= 0, x0 + x1 <= 1, x0 + x1 >= 2, x2 >= 0, min -x2.
    let mut b = Model::builder().with_sense(ObjSense::Minimize);
    let x0 = b.add_var(iv(Some(0), None), 0).expect("x0");
    let x1 = b.add_var(iv(Some(0), None), 0).expect("x1");
    let x2 = b.add_var(iv(Some(0), None), -1).expect("x2");
    let _ = b
        .add_row_with_entries(iv(None, Some(1)), &[(x0, 1), (x1, 1)])
        .expect("r0");
    let _ = b
        .add_row_with_entries(iv(Some(2), None), &[(x0, 1), (x1, 1)])
        .expect("r1");
    let model = b.build().expect("model");
    let cert = DualFarkasCertificate::verify(&model, vec![(x2, CertValue::ONE)]).expect("valid");
    cert.verify_against(&model).expect("re-verify");
    assert!(LpOutcome::DualInfeasible(cert).is_certified_terminal());
    assert!(DualFarkasCertificate::verify(&model, vec![(x0, CertValue::ONE)]).is_err());
    assert!(DualFarkasCertificate::verify(&model, vec![(x2, CertValue::from_i64(-1))]).is_err());
}

#[test]
fn edge4_probe_dual_bound_preserves_cold_basis_and_reuses_scratch() {
    let model = small_lp();
    let mut session = Session::new(model, Policy::new().with_scaling(ScalingMode::Off)).expect("s");
    assert!(session.problem.warm().is_cold_basis());

    let mut scratch = ProbeScratch::new();
    let mut clk = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut ctrl = run_control_unbounded(&mut clk);
    let b1 = session
        .probe_dual_bound(&mut scratch, &mut ctrl)
        .expect("probe 1");
    assert!(matches!(b1, ProbeBound::DualBound(_)));
    assert!(
        session.problem.warm().is_cold_basis(),
        "probe_dual_bound on cold session must preserve cold_basis"
    );
    assert!(
        !session.problem.warm().basis().has_factor(),
        "probe_dual_bound must restore the pre-probe unfactored cold basis"
    );
    assert!(
        scratch
            .saved
            .as_ref()
            .is_some_and(|s| s.cold_basis() && s.has_factor()),
        "std::mem::swap must retain WarmSnapshot with the probe's LU factor inside ProbeScratch"
    );
    let rho_len_after_first = scratch.ws.rho.len();
    assert!(rho_len_after_first >= 2);
    let b2 = session
        .probe_dual_bound(&mut scratch, &mut ctrl)
        .expect("probe 2");
    assert_eq!(b1, b2);
    assert!(session.problem.warm().is_cold_basis());
    assert!(scratch.saved.is_some());
    assert_eq!(scratch.ws.rho.len(), rho_len_after_first);
}

#[test]
fn inv2_tableau_view_and_active_cuts_reflect_pending_mutations() {
    let model = small_lp();
    let mut session = Session::new(model, Policy::new().with_scaling(ScalingMode::Off)).expect("s");
    let mut clk = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut ctrl = run_control_unbounded(&mut clk);
    let _ = session.solve(&Execution::Inline, &mut ctrl).expect("root");

    let c0 = session
        .add_row(iv(None, Some(2)), &[(LpCol::new(0), 1), (LpCol::new(1), 1)])
        .expect("c0");
    // Live active_cuts matches active_cut_count BEFORE materialization.
    assert_eq!(session.active_cut_count(), 1);
    assert_eq!(session.active_cuts(), vec![(LpRow::new(2), c0)]);

    // tableau_view(&mut self) materializes pending cuts immediately.
    {
        let tv = session.tableau_view().expect("tv");
        assert_eq!(
            tv.row_source(LpRow::new(2)),
            Some(super::LpRowSource::Cut(c0))
        );
    }

    assert!(session.deactivate_row(c0).expect("deact"));
    assert_eq!(session.active_cut_count(), 0);
    assert!(session.active_cuts().is_empty());
    let tv_after = session.tableau_view().expect("tv after");
    assert_eq!(tv_after.row_source(LpRow::new(2)), None);
}

#[test]
fn set_objective_override_is_atomic_on_error() {
    let model = small_lp();
    let policy = Policy::new()
        .with_scaling(ScalingMode::Off)
        .with_method(Method::Dual);
    let mut session = Session::new(model, policy).expect("session");
    session.set_objective_override(&[0, -1]).expect("valid ov");
    // Second entry is invalid (`i64::MIN`); prior override [0, -1] must stay intact.
    assert!(session.set_objective_override(&[-5, i64::MIN]).is_err());
    let mut clk = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut ctrl = run_control_unbounded(&mut clk);
    let out = session.solve(&Execution::Inline, &mut ctrl).expect("solve");
    assert_eq!(out.objective(), Some(&CertValue::from_i64(-2)));
}

#[test]
fn o1_tighten_and_undo_sanitize_nonbasic_statuses() {
    use crate::basis::Status;

    let mut b = Model::builder().with_sense(ObjSense::Minimize);
    let x = b.add_var(iv(Some(0), None), -1).expect("x");
    let _ = b
        .add_row_with_entries(iv(None, Some(5)), &[(x, 1)])
        .expect("r0");
    let mut session = Session::new(
        b.build().expect("model"),
        Policy::new().with_scaling(ScalingMode::Off),
    )
    .expect("session");
    let m0 = session.mark();
    assert!(
        session
            .tighten_col(x, BoundSide::Upper, Endpoint::Finite(3))
            .expect("x <= 3")
    );
    let mut part = session.problem.warm().basis().partition().clone();
    part.set_nonbasic_status(Col::structural(x), NonbasicStatus::AtUpper)
        .expect("at upper");
    session.restore_basis(&part.snapshot()).expect("restore");
    assert_eq!(
        session
            .problem
            .warm()
            .basis()
            .partition()
            .status(Col::structural(x)),
        Some(Status::Nonbasic(NonbasicStatus::AtUpper))
    );
    // Tightening lower bound to 3 makes x fixed -> O(1) sanitize updates status immediately.
    assert!(
        session
            .tighten_col(x, BoundSide::Lower, Endpoint::Finite(3))
            .expect("x >= 3")
    );
    assert_eq!(
        session
            .problem
            .warm()
            .basis()
            .partition()
            .status(Col::structural(x)),
        Some(Status::Nonbasic(NonbasicStatus::Fixed))
    );
    // Invalid bound (x >= 4 > 3) leaves both overlay and status untouched.
    assert!(
        session
            .tighten_col(x, BoundSide::Lower, Endpoint::Finite(4))
            .is_err()
    );
    assert_eq!(
        session
            .problem
            .warm()
            .basis()
            .partition()
            .status(Col::structural(x)),
        Some(Status::Nonbasic(NonbasicStatus::Fixed))
    );
    // Undo back to mark reverts [0, +inf) and sanitizes status back to AtLower.
    session.undo(m0);
    assert_eq!(
        session
            .problem
            .warm()
            .basis()
            .partition()
            .status(Col::structural(x)),
        Some(Status::Nonbasic(NonbasicStatus::AtLower))
    );
}
