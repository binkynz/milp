use milp_core::clock::{
    CounterFamily, Deadline, DetClock, FamilyWeights, RunControl, RunLimits, WorkMark,
};
use milp_core::coord::{LpCol, LpRow, WorkerId};
use milp_core::domain::{Endpoint, Interval, ObjSense};
use milp_core::exec::Execution;
use milp_core::index::IndexVec;
use milp_exact::value::Value;
#[cfg(feature = "bigint")]
use milp_exact::wide::Wide;
use proptest::prelude::*;

use super::basis_map::BasisMap;
use super::dualize::DualizedModel;
use super::ops::{RecoveryOp, SubstituteFreeColOp};
use super::postsolve::{Postsolve, PrimalPostsolve};
use super::state::PresolveState;
use super::{Orientation, PresolvePassId, PresolveResult, PresolveWorkspace};
use crate::basis::{NonbasicStatus, Partition, Status};
use crate::cert::{CertValue, FarkasCertificate, OptimalityCertificate, Verifier as value};
use crate::error::{CertError, Error};
use crate::lp::{Col, Model};
use crate::policy::{Policy, PresolveMode};
use crate::session::{LpOutcome, Session, solve};

fn clock() -> DetClock {
    DetClock::new(WorkerId::MAIN, FamilyWeights::default())
}

fn exec_single() -> Execution {
    Execution::Inline
}

fn fin(lo: i64, hi: i64) -> Interval<i64> {
    Interval::new(Endpoint::Finite(lo), Endpoint::Finite(hi)).unwrap()
}

fn ge(lo: i64) -> Interval<i64> {
    Interval::new(Endpoint::Finite(lo), Endpoint::Unbounded).unwrap()
}

fn le(hi: i64) -> Interval<i64> {
    Interval::new(Endpoint::Unbounded, Endpoint::Finite(hi)).unwrap()
}

fn free() -> Interval<i64> {
    Interval::new(Endpoint::Unbounded, Endpoint::Unbounded).unwrap()
}

fn assert_presolve_matches_off(model: &Model) {
    let mut c_on = clock();
    let mut ctrl_on = RunControl::new(&mut c_on, RunLimits::unbounded());
    let pol_on = Policy::new().with_presolve(PresolveMode::Standard);
    let out_on = solve(model, &pol_on, &exec_single(), &mut ctrl_on).unwrap();

    let mut c_off = clock();
    let mut ctrl_off = RunControl::new(&mut c_off, RunLimits::unbounded());
    let pol_off = Policy::new().with_presolve(PresolveMode::Off);
    let out_off = solve(model, &pol_off, &exec_single(), &mut ctrl_off).unwrap();

    match (&out_on, &out_off) {
        (LpOutcome::Optimal(a), LpOutcome::Optimal(b)) => {
            assert_eq!(a.objective(), b.objective(), "objective mismatch");
        }
        (LpOutcome::Infeasible(_), LpOutcome::Infeasible(_))
        | (LpOutcome::Unbounded(_), LpOutcome::Unbounded(_))
        | (
            LpOutcome::DualInfeasible(_),
            LpOutcome::Unbounded(_) | LpOutcome::Infeasible(_) | LpOutcome::DualInfeasible(_),
        )
        | (LpOutcome::Unbounded(_) | LpOutcome::Infeasible(_), LpOutcome::DualInfeasible(_)) => {}
        _ => panic!("outcome mismatch: on={out_on:?}, off={out_off:?}"),
    }
}

#[test]
fn singleton_and_empty_rows_solved_in_presolve() {
    let mut b = Model::builder();
    let x = b.add_var(ge(0), 2).unwrap();
    let y = b.add_var(ge(0), 3).unwrap();
    let _ = b.add_row_with_entries(fin(0, 10), &[]).unwrap(); // redundant empty row
    let _ = b.add_row_with_entries(ge(6), &[(x, 2)]).unwrap(); // x >= 3
    let _ = b.add_row_with_entries(fin(8, 8), &[(y, 2)]).unwrap(); // y == 4
    let model = b.build().unwrap();

    let mut c = clock();
    let mut ctrl = RunControl::new(&mut c, RunLimits::unbounded());
    let res = PresolveResult::run(&model, Orientation::Primal, &mut ctrl).unwrap();
    assert!(matches!(res, PresolveResult::Solved(_)));
    assert_presolve_matches_off(&model);
}

#[test]
fn singleton_row_non_divisible_kept_sound() {
    let mut b = Model::builder();
    let x = b.add_var(ge(0), 1).unwrap();
    let _ = b.add_row_with_entries(ge(5), &[(x, 2)]).unwrap(); // x >= 2.5
    let model = b.build().unwrap();
    assert_presolve_matches_off(&model);
}

#[test]
fn forcing_row_and_dual_multiplier_recovery() {
    // min -x1 - 2 x2 s.t. x1 + x2 <= 0, x1 >= 0, x2 >= 0 -> forcing row fixes both to 0, y <= -2.
    let mut b = Model::builder();
    let x1 = b.add_var(ge(0), -1).unwrap();
    let x2 = b.add_var(ge(0), -2).unwrap();
    let _ = b.add_row_with_entries(le(0), &[(x1, 1), (x2, 1)]).unwrap();
    let model = b.build().unwrap();

    let mut c = clock();
    let mut ctrl = RunControl::new(&mut c, RunLimits::unbounded());
    let res = PresolveResult::run(&model, Orientation::Primal, &mut ctrl).unwrap();
    assert!(matches!(res, PresolveResult::Solved(_)));
    assert_presolve_matches_off(&model);
}

#[test]
fn forcing_row_with_incident_rows_and_lower_binding() {
    let mut b = Model::builder();
    let x1 = b.add_var(fin(0, 5), 3).unwrap();
    let x2 = b.add_var(fin(0, 4), 1).unwrap();
    let x3 = b.add_var(ge(0), 2).unwrap();
    // x1 + x2 >= 9 forces x1 = 5, x2 = 4.
    let _ = b.add_row_with_entries(ge(9), &[(x1, 1), (x2, 1)]).unwrap();
    // Remaining row: x1 + x3 >= 10 -> x3 >= 5.
    let _ = b.add_row_with_entries(ge(10), &[(x1, 1), (x3, 1)]).unwrap();
    let model = b.build().unwrap();
    assert_presolve_matches_off(&model);
}

#[test]
fn tighten_by_row_dual_not_double_counted() {
    // min x1 + 2 x2 s.t. x1 + x2 >= 10, x1, x2 in [0, 6]
    // Activity tightening derives x1 >= 4 and x2 >= 4; optimal is (6, 4), y = 2.
    let mut b = Model::builder();
    let x1 = b.add_var(fin(0, 6), 1).unwrap();
    let x2 = b.add_var(fin(0, 6), 2).unwrap();
    let _ = b.add_row_with_entries(ge(10), &[(x1, 1), (x2, 1)]).unwrap();
    let model = b.build().unwrap();
    assert_presolve_matches_off(&model);
}

#[test]
fn singleton_and_implied_free_col_elimination() {
    let mut builder = Model::builder();
    let vx = builder.add_var(free(), 2).unwrap();
    let vy = builder.add_var(fin(0, 10), 1).unwrap();
    let vz = builder.add_var(fin(0, 10), -1).unwrap();
    // vx + vy + vz = 5 (eliminates free singleton vx with cost update)
    let _ = builder
        .add_row_with_entries(fin(5, 5), &[(vx, 1), (vy, 1), (vz, 1)])
        .unwrap();
    // vy - vz >= 1
    let _ = builder
        .add_row_with_entries(ge(1), &[(vy, 1), (vz, -1)])
        .unwrap();
    let model = builder.build().unwrap();

    let mut clk = clock();
    let mut ctrl = RunControl::new(&mut clk, RunLimits::unbounded());
    match PresolveResult::run(&model, Orientation::Primal, &mut ctrl).unwrap() {
        PresolveResult::Reduced(reduced) => {
            assert!(reduced.stats.cols_removed >= 1 && reduced.stats.rows_removed >= 1);
        }
        PresolveResult::Solved(_) => {}
        other @ (PresolveResult::Infeasible(_)
        | PresolveResult::Unbounded(_)
        | PresolveResult::Stopped(_)) => panic!("unexpected presolve result: {other:?}"),
    }
    assert_presolve_matches_off(&model);
}

#[test]
fn free_multi_row_substitution_round_trip() {
    let mut b = Model::builder();
    let s = b.add_var(free(), 1).unwrap();
    let x = b.add_var(fin(0, 8), 2).unwrap();
    let y = b.add_var(fin(0, 8), -1).unwrap();
    let _ = b
        .add_row_with_entries(fin(4, 4), &[(s, 1), (x, 1), (y, -1)])
        .unwrap();
    let _ = b.add_row_with_entries(le(10), &[(s, 1), (x, 2)]).unwrap();
    let _ = b.add_row_with_entries(ge(1), &[(s, -1), (y, 2)]).unwrap();
    let model = b.build().unwrap();
    assert_presolve_matches_off(&model);
}

#[test]
fn dual_fix_handles_locked_variables() {
    let mut b = Model::builder();
    let x = b.add_var(ge(2), 5).unwrap(); // locked to lower bound 2
    let y = b.add_var(le(4), -3).unwrap(); // locked to upper bound 4
    let z = b.add_var(fin(0, 10), 1).unwrap();
    // x >= 2 only increases activity of <= rows -> locked at 2; y <= 4 only decreases <= rows.
    let _ = b
        .add_row_with_entries(le(20), &[(x, 1), (y, -1), (z, 2)])
        .unwrap();
    let model = b.build().unwrap();
    assert_presolve_matches_off(&model);
}

#[test]
fn infeasible_empty_and_forcing_rows() {
    let mut b1 = Model::builder();
    let _ = b1.add_var(ge(0), 1).unwrap();
    let _ = b1.add_row_with_entries(ge(5), &[]).unwrap();
    let m1 = b1.build().unwrap();
    let mut c = clock();
    let mut ctrl = RunControl::new(&mut c, RunLimits::unbounded());
    assert!(matches!(
        PresolveResult::run(&m1, Orientation::Primal, &mut ctrl).unwrap(),
        PresolveResult::Infeasible(_)
    ));
    assert_presolve_matches_off(&m1);

    let mut b2 = Model::builder();
    let x = b2.add_var(fin(0, 3), 1).unwrap();
    let y = b2.add_var(fin(0, 2), 1).unwrap();
    let _ = b2.add_row_with_entries(ge(6), &[(x, 1), (y, 1)]).unwrap();
    let m2 = b2.build().unwrap();
    let mut c2 = clock();
    let mut ctrl2 = RunControl::new(&mut c2, RunLimits::unbounded());
    assert!(matches!(
        PresolveResult::run(&m2, Orientation::Primal, &mut ctrl2).unwrap(),
        PresolveResult::Infeasible(_)
    ));
    assert_presolve_matches_off(&m2);
}

#[test]
fn unbounded_empty_col_not_confused_with_infeasible_lp() {
    // x is unbounded with improving cost, but row on y,z is infeasible!
    let mut b = Model::builder();
    let _x = b.add_var(ge(0), -1).unwrap();
    let y = b.add_var(fin(0, 1), 0).unwrap();
    let z = b.add_var(fin(0, 1), 0).unwrap();
    let _ = b.add_row_with_entries(ge(5), &[(y, 1), (z, 1)]).unwrap();
    let model = b.build().unwrap();

    let mut c = clock();
    let mut ctrl = RunControl::new(&mut c, RunLimits::unbounded());
    let res = PresolveResult::run(&model, Orientation::Primal, &mut ctrl).unwrap();
    assert!(matches!(res, PresolveResult::Infeasible(_)));
    let mut c_on = clock();
    let mut ctrl_on = RunControl::new(&mut c_on, RunLimits::unbounded());
    let out_on = solve(&model, &Policy::new(), &exec_single(), &mut ctrl_on).unwrap();
    assert!(matches!(out_on, LpOutcome::Infeasible(_)));
}

#[test]
fn unbounded_lp_without_constraints_certified() {
    let mut b = Model::builder();
    let _x = b.add_var(ge(0), -1).unwrap();
    let _y = b.add_var(fin(1, 3), 2).unwrap();
    let model = b.build().unwrap();

    let mut c = clock();
    let mut ctrl = RunControl::new(&mut c, RunLimits::unbounded());
    assert!(matches!(
        PresolveResult::run(&model, Orientation::Primal, &mut ctrl).unwrap(),
        PresolveResult::Unbounded(_)
    ));
    let mut c_on = clock();
    let mut ctrl_on = RunControl::new(&mut c_on, RunLimits::unbounded());
    let out_on = solve(&model, &Policy::new(), &exec_single(), &mut ctrl_on).unwrap();
    assert!(matches!(out_on, LpOutcome::Unbounded(_)));
}

#[test]
fn maximize_orientation_presolve_exact() {
    let mut b = Model::builder().with_sense(ObjSense::Maximize);
    let x = b.add_var(fin(0, 10), 3).unwrap();
    let y = b.add_var(fin(0, 10), 5).unwrap();
    let _ = b.add_row_with_entries(le(12), &[(x, 1), (y, 2)]).unwrap();
    let _ = b.add_row_with_entries(fin(4, 4), &[(x, 1)]).unwrap();
    let model = b.build().unwrap();
    assert_presolve_matches_off(&model);
}

#[test]
fn large_coefficients_skip_without_overflow_panic() {
    let big = i64::MAX / 2;
    let mut b = Model::builder();
    let x = b.add_var(fin(big - 1, big), 1).unwrap();
    let y = b.add_var(fin(0, big), 1).unwrap();
    let _ = b
        .add_row_with_entries(le(big), &[(x, big), (y, big)])
        .unwrap();
    let model = b.build().unwrap();

    let mut c = clock();
    let mut ctrl = RunControl::new(&mut c, RunLimits::unbounded());
    let _ = PresolveResult::run(&model, Orientation::Primal, &mut ctrl).unwrap();
}

#[test]
fn basis_map_crush_uncrush_produces_valid_bijections() {
    let mut b = Model::builder();
    let x0 = b.add_var(fin(0, 0), 1).unwrap(); // fixed -> eliminated
    let x1 = b.add_var(fin(0, 10), 2).unwrap();
    let x2 = b.add_var(fin(0, 10), 3).unwrap();
    let x3 = b.add_var(fin(0, 10), -1).unwrap();
    let _ = b.add_row_with_entries(le(50), &[(x0, 1)]).unwrap();
    let _ = b
        .add_row_with_entries(le(10), &[(x1, 1), (x2, 1), (x3, 1)])
        .unwrap();
    let _ = b
        .add_row_with_entries(ge(3), &[(x1, 2), (x2, -1), (x3, 1)])
        .unwrap();
    let model = b.build().unwrap();

    let mut c = clock();
    let mut ctrl = RunControl::new(&mut c, RunLimits::unbounded());
    let PresolveResult::Reduced(presolved) =
        PresolveResult::run(&model, Orientation::Primal, &mut ctrl).unwrap()
    else {
        panic!("expected reduced LP");
    };
    let orig_snap = Partition::logical(model.var_count(), model.row_count())
        .unwrap()
        .snapshot();
    let crushed = presolved
        .postsolve
        .basis_map()
        .crush_basis(&orig_snap, &presolved.model)
        .unwrap();
    Partition::from_snapshot(&crushed).validate().unwrap();
    let uncrushed = presolved
        .postsolve
        .basis_map()
        .uncrush_basis(&crushed, &model)
        .unwrap();
    Partition::from_snapshot(&uncrushed).validate().unwrap();

    // f64 primal postsolve matches vector dimensions cleanly.
    let zeros = IndexVec::try_constant(presolved.model.var_count(), 0.0_f64).unwrap();
    let Postsolve::Primal(ref primal_post) = presolved.postsolve else {
        panic!("expected primal postsolve");
    };
    let orig_p = primal_post.postsolve_f64_primal(&zeros).unwrap();
    assert_eq!(orig_p.len(), model.var_count());
    let _ = primal_post
        .postsolve_primal_dual::<Value>(
            &IndexVec::try_constant(presolved.model.var_count(), Value::ZERO).unwrap(),
            &IndexVec::try_constant(presolved.model.row_count(), Value::ZERO).unwrap(),
        )
        .unwrap();
}

#[test]
fn presolve_is_deterministic() {
    let mut builder = Model::builder();
    let vx = builder.add_var(free(), 2).unwrap();
    let vy = builder.add_var(fin(0, 6), 1).unwrap();
    let vz = builder.add_var(fin(0, 6), -3).unwrap();
    let _ = builder
        .add_row_with_entries(fin(3, 3), &[(vx, 1), (vy, 1), (vz, -1)])
        .unwrap();
    let _ = builder
        .add_row_with_entries(le(12), &[(vy, 2), (vz, 1)])
        .unwrap();
    let model = builder.build().unwrap();

    let run = || {
        let mut clk = clock();
        let mut ctrl = RunControl::new(&mut clk, RunLimits::unbounded());
        PresolveResult::run(&model, Orientation::Primal, &mut ctrl).unwrap()
    };
    match (run(), run()) {
        (PresolveResult::Reduced(lhs), PresolveResult::Reduced(rhs)) => {
            assert_eq!(lhs.stats, rhs.stats);
            assert_eq!(lhs.model, rhs.model);
        }
        (PresolveResult::Solved(lhs), PresolveResult::Solved(rhs)) => assert_eq!(lhs, rhs),
        (PresolveResult::Infeasible(lhs), PresolveResult::Infeasible(rhs)) => {
            assert_eq!(lhs, rhs);
        }
        (PresolveResult::Unbounded(lhs), PresolveResult::Unbounded(rhs)) => assert_eq!(lhs, rhs),
        (lhs, rhs) => panic!("non-deterministic presolve results: {lhs:?} vs {rhs:?}"),
    }
}

proptest! {
    #[test]
    fn prop_presolve_matches_unpresolved_small_lps(
        c0 in -5i64..=5,
        c1 in -5i64..=5,
        c2 in -5i64..=5,
        u0 in 0i64..=6,
        u1 in 0i64..=6,
        rhs0 in -4i64..=8,
        rhs1 in -4i64..=8,
        maximize in any::<bool>(),
    ) {
        let sense = if maximize { ObjSense::Maximize } else { ObjSense::Minimize };
        let mut b = Model::builder().with_sense(sense);
        let x0 = b.add_var(fin(0, u0), c0).unwrap();
        let x1 = b.add_var(fin(0, u1), c1).unwrap();
        let x2 = b.add_var(free(), c2).unwrap();
        let _ = b.add_row_with_entries(fin(rhs0, rhs0), &[(x0, 1), (x1, 1), (x2, 1)]).unwrap();
        let _ = b.add_row_with_entries(le(rhs1), &[(x0, 2), (x1, -1)]).unwrap();
        let model = b.build().unwrap();
        assert_presolve_matches_off(&model);
    }
}

#[test]
fn obj_offset_overflow_is_never_silently_dropped() {
    let half = i64::MAX / 2;
    let mut b = Model::builder();
    let x0 = b.add_var(fin(10, 10), half).unwrap();
    let x1 = b.add_var(fin(10, 10), half).unwrap();
    let x2 = b.add_var(fin(0, 100), 1).unwrap();
    let x3 = b.add_var(fin(0, 10), 2).unwrap();
    let _ = b
        .add_row_with_entries(le(50), &[(x0, 1), (x1, 1), (x2, 1)])
        .unwrap();
    let _ = b.add_row_with_entries(ge(5), &[(x2, 1), (x3, 1)]).unwrap();
    let model = b.build().unwrap();

    let mut c = clock();
    let mut ctrl = RunControl::new(&mut c, RunLimits::unbounded());
    // Presolve must skip any fix that would push obj_offset past Coeff range.
    let PresolveResult::Reduced(red) =
        PresolveResult::run(&model, Orientation::Primal, &mut ctrl).unwrap()
    else {
        panic!("expected reduced LP");
    };
    // Reduced objective offset stays exact (0, both overflowing fixes skipped).
    assert_eq!(red.model.obj_offset().get(), 0);
    assert!(red.model.var_count() >= 4);
}

#[test]
fn finalize_empty_rows_overflow_falls_back_cleanly() {
    let half = i64::MAX / 2;
    let mut builder = Model::builder();
    let _x = builder.add_var(fin(10, 10), half).unwrap();
    let model = builder.build().unwrap();

    // Terminal empty-row finalization skips i64 obj_offset checks and solves exactly.
    let mut clk = clock();
    let mut ctrl = RunControl::new(&mut clk, RunLimits::unbounded());
    let PresolveResult::Solved(raw) =
        PresolveResult::run(&model, Orientation::Primal, &mut ctrl).unwrap()
    else {
        panic!("expected terminal Solved outcome");
    };
    let cert = OptimalityCertificate::verify(&model, raw.primal, raw.dual).unwrap();

    let mut c_on = clock();
    let mut ctrl_on = RunControl::new(&mut c_on, RunLimits::unbounded());
    let out = solve(
        &model,
        &Policy::new().with_presolve(PresolveMode::Standard),
        &exec_single(),
        &mut ctrl_on,
    )
    .unwrap();
    let LpOutcome::Optimal(solved_cert) = out else {
        panic!("expected Optimal outcome");
    };
    assert_eq!(cert.objective(), solved_cert.objective());
}

#[test]
fn uncrush_basis_sanitizes_status_for_loosened_original_bounds() {
    // x starts free (-inf, +inf) in original model; SingletonRow tightens x >= 0.
    let mut b = Model::builder();
    let x = b.add_var(free(), 2).unwrap();
    let y = b.add_var(fin(0, 10), 1).unwrap();
    let _ = b.add_row_with_entries(ge(0), &[(x, 1)]).unwrap();
    let _ = b.add_row_with_entries(ge(3), &[(x, 1), (y, 1)]).unwrap();
    let model = b.build().unwrap();

    let mut c = clock();
    let mut ctrl = RunControl::new(&mut c, RunLimits::unbounded());
    let PresolveResult::Reduced(red) =
        PresolveResult::run(&model, Orientation::Primal, &mut ctrl).unwrap()
    else {
        panic!("expected reduced LP");
    };
    let mut red_part = Partition::logical_with_bounds(
        red.model.all_var_bounds().iter().map(|(_, &iv)| iv),
        red.model.var_count(),
        red.model.row_count(),
    )
    .unwrap();
    let red_x = red.postsolve.basis_map().red_col(x).unwrap();
    red_part
        .set_nonbasic_status(Col::structural(red_x), NonbasicStatus::AtLower)
        .unwrap();
    let uncrushed = red
        .postsolve
        .basis_map()
        .uncrush_basis(&red_part.snapshot(), &model)
        .unwrap();
    assert_eq!(
        uncrushed.col_status().get(Col::structural(x)).copied(),
        Some(Status::Nonbasic(NonbasicStatus::Free))
    );
    let mut session = Session::new(model, Policy::new()).unwrap();
    session.restore_basis(&uncrushed).unwrap();
    let mut c2 = clock();
    let mut ctrl2 = RunControl::new(&mut c2, RunLimits::unbounded());
    assert!(matches!(
        session.solve(&exec_single(), &mut ctrl2).unwrap(),
        LpOutcome::Optimal(_)
    ));

    // Also confirm BasisMap::new rejects mismatched dimensions and broken bijections.
    assert_eq!(
        BasisMap::new(
            milp_core::coord::SpaceMap::from_entries(
                IndexVec::try_from_iter([Some(milp_core::coord::PresolvedCol::new(0))]).unwrap()
            ),
            IndexVec::new(),
            milp_core::coord::SpaceMap::from_entries(IndexVec::try_constant(1, None).unwrap()),
            IndexVec::new(),
        )
        .unwrap_err(),
        Error::DimensionMismatch
    );
}

#[test]
fn i64_extreme_bounds_match_off_exactly() {
    let mut b = Model::builder();
    let hi = i64::MAX;
    let lo = i64::MIN + 1;
    let x = b.add_var(fin(lo, hi), 1).unwrap();
    let y = b.add_var(fin(0, 5), -1).unwrap();
    let _ = b
        .add_row_with_entries(fin(0, 0), &[(x, 1), (y, -1)])
        .unwrap();
    let model = b.build().unwrap();
    assert_presolve_matches_off(&model);
}

#[test]
fn ranged_rows_across_all_passes_match_off() {
    let mut builder = Model::builder();
    let v_free = builder.add_var(free(), 2).unwrap();
    let vx = builder.add_var(fin(0, 8), 1).unwrap();
    let vy = builder.add_var(fin(0, 8), -2).unwrap();
    let vz = builder.add_var(fin(0, 5), 3).unwrap();
    let _ = builder.add_row_with_entries(fin(2, 6), &[(vx, 2)]).unwrap(); // singleton ranged
    let _ = builder
        .add_row_with_entries(fin(1, 10), &[(vx, 1), (vy, 1), (v_free, 1)])
        .unwrap();
    let _ = builder
        .add_row_with_entries(fin(0, 12), &[(vy, 1), (vz, 2)])
        .unwrap();
    let _ = builder
        .add_row_with_entries(fin(3, 3), &[(v_free, 1), (vz, -1)])
        .unwrap();
    let model = builder.build().unwrap();
    assert_presolve_matches_off(&model);
}

#[test]
fn farkas_and_unbounded_postsolve_reject_duplicates_and_certify() {
    // Infeasible LP exercising TightenBySingletonRow, TightenByRow, ForcingRow, SubstituteFreeCol.
    let mut b_inf = Model::builder();
    let inf_free = b_inf.add_var(free(), 1).unwrap();
    let inf_x = b_inf.add_var(fin(0, 5), 1).unwrap();
    let inf_y = b_inf.add_var(fin(0, 5), 1).unwrap();
    let inf_z = b_inf.add_var(fin(0, 2), 1).unwrap();
    let _ = b_inf.add_row_with_entries(ge(3), &[(inf_x, 1)]).unwrap(); // singleton tighten
    let _ = b_inf
        .add_row_with_entries(fin(0, 0), &[(inf_free, 1), (inf_x, 1), (inf_y, -1)])
        .unwrap(); // free subst
    let _ = b_inf
        .add_row_with_entries(le(1), &[(inf_x, 1), (inf_y, 1), (inf_z, 1)])
        .unwrap();
    let _ = b_inf
        .add_row_with_entries(ge(10), &[(inf_free, 1), (inf_z, 1)])
        .unwrap();
    let m_inf = b_inf.build().unwrap();
    assert_presolve_matches_off(&m_inf);

    // Unbounded LP exercising free multi-row substitution.
    let mut b_unb = Model::builder();
    let unb_free = b_unb.add_var(free(), -1).unwrap();
    let unb_x = b_unb.add_var(ge(0), -2).unwrap();
    let unb_y = b_unb.add_var(ge(0), 1).unwrap();
    let _ = b_unb
        .add_row_with_entries(fin(2, 2), &[(unb_free, 1), (unb_x, -1), (unb_y, 1)])
        .unwrap();
    let _ = b_unb
        .add_row_with_entries(ge(1), &[(unb_free, 1), (unb_x, 1)])
        .unwrap();
    let m_unb = b_unb.build().unwrap();
    let mut c_on = clock();
    let mut ctrl_on = RunControl::new(&mut c_on, RunLimits::unbounded());
    let out_on = solve(
        &m_unb,
        &Policy::new().with_presolve(PresolveMode::Standard),
        &exec_single(),
        &mut ctrl_on,
    )
    .unwrap();
    assert!(matches!(out_on, LpOutcome::Unbounded(_)));

    // Duplicate row/col entries in postsolve_farkas / postsolve_unbounded_ray must error.
    let mut b_dup = Model::builder();
    let c0 = b_dup.add_var(ge(0), 1).unwrap();
    let c1 = b_dup.add_var(ge(0), 2).unwrap();
    let c2 = b_dup.add_var(ge(0), 3).unwrap();
    let _ = b_dup
        .add_row_with_entries(fin(5, 10), &[(c0, 2), (c1, 1), (c2, -1)])
        .unwrap();
    let _ = b_dup
        .add_row_with_entries(fin(1, 8), &[(c0, -1), (c1, 3), (c2, 1)])
        .unwrap();
    let _ = b_dup
        .add_row_with_entries(fin(2, 9), &[(c0, 1), (c1, -1), (c2, 2)])
        .unwrap();
    let m_dup = b_dup.build().unwrap();
    let mut clk = clock();
    let mut ctrl = RunControl::new(&mut clk, RunLimits::unbounded());
    let PresolveResult::Reduced(red) =
        PresolveResult::run(&m_dup, Orientation::Primal, &mut ctrl).unwrap()
    else {
        panic!("expected reduced LP");
    };
    let r0 = LpRow::new(0);
    let col0 = LpCol::new(0);
    let Postsolve::Primal(ref primal_post) = red.postsolve else {
        panic!("expected primal postsolve");
    };
    assert_eq!(
        primal_post
            .postsolve_farkas(&[(r0, Value::ONE), (r0, Value::ONE)])
            .unwrap_err(),
        Error::InvalidCertificate(CertError::DuplicateRow)
    );
    let base = IndexVec::try_constant(red.model.var_count(), Value::ZERO).unwrap();
    assert_eq!(
        primal_post
            .postsolve_unbounded_ray(&base, &[(col0, Value::ONE), (col0, Value::ONE)])
            .unwrap_err(),
        Error::InvalidCertificate(CertError::DuplicateCol)
    );
}

#[test]
fn maximize_forcing_tighten_dualfix_infeasible_unbounded() {
    // Forcing + TightenByRow + DualFix under Maximize.
    let mut b_opt = Model::builder().with_sense(ObjSense::Maximize);
    let x1 = b_opt.add_var(fin(0, 6), 2).unwrap();
    let x2 = b_opt.add_var(fin(0, 6), 1).unwrap();
    let x3 = b_opt.add_var(ge(1), -5).unwrap(); // dual-fixed at lower bound 1
    let _ = b_opt
        .add_row_with_entries(ge(10), &[(x1, 1), (x2, 1)])
        .unwrap();
    let _ = b_opt
        .add_row_with_entries(le(20), &[(x1, 1), (x3, 1)])
        .unwrap();
    assert_presolve_matches_off(&b_opt.build().unwrap());

    // Maximize infeasible.
    let mut b_inf = Model::builder().with_sense(ObjSense::Maximize);
    let a = b_inf.add_var(fin(0, 2), 1).unwrap();
    let b = b_inf.add_var(fin(0, 2), 2).unwrap();
    let _ = b_inf
        .add_row_with_entries(ge(10), &[(a, 1), (b, 1)])
        .unwrap();
    assert_presolve_matches_off(&b_inf.build().unwrap());

    // Maximize unbounded.
    let mut b_unb = Model::builder().with_sense(ObjSense::Maximize);
    let u = b_unb.add_var(ge(0), 5).unwrap();
    let v = b_unb.add_var(fin(0, 3), -1).unwrap();
    let _ = b_unb
        .add_row_with_entries(ge(1), &[(u, 1), (v, 1)])
        .unwrap();
    assert_presolve_matches_off(&b_unb.build().unwrap());
}

#[test]
fn presolve_respects_cancel_and_postsolve_f64_primal() {
    let mut builder = Model::builder();
    let vx = builder.add_var(fin(2, 2), 3).unwrap();
    let vy = builder.add_var(fin(0, 10), 1).unwrap();
    let vz = builder.add_var(fin(0, 10), 2).unwrap();
    let _ = builder
        .add_row_with_entries(le(12), &[(vx, 1), (vy, 1), (vz, 1)])
        .unwrap();
    let _ = builder
        .add_row_with_entries(ge(3), &[(vy, 1), (vz, 2)])
        .unwrap();
    let model = builder.build().unwrap();

    let mut c_stop = clock();
    let stop_limits = RunLimits::unbounded().with_stop_deadline(Deadline::at(WorkMark::new(0)));
    let mut ctrl_stop = RunControl::new(&mut c_stop, stop_limits);
    assert!(matches!(
        PresolveResult::run(&model, Orientation::Primal, &mut ctrl_stop).unwrap(),
        PresolveResult::Stopped(_)
    ));

    let mut clk = clock();
    let mut ctrl = RunControl::new(&mut clk, RunLimits::unbounded());
    let PresolveResult::Reduced(red) =
        PresolveResult::run(&model, Orientation::Primal, &mut ctrl).unwrap()
    else {
        panic!("expected reduced LP");
    };
    let red_p = IndexVec::try_constant(red.model.var_count(), 1.5_f64).unwrap();
    let Postsolve::Primal(ref primal_post) = red.postsolve else {
        panic!("expected primal postsolve");
    };
    let orig_p = primal_post.postsolve_f64_primal(&red_p).unwrap();
    assert!((*orig_p.get(vx).unwrap() - 2.0).abs() < 1e-12);
    assert!((*orig_p.get(vy).unwrap() - 1.5).abs() < 1e-12);
}

#[test]
fn forcing_row_skips_non_fixing_implied_bounds() {
    // Models the semi-infinite equality pattern: x >= 0, y in [0, 1], x + y == 1 implies x <= 1,
    // which is mathematically redundant while the row stays active and must NOT box x.
    let mut builder = Model::builder();
    let vx = builder.add_var(ge(0), 1).unwrap();
    let vy = builder.add_var(fin(0, 1), 2).unwrap();
    let vz = builder.add_var(ge(0), 3).unwrap();
    let _ = builder
        .add_row_with_entries(fin(1, 1), &[(vx, 1), (vy, 1)])
        .unwrap();
    let _ = builder
        .add_row_with_entries(ge(2), &[(vx, 1), (vz, 1)])
        .unwrap();
    let _ = builder
        .add_row_with_entries(le(3), &[(vy, 1), (vz, 1)])
        .unwrap();
    let model = builder.build().unwrap();

    let mut clk = clock();
    let mut ctrl = RunControl::new(&mut clk, RunLimits::unbounded());
    let mut ps = PresolveState::from_model(&model).unwrap();
    let mut ws = PresolveWorkspace::new(ps.orig_row_count().try_into().unwrap());
    let pass_stats = match PresolvePassId::ForcingRow
        .run(&mut ps, &mut ws, &mut ctrl)
        .unwrap()
    {
        std::ops::ControlFlow::Continue(s) => s,
        std::ops::ControlFlow::Break(_) => panic!("unexpected terminal"),
    };
    assert_eq!(pass_stats.bounds_tightened, 0);
    assert!(
        ps.var_bounds(vx).unwrap().upper().is_unbounded(),
        "redundant implied upper bound must not box semi-infinite variable"
    );
    assert_presolve_matches_off(&model);
}

#[test]
fn dualize_rejects_ranged_and_shifted_bounds() {
    let mut b_ranged = Model::builder();
    let x = b_ranged.add_var(ge(0), 1).unwrap();
    let _ = b_ranged.add_row_with_entries(fin(1, 5), &[(x, 1)]).unwrap();
    let m_ranged = b_ranged.build().unwrap();
    assert!(DualizedModel::try_build(&m_ranged).unwrap().is_none());

    let mut c1 = clock();
    let mut ctrl1 = RunControl::new(&mut c1, RunLimits::unbounded());
    if let PresolveResult::Reduced(lp) =
        PresolveResult::run(&m_ranged, Orientation::Dualized, &mut ctrl1).unwrap()
    {
        assert_eq!(lp.orientation(), Orientation::Primal);
    }

    let mut b_shifted = Model::builder();
    let y = b_shifted.add_var(fin(1, 5), 2).unwrap();
    let _ = b_shifted.add_row_with_entries(ge(3), &[(y, 1)]).unwrap();
    let m_shifted = b_shifted.build().unwrap();
    assert!(DualizedModel::try_build(&m_shifted).unwrap().is_none());
}

fn check_dualize_exact_roundtrip(model: &Model) {
    let dualized = DualizedModel::try_build(model)
        .unwrap()
        .expect("canonical model must dualize");
    assert_eq!(dualized.orig_var_count(), model.var_count());
    assert_eq!(dualized.orig_row_count(), model.row_count());

    let mut c_orig = clock();
    let mut ctrl_orig = RunControl::new(&mut c_orig, RunLimits::unbounded());
    let off_pol = Policy::new().with_presolve(PresolveMode::Off);
    let LpOutcome::Optimal(orig_cert) =
        solve(model, &off_pol, &exec_single(), &mut ctrl_orig).unwrap()
    else {
        panic!("expected optimal original LP");
    };

    let mut c_dual = clock();
    let mut ctrl_dual = RunControl::new(&mut c_dual, RunLimits::unbounded());
    let LpOutcome::Optimal(dual_cert) =
        solve(dualized.model(), &off_pol, &exec_single(), &mut ctrl_dual).unwrap()
    else {
        panic!("expected optimal dual LP");
    };

    let red_p = value::narrow_vec(dual_cert.primal()).unwrap().unwrap();
    let red_d = value::narrow_vec(dual_cert.dual()).unwrap().unwrap();
    let (uncrushed_p, uncrushed_d) = dualized
        .uncrush_primal_dual::<Value>(&red_p, &red_d)
        .unwrap();
    let mut cert_p = IndexVec::with_capacity(uncrushed_p.len());
    for (_, &v) in uncrushed_p.iter() {
        let _ = cert_p.push(CertValue::from_value(v)).unwrap();
    }
    let mut cert_d = IndexVec::with_capacity(uncrushed_d.len());
    for (_, &v) in uncrushed_d.iter() {
        let _ = cert_d.push(CertValue::from_value(v)).unwrap();
    }
    let verified = OptimalityCertificate::verify(model, cert_p, cert_d).unwrap();
    assert_eq!(verified.objective(), orig_cert.objective());
}

fn verify_raw_solution_on_model(model: &Model, raw: &super::RawSolution) -> OptimalityCertificate {
    OptimalityCertificate::verify(model, raw.primal.clone(), raw.dual.clone()).unwrap()
}

fn verify_raw_farkas_on_model(model: &Model, raw: super::RawFarkas) -> FarkasCertificate {
    FarkasCertificate::verify(model, raw.dual_ray).unwrap()
}

fn solve_and_verify_reduced_dualized(model: &Model, dp: &super::PresolvedLp) {
    assert_eq!(dp.orientation(), Orientation::Dualized);
    let Postsolve::Dualized(ref dual_post) = dp.postsolve else {
        panic!("expected dualized postsolve");
    };
    let dualized = dual_post.dualized();
    assert_eq!(dp.stats.orig_vars, model.var_count());
    assert_eq!(dp.stats.orig_rows, model.row_count());
    assert_eq!(dualized.orig_var_count(), model.var_count());
    assert_eq!(dualized.orig_row_count(), model.row_count());

    let off_pol = Policy::new().with_presolve(PresolveMode::Off);
    let mut c_orig = clock();
    let mut ctrl_orig = RunControl::new(&mut c_orig, RunLimits::unbounded());
    let orig_out = solve(model, &off_pol, &exec_single(), &mut ctrl_orig).unwrap();

    let mut c_red = clock();
    let mut ctrl_red = RunControl::new(&mut c_red, RunLimits::unbounded());
    let red_out = solve(&dp.model, &off_pol, &exec_single(), &mut ctrl_red).unwrap();

    match (orig_out, red_out) {
        (LpOutcome::Optimal(orig_cert), LpOutcome::Optimal(red_cert)) => {
            let (orig_p, orig_d) = dp
                .postsolve
                .postsolve_cert_primal_dual(red_cert.primal(), red_cert.dual())
                .unwrap();
            let verified = OptimalityCertificate::verify(model, orig_p, orig_d).unwrap();
            assert_eq!(verified.objective(), orig_cert.objective());
        }
        (LpOutcome::Infeasible(_), LpOutcome::Unbounded(red_unb)) => {
            let red_base = value::narrow_vec(red_unb.base_point()).unwrap().unwrap();
            let red_ray = value::narrow_pairs(red_unb.ray()).unwrap();
            let farkas = dual_post
                .uncrush_unbounded_to_farkas::<Value>(&red_base, &red_ray)
                .unwrap();
            let cert_farkas: Vec<_> = farkas
                .into_iter()
                .map(|(r, v)| (r, CertValue::from_value(v)))
                .collect();
            let _ = FarkasCertificate::verify(model, cert_farkas).unwrap();
        }
        (o, r) => panic!("unexpected (orig, reduced-dual) outcomes: ({o:?}, {r:?})"),
    }
}

#[test]
fn dualize_wide_lp_reduces_and_recovers_exact_primal_dual() {
    // Canonical wide LP covering >=, <=, ==, free row and >=0, <=0, free, ==0 vars with offset.
    let cases = [
        (ObjSense::Minimize, 7_i64, [2_i64, -3, 1, 5, 4, 6]),
        (ObjSense::Maximize, -7_i64, [-2_i64, 1, -1, 5, -3, -3]),
    ];
    for (sense, offset, coeffs) in cases {
        let mut b = Model::builder().with_sense(sense);
        b.set_obj_offset(offset).unwrap();
        let x0 = b.add_var(ge(0), coeffs[0]).unwrap();
        let x1 = b.add_var(le(0), coeffs[1]).unwrap();
        let x2 = b.add_var(free(), coeffs[2]).unwrap();
        let x3 = b.add_var(fin(0, 0), coeffs[3]).unwrap();
        let x4 = b.add_var(ge(0), coeffs[4]).unwrap();
        let x5 = b.add_var(ge(0), coeffs[5]).unwrap();
        let _ = b
            .add_row_with_entries(ge(5), &[(x0, 1), (x1, -1), (x2, 1), (x4, 1)])
            .unwrap();
        let _ = b
            .add_row_with_entries(le(8), &[(x0, 2), (x2, -1), (x3, 1), (x5, 1)])
            .unwrap();
        let _ = b
            .add_row_with_entries(fin(3, 3), &[(x0, 1), (x2, 1), (x4, -1), (x5, 1)])
            .unwrap();
        let _ = b.add_row_with_entries(free(), &[(x0, 1), (x4, 1)]).unwrap();
        let model = b.build().unwrap();

        check_dualize_exact_roundtrip(&model);

        let mut c = clock();
        let mut ctrl = RunControl::new(&mut c, RunLimits::unbounded());
        match PresolveResult::run(&model, Orientation::Dualized, &mut ctrl).unwrap() {
            PresolveResult::Reduced(dp) if dp.orientation() == Orientation::Dualized => {
                assert!(
                    dp.stats.rows_removed > 0 || dp.stats.cols_removed > 0,
                    "expected dual presolve to reduce the free-row/fixed-col dual"
                );
                solve_and_verify_reduced_dualized(&model, &dp);
            }
            PresolveResult::Solved(raw) => {
                let _ = verify_raw_solution_on_model(&model, &raw);
            }
            other @ (PresolveResult::Reduced(_)
            | PresolveResult::Infeasible(_)
            | PresolveResult::Unbounded(_)
            | PresolveResult::Stopped(_)) => panic!("unexpected dualized presolve: {other:?}"),
        }
    }
}

#[test]
fn dualize_reduced_infeasible_uncrushes_farkas_and_respects_work_budget() {
    // ReducedDualized on an infeasible LP with a free row that dual presolve drops.
    let mut b_inf = Model::builder();
    let x0 = b_inf.add_var(ge(0), 1).unwrap();
    let x1 = b_inf.add_var(ge(0), 2).unwrap();
    let x2 = b_inf.add_var(fin(0, 0), 3).unwrap();
    let _ = b_inf
        .add_row_with_entries(ge(5), &[(x0, 1), (x1, 1)])
        .unwrap();
    let _ = b_inf
        .add_row_with_entries(le(2), &[(x0, 1), (x1, 1), (x2, 1)])
        .unwrap();
    let _ = b_inf.add_row_with_entries(ge(1), &[(x0, 1)]).unwrap();
    let _ = b_inf.add_row_with_entries(free(), &[(x1, 1)]).unwrap();
    let m_inf = b_inf.build().unwrap();

    let mut c = clock();
    let mut ctrl = RunControl::new(&mut c, RunLimits::unbounded());
    match PresolveResult::run(&m_inf, Orientation::Dualized, &mut ctrl).unwrap() {
        PresolveResult::Reduced(dp) if dp.orientation() == Orientation::Dualized => {
            solve_and_verify_reduced_dualized(&m_inf, &dp);
        }
        PresolveResult::Infeasible(raw) => {
            let _ = verify_raw_farkas_on_model(&m_inf, raw);
        }
        other @ (PresolveResult::Reduced(_)
        | PresolveResult::Solved(_)
        | PresolveResult::Unbounded(_)
        | PresolveResult::Stopped(_)) => {
            panic!("unexpected dualized infeasible outcome: {other:?}")
        }
    }

    // Cooperative stopping during dual model construction itself.
    let mut c_stop = clock();
    let stop_limits = RunLimits::unbounded().with_stop_deadline(Deadline::at(WorkMark::new(2)));
    let mut ctrl_stop = RunControl::new(&mut c_stop, stop_limits);
    assert!(matches!(
        PresolveResult::run(&m_inf, Orientation::Dualized, &mut ctrl_stop).unwrap(),
        PresolveResult::Stopped(_)
    ));
    assert!(
        c_stop.stack().stats().get(CounterFamily::Scan).get() > 0,
        "dualize must meter CounterFamily::Scan ops"
    );
}

#[test]
fn dualize_maximize_empty_rows_cols_and_extreme_offsets() {
    // 1. Maximize solved directly in dual presolve.
    let mut b_sol = Model::builder().with_sense(ObjSense::Maximize);
    let x1 = b_sol.add_var(ge(0), -2).unwrap();
    let x2 = b_sol.add_var(ge(0), -3).unwrap();
    let _ = b_sol.add_row_with_entries(ge(4), &[(x1, 1)]).unwrap();
    let _ = b_sol.add_row_with_entries(ge(1), &[(x2, 1)]).unwrap();
    let m_sol = b_sol.build().unwrap();
    let mut clk = clock();
    let mut ctrl = RunControl::new(&mut clk, RunLimits::unbounded());
    match PresolveResult::run(&m_sol, Orientation::Dualized, &mut ctrl).unwrap() {
        PresolveResult::Solved(raw) => {
            let cert = verify_raw_solution_on_model(&m_sol, &raw);
            assert_eq!(cert.objective(), &CertValue::from_i64(-11));
        }
        PresolveResult::Reduced(dp) if dp.orientation() == Orientation::Dualized => {
            solve_and_verify_reduced_dualized(&m_sol, &dp);
        }
        other @ (PresolveResult::Reduced(_)
        | PresolveResult::Infeasible(_)
        | PresolveResult::Unbounded(_)
        | PresolveResult::Stopped(_)) => panic!("unexpected maximize solved outcome: {other:?}"),
    }

    // 2. Maximize infeasible.
    let mut b_inf = Model::builder().with_sense(ObjSense::Maximize);
    let va = b_inf.add_var(ge(0), 1).unwrap();
    let _ = b_inf.add_row_with_entries(ge(5), &[(va, 1)]).unwrap();
    let _ = b_inf.add_row_with_entries(le(2), &[(va, 1)]).unwrap();
    let m_inf = b_inf.build().unwrap();
    let mut clk = clock();
    let mut ctrl = RunControl::new(&mut clk, RunLimits::unbounded());
    match PresolveResult::run(&m_inf, Orientation::Dualized, &mut ctrl).unwrap() {
        PresolveResult::Infeasible(raw) => {
            let _ = verify_raw_farkas_on_model(&m_inf, raw);
        }
        PresolveResult::Reduced(dp) if dp.orientation() == Orientation::Dualized => {
            solve_and_verify_reduced_dualized(&m_inf, &dp);
        }
        other @ (PresolveResult::Reduced(_)
        | PresolveResult::Solved(_)
        | PresolveResult::Unbounded(_)
        | PresolveResult::Stopped(_)) => {
            panic!("unexpected maximize infeasible outcome: {other:?}")
        }
    }

    // 3. Maximize unbounded -> falls back to primal presolve.
    let mut b_unb = Model::builder().with_sense(ObjSense::Maximize);
    let vu = b_unb.add_var(ge(0), 1).unwrap();
    let vv = b_unb.add_var(ge(0), 1).unwrap();
    let _ = b_unb
        .add_row_with_entries(fin(1, 1), &[(vu, 1), (vv, -1)])
        .unwrap();
    let m_unb = b_unb.build().unwrap();
    let mut clk = clock();
    let mut ctrl = RunControl::new(&mut clk, RunLimits::unbounded());
    assert!(matches!(
        PresolveResult::run(&m_unb, Orientation::Dualized, &mut ctrl).unwrap(),
        PresolveResult::Unbounded(_)
    ));

    // 4. Empty feasible rows (0 >= -5, 0 <= 5, free) and empty columns across all 4 domains.
    let mut b_empty = Model::builder();
    let _ = b_empty.add_var(ge(0), 1).unwrap();
    let _ = b_empty.add_var(le(0), -1).unwrap();
    let _ = b_empty.add_var(free(), 0).unwrap();
    let _ = b_empty.add_var(fin(0, 0), 7).unwrap();
    let _ = b_empty.add_row_with_entries(ge(-5), &[]).unwrap();
    let _ = b_empty.add_row_with_entries(le(5), &[]).unwrap();
    let _ = b_empty.add_row_with_entries(free(), &[]).unwrap();
    let m_empty = b_empty.build().unwrap();
    let mut clk = clock();
    let mut ctrl = RunControl::new(&mut clk, RunLimits::unbounded());
    match PresolveResult::run(&m_empty, Orientation::Dualized, &mut ctrl).unwrap() {
        PresolveResult::Solved(raw) => {
            let cert = verify_raw_solution_on_model(&m_empty, &raw);
            assert_eq!(cert.objective(), &CertValue::from_i64(0));
        }
        PresolveResult::Reduced(dp) if dp.orientation() == Orientation::Dualized => {
            solve_and_verify_reduced_dualized(&m_empty, &dp);
        }
        other @ (PresolveResult::Reduced(_)
        | PresolveResult::Infeasible(_)
        | PresolveResult::Unbounded(_)
        | PresolveResult::Stopped(_)) => {
            panic!("unexpected empty-row/col dualized outcome: {other:?}")
        }
    }

    // 5. Empty infeasible rows: 0 <= -5 and 0 == 5.
    for row_iv in [le(-5), fin(5, 5)] {
        let mut builder = Model::builder();
        let _ = builder.add_var(ge(0), 1).unwrap();
        let _ = builder.add_row_with_entries(row_iv, &[]).unwrap();
        let model = builder.build().unwrap();
        let mut clk = clock();
        let mut ctrl = RunControl::new(&mut clk, RunLimits::unbounded());
        let PresolveResult::Infeasible(raw) =
            PresolveResult::run(&model, Orientation::Dualized, &mut ctrl).unwrap()
        else {
            panic!("expected infeasibility for empty row {row_iv:?}");
        };
        let _ = verify_raw_farkas_on_model(&model, raw);
    }

    // 6. Extreme obj_offset values (i64::MIN + 1, i64::MAX).
    for offset in [i64::MIN + 1, i64::MAX] {
        let mut builder = Model::builder();
        builder.set_obj_offset(offset).unwrap();
        let vx = builder.add_var(ge(0), 2).unwrap();
        let _ = builder.add_row_with_entries(ge(0), &[(vx, 1)]).unwrap();
        let model = builder.build().unwrap();
        let mut clk = clock();
        let mut ctrl = RunControl::new(&mut clk, RunLimits::unbounded());
        match PresolveResult::run(&model, Orientation::Dualized, &mut ctrl).unwrap() {
            PresolveResult::Solved(raw) => {
                let cert = verify_raw_solution_on_model(&model, &raw);
                assert_eq!(cert.objective(), &CertValue::from_i64(offset));
            }
            PresolveResult::Reduced(dp) if dp.orientation() == Orientation::Dualized => {
                solve_and_verify_reduced_dualized(&model, &dp);
            }
            other @ (PresolveResult::Reduced(_)
            | PresolveResult::Infeasible(_)
            | PresolveResult::Unbounded(_)
            | PresolveResult::Stopped(_)) => {
                panic!("unexpected extreme offset outcome: {other:?}")
            }
        }
    }
}

#[test]
fn forcing_row_tighten_commits_fixings_and_handles_wide_overflow() {
    // When try_apply_forcing_row declines because shifting y into r_ovf overflows i64,
    // tighten_row_vars must commit the exact variable fixings via both row_lo (+coeff)
    // and row_hi (-coeff) and recover exact optimality certificates.
    let big = i64::MAX / 2;
    let cases = [
        // (row_iv, x_coeff, y_coeff): row_lo with +coeff and row_hi with -coeff.
        (ge(10), 1_i64, 1_i64),
        (le(-10), -1_i64, -1_i64),
    ];
    for (row_iv, ax, ay) in cases {
        let mut builder = Model::builder();
        let vx = builder.add_var(fin(0, 5), 2).unwrap();
        let vy = builder.add_var(fin(0, 5), 3).unwrap();
        let vw = builder.add_var(fin(0, 5), 1).unwrap();
        let vz = builder.add_var(fin(0, 10), 1).unwrap();
        let _ = builder
            .add_row_with_entries(row_iv, &[(vx, ax), (vy, ay)])
            .unwrap();
        // Shift for y = 5 is -5 * big; i64::MAX - (-5 * big) overflows i64 in can_shift_row.
        // Feasible at (x=5, y=5, w=0, z=0), non-redundant because 5 * big + 10 > i64::MAX.
        let _ = builder
            .add_row_with_entries(le(i64::MAX), &[(vy, -big), (vw, big), (vz, 1)])
            .unwrap();
        let _ = builder
            .add_row_with_entries(ge(1), &[(vx, 1), (vz, 1)])
            .unwrap();
        let model = builder.build().unwrap();

        let mut clk = clock();
        let mut ctrl = RunControl::new(&mut clk, RunLimits::unbounded());
        match PresolveResult::run(&model, Orientation::Primal, &mut ctrl).unwrap() {
            PresolveResult::Reduced(red) => {
                assert!(
                    red.stats.bounds_tightened > 0,
                    "expected tighten_row_vars to commit exact fixing when forcing row declines"
                );
            }
            PresolveResult::Solved(_) => {}
            other @ (PresolveResult::Infeasible(_)
            | PresolveResult::Unbounded(_)
            | PresolveResult::Stopped(_)) => {
                panic!("unexpected forcing/tighten outcome: {other:?}")
            }
        }
        assert_presolve_matches_off(&model);
    }

    // Same overflow-decline path when the forced y = 5 makes the LP infeasible: verify Farkas.
    let mut b_inf = Model::builder();
    let x = b_inf.add_var(fin(0, 5), 2).unwrap();
    let y = b_inf.add_var(fin(0, 5), 3).unwrap();
    let z = b_inf.add_var(fin(0, 10), 1).unwrap();
    let _ = b_inf
        .add_row_with_entries(ge(10), &[(x, 1), (y, 1)])
        .unwrap();
    let _ = b_inf
        .add_row_with_entries(le(i64::MAX), &[(y, big), (z, 1)])
        .unwrap();
    let m_inf = b_inf.build().unwrap();
    let mut c_inf = clock();
    let mut ctrl_inf = RunControl::new(&mut c_inf, RunLimits::unbounded());
    let PresolveResult::Infeasible(raw_farkas) =
        PresolveResult::run(&m_inf, Orientation::Primal, &mut ctrl_inf).unwrap()
    else {
        panic!("expected infeasible outcome from overflow-decline tighten_row_vars");
    };
    let _ = verify_raw_farkas_on_model(&m_inf, raw_farkas);

    // Extreme i64::MIN + 1 / i64::MAX bounds and i128-overflowing activities: no panic, sound.
    let mut b_ext = Model::builder();
    let e0 = b_ext.add_var(fin(i64::MIN + 1, i64::MAX), 1).unwrap();
    let e1 = b_ext.add_var(fin(i64::MIN + 1, i64::MAX), 1).unwrap();
    let e2 = b_ext.add_var(fin(0, 10), 1).unwrap();
    let _ = b_ext
        .add_row_with_entries(le(0), &[(e0, i64::MAX), (e1, i64::MAX), (e2, 1)])
        .unwrap();
    let _ = b_ext
        .add_row_with_entries(ge(0), &[(e0, 1), (e1, 1), (e2, 1)])
        .unwrap();
    let m_ext = b_ext.build().unwrap();
    let mut c_ext = clock();
    let mut ctrl_ext = RunControl::new(&mut c_ext, RunLimits::unbounded());
    let res = PresolveResult::run(&m_ext, Orientation::Primal, &mut ctrl_ext).unwrap();
    assert!(!matches!(res, PresolveResult::Infeasible(_)));
}

#[test]
fn dualize_proves_infeasibility_and_handles_solved_and_unbounded() {
    // Dual unbounded in presolve (empty infeasible row) -> primal infeasible with verified Farkas.
    let mut b_empty_inf = Model::builder();
    let _x0 = b_empty_inf.add_var(ge(0), 1).unwrap();
    let _ = b_empty_inf.add_row_with_entries(ge(5), &[]).unwrap();
    let m_empty_inf = b_empty_inf.build().unwrap();
    let mut empty_clk = clock();
    let mut empty_ctrl = RunControl::new(&mut empty_clk, RunLimits::unbounded());
    let PresolveResult::Infeasible(raw_farkas) =
        PresolveResult::run(&m_empty_inf, Orientation::Dualized, &mut empty_ctrl).unwrap()
    else {
        panic!("expected dualized presolve to prove primal infeasibility");
    };
    let ray: Vec<_> = raw_farkas
        .dual_ray
        .into_iter()
        .map(|(r, v)| (r, CertValue::from_value(v.to_value().unwrap())))
        .collect();
    let _ = FarkasCertificate::verify(&m_empty_inf, ray).unwrap();

    // Non-empty infeasible LP -> solving dualized model yields unbounded ray uncrushed to Farkas.
    let mut b_inf = Model::builder();
    let x = b_inf.add_var(ge(0), 1).unwrap();
    let _ = b_inf.add_row_with_entries(ge(5), &[(x, 1)]).unwrap();
    let _ = b_inf.add_row_with_entries(le(2), &[(x, 1)]).unwrap();
    let m_inf = b_inf.build().unwrap();
    let d_inf = DualizedModel::try_build(&m_inf).unwrap().unwrap();
    let mut dual_clk = clock();
    let mut dual_ctrl = RunControl::new(&mut dual_clk, RunLimits::unbounded());
    let LpOutcome::Unbounded(dual_unb) = solve(
        d_inf.model(),
        &Policy::new().with_presolve(PresolveMode::Off),
        &exec_single(),
        &mut dual_ctrl,
    )
    .unwrap() else {
        panic!("expected dual of infeasible LP to be unbounded");
    };
    let ray_vals = value::narrow_pairs(dual_unb.ray()).unwrap();
    let orig_farkas = d_inf.uncrush_farkas::<Value>(&ray_vals).unwrap();
    let cert_farkas: Vec<_> = orig_farkas
        .into_iter()
        .map(|(r, v)| (r, CertValue::from_value(v)))
        .collect();
    let _ = FarkasCertificate::verify(&m_inf, cert_farkas).unwrap();

    // Dual solved directly -> primal solved with verified optimality cert on original model.
    let mut b_sol = Model::builder();
    let x1 = b_sol.add_var(ge(0), 2).unwrap();
    let x2 = b_sol.add_var(ge(0), 3).unwrap();
    let _ = b_sol.add_row_with_entries(ge(4), &[(x1, 1)]).unwrap();
    let _ = b_sol.add_row_with_entries(ge(1), &[(x2, 1)]).unwrap();
    let m_sol = b_sol.build().unwrap();
    let mut c_sol = clock();
    let mut ctrl_sol = RunControl::new(&mut c_sol, RunLimits::unbounded());
    let PresolveResult::Solved(raw_sol) =
        PresolveResult::run(&m_sol, Orientation::Dualized, &mut ctrl_sol).unwrap()
    else {
        panic!("expected dualized presolve to solve LP directly");
    };
    let mut cp = IndexVec::with_capacity(raw_sol.primal.len());
    for (_, v) in raw_sol.primal.iter() {
        let _ = cp
            .push(CertValue::from_value(v.to_value().unwrap()))
            .unwrap();
    }
    let mut cd = IndexVec::with_capacity(raw_sol.dual.len());
    for (_, v) in raw_sol.dual.iter() {
        let _ = cd
            .push(CertValue::from_value(v.to_value().unwrap()))
            .unwrap();
    }
    let cert = OptimalityCertificate::verify(&m_sol, cp, cd).unwrap();
    assert_eq!(cert.objective(), &CertValue::from_i64(11));

    // Primal unbounded (dual infeasible) -> falls back seamlessly to primal presolve.
    let mut b_unb = Model::builder();
    let u = b_unb.add_var(ge(0), -1).unwrap();
    let v = b_unb.add_var(ge(0), -1).unwrap();
    let _ = b_unb
        .add_row_with_entries(fin(1, 1), &[(u, 1), (v, -1)])
        .unwrap();
    let m_unb = b_unb.build().unwrap();
    let mut c_unb = clock();
    let mut ctrl_unb = RunControl::new(&mut c_unb, RunLimits::unbounded());
    let res_unb = PresolveResult::run(&m_unb, Orientation::Dualized, &mut ctrl_unb).unwrap();
    assert!(matches!(res_unb, PresolveResult::Unbounded(_)));

    // Duplicate dual column rejected by uncrush_farkas.
    let col0 = LpCol::new(0);
    assert_eq!(
        d_inf
            .uncrush_farkas(&[(col0, Value::ONE), (col0, Value::ONE)])
            .unwrap_err(),
        Error::InvalidCertificate(CertError::DuplicateRow)
    );
}

#[cfg(feature = "bigint")]
#[test]
fn exact_val_normalization_and_bigint_postsolve_escalation() {
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};

    use milp_exact::Rational;

    assert_eq!(CertValue::from_rational(Rational::from(0)), CertValue::ZERO);
    assert_eq!(CertValue::from_rational(Rational::from(1)), CertValue::ONE);

    let mut builder = Model::builder();
    let free_var = builder.add_var(free(), 1).unwrap();
    let bounded_var = builder.add_var(fin(0, 10), 2).unwrap();
    let _ = builder
        .add_row_with_entries(fin(1, 1), &[(free_var, 1), (bounded_var, 1)])
        .unwrap();
    let model = builder.build().unwrap();

    let mut clk = clock();
    let mut ctrl = RunControl::new(&mut clk, RunLimits::unbounded());
    let post = match PresolveResult::run(&model, Orientation::Primal, &mut ctrl).unwrap() {
        PresolveResult::Reduced(red) => match red.postsolve {
            Postsolve::Primal(p) => p,
            Postsolve::Dualized(_) => panic!("expected primal postsolve"),
        },
        PresolveResult::Solved(_) => {
            // Also verify postsolve works cleanly with Rational directly.
            let map = BasisMap::empty(2, 1).unwrap();
            PrimalPostsolve::new(map, Vec::new())
        }
        other @ (PresolveResult::Infeasible(_)
        | PresolveResult::Unbounded(_)
        | PresolveResult::Stopped(_)) => panic!("unexpected presolve result: {other:?}"),
    };
    let huge = Rational::from(1_i64 << 60) * Rational::from(1_i64 << 60);
    let big_red_p = IndexVec::try_constant(post.basis_map().red_var_count(), huge.clone()).unwrap();
    let big_red_d =
        IndexVec::try_constant(post.basis_map().red_row_count(), Rational::from(0)).unwrap();
    let (op, _) = post
        .postsolve_primal_dual::<Rational>(&big_red_p, &big_red_d)
        .unwrap();
    assert_eq!(op.len(), 2);

    // Negating 2^383 (`-Value::MIN`) normalizes back to Small(Value::MIN) with matching Hash/Eq.
    let hash_of = |val: &CertValue| {
        let mut hasher = DefaultHasher::new();
        val.hash(&mut hasher);
        hasher.finish()
    };
    let v_min = Value::new(Wide::MIN, Wide::ONE).unwrap();
    let pos_min = CertValue::from_rational(-v_min.to_rational());
    assert!(pos_min.to_value().is_none(), "2^383 must be Big");
    let neg = pos_min.checked_neg().unwrap();
    let expected_min = CertValue::from_value(v_min);
    assert_eq!(neg.to_value(), Some(v_min));
    assert_eq!(neg, expected_min);
    assert_eq!(hash_of(&neg), hash_of(&expected_min));
}

#[test]
fn postsolve_f64_primal_rejects_non_finite_overflow() {
    use milp_core::coord::{LpCol, LpRow};
    use milp_core::domain::{Coeff, NonZeroCoeff};

    use crate::error::{Error, Stage};

    // orig has 2 cols (col 0 substituted out via col 0 + 2 * col 1 = 0), red keeps col 1.
    let map = BasisMap::new(
        milp_core::coord::SpaceMap::from_entries(
            IndexVec::try_from_iter([None, Some(milp_core::coord::PresolvedCol::new(0))]).unwrap(),
        ),
        IndexVec::try_from_iter([milp_core::coord::OrigCol::new(1)]).unwrap(),
        milp_core::coord::SpaceMap::from_entries(IndexVec::try_from_iter([None]).unwrap()),
        IndexVec::new(),
    )
    .unwrap();
    let op = RecoveryOp::SubstituteFreeCol(SubstituteFreeColOp {
        col: LpCol::new(0),
        row: LpRow::new(0),
        coeff: NonZeroCoeff::from_i64(1).unwrap(),
        rhs: Coeff::ZERO,
        min_obj_col: Coeff::ZERO,
        row_entries: vec![(LpCol::new(1), Coeff::try_from(2_i64).unwrap())],
        col_other_entries: Vec::new(),
    });
    let post = PrimalPostsolve::new(map, vec![op]);
    let huge = IndexVec::try_constant(1, f64::MAX).unwrap();
    assert_eq!(
        post.postsolve_f64_primal(&huge),
        Err(Error::NumericalFailure {
            stage: Stage::Presolve
        })
    );
    let nan = IndexVec::try_constant(1, f64::NAN).unwrap();
    assert_eq!(
        post.postsolve_f64_primal(&nan),
        Err(Error::NumericalFailure {
            stage: Stage::Presolve
        })
    );
}

#[test]
fn doubleton_substitutes_and_preserves_unboxed_endpoints() {
    // Semi-infinite pair x >= 0, y >= 0 in x + y == 1 must stay unboxed under Doubleton.
    let mut b_unb = Model::builder();
    let ux = b_unb.add_var(ge(0), 1).unwrap();
    let uy = b_unb.add_var(ge(0), 2).unwrap();
    let uz = b_unb.add_var(ge(0), 3).unwrap();
    let _ = b_unb
        .add_row_with_entries(fin(1, 1), &[(ux, 1), (uy, 1)])
        .unwrap();
    let _ = b_unb
        .add_row_with_entries(ge(2), &[(ux, 1), (uz, 1)])
        .unwrap();
    let _ = b_unb
        .add_row_with_entries(le(4), &[(uy, 1), (uz, 1)])
        .unwrap();
    let m_unb = b_unb.build().unwrap();
    let mut ps = PresolveState::from_model(&m_unb).unwrap();
    let mut clk = clock();
    let mut ctrl = RunControl::new(&mut clk, RunLimits::unbounded());
    let mut ws = PresolveWorkspace::new(ps.orig_row_count().try_into().unwrap());
    let pass_stats = match PresolvePassId::Doubleton
        .run(&mut ps, &mut ws, &mut ctrl)
        .unwrap()
    {
        std::ops::ControlFlow::Continue(res) => res,
        std::ops::ControlFlow::Break(_) => panic!("unexpected terminal"),
    };
    assert_eq!(pass_stats.cols_removed, 0, "must not box semi-infinite var");
    assert!(ps.var_bounds(ux).unwrap().upper().is_unbounded());
    assert!(ps.var_bounds(uy).unwrap().upper().is_unbounded());
    assert_presolve_matches_off(&m_unb);

    // Boxed doubleton equality substitutes cleanly and certifies exact primal/dual.
    let mut b_box = Model::builder().with_sense(ObjSense::Minimize);
    let x = b_box.add_var(fin(0, 5), 4).unwrap();
    let y = b_box.add_var(fin(0, 5), 1).unwrap();
    let z = b_box.add_var(fin(0, 6), 2).unwrap();
    let _ = b_box
        .add_row_with_entries(fin(4, 4), &[(x, 1), (y, 1)])
        .unwrap();
    let _ = b_box
        .add_row_with_entries(ge(3), &[(x, 1), (z, 1)])
        .unwrap();
    let _ = b_box
        .add_row_with_entries(le(7), &[(y, 1), (z, 1)])
        .unwrap();
    let m_box = b_box.build().unwrap();
    assert_presolve_matches_off(&m_box);

    // Free variable doubleton with semi-infinite partner preserves unboxed partner.
    let mut b_free = Model::builder().with_sense(ObjSense::Maximize);
    let fx = b_free.add_var(Interval::unbounded(), 2).unwrap();
    let fy = b_free.add_var(ge(0), 1).unwrap();
    let fz = b_free.add_var(fin(0, 5), 3).unwrap();
    let _ = b_free
        .add_row_with_entries(fin(3, 3), &[(fx, 1), (fy, -2)])
        .unwrap();
    let _ = b_free
        .add_row_with_entries(le(10), &[(fx, 1), (fz, 1)])
        .unwrap();
    let m_free = b_free.build().unwrap();
    assert_presolve_matches_off(&m_free);
}

#[test]
fn parallel_rows_merges_tightens_and_certifies_farkas() {
    // Proportional rows with exact tighter bound merge and certify identically.
    let mut b_opt = Model::builder().with_sense(ObjSense::Minimize);
    let x = b_opt.add_var(ge(0), 2).unwrap();
    let y = b_opt.add_var(ge(0), 3).unwrap();
    let _ = b_opt
        .add_row_with_entries(ge(2), &[(x, 1), (y, 2)])
        .unwrap();
    let _ = b_opt
        .add_row_with_entries(ge(8), &[(x, 2), (y, 4)])
        .unwrap();
    let _ = b_opt
        .add_row_with_entries(le(10), &[(x, -1), (y, 1)])
        .unwrap();
    let m_opt = b_opt.build().unwrap();
    let mut ps = PresolveState::from_model(&m_opt).unwrap();
    let mut clk = clock();
    let mut ctrl = RunControl::new(&mut clk, RunLimits::unbounded());
    let mut ws = PresolveWorkspace::new(ps.orig_row_count().try_into().unwrap());
    let pass_stats = match PresolvePassId::ParallelRows
        .run(&mut ps, &mut ws, &mut ctrl)
        .unwrap()
    {
        std::ops::ControlFlow::Continue(res) => res,
        std::ops::ControlFlow::Break(_) => panic!("unexpected terminal"),
    };
    assert_eq!(pass_stats.rows_removed, 1);
    assert_presolve_matches_off(&m_opt);

    // Conflicting proportional rows yield exact Farkas certificate.
    let mut b_inf = Model::builder();
    let ix = b_inf.add_var(ge(0), 1).unwrap();
    let iy = b_inf.add_var(ge(0), 1).unwrap();
    let _ = b_inf
        .add_row_with_entries(ge(5), &[(ix, 1), (iy, 2)])
        .unwrap();
    let _ = b_inf
        .add_row_with_entries(le(8), &[(ix, 2), (iy, 4)])
        .unwrap();
    let m_inf = b_inf.build().unwrap();
    let mut c2 = clock();
    let mut ct2 = RunControl::new(&mut c2, RunLimits::unbounded());
    assert!(matches!(
        PresolveResult::run(&m_inf, Orientation::Primal, &mut ct2).unwrap(),
        PresolveResult::Infeasible(_)
    ));
    assert_presolve_matches_off(&m_inf);
}

#[test]
fn parallel_cols_merges_sums_bounds_and_splits_solution_and_ray() {
    let mut b_opt = Model::builder().with_sense(ObjSense::Minimize);
    let x0 = b_opt.add_var(fin(0, 3), 2).unwrap();
    let x1 = b_opt.add_var(fin(1, 4), 4).unwrap();
    let x2 = b_opt.add_var(ge(0), 1).unwrap();
    let _ = b_opt
        .add_row_with_entries(ge(5), &[(x0, 1), (x1, 2), (x2, 1)])
        .unwrap();
    let _ = b_opt
        .add_row_with_entries(le(12), &[(x0, 2), (x1, 4), (x2, -1)])
        .unwrap();
    let m_opt = b_opt.build().unwrap();
    let mut ps = PresolveState::from_model(&m_opt).unwrap();
    let mut clk = clock();
    let mut ctrl = RunControl::new(&mut clk, RunLimits::unbounded());
    let mut ws = PresolveWorkspace::new(ps.orig_row_count().try_into().unwrap());
    let pass_stats = match PresolvePassId::ParallelCols
        .run(&mut ps, &mut ws, &mut ctrl)
        .unwrap()
    {
        std::ops::ControlFlow::Continue(res) => res,
        std::ops::ControlFlow::Break(_) => panic!("unexpected terminal"),
    };
    assert_eq!(pass_stats.cols_removed, 1);
    assert_presolve_matches_off(&m_opt);

    // Unbounded parallel columns preserve unbounded ray postsolve.
    let mut b_unb = Model::builder().with_sense(ObjSense::Minimize);
    let u0 = b_unb.add_var(ge(0), -1).unwrap();
    let u1 = b_unb.add_var(ge(0), -2).unwrap();
    let _ = b_unb
        .add_row_with_entries(ge(1), &[(u0, 1), (u1, 2)])
        .unwrap();
    let _ = b_unb
        .add_row_with_entries(ge(2), &[(u0, 2), (u1, 4)])
        .unwrap();
    let m_unb = b_unb.build().unwrap();
    assert_presolve_matches_off(&m_unb);
}

#[test]
fn dominance_fixes_dominated_column_with_exact_dual_and_farkas() {
    let mut builder = Model::builder().with_sense(ObjSense::Minimize);
    let dom = builder.add_var(ge(0), 1).unwrap();
    let dominated = builder.add_var(ge(0), 5).unwrap();
    let other = builder.add_var(ge(0), 2).unwrap();
    let _ = builder
        .add_row_with_entries(ge(3), &[(dom, 2), (dominated, 2), (other, 1)])
        .unwrap();
    let _ = builder
        .add_row_with_entries(ge(4), &[(dom, 3), (dominated, 1), (other, 1)])
        .unwrap();
    let _ = builder
        .add_row_with_entries(le(10), &[(dom, 1), (dominated, 1), (other, 2)])
        .unwrap();
    let model = builder.build().unwrap();
    let mut ps = PresolveState::from_model(&model).unwrap();
    let mut clk = clock();
    let mut ctrl = RunControl::new(&mut clk, RunLimits::unbounded());
    let mut ws = PresolveWorkspace::new(ps.orig_row_count().try_into().unwrap());
    let pass_stats = match PresolvePassId::Dominance
        .run(&mut ps, &mut ws, &mut ctrl)
        .unwrap()
    {
        std::ops::ControlFlow::Continue(res) => res,
        std::ops::ControlFlow::Break(_) => panic!("unexpected terminal"),
    };
    assert!(pass_stats.cols_removed >= 1, "expected dominated col fixed");
    assert_presolve_matches_off(&model);
}

#[test]
fn bug4_hard_work_stop_never_enters_reduced_completion() {
    use milp_core::clock::StopKind;

    let mut builder = Model::builder();
    let vx = builder.add_var(fin(5, 5), 1).unwrap();
    let vy = builder.add_var(ge(0), 2).unwrap();
    let vz = builder.add_var(ge(0), 3).unwrap();
    let _ = builder
        .add_row_with_entries(ge(1), &[(vx, 1), (vy, 1), (vz, 1)])
        .unwrap();
    let model = builder.build().unwrap();

    // Very tight hard WorkStop should return Stopped(WorkStop), never Reduced.
    let mut clk = clock();
    let mut ctrl = RunControl::new(
        &mut clk,
        RunLimits::unbounded().with_stop_deadline(Deadline::at(WorkMark::new(40))),
    );
    let res = PresolveResult::run(&model, Orientation::Primal, &mut ctrl).unwrap();
    assert!(
        matches!(res, PresolveResult::Stopped(StopKind::WorkStop)),
        "expected hard WorkStop, got {res:?}"
    );
}

#[test]
fn edge5_finalize_empty_rows_handles_large_obj_offset() {
    // Two variables fixed to large bounds whose cost*value sum overflows i64 offset.
    let big = 1_i64 << 32;
    let mut b = Model::builder();
    let x = b.add_var(fin(big, big), big).unwrap();
    let y = b.add_var(fin(big, big), big).unwrap();
    let _ = b.add_row_with_entries(ge(0), &[(x, 1), (y, 1)]).unwrap();
    let model = b.build().unwrap();

    let mut ps = PresolveState::from_model(&model).unwrap();
    ps.deactivate_row(LpRow::new(0)).unwrap();
    let term = ps.finalize_empty_rows().unwrap();
    assert!(matches!(term, super::PresolveTerminal::Solved));
}

#[test]
fn postsolve_cert_dual_farkas_primal_and_dualized() {
    use milp_core::domain::Coeff;

    use crate::cert::DualFarkasCertificate;

    // Primal: x0 substituted out via x0 + 2*x1 = 0, x1 free with cost -1 -> ray x1=+1 gives x0=-2.
    let map = BasisMap::new(
        milp_core::coord::SpaceMap::from_entries(
            IndexVec::try_from_iter([None, Some(milp_core::coord::PresolvedCol::new(0))]).unwrap(),
        ),
        IndexVec::try_from_iter([milp_core::coord::OrigCol::new(1)]).unwrap(),
        milp_core::coord::SpaceMap::from_entries(IndexVec::try_from_iter([None]).unwrap()),
        IndexVec::new(),
    )
    .unwrap();
    let op = RecoveryOp::SubstituteFreeCol(SubstituteFreeColOp {
        col: LpCol::new(0),
        row: LpRow::new(0),
        coeff: milp_core::domain::NonZeroCoeff::from_i64(1).unwrap(),
        rhs: Coeff::ZERO,
        min_obj_col: Coeff::ZERO,
        row_entries: vec![(LpCol::new(1), Coeff::try_from(2_i64).unwrap())],
        col_other_entries: Vec::new(),
    });
    let primal_post = PrimalPostsolve::new(map, vec![op]);
    let post = Postsolve::Primal(primal_post.clone());

    let mut b = Model::builder();
    let x0 = b.add_var(free(), 0).unwrap();
    let x1 = b.add_var(free(), -1).unwrap();
    let _ = b
        .add_row_with_entries(fin(0, 0), &[(x0, 1), (x1, 2)])
        .unwrap();
    let model = b.build().unwrap();

    let ray = post
        .postsolve_cert_dual_farkas(&[(LpCol::new(0), CertValue::ONE)])
        .unwrap()
        .expect("primal stack returns dual-farkas ray");
    let _ = DualFarkasCertificate::verify(&model, ray).unwrap();

    // Dualized stack returns Ok(None) cleanly so caller falls back to unpresolved solve.
    let dualized = DualizedModel::try_build(&model).unwrap().unwrap();
    let dual_post = Postsolve::Dualized(Box::new(super::postsolve::DualizedPostsolve::new(
        primal_post,
        dualized,
    )));
    assert_eq!(
        dual_post
            .postsolve_cert_dual_farkas(&[(LpCol::new(0), CertValue::ONE)])
            .unwrap(),
        None
    );
}

#[test]
fn replace_row_rejects_duplicates_without_mutating() {
    use milp_core::domain::Coeff;

    let mut b = Model::builder();
    let x = b.add_var(ge(0), 1).unwrap();
    let y = b.add_var(ge(0), 1).unwrap();
    let _ = b.add_row_with_entries(ge(1), &[(x, 1), (y, 2)]).unwrap();
    let model = b.build().unwrap();

    let mut ps = PresolveState::from_model(&model).unwrap();
    let err = ps
        .replace_row(
            LpRow::new(0),
            Coeff::from_interval(ge(5)).unwrap(),
            vec![(x, Coeff::ONE), (x, Coeff::ONE)],
        )
        .unwrap_err();
    assert_eq!(err, Error::DimensionMismatch);
    // Original row entries remain intact after rejected replace_row.
    let entries = ps.active_row_entries(LpRow::new(0)).unwrap();
    assert_eq!(entries.len(), 2);
}
