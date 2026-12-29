use milp_core::clock::{DetClock, FamilyWeights};
use milp_core::coord::WorkerId;
use milp_core::domain::{Endpoint, Interval, ObjSense};
use milp_core::exec::Execution;
use milp_core::index::IndexVec;
use milp_exact::value::Value;
use proptest::prelude::*;

use super::{Orientation, PresolveResult, presolve};
use crate::basis::Partition;
use crate::lp::Model;
use crate::session::{LpOutcome, solve};
use crate::types::{Policy, PresolveMode, RunControl, RunLimits};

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
        | (LpOutcome::Unbounded(_), LpOutcome::Unbounded(_)) => {}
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
    let res = presolve(&model, Orientation::Primal, &mut ctrl).unwrap();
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
    let res = presolve(&model, Orientation::Primal, &mut ctrl).unwrap();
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
    match presolve(&model, Orientation::Primal, &mut ctrl).unwrap() {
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
        presolve(&m1, Orientation::Primal, &mut ctrl).unwrap(),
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
        presolve(&m2, Orientation::Primal, &mut ctrl2).unwrap(),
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
    let res = presolve(&model, Orientation::Primal, &mut ctrl).unwrap();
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
        presolve(&model, Orientation::Primal, &mut ctrl).unwrap(),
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
    let _ = presolve(&model, Orientation::Primal, &mut ctrl).unwrap();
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
        presolve(&model, Orientation::Primal, &mut ctrl).unwrap()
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
    Partition::from_snapshot(&crushed)
        .unwrap()
        .validate()
        .unwrap();
    let uncrushed = presolved
        .postsolve
        .basis_map()
        .uncrush_basis(&crushed, &model)
        .unwrap();
    Partition::from_snapshot(&uncrushed)
        .unwrap()
        .validate()
        .unwrap();

    // f64 primal postsolve matches vector dimensions cleanly.
    let zeros = IndexVec::try_constant(presolved.model.var_count(), 0.0_f64).unwrap();
    let orig_p = presolved.postsolve.postsolve_f64_primal(&zeros).unwrap();
    assert_eq!(orig_p.len(), model.var_count());
    let _ = presolved
        .postsolve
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
        presolve(&model, Orientation::Primal, &mut ctrl).unwrap()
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
    let PresolveResult::Reduced(red) = presolve(&model, Orientation::Primal, &mut ctrl).unwrap()
    else {
        panic!("expected reduced LP");
    };
    // Reduced objective offset stays exact (0, both overflowing fixes skipped).
    assert_eq!(red.model.obj_offset().get(), 0);
    assert!(red.model.var_count() >= 4);

    // Direct CompactParts::build with out-of-range Wide offset returns ExactOverflow.
    let mut active_cols = milp_core::index::BitSet::new(1);
    let _ = active_cols.insert(crate::types::LpCol::new(0));
    let mut active_rows = milp_core::index::BitSet::new(0);
    let _ = &mut active_rows;
    let parts = super::basis_map::CompactParts {
        sense: ObjSense::Minimize,
        orig_var_count: 1,
        orig_row_count: 0,
        active_cols,
        active_rows,
        active_col_count: 1,
        active_row_count: 0,
        min_obj: IndexVec::try_constant(1, crate::types::Coeff::ZERO).unwrap(),
        obj_offset: milp_exact::wide::Wide::from_i128(i128::from(i64::MAX) + 1),
        var_bounds: IndexVec::try_constant(
            1,
            Interval::new(
                Endpoint::Finite(crate::types::Coeff::ZERO),
                Endpoint::Finite(crate::types::Coeff::ZERO),
            )
            .unwrap(),
        )
        .unwrap(),
        row_bounds: IndexVec::new(),
        by_row: IndexVec::new(),
        ops: Vec::new(),
    };
    assert_eq!(
        parts.build().unwrap_err(),
        crate::types::Error::ExactOverflow
    );
}

#[test]
fn finalize_empty_rows_overflow_falls_back_cleanly() {
    let half = i64::MAX / 2;
    let mut b = Model::builder();
    let _x = b.add_var(fin(10, 10), half).unwrap();
    let model = b.build().unwrap();

    let mut c = clock();
    let mut ctrl = RunControl::new(&mut c, RunLimits::unbounded());
    assert_eq!(
        presolve(&model, Orientation::Primal, &mut ctrl).unwrap_err(),
        crate::types::Error::ExactOverflow
    );

    // session::solve catches ExactOverflow from presolve and falls back cleanly.
    let mut c_on = clock();
    let mut ctrl_on = RunControl::new(&mut c_on, RunLimits::unbounded());
    let out = solve(
        &model,
        &Policy::new().with_presolve(PresolveMode::Standard),
        &exec_single(),
        &mut ctrl_on,
    )
    .unwrap();
    assert!(matches!(out, LpOutcome::Optimal(_)));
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
    let PresolveResult::Reduced(red) = presolve(&model, Orientation::Primal, &mut ctrl).unwrap()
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
        .set_nonbasic_status(
            crate::types::structural_col(red_x),
            crate::basis::Status::AtLower,
        )
        .unwrap();
    let uncrushed = red
        .postsolve
        .basis_map()
        .uncrush_basis(&red_part.snapshot(), &model)
        .unwrap();
    assert_eq!(
        uncrushed
            .col_status()
            .get(crate::types::structural_col(x))
            .copied(),
        Some(crate::basis::Status::Free)
    );
    let mut session = crate::session::Session::new(model, Policy::new()).unwrap();
    session.restore_basis(&uncrushed).unwrap();
    let mut c2 = clock();
    let mut ctrl2 = RunControl::new(&mut c2, RunLimits::unbounded());
    assert!(matches!(
        session.solve(&exec_single(), &mut ctrl2).unwrap(),
        LpOutcome::Optimal(_)
    ));

    // Also confirm BasisMap::new rejects mismatched dimensions.
    assert_eq!(
        super::BasisMap::new(
            2,
            1,
            IndexVec::try_constant(1, None).unwrap(),
            IndexVec::new(),
            IndexVec::try_constant(1, None).unwrap(),
            IndexVec::new(),
        )
        .unwrap_err(),
        crate::types::Error::DimensionMismatch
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
        .add_row_with_entries(le(10), &[(c0, 1), (c1, 1), (c2, 1)])
        .unwrap();
    let _ = b_dup
        .add_row_with_entries(ge(1), &[(c0, 1), (c1, -1), (c2, 1)])
        .unwrap();
    let m_dup = b_dup.build().unwrap();
    let mut clk = clock();
    let mut ctrl = RunControl::new(&mut clk, RunLimits::unbounded());
    let PresolveResult::Reduced(red) = presolve(&m_dup, Orientation::Primal, &mut ctrl).unwrap()
    else {
        panic!("expected reduced LP");
    };
    let r0 = crate::types::LpRow::new(0);
    let col0 = crate::types::LpCol::new(0);
    assert_eq!(
        red.postsolve
            .postsolve_farkas(&[(r0, Value::ONE), (r0, Value::ONE)])
            .unwrap_err(),
        crate::types::Error::InvalidCertificate("duplicate row in Farkas ray")
    );
    let base = IndexVec::try_constant(red.model.var_count(), Value::ZERO).unwrap();
    assert_eq!(
        red.postsolve
            .postsolve_unbounded_ray(&base, &[(col0, Value::ONE), (col0, Value::ONE)])
            .unwrap_err(),
        crate::types::Error::InvalidCertificate("duplicate column in ray")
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
    let stop_limits = RunLimits::unbounded().with_stop_deadline(milp_core::clock::Deadline::at(
        milp_core::clock::WorkMark::new(0),
    ));
    let mut ctrl_stop = RunControl::new(&mut c_stop, stop_limits);
    assert!(matches!(
        presolve(&model, Orientation::Primal, &mut ctrl_stop).unwrap(),
        PresolveResult::Stopped(_)
    ));

    let mut clk = clock();
    let mut ctrl = RunControl::new(&mut clk, RunLimits::unbounded());
    let PresolveResult::Reduced(red) = presolve(&model, Orientation::Primal, &mut ctrl).unwrap()
    else {
        panic!("expected reduced LP");
    };
    let red_p = IndexVec::try_constant(red.model.var_count(), 1.5_f64).unwrap();
    let orig_p = red.postsolve.postsolve_f64_primal(&red_p).unwrap();
    assert!((*orig_p.get(vx).unwrap() - 2.0).abs() < 1e-12);
    assert!((*orig_p.get(vy).unwrap() - 1.5).abs() < 1e-12);
}

#[cfg(feature = "bigint")]
#[test]
fn exact_val_normalization_and_bigint_postsolve_escalation() {
    use milp_exact::Rational;

    assert_eq!(
        super::ExactVal::from_rational(Rational::from(0)),
        super::ExactVal::ZERO
    );
    assert_eq!(
        super::ExactVal::from_rational(Rational::from(1)),
        super::ExactVal::ONE
    );

    let mut b = Model::builder();
    let f = b.add_var(free(), 1).unwrap();
    let y = b.add_var(fin(0, 10), 2).unwrap();
    let _ = b
        .add_row_with_entries(fin(1, 1), &[(f, 1), (y, 1)])
        .unwrap();
    let model = b.build().unwrap();

    let mut c = clock();
    let mut ctrl = RunControl::new(&mut c, RunLimits::unbounded());
    let post = match presolve(&model, Orientation::Primal, &mut ctrl).unwrap() {
        PresolveResult::Reduced(red) => red.postsolve,
        PresolveResult::Solved(_) => {
            // Also verify postsolve works cleanly with Rational directly.
            let map = super::BasisMap::empty(2, 1).unwrap();
            super::Postsolve::new(map, Vec::new())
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
}
