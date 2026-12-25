//! Unit and scaling-ladder tests for LP presolve and basis uncrushing.

use std::sync::Arc;

use proptest::prelude::*;

use milp_core::clock;
use milp_exact::value;

use crate::model::{
    column, row, {builder, fixture},
};
use crate::session::snapshot;
use crate::{policy, presolve, session, solve};

mod work;

#[test]
fn row_and_objective_gcd_and_fixed_vars_preserve_exact_optimum() {
    let mut b = builder::Builder::new();
    let x = b.column(fixture::bounds(3, 3)).unwrap();
    let y = b.column(fixture::bounds(0, 10)).unwrap();
    let z = b.column(fixture::bounds(0, 10)).unwrap();
    // 2*x + 4*y + 6*z >= 14  =>  4*y + 6*z >= 8  =>  2*y + 3*z >= 4
    b.row(
        fixture::terms([(x, 2), (y, 4), (z, 6)]),
        row::Range::AtLeast(14),
    )
    .unwrap();
    // Redundant row: y + z <= 100
    b.row(fixture::terms([(y, 1), (z, 1)]), row::Range::AtMost(100))
        .unwrap();
    let (b, _) = b
        .objective(fixture::terms([(x, 10), (y, 6), (z, 12)]))
        .unwrap();
    let orig = Arc::new(b.build());

    let presolve::Outcome::Presolved(presolved) = presolve::presolve(&orig) else {
        panic!("expected feasible presolved model");
    };
    assert_eq!(presolved.stats().columns.fixed_vars, 1);
    assert_eq!(presolved.stats().rows.redundant_rows, 1);
    assert_eq!(presolved.stats().scaling.objective_gcd, 6);
    assert_eq!(presolved.stack().objective_offset(), 30);

    let mut eng = session::Session::new(
        Arc::new(presolved.model().clone()),
        policy::SimplexPolicy::default(),
    );
    let req = solve::Request::new(solve::Budget::new(solve::Pivots::new(1000)));
    let solve::Outcome::Optimal(view) = eng.solve(req).unwrap() else {
        panic!("expected optimal");
    };
    let red_vals: Vec<value::Value> = (0..presolved.model().columns())
        .map(|c| {
            let id = column::Id::new(c);
            value::Value::from_i128(view.value(id).unwrap().round() as i128)
        })
        .collect();
    let restored = presolved.stack().restore_dyadic(&red_vals).unwrap();
    assert_eq!(restored.len(), 3);
    assert_eq!(restored.first().copied(), Some(value::Value::from_i128(3)));
    // Optimal: x=3, y=2, z=0 => orig obj = 30 + 12 = 42.
    let red_safe = view.safe().unwrap().unwrap().value();
    let total_safe = red_safe
        .checked_mul_i128(presolved.stack().objective_gcd())
        .unwrap()
        .checked_add(value::Value::from_i128(
            presolved.stack().objective_offset(),
        ))
        .unwrap();
    assert_eq!(total_safe.ceil(), Some(42));
}

#[test]
fn forcing_row_infeasible_detected_by_presolve() {
    let mut b = builder::Builder::new();
    let x = b.column(fixture::bounds(0, 2)).unwrap();
    let y = b.column(fixture::bounds(0, 2)).unwrap();
    // Row 0 forces x = 2, y = 2 (act_max = 4 == 4), then Row 1 (x + 2*y <= 5) is violated (6 > 5).
    b.row(fixture::terms([(x, 1), (y, 1)]), row::Range::Equal(4))
        .unwrap();
    b.row(fixture::terms([(x, 1), (y, 2)]), row::Range::AtMost(5))
        .unwrap();
    let (b, _) = b.objective(fixture::terms([(x, 1), (y, 1)])).unwrap();
    let orig = b.build();

    assert_eq!(presolve::presolve(&orig), presolve::Outcome::Infeasible);
}

#[test]
fn free_column_singleton_and_parallel_cols_reduce_and_restore() {
    let mut b = builder::Builder::new();
    let free = b
        .steered(fixture::bounds(-1000, 1000), column::Steering::BOTH)
        .unwrap();
    let x1 = b.column(fixture::bounds(0, 5)).unwrap();
    let x2 = b.column(fixture::bounds(0, 5)).unwrap();
    // free + 2*x1 + 2*x2 = 10 => free = 10 - 2*x1 - 2*x2
    b.row(
        fixture::terms([(free, 1), (x1, 2), (x2, 2)]),
        row::Range::Equal(10),
    )
    .unwrap();
    // x1 + x2 >= 3
    b.row(fixture::terms([(x1, 1), (x2, 1)]), row::Range::AtLeast(3))
        .unwrap();
    let (b, _) = b
        .objective(fixture::terms([(free, 3), (x1, 10), (x2, 10)]))
        .unwrap();
    let orig = b.build();

    let presolve::Outcome::Presolved(presolved) = presolve::presolve(&orig) else {
        panic!("expected reduced");
    };
    assert_eq!(presolved.stats().columns.free_col_singletons, 1);
    assert_eq!(presolved.stats().columns.parallel_cols, 1);
    // After merging x1 + x2, singleton tightening x >= 3 leaves empty col x fixed at 3!
    assert_eq!(presolved.model().columns(), 0);
    assert_eq!(presolved.model().rows(), 0);
    assert_eq!(presolved.stack().objective_offset(), 42);

    let restored = presolved.stack().restore_dyadic(&[]).unwrap();
    // x1 + x2 = 3, free = 10 - 6 = 4
    assert_eq!(restored.first().copied(), Some(value::Value::from_i128(4)));
    assert_eq!(
        restored
            .get(1)
            .copied()
            .unwrap()
            .checked_add(*restored.get(2).unwrap()),
        Some(value::Value::from_i128(3))
    );
}

#[test]
fn steered_row_retains_written_bound_against_dual_fixing_and_emission() {
    let m = 1_i64 << 50;
    let mut b = builder::Builder::new();
    let w = b.column(fixture::bounds(0, 0)).unwrap();
    let x = b
        .steered(fixture::bounds(-2 * m, 2 * m), column::Steering::BOTH)
        .unwrap();
    let y = b.column(fixture::bounds(m, m + 10)).unwrap();
    let z = b.column(fixture::bounds(0, 1000)).unwrap();
    // R1: -m - 100 <= w + x + y <= m (lower bound is below steering activity -m)
    b.row(
        fixture::terms([(w, 1), (x, 1), (y, 1)]),
        fixture::between(-m - 100, m),
    )
    .unwrap();
    // R2: x + z >= -2m
    b.row(
        fixture::terms([(x, 1), (z, 1)]),
        row::Range::AtLeast(-2 * m),
    )
    .unwrap();
    let (b, _) = b
        .objective(fixture::terms([(x, 100), (y, 1), (z, 1)]))
        .unwrap();
    let orig = Arc::new(b.build());

    let presolve::Outcome::Presolved(presolved) = presolve::presolve(&orig) else {
        panic!("expected presolved outcome");
    };
    assert_eq!(presolved.stats().columns.fixed_vars, 1);
    assert_eq!(presolved.model().columns(), 3);
    assert_eq!(presolved.model().rows(), 2);
    assert_eq!(
        presolved.reduced_rows().first().map(|r| r.range),
        Some(fixture::between(-m - 100, m))
    );
    assert_eq!(
        presolved.reduced_rows().get(1).map(|r| r.range),
        Some(row::Range::AtLeast(-2 * m))
    );
}

fn check_random_sparse_lp_presolve_matches_direct_solve(seed: u64, ncols: usize, nrows: usize) {
    let mut rng = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut next_u64 = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };

    let mut b = builder::Builder::new();
    let mut cols = Vec::with_capacity(ncols);
    let mut col_bounds = Vec::with_capacity(ncols);
    for _ in 0..ncols {
        let kind = next_u64() % 5;
        let (lo, hi, steer) = match kind {
            0 => {
                let v = (next_u64() % 7) as i64;
                (v, v, column::Steering::NONE)
            }
            1 => (-1000, 1000, column::Steering::BOTH),
            2 => (
                0,
                1000,
                column::Steering::of(column::SideRole::Owned, column::SideRole::Steering),
            ),
            _ => {
                let lo = -((next_u64() % 5) as i64);
                let hi = lo + ((next_u64() % 10 + 1) as i64);
                (lo, hi, column::Steering::NONE)
            }
        };
        let boxed = fixture::bounds(lo, hi);
        let id = if steer.any() {
            b.steered(boxed, steer).unwrap()
        } else {
            b.column(boxed).unwrap()
        };
        cols.push(id);
        col_bounds.push((lo, hi, steer));
    }

    let mut row_ok = true;
    for _ in 0..nrows {
        let mut pairs = Vec::new();
        for &id in &cols {
            if next_u64().is_multiple_of(3) {
                let coeff = ((next_u64() % 9) as i64) - 4;
                if coeff != 0 {
                    pairs.push((id, coeff));
                }
            }
        }
        let rhs = ((next_u64() % 21) as i64) - 10;
        let range = match next_u64() % 4 {
            0 => row::Range::Equal(rhs),
            1 => row::Range::AtLeast(rhs),
            2 => row::Range::AtMost(rhs),
            _ => fixture::between(rhs, rhs + 5),
        };
        if b.row(fixture::terms(pairs), range).is_err() {
            row_ok = false;
            break;
        }
    }
    if !row_ok {
        return;
    }

    let obj_pairs: Vec<_> = cols
        .iter()
        .filter_map(|&id| {
            let c = ((next_u64() % 11) as i64) - 5;
            (c != 0).then_some((id, c))
        })
        .collect();
    let Ok((b, _)) = b.objective(fixture::terms(obj_pairs)) else {
        return;
    };
    let orig = Arc::new(b.build());

    let req = solve::Request::new(solve::Budget::new(solve::Pivots::new(10_000)));
    let mut orig_eng = session::Session::new(Arc::clone(&orig), policy::SimplexPolicy::default());
    let orig_out = orig_eng.solve(req).unwrap();

    match presolve::presolve(&orig) {
        presolve::Outcome::Infeasible => {
            assert!(
                !matches!(orig_out, solve::Outcome::Optimal(_)),
                "presolve reported infeasible while direct solve was {orig_out:?}"
            );
        }
        presolve::Outcome::Fault(fault) => panic!("{fault}"),
        presolve::Outcome::Presolved(presolved) => {
            let red = Arc::new(presolved.model().clone());
            let mut red_eng =
                session::Session::new(Arc::clone(&red), policy::SimplexPolicy::default());
            let red_out = red_eng.solve(req).unwrap();
            match (&orig_out, &red_out) {
                (solve::Outcome::Infeasible(_), solve::Outcome::Infeasible(_)) => {}
                (solve::Outcome::Optimal(vo), solve::Outcome::Optimal(vr)) => {
                    let orig_safe = vo.safe().unwrap();
                    let red_safe = vr.safe().unwrap();
                    match (orig_safe, red_safe) {
                        (Some(_), Some(_)) => {
                            let orig_obj = vo.objective().unwrap();
                            let red_obj = vr.objective().unwrap()
                                * (presolved.stack().objective_gcd() as f64)
                                + (presolved.stack().objective_offset() as f64);
                            let tol = 1e-5 * (1.0 + orig_obj.abs().max(red_obj.abs()));
                            assert!(
                                (orig_obj - red_obj).abs() <= tol,
                                "orig={orig_obj} vs red={red_obj}"
                            );
                        }
                        (None, None) => {}
                        (o, r) => {
                            panic!("boundedness mismatch: orig_safe={o:?} vs red_safe={r:?}");
                        }
                    }
                }
                (solve::Outcome::Optimal(vo), solve::Outcome::Unsolved(_)) => {
                    let _ = vo;
                }
                _ => {}
            }
        }
        presolve::Outcome::Cancelled => unreachable!("uncancelled presolve never cancels"),
    }
}

#[test]
fn regression_sparse_lp_presolve_seed_8654_ncols_11_nrows_5() {
    check_random_sparse_lp_presolve_matches_direct_solve(8654, 11, 5);
}

proptest! {
    #![proptest_config(milp_testkit::proptest_config(64))]

    #[test]
    fn random_sparse_lp_presolve_matches_direct_solve(
        seed in 1_u64..10_000,
        ncols in 3_usize..16,
        nrows in 2_usize..12,
    ) {
        check_random_sparse_lp_presolve_matches_direct_solve(seed, ncols, nrows);
    }
}

#[test]
fn equality_doubleton_substitutes_and_transfers_bounds_exactly() {
    let mut b = builder::Builder::new();
    let x = b.column(fixture::bounds(0, 10)).unwrap();
    let y = b.column(fixture::bounds(2, 20)).unwrap();
    let z = b.column(fixture::bounds(0, 10)).unwrap();
    // y - x == 4  =>  y = 4 + x, with y in [2, 20] => x in [-2, 16] intersected with [0, 10] => x in [0, 10].
    b.row(fixture::terms([(y, 1), (x, -1)]), row::Range::Equal(4))
        .unwrap();
    // y + z >= 11  =>  (4 + x) + z >= 11  =>  x + z >= 7
    b.row(fixture::terms([(y, 1), (z, 1)]), row::Range::AtLeast(11))
        .unwrap();
    let (b, _) = b
        .objective(fixture::terms([(x, 1), (y, 3), (z, 2)]))
        .unwrap();
    let orig = Arc::new(b.build());

    let presolve::Outcome::Presolved(presolved) = presolve::presolve(&orig) else {
        panic!("expected presolved");
    };
    assert_eq!(presolved.stats().columns.doubletons, 1);

    let req = solve::Request::new(solve::Budget::new(solve::Pivots::new(1000)));
    let mut orig_eng = session::Session::new(Arc::clone(&orig), policy::SimplexPolicy::default());
    let solve::Outcome::Optimal(vo) = orig_eng.solve(req).unwrap() else {
        panic!("expected orig optimal");
    };

    let red = Arc::new(presolved.model().clone());
    let mut red_eng = session::Session::new(Arc::clone(&red), policy::SimplexPolicy::default());
    let solve::Outcome::Optimal(vr) = red_eng.solve(req).unwrap() else {
        panic!("expected red optimal");
    };
    let red_vals: Vec<value::Value> = (0..red.columns())
        .map(|c| {
            let v = vr.value(column::Id::new(c)).unwrap();
            value::Value::from_i128(v.round() as i128)
        })
        .collect();
    let orig_vals = presolved.stack().restore_dyadic(&red_vals).unwrap();
    // Optimal: z = 7, x = 0, y = 4, obj = 4*3 + 7*2 = 26.
    assert_eq!(
        orig_vals
            .get(1)
            .unwrap()
            .checked_sub(*orig_vals.first().unwrap())
            .unwrap(),
        value::Value::from_i128(4)
    );
    let red_safe = vr.safe().unwrap().unwrap().value();
    let restored_obj = red_safe
        .checked_mul_i128(presolved.stack().objective_gcd())
        .unwrap()
        .checked_add(value::Value::from_i128(
            presolved.stack().objective_offset(),
        ))
        .unwrap();
    let orig_safe = vo.safe().unwrap().unwrap().value();
    assert_eq!(restored_obj, orig_safe);
}

#[test]
fn degree_two_equality_doubleton_substitutes_and_postsolves_exactly() {
    let mut b = builder::Builder::new();
    let x = b.column(fixture::bounds(0, 10)).unwrap();
    let y = b.column(fixture::bounds(1, 20)).unwrap();
    let z = b.column(fixture::bounds(0, 10)).unwrap();
    let w = b.column(fixture::bounds(0, 10)).unwrap();
    // y - x == 3 => y = 3 + x
    b.row(fixture::terms([(y, 1), (x, -1)]), row::Range::Equal(3))
        .unwrap();
    // y appears in two other rows while x, z, w retain degree >= 2 so equality doubleton
    // aggregation substitutes y through production `presolve::presolve`.
    b.row(fixture::terms([(y, 1), (z, 1)]), row::Range::AtLeast(8))
        .unwrap();
    b.row(fixture::terms([(y, 1), (w, 1)]), row::Range::AtLeast(9))
        .unwrap();
    b.row(
        fixture::terms([(x, 1), (z, 1), (w, 1)]),
        fixture::between(3, 25),
    )
    .unwrap();
    let (b, _) = b
        .objective(fixture::terms([(x, 1), (y, 2), (z, 5), (w, 5)]))
        .unwrap();
    let orig = Arc::new(b.build());

    let presolve::Outcome::Presolved(presolved) = presolve::presolve(&orig) else {
        panic!("expected presolved");
    };
    assert_eq!(presolved.stats().columns.doubletons, 1);

    let req = solve::Request::new(solve::Budget::new(solve::Pivots::new(1000)));
    let mut orig_eng = session::Session::new(Arc::clone(&orig), policy::SimplexPolicy::default());
    let solve::Outcome::Optimal(vo) = orig_eng.solve(req).unwrap() else {
        panic!("expected orig optimal");
    };
    let red = Arc::new(presolved.model().clone());
    let mut red_eng = session::Session::new(Arc::clone(&red), policy::SimplexPolicy::default());
    let solve::Outcome::Optimal(vr) = red_eng.solve(req).unwrap() else {
        panic!("expected red optimal");
    };
    let red_vals: Vec<value::Value> = (0..red.columns())
        .map(|c| {
            let v = vr.value(column::Id::new(c)).unwrap();
            value::Value::from_i128(v.round() as i128)
        })
        .collect();
    let orig_vals = presolved.stack().restore_dyadic(&red_vals).unwrap();
    assert_eq!(
        orig_vals
            .get(1)
            .unwrap()
            .checked_sub(*orig_vals.first().unwrap())
            .unwrap(),
        value::Value::from_i128(3)
    );
    let red_safe = vr.safe().unwrap().unwrap().value();
    let restored_obj = red_safe
        .checked_mul_i128(presolved.stack().objective_gcd())
        .unwrap()
        .checked_add(value::Value::from_i128(
            presolved.stack().objective_offset(),
        ))
        .unwrap();
    let orig_safe = vo.safe().unwrap().unwrap().value();
    assert_eq!(restored_obj, orig_safe);
}

#[test]
fn scaled_parallel_columns_merge_and_restore_dyadic_exactly() {
    let mut b = builder::Builder::new();
    let x = b.column(fixture::bounds(0, 1)).unwrap();
    let y = b.column(fixture::bounds(0, 4)).unwrap();
    let w = b.column(fixture::bounds(0, 5)).unwrap();
    // A_y = 3 * A_x and c_y = 3 * c_x; w prevents dual-fixing of the merged variable.
    b.row(
        fixture::terms([(x, 2), (y, 6), (w, 1)]),
        row::Range::AtLeast(8),
    )
    .unwrap();
    b.row(
        fixture::terms([(x, -1), (y, -3), (w, 1)]),
        row::Range::AtMost(-1),
    )
    .unwrap();
    let (b, _) = b
        .objective(fixture::terms([(x, 2), (y, 6), (w, 1)]))
        .unwrap();
    let orig = Arc::new(b.build());

    let presolve::Outcome::Presolved(presolved) = presolve::presolve(&orig) else {
        panic!("expected presolved");
    };
    assert!(presolved.stats().columns.parallel_cols >= 1);
    assert!(presolved.stack().steps().iter().any(|step| {
        matches!(
            step,
            presolve::Reduction::ParallelScaledMerged { scale, .. } if scale.get() == 3
        )
    }));

    // Restore a reduced value z = 2 (x_partner = 1, rem = 1 => x_col = 1/3) via restore_dyadic.
    let restored = presolved
        .stack()
        .restore_dyadic(&[value::Value::from_i128(2), value::Value::from_i128(4)])
        .unwrap();
    let x_val = *restored.first().unwrap();
    let y_val = *restored.get(1).unwrap();
    let combined = x_val
        .checked_add(y_val.checked_mul_i128(3).unwrap())
        .unwrap();
    assert_eq!(combined, value::Value::from_i128(2));
    assert_eq!(x_val, value::Value::from_i128(1));
}

#[test]
fn degree_two_equality_doubleton_handles_high_degree_partner_without_cliff() {
    let mut b = builder::Builder::new();
    let e = b.column(fixture::bounds(0, 10)).unwrap();
    let k = b.column(fixture::bounds(0, 10)).unwrap();
    let s: Vec<_> = (0..5)
        .map(|_| b.column(fixture::bounds(0, 10)).unwrap())
        .collect();
    b.row(fixture::terms([(e, 1), (k, -1)]), row::Range::Equal(1))
        .unwrap();
    b.row(
        fixture::terms([(e, 1), (*s.first().unwrap(), 1)]),
        row::Range::AtLeast(2),
    )
    .unwrap();
    for &si in &s {
        b.row(fixture::terms([(k, 1), (si, 1)]), row::Range::AtLeast(3))
            .unwrap();
    }
    let link_s: Vec<_> = s.iter().map(|&si| (si, 1)).collect();
    b.row(fixture::terms(link_s), row::Range::AtMost(40))
        .unwrap();
    let (b, _) = b.objective(fixture::terms([(e, 1), (k, 2)])).unwrap();
    let orig = Arc::new(b.build());

    // Partner `k` has degree 6 without hitting any artificial partner-degree cutoff (`net_fill <= -2`).
    let presolve::Outcome::Presolved(presolved) = presolve::presolve(&orig) else {
        panic!("expected presolved");
    };
    assert_eq!(presolved.stats().columns.doubletons, 1);

    let req = solve::Request::new(solve::Budget::new(solve::Pivots::new(2_000)));
    let mut direct_eng = session::Session::new(Arc::clone(&orig), policy::SimplexPolicy::default());
    let solve::Outcome::Optimal(vo) = direct_eng.solve(req).unwrap() else {
        panic!("expected direct optimal");
    };
    let direct_safe = vo.safe().unwrap().unwrap().value();

    let red_model = Arc::new(presolved.model().clone());
    let mut red_eng =
        session::Session::new(Arc::clone(&red_model), policy::SimplexPolicy::default());
    let solve::Outcome::Optimal(vr) = red_eng.solve(req).unwrap() else {
        panic!("expected red optimal");
    };
    let red_primals: Vec<f64> = (0..red_model.columns())
        .map(|c| {
            red_model
                .column_id(c)
                .and_then(|cid| vr.value(cid))
                .unwrap_or(0.0)
        })
        .collect();
    let red_snap = red_eng.basis(snapshot::Weights::Drop);
    let uncrushed = presolved
        .stack()
        .restore_basis(&orig, &red_snap, Some(&red_primals))
        .unwrap();
    let mut warm_eng = session::Session::new(Arc::clone(&orig), policy::SimplexPolicy::default());
    warm_eng.load(&uncrushed).unwrap();
    let solve::Outcome::Optimal(vw) = warm_eng.solve(req).unwrap() else {
        panic!("expected warm optimal");
    };
    assert_eq!(vw.safe().unwrap().unwrap().value(), direct_safe);
}

#[test]
fn continuous_activity_propagation_tightens_floor_ceil_and_detects_infeasible() {
    let mut b = builder::Builder::new();
    let x = b.column(fixture::bounds(0, 10)).unwrap();
    let y = b.column(fixture::bounds(0, 2)).unwrap();
    // 3*x + 2*y >= 9 with y <= 2  =>  3*x >= 5 => floor(5/3) = 1 -> tightens x >= 1 while
    // preserving fractional x = 5/3 if y = 2.
    b.row(fixture::terms([(x, 3), (y, 2)]), row::Range::AtLeast(9))
        .unwrap();
    let (b, _) = b.objective(fixture::terms([(x, 1), (y, 1)])).unwrap();
    let model = b.build();

    let presolve::Outcome::Presolved(presolved) = presolve::presolve(&model) else {
        panic!("expected presolved");
    };
    assert!(presolved.stats().rows.activity_tightenings >= 1);
    assert_eq!(
        presolved
            .reduced_columns()
            .first()
            .map(|c| c.bounds.lower()),
        Some(1)
    );

    let mut inf_b = builder::Builder::new();
    let ix = inf_b.column(fixture::bounds(0, 1)).unwrap();
    let iy = inf_b.column(fixture::bounds(0, 1)).unwrap();
    let iz = inf_b.column(fixture::bounds(0, 5)).unwrap();
    inf_b
        .row(fixture::terms([(ix, 1), (iz, 1)]), row::Range::AtMost(0))
        .unwrap();
    inf_b
        .row(fixture::terms([(ix, 2), (iy, 2)]), row::Range::AtLeast(3))
        .unwrap();
    let (inf_b, _) = inf_b.objective(fixture::terms([(ix, 1)])).unwrap();
    assert_eq!(
        presolve::presolve(&inf_b.build()),
        presolve::Outcome::Infeasible
    );
}

#[test]
fn inequality_col_singleton_substitutes_and_postsolves_exactly() {
    let mut b = builder::Builder::new();
    let x1 = b.column(fixture::bounds(0, 8)).unwrap();
    let xs = b
        .steered(
            fixture::bounds(0, 1_000),
            column::Steering::of(column::SideRole::Owned, column::SideRole::Steering),
        )
        .unwrap();
    // xs appears only in R0: x1 + xs >= 10, cost 3 on xs (push xs down to 10 - x1).
    // With x1 <= 8, xs >= 2 >= 0 is implied, and xs has steering upper bound, so R0 and xs
    // both eliminate and x1 picks x1 = 0, restoring xs = 10, obj = 30.
    b.row(fixture::terms([(x1, 1), (xs, 1)]), row::Range::AtLeast(10))
        .unwrap();
    let (b, _) = b.objective(fixture::terms([(x1, 10), (xs, 3)])).unwrap();
    let orig = Arc::new(b.build());

    let presolve::Outcome::Presolved(presolved) = presolve::presolve(&orig) else {
        panic!("expected presolved");
    };
    assert_eq!(presolved.stats().columns.dual_col_singletons, 1);
    assert_eq!(presolved.model().columns(), 0);

    let restored = presolved.stack().restore_dyadic(&[]).unwrap();
    assert_eq!(restored.first().copied(), Some(value::Value::from_i128(0)));
    assert_eq!(restored.get(1).copied(), Some(value::Value::from_i128(10)));
    assert_eq!(presolved.stack().objective_offset(), 30);
}

#[test]
fn multi_objective_lexicographic_presolve_preserves_constraint_reductions() {
    let mut b = builder::Builder::new();
    let x = b.column(fixture::bounds(0, 5)).unwrap();
    let y = b.column(fixture::bounds(0, 5)).unwrap();
    let free = b
        .steered(fixture::bounds(-100, 100), column::Steering::BOTH)
        .unwrap();
    // free + x + y == 6
    b.row(
        fixture::terms([(free, 1), (x, 1), (y, 1)]),
        row::Range::Equal(6),
    )
    .unwrap();
    // x + y >= 4
    b.row(fixture::terms([(x, 1), (y, 1)]), row::Range::AtLeast(4))
        .unwrap();
    let (b, _) = b
        .objectives([
            fixture::terms([(free, 2), (x, 3), (y, 5)]),
            fixture::terms([(free, 1), (x, -1), (y, 2)]),
        ])
        .unwrap();
    let orig = b.build();

    let presolve::Outcome::Presolved(presolved) = presolve::presolve(&orig) else {
        panic!("expected presolved");
    };
    assert_eq!(presolved.model().objectives(), 2);
    assert_eq!(presolved.stats().columns.free_col_singletons, 1);
    assert_eq!(presolved.stack().objective_offsets(), &[12, 6]);
}

#[test]
fn restore_basis_uncrushes_mixed_reductions_across_scaling_ladder() {
    for k in [1_usize, 2, 3] {
        let mut b = builder::Builder::new();
        let mut obj_terms = Vec::new();
        let mut link_terms = Vec::new();

        for idx in 0..k {
            let fixed = b.column(fixture::bounds(2, 2)).unwrap();
            let free = b
                .steered(fixture::bounds(-1000, 1000), column::Steering::BOTH)
                .unwrap();
            let x = b.column(fixture::bounds(0, 10)).unwrap();
            let y = b.column(fixture::bounds(1, 20)).unwrap();
            let p1 = b.column(fixture::bounds(0, 3)).unwrap();
            let p2 = b.column(fixture::bounds(0, 3)).unwrap();
            let s1 = b.column(fixture::bounds(0, 2)).unwrap();
            let s2 = b.column(fixture::bounds(0, 4)).unwrap();
            let dual_s = b
                .steered(
                    fixture::bounds(0, 1000),
                    column::Steering::of(column::SideRole::Owned, column::SideRole::Steering),
                )
                .unwrap();
            let z = b.column(fixture::bounds(0, 8)).unwrap();

            b.row(fixture::terms([(z, 2)]), row::Range::AtMost(14))
                .unwrap();
            b.row(fixture::terms([(y, 1), (z, 1)]), row::Range::AtMost(500))
                .unwrap();
            b.row(
                fixture::terms([(free, 1), (x, 1), (fixed, 1)]),
                row::Range::Equal(10),
            )
            .unwrap();
            b.row(fixture::terms([(y, 1), (x, -1)]), row::Range::Equal(3))
                .unwrap();
            b.row(
                fixture::terms([(p1, 1), (p2, 1), (s1, 1), (s2, 2), (y, 1)]),
                row::Range::AtLeast(9),
            )
            .unwrap();
            b.row(
                fixture::terms([(p1, -1), (p2, -1), (s1, 2), (s2, 4), (z, 1)]),
                row::Range::AtLeast(1),
            )
            .unwrap();
            b.row(
                fixture::terms([(dual_s, 1), (z, 1)]),
                row::Range::AtLeast(12),
            )
            .unwrap();

            let w = i64::try_from(idx + 1).unwrap();
            obj_terms.extend([
                (fixed, 5),
                (free, 2),
                (x, 3 + w),
                (y, 1),
                (p1, 4),
                (p2, 4),
                (s1, 3),
                (s2, 6),
                (dual_s, 2),
                (z, 7 + w),
            ]);
            link_terms.push((z, 1));
            link_terms.push((x, 1));
        }
        if k > 1 {
            b.row(
                fixture::terms(link_terms),
                row::Range::AtLeast(i64::try_from(k * 2).unwrap()),
            )
            .unwrap();
        }

        let (b, _) = b.objective(fixture::terms(obj_terms)).unwrap();
        let orig = Arc::new(b.build());

        let presolve::Outcome::Presolved(presolved) = presolve::presolve(&orig) else {
            panic!("expected presolved for k={k}");
        };
        let stats = presolved.stats();
        assert!(stats.reduced(), "k={k} should reduce");
        let ku = u32::try_from(k).unwrap();
        assert!(stats.columns.fixed_vars >= ku);
        assert!(stats.rows.singleton_rows >= ku);
        assert!(stats.rows.redundant_rows >= ku);
        assert!(stats.columns.free_col_singletons >= ku);
        assert!(stats.columns.dual_col_singletons >= ku);
        assert!(stats.columns.doubletons >= ku);
        assert!(stats.columns.parallel_cols >= ku * 2);

        let req = solve::Request::new(solve::Budget::new(solve::Pivots::new(5_000)));
        let mut direct_eng =
            session::Session::new(Arc::clone(&orig), policy::SimplexPolicy::default());
        let solve::Outcome::Optimal(direct_view) = direct_eng.solve(req).unwrap() else {
            panic!("expected direct optimal for k={k}");
        };
        let direct_safe = direct_view.safe().unwrap().unwrap().value();

        let red_model = Arc::new(presolved.model().clone());
        let mut red_eng =
            session::Session::new(Arc::clone(&red_model), policy::SimplexPolicy::default());
        let red_primals: Vec<f64> = {
            let solve::Outcome::Optimal(red_view) = red_eng.solve(req).unwrap() else {
                panic!("expected reduced optimal for k={k}");
            };
            (0..red_model.columns())
                .map(|c| {
                    red_model
                        .column_id(c)
                        .and_then(|cid| red_view.value(cid))
                        .unwrap_or(0.0)
                })
                .collect()
        };
        let red_snap = red_eng.basis(snapshot::Weights::Drop);

        for primals_arg in [Some(red_primals.as_slice()), None] {
            let uncrushed = presolved
                .stack()
                .restore_basis(&orig, &red_snap, primals_arg)
                .unwrap();
            let mut warm_eng =
                session::Session::new(Arc::clone(&orig), policy::SimplexPolicy::default());
            warm_eng.load(&uncrushed).unwrap();
            let solve::Outcome::Optimal(warm_view) = warm_eng.solve(req).unwrap() else {
                panic!("expected warm optimal for k={k}");
            };
            let warm_safe = warm_view.safe().unwrap().unwrap().value();
            assert_eq!(
                warm_safe.compare(&direct_safe),
                Some(std::cmp::Ordering::Equal),
                "k={k} warm={} ({warm_safe:?}) vs direct={} ({direct_safe:?})",
                warm_safe.approximate(),
                direct_safe.approximate()
            );
            if primals_arg.is_some() {
                assert!(
                    warm_eng.counters().pivots <= 2,
                    "k={k} uncrushed basis took {} polish pivots",
                    warm_eng.counters().pivots
                );
            }
        }
    }
}

#[test]
fn presolve_with_clock_charges_scan_and_stops_cleanly_at_budget_across_ladder() {
    let mut prev_scan = 0_u64;
    for k in [2_usize, 6, 14] {
        let mut b = builder::Builder::new();
        let mut obj_terms = Vec::new();
        for idx in 0..k {
            let x = b.column(fixture::bounds(0, 10)).unwrap();
            let y = b.column(fixture::bounds(0, 10)).unwrap();
            let z = b.column(fixture::bounds(0, 10)).unwrap();
            b.row(fixture::terms([(x, 1), (y, -1)]), row::Range::Equal(2))
                .unwrap();
            b.row(fixture::terms([(y, 1), (z, 1)]), row::Range::AtLeast(3))
                .unwrap();
            let w = i64::try_from(idx + 1).unwrap();
            obj_terms.extend([(x, 3 + w), (y, 2), (z, 5)]);
        }
        let (b, _) = b.objective(fixture::terms(obj_terms)).unwrap();
        let orig = Arc::new(b.build());

        let mut full_clk =
            clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let presolve::Outcome::Presolved(full_pre) = presolve::presolve_with_clock(
            &orig,
            presolve::PresolveConfig::default(),
            None,
            &mut full_clk,
        ) else {
            panic!("expected full presolve for k={k}");
        };
        assert!(full_pre.stats().reduced());
        let full_scan = full_clk.family_count(clock::CounterFamily::Scan);
        assert!(
            full_scan > prev_scan,
            "expected monotonic Scan scaling across k={k}: prev={prev_scan}, curr={full_scan}"
        );
        prev_scan = full_scan;

        // A tight frame budget strictly below `full_clk.spent_sub_ticks()` must stop cleanly
        // without panicking while keeping any partial PostsolveStack::restore_basis valid.
        let tight_sub = (full_clk.spent_sub_ticks() / 3).max(1);
        let mut tight_clk =
            clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let tight_outcome = {
            let mut frame = tight_clk.push_frame_sub_ticks(tight_sub);
            presolve::presolve_with_clock(
                &orig,
                presolve::PresolveConfig::default(),
                None,
                frame.clock_mut(),
            )
        };
        let presolve::Outcome::Presolved(tight_pre) = tight_outcome else {
            panic!("expected clean Presolved outcome on tight clock for k={k}");
        };
        assert!(
            tight_clk.spent_sub_ticks() < full_clk.spent_sub_ticks(),
            "expected tight budget stop for k={k}: tight={} full={}",
            tight_clk.spent_sub_ticks(),
            full_clk.spent_sub_ticks()
        );

        let req = solve::Request::new(solve::Budget::new(solve::Pivots::new(2_000)));
        let red_model = Arc::new(tight_pre.model().clone());
        let mut red_eng =
            session::Session::new(Arc::clone(&red_model), policy::SimplexPolicy::default());
        let solve::Outcome::Optimal(red_view) = red_eng.solve(req).unwrap() else {
            panic!("expected reduced optimal on tight budget for k={k}");
        };
        let red_safe = red_view.safe().unwrap().unwrap().value();
        let red_primals: Vec<f64> = (0..red_model.columns())
            .map(|c| {
                red_model
                    .column_id(c)
                    .and_then(|cid| red_view.value(cid))
                    .unwrap_or(0.0)
            })
            .collect();
        let red_snap = red_eng.basis(snapshot::Weights::Drop);
        let uncrushed = tight_pre
            .stack()
            .restore_basis(&orig, &red_snap, Some(&red_primals))
            .unwrap();
        let mut warm_eng =
            session::Session::new(Arc::clone(&orig), policy::SimplexPolicy::default());
        warm_eng.load(&uncrushed).unwrap();
        let solve::Outcome::Optimal(warm_view) = warm_eng.solve(req).unwrap() else {
            panic!("expected warm optimal on tight budget for k={k}");
        };
        assert_eq!(warm_view.safe().unwrap().unwrap().value(), red_safe);
    }
}

#[test]
fn parallel_rows_merge_opposite_signs_scaled_and_restore_basis_across_ladder() {
    for k in [2_usize, 3, 4, 8] {
        let mut b = builder::Builder::new();
        let mut obj_terms = Vec::new();
        let mut xs = Vec::with_capacity(k);
        let mut ys = Vec::with_capacity(k);
        for idx in 0..k {
            let x = b.column(fixture::bounds(0, 20)).unwrap();
            let y = b.column(fixture::bounds(0, 20)).unwrap();
            xs.push(x);
            ys.push(y);
            let w = i64::try_from(idx + 1).unwrap();
            // Chained parallel rows where row 0 owns neither tight bound:
            // R0: x + 2*y >= 2 (loose lower), R1: 2*x + 4*y >= 12 (scaled tight lower = 6),
            // R2: -4*x - 8*y >= -24 (opposite-sign scaled upper = 6), turning into x + 2*y == 6!
            b.row(fixture::terms([(x, 1), (y, 2)]), row::Range::AtLeast(2))
                .unwrap();
            b.row(fixture::terms([(x, 2), (y, 4)]), row::Range::AtLeast(12))
                .unwrap();
            b.row(fixture::terms([(x, -4), (y, -8)]), row::Range::AtLeast(-24))
                .unwrap();
            b.row(
                fixture::terms([(x, 1), (y, 1)]),
                row::Range::AtLeast(3 + (w % 3)),
            )
            .unwrap();
            obj_terms.extend([(x, 3 + (w % 4)), (y, 5)]);
        }
        if k >= 2 {
            let mut sum_terms = Vec::new();
            for (&x, &y) in xs.iter().zip(&ys) {
                sum_terms.push((x, 1));
                sum_terms.push((y, 1));
            }
            b.row(
                fixture::terms(sum_terms),
                row::Range::AtLeast(i64::try_from(k * 3).unwrap()),
            )
            .unwrap();
        }
        let (b, _) = b.objective(fixture::terms(obj_terms)).unwrap();
        let orig = Arc::new(b.build());

        let presolve::Outcome::Presolved(presolved) = presolve::presolve(&orig) else {
            panic!("expected presolved for k={k}");
        };
        assert!(
            presolved.stats().rows.parallel_rows >= u32::try_from(k * 2).unwrap(),
            "k={k} parallel_rows={}",
            presolved.stats().rows.parallel_rows
        );

        let req = solve::Request::new(solve::Budget::new(solve::Pivots::new(5_000)));
        let mut direct_eng =
            session::Session::new(Arc::clone(&orig), policy::SimplexPolicy::default());
        let solve::Outcome::Optimal(direct_view) = direct_eng.solve(req).unwrap() else {
            panic!("expected direct optimal for k={k}");
        };
        let direct_safe = direct_view.safe().unwrap().unwrap().value();

        let red_model = Arc::new(presolved.model().clone());
        let mut red_eng =
            session::Session::new(Arc::clone(&red_model), policy::SimplexPolicy::default());
        let solve::Outcome::Optimal(red_view) = red_eng.solve(req).unwrap() else {
            panic!("expected reduced optimal for k={k}");
        };
        let red_primals: Vec<f64> = (0..red_model.columns())
            .map(|c| {
                red_model
                    .column_id(c)
                    .and_then(|cid| red_view.value(cid))
                    .unwrap_or(0.0)
            })
            .collect();
        let red_snap = red_eng.basis(snapshot::Weights::Drop);

        for primals_arg in [Some(red_primals.as_slice()), None] {
            let uncrushed = presolved
                .stack()
                .restore_basis(&orig, &red_snap, primals_arg)
                .unwrap();
            let mut warm_eng =
                session::Session::new(Arc::clone(&orig), policy::SimplexPolicy::default());
            warm_eng.load(&uncrushed).unwrap();
            let solve::Outcome::Optimal(warm_view) = warm_eng.solve(req).unwrap() else {
                panic!("expected warm optimal for k={k}");
            };
            let warm_safe = warm_view.safe().unwrap().unwrap().value();
            assert_eq!(
                warm_safe.compare(&direct_safe),
                Some(std::cmp::Ordering::Equal),
                "k={k} warm={} ({warm_safe:?}) vs direct={} ({direct_safe:?})",
                warm_safe.approximate(),
                direct_safe.approximate()
            );
            if primals_arg.is_some() {
                assert!(
                    warm_eng.counters().pivots <= 2,
                    "k={k} uncrushed parallel-row basis took {} polish pivots",
                    warm_eng.counters().pivots
                );
            }
        }
    }
}

#[test]
fn parallel_rows_equality_merge_both_dual_signs_restore_basis_cleanly() {
    for obj_sign in [1_i64, -1_i64] {
        let mut b = builder::Builder::new();
        let f = b
            .steered(fixture::bounds(-1000, 1000), column::Steering::BOTH)
            .unwrap();
        let x = b.column(fixture::bounds(0, 10)).unwrap();
        let y = b.column(fixture::bounds(0, 10)).unwrap();
        // R0 (`<= 6`, keeper) and R1 (`>= 6`, absorbed) merge into `x + y == 6`, then free col
        // singleton `f + x + y == 10` keeps `x + y == 6` untouched across positive and negative
        // equality dual signs.
        b.row(fixture::terms([(x, 1), (y, 1)]), row::Range::AtMost(6))
            .unwrap();
        b.row(fixture::terms([(x, 1), (y, 1)]), row::Range::AtLeast(6))
            .unwrap();
        b.row(
            fixture::terms([(f, 1), (x, 2), (y, 1)]),
            row::Range::Equal(10),
        )
        .unwrap();
        b.row(fixture::terms([(x, 1), (y, -1)]), row::Range::AtMost(2))
            .unwrap();
        let (b, _) = b
            .objective(fixture::terms([
                (f, 1),
                (x, 2 * obj_sign),
                (y, 5 * obj_sign),
            ]))
            .unwrap();
        let orig = Arc::new(b.build());

        let presolve::Outcome::Presolved(presolved) = presolve::presolve(&orig) else {
            panic!("expected presolved for obj_sign={obj_sign}");
        };
        assert_eq!(presolved.stats().rows.parallel_rows, 1);

        let req = solve::Request::new(solve::Budget::new(solve::Pivots::new(2_000)));
        let mut direct_eng =
            session::Session::new(Arc::clone(&orig), policy::SimplexPolicy::default());
        let solve::Outcome::Optimal(direct_view) = direct_eng.solve(req).unwrap() else {
            panic!("expected direct optimal for obj_sign={obj_sign}");
        };
        let direct_safe = direct_view.safe().unwrap().unwrap().value();

        let red_model = Arc::new(presolved.model().clone());
        let mut red_eng =
            session::Session::new(Arc::clone(&red_model), policy::SimplexPolicy::default());
        let solve::Outcome::Optimal(red_view) = red_eng.solve(req).unwrap() else {
            panic!("expected reduced optimal for obj_sign={obj_sign}");
        };
        let red_primals: Vec<f64> = (0..red_model.columns())
            .map(|c| {
                red_model
                    .column_id(c)
                    .and_then(|cid| red_view.value(cid))
                    .unwrap_or(0.0)
            })
            .collect();
        let red_snap = red_eng.basis(snapshot::Weights::Drop);
        let uncrushed = presolved
            .stack()
            .restore_basis(&orig, &red_snap, Some(&red_primals))
            .unwrap();
        let basic_count = (0..orig.columns())
            .filter(|&c| uncrushed.column_status_at(c) == Some(snapshot::Status::Basic))
            .count()
            + (0..orig.rows())
                .filter(|&r| uncrushed.row_status_at(r) == Some(snapshot::Status::Basic))
                .count();
        assert_eq!(basic_count, orig.rows() as usize);
        let mut warm_eng =
            session::Session::new(Arc::clone(&orig), policy::SimplexPolicy::default());
        warm_eng.load(&uncrushed).unwrap();
        let solve::Outcome::Optimal(warm_view) = warm_eng.solve(req).unwrap() else {
            panic!("expected warm optimal for obj_sign={obj_sign}");
        };
        assert_eq!(warm_view.safe().unwrap().unwrap().value(), direct_safe);
        assert!(warm_eng.counters().pivots <= 2);
    }
}

#[test]
fn parallel_rows_conflict_detects_infeasible() {
    let mut b = builder::Builder::new();
    let x = b.column(fixture::bounds(0, 100)).unwrap();
    let y = b.column(fixture::bounds(0, 100)).unwrap();
    b.row(fixture::terms([(x, 2), (y, 4)]), row::Range::AtLeast(20))
        .unwrap();
    b.row(fixture::terms([(x, -1), (y, -2)]), row::Range::AtLeast(-8))
        .unwrap();
    let (b, _) = b.objective(fixture::terms([(x, 1), (y, 1)])).unwrap();
    assert_eq!(
        presolve::presolve(&b.build()),
        presolve::Outcome::Infeasible
    );
}

#[test]
fn general_aggregator_scaling_ladder_unit_and_non_unit_pivots() {
    for k in [2_usize, 3, 4, 8, 16] {
        let mut b = builder::Builder::new();
        let mut free_vars = Vec::with_capacity(k);
        let mut x_vars = Vec::with_capacity(k);
        let mut y_vars = Vec::with_capacity(k);
        let mut z_vars = Vec::with_capacity(k);
        let mut obj_terms = Vec::new();

        for idx in 0..k {
            let pivot_coeff = match idx % 3 {
                0 => 1_i64,
                1 => 2,
                _ => 3,
            };
            let f = b
                .steered(fixture::bounds(-10_000, 10_000), column::Steering::BOTH)
                .unwrap();
            let x = b.column(fixture::bounds(0, 10)).unwrap();
            let y = b.column(fixture::bounds(0, 10)).unwrap();
            let z = b.column(fixture::bounds(0, 10)).unwrap();
            free_vars.push(f);
            x_vars.push(x);
            y_vars.push(y);
            z_vars.push(z);

            b.row(
                fixture::terms([(f, pivot_coeff), (x, 2), (y, 3), (z, -1)]),
                row::Range::Equal(6 * pivot_coeff),
            )
            .unwrap();
            b.row(
                fixture::terms([(f, pivot_coeff), (x, 2), (y, 4)]),
                row::Range::AtLeast(6 * pivot_coeff + 3),
            )
            .unwrap();
            b.row(fixture::terms([(f, 1), (z, 2)]), row::Range::AtLeast(5))
                .unwrap();

            let f_cost = pivot_coeff * (2 + i64::try_from(idx % 3).unwrap());
            obj_terms.extend([(f, f_cost), (x, 5), (y, 7), (z, 3)]);
        }
        for (x_pair, y_pair) in x_vars.windows(2).zip(y_vars.windows(2)) {
            if let (Some(&xi), Some(&yi_next)) = (x_pair.first(), y_pair.get(1)) {
                b.row(
                    fixture::terms([(xi, 1), (yi_next, 1)]),
                    row::Range::AtLeast(2),
                )
                .unwrap();
            }
        }
        let (b, _) = b.objective(fixture::terms(obj_terms)).unwrap();
        let orig = Arc::new(b.build());

        let presolve::Outcome::Presolved(presolved) = presolve::presolve(&orig) else {
            panic!("expected presolved for k={k}");
        };
        assert!(
            presolved.stats().columns.aggregations >= u32::try_from(k).unwrap(),
            "k={k} aggregations={}",
            presolved.stats().columns.aggregations
        );

        let req = solve::Request::new(solve::Budget::new(solve::Pivots::new(5_000)));
        let mut direct_eng =
            session::Session::new(Arc::clone(&orig), policy::SimplexPolicy::default());
        let solve::Outcome::Optimal(direct_view) = direct_eng.solve(req).unwrap() else {
            panic!("expected direct optimal for k={k}");
        };
        let direct_safe = direct_view.safe().unwrap().unwrap().value();

        let red_model = Arc::new(presolved.model().clone());
        let mut red_eng =
            session::Session::new(Arc::clone(&red_model), policy::SimplexPolicy::default());
        let solve::Outcome::Optimal(red_view) = red_eng.solve(req).unwrap() else {
            panic!("expected reduced optimal for k={k}");
        };
        let red_primals: Vec<f64> = (0..red_model.columns())
            .map(|c| {
                red_model
                    .column_id(c)
                    .and_then(|cid| red_view.value(cid))
                    .unwrap_or(0.0)
            })
            .collect();
        let red_snap = red_eng.basis(snapshot::Weights::Drop);

        let uncrushed = presolved
            .stack()
            .restore_basis(&orig, &red_snap, Some(&red_primals))
            .unwrap();
        let mut warm_eng =
            session::Session::new(Arc::clone(&orig), policy::SimplexPolicy::default());
        warm_eng.load(&uncrushed).unwrap();
        let solve::Outcome::Optimal(warm_view) = warm_eng.solve(req).unwrap() else {
            panic!("expected warm optimal for k={k}");
        };
        assert_eq!(warm_view.safe().unwrap().unwrap().value(), direct_safe);
        assert!(
            warm_eng.counters().pivots <= 2,
            "k={k} uncrushed aggregated basis took {} polish pivots",
            warm_eng.counters().pivots
        );
    }
}

#[test]
fn non_unit_free_and_inequality_col_singletons_reduce_and_restore() {
    let mut b = builder::Builder::new();
    let f = b
        .steered(fixture::bounds(-1000, 1000), column::Steering::BOTH)
        .unwrap();
    let s = b
        .steered(
            fixture::bounds(0, 1000),
            column::Steering::of(column::SideRole::Owned, column::SideRole::Steering),
        )
        .unwrap();
    let x = b.column(fixture::bounds(0, 6)).unwrap();
    let y = b.column(fixture::bounds(0, 6)).unwrap();
    // 3*f + 6*x + 3*y == 18 (non-unit free col singleton `f`, cost 6 divisible by 3).
    b.row(
        fixture::terms([(f, 3), (x, 6), (y, 3)]),
        row::Range::Equal(18),
    )
    .unwrap();
    // 2*s + x >= 12 (non-unit inequality col singleton `s`, x <= 6 => s >= 3 >= 0, cost 4 divisible by 2).
    b.row(fixture::terms([(s, 2), (x, 1)]), row::Range::AtLeast(12))
        .unwrap();
    // x + y >= 4
    b.row(fixture::terms([(x, 1), (y, 1)]), row::Range::AtLeast(4))
        .unwrap();
    let (b, _) = b
        .objective(fixture::terms([(f, 6), (s, 4), (x, 20), (y, 10)]))
        .unwrap();
    let orig = Arc::new(b.build());

    let presolve::Outcome::Presolved(presolved) = presolve::presolve(&orig) else {
        panic!("expected presolved");
    };
    assert_eq!(presolved.stats().columns.free_col_singletons, 1);
    assert_eq!(presolved.stats().columns.dual_col_singletons, 1);

    let req = solve::Request::new(solve::Budget::new(solve::Pivots::new(1000)));
    let mut direct_eng = session::Session::new(Arc::clone(&orig), policy::SimplexPolicy::default());
    let solve::Outcome::Optimal(vo) = direct_eng.solve(req).unwrap() else {
        panic!("expected direct optimal");
    };
    let red_model = Arc::new(presolved.model().clone());
    let mut red_eng = session::Session::new(red_model, policy::SimplexPolicy::default());
    let solve::Outcome::Optimal(vr) = red_eng.solve(req).unwrap() else {
        panic!("expected reduced optimal");
    };
    let red_safe = vr.safe().unwrap().unwrap().value();
    let restored_obj = red_safe
        .checked_mul_i128(presolved.stack().objective_gcd())
        .unwrap()
        .checked_add(value::Value::from_i128(
            presolved.stack().objective_offset(),
        ))
        .unwrap();
    let orig_safe = vo.safe().unwrap().unwrap().value();
    assert_eq!(
        restored_obj.compare(&orig_safe),
        Some(std::cmp::Ordering::Equal)
    );
}

#[test]
fn aggregator_guards_respect_pivot_mult_and_solve_exactly() {
    let mut b = builder::Builder::new();
    let f = b
        .steered(
            fixture::bounds(-1_000_000, 1_000_000),
            column::Steering::BOTH,
        )
        .unwrap();
    let x = b.column(fixture::bounds(0, 10)).unwrap();
    let y = b.column(fixture::bounds(0, 10)).unwrap();
    // Large pivot multiplier 2_000 > default aggr_max_pivot_mult (1_024) when substituting into
    // rows where gcd(2_000, 3) == 1.
    b.row(
        fixture::terms([(f, 2_000), (x, 2_001), (y, 2_003)]),
        row::Range::Equal(4_000),
    )
    .unwrap();
    b.row(fixture::terms([(f, 3), (x, 1)]), row::Range::AtLeast(1))
        .unwrap();
    b.row(fixture::terms([(f, 5), (y, 1)]), row::Range::AtLeast(1))
        .unwrap();
    let (b, _) = b
        .objective(fixture::terms([(f, 2_000), (x, 3_000), (y, 4_000)]))
        .unwrap();
    let orig = Arc::new(b.build());

    let presolve::Outcome::Presolved(guarded) = presolve::presolve(&orig) else {
        panic!("expected presolved");
    };
    // Pivot multiplier 2_000 exceeds aggr_max_pivot_mult=1_024 so aggregation skips cleanly.
    assert_eq!(guarded.stats().columns.aggregations, 0);

    // Raising aggr_max_pivot_mult permits the substitution cleanly and matches exact optimum.
    let perm_cfg = presolve::PresolveConfig {
        aggr_max_pivot_mult: 4_096,
        ..presolve::PresolveConfig::default()
    };
    let presolve::Outcome::Presolved(allowed) =
        presolve::presolve_with_config(&orig, perm_cfg, None)
    else {
        panic!("expected presolved");
    };
    assert_eq!(allowed.stats().columns.aggregations, 1);

    let req = solve::Request::new(solve::Budget::new(solve::Pivots::new(2_000)));
    let mut direct_eng = session::Session::new(Arc::clone(&orig), policy::SimplexPolicy::default());
    let solve::Outcome::Optimal(vo) = direct_eng.solve(req).unwrap() else {
        panic!("expected direct optimal");
    };
    let mut red_eng = session::Session::new(
        Arc::new(allowed.model().clone()),
        policy::SimplexPolicy::default(),
    );
    let solve::Outcome::Optimal(vr) = red_eng.solve(req).unwrap() else {
        panic!("expected reduced optimal");
    };
    let restored_obj = vr
        .safe()
        .unwrap()
        .unwrap()
        .value()
        .checked_mul_i128(allowed.stack().objective_gcd())
        .unwrap()
        .checked_add(value::Value::from_i128(allowed.stack().objective_offset()))
        .unwrap();
    assert_eq!(
        restored_obj.compare(&vo.safe().unwrap().unwrap().value()),
        Some(std::cmp::Ordering::Equal)
    );
}

#[test]
fn aggregator_respects_aggr_max_net_fill_across_threshold() {
    let mut b = builder::Builder::new();
    let f = b
        .steered(fixture::bounds(-10_000, 10_000), column::Steering::BOTH)
        .unwrap();
    let x1 = b.column(fixture::bounds(0, 10)).unwrap();
    let x2 = b.column(fixture::bounds(0, 10)).unwrap();
    let x3 = b.column(fixture::bounds(0, 10)).unwrap();
    let y1 = b.column(fixture::bounds(0, 10)).unwrap();
    let y2 = b.column(fixture::bounds(0, 10)).unwrap();
    let y3 = b.column(fixture::bounds(0, 10)).unwrap();

    // 4-term equality (cost on `f` zero; substituting `f` into 3 disjoint inequalities yields
    // net_fill = 3 * (3 - 1) - 4 = +2 within cumulative budget initial_nnz / 4 = 22 / 4 = 5).
    b.row(
        fixture::terms([(f, 1), (x1, 1), (x2, 1), (x3, 1)]),
        row::Range::Equal(10),
    )
    .unwrap();
    b.row(fixture::terms([(f, 1), (y1, 1)]), row::Range::AtLeast(2))
        .unwrap();
    b.row(fixture::terms([(f, 1), (y2, 1)]), row::Range::AtLeast(2))
        .unwrap();
    b.row(fixture::terms([(f, 1), (y3, 1)]), row::Range::AtLeast(2))
        .unwrap();
    // Couple x_i and y_i so none are column singletons.
    b.row(fixture::terms([(x1, 1), (y1, 1)]), row::Range::AtLeast(1))
        .unwrap();
    b.row(fixture::terms([(x2, 1), (y2, 1)]), row::Range::AtLeast(1))
        .unwrap();
    b.row(fixture::terms([(x3, 1), (y3, 1)]), row::Range::AtLeast(1))
        .unwrap();
    b.row(
        fixture::terms([(x1, 1), (x2, 1), (x3, 1), (y1, 1), (y2, 1), (y3, 1)]),
        row::Range::AtMost(40),
    )
    .unwrap();
    let (b, _) = b
        .objective(fixture::terms([
            (f, 1),
            (x1, 3),
            (x2, 4),
            (x3, 5),
            (y1, 2),
            (y2, 2),
            (y3, 2),
        ]))
        .unwrap();
    let orig = Arc::new(b.build());

    let cfg_block = presolve::PresolveConfig {
        aggr_max_net_fill: 1,
        ..presolve::PresolveConfig::default()
    };
    let presolve::Outcome::Presolved(blocked) =
        presolve::presolve_with_config(&orig, cfg_block, None)
    else {
        panic!("expected blocked presolved");
    };
    assert_eq!(blocked.stats().columns.aggregations, 0);

    let cfg_allow = presolve::PresolveConfig {
        aggr_max_net_fill: 2,
        ..presolve::PresolveConfig::default()
    };
    let presolve::Outcome::Presolved(allowed) =
        presolve::presolve_with_config(&orig, cfg_allow, None)
    else {
        panic!("expected allowed presolved");
    };
    assert_eq!(allowed.stats().columns.aggregations, 1);

    let req = solve::Request::new(solve::Budget::new(solve::Pivots::new(2_000)));
    let mut direct_eng = session::Session::new(Arc::clone(&orig), policy::SimplexPolicy::default());
    let solve::Outcome::Optimal(vo) = direct_eng.solve(req).unwrap() else {
        panic!("expected direct optimal");
    };
    let mut red_eng = session::Session::new(
        Arc::new(allowed.model().clone()),
        policy::SimplexPolicy::default(),
    );
    let solve::Outcome::Optimal(vr) = red_eng.solve(req).unwrap() else {
        panic!("expected reduced optimal");
    };
    let restored_obj = vr
        .safe()
        .unwrap()
        .unwrap()
        .value()
        .checked_mul_i128(allowed.stack().objective_gcd())
        .unwrap()
        .checked_add(value::Value::from_i128(allowed.stack().objective_offset()))
        .unwrap();
    assert_eq!(
        restored_obj.compare(&vo.safe().unwrap().unwrap().value()),
        Some(std::cmp::Ordering::Equal)
    );
}

#[test]
fn aggregator_handles_coefficient_and_bound_limit_overflow_safely() {
    let mut b = builder::Builder::new();
    let p3 = 3_i64 * (1_i64 << 40);
    let p2 = 2_i64 * (1_i64 << 40);
    let big_odd = (1_i64 << 45) + 1;
    let f = b
        .steered(fixture::bounds(-10_000, 10_000), column::Steering::BOTH)
        .unwrap();
    let x = b.column(fixture::bounds(0, 1_000)).unwrap();
    let y = b.column(fixture::bounds(0, 1_000)).unwrap();

    // Row 0 has `gcd == 1` (`big_odd`) so `reduce_row_gcds` keeps full magnitude; against Row 1,
    // `gcd(3*2^40, 2*2^40) = 2^40` => `m_e = 3 <= aggr_max_pivot_mult`, but combining `-big_odd`
    // and `+big_odd` yields `-5 * 2^45`, exceeding `Coefficient::LIMIT = 2^46`.
    b.row(
        fixture::terms([(f, p3), (x, big_odd), (y, 1_i64 << 44)]),
        row::Range::Equal(big_odd),
    )
    .unwrap();
    b.row(
        fixture::terms([(f, p2), (x, -big_odd)]),
        row::Range::AtLeast(-big_odd * 2),
    )
    .unwrap();
    b.row(
        fixture::terms([(f, 5_i64 * (1_i64 << 40)), (y, (1_i64 << 44) + 1)]),
        row::Range::AtLeast(0),
    )
    .unwrap();
    let (b, _) = b
        .objective(fixture::terms([
            (f, p3),
            (x, 7_i64 << 40),
            (y, 5_i64 << 40),
        ]))
        .unwrap();
    let orig = Arc::new(b.build());

    let presolve::Outcome::Presolved(presolved) = presolve::presolve(&orig) else {
        panic!("expected presolved fallback");
    };
    assert_eq!(presolved.stats().columns.aggregations, 0);

    let req = solve::Request::new(solve::Budget::new(solve::Pivots::new(2_000)));
    let mut direct_eng = session::Session::new(Arc::clone(&orig), policy::SimplexPolicy::default());
    let mut red_eng = session::Session::new(
        Arc::new(presolved.model().clone()),
        policy::SimplexPolicy::default(),
    );
    let solve::Outcome::Optimal(vo) = direct_eng.solve(req).unwrap() else {
        panic!("expected direct optimal");
    };
    let solve::Outcome::Optimal(vr) = red_eng.solve(req).unwrap() else {
        panic!("expected reduced optimal");
    };
    let restored = vr
        .safe()
        .unwrap()
        .unwrap()
        .value()
        .checked_mul_i128(presolved.stack().objective_gcd())
        .unwrap()
        .checked_add(value::Value::from_i128(
            presolved.stack().objective_offset(),
        ))
        .unwrap();
    assert_eq!(
        restored.compare(&vo.safe().unwrap().unwrap().value()),
        Some(std::cmp::Ordering::Equal)
    );
}

#[test]
fn aggregator_condition_bound_rejects_chained_multiplier_blowup_across_ladder() {
    for chain_len in [1_usize, 2, 4, 8] {
        let mut b = builder::Builder::new();
        let mut chain_vars = Vec::with_capacity(chain_len + 1);
        for _ in 0..=chain_len {
            chain_vars.push(
                b.steered(fixture::bounds(-10_000, 10_000), column::Steering::BOTH)
                    .unwrap(),
            );
        }
        let aux = b.column(fixture::bounds(0, 100)).unwrap();
        // Each step has `a_e = 1` (`m_e = 1`), yet `mult_r = 2_500 > aggr_max_pivot_mult (1_024)`
        // and `pivot_max_abs / |a_e|` compounds exponentially (`2500^chain_len`) if unguarded.
        for step in 0..chain_len {
            let v_curr = *chain_vars.get(step).unwrap();
            let v_next = *chain_vars.get(step + 1).unwrap();
            b.row(
                fixture::terms([(v_curr, 1), (v_next, -100), (aux, 20)]),
                row::Range::Equal(10),
            )
            .unwrap();
            b.row(
                fixture::terms([(v_curr, 2_500), (aux, 1)]),
                row::Range::AtLeast(1),
            )
            .unwrap();
        }
        let last = *chain_vars.get(chain_len).unwrap();
        b.row(
            fixture::terms([(last, 1), (aux, 1)]),
            row::Range::AtMost(50),
        )
        .unwrap();
        let obj_terms: Vec<_> = chain_vars
            .iter()
            .enumerate()
            .map(|(idx, &v)| (v, i64::try_from(idx + 1).unwrap()))
            .chain(std::iter::once((aux, 3)))
            .collect();
        let (b, _) = b.objective(fixture::terms(obj_terms)).unwrap();
        let orig = Arc::new(b.build());

        let presolve::Outcome::Presolved(presolved) = presolve::presolve(&orig) else {
            panic!("expected presolved outcome");
        };
        for row in presolved.reduced_rows() {
            for &(_, coeff) in &row.terms {
                assert!(
                    coeff.get().abs() <= 2_500 * 1_024,
                    "chain_len={chain_len} coeff {} exceeded condition bound",
                    coeff.get()
                );
            }
        }

        let req = solve::Request::new(solve::Budget::new(solve::Pivots::new(2_000)));
        let mut direct_eng =
            session::Session::new(Arc::clone(&orig), policy::SimplexPolicy::default());
        let mut red_eng = session::Session::new(
            Arc::new(presolved.model().clone()),
            policy::SimplexPolicy::default(),
        );
        let solve::Outcome::Optimal(vo) = direct_eng.solve(req).unwrap() else {
            panic!("expected direct optimal");
        };
        let solve::Outcome::Optimal(vr) = red_eng.solve(req).unwrap() else {
            panic!("expected reduced optimal");
        };
        let restored = vr
            .safe()
            .unwrap()
            .unwrap()
            .value()
            .checked_mul_i128(presolved.stack().objective_gcd())
            .unwrap()
            .checked_add(value::Value::from_i128(
                presolved.stack().objective_offset(),
            ))
            .unwrap();
        assert_eq!(
            restored.compare(&vo.safe().unwrap().unwrap().value()),
            Some(std::cmp::Ordering::Equal)
        );
    }
}

#[test]
fn aggregator_rejection_prices_pivot_scan_and_dead_rows() {
    let mut b = builder::Builder::new();
    let e = b
        .steered(fixture::bounds(-10_000, 10_000), column::Steering::BOTH)
        .unwrap();
    let y = b.column(fixture::bounds(0, 10)).unwrap();
    let z = b.column(fixture::bounds(0, 10)).unwrap();
    // Large ratio `2_500 > aggr_max_pivot_mult (2)` rejects pivot after scanning row_terms.
    b.row(
        fixture::terms([(e, 1), (y, 2_500), (z, 2_500)]),
        row::Range::Equal(10),
    )
    .unwrap();
    // Singleton bounds-redundant row cleaned before aggregation creates a dead row in working.
    b.row(fixture::terms([(z, 1)]), row::Range::AtMost(100))
        .unwrap();
    b.row(fixture::terms([(e, 1), (y, 1)]), row::Range::AtLeast(1))
        .unwrap();
    let (b, _) = b
        .objective(fixture::terms([(e, 1), (y, 3), (z, 2)]))
        .unwrap();
    let orig = Arc::new(b.build());

    let cfg = presolve::PresolveConfig {
        aggr_max_pivot_mult: 2,
        ..Default::default()
    };
    let mut clk = clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
    let out = presolve::presolve_with_clock(&orig, cfg, None, &mut clk);
    assert!(matches!(out, presolve::Outcome::Presolved(_)));
    let scan_ops = clk.stats().get(clock::CounterFamily::Scan);
    assert!(
        scan_ops >= u64::from(orig.rows()),
        "expected DetClock Scan ops ({scan_ops}) to bill rejection and dead rows"
    );
}

#[test]
fn aggregator_allows_unit_pivots_across_heterogeneous_scales_and_solves_exactly() {
    for (chain_count, scale_mult) in [(2_usize, 2_048_i64), (4, 16_384), (6, 65_536)] {
        let mut b = builder::Builder::new();
        let mut free_e = Vec::with_capacity(chain_count);
        let mut free_f = Vec::with_capacity(chain_count);
        let mut x_vars = Vec::with_capacity(chain_count);
        let mut y_vars = Vec::with_capacity(chain_count);
        let mut z_vars = Vec::with_capacity(chain_count);
        let mut w_vars = Vec::with_capacity(chain_count);
        for _ in 0..chain_count {
            free_e.push(
                b.steered(fixture::bounds(-10_000, 10_000), column::Steering::BOTH)
                    .unwrap(),
            );
            free_f.push(
                b.steered(fixture::bounds(-10_000, 10_000), column::Steering::BOTH)
                    .unwrap(),
            );
            x_vars.push(b.column(fixture::bounds(0, 100)).unwrap());
            y_vars.push(b.column(fixture::bounds(0, 100)).unwrap());
            z_vars.push(b.column(fixture::bounds(0, 100)).unwrap());
            w_vars.push(b.column(fixture::bounds(0, 100)).unwrap());
        }
        let shared = b.column(fixture::bounds(0, 50)).unwrap();

        let mut obj = vec![(shared, 5)];
        for i in 0..chain_count {
            let e = *free_e.get(i).unwrap();
            let f = *free_f.get(i).unwrap();
            let x = *x_vars.get(i).unwrap();
            let y = *y_vars.get(i).unwrap();
            let z = *z_vars.get(i).unwrap();
            let w = *w_vars.get(i).unwrap();
            // Unit pivot with |a_e| == pivot_max_abs == 1 into a large-scale row where
            // |coeff_e| == scale_mult > aggr_max_pivot_mult (1_024) does not amplify row scale.
            b.row(
                fixture::terms([(e, -1), (x, 1), (y, 1)]),
                row::Range::Equal(0),
            )
            .unwrap();
            b.row(
                fixture::terms([(e, -scale_mult), (x, scale_mult), (shared, 1)]),
                row::Range::AtLeast(10),
            )
            .unwrap();
            b.row(
                fixture::terms([(e, 1), (z, 1), (y, 1)]),
                row::Range::AtLeast(2),
            )
            .unwrap();
            // Unit pivot with pivot_max_abs = scale_mult > aggr_max_pivot_mult into a unit row
            // (`coeff_f = 1`) keeps the substitution bounded cleanly.
            b.row(
                fixture::terms([(f, 1), (z, scale_mult), (w, 1)]),
                row::Range::Equal(10),
            )
            .unwrap();
            b.row(
                fixture::terms([(f, 1), (x, 1), (w, 1)]),
                row::Range::AtLeast(1),
            )
            .unwrap();
            b.row(
                fixture::terms([(f, 1), (y, 1), (shared, 1)]),
                row::Range::AtMost(100),
            )
            .unwrap();

            obj.push((e, 2));
            obj.push((f, 1));
            obj.push((x, 3));
            obj.push((y, 4));
            obj.push((z, scale_mult * 10));
            obj.push((w, 2));
        }
        let (b, _) = b.objective(fixture::terms(obj)).unwrap();
        let orig = Arc::new(b.build());

        let presolve::Outcome::Presolved(presolved) = presolve::presolve(&orig) else {
            panic!("expected presolved");
        };
        let expected_aggr = u32::try_from(chain_count * 2).unwrap();
        assert!(
            presolved.stats().columns.aggregations >= expected_aggr,
            "chain_count={chain_count} scale_mult={scale_mult}: expected all {expected_aggr} unit pivots aggregated, got {}",
            presolved.stats().columns.aggregations,
        );

        let req = solve::Request::new(solve::Budget::new(solve::Pivots::new(2_000)));
        let mut direct_eng =
            session::Session::new(Arc::clone(&orig), policy::SimplexPolicy::default());
        let mut red_eng = session::Session::new(
            Arc::new(presolved.model().clone()),
            policy::SimplexPolicy::default(),
        );
        let solve::Outcome::Optimal(vo) = direct_eng.solve(req).unwrap() else {
            panic!("expected direct optimal");
        };
        let solve::Outcome::Optimal(vr) = red_eng.solve(req).unwrap() else {
            panic!("expected reduced optimal");
        };
        let restored = vr
            .safe()
            .unwrap()
            .unwrap()
            .value()
            .checked_mul_i128(presolved.stack().objective_gcd())
            .unwrap()
            .checked_add(value::Value::from_i128(
                presolved.stack().objective_offset(),
            ))
            .unwrap();
        let expected_opt = 50 + 20 * i128::try_from(chain_count).unwrap();
        assert_eq!(
            restored.compare(&value::Value::from_i128(expected_opt)),
            Some(std::cmp::Ordering::Equal),
            "chain_count={chain_count} scale_mult={scale_mult}: expected exact opt {expected_opt}, got {restored:?}"
        );
        assert_eq!(
            restored.compare(&vo.safe().unwrap().unwrap().value()),
            Some(std::cmp::Ordering::Equal),
            "chain_count={chain_count} scale_mult={scale_mult}: restored {restored:?} != direct {:?}",
            vo.safe().unwrap().unwrap().value()
        );
    }
}

#[test]
fn restore_basis_carries_adapted_weights_and_reweighs_only_unmapped_basics_across_ladder() {
    use crate::dual::devex_weight as weight;

    for k in [1_usize, 2, 3] {
        let mut b = builder::Builder::new();
        let mut obj_terms = Vec::new();
        let mut link_terms = Vec::new();

        for idx in 0..k {
            let fixed = b.column(fixture::bounds(2, 2)).unwrap();
            let free = b
                .steered(fixture::bounds(-1000, 1000), column::Steering::BOTH)
                .unwrap();
            let x = b.column(fixture::bounds(0, 10)).unwrap();
            let y = b.column(fixture::bounds(1, 20)).unwrap();
            let p1 = b.column(fixture::bounds(0, 3)).unwrap();
            let p2 = b.column(fixture::bounds(0, 3)).unwrap();
            let s1 = b.column(fixture::bounds(0, 2)).unwrap();
            let s2 = b.column(fixture::bounds(0, 4)).unwrap();
            let z = b.column(fixture::bounds(0, 8)).unwrap();

            b.row(fixture::terms([(z, 2)]), row::Range::AtMost(14))
                .unwrap();
            b.row(fixture::terms([(y, 1), (z, 1)]), row::Range::AtMost(500))
                .unwrap();
            b.row(
                fixture::terms([(free, 1), (x, 1), (fixed, 1)]),
                row::Range::Equal(10),
            )
            .unwrap();
            b.row(fixture::terms([(y, 1), (x, -1)]), row::Range::Equal(3))
                .unwrap();
            b.row(
                fixture::terms([(p1, 1), (p2, 1), (s1, 1), (s2, 2), (y, 1)]),
                row::Range::AtLeast(9),
            )
            .unwrap();
            b.row(
                fixture::terms([(p1, -1), (p2, -1), (s1, 2), (s2, 4), (z, 1)]),
                row::Range::AtLeast(1),
            )
            .unwrap();

            let w = i64::try_from(idx + 1).unwrap();
            obj_terms.extend([
                (fixed, 5),
                (free, 2),
                (x, 3 + w),
                (y, 1),
                (p1, 4),
                (p2, 4),
                (s1, 3),
                (s2, 6),
                (z, 7 + w),
            ]);
            link_terms.push((z, 1));
            link_terms.push((x, 1));
        }
        b.row(
            fixture::terms(link_terms),
            row::Range::AtLeast(i64::try_from(k * 2).unwrap()),
        )
        .unwrap();

        let (b, _) = b.objective(fixture::terms(obj_terms)).unwrap();
        let orig = Arc::new(b.build());

        let presolve::Outcome::Presolved(presolved) = presolve::presolve(&orig) else {
            panic!("expected presolved for k={k}");
        };
        let red_model = Arc::new(presolved.model().clone());
        let req = solve::Request::new(solve::Budget::new(solve::Pivots::new(5_000)));
        let mut red_eng =
            session::Session::new(Arc::clone(&red_model), policy::SimplexPolicy::default());
        let solve::Outcome::Optimal(red_view) = red_eng.solve(req).unwrap() else {
            panic!("expected reduced optimal for k={k}");
        };
        let red_primals: Vec<f64> = (0..red_model.columns())
            .map(|c| {
                red_model
                    .column_id(c)
                    .and_then(|cid| red_view.value(cid))
                    .unwrap_or(0.0)
            })
            .collect();

        let red_snap = red_eng.basis(snapshot::Weights::Keep);
        let red_weights = red_snap.carried_weights().expect("kept DSE weights");
        assert_eq!(
            red_eng.dual().pricing().weights().provenance(),
            weight::Provenance::Exact
        );

        let uncrushed = presolved
            .stack()
            .restore_basis(&orig, &red_snap, Some(&red_primals))
            .unwrap();
        let carried = uncrushed
            .carried_weights()
            .expect("uncrushed carried weights");
        assert_eq!(carried.len(), usize::try_from(orig.rows()).unwrap());

        let uncrushed_drop = presolved
            .stack()
            .restore_basis(
                &orig,
                &red_eng.basis(snapshot::Weights::Drop),
                Some(&red_primals),
            )
            .unwrap();
        assert!(uncrushed_drop.carried_weights().is_none());

        // Count surviving bijective basic positions and verify exact weight placement.
        let mut red_col_weights = vec![None; usize::try_from(red_model.columns()).unwrap()];
        let mut red_row_weights = vec![None; usize::try_from(red_model.rows()).unwrap()];
        let mut r_idx = 0_usize;
        for c in 0..red_model.columns() {
            if red_snap.column_status_at(c) == Some(snapshot::Status::Basic) {
                if let Some(slot) = usize::try_from(c)
                    .ok()
                    .and_then(|s| red_col_weights.get_mut(s))
                {
                    *slot = red_weights.get(r_idx).copied();
                }
                r_idx += 1;
            }
        }
        for r in 0..red_model.rows() {
            if red_snap.row_status_at(r) == Some(snapshot::Status::Basic) {
                if let Some(slot) = usize::try_from(r)
                    .ok()
                    .and_then(|s| red_row_weights.get_mut(s))
                {
                    *slot = red_weights.get(r_idx).copied();
                }
                r_idx += 1;
            }
        }

        let mut basic_pos = 0_usize;
        let mut mapped_count = 0_u32;
        let mut stale_count = 0_u32;
        for c in 0..orig.columns() {
            if uncrushed.column_status_at(c) == Some(snapshot::Status::Basic) {
                let mapped = presolved
                    .stack()
                    .col_map()
                    .get(usize::try_from(c).unwrap())
                    .and_then(|m| *m)
                    .and_then(|rc| usize::try_from(rc.get()).ok())
                    .and_then(|rs| red_col_weights.get(rs).copied().flatten());
                let got = *carried.get(basic_pos).unwrap();
                if let Some(w) = mapped {
                    mapped_count += 1;
                    assert_eq!(
                        got,
                        w.clamp(policy::DSE_WEIGHT_FLOOR, policy::WEIGHT_CEILING)
                    );
                } else {
                    stale_count += 1;
                    assert_eq!(got, 1.0);
                }
                basic_pos += 1;
            }
        }
        for r in 0..orig.rows() {
            if uncrushed.row_status_at(r) == Some(snapshot::Status::Basic) {
                let mapped = presolved
                    .stack()
                    .row_map()
                    .get(usize::try_from(r).unwrap())
                    .and_then(|m| *m)
                    .and_then(|rr| usize::try_from(rr.get()).ok())
                    .and_then(|rs| red_row_weights.get(rs).copied().flatten());
                let got = *carried.get(basic_pos).unwrap();
                if let Some(w) = mapped {
                    mapped_count += 1;
                    assert_eq!(
                        got,
                        w.clamp(policy::DSE_WEIGHT_FLOOR, policy::WEIGHT_CEILING)
                    );
                } else {
                    stale_count += 1;
                    assert_eq!(got, 1.0);
                }
                basic_pos += 1;
            }
        }
        assert!(mapped_count > 0, "k={k}: expected surviving mapped basics");
        assert!(
            stale_count > 0,
            "k={k}: expected unmapped/substituted basics"
        );
        assert!(
            stale_count < orig.rows(),
            "k={k}: expected fewer reweighs than orig.rows()"
        );

        let mut warm_eng =
            session::Session::new(Arc::clone(&orig), policy::SimplexPolicy::default());
        warm_eng.load(&uncrushed).unwrap();
        assert_eq!(
            warm_eng.dual().pricing().weights().provenance(),
            weight::Provenance::Exact
        );
        let mut expected_debt = crate::basis::work::Debt::default();
        expected_debt.owe(
            crate::basis::work::Work::refactor(orig.rows())
                .plus(crate::basis::work::Work::reweigh(stale_count)),
        );
        assert_eq!(warm_eng.dual().debt(), expected_debt, "k={k}");

        // Verify stale positions match an exact from-scratch reweigh on `orig`, and solving reaches
        // the exact optimum.
        let mut ref_eng =
            session::Session::new(Arc::clone(&orig), policy::SimplexPolicy::default());
        ref_eng.load(&uncrushed_drop).unwrap();
        let warm_vals = warm_eng.dual().pricing().weights().values();
        let ref_vals = ref_eng.dual().pricing().weights().values();
        let mut check_pos = 0_usize;
        for c in 0..orig.columns() {
            if uncrushed.column_status_at(c) == Some(snapshot::Status::Basic) {
                let is_mapped = presolved
                    .stack()
                    .col_map()
                    .get(usize::try_from(c).unwrap())
                    .and_then(|m| *m)
                    .and_then(|rc| usize::try_from(rc.get()).ok())
                    .and_then(|rs| red_col_weights.get(rs).copied().flatten())
                    .is_some();
                if !is_mapped {
                    let ours = *warm_vals.get(check_pos).unwrap();
                    let exact = *ref_vals.get(check_pos).unwrap();
                    assert!((ours - exact).abs() <= 1e-9 * exact.abs().max(1.0));
                }
                check_pos += 1;
            }
        }
        for r in 0..orig.rows() {
            if uncrushed.row_status_at(r) == Some(snapshot::Status::Basic) {
                let is_mapped = presolved
                    .stack()
                    .row_map()
                    .get(usize::try_from(r).unwrap())
                    .and_then(|m| *m)
                    .and_then(|rr| usize::try_from(rr.get()).ok())
                    .and_then(|rs| red_row_weights.get(rs).copied().flatten())
                    .is_some();
                if !is_mapped {
                    let ours = *warm_vals.get(check_pos).unwrap();
                    let exact = *ref_vals.get(check_pos).unwrap();
                    assert!((ours - exact).abs() <= 1e-9 * exact.abs().max(1.0));
                }
                check_pos += 1;
            }
        }

        let solve::Outcome::Optimal(warm_view) = warm_eng.solve(req).unwrap() else {
            panic!("expected warm optimal for k={k}");
        };
        let mut direct_eng =
            session::Session::new(Arc::clone(&orig), policy::SimplexPolicy::default());
        let solve::Outcome::Optimal(direct_view) = direct_eng.solve(req).unwrap() else {
            panic!("expected direct optimal for k={k}");
        };
        assert_eq!(
            warm_view.safe().unwrap().unwrap().value(),
            direct_view.safe().unwrap().unwrap().value()
        );
    }
}

#[test]
fn a_cost_missing_from_a_later_objective_is_an_invariant_error() {
    let mut b = builder::Builder::new();
    let x = b.column(fixture::bounds(0, 10)).unwrap();
    let y = b.column(fixture::bounds(0, 10)).unwrap();
    b.row(fixture::terms([(x, 1)]), row::Range::AtMost(5))
        .unwrap();
    let (b, _) = b
        .objectives([fixture::terms([(x, 1)]), fixture::terms([(y, -3)])])
        .unwrap();
    let model = b.build();
    let y = 1;

    let mut working = presolve::working::Working::from_model(&model);
    assert_eq!(working.first_nonzero_cost(y), Ok(-3));
    assert!(working.first_nonzero_cost(y + 1).is_err());

    working.extra_costs.first_mut().unwrap().truncate(y);
    let fault = working.first_nonzero_cost(y).unwrap_err();
    assert_eq!(fault.at(), "working::first_nonzero_cost");
    assert_eq!(working.eliminate_empty_cols(), Err(fault));

    let mut clock = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let ran = working.run(presolve::PresolveConfig::default(), None, &mut clock);
    assert_eq!(ran.err(), Some(fault));
}

#[test]
fn col_cost_reports_out_of_bounds_instead_of_zero() {
    let mut b = builder::Builder::new();
    let x = b.column(fixture::bounds(0, 10)).unwrap();
    let y = b.column(fixture::bounds(0, 10)).unwrap();
    b.row(fixture::terms([(x, 1)]), row::Range::AtMost(5))
        .unwrap();
    let (b, _) = b
        .objectives([fixture::terms([(x, 2)]), fixture::terms([(y, -3)])])
        .unwrap();
    let model = b.build();

    let mut working = presolve::working::Working::from_model(&model);
    assert_eq!(working.col_cost(0, 0), Ok(2));
    assert_eq!(working.col_cost(1, 1), Ok(-3));
    assert_eq!(
        working.col_cost(0, 2).unwrap_err().at(),
        "working::col_cost"
    );
    assert_eq!(
        working.col_cost(2, 0).unwrap_err().at(),
        "working::col_cost"
    );

    working.extra_costs.first_mut().unwrap().truncate(1);
    let fault = working.col_cost(1, 1).unwrap_err();
    assert_eq!(fault.at(), "working::col_cost");
    assert_eq!(working.reduce_objective_gcd(), Err(fault));
    assert_eq!(working.try_fix_var(1, 0, None).err(), Some(fault));
    assert_eq!(
        working.into_presolved(&model).transpose().err(),
        Some(fault)
    );
}

#[test]
fn substitutions_report_a_missing_objective_offset_instead_of_zero() {
    let mut b = builder::Builder::new();
    let free = b
        .steered(fixture::bounds(-100, 100), column::Steering::BOTH)
        .unwrap();
    let x = b.column(fixture::bounds(0, 5)).unwrap();
    // free + x == 6
    b.row(fixture::terms([(free, 1), (x, 1)]), row::Range::Equal(6))
        .unwrap();
    let (b, _) = b
        .objectives([
            fixture::terms([(free, 2), (x, 3)]),
            fixture::terms([(free, 1), (x, -1)]),
        ])
        .unwrap();
    let model = b.build();
    let config = presolve::PresolveConfig::default();
    let mut clock = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());

    let mut intact = presolve::working::Working::from_model(&model);
    assert!(intact.eliminate_free_col_singletons().is_ok());
    assert_eq!(intact.stats.columns.free_col_singletons, 1);
    assert_eq!(intact.obj_offset_at(0), Ok(12));
    assert_eq!(intact.obj_offset_at(1), Ok(6));

    let broken = || {
        let mut working = presolve::working::Working::from_model(&model);
        working.extra_offsets.clear();
        working
    };
    let fault = broken().obj_offset_at(1).unwrap_err();
    assert_eq!(fault.at(), "working::obj_offset_at");
    assert_eq!(broken().eliminate_free_col_singletons(), Err(fault));
    assert_eq!(
        broken()
            .aggregate_equalities(config, None, &mut clock)
            .err(),
        Some(fault)
    );
    assert_eq!(broken().run(config, None, &mut clock).err(), Some(fault));
}
