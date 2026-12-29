//! Unit and property tests for `lp` (model, scaling, scaled LP, overlays, cuts, views, outcomes).

use std::num::NonZeroU32;

use milp_core::coord::{LpCol, LpRow};
use milp_core::domain::{BoundSide, Coeff, Endpoint, Interval, ObjSense};
use milp_core::index::IndexVec;
use proptest::prelude::*;

use super::deltas::CutRow;
use super::{
    BoundKind, BoundOverlay, CutRows, LpDeltas, Model, RayHint, ScaledLp, ScaledRange, Scaling,
    SharedLpCore, WorkingView,
};
use crate::error::Error;
use crate::lp::Col;
use crate::policy::{MAX_SCALING_EXP, Policy, ScaleExp, ScalingMode};

fn c(value: i64) -> Coeff {
    match Coeff::new(value) {
        Ok(coeff) => coeff,
        Err(err) => panic!("test coeff {value}: {err}"),
    }
}

fn nz(value: u32) -> NonZeroU32 {
    match NonZeroU32::new(value) {
        Some(v) => v,
        None => panic!("expected nonzero u32, got 0"),
    }
}

fn sample_model() -> Model {
    let mut b = Model::builder().with_sense(ObjSense::Minimize);
    let Ok(x0) = b.add_var(
        Interval::new(Endpoint::Finite(0), Endpoint::Finite(10)).unwrap_or(Interval::unbounded()),
        3,
    ) else {
        panic!("add_var x0");
    };
    let Ok(x1) = b.add_var(
        Interval::new(Endpoint::Finite(0), Endpoint::Unbounded).unwrap_or(Interval::unbounded()),
        -5,
    ) else {
        panic!("add_var x1");
    };
    let Ok(_) = b.add_row_with_entries(
        Interval::new(Endpoint::Finite(1), Endpoint::Finite(20)).unwrap_or(Interval::unbounded()),
        &[(x0, 2), (x1, 1024)],
    ) else {
        panic!("add_row 0");
    };
    let Ok(_) = b.add_row_with_entries(
        Interval::new(Endpoint::Unbounded, Endpoint::Finite(4096)).unwrap_or(Interval::unbounded()),
        &[(x0, 512), (x1, -1)],
    ) else {
        panic!("add_row 1");
    };
    let Ok(model) = b.build() else {
        panic!("build model");
    };
    model
}

#[test]
fn model_builder_validation_and_views() {
    let model = sample_model();
    assert_eq!(model.var_count(), 2);
    assert_eq!(model.row_count(), 2);
    assert_eq!(model.col_count(), 4);
    assert_eq!(model.nnz(), 4);
    assert_eq!(model.obj_coeff(LpCol::new(0)), Some(c(3)));
    assert_eq!(model.obj_coeff(LpCol::new(1)), Some(c(-5)));
    assert_eq!(
        model.row(LpRow::new(0)),
        Some((&[LpCol::new(0), LpCol::new(1)][..], &[c(2), c(1024)][..]))
    );
    assert_eq!(
        model.col(LpCol::new(0)),
        Some((&[LpRow::new(0), LpRow::new(1)][..], &[c(2), c(512)][..]))
    );

    // Reject i64::MIN in offset, obj, bound, and coeff.
    let mut b = Model::builder();
    assert!(matches!(
        b.set_obj_offset(i64::MIN),
        Err(Error::InvalidModel(_))
    ));
    assert!(matches!(
        b.add_var(Interval::unbounded(), i64::MIN),
        Err(Error::InvalidModel(_))
    ));
    assert!(matches!(
        b.add_var(Interval::point(i64::MIN), 0),
        Err(Error::InvalidBound(_))
    ));
    let Ok(x) = b.add_var(Interval::unbounded(), 1) else {
        panic!("add_var");
    };
    let Ok(r) = b.add_row(Interval::unbounded()) else {
        panic!("add_row");
    };
    assert!(matches!(
        b.add_entry(r, x, i64::MIN),
        Err(Error::InvalidModel(_))
    ));
    assert!(matches!(
        b.add_entry(r, LpCol::new(9), 1),
        Err(Error::DimensionMismatch)
    ));
    // Duplicate (including zero-coeff duplicate) must be rejected identically to add_row_with_entries.
    assert_eq!(b.add_entry(r, x, 0), Ok(()));
    assert_eq!(b.add_entry(r, x, 3), Ok(()));
    assert!(matches!(b.build(), Err(Error::InvalidModel(_))));

    // Reject duplicate column in atomic row insertion.
    let mut b2 = Model::builder();
    let Ok(c) = b2.add_var(Interval::unbounded(), 0) else {
        panic!("add_var");
    };
    assert!(matches!(
        b2.add_row_with_entries(Interval::unbounded(), &[(c, 1), (c, 2)]),
        Err(Error::InvalidModel(_))
    ));
    assert_eq!(b2.row_count(), 0);
}

#[test]
fn scaling_identity_equilibrate_and_scaled_lp_updates() {
    let model = sample_model();
    let view = WorkingView::from_model(&model);
    let Ok(id) = Scaling::compute(view, ScalingMode::Off, ScaleExp::MAX, nz(8)) else {
        panic!("identity scaling");
    };
    assert_eq!(id.row_exp(LpRow::new(0)), Some(0));
    assert_eq!(id.col_exp(LpCol::new(1)), Some(0));
    assert_eq!(id.cost_exp(), 0);

    let Ok(eq_a) = Scaling::compute(view, ScalingMode::Equilibrate, ScaleExp::MAX, nz(10)) else {
        panic!("equilibrate scaling A");
    };
    let Ok(eq_b) = Scaling::compute(view, ScalingMode::Equilibrate, ScaleExp::MAX, nz(10)) else {
        panic!("equilibrate scaling B");
    };
    assert_eq!(eq_a, eq_b);
    assert!(eq_a.limit() <= MAX_SCALING_EXP);
    for r in model.all_row_bounds().keys() {
        let re = eq_a.row_exp(r).unwrap_or(100);
        assert!((-MAX_SCALING_EXP..=MAX_SCALING_EXP).contains(&re));
    }
    for c in model.all_var_bounds().keys() {
        let ce = eq_a.col_exp(c).unwrap_or(100);
        assert!((-MAX_SCALING_EXP..=MAX_SCALING_EXP).contains(&ce));
    }

    let Ok(mut scaled) = ScaledLp::materialize(view, &eq_a) else {
        panic!("materialize scaled lp");
    };
    // Verify primal/dual round-trip exactness for dyadic scaling.
    let x = 7.25_f64;
    let sx = eq_a.scale_primal(LpCol::new(1), x).unwrap_or(0.0);
    let ux = eq_a.unscale_primal(LpCol::new(1), sx).unwrap_or(0.0);
    assert!(ux.total_cmp(&x).is_eq());
    let y = -3.5_f64;
    let sy = eq_a.scale_dual(LpRow::new(0), y).unwrap_or(0.0);
    let uy = eq_a.unscale_dual(LpRow::new(0), sy).unwrap_or(0.0);
    assert!(uy.total_cmp(&y).is_eq());

    // Verify materialized entries match scale_entry.
    let (cols, vals) = scaled.row(LpRow::new(0)).unwrap_or((&[], &[]));
    for (&col, &val) in cols.iter().zip(vals) {
        let (_, Some(expected)) = (
            col.get(),
            eq_a.scale_entry(LpRow::new(0), col, c(if col.get() == 0 { 2 } else { 1024 })),
        ) else {
            panic!("scale_entry failed");
        };
        assert!(val.total_cmp(&expected).is_eq());
    }
    assert!(
        scaled
            .min_cost(Col::new(2))
            .unwrap_or(1.0)
            .total_cmp(&0.0)
            .is_eq()
    );

    // Refresh shares the exact same Arc<Matrix> allocation.
    let Ok(refreshed) = scaled.refresh_bounds_and_costs(view, &eq_a) else {
        panic!("refresh_bounds_and_costs");
    };
    assert!(scaled.shares_matrix_with(&refreshed));

    // O(1) bound and cost updates.
    assert_eq!(
        scaled.update_col_bound(LpCol::new(0), Interval::point(c(2)), &eq_a),
        Ok(())
    );
    assert!(
        scaled
            .col_bounds(Col::structural(LpCol::new(0)))
            .is_some_and(ScaledRange::is_fixed)
    );
    assert_eq!(
        scaled.update_row_bound(LpRow::new(1), Interval::unbounded(), &eq_a),
        Ok(())
    );
    assert!(
        scaled
            .col_bounds(Col::logical(2, LpRow::new(1)).unwrap_or(Col::new(0)))
            .is_some_and(ScaledRange::is_free)
    );
    assert_eq!(scaled.update_cost(LpCol::new(0), c(16), &eq_a), Ok(()));
    let expected_cost = eq_a.scale_cost(LpCol::new(0), c(16)).unwrap_or(0.0);
    assert!(
        scaled
            .min_cost(Col::structural(LpCol::new(0)))
            .unwrap_or(0.0)
            .total_cmp(&expected_cost)
            .is_eq()
    );
}

#[test]
fn bound_overlay_nested_trail_and_epoch_expiration() {
    let model = sample_model();
    let Ok(mut ov) = BoundOverlay::from_model(&model) else {
        panic!("overlay");
    };
    let c0 = Col::structural(LpCol::new(0));
    let Ok(r0) = Col::logical(model.var_count(), LpRow::new(0)) else {
        panic!("logical col");
    };
    let col0_base = model
        .var_bounds(LpCol::new(0))
        .unwrap_or(Interval::unbounded());
    let row0_base = model
        .row_bounds(LpRow::new(0))
        .unwrap_or(Interval::unbounded());

    let m0 = ov.mark();
    assert_eq!(
        ov.tighten(c0, BoundSide::Lower, Endpoint::Finite(2), col0_base),
        Ok(true)
    );
    assert_eq!(
        ov.tighten(c0, BoundSide::Lower, Endpoint::Finite(1), col0_base),
        Ok(false)
    );
    let m1 = ov.mark();
    assert_eq!(
        ov.tighten(c0, BoundSide::Lower, Endpoint::Finite(4), col0_base),
        Ok(true)
    );
    assert_eq!(
        ov.tighten(r0, BoundSide::Upper, Endpoint::Finite(15), row0_base),
        Ok(true)
    );
    assert!(matches!(
        ov.tighten(c0, BoundSide::Upper, Endpoint::Finite(1), col0_base),
        Err(Error::InvalidBound(_))
    ));
    assert_eq!(ov.override_count(), 2);

    ov.undo(m1);
    assert_eq!(ov.override_count(), 1);
    assert_eq!(ov.effective(r0, row0_base), row0_base);
    assert_eq!(ov.effective(c0, col0_base).lower(), &Endpoint::Finite(c(2)));

    // Clear advances epoch so prior marks are ignored without clamping new entries.
    ov.clear();
    assert!(ov.is_empty());
    assert_eq!(
        ov.tighten(c0, BoundSide::Lower, Endpoint::Finite(3), col0_base),
        Ok(true)
    );
    ov.undo(m0);
    assert_eq!(ov.override_count(), 1);
    assert_eq!(ov.effective(c0, col0_base).lower(), &Endpoint::Finite(c(3)));

    // Fallible try_new rejects overflow.
    assert!(BoundOverlay::try_new(usize::MAX).is_err());
}

#[test]
fn scaled_range_kind_and_ray_hint() {
    // ScaledRange rejects [+inf, +inf], [-inf, -inf], NaN, and inverted ranges.
    assert_eq!(ScaledRange::new(0.0, -0.0), ScaledRange::new(0.0, 0.0));
    assert!(ScaledRange::new(-0.0, 0.0).is_ok_and(ScaledRange::is_fixed));
    assert!(ScaledRange::new(f64::INFINITY, f64::INFINITY).is_err());
    assert!(ScaledRange::new(f64::NEG_INFINITY, f64::NEG_INFINITY).is_err());
    assert!(matches!(
        ScaledRange::new(1.0, 1.0).map(ScaledRange::kind),
        Ok(BoundKind::Fixed(_))
    ));
    assert!(matches!(
        ScaledRange::new(1.0, 2.0).map(ScaledRange::kind),
        Ok(BoundKind::Boxed { .. })
    ));
    assert!(matches!(
        ScaledRange::new(1.0, f64::INFINITY).map(ScaledRange::kind),
        Ok(BoundKind::Lower(_))
    ));
    assert!(matches!(
        ScaledRange::new(f64::NEG_INFINITY, 2.0).map(ScaledRange::kind),
        Ok(BoundKind::Upper(_))
    ));
    assert!(matches!(
        ScaledRange::new(f64::NEG_INFINITY, f64::INFINITY).map(ScaledRange::kind),
        Ok(BoundKind::Free)
    ));

    // RayHint canonicalization.
    assert!(RayHint::<LpCol>::try_new(vec![]).is_none());
    assert!(RayHint::try_new(vec![(LpCol::new(0), 0.0)]).is_none());
    assert!(RayHint::try_new(vec![(LpCol::new(0), f64::NAN)]).is_none());
    assert!(RayHint::try_new(vec![(LpCol::new(0), 1.0), (LpCol::new(0), 2.0)]).is_none());
    let Some(hint) = RayHint::try_new(vec![
        (LpCol::new(2), 3.0),
        (LpCol::new(0), 0.0),
        (LpCol::new(1), -4.0),
    ]) else {
        panic!("valid RayHint");
    };
    assert_eq!(hint.len(), 2);
    assert_eq!(hint.first().map(|e| e.0), Some(LpCol::new(1)));
    assert_eq!(hint.get(1).map(|e| e.0), Some(LpCol::new(2)));
}

#[test]
fn cut_rows_atomic_batches_and_compact() {
    let model = sample_model();
    let c0 = Col::structural(LpCol::new(0));
    let Ok(r0) = Col::logical(model.var_count(), LpRow::new(0)) else {
        panic!("logical col");
    };

    // CutRows add / atomic batch rejection / duplicate rejection / deactivate_batch / compact.
    let mut cuts = CutRows::new(model.var_count());
    assert!(matches!(
        cuts.add_row(
            Interval::unbounded(),
            &[(LpCol::new(0), 0), (LpCol::new(0), 2)],
        ),
        Err(Error::InvalidModel(_))
    ));
    // Atomic add_batch leaves cuts empty if second element fails.
    assert!(matches!(
        cuts.add_batch(&[
            CutRow {
                bounds: Interval::point(1),
                entries: &[(LpCol::new(0), 1)],
            },
            CutRow {
                bounds: Interval::point(2),
                entries: &[(LpCol::new(0), 1), (LpCol::new(0), 2)],
            },
        ]),
        Err(Error::InvalidModel(_))
    ));
    assert_eq!(cuts.total_count(), 0);
    assert_eq!(cuts.active_count(), 0);

    let Ok(ids) = cuts.add_batch(&[
        CutRow {
            bounds: Interval::unbounded(),
            entries: &[(LpCol::new(1), 5), (LpCol::new(0), 2)],
        },
        CutRow {
            bounds: Interval::point(3),
            entries: &[(LpCol::new(1), -1), (LpCol::new(0), 0)],
        },
        CutRow {
            bounds: Interval::point(4),
            entries: &[(LpCol::new(0), 7)],
        },
    ]) else {
        panic!("valid add_batch");
    };
    let &[id0, id1, id2] = ids.as_slice() else {
        panic!("expected three cut IDs");
    };
    assert_eq!(
        cuts.row(id1).map(super::deltas::StoredCut::entries),
        Some(&[(LpCol::new(1), c(-1))][..])
    );
    assert_eq!(cuts.active_count(), 3);
    assert_eq!(
        cuts.row(id0).map(super::deltas::StoredCut::entries),
        Some(&[(LpCol::new(0), c(2)), (LpCol::new(1), c(5))][..])
    );

    // Atomic deactivate_batch leaves rows active if any ID is unknown.
    let unknown = milp_core::coord::CutId::new(999);
    assert!(matches!(
        cuts.deactivate_batch(&[id1, unknown]),
        Err(Error::UnknownCut(_))
    ));
    assert_eq!(cuts.active_count(), 3);
    assert_eq!(cuts.deactivate_batch(&[id1, id1]), Ok(1));
    assert_eq!(cuts.active_count(), 2);
    assert_eq!(cuts.compact(), 1);
    assert_eq!(cuts.total_count(), 2);
    let Ok(id3) = cuts.add_row(Interval::point(5), &[(LpCol::new(1), 2)]) else {
        panic!("cut id3");
    };
    assert!(id3 > id2);
    assert!(cuts.row(id1).is_none());

    // WorkingView with encapsulated LpDeltas objective override.
    let policy = Policy::new();
    let Ok(core) = SharedLpCore::new(model, &policy) else {
        panic!("shared core");
    };
    let Ok(mut deltas) = LpDeltas::from_model(core.model()) else {
        panic!("deltas");
    };
    let mut ov_obj = IndexVec::new();
    assert!(ov_obj.push(9).is_ok());
    assert!(ov_obj.push(-11).is_ok());
    assert_eq!(deltas.set_obj_override(core.model(), &ov_obj), Ok(()));
    let view = WorkingView::from_parts(core.model(), Some(deltas.bounds()), deltas.obj_override());
    assert_eq!(view.col_obj(c0), Some(c(9)));
    assert_eq!(view.col_obj(r0), Some(Coeff::ZERO));
}

#[cfg(feature = "bigint")]
#[test]
fn model_try_from_problem_roundtrip() {
    use milp_core::coord::{ObjectiveId, OrigRow};
    use milp_core::domain::VarKind;
    use milp_core::problem::{
        Builder as ProbBuilder, Column, Constraint, ConstraintKind, Objective,
    };
    use milp_core::row_origin::RowRef;
    use milp_exact::Rational;

    let mut pb = ProbBuilder::new("tiny");
    let Ok(x) = pb.add_col(Column {
        name: "x".to_owned(),
        kind: VarKind::Continuous,
        bounds: Interval::new(Endpoint::Finite(0), Endpoint::Finite(5))
            .unwrap_or(Interval::unbounded()),
    }) else {
        panic!("add_col x");
    };
    let Ok(y) = pb.add_col(Column {
        name: "y".to_owned(),
        kind: VarKind::Continuous,
        bounds: Interval::new(Endpoint::Finite(0), Endpoint::Unbounded)
            .unwrap_or(Interval::unbounded()),
    }) else {
        panic!("add_col y");
    };
    let Ok(_) = pb.add_row(Constraint {
        name: "c1".to_owned(),
        origin: RowRef::Original(OrigRow::new(0)),
        kind: ConstraintKind::Le(10),
        terms: vec![(x, 2), (y, 3)],
    }) else {
        panic!("add_row");
    };
    let Ok(_) = pb.add_objective(Objective {
        name: "obj".to_owned(),
        sense: ObjSense::Maximize,
        offset: Rational::from(7),
        terms: vec![(x, 4), (y, 1)],
    }) else {
        panic!("add_objective");
    };
    let Ok(problem) = pb.build() else {
        panic!("build problem");
    };
    let Ok(model) = Model::try_from_problem(&problem, ObjectiveId::new(0)) else {
        panic!("try_from_problem");
    };
    assert_eq!(model.sense(), ObjSense::Maximize);
    assert_eq!(model.obj_offset(), c(7));
    assert_eq!(model.min_obj_offset(), c(-7));
    assert_eq!(model.obj_coeff(LpCol::new(0)), Some(c(4)));
    assert_eq!(
        WorkingView::from_model(&model).min_var_obj(LpCol::new(0)),
        Some(c(-4))
    );
    assert_eq!(model.nnz(), 2);
}

#[test]
fn empty_model_and_invalid_obj_override_view() {
    let Ok(empty) = Model::builder().build() else {
        panic!("empty model");
    };
    let view = WorkingView::from_model(&empty);
    assert!(Scaling::equilibrate(view, ScaleExp::new(30).unwrap(), nz(8)).is_ok());
    assert!(ScaledLp::materialize(view, &Scaling::identity(0, 0).unwrap()).is_ok());

    let model = sample_model();
    let Ok(mut deltas) = LpDeltas::from_model(&model) else {
        panic!("deltas");
    };
    let mut bad = IndexVec::new();
    assert!(bad.push(i64::MIN).is_ok());
    assert!(bad.push(0).is_ok());
    assert!(matches!(
        deltas.set_obj_override(&model, &bad),
        Err(Error::InvalidModel(_))
    ));
}

proptest! {
    #[test]
    fn scaling_exponents_stay_capped_and_deterministic(
        a00 in -1_000_000_i64..=1_000_000_i64,
        a01 in -1_000_000_i64..=1_000_000_i64,
        c0 in -100_000_i64..=100_000_i64,
        max_exp in 0_i8..=MAX_SCALING_EXP,
        passes in 1_u32..=12_u32,
    ) {
        let mut b = Model::builder();
        let Ok(x0) = b.add_var(Interval::unbounded(), c0) else {
            prop_assert!(false);
            unreachable!();
        };
        let Ok(x1) = b.add_var(Interval::unbounded(), 1) else {
            prop_assert!(false);
            unreachable!();
        };
        let Ok(_) = b.add_row_with_entries(Interval::point(10), &[(x0, a00), (x1, a01)]) else {
            prop_assert!(false);
            unreachable!();
        };
        let Ok(model) = b.build() else {
            prop_assert!(false);
            unreachable!();
        };
        let view = WorkingView::from_model(&model);
        let Ok(exp) = ScaleExp::new(max_exp) else {
            prop_assert!(false);
            unreachable!();
        };
        let Some(nz_passes) = NonZeroU32::new(passes) else {
            prop_assert!(false);
            unreachable!();
        };
        let Ok(s1) = Scaling::equilibrate(view, exp, nz_passes) else {
            prop_assert!(false);
            unreachable!();
        };
        let Ok(s2) = Scaling::equilibrate(view, exp, nz_passes) else {
            prop_assert!(false);
            unreachable!();
        };
        prop_assert_eq!(&s1, &s2);
        let cap = s1.limit();
        prop_assert!(cap <= MAX_SCALING_EXP);
        prop_assert!(s1.cost_exp().abs() <= cap);
        for r in model.all_row_bounds().keys() {
            let e = s1.row_exp(r).unwrap_or(100);
            prop_assert!(e.abs() <= cap);
        }
        for c in model.all_var_bounds().keys() {
            let e = s1.col_exp(c).unwrap_or(100);
            prop_assert!(e.abs() <= cap);
        }
    }
}

#[test]
fn slot_conversions_and_classification() {
    let c0 = LpCol::new(0);
    let c2 = LpCol::new(2);
    let r1 = LpRow::new(1);
    assert_eq!(Col::structural(c0), Col::new(0));
    assert_eq!(Col::structural(c2), Col::new(2));
    assert_eq!(Col::logical(3, r1), Ok(Col::new(4)));
    assert_eq!(
        Col::new(2).classify(3, 2),
        Some(super::ColumnKind::Structural(c2))
    );
    assert_eq!(
        Col::new(4).classify(3, 2),
        Some(super::ColumnKind::Logical(r1))
    );
    assert_eq!(Col::new(5).classify(3, 2), None);
    assert!(matches!(
        Col::logical(usize::MAX, LpRow::new(1)),
        Err(Error::Capacity(_))
    ));
}
