use milp_core::domain::{BoundSide, Endpoint, Interval, ObjSense};
use milp_core::index::IndexVec;
use milp_exact::wide::Wide;

use super::{BoundOverlay, WorkingView};
use crate::error::Error;
use crate::model::Model;
use crate::slot::{LpCol, LpRow};

fn is_row_redundant(
    model: &Model,
    bounds: &IndexVec<LpCol, Interval<i64>>,
    row_bounds: &IndexVec<LpRow, Interval<i64>>,
    row: LpRow,
) -> Result<bool, Error> {
    let activity = model.implied_row_activity(bounds, row)?;
    let target = row_bounds.get(row).ok_or(Error::DimensionMismatch)?;
    let target_lo = target.lower().map(Wide::from_i64);
    let target_hi = target.upper().map(Wide::from_i64);
    let lo_ok = activity.lower().cmp_lower(&target_lo).is_ge();
    let hi_ok = activity.upper().cmp_upper(&target_hi).is_le();
    Ok(lo_ok && hi_ok)
}

fn is_row_infeasible(
    model: &Model,
    bounds: &IndexVec<LpCol, Interval<i64>>,
    row_bounds: &IndexVec<LpRow, Interval<i64>>,
    row: LpRow,
) -> Result<bool, Error> {
    let activity = model.implied_row_activity(bounds, row)?;
    let target = row_bounds.get(row).ok_or(Error::DimensionMismatch)?;
    let target_lo = target.lower().map(Wide::from_i64);
    let target_hi = target.upper().map(Wide::from_i64);
    let above = activity.lower().cmp_lower(&target_hi).is_gt()
        && activity.lower().is_finite()
        && target_hi.is_finite();
    let below = activity.upper().cmp_upper(&target_lo).is_lt()
        && activity.upper().is_finite()
        && target_lo.is_finite();
    Ok(above || below)
}

fn build_model() -> Model {
    let mut builder = Model::builder().with_sense(ObjSense::Minimize);
    let x0 = builder
        .add_var(
            Interval::new(Endpoint::Finite(1), Endpoint::Finite(4)).expect("iv"),
            1,
        )
        .expect("x0");
    let x1 = builder
        .add_var(
            Interval::new(Endpoint::Finite(-2), Endpoint::Finite(3)).expect("iv"),
            2,
        )
        .expect("x1");
    let _r0 = builder
        .add_row_with_entries(
            Interval::new(Endpoint::Finite(-10), Endpoint::Finite(20)).expect("r0"),
            &[(x0, 2), (x1, -3)],
        )
        .expect("r0");
    let _r1 = builder
        .add_row_with_entries(
            Interval::new(Endpoint::Finite(100), Endpoint::Unbounded).expect("r1"),
            &[(x0, 1), (x1, 1)],
        )
        .expect("r1");
    builder.build().expect("model")
}

#[test]
fn tighten_and_restore_bounds_with_session_and_order_checks() {
    let model = build_model();
    let mut overlay = BoundOverlay::new();
    let mut other_overlay = BoundOverlay::new();

    // Non-tightening returns None.
    assert_eq!(
        overlay
            .tighten_col(&model, LpCol::new(0), BoundSide::Lower, Endpoint::Finite(0))
            .expect("noop"),
        None
    );

    // Reject i64::MIN and empty intersection.
    assert_eq!(
        overlay.tighten_col(
            &model,
            LpCol::new(0),
            BoundSide::Lower,
            Endpoint::Finite(i64::MIN),
        ),
        Err(Error::InvalidBound)
    );
    assert_eq!(
        overlay.tighten_col(&model, LpCol::new(0), BoundSide::Lower, Endpoint::Finite(5)),
        Err(Error::InvalidBound)
    );

    let ch1 = overlay
        .tighten_col(&model, LpCol::new(0), BoundSide::Lower, Endpoint::Finite(2))
        .expect("tighten1")
        .expect("some");
    let ch2 = overlay
        .tighten_col(&model, LpCol::new(0), BoundSide::Lower, Endpoint::Finite(3))
        .expect("tighten2")
        .expect("some");
    assert_eq!(
        WorkingView::from_bounds(&model, &overlay)
            .col_bounds(LpCol::new(0))
            .and_then(|iv| iv.lower().as_finite().copied()),
        Some(3)
    );

    // Foreign session and out-of-order restores fail cleanly.
    assert_eq!(
        other_overlay.restore(&model, &ch2),
        Err(Error::InvalidBound)
    );
    assert_eq!(overlay.restore(&model, &ch1), Err(Error::InvalidBound));

    overlay.restore(&model, &ch2).expect("restore2");
    overlay.restore(&model, &ch1).expect("restore1");
    assert_eq!(
        WorkingView::from_bounds(&model, &overlay)
            .col_bounds(LpCol::new(0))
            .and_then(|iv| iv.lower().as_finite().copied()),
        Some(1)
    );

    let rch = overlay
        .tighten_row(
            &model,
            LpRow::new(0),
            BoundSide::Upper,
            Endpoint::Finite(10),
        )
        .expect("tighten row")
        .expect("some");
    overlay.restore(&model, &rch).expect("restore row");
    assert_eq!(
        WorkingView::from_bounds(&model, &overlay)
            .row_bounds(LpRow::new(0))
            .and_then(|iv| iv.upper().as_finite().copied()),
        Some(20)
    );
}

#[test]
fn stale_bound_change_cannot_replay_after_restore_and_retighten() {
    let model = build_model();
    let mut overlay = BoundOverlay::new();

    let ch1 = overlay
        .tighten_col(&model, LpCol::new(0), BoundSide::Lower, Endpoint::Finite(2))
        .expect("tighten1")
        .expect("some");
    overlay.restore(&model, &ch1).expect("restore1");
    assert_eq!(overlay.restore(&model, &ch1), Err(Error::InvalidBound));

    let ch2 = overlay
        .tighten_col(&model, LpCol::new(0), BoundSide::Lower, Endpoint::Finite(2))
        .expect("tighten2")
        .expect("some");
    assert_eq!(overlay.restore(&model, &ch1), Err(Error::InvalidBound));
    assert_eq!(
        WorkingView::from_bounds(&model, &overlay)
            .col_bounds(LpCol::new(0))
            .and_then(|iv| iv.lower().as_finite().copied()),
        Some(2)
    );
    overlay.restore(&model, &ch2).expect("restore2");
    assert_eq!(
        WorkingView::from_bounds(&model, &overlay)
            .col_bounds(LpCol::new(0))
            .and_then(|iv| iv.lower().as_finite().copied()),
        Some(1)
    );

    let rch1 = overlay
        .tighten_row(
            &model,
            LpRow::new(0),
            BoundSide::Upper,
            Endpoint::Finite(10),
        )
        .expect("tighten row1")
        .expect("some");
    overlay.restore(&model, &rch1).expect("restore row1");
    let rch2 = overlay
        .tighten_row(
            &model,
            LpRow::new(0),
            BoundSide::Upper,
            Endpoint::Finite(10),
        )
        .expect("tighten row2")
        .expect("some");
    assert_eq!(overlay.restore(&model, &rch1), Err(Error::InvalidBound));
    overlay.restore(&model, &rch2).expect("restore row2");
    assert!(overlay.is_empty());
}

#[test]
fn exact_implied_activity_detects_redundancy_and_infeasibility() {
    let model = build_model();
    let act0 = model
        .implied_row_activity(model.bounds(), LpRow::new(0))
        .expect("act0");
    assert_eq!(act0.lower(), &Endpoint::Finite(Wide::from_i64(-7)));
    assert_eq!(act0.upper(), &Endpoint::Finite(Wide::from_i64(14)));
    assert!(
        is_row_redundant(&model, model.bounds(), model.row_bounds(), LpRow::new(0)).expect("r")
    );
    assert!(
        !is_row_infeasible(&model, model.bounds(), model.row_bounds(), LpRow::new(0)).expect("i")
    );
    assert!(
        is_row_infeasible(&model, model.bounds(), model.row_bounds(), LpRow::new(1)).expect("i")
    );
    assert!(
        !is_row_redundant(&model, model.bounds(), model.row_bounds(), LpRow::new(1)).expect("r")
    );
}

#[test]
fn implied_activity_handles_large_i64_without_overflow() {
    let big = i64::MAX / 2;
    let mut builder = Model::builder();
    let x0 = builder.add_var(Interval::point(big), 0).expect("x0");
    let _r0 = builder
        .add_row_with_entries(Interval::unbounded(), &[(x0, big)])
        .expect("r0");
    let model = builder.build().expect("model");
    let act = model
        .implied_row_activity(model.bounds(), LpRow::new(0))
        .expect("act");
    let expected = Wide::from_i64(big)
        .checked_mul(&Wide::from_i64(big))
        .expect("mul");
    assert_eq!(act.lower(), &Endpoint::Finite(expected));
    assert_eq!(act.upper(), &Endpoint::Finite(expected));
}
