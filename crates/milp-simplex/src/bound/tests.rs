use milp_core::domain::{BoundSide, Endpoint, Interval, ObjSense};
use milp_exact::wide::Wide;

use super::{
    implied_row_activity, is_row_infeasible, is_row_redundant, restore, tighten_row, tighten_var,
};
use crate::error::Error;
use crate::model::Model;
use crate::policy::ScalingMode;
use crate::scale::Scaling;
use crate::slot::{Row, Var};
use crate::state::State;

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
fn tighten_and_restore_bounds() {
    let model = build_model();
    let scaling = Scaling::compute(&model, ScalingMode::Off);
    let mut state = State::from_model(&model, &scaling).expect("state");

    // Non-tightening returns None.
    assert_eq!(
        tighten_var(
            &mut state,
            Var::new(0),
            BoundSide::Lower,
            Endpoint::Finite(0)
        )
        .expect("noop"),
        None
    );

    // Reject i64::MIN and empty intersection.
    assert_eq!(
        tighten_var(
            &mut state,
            Var::new(0),
            BoundSide::Lower,
            Endpoint::Finite(i64::MIN)
        ),
        Err(Error::InvalidBound)
    );
    assert_eq!(
        tighten_var(
            &mut state,
            Var::new(0),
            BoundSide::Lower,
            Endpoint::Finite(5)
        ),
        Err(Error::InvalidBound)
    );

    let ch = tighten_var(
        &mut state,
        Var::new(0),
        BoundSide::Lower,
        Endpoint::Finite(2),
    )
    .expect("tighten")
    .expect("some");
    assert_eq!(
        state
            .bounds()
            .get(Var::new(0))
            .and_then(|iv| iv.lower().as_finite().copied()),
        Some(2)
    );
    restore(&mut state, &ch).expect("restore");
    assert_eq!(
        state
            .bounds()
            .get(Var::new(0))
            .and_then(|iv| iv.lower().as_finite().copied()),
        Some(1)
    );

    let rch = tighten_row(
        &mut state,
        Row::new(0),
        BoundSide::Upper,
        Endpoint::Finite(10),
    )
    .expect("tighten row")
    .expect("some");
    restore(&mut state, &rch).expect("restore row");
    assert_eq!(
        state
            .row_bounds()
            .get(Row::new(0))
            .and_then(|iv| iv.upper().as_finite().copied()),
        Some(20)
    );
}

#[test]
fn exact_implied_activity_detects_redundancy_and_infeasibility() {
    let model = build_model();
    // r0: 2*[1,4] - 3*[-2,3] = [2,8] + [-9,6] = [-7, 14] inside [-10, 20].
    let act0 = implied_row_activity(&model, model.bounds(), Row::new(0)).expect("act0");
    assert_eq!(act0.lower(), &Endpoint::Finite(Wide::from_i64(-7)));
    assert_eq!(act0.upper(), &Endpoint::Finite(Wide::from_i64(14)));
    assert!(
        is_row_redundant(&model, model.bounds(), model.row_bounds(), Row::new(0)).expect("red")
    );
    assert!(
        !is_row_infeasible(&model, model.bounds(), model.row_bounds(), Row::new(0)).expect("inf")
    );

    // r1: [1,4] + [-2,3] = [-1, 7] disjoint from [100, +inf).
    assert!(
        is_row_infeasible(&model, model.bounds(), model.row_bounds(), Row::new(1)).expect("inf")
    );
    assert!(
        !is_row_redundant(&model, model.bounds(), model.row_bounds(), Row::new(1)).expect("red")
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
    let act = implied_row_activity(&model, model.bounds(), Row::new(0)).expect("act");
    let expected = Wide::from_i64(big)
        .checked_mul(&Wide::from_i64(big))
        .expect("mul");
    assert_eq!(act.lower(), &Endpoint::Finite(expected));
    assert_eq!(act.upper(), &Endpoint::Finite(expected));
}
