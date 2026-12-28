use milp_core::domain::{Endpoint, Interval, ObjSense};

use super::{ColumnKind, Partition, State, Status, classify_col, logical_col, structural_col};
use crate::error::Error;
use crate::model::Model;
use crate::policy::ScalingMode;
use crate::scale::Scaling;
use crate::slot::{Position, Row, Var};

fn sample_model(sense: ObjSense) -> Model {
    let mut builder = Model::builder().with_sense(sense);
    builder.set_obj_offset(5).expect("offset");
    let x0 = builder
        .add_var(
            Interval::new(Endpoint::Finite(1), Endpoint::Finite(4)).expect("interval"),
            3,
        )
        .expect("x0");
    let x1 = builder
        .add_var(
            Interval::new(Endpoint::Unbounded, Endpoint::Finite(2)).expect("interval"),
            -2,
        )
        .expect("x1");
    let x2 = builder.add_var(Interval::point(7), 1).expect("x2");
    let _r0 = builder
        .add_row_with_entries(
            Interval::new(Endpoint::Finite(0), Endpoint::Finite(10)).expect("row"),
            &[(x0, 2), (x1, -1)],
        )
        .expect("r0");
    let _r1 = builder
        .add_row_with_entries(
            Interval::new(Endpoint::Unbounded, Endpoint::Finite(15)).expect("row"),
            &[(x0, 1), (x2, 2)],
        )
        .expect("r1");
    builder.build().expect("model")
}

#[test]
fn partition_logical_and_pivot_bijection() {
    let model = sample_model(ObjSense::Minimize);
    let mut partition = Partition::new_logical(model.bounds(), model.row_count()).expect("part");
    partition.verify().expect("valid initial bijection");

    assert_eq!(
        partition.status(structural_col(Var::new(0))),
        Some(Status::AtLower)
    );
    assert_eq!(
        partition.status(structural_col(Var::new(1))),
        Some(Status::AtUpper)
    );
    assert_eq!(
        partition.status(structural_col(Var::new(2))),
        Some(Status::Fixed)
    );

    let l0 = logical_col(model.var_count(), Row::new(0)).expect("l0");
    assert_eq!(partition.position_of(l0), Some(Position::new(0)));

    let leaving = partition
        .pivot(
            Position::new(0),
            structural_col(Var::new(0)),
            Status::AtLower,
        )
        .expect("pivot");
    assert_eq!(leaving, l0);
    assert_eq!(
        partition.position_of(structural_col(Var::new(0))),
        Some(Position::new(0))
    );
    assert_eq!(partition.status(l0), Some(Status::AtLower));
    partition.verify().expect("valid after pivot");

    assert_eq!(
        partition.pivot(
            Position::new(0),
            structural_col(Var::new(0)),
            Status::AtLower
        ),
        Err(Error::NumericalFailure {
            stage: "partition_pivot"
        })
    );
    assert_eq!(
        partition.pivot(
            Position::new(0),
            l0,
            Status::Basic {
                position: Position::new(1)
            }
        ),
        Err(Error::NumericalFailure {
            stage: "partition_pivot"
        })
    );
}

#[test]
fn classify_col_maps_spaces_cleanly() {
    let s = structural_col(Var::new(2));
    assert_eq!(
        classify_col(3, 2, s),
        Ok(ColumnKind::Structural(Var::new(2)))
    );
    let l = logical_col(3, Row::new(1)).expect("l");
    assert_eq!(classify_col(3, 2, l), Ok(ColumnKind::Logical(Row::new(1))));
    assert_eq!(
        classify_col(3, 2, logical_col(3, Row::new(2)).expect("oob")),
        Err(Error::DimensionMismatch)
    );
}

#[test]
fn state_initializes_primal_activities_and_costs() {
    let model = sample_model(ObjSense::Maximize);
    let scaling = Scaling::compute(&model, ScalingMode::Off);
    let state = State::from_model(&model, &scaling).expect("state");
    state.verify_dimensions().expect("dims");

    // Maximize signs flip exact costs: (3, -2, 1) -> (-3, 2, -1).
    assert_eq!(state.exact_costs().as_slice(), &[-3, 2, -1]);
    // x0=1 (lower), x1=2 (upper), x2=7 (fixed).
    let l0 = logical_col(3, Row::new(0)).expect("l0");
    let l1 = logical_col(3, Row::new(1)).expect("l1");
    assert!((state.primal().get(l0).copied().unwrap_or(0.0) - 0.0).abs() < 1e-12);
    assert!((state.primal().get(l1).copied().unwrap_or(0.0) - 15.0).abs() < 1e-12);
}

#[test]
fn state_rejects_mismatched_scaling() {
    let model = sample_model(ObjSense::Minimize);
    let bad_scaling = Scaling::identity(model.row_count() + 1, model.var_count());
    assert_eq!(
        State::from_model(&model, &bad_scaling).err(),
        Some(Error::DimensionMismatch)
    );
}
