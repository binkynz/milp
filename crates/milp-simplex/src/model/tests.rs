use milp_core::domain::{Endpoint, Interval, ObjSense};

use super::Model;
use crate::error::Error;
use crate::slot::{Row, Var};

fn range_bound(lo: i64, hi: i64) -> Interval<i64> {
    Interval::new(Endpoint::Finite(lo), Endpoint::Finite(hi)).expect("valid interval")
}

#[test]
fn builds_validated_lp_model() {
    let mut builder = Model::builder().with_sense(ObjSense::Maximize);
    builder.set_obj_offset(7).expect("offset");
    let x0 = builder
        .add_var(
            Interval::new(Endpoint::Finite(0), Endpoint::Unbounded).expect("ok"),
            3,
        )
        .expect("x0");
    let x1 = builder.add_var(range_bound(-2, 10), -5).expect("x1");
    let r0 = builder
        .add_row_with_entries(range_bound(0, 8), &[(x1, 2), (x0, 1), (x0, 0)])
        .expect("r0");
    let r1 = builder.add_row(Interval::point(4)).expect("r1");
    builder.add_entry(r1, x0, 1).expect("entry");
    builder.add_entry(r1, x1, 0).expect("zero skipped");

    let model = builder.build().expect("valid model");
    assert_eq!(model.sense(), ObjSense::Maximize);
    assert_eq!(model.obj_offset(), 7);
    assert_eq!(model.var_count(), 2);
    assert_eq!(model.row_count(), 2);
    assert_eq!(model.nnz(), 3);
    assert_eq!(model.obj_coeff(x0), Some(3));
    assert_eq!(model.obj_coeff(x1), Some(-5));
    assert_eq!(model.row(r0), Some((&[x0, x1][..], &[1, 2][..])));
    assert_eq!(model.col(x0), Some((&[r0, r1][..], &[1, 1][..])));
}

#[test]
fn rejects_empty_duplicate_oob_and_i64_min() {
    assert_eq!(Model::builder().build().unwrap_err(), Error::EmptyModel);

    let mut builder = Model::builder();
    assert_eq!(
        builder.set_obj_offset(i64::MIN),
        Err(Error::InvalidCoefficient)
    );
    assert_eq!(
        builder.add_var(range_bound(i64::MIN, 0), 1),
        Err(Error::InvalidBound)
    );
    assert_eq!(
        builder.add_var(range_bound(0, 1), i64::MIN),
        Err(Error::InvalidCoefficient)
    );
    assert_eq!(builder.var_count(), 0);

    let x0 = builder.add_var(range_bound(0, 5), 1).expect("x0");
    let r0 = builder.add_row(range_bound(0, 5)).expect("r0");
    assert_eq!(
        builder.add_row_with_entries(range_bound(0, 1), &[(x0, 1), (x0, 2)]),
        Err(Error::DuplicateEntry)
    );
    assert_eq!(builder.row_count(), 1);
    assert_eq!(
        builder.add_col_with_entries(range_bound(0, 1), 0, &[(Row::new(9), 1)]),
        Err(Error::DimensionMismatch)
    );
    assert_eq!(builder.var_count(), 1);
    assert_eq!(
        builder.add_entry(r0, Var::new(3), 1),
        Err(Error::DimensionMismatch)
    );

    builder.add_entry(r0, x0, 1).expect("first");
    builder.add_entry(r0, x0, 2).expect("duplicate deferred");
    assert_eq!(builder.build().unwrap_err(), Error::DuplicateEntry);
}
