#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use num_bigint::BigInt;

use milp_core::domain;
use milp_exact::number;
use milp_simplex::session::snapshot as simplex_snapshot;

use super::{
    ActiveCol, DualCheck, EvalContext, NeedDuals, RowInfo, SideFreedom, make_row_info, verify_duals,
};

#[test]
fn sparse_verify_duals_handles_unperturbed_zero_and_wide_denom() {
    let col = ActiveCol {
        lower: 0,
        upper: 10,
        free_lower: SideFreedom::Bounded,
        free_upper: SideFreedom::Bounded,
    };
    let cols = [col, col, col, col, col];
    let terms_row0 = [(1_usize, -3_i64), (2_usize, 2_i64), (3_usize, 1_i64)];
    let terms_row1 = [(4_usize, 4_i64)];
    let rows = [
        RowInfo {
            terms: &terms_row0,
            range: Some(domain::Range::AtLeast(1)),
            box_lower: 1,
            box_upper: 100,
            free_lower: SideFreedom::Bounded,
            free_upper: SideFreedom::Free,
        },
        RowInfo {
            terms: &terms_row1,
            range: Some(domain::Range::AtLeast(1)),
            box_lower: 1,
            box_upper: 100,
            free_lower: SideFreedom::Bounded,
            free_upper: SideFreedom::Free,
        },
    ];
    let costs_min = [7_i64, 0, 5, 11, 0];
    let col_statuses = [
        simplex_snapshot::Status::Lower,
        simplex_snapshot::Status::Lower,
        simplex_snapshot::Status::Basic,
        simplex_snapshot::Status::Lower,
        simplex_snapshot::Status::Lower,
    ];
    let row_statuses = [
        simplex_snapshot::Status::Lower,
        simplex_snapshot::Status::Lower,
    ];
    let col_to_basic = [u32::MAX, u32::MAX, 0, u32::MAX, u32::MAX];
    let nonbasic_rows = [0_u32, 1];
    let ctx = EvalContext {
        cols: &cols,
        rows: &rows,
        costs_min: &costs_min,
        offset_min: 0,
        col_statuses: &col_statuses,
        row_statuses: &row_statuses,
        col_to_basic: &col_to_basic,
        nonbasic_rows: &nonbasic_rows,
        need_duals: NeedDuals::Yes,
    };

    let scale: BigInt = BigInt::from(1_i128) << 140_usize;
    let y_nums = [BigInt::from(5) * &scale, BigInt::from(0)];
    let y_den = BigInt::from(2) * &scale;
    let DualCheck::Exact {
        duals_min,
        reduced_costs_min,
    } = verify_duals(&ctx, &y_nums, &y_den).expect("duals valid")
    else {
        panic!("expected exact dual check");
    };
    assert_eq!(
        duals_min.first(),
        Some(&number::Rational::new(5, 2).expect("5/2"))
    );
    assert_eq!(
        reduced_costs_min.first(),
        Some(&number::Rational::from(7_i128))
    );
    assert_eq!(reduced_costs_min.get(2), Some(&number::Rational::zero()));
    assert_eq!(reduced_costs_min.get(4), Some(&number::Rational::zero()));
}

#[test]
fn make_row_info_computes_bounds_for_bounded_and_free_cols() {
    let cols = [
        ActiveCol {
            lower: 1,
            upper: 5,
            free_lower: SideFreedom::Bounded,
            free_upper: SideFreedom::Bounded,
        },
        ActiveCol {
            lower: -2,
            upper: 3,
            free_lower: SideFreedom::Bounded,
            free_upper: SideFreedom::Bounded,
        },
    ];
    let terms = [(0_usize, 2_i64), (1_usize, -1_i64)];
    let info = make_row_info(&terms, Some(domain::Range::AtLeast(0)), &cols).expect("info");
    assert_eq!(info.box_lower, 0);
    assert_eq!(info.box_upper, 12);
    assert_eq!(info.free_lower, SideFreedom::Bounded);
    assert_eq!(info.free_upper, SideFreedom::Bounded);
}
