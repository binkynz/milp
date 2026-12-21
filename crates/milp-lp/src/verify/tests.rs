#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use milp_core::domain;
use milp_exact::number;
use milp_simplex::session::snapshot as simplex_snapshot;

#[test]
fn sparse_verify_duals_handles_unperturbed_zero_and_wide_denom() {
    let col = super::ActiveCol {
        lower: 0,
        upper: 10,
        free_lower: super::SideFreedom::Bounded,
        free_upper: super::SideFreedom::Bounded,
    };
    let cols = [col, col, col, col, col];
    let terms_row0 = [(1_usize, -3_i64), (2_usize, 2_i64), (3_usize, 1_i64)];
    let terms_row1 = [(4_usize, 4_i64)];
    let rows = [
        super::RowInfo {
            terms: &terms_row0,
            range: Some(domain::Range::AtLeast(1)),
            box_lower: 1,
            box_upper: 100,
            free_lower: super::SideFreedom::Bounded,
            free_upper: super::SideFreedom::Free,
        },
        super::RowInfo {
            terms: &terms_row1,
            range: Some(domain::Range::AtLeast(1)),
            box_lower: 1,
            box_upper: 100,
            free_lower: super::SideFreedom::Bounded,
            free_upper: super::SideFreedom::Free,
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
    let ctx = super::EvalContext {
        cols: &cols,
        rows: &rows,
        costs_min: &costs_min,
        offset_min: 0,
        col_statuses: &col_statuses,
        row_statuses: &row_statuses,
        col_to_basic: &col_to_basic,
        nonbasic_rows: &nonbasic_rows,
        need_duals: super::NeedDuals::Yes,
    };

    let scale: num_bigint::BigInt = num_bigint::BigInt::from(1_i128) << 140_usize;
    let y_nums = [
        num_bigint::BigInt::from(5) * &scale,
        num_bigint::BigInt::from(0),
    ];
    let y_den = num_bigint::BigInt::from(2) * &scale;
    let super::DualCheck::Exact {
        duals_min,
        reduced_costs_min,
    } = super::verify_duals(&ctx, &y_nums, &y_den).expect("duals valid")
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
        super::ActiveCol {
            lower: 1,
            upper: 5,
            free_lower: super::SideFreedom::Bounded,
            free_upper: super::SideFreedom::Bounded,
        },
        super::ActiveCol {
            lower: -2,
            upper: 3,
            free_lower: super::SideFreedom::Bounded,
            free_upper: super::SideFreedom::Bounded,
        },
    ];
    let terms = [(0_usize, 2_i64), (1_usize, -1_i64)];
    let info = super::make_row_info(&terms, Some(domain::Range::AtLeast(0)), &cols).expect("info");
    assert_eq!(info.box_lower, 0);
    assert_eq!(info.box_upper, 12);
    assert_eq!(info.free_lower, super::SideFreedom::Bounded);
    assert_eq!(info.free_upper, super::SideFreedom::Bounded);
}

#[test]
fn make_row_info_ignores_zero_coeff_on_free_col() {
    let cols = [
        super::ActiveCol {
            lower: 0,
            upper: 4,
            free_lower: super::SideFreedom::Bounded,
            free_upper: super::SideFreedom::Bounded,
        },
        super::ActiveCol {
            lower: 0,
            upper: 0,
            free_lower: super::SideFreedom::Free,
            free_upper: super::SideFreedom::Free,
        },
    ];
    let terms = [(0_usize, 2_i64), (1_usize, 0_i64)];
    let info =
        super::make_row_info(&terms, Some(domain::Range::AtLeast(1)), &cols).expect("row info");
    assert_eq!(info.free_lower, super::SideFreedom::Bounded);
    assert_eq!(info.free_upper, super::SideFreedom::Bounded);
    assert_eq!(info.box_lower, 1);
    assert_eq!(info.box_upper, 8);
}

#[test]
fn make_row_info_marks_tautological_none_range_as_free() {
    let info = super::make_row_info(&[], None, &[]).expect("tautological row info");
    assert_eq!(info.free_lower, super::SideFreedom::Free);
    assert_eq!(info.free_upper, super::SideFreedom::Free);
    assert!(super::dual_row_sign_ok(
        &info,
        simplex_snapshot::Status::Lower,
        super::SignClass::Zero,
    ));
    assert!(!super::dual_row_sign_ok(
        &info,
        simplex_snapshot::Status::Lower,
        super::SignClass::Positive,
    ));
    assert!(!super::dual_row_sign_ok(
        &info,
        simplex_snapshot::Status::Upper,
        super::SignClass::Negative,
    ));
}

#[test]
fn verify_duals_big_rejects_out_of_bounds_column_index() {
    let cols = [super::ActiveCol {
        lower: 0,
        upper: 10,
        free_lower: super::SideFreedom::Bounded,
        free_upper: super::SideFreedom::Bounded,
    }];
    let bad_terms = [(5_usize, 1_i64)];
    let rows = [super::RowInfo {
        terms: &bad_terms,
        range: Some(domain::Range::AtLeast(0)),
        box_lower: 0,
        box_upper: 10,
        free_lower: super::SideFreedom::Bounded,
        free_upper: super::SideFreedom::Free,
    }];
    let costs_min = [0_i64];
    let col_statuses = [simplex_snapshot::Status::Lower];
    let row_statuses = [simplex_snapshot::Status::Lower];
    let col_to_basic = [u32::MAX];
    let nonbasic_rows = [0_u32];
    let ctx = super::EvalContext {
        cols: &cols,
        rows: &rows,
        costs_min: &costs_min,
        offset_min: 0,
        col_statuses: &col_statuses,
        row_statuses: &row_statuses,
        col_to_basic: &col_to_basic,
        nonbasic_rows: &nonbasic_rows,
        need_duals: super::NeedDuals::Yes,
    };
    let wide_den = num_bigint::BigInt::from(1_i128) << 140_usize;
    let y_nums = [wide_den.clone()];
    assert!(super::verify_duals(&ctx, &y_nums, &wide_den).is_none());
}
