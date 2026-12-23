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

#[test]
fn verify_duals_big_unit_and_zero_coeffs_match_exact_rationals() {
    let col = super::ActiveCol {
        lower: 0,
        upper: 10,
        free_lower: super::SideFreedom::Bounded,
        free_upper: super::SideFreedom::Bounded,
    };
    let cols = [col, col, col, col];
    let terms_row0 = [
        (0_usize, 1_i64),
        (1_usize, -1_i64),
        (2_usize, 0_i64),
        (3_usize, 2_i64),
    ];
    let terms_row1 = [(0_usize, -1_i64), (1_usize, 1_i64)];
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
            range: Some(domain::Range::AtMost(5)),
            box_lower: -10,
            box_upper: 5,
            free_lower: super::SideFreedom::Free,
            free_upper: super::SideFreedom::Bounded,
        },
    ];
    // Exercise c = 1, -1, 0, 2 with non-zero at_y on col 0 and col 1.
    let costs_min = [1_i64, -1, 0, 2];
    let col_statuses = [
        simplex_snapshot::Status::Lower,
        simplex_snapshot::Status::Upper,
        simplex_snapshot::Status::Lower,
        simplex_snapshot::Status::Upper,
    ];
    let row_statuses = [
        simplex_snapshot::Status::Lower,
        simplex_snapshot::Status::Upper,
    ];
    let col_to_basic = [u32::MAX; 4];
    let nonbasic_rows = [0_u32, 1];
    let scale = num_bigint::BigInt::from(1_i128) << 140_usize;
    let y_den = num_bigint::BigInt::from(4) * &scale;
    // y0 = 3/4 > 0, y1 = -1/4 < 0 => A^T y = [1, -1, 0, 3/2].
    // rc = c - A^T y = [0, 0, 0, 1/2].
    let y_nums = [num_bigint::BigInt::from(3) * &scale, -&scale];

    // Check sign rejection for col 3 (Upper requires rc <= 0, but rc = +1/2).
    let ctx_bad = super::EvalContext {
        cols: &cols,
        rows: &rows,
        costs_min: &costs_min,
        offset_min: 0,
        col_statuses: &col_statuses,
        row_statuses: &row_statuses,
        col_to_basic: &col_to_basic,
        nonbasic_rows: &nonbasic_rows,
        need_duals: super::NeedDuals::ScaledOnly,
    };
    assert!(super::verify_duals(&ctx_bad, &y_nums, &y_den).is_none());

    // Set col 3 to Lower (rc = 1/2 >= 0 is feasible) and verify Yes, ScaledOnly, and bound.
    let col_statuses_ok = [
        simplex_snapshot::Status::Lower,
        simplex_snapshot::Status::Upper,
        simplex_snapshot::Status::Lower,
        simplex_snapshot::Status::Lower,
    ];
    let ctx_yes = super::EvalContext {
        cols: &cols,
        rows: &rows,
        costs_min: &costs_min,
        offset_min: 2,
        col_statuses: &col_statuses_ok,
        row_statuses: &row_statuses,
        col_to_basic: &col_to_basic,
        nonbasic_rows: &nonbasic_rows,
        need_duals: super::NeedDuals::Yes,
    };
    let super::DualCheck::Exact {
        duals_min,
        reduced_costs_min,
    } = super::verify_duals(&ctx_yes, &y_nums, &y_den).expect("duals valid")
    else {
        panic!("expected exact dual check");
    };
    assert_eq!(
        duals_min.first(),
        Some(&number::Rational::new(3, 4).unwrap())
    );
    assert_eq!(
        duals_min.get(1),
        Some(&number::Rational::new(-1, 4).unwrap())
    );
    assert_eq!(reduced_costs_min.first(), Some(&number::Rational::zero()));
    assert_eq!(reduced_costs_min.get(1), Some(&number::Rational::zero()));
    assert_eq!(reduced_costs_min.get(2), Some(&number::Rational::zero()));
    assert_eq!(
        reduced_costs_min.get(3),
        Some(&number::Rational::new(1, 2).unwrap())
    );

    let ctx_scaled = super::EvalContext {
        need_duals: super::NeedDuals::ScaledOnly,
        ..ctx_yes
    };
    assert_eq!(
        super::verify_duals(&ctx_scaled, &y_nums, &y_den),
        Some(super::DualCheck::VerifiedOnly)
    );
    // Bound = offset_min + y0*1 + y1*5 + rc^T*x_side = 2 + 3/4 - 5/4 + 0 = 3/2.
    assert_eq!(
        super::verify_duals_and_bound(&ctx_scaled, &y_nums, &y_den),
        Some(number::Rational::new(3, 2).unwrap())
    );
}

#[test]
fn sign_and_sub_scaled_den_cover_zero_unit_and_extreme_i64_costs() {
    let y_den = (num_bigint::BigInt::from(1_i128) << 140_usize) + 17_i64;
    let half_pos = num_bigint::BigInt::from(1_i128) << 139_usize;
    let big_pos = &y_den + 5_i64;
    let half_neg = -&half_pos;
    let eq_neg = -&y_den;
    let big_neg = -&big_pos;
    let zero = num_bigint::BigInt::from(0_i64);

    let cases: &[(i64, &num_bigint::BigInt, super::SignClass)] = &[
        // c == 0 with zero, positive, and negative prod.
        (0, &zero, super::SignClass::Zero),
        (0, &half_pos, super::SignClass::Negative),
        (0, &half_neg, super::SignClass::Positive),
        // c == 1: Positive, Zero, Negative.
        (1, &half_pos, super::SignClass::Positive),
        (1, &half_neg, super::SignClass::Positive),
        (1, &y_den, super::SignClass::Zero),
        (1, &big_pos, super::SignClass::Negative),
        // c == -1: prod > 0, prod == 0, |prod| < y_den, |prod| == y_den, |prod| > y_den.
        (-1, &half_pos, super::SignClass::Negative),
        (-1, &zero, super::SignClass::Negative),
        (-1, &half_neg, super::SignClass::Negative),
        (-1, &eq_neg, super::SignClass::Zero),
        (-1, &big_neg, super::SignClass::Positive),
        // Extreme i64::MIN and i64::MAX costs.
        (i64::MIN, &zero, super::SignClass::Negative),
        (i64::MIN, &half_pos, super::SignClass::Negative),
        (i64::MIN, &half_neg, super::SignClass::Negative),
        (i64::MAX, &zero, super::SignClass::Positive),
        (i64::MAX, &half_pos, super::SignClass::Positive),
        (i64::MAX, &half_neg, super::SignClass::Positive),
    ];

    for &(c, prod, expected_sign) in cases {
        let exact = num_bigint::BigInt::from(c) * &y_den - prod;
        assert_eq!(super::SignClass::of_big(&exact), expected_sign);
        let col = [super::ActiveCol {
            lower: 0,
            upper: 10,
            free_lower: super::SideFreedom::Bounded,
            free_upper: super::SideFreedom::Bounded,
        }];
        let terms = [(0_usize, 1_i64)];
        let (row_status, row_lo, row_hi, row_fl, row_fu) = if prod.sign() == num_bigint::Sign::Minus
        {
            (
                simplex_snapshot::Status::Upper,
                -10,
                0,
                super::SideFreedom::Free,
                super::SideFreedom::Bounded,
            )
        } else {
            (
                simplex_snapshot::Status::Lower,
                0,
                10,
                super::SideFreedom::Bounded,
                super::SideFreedom::Free,
            )
        };
        let range = match row_status {
            simplex_snapshot::Status::Upper => domain::Range::AtMost(0),
            _ => domain::Range::AtLeast(0),
        };
        let rows = [super::RowInfo {
            terms: &terms,
            range: Some(range),
            box_lower: row_lo,
            box_upper: row_hi,
            free_lower: row_fl,
            free_upper: row_fu,
        }];
        let costs_min = [c];
        let col_status = match expected_sign {
            super::SignClass::Zero => simplex_snapshot::Status::Basic,
            super::SignClass::Positive => simplex_snapshot::Status::Lower,
            super::SignClass::Negative => simplex_snapshot::Status::Upper,
        };
        let col_statuses = [col_status];
        let row_statuses = [row_status];
        let col_to_basic = [if matches!(expected_sign, super::SignClass::Zero) {
            0_u32
        } else {
            u32::MAX
        }];
        let nonbasic_rows = [0_u32];
        let y_nums = [prod.clone()];
        let ctx_yes = super::EvalContext {
            cols: &col,
            rows: &rows,
            costs_min: &costs_min,
            offset_min: 0,
            col_statuses: &col_statuses,
            row_statuses: &row_statuses,
            col_to_basic: &col_to_basic,
            nonbasic_rows: &nonbasic_rows,
            need_duals: super::NeedDuals::Yes,
        };
        let got_yes = super::dual::verify_duals_big_deferred(&ctx_yes, &y_nums, &y_den)
            .expect("sign/sub exact case must verify in Yes mode");
        let super::dual::DeferredDuals::Big { rc_nums, .. } = got_yes else {
            panic!("expected Big deferred duals");
        };
        let rc_big = match rc_nums.first().expect("rc entry") {
            super::dual::RcEntry::Zero => num_bigint::BigInt::from(0_i64),
            super::dual::RcEntry::Unperturbed(u) => num_bigint::BigInt::from(*u) * &y_den,
            super::dual::RcEntry::Scaled(v) => v.clone(),
        };
        assert_eq!(rc_big, exact, "c={c}, prod={prod}");

        let ctx_scaled = super::EvalContext {
            need_duals: super::NeedDuals::ScaledOnly,
            ..ctx_yes
        };
        assert_eq!(
            super::dual::verify_duals_big_deferred(&ctx_scaled, &y_nums, &y_den),
            Some(super::dual::DeferredDuals::VerifiedOnly),
            "ScaledOnly c={c}, prod={prod}"
        );
        // Flipping to the opposite nonbasic side must reject non-zero reduced costs.
        if !matches!(expected_sign, super::SignClass::Zero) {
            let bad_col_statuses = [match expected_sign {
                super::SignClass::Positive => simplex_snapshot::Status::Upper,
                super::SignClass::Negative => simplex_snapshot::Status::Lower,
                super::SignClass::Zero => simplex_snapshot::Status::Basic,
            }];
            let ctx_bad = super::EvalContext {
                col_statuses: &bad_col_statuses,
                ..ctx_scaled
            };
            assert!(
                super::dual::verify_duals_big_deferred(&ctx_bad, &y_nums, &y_den).is_none(),
                "ScaledOnly reject c={c}, prod={prod}"
            );
        }
    }

    // Exact boundary cases for i64::MIN and i64::MAX where prod == c * y_den.
    for (c, prod) in [
        (i64::MIN, num_bigint::BigInt::from(i64::MIN) * &y_den),
        (i64::MAX, num_bigint::BigInt::from(i64::MAX) * &y_den),
    ] {
        let col = [super::ActiveCol {
            lower: 0,
            upper: 10,
            free_lower: super::SideFreedom::Bounded,
            free_upper: super::SideFreedom::Bounded,
        }];
        let terms = [(0_usize, 1_i64)];
        let (row_status, row_lo, row_hi, row_fl, row_fu) = if c < 0 {
            (
                simplex_snapshot::Status::Upper,
                -10,
                0,
                super::SideFreedom::Free,
                super::SideFreedom::Bounded,
            )
        } else {
            (
                simplex_snapshot::Status::Lower,
                0,
                10,
                super::SideFreedom::Bounded,
                super::SideFreedom::Free,
            )
        };
        let range = match row_status {
            simplex_snapshot::Status::Upper => domain::Range::AtMost(0),
            _ => domain::Range::AtLeast(0),
        };
        let rows = [super::RowInfo {
            terms: &terms,
            range: Some(range),
            box_lower: row_lo,
            box_upper: row_hi,
            free_lower: row_fl,
            free_upper: row_fu,
        }];
        let costs_min = [c];
        let col_statuses = [simplex_snapshot::Status::Basic];
        let row_statuses = [row_status];
        let col_to_basic = [0_u32];
        let nonbasic_rows = [0_u32];
        let y_nums = [prod];
        let ctx_scaled = super::EvalContext {
            cols: &col,
            rows: &rows,
            costs_min: &costs_min,
            offset_min: 0,
            col_statuses: &col_statuses,
            row_statuses: &row_statuses,
            col_to_basic: &col_to_basic,
            nonbasic_rows: &nonbasic_rows,
            need_duals: super::NeedDuals::ScaledOnly,
        };
        assert_eq!(
            super::dual::verify_duals_big_deferred(&ctx_scaled, &y_nums, &y_den),
            Some(super::dual::DeferredDuals::VerifiedOnly),
            "exact zero boundary c={c}"
        );
        let ctx_yes = super::EvalContext {
            need_duals: super::NeedDuals::Yes,
            ..ctx_scaled
        };
        let super::dual::DeferredDuals::Big { rc_nums, .. } =
            super::dual::verify_duals_big_deferred(&ctx_yes, &y_nums, &y_den)
                .expect("exact zero boundary in Yes mode")
        else {
            panic!("expected Big deferred duals");
        };
        assert_eq!(rc_nums, vec![super::dual::RcEntry::Zero], "boundary c={c}");
    }
}

#[test]
fn verify_duals_big_covers_nonzero_rc_for_zero_unit_and_extreme_costs() {
    let col = super::ActiveCol {
        lower: 0,
        upper: 10,
        free_lower: super::SideFreedom::Bounded,
        free_upper: super::SideFreedom::Bounded,
    };
    // Columns:
    // 0: c = 0, at_y = +1/2 => rc = -1/2 (Upper ok)
    // 1: c = 0, at_y = -1/2 => rc = +1/2 (Lower ok)
    // 2: c = 1, at_y = +1/2 => rc = +1/2 (Lower ok)
    // 3: c = 1, at_y = +3/2 => rc = -1/2 (Upper ok)
    // 4: c = -1, at_y = +1/2 => rc = -3/2 (Upper ok)
    // 5: c = -1, at_y = -1/2 => rc = -1/2 (Upper ok, prod < 0 && |prod| < y_den)
    // 6: c = -1, at_y = -3/2 => rc = +1/2 (Lower ok, prod < 0 && |prod| > y_den)
    // 7: c = i64::MIN, at_y = +1/2 => rc = i64::MIN - 1/2 (Upper ok)
    // 8: c = i64::MAX, at_y = -1/2 => rc = i64::MAX + 1/2 (Lower ok)
    let cols = [col; 9];
    let terms_row0 = [
        (0_usize, 1_i64),
        (1_usize, -1_i64),
        (2_usize, 1_i64),
        (3_usize, 3_i64),
        (4_usize, 1_i64),
        (5_usize, -1_i64),
        (6_usize, -3_i64),
        (7_usize, 1_i64),
        (8_usize, -1_i64),
    ];
    let rows = [super::RowInfo {
        terms: &terms_row0,
        range: Some(domain::Range::AtLeast(1)),
        box_lower: 1,
        box_upper: 100,
        free_lower: super::SideFreedom::Bounded,
        free_upper: super::SideFreedom::Free,
    }];
    let costs_min = [0_i64, 0, 1, 1, -1, -1, -1, i64::MIN, i64::MAX];
    let col_statuses = [
        simplex_snapshot::Status::Upper,
        simplex_snapshot::Status::Lower,
        simplex_snapshot::Status::Lower,
        simplex_snapshot::Status::Upper,
        simplex_snapshot::Status::Upper,
        simplex_snapshot::Status::Upper,
        simplex_snapshot::Status::Lower,
        simplex_snapshot::Status::Upper,
        simplex_snapshot::Status::Lower,
    ];
    let row_statuses = [simplex_snapshot::Status::Lower];
    let col_to_basic = [u32::MAX; 9];
    let nonbasic_rows = [0_u32];
    let scale = num_bigint::BigInt::from(1_i128) << 140_usize;
    let y_den = num_bigint::BigInt::from(2) * &scale;
    // y0 = 1/2.
    let y_nums = [scale];

    let ctx_scaled = super::EvalContext {
        cols: &cols,
        rows: &rows,
        costs_min: &costs_min,
        offset_min: 0,
        col_statuses: &col_statuses,
        row_statuses: &row_statuses,
        col_to_basic: &col_to_basic,
        nonbasic_rows: &nonbasic_rows,
        need_duals: super::NeedDuals::ScaledOnly,
    };
    assert_eq!(
        super::dual::verify_duals_big_deferred(&ctx_scaled, &y_nums, &y_den)
            .and_then(|d| d.materialize(ctx_scaled.rows.len())),
        Some(super::DualCheck::VerifiedOnly)
    );

    let ctx_yes = super::EvalContext {
        need_duals: super::NeedDuals::Yes,
        ..ctx_scaled
    };
    let super::DualCheck::Exact {
        duals_min,
        reduced_costs_min,
    } = super::dual::verify_duals_big_deferred(&ctx_yes, &y_nums, &y_den)
        .and_then(|d| d.materialize(ctx_yes.rows.len()))
        .expect("exact duals valid")
    else {
        panic!("expected exact dual check");
    };
    assert_eq!(
        duals_min.first(),
        Some(&number::Rational::new(1, 2).unwrap())
    );
    let expected_rcs = [
        number::Rational::new(-1, 2).unwrap(),
        number::Rational::new(1, 2).unwrap(),
        number::Rational::new(1, 2).unwrap(),
        number::Rational::new(-1, 2).unwrap(),
        number::Rational::new(-3, 2).unwrap(),
        number::Rational::new(-1, 2).unwrap(),
        number::Rational::new(1, 2).unwrap(),
        number::Rational::from_big(num_rational::BigRational::new(
            num_bigint::BigInt::from(i64::MIN) * 2_i64 - 1_i64,
            num_bigint::BigInt::from(2_i64),
        )),
        number::Rational::from_big(num_rational::BigRational::new(
            num_bigint::BigInt::from(i64::MAX) * 2_i64 + 1_i64,
            num_bigint::BigInt::from(2_i64),
        )),
    ];
    assert_eq!(reduced_costs_min, expected_rcs);

    // Flipping col 6 (c = -1, rc = +1/2) to Upper must reject in ScaledOnly mode.
    let mut bad_statuses = col_statuses;
    if let Some(slot) = bad_statuses.get_mut(6) {
        *slot = simplex_snapshot::Status::Upper;
    }
    let ctx_bad = super::EvalContext {
        col_statuses: &bad_statuses,
        ..ctx_scaled
    };
    assert!(super::dual::verify_duals_big_deferred(&ctx_bad, &y_nums, &y_den).is_none());
}

#[test]
fn add_mul_i64_and_big_primal_verifiers_handle_i64_min_and_max() {
    let base = (num_bigint::BigInt::from(1_i128) << 130_usize) + 3_i64;
    for coeff in [0_i64, 1, -1, i64::MIN, i64::MAX] {
        let mut acc = num_bigint::BigInt::from(42_i64);
        super::add_mul_i64(&mut acc, &base, coeff);
        let expected = num_bigint::BigInt::from(42_i64) + &base * num_bigint::BigInt::from(coeff);
        assert_eq!(acc, expected, "coeff={coeff}");
    }

    // verify_primals_big with i64::MIN and i64::MAX bounds, coeffs, costs, and nonbasic values.
    let cols = [
        super::ActiveCol {
            lower: i64::MIN,
            upper: i64::MAX,
            free_lower: super::SideFreedom::Bounded,
            free_upper: super::SideFreedom::Bounded,
        },
        super::ActiveCol {
            lower: i64::MIN,
            upper: i64::MAX,
            free_lower: super::SideFreedom::Bounded,
            free_upper: super::SideFreedom::Bounded,
        },
    ];
    let terms = [(0_usize, i64::MIN), (1_usize, i64::MAX)];
    let den = (num_bigint::BigInt::from(1_i128) << 130_usize) + 5_i64;
    let x0_num = &den * num_bigint::BigInt::from(i64::MIN);
    let nb_val = i64::MAX;
    let act_scaled = &x0_num * num_bigint::BigInt::from(i64::MIN)
        + &den * num_bigint::BigInt::from(i64::MAX) * num_bigint::BigInt::from(nb_val);
    let rows = [super::RowInfo {
        terms: &terms,
        range: Some(domain::Range::AtLeast(i64::MIN)),
        box_lower: i64::MIN,
        box_upper: i64::MAX,
        free_lower: super::SideFreedom::Bounded,
        free_upper: super::SideFreedom::Bounded,
    }];
    // Note: act_scaled = den * (i64::MIN^2 + i64::MAX^2) >= den * i64::MIN.
    assert!(act_scaled >= &den * num_bigint::BigInt::from(i64::MIN));
    let costs_min = [i64::MAX, i64::MIN];
    let col_statuses = [
        simplex_snapshot::Status::Basic,
        simplex_snapshot::Status::Upper,
    ];
    let row_statuses = [simplex_snapshot::Status::Basic];
    let col_to_basic = [0_u32, u32::MAX];
    let ctx = super::EvalContext {
        cols: &cols,
        rows: &rows,
        costs_min: &costs_min,
        offset_min: 0,
        col_statuses: &col_statuses,
        row_statuses: &row_statuses,
        col_to_basic: &col_to_basic,
        nonbasic_rows: &[],
        need_duals: super::NeedDuals::ScaledOnly,
    };
    let obj_num = super::primal::check_primals_big_obj(
        &ctx,
        &[0, nb_val],
        std::slice::from_ref(&x0_num),
        &den,
    )
    .expect("extreme i64 primal must verify");
    let super::PrimalCheck::Scaled {
        primal_nums,
        objective_min_num,
        common_den,
    } = super::primal::finish_primal_big(
        &ctx,
        &[0, nb_val],
        std::slice::from_ref(&x0_num),
        &den,
        obj_num,
    )
    .expect("extreme i64 primal must finish")
    else {
        panic!("expected scaled primal check");
    };
    assert_eq!(common_den, den);
    assert_eq!(primal_nums.first(), Some(&x0_num));
    assert_eq!(
        primal_nums.get(1),
        Some(&(&den * num_bigint::BigInt::from(nb_val)))
    );
    let expected_obj = &x0_num * num_bigint::BigInt::from(i64::MAX)
        + &den * num_bigint::BigInt::from(nb_val) * num_bigint::BigInt::from(i64::MIN);
    assert_eq!(objective_min_num, expected_obj);

    // One below i64::MIN bound must reject.
    let too_low = &x0_num - 1_i64;
    assert!(super::primal::check_primals_big_obj(&ctx, &[0, nb_val], &[too_low], &den).is_none());

    // verify_orig_primals_big with i64::MIN and i64::MAX bounds and coefficients.
    let prime_bounds = [
        (Some(i64::MIN), Some(i64::MAX)),
        (Some(i64::MIN), Some(i64::MAX)),
    ];
    let mirror_rows = [crate::MirrorRow {
        terms: vec![(0_usize, i64::MIN), (1_usize, i64::MAX)],
        range: Some(domain::Range::AtLeast(i64::MIN)),
        scale: number::Rational::one(),
    }];
    let p0 = &den * num_bigint::BigInt::from(i64::MIN);
    let p1 = &den * num_bigint::BigInt::from(i64::MAX);
    assert!(super::primal::verify_orig_primals_big(
        &prime_bounds,
        &mirror_rows,
        &[p0.clone(), p1.clone()],
        &den
    ));
    assert!(!super::primal::verify_orig_primals_big(
        &prime_bounds,
        &mirror_rows,
        &[&p0 - 1_i64, p1.clone()],
        &den
    ));
    assert!(!super::primal::verify_orig_primals_big(
        &prime_bounds,
        &mirror_rows,
        &[p0, &p1 + 1_i64],
        &den
    ));
}

#[test]
fn implied_row_side_folds_into_reduced_costs_at_both_widths() {
    let cols = [
        super::ActiveCol {
            lower: 0,
            upper: 9,
            free_lower: super::SideFreedom::Bounded,
            free_upper: super::SideFreedom::Bounded,
        },
        super::ActiveCol {
            lower: -4,
            upper: 0,
            free_lower: super::SideFreedom::Bounded,
            free_upper: super::SideFreedom::Bounded,
        },
    ];
    // `2 x0 - 3 x1 <= 50` rests on the activity limit 0 of `x0 >= 0`, `x1 <= 0`.
    let terms = [(0_usize, 2_i64), (1_usize, -3_i64)];
    let row = super::make_row_info(&terms, Some(domain::Range::AtMost(50)), &cols).expect("row");
    assert_eq!((row.box_lower, row.box_upper), (0, 30));
    let check = |row: super::RowInfo<'_>, y: &num_bigint::BigInt, den: &num_bigint::BigInt| {
        super::verify_duals(
            &super::EvalContext {
                cols: &cols,
                rows: &[row],
                costs_min: &[1, -2],
                offset_min: 0,
                col_statuses: &[
                    simplex_snapshot::Status::Basic,
                    simplex_snapshot::Status::Upper,
                ],
                row_statuses: &[simplex_snapshot::Status::Lower],
                col_to_basic: &[0, u32::MAX],
                nonbasic_rows: &[0],
                need_duals: super::NeedDuals::Yes,
            },
            std::slice::from_ref(y),
            den,
        )
    };
    // `y = 1/2` prices `x0` out exactly; folding hands both columns their own cost back. The
    // factor overflows `i128` in the fold first, then in the shared denominator itself.
    let factors = [
        num_bigint::BigInt::from(1),
        num_bigint::BigInt::from(i128::MAX / 2),
        num_bigint::BigInt::from(3).pow(100),
    ];
    for factor in &factors {
        let den = factor * 2;
        assert_eq!(
            check(row, factor, &den),
            Some(super::DualCheck::Exact {
                duals_min: vec![number::Rational::zero()],
                reduced_costs_min: vec![number::Rational::one(), number::Rational::from(-2_i128)],
            })
        );
        // A side that is neither declared nor the column limit is refused, not reported.
        let stray = super::RowInfo {
            box_lower: 1,
            ..row
        };
        assert_eq!(check(stray, factor, &den), None);
    }
}
