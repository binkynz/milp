//! Unit tests and property tests for exact rational scaling and lossless rescaling.

use std::sync::atomic::{AtomicBool, Ordering};

use proptest::prelude::*;

use milp_exact::{decimal, number};

use crate::problem::objective;
use crate::{domain, raw, scale};

fn dec(s: &str) -> decimal::Decimal {
    s.parse().unwrap()
}

#[test]
fn fractional_rows_maximize_sense_and_column_scaling_round_trip() {
    let cols = vec![
        raw::RawColumn::new(
            "x",
            raw::RawVarKind::Continuous,
            raw::RawBounds::new(Some(dec("0.25")), Some(dec("2.5"))),
        ),
        raw::RawColumn::new("y", raw::RawVarKind::Integer, raw::RawBounds::binary()),
    ];
    let rows = vec![raw::RawRow::at_most(
        "r0",
        vec![(0, dec("0.5")), (1, dec("1.5"))],
        dec("2.25"),
    )];
    let objs = vec![raw::RawObjective::new(
        "obj",
        raw::RawSense::Maximize,
        vec![(0, dec("3.5")), (1, dec("7"))],
        dec("1.25"),
    )];
    let model = raw::RawModel::new("frac_max", cols, rows, objs).unwrap();
    let spec = scale::ExactScaler::exact().scale(&model, None).unwrap();

    assert_eq!(spec.columns.first().unwrap().bounds.lower(), 1);
    assert_eq!(spec.columns.first().unwrap().bounds.upper(), 10);
    assert_eq!(
        spec.rescale.column_scales().first().unwrap(),
        &number::Rational::from(4)
    );

    let orig_x = vec![
        number::Rational::new(3, 2).unwrap(),
        number::Rational::one(),
    ];
    let scaled_x = spec.rescale.scale_primal(&orig_x).unwrap();
    assert_eq!(
        scaled_x,
        vec![number::Rational::from(6), number::Rational::one()]
    );
    assert_eq!(spec.rescale.unscale_primal(&scaled_x).unwrap(), orig_x);

    let scaled_obj_val = spec
        .objectives
        .first()
        .unwrap()
        .terms
        .iter()
        .map(|(c, coeff)| scaled_x.get(*c).unwrap() * number::Rational::from(coeff.get()))
        .fold(number::Rational::zero(), |acc, t| acc + t);
    let recovered = spec.rescale.unscale_objective(0, &scaled_obj_val).unwrap();
    assert_eq!(recovered, number::Rational::new(27, 2).unwrap());
    assert_eq!(
        spec.rescale.scale_objective(0, &recovered).unwrap(),
        scaled_obj_val
    );
    assert_eq!(
        spec.rescale.unscale_bound(0, &scaled_obj_val).unwrap(),
        recovered
    );
}

#[test]
fn objective_rescale_hold_limit_computes_exact_tolerance_in_original_z_space() {
    let tol_rule = objective::HoldRule::relative(1, 10).unwrap();
    let abs_rule = objective::HoldRule::absolute_i128(2).unwrap();

    let min_scaled = scale::ObjectiveRescale::new(
        raw::RawSense::Minimize,
        number::Rational::from(100),
        number::Rational::from(5),
    );
    let min_unit = scale::ObjectiveRescale::new(
        raw::RawSense::Minimize,
        number::Rational::one(),
        number::Rational::from(5),
    );
    let y_min = min_scaled.scale(&number::Rational::from(15));
    let y_min_unit = min_unit.scale(&number::Rational::from(15));
    assert_eq!(y_min, number::Rational::from(1000));
    assert_eq!(
        min_scaled.hold_limit(tol_rule, &y_min).unwrap(),
        number::Rational::from(1150)
    );
    assert_eq!(
        min_scaled
            .unscale(&min_scaled.hold_limit(tol_rule, &y_min).unwrap())
            .unwrap(),
        min_unit
            .unscale(&min_unit.hold_limit(tol_rule, &y_min_unit).unwrap())
            .unwrap()
    );
    assert_eq!(
        min_scaled
            .unscale(&min_scaled.hold_limit(abs_rule, &y_min).unwrap())
            .unwrap(),
        number::Rational::from(17)
    );

    let max_scaled = scale::ObjectiveRescale::new(
        raw::RawSense::Maximize,
        number::Rational::from(100),
        number::Rational::from(5),
    );
    let max_unit = scale::ObjectiveRescale::new(
        raw::RawSense::Maximize,
        number::Rational::one(),
        number::Rational::from(5),
    );
    let y_max = max_scaled.scale(&number::Rational::from(15));
    let y_max_unit = max_unit.scale(&number::Rational::from(15));
    assert_eq!(y_max, number::Rational::from(-1000));
    assert_eq!(
        max_scaled.hold_limit(tol_rule, &y_max).unwrap(),
        number::Rational::from(-850)
    );
    assert_eq!(
        max_scaled
            .unscale(&max_scaled.hold_limit(tol_rule, &y_max).unwrap())
            .unwrap(),
        max_unit
            .unscale(&max_unit.hold_limit(tol_rule, &y_max_unit).unwrap())
            .unwrap()
    );
    assert_eq!(
        max_scaled
            .unscale(&max_scaled.hold_limit(abs_rule, &y_max).unwrap())
            .unwrap(),
        number::Rational::from(13)
    );

    let rescale = scale::Rescale::new(vec![number::Rational::one()], vec![max_scaled]);
    let half_tol = objective::HoldRule::relative(1, 2).unwrap();
    assert_eq!(
        rescale
            .unscale_objective(0, &rescale.hold_limit(0, half_tol, &y_max).unwrap())
            .unwrap(),
        number::Rational::new(15, 2).unwrap()
    );
}

#[test]
fn objective_rescale_absolute_ratio_handles_minimize_and_maximize() {
    let quarter = objective::HoldRule::absolute_scalar(dec("0.25")).unwrap();
    assert_eq!(
        scale::ObjectiveRescale::rule_tolerance(quarter, &number::Rational::from(-7)).unwrap(),
        number::Rational::new(1, 4).unwrap()
    );

    let min_scaled = scale::ObjectiveRescale::new(
        raw::RawSense::Minimize,
        number::Rational::from(4),
        number::Rational::new(1, 2).unwrap(),
    );
    let y_min = min_scaled.scale(&number::Rational::new(3, 2).unwrap());
    assert_eq!(y_min, number::Rational::from(4));
    let y_min_limit = min_scaled.hold_limit(quarter, &y_min).unwrap();
    assert_eq!(y_min_limit, number::Rational::from(5));
    assert_eq!(
        min_scaled.unscale(&y_min_limit).unwrap(),
        number::Rational::new(7, 4).unwrap()
    );

    let max_scaled = scale::ObjectiveRescale::new(
        raw::RawSense::Maximize,
        number::Rational::from(4),
        number::Rational::new(1, 2).unwrap(),
    );
    let y_max = max_scaled.scale(&number::Rational::new(3, 2).unwrap());
    assert_eq!(y_max, number::Rational::from(-4));
    let y_max_limit = max_scaled.hold_limit(quarter, &y_max).unwrap();
    assert_eq!(y_max_limit, number::Rational::from(-3));
    assert_eq!(
        max_scaled.unscale(&y_max_limit).unwrap(),
        number::Rational::new(5, 4).unwrap()
    );
}

#[test]
fn objective_rescale_unscale_rejects_non_positive_sigma() {
    let zero_scale = scale::ObjectiveRescale::new(
        raw::RawSense::Minimize,
        number::Rational::zero(),
        number::Rational::from(7),
    );
    assert_eq!(
        zero_scale.unscale(&number::Rational::from(42)),
        Err(scale::ScaleError::ZeroObjectiveScale)
    );

    let neg_scale = scale::ObjectiveRescale::new(
        raw::RawSense::Maximize,
        number::Rational::from(-2),
        number::Rational::from(7),
    );
    assert_eq!(
        neg_scale.unscale(&number::Rational::from(42)),
        Err(scale::ScaleError::ZeroObjectiveScale)
    );
}

#[test]
fn inward_integer_rounding_and_trivial_infeasibility() {
    let cols_feasible = vec![raw::RawColumn::new(
        "z",
        raw::RawVarKind::Integer,
        raw::RawBounds::new(Some(dec("1.2")), Some(dec("3.8"))),
    )];
    let model_ok = raw::RawModel::new("round_ok", cols_feasible, Vec::new(), Vec::new()).unwrap();
    let spec_ok = scale::ExactScaler::exact().scale(&model_ok, None).unwrap();
    assert_eq!(spec_ok.columns.first().unwrap().bounds.lower(), 2);
    assert_eq!(spec_ok.columns.first().unwrap().bounds.upper(), 3);

    let cols_empty = vec![raw::RawColumn::new(
        "z",
        raw::RawVarKind::Integer,
        raw::RawBounds::new(Some(dec("1.2")), Some(dec("1.8"))),
    )];
    let model_empty =
        raw::RawModel::new("round_empty", cols_empty, Vec::new(), Vec::new()).unwrap();
    assert!(matches!(
        scale::ExactScaler::exact().scale(&model_empty, None),
        Err(scale::ScaleError::TriviallyInfeasible { ref column }) if column == "z"
    ));
}

#[test]
fn free_side_steering_at_2_pow_53_and_const_split_at_2_pow_28() {
    let cols = vec![
        raw::RawColumn::new("x1", raw::RawVarKind::Continuous, raw::RawBounds::free()),
        raw::RawColumn::new(
            "x2",
            raw::RawVarKind::Continuous,
            raw::RawBounds::new(Some(dec("0")), Some(dec("300000000"))),
        ),
    ];
    let rows = vec![raw::RawRow::at_least(
        "big_rhs",
        vec![(0, dec("100000000")), (1, dec("10000000"))],
        dec("20000000010000000"),
    )];
    let model = raw::RawModel::new(
        "big",
        cols,
        rows,
        vec![raw::RawObjective::minimize("obj", vec![(0, dec("1"))])],
    )
    .unwrap();
    let spec = scale::ExactScaler::exact().scale(&model, None).unwrap();

    let c0 = spec.columns.first().unwrap();
    assert_eq!(c0.bounds.lower(), -domain::BOUND_LIMIT);
    assert_eq!(c0.bounds.upper(), domain::BOUND_LIMIT);
    assert_eq!(c0.lower_side, domain::Endpoint::Free);
    assert_eq!(c0.upper_side, domain::Endpoint::Free);
    assert_eq!(
        spec.rescale
            .unscale_column_bounds(0, c0.lower_side, c0.upper_side)
            .unwrap(),
        (None, None)
    );

    assert!(
        spec.columns.iter().any(|c| {
            c.role == scale::ColumnRole::ConstSplit && c.bounds.lower() == (1_i64 << 28)
        })
    );
    assert!(
        spec.columns
            .iter()
            .any(|c| matches!(c.role, scale::ColumnRole::Surplus { row: 0 }))
    );
    let r0 = spec.rows.first().unwrap();
    assert!(matches!(r0.range, domain::Range::Equal(_)));

    let ray = spec
        .rescale
        .unscale_ray(&[
            number::Rational::from(2),
            number::Rational::zero(),
            number::Rational::zero(),
            number::Rational::from(5),
        ])
        .unwrap();
    assert_eq!(
        ray,
        vec![number::Rational::from(2), number::Rational::zero()]
    );

    let integral_ray = spec
        .rescale
        .unscale_integral_ray(&[
            number::Rational::new(1, 3).unwrap(),
            number::Rational::new(1, 2).unwrap(),
            number::Rational::zero(),
            number::Rational::from(5),
        ])
        .unwrap();
    assert_eq!(integral_ray, vec![2, 3]);
}

#[test]
fn coupled_three_pass_gcd_and_10_2_5_reduces_huge_ratios() {
    let cols = vec![
        raw::RawColumn::new("x1", raw::RawVarKind::Continuous, raw::RawBounds::free()),
        raw::RawColumn::new(
            "x2",
            raw::RawVarKind::Continuous,
            raw::RawBounds::new(Some(dec("2")), Some(dec("4"))),
        ),
    ];
    let rows = vec![
        raw::RawRow::equal(
            "r1",
            vec![(0, dec("10000")), (1, dec("0.0000000001"))],
            dec("10000.0000000002"),
        ),
        raw::RawRow::at_most("r2", vec![(0, dec("20000")), (1, dec("6"))], dec("20012")),
    ];
    let objs = vec![raw::RawObjective::minimize(
        "obj",
        vec![(0, dec("10000")), (1, dec("3"))],
    )];
    let model = raw::RawModel::new("coupled", cols, rows, objs).unwrap();
    let spec = scale::ExactScaler::exact().scale(&model, None).unwrap();

    for row in &spec.rows {
        for (_, coeff) in &row.terms {
            assert!(coeff.get().abs() <= domain::COEFFICIENT_LIMIT);
        }
    }
    let scaled_pt = spec
        .rescale
        .scale_primal(&[number::Rational::one(), number::Rational::from(2)])
        .unwrap();
    let r1 = spec.rows.first().unwrap();
    let act: number::Rational = r1
        .terms
        .iter()
        .map(|(c, coeff)| scaled_pt.get(*c).unwrap() * number::Rational::from(coeff.get()))
        .fold(number::Rational::zero(), |a, b| a + b);
    let (Some(lo), Some(hi)) = r1.range.bounds() else {
        panic!("expected equal row");
    };
    assert_eq!(act, number::Rational::from(lo));
    assert_eq!(lo, hi);
}

#[test]
fn compat_handles_lo_zero_plus_negative_up_while_exact_refuses() {
    let cols = vec![raw::RawColumn::new(
        "x",
        raw::RawVarKind::Continuous,
        raw::RawBounds::new(Some(dec("0")), Some(dec("-5"))),
    )];
    let model = raw::RawModel::new("quirk", cols, Vec::new(), Vec::new()).unwrap();

    assert!(matches!(
        scale::ExactScaler::exact().scale(&model, None),
        Err(scale::ScaleError::TriviallyInfeasible { ref column }) if column == "x"
    ));

    let compat_spec =
        scale::ExactScaler::new(scale::ScalePolicy::Compat(scale::CompatPolicy::standard()))
            .scale(&model, None)
            .unwrap();
    let c0 = compat_spec.columns.first().unwrap();
    assert_eq!(c0.lower_side, domain::Endpoint::Free);
    assert_eq!(c0.upper_side, domain::Endpoint::Finite(-5));
    assert_eq!(c0.bounds.lower(), -domain::BOUND_LIMIT);
    assert_eq!(c0.bounds.upper(), -5);
}

#[test]
fn snap_policy_and_abort_flag_work() {
    let cols = vec![raw::RawColumn::new(
        "x",
        raw::RawVarKind::Continuous,
        raw::RawBounds::new(Some(dec("0")), Some(dec("10"))),
    )];
    let rows = vec![raw::RawRow::at_most(
        "r",
        vec![(0, dec("1.000000000001"))],
        dec("5"),
    )];
    let model = raw::RawModel::new("snap", cols, rows, Vec::new()).unwrap();

    let snapped = scale::ExactScaler::new(scale::ScalePolicy::Snap)
        .with_snap_digits(scale::SnapDigits::new(6).unwrap())
        .scale(&model, None)
        .unwrap();
    assert_eq!(
        snapped.rows.first().unwrap().terms.first().unwrap().1.get(),
        1
    );

    let abort = AtomicBool::new(true);
    assert!(matches!(
        scale::ExactScaler::exact().scale(&model, Some(&abort)),
        Err(scale::ScaleError::Aborted)
    ));
    abort.store(false, Ordering::Release);
    assert!(
        scale::ExactScaler::exact()
            .scale(&model, Some(&abort))
            .is_ok()
    );
}

proptest! {
    #[test]
    fn proptest_exact_rescale_round_trip_preserves_primal_and_objective(
        a0 in -500_i64..=500,
        a1 in -500_i64..=500,
        denom in 1_u32..=4,
        sense_max in any::<bool>(),
        c0 in -200_i64..=200,
        c1 in -200_i64..=200,
        x0_num in 0_i64..=20,
        x1_num in 0_i64..=10,
    ) {
        prop_assume!(a0 != 0 || a1 != 0);
        let scale_pow = 10_i64.pow(denom);
        let dec_frac = |v: i64| decimal::Decimal::integer(v).shifted(-i32::try_from(denom).unwrap()).unwrap();
        let lo0 = dec_frac(0);
        let hi0 = dec_frac(20 * scale_pow + 3);
        let cols = vec![
            raw::RawColumn::new("x0", raw::RawVarKind::Continuous, raw::RawBounds::new(Some(lo0), Some(hi0))),
            raw::RawColumn::new("x1", raw::RawVarKind::Integer, raw::RawBounds::new(Some(decimal::Decimal::integer(0)), Some(decimal::Decimal::integer(10)))),
        ];
        let rhs_num = a0 * x0_num + a1 * x1_num * scale_pow;
        let rows = vec![raw::RawRow::equal(
            "eq",
            vec![(0, dec_frac(a0)), (1, dec_frac(a1))],
            decimal::Decimal::integer(rhs_num).shifted(-i32::try_from(denom * 2).unwrap()).unwrap(),
        )];
        let sense = if sense_max { raw::RawSense::Maximize } else { raw::RawSense::Minimize };
        let objs = vec![raw::RawObjective::new(
            "obj",
            sense,
            vec![(0, dec_frac(c0)), (1, dec_frac(c1))],
            dec_frac(17),
        )];
        let model = raw::RawModel::new("prop", cols, rows, objs).unwrap();
        let spec = scale::ExactScaler::exact().scale(&model, None).unwrap();

        let x0 = number::Rational::new(i128::from(x0_num), i128::from(scale_pow)).unwrap();
        let x1 = number::Rational::from(x1_num);
        let orig = vec![x0.clone(), x1.clone()];
        let scaled = spec.rescale.scale_primal(&orig).unwrap();
        prop_assert_eq!(spec.rescale.unscale_primal(&scaled).unwrap(), orig);

        let scaled_obj: number::Rational = spec
            .objectives
            .first()
            .unwrap()
            .terms
            .iter()
            .map(|(col, coeff)| scaled.get(*col).unwrap() * number::Rational::from(coeff.get()))
            .fold(number::Rational::zero(), |acc, t| acc + t);
        let unscaled_obj = spec.rescale.unscale_objective(0, &scaled_obj).unwrap();
        let direct_obj = number::Rational::from_decimal(&dec_frac(c0)) * &x0
            + number::Rational::from_decimal(&dec_frac(c1)) * &x1
            + number::Rational::from_decimal(&dec_frac(17));
        prop_assert_eq!(unscaled_obj, direct_obj);
    }
}

// Integer-column costs `1` and `1 + 10^-d` clear to the coprime pair `10^d, 10^d + 1`, which no
// row or column scaling can shrink: past 2^46 the objective is refused with that least value,
// whatever the continuous column beside them; below it the model scales.
#[test]
fn integer_columns_past_the_coefficient_limit_are_refused_at_their_least_value() {
    for digits in [12_u32, 13, 14, 15, 20] {
        let cols = vec![
            raw::RawColumn::new("x", raw::RawVarKind::Integer, raw::RawBounds::binary()),
            raw::RawColumn::new("y", raw::RawVarKind::Integer, raw::RawBounds::binary()),
            raw::RawColumn::new(
                "z",
                raw::RawVarKind::Continuous,
                raw::RawBounds::new(Some(dec("0")), Some(dec("4"))),
            ),
        ];
        let near_one = format!("1.{}1", "0".repeat(usize::try_from(digits - 1).unwrap()));
        let objs = vec![raw::RawObjective::minimize(
            "obj",
            vec![(0, dec("1")), (1, dec(&near_one)), (2, dec("0.5"))],
        )];
        let rows = vec![raw::RawRow::at_most(
            "r0",
            vec![(0, dec("1")), (1, dec("1")), (2, dec("1"))],
            dec("3"),
        )];
        let model = raw::RawModel::new("floor", cols, rows, objs).unwrap();
        let least = num_bigint::BigInt::from(10_u32).pow(digits) + 1_u32;

        let scaled = scale::ExactScaler::exact().scale(&model, None);

        if least <= num_bigint::BigInt::from(domain::COEFFICIENT_LIMIT) {
            assert!(scaled.is_ok(), "digits {digits}: {scaled:?}");
        } else {
            assert_eq!(
                scaled.err(),
                Some(scale::ScaleError::Unrepresentable {
                    what: "cost",
                    name: "obj".to_owned(),
                    value: least.to_string(),
                }),
                "digits {digits}"
            );
        }
    }
}

#[test]
fn handles_zero_rows_zero_columns_singletons_and_extreme_exponents() {
    // Model with a zero column, a singleton row, a vacuous empty row, and extreme decimal scales.
    let cols = vec![
        raw::RawColumn::new(
            "zero_col",
            raw::RawVarKind::Continuous,
            raw::RawBounds::free(),
        ),
        raw::RawColumn::new(
            "singleton",
            raw::RawVarKind::Continuous,
            raw::RawBounds::new(Some(dec("0")), Some(dec("100"))),
        ),
    ];
    let rows = vec![
        raw::RawRow::equal("empty_ok", vec![], dec("0")),
        raw::RawRow::at_most("single", vec![(1, dec("1e-10"))], dec("5e-10")),
    ];
    let objs = vec![raw::RawObjective::minimize("obj", vec![(1, dec("1e10"))])];
    let model = raw::RawModel::new("edge_scale", cols, rows, objs).unwrap();
    let spec = scale::ExactScaler::exact().scale(&model, None).unwrap();
    assert_eq!(spec.num_original_columns(), 2);
    assert!(spec.rows.first().unwrap().terms.is_empty());
    assert_eq!(spec.rows.first().unwrap().range, domain::Range::Equal(0));

    // Singleton with extreme spread on continuous column scales cleanly.
    let orig = vec![number::Rational::zero(), number::Rational::from(5)];
    let scaled = spec.rescale.scale_primal(&orig).unwrap();
    assert_eq!(spec.rescale.unscale_primal(&scaled).unwrap(), orig);

    // Vacuously infeasible empty row preserves Equal(1) range for downstream detection.
    let infeas_empty = raw::RawModel::new(
        "empty_infeas",
        vec![raw::RawColumn::new(
            "x",
            raw::RawVarKind::Continuous,
            raw::RawBounds::nonnegative(),
        )],
        vec![raw::RawRow::equal("r_infeas", vec![], dec("1"))],
        vec![],
    )
    .unwrap();
    let infeas_spec = scale::ExactScaler::exact()
        .scale(&infeas_empty, None)
        .unwrap();
    assert!(infeas_spec.rows.first().unwrap().terms.is_empty());
    assert_eq!(
        infeas_spec.rows.first().unwrap().range,
        domain::Range::Equal(1)
    );
}

#[test]
fn unit_scale_fast_path_handles_exponents_maximize_and_overflow_coupled_scaling() {
    // 1. Unit-scale integer columns with Maximize objective and integer row bounds.
    let cols = vec![
        raw::RawColumn::new("x", raw::RawVarKind::Integer, raw::RawBounds::binary()),
        raw::RawColumn::new(
            "y",
            raw::RawVarKind::Continuous,
            raw::RawBounds::new(Some(dec("0")), Some(dec("10"))),
        ),
    ];
    let rows = vec![
        raw::RawRow::between(
            "r_int",
            vec![(0, dec("3")), (1, dec("-2"))],
            dec("1"),
            dec("7"),
        )
        .unwrap(),
        // Negative row exponent with integer terms MUST fall back to GcdPolicy::Always.
        raw::RawRow::equal("r_neg_exp", vec![(0, dec("2")), (1, dec("4"))], dec("1.5")),
        // Negative term exponent falls back to rational path and clears denominator.
        raw::RawRow::at_most("r_term_neg", vec![(0, dec("1.5")), (1, dec("2"))], dec("5")),
    ];
    let objs = vec![
        raw::RawObjective::maximize("obj_max", vec![(0, dec("4")), (1, dec("6"))]),
        raw::RawObjective::minimize("obj_min_big", vec![(0, dec("1")), (1, dec("1e39"))]),
    ];
    let model = raw::RawModel::new("unit_fast", cols, rows, objs).unwrap();

    // Verify lazy incidence starts empty and builds exact (row/obj, term_pos) order on demand.
    let col_state = scale::exact::scale_columns(
        &model,
        scale::CompatPolicy {
            zero_lower_neg_upper: scale::ZeroLowerNegUpper::Strict,
        },
        None,
    )
    .unwrap();
    let mut matrix = scale::exact::build_integer_matrix(&model, &col_state, None).unwrap();
    assert!(matrix.col_rows.is_empty());
    assert!(matrix.col_objs.is_empty());
    assert_eq!(
        matrix.rows.first().unwrap().gcd,
        scale::exact::GcdPolicy::OnOverflow
    );
    assert_eq!(
        matrix.rows.get(1).unwrap().gcd,
        scale::exact::GcdPolicy::Always
    );
    assert_eq!(
        matrix.rows.get(2).unwrap().gcd,
        scale::exact::GcdPolicy::Always
    );
    assert_eq!(
        matrix.objs.first().unwrap().gcd,
        scale::exact::GcdPolicy::OnOverflow
    );
    assert_eq!(
        matrix.objs.first().unwrap().terms,
        vec![
            (0, num_bigint::BigInt::from(-4)),
            (1, num_bigint::BigInt::from(-6))
        ]
    );
    assert_eq!(
        matrix.objs.get(1).unwrap().gcd,
        scale::exact::GcdPolicy::OnOverflow
    );
    assert_eq!(
        matrix.objs.get(1).unwrap().terms.get(1).unwrap().1,
        num_bigint::BigInt::from(10_u32).pow(39)
    );

    scale::exact::ensure_column_incidence(&mut matrix, model.columns.len()).unwrap();
    assert_eq!(
        matrix.col_rows.first().unwrap(),
        &vec![(0, 0), (1, 0), (2, 0)]
    );
    assert_eq!(
        matrix.col_rows.get(1).unwrap(),
        &vec![(0, 1), (1, 1), (2, 1)]
    );
    assert_eq!(matrix.col_objs.first().unwrap(), &vec![(0, 0), (1, 0)]);
    assert_eq!(matrix.col_objs.get(1).unwrap(), &vec![(0, 1), (1, 1)]);

    // 2. Unit-scale integer row with overflowing coefficient reduces via GCD & triggers coupled scaling.
    let overflow_cols = vec![
        raw::RawColumn::new("x", raw::RawVarKind::Continuous, raw::RawBounds::free()),
        raw::RawColumn::new(
            "y",
            raw::RawVarKind::Continuous,
            raw::RawBounds::new(Some(dec("0")), Some(dec("10"))),
        ),
    ];
    let big_coeff = "100000000000000000000"; // 1e20 > 2^46
    let overflow_rows = vec![
        raw::RawRow::equal(
            "r_over",
            vec![(0, dec(big_coeff)), (1, dec("2"))],
            dec("100000000000000000002"),
        ),
        raw::RawRow::equal(
            "r_gcd",
            vec![
                (0, dec("200000000000000000000")),
                (1, dec("400000000000000000000")),
            ],
            dec("600000000000000000000"),
        ),
    ];
    let overflow_objs = vec![raw::RawObjective::maximize(
        "obj_over",
        vec![(0, dec(big_coeff)), (1, dec("3"))],
    )];
    let overflow_model =
        raw::RawModel::new("unit_overflow", overflow_cols, overflow_rows, overflow_objs).unwrap();
    let spec = scale::ExactScaler::exact()
        .scale(&overflow_model, None)
        .unwrap();
    // Maximize sign preserved on objective terms and rescale round-trip exact.
    let orig = vec![number::Rational::one(), number::Rational::from(2)];
    let scaled_pt = spec.rescale.scale_primal(&orig).unwrap();
    let obj_val: number::Rational = spec
        .objectives
        .first()
        .unwrap()
        .terms
        .iter()
        .map(|(c, coeff)| scaled_pt.get(*c).unwrap() * number::Rational::from(coeff.get()))
        .fold(number::Rational::zero(), |acc, t| acc + t);
    assert_eq!(
        spec.rescale.unscale_objective(0, &obj_val).unwrap(),
        number::Rational::from(100000000000000000006_i128)
    );
    // Negative row exponent with exact unit terms reduces cleanly via full ExactScaler::scale.
    let neg_exp_model = raw::RawModel::new(
        "neg_exp_gcd",
        vec![
            raw::RawColumn::new("x", raw::RawVarKind::Integer, raw::RawBounds::binary()),
            raw::RawColumn::new("y", raw::RawVarKind::Integer, raw::RawBounds::binary()),
        ],
        vec![raw::RawRow::equal(
            "r",
            vec![(0, dec("2")), (1, dec("4"))],
            dec("1.5"),
        )],
        vec![raw::RawObjective::maximize("obj", vec![(0, dec("5"))])],
    )
    .unwrap();
    let neg_spec = scale::ExactScaler::exact()
        .scale(&neg_exp_model, None)
        .unwrap();
    assert_eq!(
        neg_spec
            .rows
            .first()
            .unwrap()
            .terms
            .first()
            .unwrap()
            .1
            .get(),
        4
    );
    assert_eq!(
        neg_spec.rows.first().unwrap().terms.get(1).unwrap().1.get(),
        8
    );
    assert_eq!(
        neg_spec.rows.first().unwrap().range,
        domain::Range::Equal(3)
    );
    assert_eq!(
        neg_spec
            .objectives
            .first()
            .unwrap()
            .terms
            .first()
            .unwrap()
            .1
            .get(),
        -5
    );
}

fn ref_scale_columns(model: &raw::RawModel) -> scale::exact::ColumnScalingState {
    use num_traits::One as _;

    let entries = model
        .columns
        .iter()
        .map(|col| {
            let lo_rat = col.bounds.lower().map(number::Rational::from_decimal);
            let hi_rat = col.bounds.upper().map(number::Rational::from_decimal);
            let (col_scale, lower, upper) = match col.kind {
                raw::RawVarKind::Integer => (
                    num_bigint::BigInt::one(),
                    lo_rat.as_ref().map(number::Rational::ceil_bigint),
                    hi_rat.as_ref().map(number::Rational::floor_bigint),
                ),
                raw::RawVarKind::Continuous => {
                    let mut lcm = num_bigint::BigInt::one();
                    for side in [&lo_rat, &hi_rat].into_iter().flatten() {
                        let big = side.to_big_rational();
                        if !big.denom().is_one() {
                            lcm = milp_exact::integer::lcm_bigint(&lcm, big.denom());
                        }
                    }
                    let scale_rat = num_rational::BigRational::from_integer(lcm.clone());
                    let lo = lo_rat.map(|r| (r.into_big_rational() * &scale_rat).to_integer());
                    let hi = hi_rat.map(|r| (r.into_big_rational() * &scale_rat).to_integer());
                    (lcm, lo, hi)
                }
            };
            scale::exact::ColumnScalingEntry {
                scale: col_scale,
                lower,
                upper,
                kind: col.kind,
                name: col.name.clone(),
            }
        })
        .collect();
    scale::exact::ColumnScalingState { entries }
}

fn ref_build_matrix(
    model: &raw::RawModel,
    cols: &scale::exact::ColumnScalingState,
) -> scale::exact::MatrixScalingState {
    use num_traits::{One as _, Zero as _};

    let scale_terms =
        |terms: &[(usize, decimal::Decimal)], negate: bool, lcm: &mut num_bigint::BigInt| {
            terms
                .iter()
                .filter(|(_, d)| !d.is_zero())
                .map(|(c, d)| {
                    let mut r = number::Rational::from_decimal(d).into_big_rational()
                        / &cols.entries.get(*c).unwrap().scale;
                    if negate {
                        r = -r;
                    }
                    if !r.denom().is_one() {
                        *lcm = milp_exact::integer::lcm_bigint(lcm, r.denom());
                    }
                    (*c, r)
                })
                .collect::<Vec<_>>()
        };

    let rows = model
        .rows
        .iter()
        .map(|row| {
            let mut lcm = num_bigint::BigInt::one();
            let rat_terms = scale_terms(&row.terms, false, &mut lcm);
            let lo_rat = row
                .lower
                .as_ref()
                .map(|d| number::Rational::from_decimal(d).into_big_rational());
            let hi_rat = row
                .upper
                .as_ref()
                .map(|d| number::Rational::from_decimal(d).into_big_rational());
            for side in [&lo_rat, &hi_rat].into_iter().flatten() {
                if !side.denom().is_one() {
                    lcm = milp_exact::integer::lcm_bigint(&lcm, side.denom());
                }
            }
            let is_unit = lcm.is_one();
            let lcm_rat = (!is_unit).then(|| num_rational::BigRational::from_integer(lcm));
            let val = |r: num_rational::BigRational| match &lcm_rat {
                None => r.into_raw().0,
                Some(s) => (r * s).to_integer(),
            };
            let terms = rat_terms
                .into_iter()
                .filter_map(|(c, r)| {
                    let v = val(r);
                    (!v.is_zero()).then_some((c, v))
                })
                .collect();
            let shape = match (lo_rat.map(val), hi_rat.map(val)) {
                (Some(l), Some(h)) if l == h => scale::exact::RowShape::Equal(l),
                (Some(l), Some(h)) => scale::exact::RowShape::Between { lower: l, upper: h },
                (Some(l), None) => scale::exact::RowShape::AtLeast(l),
                (None, Some(h)) => scale::exact::RowShape::AtMost(h),
                (None, None) => panic!("infinite row"),
            };
            scale::exact::RowScalingEntry {
                terms,
                shape,
                gcd: if is_unit {
                    scale::exact::GcdPolicy::OnOverflow
                } else {
                    scale::exact::GcdPolicy::Always
                },
            }
        })
        .collect();

    let objs = model
        .objectives
        .iter()
        .map(|obj| {
            let mut lcm = num_bigint::BigInt::one();
            let is_max = obj.sense == raw::RawSense::Maximize;
            let rat_terms = scale_terms(&obj.terms, is_max, &mut lcm);
            let is_unit = lcm.is_one();
            let lcm_rat = (!is_unit).then(|| num_rational::BigRational::from_integer(lcm.clone()));
            let terms = rat_terms
                .into_iter()
                .filter_map(|(c, r)| {
                    let v = match &lcm_rat {
                        None => r.into_raw().0,
                        Some(s) => (r * s).to_integer(),
                    };
                    (!v.is_zero()).then_some((c, v))
                })
                .collect();
            scale::exact::ObjectiveScalingEntry {
                terms,
                mul: lcm,
                div: num_bigint::BigInt::one(),
                gcd: if is_unit {
                    scale::exact::GcdPolicy::OnOverflow
                } else {
                    scale::exact::GcdPolicy::Always
                },
            }
        })
        .collect();

    scale::exact::MatrixScalingState {
        rows,
        objs,
        col_rows: Vec::new(),
        col_objs: Vec::new(),
    }
}

fn assert_row_shape_eq(a: &scale::exact::RowShape, b: &scale::exact::RowShape) {
    match (a, b) {
        (scale::exact::RowShape::Equal(x), scale::exact::RowShape::Equal(y))
        | (scale::exact::RowShape::AtLeast(x), scale::exact::RowShape::AtLeast(y))
        | (scale::exact::RowShape::AtMost(x), scale::exact::RowShape::AtMost(y)) => {
            assert_eq!(x, y)
        }
        (
            scale::exact::RowShape::Between {
                lower: l1,
                upper: h1,
            },
            scale::exact::RowShape::Between {
                lower: l2,
                upper: h2,
            },
        ) => {
            assert_eq!(l1, l2);
            assert_eq!(h1, h2);
        }
        _ => panic!("row shape mismatch"),
    }
}

#[test]
fn fast_exact_scaling_matches_big_rational_reference_across_scales_and_boundaries() {
    let strict = scale::CompatPolicy {
        zero_lower_neg_upper: scale::ZeroLowerNegUpper::Strict,
    };
    let i128_min_str = i128::MIN.to_string();
    let i128_max_str = i128::MAX.to_string();
    let cols = vec![
        // Identity scale (1).
        raw::RawColumn::new("id", raw::RawVarKind::Continuous, raw::RawBounds::free()),
        // Power-of-2 column scale (4) via 0.25.
        raw::RawColumn::new(
            "pow2",
            raw::RawVarKind::Continuous,
            raw::RawBounds::new(Some(dec("-0.25")), Some(dec("1.5"))),
        ),
        // Non-power-of-2 / 4-decimal scale (10000) via 0.0001 and 0.1234.
        raw::RawColumn::new(
            "dec4",
            raw::RawVarKind::Continuous,
            raw::RawBounds::new(Some(dec("0.0001")), Some(dec("0.1234"))),
        ),
        // Large scale forcing u128/i128 LCM overflow fallback.
        raw::RawColumn::new(
            "huge_scale",
            raw::RawVarKind::Continuous,
            raw::RawBounds::new(Some(dec("1e-25")), Some(dec("1e-20"))),
        ),
        // Negative/positive i128 boundary integer column.
        raw::RawColumn::new(
            "i128_bound",
            raw::RawVarKind::Integer,
            raw::RawBounds::new(Some(dec(&i128_min_str)), Some(dec(&i128_max_str))),
        ),
        // Coprime cancellation: col scale = 8 (from 0.125), coeff = 0.25 => 1/32, coeff = 8 => 1.
        raw::RawColumn::new(
            "cancel",
            raw::RawVarKind::Continuous,
            raw::RawBounds::new(Some(dec("0.125")), Some(dec("2"))),
        ),
        // Scale > u128::MAX via 1e-40.
        raw::RawColumn::new(
            "over_u128",
            raw::RawVarKind::Continuous,
            raw::RawBounds::new(Some(dec("0")), Some(dec("1e-40"))),
        ),
    ];

    let rows = vec![
        raw::RawRow::equal(
            "identity_and_dec4",
            vec![
                (0, dec("0")),
                (0, dec("1.2345")),
                (1, dec("-0.5")),
                (2, dec("2.5")),
                (5, dec("8")),
            ],
            dec("3.75"),
        ),
        // Exact cancellation yielding unit LCM and GcdPolicy::OnOverflow.
        raw::RawRow::at_most(
            "exact_cancel_unit",
            vec![(1, dec("4")), (5, dec("-8")), (2, dec("10000"))],
            dec("7"),
        ),
        // Negative/positive i128 boundary terms with Maximize/Minimize parity.
        raw::RawRow::between(
            "i128_edges",
            vec![(0, dec(&i128_min_str)), (4, dec(&i128_max_str))],
            dec("-10.5"),
            dec("10.25"),
        )
        .unwrap(),
        // Forces BigInt fallback via > u128::MAX column scale and huge negative exponent.
        raw::RawRow::at_least(
            "big_fallback",
            vec![(3, dec("-1.5")), (6, dec("3e-5")), (1, dec("0.0002"))],
            dec("-0.125"),
        ),
    ];

    let objs = vec![
        raw::RawObjective::minimize(
            "min_mixed",
            vec![
                (0, dec("0.2")),
                (1, dec("-0.5")),
                (2, dec("1.25")),
                (5, dec("8")),
            ],
        ),
        raw::RawObjective::maximize(
            "max_cancel",
            vec![(1, dec("4")), (5, dec("-16")), (0, dec("-3"))],
        ),
        raw::RawObjective::maximize(
            "max_i128_min",
            vec![(0, dec(&i128_min_str)), (3, dec("0.5")), (6, dec("7"))],
        ),
    ];

    let model = raw::RawModel::new("exact_ref_eq", cols, rows, objs).unwrap();
    let got_cols = scale::exact::scale_columns(&model, strict, None).unwrap();
    let ref_cols = ref_scale_columns(&model);
    assert_eq!(got_cols.entries.len(), ref_cols.entries.len());
    for (g, r) in got_cols.entries.iter().zip(&ref_cols.entries) {
        assert_eq!(g.scale, r.scale, "col scale {}", g.name);
        assert_eq!(g.lower, r.lower, "col lower {}", g.name);
        assert_eq!(g.upper, r.upper, "col upper {}", g.name);
    }

    let got_mat = scale::exact::build_integer_matrix(&model, &got_cols, None).unwrap();
    let ref_mat = ref_build_matrix(&model, &ref_cols);
    assert_eq!(got_mat.rows.len(), ref_mat.rows.len());
    for (i, (g, r)) in got_mat.rows.iter().zip(&ref_mat.rows).enumerate() {
        assert_eq!(g.terms, r.terms, "row {i} terms");
        assert_row_shape_eq(&g.shape, &r.shape);
        assert_eq!(g.gcd, r.gcd, "row {i} gcd policy");
    }
    assert_eq!(got_mat.objs.len(), ref_mat.objs.len());
    for (i, (g, r)) in got_mat.objs.iter().zip(&ref_mat.objs).enumerate() {
        assert_eq!(g.terms, r.terms, "obj {i} terms");
        assert_eq!(g.mul, r.mul, "obj {i} mul");
        assert_eq!(g.div, r.div, "obj {i} div");
        assert_eq!(g.gcd, r.gcd, "obj {i} gcd policy");
    }

    // Verify exact column-out-of-range error still triggers cleanly through the fallback path.
    let bad_row = raw::RawRow::equal("bad", vec![(99, dec("1.5"))], dec("2"));
    let bad_model = raw::RawModel {
        name: "bad_col".to_owned(),
        columns: model.columns.clone(),
        rows: vec![bad_row],
        objectives: Vec::new(),
    };
    assert!(matches!(
        scale::exact::build_integer_matrix(&bad_model, &got_cols, None),
        Err(scale::ScaleError::InvalidModel(
            raw::RawError::ColumnOutOfRange { column: 99, .. }
        ))
    ));
}
