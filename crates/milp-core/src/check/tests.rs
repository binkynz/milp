//! Unit tests for exact rational checking over `RawModel` and canonical `Problem` IR
//! (including linear, indicator, cardinality constraints, and rescaled models).

use milp_exact::{decimal, number};

use crate::problem::{builder, column, constraint, objective, scalar};
use crate::{check, domain, raw};

fn dec(s: &str) -> decimal::Decimal {
    s.parse().unwrap()
}

#[test]
fn catches_tiny_1e_minus_12_bound_row_and_integrality_violations() {
    let cols = vec![
        raw::RawColumn::new(
            "x",
            raw::RawVarKind::Continuous,
            raw::RawBounds::nonnegative(),
        ),
        raw::RawColumn::new("y", raw::RawVarKind::Integer, raw::RawBounds::binary()),
    ];
    let rows = vec![raw::RawRow::at_most(
        "cap",
        vec![(0, dec("1")), (1, dec("1"))],
        dec("2"),
    )];
    let objs = vec![
        raw::RawObjective::new(
            "primary",
            raw::RawSense::Minimize,
            vec![(0, dec("3")), (1, dec("5"))],
            dec("10"),
        ),
        raw::RawObjective::new(
            "secondary",
            raw::RawSense::Maximize,
            vec![(0, dec("-1")), (1, dec("2"))],
            dec("0.5"),
        ),
    ];
    let model = raw::RawModel::new("tiny", cols, rows, objs).unwrap();

    let eps = number::Rational::new(1, 1_000_000_000_000).unwrap();

    // Exact feasible point (1, 1): primary = 18, secondary = 1.5.
    let feasible = vec![number::Rational::one(), number::Rational::one()];
    let vals = check::check_raw(&model, &feasible, check::CheckMode::Integral).unwrap();
    assert_eq!(
        vals,
        vec![
            number::Rational::from(18),
            number::Rational::new(3, 2).unwrap()
        ]
    );

    // 1e-12 below column lower bound.
    let low_x = vec![eps.negated(), number::Rational::one()];
    assert!(matches!(
        check::check_raw(&model, &low_x, check::CheckMode::Integral),
        Err(check::Violation::ColumnLower(m)) if m.column == 0
    ));

    // 1e-12 above row upper limit.
    let over_row = vec![number::Rational::one() + &eps, number::Rational::one()];
    assert!(matches!(
        check::check_raw(&model, &over_row, check::CheckMode::Integral),
        Err(check::Violation::RowUpper(m)) if m.row == 0
    ));

    // 1e-12 fractional integer variable: fails Integral, passes Relaxed.
    let frac_y = vec![number::Rational::zero(), number::Rational::one() - &eps];
    assert!(matches!(
        check::check_raw(&model, &frac_y, check::CheckMode::Integral),
        Err(check::Violation::Integrality(m)) if m.column == 1
    ));
    assert!(check::check_raw(&model, &frac_y, check::CheckMode::Relaxed).is_ok());
}

#[test]
fn verifies_multi_level_problem_objectives_and_catches_violations() {
    let mut b = builder::Builder::new();
    let x0 = b
        .sided(
            column::Column::sided(
                column::Side::Finite(0),
                column::Side::Finite(5),
                column::Integrality::Integer,
            )
            .unwrap(),
        )
        .unwrap();
    let x1 = b
        .sided(
            column::Column::sided(
                column::Side::Finite(0),
                column::Side::Finite(5),
                column::Integrality::Continuous,
            )
            .unwrap(),
        )
        .unwrap();
    b.add_linear(
        vec![(x0, 2), (x1, 1)],
        scalar::LinearRange::ge(3),
        constraint::Origin::Model(constraint::Tag::new(0)),
    )
    .unwrap();
    let o0 = b.objective(vec![(x0, 1), (x1, 2)]).unwrap();
    let o1 = b.objective(vec![(x0, -1), (x1, 4)]).unwrap();
    b.level(objective::Level::new(
        o0,
        7,
        Some(1),
        objective::HoldRule::Exact,
        None,
        objective::Position::Earlier,
    ))
    .unwrap();
    b.level(objective::Level::new(
        o1,
        -2,
        None,
        objective::HoldRule::Exact,
        None,
        objective::Position::Last,
    ))
    .unwrap();
    let problem = b.build().unwrap();

    let point = vec![number::Rational::from(1), number::Rational::from(1)];
    let vals = check::check_problem(&problem, &point, check::CheckMode::Integral).unwrap();
    assert_eq!(
        vals,
        vec![number::Rational::from(10), number::Rational::from(1)]
    );

    let eps = number::Rational::new(1, 1_000_000_000_000).unwrap();
    let bad = vec![number::Rational::from(1), number::Rational::from(1) - &eps];
    assert!(matches!(
        check::check_problem(&problem, &bad, check::CheckMode::Integral),
        Err(check::Violation::RowLower(m)) if m.row == 0
    ));

    let frac = vec![number::Rational::from(1) + &eps, number::Rational::from(1)];
    assert!(matches!(
        check::check_problem(&problem, &frac, check::CheckMode::Integral),
        Err(check::Violation::Integrality(m)) if m.column == 0
    ));
    assert!(check::check_problem(&problem, &frac, check::CheckMode::Relaxed).is_ok());
}

#[test]
fn verifies_native_indicator_zero_one_modes_and_cardinality_constraints() {
    let mut b = builder::Builder::new();
    let z_one = b.add_binary().unwrap();
    let z_zero = b.add_binary().unwrap();
    let x = b.add_integer(0, 10).unwrap();
    let k0 = b.add_binary().unwrap();
    let k1 = b.add_binary().unwrap();
    let k2 = b.add_binary().unwrap();
    let tag = constraint::Origin::Model(constraint::Tag::new(0));

    // ActiveOn::One with Iff: z_one == 1 <=> x <= 4.
    b.add_indicator(
        z_one,
        constraint::ActiveOn::One,
        constraint::IndicatorMode::Iff,
        vec![(x, 1)],
        scalar::LinearRange::le(4),
        tag,
    )
    .unwrap();
    // ActiveOn::Zero with If: z_zero == 0 => x >= 2.
    b.add_indicator(
        z_zero,
        constraint::ActiveOn::Zero,
        constraint::IndicatorMode::If,
        vec![(x, 1)],
        scalar::LinearRange::ge(2),
        tag,
    )
    .unwrap();
    // Cardinality: k0 + k1 + k2 == 2.
    b.add_cardinality(
        vec![k0, k1, k2],
        constraint::CardinalitySense::Equal,
        2,
        tag,
    )
    .unwrap();

    let o0 = b.objective(vec![(x, 1)]).unwrap();
    b.level(objective::Level::new(
        o0,
        0,
        None,
        objective::HoldRule::Exact,
        None,
        objective::Position::Last,
    ))
    .unwrap();
    let problem = b.build().unwrap();

    // Valid: z_one=1 (x=3<=4 holds), z_zero=0 (x=3>=2 holds), card sum = 2.
    let ok_pt = vec![
        number::Rational::one(),
        number::Rational::zero(),
        number::Rational::from(3),
        number::Rational::one(),
        number::Rational::one(),
        number::Rational::zero(),
    ];
    assert_eq!(
        check::check_problem(&problem, &ok_pt, check::CheckMode::Integral),
        Ok(vec![number::Rational::from(3)])
    );

    // Violate Iff backward: z_one = 0 yet x = 3 <= 4 holds.
    let iff_bad = vec![
        number::Rational::zero(),
        number::Rational::one(),
        number::Rational::from(3),
        number::Rational::one(),
        number::Rational::one(),
        number::Rational::zero(),
    ];
    assert!(matches!(
        check::check_problem(&problem, &iff_bad, check::CheckMode::Integral),
        Err(check::Violation::Indicator(m)) if m.constraint == 0 && !m.active
    ));

    // Violate ActiveOn::Zero forward: z_zero = 0 yet x = 1 < 2 (and z_one = 1 ok).
    let zero_ind_bad = vec![
        number::Rational::one(),
        number::Rational::zero(),
        number::Rational::one(),
        number::Rational::one(),
        number::Rational::one(),
        number::Rational::zero(),
    ];
    assert!(matches!(
        check::check_problem(&problem, &zero_ind_bad, check::CheckMode::Integral),
        Err(check::Violation::Indicator(m)) if m.constraint == 1 && m.active
    ));

    // Violate cardinality equality: sum = 1 != 2.
    let card_bad = vec![
        number::Rational::one(),
        number::Rational::zero(),
        number::Rational::from(3),
        number::Rational::one(),
        number::Rational::zero(),
        number::Rational::zero(),
    ];
    assert!(matches!(
        check::check_problem(&problem, &card_bad, check::CheckMode::Integral),
        Err(check::Violation::Cardinality(m)) if m.constraint == 2 && m.rhs == 2
    ));
}

#[test]
fn handles_free_sides_empty_rows_crossed_bounds_only_if_and_cardinality_senses() {
    let mut b = builder::Builder::new();
    let free_x = b
        .sided(
            column::Column::sided(
                column::Side::Free,
                column::Side::Free,
                column::Integrality::Continuous,
            )
            .unwrap(),
        )
        .unwrap();
    let z = b.add_binary().unwrap();
    let k0 = b.add_binary().unwrap();
    let k1 = b.add_binary().unwrap();
    let tag = constraint::Origin::Model(constraint::Tag::new(0));

    // Empty row 0 <= 0 (always feasible) and indicator OnlyIf: (free_x >= 5) => (z == 1).
    b.add_linear(vec![], scalar::LinearRange::le(0), tag)
        .unwrap();
    b.add_indicator(
        z,
        constraint::ActiveOn::One,
        constraint::IndicatorMode::OnlyIf,
        vec![(free_x, 1)],
        scalar::LinearRange::ge(5),
        tag,
    )
    .unwrap();
    b.add_cardinality(vec![k0, k1], constraint::CardinalitySense::AtMost, 1, tag)
        .unwrap();
    b.add_cardinality(vec![k0, k1], constraint::CardinalitySense::AtLeast, 1, tag)
        .unwrap();
    let o0 = b.objective(vec![(free_x, 1)]).unwrap();
    b.level(objective::Level::new(
        o0,
        0,
        None,
        objective::HoldRule::Exact,
        None,
        objective::Position::Last,
    ))
    .unwrap();
    let prob = b.build().unwrap();

    // Valid: free_x = -1_000_000_000, z = 0 (payload -1e9 < 5 is false, OnlyIf holds), k0+k1 = 1.
    let ok = vec![
        number::Rational::from(-1_000_000_000_i64),
        number::Rational::zero(),
        number::Rational::one(),
        number::Rational::zero(),
    ];
    assert!(check::check_problem(&prob, &ok, check::CheckMode::Integral).is_ok());

    // Violate OnlyIf: free_x = 5 satisfies payload while z = 0 is inactive.
    let bad_only_if = vec![
        number::Rational::from(5),
        number::Rational::zero(),
        number::Rational::one(),
        number::Rational::zero(),
    ];
    assert!(matches!(
        check::check_problem(&prob, &bad_only_if, check::CheckMode::Integral),
        Err(check::Violation::Indicator(m)) if m.mode == constraint::IndicatorMode::OnlyIf
    ));

    // Violate AtMost cardinality (sum = 2 > 1).
    let bad_at_most = vec![
        number::Rational::zero(),
        number::Rational::zero(),
        number::Rational::one(),
        number::Rational::one(),
    ];
    assert!(matches!(
        check::check_problem(&prob, &bad_at_most, check::CheckMode::Integral),
        Err(check::Violation::Cardinality(m)) if m.sense == constraint::CardinalitySense::AtMost
    ));

    // Violate AtLeast cardinality (sum = 0 < 1).
    let bad_at_least = vec![
        number::Rational::zero(),
        number::Rational::zero(),
        number::Rational::zero(),
        number::Rational::zero(),
    ];
    assert!(matches!(
        check::check_problem(&prob, &bad_at_least, check::CheckMode::Integral),
        Err(check::Violation::Cardinality(m)) if m.sense == constraint::CardinalitySense::AtLeast
    ));

    // Empty infeasible row in raw model and crossed bounds.
    let raw_cols = vec![raw::RawColumn::new(
        "x",
        raw::RawVarKind::Continuous,
        raw::RawBounds::new(Some(dec("5")), Some(dec("2"))),
    )];
    let raw_crossed = raw::RawModel::new("crossed", raw_cols, vec![], vec![]).unwrap();
    assert!(matches!(
        check::check_raw(
            &raw_crossed,
            &[number::Rational::from(3)],
            check::CheckMode::Relaxed
        ),
        Err(check::Violation::ColumnLower(_))
    ));

    let raw_empty_infeas = raw::RawModel::new(
        "empty_infeas",
        vec![raw::RawColumn::new(
            "x",
            raw::RawVarKind::Continuous,
            raw::RawBounds::free(),
        )],
        vec![raw::RawRow::at_least("r", vec![], dec("1"))],
        vec![],
    )
    .unwrap();
    assert!(matches!(
        check::check_raw(
            &raw_empty_infeas,
            &[number::Rational::zero()],
            check::CheckMode::Relaxed
        ),
        Err(check::Violation::RowLower(_))
    ));

    // Wide rational candidate exercises check_raw_scaled_bigint with extreme decimal scales.
    let wide_val = number::Rational::from_bigint_parts(
        (num_bigint::BigInt::from(1) << 140_u32) + 1_u32,
        num_bigint::BigInt::from(1) << 140_u32,
    )
    .unwrap();
    let extreme_model = raw::RawModel::new(
        "extreme",
        vec![raw::RawColumn::new(
            "x",
            raw::RawVarKind::Continuous,
            raw::RawBounds::free(),
        )],
        vec![
            raw::RawRow::at_least("lo", vec![(0, dec("1e-20"))], dec("1e-20")),
            raw::RawRow::at_most("hi", vec![(0, dec("1e20"))], dec("2e20")),
        ],
        vec![raw::RawObjective::new(
            "obj",
            raw::RawSense::Minimize,
            vec![(0, dec("1e-20"))],
            dec("3"),
        )],
    )
    .unwrap();
    let vals = check::check_raw(
        &extreme_model,
        std::slice::from_ref(&wide_val),
        check::CheckMode::Relaxed,
    )
    .unwrap();
    assert_eq!(
        vals,
        vec![number::Rational::from(3) + wide_val * number::Rational::from_decimal(&dec("1e-20"))]
    );
}

#[test]
fn check_problem_original_unscales_reordered_multi_objective_levels() {
    use crate::scale;

    let mut b = builder::Builder::new();
    let x = b.add_integer(0, 10).unwrap();
    // Objective 0: x (Minimize, sigma = 2, const = 10)
    let o0 = b.objective(vec![(x, 1)]).unwrap();
    // Objective 1: -x (Maximize, sigma = 5, const = 100)
    let o1 = b.objective(vec![(x, -1)]).unwrap();
    // Reorder: level 0 optimizes o1, level 1 optimizes o0.
    b.level(objective::Level::new(
        o1,
        0,
        None,
        objective::HoldRule::Exact,
        None,
        objective::Position::Earlier,
    ))
    .unwrap();
    b.level(objective::Level::new(
        o0,
        0,
        None,
        objective::HoldRule::Exact,
        None,
        objective::Position::Last,
    ))
    .unwrap();
    let rescale = scale::Rescale::new(
        vec![number::Rational::one()],
        vec![
            scale::ObjectiveRescale::new(
                raw::RawSense::Minimize,
                number::Rational::from(2),
                number::Rational::from(10),
            ),
            scale::ObjectiveRescale::new(
                raw::RawSense::Maximize,
                number::Rational::from(5),
                number::Rational::from(100),
            ),
        ],
    );
    let prob = b.build().unwrap().with_rescale(rescale);

    // At x = 10: scaled o1 = -10 => unscaled = -(-10/5) + 100 = 102;
    //            scaled o0 = 10  => unscaled = (10/2) + 10 = 15.
    let vals = check::check_problem_original(
        &prob,
        &[number::Rational::from(10)],
        check::CheckMode::Integral,
    )
    .unwrap();
    assert_eq!(
        vals,
        vec![number::Rational::from(102), number::Rational::from(15)]
    );
}

#[test]
fn builder_rescale_indexes_by_objective_id_and_rejects_conflicts() {
    // Unused ObjectiveId(0), Maximize level referencing ObjectiveId(1).
    let mut b = builder::Builder::new();
    let x = b.add_integer(0, 10).unwrap();
    let _unused = b.objective(vec![(x, 1)]).unwrap();
    b.add_level(
        objective::Sense::Maximize,
        vec![(x, 1)],
        10,
        objective::HoldRule::Exact,
    )
    .unwrap();
    let prob = b.build().unwrap();
    let vals = check::check_problem_original(
        &prob,
        &[number::Rational::from(3)],
        check::CheckMode::Integral,
    )
    .unwrap();
    assert_eq!(vals, vec![number::Rational::from(13)]);

    // Two levels referencing the same ObjectiveId with conflicting sense/offset are rejected.
    let mut conflict = builder::Builder::new();
    let y = conflict.add_integer(0, 10).unwrap();
    let o0 = conflict.objective(vec![(y, 1)]).unwrap();
    conflict
        .level(objective::Level::new(
            o0,
            0,
            None,
            objective::HoldRule::Exact,
            None,
            objective::Position::Earlier,
        ))
        .unwrap();
    conflict
        .level(objective::Level::new(
            o0,
            5,
            None,
            objective::HoldRule::Exact,
            None,
            objective::Position::Last,
        ))
        .unwrap();
    // Force needs_rescale = true via a fractional continuous column bound.
    let _c = conflict
        .add_var(
            scalar::Bounds::between(
                number::Rational::new(1, 2).unwrap(),
                number::Rational::from(2),
            )
            .unwrap(),
            column::Integrality::Continuous,
        )
        .unwrap();
    assert!(matches!(
        conflict.build(),
        Err(builder::Error::InvalidLevel { .. })
    ));
}

#[test]
fn check_problem_original_does_not_double_count_raw_level_offset_when_rescaled() {
    let mut b = builder::Builder::new();
    let x = b.add_integer(0, 10).unwrap();
    // Fractional continuous bound forces needs_rescale = true.
    let _c = b
        .add_var(
            scalar::Bounds::between(
                number::Rational::new(1, 2).unwrap(),
                number::Rational::from(2),
            )
            .unwrap(),
            column::Integrality::Continuous,
        )
        .unwrap();
    let o0 = b.objective(vec![(x, 3)]).unwrap();
    b.level(objective::Level::new(
        o0,
        7,
        Some(1),
        objective::HoldRule::Exact,
        None,
        objective::Position::Last,
    ))
    .unwrap();
    let prob = b.build().unwrap();
    assert!(prob.rescale().is_some());
    assert_eq!(
        prob.objectives()
            .level(objective::LevelId::new(0))
            .unwrap()
            .offset(),
        0
    );

    // At x = 2, c = 1: original objective = 3 * 2 + 7 = 13 (must not be 3 * 2 + 14 = 20).
    let vals = check::check_problem_original(
        &prob,
        &[number::Rational::from(2), number::Rational::from(1)],
        check::CheckMode::Integral,
    )
    .unwrap();
    assert_eq!(vals, vec![number::Rational::from(13)]);
}

#[test]
fn builder_raw_level_with_offset_matches_equivalent_scalar_level_on_same_objective() {
    let mut b = builder::Builder::new();
    let x = b.add_integer(0, 10).unwrap();
    let o0 = b.objective(vec![(x, 2)]).unwrap();
    b.level(objective::Level::new(
        o0,
        5,
        Some(1),
        objective::HoldRule::Exact,
        None,
        objective::Position::Earlier,
    ))
    .unwrap();
    // Force needs_rescale = true via a Maximize scalar level.
    b.add_level(
        objective::Sense::Maximize,
        vec![(x, 1)],
        10,
        objective::HoldRule::Exact,
    )
    .unwrap();
    let prob = b.build().unwrap();
    assert!(prob.rescale().is_some());
    // At x = 4: level 0 (Raw, offset 5) = 2 * 4 + 5 = 13; level 1 (Max, offset 10) = 14.
    let vals = check::check_problem_original(
        &prob,
        &[number::Rational::from(4)],
        check::CheckMode::Integral,
    )
    .unwrap();
    assert_eq!(
        vals,
        vec![number::Rational::from(13), number::Rational::from(14)]
    );
}

// `x + y <= hi` and `x - y >= lo` over free columns, with sides past the bound limit so that
// scaling adds a constant column and one slack per row.
fn split_row_problem() -> crate::problem::Problem {
    let free =
        |name: &str| raw::RawColumn::new(name, raw::RawVarKind::Continuous, raw::RawBounds::free());
    let model = raw::RawModel::new(
        "split",
        vec![free("x"), free("y")],
        vec![
            raw::RawRow::at_most("hi", vec![(0, dec("1")), (1, dec("1"))], dec("1e17")),
            raw::RawRow::at_least("lo", vec![(0, dec("1")), (1, dec("-1"))], dec("-3e16")),
        ],
        vec![raw::RawObjective::minimize("obj", vec![(0, dec("1"))])],
    )
    .unwrap();
    let spec = crate::scale::ExactScaler::exact()
        .scale(&model, None)
        .unwrap();
    assert_eq!(spec.columns.len(), 5);

    crate::problem::Problem::from_scaled_spec(&spec).unwrap()
}

#[test]
fn check_problem_original_solves_for_synthetic_slacks_exactly() {
    let prob = split_row_problem();
    let check_at = |x: number::Rational, y: number::Rational| {
        check::check_problem_original(&prob, &[x, y], check::CheckMode::Relaxed)
    };
    let int = number::Rational::from;
    let eps = number::Rational::new(1, 1_000_000_000_000).unwrap();

    // Both rows tight, then both slack by a fraction.
    let (x, y) = (
        int(35_000_000_000_000_000_i128),
        int(65_000_000_000_000_000_i128),
    );
    assert_eq!(check_at(x.clone(), y.clone()), Ok(vec![x.clone()]));
    let inside = &y - &eps;
    assert_eq!(check_at(x.clone(), inside), Ok(vec![x.clone()]));

    // A breach of 1e-12 in either row is reported on that row.
    let above = check_at(&x + &eps, y.clone());
    assert!(matches!(above, Err(check::Violation::RowUpper(row)) if row.row == 0));
    let below = check_at(&x - &eps, y);
    assert!(matches!(below, Err(check::Violation::RowLower(row)) if row.row == 1));
}

#[test]
fn extend_scaled_ray_moves_slacks_and_holds_the_constant() {
    let prob = split_row_problem();
    let int = |v: i128| number::Rational::from(v);
    let ray = check::extend_scaled_ray(&prob, vec![int(-1), int(-2)]).unwrap();
    let moved: Vec<_> = ray.iter().filter(|step| !step.is_zero()).cloned().collect();
    assert_eq!(ray.len(), 5);
    // x + y falls by 3 and x - y rises by 1, each taken up by its own slack.
    assert_eq!(moved, [int(-1), int(-2), int(3), int(1)]);
}

#[test]
fn extend_scaled_point_rejects_columns_that_scaling_did_not_add() {
    let mut b = builder::Builder::new();
    b.add_continuous(0_i64, 4_i64).unwrap();
    b.add_continuous(0_i64, 4_i64).unwrap();
    let prob = b.build().unwrap();
    let one = number::Rational::one;
    for len in [1, 3] {
        assert!(matches!(
            check::extend_scaled_point(&prob, vec![one(); len]),
            Err(check::Violation::LengthMismatch { expected: 2, actual }) if actual == len
        ));
    }
}

// `x` in `[0, 100]` followed by one `[0, inf)` column, with a row `x + slack` per entry of `rows`.
fn trailing_slack_builder(
    integrality: column::Integrality,
    cost: i64,
    rows: &[domain::Range],
) -> builder::Builder {
    let mut b = builder::Builder::new();
    let x = b.add_continuous(0_i64, 100_i64).unwrap();
    let col = column::Column::sided(column::Side::Finite(0), column::Side::Free, integrality);
    let slack = b.sided(col.unwrap()).unwrap();
    for &range in rows {
        let origin = constraint::Origin::Model(constraint::Tag::new(0));
        b.add_linear_domain(vec![(x, 1), (slack, 1)], range, origin)
            .unwrap();
    }
    b.objective(vec![(x, 1)]).unwrap();
    b.objective(vec![(slack, cost)]).unwrap();

    b
}

fn assert_not_extended(b: builder::Builder, label: &str) {
    let prob = b.build().unwrap();
    let values = || vec![number::Rational::from(3)];
    for result in [
        check::extend_scaled_point(&prob, values()),
        check::extend_scaled_ray(&prob, values()),
    ] {
        assert_eq!(
            result,
            Err(check::Violation::LengthMismatch {
                expected: 2,
                actual: 1
            }),
            "{label}"
        );
    }
}

#[test]
fn extend_scaled_point_accepts_one_free_continuous_slack_in_one_equality() {
    let b = trailing_slack_builder(
        column::Integrality::Continuous,
        0,
        &[domain::Range::Equal(7)],
    );
    let point = check::extend_scaled_point(&b.build().unwrap(), vec![number::Rational::from(3)]);
    assert_eq!(point, Ok(vec![3.into(), 4.into()]));
}

#[test]
fn extend_scaled_point_rejects_a_slack_with_a_cost() {
    // The cost is on the second objective only.
    let equal = [domain::Range::Equal(7)];
    let b = trailing_slack_builder(column::Integrality::Continuous, 1, &equal);
    assert_not_extended(b, "cost");
}

#[test]
fn extend_scaled_point_rejects_an_integer_slack() {
    let equal = [domain::Range::Equal(7)];
    let b = trailing_slack_builder(column::Integrality::Integer, 0, &equal);
    assert_not_extended(b, "integer");
}

#[test]
fn extend_scaled_point_rejects_a_slack_outside_exactly_one_equality() {
    let equal = domain::Range::Equal(7);
    let ranged = domain::Range::between(0, 9).unwrap();
    for (label, rows) in [
        ("no row", &[][..]),
        ("two equalities", &[equal, equal]),
        ("equality then inequality", &[equal, ranged]),
        ("inequality then equality", &[ranged, equal]),
        ("inequality alone", &[ranged]),
    ] {
        let b = trailing_slack_builder(column::Integrality::Continuous, 0, rows);
        assert_not_extended(b, label);
    }
}

#[test]
fn extend_scaled_point_rejects_a_slack_in_an_indicator() {
    let equal = domain::Range::Equal(7);
    let mut b = builder::Builder::new();
    let literal = b.add_binary().unwrap();
    let col = column::Column::sided(
        column::Side::Finite(0),
        column::Side::Free,
        column::Integrality::Continuous,
    );
    let slack = b.sided(col.unwrap()).unwrap();
    let origin = constraint::Origin::Model(constraint::Tag::new(0));
    b.add_linear_domain(vec![(literal, 1), (slack, 1)], equal, origin)
        .unwrap();
    b.add_indicator_domain(
        literal,
        constraint::ActiveOn::One,
        constraint::IndicatorMode::If,
        vec![(slack, 1)],
        equal,
        origin,
    )
    .unwrap();
    assert_not_extended(b, "indicator");
}
