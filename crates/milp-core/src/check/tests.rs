//! Unit tests for exact rational checking over `RawModel` and canonical `Problem` IR
//! (including linear, indicator, cardinality constraints, and rescaled models).

use milp_exact::{decimal, number};

use crate::problem::{builder, column, constraint, objective, scalar};
use crate::{check, raw};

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
