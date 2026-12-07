//! Unit tests for checked model construction, holds, and lexicographic metadata.

use std::str::FromStr as _;

use milp_core::{domain, invariant};

use crate::{exact, lp, model, options, solve};

const LIMIT: i64 = domain::COEFFICIENT_LIMIT;

#[test]
fn model_var_name_returns_named_and_none_for_unnamed_or_foreign_vars() {
    let mut b = model::Builder::new();
    let named = b
        .add_named_var("x_named", model::Bounds::binary(), model::VarKind::Integer)
        .unwrap();
    let unnamed = b.add_binary().unwrap();
    b.set_objective(model::Sense::Minimize, [(named, 1), (unnamed, 2)])
        .unwrap();
    let mdl = b.build().unwrap();

    assert_eq!(mdl.var_name(named), Some("x_named"));
    assert_eq!(mdl.var_name(unnamed), None);

    let mut other = model::Builder::new();
    let _v0 = other.add_binary().unwrap();
    let _v1 = other.add_binary().unwrap();
    let foreign = other.add_binary().unwrap();
    assert_eq!(mdl.var_name(foreign), None);
}

#[test]
fn model_contains_constraint_distinguishes_in_range_and_foreign_handles() {
    let mut b = model::Builder::new();
    let x = b.add_binary().unwrap();
    let c0 = b.add_le([(x, 1)], 1).unwrap();
    b.set_objective(model::Sense::Minimize, [(x, 1)]).unwrap();
    let mdl = b.build().unwrap();

    assert!(mdl.contains_constraint(c0));

    let mut other = model::Builder::new();
    let y = other.add_binary().unwrap();
    let _o0 = other.add_le([(y, 1)], 1).unwrap();
    let o1 = other.add_le([(y, 1)], 1).unwrap();
    assert!(!mdl.contains_constraint(o1));
}

#[test]
fn build_error_unknown_var_displays_index_without_debug() {
    let mut other = model::Builder::new();
    let _ = other.add_binary().unwrap();
    let v1 = other.add_binary().unwrap();
    let err = model::BuildError::UnknownVar(v1);
    assert_eq!(err.to_string(), "unknown variable index 1");
}

#[test]
fn build_error_invariant_does_not_duplicate_message() {
    let inner = solve::InvariantError::new(invariant::Error::new(&"milp::model::site"));
    let err = model::BuildError::Invariant(inner);
    assert_eq!(err.to_string(), "internal model invariant failed");
}

#[test]
fn row_coefficients_accept_boundary_and_reject_out_of_range() {
    for coeff in [LIMIT, -LIMIT] {
        let mut b = model::Builder::new();
        let x = b.add_binary().unwrap();
        b.add_le([(x, coeff)], coeff.abs()).unwrap();
        b.add_ge([(x, coeff)], -coeff.abs()).unwrap();
        b.add_eq([(x, coeff)], coeff).unwrap();
        b.set_objective(model::Sense::Minimize, [(x, 1)]).unwrap();
        let out = b
            .build()
            .unwrap()
            .solve(&options::Options::default())
            .unwrap();
        assert_eq!(out.status(), solve::Status::Optimal);
        assert_eq!(out.objective(), Some(&exact::Rational::from(1)));
    }

    let mut summed_ok = model::Builder::new();
    let x_ok = summed_ok.add_binary().unwrap();
    summed_ok
        .add_le([(x_ok, LIMIT + 1), (x_ok, -1)], LIMIT)
        .unwrap();
    summed_ok
        .set_objective(model::Sense::Minimize, [(x_ok, 1)])
        .unwrap();
    assert!(summed_ok.build().is_ok());

    for bad in [LIMIT + 1, -(LIMIT + 1), i64::MIN, i64::MAX] {
        let mut b = model::Builder::new();
        let x = b.add_binary().unwrap();
        assert_eq!(
            b.add_le([(x, bad)], 0),
            Err(model::BuildError::CoefficientLimitExceeded { coefficient: bad })
        );
        assert_eq!(
            b.add_ge([(x, bad)], 0),
            Err(model::BuildError::CoefficientLimitExceeded { coefficient: bad })
        );
        assert_eq!(
            b.add_eq([(x, bad)], 0),
            Err(model::BuildError::CoefficientLimitExceeded { coefficient: bad })
        );
    }
}

#[test]
fn objective_coefficients_accept_boundary_and_reject_out_of_range() {
    for sense in [model::Sense::Minimize, model::Sense::Maximize] {
        for coeff in [LIMIT, -LIMIT] {
            let mut b = model::Builder::new();
            let x = b.add_binary().unwrap();
            b.set_objective(sense, [(x, coeff)]).unwrap();
            let out = b
                .build()
                .unwrap()
                .solve(&options::Options::default())
                .unwrap();
            assert_eq!(out.status(), solve::Status::Optimal);
        }

        for bad in [LIMIT + 1, -(LIMIT + 1)] {
            let mut b = model::Builder::new();
            let x = b.add_binary().unwrap();
            assert_eq!(
                b.set_objective(sense, [(x, bad)]),
                Err(model::BuildError::CoefficientLimitExceeded { coefficient: bad })
            );

            let mut b_lvl = model::Builder::new();
            let x_lvl = b_lvl.add_binary().unwrap();
            assert_eq!(
                b_lvl.add_level(sense, [(x_lvl, bad)], 0, model::HoldRule::Exact),
                Err(model::BuildError::CoefficientLimitExceeded { coefficient: bad })
            );
        }
    }
}

#[test]
fn indicator_coefficients_accept_boundary_and_reject_out_of_range() {
    for active_on in [model::ActiveOn::One, model::ActiveOn::Zero] {
        for coeff in [LIMIT, -LIMIT] {
            let mut b = model::Builder::new();
            let lit = b.add_binary().unwrap();
            let x = b.add_binary().unwrap();
            let rhs = if coeff > 0 { 0 } else { -LIMIT };
            b.add_indicator(lit, active_on, [(x, coeff)], model::LinearRange::le(rhs))
                .unwrap();
            b.set_objective(model::Sense::Minimize, [(lit, 1), (x, 1)])
                .unwrap();
            let out = b
                .build()
                .unwrap()
                .solve(&options::Options::default())
                .unwrap();
            assert_eq!(out.status(), solve::Status::Optimal);
        }

        let mut b_bigm = model::Builder::new();
        let lit = b_bigm.add_binary().unwrap();
        let x = b_bigm.add_integer(0, LIMIT).unwrap();
        b_bigm
            .add_indicator(lit, active_on, [(x, 1)], model::LinearRange::le(0))
            .unwrap();
        b_bigm
            .set_objective(model::Sense::Minimize, [(lit, 1)])
            .unwrap();
        assert!(b_bigm.build().is_ok());
    }

    for active_on in [model::ActiveOn::One, model::ActiveOn::Zero] {
        for bad in [LIMIT + 1, -(LIMIT + 1)] {
            let mut b = model::Builder::new();
            let lit = b.add_binary().unwrap();
            let x = b.add_binary().unwrap();
            let rhs = if bad > 0 { 0 } else { bad };
            assert_eq!(
                b.add_indicator(lit, active_on, [(x, bad)], model::LinearRange::le(rhs)),
                Err(model::BuildError::CoefficientLimitExceeded { coefficient: bad })
            );

            let mut b_slack0 = model::Builder::new();
            let lit0 = b_slack0.add_binary().unwrap();
            let x0 = b_slack0.add_binary().unwrap();
            let rhs0 = if bad > 0 { bad } else { 0 };
            assert_eq!(
                b_slack0.add_indicator(lit0, active_on, [(x0, bad)], model::LinearRange::le(rhs0)),
                Err(model::BuildError::CoefficientLimitExceeded { coefficient: bad })
            );
        }
    }

    let mut b_one = model::Builder::new();
    let lit_one = b_one.add_binary().unwrap();
    let x_one = b_one.add_integer(0, LIMIT + 1).unwrap();
    assert_eq!(
        b_one.add_indicator(
            lit_one,
            model::ActiveOn::One,
            [(x_one, 1)],
            model::LinearRange::le(0),
        ),
        Err(model::BuildError::CoefficientLimitExceeded {
            coefficient: LIMIT + 1,
        })
    );

    let mut b_zero = model::Builder::new();
    let lit_zero = b_zero.add_binary().unwrap();
    let x_zero = b_zero.add_integer(0, LIMIT + 1).unwrap();
    assert_eq!(
        b_zero.add_indicator(
            lit_zero,
            model::ActiveOn::Zero,
            [(x_zero, 1)],
            model::LinearRange::le(0),
        ),
        Err(model::BuildError::CoefficientLimitExceeded {
            coefficient: -(LIMIT + 1),
        })
    );

    let mut b_foreign = model::Builder::new();
    let _ = b_foreign.add_binary().unwrap();
    let foreign_var = b_foreign.add_binary().unwrap();
    let mut b_unknown = model::Builder::new();
    let lit_u = b_unknown.add_binary().unwrap();
    assert_eq!(
        b_unknown.add_indicator(
            lit_u,
            model::ActiveOn::One,
            [(foreign_var, LIMIT + 1)],
            model::LinearRange::le(0),
        ),
        Err(model::BuildError::UnknownVar(foreign_var))
    );
}

#[test]
fn builder_implements_debug() {
    let b = model::Builder::new();
    let text = format!("{b:?}");
    assert!(text.contains("Builder"));
}

#[test]
fn build_rejects_unclipped_row_and_objective_activity_exceeding_bound_limit() {
    let max_bound = model::Bounds::MAX;

    // 1. Row whose finite lower bound + unconstrained upper activity exceeds 2^53 -> ActivityLimitExceeded.
    let mut b_row_hi = model::Builder::new();
    let x = b_row_hi.add_integer(0, max_bound).unwrap();
    b_row_hi.add_ge([(x, 2)], 0).unwrap();
    b_row_hi
        .set_objective(model::Sense::Minimize, [(x, 1)])
        .unwrap();
    assert_eq!(
        b_row_hi.build().unwrap_err(),
        model::BuildError::ActivityLimitExceeded
    );

    // 2. Row with negative activity exceeding -2^53 -> ActivityLimitExceeded.
    let mut b_row_lo = model::Builder::new();
    let x_lo = b_row_lo.add_integer(-max_bound, 0).unwrap();
    b_row_lo.add_le([(x_lo, 2)], 0).unwrap();
    b_row_lo
        .set_objective(model::Sense::Minimize, [(x_lo, 1)])
        .unwrap();
    assert_eq!(
        b_row_lo.build().unwrap_err(),
        model::BuildError::ActivityLimitExceeded
    );

    // 3. Same wide variable with upper-clipped row `2*x <= 10` keeps clipped activity in [-2^53, 2^53].
    let mut b_row_clipped = model::Builder::new();
    let x_clip = b_row_clipped.add_integer(0, max_bound).unwrap();
    b_row_clipped.add_le([(x_clip, 2)], 10).unwrap();
    b_row_clipped
        .set_objective(model::Sense::Minimize, [(x_clip, 1)])
        .unwrap();
    let out_clip = b_row_clipped
        .build()
        .unwrap()
        .solve(&options::Options::default())
        .unwrap();
    assert_eq!(out_clip.status(), solve::Status::Optimal);
    assert_eq!(out_clip.objective(), Some(&exact::Rational::from(0)));

    // 4. Objective activity exceeding +-2^53 on a non-steered side -> ActivityLimitExceeded.
    for sense in [model::Sense::Minimize, model::Sense::Maximize] {
        let mut b_obj = model::Builder::new();
        let v = b_obj.add_integer(0, max_bound).unwrap();
        b_obj.set_objective(sense, [(v, 2)]).unwrap();
        assert_eq!(
            b_obj.build().unwrap_err(),
            model::BuildError::ActivityLimitExceeded
        );
    }

    // 5. Half-bounded variable with non-steered lower objective activity < -2^53 or > 2^53.
    let mut b_half = model::Builder::new();
    let h = b_half
        .add_var(
            model::Bounds::at_least(1_i64 << 10).unwrap(),
            model::VarKind::Continuous,
        )
        .unwrap();
    b_half
        .set_objective(model::Sense::Minimize, [(h, 1_i64 << 44)])
        .unwrap();
    assert_eq!(
        b_half.build().unwrap_err(),
        model::BuildError::ActivityLimitExceeded
    );

    // 6. Unreachable row still reports UnreachableRow even with wide bounds.
    let mut b_unreach = model::Builder::new();
    let u = b_unreach.add_integer(0, max_bound).unwrap();
    b_unreach.add_ge([(u, 2)], (1_i64 << 54) + 1).unwrap();
    b_unreach
        .set_objective(model::Sense::Minimize, [(u, 1)])
        .unwrap();
    assert_eq!(
        b_unreach.build().unwrap_err(),
        model::BuildError::UnreachableRow
    );
}

#[test]
fn indicator_rational_and_decimal_validate_errors_atomically() {
    let mut b = model::Builder::new();
    let lit = b.add_binary().unwrap();
    let half = b
        .add_var(model::Bounds::at_most(5).unwrap(), model::VarKind::Integer)
        .unwrap();

    // Range whose upper side is bounded (x <= 5) but lower side is unbounded (-x <= -1 needs x >= -inf)
    // must fail cleanly without leaving a partial row in the builder.
    let res = b.add_indicator(
        lit,
        model::ActiveOn::One,
        [(half, exact::Rational::new(1, 2).unwrap())],
        model::LinearRange::Range {
            lower: exact::Rational::from(1),
            upper: exact::Rational::from(2),
        },
    );
    assert!(matches!(
        res,
        Err(model::BuildError::InvalidIndicator { .. })
    ));

    let crossed = b.add_indicator(
        lit,
        model::ActiveOn::Zero,
        [(half, exact::Decimal::from_i64(1))],
        model::LinearRange::Range {
            lower: exact::Decimal::from_i64(3),
            upper: exact::Decimal::from_i64(2),
        },
    );
    assert_eq!(
        crossed,
        Err(model::BuildError::Scaling(
            exact::ScalingError::CrossedRange
        ))
    );

    b.set_objective(model::Sense::Minimize, [(lit, 1)]).unwrap();
    let mdl = b.build().unwrap();
    assert_eq!(mdl.num_rows(), 0);
}

#[test]
fn unified_set_objective_with_rational_and_decimal_solves_and_lowers_to_lp() {
    let mut b_rat = model::Builder::new();
    let x = b_rat.add_continuous(0, 4).unwrap();
    b_rat
        .add_ge(
            [(x, exact::Rational::one())],
            exact::Rational::new(3, 2).unwrap(),
        )
        .unwrap();
    b_rat
        .set_objective_with_offset(
            model::Sense::Minimize,
            [(x, exact::Rational::new(2, 3).unwrap())],
            exact::Rational::new(1, 5).unwrap(),
        )
        .unwrap();
    let mdl_rat = b_rat.build().unwrap();
    let mut lp_solver = mdl_rat.to_lp_solver().unwrap();
    let lp_out = lp_solver.solve().unwrap();
    assert_eq!(lp_out.status(), lp::Status::Optimal);
    assert_eq!(
        lp_out.objective(),
        Some(&exact::Rational::new(6, 5).unwrap())
    );
    let out_rat = mdl_rat.solve(&options::Options::default()).unwrap();
    assert_eq!(out_rat.status(), solve::Status::Optimal);
    assert_eq!(
        out_rat.objective(),
        Some(&exact::Rational::new(6, 5).unwrap())
    );

    let mut b_dec = model::Builder::new();
    let y = b_dec.add_integer(1, 5).unwrap();
    b_dec
        .set_objective(
            model::Sense::Minimize,
            [(y, exact::Decimal::from_str("0.25").unwrap())],
        )
        .unwrap();
    let out_dec = b_dec
        .build()
        .unwrap()
        .solve(&options::Options::default())
        .unwrap();
    assert_eq!(out_dec.status(), solve::Status::Optimal);
    assert_eq!(
        out_dec.objective(),
        Some(&exact::Rational::new(1, 4).unwrap())
    );
}

#[test]
fn unified_indicator_supports_integer_ge_eq_and_range() {
    let mut b = model::Builder::new();
    let lit = b.add_binary().unwrap();
    let x = b.add_integer(0, 10).unwrap();
    let eq_handles = b
        .add_indicator(
            lit,
            model::ActiveOn::One,
            [(x, 1)],
            model::LinearRange::eq(4),
        )
        .unwrap();
    assert_eq!(eq_handles.len(), 2);

    let crossed = b.add_indicator(
        lit,
        model::ActiveOn::Zero,
        [(x, 1)],
        model::LinearRange::Range { lower: 5, upper: 2 },
    );
    assert_eq!(
        crossed,
        Err(model::BuildError::Bounds(model::BoundsError::Crossed {
            lower: 5,
            upper: 2,
        }))
    );

    b.set_objective(model::Sense::Minimize, [(lit, -10), (x, 1)])
        .unwrap();
    let out = b
        .build()
        .unwrap()
        .solve(&options::Options::default())
        .unwrap();
    assert_eq!(out.status(), solve::Status::Optimal);
    assert_eq!(out.objective(), Some(&exact::Rational::from(-6)));
}

#[test]
fn unified_lp_builder_and_solver_accept_i64_rational_and_decimal_rows() {
    let mut b = lp::Builder::new();
    let x = b.add_bounded(0, 10).unwrap();
    let y = b.add_bounded(0, 10).unwrap();
    b.add_range(
        [
            (x, exact::Decimal::from_str("0.5").unwrap()),
            (y, exact::Decimal::from_str("0.5").unwrap()),
        ],
        exact::Decimal::from_str("1.5").unwrap(),
        exact::Decimal::from_str("4.0").unwrap(),
    )
    .unwrap();
    b.add_ge(
        [(x, exact::Rational::new(1, 3).unwrap())],
        exact::Rational::new(2, 3).unwrap(),
    )
    .unwrap();
    b.set_objective(model::Sense::Minimize, [(x, 1), (y, 2)])
        .unwrap();

    let mut solver = b.build().unwrap();
    let first = solver.solve().unwrap();
    assert_eq!(first.status(), lp::Status::Optimal);
    assert_eq!(first.objective(), Some(&exact::Rational::from(3)));

    solver
        .add_range(
            [(y, exact::Rational::new(1, 2).unwrap())],
            exact::Rational::from(2),
            exact::Rational::from(3),
        )
        .unwrap();
    let second = solver.solve().unwrap();
    assert_eq!(second.status(), lp::Status::Optimal);
    assert_eq!(second.objective(), Some(&exact::Rational::from(10)));
}

#[test]
fn bounds_and_integer_fractional_tightening_validation() {
    let rat = |n: i128, d: i128| exact::Rational::new(n, d).unwrap();
    let dec = |s: &str| exact::Decimal::from_str(s).unwrap();

    // Crossed fractional bounds fail with CrossedRange, while integer literals stay Crossed.
    assert_eq!(
        model::Bounds::between(5, 2),
        Err(model::BoundsError::Crossed { lower: 5, upper: 2 })
    );
    assert_eq!(
        model::Bounds::between(rat(3, 2), rat(1, 2)),
        Err(model::BoundsError::CrossedRange)
    );
    assert_eq!(
        model::Bounds::between(dec("1.5"), dec("0.5")),
        Err(model::BoundsError::CrossedRange)
    );

    let bnd = model::Bounds::between(rat(1, 3), rat(5, 2)).unwrap();
    assert_eq!(bnd.lower(), Some(rat(1, 3)));
    assert_eq!(bnd.upper(), Some(rat(5, 2)));
    assert_eq!(bnd.lower_ref(), Some(&rat(1, 3)));
    assert_eq!(bnd.upper_ref(), Some(&rat(5, 2)));

    // Integer variable with fractional bounds tightens strictly inward: [0.3, 3.7] -> [1, 3]
    // and [0.5, 2.75] -> [1, 2] (Decimal and Rational, Minimize and Maximize).
    let mut b = model::Builder::new();
    let x = b
        .add_var(
            model::Bounds::between(dec("0.3"), dec("3.7")).unwrap(),
            model::VarKind::Integer,
        )
        .unwrap();
    b.set_objective(model::Sense::Maximize, [(x, 1)]).unwrap();
    let out = b
        .build()
        .unwrap()
        .solve(&options::Options::default())
        .unwrap();
    assert_eq!(out.status(), solve::Status::Optimal);
    assert_eq!(out.objective(), Some(&exact::Rational::from(3)));

    for (lo, hi) in [(dec("0.5"), dec("2.75")), (dec("-2.75"), dec("-0.5"))] {
        let (exp_min, exp_max) = if lo > dec("0") { (1, 2) } else { (-2, -1) };
        for (sense, expected) in [
            (model::Sense::Minimize, exp_min),
            (model::Sense::Maximize, exp_max),
        ] {
            let mut bd = model::Builder::new();
            let v = bd
                .add_var(
                    model::Bounds::between(lo.clone(), hi.clone()).unwrap(),
                    model::VarKind::Integer,
                )
                .unwrap();
            bd.set_objective(sense, [(v, 1)]).unwrap();
            let res = bd
                .build()
                .unwrap()
                .solve(&options::Options::default())
                .unwrap();
            assert_eq!(res.status(), solve::Status::Optimal);
            assert_eq!(res.objective(), Some(&exact::Rational::from(expected)));
        }
    }

    let mut b_rat_int = model::Builder::new();
    let xr = b_rat_int
        .add_var(
            model::Bounds::between(rat(1, 2), rat(11, 4)).unwrap(),
            model::VarKind::Integer,
        )
        .unwrap();
    b_rat_int
        .set_objective(model::Sense::Maximize, [(xr, 1)])
        .unwrap();
    let out_rat_int = b_rat_int
        .build()
        .unwrap()
        .solve(&options::Options::default())
        .unwrap();
    assert_eq!(out_rat_int.status(), solve::Status::Optimal);
    assert_eq!(out_rat_int.objective(), Some(&exact::Rational::from(2)));

    // Half-bounded and fixed integer fractional bounds.
    let mut b_half_int = model::Builder::new();
    let x_ge = b_half_int
        .add_var(
            model::Bounds::at_least(rat(1, 2)).unwrap(),
            model::VarKind::Integer,
        )
        .unwrap();
    let x_le = b_half_int
        .add_var(
            model::Bounds::at_most(dec("2.75")).unwrap(),
            model::VarKind::Integer,
        )
        .unwrap();
    let x_fix = b_half_int
        .add_var(
            model::Bounds::fixed(dec("2.0")).unwrap(),
            model::VarKind::Integer,
        )
        .unwrap();
    b_half_int
        .set_objective(model::Sense::Minimize, [(x_ge, 1), (x_le, -1), (x_fix, 1)])
        .unwrap();
    let out_half_int = b_half_int
        .build()
        .unwrap()
        .solve(&options::Options::default())
        .unwrap();
    assert_eq!(out_half_int.status(), solve::Status::Optimal);
    // x_ge = 1, x_le = 2, x_fix = 2 => 1 - 2 + 2 = 1.
    assert_eq!(out_half_int.objective(), Some(&exact::Rational::from(1)));

    // Empty integer interval inside fractional bounds ([1.2, 1.8], [0.25, 0.75], fixed 0.5) fails cleanly.
    let mut b_empty = model::Builder::new();
    assert_eq!(
        b_empty.add_var(
            model::Bounds::between(dec("1.2"), dec("1.8")).unwrap(),
            model::VarKind::Integer,
        ),
        Err(model::BuildError::Bounds(model::BoundsError::CrossedRange))
    );
    assert_eq!(
        b_empty.add_var(
            model::Bounds::between(dec("0.25"), dec("0.75")).unwrap(),
            model::VarKind::Integer,
        ),
        Err(model::BuildError::Bounds(model::BoundsError::CrossedRange))
    );
    assert_eq!(
        b_empty.add_var(
            model::Bounds::between(rat(1, 4), rat(3, 4)).unwrap(),
            model::VarKind::Integer,
        ),
        Err(model::BuildError::Bounds(model::BoundsError::CrossedRange))
    );
    assert_eq!(
        b_empty.add_var(
            model::Bounds::fixed(rat(1, 2)).unwrap(),
            model::VarKind::Integer,
        ),
        Err(model::BuildError::Bounds(model::BoundsError::CrossedRange))
    );
}

#[test]
fn continuous_fractional_bounds_with_indicator_lex_warm_start_and_check() {
    use crate::check;

    let rat = |n: i128, d: i128| exact::Rational::new(n, d).unwrap();
    let dec = |s: &str| exact::Decimal::from_str(s).unwrap();

    let mut b = model::Builder::new();
    let z = b.add_binary().unwrap();
    // x in [1/3, 5/2] (s_x = 6), y in [0.25, 1.5] (s_y = 4)
    let x = b
        .add_named_var(
            "x",
            model::Bounds::between(rat(1, 3), rat(5, 2)).unwrap(),
            model::VarKind::Continuous,
        )
        .unwrap();
    let y = b.add_continuous(dec("0.25"), dec("1.5")).unwrap();

    // i64 add_row referencing scaled variables: x + y <= 3
    b.add_row([(x, 1), (y, 1)], model::Range::at_most(3))
        .unwrap();
    // Fractional row: 0.5*x + 0.25*y >= 1.0
    b.add_ge([(x, dec("0.5")), (y, dec("0.25"))], dec("1.0"))
        .unwrap();
    // Indicator referencing scaled continuous variable: z == 1 => x <= 1.25
    b.add_indicator(
        z,
        model::ActiveOn::One,
        [(x, exact::Rational::one())],
        model::LinearRange::le(rat(5, 4)),
    )
    .unwrap();

    // Level 0: max 2*x + y (force z=0 so x can reach 5/2, y=1/2 => 2*(5/2) + 1/2 = 11/2)
    b.add_level(
        model::Sense::Maximize,
        [(x, 2), (y, 1)],
        0,
        model::HoldRule::exact(),
    )
    .unwrap();
    // Level 1: min z (prefers z=0)
    b.add_level(
        model::Sense::Minimize,
        [(z, 1)],
        0,
        model::HoldRule::exact(),
    )
    .unwrap();

    let mdl = b.build().unwrap();
    let ws = solve::WarmStart::new([(z, 0), (x, 2), (y, 1)]);
    let out = mdl
        .solve_with_warm_starts(&options::Options::default(), &[ws], None)
        .unwrap();
    assert_eq!(out.status(), solve::Status::Optimal);
    assert_eq!(out.objective(), Some(&rat(11, 2)));
    let sol = out.solution().unwrap();
    assert_eq!(sol.value(z), Some(&exact::Rational::zero()));
    assert_eq!(sol.value(x), Some(&rat(5, 2)));
    assert_eq!(sol.value(y), Some(&rat(1, 2)));

    let checked = check::check_model(&mdl, sol, check::CheckMode::Integral).unwrap();
    assert_eq!(checked, vec![rat(11, 2), exact::Rational::zero()]);

    // Violation unscaling: x = 1/4 < 1/3 should report original unscaled column lower bound.
    let low_x = [exact::Rational::zero(), rat(1, 4), rat(1, 2)];
    let col_err = check::check_point(&mdl, &low_x, check::CheckMode::Integral).unwrap_err();
    match col_err {
        check::Violation::ColumnLower(m) => {
            assert_eq!(m.column, 1);
            assert_eq!(m.value, rat(1, 4));
            assert_eq!(m.bound, rat(1, 3));
        }
        other => panic!("expected ColumnLower, got {other:?}"),
    }

    // Row lower violation: x = 1, y = 1 => 0.5*1 + 0.25*1 = 3/4 < 1.
    let low_row = [exact::Rational::zero(), rat(1, 1), rat(1, 1)];
    let row_err = check::check_point(&mdl, &low_row, check::CheckMode::Integral).unwrap_err();
    match row_err {
        check::Violation::RowLower(m) => {
            assert_eq!(m.row, 1);
            assert_eq!(m.activity, rat(3, 4));
            assert_eq!(m.bound, rat(1, 1));
        }
        other => panic!("expected RowLower, got {other:?}"),
    }

    // ColumnUpper violation: x = 3 > 5/2, y = 1/2 reports unscaled 3 and 5/2.
    let high_x = [exact::Rational::zero(), rat(3, 1), rat(1, 2)];
    let col_hi_err = check::check_point(&mdl, &high_x, check::CheckMode::Integral).unwrap_err();
    match col_hi_err {
        check::Violation::ColumnUpper(m) => {
            assert_eq!(m.column, 1);
            assert_eq!(m.value, rat(3, 1));
            assert_eq!(m.bound, rat(5, 2));
        }
        other => panic!("expected ColumnUpper, got {other:?}"),
    }

    // RowUpper violation on row 0 (x + y <= 3): x = 2, y = 3/2 => activity 7/2 > 3.
    let high_row = [exact::Rational::zero(), rat(2, 1), rat(3, 2)];
    let row_hi_err = check::check_point(&mdl, &high_row, check::CheckMode::Integral).unwrap_err();
    match row_hi_err {
        check::Violation::RowUpper(m) => {
            assert_eq!(m.row, 0);
            assert_eq!(m.activity, rat(7, 2));
            assert_eq!(m.bound, rat(3, 1));
        }
        other => panic!("expected RowUpper, got {other:?}"),
    }
}

#[test]
fn continuous_fractional_half_bounded_fixed_and_unbounded_ray_unscaling() {
    let rat = |n: i128, d: i128| exact::Rational::new(n, d).unwrap();
    let dec = |s: &str| exact::Decimal::from_str(s).unwrap();

    // Fixed + at_least + at_most continuous bounds:
    // x == 1.25, y >= 1/3, w <= 2.5, x + y - w <= 0 => min y at y = 1/3, w = 19/12; max w at w = 2.5, y = 5/4.
    let mut b = model::Builder::new();
    let x = b
        .add_var(
            model::Bounds::fixed(dec("1.25")).unwrap(),
            model::VarKind::Continuous,
        )
        .unwrap();
    let y = b
        .add_var(
            model::Bounds::at_least(rat(1, 3)).unwrap(),
            model::VarKind::Continuous,
        )
        .unwrap();
    let w = b
        .add_var(
            model::Bounds::at_most(dec("2.5")).unwrap(),
            model::VarKind::Continuous,
        )
        .unwrap();
    b.add_le([(x, 1), (y, 1), (w, -1)], 0).unwrap();
    b.set_objective(model::Sense::Maximize, [(w, 2), (y, -3)])
        .unwrap();
    let mdl = b.build().unwrap();
    let out = mdl.solve(&options::Options::default()).unwrap();
    assert_eq!(out.status(), solve::Status::Optimal);
    // Max 2*w - 3*y: w = 2.5, y = 1/3 => 5 - 1 = 4.
    assert_eq!(out.objective(), Some(&rat(4, 1)));
    let sol = out.solution().unwrap();
    assert_eq!(sol.value(x), Some(&rat(5, 4)));
    assert_eq!(sol.value(y), Some(&rat(1, 3)));
    assert_eq!(sol.value(w), Some(&rat(5, 2)));

    // Unbounded continuous model with fractional lower bounds:
    // u >= 0.5 (s_u = 2), v >= 1/3 (s_v = 3), u - 2*v == 0, Maximize u + v.
    // Ray must satisfy du / dv = 2 in original coordinates.
    let mut b_ray = model::Builder::new();
    let u = b_ray
        .add_var(
            model::Bounds::at_least(dec("0.5")).unwrap(),
            model::VarKind::Continuous,
        )
        .unwrap();
    let v = b_ray
        .add_var(
            model::Bounds::at_least(rat(1, 3)).unwrap(),
            model::VarKind::Continuous,
        )
        .unwrap();
    b_ray.add_eq([(u, 1), (v, -2)], 0).unwrap();
    b_ray
        .set_objective(model::Sense::Maximize, [(u, 1), (v, 1)])
        .unwrap();
    let out_ray = b_ray
        .build()
        .unwrap()
        .solve(&options::Options::default())
        .unwrap();
    assert_eq!(out_ray.status(), solve::Status::Unbounded);
    let ray = out_ray.ray().unwrap();
    assert_eq!(ray.get(u), Some(2));
    assert_eq!(ray.get(v), Some(1));
}
