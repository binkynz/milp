//! Unit tests for checked model construction, holds, and lexicographic metadata.

use milp_core::{domain, invariant};

use crate::{exact, model, options, solve};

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
            b.add_indicator(
                lit,
                active_on,
                model::LinearLe::new([(x, coeff)], rhs).unwrap(),
            )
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
            .add_indicator(lit, active_on, model::LinearLe::new([(x, 1)], 0).unwrap())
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
                b.add_indicator(
                    lit,
                    active_on,
                    model::LinearLe::new([(x, bad)], rhs).unwrap()
                ),
                Err(model::BuildError::CoefficientLimitExceeded { coefficient: bad })
            );

            let mut b_slack0 = model::Builder::new();
            let lit0 = b_slack0.add_binary().unwrap();
            let x0 = b_slack0.add_binary().unwrap();
            let rhs0 = if bad > 0 { bad } else { 0 };
            assert_eq!(
                b_slack0.add_indicator(
                    lit0,
                    active_on,
                    model::LinearLe::new([(x0, bad)], rhs0).unwrap()
                ),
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
            model::LinearLe::new([(x_one, 1)], 0).unwrap(),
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
            model::LinearLe::new([(x_zero, 1)], 0).unwrap(),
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
            model::LinearLe::new([(foreign_var, LIMIT + 1)], 0).unwrap(),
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
