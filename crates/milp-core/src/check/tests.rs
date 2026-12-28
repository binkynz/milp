//! Unit and property tests for the independent checks.

use std::borrow::Cow;

use milp_exact::Rational;
use proptest::prelude::*;

use super::model::Terms;
use super::scaled::Evaluator;
use super::{Error, Rejection, Requirement, dual, farkas, objective, primal, ray};
use crate::coord::{OrigCol, OrigRow};
use crate::domain::{BoundSide, Endpoint, Interval, ObjSense, VarKind};
use crate::index::IndexVec;
use crate::proof::{self, DualBound, Farkas, Ray};
use crate::raw::{RawColumn, RawConstraint, RawObjective, RawProblem, RawRow};
use crate::scale::scale_problem;

const X: OrigCol = OrigCol::new(0);
const Y: OrigCol = OrigCol::new(1);
const R0: OrigRow = OrigRow::new(0);
const R1: OrigRow = OrigRow::new(1);

fn ratio(numerator: i128, denominator: i128) -> Rational {
    Rational::new(numerator, denominator).unwrap()
}

fn int(value: i64) -> Rational {
    Rational::from(value)
}

fn point(values: &[Rational]) -> IndexVec<OrigCol, Rational> {
    IndexVec::try_from_iter(values.iter().cloned()).unwrap()
}

fn at_least_zero() -> Interval<Rational> {
    Interval::new(Endpoint::Finite(Rational::ZERO), Endpoint::Unbounded).unwrap()
}

/// Integer `x >= 0` and continuous `y >= 0`, maximizing `x + y + 1/2` subject to
/// `x/2 + y/3 <= 3/2` and `1/4 <= y - x/2 + x/4`; row 1 repeats a column.
fn mixed() -> RawProblem {
    let mut raw = RawProblem::new("mixed");
    for (name, kind) in [("x", VarKind::Integer), ("y", VarKind::Continuous)] {
        raw.add_col(RawColumn {
            name: name.to_owned(),
            kind,
            bounds: at_least_zero(),
        })
        .unwrap();
    }
    for (constraint, terms) in [
        (
            RawConstraint::Le(ratio(3, 2)),
            vec![(X, ratio(1, 2)), (Y, ratio(1, 3))],
        ),
        (
            RawConstraint::Ge(ratio(1, 4)),
            vec![(X, ratio(-1, 2)), (Y, int(1)), (X, ratio(1, 4))],
        ),
    ] {
        raw.add_row(RawRow {
            name: "row".to_owned(),
            constraint,
            terms,
        })
        .unwrap();
    }
    raw.add_objective(RawObjective {
        name: "gain".to_owned(),
        sense: ObjSense::Maximize,
        offset: ratio(1, 2),
        terms: vec![(X, int(1)), (Y, int(1))],
    })
    .unwrap();
    raw
}

#[test]
fn a_feasible_point_reports_every_objective() {
    let raw = mixed();
    let feasible = point(&[int(1), int(3)]);
    let values = Ok(Ok(vec![ratio(9, 2)]));
    assert_eq!(primal(&raw, &feasible, Requirement::Integral), values);

    let scaled = scale_problem(&raw).unwrap();
    let on_grid = IndexVec::try_from_iter(
        feasible
            .iter()
            .map(|(col, value)| scaled.factors.scale_value(col, value).unwrap()),
    )
    .unwrap();
    let values = primal(&scaled.problem, &on_grid, Requirement::Integral)
        .unwrap()
        .unwrap();
    let value = values.first().unwrap();
    let original = scaled.factors.unscale_objective(0, value);
    assert_eq!(original, Ok(ratio(9, 2)));
}

#[test]
fn violations_name_the_place_and_the_distance() {
    let raw = mixed();
    let check = |x, y| {
        primal(&raw, &point(&[x, y]), Requirement::Integral)
            .unwrap()
            .unwrap_err()
    };
    assert_eq!(
        check(ratio(-1, 7), int(1)),
        Rejection::Bound {
            col: X,
            side: BoundSide::Lower,
            excess: ratio(1, 7)
        }
    );
    let value = ratio(1, 2);
    assert_eq!(
        check(value.clone(), int(1)),
        Rejection::Fractional { col: X, value }
    );
    assert_eq!(
        check(int(1), int(4)),
        Rejection::Row {
            row: R0,
            side: BoundSide::Upper,
            excess: ratio(1, 3)
        }
    );
    assert_eq!(
        check(int(1), ratio(1, 3)),
        Rejection::Row {
            row: R1,
            side: BoundSide::Lower,
            excess: ratio(1, 6)
        }
    );
    let short = primal(&raw, &point(&[int(0)]), Requirement::Integral);
    assert_eq!(
        short,
        Err(Error::PointLength {
            expected: 2,
            actual: 1
        })
    );
    let fractional = point(&[ratio(1, 2), int(1)]);
    assert_eq!(
        primal(&raw, &fractional, Requirement::Relaxed),
        Ok(Ok(vec![int(2)]))
    );
}

#[test]
fn a_violation_below_any_float_resolution_is_found() {
    let mut raw = mixed();
    let tiny = Rational::ONE.mul_pow2(-400);
    let limit = RawConstraint::Le(int(3));
    raw.rows.get_mut(R0).unwrap().constraint = limit;
    raw.rows.get_mut(R0).unwrap().terms = vec![(Y, int(1))];
    let past = point(&[int(1), int(3) + &tiny]);
    assert_eq!(
        primal(&raw, &past, Requirement::Integral),
        Ok(Err(Rejection::Row {
            row: R0,
            side: BoundSide::Upper,
            excess: tiny
        }))
    );
}

#[test]
fn binary_columns_stay_within_zero_and_one_and_reject_disjoint_bounds() {
    let mut raw = mixed();
    raw.cols.get_mut(X).unwrap().kind = VarKind::Binary;
    raw.cols.get_mut(X).unwrap().bounds = Interval::unbounded();
    for (value, side) in [(-1, BoundSide::Lower), (2, BoundSide::Upper)] {
        let excess = Rational::ONE;
        assert_eq!(
            primal(&raw, &point(&[int(value), int(1)]), Requirement::Integral),
            Ok(Err(Rejection::Bound {
                col: X,
                side,
                excess
            }))
        );
    }

    // Disjoint bounds like [2, 5] or [-3, -1] must fail model validation instead of clamping one side.
    for (lo, hi) in [(2, 5), (-3, -1)] {
        raw.cols.get_mut(X).unwrap().bounds =
            Interval::new(Endpoint::Finite(int(lo)), Endpoint::Finite(int(hi))).unwrap();
        assert_eq!(
            primal(&raw, &point(&[int(0), int(1)]), Requirement::Integral),
            Err(Error::InvalidBinaryBounds { col: X })
        );
    }
}

#[test]
fn objective_claims_must_be_exact() {
    let raw = mixed();
    let at = point(&[int(1), int(3)]);
    assert_eq!(objective(&raw, 0, &at, &ratio(9, 2)), Ok(Ok(())));
    let claimed = ratio(9, 2) + Rational::ONE.mul_pow2(-90);
    assert_eq!(
        objective(&raw, 0, &at, &claimed),
        Ok(Err(Rejection::Objective {
            actual: ratio(9, 2),
            claimed
        }))
    );
    assert_eq!(
        objective(&raw, 1, &at, &Rational::ZERO),
        Err(Error::UnknownObjective { index: 1 })
    );
}

#[test]
fn dual_bounds_hold_on_the_raw_model() {
    let raw = mixed();
    // Three times row 0 is 3x/2 + y <= 9/2, which covers x + y because x >= 0.
    let multipliers = vec![(R0, int(3))];
    let certificate = DualBound::new(0, int(5), multipliers.clone()).unwrap();
    assert_eq!(dual(&raw, &certificate), Ok(Ok(int(5))));
    let claimed = ratio(49, 10);
    let certificate = DualBound::new(0, claimed.clone(), multipliers).unwrap();
    assert_eq!(
        dual(&raw, &certificate),
        Ok(Err(Rejection::Proof(proof::Error::WeakBound {
            implied: int(5),
            claimed
        })))
    );

    let refuse = |multipliers| {
        let certificate = DualBound::new(0, int(100), multipliers).unwrap();
        dual(&raw, &certificate).unwrap().unwrap_err()
    };
    let side = BoundSide::Upper;
    assert_eq!(
        refuse(vec![(R0, int(1))]),
        Rejection::Proof(proof::Error::MissingBound { col: X, side })
    );
    assert_eq!(
        refuse(vec![(R0, int(3)), (R1, int(1))]),
        Rejection::Proof(proof::Error::MissingSide { row: R1, side })
    );
    let row = OrigRow::new(2);
    assert_eq!(
        refuse(vec![(row, int(1))]),
        Rejection::Proof(proof::Error::UnknownRow { row })
    );
}

#[test]
fn farkas_proofs_hold_on_the_raw_model() {
    let mut raw = mixed();
    let certificate = Farkas::new(vec![(R0, int(-3)), (R1, int(1))]).unwrap();
    assert!(matches!(
        farkas(&raw, &certificate),
        Ok(Err(Rejection::Proof(
            proof::Error::MissingBound { .. } | proof::Error::NoContradiction { .. }
        )))
    ));
    // y - x/4 >= 5 while 3x/2 + y <= 9/2.
    raw.rows.get_mut(R1).unwrap().constraint = RawConstraint::Ge(int(5));
    assert_eq!(farkas(&raw, &certificate), Ok(Ok(ratio(1, 2))));
}

#[test]
fn rays_hold_on_the_raw_model() {
    let mut raw = mixed();
    let along = |x: i64, y: i64| Ray::new(vec![(X, int(x)), (Y, int(y))]).unwrap();
    assert_eq!(
        ray(&raw, 0, &along(1, 1)),
        Ok(Err(Rejection::Proof(proof::Error::RayCrossesRow {
            row: R0,
            side: BoundSide::Upper
        })))
    );
    raw.rows.get_mut(R0).unwrap().constraint = RawConstraint::Free;
    assert_eq!(ray(&raw, 0, &along(1, 1)), Ok(Ok(int(2))));
    assert_eq!(
        ray(&raw, 0, &along(5, 1)),
        Ok(Err(Rejection::Proof(proof::Error::RayCrossesRow {
            row: R1,
            side: BoundSide::Lower
        })))
    );
    assert_eq!(
        ray(&raw, 0, &along(-1, 1)),
        Ok(Err(Rejection::Proof(proof::Error::RayCrossesBound {
            col: X,
            side: BoundSide::Lower
        })))
    );
    raw.objectives.first_mut().unwrap().sense = ObjSense::Minimize;
    assert_eq!(
        ray(&raw, 0, &along(1, 1)),
        Ok(Err(Rejection::Proof(proof::Error::RayNotImproving {
            slope: int(2)
        })))
    );
    let col = OrigCol::new(2);
    let unknown = Ray::new(vec![(col, int(1))]).unwrap();
    assert_eq!(
        ray(&raw, 0, &unknown),
        Ok(Err(Rejection::Proof(proof::Error::UnknownCol { col })))
    );
}

#[test]
fn unknown_columns_in_raw_rows_are_reported() {
    let mut raw = mixed();
    let col = OrigCol::new(9);
    raw.rows.get_mut(R0).unwrap().terms.push((col, int(1)));
    assert_eq!(
        primal(&raw, &point(&[int(0), int(1)]), Requirement::Integral),
        Err(Error::UnknownCol { col })
    );
}

/// Sums the products one by one over rationals.
fn naive(factors: &[(Rational, Rational)]) -> Rational {
    let mut sum = Rational::ZERO;
    for (coefficient, value) in factors {
        sum += coefficient * value;
    }
    sum
}

/// Checks value and comparisons of the evaluator against [`naive`].
fn assert_evaluates(factors: &[(Rational, Rational)], limit: &Rational) {
    let point = IndexVec::try_from_iter(factors.iter().map(|(_, value)| value.clone())).unwrap();
    let terms: Terms<'_, OrigCol> = (0..)
        .map(OrigCol::new)
        .zip(factors)
        .map(|(col, (coefficient, _))| (col, Cow::Borrowed(coefficient)))
        .collect();
    let expected = naive(factors);
    let activity = Evaluator::new(&point).dot(&terms).unwrap();
    assert_eq!(activity.value(), expected);
    assert_eq!(activity.compare(limit), expected.cmp(limit));
    assert!(activity.compare(&expected).is_eq());
    let tiny = Rational::ONE.mul_pow2(-90);
    assert!(activity.compare(&(&expected - &tiny)).is_gt());
    assert!(activity.compare(&(&expected + &tiny)).is_lt());
}

#[test]
fn evaluation_survives_the_ends_of_the_fixed_widths() {
    let least = Rational::from(i128::MIN);
    let greatest = Rational::from(i128::MAX);
    let beyond = Rational::ONE.mul_pow2(500);
    let smallest = ratio(1, i128::MAX);
    let extremes = [
        Rational::ZERO,
        Rational::ONE,
        ratio(1, 3),
        least,
        greatest,
        beyond.clone(),
        -beyond,
        Rational::ONE.mul_pow2(-500),
        smallest,
        Rational::ONE.mul_pow2(-126),
    ];
    for first in &extremes {
        for second in &extremes {
            let factors = [
                (first.clone(), second.clone()),
                (second.clone(), second.clone()),
                (ratio(-1, 5), first.clone()),
            ];
            for limit in &extremes {
                assert_evaluates(&factors, limit);
            }
        }
    }
    assert_evaluates(&[], &Rational::ZERO);
}

/// Rationals whose parts range from a few bits to beyond a word, with dyadic, decimal, and
/// arbitrary denominators.
fn arbitrary_value() -> impl Strategy<Value = Rational> {
    let decimal = (any::<i32>(), 0_u32..12)
        .prop_map(|(numerator, digits)| ratio(i128::from(numerator), 10_i128.pow(digits)));
    prop_oneof![
        (-9_i64..=9).prop_map(Rational::from),
        decimal,
        (any::<i64>(), -140_i32..140)
            .prop_map(|(numerator, shift)| Rational::from(numerator).mul_pow2(shift)),
        (any::<i128>(), 1..=i128::MAX)
            .prop_map(|(numerator, denominator)| ratio(numerator, denominator)),
    ]
}

proptest! {
    #[test]
    fn scaled_evaluation_matches_rational_arithmetic(
        factors in prop::collection::vec((arbitrary_value(), arbitrary_value()), 0..8),
        limit in arbitrary_value(),
    ) {
        assert_evaluates(&factors, &limit);
    }
}
