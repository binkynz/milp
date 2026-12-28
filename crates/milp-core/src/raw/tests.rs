//! Unit tests for the unscaled rational model.

use milp_exact::Rational;

use super::{RawColumn, RawConstraint, RawLevel, RawObjective, RawProblem, RawRow};
use crate::coord::{ObjectiveId, OrigCol, OrigRow};
use crate::domain::{Endpoint, Interval, ObjSense, RelSense, VarKind};
use crate::problem;
use crate::scale::Error;

fn ratio(numerator: i128, denominator: i128) -> Rational {
    Rational::new(numerator, denominator).unwrap()
}

fn column(kind: VarKind, bounds: Interval<Rational>) -> RawColumn {
    RawColumn {
        name: "x".to_owned(),
        kind,
        bounds,
    }
}

fn row(constraint: RawConstraint, terms: Vec<(OrigCol, Rational)>) -> RawRow {
    RawRow {
        name: "r".to_owned(),
        constraint,
        terms,
    }
}

fn objective(terms: Vec<(OrigCol, Rational)>) -> RawObjective {
    RawObjective {
        name: "cost".to_owned(),
        sense: ObjSense::Minimize,
        offset: Rational::ZERO,
        terms,
    }
}

#[test]
fn an_empty_problem_is_valid() {
    let problem = RawProblem::new("empty");
    assert_eq!(problem.name, "empty");
    assert_eq!(problem.validate(), Ok(()));
}

#[test]
fn constraints_report_sense_rhs_and_endpoints() {
    let (one, two) = (Rational::ONE, ratio(2, 1));
    let range = RawConstraint::Range {
        lower: one.clone(),
        upper: two.clone(),
    };
    let cases = [
        (RawConstraint::Le(one.clone()), Some(RelSense::Le)),
        (RawConstraint::Eq(one.clone()), Some(RelSense::Eq)),
        (RawConstraint::Ge(one.clone()), Some(RelSense::Ge)),
        (range, None),
        (RawConstraint::Free, None),
    ];
    for (constraint, sense) in &cases {
        assert_eq!(constraint.sense(), *sense);
        assert_eq!(constraint.rhs(), sense.map(|_| &one));
    }
    assert_eq!(
        cases.each_ref().map(|(constraint, _)| constraint.sides()),
        [
            (Endpoint::Unbounded, Endpoint::Finite(&one)),
            (Endpoint::Finite(&one), Endpoint::Finite(&one)),
            (Endpoint::Finite(&one), Endpoint::Unbounded),
            (Endpoint::Finite(&one), Endpoint::Finite(&two)),
            (Endpoint::Unbounded, Endpoint::Unbounded),
        ]
    );
}

#[test]
fn merging_adds_duplicates_exactly_and_drops_zeros() {
    let (a, b, c) = (OrigCol::new(0), OrigCol::new(1), OrigCol::new(2));
    let terms = [
        (c, ratio(1, 3)),
        (a, ratio(1, 2)),
        (c, ratio(1, 6)),
        (a, ratio(-1, 2)),
        (b, Rational::ZERO),
    ];
    assert_eq!(RawProblem::merge_terms(&terms), vec![(c, ratio(1, 2))]);
}

#[test]
fn unknown_columns_are_rejected_in_rows_and_objectives() {
    let col = OrigCol::new(1);
    let terms = vec![(col, Rational::ONE)];
    let mut in_row = RawProblem::new("m");
    in_row
        .add_col(column(VarKind::Continuous, Interval::unbounded()))
        .unwrap();
    let mut in_objective = in_row.clone();

    in_row
        .add_row(row(RawConstraint::Free, terms.clone()))
        .unwrap();
    assert_eq!(
        in_row.validate(),
        Err(Error::Problem(problem::Error::InvalidColIndex {
            name: "r".to_owned(),
            col
        }))
    );

    in_objective.add_objective(objective(terms)).unwrap();
    assert_eq!(
        in_objective.validate(),
        Err(Error::Problem(problem::Error::InvalidColIndex {
            name: "cost".to_owned(),
            col
        }))
    );
}

#[test]
fn an_inverted_range_is_rejected_and_a_point_range_is_not() {
    let check = |lower, upper| {
        let mut problem = RawProblem::new("m");
        let constraint = RawConstraint::Range { lower, upper };
        problem.add_row(row(constraint, Vec::new())).unwrap();
        problem.validate()
    };
    assert_eq!(check(ratio(1, 3), ratio(1, 3)), Ok(()));
    assert_eq!(
        check(ratio(1, 2), ratio(1, 3)),
        Err(Error::InvertedRange {
            row: OrigRow::new(0),
            name: "r".to_owned()
        })
    );
}

#[test]
fn binary_bounds_must_stay_within_zero_and_one() {
    let check = |bounds| {
        let mut problem = RawProblem::new("m");
        problem.add_col(column(VarKind::Binary, bounds)).unwrap();
        problem.validate()
    };
    let finite = |lower: Rational, upper: Rational| {
        Interval::new(Endpoint::Finite(lower), Endpoint::Finite(upper)).unwrap()
    };
    let error = Err(Error::Problem(problem::Error::InvalidBinaryBound {
        name: "x".to_owned(),
    }));
    assert_eq!(check(finite(Rational::ZERO, Rational::ONE)), Ok(()));
    assert_eq!(check(Interval::point(Rational::ONE)), Ok(()));
    assert_eq!(check(finite(Rational::ZERO, ratio(3, 2))), error);
    assert_eq!(check(finite(ratio(-1, 1), Rational::ONE)), error);
    assert_eq!(check(Interval::unbounded()), error);
}

#[test]
fn levels_need_a_known_objective_and_a_positive_weight() {
    let check = |objective_index: u32, weight| {
        let mut problem = RawProblem::new("m");
        problem.add_objective(objective(Vec::new())).unwrap();
        problem.levels.push(RawLevel {
            priority: 1,
            weight,
            objective: ObjectiveId::new(objective_index),
        });
        problem.validate()
    };
    assert_eq!(check(0, ratio(1, 7)), Ok(()));
    assert_eq!(
        check(1, Rational::ONE),
        Err(Error::Problem(problem::Error::InvalidObjectiveIndex {
            index: 1
        }))
    );
    for weight in [Rational::ZERO, ratio(-1, 2)] {
        assert_eq!(
            check(0, weight),
            Err(Error::Problem(problem::Error::NonPositiveWeight {
                index: 0
            }))
        );
    }
}
