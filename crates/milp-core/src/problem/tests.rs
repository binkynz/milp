//! Unit tests for the integer problem and its builder.

use milp_exact::Rational;

use super::{Builder, Column, Constraint, ConstraintKind, Error, Level, Objective, Problem};
use crate::coord::{ObjectiveId, OrigCol, OrigRow};
use crate::domain::{Endpoint, Interval, ObjSense, RelSense, VarKind};
use crate::index::IndexVec;
use crate::row_origin::RowRef;
use crate::scale::{BOUND_LIMIT, COEFFICIENT_LIMIT};

fn finite(lower: i64, upper: i64) -> Interval<i64> {
    Interval::new(Endpoint::Finite(lower), Endpoint::Finite(upper)).unwrap()
}

fn column(kind: VarKind, bounds: Interval<i64>) -> Column {
    Column {
        name: "x".to_owned(),
        kind,
        bounds,
    }
}

fn row(kind: ConstraintKind, terms: Vec<(OrigCol, i64)>) -> Constraint {
    Constraint {
        name: "r".to_owned(),
        origin: RowRef::Original(OrigRow::new(0)),
        kind,
        terms,
    }
}

fn objective(offset: Rational, terms: Vec<(OrigCol, i64)>) -> Objective {
    Objective {
        name: "cost".to_owned(),
        sense: ObjSense::Maximize,
        offset,
        terms,
    }
}

fn point(values: &[(i128, i128)]) -> IndexVec<OrigCol, Rational> {
    IndexVec::try_from_iter(
        values
            .iter()
            .map(|&(numerator, denominator)| Rational::new(numerator, denominator).unwrap()),
    )
    .unwrap()
}

/// Integer `x` in `[0, 10]`, continuous `y >= 0`, and `1 <= 2x - 3y <= 4`.
fn sample() -> Problem {
    let mut builder = Builder::new("sample");
    let x = builder
        .add_col(column(VarKind::Integer, finite(0, 10)))
        .unwrap();
    let non_negative = Interval::new(Endpoint::Finite(0), Endpoint::Unbounded).unwrap();
    let y = builder
        .add_col(column(VarKind::Continuous, non_negative))
        .unwrap();
    let range = ConstraintKind::Range { lower: 1, upper: 4 };
    builder.add_row(row(range, vec![(y, -3), (x, 2)])).unwrap();
    builder
        .add_objective(objective(Rational::new(1, 2).unwrap(), vec![(x, 5)]))
        .unwrap();
    builder.build().unwrap()
}

#[test]
fn an_empty_problem_builds() {
    let problem = Builder::new("empty").build().unwrap();
    assert_eq!(problem.metadata().name, "empty");
    assert!(problem.cols().is_empty());
    assert_eq!(problem.is_feasible(&IndexVec::new()), Ok(true));
}

#[test]
fn metadata_keeps_the_name_and_tables_report_counts() {
    let problem = sample();
    assert_eq!(problem.metadata().name, "sample");
    assert_eq!(
        (
            problem.cols().len(),
            problem.rows().len(),
            problem.objectives().len(),
        ),
        (2, 1, 1)
    );
}

#[test]
fn terms_are_sorted_merged_and_cleared_of_zeros() {
    let mut builder = Builder::new("m");
    let [a, b, c] = [(); 3].map(|()| {
        builder
            .add_col(column(VarKind::Integer, finite(0, 1)))
            .unwrap()
    });
    let terms = vec![(c, 4), (a, i64::MAX), (b, 0), (c, 3), (a, -i64::MAX)];
    let merged = vec![(b, 1), (c, 7)];
    let terms = [terms, vec![(b, 1)]].concat();
    builder
        .add_row(row(ConstraintKind::Le(1), terms.clone()))
        .unwrap();
    builder
        .add_objective(objective(Rational::ZERO, terms))
        .unwrap();
    let problem = builder.build().unwrap();
    assert_eq!(
        problem.rows().get(OrigRow::new(0)).unwrap().terms,
        merged.clone()
    );
    assert_eq!(problem.objectives().first().unwrap().terms, merged);
}

#[test]
fn coefficients_are_limited_after_merging() {
    let check = |values: &[i64]| {
        let mut builder = Builder::new("m");
        let col = builder
            .add_col(column(VarKind::Integer, finite(0, 1)))
            .unwrap();
        let terms = values.iter().map(|&value| (col, value)).collect();
        builder
            .add_row(row(ConstraintKind::Le(1), terms))
            .map(|_| ())
    };
    assert_eq!(check(&[COEFFICIENT_LIMIT]), Ok(()));
    assert_eq!(check(&[-COEFFICIENT_LIMIT]), Ok(()));
    assert_eq!(check(&[COEFFICIENT_LIMIT + 1, -1]), Ok(()));
    assert_eq!(
        check(&[-COEFFICIENT_LIMIT, -1]),
        Err(Error::CoefficientLimit {
            name: "r".to_owned(),
            col: OrigCol::new(0),
            value: -i128::from(COEFFICIENT_LIMIT) - 1,
        })
    );
}

#[test]
fn unknown_columns_are_rejected() {
    let col = OrigCol::new(0);
    let mut builder = Builder::new("m");
    assert_eq!(
        builder.add_row(row(ConstraintKind::Le(1), vec![(col, 0)])),
        Err(Error::InvalidColIndex {
            name: "r".to_owned(),
            col
        })
    );
    assert_eq!(
        builder.add_objective(objective(Rational::ZERO, vec![(col, 1)])),
        Err(Error::InvalidColIndex {
            name: "cost".to_owned(),
            col
        })
    );
}

#[test]
fn column_bounds_are_limited() {
    let add = |kind, bounds| Builder::new("m").add_col(column(kind, bounds)).map(|_| ());
    let widest = finite(-BOUND_LIMIT, BOUND_LIMIT);
    assert_eq!(add(VarKind::Integer, widest), Ok(()));
    assert_eq!(add(VarKind::Continuous, Interval::unbounded()), Ok(()));
    for value in [BOUND_LIMIT + 1, i64::MIN] {
        assert_eq!(
            add(VarKind::Continuous, Interval::point(value)),
            Err(Error::BoundLimit {
                name: "x".to_owned(),
                value
            })
        );
    }
}

#[test]
fn binary_columns_stay_within_zero_and_one() {
    let add = |bounds| {
        Builder::new("m")
            .add_col(column(VarKind::Binary, bounds))
            .map(|_| ())
    };
    let error = Err(Error::InvalidBinaryBound {
        name: "x".to_owned(),
    });
    assert_eq!(add(finite(0, 1)), Ok(()));
    assert_eq!(add(finite(1, 1)), Ok(()));
    assert_eq!(add(finite(0, 2)), error);
    assert_eq!(add(finite(-1, 1)), error);
    assert_eq!(add(Interval::unbounded()), error);
}

#[test]
fn row_sides_are_limited_and_ordered() {
    let add = |kind| Builder::new("m").add_row(row(kind, Vec::new())).map(|_| ());
    assert_eq!(add(ConstraintKind::Eq(-BOUND_LIMIT)), Ok(()));
    assert_eq!(add(ConstraintKind::Range { lower: 2, upper: 2 }), Ok(()));
    assert_eq!(
        add(ConstraintKind::Range { lower: 3, upper: 2 }),
        Err(Error::InvertedRange {
            name: "r".to_owned(),
            lower: 3,
            upper: 2
        })
    );
    let value = BOUND_LIMIT + 1;
    for kind in [
        ConstraintKind::Le(value),
        ConstraintKind::Ge(value),
        ConstraintKind::Range {
            lower: 0,
            upper: value,
        },
    ] {
        assert_eq!(
            add(kind),
            Err(Error::BoundLimit {
                name: "r".to_owned(),
                value
            })
        );
    }
}

#[test]
fn levels_are_validated_and_ordered_by_priority() {
    let level = |priority, objective: u32, weight: i32| Level {
        priority,
        weight: Rational::from(weight),
        objective: ObjectiveId::new(objective),
    };
    let build = |levels: &[Level]| -> Result<Problem, Error> {
        let mut builder = Builder::new("m");
        for entry in levels {
            builder.add_level(entry.clone());
        }
        for _ in 0..3 {
            builder.add_objective(objective(Rational::ZERO, Vec::new()))?;
        }
        builder.build()
    };
    let problem = build(&[level(1, 0, 1), level(5, 1, 2), level(1, 2, 3)]).unwrap();
    let order: Vec<_> = problem
        .levels()
        .iter()
        .map(|entry| (entry.priority, entry.objective))
        .collect();
    assert_eq!(
        order,
        vec![
            (5, ObjectiveId::new(1)),
            (1, ObjectiveId::new(0)),
            (1, ObjectiveId::new(2)),
        ]
    );

    assert_eq!(
        build(&[level(1, 3, 1)]),
        Err(Error::InvalidObjectiveIndex { index: 3 })
    );
    assert_eq!(
        build(&[level(1, 0, 0)]),
        Err(Error::NonPositiveWeight { index: 0 })
    );
}

#[test]
fn constraint_kinds_test_wide_activities() {
    let range = ConstraintKind::Range {
        lower: -1,
        upper: 1,
    };
    assert_eq!(ConstraintKind::Le(2).sense(), Some(RelSense::Le));
    assert_eq!(ConstraintKind::Eq(2).rhs(), Some(2));
    assert_eq!((range.sense(), range.rhs()), (None, None));

    assert!(ConstraintKind::Le(2).contains(i128::MIN));
    assert!(!ConstraintKind::Le(2).contains(3));
    assert!(ConstraintKind::Ge(2).contains(i128::MAX));
    assert!(!ConstraintKind::Ge(2).contains(1));
    assert!(ConstraintKind::Eq(2).contains(2));
    assert!(!ConstraintKind::Eq(2).contains(1));
    assert_eq!(
        [-2, -1, 1, 2].map(|activity| range.contains(activity)),
        [false, true, true, false]
    );
}

#[test]
fn feasibility_checks_rows_bounds_and_integrality() {
    let problem = sample();
    // 2 * 2 - 3 * 1 = 1 sits on the lower side; anything more in `y` falls below it.
    assert_eq!(problem.is_feasible(&point(&[(2, 1), (1, 1)])), Ok(true));
    assert_eq!(
        problem.is_feasible(&point(&[(2, 1), (1_000_000_001, 1_000_000_000)])),
        Ok(false)
    );
    assert_eq!(problem.is_feasible(&point(&[(3, 2), (0, 1)])), Ok(false));
    // The row holds here, so only the bound on `y` rejects the point.
    assert_eq!(problem.is_feasible(&point(&[(0, 1), (-1, 1)])), Ok(false));
    assert_eq!(
        problem.is_feasible(&point(&[(2, 1)])),
        Err(Error::PointLength {
            expected: 2,
            actual: 1
        })
    );
}

#[test]
fn activities_and_objectives_are_exact_beyond_machine_words() {
    let problem = sample();
    let row = problem.rows().get(OrigRow::new(0)).unwrap();
    let doubled = Rational::from(i128::MAX) + Rational::from(i128::MAX);
    assert_eq!(
        row.activity(&point(&[(i128::MAX, 1), (1, 3)])),
        Ok(doubled - Rational::ONE)
    );

    let cost = problem.objectives().first().unwrap();
    assert_eq!(
        cost.value(&point(&[(1, 5), (0, 1)])),
        Ok(Rational::new(3, 2).unwrap())
    );
    assert_eq!(
        cost.value(&IndexVec::new()),
        Err(Error::InvalidColIndex {
            name: "cost".to_owned(),
            col: OrigCol::new(0)
        })
    );
}
