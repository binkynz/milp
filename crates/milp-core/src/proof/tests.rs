//! Unit tests for Farkas, dual bound, ray, and VIPR certificates.

use std::collections::BTreeMap;

use milp_exact::Rational;

use super::vipr::{Certificate, Derivation, Fact, FactId, Goal, ProofStep, Solution, Statement};
use super::{DualBound, Error, Farkas, Ray};
use crate::coord::{OrigCol, OrigRow};
use crate::domain::{BoundSide, Endpoint, Interval, ObjSense, RelSense, VarKind};
use crate::problem::{Builder, Column, Constraint, ConstraintKind, Objective, Problem};
use crate::row_origin::RowRef;

const X: OrigCol = OrigCol::new(0);
const Y: OrigCol = OrigCol::new(1);

fn int(value: i64) -> Rational {
    Rational::from(value)
}

fn half(numerator: i128) -> Rational {
    Rational::new(numerator, 2).unwrap()
}

fn row(id: u32, multiplier: i64) -> (OrigRow, Rational) {
    (OrigRow::new(id), int(multiplier))
}

fn fact(id: u32) -> FactId {
    FactId::new(id)
}

fn at_least(lower: i64) -> Interval<i64> {
    Interval::new(Endpoint::Finite(lower), Endpoint::Unbounded).unwrap()
}

fn within(lower: i64, upper: i64) -> Interval<i64> {
    Interval::new(Endpoint::Finite(lower), Endpoint::Finite(upper)).unwrap()
}

type Costs = (ObjSense, i64, Vec<(OrigCol, i64)>);

fn problem(
    cols: &[(VarKind, Interval<i64>)],
    rows: &[(ConstraintKind, Vec<(OrigCol, i64)>)],
    (sense, offset, costs): Costs,
) -> Problem {
    let mut builder = Builder::new("test");
    for (index, &(kind, bounds)) in cols.iter().enumerate() {
        let name = format!("x{index}");
        builder.add_col(Column { name, kind, bounds }).unwrap();
    }
    for (id, (kind, terms)) in (0..).zip(rows) {
        builder
            .add_row(Constraint {
                name: format!("r{id}"),
                origin: RowRef::Original(OrigRow::new(id)),
                kind: *kind,
                terms: terms.clone(),
            })
            .unwrap();
    }
    builder
        .add_objective(Objective {
            name: "cost".to_owned(),
            sense,
            offset: int(offset),
            terms: costs,
        })
        .unwrap();
    builder.build().unwrap()
}

/// `x, y >= 0` with `x + y <= 4` and `x - y = 1`, maximizing `2x + y + 10`; the optimum is `16.5`.
fn bounded() -> Problem {
    problem(
        &[
            (VarKind::Continuous, at_least(0)),
            (VarKind::Continuous, at_least(0)),
        ],
        &[
            (ConstraintKind::Le(4), vec![(X, 1), (Y, 1)]),
            (ConstraintKind::Eq(1), vec![(X, 1), (Y, -1)]),
        ],
        (ObjSense::Maximize, 10, vec![(X, 2), (Y, 1)]),
    )
}

#[test]
fn multipliers_and_entries_must_be_canonical() {
    let order = Error::UnorderedRow {
        row: OrigRow::new(1),
    };
    assert_eq!(Farkas::new(vec![row(1, 1), row(1, 1)]), Err(order.clone()));
    assert_eq!(Farkas::new(vec![row(2, 1), row(1, 1)]), Err(order));
    let zero = Error::ZeroMultiplier {
        row: OrigRow::new(0),
    };
    assert_eq!(DualBound::new(0, int(0), vec![row(0, 0)]), Err(zero));
    let entries = vec![(Y, int(1)), (X, int(1))];
    assert_eq!(Ray::new(entries), Err(Error::UnorderedCol { col: X }));
    let zero = vec![(X, int(0))];
    assert_eq!(Ray::new(zero), Err(Error::ZeroStep { col: X }));
}

#[test]
fn dual_bounds_follow_the_objective_sense() {
    let problem = bounded();
    let multipliers = vec![(OrigRow::new(0), half(3)), (OrigRow::new(1), half(1))];
    let certificate = DualBound::new(0, half(33), multipliers.clone()).unwrap();
    assert_eq!(certificate.verify(&problem), Ok(half(33)));
    let loose = DualBound::new(0, int(100), multipliers.clone()).unwrap();
    assert_eq!(loose.verify(&problem), Ok(half(33)));
    let tight = DualBound::new(0, int(16), multipliers).unwrap();
    assert_eq!(
        tight.verify(&problem),
        Err(Error::WeakBound {
            implied: half(33),
            claimed: int(16)
        })
    );
}

#[test]
fn dual_bounds_need_the_sides_and_bounds_they_use() {
    let problem = bounded();
    let verify = |index, multipliers| {
        let certificate = DualBound::new(index, int(100), multipliers).unwrap();
        certificate.verify(&problem).unwrap_err()
    };
    assert_eq!(verify(1, vec![]), Error::UnknownObjective { index: 1 });
    assert_eq!(
        verify(0, vec![]),
        Error::MissingBound {
            col: X,
            side: BoundSide::Upper
        }
    );
    assert_eq!(
        verify(0, vec![row(0, -1)]),
        Error::MissingSide {
            row: OrigRow::new(0),
            side: BoundSide::Lower
        }
    );
    let unknown = OrigRow::new(7);
    assert_eq!(
        verify(0, vec![row(7, 1)]),
        Error::UnknownRow { row: unknown }
    );
}

#[test]
fn farkas_needs_a_strict_contradiction() {
    let sum = vec![(X, 1), (Y, 1)];
    let build = |upper| {
        let cols = [(VarKind::Continuous, within(0, 1)); 2];
        let rows = [(ConstraintKind::Ge(upper), sum.clone())];
        problem(&cols, &rows, (ObjSense::Minimize, 0, vec![]))
    };
    let certificate = Farkas::new(vec![row(0, 2)]).unwrap();
    assert_eq!(certificate.verify(&build(3)), Ok(int(2)));
    assert_eq!(
        certificate.verify(&build(2)),
        Err(Error::NoContradiction { bound: int(0) })
    );
    let empty = Farkas::new(vec![]).unwrap();
    assert_eq!(
        empty.verify(&build(3)),
        Err(Error::NoContradiction { bound: int(0) })
    );
}

#[test]
fn rays_respect_bounds_and_rows_and_improve() {
    let build = |sense| {
        problem(
            &[
                (VarKind::Integer, at_least(0)),
                (VarKind::Continuous, at_least(0)),
            ],
            &[(ConstraintKind::Le(4), vec![(X, 1), (Y, -2)])],
            (sense, 0, vec![(X, 1), (Y, -1)]),
        )
    };
    let maximize = build(ObjSense::Maximize);
    let ray = |x: i64, y: i64| {
        let entries = [(X, int(x)), (Y, int(y))];
        Ray::new(entries.into_iter().filter(|(_, v)| !v.is_zero()).collect()).unwrap()
    };
    assert_eq!(ray(2, 1).verify(&maximize, 0), Ok(int(1)));
    assert_eq!(
        ray(2, 1).verify(&build(ObjSense::Minimize), 0),
        Err(Error::RayNotImproving { slope: int(1) })
    );
    for sense in [ObjSense::Minimize, ObjSense::Maximize] {
        assert_eq!(
            ray(1, 1).verify(&build(sense), 0),
            Err(Error::RayNotImproving { slope: int(0) })
        );
    }
    assert_eq!(
        ray(3, 1).verify(&maximize, 0),
        Err(Error::RayCrossesRow {
            row: OrigRow::new(0),
            side: BoundSide::Upper
        })
    );
    assert_eq!(
        ray(0, -1).verify(&maximize, 0),
        Err(Error::RayCrossesBound {
            col: Y,
            side: BoundSide::Lower
        })
    );
    assert_eq!(
        ray(0, 0).verify(&maximize, 0),
        Err(Error::RayNotImproving { slope: int(0) })
    );
    assert_eq!(
        ray(2, 1).verify(&maximize, 3),
        Err(Error::UnknownObjective { index: 3 })
    );
}

fn statement(terms: &[(OrigCol, i64)], sense: RelSense, rhs: Rational) -> Statement {
    let terms = terms.iter().map(|&(col, value)| (col, int(value)));
    Statement::new(terms, sense, rhs)
}

#[test]
fn statements_merge_terms_and_compare_by_dominance() {
    use RelSense::{Eq, Ge, Le};
    let merged = statement(&[(Y, 1), (X, 2), (X, -2), (Y, 1)], Le, int(3));
    assert_eq!(merged.terms(), [(Y, int(2))]);

    let on_x = |sense, rhs| statement(&[(X, 1)], sense, int(rhs));
    for (first, second, expected) in [
        (on_x(Le, 2), on_x(Le, 3), true),
        (on_x(Le, 3), on_x(Le, 2), false),
        (on_x(Ge, 3), on_x(Ge, 2), true),
        (on_x(Ge, 2), on_x(Ge, 3), false),
        (on_x(Eq, 2), on_x(Le, 2), true),
        (on_x(Eq, 2), on_x(Ge, 3), false),
        (on_x(Eq, 2), on_x(Eq, 2), true),
        (on_x(Le, 2), on_x(Eq, 2), false),
        (on_x(Le, 2), on_x(Ge, 2), false),
        (on_x(Le, 2), statement(&[(Y, 1)], Le, int(2)), false),
        (statement(&[], Ge, half(1)), on_x(Eq, 5), true),
        (statement(&[], Eq, int(1)), on_x(Eq, 5), true),
        (statement(&[], Ge, int(0)), on_x(Le, 5), false),
        (on_x(Le, 2), statement(&[], Le, int(0)), true),
        (on_x(Le, 2), statement(&[], Ge, int(1)), false),
    ] {
        assert_eq!(first.dominates(&second), expected, "{first:?} {second:?}");
    }
}

fn derive(statement: Statement, step: ProofStep) -> Derivation {
    let name = String::new();
    Derivation {
        fact: Fact { name, statement },
        step,
    }
}

fn combination(multipliers: &[(u32, Rational)]) -> Vec<(FactId, Rational)> {
    let entries = multipliers.iter();
    entries
        .map(|(id, value)| (fact(*id), value.clone()))
        .collect()
}

/// `min y` over integers `x, y` in `[0, 5]` with `2x - 2y <= 1` and `2x + 2y >= 5`.
///
/// Axioms: 0 and 1 are the rows, 2 and 3 bound `x`, 4 and 5 bound `y`. The relaxation reaches
/// `y = 1`, and splitting on `x` as well as rounding both prove it.
fn integer_problem() -> Problem {
    problem(
        &[(VarKind::Integer, within(0, 5)); 2],
        &[
            (ConstraintKind::Le(1), vec![(X, 2), (Y, -2)]),
            (ConstraintKind::Ge(5), vec![(X, 2), (Y, 2)]),
        ],
        (ObjSense::Minimize, 7, vec![(Y, 1)]),
    )
}

fn split_proof() -> Certificate {
    use RelSense::{Ge, Le};
    let goal = Goal::Range(Interval::point(int(2)));
    let mut certificate = Certificate::for_problem(&integer_problem(), 0, goal).unwrap();
    assert_eq!(certificate.axioms().len(), 6);
    certificate.solutions_mut().push(Solution {
        name: "best".to_owned(),
        values: BTreeMap::from([(X, int(1)), (Y, int(2))]),
    });
    let y_two = || statement(&[(Y, 1)], Ge, int(2));
    *certificate.steps_mut() = vec![
        derive(statement(&[(X, 1)], Le, int(1)), ProofStep::Assumption),
        derive(statement(&[(X, 1)], Ge, int(2)), ProofStep::Assumption),
        // 2y >= 5 - 2x >= 3, so y >= 1.5, and rounding gives y >= 2.
        derive(
            y_two(),
            ProofStep::Rounded(combination(&[(1, half(1)), (6, int(-1))])),
        ),
        // 2y >= 2x - 1 >= 3 in the other case.
        derive(
            y_two(),
            ProofStep::Rounded(combination(&[(0, half(-1)), (7, int(1))])),
        ),
        derive(
            y_two(),
            ProofStep::Unsplit {
                first: fact(8),
                first_case: fact(6),
                second: fact(9),
                second_case: fact(7),
            },
        ),
    ];
    certificate
}

#[test]
fn a_split_proof_verifies_against_its_problem() {
    let verified = split_proof().verify().unwrap();
    assert_eq!(verified.check_against(&integer_problem(), 0), Ok(()));
    assert!(split_proof().verify_against(&integer_problem(), 0).is_ok());
}

#[test]
fn open_assumptions_never_prove_the_goal() {
    let mut certificate = split_proof();
    certificate.steps_mut().pop();
    assert_eq!(
        certificate.clone().verify(),
        Err(Error::OpenAssumption {
            fact: fact(9),
            assumption: fact(7)
        })
    );
    certificate.steps_mut().truncate(2);
    assert_eq!(certificate.verify(), Err(Error::UnprovedGoal));

    // Swapping the cases discharges the wrong assumptions, so both stay open.
    let mut certificate = split_proof();
    certificate.steps_mut().get_mut(4).unwrap().step = ProofStep::Unsplit {
        first: fact(8),
        first_case: fact(7),
        second: fact(9),
        second_case: fact(6),
    };
    assert_eq!(
        certificate.verify(),
        Err(Error::OpenAssumption {
            fact: fact(10),
            assumption: fact(6)
        })
    );
}

#[test]
fn splits_must_cover_every_integer_point() {
    use RelSense::{Ge, Le};
    let invalid = Err(Error::InvalidSplit { step: fact(10) });
    let with_case = |statement: Statement| {
        let mut certificate = split_proof();
        certificate.steps_mut().get_mut(1).unwrap().fact.statement = statement;
        // Keep the second branch derivable so that only the split itself is at fault.
        *certificate.steps_mut().get_mut(3).unwrap() = derive(
            certificate.steps().get(3).unwrap().fact.statement.clone(),
            ProofStep::Rounded(combination(&[(1, half(1)), (6, int(-1))])),
        );
        certificate
    };
    for statement in [
        statement(&[(X, 1)], Ge, int(3)),
        statement(&[(X, 1)], Ge, half(3)),
        statement(&[(X, 2)], Ge, int(2)),
        statement(&[(Y, 1)], Ge, int(2)),
        statement(&[(X, 1)], Le, int(2)),
    ] {
        assert_eq!(with_case(statement).verify(), invalid);
    }

    let mut continuous = split_proof();
    continuous.vars_mut().get_mut(X).unwrap().is_integral = false;
    assert_eq!(continuous.verify(), invalid);

    let mut not_assumed = split_proof();
    not_assumed.steps_mut().get_mut(4).unwrap().step = ProofStep::Unsplit {
        first: fact(8),
        first_case: fact(3),
        second: fact(9),
        second_case: fact(7),
    };
    assert_eq!(not_assumed.verify(), invalid);
}

#[test]
fn split_cases_must_be_integral_assumptions() {
    let invalid = Err(Error::InvalidSplit { step: fact(8) });
    let split = |below: Statement, above: Statement, first_case: u32| {
        let mut certificate = split_proof();
        certificate.set_goal(Goal::Range(Interval::unbounded()));
        *certificate.steps_mut() = vec![
            derive(below, ProofStep::Assumption),
            derive(above, ProofStep::Assumption),
            derive(
                statement(&[(Y, 1)], RelSense::Ge, int(0)),
                ProofStep::Unsplit {
                    first: fact(4),
                    first_case: fact(first_case),
                    second: fact(4),
                    second_case: fact(7),
                },
            ),
        ];
        certificate.verify()
    };
    let below = |rhs| statement(&[(X, 1)], RelSense::Le, rhs);
    let above = |rhs| statement(&[(X, 1)], RelSense::Ge, rhs);
    assert!(split(below(int(5)), above(int(6)), 6).is_ok());
    // The bound x <= 5 fits as a case, but it was not assumed.
    assert_eq!(split(below(int(5)), above(int(6)), 3), invalid);
    // One apart, but x = 1 lies in neither case.
    assert_eq!(split(below(half(1)), above(half(3)), 6), invalid);
}

#[test]
fn a_branch_that_rests_on_the_other_case_stays_open() {
    let mut certificate = split_proof();
    certificate.steps_mut().get_mut(4).unwrap().step = ProofStep::Unsplit {
        first: fact(8),
        first_case: fact(6),
        second: fact(8),
        second_case: fact(7),
    };
    assert_eq!(
        certificate.verify(),
        Err(Error::OpenAssumption {
            fact: fact(10),
            assumption: fact(6)
        })
    );
}

#[test]
fn steps_must_follow_from_facts_before_them() {
    use RelSense::{Eq, Ge, Le};
    let verify = |derivation: Derivation| {
        let mut certificate = split_proof();
        certificate.set_goal(Goal::Range(Interval::unbounded()));
        *certificate.steps_mut() = vec![derivation];
        certificate.verify()
    };
    let step = fact(6);
    let linear = |entries: &[(u32, Rational)]| ProofStep::Linear(combination(entries));
    let rounded = |entries: &[(u32, Rational)]| ProofStep::Rounded(combination(entries));
    let on_y = |sense, rhs| statement(&[(Y, 1)], sense, rhs);

    // Adding the rows with signs -1 and 1 gives 4y >= 4.
    let sum = [
        (0, Rational::new(-1, 4).unwrap()),
        (1, Rational::new(1, 4).unwrap()),
    ];
    assert!(verify(derive(on_y(Ge, int(1)), linear(&sum))).is_ok());
    assert!(verify(derive(on_y(Ge, int(0)), linear(&sum))).is_ok());
    for wrong in [on_y(Ge, int(2)), on_y(Le, int(1)), on_y(Eq, int(1))] {
        let refused = Err(Error::NotImplied { step });
        assert_eq!(verify(derive(wrong, linear(&sum))), refused);
    }
    assert_eq!(
        verify(derive(
            on_y(Ge, int(1)),
            linear(&[(0, int(1)), (1, int(1))])
        )),
        Err(Error::MixedSenses {
            step,
            fact: fact(1)
        })
    );
    // A zero multiplier has no direction.
    let zero = linear(&[(0, int(0)), (4, int(1))]);
    assert!(verify(derive(on_y(Ge, int(0)), zero)).is_ok());
    for later in [6, 7] {
        assert_eq!(
            verify(derive(on_y(Ge, int(0)), linear(&[(later, int(1))]))),
            Err(Error::UnknownFact {
                step,
                fact: fact(later)
            })
        );
    }
    assert_eq!(
        verify(derive(on_y(Ge, int(1)), rounded(&[(4, half(1))]))),
        Err(Error::UnroundableStep { step })
    );
    // x + y >= 2.5 rounds up, and -x - y <= -2.5 rounds down to the same fact.
    let both = [(X, 1), (Y, 1)];
    let up = derive(statement(&both, Ge, int(3)), rounded(&[(1, half(1))]));
    assert!(verify(up).is_ok());
    let negated = [(X, -1), (Y, -1)];
    let down = derive(statement(&negated, Le, int(-3)), rounded(&[(1, half(-1))]));
    assert!(verify(down).is_ok());
}

#[test]
fn equalities_only_round_when_already_integral() {
    let equality = |rhs| {
        let cols = [(VarKind::Integer, within(0, 5))];
        let rows = [(ConstraintKind::Eq(rhs), vec![(X, 2)])];
        let problem = problem(&cols, &rows, (ObjSense::Minimize, 0, vec![]));
        let goal = Goal::Range(Interval::unbounded());
        let mut certificate = Certificate::for_problem(&problem, 0, goal).unwrap();
        *certificate.steps_mut() = vec![derive(
            statement(&[(X, 1)], RelSense::Eq, half(i128::from(rhs))),
            ProofStep::Rounded(combination(&[(0, half(1))])),
        )];
        certificate.verify()
    };
    assert!(equality(4).is_ok());
    assert_eq!(equality(3), Err(Error::UnroundableStep { step: fact(3) }));
}

#[test]
fn solution_steps_state_the_best_objective_value() {
    use RelSense::{Ge, Le};
    let verify = |statement: Statement, keep: bool| {
        let mut certificate = split_proof();
        certificate.set_goal(Goal::Range(Interval::unbounded()));
        *certificate.steps_mut() = vec![derive(statement, ProofStep::Solution)];
        let worse = Solution {
            name: "worse".to_owned(),
            values: BTreeMap::from([(X, int(3)), (Y, int(3))]),
        };
        certificate.solutions_mut().push(worse);
        if !keep {
            certificate.solutions_mut().clear();
        }
        certificate.verify()
    };
    let step = fact(6);
    let on_y = |sense, rhs| statement(&[(Y, 1)], sense, int(rhs));
    assert!(verify(on_y(Le, 2), true).is_ok());
    assert!(verify(on_y(Le, 3), true).is_ok());
    for wrong in [on_y(Le, 1), on_y(Ge, 2)] {
        assert_eq!(verify(wrong, true), Err(Error::NotImplied { step }));
    }
    assert_eq!(
        verify(on_y(Le, 2), false),
        Err(Error::MissingSolution { step })
    );
}

#[test]
fn solutions_are_checked_exactly() {
    let verify = |x: Rational, y: Rational| {
        let mut certificate = split_proof();
        certificate.solutions_mut().get_mut(0).unwrap().values = BTreeMap::from([(X, x), (Y, y)]);
        certificate.verify()
    };
    assert_eq!(
        verify(half(3), int(2)),
        Err(Error::FractionalSolution { index: 0, col: X })
    );
    assert_eq!(
        verify(int(1), int(1)),
        Err(Error::InfeasibleSolution {
            index: 0,
            fact: fact(1)
        })
    );
    assert_eq!(verify(int(1), int(3)), Err(Error::UnattainedGoal));

    let mut none = split_proof();
    none.solutions_mut().clear();
    assert_eq!(none.verify(), Err(Error::UnattainedGoal));
    let mut unknown = split_proof();
    let col = OrigCol::new(2);
    unknown
        .solutions_mut()
        .get_mut(0)
        .unwrap()
        .values
        .insert(col, int(0));
    assert_eq!(unknown.verify(), Err(Error::UnknownCol { col }));
}

#[test]
fn certificates_about_other_problems_are_refused() {
    let problem = integer_problem();
    let refuse = |change: &dyn Fn(&mut Certificate)| {
        let mut certificate = split_proof();
        change(&mut certificate);
        certificate.verify_against(&problem, 0).unwrap_err()
    };
    assert_eq!(
        refuse(&|c| c.vars_mut().get_mut(Y).unwrap().is_integral = false),
        Error::ForeignVariables
    );
    assert_eq!(
        refuse(&|c| c.objective_mut().terms = vec![(X, int(1))]),
        Error::ForeignObjective
    );
    assert_eq!(
        refuse(&|c| c.objective_mut().sense = ObjSense::Maximize),
        Error::ForeignObjective
    );
    assert_eq!(
        refuse(&|c| c.axioms_mut().get_mut(5).unwrap().statement =
            statement(&[(Y, 1)], RelSense::Le, int(4))),
        Error::ForeignAxiom { fact: fact(5) }
    );
    // Dropping an axiom is allowed, but then a point that violates it is still no solution.
    assert_eq!(
        refuse(&|c| {
            c.axioms_mut().remove(1);
            c.solutions_mut().get_mut(0).unwrap().values = BTreeMap::new();
        }),
        Error::ForeignSolution { index: 0 }
    );
    assert_eq!(
        split_proof().verify_against(&problem, 1),
        Err(Error::UnknownObjective { index: 1 })
    );
}

#[test]
fn equalities_may_be_listed_as_inequalities() {
    let problem = bounded();
    let goal = Goal::Range(Interval::new(Endpoint::Unbounded, Endpoint::Finite(half(13))).unwrap());
    let mut certificate = Certificate::for_problem(&problem, 0, goal).unwrap();
    certificate.axioms_mut().get_mut(1).unwrap().statement =
        statement(&[(X, 1), (Y, -1)], RelSense::Le, int(1));
    // The objective without its constant is at most 6.5.
    *certificate.steps_mut() = vec![derive(
        statement(&[(X, 2), (Y, 1)], RelSense::Le, half(13)),
        ProofStep::Linear(combination(&[(0, half(3)), (1, half(1))])),
    )];
    assert!(certificate.verify_against(&problem, 0).is_ok());
}

#[test]
fn contradictions_prove_infeasibility() {
    let problem = problem(
        &[(VarKind::Integer, within(0, 5))],
        &[(ConstraintKind::Range { lower: 3, upper: 3 }, vec![(X, 2)])],
        (ObjSense::Minimize, 0, vec![(X, 1)]),
    );
    let mut certificate = Certificate::for_problem(&problem, 0, Goal::Infeasible).unwrap();
    assert_eq!(certificate.clone().verify(), Err(Error::UnprovedGoal));
    let on_x = |sense, rhs| statement(&[(X, 1)], sense, int(rhs));
    *certificate.steps_mut() = vec![
        derive(
            on_x(RelSense::Ge, 2),
            ProofStep::Rounded(combination(&[(0, half(1))])),
        ),
        derive(
            on_x(RelSense::Le, 1),
            ProofStep::Rounded(combination(&[(1, half(1))])),
        ),
        derive(
            statement(&[], RelSense::Ge, int(1)),
            ProofStep::Linear(combination(&[(4, int(1)), (5, int(-1))])),
        ),
    ];
    assert!(certificate.verify_against(&problem, 0).is_ok());
}
