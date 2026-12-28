//! Property tests that take random models from raw data through scaling to verified proofs.
//!
//! Two implementations judge every certificate: the solver-side `verify` on the scaled problem and
//! the independent `check` on both the scaled and the raw model. The properties compare them with
//! each other and with what the claims mean at actual points.

#![cfg(feature = "bigint")]
#![expect(
    clippy::unwrap_used,
    clippy::panic,
    reason = "helpers of a test fail by panicking, like the tests themselves"
)]

use std::collections::BTreeMap;

use milp_core::check::{self, Rejection, Requirement};
use milp_core::coord::{OrigCol, OrigRow};
use milp_core::domain::{BoundSide, Endpoint, Interval, ObjSense, RelSense, VarKind};
use milp_core::index::IndexVec;
use milp_core::problem::Problem;
use milp_core::proof::vipr::{
    Certificate, Derivation, Fact, FactId, Goal, ProofStep, Solution, Statement,
};
use milp_core::proof::{DualBound, Error, Farkas, Ray};
use milp_core::raw::{RawColumn, RawConstraint, RawObjective, RawProblem, RawRow};
use milp_core::row_origin::RowRef;
use milp_core::scale::{ScaledProblem, scale_problem};
use milp_exact::Rational;
use proptest::prelude::*;

const COL_COUNT: usize = 3;

type Point = IndexVec<OrigCol, Rational>;
type Triple = [Rational; COL_COUNT];

fn small() -> impl Strategy<Value = Rational> {
    (-6_i128..=6, 1_i128..=4).prop_map(|(n, d)| Rational::new(n, d).unwrap())
}

fn positive() -> impl Strategy<Value = Rational> {
    (1_i128..=6, 1_i128..=4).prop_map(|(n, d)| Rational::new(n, d).unwrap())
}

fn triple() -> impl Strategy<Value = Triple> {
    [small(), small(), small()]
}

/// Shape of a column: kind, distances of the bounds from the anchor, and which bounds exist.
type ColumnShape = (VarKind, i64, i64, [bool; 2]);
/// Shape of a row: constraint kind, coefficients, and distances of the sides from the anchor.
type RowShape = (u8, Triple, [Rational; 2]);

fn column_shape() -> impl Strategy<Value = ColumnShape> {
    let kind = prop_oneof![
        Just(VarKind::Integer),
        Just(VarKind::Binary),
        Just(VarKind::Continuous)
    ];
    let has_bounds = [any::<bool>(), any::<bool>()];
    (kind, 0_i64..4, 0_i64..4, has_bounds)
}

fn terms(values: &Triple) -> Vec<(OrigCol, Rational)> {
    (0..)
        .map(OrigCol::new)
        .zip(values.iter().cloned())
        .collect()
}

fn dot(terms: &[(OrigCol, Rational)], point: &Point) -> Rational {
    let mut sum = Rational::ZERO;
    for (col, value) in terms {
        sum += value * point.get(*col).unwrap();
    }
    sum
}

fn assemble(
    anchor: &Triple,
    shapes: [ColumnShape; COL_COUNT],
    rows: Vec<RowShape>,
    (sense, offset, costs): (bool, Rational, Triple),
) -> (RawProblem, Point) {
    let mut raw = RawProblem::new("random");
    let mut inside = Point::new();
    for (value, (kind, below, above, [has_lower, has_upper])) in anchor.iter().zip(shapes) {
        let value = match kind {
            VarKind::Continuous => value.clone(),
            VarKind::Integer => Rational::from(value.floor()),
            VarKind::Binary => Rational::from(i64::from(value.is_positive())),
        };
        let end = |is_finite: bool, bound: Rational| {
            if is_finite {
                Endpoint::Finite(bound)
            } else {
                Endpoint::Unbounded
            }
        };
        let bounds = if kind == VarKind::Binary {
            Interval::new(
                Endpoint::Finite(Rational::ZERO),
                Endpoint::Finite(Rational::ONE),
            )
        } else {
            Interval::new(
                end(has_lower, &value - Rational::from(below)),
                end(has_upper, &value + Rational::from(above)),
            )
        };
        let name = "x".to_owned();
        let bounds = bounds.unwrap();
        raw.add_col(RawColumn { name, kind, bounds }).unwrap();
        inside.push(value).unwrap();
    }
    for (shape, coefficients, [below, above]) in rows {
        let terms = terms(&coefficients);
        let activity = dot(&terms, &inside);
        let (lower, upper) = (&activity - below.abs(), &activity + above.abs());
        let constraint = match shape {
            0 => RawConstraint::Le(upper),
            1 => RawConstraint::Ge(lower),
            2 => RawConstraint::Eq(activity),
            3 => RawConstraint::Range { lower, upper },
            _ => RawConstraint::Free,
        };
        let name = "r".to_owned();
        raw.add_row(RawRow {
            name,
            constraint,
            terms,
        })
        .unwrap();
    }
    raw.add_objective(RawObjective {
        name: "cost".to_owned(),
        sense: if sense {
            ObjSense::Minimize
        } else {
            ObjSense::Maximize
        },
        offset,
        terms: terms(&costs),
    })
    .unwrap();
    (raw, inside)
}

/// Random mixed model together with a feasible point.
fn model() -> impl Strategy<Value = (RawProblem, Point)> {
    let row = (0_u8..5, triple(), [small(), small()]);
    (
        triple(),
        [column_shape(), column_shape(), column_shape()],
        prop::collection::vec(row, 0..4),
        (any::<bool>(), small(), triple()),
    )
        .prop_map(|(anchor, shapes, rows, objective)| assemble(&anchor, shapes, rows, objective))
}

fn to_grid(scaled: &ScaledProblem, point: &Point) -> Point {
    IndexVec::try_from_iter(
        point
            .iter()
            .map(|(col, value)| scaled.factors.scale_value(col, value).unwrap()),
    )
    .unwrap()
}

/// Raw row behind a row of the scaled problem.
fn origin(problem: &Problem, row: OrigRow) -> OrigRow {
    let RowRef::Original(raw) = problem.rows().get(row).unwrap().origin else {
        panic!("scaled rows come from raw rows");
    };
    raw
}

/// Turns multipliers of scaled rows into multipliers of raw rows for an objective divided by
/// `divisor`.
fn to_raw_multipliers(
    scaled: &ScaledProblem,
    multipliers: &[(OrigRow, Rational)],
    divisor: &Rational,
) -> Vec<(OrigRow, Rational)> {
    multipliers
        .iter()
        .map(|(row, value)| {
            let raw = origin(&scaled.problem, *row);
            let scale = scaled.factors.row_scales().get(raw).unwrap();
            (raw, (value * scale).checked_div(divisor).unwrap())
        })
        .collect()
}

/// Keeps the multipliers whose sign matches a finite side for a bound on `side`.
fn usable_multipliers(
    problem: &Problem,
    values: &[Rational],
    side: BoundSide,
) -> Vec<(OrigRow, Rational)> {
    let rows = problem.rows().iter().zip(values);
    rows.filter(|((_, row), value)| {
        let (lower, upper) = row.kind.sides();
        let needs_lower = value.is_positive() == (side == BoundSide::Lower);
        !value.is_zero() && if needs_lower { lower } else { upper }.is_finite()
    })
    .map(|((id, _), value)| (id, value.clone()))
    .collect()
}

/// Closes open bounds so that every combination of rows gives a finite bound.
fn enclose(raw: &mut RawProblem, inside: &Point) {
    for ((_, column), (_, value)) in raw.cols.iter_mut().zip(inside.iter()) {
        let ten = Rational::from(10);
        let around = Interval::new(
            Endpoint::Finite(value - &ten),
            Endpoint::Finite(value + &ten),
        );
        column.bounds = column.bounds.intersect(&around.unwrap()).unwrap();
    }
}

/// Whether both verifiers derive the same value or both refuse. An internal failure is neither.
fn agree(
    solver: &Result<Rational, Error>,
    checker: &Result<Result<Rational, Rejection>, check::Error>,
) -> bool {
    let Ok(checker) = checker else {
        return false;
    };
    match (solver, checker) {
        (Ok(first), Ok(second)) => first == second,
        (Err(Error::Invariant(_)), _) => false,
        (Err(_), Err(_)) => true,
        _ => false,
    }
}

proptest! {
    /// Scaling keeps feasibility and objective values at every point, near or far.
    #[test]
    fn scaling_preserves_the_meaning_of_points(
        (raw, inside) in model(),
        shift in triple(),
        is_integral_shift in any::<bool>(),
    ) {
        let scaled = scale_problem(&raw).unwrap();
        prop_assert!(check::primal(&raw, &inside, Requirement::Integral).unwrap().is_ok());
        let nearby = IndexVec::try_from_iter(
            inside
                .iter()
                .zip(&shift)
                .map(|((_, value), step)| {
                    let step = if is_integral_shift { Rational::from(step.floor()) } else { step.clone() };
                    value + step
                }),
        )
        .unwrap();
        for point in [&inside, &nearby] {
            let on_grid = to_grid(&scaled, point);
            prop_assert_eq!(&scaled.factors.unscale_solution(&on_grid).unwrap(), point);
            let raw_values = check::primal(&raw, point, Requirement::Integral).unwrap();
            let values = check::primal(&scaled.problem, &on_grid, Requirement::Integral).unwrap();
            prop_assert_eq!(raw_values.is_ok(), values.is_ok());
            prop_assert_eq!(scaled.problem.is_feasible(&on_grid).unwrap(), values.is_ok());

            let value = scaled.problem.objectives().first().unwrap().value(&on_grid).unwrap();
            let original = scaled.factors.unscale_objective(0, &value).unwrap();
            prop_assert_eq!(check::objective(&raw, 0, point, &original), Ok(Ok(())));
            prop_assert_eq!(check::objective(&scaled.problem, 0, &on_grid, &value), Ok(Ok(())));
            if let Ok(raw_values) = raw_values {
                prop_assert_eq!(raw_values, vec![original]);
            }
        }
    }

    /// Both verifiers agree on arbitrary certificates, sensible or not.
    #[test]
    fn verifiers_agree(
        (raw, _) in model(),
        values in prop::collection::vec(small(), 4),
        steps in triple(),
        claimed in small(),
    ) {
        let problem = scale_problem(&raw).unwrap().problem;
        // One row more than the model has, now and then.
        let multipliers: Vec<_> = (0..)
            .map(OrigRow::new)
            .zip(values)
            .filter(|(_, value)| !value.is_zero())
            .collect();
        let farkas = Farkas::new(multipliers.clone()).unwrap();
        prop_assert!(agree(&farkas.verify(&problem), &check::farkas(&problem, &farkas)));
        let bound = DualBound::new(0, claimed, multipliers).unwrap();
        prop_assert!(agree(&bound.verify(&problem), &check::dual(&problem, &bound)));
        let entries = terms(&steps).into_iter().filter(|(_, step)| !step.is_zero()).collect();
        let ray = Ray::new(entries).unwrap();
        prop_assert!(agree(&ray.verify(&problem, 0), &check::ray(&problem, 0, &ray)));
    }

    /// A bound from any usable multipliers is accepted on both models, is exactly as strong as
    /// stated, and holds at a feasible point.
    #[test]
    fn dual_bounds_are_tight_claims(
        (mut raw, inside) in model(),
        values in prop::collection::vec(small(), 4),
        gap in positive(),
    ) {
        enclose(&mut raw, &inside);
        let scaled = scale_problem(&raw).unwrap();
        let problem = &scaled.problem;
        let sense = problem.objectives().first().unwrap().sense;
        let (side, toward_optimum) = match sense {
            ObjSense::Minimize => (BoundSide::Lower, gap.clone()),
            ObjSense::Maximize => (BoundSide::Upper, -gap),
        };
        let multipliers = usable_multipliers(problem, &values, side);
        let claim = |bound| DualBound::new(0, bound, multipliers.clone()).unwrap();

        // An absurdly strong claim is refused with the bound that the multipliers do imply.
        let absurd = &toward_optimum * Rational::from(1_i64 << 60);
        let Err(Error::WeakBound { implied, .. }) = claim(absurd).verify(problem) else {
            return Err(TestCaseError::fail("the absurd bound was not refused as weak"));
        };
        let certificate = claim(implied.clone());
        prop_assert_eq!(certificate.verify(problem), Ok(implied.clone()));
        prop_assert_eq!(check::dual(problem, &certificate), Ok(Ok(implied.clone())));
        let stronger = claim(&implied + &toward_optimum);
        prop_assert!(stronger.verify(problem).is_err());
        prop_assert!(check::dual(problem, &stronger).unwrap().is_err());

        let scale = scaled.factors.obj_scales().first().unwrap();
        let bound = scaled.factors.unscale_objective(0, &implied).unwrap();
        let on_raw = to_raw_multipliers(&scaled, &multipliers, scale.as_rational());
        let on_raw = DualBound::new(0, bound.clone(), on_raw).unwrap();
        prop_assert_eq!(check::dual(&raw, &on_raw), Ok(Ok(bound.clone())));

        let value = check::primal(&raw, &inside, Requirement::Integral).unwrap().unwrap().remove(0);
        match sense {
            ObjSense::Minimize => prop_assert!(bound <= value),
            ObjSense::Maximize => prop_assert!(bound >= value),
        }
    }

    /// Two contradicting rows are refuted on both models, and the same multipliers prove nothing
    /// once the contradiction is gone.
    #[test]
    fn farkas_proofs_separate_empty_from_feasible(
        (mut raw, inside) in model(),
        coefficients in triple(),
        factor in positive(),
        gap in positive(),
    ) {
        let terms = terms(&coefficients);
        let activity = dot(&terms, &inside);
        let first = OrigRow::new(u32::try_from(raw.rows.len()).unwrap());
        let scaled_terms = terms.iter().map(|(col, value)| (*col, value * &factor)).collect();
        for (constraint, terms) in [
            (RawConstraint::Le(activity.clone()), terms),
            (RawConstraint::Ge(&activity * &factor), scaled_terms),
        ] {
            raw.add_row(RawRow { name: "pair".to_owned(), constraint, terms }).unwrap();
        }
        let second = OrigRow::new(first.get() + 1);
        let multipliers = vec![(first, -&factor), (second, Rational::ONE)];
        let certificate = Farkas::new(multipliers).unwrap();
        prop_assert!(check::farkas(&raw, &certificate).unwrap().is_err());

        let raised = RawConstraint::Ge((&activity * &factor) + &gap);
        raw.rows.get_mut(second).unwrap().constraint = raised;
        prop_assert_eq!(check::farkas(&raw, &certificate), Ok(Ok(gap)));

        let scaled = scale_problem(&raw).unwrap();
        let factors = scaled.factors.row_scales();
        let on_grid = scaled.problem.rows().keys().filter_map(|row| {
            let raw_row = origin(&scaled.problem, row);
            let multipliers = certificate.multipliers();
            let (_, value) = multipliers.iter().find(|(other, _)| *other == raw_row)?;
            Some((row, value / factors.get(raw_row).unwrap()))
        });
        let on_grid = Farkas::new(on_grid.collect()).unwrap();
        prop_assert!(on_grid.verify(&scaled.problem).is_ok());
        prop_assert!(check::farkas(&scaled.problem, &on_grid).unwrap().is_ok());
    }

    /// An accepted ray keeps a feasible point feasible and changes the objective by its slope.
    #[test]
    fn rays_move_feasible_points(
        (mut raw, inside) in model(),
        steps in triple(),
        length in positive(),
    ) {
        // Drop the sides that block the direction, so that most rays are accepted.
        let direction: Point = IndexVec::try_from_iter(steps.iter().cloned()).unwrap();
        for ((_, column), step) in raw.cols.iter_mut().zip(&steps) {
            if column.kind == VarKind::Binary {
                column.kind = VarKind::Integer;
            }
            if !step.is_zero() {
                column.bounds = Interval::unbounded();
            }
        }
        for (_, row) in raw.rows.iter_mut() {
            let activity = dot(&row.terms, &inside);
            let rate = dot(&row.terms, &direction);
            if rate.is_positive() {
                row.constraint = RawConstraint::Ge(activity);
            } else if rate.is_negative() {
                row.constraint = RawConstraint::Le(activity);
            }
        }
        let slope = dot(&raw.objectives.first().unwrap().terms, &direction);
        let objective = raw.objectives.first_mut().unwrap();
        objective.sense = if slope.is_negative() { ObjSense::Minimize } else { ObjSense::Maximize };

        let entries = |point: &Point| {
            let entries = point.iter().filter(|(_, step)| !step.is_zero());
            Ray::new(entries.map(|(col, step)| (col, step.clone())).collect()).unwrap()
        };
        let scaled = scale_problem(&raw).unwrap();
        let on_raw = check::ray(&raw, 0, &entries(&direction)).unwrap();
        let grid_ray = entries(&to_grid(&scaled, &direction));
        let on_grid = grid_ray.verify(&scaled.problem, 0);
        prop_assert_eq!(on_raw.is_ok(), !slope.is_zero());
        prop_assert_eq!(on_grid.is_ok(), !slope.is_zero());
        prop_assert!(agree(&on_grid, &check::ray(&scaled.problem, 0, &grid_ray)));
        if let Ok(on_grid) = on_grid {
            prop_assert_eq!(on_raw, Ok(slope.clone()));
            let scale = scaled.factors.obj_scales().first().unwrap();
            prop_assert_eq!(on_grid / scale, slope.clone());
        }

        let moved = IndexVec::try_from_iter(
            inside
                .iter()
                .zip(&steps)
                .map(|((_, value), step)| value + step * &length),
        )
        .unwrap();
        let before = check::primal(&raw, &inside, Requirement::Relaxed).unwrap().unwrap().remove(0);
        let after = check::primal(&raw, &moved, Requirement::Relaxed).unwrap().unwrap().remove(0);
        prop_assert_eq!(after - before, slope * length);
    }

    /// Any sum of axioms is accepted as a step and nothing stronger is, and it holds at a feasible
    /// point; rounding a sum over integral columns does too.
    #[test]
    fn combined_axioms_hold_at_feasible_points(
        (mut raw, inside) in model(),
        weights in prop::collection::vec(0_i64..4, 16),
        divisor in 1_i64..5,
        gap in positive(),
    ) {
        enclose(&mut raw, &inside);
        let scaled = scale_problem(&raw).unwrap();
        let point = to_grid(&scaled, &inside);
        let goal = Goal::Range(Interval::unbounded());
        let mut certificate = Certificate::for_problem(&scaled.problem, 0, goal).unwrap();
        certificate.solutions_mut().push(Solution {
            name: "inside".to_owned(),
            values: point.iter().map(|(col, value)| (col, value.clone())).collect(),
        });

        // Turn every axiom toward `>=`, then sum.
        let mut sum: BTreeMap<OrigCol, Rational> = BTreeMap::new();
        let mut side = Rational::ZERO;
        let mut multipliers = Vec::new();
        for ((id, axiom), weight) in (0..).zip(certificate.axioms()).zip(weights) {
            let sign = if axiom.statement.sense() == RelSense::Le { -weight } else { weight };
            let multiplier = Rational::new(i128::from(sign), i128::from(divisor)).unwrap();
            for (col, value) in axiom.statement.terms() {
                *sum.entry(*col).or_default() += value * &multiplier;
            }
            side += axiom.statement.rhs() * &multiplier;
            multipliers.push((FactId::new(id), multiplier));
        }
        let is_integral = sum.iter().all(|(col, value)| {
            let kind = scaled.problem.cols().get(*col).unwrap().kind;
            value.is_zero() || (value.is_integer() && kind.is_integral())
        });
        let activity = dot(&sum.clone().into_iter().collect::<Vec<_>>(), &point);
        // Equalities alone sum to an equality, which also proves the relation toward `>=`.
        let mut verify = |step, rhs: Rational| {
            let statement = Statement::new(sum.clone(), RelSense::Ge, rhs);
            let fact = Fact { name: String::new(), statement };
            *certificate.steps_mut() = vec![Derivation { fact, step }];
            certificate.clone().verify_against(&scaled.problem, 0).map(|_| ())
        };
        let step = FactId::new(u32::try_from(multipliers.len()).unwrap());
        prop_assert!(activity >= side);
        let linear = || ProofStep::Linear(multipliers.clone());
        prop_assert_eq!(verify(linear(), side.clone()), Ok(()));
        prop_assert_eq!(verify(linear(), &side - &gap), Ok(()));
        // Without terms, a smaller false claim is the same contradiction, so there is none here.
        let stronger = verify(linear(), &side + &gap);
        let is_tautology = sum.values().all(Rational::is_zero) && !(&side + &gap).is_positive();
        prop_assert_eq!(stronger.is_ok(), is_tautology);

        let rounded = Rational::from(side.ceil());
        let outcome = verify(ProofStep::Rounded(multipliers.clone()), rounded.clone());
        if is_integral {
            prop_assert!(activity >= rounded);
            // Only a sum of equalities with a fractional side cannot be rounded.
            let is_refused = outcome == Err(Error::UnroundableStep { step });
            prop_assert!(outcome.is_ok() || (is_refused && !side.is_integer()));
        } else {
            prop_assert_eq!(outcome, Err(Error::UnroundableStep { step }));
        }
    }
}
