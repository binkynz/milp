//! Unit and property tests for exact scaling.

use milp_exact::{PositiveRational, Rational};
use proptest::prelude::*;

use super::{BOUND_LIMIT, COEFFICIENT_LIMIT, Error, ScaledProblem, scale_problem};
use crate::coord::{ObjectiveId, OrigCol, OrigRow};
use crate::domain::{Endpoint, Interval, ObjSense, VarKind};
use crate::index::IndexVec;
use crate::problem::{self, ConstraintKind};
use crate::proof::Ray;
use crate::raw::{RawColumn, RawConstraint, RawLevel, RawObjective, RawProblem, RawRow};
use crate::row_origin::RowRef;

fn ratio(numerator: i128, denominator: i128) -> Rational {
    Rational::new(numerator, denominator).unwrap()
}

fn pow2(exponent: i32) -> Rational {
    Rational::ONE.mul_pow2(exponent)
}

fn finite(lower: Rational, upper: Rational) -> Interval<Rational> {
    Interval::new(Endpoint::Finite(lower), Endpoint::Finite(upper)).unwrap()
}

fn unbounded(kind: VarKind) -> (VarKind, Interval<Rational>) {
    (kind, Interval::unbounded())
}

fn model(cols: &[(VarKind, Interval<Rational>)]) -> RawProblem {
    let mut raw = RawProblem::new("m");
    for (slot, (kind, bounds)) in cols.iter().enumerate() {
        raw.add_col(RawColumn {
            name: format!("x{slot}"),
            kind: *kind,
            bounds: bounds.clone(),
        })
        .unwrap();
    }
    raw
}

fn terms(coefficients: &[Rational]) -> Vec<(OrigCol, Rational)> {
    (0..)
        .map(OrigCol::new)
        .zip(coefficients.iter().cloned())
        .collect()
}

fn add_row(raw: &mut RawProblem, constraint: RawConstraint, coefficients: &[Rational]) {
    let name = format!("r{}", raw.rows.len());
    raw.add_row(RawRow {
        name,
        constraint,
        terms: terms(coefficients),
    })
    .unwrap();
}

fn add_objective(raw: &mut RawProblem, offset: Rational, coefficients: &[Rational]) {
    raw.add_objective(RawObjective {
        name: "cost".to_owned(),
        sense: ObjSense::Minimize,
        offset,
        terms: terms(coefficients),
    })
    .unwrap();
}

/// Integer coefficients divided back by `factor` and the column scales.
fn unscaled_terms(
    scaled: &ScaledProblem,
    factor: &PositiveRational,
    terms: &[(OrigCol, i64)],
) -> Vec<(OrigCol, Rational)> {
    terms
        .iter()
        .map(|&(col, value)| {
            let scale = scaled.factors.col_scales().get(col).unwrap();
            let original = Rational::from(value) / (factor * scale);
            (col, original)
        })
        .collect()
}

/// Checks that undoing the factors reproduces every row, column, and objective of `raw`.
fn assert_round_trip(raw: &RawProblem, scaled: &ScaledProblem) {
    let (problem, factors) = (&scaled.problem, &scaled.factors);
    let kept: Vec<_> = raw
        .rows
        .iter()
        .filter(|(_, row)| row.constraint != RawConstraint::Free)
        .collect();
    assert_eq!(kept.len(), problem.rows().len());
    for ((id, row), (_, constraint)) in kept.into_iter().zip(problem.rows().iter()) {
        assert_eq!(constraint.origin, RowRef::Original(id));
        let factor = factors.row_scales().get(id).unwrap();
        assert_eq!(
            unscaled_terms(scaled, factor, &constraint.terms),
            RawProblem::merge_terms(&row.terms)
        );
        let side = |value: i64| Rational::from(value) / factor;
        let original = match constraint.kind {
            ConstraintKind::Le(value) => RawConstraint::Le(side(value)),
            ConstraintKind::Eq(value) => RawConstraint::Eq(side(value)),
            ConstraintKind::Ge(value) => RawConstraint::Ge(side(value)),
            ConstraintKind::Range { lower, upper } => RawConstraint::Range {
                lower: side(lower),
                upper: side(upper),
            },
        };
        assert_eq!(original, row.constraint);
    }
    for ((col, column), (_, source)) in problem.cols().iter().zip(raw.cols.iter()) {
        let scale = factors.col_scales().get(col).unwrap();
        if column.kind.is_integral() {
            assert_eq!(scale, &PositiveRational::ONE);
        } else {
            let original = |side: &Endpoint<i64>| side.map(|value| Rational::from(value) * scale);
            assert_eq!(&original(column.bounds.lower()), source.bounds.lower());
            assert_eq!(&original(column.bounds.upper()), source.bounds.upper());
        }
    }
    for (index, objective) in problem.objectives().iter().enumerate() {
        let source = raw.objectives.get(index).unwrap();
        let factor = factors.obj_scales().get(index).unwrap();
        assert_eq!(
            unscaled_terms(scaled, factor, &objective.terms),
            RawProblem::merge_terms(&source.terms)
        );
        assert_eq!(
            factors.unscale_objective(index, &objective.offset).unwrap(),
            source.offset
        );
    }
}

fn assert_scales(raw: &RawProblem) -> ScaledProblem {
    let scaled = scale_problem(raw).unwrap();
    assert_round_trip(raw, &scaled);
    scaled
}

#[test]
fn an_empty_problem_scales_to_an_empty_problem() {
    let scaled = assert_scales(&RawProblem::new("empty"));
    assert_eq!(scaled.problem.metadata().name, "empty");
    assert!(scaled.problem.cols().is_empty());
    assert!(scaled.problem.rows().is_empty());
}

#[test]
fn fractional_rows_become_primitive_integer_rows() {
    let mut raw = model(&[
        (VarKind::Binary, finite(Rational::ZERO, Rational::ONE)),
        unbounded(VarKind::Integer),
    ]);
    add_row(
        &mut raw,
        RawConstraint::Le(ratio(5, 6)),
        &[ratio(1, 2), ratio(-2, 3)],
    );
    let range = RawConstraint::Range {
        lower: ratio(-6, 1),
        upper: ratio(9, 1),
    };
    add_row(&mut raw, range, &[ratio(12, 1), ratio(-3, 1)]);
    let scaled = assert_scales(&raw);
    let rows: Vec<(ConstraintKind, Vec<i64>)> = scaled
        .problem
        .rows()
        .iter()
        .map(|(_, row)| (row.kind, row.terms.iter().map(|term| term.1).collect()))
        .collect();
    let range = ConstraintKind::Range {
        lower: -2,
        upper: 3,
    };
    assert_eq!(
        rows,
        vec![(ConstraintKind::Le(5), vec![3, -4]), (range, vec![4, -1])]
    );
    assert_eq!(
        scaled.factors.row_scales().as_slice(),
        [
            PositiveRational::new(ratio(6, 1)).unwrap(),
            PositiveRational::new(ratio(1, 3)).unwrap(),
        ]
    );
}

#[test]
fn duplicate_terms_merge_and_cancel() {
    let mut raw = model(&[unbounded(VarKind::Integer), unbounded(VarKind::Integer)]);
    let (x, y) = (OrigCol::new(0), OrigCol::new(1));
    raw.add_row(RawRow {
        name: "r".to_owned(),
        constraint: RawConstraint::Ge(Rational::ONE),
        terms: vec![
            (y, ratio(1, 3)),
            (x, ratio(1, 7)),
            (y, ratio(2, 3)),
            (x, ratio(-1, 7)),
        ],
    })
    .unwrap();
    let scaled = assert_scales(&raw);
    let row = scaled.problem.rows().get(OrigRow::new(0)).unwrap();
    assert_eq!(row.terms, vec![(y, 1)]);
}

#[test]
fn free_rows_are_dropped_and_later_rows_keep_their_origin() {
    let mut raw = model(&[unbounded(VarKind::Integer)]);
    add_row(&mut raw, RawConstraint::Free, &[pow2(200)]);
    add_row(&mut raw, RawConstraint::Eq(ratio(4, 1)), &[ratio(2, 1)]);
    let scaled = assert_scales(&raw);
    assert_eq!(scaled.problem.rows().len(), 1);
    assert_eq!(
        scaled.factors.row_scales().as_slice(),
        [
            PositiveRational::ONE,
            PositiveRational::new(ratio(1, 2)).unwrap(),
        ]
    );
}

#[test]
fn integer_bounds_round_inward() {
    let raw = model(&[(VarKind::Integer, finite(ratio(-5, 2), ratio(7, 3)))]);
    let scaled = scale_problem(&raw).unwrap();
    let column = scaled.problem.cols().get(OrigCol::new(0)).unwrap();
    assert_eq!(
        (column.bounds.lower(), column.bounds.upper()),
        (&Endpoint::Finite(-2), &Endpoint::Finite(2))
    );
}

#[test]
fn an_integral_column_without_an_integer_is_rejected() {
    for kind in [VarKind::Integer, VarKind::Binary] {
        let raw = model(&[(kind, finite(ratio(1, 3), ratio(2, 3)))]);
        assert_eq!(
            scale_problem(&raw),
            Err(Error::EmptyInterval {
                col: OrigCol::new(0),
                name: "x0".to_owned()
            })
        );
    }
}

#[test]
fn integer_bounds_beyond_the_limit_are_rejected() {
    let limit = Rational::from(BOUND_LIMIT);
    assert_scales(&model(&[(
        VarKind::Integer,
        Interval::point(limit.clone()),
    )]));
    let over = Interval::point(limit + Rational::ONE);
    assert_eq!(
        scale_problem(&model(&[(VarKind::Integer, over)])),
        Err(Error::UnrepresentableBound {
            col: OrigCol::new(0),
            name: "x0".to_owned()
        })
    );
}

#[test]
fn continuous_bounds_clear_denominators_and_shrink_when_huge() {
    let power_of_ten = ratio(10_i128.pow(20), 1) * ratio(10_i128.pow(20), 1);
    let raw = model(&[
        (VarKind::Continuous, finite(ratio(-1, 6), ratio(3, 4))),
        (VarKind::Continuous, finite(Rational::ZERO, pow2(90))),
        // The odd part of 10^40 alone passes the limit, so the scale must absorb it.
        (VarKind::Continuous, finite(Rational::ZERO, power_of_ten)),
        (VarKind::Continuous, finite(ratio(-7, 1), ratio(14, 1))),
    ]);
    assert_scales(&raw);
}

#[test]
fn a_model_that_already_fits_keeps_unit_column_scales() {
    let mut raw = model(&[
        (VarKind::Continuous, finite(ratio(-7, 1), ratio(14, 1))),
        unbounded(VarKind::Continuous),
    ]);
    add_row(
        &mut raw,
        RawConstraint::Le(ratio(1, 2)),
        &[ratio(1, 8), ratio(3, 5)],
    );
    assert_eq!(
        assert_scales(&raw).factors.col_scales().as_slice(),
        [PositiveRational::ONE, PositiveRational::ONE]
    );
}

#[test]
fn continuous_columns_absorb_powers_of_two() {
    // The row fits only if `y` is measured in units of at least 2^14.
    let mut raw = model(&[unbounded(VarKind::Integer), unbounded(VarKind::Continuous)]);
    add_row(
        &mut raw,
        RawConstraint::Le(pow2(20)),
        &[pow2(60), Rational::ONE],
    );
    assert_scales(&raw);
}

#[test]
fn shifts_propagate_through_a_chain_of_rows() {
    let mut raw = model(&[
        unbounded(VarKind::Integer),
        unbounded(VarKind::Continuous),
        unbounded(VarKind::Continuous),
        unbounded(VarKind::Continuous),
    ]);
    let (zero, one, big) = (Rational::ZERO, Rational::ONE, pow2(70));
    let side = RawConstraint::Le(zero.clone());
    let link = |slot: usize| {
        let mut row = vec![zero.clone(); 4];
        *row.get_mut(slot).unwrap() = big.clone();
        *row.get_mut(slot + 1).unwrap() = one.clone();
        row
    };
    for slot in 0..3 {
        add_row(&mut raw, side.clone(), &link(slot));
    }
    assert_scales(&raw);
}

#[test]
fn integer_entries_past_the_coefficient_limit_are_refuted() {
    let kinds = [
        unbounded(VarKind::Integer),
        unbounded(VarKind::Integer),
        unbounded(VarKind::Continuous),
    ];
    let limit = Rational::from(COEFFICIENT_LIMIT);
    let coefficients = |large: &Rational| [ratio(1, 3), large * ratio(1, 3), ratio(1, 7)];
    let over = coefficients(&(&limit + Rational::ONE));

    let mut raw = model(&kinds);
    add_row(&mut raw, RawConstraint::Le(Rational::ZERO), &over);
    assert_eq!(
        scale_problem(&raw),
        Err(Error::UnrepresentableCoefficient {
            row: OrigRow::new(0),
            name: "r0".to_owned(),
            col: OrigCol::new(1)
        })
    );

    let mut raw = model(&kinds);
    add_objective(&mut raw, Rational::ZERO, &over);
    assert_eq!(
        scale_problem(&raw),
        Err(Error::UnrepresentableCost {
            index: 0,
            name: "cost".to_owned(),
            col: OrigCol::new(1)
        })
    );

    let mut raw = model(&kinds);
    let [x, y, _] = coefficients(&limit);
    add_row(&mut raw, RawConstraint::Le(Rational::ZERO), &[x, y]);
    assert_scales(&raw);
}

#[test]
fn a_common_factor_rescues_large_integer_rows() {
    let mut raw = model(&[unbounded(VarKind::Integer), unbounded(VarKind::Integer)]);
    let common = ratio(3_i128.pow(60), 1);
    add_row(
        &mut raw,
        RawConstraint::Eq(&common * ratio(5, 1)),
        &[common.clone(), &common * ratio(-2, 1)],
    );
    let scaled = assert_scales(&raw);
    let row = scaled.problem.rows().get(OrigRow::new(0)).unwrap();
    assert_eq!(row.kind, ConstraintKind::Eq(5));
}

#[test]
fn an_unrepresentable_side_is_reported_on_its_row() {
    let mut raw = model(&[unbounded(VarKind::Integer)]);
    let side = Rational::from(BOUND_LIMIT) + Rational::ONE;
    add_row(&mut raw, RawConstraint::Ge(side), &[Rational::ONE]);
    assert_eq!(
        scale_problem(&raw),
        Err(Error::UnrepresentableRhs {
            row: OrigRow::new(0),
            name: "r0".to_owned()
        })
    );
}

#[test]
fn a_column_pulled_apart_by_its_bound_and_a_row_is_refused() {
    // The row allows units of at most 2^49; a bound of 2^e needs units of at least 2^(e - 56).
    let build = |exponent| {
        let mut raw = model(&[
            unbounded(VarKind::Integer),
            (VarKind::Continuous, Interval::point(pow2(exponent))),
        ]);
        add_row(
            &mut raw,
            RawConstraint::Le(Rational::ZERO),
            &[Rational::ONE, Rational::ONE],
        );
        raw
    };
    assert_scales(&build(105));
    assert!(matches!(
        scale_problem(&build(106)),
        Err(Error::UnrepresentableBound { .. } | Error::UnrepresentableCoefficient { .. })
    ));
}

#[test]
fn objective_offsets_and_level_weights_follow_the_objective_scale() {
    let mut raw = model(&[unbounded(VarKind::Integer)]);
    add_objective(&mut raw, ratio(1, 9), &[ratio(3, 4)]);
    raw.levels.push(RawLevel {
        priority: 2,
        weight: ratio(5, 1),
        objective: ObjectiveId::new(0),
    });
    let scaled = assert_scales(&raw);
    assert_eq!(
        scaled.factors.obj_scales(),
        [PositiveRational::new(ratio(4, 3)).unwrap()]
    );
    // Weight times objective is unchanged by scaling.
    assert_eq!(
        scaled.problem.levels().first().unwrap().weight,
        ratio(15, 4)
    );
}

#[test]
fn values_convert_between_the_two_spaces() {
    let mut raw = model(&[
        unbounded(VarKind::Integer),
        (VarKind::Continuous, finite(ratio(1, 3), ratio(5, 3))),
    ]);
    add_row(
        &mut raw,
        RawConstraint::Le(ratio(7, 6)),
        &[ratio(1, 2), ratio(1, 3)],
    );
    add_objective(&mut raw, Rational::ZERO, &[ratio(3, 4), ratio(1, 2)]);
    let factors = scale_problem(&raw).unwrap().factors;
    let point: IndexVec<OrigCol, Rational> =
        IndexVec::try_from_iter([ratio(4, 1), ratio(5, 1)]).unwrap();
    let original = factors.unscale_solution(&point).unwrap();
    assert_eq!(original.as_slice(), [ratio(4, 1), ratio(5, 3)]);
    assert_eq!(
        factors.scale_value(OrigCol::new(1), &ratio(5, 3)),
        Ok(ratio(5, 1))
    );

    let r0 = OrigRow::new(0);
    let c1 = OrigCol::new(1);
    let row_scale = factors.row_scales().get(r0).unwrap();
    let col_scale = factors.col_scales().get(c1).unwrap();
    let obj_scale = factors.obj_scales().first().unwrap();
    let sample = ratio(5, 7);
    assert_eq!(
        factors.unscale_dual(0, r0, &sample),
        Ok((&sample * row_scale) / obj_scale)
    );
    assert_eq!(
        factors.unscale_reduced_cost(0, c1, &sample),
        Ok(&sample / (obj_scale * col_scale))
    );
    assert_eq!(factors.unscale_farkas(r0, &sample), Ok(&sample * row_scale));
    let ray = Ray::new(vec![(c1, ratio(3, 2))]).unwrap();
    assert_eq!(
        factors.unscale_ray(&ray).unwrap().entries(),
        &[(c1, ratio(3, 2) * col_scale)]
    );

    let missing_col = OrigCol::new(2);
    let missing_row = OrigRow::new(5);
    assert_eq!(
        factors.unscale_value(missing_col, &Rational::ONE),
        Err(Error::UnknownCol { col: missing_col })
    );
    assert_eq!(
        factors.unscale_farkas(missing_row, &Rational::ONE),
        Err(Error::UnknownRow { row: missing_row })
    );
    assert_eq!(
        factors.unscale_dual(0, missing_row, &Rational::ONE),
        Err(Error::UnknownRow { row: missing_row })
    );
    assert_eq!(
        factors.unscale_reduced_cost(1, c1, &Rational::ONE),
        Err(Error::Problem(problem::Error::InvalidObjectiveIndex {
            index: 1
        }))
    );
    assert_eq!(
        factors.unscale_solution(&IndexVec::new()),
        Err(Error::Problem(problem::Error::PointLength {
            expected: 2,
            actual: 0
        }))
    );
    assert_eq!(
        factors.unscale_objective(1, &Rational::ONE),
        Err(Error::Problem(problem::Error::InvalidObjectiveIndex {
            index: 1
        }))
    );
}

#[test]
fn invalid_models_are_rejected_before_scaling() {
    let mut raw = model(&[]);
    add_row(&mut raw, RawConstraint::Free, &[Rational::ONE]);
    assert!(matches!(
        scale_problem(&raw),
        Err(Error::Problem(problem::Error::InvalidColIndex { .. }))
    ));
}

/// Rationals with small odd parts and widely spread powers of two.
fn arbitrary_value() -> impl Strategy<Value = Rational> {
    (-9_i128..=9, 1_i128..=9, -30_i32..=30)
        .prop_map(|(numerator, denominator, shift)| ratio(numerator, denominator).mul_pow2(shift))
}

fn arbitrary_model() -> impl Strategy<Value = RawProblem> {
    let coefficients = || prop::array::uniform4(arbitrary_value());
    let column = (any::<bool>(), arbitrary_value(), arbitrary_value());
    let row = (0_u8..5, arbitrary_value(), coefficients());
    (
        prop::array::uniform4(column),
        prop::collection::vec(row, 0..5),
        coefficients(),
    )
        .prop_map(|(cols, rows, costs)| {
            let mut raw = model(&cols.map(|(is_integer, a, b)| {
                if is_integer {
                    unbounded(VarKind::Integer)
                } else {
                    let (lower, upper) = if a <= b { (a, b) } else { (b, a) };
                    (VarKind::Continuous, finite(lower, upper))
                }
            }));
            for (sense, side, coefficients) in rows {
                let constraint = match sense {
                    0 => RawConstraint::Le(side),
                    1 => RawConstraint::Eq(side),
                    2 => RawConstraint::Ge(side),
                    3 => RawConstraint::Range {
                        lower: -side.abs(),
                        upper: side.abs(),
                    },
                    _ => RawConstraint::Free,
                };
                add_row(&mut raw, constraint, &coefficients);
            }
            add_objective(&mut raw, ratio(1, 3), &costs);
            raw
        })
}

proptest! {
    #[test]
    fn scaling_is_lossless_and_deterministic(raw in arbitrary_model()) {
        let outcome = scale_problem(&raw);
        prop_assert_eq!(&outcome, &scale_problem(&raw));
        match outcome {
            Ok(scaled) => assert_round_trip(&raw, &scaled),
            Err(error) => prop_assert!(
                matches!(
                    error,
                    Error::UnrepresentableCoefficient { .. }
                        | Error::UnrepresentableCost { .. }
                        | Error::UnrepresentableRhs { .. }
                        | Error::UnrepresentableBound { .. }
                ),
                "unexpected error {error:?}"
            ),
        }
    }
}
