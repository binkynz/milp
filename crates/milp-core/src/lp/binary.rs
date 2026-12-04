//! Binary knapsack relaxation of a linear inequality over complemented literals.
//!
//! # References
//!
//! - Harlan Crowder, Ellis L. Johnson, Manfred Padberg (1983). Solving large-scale zero-one linear programming problems. Operations Research 31(5):803-834.

use std::cmp::Ordering;

use crate::lp::{boxes, column, literal, map};
use crate::model::column as core_column;

/// Knapsack over binary literals obtained by relaxing a `<=` row.
///
/// Non-binary columns are fixed at the finite bound that loosens the row, and binary columns
/// with negative coefficients are complemented so every weight is positive and the remaining
/// right-hand side is the knapsack capacity.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Binary {
    weights: Vec<(literal::Literal, i128)>,
    capacity: i128,
}

impl Binary {
    /// Relaxes a `<= upper` row into a binary knapsack over `map` and `boxes`.
    ///
    /// One-sided free variables are permitted when the minimizing side required by the
    /// coefficient's sign (`lower` for positive coefficients, `upper` for negative coefficients)
    /// is finite and non-steering. Returns `None` if any required minimizing side or binary bound
    /// is free, a column is missing from `map`, or exact `i128` arithmetic overflows.
    pub fn new(
        terms: impl IntoIterator<Item = (column::Id, i128)>,
        upper: i128,
        map: &map::Map,
        boxes: &boxes::Boxes,
    ) -> Option<Binary> {
        let terms = terms
            .into_iter()
            .map(|(id, coefficient)| {
                let (lower_side, upper_side) = boxes.column_sides(id)?;
                let steering = boxes.column_steering(id);
                let binary = !steering.any()
                    && matches!(
                        (lower_side, upper_side),
                        (core_column::Side::Finite(0), core_column::Side::Finite(1))
                    )
                    && map.integrality(id)? == core_column::Integrality::Integer;
                let term = match (binary, coefficient.cmp(&0)) {
                    (_, Ordering::Equal) => (None, 0),
                    (true, Ordering::Greater) => (
                        Some((
                            literal::Literal::new(id, literal::Polarity::Positive),
                            coefficient,
                        )),
                        0,
                    ),
                    (true, Ordering::Less) => (
                        Some((
                            literal::Literal::new(id, literal::Polarity::Negative),
                            coefficient.checked_neg()?,
                        )),
                        coefficient,
                    ),
                    (false, Ordering::Greater) => {
                        let core_column::Side::Finite(lower) = lower_side else {
                            return None;
                        };
                        if steering.lower {
                            return None;
                        }
                        (None, coefficient.checked_mul(i128::from(lower))?)
                    }
                    (false, Ordering::Less) => {
                        let core_column::Side::Finite(upper) = upper_side else {
                            return None;
                        };
                        if steering.upper {
                            return None;
                        }
                        (None, coefficient.checked_mul(i128::from(upper))?)
                    }
                };

                Some(term)
            })
            .collect::<Option<Vec<_>>>()?;
        let capacity = terms
            .iter()
            .try_fold(upper, |capacity, (_, least)| capacity.checked_sub(*least))?;

        Some(Binary {
            weights: terms.into_iter().filter_map(|(weight, _)| weight).collect(),
            capacity,
        })
    }

    /// Returns the positive `(literal, weight)` terms of the relaxed knapsack.
    pub fn weights(&self) -> &[(literal::Literal, i128)] {
        &self.weights
    }

    /// Returns the right-hand side capacity of the relaxed knapsack.
    pub fn capacity(&self) -> i128 {
        self.capacity
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_simplex::column as engine_column;
    use milp_simplex::row as engine_row;

    use crate::lp::{self, binary, boxes, column, formulation, literal};
    use crate::model::column as core_column;
    use crate::model::row as core_row;
    use crate::model::{builder, level};

    fn sided_node(
        specs: &[(
            core_column::Side,
            core_column::Side,
            core_column::Integrality,
        )],
    ) -> Option<(lp::NodeLp, Vec<column::Id>)> {
        let mut built = builder::Builder::new();
        for &(lower, upper, integrality) in specs {
            let col = core_column::Column::sided(lower, upper, integrality).ok()?;
            built.sided(col).ok()?;
        }
        built
            .row(
                vec![(core_column::Id::new(0), 1)],
                engine_row::Range::AtLeast(0),
                core_row::Origin::Model(core_row::Tag::new(0)),
            )
            .ok()?;
        let objective = built.objective(vec![(core_column::Id::new(0), 1)]).ok()?;
        built
            .level(level::Level::new(
                objective,
                0,
                Some(1),
                level::Rule::Exact,
                None,
                level::Position::Last,
            ))
            .ok()?;
        let form = formulation::Formulation::sided(Arc::new(built.build())).ok()?;
        let ids = form.map().columns().map(|(id, _)| id).collect();

        Some((lp::NodeLp::new(form), ids))
    }

    #[test]
    fn one_sided_free_variables_relax_when_minimizing_side_is_finite() {
        let specs = [
            (
                core_column::Side::Finite(0),
                core_column::Side::Finite(1),
                core_column::Integrality::Integer,
            ),
            (
                core_column::Side::Finite(0),
                core_column::Side::Finite(1),
                core_column::Integrality::Integer,
            ),
            (
                core_column::Side::Finite(2),
                core_column::Side::Free,
                core_column::Integrality::Integer,
            ),
            (
                core_column::Side::Free,
                core_column::Side::Finite(5),
                core_column::Integrality::Continuous,
            ),
            (
                core_column::Side::Free,
                core_column::Side::Free,
                core_column::Integrality::Continuous,
            ),
        ];
        let node = sided_node(&specs);
        assert!(node.is_some());
        let Some((lp, ids)) = node else {
            return;
        };
        let boxes = boxes::Boxes::read(&lp, &[]);
        assert!(boxes.is_some());
        let Some(boxes) = boxes else {
            return;
        };
        let (Some(&y0), Some(&y1), Some(&z), Some(&s), Some(&u)) =
            (ids.first(), ids.get(1), ids.get(2), ids.get(3), ids.get(4))
        else {
            assert_eq!(ids.len(), 5);
            return;
        };

        // +4*z uses finite lower=2 (-8); -2*s uses finite upper=5 (+10); 0*u and 0*y2 are skipped.
        let valid = binary::Binary::new(
            [(y0, 2), (y1, -3), (z, 4), (s, -2), (u, 0), (y0, 0)],
            14,
            lp.formulation().map(),
            &boxes,
        );
        assert!(valid.is_some());
        let Some(knapsack) = valid else {
            return;
        };
        assert_eq!(
            knapsack.weights(),
            &[
                (literal::Literal::new(y0, literal::Polarity::Positive), 2),
                (literal::Literal::new(y1, literal::Polarity::Negative), 3),
            ]
        );
        // 14 - (-3 from complemented y1) - 4*2 - (-2*5) = 19.
        assert_eq!(knapsack.capacity(), 19);

        // Requiring a free minimizing side (-4*z needs upper; +2*s needs lower) returns None.
        assert!(
            binary::Binary::new([(y0, 2), (z, -4)], 14, lp.formulation().map(), &boxes).is_none()
        );
        assert!(
            binary::Binary::new([(y0, 2), (s, 2)], 14, lp.formulation().map(), &boxes).is_none()
        );
    }

    #[test]
    fn steering_side_and_i128_overflow_refuse_knapsack_relaxation() {
        let limit = engine_column::Bounds::LIMIT;
        let specs = [
            (
                core_column::Side::Finite(0),
                core_column::Side::Finite(1),
                core_column::Integrality::Integer,
            ),
            (
                core_column::Side::Finite(-limit),
                core_column::Side::Finite(3),
                core_column::Integrality::Integer,
            ),
        ];
        let node = sided_node(&specs);
        assert!(node.is_some());
        let Some((lp, ids)) = node else {
            return;
        };
        let boxes = boxes::Boxes::read(&lp, &[]);
        assert!(boxes.is_some());
        let Some(boxes) = boxes else {
            return;
        };
        let (Some(&y0), Some(&steered)) = (ids.first(), ids.get(1)) else {
            assert_eq!(ids.len(), 2);
            return;
        };

        // Positive coeff on `-LIMIT` steering lower side refuses; negative coeff on finite upper=3 holds.
        assert!(
            binary::Binary::new([(y0, 2), (steered, 1)], 10, lp.formulation().map(), &boxes)
                .is_none()
        );
        assert!(
            binary::Binary::new([(y0, 2), (steered, -1)], 10, lp.formulation().map(), &boxes)
                .is_some()
        );

        // Overflowing i128::MIN negation or capacity subtraction returns None cleanly.
        assert!(
            binary::Binary::new([(y0, i128::MIN)], 0, lp.formulation().map(), &boxes).is_none()
        );
        assert!(
            binary::Binary::new(
                [(y0, -1), (steered, -1)],
                i128::MAX,
                lp.formulation().map(),
                &boxes
            )
            .is_none()
        );
    }
}
