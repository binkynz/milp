//! Complementarity right-hand sides: predictor, second-order corrector and centrality corrections.
//!
//! # References
//!
//! - Jacek Gondzio (1996). Multiple centrality corrections in a primal-dual method for linear programming. Computational Optimization and Applications 6(2):137-156.

use super::point;

// Products within this factor of the aim, either way, count as centred.
const SPREAD: f64 = 10.0;

/// Change wanted in `x z` and `w v` of one column.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Pair {
    pub(super) lower: f64,
    pub(super) upper: f64,
}

/// Change wanted in every complementarity product, `tau kappa` last.
#[derive(Clone, Debug)]
pub(super) struct Products {
    pub(super) pairs: Vec<Pair>,
    pub(super) scalar: f64,
}

impl Products {
    /// Takes every product to `aim`, compensating the second-order terms of `predictor`.
    pub(super) fn towards(
        point: &point::Point,
        aim: f64,
        predictor: Option<&point::Point>,
    ) -> Products {
        let second = |index: usize| {
            predictor
                .and_then(|step| step.cells.get(index))
                .map_or((0.0, 0.0), |step| (step.x * step.z, step.w * step.v))
        };

        Products {
            pairs: point
                .cells
                .iter()
                .enumerate()
                .map(|(index, cell)| {
                    let (lower, upper) = second(index);
                    Pair {
                        lower: aim - cell.x * cell.z - lower,
                        upper: if cell.v > 0.0 {
                            aim - cell.w * cell.v - upper
                        } else {
                            0.0
                        },
                    }
                })
                .collect(),
            scalar: aim
                - point.tau * point.kappa
                - predictor.map_or(0.0, |step| step.tau * step.kappa),
        }
    }

    /// Pulls the outlying products a step of `length` along `direction` would leave back within
    /// [`SPREAD`] of `aim`.
    pub(super) fn centred(
        point: &point::Point,
        direction: &point::Point,
        length: f64,
        aim: f64,
    ) -> Products {
        if !aim.is_finite() || aim <= 0.0 {
            return Products {
                pairs: point
                    .cells
                    .iter()
                    .map(|_| Pair {
                        lower: 0.0,
                        upper: 0.0,
                    })
                    .collect(),
                scalar: 0.0,
            };
        }
        let low = aim / SPREAD;
        let high = aim * SPREAD;
        let pull = |left: f64, left_step: f64, right: f64, right_step: f64| {
            let product = (left + length * left_step) * (right + length * right_step);
            if !product.is_finite() || !low.is_finite() || !high.is_finite() || low > high {
                return 0.0;
            }
            let wanted = product.clamp(low, high) - product;

            wanted.max(-high)
        };

        Products {
            pairs: point
                .cells
                .iter()
                .zip(&direction.cells)
                .map(|(cell, step)| Pair {
                    lower: pull(cell.x, step.x, cell.z, step.z),
                    upper: if cell.v > 0.0 {
                        pull(cell.w, step.w, cell.v, step.v)
                    } else {
                        0.0
                    },
                })
                .collect(),
            scalar: pull(point.tau, direction.tau, point.kappa, direction.kappa),
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::barrier::hsd::{point, products};

    #[test]
    fn centring_moves_only_outlying_products_and_skips_missing_sides() {
        let cell = |x: f64, w: f64, v: f64| point::Cell { x, w, z: 1.0, v };
        let at = point::Point {
            // Far below, within, and far above an aim of one; the last has an upper side too.
            cells: vec![
                cell(0.01, 1.0, 0.0),
                cell(2.0, 1.0, 0.0),
                cell(500.0, 0.05, 1.0),
            ],
            y: Vec::new(),
            tau: 1.0,
            kappa: 1.0,
        };
        let still = at.moved(&at, -1.0);
        let found = products::Products::centred(&at, &still, 1.0, 1.0);
        let wanted = [(0.09, 0.0), (0.0, 0.0), (-10.0, 0.05)];

        for (pair, (lower, upper)) in found.pairs.iter().zip(wanted) {
            assert!((pair.lower - lower).abs() < 1e-12, "{pair:?}");
            assert!((pair.upper - upper).abs() < 1e-12, "{pair:?}");
        }
        assert_eq!(found.scalar, 0.0);
    }
}
