//! Interior iterate of the embedding, its residuals, and boundary step lengths.

use crate::barrier::{form, kernel, pass};
use crate::session;

const SITE: &&str = &"barrier::point";

/// Primal value and slack of one column with their multipliers.
///
/// `x + w = u tau` for a boxed column; any other keeps `w = 1, v = 0`, so the shared formulas drop
/// the missing terms.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Cell {
    pub(super) x: f64,
    pub(super) w: f64,
    pub(super) z: f64,
    pub(super) v: f64,
}

/// An interior point, or a direction from one.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Point {
    pub(super) cells: Vec<Cell>,
    pub(super) y: Vec<f64>,
    pub(super) tau: f64,
    pub(super) kappa: f64,
}

/// Remaining violation of each embedding equation, and the mean complementarity product.
#[derive(Clone, Debug)]
pub(super) struct Residual {
    pub(super) primal: Vec<f64>,
    pub(super) dual: Vec<f64>,
    pub(super) upper: Vec<f64>,
    pub(super) gap: f64,
    pub(super) product: f64,
}

impl Residual {
    pub(super) fn largest(&self) -> f64 {
        kernel::max_norm(
            kernel::max_norm(kernel::largest(&self.primal), kernel::largest(&self.dual)),
            kernel::largest(&self.upper),
        )
    }
}

impl Point {
    pub(super) fn start(form: &form::Form) -> Point {
        let cells = form
            .domains
            .iter()
            .map(|domain| {
                let v = match domain {
                    form::Domain::Nonnegative => 0.0,
                    form::Domain::Boxed(_) => 1.0,
                };
                Cell {
                    x: 1.0,
                    w: 1.0,
                    z: 1.0,
                    v,
                }
            })
            .collect();

        Point {
            cells,
            y: vec![0.0; form.equations()],
            tau: 1.0,
            kappa: 1.0,
        }
    }

    pub(super) fn primal(&self) -> impl Iterator<Item = f64> + '_ {
        self.cells.iter().map(|cell| cell.x)
    }

    /// The diagonal `z / x + v / w` of the reduced Newton system.
    pub(super) fn diagonal(&self) -> Vec<f64> {
        self.cells
            .iter()
            .map(|cell| cell.z / cell.x + cell.v / cell.w)
            .collect()
    }

    pub(super) fn residual(&self, form: &form::Form) -> Result<Residual, session::InvariantError> {
        let mut rows = vec![[0.0]; form.equations()];
        let mut dual = Vec::with_capacity(self.cells.len());
        let mut x = self.primal();
        let (y, _) = self.y.as_chunks::<1>();
        pass::through(&form.by_column, y, &mut rows, |_, _, [lifted]| {
            dual.push(lifted);
            Ok([x.next().ok_or(session::InvariantError { at: SITE })?])
        })?;
        let mut primal = rows.into_flattened();
        for (entry, rhs) in primal.iter_mut().zip(&form.rhs) {
            *entry = rhs * self.tau - *entry;
        }

        let mut upper = Vec::with_capacity(self.cells.len());
        let mut gap = self.kappa - kernel::dot(&form.rhs, &self.y);
        let mut product = self.tau * self.kappa;
        let mut pairs = 1.0;
        for (((entry, cell), cost), domain) in dual
            .iter_mut()
            .zip(&self.cells)
            .zip(&form.cost)
            .zip(&form.domains)
        {
            *entry = cost * self.tau - *entry - cell.z + cell.v;
            gap += cost * cell.x;
            product += cell.x * cell.z;
            pairs += 1.0;
            upper.push(match *domain {
                form::Domain::Nonnegative => 0.0,
                form::Domain::Boxed(side) => {
                    gap += side * cell.v;
                    product += cell.w * cell.v;
                    pairs += 1.0;
                    side * self.tau - cell.x - cell.w
                }
            });
        }

        Ok(Residual {
            primal,
            dual,
            upper,
            gap,
            product: product / pairs,
        })
    }

    /// Longest step along `direction` that keeps every signed quantity nonnegative.
    pub(super) fn reach(&self, direction: &Point) -> f64 {
        let limit = |value: f64, step: f64| {
            if step < 0.0 {
                -value / step
            } else {
                f64::INFINITY
            }
        };

        // A zero step never limits, so the constant entries of missing sides stay out of it.
        self.cells.iter().zip(&direction.cells).fold(
            limit(self.tau, direction.tau).min(limit(self.kappa, direction.kappa)),
            |reach, (cell, step)| {
                reach
                    .min(limit(cell.x, step.x))
                    .min(limit(cell.z, step.z))
                    .min(limit(cell.w, step.w))
                    .min(limit(cell.v, step.v))
            },
        )
    }

    pub(super) fn moved(&self, direction: &Point, length: f64) -> Point {
        Point {
            cells: self
                .cells
                .iter()
                .zip(&direction.cells)
                .map(|(cell, step)| Cell {
                    x: cell.x + length * step.x,
                    w: cell.w + length * step.w,
                    z: cell.z + length * step.z,
                    v: cell.v + length * step.v,
                })
                .collect(),
            y: self
                .y
                .iter()
                .zip(&direction.y)
                .map(|(entry, step)| entry + length * step)
                .collect(),
            tau: self.tau + length * direction.tau,
            kappa: self.kappa + length * direction.kappa,
        }
    }

    pub(super) fn is_strictly_valid(&self, domains: &[form::Domain]) -> bool {
        self.tau.is_finite()
            && self.tau > 0.0
            && self.kappa.is_finite()
            && self.kappa > 0.0
            && self.y.iter().all(|entry| entry.is_finite())
            && self.cells.len() == domains.len()
            && self.cells.iter().zip(domains).all(|(cell, domain)| {
                let upper_ok = match domain {
                    form::Domain::Nonnegative => true,
                    form::Domain::Boxed(_) => cell.v > 0.0,
                };
                cell.x.is_finite()
                    && cell.x > 0.0
                    && cell.z.is_finite()
                    && cell.z > 0.0
                    && cell.w.is_finite()
                    && cell.w > 0.0
                    && cell.v.is_finite()
                    && upper_ok
            })
    }
}

#[cfg(test)]
mod tests {
    use crate::barrier::hsd::point;

    fn at(cells: &[[f64; 4]], tau: f64, kappa: f64) -> point::Point {
        point::Point {
            cells: cells
                .iter()
                .map(|&[x, w, z, v]| point::Cell { x, w, z, v })
                .collect(),
            y: Vec::new(),
            tau,
            kappa,
        }
    }

    #[test]
    fn reach_is_the_first_quantity_to_hit_zero() {
        let here = at(&[[2.0, 1.0, 3.0, 0.0], [4.0, 6.0, 1.0, 1.0]], 1.0, 1.0);
        let still = [0.0; 4];

        assert_eq!(here.reach(&at(&[still, still], 1.0, 0.0)), f64::INFINITY);
        assert_eq!(here.reach(&at(&[still, still], -2.0, 0.0)), 0.5);
        let inward = at(&[[-1.0, 0.0, 9.0, 0.0], [0.0, -2.0, 0.0, -0.25]], 0.0, -0.1);
        assert_eq!(here.reach(&inward), 2.0);

        let there = here.moved(&inward, 2.0);
        let domains = [
            crate::barrier::form::Domain::Nonnegative,
            crate::barrier::form::Domain::Boxed(10.0),
        ];
        assert!(here.is_strictly_valid(&domains));
        assert_eq!(there.primal().next(), Some(0.0));
        assert!(!there.is_strictly_valid(&domains));
        assert!(
            !here
                .moved(&inward, f64::INFINITY)
                .is_strictly_valid(&domains)
        );
    }
}
