//! Newton directions of the embedding from one factorization.
//!
//! Eliminating the slack, multiplier and `kappa` steps leaves the reduced system of
//! [`kkt::Solver`] bordered by the `tau` column. The border's own solve is shared by every
//! direction taken from the same factor.

use milp_core::clock;

use super::{point, products};
use crate::barrier::{form, kernel, kkt};
use crate::session;

/// Linearized system at one point.
pub(super) struct Newton<'a> {
    form: &'a form::Form,
    solver: &'a kkt::Solver,
    point: &'a point::Point,
    // Reduced solution for the `tau` column.
    border: kkt::Solution,
    // Schur complement of the border; positive in exact arithmetic.
    curvature: f64,
    // What the reduced solves may leave.
    spare: kkt::Spare,
}

/// What a direction is asked to do.
#[derive(Clone, Copy)]
pub(super) struct Aim<'a> {
    residual: &'a point::Residual,
    progress: f64,
    products: &'a products::Products,
}

// Right-hand sides of the reduced system, and what the upper sides add to the gap.
struct Reduced {
    f: Vec<f64>,
    g: Vec<f64>,
    gap: f64,
}

impl<'a> Newton<'a> {
    /// The system at `point` and its first direction. Solving for both at once reads the factor
    /// once. Every solve may leave the share `harmless` of the residuals the first one aims at.
    pub(super) fn new(
        form: &'a form::Form,
        solver: &'a kkt::Solver,
        point: &'a point::Point,
        first: Aim<'_>,
        harmless: f64,
        clock: &mut clock::DetClock,
    ) -> Result<kkt::Solved<(Newton<'a>, point::Point)>, session::InvariantError> {
        let lifted: Vec<f64> = columns(form, point)
            .map(|(cost, side, cell)| cost - cell.v / cell.w * side)
            .collect();
        let reduced = first.reduce(form, point);
        let systems = [(&*lifted, &*form.rhs), (&*reduced.f, &*reduced.g)];
        let spare = kkt::Spare {
            columns: harmless * kernel::largest(&first.residual.dual),
            rows: harmless * kernel::largest(&first.residual.primal),
        };
        // A direction takes up the border as often as it moves `tau`.
        let times = point.tau.max(1.0);
        let bordered = kkt::Spare {
            columns: spare.columns / times,
            rows: spare.rows / times,
        };
        let [border, part] = match solver.solve_each(form, systems, [bordered, spare], clock)? {
            kkt::Solved::Done(solutions) => solutions,
            kkt::Solved::Expired => return Ok(kkt::Solved::Expired),
        };
        let curvature = columns(form, point)
            .zip(&border.x)
            .map(|((_, side, cell), x)| {
                cell.z / cell.x * x * x + cell.v / cell.w * (x - side) * (x - side)
            })
            .sum::<f64>()
            + point.kappa / point.tau;

        let newton = Newton {
            form,
            solver,
            point,
            border,
            curvature,
            spare,
        };
        let direction = newton.expand(first, reduced.gap, &part);
        Ok(kkt::Solved::Done((newton, direction)))
    }

    /// The direction that does what `aim` asks.
    pub(super) fn solve(
        &self,
        aim: Aim<'_>,
        clock: &mut clock::DetClock,
    ) -> Result<kkt::Solved<point::Point>, session::InvariantError> {
        let Reduced { f, g, gap } = aim.reduce(self.form, self.point);
        let part = match self.solver.solve(self.form, (&f, &g), self.spare, clock)? {
            kkt::Solved::Done(part) => part,
            kkt::Solved::Expired => return Ok(kkt::Solved::Expired),
        };

        Ok(kkt::Solved::Done(self.expand(aim, gap, &part)))
    }

    // The whole direction from the solution `part` of its reduced system.
    fn expand(&self, aim: Aim<'_>, gap: f64, part: &kkt::Solution) -> point::Point {
        let Aim {
            residual,
            progress,
            products,
        } = aim;
        let form = self.form;
        let point = self.point;
        let lifted: f64 = columns(form, point)
            .zip(&part.x)
            .map(|((cost, side, cell), x)| (cost + cell.v / cell.w * side) * x)
            .sum();
        let tau = (gap + products.scalar / point.tau + lifted - kernel::dot(&form.rhs, &part.y))
            / self.curvature;

        let cells = columns(form, point)
            .zip(&products.pairs)
            .zip(&residual.upper)
            .zip(part.x.iter().zip(&self.border.x))
            .map(|((((_, side, cell), wanted), over), (x, border))| {
                let x = x + tau * border;
                let mut step = point::Cell {
                    x,
                    w: 0.0,
                    z: (wanted.lower - cell.z * x) / cell.x,
                    v: 0.0,
                };
                if cell.v > 0.0 {
                    step.w = progress * over + side * tau - x;
                    step.v = (wanted.upper - cell.v * step.w) / cell.w;
                }
                step
            })
            .collect();

        point::Point {
            cells,
            y: part
                .y
                .iter()
                .zip(&self.border.y)
                .map(|(y, border)| y + tau * border)
                .collect(),
            tau,
            kappa: (products.scalar - point.kappa * tau) / point.tau,
        }
    }
}

impl<'a> Aim<'a> {
    /// Remove the share `progress` of the linear residuals and change the complementarity products
    /// as `products` asks.
    pub(super) fn new(
        residual: &'a point::Residual,
        progress: f64,
        products: &'a products::Products,
    ) -> Aim<'a> {
        Aim {
            residual,
            progress,
            products,
        }
    }

    fn reduce(self, form: &form::Form, point: &point::Point) -> Reduced {
        let Aim {
            residual,
            progress,
            products,
        } = self;
        let mut f = Vec::with_capacity(point.cells.len());
        let mut gap = progress * residual.gap;
        for ((((_, side, cell), dual), over), wanted) in columns(form, point)
            .zip(&residual.dual)
            .zip(&residual.upper)
            .zip(&products.pairs)
        {
            let held = (wanted.upper - cell.v * progress * over) / cell.w;
            f.push(progress * dual - wanted.lower / cell.x + held);
            gap += side * held;
        }
        let g = residual
            .primal
            .iter()
            .map(|entry| progress * entry)
            .collect();

        Reduced { f, g, gap }
    }
}

// Cost, finite upper side (0 where there is none) and iterate of every column.
fn columns<'a>(
    form: &'a form::Form,
    point: &'a point::Point,
) -> impl Iterator<Item = (f64, f64, &'a point::Cell)> + 'a {
    form.cost
        .iter()
        .zip(&form.domains)
        .zip(&point.cells)
        .map(|((&cost, domain), cell)| {
            let side = match *domain {
                form::Domain::Boxed(side) => side,
                form::Domain::Nonnegative => 0.0,
            };
            (cost, side, cell)
        })
}

#[cfg(test)]
mod tests {
    use crate::barrier::hsd::{direction, point, products};
    use crate::barrier::{fixture, form, kernel, kkt, numeric, problem};

    // A full Newton step removes every linear residual, and to first order takes each
    // complementarity product where it was asked to go.
    #[test]
    fn a_direction_solves_every_linearized_equation_in_both_poses() -> Result<(), &'static str> {
        for rows in [10, 100] {
            let program = fixture::Planted {
                rows,
                columns: 2 * rows,
                dense: 1,
                seed: 5,
            }
            .program();
            let problem = problem::Problem::read(&program.model, program.objective).unwrap();
            for pose in [form::Pose::Primal, form::Pose::Dual] {
                let mut clock = fixture::clock();
                let form = form::Form::new(&problem, pose).unwrap();
                let kept = vec![true; form.cost.len()];
                let mut solver = fixture::solver(&form, &kept, &mut clock);
                let point = point::Point::start(&form);
                let shifts = kkt::Shifts {
                    primal: 1e-12,
                    dual: 1e-12,
                };
                let ended = solver.refactor(&point.diagonal(), shifts, &mut clock);
                assert_eq!(ended, Ok(numeric::Ended::Factored));

                let residual = point.residual(&form).unwrap();
                let wanted = products::Products::towards(&point, 0.25, None);
                let aim = direction::Aim::new(&residual, 1.0, &wanted);
                let began = clock.spent_sub_ticks();
                let kkt::Solved::Done((newton, step)) =
                    direction::Newton::new(&form, &solver, &point, aim, 0.0, &mut clock).unwrap()
                else {
                    return Err("unexpected frame expiration");
                };
                let both = clock.spent_sub_ticks() - began;
                // On its own the direction is the same to the bit, and its solve costs a share.
                let kkt::Solved::Done(repeated) = newton.solve(aim, &mut clock).unwrap() else {
                    return Err("unexpected frame expiration");
                };
                assert_eq!(repeated, step);
                let one = clock.spent_sub_ticks() - began - both;
                assert!(one > 0 && one < both, "{one} of {both}");
                let after = point.moved(&step, 1.0).residual(&form).unwrap();
                let size = 1.0 + kernel::largest(&step.y);

                assert!(after.largest() < 1e-7 * size, "{rows}, {pose:?}");
                assert!(
                    after.gap.abs() < 1e-6 * size,
                    "{rows}, {pose:?}: {}",
                    after.gap
                );
                for ((cell, step), wanted) in point.cells.iter().zip(&step.cells).zip(&wanted.pairs)
                {
                    let lower = cell.x * step.z + cell.z * step.x;
                    let upper = cell.w * step.v + cell.v * step.w;
                    assert!((lower - wanted.lower).abs() < 1e-7 * size);
                    assert!((upper - wanted.upper).abs() < 1e-7 * size);
                }
                let scalar = point.tau * step.kappa + point.kappa * step.tau;
                assert!((scalar - wanted.scalar).abs() < 1e-7 * size);
            }
        }
        Ok(())
    }
}
