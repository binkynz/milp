//! Floating-point reading of a linear program with open sides, and quality checks against it.
//!
//! Steering sides stand in for open ones and read as infinite. A row side the column boxes
//! already imply is redundant and reads as infinite too, so it adds no slack bound.

use std::cmp::Ordering;

use milp_core::index::Key as _;

use super::kernel;
use crate::model::{self, column, objective, row};
use crate::{session, slot, sparse};

const SITE: &str = "barrier::problem";

/// Closed interval whose sides may be infinite.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Interval {
    pub(super) lower: f64,
    pub(super) upper: f64,
}

impl Interval {
    pub(super) fn of(lower: Option<i64>, upper: Option<i64>) -> Interval {
        Interval {
            lower: lower.map_or(f64::NEG_INFINITY, |side| side as f64),
            upper: upper.map_or(f64::INFINITY, |side| side as f64),
        }
    }

    /// The finite side nearest the lower end, or zero for an open interval.
    pub(super) fn anchor(self) -> f64 {
        if self.lower.is_finite() {
            self.lower
        } else if self.upper.is_finite() {
            self.upper
        } else {
            0.0
        }
    }

    pub(super) fn fixed(self) -> bool {
        self.lower == self.upper
    }

    pub(super) fn open(self) -> bool {
        self.lower.is_infinite() && self.upper.is_infinite()
    }

    pub(super) fn shifted(self, by: f64) -> Interval {
        Interval {
            lower: self.lower - by,
            upper: self.upper - by,
        }
    }

    fn excess(self, value: f64) -> f64 {
        (self.lower - value).max(value - self.upper).max(0.0)
    }

    // The side a multiplier of this sign leans on, if it is finite.
    fn support(self, multiplier: f64) -> Option<f64> {
        let side = if multiplier > 0.0 {
            self.lower
        } else {
            self.upper
        };

        side.is_finite().then_some(side)
    }
}

/// `min cᵀx` subject to row and column intervals.
#[derive(Clone, Debug)]
pub(super) struct Problem {
    pub(super) by_column: sparse::Lines<slot::Row, f64>,
    pub(super) by_row: sparse::Lines<slot::Var, f64>,
    pub(super) cost: Vec<f64>,
    pub(super) columns: Vec<Interval>,
    pub(super) rows: Vec<Interval>,
    units: Units,
}

// Factors that bring the largest entry of every row, then of every column, to one. Residuals are
// measured after them, so the arbitrary multipliers of an integer model do not count.
#[derive(Clone, Debug)]
struct Units {
    rows: Vec<f64>,
    columns: Vec<f64>,
    // Largest finite side and largest cost in these units.
    side: f64,
    cost: f64,
}

/// Relative residuals and objective values of a primal-dual pair in model units.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Quality {
    pub(super) primal: f64,
    pub(super) dual: f64,
    pub(super) gap: f64,
    pub(super) objective: f64,
    pub(super) bound: f64,
}

impl Problem {
    /// Reads `model` under `objective`, or returns `None` for an unknown objective.
    pub(super) fn read(model: &model::Model, objective: objective::Id) -> Option<Problem> {
        let mut cost = vec![0.0; model.columns() as usize];
        for &(var, value) in model.objective(objective)? {
            *cost.get_mut(var.slot())? = value as f64;
        }

        let by_row = sparse::Lines::from_lines((0..model.rows()).map(|row| {
            model
                .by_row()
                .line(row)
                .into_iter()
                .flatten()
                .map(|(var, value)| (var, value as f64))
        }));

        let columns: Vec<Interval> = model
            .boxes()
            .iter()
            .map(|(var, bounds)| {
                let steering = model.steering_of(var);
                Interval::of(
                    (!steering.lower.is_steering()).then(|| bounds.lower()),
                    (!steering.upper.is_steering()).then(|| bounds.upper()),
                )
            })
            .collect();
        let rows: Vec<Interval> = (0_u32..)
            .zip(model.ranges().values())
            .map(|(row, &range)| owned_range(model, row, range))
            .collect();
        let units = Units::new(&by_row, &cost, &columns, &rows);

        Some(Problem {
            by_column: by_row.transposed(model.columns()),
            by_row,
            cost,
            columns,
            rows,
            units,
        })
    }

    pub(super) fn activity(&self, x: &[f64]) -> Result<Vec<f64>, session::InvariantError> {
        gather(&self.by_row, x)
    }

    /// `c - Aᵀy`, the reduced cost of every column.
    pub(super) fn reduced_costs(&self, y: &[f64]) -> Result<Vec<f64>, session::InvariantError> {
        let mut reduced = gather(&self.by_column, y)?;
        for (entry, cost) in reduced.iter_mut().zip(&self.cost) {
            *entry = cost - *entry;
        }
        Ok(reduced)
    }

    /// Measures a primal-dual pair. A multiplier leaning on an infinite side is dual residual,
    /// and contributes nothing to the bound.
    pub(super) fn assess(&self, x: &[f64], y: &[f64]) -> Result<Quality, session::InvariantError> {
        let activity = self.activity(x)?;
        let reduced = self.reduced_costs(y)?;
        let objective = kernel::dot(&self.cost, x);
        let violation = self
            .measured(x, &activity)
            .fold(0.0, |worst: f64, (side, value, unit)| {
                kernel::max_norm(worst, side.excess(value) * unit)
            });

        let mut bound = 0.0;
        let mut leaning = 0.0_f64;
        for (side, multiplier, unit) in self.measured(&reduced, y) {
            match side.support(multiplier) {
                Some(at) => bound += at * multiplier,
                None => leaning = kernel::max_norm(leaning, multiplier.abs() / unit),
            }
        }

        Ok(Quality {
            primal: violation / (1.0 + self.units.side),
            dual: leaning / (1.0 + self.units.cost),
            gap: (objective - bound).abs() / (1.0 + objective.abs()),
            objective,
            bound,
        })
    }

    /// Relative violation of `y` as an infeasibility ray, or `None` when it proves nothing.
    ///
    /// Any feasible point would have to be larger than the largest side by the inverse of this.
    pub(super) fn infeasibility(&self, y: &[f64]) -> Result<Option<f64>, session::InvariantError> {
        let mut gain = 0.0;
        let mut leaning = 0.0;
        let mut against = gather(&self.by_column, y)?;
        for entry in &mut against {
            *entry = -*entry;
        }
        for (side, multiplier, unit) in self.measured(&against, y) {
            match side.support(multiplier) {
                Some(at) => gain += at * multiplier,
                None => leaning += multiplier.abs() / unit,
            }
        }

        Ok((gain > 0.0).then(|| leaning * self.units.side / gain))
    }

    /// Relative violation of `x` as an improving recession ray, or `None` when it does not improve.
    ///
    /// Any dual feasible point would have to exceed the largest cost by the inverse of this.
    pub(super) fn unboundedness(&self, x: &[f64]) -> Result<Option<f64>, session::InvariantError> {
        let gain = -kernel::dot(&self.cost, x);
        let activity = self.activity(x)?;
        let blocked: f64 = self
            .measured(x, &activity)
            .filter(|(side, step, _)| if *step > 0.0 { side.upper } else { side.lower }.is_finite())
            .map(|(_, step, unit)| step.abs() * unit)
            .sum();

        Ok((gain > 0.0).then(|| blocked * self.units.cost / gain))
    }

    // Every column and row interval with its value and the factor to measure primal distance in.
    // A multiplier's distance takes the inverse factor.
    fn measured<'a>(
        &'a self,
        columns: &'a [f64],
        rows: &'a [f64],
    ) -> impl Iterator<Item = (Interval, f64, f64)> + 'a {
        let over_rows = self.rows.iter().zip(rows).zip(&self.units.rows);
        let over_columns = self
            .columns
            .iter()
            .zip(columns)
            .zip(&self.units.columns)
            .map(|((side, value), unit)| (*side, *value, 1.0 / unit));

        over_columns.chain(over_rows.map(|((side, value), unit)| (*side, *value, *unit)))
    }
}

impl Units {
    fn new(
        by_row: &sparse::Lines<slot::Var, f64>,
        cost: &[f64],
        columns: &[Interval],
        rows: &[Interval],
    ) -> Units {
        let inverse = |size: f64| if size > 0.0 { 1.0 / size } else { 1.0 };
        let mut largest = vec![0.0_f64; columns.len()];
        let mut row_units = Vec::with_capacity(rows.len());
        for row in 0..by_row.count() {
            let line = by_row.line(row).into_iter().flatten();
            let unit = inverse(
                line.clone()
                    .fold(0.0, |most: f64, (_, value)| most.max(value.abs())),
            );
            for (var, value) in line {
                if let Some(most) = largest.get_mut(var.slot()) {
                    *most = most.max(value.abs() * unit);
                }
            }
            row_units.push(unit);
        }
        let column_units: Vec<f64> = largest.into_iter().map(inverse).collect();
        let scaled = |sides: &[Interval], units: &mut dyn Iterator<Item = f64>| {
            sides
                .iter()
                .zip(units)
                .fold(0.0, |most: f64, (side, unit)| {
                    most.max(side.anchor().abs() * unit)
                })
        };

        Units {
            side: scaled(rows, &mut row_units.iter().copied()).max(scaled(
                columns,
                &mut column_units.iter().map(|unit| 1.0 / unit),
            )),
            cost: cost
                .iter()
                .zip(&column_units)
                .fold(0.0, |most: f64, (cost, unit)| most.max((cost * unit).abs())),
            rows: row_units,
            columns: column_units,
        }
    }
}

/// The product of each line with a dense vector.
pub(super) fn gather<I: milp_core::index::Key>(
    lines: &sparse::Lines<I, f64>,
    x: &[f64],
) -> Result<Vec<f64>, session::InvariantError> {
    (0..lines.count())
        .map(|line| {
            lines
                .line(line)
                .into_iter()
                .flatten()
                .try_fold(0.0, |total, (entry, value)| {
                    Ok(total + value * kernel::at(x, entry.slot(), SITE)?)
                })
        })
        .collect()
}

fn owned_range(model: &model::Model, row: u32, range: row::Clipped) -> Interval {
    let steering = range.steering();
    let written = range.written();
    let lower = match steering.lower {
        column::SideRole::Owned => Some(range.lower()),
        column::SideRole::Steering => written.lower,
    };
    let upper = match steering.upper {
        column::SideRole::Owned => Some(range.upper()),
        column::SideRole::Steering => written.upper,
    };
    let (least, most) = implied(model, row);

    Interval::of(
        lower.filter(|&side| least.is_none_or(|least| i128::from(side) > least)),
        upper.filter(|&side| most.is_none_or(|most| i128::from(side) < most)),
    )
}

// The exact activity range of a row over the owned column sides; `None` for an open end.
fn implied(model: &model::Model, row: u32) -> (Option<i128>, Option<i128>) {
    let mut least = Some(0_i128);
    let mut most = Some(0_i128);
    for (var, value) in model.by_row().line(row).into_iter().flatten() {
        let steering = model.steering_of(var);
        let bounds = model.bounds(var);
        let lower = bounds
            .filter(|_| !steering.lower.is_steering())
            .map(|bounds| i128::from(bounds.lower()));
        let upper = bounds
            .filter(|_| !steering.upper.is_steering())
            .map(|bounds| i128::from(bounds.upper()));
        let (low, high) = match value.cmp(&0) {
            Ordering::Greater => (lower, upper),
            Ordering::Less => (upper, lower),
            Ordering::Equal => (Some(0), Some(0)),
        };
        let extend = |total: Option<i128>, side: Option<i128>| {
            total?.checked_add(side?.checked_mul(i128::from(value))?)
        };
        least = extend(least, low);
        most = extend(most, high);
    }
    (least, most)
}

#[cfg(test)]
mod tests {
    use crate::barrier::{fixture, problem};

    fn read(program: &fixture::Program) -> problem::Problem {
        problem::Problem::read(&program.model, program.objective).unwrap()
    }

    #[test]
    fn steering_sides_and_sides_the_columns_imply_read_as_open() {
        let program = fixture::program(
            &[(Some(0), Some(4)), (Some(1), None), (None, Some(6))],
            &[
                (vec![(0, 2)], (Some(0), Some(7))),
                (vec![(0, 1), (1, 1)], (Some(2), Some(90))),
                (vec![(1, 1), (2, -1)], (Some(-5), Some(90))),
            ],
            &[1, 1, 1],
            0,
        );
        let problem = read(&program);
        let side = problem::Interval::of;

        assert_eq!(
            problem.columns,
            [
                side(Some(0), Some(4)),
                side(Some(1), None),
                side(None, Some(6))
            ]
        );
        assert_eq!(
            problem.rows,
            [
                side(None, Some(7)),
                side(Some(2), Some(90)),
                side(None, Some(90))
            ]
        );
    }

    // `min x0 + x1` over `x0 + x1 >= 4` in `[0, 10]²`, whose dual optimum is one.
    fn covering(factor: i64) -> problem::Problem {
        read(&fixture::program(
            &[(Some(0), Some(10)), (Some(0), Some(10))],
            &[(vec![(0, factor), (1, factor)], (Some(4 * factor), None))],
            &[1, 1],
            4,
        ))
    }

    #[test]
    fn an_optimal_pair_measures_zero_and_a_wrong_one_does_not() {
        let problem = covering(1);
        let exact = problem.assess(&[4.0, 0.0], &[1.0]).unwrap();
        let short = problem.assess(&[3.0, 0.0], &[1.0]).unwrap();
        let against = problem.assess(&[4.0, 0.0], &[-1.0]).unwrap();

        assert_eq!((exact.primal, exact.dual, exact.gap), (0.0, 0.0, 0.0));
        assert_eq!((exact.objective, exact.bound), (4.0, 4.0));
        assert!(short.primal > 0.05 && short.gap > 0.2, "{short:?}");
        assert!(against.dual > 0.1, "{against:?}");
    }

    #[test]
    fn row_multipliers_of_the_model_do_not_change_the_residuals() {
        let plain = covering(1).assess(&[3.0, 0.5], &[0.7]).unwrap();
        for factor in [10_i64, 1_000, 100_000] {
            let scaled = covering(factor)
                .assess(&[3.0, 0.5], &[0.7 / factor as f64])
                .unwrap();

            assert!((scaled.primal - plain.primal).abs() < 1e-12, "{factor}");
            assert!((scaled.dual - plain.dual).abs() < 1e-12, "{factor}");
            assert!((scaled.gap - plain.gap).abs() < 1e-9, "{factor}");
        }
    }

    // Free columns that each lean a little on an open side: harmless one by one, but together
    // they outweigh the contradiction.
    #[test]
    fn a_ray_is_charged_for_the_sum_of_its_violations() {
        for columns in [10_usize, 100, 1000] {
            let line: Vec<(usize, i64)> = (0..columns).map(|column| (column, 1)).collect();
            let program = fixture::program(
                &vec![(None, None); columns],
                &[(line, (Some(5), Some(5)))],
                &vec![0; columns],
                0,
            );
            let violation = read(&program).infeasibility(&[1.0]).unwrap().unwrap();

            assert!((violation - columns as f64).abs() < 1e-9, "{violation}");
        }
    }

    #[test]
    fn the_cost_scale_does_not_make_a_blocked_direction_a_ray() {
        for cost in [1_i64, 1_000, 1_000_000] {
            let program = fixture::program(
                &[(Some(0), Some(3)), (Some(0), None)],
                &[(vec![(0, 1), (1, -1)], (Some(-2), Some(2)))],
                &[-cost, 0],
                0,
            );
            let problem = read(&program);

            assert_eq!(problem.unboundedness(&[1.0, 1.0]).unwrap(), Some(1.0));
            assert_eq!(problem.unboundedness(&[0.0, 1.0]).unwrap(), None);
        }
    }
}
