//! Brings the few reduced costs that lean on an open side of their column off it.
//!
//! Until an interior point is nearly dual feasible, some columns with one side have a reduced cost
//! of the wrong sign, and one of them is enough for its multipliers to prove no bound. A step on the
//! multiplier of a row the column has an entry in puts that right, and the other columns of the row
//! take what the step does to theirs. A column with two sides takes anything, so where most columns
//! have both there nearly always is such a row. Of the rows that can go all the way, the one that
//! leaves the best bound does.
//!
//! The steps only steer: what the multipliers prove is evaluated exactly elsewhere.

use milp_core::clock;
use milp_core::index::Key as _;

use super::{kernel, problem};
use crate::{session, slot};

const SITE: &&str = &"barrier::lift";

// Columns past which too much of the dual is missing.
const COLUMNS: usize = 64;
// Steps one column may take.
const STEPS: u32 = 8;
// How far past zero a reduced cost is brought relative to the terms it is the sum of, which is well
// above what rounding the multipliers does to it.
const MARGIN: f64 = 1e-9;
// Share of the way to an open side a step goes where one stops it.
const SHORT: f64 = 0.9;

// A step on the multiplier of `row`: its size, the share of the wanted step that is, and what it
// adds to the bound.
#[derive(Clone, Copy, Debug)]
struct Step {
    row: slot::Row,
    by: f64,
    share: f64,
    gain: f64,
}

impl Step {
    fn beats(self, other: Step) -> bool {
        let order = self.share.total_cmp(&other.share);

        order.then(self.gain.total_cmp(&other.gain)).is_gt()
    }
}

/// Steps on `y` until no entry of `reduced`, kept at `c - Aᵀy`, leans on an open side, and tells
/// whether that worked. Reads at most a few passes over the matrix. The multipliers of `y` must
/// lean on no open side of their rows, and none of them does after.
pub(super) fn lift(
    problem: &problem::Problem,
    y: &mut [f64],
    reduced: &mut [f64],
    clock: &mut clock::DetClock,
) -> Result<bool, session::InvariantError> {
    let mut leaning = Vec::new();
    for ((column, side), &value) in (0_u32..).zip(&problem.columns).zip(&*reduced) {
        if !value.is_finite() {
            return Ok(false);
        }
        if side.bears(value) {
            continue;
        }
        if side.open() || leaning.len() == COLUMNS {
            return Ok(false);
        }
        leaning.push(column);
    }

    let mut left = kernel::ops(problem.by_column.nonzeros());
    let all = left;
    let mut lifted = true;
    for column in leaning {
        lifted = lifted && clear(problem, (y, reduced), column, &mut left)?;
    }
    kernel::Step::Pass.charge(clock, all - left);
    Ok(lifted)
}

// Steps until the reduced cost of `column` leans on a finite side, reading at most `left` entries.
fn clear(
    problem: &problem::Problem,
    (y, reduced): (&mut [f64], &mut [f64]),
    column: u32,
    left: &mut u64,
) -> Result<bool, session::InvariantError> {
    let at = column as usize;
    let side = kernel::at(&problem.columns, at, SITE)?;
    let line = || problem.by_column.line(column).into_iter().flatten();
    let mut gross = kernel::at(&problem.cost, at, SITE)?.abs();
    for (row, entry) in line() {
        gross += (entry * kernel::at(y, row.slot(), SITE)?).abs();
    }
    let margin = if side.lower.is_finite() {
        MARGIN
    } else {
        -MARGIN
    };

    for _ in 0..STEPS {
        let value = kernel::at(reduced, at, SITE)?;
        if side.bears(value) {
            return Ok(true);
        }
        let mut best: Option<Step> = None;
        for (row, entry) in line() {
            let length = problem
                .by_row
                .length(kernel::narrow(row.slot(), SITE)?)
                .ok_or(session::InvariantError { at: SITE })?;
            let Some(rest) = left.checked_sub(kernel::ops(length)) else {
                return Ok(false);
            };
            *left = rest;
            let by = (value - margin * gross) / entry;
            if !by.is_finite() {
                continue;
            }
            let step = longest(problem, (y, reduced), (row, by), at)?;
            if step.share > 0.0
                && step.by.is_finite()
                && step.gain.is_finite()
                && best.is_none_or(|best| step.beats(best))
            {
                best = Some(step);
            }
        }
        let Some(step) = best else {
            return Ok(false);
        };
        *kernel::at_mut(y, step.row.slot(), SITE)? += step.by;
        let row = kernel::narrow(step.row.slot(), SITE)?;
        for (var, entry) in problem.by_row.line(row).into_iter().flatten() {
            *kernel::at_mut(reduced, var.slot(), SITE)? -= entry * step.by;
        }
    }
    Ok(side.bears(kernel::at(reduced, at, SITE)?))
}

// As much of a step by `by` on `row` as brings nothing but `column` nearer an open side than
// `SHORT` allows.
fn longest(
    problem: &problem::Problem,
    (y, reduced): (&[f64], &[f64]),
    (row, by): (slot::Row, f64),
    column: usize,
) -> Result<Step, session::InvariantError> {
    let number = kernel::narrow(row.slot(), SITE)?;
    let line = || problem.by_row.line(number).into_iter().flatten();
    let own = kernel::at(&problem.rows, row.slot(), SITE)?;
    let multiplier = kernel::at(y, row.slot(), SITE)?;

    let mut share = allowed(own, multiplier, by);
    for (var, entry) in line().filter(|(var, _)| var.slot() != column) {
        let side = kernel::at(&problem.columns, var.slot(), SITE)?;
        let value = kernel::at(reduced, var.slot(), SITE)?;
        share = share.min(allowed(side, value, -entry * by));
    }
    let by = by * share;
    let worth =
        |side: problem::Interval, value: f64| side.support(value).map_or(0.0, |at| at * value);
    let mut gain = worth(own, multiplier + by) - worth(own, multiplier);
    for (var, entry) in line() {
        let side = kernel::at(&problem.columns, var.slot(), SITE)?;
        let value = kernel::at(reduced, var.slot(), SITE)?;
        gain += worth(side, value - entry * by) - worth(side, value);
    }

    Ok(Step {
        row,
        by,
        share,
        gain,
    })
}

// The share of a change of `value` by `change` that keeps it off an open side of `side`.
fn allowed(side: problem::Interval, value: f64, change: f64) -> f64 {
    if side.bears(value + change) {
        1.0
    } else if value == 0.0 || !side.bears(value) {
        0.0
    } else {
        let ratio = SHORT * (value / change).abs();
        if ratio.is_finite() { ratio } else { 0.0 }
    }
}

#[cfg(test)]
mod tests {
    use crate::barrier::{fixture, lift, problem};

    fn read(program: &fixture::Program) -> problem::Problem {
        problem::Problem::read(&program.model, program.objective).unwrap()
    }

    fn leaning(problem: &problem::Problem, y: &[f64]) -> usize {
        let reduced = problem.reduced_costs(y).unwrap();
        let columns = problem.columns.iter().zip(&reduced);

        columns
            .chain(problem.rows.iter().zip(y))
            .filter(|(side, value)| !side.bears(**value))
            .count()
    }

    fn lifted(problem: &problem::Problem, y: &mut [f64]) -> bool {
        let mut reduced = problem.reduced_costs(y).unwrap();

        lift::lift(problem, y, &mut reduced, &mut fixture::clock()).unwrap()
    }

    // `min x0` for an open `x0` next to a boxed column in the first row and an open one in the
    // second.
    fn choice() -> problem::Problem {
        read(&fixture::program(
            &[(Some(0), None), (Some(0), Some(1)), (Some(0), None)],
            &[
                (vec![(0, 1), (1, 1)], (Some(1), None)),
                (vec![(0, 1), (2, -1)], (Some(1), Some(9))),
            ],
            &[1, 0, 0],
            1,
        ))
    }

    #[test]
    fn the_row_whose_columns_can_take_it_pays() {
        let problem = choice();
        let mut y = [2.0, 0.0];
        assert_eq!(leaning(&problem, &y), 1);

        assert!(lifted(&problem, &mut y));
        assert_eq!(leaning(&problem, &y), 0);
        assert!((y[0] - 1.0).abs() < 1e-6 && y[1] == 0.0, "{y:?}");
    }

    // The first row can give up its whole multiplier and no more, so the second gives the rest.
    #[test]
    fn a_column_one_row_cannot_clear_takes_several() {
        let problem = choice();
        let mut y = [0.5, 1.0];

        assert!(lifted(&problem, &mut y));
        assert_eq!(leaning(&problem, &y), 0);
        assert!(y[0] + y[1] <= 1.0, "{y:?}");
    }

    #[test]
    fn a_free_column_or_too_many_leaning_ones_are_left_as_they_are() {
        let free = read(&fixture::program(
            &[(None, None), (Some(0), Some(1))],
            &[(vec![(0, 1), (1, 1)], (Some(1), Some(2)))],
            &[1, 0],
            0,
        ));
        let mut y = [0.5];
        assert!(!lifted(&free, &mut y));
        assert_eq!(y, [0.5]);

        for (columns, works) in [(lift::COLUMNS, true), (lift::COLUMNS + 1, false)] {
            let rows: Vec<_> = (0..columns)
                .map(|column| (vec![(column, 1)], (Some(1), None)))
                .collect();
            let many = read(&fixture::program(
                &vec![(Some(0), None); columns],
                &rows,
                &vec![1; columns],
                0,
            ));
            assert_eq!(lifted(&many, &mut vec![2.0; columns]), works);
        }
    }

    // Whatever multipliers come in, a lift that works leaves none on an open side and a bound that
    // holds, and one that does not is told apart.
    #[test]
    fn what_is_lifted_promises_a_bound() {
        let mut worked = 0;
        for seed in 0..40 {
            let program = fixture::Planted {
                rows: 40,
                columns: 90,
                dense: 0,
                seed,
            }
            .mostly_boxed(6);
            let problem = read(&program);
            for scale in [0.1, 1.0, 10.0] {
                let mut y: Vec<f64> = (0..40_u32)
                    .map(|row| scale * (f64::from(row * 7 % 11) - 5.0))
                    .collect();
                let mut clock = fixture::clock();
                let Some(bound) = problem.promise(&mut y, &mut clock).unwrap() else {
                    continue;
                };
                worked += usize::from(clock.spent_sub_ticks() > 0);
                assert_eq!(leaning(&problem, &y), 0, "{seed} {scale}");
                assert!(bound <= program.optimum as f64 + 1e-6, "{seed} {scale}");
            }
        }
        assert!(worked > 20, "{worked}");
    }
}
