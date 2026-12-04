//! Exact solution from a floating-point basis.
//!
//! # References
//!
//! - David L. Applegate, William Cook, Sanjeeb Dash, Daniel G. Espinoza (2007). Exact solutions to linear programming problems. Operations Research Letters 35(6):693-699.

pub mod certificate;
pub mod reduced;

use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One as _, Signed as _};

use milp_simplex::model::builder;
use milp_simplex::{basis, column, counter, model, row, term};

use crate::control::{job, tally};
use crate::lp::accounting;
use crate::model::column as core_column;
use crate::model::problem;
use crate::space::point;

/// Exact continuous-column completion driver for mixed-integer points.
///
/// Given a candidate point with integer assignments fixed, checks whether the continuous columns
/// admit an exact rational completion satisfying every row and bound, and certifies minimum cost
/// when `costs` prices any continuous column.
#[derive(Clone, Copy, Debug)]
pub struct Completion<'p> {
    problem: &'p problem::MipProblem,
    costs: &'p [(core_column::Id, i64)],
    boxes: Boxes,
    limit: u64,
}

impl<'p> Completion<'p> {
    /// Creates a completion driver using steering boxes for free continuous sides.
    pub fn new(
        problem: &'p problem::MipProblem,
        costs: &'p [(core_column::Id, i64)],
    ) -> Completion<'p> {
        Completion::boxed(problem, costs, Boxes::Steering)
    }

    /// Creates a completion driver applying `boxes` to free continuous column sides.
    pub fn boxed(
        problem: &'p problem::MipProblem,
        costs: &'p [(core_column::Id, i64)],
        boxes: Boxes,
    ) -> Completion<'p> {
        Completion {
            problem,
            costs,
            boxes,
            limit: u64::MAX,
        }
    }

    /// Limits exact rational elimination fallback steps to `limit`.
    pub fn limited(self, limit: u64) -> Completion<'p> {
        Completion { limit, ..self }
    }

    /// Completes `point` over continuous columns without pacing limits.
    pub fn complete(&self, point: &point::Point) -> Completed {
        self.complete_paced(point, &mut job::Pace::idle())
    }

    /// Completes `point` over continuous columns while metering LP work against `pace`.
    pub fn complete_paced(&self, point: &point::Point, pace: &mut job::Pace) -> Completed {
        let reduced = match reduced::Reduced::read(self.problem, point, self.boxes) {
            Ok(reduced) => reduced,
            Err(verdict) => return Completed::unsolved(verdict),
        };
        let costs = reduced.costs(self.costs);
        let priced = costs.iter().any(|cost| *cost != 0);
        if !priced && let Some(values) = reduced.met(&reduced.rounded()) {
            return Completed::unsolved(Verdict::Met(values));
        }

        reduced::Solving::solved(&reduced, (&costs, priced), self.limit, pace)
    }

    /// Converts completion LP engine counter deltas into a deterministic [`tally::Tally`].
    pub fn tally(before: counter::Counters, after: counter::Counters) -> tally::Tally {
        let engine = accounting::Counted::between(before, after);

        tally::Tally::apart(tally::Apart::completing(
            engine.pivots(),
            engine.touched(),
            tally::Apart::engine(
                engine.factored(),
                engine.updated(),
                engine.eliminated(),
                engine.replaced(),
            ),
        ))
        .add(tally::Tally::corrected(engine.corrected()))
    }

    // The reduced LP as the engine's model, with its columns' and rows' ids; none where it
    // cannot be built.
    fn model(
        reduced: &reduced::Reduced,
        costs: &[i64],
        priced: bool,
    ) -> Option<(model::Model, Vec<column::Id>, Vec<row::Id>)> {
        let mut built = builder::Builder::new();
        // A free side is built as one that only steers, so an infeasibility the engine reports
        // rests on no such side; with none free every column is built at its box.
        let columns = reduced
            .continuous()
            .iter()
            .enumerate()
            .map(|(at, (_, lower, upper))| {
                let boxed = column::Bounds::new(*lower, *upper).ok()?;
                match reduced.steering().get(at).copied() {
                    Some(steering) if steering.lower || steering.upper => {
                        built.steered(boxed, steering).ok()
                    }
                    _ => built.column(boxed).ok(),
                }
            })
            .collect::<Option<Vec<column::Id>>>()?;
        let rows = reduced
            .lines()
            .iter()
            .map(|line| {
                let terms = term::Terms::from_values(
                    line.terms()
                        .iter()
                        .map(|(at, a)| columns.get(*at).map(|id| (*id, *a)))
                        .collect::<Option<Vec<_>>>()?,
                )
                .ok()?;
                let side = |side: Option<i128>| side.map(i64::try_from).transpose().ok();
                let range = match (side(line.lower())?, side(line.upper())?) {
                    (Some(lower), Some(upper)) => row::Range::between(lower, upper).ok()?,
                    (Some(lower), None) => row::Range::AtLeast(lower),
                    (None, Some(upper)) => row::Range::AtMost(upper),
                    (None, None) => return None,
                };
                built.row(terms, range).ok()
            })
            .collect::<Option<Vec<row::Id>>>()?;
        let objective = match priced {
            true => term::Terms::from_values(
                columns
                    .iter()
                    .zip(costs)
                    .filter(|(_, cost)| **cost != 0)
                    .map(|(id, cost)| (*id, *cost)),
            )
            .ok()?,
            false => term::Terms::default(),
        };
        let (built, _) = built.objective(objective).ok()?;

        Some((built.build(), columns, rows))
    }

    // The verdict at the engine's optimum: its basis's values rebuilt exactly, met or not, and
    // the least where a cost prices a continuous column; none where they cannot be read.
    fn read(
        (columns, rows): &(Vec<basis::Status>, Vec<basis::Status>),
        reduced: &reduced::Reduced,
        (costs, priced): (&[i64], bool),
        limit: u64,
    ) -> Option<Verdict> {
        let (numerators, common_den) = Completion::rebuilt_scaled(reduced, columns, rows, limit)?;
        let met = reduced.met_scaled(&numerators, &common_den)?;
        let least = !priced
            || certificate::Certificate::new(reduced, costs, columns, rows)
                .limited(limit)
                .holds();

        Some(match least {
            true => Verdict::Met(met),
            false => Verdict::Feasible(met),
        })
    }

    // The continuous columns' values at the basis as exact numerators over a positive common
    // denominator: each nonbasic at the side its status names, each basic one solved from the
    // lines whose logicals stand at a side.
    fn rebuilt_scaled(
        reduced: &reduced::Reduced,
        columns: &[basis::Status],
        rows: &[basis::Status],
        limit: u64,
    ) -> Option<(Vec<BigInt>, BigInt)> {
        let rational = |value: i128| BigRational::from_integer(BigInt::from(value));
        let steering = |at: usize| reduced.steering().get(at).copied().unwrap_or_default();
        let fixed: Vec<Option<i128>> = reduced
            .continuous()
            .iter()
            .zip(columns)
            .enumerate()
            .map(|(at, ((_, lower, upper), status))| match status {
                basis::Status::Basic => Ok(None),
                basis::Status::Lower | basis::Status::Upper if reduced.open(at) => Ok(Some(0)),
                basis::Status::Lower if steering(at).lower => Err(()),
                basis::Status::Upper if steering(at).upper => Err(()),
                basis::Status::Lower => Ok(Some(i128::from(*lower))),
                basis::Status::Upper => Ok(Some(i128::from(*upper))),
            })
            .collect::<Result<_, ()>>()
            .ok()?;
        let equations = reduced
            .lines()
            .iter()
            .zip(rows)
            .filter_map(|(line, status)| {
                let side = match status {
                    basis::Status::Basic => return None,
                    basis::Status::Lower => line.lower(),
                    basis::Status::Upper => line.upper(),
                };
                // A logical at an open side stands where the engine clipped it to steer.
                let Some(side) = side else {
                    return Some(None);
                };
                let (terms, side) = line.terms().iter().try_fold(
                    (BTreeMap::new(), side),
                    |(mut terms, side), &(at, a)| {
                        let a_i128 = i128::from(a);
                        match fixed.get(at).copied().flatten() {
                            Some(value) => {
                                let delta = a_i128.checked_mul(value)?;
                                Some((terms, side.checked_sub(delta)?))
                            }
                            None => {
                                terms.insert(at, rational(a_i128));
                                Some((terms, side))
                            }
                        }
                    },
                )?;
                Some(Some((terms, rational(side))))
            })
            .collect::<Option<Vec<_>>>()?;
        let (solved, common_den) = certificate::System::limited(equations, limit).solve_scaled()?;
        let numerators = fixed
            .into_iter()
            .enumerate()
            .map(|(at, value)| match value {
                Some(fixed_val) => {
                    if common_den.is_one() {
                        Some(BigInt::from(fixed_val))
                    } else {
                        Some(BigInt::from(fixed_val) * &common_den)
                    }
                }
                None => solved.get(&at).cloned(),
            })
            .collect::<Option<Vec<_>>>()?;

        Some((numerators, common_den))
    }
}

/// Box convention applied to free sides of continuous columns when steering the completion LP.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Boxes {
    /// Use the problem's steering box for free sides.
    Steering,
    /// Use the simplex engine magnitude limit for free sides.
    Limit,
}

/// Outcome of a continuous-column completion call paired with its LP engine counters.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Completed {
    verdict: Verdict,
    counters: counter::Counters,
}

impl Completed {
    /// Pairs a completion `verdict` with the LP engine `counters`.
    pub fn new(verdict: Verdict, counters: counter::Counters) -> Completed {
        Completed { verdict, counters }
    }

    /// Creates a completion result reached without solving an LP.
    pub fn unsolved(verdict: Verdict) -> Completed {
        Completed::new(verdict, counter::Counters::default())
    }

    /// Returns the LP engine counters recorded during completion.
    pub fn counters(&self) -> counter::Counters {
        self.counters
    }

    /// Consumes this result and returns its [`Verdict`].
    pub fn verdict(self) -> Verdict {
        self.verdict
    }
}

/// A problem row with integer terms folded into its constant sides, leaving continuous terms.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Line {
    terms: Vec<(usize, i64)>,
    lower: Option<i128>,
    upper: Option<i128>,
}

impl Line {
    /// Constructs a reduced continuous-column row with optional `lower` and `upper` bounds.
    pub fn new(terms: Vec<(usize, i64)>, lower: Option<i128>, upper: Option<i128>) -> Line {
        Line {
            terms,
            lower,
            upper,
        }
    }

    /// Returns the continuous `(slot, coefficient)` terms.
    pub fn terms(&self) -> &[(usize, i64)] {
        &self.terms
    }

    /// Returns the optional lower bound on the row activity.
    pub fn lower(&self) -> Option<i128> {
        self.lower
    }

    /// Returns the optional upper bound on the row activity.
    pub fn upper(&self) -> Option<i128> {
        self.upper
    }

    /// Checks whether `values` satisfy both sides of this row in exact rational arithmetic.
    pub fn meets(&self, values: &[BigRational]) -> bool {
        let activity = self.terms.iter().try_fold(
            BigRational::from_integer(BigInt::from(0)),
            |sum, (at, a)| {
                values
                    .get(*at)
                    .map(|value| sum + value * BigRational::from_integer(BigInt::from(*a)))
            },
        );

        let rational = |side: i128| BigRational::from_integer(BigInt::from(side));
        activity.is_some_and(|activity| {
            self.lower.is_none_or(|side| rational(side) <= activity)
                && self.upper.is_none_or(|side| activity <= rational(side))
        })
    }

    // Fraction-free check over integer numerators sharing a positive common denominator.
    pub(crate) fn meets_scaled(&self, numerators: &[BigInt], common_den: &BigInt) -> bool {
        if !common_den.is_positive() {
            return false;
        }
        let Some(activity_num) = self.terms.iter().try_fold(BigInt::from(0), |sum, (at, a)| {
            numerators.get(*at).map(|num| sum + num * i128::from(*a))
        }) else {
            return false;
        };

        self.lower
            .is_none_or(|side| BigInt::from(side) * common_den <= activity_num)
            && self
                .upper
                .is_none_or(|side| activity_num <= BigInt::from(side) * common_den)
    }
}

/// Exact outcome of completing an integer assignment over continuous columns.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Verdict {
    /// Exact rational point satisfying all rows and bounds, certified minimum-cost when priced.
    Met(Vec<BigRational>),
    /// Exact rational feasible completion not certified minimum-cost.
    Feasible(Vec<BigRational>),
    /// Proven infeasible by integer-row contradiction or exact Farkas refutation.
    Refuted,
    /// Neither feasibility nor infeasibility could be certified within limits.
    Undecided,
    /// Interrupted by the caller's pace before completion finished.
    Stopped,
}

// A completion's pivot cap and the pivots its chunks have asked of it so far: a chunk asks at
// most what is left, each chunk the engine stopped on its budget takes what it asked, and the
// run ends once one ends otherwise or the cap is used up, so the budgets asked add up to the cap.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Chunks {
    cap: u32,
    taken: u32,
}

impl Chunks {
    // The cap of an LP of these many columns and rows: twenty pivots a column or row and a
    // thousand more, none taken yet.
    pub(crate) fn of(columns: usize, rows: usize) -> Chunks {
        Chunks::capped(
            u32::try_from(
                columns
                    .saturating_add(rows)
                    .saturating_mul(20)
                    .saturating_add(1_000),
            )
            .unwrap_or(u32::MAX),
        )
    }

    // A run under this cap, none taken yet.
    pub(crate) fn capped(cap: u32) -> Chunks {
        Chunks { cap, taken: 0 }
    }

    // The whole cap.
    pub(crate) fn cap(&self) -> u32 {
        self.cap
    }

    // The pivots the next chunk asks: the chunk, or what is left of the cap where that is less.
    pub(crate) fn asked(&self, chunk: u32) -> u32 {
        chunk.min(self.cap.saturating_sub(self.taken))
    }

    // Takes a chunk's ask from the cap; whether the run goes on, which it does only where the
    // engine stopped on that chunk's budget and some of the cap is left.
    pub(crate) fn took(&mut self, asked: u32, stopped_on_budget: bool) -> bool {
        self.taken = self.taken.saturating_add(asked);

        stopped_on_budget && self.taken < self.cap
    }
}

#[cfg(test)]
mod tests {
    use crate::completion;

    // A run whose every chunk the engine stops on its budget, the chunks sized as a pace would size
    // them: the budgets asked add up to the cap, the last is what was left, and the pivots taken never
    // pass the cap.
    #[test]
    fn the_chunks_asked_add_up_to_the_cap() {
        for cap in [1_u32, 16, 100, 1_000, 1_337] {
            let mut chunks = completion::Chunks::capped(cap);
            let mut sizes = [16_u32, 30, 7, 64, 250].iter().cycle();
            let mut asked = Vec::new();
            loop {
                let chunk = sizes.next().copied().unwrap_or(16);
                let ask = chunks.asked(chunk);
                asked.push((chunk, ask));
                let going = chunks.took(ask, true);
                assert!(chunks.taken <= chunks.cap());
                if !going {
                    break;
                }
            }
            let total: u64 = asked.iter().map(|(_, ask)| u64::from(*ask)).sum();
            assert_eq!(total, u64::from(cap));
            let before: u64 = total - asked.last().map_or(0, |(_, ask)| u64::from(*ask));
            let (chunk, last) = asked.last().copied().unwrap_or((0, 0));
            assert_eq!(u64::from(last), u64::from(cap) - before);
            assert!(last <= chunk);
            assert!(asked.iter().all(|(_, ask)| *ask > 0));
        }
        // A chunk the engine ends otherwise ends the run at once, and with no pace the first chunk
        // is the whole cap of today's formula.
        let mut chunks = completion::Chunks::capped(100);
        assert!(!chunks.took(chunks.asked(16), false));
        assert_eq!(chunks.taken, 16);
        let whole = completion::Chunks::of(3, 2);
        assert_eq!(whole.cap(), 1_100);
        assert_eq!(whole.asked(whole.cap()), 1_100);
        assert_eq!(completion::Chunks::of(usize::MAX, 1).cap(), u32::MAX);
    }
}
