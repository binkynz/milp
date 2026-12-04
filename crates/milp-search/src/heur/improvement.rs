//! Cost-improving 1-opt local search with shift repair and shared problem layout.
//!
//! # References
//!
//! - T. Berthold (2006). Primal Heuristics for Mixed Integer Programs. Diploma thesis, Technische Universität Berlin (carried out at Zuse Institute Berlin).
//! - Michel Minoux (1978). Accelerated greedy algorithms for maximizing submodular set functions. In Optimization Techniques, Lecture Notes in Control and Information Sciences 7, Springer, pp. 234-243.

pub(crate) mod place {
    //! Keep a point with every row's activity at it exact in i128, and a trail of the values moved, because a try moves a few columns, reads only their rows, and is taken back exactly when its repair fails.

    use std::sync::Arc;

    use milp_core::model::column;
    use milp_core::space::point;

    use crate::heur::improvement;

    // A point of the problem with each row's activity at it, over a layout of the problem under the
    // caller's upper limits (`improvement::Layout`), the indicator records' counts, for each literal, of
    // how many of its columns are away from zero and, for each column, how many of its literals are
    // at one or more, and the values moved since the start, so a caller can take moves back to a
    // mark. Every entry it reads is counted, the layout's reading among them, whether or not another
    // place built from the same layout read it first.
    #[derive(Clone, Debug)]
    pub(crate) struct Place {
        layout: Arc<improvement::Layout>,
        // Counts of records, at most the columns, held in 32 bits as a column's slot is.
        nonzero: Vec<u32>,
        raised: Vec<u32>,
        values: Vec<i128>,
        activities: Vec<i128>,
        trail: Vec<(usize, i128)>,
        touched: u64,
    }

    impl Place {
        // Past this, a side is open.
        pub(crate) const OPEN: i128 = improvement::Layout::OPEN;

        // The point with its rows' activities; none when it leaves a box, a row's range or an
        // indicator record, or an activity leaves i128.
        pub(crate) fn new(layout: Arc<improvement::Layout>, start: &point::Point) -> Option<Place> {
            let place = Place::read(layout, start)?;
            let met = (0..place.layout.height()).all(|row| place.shortfall(row) == 0);

            (met && place.kept()).then_some(place)
        }

        // The point with its rows' activities, some of them outside their ranges; none when it
        // leaves a box or an indicator record, or an activity leaves i128.
        pub(crate) fn broken(
            layout: Arc<improvement::Layout>,
            start: &point::Point,
        ) -> Option<Place> {
            let place = Place::read(layout, start)?;

            place.kept().then_some(place)
        }

        fn read(layout: Arc<improvement::Layout>, start: &point::Point) -> Option<Place> {
            let width = layout.width();
            let values: Vec<i128> = (0..width)
                .map(|slot| start.values().get(slot).copied().map(i128::from))
                .collect::<Option<Vec<i128>>>()?;
            let activities: Vec<i128> = layout
                .problem()
                .rows()
                .iter()
                .map(|(_, listed)| {
                    listed.terms().iter().try_fold(0_i128, |sum, (column, a)| {
                        sum.checked_add(
                            i128::from(*a).checked_mul(values.get(column.slot()).copied()?)?,
                        )
                    })
                })
                .collect::<Option<Vec<i128>>>()?;
            let nonzero: Vec<u32> = (0..width)
                .map(|literal| {
                    layout
                        .forces(literal)
                        .iter()
                        .filter(|forced| values.get(**forced).is_some_and(|value| *value != 0))
                        .count()
                })
                .map(|count| u32::try_from(count).unwrap_or(u32::MAX))
                .collect();
            let raised: Vec<u32> = (0..width)
                .map(|column| {
                    layout
                        .forced_by(column)
                        .iter()
                        .filter(|literal| values.get(**literal).is_some_and(|value| *value >= 1))
                        .count()
                })
                .map(|count| u32::try_from(count).unwrap_or(u32::MAX))
                .collect();
            // The column lists read every row's terms once, and the activities once more.
            let nonzeros = layout.entries().saturating_mul(2);

            Some(Place {
                layout,
                nonzero,
                raised,
                values,
                activities,
                trail: Vec::new(),
                touched: u64::try_from(nonzeros).unwrap_or(u64::MAX),
            })
        }

        // Whether every value lies in its box and keeps the indicator records.
        fn kept(&self) -> bool {
            (0..self.width()).all(|slot| {
                let value = self.value(slot);
                let (lower, upper) = self.range(slot);
                lower <= value && value <= upper && self.allowed(slot, value)
            })
        }

        pub(crate) fn touched(&self) -> u64 {
            self.touched
        }

        pub(crate) fn charge(&mut self, entries: usize) {
            self.touched = self
                .touched
                .saturating_add(u64::try_from(entries).unwrap_or(u64::MAX));
        }

        pub(crate) fn width(&self) -> usize {
            self.values.len()
        }

        pub(crate) fn value(&self, column: usize) -> i128 {
            self.values.get(column).copied().unwrap_or(0)
        }

        // The column's box under the caller's limits.
        pub(crate) fn range(&self, column: usize) -> (i128, i128) {
            self.layout.range(column)
        }

        pub(crate) fn activity(&self, row: usize) -> i128 {
            self.activities.get(row).copied().unwrap_or(0)
        }

        pub(crate) fn side(&self, row: usize) -> (i128, i128) {
            self.layout.side(row)
        }

        // How far the row's activity at the point lies below its range, as a positive shortfall,
        // or above it, as a negative one; zero within it.
        pub(crate) fn shortfall(&self, row: usize) -> i128 {
            Place::short(self.activity(row), self.side(row))
        }

        pub(crate) fn short(activity: i128, (lower, upper): (i128, i128)) -> i128 {
            match activity {
                activity if activity < lower => lower.saturating_sub(activity),
                activity if activity > upper => upper.saturating_sub(activity),
                _ => 0,
            }
        }

        pub(crate) fn rows_of(&self, column: usize) -> &[(usize, i64)] {
            self.layout.rows_of(column)
        }

        pub(crate) fn terms(&self, row: usize) -> &[(column::Id, i64)] {
            self.layout.terms(row)
        }

        // The columns the literal forces to zero while at one or more.
        pub(crate) fn forces(&self, literal: usize) -> &[usize] {
            self.layout.forces(literal)
        }

        // The literals that force the column to zero.
        pub(crate) fn forced_by(&self, column: usize) -> &[usize] {
            self.layout.forced_by(column)
        }

        // Whether the column at the value keeps every indicator record it is in, the others at
        // their values: a literal at one or more forces its column to zero.
        pub(crate) fn allowed(&self, column: usize, value: i128) -> bool {
            (value < 1 || self.nonzero.get(column).copied().unwrap_or(0) == 0)
                && (value == 0 || self.raised.get(column).copied().unwrap_or(0) == 0)
        }

        // The counts the column's records keep, once it moves from one value to the other; their
        // reading is counted.
        fn recount(&mut self, column: usize, before: i128, after: i128) {
            if (before != 0) != (after != 0) {
                let literals = self.layout.forced_by(column);
                self.touched = self
                    .touched
                    .saturating_add(u64::try_from(literals.len()).unwrap_or(u64::MAX));
                for literal in literals {
                    if let Some(count) = self.nonzero.get_mut(*literal) {
                        *count = match after != 0 {
                            true => count.saturating_add(1),
                            false => count.saturating_sub(1),
                        };
                    }
                }
            }
            if (before >= 1) != (after >= 1) {
                let forced = self.layout.forces(column);
                self.touched = self
                    .touched
                    .saturating_add(u64::try_from(forced.len()).unwrap_or(u64::MAX));
                for other in forced {
                    if let Some(count) = self.raised.get_mut(*other) {
                        *count = match after >= 1 {
                            true => count.saturating_add(1),
                            false => count.saturating_sub(1),
                        };
                    }
                }
            }
        }

        pub(crate) fn mark(&self) -> usize {
            self.trail.len()
        }

        // The column at the value, its rows' activities moved with it; reading its rows is counted.
        // False, with nothing moved, when an activity would leave i128.
        pub(crate) fn set(&mut self, column: usize, value: i128) -> bool {
            let before = self.value(column);
            let Some(change) = value.checked_sub(before) else {
                return false;
            };
            let rows = self.layout.rows_of(column);
            self.touched = self
                .touched
                .saturating_add(u64::try_from(rows.len()).unwrap_or(u64::MAX));
            let moved: Option<Vec<(usize, i128)>> = rows
                .iter()
                .map(|(row, a)| {
                    let activity = self.activities.get(*row).copied()?;
                    Some((
                        *row,
                        activity.checked_add(i128::from(*a).checked_mul(change)?)?,
                    ))
                })
                .collect();
            let Some(moved) = moved else {
                return false;
            };
            for (row, activity) in moved {
                if let Some(entry) = self.activities.get_mut(row) {
                    *entry = activity;
                }
            }
            if let Some(entry) = self.values.get_mut(column) {
                *entry = value;
            }
            self.recount(column, before, value);
            self.trail.push((column, before));

            true
        }

        // The columns moved since the mark with the value each held before its move, the latest
        // first.
        pub(crate) fn since(&self, mark: usize) -> Vec<(usize, i128)> {
            self.trail
                .get(mark..)
                .unwrap_or(&[])
                .iter()
                .rev()
                .copied()
                .collect()
        }

        // The trail entries added since the mark in chronological order, without allocating.
        pub(crate) fn trail_since(&self, mark: usize) -> &[(usize, i128)] {
            self.trail.get(mark..).unwrap_or(&[])
        }

        // The trail cut back to the mark, the values left as they stand.
        pub(crate) fn truncate(&mut self, mark: usize) {
            self.trail.truncate(mark);
        }

        // The moves so far kept: nothing before this can be taken back.
        pub(crate) fn settle(&mut self) {
            self.trail.clear();
        }

        // Every value as it stood at the mark.
        pub(crate) fn undo(&mut self, mark: usize) {
            while self.trail.len() > mark {
                let Some((column, before)) = self.trail.pop() else {
                    break;
                };
                // Going back to values the point held never leaves i128.
                if self.set(column, before) {
                    self.trail.pop();
                }
            }
        }

        // The point as it stands, which the caller's evaluation reads; it is not counted here, so the
        // count does not depend on how often a caller takes the point.
        pub(crate) fn point(&self) -> Option<point::Point> {
            self.values
                .iter()
                .map(|value| i64::try_from(*value).ok())
                .collect::<Option<Vec<i64>>>()
                .map(point::Point::new)
        }
    }
}
pub(crate) mod trial {
    //! 1-opt with a repair by shifting, its shifts chosen as a jump move is.
    //!
    //! # References
    //!
    //! - T. Berthold (2006). Primal Heuristics for Mixed Integer Programs. Diploma thesis, Technische Universität Berlin (carried out at Zuse Institute Berlin).
    //! - Bjørnar Luteberget, Giorgio Sartor (2023). Feasibility Jump: an LP-free Lagrangian MIP heuristic. Mathematical Programming Computation 15(2):365-388.

    use std::cmp::Ordering;
    use std::collections::{BTreeMap, BTreeSet};

    use crate::heur::improvement::{direction, place};

    // One try: a column moved to the end of its box its cost prefers, then each row that leaves its
    // range mended by shifting one column of that row, the one whose shift puts the fewest other
    // rows out of range, then changes the objective least, then takes the smallest share of their
    // room, then moves the most, ties in column order. A column with a cost moves only the way its
    // cost prefers, no column moves back the way it came, and no shift breaks an indicator record. A
    // row longer than `REPAIRABLE` is never read to mend it. The try ends with every row met and the
    // objective lower than before it, or fails once a row has no shift left, the shifts pass their
    // limit or the objective is not lower; a failed try leaves the caller to take its moves back. A
    // kept try reports the largest share it took of the room a long row had before it, on the side
    // it moved the row, which only orders. The same mending also moves a column to any target a
    // caller names, with no test of the objective, for moves the caller judges as a whole.
    #[derive(Clone, Copy, Debug)]
    pub(crate) struct Trial<'c> {
        costs: &'c [i64],
        steps: usize,
    }

    impl<'c> Trial<'c> {
        const STEPS: usize = 40;
        // A row of more terms than this is long: a limit shared across the problem.
        const LONG: usize = 64;
        const REPAIRABLE: usize = 1024;

        pub(crate) fn new(costs: &'c [i64]) -> Trial<'c> {
            Trial {
                costs,
                steps: Trial::STEPS,
            }
        }

        // A try whose shifts may pass `STEPS`, up to the given count: a move that closes a column
        // gating many others mends a row for each of them.
        pub(crate) fn reaching(costs: &'c [i64], steps: usize) -> Trial<'c> {
            Trial { costs, steps }
        }

        // The end of the column's box its cost prefers; none for a column with no cost.
        pub(crate) fn target(&self, place: &place::Place, column: usize) -> Option<i128> {
            let (lower, upper) = place.range(column);

            match self.costs.get(column).copied().unwrap_or(0).cmp(&0) {
                Ordering::Greater => Some(lower),
                Ordering::Less => Some(upper),
                Ordering::Equal => None,
            }
        }

        pub(crate) fn run(&self, place: &mut place::Place, column: usize) -> Option<f64> {
            let target = self.target(place, column)?;
            let (change, share) = self.run_to(place, column, target)?;
            if change >= 0 {
                return None;
            }

            Some(share)
        }

        // The column moved to the target and every row it breaks mended as a try mends them, with no
        // test of the objective: the objective's change and the share, once every row is met.
        pub(crate) fn run_to(
            &self,
            place: &mut place::Place,
            column: usize,
            target: i128,
        ) -> Option<(i128, f64)> {
            if target == place.value(column) || !place.allowed(column, target) {
                return None;
            }
            let mut long: BTreeMap<usize, i128> = BTreeMap::new();
            let mut change = self.change(column, target.saturating_sub(place.value(column)));
            self.note(place, column, &mut long);
            if !place.set(column, target) {
                return None;
            }
            // The columns moved, sorted, each with the way it first went: a try moves a few, read
            // for every term a shift weighs.
            let mut moved: Vec<(usize, Option<direction::Direction>)> = vec![(column, None)];
            let mut due: BTreeSet<usize> = place
                .rows_of(column)
                .iter()
                .map(|(row, _)| *row)
                .filter(|row| place.shortfall(*row) != 0)
                .collect();
            let mut steps = 0;

            while let Some(row) = due.pop_first() {
                let shortfall = place.shortfall(row);
                if shortfall == 0 {
                    continue;
                }
                steps += 1;
                if steps > self.steps || place.terms(row).len() > Trial::REPAIRABLE {
                    return None;
                }
                let (shifted, by) = self.shift(place, row, shortfall, &moved)?;
                change = change.saturating_add(self.change(shifted, by));
                self.note(place, shifted, &mut long);
                if !place.set(shifted, place.value(shifted).saturating_add(by)) {
                    return None;
                }
                if let Err(at) = moved.binary_search_by_key(&shifted, |(listed, _)| *listed) {
                    moved.insert(
                        at,
                        (
                            shifted,
                            Some(match by > 0 {
                                true => direction::Direction::Up,
                                false => direction::Direction::Down,
                            }),
                        ),
                    );
                }
                due.extend(
                    place
                        .rows_of(shifted)
                        .iter()
                        .map(|(other, _)| *other)
                        .filter(|other| place.shortfall(*other) != 0),
                );
            }

            let share = long.iter().fold(0.0_f64, |share, (row, before)| {
                let change = place.activity(*row).saturating_sub(*before);
                let (lower, upper) = place.side(*row);
                let room = match change > 0 {
                    true => upper.saturating_sub(*before),
                    false => before.saturating_sub(lower),
                };
                match change != 0 && room < place::Place::OPEN / 2 {
                    true => share.max(Trial::part(change, room)),
                    false => share,
                }
            });

            Some((change, share))
        }

        // The part a change takes of a room of at least one, as a float. Each side is read as a float
        // through 64 bits where it fits, which gives the same nearest float as from 128 bits and
        // takes one instruction where the wider reading takes a call.
        fn part(change: i128, room: i128) -> f64 {
            let change = change.unsigned_abs();
            let room = room.max(1);
            let numerator = match u64::try_from(change) {
                Ok(narrow) => narrow as f64,
                Err(_) => change as f64,
            };
            let denominator = match i64::try_from(room) {
                Ok(narrow) => narrow as f64,
                Err(_) => room as f64,
            };

            numerator / denominator
        }

        // The objective's change when the column moves by the amount.
        fn change(&self, column: usize, by: i128) -> i128 {
            i128::from(self.costs.get(column).copied().unwrap_or(0)).saturating_mul(by)
        }

        // The long rows the column lies in, with their activity before the try first moved them.
        fn note(&self, place: &mut place::Place, column: usize, long: &mut BTreeMap<usize, i128>) {
            place.charge(place.rows_of(column).len());
            for (row, _) in place.rows_of(column) {
                if place.terms(*row).len() > Trial::LONG {
                    long.entry(*row).or_insert(place.activity(*row));
                }
            }
        }

        // The shift that mends the row best, as the column and the signed amount it moves.
        fn shift(
            &self,
            place: &mut place::Place,
            row: usize,
            shortfall: i128,
            moved: &[(usize, Option<direction::Direction>)],
        ) -> Option<(usize, i128)> {
            place.charge(place.terms(row).len());
            let mut best: Option<((usize, i128, f64, i128, usize), i128)> = None;
            let mut weighed: usize = 0;

            for (column, a) in place
                .terms(row)
                .iter()
                .map(|(column, a)| (column.slot(), *a))
            {
                let direction = direction::Direction::of(shortfall > 0, a);
                // A column with a cost never moves the way its cost does not prefer: that try would
                // have to win it back elsewhere, which reads far more than it finds.
                let cost = self.costs.get(column).copied().unwrap_or(0);
                let worsens = match direction {
                    direction::Direction::Up => cost > 0,
                    direction::Direction::Down => cost < 0,
                };
                let back = match moved
                    .binary_search_by_key(&column, |(listed, _)| *listed)
                    .ok()
                    .and_then(|at| moved.get(at))
                    .map(|(_, went)| went)
                {
                    Some(None) => true,
                    Some(Some(went)) => *went != direction,
                    None => false,
                };
                if worsens || back {
                    continue;
                }
                let value = place.value(column);
                let (lower, upper) = place.range(column);
                let room = match direction {
                    direction::Direction::Up => upper.saturating_sub(value),
                    direction::Direction::Down => value.saturating_sub(lower),
                };
                // In 64 bits where the shortfall fits, which gives the same quotient and takes one
                // instruction where the wider division takes a call.
                let need = match u64::try_from(shortfall.unsigned_abs()) {
                    Ok(narrow) => u128::from(narrow.div_ceil(a.unsigned_abs())),
                    Err(_) => shortfall
                        .unsigned_abs()
                        .div_ceil(u128::from(a.unsigned_abs())),
                };
                let amount = i128::try_from(need).unwrap_or(i128::MAX).min(room);
                let by = direction.signed(amount);
                if amount <= 0 || !place.allowed(column, value.saturating_add(by)) {
                    continue;
                }
                let key = self.weigh(place, row, column, by);
                weighed = weighed.saturating_add(place.rows_of(column).len());
                let better = best.as_ref().is_none_or(|(held, _)| {
                    key.0
                        .cmp(&held.0)
                        .then(key.1.cmp(&held.1))
                        .then(key.2.total_cmp(&held.2))
                        .then(held.3.cmp(&key.3))
                        .then(key.4.cmp(&held.4))
                        == Ordering::Less
                });
                if better {
                    best = Some((key, by));
                }
            }

            place.charge(weighed);

            best.map(|((_, _, _, _, column), by)| (column, by))
        }

        // How a shift of the column by the amount weighs: the other rows it puts out of range, the
        // objective's change, the share of the other rows' room it takes, how far it moves, and the
        // column, for ties; the caller counts its reading of the column's rows.
        fn weigh(
            &self,
            place: &place::Place,
            row: usize,
            column: usize,
            by: i128,
        ) -> (usize, i128, f64, i128, usize) {
            let (broken, share) = place
                .rows_of(column)
                .iter()
                .filter(|(other, _)| *other != row)
                .fold((0_usize, 0.0_f64), |(broken, share), (other, b)| {
                    let activity = place.activity(*other);
                    let change = i128::from(*b).saturating_mul(by);
                    let after = activity.saturating_add(change);
                    let side = place.side(*other);
                    let breaks =
                        place.shortfall(*other) == 0 && place::Place::short(after, side) != 0;
                    let room = match change > 0 {
                        true => side.1.saturating_sub(activity),
                        false => activity.saturating_sub(side.0),
                    };
                    let taken = match room < place::Place::OPEN / 2 {
                        true => Trial::part(change, room),
                        false => 0.0,
                    };
                    (broken.saturating_add(usize::from(breaks)), share + taken)
                });

            (
                broken,
                self.change(column, by),
                share,
                by.saturating_abs(),
                column,
            )
        }
    }
}

use std::collections::BTreeSet;
use std::sync::Arc;

use milp_core::lp::propagation::activity;
use milp_core::lp::propagation::activity::lists;
use milp_core::model::{column, level, problem, row};
use milp_core::space::point;
use milp_simplex::row as engine_row;

use crate::heur::candidate;

/// Lazy-greedy 1-opt local improvement search with shift repair over a feasible point.
///
/// Evaluates moving costed integer columns toward their preferred bound and mending violated rows
/// by shifting partner columns, selecting moves lazily in ascending order of slack-share cost.
#[derive(Clone, Debug)]
pub struct Improvement {
    place: place::Place,
    costs: Vec<i64>,
    live: Vec<usize>,
    phase: phase::Phase,
    kept: bool,
}

/// Shared read-only index of a problem's rows, bounds, column incidences, and indicator forces
/// under caller row and column upper limits.
#[derive(Clone, Debug)]
pub struct Layout {
    problem: Arc<problem::MipProblem>,
    ranges: Vec<(i128, i128)>,
    rows_of: lists::Lists<(usize, i64)>,
    boxes: Vec<activity::Bounds>,
    forces: lists::Lists<usize>,
    forced_by: lists::Lists<usize>,
}

/// Progress outcome returned by [`Improvement::advance`] and [`crate::heur::coverdrop::CoverDrop::advance`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Stride {
    /// Reached the entry-read limit with remaining candidate moves.
    Paused,
    /// Exhausted all candidate moves without further improvement.
    Exhausted,
    /// Kept an improving move and stopped early under [`Until::Kept`].
    Kept,
}

/// Stopping granularity for [`Improvement::advance`] and [`crate::heur::coverdrop::CoverDrop::advance`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Until {
    /// Run until the entry-read limit is reached or all moves are exhausted.
    Limit,
    /// Stop as soon as a single improving move is kept.
    Kept,
}

impl Improvement {
    /// Creates an improvement search from `start` over `layout` priced at `level`; returns `None`
    /// if `start` violates any bound, row, limit, or indicator record.
    pub fn new(layout: Arc<Layout>, level: level::Id, start: &point::Point) -> Option<Improvement> {
        let costs = Improvement::costs(layout.problem(), level);
        let integers: Vec<bool> = layout
            .problem()
            .columns()
            .iter()
            .map(|(_, listed)| listed.integrality() == column::Integrality::Integer)
            .collect();
        let place = place::Place::new(layout, start)?;
        let trial = trial::Trial::new(&costs);
        let live: Vec<usize> = (0..place.width())
            .filter(|column| integers.get(*column).copied().unwrap_or(false))
            .filter(|column| {
                trial
                    .target(&place, *column)
                    .is_some_and(|target| target != place.value(*column))
            })
            .collect();

        Some(Improvement {
            place,
            costs,
            live,
            phase: phase::Phase::Scoring {
                at: 0,
                scores: BTreeSet::new(),
            },
            kept: false,
        })
    }

    /// Returns total entries read so far.
    pub fn touched(&self) -> u64 {
        self.place.touched()
    }

    /// Takes the improved candidate point if at least one move was kept since the last call.
    pub fn take(&mut self) -> Option<candidate::Candidate> {
        if !std::mem::replace(&mut self.kept, false) {
            return None;
        }

        self.place.point().map(candidate::Candidate::Complete)
    }

    /// Advances until cumulative entries read reach `limit`, no moves remain, or (under
    /// [`Until::Kept`]) a move is kept.
    pub fn advance(&mut self, limit: u64, until: Until) -> Stride {
        loop {
            if self.place.touched() >= limit {
                return Stride::Paused;
            }
            let trial = trial::Trial::new(&self.costs);
            match &mut self.phase {
                phase::Phase::Scoring { at, scores } => match self.live.get(*at).copied() {
                    Some(column) => {
                        *at = at.saturating_add(1);
                        let mark = self.place.mark();
                        if let Some(share) = trial.run(&mut self.place, column) {
                            scores.insert((share::Share::new(share), column));
                        }
                        self.place.undo(mark);
                    }
                    None => {
                        self.phase = phase::Phase::Keeping {
                            waiting: std::mem::take(scores),
                        };
                    }
                },
                phase::Phase::Keeping { waiting } => match waiting.pop_first() {
                    Some((_, column)) => {
                        let mark = self.place.mark();
                        match trial.run(&mut self.place, column).map(share::Share::new) {
                            None => self.place.undo(mark),
                            Some(share)
                                if waiting.first().is_some_and(|(least, _)| share > *least) =>
                            {
                                self.place.undo(mark);
                                waiting.insert((share, column));
                            }
                            Some(_) => {
                                self.kept = true;
                                if until == Until::Kept {
                                    return Stride::Kept;
                                }
                            }
                        }
                    }
                    None => self.phase = phase::Phase::Exhausted,
                },
                phase::Phase::Exhausted => return Stride::Exhausted,
            }
        }
    }

    // Each column's cost under the level's objective, in column order.
    pub(crate) fn costs(problem: &problem::MipProblem, level: level::Id) -> Vec<i64> {
        let terms = problem
            .objectives()
            .level(level)
            .and_then(|listed| problem.objectives().objective(listed.objective()))
            .map_or(&[][..], |objective| objective.terms());

        terms.iter().fold(
            vec![0_i64; problem.columns().len()],
            |mut costs, (column, cost)| {
                if let Some(entry) = costs.get_mut(column.slot()) {
                    *entry = *cost;
                }
                costs
            },
        )
    }
}

impl Layout {
    // Past this, a side is open.
    pub(crate) const OPEN: i128 = i128::MAX / 4;

    /// Builds a shared layout for `problem` with optional upper limits on `rows` and `columns`.
    pub fn new(
        problem: Arc<problem::MipProblem>,
        rows: &[(row::Id, i128)],
        columns: &[(column::Id, i128)],
    ) -> Layout {
        let width = problem.columns().len();
        let column_caps = Layout::caps(columns.iter().map(|(id, cap)| (id.slot(), *cap)), width);
        let row_caps = Layout::caps(
            rows.iter().map(|(id, cap)| (id.slot(), *cap)),
            problem.rows().len(),
        );
        let boxes: Vec<activity::Bounds> = problem
            .columns()
            .iter()
            .map(|(id, listed)| {
                let (lower, upper) = (
                    i128::from(listed.bounds().lower()),
                    i128::from(listed.bounds().upper()),
                );
                let cap = column_caps.get(id.slot()).copied().flatten();

                activity::Bounds::of((lower, cap.map_or(upper, |cap| upper.min(cap)).max(lower)))
            })
            .collect();
        let ranges: Vec<(i128, i128)> = problem
            .rows()
            .iter()
            .map(|(id, listed)| {
                let (lower, upper) = match listed.range() {
                    engine_row::Range::AtMost(upper) => (-Layout::OPEN, i128::from(upper)),
                    engine_row::Range::AtLeast(lower) => (i128::from(lower), Layout::OPEN),
                    engine_row::Range::Between(between) => {
                        (i128::from(between.lower()), i128::from(between.upper()))
                    }
                    engine_row::Range::Equal(value) => (i128::from(value), i128::from(value)),
                };
                let cap = row_caps.get(id.slot()).copied().flatten();

                (lower, cap.map_or(upper, |cap| upper.min(cap)))
            })
            .collect();
        let rows_of = lists::Lists::of(width, || {
            problem.rows().iter().flat_map(|(id, listed)| {
                listed
                    .terms()
                    .iter()
                    .map(move |(column, a)| (column.slot(), (id.slot(), *a)))
            })
        });
        let records = problem.indicators().records();
        let forces = lists::Lists::of(width, || {
            records
                .iter()
                .map(|record| (record.literal().slot(), record.forced().slot()))
        });
        let forced_by = lists::Lists::of(width, || {
            records
                .iter()
                .map(|record| (record.forced().slot(), record.literal().slot()))
        });

        Layout {
            problem,
            ranges,
            rows_of,
            boxes,
            forces,
            forced_by,
        }
    }

    /// Returns the underlying MIP problem.
    pub fn problem(&self) -> &Arc<problem::MipProblem> {
        &self.problem
    }

    pub(crate) fn width(&self) -> usize {
        self.rows_of.width()
    }

    pub(crate) fn height(&self) -> usize {
        self.ranges.len()
    }

    // The entries of every row, as the column lists hold them.
    pub(crate) fn entries(&self) -> usize {
        self.rows_of.len()
    }

    // The column's box under the caller's limits.
    pub(crate) fn range(&self, column: usize) -> (i128, i128) {
        self.boxes
            .get(column)
            .copied()
            .map_or((0, 0), activity::Bounds::wide)
    }

    pub(crate) fn side(&self, row: usize) -> (i128, i128) {
        self.ranges
            .get(row)
            .copied()
            .unwrap_or((-Layout::OPEN, Layout::OPEN))
    }

    pub(crate) fn rows_of(&self, column: usize) -> &[(usize, i64)] {
        self.rows_of.get(column)
    }

    pub(crate) fn terms(&self, row: usize) -> &[(column::Id, i64)] {
        self.problem
            .rows()
            .get(row::Id::new(u32::try_from(row).unwrap_or(u32::MAX)))
            .map_or(&[][..], |listed| listed.terms())
    }

    // The columns the literal forces to zero while at one or more.
    pub(crate) fn forces(&self, literal: usize) -> &[usize] {
        self.forces.get(literal)
    }

    // The literals that force the column to zero.
    pub(crate) fn forced_by(&self, column: usize) -> &[usize] {
        self.forced_by.get(column)
    }

    // The least of the limits given for each slot, none where none is given.
    fn caps(limits: impl Iterator<Item = (usize, i128)>, width: usize) -> Vec<Option<i128>> {
        limits.fold(
            vec![None; width],
            |mut caps: Vec<Option<i128>>, (slot, cap)| {
                if let Some(entry) = caps.get_mut(slot) {
                    *entry = Some(entry.map_or(cap, |held: i128| held.min(cap)));
                }
                caps
            },
        )
    }
}

pub(crate) mod direction {
    // Which way a column's value moves: up towards its upper bound or down towards its lower.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub(crate) enum Direction {
        Up,
        Down,
    }

    impl Direction {
        // The move that takes the activity a x the way the sign asks, positive for up.
        pub(crate) fn of(rise: bool, a: i64) -> Direction {
            match rise == (a > 0) {
                true => Direction::Up,
                false => Direction::Down,
            }
        }

        pub(crate) fn signed(self, amount: i128) -> i128 {
            match self {
                Direction::Up => amount,
                Direction::Down => amount.saturating_neg(),
            }
        }
    }
}

pub(crate) mod phase {
    use std::collections::BTreeSet;

    use crate::heur::improvement::share;

    // Where the run stands: trying every live column once and taking each try back, with the share
    // of the long rows' room each took; then keeping tries least share first, each tried again
    // before it is kept and put back with its new share when that now passes the least share still
    // waiting; or done, once no try is left.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub(crate) enum Phase {
        Scoring {
            at: usize,
            scores: BTreeSet<(share::Share, usize)>,
        },
        Keeping {
            waiting: BTreeSet<(share::Share, usize)>,
        },
        Exhausted,
    }
}

pub(crate) mod share {
    use std::cmp::Ordering;

    // The largest share of a long row's room a try took; it only orders tries.
    #[derive(Clone, Copy, Debug)]
    pub(crate) struct Share(f64);

    impl Share {
        pub(crate) fn new(share: f64) -> Share {
            Share(share)
        }
    }

    impl PartialEq for Share {
        fn eq(&self, other: &Share) -> bool {
            self.cmp(other) == Ordering::Equal
        }
    }

    impl Eq for Share {}

    impl PartialOrd for Share {
        fn partial_cmp(&self, other: &Share) -> Option<Ordering> {
            Some(self.cmp(other))
        }
    }

    impl Ord for Share {
        fn cmp(&self, other: &Share) -> Ordering {
            self.0.total_cmp(&other.0)
        }
    }
}
