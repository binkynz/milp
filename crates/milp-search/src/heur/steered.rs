//! Relaxed-point-steered primal constructions (`Open`, `Close`, `Value`, and `shortfall`).

pub mod shortfall {
    //! Lazy greedy shortfall-covering steered primal construction.
    //!
    //! # References
    //!
    //! - V. Chvátal (1979). A greedy heuristic for the set-covering problem. Mathematics of Operations Research 4(3):233-235.
    //! - Michel Minoux (1978). Accelerated greedy algorithms for maximizing submodular set functions. In Optimization Techniques, Lecture Notes in Control and Information Sciences 7, Springer, pp. 234-243.

    use std::collections::BinaryHeap;

    use milp_core::lp::propagation::activity;
    use milp_core::lp::structure::opening;
    use milp_core::model::column;
    use milp_core::space::point;
    use milp_simplex::bound;

    use crate::heur::candidate;
    use crate::heur::steered::{self, fill};

    /// Steered primal construction opening columns by lazy greedy shortfall coverage per unit cost,
    /// closing unused openers in steering order, and filling remaining integer columns by propagation.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
    pub struct Shortfall;

    impl Shortfall {
        const THRESHOLD: f64 = 0.05;

        /// Runs the shortfall-covering steered construction within `limit` entry reads, returning the
        /// candidate (if any) and entries read.
        pub fn run(
            &self,
            ground: &steered::Ground<'_>,
            openers: &opening::Openers,
            point: Option<&point::Relaxed>,
            limit: u64,
        ) -> (Option<candidate::Candidate>, u64) {
            let (mut activities, holds) = ground.activities(limit);
            if !holds {
                return (None, activities.touched());
            }
            let costs = ground.costs();
            let chosen: Vec<(f64, column::Id)> = openers
                .openers()
                .iter()
                .filter_map(|opener| {
                    let value = ground.steered(point, opener.column())?;
                    (value > Shortfall::THRESHOLD).then_some((value, opener.column()))
                })
                .collect();
            let built = match Shortfall::open(&mut activities, &chosen, limit)
                && Shortfall::cover(&mut activities, openers, &costs, limit)
            {
                true => {
                    let key = |column: column::Id| {
                        ground.steered(point, column).unwrap_or_else(|| {
                            -(costs.get(column.slot()).copied().unwrap_or(0) as f64)
                        })
                    };
                    let mut ranked: Vec<(f64, column::Id)> = openers
                        .openers()
                        .iter()
                        .map(|opener| (key(opener.column()), opener.column()))
                        .collect();
                    ranked.sort_by(|left, right| {
                        left.0.total_cmp(&right.0).then(left.1.cmp(&right.1))
                    });
                    let closing: Vec<column::Id> =
                        ranked.iter().map(|(_, column)| *column).collect();
                    match steered::Open::close(&mut activities, &closing, limit) {
                        true => fill::Fill::new(&costs, limit).finish(ground, &mut activities),
                        false => None,
                    }
                }
                false => None,
            };

            (built, activities.touched())
        }

        // The point's chosen columns opened, largest value first, an open that empties a box left as
        // it was; false when the reading ran out.
        fn open(
            activities: &mut activity::Activities<'_>,
            chosen: &[(f64, column::Id)],
            limit: u64,
        ) -> bool {
            let mut chosen = chosen.to_vec();
            chosen.sort_by(|left, right| right.0.total_cmp(&left.0).then(left.1.cmp(&right.1)));
            for (_, column) in chosen {
                let Some((lower, upper)) = activities.range(column) else {
                    continue;
                };
                if lower == upper {
                    continue;
                }
                let mark = activities.mark();
                match activities.fix(column, upper, limit) {
                    activity::Verdict::Holds => {}
                    activity::Verdict::Empty => activities.undo(mark),
                    activity::Verdict::Spent => return false,
                }
            }

            true
        }

        // What an opening column's gated columns would cover of what the rows lack, over its cost,
        // an open column costing nothing; none when they cover nothing or it cannot open.
        fn score(
            activities: &mut activity::Activities<'_>,
            opener: &opening::Opener,
            costs: &[i64],
        ) -> Option<f64> {
            let (_, upper) = activities.range(opener.column())?;
            if upper < 1 {
                return None;
            }
            let covered = opener
                .gated()
                .iter()
                .map(|(column, capacity)| activities.help(*column).min(*capacity).max(0))
                .fold(0_i128, i128::saturating_add);
            if covered == 0 {
                return None;
            }
            let cost = match activities.range(opener.column()) {
                Some((lower, _)) if lower >= 1 => 0,
                Some(_) | None => costs
                    .get(opener.column().slot())
                    .copied()
                    .unwrap_or(0)
                    .max(0),
            };

            Some(covered as f64 / (cost as f64 + 1.0))
        }

        // Opening columns opened, the best by its score first, each with its gated columns raised to
        // what the row each helps most lacks, until every row is met or no column helps; false when
        // the reading ran out.
        fn cover(
            activities: &mut activity::Activities<'_>,
            openers: &opening::Openers,
            costs: &[i64],
            limit: u64,
        ) -> bool {
            let listed = openers.openers();
            let mut heap: BinaryHeap<ranked::Ranked> = listed
                .iter()
                .enumerate()
                .filter_map(|(index, opener)| {
                    Shortfall::score(activities, opener, costs)
                        .map(|score| ranked::Ranked::new(score, index))
                })
                .collect();
            while activities.unmet() > 0 {
                if activities.touched() >= limit {
                    return false;
                }
                let Some(top) = heap.pop() else {
                    break;
                };
                let Some(opener) = listed.get(top.index()) else {
                    continue;
                };
                let Some(score) = Shortfall::score(activities, opener, costs) else {
                    continue;
                };
                if heap.peek().is_some_and(|next| next.score() > score) {
                    heap.push(ranked::Ranked::new(score, top.index()));
                    continue;
                }
                if !Shortfall::raise(activities, opener, limit) {
                    return false;
                }
            }

            true
        }

        // The opening column opened and each of its gated columns raised by what the row it helps
        // most lacks, at most its capacity, an open or a raise that empties a box left as it was;
        // false when the reading ran out.
        fn raise(
            activities: &mut activity::Activities<'_>,
            opener: &opening::Opener,
            limit: u64,
        ) -> bool {
            let Some((lower, upper)) = activities.range(opener.column()) else {
                return true;
            };
            if lower < upper {
                let mark = activities.mark();
                match activities.fix(opener.column(), upper, limit) {
                    activity::Verdict::Holds => {}
                    activity::Verdict::Empty => {
                        activities.undo(mark);
                        return true;
                    }
                    activity::Verdict::Spent => return false,
                }
            }
            for (column, capacity) in opener.gated() {
                let rise = activities.help(*column).min(*capacity);
                let Some((lower, _)) = activities.range(*column) else {
                    continue;
                };
                if rise <= 0 {
                    continue;
                }
                let mark = activities.mark();
                match activities.bound(
                    *column,
                    bound::Side::Lower,
                    lower.saturating_add(rise),
                    limit,
                ) {
                    activity::Verdict::Holds => {}
                    activity::Verdict::Empty => activities.undo(mark),
                    activity::Verdict::Spent => return false,
                }
            }

            true
        }
    }

    pub(crate) mod ranked {
        // An opening column by its index among the openers, its score when last read and a key that only
        // breaks ties between equal scores (zero unless the caller steers); the higher score first, then
        // the higher key, then the lower index.
        #[derive(Clone, Copy, Debug)]
        pub(crate) struct Ranked {
            score: f64,
            tie: f64,
            index: usize,
        }

        impl Ranked {
            pub(crate) fn new(score: f64, index: usize) -> Ranked {
                Ranked::tied(score, 0.0, index)
            }

            pub(crate) fn tied(score: f64, tie: f64, index: usize) -> Ranked {
                Ranked { score, tie, index }
            }

            pub(crate) fn score(&self) -> f64 {
                self.score
            }

            pub(crate) fn index(&self) -> usize {
                self.index
            }
        }

        impl PartialEq for Ranked {
            fn eq(&self, other: &Ranked) -> bool {
                self.cmp(other) == std::cmp::Ordering::Equal
            }
        }

        impl Eq for Ranked {}

        impl PartialOrd for Ranked {
            fn partial_cmp(&self, other: &Ranked) -> Option<std::cmp::Ordering> {
                Some(self.cmp(other))
            }
        }

        impl Ord for Ranked {
            fn cmp(&self, other: &Ranked) -> std::cmp::Ordering {
                self.score
                    .total_cmp(&other.score)
                    .then(self.tie.total_cmp(&other.tie))
                    .then(other.index.cmp(&self.index))
            }
        }
    }
}

pub(crate) mod fill {
    //! Fix-and-propagate.
    //!
    //! # References
    //!
    //! - T. Berthold (2006). Primal Heuristics for Mixed Integer Programs. Diploma thesis, Technische Universität Berlin (carried out at Zuse Institute Berlin).
    //! - Gerald Gamrath, Timo Berthold, Stefan Heinz, Michael Winkler (2019). Structure-driven fix-and-propagate heuristics for mixed integer programming. Mathematical Programming Computation 11(4):675-702.

    use milp_core::lp::propagation::activity;
    use milp_core::model::column;
    use milp_core::space::point;

    use crate::heur::candidate;
    use crate::heur::construction::descent::reading;
    use crate::heur::construction::{descent, ordered};
    use crate::heur::steered;

    // The end of every steered construction: each integer column still free fixed at the end of its
    // box its cost prefers, costliest first, so propagation leaves the cheapest to supply what a row
    // still needs, or in the ground's order by row pressure, a fix that empties a box turned to its
    // complement with as many backtracks as the ground allows, then the continuous columns while
    // propagation holds. The point is whole when every column ended
    // fixed, else only its integer values are claimed.
    #[derive(Clone, Copy, Debug)]
    pub(crate) struct Fill<'c> {
        costs: &'c [i64],
        limit: u64,
    }

    impl<'c> Fill<'c> {
        pub(crate) fn new(costs: &'c [i64], limit: u64) -> Fill<'c> {
            Fill { costs, limit }
        }

        pub(crate) fn finish(
            &self,
            ground: &steered::Ground<'_>,
            activities: &mut activity::Activities<'_>,
        ) -> Option<candidate::Candidate> {
            let problem = ground.problem();
            let (mut integers, continuous): (Vec<column::Id>, Vec<column::Id>) = problem
                .columns()
                .iter()
                .map(|(id, _)| id)
                .partition(|id| ground.integer(*id));
            let cost = |id: &column::Id| {
                self.costs
                    .get(id.slot())
                    .map_or(0, |cost| cost.unsigned_abs())
            };
            match ground.order() {
                steered::Order::Cost => {
                    integers
                        .sort_by(|left, right| cost(right).cmp(&cost(left)).then(left.cmp(right)));
                }
                steered::Order::Tied => {
                    let pressure =
                        pressure::Pressure::of(problem, activities, steered::Weight::Even);
                    let pressure = |id: &column::Id| pressure.of_column(*id);
                    integers.sort_by(|left, right| {
                        cost(right)
                            .cmp(&cost(left))
                            .then(pressure(right).total_cmp(&pressure(left)))
                            .then(left.cmp(right))
                    });
                }
                steered::Order::Pressure(weight) => {
                    let pressure = pressure::Pressure::of(problem, activities, weight);
                    let pressure = |id: &column::Id| pressure.of_column(*id);
                    integers.sort_by(|left, right| {
                        pressure(right)
                            .total_cmp(&pressure(left))
                            .then(cost(right).cmp(&cost(left)))
                            .then(left.cmp(right))
                    });
                }
            }
            let descent =
                descent::Descent::new(self.costs, self.limit).backtracking(ground.backtracks());
            if !descent.fix(
                activities,
                &mut ordered::Ordered::new(&integers, self.costs),
                &mut reading::Reading::idle(),
            ) {
                return None;
            }
            let whole = descent.fill(activities, &continuous, &mut reading::Reading::idle());
            let values = problem
                .columns()
                .iter()
                .map(|(id, _)| {
                    activities
                        .range(id)
                        .and_then(|(lower, _)| i64::try_from(lower).ok())
                })
                .collect::<Option<Vec<i64>>>()?;
            let point = point::Point::new(values);

            Some(match whole {
                true => candidate::Candidate::Complete(point),
                false => candidate::Candidate::Integral(point),
            })
        }
    }

    pub(crate) mod pressure {
        use milp_core::lp::propagation::activity;
        use milp_core::model::{column, problem};

        use crate::heur::steered;

        // Each column's row pressure: over its rows, the size of its term over one more than the room
        // the row leaves on the side the term pushes, a term with no room read on that side adding
        // nothing; under `Tight` the room is first divided by the row's weight, one less the share of its
        // spread the room leaves, and a row of no weight adds nothing. The pressures are floating point
        // and only order. Reading every row's terms is charged to the propagation.
        #[derive(Clone, Debug, PartialEq)]
        pub(crate) struct Pressure {
            pressures: Vec<f64>,
        }

        impl Pressure {
            pub(crate) fn of(
                problem: &problem::MipProblem,
                activities: &mut activity::Activities<'_>,
                weight: steered::Weight,
            ) -> Pressure {
                let pressures = problem.rows().iter().fold(
                    vec![0_f64; problem.columns().len()],
                    |mut pressures, (id, row)| {
                        let (up, down) = activities.slack(id);
                        let spread = activities
                            .spread(id)
                            .map(|(least, most)| most.saturating_sub(least).max(1) as f64);
                        let room = |room: Option<i128>| match (weight, room, spread) {
                            (steered::Weight::Even, Some(room), _) => Some(room.max(0) as f64),
                            (steered::Weight::Tight, Some(room), Some(spread)) => {
                                let room = room.max(0) as f64;
                                let tight = 1.0 - (room / spread).min(1.0);
                                (tight > 0.0).then(|| ((room + 1.0) / tight).floor())
                            }
                            (steered::Weight::Even | steered::Weight::Tight, _, _) => None,
                        };
                        // Each side's room read once for the row, not once per term.
                        let (up, down) = (room(up), room(down));
                        for (column, a) in row.terms() {
                            let room = match *a > 0 {
                                true => up,
                                false => down,
                            };
                            if let (Some(room), Some(pressure)) =
                                (room, pressures.get_mut(column.slot()))
                            {
                                *pressure += a.unsigned_abs() as f64 / (room + 1.0);
                            }
                        }
                        pressures
                    },
                );
                let entries: usize = problem
                    .rows()
                    .iter()
                    .map(|(_, row)| row.terms().len())
                    .sum();
                activities.charge(u64::try_from(entries).unwrap_or(u64::MAX));

                Pressure { pressures }
            }

            pub(crate) fn of_column(&self, column: column::Id) -> f64 {
                self.pressures.get(column.slot()).copied().unwrap_or(0.0)
            }
        }
    }
}

use milp_core::lp::propagation::activity;
use milp_core::lp::structure::opening;
use milp_core::model::{column, level, problem, row};
use milp_core::space::{change, point};

use crate::heur::candidate;
use crate::heur::construction::descent;

/// Starting context for steered primal constructions: problem, level, row/column limits, forced
/// bound changes, integer fill order, and backtrack cap.
#[derive(Clone, Debug)]
pub struct Ground<'a> {
    problem: &'a problem::MipProblem,
    level: level::Id,
    rows: Vec<(row::Id, i128)>,
    columns: Vec<(column::Id, i128)>,
    forced: Vec<change::Change>,
    order: Order,
    backtracks: u64,
}

/// Column ordering used by a steered construction's fill phase when fixing remaining integer
/// columns.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Order {
    /// Order by level cost magnitude (costliest first).
    #[default]
    Cost,
    /// Order by level cost with row pressure breaking ties.
    Tied,
    /// Order by row pressure first (weighed by [`Weight`]), breaking ties by cost.
    Pressure(Weight),
}

/// Row weighting mode used when computing column row pressure for [`Order::Pressure`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Weight {
    /// Weight every row equally.
    #[default]
    Even,
    /// Weight rows by tightness relative to their activity spread.
    Tight,
}

/// Steered construction that opens high-valued opening columns, closes remaining ones, and fills
/// free integer columns by exact propagation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Open;

/// Steered construction that closes opening columns from smallest steering value upward (opening
/// any whose closure empties a box) and fills remaining columns by exact propagation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Close;

/// Steered construction that rounds integer columns toward the steering point's nearest feasible
/// integer values (highest relative value first) and fills remaining columns by exact propagation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Value;

impl<'a> Ground<'a> {
    /// Creates a steered construction ground over `problem` at `level` with upper `(rows, columns)`
    /// limits and `forced` bound changes.
    pub fn new(
        problem: &'a problem::MipProblem,
        level: level::Id,
        (rows, columns): (Vec<(row::Id, i128)>, Vec<(column::Id, i128)>),
        forced: Vec<change::Change>,
    ) -> Ground<'a> {
        Ground {
            problem,
            level,
            rows,
            columns,
            forced,
            order: Order::Cost,
            backtracks: descent::Descent::BACKTRACKS,
        }
    }

    /// Configures the fill phase's integer column `order` and `backtracks` cap.
    pub fn ordered(self, order: Order, backtracks: u64) -> Ground<'a> {
        Ground {
            order,
            backtracks,
            ..self
        }
    }

    /// Returns the underlying MIP problem.
    pub fn problem(&self) -> &'a problem::MipProblem {
        self.problem
    }

    pub(crate) fn order(&self) -> Order {
        self.order
    }

    pub(crate) fn backtracks(&self) -> u64 {
        self.backtracks
    }

    // The propagation at the boxes, limits and fixings, read until it settles, and whether the
    // rows can still be met there with reading left.
    pub(crate) fn activities(&self, limit: u64) -> (activity::Activities<'a>, bool) {
        let mut activities = activity::Activities::new(self.problem, &self.rows, &self.columns);
        if activities.propagate(limit) != activity::Verdict::Holds {
            return (activities, false);
        }
        for forced in &self.forced {
            let verdict = activities.bound(
                forced.column(),
                forced.side(),
                i128::from(forced.value()),
                limit,
            );
            if verdict != activity::Verdict::Holds {
                return (activities, false);
            }
        }

        (activities, true)
    }

    // The level's objective as a cost per column, zero for a column it leaves out.
    pub(crate) fn costs(&self) -> Vec<i64> {
        let terms = self
            .problem
            .objectives()
            .level(self.level)
            .and_then(|listed| self.problem.objectives().objective(listed.objective()))
            .map_or(&[][..], |objective| objective.terms());

        terms.iter().fold(
            vec![0_i64; self.problem.columns().len()],
            |mut costs, (column, cost)| {
                if let Some(entry) = costs.get_mut(column.slot()) {
                    *entry = *cost;
                }
                costs
            },
        )
    }

    pub(crate) fn integer(&self, column: column::Id) -> bool {
        self.problem
            .columns()
            .get(column)
            .map(|listed| listed.integrality())
            == Some(column::Integrality::Integer)
    }

    // Whether the steering point is one this problem's columns can be read from.
    pub(crate) fn reads(&self, point: Option<&point::Relaxed>) -> bool {
        point.is_some_and(|point| point.width() == self.problem.columns().len())
    }

    // The steering point's value at the column, when the point is the problem's width and the
    // value finite.
    pub(crate) fn steered(
        &self,
        point: Option<&point::Relaxed>,
        column: column::Id,
    ) -> Option<f64> {
        point
            .filter(|_| self.reads(point))
            .and_then(|point| point.value(column))
            .filter(|value| value.is_finite())
    }
}

impl Open {
    const THRESHOLD: f64 = 0.05;

    /// Runs the open-then-close steered construction within `limit` entry reads, returning the
    /// candidate (if any) and entries read.
    pub fn run(
        &self,
        ground: &Ground<'_>,
        openers: &opening::Openers,
        point: Option<&point::Relaxed>,
        limit: u64,
    ) -> (Option<candidate::Candidate>, u64) {
        let (mut activities, holds) = ground.activities(limit);
        if !holds || !ground.reads(point) {
            return (None, activities.touched());
        }
        let costs = ground.costs();
        let mut ranked: Vec<(f64, column::Id)> = openers
            .openers()
            .iter()
            .map(|opener| {
                let column = opener.column();
                (ground.steered(point, column).unwrap_or(0.0), column)
            })
            .collect();
        ranked.sort_by(|left, right| right.0.total_cmp(&left.0).then(left.1.cmp(&right.1)));
        let (opened, closed): (Vec<_>, Vec<_>) = ranked
            .into_iter()
            .partition(|(value, _)| *value > Open::THRESHOLD);
        let closing: Vec<column::Id> = closed.iter().rev().map(|(_, column)| *column).collect();
        let built = match Open::open(&mut activities, &opened, limit)
            && Open::close(&mut activities, &closing, limit)
        {
            true => fill::Fill::new(&costs, limit).finish(ground, &mut activities),
            false => None,
        };

        (built, activities.touched())
    }

    // Each column opened at the top of its box in turn, one that empties a box left as it was;
    // false when the reading ran out.
    fn open(
        activities: &mut activity::Activities<'_>,
        opened: &[(f64, column::Id)],
        limit: u64,
    ) -> bool {
        for (_, column) in opened {
            let Some((lower, upper)) = activities.range(*column) else {
                continue;
            };
            if lower == upper {
                continue;
            }
            let mark = activities.mark();
            match activities.fix(*column, upper, limit) {
                activity::Verdict::Holds => {}
                activity::Verdict::Empty => activities.undo(mark),
                activity::Verdict::Spent => return false,
            }
        }

        true
    }

    // Each column closed at the bottom of its box in turn, one that empties a box opened instead
    // and left as it was when that empties one too; false when the reading ran out.
    pub(crate) fn close(
        activities: &mut activity::Activities<'_>,
        closing: &[column::Id],
        limit: u64,
    ) -> bool {
        for column in closing {
            let Some((lower, upper)) = activities.range(*column) else {
                continue;
            };
            if lower == upper {
                continue;
            }
            for end in [lower, upper] {
                let mark = activities.mark();
                match activities.fix(*column, end, limit) {
                    activity::Verdict::Holds => break,
                    activity::Verdict::Empty => activities.undo(mark),
                    activity::Verdict::Spent => return false,
                }
            }
        }

        true
    }
}

impl Close {
    /// Runs the close-first steered construction within `limit` entry reads, returning the
    /// candidate (if any) and entries read.
    pub fn run(
        &self,
        ground: &Ground<'_>,
        openers: &opening::Openers,
        point: Option<&point::Relaxed>,
        limit: u64,
    ) -> (Option<candidate::Candidate>, u64) {
        let (mut activities, holds) = ground.activities(limit);
        if !holds {
            return (None, activities.touched());
        }
        let costs = ground.costs();
        // Without a point a cheaper column ranks higher, so it is closed later.
        let key = |column: column::Id| {
            ground
                .steered(point, column)
                .unwrap_or_else(|| -(costs.get(column.slot()).copied().unwrap_or(0) as f64))
        };
        let mut ranked: Vec<(f64, column::Id)> = openers
            .openers()
            .iter()
            .map(|opener| (key(opener.column()), opener.column()))
            .collect();
        ranked.sort_by(|left, right| left.0.total_cmp(&right.0).then(left.1.cmp(&right.1)));
        let closing: Vec<column::Id> = ranked.iter().map(|(_, column)| *column).collect();
        let built = match Open::close(&mut activities, &closing, limit) {
            true => fill::Fill::new(&costs, limit).finish(ground, &mut activities),
            false => None,
        };

        (built, activities.touched())
    }
}

impl Value {
    /// Runs the value-rounding steered construction within `limit` entry reads, returning the
    /// candidate (if any) and entries read.
    pub fn run(
        &self,
        ground: &Ground<'_>,
        point: Option<&point::Relaxed>,
        limit: u64,
    ) -> (Option<candidate::Candidate>, u64) {
        let (mut activities, holds) = ground.activities(limit);
        if !holds {
            return (None, activities.touched());
        }
        let costs = ground.costs();
        let mut ranked: Vec<(f64, column::Id, f64)> = ground
            .problem()
            .columns()
            .iter()
            .filter(|(id, _)| ground.integer(*id))
            .filter_map(|(id, _)| {
                let value = ground.steered(point, id)?;
                let (lower, upper) = activities.range(id)?;
                let width = upper.saturating_sub(lower);
                (width > 0).then(|| ((value - lower as f64) / width as f64, id, value))
            })
            .collect();
        ranked.sort_by(|left, right| right.0.total_cmp(&left.0).then(left.1.cmp(&right.1)));
        for (_, column, value) in &ranked {
            let Some((lower, upper)) = activities.range(*column) else {
                continue;
            };
            if lower == upper {
                continue;
            }
            let nearest = value.round().clamp(lower as f64, upper as f64) as i128;
            let mark = activities.mark();
            match activities.fix(*column, nearest.clamp(lower, upper), limit) {
                activity::Verdict::Holds => {}
                activity::Verdict::Empty => activities.undo(mark),
                activity::Verdict::Spent => return (None, activities.touched()),
            }
        }
        let built = fill::Fill::new(&costs, limit).finish(ground, &mut activities);

        (built, activities.touched())
    }
}
