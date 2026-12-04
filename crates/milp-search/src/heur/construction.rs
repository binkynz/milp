//! Propagating primal construction heuristic over exact problem rows and bounds.
//!
//! # References
//!
//! - T. Berthold (2006). Primal Heuristics for Mixed Integer Programs. Diploma thesis, Technische Universität Berlin (carried out at Zuse Institute Berlin).
//! - Gerald Gamrath, Timo Berthold, Stefan Heinz, Michael Winkler (2019). Structure-driven fix-and-propagate heuristics for mixed integer programming. Mathematical Programming Computation 11(4):675-702.
//! - Timo Berthold, Gregor Hendel (2015). Shift-and-propagate. Journal of Heuristics 21(1):73-106.

pub(crate) mod descent {
    //! Fix-and-propagate.
    //!
    //! # References
    //!
    //! - T. Berthold (2006). Primal Heuristics for Mixed Integer Programs. Diploma thesis, Technische Universität Berlin (carried out at Zuse Institute Berlin).
    //! - Gerald Gamrath, Timo Berthold, Stefan Heinz, Michael Winkler (2019). Structure-driven fix-and-propagate heuristics for mixed integer programming. Mathematical Programming Computation 11(4):675-702.

    use milp_core::lp::propagation::activity;
    use milp_core::model::column;
    use milp_simplex::bound;

    use crate::heur::construction::{self, ordered};

    // The construction's second phase, once raising left some row unmet: every column a chooser names
    // fixed at the value it names, each fix propagated, or only placed; a fix that empties a box is
    // taken back and its complement tried, and when both fail, or the chooser finds no value worth
    // trying, the latest choice whose complement is untried is taken back, at most `BACKTRACKS` times
    // unless the caller allows more or fewer. All of it within the reading limit, the reading stepped
    // after each choice and each propagation read in its strides.
    #[derive(Clone, Copy, Debug)]
    pub(crate) struct Descent<'c> {
        costs: &'c [i64],
        limit: u64,
        backtracks: u64,
        narrowing: construction::Narrowing,
    }

    impl<'c> Descent<'c> {
        pub(crate) const BACKTRACKS: u64 = 64;

        pub(crate) fn new(costs: &'c [i64], limit: u64) -> Descent<'c> {
            Descent {
                costs,
                limit,
                backtracks: Descent::BACKTRACKS,
                narrowing: construction::Narrowing::Propagated,
            }
        }

        // The same descent taking back at most `most` choices.
        pub(crate) fn backtracking(self, most: u64) -> Descent<'c> {
            Descent {
                backtracks: most,
                ..self
            }
        }

        // The same descent with its fixes reaching the boxes as `narrowing` says.
        pub(crate) fn narrowed(self, narrowing: construction::Narrowing) -> Descent<'c> {
            Descent { narrowing, ..self }
        }

        // Every column the chooser names fixed; false when it ran out of choices, backtracks or
        // reading, or the job stopped. On false the boxes stand as the last fixes left them.
        pub(crate) fn fix(
            &self,
            activities: &mut activity::Activities<'_>,
            chooser: &mut dyn chooser::Chooser,
            reading: &mut reading::Reading,
        ) -> bool {
            let mut stack: Vec<decision::Decision> = Vec::new();
            let mut backtracks: u64 = 0;
            let mut position = 0;

            loop {
                if !reading.step(activities) {
                    return false;
                }
                if self.narrowing == construction::Narrowing::Placed
                    && activities.touched() >= self.limit
                {
                    return false;
                }
                let (at, column, value, side) = match chooser.next(activities, position) {
                    next::Next::Done => return true,
                    next::Next::Fix {
                        position,
                        column,
                        value,
                        side,
                    } => (position, column, value, side),
                    next::Next::Dead => {
                        backtracks = backtracks.saturating_add(1);
                        if backtracks > self.backtracks {
                            return false;
                        }
                        let open = Descent::retreat(activities, &mut stack);
                        match self.recover(activities, &mut stack, &mut backtracks, open, reading) {
                            Some(at) => position = at,
                            None => return false,
                        }
                        continue;
                    }
                };
                position = at;
                let mark = activities.mark();
                let tried = self.place(activities, column, (value, value), reading);
                if tried == activity::Verdict::Spent {
                    return false;
                }
                let chosen = decision::Decision {
                    position,
                    column,
                    value,
                    side,
                    mark,
                    branch: branch::Branch::Value,
                };
                if tried == activity::Verdict::Holds {
                    stack.push(chosen);
                    continue;
                }
                activities.undo(mark);
                match self.recover(
                    activities,
                    &mut stack,
                    &mut backtracks,
                    Some(chosen),
                    reading,
                ) {
                    Some(at) => position = at,
                    None => return false,
                }
            }
        }

        // From a choice whose value failed: its complement, and when that fails too the latest
        // choice whose complement is untried, counted as a backtrack; the position to go on from, or
        // none when it ran out of choices, backtracks or reading.
        fn recover(
            &self,
            activities: &mut activity::Activities<'_>,
            stack: &mut Vec<decision::Decision>,
            backtracks: &mut u64,
            open: Option<decision::Decision>,
            reading: &mut reading::Reading,
        ) -> Option<usize> {
            let mut open = open;
            loop {
                let choice = open.take()?;
                match self.complement(activities, &choice, reading) {
                    activity::Verdict::Holds => {
                        stack.push(decision::Decision {
                            branch: branch::Branch::Complement,
                            ..choice
                        });
                        return Some(choice.position);
                    }
                    activity::Verdict::Spent => return None,
                    activity::Verdict::Empty => {
                        activities.undo(choice.mark);
                        *backtracks = backtracks.saturating_add(1);
                        if *backtracks > self.backtracks {
                            return None;
                        }
                        open = Descent::retreat(activities, stack);
                    }
                }
            }
        }

        // The latest choice whose complement is still untried, every choice after it taken back.
        fn retreat(
            activities: &mut activity::Activities<'_>,
            stack: &mut Vec<decision::Decision>,
        ) -> Option<decision::Decision> {
            while let Some(earlier) = stack.pop() {
                activities.undo(earlier.mark);
                if earlier.branch == branch::Branch::Value {
                    return Some(earlier);
                }
            }

            None
        }

        // Each continuous column still open fixed at the end its cost prefers, or the other, while
        // propagation holds, each fix's propagation read in its strides; true when every column ended
        // fixed, false too once the job stopped.
        pub(crate) fn fill(
            &self,
            activities: &mut activity::Activities<'_>,
            continuous: &[column::Id],
            reading: &mut reading::Reading,
        ) -> bool {
            for column in continuous {
                let Some(range) = activities.range(*column) else {
                    return false;
                };
                if range.0 == range.1 {
                    continue;
                }
                let (value, _) = ordered::Ordered::preferred(self.costs, *column, range);
                let other = match value == range.0 {
                    true => range.1,
                    false => range.0,
                };
                let held = [value, other].into_iter().any(|end| {
                    let mark = activities.mark();
                    let verdict = reading.run(activities, self.limit, |activities, limit| {
                        activities.fix(*column, end, limit)
                    });
                    if verdict != activity::Verdict::Holds {
                        activities.undo(mark);
                    }
                    verdict == activity::Verdict::Holds
                });
                if !held {
                    return false;
                }
            }

            true
        }

        // The column's box narrowed to the one given, propagated or only placed.
        fn place(
            &self,
            activities: &mut activity::Activities<'_>,
            column: column::Id,
            next: (i128, i128),
            reading: &mut reading::Reading,
        ) -> activity::Verdict {
            let side = match activities.range(column) {
                Some((lower, _)) if next.0 > lower => bound::Side::Lower,
                Some(_) | None => bound::Side::Upper,
            };
            match self.narrowing {
                construction::Narrowing::Propagated if next.0 == next.1 => {
                    reading.run(activities, self.limit, |activities, limit| {
                        activities.fix(column, next.0, limit)
                    })
                }
                construction::Narrowing::Propagated => {
                    let value = match side {
                        bound::Side::Lower => next.0,
                        bound::Side::Upper => next.1,
                    };
                    reading.run(activities, self.limit, |activities, limit| {
                        activities.bound(column, side, value, limit)
                    })
                }
                construction::Narrowing::Placed => activities.place(column, next),
            }
        }

        // The column's box with the value tried first cut off.
        fn complement(
            &self,
            activities: &mut activity::Activities<'_>,
            choice: &decision::Decision,
            reading: &mut reading::Reading,
        ) -> activity::Verdict {
            let Some((lower, upper)) = activities.range(choice.column) else {
                return activity::Verdict::Empty;
            };
            match choice.side {
                bound::Side::Lower => self.place(
                    activities,
                    choice.column,
                    (choice.value.saturating_add(1), upper),
                    reading,
                ),
                bound::Side::Upper => self.place(
                    activities,
                    choice.column,
                    (lower, choice.value.saturating_sub(1)),
                    reading,
                ),
            }
        }
    }

    pub(crate) mod branch {
        // The value first tried, or what is left once it failed: the column's box with it cut off.
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        pub(crate) enum Branch {
            Value,
            Complement,
        }
    }

    pub(crate) mod chooser {
        use milp_core::lp::propagation::activity;

        use crate::heur::construction::descent::next;

        // What a descent fixes next, read from the boxes as they stand: from `position` in the chooser's
        // own order on, the column, the value tried first and the side its complement cuts; done when
        // every column it orders is fixed; dead when it finds no value worth trying.
        pub(crate) trait Chooser {
            fn next(
                &mut self,
                activities: &mut activity::Activities<'_>,
                position: usize,
            ) -> next::Next;
        }
    }

    pub(crate) mod decision {
        use milp_core::lp::propagation::activity;
        use milp_core::model::column;
        use milp_simplex::bound;

        use crate::heur::construction::descent::branch;

        // One value the construction chose: where in its order it stood, the column, the value tried
        // first, the mark before it, and whether the value or its complement is in force.
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        pub(crate) struct Decision {
            pub(crate) position: usize,
            pub(crate) column: column::Id,
            pub(crate) value: i128,
            pub(crate) side: bound::Side,
            pub(crate) mark: activity::Mark,
            pub(crate) branch: branch::Branch,
        }
    }

    pub(crate) mod next {
        use milp_core::model::column;
        use milp_simplex::bound;

        // What a chooser hands the descent: a column to fix at its place in the chooser's order with the
        // value tried first and the side its complement cuts, nothing left to fix, or a dead end.
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        pub(crate) enum Next {
            Fix {
                position: usize,
                column: column::Id,
                value: i128,
                side: bound::Side,
            },
            Done,
            Dead,
        }
    }

    pub(crate) mod reading {
        use milp_core::control::{job, tally};
        use milp_core::lp::propagation::activity;
        use milp_core::model::{column, problem, row};

        // The entries a pass of fixing and propagation reads, metered through a pace as they grow and
        // checked after each step: each propagation is read in strides of the entries a grain of the
        // limit's units holds at the passes' price, so a reading limit is never passed between two
        // checks by more than a stride. A stride stops where the whole reading would have stopped, as the
        // rows a propagation leaves due are read on in the same order by the next. Once the job stops,
        // every later reading reads as spent, so the pass ends at its next step as when its reading runs
        // out. An idle pace meters nothing and has every propagation read whole in one stride, so the
        // pass reads, finds and counts the same as with no pace at all.
        #[derive(Debug)]
        pub(crate) struct Reading {
            pace: job::Pace,
            read: u64,
            stopped: bool,
        }

        impl Reading {
            pub(crate) fn new(pace: job::Pace) -> Reading {
                Reading {
                    pace,
                    read: 0,
                    stopped: false,
                }
            }

            // A reading that meters nothing and never stops.
            pub(crate) fn idle() -> Reading {
                Reading::new(job::Pace::idle())
            }

            // Fresh activities over the problem with the caller's upper limits, built row by row with
            // each row's entries stepped through the pace and counted as read, so the next step meters
            // none of them again; none once the job stops during the build, its entries stepped so far
            // read. A pace that meters nothing builds them whole, as `Activities::new` does.
            pub(crate) fn built<'p>(
                &mut self,
                problem: &'p problem::MipProblem,
                caps: (&[(row::Id, i128)], &[(column::Id, i128)]),
            ) -> Option<activity::Activities<'p>> {
                if self.stopped {
                    return None;
                }
                // A pace that meters nothing takes the whole build's own path, which pays for no step.
                if !self.pace.active() {
                    let built = activity::Activities::new(problem, caps.0, caps.1);
                    self.read = self.read.max(built.touched());
                    return Some(built);
                }
                let (pace, read) = (&mut self.pace, &mut self.read);
                let built =
                    activity::Activities::stepped(problem, caps.0, caps.1, &mut |entries| {
                        *read = read.saturating_add(entries);
                        pace.step(tally::Tally::polished(entries), entries) == job::Verdict::Go
                    });
                self.stopped = built.is_none();

                built
            }

            // The entries the reading has metered.
            pub(crate) fn read(&self) -> u64 {
                self.read
            }

            // Whether the job stopped during the reading.
            pub(crate) fn stopped(&self) -> bool {
                self.stopped
            }

            // After a step of the pass: the entries read since the last step metered, and false once the
            // job has stopped.
            pub(crate) fn step(&mut self, activities: &activity::Activities<'_>) -> bool {
                if self.stopped {
                    return false;
                }
                let touched = activities.touched();
                let grown = touched.saturating_sub(self.read);
                self.read = self.read.max(touched);
                if self.pace.step(tally::Tally::polished(grown), grown) != job::Verdict::Go {
                    self.stopped = true;
                }

                !self.stopped
            }

            // `first`, a narrowing and its propagation read to the limit given it, run to `limit` in
            // strides, a step after each; spent once the job stops.
            pub(crate) fn run(
                &mut self,
                activities: &mut activity::Activities<'_>,
                limit: u64,
                first: impl FnOnce(&mut activity::Activities<'_>, u64) -> activity::Verdict,
            ) -> activity::Verdict {
                if self.stopped {
                    return activity::Verdict::Spent;
                }
                let mut read = first(activities, self.stride(activities, limit));
                loop {
                    let going = self.step(activities);
                    if read != activity::Verdict::Spent || activities.touched() >= limit {
                        return read;
                    }
                    if !going {
                        return activity::Verdict::Spent;
                    }
                    read = activities.propagate(self.stride(activities, limit));
                }
            }

            // The reading limit of the next stride: a grain's entries on from what was read, at most
            // `limit`.
            fn stride(&self, activities: &activity::Activities<'_>, limit: u64) -> u64 {
                let per = self
                    .pace
                    .per_grain(tally::Tally::polished(job::Pace::BATCH), job::Pace::BATCH);

                activities.touched().saturating_add(per).min(limit)
            }
        }
    }
}

use milp_core::control::{tally, work};
use milp_core::lp::propagation::activity;
use milp_core::model::{column, level, problem, row};
use milp_core::space::point;
use milp_simplex::bound;

use crate::heur::construction::descent::reading;
use crate::heur::{self, candidate};

/// Propagating primal construction finding a first feasible point without solving an LP.
///
/// Raises integer columns cheaply to repair lower-bound violations, then runs cost-ordered
/// fix-and-propagate with bounded backtracking and continuous-column completion under caller row
/// and column caps. Optionally breaks level-cost ties using a subsequent objective level via
/// [`Construction::then`].
#[derive(Clone, Debug)]
pub struct Construction<'a> {
    problem: &'a problem::MipProblem,
    level: level::Id,
    rows: Vec<(row::Id, i128)>,
    columns: Vec<(column::Id, i128)>,
    then: Option<level::Id>,
}

/// Propagation strategy applied after each column fixing during descent.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Narrowing {
    /// Propagate every affected row until a fixpoint is reached.
    Propagated,
    /// Place the column value and update incident row sums without propagating further bounds.
    Placed,
}

impl<'a> Construction<'a> {
    const PASSES: usize = 3;

    /// Creates a construction over `problem` for `level` subject to upper `rows` and `columns`
    /// limits.
    pub fn new(
        problem: &'a problem::MipProblem,
        level: level::Id,
        rows: Vec<(row::Id, i128)>,
        columns: Vec<(column::Id, i128)>,
    ) -> Construction<'a> {
        Construction {
            problem,
            level,
            rows,
            columns,
            then: None,
        }
    }

    /// Configures a secondary objective level `then` used to break ties in the primary level's
    /// column raise order.
    pub fn then(self, then: level::Id) -> Construction<'a> {
        Construction {
            then: Some(then),
            ..self
        }
    }

    /// Runs the full construction within `cap` work units priced by `weights`, charging work to
    /// `meter`.
    pub fn run(
        &self,
        weights: work::Weights,
        cap: work::Units,
        meter: &mut work::Meter,
    ) -> heur::Step<Vec<candidate::Candidate>> {
        self.run_reading(weights, cap, meter, &mut reading::Reading::idle())
    }

    // The same construction with its reading metered and checked through `reading` as it goes:
    // its activities' build row by row, each propagation in strides, each row read for the order,
    // each raise, fix and fill; once the job stops it ends with no point, every entry it read
    // charged.
    pub(crate) fn run_reading(
        &self,
        weights: work::Weights,
        cap: work::Units,
        meter: &mut work::Meter,
        reading: &mut reading::Reading,
    ) -> heur::Step<Vec<candidate::Candidate>> {
        let limit = cap
            .get()
            .saturating_mul(64)
            .checked_div(u64::from(weights.polish_per_64))
            .unwrap_or(u64::MAX);
        let Some(mut activities) = reading.built(self.problem, (&self.rows, &self.columns)) else {
            let read = reading.read();
            meter.charge(weights.polish(read), tally::Tally::polished(read));
            return heur::Step::Failed(heur::Failure::Unmet);
        };
        let built = self.build(&mut activities, limit, reading);
        let touched = activities.touched();
        meter.charge(weights.polish(touched), tally::Tally::polished(touched));

        match built {
            Some(candidate) => heur::Step::Done(vec![candidate]),
            None => heur::Step::Failed(heur::Failure::Unmet),
        }
    }

    fn build(
        &self,
        activities: &mut activity::Activities<'_>,
        limit: u64,
        reading: &mut reading::Reading,
    ) -> Option<candidate::Candidate> {
        if reading.run(activities, limit, |activities, limit| {
            activities.propagate(limit)
        }) != activity::Verdict::Holds
        {
            return None;
        }
        let costs = self.costs(self.level);
        let (integers, continuous): (Vec<column::Id>, Vec<column::Id>) = self
            .problem
            .columns()
            .iter()
            .map(|(id, _)| id)
            .partition(|id| {
                self.problem
                    .columns()
                    .get(*id)
                    .map(|listed| listed.integrality())
                    == Some(column::Integrality::Integer)
            });
        let order = self.ordered(activities, integers, &costs, reading);
        if reading.stopped() || !Construction::raise(activities, &order, limit, reading) {
            return None;
        }
        let whole = match activities.unmet() {
            0 => true,
            _ => {
                let descent = descent::Descent::new(&costs, limit);
                let reversed: Vec<column::Id> = order.iter().rev().copied().collect();
                if !descent.fix(
                    activities,
                    &mut ordered::Ordered::new(&reversed, &costs),
                    reading,
                ) {
                    return None;
                }
                let filled = descent.fill(activities, &continuous, reading);
                if reading.stopped() {
                    return None;
                }
                filled
            }
        };
        let values = self
            .problem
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

    // The cheapest columns that help a row the point at the lower bounds leaves out of its range
    // raised just enough to meet the row each helps most, each raise propagated and one that
    // empties a box taken back, over a few passes, the reading stepped at each column; false when
    // the reading ran out or the job stopped.
    pub(crate) fn raise(
        activities: &mut activity::Activities<'_>,
        order: &[column::Id],
        limit: u64,
        reading: &mut reading::Reading,
    ) -> bool {
        for _ in 0..Construction::PASSES {
            let mut raised = false;
            for column in order {
                if activities.unmet() == 0 {
                    return true;
                }
                if !reading.step(activities) {
                    return false;
                }
                let Some((lower, upper)) = activities.range(*column) else {
                    continue;
                };
                if lower == upper {
                    continue;
                }
                let rise = activities.help(*column);
                if rise == 0 {
                    continue;
                }
                let mark = activities.mark();
                let value = lower.saturating_add(rise);
                match reading.run(activities, limit, |activities, limit| {
                    activities.bound(*column, bound::Side::Lower, value, limit)
                }) {
                    activity::Verdict::Holds => raised = true,
                    activity::Verdict::Empty => activities.undo(mark),
                    activity::Verdict::Spent => return false,
                }
            }
            if !raised {
                break;
            }
        }

        true
    }

    // The product of a cost's size and a count of rows: one product of two 64-bit factors, which
    // cannot leave 128 bits, as the order compares many.
    fn cross(cost: u64, rows: u64) -> u128 {
        u128::from(cost) * u128::from(rows)
    }

    // A level's objective as a cost per column, zero for a column it leaves out.
    pub(crate) fn costs(&self, level: level::Id) -> Vec<i64> {
        let terms = self
            .problem
            .objectives()
            .level(level)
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

    // The cheapest columns first by the size of their cost per row they lie in; of two alike, the
    // cheaper so by the later level's costs when one is given, then the one that takes the
    // smaller part of the room its rows leave a rise, then the one more rows need; ties in column
    // order. The parts taken are floating point and only order. Its reading of every row is
    // counted, row by row, each a step of the reading; once the job stops the rest are not read
    // and the order is of no use.
    pub(crate) fn ordered(
        &self,
        activities: &mut activity::Activities<'_>,
        columns: Vec<column::Id>,
        costs: &[i64],
        reading: &mut reading::Reading,
    ) -> Vec<column::Id> {
        let width = self.problem.columns().len();
        let (mut degrees, mut pressures) = (vec![0_u64; width], vec![0_f64; width]);
        for (id, row) in self.problem.rows().iter() {
            // Each side's room read as a float once for the row, not once per term.
            let (up, down) = activities.slack(id);
            let (up, down) = (
                up.map(|room| room.max(1) as f64),
                down.map(|room| room.max(1) as f64),
            );
            for (column, a) in row.terms() {
                if let Some(degree) = degrees.get_mut(column.slot()) {
                    *degree = degree.saturating_add(1);
                }
                let room = match *a > 0 {
                    true => up,
                    false => down,
                };
                if let (Some(room), Some(pressure)) = (room, pressures.get_mut(column.slot())) {
                    *pressure += a.unsigned_abs() as f64 / room;
                }
            }
            activities.charge(u64::try_from(row.terms().len()).unwrap_or(u64::MAX));
            if !reading.step(activities) {
                return Vec::new();
            }
        }
        // Each column's weight read once, so the sort compares only what was read. The order is
        // total, the column breaking every tie, so an unstable sort gives the one order. Without a
        // later level its costs read as nothing, which ties every column there.
        let then = self.then.map(|then| self.costs(then)).unwrap_or_default();
        let mut weighed: Vec<(u64, u64, u64, f64, column::Id)> = columns
            .iter()
            .map(|id| {
                (
                    costs.get(id.slot()).map_or(0, |cost| cost.unsigned_abs()),
                    then.get(id.slot()).map_or(0, |cost| cost.unsigned_abs()),
                    degrees.get(id.slot()).copied().unwrap_or(0).max(1),
                    pressures.get(id.slot()).copied().unwrap_or(0.0),
                    *id,
                )
            })
            .collect();
        weighed.sort_unstable_by(
            |(left_cost, left_then, left_rows, left_pressure, left),
             (right_cost, right_then, right_rows, right_pressure, right)| {
                Construction::cross(*left_cost, *right_rows)
                    .cmp(&Construction::cross(*right_cost, *left_rows))
                    .then(
                        Construction::cross(*left_then, *right_rows)
                            .cmp(&Construction::cross(*right_then, *left_rows)),
                    )
                    .then(left_pressure.total_cmp(right_pressure))
                    .then(right_rows.cmp(left_rows))
                    .then(left.cmp(right))
            },
        );

        weighed.into_iter().map(|(.., id)| id).collect()
    }
}

pub(crate) mod ordered {
    use milp_core::lp::propagation::activity;
    use milp_core::model::column;
    use milp_simplex::bound;

    use crate::heur::construction::descent::{chooser, next};

    // The construction's descent order: the first column from the position on whose box is wider
    // than one value, at the end its cost prefers, the lower for a cost of zero or more.
    #[derive(Clone, Copy, Debug)]
    pub(crate) struct Ordered<'o> {
        order: &'o [column::Id],
        costs: &'o [i64],
    }

    impl<'o> Ordered<'o> {
        pub(crate) fn new(order: &'o [column::Id], costs: &'o [i64]) -> Ordered<'o> {
            Ordered { order, costs }
        }

        // The end of the column's box its cost prefers, the lower for a cost of zero or more, with
        // the side its complement cuts.
        pub(crate) fn preferred(
            costs: &[i64],
            column: column::Id,
            (lower, upper): (i128, i128),
        ) -> (i128, bound::Side) {
            match costs.get(column.slot()).is_some_and(|cost| *cost < 0) {
                true => (upper, bound::Side::Upper),
                false => (lower, bound::Side::Lower),
            }
        }
    }

    impl chooser::Chooser for Ordered<'_> {
        fn next(
            &mut self,
            activities: &mut activity::Activities<'_>,
            position: usize,
        ) -> next::Next {
            let found = self
                .order
                .iter()
                .enumerate()
                .skip(position)
                .find_map(|(at, id)| {
                    let (lower, upper) = activities.range(*id)?;
                    (lower < upper).then_some((at, *id, (lower, upper)))
                });
            let Some((at, column, range)) = found else {
                return next::Next::Done;
            };
            let (value, side) = Ordered::preferred(self.costs, column, range);

            next::Next::Fix {
                position: at,
                column,
                value,
                side,
            }
        }
    }
}
