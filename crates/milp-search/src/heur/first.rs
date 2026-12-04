//! First-point primal heuristics: box points, 1-opt sweep, lock-guided fixing, construction, and
//! propagation dives.

pub mod boxes {
    //! Box-endpoint starting-point heuristics evaluated over exact row activities.
    //!
    //! # References
    //!
    //! - T. Berthold (2006). Primal Heuristics for Mixed Integer Programs. Diploma thesis, Technische Universität Berlin (carried out at Zuse Institute Berlin).

    use std::sync::Arc;

    use milp_core::control::{tally, work};
    use milp_core::space::point;

    use crate::heur::first::{self, rows};
    use crate::heur::{self, candidate};

    /// Resumable heuristic generating one box-endpoint candidate ([`first::Kind`]) and counting its
    /// violated rows one grain at a time.
    #[derive(Clone, Debug)]
    pub struct Boxes {
        spec: BoxesSpec,
        state: BoxesState,
    }

    #[derive(Clone, Debug)]
    struct BoxesSpec {
        rows: Arc<rows::Rows>,
        costs: Arc<Vec<i64>>,
        kind: first::Kind,
        id: heur::Id,
        grain: work::Units,
        weights: work::Weights,
    }

    #[derive(Clone, Debug, Default)]
    struct BoxesState {
        point: Option<Vec<i64>>,
        row: usize,
        broken: u64,
    }

    impl Boxes {
        /// Creates a box-point heuristic of strategy `kind` over `rows` and `costs` with identifier
        /// `id` and `(grain, weights)` pacing.
        pub fn new(
            rows: Arc<rows::Rows>,
            costs: Arc<Vec<i64>>,
            kind: first::Kind,
            id: heur::Id,
            (grain, weights): (work::Units, work::Weights),
        ) -> Boxes {
            Boxes {
                spec: BoxesSpec {
                    rows,
                    costs,
                    kind,
                    id,
                    grain,
                    weights,
                },
                state: BoxesState::default(),
            }
        }

        /// Computes the integer vector for `kind` over `rows` and `costs`, returning `None` if `kind`
        /// is undefined or duplicates an endpoint (such as [`first::Kind::Zero`] outside the box).
        pub fn point(rows: &rows::Rows, costs: &[i64], kind: first::Kind) -> Option<Vec<i64>> {
            let boxes = rows.boxes();
            let cost = |column: usize, (lower, upper): (i64, i64)| match costs.get(column) {
                Some(cost) if *cost < 0 => upper,
                Some(_) | None => lower,
            };
            match kind {
                first::Kind::Zero => {
                    let inside = boxes
                        .iter()
                        .all(|(lower, upper)| *lower <= 0 && 0 <= *upper);
                    let lower = boxes.iter().all(|(lower, _)| *lower >= 0);
                    let upper = boxes.iter().all(|(_, upper)| *upper <= 0);
                    (inside && !lower && !upper).then(|| vec![0; boxes.len()])
                }
                first::Kind::Lower => Some(boxes.iter().map(|(lower, _)| *lower).collect()),
                first::Kind::Upper => Some(boxes.iter().map(|(_, upper)| *upper).collect()),
                first::Kind::Cost => Some(
                    boxes
                        .iter()
                        .enumerate()
                        .map(|(column, sides)| cost(column, *sides))
                        .collect(),
                ),
                first::Kind::Lock => Some(
                    boxes
                        .iter()
                        .enumerate()
                        .map(|(column, (lower, upper))| match rows.locks(column) {
                            (false, true) => *lower,
                            (true, false) => *upper,
                            (true, true) | (false, false) => cost(column, (*lower, *upper)),
                        })
                        .collect(),
                ),
            }
        }

        fn charge(&self, meter: &mut work::Meter, entries: u64) {
            meter.charge(
                self.spec.weights.polish(entries),
                tally::Tally::polished(entries),
            );
        }

        // The entries one call may read: a grain's worth at the passes' weight.
        fn bought(&self) -> u64 {
            (self.spec.grain.get().saturating_mul(64)
                / u64::from(self.spec.weights.polish_per_64.max(1)))
            .max(1)
        }
    }

    impl heur::Heuristic for Boxes {
        fn id(&self) -> heur::Id {
            self.spec.id
        }

        fn when(&self) -> heur::Timing {
            heur::Timing::BeforeLp
        }

        fn purpose(&self) -> heur::Purpose {
            heur::Purpose::Start
        }

        fn advance(
            &mut self,
            _: &heur::View<'_>,
            meter: &mut work::Meter,
        ) -> heur::Step<Vec<candidate::Candidate>> {
            let Some(point) = self.state.point.as_ref() else {
                // The point and the kinds' before it, each a pass over the boxes; the lock point's
                // locks a pass over the entries.
                let earlier: Vec<Vec<i64>> = first::Kind::ALL
                    .iter()
                    .filter(|kind| **kind < self.spec.kind)
                    .filter_map(|kind| Boxes::point(&self.spec.rows, &self.spec.costs, *kind))
                    .collect();
                let columns = u64::try_from(self.spec.rows.boxes().len()).unwrap_or(u64::MAX);
                let passes = u64::try_from(earlier.len())
                    .unwrap_or(u64::MAX)
                    .saturating_add(1);
                let locks = match self.spec.kind {
                    first::Kind::Lock => self.spec.rows.nonzeros(),
                    first::Kind::Zero
                    | first::Kind::Lower
                    | first::Kind::Upper
                    | first::Kind::Cost => 0,
                };
                self.charge(meter, columns.saturating_mul(passes).saturating_add(locks));
                return match Boxes::point(&self.spec.rows, &self.spec.costs, self.spec.kind) {
                    Some(point) if !earlier.contains(&point) => {
                        self.state.point = Some(point);
                        heur::Step::Yield
                    }
                    Some(_) | None => heur::Step::Failed(heur::Failure::Unmet),
                };
            };

            let bought = self.bought();
            let mut read = 0_u64;
            while self.state.row < self.spec.rows.len() && read < bought {
                let activity = self.spec.rows.activity(self.state.row, point);
                if self.spec.rows.status(self.state.row, activity) != first::Status::Met {
                    self.state.broken = self.state.broken.saturating_add(1);
                }
                read = read.saturating_add(
                    u64::try_from(self.spec.rows.terms(self.state.row).len())
                        .unwrap_or(u64::MAX)
                        .saturating_add(1),
                );
                self.state.row = self.state.row.saturating_add(1);
            }
            self.charge(meter, read.max(1));
            if self.state.row < self.spec.rows.len() {
                return heur::Step::Yield;
            }
            let point = point::Point::new(point.clone());

            heur::Step::Done(vec![match self.state.broken {
                0 => candidate::Candidate::Complete(point),
                _ => candidate::Candidate::Integral(point),
            }])
        }
    }

    #[cfg(test)]
    mod tests {
        use milp_core::model::column as core_column;
        use milp_core::model::row as core_row;
        use milp_core::model::{builder, problem};
        use milp_simplex::{column, row};

        use crate::heur::first::{self, boxes, rows};

        fn program(boxes: &[(i64, i64)], rows: &[(Vec<i64>, row::Range)]) -> problem::MipProblem {
            let mut built = builder::Builder::new();
            let columns: Vec<_> = boxes
                .iter()
                .map(|(lower, upper)| {
                    built
                        .column(
                            column::Bounds::new(*lower, *upper).unwrap(),
                            core_column::Integrality::Integer,
                        )
                        .unwrap()
                })
                .collect();
            for (slot, (terms, range)) in (0_u32..).zip(rows) {
                built
                    .row(
                        columns
                            .iter()
                            .copied()
                            .zip(terms.iter().copied())
                            .filter(|(_, value)| *value != 0)
                            .collect(),
                        *range,
                        core_row::Origin::Model(core_row::Tag::new(slot)),
                    )
                    .unwrap();
            }

            built.build()
        }

        fn point(
            problem: &problem::MipProblem,
            costs: &[i64],
            kind: first::Kind,
        ) -> Option<Vec<i64>> {
            let rows = rows::Rows::new(problem, &milp_core::space::hold::Caps::default(), &[]);
            boxes::Boxes::point(&rows, costs, kind)
        }

        // Zero is a point of its own only where it lies in every box and is neither the lower nor the
        // upper point; the lower and upper points always exist, the boxes being finite.
        #[test]
        fn zero_is_its_own_point_only_off_both_ends() {
            let mixed = program(&[(-1, 2), (0, 3)], &[]);
            let lower = program(&[(0, 2), (0, 3)], &[]);
            let upper = program(&[(-2, 0), (-1, 0)], &[]);
            let outside = program(&[(1, 3), (1, 3)], &[]);

            assert_eq!(point(&mixed, &[], first::Kind::Zero), Some(vec![0, 0]));
            assert_eq!(point(&lower, &[], first::Kind::Zero), None);
            assert_eq!(point(&upper, &[], first::Kind::Zero), None);
            assert_eq!(point(&outside, &[], first::Kind::Zero), None);
            assert_eq!(point(&outside, &[], first::Kind::Lower), Some(vec![1, 1]));
            assert_eq!(point(&outside, &[], first::Kind::Upper), Some(vec![3, 3]));
        }

        // The cost point takes the lower bound for a cost of nought or more; the lock point the bound
        // none of a column's rows lock, the cost's bound where both or neither are locked.
        #[test]
        fn the_cost_and_lock_points_read_the_costs_and_the_row_signs() {
            // x0 − x1 ≤ 4: x0 is locked up only, x1 down only; x2 + x0 = 1 locks x2 both ways.
            let problem = program(
                &[(0, 5), (0, 5), (0, 5)],
                &[
                    (vec![1, -1, 0], row::Range::AtMost(4)),
                    (vec![1, 0, 1], row::Range::Equal(1)),
                ],
            );

            assert_eq!(
                point(&problem, &[1, -1, 0], first::Kind::Cost),
                Some(vec![0, 5, 0])
            );
            assert_eq!(
                point(&problem, &[0, 0, -1], first::Kind::Lock),
                Some(vec![0, 5, 5])
            );
        }
    }
}
pub mod dive {
    //! Fix-and-propagate first-point dives across multiple variable ordering strategies.
    //!
    //! # References
    //!
    //! - T. Berthold (2006). Primal Heuristics for Mixed Integer Programs. Diploma thesis, Technische Universität Berlin (carried out at Zuse Institute Berlin).
    //! - Gerald Gamrath, Timo Berthold, Stefan Heinz, Michael Winkler (2019). Structure-driven fix-and-propagate heuristics for mixed integer programming. Mathematical Programming Computation 11(4):675-702.

    use std::sync::Arc;

    use milp_core::control::{self, job, tally, work};
    use milp_core::lp::propagation::activity;
    use milp_core::model::{column, row};

    use crate::heur::construction::descent::reading;
    use crate::heur::construction::{descent, ordered};
    use crate::heur::first;
    use crate::heur::first::fixing::locks;
    use crate::heur::{self, candidate, construction};

    /// Single-call propagation dive heuristic over a [`first::Capped`] problem under a chosen
    /// [`first::Variant`] ordering, backtrack limit, work cap, and optional cancellation job.
    #[derive(Clone, Debug)]
    pub struct Dive {
        capped: Arc<first::Capped>,
        variant: first::Variant,
        backtracks: u64,
        id: heur::Id,
        pacing: DivePacing,
    }

    #[derive(Clone, Debug)]
    struct DivePacing {
        cap: work::Units,
        weights: work::Weights,
        job: Option<job::Job>,
        grain: work::Grain,
    }

    impl Dive {
        /// Creates a propagation dive over `capped` using `(variant, backtracks)`, identifier `id`,
        /// work `(cap, weights)`, and optional `(job, grain)` pacing.
        pub fn new(
            capped: Arc<first::Capped>,
            (variant, backtracks): (first::Variant, u64),
            id: heur::Id,
            (cap, weights): (work::Units, work::Weights),
            (job, grain): (Option<job::Job>, work::Grain),
        ) -> Dive {
            Dive {
                capped,
                variant,
                backtracks,
                id,
                pacing: DivePacing {
                    cap,
                    weights,
                    job,
                    grain,
                },
            }
        }

        fn dived(
            &self,
            activities: &mut activity::Activities<'_>,
            limit: u64,
            reading: &mut reading::Reading,
        ) -> bool {
            if !reading.step(activities)
                || reading.run(activities, limit, |activities, limit| {
                    activities.propagate(limit)
                }) != activity::Verdict::Holds
            {
                return false;
            }
            let integers = self.capped.integers();
            let costs = self.capped.costs();
            let (rows, columns) = self.capped.caps();
            let construction = construction::Construction::new(
                self.capped.problem(),
                self.capped.level(),
                rows.to_vec(),
                columns.to_vec(),
            );
            let descent = descent::Descent::new(costs, limit).backtracking(self.backtracks);
            match self.variant {
                first::Variant::Locks => descent.fix(
                    activities,
                    &mut locks::Locks::new(&integers, costs, first::Ties::Bounds),
                    reading,
                ),
                first::Variant::Objective => {
                    let order = construction.ordered(activities, integers.clone(), costs, reading);
                    let reversed: Vec<column::Id> = order.into_iter().rev().collect();
                    !reading.stopped()
                        && descent.fix(
                            activities,
                            &mut ordered::Ordered::new(&reversed, costs),
                            reading,
                        )
                }
                first::Variant::Constrained => {
                    let order = Dive::constrained(activities, &integers, reading);
                    !reading.stopped()
                        && descent.fix(
                            activities,
                            &mut ordered::Ordered::new(&order, costs),
                            reading,
                        )
                }
                first::Variant::Raised => {
                    let order = construction.ordered(activities, integers.clone(), costs, reading);
                    if reading.stopped()
                        || !construction::Construction::raise(activities, &order, limit, reading)
                    {
                        return false;
                    }
                    let reversed: Vec<column::Id> = order.into_iter().rev().collect();
                    descent.fix(
                        activities,
                        &mut ordered::Ordered::new(&reversed, costs),
                        reading,
                    )
                }
            }
        }

        // The integer columns by the count of their rows still open over the boxes, most first, ties
        // by column; a row the exact sums do not hold counts as open. Reading every column's rows is
        // counted, column by column, each a step of the reading; once the job stops the rest are not
        // read and the order is of no use.
        fn constrained(
            activities: &mut activity::Activities<'_>,
            integers: &[column::Id],
            reading: &mut reading::Reading,
        ) -> Vec<column::Id> {
            let mut counted: Vec<(u64, column::Id)> = Vec::with_capacity(integers.len());
            for id in integers {
                let rows = activities.column(*id);
                let open = rows
                    .iter()
                    .filter(|(slot, _)| {
                        let row = row::Id::new(u32::try_from(*slot).unwrap_or(u32::MAX));
                        let Some((least, most)) = activities.spread(row) else {
                            return true;
                        };
                        let (up, down) = activities.slack(row);
                        up.is_some_and(|room| most > least.saturating_add(room))
                            || down.is_some_and(|room| least < most.saturating_sub(room))
                    })
                    .count();
                let reads = u64::try_from(rows.len()).unwrap_or(u64::MAX);
                counted.push((u64::try_from(open).unwrap_or(u64::MAX), *id));
                activities.charge(reads);
                if !reading.step(activities) {
                    return Vec::new();
                }
            }
            counted.sort_unstable_by(|(left, left_id), (right, right_id)| {
                right.cmp(left).then(left_id.cmp(right_id))
            });

            counted.into_iter().map(|(_, id)| id).collect()
        }
    }

    impl heur::Heuristic for Dive {
        fn id(&self) -> heur::Id {
            self.id
        }

        fn when(&self) -> heur::Timing {
            heur::Timing::BeforeLp
        }

        fn purpose(&self) -> heur::Purpose {
            heur::Purpose::Start
        }

        fn advance(
            &mut self,
            _: &heur::View<'_>,
            meter: &mut work::Meter,
        ) -> heur::Step<Vec<candidate::Candidate>> {
            let limit = first::Capped::reading(self.pacing.cap, self.pacing.weights);
            let mut reading = reading::Reading::new(job::Pace::new(
                self.pacing.job.as_ref(),
                control::Point::Heuristic,
                self.pacing.grain,
            ));
            let Some(mut activities) = self.capped.activities_read(&mut reading) else {
                let read = reading.read();
                meter.charge(
                    self.pacing.weights.polish(read),
                    tally::Tally::polished(read),
                );
                return heur::Step::Failed(heur::Failure::Unmet);
            };
            let dived = self.dived(&mut activities, limit, &mut reading);
            let touched = activities.touched();
            meter.charge(
                self.pacing.weights.polish(touched),
                tally::Tally::polished(touched),
            );

            match dived.then(|| self.capped.candidate(&activities)).flatten() {
                Some(found) => heur::Step::Done(vec![found]),
                None => heur::Step::Failed(heur::Failure::Unmet),
            }
        }
    }
}
pub mod fixing {
    //! Lock-guided fixing heuristic with optional bounded child sub-solve handoff.
    //!
    //! # References
    //!
    //! - T. Berthold (2006). Primal Heuristics for Mixed Integer Programs. Diploma thesis, Technische Universität Berlin (carried out at Zuse Institute Berlin).
    //! - Gerald Gamrath, Timo Berthold, Stefan Heinz, Michael Winkler (2019). Structure-driven fix-and-propagate heuristics for mixed integer programming. Mathematical Programming Computation 11(4):675-702.

    use std::sync::Arc;

    use milp_core::control::{self, job, tally, work};
    use milp_core::lp::propagation::activity;
    use milp_core::model::column;
    use milp_core::space::method;

    use crate::heur::construction::descent::reading;
    use crate::heur::construction::{self, descent};
    use crate::heur::first;
    use crate::heur::{self, candidate, neighbourhood};

    /// Lock-guided fixing heuristic over a [`first::Capped`] problem under [`first::Rules`], with
    /// optional sub-solve handoff on partially fixed dead ends.
    #[derive(Clone, Debug)]
    pub struct Fixing {
        capped: Arc<first::Capped>,
        rules: first::Rules,
        id: heur::Id,
        cap: work::Units,
        weights: work::Weights,
        job: Option<job::Job>,
        grain: work::Grain,
    }

    impl Fixing {
        /// Creates a lock-guided fixing heuristic over `capped` with `rules`, identifier `id`, work
        /// `(cap, weights)`, and optional cancellation `(job, grain)`.
        pub fn new(
            capped: Arc<first::Capped>,
            rules: first::Rules,
            id: heur::Id,
            (cap, weights): (work::Units, work::Weights),
            (job, grain): (Option<job::Job>, work::Grain),
        ) -> Fixing {
            Fixing {
                capped,
                rules,
                id,
                cap,
                weights,
                job,
                grain,
            }
        }

        // What the fixing reached: the candidate when it fixed every integer column, else what it
        // fixed of those free at the start with their count, for a child; nothing once the job
        // stopped.
        fn fixed(
            &self,
            meter: &mut work::Meter,
        ) -> Result<candidate::Candidate, Option<neighbourhood::Neighbourhood>> {
            let limit = first::Capped::reading(self.cap, self.weights);
            let mut reading = reading::Reading::new(job::Pace::new(
                self.job.as_ref(),
                control::Point::Heuristic,
                self.grain,
            ));
            let Some(mut activities) = self.capped.activities_read(&mut reading) else {
                let read = reading.read();
                meter.charge(self.weights.polish(read), tally::Tally::polished(read));
                return Err(None);
            };
            let held = match self.rules.narrowing {
                construction::Narrowing::Propagated => {
                    reading.run(&mut activities, limit, |activities, limit| {
                        activities.propagate(limit)
                    })
                }
                construction::Narrowing::Placed => activity::Verdict::Holds,
            };
            let integers = self.capped.integers();
            let free: Vec<column::Id> = integers
                .iter()
                .copied()
                .filter(|id| {
                    activities
                        .range(*id)
                        .is_some_and(|(lower, upper)| lower < upper)
                })
                .collect();
            let done = held == activity::Verdict::Holds
                && descent::Descent::new(self.capped.costs(), limit)
                    .backtracking(self.rules.backtracks)
                    .narrowed(self.rules.narrowing)
                    .fix(
                        &mut activities,
                        &mut locks::Locks::new(&integers, self.capped.costs(), self.rules.ties),
                        &mut reading,
                    );
            let touched = activities.touched();
            meter.charge(
                self.weights.polish(touched),
                tally::Tally::polished(touched),
            );
            if reading.stopped() {
                return Err(None);
            }
            if done && let Some(found) = self.capped.candidate(&activities) {
                return Ok(found);
            }
            if held != activity::Verdict::Holds {
                return Err(None);
            }
            // A dead end leaves the fixing as a whole with no point, so the child keeps only the
            // earliest fixes, in column order, that make up the share; the rest are left free.
            let share = self.rules.child.map_or(0, |child| {
                let integers = u128::try_from(free.len()).unwrap_or(u128::MAX);
                u128::from(child.share.numerator())
                    .saturating_mul(integers)
                    .div_ceil(u128::from(child.share.denominator().get()))
            });
            let fixed: Vec<(column::Id, i64)> = free
                .iter()
                .filter_map(|id| {
                    let (lower, upper) = activities.range(*id)?;
                    (lower == upper)
                        .then(|| i64::try_from(lower).ok())
                        .flatten()
                        .map(|value| (*id, value))
                })
                .take(usize::try_from(share).unwrap_or(usize::MAX))
                .collect();

            Err(Some(neighbourhood::Neighbourhood::fixing(
                fixed,
                free.len(),
            )))
        }
    }

    impl heur::Heuristic for Fixing {
        fn id(&self) -> heur::Id {
            self.id
        }

        fn when(&self) -> heur::Timing {
            heur::Timing::BeforeLp
        }

        fn purpose(&self) -> heur::Purpose {
            heur::Purpose::Start
        }

        fn advance(
            &mut self,
            view: &heur::View<'_>,
            meter: &mut work::Meter,
        ) -> heur::Step<Vec<candidate::Candidate>> {
            let near = match self.fixed(meter) {
                Ok(found) => return heur::Step::Done(vec![found]),
                Err(near) => near,
            };
            let Some(child) = self.rules.child else {
                return heur::Step::Failed(heur::Failure::Unmet);
            };
            let Some(problem) = near
                .filter(|near| near.reaches(child.share))
                .and_then(|near| near.child(self.capped.base()))
            else {
                return heur::Step::Failed(heur::Failure::Unmet);
            };
            let nonzeros = problem
                .rows()
                .iter()
                .map(|(_, row)| u64::try_from(row.terms().len()).unwrap_or(u64::MAX))
                .fold(0, u64::saturating_add);
            match view.sub().solve(&problem, child.cap(nonzeros), meter) {
                method::SubSolveOutcome::Found(point) => {
                    heur::Step::Done(vec![candidate::Candidate::Integral(point)])
                }
                method::SubSolveOutcome::Infeasible | method::SubSolveOutcome::Unsolved => {
                    heur::Step::Failed(heur::Failure::Unmet)
                }
            }
        }
    }

    pub(crate) mod locks {
        use std::cmp;

        use milp_core::lp::propagation::activity;
        use milp_core::model::{column, row};
        use milp_simplex::{bound, column as engine_column};

        use crate::heur::construction::descent::{chooser, next};
        use crate::heur::first;

        // The lock-guided fixing's choice: the first free integer column from the position on, in column
        // order, at the side whose fix pushes fewer of its rows still open towards breaking. A row is open
        // on a side while its activity over the boxes can still fall outside that side; a fix that would
        // leave a row certainly broken puts that side out of reach. The lower count wins; equal counts
        // above nought take the lower bound, and a count of nought on both the bound the level's cost
        // prefers (the lower for a cost of nought or more), or, under `Ties::Objective`, every tie goes
        // by the cost. A side at an infinite bound is no choice, and with both infinite the column takes
        // nought. With neither side in reach, or the one in reach at an infinite bound, it is a dead end.
        // A row the exact sums do not hold is left out of every count. Each side's reading of the
        // column's rows is counted.
        #[derive(Clone, Copy, Debug)]
        pub(crate) struct Locks<'l> {
            integers: &'l [column::Id],
            costs: &'l [i64],
            ties: first::Ties,
        }

        impl<'l> Locks<'l> {
            pub(crate) fn new(
                integers: &'l [column::Id],
                costs: &'l [i64],
                ties: first::Ties,
            ) -> Locks<'l> {
                Locks {
                    integers,
                    costs,
                    ties,
                }
            }

            // The rows a fix of the column at `value` pushes towards breaking that are still open on the
            // side it pushes, none when it leaves one certainly broken.
            fn score(
                activities: &activity::Activities<'_>,
                column: column::Id,
                (lower, upper): (i128, i128),
                value: i128,
            ) -> Option<u64> {
                let mut pushed = 0_u64;
                for (slot, a) in activities.column(column) {
                    let row = row::Id::new(u32::try_from(*slot).unwrap_or(u32::MAX));
                    let Some((least, most)) = activities.spread(row) else {
                        continue;
                    };
                    let (up, down) = activities.slack(row);
                    let upper_side = up.map(|room| least.saturating_add(room));
                    let lower_side = down.map(|room| most.saturating_sub(room));
                    let a = i128::from(*a);
                    let (low, high) = (a.saturating_mul(lower), a.saturating_mul(upper));
                    let (term_least, term_most) = (low.min(high), low.max(high));
                    let at = a.saturating_mul(value);
                    let least_then = least.saturating_sub(term_least).saturating_add(at);
                    let most_then = most.saturating_sub(term_most).saturating_add(at);
                    if upper_side.is_some_and(|side| least_then > side)
                        || lower_side.is_some_and(|side| most_then < side)
                    {
                        return None;
                    }
                    let lower_open = lower_side.is_some_and(|side| least < side);
                    let upper_open = upper_side.is_some_and(|side| most > side);
                    if (lower_open && most_then < most) || (upper_open && least_then > least) {
                        pushed = pushed.saturating_add(1);
                    }
                }

                Some(pushed)
            }

            // The bound the level's cost prefers, the lower for a cost of nought or more.
            fn cost(
                &self,
                column: column::Id,
                (lower, upper): (i128, i128),
            ) -> (i128, bound::Side) {
                match self.costs.get(column.slot()).is_some_and(|cost| *cost < 0) {
                    true => (upper, bound::Side::Upper),
                    false => (lower, bound::Side::Lower),
                }
            }
        }

        impl chooser::Chooser for Locks<'_> {
            fn next(
                &mut self,
                activities: &mut activity::Activities<'_>,
                position: usize,
            ) -> next::Next {
                let found = self
                    .integers
                    .iter()
                    .enumerate()
                    .skip(position)
                    .find_map(|(at, id)| {
                        let (lower, upper) = activities.range(*id)?;
                        (lower < upper).then_some((at, *id, (lower, upper)))
                    });
                let Some((at, column, (lower, upper))) = found else {
                    return next::Next::Done;
                };
                let reads = u64::try_from(activities.column(column).len()).unwrap_or(u64::MAX);
                activities.charge(reads.saturating_mul(2));
                let limit = i128::from(engine_column::Bounds::LIMIT);
                let (low, high) = (lower > -limit, upper < limit);
                let down = low.then(|| Locks::score(activities, column, (lower, upper), lower));
                let up = high.then(|| Locks::score(activities, column, (lower, upper), upper));
                let fix = |value: i128, side: bound::Side| next::Next::Fix {
                    position: at,
                    column,
                    value,
                    side,
                };
                match (down, up) {
                    (None, None) => fix(0_i128.clamp(lower, upper), bound::Side::Lower),
                    (Some(Some(_)), None) => fix(lower, bound::Side::Lower),
                    (None, Some(Some(_))) => fix(upper, bound::Side::Upper),
                    (Some(None), None) | (None, Some(None)) | (Some(None), Some(None)) => {
                        next::Next::Dead
                    }
                    (Some(Some(_)), Some(None)) => fix(lower, bound::Side::Lower),
                    (Some(None), Some(Some(_))) => fix(upper, bound::Side::Upper),
                    (Some(Some(down)), Some(Some(up))) => {
                        let (value, side) = match (down.cmp(&up), self.ties) {
                            (cmp::Ordering::Less, _) => (lower, bound::Side::Lower),
                            (cmp::Ordering::Greater, _) => (upper, bound::Side::Upper),
                            (cmp::Ordering::Equal, first::Ties::Bounds) if down > 0 => {
                                (lower, bound::Side::Lower)
                            }
                            (
                                cmp::Ordering::Equal,
                                first::Ties::Bounds | first::Ties::Objective,
                            ) => self.cost(column, (lower, upper)),
                        };
                        fix(value, side)
                    }
                }
            }
        }
    }
}
pub mod rows {
    //! Dual-orientation exact row/column matrix table shared by first-point heuristics.

    use milp_core::model::{column, problem};
    use milp_core::space::hold;

    use crate::heur::first;

    /// Problem constraints, variable bounds, and held-level limits indexed in both row-major and
    /// column-major orientations for exact activity evaluation.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct Rows {
        boxes: Vec<(i64, i64)>,
        integrality: Vec<column::Integrality>,
        terms: Vec<Vec<(usize, i64)>>,
        sides: Vec<first::Sides>,
        columns: Vec<Vec<(usize, i64)>>,
        nonzeros: u64,
    }

    impl Rows {
        /// Builds a dual-orientation table from `problem`, upper `caps`, and any `extra` held-level
        /// objective limits that have no dedicated model row.
        pub fn new(
            problem: &problem::MipProblem,
            caps: &hold::Caps,
            extra: &[first::Limit],
        ) -> Rows {
            let (row_caps, column_caps) = (caps.rows(), caps.columns());
            let boxes: Vec<(i64, i64)> = problem
                .columns()
                .iter()
                .map(|(id, column)| {
                    let (lower, upper) = (column.bounds().lower(), column.bounds().upper());
                    let upper = column_caps.iter().filter(|(capped, _)| *capped == id).fold(
                        upper,
                        |upper, (_, cap)| {
                            i64::try_from((*cap).max(i128::from(i64::MIN)).min(i128::from(upper)))
                                .unwrap_or(upper)
                        },
                    );

                    (lower, upper)
                })
                .collect();
            let integrality = problem
                .columns()
                .iter()
                .map(|(_, column)| column.integrality())
                .collect();
            let own = problem.rows().iter().map(|(id, row)| {
                let sides = row_caps
                    .iter()
                    .filter(|(capped, _)| *capped == id)
                    .fold(first::Sides::of(row.range()), |sides, (_, cap)| {
                        sides.capped(*cap)
                    });
                let terms: Vec<(usize, i64)> = row
                    .terms()
                    .iter()
                    .map(|(column, value)| (column.slot(), *value))
                    .collect();

                (terms, sides)
            });
            let added = extra.iter().map(|limit| {
                (
                    limit
                        .terms()
                        .iter()
                        .map(|(column, value)| (column.slot(), *value))
                        .collect::<Vec<_>>(),
                    first::Sides::new(None, Some(limit.upper())),
                )
            });
            let (terms, sides): (Vec<_>, Vec<_>) = own.chain(added).unzip();
            let mut columns: Vec<Vec<(usize, i64)>> = vec![Vec::new(); boxes.len()];
            for (row, listed) in terms.iter().enumerate() {
                for (column, value) in listed.iter() {
                    if let Some(entries) = columns.get_mut(*column) {
                        entries.push((row, *value));
                    }
                }
            }
            let nonzeros = terms
                .iter()
                .map(|listed| u64::try_from(listed.len()).unwrap_or(u64::MAX))
                .fold(0_u64, u64::saturating_add);

            Rows {
                boxes,
                integrality,
                terms,
                sides,
                columns,
                nonzeros,
            }
        }

        /// Builds a dual-orientation table using explicit active column `bounds` (e.g., from a node LP)
        /// and any `extra` linear upper limits (such as an objective target row).
        pub fn with_bounds(
            problem: &problem::MipProblem,
            bounds: &[(i64, i64)],
            extra: &[first::Limit],
        ) -> Rows {
            let boxes: Vec<(i64, i64)> = problem
                .columns()
                .iter()
                .enumerate()
                .map(|(slot, (_, column))| {
                    bounds
                        .get(slot)
                        .copied()
                        .unwrap_or((column.bounds().lower(), column.bounds().upper()))
                })
                .collect();
            let integrality = problem
                .columns()
                .iter()
                .map(|(_, column)| column.integrality())
                .collect();
            let own = problem.rows().iter().map(|(_, row)| {
                let sides = first::Sides::of(row.range());
                let terms: Vec<(usize, i64)> = row
                    .terms()
                    .iter()
                    .map(|(column, value)| (column.slot(), *value))
                    .collect();

                (terms, sides)
            });
            let added = extra.iter().map(|limit| {
                (
                    limit
                        .terms()
                        .iter()
                        .map(|(column, value)| (column.slot(), *value))
                        .collect::<Vec<_>>(),
                    first::Sides::new(None, Some(limit.upper())),
                )
            });
            let (terms, sides): (Vec<_>, Vec<_>) = own.chain(added).unzip();
            let mut columns: Vec<Vec<(usize, i64)>> = vec![Vec::new(); boxes.len()];
            for (row, listed) in terms.iter().enumerate() {
                for (column, value) in listed.iter() {
                    if let Some(entries) = columns.get_mut(*column) {
                        entries.push((row, *value));
                    }
                }
            }
            let nonzeros = terms
                .iter()
                .map(|listed| u64::try_from(listed.len()).unwrap_or(u64::MAX))
                .fold(0_u64, u64::saturating_add);

            Rows {
                boxes,
                integrality,
                terms,
                sides,
                columns,
                nonzeros,
            }
        }

        /// Builds a dual-orientation table containing only pure-integer rows (every term column is
        /// integer) under active `bounds`, returning `None` if no pure-integer rows exist.
        pub fn with_bounds_pure_integer(
            problem: &problem::MipProblem,
            bounds: &[(i64, i64)],
        ) -> Option<Rows> {
            let boxes: Vec<(i64, i64)> = problem
                .columns()
                .iter()
                .enumerate()
                .map(|(slot, (_, column))| {
                    bounds
                        .get(slot)
                        .copied()
                        .unwrap_or((column.bounds().lower(), column.bounds().upper()))
                })
                .collect();
            let integrality: Vec<column::Integrality> = problem
                .columns()
                .iter()
                .map(|(_, column)| column.integrality())
                .collect();
            let mut terms = Vec::new();
            let mut sides = Vec::new();
            for (_, row) in problem.rows().iter() {
                let pure = row.terms().iter().all(|(col, _)| {
                    integrality.get(col.slot()) == Some(&column::Integrality::Integer)
                });
                if !pure {
                    continue;
                }
                sides.push(first::Sides::of(row.range()));
                terms.push(
                    row.terms()
                        .iter()
                        .map(|(column, value)| (column.slot(), *value))
                        .collect::<Vec<_>>(),
                );
            }
            if terms.is_empty() {
                return None;
            }
            let mut columns: Vec<Vec<(usize, i64)>> = vec![Vec::new(); boxes.len()];
            for (row, listed) in terms.iter().enumerate() {
                for (column, value) in listed.iter() {
                    if let Some(entries) = columns.get_mut(*column) {
                        entries.push((row, *value));
                    }
                }
            }
            let nonzeros = terms
                .iter()
                .map(|listed| u64::try_from(listed.len()).unwrap_or(u64::MAX))
                .fold(0_u64, u64::saturating_add);

            Some(Rows {
                boxes,
                integrality,
                terms,
                sides,
                columns,
                nonzeros,
            })
        }

        /// Returns each column's `(lower, upper)` bounds after applying column upper caps.
        pub fn boxes(&self) -> &[(i64, i64)] {
            &self.boxes
        }

        /// Returns `true` if any column's upper cap pushed its upper bound below its lower bound.
        pub fn emptied(&self) -> bool {
            self.boxes.iter().any(|(lower, upper)| lower > upper)
        }

        /// Returns each column's integrality classification.
        pub fn integrality(&self) -> &[column::Integrality] {
            &self.integrality
        }

        /// Returns total number of rows (including appended held-level limits).
        pub fn len(&self) -> usize {
            self.terms.len()
        }

        /// Returns `true` when there are no rows.
        pub fn is_empty(&self) -> bool {
            self.terms.is_empty()
        }

        /// Returns total nonzero term count across all rows.
        pub fn nonzeros(&self) -> u64 {
            self.nonzeros
        }

        /// Returns `(column_slot, coefficient)` terms of `row`, or empty if out of range.
        pub fn terms(&self, row: usize) -> &[(usize, i64)] {
            self.terms.get(row).map_or(&[], Vec::as_slice)
        }

        /// Returns exact `i128` sides of `row`, or `None` if out of range.
        pub fn sides(&self, row: usize) -> Option<first::Sides> {
            self.sides.get(row).copied()
        }

        /// Returns `(row_slot, coefficient)` incidences of `column`, or empty if out of range.
        pub fn column(&self, column: usize) -> &[(usize, i64)] {
            self.columns.get(column).map_or(&[], Vec::as_slice)
        }

        /// Evaluates `row`'s exact activity at `values`, returning `None` on missing column or `i128`
        /// overflow.
        pub fn activity(&self, row: usize, values: &[i64]) -> Option<i128> {
            self.terms(row)
                .iter()
                .try_fold(0_i128, |sum, (column, value)| {
                    sum.checked_add(
                        i128::from(*value).checked_mul(i128::from(*values.get(*column)?))?,
                    )
                })
        }

        /// Classifies `row` at `activity` as [`first::Status::Met`], [`first::Status::Broken`], or
        /// [`first::Status::Unknown`].
        pub fn status(&self, row: usize, activity: Option<i128>) -> first::Status {
            match (activity, self.sides(row)) {
                (Some(activity), Some(sides)) if sides.holds(activity) => first::Status::Met,
                (Some(_), Some(_)) => first::Status::Broken,
                (None, _) | (_, None) => first::Status::Unknown,
            }
        }

        /// Returns `(down_locked, up_locked)` indicating whether decreasing or increasing `column` can
        /// violate any incident row.
        pub fn locks(&self, column: usize) -> (bool, bool) {
            self.column(column)
                .iter()
                .filter(|(_, value)| *value != 0)
                .fold((false, false), |(down, up), (row, value)| {
                    let sides = self.sides(*row).unwrap_or(first::Sides::new(None, None));
                    let (upper, lower) = (sides.upper().is_some(), sides.lower().is_some());
                    let positive = *value > 0;

                    (
                        down || (positive && lower) || (!positive && upper),
                        up || (positive && upper) || (!positive && lower),
                    )
                })
        }
    }
}
pub mod sweep {
    //! Exact 1-opt column-shift sweep minimizing broken row count over integer variable bounds.
    //!
    //! # References
    //!
    //! - T. Berthold (2006). Primal Heuristics for Mixed Integer Programs. Diploma thesis, Technische Universität Berlin (carried out at Zuse Institute Berlin).

    use std::sync::Arc;

    use milp_core::control::{tally, work};
    use milp_core::space::point;

    use crate::heur::first::{self, rows};
    use crate::heur::{self, candidate};

    /// Resumable 1-opt sweep shifting one column at a time to reduce the count of violated rows.
    ///
    /// Evaluates exact feasible shift intervals in `i128` via [`Choice`], stepping by one grain per
    /// [`heur::Heuristic::advance`] call until all rows are met, `sweeps` sweeps complete, a
    /// sweep fails to improve, or `cap` entry reads are reached.
    #[derive(Clone, Debug)]
    pub struct Sweep {
        spec: SweepSpec,
        state: SweepState,
        cursor: SweepCursor,
    }

    /// Optimal single-column integer shift minimizing violated incident rows.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub struct Choice {
        shift: i128,
        met: u64,
    }

    #[derive(Clone, Debug)]
    struct SweepSpec {
        rows: Arc<rows::Rows>,
        id: heur::Id,
        sweeps: u32,
        cap: u64,
        grain: work::Units,
        weights: work::Weights,
    }

    #[derive(Clone, Debug)]
    struct SweepState {
        values: Vec<i64>,
        activities: Vec<Option<i128>>,
        statuses: Vec<first::Status>,
        broken: u64,
        started: Option<u64>,
    }

    #[derive(Clone, Copy, Debug)]
    struct SweepCursor {
        row: usize,
        column: usize,
        sweep: u32,
        read: u64,
    }

    impl Sweep {
        /// Creates a 1-opt sweep heuristic over `rows` with identifier `id`, `(sweeps, cap)` limits,
        /// and `(grain, weights)` pacing.
        pub fn new(
            rows: Arc<rows::Rows>,
            id: heur::Id,
            (sweeps, cap): (u32, u64),
            (grain, weights): (work::Units, work::Weights),
        ) -> Sweep {
            let values: Vec<i64> = rows
                .boxes()
                .iter()
                // Zero moved into the box; the lower bound where the box is empty.
                .map(|(lower, upper)| 0_i64.min(*upper).max(*lower))
                .collect();
            let rows_len = rows.len();

            Sweep {
                spec: SweepSpec {
                    rows,
                    id,
                    sweeps,
                    cap,
                    grain,
                    weights,
                },
                state: SweepState {
                    values,
                    activities: vec![None; rows_len],
                    statuses: vec![first::Status::Unknown; rows_len],
                    broken: 0,
                    started: None,
                },
                cursor: SweepCursor {
                    row: 0,
                    column: 0,
                    sweep: 0,
                    read: 0,
                },
            }
        }

        /// Returns the number of currently violated (or overflowed) rows.
        pub fn broken(&self) -> u64 {
            self.state.broken
        }

        /// Returns the current integer assignment vector.
        pub fn values(&self) -> &[i64] {
            &self.state.values
        }

        /// Returns the current status of every row.
        pub fn statuses(&self) -> &[first::Status] {
            &self.state.statuses
        }

        fn charge(&mut self, meter: &mut work::Meter, entries: u64) {
            self.cursor.read = self.cursor.read.saturating_add(entries);
            meter.charge(
                self.spec.weights.polish(entries),
                tally::Tally::polished(entries),
            );
        }

        fn bought(&self) -> u64 {
            (self.spec.grain.get().saturating_mul(64)
                / u64::from(self.spec.weights.polish_per_64.max(1)))
            .max(1)
        }

        fn done(&self) -> heur::Step<Vec<candidate::Candidate>> {
            let point = point::Point::new(self.state.values.clone());

            heur::Step::Done(vec![match self.state.broken {
                0 => candidate::Candidate::Complete(point),
                _ => candidate::Candidate::Integral(point),
            }])
        }

        // The rows' activities at the start, from where the last call left them, until `bought`
        // entries are read; the entries read.
        pub(crate) fn begin(&mut self, bought: u64) -> u64 {
            let mut read = 0_u64;
            while self.cursor.row < self.spec.rows.len() && read < bought {
                let activity = self.spec.rows.activity(self.cursor.row, &self.state.values);
                let status = self.spec.rows.status(self.cursor.row, activity);
                if let (Some(slot), Some(listed)) = (
                    self.state.activities.get_mut(self.cursor.row),
                    self.state.statuses.get_mut(self.cursor.row),
                ) {
                    *slot = activity;
                    *listed = status;
                }
                if status != first::Status::Met {
                    self.state.broken = self.state.broken.saturating_add(1);
                }
                read = read.saturating_add(
                    u64::try_from(self.spec.rows.terms(self.cursor.row).len())
                        .unwrap_or(u64::MAX)
                        .saturating_add(1),
                );
                self.cursor.row = self.cursor.row.saturating_add(1);
            }

            read
        }

        // The column moved by its choice, its rows' activities and statuses and the count after it;
        // the entries read.
        pub(crate) fn visit(&mut self, column: usize) -> u64 {
            let entries = self.spec.rows.column(column);
            let read = u64::try_from(entries.len())
                .unwrap_or(u64::MAX)
                .saturating_mul(2)
                .saturating_add(1);
            let (Some(value), Some(sides)) = (
                self.state.values.get(column).copied(),
                self.spec.rows.boxes().get(column).copied(),
            ) else {
                return read;
            };
            let choice = Choice::of(
                &self.spec.rows,
                column,
                value,
                sides,
                (&self.state.activities, &self.state.statuses),
                self.cursor.sweep == 0,
            );
            let shift = choice.shift();
            if shift == 0 {
                return read;
            }
            let Ok(moved) = i64::try_from(i128::from(value) + shift) else {
                return read;
            };
            if let Some(slot) = self.state.values.get_mut(column) {
                *slot = moved;
            }
            for (row, coefficient) in self.spec.rows.column(column) {
                let (Some(activity), Some(status)) = (
                    self.state.activities.get_mut(*row),
                    self.state.statuses.get_mut(*row),
                ) else {
                    continue;
                };
                let before = *status;
                *activity = activity.and_then(|activity| {
                    activity.checked_add(i128::from(*coefficient).checked_mul(shift)?)
                });
                let after = self.spec.rows.status(*row, *activity);
                *status = after;
                match (before == first::Status::Met, after == first::Status::Met) {
                    (true, false) => self.state.broken = self.state.broken.saturating_add(1),
                    (false, true) => self.state.broken = self.state.broken.saturating_sub(1),
                    (true, true) | (false, false) => {}
                }
            }

            read
        }
    }

    impl heur::Heuristic for Sweep {
        fn id(&self) -> heur::Id {
            self.spec.id
        }

        fn when(&self) -> heur::Timing {
            heur::Timing::BeforeLp
        }

        fn purpose(&self) -> heur::Purpose {
            heur::Purpose::Start
        }

        fn advance(
            &mut self,
            _: &heur::View<'_>,
            meter: &mut work::Meter,
        ) -> heur::Step<Vec<candidate::Candidate>> {
            let bought = self.bought();
            let mut read = self.begin(bought);

            if self.cursor.row < self.spec.rows.len() {
                self.charge(meter, read.max(1));
                return heur::Step::Yield;
            }
            let columns = self.spec.rows.boxes().len();
            loop {
                if self.state.broken == 0 || self.cursor.read.saturating_add(read) >= self.spec.cap
                {
                    self.charge(meter, read.max(1));
                    return self.done();
                }
                if self.cursor.column >= columns {
                    self.cursor.sweep = self.cursor.sweep.saturating_add(1);
                    let lowered = self
                        .state
                        .started
                        .is_none_or(|started| self.state.broken < started);
                    if self.cursor.sweep >= self.spec.sweeps || !lowered {
                        self.charge(meter, read.max(1));
                        return self.done();
                    }
                    self.state.started = Some(self.state.broken);
                    self.cursor.column = 0;
                }
                if self.cursor.column == 0 && self.state.started.is_none() {
                    self.state.started = Some(self.state.broken);
                }
                if read >= bought {
                    self.charge(meter, read);
                    return heur::Step::Yield;
                }
                read = read.saturating_add(self.visit(self.cursor.column));
                self.cursor.column = self.cursor.column.saturating_add(1);
            }
        }
    }

    impl Choice {
        /// Computes the exact integer shift of `column` from `value` inside `(lower, upper)` that
        /// maximizes the number of satisfied incident rows in `rows`.
        pub fn of(
            rows: &rows::Rows,
            column: usize,
            value: i64,
            (lower, upper): (i64, i64),
            (activities, statuses): (&[Option<i128>], &[first::Status]),
            first: bool,
        ) -> Choice {
            // An empty box has no move to offer: the column stays.
            if lower > upper {
                return Choice { shift: 0, met: 0 };
            }
            let (least, most) = (
                i128::from(lower) - i128::from(value),
                i128::from(upper) - i128::from(value),
            );
            let mut events: Vec<(i128, i64)> = Vec::new();
            for (row, coefficient) in rows.column(column) {
                if statuses.get(*row).copied() == Some(first::Status::Unknown) {
                    continue;
                }
                let (Some(Some(activity)), Some(sides)) = (activities.get(*row), rows.sides(*row))
                else {
                    continue;
                };
                let Some((start, end)) = Choice::interval(
                    *activity,
                    (sides.lower(), sides.upper()),
                    i128::from(*coefficient),
                ) else {
                    continue;
                };
                let (start, end) = (
                    start.map_or(least, |start| start.max(least)),
                    end.map_or(most, |end| end.min(most)),
                );
                if start > end {
                    continue;
                }
                events.push((start, 1));
                if end < most {
                    events.push((end.saturating_add(1), -1));
                }
            }
            events.sort_unstable();

            let value = i128::from(value);
            let better = |shift: i128, met: u64, best: Option<Choice>| -> bool {
                let Some(best) = best else {
                    return true;
                };
                if met != best.met {
                    return met > best.met;
                }
                let (near, held) = ((value + shift).abs(), (value + best.shift).abs());
                if near != held {
                    return match first {
                        true => near < held,
                        false => near > held,
                    };
                }
                shift < best.shift
            };
            let mut best: Option<Choice> = None;
            let mut met: i64 = 0;
            let mut at = least;
            let mut next = events.iter().peekable();
            loop {
                while let Some((shift, change)) = next.peek().copied() {
                    if *shift > at {
                        break;
                    }
                    met = met.saturating_add(*change);
                    next.next();
                }
                let end = next
                    .peek()
                    .map_or(most, |(shift, _)| (*shift - 1).min(most));
                let count = u64::try_from(met.max(0)).unwrap_or(0);
                let nearest = (-value).clamp(at, end);
                for shift in [at, end, nearest, 0_i128] {
                    if shift < at || shift > end {
                        continue;
                    }
                    if better(shift, count, best) {
                        best = Some(Choice { shift, met: count });
                    }
                }
                if end >= most {
                    break;
                }
                at = end.saturating_add(1);
            }

            best.unwrap_or(Choice { shift: 0, met: 0 })
        }

        /// Returns the inclusive integer shift interval keeping a row at `activity` with `coefficient`
        /// inside `(lower, upper)`, or `None` if no shift satisfies the row.
        pub fn interval(
            activity: i128,
            (lower, upper): (Option<i128>, Option<i128>),
            coefficient: i128,
        ) -> Option<(Option<i128>, Option<i128>)> {
            if coefficient == 0 {
                let holds = lower.is_none_or(|lower| lower <= activity)
                    && upper.is_none_or(|upper| activity <= upper);
                return holds.then_some((None, None));
            }
            let below = |side: i128| side.checked_sub(activity);
            let (low, high) = match coefficient > 0 {
                true => (
                    lower.map(|side| below(side).map(|gap| Choice::ceil(gap, coefficient))),
                    upper.map(|side| below(side).map(|gap| Choice::floor(gap, coefficient))),
                ),
                false => (
                    upper.map(|side| below(side).map(|gap| Choice::ceil(gap, coefficient))),
                    lower.map(|side| below(side).map(|gap| Choice::floor(gap, coefficient))),
                ),
            };
            // A gap that does not fit is a side out of every reach the box allows.
            let start = match low {
                Some(Some(start)) => Some(start),
                Some(None) => return None,
                None => None,
            };
            let end = match high {
                Some(Some(end)) => Some(end),
                Some(None) => return None,
                None => None,
            };
            if let (Some(start), Some(end)) = (start, end)
                && start > end
            {
                return None;
            }

            Some((start, end))
        }

        /// Returns the chosen integer shift relative to the column's current value.
        pub fn shift(self) -> i128 {
            self.shift
        }

        /// Returns the number of incident rows satisfied at this shift.
        pub fn met(self) -> u64 {
            self.met
        }

        pub(crate) fn floor(numerator: i128, denominator: i128) -> i128 {
            let quotient = numerator.div_euclid(denominator);
            // `div_euclid` rounds towards minus infinity only for a positive divisor.
            match denominator > 0 || numerator.rem_euclid(denominator) == 0 {
                true => quotient,
                false => quotient.saturating_sub(1),
            }
        }

        pub(crate) fn ceil(numerator: i128, denominator: i128) -> i128 {
            Choice::floor(numerator.saturating_neg(), denominator).saturating_neg()
        }
    }

    #[cfg(test)]
    mod tests {
        use std::sync::Arc;

        use milp_core::control::work;
        use milp_core::model::column as core_column;
        use milp_core::model::row as core_row;
        use milp_core::model::{builder, problem};
        use milp_simplex::{column, row};

        use crate::heur;
        use crate::heur::first::{self, rows, sweep};

        // A small generator of its own, so the drawn programs are the same on every run.
        struct Draw(u64);

        impl Draw {
            fn next(&mut self, below: u64) -> u64 {
                self.0 = self
                    .0
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                (self.0 >> 33) % below
            }

            fn between(&mut self, low: i64, high: i64) -> i64 {
                low + i64::try_from(self.next(u64::try_from(high - low + 1).unwrap())).unwrap()
            }
        }

        // Columns of small boxes, integer and continuous, and rows of every kind of side.
        fn program(draw: &mut Draw) -> problem::MipProblem {
            let mut built = builder::Builder::new();
            let columns: Vec<_> = (0..draw.between(2, 6))
                .map(|_| {
                    let lower = draw.between(-3, 1);
                    let upper = lower + draw.between(0, 4);
                    let kind = match draw.next(4) {
                        0 => core_column::Integrality::Continuous,
                        _ => core_column::Integrality::Integer,
                    };
                    built
                        .column(column::Bounds::new(lower, upper).unwrap(), kind)
                        .unwrap()
                })
                .collect();
            for slot in 0..draw.between(1, 6) {
                let mut terms = Vec::new();
                for column in &columns {
                    if draw.next(3) > 0 {
                        let value = draw.between(-4, 4);
                        terms.push((*column, if value == 0 { 1 } else { value }));
                    }
                }
                if terms.is_empty() {
                    continue;
                }
                let side = draw.between(-6, 6);
                let range = match draw.next(4) {
                    0 => row::Range::AtMost(side),
                    1 => row::Range::AtLeast(side),
                    2 => row::Range::Equal(side),
                    _ => row::Range::between(side, side + draw.between(0, 5)).unwrap(),
                };
                // A row nothing in the boxes can meet is refused by the builder, and left out.
                let _ = built.row(
                    terms,
                    range,
                    core_row::Origin::Model(core_row::Tag::new(u32::try_from(slot).unwrap())),
                );
            }

            built.build()
        }

        // The rows broken at a point, counted from scratch.
        fn recount(rows: &rows::Rows, values: &[i64]) -> u64 {
            (0..rows.len())
                .filter(|row| rows.status(*row, rows.activity(*row, values)) != first::Status::Met)
                .count() as u64
        }

        // After every move the kept count equals a recount from scratch, and the move took the column to
        // a value with the fewest broken rows over its whole box.
        #[test]
        fn every_move_keeps_the_count_and_takes_the_fewest() {
            let mut draw = Draw(144);
            for _ in 0..400 {
                let problem = program(&mut draw);
                let rows = Arc::new(rows::Rows::new(
                    &problem,
                    &milp_core::space::hold::Caps::default(),
                    &[],
                ));
                let mut sweep = sweep::Sweep::new(
                    Arc::clone(&rows),
                    heur::Id::new(0),
                    (5, u64::MAX),
                    (work::Units::new(1), work::Weights::default()),
                );
                // Read the activities a few rows at a time, then visit each column twice over.
                while sweep.begin(3) > 0 {}
                assert_eq!(sweep.broken(), recount(&rows, sweep.values()));
                for column in (0..rows.boxes().len()).chain(0..rows.boxes().len()) {
                    let before: Vec<i64> = sweep.values().to_vec();
                    let (lower, upper) = *rows.boxes().get(column).unwrap();
                    let best = (lower..=upper)
                        .map(|value| {
                            let mut moved = before.clone();
                            *moved.get_mut(column).unwrap() = value;
                            recount(&rows, &moved)
                        })
                        .min()
                        .unwrap();
                    sweep.visit(column);
                    assert_eq!(sweep.broken(), recount(&rows, sweep.values()));
                    assert_eq!(sweep.broken(), best);
                    let value = *sweep.values().get(column).unwrap();
                    assert!(lower <= value && value <= upper);
                }
            }
        }

        // A row whose sum leaves the exact range is never counted met. The problem's own rows cannot
        // leave it (the builder refuses such a row), so the row is a held limit's.
        #[test]
        fn a_row_past_the_exact_range_is_broken() {
            let mut built = builder::Builder::new();
            let limit = column::Bounds::LIMIT;
            let wide = column::Bounds::new(-limit, limit).unwrap();
            let columns: Vec<_> = (0..2_100)
                .map(|_| {
                    built
                        .column(wide, core_column::Integrality::Integer)
                        .unwrap()
                })
                .collect();
            let problem = built.build();
            let held = crate::heur::first::Limit::new(
                columns.iter().map(|column| (*column, i64::MAX)).collect(),
                0,
            );
            let rows = rows::Rows::new(&problem, &milp_core::space::hold::Caps::default(), &[held]);
            let at = vec![limit; 2_100];

            assert_eq!(rows.activity(0, &at), None);
            assert_eq!(rows.status(0, None), first::Status::Unknown);
            assert_eq!(recount(&rows, &at), 1);
        }

        // A held cap below a column's lower bound empties its box: the rows say so, and neither the
        // sweep's start nor a move panics on it; the move leaves the column where it is.
        #[test]
        fn a_cap_below_the_lower_bound_empties_the_box() {
            let mut built = builder::Builder::new();
            let column = built
                .column(
                    column::Bounds::new(2, 5).unwrap(),
                    core_column::Integrality::Integer,
                )
                .unwrap();
            built
                .row(
                    vec![(column, 1)],
                    row::Range::AtMost(4),
                    core_row::Origin::Model(core_row::Tag::new(0)),
                )
                .unwrap();
            let problem = built.build();
            let rows = Arc::new(rows::Rows::new(
                &problem,
                &milp_core::space::hold::Caps::new(Vec::new(), vec![(column, 1)]),
                &[],
            ));

            assert!(rows.emptied());
            let sweep = sweep::Sweep::new(
                Arc::clone(&rows),
                heur::Id::new(0),
                (1, u64::MAX),
                (work::Units::new(1), work::Weights::default()),
            );
            assert_eq!(sweep.values(), &[2]);
            let activities = vec![Some(2_i128)];
            let statuses = vec![first::Status::Met];
            let choice = sweep::Choice::of(&rows, 0, 2, (2, 1), (&activities, &statuses), true);
            assert_eq!((choice.shift(), choice.met()), (0, 0));
        }
    }
}

use std::sync::Arc;

use milp_core::control::{self, job, work};
use milp_core::lp::propagation::activity;
use milp_core::model::{column, level, problem, ratio, row};
use milp_core::space::point;
use milp_simplex::row as engine_row;

use crate::heur::construction::descent::reading;
use crate::heur::{self, candidate, construction};

/// Level problem paired with held-level row/column caps and level objective costs shared across
/// propagating first-point stages.
#[derive(Clone, Debug)]
pub struct Capped {
    problem: Arc<problem::MipProblem>,
    base: Arc<problem::MipProblem>,
    level: level::Id,
    rows: Vec<(row::Id, i128)>,
    columns: Vec<(column::Id, i128)>,
    costs: Vec<i64>,
}

/// Child sub-solve trigger and work cap policy for lock-guided fixing.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Child {
    /// Minimum fraction of integer columns that must be fixed before launching a child sub-solve.
    pub share: ratio::Ratio,
    /// Work units allocated per nonzero entry of the child problem.
    pub readings: u64,
    /// Minimum work cap for a child sub-solve.
    pub floor: work::Units,
    /// Maximum work cap for a child sub-solve.
    pub ceiling: work::Units,
}

/// Resumable first-point [`heur::Heuristic`] adapter running [`construction::Construction`]
/// over a [`Capped`] problem within a work cap and optional job pace.
#[derive(Clone, Debug)]
pub struct Constructed {
    capped: Arc<Capped>,
    id: heur::Id,
    cap: work::Units,
    weights: work::Weights,
    job: Option<job::Job>,
    grain: work::Grain,
}

/// Box-endpoint starting point family tried by [`boxes::Boxes`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Kind {
    /// Every column clamped to zero inside its bounds.
    Zero,
    /// Every column at its lower bound.
    Lower,
    /// Every column at its upper bound.
    Upper,
    /// Every column at the bound preferred by the level's objective cost.
    Cost,
    /// Every column at the bound with zero constraint locks (breaking ties by cost).
    Lock,
}

/// Explicit linear upper-bound limit representing a held level whose objective has no model row.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Limit {
    terms: Vec<(column::Id, i64)>,
    upper: i128,
}

/// Configuration for [`fixing::Fixing`]: backtrack cap, narrowing mode, tie-breaking, and optional
/// child sub-solve handoff.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Rules {
    /// Maximum backtracks permitted during lock-guided fixing.
    pub backtracks: u64,
    /// Propagation narrowing mode applied after each column fixing.
    pub narrowing: construction::Narrowing,
    /// Tie-breaking rule between a column's lower and upper bounds.
    pub ties: Ties,
    /// Optional child sub-solve policy invoked on a sufficiently fixed dead end.
    pub child: Option<Child>,
}

/// Exact `i128` two-sided row interval with either endpoint optionally open.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Sides {
    lower: Option<i128>,
    upper: Option<i128>,
}

/// Feasibility classification of one row at an integer assignment.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Status {
    /// Exact activity lies within the row's sides.
    Met,
    /// Exact activity lies strictly outside the row's sides.
    Broken,
    /// Activity overflowed `i128` and is treated conservatively as broken.
    Unknown,
}

/// Tie-breaking rule between a column's lower and upper bounds in [`fixing::Fixing`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Ties {
    /// Break nonzero equal lock counts toward the lower bound; use objective cost only when both
    /// counts are zero.
    Bounds,
    /// Break every equal lock-count tie by the level's objective cost.
    Objective,
}

/// Propagation dive ordering strategy used by [`dive::Dive`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Variant {
    /// Fix each column at its dynamically preferred lock side.
    Locks,
    /// Fix in construction cost order at each column's cost-preferred bound.
    Objective,
    /// Fix columns appearing in the most open rows first.
    Constrained,
    /// Run construction's raise pass followed by cost-ordered fixing.
    Raised,
}

impl Capped {
    /// Builds a capped first-point problem from `problem` (including any synthetic held-level
    /// rows), the underlying `base` problem, active `level`, and `(rows, columns)` upper limits.
    pub fn new(
        problem: Arc<problem::MipProblem>,
        base: Arc<problem::MipProblem>,
        level: level::Id,
        (rows, columns): (Vec<(row::Id, i128)>, Vec<(column::Id, i128)>),
    ) -> Capped {
        let terms = base
            .objectives()
            .level(level)
            .and_then(|listed| base.objectives().objective(listed.objective()))
            .map_or(&[][..], |objective| objective.terms());
        let costs = terms.iter().fold(
            vec![0_i64; base.columns().len()],
            |mut costs, (column, cost)| {
                if let Some(entry) = costs.get_mut(column.slot()) {
                    *entry = *cost;
                }
                costs
            },
        );

        Capped {
            problem,
            base,
            level,
            rows,
            columns,
            costs,
        }
    }

    /// Returns the capped problem (with any synthetic held-level rows appended).
    pub fn problem(&self) -> &problem::MipProblem {
        &self.problem
    }

    /// Returns the base problem over which candidate points and child solves are expressed.
    pub fn base(&self) -> &problem::MipProblem {
        &self.base
    }

    /// Returns the active objective level identifier.
    pub fn level(&self) -> level::Id {
        self.level
    }

    /// Returns the per-column objective coefficients for the active level.
    pub fn costs(&self) -> &[i64] {
        &self.costs
    }

    /// Returns the `(row_caps, column_caps)` upper limits in force.
    pub fn caps(&self) -> (&[(row::Id, i128)], &[(column::Id, i128)]) {
        (&self.rows, &self.columns)
    }

    /// Creates fresh propagation activities over the capped problem with all rows queued.
    pub fn activities(&self) -> activity::Activities<'_> {
        activity::Activities::new(&self.problem, &self.rows, &self.columns)
    }

    /// Returns all integer column identifiers in canonical column order.
    pub fn integers(&self) -> Vec<column::Id> {
        self.problem
            .columns()
            .iter()
            .filter(|(_, listed)| listed.integrality() == column::Integrality::Integer)
            .map(|(id, _)| id)
            .collect()
    }

    /// Returns total matrix nonzero entries across all rows of the capped problem.
    pub fn nonzeros(&self) -> u64 {
        self.problem
            .rows()
            .iter()
            .map(|(_, row)| u64::try_from(row.terms().len()).unwrap_or(u64::MAX))
            .fold(0, u64::saturating_add)
    }

    /// Converts a work-unit `cap` into the number of entry reads afforded at `weights`.
    pub fn reading(cap: work::Units, weights: work::Weights) -> u64 {
        cap.get()
            .saturating_mul(64)
            .checked_div(u64::from(weights.polish_per_64))
            .unwrap_or(u64::MAX)
    }

    /// Extracts a candidate from `activities` once every integer column is fixed to a single `i64`
    /// value, returning `Complete` when all rows are met or `Integral` otherwise.
    pub fn candidate(&self, activities: &activity::Activities<'_>) -> Option<candidate::Candidate> {
        let values = self
            .problem
            .columns()
            .iter()
            .map(|(id, listed)| {
                let (lower, upper) = activities.range(id)?;
                if listed.integrality() == column::Integrality::Integer && lower < upper {
                    return None;
                }
                i64::try_from(lower).ok()
            })
            .collect::<Option<Vec<i64>>>()?;
        let point = point::Point::new(values);

        Some(match activities.unmet() {
            0 => candidate::Candidate::Complete(point),
            _ => candidate::Candidate::Integral(point),
        })
    }

    /// Returns the slice of propagation dive [`Variant`]s eligible for this problem given the
    /// continuous-column `skip` threshold.
    pub fn dives(&self, skip: ratio::Ratio) -> &'static [Variant] {
        let columns = u64::try_from(self.problem.columns().len()).unwrap_or(u64::MAX);
        let integers = u64::try_from(self.integers().len()).unwrap_or(u64::MAX);
        let continuous = u128::from(columns.saturating_sub(integers));
        let columns = u128::from(columns);
        let above = |numerator: u32, denominator: u32| {
            continuous.saturating_mul(u128::from(denominator))
                > columns.saturating_mul(u128::from(numerator))
        };
        if columns == 0 || above(skip.numerator(), skip.denominator().get()) {
            return &[];
        }
        match above(1, 100) {
            true => &Variant::PROPAGATED,
            false => &Variant::ALL,
        }
    }

    // Fresh activities as `activities` gives them, built through the reading, which meters and
    // checks the build row by row; none once the job stops during it.
    pub(crate) fn activities_read(
        &self,
        reading: &mut reading::Reading,
    ) -> Option<activity::Activities<'_>> {
        reading.built(&self.problem, (&self.rows, &self.columns))
    }
}

impl Child {
    /// Computes the clamped child sub-solve work cap for a problem with `nonzeros` entries.
    pub fn cap(&self, nonzeros: u64) -> work::Units {
        work::Units::new(
            nonzeros
                .saturating_mul(self.readings)
                .clamp(self.floor.get(), self.ceiling.get().max(self.floor.get())),
        )
    }
}

impl Constructed {
    /// Creates a first-point construction heuristic over `capped` with identifier `id`, work
    /// `(cap, weights)`, and optional cancellation `(job, grain)`.
    pub fn new(
        capped: Arc<Capped>,
        id: heur::Id,
        (cap, weights): (work::Units, work::Weights),
        (job, grain): (Option<job::Job>, work::Grain),
    ) -> Constructed {
        Constructed {
            capped,
            id,
            cap,
            weights,
            job,
            grain,
        }
    }
}

impl heur::Heuristic for Constructed {
    fn id(&self) -> heur::Id {
        self.id
    }

    fn when(&self) -> heur::Timing {
        heur::Timing::BeforeLp
    }

    fn purpose(&self) -> heur::Purpose {
        heur::Purpose::Start
    }

    fn advance(
        &mut self,
        _: &heur::View<'_>,
        meter: &mut work::Meter,
    ) -> heur::Step<Vec<candidate::Candidate>> {
        let (rows, columns) = self.capped.caps();

        construction::Construction::new(
            self.capped.base(),
            self.capped.level(),
            rows.to_vec(),
            columns.to_vec(),
        )
        .run_reading(
            self.weights,
            self.cap,
            meter,
            &mut reading::Reading::new(job::Pace::new(
                self.job.as_ref(),
                control::Point::Heuristic,
                self.grain,
            )),
        )
    }
}

impl Kind {
    /// All five box-point strategies in canonical evaluation order.
    pub const ALL: [Kind; 5] = [Kind::Zero, Kind::Lower, Kind::Upper, Kind::Cost, Kind::Lock];

    /// Returns a stable lowercase label identifying this box-point strategy.
    pub fn name(self) -> &'static str {
        match self {
            Kind::Zero => "zero",
            Kind::Lower => "lower",
            Kind::Upper => "upper",
            Kind::Cost => "cost",
            Kind::Lock => "lock",
        }
    }
}

impl Limit {
    /// Creates an explicit held-level limit requiring `sum(terms) <= upper`.
    pub fn new(terms: Vec<(column::Id, i64)>, upper: i128) -> Limit {
        Limit { terms, upper }
    }

    /// Returns the linear terms of the held objective.
    pub fn terms(&self) -> &[(column::Id, i64)] {
        &self.terms
    }

    /// Returns the exact upper bound on the linear sum.
    pub fn upper(&self) -> i128 {
        self.upper
    }
}

impl Sides {
    /// Creates a row interval with optional `lower` and `upper` bounds.
    pub fn new(lower: Option<i128>, upper: Option<i128>) -> Sides {
        Sides { lower, upper }
    }

    /// Converts a simplex row `range` into exact `i128` sides.
    pub fn of(range: engine_row::Range) -> Sides {
        match range {
            engine_row::Range::AtMost(upper) => Sides::new(None, Some(i128::from(upper))),
            engine_row::Range::AtLeast(lower) => Sides::new(Some(i128::from(lower)), None),
            engine_row::Range::Between(between) => Sides::new(
                Some(i128::from(between.lower())),
                Some(i128::from(between.upper())),
            ),
            engine_row::Range::Equal(value) => {
                Sides::new(Some(i128::from(value)), Some(i128::from(value)))
            }
        }
    }

    /// Returns the lower bound, if finite.
    pub fn lower(self) -> Option<i128> {
        self.lower
    }

    /// Returns the upper bound, if finite.
    pub fn upper(self) -> Option<i128> {
        self.upper
    }

    /// Returns these sides tightened so the upper bound is at most `upper`.
    pub fn capped(self, upper: i128) -> Sides {
        Sides {
            upper: Some(self.upper.map_or(upper, |held| held.min(upper))),
            ..self
        }
    }

    /// Returns `true` when `activity` satisfies both present sides.
    pub fn holds(self, activity: i128) -> bool {
        self.lower.is_none_or(|lower| lower <= activity)
            && self.upper.is_none_or(|upper| activity <= upper)
    }
}

impl Variant {
    /// All four propagation dive variants in canonical order.
    pub const ALL: [Variant; 4] = [
        Variant::Locks,
        Variant::Objective,
        Variant::Constrained,
        Variant::Raised,
    ];

    /// Propagation-only variants run when more than 1% of columns are continuous.
    pub const PROPAGATED: [Variant; 3] = [Variant::Locks, Variant::Objective, Variant::Constrained];

    /// Returns a stable lowercase label identifying this dive variant.
    pub fn name(self) -> &'static str {
        match self {
            Variant::Locks => "locks",
            Variant::Objective => "objective",
            Variant::Constrained => "constrained",
            Variant::Raised => "raised",
        }
    }
}
