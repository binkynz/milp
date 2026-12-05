//! Root cutting-plane loop, incremental preparation, stall tracking, and diagnostics.
//!
//! # References
//!
//! - M. Padberg, G. Rinaldi (1991). A branch-and-cut algorithm for the resolution of large-scale symmetric traveling salesman problems. SIAM Review 33(1):60-100.
//! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, Technische Universität Berlin. Published by Cuvillier, Göttingen, 2009.

pub mod preparation {
    //! Incremental grain-sized preparation of root cutting-plane separation state.

    use milp_simplex::bound;

    use crate::control::{self, job, tally, work};
    use crate::cut::separation::state;
    use crate::cut::{base, context, round, separation};
    use crate::lp::structure::{class, classified, excess};
    use crate::lp::{self, boxes, pivots, vertex};
    use crate::model::{level, problem};

    /// Inputs supplied to [`Preparation::advance`] for one incremental preparation action.
    pub struct Advance<'a, B> {
        /// Active node LP standing at the level's root optimum.
        pub lp: &'a lp::NodeLp,
        /// Pivot cap passed to the constructed [`round::Round`].
        pub cap: pivots::Pivots,
        /// Base-row recipe source.
        pub source: &'a B,
        /// Immutable cut-loop context.
        pub context: context::Context,
        /// Cumulative root work spent prior to this preparation action.
        pub rooted: work::Units,
        /// Shared row-classification cache for the level.
        pub classified: &'a mut classified::Classified,
        /// Pacing grain for job-limit checks inside structure reading.
        pub pacing: work::Grain,
        /// Optional cooperative job limit handle.
        pub job: Option<&'a job::Job>,
    }

    /// Action-stepped builder preparing a root [`round::Round`] in grain-sized increments.
    ///
    /// For [`base::Reading::Classes`] sources, classifies rows and extracts excess forms incrementally
    /// before building the root [`round::Round`] so smaller work budgets execute an exact prefix of
    /// larger ones.
    pub struct Preparation {
        level: level::Id,
        boxes: boxes::Boxes,
        point: vertex::Vertex,
        bound: bound::Safe,
        stage: Stage,
        read: u64,
        spent: work::Units,
    }

    impl Preparation {
        /// Creates a new preparation starting from the level's first root optimum and safe bound.
        pub fn new(
            level: level::Id,
            boxes: boxes::Boxes,
            point: vertex::Vertex,
            bound: bound::Safe,
        ) -> Preparation {
            Preparation {
                level,
                boxes,
                point,
                bound,
                stage: Stage::fresh(),
                read: 0,
                spent: work::Units::new(0),
            }
        }

        /// Returns cumulative deterministic work spent advancing this preparation so far.
        pub fn spent(&self) -> work::Units {
            self.spent
        }

        /// Consumes this preparation and returns its opening root dual bound.
        pub fn into_bound(self) -> bound::Safe {
            self.bound
        }

        /// Advances preparation by one grain-sized action, returning the next state, tally, and work.
        pub fn advance<B: base::BaseSource>(mut self, advance: Advance<'_, B>) -> Advanced {
            let Advance {
                lp,
                cap,
                source,
                context,
                rooted,
                classified,
                pacing,
                job,
            } = advance;
            let (grain, weights) = (context.grain().units(), context.weights());
            let pace = job::Pace::new(job, control::Point::StructurePass, pacing);
            let read = self.read;
            let charged = |to: u64| weights.separation(to).less(weights.separation(read));
            let stopped = |progress: &state::Progress| {
                let tally = progress.tally();
                let work = charged(read.saturating_add(tally.separated()))
                    .add(weights.structure(tally.counted_apart().structured()));
                (tally, work)
            };
            match source.reading() {
                base::Reading::Classes => {}
                base::Reading::Own => {
                    let mut progress = state::Progress::new(pace, read);
                    let Some(separation) = separation::Separation::new(
                        lp.formulation(),
                        self.level,
                        &self.boxes,
                        source,
                        (context, &mut progress),
                    ) else {
                        let (tally, work) = stopped(&progress);
                        self.spent = self.spent.add(work);
                        return Advanced {
                            prepared: Prepared::Going(Box::new(self)),
                            tally,
                            work,
                        };
                    };
                    let touched = separation.touched();
                    let parts = separation.parts().total();
                    let work = charged(touched).add(weights.structure(parts));
                    let prep_spent = self.spent.add(work);
                    let rooted = rooted.add(work);
                    let Preparation {
                        boxes,
                        point,
                        bound,
                        ..
                    } = self;
                    let mut round =
                        round::Round::of(lp, boxes, point, (bound, rooted), cap, separation);
                    round.seed_spent(prep_spent);
                    let tally = tally::Tally::separation(touched)
                        .add(tally::Tally::apart(tally::Apart::structure(parts)));
                    return Advanced {
                        prepared: Prepared::Ready(Box::new(round)),
                        tally,
                        work,
                    };
                }
            }
            let Preparation {
                level,
                boxes,
                point,
                bound,
                stage,
                read,
                spent,
            } = self;

            let problem = lp.formulation().problem();
            let (stage, chunk, walked, formed) =
                stage.advance(problem, &boxes, (grain, weights), classified);
            let classified_work = weights.classification(walked);
            let walking = tally::Tally::priced(tally::Priced::classification(walked))
                .add(tally::Tally::apart(tally::Apart::classification(formed)));
            match (stage, Stage::full((chunk, walked), grain, weights)) {
                (
                    Stage::Formed {
                        classes,
                        forms,
                        read: formed,
                    },
                    false,
                ) => {
                    let structure = state::Structure::new(classes, forms, formed);
                    let mut progress = state::Progress::new(pace, read);
                    let Some(separation) = separation::Separation::of(
                        lp.formulation(),
                        level,
                        &boxes,
                        source,
                        Some(structure),
                        (context, &mut progress),
                    ) else {
                        let (counted, work) = stopped(&progress);
                        let action_work = work.add(classified_work);
                        let begun = Preparation {
                            spent: spent.add(action_work),
                            ..Preparation::new(level, boxes, point, bound)
                        };
                        return Advanced {
                            prepared: Prepared::Going(Box::new(begun)),
                            tally: counted.add(walking),
                            work: action_work,
                        };
                    };
                    let touched = separation.touched();
                    let parts = separation.parts().total();
                    let work = charged(touched)
                        .add(weights.structure(parts))
                        .add(classified_work);
                    let prep_spent = spent.add(work);
                    let rooted = rooted.add(work);
                    let mut round =
                        round::Round::of(lp, boxes, point, (bound, rooted), cap, separation);
                    round.seed_spent(prep_spent);
                    let tally = tally::Tally::separation(touched.saturating_sub(read))
                        .add(walking)
                        .add(tally::Tally::apart(tally::Apart::structure(parts)));
                    Advanced {
                        prepared: Prepared::Ready(Box::new(round)),
                        tally,
                        work,
                    }
                }
                (stage, _) => {
                    let next = read.saturating_add(chunk);
                    let action_work = charged(next).add(classified_work);
                    let going = Preparation {
                        level,
                        boxes,
                        point,
                        bound,
                        stage,
                        read: next,
                        spent: spent.add(action_work),
                    };
                    let tally = tally::Tally::separation(chunk).add(walking);
                    Advanced {
                        prepared: Prepared::Going(Box::new(going)),
                        tally,
                        work: action_work,
                    }
                }
            }
        }
    }

    /// Result of one [`Preparation::advance`] action.
    pub struct Advanced {
        /// Next preparation state, either still advancing or holding the ready [`round::Round`].
        pub prepared: Prepared,
        /// Structural and separation counters recorded during the action.
        pub tally: tally::Tally,
        /// Deterministic work spent by the action.
        pub work: work::Units,
    }

    /// Outcome of one [`Preparation::advance`] action.
    pub enum Prepared {
        /// More preparation work remains before the root cut loop can start.
        Going(Box<Preparation>),
        /// Preparation finished and produced the ready [`round::Round`].
        Ready(Box<round::Round>),
    }

    enum Stage {
        Classifying {
            next: usize,
            parts: Vec<class::Classes>,
        },
        Forming {
            classes: class::Classes,
            prelude: Option<excess::Prelude>,
            next: usize,
            forms: Vec<excess::Form>,
            read: u64,
        },
        Formed {
            classes: class::Classes,
            forms: Vec<excess::Form>,
            read: u64,
        },
    }

    impl Stage {
        fn fresh() -> Stage {
            Stage::Classifying {
                next: 0,
                parts: Vec::new(),
            }
        }

        fn full((chunk, walked): (u64, u64), grain: work::Units, weights: work::Weights) -> bool {
            (chunk > 0 || walked > 0)
                && weights
                    .separation(chunk)
                    .add(weights.classification(walked))
                    >= grain
        }

        fn advance(
            self,
            problem: &problem::MipProblem,
            boxes: &boxes::Boxes,
            (grain, weights): (work::Units, work::Weights),
            classified: &mut classified::Classified,
        ) -> (Stage, u64, u64, u64) {
            let full = |chunk: u64, walked: u64| Stage::full((chunk, walked), grain, weights);
            let mut stage = self;
            let mut chunk: u64 = 0;
            let mut walked: u64 = 0;
            let mut formed: u64 = 0;
            loop {
                stage = match stage {
                    Stage::Classifying { next, mut parts } => {
                        let mut classifier = classified.reader(problem, boxes);
                        let mut at = next;
                        for (id, _) in problem.rows().iter().skip(next) {
                            if full(chunk, walked) {
                                let stage = Stage::Classifying { next: at, parts };
                                return (stage, chunk, walked, formed);
                            }
                            let part = classifier.row(id);
                            chunk = chunk.saturating_add(part.read());
                            walked = walked.saturating_add(part.read());
                            formed = part
                                .sides()
                                .iter()
                                .map(|side| side.length() as u64)
                                .fold(formed, u64::saturating_add);
                            parts.push(part);
                            at = at.saturating_add(1);
                        }
                        Stage::Forming {
                            classes: class::Classes::joined(parts),
                            prelude: None,
                            next: 0,
                            forms: Vec::new(),
                            read: 0,
                        }
                    }
                    Stage::Forming {
                        classes,
                        prelude: None,
                        next,
                        forms,
                        read,
                    } => {
                        if full(chunk, walked) {
                            let stage = Stage::Forming {
                                classes,
                                prelude: None,
                                next,
                                forms,
                                read,
                            };
                            return (stage, chunk, walked, formed);
                        }
                        let prelude = excess::Excess::new(problem, boxes).prelude();
                        chunk = chunk.saturating_add(prelude.read());
                        walked = walked.saturating_add(prelude.read());
                        Stage::Forming {
                            classes,
                            next,
                            forms,
                            read: read.saturating_add(prelude.read()),
                            prelude: Some(prelude),
                        }
                    }
                    Stage::Forming {
                        classes,
                        prelude: Some(prelude),
                        next,
                        mut forms,
                        mut read,
                    } => {
                        let excess = excess::Excess::new(problem, boxes);
                        let mut at = next;
                        for (id, row) in problem.rows().iter().skip(next) {
                            if full(chunk, walked) {
                                let stage = Stage::Forming {
                                    classes,
                                    prelude: Some(prelude),
                                    next: at,
                                    forms,
                                    read,
                                };
                                return (stage, chunk, walked, formed);
                            }
                            walked = walked.saturating_add(row.terms().len() as u64);
                            let (found, reading) = excess.row(id, &prelude);
                            chunk = chunk.saturating_add(reading);
                            read = read.saturating_add(reading);
                            formed = found
                                .iter()
                                .map(|form| form.combination().len() as u64)
                                .fold(formed, u64::saturating_add);
                            forms.extend(found);
                            at = at.saturating_add(1);
                        }
                        Stage::Formed {
                            classes,
                            forms,
                            read,
                        }
                    }
                    done @ Stage::Formed { .. } => return (done, chunk, walked, formed),
                };
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use crate::control::work;
        use crate::cut::round::preparation;

        #[test]
        fn an_action_of_rows_giving_no_form_ends_on_what_it_walked() {
            let weights = work::Weights {
                separation_per_64: 37,
                classification_per_64: 60,
                ..work::Weights::default()
            };
            let grain = work::Units::new(8_192);
            assert!(!preparation::Stage::full((0, 8_737), grain, weights));
            assert!(preparation::Stage::full((0, 8_738), grain, weights));
            assert!(!preparation::Stage::full((0, 0), grain, weights));
            assert!(!preparation::Stage::full((4_096, 6_200), grain, weights));
            assert!(preparation::Stage::full((4_096, 6_215), grain, weights));

            let unpriced = work::Weights {
                classification_per_64: 0,
                ..weights
            };
            assert!(!preparation::Stage::full((0, 1_000_000), grain, unpriced));
            assert!(!preparation::Stage::full(
                (14_168, 1_000_000),
                grain,
                unpriced
            ));
            assert!(preparation::Stage::full((14_169, 0), grain, unpriced));
        }

        #[test]
        fn preparation_tracks_spent_and_exposes_bound() {
            use milp_simplex::{outcome, row, solve};

            use crate::cut::fixture;
            use crate::model::level;

            let mixed = fixture::Mixed::new(
                vec![
                    (0, 1, crate::model::column::Integrality::Integer),
                    (0, 1, crate::model::column::Integrality::Integer),
                ],
                vec![(vec![2, 2], row::Range::AtMost(3))],
            );
            let mut lp = mixed.lp();
            let boxes = fixture::Mixed::boxes(&lp);
            let outcome::Outcome::Optimal(view) = lp
                .engine_mut()
                .solve(solve::Request {
                    budget: solve::Budget {
                        pivots: solve::Pivots::new(100),
                    },
                    cutoff: None,
                    bound: solve::Bound::Each,
                })
                .unwrap()
            else {
                panic!("feasible");
            };
            let point =
                crate::lp::vertex::Vertex::new(view.values().map(|(_, value)| value).collect());
            let bound = view.safe().unwrap().unwrap();
            let prep = preparation::Preparation::new(level::Id::new(0), boxes, point, bound);
            assert_eq!(prep.spent(), work::Units::new(0));
            assert_eq!(prep.into_bound(), bound);
        }
    }
}
pub mod standing {
    //! Cut-loop progress, stall counting, and gain-test evaluation.
    //!
    //! # References
    //!
    //! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, Technische Universität Berlin. Published by Cuvillier, Göttingen, 2009.

    use milp_simplex::bound;

    use crate::certificate::proof;
    use crate::cut::round::batch;
    use crate::cut::settings;
    use crate::lp::{objective, vertex};
    use crate::model::value;

    /// Tracks the cutting-plane loop's current optimum, bound progress, round count, and stall state.
    ///
    /// Ends the loop once consecutive stalled rounds reach the limit, the stepped grid-progress
    /// cap is exceeded, or the dual bound closes the level against an incumbent.
    #[derive(Clone, Debug, PartialEq)]
    pub struct Standing {
        first: bound::Safe,
        bound: bound::Safe,
        point: vertex::Vertex,
        rounds: u64,
        stalls: u64,
        limit: u64,
        unstepped: u64,
        steps: Option<settings::Stepped>,
    }

    impl Standing {
        const STALLS: u64 = 3;

        /// Initializes loop standing at the first LP optimum `point` and safe dual `bound`.
        pub fn new(point: vertex::Vertex, bound: bound::Safe) -> Standing {
            Standing {
                first: bound,
                bound,
                point,
                rounds: 0,
                stalls: 0,
                limit: Standing::STALLS,
                unstepped: 0,
                steps: None,
            }
        }

        /// Returns the most recently solved LP primal optimum.
        pub fn point(&self) -> &vertex::Vertex {
            &self.point
        }

        /// Returns the most recently solved exact safe dual bound.
        pub fn reached(&self) -> bound::Safe {
            self.bound
        }

        /// Returns the number of rounds whose cuts have been appended so far.
        pub fn rounds(&self) -> u64 {
            self.rounds
        }

        /// Returns the count of consecutive rounds that failed the configured gain test.
        pub fn stalls(&self) -> u64 {
            self.stalls
        }

        /// Increments the completed round counter by one.
        pub fn counted(&mut self) {
            self.rounds += 1;
        }

        /// Returns whether the current proven bound meets or exceeds incumbent `value`.
        pub fn closed(
            &self,
            objective: &objective::Objective,
            value: Option<value::Value>,
        ) -> bool {
            match (objective.bound(&self.bound), value) {
                (Some(bound), Some(value)) => bound >= value,
                _ => false,
            }
        }

        /// Returns whether any stopping rule (stalls, stepped limit, or closure) has fired.
        pub fn ended(&self, objective: &objective::Objective, value: Option<value::Value>) -> bool {
            self.stalls >= self.limit || self.steps_ran_out() || self.closed(objective, value)
        }

        /// Computes the proven level bound on `objective`'s grid from the last solved dual bound.
        pub fn bound(&self, objective: &objective::Objective) -> Option<value::Value> {
            objective.bound(&self.bound)
        }

        pub(crate) fn stalling(self, limit: u64) -> Standing {
            Standing {
                limit: limit.max(1),
                ..self
            }
        }

        pub(crate) fn solved(
            &mut self,
            objective: &objective::Objective,
            point: vertex::Vertex,
            bound: bound::Safe,
            weighing: &Weighing,
            gain: settings::Gain,
        ) {
            let float = self.gains(objective, &bound, weighing);
            let progress = match gain {
                settings::Gain::Float => float,
                settings::Gain::Grid => self
                    .gains_on_grid(objective, &bound, weighing)
                    .unwrap_or(float),
                settings::Gain::Scaled(shift) => self
                    .gains_scaled(&bound, objective.offset(), weighing, shift)
                    .unwrap_or(float),
                settings::Gain::Stepped(_) => float,
            };
            if let settings::Gain::Stepped(steps) = gain {
                let gap = weighing
                    .value()
                    .zip(Standing::on_grid(objective, &self.bound))
                    .zip(objective.grid())
                    .and_then(|((value, was), grid)| value.saturating_sub(was).checked_div(grid));
                let counted = steps.counts(gap)
                    && !self.steps_on_grid(objective, &bound).unwrap_or(float)
                    && !self.steps_next(objective, &bound);
                self.unstepped = match counted {
                    true => self.unstepped.saturating_add(1),
                    false => 0,
                };
                self.steps = Some(steps);
            }

            self.stalls = match progress {
                true => 0,
                false => self.stalls + 1,
            };
            self.point = point;
            self.bound = bound;
        }

        pub(crate) fn gains(
            &self,
            objective: &objective::Objective,
            bound: &bound::Safe,
            weighing: &Weighing,
        ) -> bool {
            let (was, next) = (
                self.bound.value().approximate(),
                bound.value().approximate(),
            );

            next - was >= weighing.share().ratio() * self.reference(objective, weighing)
        }

        pub(crate) fn gains_on_grid(
            &self,
            objective: &objective::Objective,
            bound: &bound::Safe,
            weighing: &Weighing,
        ) -> Option<bool> {
            let was = Standing::on_grid(objective, &self.bound)?;
            let rise = Standing::on_grid(objective, bound)?.checked_sub(was)?;
            let size = || {
                was.checked_sub(objective.offset())?
                    .checked_abs()
                    .map(|size| size.max(1))
            };
            let reference = match (weighing.value(), weighing.reference()) {
                (Some(value), _) => value.checked_sub(was)?,
                (None, settings::Reference::Size) => size()?,
                (None, settings::Reference::Cumulative) => was
                    .checked_sub(Standing::on_grid(objective, &self.first)?)?
                    .max(1),
                (None, settings::Reference::Proven) => match weighing.proven() {
                    Some(proven) if proven > was => proven.checked_sub(was)?,
                    _ => size()?,
                },
            };

            weighing.share().reached(rise, reference)
        }

        pub(crate) fn gains_scaled(
            &self,
            bound: &bound::Safe,
            offset: i128,
            weighing: &Weighing,
            shift: settings::Shift,
        ) -> Option<bool> {
            let unit = 2_i128.checked_pow(shift.get())?;
            let was = self.bound.value().ceil_scaled(shift.get())?;
            let rise = bound.value().ceil_scaled(shift.get())?.checked_sub(was)?;
            let scaled = |value: i128| value.checked_sub(offset)?.checked_mul(unit);
            let size = || was.checked_abs().map(|size| size.max(unit));
            let reference = match (weighing.value(), weighing.reference()) {
                (Some(value), _) => scaled(value)?.checked_sub(was)?,
                (None, settings::Reference::Size) => size()?,
                (None, settings::Reference::Cumulative) => {
                    let first = self.first.value().ceil_scaled(shift.get())?;
                    was.checked_sub(first)?.max(unit)
                }
                (None, settings::Reference::Proven) => match weighing.proven().and_then(scaled) {
                    Some(proven) if proven > was => proven.checked_sub(was)?,
                    _ => size()?,
                },
            };

            weighing.share().reached(rise, reference)
        }

        pub(crate) fn steps_on_grid(
            &self,
            objective: &objective::Objective,
            bound: &bound::Safe,
        ) -> Option<bool> {
            Some(Standing::on_grid(objective, bound)? > Standing::on_grid(objective, &self.bound)?)
        }

        pub(crate) fn steps_next(
            &self,
            objective: &objective::Objective,
            bound: &bound::Safe,
        ) -> bool {
            let (was, now) = (
                self.bound.value().approximate(),
                bound.value().approximate(),
            );
            let Some(grid) = objective.grid().map(|grid| grid as f64) else {
                return false;
            };
            let offset = objective.offset() as f64;
            let step = |value: f64| ((value + offset) / grid).ceil();

            now > was && step(now + (now - was) * settings::Stepped::AHEAD) > step(now)
        }

        pub(crate) fn reference(
            &self,
            objective: &objective::Objective,
            weighing: &Weighing,
        ) -> f64 {
            let was = self.bound.value().approximate();
            let offset = objective.offset() as f64;

            match (weighing.value(), weighing.reference()) {
                (Some(value), _) => (value as f64 - offset - was).max(0.0),
                (None, settings::Reference::Size) => was.abs().max(1.0),
                (None, settings::Reference::Cumulative) => {
                    (was - self.first.value().approximate()).max(1.0)
                }
                (None, settings::Reference::Proven) => match weighing.proven() {
                    Some(proven) if proven as f64 - offset > was => proven as f64 - offset - was,
                    _ => was.abs().max(1.0),
                },
            }
        }

        pub(crate) fn course(
            &self,
            objective: &objective::Objective,
            value: Option<value::Value>,
        ) -> Option<batch::Ending> {
            match (
                self.closed(objective, value),
                self.stalls >= self.limit,
                self.steps_ran_out(),
            ) {
                (true, _, _) => Some(batch::Ending::Closed),
                (false, true, _) => Some(batch::Ending::Stalled),
                (false, false, true) => Some(batch::Ending::Unstepped),
                (false, false, false) => None,
            }
        }

        fn steps_ran_out(&self) -> bool {
            self.steps
                .is_some_and(|steps| self.unstepped >= steps.rounds())
        }

        fn on_grid(objective: &objective::Objective, bound: &bound::Safe) -> Option<i128> {
            objective.bound(bound).and_then(value::Value::integral)
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) struct Weighing {
        share: settings::Share,
        reference: settings::Reference,
        value: Option<i128>,
        proven: Option<i128>,
    }

    impl Weighing {
        pub(crate) fn new(
            settings: &settings::Settings,
            value: Option<value::Value>,
            proven: Option<proof::Proven>,
        ) -> Weighing {
            Weighing {
                share: settings.share,
                reference: settings.reference,
                value: value.and_then(value::Value::integral),
                proven: match proven {
                    Some(proof::Proven::Bound(bound)) => bound.integral(),
                    Some(proof::Proven::Infeasible) | None => None,
                },
            }
        }

        pub(crate) fn share(&self) -> settings::Share {
            self.share
        }

        pub(crate) fn reference(&self) -> settings::Reference {
            self.reference
        }

        pub(crate) fn value(&self) -> Option<i128> {
            self.value
        }

        pub(crate) fn proven(&self) -> Option<i128> {
            self.proven
        }
    }

    #[cfg(test)]
    mod tests {
        use milp_simplex::{bound, outcome, row, solve};

        use crate::certificate::proof;
        use crate::cut::round::{batch, standing};
        use crate::cut::{fixture, settings};
        use crate::lp::{objective, vertex};
        use crate::model::{column, level, value};

        // The optimum of min x over 0 ≤ x ≤ 400 with 4x ≥ `quarters`: the bound `quarters` / 4, exact.
        fn at(quarters: i64) -> (vertex::Vertex, bound::Safe, objective::Objective) {
            let mixed = fixture::Mixed::new(
                vec![(0, 400, column::Integrality::Continuous)],
                vec![(vec![4], row::Range::AtLeast(quarters))],
            );
            let mut lp = mixed.lp();
            let request = solve::Request {
                budget: solve::Budget {
                    pivots: solve::Pivots::new(100),
                },
                cutoff: None,
                bound: solve::Bound::Each,
            };
            let outcome::Outcome::Optimal(view) = lp.engine_mut().solve(request).unwrap() else {
                panic!("the program is feasible");
            };
            let point = vertex::Vertex::new(view.values().map(|(_, value)| value).collect());
            let bound = view.safe().unwrap().unwrap();
            let objective = lp
                .formulation()
                .objective(level::Id::new(0))
                .unwrap()
                .clone();

            (point, bound, objective)
        }

        fn weighed(
            share: settings::Share,
            reference: settings::Reference,
            value: Option<i128>,
            proven: Option<i128>,
        ) -> standing::Weighing {
            let settings = crate::cut::settings::Settings {
                share,
                reference,
                ..crate::cut::settings::Settings::default()
            };

            standing::Weighing::new(
                &settings,
                value.map(value::Value::from),
                proven.map(|proven| proof::Proven::Bound(value::Value::from(proven))),
            )
        }

        // A rise from a quarter to three quarters is no rise on the level's grid of one, but is on a grid
        // two halvings finer, and in floating point; a grid too fine for the integers gives no answer.
        #[test]
        fn a_rise_below_one_unit_counts_on_a_finer_grid() {
            let (point, quarter, objective) = at(1);
            let (_, three, _) = at(3);
            let standing = standing::Standing::new(point, quarter);
            let weighing = weighed(
                settings::Share::default(),
                settings::Reference::Size,
                None,
                None,
            );

            assert!(standing.gains(&objective, &three, &weighing));
            assert_eq!(
                standing.gains_on_grid(&objective, &three, &weighing),
                Some(false)
            );
            for shift in [1, 2, 10] {
                let shift = settings::Shift::from(shift);
                assert_eq!(
                    standing.gains_scaled(&three, objective.offset(), &weighing, shift),
                    Some(true)
                );
            }
            assert_eq!(
                standing.gains_scaled(&three, 0, &weighing, settings::Shift::from(0)),
                Some(false)
            );
            assert_eq!(
                standing.gains_scaled(&three, 0, &weighing, settings::Shift::from(127)),
                None
            );
        }

        // From a first bound of 10 to 100, a rise to 101 is a ninetieth of what the loop raised and a
        // hundredth of the bound's size: a ninetieth's share reached against the cumulative gain, against
        // a proven bound of 190 and against an incumbent of 190, on every test, and not against the size,
        // nor against a proven bound below the loop's, which falls back to the size.
        #[test]
        fn the_reference_without_an_incumbent_is_the_settings() {
            let (point, first, objective) = at(40);
            let (next, hundred, _) = at(400);
            let (_, raised, _) = at(404);
            let mut standing = standing::Standing::new(point, first);
            let plain = weighed(
                settings::Share::default(),
                settings::Reference::Size,
                None,
                None,
            );
            standing.solved(
                &objective,
                next,
                hundred,
                &plain,
                crate::cut::settings::Gain::Float,
            );
            let ninetieth = settings::Share::new(1, 90).unwrap();
            let cases = [
                (settings::Reference::Size, None, None, false),
                (settings::Reference::Cumulative, None, None, true),
                (settings::Reference::Proven, None, Some(190), true),
                (settings::Reference::Proven, None, Some(50), false),
                (settings::Reference::Size, Some(190), None, true),
                (settings::Reference::Cumulative, Some(1_000), None, false),
            ];

            for (reference, value, proven, gains) in cases {
                let weighing = weighed(ninetieth, reference, value, proven);
                let case = format!("{reference:?} {value:?} {proven:?}");
                assert_eq!(
                    standing.gains(&objective, &raised, &weighing),
                    gains,
                    "{case}"
                );
                assert_eq!(
                    standing.gains_on_grid(&objective, &raised, &weighing),
                    Some(gains),
                    "{case}"
                );
                assert_eq!(
                    standing.gains_scaled(&raised, 0, &weighing, settings::Shift::from(1)),
                    Some(gains),
                    "{case}"
                );
            }
            let larger = weighed(
                settings::Share::new(1, 50).unwrap(),
                settings::Reference::Size,
                None,
                None,
            );
            let smaller = weighed(
                settings::Share::new(1, 200).unwrap(),
                settings::Reference::Size,
                None,
                None,
            );
            assert!(!standing.gains(&objective, &raised, &larger));
            assert!(standing.gains(&objective, &raised, &smaller));
        }

        // From a quarter, a round to a half raises the proven bound by no step of the grid and two more
        // rounds of its rise would reach none either, so the stepped test counts it and ends the loop
        // after one such round; to three quarters two more of its rise would reach the next step, and to
        // five quarters it is one, so neither counts. With an incumbent nearer than the test's width the
        // round does not count either, and from that width on it does. Under every other test the loop
        // runs on, as without the count, and a limit of two ends it after a second round at a half.
        #[test]
        fn the_stepped_test_ends_on_a_round_without_a_step_far_from_the_incumbent() {
            let (point, quarter, objective) = at(1);
            let plain = weighed(
                settings::Share::default(),
                settings::Reference::Size,
                None,
                None,
            );
            let stepped =
                |rounds, wide| settings::Gain::Stepped(settings::Stepped::new(rounds, wide));
            let after = |quarters: i64, weighing: &standing::Weighing, gain: settings::Gain| {
                let (next, bound, _) = at(quarters);
                let mut standing = standing::Standing::new(point.clone(), quarter);
                standing.solved(&objective, next, bound, weighing, gain);
                standing
            };

            for (quarters, ended) in [(2, true), (3, false), (5, false)] {
                let standing = after(quarters, &plain, stepped(1, 0));
                assert_eq!(standing.ended(&objective, None), ended, "{quarters}");
                assert_eq!(
                    standing.course(&objective, None),
                    ended.then_some(batch::Ending::Unstepped),
                    "{quarters}"
                );
                assert!(!after(quarters, &plain, stepped(2, 0)).ended(&objective, None));
            }
            for (value, wide, ended) in
                [(3, 16, false), (3, 2, true), (3, 3, false), (40, 16, true)]
            {
                let weighing = weighed(
                    settings::Share::default(),
                    settings::Reference::Size,
                    Some(value),
                    None,
                );
                assert_eq!(
                    after(2, &weighing, stepped(1, wide))
                        .ended(&objective, Some(value::Value::from(value))),
                    ended,
                    "{value} {wide}"
                );
            }
            for gain in [
                settings::Gain::Float,
                settings::Gain::Grid,
                settings::Gain::Scaled(settings::Shift::from(0)),
            ] {
                assert!(!after(2, &plain, gain).ended(&objective, None), "{gain:?}");
            }
            let mut twice = after(2, &plain, stepped(2, 0));
            let (next, bound, _) = at(2);
            twice.solved(&objective, next, bound, &plain, stepped(2, 0));
            assert_eq!(
                twice.course(&objective, None),
                Some(batch::Ending::Unstepped)
            );
        }
    }
}

pub(crate) mod batch {
    //! Commit, deactivate, and end a round's cut batch over the node LP, pool, and local store in one module, because every round settlement and scope transition shares them.

    use crate::control::{self, work};
    use crate::cut::gomory::settings as gomory_settings;
    use crate::cut::pool::{purging, row};
    use crate::cut::settings::purge;
    use crate::cut::{local, pool, round, scheduler, separation, settings, stating};
    use crate::lp::{self, boxes, objective};
    use crate::space::{record, shared, validity};
    use crate::{cut, invariant};

    pub(crate) struct Entering {
        pub(crate) row: cut::RowRef,
        pub(crate) validity: validity::Validity,
        pub(crate) freeable: row::Freeable,
        pub(crate) cut: cut::Cut,
    }

    pub(crate) struct Batch<'a> {
        lp: &'a mut lp::NodeLp,
        pool: &'a mut pool::CutPool,
        local: Option<&'a mut local::Local>,
    }

    impl<'a> Batch<'a> {
        pub(crate) fn new(
            lp: &'a mut lp::NodeLp,
            pool: &'a mut pool::CutPool,
            local: Option<&'a mut local::Local>,
        ) -> Batch<'a> {
            Batch { lp, pool, local }
        }

        pub(crate) fn deactivate(
            self,
            list: &[cut::PoolRef],
            purge: purge::Purge,
        ) -> Result<usize, invariant::Error> {
            let list = purging::Purging::new(self.pool).purgeable(self.lp, list);
            if list.is_empty() {
                return Ok(0);
            }
            let rows: Vec<cut::RowRef> = list.iter().copied().map(cut::RowRef::Pool).collect();
            self.lp.deactivate(&rows)?;
            purging::Purging::new(self.pool).deactivated(&list, purge.start);

            Ok(list.len())
        }

        pub(crate) fn back(
            self,
            records: Vec<(cut::RowRef, cut::Cut)>,
        ) -> Result<Vec<Entering>, invariant::Error> {
            let at = || invariant::Error::new(&"cut::round::batch");
            let parked = |record: &cut::RowRef| match record {
                cut::RowRef::Pool(record) => self.pool.life(*record) == Some(row::Life::Parked),
                cut::RowRef::Local(_) => self.lp.is_deactivated(*record),
                cut::RowRef::Conflict(_) => false,
            };
            let (back, records): (Vec<_>, Vec<_>) =
                records.into_iter().partition(|(record, _)| parked(record));
            let back: Vec<(cut::RowRef, validity::Validity)> = back
                .into_iter()
                .map(|(record, cut)| Some((record, cut.proof().validity()?)))
                .collect::<Option<Vec<_>>>()
                .ok_or_else(at)?;
            let rows: Vec<cut::RowRef> = back.iter().map(|(record, _)| *record).collect();
            self.lp.reactivate(&rows)?;
            let Batch { lp, pool, local } = self;
            let mut local = local;
            for (record, validity) in &back {
                match record {
                    cut::RowRef::Pool(record) => pool.reactivated(*record),
                    cut::RowRef::Local(_) => lp.rescope(*record, *validity),
                    cut::RowRef::Conflict(_) => {}
                }
            }

            let mut entering = Vec::with_capacity(records.len());
            for (record, cut) in records {
                let validity = match record {
                    cut::RowRef::Pool(at) => pool.row(at).map(|row| row.validity()),
                    cut::RowRef::Local(_) => cut.proof().validity(),
                    cut::RowRef::Conflict(_) => None,
                };
                let validity = validity.ok_or_else(at)?;
                let freeable = match lp.formulation().freeable(cut.terms()) {
                    true => row::Freeable::Yes,
                    false => row::Freeable::No,
                };
                match (record, freeable, local.as_deref_mut()) {
                    (cut::RowRef::Local(_), _, None) => return Err(at()),
                    (cut::RowRef::Local(row), row::Freeable::No, Some(store)) => {
                        store.refuse(row);
                    }
                    _ => entering.push(Entering {
                        row: record,
                        validity,
                        freeable,
                        cut,
                    }),
                }
            }

            Ok(entering)
        }
    }

    impl round::Round {
        pub(crate) fn step<S: shared::Shared>(
            &mut self,
            step: round::Step<'_, S>,
        ) -> Result<(round::Advanced, round::Taken), invariant::Error> {
            let purge = step.context.settings().purge;
            purging::Purging::new(step.pool).left(&step.lp.take_left(), purge);
            let midway = self.cursor.stage.midway();
            let stage = std::mem::replace(&mut self.cursor.stage, round::Stage::fresh());
            let work_capped = self.spec.place == Place::Root
                && step.context.settings().work_cap.exceeded(
                    self.cursor.prepared.add(self.cursor.spent),
                    self.spec.lp_rooted,
                );
            if midway && work_capped && matches!(stage, round::Stage::Separating { .. }) {
                self.tableau.pass = None;
                self.output.ledger.close();
                self.tableau.gate.close();
                return Ok((
                    self.end(
                        step.lp,
                        step.pool,
                        step.objective,
                        step.shared,
                        Ending::WorkCap,
                        step.context.settings(),
                    )?,
                    round::Taken::seen(work::Units::new(0)),
                ));
            }
            if !midway {
                let value = step.shared.value();
                let marginal_stalled = self.cursor.scheduler.should_stop();
                let course = self.cursor.standing.ended(step.objective, value) || marginal_stalled;
                let fired = step.context.net().fired();
                let ends = fired
                    || work_capped
                    || self.cursor.standing.closed(step.objective, value)
                    || (course
                        && !self
                            .tableau
                            .gate
                            .stall(step.context.gomory().room, step.context.families()));
                if ends {
                    let none = round::Taken::seen(work::Units::new(0));
                    let ending = match (fired, work_capped) {
                        (true, _) => Ending::Fired,
                        (false, true) => Ending::WorkCap,
                        (false, false) => self
                            .cursor
                            .standing
                            .course(step.objective, value)
                            .unwrap_or(Ending::Stalled),
                    };
                    return Ok((
                        self.end(
                            step.lp,
                            step.pool,
                            step.objective,
                            step.shared,
                            ending,
                            step.context.settings(),
                        )?,
                        none,
                    ));
                }
                self.output.ledger.open(self.cursor.standing.rounds());
                self.tableau.gate.open(
                    step.context.gomory().room,
                    (self.spec.rooted, self.cursor.spent),
                    step.context.grain().units(),
                    round::Round::estimate(step.lp, step.context, self.tableau.gate),
                );
            }

            let span = self.output.ledger.span();
            let before = step.lp.counters();
            let lp = step.lp;
            let pool = step.pool;
            let local = step.local;
            let objective = step.objective;
            let chunk = step.chunk;
            let shared = step.shared;
            let context = step.context;
            let (advanced, taken) = span.in_scope(|| match stage {
                round::Stage::Separating { found, next } => self.separate(
                    round::Step {
                        lp,
                        pool,
                        local,
                        objective,
                        chunk,
                        shared,
                        context,
                    },
                    found,
                    next,
                ),
                round::Stage::Resolving { pivots } => self
                    .resolve(
                        round::Step {
                            lp,
                            pool,
                            local,
                            objective,
                            chunk,
                            shared,
                            context,
                        },
                        pivots,
                    )
                    .map(|(advanced, work)| (advanced, round::Taken::seen(work))),
                round::Stage::Trying { pivots } => self
                    .trying(
                        round::Step {
                            lp,
                            pool,
                            local,
                            objective,
                            chunk,
                            shared,
                            context,
                        },
                        pivots,
                    )
                    .map(|(advanced, work)| {
                        let gomory = context.gomory();
                        match gomory.aside.sets_aside(gomory.limit.apart(gomory.progress)) {
                            true => (advanced, round::Taken::aside(work)),
                            false => (advanced, round::Taken::seen(work)),
                        }
                    }),
            })?;
            self.output.ledger.charge(taken.work());
            self.output.ledger.engine(lp, context.weights(), before);
            self.cursor.spent = self.cursor.spent.add(taken.work());
            if matches!(advanced, round::Advanced::Ended(_)) || !self.cursor.stage.midway() {
                self.output.ledger.close();
                self.tableau.gate.close();
            }

            Ok((advanced, taken))
        }

        pub(super) fn append(
            &mut self,
            lp: &mut lp::NodeLp,
            pool: &mut pool::CutPool,
            mut local: Option<&mut local::Local>,
            shared: &mut impl shared::Shared,
            records: Vec<(cut::RowRef, cut::Cut)>,
            settings: settings::Settings,
        ) -> Result<(), invariant::Error> {
            let purge = settings.purge;
            let held = std::mem::take(&mut self.output.held);
            Batch::new(lp, pool, None).deactivate(&held, purge)?;
            let level = shared.level().id();
            if let Some(sink) = shared.record().sink() {
                let stating = stating::Stating::new(lp);
                for (at, cut) in &records {
                    match stating.cut(cut) {
                        Some(derivation) => sink.derived(level, *at, derivation),
                        None => sink.unstated(level, *at, Some(cut.family())),
                    }
                }
            }
            let entering = Batch::new(lp, pool, local.as_deref_mut()).back(records)?;
            let frees: Vec<(cut::RowRef, row::Freeable, scheduler::Slot)> = entering
                .iter()
                .map(|entry| {
                    (
                        entry.row,
                        entry.freeable,
                        scheduler::Slot::from_cut(&entry.cut),
                    )
                })
                .collect();
            let answers = self.output.ledger.append(
                lp,
                shared,
                entering
                    .into_iter()
                    .map(|entry| ((entry.row, entry.validity), entry.cut))
                    .collect(),
                settings.append,
            )?;
            for ((at, freeable, slot), answer) in frees.into_iter().zip(answers) {
                if matches!(answer, lp::Appended::Applied(_))
                    && !(self.tableau.isolation == separation::GomoryIsolation::Apart
                        && matches!(slot, scheduler::Slot::Gomory | scheduler::Slot::Cglp))
                {
                    self.cursor.scheduler.record_accepted(slot, 1);
                }
                match (at, local.as_deref_mut()) {
                    (cut::RowRef::Pool(at), _) => {
                        if matches!(answer, lp::Appended::Applied(_)) {
                            self.output.fresh.push(at);
                        }
                        pool.settle(at, answer, freeable);
                    }
                    (cut::RowRef::Local(at), Some(store)) => store.settle(at, answer),
                    (cut::RowRef::Local(_), None) | (cut::RowRef::Conflict(_), _) => {
                        return Err(invariant::Error::new(&"cut::round::append"));
                    }
                }
            }
            debug_assert_eq!(
                pool.in_engine(),
                lp.active_cuts(shared.level().id()).saturating_sub(
                    lp.records()
                        .filter(|(at, _)| at.local().is_some() && !lp.is_deactivated(*at))
                        .count()
                )
            );
            pool.show(&self.spec.limit, &settings);
            #[cfg(feature = "testing")]
            if let Some(tableau) = self
                .tableau
                .tableau
                .as_ref()
                .filter(|_| self.spec.place == Place::Root)
            {
                crate::cut::record::Record::keep_in(
                    &lp.formulation().shared(),
                    shared.held(),
                    tableau,
                );
            }
            Ok(())
        }

        pub(super) fn refused(
            pool: &mut pool::CutPool,
            local: Option<&mut local::Local>,
            at: cut::RowRef,
        ) {
            match (at, local) {
                (cut::RowRef::Pool(at), _) => {
                    pool.settle(at, lp::Appended::Refused, row::Freeable::Yes)
                }
                (cut::RowRef::Local(at), Some(store)) => store.settle(at, lp::Appended::Refused),
                (cut::RowRef::Local(_), None) | (cut::RowRef::Conflict(_), _) => {
                    let _ = invariant::Error::new(&"cut::round::refused");
                }
            }
        }

        pub(super) fn count(&mut self, shared: &mut impl shared::Shared) {
            self.cursor.standing.counted();
            shared
                .record()
                .event(record::Event::Cut(cut::Cuts::default().ended(1, 0)));
        }

        pub(super) fn end(
            &mut self,
            lp: &mut lp::NodeLp,
            pool: &mut pool::CutPool,
            objective: &objective::Objective,
            shared: &mut impl shared::Shared,
            ending: Ending,
            settings: settings::Settings,
        ) -> Result<round::Advanced, invariant::Error> {
            let purge = settings.purge;
            if self.spec.place == Place::Node {
                pool.show(&self.spec.limit, &settings);
                return Ok(round::Advanced::Ended(round::Harvest::new(
                    self.cursor.standing.bound(objective),
                )));
            }
            let mut list = std::mem::take(&mut self.output.held);
            let held = list.len();
            if purge.root == purge::Root::Basic && ending.optimal() {
                list.extend(purging::Purging::new(pool).basic(lp));
            }
            let purged = Batch::new(lp, pool, None).deactivate(&list, purge)?;

            shared.record().event(record::Event::Cut(
                cut::Cuts::default().ended(0, self.output.ledger.slack(round::Round::SLACK)),
            ));
            tracing::debug!(
                ending = ending.name(),
                rounds = self.cursor.standing.rounds(),
                incumbent = shared.value().is_some(),
                rows = lp.formulation().rows().len(),
                cuts = lp.formulation().cuts(objective.level()),
                streaks = ?self.output.ledger.streaks(round::Round::SLACK),
                "cut_ended"
            );
            if purge != purge::Purge::default() {
                tracing::debug!(
                    held,
                    purged,
                    active = lp
                        .formulation()
                        .cuts(objective.level())
                        .saturating_sub(lp.deactivated()),
                    "cut_purged"
                );
            }
            pool.show(&self.spec.limit, &settings);

            let harvest = round::Harvest::new(self.cursor.standing.bound(objective));
            Ok(round::Advanced::Ended(harvest))
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum Ending {
        Closed,
        Fired,
        Stalled,
        Unstepped,
        WorkCap,
        Empty,
        Capped,
        Unsolved,
    }

    impl Ending {
        pub(crate) fn name(self) -> &'static str {
            match self {
                Ending::Closed => "closed",
                Ending::Fired => "fired",
                Ending::Stalled => "stalled",
                Ending::Unstepped => "unstepped",
                Ending::WorkCap => "work_cap",
                Ending::Empty => "empty",
                Ending::Capped => "capped",
                Ending::Unsolved => "unsolved",
            }
        }

        pub(crate) fn optimal(self) -> bool {
            match self {
                Ending::Closed
                | Ending::Stalled
                | Ending::Unstepped
                | Ending::WorkCap
                | Ending::Empty => true,
                Ending::Fired | Ending::Capped | Ending::Unsolved => false,
            }
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum Place {
        Root,
        Node,
    }

    impl Place {
        pub(crate) fn point(self) -> control::Point {
            match self {
                Place::Root => control::Point::RootRound,
                Place::Node => control::Point::NodeAction,
            }
        }
    }

    #[derive(Clone, Copy, Debug)]
    pub(crate) struct Scoped {
        scope: gomory_settings::Scope,
    }

    impl Scoped {
        pub(crate) fn new(scope: gomory_settings::Scope) -> Scoped {
            Scoped { scope }
        }

        pub(crate) fn read(
            &self,
            lp: &lp::NodeLp,
            own: &boxes::Boxes,
            shared: &impl shared::Shared,
            rows: validity::Validity,
        ) -> Option<boxes::Boxes> {
            if self.scope == gomory_settings::Scope::Level {
                return None;
            }
            shared.value()?;
            let cutoff = shared.at_cutoff();
            let read = boxes::Boxes::read(lp, &[cutoff])?.joined_along(rows, lp.lineage())?;

            match own.joined(cutoff).is_some_and(|own| own == read) {
                true => None,
                false => Some(read),
            }
        }
    }
}
mod fixing {
    //! Root-loop reduced-cost fixing and implied-bound promotion with constraint propagation.
    //!
    //! # References
    //!
    //! - George L. Nemhauser, Laurence A. Wolsey (1988). Integer and Combinatorial Optimization. Wiley, New York.
    //! - M. W. P. Savelsbergh (1994). Preprocessing and probing techniques for mixed integer programming problems. ORSA Journal on Computing 6(4):445-454.
    //! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, Technische Universität Berlin. Published by Cuvillier, Göttingen, 2009.

    use crate::control::{tally, work};
    use crate::cut::context;
    use crate::invariant;
    use crate::lp::{self, boxes, change, column, domain, propagation, trail};
    use crate::space::shared;

    /// Outcome of applying and propagating root-level bound tightenings during the root cut loop.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(super) enum Applied {
        Unchanged(work::Units),
        Tightened(work::Units),
        Empty(work::Units),
    }

    pub(super) fn apply<S: shared::Shared>(
        lp: &mut lp::NodeLp,
        shared: &mut S,
        context: context::Context,
        boxes: &mut boxes::Boxes,
        changes: &[change::Change],
        reason: trail::Reason,
    ) -> Result<Applied, invariant::Error> {
        if changes.is_empty() {
            return Ok(Applied::Unchanged(work::Units::new(0)));
        }
        if lp.tighten(changes, reason, 0)? == lp::Arrival::Empty {
            return Ok(Applied::Empty(work::Units::new(0)));
        }

        let mut seed: Vec<column::Id> = changes.iter().map(change::Change::column).collect();
        if seed.len() > 1 {
            seed.sort_unstable_by_key(|col| col.slot());
            seed.dedup();
        }

        let level = shared.level().id();
        let weights = context.weights();
        let steering = lp.trail().steering();
        let propagated = {
            let (formulation, engine) = lp.parts();
            let Some(start) = domain::Domain::read(engine, formulation.map(), steering.clone())
            else {
                return Err(invariant::Error::new(&"cut::round::fixing"));
            };
            propagation::Propagator::new(formulation, level, weights, context.grain())
                .run_sided_changed(engine, &start, &steering, Some(&seed))
        };

        let touched = propagated.touched();
        let prop_work = weights.propagation(touched);
        if touched > 0 {
            shared.count(tally::Tally::propagation(touched));
        }
        match propagated {
            propagation::Propagated::Empty { .. } => return Ok(Applied::Empty(prop_work)),
            propagation::Propagated::Tightened {
                changes: prop_changes,
                log,
                ..
            } => {
                if !prop_changes.is_empty()
                    && lp.propagate(&prop_changes, &log, 0)? == lp::Arrival::Empty
                {
                    return Ok(Applied::Empty(prop_work));
                }
            }
        }

        if let Some(updated) = boxes::Boxes::read(lp, &[shared.at_cutoff()]) {
            *boxes = updated;
        }

        Ok(Applied::Tightened(prop_work))
    }
}
mod gate {
    //! Gomory round gate, standard-preserving candidate choice, tableau reading accounting, and commit replay in one module, because they coordinate every tableau pass.

    use crate::control::{tally, work};
    use crate::cut;
    use crate::cut::gomory::{self, replay, settings as gomory_settings};
    use crate::cut::pool::{self, counters, purging, row as pool_row, selection};
    use crate::cut::{context, families, local, round, scheduler, separation, settings};
    use crate::lp::{boxes, formulation, vertex};
    use crate::space::{node, shared};

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum Gate {
        Waiting,
        Due,
        Running,
        Ran,
    }

    impl Gate {
        pub(crate) fn open(
            &mut self,
            room: gomory_settings::Room,
            spent: (work::Units, work::Units),
            grain: work::Units,
            estimate: work::Units,
        ) {
            *self = match *self {
                Gate::Waiting if room.opens(spent, grain, estimate) => Gate::Running,
                Gate::Due => Gate::Running,
                gate => gate,
            };
        }

        pub(crate) fn close(&mut self) {
            if *self == Gate::Running {
                *self = Gate::Ran;
            }
        }

        pub(crate) fn rearm(&mut self) {
            *self = Gate::Waiting;
        }

        pub(crate) fn stall(
            &mut self,
            room: gomory_settings::Room,
            families: families::Families,
        ) -> bool {
            if *self == Gate::Waiting
                && room == gomory_settings::Room::Stall
                && families.runs(cut::Family::Gomory)
            {
                *self = Gate::Due;
            }

            *self == Gate::Due
        }

        pub(crate) fn families(
            &self,
            room: gomory_settings::Room,
            families: families::Families,
        ) -> families::Families {
            match (self, room) {
                (Gate::Running, gomory_settings::Room::Stall) => {
                    families::Families::of(families::Mode::Off).with(cut::Family::Gomory)
                }
                (
                    Gate::Running,
                    gomory_settings::Room::Always
                    | gomory_settings::Room::After(_)
                    | gomory_settings::Room::Share(_),
                ) => families,
                (Gate::Waiting | Gate::Due | Gate::Ran, _) => families.without(cut::Family::Gomory),
            }
        }
    }

    pub(crate) struct ChoiceInput<'a> {
        pub(crate) point: &'a vertex::Vertex,
        pub(crate) boxes: &'a boxes::Boxes,
        pub(crate) limit: &'a counters::Limit,
        pub(crate) cuts: &'a settings::Settings,
        pub(crate) round: u64,
        pub(crate) gomory: gomory_settings::Settings,
        pub(crate) families: families::Families,
        pub(crate) persisted: &'a selection::Persisted,
        pub(crate) density: scheduler::DensityControl,
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    pub(crate) struct Choice {
        now: Vec<(cut::RowRef, cut::Cut)>,
        held: Option<selection::Selection>,
        pooled: Vec<Pooled>,
    }

    impl Choice {
        pub(crate) fn make(
            pool: &mut pool::CutPool,
            candidates: Vec<cut::Cut>,
            input: ChoiceInput<'_>,
            mut local: Option<(&mut local::Local, &node::Lineage)>,
        ) -> Choice {
            let (caps, purge) = (input.cuts.caps, input.cuts.purge);
            let limit = input.limit.with_density(input.density);
            let at = (input.point, input.boxes);
            let pooled = Pooled::every(pool, &candidates, input.point, input.families);
            let offered = purging::Purging::new(pool).offered(input.point, purge);
            let (tableau, standard): (Vec<cut::Cut>, Vec<cut::Cut>) = candidates
                .into_iter()
                .partition(|cut| cut.family() == cut::Family::Gomory);
            if tableau.is_empty() {
                let now = pool.record(
                    pool.select_with_density(
                        standard,
                        offered,
                        at,
                        (&limit, input.density),
                        input.cuts,
                        input.persisted,
                    ),
                    input.round,
                    purge,
                    local,
                );
                return Choice {
                    pooled: pooled
                        .into_iter()
                        .map(|each| each.chosen(now.iter().map(|(_, cut)| cut)))
                        .collect(),
                    now,
                    held: None,
                };
            }

            let checked = input.gomory.progress != gomory_settings::Progress::Off;
            let (now, held) = match input
                .gomory
                .limit
                .own(limit.per_round(caps), input.gomory.progress)
            {
                None => {
                    let every = [standard, tableau].concat();
                    (
                        pool.record(
                            pool.select_with_density(
                                every,
                                offered,
                                at,
                                (&limit, input.density),
                                input.cuts,
                                input.persisted,
                            ),
                            input.round,
                            purge,
                            local,
                        ),
                        None,
                    )
                }
                Some(own) if !checked => {
                    let selected = pool.select_with_density(
                        standard,
                        offered,
                        at,
                        (&limit, input.density),
                        input.cuts,
                        input.persisted,
                    );
                    let standard =
                        pool.record(selected, input.round, purge, Choice::lend(&mut local));
                    let own = limit.own(own);
                    let none = purging::Offered::default();
                    let selected = pool.select_with_density(
                        tableau,
                        none,
                        at,
                        (&own, input.density),
                        input.cuts,
                        input.persisted,
                    );
                    let tableau = pool.record(selected, input.round, purge, local);
                    ([standard, tableau].concat(), None)
                }
                Some(own) => {
                    let selected = pool.select_with_density(
                        standard,
                        offered,
                        at,
                        (&limit, input.density),
                        input.cuts,
                        input.persisted,
                    );
                    let standard = pool.record(selected, input.round, purge, local);
                    let own = limit.own(own);
                    let tableau = pool.select_with_density(
                        tableau,
                        purging::Offered::default(),
                        at,
                        (&own, input.density),
                        input.cuts,
                        input.persisted,
                    );
                    (standard, Some(tableau))
                }
            };

            let held = held.filter(|selection| !selection.cuts().is_empty());
            let every = now
                .iter()
                .map(|(_, cut)| cut)
                .chain(held.iter().flat_map(|selection| selection.cuts().iter()));
            let pooled = pooled
                .into_iter()
                .map(|each| each.chosen(every.clone()))
                .collect();

            Choice { now, held, pooled }
        }

        pub(crate) fn into_parts(
            self,
        ) -> (
            Vec<(cut::RowRef, cut::Cut)>,
            Option<selection::Selection>,
            Vec<Pooled>,
        ) {
            (self.now, self.held, self.pooled)
        }

        fn lend<'s, 'l>(
            local: &'s mut Option<(&mut local::Local, &'l node::Lineage)>,
        ) -> Option<(&'s mut local::Local, &'l node::Lineage)> {
            local
                .as_mut()
                .map(|(store, lineage)| (&mut **store, *lineage))
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) struct Pooled {
        family: cut::Family,
        offered: usize,
        efficacious: usize,
        unseen: usize,
        kept: usize,
    }

    impl Pooled {
        pub(crate) fn every(
            pool: &pool::CutPool,
            candidates: &[cut::Cut],
            point: &vertex::Vertex,
            families: families::Families,
        ) -> Vec<Pooled> {
            if !tracing::enabled!(tracing::Level::DEBUG) {
                return Vec::new();
            }

            cut::Family::ALL
                .into_iter()
                .filter(|family| families.runs(*family))
                .map(|family| Pooled::of(pool, candidates, point, family))
                .collect()
        }

        pub(crate) fn chosen<'c>(self, chosen: impl Iterator<Item = &'c cut::Cut>) -> Pooled {
            Pooled {
                kept: chosen.filter(|cut| cut.family() == self.family).count(),
                ..self
            }
        }

        pub(crate) fn show(&self, appended: &cut::Cuts) {
            tracing::debug!(
                family = self.family.name(),
                offered = self.offered,
                efficacious = self.efficacious,
                unseen = self.unseen,
                kept = self.kept,
                applied = appended.of(self.family),
                "pooled"
            );
        }

        fn of(
            pool: &pool::CutPool,
            candidates: &[cut::Cut],
            point: &vertex::Vertex,
            family: cut::Family,
        ) -> Pooled {
            let offered: Vec<&cut::Cut> = candidates
                .iter()
                .filter(|cut| cut.family() == family)
                .collect();
            let efficacious: Vec<&&cut::Cut> = offered
                .iter()
                .filter(|cut| pool.efficacious(cut, point))
                .collect();

            Pooled {
                family,
                offered: offered.len(),
                efficacious: efficacious.len(),
                unseen: efficacious
                    .iter()
                    .filter(|cut| pool.seen(cut) == pool_row::Seen::Fresh)
                    .count(),
                kept: 0,
            }
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) struct Reading {
        rows: u64,
        tableau: u64,
    }

    impl Reading {
        pub(crate) fn new(touched: u64) -> Reading {
            Reading {
                rows: touched,
                tableau: 0,
            }
        }

        pub(crate) fn rows(&self) -> u64 {
            self.rows
        }

        pub(crate) fn add(
            &mut self,
            passes: &[separation::Separated],
            context: context::Context,
            shared: &mut impl shared::Shared,
        ) -> round::Taken {
            let apart = context.gomory().limit.apart(context.gomory().progress);
            let read = |source: separation::Source| -> u64 {
                passes
                    .iter()
                    .filter(|separated| separated.source() == source)
                    .map(separation::Separated::touched)
                    .fold(0, u64::saturating_add)
            };
            let (rows, tableau) = (
                read(separation::Source::Rows),
                read(separation::Source::Tableau),
            );
            match apart {
                true => {
                    self.rows = self.rows.saturating_add(rows);
                    self.tableau = self.tableau.saturating_add(tableau);
                }
                false => self.rows = self.rows.saturating_add(rows).saturating_add(tableau),
            }
            let charged = |source: separation::Source| -> work::Units {
                passes
                    .iter()
                    .filter(|separated| separated.source() == source)
                    .map(separation::Separated::charged)
                    .fold(work::Units::new(0), work::Units::add)
            };

            let read = rows.saturating_add(tableau);
            shared.count(tally::Tally::separation(read));
            let walked = passes
                .iter()
                .map(separation::Separated::counted_apart)
                .fold(tally::Apart::default(), tally::Apart::add);
            shared.count(tally::Tally::apart(walked));
            let work = context
                .weights()
                .separation(read)
                .add(charged(separation::Source::Rows))
                .add(charged(separation::Source::Tableau));
            shared.count(tally::Tally::opened(work));
            let seen = context
                .weights()
                .separation(rows)
                .add(charged(separation::Source::Rows));

            match context.gomory().aside.sets_aside(apart) {
                true => round::Taken::new(work, work.less(seen)),
                false => round::Taken::seen(work),
            }
        }
    }

    #[derive(Clone, Copy, Debug)]
    pub(crate) struct Replayed<'a> {
        formulation: &'a formulation::Formulation,
        boxes: &'a boxes::Boxes,
    }

    impl<'a> Replayed<'a> {
        pub(crate) fn new(
            formulation: &'a formulation::Formulation,
            boxes: &'a boxes::Boxes,
        ) -> Replayed<'a> {
            Replayed { formulation, boxes }
        }

        pub(crate) fn kept(&self, candidates: Vec<cut::Cut>) -> Vec<cut::Cut> {
            let rows = gomory::RowMap::from_formulation(
                self.formulation,
                std::collections::BTreeMap::new(),
            );
            let replay = replay::Replay::new(&rows, self.boxes, self.formulation.map());
            let (kept, dropped): (Vec<cut::Cut>, Vec<cut::Cut>) =
                candidates.into_iter().partition(|cut| {
                    if cut.family() != cut::Family::Gomory {
                        return true;
                    }
                    match cut.proof() {
                        pool::Proof::Mir(trace) => {
                            replay.admitted(trace)
                                && replay
                                    .cut(trace)
                                    .and_then(|rebuilt| rebuilt.cut)
                                    .is_some_and(|rebuilt| {
                                        rebuilt.terms() == cut.terms()
                                            && rebuilt.upper() == cut.upper()
                                    })
                        }
                        pool::Proof::Split(trace) => {
                            trace.replay_matches(self.formulation, self.boxes, cut)
                        }
                        _ => false,
                    }
                });
            if !dropped.is_empty() {
                tracing::debug!(
                    family = cut::Family::Gomory.name(),
                    skip = ?gomory::Skip::Replay,
                    dropped = dropped.len(),
                    "replayed"
                );
            }

            kept
        }
    }

    #[cfg(test)]
    mod tests {
        use crate::control::work;
        use crate::cut;
        use crate::cut::families;
        use crate::cut::gomory::settings as gomory_settings;
        use crate::cut::round::gate;

        #[test]
        fn gate_rearm_returns_ran_gate_to_waiting_for_next_stall_pass() {
            let fams = families::Families::of(families::Mode::On).with(cut::Family::Gomory);
            let mut state = gate::Gate::Waiting;
            assert!(state.stall(gomory_settings::Room::Stall, fams));
            assert_eq!(state, gate::Gate::Due);
            state.open(
                gomory_settings::Room::Stall,
                (work::Units::new(0), work::Units::new(0)),
                work::Units::new(1),
                work::Units::new(1),
            );
            assert_eq!(state, gate::Gate::Running);
            state.close();
            assert_eq!(state, gate::Gate::Ran);
            assert!(!state.stall(gomory_settings::Room::Stall, fams));
            state.rearm();
            assert_eq!(state, gate::Gate::Waiting);
            assert!(state.stall(gomory_settings::Room::Stall, fams));
            assert_eq!(state, gate::Gate::Due);
        }
    }
}
mod ledger {
    //! Per-round cut ledger, direction deduplication, and resolved-round reporting in one module, because every round records and logs them together.

    use std::collections::BTreeMap;

    use milp_simplex::{bound, row};

    use crate::control::{self, work};
    use crate::cut::round::{self, standing};
    use crate::cut::{families, settings};
    use crate::lp::row as lp_row;
    use crate::lp::{self, census, column, objective, vertex};
    use crate::model::level;
    use crate::space::{record, shared, validity};
    use crate::{cut, invariant};

    #[derive(Debug)]
    pub(crate) struct Ledger {
        stretch: record::Stretch,
        appended: cut::Cuts,
        slack: round::Slack,
        directions: Option<Directions>,
    }

    impl Ledger {
        pub(crate) fn new(lp: &lp::NodeLp) -> Ledger {
            Ledger {
                stretch: record::Stretch::idle(),
                appended: cut::Cuts::default(),
                slack: round::Slack::default(),
                directions: round::Profile::on().then(|| Directions::of(lp)),
            }
        }

        pub(crate) fn open(&mut self, index: u64) {
            self.stretch = record::Stretch::new(tracing::debug_span!(
                "round",
                point = control::Point::RootRound.name(),
                index,
                work = tracing::field::Empty,
                pivots = tracing::field::Empty,
                refactored = tracing::field::Empty,
                touched = tracing::field::Empty,
                knapsack = tracing::field::Empty,
                mir = tracing::field::Empty,
                clique = tracing::field::Empty,
                zerohalf = tracing::field::Empty,
                flow = tracing::field::Empty,
                strong_cg = tracing::field::Empty,
                gomory = tracing::field::Empty,
                implied = tracing::field::Empty,
                appended = tracing::field::Empty,
            ));
            self.appended = cut::Cuts::default();
        }

        pub(crate) fn span(&self) -> tracing::Span {
            self.stretch.span().clone()
        }

        pub(crate) fn charge(&mut self, work: work::Units) {
            self.stretch.charge(work);
        }

        pub(crate) fn engine(
            &mut self,
            lp: &lp::NodeLp,
            weights: work::Weights,
            before: lp::Reading,
        ) {
            if self.stretch.span().is_disabled() {
                return;
            }
            let spent = lp.spent(weights, before);
            self.stretch
                .engine(spent.pivots(), spent.refactored(), spent.touched());
        }

        pub(crate) fn close(&mut self) {
            self.stretch = record::Stretch::idle();
        }

        pub(crate) fn appended(&self) -> &cut::Cuts {
            &self.appended
        }

        pub(crate) fn show(&self, families: families::Families) {
            let span = self.stretch.span();
            span.record("knapsack", self.appended.knapsack());
            span.record("mir", self.appended.mir());
            span.record("clique", self.appended.clique());
            span.record("zerohalf", self.appended.zerohalf());
            if families.runs(cut::Family::Flow) {
                span.record("flow", self.appended.flow());
            }
            if families.runs(cut::Family::StrongCg) {
                span.record("strong_cg", self.appended.strong_cg());
            }
            if families.runs(cut::Family::Gomory) {
                span.record("gomory", self.appended.gomory());
            }
            if families.runs(cut::Family::Implied) {
                span.record("implied", self.appended.implied());
            }
            span.record("appended", self.appended.total());
        }

        pub(crate) fn append(
            &mut self,
            lp: &mut lp::NodeLp,
            shared: &mut impl shared::Shared,
            cuts: Vec<((cut::RowRef, validity::Validity), cut::Cut)>,
            append: settings::Append,
        ) -> Result<Vec<lp::Appended>, invariant::Error> {
            let answers = match append {
                settings::Append::Rows => cuts
                    .iter()
                    .map(|((at, validity), cut)| {
                        lp.append(cut.terms(), cut.upper(), *validity, Some(*at))
                    })
                    .collect::<Result<Vec<_>, _>>()?,
                settings::Append::Batch => lp.append_all(
                    &cuts
                        .iter()
                        .map(|((at, validity), cut)| lp::Cut {
                            terms: cut.terms(),
                            upper: cut.upper(),
                            validity: *validity,
                            pooled: Some(*at),
                        })
                        .collect::<Vec<_>>(),
                )?,
            };
            let (mut taken, mut single, mut nonzeros) = (0_u64, 0_u64, 0_u64);
            let mut duplicates = Duplicates::default();
            for (answer, (_, cut)) in answers.iter().zip(cuts) {
                if matches!(answer, lp::Appended::Applied(_)) {
                    #[cfg(feature = "testing")]
                    crate::cut::record::Record::appended(&cut);
                    shared.record().event(record::Event::Cut(
                        cut::Cuts::default().appended(cut.family()),
                    ));
                    taken += 1;
                    single += u64::from(cut.terms().len() == 1);
                    nonzeros += cut.terms().len() as u64;
                    if let Some(directions) = self.directions.as_mut() {
                        duplicates = duplicates.add(directions.add(cut.terms(), cut.upper()));
                    }
                    self.appended = self.appended.appended(cut.family());
                    self.slack.push(cut);
                }
            }
            tracing::debug!(
                taken,
                single,
                nonzeros,
                rows = lp.formulation().rows().len(),
                cuts = lp.formulation().cuts(shared.level().id()),
                "cut_appended"
            );
            if self.directions.is_some() {
                duplicates.show();
            }
            Ok(answers)
        }

        pub(crate) fn observe(&mut self, point: &vertex::Vertex) {
            self.slack.observe(point);
        }

        pub(crate) fn slack(&self, rounds: u64) -> u64 {
            self.slack.count(rounds)
        }

        pub(crate) fn streaks(&self, rounds: u64) -> Vec<u64> {
            self.slack.histogram(rounds)
        }
    }

    #[derive(Clone, Debug, Default, PartialEq, Eq)]
    pub(crate) struct Directions {
        rows: BTreeMap<Vec<(column::Id, i64)>, Vec<(i64, i64)>>,
    }

    impl Directions {
        pub(crate) fn of(lp: &lp::NodeLp) -> Directions {
            let mut directions = Directions::default();
            for row in lp.formulation().rows() {
                if let (lp_row::Origin::Cut, row::Range::AtMost(upper)) =
                    (row.origin(), row.range())
                {
                    directions.add(row.terms(), upper);
                }
            }

            directions
        }

        pub(crate) fn add(&mut self, terms: &[(column::Id, i64)], upper: i64) -> Option<Duplicate> {
            let divisor = terms.iter().fold(0, |divisor, (_, value)| {
                Directions::gcd(divisor, value.unsigned_abs())
            });
            let divisor = i64::try_from(divisor).ok().filter(|divisor| *divisor > 0)?;
            let direction: Vec<(column::Id, i64)> = terms
                .iter()
                .map(|(id, value)| (*id, value / divisor))
                .collect();
            let sides = self.rows.entry(direction).or_default();
            let against = |(other, by): &(i64, i64)| {
                (i128::from(upper) * i128::from(*by))
                    .cmp(&(i128::from(*other) * i128::from(divisor)))
            };
            let found = match sides.is_empty() {
                true => None,
                false if sides.contains(&(upper, divisor)) => Some(Duplicate::Repeat),
                false if sides.iter().any(|side| against(side).is_eq()) => Some(Duplicate::Scaled),
                false if sides.iter().all(|side| against(side).is_lt()) => Some(Duplicate::Tighter),
                false => Some(Duplicate::Weaker),
            };
            sides.push((upper, divisor));

            found
        }

        fn gcd(left: u64, right: u64) -> u64 {
            milp_exact::integer::gcd_u64(left, right)
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum Duplicate {
        Repeat,
        Scaled,
        Tighter,
        Weaker,
    }

    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub(crate) struct Duplicates {
        repeat: u64,
        scaled: u64,
        tighter: u64,
        weaker: u64,
    }

    impl Duplicates {
        pub(crate) fn add(self, found: Option<Duplicate>) -> Duplicates {
            match found {
                Some(Duplicate::Repeat) => Duplicates {
                    repeat: self.repeat + 1,
                    ..self
                },
                Some(Duplicate::Scaled) => Duplicates {
                    scaled: self.scaled + 1,
                    ..self
                },
                Some(Duplicate::Tighter) => Duplicates {
                    tighter: self.tighter + 1,
                    ..self
                },
                Some(Duplicate::Weaker) => Duplicates {
                    weaker: self.weaker + 1,
                    ..self
                },
                None => self,
            }
        }

        pub(crate) fn show(&self) {
            tracing::debug!(
                repeat = self.repeat,
                scaled = self.scaled,
                tighter = self.tighter,
                weaker = self.weaker,
                "cut_duplicates"
            );
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq)]
    pub(crate) struct Resolved {
        level: level::Id,
        round: u64,
        pivots: u64,
        gain: Option<i128>,
        raised: f64,
        reference: f64,
        incumbent: bool,
        float: bool,
        grid: Option<bool>,
    }

    impl Resolved {
        pub(crate) fn new(
            standing: &standing::Standing,
            objective: &objective::Objective,
            bound: &bound::Safe,
            weighing: &standing::Weighing,
            pivots: u64,
        ) -> Resolved {
            let was = standing.reached();

            Resolved {
                level: objective.level(),
                round: standing.rounds(),
                pivots,
                gain: objective
                    .bound(bound)
                    .zip(objective.bound(&was))
                    .and_then(|(now, was)| now.checked_sub(was)?.integral()),
                raised: bound.value().approximate() - was.value().approximate(),
                reference: standing.reference(objective, weighing),
                incumbent: weighing.value().is_some(),
                float: standing.gains(objective, bound, weighing),
                grid: standing.gains_on_grid(objective, bound, weighing),
            }
        }

        pub(crate) fn show(&self, lp: &lp::NodeLp, stalled: bool) {
            let cuts = lp.formulation().cuts(self.level);
            tracing::debug!(
                round = self.round,
                pivots = self.pivots,
                gain = self.gain,
                raised = self.raised,
                reference = self.reference,
                incumbent = self.incumbent,
                float = self.float,
                grid = self.grid,
                stalled,
                rows = lp.formulation().rows().len(),
                cuts,
                "cut_resolved"
            );
            if !round::Profile::on() {
                return;
            }

            let every = cut::PoolRef::new(0)..cut::PoolRef::new(u32::MAX);
            if let Some(read) = census::Census::read(lp, every) {
                tracing::debug!(
                    rows = read.rows(),
                    basic = read.basic(),
                    tight = read.tight(),
                    "cut_status"
                );
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use milp_simplex::column as engine_column;

        use crate::cut::round::ledger;
        use crate::lp::column;
        use crate::testing::columns;

        fn id(slot: u32) -> column::Id {
            let columns = columns::Columns::new(engine_column::Bounds::new(0, 1).unwrap());

            column::Id::new(columns.at(slot).unwrap())
        }

        #[test]
        fn a_cut_stands_against_the_rows_of_its_primitive_direction() {
            let (x, y) = (id(0), id(1));
            let mut directions = ledger::Directions::default();

            assert_eq!(directions.add(&[(x, 2), (y, 4)], 6), None);
            assert_eq!(
                directions.add(&[(x, 2), (y, 4)], 6),
                Some(ledger::Duplicate::Repeat)
            );
            assert_eq!(
                directions.add(&[(x, 1), (y, 2)], 3),
                Some(ledger::Duplicate::Scaled)
            );
            assert_eq!(
                directions.add(&[(x, 3), (y, 6)], 8),
                Some(ledger::Duplicate::Tighter)
            );
            assert_eq!(
                directions.add(&[(x, 1), (y, 2)], 3),
                Some(ledger::Duplicate::Repeat)
            );
            assert_eq!(
                directions.add(&[(x, 5), (y, 10)], 14),
                Some(ledger::Duplicate::Weaker)
            );
            assert_eq!(directions.add(&[(x, -1), (y, -2)], -3), None);
            assert_eq!(directions.add(&[(x, 1), (y, 3)], 3), None);
            assert_eq!(directions.add(&[(x, 4)], 4), None);
            assert_eq!(
                directions.add(&[(x, 1)], 0),
                Some(ledger::Duplicate::Tighter)
            );
        }
    }
}
mod stepping {
    //! Root cutting-plane separation, re-solve, and trial steps.
    //!
    //! # References
    //!
    //! - M. Padberg, G. Rinaldi (1991). A branch-and-cut algorithm for the resolution of large-scale symmetric traveling salesman problems. SIAM Review 33(1):60-100.
    //! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, Technische Universität Berlin. Published by Cuvillier, Göttingen, 2009.

    use milp_simplex::solve;

    use crate::certificate::proof;
    use crate::control::{self, job, tally, work};
    use crate::cut::gomory::settings as gomory_settings;
    use crate::cut::pool::{counters, purging, selection};
    use crate::cut::round::{self, batch, fixing, gate, ledger, standing, trial};
    use crate::cut::{context, scheduler, separation, settings as cut_settings};
    use crate::lp::{self, chunk, trail};
    #[cfg(debug_assertions)]
    use crate::space::validity;
    use crate::space::{record, shared};
    use crate::{cut, invariant};

    impl round::Round {
        pub(super) fn separate<S: shared::Shared>(
            &mut self,
            step: round::Step<'_, S>,
            found: Vec<separation::Separated>,
            next: cut::Family,
        ) -> Result<(round::Advanced, round::Taken), invariant::Error> {
            let round::Step {
                lp,
                pool,
                mut local,
                objective,
                shared,
                context,
                ..
            } = step;
            let mut promoted_work = work::Units::new(0);
            if !self.cursor.promoted
                && self.spec.place == batch::Place::Root
                && context.settings().root_fixing == cut_settings::RootFixing::On
                && shared.record().sink().is_none()
            {
                self.cursor.promoted = true;
                let tightenings = self.spec.separation.tightenings().to_vec();
                match fixing::apply(
                    lp,
                    shared,
                    context,
                    &mut self.tableau.boxes,
                    &tightenings,
                    trail::Reason::ReducedCost(shared.level().id()),
                )? {
                    fixing::Applied::Empty(work) => {
                        return Ok((
                            round::Advanced::Ended(round::Harvest::empty(
                                self.cursor.standing.bound(objective),
                            )),
                            round::Taken::seen(work),
                        ));
                    }
                    fixing::Applied::Tightened(work) => {
                        self.tableau.tableau = None;
                        promoted_work = work;
                    }
                    fixing::Applied::Unchanged(work) => {
                        promoted_work = work;
                    }
                }
            }
            let rows = lp
                .validity()
                .ok_or_else(|| invariant::Error::new(&"cut::round::separate"))?;
            let lineage = lp.lineage().clone();
            if self.tableau.boxes.validity().join_along(rows, &lineage)
                != Some(self.tableau.boxes.validity())
            {
                self.tableau.boxes = self
                    .tableau
                    .boxes
                    .joined_along(rows, &lineage)
                    .ok_or_else(|| invariant::Error::new(&"cut::round::separate"))?;
            }
            let families = self
                .tableau
                .gate
                .families(context.gomory().room, context.families());
            if self.spec.place == batch::Place::Root
                && families.runs(cut::Family::Gomory)
                && self.tableau.pass.is_none()
            {
                self.tableau.tableau = batch::Scoped::new(context.gomory().scope).read(
                    lp,
                    &self.tableau.boxes,
                    &*shared,
                    rows,
                );
            }
            let tableau = self.tableau.tableau.as_ref().unwrap_or(&self.tableau.boxes);
            let cglp = match self.spec.place == batch::Place::Root
                && context.gomory().room == gomory_settings::Room::Stall
                && families.runs(cut::Family::Gomory)
                && self.tableau.gomory_passes == 1
                && self.tableau.cglp_pass == round::CglpPass::Pending
            {
                true => separation::CglpGate::Once,
                false => separation::CglpGate::Off,
            };
            let apart = context.gomory().limit.apart(context.gomory().progress);
            let set_aside = context.gomory().aside.sets_aside(apart);
            let gomory_isolation = match set_aside {
                true => separation::GomoryIsolation::Apart,
                false => separation::GomoryIsolation::Charged,
            };
            self.tableau.isolation = gomory_isolation;
            let alloc_families = match set_aside {
                true => families.without(cut::Family::Gomory),
                false => families,
            };
            let alloc_cglp = match (cglp, set_aside) {
                (separation::CglpGate::Once, false) => scheduler::CglpMode::Active,
                _ => scheduler::CglpMode::Off,
            };
            let base_allocation = *self
                .cursor
                .allocation
                .get_or_insert_with(|| self.cursor.scheduler.allocate(alloc_families, alloc_cglp));
            let allocation = base_allocation.remaining(
                self.cursor.scheduler.round_cut_ticks(),
                self.cursor.scheduler.round_slot_ticks(),
            );
            let cglp_allowance = self
                .cursor
                .scheduler
                .gomory_allowance(self.spec.lp_rooted, 1, 2);
            let (more, after, cglp_outcome) = self.spec.separation.run_tracked(
                separation::Run {
                    families,
                    settings: context.gomory(),
                    boxes: &self.tableau.boxes,
                    tableau,
                    point: self.cursor.standing.point(),
                    from: next,
                    grain: context.grain(),
                    job: shared.job(),
                    at: self.spec.place.point(),
                    weights: context.weights(),
                    cglp,
                    allocation,
                    gomory_isolation,
                    cglp_allowance,
                },
                lp,
                &mut self.tableau.pass,
            );
            for separated in &more {
                if let Some(slot) = separated.slot() {
                    let ticks = context
                        .weights()
                        .separation(separated.touched())
                        .add(separated.charged());
                    if separated.source() == separation::Source::Tableau {
                        if !set_aside {
                            self.tableau.pending_tableau_ticks.push((slot, ticks));
                        }
                    } else {
                        self.cursor.scheduler.observe_separation(slot, ticks, 0);
                    }
                }
            }
            if cglp_outcome == separation::CglpOutcome::Ran {
                self.tableau.cglp_pass = round::CglpPass::Ran;
            }
            let taken = self.cursor.reading.add(&more, context, shared);
            let taken = round::Taken::new(taken.work().add(promoted_work), taken.apart());
            let found: Vec<separation::Separated> = found.into_iter().chain(more).collect();

            if let Some(next) = after {
                self.cursor.stage = round::Stage::Separating { found, next };
                return Ok((round::Advanced::Continuing, taken));
            }
            self.cursor.allocation = None;

            let candidates: Vec<cut::Cut> = found
                .into_iter()
                .flat_map(separation::Separated::into_cuts)
                .collect();
            debug_assert!(
                candidates.is_empty()
                    || (pool.began_with(&self.tableau.boxes)
                        && self
                            .tableau
                            .tableau
                            .as_ref()
                            .is_none_or(|boxes| pool.began_with(boxes))),
                "a round reads the boxes its level began with"
            );
            let candidates = match context.gomory().commit {
                gomory_settings::Commit::Trusted => candidates,
                gomory_settings::Commit::Replayed => {
                    let tableau = self.tableau.tableau.as_ref().unwrap_or(&self.tableau.boxes);
                    gate::Replayed::new(lp.formulation(), tableau).kept(candidates)
                }
            };
            let settings = context.settings();
            let violated = selection::Persisted::of(
                pool,
                &candidates,
                self.cursor.standing.point(),
                settings.selection.persistence,
            );
            let density = self.cursor.scheduler.density_control();
            let (chosen, held, pooled) = gate::Choice::make(
                pool,
                candidates,
                gate::ChoiceInput {
                    point: self.cursor.standing.point(),
                    boxes: &self.tableau.boxes,
                    limit: &self.spec.limit,
                    cuts: &settings,
                    round: self.cursor.standing.rounds(),
                    gomory: context.gomory(),
                    families,
                    persisted: &self.cursor.persisted,
                    density,
                },
                local.as_deref_mut().map(|store| (store, &lineage)),
            )
            .into_parts();
            self.cursor.persisted = violated;
            #[cfg(any(test, feature = "testing"))]
            let chosen = match self.spec.place {
                batch::Place::Root => trial::Proposal::new(lp, objective, &self.tableau.boxes)
                    .with(
                        chosen,
                        pool,
                        shared,
                        self.cursor.standing.rounds(),
                        context.settings().purge,
                    ),
                batch::Place::Node => chosen,
            };
            #[cfg(debug_assertions)]
            {
                self.output.implied = chosen
                    .iter()
                    .map(|(_, cut)| cut)
                    .filter(|cut| {
                        cut.family() == cut::Family::Implied
                            && cut.proof().validity().is_some_and(|validity| {
                                validity.reach() == validity::Reach::AllLevels
                                    && validity.region() == validity::Region::Global
                            })
                    })
                    .cloned()
                    .collect();
            }
            let standard = match chosen.is_empty() {
                true => trial::Standard::Empty,
                false => {
                    self.append(lp, pool, local, shared, chosen, context.settings())?;
                    self.output.ledger.show(families);
                    trial::Standard::Appended
                }
            };
            for pooled in &pooled {
                pooled.show(self.output.ledger.appended());
            }
            let hold_trial = self.tableau.check.hold(held, standard);
            if !hold_trial {
                for (slot, ticks) in self.tableau.pending_tableau_ticks.drain(..) {
                    self.cursor.scheduler.observe_separation(slot, ticks, 0);
                }
            }
            self.cursor.stage = match (standard, hold_trial) {
                (trial::Standard::Appended, _) => {
                    self.count(shared);
                    round::Stage::Resolving { pivots: 0 }
                }
                (trial::Standard::Empty, true) => round::Stage::Trying { pivots: 0 },
                (trial::Standard::Empty, false)
                    if self
                        .tableau
                        .gate
                        .stall(context.gomory().room, context.families()) =>
                {
                    round::Stage::fresh()
                }
                (trial::Standard::Empty, false) => {
                    self.cursor.scheduler.finish_round(
                        work::Units::new(0),
                        0.0,
                        1.0,
                        scheduler::GridStep::None,
                    );
                    let settings = context.settings();
                    return Ok((
                        self.end(lp, pool, objective, shared, batch::Ending::Empty, settings)?,
                        taken,
                    ));
                }
            };

            Ok((round::Advanced::Continuing, taken))
        }

        pub(super) fn resolve<S: shared::Shared>(
            &mut self,
            step: round::Step<'_, S>,
            pivots: u64,
        ) -> Result<(round::Advanced, work::Units), invariant::Error> {
            let round::Step {
                lp,
                pool,
                objective,
                chunk,
                shared,
                context,
                ..
            } = step;
            let purge = context.settings().purge;
            let left = self.spec.cap.saturating_sub(pivots);
            if left == 0 {
                let ending = batch::Ending::Capped;
                return Ok((
                    self.end(lp, pool, objective, shared, ending, context.settings())?,
                    work::Units::new(0),
                ));
            }

            let pace = job::Pace::new(shared.job(), control::Point::RootRound, context.grain());
            let rc_cutoff = (self.spec.place == batch::Place::Root
                && context.settings().root_fixing == cut_settings::RootFixing::On
                && shared.record().sink().is_none())
            .then(|| {
                shared
                    .value()
                    .and_then(|value| objective.cutoff(value, shared.level().position()))
            })
            .flatten();
            let (solved, rc_changes, rc_scanned) = chunk.solve_fixing(
                lp,
                objective,
                shared,
                chunk::Call {
                    weights: context.weights(),
                    target: context.grain().units(),
                    left,
                    asking: solve::Bound::Each,
                    pace: &pace,
                },
                rc_cutoff,
            )?;
            let mut fix_work = work::Units::new(0);
            if rc_scanned > 0 {
                shared.count(tally::Tally::fixing(rc_scanned));
                fix_work = fix_work.add(context.weights().fixed(rc_scanned));
            }
            let (chunked, spent) = (solved.chunked, solved.spent);
            if self.spec.place == batch::Place::Root
                && self.tableau.resolve_source == round::ResolveSource::Gomory
            {
                self.tableau.gomory_work = self.tableau.gomory_work.add(spent.work());
            }
            let pivots = pivots.saturating_add(spent.pivots());
            match chunked {
                chunk::Chunked::Unfinished(_) if pivots < self.spec.cap => {
                    self.cursor.stage = round::Stage::Resolving { pivots };
                }
                chunk::Chunked::Optimal { vertex, bound } => {
                    self.output.ledger.observe(&vertex);
                    let settings = context.settings();
                    let weighing =
                        standing::Weighing::new(&settings, shared.value(), shared.bound());
                    let resolved = ledger::Resolved::new(
                        &self.cursor.standing,
                        objective,
                        &bound,
                        &weighing,
                        pivots,
                    );
                    let before_bound = self.cursor.standing.bound(objective);
                    let before_approx = self.cursor.standing.reached().value().approximate();
                    let reference = self.cursor.standing.reference(objective, &weighing);
                    self.cursor
                        .standing
                        .solved(objective, vertex, bound, &weighing, settings.gain);
                    let after_bound = self.cursor.standing.bound(objective);
                    let after_approx = self.cursor.standing.reached().value().approximate();
                    let dual_delta = (after_approx - before_approx).max(0.0);
                    let grid_stepped = match (before_bound, after_bound) {
                        (Some(was), Some(now)) if now > was => scheduler::GridStep::Stepped,
                        (None, Some(_)) => scheduler::GridStep::Stepped,
                        _ => scheduler::GridStep::None,
                    };
                    self.cursor.scheduler.finish_round(
                        spent.work(),
                        dual_delta,
                        reference,
                        grid_stepped,
                    );
                    if self.spec.place == batch::Place::Root
                        && self.tableau.resolve_source == round::ResolveSource::Gomory
                    {
                        self.tableau.resolve_source = round::ResolveSource::Standard;
                        if grid_stepped == scheduler::GridStep::Stepped {
                            self.tableau.gomory_grid = round::GridProgress::Stepped;
                        }
                    }
                    resolved.show(lp, self.cursor.standing.stalls() > 0);
                    if self.spec.place == batch::Place::Root {
                        shared.record().event(record::Event::Reached {
                            after: bound.value(),
                        });
                    }
                    if !rc_changes.is_empty() {
                        match fixing::apply(
                            lp,
                            shared,
                            context,
                            &mut self.tableau.boxes,
                            &rc_changes,
                            trail::Reason::ReducedCost(shared.level().id()),
                        )? {
                            fixing::Applied::Empty(work) => {
                                self.tableau.check.forget();
                                return Ok((
                                    round::Advanced::Ended(round::Harvest::empty(
                                        self.cursor.standing.bound(objective),
                                    )),
                                    spent.work().add(fix_work).add(work),
                                ));
                            }
                            fixing::Applied::Tightened(work) => {
                                self.tableau.tableau = None;
                                fix_work = fix_work.add(work);
                            }
                            fixing::Applied::Unchanged(work) => {
                                fix_work = fix_work.add(work);
                            }
                        }
                    }
                    let found = match shared.value() {
                        Some(value) if self.cursor.incumbent != Some(value) => counters::Found::New,
                        Some(_) | None => counters::Found::Same,
                    };
                    self.cursor.incumbent = shared.value();
                    let fresh = std::mem::take(&mut self.output.fresh);
                    let held = purging::Purging::new(pool).aged(lp, purge, &fresh, found);
                    self.output.held.extend(held);
                    match self.tableau.check.holds()
                        && !self.cursor.standing.closed(objective, shared.value())
                    {
                        true => self.cursor.stage = round::Stage::Trying { pivots: 0 },
                        false => self.tableau.check.forget(),
                    }
                }
                chunk::Chunked::Unfinished(_) | chunk::Chunked::Ended | chunk::Chunked::Faulted => {
                    self.tableau.check.forget();
                    let ending = match chunked {
                        chunk::Chunked::Unfinished(_) => batch::Ending::Capped,
                        _ => batch::Ending::Unsolved,
                    };
                    return Ok((
                        self.end(lp, pool, objective, shared, ending, context.settings())?,
                        spent.work(),
                    ));
                }
            }

            Ok((round::Advanced::Continuing, spent.work().add(fix_work)))
        }

        pub(super) fn trying<S: shared::Shared>(
            &mut self,
            step: round::Step<'_, S>,
            pivots: u64,
        ) -> Result<(round::Advanced, work::Units), invariant::Error> {
            let round::Step {
                lp,
                pool,
                mut local,
                objective,
                chunk,
                shared,
                context,
            } = step;
            let before = self.cursor.standing.reached();
            let allowance = context
                .gomory()
                .room
                .allowance((self.spec.rooted, self.cursor.spent))
                .or_else(|| {
                    (self.spec.place == batch::Place::Root && self.spec.lp_rooted.get() > 0).then(
                        || {
                            self.cursor
                                .scheduler
                                .gomory_allowance(self.spec.lp_rooted, 1, 4)
                        },
                    )
                });
            Ok(
                match self.tableau.check.advance(
                    trial::CheckStep {
                        lp,
                        objective,
                        chunk: *chunk,
                        context,
                        cap: self.spec.cap,
                        pivots,
                        allowance,
                        before: &before,
                    },
                    shared,
                )? {
                    trial::Checked::Going { pivots, work } => {
                        self.tableau.gomory_work = self.tableau.gomory_work.add(work);
                        self.cursor.stage = round::Stage::Trying { pivots };
                        (round::Advanced::Continuing, work)
                    }
                    trial::Checked::Kept {
                        cuts,
                        selection,
                        raised,
                        standard,
                        work,
                    } => {
                        for (slot, ticks) in self.tableau.pending_tableau_ticks.drain(..) {
                            self.cursor.scheduler.observe_separation(slot, ticks, 0);
                        }
                        self.tableau.gomory_work = self.tableau.gomory_work.add(work);
                        let mut taken = cuts.iter().peekable();
                        let purge = context.settings().purge;
                        let lineage = lp.lineage().clone();
                        let lent = local.as_deref_mut().map(|store| (store, &lineage));
                        let (records, refused): (Vec<_>, Vec<_>) = pool
                            .record(*selection, self.cursor.standing.rounds(), purge, lent)
                            .into_iter()
                            .partition(|(_, cut)| taken.next_if(|next| *next == cut).is_some());
                        for (at, _) in refused {
                            round::Round::refused(pool, local.as_deref_mut(), at);
                        }
                        self.append(lp, pool, local, shared, records, context.settings())?;
                        let stepped = match (self.cursor.standing.bound(objective), raised) {
                            (Some(was), Some(now)) => now > was,
                            (None, Some(_)) => true,
                            _ => false,
                        };
                        if stepped {
                            self.tableau.gomory_grid = round::GridProgress::Stepped;
                        }
                        if let Some(raised) =
                            raised.filter(|_| self.spec.place == batch::Place::Root)
                        {
                            shared.raise(proof::Proven::Bound(raised));
                        }
                        self.output.ledger.show(context.families());
                        if standard == trial::Standard::Empty {
                            self.count(shared);
                        }
                        if self.spec.place == batch::Place::Root {
                            self.tableau.gomory_passes =
                                self.tableau.gomory_passes.saturating_add(1);
                            self.tableau.resolve_source = round::ResolveSource::Gomory;
                            let half_rooted =
                                self.cursor
                                    .scheduler
                                    .gomory_allowance(self.spec.lp_rooted, 1, 2);
                            let within_work = self.spec.lp_rooted.get() == 0
                                || self.tableau.gomory_grid == round::GridProgress::Stepped
                                || self.tableau.gomory_work.get() <= half_rooted.get();
                            if self.tableau.gomory_passes < context.gomory().max_passes.get()
                                && within_work
                            {
                                self.tableau.gate.rearm();
                            }
                        }
                        self.cursor.stage = round::Stage::Resolving { pivots: 0 };
                        (round::Advanced::Continuing, work)
                    }
                    trial::Checked::Rejected { standard, work } => {
                        self.tableau.pending_tableau_ticks.clear();
                        self.tableau.gomory_work = self.tableau.gomory_work.add(work);
                        match standard {
                            trial::Standard::Appended => (round::Advanced::Continuing, work),
                            trial::Standard::Empty => (
                                self.end(
                                    lp,
                                    pool,
                                    objective,
                                    shared,
                                    batch::Ending::Empty,
                                    context.settings(),
                                )?,
                                work,
                            ),
                        }
                    }
                },
            )
        }

        pub(super) fn estimate(
            lp: &lp::NodeLp,
            context: context::Context,
            gate: gate::Gate,
        ) -> work::Units {
            let waits = gate == gate::Gate::Waiting
                && matches!(context.gomory().room, gomory_settings::Room::Share(_));
            if !waits {
                return work::Units::new(0);
            }
            let scan = lp.setup(context.weights()).setup();

            scan.add(scan)
        }
    }
}
mod trial {
    //! Trial-copy progress check and test cutoff proposal in one module, because they verify candidate rounds before committing to the node LP.

    use milp_simplex::{bound, outcome, solve};

    use crate::control::{self, job, tally, work};
    use crate::cut;
    use crate::cut::context;
    use crate::cut::gomory;
    use crate::cut::pool::selection;
    #[cfg(any(test, feature = "testing"))]
    use crate::cut::pool::{self, counters, row};
    #[cfg(any(test, feature = "testing"))]
    use crate::cut::settings::{self, purge};
    use crate::invariant;
    #[cfg(any(test, feature = "testing"))]
    use crate::lp::boxes;
    use crate::lp::{self, accounting, chunk, objective, vertex};
    #[cfg(any(test, feature = "testing"))]
    use crate::model::column;
    use crate::model::value;
    use crate::space::shared;

    #[derive(Debug)]
    pub(crate) struct Trial {
        lp: lp::NodeLp,
        chunk: chunk::Chunk,
        pending: Pending,
        built: work::Units,
        work: work::Units,
        pivots: u64,
    }

    impl Trial {
        pub(crate) fn new(
            from: &lp::NodeLp,
            objective: &objective::Objective,
            chunk: chunk::Chunk,
            pending: Pending,
            weights: work::Weights,
        ) -> Result<(Trial, work::Units, tally::Tally), invariant::Error> {
            let mut lp = from.trial(objective)?;
            let mut taken: Vec<cut::Cut> = Vec::new();
            for cut in pending.cuts() {
                let validity = cut
                    .proof()
                    .validity()
                    .ok_or_else(|| invariant::Error::new(&"cut::trial"))?;
                if matches!(
                    lp.append(cut.terms(), cut.upper(), validity, None)?,
                    lp::Appended::Applied(_)
                ) {
                    taken.push(cut.clone());
                }
            }
            let spent = lp.spent(weights, lp::Reading::start());
            let read = lp.setup(weights);
            let work = spent.work().add(read.setup());
            let tally = spent.tally().add(tally::Tally::scan(read.scanned()));

            Ok((
                Trial {
                    lp,
                    chunk,
                    pending: pending.keeping(taken),
                    built: work,
                    work,
                    pivots: spent.pivots(),
                },
                work,
                tally,
            ))
        }

        pub(crate) fn pending(&self) -> &Pending {
            &self.pending
        }

        pub(crate) fn built(&self) -> work::Units {
            self.built
        }

        pub(crate) fn work(&self) -> work::Units {
            self.work
        }

        pub(crate) fn pivots(&self) -> u64 {
            self.pivots
        }

        pub(crate) fn step(
            &mut self,
            weights: work::Weights,
            (target, pace): (work::Units, &job::Pace),
            left: u64,
        ) -> Result<(chunk::Chunked, accounting::Spent, Option<work::Units>), invariant::Error>
        {
            let at = || invariant::Error::new(&"cut::round::trial");
            let before = self.lp.counters();
            let (pivots, sizing) = self.chunk.pivots(target, left, self.chunk.held(pace));

            let chunked = match self
                .lp
                .engine_mut()
                .solve(solve::Request {
                    budget: solve::Budget { pivots },
                    cutoff: None,
                    bound: solve::Bound::Asked,
                })
                .map_err(|_| at())?
            {
                outcome::Outcome::Unsolved(outcome::Unsolved {
                    cause: outcome::Cause::Budget,
                    bound,
                }) => chunk::Chunked::Unfinished(bound),
                outcome::Outcome::Optimal(view) => match view.safe().map_err(|_| at())? {
                    Some(bound) => chunk::Chunked::Optimal {
                        vertex: vertex::Vertex::new(
                            view.values().map(|(_, value)| value).collect(),
                        ),
                        bound,
                    },
                    None => chunk::Chunked::Ended,
                },
                outcome::Outcome::Unsolved(_)
                | outcome::Outcome::Infeasible(_)
                | outcome::Outcome::Cutoff(_) => chunk::Chunked::Ended,
            };
            let spent = self.lp.spent(weights, before);
            self.chunk.learn(&spent, pace);
            self.work = self.work.add(spent.work());
            self.pivots = self.pivots.saturating_add(spent.pivots());

            Ok((chunked, spent, sizing.piece(&spent)))
        }

        pub(crate) fn into_pending(self) -> Pending {
            self.pending
        }
    }

    pub(crate) struct CheckStep<'a> {
        pub(crate) lp: &'a lp::NodeLp,
        pub(crate) objective: &'a objective::Objective,
        pub(crate) chunk: chunk::Chunk,
        pub(crate) context: context::Context,
        pub(crate) cap: u64,
        pub(crate) pivots: u64,
        pub(crate) allowance: Option<work::Units>,
        pub(crate) before: &'a bound::Safe,
    }

    #[derive(Debug, Default)]
    pub(crate) struct Check {
        pending: Option<Pending>,
        trial: Option<Trial>,
        allowance: Option<work::Units>,
    }

    impl Check {
        pub(crate) fn hold(
            &mut self,
            held: Option<selection::Selection>,
            standard: Standard,
        ) -> bool {
            self.pending = held.map(|selection| Pending::new(selection, standard));
            self.pending.is_some()
        }

        pub(crate) fn holds(&self) -> bool {
            self.pending.is_some()
        }

        pub(crate) fn forget(&mut self) {
            self.pending = None;
            self.trial = None;
            self.allowance = None;
        }

        pub(crate) fn advance(
            &mut self,
            step: CheckStep<'_>,
            shared: &mut impl shared::Shared,
        ) -> Result<Checked, invariant::Error> {
            let Some(trial) = self.trial.as_mut() else {
                let pending = self
                    .pending
                    .take()
                    .ok_or_else(|| invariant::Error::new(&"cut::round::check"))?;
                let (trial, work, tally) = Trial::new(
                    step.lp,
                    step.objective,
                    step.chunk,
                    pending,
                    step.context.weights(),
                )?;
                shared.count(tally);
                shared.count(tally::Tally::opened(work));
                self.trial = Some(trial);
                self.allowance = step.allowance;
                return Ok(Checked::Going {
                    pivots: step.pivots,
                    work,
                });
            };
            let left = step.cap.saturating_sub(step.pivots);
            let spent = self
                .allowance
                .is_some_and(|allowance| trial.work() >= allowance);
            if left == 0 || spent {
                return self.judge(
                    step.objective,
                    step.context,
                    step.before,
                    None,
                    work::Units::new(0),
                );
            }

            let pace = job::Pace::new(
                shared.job(),
                control::Point::RootRound,
                step.context.grain(),
            );
            let (chunked, spent, piece) = trial.step(
                step.context.weights(),
                (step.context.grain().units(), &pace),
                left,
            )?;
            shared.count(spent.tally());
            if let Some(piece) = piece {
                shared.count(tally::Tally::opened(piece));
            }
            let pivots = step.pivots.saturating_add(spent.pivots());
            let within = self
                .allowance
                .is_none_or(|allowance| trial.work() < allowance);
            let reached = match chunked {
                chunk::Chunked::Unfinished(_) if pivots < step.cap && within => {
                    return Ok(Checked::Going {
                        pivots,
                        work: spent.work(),
                    });
                }
                chunk::Chunked::Optimal { bound, .. } => Some(bound),
                chunk::Chunked::Unfinished(_) | chunk::Chunked::Ended | chunk::Chunked::Faulted => {
                    None
                }
            };

            self.judge(
                step.objective,
                step.context,
                step.before,
                reached,
                spent.work(),
            )
        }

        fn judge(
            &mut self,
            objective: &objective::Objective,
            context: context::Context,
            before: &bound::Safe,
            reached: Option<bound::Safe>,
            work: work::Units,
        ) -> Result<Checked, invariant::Error> {
            let trial = self
                .trial
                .take()
                .ok_or_else(|| invariant::Error::new(&"cut::round::check::judge"))?;
            self.allowance = None;
            let verdict = match &reached {
                Some(after) => context.gomory().progress.judge(objective, before, after),
                None => gomory::Verdict::Rejected,
            };
            tracing::debug!(
                family = "gomory",
                verdict = verdict.name(),
                cuts = trial.pending().cuts().len(),
                before = before.value().approximate(),
                after = reached.map(|after| after.value().approximate()),
                pivots = trial.pivots(),
                work = trial.work().get(),
                built = trial.built().get(),
                "tried"
            );

            let pending = trial.into_pending();
            let standard = pending.standard();
            Ok(match verdict {
                gomory::Verdict::Kept => {
                    let (cuts, selection) = pending.into_parts();
                    Checked::Kept {
                        cuts,
                        selection: Box::new(selection),
                        raised: reached.and_then(|after| objective.bound(&after)),
                        standard,
                        work,
                    }
                }
                gomory::Verdict::Rejected => Checked::Rejected { standard, work },
            })
        }
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    pub(crate) enum Checked {
        Going {
            pivots: u64,
            work: work::Units,
        },
        Kept {
            cuts: Vec<cut::Cut>,
            selection: Box<selection::Selection>,
            raised: Option<value::Value>,
            standard: Standard,
            work: work::Units,
        },
        Rejected {
            standard: Standard,
            work: work::Units,
        },
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    pub(crate) struct Pending {
        cuts: Vec<cut::Cut>,
        selection: selection::Selection,
        standard: Standard,
    }

    impl Pending {
        pub(crate) fn new(selection: selection::Selection, standard: Standard) -> Pending {
            Pending {
                cuts: selection.cuts().to_vec(),
                selection,
                standard,
            }
        }

        pub(crate) fn cuts(&self) -> &[cut::Cut] {
            &self.cuts
        }

        pub(crate) fn standard(&self) -> Standard {
            self.standard
        }

        pub(crate) fn keeping(self, cuts: Vec<cut::Cut>) -> Pending {
            Pending { cuts, ..self }
        }

        pub(crate) fn into_parts(self) -> (Vec<cut::Cut>, selection::Selection) {
            (self.cuts, self.selection)
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub(crate) enum Standard {
        Appended,
        Empty,
    }

    #[cfg(any(test, feature = "testing"))]
    pub(crate) struct Proposal<'a> {
        lp: &'a lp::NodeLp,
        objective: &'a objective::Objective,
        boxes: &'a boxes::Boxes,
    }

    #[cfg(any(test, feature = "testing"))]
    impl<'a> Proposal<'a> {
        pub(crate) fn new(
            lp: &'a lp::NodeLp,
            objective: &'a objective::Objective,
            boxes: &'a boxes::Boxes,
        ) -> Proposal<'a> {
            Proposal {
                lp,
                objective,
                boxes,
            }
        }

        pub(crate) fn with(
            &self,
            chosen: Vec<(cut::RowRef, cut::Cut)>,
            pool: &mut pool::CutPool,
            shared: &impl shared::Shared,
            round: u64,
            purge: purge::Purge,
        ) -> Vec<(cut::RowRef, cut::Cut)> {
            let proposed = match settings::Cutoff::current() {
                settings::Cutoff::Proposed => self.cut(shared),
                settings::Cutoff::Off => None,
            };
            let Some(proposed) = proposed.filter(|cut| pool.seen(cut) == row::Seen::Fresh) else {
                return chosen;
            };
            let selection = selection::Selection::new(
                vec![proposed],
                Vec::new(),
                Vec::new(),
                counters::Counters::default(),
            );

            [chosen, pool.record(selection, round, purge, None)].concat()
        }

        fn cut(&self, shared: &impl shared::Shared) -> Option<cut::Cut> {
            let value = shared.value()?;
            let formulation = self.lp.formulation();
            let problem = formulation.problem();
            let level = problem.objectives().level(self.objective.level())?;
            let listed = problem.objectives().objective(level.objective())?;
            let mut terms = listed
                .terms()
                .iter()
                .filter(|(_, value)| *value != 0)
                .map(|(col, value)| {
                    let id = formulation.column(*col)?;
                    (formulation.map().integrality(id) == Some(column::Integrality::Integer))
                        .then_some((id, *value))
                })
                .collect::<Option<Vec<_>>>()?;
            terms.sort();
            if terms.is_empty() {
                return None;
            }
            let upper = self.objective.cutoff(value, self.objective.position())?;

            Some(cut::Cut::new(
                terms,
                upper,
                cut::Family::Mir,
                pool::Proof::LevelRow {
                    cutoff: shared.at_cutoff(),
                    boxes: self.boxes.validity(),
                },
            ))
        }
    }
}

use milp_simplex::bound;

use crate::control::work;
use crate::cut::pool::{counters, selection};
use crate::cut::{base, context, gomory, local, pool, scheduler, separation};
use crate::lp::{self, boxes, chunk, objective, pivots, vertex};
use crate::model::{level, value};
use crate::space::shared;
use crate::{cut, invariant};

/// Inputs required to construct a root [`Round`] directly from a level's first LP optimum.
pub struct Start<'a, B> {
    /// Active node LP standing at the level's root optimum.
    pub lp: &'a lp::NodeLp,
    /// Running objective priority level.
    pub level: level::Id,
    /// Level-entry column and row boxes over which cuts are derived.
    pub boxes: boxes::Boxes,
    /// Primal LP optimum at the root.
    pub point: vertex::Vertex,
    /// Safe dual bound at the root LP optimum.
    pub bound: bound::Safe,
    /// Root work already spent on this level prior to opening the cut loop.
    pub rooted: work::Units,
    /// Pivot cap for each re-solve inside the loop.
    pub cap: pivots::Pivots,
    /// Base-row recipe source.
    pub source: &'a B,
    /// Immutable cut-loop context.
    pub context: context::Context,
}

/// Deterministic, action-stepped cutting-plane loop for a level's root (or a search node).
///
/// Each [`Round::advance`] call performs one bounded action—separating families, appending cuts,
/// resolving a simplex chunk, or checking a Gomory trial copy—without inspecting the wall clock
/// or remaining budget.
#[derive(Debug)]
pub struct Round {
    spec: RoundSpec,
    tableau: TableauState,
    cursor: RoundCursor,
    output: RoundOutput,
}

impl Round {
    const SLACK: u64 = 5;

    /// Opens a root cutting-plane loop by preparing separation immediately from `start`.
    ///
    /// Returns `None` only if preparation is interrupted (unreachable when no job limit is active).
    pub fn new<B: base::BaseSource>(start: Start<'_, B>) -> Option<Round> {
        let separation = separation::Separation::new(
            start.lp.formulation(),
            start.level,
            &start.boxes,
            start.source,
            (start.context, &mut separation::state::Progress::idle()),
        )?;

        Some(Round::of(
            start.lp,
            start.boxes,
            start.point,
            (start.bound, start.rooted),
            start.cap,
            separation,
        ))
    }

    /// Attaches the initial root LP solve work used to evaluate [`crate::cut::settings::WorkCap`].
    pub fn with_lp_rooted(mut self, lp_rooted: work::Units) -> Round {
        self.spec.lp_rooted = lp_rooted;
        self.cursor.scheduler =
            scheduler::FamilyScheduler::new(scheduler::ContextMode::Root, lp_rooted);
        self
    }

    /// Records pre-loop preparation work toward [`crate::cut::settings::WorkCap`].
    pub fn seed_spent(&mut self, spent: work::Units) {
        self.cursor.prepared = self.cursor.prepared.add(spent);
    }

    /// Consumes the root loop and returns reusable [`separation::Separators`] for node rounds.
    pub fn into_separators(self) -> separation::Separators {
        separation::Separators::new(self.tableau.boxes, self.spec.separation)
    }

    /// Returns the row-separation nonzeros counted toward the loop's reading cap so far.
    pub fn touched(&self) -> u64 {
        self.cursor.reading.rows()
    }

    /// Returns whether a cutting-plane round is currently mid-flight across actions.
    pub fn midway(&self) -> bool {
        self.cursor.stage.midway()
    }

    /// Returns the number of rounds that have appended cuts so far.
    pub fn rounds(&self) -> u64 {
        self.cursor.standing.rounds()
    }

    /// Returns globally valid implied-bound cuts chosen in the last round for debug verification.
    #[cfg(debug_assertions)]
    pub fn implied(&self) -> &[cut::Cut] {
        &self.output.implied
    }

    /// Executes one bounded root-loop action and returns progress and work spent.
    ///
    /// Fails with [`invariant::Error`] on LP engine, deactivation, or validity invariant faults.
    pub fn advance(
        &mut self,
        lp: &mut lp::NodeLp,
        pool: &mut pool::CutPool,
        objective: &objective::Objective,
        chunk: &mut chunk::Chunk,
        shared: &mut impl shared::Shared,
        context: context::Context,
    ) -> Result<(Advanced, Taken), invariant::Error> {
        self.step(Step {
            lp,
            pool,
            local: None,
            objective,
            chunk,
            shared,
            context,
        })
    }

    pub(crate) fn of(
        lp: &lp::NodeLp,
        boxes: boxes::Boxes,
        point: vertex::Vertex,
        (bound, rooted): (bound::Safe, work::Units),
        cap: pivots::Pivots,
        separation: separation::Separation,
    ) -> Round {
        let reading = gate::Reading::new(separation.touched());
        let limit = counters::Limit::new(lp.formulation());
        let ledger = ledger::Ledger::new(lp);

        let standing = standing::Standing::new(point, bound);
        let scheduler = scheduler::FamilyScheduler::new(scheduler::ContextMode::Root, rooted);

        Round {
            spec: RoundSpec {
                separation,
                cap: u64::from(cap),
                limit,
                rooted,
                lp_rooted: rooted,
                place: batch::Place::Root,
            },
            tableau: TableauState {
                boxes,
                tableau: None,
                gate: gate::Gate::Waiting,
                gomory_passes: 0,
                cglp_pass: CglpPass::Pending,
                gomory_work: work::Units::new(0),
                gomory_grid: GridProgress::Unstepped,
                resolve_source: ResolveSource::Standard,
                isolation: separation::GomoryIsolation::Apart,
                pending_tableau_ticks: Vec::new(),
                pass: None,
                check: trial::Check::default(),
            },
            cursor: RoundCursor {
                standing,
                scheduler,
                allocation: None,
                stage: Stage::fresh(),
                reading,
                spent: work::Units::new(0),
                prepared: work::Units::new(0),
                incumbent: None,
                persisted: selection::Persisted::default(),
                promoted: false,
            },
            output: RoundOutput {
                ledger,
                held: Vec::new(),
                fresh: Vec::new(),
                #[cfg(debug_assertions)]
                implied: Vec::new(),
            },
        }
    }

    pub(crate) fn at_node(
        lp: &lp::NodeLp,
        (boxes, tableau): (boxes::Boxes, Option<boxes::Boxes>),
        point: vertex::Vertex,
        bound: bound::Safe,
        cap: pivots::Pivots,
        separation: separation::Separation,
        stalls: u64,
    ) -> Round {
        let mut round = Round::of(
            lp,
            boxes,
            point,
            (bound, work::Units::new(0)),
            cap,
            separation,
        );
        round.cursor.standing = round.cursor.standing.clone().stalling(stalls);
        round.cursor.scheduler =
            scheduler::FamilyScheduler::new(scheduler::ContextMode::TreeNode, work::Units::new(0));
        round.spec.place = batch::Place::Node;
        round.tableau.tableau = tableau;
        round
    }

    pub(crate) fn boxes(&self) -> &boxes::Boxes {
        &self.tableau.boxes
    }

    pub(crate) fn take_held(&mut self) -> Vec<cut::PoolRef> {
        std::mem::take(&mut self.output.held)
    }
}

/// Outcome of one [`Round::advance`] or [`crate::cut::node::NodeRound::advance`] action.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Advanced {
    /// More actions remain before the cutting-plane loop terminates.
    Continuing,
    /// The loop terminated, yielding its final [`Harvest`].
    Ended(Harvest),
}

/// Proven dual bound harvested when a cutting-plane loop finishes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Harvest {
    bound: Option<value::Value>,
    empty: bool,
}

impl Harvest {
    /// Wraps an optional proven level bound.
    pub fn new(bound: Option<value::Value>) -> Harvest {
        Harvest {
            bound,
            empty: false,
        }
    }

    /// Creates a harvest signaling that root bound tightening emptied the level's box.
    pub fn empty(bound: Option<value::Value>) -> Harvest {
        Harvest { bound, empty: true }
    }

    /// Returns the proven bound on the level's grid (or exact if gridless), if available.
    pub fn bound(&self) -> Option<value::Value> {
        self.bound
    }

    /// Returns `true` when root bound tightening and propagation proved the root box empty.
    pub fn is_empty(&self) -> bool {
        self.empty
    }
}

/// Tracing-target gate enabling optional diagnostic cut-loop profiling reads.
///
/// Profiling is active only when a tracing subscriber enables [`Profile::TARGET`] at `TRACE`
/// level while keeping [`Profile::GUARD`] disabled.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Profile;

impl Profile {
    /// Tracing target enabled by profiling subscribers.
    pub const TARGET: &'static str = "cut_profile";
    /// Guard target that remains disabled unless a catch-all trace filter is active.
    pub const GUARD: &'static str = "unprofiled";

    /// Returns whether profiling diagnostics are currently enabled.
    pub fn on() -> bool {
        tracing::enabled!(target: Profile::TARGET, tracing::Level::TRACE)
            && !tracing::enabled!(target: Profile::GUARD, tracing::Level::TRACE)
    }
}

/// Tracks consecutive re-solved rounds during which each appended cut remained strictly slack.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Slack {
    cuts: Vec<(cut::Cut, u64)>,
}

impl Slack {
    /// Starts tracking `cut` with a zero slack streak.
    pub fn push(&mut self, cut: cut::Cut) {
        self.cuts.push((cut, 0));
    }

    /// Updates every tracked cut's slack streak at a newly solved LP optimum `point`.
    pub fn observe(&mut self, point: &vertex::Vertex) {
        self.cuts = std::mem::take(&mut self.cuts)
            .into_iter()
            .map(
                |(cut, streak)| match cut.activity(point) < cut.upper() as f64 - 1e-6 {
                    true => (cut, streak + 1),
                    false => (cut, 0),
                },
            )
            .collect();
    }

    /// Returns a histogram of slack streak counts from `0..=longest` (clamping longer streaks into
    /// the last bucket).
    pub fn histogram(&self, longest: u64) -> Vec<u64> {
        (0..=longest)
            .map(|streak| {
                self.cuts
                    .iter()
                    .filter(|(_, at)| *at == streak || (streak == longest && *at > longest))
                    .count() as u64
            })
            .collect()
    }

    /// Counts cuts that have remained slack for at least `rounds` consecutive optima.
    pub fn count(&self, rounds: u64) -> u64 {
        self.cuts
            .iter()
            .filter(|(_, streak)| *streak >= rounds)
            .count() as u64
    }
}

/// In-flight execution phase within one round of a [`Round`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Stage {
    /// Running separator families starting at `next`, accumulating `found` passes.
    Separating {
        /// Separation passes already completed in the current round.
        found: Vec<separation::Separated>,
        /// Next cut family to execute.
        next: cut::Family,
    },
    /// Re-solving the node LP after appending cuts, having spent `pivots` pivots so far.
    Resolving {
        /// Cumulative pivots spent on the current re-solve.
        pivots: u64,
    },
    /// Solving a trial LP copy for a Gomory progress check, having spent `pivots` pivots so far.
    Trying {
        /// Cumulative pivots spent on the trial copy solve.
        pivots: u64,
    },
}

impl Stage {
    /// Returns the initial stage at the start of a new round.
    pub fn fresh() -> Stage {
        Stage::Separating {
            found: Vec::new(),
            next: cut::Family::FIRST,
        }
    }

    /// Returns whether the round has already started separating or solving.
    pub fn midway(&self) -> bool {
        match self {
            Stage::Separating { found, next } => !found.is_empty() || *next != cut::Family::FIRST,
            Stage::Resolving { .. } | Stage::Trying { .. } => true,
        }
    }
}

/// Deterministic work spent by one loop action, separating total work from work set aside.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Taken {
    work: work::Units,
    apart: work::Units,
}

impl Taken {
    /// Creates a [`Taken`] record whose full work is visible to slice scheduling.
    pub fn seen(work: work::Units) -> Taken {
        Taken::new(work, work::Units::new(0))
    }

    /// Returns total deterministic work spent by the action.
    pub fn work(&self) -> work::Units {
        self.work
    }

    /// Returns the portion of [`Taken::work`] set aside from slice scheduling.
    pub fn apart(&self) -> work::Units {
        self.apart
    }

    pub(crate) fn new(work: work::Units, apart: work::Units) -> Taken {
        Taken { work, apart }
    }

    pub(crate) fn aside(work: work::Units) -> Taken {
        Taken::new(work, work)
    }
}

pub(crate) struct Step<'a, S> {
    pub(crate) lp: &'a mut lp::NodeLp,
    pub(crate) pool: &'a mut pool::CutPool,
    pub(crate) local: Option<&'a mut local::Local>,
    pub(crate) objective: &'a objective::Objective,
    pub(crate) chunk: &'a mut chunk::Chunk,
    pub(crate) shared: &'a mut S,
    pub(crate) context: context::Context,
}

#[derive(Debug)]
struct RoundSpec {
    separation: separation::Separation,
    cap: u64,
    limit: counters::Limit,
    rooted: work::Units,
    lp_rooted: work::Units,
    place: batch::Place,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GridProgress {
    Unstepped,
    Stepped,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ResolveSource {
    Standard,
    Gomory,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CglpPass {
    Pending,
    Ran,
}

#[derive(Debug)]
struct TableauState {
    boxes: boxes::Boxes,
    tableau: Option<boxes::Boxes>,
    gate: gate::Gate,
    gomory_passes: u32,
    cglp_pass: CglpPass,
    gomory_work: work::Units,
    gomory_grid: GridProgress,
    resolve_source: ResolveSource,
    isolation: separation::GomoryIsolation,
    pending_tableau_ticks: Vec<(scheduler::Slot, work::Units)>,
    pass: Option<gomory::pass::Pass>,
    check: trial::Check,
}

#[derive(Debug)]
struct RoundCursor {
    standing: standing::Standing,
    scheduler: scheduler::FamilyScheduler,
    allocation: Option<scheduler::RoundAllocation>,
    stage: Stage,
    reading: gate::Reading,
    spent: work::Units,
    prepared: work::Units,
    incumbent: Option<value::Value>,
    persisted: selection::Persisted,
    promoted: bool,
}

#[derive(Debug)]
struct RoundOutput {
    ledger: ledger::Ledger,
    held: Vec<cut::PoolRef>,
    fresh: Vec<cut::PoolRef>,
    #[cfg(debug_assertions)]
    implied: Vec<cut::Cut>,
}

#[cfg(test)]
mod tests {
    mod lifecycle {
        mod freed {
            use milp_simplex::{bound, row};

            use crate::cut::fixture;
            use crate::cut::gomory::settings;
            use crate::cut::gomory::tests::program;
            use crate::cut::round::tests;
            use crate::cut::round::tests::looping::driven;
            use crate::model::column;
            use crate::testing::rng;

            // The root loop over programs with some sides left free, each stated instead by a row of its
            // own, so the points are the program's: every family reads a free side as free, the tableau's
            // among them, and every cut either loop appends holds at every point. Some loops still append
            // cuts, so the families run over free sides rather than refusing every program.
            #[test]
            fn a_root_loop_over_free_sides_appends_only_valid_cuts() {
                let mut rng = rng::Rng::new(83, 0);
                let (mut runs, mut cut) = (0, 0);
                for _ in 0..tests::PROGRAMS {
                    let mixed = program::program(&mut rng);
                    let free: Vec<(usize, bound::Side)> = (0..mixed.columns().len())
                        .flat_map(|slot| [(slot, bound::Side::Lower), (slot, bound::Side::Upper)])
                        .filter(|_| rng.range(0, 2) == 0)
                        .collect();
                    if free.is_empty() {
                        continue;
                    }
                    let freed = mixed.freed(free);
                    let Some(run) = driven::Driven::run(
                        &freed,
                        tests::with_gomory(),
                        settings::Settings::default(),
                        1 << 40,
                    ) else {
                        continue;
                    };
                    tests::valid(&mixed, &run);
                    runs += 1;
                    cut += usize::from(!run.cuts.is_empty());
                }

                assert!(runs > 500 && cut > 50, "{runs} runs, {cut} with cuts");
            }

            // A free column whose steering box is far inside its points: x in [0, 5] with both sides free and
            // stated by rows, beside w with a coefficient of 2^40 in a row with x, which holds x's steering box
            // to [-1, 1]. A cut that read either steering side as a bound would cut off the points with x
            // above one; every cut the loop appends holds at every point, over costs of every sign.
            #[test]
            fn a_root_loop_over_a_tiny_steering_box_appends_only_valid_cuts() {
                let mut rng = rng::Rng::new(89, 0);
                let (mut runs, mut cut) = (0, 0);
                for _ in 0..200 {
                    let costs: Vec<i64> = (0..4).map(|_| rng.range(0, 10) as i64 - 5).collect();
                    let program = fixture::Mixed::costed(
                        vec![
                            (0, 5, column::Integrality::Integer),
                            (0, 3, column::Integrality::Integer),
                            (0, 3, column::Integrality::Integer),
                            (0, (1 << 13) - 1, column::Integrality::Continuous),
                        ],
                        vec![
                            (vec![2, 3, 1, 0], row::Range::AtLeast(7)),
                            (vec![1, -2, 0, 0], row::Range::AtMost(1)),
                            (vec![1, 1, 1, 0], row::Range::AtMost(7)),
                            (vec![1 << 40, 0, 0, 1 << 40], row::Range::AtMost(1 << 53)),
                        ],
                        costs,
                    );
                    let freed =
                        program.freed(vec![(0, bound::Side::Lower), (0, bound::Side::Upper)]);
                    let lp = freed.lp();
                    let x = lp.formulation().map().columns().next().unwrap().0;
                    assert_eq!(lp.trail().current(x), Some((-1, 1)));
                    let Some(run) = driven::Driven::run(
                        &freed,
                        tests::with_gomory(),
                        settings::Settings::default(),
                        1 << 40,
                    ) else {
                        continue;
                    };
                    tests::valid(&program, &run);
                    runs += 1;
                    cut += usize::from(!run.cuts.is_empty());
                }

                assert!(runs > 50, "{runs} runs, {cut} with cuts");
            }
        }

        pub(super) mod purged {
            use crate::cut;
            use crate::cut::fixture;
            use crate::cut::gomory::settings as gomory_settings;
            use crate::cut::gomory::tests::program;
            use crate::cut::pool::{self, purging, row};
            use crate::cut::round::tests;
            use crate::cut::round::tests::looping::driven;
            use crate::cut::settings::purge;
            use crate::lp::{self, column};
            use crate::model::column as core_column;
            use crate::model::value;
            use crate::testing::rng;

            // Every purge setting alone, and every one at once with re-offering and pool ages.
            fn purges() -> Vec<purge::Purge> {
                let off = purge::Purge::default();

                vec![
                    purge::Purge {
                        root: purge::Root::Basic,
                        ..off
                    },
                    purge::Purge {
                        cleanup: purge::Cleanup::New,
                        ..off
                    },
                    purge::Purge {
                        lp_age: Some(purge::Age::new(1)),
                        ..off
                    },
                    purge::Purge {
                        incumbent: purge::Incumbent::Basic,
                        dominated: purge::Dominated::Deactivated,
                        ..off
                    },
                    purge::Purge {
                        root: purge::Root::Basic,
                        cleanup: purge::Cleanup::New,
                        lp_age: Some(purge::Age::new(2)),
                        incumbent: purge::Incumbent::Basic,
                        dominated: purge::Dominated::Deactivated,
                        reoffer: purge::Reoffer::On,
                        pool_age: Some(purge::Age::new(1)),
                        start: purge::Age::new(0),
                        age_on: purge::AgeOn::NotSelected,
                    },
                ]
            }

            // The same program with no cost on its continuous columns, so every point's value is an integer,
            // as the level's grid of one says, and a bound rounded up to it holds at every point.
            pub(crate) fn integral(mixed: &fixture::Mixed) -> fixture::Mixed {
                let costs = mixed
                    .columns()
                    .iter()
                    .zip(mixed.costs())
                    .map(|((_, _, integrality), cost)| match integrality {
                        core_column::Integrality::Integer => *cost,
                        core_column::Integrality::Continuous => 0,
                    })
                    .collect();

                fixture::Mixed::costed(mixed.columns().to_vec(), mixed.rows().to_vec(), costs)
            }

            // Whether every point of the program has an objective of at least `bound`.
            pub(crate) fn holds(mixed: &fixture::Mixed, bound: i128) -> bool {
                let terms: Vec<(column::Id, i64)> = mixed
                    .lp()
                    .formulation()
                    .map()
                    .columns()
                    .zip(mixed.costs())
                    .filter(|(_, cost)| **cost != 0)
                    .map(|((id, _), cost)| (id, -cost))
                    .collect();
                let Ok(upper) = i64::try_from(-bound) else {
                    return false;
                };
                let row = cut::Cut::new(
                    terms,
                    upper,
                    cut::Family::Knapsack,
                    pool::Proof::Legacy {
                        boxes: fixture::Mixed::boxes(&mixed.lp()).validity(),
                    },
                );

                fixture::Enumeration::new(mixed).cut(&row).is_ok()
            }

            // Between actions, at random: some active rows deactivated, as a purge would, and some parked
            // rows reactivated, as re-offering would.
            fn decide(rng: &mut rng::Rng, lp: &mut lp::NodeLp, pool: &mut pool::CutPool) {
                let records: Vec<cut::PoolRef> =
                    lp.records().filter_map(|(at, _)| at.pool()).collect();
                if rng.range(0, 2) == 0 {
                    let chosen: Vec<cut::PoolRef> = records
                        .iter()
                        .copied()
                        .filter(|_| rng.range(0, 1) == 0)
                        .collect();
                    let list = purging::Purging::new(pool).purgeable(lp, &chosen);
                    let rows: Vec<cut::RowRef> =
                        list.iter().copied().map(cut::RowRef::Pool).collect();
                    lp.deactivate(&rows).unwrap();
                    purging::Purging::new(pool).deactivated(&list, purge::Age::new(0));
                }
                if rng.range(0, 3) == 0 {
                    let back: Vec<cut::PoolRef> = records
                        .iter()
                        .copied()
                        .filter(|at| {
                            lp.is_deactivated(cut::RowRef::Pool(*at))
                                && pool.life(*at) == Some(row::Life::Parked)
                        })
                        .filter(|_| rng.range(0, 1) == 0)
                        .collect();
                    let rows: Vec<cut::RowRef> =
                        back.iter().copied().map(cut::RowRef::Pool).collect();
                    lp.reactivate(&rows).unwrap();
                    for at in back {
                        pool.reactivated(at);
                    }
                }
            }

            // Under every purge setting, with the standard families and with the tableau family under its
            // check, and with rows deactivated and reactivated at random between the loop's actions: every
            // bound the loop raises and its harvest hold at every point of the program, every cut row the
            // node LP holds, active or not, holds at every point. Some runs deactivate rows.
            #[test]
            fn every_bound_holds_under_random_purges() {
                let mut rng = rng::Rng::new(131, 0);
                let mut decisions = rng::Rng::new(137, 0);
                let (mut runs, mut purged) = (0, 0);
                for _ in 0..tests::PROGRAMS / 5 {
                    let mixed = integral(&program::program(&mut rng));
                    for (families, settings) in [
                        (tests::standard(), gomory_settings::Settings::default()),
                        (
                            tests::with_gomory(),
                            tests::checked(gomory_settings::Progress::Grid),
                        ),
                    ] {
                        for purge in purges() {
                            let cuts = crate::cut::settings::Settings {
                                purge,
                                ..crate::cut::settings::Settings::default()
                            };
                            let mut deactivated = 0;
                            let Some(run) = driven::Driven::with(
                                &mixed,
                                families,
                                settings,
                                cuts,
                                1 << 40,
                                &mut |lp, pool| {
                                    decide(&mut decisions, lp, pool);
                                    deactivated = deactivated.max(lp.deactivated());
                                },
                            ) else {
                                continue;
                            };
                            let harvested = run.harvest.bound().and_then(value::Value::integral);
                            for bound in run.board.raised.iter().chain(harvested.as_ref()) {
                                assert!(
                                    holds(&mixed, *bound),
                                    "{bound} under {purge:?}: {mixed:?}"
                                );
                            }
                            tests::valid(&mixed, &run);
                            runs += 1;
                            purged += usize::from(deactivated > 0);
                        }
                    }
                }

                assert!(
                    runs > 1_000 && purged > 300,
                    "{runs} runs, {purged} deactivating rows"
                );
            }

            // The purge at the loop's end runs after every round, so the loop's actions, events, bounds,
            // cuts and harvest are those of the loop without it; it deactivates only rows basic at the last
            // optimum, and on some programs some.
            #[test]
            fn the_purge_at_the_end_leaves_the_loop_as_it_was() {
                let mut rng = rng::Rng::new(139, 0);
                let mut purged = 0;
                let root = crate::cut::settings::Settings {
                    purge: purge::Purge {
                        root: purge::Root::Basic,
                        ..purge::Purge::default()
                    },
                    ..crate::cut::settings::Settings::default()
                };
                for _ in 0..tests::PROGRAMS / 3 {
                    let mixed = program::program(&mut rng);
                    let Some(plain) = driven::Driven::run(
                        &mixed,
                        tests::standard(),
                        gomory_settings::Settings::default(),
                        1 << 40,
                    ) else {
                        continue;
                    };
                    let run = driven::Driven::with(
                        &mixed,
                        tests::standard(),
                        gomory_settings::Settings::default(),
                        root,
                        1 << 40,
                        &mut |_, _| {},
                    )
                    .unwrap();

                    assert_eq!(run.cuts, plain.cuts, "{mixed:?}");
                    assert_eq!(run.board.raised, plain.board.raised, "{mixed:?}");
                    assert_eq!(run.board.events, plain.board.events, "{mixed:?}");
                    assert_eq!(run.harvest, plain.harvest, "{mixed:?}");
                    assert_eq!(run.actions.len(), plain.actions.len(), "{mixed:?}");
                    assert_eq!(plain.deactivated, 0);
                    assert!(run.deactivated <= run.cuts.len());
                    purged += usize::from(run.deactivated > 0);
                }

                assert!(purged > 50, "{purged} loops purging rows at their end");
            }
        }

        mod scoped {
            use milp_simplex::{bound, row};

            use crate::certificate::proof;
            use crate::cut::fixture;
            use crate::cut::gomory::settings as gomory_settings;
            use crate::cut::gomory::tests::program;
            use crate::cut::round::batch;
            use crate::cut::round::tests::looping::driven;
            use crate::cut::round::tests::{self, board};
            use crate::lp::{change, trail};
            use crate::model::{column, level};
            use crate::space::{point, solution, validity};
            use crate::testing::rng;

            // Under the cutoff scope a root pass reads the engine's boxes only once an incumbent stands and
            // only when they differ from the round's own: then it holds at the running level alone, with
            // the narrowed column in it. The level scope never reads them.
            #[test]
            fn a_root_pass_reads_the_cutoffs_boxes_only_when_they_narrow() {
                let mixed = fixture::Mixed::new(
                    vec![(0, 3, column::Integrality::Integer); 2],
                    vec![(vec![1, 1], row::Range::AtMost(4))],
                );
                let mut lp = mixed.lp();
                let own = fixture::Mixed::boxes(&lp);
                let rows = lp.validity().unwrap();
                let mut shared = board::Board::default();
                let cutoff = batch::Scoped::new(gomory_settings::Scope::Cutoff);
                let level = batch::Scoped::new(gomory_settings::Scope::Level);

                assert_eq!(cutoff.read(&lp, &own, &shared, rows), None);
                let read = solution::Rank::new(vec![0], Vec::new());
                shared.incumbent = Some(solution::Solution::new(
                    point::Point::new(Vec::new()),
                    read.clone(),
                    proof::Accepted::new((), read),
                ));
                assert_eq!(cutoff.read(&lp, &own, &shared, rows), None);
                let (id, _) = lp.formulation().map().columns().next().unwrap();
                lp.tighten(
                    &[change::Change::new(id, bound::Side::Upper, 1)],
                    trail::Reason::Cap(level::Id::new(0)),
                    0,
                )
                .unwrap();

                let narrowed = cutoff.read(&lp, &own, &shared, rows).unwrap();
                assert_eq!(
                    narrowed.validity().reach(),
                    validity::Reach::Level(level::Id::new(0))
                );
                assert_eq!(narrowed.column(id).map(|range| range.upper()), Some(1));
                assert_eq!(own.column(id).map(|range| range.upper()), Some(3));
                assert_eq!(level.read(&lp, &own, &shared, rows), None);
            }

            // Under the cutoff scope, with an incumbent standing and an integer column narrowed in the
            // engine before the root loop, as fixings at the cutoff narrow it while the level's boxes stay
            // as they began: every row in the node LP holds at every point of the narrowed program, each
            // tableau cut replayed from its trace before the pool took it, and on some programs the loop
            // appends other rows than under the level scope, whose passes measure from the boxes the level
            // began with. With the test hook on, every trace holds at every level or at the running level
            // alone, and on some programs a row is kept with the box its pass read, the narrowed column's
            // upper limit in it, as the pool records rows of one level alone.
            #[test]
            fn a_root_loop_over_a_narrowed_engine_keeps_its_tableau_rows_to_the_level() {
                let mut rng = rng::Rng::new(79, 0);
                let level = gomory_settings::Settings {
                    commit: gomory_settings::Commit::Replayed,
                    ..gomory_settings::Settings::default()
                };
                let cutoff = gomory_settings::Settings {
                    scope: gomory_settings::Scope::Cutoff,
                    ..level
                };
                let (mut runs, mut moved, mut boxed) = (0, 0, 0);
                for _ in 0..tests::PROGRAMS {
                    let mixed = program::program(&mut rng);
                    let Some(slot) =
                        mixed
                            .columns()
                            .iter()
                            .position(|(lower, upper, integrality)| {
                                *integrality == column::Integrality::Integer && lower < upper
                            })
                    else {
                        continue;
                    };
                    let mut columns = mixed.columns().to_vec();
                    let upper = columns.get(slot).unwrap().1 - 1;
                    columns.get_mut(slot).unwrap().1 = upper;
                    let narrow = fixture::Mixed::costed(
                        columns,
                        mixed.rows().to_vec(),
                        mixed.costs().to_vec(),
                    );
                    let mut board = board::Board::default();
                    let rank = solution::Rank::new(vec![1 << 40], Vec::new());
                    board.incumbent = Some(solution::Solution::new(
                        point::Point::new(Vec::new()),
                        rank.clone(),
                        proof::Accepted::new((), rank),
                    ));
                    let run = |tableau: gomory_settings::Settings| {
                        driven::Driven::opened(
                            &mixed,
                            (
                                tests::with_gomory(),
                                tableau,
                                crate::cut::settings::Settings::default(),
                            ),
                            1 << 40,
                            board.clone(),
                            &mut |lp| {
                                let (id, _) = lp.formulation().map().columns().nth(slot).unwrap();
                                lp.tighten(
                                    &[change::Change::new(id, bound::Side::Upper, upper)],
                                    trail::Reason::Cap(level::Id::new(0)),
                                    0,
                                )
                                .unwrap();
                            },
                            &mut |_, _| {},
                        )
                    };

                    let Some(levelled) = run(level) else {
                        continue;
                    };
                    #[cfg(feature = "testing")]
                    crate::cut::record::Record::start();
                    let scoped = run(cutoff).unwrap();
                    boxed += usize::from(kept(slot, upper));
                    tests::valid(&narrow, &scoped);
                    tests::valid(&narrow, &levelled);
                    runs += 1;
                    moved += usize::from(scoped.cuts != levelled.cuts);
                }

                assert!(
                    runs > 700 && moved > 50,
                    "{runs} runs, {moved} append other rows"
                );
                assert!(
                    cfg!(not(feature = "testing")) || boxed > 200,
                    "{boxed} runs kept rows with their box"
                );
            }

            // With the test hook on, after a root loop over an engine whose column `slot` was narrowed to
            // `upper`: every trace holds at every level or at the running level alone, and each pooled row
            // kept with a box and no node holds at the running level alone over that box, the narrowed
            // limit in it. Whether any row was so kept.
            #[cfg(feature = "testing")]
            fn kept(slot: usize, upper: i64) -> bool {
                let at_level = validity::Reach::Level(level::Id::new(0));
                for (_, trace) in crate::cut::record::Record::traces() {
                    let reach = trace.validity().map(|validity| validity.reach());
                    assert!(
                        reach == Some(validity::Reach::AllLevels) || reach == Some(at_level),
                        "{reach:?}"
                    );
                }
                let mut kept = false;
                for row in crate::cut::record::Record::pooled() {
                    let Some(region) = row.region().filter(|region| region.node().is_none()) else {
                        continue;
                    };
                    assert_eq!(
                        row.validity().map(|validity| validity.reach()),
                        Some(at_level),
                        "{row:?}"
                    );
                    let narrowed = region
                        .boxes()
                        .iter()
                        .find(|(id, _)| id.slot() == slot)
                        .map(|(_, interval)| interval.upper());
                    assert_eq!(narrowed, Some(upper), "{row:?}");
                    kept = true;
                }
                let _ = crate::cut::record::Record::take();
                kept
            }

            // Without the test hook nothing is kept.
            #[cfg(not(feature = "testing"))]
            fn kept(_slot: usize, _upper: i64) -> bool {
                false
            }
        }

        mod stored {
            use crate::cut;
            use crate::cut::gomory::settings as gomory_settings;
            use crate::cut::gomory::tests::program;
            use crate::cut::pool;
            use crate::cut::round::tests;
            use crate::cut::round::tests::looping::driven;
            use crate::space::validity;
            use crate::testing::rng;

            // Every row the pool stores, taken by the engine or not, holds where the join recomputed from
            // its proof says and where its inputs do, read apart from the proof: the program's rows and
            // boxes with no scoped change in force, so at every level. It is a cut as its proof says, with
            // the standard
            // families alone and with the tableau family beside them under the shared limit, under its own
            // and with its check. Both kinds of proof reach the pool.
            #[test]
            fn every_stored_row_holds_where_its_proof_says() {
                let mut rng = rng::Rng::new(113, 0);
                let (mut legacy, mut traced) = (0, 0);
                for _ in 0..tests::PROGRAMS / 3 {
                    let mixed = program::program(&mut rng);
                    for (families, settings) in [
                        (tests::standard(), gomory_settings::Settings::default()),
                        (tests::with_gomory(), gomory_settings::Settings::default()),
                        (
                            tests::with_gomory(),
                            tests::checked(gomory_settings::Progress::Off),
                        ),
                        (
                            tests::with_gomory(),
                            tests::checked(gomory_settings::Progress::Grid),
                        ),
                    ] {
                        let Some(run) = driven::Driven::run(&mixed, families, settings, 1 << 40)
                        else {
                            continue;
                        };
                        let inputs = mixed.lp().formulation().problem().validity();
                        for row in &run.rows {
                            assert_eq!(Some(row.validity()), row.proof().validity(), "{mixed:?}");
                            assert_eq!(row.validity(), inputs, "{mixed:?}");
                            assert_eq!(row.kind(), cut::CutKind::Cut);
                            assert_eq!(row.kind(), row.proof().kind());
                            assert_eq!(row.validity().reach(), validity::Reach::AllLevels);
                            match row.proof() {
                                pool::Proof::Legacy { .. } => legacy += 1,
                                pool::Proof::Mir(_) | pool::Proof::Split(_) => traced += 1,
                                pool::Proof::LevelRow { .. } => {
                                    panic!("no row reads a cutoff here")
                                }
                                pool::Proof::Lazy { .. } => {
                                    panic!("no problem here has a lazy family")
                                }
                                pool::Proof::Farkas { .. } | pool::Proof::Cutoff { .. } => {
                                    panic!("no row is learned from a proof here")
                                }
                            }
                        }
                    }
                }

                assert!(
                    legacy > 500 && traced > 100,
                    "{legacy} rows from the standard families, {traced} from the tableau"
                );
            }
        }

        mod swept {
            use crate::cut::gomory::settings as gomory_settings;
            use crate::cut::gomory::tests::program;
            use crate::cut::round::tests;
            use crate::cut::round::tests::lifecycle::purged;
            use crate::cut::round::tests::looping::driven;
            use crate::cut::settings::{self, selection as selection_settings};
            use crate::model::value;
            use crate::testing::rng;

            // Every selection, cap, share, reference and gain test off the default alone, and several at
            // once, each with a name for a failure to print.
            fn arms() -> Vec<(&'static str, settings::Settings)> {
                let off = settings::Settings::default();
                let chosen = |selection| settings::Settings { selection, ..off };
                let plain = selection_settings::Selection::default();

                vec![
                    (
                        "half",
                        chosen(selection_settings::Selection {
                            parallel: selection_settings::Parallel::Half,
                            ..plain
                        }),
                    ),
                    (
                        "tight",
                        chosen(selection_settings::Selection {
                            parallel: selection_settings::Parallel::Tight,
                            ..plain
                        }),
                    ),
                    (
                        "movable",
                        chosen(selection_settings::Selection {
                            score: selection_settings::Score::Movable,
                            ..plain
                        }),
                    ),
                    (
                        "integral",
                        chosen(selection_settings::Selection {
                            score: selection_settings::Score::Integral,
                            ..plain
                        }),
                    ),
                    (
                        "persistence",
                        chosen(selection_settings::Selection {
                            persistence: selection_settings::Persistence::On,
                            ..plain
                        }),
                    ),
                    (
                        "per column",
                        chosen(selection_settings::Selection {
                            per_column: selection_settings::PerColumn::On,
                            ..plain
                        }),
                    ),
                    (
                        "nonzeros",
                        settings::Settings {
                            caps: settings::Caps::EngineNonzeros,
                            ..off
                        },
                    ),
                    (
                        "larger share",
                        settings::Settings {
                            share: settings::Share::new(1, 10).unwrap(),
                            ..off
                        },
                    ),
                    (
                        "smaller share",
                        settings::Settings {
                            share: settings::Share::new(1, 100_000).unwrap(),
                            ..off
                        },
                    ),
                    (
                        "cumulative",
                        settings::Settings {
                            reference: settings::Reference::Cumulative,
                            ..off
                        },
                    ),
                    (
                        "proven",
                        settings::Settings {
                            reference: settings::Reference::Proven,
                            gain: settings::Gain::Grid,
                            ..off
                        },
                    ),
                    (
                        "scaled",
                        settings::Settings {
                            gain: settings::Gain::Scaled(settings::Shift::from(6)),
                            ..off
                        },
                    ),
                    (
                        "stepped",
                        settings::Settings {
                            gain: settings::Gain::Stepped(settings::Stepped::new(1, 2)),
                            ..off
                        },
                    ),
                    (
                        "every",
                        settings::Settings {
                            gain: settings::Gain::Scaled(settings::Shift::from(0)),
                            caps: settings::Caps::Problem,
                            selection: selection_settings::Selection {
                                parallel: selection_settings::Parallel::Tight,
                                score: selection_settings::Score::Integral,
                                persistence: selection_settings::Persistence::On,
                                per_column: selection_settings::PerColumn::Off,
                            },
                            share: settings::Share::new(3, 100).unwrap(),
                            reference: settings::Reference::Cumulative,
                            ..off
                        },
                    ),
                ]
            }

            // Under every arm, with the standard families and with the tableau family under its check: every
            // bound the loop raises and its harvest hold at every point of the program, and every cut row
            // the node LP holds holds at every point. Every arm of the selection and the caps changes what
            // some loop does; the stop rules' arms need not, since these loops end before three stalls in a
            // row (`standing::tests` checks those tests), nor the integral score, whose share is alike on
            // these programs' cuts.
            #[test]
            fn every_bound_holds_under_every_arm() {
                let mut rng = rng::Rng::new(149, 0);
                let arms = arms();
                let mut changed = vec![0_usize; arms.len()];
                let mut runs = 0;
                for _ in 0..tests::PROGRAMS / 4 {
                    let mixed = purged::integral(&program::program(&mut rng));
                    for (families, settings) in [
                        (tests::standard(), gomory_settings::Settings::default()),
                        (
                            tests::with_gomory(),
                            tests::checked(gomory_settings::Progress::Grid),
                        ),
                    ] {
                        let Some(plain) = driven::Driven::run(&mixed, families, settings, 1 << 40)
                        else {
                            continue;
                        };
                        for ((name, cuts), changed) in arms.iter().zip(changed.iter_mut()) {
                            let run = driven::Driven::with(
                                &mixed,
                                families,
                                settings,
                                *cuts,
                                1 << 40,
                                &mut |_, _| {},
                            )
                            .unwrap();
                            let harvested = run.harvest.bound().and_then(value::Value::integral);
                            for bound in run.board.raised.iter().chain(harvested.as_ref()) {
                                assert!(
                                    purged::holds(&mixed, *bound),
                                    "{bound} under {name}: {mixed:?}"
                                );
                            }
                            tests::valid(&mixed, &run);
                            runs += 1;
                            *changed += usize::from(
                                run.cuts != plain.cuts || run.actions.len() != plain.actions.len(),
                            );
                        }
                    }
                }

                let free = [
                    "integral",
                    "larger share",
                    "smaller share",
                    "cumulative",
                    "proven",
                    "scaled",
                    "stepped",
                ];
                let unchanged: Vec<&str> = arms
                    .iter()
                    .zip(&changed)
                    .filter(|(_, changed)| **changed == 0)
                    .map(|((name, _), _)| *name)
                    .filter(|name| !free.contains(name))
                    .collect();
                assert!(runs > 2_000, "{runs} runs");
                assert!(
                    unchanged.is_empty(),
                    "{unchanged:?} changed nothing: {changed:?}"
                );
            }

            // The default parallelism test is today's: turned away at a cosine of 0.99 or more, or one that
            // is not a number, whatever the scores; the tight test loosens only near the best.
            #[test]
            fn the_loose_parallelism_test_is_todays() {
                for cosine in [0.0, 0.5, 0.98, 0.989_999, 0.99, 0.995, 1.0, f64::NAN] {
                    let today = cosine.partial_cmp(&0.99) != Some(std::cmp::Ordering::Less);
                    for (score, best) in [(1.0, 1.0), (0.1, 1.0), (f64::NAN, 2.0)] {
                        assert_eq!(
                            selection_settings::Parallel::Loose.too_close(cosine, score, best),
                            today
                        );
                    }
                }
                assert!(selection_settings::Parallel::Tight.too_close(0.2, 0.1, 1.0));
                assert!(!selection_settings::Parallel::Tight.too_close(0.2, 0.6, 1.0));
                assert!(selection_settings::Parallel::Tight.too_close(0.9, 0.6, 1.0));
                assert!(selection_settings::Parallel::Half.too_close(0.5, 1.0, 1.0));
                assert!(!selection_settings::Parallel::Half.too_close(0.49, 1.0, 1.0));
            }

            // The default share is a thousandth: the same double as the literal in floating point, and in
            // integers the rise a thousand times over against the gap.
            #[test]
            fn the_default_share_is_a_thousandth() {
                let share = settings::Share::default();

                assert_eq!(share.ratio().to_bits(), 1e-3_f64.to_bits());
                assert_eq!(settings::Share::new(1, 1_000), Some(share));
                assert_eq!(settings::Share::new(1, 0), None);
                for (rise, gap) in [
                    (0, 0),
                    (0, 1),
                    (1, 1_000),
                    (1, 1_001),
                    (-1, -2_000),
                    (7, 6_999),
                ] {
                    assert_eq!(share.reached(rise, gap), Some(rise * 1_000 >= gap));
                }
                assert_eq!(share.reached(i128::MAX, 1), None);
            }
        }
    }
    mod looping {
        pub(super) mod driven {
            use std::collections::BTreeMap;

            use milp_simplex::{outcome, row as engine_row, solve};

            use crate::control::{net, work};
            use crate::cut::base;
            use crate::cut::fixture;
            use crate::cut::gomory::settings;
            use crate::cut::pool::row;
            use crate::cut::round::tests::{action, board};
            use crate::cut::{context, families, pool, round};
            use crate::lp::row as lp_row;
            use crate::lp::{self, accounting, chunk, column, pivots, vertex};
            use crate::model::level;

            // A root loop run to its end over a tiny program, every row proposed as a base for every
            // purpose: its actions, the events it recorded, the bounds it raised, the cuts in the node LP in
            // order, how many of them the first round appended, its harvest, what it read towards its cap,
            // the rows its pool recorded and how many cut rows were deactivated at its end.
            #[derive(Clone, Debug)]
            pub(crate) struct Driven {
                pub(crate) actions: Vec<action::Action>,
                pub(crate) board: board::Board,
                pub(crate) cuts: Vec<(Vec<(column::Id, i64)>, engine_row::Range)>,
                pub(crate) first: usize,
                pub(crate) harvest: round::Harvest,
                // The nonzeros read towards the loop's cap on reading, at its start and at its end.
                pub(crate) touched: (u64, u64),
                // Every row the pool recorded, as it stored them.
                pub(crate) rows: Vec<row::PoolRow>,
                // The cut rows deactivated in the node LP when the loop ended.
                pub(crate) deactivated: usize,
            }

            impl Driven {
                pub(crate) fn run(
                    mixed: &fixture::Mixed,
                    families: families::Families,
                    settings: settings::Settings,
                    piece: u64,
                ) -> Option<Driven> {
                    Driven::with(
                        mixed,
                        families,
                        settings,
                        crate::cut::settings::Settings::default(),
                        piece,
                        &mut |_, _| {},
                    )
                }

                // The loop under the root loop's settings `cuts`, with `between` called on the node LP and
                // the pool after every action but the last.
                pub(crate) fn with(
                    mixed: &fixture::Mixed,
                    families: families::Families,
                    settings: settings::Settings,
                    cuts: crate::cut::settings::Settings,
                    piece: u64,
                    between: &mut dyn FnMut(&mut lp::NodeLp, &mut pool::CutPool),
                ) -> Option<Driven> {
                    Driven::opened(
                        mixed,
                        (families, settings, cuts),
                        piece,
                        board::Board::default(),
                        &mut |_| {},
                        between,
                    )
                }

                // The same loop against `board`, with `opening` called on the node LP once the round's
                // boxes are read from it and before its first solve, as fixings found before a level's root
                // loop narrow the engine but not the boxes the level began with.
                pub(crate) fn opened(
                    mixed: &fixture::Mixed,
                    (families, settings, cuts): (
                        families::Families,
                        settings::Settings,
                        crate::cut::settings::Settings,
                    ),
                    piece: u64,
                    mut board: board::Board,
                    opening: &mut dyn FnMut(&mut lp::NodeLp),
                    between: &mut dyn FnMut(&mut lp::NodeLp, &mut pool::CutPool),
                ) -> Option<Driven> {
                    let weights = work::Weights::default();
                    let mut lp = mixed.lp();
                    let boxes = fixture::Mixed::boxes(&lp);
                    opening(&mut lp);
                    let (point, bound) = match lp
                        .engine_mut()
                        .solve(solve::Request {
                            budget: solve::Budget {
                                pivots: solve::Pivots::new(10_000),
                            },
                            cutoff: None,
                            bound: solve::Bound::Each,
                        })
                        .unwrap()
                    {
                        outcome::Outcome::Optimal(view) => (
                            vertex::Vertex::new(view.values().map(|(_, value)| value).collect()),
                            view.safe().unwrap()?,
                        ),
                        _ => return None,
                    };
                    let objective = lp
                        .formulation()
                        .objective(level::Id::new(0))
                        .unwrap()
                        .clone();
                    let source = Driven::source(mixed);
                    let mut pool = pool::CutPool::new();
                    pool.begin(level::Id::new(0), &boxes);
                    let context = context::Context::new(
                        families,
                        settings,
                        cuts,
                        weights,
                        work::Grain::new(work::Units::new(u64::MAX / 4), work::Units::new(piece)),
                        net::SafetyNet::Off,
                    );
                    let mut round = round::Round::new(round::Start {
                        lp: &lp,
                        level: level::Id::new(0),
                        boxes,
                        point,
                        bound,
                        rooted: work::Units::new(0),
                        cap: pivots::Pivots::new(10_000),
                        source: &source,
                        context,
                    })
                    .expect("an idle progress never stops");
                    let start = round.touched();
                    let mut chunk = chunk::Chunk::new(&lp, weights);
                    let mut actions = Vec::new();
                    let mut first = None;

                    for _ in 0..100_000 {
                        let trying = matches!(round.cursor.stage, round::Stage::Trying { .. });
                        let stepping = matches!(
                            round.cursor.stage,
                            round::Stage::Separating {
                                next: crate::cut::Family::Gomory,
                                ..
                            }
                        );
                        let before = lp.engine().counters();
                        let (advanced, taken) = round
                            .advance(
                                &mut lp, &mut pool, &objective, &mut chunk, &mut board, context,
                            )
                            .unwrap();
                        let engine = accounting::Spent::between(
                            before,
                            lp.engine().counters(),
                            weights,
                            lp.formulation().rows().len() as u64,
                        );
                        let ended = matches!(advanced, round::Advanced::Ended(_));
                        actions.push(action::Action {
                            trying,
                            stepping,
                            work: taken.work(),
                            apart: taken.apart(),
                            ended,
                            engine,
                        });
                        if first.is_none()
                            && (ended
                                || !matches!(round.cursor.stage, round::Stage::Separating { .. }))
                        {
                            first = Some(Driven::cuts(&lp).len());
                        }
                        if !ended {
                            between(&mut lp, &mut pool);
                        }
                        if let round::Advanced::Ended(harvest) = advanced {
                            return Some(Driven {
                                actions,
                                board,
                                cuts: Driven::cuts(&lp),
                                first: first.unwrap_or(0),
                                harvest,
                                touched: (start, round.touched()),
                                rows: pool.rows().to_vec(),
                                deactivated: lp.deactivated(),
                            });
                        }
                    }
                    panic!("the loop did not end");
                }

                // Every row with either sign, for every purpose.
                pub(super) fn source(mixed: &fixture::Mixed) -> fixture::Proposed {
                    let rows: Vec<base::BaseRecipe> = (0..mixed.rows().len())
                        .flat_map(|slot| {
                            [1, -1].map(|sign| {
                                base::BaseRecipe::row(crate::model::row::Id::new(slot as u32), sign)
                            })
                        })
                        .collect();
                    let purposes = [
                        base::BasePurpose::Ceiling,
                        base::BasePurpose::Aggregation,
                        base::BasePurpose::ZeroHalf,
                        base::BasePurpose::ConflictRows,
                        base::BasePurpose::VubOrder,
                    ];

                    fixture::Proposed::new(
                        purposes
                            .into_iter()
                            .map(|purpose| (purpose, rows.clone()))
                            .collect::<BTreeMap<_, _>>(),
                    )
                }

                fn cuts(lp: &lp::NodeLp) -> Vec<(Vec<(column::Id, i64)>, engine_row::Range)> {
                    lp.formulation()
                        .rows()
                        .iter()
                        .filter(|row| row.origin() == lp_row::Origin::Cut)
                        .map(|row| (row.terms().to_vec(), row.range()))
                        .collect()
                }

                // The actions outside a pass's check and outside the steps that go on with a tableau pass.
                pub(crate) fn untried(&self) -> Vec<&action::Action> {
                    self.actions
                        .iter()
                        .filter(|action| !action.trying && !action.stepping)
                        .collect()
                }

                pub(crate) fn tried(&self) -> bool {
                    self.actions.iter().any(|action| action.trying)
                }

                // Whether the tableau family's cuts reached the node LP.
                pub(crate) fn kept(&self) -> bool {
                    self.board
                        .events
                        .iter()
                        .any(|event| matches!(event, crate::space::record::Event::Cut(cuts) if cuts.gomory() > 0))
                }
            }
        }

        mod gated {
            use crate::control::work;
            use crate::cut::gomory::settings as gomory_settings;
            use crate::cut::gomory::tests::program;
            use crate::cut::round::tests;
            use crate::cut::round::tests::looping::driven;
            use crate::model::ratio;
            use crate::testing::rng;

            // The tableau family under its own limit with the check on, its pass run in the round `room`
            // names.
            fn gated(room: gomory_settings::Room) -> gomory_settings::Settings {
                gomory_settings::Settings {
                    room,
                    ..tests::checked(gomory_settings::Progress::Grid)
                }
            }

            fn same(run: &driven::Driven, other: &driven::Driven, about: &str) {
                assert_eq!(run.actions, other.actions, "{about}");
                assert_eq!(run.cuts, other.cuts, "{about}");
                assert_eq!(run.first, other.first, "{about}");
                assert_eq!(run.board.events, other.board.events, "{about}");
                assert_eq!(run.board.raised, other.board.raised, "{about}");
                assert_eq!(run.board.separated, other.board.separated, "{about}");
                assert_eq!(run.harvest, other.harvest, "{about}");
                assert_eq!(run.touched, other.touched, "{about}");
            }

            // A gate that waits for more work than the loop ever spends leaves the root exactly as without
            // the family: every action with its work, its part set aside and its engine work, the cuts, the
            // events, the bounds raised, what separation read and the harvest. One that waits for none runs
            // the pass in the first round, as `Always` does.
            #[test]
            fn a_gate_that_never_opens_leaves_the_loop_as_without_the_family() {
                let mut rng = rng::Rng::new(101, 0);
                let (mut compared, mut tried) = (0, 0);
                for _ in 0..tests::PROGRAMS / 3 {
                    let mixed = program::program(&mut rng);
                    let Some(default) = driven::Driven::run(
                        &mixed,
                        tests::standard(),
                        gomory_settings::Settings::default(),
                        2_000,
                    ) else {
                        continue;
                    };
                    let never = gated(gomory_settings::Room::After(gomory_settings::Count::new(
                        u32::MAX,
                    )));
                    let run =
                        driven::Driven::run(&mixed, tests::with_gomory(), never, 2_000).unwrap();
                    same(&run, &default, &format!("{mixed:?}"));

                    let always = gated(gomory_settings::Room::Always);
                    let always =
                        driven::Driven::run(&mixed, tests::with_gomory(), always, 2_000).unwrap();
                    let first = gated(gomory_settings::Room::After(gomory_settings::Count::new(0)));
                    let first =
                        driven::Driven::run(&mixed, tests::with_gomory(), first, 2_000).unwrap();
                    same(&first, &always, &format!("{mixed:?}"));
                    tried += usize::from(always.tried());
                    compared += 1;
                }

                assert!(
                    compared > 300 && tried > 50,
                    "{compared} compared, {tried} with a check"
                );
            }

            // A gate that waits for some grains of work runs the pass in a round that starts once the loop
            // has spent them: the loop takes the actions it takes without the family until at least that
            // many grains of work, and differs from it, if at all, only after. Every cut appended holds at
            // every point.
            #[test]
            fn a_gate_after_some_work_runs_the_pass_only_past_it() {
                let mut rng = rng::Rng::new(103, 0);
                let (mut moved, mut late) = (0, 0);
                for _ in 0..tests::PROGRAMS / 3 {
                    let mixed = program::program(&mut rng);
                    let Some(default) = driven::Driven::run(
                        &mixed,
                        tests::standard(),
                        gomory_settings::Settings::default(),
                        100,
                    ) else {
                        continue;
                    };
                    for grains in [1, 2, 4] {
                        let settings = gated(gomory_settings::Room::After(
                            gomory_settings::Count::new(grains),
                        ));
                        let run = driven::Driven::run(&mixed, tests::with_gomory(), settings, 100)
                            .unwrap();
                        tests::valid(&mixed, &run);
                        let Some(at) = run
                            .actions
                            .iter()
                            .zip(&default.actions)
                            .position(|(ours, theirs)| ours != theirs)
                        else {
                            continue;
                        };
                        moved += 1;
                        let before: u64 = default
                            .actions
                            .iter()
                            .take(at)
                            .map(|action| action.work.get())
                            .sum();
                        assert!(before >= 100 * u64::from(grains), "{grains}: {mixed:?}");
                        late += usize::from(before >= 200 * u64::from(grains));
                    }
                }

                assert!(moved > 100 && late > 20, "{moved} moved, {late} well after");
            }

            // A stall gate runs the pass once, alone, where the loop would end: every action before is the
            // one the loop takes without the family, the cuts it appended stay first, and the loop's bound
            // is never below the one without the family. Every cut appended holds at every point.
            #[test]
            fn a_stall_gate_runs_the_pass_where_the_loop_would_end() {
                let mut rng = rng::Rng::new(107, 0);
                let (mut tried, mut kept) = (0, 0);
                for _ in 0..tests::PROGRAMS * 2 {
                    let mixed = program::program(&mut rng);
                    let Some(default) = driven::Driven::run(
                        &mixed,
                        tests::standard(),
                        gomory_settings::Settings::default(),
                        2_000,
                    ) else {
                        continue;
                    };
                    let run = driven::Driven::run(
                        &mixed,
                        tests::with_gomory(),
                        gated(gomory_settings::Room::Stall),
                        2_000,
                    )
                    .unwrap();
                    tests::valid(&mixed, &run);
                    let before = default.actions.len() - 1;
                    assert_eq!(
                        run.actions.get(..before),
                        default.actions.get(..before),
                        "{mixed:?}"
                    );
                    assert_eq!(
                        run.cuts.get(..default.cuts.len()),
                        Some(default.cuts.as_slice()),
                        "{mixed:?}"
                    );
                    assert!(run.harvest.bound() >= default.harvest.bound(), "{mixed:?}");
                    if !run.kept() {
                        assert_eq!(run.cuts, default.cuts, "{mixed:?}");
                        assert_eq!(run.harvest, default.harvest, "{mixed:?}");
                    }
                    tried += usize::from(run.tried());
                    kept += usize::from(run.kept());
                }

                assert!(tried > 30 && kept > 15, "{tried} checked, {kept} kept");
            }

            // A share gate reads the root's work: a share of none never covers a pass, so the root runs as
            // without the family; any other share's run appends only cuts that hold. Charged rather than set
            // aside, the family takes the same actions with the same work, cuts, events, bounds and harvest,
            // and sets nothing aside.
            #[test]
            fn a_share_gate_reads_the_roots_work_and_charged_work_is_set_aside_nowhere() {
                let mut rng = rng::Rng::new(109, 0);
                let (mut compared, mut charged) = (0, 0);
                for _ in 0..tests::PROGRAMS / 3 {
                    let mixed = program::program(&mut rng);
                    let Some(default) = driven::Driven::run(
                        &mixed,
                        tests::standard(),
                        gomory_settings::Settings::default(),
                        2_000,
                    ) else {
                        continue;
                    };
                    let none = gated(gomory_settings::Room::Share(ratio::Ratio::ZERO));
                    let run =
                        driven::Driven::run(&mixed, tests::with_gomory(), none, 2_000).unwrap();
                    same(&run, &default, &format!("{mixed:?}"));
                    let half = gated(gomory_settings::Room::Share(
                        ratio::Ratio::new(1, 2).unwrap(),
                    ));
                    let run = driven::Driven::run(&mixed, tests::with_gomory(), half, 100).unwrap();
                    tests::valid(&mixed, &run);

                    let apart = driven::Driven::run(
                        &mixed,
                        tests::with_gomory(),
                        gated(gomory_settings::Room::Always),
                        2_000,
                    )
                    .unwrap();
                    let settings = gomory_settings::Settings {
                        aside: gomory_settings::Aside::Charged,
                        ..gated(gomory_settings::Room::Always)
                    };
                    let run =
                        driven::Driven::run(&mixed, tests::with_gomory(), settings, 2_000).unwrap();
                    let unset: Vec<_> = apart
                        .actions
                        .iter()
                        .map(|action| (action.work, action.trying, action.ended, action.engine))
                        .collect();
                    let ours: Vec<_> = run
                        .actions
                        .iter()
                        .map(|action| (action.work, action.trying, action.ended, action.engine))
                        .collect();
                    assert_eq!(ours, unset, "{mixed:?}");
                    assert!(
                        run.actions
                            .iter()
                            .all(|action| action.apart == work::Units::new(0)),
                        "{mixed:?}"
                    );
                    assert_eq!(run.cuts, apart.cuts, "{mixed:?}");
                    assert_eq!(run.board.events, apart.board.events, "{mixed:?}");
                    assert_eq!(run.board.raised, apart.board.raised, "{mixed:?}");
                    assert_eq!(run.harvest, apart.harvest, "{mixed:?}");
                    assert_eq!(run.touched, apart.touched, "{mixed:?}");
                    charged +=
                        usize::from(apart.actions.iter().any(|action| action.apart.get() > 0));
                    compared += 1;
                }

                assert!(
                    compared > 300 && charged > 50,
                    "{compared} compared, {charged} with work set aside"
                );
            }

            #[test]
            fn work_cap_halts_the_root_loop_cleanly() {
                let mut rng = rng::Rng::new(202, 0);
                let mut tested = 0;
                let capped_cuts = crate::cut::settings::Settings {
                    work_cap: crate::cut::settings::WorkCap::Multiple {
                        multiple: 0,
                        floor: work::Units::new(0),
                    },
                    ..crate::cut::settings::Settings::default()
                };
                for _ in 0..tests::PROGRAMS / 2 {
                    let mixed = program::program(&mut rng);
                    let Some(uncapped) = driven::Driven::with(
                        &mixed,
                        tests::standard(),
                        gomory_settings::Settings::default(),
                        crate::cut::settings::Settings::default(),
                        2_000,
                        &mut |_, _| {},
                    ) else {
                        continue;
                    };
                    if uncapped.actions.len() <= 2 {
                        continue;
                    }
                    let capped = driven::Driven::with(
                        &mixed,
                        tests::standard(),
                        gomory_settings::Settings::default(),
                        capped_cuts,
                        2_000,
                        &mut |_, _| {},
                    )
                    .unwrap();
                    if capped.actions.len() < uncapped.actions.len() {
                        let capped_work: u64 = capped.actions.iter().map(|a| a.work.get()).sum();
                        let uncapped_work: u64 =
                            uncapped.actions.iter().map(|a| a.work.get()).sum();
                        assert!(capped_work < uncapped_work);
                        assert!(capped.actions.last().is_some_and(|action| action.ended));
                        tested += 1;
                        if tested >= 5 {
                            break;
                        }
                    }
                }
                assert!(tested >= 5, "only {tested} capped programs observed");

                // Exercise `midway && work_capped && matches!(stage, Stage::Separating { .. })`
                // under fine work grain and enabled Gomory separation.
                let mut gomory_rng = rng::Rng::new(303, 0);
                let mut midway_hits = 0;
                for _ in 0..tests::PROGRAMS / 2 {
                    let mixed = program::program(&mut gomory_rng);
                    let Some(uncapped) = driven::Driven::with(
                        &mixed,
                        tests::with_gomory(),
                        gomory_settings::Settings::default(),
                        crate::cut::settings::Settings::default(),
                        1,
                        &mut |_, _| {},
                    ) else {
                        continue;
                    };
                    if uncapped.actions.len() <= 3 {
                        continue;
                    }
                    let capped = driven::Driven::with(
                        &mixed,
                        tests::with_gomory(),
                        gomory_settings::Settings::default(),
                        capped_cuts,
                        1,
                        &mut |_, _| {},
                    )
                    .unwrap();
                    if capped.actions.len() < uncapped.actions.len() {
                        assert!(capped.actions.last().is_some_and(|action| action.ended));
                        midway_hits += 1;
                        if midway_hits >= 5 {
                            break;
                        }
                    }
                }
                assert!(midway_hits >= 5, "only {midway_hits} midway Gomory caps");
            }

            #[test]
            fn round_uses_lp_rooted_and_seed_spent_for_work_cap() {
                let mixed = program::program(&mut rng::Rng::new(404, 0));
                let mut lp = mixed.lp();
                let boxes = crate::cut::fixture::Mixed::boxes(&lp);
                let milp_simplex::outcome::Outcome::Optimal(view) = lp
                    .engine_mut()
                    .solve(milp_simplex::solve::Request {
                        budget: milp_simplex::solve::Budget {
                            pivots: milp_simplex::solve::Pivots::new(1_000),
                        },
                        cutoff: None,
                        bound: milp_simplex::solve::Bound::Each,
                    })
                    .unwrap()
                else {
                    panic!("feasible");
                };
                let point =
                    crate::lp::vertex::Vertex::new(view.values().map(|(_, value)| value).collect());
                let bound = view.safe().unwrap().unwrap();
                let objective = lp
                    .formulation()
                    .objective(crate::model::level::Id::new(0))
                    .unwrap()
                    .clone();
                let source = driven::Driven::source(&mixed);
                let mut pool = crate::cut::pool::CutPool::new();
                pool.begin(crate::model::level::Id::new(0), &boxes);
                let cuts = crate::cut::settings::Settings {
                    work_cap: crate::cut::settings::WorkCap::Multiple {
                        multiple: 2,
                        floor: work::Units::new(500),
                    },
                    ..crate::cut::settings::Settings::default()
                };
                let context = crate::cut::context::Context::new(
                    tests::standard(),
                    gomory_settings::Settings::default(),
                    cuts,
                    work::Weights::default(),
                    work::Grain::new(work::Units::new(u64::MAX / 4), work::Units::new(2_000)),
                    crate::control::net::SafetyNet::Off,
                );
                // Set huge `rooted`, small `lp_rooted`, and `seed_spent` past `max(500, 2 * lp_rooted)`:
                // `Round::advance` must immediately halt cleanly with zero extra work.
                let mut round = crate::cut::round::Round::new(crate::cut::round::Start {
                    lp: &lp,
                    level: crate::model::level::Id::new(0),
                    boxes,
                    point,
                    bound,
                    rooted: work::Units::new(1_000_000),
                    cap: crate::lp::pivots::Pivots::new(1_000),
                    source: &source,
                    context,
                })
                .unwrap()
                .with_lp_rooted(work::Units::new(100));
                round.seed_spent(work::Units::new(1_000));

                let mut chunk = crate::lp::chunk::Chunk::new(&lp, work::Weights::default());
                let mut board = crate::cut::round::tests::board::Board::default();
                let (advanced, taken) = round
                    .advance(
                        &mut lp, &mut pool, &objective, &mut chunk, &mut board, context,
                    )
                    .unwrap();
                assert!(matches!(advanced, crate::cut::round::Advanced::Ended(_)));
                assert_eq!(taken.work(), work::Units::new(0));
            }
        }

        pub(super) mod profiled {
            use std::collections::BTreeMap;
            use std::fmt;
            use std::sync::atomic::{AtomicU64, Ordering};
            use std::sync::{Arc, Mutex};

            use tracing::field::{Field, Visit};
            use tracing::span;

            use crate::cut::round;

            // A subscriber that enables every span and event, the cut loop's profile target included, and
            // counts the events by message. It leaves the profile's guard off unless it enables `everything`,
            // as a recorder that filters nothing does.
            #[derive(Clone, Debug, Default)]
            pub(crate) struct Profiled {
                next: Arc<AtomicU64>,
                counts: Arc<Mutex<BTreeMap<String, u64>>>,
                everything: bool,
            }

            impl Profiled {
                pub(crate) fn everything() -> Profiled {
                    Profiled {
                        everything: true,
                        ..Profiled::default()
                    }
                }

                pub(crate) fn counts(&self) -> BTreeMap<String, u64> {
                    self.counts.lock().unwrap().clone()
                }
            }

            struct Message(Option<String>);

            impl Visit for Message {
                fn record_debug(&mut self, field: &Field, value: &dyn fmt::Debug) {
                    if field.name() == "message" {
                        self.0 = Some(format!("{value:?}"));
                    }
                }
            }

            impl tracing::Subscriber for Profiled {
                fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
                    self.everything || metadata.target() != round::Profile::GUARD
                }

                fn new_span(&self, _attributes: &span::Attributes<'_>) -> span::Id {
                    span::Id::from_u64(self.next.fetch_add(1, Ordering::Relaxed) + 1)
                }

                fn record(&self, _span: &span::Id, _values: &span::Record<'_>) {}

                fn record_follows_from(&self, _span: &span::Id, _follows: &span::Id) {}

                fn event(&self, event: &tracing::Event<'_>) {
                    let mut message = Message(None);
                    event.record(&mut message);
                    if let Some(message) = message.0 {
                        *self.counts.lock().unwrap().entry(message).or_insert(0) += 1;
                    }
                }

                fn enter(&self, _span: &span::Id) {}

                fn exit(&self, _span: &span::Id) {}
            }
        }

        mod trial {
            use milp_simplex::{bound, outcome, solve};

            use crate::cut::gomory::tests::program;
            use crate::model::level;
            use crate::testing::rng;

            // A copy of the node LP at its optimum holds the same rows and boxes as the node LP and solves
            // to the same bound without a pivot, and solving it leaves the node LP's engine as it was.
            #[test]
            fn a_trial_copies_the_node_lp_at_its_optimum() {
                let mut rng = rng::Rng::new(89, 0);
                let mut copied = 0;
                for _ in 0..500 {
                    let mixed = program::program(&mut rng);
                    let mut lp = mixed.lp();
                    let request = solve::Request {
                        budget: solve::Budget {
                            pivots: solve::Pivots::new(10_000),
                        },
                        cutoff: None,
                        bound: solve::Bound::Each,
                    };
                    let bound = match lp.engine_mut().solve(request).unwrap() {
                        outcome::Outcome::Optimal(view) => view.safe().unwrap().unwrap(),
                        _ => continue,
                    };
                    let objective = lp
                        .formulation()
                        .objective(level::Id::new(0))
                        .unwrap()
                        .clone();
                    let before = lp.engine().counters();

                    let mut trial = lp.trial(&objective).unwrap();
                    let targets = lp
                        .formulation()
                        .map()
                        .columns()
                        .map(|(id, _)| bound::Target::Column(id.column()))
                        .chain(
                            lp.formulation()
                                .rows()
                                .iter()
                                .map(|row| bound::Target::Row(row.id())),
                        );
                    for target in targets {
                        assert_eq!(trial.engine().bounds(target), lp.engine().bounds(target));
                    }
                    let start = trial.engine().counters();
                    match trial.engine_mut().solve(request).unwrap() {
                        // The exact bound is proved from each engine's own multipliers, so it agrees to
                        // within their rounding, and on the level's grid.
                        outcome::Outcome::Optimal(view) => {
                            let safe = view.safe().unwrap().unwrap();
                            let gap = safe.value().approximate() - bound.value().approximate();
                            assert!(gap.abs() < 1e-9, "{gap}: {mixed:?}");
                            assert_eq!(
                                objective.bound(&safe),
                                objective.bound(&bound),
                                "{mixed:?}"
                            );
                        }
                        other => panic!("{other:?}: {mixed:?}"),
                    }
                    assert_eq!(trial.engine().counters().pivots, start.pivots, "{mixed:?}");
                    assert_eq!(lp.engine().counters(), before);
                    copied += 1;
                }

                assert!(copied > 250, "{copied} copied");
            }
        }
    }

    use crate::cut;
    use crate::cut::families;
    use crate::cut::fixture;
    use crate::cut::gomory::settings as gomory_settings;
    use crate::cut::gomory::tests::program;
    use crate::cut::pool;
    use crate::cut::round;
    use crate::model::ratio;
    use crate::testing::rng;

    const PROGRAMS: usize = 1_500;

    fn checked(progress: gomory_settings::Progress) -> gomory_settings::Settings {
        gomory_settings::Settings {
            limit: gomory_settings::Limit::Own(ratio::Ratio::new(1, 1).unwrap()),
            progress,
            ..gomory_settings::Settings::default()
        }
    }

    fn standard() -> families::Families {
        families::Families::of(families::Mode::On)
    }

    fn with_gomory() -> families::Families {
        standard().with(cut::Family::Gomory)
    }

    // Every cut in the node LP holds at every point of the program.
    fn valid(mixed: &fixture::Mixed, driven: &looping::driven::Driven) {
        let enumeration = fixture::Enumeration::new(mixed);
        for (terms, range) in &driven.cuts {
            let milp_simplex::row::Range::AtMost(upper) = range else {
                panic!("a cut is an upper limit: {range:?}");
            };
            let cut = cut::Cut::new(
                terms.clone(),
                *upper,
                cut::Family::Gomory,
                pool::Proof::Legacy {
                    boxes: fixture::Mixed::boxes(&mixed.lp()).validity(),
                },
            );
            enumeration.cut(&cut).unwrap();
        }
    }

    // With the tableau family's cuts held to their own limit, or with the check on under the shared
    // limit, the first round appends the standard families' cuts exactly as without the family, in
    // the same order, before any of its own; every cut either run appends holds at every point.
    #[test]
    fn the_standard_families_choose_as_without_the_tableau_family() {
        let mut rng = rng::Rng::new(73, 0);
        let (mut compared, mut beside) = (0, 0);
        for _ in 0..PROGRAMS {
            let mixed = program::program(&mut rng);
            let Some(default) = looping::driven::Driven::run(
                &mixed,
                standard(),
                gomory_settings::Settings::default(),
                1 << 40,
            ) else {
                continue;
            };
            let shared = gomory_settings::Settings {
                progress: gomory_settings::Progress::Grid,
                ..gomory_settings::Settings::default()
            };
            for settings in [
                checked(gomory_settings::Progress::Off),
                checked(gomory_settings::Progress::Grid),
                shared,
            ] {
                let progress = settings.progress;
                let run =
                    looping::driven::Driven::run(&mixed, with_gomory(), settings, 1 << 40).unwrap();
                let own = default.first;
                assert!(run.cuts.len() >= own, "{mixed:?}");
                assert_eq!(
                    run.cuts.get(..own),
                    default.cuts.get(..own),
                    "the first round's standard cuts, {progress:?}: {mixed:?}"
                );
                if progress == gomory_settings::Progress::Grid {
                    assert_eq!(
                        run.first, own,
                        "only the standard cuts go in first: {mixed:?}"
                    );
                }
                if run.first > own {
                    beside += 1;
                }
                valid(&mixed, &run);
            }
            valid(&mixed, &default);
            compared += 1;
        }

        assert!(
            compared > 800 && beside > 100,
            "{compared} compared, {beside} with tableau cuts beside"
        );
    }

    // A pass the check rejects leaves no trace: outside the check's own actions, every action ends
    // as without the family with the same work and the same engine work on the node LP, the node
    // LP holds the same cuts, the events and bounds raised are the same, and so is the harvest. The
    // one action that differs is the first round's separation, which also read the tableau, its
    // work charged and what it added set aside from scheduling, as is the check's. A kept pass's
    // cuts all hold at every point. Under the shared limit with the check on, the same holds.
    #[test]
    fn a_rejected_pass_leaves_the_loop_as_without_the_family() {
        let shared = gomory_settings::Settings {
            progress: gomory_settings::Progress::Grid,
            ..gomory_settings::Settings::default()
        };
        for (seed, settings) in [(79, checked(gomory_settings::Progress::Grid)), (89, shared)] {
            let progress = settings.progress;
            let mut rng = rng::Rng::new(seed, 0);
            let (mut rejected, mut kept) = (0, 0);
            for _ in 0..PROGRAMS {
                let mixed = program::program(&mut rng);
                let Some(default) = looping::driven::Driven::run(
                    &mixed,
                    standard(),
                    gomory_settings::Settings::default(),
                    2_000,
                ) else {
                    continue;
                };
                let run =
                    looping::driven::Driven::run(&mixed, with_gomory(), settings, 2_000).unwrap();
                valid(&mixed, &run);
                if !run.tried() {
                    continue;
                }
                if run.kept() {
                    kept += 1;
                    continue;
                }
                rejected += 1;

                let (ours, theirs) = (run.untried(), default.untried());
                assert_eq!(ours.len(), theirs.len(), "{mixed:?}");
                let first = theirs.first().unwrap();
                let ours_first = ours.first().unwrap();
                // A first round with no standard cut ends in the check's last action instead. What
                // the tableau's reading added is set aside, and so is every action of the check.
                assert!(ours_first.work >= first.work, "{mixed:?}");
                assert_eq!(
                    ours_first.work.less(ours_first.apart),
                    first.work,
                    "{mixed:?}"
                );
                assert_eq!(first.apart.get(), 0, "{mixed:?}");
                for action in run.actions.iter().filter(|action| action.trying) {
                    assert_eq!(action.apart, action.work, "{mixed:?}");
                }
                for (ours, theirs) in ours.iter().zip(&theirs).skip(1) {
                    assert_eq!(ours, theirs, "{progress:?}: {mixed:?}");
                }
                assert_eq!(run.cuts, default.cuts, "{mixed:?}");
                assert_eq!(run.board.events, default.board.events, "{mixed:?}");
                assert_eq!(run.board.raised, default.board.raised, "{mixed:?}");
                assert_eq!(run.harvest, default.harvest, "{mixed:?}");
            }

            assert!(
                rejected > 50 && kept > 50,
                "{progress:?}: {rejected} rejected, {kept} kept"
            );
        }
    }

    // Under the shared limit with the check off, every nonzero the tableau family reads counts
    // towards the loop's cap on reading, as the rows' do, so the loop ends where it always did; once
    // the family stands apart, under a limit of its own or with the check on, the tableau's reading
    // is charged but leaves the cap to the standard families.
    #[test]
    fn the_tableau_reading_counts_towards_the_cap_only_under_the_shared_limit() {
        let mut rng = rng::Rng::new(97, 0);
        let (mut compared, mut apart) = (0, 0);
        let shared = gomory_settings::Settings {
            progress: gomory_settings::Progress::Grid,
            ..gomory_settings::Settings::default()
        };
        for _ in 0..PROGRAMS / 3 {
            let mixed = program::program(&mut rng);
            let Some(together) = looping::driven::Driven::run(
                &mixed,
                with_gomory(),
                gomory_settings::Settings::default(),
                1 << 40,
            ) else {
                continue;
            };
            let (start, end) = together.touched;
            assert_eq!(end - start, together.board.separated, "{mixed:?}");
            for settings in [checked(gomory_settings::Progress::Off), shared] {
                let run =
                    looping::driven::Driven::run(&mixed, with_gomory(), settings, 1 << 40).unwrap();
                let (start, end) = run.touched;
                assert!(end - start <= run.board.separated, "{mixed:?}");
                if end - start < run.board.separated {
                    apart += 1;
                }
            }
            compared += 1;
        }

        assert!(
            compared > 200 && apart > 200,
            "{compared} compared, {apart} with the tableau read apart"
        );
    }

    // The profile's reads run only under a subscriber that enables the target and leaves the guard
    // off: one that enables every target, as an unfiltered recorder does, leaves them off.
    #[test]
    fn only_a_subscriber_that_names_the_profile_turns_it_on() {
        assert!(!round::Profile::on());
        assert!(tracing::subscriber::with_default(
            looping::profiled::Profiled::default(),
            round::Profile::on
        ));
        assert!(!tracing::subscriber::with_default(
            looping::profiled::Profiled::everything(),
            round::Profile::on
        ));
    }

    // Under a subscriber that turns the profile's reads on, the loop takes the same actions, raises
    // the same bounds and appends the same cuts as with none, with and without the tableau family,
    // and the profile's events fire.
    #[test]
    fn a_profile_changes_nothing_the_loop_does() {
        let mut rng = rng::Rng::new(79, 0);
        let profiled = looping::profiled::Profiled::default();
        let mut compared = 0;
        for _ in 0..PROGRAMS / 5 {
            let mixed = program::program(&mut rng);
            for (families, settings) in [
                (standard(), gomory_settings::Settings::default()),
                (with_gomory(), checked(gomory_settings::Progress::Grid)),
            ] {
                let Some(plain) = looping::driven::Driven::run(&mixed, families, settings, 1 << 40)
                else {
                    continue;
                };
                let watched = tracing::subscriber::with_default(profiled.clone(), || {
                    looping::driven::Driven::run(&mixed, families, settings, 1 << 40)
                })
                .unwrap();
                assert_eq!(watched.actions, plain.actions, "{mixed:?}");
                assert_eq!(watched.board.events, plain.board.events, "{mixed:?}");
                assert_eq!(watched.board.raised, plain.board.raised, "{mixed:?}");
                assert_eq!(watched.board.separated, plain.board.separated, "{mixed:?}");
                assert_eq!(watched.cuts, plain.cuts, "{mixed:?}");
                assert_eq!(watched.first, plain.first, "{mixed:?}");
                assert_eq!(watched.harvest, plain.harvest, "{mixed:?}");
                assert_eq!(watched.touched, plain.touched, "{mixed:?}");
                compared += 1;
            }
        }
        let counts = profiled.counts();
        assert!(compared > 100, "{compared}");
        for message in [
            "cut_appended",
            "cut_resolved",
            "cut_status",
            "cut_duplicates",
            "cut_ended",
        ] {
            assert!(
                counts.get(message).is_some_and(|count| *count > 0),
                "{counts:?}"
            );
        }
    }

    mod action {
        use crate::control::work;
        use crate::lp::accounting;

        // One action of a driven loop: whether it was a step of a pass's check, whether it went on with
        // a tableau pass begun in an earlier action, the work it charged and the part of it set aside
        // from scheduling, whether it ended the loop, and what the node LP's engine did in it.
        #[derive(Clone, Debug, PartialEq, Eq)]
        pub(crate) struct Action {
            pub(crate) trying: bool,
            pub(crate) stepping: bool,
            pub(crate) work: work::Units,
            pub(crate) apart: work::Units,
            pub(crate) ended: bool,
            pub(crate) engine: accounting::Spent,
        }
    }

    mod board {
        use crate::certificate::proof;
        use crate::control::tally;
        use crate::model::{level, value};
        use crate::space::{change, fixing, hold, record, shared, solution, validity};

        // The shared state a root loop runs against in these tests: no incumbent unless one is set,
        // nothing held, and every event and bound it records kept in order, the greatest bound raised
        // read back as the level's, with the nonzeros separation read.
        #[derive(Clone, Debug, Default)]
        pub(crate) struct Board {
            pub(crate) incumbent: Option<solution::Solution<()>>,
            pub(crate) events: Vec<record::Event>,
            pub(crate) raised: Vec<i128>,
            pub(crate) separated: u64,
            counters: record::Counters,
        }

        impl record::Recorder for Board {
            fn count(&mut self, tally: tally::Tally) {
                self.separated += tally.separated();
            }

            fn time(&mut self, _span: record::Span) {}

            fn event(&mut self, event: record::Event) {
                self.events.push(event);
            }
        }

        impl shared::Shared for Board {
            type Witness = ();

            fn offer(&mut self, _solution: solution::Solution<()>) -> shared::Offered {
                shared::Offered::Kept
            }

            fn raise(&mut self, bound: proof::Proven) -> shared::Raised {
                if let proof::Proven::Bound(bound) = bound {
                    self.raised.push(bound.integral().unwrap());
                }
                shared::Raised::Raised
            }

            fn fix(&mut self, _change: change::Change, _validity: validity::Validity) {}

            fn incumbent(&self) -> Option<&solution::Solution<()>> {
                self.incumbent.as_ref()
            }

            fn bound(&self) -> Option<proof::Proven> {
                self.raised
                    .iter()
                    .max()
                    .map(|bound| proof::Proven::Bound(value::Value::from(*bound)))
            }

            fn held(&self) -> &[hold::Hold] {
                &[]
            }

            fn open(&self) -> bool {
                true
            }

            fn level(&self) -> level::View {
                level::View::new(level::Id::new(0), crate::model::level::Position::Last)
            }

            fn fixings(&self) -> fixing::View<'_> {
                fixing::View::new(&[])
            }

            fn record(&mut self) -> &mut dyn record::Recorder {
                self
            }

            fn counters(&self) -> &record::Counters {
                &self.counters
            }

            fn resolve(&mut self) {}
        }
    }
}
