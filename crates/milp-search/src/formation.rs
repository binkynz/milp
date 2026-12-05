//! Shared problem formation, column-stage presolve, and layered domain seams.

pub mod pipeline;

pub(crate) mod cache;

use std::rc::Rc;
use std::sync::Arc;

use milp_core::certificate::proof;
use milp_core::control::{job, tally, work};
use milp_core::cut::base;
use milp_core::invariant;
use milp_core::model::{column, level, problem, row};
use milp_core::presolve::{outcome, postsolve, settings};
use milp_core::space::{self, acceptor, change, hold, lazy, method, point, solution};

use crate::member::{self, crushed};

/// Factory closure constructing a caller domain over a lowered problem and shared hold reader.
pub type Factory<'p, L, A> =
    Rc<dyn Fn(&Arc<L>, Rc<member::Holds>) -> Result<A, invariant::Error> + 'p>;

/// Layered caller domain crossing both the outer presolve map and the inner column-stage map.
pub type Layered<A> = crushed::Crushed<crushed::Crushed<Domain<A>>>;

/// Deferred lowering closure executed once on first read when no eager lowering is supplied.
pub type Lower<'p, L> = Rc<dyn Fn() -> Result<Arc<L>, Error> + 'p>;

/// Caller domain wrapper forwarding acceptance, holds, and coordinate mapping while providing a
/// default [`base::BaseSource`] implementation.
#[derive(Clone, Debug)]
pub struct Domain<A> {
    inner: A,
}

impl<A> Domain<A> {
    /// Wraps `inner` as a formation domain.
    pub fn new(inner: A) -> Domain<A> {
        Domain { inner }
    }

    /// Returns a reference to the wrapped caller domain.
    pub fn inner(&self) -> &A {
        &self.inner
    }

    /// Unwraps and returns the inner caller domain.
    pub fn into_inner(self) -> A {
        self.inner
    }
}

impl<A: acceptor::Acceptor> acceptor::Acceptor for Domain<A> {
    type Witness = A::Witness;

    fn accept(
        &self,
        point: &point::Point,
        meter: &mut work::Meter,
    ) -> Result<proof::Accepted<A::Witness>, acceptor::Refusal> {
        self.inner.accept(point, meter)
    }

    fn accept_paced(
        &self,
        point: &point::Point,
        meter: &mut work::Meter,
        pace: &mut job::Pace,
    ) -> Result<proof::Accepted<A::Witness>, acceptor::Refusal> {
        self.inner.accept_paced(point, meter, pace)
    }

    fn accept_source(
        &self,
        point: &point::Point,
        source: lazy::Source,
        meter: &mut work::Meter,
        pace: &mut job::Pace,
    ) -> Result<proof::Accepted<A::Witness>, acceptor::Refusal> {
        self.inner.accept_source(point, source, meter, pace)
    }

    fn rank(&self, witness: &A::Witness) -> solution::Rank {
        self.inner.rank(witness)
    }
}

impl<A: hold::HoldLowering> hold::HoldLowering for Domain<A> {
    fn hold(&self, level: level::Id, value: i128) -> Result<hold::Effect, invariant::Error> {
        self.inner.hold(level, value)
    }

    fn cap(&self, level: level::Id, value: i128) -> Result<hold::Effect, invariant::Error> {
        self.inner.cap(level, value)
    }

    fn support(&self, level: level::Id) -> (Vec<column::Id>, Vec<row::Id>) {
        self.inner.support(level)
    }
}

impl<A> base::BaseSource for Domain<A> {}

impl<A: space::Space> space::Space for Domain<A> {
    fn outward(&self, change: change::Change) -> Option<change::Change> {
        self.inner.outward(change)
    }

    fn inward(&self, change: change::Change) -> Option<change::Change> {
        self.inner.inward(change)
    }

    fn point_outward(&self, point: point::Relaxed) -> point::Relaxed {
        self.inner.point_outward(point)
    }

    fn exact_outward(&self, point: point::Point) -> Option<point::Point> {
        self.inner.exact_outward(point)
    }

    fn exact_inward(&self, point: point::Point) -> Option<point::Point> {
        self.inner.exact_inward(point)
    }
}

/// Optional eager lowering seed and column-stage presolve output shared across formations.
#[derive(Debug)]
pub struct Stage<L> {
    seed: Option<Arc<L>>,
    problem: Option<Arc<problem::MipProblem>>,
    stage: Option<(Arc<problem::MipProblem>, Arc<postsolve::Postsolve>)>,
    counts: outcome::Counts,
    run: StageRun,
}

impl<L> Default for Stage<L> {
    fn default() -> Stage<L> {
        Stage {
            seed: None,
            problem: None,
            stage: None,
            counts: outcome::Counts::default(),
            run: StageRun::Whole,
        }
    }
}

impl<L> Clone for Stage<L> {
    fn clone(&self) -> Stage<L> {
        Stage {
            seed: self.seed.clone(),
            problem: self.problem.clone(),
            stage: self.stage.clone(),
            counts: self.counts,
            run: self.run,
        }
    }
}

impl<L: method::Emitted> Stage<L> {
    /// Runs the column stage over a contiguous copy of `seed`'s problem with no comparison cap.
    pub fn new(seed: Arc<L>, acceptance: acceptor::Acceptance) -> Stage<L> {
        Stage::within(seed, acceptance, None, None)
    }

    /// Runs the column stage under optional comparison `room` and job `pace`.
    pub fn within(
        seed: Arc<L>,
        acceptance: acceptor::Acceptance,
        room: Option<u64>,
        pace: Option<&mut job::Pace>,
    ) -> Stage<L> {
        Stage::within_dual_fix(seed, acceptance, settings::DualFix::Off, room, pace)
    }

    /// Runs the column stage with configurable lock-based dual fixing, `room`, and `pace`.
    pub fn within_dual_fix(
        seed: Arc<L>,
        acceptance: acceptor::Acceptance,
        dual_fix: settings::DualFix,
        room: Option<u64>,
        pace: Option<&mut job::Pace>,
    ) -> Stage<L> {
        let problem = Arc::new(seed.problem().clone());
        let lowering = member::Holds::new(Arc::clone(&problem));
        let ran = milp_core::presolve::stage::Stage::new(settings::Columns::on())
            .dual_fix(dual_fix)
            .within(&problem, &lowering, acceptance, room, pace);
        let counts = ran.counts();
        let (stage, run) = match ran {
            outcome::Outcome::Reduced(reduced) => (
                Some((
                    Arc::clone(reduced.problem()),
                    Arc::clone(reduced.postsolve()),
                )),
                StageRun::Whole,
            ),
            outcome::Outcome::Unchanged(_) | outcome::Outcome::Infeasible(_) => {
                (None, StageRun::Whole)
            }
            outcome::Outcome::Stopped(_) => (None, StageRun::Stopped),
        };

        Stage {
            seed: Some(seed),
            problem: Some(problem),
            stage,
            counts,
            run,
        }
    }

    /// Wraps an eager lowering `seed` without running the column stage.
    pub fn unstaged(seed: Arc<L>) -> Stage<L> {
        Stage {
            seed: Some(seed),
            ..Stage::default()
        }
    }
}

impl<L> Stage<L> {
    /// Returns the eager lowering seed, if present.
    pub fn seed(&self) -> Option<&Arc<L>> {
        self.seed.as_ref()
    }

    /// Returns the contiguous copy of the seed problem created by the stage, if it ran.
    pub fn problem(&self) -> Option<&Arc<problem::MipProblem>> {
        self.problem.as_ref()
    }

    /// Returns the staged problem and postsolve map, or `None` when the stage left it unchanged.
    pub fn stage(&self) -> Option<&(Arc<problem::MipProblem>, Arc<postsolve::Postsolve>)> {
        self.stage.as_ref()
    }

    /// Returns the entry, scan, and reduction counts measured by the column stage.
    pub fn counts(&self) -> outcome::Counts {
        self.counts
    }

    /// Returns whether the column stage finished completely or stopped early.
    pub fn run(&self) -> StageRun {
        self.run
    }

    /// Prices the stage's reads and scans into a setup [`tally::Tally`] under `weights`.
    pub fn tally(&self, weights: work::Weights) -> tally::Tally {
        let counts = self.counts;
        let charged = weights
            .read(counts.entries.saturating_sub(counts.screened))
            .add(weights.screen(counts.screened));
        let screened = match weights.screen_per_64 {
            0 => 0,
            _ => counts.screened,
        };
        let read = tally::Tally::charged(charged)
            .add(tally::Tally::read(counts.entries))
            .add(tally::Tally::priced(tally::Priced::screen(screened)))
            .add(tally::Tally::apart(tally::Apart::screen(counts.hashed)));
        match counts.scans {
            0 => read,
            scans => read
                .add(tally::Tally::charged(weights.scan(scans)))
                .add(tally::Tally::scan(scans)),
        }
    }
}

/// Whether the column stage ran to completion or stopped early under its room or job limit.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StageRun {
    /// Stage ran to completion.
    Whole,
    /// Stage stopped early and left the problem unreduced.
    Stopped,
}

/// Error returned when forming a lowered problem fails.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum Error {
    /// Presolve or lowering proved no point satisfies the problem's rows.
    #[error("no point meets the rows")]
    Unreachable,
    /// Internal invariant violation while lowering or forming.
    #[error(transparent)]
    Invariant(#[from] invariant::Error),
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::rc::Rc;
    use std::sync::Arc;

    use milp_core::model::row as core_row;
    use milp_core::model::{builder, column, level, objective, problem, tie};
    use milp_core::presolve::settings;
    use milp_core::space::start;
    use milp_core::testing::{accepting, lowered};
    use milp_simplex::{column as engine_column, row};

    use crate::formation::{self, pipeline};

    // What the fixture's lowering read to build: what its first reader that forms is charged.
    const READ: u64 = 7;

    // x0 and x1 in [0, 2] are equal in the one row and the one cost and sit on tie coordinates 0 and
    // 1, so the column stage merges them into one column whose total its way back fills into x0 first;
    // x2 in [0, 5] stands alone.
    fn merged() -> problem::MipProblem {
        let mut built = builder::Builder::new();
        for upper in [2, 2, 5] {
            built
                .column(
                    engine_column::Bounds::new(0, upper).unwrap(),
                    column::Integrality::Integer,
                )
                .unwrap();
        }
        let id = column::Id::new;
        built
            .row(
                vec![(id(0), 1), (id(1), 1), (id(2), 1)],
                row::Range::Equal(5),
                core_row::Origin::Model(core_row::Tag::new(0)),
            )
            .unwrap();
        built
            .objective(vec![(id(0), 1), (id(1), 1), (id(2), 5)])
            .unwrap();
        built
            .level(level::Level::new(
                objective::Id::new(0),
                0,
                Some(1),
                level::Rule::Exact,
                None,
                level::Position::Last,
            ))
            .unwrap();
        for (slot, at) in [(0, 0), (1, 1)] {
            built
                .tie(tie::Entry::new(tie::Coordinate::new(at), id(slot), 1))
                .unwrap();
        }

        built.build()
    }

    // The same columns with two more, x3 in [0, 3] and x4 in [0, 4], held by a row of x3 alone at 2
    // and a row of x3 and x4 at least 3, and a row of x2 and x4 at most 9 that no point can break, so
    // presolve fixes x3 and removes rows; every column and row keyed, x2 and x4 by one key.
    fn keyed() -> problem::MipProblem {
        let mut built = builder::Builder::new();
        for upper in [2, 2, 5, 3, 4] {
            built
                .column(
                    engine_column::Bounds::new(0, upper).unwrap(),
                    column::Integrality::Integer,
                )
                .unwrap();
        }
        let id = column::Id::new;
        let model = || core_row::Origin::Model(core_row::Tag::new(0));
        for (terms, range) in [
            (
                vec![(id(0), 1), (id(1), 1), (id(2), 1)],
                row::Range::Equal(5),
            ),
            (vec![(id(3), 1)], row::Range::Equal(2)),
            (vec![(id(2), 1), (id(4), 1)], row::Range::AtMost(9)),
            (vec![(id(3), 1), (id(4), 1)], row::Range::AtLeast(3)),
        ] {
            built.row(terms, range, model()).unwrap();
        }
        built
            .objective(vec![
                (id(0), 1),
                (id(1), 1),
                (id(2), 5),
                (id(3), 1),
                (id(4), 1),
            ])
            .unwrap();
        built
            .level(level::Level::new(
                objective::Id::new(0),
                0,
                Some(1),
                level::Rule::Exact,
                None,
                level::Position::Last,
            ))
            .unwrap();
        for (slot, at) in [(0, 0), (1, 1)] {
            built
                .tie(tie::Entry::new(tie::Coordinate::new(at), id(slot), 1))
                .unwrap();
        }
        let key = |listed: &[u64]| {
            listed
                .iter()
                .map(|listed| Some(milp_core::model::key::Key::new(*listed)))
                .collect()
        };

        built
            .build()
            .keyed(milp_core::model::key::Keys::new(
                key(&[10, 11, 12, 13, 12]),
                key(&[20, 21, 22, 23]),
            ))
            .unwrap()
    }

    // The fixture's lowering, and what builds it again, counting each build in `builds`.
    fn lowering(
        builds: &Rc<Cell<u32>>,
    ) -> (
        Arc<lowered::Lowered>,
        formation::Lower<'static, lowered::Lowered>,
    ) {
        lowering_of(merged(), builds)
    }

    // The same over `problem`.
    fn lowering_of(
        problem: problem::MipProblem,
        builds: &Rc<Cell<u32>>,
    ) -> (
        Arc<lowered::Lowered>,
        formation::Lower<'static, lowered::Lowered>,
    ) {
        let lowered = Arc::new(lowered::Lowered::new(problem, READ));
        let (built, counted) = (Arc::clone(&lowered), Rc::clone(builds));
        let lower: formation::Lower<'static, lowered::Lowered> = Rc::new(move || {
            counted.set(counted.get() + 1);
            Ok(Arc::clone(&built))
        });

        (lowered, lower)
    }

    // The pipeline over `stage` with the accepting domain, presolving the search's problem under
    // `presolve`, and the count of the lowering's builds.
    fn pipeline(
        stage: impl FnOnce(Arc<lowered::Lowered>) -> formation::Stage<lowered::Lowered>,
        presolve: settings::Settings,
    ) -> (
        pipeline::Pipeline<'static, lowered::Lowered, accepting::Accepting>,
        formation::Stage<lowered::Lowered>,
        Rc<Cell<u32>>,
    ) {
        pipeline_of(merged(), stage, presolve, None)
    }

    // The same over `problem`, the search started from `start` where one is given.
    fn pipeline_of(
        problem: problem::MipProblem,
        stage: impl FnOnce(Arc<lowered::Lowered>) -> formation::Stage<lowered::Lowered>,
        presolve: settings::Settings,
        start: Option<Rc<start::Keyed>>,
    ) -> (
        pipeline::Pipeline<'static, lowered::Lowered, accepting::Accepting>,
        formation::Stage<lowered::Lowered>,
        Rc<Cell<u32>>,
    ) {
        let builds = Rc::new(Cell::new(0));
        let (lowered, lower) = lowering_of(problem, &builds);
        let stage = stage(lowered);
        let factory = Rc::new(|_: &Arc<lowered::Lowered>, _| Ok(accepting::Accepting));

        (
            pipeline::Pipeline::new(lower, &stage, presolve, factory, (start, None)),
            stage,
            builds,
        )
    }

    mod charge {
        use std::cell::Cell;
        use std::rc::Rc;
        use std::sync::Arc;

        use milp_core::invariant;
        use milp_core::presolve::{self, postsolve, settings};
        use milp_core::space::{acceptor, method};
        use milp_core::testing::accepting;

        use crate::formation::{self, cache};

        // The accepting domain presolve reads the holds through, made for every reader.
        fn domain(
            _: &Arc<milp_core::testing::lowered::Lowered>,
            _: Arc<postsolve::Postsolve>,
        ) -> Result<accepting::Accepting, invariant::Error> {
            Ok(accepting::Accepting)
        }

        // Reading the lowering's problem for a digest, or the stage's problem's rows, charges no one:
        // the first reader that forms is charged what building the lowering read, whether or not those
        // read it first, and every later reader nothing. The lowering is built once.
        #[test]
        fn only_the_first_reader_that_forms_is_charged_the_lowering() {
            let builds = Rc::new(Cell::new(0));
            let (_, lower) = super::lowering(&builds);
            let cache = cache::Cache::new(
                lower,
                &formation::Stage::default(),
                settings::Settings::off(),
                None,
            );
            let other = cache.clone();

            assert!(cache.relaxation().is_ok());
            assert!(other.staged().is_ok());
            assert_eq!(cache.own().unwrap().read.entries, super::READ);
            assert_eq!(other.own().unwrap().read.entries, 0);
            assert_eq!(cache.own().unwrap().read.entries, 0);
            // With presolve off the search reads the stage's problem as the others do, from no second
            // build and at no second charge.
            assert_eq!(other.reduced(domain).unwrap().read.entries, 0);
            assert_eq!(builds.get(), 1);
        }

        // What presolving the search's problem read goes to the reader whose call built it, on top of
        // the lowering's entries where that reader is also the first to form, and to no later reader.
        #[test]
        fn presolve_entries_go_only_to_the_reader_that_built_them() {
            let builds = Rc::new(Cell::new(0));
            let (lowered, lower) = super::lowering(&builds);
            let ran = presolve::Presolve::new(settings::Settings::on())
                .run(method::Emitted::problem(&*lowered), &accepting::Accepting);
            let entries = ran.entries();
            assert!(entries > 0);

            let first = cache::Cache::new(
                Rc::clone(&lower),
                &formation::Stage::default(),
                settings::Settings::on(),
                None,
            );
            assert_eq!(
                first.reduced(domain).unwrap().read.entries,
                super::READ + entries
            );
            assert_eq!(first.clone().reduced(domain).unwrap().read.entries, 0);
            assert_eq!(first.own().unwrap().read.entries, 0);

            let second = cache::Cache::new(
                lower,
                &formation::Stage::default(),
                settings::Settings::on(),
                None,
            );
            assert_eq!(second.own().unwrap().read.entries, super::READ);
            assert_eq!(second.reduced(domain).unwrap().read.entries, entries);
            assert_eq!(second.reduced(domain).unwrap().read.entries, 0);
            assert_eq!(builds.get(), 2);
        }

        // A stage run over a seed hands the readers that seed and the copy the stage read: the
        // lowering is never built again, and the first reader that forms is still charged what the
        // seed's build read.
        #[test]
        fn a_staged_seed_is_read_in_place_of_a_build() {
            let builds = Rc::new(Cell::new(0));
            let (lowered, lower) = super::lowering(&builds);
            let staged = formation::Stage::new(Arc::clone(&lowered), acceptor::Acceptance::Every);
            let cache = cache::Cache::new(lower, &staged, settings::Settings::off(), None);

            let (seed, copy) = cache.relaxation().unwrap();
            assert!(Arc::ptr_eq(seed, &lowered));
            assert!(Arc::ptr_eq(copy, staged.problem().unwrap()));
            let own = cache.own().unwrap();
            assert!(Arc::ptr_eq(&own.problem, &staged.stage().unwrap().0));
            assert_eq!(own.read.entries, super::READ);
            assert_eq!(builds.get(), 0);

            let (_, never) = super::lowering(&builds);
            let unstaged = cache::Cache::new(
                never,
                &formation::Stage::unstaged(Arc::clone(&lowered)),
                settings::Settings::off(),
                None,
            );
            assert!(Arc::ptr_eq(unstaged.relaxation().unwrap().0, &lowered));
            assert_eq!(unstaged.own().unwrap().read.entries, super::READ);
            assert_eq!(builds.get(), 0);
        }
    }

    mod domain {
        use milp_core::certificate::proof;
        use milp_core::control::{self, job, stop, work};
        use milp_core::space::{acceptor, point, solution};

        use crate::formation;

        // Domain forwards `accept_paced` refusals and preserves whether they were judged or unread.
        struct Refusing;

        impl acceptor::Acceptor for Refusing {
            type Witness = point::Point;

            fn accept(
                &self,
                _point: &point::Point,
                _meter: &mut work::Meter,
            ) -> Result<proof::Accepted<point::Point>, acceptor::Refusal> {
                Err(acceptor::Refusal::new())
            }

            fn accept_paced(
                &self,
                point: &point::Point,
                meter: &mut work::Meter,
                pace: &mut job::Pace,
            ) -> Result<proof::Accepted<point::Point>, acceptor::Refusal> {
                match pace.stopped() {
                    Some(_) => Err(acceptor::Refusal::unread()),
                    None => self.accept(point, meter),
                }
            }

            fn rank(&self, _witness: &point::Point) -> solution::Rank {
                solution::Rank::new(Vec::<i128>::new(), Vec::new())
            }
        }

        #[test]
        fn domain_forwards_judged_and_unread_refusals() {
            let one = work::Units::new(1);
            let far = job::Job::new(work::Limit::At(work::Units::new(u64::MAX / 2)), None);
            let stopped = job::Job::new(work::Limit::At(work::Units::new(1)), None);
            stopped.stop(stop::Cause::Limit);

            let wrapped = formation::Domain::new(Refusing);
            let mut pace_far = job::Pace::new(
                Some(&far),
                control::Point::Heuristic,
                work::Grain::new(one, one),
            );
            let err_far = acceptor::Acceptor::accept_paced(
                &wrapped,
                &point::Point::new(vec![0]),
                &mut work::Meter::default(),
                &mut pace_far,
            )
            .unwrap_err();
            assert!(err_far.judged());

            let mut pace_stopped = job::Pace::new(
                Some(&stopped),
                control::Point::Heuristic,
                work::Grain::new(one, one),
            );
            let err_stopped = acceptor::Acceptor::accept_paced(
                &wrapped,
                &point::Point::new(vec![0]),
                &mut work::Meter::default(),
                &mut pace_stopped,
            )
            .unwrap_err();
            assert!(!err_stopped.judged());
        }
    }

    mod layered {
        use std::rc::Rc;
        use std::sync::Arc;

        use milp_core::model::{column, key, row};
        use milp_core::presolve::{self, outcome, postsolve, settings};
        use milp_core::space::{self, acceptor, change, method, point, start};
        use milp_core::testing::accepting;
        use milp_simplex::{basis, bound};

        use crate::formation;
        use crate::member::crushed;

        // The search's domain reads a point of the stage's problem through the stage's way back,
        // inside, to the lowering's columns: the merged column's total fills x0 first. Its outer layer
        // is the reader's own way back, here the identity, so a fixing in the stage's problem's
        // columns goes out as it is, which the stage's way back, keeping a best point rather than
        // every point, would not let out. The search is the first reader that forms, and is charged
        // the lowering's build.
        #[test]
        fn the_stage_way_back_is_inside_and_the_reader_way_back_outside() {
            let (pipeline, staged, builds) = super::pipeline(
                |seed| formation::Stage::new(seed, acceptor::Acceptance::Every),
                settings::Settings::off(),
            );
            let (staged_problem, way) = staged.stage().unwrap();
            assert_eq!(staged_problem.columns().len(), 2);
            assert!(!way.keeps_every_point());

            let method::Formed::Ready(problem, layered, read) = (pipeline.search())().unwrap()
            else {
                panic!("not ready");
            };
            assert!(Arc::ptr_eq(&problem, staged_problem));
            assert_eq!(read.entries, super::READ);
            let found = acceptor::Acceptor::accept(
                &layered,
                &point::Point::new(vec![3, 2]),
                &mut milp_core::control::work::Meter::default(),
            )
            .unwrap();
            assert_eq!(found.witness(), &point::Point::new(vec![2, 1, 2]));
            let fixing = change::Change::new(column::Id::new(1), bound::Side::Upper, 2);
            assert_eq!(space::Space::outward(&layered, fixing), Some(fixing));
            assert_eq!(builds.get(), 0);
        }

        // The keys the searched problem keeps are those both ways back name: a column keeps its
        // lowering column's key where each way back says it stands for that one column alone, none for
        // a merged run's total, and a row keeps the key of the lowering's row each way kept as it. The
        // search's problem is the stage's presolved as presolve reduces it without keys, with those
        // keys; a start lent by them to a pipeline over the same lowering starts its search from the
        // statuses of the columns and rows whose key one of them holds alone, and a key two hold
        // matches nothing.
        #[test]
        fn the_searched_problem_keeps_the_keys_both_ways_back_name_and_a_start_crosses_by_them() {
            let mut reduced = 0;
            for presolve in [settings::Settings::off(), settings::Settings::on()] {
                let problem = super::keyed();
                let (pipeline, staged, _) = super::pipeline_of(
                    problem.clone(),
                    |seed| formation::Stage::new(seed, acceptor::Acceptance::Every),
                    presolve,
                    None,
                );
                let method::Formed::Ready(searched, layered, _) = (pipeline.search())().unwrap()
                else {
                    panic!("not ready");
                };
                let (staged, stage) = staged.stage().unwrap().clone();
                let lowering = crushed::Crushed::new(accepting::Accepting, Arc::clone(&stage));
                let plain = staged.as_ref().clone().keyed(key::Keys::default()).unwrap();
                let (expected, inner) =
                    match presolve::Presolve::new(presolve).run(&staged, &lowering) {
                        outcome::Outcome::Reduced(ran) => {
                            reduced += 1;
                            let outcome::Outcome::Reduced(bare) =
                                presolve::Presolve::new(presolve).run(&plain, &lowering)
                            else {
                                panic!("keys moved presolve");
                            };
                            assert_eq!(
                                ran.problem()
                                    .as_ref()
                                    .clone()
                                    .keyed(key::Keys::default())
                                    .unwrap(),
                                *bare.problem().as_ref()
                            );
                            (Arc::clone(ran.problem()), Arc::clone(ran.postsolve()))
                        }
                        outcome::Outcome::Unchanged(_) => (
                            Arc::clone(&staged),
                            Arc::new(postsolve::Postsolve::identity()),
                        ),
                        outcome::Outcome::Infeasible(_) => panic!("infeasible"),
                        outcome::Outcome::Stopped(_) => panic!("no room was given"),
                    };
                assert_eq!(searched, expected, "{presolve:?}");
                let alone = |way: &postsolve::Postsolve, slot: usize| match way
                    .members(column::Id::new(u32::try_from(slot).unwrap()))
                    .as_slice()
                {
                    [(listed, None)] => Some(*listed),
                    _ => None,
                };
                let kept = |way: &postsolve::Postsolve, from: usize, slot: usize| {
                    (0..from).find(|listed| {
                        matches!(
                            way.row(row::Id::new(u32::try_from(*listed).unwrap())),
                            Some(postsolve::RowFate::Kept { row, .. }) if row.slot() == slot
                        )
                    })
                };
                let columns = (0..searched.columns().len())
                    .map(|slot| {
                        let at = alone(&inner, slot)?;
                        problem.keys().column(alone(&stage, at.slot())?)
                    })
                    .collect::<Vec<_>>();
                let rows = (0..searched.rows().len())
                    .map(|slot| {
                        let at = kept(&inner, staged.rows().len(), slot)?;
                        let from = kept(&stage, problem.rows().len(), at)?;
                        problem
                            .keys()
                            .row(row::Id::new(u32::try_from(from).unwrap()))
                    })
                    .collect::<Vec<_>>();
                assert_eq!(
                    searched.keys(),
                    &key::Keys::new(columns, rows),
                    "{presolve:?}"
                );
                assert!(searched.keys().columns().iter().any(Option::is_none));
                assert!(searched.keys().columns().iter().any(Option::is_some));

                // A searched point whose every column holds a value of its own crosses both layers to
                // a lowering's point holding that value at the lowering column both ways back name.
                let values = (0..searched.columns().len())
                    .map(|slot| 10 + i64::try_from(slot).unwrap())
                    .collect::<Vec<_>>();
                let found = acceptor::Acceptor::accept(
                    &layered,
                    &point::Point::new(values.clone()),
                    &mut milp_core::control::work::Meter::default(),
                )
                .unwrap();
                assert_eq!(found.witness().values().len(), problem.columns().len());
                let mut crossed = 0;
                for (slot, value) in values.iter().enumerate() {
                    let Some(at) = alone(&inner, slot).and_then(|at| alone(&stage, at.slot()))
                    else {
                        continue;
                    };
                    assert_eq!(
                        found.witness().values().get(at.slot()),
                        Some(value),
                        "{presolve:?}"
                    );
                    crossed += 1;
                }
                assert!(crossed > 0, "{presolve:?}");

                let statuses = [
                    basis::Status::Basic,
                    basis::Status::Lower,
                    basis::Status::Upper,
                ];
                let status = |slot: usize| *statuses.get(slot % 3).unwrap();
                let basis = start::Start::new(
                    (0..searched.columns().len())
                        .map(|slot| (column::Id::new(u32::try_from(slot).unwrap()), status(slot)))
                        .collect(),
                    (0..searched.rows().len())
                        .map(|slot| (row::Id::new(u32::try_from(slot).unwrap()), status(slot + 1)))
                        .collect(),
                );
                let lent = pipeline.lent(&basis).unwrap();
                let (child, _, _) = super::pipeline_of(
                    problem.clone(),
                    |seed| formation::Stage::new(seed, acceptor::Acceptance::Every),
                    presolve,
                    Some(Rc::new(lent)),
                );
                let method::Formed::Started(_, _, _, started) = (child.search())().unwrap() else {
                    panic!("not started");
                };
                let unique = searched.keys().unique();
                let named = |key: Option<key::Key>| key.is_some();
                assert_eq!(
                    started,
                    start::Start::new(
                        basis
                            .columns()
                            .filter(|(id, _)| named(unique.column(*id)))
                            .collect(),
                        basis
                            .rows()
                            .filter(|(id, _)| named(unique.row(*id)))
                            .collect(),
                    ),
                    "{presolve:?}"
                );
                assert!(!started.is_empty());
                assert!(
                    unique.columns().iter().flatten().count()
                        < searched.keys().columns().iter().flatten().count()
                );
            }
            assert_eq!(reduced, 1);
        }
    }
}
