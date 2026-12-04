//! Shared solve job clock, hard work limits, nested deadline frames, and loop pacing.
//!
//! # References
//!
//! - Tobias Achterberg, Daniel Junglas, Roland Wunderling (2012). Deterministic parallelization through atomic task computation. US Patent Application US 2012/0311604 A1 (granted as US 8,601,486 B2).

mod deadline {
    //! Represent sub-phase hard frames as a shared stack of deadlines on the job's measured work clock, because one clock and stack keep every view aligned and ensure popped frames truncate inner frames cleanly.

    use std::cell::RefCell;

    use crate::control::{job, work};

    impl job::Deadline {
        /// Creates a deadline at `at` limit units with the given `origin`.
        pub fn new(at: work::Units, origin: job::Origin) -> job::Deadline {
            job::Deadline { at, origin }
        }

        /// Returns the measured work position at which this deadline expires.
        pub fn at(self) -> work::Units {
            self.at
        }

        /// Returns whether this deadline is [`job::Origin::Own`] or [`job::Origin::Inherited`].
        pub fn origin(self) -> job::Origin {
            self.origin
        }
    }

    #[derive(Debug, Default)]
    pub(super) struct Stack {
        deadlines: RefCell<Vec<job::Deadline>>,
    }

    impl Stack {
        pub(super) fn push(
            &self,
            done: work::Units,
            own: work::Units,
            limit: work::Units,
        ) -> usize {
            let held = self.innermost().map_or(limit, job::Deadline::at);
            let end = done.add(own);
            let deadline = match end < held {
                true => job::Deadline::new(end, job::Origin::Own),
                false => job::Deadline::new(held, job::Origin::Inherited),
            };
            let mut deadlines = self.deadlines.borrow_mut();
            deadlines.push(deadline);

            deadlines.len().saturating_sub(1)
        }

        pub(super) fn truncate(&self, depth: usize) {
            self.deadlines.borrow_mut().truncate(depth);
        }

        pub(super) fn innermost(&self) -> Option<job::Deadline> {
            self.deadlines.borrow().last().copied()
        }

        pub(super) fn own_end(&self) -> Option<work::Units> {
            self.deadlines
                .borrow()
                .iter()
                .rev()
                .find(|deadline| deadline.origin() == job::Origin::Own)
                .map(|deadline| deadline.at())
        }
    }
}
mod flight {
    use std::cell::Cell;
    use std::rc::Rc;

    use crate::control::{clock, tally, work};

    #[derive(Debug)]
    pub(super) struct Flight {
        units: Cell<work::Units>,
        total: Cell<work::Units>,
        ahead: Cell<work::Units>,
        reached: Cell<work::Units>,
        counted: Cell<clock::TickClock>,
        parent: Option<Rc<Flight>>,
    }

    impl Flight {
        pub(super) fn root() -> Flight {
            Flight {
                units: Cell::new(work::Units::new(0)),
                total: Cell::new(work::Units::new(0)),
                ahead: Cell::new(work::Units::new(0)),
                reached: Cell::new(work::Units::new(0)),
                counted: Cell::new(clock::TickClock::default()),
                parent: None,
            }
        }

        pub(super) fn below(parent: &Rc<Flight>) -> Flight {
            Flight {
                units: Cell::new(work::Units::new(0)),
                total: Cell::new(work::Units::new(0)),
                ahead: Cell::new(work::Units::new(0)),
                reached: Cell::new(work::Units::new(0)),
                counted: Cell::new(clock::TickClock::default()),
                parent: Some(Rc::clone(parent)),
            }
        }

        pub(super) fn units(&self) -> work::Units {
            self.units.get()
        }

        pub(super) fn total(&self) -> work::Units {
            self.total.get()
        }

        pub(super) fn job(&self) -> work::Units {
            match &self.parent {
                Some(parent) => parent.job(),
                None => self.units(),
            }
        }

        pub(super) fn add(&self, units: work::Units) {
            self.units.set(self.units.get().add(units));
            self.total.set(self.total.get().add(units));
            if let Some(parent) = &self.parent {
                parent.add(units);
            }
        }

        pub(super) fn withdraw(&self, units: work::Units) {
            let held = self.units.get();
            self.units.set(held.less(units));
            self.total.set(self.total.get().less(units));
            if let Some(parent) = &self.parent {
                parent.withdraw(units);
            }
        }

        pub(super) fn charged(&self, units: work::Units) {
            let held = self.units.get();
            let absorbed = units.min(held);
            self.units.set(held.less(absorbed));
            if let Some(parent) = &self.parent {
                parent.add(units.less(absorbed));
            }
        }

        pub(super) fn settled(&self, units: work::Units) {
            let held = self.units.get();
            self.units.set(held.less(units.min(held)));
        }

        pub(super) fn ahead(&self) -> work::Units {
            match &self.parent {
                Some(parent) => parent.ahead(),
                None => self.ahead.get(),
            }
        }

        pub(super) fn meter(&self, units: work::Units) {
            self.ahead.set(self.ahead.get().add(units));
            if let Some(parent) = &self.parent {
                parent.meter(units);
            }
        }

        pub(super) fn count(&self, tally: tally::Tally) {
            let before = self.counted.get();
            let mut after = before;
            after.add_tally(&tally);
            self.counted.set(after);
            let units = after.raw_units().less(before.raw_units());
            let held = self.ahead.get();
            let absorbed = units.min(held);
            self.ahead.set(held.less(absorbed));
            if let Some(parent) = &self.parent {
                parent.meter(units.less(absorbed));
            }
        }

        pub(super) fn counted(&self, units: work::Units) {
            let held = self.ahead.get();
            self.ahead.set(held.less(units));
        }

        pub(super) fn reached(&self) -> work::Units {
            match &self.parent {
                Some(parent) => parent.reached(),
                None => self.reached.get(),
            }
        }

        pub(super) fn reach(&self, units: work::Units) {
            self.reached.set(self.reached.get().add(units));
            if let Some(parent) = &self.parent {
                parent.reach(units);
            }
        }

        pub(super) fn settled_reach(&self, units: work::Units, priced: work::Units) {
            let held = self.reached.get();
            self.reached.set(held.less(units.min(priced)));
        }

        pub(super) fn settle(&self, tally: tally::Tally, priced: work::Units) {
            let before = self.counted.get();
            let mut after = before;
            after.add_tally(&tally);
            self.counted.set(after);
            let units = after.raw_units().less(before.raw_units());
            let held = self.reached.get();
            let absorbed = units.min(priced).min(held);
            self.reached.set(held.less(absorbed));
            if let Some(parent) = &self.parent {
                parent.handed(absorbed, units);
            }
        }

        fn handed(&self, reached: work::Units, units: work::Units) {
            self.reached.set(self.reached.get().less(reached));
            self.ahead.set(self.ahead.get().add(units));
            if let Some(parent) = &self.parent {
                parent.handed(reached, units);
            }
        }
    }
}
mod gap {
    use std::cell::Cell;

    use crate::control::{self, job, work};

    #[derive(Debug)]
    pub(super) struct ChargedGap {
        checks: Cell<u64>,
        last: Cell<work::Units>,
        previous: Cell<Option<control::Point>>,
        widest: Cell<work::Units>,
        opened: Cell<Option<control::Point>>,
        closed: Cell<Option<control::Point>>,
    }

    #[derive(Debug)]
    pub(super) struct MeasuredGap {
        last: Cell<work::Units>,
        widest: Cell<work::Units>,
        highest: Cell<work::Units>,
    }

    impl job::Gap {
        pub(super) fn new() -> job::Gap {
            job::Gap {
                charged: ChargedGap {
                    checks: Cell::new(0),
                    last: Cell::new(work::Units::new(0)),
                    previous: Cell::new(None),
                    widest: Cell::new(work::Units::new(0)),
                    opened: Cell::new(None),
                    closed: Cell::new(None),
                },
                measured: MeasuredGap {
                    last: Cell::new(work::Units::new(0)),
                    widest: Cell::new(work::Units::new(0)),
                    highest: Cell::new(work::Units::new(0)),
                },
            }
        }

        pub(super) fn checked(
            &self,
            point: control::Point,
            done: work::Units,
            measured: Option<work::Units>,
        ) {
            if let Some(measured) = measured {
                let stretch = measured.less(self.measured.last.get());
                self.measured
                    .widest
                    .set(self.measured.widest.get().max(stretch));
                self.measured.last.set(measured);
                self.measured
                    .highest
                    .set(self.measured.highest.get().max(measured));
            }
            let stretch = done.less(self.charged.last.get());
            if stretch > self.charged.widest.get() {
                self.charged.widest.set(stretch);
                self.charged.opened.set(self.charged.previous.get());
                self.charged.closed.set(Some(point));
            }
            self.charged
                .checks
                .set(self.charged.checks.get().saturating_add(1));
            self.charged.last.set(done);
            self.charged.previous.set(Some(point));
        }

        /// Total number of limit checks executed on the job.
        pub fn checks(&self) -> u64 {
            self.charged.checks.get()
        }

        /// Widest stretch of charged+in-flight work observed between consecutive checks.
        pub fn widest(&self) -> work::Units {
            self.charged.widest.get()
        }

        /// Control point opening [`job::Gap::widest`], or `None` if it began at solve entry.
        pub fn opened(&self) -> Option<control::Point> {
            self.charged.opened.get()
        }

        /// Control point closing [`job::Gap::widest`], if any check ran.
        pub fn closed(&self) -> Option<control::Point> {
            self.charged.closed.get()
        }

        /// Control point of the most recent check.
        pub fn previous(&self) -> Option<control::Point> {
            self.charged.previous.get()
        }

        /// Charged+in-flight work observed at the most recent check.
        pub fn last(&self) -> work::Units {
            self.charged.last.get()
        }

        /// Widest stretch observed between checks in measured limit units (zero without a limit).
        pub fn widest_measured(&self) -> work::Units {
            self.measured.widest.get()
        }

        /// Measured limit work observed at the most recent check.
        pub fn last_measured(&self) -> work::Units {
            self.measured.last.get()
        }

        /// Highest measured limit work observed at any check.
        pub fn highest_measured(&self) -> work::Units {
            self.measured.highest.get()
        }
    }
}
mod pace {
    //! Space a loop's own checks by the limit's units it did, because work the schedule prices low or at nothing would otherwise run any length between two checks under a limit.

    use crate::control::{self, clock, job, stop, tally, work};

    #[derive(Debug)]
    pub(super) struct Spec {
        job: Option<job::Job>,
        scope: job::Scope,
        point: control::Point,
        every: work::Units,
    }

    #[derive(Debug)]
    pub(super) struct State {
        mark: work::Units,
        metered: clock::TickClock,
        priced: work::Units,
        pending: clock::TickClock,
        elements: u64,
    }

    impl job::Pace {
        /// Element batch size for [`job::Pace::step`] before flushing into the job meter.
        pub const BATCH: u64 = 1_024;

        /// Creates a no-op pace that meters and checks nothing.
        pub fn idle() -> job::Pace {
            job::Pace::new(
                None,
                control::Point::Setup,
                work::Grain::new(work::Units::new(0), work::Units::new(0)),
            )
        }

        /// Creates a pace checking `job` at `point` every `grain.measured()` limit units.
        pub fn new(job: Option<&job::Job>, point: control::Point, grain: work::Grain) -> job::Pace {
            let job = job.filter(|job| job.limit() != work::Limit::Off);
            let scope = job.map_or(job::Scope::Sub, job::Job::scope);
            let mark = job
                .and_then(job::Job::measured_done)
                .map_or(work::Units::new(0), |done| {
                    done.min(job.map_or(done, |job| job.gap().last_measured()))
                });
            let rates = job.map_or_else(clock::Rates::default, |job| job.tick_clock().rates());

            job::Pace {
                spec: Spec {
                    job: job.cloned(),
                    scope,
                    point,
                    every: grain.measured(),
                },
                state: State {
                    mark,
                    metered: clock::TickClock::new(rates),
                    priced: work::Units::new(0),
                    pending: clock::TickClock::new(rates),
                    elements: 0,
                },
            }
        }

        /// Meters raw work `tally` immediately into the job's measured reading, rounding up once
        /// across cumulative counts on this pace.
        pub fn meter(&mut self, tally: tally::Tally) {
            let Some(job) = &self.spec.job else {
                return;
            };

            self.state.metered.merge(&self.state.pending);
            self.state.metered.add_tally(&tally);
            self.state.pending = clock::TickClock::new(self.state.metered.rates());
            self.state.elements = 0;
            let priced = self.state.metered.raw_units();
            job.meter(priced.less(self.state.priced));
            self.state.priced = priced;
        }

        /// Accumulates a small step of `elements` elements with counts `tally`, flushing and checking
        /// once at least [`job::Pace::BATCH`] elements accumulate.
        pub fn step(&mut self, tally: tally::Tally, elements: u64) -> job::Verdict {
            let Some(job) = &self.spec.job else {
                return job::Verdict::Go;
            };
            if let Some(cause) = job.stopped() {
                return job::Verdict::Stop(cause);
            }
            self.state.pending.add_tally(&tally);
            self.state.elements = self.state.elements.saturating_add(elements);
            if self.state.elements < job::Pace::BATCH {
                return job::Verdict::Go;
            }

            self.meter(tally::Tally::default());
            self.did()
        }

        /// Meters cumulative whole-loop counts `whole` via [`job::Job::reach`]; pair with
        /// [`job::Pace::settle`].
        pub fn reach(&mut self, whole: tally::Tally) {
            let Some(job) = &self.spec.job else {
                return;
            };

            let priced = clock::TickClock::units_of_tally(self.state.metered.rates(), &whole);
            job.reach(priced.less(self.state.priced));
            self.state.priced = priced.max(self.state.priced);
        }

        /// Settles a reaching loop's final `tally` on the job, releasing only what this pace reached.
        pub fn settle(self, tally: tally::Tally) {
            if let Some(job) = &self.spec.job {
                job.settle(tally, self.state.priced);
            }
        }

        /// Checks the job if a grain has elapsed or the job is already stopped.
        pub fn did(&mut self) -> job::Verdict {
            if self.state.elements > 0 {
                self.meter(tally::Tally::default());
            }
            let Some(job) = &self.spec.job else {
                return job::Verdict::Go;
            };
            if let Some(cause) = job.stopped() {
                return job::Verdict::Stop(cause);
            }
            if self.spec.scope == job::Scope::Sub {
                return job::Verdict::Go;
            }
            let done = job.measured_done().unwrap_or(work::Units::new(0));
            self.state.mark = self.state.mark.min(done);
            if done.less(self.state.mark) < self.spec.every {
                return job::Verdict::Go;
            }

            let verdict = job.at(self.spec.point);
            self.state.mark = done;
            verdict
        }

        /// Estimates how many elements (at least 1) fit in one measured grain given `elements`
        /// costing `tally`, or `u64::MAX` when unchecked.
        pub fn per_grain(&self, tally: tally::Tally, elements: u64) -> u64 {
            if self.spec.job.is_none() || self.spec.scope == job::Scope::Sub {
                return u64::MAX;
            }

            job::Pace::held(self.state.metered.rates(), self.spec.every, tally, elements)
        }

        /// Estimates how many elements (at least 1) fit in remaining limit units, or `u64::MAX` when
        /// unlimited.
        pub fn per_left(&self, tally: tally::Tally, elements: u64) -> u64 {
            let Some(left) = self.spec.job.as_ref().and_then(job::Job::left_measured) else {
                return u64::MAX;
            };

            job::Pace::held(self.state.metered.rates(), left, tally, elements)
        }

        /// Returns whether this pace is attached to a job with an active work limit.
        pub fn active(&self) -> bool {
            self.spec.job.is_some()
        }

        /// Returns the attached job's sticky stop cause, if any.
        pub fn stopped(&self) -> Option<stop::Cause> {
            self.spec.job.as_ref().and_then(job::Job::stopped)
        }

        /// Returns [`job::Job::ended`] for the attached job, if any.
        pub fn ended(&self) -> Option<stop::Cause> {
            self.spec.job.as_ref().and_then(job::Job::ended)
        }

        /// Returns the attached job if this pace runs at [`job::Scope::Main`], or `None` otherwise.
        pub fn job(&self) -> Option<&job::Job> {
            self.spec
                .job
                .as_ref()
                .filter(|_| self.spec.scope == job::Scope::Main)
        }

        fn held(
            rates: clock::Rates,
            units: work::Units,
            tally: tally::Tally,
            elements: u64,
        ) -> u64 {
            let priced = clock::TickClock::units_of_tally(rates, &tally).get();
            let held = u128::from(units.get()) * u128::from(elements);

            u64::try_from(held.checked_div(u128::from(priced)).unwrap_or(u128::MAX))
                .unwrap_or(u64::MAX)
                .max(1)
        }
    }

    #[cfg(test)]
    mod tests {
        use crate::control::{self, job, stop, tally, work};

        fn scans(units: u64) -> tally::Tally {
            tally::Tally::scan(units * 32)
        }

        fn grain() -> work::Grain {
            work::Grain::new(work::Units::new(8_192), work::Units::new(8_192))
        }

        #[test]
        fn the_grain_in_the_limit_s_units_rounds_up_at_the_ratio_of_the_two_calibrations() {
            assert_eq!(grain().measured(), work::Units::new(8_851));
            let slice = work::Grain::new(work::Units::new(16_384), work::Units::new(16_384));
            assert_eq!(slice.measured(), work::Units::new(17_701));
        }

        #[test]
        fn a_pace_checks_every_grain_of_metered_work_and_its_count_reads_it_once() {
            let job = job::Job::new(work::Limit::At(work::Units::new(20_000)), None);
            let mut pace = job::Pace::new(Some(&job), control::Point::RootRound, grain());
            assert!(pace.active());
            pace.meter(scans(8_850));
            assert_eq!(job.measured_done(), Some(work::Units::new(8_850)));
            assert_eq!(pace.did(), job::Verdict::Go);
            assert_eq!(job.gap().checks(), 0);
            pace.meter(scans(1));
            assert_eq!(pace.did(), job::Verdict::Go);
            assert_eq!(job.gap().checks(), 1);
            pace.meter(scans(11_149));
            assert_eq!(pace.did(), job::Verdict::Stop(stop::Cause::Limit));
            assert_eq!(job.stopped_at(), Some(control::Point::RootRound));
            job.count(scans(20_000));
            assert_eq!(job.measured(), work::Units::new(20_000));
            assert_eq!(job.measured_done(), Some(work::Units::new(20_000)));
        }

        #[test]
        fn a_fall_in_the_reading_lowers_the_mark() {
            let job = job::Job::new(work::Limit::At(work::Units::new(1_000_000)), None);
            job.accrue(work::Units::new(20_000));
            let mut pace = job::Pace::new(Some(&job), control::Point::Setup, grain());
            job.count(scans(5_000));
            job.charge(work::Units::new(20_000));
            assert_eq!(job.measured_done(), Some(work::Units::new(5_000)));
            assert_eq!(pace.did(), job::Verdict::Go);
            pace.meter(scans(8_851));
            assert_eq!(pace.did(), job::Verdict::Go);
            assert_eq!(job.gap().checks(), 1);
        }

        #[test]
        fn off_a_sub_view_and_no_job_never_check() {
            let off = job::Job::new(work::Limit::Off, None);
            for lent in [Some(&off), None] {
                let mut pace = job::Pace::new(lent, control::Point::RootRound, grain());
                assert!(!pace.active());
                pace.meter(scans(1_000_000));
                assert_eq!(pace.did(), job::Verdict::Go);
            }
            assert_eq!(off.gap().checks(), 0);
            assert_eq!(off.measured_done(), None);

            let job = job::Job::new(work::Limit::At(work::Units::new(1)), None);
            let sub = job.sub(None);
            let mut pace = job::Pace::new(Some(&sub), control::Point::RootRound, grain());
            assert!(pace.active());
            pace.meter(scans(1_000_000));
            assert_eq!(pace.did(), job::Verdict::Go);
            assert_eq!(pace.step(scans(1), job::Pace::BATCH), job::Verdict::Go);
            assert_eq!(job.gap().checks(), 0);
            assert_eq!(job.measured_done(), Some(work::Units::new(1_000_001)));
            assert_eq!(pace.per_grain(scans(1_000), 32_000), u64::MAX);
            job.stop(stop::Cause::Limit);
            assert_eq!(pace.did(), job::Verdict::Stop(stop::Cause::Limit));
            assert_eq!(job.gap().checks(), 0);
        }

        #[test]
        fn a_pace_reached_by_whole_counts_meters_their_growth_once() {
            let job = job::Job::new(work::Limit::At(work::Units::new(20_000)), None);
            let mut pace = job::Pace::new(Some(&job), control::Point::NodeAction, grain());
            pace.reach(tally::Tally::scan(1));
            assert_eq!(job.measured_done(), Some(work::Units::new(1)));
            pace.reach(tally::Tally::scan(64));
            assert_eq!(job.measured_done(), Some(work::Units::new(2)));
            pace.reach(scans(100).add(tally::Tally::charged(work::Units::new(9))));
            assert_eq!(job.measured_done(), Some(work::Units::new(100)));
            pace.settle(scans(100));
            assert_eq!(job.measured(), work::Units::new(100));
            assert_eq!(job.measured_done(), Some(work::Units::new(100)));
            let mut idle = job::Pace::idle();
            idle.reach(scans(100));
            assert_eq!(job.measured_done(), Some(work::Units::new(100)));
        }

        #[test]
        fn a_count_of_other_work_takes_back_no_reach_and_a_settling_count_only_its_own() {
            let job = job::Job::new(work::Limit::At(work::Units::new(1_000_000)), None);
            let mut engine = job::Pace::new(Some(&job), control::Point::NodeAction, grain());
            let mut copy = job::Pace::new(Some(&job), control::Point::Heuristic, grain());
            engine.reach(scans(10_805));
            copy.reach(scans(300));
            job.count(scans(500));
            assert_eq!(job.measured_done(), Some(work::Units::new(11_605)));
            copy.settle(scans(300));
            assert_eq!(job.measured_done(), Some(work::Units::new(11_605)));
            job.meter(work::Units::new(40));
            engine.settle(scans(10_805));
            assert_eq!(job.measured(), work::Units::new(11_605));
            assert_eq!(job.measured_done(), Some(work::Units::new(11_645)));
            job.count(scans(40));
            assert_eq!(job.measured_done(), Some(work::Units::new(11_645)));

            let sub = job.sub(None);
            let mut below = job::Pace::new(Some(&sub), control::Point::NodeAction, grain());
            below.reach(scans(1_000));
            sub.count(scans(25));
            assert_eq!(job.measured_done(), Some(work::Units::new(12_670)));
            below.settle(scans(1_000));
            assert_eq!(job.measured_done(), Some(work::Units::new(12_670)));
            job.count(scans(1_025));
            assert_eq!(job.measured(), work::Units::new(12_670));
            assert_eq!(job.measured_done(), Some(work::Units::new(12_670)));

            let off = job::Job::new(work::Limit::Off, None);
            let mut idle = job::Pace::new(Some(&off), control::Point::NodeAction, grain());
            idle.reach(scans(100));
            idle.settle(scans(100));
            assert_eq!(off.measured_done(), None);
            assert_eq!(off.measured(), work::Units::new(0));
        }

        #[test]
        fn the_units_left_hold_the_elements_their_limit_units_price_at_them() {
            let job = job::Job::new(work::Limit::At(work::Units::new(20_000)), None);
            job.count(scans(15_000));
            let pace = job::Pace::new(Some(&job), control::Point::Polish, grain());
            assert_eq!(pace.per_left(scans(1_000), 32_000), 5_000 * 32);
            let sub = job.sub(None);
            let below = job::Pace::new(Some(&sub), control::Point::Polish, grain());
            assert_eq!(below.per_left(scans(1_000), 32_000), 5_000 * 32);
            job.count(scans(5_000));
            assert_eq!(pace.per_left(scans(1_000), 32_000), 1);
            let off = job::Job::new(work::Limit::Off, None);
            let idle = job::Pace::new(Some(&off), control::Point::Polish, grain());
            assert_eq!(idle.per_left(scans(1_000), 32_000), u64::MAX);
            assert_eq!(job::Pace::idle().per_left(scans(1), 32), u64::MAX);
        }

        #[test]
        fn a_grain_holds_the_elements_its_limit_units_price_at_it() {
            let job = job::Job::new(work::Limit::At(work::Units::new(20_000)), None);
            let pace = job::Pace::new(Some(&job), control::Point::Polish, grain());
            assert_eq!(pace.per_grain(scans(1_000), 32_000), 8_851 * 32);
            assert_eq!(
                pace.per_grain(
                    scans(1_000).add(tally::Tally::charged(work::Units::new(9))),
                    32_000
                ),
                8_851 * 32
            );
            assert_eq!(pace.per_grain(tally::Tally::default(), 1), u64::MAX);
            let off = job::Job::new(work::Limit::Off, None);
            let idle = job::Pace::new(Some(&off), control::Point::Polish, grain());
            assert_eq!(idle.per_grain(scans(1_000), 32_000), u64::MAX);
            assert_eq!(job::Pace::idle().per_grain(scans(1), 32), u64::MAX);
        }
    }
}

use std::cell::Cell;
use std::rc::Rc;

use crate::control::{self, clock, memory, stop, tally, work};

/// Shared deterministic work clock, limit state, memory frame, and deadline stack for a solve.
///
/// Single-threaded (`Rc`-shared); cloning a `Job` shares the same underlying work clock, tick
/// clock, stop state, gap diagnostics, and deadline stack. Use [`Job::sub`] to derive a
/// sub-search view with an isolated memory frame whose charges settle into the parent.
#[derive(Clone, Debug)]
pub struct Job {
    common: Rc<Common>,
    frame: Rc<memory::Frame>,
    scope: Scope,
    flight: Rc<flight::Flight>,
}

impl Job {
    /// Creates a new root job with hard work `limit` and optional hard tree memory budget `hard`.
    pub fn new(limit: work::Limit, hard: Option<memory::Bytes>) -> Job {
        Job {
            common: Rc::new(Common {
                clock: Cell::new(work::Units::new(0)),
                counted: Cell::new(clock::TickClock::default()),
                limit,
                stopped: Cell::new(None),
                at: Cell::new(None),
                gap: Gap::new(),
                deadlines: deadline::Stack::default(),
            }),
            frame: Rc::new(memory::Frame::new(hard)),
            scope: Scope::Main,
            flight: Rc::new(flight::Flight::root()),
        }
    }

    /// Creates a sub-search view sharing the work clock, limit, and stop state, with its own
    /// memory frame bounded by `hard`.
    pub fn sub(&self, hard: Option<memory::Bytes>) -> Job {
        Job {
            common: Rc::clone(&self.common),
            frame: Rc::new(memory::Frame::new(hard)),
            scope: Scope::Sub,
            flight: Rc::new(flight::Flight::below(&self.flight)),
        }
    }

    /// Records a state's work charge.
    ///
    /// On a [`Scope::Main`] view this advances [`Job::clock`] and absorbs in-flight accruals; on a
    /// [`Scope::Sub`] view it leaves the clock untouched and holds unaccrued work in flight until
    /// the parent settles it.
    pub fn charge(&self, units: work::Units) {
        match self.scope {
            Scope::Main => {
                self.common.clock.set(self.common.clock.get().add(units));
                self.flight.settled(units);
            }
            Scope::Sub => self.flight.charged(units),
        }
    }

    /// Accrues `units` of in-flight work done ahead of its eventual [`Job::charge`].
    pub fn accrue(&self, units: work::Units) {
        self.flight.add(units);
    }

    /// Withdraws previously accrued in-flight `units` that will not be charged.
    pub fn withdraw(&self, units: work::Units) {
        self.flight.withdraw(units);
    }

    /// Returns this view's monotonic accrual mark for pairing with [`Job::accrue_since`].
    pub fn mark(&self) -> work::Units {
        self.flight.total()
    }

    /// Accrues or withdraws the difference between `units` and what was accrued since `mark`.
    pub fn accrue_since(&self, mark: work::Units, units: work::Units) {
        let counted = self.mark().less(mark);
        self.accrue(units.less(counted));
        self.withdraw(counted.less(units));
    }

    /// Convenience helper: accrues `units` since `since` and checks the job at `point`, returning
    /// the stop cause if stopped.
    pub fn after(
        job: Option<&Job>,
        since: Option<work::Units>,
        units: work::Units,
        point: control::Point,
    ) -> Option<stop::Cause> {
        let (job, since) = job.zip(since)?;
        job.accrue_since(since, units);

        match job.at(point) {
            Verdict::Go => None,
            Verdict::Stop(cause) => Some(cause),
        }
    }

    /// Counts raw work `tally` into the job's [`clock::TickClock`] when a work limit is active.
    pub fn count(&self, tally: tally::Tally) {
        if self.common.limit == work::Limit::Off {
            return;
        }

        match self.scope {
            Scope::Main => self.flight.counted(self.counts(tally)),
            Scope::Sub => self.flight.count(tally),
        }
    }

    /// Counts a reaching loop's `tally`, releasing only `reached` limit units that loop reached.
    pub fn settle(&self, tally: tally::Tally, reached: work::Units) {
        if self.common.limit == work::Limit::Off {
            return;
        }

        match self.scope {
            Scope::Main => self.flight.settled_reach(self.counts(tally), reached),
            Scope::Sub => self.flight.settle(tally, reached),
        }
    }

    /// Meters `units` of limit work done ahead of a full [`Job::count`].
    pub fn meter(&self, units: work::Units) {
        if self.common.limit != work::Limit::Off {
            self.flight.meter(units);
        }
    }

    /// Meters `units` of a reaching loop's own limit work ahead of [`Job::settle`].
    pub fn reach(&self, units: work::Units) {
        if self.common.limit != work::Limit::Off {
            self.flight.reach(units);
        }
    }

    /// Meters the portion of `tally` not already reflected in [`Job::measured_done`] since `since`.
    pub fn meter_since(&self, since: Option<work::Units>, tally: tally::Tally) {
        let (Some(since), Some(done)) = (since, self.measured_done()) else {
            return;
        };

        self.meter(
            clock::TickClock::units_of_tally(self.common.counted.get().rates(), &tally)
                .less(done.less(since)),
        );
    }

    /// Returns total work counted into the job's [`clock::TickClock`] in raw units (zero under
    /// [`work::Limit::Off`]).
    pub fn measured(&self) -> work::Units {
        self.common.counted.get().raw_units()
    }

    /// Returns a snapshot of the job's dense 13-family [`clock::TickClock`].
    pub fn tick_clock(&self) -> clock::TickClock {
        self.common.counted.get()
    }

    /// Returns coarse power-of-two ticks across [`Job::measured_done`] (zero under
    /// [`work::Limit::Off`]).
    pub fn ticks(&self) -> u64 {
        self.measured_done().map_or(0, clock::TickClock::ticks_of)
    }

    /// Returns total measured work including metered and reached counts in flight, or `None` under
    /// [`work::Limit::Off`].
    pub fn measured_done(&self) -> Option<work::Units> {
        match self.common.limit {
            work::Limit::Off => None,
            work::Limit::At(_) => Some(
                self.measured()
                    .add(self.flight.ahead())
                    .add(self.flight.reached()),
            ),
        }
    }

    /// Adds work charged outside any solver state directly to [`Job::clock`].
    pub fn outside(&self, units: work::Units) {
        self.common.clock.set(self.common.clock.get().add(units));
    }

    /// Returns total units charged to the job's clock.
    pub fn clock(&self) -> work::Units {
        self.common.clock.get()
    }

    /// Returns total work accrued and not yet charged across the whole job.
    pub fn in_flight(&self) -> work::Units {
        self.flight.job()
    }

    /// Returns work accrued through this view and not yet settled by it.
    pub fn pending(&self) -> work::Units {
        self.flight.units()
    }

    /// Returns `clock() + in_flight()` for the whole job.
    pub fn done(&self) -> work::Units {
        self.clock().add(self.in_flight())
    }

    /// Returns the diagnostic check-gap tracker for this job.
    pub fn gap(&self) -> &Gap {
        &self.common.gap
    }

    /// Returns the hard work limit configured on this job.
    pub fn limit(&self) -> work::Limit {
        self.common.limit
    }

    /// Returns remaining room before the limit converted into charge units at the job's observed
    /// charge-to-measured ratio, or `None` under [`work::Limit::Off`].
    pub fn left(&self) -> Option<work::Units> {
        let left = self.left_measured()?;
        let measured = self.measured();

        Some(match measured.get() {
            0 => left,
            counted => self.done().portion(left.get(), counted),
        })
    }

    /// Returns remaining limit units before the job limit or innermost deadline frame, or `None`
    /// under [`work::Limit::Off`].
    pub fn left_measured(&self) -> Option<work::Units> {
        let done = self.measured_done()?;
        let left = self.common.limit.left(done)?;

        Some(match self.common.deadlines.innermost() {
            Some(deadline) => left.min(deadline.at().less(done)),
            None => left,
        })
    }

    /// Pushes a hard sub-phase deadline frame of `own` limit units from now, popped when the
    /// returned [`Held`] guard drops.
    pub fn push_deadline(&self, own: work::Units) -> Held {
        let (Some(done), work::Limit::At(limit)) = (self.measured_done(), self.common.limit) else {
            return Held::none();
        };
        let depth = self.common.deadlines.push(done, own, limit);

        Held::new(self.clone(), depth, own, done)
    }

    /// Pushes a hard sub-phase frame of half of [`Job::left_measured`].
    pub fn push_half(&self) -> Held {
        match self.left_measured() {
            Some(left) => self.push_deadline(work::Units::new(left.get() / 2)),
            None => Held::none(),
        }
    }

    /// Returns the sticky stop cause or [`stop::Cause::Frame`] if the innermost own frame has
    /// expired, without recording a check.
    pub fn ended(&self) -> Option<stop::Cause> {
        self.stopped().or_else(|| {
            let done = self.measured_done()?;
            self.common
                .deadlines
                .own_end()
                .filter(|end| done >= *end)
                .map(|_| stop::Cause::Frame)
        })
    }

    /// Returns the sticky stop cause recorded on this job, if any.
    pub fn stopped(&self) -> Option<stop::Cause> {
        self.common.stopped.get()
    }

    /// Checks the job's stop state, work limit, and innermost frame at `point`.
    pub fn at(&self, point: control::Point) -> Verdict {
        self.check(point, self.measured_done())
    }

    /// Like [`Job::at`], judging `ahead` unmetered limit units alongside [`Job::measured_done`]
    /// without mutating the meter.
    pub fn at_ahead(&self, point: control::Point, ahead: work::Units) -> Verdict {
        self.check(point, self.measured_done().map(|done| done.add(ahead)))
    }

    /// Records `cause` as the job's sticky stop unless already stopped.
    ///
    /// Ignores [`stop::Cause::Frame`] and sub-search [`stop::Cause::Memory`].
    pub fn stop(&self, cause: stop::Cause) {
        if (self.scope == Scope::Sub && cause == stop::Cause::Memory) || cause == stop::Cause::Frame
        {
            return;
        }
        if self.stopped().is_none() {
            self.common.stopped.set(Some(cause));
        }
    }

    /// Returns the first control point at which the work limit was found reached.
    pub fn stopped_at(&self) -> Option<control::Point> {
        self.common.at.get()
    }

    /// Returns whether this view is [`Scope::Main`] or [`Scope::Sub`].
    pub fn scope(&self) -> Scope {
        self.scope
    }

    /// Returns this view's tree memory frame.
    pub fn frame(&self) -> &memory::Frame {
        &self.frame
    }

    /// Allocates a tree memory [`memory::Share`] backed by this view's frame.
    pub fn share(&self) -> memory::Share {
        memory::Share::new(Rc::clone(&self.frame))
    }

    pub(crate) fn pop_deadline(&self, depth: usize, own: work::Units, pushed: work::Units) {
        self.common.deadlines.truncate(depth);
        tracing::debug!(
            own = own.get(),
            pushed = pushed.get(),
            popped = self.measured_done().map_or(0, work::Units::get),
            "frame"
        );
    }

    fn counts(&self, tally: tally::Tally) -> work::Units {
        let mut counted = self.common.counted.get();
        counted.add_tally(&tally);
        self.common.counted.set(counted);

        clock::TickClock::units_of_tally(counted.rates(), &tally)
    }

    fn check(&self, point: control::Point, measured: Option<work::Units>) -> Verdict {
        self.common.gap.checked(point, self.done(), measured);
        if let Some(cause) = self.stopped() {
            return Verdict::Stop(cause);
        }
        if measured.is_some_and(|measured| self.common.limit.reached(measured)) {
            self.common.stopped.set(Some(stop::Cause::Limit));
            self.common.at.set(Some(point));
            return Verdict::Stop(stop::Cause::Limit);
        }
        if let Some(measured) = measured
            && self
                .common
                .deadlines
                .own_end()
                .is_some_and(|end| measured >= end)
        {
            return Verdict::Stop(stop::Cause::Frame);
        }

        Verdict::Go
    }
}

/// RAII guard for a hard sub-phase deadline pushed via [`Job::push_deadline`].
///
/// Dropping `Held` pops this frame and any nested frames pushed inside it.
#[derive(Debug)]
pub struct Held {
    job: Option<Job>,
    depth: usize,
    own: work::Units,
    pushed: work::Units,
}

impl Held {
    /// Creates a no-op guard holding no frame.
    pub fn none() -> Held {
        Held {
            job: None,
            depth: 0,
            own: work::Units::new(0),
            pushed: work::Units::new(0),
        }
    }

    pub(crate) fn new(job: Job, depth: usize, own: work::Units, pushed: work::Units) -> Held {
        Held {
            job: Some(job),
            depth,
            own,
            pushed,
        }
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        if let Some(job) = self.job.take() {
            job.pop_deadline(self.depth, self.own, self.pushed);
        }
    }
}

/// Ownership scope of a [`Job`] view.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Scope {
    /// Top-level solve view; charges advance the clock and memory stops end the job.
    Main,
    /// Sub-search view; charges settle into the parent and memory stops are local.
    Sub,
}

/// Result of a job limit check.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Verdict {
    /// Execution may continue.
    Go,
    /// Execution must stop for the given cause.
    Stop(stop::Cause),
}

/// End of a pushed sub-phase deadline frame on the measured work clock.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Deadline {
    at: work::Units,
    origin: Origin,
}

/// Whether a [`Deadline`] is tighter than its enclosing holder or inherited from it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Origin {
    /// Strictly narrower than the enclosing frame or job limit.
    Own,
    /// Clamped to the enclosing frame or job limit.
    Inherited,
}

/// Diagnostic tracker of consecutive limit-check gaps (measurement only; never affects decisions).
#[derive(Debug)]
pub struct Gap {
    charged: gap::ChargedGap,
    measured: gap::MeasuredGap,
}

/// Per-loop check pacer that spaces limit checks by [`work::Grain::measured`] in [`clock::TickClock`]
/// raw units.
#[derive(Debug)]
pub struct Pace {
    spec: pace::Spec,
    state: pace::State,
}

#[derive(Debug)]
struct Common {
    clock: Cell<work::Units>,
    counted: Cell<clock::TickClock>,
    limit: work::Limit,
    stopped: Cell<Option<stop::Cause>>,
    at: Cell<Option<control::Point>>,
    gap: Gap,
    deadlines: deadline::Stack,
}

#[cfg(test)]
mod tests {
    use crate::control::{self, job, memory, stop, tally, work};

    fn scans(units: u64) -> tally::Tally {
        tally::Tally::scan(units * 32)
    }

    #[test]
    fn the_limit_stops_the_job_at_the_first_check_its_units_reach_it_and_off_never_does() {
        let job = job::Job::new(work::Limit::At(work::Units::new(100)), None);
        job.charge(work::Units::new(1_000));
        job.count(scans(99));
        assert_eq!(job.measured(), work::Units::new(99));
        assert_eq!(job.at(control::Point::Setup), job::Verdict::Go);
        assert_eq!(job.left_measured(), Some(work::Units::new(1)));
        job.count(scans(1));
        assert_eq!(
            job.at(control::Point::Level),
            job::Verdict::Stop(stop::Cause::Limit)
        );
        assert_eq!(job.stopped_at(), Some(control::Point::Level));
        assert_eq!(job.stopped(), Some(stop::Cause::Limit));

        let off = job::Job::new(work::Limit::Off, None);
        off.charge(work::Units::new(u64::MAX));
        off.count(scans(1_000));
        assert_eq!(off.at(control::Point::Close), job::Verdict::Go);
        assert_eq!(off.left(), None);
        assert_eq!(off.measured(), work::Units::new(0));
        assert_eq!(off.measured_done(), None);
        assert_eq!(off.stopped(), None);
    }

    #[test]
    fn the_room_left_converts_the_limit_s_units_at_the_job_s_own_rate() {
        let job = job::Job::new(work::Limit::At(work::Units::new(1_000)), None);
        job.accrue(work::Units::new(10));
        assert_eq!(job.left(), Some(work::Units::new(1_000)));
        job.charge(work::Units::new(200));
        job.count(scans(100));
        assert_eq!(job.left_measured(), Some(work::Units::new(900)));
        assert_eq!(job.left(), Some(work::Units::new(1_800)));
    }

    #[test]
    fn a_sub_job_shares_the_clock_and_stop_but_charges_nothing_and_its_memory_stop_is_its_own() {
        let job = job::Job::new(work::Limit::At(work::Units::new(10)), None);
        let sub = job.sub(Some(memory::Bytes::new(0)));
        assert_eq!(sub.scope(), job::Scope::Sub);
        sub.charge(work::Units::new(50));
        sub.count(scans(50));
        assert_eq!(job.clock(), work::Units::new(0));
        assert_eq!(job.measured(), work::Units::new(0));
        sub.stop(stop::Cause::Memory);
        assert_eq!(job.stopped(), None);
        job.charge(work::Units::new(50));
        assert_eq!(job.in_flight(), work::Units::new(0));
        job.count(scans(10));
        assert_eq!(
            sub.at(control::Point::NodeAction),
            job::Verdict::Stop(stop::Cause::Limit)
        );
        job.stop(stop::Cause::Memory);
        assert_eq!(job.stopped(), Some(stop::Cause::Limit));
    }

    #[test]
    fn a_frame_sums_its_trees_shares_keeps_its_peak_and_gives_a_dropped_share_back() {
        let job = job::Job::new(work::Limit::Off, Some(memory::Bytes::new(100)));
        let mut first = job.share();
        let mut second = job.share();
        let shape = |records| memory::Shape {
            records,
            ..memory::Shape::default()
        };
        first.set(memory::Bytes::new(60), shape(6));
        second.set(memory::Bytes::new(40), shape(4));
        assert_eq!(job.frame().live(), memory::Bytes::new(100));
        assert!(!job.frame().over());
        second.set(memory::Bytes::new(41), shape(5));
        assert!(job.frame().over());
        drop(second);
        assert_eq!(job.frame().live(), memory::Bytes::new(60));
        assert_eq!(job.frame().peak(), memory::Bytes::new(101));
        assert_eq!(job.frame().peak_shape().records, 11);
        first.set(memory::Bytes::new(0), shape(0));
        assert_eq!(job.frame().live(), memory::Bytes::new(0));
        assert_eq!(job.frame().peak_shape().records, 11);
    }

    #[test]
    fn work_accrued_is_in_flight_at_once_and_a_charge_absorbs_it() {
        let job = job::Job::new(work::Limit::At(work::Units::new(100)), None);
        job.accrue(work::Units::new(60));
        assert_eq!(job.clock(), work::Units::new(0));
        assert_eq!(job.done(), work::Units::new(60));
        assert_eq!(job.left(), Some(work::Units::new(100)));
        assert_eq!(job.at(control::Point::NodeAction), job::Verdict::Go);
        assert_eq!(job.gap().last(), work::Units::new(60));
        job.count(scans(50));
        assert_eq!(job.measured_done(), Some(work::Units::new(50)));
        job.charge(work::Units::new(50));
        assert_eq!(job.clock(), work::Units::new(50));
        assert_eq!(job.in_flight(), work::Units::new(10));
        assert_eq!(job.measured_done(), Some(work::Units::new(50)));
        job.count(scans(30));
        job.charge(work::Units::new(30));
        assert_eq!(job.in_flight(), work::Units::new(0));
        assert_eq!(job.measured_done(), Some(work::Units::new(80)));
        assert_eq!(job.done(), work::Units::new(80));
        assert_eq!(job.left(), Some(work::Units::new(20)));
        job.accrue(work::Units::new(20));
        assert_eq!(job.at(control::Point::RootChunk), job::Verdict::Go);
        job.meter(work::Units::new(20));
        assert_eq!(
            job.at(control::Point::RootChunk),
            job::Verdict::Stop(stop::Cause::Limit)
        );
        assert_eq!(job.clock(), work::Units::new(80));
    }

    #[test]
    fn a_sub_view_keeps_what_it_never_accrued_in_flight_until_its_parent_charges_it() {
        let job = job::Job::new(work::Limit::Off, None);
        let sub = job.sub(None);
        let inner = sub.sub(None);
        inner.accrue(work::Units::new(5));
        inner.charge(work::Units::new(8));
        assert_eq!(inner.pending(), work::Units::new(0));
        assert_eq!(sub.pending(), work::Units::new(8));
        sub.accrue(work::Units::new(2));
        sub.charge(work::Units::new(12));
        assert_eq!(job.clock(), work::Units::new(0));
        assert_eq!(job.in_flight(), work::Units::new(12));
        job.charge(work::Units::new(12));
        assert_eq!(job.in_flight(), work::Units::new(0));
        assert_eq!(job.clock(), work::Units::new(12));
        sub.outside(work::Units::new(3));
        assert_eq!(job.clock(), work::Units::new(15));
        assert_eq!(job.in_flight(), work::Units::new(0));
    }

    #[test]
    fn the_gap_keeps_the_widest_stretch_between_checks_and_their_points() {
        let job = job::Job::new(work::Limit::Off, None);
        job.charge(work::Units::new(7));
        let _ = job.at(control::Point::Setup);
        job.accrue(work::Units::new(30));
        let _ = job.at(control::Point::NodeAction);
        job.charge(work::Units::new(40));
        let _ = job.at(control::Point::Level);
        assert_eq!(job.gap().checks(), 3);
        assert_eq!(job.gap().widest(), work::Units::new(30));
        assert_eq!(job.gap().opened(), Some(control::Point::Setup));
        assert_eq!(job.gap().closed(), Some(control::Point::NodeAction));
        assert_eq!(job.gap().last(), work::Units::new(47));
        assert_eq!(job.gap().widest_measured(), work::Units::new(0));

        let limited = job::Job::new(work::Limit::At(work::Units::new(1_000)), None);
        limited.count(scans(7));
        let _ = limited.at(control::Point::Setup);
        limited.accrue(work::Units::new(30));
        limited.meter(work::Units::new(23));
        let _ = limited.at(control::Point::NodeAction);
        limited.charge(work::Units::new(30));
        limited.count(scans(12));
        let _ = limited.at(control::Point::Level);
        assert_eq!(limited.gap().widest_measured(), work::Units::new(23));
        assert_eq!(limited.gap().last_measured(), work::Units::new(30));
        assert_eq!(limited.gap().highest_measured(), work::Units::new(30));
    }

    #[test]
    fn work_metered_ahead_of_its_count_is_read_once_and_work_in_flight_prices_nothing() {
        let job = job::Job::new(work::Limit::At(work::Units::new(1_000)), None);
        job.meter(work::Units::new(30));
        assert_eq!(job.measured_done(), Some(work::Units::new(30)));
        job.count(scans(30));
        assert_eq!(job.measured_done(), Some(work::Units::new(30)));
        assert_eq!(job.at(control::Point::Setup), job::Verdict::Go);
        assert_eq!(job.gap().last_measured(), work::Units::new(30));
        job.count(scans(5));
        job.accrue(work::Units::new(5));
        assert_eq!(job.measured_done(), Some(work::Units::new(35)));
        job.charge(work::Units::new(35));
        assert_eq!(job.measured_done(), Some(work::Units::new(35)));
        job.accrue(work::Units::new(200));
        assert_eq!(job.measured_done(), Some(work::Units::new(35)));
        assert_eq!(job.left_measured(), Some(work::Units::new(965)));
        job.count(scans(25));
        assert_eq!(job.measured_done(), Some(work::Units::new(60)));
    }

    #[test]
    fn a_sub_search_s_counts_are_in_flight_until_its_parent_counts_them_once_however_deep() {
        let job = job::Job::new(work::Limit::At(work::Units::new(1_000)), None);
        job.count(scans(60));
        let sub = job.sub(None);
        sub.meter(work::Units::new(20));
        assert_eq!(job.measured_done(), Some(work::Units::new(80)));
        sub.count(scans(50));
        assert_eq!(job.measured(), work::Units::new(60));
        assert_eq!(job.measured_done(), Some(work::Units::new(110)));
        let inner = sub.sub(None);
        inner.count(scans(10));
        assert_eq!(job.measured_done(), Some(work::Units::new(120)));
        sub.count(scans(10));
        assert_eq!(job.measured_done(), Some(work::Units::new(120)));
        assert_eq!(sub.at(control::Point::NodeAction), job::Verdict::Go);
        job.count(scans(60));
        assert_eq!(job.measured(), work::Units::new(120));
        assert_eq!(job.measured_done(), Some(work::Units::new(120)));

        let small = job.sub(None);
        for _ in 0..64 {
            small.count(tally::Tally::scan(1));
        }
        assert_eq!(job.measured_done(), Some(work::Units::new(122)));
        job.count(tally::Tally::scan(64));
        assert_eq!(job.measured_done(), Some(work::Units::new(122)));

        let off = job::Job::new(work::Limit::Off, None);
        let quiet = off.sub(None);
        quiet.meter(work::Units::new(5));
        quiet.count(scans(5));
        assert_eq!(off.measured_done(), None);
        assert_eq!(off.measured(), work::Units::new(0));
    }

    #[test]
    fn the_limit_reads_counts_alone_and_work_in_flight_prices_nothing_in_its_units() {
        let job = job::Job::new(work::Limit::At(work::Units::new(100)), None);
        job.count(scans(10));
        job.charge(work::Units::new(40));
        job.accrue(work::Units::new(200));
        assert_eq!(job.measured_done(), Some(work::Units::new(10)));
        assert_eq!(job.at(control::Point::NodeAction), job::Verdict::Go);
        job.count(scans(70));
        assert_eq!(job.measured_done(), Some(work::Units::new(80)));
        job.accrue(work::Units::new(200));
        assert_eq!(job.at(control::Point::NodeAction), job::Verdict::Go);
        job.meter(work::Units::new(20));
        assert_eq!(job.measured_done(), Some(work::Units::new(100)));
        assert_eq!(
            job.at(control::Point::NodeAction),
            job::Verdict::Stop(stop::Cause::Limit)
        );
    }

    #[test]
    fn a_step_metered_since_a_reading_leaves_out_what_its_parts_read_already() {
        let job = job::Job::new(work::Limit::At(work::Units::new(1_000)), None);
        let since = job.measured_done();
        job.meter(work::Units::new(10));
        job.meter_since(since, scans(40));
        assert_eq!(job.measured_done(), Some(work::Units::new(40)));
        job.count(scans(40));
        assert_eq!(job.measured_done(), Some(work::Units::new(40)));
        let since = job.measured_done();
        job.meter(work::Units::new(50));
        job.meter_since(since, scans(30));
        assert_eq!(job.measured_done(), Some(work::Units::new(90)));
        job.meter_since(None, scans(30));
        assert_eq!(job.measured_done(), Some(work::Units::new(90)));

        let off = job::Job::new(work::Limit::Off, None);
        off.meter_since(off.measured_done(), scans(30));
        assert_eq!(off.measured_done(), None);
    }

    #[test]
    fn work_done_since_a_mark_accrues_only_what_its_parts_did_not() {
        let job = job::Job::new(work::Limit::Off, None);
        let mark = job.mark();
        job.accrue(work::Units::new(30));
        job.accrue_since(mark, work::Units::new(100));
        assert_eq!(job.in_flight(), work::Units::new(100));
        let mark = job.mark();
        job.accrue(work::Units::new(20));
        job.accrue_since(mark, work::Units::new(50));
        assert_eq!(job.in_flight(), work::Units::new(150));
    }

    #[test]
    fn what_parts_counted_past_the_step_s_work_leaves_the_flight() {
        let job = job::Job::new(work::Limit::Off, None);
        let mark = job.mark();
        job.accrue(work::Units::new(70));
        job.accrue_since(mark, work::Units::new(60));
        assert_eq!(job.in_flight(), work::Units::new(60));
        job.charge(work::Units::new(60));
        assert_eq!(job.in_flight(), work::Units::new(0));
        assert_eq!(job.clock(), work::Units::new(60));
    }

    #[test]
    fn a_check_ahead_judges_unmetered_work_beside_the_reading_and_meters_nothing() {
        let job = job::Job::new(work::Limit::At(work::Units::new(100)), None);
        job.count(scans(60));
        assert_eq!(
            job.at_ahead(control::Point::NodeAction, work::Units::new(39)),
            job::Verdict::Go
        );
        assert_eq!(job.measured_done(), Some(work::Units::new(60)));
        assert_eq!(
            job.at_ahead(control::Point::NodeAction, work::Units::new(40)),
            job::Verdict::Stop(stop::Cause::Limit)
        );
        assert_eq!(job.measured_done(), Some(work::Units::new(60)));
        assert_eq!(job.stopped_at(), Some(control::Point::NodeAction));

        let off = job::Job::new(work::Limit::Off, None);
        assert_eq!(
            off.at_ahead(control::Point::NodeAction, work::Units::new(u64::MAX)),
            job::Verdict::Go
        );
        assert_eq!(off.stopped(), None);
    }

    #[test]
    fn a_frame_ends_its_sub_phase_alone_and_the_job_reads_as_before_once_it_pops() {
        let job = job::Job::new(work::Limit::At(work::Units::new(1_000)), None);
        job.count(scans(100));
        let held = job.push_half();
        assert_eq!(job.left_measured(), Some(work::Units::new(450)));
        job.count(scans(449));
        assert_eq!(job.at(control::Point::Heuristic), job::Verdict::Go);
        job.count(scans(1));
        assert_eq!(
            job.at(control::Point::Heuristic),
            job::Verdict::Stop(stop::Cause::Frame)
        );
        assert_eq!(job.ended(), Some(stop::Cause::Frame));
        assert_eq!(job.stopped(), None);
        assert_eq!(job.stopped_at(), None);
        job.stop(stop::Cause::Frame);
        assert_eq!(job.stopped(), None);
        drop(held);

        assert_eq!(job.at(control::Point::Heuristic), job::Verdict::Go);
        assert_eq!(job.ended(), None);
        assert_eq!(job.left_measured(), Some(work::Units::new(450)));
    }

    #[test]
    fn a_frame_wider_than_its_room_ends_where_what_holds_it_does() {
        let job = job::Job::new(work::Limit::At(work::Units::new(1_000)), None);
        let outer = job.push_deadline(work::Units::new(200));
        let inner = job.push_deadline(work::Units::new(5_000));
        assert_eq!(job.left_measured(), Some(work::Units::new(200)));
        job.count(scans(200));
        assert_eq!(
            job.at(control::Point::Heuristic),
            job::Verdict::Stop(stop::Cause::Frame)
        );
        drop(inner);
        drop(outer);

        let wide = job.push_deadline(work::Units::new(5_000));
        job.count(scans(800));
        assert_eq!(
            job.at(control::Point::Heuristic),
            job::Verdict::Stop(stop::Cause::Limit)
        );
        drop(wide);
        assert_eq!(
            job.at(control::Point::Setup),
            job::Verdict::Stop(stop::Cause::Limit)
        );
    }

    #[test]
    fn under_off_a_push_holds_nothing_and_every_check_goes_on() {
        let job = job::Job::new(work::Limit::Off, None);
        let held = job.push_half();
        let own = job.push_deadline(work::Units::new(0));
        job.count(scans(1_000));
        assert_eq!(job.at(control::Point::Heuristic), job::Verdict::Go);
        assert_eq!(job.left_measured(), None);
        assert_eq!(job.ended(), None);
        drop(own);
        drop(held);

        assert_eq!(job.at(control::Point::Heuristic), job::Verdict::Go);
    }

    #[test]
    fn a_frame_dropped_out_of_order_pops_what_it_holds_and_nothing_that_holds_it() {
        let job = job::Job::new(work::Limit::At(work::Units::new(1_000)), None);
        let outer = job.push_deadline(work::Units::new(600));
        let middle = job.push_deadline(work::Units::new(300));
        let inner = job.push_deadline(work::Units::new(100));
        assert_eq!(job.left_measured(), Some(work::Units::new(100)));
        drop(middle);
        assert_eq!(job.left_measured(), Some(work::Units::new(600)));
        drop(inner);
        assert_eq!(job.left_measured(), Some(work::Units::new(600)));
        drop(outer);

        assert_eq!(job.left_measured(), Some(work::Units::new(1_000)));
    }
}
