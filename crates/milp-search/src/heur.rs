//! Deterministic primal heuristics, exact completion, candidate evaluation, and post-schedule
//! large neighborhood search.
//!
//! Every heuristic in this module is strictly prefix-deterministic: floating-point values only
//! order or suggest choices while exact integer arithmetic (`i64`/`i128`) decides feasibility,
//! propagation, completion, and solution acceptance.

pub mod allowance {
    //! Work-proportional heuristic effort allowance derived from main search work and past success.
    //!
    //! # References
    //!
    //! - T. Berthold (2006). Primal Heuristics for Mixed Integer Programs. Diploma thesis, Technische Universität Berlin (carried out at Zuse Institute Berlin).
    //! - G. Hendel (2022). Adaptive large neighborhood search for mixed integer programming. Mathematical Programming Computation 14(2):185-221.

    use milp_core::control::work;
    use milp_core::model::ratio;

    use crate::heur::ledger;

    /// Work-proportional effort policy bounding how many work units a heuristic may spend at a level.
    ///
    /// Reads only main search work spent and the heuristic's [`ledger::Ledger`] (never remaining solve
    /// budget), preserving strict prefix determinism. With `rate = (found + 1) / (calls + 1)` and
    /// `factor = 1 + min(boost_cap, boost * rate)`, the allowance is
    /// `offset + share * factor * main - spent`.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub struct Allowance {
        /// Base fraction of main search work allocated to the heuristic.
        pub share: ratio::Ratio,
        /// Constant additive work offset available before main work accumulates.
        pub offset: work::Units,
        /// Multiplier applied to the empirical success rate `(found + 1) / (calls + 1)`.
        pub boost: ratio::Ratio,
        /// Maximum additional multiplier contributed by the success-rate boost.
        pub boost_cap: ratio::Ratio,
        /// Minimum multiple of mean prior call cost required before launching a subsequent call.
        pub mult: u32,
        /// Minimum allowance required before launching the heuristic's first call.
        pub least: work::Units,
        /// Maximum work cap permitted for any single call.
        pub most: work::Units,
    }

    impl Allowance {
        /// Returns the deterministic work cap for the heuristic's next call given its `ledger` and
        /// `main` work spent, or `None` when the allowance does not justify running yet.
        pub fn cap(&self, ledger: &ledger::Ledger, main: work::Units) -> Option<work::Units> {
            if !ledger.cooled_down() {
                return None;
            }
            let allow = self.allow(ledger, main);
            let spent = u128::from(ledger.spent().get());
            let covers = match spent {
                0 => allow >= u128::from(self.least.get()),
                _ => {
                    allow.saturating_mul(u128::from(ledger.calls()))
                        >= spent.saturating_mul(u128::from(self.mult))
                }
            };
            if allow == 0 || !covers {
                return None;
            }

            let allow = work::Units::new(u64::try_from(allow).unwrap_or(u64::MAX));
            Some(allow.min(self.most))
        }

        // The allowance in units, zero where what was spent already passes it.
        fn allow(&self, ledger: &ledger::Ledger, main: work::Units) -> u128 {
            let (part, whole) = self.boosted(ledger);
            let shared = u128::from(
                main.portion(
                    u64::from(self.share.numerator()),
                    u64::from(self.share.denominator().get()),
                )
                .get(),
            );
            let grown = shared.saturating_add(
                shared
                    .checked_mul(part)
                    .map_or(u128::MAX, |product| product / whole.max(1)),
            );

            let shift = ledger.consecutive_misses().saturating_sub(1).min(3);
            let scaled = u128::from(self.offset.get()).saturating_add(grown) >> shift;

            scaled.saturating_sub(u128::from(ledger.spent().get()))
        }

        // `min(boost_cap, boost * rate)` as a numerator over a denominator, at most one.
        fn boosted(&self, ledger: &ledger::Ledger) -> (u128, u128) {
            let rated = (
                u128::from(self.boost.numerator()) * u128::from(ledger.found().saturating_add(1)),
                u128::from(self.boost.denominator().get())
                    * u128::from(ledger.calls().saturating_add(1)),
            );
            let capped = (
                u128::from(self.boost_cap.numerator()),
                u128::from(self.boost_cap.denominator().get()),
            );

            match rated.0.saturating_mul(capped.1) <= capped.0.saturating_mul(rated.1) {
                true => rated,
                false => capped,
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use milp_core::control::work;
        use milp_core::model::ratio;

        use crate::heur::{allowance, ledger};

        fn ratio(numerator: u32, denominator: u32) -> ratio::Ratio {
            ratio::Ratio::new(numerator, denominator).unwrap()
        }

        // A tenth of the main work, doubled at most by success, plus 100 units; a first call needs 500,
        // a later one twice the mean, and no call takes more than 10,000.
        fn allowance() -> allowance::Allowance {
            allowance::Allowance {
                share: ratio(1, 10),
                offset: work::Units::new(100),
                boost: ratio(1, 1),
                boost_cap: ratio(1, 1),
                mult: 2,
                least: work::Units::new(500),
                most: work::Units::new(10_000),
            }
        }

        fn units(value: u64) -> work::Units {
            work::Units::new(value)
        }

        // With no history the rate is one, so the factor is two: 100 + 2 × 1,000 = 2,100 at 10,000 main
        // units, capped by nothing; below the least the heuristic waits, and the cap holds a large one.
        #[test]
        fn a_first_call_needs_the_least_and_takes_at_most_the_cap() {
            let fresh = ledger::Ledger::default();
            assert_eq!(allowance().cap(&fresh, units(10_000)), Some(units(2_100)));
            assert_eq!(allowance().cap(&fresh, units(1_000)), None);
            assert_eq!(allowance().cap(&fresh, units(2_000)), Some(units(500)));
            assert_eq!(
                allowance().cap(&fresh, units(1_000_000)),
                Some(units(10_000))
            );
        }

        // After a failed call of 1,000 the rate is a half: 100 + 1.5 × 2,000 − 1,000 = 2,100 at 20,000
        // main units, which covers twice the mean of 1,000; at 12,000 main units it is 900 and does not.
        // A success raises the factor back to two.
        #[test]
        fn a_later_call_needs_a_multiple_of_the_mean_and_success_grows_it() {
            let failed = ledger::Ledger::default().ran(units(1_000), ledger::Found::Empty);
            assert_eq!(
                (failed.calls(), failed.found(), failed.failed()),
                (1, 0, units(1_000))
            );
            assert_eq!(allowance().cap(&failed, units(20_000)), Some(units(2_100)));
            assert_eq!(allowance().cap(&failed, units(12_000)), None);
            let found = ledger::Ledger::default().ran(units(1_000), ledger::Found::Yes);
            assert_eq!(allowance().cap(&found, units(20_000)), Some(units(3_100)));
        }

        // Spent past what the main work allows, nothing runs whatever the multiple.
        #[test]
        fn spent_past_the_allowance_runs_nothing() {
            let spent = ledger::Ledger::default().ran(units(50_000), ledger::Found::Yes);
            let lenient = allowance::Allowance {
                mult: 0,
                ..allowance()
            };
            assert_eq!(lenient.cap(&spent, units(10_000)), None);
        }

        // The cap reads only the main work and the ledger, and grows with the main work: a run whose
        // main work is a prefix of another's gets, at each point, the cap the longer run got there.
        #[test]
        fn the_cap_grows_with_the_main_work_alone() {
            let ledger = ledger::Ledger::default()
                .ran(units(700), ledger::Found::Empty)
                .ran(units(300), ledger::Found::Yes);
            let caps: Vec<Option<work::Units>> = (0..200)
                .map(|step| allowance().cap(&ledger, units(step * 1_000)))
                .collect();
            let again: Vec<Option<work::Units>> = (0..200)
                .map(|step| allowance().cap(&ledger, units(step * 1_000)))
                .collect();
            assert_eq!(caps, again);
            assert!(caps.iter().zip(caps.iter().skip(1)).all(|pair| match pair {
                (Some(left), Some(right)) => left <= right,
                (Some(_), None) => false,
                (None, _) => true,
            }));
            assert!(caps.iter().any(Option::is_none));
            assert!(caps.iter().any(Option::is_some));
        }

        #[test]
        fn consecutive_misses_trigger_exponential_cooldown_and_backoff() {
            let l0 = ledger::Ledger::default();
            assert_eq!((l0.consecutive_misses(), l0.cooldown_left()), (0, 0));
            assert!(l0.cooled_down());

            let l1 = l0.ran(units(100), ledger::Found::Empty);
            assert_eq!((l1.consecutive_misses(), l1.cooldown_left()), (1, 0));
            assert!(l1.cooled_down());

            let l2 = l1.ran(units(100), ledger::Found::Refused);
            assert_eq!((l2.consecutive_misses(), l2.cooldown_left()), (2, 1));
            assert_eq!(allowance().cap(&l2, units(100_000)), None);
            let l2_step = l2.gated();
            assert_eq!(l2_step.cooldown_left(), 0);
            assert!(l2_step.cooled_down());
            assert!(allowance().cap(&l2_step, units(100_000)).is_some());

            let l3 = l2_step.ran(units(100), ledger::Found::Empty);
            assert_eq!((l3.consecutive_misses(), l3.cooldown_left()), (3, 2));

            let ok = l3.ran(units(100), ledger::Found::Yes);
            assert_eq!((ok.consecutive_misses(), ok.cooldown_left()), (0, 0));
            assert!(ok.cooled_down());
        }
    }
}
pub mod breakout;
pub mod candidate {
    //! Candidate proposals, lazy-family verification results, and evaluator rejection reasons.

    use milp_core::control::work;
    use milp_core::model::row;
    use milp_core::space::{acceptor, lazy, point, solution};

    /// Primal candidate point proposed by a heuristic for evaluation.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub enum Candidate {
        /// Integer column values with continuous columns left to complete.
        Partial(point::Point),
        /// Complete point whose integer and continuous values are verified as given.
        Complete(point::Point),
        /// Point whose integer values are the proposal and whose continuous values are recomputed or
        /// decided from the integer assignment alone.
        Integral(point::Point),
    }

    /// Outcome of evaluating a candidate against a problem equipped with lazy-constraint families.
    ///
    /// Carries the final accepted solution or rejection reason, any violated rows returned by lazy
    /// families (in family-id then family-emitted order), whether any family rejected the raw
    /// candidate before completion, and the deterministic work charged by the families.
    #[derive(Clone, Debug)]
    pub struct Checked<W> {
        source: lazy::Source,
        result: Result<solution::Solution<W>, Rejection>,
        rows: Vec<(lazy::Id, row::Row)>,
        judged: Judged,
        families: work::Meter,
    }

    impl<W> Checked<W> {
        /// Constructs a lazy-checked evaluation outcome from its constituent parts.
        pub fn new(
            source: lazy::Source,
            result: Result<solution::Solution<W>, Rejection>,
            rows: Vec<(lazy::Id, row::Row)>,
            judged: Judged,
            families: work::Meter,
        ) -> Checked<W> {
            Checked {
                source,
                result,
                rows,
                judged,
                families,
            }
        }

        /// Returns the lazy-check provenance tag for tracing.
        pub fn source(&self) -> lazy::Source {
            self.source
        }

        /// Returns the accepted solution or rejection reason.
        pub fn result(&self) -> &Result<solution::Solution<W>, Rejection> {
            &self.result
        }

        /// Returns violated rows stated by lazy families during checking.
        pub fn rows(&self) -> &[(lazy::Id, row::Row)] {
            &self.rows
        }

        /// Returns whether all lazy families held or at least one rejected the candidate.
        pub fn judged(&self) -> Judged {
            self.judged
        }

        /// Returns the work meter recorded by lazy-family callbacks for this candidate.
        pub fn families(&self) -> &work::Meter {
            &self.families
        }

        /// Consumes this outcome and returns its result, stated lazy rows, verdict, and work meter.
        pub fn into_parts(
            self,
        ) -> (
            Result<solution::Solution<W>, Rejection>,
            Vec<(lazy::Id, row::Row)>,
            Judged,
            work::Meter,
        ) {
            (self.result, self.rows, self.judged, self.families)
        }
    }

    /// Verdict returned by lazy-constraint families when checking a candidate.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub enum Judged {
        /// Every lazy family accepted the candidate directly.
        Held,
        /// At least one lazy family rejected the candidate, so evaluation proceeded on any completed
        /// point.
        Rejected,
    }

    /// Reason a candidate failed to become an accepted incumbent solution.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub enum Rejection {
        /// Candidate violated a linear row, variable bound, indicator record, or lazy constraint.
        Infeasible,
        /// Candidate met all model constraints but was refused by the caller's domain acceptor.
        Refused(acceptor::Refusal),
        /// Candidate was feasible and accepted but did not improve upon the current incumbent rank.
        NotBetter,
    }
}
pub mod completion;
pub mod construction;
pub mod coverdrop;
pub mod draw {
    //! Deterministic SplitMix64 sampling stream for primal heuristics.
    //!
    //! # References
    //!
    //! - Guy L. Steele Jr., Doug Lea, Christine H. Flood (2014). Fast splittable pseudorandom number generators. In Proc. OOPSLA 2014, ACM, pp. 453-472.

    /// Seeded deterministic PRNG stream for sampling inside primal heuristics.
    ///
    /// Mixing a fixed seed with call-identifying salts ensures identical sequences for identical calls
    /// while separating independent calls regardless of prior solver work.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub struct Draw(u64);

    impl Draw {
        /// Base seed constant from which every heuristic sampling stream starts.
        pub const SEED: u64 = 0x005E_ED0F_F1E5_7A11;

        /// Creates a stream from `seed` and `salt`.
        pub fn new(seed: u64, salt: u64) -> Draw {
            Draw(
                seed.wrapping_mul(0xA24B_AED4_963E_E407) ^ salt.wrapping_mul(0x9FB2_1C65_1E98_DF25),
            )
        }

        /// Creates a stream by folding `parts` into [`Draw::SEED`] in order.
        pub fn seeded(parts: &[u64]) -> Draw {
            parts
                .iter()
                .fold(Draw::new(Draw::SEED, 0), |mut draw, part| {
                    Draw::new(draw.next(), *part)
                })
        }

        /// Advances the stream and returns the next pseudorandom `u64`.
        #[expect(
            clippy::should_implement_trait,
            reason = "a sequence that never ends is no iterator"
        )]
        pub fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }

        /// Draws an integer in `0..count`, returning `None` when `count == 0`.
        pub fn below(&mut self, count: u64) -> Option<u64> {
            (count > 0).then(|| self.next() % count)
        }

        /// Draws an integer in `least..=most`, returning `least` when `most <= least`.
        pub fn between(&mut self, least: u64, most: u64) -> u64 {
            least.saturating_add(
                self.below(most.saturating_sub(least).saturating_add(1))
                    .unwrap_or(0),
            )
        }
    }

    #[cfg(test)]
    mod tests {
        use milp_core::testing::rng;

        use crate::heur::draw;

        #[test]
        fn draws_as_the_test_generator_from_the_same_seed() {
            for (seed, salt) in [
                (0_u64, 0_u64),
                (1, 2),
                (u64::MAX, 7),
                (draw::Draw::SEED, 12),
            ] {
                let mut draw = draw::Draw::new(seed, salt);
                let mut reference = rng::Rng::new(seed, salt);
                for _ in 0..64 {
                    assert_eq!(draw.next(), reference.next());
                }
            }
        }

        #[test]
        fn a_seeded_sequence_repeats_and_its_parts_tell_calls_apart() {
            let first: Vec<u64> = {
                let mut draw = draw::Draw::seeded(&[3, 1, 12]);
                (0..16).map(|_| draw.next()).collect()
            };
            let again: Vec<u64> = {
                let mut draw = draw::Draw::seeded(&[3, 1, 12]);
                (0..16).map(|_| draw.next()).collect()
            };
            let apart: Vec<u64> = {
                let mut draw = draw::Draw::seeded(&[3, 2, 12]);
                (0..16).map(|_| draw.next()).collect()
            };
            assert_eq!(first, again);
            assert_ne!(first, apart);
        }

        #[test]
        fn draws_stay_in_their_range() {
            let mut draw = draw::Draw::seeded(&[9]);
            assert_eq!(draw.below(0), None);
            for _ in 0..1_000 {
                assert!(draw.below(7).is_some_and(|value| value < 7));
                let value = draw.between(10, 30);
                assert!((10..=30).contains(&value));
            }
            assert_eq!(draw.between(5, 5), 5);
            assert_eq!(draw.between(6, 5), 6);
        }
    }
}
pub mod evaluator;
pub mod first;
pub mod guide;
pub mod improvement;
pub mod jump;
pub mod ledger {
    //! Per-heuristic deterministic effort accounting and call outcome classification.
    //!
    //! # References
    //!
    //! - T. Berthold (2006). Primal Heuristics for Mixed Integer Programs. Diploma thesis, Technische Universität Berlin (carried out at Zuse Institute Berlin).
    //! - G. Hendel (2022). Adaptive large neighborhood search for mixed integer programming. Mathematical Programming Computation 14(2):185-221.

    use milp_core::control::work;

    /// Effort ledger for one heuristic at a single lexicographic level.
    ///
    /// Tracks calls, work units, incumbent successes, failed work, refusals, empty returns, engine
    /// faults, and closed-gate skips in exact integers so smaller budgets preserve identical prefixes.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
    pub struct Ledger {
        calls: u32,
        spent: work::Units,
        found: u32,
        failed: work::Units,
        refused: u32,
        empty: u32,
        faulted: u32,
        closed: u32,
        consecutive_misses: u32,
        cooldown_left: u32,
    }

    /// Outcome of a single heuristic invocation recorded in [`Ledger`].
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub enum Found {
        /// Call installed a new incumbent solution.
        Yes,
        /// Call produced a candidate that was refused by the evaluator, acceptor, or held limits.
        Refused,
        /// Call produced no candidate.
        Empty,
        /// Call was aborted because an underlying engine encountered an invariant fault.
        Faulted,
    }

    impl Ledger {
        /// Returns total calls executed.
        pub fn calls(&self) -> u32 {
            self.calls
        }

        /// Returns total deterministic work units spent across all calls.
        pub fn spent(&self) -> work::Units {
            self.spent
        }

        /// Returns the number of calls that installed a new incumbent.
        pub fn found(&self) -> u32 {
            self.found
        }

        /// Returns work units spent on calls that did not install a new incumbent.
        pub fn failed(&self) -> work::Units {
            self.failed
        }

        /// Returns the number of calls whose candidate was refused.
        pub fn refused(&self) -> u32 {
            self.refused
        }

        /// Returns the number of calls that produced no candidate.
        pub fn empty(&self) -> u32 {
            self.empty
        }

        /// Returns the number of calls set aside due to an engine invariant fault.
        pub fn faulted(&self) -> u32 {
            self.faulted
        }

        /// Returns the number of times the heuristic was skipped because its gate was closed.
        pub fn closed(&self) -> u32 {
            self.closed
        }

        /// Returns consecutive non-installing calls since the most recent success.
        pub fn consecutive_misses(&self) -> u32 {
            self.consecutive_misses
        }

        /// Returns remaining gated cooldown skips before the heuristic re-opens.
        pub fn cooldown_left(&self) -> u32 {
            self.cooldown_left
        }

        /// Returns `true` when failure-backoff cooldown has elapsed.
        pub fn cooled_down(&self) -> bool {
            self.cooldown_left == 0
        }

        /// Returns a ledger with one additional closed-gate skip recorded, decrementing active
        /// failure-backoff cooldown by one step.
        pub fn gated(self) -> Ledger {
            Ledger {
                closed: self.closed.saturating_add(1),
                cooldown_left: self.cooldown_left.saturating_sub(1),
                ..self
            }
        }

        /// Combines two ledgers by saturating addition of all counters.
        pub fn joined(self, other: Ledger) -> Ledger {
            Ledger {
                calls: self.calls.saturating_add(other.calls),
                spent: self.spent.add(other.spent),
                found: self.found.saturating_add(other.found),
                failed: self.failed.add(other.failed),
                refused: self.refused.saturating_add(other.refused),
                empty: self.empty.saturating_add(other.empty),
                faulted: self.faulted.saturating_add(other.faulted),
                closed: self.closed.saturating_add(other.closed),
                consecutive_misses: self
                    .consecutive_misses
                    .saturating_add(other.consecutive_misses),
                cooldown_left: self.cooldown_left.max(other.cooldown_left),
            }
        }

        /// Returns a ledger updated for one completed call spending `spent` units with outcome
        /// `found`, updating deterministic failure-backoff cooldown.
        pub fn ran(self, spent: work::Units, found: Found) -> Ledger {
            let failed = match found {
                Found::Yes => self.failed,
                Found::Refused | Found::Empty | Found::Faulted => self.failed.add(spent),
            };
            let count = |count: u32, kind: Found| match found == kind {
                true => count.saturating_add(1),
                false => count,
            };
            let (consecutive_misses, cooldown_left) = match found {
                Found::Yes => (0, 0),
                Found::Refused | Found::Empty | Found::Faulted => {
                    let next = self.consecutive_misses.saturating_add(1);
                    let cooldown = match next {
                        0 | 1 => 0,
                        n => 1_u32 << (n - 2).min(3),
                    };
                    (next, cooldown)
                }
            };

            Ledger {
                calls: self.calls.saturating_add(1),
                spent: self.spent.add(spent),
                found: count(self.found, Found::Yes),
                failed,
                refused: count(self.refused, Found::Refused),
                empty: count(self.empty, Found::Empty),
                faulted: count(self.faulted, Found::Faulted),
                closed: self.closed,
                consecutive_misses,
                cooldown_left,
            }
        }
    }
}
pub(crate) mod manager {
    //! Grain-paced heuristic runner and caller callback controls.

    use milp_core::control::{tally, work};

    use crate::heur::{self, candidate};

    #[derive(Clone, Copy, Debug, Default)]
    struct Backoff {
        misses: u32,
        cooldown: u32,
    }

    /// Runs a registered list of primal heuristics in canonical order under caller-owned caps and
    /// gates.
    ///
    /// Before starting each eligible heuristic, queries [`Caller::gate`]. After every grain-bounded
    /// call to [`heur::Heuristic::advance`], delivers the step and work spent to [`Caller::step`],
    /// letting the caller stop early, advance to the next heuristic, or continue.
    pub struct Manager {
        heuristics: Vec<Box<dyn heur::Heuristic>>,
        backoff: Vec<Backoff>,
    }

    /// Callback interface driving [`Manager::run`].
    pub trait Caller {
        /// Returns whether the heuristic `id` with `purpose` is permitted to start.
        fn gate(&mut self, id: heur::Id, purpose: heur::Purpose) -> Gate;

        /// Receives one heuristic step and the `(units, tally)` work it consumed, returning how the
        /// manager should proceed.
        fn step(
            &mut self,
            id: heur::Id,
            step: heur::Step<Vec<candidate::Candidate>>,
            spent: (work::Units, tally::Tally),
        ) -> Flow;
    }

    /// Control decision returned by [`Caller::step`].
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub enum Flow {
        /// Continue stepping the current heuristic while its cap remains.
        Go,
        /// Stop the current heuristic and move on to the next eligible heuristic.
        Next,
        /// Stop the entire manager run immediately.
        Stop,
    }

    /// Eligibility verdict returned by [`Caller::gate`].
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub enum Gate {
        /// Heuristic may run.
        Open,
        /// Skip this heuristic for the current timing point.
        Closed,
    }

    impl Manager {
        /// Creates a manager owning the ordered list `heuristics`.
        pub fn new(heuristics: Vec<Box<dyn heur::Heuristic>>) -> Manager {
            let len = heuristics.len();
            Manager {
                heuristics,
                backoff: vec![Backoff::default(); len],
            }
        }

        /// Runs every heuristic scheduled for `at` against `view`, capping each by the corresponding
        /// entry in `caps` and delegating gating and step handling to `caller`.
        pub fn run(
            &mut self,
            at: heur::Timing,
            view: &heur::View<'_>,
            caps: &[work::Units],
            caller: &mut dyn Caller,
        ) {
            for (idx, (heuristic, cap)) in self.heuristics.iter_mut().zip(caps).enumerate() {
                if heuristic.when() != at {
                    continue;
                }
                if let Some(entry) = self.backoff.get_mut(idx)
                    && entry.cooldown > 0
                {
                    entry.cooldown = entry.cooldown.saturating_sub(1);
                    continue;
                }
                let id = heuristic.id();
                if caller.gate(id, heuristic.purpose()) == Gate::Closed {
                    continue;
                }
                let mut used = work::Units::new(0);
                let mut produced = false;
                while used < *cap {
                    let mut meter = work::Meter::default();
                    let step = heuristic.advance(view, &mut meter);
                    let spent = meter.spent();
                    used = used.add(spent);
                    match &step {
                        heur::Step::Done(points) if !points.is_empty() => produced = true,
                        heur::Step::Yield => produced = true,
                        _ => {}
                    }
                    let ended = !matches!(step, heur::Step::Yield) || spent.get() == 0;
                    match caller.step(id, step, (spent, meter.tally())) {
                        Flow::Stop => return,
                        // The caller ended this heuristic, as a frame of its own spent: the next one's
                        // gate is read as after a heuristic that finished.
                        Flow::Next => break,
                        Flow::Go => {}
                    }
                    // A call that charged nothing would yield forever.
                    if ended {
                        break;
                    }
                }
                if let Some(entry) = self.backoff.get_mut(idx) {
                    if produced {
                        entry.misses = 0;
                        entry.cooldown = 0;
                    } else {
                        entry.misses = entry.misses.saturating_add(1);
                        entry.cooldown = match entry.misses {
                            0 | 1 => 0,
                            n => 1_u32 << (n - 2).min(3),
                        };
                    }
                }
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use milp_core::control::{tally, work};
        use milp_core::lp::domain;
        use milp_core::lp::structure::slots;
        use milp_core::model::column as core_column;
        use milp_core::model::{builder, problem};
        use milp_core::space::method;
        use milp_simplex::column;

        use crate::heur::{self, candidate, manager};

        struct NoSub;

        impl method::SubSolve for NoSub {
            fn solve(
                &self,
                _: &problem::MipProblem,
                _: work::Units,
                _: &mut work::Meter,
            ) -> method::SubSolveOutcome {
                method::SubSolveOutcome::Unsolved
            }
        }

        // A heuristic that yields at every call, charging one unit.
        struct Yielding(u32);

        impl heur::Heuristic for Yielding {
            fn id(&self) -> heur::Id {
                heur::Id::new(self.0)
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
                meter.charge(work::Units::new(1), tally::Tally::default());
                heur::Step::Yield
            }
        }

        // Answers each call with the flow its script gives for that heuristic's call count, `Go` past
        // the script, and counts the calls.
        struct Scripted {
            flows: Vec<Vec<manager::Flow>>,
            calls: Vec<usize>,
        }

        impl manager::Caller for Scripted {
            fn gate(&mut self, _: heur::Id, _: heur::Purpose) -> manager::Gate {
                manager::Gate::Open
            }

            fn step(
                &mut self,
                id: heur::Id,
                _: heur::Step<Vec<candidate::Candidate>>,
                _: (work::Units, tally::Tally),
            ) -> manager::Flow {
                let slot = usize::try_from(id.get()).unwrap();
                let calls = self.calls.get_mut(slot).unwrap();
                let call = *calls;
                *calls += 1;
                self.flows
                    .get(slot)
                    .and_then(|flows| flows.get(call))
                    .copied()
                    .unwrap_or(manager::Flow::Go)
            }
        }

        fn run(flows: Vec<Vec<manager::Flow>>) -> Vec<usize> {
            let mut built = builder::Builder::new();
            built
                .column(
                    column::Bounds::new(0, 1).unwrap(),
                    core_column::Integrality::Integer,
                )
                .unwrap();
            let problem = built.build();
            let domain = domain::Domain::new(vec![]);
            let slots = slots::Slots::new(None, None, None, None, None);
            let view = heur::View::new(&problem, &domain, None, None, None, &slots, &NoSub);
            let mut manager =
                manager::Manager::new(vec![Box::new(Yielding(0)), Box::new(Yielding(1))]);
            let mut caller = Scripted {
                calls: vec![0; flows.len()],
                flows,
            };
            manager.run(
                heur::Timing::BeforeLp,
                &view,
                &[work::Units::new(4), work::Units::new(4)],
                &mut caller,
            );

            caller.calls
        }

        // `Next` ends the running heuristic alone and the next one runs to its cap; `Stop` ends the run.
        #[test]
        fn next_leaves_the_running_heuristic_for_the_next_and_stop_ends_the_run() {
            assert_eq!(run(vec![vec![], vec![]]), vec![4, 4]);
            assert_eq!(run(vec![vec![manager::Flow::Next], vec![]]), vec![1, 4]);
            assert_eq!(
                run(vec![
                    vec![manager::Flow::Go, manager::Flow::Next],
                    vec![manager::Flow::Next]
                ]),
                vec![2, 1]
            );
            assert_eq!(run(vec![vec![manager::Flow::Stop], vec![]]), vec![1, 0]);
        }
    }
}
pub mod neighbourhood;
pub mod opendrop;
pub mod post;
pub mod repair;
pub(crate) mod shift_propagate;
pub mod steered;

use milp_core::control::work;
use milp_core::lp::structure::slots;
use milp_core::lp::{domain, vertex};
use milp_core::model::problem;
use milp_core::space::{method, solution};

/// Resumable primal heuristic producing candidate solutions one grain-bounded step at a time.
pub trait Heuristic {
    /// Returns this heuristic's canonical slot identifier in its manager.
    fn id(&self) -> Id;

    /// Returns the solve phase at which this heuristic runs.
    fn when(&self) -> Timing;

    /// Returns whether this heuristic seeks a first incumbent or improves an existing one.
    fn purpose(&self) -> Purpose;

    /// Advances the heuristic by at most one grain, charging work to `meter`.
    fn advance(
        &mut self,
        view: &View<'_>,
        meter: &mut work::Meter,
    ) -> Step<Vec<candidate::Candidate>>;
}

/// Canonical identifier of a heuristic within its manager's list.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Id(u32);

impl Id {
    /// Creates a heuristic identifier from its zero-based slot index.
    pub fn new(slot: u32) -> Id {
        Id(slot)
    }

    /// Returns the underlying zero-based slot index.
    pub fn get(self) -> u32 {
        self.0
    }
}

/// Solve phase at which a heuristic is eligible to run.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Timing {
    /// Run before the root LP relaxation is solved.
    BeforeLp,
    /// Run during root LP rounding.
    RootRound,
    /// Run periodically every `period` work units during tree search.
    Node {
        /// Node-search work period between invocations.
        period: work::Units,
    },
    /// Run to polish an existing incumbent.
    Polish,
}

/// Role of a primal heuristic on a lexicographic level.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Purpose {
    /// Seeks a first feasible point on a level that has no incumbent yet.
    Start,
    /// Seeks a strictly better point than the current incumbent.
    Improve,
}

/// Progress status returned by one resumable heuristic invocation.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Step<T> {
    /// Exhausted its per-call grain and yielded control back to the caller.
    Yield,
    /// Completed and produced output `T`.
    Done(T),
    /// Terminated without output for the specified [`Failure`] reason.
    Failed(Failure),
}

/// Reason a resumable heuristic ended without producing a candidate.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Failure {
    /// Required input or budget precondition was not met.
    Unmet,
    /// Encountered a violated constraint that could not be repaired.
    Broken,
}

/// Read-only solver context exposed to primal heuristics during [`Heuristic::advance`].
#[derive(Clone, Copy)]
pub struct View<'a> {
    problem: &'a problem::MipProblem,
    domain: &'a domain::Domain,
    lp: Option<&'a vertex::Vertex>,
    guide: Option<&'a guide::Guide>,
    cutoff: Option<&'a solution::Rank>,
    slots: &'a slots::Slots,
    sub: &'a dyn method::SubSolve,
}

impl<'a> View<'a> {
    /// Creates a heuristic read view over the active problem, domain, optional LP vertex and
    /// guide, optional incumbent cutoff rank, structural slots, and sub-solve handle.
    pub fn new(
        problem: &'a problem::MipProblem,
        domain: &'a domain::Domain,
        lp: Option<&'a vertex::Vertex>,
        guide: Option<&'a guide::Guide>,
        cutoff: Option<&'a solution::Rank>,
        slots: &'a slots::Slots,
        sub: &'a dyn method::SubSolve,
    ) -> View<'a> {
        View {
            problem,
            domain,
            lp,
            guide,
            cutoff,
            slots,
            sub,
        }
    }

    /// Returns the MIP problem being solved.
    pub fn problem(&self) -> &'a problem::MipProblem {
        self.problem
    }

    /// Returns the active variable bounds domain.
    pub fn domain(&self) -> &'a domain::Domain {
        self.domain
    }

    /// Returns the current LP relaxation vertex, if available.
    pub fn lp(&self) -> Option<&'a vertex::Vertex> {
        self.lp
    }

    /// Returns the indicator steering guide, if available.
    pub fn guide(&self) -> Option<&'a guide::Guide> {
        self.guide
    }

    /// Returns the incumbent rank to beat, if an incumbent exists.
    pub fn cutoff(&self) -> Option<&'a solution::Rank> {
        self.cutoff
    }

    /// Returns detected structural problem slots.
    pub fn slots(&self) -> &'a slots::Slots {
        self.slots
    }

    /// Returns the sub-solve seam for launching bounded child solves.
    pub fn sub(&self) -> &'a dyn method::SubSolve {
        self.sub
    }
}
