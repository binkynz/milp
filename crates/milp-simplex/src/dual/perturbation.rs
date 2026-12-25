//! Cost perturbation against dual degeneracy. Check the reduced costs' signs after each change of spread in debug builds only, so the check guards the perturbation without costing a release solve.
//!
//! Nonbasic structurals only, in status direction, so no repair pass; SplitMix64 keys; size from per-objective scaled maximum cost with fourth-root damping; deferred on a verified warm start; one tenfold raise per solve, waited for on degenerate pivots (`settings::Raise::Steps`, default) or, under `settings::Raise::Objective`, on the working objective.
//!
//! # References
//!
//! - Achim Koberstein (2005). The dual simplex method, techniques for a fast and stable implementation. Dissertation, Universität Paderborn.

use milp_core::index::Key as _;

use crate::counter::{self, diagnostics as counter_diag};
use crate::state::{self, partition};
use crate::{policy, session};
use crate::{scale, slot};

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Perturbation {
    setting: policy::Perturbation,
    rule: policy::Raise,
    mode: Mode,
    multiplier: f64,
    raise: Raise,
}

impl Perturbation {
    const LARGE_COST: f64 = 100.0;
    const RAISE: f64 = 10.0;
    const MAX_RAISES: u8 = 3;
    // The entries perturbing one variable writes: its perturbation, its working cost, its
    // listing among the altered costs and its reduced cost.
    const PERTURBED_ENTRIES: u64 = 4;

    pub(crate) fn new(setting: policy::Perturbation, rule: policy::Raise) -> Perturbation {
        Perturbation {
            setting,
            rule,
            mode: Mode::Stopped,
            multiplier: 1.0,
            raise: Raise::INITIAL,
        }
    }

    // The same spread waiting for its raise by `rule`: the rule only schedules the raise.
    pub(crate) fn ruled(self, rule: policy::Raise) -> Perturbation {
        Perturbation { rule, ..self }
    }

    pub(crate) fn rule(&self) -> policy::Raise {
        self.rule
    }

    pub(crate) fn set_setting(&mut self, setting: policy::Perturbation) {
        self.setting = setting;
    }

    // A solve starts from the base spread.
    pub(crate) fn begin(&mut self) {
        *self = Perturbation {
            mode: Mode::from(self.setting),
            ..Perturbation::new(self.setting, self.rule)
        };
    }

    pub(crate) fn stop(&mut self) {
        self.mode = Mode::Stopped;
    }

    // A solve from a verified optimum a few bound changes away starts unperturbed: it usually
    // needs a handful of pivots, and unperturbed costs need no restoring at acceptance. A stall
    // applies the perturbation then.
    pub(crate) fn defer(&mut self) {
        if self.mode == Mode::Active {
            self.mode = Mode::Deferred;
        }
    }

    // Whether `apply` would spread the costs now.
    pub(crate) fn active(&self) -> bool {
        self.mode == Mode::Active
    }

    // Spreads the costs of non-fixed nonbasic structurals so that price ties stop producing
    // zero-length dual steps. Each moves in the direction its bound already makes feasible, so
    // d_j only moves away from infeasibility; basic costs stay true, so y is unchanged and no
    // repair pass is needed. Replaces any earlier perturbation of the same nonbasics. The pass
    // counts each structural's status read and each perturbed one's written entries.
    pub(crate) fn apply(
        &self,
        state: &mut state::State,
        scaling: &scale::Scaling,
        tolerances: policy::PerturbationPolicy,
    ) -> Result<counter::Pass, session::InvariantError> {
        if self.mode != Mode::Active {
            return Ok(counter::Pass::NONE);
        }

        let largest = state.costs().largest().max(1.0);
        // Large costs are damped by a fourth root so the spread stays near the dual tolerance.
        // IEEE square roots are correctly rounded, so this is as deterministic as the scaling.
        let damped = if largest > Perturbation::LARGE_COST {
            largest.sqrt().sqrt()
        } else {
            largest
        };
        let base = tolerances.base * damped * self.multiplier;

        let mut perturbed: u64 = 0;
        for slot in 0..scaling.structurals() {
            let var = slot::Var::from_slot(slot);
            let sign = match state.partition().status(var)? {
                partition::Status::Basic(_) => continue,
                _ if state.domain().fixed(var)? => continue,
                partition::Status::Lower => 1.0,
                partition::Status::Upper => -1.0,
            };

            let cost = state.costs().base(var)?;
            let key = Perturbation::key(tolerances.seed, slot);
            state.perturb(var, sign * (1.0 + key) * (cost.abs() + 1.0) * base)?;
            perturbed = perturbed.saturating_add(1);
        }
        Ok(counter::Pass::over(
            u64::from(scaling.structurals())
                .saturating_add(perturbed.saturating_mul(Perturbation::PERTURBED_ENTRIES)),
        ))
    }

    // A deferred spread waits for a few degenerate pivots in a row, which the step alone shows;
    // the one raise for the working objective to stall over many, or under the steps rule for
    // as many degenerate pivots in a row.
    pub(crate) fn stall(&self, tolerances: policy::PerturbationPolicy) -> Stall {
        match (self.mode, self.rule) {
            (Mode::Deferred, _) => Stall::Deferred(tolerances.deferred_stall_pivots),
            (Mode::Active, policy::Raise::Objective) if !self.raise.spent() => {
                Stall::Objective(tolerances.stall_pivots)
            }
            (Mode::Active, policy::Raise::Steps) if !self.raise.spent() => {
                Stall::Steps(tolerances.stall_pivots)
            }
            (Mode::Active | Mode::Stopped, _) => Stall::Never,
        }
    }

    // On a stall: the deferred spread, or once per solve ten times the spread, re-applied over
    // the current nonbasics.
    pub(crate) fn respond(
        &mut self,
        state: &mut state::State,
        scaling: &scale::Scaling,
        tolerances: policy::PerturbationPolicy,
    ) -> Result<Response, session::InvariantError> {
        match self.mode {
            Mode::Stopped => Ok(Response::Unchanged),
            Mode::Active if self.raise.spent() => Ok(Response::Unchanged),
            Mode::Deferred => {
                self.mode = Mode::Active;
                Ok(Response::Applied(self.apply(state, scaling, tolerances)?))
            }
            Mode::Active => {
                self.multiplier *= Perturbation::RAISE;
                self.raise = self.raise.advance();
                Ok(Response::Raised(self.apply(state, scaling, tolerances)?))
            }
        }
    }

    // SplitMix64 of the column index, as a fraction in [0, 1): the same spread on every run.
    fn key(seed: u64, slot: u32) -> f64 {
        let z = partition::SplitMix::mix(seed ^ u64::from(slot));

        (z >> 11) as f64 / (1_u64 << 53) as f64
    }
}

// The perturbation's own measurement work: the read-only check of the reduced costs' signs after
// each change of spread mid-solve, which only a debug build makes. It is not charged to the
// counters' work or the budget.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Tally {
    checks: u64,
}

impl Tally {
    // Every non-fixed nonbasic's d_j has the sign its bound needs, within `tolerance`, or the
    // solve ends with an invariant error. Debug builds only: a release build reads nothing here.
    #[cfg(debug_assertions)]
    pub(crate) fn check(
        &mut self,
        state: &state::State,
        tolerance: f64,
    ) -> Result<(), session::InvariantError> {
        let pass = state
            .price()
            .ensure_feasible(state.partition(), state.domain(), tolerance)?;

        self.checks = self.checks.saturating_add(pass.count());
        Ok(())
    }

    #[cfg(not(debug_assertions))]
    pub(crate) fn check(
        &mut self,
        _state: &state::State,
        _tolerance: f64,
    ) -> Result<(), session::InvariantError> {
        Ok(())
    }

    pub(crate) fn drain_into(&mut self, diagnostics: &mut counter_diag::Diagnostics) {
        diagnostics.search.perturbation_checks = diagnostics
            .search
            .perturbation_checks
            .saturating_add(self.checks);
        *self = Tally::default();
    }
}

// What a stall did to the perturbation: applied the deferred spread, raised the applied one, or
// left it as it was, with the pass over the nonbasics a change made.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Response {
    Applied(counter::Pass),
    Raised(counter::Pass),
    Unchanged,
}

// How a solve tells that its pivots have stopped making progress, which is what applies or
// raises the perturbation: by dual steps of length zero while the perturbation waits on a verified
// start or until the one raise under the default steps rule (or by the working objective under the
// objective rule), and not at all once it can no longer change.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Stall {
    Deferred(u32),
    Steps(u32),
    Objective(u32),
    Never,
}

// Whether the perturbation is applied in this solve: from its start, only once a verified start
// takes dual steps of length zero, off by setting, or stopped once the iterations reach the true
// costs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Active,
    Deferred,
    Stopped,
}

impl From<policy::Perturbation> for Mode {
    fn from(setting: policy::Perturbation) -> Mode {
        match setting {
            policy::Perturbation::On => Mode::Active,
            policy::Perturbation::Auto => Mode::Deferred,
            policy::Perturbation::Off => Mode::Stopped,
        }
    }
}

// Bounded ladder of tenfold spread raises after repeated dual degeneracy stalls.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Raise(u8);

impl Raise {
    const INITIAL: Raise = Raise(0);

    fn spent(self) -> bool {
        self.0 >= Perturbation::MAX_RAISES
    }

    fn advance(self) -> Raise {
        Raise(self.0.saturating_add(1).min(Perturbation::MAX_RAISES))
    }
}

#[cfg(test)]
mod tests {
    use crate::dual::{iteration, perturbation, tests as core};
    use crate::{counter, policy};

    fn started() -> perturbation::Perturbation {
        ruled(policy::Raise::default())
    }

    fn ruled(rule: policy::Raise) -> perturbation::Perturbation {
        let mut perturbation = perturbation::Perturbation::new(policy::Perturbation::On, rule);
        perturbation.begin();
        perturbation
    }

    // A solve raises its spread at most `MAX_RAISES` times and then stops raising.
    #[test]
    fn the_default_rule_raises_once() {
        let (mut state, scaling) = core::covering();
        let spread = policy::PerturbationPolicy::default();
        let mut perturbation = started();

        assert_eq!(
            perturbation.stall(spread),
            perturbation::Stall::Steps(spread.stall_pivots)
        );
        for _ in 0..perturbation::Perturbation::MAX_RAISES {
            let raised = perturbation.respond(&mut state, &scaling, spread).unwrap();
            assert!(matches!(raised, perturbation::Response::Raised(_)));
        }
        let exhausted = perturbation.respond(&mut state, &scaling, spread).unwrap();

        assert_eq!(exhausted, perturbation::Response::Unchanged);
        assert_eq!(perturbation.stall(spread), perturbation::Stall::Never);
    }

    // Under the steps rule the raise waits for as many degenerate pivots in a row as the objective
    // rule waits for pivots with no rise, and no pivot reads the working objective: only the raise's
    // own pass and the objective it rebases on are charged. The objective rule reads the working
    // objective on every pivot until it raises once, and stops reading it afterwards.
    #[test]
    fn the_steps_rule_raises_on_degenerate_pivots_without_reading_the_objective() {
        let (mut state, scaling) = core::covering();
        let tolerances = policy::SimplexPolicy::default();
        let limit = tolerances.perturbation.stall_pivots;
        let mut tally = perturbation::Tally::default();
        let mut counters = counter::Counters::default();
        let mut perturbation = started();
        assert_eq!(
            perturbation.stall(tolerances.perturbation),
            perturbation::Stall::Steps(limit)
        );
        let mut progress = iteration::Progress::new();
        progress.begin(None);
        let mut watch = |counters: &mut counter::Counters, step: f64| {
            progress
                .watch(
                    (&mut perturbation, &mut tally),
                    &mut state,
                    &scaling,
                    counters,
                    tolerances,
                    step > policy::ZERO,
                )
                .unwrap()
                .0
        };

        for _ in 0..limit {
            assert_eq!(watch(&mut counters, 1.0), None);
        }
        for _ in 1..limit {
            assert_eq!(watch(&mut counters, 0.0), None);
        }
        let waiting = counters;
        assert_eq!(watch(&mut counters, 0.0), None);

        assert_eq!(waiting.search.perturbation_raises, 0);
        assert_eq!(waiting.touched.passes.recomputed, 0);
        // The spread reads 3 structurals and writes 4 entries for each of the 3 it perturbs.
        assert_eq!(counters.search.perturbation_raises, 1);
        assert_eq!(counters.touched.passes.recomputed, 3 + 3 * 4 + 4);
        for _ in 1..perturbation::Perturbation::MAX_RAISES {
            for _ in 0..limit {
                assert_eq!(watch(&mut counters, 0.0), None);
            }
        }
        let after_max = counters;
        assert_eq!(watch(&mut counters, 0.0), None);
        assert_eq!(
            counters.search.perturbation_raises,
            u64::from(perturbation::Perturbation::MAX_RAISES)
        );
        assert_eq!(
            counters.touched.passes.recomputed,
            after_max.touched.passes.recomputed
        );
        assert_eq!(
            perturbation.stall(tolerances.perturbation),
            perturbation::Stall::Never
        );
    }

    #[test]
    fn the_objective_rule_raises_once_the_working_objective_stalls() {
        let (mut state, scaling) = core::covering();
        let tolerances = policy::SimplexPolicy::default();
        let limit = tolerances.perturbation.stall_pivots;
        let mut tally = perturbation::Tally::default();
        let mut counters = counter::Counters::default();
        let mut objective = ruled(policy::Raise::Objective);
        assert_eq!(
            objective.stall(tolerances.perturbation),
            perturbation::Stall::Objective(limit)
        );
        let mut progress = iteration::Progress::new();
        progress.begin(None);
        let mut watch = |counters: &mut counter::Counters| {
            progress
                .watch(
                    (&mut objective, &mut tally),
                    &mut state,
                    &scaling,
                    counters,
                    tolerances,
                    true,
                )
                .unwrap()
                .0
        };

        // First watch establishes the initial best objective; the next `limit - 1` pivots fail to
        // improve it without yet reaching `limit`.
        assert_eq!(watch(&mut counters), None);
        assert_eq!(counters.touched.passes.recomputed, 4);
        for _ in 1..limit {
            assert_eq!(watch(&mut counters), None);
        }
        let waiting = counters;
        assert_eq!(watch(&mut counters), None);

        let per_pivot_reads = (u64::from(limit) + 1) * 4;
        assert_eq!(waiting.search.perturbation_raises, 0);
        assert_eq!(waiting.touched.passes.recomputed, u64::from(limit) * 4);
        assert_eq!(counters.search.perturbation_raises, 1);
        // The spread reads 3 structurals and writes 4 entries for each of the 3 it perturbs.
        assert_eq!(
            counters.touched.passes.recomputed,
            per_pivot_reads + 3 + 3 * 4 + 4
        );

        // Exhaust remaining raises, after which further pivots neither raise nor read objective.
        for _ in 1..perturbation::Perturbation::MAX_RAISES {
            for _ in 0..limit {
                assert_eq!(watch(&mut counters), None);
            }
        }
        let after_max = counters;
        assert_eq!(watch(&mut counters), None);
        assert_eq!(
            counters.search.perturbation_raises,
            u64::from(perturbation::Perturbation::MAX_RAISES)
        );
        assert_eq!(
            counters.touched.passes.recomputed,
            after_max.touched.passes.recomputed
        );
        assert_eq!(
            objective.stall(tolerances.perturbation),
            perturbation::Stall::Never
        );
    }

    // In a debug build a d_j left with the wrong sign at a change of spread is an invariant error,
    // not a pivot.
    #[cfg(debug_assertions)]
    #[test]
    fn a_change_of_spread_mid_solve_checks_the_reduced_costs() {
        let (mut state, scaling) = core::covering();
        core::reduced(&mut state, [1.0, 2.0, -1.0, 0.0]);
        let tolerances = policy::SimplexPolicy::default();
        let mut tally = perturbation::Tally::default();
        let mut counters = counter::Counters::default();
        let mut perturbation = started();
        perturbation.defer();
        let mut progress = iteration::Progress::new();
        progress.begin(None);

        let mut watched = Ok(None);
        for _ in 0..tolerances.perturbation.deferred_stall_pivots {
            watched = progress
                .watch(
                    (&mut perturbation, &mut tally),
                    &mut state,
                    &scaling,
                    &mut counters,
                    tolerances,
                    false,
                )
                .map(|(exit, _)| exit);
        }

        assert_eq!(watched.unwrap_err().at(), "price::ensure_feasible");
    }

    #[test]
    fn zero_objective_applies_nonzero_feasible_perturbation_and_raises_on_stall() {
        use milp_core::index::Key as _;

        use crate::model::{
            row, {builder, fixture},
        };
        use crate::{scale, slot, state};

        let mut build = builder::Builder::new();
        let x0 = build.column(fixture::bounds(0, 5)).unwrap();
        let x1 = build.column(fixture::bounds(0, 5)).unwrap();
        build
            .row(fixture::terms([(x0, 1), (x1, 1)]), row::Range::AtLeast(1))
            .unwrap();
        let (build, _) = build.objective(fixture::terms([])).unwrap();
        let model = build.build();
        let scaling = scale::Scaling::new(&model);
        let mut state = state::State::slack(&model, &scaling);
        let v1 = slot::Var::from_slot(1);
        state
            .placement()
            .set_side_preserving_value(v1, state::partition::Status::Upper)
            .expect("x1 upper bound is finite");

        let spread = policy::PerturbationPolicy::default();
        let mut perturbation = started();
        let pass = perturbation.apply(&mut state, &scaling, spread).unwrap();
        assert!(pass.count() > 0);
        assert_eq!(state.costs().altered_count(), 2);

        let w0 = state.costs().working(slot::Var::from_slot(0)).unwrap();
        let w1 = state.costs().working(v1).unwrap();
        assert!(
            w0 > 0.0,
            "lower-bound structural must receive positive perturbation, got {w0}"
        );
        assert!(
            w1 < 0.0,
            "upper-bound structural must receive negative perturbation, got {w1}"
        );

        let raised = perturbation.respond(&mut state, &scaling, spread).unwrap();
        assert!(matches!(raised, perturbation::Response::Raised(_)));
        let w0_raised = state.costs().working(slot::Var::from_slot(0)).unwrap();
        assert!((w0_raised - 10.0 * w0).abs() <= 1e-12 * w0_raised.abs().max(1.0));
    }
}
