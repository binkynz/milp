//! Cost perturbation against dual degeneracy. Check the reduced costs' signs after each change of spread in debug builds only, so the check guards the perturbation without costing a release solve.
//!
//! Nonbasic structurals only, in status direction, so no repair pass; SplitMix64 keys; size from per-objective scaled maximum cost with fourth-root damping; deferred on a verified warm start; one tenfold raise per solve, waited for on degenerate pivots (`settings::Raise::Steps`, default) or, under `settings::Raise::Objective`, on the working objective.
//!
//! # References
//!
//! - Achim Koberstein (2005). The dual simplex method, techniques for a fast and stable implementation. Dissertation, Universität Paderborn.

use crate::counter::{self, diagnostics as counter_diag};
use crate::index::Key as _;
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
    // The entries perturbing one variable writes: its perturbation, its working cost, its
    // listing among the altered costs and its reduced cost.
    const PERTURBED_ENTRIES: u64 = 4;

    pub(crate) fn new(setting: policy::Perturbation, rule: policy::Raise) -> Perturbation {
        Perturbation {
            setting,
            rule,
            mode: Mode::Stopped,
            multiplier: 1.0,
            raise: Raise::None,
        }
    }

    // The same spread waiting for its raise by `rule`: the rule only schedules the raise.
    pub(crate) fn ruled(self, rule: policy::Raise) -> Perturbation {
        Perturbation { rule, ..self }
    }

    pub(crate) fn rule(&self) -> policy::Raise {
        self.rule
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

        let largest = state.costs().largest();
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
                self.raise = Raise::Spent;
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

// Whether this solve has raised its spread after a stall, which it does once at most.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Raise {
    None,
    Spent,
}

impl Raise {
    fn spent(self) -> bool {
        self == Raise::Spent
    }
}
