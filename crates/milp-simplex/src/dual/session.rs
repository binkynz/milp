//! Manage per-solve session state, strict-tolerance fallback, and objective-exponent retries separately, because isolating session lifecycle keeps the core dual simplex iteration loop focused.
//!
//! # References
//!
//! - I. Maros, *Computational Techniques of the Simplex Method*, Kluwer, 2003.

use std::sync::atomic::AtomicBool;

use milp_exact::value;

use crate::bound::{certificate, vertex};
use crate::counter::{self, diagnostics as counter_diag};
use crate::dual::{inverse, iteration, recovery, retry, unscaled};
use crate::factor::policy;
use crate::index::Key as _;
use crate::state::{
    self, {domain, partition},
};
use crate::{engine, model, scale, slot, solve};

// Whether the engine currently holds an un-solved crashed basis from construction.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum StartBasis {
    #[default]
    Slack,
    Crashed,
}

// Per-solve session status, acceptance state, debt, and retry state carried across resumes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Session {
    pub(super) debt: iteration::Debt,
    pub(super) acceptance: super::acceptance::Acceptance,
    pub(super) optimum: super::Optimum,
    pub(super) strictness: Strictness,
    pub(super) retry: retry::Retry,
    // The exact bound of the optimum the retry first rejected, while the solve that rejected it
    // stands.
    pub(super) held: Option<retry::Held>,
    pub(super) start_basis: StartBasis,
}

// Which primal tolerance a solve's CHUZR and feasibility tests apply. Every solve starts Loose;
// an optimum whose vertex failed its exact check turns it Strict, and if a second check fails
// while nonbasics rest on single steering stand-in sides with dual-feasible opposite reduced costs,
// one retreat moves them to their finite bounds before failing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum Strictness {
    #[default]
    Loose,
    Strict,
    Retreated,
}

impl Strictness {
    pub(super) fn allowance(self, tolerance: f64) -> domain::Allowance {
        match self {
            Strictness::Loose => domain::Allowance::Loose(tolerance),
            Strictness::Strict | Strictness::Retreated => domain::Allowance::Strict(tolerance),
        }
    }
}

impl super::Dual {
    // An optimum whose vertex passed, checked in model units. A failure read on the carried d
    // distrusts the iterate, so the next acceptance recomputes it before the check reads it again.
    pub(crate) fn check(
        &mut self,
        state: &state::State,
        scaling: &scale::Scaling,
    ) -> Result<unscaled::Ruling, engine::InvariantError> {
        let tolerance = self.basis.tolerances().feasibility.dual;
        let retry_pass = if self.session.retry.exponent().is_some() {
            unscaled::RetryPass::Retrying
        } else {
            unscaled::RetryPass::Initial
        };

        let ruling = self.telemetry.unscaled.check(
            state,
            scaling,
            tolerance,
            self.session.acceptance.branch(),
            retry_pass,
        )?;
        if ruling == unscaled::Ruling::Recheck {
            self.telemetry.retried.rechecked();
            self.basis.distrust();
        }
        Ok(ruling)
    }

    pub(crate) fn distrust(&mut self) {
        self.basis.distrust();
    }

    // Which optima the exact vertex check holds: every one once the solve lowered its exponent.
    pub(crate) fn scope(&self) -> vertex::Scope {
        match self.session.retry {
            retry::Retry::Idle { .. } => vertex::Scope::ByWidth,
            retry::Retry::Active { .. } => vertex::Scope::Always,
        }
    }

    // A round of the retry: from the rejected optimum's basis, the active objective at
    // 2^-exponent, exactly; y and d recomputed under it on the current factor, with every
    // non-fixed nonbasic now wrong-signed beyond the dual tolerance flipped to the side its sign
    // picks; x_B recomputed from scratch, since flips across boxes of up to 2^53 would cost an
    // update its precision; the stall watch's best objective and the cutoff rescaled with the
    // costs. The dual simplex then goes on under its own rules.
    pub(crate) fn retry(
        &mut self,
        state: &mut state::State,
        scaling: &scale::Scaling,
        counters: &mut counter::Counters,
        exponent: i32,
        cutoff: Option<i64>,
        cancel: Option<&AtomicBool>,
    ) -> Result<super::StartOutcome, engine::InvariantError> {
        let factor = scale::Scaling::power(state.costs().exponent().saturating_sub(exponent));
        let round = if self.session.retry.exponent().is_none() {
            counter_diag::RetryRound::First
        } else {
            counter_diag::RetryRound::Subsequent
        };
        self.telemetry.retried.round(round);
        self.session.retry = self.session.retry.round(exponent);
        retry::Retry::rescale(state, counters, exponent, retry::Prices::Recomputed);
        self.step.progress.rescale(factor);

        self.basis.distrust();
        if self.basis.inverse().status() == inverse::Status::Unfactored {
            let Some(work) = self
                .basis
                .refactor(state, scaling, counters, None, cancel)?
            else {
                return Ok(super::StartOutcome::Cancelled);
            };
            self.step.budget.charge(work);
        }
        self.basis.reprice(state, scaling)?;
        state.lose_moved();
        self.basis.primal(state, scaling)?;
        self.telemetry.trace.rebase();
        self.step
            .progress
            .retarget(retry::Retry::scaled_cutoff(state, cutoff));
        Ok(super::StartOutcome::Started)
    }

    // The solve leaves at the model's exponent (`Retry::leave`); one that ends here, unlike one
    // stopped by its budget, counts how its retry ended.
    pub(crate) fn leave(
        &mut self,
        state: &mut state::State,
        counters: &mut counter::Counters,
        ending: Option<counter_diag::Ending>,
    ) {
        if let (Some(ending), Some(_)) = (ending, self.session.retry.exponent()) {
            let budget = if self.session.retry.capped(0) {
                counter_diag::RetryBudget::Exhausted
            } else {
                counter_diag::RetryBudget::WithinCap
            };
            let ending = ending.capped(budget);
            self.telemetry
                .retried
                .ended(ending, self.session.retry.used(0));
        }
        self.session.retry.leave(state, counters);
    }

    // A ray whose certificate failed: rebuild and price the row again, or give it up.
    pub(crate) fn uncertified(
        &mut self,
        position: slot::Position,
        state: &mut state::State,
        scaling: &scale::Scaling,
        counters: &mut counter::Counters,
        cancel: Option<&AtomicBool>,
    ) -> Result<Option<solve::Cause>, engine::InvariantError> {
        let reason = policy::Reason::PossiblyInfeasible;
        counters.uncertified();

        match self.step.recovery.uncertified(position) {
            recovery::Uncertified::Forbid => Ok(None),
            recovery::Uncertified::Retry => {
                let verified = self.basis.rebuild(
                    state,
                    scaling,
                    counters,
                    &mut self.step.budget,
                    reason,
                    cancel,
                )?;
                Ok(
                    match self.step.recovery.rebuilt(verified, state.partition()) {
                        Some(iteration::Exit::Trouble(trouble)) => {
                            Some(solve::Cause::Numerical(trouble))
                        }
                        Some(iteration::Exit::Cancelled) => Some(solve::Cause::Cancelled),
                        _ => None,
                    },
                )
            }
        }
    }

    // An optimum whose vertex failed its exact check. The first time in a solve the dual simplex
    // goes on under the strict primal tolerance: the rows CHUZR listed and the carried iterate
    // were judged under the loose one. If strict tolerances still fail and nonbasics rest on a
    // single steering stand-in side with dual-feasible opposite reduced costs, retreat them to
    // their finite bounds and recompute x_B once so 53-bit stand-in cancellation does not mask a
    // valid vertex. Any further failure is numerical trouble.
    pub(crate) fn unconfirmed(
        &mut self,
        model: &model::Model,
        state: &mut state::State,
        scaling: &scale::Scaling,
        counters: &mut counter::Counters,
        cancel: Option<&AtomicBool>,
    ) -> Result<Option<solve::Cause>, engine::InvariantError> {
        match self.session.strictness {
            Strictness::Loose => {
                self.session.strictness = Strictness::Strict;
                self.basis.recall_devex();
                self.basis.relist();
                self.basis.distrust();
                if self.basis.inverse().status() == inverse::Status::Unfactored
                    || self.basis.inverse().stale()
                {
                    let Some(work) = self
                        .basis
                        .refactor(state, scaling, counters, None, cancel)?
                    else {
                        return Ok(Some(solve::Cause::Cancelled));
                    };
                    self.step.budget.charge(work);
                }
                state.lose_moved();
                self.basis.primal(state, scaling)?;
                Ok(None)
            }
            Strictness::Strict => {
                let tolerance = self.basis.tolerances().feasibility.dual;
                let retreated = Self::retreat_steering(model, state, tolerance)?;
                if retreated == 0 {
                    return Ok(Some(solve::Cause::Numerical(solve::Trouble::Vertex)));
                }

                self.session.strictness = Strictness::Retreated;
                self.basis.recall_devex();
                self.basis.relist();
                self.basis.distrust();
                if self.basis.inverse().status() == inverse::Status::Unfactored {
                    let Some(work) = self
                        .basis
                        .refactor(state, scaling, counters, None, cancel)?
                    else {
                        return Ok(Some(solve::Cause::Cancelled));
                    };
                    self.step.budget.charge(work);
                }
                state.lose_moved();
                self.basis.primal(state, scaling)?;
                Ok(None)
            }
            Strictness::Retreated => Ok(Some(solve::Cause::Numerical(solve::Trouble::Vertex))),
        }
    }

    fn retreat_steering(
        model: &model::Model,
        state: &mut state::State,
        dual_tolerance: f64,
    ) -> Result<u32, engine::InvariantError> {
        if !model.steered() {
            return Ok(0);
        }

        let mut retreated: u32 = 0;
        for slot in 0..state.partition().vars() {
            let var = slot::Var::from_slot(slot);
            if state.domain().fixed(var)? || state.rows().saved(var).is_some() {
                continue;
            }
            let status = state.partition().status(var)?;
            let Some(built) = model.bounds(var) else {
                continue;
            };
            let now = state.domain().bounds(var)?;
            let steering = model.steering_of(var).in_force(built, now);
            let reduced = state.price().reduced(var)?;
            let opposite = match (
                status,
                steering.lower.is_steering(),
                steering.upper.is_steering(),
            ) {
                (partition::Status::Lower, true, false) if reduced <= dual_tolerance => {
                    Some(partition::Status::Upper)
                }
                (partition::Status::Upper, false, true) if reduced >= -dual_tolerance => {
                    Some(partition::Status::Lower)
                }
                _ => None,
            };
            if let Some(side) = opposite {
                state.placement().rest(var, side)?;
                retreated = retreated.saturating_add(1);
            }
        }
        Ok(retreated)
    }

    pub(crate) fn retrying(&self) -> bool {
        self.session.retry.exponent().is_some()
    }

    // The exact bound of the optimum this solve's retry first rejected, kept for the iterate the
    // solve stops at.
    pub(crate) fn hold(&mut self, held: Option<retry::Held>) {
        self.session.held = held;
    }

    // The held bound, while it was proved against `binding`.
    pub(crate) fn held(&self, binding: certificate::Binding) -> Option<value::Value> {
        self.session.held.and_then(|held| held.value(binding))
    }

    // The retry's allowance spent at once, as if every pivot it may make had been made.
    #[cfg(test)]
    pub(crate) fn spend_retry(&mut self) {
        self.session.retry = self.session.retry.spent();
    }

    #[cfg(test)]
    pub(crate) fn debt(&self) -> iteration::Debt {
        self.session.debt
    }
}
