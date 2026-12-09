//! Bounded dual simplex method. After a failed exact vertex check, switch once to per-variable primal tolerances capped by the column scale, so the retry targets the columns that failed.
//!
//! Floats steer and exact bounds and certificates decide; a work-unit budget; a prologue that reuses a verified carried iterate (including nonbasic-only cost restoration) and skips duplicate repricing right after an objective switch; chunked continuation; lexicographic objective levels, each with its own scale.
//!
//! # References
//!
//! - Achim Koberstein (2005). The dual simplex method, techniques for a fast and stable implementation. Dissertation, Universität Paderborn.
//! - István Maros (2003). Computational Techniques of the Simplex Method. International Series in Operations Research & Management Science 61. Kluwer, Boston.

mod acceptance;
pub(crate) mod basis;
mod basis_fallback;
pub(crate) mod basis_pivoting;
mod basis_verification;
mod cleanup;
#[cfg(test)]
pub(crate) mod fault;
pub(crate) mod inverse;
pub(crate) mod iteration;
mod perturbation;
mod pivot;
pub(crate) mod pricing;
pub(crate) mod pricing_account;
mod pricing_candidate;
mod pricing_devex;
mod pricing_ranking;
mod pricing_regime;
mod pricing_selection;
mod pricing_tally;
pub(crate) mod pricing_weight;
mod ratio;
mod ratio_breakpoint;
mod ratio_collect;
mod ratio_dense;
mod recompute;
mod recovery;
pub(crate) mod retry;
pub(crate) mod session;
mod trace;
pub(crate) mod trust;
pub(crate) mod unscaled;
pub(crate) mod workspace;

use std::sync::atomic::{AtomicBool, Ordering};

use crate::counter::{self, diagnostics as counter_diag};
use crate::engine::{self, cut, settings};
use crate::sparse::scattered;
use crate::{scale, slot, solve, state};

#[inline]
fn cancelled(cancel: Option<&AtomicBool>) -> bool {
    cancel.is_some_and(|flag| flag.load(Ordering::Relaxed))
}

#[cfg(test)]
#[derive(Clone, Copy, Debug, Default)]
struct PivotTrip(Option<u32>);

#[cfg(test)]
impl PartialEq for PivotTrip {
    fn eq(&self, _: &PivotTrip) -> bool {
        true
    }
}

#[cfg(test)]
impl PivotTrip {
    fn poll(&mut self, cancel: Option<&AtomicBool>) -> bool {
        if let Some(ref mut remaining) = self.0 {
            if *remaining == 0 {
                if let Some(flag) = cancel {
                    flag.store(true, Ordering::Relaxed);
                }
                self.0 = None;
            } else {
                *remaining -= 1;
            }
        }
        cancelled(cancel)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StartOutcome {
    Started,
    Cancelled,
}

// The bounded dual simplex of one solve, from its dual feasible start to a verified optimum, a
// candidate ray, or a reason to stop.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Dual {
    basis: basis::Basis,
    step: iteration::StepState,
    session: session::Session,
    telemetry: iteration::Telemetry,
    #[cfg(test)]
    pivot_trip: PivotTrip,
}

impl Dual {
    pub(crate) fn new(scaling: &scale::Scaling, settings: settings::Settings) -> Dual {
        let tolerances = settings.tolerances;

        Dual {
            basis: basis::Basis::new(
                scaling,
                tolerances,
                (settings.hypersparsity, settings.dual.refactor),
                (settings.dual.devex, settings.dual.chuzr),
            ),
            step: iteration::StepState {
                ratio: ratio::Ratio::default(),
                perturbation: perturbation::Perturbation::new(
                    settings.perturbation,
                    settings.dual.raise,
                ),
                recovery: recovery::Recovery::new(settings.dual.cycle),
                budget: iteration::Budget::new(solve::Pivots::new(0), iteration::Work::NONE),
                progress: iteration::Progress::new(),
            },
            session: session::Session {
                debt: iteration::Debt::default(),
                acceptance: acceptance::Acceptance::new(tolerances.acceptance.cleanup_rounds),
                optimum: Optimum::Lost,
                strictness: session::Strictness::Loose,
                retry: retry::Retry::default(),
                held: None,
                start_basis: session::StartBasis::Slack,
            },
            telemetry: iteration::Telemetry {
                tally: perturbation::Tally::default(),
                trace: trace::Trace::new(),
                sample: trace::Sample::new(scaling.rows(), settings.diagnostics),
                unscaled: unscaled::Unscaled::default(),
                retried: counter_diag::Retried::default(),
            },
            #[cfg(test)]
            pivot_trip: PivotTrip::default(),
        }
    }

    // Back to a held basis, what is owed for it, and the held ending: a factored optimum or a
    // stopped iterate is that again, since the iterate is the held one. The ratio test's, the
    // recovery's and the progress's state is set afresh by every solve that does not continue
    // the last, and a resume ends any continuation, so it is not copied.
    pub(crate) fn resume(&mut self, held: &Dual) {
        self.basis.resume(&held.basis);
        // Recovery exclusions are never held, so a shortlist built under prior exclusions cannot
        // outlive a resume.
        self.basis.clear_shortlist();
        // The raise rule is the engine's now, which a rule set since the hold may have changed.
        self.step.perturbation = held.step.perturbation.ruled(self.step.perturbation.rule());
        self.session = session::Session {
            acceptance: self.session.acceptance,
            start_basis: session::StartBasis::Slack,
            ..held.session
        };
    }

    // Every later solve waits for its raise by `rule`.
    pub(crate) fn set_raise(&mut self, rule: settings::Raise) {
        self.step.perturbation = self.step.perturbation.ruled(rule);
    }

    pub(crate) fn mark_unweighed(&mut self) {
        self.basis.mark_unweighed();
    }

    pub(crate) fn mark_crashed(&mut self) {
        self.session.start_basis = session::StartBasis::Crashed;
    }

    pub(crate) fn start_basis(&self) -> session::StartBasis {
        self.session.start_basis
    }

    pub(crate) fn clear_start_basis(&mut self) {
        self.session.start_basis = session::StartBasis::Slack;
    }

    #[cfg(test)]
    pub(crate) fn trip_cancel_after_polls(&mut self, polls: u32) {
        self.pivot_trip = PivotTrip(Some(polls));
    }

    // An engine rebuilt on fewer rows from `old`, before its basis is loaded: the factor's
    // schedule and pivoting ladder go on, and what `old` owed is owed here. The perturbation and
    // the recovery are set afresh by every solve, and the sample is a measurement only.
    pub(crate) fn carry(&mut self, old: &Dual) {
        self.basis.carry(&old.basis);
        let mut owed = old.session.debt;
        self.session.debt.owe(owed.settle());
    }

    pub(crate) fn crossover_snapshot(&self) -> crate::engine::crossover::EngineSnapshot {
        self.basis.crossover_snapshot()
    }

    pub(crate) fn restore_crossover(
        &mut self,
        snapshot: &crate::engine::crossover::EngineSnapshot,
    ) {
        self.basis.restore_crossover(snapshot);
    }

    // Whether everything `resume` copies is equal.
    #[cfg(test)]
    pub(crate) fn resumes_as(&self, other: &Dual) -> bool {
        self.basis.resumes_as(&other.basis)
            && (
                self.step.perturbation,
                self.session.debt,
                self.session.optimum,
                self.session.strictness,
                self.session.retry,
                self.session.held,
            ) == (
                other.step.perturbation,
                other.session.debt,
                other.session.optimum,
                other.session.strictness,
                other.session.retry,
                other.session.held,
            )
    }

    pub(crate) fn optimum(&self) -> Optimum {
        self.session.optimum
    }

    // Set by the engine after every solve, and to Lost by every change between solves that
    // applies; a no-op change keeps it and a resume restores the held value.
    pub(crate) fn conclude(&mut self, optimum: Optimum) {
        self.session.optimum = optimum;
    }

    // `cutoff` is in the scaled units of the active objective.
    pub(crate) fn begin(&mut self, pivots: solve::Pivots, cutoff: Option<f64>) {
        self.basis.begin();
        self.step.budget = iteration::Budget::new(pivots, self.session.debt.settle());
        self.step.progress.begin(cutoff);
        self.step.perturbation.begin();
        self.session.acceptance.begin();
        self.telemetry.trace.rebase();
        self.session.strictness = session::Strictness::Loose;
        self.session.retry = retry::Retry::default();
        self.session.held = None;
    }

    // Picks up the iterations of a solve that ran out of its budget, with nothing changed since:
    // only the budget and the cutoff are new, and the prologue is skipped, so everything a solve
    // keeps for itself carries on as if the solve had not stopped. A solve stopped at a lowered
    // objective exponent goes back to it first, exactly, and its cutoff, in the model's units,
    // is scaled at the exponent in force.
    pub(crate) fn proceed(
        &mut self,
        state: &mut state::State,
        counters: &mut counter::Counters,
        pivots: solve::Pivots,
        cutoff: Option<i64>,
    ) {
        self.step.budget = iteration::Budget::new(pivots, self.session.debt.settle());
        self.session.retry.resume(state, counters);
        self.step
            .progress
            .retarget(retry::Retry::scaled_cutoff(state, cutoff));
    }

    // Every solve starts dual feasible under the costs it iterates with. From a verified
    // iterate under the true costs, y and d already are, unless a step left a nonbasic beyond the
    // dual tolerance through an entry too small to be a candidate: box changes since flipped what
    // fixing or unfixing a box left on the wrong side, and x_B follows the moves they recorded.
    // Otherwise whatever perturbation or shifts the previous solve's exit left behind are
    // dropped, y and d are recomputed on the current factor and nonbasics with the wrong sign are
    // flipped. A solve from a verified iterate perturbs only once it stalls; any other perturbs
    // now, which keeps every d_j feasible, and recomputes x_B. That is checked before any pivot.
    pub(crate) fn start(
        &mut self,
        state: &mut state::State,
        scaling: &scale::Scaling,
        counters: &mut counter::Counters,
        cancel: Option<&AtomicBool>,
    ) -> Result<StartOutcome, engine::InvariantError> {
        if cancelled(cancel) {
            return Ok(StartOutcome::Cancelled);
        }
        let tolerances = self.basis.tolerances();
        if self.basis.inverse().status() == inverse::Status::Unfactored {
            let Some(work) = self
                .basis
                .refactor_start(state, scaling, counters, cancel)?
            else {
                return Ok(StartOutcome::Cancelled);
            };
            self.step.budget.charge(work);
        }
        if self.step.recovery.blocked() || self.step.recovery.forbidden() {
            self.basis.clear_shortlist();
        }
        self.step.recovery.begin(state.partition());

        let check = self.basis.trust().check();
        let tolerance = tolerances.feasibility.dual;
        let crossed = state.crossed(tolerance)?;
        let priced = if check == trust::Check::Guarded && !crossed {
            if !state.costs().altered() {
                true
            } else if self.basis.trust().accept() == trust::Accept::Carry {
                self.basis.restore_carried(state, scaling)? == basis::Restored::Carried
            } else {
                false
            }
        } else {
            false
        };
        let fresh_objective = check == trust::Check::Every
            && self.basis.trust().standing() == trust::Standing::Priced
            && !state.costs().altered()
            && !crossed;
        if !priced && !fresh_objective {
            state.restore_costs();
            self.basis.reprice(state, scaling)?;
        }
        match check {
            trust::Check::Guarded => self.step.perturbation.defer(),
            trust::Check::Every => {
                counters.passed(self.step.perturbation.apply(
                    state,
                    scaling,
                    tolerances.perturbation,
                )?);
                state.lose_moved();
            }
        }

        if !priced && !fresh_objective {
            counters.passed(state.price().ensure_feasible(
                state.partition(),
                state.domain(),
                tolerance,
            )?);
        }
        self.basis.primal(state, scaling)?;

        #[cfg(debug_assertions)]
        if priced || fresh_objective {
            let _ = state
                .price()
                .ensure_feasible(state.partition(), state.domain(), tolerance)?;
            if priced {
                self.basis.audit(state, scaling)?;
            }
        }
        Ok(StartOutcome::Started)
    }

    // A snapshot's basis, on the factor it needs; the work is owed to the next solve.
    pub(crate) fn load(
        &mut self,
        state: &mut state::State,
        scaling: &scale::Scaling,
        counters: &mut counter::Counters,
        carried: Option<&crate::engine::basis::Carried>,
    ) -> Result<(), engine::InvariantError> {
        self.session.start_basis = session::StartBasis::Slack;
        self.session
            .debt
            .owe(self.basis.load(state, scaling, counters, carried)?);
        Ok(())
    }

    // A row appended to the model; its refactorisation and weight are owed to the next solve.
    pub(crate) fn append(
        &mut self,
        state: &mut state::State,
        scaling: &scale::Scaling,
        counters: &mut counter::Counters,
    ) -> Result<(), engine::InvariantError> {
        self.session
            .debt
            .owe(self.basis.append(state, scaling, counters)?);
        self.telemetry.sample.grow(scaling.rows());
        Ok(())
    }

    // A batch of `count` rows with `nonzeros` entries appended to the model; one refactorisation,
    // their weights and the batch's passes over its entries are owed to the next solve, or under
    // `Charge::Rows` what appending them one at a time would owe.
    pub(crate) fn extend(
        &mut self,
        state: &mut state::State,
        scaling: &scale::Scaling,
        counters: &mut counter::Counters,
        (count, nonzeros): (u32, u64),
        charge: cut::Charge,
    ) -> Result<(), engine::InvariantError> {
        self.session.debt.owe(self.basis.extend(
            state,
            scaling,
            counters,
            (count, nonzeros),
            charge,
        )?);
        self.telemetry.sample.grow(scaling.rows());
        Ok(())
    }

    // After the costs changed: y and d under the new ones, and every nonbasic on the side its
    // d_j selects. An unfactored basis waits for the next solve's prologue, which does the same.
    // The next acceptance checks what this recomputed.
    pub(crate) fn reprice(
        &mut self,
        state: &mut state::State,
        scaling: &scale::Scaling,
    ) -> Result<(), engine::InvariantError> {
        self.basis.distrust();
        if self.basis.inverse().status() == inverse::Status::Unfactored {
            return Ok(());
        }

        self.basis.reprice(state, scaling)?;
        self.basis.priced();
        Ok(())
    }

    pub(crate) fn take_touched(&mut self) -> counter::Touched {
        self.basis.take_touched()
    }

    // What the solves measured since the last call; the path digest runs on.
    pub(crate) fn take_diagnostics(&mut self) -> counter_diag::Diagnostics {
        let mut diagnostics = counter_diag::Diagnostics::default();
        self.basis.drain_into(&mut diagnostics);
        self.step.ratio.drain_into(&mut diagnostics);
        self.telemetry.trace.drain_into(&mut diagnostics);
        self.telemetry.tally.drain_into(&mut diagnostics);
        self.telemetry.sample.drain_into(&mut diagnostics);
        self.telemetry.unscaled.drain_into(&mut diagnostics);
        diagnostics.retried = self.telemetry.retried;
        self.telemetry.retried = counter_diag::Retried::default();
        diagnostics
    }

    pub(crate) fn pricing(&self) -> &pricing::Pricing {
        self.basis.pricing()
    }

    pub(crate) fn rho(&self) -> &scattered::Scattered<slot::Row> {
        self.basis.workspace().rho()
    }

    pub(crate) fn inverse(&self) -> &inverse::Inverse {
        self.basis.inverse()
    }

    // The factor, for solves into a workspace other than the pivots' own.
    pub(crate) fn inverse_mut(&mut self) -> &mut inverse::Inverse {
        self.basis.inverse_mut()
    }

    // Numerical trouble leaves an iterate the checks have not passed.
    pub(crate) fn iterate(
        &mut self,
        state: &mut state::State,
        scaling: &scale::Scaling,
        counters: &mut counter::Counters,
        cancel: Option<&AtomicBool>,
    ) -> Result<iteration::Exit, engine::InvariantError> {
        let before = counters.pivots;
        let exit = self.pivots(state, scaling, counters, before, cancel)?;
        self.session.retry = self
            .session
            .retry
            .pivoted(counters.pivots.saturating_sub(before));

        if matches!(
            exit,
            iteration::Exit::Trouble(_) | iteration::Exit::Cancelled
        ) {
            self.basis.distrust();
        }
        Ok(exit)
    }

    #[cfg(test)]
    pub(crate) fn basis_mut(&mut self) -> &mut basis::Basis {
        &mut self.basis
    }

    fn pivots(
        &mut self,
        state: &mut state::State,
        scaling: &scale::Scaling,
        counters: &mut counter::Counters,
        before: u64,
        cancel: Option<&AtomicBool>,
    ) -> Result<iteration::Exit, engine::InvariantError> {
        let allowance = self
            .session
            .strictness
            .allowance(self.basis.tolerances().feasibility.primal);

        let mut step_count = 0_u32;
        loop {
            let tripped = if (step_count & 63) == 0 {
                #[cfg(test)]
                {
                    self.pivot_trip.poll(cancel)
                }
                #[cfg(not(test))]
                {
                    cancelled(cancel)
                }
            } else {
                false
            };
            if tripped {
                return Ok(iteration::Exit::Cancelled);
            }
            step_count = step_count.wrapping_add(1);

            if self.step.budget.exhausted() {
                return Ok(iteration::Exit::Budget);
            }
            if self
                .session
                .retry
                .capped(counters.pivots.saturating_sub(before))
            {
                return Ok(iteration::Exit::Trouble(solve::Trouble::Dual));
            }
            let renewed = self.basis.pivoting().renew()?;
            self.step.budget.charge(renewed);

            let next = self.step.recovery.next(&mut self.basis, state, allowance)?;
            // No row may leave: the basis is primal feasible, or an infeasible row is excluded.
            let recovery::Next::Leave { leaving, attempt } = next else {
                if !self.basis.feasible(state, allowance)? {
                    return Ok(iteration::Exit::Trouble(self.step.recovery.trouble()));
                }
                let verdict = self.session.acceptance.accept(
                    &mut self.basis,
                    &mut self.step,
                    (state, scaling, counters),
                    allowance,
                    cancel,
                )?;
                if let Some(exit) = verdict.exit() {
                    return Ok(exit);
                }
                continue;
            };

            // Only a non-finite x_B has a non-finite violation, and no pivot can repair it.
            if !leaving.infeasibility.is_finite() {
                return Ok(iteration::Exit::Trouble(solve::Trouble::Residual));
            }

            let exit = self
                .iteration()
                .run(state, scaling, counters, leaving, attempt, cancel)?;
            if let Some(exit) = exit {
                return Ok(exit);
            }
        }
    }

    fn iteration(&mut self) -> iteration::Iteration<'_> {
        let allowance = self
            .session
            .strictness
            .allowance(self.basis.tolerances().feasibility.primal);
        iteration::Iteration::new(
            &mut self.basis,
            &mut self.step,
            &mut self.telemetry,
            self.session.acceptance.relaxation(),
            allowance,
        )
    }
}

// Whether the last solve's ending still describes the engine: a verified optimum whose factor
// still fits the basis, boxes and rows (`Factored`), an iterate the solve stopped at on its
// budget, unchanged since (`Stopped`), or one it stopped at on a numerical trouble, unchanged
// since (`Troubled`), whose values need not be finite or in line with its partition. Only the
// tableau view, `Engine::iterate` and `Engine::bound` read it; no pivot, ratio test, pricing or
// acceptance step does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Optimum {
    Factored,
    Stopped,
    Troubled,
    Lost,
}

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_cycle;
#[cfg(test)]
mod tests_remedies;
