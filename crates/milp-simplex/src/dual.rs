//! Bounded dual simplex method. After a failed exact vertex check, switch once to per-variable primal tolerances capped by the column scale, so the retry targets the columns that failed.
//!
//! Floats steer and exact bounds and certificates decide; a work-unit budget; a prologue that reuses a verified carried iterate (including nonbasic-only cost restoration) and skips duplicate repricing right after an objective switch; chunked continuation; lexicographic objective levels, each with its own scale.
//!
//! # References
//!
//! - Achim Koberstein (2005). The dual simplex method, techniques for a fast and stable implementation. Dissertation, Universität Paderborn.
//! - István Maros (2003). Computational Techniques of the Simplex Method. International Series in Operations Research & Management Science 61. Kluwer, Boston.

pub(crate) mod acceptance;
pub(crate) mod basis;
pub(crate) mod devex;
pub(crate) mod iteration;
pub(crate) mod pricing;
pub(crate) mod ratio;

use std::sync::atomic::{AtomicBool, Ordering};

use milp_core::clock;

use crate::counter::{self, diagnostics as counter_diag};
use crate::dual::acceptance::{perturbation, recovery, retry, unscaled};
use crate::dual::basis::{inverse, trust};
use crate::session::rowset::cut;
use crate::sparse::scattered;
use crate::{policy, scale, slot, solve, state};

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
    Budget,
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
    clocked_touched: counter::Touched,
    clocked_work: counter::ClockWorkDeltas,
    // Entries copied by holds, resumes, loads and renewals not yet recorded on a clock.
    copied: u64,
    #[cfg(test)]
    pivot_trip: PivotTrip,
}

impl Dual {
    pub(crate) fn new(scaling: &scale::Scaling, settings: policy::SimplexPolicy) -> Dual {
        Dual {
            basis: basis::Basis::new(scaling, settings),
            step: iteration::StepState {
                ratio: ratio::Ratio::default(),
                perturbation: perturbation::Perturbation::new(
                    settings.perturbation.mode,
                    settings.perturbation.raise,
                ),
                recovery: recovery::Recovery::new(settings.refactor.cycle),
                budget: iteration::Budget::new(solve::Pivots::new(0), iteration::Work::NONE),
                progress: iteration::Progress::new(),
            },
            session: session::Session {
                debt: iteration::Debt::default(),
                acceptance: acceptance::Acceptance::new(settings.acceptance.cleanup_rounds),
                optimum: Optimum::Lost,
                strictness: session::Strictness::Loose,
                vertex_confirmation: solve::solution::VertexConfirmation::Confirmed,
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
            clocked_touched: counter::Touched::default(),
            clocked_work: counter::ClockWorkDeltas::default(),
            copied: 0,
            #[cfg(test)]
            pivot_trip: PivotTrip::default(),
        }
    }

    // The entries a copy of the factored basis and its pricing writes, as a hold or a resume
    // makes one.
    pub(crate) fn footprint(&self) -> u64 {
        self.basis.footprint()
    }

    // Entries a hold, a resume, a load or a renewal copied outside any solve, owed to the clock
    // and recorded before the next solve's own work.
    pub(crate) fn owe_copied(&mut self, entries: u64) {
        self.copied = self.copied.saturating_add(entries);
    }

    // What the copies since the last solve owe, recorded as the engine's work: each entry copied
    // is a step of a linear pass over an array, as a from-scratch pass's entries are.
    pub(crate) fn settle_copied(&mut self, clock: &mut clock::DetClock) {
        let copied = std::mem::take(&mut self.copied);
        if copied > 0 {
            clock.record(clock::CounterFamily::Engine, copied);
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
    pub(crate) fn set_raise(&mut self, rule: policy::Raise) {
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

    pub(crate) fn crossover_snapshot(&self) -> crate::session::basis::crossover::CrossoverSnapshot {
        self.basis.crossover_snapshot()
    }

    pub(crate) fn restore_crossover(
        &mut self,
        snapshot: &crate::session::basis::crossover::CrossoverSnapshot,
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

    pub(crate) fn vertex_confirmation(&self) -> solve::solution::VertexConfirmation {
        self.session.vertex_confirmation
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
        self.session.vertex_confirmation = solve::solution::VertexConfirmation::Confirmed;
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
        clock: &mut clock::DetClock,
    ) -> Result<StartOutcome, crate::session::InvariantError> {
        self.settle_copied(clock);
        if cancelled(cancel) {
            return Ok(StartOutcome::Cancelled);
        }
        let _ = self.step.budget.poll_clock(clock);
        if clock.is_frame_expired() {
            return Ok(StartOutcome::Budget);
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
            self.flush_touched_to_clock(clock);
            let _ = self.step.budget.poll_clock(clock);
            if clock.is_frame_expired() {
                self.basis.distrust();
                return Ok(StartOutcome::Budget);
            }
        }
        if self.step.recovery.blocked() || self.step.recovery.forbidden() {
            self.basis.clear_shortlist();
        }
        self.step.recovery.begin(state.partition());

        let check = self.basis.trust().check();
        let tolerance = tolerances.numerical.feasibility.dual;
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
            // The reprice's passes are recorded here, at the work, not with the pivots' next.
            self.flush_touched_to_clock(clock);
            let _ = self.step.budget.poll_clock(clock);
            if clock.is_frame_expired() {
                self.basis.distrust();
                return Ok(StartOutcome::Budget);
            }
        }
        match check {
            trust::Check::Guarded => self.step.perturbation.defer(),
            trust::Check::Every => {
                let pass = self
                    .step
                    .perturbation
                    .apply(state, scaling, tolerances.perturbation)?;
                if pass.count() > 0 {
                    clock.record(clock::CounterFamily::Engine, pass.count());
                    state.lose_moved();
                }
                counters.passed(pass);
                let _ = self.step.budget.poll_clock(clock);
                if clock.is_frame_expired() {
                    self.basis.distrust();
                    return Ok(StartOutcome::Budget);
                }
            }
        }

        if !priced && !fresh_objective {
            let pass =
                state
                    .price()
                    .ensure_feasible(state.partition(), state.domain(), tolerance)?;
            if pass.count() > 0 {
                clock.record(clock::CounterFamily::Engine, pass.count());
            }
            counters.passed(pass);
            let _ = self.step.budget.poll_clock(clock);
            if clock.is_frame_expired() {
                self.basis.distrust();
                return Ok(StartOutcome::Budget);
            }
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
        self.flush_touched_to_clock(clock);
        let _ = self.step.budget.poll_clock(clock);
        if clock.is_frame_expired() {
            self.basis.distrust();
            return Ok(StartOutcome::Budget);
        }
        Ok(StartOutcome::Started)
    }

    // A snapshot's basis, on the factor it needs; the work is owed to the next solve.
    pub(crate) fn load(
        &mut self,
        state: &mut state::State,
        scaling: &scale::Scaling,
        counters: &mut counter::Counters,
        carried: Option<&crate::session::basis::Carried>,
    ) -> Result<(), crate::session::InvariantError> {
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
    ) -> Result<(), crate::session::InvariantError> {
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
    ) -> Result<(), crate::session::InvariantError> {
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
    ) -> Result<(), crate::session::InvariantError> {
        self.basis.distrust();
        if self.basis.inverse().status() == inverse::Status::Unfactored {
            return Ok(());
        }

        self.basis.reprice(state, scaling)?;
        self.basis.priced();
        Ok(())
    }

    fn take_clock_work_deltas(&mut self) -> counter::ClockWorkDeltas {
        let mut deltas = self.basis.take_clock_work_deltas();
        deltas.chuzc = self.step.ratio.take_clock_work_deltas();
        let (primal_update, dual_update) = self.telemetry.trace.take_clock_work_deltas();
        deltas.primal_update = primal_update;
        deltas.dual_update = dual_update;
        deltas
    }

    fn drain_cycle_diagnostics(&mut self) -> counter_diag::Diagnostics {
        let mut diagnostics = counter_diag::Diagnostics::default();
        self.basis.drain_into(&mut diagnostics);
        self.step.ratio.drain_into(&mut diagnostics);
        self.telemetry.trace.drain_into(&mut diagnostics);
        self.telemetry.tally.drain_into(&mut diagnostics);
        self.telemetry.sample.drain_into(&mut diagnostics);
        self.telemetry.unscaled.drain_into(&mut diagnostics);
        diagnostics
    }

    pub(crate) fn flush_touched_to_clock(&mut self, clock: &mut clock::DetClock) {
        self.settle_copied(clock);
        let raw = self.basis.take_touched();
        let deltas = self.take_clock_work_deltas();
        self.clocked_touched.absorb(raw);
        self.clocked_work.absorb(deltas);

        let engine_ops = raw
            .solves()
            .saturating_add(raw.linear.chuzr)
            .saturating_add(raw.linear.kernel)
            .saturating_add(raw.passes.recomputed);
        if engine_ops > 0 {
            clock.record(clock::CounterFamily::Engine, engine_ops);
        }

        let factor_ops = deltas.factor_ops();
        if factor_ops > 0 {
            clock.record(clock::CounterFamily::Factorisation, factor_ops);
        }

        let update_ops = deltas.update_ops();
        if update_ops > 0 {
            clock.record(clock::CounterFamily::Update, update_ops);
        }
    }

    pub(crate) fn take_touched(&mut self) -> counter::Touched {
        let mut out = std::mem::take(&mut self.clocked_touched);
        out.absorb(self.basis.take_touched());
        out
    }

    // What the solves measured since the last call; the path digest runs on.
    pub(crate) fn take_diagnostics(&mut self) -> counter_diag::Diagnostics {
        let work = std::mem::take(&mut self.clocked_work);
        let mut diagnostics = self.drain_cycle_diagnostics();
        work.apply_to_diagnostics(&mut diagnostics);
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
        clock: &mut clock::DetClock,
    ) -> Result<iteration::Exit, crate::session::InvariantError> {
        let before = counters.pivots;
        let exit = self.pivots(state, scaling, counters, before, cancel, clock)?;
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
        clock: &mut clock::DetClock,
    ) -> Result<iteration::Exit, crate::session::InvariantError> {
        let allowance = self
            .session
            .strictness
            .allowance(self.basis.tolerances().numerical.feasibility.primal);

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

            self.flush_touched_to_clock(clock);
            if self.step.budget.poll_clock(clock) {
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
                    clock,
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
            .allowance(self.basis.tolerances().numerical.feasibility.primal);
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

/// Manage per-solve session state, strict-tolerance fallback, and objective-exponent retries separately, because isolating session lifecycle keeps the core dual simplex iteration loop focused.
///
/// # References
///
/// - I. Maros, *Computational Techniques of the Simplex Method*, Kluwer, 2003.
pub(crate) mod session {
    use std::sync::atomic::AtomicBool;

    use milp_core::clock;
    use milp_exact::value;

    use crate::bound::kernel::vertex;
    use crate::cert as certificate;
    use crate::counter::{self, diagnostics as counter_diag};
    use crate::dual::acceptance::{self, recovery, retry, unscaled};
    use crate::dual::basis::inverse;
    use crate::dual::iteration;
    use crate::factor::policy as factor_policy;
    use crate::index::Key as _;
    use crate::state::{
        self, {domain, partition},
    };
    use crate::{model, scale, slot, solve};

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
        pub(super) acceptance: acceptance::Acceptance,
        pub(super) optimum: super::Optimum,
        pub(super) strictness: Strictness,
        pub(super) vertex_confirmation: solve::solution::VertexConfirmation,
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

    // Where an optimum's exact vertex check leads.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum Settlement {
        // Pivot on from the recomputed iterate.
        Continue,
        // Settle the optimum: its vertex passed, or rests on a stand-in pushed outward.
        Settled,
        Stop(solve::Cause),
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
        ) -> Result<unscaled::Ruling, crate::session::InvariantError> {
            let tolerance = self.basis.tolerances().numerical.feasibility.dual;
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
        ) -> Result<super::StartOutcome, crate::session::InvariantError> {
            let factor = scale::Scaling::power(state.costs().exponent().saturating_sub(exponent));
            let round = if self.session.retry.exponent().is_none() {
                counter_diag::RetryRound::First
            } else {
                counter_diag::RetryRound::Subsequent
            };
            self.telemetry.retried.round(round);
            self.session.retry = self.session.retry.round(exponent);
            self.session.vertex_confirmation = solve::solution::VertexConfirmation::Confirmed;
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
            clock: &mut clock::DetClock,
        ) {
            self.flush_touched_to_clock(clock);
            let _ = self.step.budget.poll_clock(clock);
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
        ) -> Result<Option<solve::Cause>, crate::session::InvariantError> {
            let reason = factor_policy::Reason::PossiblyInfeasible;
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
        // valid vertex. A vertex that still fails while a nonbasic rests on a stand-in its reduced
        // cost pushes outward is settled: its values are spanned by 2^53 stand-ins no f64 iterate
        // resolves to the check's tolerance, and the caller certifies that basis's exact edge ray
        // or verifies it exactly. Any other failure is numerical trouble.
        pub(crate) fn unconfirmed(
            &mut self,
            model: &model::Model,
            state: &mut state::State,
            scaling: &scale::Scaling,
            counters: &mut counter::Counters,
            cancel: Option<&AtomicBool>,
        ) -> Result<Settlement, crate::session::InvariantError> {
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
                            return Ok(Settlement::Stop(solve::Cause::Cancelled));
                        };
                        self.step.budget.charge(work);
                    }
                    state.lose_moved();
                    self.basis.primal(state, scaling)?;
                    Ok(Settlement::Continue)
                }
                Strictness::Strict => {
                    let tolerance = self.basis.tolerances().numerical.feasibility.dual;
                    let retreated = Self::retreat_steering(model, state, tolerance)?;
                    if retreated == 0 {
                        let settlement = Self::settle_steered(model, state, tolerance)?;
                        if settlement == Settlement::Settled {
                            self.session.vertex_confirmation =
                                solve::solution::VertexConfirmation::SteeredSurrogate;
                        }
                        return Ok(settlement);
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
                            return Ok(Settlement::Stop(solve::Cause::Cancelled));
                        };
                        self.step.budget.charge(work);
                    }
                    state.lose_moved();
                    self.basis.primal(state, scaling)?;
                    Ok(Settlement::Continue)
                }
                Strictness::Retreated => {
                    let tolerance = self.basis.tolerances().numerical.feasibility.dual;
                    let settlement = Self::settle_steered(model, state, tolerance)?;
                    if settlement == Settlement::Settled {
                        self.session.vertex_confirmation =
                            solve::solution::VertexConfirmation::SteeredSurrogate;
                    }
                    Ok(settlement)
                }
            }
        }

        // Settles a failed vertex if some nonbasic rests on a stand-in side in force whose reduced
        // cost pushes it outward beyond the dual tolerance; otherwise it is numerical trouble.
        fn settle_steered(
            model: &model::Model,
            state: &state::State,
            dual_tolerance: f64,
        ) -> Result<Settlement, crate::session::InvariantError> {
            if model.steered() {
                for slot in 0..state.partition().vars() {
                    let var = slot::Var::from_slot(slot);
                    let steering = match model.bounds(var) {
                        Some(built) => model
                            .steering_of(var)
                            .in_force(built, state.domain().bounds(var)?),
                        None => model.steering_of(var),
                    };
                    let reduced = state.price().reduced(var)?;
                    let outward = match state.partition().status(var)? {
                        partition::Status::Lower => {
                            steering.lower.is_steering() && reduced > dual_tolerance
                        }
                        partition::Status::Upper => {
                            steering.upper.is_steering() && reduced < -dual_tolerance
                        }
                        partition::Status::Basic(_) => false,
                    };
                    if outward {
                        return Ok(Settlement::Settled);
                    }
                }
            }
            Ok(Settlement::Stop(solve::Cause::Numerical(
                solve::Trouble::Vertex,
            )))
        }

        fn retreat_steering(
            model: &model::Model,
            state: &mut state::State,
            dual_tolerance: f64,
        ) -> Result<u32, crate::session::InvariantError> {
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
}

/// Adaptive row-wise and column-wise dual PRICE.
///
/// Selects row-wise or column-wise accumulation via a uniform operation-cost model (`W_row <= W_col`),
/// preserves sparse output indexing after cancellation, and accumulates in canonical sorted `rho` row
/// order so both paths produce bit-identical results.
///
/// # References
///
/// - J. A. J. Hall, K. I. M. McKinnon (2005). Hyper-sparsity in the revised simplex method and how to exploit it. Computational Optimization and Applications 32(3):259-283.
/// - Qi Huangfu, J. A. Julian Hall (2018). Parallelizing the dual revised simplex method. Mathematical Programming Computation 10(1):119-142.
/// - Achim Koberstein (2005). The dual simplex method, techniques for a fast and stable implementation. Dissertation, Universität Paderborn.
pub(crate) mod workspace {
    use crate::dual::basis::inverse;
    use crate::index::Key as _;
    use crate::sparse::scattered;
    use crate::state::{self, partition};
    use crate::{factor, policy, scale, slot};

    // The scattered vectors one iteration solves into, allocated once per engine.
    #[derive(Clone, Debug, PartialEq)]
    pub(crate) struct Workspace {
        tableau: TableauVectors,
        basis: BasisVectors,
        rho_bits: Vec<u64>,
        priced: u64,
    }

    #[derive(Clone, Debug, PartialEq)]
    struct TableauVectors {
        rho: scattered::Scattered<slot::Row>,
        row: scattered::Scattered<slot::Var>,
        column: scattered::Scattered<slot::Position>,
        tau: scattered::Scattered<slot::Position>,
    }

    #[derive(Clone, Debug, PartialEq)]
    struct BasisVectors {
        unit: scattered::Scattered<slot::Position>,
        flip: scattered::Scattered<slot::Position>,
        rhs: scattered::Scattered<slot::Row>,
    }

    impl Workspace {
        pub(crate) fn new(scaling: &scale::Scaling) -> Workspace {
            let rows = scaling.rows();

            Workspace {
                tableau: TableauVectors {
                    rho: scattered::Scattered::new(rows),
                    row: scattered::Scattered::new(scaling.structurals().saturating_add(rows)),
                    column: scattered::Scattered::new(rows),
                    tau: scattered::Scattered::new(rows),
                },
                basis: BasisVectors {
                    unit: scattered::Scattered::new(rows),
                    flip: scattered::Scattered::new(rows),
                    rhs: scattered::Scattered::new(rows),
                },
                rho_bits: Vec::new(),
                priced: 0,
            }
        }

        pub(crate) fn empty() -> Workspace {
            Workspace {
                tableau: TableauVectors {
                    rho: scattered::Scattered::new(0),
                    row: scattered::Scattered::new(0),
                    column: scattered::Scattered::new(0),
                    tau: scattered::Scattered::new(0),
                },
                basis: BasisVectors {
                    unit: scattered::Scattered::new(0),
                    flip: scattered::Scattered::new(0),
                    rhs: scattered::Scattered::new(0),
                },
                rho_bits: Vec::new(),
                priced: 0,
            }
        }

        pub(crate) fn tableau_for(scaling: &scale::Scaling) -> Workspace {
            let mut ws = Workspace::empty();
            ws.prepare_tableau(scaling);
            ws
        }

        pub(crate) fn prepare_tableau(&mut self, scaling: &scale::Scaling) {
            let rows = scaling.rows();
            let vars = scaling.structurals().saturating_add(rows);
            self.tableau.rho.resize(rows);
            self.tableau.row.resize(vars);
            self.basis.unit.resize(rows);
            self.priced = 0;
        }

        // ρ_r = B⁻ᵀe_r.
        pub(crate) fn rho(&self) -> &scattered::Scattered<slot::Row> {
            &self.tableau.rho
        }

        // α_r = ρ_rᵀ[A −I].
        pub(crate) fn row(&self) -> &scattered::Scattered<slot::Var> {
            &self.tableau.row
        }

        pub(crate) fn row_mut(&mut self) -> &mut scattered::Scattered<slot::Var> {
            &mut self.tableau.row
        }

        // α_q = B⁻¹a_q.
        pub(crate) fn column(&self) -> &scattered::Scattered<slot::Position> {
            &self.tableau.column
        }

        // τ = B⁻¹ρ_r.
        pub(crate) fn tau(&self) -> &scattered::Scattered<slot::Position> {
            &self.tableau.tau
        }

        // B⁻¹ Σ a_j Δx_j over the flipped nonbasics.
        pub(crate) fn flip(&self) -> &scattered::Scattered<slot::Position> {
            &self.basis.flip
        }

        pub(crate) fn btran_unit(
            &mut self,
            inverse: &mut inverse::Inverse,
            position: slot::Position,
        ) -> Result<(), crate::session::InvariantError> {
            self.basis.unit.clear();
            self.basis
                .unit
                .add(position, 1.0, scattered::Mode::Sparse)?;
            inverse.btran(
                &self.basis.unit,
                &mut self.tableau.rho,
                factor::route::Purpose::Unit,
            )
        }

        // The same solve under its own running density, for reads that must not steer the pivots'.
        pub(crate) fn btran_tableau(
            &mut self,
            inverse: &mut inverse::Inverse,
            position: slot::Position,
        ) -> Result<(), crate::session::InvariantError> {
            self.basis.unit.clear();
            self.basis
                .unit
                .add(position, 1.0, scattered::Mode::Sparse)?;
            inverse.btran(
                &self.basis.unit,
                &mut self.tableau.rho,
                factor::route::Purpose::Tableau,
            )
        }

        // α_rj for the nonbasic j, the only entries the ratio test and the dual step read. A sparse
        // ρ_r is priced through its rows, the long ones through their nonbasic entries alone; a dense
        // one whose rows hold more entries than the whole matrix through the nonbasic columns instead.
        // Both add each entry's terms in row order, so they give the same bits. A logical's column is
        // −e_i, so it picks up −ρ_i.
        pub(crate) fn price(
            &mut self,
            scaling: &scale::Scaling,
            state: &state::State,
        ) -> Result<(), crate::session::InvariantError> {
            self.price_inner(scaling, state, PriceFinish::TidyDense)
        }

        // Same priced row leaving dense row-wise output untidy so the ratio test can fuse tidying with
        // breakpoint collection in a single pass.
        pub(crate) fn price_for_ratio(
            &mut self,
            scaling: &scale::Scaling,
            state: &state::State,
        ) -> Result<(), crate::session::InvariantError> {
            self.price_inner(scaling, state, PriceFinish::DeferDenseTidy)
        }

        // Same priced row with its sparse index materialized, for callers iterating `row().entries()`.
        pub(crate) fn price_indexed(
            &mut self,
            scaling: &scale::Scaling,
            state: &state::State,
        ) -> Result<(), crate::session::InvariantError> {
            self.price_inner(scaling, state, PriceFinish::TidyExact)
        }

        fn price_inner(
            &mut self,
            scaling: &scale::Scaling,
            state: &state::State,
            finish: PriceFinish,
        ) -> Result<(), crate::session::InvariantError> {
            let rho_count = self.tableau.rho.count();
            let estimated_entries: usize = self
                .tableau
                .rho
                .keys()
                .map(|row| {
                    if state.nonbasic().keeps(row) {
                        state.nonbasic().row_len(row).unwrap_or(0)
                    } else {
                        let line = u32::try_from(row.slot()).unwrap_or(u32::MAX);
                        scaling.by_row().length(line).unwrap_or(0)
                    }
                })
                .sum();
            let total_vars =
                (scaling.structurals() as usize).saturating_add(scaling.rows() as usize);
            let dense_rows = total_vars > 0 && estimated_entries.saturating_mul(2) >= total_vars;
            let sparse_chuzc_step_cost = if dense_rows {
                total_vars / 4
            } else {
                estimated_entries
            };
            let w_row = rho_count
                .saturating_add(estimated_entries)
                .saturating_add(sparse_chuzc_step_cost);

            let nb_struct = state.partition().nonbasic_structurals_slice().len();
            let total_struct = scaling.structurals() as usize;
            let nnz_active_cols = if total_struct == 0 {
                0
            } else {
                let total_nnz =
                    u128::from(u64::try_from(scaling.by_column().nonzeros()).unwrap_or(u64::MAX));
                let nb_u128 = u128::from(u64::try_from(nb_struct).unwrap_or(u64::MAX));
                let struct_u128 = u128::from(u64::try_from(total_struct).unwrap_or(u64::MAX));
                usize::try_from(total_nnz.saturating_mul(nb_u128) / struct_u128)
                    .unwrap_or(usize::MAX)
            };
            let w_col = nb_struct
                .saturating_add(nnz_active_cols)
                .saturating_add(rho_count);
            let by_rows = w_row <= w_col;

            self.tableau.row.clear();
            if by_rows {
                self.price_rows(scaling, state, dense_rows)?;
                match finish {
                    PriceFinish::TidyExact => self.tableau.row.tidy(),
                    PriceFinish::TidyDense => self.tableau.row.tidy_dense(),
                    PriceFinish::DeferDenseTidy if !self.tableau.row.is_dense_dirty() => {
                        self.tableau.row.tidy_dense()
                    }
                    PriceFinish::DeferDenseTidy => {}
                }
            } else {
                let output = match finish {
                    PriceFinish::TidyExact => ColumnOutput::Ordered,
                    PriceFinish::TidyDense | PriceFinish::DeferDenseTidy => ColumnOutput::Listed,
                };
                self.price_columns(scaling, state.partition(), output)?;
            }
            Ok(())
        }

        pub(crate) fn take_priced(&mut self) -> u64 {
            std::mem::take(&mut self.priced)
        }

        pub(crate) fn priced_total(&self) -> u64 {
            self.priced
        }

        // Keeps the partially transformed spike for the factor update that follows the pivot.
        pub(crate) fn ftran_entering(
            &mut self,
            inverse: &mut inverse::Inverse,
            scaling: &scale::Scaling,
            entering: slot::Var,
        ) -> Result<(), crate::session::InvariantError> {
            self.basis.rhs.clear();
            scaling.add_column(entering, 1.0, &mut self.basis.rhs)?;
            self.basis.rhs.tidy();
            inverse.ftran(
                &self.basis.rhs,
                &mut self.tableau.column,
                factor::route::Purpose::Entering,
            )
        }

        pub(crate) fn ftran_tau(
            &mut self,
            inverse: &mut inverse::Inverse,
        ) -> Result<(), crate::session::InvariantError> {
            inverse.ftran(
                &self.tableau.rho,
                &mut self.tableau.tau,
                factor::route::Purpose::Edge,
            )
        }

        // B⁻¹ Σ a_j Δx_j over the net-moved nonbasics the state recorded since x_B was last in line,
        // into the flips' column.
        pub(crate) fn ftran_moved(
            &mut self,
            inverse: &mut inverse::Inverse,
            scaling: &scale::Scaling,
            state: &state::State,
        ) -> Result<(), crate::session::InvariantError> {
            self.basis.rhs.clear();
            for (var, delta) in state.moved().nonbasics() {
                if delta != 0.0 {
                    scaling.add_column(var, delta, &mut self.basis.rhs)?;
                }
            }
            self.basis.rhs.tidy();

            self.basis.flip.clear();
            if self.basis.rhs.count() == 0 {
                return Ok(());
            }
            inverse.ftran(
                &self.basis.rhs,
                &mut self.basis.flip,
                factor::route::Purpose::Moved,
            )
        }

        // One solve for every flip, taken before the flips change any status.
        pub(crate) fn ftran_flips(
            &mut self,
            inverse: &mut inverse::Inverse,
            scaling: &scale::Scaling,
            state: &state::State,
            flips: &[slot::Var],
        ) -> Result<(), crate::session::InvariantError> {
            self.basis.rhs.clear();
            for &var in flips {
                scaling.add_column(var, state.flip_delta(var)?, &mut self.basis.rhs)?;
            }
            self.basis.rhs.tidy();

            self.basis.flip.clear();
            if self.basis.rhs.count() == 0 {
                return Ok(());
            }
            inverse.ftran(
                &self.basis.rhs,
                &mut self.basis.flip,
                factor::route::Purpose::Moved,
            )
        }

        fn price_rows(
            &mut self,
            scaling: &scale::Scaling,
            state: &state::State,
            dense: bool,
        ) -> Result<(), crate::session::InvariantError> {
            let missing = crate::session::InvariantError {
                at: "workspace::price_rows",
            };
            debug_assert!(self.tableau.rho.pattern() == scattered::Pattern::Tidy);
            debug_assert!(
                self.tableau
                    .rho
                    .keys_slice()
                    .windows(2)
                    .all(|w| w.first() < w.get(1))
            );
            let partition = state.partition();
            let total_vars =
                (scaling.structurals() as usize).saturating_add(scaling.rows() as usize);
            let mut priced = 0_u64;

            if dense {
                self.tableau.row.set_lost();
                let row_values = self.tableau.row.values_mut();
                if row_values.len() < total_vars {
                    return Err(missing);
                }
                for (row, rho) in self.tableau.rho.entries() {
                    if state.nonbasic().keeps(row) {
                        #[cfg(debug_assertions)]
                        if !state.nonbasic().agrees(row, scaling.by_row(), partition)? {
                            return Err(crate::session::InvariantError {
                                at: "workspace::price_rows: the nonbasic rows left the partition",
                            });
                        }
                        let (vars, values) = state.nonbasic().row_slices(row).ok_or(missing)?;
                        priced += vars.len() as u64;
                        for (&var, &value) in vars.iter().zip(values) {
                            if let Some(target) = row_values.get_mut(var.slot()) {
                                *target += rho * value;
                            }
                        }
                    } else {
                        let line = u32::try_from(row.slot()).map_err(|_| missing)?;
                        let (vars, values) = scaling.by_row().line_slices(line).ok_or(missing)?;
                        priced += vars.len() as u64;
                        for (&var, &value) in vars.iter().zip(values) {
                            if let Some(target) = row_values.get_mut(var.slot()) {
                                *target += rho * value;
                            }
                        }
                    }

                    priced += 1;
                    let logical = scaling.logical_of(row).ok_or(missing)?;
                    if let Some(target) = row_values.get_mut(logical.slot()) {
                        *target -= rho;
                    }
                }
                let basics = partition.basic_slice();
                priced += basics.len() as u64;
                for &basic in basics {
                    if let Some(target) = row_values.get_mut(basic.slot()) {
                        *target = 0.0;
                    }
                }
            } else {
                let sides = partition.side_slice();
                for (row, rho) in self.tableau.rho.entries() {
                    if state.nonbasic().keeps(row) {
                        #[cfg(debug_assertions)]
                        if !state.nonbasic().agrees(row, scaling.by_row(), partition)? {
                            return Err(crate::session::InvariantError {
                                at: "workspace::price_rows: the nonbasic rows left the partition",
                            });
                        }
                        let (vars, values) = state.nonbasic().row_slices(row).ok_or(missing)?;
                        priced += vars.len() as u64;
                        self.tableau.row.add_scaled_slice(vars, values, rho)?;
                    } else {
                        let line = u32::try_from(row.slot()).map_err(|_| missing)?;
                        let (vars, values) = scaling.by_row().line_slices(line).ok_or(missing)?;
                        priced += vars.len() as u64;
                        let (row_values, row_member, row_index) =
                            self.tableau.row.sparse_parts_mut();
                        for (&var, &value) in vars.iter().zip(values) {
                            let slot = var.slot();
                            if *sides.get(slot).ok_or(missing)? != 0 {
                                let target = row_values.get_mut(slot).ok_or(missing)?;
                                let bit = u32::try_from(slot).unwrap_or(u32::MAX);
                                if row_member.insert(bit) {
                                    row_index.push(var);
                                }
                                *target += rho * value;
                            }
                        }
                    }

                    priced += 1;
                    let logical = scaling.logical_of(row).ok_or(missing)?;
                    if *sides.get(logical.slot()).ok_or(missing)? != 0 {
                        self.tableau.row.add_sparse(logical, -rho)?;
                    }
                }
            }
            self.priced += priced;
            Ok(())
        }

        fn price_columns(
            &mut self,
            scaling: &scale::Scaling,
            partition: &partition::Partition,
            output: ColumnOutput,
        ) -> Result<(), crate::session::InvariantError> {
            let missing = crate::session::InvariantError {
                at: "workspace::price_columns",
            };
            let structurals = scaling.structurals() as usize;
            let total_vars = structurals.saturating_add(scaling.rows() as usize);
            let rho_values = self.tableau.rho.values();
            let sides = partition.side_slice();
            let by_col = scaling.by_column();
            if sides.len() < total_vars {
                return Err(missing);
            }

            let mut priced = 0_u64;
            let use_rho_bits =
                self.tableau.rho.count().saturating_mul(4) <= scaling.rows() as usize;
            if use_rho_bits {
                let words = (scaling.rows() as usize).div_ceil(64);
                self.rho_bits.resize(words, 0);
                self.rho_bits.fill(0);
                for (row, _) in self.tableau.rho.entries() {
                    let slot = row.slot();
                    if let Some(word) = self.rho_bits.get_mut(slot >> 6) {
                        *word |= 1_u64 << (slot & 63);
                    }
                }
            }
            let (row_values, row_index) = self.tableau.row.listed_parts_mut();
            if row_values.len() < total_vars {
                return Err(missing);
            }
            let rho_bits = &self.rho_bits;
            for &var in partition.nonbasic_structurals_slice() {
                priced += 1;
                let column = u32::try_from(var.slot()).map_err(|_| missing)?;
                let (rows, values) = by_col.line_slices(column).ok_or(missing)?;
                priced += rows.len() as u64;
                let mut sum = 0.0;
                let mut hit = false;
                if use_rho_bits {
                    for (&row, &value) in rows.iter().zip(values) {
                        let slot = row.slot();
                        let active = rho_bits
                            .get(slot >> 6)
                            .is_some_and(|&w| ((w >> (slot & 63)) & 1) != 0);
                        if active
                            && let Some(&rho) = rho_values.get(slot)
                            && rho != 0.0
                        {
                            sum += rho * value;
                            hit = true;
                        }
                    }
                } else {
                    for (&row, &value) in rows.iter().zip(values) {
                        if let Some(&rho) = rho_values.get(row.slot())
                            && rho != 0.0
                        {
                            sum += rho * value;
                            hit = true;
                        }
                    }
                }
                if hit && (sum.abs() >= policy::ZERO || sum.is_nan()) {
                    *row_values.get_mut(var.slot()).ok_or(missing)? = sum;
                    row_index.push(var);
                }
            }

            for (row, rho) in self.tableau.rho.entries() {
                priced += 1;
                let logical = scaling.logical_of(row).ok_or(missing)?;
                let slot = logical.slot();
                if sides.get(slot).copied().unwrap_or(0) != 0 {
                    let val = -rho;
                    if val.abs() >= policy::ZERO || val.is_nan() {
                        *row_values.get_mut(slot).ok_or(missing)? = val;
                        row_index.push(logical);
                    }
                }
            }
            self.tableau.row.sort_listed();
            if matches!(output, ColumnOutput::Ordered) {
                self.tableau.row.promote_listed_to_exact();
            }
            self.priced += priced;
            Ok(())
        }
    }

    #[derive(Clone, Copy)]
    enum ColumnOutput {
        Listed,
        Ordered,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum PriceFinish {
        TidyExact,
        TidyDense,
        DeferDenseTidy,
    }

    #[cfg(test)]
    mod tests {
        use crate::dual::workspace;
        use crate::index::Key as _;
        use crate::model::{builder, fixture, row};
        use crate::scale;
        use crate::slot;
        use crate::sparse::scattered;
        use crate::state;

        #[test]
        fn price_rows_and_columns_match_bitwise_across_aspect_ratios_and_recover_sparse() {
            for (rows, aspect) in [(8_u32, 1_u32), (40, 4), (200, 16), (40, 64)] {
                let cols = rows * aspect;
                let mut b = builder::Builder::new();
                let vars: Vec<_> = (0..cols)
                    .map(|_| b.column(fixture::bounds(0, 10)).unwrap())
                    .collect();
                for r in 0..rows {
                    let c0 = *vars.get((r as usize) % (cols as usize)).unwrap();
                    let c1 = *vars.get(((r as usize) * 3 + 1) % (cols as usize)).unwrap();
                    let mut terms = vec![(c0, 3)];
                    if c1 != c0 {
                        terms.push((c1, -2));
                    }
                    // Add cancelling pair across rows 0 and 1 to test post-cancellation sparsity.
                    if r == 0 || r == 1 {
                        let sign = if r == 0 { 1 } else { -1 };
                        for &v in vars.iter().take((cols as usize).min(rows as usize * 4)) {
                            if v != c0 && v != c1 {
                                terms.push((v, sign));
                            }
                        }
                    }
                    terms.sort_unstable_by_key(|&(v, _)| v);
                    terms.dedup_by(|a, b| {
                        if a.0 == b.0 {
                            b.1 += a.1;
                            true
                        } else {
                            false
                        }
                    });
                    terms.retain(|&(_, coeff)| coeff != 0);
                    b.row(fixture::terms(terms), row::Range::AtMost(100))
                        .unwrap();
                }
                let (b, _) = b
                    .objective(fixture::terms([(*vars.first().unwrap(), 1)]))
                    .unwrap();
                let model = b.build();
                let scaling = scale::Scaling::new(&model);
                // Exercise `crash` so structural columns are placed in the basis and skipped by
                // `nonbasic_structurals_slice`.
                let st = state::State::crash(&model, &scaling);

                let mut ws_row = workspace::Workspace::new(&scaling);
                let mut ws_col = workspace::Workspace::new(&scaling);
                // Populate rho with cancelling rows 0 and 1 (same weight 1.5).
                ws_row
                    .tableau
                    .rho
                    .add(slot::Row::from_slot(0), 1.5, scattered::Mode::Sparse)
                    .unwrap();
                ws_row
                    .tableau
                    .rho
                    .add(slot::Row::from_slot(1), 1.5, scattered::Mode::Sparse)
                    .unwrap();
                ws_row.tableau.rho.tidy();
                ws_col.tableau.rho = ws_row.tableau.rho.clone();

                ws_row.price(&scaling, &st).unwrap();
                ws_col
                    .price_columns(&scaling, st.partition(), workspace::ColumnOutput::Listed)
                    .unwrap();

                let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                assert_eq!(
                    bits(ws_row.row().values()),
                    bits(ws_col.row().values()),
                    "rows={rows} aspect={aspect}"
                );
                assert_eq!(
                    ws_row.row().keys_slice(),
                    ws_col.row().keys_slice(),
                    "keys mismatch rows={rows} aspect={aspect}"
                );
                // After cancellation, sparse output tracking must remain intact (not Index::Lost).
                assert_ne!(ws_row.row().tracking(), scattered::Index::Lost);
                // Sparse row-wise pricing on wide matrices must still beat full-matrix column work.
                assert!(
                    ws_row.priced_total()
                        <= (u64::from(cols) + scaling.by_column().nonzeros() as u64)
                );
            }
        }
    }
}

/// Test degenerate pivots against an objective anchored once and advanced by each pivot's gain, measure weight error at hash-picked positions so sampling is unbiased, and hold carried iterates in debug builds to a from-scratch audit.
pub(crate) mod trace {
    use crate::counter::{self, diagnostics as counter_diag};
    #[cfg(test)]
    use crate::dual::basis::fault;
    use crate::dual::basis::inverse;
    #[cfg(any(test, debug_assertions))]
    use crate::dual::basis::recompute;
    use crate::factor::route;
    #[cfg(any(test, debug_assertions))]
    use crate::index;
    use crate::index::Key as _;
    use crate::policy;
    #[cfg(any(test, debug_assertions))]
    use crate::scale;
    use crate::slot;
    use crate::sparse::scattered;
    use crate::state::{self, partition};

    // Diagnostics of the pivots themselves: the work of the x_B and d updates, a digest of the path,
    // and how many pivots barely moved the dual objective. The objective that test compares with is
    // anchored by one pass at a solve's first pivot and after any change of perturbation, and
    // advanced by each pivot's gain in between, so no pass is added per pivot. A measurement only.
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub(crate) struct Trace {
        primal_update: u64,
        dual_update: u64,
        anchor: u64,
        degenerate: u64,
        path: u64,
        reference: Option<f64>,
    }

    impl Trace {
        pub(crate) fn new() -> Trace {
            Trace {
                primal_update: 0,
                dual_update: 0,
                anchor: 0,
                degenerate: 0,
                path: 0xcbf2_9ce4_8422_2325,
                reference: None,
            }
        }

        pub(crate) fn reference_abs(&self) -> f64 {
            self.reference.map_or(0.0, f64::abs)
        }

        // A new solve, or new working costs: the next pivot anchors again.
        pub(crate) fn rebase(&mut self) {
            self.reference = None;
        }

        pub(crate) fn updated(&mut self, primal: usize, dual: usize) {
            let count = |entries: usize| u64::try_from(entries).unwrap_or(u64::MAX);
            self.primal_update = self.primal_update.saturating_add(count(primal));
            self.dual_update = self.dual_update.saturating_add(count(dual));
        }

        pub(crate) fn pivoted(
            &mut self,
            state: &state::State,
            (position, leaving, entering): (slot::Position, slot::Var, slot::Var),
            step: f64,
            gain: f64,
        ) -> Result<(), crate::session::InvariantError> {
            for value in [
                position.slot() as u64,
                leaving.slot() as u64,
                entering.slot() as u64,
                step.to_bits(),
            ] {
                self.path = partition::SplitMix::mix(self.path ^ value);
            }

            let reference = match self.reference {
                Some(reference) => reference,
                None => {
                    let (objective, pass) = state.working_objective()?;
                    self.anchor = self.anchor.saturating_add(pass.count());
                    objective
                }
            };
            if gain <= policy::DEGENERATE_GAIN * (1.0 + reference.abs()) {
                self.degenerate = self.degenerate.saturating_add(1);
            }
            self.reference = Some(reference + gain);
            Ok(())
        }

        pub(crate) fn take_clock_work_deltas(&mut self) -> (u64, u64) {
            (
                std::mem::take(&mut self.primal_update),
                std::mem::take(&mut self.dual_update),
            )
        }

        // The path digest runs on; the counts start again.
        pub(crate) fn drain_into(&mut self, diagnostics: &mut counter_diag::Diagnostics) {
            let add = |total: &mut u64, part: u64| *total = total.saturating_add(part);
            add(&mut diagnostics.algebra.primal_update, self.primal_update);
            add(&mut diagnostics.algebra.dual_update, self.dual_update);
            add(&mut diagnostics.algebra.anchor, self.anchor);
            add(&mut diagnostics.algebra.degenerate_pivots, self.degenerate);
            diagnostics.trace.path = self.path;
            *self = Trace {
                path: self.path,
                reference: self.reference,
                ..Trace::new()
            };
        }
    }

    // The unbiased weight-error sample: with the sample on, every few pivots the exact weights
    // ‖e_pᵀB⁻¹‖² of a few positions a fixed hash picks, against the weights carried there. CHUZR's
    // own leaving rows favour rows whose weight is too small, so their errors alone are biased. The
    // solves go into vectors of the sample's own, under a purpose of their own, so nothing the
    // pivots read or route by moves; their work is diagnostic, and nothing is charged to the budget.
    #[derive(Clone, Debug, PartialEq)]
    pub(crate) struct Sample {
        vectors: Option<SampleVectors>,
        sampling: policy::Sampling,
        rows: u32,
        sampled: u64,
        summed: u64,
        error: counter::Histogram,
    }

    impl Sample {
        pub(crate) fn new(rows: u32, sampling: policy::Sampling) -> Sample {
            Sample {
                vectors: sampling.interval().map(|_| SampleVectors {
                    unit: scattered::Scattered::new(rows),
                    rho: scattered::Scattered::new(rows),
                }),
                sampling,
                rows,
                sampled: 0,
                summed: 0,
                error: counter::Histogram::default(),
            }
        }

        pub(crate) fn grow(&mut self, rows: u32) {
            *self = Sample {
                sampled: self.sampled,
                summed: self.summed,
                error: self.error,
                ..Sample::new(rows, self.sampling)
            };
        }

        // After pivot number `pivots`, on a factored basis.
        pub(crate) fn measure(
            &mut self,
            inverse: &mut inverse::Inverse,
            weights: &[f64],
            pivots: u64,
        ) -> Result<(), crate::session::InvariantError> {
            let (Some(vectors), Some(interval)) = (&mut self.vectors, self.sampling.interval())
            else {
                return Ok(());
            };
            if self.rows == 0 || !pivots.is_multiple_of(interval) {
                return Ok(());
            }

            for draw in 0..policy::SAMPLE_POSITIONS {
                let hash = partition::SplitMix::mix(policy::SAMPLE_SEED ^ pivots ^ draw);
                let slot = u32::try_from(hash % u64::from(self.rows)).unwrap_or(0);
                let position = slot::Position::from_slot(slot);

                vectors.unit.clear();
                vectors.unit.add(position, 1.0, scattered::Mode::Sparse)?;
                inverse.btran(&vectors.unit, &mut vectors.rho, route::Purpose::Sample)?;
                let exact = vectors
                    .rho
                    .entries()
                    .map(|(_, value)| value * value)
                    .sum::<f64>();
                let carried = weights.get(position.slot()).copied().ok_or(
                    crate::session::InvariantError {
                        at: "sample::measure",
                    },
                )?;

                self.sampled = self.sampled.saturating_add(1);
                self.summed = self
                    .summed
                    .saturating_add(u64::try_from(vectors.rho.count()).unwrap_or(u64::MAX));
                self.error.record((carried - exact).abs() / exact);
            }
            Ok(())
        }

        pub(crate) fn drain_into(&mut self, diagnostics: &mut counter_diag::Diagnostics) {
            diagnostics.search.sampled = diagnostics.search.sampled.saturating_add(self.sampled);
            diagnostics.search.sample = diagnostics.search.sample.saturating_add(self.summed);
            diagnostics.trace.sample_error.absorb(&self.error);
            self.sampled = 0;
            self.summed = 0;
            self.error = counter::Histogram::default();
        }
    }

    // Debug builds hold every iterate trusted without recomputing to a recomputation of their own:
    // x_B to a from-scratch solve and d to a fresh y, both within the feasibility tolerances
    // relative to their size, and x and y to the residual checks a rebuild runs. Its solves leave no
    // trace in the work counters or the route averages, so debug and release count the same work.
    #[cfg(any(test, debug_assertions))]
    #[derive(Clone, Debug, PartialEq)]
    pub(crate) struct Audit {
        rows: scattered::Scattered<slot::Row>,
        solved: scattered::Scattered<slot::Position>,
        positions: scattered::Scattered<slot::Position>,
        duals: scattered::Scattered<slot::Row>,
    }

    #[cfg(any(test, debug_assertions))]
    impl Audit {
        pub(crate) fn new(rows: u32) -> Audit {
            Audit {
                rows: scattered::Scattered::new(rows),
                solved: scattered::Scattered::new(rows),
                positions: scattered::Scattered::new(rows),
                duals: scattered::Scattered::new(rows),
            }
        }

        pub(crate) fn carried(
            &mut self,
            inverse: &mut inverse::Inverse,
            recompute: &mut recompute::Recompute,
            scaling: &scale::Scaling,
            state: &state::State,
            tolerances: &policy::SimplexPolicy,
        ) -> Result<(), crate::session::InvariantError> {
            #[cfg(test)]
            if inverse.corruption() == fault::Corruption::Injected {
                return Ok(());
            }

            self.primal(
                inverse,
                scaling,
                state,
                tolerances.numerical.feasibility.primal,
            )?;

            let primal = recompute.unobserved(|recompute| {
                recompute.primal_residual(scaling, state, tolerances.acceptance.residual)
            })?;
            let dual = Audit::dual_residual(scaling, state, tolerances.acceptance.residual)?;
            if primal.and(dual) != recompute::Residual::Within {
                return Err(crate::session::InvariantError {
                    at: "audit::carried residual",
                });
            }

            // Costs rescaled to a lower objective exponent are 2^(activated − exponent) times larger,
            // and so is the rounding the carried d holds; on every other solve the factor is 1.
            let costs = state.costs();
            let widened = scale::Scaling::power(costs.activated().saturating_sub(costs.exponent()));
            self.duals(
                inverse,
                scaling,
                state,
                tolerances.numerical.feasibility.dual * widened,
            )
        }

        fn primal(
            &mut self,
            inverse: &mut inverse::Inverse,
            scaling: &scale::Scaling,
            state: &state::State,
            tolerance: f64,
        ) -> Result<(), crate::session::InvariantError> {
            let drifted = crate::session::InvariantError {
                at: "audit::primal",
            };

            self.rows.clear();
            let mut largest: f64 = 0.0;
            for (var, status) in state.partition().statuses() {
                if matches!(status, state::partition::Status::Basic(_)) {
                    continue;
                }
                let value = state.primal().value(var)?;
                largest = recompute::Recompute::larger(largest, value);
                if value != 0.0 {
                    scaling.add_column(var, -value, &mut self.rows)?;
                }
            }
            self.rows.tidy();
            let (rows, solved) = (&self.rows, &mut self.solved);
            inverse.unobserved(|inverse| inverse.ftran(rows, solved, route::Purpose::Primal))?;
            self.rows.clear();

            let bound = largest * scaling.largest();
            for (position, var) in state.partition().positions() {
                let fresh = self.solved.value(position).ok_or(drifted)?;
                let carried = state.primal().value(var)?;
                if recompute::Residual::of(
                    (fresh - carried).abs(),
                    tolerance * (1.0 + fresh.abs() + bound),
                ) != recompute::Residual::Within
                {
                    return Err(drifted);
                }
            }
            Ok(())
        }

        fn duals(
            &mut self,
            inverse: &mut inverse::Inverse,
            scaling: &scale::Scaling,
            state: &state::State,
            tolerance: f64,
        ) -> Result<(), crate::session::InvariantError> {
            let drifted = crate::session::InvariantError { at: "audit::duals" };

            self.positions.clear();
            let mut largest_cost: f64 = 0.0;
            for (position, var) in state.partition().positions() {
                let cost = state.costs().working(var)?;
                largest_cost = recompute::Recompute::larger(largest_cost, cost);
                if cost != 0.0 {
                    self.positions
                        .add(position, cost, scattered::Mode::Sparse)?;
                }
            }
            self.positions.tidy();
            let (positions, duals) = (&self.positions, &mut self.duals);
            inverse.unobserved(|inverse| inverse.btran(positions, duals, route::Purpose::Dual))?;
            self.positions.clear();

            let mut fresh = index::Vec::new();
            fresh.fill(state.partition().rows(), 0.0);
            for (row, value) in self.duals.entries() {
                if !value.is_finite() {
                    return Err(drifted);
                }
                *fresh.get_mut(row).ok_or(drifted)? = value;
            }
            for (var, status) in state.partition().statuses() {
                if matches!(status, state::partition::Status::Basic(_)) {
                    continue;
                }
                let cost = state.costs().working(var)?;
                let mut dot = 0.0;
                let mut abs_dot = 0.0;
                for (row, value) in scaling.entries(var)? {
                    let y = fresh.get(row).copied().ok_or(drifted)?;
                    let term = value * y;
                    dot += term;
                    abs_dot += term.abs();
                }
                let d = cost - dot;
                let carried = state.price().reduced(var)?;
                let scale = recompute::Recompute::larger(
                    recompute::Recompute::larger(largest_cost, cost),
                    abs_dot,
                );
                if recompute::Residual::of((d - carried).abs(), tolerance * (1.0 + d.abs() + scale))
                    != recompute::Residual::Within
                {
                    return Err(drifted);
                }
            }
            Ok(())
        }

        // ‖B⁻ᵀc_B − y‖ through the basics' reduced costs, which are zero in exact arithmetic,
        // against the scale of the working costs.
        fn dual_residual(
            scaling: &scale::Scaling,
            state: &state::State,
            tolerance: f64,
        ) -> Result<recompute::Residual, crate::session::InvariantError> {
            let mut residual: f64 = 0.0;
            let mut largest: f64 = 0.0;

            for (_, var) in state.partition().positions() {
                let cost = state.costs().working(var)?;
                largest = recompute::Recompute::larger(largest, cost);
                residual = recompute::Recompute::larger(
                    residual,
                    cost - scaling.dot(var, state.price().y())?,
                );
            }
            Ok(recompute::Residual::of(
                residual,
                tolerance * (1.0 + largest),
            ))
        }
    }

    // Scratch vectors reserved for unbiased exact-weight sampling.
    #[derive(Clone, Debug, PartialEq)]
    struct SampleVectors {
        unit: scattered::Scattered<slot::Position>,
        rho: scattered::Scattered<slot::Row>,
    }

    #[cfg(test)]
    mod tests {
        use std::sync::Arc;

        use crate::dual::basis::inverse;
        use crate::dual::basis::recompute;
        use crate::index::Key as _;
        use crate::model::{
            row, {builder, fixture},
        };
        use crate::policy;
        use crate::sparse::scattered;
        use crate::{bound, slot, solve};

        // ±2^40 coefficients cancelling down to O(1) leave O(2^40 * eps) rounding difference between
        // a carried iterate and a fresh solve: Audit::carried must allow for the cancelled magnitude
        // in both primal and dual checks rather than failing against the small post-cancellation O(1)
        // residual alone.
        #[test]
        fn carried_audit_allows_cancellation_from_large_coefficients_and_costs() {
            let big = 1_i64 << 40;
            let a_x = 7_i64 << 20;
            let mut build = builder::Builder::new();
            let x = build.column(fixture::bounds(0, 10)).unwrap();
            let y = build.column(fixture::bounds(0, 2)).unwrap();
            let z = build.column(fixture::bounds(0, 2)).unwrap();
            let w = build.column(fixture::bounds(0, 10)).unwrap();
            let u = build.column(fixture::bounds(0, 2)).unwrap();
            build
                .row(
                    fixture::terms([(x, a_x), (y, big), (z, -big + 3)]),
                    row::Range::Equal(a_x + 3),
                )
                .unwrap();
            build
                .row(fixture::terms([(w, 7), (u, 7)]), row::Range::Equal(21))
                .unwrap();
            let (build, _) = build
                .objective(fixture::terms([
                    (x, 1_i64 << 20),
                    (y, big),
                    (z, big),
                    (w, big),
                    (u, big - (1_i64 << 24)),
                ]))
                .unwrap();
            let model = Arc::new(build.build());

            let mut engine =
                crate::session::Session::new(Arc::clone(&model), policy::SimplexPolicy::default());
            let request = solve::Request {
                budget: solve::Budget::new(solve::Pivots::new(1_000)),
                cutoff: None,
                bound: solve::Bound::Each,
            };
            assert!(matches!(
                engine.solve(request).unwrap(),
                solve::Outcome::Optimal(_)
            ));

            let _ = engine.tighten(y, bound::Side::Lower, 1).unwrap();
            let _ = engine.tighten(z, bound::Side::Lower, 1).unwrap();
            let before = engine.counters();
            assert!(matches!(
                engine.solve(request).unwrap(),
                solve::Outcome::Optimal(_)
            ));
            assert!(
                engine.counters().search.carried_acceptances > before.search.carried_acceptances
            );

            // Now verify Audit::carried directly when carried x_B and carried d differ from fresh by
            // the exact O(2^40 * eps) rounding that separate ±2^40 updates produce.
            let scaling = engine.scaling();
            let mut state = engine.state().clone();
            let mut inverse = inverse::Inverse::new(
                scaling,
                policy::SimplexPolicy {
                    hypersparsity: policy::Hypersparsity::Off,
                    ..policy::SimplexPolicy::default()
                },
            );
            inverse.refactor(&mut state, scaling, None).unwrap();
            let mut recompute = recompute::Recompute::new(scaling.rows());
            let tolerances = policy::SimplexPolicy::default();
            recompute
                .check(&mut inverse, scaling, &mut state, &tolerances)
                .unwrap();

            let x_var = slot::Var::from_slot(0);
            let u_var = slot::Var::from_slot(4);
            let pos = match state.partition().status(x_var).unwrap() {
                crate::state::partition::Status::Basic(pos) => pos,
                other => panic!("expected x basic, got {other:?}"),
            };
            let fresh_x = state.primal().value(x_var).unwrap();
            let fresh_u_d = state.price().reduced(u_var).unwrap();
            // Both drifts exceed unscaled `tolerance * (1 + |value|)` (≈ 2e-7 for x and 1.02e-7 for
            // d_u) while staying within the cancellation-scaled bounds (≈ 2.69e-4 for x via
            // `largest * scaling.largest() = 5.25 * 512`, and ≈ 1.025e-4 for d_u via `scale = 1024`).
            let primal_drift = 5e-5;
            let dual_drift = 2e-5;
            let load_x = |state: &mut crate::state::State, delta: f64| {
                let mut drifted_x = scattered::Scattered::new(scaling.rows());
                for (position, var) in state.partition().positions() {
                    let value = if position == pos {
                        fresh_x + delta
                    } else {
                        state.primal().value(var).unwrap()
                    };
                    drifted_x
                        .add(position, value, scattered::Mode::Sparse)
                        .unwrap();
                }
                state.load_basics(&drifted_x).unwrap();
            };
            load_x(&mut state, primal_drift);
            state.set_reduced(u_var, fresh_u_d + dual_drift).unwrap();

            let mut audit = super::Audit::new(scaling.rows());
            audit
                .carried(&mut inverse, &mut recompute, scaling, &state, &tolerances)
                .unwrap();

            // Drift past the dual cancellation bound (1.025e-4) must still be rejected even when
            // smaller than |d_u| = 0.015625.
            state.set_reduced(u_var, fresh_u_d + 5e-4).unwrap();
            assert_eq!(
                audit.carried(&mut inverse, &mut recompute, scaling, &state, &tolerances),
                Err(crate::session::InvariantError { at: "audit::duals" })
            );

            // Drift past the primal cancellation bound (2.69e-4) must still be rejected.
            state.set_reduced(u_var, fresh_u_d).unwrap();
            load_x(&mut state, 1e-3);
            assert_eq!(
                audit.carried(&mut inverse, &mut recompute, scaling, &state, &tolerances),
                Err(crate::session::InvariantError {
                    at: "audit::primal"
                })
            );
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use milp_core::clock;

    use crate::dual;
    use crate::dual::acceptance::{perturbation, recovery};
    use crate::dual::iteration;
    use crate::dual::iteration::pivot;
    use crate::dual::ratio;
    use crate::index::Key as _;
    use crate::model::{
        column, row, {builder, fixture},
    };
    use crate::policy;
    use crate::sparse::scattered;
    use crate::state::{self, partition};
    use crate::{counter, scale, slot};

    // One row x1 + x2 + x3 in [2, 3] over unit boxes, with costs 1, 2, 3, on the slack basis.
    pub(super) fn covering() -> (state::State, scale::Scaling) {
        covering_at_least(2)
    }

    fn covering_at_least(lower: i64) -> (state::State, scale::Scaling) {
        let mut builder = builder::Builder::new();
        let columns: Vec<_> = (0..3)
            .map(|_| builder.column(fixture::bounds(0, 1)).unwrap())
            .collect();
        builder
            .row(
                fixture::terms(columns.iter().map(|&column| (column, 1))),
                fixture::between(lower, 3),
            )
            .unwrap();
        let (builder, _) = builder
            .objective(fixture::terms(
                columns
                    .iter()
                    .zip(1..)
                    .map(|(&column, cost)| (column, cost)),
            ))
            .unwrap();
        let model = builder.build();
        let scaling = scale::Scaling::new(&model);
        let mut state = state::State::slack(&model, &scaling);
        reduced(&mut state, [1.0, 2.0, 3.0, 0.0]);

        (state, scaling)
    }

    pub(super) fn reduced(state: &mut state::State, values: [f64; 4]) {
        for (slot, value) in (0..).zip(values) {
            state
                .set_reduced(slot::Var::from_slot(slot), value)
                .unwrap();
        }
    }

    // ρ_r = B⁻ᵀe_r = −e_r on the slack basis, so the pivot row is −1 on every structural.
    fn pivot_row() -> scattered::Scattered<slot::Var> {
        let mut row = scattered::Scattered::new(4);
        for slot in 0..3 {
            row.add(slot::Var::from_slot(slot), -1.0, scattered::Mode::Sparse)
                .unwrap();
        }
        row
    }

    fn limits_of(attempt: recovery::Attempt, pivot: f64) -> ratio::Limits {
        let feasibility = policy::Feasibility {
            primal: policy::Feasibility::default().primal,
            dual: policy::DUAL_FEASIBILITY,
        };
        ratio::Limits::of(attempt, pivot, &feasibility, ratio::Relaxation::Harris)
    }

    fn limits() -> ratio::Limits {
        limits_of(recovery::Attempt::First, 1e-9)
    }

    #[test]
    fn the_ratio_test_flips_through_breakpoints_until_the_slope_turns() {
        let (state, scaling) = covering();
        let mut ratio = ratio::Ratio::default();

        let choice = ratio
            .choose(
                ratio::Request {
                    row: &pivot_row(),
                    direction: -1.0,
                    slope: 2.0,
                    limits: limits(),
                },
                &state,
                &scaling,
                |_| false,
            )
            .unwrap();

        assert_eq!(
            choice,
            ratio::Choice::Enter {
                var: slot::Var::from_slot(1),
                alpha: -1.0,
                step: 2.0
            }
        );
        assert_eq!(ratio.flips(), &[slot::Var::from_slot(0)]);
        assert_eq!(ratio.group(), &[slot::Var::from_slot(1)]);
    }

    // x1's breakpoint lies 1e-8 past x0's, inside the dual tolerance: with the relaxation the larger
    // |α| of x1 enters, without it x0 does, at its own breakpoint.
    #[test]
    fn without_the_relaxation_the_ratio_test_takes_the_first_breakpoint_as_it_is() {
        let (mut state, scaling) = covering();
        reduced(&mut state, [1.0, 2.0 * (1.0 + 1e-8), 3.0, 0.0]);
        let mut row = scattered::Scattered::new(4);
        for (slot, alpha) in (0..).zip([-1.0, -2.0, -1.0]) {
            row.add(slot::Var::from_slot(slot), alpha, scattered::Mode::Sparse)
                .unwrap();
        }
        let textbook = ratio::Limits::of(
            recovery::Attempt::First,
            1e-9,
            &policy::Feasibility {
                primal: policy::Feasibility::default().primal,
                dual: policy::DUAL_FEASIBILITY,
            },
            ratio::Relaxation::Textbook,
        );
        let mut ratio = ratio::Ratio::default();

        let relaxed = ratio
            .choose(
                ratio::Request {
                    row: &row,
                    direction: -1.0,
                    slope: 0.5,
                    limits: limits(),
                },
                &state,
                &scaling,
                |_| false,
            )
            .unwrap();
        let exact = ratio
            .choose(
                ratio::Request {
                    row: &row,
                    direction: -1.0,
                    slope: 0.5,
                    limits: textbook,
                },
                &state,
                &scaling,
                |_| false,
            )
            .unwrap();

        assert_eq!(textbook.dual(), 0.0);
        assert_eq!(
            relaxed,
            ratio::Choice::Enter {
                var: slot::Var::from_slot(1),
                alpha: -2.0,
                step: 1.0 + 1e-8
            }
        );
        assert_eq!(
            exact,
            ratio::Choice::Enter {
                var: slot::Var::from_slot(0),
                alpha: -1.0,
                step: 1.0
            }
        );
    }

    #[test]
    fn the_ratio_test_reports_a_ray_when_every_breakpoint_leaves_the_slope_positive() {
        let (state, scaling) = covering();
        let mut ratio = ratio::Ratio::default();

        let choice = ratio
            .choose(
                ratio::Request {
                    row: &pivot_row(),
                    direction: -1.0,
                    slope: 3.5,
                    limits: limits(),
                },
                &state,
                &scaling,
                |_| false,
            )
            .unwrap();

        assert_eq!(choice, ratio::Choice::Ray);
        assert!(ratio.flips().is_empty());
    }

    // Breakpoints at 1, 1.5 and 2 with |α| of 1, 2 and 1 drop the slope by 4 in all, short of 4.5.
    #[test]
    fn a_retried_row_enters_at_its_strongest_passed_group_instead_of_reporting_a_ray() {
        let (state, scaling) = covering();
        let mut ratio = ratio::Ratio::default();
        let mut row = scattered::Scattered::new(4);
        for (slot, alpha) in (0..).zip([-1.0, -1.0, -2.0]) {
            row.add(slot::Var::from_slot(slot), alpha, scattered::Mode::Sparse)
                .unwrap();
        }
        let strongest = limits_of(recovery::Attempt::Retry, 1e-9);

        let ray = ratio.choose(
            ratio::Request {
                row: &row,
                direction: -1.0,
                slope: 4.5,
                limits: limits(),
            },
            &state,
            &scaling,
            |_| false,
        );
        let choice = ratio
            .choose(
                ratio::Request {
                    row: &row,
                    direction: -1.0,
                    slope: 4.5,
                    limits: strongest,
                },
                &state,
                &scaling,
                |_| false,
            )
            .unwrap();

        assert_eq!(ray.unwrap(), ratio::Choice::Ray);
        assert_eq!(
            choice,
            ratio::Choice::Enter {
                var: slot::Var::from_slot(2),
                alpha: -2.0,
                step: 1.5
            }
        );
        assert_eq!(ratio.flips(), &[slot::Var::from_slot(0)]);
        assert_eq!(ratio.group(), &[slot::Var::from_slot(2)]);
    }

    // x2 at its upper bound has the wrong sign for this row. Excluding x0 keeps it from entering
    // but not from flipping: stepping past its breakpoint unflipped would leave it dual infeasible.
    #[test]
    fn an_excluded_candidate_still_flips_but_never_enters() {
        let (mut state, scaling) = covering();
        state
            .placement()
            .rest(slot::Var::from_slot(2), partition::Status::Upper)
            .unwrap();
        let excluded = |var| var == slot::Var::from_slot(0);
        let mut ratio = ratio::Ratio::default();

        let choice = ratio
            .choose(
                ratio::Request {
                    row: &pivot_row(),
                    direction: -1.0,
                    slope: 1.5,
                    limits: limits(),
                },
                &state,
                &scaling,
                excluded,
            )
            .unwrap();

        assert_eq!(
            choice,
            ratio::Choice::Enter {
                var: slot::Var::from_slot(1),
                alpha: -1.0,
                step: 2.0
            }
        );
        assert_eq!(ratio.flips(), &[slot::Var::from_slot(0)]);

        let choice = ratio
            .choose(
                ratio::Request {
                    row: &pivot_row(),
                    direction: -1.0,
                    slope: 0.5,
                    limits: limits(),
                },
                &state,
                &scaling,
                excluded,
            )
            .unwrap();

        assert_eq!(choice, ratio::Choice::Blocked);
        assert!(ratio.flips().is_empty());
    }

    // The slope left after every breakpoint is within the primal tolerance: passing them all would
    // leave the row feasible, so the step enters at the strongest passed group rather than stop.
    #[test]
    fn a_slope_left_within_rounding_enters_instead_of_reporting_a_ray() {
        let (state, scaling) = covering();
        let mut ratio = ratio::Ratio::default();

        let tie = ratio
            .choose(
                ratio::Request {
                    row: &pivot_row(),
                    direction: -1.0,
                    slope: 3.0 + 1e-12,
                    limits: limits(),
                },
                &state,
                &scaling,
                |_| false,
            )
            .unwrap();
        let ray = ratio
            .choose(
                ratio::Request {
                    row: &pivot_row(),
                    direction: -1.0,
                    slope: 3.0 + 1e-3,
                    limits: limits(),
                },
                &state,
                &scaling,
                |_| false,
            )
            .unwrap();

        assert_eq!(
            tie,
            ratio::Choice::Enter {
                var: slot::Var::from_slot(0),
                alpha: -1.0,
                step: 1.0
            }
        );
        assert_eq!(ray, ratio::Choice::Ray);
    }

    // x2's entry is below the pivot tolerance, so it never enters, yet the exact certificate counts
    // its |α|·(u − l): a slope it could absorb is no ray.
    #[test]
    fn a_slope_entries_below_the_pivot_tolerance_could_absorb_is_no_ray() {
        let (state, scaling) = covering();
        let mut row = scattered::Scattered::new(4);
        for (slot, alpha) in (0..).zip([-1.0, -1.0, -0.1]) {
            row.add(slot::Var::from_slot(slot), alpha, scattered::Mode::Sparse)
                .unwrap();
        }
        let limits = limits_of(recovery::Attempt::First, 0.5);
        let mut ratio = ratio::Ratio::default();

        let absorbed = ratio
            .choose(
                ratio::Request {
                    row: &row,
                    direction: -1.0,
                    slope: 2.05,
                    limits,
                },
                &state,
                &scaling,
                |_| false,
            )
            .unwrap();
        let ray = ratio
            .choose(
                ratio::Request {
                    row: &row,
                    direction: -1.0,
                    slope: 2.5,
                    limits,
                },
                &state,
                &scaling,
                |_| false,
            )
            .unwrap();

        assert!(
            matches!(absorbed, ratio::Choice::Enter { var, .. } if var != slot::Var::from_slot(2)),
            "{absorbed:?}"
        );
        assert_eq!(ray, ratio::Choice::Ray);
    }

    // Every entry is below the pivot tolerance, yet together they could absorb the slope: neither
    // a ray nor a pivot, on the first pricing of the row or on its retry.
    #[test]
    fn a_slope_only_entries_below_the_pivot_tolerance_could_absorb_asks_for_a_smaller_one() {
        let (state, scaling) = covering();
        let mut row = scattered::Scattered::new(4);
        for slot in 0..3 {
            row.add(slot::Var::from_slot(slot), -0.1, scattered::Mode::Sparse)
                .unwrap();
        }
        let mut ratio = ratio::Ratio::default();
        let mut choose = |attempt, slope| {
            ratio
                .choose(
                    ratio::Request {
                        row: &row,
                        direction: -1.0,
                        slope,
                        limits: limits_of(attempt, 0.5),
                    },
                    &state,
                    &scaling,
                    |_| false,
                )
                .unwrap()
        };

        let first = choose(recovery::Attempt::First, 0.25);
        let retry = choose(recovery::Attempt::Retry, 0.25);
        let ray = choose(recovery::Attempt::First, 0.5);

        assert_eq!(first, ratio::Choice::Hidden);
        assert_eq!(retry, ratio::Choice::Hidden);
        assert_eq!(ray, ratio::Choice::Ray);
        assert!(ratio.flips().is_empty());
    }

    #[test]
    fn harris_groups_near_ties_and_picks_the_largest_pivot() {
        let (mut state, scaling) = covering();
        reduced(
            &mut state,
            [1.0, 2.0 + 0.5 * policy::DUAL_FEASIBILITY, 3.0, 0.0],
        );
        let mut row = pivot_row();
        row.add(slot::Var::from_slot(1), -1.0, scattered::Mode::Sparse)
            .unwrap();
        let mut ratio = ratio::Ratio::default();

        let choice = ratio
            .choose(
                ratio::Request {
                    row: &row,
                    direction: -1.0,
                    slope: 0.5,
                    limits: limits(),
                },
                &state,
                &scaling,
                |_| false,
            )
            .unwrap();

        let ratio::Choice::Enter { var, alpha, .. } = choice else {
            panic!("{choice:?}");
        };
        assert_eq!((var, alpha), (slot::Var::from_slot(1), -2.0));
        assert_eq!(
            ratio.group(),
            &[slot::Var::from_slot(0), slot::Var::from_slot(1)]
        );
    }

    // Groups x1 at t = 1 with |α| = 1 and x2 at t = 2 with |α| = 0.5, then the turn at x3 at t = 3,
    // tabu. A turning group with nothing that may enter gives way to the strongest passed group: x1
    // enters, not x2, the latest, and nothing flips.
    #[test]
    fn a_turning_group_that_may_not_enter_gives_way_to_the_strongest() {
        let (mut state, scaling) = covering();
        reduced(&mut state, [1.0, 1.0, 3.0, 0.0]);
        let mut pivot_row = scattered::Scattered::new(4);
        for (slot, alpha) in [(0, -1.0), (1, -0.5), (2, -1.0)] {
            pivot_row
                .add(slot::Var::from_slot(slot), alpha, scattered::Mode::Sparse)
                .unwrap();
        }
        let mut ratio = ratio::Ratio::default();

        let choice = ratio
            .choose(
                ratio::Request {
                    row: &pivot_row,
                    direction: -1.0,
                    slope: 2.0,
                    limits: limits(),
                },
                &state,
                &scaling,
                |var| var == slot::Var::from_slot(2),
            )
            .unwrap();

        assert_eq!(
            choice,
            ratio::Choice::Enter {
                var: slot::Var::from_slot(0),
                alpha: -1.0,
                step: 1.0,
            }
        );
        assert!(ratio.flips().is_empty());
    }

    #[test]
    fn perturbing_a_dual_degenerate_basis_keeps_every_reduced_cost_feasible() {
        let (mut state, scaling) = covering();
        reduced(&mut state, [0.0, 0.0, -1.0, 0.0]);
        for slot in [1, 2] {
            state
                .placement()
                .rest(slot::Var::from_slot(slot), partition::Status::Upper)
                .unwrap();
        }
        let mut perturbation =
            perturbation::Perturbation::new(policy::Perturbation::On, policy::Raise::Objective);
        perturbation.begin();

        let _ = perturbation
            .apply(&mut state, &scaling, policy::PerturbationPolicy::default())
            .unwrap();

        let d = |slot| state.price().reduced(slot::Var::from_slot(slot)).unwrap();
        assert!(d(0) > 0.0);
        assert!(d(1) < 0.0);
        assert!(d(2) < -1.0);
        assert_eq!(d(3), 0.0);
        assert!(state.costs().altered());
    }

    // A deferred spread applied on a stall counts as applied, not as a raise, and both its pass over
    // the structurals and the working objective it rebases on are charged; from then on every pivot
    // pays a pass over every variable for the objective it watches.
    #[test]
    fn a_deferred_perturbation_applied_on_a_stall_is_charged_its_passes() {
        let (mut state, scaling) = covering();
        let all = policy::SimplexPolicy::default();
        let tolerances = all.perturbation;
        let mut tally = perturbation::Tally::default();
        let mut perturbation =
            perturbation::Perturbation::new(policy::Perturbation::On, policy::Raise::Objective);
        perturbation.begin();
        perturbation.defer();
        let mut progress = iteration::Progress::new();
        progress.begin(None);
        let mut counters = counter::Counters::default();
        let mut watch = |counters: &mut counter::Counters| {
            progress
                .watch(
                    (&mut perturbation, &mut tally),
                    &mut state,
                    &scaling,
                    counters,
                    all,
                    false,
                )
                .unwrap()
                .0
        };

        for _ in 0..tolerances.deferred_stall_pivots {
            assert_eq!(watch(&mut counters), None);
        }
        let applied = counters;
        assert_eq!(watch(&mut counters), None);

        assert_eq!(applied.search.deferred_perturbations, 1);
        assert_eq!(applied.search.perturbation_raises, 0);
        // The spread reads 3 structurals and writes 4 entries for each of the 3 it perturbs.
        assert_eq!(applied.touched.passes.recomputed, 3 + 3 * 4 + 4);
        assert_eq!(counters.touched.passes.recomputed, 3 + 3 * 4 + 4 + 4);
    }

    #[test]
    fn a_sign_disagreeing_pivot_is_rejected_and_a_loose_one_refactorises() {
        let mismatch = policy::Pivoting::default().mismatch;

        assert_eq!(mismatch.agreement(0.5, -0.5), policy::Agreement::Reject);
        assert_eq!(mismatch.agreement(0.0, 0.0), policy::Agreement::Reject);
        assert_eq!(
            mismatch.agreement(0.5, 0.5 * (1.0 + 1e-6)),
            policy::Agreement::Reject
        );
        assert_eq!(
            mismatch.agreement(0.5, 0.5 * (1.0 + 1e-8)),
            policy::Agreement::Drifting
        );
        assert_eq!(mismatch.agreement(-0.5, -0.5), policy::Agreement::Agree);
    }

    // Each row gets two attempts of its own: another row's failures never use them up.
    #[test]
    fn a_row_whose_ray_keeps_failing_is_retried_then_forbidden() {
        let (state, _) = covering();
        let mut recovery = recovery::Recovery::new(policy::Window::Reset);
        let first = slot::Position::from_slot(0);
        let second = slot::Position::from_slot(1);

        assert_eq!(recovery.uncertified(first), recovery::Uncertified::Retry);
        assert_eq!(recovery.uncertified(first), recovery::Uncertified::Forbid);
        assert!(recovery.forbidden());
        assert_eq!(recovery.uncertified(second), recovery::Uncertified::Retry);

        recovery.begin(state.partition());
        assert!(!recovery.forbidden());
        assert_eq!(recovery.uncertified(first), recovery::Uncertified::Retry);
    }

    // A pivot back to a basis seen in this solve is reported, and the pair that made it may not
    // pivot again, so the deterministic iterations cannot go round the same circle twice.
    #[test]
    fn a_pivot_back_to_a_recent_basis_is_forbidden() {
        let (state, _) = covering();
        let mut recovery = recovery::Recovery::new(policy::Window::Reset);
        recovery.begin(state.partition());
        let position = slot::Position::from_slot(0);
        let (logical, column) = (slot::Var::from_slot(3), slot::Var::from_slot(0));
        let mut partition = state.partition().clone();

        partition
            .exchange(position, column, partition::Status::Lower)
            .unwrap();
        let away = recovery.pivoted(position, column, &partition);
        partition
            .exchange(position, logical, partition::Status::Lower)
            .unwrap();
        let back = recovery.pivoted(position, logical, &partition);

        assert_eq!(away, recovery::Visit::New);
        assert_eq!(back, recovery::Visit::Repeated);
        assert!(recovery.tabu(pivot::Change::new(position, logical)));
        assert!(!recovery.tabu(pivot::Change::new(position, column)));
    }

    #[test]
    fn the_budget_counts_every_charge_after_what_was_owed() {
        let mut budget =
            iteration::Budget::new(crate::solve::Pivots::new(3), iteration::Work::PIVOT);

        budget.charge(iteration::Work::PIVOT);
        assert!(!budget.exhausted());
        budget.charge(iteration::Work::PIVOT);
        assert!(budget.exhausted());
    }

    #[test]
    fn progress_reports_a_stall_and_a_due_cutoff() {
        let mut progress = iteration::Progress::new();
        progress.begin(Some(1.0));

        assert!(!progress.stalled(0.5, 2));
        assert!(!progress.stalled(0.5, 2));
        assert!(progress.stalled(0.5, 2));
        progress.rebase(0.5);
        assert!(!progress.stalled(0.5, 2));

        let due: Vec<bool> = (0..policy::CUTOFF_CHECK_INTERVAL)
            .map(|_| progress.cutoff_due(|| Ok(2.0)).unwrap())
            .collect();
        assert_eq!(due.iter().filter(|&&due| due).count(), 1);
        assert_eq!(due.last(), Some(&true));
    }

    fn started(
        state: &mut state::State,
        scaling: &scale::Scaling,
        perturbation: policy::Perturbation,
    ) -> (dual::Dual, counter::Counters) {
        let settings = policy::SimplexPolicy {
            perturbation: policy::PerturbationPolicy {
                mode: perturbation,
                ..policy::PerturbationPolicy::default()
            },
            ..policy::SimplexPolicy::default()
        };
        let mut dual = dual::Dual::new(scaling, settings);
        let mut counters = counter::Counters::default();

        dual.begin(crate::solve::Pivots::new(1_000), None);
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        dual.start(state, scaling, &mut counters, None, &mut clk)
            .unwrap();
        (dual, counters)
    }

    // The slack row's logical is below its lower bound of 2 at x = 0.
    fn below_lower() -> pivot::Leaving {
        pivot::Leaving {
            position: slot::Position::from_slot(0),
            var: slot::Var::from_slot(3),
            infeasibility: -2.0,
        }
    }

    #[test]
    fn a_pivot_whose_priced_sign_disagrees_with_the_fresh_column_is_rejected_and_made_tabu() {
        let (mut state, scaling) = covering();
        let (mut dual, mut counters) = started(&mut state, &scaling, policy::Perturbation::Off);
        let entering = slot::Var::from_slot(0);
        let position = slot::Position::from_slot(0);
        dual.basis.pivoting().btran(position).unwrap();
        dual.basis
            .pivoting()
            .price(&scaling, &state, position)
            .unwrap();

        // On the slack basis α_rq is −1 from both the pivot row and the FTRAN.
        let pivot = pivot::Pivot::new(below_lower(), entering, 1.0, 1.0);
        let exit = dual
            .iteration()
            .enter(&mut state, &scaling, &mut counters, pivot, None)
            .unwrap();

        assert_eq!(exit, None);
        assert_eq!(counters.search.rejected_pivots, 1);
        assert_eq!(counters.pivots, 0);
        assert_eq!(counters.rebuilds.numerical.pivot_mismatch, 1);
        assert!(
            dual.step
                .recovery
                .tabu(pivot::Change::new(position, entering))
        );
        assert_eq!(
            state.partition().status(entering).unwrap(),
            partition::Status::Lower
        );
    }

    #[test]
    fn a_pivot_that_agrees_only_loosely_is_taken_and_refactorised_after() {
        let (mut state, scaling) = covering();
        let (mut dual, mut counters) = started(&mut state, &scaling, policy::Perturbation::Off);
        let entering = slot::Var::from_slot(0);
        let position = slot::Position::from_slot(0);
        dual.basis.pivoting().btran(position).unwrap();
        dual.basis
            .pivoting()
            .price(&scaling, &state, position)
            .unwrap();

        let pivot = pivot::Pivot::new(below_lower(), entering, 1.0, -(1.0 + 1e-8));
        dual.iteration()
            .enter(&mut state, &scaling, &mut counters, pivot, None)
            .unwrap();

        assert_eq!(counters.search.rejected_pivots, 0);
        assert_eq!(counters.pivots, 1);
        assert_eq!(counters.rebuilds.numerical.pivot_mismatch, 1);
        assert_eq!(
            state.partition().status(entering).unwrap(),
            partition::Status::Basic(position)
        );
    }

    // With the lower bound at 1 the first breakpoint alone turns the slope, so x0 is the only
    // variable that could enter.
    #[test]
    fn a_row_whose_only_entering_choice_is_tabu_waits_instead_of_stepping_past_it() {
        let (mut state, scaling) = covering_at_least(1);
        let (mut dual, mut counters) = started(&mut state, &scaling, policy::Perturbation::Off);
        let entering = slot::Var::from_slot(0);
        let position = slot::Position::from_slot(0);
        dual.step
            .recovery
            .forbid(pivot::Change::new(position, entering));
        let leaving = pivot::Leaving {
            infeasibility: -1.0,
            ..below_lower()
        };

        let exit = dual
            .iteration()
            .run(
                &mut state,
                &scaling,
                &mut counters,
                leaving,
                recovery::Attempt::First,
                None,
            )
            .unwrap();

        assert_eq!(exit, None);
        assert!(dual.step.recovery.blocked());
        assert_eq!(counters.pivots, 0);
        assert_eq!(state.price().reduced(entering).unwrap(), 1.0);

        let exit = dual
            .iterate(
                &mut state,
                &scaling,
                &mut counters,
                None,
                &mut clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default()),
            )
            .unwrap();

        assert_eq!(exit, iteration::Exit::Optimal);
        assert_eq!(counters.pivots, 1);
    }

    // Five unit columns, at least three chosen, with tied zero costs: a dual degenerate start, and
    // one negative cost the start has to flip before it perturbs.
    #[test]
    fn the_start_of_a_solve_is_dual_feasible_under_its_perturbed_working_costs() {
        let mut builder = builder::Builder::new();
        let columns: [column::Id; 5] =
            std::array::from_fn(|_| builder.column(fixture::bounds(0, 1)).unwrap());
        builder
            .row(
                fixture::terms(columns.iter().map(|&column| (column, 1))),
                row::Range::AtLeast(3),
            )
            .unwrap();
        let (builder, _) = builder
            .objective(fixture::terms([
                (columns.get(2).copied().unwrap(), 1),
                (columns.get(3).copied().unwrap(), -1),
            ]))
            .unwrap();
        let model = builder.build();
        let scaling = scale::Scaling::new(&model);
        let mut state = state::State::slack(&model, &scaling);

        let _ = started(&mut state, &scaling, policy::Perturbation::On);

        let epsilon = policy::DUAL_FEASIBILITY;
        assert!(state.costs().altered());
        assert_eq!(
            state.partition().status(slot::Var::from_slot(3)).unwrap(),
            partition::Status::Upper
        );
        for (var, status) in state.partition().statuses() {
            let d = state.price().reduced(var).unwrap();
            let working = state.costs().working(var).unwrap();

            match status {
                partition::Status::Basic(_) => {
                    assert_eq!(working, state.costs().base(var).unwrap(), "{var:?}");
                }
                partition::Status::Lower => assert!(d >= -epsilon, "{var:?}: {d}"),
                partition::Status::Upper => assert!(d <= epsilon, "{var:?}: {d}"),
            }
            if var.slot() < 5 {
                assert_eq!(d, working, "{var:?}");
            }
        }
    }

    #[test]
    fn perturbation_auto_stays_unperturbed_on_clean_and_warm_lps_across_ladder() {
        use std::sync::Arc;

        use crate::solve;

        for k in [2_usize, 4, 8] {
            let mut b = builder::Builder::new();
            let mut obj_terms = Vec::new();
            for idx in 0..k {
                let x = b.column(fixture::bounds(0, 10)).unwrap();
                let y = b.column(fixture::bounds(0, 10)).unwrap();
                // Non-degenerate LP with distinct costs.
                b.row(fixture::terms([(x, 1), (y, 1)]), row::Range::AtLeast(3))
                    .unwrap();
                b.row(fixture::terms([(x, 2), (y, 1)]), row::Range::AtLeast(4))
                    .unwrap();
                let w = i64::try_from(idx + 1).unwrap();
                obj_terms.extend([(x, 3 + w), (y, 7 + w)]);
            }
            let (b, _) = b.objective(fixture::terms(obj_terms)).unwrap();
            let model = Arc::new(b.build());
            let req = solve::Request::new(solve::Budget::new(solve::Pivots::new(2_000)));

            let mut auto_eng =
                crate::session::Session::new(Arc::clone(&model), policy::SimplexPolicy::default());
            let auto_safe = {
                let solve::Outcome::Optimal(auto_view) = auto_eng.solve(req).unwrap() else {
                    panic!("expected auto optimal for k={k}");
                };
                auto_view.safe().unwrap().unwrap().value()
            };
            assert_eq!(auto_eng.counters().search.deferred_perturbations, 0);
            assert!(!auto_eng.state().costs().altered());

            let on_pol = policy::SimplexPolicy {
                perturbation: policy::PerturbationPolicy {
                    mode: policy::Perturbation::On,
                    ..policy::PerturbationPolicy::default()
                },
                ..policy::SimplexPolicy::default()
            };
            let mut on_eng = crate::session::Session::new(Arc::clone(&model), on_pol);
            let solve::Outcome::Optimal(on_view) = on_eng.solve(req).unwrap() else {
                panic!("expected on optimal for k={k}");
            };
            assert_eq!(auto_safe, on_view.safe().unwrap().unwrap().value());
        }
    }

    #[test]
    fn perturbation_auto_triggers_on_stalled_degenerate_lp_and_preserves_l_vs_2l_prefix() {
        use std::sync::Arc;

        use crate::solve;

        for k in [2_usize, 4, 8] {
            let mut b = builder::Builder::new();
            let mut obj_terms = Vec::new();
            for _ in 0..k {
                // Degenerate staircase block: Row 0 sets d_{x1..x4} = 0, then Rows 1..4 pivot
                // x1..x4 with step = 0 consecutively (`>= 3` zero-step pivots).
                let x0 = b.column(fixture::bounds(0, 20)).unwrap();
                let xs: [column::Id; 4] =
                    std::array::from_fn(|_| b.column(fixture::bounds(0, 20)).unwrap());
                let zs: [column::Id; 4] =
                    std::array::from_fn(|_| b.column(fixture::bounds(0, 20)).unwrap());
                let mut row0_terms = vec![(x0, 1)];
                row0_terms.extend(xs.iter().map(|&x| (x, 1)));
                b.row(fixture::terms(row0_terms), row::Range::AtLeast(10))
                    .unwrap();
                for (&x, &z) in xs.iter().zip(&zs) {
                    b.row(fixture::terms([(x, 1), (z, 1)]), row::Range::AtLeast(2))
                        .unwrap();
                    obj_terms.push((x, 1));
                    obj_terms.push((z, 1));
                }
                obj_terms.push((x0, 1));
            }
            let (b, _) = b.objective(fixture::terms(obj_terms)).unwrap();
            let model = Arc::new(b.build());

            // Verify iteration-0 start is unperturbed under Perturbation::Auto.
            let mut eng_check =
                crate::session::Session::new(Arc::clone(&model), policy::SimplexPolicy::default());
            let stop0 = eng_check
                .solve(solve::Request::new(solve::Budget::new(solve::Pivots::new(
                    0,
                ))))
                .unwrap();
            assert!(matches!(stop0, solve::Outcome::Unsolved(_)));
            assert!(!eng_check.state().costs().altered());

            // Verify full solve triggers deferred perturbation once and cleans up before acceptance.
            let mut full_eng =
                crate::session::Session::new(Arc::clone(&model), policy::SimplexPolicy::default());
            let expected_safe = {
                let solve::Outcome::Optimal(full_view) = full_eng
                    .solve(solve::Request::new(solve::Budget::new(solve::Pivots::new(
                        2_000,
                    ))))
                    .unwrap()
                else {
                    panic!("expected optimal for k={k}");
                };
                full_view.safe().unwrap().unwrap().value()
            };
            assert!(
                full_eng.counters().search.deferred_perturbations >= 1,
                "k={k} expected deferred perturbation to trigger"
            );
            assert!(!full_eng.state().costs().altered());

            // Verify L vs 2L Cause::Budget chunked prefix determinism.
            let mut eng_l =
                crate::session::Session::new(Arc::clone(&model), policy::SimplexPolicy::default());
            let mut clk_l =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
            let mut out_l = eng_l
                .solve_with_clock(
                    solve::Request::new(solve::Budget::new(solve::Pivots::new(2))),
                    None,
                    &mut clk_l,
                )
                .unwrap();
            while matches!(out_l, solve::Outcome::Unsolved(_)) {
                out_l = eng_l
                    .solve_with_clock(
                        solve::Request::new(solve::Budget::new(solve::Pivots::new(2))),
                        None,
                        &mut clk_l,
                    )
                    .unwrap();
            }

            let mut eng_2l =
                crate::session::Session::new(Arc::clone(&model), policy::SimplexPolicy::default());
            let mut clk_2l =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
            let mut out_2l = eng_2l
                .solve_with_clock(
                    solve::Request::new(solve::Budget::new(solve::Pivots::new(4))),
                    None,
                    &mut clk_2l,
                )
                .unwrap();
            while matches!(out_2l, solve::Outcome::Unsolved(_)) {
                out_2l = eng_2l
                    .solve_with_clock(
                        solve::Request::new(solve::Budget::new(solve::Pivots::new(4))),
                        None,
                        &mut clk_2l,
                    )
                    .unwrap();
            }

            let (solve::Outcome::Optimal(vl), solve::Outcome::Optimal(v2l)) = (out_l, out_2l)
            else {
                panic!("expected optimal under chunked solves for k={k}");
            };
            assert_eq!(vl.safe().unwrap().unwrap().value(), expected_safe);
            assert_eq!(v2l.safe().unwrap().unwrap().value(), expected_safe);
            assert_eq!(eng_l.counters().pivots, eng_2l.counters().pivots);
            assert_eq!(
                eng_l.counters().search.deferred_perturbations,
                eng_2l.counters().search.deferred_perturbations
            );
        }
    }

    #[test]
    fn amortised_trajectory_is_invariant_to_hypersparsity_across_ladder() {
        use std::sync::Arc;

        use crate::solve;

        for rows in [24_u32, 64] {
            let cols = rows * 3;
            let mut b = builder::Builder::new();
            let vars: Vec<_> = (0..cols)
                .map(|_| b.column(fixture::bounds(0, 10)).unwrap())
                .collect();
            for r in 0..rows {
                let mut terms = Vec::new();
                for offset in 0..3_u32 {
                    let idx = (r.wrapping_mul(5).wrapping_add(offset)) % cols;
                    if let Some(&v) = vars.get(idx as usize) {
                        terms.push((v, i64::from(offset) + 1));
                    }
                }
                terms.sort_unstable_by_key(|&(v, _)| v);
                terms.dedup_by(|a, b| {
                    if a.0 == b.0 {
                        b.1 += a.1;
                        true
                    } else {
                        false
                    }
                });
                b.row(fixture::terms(terms), row::Range::AtLeast(5))
                    .unwrap();
            }
            let obj: Vec<_> = vars
                .iter()
                .enumerate()
                .map(|(i, &v)| (v, i64::try_from((i % 7) + 1).unwrap()))
                .collect();
            let (b, _) = b.objective(fixture::terms(obj)).unwrap();
            let model = Arc::new(b.build());

            let run_with = |hypersparsity: policy::Hypersparsity| {
                let pol = policy::SimplexPolicy {
                    hypersparsity,
                    refactor: policy::RefactorPolicy {
                        trigger: policy::RefactorTrigger::Amortised,
                        ..Default::default()
                    },
                    ..Default::default()
                };
                let mut sess = crate::session::Session::new(Arc::clone(&model), pol);
                let out = sess
                    .solve(solve::Request::new(solve::Budget::new(solve::Pivots::new(
                        5_000,
                    ))))
                    .unwrap();
                let solve::Outcome::Optimal(view) = out else {
                    panic!("expected optimal for rows={rows}");
                };
                let val = view.safe().unwrap().unwrap().value();
                (
                    val,
                    sess.counters().pivots,
                    sess.counters().rebuilds.routine.amortised,
                )
            };

            let (val_on, piv_on, amort_on) = run_with(policy::Hypersparsity::On);
            let (val_off, piv_off, amort_off) = run_with(policy::Hypersparsity::Off);
            assert_eq!(val_on, val_off);
            assert_eq!(piv_on, piv_off);
            assert_eq!(amort_on, amort_off);
        }
    }
}
