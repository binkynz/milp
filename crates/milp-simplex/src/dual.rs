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

use crate::basis::{self as shared_basis, inverse, maintenance, verification};
use crate::counter::{self, diagnostics as counter_diag};
use crate::dual::acceptance::perturbation;
use crate::session::rowset::cut;
use crate::{policy, scale, solve, state};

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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BudgetTrust {
    /// Standard Dual behavior: distrust the basis whenever `start()` stops on frame expiry.
    DistrustOnExpiry,
    /// Resumable sifting-polish behavior: preserve `Standing::Priced` across fine chunk yields.
    PreservePricedOnExpiry,
}

// The bounded dual simplex of one solve, from its dual feasible start to a verified optimum, a
// candidate ray, or a reason to stop.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Dual {
    pricing: pricing::Pricing,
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
            pricing: pricing::Pricing::new(
                (scaling.rows(), scaling.structurals()),
                (settings.pricing.devex, settings.pricing.chuzr),
            ),
            step: iteration::StepState {
                ratio: ratio::Ratio::default(),
                perturbation: perturbation::Perturbation::new(
                    settings.perturbation.mode,
                    settings.perturbation.raise,
                ),
                budget: iteration::Budget::new(solve::Pivots::new(0), iteration::Work::NONE),
                progress: iteration::Progress::new(),
            },
            session: session::Session {
                debt: iteration::Debt::default(),
                acceptance: acceptance::Acceptance::new(settings.acceptance.cleanup_rounds),
                optimum: Optimum::Lost,
                strictness: verification::Strictness::Loose,
                vertex_confirmation: solve::solution::VertexConfirmation::Confirmed,
                retry: verification::Retry::default(),
                held: None,
                start_basis: session::StartBasis::Slack,
            },
            telemetry: iteration::Telemetry {
                tally: perturbation::Tally::default(),
                trace: trace::Trace::new(),
                sample: trace::Sample::new(scaling.rows(), settings.diagnostics),
                unscaled: verification::Unscaled::default(),
                retried: counter_diag::Retried::default(),
            },
            clocked_touched: counter::Touched::default(),
            clocked_work: counter::ClockWorkDeltas::default(),
            copied: 0,
            #[cfg(test)]
            pivot_trip: PivotTrip::default(),
        }
    }

    // The entries a copy of the dual pricing writes, as a hold or a resume makes one.
    pub(crate) fn footprint(&self) -> u64 {
        self.pricing.footprint()
    }

    // Entries a hold, a resume, a load or a renewal copied outside any solve, owed to the clock
    // and recorded before the next solve's own work.
    pub(crate) fn owe_copied(&mut self, entries: u64) {
        self.copied = self.copied.saturating_add(entries);
    }

    pub(crate) fn clear_copied(&mut self) {
        self.copied = 0;
    }

    pub(crate) fn take_copied(&mut self) -> u64 {
        std::mem::take(&mut self.copied)
    }

    // What the copies since the last solve owe, recorded as the engine's work: each entry copied
    // is a step of a linear pass over an array, as a from-scratch pass's entries are.
    pub(crate) fn settle_copied(&mut self, clock: &mut clock::DetClock) {
        let copied = std::mem::take(&mut self.copied);
        if copied > 0 {
            clock.record(clock::CounterFamily::Engine, copied);
        }
    }

    // Back to a held dual state, what is owed for it, and the held ending: a factored optimum or a
    // stopped iterate is that again, since the iterate is the held one. The ratio test's, the
    // recovery's and the progress's state is set afresh by every solve that does not continue
    // the last, and a resume ends any continuation, so it is not copied.
    pub(crate) fn resume(&mut self, held: &Dual) {
        self.pricing.clone_from(&held.pricing);
        // Recovery exclusions are never held, so a shortlist built under prior exclusions cannot
        // outlive a resume.
        self.pricing.clear_shortlist();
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
        self.pricing.mark_unweighed();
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
    // schedule and pivoting ladder go on, and what `old` owed is owed here.
    pub(crate) fn carry(&mut self, old: &Dual) {
        let mut owed = old.session.debt;
        self.session.debt.owe(owed.settle());
    }

    pub(crate) fn pricing_crossover(&self) -> pricing::CrossoverSnapshot {
        self.pricing.crossover_snapshot()
    }

    pub(crate) fn restore_pricing_crossover(&mut self, snapshot: &pricing::CrossoverSnapshot) {
        self.pricing.restore_crossover(snapshot);
    }

    // Whether everything `resume` copies is equal.
    #[cfg(test)]
    pub(crate) fn resumes_as(&self, other: &Dual) -> bool {
        self.pricing == other.pricing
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
    pub(crate) fn begin(
        &mut self,
        basis: &mut shared_basis::Basis,
        pivots: solve::Pivots,
        cutoff: Option<f64>,
    ) {
        basis.begin();
        self.step.budget = iteration::Budget::new(pivots, self.session.debt.settle());
        self.step.progress.begin(cutoff);
        self.step.perturbation.begin();
        self.session.acceptance.begin();
        self.telemetry.trace.rebase();
        self.session.strictness = verification::Strictness::Loose;
        self.session.vertex_confirmation = solve::solution::VertexConfirmation::Confirmed;
        self.session.retry = verification::Retry::default();
        self.session.held = None;
    }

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
            .retarget(verification::Retry::scaled_cutoff(state, cutoff));
    }

    pub(crate) fn start(
        &mut self,
        basis: &mut shared_basis::Basis,
        state: &mut state::State,
        scaling: &scale::Scaling,
        counters: &mut counter::Counters,
        cancel: Option<&AtomicBool>,
        clock: &mut clock::DetClock,
    ) -> Result<StartOutcome, crate::session::InvariantError> {
        self.start_inner(
            (basis, state),
            (scaling, counters),
            cancel,
            clock,
            BudgetTrust::DistrustOnExpiry,
        )
    }

    /// Starts dual simplex while preserving completed pricing standing across fine chunk yields
    /// (used by [`sifting::Sifting`](crate::sifting::Sifting) direct dual polish).
    pub(crate) fn start_resumable(
        &mut self,
        basis: &mut shared_basis::Basis,
        state: &mut state::State,
        scaling: &scale::Scaling,
        counters: &mut counter::Counters,
        cancel: Option<&AtomicBool>,
        clock: &mut clock::DetClock,
    ) -> Result<StartOutcome, crate::session::InvariantError> {
        self.start_inner(
            (basis, state),
            (scaling, counters),
            cancel,
            clock,
            BudgetTrust::PreservePricedOnExpiry,
        )
    }

    fn start_inner(
        &mut self,
        (basis, state): (&mut shared_basis::Basis, &mut state::State),
        (scaling, counters): (&scale::Scaling, &mut counter::Counters),
        cancel: Option<&AtomicBool>,
        clock: &mut clock::DetClock,
        budget_trust: BudgetTrust,
    ) -> Result<StartOutcome, crate::session::InvariantError> {
        self.settle_copied(clock);
        if cancelled(cancel) {
            return Ok(StartOutcome::Cancelled);
        }
        let _ = self.step.budget.poll_clock(clock);
        if clock.is_frame_expired() {
            return Ok(StartOutcome::Budget);
        }
        let tolerances = basis.tolerances();
        if basis.inverse().status() == inverse::Status::Unfactored {
            let Some(work) = self
                .dual_basis(basis)
                .refactor_start(state, scaling, counters, cancel)?
            else {
                return Ok(StartOutcome::Cancelled);
            };
            self.step.budget.charge(work);
            self.flush_touched_to_clock(basis, clock);
            let _ = self.step.budget.poll_clock(clock);
            if clock.is_frame_expired() {
                basis.distrust();
                return Ok(StartOutcome::Budget);
            }
        }
        if basis.recovery().blocked() || basis.recovery().forbidden() {
            self.pricing.clear_shortlist();
        }
        basis.recovery_mut().begin(state.partition());

        let check = basis.trust().check();
        let tolerance = tolerances.numerical.feasibility.dual;
        let crossed = state.crossed(tolerance)?;
        let priced = if check == maintenance::Check::Guarded && !crossed {
            if !state.costs().altered() {
                true
            } else if basis.trust().accept() == maintenance::Accept::Carry {
                basis.restore_carried(state, scaling)? == shared_basis::Restored::Carried
            } else {
                false
            }
        } else {
            false
        };
        let fresh_objective = check == maintenance::Check::Every
            && basis.trust().standing() == maintenance::Standing::Priced
            && !state.costs().altered()
            && !crossed;
        if !priced && !fresh_objective {
            state.restore_costs();
            basis.reprice(state, scaling)?;
            if budget_trust == BudgetTrust::PreservePricedOnExpiry {
                basis.priced();
            }
            self.flush_touched_to_clock(basis, clock);
            let _ = self.step.budget.poll_clock(clock);
            if clock.is_frame_expired() {
                if budget_trust == BudgetTrust::DistrustOnExpiry
                    || check != maintenance::Check::Every
                    || state.costs().altered()
                {
                    basis.distrust();
                }
                return Ok(StartOutcome::Budget);
            }
        }
        match check {
            maintenance::Check::Guarded => self.step.perturbation.defer(),
            maintenance::Check::Every => {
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
                    basis.distrust();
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
                basis.distrust();
                return Ok(StartOutcome::Budget);
            }
        }
        self.dual_basis(basis).primal(state, scaling)?;

        #[cfg(debug_assertions)]
        if priced || fresh_objective {
            let _ = state
                .price()
                .ensure_feasible(state.partition(), state.domain(), tolerance)?;
            if priced {
                basis.audit(state, scaling)?;
            }
        }
        self.flush_touched_to_clock(basis, clock);
        let _ = self.step.budget.poll_clock(clock);
        if clock.is_frame_expired() {
            if budget_trust == BudgetTrust::DistrustOnExpiry
                || check != maintenance::Check::Every
                || state.costs().altered()
            {
                basis.distrust();
            }
            return Ok(StartOutcome::Budget);
        }
        Ok(StartOutcome::Started)
    }

    pub(crate) fn load(
        &mut self,
        basis: &mut shared_basis::Basis,
        state: &mut state::State,
        scaling: &scale::Scaling,
        counters: &mut counter::Counters,
        carried: Option<&crate::session::basis::Carried>,
    ) -> Result<(), crate::session::InvariantError> {
        self.session.start_basis = session::StartBasis::Slack;
        let owed = self
            .dual_basis(basis)
            .load(state, scaling, counters, carried)?;
        self.session.debt.owe(owed);
        Ok(())
    }

    pub(crate) fn append(
        &mut self,
        basis: &mut shared_basis::Basis,
        state: &mut state::State,
        scaling: &scale::Scaling,
        counters: &mut counter::Counters,
    ) -> Result<(), crate::session::InvariantError> {
        let owed = self.dual_basis(basis).append(state, scaling, counters)?;
        self.session.debt.owe(owed);
        self.telemetry.sample.grow(scaling.rows());
        Ok(())
    }

    pub(crate) fn extend(
        &mut self,
        basis: &mut shared_basis::Basis,
        state: &mut state::State,
        scaling: &scale::Scaling,
        counters: &mut counter::Counters,
        (count, nonzeros): (u32, u64),
        charge: cut::Charge,
    ) -> Result<(), crate::session::InvariantError> {
        let owed =
            self.dual_basis(basis)
                .extend(state, scaling, counters, (count, nonzeros), charge)?;
        self.session.debt.owe(owed);
        self.telemetry.sample.grow(scaling.rows());
        Ok(())
    }

    pub(crate) fn reprice(
        &mut self,
        basis: &mut shared_basis::Basis,
        state: &mut state::State,
        scaling: &scale::Scaling,
    ) -> Result<(), crate::session::InvariantError> {
        basis.distrust();
        if basis.inverse().status() == inverse::Status::Unfactored {
            return Ok(());
        }

        basis.reprice(state, scaling)?;
        basis.priced();
        Ok(())
    }

    fn take_clock_work_deltas(
        &mut self,
        basis: &mut shared_basis::Basis,
    ) -> counter::ClockWorkDeltas {
        let mut deltas = basis.take_clock_work_deltas();
        let (dse_update, refresh, devex) = self.pricing.take_clock_work_deltas();
        deltas.dse_update = dse_update;
        deltas.refresh = refresh;
        deltas.devex = devex;
        deltas.chuzc = self.step.ratio.take_clock_work_deltas();
        let (primal_update, dual_update) = self.telemetry.trace.take_clock_work_deltas();
        deltas.primal_update = primal_update;
        deltas.dual_update = dual_update;
        deltas
    }

    fn drain_cycle_diagnostics(
        &mut self,
        basis: &mut shared_basis::Basis,
    ) -> counter_diag::Diagnostics {
        let mut diagnostics = counter_diag::Diagnostics::default();
        basis.drain_into(&mut diagnostics);
        self.pricing.drain_into(&mut diagnostics);
        self.step.ratio.drain_into(&mut diagnostics);
        self.telemetry.trace.drain_into(&mut diagnostics);
        self.telemetry.tally.drain_into(&mut diagnostics);
        self.telemetry.sample.drain_into(&mut diagnostics);
        self.telemetry.unscaled.drain_into(&mut diagnostics);
        diagnostics
    }

    pub(crate) fn flush_touched_to_clock(
        &mut self,
        basis: &mut shared_basis::Basis,
        clock: &mut clock::DetClock,
    ) {
        self.settle_copied(clock);
        let mut raw = basis.take_touched();
        raw.linear.chuzr = self.pricing.take_examined();
        let deltas = self.take_clock_work_deltas(basis);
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

    pub(crate) fn take_touched(&mut self, basis: &mut shared_basis::Basis) -> counter::Touched {
        let mut out = std::mem::take(&mut self.clocked_touched);
        let mut raw = basis.take_touched();
        raw.linear.chuzr = self.pricing.take_examined();
        out.absorb(raw);
        out
    }

    pub(crate) fn take_diagnostics(
        &mut self,
        basis: &mut shared_basis::Basis,
    ) -> counter_diag::Diagnostics {
        let work = std::mem::take(&mut self.clocked_work);
        let mut diagnostics = self.drain_cycle_diagnostics(basis);
        work.apply_to_diagnostics(&mut diagnostics);
        diagnostics.retried = self.telemetry.retried;
        self.telemetry.retried = counter_diag::Retried::default();
        diagnostics
    }

    pub(crate) fn pricing(&self) -> &pricing::Pricing {
        &self.pricing
    }

    #[cfg(test)]
    pub(crate) fn pricing_mut(&mut self) -> &mut pricing::Pricing {
        &mut self.pricing
    }

    pub(crate) fn dual_basis<'b>(
        &'b mut self,
        basis: &'b mut shared_basis::Basis,
    ) -> basis::DualBasis<'b> {
        basis::DualBasis::new(basis, &mut self.pricing)
    }

    pub(crate) fn iterate(
        &mut self,
        basis: &mut shared_basis::Basis,
        state: &mut state::State,
        scaling: &scale::Scaling,
        counters: &mut counter::Counters,
        cancel: Option<&AtomicBool>,
        clock: &mut clock::DetClock,
    ) -> Result<iteration::Exit, crate::session::InvariantError> {
        let before = counters.pivots;
        let exit = self.pivots(basis, (state, scaling, counters), before, cancel, clock)?;
        self.session.retry = self
            .session
            .retry
            .pivoted(counters.pivots.saturating_sub(before));

        if matches!(
            exit,
            iteration::Exit::Trouble(_) | iteration::Exit::Cancelled
        ) {
            basis.distrust();
        }
        Ok(exit)
    }

    fn pivots(
        &mut self,
        basis: &mut shared_basis::Basis,
        (state, scaling, counters): (&mut state::State, &scale::Scaling, &mut counter::Counters),
        before: u64,
        cancel: Option<&AtomicBool>,
        clock: &mut clock::DetClock,
    ) -> Result<iteration::Exit, crate::session::InvariantError> {
        let allowance = self
            .session
            .strictness
            .allowance(basis.tolerances().numerical.feasibility.primal);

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

            self.flush_touched_to_clock(basis, clock);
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
            let renewed = self.dual_basis(basis).pivoting().renew()?;
            self.step.budget.charge(renewed);

            let next = self.dual_basis(basis).next_leaving(state, allowance)?;
            let basis::Next::Leave { leaving, attempt } = next else {
                if !self.dual_basis(basis).feasible(state, allowance)? {
                    return Ok(iteration::Exit::Trouble(basis.recovery().trouble()));
                }
                let db = basis::DualBasis::new(basis, &mut self.pricing);
                let verdict = self.session.acceptance.accept(
                    db,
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

            if !leaving.infeasibility.is_finite() {
                return Ok(iteration::Exit::Trouble(solve::Trouble::Residual));
            }

            let exit = self
                .iteration(basis)
                .run(state, scaling, counters, leaving, attempt, cancel)?;
            if let Some(exit) = exit {
                return Ok(exit);
            }
        }
    }

    fn iteration<'d>(&'d mut self, basis: &'d mut shared_basis::Basis) -> iteration::Iteration<'d> {
        let allowance = self
            .session
            .strictness
            .allowance(basis.tolerances().numerical.feasibility.primal);
        iteration::Iteration::new(
            basis::DualBasis::new(basis, &mut self.pricing),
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

    use crate::basis::{self as shared_basis, inverse, recovery, verification};
    use crate::bound::kernel::vertex;
    use crate::cert as certificate;
    use crate::counter::{self, diagnostics as counter_diag};
    use crate::dual::acceptance;
    use crate::dual::iteration;
    use crate::factor::policy as factor_policy;
    use crate::{model, scale, slot, solve, state};

    pub(crate) use crate::basis::verification::Settlement;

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
        pub(super) strictness: verification::Strictness,
        pub(super) vertex_confirmation: solve::solution::VertexConfirmation,
        pub(super) retry: verification::Retry,
        // The exact bound of the optimum the retry first rejected, while the solve that rejected it
        // stands.
        pub(super) held: Option<verification::Held>,
        pub(super) start_basis: StartBasis,
    }

    impl super::Dual {
        pub(crate) fn check(
            &mut self,
            basis: &mut shared_basis::Basis,
            state: &state::State,
            scaling: &scale::Scaling,
        ) -> Result<verification::Ruling, crate::session::InvariantError> {
            let tolerance = basis.tolerances().numerical.feasibility.dual;
            let retry_pass = if self.session.retry.exponent().is_some() {
                verification::RetryPass::Retrying
            } else {
                verification::RetryPass::Initial
            };
            let origin = if self.session.acceptance.branch() == acceptance::Branch::Carried {
                verification::CarryOrigin::Carried
            } else {
                verification::CarryOrigin::Full
            };

            let ruling = self
                .telemetry
                .unscaled
                .check(state, scaling, tolerance, origin, retry_pass)?;
            if ruling == verification::Ruling::Recheck {
                self.telemetry.retried.rechecked();
                basis.distrust();
            }
            Ok(ruling)
        }

        pub(crate) fn scope(&self) -> vertex::Scope {
            match self.session.retry {
                verification::Retry::Idle { .. } => vertex::Scope::ByWidth,
                verification::Retry::Active { .. } => vertex::Scope::Always,
            }
        }

        pub(crate) fn retry(
            &mut self,
            basis: &mut shared_basis::Basis,
            (state, scaling, counters): (
                &mut state::State,
                &scale::Scaling,
                &mut counter::Counters,
            ),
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
            verification::Retry::rescale(
                state,
                counters,
                exponent,
                verification::Prices::Recomputed,
            );
            self.step.progress.rescale(factor);

            basis.distrust();
            if basis.inverse().status() == inverse::Status::Unfactored {
                let Some(work) = self
                    .dual_basis(basis)
                    .refactor(state, scaling, counters, None, cancel)?
                else {
                    return Ok(super::StartOutcome::Cancelled);
                };
                self.step.budget.charge(work);
            }
            basis.reprice(state, scaling)?;
            state.lose_moved();
            self.dual_basis(basis).primal(state, scaling)?;
            self.telemetry.trace.rebase();
            self.step
                .progress
                .retarget(verification::Retry::scaled_cutoff(state, cutoff));
            Ok(super::StartOutcome::Started)
        }

        pub(crate) fn leave(
            &mut self,
            basis: &mut shared_basis::Basis,
            state: &mut state::State,
            counters: &mut counter::Counters,
            ending: Option<counter_diag::Ending>,
            clock: &mut clock::DetClock,
        ) {
            self.flush_touched_to_clock(basis, clock);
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

        pub(crate) fn uncertified(
            &mut self,
            basis: &mut shared_basis::Basis,
            position: slot::Position,
            env: shared_basis::VerifyEnv<'_>,
        ) -> Result<Option<solve::Cause>, crate::session::InvariantError> {
            let reason = factor_policy::Reason::PossiblyInfeasible;
            env.counters.uncertified();

            match basis.recovery_mut().uncertified(position) {
                recovery::Uncertified::Forbid => Ok(None),
                recovery::Uncertified::Retry => {
                    let partition = env.state.partition().clone();
                    let verified = crate::dual::basis::DualBasis::new(basis, &mut self.pricing)
                        .rebuild(env, &mut self.step.budget, reason)?;
                    Ok(basis
                        .recovery_mut()
                        .rebuilt(verified, &partition)
                        .map(|stop| match stop {
                            recovery::RebuildStop::Trouble(trouble) => {
                                solve::Cause::Numerical(trouble)
                            }
                            recovery::RebuildStop::Cancelled => solve::Cause::Cancelled,
                        }))
                }
            }
        }

        pub(crate) fn unconfirmed(
            &mut self,
            basis: &mut shared_basis::Basis,
            model: &model::Model,
            state: &mut state::State,
            scaling: &scale::Scaling,
            counters: &mut counter::Counters,
            cancel: Option<&AtomicBool>,
        ) -> Result<Settlement, crate::session::InvariantError> {
            match self.session.strictness {
                verification::Strictness::Loose => {
                    self.session.strictness = verification::Strictness::Strict;
                    self.pricing.recall_for_recovery();
                    self.pricing.invalidate();
                    basis.distrust();
                    if basis.inverse().status() == inverse::Status::Unfactored
                        || basis.inverse().stale()
                    {
                        let Some(work) = self
                            .dual_basis(basis)
                            .refactor(state, scaling, counters, None, cancel)?
                        else {
                            return Ok(Settlement::Stop(solve::Cause::Cancelled));
                        };
                        self.step.budget.charge(work);
                    }
                    state.lose_moved();
                    self.dual_basis(basis).primal(state, scaling)?;
                    Ok(Settlement::Continue)
                }
                verification::Strictness::Strict => {
                    let tolerance = basis.tolerances().numerical.feasibility.dual;
                    let retreated = verification::retreat_steering(model, state, tolerance)?;
                    if retreated == 0 {
                        let settlement = verification::settle_steered(model, state, tolerance)?;
                        if settlement == Settlement::Settled {
                            self.session.vertex_confirmation =
                                solve::solution::VertexConfirmation::SteeredSurrogate;
                        }
                        return Ok(settlement);
                    }

                    self.session.strictness = verification::Strictness::Retreated;
                    self.pricing.recall_for_recovery();
                    self.pricing.invalidate();
                    basis.distrust();
                    if basis.inverse().status() == inverse::Status::Unfactored {
                        let Some(work) = self
                            .dual_basis(basis)
                            .refactor(state, scaling, counters, None, cancel)?
                        else {
                            return Ok(Settlement::Stop(solve::Cause::Cancelled));
                        };
                        self.step.budget.charge(work);
                    }
                    state.lose_moved();
                    self.dual_basis(basis).primal(state, scaling)?;
                    Ok(Settlement::Continue)
                }
                verification::Strictness::Retreated => {
                    let tolerance = basis.tolerances().numerical.feasibility.dual;
                    let settlement = verification::settle_steered(model, state, tolerance)?;
                    if settlement == Settlement::Settled {
                        self.session.vertex_confirmation =
                            solve::solution::VertexConfirmation::SteeredSurrogate;
                    }
                    Ok(settlement)
                }
            }
        }

        pub(crate) fn retrying(&self) -> bool {
            self.session.retry.exponent().is_some()
        }

        pub(crate) fn hold(&mut self, held: Option<verification::Held>) {
            self.session.held = held;
        }

        pub(crate) fn held(&self, binding: certificate::Binding) -> Option<value::Value> {
            self.session.held.and_then(|held| held.value(binding))
        }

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

/// Test degenerate pivots against an objective anchored once and advanced by each pivot's gain, measure weight error at hash-picked positions so sampling is unbiased, and hold carried iterates in debug builds to a from-scratch audit.
pub(crate) mod trace {
    use crate::basis::inverse;
    use crate::counter::{self, diagnostics as counter_diag};
    use crate::factor::route;
    use crate::index::Key as _;
    use crate::policy;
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

    // Scratch vectors reserved for unbiased exact-weight sampling.
    #[derive(Clone, Debug, PartialEq)]
    struct SampleVectors {
        unit: scattered::Scattered<slot::Position>,
        rho: scattered::Scattered<slot::Row>,
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use milp_core::clock;

    use crate::basis::{self, recovery};
    use crate::dual;
    use crate::dual::acceptance::perturbation;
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
    ) -> (basis::Basis, dual::Dual, counter::Counters) {
        let settings = policy::SimplexPolicy {
            perturbation: policy::PerturbationPolicy {
                mode: perturbation,
                ..policy::PerturbationPolicy::default()
            },
            ..policy::SimplexPolicy::default()
        };
        let mut basis = basis::Basis::new(scaling, settings);
        let mut dual = dual::Dual::new(scaling, settings);
        let mut counters = counter::Counters::default();

        dual.begin(&mut basis, crate::solve::Pivots::new(1_000), None);
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        dual.start(&mut basis, state, scaling, &mut counters, None, &mut clk)
            .unwrap();
        (basis, dual, counters)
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
        let (mut basis, mut dual, mut counters) =
            started(&mut state, &scaling, policy::Perturbation::Off);
        let entering = slot::Var::from_slot(0);
        let position = slot::Position::from_slot(0);
        dual.dual_basis(&mut basis)
            .pivoting()
            .btran(position)
            .unwrap();
        dual.dual_basis(&mut basis)
            .pivoting()
            .price(&scaling, &state, position)
            .unwrap();

        // On the slack basis α_rq is −1 from both the pivot row and the FTRAN.
        let pivot = pivot::Pivot::new(below_lower(), entering, 1.0, 1.0);
        let exit = dual
            .iteration(&mut basis)
            .enter(&mut state, &scaling, &mut counters, pivot, None)
            .unwrap();

        assert_eq!(exit, None);
        assert_eq!(counters.search.rejected_pivots, 1);
        assert_eq!(counters.pivots, 0);
        assert_eq!(counters.rebuilds.numerical.pivot_mismatch, 1);
        assert!(
            basis
                .recovery()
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
        let (mut basis, mut dual, mut counters) =
            started(&mut state, &scaling, policy::Perturbation::Off);
        let entering = slot::Var::from_slot(0);
        let position = slot::Position::from_slot(0);
        dual.dual_basis(&mut basis)
            .pivoting()
            .btran(position)
            .unwrap();
        dual.dual_basis(&mut basis)
            .pivoting()
            .price(&scaling, &state, position)
            .unwrap();

        let pivot = pivot::Pivot::new(below_lower(), entering, 1.0, -(1.0 + 1e-8));
        dual.iteration(&mut basis)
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
        let (mut basis, mut dual, mut counters) =
            started(&mut state, &scaling, policy::Perturbation::Off);
        let entering = slot::Var::from_slot(0);
        let position = slot::Position::from_slot(0);
        basis
            .recovery_mut()
            .forbid(pivot::Change::new(position, entering));
        let leaving = pivot::Leaving {
            infeasibility: -1.0,
            ..below_lower()
        };

        let exit = dual
            .iteration(&mut basis)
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
        assert!(basis.recovery().blocked());
        assert_eq!(counters.pivots, 0);
        assert_eq!(state.price().reduced(entering).unwrap(), 1.0);

        let exit = dual
            .iterate(
                &mut basis,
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
