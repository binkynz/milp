//! Bounded dual simplex method. After a failed exact vertex check, switch once to per-variable primal tolerances capped by the column scale, so the retry targets the columns that failed.
//!
//! Floats steer and exact bounds and certificates decide; a work-unit budget; a prologue that reuses a verified carried iterate (including nonbasic-only cost restoration) and skips duplicate repricing right after an objective switch; chunked continuation; lexicographic objective levels, each with its own scale.
//!
//! # References
//!
//! - Achim Koberstein (2005). The dual simplex method, techniques for a fast and stable implementation. Dissertation, Universität Paderborn.
//! - István Maros (2003). Computational Techniques of the Simplex Method. International Series in Operations Research & Management Science 61. Kluwer, Boston.

pub(crate) mod acceptance;
#[cfg(test)]
mod acceptance_tests;
pub(crate) mod basis;
pub(crate) mod cleanup;
pub(crate) mod devex;
pub(crate) mod devex_account;
pub(crate) mod devex_weight;
pub(crate) mod iteration;
pub(crate) mod perturbation;
pub(crate) mod pricing;
pub(crate) mod pricing_candidates;
pub(crate) mod pricing_ranking;
pub(crate) mod pricing_selection;
pub(crate) mod ratio;
pub(crate) mod ratio_breakpoints;
pub(crate) mod ratio_collect;
pub(crate) mod ratio_dense;

use std::sync::atomic::{AtomicBool, Ordering};

use milp_core::clock;

use crate::basis::{self as shared_basis, inverse, maintenance, verification};
use crate::counter::{self, diagnostics as counter_diag};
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
    #[cfg(test)]
    pivot_trip: PivotTrip,
}

/// Lean snapshot of the dual solver state restored by a hold, omitting ratio-test scratch,
/// progress counters, telemetry samples, and pending clock deltas.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct HeldDual {
    pricing: pricing::Pricing,
    perturbation: perturbation::Perturbation,
    session: session::Session,
}

impl HeldDual {
    pub(crate) fn footprint(&self) -> u64 {
        self.pricing.footprint()
    }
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
                strictness: verification::Strictness::Loose,
                vertex_confirmation: solve::solution::VertexConfirmation::Confirmed,
                retry: verification::Retry::default(),
                held: None,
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
            #[cfg(test)]
            pivot_trip: PivotTrip::default(),
        }
    }

    // The entries a copy of the dual pricing writes, as a hold or a resume makes one.
    pub(crate) fn footprint(&self) -> u64 {
        self.pricing.footprint()
    }

    // Back to a held dual state, what is owed for it, and the held ending: a factored optimum or a
    // stopped iterate is that again, since the iterate is the held one. The ratio test's, the
    // recovery's and the progress's state is set afresh by every solve that does not continue
    // the last, and a resume ends any continuation, so it is not copied.
    #[cfg(test)]
    pub(crate) fn resume(&mut self, held: &Dual) {
        self.pricing.clone_from(&held.pricing);
        // Recovery exclusions are never held, so a shortlist built under prior exclusions cannot
        // outlive a resume.
        self.pricing.clear_shortlist();
        // The raise rule is the engine's now, which a rule set since the hold may have changed.
        self.step.perturbation = held.step.perturbation.ruled(self.step.perturbation.rule());
        self.session = session::Session {
            acceptance: self.session.acceptance,
            ..held.session
        };
    }

    pub(crate) fn capture_hold(&self) -> HeldDual {
        HeldDual {
            pricing: self.pricing.clone(),
            perturbation: self.step.perturbation,
            session: self.session,
        }
    }

    pub(crate) fn overwrite_hold(&self, held: &mut HeldDual) {
        held.pricing.clone_from(&self.pricing);
        held.perturbation = self.step.perturbation;
        held.session = self.session;
    }

    pub(crate) fn resume_hold(&mut self, held: &HeldDual) {
        self.pricing.clone_from(&held.pricing);
        self.pricing.clear_shortlist();
        self.step.perturbation = held.perturbation.ruled(self.step.perturbation.rule());
        self.session = session::Session {
            acceptance: self.session.acceptance,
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
                self.session.strictness,
                self.session.retry,
                self.session.held,
            ) == (
                other.step.perturbation,
                other.session.debt,
                other.session.strictness,
                other.session.retry,
                other.session.held,
            )
    }

    pub(crate) fn vertex_confirmation(&self) -> solve::solution::VertexConfirmation {
        self.session.vertex_confirmation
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
        basis.settle_copied(clock);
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
        basis.clear_start_basis();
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
        basis.settle_copied(clock);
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

    // Per-solve session status, acceptance state, debt, and retry state carried across resumes.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(super) struct Session {
        pub(super) debt: iteration::Debt,
        pub(super) acceptance: acceptance::Acceptance,
        pub(super) strictness: verification::Strictness,
        pub(super) vertex_confirmation: solve::solution::VertexConfirmation,
        pub(super) retry: verification::Retry,
        // The exact bound of the optimum the retry first rejected, while the solve that rejected it
        // stands.
        pub(super) held: Option<verification::Held>,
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
pub(crate) mod tests;
