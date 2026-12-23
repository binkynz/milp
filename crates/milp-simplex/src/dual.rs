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
pub(crate) mod cleanup;
pub(crate) mod devex;
pub(crate) mod devex_account;
pub(crate) mod devex_weight;
pub(crate) mod iteration;
pub(crate) mod perturbation;
pub(crate) mod pivot;
pub(crate) mod pricing;
pub(crate) mod pricing_candidates;
pub(crate) mod pricing_ranking;
pub(crate) mod pricing_selection;
pub(crate) mod ratio;
pub(crate) mod ratio_breakpoints;
pub(crate) mod ratio_collect;
pub(crate) mod ratio_dense;
pub(crate) mod session;
pub(crate) mod tally;
pub(crate) mod trace;

mod start;
mod telemetry;

use milp_core::clock;

use crate::basis::{self as shared_basis, inverse, unscaled, verification};
use crate::counter::{self, diagnostics as counter_diag};
use crate::session::rowset;
use crate::{policy, scale, solve, state};

#[inline]
fn cancelled(cancel: Option<&clock::CancelToken>) -> bool {
    clock::CancelToken::any_cancelled(cancel)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StartOutcome {
    Started,
    Budget,
    Cancelled,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum WarmProbeMode {
    #[default]
    Standard,
    /// Warm dual probe mode: defers initial primal perturbation setup when warm dual
    /// feasibility already holds on a fresh or freshly loaded basis.
    FastProbe,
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
    clocked_work: counter::touched::ClockWorkDeltas,
    warm_probe: WarmProbeMode,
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
                budget: crate::basis::work::Budget::new(
                    solve::Pivots::new(0),
                    crate::basis::work::Work::NONE,
                ),
                progress: iteration::Progress::new(),
            },
            session: session::Session {
                debt: crate::basis::work::Debt::default(),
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
                unscaled: unscaled::Unscaled::default(),
                retried: counter_diag::Retried::default(),
            },
            clocked_touched: counter::Touched::default(),
            clocked_work: counter::touched::ClockWorkDeltas::default(),
            warm_probe: WarmProbeMode::Standard,
        }
    }

    // The entries a copy of the dual pricing writes, as a hold or a resume makes one.
    pub(crate) fn footprint(&self) -> u64 {
        self.pricing.footprint()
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

    pub(crate) fn set_perturbation(&mut self, setting: policy::Perturbation) {
        self.step.perturbation.set_setting(setting);
    }

    pub(crate) fn mark_unweighed(&mut self) {
        self.pricing.mark_unweighed();
    }

    pub(crate) fn invalidate_pricing(&mut self) {
        self.pricing.invalidate();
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

    pub(crate) fn vertex_confirmation(&self) -> solve::solution::VertexConfirmation {
        self.session.vertex_confirmation
    }

    pub(crate) fn confirm_vertex(&mut self, confirmation: solve::solution::VertexConfirmation) {
        self.session.vertex_confirmation = confirmation;
    }

    pub(crate) fn arm_warm_probe(&mut self) {
        self.warm_probe = WarmProbeMode::FastProbe;
    }

    pub(crate) fn disarm_warm_probe(&mut self) {
        self.warm_probe = WarmProbeMode::Standard;
    }

    // `cutoff` is in the scaled units of the active objective.
    pub(crate) fn begin(
        &mut self,
        basis: &mut shared_basis::Basis,
        pivots: solve::Pivots,
        cutoff: Option<f64>,
    ) {
        basis.begin();
        self.step.budget = crate::basis::work::Budget::new(pivots, self.session.debt.settle());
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
        self.step.budget = crate::basis::work::Budget::new(pivots, self.session.debt.settle());
        self.session.retry.resume(state, counters);
        self.step
            .progress
            .retarget(verification::Retry::scaled_cutoff(state, cutoff));
    }

    pub(crate) fn load(
        &mut self,
        basis: &mut shared_basis::Basis,
        state: &mut state::State,
        scaling: &scale::Scaling,
        counters: &mut counter::Counters,
        carried: Option<&crate::session::snapshot::Carried>,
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
        charge: rowset::Charge,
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

    pub(crate) fn pricing(&self) -> &pricing::Pricing {
        &self.pricing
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
        cancel: Option<&clock::CancelToken>,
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
            basis.distrust_from_trouble();
        }
        self.warm_probe = WarmProbeMode::Standard;
        Ok(exit)
    }

    fn pivots(
        &mut self,
        basis: &mut shared_basis::Basis,
        (state, scaling, counters): (&mut state::State, &scale::Scaling, &mut counter::Counters),
        before: u64,
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> Result<iteration::Exit, crate::session::InvariantError> {
        let allowance = self
            .session
            .strictness
            .allowance(basis.tolerances().numerical.feasibility.primal);

        let mut step_count = 0_u32;
        loop {
            if (step_count & 63) == 0 && cancelled(cancel) {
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

#[cfg(test)]
pub(crate) mod tests;
