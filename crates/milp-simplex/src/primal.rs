//! Two-phase bounded primal simplex engine coordinator.
//!
//! Coordinates startup (crash/slack basis factorisation and initial primal/dual evaluation),
//! long-step piecewise-linear Phase I infeasibility minimization (`phase`), Harris/EXPAND Phase II
//! optimization with Steepest-Edge / Devex pricing (`pricing`, `ratio`), deterministic
//! anti-degeneracy perturbation (`perturbation`), Zobrist cycle guard with bounded Bland bursts,
//! unperturbed polish (`acceptance`), chunked `DetClock` resumption, and optional active-column
//! column subset masking (`partition::ColumnScope`) for outer sifting.
//!
//! # References
//!
//! - István Maros (2003). Computational Techniques of the Simplex Method. International Series in Operations Research & Management Science 61. Kluwer, Boston.
//! - John J. Forrest, Donald Goldfarb (1992). Steepest-edge simplex algorithms for linear programming. Mathematical Programming 57(1-3):341-374.
//! - Philip E. Gill, Walter Murray, Michael A. Saunders, Margaret H. Wright (1989). A practical anti-cycling procedure for linearly constrained optimization. Mathematical Programming 45(1-3):437-474.

pub(crate) mod acceptance;
pub(crate) mod iteration;
pub(crate) mod long_step;
pub(crate) mod perturbation;
pub(crate) mod phase;
pub(crate) mod pricing;
pub(crate) mod ratio;
pub(crate) mod weights;

use std::sync::atomic::{AtomicBool, Ordering};

use milp_core::clock;

use crate::basis::{self, inverse, recovery, verification};
use crate::bound::vertex;
use crate::cert as certificate;
use crate::counter::{self, diagnostics as counter_diag};
use crate::dual::{self, iteration as dual_iter};
use crate::factor::policy as factor_policy;
use crate::model;
use crate::state::{self, domain, partition};
use crate::{policy, scale, session, slot, solve};

pub(super) const BLAND_BURST_LEN: u32 = 32;
pub(super) const UNPERTURBED_BLAND_STREAK: u32 = 64;
pub(super) const UNPERTURBED_STALL_LIMIT: u32 = 2_048;
pub(super) const SAFE_STEER_STEP_CAP: f64 = 1e8;
const MAX_UNCONFIRMED_REFINES: u8 = 2;

#[inline]
pub(super) fn cancelled(cancel: Option<&AtomicBool>) -> bool {
    cancel.is_some_and(|flag| flag.load(Ordering::Relaxed))
}

/// Solve environment borrowed from [`session::Session`] when driving primal iterations.
pub(crate) struct RunEnv<'a> {
    pub(crate) model: &'a model::Model,
    pub(crate) scaling: &'a scale::Scaling,
    pub(crate) counters: &'a mut counter::Counters,
    pub(crate) cancel: Option<&'a AtomicBool>,
}

/// Tracks whether column-level deferrals were already cleared once on the current vertex before
/// spending basis-wide tabu recovery resets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ColTabuRetry {
    Idle,
    ClearedOnce,
}

/// Resumable sub-stage of primal basis startup population (`start_populate_scoped`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PopulateStage {
    SeedWeights { next_idx: u32 },
    Primals,
    PhaseAndDuals,
    Perturbation,
    Complete,
}

/// How the next [`Primal::begin`] initializes startup population stages.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StartupPopulate {
    /// Full startup: reseed edge weights and repopulate primals, phase, and duals.
    Full,
    /// Pure objective replacement on an unchanged factored basis: preserve edge weights and
    /// resume startup population at the given [`PopulateStage`].
    PreserveWeights(PopulateStage),
}

/// Top-level primal simplex engine state carried across chunk resumes and hot-start holds.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Primal {
    pub(super) phase: phase::PhaseState,
    pub(super) pricing: pricing::Pricing,
    pub(super) expand: ratio::ExpandState,
    pub(super) ratio_scratch: long_step::RatioScratch,
    pub(super) perturbation: perturbation::Perturbation,
    pub(super) budget: basis::Budget,
    pub(super) debt: dual_iter::Debt,
    pub(super) strictness: verification::Strictness,
    refine_attempts: u8,
    vertex_confirmation: solve::solution::VertexConfirmation,
    pub(super) retry: verification::Retry,
    unscaled: verification::Unscaled,
    pending_diagnostics: counter_diag::Diagnostics,
    held: Option<verification::Held>,
    pub(super) bland_remaining: u32,
    pub(super) previous_basis_fingerprint: state::partition::Fingerprint,
    pub(super) rebuilds_since_polish: u32,
    clocked_touched: counter::Touched,
    clocked_work: counter::ClockWorkDeltas,
    pub(super) pivot_rejects: u32,
    pub(super) col_tabu_retried: ColTabuRetry,
    pub(super) phase1_dual_scale: f64,
    pub(super) degen_unperturbed_streak: u32,
    pub(super) unperturbed_stall_pivots: u32,
    pub(super) unperturbed_best_obj: f64,
    populate_stage: PopulateStage,
    startup_populate: StartupPopulate,
}

/// Lean snapshot of the primal solver state restored by a hold, omitting ratio scratch,
/// work budgets, and pending clock deltas.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct HeldPrimal {
    phase: phase::PhaseState,
    pricing: pricing::Pricing,
    expand: ratio::ExpandState,
    perturbation: perturbation::Perturbation,
    debt: dual_iter::Debt,
    strictness: verification::Strictness,
    refine_attempts: u8,
    vertex_confirmation: solve::solution::VertexConfirmation,
    retry: verification::Retry,
    unscaled: verification::Unscaled,
    pending_diagnostics: counter_diag::Diagnostics,
    held: Option<verification::Held>,
    bland_remaining: u32,
    phase1_dual_scale: f64,
    degen_unperturbed_streak: u32,
    unperturbed_stall_pivots: u32,
    unperturbed_best_obj: f64,
}

impl HeldPrimal {
    pub(crate) fn footprint(&self) -> u64 {
        self.pricing.footprint()
    }
}

impl Primal {
    pub(crate) fn new(scaling: &scale::Scaling, settings: policy::SimplexPolicy) -> Primal {
        let total_vars = scaling.structurals().saturating_add(scaling.rows());
        Primal {
            phase: phase::PhaseState::new(scaling.rows()),
            pricing: pricing::Pricing::new(total_vars, settings.primal_pricing),
            expand: ratio::ExpandState::new(settings.numerical.feasibility.primal),
            ratio_scratch: long_step::RatioScratch::default(),
            perturbation: perturbation::Perturbation::new(settings.perturbation),
            budget: basis::Budget::new(solve::Pivots::new(0), basis::Work::NONE),
            debt: dual_iter::Debt::default(),
            strictness: verification::Strictness::Loose,
            refine_attempts: 0,
            vertex_confirmation: solve::solution::VertexConfirmation::Confirmed,
            retry: verification::Retry::default(),
            unscaled: verification::Unscaled::default(),
            pending_diagnostics: counter_diag::Diagnostics::default(),
            held: None,
            bland_remaining: 0,
            previous_basis_fingerprint: state::partition::Fingerprint::default(),
            rebuilds_since_polish: 0,
            clocked_touched: counter::Touched::default(),
            clocked_work: counter::ClockWorkDeltas::default(),
            pivot_rejects: 0,
            col_tabu_retried: ColTabuRetry::Idle,
            phase1_dual_scale: 0.5,
            degen_unperturbed_streak: 0,
            unperturbed_stall_pivots: 0,
            unperturbed_best_obj: f64::INFINITY,
            populate_stage: PopulateStage::SeedWeights { next_idx: 0 },
            startup_populate: StartupPopulate::Full,
        }
    }

    pub(crate) fn grow(&mut self, scaling: &scale::Scaling) {
        let total_vars = scaling.structurals().saturating_add(scaling.rows());
        self.phase.grow(scaling.rows());
        self.pricing.grow(total_vars);
        self.populate_stage = PopulateStage::SeedWeights { next_idx: 0 };
        self.startup_populate = StartupPopulate::Full;
    }

    pub(crate) fn invalidate_after_mutation(&mut self, scaling: &scale::Scaling) {
        self.grow(scaling);
        self.phase.set_phase_ii();
        let vars = scaling.structurals().saturating_add(scaling.rows());
        self.pricing.reset_after_mutation(vars);
        self.perturbation.begin();
        self.previous_basis_fingerprint = state::partition::Fingerprint::default();
        self.populate_stage = PopulateStage::SeedWeights { next_idx: 0 };
        self.startup_populate = StartupPopulate::Full;
    }

    /// Prepares primal pricing/search state for a pure objective replacement on an unchanged
    /// factored basis, preserving initialized edge weights when valid.
    pub(crate) fn prepare_for_objective_replace(&mut self, scaling: &scale::Scaling) {
        let vars = scaling.structurals().saturating_add(scaling.rows());
        if self.pricing.vars_len() != vars as usize
            || matches!(self.populate_stage, PopulateStage::SeedWeights { .. })
            || self.pricing.has_pending_weight_reset()
        {
            self.invalidate_after_mutation(scaling);
            return;
        }
        self.pricing.reset_for_objective_replace(vars);
        self.previous_basis_fingerprint = state::partition::Fingerprint::default();
        let resume_stage =
            if self.perturbation.is_active() || self.populate_stage == PopulateStage::Primals {
                self.phase.set_phase_ii();
                PopulateStage::Primals
            } else if self.phase.mode() == phase::PhaseMode::PhaseI
                || self.populate_stage != PopulateStage::Complete
            {
                PopulateStage::PhaseAndDuals
            } else {
                PopulateStage::Perturbation
            };
        self.startup_populate = StartupPopulate::PreserveWeights(resume_stage);
    }

    /// Marks basic primals and phase state stale after bound or row-activation mutations while
    /// preserving knowledge that edge weights were already seeded for the current basis.
    pub(crate) fn invalidate_primals_for_box_change(&mut self) {
        self.startup_populate = StartupPopulate::Full;
        if !matches!(self.populate_stage, PopulateStage::SeedWeights { .. }) {
            self.populate_stage = PopulateStage::Primals;
        }
    }

    /// Clears objective-replacement warmth after a peer engine (`Dual` or `Sifting`) ran and may
    /// have altered the basis partition.
    pub(crate) fn invalidate_from_peer_engine(&mut self) {
        self.reset_populate();
    }

    #[cfg(test)]
    pub(crate) fn edge_weights(&self) -> &[f64] {
        self.pricing.weights_ref().values()
    }

    #[cfg(test)]
    pub(crate) fn preserves_weights_next_begin(&self) -> bool {
        matches!(self.startup_populate, StartupPopulate::PreserveWeights(_))
    }

    pub(crate) fn set_perturbation(&mut self, setting: policy::Perturbation) {
        self.perturbation.set_setting(setting);
    }

    pub(crate) fn reset_populate(&mut self) {
        self.populate_stage = PopulateStage::SeedWeights { next_idx: 0 };
        self.startup_populate = StartupPopulate::Full;
    }

    pub(crate) fn footprint(&self) -> u64 {
        self.pricing.footprint()
    }

    pub(crate) fn capture_hold(&self) -> HeldPrimal {
        HeldPrimal {
            phase: self.phase.clone(),
            pricing: self.pricing.clone(),
            expand: self.expand,
            perturbation: self.perturbation.clone(),
            debt: self.debt,
            strictness: self.strictness,
            refine_attempts: self.refine_attempts,
            vertex_confirmation: self.vertex_confirmation,
            retry: self.retry,
            unscaled: self.unscaled,
            pending_diagnostics: self.pending_diagnostics,
            held: self.held,
            bland_remaining: self.bland_remaining,
            phase1_dual_scale: self.phase1_dual_scale,
            degen_unperturbed_streak: self.degen_unperturbed_streak,
            unperturbed_stall_pivots: self.unperturbed_stall_pivots,
            unperturbed_best_obj: self.unperturbed_best_obj,
        }
    }

    pub(crate) fn overwrite_hold(&self, held: &mut HeldPrimal) {
        held.phase.clone_from(&self.phase);
        held.pricing.clone_from(&self.pricing);
        held.expand = self.expand;
        held.perturbation.clone_from(&self.perturbation);
        held.debt = self.debt;
        held.strictness = self.strictness;
        held.refine_attempts = self.refine_attempts;
        held.vertex_confirmation = self.vertex_confirmation;
        held.retry = self.retry;
        held.unscaled = self.unscaled;
        held.pending_diagnostics = self.pending_diagnostics;
        held.held = self.held;
        held.bland_remaining = self.bland_remaining;
        held.phase1_dual_scale = self.phase1_dual_scale;
        held.degen_unperturbed_streak = self.degen_unperturbed_streak;
        held.unperturbed_stall_pivots = self.unperturbed_stall_pivots;
        held.unperturbed_best_obj = self.unperturbed_best_obj;
    }

    pub(crate) fn resume_hold(&mut self, held: &HeldPrimal) {
        self.phase.clone_from(&held.phase);
        self.pricing.clone_from(&held.pricing);
        self.expand = held.expand;
        self.perturbation.clone_from(&held.perturbation);
        self.debt = held.debt;
        self.strictness = held.strictness;
        self.refine_attempts = held.refine_attempts;
        self.vertex_confirmation = held.vertex_confirmation;
        self.retry = held.retry;
        self.unscaled = held.unscaled;
        self.pending_diagnostics = held.pending_diagnostics;
        self.held = held.held;
        self.bland_remaining = held.bland_remaining;
        self.phase1_dual_scale = held.phase1_dual_scale;
        self.degen_unperturbed_streak = held.degen_unperturbed_streak;
        self.unperturbed_stall_pivots = held.unperturbed_stall_pivots;
        self.unperturbed_best_obj = held.unperturbed_best_obj;
        self.reset_populate();
    }

    pub(crate) fn carry(&mut self, old: &Primal) {
        let mut owed = old.debt;
        self.debt.owe(owed.settle());
    }

    pub(crate) fn vertex_confirmation(&self) -> solve::solution::VertexConfirmation {
        self.vertex_confirmation
    }

    pub(crate) fn scope(&self) -> vertex::Scope {
        match self.retry {
            verification::Retry::Idle { .. } => vertex::Scope::ByWidth,
            verification::Retry::Active { .. } => vertex::Scope::Always,
        }
    }

    pub(crate) fn held(&self, binding: certificate::Binding) -> Option<milp_exact::value::Value> {
        self.held.and_then(|held| held.value(binding))
    }

    pub(crate) fn hold(&mut self, held: Option<verification::Held>) {
        self.held = held;
    }

    pub(crate) fn retrying(&self) -> bool {
        self.retry.exponent().is_some()
    }

    pub(crate) fn begin(&mut self, basis: &mut basis::Basis, pivots: solve::Pivots) {
        basis.begin();
        self.budget = basis::Budget::new(pivots, self.debt.settle());
        self.expand
            .reset(basis.tolerances().numerical.feasibility.primal);
        self.perturbation.begin();
        self.strictness = if basis.tolerances().numerical.feasibility.primal <= 1e-10 {
            verification::Strictness::Strict
        } else {
            verification::Strictness::Loose
        };
        self.refine_attempts = 0;
        self.vertex_confirmation = solve::solution::VertexConfirmation::Confirmed;
        self.retry = verification::Retry::default();
        self.held = None;
        self.bland_remaining = 0;
        self.previous_basis_fingerprint = state::partition::Fingerprint::default();
        self.rebuilds_since_polish = 0;
        self.pivot_rejects = 0;
        self.col_tabu_retried = ColTabuRetry::Idle;
        self.phase1_dual_scale = 0.5;
        self.degen_unperturbed_streak = 0;
        self.unperturbed_stall_pivots = 0;
        self.unperturbed_best_obj = f64::INFINITY;
        self.populate_stage = match self.startup_populate {
            StartupPopulate::Full => PopulateStage::SeedWeights { next_idx: 0 },
            StartupPopulate::PreserveWeights(stage) => stage,
        };
        self.startup_populate = StartupPopulate::Full;
    }

    pub(crate) fn proceed(
        &mut self,
        state: &mut state::State,
        counters: &mut counter::Counters,
        pivots: solve::Pivots,
    ) {
        self.budget = basis::Budget::new(pivots, self.debt.settle());
        self.retry.resume(state, counters);
    }

    pub(crate) fn start(
        &mut self,
        basis: &mut basis::Basis,
        state: &mut state::State,
        env: RunEnv<'_>,
        clock: &mut clock::DetClock,
    ) -> Result<dual::StartOutcome, session::InvariantError> {
        self.start_scoped(basis, state, env, partition::ColumnScope::All, clock)
    }

    /// Initializes primal basis, weights, primal iterate, and initial Phase I/II duals restricted
    /// to `scope` so working-set sifting startup avoids scanning inactive columns.
    pub(crate) fn start_scoped(
        &mut self,
        basis: &mut basis::Basis,
        state: &mut state::State,
        mut env: RunEnv<'_>,
        scope: partition::ColumnScope<'_>,
        clock: &mut clock::DetClock,
    ) -> Result<dual::StartOutcome, session::InvariantError> {
        let factor_out = self.start_factor_only(basis, state, &mut env, clock)?;
        if factor_out != dual::StartOutcome::Started {
            return Ok(factor_out);
        }
        self.start_populate_scoped(basis, state, env, scope, clock)
    }

    /// Runs initial LU basis factorization for primal start before seeding edge weights and duals.
    pub(crate) fn start_factor_only(
        &mut self,
        basis: &mut basis::Basis,
        state: &mut state::State,
        env: &mut RunEnv<'_>,
        clock: &mut clock::DetClock,
    ) -> Result<dual::StartOutcome, session::InvariantError> {
        basis.settle_copied(clock);
        if cancelled(env.cancel) {
            return Ok(dual::StartOutcome::Cancelled);
        }
        let _ = self.budget.poll_clock(clock);
        if clock.is_frame_expired() {
            return Ok(dual::StartOutcome::Budget);
        }

        let vars = state.partition().vars();
        if basis.inverse().status() == inverse::Status::Unfactored {
            self.populate_stage = PopulateStage::SeedWeights { next_idx: 0 };
            basis.distrust();
            let mut adapter = acceptance::PricingAdapter::new(&mut self.pricing, vars);
            let Some(work) = basis.refactor(
                state,
                env.scaling,
                env.counters,
                &mut adapter,
                None,
                env.cancel,
            )?
            else {
                return Ok(dual::StartOutcome::Cancelled);
            };
            self.budget.charge(work);
            self.flush_touched_to_clock(basis, clock);
            let _ = self.budget.poll_clock(clock);
            if clock.is_frame_expired() {
                basis.distrust();
                return Ok(dual::StartOutcome::Budget);
            }
        }
        Ok(dual::StartOutcome::Started)
    }

    /// Populates edge weights, primal iterate, and initial Phase I/II duals restricted to `scope`
    /// once `basis` is factored, resuming step-by-step on `Budget` without repeating completed work.
    pub(crate) fn start_populate_scoped(
        &mut self,
        basis: &mut basis::Basis,
        state: &mut state::State,
        env: RunEnv<'_>,
        scope: partition::ColumnScope<'_>,
        clock: &mut clock::DetClock,
    ) -> Result<dual::StartOutcome, session::InvariantError> {
        loop {
            if cancelled(env.cancel) {
                return Ok(dual::StartOutcome::Cancelled);
            }
            match self.populate_stage {
                PopulateStage::SeedWeights { mut next_idx } => {
                    if next_idx == 0 {
                        basis.recovery_mut().begin(state.partition());
                    }
                    let done = self.pricing.seed_weights_chunk_scoped(
                        env.scaling,
                        state,
                        scope,
                        &mut next_idx,
                    )?;
                    self.populate_stage = if done {
                        PopulateStage::Primals
                    } else {
                        PopulateStage::SeedWeights { next_idx }
                    };
                    self.flush_touched_to_clock(basis, clock);
                    let _ = self.budget.poll_clock(clock);
                    if clock.is_frame_expired() {
                        basis.distrust();
                        return Ok(dual::StartOutcome::Budget);
                    }
                }
                PopulateStage::Primals => {
                    state.restore_costs();
                    basis.recompute_primals(env.scaling, state)?;
                    if basis.tolerances().numerical.feasibility.primal <= 1e-10 {
                        basis.refine_primals(env.scaling, state)?;
                    }
                    self.populate_stage = PopulateStage::PhaseAndDuals;
                    self.flush_touched_to_clock(basis, clock);
                    let _ = self.budget.poll_clock(clock);
                    if clock.is_frame_expired() {
                        basis.distrust();
                        return Ok(dual::StartOutcome::Budget);
                    }
                }
                PopulateStage::PhaseAndDuals => {
                    let allowance = self
                        .strictness
                        .allowance(basis.tolerances().numerical.feasibility.primal);
                    let in_phase1 = self
                        .phase
                        .rebuild_from_primal(env.model, state, allowance)?;
                    if in_phase1 {
                        self.phase.price_phase1(basis, env.scaling, state, scope)?;
                        self.populate_stage = PopulateStage::Complete;
                    } else {
                        let _ = basis.recompute_duals_scoped(state, env.scaling, scope)?;
                        self.populate_stage = PopulateStage::Perturbation;
                    }
                    self.flush_touched_to_clock(basis, clock);
                    let _ = self.budget.poll_clock(clock);
                    if clock.is_frame_expired() {
                        basis.distrust();
                        return Ok(dual::StartOutcome::Budget);
                    }
                }
                PopulateStage::Perturbation => {
                    let primal_tol = basis.tolerances().numerical.feasibility.primal;
                    if self
                        .perturbation
                        .should_activate(phase::PhaseMode::PhaseII, primal_tol)
                    {
                        self.perturbation.apply_phase2(
                            env.model,
                            env.scaling,
                            state,
                            basis,
                            clock,
                        )?;
                    }
                    self.populate_stage = PopulateStage::Complete;
                    self.flush_touched_to_clock(basis, clock);
                    let _ = self.budget.poll_clock(clock);
                    if clock.is_frame_expired() {
                        basis.distrust();
                        return Ok(dual::StartOutcome::Budget);
                    }
                }
                PopulateStage::Complete => return Ok(dual::StartOutcome::Started),
            }
        }
    }

    pub(crate) fn iterate(
        &mut self,
        basis: &mut basis::Basis,
        state: &mut state::State,
        env: RunEnv<'_>,
        clock: &mut clock::DetClock,
    ) -> Result<dual_iter::Exit, session::InvariantError> {
        self.iterate_filtered(basis, state, env, None, clock)
    }

    /// Runs primal simplex iterations restricted to an explicit [`partition::ColumnScope`].
    pub(crate) fn iterate_scoped(
        &mut self,
        basis: &mut basis::Basis,
        state: &mut state::State,
        env: RunEnv<'_>,
        scope: partition::ColumnScope<'_>,
        clock: &mut clock::DetClock,
    ) -> Result<dual_iter::Exit, session::InvariantError> {
        let before = env.counters.pivots;
        let mut env = env;
        let exit = self.pivots(basis, state, &mut env, scope, clock)?;
        self.retry = self
            .retry
            .pivoted(env.counters.pivots.saturating_sub(before));

        if matches!(
            exit,
            dual_iter::Exit::Trouble(_) | dual_iter::Exit::Cancelled
        ) {
            basis.distrust();
        }
        Ok(exit)
    }

    /// Runs primal simplex iterations optionally restricted to active structural columns in
    /// `active_mask` (supports outer column sifting without duplicating pricing or ratio logic).
    pub(crate) fn iterate_filtered(
        &mut self,
        basis: &mut basis::Basis,
        state: &mut state::State,
        env: RunEnv<'_>,
        active_mask: Option<&[bool]>,
        clock: &mut clock::DetClock,
    ) -> Result<dual_iter::Exit, session::InvariantError> {
        let scope = partition::ColumnScope::from_mask(active_mask);
        self.iterate_scoped(basis, state, env, scope, clock)
    }

    /// Registers a newly admitted sifting column's edge weight cleanly without resetting existing
    /// working-set weights.
    pub(crate) fn admit_sifted_column(&mut self, var: slot::Var, norm_sq: f64) {
        self.pricing.admit_column(var, norm_sq);
    }

    /// Invalidates cached primal shortlist candidates and resets cyclic pricing sweep for `vars`.
    pub(crate) fn reset_sifting_pricing(&mut self, vars: u32) {
        self.pricing.invalidate_shortlist(vars);
    }

    /// Returns current primal simplex phase (`PhaseI` or `PhaseII`).
    pub(crate) fn phase_mode(&self) -> phase::PhaseMode {
        self.phase.mode()
    }

    /// Forces localized Phase II cost/RHS perturbation onto primal state and recomputes duals for
    /// `scope` when an outer sifting round stagnates degenerately.
    pub(crate) fn force_localized_perturbation(
        &mut self,
        basis: &mut basis::Basis,
        state: &mut state::State,
        env: RunEnv<'_>,
        scope: partition::ColumnScope<'_>,
        clock: &mut clock::DetClock,
    ) -> Result<(), session::InvariantError> {
        if self.phase.mode() == phase::PhaseMode::PhaseII && !self.perturbation.is_active() {
            self.perturbation
                .apply_phase2(env.model, env.scaling, state, basis, clock)?;
            let _ = basis.recompute_duals_scoped(state, env.scaling, scope)?;
        }
        Ok(())
    }

    /// Records external scan work from outer sifting onto [`clock::DetClock`] and checks budget expiry.
    pub(crate) fn record_external_scan_poll(
        &mut self,
        basis: &mut basis::Basis,
        ops: u64,
        clock: &mut clock::DetClock,
    ) -> bool {
        self.pricing.record_external_scans(ops, clock);
        self.flush_touched_to_clock(basis, clock);
        self.budget.poll_clock(clock)
    }

    /// Re-computes `B^{-T} w_B` into `basis.workspace().rho()` for Farkas ray certification.
    pub(crate) fn prepare_farkas_ray(
        &mut self,
        basis: &mut basis::Basis,
    ) -> Result<bool, session::InvariantError> {
        self.phase.prepare_farkas_ray(basis)
    }

    pub(crate) fn leave(
        &mut self,
        basis: &mut basis::Basis,
        state: &mut state::State,
        counters: &mut counter::Counters,
        _ending: Option<counter_diag::Ending>,
        clock: &mut clock::DetClock,
    ) {
        self.flush_touched_to_clock(basis, clock);
        let _ = self.budget.poll_clock(clock);
        self.retry.leave(state, counters);
        let diagnostics = self.drain_diagnostics(basis);
        self.pending_diagnostics.absorb(&diagnostics);
    }

    pub(crate) fn take_diagnostics(
        &mut self,
        basis: &mut basis::Basis,
    ) -> counter_diag::Diagnostics {
        let mut out = std::mem::take(&mut self.pending_diagnostics);
        out.absorb(&self.drain_diagnostics(basis));
        out
    }

    pub(crate) fn check(
        &mut self,
        basis: &mut basis::Basis,
        state: &mut state::State,
        scaling: &scale::Scaling,
    ) -> Result<verification::Ruling, session::InvariantError> {
        let ruling =
            acceptance::check_unscaled(basis, state, scaling, &self.retry, &mut self.unscaled)?;
        if ruling == verification::Ruling::Recheck {
            basis.distrust();
        }
        Ok(ruling)
    }

    pub(crate) fn retry(
        &mut self,
        basis: &mut basis::Basis,
        state: &mut state::State,
        env: RunEnv<'_>,
        exponent: i32,
        clock: &mut clock::DetClock,
    ) -> Result<dual::StartOutcome, session::InvariantError> {
        let vars = state.partition().vars();
        let pass = state.rescale_costs(exponent);
        self.budget.charge(basis::Work::entries(pass.count()));
        self.retry = self.retry.round(exponent);
        basis.recompute_duals(state, env.scaling)?;
        self.pricing.invalidate_shortlist(vars);
        self.perturbation.disable_for_polish();
        self.flush_touched_to_clock(basis, clock);
        let _ = self.budget.poll_clock(clock);
        if clock.is_frame_expired() {
            return Ok(dual::StartOutcome::Budget);
        }
        let _ = env.model;
        Ok(dual::StartOutcome::Started)
    }

    pub(crate) fn unconfirmed(
        &mut self,
        basis: &mut basis::Basis,
        state: &mut state::State,
        env: RunEnv<'_>,
    ) -> Result<verification::Settlement, session::InvariantError> {
        let tolerances = basis.tolerances();
        let vars = state.partition().vars();
        let mut env = env;
        match self.strictness {
            verification::Strictness::Loose | verification::Strictness::Strict => {
                self.strictness = verification::Strictness::Strict;
                if let Some(cancel_stop) = self.refactor_clean_for_vertex(basis, state, &mut env)? {
                    return Ok(cancel_stop);
                }
                let allowance = self
                    .strictness
                    .allowance(tolerances.numerical.feasibility.primal);
                if self
                    .phase
                    .rebuild_from_primal(env.model, state, allowance)?
                {
                    self.phase.price_phase1(
                        basis,
                        env.scaling,
                        state,
                        partition::ColumnScope::All,
                    )?;
                    self.pricing.invalidate_shortlist(vars);
                    self.bland_remaining = BLAND_BURST_LEN;
                    return Ok(verification::Settlement::Continue);
                }
                if let Some(settled) = self.refine_for_vertex(basis, state, &mut env, allowance)? {
                    return Ok(settled);
                }
                let retreated = verification::retreat_steering(
                    env.model,
                    state,
                    tolerances.numerical.feasibility.dual,
                )?;
                if retreated > 0 {
                    self.strictness = verification::Strictness::Retreated;
                    basis.recompute_primals(env.scaling, state)?;
                    basis.refine_primals(env.scaling, state)?;
                    basis.recompute_duals(state, env.scaling)?;
                    self.pricing.invalidate_shortlist(vars);
                    return Ok(verification::Settlement::Continue);
                }
                self.settle_steered_vertex(env.model, state, tolerances.numerical.feasibility.dual)
            }
            verification::Strictness::Retreated => {
                let allowance = self
                    .strictness
                    .allowance(tolerances.numerical.feasibility.primal);
                if let Some(settled) = self.refine_for_vertex(basis, state, &mut env, allowance)? {
                    return Ok(settled);
                }
                self.settle_steered_vertex(env.model, state, tolerances.numerical.feasibility.dual)
            }
        }
    }

    fn refactor_clean_for_vertex(
        &mut self,
        basis: &mut basis::Basis,
        state: &mut state::State,
        env: &mut RunEnv<'_>,
    ) -> Result<Option<verification::Settlement>, session::InvariantError> {
        let vars = state.partition().vars();
        if basis.inverse().status() == inverse::Status::Unfactored
            || basis.inverse().updates() > 0
            || basis.inverse().stale()
        {
            let mut adapter = acceptance::PricingAdapter::new(&mut self.pricing, vars);
            let Some(work) = basis.refactor(
                state,
                env.scaling,
                env.counters,
                &mut adapter,
                Some(factor_policy::Reason::PossiblyOptimal),
                env.cancel,
            )?
            else {
                return Ok(Some(verification::Settlement::Stop(
                    solve::Cause::Cancelled,
                )));
            };
            self.budget.charge(work);
            basis.recompute_primals(env.scaling, state)?;
            basis.recompute_duals(state, env.scaling)?;
            self.pricing.invalidate_shortlist(vars);
        }
        Ok(None)
    }

    fn refine_for_vertex(
        &mut self,
        basis: &mut basis::Basis,
        state: &mut state::State,
        env: &mut RunEnv<'_>,
        allowance: domain::Allowance,
    ) -> Result<Option<verification::Settlement>, session::InvariantError> {
        if self.refine_attempts >= MAX_UNCONFIRMED_REFINES {
            return Ok(None);
        }
        self.refine_attempts = self.refine_attempts.saturating_add(1);
        let vars = state.partition().vars();
        if self.refine_attempts > 1 {
            let _ = basis.inverse_mut().tighten();
        }
        let mut adapter = acceptance::PricingAdapter::new(&mut self.pricing, vars);
        let verify_env = basis::VerifyEnv {
            state,
            scaling: env.scaling,
            counters: env.counters,
            cancel: env.cancel,
        };
        let verified = basis.verify_primal(
            verify_env,
            &mut adapter,
            &mut self.budget,
            factor_policy::Reason::PossiblyOptimal,
        )?;
        match verified {
            basis::Verified::Cancelled => {
                return Ok(Some(verification::Settlement::Stop(
                    solve::Cause::Cancelled,
                )));
            }
            basis::Verified::Trouble(trouble) => {
                return Ok(Some(verification::Settlement::Stop(
                    solve::Cause::Numerical(trouble),
                )));
            }
            basis::Verified::Trusted(_) | basis::Verified::Carried => {}
        }

        basis.refine_primals(env.scaling, state)?;
        basis.recompute_duals(state, env.scaling)?;
        if self
            .phase
            .rebuild_from_primal(env.model, state, allowance)?
        {
            self.phase
                .price_phase1(basis, env.scaling, state, partition::ColumnScope::All)?;
            self.bland_remaining = BLAND_BURST_LEN;
        }
        self.pricing.invalidate_shortlist(vars);
        Ok(Some(verification::Settlement::Continue))
    }

    pub(crate) fn uncertified(
        &mut self,
        basis: &mut basis::Basis,
        position: slot::Position,
        model: &model::Model,
        env: basis::VerifyEnv<'_>,
        clock: &mut clock::DetClock,
    ) -> Result<Option<solve::Cause>, session::InvariantError> {
        let reason = factor_policy::Reason::PossiblyInfeasible;
        env.counters.uncertified();
        match basis.recovery_mut().uncertified(position) {
            recovery::Uncertified::Forbid => {
                Ok(Some(solve::Cause::Numerical(basis.recovery().trouble())))
            }
            recovery::Uncertified::Retry => {
                basis.distrust();
                let _ = basis.inverse_mut().tighten();
                let state = env.state;
                let scaling = env.scaling;
                let counters = env.counters;
                let cancel = env.cancel;
                let vars = state.partition().vars();
                let partition = state.partition().clone();
                let mut adapter = acceptance::PricingAdapter::new(&mut self.pricing, vars);
                let verify_env = basis::VerifyEnv {
                    state,
                    scaling,
                    counters,
                    cancel,
                };
                let verified =
                    basis.verify_primal(verify_env, &mut adapter, &mut self.budget, reason)?;
                if let Some(stop) = basis.recovery_mut().rebuilt(verified, &partition) {
                    return Ok(Some(match stop {
                        recovery::RebuildStop::Trouble(trouble) => solve::Cause::Numerical(trouble),
                        recovery::RebuildStop::Cancelled => solve::Cause::Cancelled,
                    }));
                }
                basis.refine_primals(scaling, state)?;
                let primal_tol = basis.tolerances().numerical.feasibility.primal;
                let allowance = self.strictness.allowance(primal_tol);
                if !self.phase.rebuild_from_primal(model, state, allowance)? {
                    let run_env = RunEnv {
                        model,
                        scaling,
                        counters,
                        cancel,
                    };
                    self.handoff_to_phase2(
                        basis,
                        state,
                        (&run_env, partition::ColumnScope::All),
                        clock,
                    )?;
                } else {
                    self.phase
                        .price_phase1(basis, scaling, state, partition::ColumnScope::All)?;
                }
                self.pricing.invalidate_shortlist(vars);
                self.bland_remaining = BLAND_BURST_LEN;
                Ok(None)
            }
        }
    }

    pub(crate) fn take_touched(&mut self, basis: &mut basis::Basis) -> counter::Touched {
        let mut out = std::mem::take(&mut self.clocked_touched);
        let mut raw = basis.take_touched();
        let ops = self.pricing.take_work_ops();
        let scan_ph = self.phase.take_scan_work();
        raw.linear.chuzr = raw
            .linear
            .chuzr
            .saturating_add(ops.chuzr_scans)
            .saturating_add(scan_ph);
        out.absorb(raw);
        out
    }

    fn settle_steered_vertex(
        &mut self,
        model: &model::Model,
        state: &state::State,
        dual_tol: f64,
    ) -> Result<verification::Settlement, session::InvariantError> {
        let settled = verification::settle_steered(model, state, dual_tol)?;
        if settled == verification::Settlement::Settled {
            self.vertex_confirmation = solve::solution::VertexConfirmation::SteeredSurrogate;
        }
        Ok(settled)
    }

    pub(crate) fn flush_touched_to_clock(
        &mut self,
        basis: &mut basis::Basis,
        clock: &mut clock::DetClock,
    ) {
        basis.settle_copied(clock);
        let mut raw = basis.take_touched();
        let ops = self.pricing.take_work_ops();
        let phase_scan = self.phase.take_scan_work();
        raw.linear.chuzr = raw
            .linear
            .chuzr
            .saturating_add(ops.chuzr_scans)
            .saturating_add(phase_scan);
        let deltas = basis.take_clock_work_deltas();

        self.clocked_touched.absorb(raw);
        self.clocked_work.absorb(deltas);

        let engine_ops = raw
            .solves()
            .saturating_add(raw.linear.kernel)
            .saturating_add(raw.passes.recomputed)
            .saturating_add(ops.unclocked_scans);
        if engine_ops > 0 {
            clock.record(clock::CounterFamily::Engine, engine_ops);
        }
        let clock_scan_ops = ops.unclocked_scans.saturating_add(phase_scan);
        if clock_scan_ops > 0 {
            clock.record(clock::CounterFamily::Scan, clock_scan_ops);
        }
        let factor_ops = deltas.factor_ops();
        if factor_ops > 0 {
            clock.record(clock::CounterFamily::Factorisation, factor_ops);
        }
        let update_ops = deltas.update_ops().saturating_add(ops.updates);
        if update_ops > 0 {
            clock.record(clock::CounterFamily::Update, update_ops);
        }
    }

    fn drain_diagnostics(&mut self, basis: &mut basis::Basis) -> counter_diag::Diagnostics {
        let mut diag = counter_diag::Diagnostics::default();
        basis.drain_into(&mut diag);
        self.unscaled.drain_into(&mut diag);
        diag
    }
}

#[cfg(test)]
#[path = "primal/tests.rs"]
mod tests;
