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
mod engine_state;
pub(crate) mod iteration;
pub(crate) mod long_step;
pub(crate) mod perturbation;
pub(crate) mod phase;
mod phase_transition;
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

use engine_state::{ClockedStats, PrimalCore, RunState, StallState, VerifyState};

/// Top-level primal simplex engine state carried across chunk resumes and hot-start holds.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Primal {
    pub(in crate::primal) core: PrimalCore,
    pub(in crate::primal) verify: VerifyState,
    pub(in crate::primal) stall: StallState,
    pub(in crate::primal) run: RunState,
    clocked: ClockedStats,
}

/// Lean snapshot of the primal solver state restored by a hold, omitting ratio scratch,
/// work budgets, and pending clock deltas.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct HeldPrimal {
    core: PrimalCore,
    verify: VerifyState,
    stall: StallState,
}

impl HeldPrimal {
    pub(crate) fn footprint(&self) -> u64 {
        self.core.pricing.footprint()
    }
}

impl Primal {
    pub(crate) fn new(scaling: &scale::Scaling, settings: policy::SimplexPolicy) -> Primal {
        let total_vars = scaling.structurals().saturating_add(scaling.rows());
        Primal {
            core: PrimalCore {
                phase: phase::PhaseState::new(scaling.rows()),
                pricing: pricing::Pricing::new(total_vars, settings.primal_pricing),
                expand: ratio::ExpandState::new(settings.numerical.feasibility.primal),
                perturbation: perturbation::Perturbation::new(settings.perturbation),
                debt: dual_iter::Debt::default(),
            },
            verify: VerifyState {
                strictness: verification::Strictness::Loose,
                refine_attempts: 0,
                vertex_confirmation: solve::solution::VertexConfirmation::Confirmed,
                retry: verification::Retry::default(),
                unscaled: verification::Unscaled::default(),
                pending_diagnostics: counter_diag::Diagnostics::default(),
                held: None,
            },
            stall: StallState::new(),
            run: RunState {
                ratio_scratch: long_step::RatioScratch::default(),
                budget: basis::Budget::new(solve::Pivots::new(0), basis::Work::NONE),
                previous_basis_fingerprint: state::partition::Fingerprint::default(),
                rebuilds_since_polish: 0,
                pivot_rejects: 0,
                col_tabu_retried: ColTabuRetry::Idle,
                populate_stage: PopulateStage::SeedWeights { next_idx: 0 },
                startup_populate: StartupPopulate::Full,
            },
            clocked: ClockedStats::default(),
        }
    }

    pub(crate) fn grow(&mut self, scaling: &scale::Scaling) {
        let total_vars = scaling.structurals().saturating_add(scaling.rows());
        self.core.phase.grow(scaling.rows());
        self.core.pricing.grow(total_vars);
        self.run.populate_stage = PopulateStage::SeedWeights { next_idx: 0 };
        self.run.startup_populate = StartupPopulate::Full;
    }

    pub(crate) fn invalidate_after_mutation(&mut self, scaling: &scale::Scaling) {
        self.grow(scaling);
        self.core.phase.set_phase_ii();
        let vars = scaling.structurals().saturating_add(scaling.rows());
        self.core.pricing.reset_after_mutation(vars);
        self.core.perturbation.begin();
        self.run.previous_basis_fingerprint = state::partition::Fingerprint::default();
        self.run.populate_stage = PopulateStage::SeedWeights { next_idx: 0 };
        self.run.startup_populate = StartupPopulate::Full;
    }

    /// Prepares primal pricing/search state for a pure objective replacement on an unchanged
    /// factored basis, preserving initialized edge weights when valid.
    pub(crate) fn prepare_for_objective_replace(&mut self, scaling: &scale::Scaling) {
        let vars = scaling.structurals().saturating_add(scaling.rows());
        if self.core.pricing.vars_len() != vars as usize
            || matches!(self.run.populate_stage, PopulateStage::SeedWeights { .. })
            || self.core.pricing.has_pending_weight_reset()
        {
            self.invalidate_after_mutation(scaling);
            return;
        }
        self.core.pricing.reset_for_objective_replace(vars);
        self.run.previous_basis_fingerprint = state::partition::Fingerprint::default();
        let resume_stage = if self.core.perturbation.is_active()
            || self.run.populate_stage == PopulateStage::Primals
        {
            self.core.phase.set_phase_ii();
            PopulateStage::Primals
        } else if self.core.phase.mode() == phase::PhaseMode::PhaseI
            || self.run.populate_stage != PopulateStage::Complete
        {
            PopulateStage::PhaseAndDuals
        } else {
            PopulateStage::Perturbation
        };
        self.run.startup_populate = StartupPopulate::PreserveWeights(resume_stage);
    }

    /// Marks basic primals and phase state stale after bound or row-activation mutations while
    /// preserving knowledge that edge weights were already seeded for the current basis.
    pub(crate) fn invalidate_primals_for_box_change(&mut self) {
        self.run.startup_populate = StartupPopulate::Full;
        if !matches!(self.run.populate_stage, PopulateStage::SeedWeights { .. }) {
            self.run.populate_stage = PopulateStage::Primals;
        }
    }

    /// Clears objective-replacement warmth after a peer engine (`Dual` or `Sifting`) ran and may
    /// have altered the basis partition.
    pub(crate) fn invalidate_from_peer_engine(&mut self) {
        self.reset_populate();
    }

    pub(crate) fn set_perturbation(&mut self, policy: policy::PerturbationPolicy) {
        self.core.perturbation.set_policy(policy);
    }

    pub(crate) fn reset_populate(&mut self) {
        self.run.populate_stage = PopulateStage::SeedWeights { next_idx: 0 };
        self.run.startup_populate = StartupPopulate::Full;
    }

    pub(crate) fn footprint(&self) -> u64 {
        self.core.pricing.footprint()
    }

    pub(crate) fn capture_hold(&self) -> HeldPrimal {
        HeldPrimal {
            core: self.core.clone(),
            verify: self.verify,
            stall: self.stall,
        }
    }

    pub(crate) fn overwrite_hold(&self, held: &mut HeldPrimal) {
        held.core.clone_from_core(&self.core);
        held.verify = self.verify;
        held.stall = self.stall;
    }

    pub(crate) fn resume_hold(&mut self, held: &HeldPrimal) {
        self.core.clone_from_core(&held.core);
        self.verify = held.verify;
        self.stall = held.stall;
        self.reset_populate();
    }

    pub(crate) fn carry(&mut self, old: &Primal) {
        let mut owed = old.core.debt;
        self.core.debt.owe(owed.settle());
    }

    pub(crate) fn vertex_confirmation(&self) -> solve::solution::VertexConfirmation {
        self.verify.vertex_confirmation
    }

    pub(crate) fn scope(&self) -> vertex::Scope {
        match self.verify.retry {
            verification::Retry::Idle { .. } => vertex::Scope::ByWidth,
            verification::Retry::Active { .. } => vertex::Scope::Always,
        }
    }

    pub(crate) fn held(&self, binding: certificate::Binding) -> Option<milp_exact::value::Value> {
        self.verify.held.and_then(|held| held.value(binding))
    }

    pub(crate) fn hold(&mut self, held: Option<verification::Held>) {
        self.verify.held = held;
    }

    pub(crate) fn retrying(&self) -> bool {
        self.verify.retry.exponent().is_some()
    }

    pub(crate) fn begin(&mut self, basis: &mut basis::Basis, pivots: solve::Pivots) {
        basis.begin();
        self.run.budget = basis::Budget::new(pivots, self.core.debt.settle());
        self.core
            .expand
            .reset(basis.tolerances().numerical.feasibility.primal);
        self.core.perturbation.begin();
        self.verify.strictness = if basis.tolerances().numerical.feasibility.primal <= 1e-10 {
            verification::Strictness::Strict
        } else {
            verification::Strictness::Loose
        };
        self.verify.refine_attempts = 0;
        self.verify.vertex_confirmation = solve::solution::VertexConfirmation::Confirmed;
        self.verify.retry = verification::Retry::default();
        self.verify.held = None;
        self.stall = StallState::new();
        self.run.previous_basis_fingerprint = state::partition::Fingerprint::default();
        self.run.rebuilds_since_polish = 0;
        self.run.pivot_rejects = 0;
        self.run.col_tabu_retried = ColTabuRetry::Idle;
        self.run.populate_stage = match self.run.startup_populate {
            StartupPopulate::Full => PopulateStage::SeedWeights { next_idx: 0 },
            StartupPopulate::PreserveWeights(stage) => stage,
        };
        self.run.startup_populate = StartupPopulate::Full;
    }

    pub(crate) fn proceed(
        &mut self,
        state: &mut state::State,
        counters: &mut counter::Counters,
        pivots: solve::Pivots,
    ) {
        self.run.budget = basis::Budget::new(pivots, self.core.debt.settle());
        self.verify.retry.resume(state, counters);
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
        let _ = self.run.budget.poll_clock(clock);
        if clock.is_frame_expired() {
            return Ok(dual::StartOutcome::Budget);
        }

        let vars = state.partition().vars();
        if basis.inverse().status() == inverse::Status::Unfactored {
            self.run.populate_stage = PopulateStage::SeedWeights { next_idx: 0 };
            basis.distrust();
            let mut adapter = acceptance::PricingAdapter::new(&mut self.core.pricing, vars);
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
            self.run.budget.charge(work);
            self.flush_touched_to_clock(basis, clock);
            let _ = self.run.budget.poll_clock(clock);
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
            match self.run.populate_stage {
                PopulateStage::SeedWeights { mut next_idx } => {
                    if next_idx == 0 {
                        basis.recovery_mut().begin(state.partition());
                    }
                    let done = self.core.pricing.seed_weights_chunk_scoped(
                        env.scaling,
                        state,
                        scope,
                        &mut next_idx,
                    )?;
                    self.run.populate_stage = if done {
                        PopulateStage::Primals
                    } else {
                        PopulateStage::SeedWeights { next_idx }
                    };
                    self.flush_touched_to_clock(basis, clock);
                    let _ = self.run.budget.poll_clock(clock);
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
                    self.run.populate_stage = PopulateStage::PhaseAndDuals;
                    self.flush_touched_to_clock(basis, clock);
                    let _ = self.run.budget.poll_clock(clock);
                    if clock.is_frame_expired() {
                        basis.distrust();
                        return Ok(dual::StartOutcome::Budget);
                    }
                }
                PopulateStage::PhaseAndDuals => {
                    let allowance = self
                        .verify
                        .strictness
                        .allowance(basis.tolerances().numerical.feasibility.primal);
                    let in_phase1 = self
                        .core
                        .phase
                        .rebuild_from_primal(env.model, state, allowance)?;
                    if in_phase1 {
                        self.core
                            .phase
                            .price_phase1(basis, env.scaling, state, scope)?;
                        self.run.populate_stage = PopulateStage::Complete;
                    } else {
                        let _ = basis.recompute_duals_scoped(state, env.scaling, scope)?;
                        self.run.populate_stage = PopulateStage::Perturbation;
                    }
                    self.flush_touched_to_clock(basis, clock);
                    let _ = self.run.budget.poll_clock(clock);
                    if clock.is_frame_expired() {
                        basis.distrust();
                        return Ok(dual::StartOutcome::Budget);
                    }
                }
                PopulateStage::Perturbation => {
                    let primal_tol = basis.tolerances().numerical.feasibility.primal;
                    if self
                        .core
                        .perturbation
                        .should_activate(phase::PhaseMode::PhaseII, primal_tol)
                    {
                        self.core.perturbation.apply_phase2(
                            env.model,
                            env.scaling,
                            state,
                            basis,
                            clock,
                        )?;
                    }
                    self.run.populate_stage = PopulateStage::Complete;
                    self.flush_touched_to_clock(basis, clock);
                    let _ = self.run.budget.poll_clock(clock);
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
        self.verify.retry = self
            .verify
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
        self.core.pricing.admit_column(var, norm_sq);
    }

    /// Invalidates cached primal shortlist candidates and resets cyclic pricing sweep for `vars`.
    pub(crate) fn reset_sifting_pricing(&mut self, vars: u32) {
        self.core.pricing.invalidate_shortlist(vars);
    }

    /// Returns current primal simplex phase (`PhaseI` or `PhaseII`).
    pub(crate) fn phase_mode(&self) -> phase::PhaseMode {
        self.core.phase.mode()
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
        if self.core.phase.mode() == phase::PhaseMode::PhaseII
            && !self.core.perturbation.is_active()
        {
            self.core
                .perturbation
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
        self.core.pricing.record_external_scans(ops, clock);
        self.flush_touched_to_clock(basis, clock);
        self.run.budget.poll_clock(clock)
    }

    /// Re-computes `B^{-T} w_B` into `basis.workspace().rho()` for Farkas ray certification.
    pub(crate) fn prepare_farkas_ray(
        &mut self,
        basis: &mut basis::Basis,
    ) -> Result<bool, session::InvariantError> {
        self.core.phase.prepare_farkas_ray(basis)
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
        let _ = self.run.budget.poll_clock(clock);
        self.verify.retry.leave(state, counters);
        let diagnostics = self.drain_diagnostics(basis);
        self.verify.pending_diagnostics.absorb(&diagnostics);
    }

    pub(crate) fn take_diagnostics(
        &mut self,
        basis: &mut basis::Basis,
    ) -> counter_diag::Diagnostics {
        let mut out = std::mem::take(&mut self.verify.pending_diagnostics);
        out.absorb(&self.drain_diagnostics(basis));
        out
    }

    pub(crate) fn check(
        &mut self,
        basis: &mut basis::Basis,
        state: &mut state::State,
        scaling: &scale::Scaling,
    ) -> Result<verification::Ruling, session::InvariantError> {
        let ruling = acceptance::check_unscaled(
            basis,
            state,
            scaling,
            &self.verify.retry,
            &mut self.verify.unscaled,
        )?;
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
        self.run.budget.charge(basis::Work::entries(pass.count()));
        self.verify.retry = self.verify.retry.round(exponent);
        basis.recompute_duals(state, env.scaling)?;
        self.core.pricing.invalidate_shortlist(vars);
        self.core.perturbation.disable_for_polish();
        self.flush_touched_to_clock(basis, clock);
        let _ = self.run.budget.poll_clock(clock);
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
        match self.verify.strictness {
            verification::Strictness::Loose | verification::Strictness::Strict => {
                self.verify.strictness = verification::Strictness::Strict;
                if let Some(cancel_stop) = self.refactor_clean_for_vertex(basis, state, &mut env)? {
                    return Ok(cancel_stop);
                }
                let allowance = self
                    .verify
                    .strictness
                    .allowance(tolerances.numerical.feasibility.primal);
                if self
                    .core
                    .phase
                    .rebuild_from_primal(env.model, state, allowance)?
                {
                    self.core.phase.price_phase1(
                        basis,
                        env.scaling,
                        state,
                        partition::ColumnScope::All,
                    )?;
                    self.core.pricing.invalidate_shortlist(vars);
                    self.stall.bland_remaining = BLAND_BURST_LEN;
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
                    self.verify.strictness = verification::Strictness::Retreated;
                    basis.recompute_primals(env.scaling, state)?;
                    basis.refine_primals(env.scaling, state)?;
                    basis.recompute_duals(state, env.scaling)?;
                    self.core.pricing.invalidate_shortlist(vars);
                    return Ok(verification::Settlement::Continue);
                }
                self.settle_steered_vertex(env.model, state, tolerances.numerical.feasibility.dual)
            }
            verification::Strictness::Retreated => {
                let allowance = self
                    .verify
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
            let mut adapter = acceptance::PricingAdapter::new(&mut self.core.pricing, vars);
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
            self.run.budget.charge(work);
            basis.recompute_primals(env.scaling, state)?;
            basis.recompute_duals(state, env.scaling)?;
            self.core.pricing.invalidate_shortlist(vars);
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
        if self.verify.refine_attempts >= MAX_UNCONFIRMED_REFINES {
            return Ok(None);
        }
        self.verify.refine_attempts = self.verify.refine_attempts.saturating_add(1);
        let vars = state.partition().vars();
        if self.verify.refine_attempts > 1 {
            let _ = basis.inverse_mut().tighten();
        }
        let mut adapter = acceptance::PricingAdapter::new(&mut self.core.pricing, vars);
        let verify_env = basis::VerifyEnv {
            state,
            scaling: env.scaling,
            counters: env.counters,
            cancel: env.cancel,
        };
        let verified = basis.verify_primal(
            verify_env,
            &mut adapter,
            &mut self.run.budget,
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
            .core
            .phase
            .rebuild_from_primal(env.model, state, allowance)?
        {
            self.core
                .phase
                .price_phase1(basis, env.scaling, state, partition::ColumnScope::All)?;
            self.stall.bland_remaining = BLAND_BURST_LEN;
        }
        self.core.pricing.invalidate_shortlist(vars);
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
                let mut adapter = acceptance::PricingAdapter::new(&mut self.core.pricing, vars);
                let verify_env = basis::VerifyEnv {
                    state,
                    scaling,
                    counters,
                    cancel,
                };
                let verified =
                    basis.verify_primal(verify_env, &mut adapter, &mut self.run.budget, reason)?;
                if let Some(stop) = basis.recovery_mut().rebuilt(verified, &partition) {
                    return Ok(Some(match stop {
                        recovery::RebuildStop::Trouble(trouble) => solve::Cause::Numerical(trouble),
                        recovery::RebuildStop::Cancelled => solve::Cause::Cancelled,
                    }));
                }
                basis.refine_primals(scaling, state)?;
                let primal_tol = basis.tolerances().numerical.feasibility.primal;
                let allowance = self.verify.strictness.allowance(primal_tol);
                if !self
                    .core
                    .phase
                    .rebuild_from_primal(model, state, allowance)?
                {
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
                    self.core.phase.price_phase1(
                        basis,
                        scaling,
                        state,
                        partition::ColumnScope::All,
                    )?;
                }
                self.core.pricing.invalidate_shortlist(vars);
                self.stall.bland_remaining = BLAND_BURST_LEN;
                Ok(None)
            }
        }
    }

    pub(crate) fn take_touched(&mut self, basis: &mut basis::Basis) -> counter::Touched {
        let mut out = std::mem::take(&mut self.clocked.touched);
        let mut raw = basis.take_touched();
        let ops = self.core.pricing.take_work_ops();
        let scan_ph = self.core.phase.take_scan_work();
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
            self.verify.vertex_confirmation = solve::solution::VertexConfirmation::SteeredSurrogate;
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
        let ops = self.core.pricing.take_work_ops();
        let phase_scan = self.core.phase.take_scan_work();
        raw.linear.chuzr = raw
            .linear
            .chuzr
            .saturating_add(ops.chuzr_scans)
            .saturating_add(phase_scan);
        let deltas = basis.take_clock_work_deltas();

        self.clocked.touched.absorb(raw);
        self.clocked.work.absorb(deltas);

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
        self.verify.unscaled.drain_into(&mut diag);
        diag
    }
}

#[cfg(test)]
#[path = "primal/tests.rs"]
mod tests;
