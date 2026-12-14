//! Two-phase bounded primal simplex engine coordinator.
//!
//! Coordinates startup (crash/slack basis factorisation and initial primal/dual evaluation),
//! long-step piecewise-linear Phase I infeasibility minimization (`phase`), Harris/EXPAND Phase II
//! optimization with Steepest-Edge / Devex pricing (`pricing`, `ratio`), deterministic
//! anti-degeneracy perturbation (`perturbation`), Zobrist cycle guard with bounded Bland bursts,
//! unperturbed polish (`acceptance`), chunked `DetClock` resumption, and optional active-column
//! masking (`ColumnFilter`).
//!
//! # References
//!
//! - István Maros (2003). Computational Techniques of the Simplex Method. International Series in Operations Research & Management Science 61. Kluwer, Boston.
//! - John J. Forrest, Donald Goldfarb (1992). Steepest-edge simplex algorithms for linear programming. Mathematical Programming 57(1-3):341-374.
//! - Philip E. Gill, Walter Murray, Michael A. Saunders, Margaret H. Wright (1989). A practical anti-cycling procedure for linearly constrained optimization. Mathematical Programming 45(1-3):437-474.

pub(crate) mod acceptance;
pub(crate) mod perturbation;
pub(crate) mod phase;
pub(crate) mod pricing;
pub(crate) mod ratio;

use std::sync::atomic::{AtomicBool, Ordering};

use milp_core::clock;

use crate::basis::{self, inverse, recovery, verification};
use crate::bound::kernel::vertex;
use crate::cert as certificate;
use crate::counter::{self, diagnostics as counter_diag};
use crate::dual::{self, iteration};
use crate::factor::policy as factor_policy;
use crate::index::Key as _;
use crate::model;
use crate::state::{self, domain, partition};
use crate::{policy, scale, session, slot, solve};

const BLAND_BURST_LEN: u32 = 32;
const SAFE_STEER_STEP_CAP: f64 = 1e8;

#[inline]
fn cancelled(cancel: Option<&AtomicBool>) -> bool {
    cancel.is_some_and(|flag| flag.load(Ordering::Relaxed))
}

/// Solve environment borrowed from [`session::Session`] when driving primal iterations.
pub(crate) struct RunEnv<'a> {
    pub(crate) model: &'a model::Model,
    pub(crate) scaling: &'a scale::Scaling,
    pub(crate) counters: &'a mut counter::Counters,
    pub(crate) cancel: Option<&'a AtomicBool>,
}

/// Top-level primal simplex engine state carried across chunk resumes and hot-start holds.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Primal {
    phase: phase::PhaseState,
    pricing: pricing::Pricing,
    expand: ratio::ExpandState,
    ratio_scratch: ratio::RatioScratch,
    perturbation: perturbation::Perturbation,
    budget: basis::Budget,
    debt: iteration::Debt,
    strictness: verification::Strictness,
    vertex_confirmation: solve::solution::VertexConfirmation,
    retry: verification::Retry,
    unscaled: verification::Unscaled,
    pending_diagnostics: counter_diag::Diagnostics,
    held: Option<verification::Held>,
    optimum: dual::Optimum,
    bland_remaining: u32,
    previous_basis_fingerprint: state::partition::Fingerprint,
    rebuilds_since_polish: u32,
    copied: u64,
    start_basis: dual::session::StartBasis,
    clocked_touched: counter::Touched,
    clocked_work: counter::ClockWorkDeltas,
    pivot_rejects: u32,
}

impl Primal {
    pub(crate) fn new(scaling: &scale::Scaling, settings: policy::SimplexPolicy) -> Primal {
        let total_vars = scaling.structurals().saturating_add(scaling.rows());
        Primal {
            phase: phase::PhaseState::new(scaling.rows()),
            pricing: pricing::Pricing::new(total_vars, settings.primal_pricing),
            expand: ratio::ExpandState::new(settings.numerical.feasibility.primal),
            ratio_scratch: ratio::RatioScratch::default(),
            perturbation: perturbation::Perturbation::new(settings.perturbation),
            budget: basis::Budget::new(solve::Pivots::new(0), basis::Work::NONE),
            debt: iteration::Debt::default(),
            strictness: verification::Strictness::Loose,
            vertex_confirmation: solve::solution::VertexConfirmation::Confirmed,
            retry: verification::Retry::default(),
            unscaled: verification::Unscaled::default(),
            pending_diagnostics: counter_diag::Diagnostics::default(),
            held: None,
            optimum: dual::Optimum::Lost,
            bland_remaining: 0,
            previous_basis_fingerprint: state::partition::Fingerprint::default(),
            rebuilds_since_polish: 0,
            copied: 0,
            start_basis: dual::session::StartBasis::Slack,
            clocked_touched: counter::Touched::default(),
            clocked_work: counter::ClockWorkDeltas::default(),
            pivot_rejects: 0,
        }
    }

    pub(crate) fn grow(&mut self, scaling: &scale::Scaling) {
        let total_vars = scaling.structurals().saturating_add(scaling.rows());
        self.phase.grow(scaling.rows());
        self.pricing.grow(total_vars);
    }

    pub(crate) fn invalidate_after_mutation(&mut self, scaling: &scale::Scaling) {
        self.grow(scaling);
        self.optimum = dual::Optimum::Lost;
        self.phase.set_phase_ii();
        let vars = scaling.structurals().saturating_add(scaling.rows());
        self.pricing.invalidate_shortlist(vars);
        self.pricing.mark_weights_for_reset();
    }

    pub(crate) fn mark_crashed(&mut self) {
        self.start_basis = dual::session::StartBasis::Crashed;
    }

    pub(crate) fn clear_start_basis(&mut self) {
        self.start_basis = dual::session::StartBasis::Slack;
    }

    pub(crate) fn start_basis(&self) -> dual::session::StartBasis {
        self.start_basis
    }

    pub(crate) fn footprint(&self) -> u64 {
        self.pricing.footprint()
    }

    pub(crate) fn owe_copied(&mut self, entries: u64) {
        self.copied = self.copied.saturating_add(entries);
    }

    pub(crate) fn settle_copied(&mut self, clock: &mut clock::DetClock) {
        let copied = std::mem::take(&mut self.copied);
        if copied > 0 {
            clock.record(clock::CounterFamily::Engine, copied);
        }
    }

    pub(crate) fn resume(&mut self, held: &Primal) {
        self.phase = held.phase.clone();
        self.pricing = held.pricing.clone();
        self.expand = held.expand;
        self.perturbation = held.perturbation;
        self.debt = held.debt;
        self.strictness = held.strictness;
        self.vertex_confirmation = held.vertex_confirmation;
        self.retry = held.retry;
        self.unscaled = held.unscaled;
        self.pending_diagnostics = held.pending_diagnostics;
        self.held = held.held;
        self.optimum = held.optimum;
        self.bland_remaining = held.bland_remaining;
    }

    pub(crate) fn carry(&mut self, old: &Primal) {
        let mut owed = old.debt;
        self.debt.owe(owed.settle());
    }

    pub(crate) fn set_raise(&mut self, _rule: policy::Raise) {}

    pub(crate) fn conclude(&mut self, optimum: dual::Optimum) {
        self.optimum = optimum;
    }

    pub(crate) fn optimum(&self) -> dual::Optimum {
        self.optimum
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
        self.strictness = verification::Strictness::Loose;
        self.vertex_confirmation = solve::solution::VertexConfirmation::Confirmed;
        self.retry = verification::Retry::default();
        self.held = None;
        self.bland_remaining = 0;
        self.rebuilds_since_polish = 0;
        self.pivot_rejects = 0;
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
        self.settle_copied(clock);
        if cancelled(env.cancel) {
            return Ok(dual::StartOutcome::Cancelled);
        }
        let _ = self.budget.poll_clock(clock);
        if clock.is_frame_expired() {
            return Ok(dual::StartOutcome::Budget);
        }

        let vars = state.partition().vars();
        if basis.inverse().status() == inverse::Status::Unfactored {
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

        basis.recovery_mut().begin(state.partition());
        self.pricing.seed_weights(env.scaling, state)?;
        state.restore_costs();
        basis.recompute_primals(env.scaling, state)?;

        let allowance = self
            .strictness
            .allowance(basis.tolerances().numerical.feasibility.primal);
        let in_phase1 = self
            .phase
            .rebuild_from_primal(env.model, state, allowance)?;
        if in_phase1 {
            self.phase.price_phase1(basis, env.scaling, state)?;
        } else {
            let _ = basis.recompute_duals(state, env.scaling)?;
            if self.perturbation.should_activate(phase::PhaseMode::PhaseII) {
                self.perturbation
                    .apply_phase2(env.model, state, basis, clock)?;
            }
        }
        self.flush_touched_to_clock(basis, clock);
        let _ = self.budget.poll_clock(clock);
        if clock.is_frame_expired() {
            basis.distrust();
            return Ok(dual::StartOutcome::Budget);
        }

        Ok(dual::StartOutcome::Started)
    }

    pub(crate) fn iterate(
        &mut self,
        basis: &mut basis::Basis,
        state: &mut state::State,
        env: RunEnv<'_>,
        clock: &mut clock::DetClock,
    ) -> Result<iteration::Exit, session::InvariantError> {
        self.iterate_filtered(basis, state, env, None, clock)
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
    ) -> Result<iteration::Exit, session::InvariantError> {
        let filter = pricing::ColumnFilter::from_slice(active_mask);
        let before = env.counters.pivots;
        let mut env = env;
        let exit = self.pivots(basis, state, &mut env, filter, before, clock)?;
        self.retry = self
            .retry
            .pivoted(env.counters.pivots.saturating_sub(before));

        if matches!(
            exit,
            iteration::Exit::Trouble(_) | iteration::Exit::Cancelled
        ) {
            basis.distrust();
        }
        Ok(exit)
    }

    pub(crate) fn leave(
        &mut self,
        basis: &mut basis::Basis,
        state: &mut state::State,
        counters: &mut counter::Counters,
        ending: Option<counter_diag::Ending>,
        clock: &mut clock::DetClock,
    ) {
        self.flush_touched_to_clock(basis, clock);
        let _ = self.budget.poll_clock(clock);
        self.retry.leave(state, counters);
        let diagnostics = self.drain_diagnostics(basis);
        self.pending_diagnostics.absorb(&diagnostics);
        self.optimum = match ending {
            Some(counter_diag::Ending::Optimal)
                if basis.inverse().status() == inverse::Status::Factored =>
            {
                dual::Optimum::Factored
            }
            Some(counter_diag::Ending::Optimal | counter_diag::Ending::Troubled)
            | Some(counter_diag::Ending::Vertex) => dual::Optimum::Troubled,
            None => dual::Optimum::Stopped,
            _ => dual::Optimum::Lost,
        };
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
        match self.strictness {
            verification::Strictness::Loose => {
                self.strictness = verification::Strictness::Strict;
                let allowance = self
                    .strictness
                    .allowance(tolerances.numerical.feasibility.primal);
                if self
                    .phase
                    .rebuild_from_primal(env.model, state, allowance)?
                {
                    self.phase.price_phase1(basis, env.scaling, state)?;
                    self.pricing.invalidate_shortlist(vars);
                    self.bland_remaining = BLAND_BURST_LEN;
                    return Ok(verification::Settlement::Continue);
                }
                let retreated = verification::retreat_steering(
                    env.model,
                    state,
                    tolerances.numerical.feasibility.dual,
                )?;
                if retreated > 0 {
                    self.strictness = verification::Strictness::Retreated;
                    basis.recompute_primals(env.scaling, state)?;
                    basis.recompute_duals(state, env.scaling)?;
                    self.pricing.invalidate_shortlist(vars);
                    return Ok(verification::Settlement::Continue);
                }
                self.settle_steered_vertex(env.model, state, tolerances.numerical.feasibility.dual)
            }
            verification::Strictness::Strict => {
                let retreated = verification::retreat_steering(
                    env.model,
                    state,
                    tolerances.numerical.feasibility.dual,
                )?;
                if retreated > 0 {
                    self.strictness = verification::Strictness::Retreated;
                    basis.recompute_primals(env.scaling, state)?;
                    basis.recompute_duals(state, env.scaling)?;
                    self.pricing.invalidate_shortlist(vars);
                    return Ok(verification::Settlement::Continue);
                }
                self.settle_steered_vertex(env.model, state, tolerances.numerical.feasibility.dual)
            }
            verification::Strictness::Retreated => {
                self.settle_steered_vertex(env.model, state, tolerances.numerical.feasibility.dual)
            }
        }
    }

    pub(crate) fn uncertified(
        &mut self,
        basis: &mut basis::Basis,
        position: slot::Position,
        env: basis::VerifyEnv<'_>,
    ) -> Result<Option<solve::Cause>, session::InvariantError> {
        let reason = factor_policy::Reason::PossiblyInfeasible;
        env.counters.uncertified();
        match basis.recovery_mut().uncertified(position) {
            recovery::Uncertified::Forbid => Ok(None),
            recovery::Uncertified::Retry => {
                let vars = env.state.partition().vars();
                let partition = env.state.partition().clone();
                let mut adapter = acceptance::PricingAdapter::new(&mut self.pricing, vars);
                let verified = basis.rebuild(env, &mut adapter, &mut self.budget, reason)?;
                Ok(basis
                    .recovery_mut()
                    .rebuilt(verified, &partition)
                    .map(|stop| match stop {
                        recovery::RebuildStop::Trouble(trouble) => solve::Cause::Numerical(trouble),
                        recovery::RebuildStop::Cancelled => solve::Cause::Cancelled,
                    }))
            }
        }
    }

    pub(crate) fn take_touched(&mut self, basis: &mut basis::Basis) -> counter::Touched {
        let mut out = std::mem::take(&mut self.clocked_touched);
        let mut raw = basis.take_touched();
        let (scan_p, _, _) = self.pricing.take_work_ops();
        let scan_ph = self.phase.take_scan_work();
        raw.linear.chuzr = scan_p.saturating_add(scan_ph);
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
        self.settle_copied(clock);
        let raw = basis.take_touched();
        let (scan_ops, upd_ops, _devex_resets) = self.pricing.take_work_ops();
        let phase_scan = self.phase.take_scan_work();
        let deltas = basis.take_clock_work_deltas();

        self.clocked_touched.absorb(raw);
        self.clocked_work.absorb(deltas);

        let engine_ops = raw
            .solves()
            .saturating_add(raw.linear.kernel)
            .saturating_add(raw.passes.recomputed)
            .saturating_add(scan_ops);
        if engine_ops > 0 {
            clock.record(clock::CounterFamily::Engine, engine_ops);
        }
        if scan_ops.saturating_add(phase_scan) > 0 {
            clock.record(
                clock::CounterFamily::Scan,
                scan_ops.saturating_add(phase_scan),
            );
        }
        let factor_ops = deltas.factor_ops();
        if factor_ops > 0 {
            clock.record(clock::CounterFamily::Factorisation, factor_ops);
        }
        let update_ops = deltas.update_ops().saturating_add(upd_ops);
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

    fn pivots(
        &mut self,
        basis: &mut basis::Basis,
        state: &mut state::State,
        env: &mut RunEnv<'_>,
        filter: pricing::ColumnFilter<'_>,
        before: u64,
        clock: &mut clock::DetClock,
    ) -> Result<iteration::Exit, session::InvariantError> {
        let tolerances = basis.tolerances();
        let dual_tol = tolerances.numerical.feasibility.dual;
        let primal_tol = tolerances.numerical.feasibility.primal;
        let vars = state.partition().vars();
        let structurals = env.scaling.structurals();

        let mut step_count = 0_u32;
        loop {
            if (step_count & 63) == 0 && cancelled(env.cancel) {
                return Ok(iteration::Exit::Cancelled);
            }
            step_count = step_count.wrapping_add(1);

            self.flush_touched_to_clock(basis, clock);
            if self.budget.poll_clock(clock) {
                return Ok(iteration::Exit::Budget);
            }
            if self
                .retry
                .capped(env.counters.pivots.saturating_sub(before))
            {
                return Ok(iteration::Exit::Trouble(solve::Trouble::Dual));
            }

            let allowance = self.strictness.allowance(primal_tol);
            let polish = if self.bland_remaining > 0 {
                ratio::PolishMode::BlandStrict
            } else {
                ratio::PolishMode::Standard
            };

            let pick = self.pricing.pick_entering(
                pricing::PickEnv {
                    state,
                    structurals,
                    dual_tol,
                    polish,
                },
                filter,
                clock,
                |clk| self.budget.poll_clock(clk),
            )?;

            let entering = match pick {
                pricing::PickOutcome::Budget => return Ok(iteration::Exit::Budget),
                pricing::PickOutcome::Found(cand) => cand,
                pricing::PickOutcome::Optimal => {
                    if self.phase.mode() == phase::PhaseMode::PhaseI {
                        let exit = self.finish_phase1(
                            basis,
                            state,
                            &mut *env,
                            (allowance, filter),
                            clock,
                        )?;
                        match exit {
                            Phase1Finish::Continue => continue,
                            Phase1Finish::Exit(e) => return Ok(e),
                        }
                    } else {
                        let ctx = acceptance::VerifyContext {
                            model: env.model,
                            scaling: env.scaling,
                            counters: env.counters,
                            budget: &mut self.budget,
                            allowance,
                            filter,
                            cancel: env.cancel,
                        };
                        match acceptance::verify_phase2_optimum(
                            basis,
                            state,
                            &mut self.phase,
                            &mut self.pricing,
                            &mut self.perturbation,
                            (ctx, clock),
                        )? {
                            acceptance::PhaseTwoVerdict::Continue => {
                                self.bland_remaining = BLAND_BURST_LEN;
                                continue;
                            }
                            acceptance::PhaseTwoVerdict::Optimal => {
                                return Ok(iteration::Exit::Optimal);
                            }
                            acceptance::PhaseTwoVerdict::Trouble(trouble) => {
                                return Ok(iteration::Exit::Trouble(trouble));
                            }
                            acceptance::PhaseTwoVerdict::Cancelled => {
                                return Ok(iteration::Exit::Cancelled);
                            }
                        }
                    }
                }
            };

            // Solve entering FTRAN column alpha = B^{-1} a_e.
            basis.ftran_column(env.scaling, entering.var)?;

            let pivot_tol = basis.inverse().pivot_tolerance();
            let ratio_params = ratio::RatioParams {
                primal_tol,
                dual_tol,
                pivot_tol,
                pivot_rel: 1e-4,
                expand_delta: self.expand.delta(),
                polish,
            };
            let entering_info = ratio::EnteringInfo {
                var: entering.var,
                side: entering.side,
                sign: entering.sign,
                reduced: entering.reduced,
            };

            let (outcome, ratio_ops) = match self.phase.mode() {
                phase::PhaseMode::PhaseI => ratio::choose_phase1(
                    basis,
                    env.model,
                    state,
                    &self.phase,
                    entering_info,
                    ratio_params,
                    &mut self.ratio_scratch,
                )?,
                phase::PhaseMode::PhaseII => {
                    ratio::choose_phase2(basis, env.model, state, entering_info, ratio_params)?
                }
            };
            clock.record(clock::CounterFamily::Engine, ratio_ops);

            match outcome {
                ratio::StepOutcome::SteeredUnbounded => {
                    if basis.inverse().updates() > 0 || self.perturbation.is_active() {
                        self.perturbation
                            .restore(basis, env.scaling, state, clock)?;
                        if basis.inverse().updates() > 0 {
                            let mut adapter =
                                acceptance::PricingAdapter::new(&mut self.pricing, vars);
                            let Some(work) = basis.refactor(
                                state,
                                env.scaling,
                                env.counters,
                                &mut adapter,
                                Some(factor_policy::Reason::UpdateLimit),
                                env.cancel,
                            )?
                            else {
                                return Ok(iteration::Exit::Cancelled);
                            };
                            self.budget.charge(work);
                        }
                        basis.recompute_primals(env.scaling, state)?;
                        self.refresh_phase_duals(basis, state, env.scaling, allowance, env.model)?;
                        self.pricing.invalidate_shortlist(vars);
                        continue;
                    }
                    // At clean basis with finite 2^53 surrogate, no blocker was hit; finish gracefully.
                    if self.phase.mode() == phase::PhaseMode::PhaseI {
                        let exit = self.finish_phase1(
                            basis,
                            state,
                            &mut *env,
                            (allowance, filter),
                            clock,
                        )?;
                        match exit {
                            Phase1Finish::Continue => continue,
                            Phase1Finish::Exit(e) => return Ok(e),
                        }
                    }
                    return Ok(iteration::Exit::Trouble(solve::Trouble::Residual));
                }

                ratio::StepOutcome::FlipEntering { step, class } => {
                    let opp_role =
                        phase::effective_steering(env.model, state.domain(), entering.var)
                            .side(opposite_bound_side(entering.side));
                    let touched: Vec<slot::Position> =
                        basis.workspace().column().keys_slice().to_vec();
                    basis.ftran_flip(env.scaling, state, &[entering.var])?;
                    let flipped = state
                        .placement()
                        .flip(&[entering.var], basis.workspace().flip())?;
                    if opp_role == model::column::SideRole::Steering && step > SAFE_STEER_STEP_CAP {
                        basis.recompute_primals(env.scaling, state)?;
                    }
                    env.counters.flipped(flipped);
                    env.counters.pivoted();
                    self.budget.charge(basis::Work::PIVOT);
                    self.pricing.invalidate_shortlist(vars);

                    if self.phase.mode() == phase::PhaseMode::PhaseI {
                        let done_p1 = self.phase.update_after_step(
                            basis,
                            state,
                            phase::StepUpdate {
                                model: env.model,
                                scaling: env.scaling,
                                allowance,
                                touched: &touched,
                                exchanged: None,
                            },
                        )?;
                        if done_p1 {
                            self.handoff_to_phase2(basis, state, env, clock)?;
                        }
                    }

                    self.advance_step_bookkeeping(basis, state, env, class, allowance, clock)?;
                }

                ratio::StepOutcome::Pivot(leaving) => {
                    // Reject dangerously small pivot relative to column max when updates accumulated.
                    let col_max = basis
                        .workspace()
                        .column()
                        .entries()
                        .map(|(_, a)| a.abs())
                        .fold(0.0_f64, f64::max);
                    if basis.inverse().updates() > 0 && leaving.alpha.abs() < 1e-4 * col_max {
                        let mut adapter = acceptance::PricingAdapter::new(&mut self.pricing, vars);
                        let Some(work) = basis.refactor(
                            state,
                            env.scaling,
                            env.counters,
                            &mut adapter,
                            Some(factor_policy::Reason::PivotMismatch),
                            env.cancel,
                        )?
                        else {
                            return Ok(iteration::Exit::Cancelled);
                        };
                        self.budget.charge(work);
                        basis.recompute_primals(env.scaling, state)?;
                        self.refresh_phase_duals(basis, state, env.scaling, allowance, env.model)?;
                        self.pricing.invalidate_shortlist(vars);
                        continue;
                    }

                    // Solve pivot row rho_p = B^{-T} e_p and price v_N = A_N^T rho_p.
                    basis.btran_unit(leaving.position)?;
                    basis.price_indexed(env.scaling, state)?;

                    let priced = basis.workspace().row().value(entering.var).ok_or(
                        session::InvariantError {
                            at: "primal::pivots",
                        },
                    )?;
                    let agreement = basis.inverse().agreement(priced, leaving.alpha);
                    if agreement == policy::Agreement::Reject {
                        self.pivot_rejects = self.pivot_rejects.saturating_add(1);
                        env.counters.rejected();
                        if basis.inverse().updates() == 0
                            && basis.mismatched() == inverse::Escalation::Exhausted
                        {
                            return Ok(iteration::Exit::Trouble(solve::Trouble::PivotInstability));
                        }
                        let mut adapter = acceptance::PricingAdapter::new(&mut self.pricing, vars);
                        let Some(work) = basis.refactor(
                            state,
                            env.scaling,
                            env.counters,
                            &mut adapter,
                            Some(factor_policy::Reason::PivotMismatch),
                            env.cancel,
                        )?
                        else {
                            return Ok(iteration::Exit::Cancelled);
                        };
                        self.budget.charge(work);
                        basis.recompute_primals(env.scaling, state)?;
                        self.refresh_phase_duals(basis, state, env.scaling, allowance, env.model)?;
                        self.pricing.invalidate_shortlist(vars);
                        continue;
                    }

                    self.pivot_rejects = 0;
                    let touched: Vec<slot::Position> =
                        basis.workspace().column().keys_slice().to_vec();

                    // Perform exchange in state partition & primal values.
                    state.placement().pivot(
                        leaving.position,
                        entering.var,
                        basis.workspace().column(),
                        leaving.side,
                    )?;
                    let leave_role =
                        phase::effective_steering(env.model, state.domain(), leaving.var);
                    let leaving_steered = match leaving.side {
                        partition::Status::Lower => leave_role.lower.is_steering(),
                        partition::Status::Upper => leave_role.upper.is_steering(),
                        partition::Status::Basic(_) => false,
                    };
                    if leaving_steered && leaving.step > SAFE_STEER_STEP_CAP {
                        basis.recompute_primals(env.scaling, state)?;
                    }

                    let was_phase1 = self.phase.mode() == phase::PhaseMode::PhaseI;
                    if !was_phase1 {
                        let theta_d = entering.reduced / leaving.alpha;
                        let ws = basis.workspace();
                        state.step_duals_primal(
                            theta_d,
                            ws.rho(),
                            ws.row(),
                            (entering.var, leaving.var),
                        )?;
                    }

                    // Update primal edge weights BEFORE Forrest-Tomlin LU update while inverse holds B_old.
                    self.pricing.update_after_pivot(
                        basis,
                        env.scaling,
                        state,
                        entering.var,
                        (leaving.position, leaving.var, leaving.alpha),
                    )?;

                    let refactor_reason = basis.primal_exchange(leaving.position, entering.var)?;
                    env.counters.pivoted();
                    self.budget.charge(basis::Work::PIVOT);

                    // Update Zobrist cycle guard & trigger Bland fallback on repeated basis.
                    let fp = state.partition().fingerprint();
                    if fp == self.previous_basis_fingerprint {
                        self.bland_remaining = BLAND_BURST_LEN;
                    }
                    self.previous_basis_fingerprint = fp;

                    if agreement == policy::Agreement::Drifting || refactor_reason.is_some() {
                        let reason = refactor_reason.or(Some(factor_policy::Reason::PivotMismatch));
                        let mut adapter = acceptance::PricingAdapter::new(&mut self.pricing, vars);
                        let Some(work) = basis.refactor(
                            state,
                            env.scaling,
                            env.counters,
                            &mut adapter,
                            reason,
                            env.cancel,
                        )?
                        else {
                            return Ok(iteration::Exit::Cancelled);
                        };
                        self.budget.charge(work);
                        if !self.perturbation.is_active() {
                            basis.recompute_primals(env.scaling, state)?;
                        }
                        self.refresh_phase_duals(basis, state, env.scaling, allowance, env.model)?;
                    } else if was_phase1 {
                        let done_p1 = self.phase.update_after_step(
                            basis,
                            state,
                            phase::StepUpdate {
                                model: env.model,
                                scaling: env.scaling,
                                allowance,
                                touched: &touched,
                                exchanged: Some((
                                    leaving.position,
                                    entering.var,
                                    leaving.var,
                                    entering.reduced,
                                    leaving.alpha,
                                )),
                            },
                        )?;
                        if done_p1 {
                            self.handoff_to_phase2(basis, state, env, clock)?;
                        }
                    }

                    self.advance_step_bookkeeping(
                        basis,
                        state,
                        env,
                        leaving.class,
                        allowance,
                        clock,
                    )?;
                }
            }
        }
    }

    fn advance_step_bookkeeping(
        &mut self,
        basis: &mut basis::Basis,
        state: &mut state::State,
        env: &RunEnv<'_>,
        class: ratio::StepClass,
        allowance: domain::Allowance,
        clock: &mut clock::DetClock,
    ) -> Result<(), session::InvariantError> {
        if self.bland_remaining > 0 {
            self.bland_remaining = self.bland_remaining.saturating_sub(1);
        }
        self.perturbation.record_step(class);

        let primal_tol = basis.tolerances().numerical.feasibility.primal;
        if self.expand.advance(primal_tol) == ratio::ExpandReset::ResetNeeded
            && !self.perturbation.is_active()
            && basis.inverse().status() == inverse::Status::Factored
        {
            basis.recompute_primals(env.scaling, state)?;
            if self.phase.mode() == phase::PhaseMode::PhaseI {
                if !self
                    .phase
                    .rebuild_from_primal(env.model, state, allowance)?
                {
                    self.handoff_to_phase2(basis, state, env, clock)?;
                } else {
                    self.phase.price_phase1(basis, env.scaling, state)?;
                }
            }
        }

        if self.phase.mode() == phase::PhaseMode::PhaseII
            && self.perturbation.should_activate(phase::PhaseMode::PhaseII)
        {
            self.perturbation
                .apply_phase2(env.model, state, basis, clock)?;
            self.pricing.invalidate_shortlist(state.partition().vars());
        }
        Ok(())
    }

    fn refresh_phase_duals(
        &mut self,
        basis: &mut basis::Basis,
        state: &mut state::State,
        scaling: &scale::Scaling,
        allowance: domain::Allowance,
        model: &model::Model,
    ) -> Result<(), session::InvariantError> {
        if self.phase.mode() == phase::PhaseMode::PhaseI {
            if self.phase.rebuild_from_primal(model, state, allowance)? {
                self.phase.price_phase1(basis, scaling, state)?;
            } else {
                self.phase.set_phase_ii();
                let _ = basis.recompute_duals(state, scaling)?;
            }
        } else {
            basis.recompute_duals(state, scaling)?;
        }
        Ok(())
    }

    fn handoff_to_phase2(
        &mut self,
        basis: &mut basis::Basis,
        state: &mut state::State,
        env: &RunEnv<'_>,
        clock: &mut clock::DetClock,
    ) -> Result<(), session::InvariantError> {
        let primal_tol = basis.tolerances().numerical.feasibility.primal;
        let allowance = self.strictness.allowance(primal_tol);
        basis.recompute_primals(env.scaling, state)?;
        if self
            .phase
            .rebuild_from_primal(env.model, state, allowance)?
        {
            self.phase.price_phase1(basis, env.scaling, state)?;
            self.pricing.invalidate_shortlist(state.partition().vars());
            return Ok(());
        }
        self.phase.set_phase_ii();
        self.expand.reset(primal_tol);
        self.perturbation.re_enable();
        let _ = basis.recompute_duals(state, env.scaling)?;
        self.pricing.invalidate_shortlist(state.partition().vars());
        if self.perturbation.should_activate(phase::PhaseMode::PhaseII) {
            self.perturbation
                .apply_phase2(env.model, state, basis, clock)?;
        }
        Ok(())
    }

    fn finish_phase1(
        &mut self,
        basis: &mut basis::Basis,
        state: &mut state::State,
        env: &mut RunEnv<'_>,
        (allowance, filter): (domain::Allowance, pricing::ColumnFilter<'_>),
        clock: &mut clock::DetClock,
    ) -> Result<Phase1Finish, session::InvariantError> {
        let vars = state.partition().vars();
        self.perturbation
            .restore(basis, env.scaling, state, clock)?;
        if basis.inverse().updates() > 0 && self.rebuilds_since_polish < 8 {
            self.rebuilds_since_polish = self.rebuilds_since_polish.saturating_add(1);
            let mut adapter = acceptance::PricingAdapter::new(&mut self.pricing, vars);
            let Some(work) = basis.refactor(
                state,
                env.scaling,
                env.counters,
                &mut adapter,
                Some(factor_policy::Reason::PossiblyInfeasible),
                env.cancel,
            )?
            else {
                return Ok(Phase1Finish::Exit(iteration::Exit::Cancelled));
            };
            self.budget.charge(work);
            basis.recompute_primals(env.scaling, state)?;
            if !self
                .phase
                .rebuild_from_primal(env.model, state, allowance)?
            {
                self.handoff_to_phase2(basis, state, env, clock)?;
                return Ok(Phase1Finish::Continue);
            }
            self.phase.price_phase1(basis, env.scaling, state)?;
            let dual_tol = 0.5 * basis.tolerances().numerical.feasibility.dual;
            if acceptance::has_improving_dual(state, (filter, env.scaling.structurals()), dual_tol)?
            {
                self.pricing.invalidate_shortlist(vars);
                self.bland_remaining = BLAND_BURST_LEN;
                return Ok(Phase1Finish::Continue);
            }
        }

        if self.phase.prepare_farkas_ray(basis)? {
            let pos = first_infeasible_pos(&self.phase, state)?;
            let _ = self.phase.total_infeasibility(state)?;
            return Ok(Phase1Finish::Exit(iteration::Exit::Ray {
                position: pos,
                direction: 1.0,
            }));
        }

        self.handoff_to_phase2(basis, state, env, clock)?;
        Ok(Phase1Finish::Continue)
    }
}

enum Phase1Finish {
    Continue,
    Exit(iteration::Exit),
}

fn first_infeasible_pos(
    phase: &phase::PhaseState,
    state: &state::State,
) -> Result<slot::Position, session::InvariantError> {
    let rows = state.partition().rows();
    for slot in 0..rows {
        let pos = slot::Position::from_slot(slot);
        if phase.state_at(pos) != Some(phase::ViolateState::Feasible) {
            return Ok(pos);
        }
    }
    Ok(slot::Position::from_slot(0))
}

fn opposite_bound_side(side: partition::Status) -> crate::bound::Side {
    match side {
        partition::Status::Lower | partition::Status::Basic(_) => crate::bound::Side::Upper,
        partition::Status::Upper => crate::bound::Side::Lower,
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_core::clock;

    use crate::bound::proof;
    use crate::model::{builder, column, fixture, row};
    use crate::primal;
    use crate::state;
    use crate::{basis, counter, dual, policy, scale, session, solve};

    #[test]
    fn column_active_mask_restricts_primal_entering_candidates_for_sifting() {
        // Minimize 10*x0 + 8*x1 + x2 + 2*x3 s.t. x0 + x1 + x2 + x3 >= 1, x in [0, 2].
        // With positive costs, `State::slack` starts all x_j at Lower = 0.
        // Masked to [true, true, false, false]: Phase I reaches x1 = 1 (x0 = x2 = x3 = 0),
        // objective = 8.0. Unmasked solve then switches to x2 = 1, objective = 1.0.
        let mut b = builder::Builder::new();
        let x0 = b.column(fixture::bounds(0, 2)).unwrap();
        let x1 = b.column(fixture::bounds(0, 2)).unwrap();
        let x2 = b.column(fixture::bounds(0, 2)).unwrap();
        let x3 = b.column(fixture::bounds(0, 2)).unwrap();
        b.row(
            fixture::terms([(x0, 1), (x1, 1), (x2, 1), (x3, 1)]),
            row::Range::AtLeast(1),
        )
        .unwrap();
        let (b, _) = b
            .objective(fixture::terms([(x0, 10), (x1, 8), (x2, 1), (x3, 2)]))
            .unwrap();
        let model = Arc::new(b.build());
        let scaling = scale::Scaling::new(&model);

        let mut st_masked = state::State::slack(&model, &scaling);
        let mut bs_masked = basis::Basis::new(&scaling, policy::SimplexPolicy::default());
        let mut pr_masked = primal::Primal::new(&scaling, policy::SimplexPolicy::default());
        let mut cnt_masked = counter::Counters::default();
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let mask = [true, true, false, false];

        pr_masked.begin(&mut bs_masked, solve::Pivots::new(1_000));
        assert_eq!(
            pr_masked
                .start(
                    &mut bs_masked,
                    &mut st_masked,
                    primal::RunEnv {
                        model: &model,
                        scaling: &scaling,
                        counters: &mut cnt_masked,
                        cancel: None,
                    },
                    &mut clk,
                )
                .unwrap(),
            dual::StartOutcome::Started
        );
        let exit = pr_masked
            .iterate_filtered(
                &mut bs_masked,
                &mut st_masked,
                primal::RunEnv {
                    model: &model,
                    scaling: &scaling,
                    counters: &mut cnt_masked,
                    cancel: None,
                },
                Some(&mask),
                &mut clk,
            )
            .unwrap();
        assert_eq!(exit, dual::iteration::Exit::Optimal);
        assert_eq!(st_masked.primal().value(x2.into()).unwrap(), 0.0);
        assert_eq!(st_masked.primal().value(x3.into()).unwrap(), 0.0);
        assert!((st_masked.primal().value(x1.into()).unwrap() - 1.0).abs() < 1e-9);

        // Unmasked solve on the full columns reaches x2 = 1, obj = 1.
        let exit_full = pr_masked
            .iterate(
                &mut bs_masked,
                &mut st_masked,
                primal::RunEnv {
                    model: &model,
                    scaling: &scaling,
                    counters: &mut cnt_masked,
                    cancel: None,
                },
                &mut clk,
            )
            .unwrap();
        assert_eq!(exit_full, dual::iteration::Exit::Optimal);
        assert!((st_masked.primal().value(x2.into()).unwrap() - 1.0).abs() < 1e-9);
    }

    #[test]
    fn phase1_farkas_certifies_infeasible_system_cleanly() {
        let mut b = builder::Builder::new();
        let x0 = b.column(column::Bounds::new(0, 1).unwrap()).unwrap();
        let x1 = b.column(column::Bounds::new(0, 1).unwrap()).unwrap();
        let x2 = b.column(column::Bounds::new(0, 1).unwrap()).unwrap();
        b.row(fixture::terms([(x0, 1), (x1, 1)]), row::Range::AtLeast(2))
            .unwrap();
        b.row(
            fixture::terms([(x0, 1), (x1, 1), (x2, -1)]),
            row::Range::AtMost(0),
        )
        .unwrap();
        let (b, _) = b
            .objective(fixture::terms([(x0, 1), (x1, 1), (x2, 1)]))
            .unwrap();
        let model = Arc::new(b.build());
        let scaling = scale::Scaling::new(&model);
        let mut st = state::State::slack(&model, &scaling);
        let mut bs = basis::Basis::new(&scaling, policy::SimplexPolicy::default());
        let mut pr = primal::Primal::new(&scaling, policy::SimplexPolicy::default());
        let mut cnt = counter::Counters::default();
        let mut pf = proof::Proof::new(model.rows(), model.columns());
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());

        pr.begin(&mut bs, solve::Pivots::new(1_000));
        assert_eq!(
            pr.start(
                &mut bs,
                &mut st,
                primal::RunEnv {
                    model: &model,
                    scaling: &scaling,
                    counters: &mut cnt,
                    cancel: None,
                },
                &mut clk,
            )
            .unwrap(),
            dual::StartOutcome::Started
        );
        let exit = pr
            .iterate(
                &mut bs,
                &mut st,
                primal::RunEnv {
                    model: &model,
                    scaling: &scaling,
                    counters: &mut cnt,
                    cancel: None,
                },
                &mut clk,
            )
            .unwrap();
        let dual::iteration::Exit::Ray { direction, .. } = exit else {
            panic!("expected Farkas ray exit, got {exit:?}");
        };
        let sess = session::Session::new(Arc::clone(&model), policy::SimplexPolicy::default());
        let farkas = pf
            .certify(
                &model,
                &scaling,
                &st,
                proof::Ray {
                    rho: bs.workspace().rho(),
                    direction,
                    binding: sess.binding(),
                },
                &mut cnt,
            )
            .unwrap();
        assert!(farkas.is_some());
    }
}
