//! Column sifting engine combining in-place Primal Sifting with optional Dual subproblem mode.
//!
//! Operates directly over the parent `model::Model`, `scale::Scaling`, shared `basis::Basis`,
//! `state::State`, and `primal::Primal` via restricted column scopes without matrix copies or cold
//! handoffs on the primal path, maintaining warm primal feasibility across outer working-set
//! updates, handling Phase I infeasibility and exact `cert::Farkas` extraction smoothly, and
//! preserving strict bit-determinism across arbitrarily fine [`clock::QuantizedCap`] chunks.
//!
//! # References
//!
//! - Robert E. Bixby, John W. Gregory, Irvin J. Lustig, Roy E. Marsten, David F. Shanno (1992). Very large-scale linear programming: A case study in combining interior point and simplex methods. Operations Research 40(5):885-897.
//! - Robert E. Bixby (2002). Solving real-world linear programs: A decade and more of progress. Operations Research 50(1):3-15.
//! - John J. H. Forrest, Donald Goldfarb (1992). Steepest-edge simplex algorithms for linear programming. Mathematical Programming 57(1):341-374.

pub(crate) mod dual_sub;
pub(crate) mod pricing;
pub(crate) mod working_set;

use std::sync::atomic::AtomicBool;

use milp_core::clock;

use crate::dual::{self, iteration as dual_iter};
use crate::index::Key as _;
use crate::primal::{self, phase};
use crate::sifting::{dual_sub as sub, pricing as outer_pricing, working_set as ws};
use crate::state::{self, partition};
use crate::{basis, counter, model, policy, scale, session, slot, solve};

/// Consecutive stalled outer rounds before localized Phase II perturbation is applied inside `W_k`.
const STALL_PERTURB_ROUNDS: u32 = 3;

/// Maximum consecutive zero-progress outer rounds before diverting cleanly to full direct polish.
const MAX_OUTER_STALL: u32 = 12;

/// Maximum outer sifting rounds before diverting cleanly to full direct polish.
const MAX_OUTER_ROUNDS: u32 = 128;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SubproblemMode {
    Primal,
    Dual,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DualPolishStage {
    Start,
    Iterate,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PrimalPolishStage {
    Factor,
    Populate,
    Iterate,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PolishMode {
    Dual(DualPolishStage),
    Primal(PrimalPolishStage),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EngineRunState {
    Idle,
    Begun,
}

#[derive(Clone, Debug)]
enum SiftStage {
    Idle,
    InitNorms {
        next_col: u32,
        mode: SubproblemMode,
    },
    InitSeed {
        seed: ws::SeedBuilder,
        mode: SubproblemMode,
    },
    DualSubInit(sub::DualSubInit),
    DualSubRound,
    StartRefactor,
    StartPopulate,
    PrimalSubproblem {
        round_start_pivots: u64,
        round_start_obj: Option<f64>,
    },
    OuterPrice {
        cursor: outer_pricing::OuterPriceCursor,
        farkas_pos: Option<slot::Position>,
    },
    PurgeAndAdmit {
        mode: outer_pricing::OuterPriceMode,
        admitted: Vec<outer_pricing::AdmittedColumn>,
    },
    DirectPolish(PolishMode),
}

/// Environment passed to [`Sifting::iterate`] to avoid >7 function parameters.
pub(crate) struct SiftEnv<'a> {
    pub(crate) model: &'a model::Model,
    pub(crate) scaling: &'a scale::Scaling,
    pub(crate) counters: &'a mut counter::Counters,
    pub(crate) cutoff: Option<f64>,
    pub(crate) cancel: Option<&'a AtomicBool>,
}

impl SiftEnv<'_> {
    #[inline]
    fn as_primal(&mut self) -> primal::RunEnv<'_> {
        primal::RunEnv {
            model: self.model,
            scaling: self.scaling,
            counters: self.counters,
            cancel: self.cancel,
        }
    }
}

/// Stateful, chunk-resumable column sifting coordinator sharing parent `Session` state.
#[derive(Clone, Debug)]
pub(crate) struct Sifting {
    policy: policy::SiftingPolicy,
    working_set: ws::WorkingSet,
    stage: SiftStage,
    dual_sub: Option<sub::DualSub>,
    outer_rounds: u32,
    stalled_rounds: u32,
    last_cursor: u32,
    best_outer_obj: f64,
    primal_state: EngineRunState,
    dual_state: EngineRunState,
    call_start_pivots: u64,
    terminal: session::ActiveEngine,
    sub_pivots_accum: u64,
    sub_weighted_cols: u128,
}

impl Sifting {
    pub(crate) fn new(scaling: &scale::Scaling, settings: policy::SimplexPolicy) -> Sifting {
        Sifting {
            policy: settings.sifting,
            working_set: ws::WorkingSet::new(scaling.structurals(), scaling.rows()),
            stage: SiftStage::Idle,
            dual_sub: None,
            outer_rounds: 0,
            stalled_rounds: 0,
            last_cursor: 0,
            best_outer_obj: f64::INFINITY,
            primal_state: EngineRunState::Idle,
            dual_state: EngineRunState::Idle,
            call_start_pivots: 0,
            terminal: session::ActiveEngine::Primal,
            sub_pivots_accum: 0,
            sub_weighted_cols: 0,
        }
    }

    pub(crate) fn invalidate(&mut self, scaling: &scale::Scaling) {
        self.working_set = ws::WorkingSet::new(scaling.structurals(), scaling.rows());
        self.terminal = session::ActiveEngine::Primal;
        self.invalidate_stage();
    }

    pub(crate) fn invalidate_stage(&mut self) {
        self.stage = SiftStage::Idle;
        self.dual_sub = None;
        self.outer_rounds = 0;
        self.stalled_rounds = 0;
        self.last_cursor = 0;
        self.best_outer_obj = f64::INFINITY;
        self.primal_state = EngineRunState::Idle;
        self.dual_state = EngineRunState::Idle;
        self.call_start_pivots = 0;
        self.sub_pivots_accum = 0;
        self.sub_weighted_cols = 0;
    }

    pub(crate) fn clear_copied(&mut self) {}

    /// Indicates whether the current/completed sifting solve should terminate through `Primal` or
    /// `Dual` verification and bound confirmation in `Run::step`.
    pub(crate) fn terminal_family(&self) -> session::ActiveEngine {
        self.terminal
    }

    /// Multiplier (`>= 1.0`) projecting reduced sifting subproblem work back onto an
    /// equivalent full-matrix resolve baseline (`(n / w_mean).powf(0.25).clamp(1.0, 4.0)`).
    pub(crate) fn baseline_scale(&self) -> f64 {
        if self.sub_pivots_accum == 0 {
            return 1.0;
        }
        let n = f64::from(self.working_set.structurals()).max(1.0);
        let w = ((self.sub_weighted_cols as f64) / (self.sub_pivots_accum as f64)).max(1.0);
        if w >= n {
            1.0
        } else {
            (n / w).powf(0.25).clamp(1.0, 4.0)
        }
    }

    fn record_subproblem_pivots(&mut self, dp: u64) {
        if dp == 0 {
            return;
        }
        self.sub_pivots_accum = self.sub_pivots_accum.saturating_add(dp);
        let width = u128::try_from(self.working_set.active_len().max(1)).unwrap_or(1);
        self.sub_weighted_cols = self
            .sub_weighted_cols
            .saturating_add(u128::from(dp).saturating_mul(width));
    }

    pub(crate) fn begin(
        &mut self,
        basis: &mut basis::Basis,
        primal: &mut primal::Primal,
        pivots: solve::Pivots,
        counters_pivots: u64,
    ) {
        self.stage = SiftStage::Idle;
        self.dual_sub = None;
        self.outer_rounds = 0;
        self.stalled_rounds = 0;
        self.last_cursor = 0;
        self.best_outer_obj = f64::INFINITY;
        self.terminal = session::ActiveEngine::Primal;
        self.sub_pivots_accum = 0;
        self.sub_weighted_cols = 0;
        self.call_start_pivots = counters_pivots;
        self.dual_state = EngineRunState::Idle;
        primal.begin(basis, pivots);
        self.primal_state = EngineRunState::Begun;
    }

    pub(crate) fn proceed(
        &mut self,
        (dual, primal): (&mut dual::Dual, &mut primal::Primal),
        state: &mut state::State,
        counters: &mut counter::Counters,
        pivots: solve::Pivots,
        cutoff: Option<i64>,
    ) {
        self.call_start_pivots = counters.pivots;
        match self.stage {
            SiftStage::DirectPolish(PolishMode::Dual(_))
                if self.dual_state == EngineRunState::Begun =>
            {
                dual.proceed(state, counters, pivots, cutoff);
            }
            _ if self.primal_state == EngineRunState::Begun => {
                primal.proceed(state, counters, pivots);
            }
            _ => {}
        }
    }

    pub(crate) fn start(
        &mut self,
        model: &model::Model,
        state: &mut state::State,
        basis: &mut basis::Basis,
        (dual, primal): (&mut dual::Dual, &mut primal::Primal),
        cancel: Option<&AtomicBool>,
        clock: &mut clock::DetClock,
    ) -> dual::StartOutcome {
        let copied = primal.take_copied().max(dual.take_copied());
        if copied > 0 {
            clock.record(clock::CounterFamily::Engine, copied);
        }
        primal.flush_touched_to_clock(basis, clock);
        if primal::cancelled(cancel) {
            return dual::StartOutcome::Cancelled;
        }
        if clock.is_frame_expired() {
            return dual::StartOutcome::Budget;
        }

        self.prepare_initial_stage(model, basis, state, clock);
        dual::StartOutcome::Started
    }

    fn prepare_initial_stage(
        &mut self,
        model: &model::Model,
        basis: &basis::Basis,
        state: &mut state::State,
        clock: &mut clock::DetClock,
    ) {
        let resize_ops = self
            .working_set
            .ensure_dimensions(model.columns(), model.rows());
        if resize_ops > 0 {
            clock.record(clock::CounterFamily::Scan, resize_ops);
        }
        let mode = self.select_subproblem_mode(model, basis, state, clock);
        let structurals = model.columns();
        let seed_target =
            ws::SeedBuilder::new(model.rows(), structurals, self.policy.seed_multiplier).target();
        self.stage = if mode == SubproblemMode::Primal && seed_target >= structurals as usize {
            self.terminal = session::ActiveEngine::Primal;
            SiftStage::DirectPolish(PolishMode::Primal(PrimalPolishStage::Factor))
        } else {
            SiftStage::InitNorms { next_col: 0, mode }
        };
    }

    fn select_subproblem_mode(
        &self,
        model: &model::Model,
        basis: &basis::Basis,
        state: &mut state::State,
        clock: &mut clock::DetClock,
    ) -> SubproblemMode {
        let dual_tol = basis.tolerances().numerical.feasibility.dual;
        let use_dual_sub = match self.policy.strategy {
            policy::SiftingStrategy::Primal => false,
            policy::SiftingStrategy::Dual => sub::can_start_dual_sub(
                model,
                state,
                dual_tol,
                sub::DualFeasibilitySeed::AllowInfeasible,
                clock,
            ),
            policy::SiftingStrategy::Auto => sub::can_start_dual_sub(
                model,
                state,
                dual_tol,
                sub::DualFeasibilitySeed::RequireFeasible,
                clock,
            ),
        };
        if use_dual_sub {
            return SubproblemMode::Dual;
        }
        if !state.partition().has_structurals(model.columns()) {
            state.reposition_for_primal_cold(model);
            let ops = u64::from(model.columns()).saturating_add(u64::from(model.rows()));
            if ops > 0 {
                clock.record(clock::CounterFamily::Scan, ops);
            }
        }
        SubproblemMode::Primal
    }

    fn remaining_pivots(
        &self,
        pivots: solve::Pivots,
        counters: &counter::Counters,
    ) -> solve::Pivots {
        let used = counters.pivots.saturating_sub(self.call_start_pivots);
        let used_u32 = u32::try_from(used).unwrap_or(u32::MAX);
        solve::Pivots::new(pivots.get().saturating_sub(used_u32))
    }

    fn ensure_primal_begun(
        &mut self,
        basis: &mut basis::Basis,
        primal: &mut primal::Primal,
        pivots: solve::Pivots,
        counters: &counter::Counters,
    ) {
        if self.primal_state == EngineRunState::Idle {
            let rem = self.remaining_pivots(pivots, counters);
            primal.begin(basis, rem);
            self.primal_state = EngineRunState::Begun;
        }
    }

    /// Advances chunk-resumable sifting execution through norm computation, seed construction,
    /// working-set solves, outer cyclic pricing, purging/admission, and direct polish.
    pub(crate) fn iterate(
        &mut self,
        basis: &mut basis::Basis,
        state: &mut state::State,
        (dual, primal): (&mut dual::Dual, &mut primal::Primal),
        mut env: SiftEnv<'_>,
        pivots: solve::Pivots,
        clock: &mut clock::DetClock,
    ) -> Result<dual_iter::Exit, session::InvariantError> {
        loop {
            if primal::cancelled(env.cancel) {
                return Ok(dual_iter::Exit::Cancelled);
            }
            let stage = std::mem::replace(&mut self.stage, SiftStage::Idle);
            match stage {
                SiftStage::Idle => self.prepare_initial_stage(env.model, basis, state, clock),
                SiftStage::InitNorms { mut next_col, mode } => {
                    let (ops, done) = self
                        .working_set
                        .init_norms_step(env.scaling, &mut next_col)?;
                    let expired = primal.record_external_scan_poll(basis, ops, clock);
                    if done {
                        let seed = ws::SeedBuilder::new(
                            env.model.rows(),
                            env.model.columns(),
                            self.policy.seed_multiplier,
                        );
                        self.stage = SiftStage::InitSeed { seed, mode };
                    } else {
                        self.stage = SiftStage::InitNorms { next_col, mode };
                    }
                    if expired {
                        return Ok(dual_iter::Exit::Budget);
                    }
                }
                SiftStage::InitSeed { mut seed, mode } => {
                    let ops =
                        self.working_set
                            .seed_step(env.model, env.scaling, state, &mut seed)?;
                    if seed.is_finished(env.model.columns()) {
                        let fin_ops = self.working_set.finalize_seed(state.partition(), &mut seed);
                        let expired = primal.record_external_scan_poll(
                            basis,
                            ops.saturating_add(fin_ops),
                            clock,
                        );
                        self.stage = match mode {
                            SubproblemMode::Dual => SiftStage::DualSubInit(sub::DualSubInit::new(
                                env.model, state, clock,
                            )),
                            SubproblemMode::Primal => SiftStage::StartRefactor,
                        };
                        if expired || clock.is_frame_expired() {
                            return Ok(dual_iter::Exit::Budget);
                        }
                    } else {
                        let expired = primal.record_external_scan_poll(basis, ops, clock);
                        self.stage = SiftStage::InitSeed { seed, mode };
                        if expired {
                            return Ok(dual_iter::Exit::Budget);
                        }
                    }
                }
                SiftStage::DualSubInit(mut init) => {
                    let (ops, done) = init.step(env.model, state, &self.working_set)?;
                    let expired = primal.record_external_scan_poll(basis, ops, clock);
                    if done {
                        let built = sub::DualSub::build_initial(
                            env.model,
                            state,
                            &basis.tolerances(),
                            &self.working_set,
                            init,
                            clock,
                        )?;
                        if let Some(ds) = built {
                            let snap_ops = self
                                .working_set
                                .capture_dual_sub_snapshot(ds.parent_statuses());
                            let _ = primal.record_external_scan_poll(basis, snap_ops, clock);
                            self.dual_sub = Some(ds);
                            self.terminal = session::ActiveEngine::Dual;
                            self.stage = SiftStage::DualSubRound;
                        } else {
                            self.handle_dual_sub_bailout(env.model, basis, state, primal, clock);
                        }
                    } else {
                        self.stage = SiftStage::DualSubInit(init);
                    }
                    if expired || clock.is_frame_expired() {
                        return Ok(dual_iter::Exit::Budget);
                    }
                }
                SiftStage::DualSubRound => {
                    let p0 = env.counters.pivots;
                    let rem_pivots = self.remaining_pivots(pivots, env.counters);
                    let outcome = {
                        let Some(ref mut ds) = self.dual_sub else {
                            self.handle_dual_sub_bailout(env.model, basis, state, primal, clock);
                            continue;
                        };
                        ds.solve_step(
                            (env.model, env.scaling),
                            state,
                            env.cancel,
                            env.counters,
                            rem_pivots,
                            clock,
                        )?
                    };
                    self.record_subproblem_pivots(env.counters.pivots.saturating_sub(p0));
                    match outcome {
                        sub::DualSubOutcome::Yielded {
                            reason: sub::YieldReason::Cancelled,
                        } => {
                            self.stage = SiftStage::DualSubRound;
                            return Ok(dual_iter::Exit::Cancelled);
                        }
                        sub::DualSubOutcome::Yielded {
                            reason: sub::YieldReason::Budget,
                        } => {
                            self.stage = SiftStage::DualSubRound;
                            return Ok(dual_iter::Exit::Budget);
                        }
                        sub::DualSubOutcome::SubOptimal => {
                            let cursor = outer_pricing::OuterPriceCursor::new(
                                outer_pricing::OuterPriceMode::PhaseII,
                                self.last_cursor,
                                env.model.columns(),
                                env.model.rows(),
                            );
                            self.stage = SiftStage::OuterPrice {
                                cursor,
                                farkas_pos: None,
                            };
                        }
                        sub::DualSubOutcome::BailOut => {
                            self.handle_dual_sub_bailout(env.model, basis, state, primal, clock);
                        }
                    }
                }
                SiftStage::StartRefactor => {
                    self.terminal = session::ActiveEngine::Primal;
                    self.ensure_primal_begun(basis, primal, pivots, env.counters);
                    let mut run_env = env.as_primal();
                    let out = primal.start_factor_only(basis, state, &mut run_env, clock)?;
                    if let Some(exit) = self.advance_primal_stage(
                        basis,
                        out,
                        SiftStage::StartRefactor,
                        SiftStage::StartPopulate,
                    ) {
                        return Ok(exit);
                    }
                }
                SiftStage::StartPopulate => {
                    self.ensure_primal_begun(basis, primal, pivots, env.counters);
                    let scope = self.working_set.scope();
                    let run_env = env.as_primal();
                    let out = primal.start_populate_scoped(basis, state, run_env, scope, clock)?;
                    if let Some(exit) = self.advance_primal_stage(
                        basis,
                        out,
                        SiftStage::StartPopulate,
                        SiftStage::Idle,
                    ) {
                        return Ok(exit);
                    }
                    let snap_ops = self.working_set.capture_round_snapshot(state.partition());
                    let expired = primal.record_external_scan_poll(basis, snap_ops, clock);
                    self.stage = SiftStage::PrimalSubproblem {
                        round_start_pivots: env.counters.pivots,
                        round_start_obj: state.working_objective().ok().map(|(v, _)| v),
                    };
                    if expired {
                        return Ok(dual_iter::Exit::Budget);
                    }
                }
                SiftStage::PrimalSubproblem {
                    round_start_pivots,
                    round_start_obj,
                } => {
                    self.ensure_primal_begun(basis, primal, pivots, env.counters);
                    let p0 = env.counters.pivots;
                    let scope = self.working_set.scope();
                    let run_env = env.as_primal();
                    let exit = primal.iterate_scoped(basis, state, run_env, scope, clock)?;
                    self.record_subproblem_pivots(env.counters.pivots.saturating_sub(p0));
                    match exit {
                        dual_iter::Exit::Budget => {
                            self.stage = SiftStage::PrimalSubproblem {
                                round_start_pivots,
                                round_start_obj,
                            };
                            return Ok(dual_iter::Exit::Budget);
                        }
                        dual_iter::Exit::Cancelled => {
                            self.stage = SiftStage::PrimalSubproblem {
                                round_start_pivots,
                                round_start_obj,
                            };
                            return Ok(dual_iter::Exit::Cancelled);
                        }
                        dual_iter::Exit::Optimal => {
                            let sync_ops = self
                                .working_set
                                .sync_basics(state.partition(), self.outer_rounds);
                            let _ = primal.record_external_scan_poll(basis, sync_ops, clock);
                            self.update_outer_progress(state, round_start_obj);
                            let cursor = outer_pricing::OuterPriceCursor::new(
                                outer_pricing::OuterPriceMode::PhaseII,
                                self.last_cursor,
                                env.model.columns(),
                                env.model.rows(),
                            );
                            self.stage = SiftStage::OuterPrice {
                                cursor,
                                farkas_pos: None,
                            };
                        }
                        dual_iter::Exit::Ray { position, .. } => {
                            let sync_ops = self
                                .working_set
                                .sync_basics(state.partition(), self.outer_rounds);
                            let _ = primal.record_external_scan_poll(basis, sync_ops, clock);
                            if primal.phase_mode() == phase::PhaseMode::PhaseI {
                                let cursor = outer_pricing::OuterPriceCursor::new(
                                    outer_pricing::OuterPriceMode::PhaseI,
                                    self.last_cursor,
                                    env.model.columns(),
                                    env.model.rows(),
                                );
                                self.stage = SiftStage::OuterPrice {
                                    cursor,
                                    farkas_pos: Some(position),
                                };
                            } else {
                                self.divert_to_direct(basis, state, primal, clock);
                            }
                        }
                        dual_iter::Exit::Trouble(trouble) => {
                            if self.working_set.active_len() < env.model.columns() as usize {
                                self.divert_to_direct(basis, state, primal, clock);
                            } else {
                                self.stage = SiftStage::DirectPolish(PolishMode::Primal(
                                    PrimalPolishStage::Iterate,
                                ));
                                return Ok(dual_iter::Exit::Trouble(trouble));
                            }
                        }
                        dual_iter::Exit::Cutoff => {
                            self.divert_to_direct(basis, state, primal, clock);
                        }
                    }
                }
                SiftStage::OuterPrice {
                    mut cursor,
                    farkas_pos,
                } => {
                    let dual_tol = basis.tolerances().numerical.feasibility.dual;
                    let mode = cursor.mode;
                    let outcome =
                        cursor.step(env.scaling, state, &self.working_set, dual_tol, |ops| {
                            primal.record_external_scan_poll(basis, ops, clock)
                        })?;
                    match outcome {
                        outer_pricing::OuterPriceOutcome::Yielded => {
                            self.stage = SiftStage::OuterPrice { cursor, farkas_pos };
                            return Ok(dual_iter::Exit::Budget);
                        }
                        outer_pricing::OuterPriceOutcome::Admit(admitted) => {
                            self.last_cursor = cursor.cursor;
                            self.stage = SiftStage::PurgeAndAdmit { mode, admitted };
                        }
                        outer_pricing::OuterPriceOutcome::ConfirmedZero => {
                            self.last_cursor = cursor.cursor;
                            match mode {
                                outer_pricing::OuterPriceMode::PhaseI => {
                                    if !primal.prepare_farkas_ray(basis)? {
                                        self.divert_to_direct(basis, state, primal, clock);
                                        continue;
                                    }
                                    self.terminal = session::ActiveEngine::Primal;
                                    self.stage = SiftStage::DirectPolish(PolishMode::Primal(
                                        PrimalPolishStage::Iterate,
                                    ));
                                    let pos =
                                        farkas_pos.unwrap_or_else(|| slot::Position::from_slot(0));
                                    return Ok(dual_iter::Exit::Ray {
                                        position: pos,
                                        direction: 1.0,
                                    });
                                }
                                outer_pricing::OuterPriceMode::PhaseII => {
                                    if let Some(ref ds) = self.dual_sub {
                                        ds.install_optimal_basis(
                                            (env.model, env.scaling),
                                            basis,
                                            state,
                                            dual,
                                            env.counters,
                                            clock,
                                        )?;
                                        self.dual_sub = None;
                                        self.dual_state = EngineRunState::Idle;
                                        self.terminal = session::ActiveEngine::Dual;
                                        self.stage = SiftStage::DirectPolish(PolishMode::Dual(
                                            DualPolishStage::Start,
                                        ));
                                        continue;
                                    }
                                    let _ = basis.recompute_duals_scoped(
                                        state,
                                        env.scaling,
                                        partition::ColumnScope::All,
                                    )?;
                                    self.terminal = session::ActiveEngine::Primal;
                                    self.stage = SiftStage::DirectPolish(PolishMode::Primal(
                                        PrimalPolishStage::Iterate,
                                    ));
                                    return Ok(dual_iter::Exit::Optimal);
                                }
                            }
                        }
                    }
                }
                SiftStage::PurgeAndAdmit { mode, admitted } => {
                    self.outer_rounds = self.outer_rounds.saturating_add(1);
                    let tolerances = basis.tolerances();
                    let dual_tol = tolerances.numerical.feasibility.dual;
                    let primal_tol = tolerances.numerical.feasibility.primal;

                    let admit_vars: Vec<slot::Var> = admitted.iter().map(|c| c.var).collect();
                    let structurals = env.model.columns();
                    let roi_diverged = self.outer_rounds >= MAX_OUTER_ROUNDS
                        || self.stalled_rounds >= MAX_OUTER_STALL;

                    if let Some(ref mut ds) = self.dual_sub {
                        let mut purged_vars = Vec::new();
                        let (_, purge_ops) = self.working_set.purge_stale_dual_sub(
                            state,
                            ds.parent_statuses(),
                            &self.policy,
                            dual_tol,
                            self.outer_rounds,
                            &mut purged_vars,
                        );
                        let (_, admit_ops) = self.working_set.admit(&admit_vars, self.outer_rounds);
                        let _ = primal.record_external_scan_poll(
                            basis,
                            purge_ops.saturating_add(admit_ops),
                            clock,
                        );
                        let too_wide = !admitted.is_empty()
                            && (self.working_set.active_len() as f64)
                                > self.policy.rematerialize_fraction * f64::from(structurals);
                        if too_wide || roi_diverged {
                            self.divert_to_direct_dual(basis, primal, clock);
                            continue;
                        }
                        if !ds.advance_round(
                            env.model,
                            state,
                            &self.working_set,
                            (&purged_vars, &admit_vars),
                            clock,
                        )? {
                            self.handle_dual_sub_bailout(env.model, basis, state, primal, clock);
                            continue;
                        }
                        let snap_ops = self
                            .working_set
                            .capture_dual_sub_snapshot(ds.parent_statuses());
                        let expired = primal.record_external_scan_poll(basis, snap_ops, clock);
                        self.stage = SiftStage::DualSubRound;
                        if expired {
                            return Ok(dual_iter::Exit::Budget);
                        }
                        continue;
                    }

                    let (_, purge_ops) = self.working_set.purge_stale(
                        state,
                        &self.policy,
                        (primal_tol, dual_tol),
                        self.outer_rounds,
                    );
                    let (_, admit_ops) = self.working_set.admit(&admit_vars, self.outer_rounds);
                    let update_ops = purge_ops
                        .saturating_add(admit_ops)
                        .saturating_add(u64::try_from(admitted.len()).unwrap_or(u64::MAX));
                    for cand in &admitted {
                        state.set_reduced(cand.var, cand.reduced)?;
                        primal.admit_sifted_column(cand.var, cand.norm_sq);
                    }
                    primal.reset_sifting_pricing(state.partition().vars());

                    let too_wide = !admitted.is_empty()
                        && (self.working_set.active_len() as f64)
                            > self.policy.rematerialize_fraction * f64::from(structurals);
                    if too_wide || roi_diverged {
                        let _ = primal.record_external_scan_poll(basis, update_ops, clock);
                        self.divert_to_direct(basis, state, primal, clock);
                        continue;
                    }

                    if mode == outer_pricing::OuterPriceMode::PhaseII
                        && self.stalled_rounds >= STALL_PERTURB_ROUNDS
                    {
                        let scope = self.working_set.scope();
                        let run_env = env.as_primal();
                        primal.force_localized_perturbation(basis, state, run_env, scope, clock)?;
                    }

                    let snap_ops = self.working_set.capture_round_snapshot(state.partition());
                    let expired = primal.record_external_scan_poll(
                        basis,
                        update_ops.saturating_add(snap_ops),
                        clock,
                    );
                    self.stage = SiftStage::PrimalSubproblem {
                        round_start_pivots: env.counters.pivots,
                        round_start_obj: state.working_objective().ok().map(|(v, _)| v),
                    };
                    if expired {
                        return Ok(dual_iter::Exit::Budget);
                    }
                }
                SiftStage::DirectPolish(mode) => {
                    if let Some(exit) = self.step_direct_polish(
                        basis,
                        state,
                        (dual, primal),
                        &mut env,
                        (pivots, mode),
                        clock,
                    )? {
                        return Ok(exit);
                    }
                }
            }
        }
    }

    fn step_direct_polish(
        &mut self,
        basis: &mut basis::Basis,
        state: &mut state::State,
        (dual, primal): (&mut dual::Dual, &mut primal::Primal),
        env: &mut SiftEnv<'_>,
        (pivots, mode): (solve::Pivots, PolishMode),
        clock: &mut clock::DetClock,
    ) -> Result<Option<dual_iter::Exit>, session::InvariantError> {
        match mode {
            PolishMode::Dual(DualPolishStage::Start) => {
                self.dual_sub = None;
                self.terminal = session::ActiveEngine::Dual;
                if self.dual_state == EngineRunState::Idle {
                    let rem = self.remaining_pivots(pivots, env.counters);
                    dual.begin(basis, rem, env.cutoff);
                    self.dual_state = EngineRunState::Begun;
                }
                match dual.start_resumable(
                    basis,
                    state,
                    env.scaling,
                    env.counters,
                    env.cancel,
                    clock,
                )? {
                    dual::StartOutcome::Started => {
                        self.stage =
                            SiftStage::DirectPolish(PolishMode::Dual(DualPolishStage::Iterate));
                        Ok(None)
                    }
                    dual::StartOutcome::Budget => {
                        self.stage =
                            SiftStage::DirectPolish(PolishMode::Dual(DualPolishStage::Start));
                        Ok(Some(dual_iter::Exit::Budget))
                    }
                    dual::StartOutcome::Cancelled => {
                        self.stage =
                            SiftStage::DirectPolish(PolishMode::Dual(DualPolishStage::Start));
                        Ok(Some(dual_iter::Exit::Cancelled))
                    }
                }
            }
            PolishMode::Dual(DualPolishStage::Iterate) => {
                self.dual_sub = None;
                self.terminal = session::ActiveEngine::Dual;
                let exit =
                    dual.iterate(basis, state, env.scaling, env.counters, env.cancel, clock)?;
                self.stage = SiftStage::DirectPolish(PolishMode::Dual(DualPolishStage::Iterate));
                Ok(Some(exit))
            }
            PolishMode::Primal(stage) => {
                self.terminal = session::ActiveEngine::Primal;
                self.ensure_primal_begun(basis, primal, pivots, env.counters);
                let mut run_env = env.as_primal();
                match stage {
                    PrimalPolishStage::Factor => {
                        let out = primal.start_factor_only(basis, state, &mut run_env, clock)?;
                        Ok(self.advance_primal_stage(
                            basis,
                            out,
                            SiftStage::DirectPolish(PolishMode::Primal(PrimalPolishStage::Factor)),
                            SiftStage::DirectPolish(PolishMode::Primal(
                                PrimalPolishStage::Populate,
                            )),
                        ))
                    }
                    PrimalPolishStage::Populate => {
                        let out = primal.start_populate_scoped(
                            basis,
                            state,
                            run_env,
                            partition::ColumnScope::All,
                            clock,
                        )?;
                        Ok(self.advance_primal_stage(
                            basis,
                            out,
                            SiftStage::DirectPolish(PolishMode::Primal(
                                PrimalPolishStage::Populate,
                            )),
                            SiftStage::DirectPolish(PolishMode::Primal(PrimalPolishStage::Iterate)),
                        ))
                    }
                    PrimalPolishStage::Iterate => {
                        let exit = primal.iterate(basis, state, run_env, clock)?;
                        self.stage =
                            SiftStage::DirectPolish(PolishMode::Primal(PrimalPolishStage::Iterate));
                        Ok(Some(exit))
                    }
                }
            }
        }
    }

    fn advance_primal_stage(
        &mut self,
        basis: &basis::Basis,
        outcome: dual::StartOutcome,
        stay: SiftStage,
        advance: SiftStage,
    ) -> Option<dual_iter::Exit> {
        let is_polish = matches!(stay, SiftStage::DirectPolish(_));
        match outcome {
            dual::StartOutcome::Started => {
                self.stage = advance;
                None
            }
            dual::StartOutcome::Budget => {
                self.stage =
                    if basis.inverse().status() == crate::basis::inverse::Status::Unfactored {
                        if is_polish {
                            SiftStage::DirectPolish(PolishMode::Primal(PrimalPolishStage::Factor))
                        } else {
                            SiftStage::StartRefactor
                        }
                    } else {
                        stay
                    };
                Some(dual_iter::Exit::Budget)
            }
            dual::StartOutcome::Cancelled => {
                self.stage = stay;
                Some(dual_iter::Exit::Cancelled)
            }
        }
    }

    fn update_outer_progress(&mut self, state: &state::State, round_start_obj: Option<f64>) {
        let cur_obj = state.working_objective().ok().map(|(v, _)| v);
        let improved = match (cur_obj, round_start_obj) {
            (Some(cur), Some(_prev)) => {
                let eps = 1e-10 * (1.0 + self.best_outer_obj.abs());
                if !self.best_outer_obj.is_finite() || cur < self.best_outer_obj - eps {
                    self.best_outer_obj = cur;
                    true
                } else {
                    false
                }
            }
            _ => false,
        };
        if improved {
            self.stalled_rounds = 0;
        } else {
            self.stalled_rounds = self.stalled_rounds.saturating_add(1);
        }
    }

    fn divert_to_direct(
        &mut self,
        basis: &mut basis::Basis,
        state: &state::State,
        primal: &mut primal::Primal,
        clock: &mut clock::DetClock,
    ) {
        primal.reset_populate();
        primal.reset_sifting_pricing(state.partition().vars());
        primal.flush_touched_to_clock(basis, clock);
        self.terminal = session::ActiveEngine::Primal;
        self.stage = SiftStage::DirectPolish(PolishMode::Primal(PrimalPolishStage::Factor));
    }

    fn handle_dual_sub_bailout(
        &mut self,
        model: &model::Model,
        basis: &mut basis::Basis,
        state: &mut state::State,
        primal: &mut primal::Primal,
        clock: &mut clock::DetClock,
    ) {
        if session::auto::should_fallback_to_primal_sifting(model, &self.policy) {
            self.dual_sub = None;
            self.sub_pivots_accum = 0;
            self.sub_weighted_cols = 0;
            primal.flush_touched_to_clock(basis, clock);
            state.reposition_for_primal_cold(model);
            let ops = u64::from(model.columns()).saturating_add(u64::from(model.rows()));
            if ops > 0 {
                clock.record(clock::CounterFamily::Scan, ops);
            }
            primal.reset_populate();
            basis.distrust();
            self.terminal = session::ActiveEngine::Primal;
            self.outer_rounds = 0;
            self.stalled_rounds = 0;
            self.stage = SiftStage::StartRefactor;
        } else {
            self.divert_to_direct_dual(basis, primal, clock);
        }
    }

    fn divert_to_direct_dual(
        &mut self,
        basis: &mut basis::Basis,
        primal: &mut primal::Primal,
        clock: &mut clock::DetClock,
    ) {
        self.dual_sub = None;
        self.sub_pivots_accum = 0;
        self.sub_weighted_cols = 0;
        primal.flush_touched_to_clock(basis, clock);
        basis.distrust();
        self.terminal = session::ActiveEngine::Dual;
        self.stage = SiftStage::DirectPolish(PolishMode::Dual(DualPolishStage::Start));
    }
}
