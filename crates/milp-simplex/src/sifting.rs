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

#[derive(Clone, Debug)]
enum SiftStage {
    Idle,
    InitNorms {
        next_col: u32,
        prefer_dual_sub: bool,
    },
    InitSeed {
        seed: ws::SeedBuilder,
        prefer_dual_sub: bool,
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
    DirectPolish {
        engine: session::ActiveEngine,
        started: bool,
    },
}

/// Environment passed to [`Sifting::iterate`] to avoid >7 function parameters.
pub(crate) struct SiftEnv<'a> {
    pub(crate) model: &'a model::Model,
    pub(crate) scaling: &'a scale::Scaling,
    pub(crate) counters: &'a mut counter::Counters,
    pub(crate) cutoff: Option<f64>,
    pub(crate) cancel: Option<&'a AtomicBool>,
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
    primal_began: bool,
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
            primal_began: false,
            terminal: session::ActiveEngine::Primal,
            sub_pivots_accum: 0,
            sub_weighted_cols: 0,
        }
    }

    pub(crate) fn invalidate(&mut self, scaling: &scale::Scaling) {
        self.working_set = ws::WorkingSet::new(scaling.structurals(), scaling.rows());
        self.stage = SiftStage::Idle;
        self.dual_sub = None;
        self.outer_rounds = 0;
        self.stalled_rounds = 0;
        self.last_cursor = 0;
        self.best_outer_obj = f64::INFINITY;
        self.primal_began = false;
        self.terminal = session::ActiveEngine::Primal;
        self.sub_pivots_accum = 0;
        self.sub_weighted_cols = 0;
    }

    pub(crate) fn invalidate_stage(&mut self) {
        self.stage = SiftStage::Idle;
        self.dual_sub = None;
        self.outer_rounds = 0;
        self.stalled_rounds = 0;
        self.last_cursor = 0;
        self.best_outer_obj = f64::INFINITY;
        self.primal_began = false;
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
        primal.begin(basis, pivots);
        self.primal_began = true;
    }

    pub(crate) fn proceed(
        &mut self,
        (dual, primal): (&mut dual::Dual, &mut primal::Primal),
        state: &mut state::State,
        counters: &mut counter::Counters,
        pivots: solve::Pivots,
        cutoff: Option<i64>,
    ) {
        match self.stage {
            SiftStage::DirectPolish {
                engine: session::ActiveEngine::Dual,
                started: true,
            } => {
                dual.proceed(state, counters, pivots, cutoff);
            }
            _ if self.primal_began => {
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
        primal: &mut primal::Primal,
        cancel: Option<&AtomicBool>,
        clock: &mut clock::DetClock,
    ) -> dual::StartOutcome {
        primal.flush_touched_to_clock(basis, clock);
        if primal::cancelled(cancel) {
            return dual::StartOutcome::Cancelled;
        }
        if clock.is_frame_expired() {
            return dual::StartOutcome::Budget;
        }

        let dual_tol = basis.tolerances().numerical.feasibility.dual;
        let prefer_dual_sub = match self.policy.strategy {
            policy::SiftingStrategy::Primal => false,
            policy::SiftingStrategy::Dual => sub::can_start_dual_sub(model, state, dual_tol, false),
            policy::SiftingStrategy::Auto => sub::can_start_dual_sub(model, state, dual_tol, true),
        };
        let structurals = model.columns();
        let seed_target =
            ws::SeedBuilder::new(model.rows(), structurals, self.policy.seed_multiplier).target();
        self.working_set = ws::WorkingSet::new(structurals, model.rows());
        self.stage = if !prefer_dual_sub && seed_target >= structurals as usize {
            self.terminal = session::ActiveEngine::Primal;
            SiftStage::DirectPolish {
                engine: session::ActiveEngine::Primal,
                started: false,
            }
        } else {
            SiftStage::InitNorms {
                next_col: 0,
                prefer_dual_sub,
            }
        };
        dual::StartOutcome::Started
    }

    /// Advances chunk-resumable sifting execution through norm computation, seed construction,
    /// working-set solves, outer cyclic pricing, purging/admission, and direct polish.
    pub(crate) fn iterate(
        &mut self,
        basis: &mut basis::Basis,
        state: &mut state::State,
        (dual, primal): (&mut dual::Dual, &mut primal::Primal),
        env: SiftEnv<'_>,
        pivots: solve::Pivots,
        clock: &mut clock::DetClock,
    ) -> Result<dual_iter::Exit, session::InvariantError> {
        loop {
            if primal::cancelled(env.cancel) {
                return Ok(dual_iter::Exit::Cancelled);
            }
            let stage = std::mem::replace(&mut self.stage, SiftStage::Idle);
            match stage {
                SiftStage::Idle => {
                    let dual_tol = basis.tolerances().numerical.feasibility.dual;
                    let prefer_dual_sub = match self.policy.strategy {
                        policy::SiftingStrategy::Primal => false,
                        policy::SiftingStrategy::Dual => {
                            sub::can_start_dual_sub(env.model, state, dual_tol, false)
                        }
                        policy::SiftingStrategy::Auto => {
                            sub::can_start_dual_sub(env.model, state, dual_tol, true)
                        }
                    };
                    let seed_target = ws::SeedBuilder::new(
                        env.model.rows(),
                        env.model.columns(),
                        self.policy.seed_multiplier,
                    )
                    .target();
                    self.stage = if !prefer_dual_sub && seed_target >= env.model.columns() as usize
                    {
                        self.terminal = session::ActiveEngine::Primal;
                        SiftStage::DirectPolish {
                            engine: session::ActiveEngine::Primal,
                            started: false,
                        }
                    } else {
                        SiftStage::InitNorms {
                            next_col: 0,
                            prefer_dual_sub,
                        }
                    };
                }
                SiftStage::InitNorms {
                    mut next_col,
                    prefer_dual_sub,
                } => {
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
                        self.stage = SiftStage::InitSeed {
                            seed,
                            prefer_dual_sub,
                        };
                    } else {
                        self.stage = SiftStage::InitNorms {
                            next_col,
                            prefer_dual_sub,
                        };
                    }
                    if expired {
                        return Ok(dual_iter::Exit::Budget);
                    }
                }
                SiftStage::InitSeed {
                    mut seed,
                    prefer_dual_sub,
                } => {
                    let ops =
                        self.working_set
                            .seed_step(env.model, env.scaling, state, &mut seed)?;
                    let expired = primal.record_external_scan_poll(basis, ops, clock);
                    if seed.is_finished(env.model.columns()) {
                        self.working_set.finalize_seed(state.partition(), &mut seed);
                        self.stage = if prefer_dual_sub {
                            SiftStage::DualSubInit(sub::DualSubInit::new(env.model, state))
                        } else {
                            SiftStage::StartRefactor
                        };
                    } else {
                        self.stage = SiftStage::InitSeed {
                            seed,
                            prefer_dual_sub,
                        };
                    }
                    if expired {
                        return Ok(dual_iter::Exit::Budget);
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
                            self.dual_sub = Some(ds);
                            self.terminal = session::ActiveEngine::Dual;
                            self.stage = SiftStage::DualSubRound;
                        } else {
                            self.fallback_to_primal(env.model, state);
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
                    let outcome = {
                        let Some(ref mut ds) = self.dual_sub else {
                            self.fallback_to_primal(env.model, state);
                            continue;
                        };
                        ds.solve_step(
                            env.model,
                            env.scaling,
                            state,
                            env.cancel,
                            env.counters,
                            clock,
                        )?
                    };
                    self.record_subproblem_pivots(env.counters.pivots.saturating_sub(p0));
                    match outcome {
                        sub::DualSubOutcome::Yielded { cancelled } => {
                            self.stage = SiftStage::DualSubRound;
                            return Ok(if cancelled {
                                dual_iter::Exit::Cancelled
                            } else {
                                dual_iter::Exit::Budget
                            });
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
                        sub::DualSubOutcome::FallbackToPrimal => {
                            self.fallback_to_primal(env.model, state);
                        }
                    }
                }
                SiftStage::StartRefactor => {
                    self.terminal = session::ActiveEngine::Primal;
                    if !self.primal_began {
                        primal.begin(basis, pivots);
                        self.primal_began = true;
                    }
                    let mut run_env = primal::RunEnv {
                        model: env.model,
                        scaling: env.scaling,
                        counters: env.counters,
                        cancel: env.cancel,
                    };
                    let out = primal.start_factor_only(basis, state, &mut run_env, clock)?;
                    match out {
                        dual::StartOutcome::Started => {
                            self.stage = SiftStage::StartPopulate;
                        }
                        dual::StartOutcome::Budget => {
                            self.stage = if basis.inverse().status()
                                == crate::basis::inverse::Status::Unfactored
                            {
                                SiftStage::StartRefactor
                            } else {
                                SiftStage::StartPopulate
                            };
                            return Ok(dual_iter::Exit::Budget);
                        }
                        dual::StartOutcome::Cancelled => {
                            self.stage = SiftStage::StartRefactor;
                            return Ok(dual_iter::Exit::Cancelled);
                        }
                    }
                }
                SiftStage::StartPopulate => {
                    if !self.primal_began {
                        primal.begin(basis, pivots);
                        self.primal_began = true;
                    }
                    let run_env = primal::RunEnv {
                        model: env.model,
                        scaling: env.scaling,
                        counters: env.counters,
                        cancel: env.cancel,
                    };
                    let scope = self.working_set.scope();
                    let out = primal.start_populate_scoped(basis, state, run_env, scope, clock)?;
                    match out {
                        dual::StartOutcome::Cancelled => {
                            self.stage = SiftStage::StartPopulate;
                            return Ok(dual_iter::Exit::Cancelled);
                        }
                        dual::StartOutcome::Budget => {
                            self.stage = if basis.inverse().status()
                                == crate::basis::inverse::Status::Unfactored
                            {
                                SiftStage::StartRefactor
                            } else {
                                SiftStage::StartPopulate
                            };
                            return Ok(dual_iter::Exit::Budget);
                        }
                        dual::StartOutcome::Started => {
                            self.working_set.capture_round_snapshot(state.partition());
                            self.stage = SiftStage::PrimalSubproblem {
                                round_start_pivots: env.counters.pivots,
                                round_start_obj: state.working_objective().ok().map(|(v, _)| v),
                            };
                            if clock.is_frame_expired() {
                                return Ok(dual_iter::Exit::Budget);
                            }
                        }
                    }
                }
                SiftStage::PrimalSubproblem {
                    round_start_pivots,
                    round_start_obj,
                } => {
                    if !self.primal_began {
                        primal.begin(basis, pivots);
                        self.primal_began = true;
                    }
                    let p0 = env.counters.pivots;
                    let exit = {
                        let scope = self.working_set.scope();
                        let run_env = primal::RunEnv {
                            model: env.model,
                            scaling: env.scaling,
                            counters: env.counters,
                            cancel: env.cancel,
                        };
                        primal.iterate_scoped(basis, state, run_env, scope, clock)?
                    };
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
                            self.working_set
                                .sync_basics(state.partition(), self.outer_rounds);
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
                            self.working_set
                                .sync_basics(state.partition(), self.outer_rounds);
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
                                self.divert_to_direct(basis, state, env.scaling, primal)?;
                            }
                        }
                        dual_iter::Exit::Trouble(trouble) => {
                            if self.working_set.active_len() < env.model.columns() as usize {
                                self.divert_to_direct(basis, state, env.scaling, primal)?;
                            } else {
                                self.stage = SiftStage::DirectPolish {
                                    engine: session::ActiveEngine::Primal,
                                    started: true,
                                };
                                return Ok(dual_iter::Exit::Trouble(trouble));
                            }
                        }
                        dual_iter::Exit::Cutoff => {
                            self.divert_to_direct(basis, state, env.scaling, primal)?;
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
                                        self.divert_to_direct(basis, state, env.scaling, primal)?;
                                        continue;
                                    }
                                    self.terminal = session::ActiveEngine::Primal;
                                    self.stage = SiftStage::DirectPolish {
                                        engine: session::ActiveEngine::Primal,
                                        started: false,
                                    };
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
                                            env.model,
                                            env.scaling,
                                            basis,
                                            state,
                                            dual,
                                            env.counters,
                                        )?;
                                        self.dual_sub = None;
                                        self.terminal = session::ActiveEngine::Dual;
                                        self.stage = SiftStage::DirectPolish {
                                            engine: session::ActiveEngine::Dual,
                                            started: false,
                                        };
                                        continue;
                                    }
                                    let _ = basis.recompute_duals_scoped(
                                        state,
                                        env.scaling,
                                        partition::ColumnScope::All,
                                    )?;
                                    self.terminal = session::ActiveEngine::Primal;
                                    self.stage = SiftStage::DirectPolish {
                                        engine: session::ActiveEngine::Primal,
                                        started: false,
                                    };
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

                    let prev_active = self.working_set.active_structurals().to_vec();
                    let purged_count = self.working_set.purge_stale(
                        state,
                        &self.policy,
                        (primal_tol, dual_tol),
                        self.outer_rounds,
                    );

                    let admit_vars: Vec<slot::Var> = admitted.iter().map(|c| c.var).collect();
                    let _ = self.working_set.admit(&admit_vars, self.outer_rounds);

                    let structurals = env.model.columns();
                    let too_wide = !admitted.is_empty()
                        && (self.working_set.active_len() as f64)
                            > self.policy.rematerialize_fraction * f64::from(structurals);
                    let roi_diverged = self.outer_rounds >= MAX_OUTER_ROUNDS
                        || self.stalled_rounds >= MAX_OUTER_STALL;

                    if let Some(ref mut ds) = self.dual_sub {
                        if too_wide || roi_diverged {
                            self.fallback_to_primal(env.model, state);
                            continue;
                        }
                        let mut purged_vars = Vec::new();
                        if purged_count > 0 {
                            for v in prev_active {
                                if !self.working_set.is_active(v) {
                                    purged_vars.push(v);
                                }
                            }
                        }
                        if !ds.advance_round(
                            env.model,
                            state,
                            &self.working_set,
                            (&purged_vars, &admit_vars),
                            clock,
                        )? {
                            self.fallback_to_primal(env.model, state);
                            continue;
                        }
                        self.stage = SiftStage::DualSubRound;
                        if clock.is_frame_expired() {
                            return Ok(dual_iter::Exit::Budget);
                        }
                        continue;
                    }

                    for cand in &admitted {
                        state.set_reduced(cand.var, cand.reduced)?;
                        primal.admit_sifted_column(cand.var, cand.norm_sq);
                    }
                    primal.reset_sifting_pricing(state.partition().vars());

                    if too_wide || roi_diverged {
                        self.divert_to_direct(basis, state, env.scaling, primal)?;
                        continue;
                    }

                    if mode == outer_pricing::OuterPriceMode::PhaseII
                        && self.stalled_rounds >= STALL_PERTURB_ROUNDS
                    {
                        let scope = self.working_set.scope();
                        let run_env = primal::RunEnv {
                            model: env.model,
                            scaling: env.scaling,
                            counters: env.counters,
                            cancel: env.cancel,
                        };
                        primal.force_localized_perturbation(basis, state, run_env, scope, clock)?;
                    }

                    self.working_set.capture_round_snapshot(state.partition());
                    self.stage = SiftStage::PrimalSubproblem {
                        round_start_pivots: env.counters.pivots,
                        round_start_obj: state.working_objective().ok().map(|(v, _)| v),
                    };
                    if clock.is_frame_expired() {
                        return Ok(dual_iter::Exit::Budget);
                    }
                }
                SiftStage::DirectPolish {
                    engine,
                    mut started,
                } => {
                    if engine == session::ActiveEngine::Dual {
                        self.dual_sub = None;
                        self.terminal = session::ActiveEngine::Dual;
                        if !started {
                            dual.begin(basis, pivots, env.cutoff);
                            started = true;
                            let start_out = dual.start(
                                basis,
                                state,
                                env.scaling,
                                env.counters,
                                env.cancel,
                                clock,
                            )?;
                            match start_out {
                                dual::StartOutcome::Started => {}
                                dual::StartOutcome::Budget => {
                                    self.stage = SiftStage::DirectPolish {
                                        engine: session::ActiveEngine::Dual,
                                        started,
                                    };
                                    return Ok(dual_iter::Exit::Budget);
                                }
                                dual::StartOutcome::Cancelled => {
                                    self.stage = SiftStage::DirectPolish {
                                        engine: session::ActiveEngine::Dual,
                                        started: false,
                                    };
                                    return Ok(dual_iter::Exit::Cancelled);
                                }
                            }
                        }
                        let exit = dual.iterate(
                            basis,
                            state,
                            env.scaling,
                            env.counters,
                            env.cancel,
                            clock,
                        )?;
                        self.stage = SiftStage::DirectPolish {
                            engine: session::ActiveEngine::Dual,
                            started,
                        };
                        return Ok(exit);
                    }
                    self.terminal = session::ActiveEngine::Primal;
                    if !self.primal_began {
                        primal.begin(basis, pivots);
                        self.primal_began = true;
                    }
                    if !started {
                        started = true;
                        let run_env = primal::RunEnv {
                            model: env.model,
                            scaling: env.scaling,
                            counters: env.counters,
                            cancel: env.cancel,
                        };
                        let start_out = primal.start(basis, state, run_env, clock)?;
                        match start_out {
                            dual::StartOutcome::Started => {}
                            dual::StartOutcome::Budget => {
                                self.stage = SiftStage::DirectPolish {
                                    engine: session::ActiveEngine::Primal,
                                    started: basis.inverse().status()
                                        != crate::basis::inverse::Status::Unfactored,
                                };
                                return Ok(dual_iter::Exit::Budget);
                            }
                            dual::StartOutcome::Cancelled => {
                                self.stage = SiftStage::DirectPolish {
                                    engine: session::ActiveEngine::Primal,
                                    started: false,
                                };
                                return Ok(dual_iter::Exit::Cancelled);
                            }
                        }
                    }
                    let run_env = primal::RunEnv {
                        model: env.model,
                        scaling: env.scaling,
                        counters: env.counters,
                        cancel: env.cancel,
                    };
                    let exit = primal.iterate(basis, state, run_env, clock)?;
                    self.stage = SiftStage::DirectPolish {
                        engine: session::ActiveEngine::Primal,
                        started,
                    };
                    return Ok(exit);
                }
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
        state: &mut state::State,
        scaling: &scale::Scaling,
        primal: &mut primal::Primal,
    ) -> Result<(), session::InvariantError> {
        let _ = basis.recompute_duals_scoped(state, scaling, partition::ColumnScope::All)?;
        primal.reset_sifting_pricing(state.partition().vars());
        self.terminal = session::ActiveEngine::Primal;
        self.stage = SiftStage::DirectPolish {
            engine: session::ActiveEngine::Primal,
            started: false,
        };
        Ok(())
    }

    fn fallback_to_primal(&mut self, model: &model::Model, state: &mut state::State) {
        self.dual_sub = None;
        state.reposition_for_primal_cold(model);
        self.terminal = session::ActiveEngine::Primal;
        self.outer_rounds = 0;
        self.stalled_rounds = 0;
        self.stage = SiftStage::StartRefactor;
    }
}
