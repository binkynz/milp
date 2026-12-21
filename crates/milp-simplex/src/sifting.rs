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
mod runner;
pub(crate) mod working_set;

use std::sync::atomic::AtomicBool;

use milp_core::clock;

use crate::dual::{self, iteration as dual_iter};
use crate::primal;
use crate::sifting::{dual_sub as sub, pricing as outer_pricing, working_set as ws};
use crate::state;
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

const fn primal_polish(stage: PrimalPolishStage) -> SiftStage {
    SiftStage::DirectPolish(PolishMode::Primal(stage))
}

const fn dual_polish(stage: DualPolishStage) -> SiftStage {
    SiftStage::DirectPolish(PolishMode::Dual(stage))
}

/// Outer column-sifting progress across admission/purge rounds.
#[derive(Clone, Copy, Debug, PartialEq)]
struct OuterProgress {
    rounds: u32,
    stalled: u32,
    last_cursor: u32,
    best_obj: f64,
}
/// Active child engine lifecycle and terminal verification family.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct EngineStatus {
    primal: EngineRunState,
    dual: EngineRunState,
    terminal: session::ActiveEngine,
    call_start_pivots: u64,
}
/// Accumulated subproblem width statistics used to project sifting baseline cost.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct ScaleStats {
    sub_pivots: u64,
    sub_weighted_cols: u128,
}
const IDLE_OUTER: OuterProgress = OuterProgress {
    rounds: 0,
    stalled: 0,
    last_cursor: 0,
    best_obj: f64::INFINITY,
};
const IDLE_ENGINES: EngineStatus = EngineStatus {
    primal: EngineRunState::Idle,
    dual: EngineRunState::Idle,
    terminal: session::ActiveEngine::Primal,
    call_start_pivots: 0,
};

/// Stateful, chunk-resumable column sifting coordinator sharing parent `Session` state.
#[derive(Clone, Debug)]
pub(crate) struct Sifting {
    policy: policy::SiftingPolicy,
    working_set: ws::WorkingSet,
    stage: SiftStage,
    dual_sub: Option<sub::DualSub>,
    outer: OuterProgress,
    engines: EngineStatus,
    scale_stats: ScaleStats,
}

impl Sifting {
    pub(crate) fn new(scaling: &scale::Scaling, settings: policy::SimplexPolicy) -> Sifting {
        Sifting {
            policy: settings.sifting,
            working_set: ws::WorkingSet::new(scaling.structurals(), scaling.rows()),
            stage: SiftStage::Idle,
            dual_sub: None,
            outer: IDLE_OUTER,
            engines: IDLE_ENGINES,
            scale_stats: ScaleStats::default(),
        }
    }

    pub(crate) fn invalidate(&mut self, scaling: &scale::Scaling) {
        self.working_set = ws::WorkingSet::new(scaling.structurals(), scaling.rows());
        self.engines.terminal = session::ActiveEngine::Primal;
        self.invalidate_stage();
    }

    pub(crate) fn invalidate_stage(&mut self) {
        self.stage = SiftStage::Idle;
        self.dual_sub = None;
        self.outer = IDLE_OUTER;
        self.engines.primal = EngineRunState::Idle;
        self.engines.dual = EngineRunState::Idle;
        self.engines.call_start_pivots = 0;
        self.scale_stats = ScaleStats::default();
    }

    /// Indicates whether the current/completed sifting solve should terminate through `Primal` or
    /// `Dual` verification and bound confirmation in `SolveDriver`.
    pub(crate) fn terminal_family(&self) -> session::ActiveEngine {
        self.engines.terminal
    }

    /// Multiplier (`>= 1.0`) projecting reduced sifting subproblem work back onto an
    /// equivalent full-matrix resolve baseline (`(n / w_mean).powf(0.25).clamp(1.0, 4.0)`).
    pub(crate) fn baseline_scale(&self) -> f64 {
        if self.scale_stats.sub_pivots == 0 {
            return 1.0;
        }
        let n = f64::from(self.working_set.structurals()).max(1.0);
        let w = ((self.scale_stats.sub_weighted_cols as f64)
            / (self.scale_stats.sub_pivots as f64))
            .max(1.0);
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
        self.scale_stats.sub_pivots = self.scale_stats.sub_pivots.saturating_add(dp);
        let width = u128::try_from(self.working_set.active_len().max(1)).unwrap_or(1);
        self.scale_stats.sub_weighted_cols = self
            .scale_stats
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
        self.outer = IDLE_OUTER;
        self.engines.terminal = session::ActiveEngine::Primal;
        self.scale_stats = ScaleStats::default();
        self.engines.call_start_pivots = counters_pivots;
        self.engines.dual = EngineRunState::Idle;
        primal.begin(basis, pivots);
        self.engines.primal = EngineRunState::Begun;
    }

    pub(crate) fn proceed(
        &mut self,
        (dual, primal): (&mut dual::Dual, &mut primal::Primal),
        state: &mut state::State,
        counters: &mut counter::Counters,
        pivots: solve::Pivots,
        cutoff: Option<i64>,
    ) {
        self.engines.call_start_pivots = counters.pivots;
        match self.stage {
            SiftStage::DirectPolish(PolishMode::Dual(_))
                if self.engines.dual == EngineRunState::Begun =>
            {
                dual.proceed(state, counters, pivots, cutoff);
            }
            _ if self.engines.primal == EngineRunState::Begun => {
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
        (_dual, primal): (&mut dual::Dual, &mut primal::Primal),
        cancel: Option<&AtomicBool>,
        clock: &mut clock::DetClock,
    ) -> dual::StartOutcome {
        basis.settle_copied(clock);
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
            self.engines.terminal = session::ActiveEngine::Primal;
            primal_polish(PrimalPolishStage::Factor)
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
            if let Err(err) = state.reposition_for_primal_cold(model) {
                debug_assert!(
                    false,
                    "cold primal reposition invariant failed at {}",
                    err.at
                );
            }
            let ops = u64::from(model.columns()).saturating_add(u64::from(model.rows()));
            if ops > 0 {
                clock.record(clock::CounterFamily::Scan, ops);
            }
        }
        SubproblemMode::Primal
    }

    fn outer_price_stage(
        &self,
        mode: outer_pricing::OuterPriceMode,
        model: &model::Model,
        farkas_pos: Option<slot::Position>,
    ) -> SiftStage {
        let cursor = outer_pricing::OuterPriceCursor::new(
            mode,
            self.outer.last_cursor,
            model.columns(),
            model.rows(),
        );
        SiftStage::OuterPrice { cursor, farkas_pos }
    }

    fn remaining_pivots(
        &self,
        pivots: solve::Pivots,
        counters: &counter::Counters,
    ) -> solve::Pivots {
        let used = counters
            .pivots
            .saturating_sub(self.engines.call_start_pivots);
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
        if self.engines.primal == EngineRunState::Idle {
            let rem = self.remaining_pivots(pivots, counters);
            primal.begin(basis, rem);
            self.engines.primal = EngineRunState::Begun;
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
                            primal_polish(PrimalPolishStage::Factor)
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
        let eps = 1e-10 * (1.0 + self.outer.best_obj.abs());
        let cur = state.working_objective().ok().map(|(v, _)| v);
        if let (Some(cur), Some(_)) = (cur, round_start_obj)
            && (!self.outer.best_obj.is_finite() || cur < self.outer.best_obj - eps)
        {
            self.outer.best_obj = cur;
            self.outer.stalled = 0;
        } else {
            self.outer.stalled = self.outer.stalled.saturating_add(1);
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
        self.engines.terminal = session::ActiveEngine::Primal;
        self.stage = primal_polish(PrimalPolishStage::Factor);
    }

    fn handle_dual_sub_bailout(
        &mut self,
        model: &model::Model,
        basis: &mut basis::Basis,
        state: &mut state::State,
        primal: &mut primal::Primal,
        clock: &mut clock::DetClock,
    ) {
        self.divert_to_direct_dual(basis, primal, clock);
        if session::auto::should_fallback_to_primal_sifting(model, &self.policy) {
            if let Err(err) = state.reposition_for_primal_cold(model) {
                debug_assert!(
                    false,
                    "cold primal reposition invariant failed at {}",
                    err.at
                );
            }
            let ops = u64::from(model.columns()).saturating_add(u64::from(model.rows()));
            if ops > 0 {
                clock.record(clock::CounterFamily::Scan, ops);
            }
            primal.reset_populate();
            self.engines.terminal = session::ActiveEngine::Primal;
            self.outer.rounds = 0;
            self.outer.stalled = 0;
            self.stage = SiftStage::StartRefactor;
        }
    }

    fn divert_to_direct_dual(
        &mut self,
        basis: &mut basis::Basis,
        primal: &mut primal::Primal,
        clock: &mut clock::DetClock,
    ) {
        self.dual_sub = None;
        self.scale_stats = ScaleStats::default();
        primal.flush_touched_to_clock(basis, clock);
        basis.distrust();
        self.engines.terminal = session::ActiveEngine::Dual;
        self.stage = dual_polish(DualPolishStage::Start);
    }
}
#[cfg(test)]
mod tests;
