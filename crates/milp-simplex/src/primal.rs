//! Primal simplex Phase I / Phase II engine.
//!
//! Reads working variable and row bounds strictly from `core.state()`. All returned
//! candidate rays in [`PhaseOutcome`] are in **unscaled** original model coordinates.
//!
//! Phase I minimizes the piecewise-linear sum of basic bound violations from any
//! starting basis; Phase II minimizes the scaled model objective. Basic primals, duals,
//! reduced costs, and pricing weights are updated from the pivot row and column on every
//! step, and are recomputed only when the basis is refactorized. Every terminal outcome
//! is read from a fresh factorization of the unperturbed problem.
//!
//! # References
//!
//! - P. M. J. Harris (1973), "Pivot selection methods of the Devex LP code",
//!   *Mathematical Programming*.
//! - J. J. H. Forrest and D. Goldfarb (1992), "Steepest-edge simplex algorithms for
//!   linear programming", *Mathematical Programming*.
//! - P. E. Gill, W. Murray, M. A. Saunders, and M. H. Wright (1989), "A practical
//!   anti-cycling procedure for linearly constrained optimization",
//!   *Mathematical Programming*.

mod bounds;
mod pivot;
mod ratio;
mod weights;

use milp_core::clock::{CounterFamily, Ops};
use milp_core::index::{BitSet, IndexVec};
use milp_core::rng::DeterministicRng;
use milp_core::sparse::Scattered;
use milp_core::util::{u32_to_usize, usize_to_u64};

use self::bounds::WorkBounds;
use self::ratio::{Breakpoint, StepChoice};
use self::weights::ColWeights;
use crate::basis::SimplexCore;
use crate::counter::{RunControl, StopKind};
use crate::error::Error;
use crate::factor::Factorization;
use crate::model::Model;
use crate::outcome::PhaseOutcome;
use crate::policy::PricingMode;
use crate::slot::{self, Col, Position, Row, Var};
use crate::state::{self, ColumnKind, Status};

/// Consecutive degenerate steps tolerated before basic bounds are perturbed.
const STALL_PERTURB: u32 = 30;

/// Consecutive degenerate steps tolerated before switching to Bland's rule.
const STALL_BLAND: u32 = 150;

/// Perturbation rounds allowed per start before relying on Bland's rule alone.
const MAX_PERTURB_ROUNDS: u32 = 3;

/// Perturbation size as a multiple of the primal tolerance.
const PERTURB_FACTOR: f64 = 10.0;

/// Phase completions and terminal re-checks allowed per start.
const MAX_ROUNDS: u32 = 64;

/// Restarts from the logical basis allowed after numerical failures.
const MAX_SINGULAR_RETRIES: u32 = 3;

/// Seed of the bound perturbation stream.
const PERTURB_SEED: u64 = 0;

/// Runs primal simplex iterations against `core.state()` working bounds.
pub(crate) fn solve_primal(
    model: &Model,
    core: &mut SimplexCore,
    control: &mut RunControl<'_>,
) -> Result<PhaseOutcome, Error> {
    if let Some(stop) = control.stop_reason() {
        return Ok(PhaseOutcome::Stopped(stop));
    }
    if core.policy().max_iterations() == Some(0) {
        return Ok(PhaseOutcome::Stopped(StopKind::IterationLimit));
    }
    PrimalEngine::new(model, core, control)?.run()
}

/// Objective currently being minimized.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    /// Sum of basic bound violations.
    Phase1,
    /// Scaled model objective.
    Phase2,
}

/// Nonbasic column chosen by pricing.
#[derive(Clone, Copy, Debug)]
struct EnteringCol {
    col: Col,
    /// Improving direction: `1.0` increases the column, `-1.0` decreases it.
    sign: f64,
    /// Reduced cost under the current [`Phase`] objective.
    rc: f64,
}

/// Anti-cycling and recovery counters.
#[derive(Clone, Debug, Default)]
struct LoopState {
    /// Consecutive steps without objective progress.
    stall_count: u32,
    /// Bland's rule is active until the next improving step.
    is_bland: bool,
    /// Perturbations applied since the last start.
    perturb_rounds: u32,
    /// Pivots and bound flips applied since primals and duals were recomputed.
    pivots_since_recompute: u64,
    /// Phase completions and terminal re-checks since the last start.
    rounds: u32,
    /// Restarts from the logical basis so far.
    singular_retries: u32,
}

/// Single owner of one primal simplex solve.
struct PrimalEngine<'a, 'c> {
    model: &'a Model,
    core: &'a mut SimplexCore,
    control: &'a mut RunControl<'c>,
    col_weights: ColWeights,
    bounds: WorkBounds,
    phase: Phase,
    /// Phase I cost of each basic column: `-1.0` below, `1.0` above, `0.0` feasible.
    phase_costs: IndexVec<Position, f64>,
    /// Number of nonzero `phase_costs`.
    infeasible_count: usize,
    loop_state: LoopState,
    rng: DeterministicRng,
    /// Columns refused as numerically unusable under the current factorization.
    rejected: BitSet<Col>,
    /// Entering column `a_q`.
    entering_col: Scattered<Row>,
    /// Transformed entering column `B^-1 a_q`.
    alpha_col: Scattered<Position>,
    /// Right-hand side for BTRAN solves.
    btran_rhs: Scattered<Position>,
    /// BTRAN result `rho`.
    rho: Scattered<Row>,
    /// Nonbasic entries of `rho^T [A, -I]`.
    alpha_row: Scattered<Col>,
    /// `B^-T alpha_col`; zero-length unless pricing by steepest edge.
    edge_rho: Scattered<Row>,
    /// `a_j^T edge_rho` on the support of `alpha_row`; zero-length as `edge_rho`.
    edge_dots: Scattered<Col>,
    pos_work: IndexVec<Position, f64>,
    solve_scratch: crate::factor::SolveScratch,
    breakpoints: Vec<Breakpoint>,
}

impl<'a, 'c> PrimalEngine<'a, 'c> {
    /// Allocates all scratch storage used by the solve.
    fn new(
        model: &'a Model,
        core: &'a mut SimplexCore,
        control: &'a mut RunControl<'c>,
    ) -> Result<PrimalEngine<'a, 'c>, Error> {
        let row_count = slot::checked_len("primal.rows", model.row_count())?;
        let col_count = slot::checked_len("primal.cols", core.state().col_count())?;
        let mode = core.policy().pricing();
        let (edge_rows, edge_cols) = match mode {
            PricingMode::SteepestEdge => (row_count, col_count),
            PricingMode::Dantzig | PricingMode::Devex => (0, 0),
        };
        let dim = u32_to_usize(row_count);
        let mut zeros: IndexVec<Position, f64> = IndexVec::with_capacity(dim);
        zeros.fill(dim, 0.0);
        Ok(PrimalEngine {
            model,
            core,
            control,
            col_weights: ColWeights::new(mode, col_count),
            bounds: WorkBounds::default(),
            phase: Phase::Phase2,
            phase_costs: zeros.clone(),
            infeasible_count: 0,
            loop_state: LoopState::default(),
            rng: DeterministicRng::new(PERTURB_SEED),
            rejected: BitSet::new(col_count),
            entering_col: Scattered::new(row_count),
            alpha_col: Scattered::new(row_count),
            btran_rhs: Scattered::new(row_count),
            rho: Scattered::new(row_count),
            alpha_row: Scattered::new(col_count),
            edge_rho: Scattered::new(edge_rows),
            edge_dots: Scattered::new(edge_cols),
            pos_work: zeros,
            solve_scratch: crate::factor::SolveScratch::default(),
            breakpoints: Vec::new(),
        })
    }

    /// Runs to a terminal outcome, restarting from the logical basis on breakdown.
    fn run(mut self) -> Result<PhaseOutcome, Error> {
        let mut attempt = self.start();
        loop {
            attempt = match attempt {
                Ok(()) => match self.advance() {
                    Ok(None) => Ok(()),
                    Ok(Some(outcome)) => return Ok(outcome),
                    Err(err) => Err(err),
                },
                Err(Error::NumericalFailure { .. } | Error::SingularBasis { .. }) => {
                    if self.loop_state.singular_retries >= MAX_SINGULAR_RETRIES {
                        return Ok(PhaseOutcome::NumericalLimit);
                    }
                    self.restart_from_logical()
                }
                Err(err) => return Err(err),
            };
        }
    }

    /// Loads working bounds and evaluates the starting basis held by the core.
    fn start(&mut self) -> Result<(), Error> {
        self.bounds.load(self.core)?;
        self.normalize_nonbasics()?;
        self.col_weights.reset(self.model, self.core)?;
        self.core.ensure_factor(self.model, self.control)?;
        self.evaluate()
    }

    /// Discards the basis and re-enters from the all-logical one.
    fn restart_from_logical(&mut self) -> Result<(), Error> {
        self.loop_state = LoopState {
            singular_retries: self.loop_state.singular_retries.saturating_add(1),
            ..LoopState::default()
        };
        self.bounds.load(self.core)?;
        self.core.reset_to_logical(self.model, self.control)?;
        self.col_weights.reset(self.model, self.core)?;
        self.rejected.clear();
        self.evaluate()
    }

    /// Runs one iteration, returning an outcome once the solve is finished.
    fn advance(&mut self) -> Result<Option<PhaseOutcome>, Error> {
        if let Some(stop) = self.stop_reason() {
            self.finish_stopped()?;
            return Ok(Some(PhaseOutcome::Stopped(stop)));
        }
        if self.phase == Phase::Phase1 && self.infeasible_count == 0 {
            self.begin_round()?;
            self.rebuild()?;
            return Ok(None);
        }
        let Some(priced) = self.select_entering()? else {
            if !self.is_fresh() {
                self.settle()?;
                return Ok(None);
            }
            return self.conclude().map(Some);
        };
        self.transform_entering(priced.col)?;
        let Some(entering) = self.refine_reduced_cost(priced.col)? else {
            return Ok(None);
        };
        match self.ratio_test(entering)? {
            StepChoice::Flip { travel } => self.flip(entering, travel)?,
            StepChoice::Pivot(blocking) => self.pivot(entering, blocking)?,
            StepChoice::Unbounded if self.is_fresh() => match self.phase {
                Phase::Phase1 => self.reject(entering.col),
                Phase::Phase2 => return self.unbounded_ray(entering).map(Some),
            },
            StepChoice::Unbounded => self.settle()?,
        }
        if self.loop_state.stall_count >= STALL_BLAND {
            self.loop_state.is_bland = true;
        } else if self.loop_state.stall_count >= STALL_PERTURB
            && !self.bounds.is_perturbed()
            && self.loop_state.perturb_rounds < MAX_PERTURB_ROUNDS
        {
            self.perturb()?;
        }
        Ok(None)
    }

    /// Selects the improving nonbasic column with the best weighted reduced cost, or
    /// the lowest-indexed one while Bland's rule is active.
    ///
    /// A non-finite reduced cost is an error, never an ineligible column.
    fn select_entering(&mut self) -> Result<Option<EnteringCol>, Error> {
        let tol = self.core.policy().dual_tol().get();
        let state = self.core.state();
        let ops = Ops::new(usize_to_u64(state.col_count()));
        let _ = self.control.record(CounterFamily::Scan, ops);
        let mut best: Option<(EnteringCol, f64)> = None;
        for (col, &status) in state.partition().col_status().iter() {
            if status.is_basic() {
                continue;
            }
            let rc = *state
                .reduced_costs()
                .get(col)
                .ok_or(Error::DimensionMismatch)?;
            if !rc.is_finite() {
                return Err(Error::NumericalFailure {
                    stage: "primal_rc_nan",
                });
            }
            let Some(sign) = status.entering_sign(rc, tol) else {
                continue;
            };
            if self.rejected.contains(col) {
                continue;
            }
            let candidate = EnteringCol { col, sign, rc };
            if self.loop_state.is_bland {
                return Ok(Some(candidate));
            }
            let score = rc * rc / self.col_weights.weight(col)?;
            // An overflowing score still marks an improving column.
            let score = if score.is_finite() { score } else { f64::MAX };
            if best.is_none_or(|(_, top)| score.total_cmp(&top).is_gt()) {
                best = Some((candidate, score));
            }
        }
        Ok(best.map(|(candidate, _)| candidate))
    }

    /// Reports the outcome of a fresh basis with no improving column left.
    fn conclude(&self) -> Result<PhaseOutcome, Error> {
        if self.rejected.count_ones() > 0 {
            return Ok(PhaseOutcome::NumericalLimit);
        }
        match self.phase {
            Phase::Phase1 => self.farkas_ray(),
            Phase::Phase2 if self.is_optimal()? => Ok(PhaseOutcome::Optimal),
            Phase::Phase2 => Ok(PhaseOutcome::NumericalLimit),
        }
    }

    /// Checks every column for primal and dual feasibility within tolerance.
    fn is_optimal(&self) -> Result<bool, Error> {
        let primal_tol = self.core.policy().primal_tol().get();
        let dual_tol = self.core.policy().dual_tol().get();
        let state = self.core.state();
        for (col, &status) in state.partition().col_status().iter() {
            let x = *state.primal().get(col).ok_or(Error::DimensionMismatch)?;
            let rc = *state
                .reduced_costs()
                .get(col)
                .ok_or(Error::DimensionMismatch)?;
            if !x.is_finite()
                || !rc.is_finite()
                || self.bounds.violation_sign(col, x, primal_tol)? != 0.0
                || status.dual_violation(rc, dual_tol) != 0.0
            {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Unscales the Phase I duals, which aggregate the rows into a contradiction.
    fn farkas_ray(&self) -> Result<PhaseOutcome, Error> {
        let mut farkas: IndexVec<Row, f64> = IndexVec::with_capacity(self.model.row_count());
        let mut has_support = false;
        for (row, &y) in self.core.state().dual().iter() {
            let value = self.core.scaling().unscale_dual(row, y);
            if !value.is_finite() {
                return Ok(PhaseOutcome::NumericalLimit);
            }
            has_support |= value != 0.0;
            let _ = farkas.push(value)?;
        }
        Ok(if has_support {
            PhaseOutcome::PrimalInfeasible { farkas }
        } else {
            PhaseOutcome::NumericalLimit
        })
    }

    /// Unscales the recession direction traced by `entering` and the basic columns.
    fn unbounded_ray(&self, entering: EnteringCol) -> Result<PhaseOutcome, Error> {
        let var_count = self.model.var_count();
        let mut ray: IndexVec<Var, f64> = IndexVec::with_capacity(var_count);
        ray.fill(var_count, 0.0);
        self.set_ray_entry(&mut ray, entering.col, entering.sign)?;
        for &pos in self.alpha_col.touched() {
            let alpha = self.alpha_col.get(pos).ok_or(Error::DimensionMismatch)?;
            self.set_ray_entry(&mut ray, self.basic_col(pos)?, -entering.sign * alpha)?;
        }
        Ok(if ray.iter().all(|(_, value)| value.is_finite()) {
            PhaseOutcome::DualInfeasible { ray }
        } else {
            PhaseOutcome::NumericalLimit
        })
    }

    /// Writes one unscaled ray entry; logical columns are implied by the structurals.
    fn set_ray_entry(
        &self,
        ray: &mut IndexVec<Var, f64>,
        col: Col,
        scaled: f64,
    ) -> Result<(), Error> {
        let kind = state::classify_col(self.model.var_count(), self.model.row_count(), col)?;
        if let ColumnKind::Structural(var) = kind {
            *ray.get_mut(var).ok_or(Error::DimensionMismatch)? =
                self.core.scaling().unscale_primal(var, scaled);
        }
        Ok(())
    }

    /// Gives every nonbasic column a status its working bounds support, and moves it to
    /// the matching value.
    fn normalize_nonbasics(&mut self) -> Result<(), Error> {
        for col_idx in 0..self.core.state().col_count() {
            let col = slot::key_from_usize::<Col>("primal.cols", col_idx)?;
            let state = self.core.state();
            let status = state
                .partition()
                .status(col)
                .ok_or(Error::DimensionMismatch)?;
            if status.is_basic() {
                continue;
            }
            let interval = state.col_bounds(col)?;
            let x = *state.primal().get(col).ok_or(Error::DimensionMismatch)?;
            let keep = !interval.is_fixed()
                && match status {
                    Status::AtLower => interval.lower().is_finite(),
                    Status::AtUpper => interval.upper().is_finite(),
                    Status::SuperBasic => self.bounds.is_interior(col, x)?,
                    Status::Fixed | Status::Basic { .. } => false,
                };
            if !keep {
                let next = Status::default_nonbasic(interval).0;
                let state = self.core.state_mut();
                state.partition_mut().set_nonbasic_status(col, next)?;
                *state
                    .primal_mut()
                    .get_mut(col)
                    .ok_or(Error::DimensionMismatch)? = 0.0;
            }
            self.core.sync_nonbasic_primal(col)?;
        }
        Ok(())
    }

    /// Refactorizes the basis and recomputes everything derived from it.
    fn rebuild(&mut self) -> Result<(), Error> {
        self.core.refactorize(self.model, self.control)?;
        self.rejected.clear();
        self.evaluate()
    }

    /// Recomputes basic primals, chooses the phase from them, and recomputes its duals.
    fn evaluate(&mut self) -> Result<(), Error> {
        self.loop_state.pivots_since_recompute = 0;
        self.core.recompute_primal_basic(self.model, self.control)?;
        let tol = self.core.policy().primal_tol().get();
        self.infeasible_count = 0;
        self.btran_rhs.clear();
        for (pos, cost) in self.phase_costs.iter_mut() {
            let state = self.core.state();
            let col = state
                .partition()
                .basic_col(pos)
                .ok_or(Error::DimensionMismatch)?;
            let x = *state.primal().get(col).ok_or(Error::DimensionMismatch)?;
            *cost = self.bounds.violation_sign(col, x, tol)?;
            if *cost != 0.0 {
                self.infeasible_count = self.infeasible_count.saturating_add(1);
                self.btran_rhs.set(pos, *cost)?;
            }
        }
        if self.infeasible_count == 0 {
            self.phase = Phase::Phase2;
            return self.core.recompute_duals(self.model, self.control);
        }
        self.phase = Phase::Phase1;
        let dim = self.model.row_count();
        let state = self.core.state_mut();
        let col_count = state.col_count();
        state.dual_mut().fill(dim, 0.0);
        state.reduced_costs_mut().fill(col_count, 0.0);
        let ops = Ops::new(usize_to_u64(self.model.nnz().max(dim)));
        let _ = self.control.record_residual_check(ops);
        self.solve_rho()?;
        self.apply_dual_step(1.0)
    }

    /// Returns `true` when primals and duals come straight from a fresh factorization of
    /// the unmodified problem.
    fn is_fresh(&self) -> bool {
        self.loop_state.pivots_since_recompute == 0
            && !self.bounds.is_modified()
            && self.core.factor().map(Factorization::eta_count) == Some(0)
    }

    /// Counts a phase completion or terminal re-check, failing once too many were needed.
    fn begin_round(&mut self) -> Result<(), Error> {
        self.loop_state.rounds = self.loop_state.rounds.saturating_add(1);
        if self.loop_state.rounds > MAX_ROUNDS {
            return Err(Error::NumericalFailure {
                stage: "primal_rounds",
            });
        }
        Ok(())
    }

    /// Restores exact bounds and refactorizes so a terminal outcome can be trusted.
    fn settle(&mut self) -> Result<(), Error> {
        self.begin_round()?;
        self.restore_bounds()?;
        self.rebuild()
    }

    /// Widens the bounds of every basic column by a small random amount.
    ///
    /// Nonbasic columns keep resting exactly on their bounds.
    fn perturb(&mut self) -> Result<(), Error> {
        self.loop_state.perturb_rounds = self.loop_state.perturb_rounds.saturating_add(1);
        self.loop_state.stall_count = 0;
        let scale = self.core.policy().primal_tol().get() * PERTURB_FACTOR;
        for (_, &col) in self.core.state().partition().basic_cols().iter() {
            let below = scale * (1.0 + self.rng.next_f64());
            let above = scale * (1.0 + self.rng.next_f64());
            self.bounds.widen(col, below, above)?;
        }
        self.rebuild()
    }

    /// Reloads exact working bounds and moves nonbasic columns back onto them.
    fn restore_bounds(&mut self) -> Result<(), Error> {
        if !self.bounds.is_modified() {
            return Ok(());
        }
        self.bounds.load(self.core)?;
        for col_idx in 0..self.core.state().col_count() {
            let col = slot::key_from_usize::<Col>("primal.cols", col_idx)?;
            self.core.sync_nonbasic_primal(col)?;
        }
        Ok(())
    }

    /// Returns the active stop condition, including the policy iteration cap.
    fn stop_reason(&self) -> Option<StopKind> {
        self.control.stop_reason().or_else(|| {
            let cap = self.core.policy().max_iterations()?;
            (self.control.tallies().iterations >= cap).then_some(StopKind::IterationLimit)
        })
    }

    /// Leaves primal values consistent with the unperturbed bounds after an early stop.
    fn finish_stopped(&mut self) -> Result<(), Error> {
        if self.bounds.is_modified() {
            self.restore_bounds()?;
            self.core.recompute_primal_basic(self.model, self.control)?;
        }
        Ok(())
    }

    /// Excludes `col` from pricing until the next refactorization.
    fn reject(&mut self, col: Col) {
        let _ = self.rejected.insert(col);
    }

    /// Returns the column basic in `pos`.
    fn basic_col(&self, pos: Position) -> Result<Col, Error> {
        self.core
            .state()
            .partition()
            .basic_col(pos)
            .ok_or(Error::DimensionMismatch)
    }
}

#[cfg(test)]
mod tests;
