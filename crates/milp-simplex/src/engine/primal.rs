//! Primal simplex Phase I / Phase II engine.
//!
//! Uses shared [`SimplexLoop`], [`PerturbState`], lazy [`WorkingOverlay`], and
//! single-owner [`EngineState`] + [`SolveEnv`]. Wires `refactorize_or_repair` with
//! slot-preserving edge-weight updates before ever falling back to the logical basis.

mod pivot;
mod ratio;
mod weights;

use milp_core::clock::{CounterFamily, Ops};
use milp_core::index::{BitSet, IndexVec};
use milp_core::util::usize_to_u64;

use self::ratio::{Breakpoint, StepChoice};
use self::weights::ColWeights;
use crate::counter::RunControl;
use crate::engine::kernel::{
    HarrisCandidate, PerturbState, SimplexLoop, SolveEnv, WorkingOverlay, apply_dual_step,
};
use crate::engine::phase::PhaseOutcome;
use crate::engine::state::{EngineState, RepairMode, SimplexWorkspace, Status};
use crate::error::{Error, Stage, TableKind};
use crate::slot::{Col, ColumnKind, LpCol, LpRow, Position, classify_col};

const PERTURB_SEED: u64 = 0;
const PERTURB_FACTOR: f64 = 10.0;
/// Block width for deterministic wrap-around partial pricing.
const PARTIAL_PRICE_BLOCK: usize = 256;

/// Runs primal simplex iterations against `env` using single-owner `state` and `workspace`.
pub(crate) fn solve_primal(
    env: SolveEnv<'_>,
    state: &mut EngineState,
    workspace: &mut SimplexWorkspace,
    control: &mut RunControl<'_>,
) -> Result<PhaseOutcome, Error> {
    if let Some(stop) = control.stop_reason() {
        return Ok(PhaseOutcome::Stopped(stop));
    }
    Engine::new(env, state, control)?.run(workspace)
}

/// Active primal simplex phase; `infeasible_count` exists only in Phase I so Phase II
/// cannot carry a stale count.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    Phase1 { infeasible_count: usize },
    Phase2,
}

#[derive(Clone, Copy, Debug)]
struct EnteringCol {
    col: Col,
    sign: f64,
    rc: f64,
}

/// Phase I piecewise-linear objective state with reusable cost buffer.
struct PhaseObjective {
    phase: Phase,
    phase_costs: IndexVec<Position, f64>,
}

impl PhaseObjective {
    const fn infeasible_count(&self) -> usize {
        match self.phase {
            Phase::Phase1 { infeasible_count } => infeasible_count,
            Phase::Phase2 => 0,
        }
    }

    const fn dec_infeasible(&mut self) {
        if let Phase::Phase1 { infeasible_count } = &mut self.phase {
            *infeasible_count = infeasible_count.saturating_sub(1);
        }
    }

    const fn is_phase1(&self) -> bool {
        matches!(self.phase, Phase::Phase1 { .. })
    }
}

/// Working bound overlay, rejected columns, reusable ratio-test buffers, and pricing cursor.
struct PrimalScratch {
    overlay: WorkingOverlay,
    rejected: BitSet<Col>,
    breakpoints: Vec<Breakpoint>,
    harris: Vec<HarrisCandidate<Breakpoint>>,
    pricing_cursor: usize,
}

/// Single-owner primal simplex engine (`8` fields).
struct Engine<'a, 'c> {
    env: SolveEnv<'a>,
    state: &'a mut EngineState,
    control: &'a mut RunControl<'c>,
    objective: PhaseObjective,
    progress: SimplexLoop,
    perturb: PerturbState,
    weights: ColWeights,
    scratch: PrimalScratch,
}

impl<'a, 'c> Engine<'a, 'c> {
    fn new(
        env: SolveEnv<'a>,
        state: &'a mut EngineState,
        control: &'a mut RunControl<'c>,
    ) -> Result<Engine<'a, 'c>, Error> {
        let row_count = TableKind::PrimalRows.checked_len(env.lp.row_count())?;
        let col_count = TableKind::PrimalCols.checked_len(state.basis.partition().col_count())?;
        Ok(Engine {
            env,
            state,
            control,
            objective: PhaseObjective {
                phase: Phase::Phase2,
                phase_costs: IndexVec::constant(env.lp.row_count(), 0.0),
            },
            progress: SimplexLoop::primal(),
            perturb: PerturbState::new(PERTURB_SEED, PERTURB_FACTOR),
            weights: ColWeights::new(
                env.pricing,
                row_count,
                col_count,
                env.numerics.min_edge_weight().get(),
            ),
            scratch: PrimalScratch {
                overlay: WorkingOverlay::new(),
                rejected: BitSet::new(col_count),
                breakpoints: Vec::new(),
                harris: Vec::new(),
                pricing_cursor: 0,
            },
        })
    }

    fn run(mut self, ws: &mut SimplexWorkspace) -> Result<PhaseOutcome, Error> {
        let mut attempt = self.start(ws);
        loop {
            attempt = match attempt {
                Ok(()) => match self.advance(ws) {
                    Ok(None) => Ok(()),
                    Ok(Some(outcome)) => return Ok(outcome),
                    Err(err) => Err(err),
                },
                Err(Error::NumericalFailure { .. } | Error::SingularBasis { .. }) => {
                    if !self.progress.begin_retry() {
                        return Ok(PhaseOutcome::NumericalLimit);
                    }
                    self.restart_from_logical(ws)
                }
                Err(err) => return Err(err),
            };
        }
    }

    fn start(&mut self, ws: &mut SimplexWorkspace) -> Result<(), Error> {
        self.scratch.overlay.clear();
        self.scratch.pricing_cursor = 0;
        self.normalize_nonbasics()?;
        self.state
            .basis
            .ensure_factor_scaled(self.env.lp, self.env.numerics, self.control)?;
        self.weights.reset(
            self.env.lp,
            &self.state.basis,
            ws,
            self.env.numerics.zero_tol().get(),
        )?;
        self.evaluate(ws)
    }

    fn restart_from_logical(&mut self, ws: &mut SimplexWorkspace) -> Result<(), Error> {
        self.progress.reset_recompute();
        self.progress.reset_stall();
        self.scratch.overlay.clear();
        self.scratch.pricing_cursor = 0;
        self.state.basis.reset_to_logical(
            self.env.view,
            self.env.scaling,
            &mut self.state.iterate,
            self.env.numerics,
            self.control,
        )?;
        self.weights.reset(
            self.env.lp,
            &self.state.basis,
            ws,
            self.env.numerics.zero_tol().get(),
        )?;
        self.scratch.rejected.clear();
        self.evaluate(ws)
    }

    fn advance(&mut self, ws: &mut SimplexWorkspace) -> Result<Option<PhaseOutcome>, Error> {
        if let Some(stop) = self.control.stop_reason() {
            self.finish_stopped(ws)?;
            return Ok(Some(PhaseOutcome::Stopped(stop)));
        }
        if self.objective.is_phase1() && self.objective.infeasible_count() == 0 {
            self.begin_round()?;
            self.rebuild(ws)?;
            return Ok(None);
        }
        let Some(priced) = self.select_entering()? else {
            if !self.is_fresh() {
                self.settle(ws)?;
                return Ok(None);
            }
            return self.conclude().map(Some);
        };
        self.transform_entering(priced.col, ws)?;
        let Some(entering) = self.refine_reduced_cost(priced.col, ws)? else {
            return Ok(None);
        };
        match self.ratio_test(entering, ws)? {
            StepChoice::Flip { travel } => self.flip(entering, travel, ws)?,
            StepChoice::Pivot(blocking) => self.pivot(entering, blocking, ws)?,
            StepChoice::Unbounded if self.is_fresh() => match self.objective.phase {
                Phase::Phase1 { .. } => {
                    let _ = self.scratch.rejected.insert(entering.col);
                }
                Phase::Phase2 => return self.unbounded_ray(entering, ws).map(Some),
            },
            StepChoice::Unbounded => self.settle(ws)?,
        }
        if self.progress.take_perturbation() && !self.scratch.overlay.is_perturbed() {
            self.perturb(ws)?;
        }
        Ok(None)
    }

    fn select_entering(&mut self) -> Result<Option<EnteringCol>, Error> {
        let tol = self.env.numerics.dual_tol().get();
        let col_count = self.state.basis.partition().col_count();
        if col_count == 0 {
            return Ok(None);
        }
        let is_bland = self.progress.is_bland();
        let start = if is_bland {
            0
        } else {
            self.scratch.pricing_cursor % col_count
        };
        let block = if is_bland {
            col_count
        } else {
            PARTIAL_PRICE_BLOCK.min(col_count)
        };
        let mut best: Option<(EnteringCol, f64)> = None;
        let mut scanned = 0_usize;
        while scanned < col_count {
            let idx = (start + scanned) % col_count;
            scanned = scanned.saturating_add(1);
            let col = TableKind::PrimalCols.key_from_usize::<Col>(idx)?;
            let status = self
                .state
                .basis
                .partition()
                .status(col)
                .ok_or(Error::DimensionMismatch)?;
            if !status.is_basic() {
                let rc = self
                    .state
                    .iterate
                    .reduced_costs
                    .get(col)
                    .copied()
                    .ok_or(Error::DimensionMismatch)?;
                if !rc.is_finite() {
                    return Err(Error::NumericalFailure {
                        stage: Stage::PrimalReducedCost,
                    });
                }
                if let Some(sign) = status.entering_sign(rc, tol)
                    && !self.scratch.rejected.contains(col)
                {
                    let candidate = EnteringCol { col, sign, rc };
                    if is_bland {
                        let ops = Ops::new(usize_to_u64(scanned));
                        let _ = self.control.record(CounterFamily::Scan, ops);
                        return Ok(Some(candidate));
                    }
                    let score = rc * rc / self.weights.weight(col);
                    let score = if score.is_finite() { score } else { f64::MAX };
                    if best.is_none_or(|(_, top)| score.total_cmp(&top).is_gt()) {
                        best = Some((candidate, score));
                    }
                }
            }
            if !is_bland && scanned.is_multiple_of(block) && best.is_some() {
                break;
            }
        }
        if !is_bland {
            self.scratch.pricing_cursor = (start + scanned) % col_count;
        }
        let ops = Ops::new(usize_to_u64(scanned));
        let _ = self.control.record(CounterFamily::Scan, ops);
        Ok(best.map(|(candidate, _)| candidate))
    }

    fn conclude(&self) -> Result<PhaseOutcome, Error> {
        if self.scratch.rejected.count_ones() > 0 {
            return Ok(PhaseOutcome::NumericalLimit);
        }
        match self.objective.phase {
            Phase::Phase1 { .. } => self.farkas_ray(),
            Phase::Phase2 if self.is_optimal()? => Ok(PhaseOutcome::Optimal),
            Phase::Phase2 => Ok(PhaseOutcome::NumericalLimit),
        }
    }

    fn is_optimal(&self) -> Result<bool, Error> {
        let primal_tol = self.env.numerics.primal_tol().get();
        let dual_tol = self.env.numerics.dual_tol().get();
        for (col, &status) in self.state.basis.partition().col_status().iter() {
            let x = self
                .state
                .iterate
                .primal
                .get(col)
                .copied()
                .ok_or(Error::DimensionMismatch)?;
            let rc = self
                .state
                .iterate
                .reduced_costs
                .get(col)
                .copied()
                .ok_or(Error::DimensionMismatch)?;
            if !x.is_finite()
                || !rc.is_finite()
                || self
                    .scratch
                    .overlay
                    .violation_sign(self.env.lp, col, x, primal_tol)?
                    != 0.0
                || status.dual_violation(rc, dual_tol) != 0.0
            {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn farkas_ray(&self) -> Result<PhaseOutcome, Error> {
        let mut farkas: IndexVec<LpRow, f64> = IndexVec::with_capacity(self.env.view.row_count());
        let mut has_support = false;
        for (row, &y) in self.state.iterate.dual.iter() {
            let value = self.env.scaling.unscale_dual(row, y)?;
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

    fn unbounded_ray(
        &self,
        entering: EnteringCol,
        ws: &SimplexWorkspace,
    ) -> Result<PhaseOutcome, Error> {
        let var_count = self.env.view.var_count();
        let mut ray: IndexVec<LpCol, f64> = IndexVec::constant(var_count, 0.0);
        self.set_ray_entry(&mut ray, entering.col, entering.sign)?;
        for &pos in ws.tableau.alpha.touched() {
            let alpha = ws.tableau.alpha.get(pos).ok_or(Error::DimensionMismatch)?;
            self.set_ray_entry(&mut ray, self.basic_col(pos)?, -entering.sign * alpha)?;
        }
        Ok(if ray.iter().all(|(_, value)| value.is_finite()) {
            PhaseOutcome::DualInfeasible { ray }
        } else {
            PhaseOutcome::NumericalLimit
        })
    }

    fn set_ray_entry(
        &self,
        ray: &mut IndexVec<LpCol, f64>,
        col: Col,
        scaled: f64,
    ) -> Result<(), Error> {
        if let ColumnKind::Structural(lp_col) =
            classify_col(self.env.view.var_count(), self.env.view.row_count(), col)?
        {
            *ray.get_mut(lp_col).ok_or(Error::DimensionMismatch)? =
                self.env.scaling.unscale_primal(lp_col, scaled)?;
        }
        Ok(())
    }

    fn normalize_nonbasics(&mut self) -> Result<(), Error> {
        let col_count = self.state.basis.partition().col_count();
        for col_idx in 0..col_count {
            let col = TableKind::PrimalCols.key_from_usize::<Col>(col_idx)?;
            let status = self
                .state
                .basis
                .partition()
                .status(col)
                .ok_or(Error::DimensionMismatch)?;
            if status.is_basic() {
                continue;
            }
            let interval = self.env.view.ext_col_bounds(col)?;
            let x = self
                .state
                .iterate
                .primal
                .get(col)
                .copied()
                .ok_or(Error::DimensionMismatch)?;
            let keep = !interval.is_fixed()
                && match status {
                    Status::AtLower => interval.lower().is_finite(),
                    Status::AtUpper => interval.upper().is_finite(),
                    Status::SuperBasic => self.scratch.overlay.is_interior(self.env.lp, col, x)?,
                    Status::Fixed | Status::Basic { .. } => false,
                };
            if !keep {
                let next = Status::default_nonbasic(interval).0;
                self.state.basis.set_nonbasic_status(col, next)?;
                *self
                    .state
                    .iterate
                    .primal
                    .get_mut(col)
                    .ok_or(Error::DimensionMismatch)? = 0.0;
            }
            self.state.iterate.sync_nonbasic_primal_scaled(
                self.env.lp,
                self.state.basis.partition(),
                col,
            )?;
        }
        Ok(())
    }

    fn rebuild(&mut self, ws: &mut SimplexWorkspace) -> Result<(), Error> {
        let report = self.state.basis.refactorize_or_repair(
            self.env.eval(),
            &mut self.state.iterate,
            RepairMode::RestingBound,
            self.control,
        )?;
        if !report.is_intact() {
            self.weights
                .repair_slots(self.state.basis.partition(), &report.repaired_slots)?;
        }
        self.scratch.rejected.clear();
        self.evaluate(ws)
    }

    fn evaluate(&mut self, ws: &mut SimplexWorkspace) -> Result<(), Error> {
        self.progress.reset_recompute();
        self.state.iterate.recompute_primal_basic(
            self.env.eval(),
            &self.state.basis,
            ws,
            self.control,
        )?;
        let tol = self.env.numerics.primal_tol().get();
        let mut infeasible_count = 0_usize;
        ws.tableau.unit.clear();
        for (pos, cost) in self.objective.phase_costs.iter_mut() {
            let col = self
                .state
                .basis
                .partition()
                .basic_col(pos)
                .ok_or(Error::DimensionMismatch)?;
            let x = self
                .state
                .iterate
                .primal
                .get(col)
                .copied()
                .ok_or(Error::DimensionMismatch)?;
            *cost = self
                .scratch
                .overlay
                .violation_sign(self.env.lp, col, x, tol)?;
            if *cost != 0.0 {
                infeasible_count = infeasible_count.saturating_add(1);
                ws.tableau.unit.set(pos, *cost)?;
            }
        }
        if infeasible_count == 0 {
            self.objective.phase = Phase::Phase2;
            return self.state.iterate.recompute_duals(
                self.env.eval(),
                self.env.costs,
                &self.state.basis,
                ws,
                self.control,
            );
        }
        self.objective.phase = Phase::Phase1 { infeasible_count };
        self.state.iterate.dual.fill(self.env.lp.row_count(), 0.0);
        self.state
            .iterate
            .reduced_costs
            .fill(self.state.basis.partition().col_count(), 0.0);
        let ops = Ops::new(usize_to_u64(self.env.lp.nnz().max(self.env.lp.row_count())));
        let _ = self.control.record_residual_check(ops);
        self.solve_rho(ws)?;
        apply_dual_step(
            &mut self.state.iterate,
            &ws.tableau.rho,
            &ws.tableau.row_vals,
            1.0,
        )
    }

    fn is_fresh(&self) -> bool {
        self.progress.pivots_since_recompute() == 0
            && !self.scratch.overlay.is_modified()
            && self.state.basis.eta_count() == Some(0)
    }

    fn begin_round(&mut self) -> Result<(), Error> {
        if !self.progress.begin_clean_up() {
            return Err(Error::NumericalFailure {
                stage: Stage::PrimalRounds,
            });
        }
        Ok(())
    }

    fn settle(&mut self, ws: &mut SimplexWorkspace) -> Result<(), Error> {
        self.begin_round()?;
        self.restore_bounds()?;
        self.rebuild(ws)
    }

    fn perturb(&mut self, ws: &mut SimplexWorkspace) -> Result<(), Error> {
        let base_tol = self.env.numerics.primal_tol().get();
        let basic_count = self.state.basis.partition().row_count();
        for pos_idx in 0..basic_count {
            let pos = TableKind::PrimalRows.key_from_usize::<Position>(pos_idx)?;
            let col = self
                .state
                .basis
                .partition()
                .basic_col(pos)
                .ok_or(Error::DimensionMismatch)?;
            let below = self.perturb.next_magnitude(base_tol);
            let above = self.perturb.next_magnitude(base_tol);
            self.scratch.overlay.widen(self.env.lp, col, below, above)?;
        }
        self.rebuild(ws)
    }

    fn restore_bounds(&mut self) -> Result<(), Error> {
        if !self.scratch.overlay.is_modified() {
            return Ok(());
        }
        self.scratch.overlay.clear();
        for col_idx in 0..self.state.basis.partition().col_count() {
            let col = TableKind::PrimalCols.key_from_usize::<Col>(col_idx)?;
            self.state.iterate.sync_nonbasic_primal_scaled(
                self.env.lp,
                self.state.basis.partition(),
                col,
            )?;
        }
        Ok(())
    }

    fn finish_stopped(&mut self, ws: &mut SimplexWorkspace) -> Result<(), Error> {
        if self.scratch.overlay.is_modified() {
            self.restore_bounds()?;
            self.state.iterate.recompute_primal_basic(
                self.env.eval(),
                &self.state.basis,
                ws,
                self.control,
            )?;
        }
        Ok(())
    }

    fn basic_col(&self, pos: Position) -> Result<Col, Error> {
        self.state
            .basis
            .partition()
            .basic_col(pos)
            .ok_or(Error::DimensionMismatch)
    }
}

#[cfg(test)]
mod tests;
