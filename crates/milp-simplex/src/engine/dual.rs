//! Dual simplex engine with bound-flipping ratio tests, box-bound Phase I, and optional
//! active-column mask for zero-rebuild sifting.

mod bounds;
mod iterate;
mod ratio;
mod restore;
pub(crate) mod weights;

use milp_core::index::{BitSet, IndexVec};
use milp_core::sparse::Scattered;

use self::bounds::{BoxBounds, ColumnRange};
use self::iterate::{Iteration, LeavingRow};
use self::ratio::RatioTest;
use self::weights::DualWeights;
use crate::counter::RunControl;
use crate::engine::kernel::{PerturbState, SimplexLoop, SolveEnv, extract_col_sparse};
use crate::engine::phase::PhaseOutcome;
use crate::engine::state::{EngineState, SimplexWorkspace};
use crate::error::{Error, Stage, TableKind};
use crate::model::Model;
use crate::slot::{Col, LpCol, LpRow, Position, structural_col};

/// Roundoff allowance on row activities relative to the largest primal value.
const ACTIVITY_ROUNDOFF: f64 = 1e-11;
/// Deterministic dual cost perturbation seed.
const PERTURB_SEED: u64 = 0x6475_616C;
/// Perturbation multiplier over local dual tolerance.
const PERTURB_FACTOR: f64 = 50.0;

/// Bound-flip ratio-test state and applied dual cost shifts.
struct FlipState {
    shifts: IndexVec<Col, f64>,
    ratio: RatioTest,
}

/// Reusable sparse buffers for bound-flip solves, kept separate from [`DualEngine`].
struct FlipScratch {
    rhs: Scattered<LpRow>,
    sol: Scattered<Position>,
}

/// Mutable scratch bundle threaded through dual simplex iterations.
struct DualWork<'a> {
    ws: &'a mut SimplexWorkspace,
    flip: &'a mut FlipScratch,
}

/// Optional auxiliary box bounds and active-column mask restricting entering/flip columns.
struct DualScope<'a> {
    aux_bounds: Option<BoxBounds>,
    allowed_cols: Option<&'a BitSet<LpCol>>,
}

/// Runs dual simplex iterations against `env` using single-owner `state` and `workspace`.
pub(crate) fn solve_dual(
    env: SolveEnv<'_>,
    state: &mut EngineState,
    workspace: &mut SimplexWorkspace,
    control: &mut RunControl<'_>,
) -> Result<PhaseOutcome, Error> {
    solve_dual_masked(env, state, workspace, None, control)
}

/// Runs dual simplex while restricting nonbasic structural entering/flip candidates to
/// `allowed_cols` when `Some` (used by active-column-mask sifting).
pub(crate) fn solve_dual_masked(
    env: SolveEnv<'_>,
    state: &mut EngineState,
    workspace: &mut SimplexWorkspace,
    allowed_cols: Option<&BitSet<LpCol>>,
    control: &mut RunControl<'_>,
) -> Result<PhaseOutcome, Error> {
    if let Some(stop) = control.stop_reason() {
        return Ok(PhaseOutcome::Stopped(stop));
    }
    let rows = TableKind::DualRows.checked_len(env.view.row_count())?;
    let mut flip = FlipScratch {
        rhs: Scattered::new(rows),
        sol: Scattered::new(rows),
    };
    let mut work = DualWork {
        ws: workspace,
        flip: &mut flip,
    };
    DualEngine::new(env, state, allowed_cols, control)?.run(&mut work)
}

enum Step {
    Continue,
    Breakdown,
    Finish(PhaseOutcome),
}

/// Single-owner dual simplex engine (`8` fields).
struct DualEngine<'a, 'clock> {
    env: SolveEnv<'a>,
    state: &'a mut EngineState,
    control: &'a mut RunControl<'clock>,
    progress: SimplexLoop,
    perturb: PerturbState,
    weights: DualWeights,
    flip: FlipState,
    scope: DualScope<'a>,
}

impl<'a, 'clock> DualEngine<'a, 'clock> {
    fn new(
        env: SolveEnv<'a>,
        state: &'a mut EngineState,
        allowed_cols: Option<&'a BitSet<LpCol>>,
        control: &'a mut RunControl<'clock>,
    ) -> Result<DualEngine<'a, 'clock>, Error> {
        let rows = TableKind::DualRows.checked_len(env.view.row_count())?;
        let col_count = state.basis.partition().col_count();
        let cols = TableKind::DualCols.checked_len(col_count)?;
        let weights = DualWeights::new(
            env.pricing,
            rows,
            cols,
            env.numerics.min_edge_weight().get(),
        );
        Ok(DualEngine {
            env,
            state,
            control,
            progress: SimplexLoop::dual(),
            perturb: PerturbState::new(PERTURB_SEED, PERTURB_FACTOR),
            weights,
            flip: FlipState {
                shifts: IndexVec::constant(col_count, 0.0),
                ratio: RatioTest::default(),
            },
            scope: DualScope {
                aux_bounds: None,
                allowed_cols,
            },
        })
    }

    fn model(&self) -> &'a Model {
        self.env.view.model()
    }

    fn col_allowed(&self, col: Col) -> bool {
        let Some(mask) = self.scope.allowed_cols else {
            return true;
        };
        if col.index() < self.env.view.var_count() {
            mask.contains(LpCol::new(col.get()))
        } else {
            true
        }
    }

    fn run(mut self, work: &mut DualWork<'_>) -> Result<PhaseOutcome, Error> {
        let mut next = self.start(work);
        loop {
            next = match next {
                Ok(Step::Finish(outcome)) => return self.finish(outcome, work),
                Ok(Step::Breakdown) => self.recover(work),
                Err(err) if Self::is_recoverable(err) => self.recover(work),
                Err(err) => return Err(err),
                Ok(Step::Continue) => match self.control.stop_reason() {
                    Some(stop) => Ok(Step::Finish(PhaseOutcome::Stopped(stop))),
                    None => self.advance(work),
                },
            };
        }
    }

    const fn is_recoverable(err: Error) -> bool {
        matches!(
            err,
            Error::NumericalFailure { .. } | Error::SingularBasis { .. }
        )
    }

    fn advance(&mut self, work: &mut DualWork<'_>) -> Result<Step, Error> {
        if self
            .progress
            .is_exhausted(self.state.basis.partition().col_count())
        {
            return Ok(Step::Finish(PhaseOutcome::NumericalLimit));
        }
        if self.progress.take_perturbation() {
            self.perturb()?;
        }
        match self.iterate_once(work)? {
            Iteration::Pivoted => Ok(Step::Continue),
            Iteration::NeedsRefactor => {
                self.refresh(work)?;
                Ok(Step::Continue)
            }
            Iteration::Breakdown => Ok(Step::Breakdown),
            Iteration::PrimalFeasible => self.conclude_feasible(work),
            Iteration::Blocked { leaving, margin } => self.conclude_blocked(leaving, margin, work),
        }
    }

    fn is_dirty(&self) -> bool {
        self.progress.is_shifted()
            || self.progress.pivots_since_recompute() > 0
            || self.state.basis.eta_count().is_none_or(|c| c > 0)
    }

    fn clean_up(&mut self, work: &mut DualWork<'_>) -> Result<Step, Error> {
        if !self.progress.begin_clean_up() {
            return Ok(Step::Finish(PhaseOutcome::NumericalLimit));
        }
        let _ = self.rebuild_factor()?;
        self.settle(work)?;
        Ok(Step::Continue)
    }

    fn conclude_feasible(&mut self, work: &mut DualWork<'_>) -> Result<Step, Error> {
        if self.is_dirty() {
            return self.clean_up(work);
        }
        let dual_feasible = self.is_dual_feasible()?;
        if self.scope.aux_bounds.is_some() {
            if !dual_feasible {
                if !self.is_primal_consistent() {
                    return Ok(Step::Breakdown);
                }
                let outcome = self
                    .recession_ray()?
                    .map_or(PhaseOutcome::NumericalLimit, |ray| {
                        PhaseOutcome::DualInfeasible { ray }
                    });
                return Ok(Step::Finish(outcome));
            }
            self.leave_box_phase(work)?;
            return Ok(Step::Continue);
        }
        if !dual_feasible || !self.is_primal_consistent() {
            return Ok(Step::Breakdown);
        }
        Ok(Step::Finish(PhaseOutcome::Optimal))
    }

    fn conclude_blocked(
        &mut self,
        leaving: LeavingRow,
        margin: f64,
        work: &mut DualWork<'_>,
    ) -> Result<Step, Error> {
        if self.is_dirty() {
            return self.clean_up(work);
        }
        if self.scope.aux_bounds.is_some() || !margin.is_finite() || margin <= leaving.tol {
            return Ok(Step::Finish(PhaseOutcome::NumericalLimit));
        }
        if !self.is_pivot_row_consistent(leaving, work)? {
            return Ok(Step::Breakdown);
        }
        let mut farkas: IndexVec<LpRow, f64> = IndexVec::constant(self.env.view.row_count(), 0.0);
        for &row in work.ws.tableau.rho.touched() {
            let raw = work
                .ws
                .tableau
                .rho
                .get(row)
                .ok_or(Error::DimensionMismatch)?;
            let value = self
                .env
                .scaling
                .unscale_dual(row, leaving.direction() * raw)?;
            if !value.is_finite() {
                return Ok(Step::Finish(PhaseOutcome::NumericalLimit));
            }
            *farkas.get_mut(row).ok_or(Error::DimensionMismatch)? = value;
        }
        Ok(Step::Finish(PhaseOutcome::PrimalInfeasible { farkas }))
    }

    fn recession_ray(&self) -> Result<Option<IndexVec<LpCol, f64>>, Error> {
        let snap = self.env.numerics.primal_tol().get();
        let mut ray: IndexVec<LpCol, f64> = IndexVec::with_capacity(self.env.view.var_count());
        let mut rate = 0.0;
        for lp_col in self.model().bounds().keys() {
            let cost = self.env.costs.var_cost(lp_col)?;
            let col = structural_col(lp_col);
            let raw = self
                .state
                .iterate
                .primal
                .get(col)
                .copied()
                .ok_or(Error::DimensionMismatch)?;
            let scaled = if raw.abs().total_cmp(&snap).is_le() {
                0.0
            } else {
                raw
            };
            rate += cost * scaled;
            let value = self.env.scaling.unscale_primal(lp_col, scaled)?;
            if !value.is_finite() {
                return Ok(None);
            }
            let _ = ray.push(value)?;
        }
        Ok((rate.is_finite() && rate.total_cmp(&0.0).is_lt()).then_some(ray))
    }

    fn is_primal_consistent(&self) -> bool {
        let largest = self.state.iterate.primal.norm_inf();
        let limit = self.env.numerics.drift_limit().get() + ACTIVITY_ROUNDOFF * largest;
        let residual = self
            .state
            .iterate
            .max_primal_residual(self.model(), self.env.scaling);
        residual.is_finite() && residual.total_cmp(&limit).is_le()
    }

    fn is_pivot_row_consistent(
        &mut self,
        leaving: LeavingRow,
        work: &mut DualWork<'_>,
    ) -> Result<bool, Error> {
        let basic_count = self.state.basis.partition().row_count();
        for pos_idx in 0..basic_count {
            let position = TableKind::DualRows.key_from_usize::<Position>(pos_idx)?;
            let col = self
                .state
                .basis
                .partition()
                .basic_col(position)
                .ok_or(Error::DimensionMismatch)?;
            extract_col_sparse(
                self.model(),
                self.env.scaling,
                col,
                &mut work.ws.tableau.spike,
            )?;
            let mut error = if position == leaving.position {
                -1.0
            } else {
                0.0
            };
            let mut magnitude = 1.0;
            for &row in work.ws.tableau.spike.touched() {
                let entry = work
                    .ws
                    .tableau
                    .spike
                    .get(row)
                    .ok_or(Error::DimensionMismatch)?;
                let mult = work
                    .ws
                    .tableau
                    .rho
                    .get(row)
                    .ok_or(Error::DimensionMismatch)?;
                let term = entry * mult;
                error += term;
                magnitude += term.abs();
            }
            if !error.is_finite() || error.abs().total_cmp(&(1e-7 * magnitude)).is_gt() {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn is_dual_feasible(&self) -> Result<bool, Error> {
        for (col, &status) in self.state.basis.partition().col_status().iter() {
            if status.is_basic() || !self.col_allowed(col) {
                continue;
            }
            let rc = self.reduced_cost(col)?;
            let tol = self.dual_tol(col)?;
            let range = ColumnRange::working(self.env.view, self.env.scaling, col)?;
            let resting = if self.scope.aux_bounds.is_some() {
                range.place(status, rc, tol)
            } else {
                status
            };
            if resting.dual_violation(rc, tol).total_cmp(&0.0).is_gt() {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn range(&self, col: Col) -> Result<ColumnRange, Error> {
        match self.scope.aux_bounds {
            Some(boxes) => Ok(boxes.relax(self.env.view.ext_col_bounds(col)?)),
            None => ColumnRange::working(self.env.view, self.env.scaling, col),
        }
    }

    fn dual_tol(&self, col: Col) -> Result<f64, Error> {
        let cost =
            self.env
                .costs
                .col_cost(self.env.view.var_count(), self.env.view.row_count(), col)?;
        Ok(self.env.numerics.dual_tol_for(cost))
    }

    fn reduced_cost(&self, col: Col) -> Result<f64, Error> {
        let rc = self
            .state
            .iterate
            .reduced_costs
            .get(col)
            .copied()
            .ok_or(Error::DimensionMismatch)?;
        if rc.is_finite() {
            Ok(rc)
        } else {
            Err(Error::NumericalFailure {
                stage: Stage::DualReducedCost,
            })
        }
    }
}

#[cfg(test)]
mod tests;
