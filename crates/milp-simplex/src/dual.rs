//! Dual simplex engine with bound-flipping ratio tests and box-bound Phase I.
//!
//! Reads working variable and row bounds strictly from `core.state()`. All returned
//! candidate rays in [`PhaseOutcome`] are in **unscaled** original model coordinates.
//!
//! A start that bound flips cannot make dual feasible is handled by solving the
//! recession-cone subproblem over the auxiliary boxes of [`BoxBounds`]. Its optimum either
//! is a dual feasible basis of the original problem or is itself an improving ray.
//!
//! # References
//!
//! - R. Fourer (1994), "Notes on the Dual Simplex Method", unpublished manuscript.
//! - P. M. J. Harris (1973), "Pivot selection methods of the Devex LP code",
//!   *Mathematical Programming*.
//! - I. Maros (2003), "A generalized dual phase-2 simplex algorithm", *European Journal
//!   of Operational Research*.

mod bounds;
mod iterate;
mod progress;
mod ratio;
mod restore;

use milp_core::index::{BitSet, IndexVec, Key};
use milp_core::sparse::Scattered;

use self::bounds::{BoxBounds, ColumnRange};
use self::iterate::{Iteration, LeavingRow};
use self::progress::LoopState;
use self::ratio::RatioTest;
use crate::basis::SimplexCore;
use crate::counter::RunControl;
use crate::error::Error;
use crate::model::Model;
use crate::outcome::PhaseOutcome;
use crate::slot::{self, Col, Position, Row, Var};
use crate::state;

/// Roundoff allowance on primal feasibility relative to the magnitude of a bound.
const BOUND_ROUNDOFF: f64 = 1e-13;
/// Roundoff allowance on row activities relative to the largest primal value.
const ACTIVITY_ROUNDOFF: f64 = 1e-11;
/// Accepted relative disagreement between two computations of a tableau entry.
const PIVOT_AGREEMENT: f64 = 1e-7;

/// Runs dual simplex iterations against `core.state()` working bounds.
pub(crate) fn solve_dual(
    model: &Model,
    core: &mut SimplexCore,
    control: &mut RunControl<'_>,
) -> Result<PhaseOutcome, Error> {
    if let Some(stop) = control.stop_reason() {
        return Ok(PhaseOutcome::Stopped(stop));
    }
    DualEngine::new(model, core, control)?.run()
}

/// Result of one engine step.
enum Step {
    /// Keep iterating from the current basis.
    Continue,
    /// The current factorization cannot be trusted for the attempted pivot.
    Breakdown,
    /// The solve is over.
    Finish(PhaseOutcome),
}

/// Single-owner dual simplex solve over a borrowed [`SimplexCore`].
struct DualEngine<'a, 'clock> {
    model: &'a Model,
    core: &'a mut SimplexCore,
    control: &'a mut RunControl<'clock>,
    /// Loop counters, pricing rule, and perturbation stream.
    progress: LoopState,
    /// Boxes replacing the working bounds while Phase I runs.
    aux_bounds: Option<BoxBounds>,
    /// Working cost minus original scaled cost, per column.
    shifts: IndexVec<Col, f64>,
    ratio: RatioTest,
    /// Devex reference framework: the columns basic when the weights last restarted.
    reference: BitSet<Col>,
    /// Position-space right-hand side of BTRAN solves.
    unit: Scattered<Position>,
    /// Pivot row of the basis inverse, `B^-T e_p`.
    rho: Scattered<Row>,
    /// Nonbasic entries of the pivot tableau row.
    row_vals: Scattered<Col>,
    /// Scaled matrix column under extraction.
    spike: Scattered<Row>,
    /// Entering tableau column, `B^-1 a_q`.
    alpha: Scattered<Position>,
    /// Row-space change caused by bound flips.
    flip_rhs: Scattered<Row>,
    /// Basic primal change caused by bound flips.
    flip_sol: Scattered<Position>,
    /// Steepest-edge auxiliary vector, `B^-1 rho`.
    tau: Scattered<Position>,
    work: IndexVec<Position, f64>,
    alpha_dense: IndexVec<Position, f64>,
    tau_dense: IndexVec<Position, f64>,
}

impl<'a, 'clock> DualEngine<'a, 'clock> {
    fn new(
        model: &'a Model,
        core: &'a mut SimplexCore,
        control: &'a mut RunControl<'clock>,
    ) -> Result<DualEngine<'a, 'clock>, Error> {
        let dim = model.row_count();
        let rows = slot::checked_len("dual.rows", dim)?;
        let col_count = core.state().col_count();
        let cols = slot::checked_len("dual.cols", col_count)?;
        let mut zeros: IndexVec<Position, f64> = IndexVec::with_capacity(dim);
        zeros.fill(dim, 0.0);
        let mut shifts = IndexVec::with_capacity(col_count);
        shifts.fill(col_count, 0.0);
        Ok(DualEngine {
            model,
            core,
            control,
            progress: LoopState::new(),
            aux_bounds: None,
            shifts,
            ratio: RatioTest::default(),
            reference: BitSet::new(cols),
            unit: Scattered::new(rows),
            rho: Scattered::new(rows),
            row_vals: Scattered::new(cols),
            spike: Scattered::new(rows),
            alpha: Scattered::new(rows),
            flip_rhs: Scattered::new(rows),
            flip_sol: Scattered::new(rows),
            tau: Scattered::new(rows),
            work: zeros.clone(),
            alpha_dense: zeros.clone(),
            tau_dense: zeros,
        })
    }

    fn run(mut self) -> Result<PhaseOutcome, Error> {
        let mut next = self.start();
        loop {
            next = match next {
                Ok(Step::Finish(outcome)) => return self.finish(outcome),
                Ok(Step::Breakdown) => self.recover(),
                Err(err) if Self::is_recoverable(err) => self.recover(),
                Err(err) => return Err(err),
                Ok(Step::Continue) => match self.control.stop_reason() {
                    Some(stop) => Ok(Step::Finish(PhaseOutcome::Stopped(stop))),
                    None => self.advance(),
                },
            };
        }
    }

    /// Returns `true` for basis and floating-point failures a new basis can cure.
    const fn is_recoverable(err: Error) -> bool {
        matches!(
            err,
            Error::NumericalFailure { .. } | Error::SingularBasis { .. }
        )
    }

    /// Performs one pivot, or concludes when no pivot is left.
    fn advance(&mut self) -> Result<Step, Error> {
        if self.progress.is_exhausted(self.core.state().col_count()) {
            return Ok(Step::Finish(PhaseOutcome::NumericalLimit));
        }
        if self.progress.take_perturbation() {
            self.perturb()?;
        }
        match self.iterate()? {
            Iteration::Pivoted => Ok(Step::Continue),
            Iteration::NeedsRefactor => {
                self.refresh()?;
                Ok(Step::Continue)
            }
            Iteration::Breakdown => Ok(Step::Breakdown),
            Iteration::PrimalFeasible => self.conclude_feasible(),
            Iteration::Blocked { leaving, margin } => self.conclude_blocked(leaving, margin),
        }
    }

    /// Returns `true` when the state is not a direct solve of a fresh factorization
    /// under the original costs.
    fn is_dirty(&self) -> bool {
        self.progress.shifted
            || self.progress.pivots_since_recompute > 0
            || self
                .core
                .factor()
                .is_none_or(|factor| factor.eta_count() > 0)
    }

    /// Rebuilds a clean state before any terminal claim. The loop then re-derives the
    /// claim, continuing with further pivots when it no longer holds.
    fn clean_up(&mut self) -> Result<Step, Error> {
        if !self.progress.begin_clean_up() {
            return Ok(Step::Finish(PhaseOutcome::NumericalLimit));
        }
        let _ = self.rebuild_factor()?;
        self.settle()?;
        Ok(Step::Continue)
    }

    fn conclude_feasible(&mut self) -> Result<Step, Error> {
        if self.is_dirty() {
            return self.clean_up();
        }
        let dual_feasible = self.is_dual_feasible()?;
        if self.aux_bounds.is_some() {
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
            self.leave_box_phase()?;
            return Ok(Step::Continue);
        }
        if !dual_feasible || !self.is_primal_consistent() {
            return Ok(Step::Breakdown);
        }
        Ok(Step::Finish(PhaseOutcome::Optimal))
    }

    fn conclude_blocked(&mut self, leaving: LeavingRow, margin: f64) -> Result<Step, Error> {
        if self.is_dirty() {
            return self.clean_up();
        }
        // The origin satisfies every Phase I box, so a blocked row there is roundoff.
        if self.aux_bounds.is_some() || !margin.is_finite() || margin <= leaving.tol {
            return Ok(Step::Finish(PhaseOutcome::NumericalLimit));
        }
        if !self.is_pivot_row_consistent(leaving)? {
            return Ok(Step::Breakdown);
        }
        let mut farkas: IndexVec<Row, f64> = IndexVec::with_capacity(self.model.row_count());
        farkas.fill(self.model.row_count(), 0.0);
        for &row in self.rho.touched() {
            let raw = self.rho.get(row).ok_or(Error::DimensionMismatch)?;
            let value = self
                .core
                .scaling()
                .unscale_dual(row, leaving.direction() * raw);
            if !value.is_finite() {
                return Ok(Step::Finish(PhaseOutcome::NumericalLimit));
            }
            *farkas.get_mut(row).ok_or(Error::DimensionMismatch)? = value;
        }
        Ok(Step::Finish(PhaseOutcome::PrimalInfeasible { farkas }))
    }

    /// Reads the Phase I optimum as an unscaled ray, or `None` when it is not a finite
    /// improving direction.
    fn recession_ray(&self) -> Result<Option<IndexVec<Var, f64>>, Error> {
        let state = self.core.state();
        let snap = self.core.policy().primal_tol().get();
        let mut ray: IndexVec<Var, f64> = IndexVec::with_capacity(self.model.var_count());
        let mut rate = 0.0;
        for (var, &cost) in state.costs().iter() {
            let col = state::structural_col(var);
            let raw = Self::entry(state.primal(), col)?;
            let scaled = if raw.abs() <= snap { 0.0 } else { raw };
            rate += cost * scaled;
            let value = self.core.scaling().unscale_primal(var, scaled);
            if !value.is_finite() {
                return Ok(None);
            }
            let _: Var = ray.push(value)?;
        }
        Ok((rate.is_finite() && rate < 0.0).then_some(ray))
    }

    /// Checks `A x = s` up to the drift limit and the roundoff of the largest value.
    fn is_primal_consistent(&self) -> bool {
        let primal = self.core.state().primal().as_slice();
        let largest = primal.iter().fold(0.0_f64, |acc, x| acc.max(x.abs()));
        let limit = self.core.trigger().drift_limit().get() + ACTIVITY_ROUNDOFF * largest;
        let residual = self.core.max_primal_residual(self.model);
        residual.is_finite() && residual <= limit
    }

    /// Checks that `rho` prices every basic column to a unit vector, without which its
    /// tableau row proves nothing about the violated row.
    fn is_pivot_row_consistent(&mut self, leaving: LeavingRow) -> Result<bool, Error> {
        for position in self.core.state().partition().basic_cols().keys() {
            let col = self
                .core
                .state()
                .partition()
                .basic_col(position)
                .ok_or(Error::DimensionMismatch)?;
            self.core
                .extract_col_sparse(self.model, col, &mut self.spike)?;
            let mut error = if position == leaving.position {
                -1.0
            } else {
                0.0
            };
            let mut magnitude = 1.0;
            for &row in self.spike.touched() {
                let entry = self.spike.get(row).ok_or(Error::DimensionMismatch)?;
                let term = entry * self.rho.get(row).ok_or(Error::DimensionMismatch)?;
                error += term;
                magnitude += term.abs();
            }
            if !error.is_finite() || error.abs() > PIVOT_AGREEMENT * magnitude {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Checks every nonbasic reduced cost against the original working bounds.
    fn is_dual_feasible(&self) -> Result<bool, Error> {
        let state = self.core.state();
        for (col, &status) in state.partition().col_status().iter() {
            if status.is_basic() {
                continue;
            }
            let rc = self.reduced_cost(col)?;
            let tol = self.dual_tol(col)?;
            let range = ColumnRange::working(self.core, col)?;
            // Boxed columns become feasible by resting on the matching bound.
            let resting = if self.aux_bounds.is_some() {
                range.place(status, rc, tol)
            } else {
                status
            };
            if resting.dual_violation(rc, tol) > 0.0 {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Returns the bounds the current phase enforces on `col`.
    fn range(&self, col: Col) -> Result<ColumnRange, Error> {
        match self.aux_bounds {
            Some(boxes) => Ok(boxes.relax(self.core.state().col_bounds(col)?)),
            None => ColumnRange::working(self.core, col),
        }
    }

    /// Returns the dual tolerance of `col`, relative to its own scaled cost only.
    fn dual_tol(&self, col: Col) -> Result<f64, Error> {
        let cost = self.core.state().col_cost(col)?;
        Ok(self.core.policy().dual_tol().get() * (1.0 + cost.abs()))
    }

    fn reduced_cost(&self, col: Col) -> Result<f64, Error> {
        let rc = Self::entry(self.core.state().reduced_costs(), col)?;
        if rc.is_finite() {
            Ok(rc)
        } else {
            Err(Error::NumericalFailure {
                stage: "dual_reduced_cost",
            })
        }
    }

    fn entry<K: Key>(table: &IndexVec<K, f64>, key: K) -> Result<f64, Error> {
        table.get(key).copied().ok_or(Error::DimensionMismatch)
    }

    fn entry_mut<K: Key>(table: &mut IndexVec<K, f64>, key: K) -> Result<&mut f64, Error> {
        table.get_mut(key).ok_or(Error::DimensionMismatch)
    }
}

#[cfg(test)]
mod tests;
