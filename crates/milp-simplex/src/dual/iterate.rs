//! One dual simplex iteration: pricing, ratio test, solves, and incremental updates.
//!
//! Every solve against the old basis finishes before the basis changes, so a rejected
//! update leaves the state untouched.

use milp_core::clock::{CounterFamily, Ops};
use milp_core::util::{i64_to_f64, usize_to_u64};

use super::ratio::{Candidate, RatioRule};
use super::{BOUND_ROUNDOFF, DualEngine, PIVOT_AGREEMENT};
use crate::basis::{DEFAULT_DEVEX_RESET_PERIOD, PricingWeights, RefactorReason};
use crate::error::Error;
use crate::slot::{self, Col, Position};
use crate::state::{self, Status};

/// Result of one attempted iteration.
pub(super) enum Iteration {
    /// The basis changed.
    Pivoted,
    /// The basis changed and its factorization should be rebuilt.
    NeedsRefactor,
    /// The pivot was rejected before any state changed.
    Breakdown,
    /// No basic column violates its bounds.
    PrimalFeasible,
    /// No column can repair the violated row.
    Blocked {
        /// The violated row.
        leaving: LeavingRow,
        /// Violation left with every nonbasic column at its most helpful bound.
        margin: f64,
    },
}

/// Basic column chosen to leave at its violated bound.
#[derive(Clone, Copy, Debug)]
pub(super) struct LeavingRow {
    pub(super) position: Position,
    pub(super) col: Col,
    /// Violated bound the column leaves at.
    pub(super) bound: f64,
    /// Signed violation, positive above the upper bound.
    pub(super) excess: f64,
    /// Primal tolerance of the violated bound.
    pub(super) tol: f64,
}

impl LeavingRow {
    /// Returns the sign of the dual step along the pivot row.
    pub(super) fn direction(&self) -> f64 {
        if self.excess > 0.0 { 1.0 } else { -1.0 }
    }
}

impl DualEngine<'_, '_> {
    pub(super) fn iterate(&mut self) -> Result<Iteration, Error> {
        let Some(leaving) = self.select_leaving()? else {
            return Ok(Iteration::PrimalFeasible);
        };
        self.control.record_iteration();
        self.unit.clear();
        self.unit.set(leaving.position, 1.0)?;
        self.core
            .solve_btran_sparse(&self.unit, &mut self.rho, &mut self.work)?;
        self.price_row()?;

        self.collect_candidates(leaving)?;
        let excess = leaving.excess.abs();
        let Some(entering) = self.ratio.select(self.progress.rule, excess, leaving.tol)? else {
            let margin = self.ratio.margin(excess);
            return Ok(Iteration::Blocked { leaving, margin });
        };
        if !self.solve_entering(leaving, entering)? {
            return Ok(Iteration::Breakdown);
        }
        self.solve_flips()?;
        if matches!(self.core.weights(), PricingWeights::SteepestEdge { .. }) {
            self.core
                .solve_ftran_sparse(&self.rho, &mut self.tau, &mut self.work)?;
        }
        self.commit(leaving, entering)
    }

    /// Picks the basic column with the largest weighted violation, or under Bland's rule
    /// the violated column of lowest index.
    pub(super) fn select_leaving(&self) -> Result<Option<LeavingRow>, Error> {
        let state = self.core.state();
        let primal_tol = self.core.policy().primal_tol().get();
        let mut best: Option<(LeavingRow, f64)> = None;
        for (position, &col) in state.partition().basic_cols().iter() {
            let x = Self::entry(state.primal(), col)?;
            if !x.is_finite() {
                return Err(Error::NumericalFailure {
                    stage: "dual_primal_value",
                });
            }
            let range = self.range(col)?;
            let violated = [range.lower, range.upper]
                .into_iter()
                .zip([-1.0, 1.0])
                .find_map(|(bound, side)| {
                    let bound = bound?;
                    let tol = primal_tol + BOUND_ROUNDOFF * bound.abs();
                    ((x - bound) * side > tol).then_some((bound, tol))
                });
            let Some((bound, tol)) = violated else {
                continue;
            };
            let row = LeavingRow {
                position,
                col,
                bound,
                excess: x - bound,
                tol,
            };
            let score = match self.progress.rule {
                RatioRule::Bland => 0.0,
                RatioRule::HarrisFlip => {
                    // Unsquared, so that a large violation cannot overflow.
                    row.excess.abs() / self.core.weights().weight(position).sqrt()
                }
            };
            let wins = best.is_none_or(|(held, held_score)| {
                score
                    .total_cmp(&held_score)
                    .then_with(|| held.col.cmp(&col))
                    .is_gt()
            });
            if wins {
                best = Some((row, score));
            }
        }
        Ok(best.map(|(row, _)| row))
    }

    /// Expands `rho` into the nonbasic entries of `rho^T [A, -I]`.
    pub(super) fn price_row(&mut self) -> Result<(), Error> {
        self.row_vals.clear();
        let partition = self.core.state().partition();
        let scaling = self.core.scaling();
        let mut scanned = self.model.row_count();
        for &row in self.rho.touched() {
            let multiplier = self.rho.get(row).ok_or(Error::DimensionMismatch)?;
            let (vars, coeffs) = self.model.row(row).ok_or(Error::DimensionMismatch)?;
            scanned = scanned.saturating_add(vars.len());
            for (&var, &coeff) in vars.iter().zip(coeffs) {
                let col = state::structural_col(var);
                if partition.is_basic(col) {
                    continue;
                }
                let entry = scaling.scale_coeff(row, var, i64_to_f64(coeff));
                self.row_vals
                    .accumulate(col, multiplier * entry, |acc, delta| acc + delta)?;
            }
            let logical = state::logical_col(self.model.var_count(), row)?;
            if !partition.is_basic(logical) {
                self.row_vals.set(logical, -multiplier)?;
            }
        }
        let _ = self
            .control
            .record(CounterFamily::Scan, Ops::new(usize_to_u64(scanned)));
        Ok(())
    }

    /// Collects the columns whose reduced costs block the dual step of `leaving`.
    pub(super) fn collect_candidates(&mut self, leaving: LeavingRow) -> Result<(), Error> {
        let pivot_tol = self.core.policy().pivot_tol().get();
        let zero_tol = self.core.policy().zero_tol().get();
        self.ratio.clear();
        for &col in self.row_vals.touched() {
            let value = self.row_vals.get(col).ok_or(Error::DimensionMismatch)?;
            if !value.is_finite() {
                return Err(Error::NumericalFailure {
                    stage: "dual_price_row",
                });
            }
            let oriented = leaving.direction() * value;
            let status = self
                .core
                .state()
                .partition()
                .status(col)
                .ok_or(Error::DimensionMismatch)?;
            let blocks = match status {
                Status::AtLower => oriented > 0.0,
                Status::AtUpper => oriented < 0.0,
                Status::SuperBasic => oriented != 0.0,
                Status::Fixed | Status::Basic { .. } => false,
            };
            if !blocks {
                continue;
            }
            let width = self.range(col)?.width();
            if oriented.abs() <= pivot_tol {
                // Too small to pivot on, yet an unbounded column can still repair the row.
                if let Some(width) = width {
                    self.ratio.absorb(oriented.abs() * width);
                } else if oriented.abs() > zero_tol {
                    self.ratio.absorb(f64::INFINITY);
                }
                continue;
            }
            // A reduced cost already past zero within tolerance blocks immediately.
            let rc_mag = (self.reduced_cost(col)? * oriented.signum()).max(0.0);
            let dual_tol = self.dual_tol(col)?;
            self.ratio
                .push(Candidate::new(col, rc_mag, oriented, dual_tol, width));
        }
        Ok(())
    }

    /// Solves for the entering tableau column, returning `false` when its pivot is unusable.
    pub(super) fn solve_entering(
        &mut self,
        leaving: LeavingRow,
        entering: Candidate,
    ) -> Result<bool, Error> {
        self.core
            .extract_col_sparse(self.model, entering.col, &mut self.spike)?;
        self.core
            .solve_ftran_sparse(&self.spike, &mut self.alpha, &mut self.work)?;
        let pivot = self
            .alpha
            .get(leaving.position)
            .ok_or(Error::DimensionMismatch)?;
        let expected = self
            .row_vals
            .get(entering.col)
            .ok_or(Error::DimensionMismatch)?;
        // An infinite entry would satisfy any relative bound.
        if !pivot.is_finite() || !expected.is_finite() {
            return Ok(false);
        }
        let largest = pivot.abs().max(expected.abs());
        let agrees =
            pivot * expected > 0.0 && (pivot - expected).abs() <= PIVOT_AGREEMENT * largest;
        Ok(agrees && pivot.abs() > self.core.policy().pivot_tol().get())
    }

    /// Solves for the basic primal change `B^-1 sum_j a_j delta_j` of all bound flips.
    fn solve_flips(&mut self) -> Result<(), Error> {
        self.flip_rhs.clear();
        self.flip_sol.clear();
        if self.ratio.flips().is_empty() {
            return Ok(());
        }
        for flip in self.ratio.flips() {
            let width = flip.width.ok_or(Error::DimensionMismatch)?;
            // Entries block upward at a lower bound and downward at an upper bound.
            let delta = width * flip.oriented.signum();
            self.core
                .extract_col_sparse(self.model, flip.col, &mut self.spike)?;
            for &row in self.spike.touched() {
                let entry = self.spike.get(row).ok_or(Error::DimensionMismatch)?;
                self.flip_rhs
                    .accumulate(row, entry * delta, |acc, term| acc + term)?;
            }
        }
        self.core
            .solve_ftran_sparse(&self.flip_rhs, &mut self.flip_sol, &mut self.work)
    }

    /// Changes the basis and applies all sparse primal, dual, and weight updates.
    fn commit(&mut self, leaving: LeavingRow, entering: Candidate) -> Result<Iteration, Error> {
        let p = leaving.position;
        let pivot = self.alpha.get(p).ok_or(Error::DimensionMismatch)?;
        let flipped = self.flip_sol.get(p).ok_or(Error::DimensionMismatch)?;
        let primal_step = (leaving.excess - flipped) / pivot;
        let entering_x = Self::entry(self.core.state().primal(), entering.col)? + primal_step;
        if !primal_step.is_finite() || !entering_x.is_finite() {
            return Ok(Iteration::Breakdown);
        }
        let leaving_status = if self.range(leaving.col)?.fixed {
            Status::Fixed
        } else if leaving.excess > 0.0 {
            Status::AtUpper
        } else {
            Status::AtLower
        };
        let reason = self
            .core
            .pivot(self.model, p, entering.col, leaving_status, self.control)?;
        if matches!(reason, Some(RefactorReason::SingularUpdate)) {
            return Ok(Iteration::Breakdown);
        }
        let _ = self.control.record_dual_pivot();

        for idx in 0..self.ratio.flips().len() {
            let flip = *self
                .ratio
                .flips()
                .get(idx)
                .ok_or(Error::DimensionMismatch)?;
            let next = if flip.oriented > 0.0 {
                Status::AtUpper
            } else {
                Status::AtLower
            };
            self.rest_at(flip.col, next)?;
        }
        self.update_primals(leaving, primal_step)?;
        *Self::entry_mut(self.core.state_mut().primal_mut(), entering.col)? = entering_x;
        *Self::entry_mut(self.core.state_mut().primal_mut(), leaving.col)? = leaving.bound;

        let dual_step = self.update_duals(leaving, entering)?;
        self.update_weights(p, leaving.col)?;
        self.progress
            .record_pivot(dual_step.abs() * leaving.excess.abs());
        Ok(if reason.is_some() {
            Iteration::NeedsRefactor
        } else {
            Iteration::Pivoted
        })
    }

    /// Applies `x_B -= flips + primal_step * alpha` outside the pivot position.
    fn update_primals(&mut self, leaving: LeavingRow, primal_step: f64) -> Result<(), Error> {
        for (source, factor) in [(&self.flip_sol, 1.0), (&self.alpha, primal_step)] {
            if factor == 0.0 {
                continue;
            }
            for &position in source.touched() {
                if position == leaving.position {
                    continue;
                }
                let delta = source.get(position).ok_or(Error::DimensionMismatch)?;
                let state = self.core.state_mut();
                let col = state
                    .partition()
                    .basic_col(position)
                    .ok_or(Error::DimensionMismatch)?;
                *Self::entry_mut(state.primal_mut(), col)? -= factor * delta;
            }
        }
        Ok(())
    }

    /// Applies `y += step * rho` and `rc -= step * row`, returning the signed step.
    fn update_duals(&mut self, leaving: LeavingRow, entering: Candidate) -> Result<f64, Error> {
        // When the entering reduced cost has already crossed zero, shifting its cost keeps
        // the step at zero instead of moving the dual objective backwards.
        if entering.rc_mag == 0.0 {
            let rc = self.reduced_cost(entering.col)?;
            if rc != 0.0 {
                *Self::entry_mut(&mut self.shifts, entering.col)? -= rc;
                self.progress.shifted = true;
            }
        }
        let step = leaving.direction() * entering.rc_mag / entering.oriented.abs();
        let state = self.core.state_mut();
        if step != 0.0 {
            for &row in self.rho.touched() {
                let delta = self.rho.get(row).ok_or(Error::DimensionMismatch)?;
                *Self::entry_mut(state.dual_mut(), row)? += step * delta;
            }
            for &col in self.row_vals.touched() {
                let delta = self.row_vals.get(col).ok_or(Error::DimensionMismatch)?;
                *Self::entry_mut(state.reduced_costs_mut(), col)? -= step * delta;
            }
        }
        *Self::entry_mut(state.reduced_costs_mut(), entering.col)? = 0.0;
        *Self::entry_mut(state.reduced_costs_mut(), leaving.col)? = -step;
        Ok(step)
    }

    /// Updates the active pricing weights, restarting them after a numerical failure.
    fn update_weights(&mut self, leaving: Position, leaving_col: Col) -> Result<(), Error> {
        let result = match self.core.weights() {
            PricingWeights::Dantzig => return Ok(()),
            PricingWeights::SteepestEdge { .. } => {
                let mut norm_sq = 0.0;
                for &row in self.rho.touched() {
                    let entry = self.rho.get(row).ok_or(Error::DimensionMismatch)?;
                    norm_sq += entry * entry;
                }
                for &position in self.tau.touched() {
                    *Self::entry_mut(&mut self.tau_dense, position)? =
                        self.tau.get(position).ok_or(Error::DimensionMismatch)?;
                }
                self.scatter_alpha()?;
                self.core
                    .weights_mut()
                    .update_steepest_edge(leaving, &self.alpha_dense, &self.tau_dense, norm_sq)
                    .map(|()| false)
            }
            PricingWeights::Devex { .. } => {
                let norm_sq = self.reference_norm_sq(leaving_col)?;
                self.scatter_alpha()?;
                self.core.weights_mut().update_devex(
                    leaving,
                    &self.alpha_dense,
                    norm_sq,
                    DEFAULT_DEVEX_RESET_PERIOD,
                )
            }
        };
        for &position in self.alpha.touched() {
            *Self::entry_mut(&mut self.alpha_dense, position)? = 0.0;
        }
        for &position in self.tau.touched() {
            *Self::entry_mut(&mut self.tau_dense, position)? = 0.0;
        }
        let restart = match result {
            Ok(due) => due,
            Err(err) if Self::is_recoverable(err) => true,
            Err(err) => return Err(err),
        };
        if restart {
            self.restart_weights()?;
        }
        Ok(())
    }

    /// Returns the squared pivot row norm over the Devex reference framework.
    fn reference_norm_sq(&self, leaving: Col) -> Result<f64, Error> {
        // The leaving column was basic in the pivot row, with entry one.
        let mut norm_sq = if self.reference.contains(leaving) {
            1.0
        } else {
            0.0
        };
        for &col in self.row_vals.touched() {
            if self.reference.contains(col) {
                let entry = self.row_vals.get(col).ok_or(Error::DimensionMismatch)?;
                norm_sq += entry * entry;
            }
        }
        Ok(norm_sq)
    }

    /// Resets all pricing weights and takes the active basis as the Devex framework.
    pub(super) fn restart_weights(&mut self) -> Result<(), Error> {
        let rows = slot::checked_len("dual.rows", self.model.row_count())?;
        self.core.weights_mut().reset(rows);
        self.reference.clear();
        for (_, &col) in self.core.state().partition().basic_cols().iter() {
            let _ = self.reference.insert(col);
        }
        Ok(())
    }

    fn scatter_alpha(&mut self) -> Result<(), Error> {
        for &position in self.alpha.touched() {
            *Self::entry_mut(&mut self.alpha_dense, position)? =
                self.alpha.get(position).ok_or(Error::DimensionMismatch)?;
        }
        Ok(())
    }
}
