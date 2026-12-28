//! One dual simplex iteration: pricing, ratio test, solves, and incremental updates.

use milp_core::index::Worklist;
use milp_core::units::Peak;
use milp_core::util::f64_max;

use super::ratio::Candidate;
use super::weights::DualWeights;
use super::{DualWork, Engine};
use crate::engine::kernel::{
    WeightUpdate, apply_dual_step, extract_col_scaled, price_row_transpose,
};
use crate::engine::state::{PivotOutcome, PivotSpec, Status};
use crate::error::{Error, Stage};
use crate::policy::Numerics;
use crate::slot::{Col, LpCol, Position};

/// Minimum dual objective gain before a pivot counts as degenerate.
const STALL_GAIN: f64 = 1e-12;

pub(super) enum Iteration {
    Pivoted,
    NeedsRefactor,
    Breakdown,
    PrimalFeasible,
    Blocked { leaving: LeavingRow, margin: f64 },
}

#[derive(Clone, Copy, Debug)]
pub(super) struct LeavingRow {
    pub(super) position: Position,
    pub(super) col: Col,
    pub(super) bound: f64,
    pub(super) excess: f64,
    pub(super) tol: f64,
}

impl LeavingRow {
    pub(super) fn direction(&self) -> f64 {
        if self.excess.total_cmp(&0.0).is_gt() {
            1.0
        } else {
            -1.0
        }
    }
}

impl Engine<'_, '_> {
    pub(super) fn iterate_once(&mut self, work: &mut DualWork<'_>) -> Result<Iteration, Error> {
        let Some(leaving) = self.select_leaving(work)? else {
            return Ok(Iteration::PrimalFeasible);
        };
        self.control.record_iteration();
        work.ws.tableau.unit.clear();
        work.ws.tableau.unit.set(leaving.position, 1.0)?;
        self.state.basis.btran_sparse_with(
            &work.ws.tableau.unit,
            &mut work.ws.tableau.rho,
            &mut work.ws.tableau.work,
            self.env.numerics.zero_tol().get(),
            &mut work.ws.factor.dfs,
        )?;
        self.price_row(work)?;

        self.collect_candidates(leaving, work)?;
        let excess = leaving.excess.abs();
        let Some(entering) =
            self.flip
                .ratio
                .select(self.progress.is_bland(), excess, leaving.tol)?
        else {
            let margin = self.flip.ratio.margin(excess);
            return Ok(Iteration::Blocked { leaving, margin });
        };
        let Some(drift) = self.solve_entering(leaving, entering, work)? else {
            return Ok(Iteration::Breakdown);
        };
        self.solve_flips(work)?;
        if let DualWeights::SteepestEdge { tau, .. } = &mut self.weights {
            self.state.basis.ftran_sparse_with(
                &work.ws.tableau.rho,
                tau,
                &mut work.ws.tableau.work,
                self.env.numerics.zero_tol().get(),
                &mut work.ws.factor.dfs,
            )?;
        }
        self.commit(leaving, entering, drift, work)
    }

    pub(super) fn rebuild_infeasible_rows(&mut self, work: &mut DualWork<'_>) -> Result<(), Error> {
        work.flip.infeasible_rows.clear();
        let row_count = self.state.basis.partition().row_count();
        for pos_idx in 0..row_count {
            let pos = crate::error::TableKind::DualRows.key_from_usize::<Position>(pos_idx)?;
            if self.inspect_leaving_row(pos)?.is_some() {
                let _ = work.flip.infeasible_rows.push(pos);
            }
        }
        Ok(())
    }

    fn inspect_leaving_row(&self, position: Position) -> Result<Option<LeavingRow>, Error> {
        let col = self
            .state
            .basis
            .partition()
            .basic_col(position)
            .ok_or(Error::DimensionMismatch)?;
        let x = self
            .state
            .iterate
            .primal
            .get(col)
            .copied()
            .ok_or(Error::DimensionMismatch)?;
        if !x.is_finite() {
            return Err(Error::NumericalFailure {
                stage: Stage::DualPrimalValue,
            });
        }
        let range = self.range(col)?;
        let violated = [range.lower, range.upper]
            .into_iter()
            .zip([-1.0, 1.0])
            .find_map(|(bound, side)| {
                let bound = bound?;
                let tol = self.env.numerics.primal_tol_for(bound);
                (((x - bound) * side).total_cmp(&tol).is_gt()).then_some((bound, tol))
            });
        Ok(violated.map(|(bound, tol)| LeavingRow {
            position,
            col,
            bound,
            excess: x - bound,
            tol,
        }))
    }

    pub(super) fn select_leaving(
        &mut self,
        work: &mut DualWork<'_>,
    ) -> Result<Option<LeavingRow>, Error> {
        let pending = work.flip.infeasible_rows.len();
        let mut best: Option<(LeavingRow, f64)> = None;
        for _ in 0..pending {
            let Some(position) = work.flip.infeasible_rows.pop() else {
                break;
            };
            let Some(row) = self.inspect_leaving_row(position)? else {
                continue;
            };
            let _ = work.flip.infeasible_rows.push(position);
            let score = if self.progress.is_bland() {
                0.0
            } else {
                let raw = (row.excess * row.excess) / self.weights.weight(position);
                if raw.is_finite() { raw } else { f64::MAX }
            };
            let wins = best.is_none_or(|(held, held_score)| {
                score
                    .total_cmp(&held_score)
                    .then_with(|| held.col.cmp(&row.col))
                    .is_gt()
            });
            if wins {
                best = Some((row, score));
            }
        }
        Ok(best.map(|(row, _)| row))
    }

    pub(super) fn price_row(&mut self, work: &mut DualWork<'_>) -> Result<(), Error> {
        let partition = self.state.basis.partition();
        let mask = self.scope.allowed_cols;
        let var_count = self.env.lp.var_count();
        price_row_transpose(
            self.env.lp,
            &work.ws.tableau.rho,
            &mut work.ws.tableau.row_vals,
            |col| {
                !partition.is_basic(col)
                    && mask.is_none_or(|m| {
                        col.index() >= var_count || m.contains(LpCol::new(col.get()))
                    })
            },
            self.control,
        )
    }

    pub(super) fn collect_candidates(
        &mut self,
        leaving: LeavingRow,
        work: &DualWork<'_>,
    ) -> Result<(), Error> {
        let pivot_tol = self.env.numerics.pivot_tol().get();
        let zero_tol = self.env.numerics.zero_tol().get();
        let mut rho_peak = Peak::ZERO;
        for &row in work.ws.tableau.rho.touched() {
            if let Some(entry) = work.ws.tableau.rho.get(row) {
                rho_peak.raise_abs(entry);
            }
        }
        let rho_norm = rho_peak.get();
        let speck_zero = zero_tol * rho_norm;
        self.flip.ratio.clear();
        for &col in work.ws.tableau.row_vals.touched() {
            let value = work
                .ws
                .tableau
                .row_vals
                .get(col)
                .ok_or(Error::DimensionMismatch)?;
            if !value.is_finite() {
                return Err(Error::NumericalFailure {
                    stage: Stage::DualPriceRow,
                });
            }
            let oriented = leaving.direction() * value;
            let status = self
                .state
                .basis
                .partition()
                .status(col)
                .ok_or(Error::DimensionMismatch)?;
            let blocks = match status {
                Status::AtLower => oriented.total_cmp(&0.0).is_gt(),
                Status::AtUpper => oriented.total_cmp(&0.0).is_lt(),
                Status::SuperBasic => oriented != 0.0,
                Status::Fixed | Status::Basic { .. } => false,
            };
            if !blocks {
                continue;
            }
            let abs_oriented = oriented.abs();
            let width = self.range(col)?.width();
            if abs_oriented.total_cmp(&pivot_tol).is_le() {
                if let Some(width) = width {
                    if abs_oriented.total_cmp(&speck_zero).is_gt()
                        || self.is_genuine_entry(work, col, abs_oriented, zero_tol)
                    {
                        let absorbed = abs_oriented * width;
                        if absorbed.is_finite() {
                            self.flip.ratio.absorb(absorbed);
                        }
                    }
                } else if self.is_genuine_entry(work, col, abs_oriented, zero_tol) {
                    self.flip.ratio.absorb(f64::INFINITY);
                }
                continue;
            }
            if abs_oriented.total_cmp(&speck_zero).is_le()
                && !self.is_genuine_entry(work, col, abs_oriented, zero_tol)
            {
                continue;
            }
            let rc_mag = f64_max(self.reduced_cost(col)? * oriented.signum(), 0.0);
            let dual_tol = self.dual_tol(col)?;
            self.flip
                .ratio
                .push(Candidate::new(col, rc_mag, oriented, dual_tol, width));
        }
        Ok(())
    }

    /// Distinguishes genuine pivot-row entries from cancellation roundoff specks
    /// (`|rho^T A_j| <= zero_tol * sum(|rho_r * A_{r,j}|)`).
    fn is_genuine_entry(
        &self,
        work: &DualWork<'_>,
        col: Col,
        abs_oriented: f64,
        zero_tol: f64,
    ) -> bool {
        let rho = &work.ws.tableau.rho;
        let var_count = self.env.lp.var_count();
        if col.index() >= var_count {
            return true;
        }
        let Some((rows, vals)) = self.env.lp.col_entries(LpCol::new(col.get())) else {
            return false;
        };
        let mut sum_abs = 0.0;
        for (&row, &val) in rows.iter().zip(vals) {
            if let Some(mult) = rho.get(row) {
                sum_abs += (mult * val).abs();
            }
        }
        sum_abs.is_finite()
            && sum_abs.total_cmp(&0.0).is_gt()
            && abs_oriented.total_cmp(&(zero_tol * sum_abs)).is_gt()
    }

    /// Solves for the entering column and returns its relative pivot agreement drift, or
    /// `None` if the pivot is unreliable.
    pub(super) fn solve_entering(
        &mut self,
        leaving: LeavingRow,
        entering: Candidate,
        work: &mut DualWork<'_>,
    ) -> Result<Option<f64>, Error> {
        extract_col_scaled(self.env.lp, entering.col, &mut work.ws.tableau.spike)?;
        self.state.basis.ftran_sparse_with(
            &work.ws.tableau.spike,
            &mut work.ws.tableau.alpha,
            &mut work.ws.tableau.work,
            self.env.numerics.zero_tol().get(),
            &mut work.ws.factor.dfs,
        )?;
        let pivot = work
            .ws
            .tableau
            .alpha
            .get(leaving.position)
            .ok_or(Error::DimensionMismatch)?;
        let expected = work
            .ws
            .tableau
            .row_vals
            .get(entering.col)
            .ok_or(Error::DimensionMismatch)?;
        if !Numerics::pivots_agree(pivot, expected)
            || pivot
                .abs()
                .total_cmp(&self.env.numerics.pivot_tol().get())
                .is_le()
        {
            return Ok(None);
        }
        let scale = f64_max(pivot.abs(), expected.abs());
        Ok(Some((pivot - expected).abs() / scale))
    }

    fn solve_flips(&mut self, work: &mut DualWork<'_>) -> Result<(), Error> {
        work.flip.rhs.clear();
        work.flip.sol.clear();
        if self.flip.ratio.flips().is_empty() {
            return Ok(());
        }
        for flip in self.flip.ratio.flips() {
            let width = flip.width.ok_or(Error::DimensionMismatch)?;
            let delta = width * flip.oriented.signum();
            extract_col_scaled(self.env.lp, flip.col, &mut work.ws.tableau.spike)?;
            for &row in work.ws.tableau.spike.touched() {
                let entry = work
                    .ws
                    .tableau
                    .spike
                    .get(row)
                    .ok_or(Error::DimensionMismatch)?;
                work.flip
                    .rhs
                    .accumulate(row, entry * delta, |acc, term| acc + term)?;
            }
        }
        self.state.basis.ftran_sparse_with(
            &work.flip.rhs,
            &mut work.flip.sol,
            &mut work.ws.tableau.work,
            self.env.numerics.zero_tol().get(),
            &mut work.ws.factor.dfs,
        )
    }

    fn commit(
        &mut self,
        leaving: LeavingRow,
        entering: Candidate,
        drift: f64,
        work: &mut DualWork<'_>,
    ) -> Result<Iteration, Error> {
        let p = leaving.position;
        let pivot = work
            .ws
            .tableau
            .alpha
            .get(p)
            .ok_or(Error::DimensionMismatch)?;
        let flipped = work.flip.sol.get(p).ok_or(Error::DimensionMismatch)?;
        let primal_step = (leaving.excess - flipped) / pivot;
        let entering_x = self
            .state
            .iterate
            .primal
            .get(entering.col)
            .copied()
            .ok_or(Error::DimensionMismatch)?
            + primal_step;
        if !primal_step.is_finite() || !entering_x.is_finite() {
            return Ok(Iteration::Breakdown);
        }
        let leaving_status = if self.range(leaving.col)?.is_fixed {
            Status::Fixed
        } else if leaving.excess.total_cmp(&0.0).is_gt() {
            Status::AtUpper
        } else {
            Status::AtLower
        };
        let outcome = self.state.basis.pivot(
            self.env.eval(),
            PivotSpec {
                leaving: p,
                entering: entering.col,
                leaving_status,
                residual: drift,
            },
            work.ws,
            self.control,
        )?;
        if matches!(outcome, PivotOutcome::SingularUpdate) {
            return Ok(Iteration::Breakdown);
        }
        let _ = self.control.record_dual_pivot();

        for idx in 0..self.flip.ratio.flips().len() {
            let flip = *self
                .flip
                .ratio
                .flips()
                .get(idx)
                .ok_or(Error::DimensionMismatch)?;
            let next = if flip.oriented.total_cmp(&0.0).is_gt() {
                Status::AtUpper
            } else {
                Status::AtLower
            };
            self.rest_at(flip.col, next)?;
        }
        self.update_primals(leaving, primal_step, work)?;
        *self
            .state
            .iterate
            .primal
            .get_mut(entering.col)
            .ok_or(Error::DimensionMismatch)? = entering_x;
        *self
            .state
            .iterate
            .primal
            .get_mut(leaving.col)
            .ok_or(Error::DimensionMismatch)? = leaving.bound;
        self.enqueue_if_infeasible(leaving.position, work)?;

        let dual_step = self.update_duals(leaving, entering, work)?;
        self.update_weights(p, leaving.col, entering.col, work)?;
        self.progress.record_pivot(dual_step.abs(), STALL_GAIN);
        Ok(match outcome {
            PivotOutcome::Accepted => Iteration::Pivoted,
            PivotOutcome::NeedsRefactor(_) => Iteration::NeedsRefactor,
            PivotOutcome::SingularUpdate => Iteration::Breakdown,
        })
    }

    fn update_primals(
        &mut self,
        leaving: LeavingRow,
        primal_step: f64,
        work: &mut DualWork<'_>,
    ) -> Result<(), Error> {
        let mut queue = std::mem::replace(&mut work.flip.infeasible_rows, Worklist::new(0));
        let res = (|| -> Result<(), Error> {
            for (source, factor) in [(&work.flip.sol, 1.0), (&work.ws.tableau.alpha, primal_step)] {
                if factor == 0.0 {
                    continue;
                }
                for &position in source.touched() {
                    if position == leaving.position {
                        continue;
                    }
                    let delta = source.get(position).ok_or(Error::DimensionMismatch)?;
                    let col = self
                        .state
                        .basis
                        .partition()
                        .basic_col(position)
                        .ok_or(Error::DimensionMismatch)?;
                    *self
                        .state
                        .iterate
                        .primal
                        .get_mut(col)
                        .ok_or(Error::DimensionMismatch)? -= factor * delta;
                    if self.inspect_leaving_row(position)?.is_some() {
                        let _ = queue.push(position);
                    }
                }
            }
            Ok(())
        })();
        work.flip.infeasible_rows = queue;
        res
    }

    fn enqueue_if_infeasible(
        &mut self,
        position: Position,
        work: &mut DualWork<'_>,
    ) -> Result<(), Error> {
        if self.inspect_leaving_row(position)?.is_some() {
            let _ = work.flip.infeasible_rows.push(position);
        }
        Ok(())
    }

    fn update_duals(
        &mut self,
        leaving: LeavingRow,
        entering: Candidate,
        work: &DualWork<'_>,
    ) -> Result<f64, Error> {
        if entering.rc_mag == 0.0 {
            let rc = self.reduced_cost(entering.col)?;
            let dual_tol = self.dual_tol(entering.col)?;
            let must_record =
                self.progress.is_shifted() && rc != 0.0 || rc.abs().total_cmp(&dual_tol).is_gt();
            if must_record {
                *self
                    .flip
                    .shifts
                    .get_mut(entering.col)
                    .ok_or(Error::DimensionMismatch)? -= rc;
                self.progress.set_shifted(true);
            }
        }
        let step = leaving.direction() * entering.rc_mag / entering.oriented.abs();
        apply_dual_step(
            &mut self.state.iterate,
            &work.ws.tableau.rho,
            &work.ws.tableau.row_vals,
            step,
        )?;
        *self
            .state
            .iterate
            .reduced_costs
            .get_mut(entering.col)
            .ok_or(Error::DimensionMismatch)? = 0.0;
        *self
            .state
            .iterate
            .reduced_costs
            .get_mut(leaving.col)
            .ok_or(Error::DimensionMismatch)? = -step;
        Ok(step)
    }

    fn update_weights(
        &mut self,
        leaving: Position,
        leaving_col: Col,
        entering_col: Col,
        work: &mut DualWork<'_>,
    ) -> Result<(), Error> {
        let res = self.weights.update(
            self.env.lp,
            self.state.basis.partition(),
            super::weights::DualPivot {
                leaving,
                leaving_col,
                alpha: &work.ws.tableau.alpha,
                rho: &work.ws.tableau.rho,
                row_vals: &work.ws.tableau.row_vals,
            },
        );
        self.weights.note_devex_entering(entering_col);
        let restart = match res {
            Ok(WeightUpdate::Ok) => false,
            Ok(WeightUpdate::ResetRequired) => true,
            Err(err) if Self::is_recoverable(err) => true,
            Err(err) => return Err(err),
        };
        if restart {
            self.weights
                .reset(self.env.lp, self.state.basis.partition())?;
        }
        Ok(())
    }
}
