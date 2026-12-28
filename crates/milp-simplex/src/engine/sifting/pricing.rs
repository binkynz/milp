//! Pricing of inactive columns directly from `iterate.reduced_costs` or Farkas rays.

use milp_core::index::{BitSet, IndexVec};
use milp_core::util::{f64_max, i64_to_f64, sort_by_score_desc};

use super::ScanMeter;
use crate::counter::{RunControl, StopKind};
use crate::engine::kernel::SolveEnv;
use crate::engine::state::EngineState;
use crate::error::{Error, Stage};
use crate::slot::{LpCol, LpRow, structural_col};

#[derive(Clone, Copy, Debug)]
pub(super) struct Candidate {
    pub(super) col: LpCol,
    pub(super) score: f64,
}

pub(super) struct PriceBatch<'a> {
    pub(super) limit: usize,
    pub(super) out: &'a mut Vec<Candidate>,
    pub(super) pending_ops: &'a mut ScanMeter,
}

/// Prices inactive columns directly against `iterate.reduced_costs`, propagating stops.
pub(super) fn price_inactive(
    env: SolveEnv<'_>,
    state: &EngineState,
    active: &BitSet<LpCol>,
    batch: &mut PriceBatch<'_>,
    control: &mut RunControl<'_>,
) -> Result<Option<StopKind>, Error> {
    let model = env.view.model();
    batch.out.clear();
    for lp_col in model.bounds().keys() {
        if active.contains(lp_col) {
            continue;
        }
        let ext = structural_col(lp_col);
        let status = state
            .basis
            .partition()
            .status(ext)
            .ok_or(Error::DimensionMismatch)?;
        let rc = state
            .iterate
            .reduced_costs
            .get(ext)
            .copied()
            .ok_or(Error::DimensionMismatch)?;
        if !rc.is_finite() {
            return Err(Error::NumericalFailure {
                stage: Stage::SiftingReducedCost,
            });
        }
        let tol = env.numerics.dual_tol_for(env.costs.var_cost(lp_col)?);
        let score = status.dual_violation(rc, tol);
        if score.total_cmp(&0.0).is_gt() {
            batch.out.push(Candidate { col: lp_col, score });
        }
        if let Some(stop) = batch.pending_ops.tick(1, control) {
            return Ok(Some(stop));
        }
    }
    sort_by_score_desc(batch.out, |c| c.score, |c| c.col);
    batch.out.truncate(batch.limit);
    Ok(batch.pending_ops.flush(control))
}

/// Prices inactive columns against an unscaled Farkas multiplier ray, propagating stops.
pub(super) fn price_farkas_inactive(
    env: SolveEnv<'_>,
    state: &EngineState,
    farkas: &IndexVec<LpRow, f64>,
    active: &BitSet<LpCol>,
    batch: &mut PriceBatch<'_>,
    control: &mut RunControl<'_>,
) -> Result<Option<StopKind>, Error> {
    let model = env.view.model();
    batch.out.clear();
    let mut largest = 0.0_f64;
    let mut scaled_y: IndexVec<LpRow, f64> = IndexVec::with_capacity(farkas.len());
    for (row, &y) in farkas.iter() {
        let s = env.scaling.scale_dual(row, y)?;
        if !s.is_finite() {
            return Err(Error::NumericalFailure {
                stage: Stage::SiftingFarkas,
            });
        }
        largest = f64_max(largest, s.abs());
        let _ = scaled_y.push(s)?;
    }
    if largest.total_cmp(&0.0).is_le() {
        return Ok(batch.pending_ops.flush(control));
    }
    for slot in scaled_y.as_mut_slice() {
        *slot /= largest;
    }

    let tol = env.numerics.dual_tol().get();
    for lp_col in model.bounds().keys() {
        if active.contains(lp_col) {
            continue;
        }
        let ext = structural_col(lp_col);
        let status = state
            .basis
            .partition()
            .status(ext)
            .ok_or(Error::DimensionMismatch)?;
        let (rows, coeffs) = model.col(lp_col).ok_or(Error::DimensionMismatch)?;
        let mut rc = 0.0_f64;
        for (&row, &coeff) in rows.iter().zip(coeffs) {
            let entry = env.scaling.scale_coeff(row, lp_col, i64_to_f64(coeff))?;
            let y = scaled_y.get(row).copied().ok_or(Error::DimensionMismatch)?;
            rc -= entry * y;
        }
        if !rc.is_finite() {
            return Err(Error::NumericalFailure {
                stage: Stage::SiftingReducedCost,
            });
        }
        let score = status.dual_violation(rc, tol);
        if score.total_cmp(&0.0).is_gt() {
            batch.out.push(Candidate { col: lp_col, score });
        }
        if let Some(stop) = batch
            .pending_ops
            .tick(rows.len().saturating_add(1), control)
        {
            return Ok(Some(stop));
        }
    }
    sort_by_score_desc(batch.out, |c| c.score, |c| c.col);
    batch.out.truncate(batch.limit);
    Ok(batch.pending_ops.flush(control))
}
