//! Floating-point to exact [`Value`] reconstruction helpers for certificate candidates.

use std::num::{NonZeroU32, NonZeroU64};

use milp_core::index::IndexVec;
use milp_exact::value::Value;

use crate::engine::bound::WorkingView;
use crate::engine::scale::Scaling;
use crate::engine::state::{Iterate, Partition, Status};
use crate::error::Error;
use crate::slot::{self, LpCol, LpRow};

/// Default denominator cap for fast continued-fraction reconstruction.
const DEFAULT_MAX_DENOM: i64 = 100_000_000;
/// Default relative tolerance for continued-fraction reconstruction.
const DEFAULT_CF_TOL: f64 = 1e-9;
/// Magnitude below which floating-point values snap directly to exact zero.
pub(super) const ZERO_SNAP_TOL: f64 = 1e-13;
/// Largest magnitude attempted during continued-fraction reconstruction.
const MAX_CF_MAG: f64 = 1e18;
/// Maximum Euclidean continued-fraction steps per reconstruction.
const MAX_CF_STEPS: u32 = 64;

/// Reconstruction mode converting unscaled `f64` values to exact [`Value`].
#[derive(Clone, Copy, Debug)]
pub(super) enum ReconMode {
    Rational,
    Dyadic,
}

impl ReconMode {
    pub(super) fn convert(self, value: f64) -> Option<Value> {
        match self {
            ReconMode::Rational => Self::reconstruct_f64(value, DEFAULT_MAX_DENOM, DEFAULT_CF_TOL),
            ReconMode::Dyadic => {
                if !value.is_finite() {
                    return None;
                }
                if value.abs() <= ZERO_SNAP_TOL {
                    Some(Value::ZERO)
                } else {
                    Value::from_f64(value)
                }
            }
        }
    }

    /// Reconstructs a small-denominator [`Value`] approximating finite `value` via exact
    /// continued-fraction convergents within relative tolerance `tol * (1 + |value|)`.
    pub(super) fn reconstruct_f64(value: f64, max_denom: i64, tol: f64) -> Option<Value> {
        if !value.is_finite() || max_denom <= 0 || !tol.is_finite() || tol < 0.0 {
            return None;
        }
        let abs_val = value.abs();
        if abs_val <= ZERO_SNAP_TOL {
            return Some(Value::ZERO);
        }
        if abs_val > MAX_CF_MAG {
            return None;
        }
        let max_d = NonZeroU64::new(u64::try_from(max_denom).ok()?)?;
        let max_steps = NonZeroU32::new(MAX_CF_STEPS)?;
        let target = Value::from_f64(value)?;
        let abs_tol = Value::from_f64(tol * (1.0 + abs_val))?;
        Value::from_convergent_exact(&target, max_d, &abs_tol, max_steps)
    }
}

pub(super) fn reconstruct_primal(
    view: WorkingView<'_>,
    partition: &Partition,
    iterate: &Iterate,
    scaling: &Scaling,
    mode: ReconMode,
) -> Result<Option<IndexVec<LpCol, Value>>, Error> {
    let model = view.model();
    let mut out: IndexVec<LpCol, Value> = IndexVec::with_capacity(model.var_count());
    for lp_col in model.bounds().keys() {
        let ext = slot::structural_col(lp_col);
        let status = partition.status(ext).ok_or(Error::DimensionMismatch)?;
        let interval = view.col_bounds(lp_col).ok_or(Error::DimensionMismatch)?;
        let val = match status {
            Status::AtLower | Status::Fixed => interval.lower().finite().map(Value::from_i64),
            Status::AtUpper => interval.upper().finite().map(Value::from_i64),
            Status::Basic { .. } | Status::SuperBasic => {
                let raw = iterate
                    .primal
                    .get(ext)
                    .copied()
                    .ok_or(Error::DimensionMismatch)?;
                mode.convert(scaling.unscale_primal(lp_col, raw)?)
            }
        };
        let Some(exact) = val else {
            return Ok(None);
        };
        let _ = out.push(exact)?;
    }
    Ok(Some(out))
}

pub(super) fn reconstruct_dual(
    view: WorkingView<'_>,
    partition: &Partition,
    iterate: &Iterate,
    scaling: &Scaling,
    mode: ReconMode,
) -> Result<Option<IndexVec<LpRow, Value>>, Error> {
    let model = view.model();
    let var_count = model.var_count();
    let mut out: IndexVec<LpRow, Value> = IndexVec::with_capacity(model.row_count());
    for row in model.row_bounds().keys() {
        let ext = slot::logical_col(var_count, row)?;
        let status = partition.status(ext).ok_or(Error::DimensionMismatch)?;
        let interval = view.row_bounds(row).ok_or(Error::DimensionMismatch)?;
        let val = if status.is_basic()
            || (interval.lower().is_unbounded() && interval.upper().is_unbounded())
        {
            Some(Value::ZERO)
        } else {
            let raw = iterate
                .dual
                .get(row)
                .copied()
                .ok_or(Error::DimensionMismatch)?;
            mode.convert(scaling.unscale_dual(row, raw)?)
        };
        let Some(exact) = val else {
            return Ok(None);
        };
        let _ = out.push(exact)?;
    }
    Ok(Some(out))
}

pub(super) fn build_masked_farkas(
    view: WorkingView<'_>,
    farkas: &IndexVec<LpRow, f64>,
    max_abs: f64,
    mode: ReconMode,
) -> Result<Vec<(LpRow, Value)>, Error> {
    let cutoff = ZERO_SNAP_TOL * max_abs;
    let mut out: Vec<(LpRow, Value)> = Vec::new();
    for (row, &raw) in farkas.iter() {
        if !raw.is_finite() || raw.abs() <= cutoff {
            continue;
        }
        let interval = view.row_bounds(row).ok_or(Error::DimensionMismatch)?;
        let wrong_side = (raw > 0.0 && !interval.lower().is_finite())
            || (raw < 0.0 && !interval.upper().is_finite());
        if wrong_side {
            continue;
        }
        if let Some(exact) = mode.convert(raw / max_abs)
            && !exact.is_zero()
        {
            out.push((row, exact));
        }
    }
    Ok(out)
}

pub(super) fn build_ray(
    ray: &IndexVec<LpCol, f64>,
    max_abs: f64,
    mode: ReconMode,
) -> Vec<(LpCol, Value)> {
    let cutoff = ZERO_SNAP_TOL * max_abs;
    let mut out: Vec<(LpCol, Value)> = Vec::new();
    for (col, &raw) in ray.iter() {
        if !raw.is_finite() || raw.abs() <= cutoff {
            continue;
        }
        if let Some(exact) = mode.convert(raw / max_abs)
            && !exact.is_zero()
        {
            out.push((col, exact));
        }
    }
    out
}
