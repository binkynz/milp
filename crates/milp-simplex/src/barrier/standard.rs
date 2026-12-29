//! Standard-form transformation from [`ScaledLp`] to equality-constrained bounded form
//! `A x = b` (`Lower`, `Boxed`, `Free`) with fixed-variable elimination and exact back-mapping
//! to [`BarrierPoint`] in `ScaledLp` extended `(Col, LpRow)` space.

use milp_core::clock::{CounterFamily, Ops};
use milp_core::index::{IndexVec, define_index_id};
use milp_core::sparse::Lines;
use milp_core::units::Peak;
use milp_core::util::{f64_max, usize_to_u64};

use super::point::BarrierPoint;
use crate::lp::ScaledLp;
use crate::types::{Col, Error, LpCol, LpRow, RunControl, Stage, logical_col};

define_index_id! {
    /// Column index inside the internal barrier [`StandardForm`].
    pub(super) struct StdCol;
}

/// Bound structure of one column in [`StandardForm`].
#[derive(Clone, Copy, Debug)]
pub(super) enum VarKind {
    /// Non-negative variable `x >= 0` with lower dual slack `z >= 0`.
    Lower,
    /// Bounded variable `0 <= x <= upper` with upper slack `w = upper - x >= 0` and duals `z, v >= 0`.
    Boxed {
        /// Strictly positive finite upper bound `u = hi - lo`.
        upper: f64,
        /// Dense index into [`StandardForm::boxed_cols`] and [`StandardForm::boxed_upper`].
        box_idx: usize,
    },
    /// Unrestricted variable `x in (-inf, +inf)` with `z == 0`.
    Free,
}

/// Mapping from an original [`ScaledLp`] extended column back to [`StandardForm`].
#[derive(Clone, Copy, Debug)]
pub(super) enum OrigColMap {
    /// Eliminated variable pinned to a finite constant.
    Fixed(f64),
    /// Transformed variable with `x_orig = shift + sign * x_std` (`sign` is `+1.0` or `-1.0`).
    Std { idx: usize, shift: f64, sign: f64 },
}

/// Outcome of transforming [`ScaledLp`] into [`StandardForm`].
#[derive(Debug)]
pub(super) enum StandardResult {
    /// Ready for interior-point solving.
    Ready(Box<StandardForm>),
    /// An empty constraint row had a nonzero RHS and is immediately primal-infeasible.
    PrimalInfeasible { ray_hint: Vec<(LpRow, f64)> },
}

/// Internal equality-constrained bounded LP derived from [`ScaledLp`] while preserving exact
/// row indices (`0..row_count`) and zero extra rows for upper bounds.
#[derive(Debug)]
pub(super) struct StandardForm {
    pub(super) row_count: usize,
    pub(super) by_col: Lines<LpRow, f64>,
    pub(super) by_row: Lines<StdCol, f64>,
    pub(super) rhs: Vec<f64>,
    pub(super) costs: Vec<f64>,
    pub(super) kinds: Vec<VarKind>,
    pub(super) boxed_cols: Vec<usize>,
    pub(super) boxed_upper: Vec<f64>,
    pub(super) obj_offset: f64,
    pub(super) orig_map: Vec<OrigColMap>,
    pub(super) std_to_orig: Vec<(Col, f64)>,
    pub(super) b_norm: f64,
    pub(super) c_norm: f64,
    pub(super) u_norm: f64,
}

impl StandardForm {
    /// Transforms `lp` into internal standard form, eliminating fixed columns into `rhs` and
    /// detecting immediately infeasible empty rows, charging setup work to `control`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::LimitReached`] on stop, or [`Error::DimensionMismatch`],
    /// [`Error::Capacity`], [`Error::Sparse`], or [`Error::NumericalFailure`].
    pub(super) fn from_scaled_metered(
        lp: &ScaledLp,
        feas_tol: f64,
        control: &mut RunControl<'_>,
    ) -> Result<StandardResult, Error> {
        let var_count = lp.var_count();
        let row_count = lp.row_count();
        let total = var_count
            .checked_add(row_count)
            .ok_or(Error::DimensionMismatch)?;
        let setup_ops = usize_to_u64(lp.by_col().nnz().saturating_add(total)).div_ceil(32);
        control.charge_ops_or_stop(CounterFamily::Setup, Ops::new(setup_ops.max(1)))?;
        let row_u32 = lp.row_count_u32();
        if lp.bounds().len() != total || lp.min_costs().len() != total {
            return Err(Error::DimensionMismatch);
        }

        let mut by_col = Lines::with_capacity(row_u32, total, lp.by_col().nnz() + row_count);
        let mut rhs = vec![0.0_f64; row_count];
        let mut costs = Vec::with_capacity(total);
        let mut kinds = Vec::with_capacity(total);
        let mut boxed_cols = Vec::new();
        let mut boxed_upper = Vec::new();
        let mut orig_map = Vec::with_capacity(total);
        let mut std_to_orig = Vec::with_capacity(total);
        let mut obj_offset = 0.0_f64;

        for var_idx in 0..var_count {
            let lp_col = LpCol::new(crate::types::checked_u32(
                var_idx,
                milp_core::index::TableKind::Columns,
            )?);
            let col = Col::new(lp_col.get());
            let range = lp.col_bounds(col).ok_or(Error::DimensionMismatch)?;
            let cost = lp.min_cost(col).ok_or(Error::DimensionMismatch)?;
            let (rows, vals) = lp.col(lp_col).ok_or(Error::DimensionMismatch)?;

            if range.is_fixed() {
                let val = range.lower();
                for (&r, &a) in rows.iter().zip(vals) {
                    let slot = rhs.get_mut(r.index()).ok_or(Error::DimensionMismatch)?;
                    *slot -= a * val;
                }
                obj_offset += cost * val;
                orig_map.push(OrigColMap::Fixed(val));
                continue;
            }

            let (shift, sign, kind) =
                classify_range(range, kinds.len(), &mut boxed_cols, &mut boxed_upper)?;
            if shift.abs().total_cmp(&0.0).is_gt() {
                for (&r, &a) in rows.iter().zip(vals) {
                    let slot = rhs.get_mut(r.index()).ok_or(Error::DimensionMismatch)?;
                    *slot -= a * shift;
                }
                obj_offset += cost * shift;
            }
            let entries: Vec<(LpRow, f64)> = rows
                .iter()
                .zip(vals)
                .filter_map(|(&r, &a)| {
                    let v = a * sign;
                    (v.abs().total_cmp(&0.0).is_gt()).then_some((r, v))
                })
                .collect();
            let _ = by_col.push_line(entries)?;
            let idx = kinds.len();
            costs.push(cost * sign);
            kinds.push(kind);
            orig_map.push(OrigColMap::Std { idx, shift, sign });
            std_to_orig.push((col, sign));
        }

        for row_idx in 0..row_count {
            let lp_row = LpRow::new(crate::types::checked_u32(
                row_idx,
                milp_core::index::TableKind::Rows,
            )?);
            let col = logical_col(var_count, lp_row)?;
            let range = lp.col_bounds(col).ok_or(Error::DimensionMismatch)?;

            if range.is_fixed() {
                let val = range.lower();
                let slot = rhs.get_mut(row_idx).ok_or(Error::DimensionMismatch)?;
                *slot += val;
                orig_map.push(OrigColMap::Fixed(val));
                continue;
            }

            let (shift, sign, kind) =
                classify_range(range, kinds.len(), &mut boxed_cols, &mut boxed_upper)?;
            if shift.abs().total_cmp(&0.0).is_gt() {
                let slot = rhs.get_mut(row_idx).ok_or(Error::DimensionMismatch)?;
                *slot += shift;
            }
            let _ = by_col.push_line([(lp_row, -sign)])?;
            let idx = kinds.len();
            costs.push(0.0);
            kinds.push(kind);
            orig_map.push(OrigColMap::Std { idx, shift, sign });
            std_to_orig.push((col, sign));
        }

        if !obj_offset.is_finite()
            || rhs.iter().any(|v| !v.is_finite())
            || costs.iter().any(|v| !v.is_finite())
        {
            return Err(Error::NumericalFailure {
                stage: Stage::Barrier,
            });
        }

        let by_row = by_col.transpose::<StdCol>()?;

        for row_idx in 0..row_count {
            let lp_row = LpRow::new(crate::types::checked_u32(
                row_idx,
                milp_core::index::TableKind::Rows,
            )?);
            let (cols, _) = by_row.line(lp_row.get()).ok_or(Error::DimensionMismatch)?;
            if cols.is_empty() {
                let b = *rhs.get(row_idx).ok_or(Error::DimensionMismatch)?;
                if b.abs().total_cmp(&feas_tol).is_gt() {
                    let sign = if b.total_cmp(&0.0).is_gt() { 1.0 } else { -1.0 };
                    return Ok(StandardResult::PrimalInfeasible {
                        ray_hint: vec![(lp_row, sign)],
                    });
                }
            }
        }

        let b_norm = slice_inf_norm(&rhs);
        let c_norm = slice_inf_norm(&costs);
        let u_norm = slice_inf_norm(&boxed_upper);

        Ok(StandardResult::Ready(Box::new(Self {
            row_count,
            by_col,
            by_row,
            rhs,
            costs,
            kinds,
            boxed_cols,
            boxed_upper,
            obj_offset,
            orig_map,
            std_to_orig,
            b_norm,
            c_norm,
            u_norm,
        })))
    }

    /// Number of columns in the transformed standard matrix.
    #[must_use]
    pub(super) const fn col_count(&self) -> usize {
        self.kinds.len()
    }

    /// Number of boxed variables with finite upper bounds.
    #[must_use]
    pub(super) const fn boxed_count(&self) -> usize {
        self.boxed_cols.len()
    }

    /// Column slice `(rows, vals)` for internal column index `idx`.
    pub(super) fn col(&self, idx: usize) -> Result<(&[LpRow], &[f64]), Error> {
        let raw = crate::types::checked_u32(idx, milp_core::index::TableKind::IndexTable)?;
        self.by_col.line(raw).ok_or(Error::DimensionMismatch)
    }

    /// Row slice `(cols, vals)` for constraint row `row`.
    pub(super) fn row(&self, row: usize) -> Result<(&[StdCol], &[f64]), Error> {
        let raw = crate::types::checked_u32(row, milp_core::index::TableKind::Rows)?;
        self.by_row.line(raw).ok_or(Error::DimensionMismatch)
    }

    /// Maps an HSD iterate `(x_std, y, tau)` back to a validated [`BarrierPoint`] in `ScaledLp`
    /// extended `(Col, LpRow)` space with residuals evaluated directly on `lp`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] or [`Error::NumericalFailure`] on invalid scaling.
    pub(super) fn to_barrier_point(
        &self,
        lp: &ScaledLp,
        x_std: &[f64],
        y: &[f64],
        tau: f64,
    ) -> Result<BarrierPoint, Error> {
        if !tau.is_finite()
            || tau.total_cmp(&0.0).is_le()
            || x_std.len() != self.col_count()
            || y.len() != self.row_count
        {
            return Err(Error::NumericalFailure {
                stage: Stage::Barrier,
            });
        }
        let inv_tau = 1.0 / tau;
        if !inv_tau.is_finite() {
            return Err(Error::NumericalFailure {
                stage: Stage::Barrier,
            });
        }

        let mut primal = IndexVec::with_capacity(self.orig_map.len());
        for &mapping in &self.orig_map {
            let val = match mapping {
                OrigColMap::Fixed(v) => v,
                OrigColMap::Std { idx, shift, sign } => {
                    let xs = *x_std.get(idx).ok_or(Error::DimensionMismatch)?;
                    shift + sign * (xs * inv_tau)
                }
            };
            if !val.is_finite() {
                return Err(Error::NumericalFailure {
                    stage: Stage::Barrier,
                });
            }
            let _ = primal.push(val)?;
        }

        let mut dual = IndexVec::with_capacity(self.row_count);
        for &yr in y {
            let val = yr * inv_tau;
            if !val.is_finite() {
                return Err(Error::NumericalFailure {
                    stage: Stage::Barrier,
                });
            }
            let _ = dual.push(val)?;
        }

        let var_count = lp.var_count();
        let mut reduced_costs = IndexVec::try_constant(self.orig_map.len(), 0.0)?;
        let mut dual_peak = Peak::ZERO;

        for var_idx in 0..var_count {
            let lp_col = LpCol::new(crate::types::checked_u32(
                var_idx,
                milp_core::index::TableKind::Columns,
            )?);
            let col = Col::new(lp_col.get());
            let c = lp.min_cost(col).ok_or(Error::DimensionMismatch)?;
            let (rows, vals) = lp.col(lp_col).ok_or(Error::DimensionMismatch)?;
            let mut rc = c;
            for (&r, &a) in rows.iter().zip(vals) {
                let yr = *dual.get(r).ok_or(Error::DimensionMismatch)?;
                rc -= a * yr;
            }
            *reduced_costs.get_mut(col).ok_or(Error::DimensionMismatch)? = rc;
            let range = lp.col_bounds(col).ok_or(Error::DimensionMismatch)?;
            let viol = dual_slack_violation(range, rc);
            dual_peak.raise(viol);
        }

        let mut d_obj = 0.0_f64;
        for row_idx in 0..self.row_count {
            let lp_row = LpRow::new(crate::types::checked_u32(
                row_idx,
                milp_core::index::TableKind::Rows,
            )?);
            let col = logical_col(var_count, lp_row)?;
            let yr = *dual.get(lp_row).ok_or(Error::DimensionMismatch)?;
            *reduced_costs.get_mut(col).ok_or(Error::DimensionMismatch)? = yr;
            let range = lp.col_bounds(col).ok_or(Error::DimensionMismatch)?;
            let viol = dual_slack_violation(range, yr);
            dual_peak.raise(viol);
            // Contribution of logical bound to dual objective: rc_l * x_l_bound.
            if yr.total_cmp(&0.0).is_gt() && range.is_lower_finite() {
                d_obj += yr * range.lower();
            } else if yr.total_cmp(&0.0).is_lt() && range.is_upper_finite() {
                d_obj += yr * range.upper();
            }
        }
        // Add structural bound contribution to dual objective.
        for var_idx in 0..var_count {
            let col = Col::new(crate::types::checked_u32(
                var_idx,
                milp_core::index::TableKind::Columns,
            )?);
            let rc = *reduced_costs.get(col).ok_or(Error::DimensionMismatch)?;
            let range = lp.col_bounds(col).ok_or(Error::DimensionMismatch)?;
            if rc.total_cmp(&0.0).is_gt() && range.is_lower_finite() {
                d_obj += rc * range.lower();
            } else if rc.total_cmp(&0.0).is_lt() && range.is_upper_finite() {
                d_obj += rc * range.upper();
            }
        }

        let mut primal_peak = Peak::ZERO;
        for row_idx in 0..self.row_count {
            let lp_row = LpRow::new(crate::types::checked_u32(
                row_idx,
                milp_core::index::TableKind::Rows,
            )?);
            let (cols, vals) = lp.row(lp_row).ok_or(Error::DimensionMismatch)?;
            let log_col = logical_col(var_count, lp_row)?;
            let slack = *primal.get(log_col).ok_or(Error::DimensionMismatch)?;
            let mut act = -slack;
            for (&lp_col, &a) in cols.iter().zip(vals) {
                let x = *primal
                    .get(Col::new(lp_col.get()))
                    .ok_or(Error::DimensionMismatch)?;
                act += a * x;
            }
            primal_peak.raise(act.abs());
        }
        for (col, &range) in lp.bounds().iter() {
            let x = *primal.get(col).ok_or(Error::DimensionMismatch)?;
            if range.is_lower_finite() {
                primal_peak.raise(f64_max(range.lower() - x, 0.0));
            }
            if range.is_upper_finite() {
                primal_peak.raise(f64_max(x - range.upper(), 0.0));
            }
        }

        let mut std_obj = self.obj_offset;
        for (&c, &xs) in self.costs.iter().zip(x_std) {
            std_obj += c * xs * inv_tau;
        }
        if !std_obj.is_finite() || !d_obj.is_finite() {
            return Err(Error::NumericalFailure {
                stage: Stage::Barrier,
            });
        }
        let p_denom = 1.0 + self.b_norm;
        let d_denom = 1.0 + self.c_norm;
        let g_denom = 1.0 + std_obj.abs() + d_obj.abs();
        let primal_residual = primal_peak.get() / p_denom;
        let dual_residual = dual_peak.get() / d_denom;
        let gap_residual = (std_obj - d_obj).abs() / g_denom;

        BarrierPoint::new(
            primal,
            dual,
            reduced_costs,
            primal_residual,
            dual_residual,
            gap_residual,
        )
    }
}

fn classify_range(
    range: crate::lp::ScaledRange,
    std_idx: usize,
    boxed_cols: &mut Vec<usize>,
    boxed_upper: &mut Vec<f64>,
) -> Result<(f64, f64, VarKind), Error> {
    match (range.is_lower_finite(), range.is_upper_finite()) {
        (true, true) => {
            let lo = range.lower();
            let upper = range.upper() - lo;
            if !upper.is_finite() || upper.total_cmp(&0.0).is_le() {
                return Err(Error::NumericalFailure {
                    stage: Stage::Barrier,
                });
            }
            let box_idx = boxed_cols.len();
            boxed_cols.push(std_idx);
            boxed_upper.push(upper);
            Ok((lo, 1.0, VarKind::Boxed { upper, box_idx }))
        }
        (true, false) => Ok((range.lower(), 1.0, VarKind::Lower)),
        (false, true) => Ok((range.upper(), -1.0, VarKind::Lower)),
        (false, false) => Ok((0.0, 1.0, VarKind::Free)),
    }
}

fn dual_slack_violation(range: crate::lp::ScaledRange, rc: f64) -> f64 {
    match (range.is_lower_finite(), range.is_upper_finite()) {
        (true, true) => 0.0,
        (true, false) => f64_max(-rc, 0.0),
        (false, true) => f64_max(rc, 0.0),
        (false, false) => rc.abs(),
    }
}

fn slice_inf_norm(vals: &[f64]) -> f64 {
    let mut peak = Peak::ZERO;
    for &v in vals {
        if v.is_finite() {
            peak.raise(v.abs());
        }
    }
    peak.get()
}
