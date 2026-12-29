//! Standard-form transformation from [`ScaledLp`] to equality-constrained bounded form
//! `A x = b` (`Lower`, `Boxed`, `Free`) with fixed-variable elimination and exact back-mapping
//! to [`BarrierPoint`] in `ScaledLp` extended `(Col, LpRow)` space.

use milp_core::clock::{CounterFamily, Ops, RunControl};
use milp_core::coord::{LpCol, LpRow};
use milp_core::index::{IndexVec, TableKind, define_index_id};
use milp_core::sparse::{Lines, Matrix};
use milp_core::units::{FiniteF64, NonNegFiniteF64, Peak, Sign};
use milp_core::util::{canonical_zero, f64_max, max_finite_abs, total_eq_slice, usize_to_u64};

use crate::error::{Error, Stage};
use crate::lp::{Col, ScaledLp, ScaledRange};

/// Converged interior-point iterate expressed directly in [`crate::lp::ScaledLp`] extended
/// `(Col, LpRow)` space with minimization-oriented dual multipliers and reduced costs.
///
/// Structural columns occupy `0..var_count` and logical row slacks occupy
/// `var_count..var_count + row_count`, satisfying `A x_s - x_l ≈ 0` and
/// `rc ≈ c - [A, -I]^T y` (`rc_l ≈ y`).
#[derive(Clone, Debug)]
pub(crate) struct BarrierPoint {
    primal: IndexVec<Col, f64>,
    dual: IndexVec<LpRow, f64>,
    reduced_costs: IndexVec<Col, f64>,
    primal_residual: NonNegFiniteF64,
    dual_residual: NonNegFiniteF64,
    gap_residual: NonNegFiniteF64,
}

impl BarrierPoint {
    /// Constructs a validated [`BarrierPoint`], rejecting dimension mismatches, non-finite
    /// vector entries, and negative or non-finite residuals.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] if vector lengths are incompatible or
    /// [`Error::NumericalFailure`] with [`Stage::Barrier`] if any value is non-finite or any
    /// residual is negative.
    pub(crate) fn new(
        primal: IndexVec<Col, f64>,
        dual: IndexVec<LpRow, f64>,
        reduced_costs: IndexVec<Col, f64>,
        primal_residual: f64,
        dual_residual: f64,
        gap_residual: f64,
    ) -> Result<Self, Error> {
        if primal.len() != reduced_costs.len() || primal.len() < dual.len() {
            return Err(Error::DimensionMismatch);
        }
        if !(primal.as_slice().iter().all(|v| v.is_finite())
            && dual.as_slice().iter().all(|v| v.is_finite())
            && reduced_costs.as_slice().iter().all(|v| v.is_finite()))
        {
            return Err(Error::NumericalFailure {
                stage: Stage::Barrier,
            });
        }
        Ok(Self {
            primal,
            dual,
            reduced_costs,
            primal_residual: Self::require_nonneg_finite(primal_residual)?,
            dual_residual: Self::require_nonneg_finite(dual_residual)?,
            gap_residual: Self::require_nonneg_finite(gap_residual)?,
        })
    }

    /// Extended primal vector (`structural` followed by `logical`) in `ScaledLp` space.
    #[must_use]
    pub(crate) const fn primal(&self) -> &IndexVec<Col, f64> {
        &self.primal
    }

    /// Minimization-oriented dual row multipliers in `ScaledLp` space.
    #[must_use]
    pub(crate) const fn dual(&self) -> &IndexVec<LpRow, f64> {
        &self.dual
    }

    /// Minimization-oriented reduced costs (`c - [A, -I]^T y`) in `ScaledLp` space.
    #[must_use]
    pub(crate) const fn reduced_costs(&self) -> &IndexVec<Col, f64> {
        &self.reduced_costs
    }

    /// Relative primal feasibility residual measured in `ScaledLp` space.
    #[cfg(test)]
    #[must_use]
    pub(crate) const fn primal_residual(&self) -> f64 {
        self.primal_residual.get()
    }

    /// Relative dual feasibility residual measured in `ScaledLp` space.
    #[cfg(test)]
    #[must_use]
    pub(crate) const fn dual_residual(&self) -> f64 {
        self.dual_residual.get()
    }

    /// Relative complementarity / duality gap residual.
    #[cfg(test)]
    #[must_use]
    pub(crate) const fn gap_residual(&self) -> f64 {
        self.gap_residual.get()
    }

    /// Number of extended columns (`var_count + row_count`).
    #[must_use]
    pub(crate) fn col_count(&self) -> usize {
        self.primal.len()
    }

    /// Number of constraint rows.
    #[must_use]
    pub(crate) fn row_count(&self) -> usize {
        self.dual.len()
    }

    fn require_nonneg_finite(v: f64) -> Result<NonNegFiniteF64, Error> {
        let v = canonical_zero(v);
        NonNegFiniteF64::new(v).map_err(|_| Error::NumericalFailure {
            stage: Stage::Barrier,
        })
    }
}

impl PartialEq for BarrierPoint {
    fn eq(&self, other: &Self) -> bool {
        total_eq_slice(self.primal.as_slice(), other.primal.as_slice())
            && total_eq_slice(self.dual.as_slice(), other.dual.as_slice())
            && total_eq_slice(
                self.reduced_costs.as_slice(),
                other.reduced_costs.as_slice(),
            )
            && self.primal_residual == other.primal_residual
            && self.dual_residual == other.dual_residual
            && self.gap_residual == other.gap_residual
    }
}

define_index_id! {
    /// Column index inside the internal barrier [`StandardForm`].
    pub(super) struct StdCol;
}

define_index_id! {
    /// Dense index into [`StandardForm::boxed`] and upper-bound slack/dual vectors.
    pub(super) struct BoxIdx;
}

/// Entry describing one boxed variable `0 <= x <= upper` in [`StandardForm`].
#[derive(Clone, Copy, Debug)]
pub(super) struct BoxedVar {
    /// Standard-form column owning this upper bound.
    pub(super) col: StdCol,
    /// Strictly positive finite upper bound `u = hi - lo`.
    pub(super) upper: f64,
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
        /// Dense index into [`StandardForm::boxed`].
        box_idx: BoxIdx,
    },
    /// Unrestricted variable `x in (-inf, +inf)` with `z == 0`.
    Free,
}

/// Mapping from an original [`ScaledLp`] extended column back to [`StandardForm`].
#[derive(Clone, Copy, Debug)]
pub(super) enum OrigColMap {
    /// Eliminated variable pinned to a finite constant.
    Fixed(f64),
    /// Transformed variable with `x_orig = shift + sign * x_std`.
    Std {
        col: StdCol,
        shift: FiniteF64,
        sign: Sign,
    },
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
    pub(super) matrix: Matrix<LpRow, StdCol, f64>,
    pub(super) rhs: IndexVec<LpRow, f64>,
    pub(super) costs: IndexVec<StdCol, f64>,
    pub(super) kinds: IndexVec<StdCol, VarKind>,
    pub(super) boxed: IndexVec<BoxIdx, BoxedVar>,
    pub(super) obj_offset: f64,
    pub(super) orig_map: IndexVec<Col, OrigColMap>,
    pub(super) std_to_orig: IndexVec<StdCol, (Col, Sign)>,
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
    pub(super) fn from_scaled(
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
        let mut rhs: IndexVec<LpRow, f64> = IndexVec::try_constant(row_count, 0.0_f64)?;
        let mut costs: IndexVec<StdCol, f64> = IndexVec::with_capacity(total);
        let mut kinds: IndexVec<StdCol, VarKind> = IndexVec::with_capacity(total);
        let mut boxed: IndexVec<BoxIdx, BoxedVar> = IndexVec::new();
        let mut orig_map: IndexVec<Col, OrigColMap> = IndexVec::with_capacity(total);
        let mut std_to_orig: IndexVec<StdCol, (Col, Sign)> = IndexVec::with_capacity(total);
        let mut obj_offset = 0.0_f64;

        for var_idx in 0..var_count {
            let lp_col = LpCol::new(TableKind::Columns.check_u32(var_idx)?);
            let col = Col::new(lp_col.get());
            let range = lp.col_bounds(col).ok_or(Error::DimensionMismatch)?;
            let cost = lp.min_cost(col).ok_or(Error::DimensionMismatch)?;
            let (rows, vals) = lp.col(lp_col).ok_or(Error::DimensionMismatch)?;

            if range.is_fixed() {
                let val = range.lower();
                for (&r, &a) in rows.iter().zip(vals) {
                    let slot = rhs.get_mut(r).ok_or(Error::DimensionMismatch)?;
                    *slot -= a * val;
                }
                obj_offset += cost * val;
                let _ = orig_map.push(OrigColMap::Fixed(val))?;
                continue;
            }

            let std_col = StdCol::new(TableKind::Columns.check_u32(kinds.len())?);
            let (shift, sign, kind) = Self::classify_range(range, std_col, &mut boxed)?;
            let shift_f = shift.get();
            let sign_f = sign.as_f64();
            if shift_f.abs().total_cmp(&0.0).is_gt() {
                for (&r, &a) in rows.iter().zip(vals) {
                    let slot = rhs.get_mut(r).ok_or(Error::DimensionMismatch)?;
                    *slot -= a * shift_f;
                }
                obj_offset += cost * shift_f;
            }
            let entries: Vec<(LpRow, f64)> = rows
                .iter()
                .zip(vals)
                .filter_map(|(&r, &a)| {
                    let v = a * sign_f;
                    (v.abs().total_cmp(&0.0).is_gt()).then_some((r, v))
                })
                .collect();
            let _ = by_col.push_line(entries)?;
            let _ = costs.push(cost * sign_f)?;
            let _ = kinds.push(kind)?;
            let _ = orig_map.push(OrigColMap::Std {
                col: std_col,
                shift,
                sign,
            })?;
            let _ = std_to_orig.push((col, sign))?;
        }

        for row_idx in 0..row_count {
            let lp_row = LpRow::new(TableKind::Rows.check_u32(row_idx)?);
            let col = Col::logical(var_count, lp_row)?;
            let range = lp.col_bounds(col).ok_or(Error::DimensionMismatch)?;

            if range.is_fixed() {
                let val = range.lower();
                let slot = rhs.get_mut(lp_row).ok_or(Error::DimensionMismatch)?;
                *slot += val;
                let _ = orig_map.push(OrigColMap::Fixed(val))?;
                continue;
            }

            let std_col = StdCol::new(TableKind::Columns.check_u32(kinds.len())?);
            let (shift, sign, kind) = Self::classify_range(range, std_col, &mut boxed)?;
            let shift_f = shift.get();
            if shift_f.abs().total_cmp(&0.0).is_gt() {
                let slot = rhs.get_mut(lp_row).ok_or(Error::DimensionMismatch)?;
                *slot += shift_f;
            }
            let _ = by_col.push_line([(lp_row, -sign.as_f64())])?;
            let _ = costs.push(0.0)?;
            let _ = kinds.push(kind)?;
            let _ = orig_map.push(OrigColMap::Std {
                col: std_col,
                shift,
                sign,
            })?;
            let _ = std_to_orig.push((col, sign))?;
        }

        if !obj_offset.is_finite()
            || rhs.as_slice().iter().any(|v| !v.is_finite())
            || costs.as_slice().iter().any(|v| !v.is_finite())
        {
            return Err(Error::NumericalFailure {
                stage: Stage::Barrier,
            });
        }

        let matrix = Matrix::from_columns(by_col)?;

        for row_idx in 0..row_count {
            let lp_row = LpRow::new(TableKind::Rows.check_u32(row_idx)?);
            let (cols, _) = matrix.row(lp_row).ok_or(Error::DimensionMismatch)?;
            if cols.is_empty() {
                let b = *rhs.get(lp_row).ok_or(Error::DimensionMismatch)?;
                if b.abs().total_cmp(&feas_tol).is_gt() {
                    let sign = if b.total_cmp(&0.0).is_gt() { 1.0 } else { -1.0 };
                    return Ok(StandardResult::PrimalInfeasible {
                        ray_hint: vec![(lp_row, sign)],
                    });
                }
            }
        }

        let b_norm = max_finite_abs(rhs.as_slice());
        let c_norm = max_finite_abs(costs.as_slice());
        let mut u_peak = Peak::ZERO;
        for (_, bv) in boxed.iter() {
            u_peak.raise(bv.upper.abs());
        }
        let u_norm = u_peak.get();

        Ok(StandardResult::Ready(Box::new(Self {
            row_count,
            matrix,
            rhs,
            costs,
            kinds,
            boxed,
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
    pub(super) fn col_count(&self) -> usize {
        self.kinds.len()
    }

    /// Number of boxed variables with finite upper bounds.
    #[must_use]
    pub(super) fn boxed_count(&self) -> usize {
        self.boxed.len()
    }

    /// Column slice `(rows, vals)` for internal column `col`.
    pub(super) fn col(&self, col: StdCol) -> Result<(&[LpRow], &[f64]), Error> {
        self.matrix.col(col).ok_or(Error::DimensionMismatch)
    }

    /// Row slice `(cols, vals)` for constraint row `row`.
    pub(super) fn row(&self, row: LpRow) -> Result<(&[StdCol], &[f64]), Error> {
        self.matrix.row(row).ok_or(Error::DimensionMismatch)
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
        x_std: &IndexVec<StdCol, f64>,
        y: &IndexVec<LpRow, f64>,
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
        for (_, &mapping) in self.orig_map.iter() {
            let val = match mapping {
                OrigColMap::Fixed(v) => v,
                OrigColMap::Std { col, shift, sign } => {
                    let xs = *x_std.get(col).ok_or(Error::DimensionMismatch)?;
                    shift.get() + sign.as_f64() * (xs * inv_tau)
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
        for (_, &yr) in y.iter() {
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
            let lp_col = LpCol::new(TableKind::Columns.check_u32(var_idx)?);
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
            dual_peak.raise(Self::dual_slack_violation(range, rc));
        }

        let mut d_obj = 0.0_f64;
        for row_idx in 0..self.row_count {
            let lp_row = LpRow::new(TableKind::Rows.check_u32(row_idx)?);
            let col = Col::logical(var_count, lp_row)?;
            let yr = *dual.get(lp_row).ok_or(Error::DimensionMismatch)?;
            *reduced_costs.get_mut(col).ok_or(Error::DimensionMismatch)? = yr;
            let range = lp.col_bounds(col).ok_or(Error::DimensionMismatch)?;
            dual_peak.raise(Self::dual_slack_violation(range, yr));
            if yr.total_cmp(&0.0).is_gt() && range.is_lower_finite() {
                d_obj += yr * range.lower();
            } else if yr.total_cmp(&0.0).is_lt() && range.is_upper_finite() {
                d_obj += yr * range.upper();
            }
        }
        for var_idx in 0..var_count {
            let col = Col::new(TableKind::Columns.check_u32(var_idx)?);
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
            let lp_row = LpRow::new(TableKind::Rows.check_u32(row_idx)?);
            let (cols, vals) = lp.row(lp_row).ok_or(Error::DimensionMismatch)?;
            let log_col = Col::logical(var_count, lp_row)?;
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
        for (&c, &xs) in self.costs.as_slice().iter().zip(x_std.as_slice()) {
            std_obj += c * xs * inv_tau;
        }
        if !std_obj.is_finite() || !d_obj.is_finite() {
            return Err(Error::NumericalFailure {
                stage: Stage::Barrier,
            });
        }
        let primal_residual = primal_peak.get() / (1.0 + self.b_norm);
        let dual_residual = dual_peak.get() / (1.0 + self.c_norm);
        let gap_residual = (std_obj - d_obj).abs() / (1.0 + std_obj.abs() + d_obj.abs());

        BarrierPoint::new(
            primal,
            dual,
            reduced_costs,
            primal_residual,
            dual_residual,
            gap_residual,
        )
    }

    fn require_finite(v: f64) -> Result<FiniteF64, Error> {
        FiniteF64::new(v).map_err(|_| Error::NumericalFailure {
            stage: Stage::Barrier,
        })
    }

    fn classify_range(
        range: ScaledRange,
        std_col: StdCol,
        boxed: &mut IndexVec<BoxIdx, BoxedVar>,
    ) -> Result<(FiniteF64, Sign, VarKind), Error> {
        match (range.is_lower_finite(), range.is_upper_finite()) {
            (true, true) => {
                let lo = Self::require_finite(range.lower())?;
                let upper = range.upper() - lo.get();
                if !upper.is_finite() || upper.total_cmp(&0.0).is_le() {
                    return Err(Error::NumericalFailure {
                        stage: Stage::Barrier,
                    });
                }
                let box_idx = boxed.push(BoxedVar {
                    col: std_col,
                    upper,
                })?;
                Ok((lo, Sign::Pos, VarKind::Boxed { upper, box_idx }))
            }
            (true, false) => Ok((
                Self::require_finite(range.lower())?,
                Sign::Pos,
                VarKind::Lower,
            )),
            (false, true) => Ok((
                Self::require_finite(range.upper())?,
                Sign::Neg,
                VarKind::Lower,
            )),
            (false, false) => Ok((FiniteF64::ZERO, Sign::Pos, VarKind::Free)),
        }
    }

    fn dual_slack_violation(range: ScaledRange, rc: f64) -> f64 {
        match (range.is_lower_finite(), range.is_upper_finite()) {
            (true, true) => 0.0,
            (true, false) => f64_max(-rc, 0.0),
            (false, true) => f64_max(rc, 0.0),
            (false, false) => rc.abs(),
        }
    }
}
