//! Scaled standard-form conversion for the interior-point solver.
//!
//! Rewrites a [`crate::model::Model`] as
//!
//! ```text
//! minimize c^T x   subject to   A x = b,   x >= 0,   x[j] + w[j] = u[j] for capped j
//! ```
//!
//! Variables with a finite lower bound are shifted, variables with only an upper bound
//! are mirrored, free variables are split into a shifted and a mirrored column, and fixed
//! variables move into `b`. Inequality rows gain one slack column; free rows are dropped.
//! Coefficients carry the dyadic [`Scaling`] factors, and `b` and `c` are normalized by
//! powers of two so the unit starting point is well centered.

use milp_core::domain::{Endpoint, Interval};
use milp_core::index::{IndexVec, define_index_id};
use milp_core::sparse::{Lines, Matrix};
use milp_core::units::Peak;
use milp_core::util::{f64_max, f64_min, i64_to_f64, u64_to_f64};
use milp_exact::dyadic::{f64_norm_exp, mul_pow2};

use super::BarrierPoint;
use crate::engine::bound::WorkingView;
use crate::engine::scale::Scaling;
use crate::error::{Error, Stage, TableKind};
use crate::policy::Numerics;
use crate::slot::{LpCol, LpRow};

/// Largest exponent magnitude used to normalize `b` and `c`.
const MAX_NORM_EXP: i32 = 200;

define_index_id! {
    /// Equality row of the standard form.
    pub(crate) struct StdRow;
}

define_index_id! {
    /// Nonnegative column of the standard form.
    pub(crate) struct StdCol;
}

define_index_id! {
    /// Dense slot of a column that has a finite upper bound.
    pub(crate) struct StdCap;
}

/// Finite upper bound attached to one standard-form column.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Cap {
    /// Capped column.
    pub(crate) col: StdCol,
    /// Finite upper bound value.
    pub(crate) bound: f64,
}

/// Meaning of a standard-form column in the original model.
#[derive(Clone, Copy, Debug)]
enum ColSource {
    /// Adds to the variable's anchor.
    Shifted(LpCol),
    /// Subtracts from the variable's anchor.
    Mirrored(LpCol),
    /// Row slack.
    Slack,
}

/// Result of converting a model to standard form.
#[derive(Clone, Debug)]
pub(crate) enum Conversion<'s> {
    /// Usable standard form.
    Ready(Box<StandardForm<'s>>),
    /// A row whose entries are all fixed violates its bounds.
    Infeasible,
}

/// Normalized equality-form program (`min c^T x s.t. A x = b, x >= 0, x[cap] <= u`).
#[derive(Clone, Debug)]
struct StandardProgram {
    matrix: Matrix<StdRow, StdCol, f64>,
    rhs: IndexVec<StdRow, f64>,
    costs: IndexVec<StdCol, f64>,
    caps: IndexVec<StdCap, Cap>,
}

/// Coordinate and scaling recovery map back to the original model.
#[derive(Clone, Debug)]
struct StandardRecovery<'s> {
    sources: IndexVec<StdCol, ColSource>,
    rows: IndexVec<StdRow, LpRow>,
    anchors: IndexVec<LpCol, f64>,
    offset: f64,
    scaling: &'s Scaling,
    primal_exp: i32,
    cost_exp: i32,
}

/// Scaled standard-form program paired with the map back to the original model.
#[derive(Clone, Debug)]
pub(crate) struct StandardForm<'s> {
    program: StandardProgram,
    recovery: StandardRecovery<'s>,
}

/// Column-by-column accumulator for [`StandardForm`].
#[derive(Debug)]
struct ColumnSink {
    columns: Lines<StdRow, f64>,
    costs: IndexVec<StdCol, f64>,
    upper: IndexVec<StdCol, Option<f64>>,
    sources: IndexVec<StdCol, ColSource>,
}

impl ColumnSink {
    fn push(
        &mut self,
        entries: &[(StdRow, f64)],
        cost: f64,
        upper: Option<f64>,
        source: ColSource,
    ) -> Result<(), Error> {
        let sign = match source {
            ColSource::Shifted(_) | ColSource::Slack => 1.0,
            ColSource::Mirrored(_) => -1.0,
        };
        let _ = self
            .columns
            .push_line(entries.iter().map(|&(row, value)| (row, sign * value)))?;
        let _ = self.costs.push(sign * cost)?;
        let _ = self.upper.push(upper)?;
        let _ = self.sources.push(source)?;
        Ok(())
    }
}

impl<'s> StandardForm<'s> {
    /// Converts `view` under the precomputed `scaling` and `numerics`.
    ///
    /// A row without free entries is infeasible when its relative violation exceeds the
    /// primal tolerance of `numerics`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::CapacityExceeded`] when the converted dimensions exceed `u32::MAX`,
    /// or [`Error::DimensionMismatch`] on inconsistent model tables.
    pub(crate) fn convert(
        view: WorkingView<'_>,
        scaling: &'s Scaling,
        numerics: &Numerics,
    ) -> Result<Conversion<'s>, Error> {
        let model = view.model();
        let primal_tol = numerics.primal_tol().get();
        let mut anchors: IndexVec<LpCol, f64> = IndexVec::with_capacity(model.var_count());
        if model.var_count() > 0 {
            for col in model.bounds().keys() {
                let interval = view.col_bounds(col).ok_or(Error::DimensionMismatch)?;
                let anchor = match (interval.lower(), interval.upper()) {
                    (&Endpoint::Finite(lo), _) => i64_to_f64(lo),
                    (Endpoint::Unbounded, &Endpoint::Finite(hi)) => i64_to_f64(hi),
                    (Endpoint::Unbounded, Endpoint::Unbounded) => 0.0,
                };
                let _ = anchors.push(scaling.scale_primal(col, anchor)?)?;
            }
        }

        let mut rows: IndexVec<StdRow, LpRow> = IndexVec::new();
        let mut row_slots: IndexVec<LpRow, Option<StdRow>> =
            IndexVec::with_capacity(model.row_count());
        let mut rhs: IndexVec<StdRow, f64> = IndexVec::new();
        if model.row_count() > 0 {
            for row in model.row_bounds().keys() {
                let interval = view.row_bounds(row).ok_or(Error::DimensionMismatch)?;
                let side = match (interval.lower(), interval.upper()) {
                    (&Endpoint::Finite(side), _)
                    | (Endpoint::Unbounded, &Endpoint::Finite(side)) => side,
                    (Endpoint::Unbounded, Endpoint::Unbounded) => {
                        let _ = row_slots.push(None)?;
                        continue;
                    }
                };
                match AnchoredRow::compute(view, scaling, &anchors, row)? {
                    RowActivity::Constant(exact) => {
                        let is_infeasible = match exact {
                            Some(exact_row) => exact_row.violates(&interval, primal_tol),
                            None => AnchoredRow::compute_scaled(view, scaling, &anchors, row)?
                                .violates_scaled(&interval, scaling, row, primal_tol)?,
                        };
                        if is_infeasible {
                            return Ok(Conversion::Infeasible);
                        }
                        let _ = row_slots.push(None)?;
                    }
                    RowActivity::Variable(activity) => {
                        let slot = rows.push(row)?;
                        let _ = row_slots.push(Some(slot))?;
                        let _ =
                            rhs.push(scaling.scale_row_value(row, i64_to_f64(side))? - activity)?;
                    }
                }
            }
        }

        let scaled_cost = |col: LpCol| -> Result<f64, Error> {
            let cost = view
                .model()
                .min_obj_coeff(col)
                .ok_or(Error::InvalidCoefficient)?;
            scaling.scale_obj(col, i64_to_f64(cost))
        };
        let sink = Self::collect_columns(view, scaling, &rows, &row_slots, scaled_cost)?;
        let mut offset = 0.0;
        for (col, &anchor) in anchors.iter() {
            offset += scaled_cost(col)? * anchor;
        }
        let form = StandardForm {
            program: StandardProgram {
                matrix: Matrix::from_columns(sink.columns)?,
                rhs,
                costs: sink.costs,
                caps: IndexVec::new(),
            },
            recovery: StandardRecovery {
                sources: sink.sources,
                rows,
                anchors,
                offset,
                scaling,
                primal_exp: 0,
                cost_exp: 0,
            },
        };
        Ok(Conversion::Ready(Box::new(form.normalized(&sink.upper)?)))
    }

    fn collect_columns(
        view: WorkingView<'_>,
        scaling: &Scaling,
        rows: &IndexVec<StdRow, LpRow>,
        row_slots: &IndexVec<LpRow, Option<StdRow>>,
        scaled_cost: impl Fn(LpCol) -> Result<f64, Error>,
    ) -> Result<ColumnSink, Error> {
        let model = view.model();
        let row_count = TableKind::BarrierRows.checked_len(rows.len())?;
        let mut sink = ColumnSink {
            columns: Lines::new(row_count),
            costs: IndexVec::new(),
            upper: IndexVec::new(),
            sources: IndexVec::new(),
        };
        let mut entries: Vec<(StdRow, f64)> = Vec::new();
        for col in model.bounds().keys() {
            let interval = view.col_bounds(col).ok_or(Error::DimensionMismatch)?;
            if interval.is_fixed() {
                continue;
            }
            entries.clear();
            let (col_rows, coeffs) = model.col(col).ok_or(Error::DimensionMismatch)?;
            for (&row, &coeff) in col_rows.iter().zip(coeffs) {
                if let Some(slot) = *row_slots.get_checked(row)? {
                    entries.push((slot, scaling.scale_coeff(row, col, i64_to_f64(coeff))?));
                }
            }
            let cost = scaled_cost(col)?;
            match (interval.lower(), interval.upper()) {
                (&Endpoint::Finite(lo), &Endpoint::Finite(hi)) => {
                    let width = scaling.scale_primal(col, u64_to_f64(hi.abs_diff(lo)))?;
                    sink.push(&entries, cost, Some(width), ColSource::Shifted(col))?;
                }
                (Endpoint::Finite(_), Endpoint::Unbounded) => {
                    sink.push(&entries, cost, None, ColSource::Shifted(col))?;
                }
                (Endpoint::Unbounded, Endpoint::Finite(_)) => {
                    sink.push(&entries, cost, None, ColSource::Mirrored(col))?;
                }
                (Endpoint::Unbounded, Endpoint::Unbounded) => {
                    sink.push(&entries, cost, None, ColSource::Shifted(col))?;
                    sink.push(&entries, cost, None, ColSource::Mirrored(col))?;
                }
            }
        }
        for (slot, &row) in rows.iter() {
            let interval = view.row_bounds(row).ok_or(Error::DimensionMismatch)?;
            let (coeff, width) = match (interval.lower(), interval.upper()) {
                (&Endpoint::Finite(lo), &Endpoint::Finite(hi)) if lo == hi => continue,
                (&Endpoint::Finite(lo), &Endpoint::Finite(hi)) => {
                    let width = scaling.scale_row_value(row, u64_to_f64(hi.abs_diff(lo)))?;
                    (-1.0, Some(width))
                }
                (Endpoint::Finite(_), Endpoint::Unbounded) => (-1.0, None),
                (Endpoint::Unbounded, _) => (1.0, None),
            };
            sink.push(&[(slot, coeff)], 0.0, width, ColSource::Slack)?;
        }
        Ok(sink)
    }

    /// Applies uniform power-of-two normalization to `b`, `u`, and `c`.
    fn normalized(
        mut self,
        upper: &IndexVec<StdCol, Option<f64>>,
    ) -> Result<StandardForm<'s>, Error> {
        if self.program.rhs.is_empty() && self.program.costs.is_empty() {
            return Ok(self);
        }
        let rhs_norm = self.program.rhs.norm_inf();
        let magnitude = if rhs_norm.total_cmp(&0.0).is_gt() {
            rhs_norm
        } else {
            let mut peak = Peak::ZERO;
            for &bound in upper.as_slice().iter().flatten() {
                peak.raise_abs(bound);
            }
            peak.get()
        };
        self.recovery.primal_exp = Self::norm_exponent(magnitude);
        self.recovery.cost_exp = Self::norm_exponent(self.program.costs.norm_inf());
        for value in self.program.rhs.as_mut_slice() {
            *value = mul_pow2(*value, -self.recovery.primal_exp);
        }
        for value in self.program.costs.as_mut_slice() {
            *value = mul_pow2(*value, -self.recovery.cost_exp);
        }
        for (col, &cap) in upper.iter() {
            if let Some(bound) = cap {
                let bound = mul_pow2(bound, -self.recovery.primal_exp);
                let _ = self.program.caps.push(Cap { col, bound })?;
            }
        }
        Ok(self)
    }

    /// Returns `e` with `value * 2^-e` in `[1, 2)`, clamped to `[-MAX_NORM_EXP, MAX_NORM_EXP]`,
    /// or `0` for zero and non-finite input.
    fn norm_exponent(value: f64) -> i32 {
        if value.total_cmp(&0.0).is_le() {
            return 0;
        }
        f64_norm_exp(value).map_or(0, |exp| exp.clamp(-MAX_NORM_EXP, MAX_NORM_EXP))
    }

    /// Returns the scaled constraint matrix.
    pub(crate) const fn matrix(&self) -> &Matrix<StdRow, StdCol, f64> {
        &self.program.matrix
    }

    /// Returns the normalized right-hand side.
    pub(crate) const fn rhs(&self) -> &IndexVec<StdRow, f64> {
        &self.program.rhs
    }

    /// Returns the normalized minimization costs.
    pub(crate) const fn costs(&self) -> &IndexVec<StdCol, f64> {
        &self.program.costs
    }

    /// Returns the finite upper bounds.
    pub(crate) const fn caps(&self) -> &IndexVec<StdCap, Cap> {
        &self.program.caps
    }

    /// Returns the number of equality rows.
    pub(crate) fn row_count(&self) -> usize {
        self.program.rhs.len()
    }

    /// Returns the number of nonnegative columns.
    pub(crate) fn col_count(&self) -> usize {
        self.program.costs.len()
    }

    /// Computes `A x` into `out`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] when `x` or `out` has the wrong length.
    pub(crate) fn mul_into(
        &self,
        x: &IndexVec<StdCol, f64>,
        out: &mut IndexVec<StdRow, f64>,
    ) -> Result<(), Error> {
        if x.len() != self.col_count() || out.len() != self.row_count() {
            return Err(Error::DimensionMismatch);
        }
        if self.row_count() == 0 {
            return Ok(());
        }
        if self.col_count() == 0 {
            out.as_mut_slice().fill(0.0);
            return Ok(());
        }
        for (row, slot) in out.iter_mut() {
            let (cols, coeffs) = self
                .program
                .matrix
                .row(row)
                .ok_or(Error::DimensionMismatch)?;
            let mut sum = 0.0;
            for (&col, &coeff) in cols.iter().zip(coeffs) {
                sum += coeff * *x.get_checked(col)?;
            }
            *slot = sum;
        }
        Ok(())
    }

    /// Computes `A x`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] when `x` has the wrong length.
    pub(crate) fn mul(&self, x: &IndexVec<StdCol, f64>) -> Result<IndexVec<StdRow, f64>, Error> {
        if x.len() != self.col_count() {
            return Err(Error::DimensionMismatch);
        }
        let mut out: IndexVec<StdRow, f64> = IndexVec::constant(self.row_count(), 0.0);
        self.mul_into(x, &mut out)?;
        Ok(out)
    }

    /// Computes `A^T y` into `out`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] when `y` or `out` has the wrong length.
    pub(crate) fn mul_transpose_into(
        &self,
        y: &IndexVec<StdRow, f64>,
        out: &mut IndexVec<StdCol, f64>,
    ) -> Result<(), Error> {
        if y.len() != self.row_count() || out.len() != self.col_count() {
            return Err(Error::DimensionMismatch);
        }
        if self.col_count() == 0 {
            return Ok(());
        }
        if self.row_count() == 0 {
            out.as_mut_slice().fill(0.0);
            return Ok(());
        }
        for (col, slot) in out.iter_mut() {
            let (rows, coeffs) = self
                .program
                .matrix
                .col(col)
                .ok_or(Error::DimensionMismatch)?;
            let mut sum = 0.0;
            for (&row, &coeff) in rows.iter().zip(coeffs) {
                sum += coeff * *y.get_checked(row)?;
            }
            *slot = sum;
        }
        Ok(())
    }

    /// Computes `A^T y`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] when `y` has the wrong length.
    pub(crate) fn mul_transpose(
        &self,
        y: &IndexVec<StdRow, f64>,
    ) -> Result<IndexVec<StdCol, f64>, Error> {
        if y.len() != self.row_count() {
            return Err(Error::DimensionMismatch);
        }
        let mut out: IndexVec<StdCol, f64> = IndexVec::constant(self.col_count(), 0.0);
        self.mul_transpose_into(y, &mut out)?;
        Ok(out)
    }

    /// Returns the objective contribution of the variable anchors, in original
    /// minimization units.
    pub(crate) const fn offset(&self) -> f64 {
        self.recovery.offset
    }

    /// Maps a normalized objective value back to original minimization units, leaving out
    /// [`StandardForm::offset`].
    pub(crate) fn unscale_objective(&self, value: f64) -> f64 {
        mul_pow2(
            value,
            self.recovery
                .primal_exp
                .saturating_add(self.recovery.cost_exp),
        )
    }

    /// Maps a normalized `(x, y)` pair back to original model coordinates.
    ///
    /// Primal values are clamped into their bounds, and reduced costs are recomputed as
    /// `c - A^T y` from the original coefficients.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] when a vector has the wrong length, or
    /// [`Error::NumericalFailure`] on a non-finite primal value, which clamping would hide.
    pub(crate) fn recover(
        &self,
        view: WorkingView<'_>,
        x: &IndexVec<StdCol, f64>,
        y: &IndexVec<StdRow, f64>,
    ) -> Result<BarrierPoint, Error> {
        let model = view.model();
        if x.len() != self.col_count() || y.len() != self.row_count() {
            return Err(Error::DimensionMismatch);
        }
        let mut primal = self.recovery.anchors.clone();
        for (col, &source) in self.recovery.sources.iter() {
            let value = mul_pow2(*x.get_checked(col)?, self.recovery.primal_exp);
            match source {
                ColSource::Shifted(orig_col) => *primal.get_checked_mut(orig_col)? += value,
                ColSource::Mirrored(orig_col) => *primal.get_checked_mut(orig_col)? -= value,
                ColSource::Slack => {}
            }
        }
        for (col, slot) in primal.iter_mut() {
            let interval = view.col_bounds(col).ok_or(Error::DimensionMismatch)?;
            let mut value = self.recovery.scaling.unscale_primal(col, *slot)?;
            if !value.is_finite() {
                return Err(Error::NumericalFailure {
                    stage: Stage::BarrierRecover,
                });
            }
            if let &Endpoint::Finite(lo) = interval.lower() {
                value = f64_max(value, i64_to_f64(lo));
            }
            if let &Endpoint::Finite(hi) = interval.upper() {
                value = f64_min(value, i64_to_f64(hi));
            }
            *slot = value;
        }
        let mut dual: IndexVec<LpRow, f64> = IndexVec::constant(model.row_count(), 0.0);
        for (slot, &row) in self.recovery.rows.iter() {
            let scaled = mul_pow2(*y.get_checked(slot)?, self.recovery.cost_exp);
            *dual.get_checked_mut(row)? = self.recovery.scaling.unscale_dual(row, scaled)?;
        }
        let mut reduced_costs: IndexVec<LpCol, f64> = IndexVec::with_capacity(model.var_count());
        for col in primal.keys() {
            let cost = model.min_obj_coeff(col).ok_or(Error::InvalidCoefficient)?;
            let (rows, coeffs) = model.col(col).ok_or(Error::DimensionMismatch)?;
            let mut value = i64_to_f64(cost);
            for (&row, &coeff) in rows.iter().zip(coeffs) {
                value -= i64_to_f64(coeff) * *dual.get_checked(row)?;
            }
            let _ = reduced_costs.push(value)?;
        }
        Ok(BarrierPoint {
            primal,
            dual,
            reduced_costs,
        })
    }
}

/// Classification of a row evaluated with every variable at its anchor.
#[derive(Clone, Copy, Debug)]
enum RowActivity {
    /// Every column in the row is fixed, checked in exact `i128` arithmetic when possible.
    Constant(Option<ExactRow>),
    /// At least one column is unfixed; carries the scaled anchor activity.
    Variable(f64),
}

/// Exact `i128` activity and largest absolute term magnitude of a constant row.
#[derive(Clone, Copy, Debug)]
struct ExactRow {
    activity: i128,
    magnitude: u128,
}

impl ExactRow {
    fn violates(self, interval: &Interval<i64>, tol: f64) -> bool {
        let lower_hit = match interval.lower().as_finite() {
            Some(&lo) => {
                let side = i128::from(lo);
                if side <= self.activity {
                    false
                } else {
                    let deficit = AnchoredRow::u128_to_f64(side.abs_diff(self.activity));
                    let scale = AnchoredRow::u128_to_f64(side.unsigned_abs().max(self.magnitude));
                    deficit.total_cmp(&(tol * scale)).is_gt()
                }
            }
            None => false,
        };
        let upper_hit = match interval.upper().as_finite() {
            Some(&hi) => {
                let side = i128::from(hi);
                if self.activity <= side {
                    false
                } else {
                    let deficit = AnchoredRow::u128_to_f64(self.activity.abs_diff(side));
                    let scale = AnchoredRow::u128_to_f64(side.unsigned_abs().max(self.magnitude));
                    deficit.total_cmp(&(tol * scale)).is_gt()
                }
            }
            None => false,
        };
        lower_hit || upper_hit
    }
}

/// Helper for exact and scaled row-anchor evaluation.
#[derive(Clone, Copy, Debug)]
struct AnchoredRow {
    activity: f64,
    magnitude: f64,
}

impl AnchoredRow {
    fn u128_to_f64(value: u128) -> f64 {
        let [
            b0,
            b1,
            b2,
            b3,
            b4,
            b5,
            b6,
            b7,
            b8,
            b9,
            b10,
            b11,
            b12,
            b13,
            b14,
            b15,
        ] = value.to_le_bytes();
        let lo = u64::from_le_bytes([b0, b1, b2, b3, b4, b5, b6, b7]);
        let hi = u64::from_le_bytes([b8, b9, b10, b11, b12, b13, b14, b15]);
        mul_pow2(u64_to_f64(hi), 64) + u64_to_f64(lo)
    }

    fn compute(
        view: WorkingView<'_>,
        scaling: &Scaling,
        anchors: &IndexVec<LpCol, f64>,
        row: LpRow,
    ) -> Result<RowActivity, Error> {
        let model = view.model();
        let (cols, coeffs) = model.row(row).ok_or(Error::DimensionMismatch)?;
        let mut is_constant = true;
        for &col in cols {
            if !view
                .col_bounds(col)
                .ok_or(Error::DimensionMismatch)?
                .is_fixed()
            {
                is_constant = false;
                break;
            }
        }
        if is_constant {
            let mut exact = Some(ExactRow {
                activity: 0_i128,
                magnitude: 0_u128,
            });
            for (&col, &coeff) in cols.iter().zip(coeffs) {
                let Some(state) = exact.as_mut() else {
                    break;
                };
                let interval = view.col_bounds(col).ok_or(Error::DimensionMismatch)?;
                let Some(&fixed) = interval.lower().as_finite() else {
                    return Err(Error::InvalidBound);
                };
                let term = i128::from(coeff).checked_mul(i128::from(fixed));
                let next = term.and_then(|value| {
                    state
                        .activity
                        .checked_add(value)
                        .map(|sum| (sum, state.magnitude.max(value.unsigned_abs())))
                });
                exact = next.map(|(activity, magnitude)| ExactRow {
                    activity,
                    magnitude,
                });
            }
            return Ok(RowActivity::Constant(exact));
        }
        let scaled = Self::compute_scaled(view, scaling, anchors, row)?;
        Ok(RowActivity::Variable(scaled.activity))
    }

    fn compute_scaled(
        view: WorkingView<'_>,
        scaling: &Scaling,
        anchors: &IndexVec<LpCol, f64>,
        row: LpRow,
    ) -> Result<AnchoredRow, Error> {
        let model = view.model();
        let (cols, coeffs) = model.row(row).ok_or(Error::DimensionMismatch)?;
        let mut out = AnchoredRow {
            activity: 0.0,
            magnitude: 0.0,
        };
        for (&col, &coeff) in cols.iter().zip(coeffs) {
            let term =
                scaling.scale_coeff(row, col, i64_to_f64(coeff))? * *anchors.get_checked(col)?;
            out.activity += term;
            out.magnitude = f64_max(out.magnitude, term.abs());
        }
        Ok(out)
    }

    fn violates_scaled(
        &self,
        interval: &Interval<i64>,
        scaling: &Scaling,
        row: LpRow,
        tol: f64,
    ) -> Result<bool, Error> {
        let lower_hit = match interval.lower().as_finite() {
            Some(&lo) => {
                let side = scaling.scale_row_value(row, i64_to_f64(lo))?;
                let scale = f64_max(side.abs(), self.magnitude);
                (side - self.activity).total_cmp(&(tol * scale)).is_gt()
            }
            None => false,
        };
        let upper_hit = match interval.upper().as_finite() {
            Some(&hi) => {
                let side = scaling.scale_row_value(row, i64_to_f64(hi))?;
                let scale = f64_max(side.abs(), self.magnitude);
                (self.activity - side).total_cmp(&(tol * scale)).is_gt()
            }
            None => false,
        };
        Ok(lower_hit || upper_hit)
    }
}
