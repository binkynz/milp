//! Scaled standard-form conversion for the interior-point solver.
//!
//! Rewrites a [`Model`] as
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
use milp_exact::Dyadic;
use milp_exact::dyadic::mul_pow2;

use super::BarrierPoint;
use crate::error::Error;
use crate::model::Model;
use crate::policy::SimplexPolicy;
use crate::scale::Scaling;
use crate::slot::{self, Row, Var};
use crate::vector::Table;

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
    Shifted(Var),
    /// Subtracts from the variable's anchor.
    Mirrored(Var),
    /// Row slack.
    Slack,
}

/// Result of converting a model to standard form.
#[derive(Clone, Debug)]
pub(crate) enum Conversion {
    /// Usable standard form.
    Ready(Box<StandardForm>),
    /// A row whose entries are all fixed violates its bounds.
    Infeasible,
}

/// Scaled standard-form program together with the map back to the original model.
#[derive(Clone, Debug)]
pub(crate) struct StandardForm {
    matrix: Matrix<StdRow, StdCol, f64>,
    rhs: IndexVec<StdRow, f64>,
    costs: IndexVec<StdCol, f64>,
    caps: IndexVec<StdCap, Cap>,
    sources: IndexVec<StdCol, ColSource>,
    rows: IndexVec<StdRow, Row>,
    anchors: IndexVec<Var, f64>,
    offset: f64,
    scaling: Scaling,
    primal_exp: i32,
    cost_exp: i32,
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

impl StandardForm {
    /// Converts `model` under the scaling mode selected by `policy`.
    ///
    /// A row without free entries is infeasible when its relative violation exceeds the
    /// primal tolerance of `policy`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::CapacityExceeded`] when the converted dimensions exceed `u32::MAX`,
    /// or [`Error::DimensionMismatch`] on inconsistent model tables.
    pub(crate) fn convert(model: &Model, policy: &SimplexPolicy) -> Result<Conversion, Error> {
        let scaling = Scaling::compute(model, policy.scaling());
        let primal_tol = policy.primal_tol().get();
        let mut anchors: IndexVec<Var, f64> = IndexVec::with_capacity(model.var_count());
        for (var, interval) in model.bounds().iter() {
            let anchor = match (interval.lower(), interval.upper()) {
                (&Endpoint::Finite(lo), _) => i64_to_f64(lo),
                (Endpoint::Unbounded, &Endpoint::Finite(hi)) => i64_to_f64(hi),
                (Endpoint::Unbounded, Endpoint::Unbounded) => 0.0,
            };
            let _ = anchors.push(scaling.scale_primal(var, anchor))?;
        }

        let mut rows: IndexVec<StdRow, Row> = IndexVec::new();
        let mut row_slots: IndexVec<Row, Option<StdRow>> =
            IndexVec::with_capacity(model.row_count());
        let mut rhs: IndexVec<StdRow, f64> = IndexVec::new();
        for (row, interval) in model.row_bounds().iter() {
            let side = match (interval.lower(), interval.upper()) {
                (&Endpoint::Finite(side), _) | (Endpoint::Unbounded, &Endpoint::Finite(side)) => {
                    side
                }
                (Endpoint::Unbounded, Endpoint::Unbounded) => {
                    let _ = row_slots.push(None)?;
                    continue;
                }
            };
            let anchored = AnchoredRow::compute(model, &scaling, &anchors, row)?;
            if anchored.is_constant {
                if anchored.violates(interval, &scaling, row, primal_tol) {
                    return Ok(Conversion::Infeasible);
                }
                let _ = row_slots.push(None)?;
                continue;
            }
            let slot = rows.push(row)?;
            let _ = row_slots.push(Some(slot))?;
            let _ = rhs.push(scaling.scale_row_value(row, i64_to_f64(side)) - anchored.activity)?;
        }

        let sink = Self::collect_columns(model, &scaling, &rows, &row_slots)?;
        let mut offset = 0.0;
        for (var, &anchor) in anchors.iter() {
            offset += Self::scaled_cost(model, &scaling, var)? * anchor;
        }
        let form = StandardForm {
            matrix: Matrix::from_columns(sink.columns)?,
            rhs,
            costs: sink.costs,
            caps: IndexVec::new(),
            sources: sink.sources,
            rows,
            anchors,
            offset,
            scaling,
            primal_exp: 0,
            cost_exp: 0,
        };
        Ok(Conversion::Ready(Box::new(form.normalized(&sink.upper)?)))
    }

    fn scaled_cost(model: &Model, scaling: &Scaling, var: Var) -> Result<f64, Error> {
        let cost = model.min_obj_coeff(var).ok_or(Error::InvalidCoefficient)?;
        Ok(scaling.scale_obj(var, i64_to_f64(cost)))
    }

    fn collect_columns(
        model: &Model,
        scaling: &Scaling,
        rows: &IndexVec<StdRow, Row>,
        row_slots: &IndexVec<Row, Option<StdRow>>,
    ) -> Result<ColumnSink, Error> {
        let row_count = slot::checked_len("barrier.rows", rows.len())?;
        let mut sink = ColumnSink {
            columns: Lines::new(row_count),
            costs: IndexVec::new(),
            upper: IndexVec::new(),
            sources: IndexVec::new(),
        };
        let mut entries: Vec<(StdRow, f64)> = Vec::new();
        for (var, interval) in model.bounds().iter() {
            if interval.is_fixed() {
                continue;
            }
            entries.clear();
            let (col_rows, coeffs) = model.col(var).ok_or(Error::DimensionMismatch)?;
            for (&row, &coeff) in col_rows.iter().zip(coeffs) {
                if let Some(slot) = row_slots.at(row)? {
                    entries.push((slot, scaling.scale_coeff(row, var, i64_to_f64(coeff))));
                }
            }
            let cost = Self::scaled_cost(model, scaling, var)?;
            match (interval.lower(), interval.upper()) {
                (&Endpoint::Finite(lo), &Endpoint::Finite(hi)) => {
                    let width = scaling.scale_primal(var, u64_to_f64(hi.abs_diff(lo)));
                    sink.push(&entries, cost, Some(width), ColSource::Shifted(var))?;
                }
                (Endpoint::Finite(_), Endpoint::Unbounded) => {
                    sink.push(&entries, cost, None, ColSource::Shifted(var))?;
                }
                (Endpoint::Unbounded, Endpoint::Finite(_)) => {
                    sink.push(&entries, cost, None, ColSource::Mirrored(var))?;
                }
                (Endpoint::Unbounded, Endpoint::Unbounded) => {
                    sink.push(&entries, cost, None, ColSource::Shifted(var))?;
                    sink.push(&entries, cost, None, ColSource::Mirrored(var))?;
                }
            }
        }
        for (slot, &row) in rows.iter() {
            let interval = model.row_bound(row).ok_or(Error::DimensionMismatch)?;
            let (coeff, width) = match (interval.lower(), interval.upper()) {
                (&Endpoint::Finite(lo), &Endpoint::Finite(hi)) if lo == hi => continue,
                (&Endpoint::Finite(lo), &Endpoint::Finite(hi)) => {
                    let width = scaling.scale_row_value(row, u64_to_f64(hi.abs_diff(lo)));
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
    fn normalized(mut self, upper: &IndexVec<StdCol, Option<f64>>) -> Result<StandardForm, Error> {
        let rhs_norm = self.rhs.norm_inf();
        let magnitude = if rhs_norm.total_cmp(&0.0).is_gt() {
            rhs_norm
        } else {
            let mut peak = Peak::ZERO;
            for &bound in upper.as_slice().iter().flatten() {
                peak.raise_abs(bound);
            }
            peak.get()
        };
        self.primal_exp = Self::norm_exponent(magnitude);
        self.cost_exp = Self::norm_exponent(self.costs.norm_inf());
        for value in self.rhs.as_mut_slice() {
            *value = mul_pow2(*value, -self.primal_exp);
        }
        for value in self.costs.as_mut_slice() {
            *value = mul_pow2(*value, -self.cost_exp);
        }
        for (col, &cap) in upper.iter() {
            if let Some(bound) = cap {
                let bound = mul_pow2(bound, -self.primal_exp);
                let _ = self.caps.push(Cap { col, bound })?;
            }
        }
        Ok(self)
    }

    /// Returns `e` with `value * 2^-e` in `[1, 2)`, clamped to `[-MAX_NORM_EXP, MAX_NORM_EXP]`,
    /// or `0` for zero and non-finite input.
    fn norm_exponent(value: f64) -> i32 {
        if !value.is_finite() || value.total_cmp(&0.0).is_le() {
            return 0;
        }
        let Some(dyadic) = Dyadic::from_f64(value) else {
            return 0;
        };
        let mantissa = dyadic.mantissa().unsigned_abs();
        let Some(bit_pos) = mantissa.checked_ilog2().and_then(|b| i32::try_from(b).ok()) else {
            return 0;
        };
        dyadic
            .exponent()
            .saturating_add(bit_pos)
            .clamp(-MAX_NORM_EXP, MAX_NORM_EXP)
    }

    /// Returns the scaled constraint matrix.
    pub(crate) const fn matrix(&self) -> &Matrix<StdRow, StdCol, f64> {
        &self.matrix
    }

    /// Returns the normalized right-hand side.
    pub(crate) const fn rhs(&self) -> &IndexVec<StdRow, f64> {
        &self.rhs
    }

    /// Returns the normalized minimization costs.
    pub(crate) const fn costs(&self) -> &IndexVec<StdCol, f64> {
        &self.costs
    }

    /// Returns the finite upper bounds.
    pub(crate) const fn caps(&self) -> &IndexVec<StdCap, Cap> {
        &self.caps
    }

    /// Returns the number of equality rows.
    pub(crate) fn row_count(&self) -> usize {
        self.rhs.len()
    }

    /// Returns the number of nonnegative columns.
    pub(crate) fn col_count(&self) -> usize {
        self.costs.len()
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
        for (row, slot) in out.iter_mut() {
            let (cols, coeffs) = self.matrix.row(row).ok_or(Error::DimensionMismatch)?;
            let mut sum = 0.0;
            for (&col, &coeff) in cols.iter().zip(coeffs) {
                sum += coeff * x.at(col)?;
            }
            *slot = sum;
        }
        Ok(out)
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
        for (col, slot) in out.iter_mut() {
            let (rows, coeffs) = self.matrix.col(col).ok_or(Error::DimensionMismatch)?;
            let mut sum = 0.0;
            for (&row, &coeff) in rows.iter().zip(coeffs) {
                sum += coeff * y.at(row)?;
            }
            *slot = sum;
        }
        Ok(out)
    }

    /// Returns the objective contribution of the variable anchors, in original
    /// minimization units.
    pub(crate) const fn offset(&self) -> f64 {
        self.offset
    }

    /// Maps a normalized objective value back to original minimization units, leaving out
    /// [`StandardForm::offset`].
    pub(crate) fn unscale_objective(&self, value: f64) -> f64 {
        mul_pow2(value, self.primal_exp.saturating_add(self.cost_exp))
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
        model: &Model,
        x: &IndexVec<StdCol, f64>,
        y: &IndexVec<StdRow, f64>,
    ) -> Result<BarrierPoint, Error> {
        if x.len() != self.col_count() || y.len() != self.row_count() {
            return Err(Error::DimensionMismatch);
        }
        let mut primal = self.anchors.clone();
        for (col, &source) in self.sources.iter() {
            let value = mul_pow2(x.at(col)?, self.primal_exp);
            match source {
                ColSource::Shifted(var) => *primal.at_mut(var)? += value,
                ColSource::Mirrored(var) => *primal.at_mut(var)? -= value,
                ColSource::Slack => {}
            }
        }
        for (var, slot) in primal.iter_mut() {
            let interval = model.var_bounds(var).ok_or(Error::DimensionMismatch)?;
            let mut value = self.scaling.unscale_primal(var, *slot);
            if !value.is_finite() {
                return Err(Error::NumericalFailure {
                    stage: "barrier_recover",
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
        let mut dual: IndexVec<Row, f64> = IndexVec::constant(model.row_count(), 0.0);
        for (slot, &row) in self.rows.iter() {
            let scaled = mul_pow2(y.at(slot)?, self.cost_exp);
            *dual.at_mut(row)? = self.scaling.unscale_dual(row, scaled);
        }
        let mut reduced_costs: IndexVec<Var, f64> = IndexVec::with_capacity(model.var_count());
        for var in primal.keys() {
            let cost = model.min_obj_coeff(var).ok_or(Error::InvalidCoefficient)?;
            let (rows, coeffs) = model.col(var).ok_or(Error::DimensionMismatch)?;
            let mut value = i64_to_f64(cost);
            for (&row, &coeff) in rows.iter().zip(coeffs) {
                value -= i64_to_f64(coeff) * dual.at(row)?;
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

/// Activity of one row with every variable at its anchor.
#[derive(Clone, Copy, Debug)]
struct AnchoredRow {
    activity: f64,
    magnitude: f64,
    is_constant: bool,
}

impl AnchoredRow {
    fn compute(
        model: &Model,
        scaling: &Scaling,
        anchors: &IndexVec<Var, f64>,
        row: Row,
    ) -> Result<AnchoredRow, Error> {
        let (vars, coeffs) = model.row(row).ok_or(Error::DimensionMismatch)?;
        let mut out = AnchoredRow {
            activity: 0.0,
            magnitude: 0.0,
            is_constant: true,
        };
        for (&var, &coeff) in vars.iter().zip(coeffs) {
            let term = scaling.scale_coeff(row, var, i64_to_f64(coeff)) * anchors.at(var)?;
            out.activity += term;
            out.magnitude = f64_max(out.magnitude, term.abs());
            let interval = model.var_bounds(var).ok_or(Error::DimensionMismatch)?;
            out.is_constant &= interval.is_fixed();
        }
        Ok(out)
    }

    fn violates(&self, interval: &Interval<i64>, scaling: &Scaling, row: Row, tol: f64) -> bool {
        let excess = |bound: i64, sign: f64| {
            let side = scaling.scale_row_value(row, i64_to_f64(bound));
            let scale = f64_max(side.abs(), self.magnitude);
            (sign * (side - self.activity))
                .total_cmp(&(tol * scale))
                .is_gt()
        };
        interval
            .lower()
            .as_finite()
            .is_some_and(|&lo| excess(lo, 1.0))
            || interval
                .upper()
                .as_finite()
                .is_some_and(|&hi| excess(hi, -1.0))
    }
}
