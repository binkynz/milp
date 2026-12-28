//! Deterministic power-of-two (dyadic) row and column matrix scaling.
//!
//! Scaling factors are integer exponents `r[i]` per row and `c[j]` per column:
//!
//! ```text
//! A_scaled[i, j] = A[i, j] * 2^(r[i] + c[j])
//! x_scaled[j]    = x[j]    * 2^(-c[j])
//! c_scaled[j]    = c[j]    * 2^(c[j])
//! b_scaled[i]    = b[i]    * 2^(r[i])
//! y_scaled[i]    = y[i]    * 2^(-r[i])
//! ```
//!
//! Because every factor is an exact power of two, floating-point scaling alters only
//! binary exponents with zero mantissa rounding and maps cleanly back to exact values.

mod equilibrate;

use milp_core::domain::Interval;
use milp_core::index::IndexVec;
#[cfg(test)]
use milp_core::util::u64_to_f64;
use milp_exact::dyadic::mul_pow2;

use crate::error::Error;
use crate::model::Model;
use crate::policy::ScalingMode;
use crate::slot::{LpCol, LpRow};

/// Read-only view exposing a [`Model`] together with active column and row bounds for scaling.
pub(crate) trait BoundsView {
    /// Returns the underlying immutable [`Model`].
    fn model(&self) -> &Model;
    /// Returns the active exact interval for `col`.
    fn col_bounds(&self, col: LpCol) -> Option<Interval<i64>>;
    /// Returns the active exact interval for `row`.
    fn row_bounds(&self, row: LpRow) -> Option<Interval<i64>>;
}

impl BoundsView for Model {
    fn model(&self) -> &Model {
        self
    }

    fn col_bounds(&self, col: LpCol) -> Option<Interval<i64>> {
        self.var_bounds(col).copied()
    }

    fn row_bounds(&self, row: LpRow) -> Option<Interval<i64>> {
        self.row_bound(row).copied()
    }
}

/// Default maximum absolute power-of-two exponent allowed per row or column.
pub(crate) const DEFAULT_MAX_EXP: u32 = 30;

/// Default maximum number of alternating row/column equilibration passes.
pub(crate) const DEFAULT_MAX_PASSES: u32 = 16;

/// Dyadic row and column scaling exponents for a linear program.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Scaling {
    row_exps: IndexVec<LpRow, i32>,
    col_exps: IndexVec<LpCol, i32>,
    limit: i32,
}

impl Scaling {
    /// Creates an identity scaling (all exponents `0`) for `row_count` by `var_count`.
    #[must_use]
    pub(crate) fn identity(row_count: usize, var_count: usize) -> Scaling {
        let mut row_exps = IndexVec::with_capacity(row_count);
        row_exps.fill(row_count, 0);
        let mut col_exps = IndexVec::with_capacity(var_count);
        col_exps.fill(var_count, 0);
        Scaling {
            row_exps,
            col_exps,
            limit: 0,
        }
    }

    /// Computes scaling exponents once for `view` according to `mode`.
    #[must_use]
    pub(crate) fn compute(view: &impl BoundsView, mode: ScalingMode) -> Scaling {
        match mode {
            ScalingMode::Off => {
                let model = view.model();
                Scaling::identity(model.row_count(), model.var_count())
            }
            ScalingMode::Equilibrate => {
                Scaling::equilibrate(view, DEFAULT_MAX_EXP, DEFAULT_MAX_PASSES)
            }
        }
    }

    /// Returns `true` when every row and column exponent is zero.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn is_identity(&self) -> bool {
        self.row_exps.as_slice().iter().all(|&exp| exp == 0)
            && self.col_exps.as_slice().iter().all(|&exp| exp == 0)
    }

    /// Returns the number of columns covered by this scaling.
    #[must_use]
    pub(crate) fn var_count(&self) -> usize {
        self.col_exps.len()
    }

    /// Returns the configured maximum absolute exponent magnitude.
    #[cfg(test)]
    #[must_use]
    pub(crate) const fn max_exp(&self) -> i32 {
        self.limit
    }

    /// Returns the checked exponent for `row`.
    pub(crate) fn row_exp(&self, row: LpRow) -> Result<i32, Error> {
        self.row_exps
            .get(row)
            .copied()
            .ok_or(Error::DimensionMismatch)
    }

    /// Returns the checked exponent for `col`.
    pub(crate) fn col_exp(&self, col: LpCol) -> Result<i32, Error> {
        self.col_exps
            .get(col)
            .copied()
            .ok_or(Error::DimensionMismatch)
    }

    /// Scales matrix coefficient `A[row, col]` by `2^(r[row] + c[col])`.
    pub(crate) fn scale_coeff(&self, row: LpRow, col: LpCol, value: f64) -> Result<f64, Error> {
        let exp = self.row_exp(row)?.saturating_add(self.col_exp(col)?);
        Ok(mul_pow2(value, exp))
    }

    /// Scales objective coefficient `c[col]` by `2^(c[col])`.
    pub(crate) fn scale_obj(&self, col: LpCol, value: f64) -> Result<f64, Error> {
        Ok(mul_pow2(value, self.col_exp(col)?))
    }

    /// Maps an original primal coordinate `x[col]` to scaled space `x[col] * 2^(-c[col])`.
    pub(crate) fn scale_primal(&self, col: LpCol, value: f64) -> Result<f64, Error> {
        Ok(mul_pow2(value, self.col_exp(col)?.saturating_neg()))
    }

    /// Maps a scaled primal coordinate back to original space `x_scaled * 2^(c[col])`.
    pub(crate) fn unscale_primal(&self, col: LpCol, value: f64) -> Result<f64, Error> {
        Ok(mul_pow2(value, self.col_exp(col)?))
    }

    /// Maps an original dual multiplier `y[row]` to scaled space `y[row] * 2^(-r[row])`.
    pub(crate) fn scale_dual(&self, row: LpRow, value: f64) -> Result<f64, Error> {
        Ok(mul_pow2(value, self.row_exp(row)?.saturating_neg()))
    }

    /// Maps a scaled dual multiplier back to original space `y_scaled * 2^(r[row])`.
    pub(crate) fn unscale_dual(&self, row: LpRow, value: f64) -> Result<f64, Error> {
        Ok(mul_pow2(value, self.row_exp(row)?))
    }

    /// Maps an original row activity or bound `b[row]` to scaled space `b[row] * 2^(r[row])`.
    pub(crate) fn scale_row_value(&self, row: LpRow, value: f64) -> Result<f64, Error> {
        Ok(mul_pow2(value, self.row_exp(row)?))
    }

    /// Maps a scaled row activity or bound back to original space `b_scaled * 2^(-r[row])`.
    pub(crate) fn unscale_row_value(&self, row: LpRow, value: f64) -> Result<f64, Error> {
        Ok(mul_pow2(value, self.row_exp(row)?.saturating_neg()))
    }

    /// Computes `max |scaled A[i,j]| / min |scaled A[i,j]|` across nonzero entries.
    #[cfg(test)]
    pub(crate) fn max_spread(&self, model: &Model) -> Result<f64, Error> {
        let mut min_abs: Option<f64> = None;
        let mut max_abs: Option<f64> = None;

        for (row, &r_exp) in self.row_exps.iter() {
            let Some((cols, coeffs)) = model.row(row) else {
                continue;
            };
            for (&col, &coeff) in cols.iter().zip(coeffs) {
                if coeff == 0 {
                    continue;
                }
                let mag = u64_to_f64(coeff.unsigned_abs());
                let scaled = mul_pow2(mag, r_exp.saturating_add(self.col_exp(col)?)).abs();
                min_abs = Some(min_abs.map_or(scaled, |cur| {
                    if scaled.total_cmp(&cur).is_lt() {
                        scaled
                    } else {
                        cur
                    }
                }));
                max_abs = Some(max_abs.map_or(scaled, |cur| {
                    if scaled.total_cmp(&cur).is_gt() {
                        scaled
                    } else {
                        cur
                    }
                }));
            }
        }

        Ok(match (min_abs, max_abs) {
            (Some(lo), Some(hi)) if lo.total_cmp(&0.0).is_gt() => hi / lo,
            _ => 1.0,
        })
    }
}

#[cfg(test)]
mod tests;
