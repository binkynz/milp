//! Deterministic power-of-two (dyadic) row and column matrix scaling.
//!
//! Scaling factors are integer exponents `r[i]` per row and `c[j]` per variable:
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

use milp_core::index::IndexVec;
use milp_core::util::u64_to_f64;

use crate::model::Model;
use crate::policy::ScalingMode;
use crate::slot::{Row, Var};

/// Default maximum absolute power-of-two exponent allowed per row or column.
pub const DEFAULT_MAX_EXP: i32 = 30;

/// Default maximum number of alternating row/column equilibration passes.
pub const DEFAULT_MAX_PASSES: u32 = 8;

/// Dyadic row and column scaling exponents for a linear program.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Scaling {
    row_exps: IndexVec<Row, i32>,
    col_exps: IndexVec<Var, i32>,
    limit: i32,
}

impl Scaling {
    /// Creates an identity scaling (all exponents `0`) for `row_count` by `var_count`.
    #[must_use]
    pub fn identity(row_count: usize, var_count: usize) -> Scaling {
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

    /// Computes scaling exponents according to `mode`.
    #[must_use]
    pub fn compute(model: &Model, mode: ScalingMode) -> Scaling {
        match mode {
            ScalingMode::Off => Scaling::identity(model.row_count(), model.var_count()),
            ScalingMode::Equilibrate => {
                Scaling::equilibrate(model, DEFAULT_MAX_EXP, DEFAULT_MAX_PASSES)
            }
        }
    }

    /// Returns `true` when every row and column exponent is zero.
    #[must_use]
    pub fn is_identity(&self) -> bool {
        self.row_exps.as_slice().iter().all(|&exp| exp == 0)
            && self.col_exps.as_slice().iter().all(|&exp| exp == 0)
    }

    /// Returns the number of rows covered by this scaling.
    #[must_use]
    pub fn row_count(&self) -> usize {
        self.row_exps.len()
    }

    /// Returns the number of variables covered by this scaling.
    #[must_use]
    pub fn var_count(&self) -> usize {
        self.col_exps.len()
    }

    /// Returns the configured maximum absolute exponent magnitude.
    #[must_use]
    pub const fn max_exp(&self) -> i32 {
        self.limit
    }

    /// Returns the row exponent table keyed by [`Row`].
    #[must_use]
    pub const fn row_exponents(&self) -> &IndexVec<Row, i32> {
        &self.row_exps
    }

    /// Returns the column exponent table keyed by [`Var`].
    #[must_use]
    pub const fn col_exponents(&self) -> &IndexVec<Var, i32> {
        &self.col_exps
    }

    /// Returns the exponent for `row` (`0` if out of bounds).
    #[must_use]
    pub fn row_exp(&self, row: Row) -> i32 {
        self.row_exps.get(row).copied().unwrap_or(0)
    }

    /// Returns the exponent for `var` (`0` if out of bounds).
    #[must_use]
    pub fn col_exp(&self, var: Var) -> i32 {
        self.col_exps.get(var).copied().unwrap_or(0)
    }

    /// Scales matrix coefficient `A[row, var]` by `2^(r[row] + c[var])`.
    #[must_use]
    pub fn scale_coeff(&self, row: Row, var: Var, value: f64) -> f64 {
        let exp = self.row_exp(row).saturating_add(self.col_exp(var));
        mul_pow2(value, exp)
    }

    /// Scales objective coefficient `c[var]` by `2^(c[var])`.
    #[must_use]
    pub fn scale_obj(&self, var: Var, value: f64) -> f64 {
        mul_pow2(value, self.col_exp(var))
    }

    /// Maps an original primal coordinate `x[var]` to scaled space `x[var] * 2^(-c[var])`.
    #[must_use]
    pub fn scale_primal(&self, var: Var, value: f64) -> f64 {
        mul_pow2(value, self.col_exp(var).saturating_neg())
    }

    /// Maps a scaled primal coordinate back to original space `x_scaled * 2^(c[var])`.
    #[must_use]
    pub fn unscale_primal(&self, var: Var, value: f64) -> f64 {
        mul_pow2(value, self.col_exp(var))
    }

    /// Maps an original dual multiplier `y[row]` to scaled space `y[row] * 2^(-r[row])`.
    #[must_use]
    pub fn scale_dual(&self, row: Row, value: f64) -> f64 {
        mul_pow2(value, self.row_exp(row).saturating_neg())
    }

    /// Maps a scaled dual multiplier back to original space `y_scaled * 2^(r[row])`.
    #[must_use]
    pub fn unscale_dual(&self, row: Row, value: f64) -> f64 {
        mul_pow2(value, self.row_exp(row))
    }

    /// Maps an original row activity or bound `b[row]` to scaled space `b[row] * 2^(r[row])`.
    #[must_use]
    pub fn scale_row_value(&self, row: Row, value: f64) -> f64 {
        mul_pow2(value, self.row_exp(row))
    }

    /// Maps a scaled row activity or bound back to original space `b_scaled * 2^(-r[row])`.
    #[must_use]
    pub fn unscale_row_value(&self, row: Row, value: f64) -> f64 {
        mul_pow2(value, self.row_exp(row).saturating_neg())
    }

    /// Computes `max |scaled A[i,j]| / min |scaled A[i,j]|` across nonzero entries
    /// using [`f64::total_cmp`] (`1.0` when the matrix has no nonzeros).
    #[must_use]
    pub fn max_spread(&self, model: &Model) -> f64 {
        let mut min_abs: Option<f64> = None;
        let mut max_abs: Option<f64> = None;

        for (row_idx, vars, coeffs) in model.by_row().all_lines() {
            let Ok(row_u32) = u32::try_from(row_idx) else {
                break;
            };
            let row = Row::new(row_u32);
            for (&var, &coeff) in vars.iter().zip(coeffs) {
                if coeff == 0 {
                    continue;
                }
                let mag = u64_to_f64(coeff.unsigned_abs());
                let scaled = self.scale_coeff(row, var, mag).abs();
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

        match (min_abs, max_abs) {
            (Some(lo), Some(hi)) if lo.total_cmp(&0.0).is_gt() => hi / lo,
            _ => 1.0,
        }
    }
}

/// Exact integer binary logarithm `floor(log2(mag))` for nonzero `u64`.
#[must_use]
pub const fn floor_log2_u64(mag: u64) -> Option<i32> {
    if mag == 0 {
        return None;
    }
    let mut x = mag;
    let mut exp = 0_i32;
    if x >= (1_u64 << 32) {
        x >>= 32;
        exp += 32;
    }
    if x >= (1_u64 << 16) {
        x >>= 16;
        exp += 16;
    }
    if x >= (1_u64 << 8) {
        x >>= 8;
        exp += 8;
    }
    if x >= (1_u64 << 4) {
        x >>= 4;
        exp += 4;
    }
    if x >= (1_u64 << 2) {
        x >>= 2;
        exp += 2;
    }
    if x >= 2 {
        exp += 1;
    }
    Some(exp)
}

fn normal_pow2(exp: i32) -> f64 {
    let biased = if exp >= 0 {
        1_023_u64.saturating_add(u64::from(exp.unsigned_abs()))
    } else {
        1_023_u64.saturating_sub(u64::from(exp.unsigned_abs()))
    };
    f64::from_bits(biased << 52)
}

/// Multiplies `value` by exact power of two `2^exp` via IEEE 754 exponent construction.
#[must_use]
pub fn mul_pow2(value: f64, mut exp: i32) -> f64 {
    if exp == 0 || !value.is_finite() || (value.to_bits() << 1) == 0 {
        return value;
    }
    let mut out = value;
    while exp > 1_023 {
        out *= normal_pow2(1_023);
        exp -= 1_023;
    }
    while exp < -1_022 {
        out *= normal_pow2(-1_022);
        exp += 1_022;
    }
    out * normal_pow2(exp)
}

#[cfg(test)]
mod tests;
