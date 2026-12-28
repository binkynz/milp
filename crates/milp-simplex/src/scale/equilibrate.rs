//! Deterministic alternating row/column dyadic equilibration.

use milp_core::index::IndexVec;

use super::{Scaling, floor_log2_u64};
use crate::model::Model;
use crate::slot::{Row, Var};

#[inline]
const fn widen(range: Option<(i32, i32)>, value: i32) -> (i32, i32) {
    match range {
        Some((lo, hi)) => {
            let next_lo = if value < lo { value } else { lo };
            let next_hi = if value > hi { value } else { hi };
            (next_lo, next_hi)
        }
        None => (value, value),
    }
}

#[inline]
const fn center((lo, hi): (i32, i32)) -> i32 {
    lo.saturating_add(hi).saturating_add(1).div_euclid(2)
}

fn log2_spread(model: &Model, row_exp: &IndexVec<Row, i32>, col_exp: &IndexVec<Var, i32>) -> i32 {
    let mut global: Option<(i32, i32)> = None;
    for (row, &r_exp) in row_exp.iter() {
        let Some((vars, coeffs)) = model.row(row) else {
            continue;
        };
        for (&var, &coeff) in vars.iter().zip(coeffs) {
            if let Some(mag) = floor_log2_u64(coeff.unsigned_abs()) {
                let c_exp = col_exp.get(var).copied().unwrap_or(0);
                let scaled_mag = mag.saturating_add(r_exp).saturating_add(c_exp);
                global = Some(widen(global, scaled_mag));
            }
        }
    }
    global.map_or(0, |(lo, hi)| hi.saturating_sub(lo))
}

impl Scaling {
    /// Computes bounded alternating row/column dyadic equilibration exponents.
    ///
    /// Stops early once a full row+column pass changes no exponent or once the
    /// global base-2 magnitude spread is at most `1`.
    #[must_use]
    pub fn equilibrate(model: &Model, max_exp: i32, max_passes: u32) -> Scaling {
        let limit = max_exp.saturating_abs();
        let row_count = model.row_count();
        let var_count = model.var_count();
        let mut row_exps: IndexVec<Row, i32> = IndexVec::with_capacity(row_count);
        row_exps.fill(row_count, 0);
        let mut col_exps: IndexVec<Var, i32> = IndexVec::with_capacity(var_count);
        col_exps.fill(var_count, 0);

        if limit == 0 || max_passes == 0 || model.nnz() == 0 {
            return Scaling {
                row_exps,
                col_exps,
                limit,
            };
        }

        let mut col_ranges: IndexVec<Var, Option<(i32, i32)>> = IndexVec::with_capacity(var_count);

        for _ in 0..max_passes {
            if log2_spread(model, &row_exps, &col_exps) <= 1 {
                break;
            }
            let mut changed = false;

            for (row, exp_slot) in row_exps.iter_mut() {
                let Some((vars, coeffs)) = model.row(row) else {
                    continue;
                };
                let mut range: Option<(i32, i32)> = None;
                for (&var, &coeff) in vars.iter().zip(coeffs) {
                    if let Some(mag) = floor_log2_u64(coeff.unsigned_abs()) {
                        let c_exp = col_exps.get(var).copied().unwrap_or(0);
                        range = Some(widen(range, mag.saturating_add(c_exp)));
                    }
                }
                if let Some(bounds) = range {
                    let next = center(bounds).saturating_neg().clamp(-limit, limit);
                    if *exp_slot != next {
                        *exp_slot = next;
                        changed = true;
                    }
                }
            }

            col_ranges.fill(var_count, None);
            for (row, &r_exp) in row_exps.iter() {
                let Some((vars, coeffs)) = model.row(row) else {
                    continue;
                };
                for (&var, &coeff) in vars.iter().zip(coeffs) {
                    if let Some(mag) = floor_log2_u64(coeff.unsigned_abs())
                        && let Some(slot) = col_ranges.get_mut(var)
                    {
                        *slot = Some(widen(*slot, mag.saturating_add(r_exp)));
                    }
                }
            }

            for (var, exp_slot) in col_exps.iter_mut() {
                if let Some(bounds) = col_ranges.get(var).copied().flatten() {
                    let next = center(bounds).saturating_neg().clamp(-limit, limit);
                    if *exp_slot != next {
                        *exp_slot = next;
                        changed = true;
                    }
                }
            }

            if !changed {
                break;
            }
        }

        Scaling {
            row_exps,
            col_exps,
            limit,
        }
    }
}
