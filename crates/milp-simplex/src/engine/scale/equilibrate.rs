//! Deterministic damped Ruiz/geometric dyadic equilibration including matrix, RHS, cost,
//! and bound magnitudes.

use milp_core::domain::Interval;
use milp_core::index::IndexVec;
use milp_exact::dyadic::floor_log2_i64;

use super::{BoundsView, Scaling};
use crate::model::Model;
use crate::slot::{LpCol, LpRow};

/// Upper cap preventing extreme exponents from shifting values out of normal IEEE-754 range.
const MAX_ALLOWED_EXP: i32 = 60;

#[derive(Clone, Copy, Debug)]
struct ExpRange {
    lo: i32,
    hi: i32,
}

impl ExpRange {
    fn widen(range: &mut Option<ExpRange>, value: i32) {
        *range = Some(match *range {
            Some(cur) => ExpRange {
                lo: cur.lo.min(value),
                hi: cur.hi.max(value),
            },
            None => ExpRange {
                lo: value,
                hi: value,
            },
        });
    }

    const fn center(self) -> i32 {
        self.lo
            .saturating_add(self.hi)
            .saturating_add(1)
            .div_euclid(2)
    }

    const fn span(self) -> i32 {
        self.hi.saturating_sub(self.lo)
    }

    const fn damp_step(self, current: i32, limit: i32) -> i32 {
        let raw_target = self.center().saturating_neg();
        let target = if raw_target > limit {
            limit
        } else if raw_target < -limit {
            -limit
        } else {
            raw_target
        };
        // Damped geometric midpoint update rounded conservatively toward zero.
        let delta = target.saturating_sub(current);
        let step = if delta.abs() <= 1 { delta } else { delta / 2 };
        let next = current.saturating_add(step);
        if next > limit {
            limit
        } else if next < -limit {
            -limit
        } else {
            next
        }
    }
}

fn widen_interval_mag(range: &mut Option<ExpRange>, interval: Interval<i64>, shift: i32) {
    if let Some(v) = interval
        .lower()
        .as_finite()
        .copied()
        .and_then(floor_log2_i64)
    {
        ExpRange::widen(range, v.saturating_add(shift));
    }
    if let Some(v) = interval
        .upper()
        .as_finite()
        .copied()
        .and_then(floor_log2_i64)
    {
        ExpRange::widen(range, v.saturating_add(shift));
    }
}

impl Scaling {
    fn log2_spread(&self, model: &Model) -> i32 {
        let mut global: Option<ExpRange> = None;
        for (row, &r_exp) in self.row_exps.iter() {
            let Some((cols, coeffs)) = model.row(row) else {
                continue;
            };
            for (&col, &coeff) in cols.iter().zip(coeffs) {
                if let Some(mag) = floor_log2_i64(coeff)
                    && let Some(&c_exp) = self.col_exps.get(col)
                {
                    let scaled_mag = mag.saturating_add(r_exp).saturating_add(c_exp);
                    ExpRange::widen(&mut global, scaled_mag);
                }
            }
        }
        global.map_or(0, ExpRange::span)
    }

    /// Computes bounded alternating row/column damped dyadic equilibration exponents,
    /// incorporating matrix nonzeros, row sides `b`, objective costs `c`, and finite
    /// column bounds.
    #[must_use]
    pub(crate) fn equilibrate(view: &impl BoundsView, max_exp: u32, max_passes: u32) -> Scaling {
        let model = view.model();
        let limit = match i32::try_from(max_exp) {
            Ok(v) => v.min(MAX_ALLOWED_EXP),
            Err(_) => MAX_ALLOWED_EXP,
        };
        let row_count = model.row_count();
        let var_count = model.var_count();
        let mut row_exps: IndexVec<LpRow, i32> = IndexVec::with_capacity(row_count);
        row_exps.fill(row_count, 0);
        let mut col_exps: IndexVec<LpCol, i32> = IndexVec::with_capacity(var_count);
        col_exps.fill(var_count, 0);

        if limit == 0 || max_passes == 0 || model.nnz() == 0 {
            return Scaling {
                row_exps,
                col_exps,
                limit,
            };
        }

        let mut scaling = Scaling {
            row_exps,
            col_exps,
            limit,
        };
        let mut col_ranges: IndexVec<LpCol, Option<ExpRange>> = IndexVec::with_capacity(var_count);

        for pass in 0..max_passes {
            if pass > 0 && scaling.log2_spread(model) <= 1 {
                break;
            }
            let mut changed = false;

            for (row, exp_slot) in scaling.row_exps.iter_mut() {
                let Some((cols, coeffs)) = model.row(row) else {
                    continue;
                };
                let mut mat_range: Option<ExpRange> = None;
                for (&col, &coeff) in cols.iter().zip(coeffs) {
                    if let Some(mag) = floor_log2_i64(coeff)
                        && let Some(&c_exp) = scaling.col_exps.get(col)
                    {
                        ExpRange::widen(&mut mat_range, mag.saturating_add(c_exp));
                    }
                }
                if let Some(interval) = view.row_bounds(row) {
                    // Fold RHS magnitude in weakly so huge bounds do not overwhelm matrix entries.
                    let mut rhs_range: Option<ExpRange> = None;
                    widen_interval_mag(&mut rhs_range, interval, 0);
                    if let (Some(mat), Some(rhs)) = (mat_range, rhs_range) {
                        let blended = ExpRange {
                            lo: mat.lo.min(rhs.lo.clamp(mat.lo - 2, mat.hi + 2)),
                            hi: mat.hi.max(rhs.hi.clamp(mat.lo - 2, mat.hi + 2)),
                        };
                        mat_range = Some(blended);
                    }
                }
                if let Some(bounds) = mat_range {
                    let next = if pass + 1 == max_passes {
                        bounds.center().saturating_neg().clamp(-limit, limit)
                    } else {
                        bounds.damp_step(*exp_slot, limit)
                    };
                    if *exp_slot != next {
                        *exp_slot = next;
                        changed = true;
                    }
                }
            }

            col_ranges.fill(var_count, None);
            for (row, &r_exp) in scaling.row_exps.iter() {
                let Some((cols, coeffs)) = model.row(row) else {
                    continue;
                };
                for (&col, &coeff) in cols.iter().zip(coeffs) {
                    if let Some(mag) = floor_log2_i64(coeff)
                        && let Some(slot) = col_ranges.get_mut(col)
                    {
                        ExpRange::widen(slot, mag.saturating_add(r_exp));
                    }
                }
            }

            for (col, exp_slot) in scaling.col_exps.iter_mut() {
                let Some(mut mat) = col_ranges.get(col).copied().flatten() else {
                    continue;
                };
                // Fold objective cost and finite variable bound magnitudes weakly into column range.
                if let Some(cost_mag) = model.obj_coeff(col).and_then(floor_log2_i64) {
                    let c_clamped = cost_mag.clamp(mat.lo - 2, mat.hi + 2);
                    mat.lo = mat.lo.min(c_clamped);
                    mat.hi = mat.hi.max(c_clamped);
                }
                if let Some(interval) = view.col_bounds(col) {
                    let mut bnd_range: Option<ExpRange> = None;
                    widen_interval_mag(&mut bnd_range, interval, 0);
                    if let Some(bnd) = bnd_range {
                        // Primal scales inversely to column exponent (`x' = x * 2^-c`).
                        let inv_lo = bnd.hi.saturating_neg().clamp(mat.lo - 2, mat.hi + 2);
                        let inv_hi = bnd.lo.saturating_neg().clamp(mat.lo - 2, mat.hi + 2);
                        mat.lo = mat.lo.min(inv_lo);
                        mat.hi = mat.hi.max(inv_hi);
                    }
                }
                let next = if pass + 1 == max_passes {
                    mat.center().saturating_neg().clamp(-limit, limit)
                } else {
                    mat.damp_step(*exp_slot, limit)
                };
                if *exp_slot != next {
                    *exp_slot = next;
                    changed = true;
                }
            }

            if !changed {
                break;
            }
        }

        scaling
    }
}
