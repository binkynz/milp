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

/// Consecutive non-improving rounds tolerated before halting equilibration early.
const CONVERGENCE_PATIENCE: u32 = 3;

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

    const fn target(self, blend: BlendMode, limit: i32) -> i32 {
        let geo = self.center().saturating_neg();
        let raw = match blend {
            BlendMode::RuizGeo => {
                let ruiz = self.hi.saturating_neg();
                geo.saturating_add(ruiz).div_euclid(2)
            }
            BlendMode::Geometric => geo,
        };
        if raw > limit {
            limit
        } else if raw < -limit {
            -limit
        } else {
            raw
        }
    }

    const fn step_toward(self, current: i32, limit: i32, kind: PassKind) -> i32 {
        let target = self.target(kind.blend, limit);
        if matches!(kind.step, StepMode::Snap) {
            return target;
        }
        // Damped update rounded conservatively toward zero.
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

    fn fold_range(&mut self, other: ExpRange) {
        let min_bound = self.lo.saturating_sub(2);
        let max_bound = self.hi.saturating_add(2);
        let lo = other.lo.clamp(min_bound, max_bound);
        let hi = other.hi.clamp(min_bound, max_bound);
        self.lo = self.lo.min(lo);
        self.hi = self.hi.max(hi);
    }
}

fn widen_interval_mag(range: &mut Option<ExpRange>, interval: Interval<i64>) {
    if let Some(v) = interval
        .lower()
        .as_finite()
        .copied()
        .and_then(floor_log2_i64)
    {
        ExpRange::widen(range, v);
    }
    if let Some(v) = interval
        .upper()
        .as_finite()
        .copied()
        .and_then(floor_log2_i64)
    {
        ExpRange::widen(range, v);
    }
}

/// Phase blending mode between Ruiz infinity-norm and geometric midpoint scaling.
#[derive(Clone, Copy, Debug)]
enum BlendMode {
    RuizGeo,
    Geometric,
}

/// Update step mode controlling damping versus snapping directly to the target exponent.
#[derive(Clone, Copy, Debug)]
enum StepMode {
    Damped,
    Snap,
}

/// Phase descriptor controlling Ruiz/geometric blending and final snapping.
#[derive(Clone, Copy, Debug)]
struct PassKind {
    blend: BlendMode,
    step: StepMode,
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

    fn update_row_exps(&mut self, view: &impl BoundsView, kind: PassKind) -> bool {
        let model = view.model();
        let mut changed = false;
        for (row, exp_slot) in self.row_exps.iter_mut() {
            let Some((cols, coeffs)) = model.row(row) else {
                continue;
            };
            let mut mat_range: Option<ExpRange> = None;
            for (&col, &coeff) in cols.iter().zip(coeffs) {
                if let Some(mag) = floor_log2_i64(coeff)
                    && let Some(&c_exp) = self.col_exps.get(col)
                {
                    ExpRange::widen(&mut mat_range, mag.saturating_add(c_exp));
                }
            }
            if let Some(mut mat) = mat_range {
                if let Some(interval) = view.row_bounds(row) {
                    // Fold RHS magnitude weakly so huge bounds do not overwhelm matrix entries.
                    let mut rhs_range: Option<ExpRange> = None;
                    widen_interval_mag(&mut rhs_range, interval);
                    if let Some(rhs) = rhs_range {
                        mat.fold_range(rhs);
                    }
                }
                let next = mat.step_toward(*exp_slot, self.limit, kind);
                if *exp_slot != next {
                    *exp_slot = next;
                    changed = true;
                }
            }
        }
        changed
    }

    fn update_col_exps(
        &mut self,
        view: &impl BoundsView,
        col_ranges: &mut IndexVec<LpCol, Option<ExpRange>>,
        kind: PassKind,
    ) -> bool {
        let model = view.model();
        col_ranges.fill(model.var_count(), None);
        for (row, &r_exp) in self.row_exps.iter() {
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
        let mut changed = false;
        for (col, exp_slot) in self.col_exps.iter_mut() {
            let Some(mut mat) = col_ranges.get(col).copied().flatten() else {
                continue;
            };
            // Fold objective cost and finite variable bound magnitudes weakly into column range.
            if let Some(cost_mag) = model.obj_coeff(col).and_then(floor_log2_i64) {
                mat.fold_range(ExpRange {
                    lo: cost_mag,
                    hi: cost_mag,
                });
            }
            if let Some(interval) = view.col_bounds(col) {
                let mut bnd_range: Option<ExpRange> = None;
                widen_interval_mag(&mut bnd_range, interval);
                if let Some(bnd) = bnd_range {
                    // Primal scales inversely to column exponent (`x' = x * 2^-c`).
                    mat.fold_range(ExpRange {
                        lo: bnd.hi.saturating_neg(),
                        hi: bnd.lo.saturating_neg(),
                    });
                }
            }
            let next = mat.step_toward(*exp_slot, self.limit, kind);
            if *exp_slot != next {
                *exp_slot = next;
                changed = true;
            }
        }
        changed
    }

    /// Computes bounded alternating row/column damped Ruiz/geometric dyadic equilibration
    /// exponents, incorporating matrix nonzeros, row sides `b`, objective costs `c`, and
    /// finite column bounds.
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
        let mut best = scaling.clone();
        let mut best_spread = scaling.log2_spread(model);
        let mut stalled = 0_u32;

        for pass in 0..max_passes {
            if pass > 0 && scaling.log2_spread(model) <= 1 {
                break;
            }
            let kind = PassKind {
                blend: if pass < 2 && best_spread > 2 {
                    BlendMode::RuizGeo
                } else {
                    BlendMode::Geometric
                },
                step: if pass + 1 == max_passes {
                    StepMode::Snap
                } else {
                    StepMode::Damped
                },
            };
            let row_changed = scaling.update_row_exps(view, kind);
            let col_changed = scaling.update_col_exps(view, &mut col_ranges, kind);
            if !row_changed && !col_changed {
                break;
            }
            let spread = scaling.log2_spread(model);
            if spread < best_spread {
                best_spread = spread;
                best = scaling.clone();
                stalled = 0;
            } else {
                stalled = stalled.saturating_add(1);
                if stalled >= CONVERGENCE_PATIENCE {
                    break;
                }
            }
        }

        if best_spread < scaling.log2_spread(model) {
            scaling = best;
        }
        scaling
    }
}
