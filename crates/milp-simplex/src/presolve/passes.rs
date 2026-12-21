//! Exact integer GCD, fixing, singleton, and continuous activity propagation presolve passes.
//!
//! # References
//!
//! - Erling D. Andersen, Knud D. Andersen (1995). Presolving in linear programming. Mathematical Programming 71(2):221-245.
//! - Tobias Achterberg, Robert E. Bixby, Zonghao Gu, Edward Rothberg, Dieter Weninger (2020). Presolve reductions in mixed integer programming. INFORMS Journal on Computing 32(2):473-506.

use milp_exact::integer;

use crate::model::{column, term};
use crate::presolve::{self, working};

mod rows;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum FixOutcome {
    Applied,
    Skipped,
}

#[derive(Clone, Copy)]
struct RowBoundShift {
    r_idx: usize,
    lower: Option<i64>,
    upper: Option<i64>,
}

impl working::Working {
    pub(super) fn reduce_row_gcds(&mut self) -> u64 {
        let mut scanned = 0_u64;
        for row in &mut self.rows {
            if !row.status.is_alive() || row.entries.is_empty() {
                continue;
            }
            scanned = scanned.saturating_add(u64::try_from(row.entries.len()).unwrap_or(u64::MAX));
            let mut g = 0_u64;
            for &(_, coeff) in &row.entries {
                g = integer::gcd_u64(g, coeff.unsigned_abs());
                if g == 1 {
                    break;
                }
            }
            if g <= 1 {
                continue;
            }
            let g_i128 = i128::from(g);
            if row.lower.is_some_and(|lo| i128::from(lo) % g_i128 != 0)
                || row.upper.is_some_and(|hi| i128::from(hi) % g_i128 != 0)
            {
                continue;
            }
            let mut divided = Vec::with_capacity(row.entries.len());
            let mut ok = true;
            for &(col, coeff) in &row.entries {
                if let Ok(q) = i64::try_from(i128::from(coeff) / g_i128) {
                    divided.push((col, q));
                } else {
                    ok = false;
                    break;
                }
            }
            if !ok {
                continue;
            }
            let new_lo = match row.lower {
                Some(lo) => {
                    let Ok(q) = i64::try_from(i128::from(lo) / g_i128) else {
                        continue;
                    };
                    Some(q)
                }
                None => None,
            };
            let new_hi = match row.upper {
                Some(hi) => {
                    let Ok(q) = i64::try_from(i128::from(hi) / g_i128) else {
                        continue;
                    };
                    Some(q)
                }
                None => None,
            };
            row.lower = new_lo;
            row.upper = new_hi;
            row.entries = divided;
            self.stats.scaling.gcd_scaled_rows =
                self.stats.scaling.gcd_scaled_rows.saturating_add(1);
        }
        scanned
    }

    pub(super) fn reduce_objective_gcd(&mut self) -> u64 {
        let mut scanned = 0_u64;
        let num_objs = self.num_objectives();
        for obj_idx in 0..num_objs {
            scanned = scanned.saturating_add(u64::try_from(self.cols.len()).unwrap_or(u64::MAX));
            let mut g = 0_u128;
            for (c_idx, col) in self.cols.iter().enumerate() {
                if !col.status.is_alive() {
                    continue;
                }
                let cost = self.col_cost(obj_idx, c_idx);
                if cost != 0 {
                    g = integer::gcd_u128(g, cost.unsigned_abs());
                    if g == 1 {
                        break;
                    }
                }
            }
            if g <= 1 {
                continue;
            }
            let Ok(g_i128) = i128::try_from(g) else {
                continue;
            };
            let coeff_limit = i128::from(term::Coefficient::LIMIT);
            let all_fit = self.cols.iter().enumerate().all(|(c_idx, c)| {
                !c.status.is_alive() || {
                    let q = self.col_cost(obj_idx, c_idx) / g_i128;
                    q.abs() <= coeff_limit
                }
            });
            if !all_fit {
                continue;
            }
            for c_idx in 0..self.cols.len() {
                let alive = self.cols.get(c_idx).is_some_and(|c| c.status.is_alive());
                let cost = self.col_cost(obj_idx, c_idx);
                if alive && cost != 0 {
                    self.set_col_cost(obj_idx, c_idx, cost / g_i128);
                }
            }
            if obj_idx == 0 {
                self.obj_gcd = g_i128;
                self.stats.scaling.objective_gcd = g_i128;
            } else if let Some(slot) = self.extra_gcds.get_mut(obj_idx - 1) {
                *slot = g_i128;
            }
        }
        scanned
    }

    pub(super) fn fix_initially_fixed_vars(&mut self) -> (working::WorkingStatus, u64) {
        let mut scanned = 0_u64;
        for c_slot in 0..self.cols.len() {
            scanned = scanned.saturating_add(1);
            let Some(col) = self.cols.get(c_slot).copied() else {
                continue;
            };
            if !col.status.is_alive()
                || col.steering.lower.is_steering()
                || col.steering.upper.is_steering()
                || col.lower != col.upper
            {
                continue;
            }
            let Ok(c_u32) = u32::try_from(c_slot) else {
                continue;
            };
            if self.try_fix_var(c_u32, col.lower, None) == FixOutcome::Skipped {
                self.pending_fixes = working::PendingFixes::Needed;
            }
        }
        (working::WorkingStatus::Ready, scanned)
    }

    pub(super) fn try_fix_var(
        &mut self,
        c_slot: u32,
        val: i64,
        partner: Option<u32>,
    ) -> FixOutcome {
        let Some(col) = self.cols.get(c_slot as usize).copied() else {
            return FixOutcome::Skipped;
        };
        if !col.status.is_alive() {
            return FixOutcome::Skipped;
        }
        let outcome = self.try_fix_var_inner(c_slot, col, val, partner);
        if outcome == FixOutcome::Skipped
            && !col.steering.lower.is_steering()
            && !col.steering.upper.is_steering()
            && col.lower == col.upper
        {
            self.pending_fixes = working::PendingFixes::Needed;
        }
        outcome
    }

    fn try_fix_var_inner(
        &mut self,
        c_slot: u32,
        col: working::ColState,
        val: i64,
        partner: Option<u32>,
    ) -> FixOutcome {
        if (!col.steering.lower.is_steering() && val < col.lower)
            || (!col.steering.upper.is_steering() && val > col.upper)
        {
            return FixOutcome::Skipped;
        }
        let Some(new_offset) = col
            .cost
            .checked_mul(i128::from(val))
            .and_then(|term| self.obj_offset.checked_add(term))
        else {
            return FixOutcome::Skipped;
        };
        let mut new_extra_offsets = Vec::with_capacity(self.extra_offsets.len());
        for (extra_idx, &offset) in self.extra_offsets.iter().enumerate() {
            let cost = self.col_cost(extra_idx + 1, c_slot as usize);
            let Some(next) = cost
                .checked_mul(i128::from(val))
                .and_then(|term| offset.checked_add(term))
            else {
                return FixOutcome::Skipped;
            };
            new_extra_offsets.push(next);
        }

        let Some(row_list) = self.col_rows.get(c_slot as usize).cloned() else {
            return FixOutcome::Skipped;
        };
        let mut updates: Vec<RowBoundShift> = Vec::new();
        for r_slot in row_list {
            let Some(row) = self.rows.get(r_slot as usize) else {
                continue;
            };
            if !row.status.is_alive() {
                continue;
            }
            let Some(&(_, a)) = row.entries.iter().find(|&&(c, _)| c == c_slot) else {
                continue;
            };
            let Some(delta) = i128::from(a).checked_mul(i128::from(val)) else {
                return FixOutcome::Skipped;
            };
            let new_lo = match row.lower {
                None => None,
                Some(lo) => {
                    let Some(shifted) = i128::from(lo).checked_sub(delta) else {
                        return FixOutcome::Skipped;
                    };
                    if delta != 0 && !column::Bounds::admits(shifted) {
                        return FixOutcome::Skipped;
                    }
                    let Ok(lo) = i64::try_from(shifted) else {
                        return FixOutcome::Skipped;
                    };
                    Some(lo)
                }
            };
            let new_hi = match row.upper {
                None => None,
                Some(hi) => {
                    let Some(shifted) = i128::from(hi).checked_sub(delta) else {
                        return FixOutcome::Skipped;
                    };
                    if delta != 0 && !column::Bounds::admits(shifted) {
                        return FixOutcome::Skipped;
                    }
                    let Ok(hi) = i64::try_from(shifted) else {
                        return FixOutcome::Skipped;
                    };
                    Some(hi)
                }
            };
            updates.push(RowBoundShift {
                r_idx: r_slot as usize,
                lower: new_lo,
                upper: new_hi,
            });
        }

        for shift in updates {
            if let Some(row) = self.rows.get_mut(shift.r_idx) {
                row.lower = shift.lower;
                row.upper = shift.upper;
                row.entries.retain(|&(c, _)| c != c_slot);
            }
        }
        if let Some(deg) = self.col_deg.get_mut(c_slot as usize) {
            *deg = 0;
        }
        self.zero_col_all_costs(c_slot as usize);
        if let Some(slot) = self.cols.get_mut(c_slot as usize) {
            slot.status = working::EntityStatus::Eliminated;
        }
        self.obj_offset = new_offset;
        self.extra_offsets = new_extra_offsets;
        match partner {
            Some(p) => {
                self.steps.push(presolve::Reduction::ParallelFixed {
                    col: column::Id::new(c_slot),
                    partner: column::Id::new(p),
                    value: val,
                });
                self.stats.columns.parallel_cols =
                    self.stats.columns.parallel_cols.saturating_add(1);
            }
            None => {
                self.steps.push(presolve::Reduction::FixedVar {
                    col: column::Id::new(c_slot),
                    value: val,
                });
                self.stats.columns.fixed_vars = self.stats.columns.fixed_vars.saturating_add(1);
            }
        }
        FixOutcome::Applied
    }

    pub(super) fn eliminate_empty_cols(&mut self) -> u64 {
        for c_idx in 0..self.cols.len() {
            if self.col_deg.get(c_idx).copied().unwrap_or(0) != 0 {
                continue;
            }
            let Some(col) = self.cols.get(c_idx).copied() else {
                continue;
            };
            if !col.status.is_alive() {
                continue;
            }
            let Ok(c_u32) = u32::try_from(c_idx) else {
                continue;
            };
            let eff_cost = self.first_nonzero_cost(c_idx);
            let target = if eff_cost > 0 && !col.steering.lower.is_steering() {
                Some(col.lower)
            } else if eff_cost < 0 && !col.steering.upper.is_steering() {
                Some(col.upper)
            } else if eff_cost == 0 {
                if !col.steering.lower.is_steering() && !col.steering.upper.is_steering() {
                    Some(0_i64.clamp(col.lower, col.upper))
                } else if !col.steering.lower.is_steering() {
                    Some(col.lower)
                } else if !col.steering.upper.is_steering() {
                    Some(col.upper)
                } else {
                    Some(0)
                }
            } else {
                None
            };
            if let Some(val) = target {
                let _ = self.try_fix_var(c_u32, val, None);
            }
        }
        u64::try_from(self.cols.len()).unwrap_or(u64::MAX)
    }

    pub(super) fn dual_fix_cols(&mut self) -> u64 {
        let mut scanned = 0_u64;
        for c_idx in 0..self.cols.len() {
            scanned = scanned.saturating_add(1);
            let Some(col) = self.cols.get(c_idx).copied() else {
                continue;
            };
            if !col.status.is_alive() {
                continue;
            }
            let can_try_lower = !col.steering.lower.is_steering() && col.cost >= 0;
            let can_try_upper = !col.steering.upper.is_steering() && col.cost <= 0;
            if !can_try_lower && !can_try_upper {
                continue;
            }
            let Ok(c_u32) = u32::try_from(c_idx) else {
                continue;
            };
            let Some(row_list) = self.col_rows.get(c_idx) else {
                continue;
            };
            let mut lock_lower = can_try_lower;
            let mut lock_upper = can_try_upper;
            for &r_u32 in row_list {
                scanned = scanned.saturating_add(1);
                let Some(row) = self.rows.get(r_u32 as usize) else {
                    continue;
                };
                if !row.status.is_alive() {
                    continue;
                }
                let Some(&(_, a)) = row.entries.iter().find(|&&(c, _)| c == c_u32) else {
                    continue;
                };
                if a > 0 {
                    lock_lower &= row.lower.is_none();
                    lock_upper &= row.upper.is_none();
                } else if a < 0 {
                    lock_lower &= row.upper.is_none();
                    lock_upper &= row.lower.is_none();
                }
                if !lock_lower && !lock_upper {
                    break;
                }
            }
            if lock_lower {
                let _ = self.try_fix_var(c_u32, col.lower, None);
            } else if lock_upper {
                let _ = self.try_fix_var(c_u32, col.upper, None);
            }
        }
        scanned
    }
}
