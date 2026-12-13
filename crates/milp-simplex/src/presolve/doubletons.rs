//! Free, dual, and inequality column singleton and equality doubleton presolve substitutions.
//!
//! # References
//!
//! - Erling D. Andersen, Knud D. Andersen (1995). Presolving in linear programming. Mathematical Programming 71(2):221-245.
//! - Tobias Achterberg, Robert E. Bixby, Zonghao Gu, Edward Rothberg, Dieter Weninger (2020). Presolve reductions in mixed integer programming. INFORMS Journal on Computing 32(2):473-506.

use crate::model::{column, row, term};
use crate::presolve::{self, working};

#[derive(Clone, Copy)]
struct DoubletonOrder {
    elim_col: u32,
    elim_coeff: i64,
    keep_col: u32,
    keep_coeff: i64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PartnerPresence {
    Skip,
    InsertIfMissing,
}

impl working::Working {
    pub(super) fn eliminate_free_col_singletons(&mut self) -> u64 {
        let mut scanned = 0_u64;
        let coeff_limit = i128::from(term::Coefficient::LIMIT);
        for c_idx in 0..self.cols.len() {
            scanned = scanned.saturating_add(1);
            let Some(col) = self.cols.get(c_idx).copied() else {
                continue;
            };
            if !col.status.is_alive() {
                continue;
            }
            let Some(row_list) = self.col_rows.get(c_idx) else {
                continue;
            };
            let mut only_row: Option<u32> = None;
            let mut multiple = false;
            for &r_u32 in row_list {
                scanned = scanned.saturating_add(1);
                if self
                    .rows
                    .get(r_u32 as usize)
                    .is_some_and(|r| r.status.is_alive())
                {
                    if only_row.is_some() {
                        multiple = true;
                        break;
                    }
                    only_row = Some(r_u32);
                }
            }
            if multiple {
                continue;
            }
            let Some(r_u32) = only_row else {
                continue;
            };
            let Ok(c_u32) = u32::try_from(c_idx) else {
                continue;
            };
            let Some(row) = self.rows.get(r_u32 as usize).cloned() else {
                continue;
            };
            let (Some(rhs), Some(rhs_hi)) = (row.lower, row.upper) else {
                continue;
            };
            if !row.status.is_alive() || rhs != rhs_hi {
                continue;
            }
            let Some(&(_, a_col)) = row.entries.iter().find(|&&(c, _)| c == c_u32) else {
                continue;
            };
            if a_col.abs() != 1 {
                continue;
            }

            if !col.steering.lower.is_steering() || !col.steering.upper.is_steering() {
                let Some((rest_min, rest_max, rest_lo_freedom, rest_hi_freedom)) =
                    self.singleton_rest_activity(&row.entries, c_u32)
                else {
                    continue;
                };
                let rhs_i128 = i128::from(rhs);
                let a_i128 = i128::from(a_col);
                let (implied_lo, implied_hi) = if a_col > 0 {
                    (
                        rest_hi_freedom.is_bounded()
                            && rhs_i128.checked_sub(rest_max).is_some_and(|lb| {
                                a_i128
                                    .checked_mul(i128::from(col.lower))
                                    .is_some_and(|bound| lb >= bound)
                            }),
                        rest_lo_freedom.is_bounded()
                            && rhs_i128.checked_sub(rest_min).is_some_and(|ub| {
                                a_i128
                                    .checked_mul(i128::from(col.upper))
                                    .is_some_and(|bound| ub <= bound)
                            }),
                    )
                } else {
                    // For a < 0: a * x <= rhs - R_min => (-a)*x >= R_min - rhs.
                    (
                        rest_lo_freedom.is_bounded()
                            && rhs_i128.checked_sub(rest_min).is_some_and(|rem| {
                                a_i128
                                    .checked_mul(i128::from(col.lower))
                                    .is_some_and(|bound| rem <= bound)
                            }),
                        rest_hi_freedom.is_bounded()
                            && rhs_i128.checked_sub(rest_max).is_some_and(|rem| {
                                a_i128
                                    .checked_mul(i128::from(col.upper))
                                    .is_some_and(|bound| rem >= bound)
                            }),
                    )
                };
                if (!col.steering.lower.is_steering() && !implied_lo)
                    || (!col.steering.upper.is_steering() && !implied_hi)
                {
                    continue;
                }
            }

            if !self.substitute_col_singleton_across_objectives(
                c_u32,
                r_u32,
                a_col,
                rhs,
                presolve::RowRestSide::Lower,
                coeff_limit,
            ) {
                continue;
            }
            self.stats.columns.free_col_singletons =
                self.stats.columns.free_col_singletons.saturating_add(1);
        }
        scanned
    }

    pub(super) fn eliminate_inequality_col_singletons(&mut self) -> u64 {
        if !self.is_single_objective() {
            return 0;
        }
        let mut scanned = 0_u64;
        let coeff_limit = i128::from(term::Coefficient::LIMIT);
        for c_idx in 0..self.cols.len() {
            scanned = scanned.saturating_add(1);
            let Some(col) = self.cols.get(c_idx).copied() else {
                continue;
            };
            if !col.status.is_alive() {
                continue;
            }
            let Some(row_list) = self.col_rows.get(c_idx) else {
                continue;
            };
            let mut only_row: Option<u32> = None;
            let mut multiple = false;
            for &r_u32 in row_list {
                scanned = scanned.saturating_add(1);
                if self
                    .rows
                    .get(r_u32 as usize)
                    .is_some_and(|r| r.status.is_alive())
                {
                    if only_row.is_some() {
                        multiple = true;
                        break;
                    }
                    only_row = Some(r_u32);
                }
            }
            if multiple {
                continue;
            }
            let Some(r_u32) = only_row else {
                continue;
            };
            let Ok(c_u32) = u32::try_from(c_idx) else {
                continue;
            };
            let Some(row) = self.rows.get(r_u32 as usize).cloned() else {
                continue;
            };
            if !row.status.is_alive() || row.lower == row.upper {
                continue;
            }
            let Some(&(_, a_col)) = row.entries.iter().find(|&&(c, _)| c == c_u32) else {
                continue;
            };
            if a_col.abs() != 1 {
                continue;
            }
            let Some((rest_min, rest_max, rest_lo_freedom, rest_hi_freedom)) =
                self.singleton_rest_activity(&row.entries, c_u32)
            else {
                continue;
            };
            let a_i128 = i128::from(a_col);

            let mut applied = false;
            if col.cost >= 0 {
                // Push x_col DOWN (tight against row.lower if a > 0, row.upper if a < 0).
                let (target_rhs, row_side) = if a_col > 0 {
                    (
                        row.lower.filter(|&rhs| {
                            let lo_implied = col.steering.lower.is_steering()
                                || (rest_hi_freedom.is_bounded()
                                    && i128::from(rhs)
                                        .checked_sub(rest_max)
                                        .zip(a_i128.checked_mul(i128::from(col.lower)))
                                        .is_some_and(|(lb, b)| lb >= b));
                            let hi_implied = col.steering.upper.is_steering()
                                || (rest_lo_freedom.is_bounded()
                                    && i128::from(rhs)
                                        .checked_sub(rest_min)
                                        .zip(a_i128.checked_mul(i128::from(col.upper)))
                                        .is_some_and(|(ub, b)| ub <= b));
                            lo_implied && hi_implied
                        }),
                        presolve::RowRestSide::Lower,
                    )
                } else {
                    (
                        row.upper.filter(|&rhs| {
                            let lo_implied = col.steering.lower.is_steering()
                                || (rest_lo_freedom.is_bounded()
                                    && i128::from(rhs)
                                        .checked_sub(rest_min)
                                        .zip(a_i128.checked_mul(i128::from(col.lower)))
                                        .is_some_and(|(rem, b)| rem <= b));
                            let hi_implied = col.steering.upper.is_steering()
                                || (rest_hi_freedom.is_bounded()
                                    && i128::from(rhs)
                                        .checked_sub(rest_max)
                                        .zip(a_i128.checked_mul(i128::from(col.upper)))
                                        .is_some_and(|(rem, b)| rem >= b));
                            lo_implied && hi_implied
                        }),
                        presolve::RowRestSide::Upper,
                    )
                };
                if let Some(rhs) = target_rhs
                    && self.substitute_col_singleton_across_objectives(
                        c_u32,
                        r_u32,
                        a_col,
                        rhs,
                        row_side,
                        coeff_limit,
                    )
                {
                    self.stats.columns.dual_col_singletons =
                        self.stats.columns.dual_col_singletons.saturating_add(1);
                    applied = true;
                }
            }
            if !applied && col.cost <= 0 {
                // Push x_col UP (tight against row.upper if a > 0, row.lower if a < 0).
                let (target_rhs, row_side) = if a_col > 0 {
                    (
                        row.upper.filter(|&rhs| {
                            let hi_implied = col.steering.upper.is_steering()
                                || (rest_lo_freedom.is_bounded()
                                    && i128::from(rhs)
                                        .checked_sub(rest_min)
                                        .zip(a_i128.checked_mul(i128::from(col.upper)))
                                        .is_some_and(|(ub, b)| ub <= b));
                            let lo_implied = col.steering.lower.is_steering()
                                || (rest_hi_freedom.is_bounded()
                                    && i128::from(rhs)
                                        .checked_sub(rest_max)
                                        .zip(a_i128.checked_mul(i128::from(col.lower)))
                                        .is_some_and(|(lb, b)| lb >= b));
                            hi_implied && lo_implied
                        }),
                        presolve::RowRestSide::Upper,
                    )
                } else {
                    (
                        row.lower.filter(|&rhs| {
                            let hi_implied = col.steering.upper.is_steering()
                                || (rest_hi_freedom.is_bounded()
                                    && i128::from(rhs)
                                        .checked_sub(rest_max)
                                        .zip(a_i128.checked_mul(i128::from(col.upper)))
                                        .is_some_and(|(rem, b)| rem >= b));
                            let lo_implied = col.steering.lower.is_steering()
                                || (rest_lo_freedom.is_bounded()
                                    && i128::from(rhs)
                                        .checked_sub(rest_min)
                                        .zip(a_i128.checked_mul(i128::from(col.lower)))
                                        .is_some_and(|(rem, b)| rem <= b));
                            hi_implied && lo_implied
                        }),
                        presolve::RowRestSide::Lower,
                    )
                };
                if let Some(rhs) = target_rhs
                    && self.substitute_col_singleton_across_objectives(
                        c_u32,
                        r_u32,
                        a_col,
                        rhs,
                        row_side,
                        coeff_limit,
                    )
                {
                    self.stats.columns.dual_col_singletons =
                        self.stats.columns.dual_col_singletons.saturating_add(1);
                }
            }
        }
        scanned
    }

    fn singleton_rest_activity(
        &self,
        entries: &[(u32, i64)],
        skip_col: u32,
    ) -> Option<(i128, i128, working::SideFreedom, working::SideFreedom)> {
        let mut rest_min = 0_i128;
        let mut rest_max = 0_i128;
        let mut rest_lo_freedom = working::SideFreedom::Bounded;
        let mut rest_hi_freedom = working::SideFreedom::Bounded;
        for &(k, a_k) in entries {
            if k == skip_col {
                continue;
            }
            let k_col = self.cols.get(k as usize)?;
            if !k_col.status.is_alive() {
                continue;
            }
            if a_k > 0 {
                rest_lo_freedom = rest_lo_freedom.join(k_col.steering.lower);
                rest_hi_freedom = rest_hi_freedom.join(k_col.steering.upper);
                let lo_t = i128::from(a_k).checked_mul(i128::from(k_col.lower))?;
                let hi_t = i128::from(a_k).checked_mul(i128::from(k_col.upper))?;
                rest_min = rest_min.checked_add(lo_t)?;
                rest_max = rest_max.checked_add(hi_t)?;
            } else if a_k < 0 {
                rest_lo_freedom = rest_lo_freedom.join(k_col.steering.upper);
                rest_hi_freedom = rest_hi_freedom.join(k_col.steering.lower);
                let lo_t = i128::from(a_k).checked_mul(i128::from(k_col.upper))?;
                let hi_t = i128::from(a_k).checked_mul(i128::from(k_col.lower))?;
                rest_min = rest_min.checked_add(lo_t)?;
                rest_max = rest_max.checked_add(hi_t)?;
            }
        }
        Some((rest_min, rest_max, rest_lo_freedom, rest_hi_freedom))
    }

    fn substitute_col_singleton_across_objectives(
        &mut self,
        c_u32: u32,
        r_u32: u32,
        a_col: i64,
        rhs: i64,
        row_side: presolve::RowRestSide,
        coeff_limit: i128,
    ) -> bool {
        let Some(row) = self.rows.get(r_u32 as usize).cloned() else {
            return false;
        };
        let a_i128 = i128::from(a_col);
        let num_objs = self.num_objectives();
        let mut obj_scales = Vec::with_capacity(num_objs);
        let mut obj_new_offsets = Vec::with_capacity(num_objs);
        for obj_idx in 0..num_objs {
            let col_cost = self.col_cost(obj_idx, c_u32 as usize);
            if col_cost % a_i128 != 0 {
                return false;
            }
            let scale = col_cost / a_i128;
            let cur_offset = if obj_idx == 0 {
                self.obj_offset
            } else {
                self.extra_offsets.get(obj_idx - 1).copied().unwrap_or(0)
            };
            let Some(new_offset) = scale
                .checked_mul(i128::from(rhs))
                .and_then(|term| cur_offset.checked_add(term))
            else {
                return false;
            };
            obj_scales.push(scale);
            obj_new_offsets.push(new_offset);
        }

        let mut cost_updates: Vec<(usize, usize, i128)> = Vec::new();
        let mut terms = Vec::with_capacity(row.entries.len().saturating_sub(1));
        for &(k, a_k) in &row.entries {
            if k == c_u32 {
                continue;
            }
            let Some(k_col) = self.cols.get(k as usize) else {
                return false;
            };
            if !k_col.status.is_alive() {
                continue;
            }
            let Ok(coeff_k) = term::Coefficient::try_from(a_k) else {
                return false;
            };
            for (obj_idx, &scale) in obj_scales.iter().enumerate() {
                let k_cost = self.col_cost(obj_idx, k as usize);
                let Some(new_c) = scale
                    .checked_mul(i128::from(a_k))
                    .and_then(|sub| k_cost.checked_sub(sub))
                else {
                    return false;
                };
                if new_c.abs() > coeff_limit {
                    return false;
                }
                if new_c != k_cost {
                    cost_updates.push((obj_idx, k as usize, new_c));
                }
            }
            terms.push((column::Id::new(k), coeff_k));
        }

        for (obj_idx, k_idx, new_c) in cost_updates {
            self.set_col_cost(obj_idx, k_idx, new_c);
        }
        self.zero_col_all_costs(c_u32 as usize);
        if let Some(slot) = self.cols.get_mut(c_u32 as usize) {
            slot.status = working::EntityStatus::Eliminated;
        }
        if let Some(row_mut) = self.rows.get_mut(r_u32 as usize) {
            row_mut.status = working::EntityStatus::Eliminated;
        }
        if let Some(&first_off) = obj_new_offsets.first() {
            self.obj_offset = first_off;
        }
        for (extra_idx, dst) in self.extra_offsets.iter_mut().enumerate() {
            if let Some(&off) = obj_new_offsets.get(extra_idx + 1) {
                *dst = off;
            }
        }
        let row_id = row::Id::new(r_u32);
        let reduction = match a_col {
            1 => presolve::Reduction::SubstitutedCol {
                col: column::Id::new(c_u32),
                row: row_id,
                row_side,
                coeff: presolve::UnitSign::Plus,
                rhs,
                terms,
            },
            -1 => presolve::Reduction::SubstitutedCol {
                col: column::Id::new(c_u32),
                row: row_id,
                row_side,
                coeff: presolve::UnitSign::Minus,
                rhs,
                terms,
            },
            other => presolve::Reduction::SubstitutedScaledCol {
                col: column::Id::new(c_u32),
                row: row_id,
                row_side,
                coeff: other,
                rhs,
                terms,
            },
        };
        self.steps.push(reduction);
        true
    }

    pub(super) fn eliminate_equality_doubletons(
        &mut self,
        hypersparse_density: usize,
    ) -> (working::WorkingStatus, u64) {
        let mut scanned = 0_u64;
        let mut total_nnz = 0_usize;
        let mut live_rows = 0_usize;
        for row in &self.rows {
            if row.status.is_alive() {
                live_rows += 1;
                total_nnz = total_nnz.saturating_add(row.entries.len());
            }
        }
        scanned = scanned.saturating_add(u64::try_from(self.rows.len()).unwrap_or(u64::MAX));
        let live_rows = live_rows.max(1);
        // Allow degree-3 doubleton chains only when average row density is hypersparse.
        let max_other_degree: usize = if total_nnz <= live_rows.saturating_mul(hypersparse_density)
        {
            2
        } else {
            1
        };

        for r_idx in 0..self.rows.len() {
            let Some(row) = self.rows.get(r_idx).cloned() else {
                continue;
            };
            if !row.status.is_alive() {
                continue;
            }
            let (Some(rhs), Some(rhs_hi)) = (row.lower, row.upper) else {
                continue;
            };
            if rhs != rhs_hi {
                continue;
            }
            scanned = scanned.saturating_add(u64::try_from(row.entries.len()).unwrap_or(u64::MAX));

            let mut pair = [(0_u32, 0_i64); 2];
            let mut count = 0_usize;
            let mut more = false;
            for &(c_u32, a) in &row.entries {
                if a == 0 {
                    continue;
                }
                if !self
                    .cols
                    .get(c_u32 as usize)
                    .is_some_and(|col| col.status.is_alive())
                {
                    continue;
                }
                if let Some(slot) = pair.get_mut(count) {
                    *slot = (c_u32, a);
                    count += 1;
                } else {
                    more = true;
                    break;
                }
            }
            if more || count != 2 {
                continue;
            }

            let [(c0, a0), (c1, a1)] = pair;
            let deg0 = self.live_row_degree(c0);
            let deg1 = self.live_row_degree(c1);
            let candidates = if a0.abs() == 1 && a1.abs() == 1 {
                let first = DoubletonOrder {
                    elim_col: c0,
                    elim_coeff: a0,
                    keep_col: c1,
                    keep_coeff: a1,
                };
                let second = DoubletonOrder {
                    elim_col: c1,
                    elim_coeff: a1,
                    keep_col: c0,
                    keep_coeff: a0,
                };
                if deg0 <= deg1 {
                    [first, second]
                } else {
                    [second, first]
                }
            } else if a0.abs() == 1 {
                let only = DoubletonOrder {
                    elim_col: c0,
                    elim_coeff: a0,
                    keep_col: c1,
                    keep_coeff: a1,
                };
                [only, only]
            } else if a1.abs() == 1 {
                let only = DoubletonOrder {
                    elim_col: c1,
                    elim_coeff: a1,
                    keep_col: c0,
                    keep_coeff: a0,
                };
                [only, only]
            } else {
                continue;
            };
            let len = if a0.abs() == 1 && a1.abs() == 1 { 2 } else { 1 };
            for &ord in candidates.iter().take(len) {
                match self.try_substitute_doubleton(
                    r_idx,
                    rhs,
                    (ord.elim_col, ord.elim_coeff),
                    (ord.keep_col, ord.keep_coeff),
                    max_other_degree,
                ) {
                    working::SingletonOutcome::Eliminated => break,
                    working::SingletonOutcome::Kept => {}
                    working::SingletonOutcome::Infeasible => {
                        return (working::WorkingStatus::Infeasible, scanned);
                    }
                }
            }
        }
        (working::WorkingStatus::Ready, scanned)
    }

    fn live_row_degree(&self, col_u32: u32) -> usize {
        self.col_rows
            .get(col_u32 as usize)
            .map_or(usize::MAX, |rows| {
                rows.iter()
                    .filter(|&&r| {
                        self.rows
                            .get(r as usize)
                            .is_some_and(|row| row.status.is_alive())
                    })
                    .count()
            })
    }

    pub(super) fn try_substitute_doubleton(
        &mut self,
        r_idx: usize,
        rhs: i64,
        elim: (u32, i64),
        keep: (u32, i64),
        max_other_degree: usize,
    ) -> working::SingletonOutcome {
        let (e_u32, a_e) = elim;
        let (k_u32, a_k) = keep;
        let coeff_sign = match a_e {
            1 => presolve::UnitSign::Plus,
            -1 => presolve::UnitSign::Minus,
            _ => return working::SingletonOutcome::Kept,
        };
        let Ok(coeff_k) = term::Coefficient::try_from(a_k) else {
            return working::SingletonOutcome::Kept;
        };
        let Some(col_e) = self.cols.get(e_u32 as usize).copied() else {
            return working::SingletonOutcome::Kept;
        };
        let Some(col_k) = self.cols.get(k_u32 as usize).copied() else {
            return working::SingletonOutcome::Kept;
        };
        if !col_e.status.is_alive() || !col_k.status.is_alive() || e_u32 == k_u32 {
            return working::SingletonOutcome::Kept;
        }

        let Ok(r_u32) = u32::try_from(r_idx) else {
            return working::SingletonOutcome::Kept;
        };
        let Some(e_rows) = self.col_rows.get(e_u32 as usize) else {
            return working::SingletonOutcome::Kept;
        };
        let mut other_rows = Vec::new();
        for &r2_u32 in e_rows {
            if r2_u32 == r_u32 {
                continue;
            }
            if self
                .rows
                .get(r2_u32 as usize)
                .is_some_and(|r2| r2.status.is_alive())
            {
                if other_rows.len() >= max_other_degree {
                    return working::SingletonOutcome::Kept;
                }
                other_rows.push(r2_u32);
            }
        }
        if !other_rows.is_empty() && (a_k.abs() != 1 || self.live_row_degree(k_u32) > 4) {
            return working::SingletonOutcome::Kept;
        }

        let s = i128::from(a_e);
        let d = match s.checked_mul(i128::from(rhs)) {
            Some(v) => v,
            None => return working::SingletonOutcome::Kept,
        };
        let c = match s.checked_mul(i128::from(a_k)).and_then(i128::checked_neg) {
            Some(v) if v != 0 => v,
            _ => return working::SingletonOutcome::Kept,
        };

        let coeff_limit = i128::from(term::Coefficient::LIMIT);
        let Some(scale) = col_e.cost.checked_mul(s) else {
            return working::SingletonOutcome::Kept;
        };
        let Some(new_offset) = scale
            .checked_mul(i128::from(rhs))
            .and_then(|term| self.obj_offset.checked_add(term))
        else {
            return working::SingletonOutcome::Kept;
        };
        let Some(new_k_cost) = scale
            .checked_mul(i128::from(a_k))
            .and_then(|sub| col_k.cost.checked_sub(sub))
        else {
            return working::SingletonOutcome::Kept;
        };
        if new_k_cost.abs() > coeff_limit {
            return working::SingletonOutcome::Kept;
        }

        let Some(new_col_k) = transfer_doubleton_bounds(col_e, col_k, c, d, new_k_cost) else {
            return working::SingletonOutcome::Kept;
        };
        if !new_col_k.steering.lower.is_steering()
            && !new_col_k.steering.upper.is_steering()
            && new_col_k.lower > new_col_k.upper
        {
            return working::SingletonOutcome::Infeasible;
        }
        if !column::Bounds::admits(i128::from(new_col_k.lower))
            || !column::Bounds::admits(i128::from(new_col_k.upper))
        {
            return working::SingletonOutcome::Kept;
        }

        struct RowEdit {
            r2_idx: usize,
            lower: Option<i64>,
            upper: Option<i64>,
            entries: Vec<(u32, i64)>,
            partner_presence: PartnerPresence,
        }

        let mut edits = Vec::with_capacity(other_rows.len());
        for &r2_u32 in &other_rows {
            let r2_idx = r2_u32 as usize;
            let Some(r2) = self.rows.get(r2_idx) else {
                return working::SingletonOutcome::Kept;
            };
            let mut coeff_e = 0_i64;
            let mut coeff_k_old = 0_i64;
            let mut has_k = false;
            for &(col_u32, a) in &r2.entries {
                if !self
                    .cols
                    .get(col_u32 as usize)
                    .is_some_and(|col| col.status.is_alive())
                {
                    continue;
                }
                if col_u32 == e_u32 {
                    coeff_e = a;
                } else if col_u32 == k_u32 {
                    coeff_k_old = a;
                    has_k = true;
                }
            }
            if coeff_e == 0 {
                continue;
            }

            let Some(delta) = i128::from(coeff_e).checked_mul(d) else {
                return working::SingletonOutcome::Kept;
            };
            let shift_side = |side: Option<i64>| -> Option<Option<i64>> {
                match side {
                    None => Some(None),
                    Some(v) => {
                        let shifted = i128::from(v).checked_sub(delta)?;
                        if delta != 0 && !column::Bounds::admits(shifted) {
                            return None;
                        }
                        Some(Some(i64::try_from(shifted).ok()?))
                    }
                }
            };
            let (Some(new_lo), Some(new_hi)) = (shift_side(r2.lower), shift_side(r2.upper)) else {
                return working::SingletonOutcome::Kept;
            };
            if let (Some(lo), Some(hi)) = (new_lo, new_hi)
                && lo > hi
            {
                return working::SingletonOutcome::Infeasible;
            }

            let Some(new_coeff_k_i128) = i128::from(coeff_k_old)
                .checked_add(i128::from(coeff_e).checked_mul(c).unwrap_or(i128::MAX))
            else {
                return working::SingletonOutcome::Kept;
            };
            if new_coeff_k_i128.abs() > coeff_limit {
                return working::SingletonOutcome::Kept;
            }
            let Ok(new_coeff_k) = i64::try_from(new_coeff_k_i128) else {
                return working::SingletonOutcome::Kept;
            };

            let mut new_entries = Vec::with_capacity(r2.entries.len());
            for &(col_u32, a) in &r2.entries {
                if col_u32 == e_u32 || col_u32 == k_u32 || a == 0 {
                    continue;
                }
                if self
                    .cols
                    .get(col_u32 as usize)
                    .is_some_and(|col| col.status.is_alive())
                {
                    new_entries.push((col_u32, a));
                }
            }
            if new_coeff_k != 0 {
                new_entries.push((k_u32, new_coeff_k));
            }

            let Some(act) = self.row_activity_with(&new_entries, (k_u32, new_col_k)) else {
                return working::SingletonOutcome::Kept;
            };
            if (act.lower_freedom.is_bounded() && i64::try_from(act.min).is_err())
                || (act.upper_freedom.is_bounded() && i64::try_from(act.max).is_err())
            {
                return working::SingletonOutcome::Kept;
            }
            if (act.upper_freedom.is_bounded() && new_lo.is_some_and(|lo| act.max < i128::from(lo)))
                || (act.lower_freedom.is_bounded()
                    && new_hi.is_some_and(|hi| act.min > i128::from(hi)))
            {
                return working::SingletonOutcome::Infeasible;
            }

            edits.push(RowEdit {
                r2_idx,
                lower: new_lo,
                upper: new_hi,
                entries: new_entries,
                partner_presence: if !has_k && new_coeff_k != 0 {
                    PartnerPresence::InsertIfMissing
                } else {
                    PartnerPresence::Skip
                },
            });
        }

        for edit in edits {
            if let Some(row_mut) = self.rows.get_mut(edit.r2_idx) {
                row_mut.lower = edit.lower;
                row_mut.upper = edit.upper;
                row_mut.entries = edit.entries;
            }
            if edit.partner_presence == PartnerPresence::InsertIfMissing
                && let Ok(r2_u32) = u32::try_from(edit.r2_idx)
                && let Some(list) = self.col_rows.get_mut(k_u32 as usize)
                && !list.contains(&r2_u32)
            {
                list.push(r2_u32);
            }
        }
        if let Some(slot_k) = self.cols.get_mut(k_u32 as usize) {
            *slot_k = new_col_k;
        }
        if !new_col_k.steering.lower.is_steering()
            && !new_col_k.steering.upper.is_steering()
            && new_col_k.lower == new_col_k.upper
        {
            self.pending_fixes = working::PendingFixes::Needed;
        }
        if let Some(slot_e) = self.cols.get_mut(e_u32 as usize) {
            slot_e.status = working::EntityStatus::Eliminated;
            slot_e.cost = 0;
        }
        if let Some(row_mut) = self.rows.get_mut(r_idx) {
            row_mut.status = working::EntityStatus::Eliminated;
        }
        self.obj_offset = new_offset;
        self.steps.push(presolve::Reduction::SubstitutedCol {
            col: column::Id::new(e_u32),
            row: row::Id::new(r_u32),
            row_side: presolve::RowRestSide::Lower,
            coeff: coeff_sign,
            rhs,
            terms: vec![(column::Id::new(k_u32), coeff_k)],
        });
        self.stats.columns.doubletons = self.stats.columns.doubletons.saturating_add(1);
        working::SingletonOutcome::Eliminated
    }
}

fn transfer_doubleton_bounds(
    col_e: working::ColState,
    mut col_k: working::ColState,
    c: i128,
    d: i128,
    new_k_cost: i128,
) -> Option<working::ColState> {
    let apply_lower = |col_k: &mut working::ColState, q_i64: i64| {
        if col_k.steering.lower.is_steering() {
            col_k.steering.lower = column::SideRole::Owned;
            col_k.lower = q_i64;
        } else {
            col_k.lower = col_k.lower.max(q_i64);
        }
    };
    let apply_upper = |col_k: &mut working::ColState, q_i64: i64| {
        if col_k.steering.upper.is_steering() {
            col_k.steering.upper = column::SideRole::Owned;
            col_k.upper = q_i64;
        } else {
            col_k.upper = col_k.upper.min(q_i64);
        }
    };

    if !col_e.steering.lower.is_steering() {
        let bound = i128::from(col_e.lower).checked_sub(d)?;
        if c > 0 {
            if col_k.steering.lower.is_steering() || c.checked_mul(i128::from(col_k.lower))? < bound
            {
                if bound % c != 0 {
                    return None;
                }
                let q = bound / c;
                if !column::Bounds::admits(q) {
                    return None;
                }
                apply_lower(&mut col_k, i64::try_from(q).ok()?);
            }
        } else {
            let c_abs = c.checked_neg()?;
            if col_k.steering.upper.is_steering() || c.checked_mul(i128::from(col_k.upper))? < bound
            {
                let neg = bound.checked_neg()?;
                if neg % c_abs != 0 {
                    return None;
                }
                let q = neg / c_abs;
                if !column::Bounds::admits(q) {
                    return None;
                }
                apply_upper(&mut col_k, i64::try_from(q).ok()?);
            }
        }
    }
    if !col_e.steering.upper.is_steering() {
        let bound = i128::from(col_e.upper).checked_sub(d)?;
        if c > 0 {
            if col_k.steering.upper.is_steering() || c.checked_mul(i128::from(col_k.upper))? > bound
            {
                if bound % c != 0 {
                    return None;
                }
                let q = bound / c;
                if !column::Bounds::admits(q) {
                    return None;
                }
                apply_upper(&mut col_k, i64::try_from(q).ok()?);
            }
        } else {
            let c_abs = c.checked_neg()?;
            if col_k.steering.lower.is_steering() || c.checked_mul(i128::from(col_k.lower))? > bound
            {
                let neg = bound.checked_neg()?;
                if neg % c_abs != 0 {
                    return None;
                }
                let q = neg / c_abs;
                if !column::Bounds::admits(q) {
                    return None;
                }
                apply_lower(&mut col_k, i64::try_from(q).ok()?);
            }
        }
    }
    if !col_k.steering.lower.is_steering()
        && !col_k.steering.upper.is_steering()
        && col_k.lower > col_k.upper
    {
        col_k.cost = new_k_cost;
        return Some(col_k);
    }
    if keep_steered_strict(&mut col_k) == working::StrictBounds::Infeasible {
        return None;
    }
    col_k.cost = new_k_cost;
    Some(col_k)
}

pub(super) fn keep_steered_strict(col: &mut working::ColState) -> working::StrictBounds {
    if col.steering.lower.is_steering() && col.upper <= col.lower {
        col.lower = col
            .upper
            .saturating_sub(1 << 20)
            .max(-column::Bounds::LIMIT);
        if col.lower >= col.upper {
            return working::StrictBounds::Infeasible;
        }
    }
    if col.steering.upper.is_steering() && col.lower >= col.upper {
        col.upper = col.lower.saturating_add(1 << 20).min(column::Bounds::LIMIT);
        if col.lower >= col.upper {
            return working::StrictBounds::Infeasible;
        }
    }
    working::StrictBounds::Valid
}
