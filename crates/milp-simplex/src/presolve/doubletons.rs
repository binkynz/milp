//! Free column singleton and equality doubleton presolve substitutions.

use crate::presolve::{self, working};
use crate::{coefficient, column};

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
    pub(super) fn eliminate_free_col_singletons(&mut self) {
        let coeff_limit = i128::from(coefficient::Coefficient::LIMIT);
        for c_idx in 0..self.cols.len() {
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
            let coeff_sign = match a_col {
                1 => presolve::UnitSign::Plus,
                -1 => presolve::UnitSign::Minus,
                _ => continue,
            };

            if !col.steering.lower.is_steering() || !col.steering.upper.is_steering() {
                let mut rest_min = 0_i128;
                let mut rest_max = 0_i128;
                let mut rest_lo_freedom = working::SideFreedom::Bounded;
                let mut rest_hi_freedom = working::SideFreedom::Bounded;
                let mut rest_ok = true;
                for &(k, a_k) in &row.entries {
                    if k == c_u32 {
                        continue;
                    }
                    let Some(k_col) = self.cols.get(k as usize) else {
                        rest_ok = false;
                        break;
                    };
                    if !k_col.status.is_alive() {
                        continue;
                    }
                    if a_k > 0 {
                        rest_lo_freedom = rest_lo_freedom.join(k_col.steering.lower);
                        rest_hi_freedom = rest_hi_freedom.join(k_col.steering.upper);
                        let (Some(lo_t), Some(hi_t)) = (
                            i128::from(a_k).checked_mul(i128::from(k_col.lower)),
                            i128::from(a_k).checked_mul(i128::from(k_col.upper)),
                        ) else {
                            rest_ok = false;
                            break;
                        };
                        let (Some(n_min), Some(n_max)) =
                            (rest_min.checked_add(lo_t), rest_max.checked_add(hi_t))
                        else {
                            rest_ok = false;
                            break;
                        };
                        rest_min = n_min;
                        rest_max = n_max;
                    } else if a_k < 0 {
                        rest_lo_freedom = rest_lo_freedom.join(k_col.steering.upper);
                        rest_hi_freedom = rest_hi_freedom.join(k_col.steering.lower);
                        let (Some(lo_t), Some(hi_t)) = (
                            i128::from(a_k).checked_mul(i128::from(k_col.upper)),
                            i128::from(a_k).checked_mul(i128::from(k_col.lower)),
                        ) else {
                            rest_ok = false;
                            break;
                        };
                        let (Some(n_min), Some(n_max)) =
                            (rest_min.checked_add(lo_t), rest_max.checked_add(hi_t))
                        else {
                            rest_ok = false;
                            break;
                        };
                        rest_min = n_min;
                        rest_max = n_max;
                    }
                }
                if !rest_ok {
                    continue;
                }
                let rhs_i128 = i128::from(rhs);
                let (implied_lo, implied_hi) = match a_col {
                    1 => (
                        rest_hi_freedom.is_bounded()
                            && rhs_i128
                                .checked_sub(rest_max)
                                .is_some_and(|lb| lb >= i128::from(col.lower)),
                        rest_lo_freedom.is_bounded()
                            && rhs_i128
                                .checked_sub(rest_min)
                                .is_some_and(|ub| ub <= i128::from(col.upper)),
                    ),
                    _ => (
                        rest_lo_freedom.is_bounded()
                            && rest_min
                                .checked_sub(rhs_i128)
                                .is_some_and(|lb| lb >= i128::from(col.lower)),
                        rest_hi_freedom.is_bounded()
                            && rest_max
                                .checked_sub(rhs_i128)
                                .is_some_and(|ub| ub <= i128::from(col.upper)),
                    ),
                };
                if (!col.steering.lower.is_steering() && !implied_lo)
                    || (!col.steering.upper.is_steering() && !implied_hi)
                {
                    continue;
                }
            }

            let Some(scale) = col.cost.checked_mul(i128::from(a_col)) else {
                continue;
            };
            let Some(new_offset) = scale
                .checked_mul(i128::from(rhs))
                .and_then(|term| self.obj_offset.checked_add(term))
            else {
                continue;
            };

            let mut cost_updates = Vec::with_capacity(row.entries.len());
            let mut terms = Vec::with_capacity(row.entries.len().saturating_sub(1));
            let mut ok = true;
            for &(k, a_k) in &row.entries {
                if k == c_u32 {
                    continue;
                }
                let Some(k_col) = self.cols.get(k as usize) else {
                    ok = false;
                    break;
                };
                if !k_col.status.is_alive() {
                    continue;
                }
                let Ok(coeff_k) = coefficient::Coefficient::try_from(a_k) else {
                    ok = false;
                    break;
                };
                let Some(new_c) = scale
                    .checked_mul(i128::from(a_k))
                    .and_then(|sub| k_col.cost.checked_sub(sub))
                else {
                    ok = false;
                    break;
                };
                if new_c.abs() > coeff_limit {
                    ok = false;
                    break;
                }
                cost_updates.push((k as usize, new_c));
                terms.push((column::Id::new(k), coeff_k));
            }
            if !ok {
                continue;
            }

            for (k_idx, new_c) in cost_updates {
                if let Some(slot) = self.cols.get_mut(k_idx) {
                    slot.cost = new_c;
                }
            }
            if let Some(slot) = self.cols.get_mut(c_idx) {
                slot.status = working::EntityStatus::Eliminated;
                slot.cost = 0;
            }
            if let Some(row_mut) = self.rows.get_mut(r_u32 as usize) {
                row_mut.status = working::EntityStatus::Eliminated;
            }
            self.obj_offset = new_offset;
            self.steps.push(presolve::Reduction::SubstitutedCol {
                col: column::Id::new(c_u32),
                coeff: coeff_sign,
                rhs,
                terms,
            });
            self.stats.columns.free_col_singletons =
                self.stats.columns.free_col_singletons.saturating_add(1);
        }
    }

    pub(super) fn eliminate_equality_doubletons(&mut self) -> working::WorkingStatus {
        let total_nnz: usize = self
            .rows
            .iter()
            .filter(|row| row.status.is_alive())
            .map(|row| row.entries.len())
            .sum();
        let live_rows = self
            .rows
            .iter()
            .filter(|row| row.status.is_alive())
            .count()
            .max(1);
        // Allow degree-3 doubleton chains only when average row density is hypersparse (<= 4 nnz/row).
        let max_other_degree: usize = if total_nnz <= live_rows.saturating_mul(4) {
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
                        return working::WorkingStatus::Infeasible;
                    }
                }
            }
        }
        working::WorkingStatus::Ready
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
        let Ok(coeff_k) = coefficient::Coefficient::try_from(a_k) else {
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

        let coeff_limit = i128::from(coefficient::Coefficient::LIMIT);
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
