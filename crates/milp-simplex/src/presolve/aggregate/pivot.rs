//! Equality pivot substitution and row-merge application for LP aggregation.

use milp_exact::integer;

use crate::model::{column, term};
use crate::presolve::{self, singletons, working};
use crate::session;

struct RowEdit {
    r2_idx: usize,
    lower: Option<i64>,
    upper: Option<i64>,
    entries: Vec<(u32, i64)>,
    deg_deltas: Vec<(u32, i8)>,
    inserted_cols: Vec<u32>,
}

impl working::Working {
    pub(super) fn substitute_equality_pivot(
        &mut self,
        pivot: super::EqualityPivot<'_>,
    ) -> Result<super::PivotOutcome, session::InvariantError> {
        let r_idx = pivot.row_idx;
        let rhs = pivot.rhs;
        let row_terms = pivot.row_terms;
        let (e_u32, a_e) = pivot.elim;
        let Ok(r_u32) = u32::try_from(r_idx) else {
            return Ok(super::PivotOutcome::Kept { scanned_ops: 0 });
        };
        let Some(col_e) = self.cols.get(e_u32 as usize).copied() else {
            return Ok(super::PivotOutcome::Kept { scanned_ops: 0 });
        };
        if !col_e.status.is_alive() || a_e == 0 {
            return Ok(super::PivotOutcome::Kept { scanned_ops: 0 });
        }

        let coeff_limit = i128::from(term::Coefficient::LIMIT);
        let a_i128 = i128::from(a_e);
        let max_mult = i128::from(pivot.config.aggr_max_pivot_mult.max(1));
        let mut pre_scanned = 0_u64;
        let mut terms = Vec::with_capacity(row_terms.len().saturating_sub(1));
        let mut pivot_max_abs = a_i128.abs();
        for &(k_u32, a_k) in row_terms {
            if k_u32 == e_u32 {
                continue;
            }
            pre_scanned = pre_scanned.saturating_add(1);
            let Some(k_col) = self.cols.get(k_u32 as usize) else {
                return Ok(super::PivotOutcome::Kept {
                    scanned_ops: pre_scanned,
                });
            };
            if !k_col.status.is_alive() {
                return Ok(super::PivotOutcome::Kept {
                    scanned_ops: pre_scanned,
                });
            }
            let Ok(coeff_k) = term::Coefficient::try_from(a_k) else {
                return Ok(super::PivotOutcome::Kept {
                    scanned_ops: pre_scanned,
                });
            };
            pivot_max_abs = pivot_max_abs.max(i128::from(a_k).abs());
            terms.push((k_u32, coeff_k));
        }

        let num_objs = self.num_objectives();
        let mut obj_scales = Vec::with_capacity(num_objs);
        let mut obj_new_offsets = Vec::with_capacity(num_objs);
        for obj_idx in 0..num_objs {
            pre_scanned = pre_scanned.saturating_add(1);
            let col_cost = self.col_cost(obj_idx, e_u32 as usize)?;
            if col_cost % a_i128 != 0 {
                return Ok(super::PivotOutcome::Kept {
                    scanned_ops: pre_scanned,
                });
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
                return Ok(super::PivotOutcome::Kept {
                    scanned_ops: pre_scanned,
                });
            };
            obj_scales.push(scale);
            obj_new_offsets.push(new_offset);
        }

        let mut cost_updates: Vec<(usize, usize, i128)> = Vec::new();
        for &(k_u32, coeff_k) in &terms {
            let a_k = coeff_k.get();
            for (obj_idx, &scale) in obj_scales.iter().enumerate() {
                pre_scanned = pre_scanned.saturating_add(1);
                let k_cost = self.col_cost(obj_idx, k_u32 as usize)?;
                let Some(new_c) = scale
                    .checked_mul(i128::from(a_k))
                    .and_then(|sub| k_cost.checked_sub(sub))
                else {
                    return Ok(super::PivotOutcome::Kept {
                        scanned_ops: pre_scanned,
                    });
                };
                if new_c.abs() > coeff_limit {
                    return Ok(super::PivotOutcome::Kept {
                        scanned_ops: pre_scanned,
                    });
                }
                if new_c != k_cost {
                    cost_updates.push((obj_idx, k_u32 as usize, new_c));
                }
            }
        }
        let terms: Vec<(column::Id, term::Coefficient)> = terms
            .into_iter()
            .map(|(k_u32, coeff_k)| (column::Id::new(k_u32), coeff_k))
            .collect();

        let mut doubleton_col_k: Option<(u32, working::ColState)> = None;
        if pivot.freedom == super::PivotFreedom::BoundedDoubleton {
            if row_terms.len() != 2 || !self.is_single_objective() {
                return Ok(super::PivotOutcome::Kept {
                    scanned_ops: pre_scanned,
                });
            }
            let Some(&(k_u32, a_k)) = row_terms.iter().find(|&&(c, _)| c != e_u32) else {
                return Ok(super::PivotOutcome::Kept {
                    scanned_ops: pre_scanned,
                });
            };
            let Some(col_k) = self.cols.get(k_u32 as usize).copied() else {
                return Ok(super::PivotOutcome::Kept {
                    scanned_ops: pre_scanned,
                });
            };
            if !col_k.status.is_alive() || k_u32 == e_u32 {
                return Ok(super::PivotOutcome::Kept {
                    scanned_ops: pre_scanned,
                });
            }
            let s_e = i128::from(a_e.signum());
            let abs_e = i128::from(a_e.unsigned_abs());
            let Some(d) = s_e.checked_mul(i128::from(rhs)) else {
                return Ok(super::PivotOutcome::Kept {
                    scanned_ops: pre_scanned,
                });
            };
            let Some(c) = s_e.checked_mul(i128::from(a_k)).and_then(i128::checked_neg) else {
                return Ok(super::PivotOutcome::Kept {
                    scanned_ops: pre_scanned,
                });
            };
            if c == 0 {
                return Ok(super::PivotOutcome::Kept {
                    scanned_ops: pre_scanned,
                });
            }
            let new_k_cost = cost_updates
                .iter()
                .find(|&&(obj_idx, idx, _)| obj_idx == 0 && idx == k_u32 as usize)
                .map_or(col_k.cost, |&(_, _, val)| val);
            let Some(new_col_k) =
                super::transfer_doubleton_bounds_scaled(col_e, col_k, abs_e, c, d, new_k_cost)
            else {
                return Ok(super::PivotOutcome::Kept {
                    scanned_ops: pre_scanned,
                });
            };
            if !new_col_k.steering.lower.is_steering()
                && !new_col_k.steering.upper.is_steering()
                && new_col_k.lower > new_col_k.upper
            {
                return Ok(super::PivotOutcome::Infeasible);
            }
            if !column::Bounds::admits(i128::from(new_col_k.lower))
                || !column::Bounds::admits(i128::from(new_col_k.upper))
            {
                return Ok(super::PivotOutcome::Kept {
                    scanned_ops: pre_scanned,
                });
            }
            doubleton_col_k = Some((k_u32, new_col_k));
        }

        let Some(e_rows) = self.col_rows.get(e_u32 as usize) else {
            return Ok(super::PivotOutcome::Kept {
                scanned_ops: pre_scanned,
            });
        };
        let mut other_rows = Vec::new();
        let mut scanned_ops =
            pre_scanned.saturating_add(u64::try_from(e_rows.len()).unwrap_or(u64::MAX));
        for &r2_u32 in e_rows {
            if r2_u32 == r_u32 {
                continue;
            }
            if let Some(r2) = self.rows.get(r2_u32 as usize)
                && r2.status.is_alive()
                && let Some(coeff_e) = r2.coefficient(e_u32)
                && coeff_e != 0
            {
                other_rows.push((r2_u32, coeff_e));
            }
        }

        let mut edits = Vec::with_capacity(other_rows.len());
        let mut net_fill = -(isize::try_from(row_terms.len()).unwrap_or(isize::MAX));
        let mut prop_ops = u64::try_from(row_terms.len()).unwrap_or(u64::MAX);

        for (r2_u32, coeff_e) in other_rows {
            let r2_idx = r2_u32 as usize;
            let Some(r2) = self.rows.get(r2_idx) else {
                return Ok(super::PivotOutcome::Kept { scanned_ops });
            };
            scanned_ops = scanned_ops.saturating_add(
                u64::try_from(r2.entries.len().saturating_add(row_terms.len())).unwrap_or(u64::MAX),
            );
            let g = integer::gcd_u64(a_e.unsigned_abs(), coeff_e.unsigned_abs());
            if g == 0 {
                return Ok(super::PivotOutcome::Kept { scanned_ops });
            }
            let m_e = i128::from(a_e.unsigned_abs() / g);
            if m_e > max_mult {
                return Ok(super::PivotOutcome::Kept { scanned_ops });
            }
            let m_2 = i128::from(coeff_e) / i128::from(g);
            let Some(mult_r) = i128::from(a_e.signum()).checked_mul(m_2) else {
                return Ok(super::PivotOutcome::Kept { scanned_ops });
            };
            if mult_r.abs() > max_mult && (m_e > 1 || pivot_max_abs > a_i128.abs()) {
                return Ok(super::PivotOutcome::Kept { scanned_ops });
            }

            let Some(merged) =
                super::merge_row_entries(&r2.entries, row_terms, e_u32, m_e, mult_r, &self.cols)
            else {
                return Ok(super::PivotOutcome::Kept { scanned_ops });
            };

            let shift_side = |side: Option<i64>| -> working::BoundUpdate<i128> {
                match side {
                    None => working::BoundUpdate::Unbounded,
                    Some(v) => {
                        let Some(lhs) = m_e.checked_mul(i128::from(v)) else {
                            return working::BoundUpdate::Rejected;
                        };
                        let Some(rhs_term) = mult_r.checked_mul(i128::from(rhs)) else {
                            return working::BoundUpdate::Rejected;
                        };
                        match lhs.checked_sub(rhs_term) {
                            Some(shifted) => working::BoundUpdate::Finite(shifted),
                            None => working::BoundUpdate::Rejected,
                        }
                    }
                }
            };
            let mut new_lo_i128 = match shift_side(r2.lower) {
                working::BoundUpdate::Unbounded => None,
                working::BoundUpdate::Finite(v) => Some(v),
                working::BoundUpdate::Rejected => {
                    return Ok(super::PivotOutcome::Kept { scanned_ops });
                }
            };
            let mut new_hi_i128 = match shift_side(r2.upper) {
                working::BoundUpdate::Unbounded => None,
                working::BoundUpdate::Finite(v) => Some(v),
                working::BoundUpdate::Rejected => {
                    return Ok(super::PivotOutcome::Kept { scanned_ops });
                }
            };

            let mut row_g = merged.entries.iter().fold(0_u128, |acc, &(_, v)| {
                integer::gcd_u128(acc, v.unsigned_abs())
            });
            if row_g > 1 {
                if let Some(lo) = new_lo_i128 {
                    row_g = integer::gcd_u128(row_g, lo.unsigned_abs());
                }
                if let Some(hi) = new_hi_i128 {
                    row_g = integer::gcd_u128(row_g, hi.unsigned_abs());
                }
            }
            let div_g = if row_g > 1 {
                let Ok(g_i128) = i128::try_from(row_g) else {
                    return Ok(super::PivotOutcome::Kept { scanned_ops });
                };
                g_i128
            } else {
                1
            };

            if div_g > 1 {
                new_lo_i128 = new_lo_i128.map(|v| v / div_g);
                new_hi_i128 = new_hi_i128.map(|v| v / div_g);
            }

            let bound_from_i128 = |val: Option<i128>| -> working::BoundUpdate<i64> {
                match val {
                    None => working::BoundUpdate::Unbounded,
                    Some(v) => {
                        if !column::Bounds::admits(v) {
                            return working::BoundUpdate::Rejected;
                        }
                        match i64::try_from(v) {
                            Ok(val) => working::BoundUpdate::Finite(val),
                            Err(_) => working::BoundUpdate::Rejected,
                        }
                    }
                }
            };
            let new_lo = match bound_from_i128(new_lo_i128) {
                working::BoundUpdate::Unbounded => None,
                working::BoundUpdate::Finite(v) => Some(v),
                working::BoundUpdate::Rejected => {
                    return Ok(super::PivotOutcome::Kept { scanned_ops });
                }
            };
            let new_hi = match bound_from_i128(new_hi_i128) {
                working::BoundUpdate::Unbounded => None,
                working::BoundUpdate::Finite(v) => Some(v),
                working::BoundUpdate::Rejected => {
                    return Ok(super::PivotOutcome::Kept { scanned_ops });
                }
            };
            if let (Some(lo), Some(hi)) = (new_lo, new_hi)
                && lo > hi
            {
                return Ok(super::PivotOutcome::Infeasible);
            }

            let mut new_entries = Vec::with_capacity(merged.entries.len());
            let mut new_max_abs = 0_i128;
            for (c_u32, val) in merged.entries {
                let norm = if div_g > 1 { val / div_g } else { val };
                if norm.abs() > coeff_limit {
                    return Ok(super::PivotOutcome::Kept { scanned_ops });
                }
                let Ok(norm_i64) = i64::try_from(norm) else {
                    return Ok(super::PivotOutcome::Kept { scanned_ops });
                };
                new_max_abs = new_max_abs.max(norm.abs());
                new_entries.push((c_u32, norm_i64));
            }
            let ref_max = merged.old_max_abs.max(pivot_max_abs).max(1);
            if new_max_abs > ref_max.saturating_mul(max_mult)
                || new_max_abs > pivot.initial_max_abs.saturating_mul(max_mult)
            {
                return Ok(super::PivotOutcome::Kept { scanned_ops });
            }

            let act = match doubleton_col_k {
                Some((k_u32, new_col_k)) => {
                    self.row_activity_with(&new_entries, (k_u32, new_col_k))
                }
                None => self.row_activity(&new_entries),
            };
            let Some(act) = act else {
                return Ok(super::PivotOutcome::Kept { scanned_ops });
            };
            if (act.lower_freedom.is_bounded() && i64::try_from(act.min).is_err())
                || (act.upper_freedom.is_bounded() && i64::try_from(act.max).is_err())
            {
                return Ok(super::PivotOutcome::Kept { scanned_ops });
            }
            if (act.upper_freedom.is_bounded() && new_lo.is_some_and(|lo| act.max < i128::from(lo)))
                || (act.lower_freedom.is_bounded()
                    && new_hi.is_some_and(|hi| act.min > i128::from(hi)))
            {
                return Ok(super::PivotOutcome::Infeasible);
            }

            let delta_len = isize::try_from(new_entries.len()).unwrap_or(isize::MAX)
                - isize::try_from(merged.old_live_len).unwrap_or(isize::MAX);
            net_fill = net_fill.saturating_add(delta_len);
            prop_ops = prop_ops.saturating_add(
                u64::try_from(new_entries.len().saturating_add(merged.old_live_len))
                    .unwrap_or(u64::MAX),
            );
            edits.push(RowEdit {
                r2_idx,
                lower: new_lo,
                upper: new_hi,
                entries: new_entries,
                deg_deltas: merged.deg_deltas,
                inserted_cols: merged.inserted_cols,
            });
        }

        if net_fill > pivot.config.aggr_max_net_fill {
            return Ok(super::PivotOutcome::Kept { scanned_ops });
        }
        let added_nnz = usize::try_from(net_fill.max(0)).unwrap_or(usize::MAX);
        if added_nnz > pivot.remaining_fill_budget {
            return Ok(super::PivotOutcome::Kept { scanned_ops });
        }

        for edit in edits {
            if let Some(row_mut) = self.rows.get_mut(edit.r2_idx) {
                row_mut.lower = edit.lower;
                row_mut.upper = edit.upper;
                row_mut.entries = edit.entries;
            }
            let r2_u32_opt = u32::try_from(edit.r2_idx).ok();
            for (c_u32, delta) in edit.deg_deltas {
                if let Some(deg) = self.col_deg.get_mut(c_u32 as usize) {
                    if delta > 0 {
                        *deg = deg.saturating_add(1);
                    } else if delta < 0 {
                        *deg = deg.saturating_sub(1);
                    }
                }
                if delta < 0
                    && let Some(r2_u32) = r2_u32_opt
                    && let Some(list) = self.col_rows.get_mut(c_u32 as usize)
                {
                    list.retain(|&r| r != r2_u32);
                }
            }
            if let Some(r2_u32) = r2_u32_opt {
                for c_u32 in edit.inserted_cols {
                    if let Some(list) = self.col_rows.get_mut(c_u32 as usize)
                        && !list.contains(&r2_u32)
                    {
                        list.push(r2_u32);
                    }
                }
            }
        }
        if let Some((k_u32, new_col_k)) = doubleton_col_k {
            if let Some(slot_k) = self.cols.get_mut(k_u32 as usize) {
                *slot_k = new_col_k;
            }
            if !new_col_k.steering.lower.is_steering()
                && !new_col_k.steering.upper.is_steering()
                && new_col_k.lower == new_col_k.upper
            {
                self.pending_fixes = working::PendingFixes::Needed;
            }
        }
        for (obj_idx, k_idx, new_c) in cost_updates {
            self.set_col_cost(obj_idx, k_idx, new_c);
        }
        self.zero_col_all_costs(e_u32 as usize);
        self.eliminate_row(r_idx);
        if let Some(slot_e) = self.cols.get_mut(e_u32 as usize) {
            slot_e.status = working::EntityStatus::Eliminated;
        }
        if let Some(deg) = self.col_deg.get_mut(e_u32 as usize) {
            *deg = 0;
        }
        if let Some(&first_off) = obj_new_offsets.first() {
            self.obj_offset = first_off;
        }
        for (extra_idx, dst) in self.extra_offsets.iter_mut().enumerate() {
            if let Some(&off) = obj_new_offsets.get(extra_idx + 1) {
                *dst = off;
            }
        }
        self.steps.push(singletons::build_substitution_reduction(
            e_u32,
            r_u32,
            presolve::RowRestSide::Lower,
            a_e,
            rhs,
            terms,
        ));
        if row_terms.len() == 2 {
            self.stats.columns.doubletons = self.stats.columns.doubletons.saturating_add(1);
        } else {
            self.stats.columns.aggregations = self.stats.columns.aggregations.saturating_add(1);
        }
        Ok(super::PivotOutcome::Eliminated {
            added_nnz,
            prop_ops,
        })
    }
}
