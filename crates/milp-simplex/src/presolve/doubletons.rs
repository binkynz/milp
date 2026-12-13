//! Free, dual, and inequality column singleton and general multi-term equality aggregation.
//!
//! # References
//!
//! - Erling D. Andersen, Knud D. Andersen (1995). Presolving in linear programming. Mathematical Programming 71(2):221-245.
//! - Tobias Achterberg, Robert E. Bixby, Zonghao Gu, Edward Rothberg, Dieter Weninger (2020). Presolve reductions in mixed integer programming. INFORMS Journal on Computing 32(2):473-506.

use std::cmp::Ordering;
use std::sync::atomic::AtomicBool;

use milp_core::clock;

use crate::model::{column, row, term};
use crate::presolve::{self, working};

#[derive(Clone, Copy)]
struct PivotCandidate {
    is_non_unit: bool,
    not_doubly_free: bool,
    worst_fill: usize,
    abs_coeff: u64,
    col: u32,
    coeff: i64,
    is_implied_free: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PivotOutcome {
    Eliminated { added_nnz: usize, prop_ops: u64 },
    Kept { scanned_ops: u64 },
    Infeasible,
}

struct RowEdit {
    r2_idx: usize,
    lower: Option<i64>,
    upper: Option<i64>,
    entries: Vec<(u32, i64)>,
    deg_deltas: Vec<(u32, i8)>,
    inserted_cols: Vec<u32>,
}

struct MergeResult {
    entries: Vec<(u32, i128)>,
    deg_deltas: Vec<(u32, i8)>,
    inserted_cols: Vec<u32>,
    old_live_len: usize,
    old_max_abs: i128,
}

impl working::Working {
    pub(super) fn eliminate_free_col_singletons(&mut self) -> u64 {
        let mut scanned = 0_u64;
        let coeff_limit = i128::from(term::Coefficient::LIMIT);
        for c_idx in 0..self.cols.len() {
            scanned = scanned.saturating_add(1);
            if self.col_deg.get(c_idx).copied().unwrap_or(0) != 1 {
                continue;
            }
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
            if a_col == 0 {
                continue;
            }
            if !self.is_col_implied_free_in_eq(col, &row.entries, c_u32, rhs, a_col) {
                continue;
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
            if self.col_deg.get(c_idx).copied().unwrap_or(0) != 1 {
                continue;
            }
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
            if a_col == 0 {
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

    fn is_col_implied_free_in_eq(
        &self,
        col: working::ColState,
        entries: &[(u32, i64)],
        c_u32: u32,
        rhs: i64,
        a_col: i64,
    ) -> bool {
        if col.steering.lower.is_steering() && col.steering.upper.is_steering() {
            return true;
        }
        let Some((rest_min, rest_max, rest_lo_freedom, rest_hi_freedom)) =
            self.singleton_rest_activity(entries, c_u32)
        else {
            return false;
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
        (col.steering.lower.is_steering() || implied_lo)
            && (col.steering.upper.is_steering() || implied_hi)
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
        self.eliminate_row(r_u32 as usize);
        if let Some(slot) = self.cols.get_mut(c_u32 as usize) {
            slot.status = working::EntityStatus::Eliminated;
        }
        if let Some(deg) = self.col_deg.get_mut(c_u32 as usize) {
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
        self.steps.push(build_substitution_reduction(
            c_u32, r_u32, row_side, a_col, rhs, terms,
        ));
        true
    }

    pub(super) fn aggregate_equalities(
        &mut self,
        config: presolve::PresolveConfig,
        cancel: Option<&AtomicBool>,
        clock: &mut clock::DetClock,
    ) -> working::WorkingStatus {
        let initial_nnz: usize = self
            .rows
            .iter()
            .filter(|r| r.status.is_alive())
            .map(|r| r.entries.len())
            .sum();
        let max_total_fill = initial_nnz / 4;
        let mut cumulative_added_nnz = 0_usize;

        for r_idx in 0..self.rows.len() {
            if working::cancel_state(cancel) == working::CancelState::Cancelled {
                return working::WorkingStatus::Cancelled;
            }
            if clock.is_frame_expired() {
                break;
            }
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
            clock.record(
                clock::CounterFamily::Scan,
                u64::try_from(row.entries.len()).unwrap_or(u64::MAX),
            );

            let mut row_terms: Vec<(u32, i64)> = row
                .entries
                .iter()
                .copied()
                .filter(|&(c, a)| {
                    a != 0
                        && self
                            .cols
                            .get(c as usize)
                            .is_some_and(|col| col.status.is_alive())
                })
                .collect();
            if row_terms.len() < 2 {
                continue;
            }
            if !row_terms.is_sorted_by(|a, b| a.0 < b.0) {
                row_terms.sort_unstable_by_key(|&(c, _)| c);
            }

            let num_objs = self.num_objectives();
            let mut candidates = Vec::with_capacity(row_terms.len());
            for &(e_u32, a_e) in &row_terms {
                let Some(col_e) = self.cols.get(e_u32 as usize).copied() else {
                    continue;
                };
                if !col_e.status.is_alive() {
                    continue;
                }
                let a_i128 = i128::from(a_e);
                let obj_divisible = (0..num_objs)
                    .all(|obj_idx| self.col_cost(obj_idx, e_u32 as usize) % a_i128 == 0);
                if !obj_divisible {
                    continue;
                }
                let is_doubly_free =
                    col_e.steering.lower.is_steering() && col_e.steering.upper.is_steering();
                let is_implied_free = is_doubly_free
                    || self.is_col_implied_free_in_eq(col_e, &row_terms, e_u32, rhs, a_e);
                let is_doubleton = row_terms.len() == 2 && self.is_single_objective();
                if !is_implied_free && !is_doubleton {
                    continue;
                }
                let c_deg = self.col_deg.get(e_u32 as usize).copied().unwrap_or(0) as usize;
                let worst_fill = (row_terms.len() - 1).saturating_mul(c_deg.saturating_sub(1));
                candidates.push(PivotCandidate {
                    is_non_unit: a_e.abs() != 1,
                    not_doubly_free: !is_doubly_free,
                    worst_fill,
                    abs_coeff: a_e.unsigned_abs(),
                    col: e_u32,
                    coeff: a_e,
                    is_implied_free,
                });
            }
            candidates.sort_unstable_by_key(|cand| {
                (
                    cand.is_non_unit,
                    cand.not_doubly_free,
                    cand.worst_fill,
                    cand.abs_coeff,
                    cand.col,
                )
            });

            let remaining_fill_budget = max_total_fill.saturating_sub(cumulative_added_nnz);
            for cand in candidates {
                match self.substitute_equality_pivot(
                    r_idx,
                    rhs,
                    &row_terms,
                    (cand.col, cand.coeff),
                    cand.is_implied_free,
                    config,
                    remaining_fill_budget,
                    None,
                    false,
                ) {
                    PivotOutcome::Eliminated {
                        added_nnz,
                        prop_ops,
                    } => {
                        cumulative_added_nnz = cumulative_added_nnz.saturating_add(added_nnz);
                        if prop_ops > 0 {
                            clock.record(clock::CounterFamily::Propagation, prop_ops);
                        }
                        break;
                    }
                    PivotOutcome::Kept { scanned_ops } => {
                        if scanned_ops > 0 {
                            clock.record(clock::CounterFamily::Scan, scanned_ops);
                        }
                    }
                    PivotOutcome::Infeasible => {
                        return working::WorkingStatus::Infeasible;
                    }
                }
            }
        }
        working::WorkingStatus::Ready
    }

    #[cfg(test)]
    pub(super) fn try_substitute_doubleton(
        &mut self,
        r_idx: usize,
        rhs: i64,
        elim: (u32, i64),
        keep: (u32, i64),
        max_other_degree: usize,
    ) -> working::SingletonOutcome {
        let mut row_terms = [elim, keep];
        if row_terms[0].0 > row_terms[1].0 {
            row_terms.swap(0, 1);
        }
        match self.substitute_equality_pivot(
            r_idx,
            rhs,
            &row_terms,
            elim,
            false,
            presolve::PresolveConfig::default(),
            usize::MAX,
            Some(max_other_degree),
            true,
        ) {
            PivotOutcome::Eliminated { .. } => working::SingletonOutcome::Eliminated,
            PivotOutcome::Kept { .. } => working::SingletonOutcome::Kept,
            PivotOutcome::Infeasible => working::SingletonOutcome::Infeasible,
        }
    }

    #[expect(clippy::too_many_arguments)]
    fn substitute_equality_pivot(
        &mut self,
        r_idx: usize,
        rhs: i64,
        row_terms: &[(u32, i64)],
        elim: (u32, i64),
        is_implied_free: bool,
        config: presolve::PresolveConfig,
        remaining_fill_budget: usize,
        max_other_degree: Option<usize>,
        check_partner_deg: bool,
    ) -> PivotOutcome {
        let (e_u32, a_e) = elim;
        let Ok(r_u32) = u32::try_from(r_idx) else {
            return PivotOutcome::Kept { scanned_ops: 0 };
        };
        let Some(col_e) = self.cols.get(e_u32 as usize).copied() else {
            return PivotOutcome::Kept { scanned_ops: 0 };
        };
        if !col_e.status.is_alive() || a_e == 0 {
            return PivotOutcome::Kept { scanned_ops: 0 };
        }

        let coeff_limit = i128::from(term::Coefficient::LIMIT);
        let a_i128 = i128::from(a_e);
        let num_objs = self.num_objectives();
        let mut obj_scales = Vec::with_capacity(num_objs);
        let mut obj_new_offsets = Vec::with_capacity(num_objs);
        for obj_idx in 0..num_objs {
            let col_cost = self.col_cost(obj_idx, e_u32 as usize);
            if col_cost % a_i128 != 0 {
                return PivotOutcome::Kept { scanned_ops: 0 };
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
                return PivotOutcome::Kept { scanned_ops: 0 };
            };
            obj_scales.push(scale);
            obj_new_offsets.push(new_offset);
        }

        let mut cost_updates: Vec<(usize, usize, i128)> = Vec::new();
        let mut terms = Vec::with_capacity(row_terms.len().saturating_sub(1));
        let mut pivot_max_abs = a_i128.abs();
        for &(k_u32, a_k) in row_terms {
            if k_u32 == e_u32 {
                continue;
            }
            let Some(k_col) = self.cols.get(k_u32 as usize) else {
                return PivotOutcome::Kept { scanned_ops: 0 };
            };
            if !k_col.status.is_alive() {
                return PivotOutcome::Kept { scanned_ops: 0 };
            }
            let Ok(coeff_k) = term::Coefficient::try_from(a_k) else {
                return PivotOutcome::Kept { scanned_ops: 0 };
            };
            pivot_max_abs = pivot_max_abs.max(i128::from(a_k).abs());
            for (obj_idx, &scale) in obj_scales.iter().enumerate() {
                let k_cost = self.col_cost(obj_idx, k_u32 as usize);
                let Some(new_c) = scale
                    .checked_mul(i128::from(a_k))
                    .and_then(|sub| k_cost.checked_sub(sub))
                else {
                    return PivotOutcome::Kept { scanned_ops: 0 };
                };
                if new_c.abs() > coeff_limit {
                    return PivotOutcome::Kept { scanned_ops: 0 };
                }
                if new_c != k_cost {
                    cost_updates.push((obj_idx, k_u32 as usize, new_c));
                }
            }
            terms.push((column::Id::new(k_u32), coeff_k));
        }

        let mut doubleton_col_k: Option<(u32, working::ColState)> = None;
        if row_terms.len() == 2 && !is_implied_free {
            if !self.is_single_objective() {
                return PivotOutcome::Kept { scanned_ops: 0 };
            }
            let Some(&(k_u32, a_k)) = row_terms.iter().find(|&&(c, _)| c != e_u32) else {
                return PivotOutcome::Kept { scanned_ops: 0 };
            };
            let Some(col_k) = self.cols.get(k_u32 as usize).copied() else {
                return PivotOutcome::Kept { scanned_ops: 0 };
            };
            if !col_k.status.is_alive() || k_u32 == e_u32 {
                return PivotOutcome::Kept { scanned_ops: 0 };
            }
            if check_partner_deg
                && self
                    .col_deg
                    .get(k_u32 as usize)
                    .copied()
                    .unwrap_or(u32::MAX)
                    > 4
            {
                return PivotOutcome::Kept { scanned_ops: 0 };
            }
            let s_e = i128::from(a_e.signum());
            let abs_e = i128::from(a_e.unsigned_abs());
            let Some(d) = s_e.checked_mul(i128::from(rhs)) else {
                return PivotOutcome::Kept { scanned_ops: 0 };
            };
            let Some(c) = s_e.checked_mul(i128::from(a_k)).and_then(i128::checked_neg) else {
                return PivotOutcome::Kept { scanned_ops: 0 };
            };
            if c == 0 {
                return PivotOutcome::Kept { scanned_ops: 0 };
            }
            let new_k_cost = cost_updates
                .iter()
                .find(|&&(obj_idx, idx, _)| obj_idx == 0 && idx == k_u32 as usize)
                .map_or(col_k.cost, |&(_, _, val)| val);
            let Some(new_col_k) =
                transfer_doubleton_bounds_scaled(col_e, col_k, abs_e, c, d, new_k_cost)
            else {
                return PivotOutcome::Kept { scanned_ops: 0 };
            };
            if !new_col_k.steering.lower.is_steering()
                && !new_col_k.steering.upper.is_steering()
                && new_col_k.lower > new_col_k.upper
            {
                return PivotOutcome::Infeasible;
            }
            if !column::Bounds::admits(i128::from(new_col_k.lower))
                || !column::Bounds::admits(i128::from(new_col_k.upper))
            {
                return PivotOutcome::Kept { scanned_ops: 0 };
            }
            doubleton_col_k = Some((k_u32, new_col_k));
        }

        let Some(e_rows) = self.col_rows.get(e_u32 as usize) else {
            return PivotOutcome::Kept { scanned_ops: 0 };
        };
        let mut other_rows = Vec::new();
        let mut scanned_ops = u64::try_from(e_rows.len()).unwrap_or(u64::MAX);
        for &r2_u32 in e_rows {
            if r2_u32 == r_u32 {
                continue;
            }
            if let Some(r2) = self.rows.get(r2_u32 as usize)
                && r2.status.is_alive()
                && let Ok(pos) = r2.entries.binary_search_by_key(&e_u32, |&(c, _)| c)
                && let Some(&(_, coeff_e)) = r2.entries.get(pos)
                && coeff_e != 0
            {
                if max_other_degree.is_some_and(|max_deg| other_rows.len() >= max_deg) {
                    return PivotOutcome::Kept { scanned_ops };
                }
                other_rows.push((r2_u32, coeff_e));
            }
        }
        if !other_rows.is_empty() && max_other_degree.is_some() {
            // Legacy doubleton test guard: skip degree > 0 when partner coeff != +-1.
            if let Some((_, _)) = doubleton_col_k
                && let Some(&(_, a_k)) = row_terms.iter().find(|&&(c, _)| c != e_u32)
                && a_k.abs() != 1
            {
                return PivotOutcome::Kept { scanned_ops };
            }
        }

        let max_mult = i128::from(config.aggr_max_pivot_mult.max(1));
        let mut edits = Vec::with_capacity(other_rows.len());
        let mut net_fill = -(isize::try_from(row_terms.len()).unwrap_or(isize::MAX));
        let mut prop_ops = u64::try_from(row_terms.len()).unwrap_or(u64::MAX);

        for (r2_u32, coeff_e) in other_rows {
            let r2_idx = r2_u32 as usize;
            let Some(r2) = self.rows.get(r2_idx) else {
                return PivotOutcome::Kept { scanned_ops };
            };
            scanned_ops = scanned_ops.saturating_add(
                u64::try_from(r2.entries.len().saturating_add(row_terms.len())).unwrap_or(u64::MAX),
            );
            let g = working::gcd_u64(a_e.unsigned_abs(), coeff_e.unsigned_abs());
            if g == 0 {
                return PivotOutcome::Kept { scanned_ops };
            }
            let m_e = i128::from(a_e.unsigned_abs() / g);
            if m_e > 1 && m_e > max_mult {
                return PivotOutcome::Kept { scanned_ops };
            }
            let m_2 = i128::from(coeff_e) / i128::from(g);
            let s_e = i128::from(a_e.signum());
            let Some(mult_r) = s_e.checked_mul(m_2) else {
                return PivotOutcome::Kept { scanned_ops };
            };

            let Some(merged) =
                merge_row_entries(&r2.entries, row_terms, e_u32, m_e, mult_r, &self.cols)
            else {
                return PivotOutcome::Kept { scanned_ops };
            };

            let shift_side = |side: Option<i64>| -> Option<Option<i128>> {
                match side {
                    None => Some(None),
                    Some(v) => {
                        let shifted = m_e
                            .checked_mul(i128::from(v))?
                            .checked_sub(mult_r.checked_mul(i128::from(rhs))?)?;
                        Some(Some(shifted))
                    }
                }
            };
            let (Some(mut new_lo_i128), Some(mut new_hi_i128)) =
                (shift_side(r2.lower), shift_side(r2.upper))
            else {
                return PivotOutcome::Kept { scanned_ops };
            };

            let mut row_g = merged.entries.iter().fold(0_u128, |acc, &(_, v)| {
                working::gcd_u128(acc, v.unsigned_abs())
            });
            if row_g > 1 {
                if let Some(lo) = new_lo_i128 {
                    row_g = working::gcd_u128(row_g, lo.unsigned_abs());
                }
                if let Some(hi) = new_hi_i128 {
                    row_g = working::gcd_u128(row_g, hi.unsigned_abs());
                }
            }
            let div_g = if row_g > 1 {
                let Ok(g_i128) = i128::try_from(row_g) else {
                    return PivotOutcome::Kept { scanned_ops };
                };
                g_i128
            } else {
                1
            };

            if div_g > 1 {
                new_lo_i128 = new_lo_i128.map(|v| v / div_g);
                new_hi_i128 = new_hi_i128.map(|v| v / div_g);
            }

            let bound_from_i128 = |val: Option<i128>| -> Option<Option<i64>> {
                match val {
                    None => Some(None),
                    Some(v) => {
                        if !column::Bounds::admits(v) {
                            return None;
                        }
                        Some(Some(i64::try_from(v).ok()?))
                    }
                }
            };
            let (Some(new_lo), Some(new_hi)) =
                (bound_from_i128(new_lo_i128), bound_from_i128(new_hi_i128))
            else {
                return PivotOutcome::Kept { scanned_ops };
            };
            if let (Some(lo), Some(hi)) = (new_lo, new_hi)
                && lo > hi
            {
                return PivotOutcome::Infeasible;
            }

            let mut new_entries = Vec::with_capacity(merged.entries.len());
            let mut new_max_abs = 0_i128;
            for (c_u32, val) in merged.entries {
                let norm = if div_g > 1 { val / div_g } else { val };
                if norm.abs() > coeff_limit {
                    return PivotOutcome::Kept { scanned_ops };
                }
                let Ok(norm_i64) = i64::try_from(norm) else {
                    return PivotOutcome::Kept { scanned_ops };
                };
                new_max_abs = new_max_abs.max(norm.abs());
                new_entries.push((c_u32, norm_i64));
            }
            if m_e > 1 {
                let ref_max = merged.old_max_abs.max(pivot_max_abs).max(1);
                if new_max_abs > ref_max.saturating_mul(max_mult) {
                    return PivotOutcome::Kept { scanned_ops };
                }
            }

            let act = match doubleton_col_k {
                Some((k_u32, new_col_k)) => {
                    self.row_activity_with(&new_entries, (k_u32, new_col_k))
                }
                None => self.row_activity(&new_entries),
            };
            let Some(act) = act else {
                return PivotOutcome::Kept { scanned_ops };
            };
            if (act.lower_freedom.is_bounded() && i64::try_from(act.min).is_err())
                || (act.upper_freedom.is_bounded() && i64::try_from(act.max).is_err())
            {
                return PivotOutcome::Kept { scanned_ops };
            }
            if (act.upper_freedom.is_bounded() && new_lo.is_some_and(|lo| act.max < i128::from(lo)))
                || (act.lower_freedom.is_bounded()
                    && new_hi.is_some_and(|hi| act.min > i128::from(hi)))
            {
                return PivotOutcome::Infeasible;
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

        if net_fill > config.aggr_max_net_fill {
            return PivotOutcome::Kept { scanned_ops };
        }
        let added_nnz = usize::try_from(net_fill.max(0)).unwrap_or(usize::MAX);
        if added_nnz > remaining_fill_budget {
            return PivotOutcome::Kept { scanned_ops };
        }

        for edit in edits {
            if let Some(row_mut) = self.rows.get_mut(edit.r2_idx) {
                row_mut.lower = edit.lower;
                row_mut.upper = edit.upper;
                row_mut.entries = edit.entries;
            }
            for (c_u32, delta) in edit.deg_deltas {
                if let Some(deg) = self.col_deg.get_mut(c_u32 as usize) {
                    if delta > 0 {
                        *deg = deg.saturating_add(1);
                    } else if delta < 0 {
                        *deg = deg.saturating_sub(1);
                    }
                }
            }
            if let Ok(r2_u32) = u32::try_from(edit.r2_idx) {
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
        self.steps.push(build_substitution_reduction(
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
        PivotOutcome::Eliminated {
            added_nnz,
            prop_ops,
        }
    }
}

fn build_substitution_reduction(
    col_u32: u32,
    row_u32: u32,
    row_side: presolve::RowRestSide,
    coeff: i64,
    rhs: i64,
    terms: Vec<(column::Id, term::Coefficient)>,
) -> presolve::Reduction {
    let col = column::Id::new(col_u32);
    let row = row::Id::new(row_u32);
    match coeff {
        1 => presolve::Reduction::SubstitutedCol {
            col,
            row,
            row_side,
            coeff: presolve::UnitSign::Plus,
            rhs,
            terms,
        },
        -1 => presolve::Reduction::SubstitutedCol {
            col,
            row,
            row_side,
            coeff: presolve::UnitSign::Minus,
            rhs,
            terms,
        },
        other => presolve::Reduction::SubstitutedScaledCol {
            col,
            row,
            row_side,
            coeff: other,
            rhs,
            terms,
        },
    }
}

fn merge_row_entries(
    r2_entries: &[(u32, i64)],
    row_terms: &[(u32, i64)],
    elim_col: u32,
    m_e: i128,
    mult_r: i128,
    cols: &[working::ColState],
) -> Option<MergeResult> {
    let mut entries = Vec::with_capacity(r2_entries.len().saturating_add(row_terms.len()));
    let mut deg_deltas = Vec::new();
    let mut inserted_cols = Vec::new();
    let mut old_live_len = 0_usize;
    let mut old_max_abs = 0_i128;

    let mut i = 0_usize;
    let mut j = 0_usize;
    while i < r2_entries.len() || j < row_terms.len() {
        while let Some(&(c, a)) = r2_entries.get(i) {
            if c == elim_col {
                if a != 0
                    && cols
                        .get(c as usize)
                        .is_some_and(|col| col.status.is_alive())
                {
                    old_live_len = old_live_len.saturating_add(1);
                    old_max_abs = old_max_abs.max(i128::from(a).abs());
                }
                i += 1;
                continue;
            }
            if a == 0
                || !cols
                    .get(c as usize)
                    .is_some_and(|col| col.status.is_alive())
            {
                i += 1;
                continue;
            }
            break;
        }
        while let Some(&(c, a)) = row_terms.get(j) {
            if c == elim_col
                || a == 0
                || !cols
                    .get(c as usize)
                    .is_some_and(|col| col.status.is_alive())
            {
                j += 1;
                continue;
            }
            break;
        }

        let left = r2_entries.get(i).copied();
        let right = row_terms.get(j).copied();
        match (left, right) {
            (None, None) => break,
            (Some((c_i, b_i)), None) => {
                old_live_len = old_live_len.saturating_add(1);
                old_max_abs = old_max_abs.max(i128::from(b_i).abs());
                let new_val = m_e.checked_mul(i128::from(b_i))?;
                if new_val != 0 {
                    entries.push((c_i, new_val));
                } else {
                    deg_deltas.push((c_i, -1));
                }
                i += 1;
            }
            (None, Some((c_j, a_j))) => {
                let new_val = mult_r.checked_mul(i128::from(a_j))?.checked_neg()?;
                if new_val != 0 {
                    entries.push((c_j, new_val));
                    deg_deltas.push((c_j, 1));
                    inserted_cols.push(c_j);
                }
                j += 1;
            }
            (Some((c_i, b_i)), Some((c_j, a_j))) => match c_i.cmp(&c_j) {
                Ordering::Less => {
                    old_live_len = old_live_len.saturating_add(1);
                    old_max_abs = old_max_abs.max(i128::from(b_i).abs());
                    let new_val = m_e.checked_mul(i128::from(b_i))?;
                    if new_val != 0 {
                        entries.push((c_i, new_val));
                    } else {
                        deg_deltas.push((c_i, -1));
                    }
                    i += 1;
                }
                Ordering::Greater => {
                    let new_val = mult_r.checked_mul(i128::from(a_j))?.checked_neg()?;
                    if new_val != 0 {
                        entries.push((c_j, new_val));
                        deg_deltas.push((c_j, 1));
                        inserted_cols.push(c_j);
                    }
                    j += 1;
                }
                Ordering::Equal => {
                    old_live_len = old_live_len.saturating_add(1);
                    old_max_abs = old_max_abs.max(i128::from(b_i).abs());
                    let lhs = m_e.checked_mul(i128::from(b_i))?;
                    let sub = mult_r.checked_mul(i128::from(a_j))?;
                    let new_val = lhs.checked_sub(sub)?;
                    if new_val != 0 {
                        entries.push((c_i, new_val));
                    } else {
                        deg_deltas.push((c_i, -1));
                    }
                    i += 1;
                    j += 1;
                }
            },
        }
    }

    Some(MergeResult {
        entries,
        deg_deltas,
        inserted_cols,
        old_live_len,
        old_max_abs,
    })
}

fn transfer_doubleton_bounds_scaled(
    col_e: working::ColState,
    mut col_k: working::ColState,
    abs_e: i128,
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
        let bound = abs_e.checked_mul(i128::from(col_e.lower))?.checked_sub(d)?;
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
        let bound = abs_e.checked_mul(i128::from(col_e.upper))?.checked_sub(d)?;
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
