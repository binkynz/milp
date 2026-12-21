//! Row pruning, exact integer singleton rows, and activity bound propagation.

use milp_core::clock;

use crate::model::column;
use crate::presolve::{aggregate, working};

impl working::Working {
    pub(in crate::presolve) fn process_rows(&mut self) -> (working::WorkingStatus, u64) {
        let mut scanned = 0_u64;
        for r_idx in 0..self.rows.len() {
            scanned = scanned.saturating_add(1);
            let alive_and_pruned = {
                let Some(row) = self.rows.get_mut(r_idx) else {
                    continue;
                };
                if !row.status.is_alive() {
                    continue;
                }
                scanned =
                    scanned.saturating_add(u64::try_from(row.entries.len()).unwrap_or(u64::MAX));
                row.entries.retain(|&(c, _)| {
                    self.cols
                        .get(c as usize)
                        .is_some_and(|col| col.status.is_alive())
                });
                row.clone()
            };

            if alive_and_pruned.entries.is_empty() {
                if alive_and_pruned.lower.is_some_and(|lo| lo > 0)
                    || alive_and_pruned.upper.is_some_and(|hi| hi < 0)
                {
                    return (working::WorkingStatus::Infeasible, scanned);
                }
                if let Some(row) = self.rows.get_mut(r_idx) {
                    row.status = working::EntityStatus::Eliminated;
                }
                self.stats.rows.empty_rows = self.stats.rows.empty_rows.saturating_add(1);
                continue;
            }

            if let (Some(lo), Some(hi)) = (alive_and_pruned.lower, alive_and_pruned.upper)
                && lo > hi
            {
                return (working::WorkingStatus::Infeasible, scanned);
            }

            if alive_and_pruned.lower.is_none() && alive_and_pruned.upper.is_none() {
                self.eliminate_row(r_idx);
                self.stats.rows.redundant_rows = self.stats.rows.redundant_rows.saturating_add(1);
                continue;
            }

            if alive_and_pruned.entries.len() == 1 {
                if let Some(&(col_idx, coeff)) = alive_and_pruned.entries.first()
                    && coeff != 0
                {
                    match self.try_singleton_row(r_idx, col_idx, coeff, &alive_and_pruned) {
                        working::SingletonOutcome::Infeasible => {
                            return (working::WorkingStatus::Infeasible, scanned);
                        }
                        working::SingletonOutcome::Eliminated | working::SingletonOutcome::Kept => {
                        }
                    }
                }
                continue;
            }

            if let Some(act) = self.row_activity(&alive_and_pruned.entries) {
                if act.upper_freedom.is_bounded()
                    && alive_and_pruned
                        .lower
                        .is_some_and(|lo| act.max < i128::from(lo))
                    || act.lower_freedom.is_bounded()
                        && alive_and_pruned
                            .upper
                            .is_some_and(|hi| act.min > i128::from(hi))
                {
                    return (working::WorkingStatus::Infeasible, scanned);
                }
                let lo_redundant = alive_and_pruned
                    .lower
                    .is_none_or(|lo| act.lower_freedom.is_bounded() && act.min >= i128::from(lo));
                let hi_redundant = alive_and_pruned
                    .upper
                    .is_none_or(|hi| act.upper_freedom.is_bounded() && act.max <= i128::from(hi));
                if lo_redundant && hi_redundant {
                    self.eliminate_row(r_idx);
                    self.stats.rows.redundant_rows =
                        self.stats.rows.redundant_rows.saturating_add(1);
                    continue;
                }
                let forced_max = act.upper_freedom.is_bounded()
                    && alive_and_pruned
                        .lower
                        .is_some_and(|lo| act.max == i128::from(lo));
                let forced_min = act.lower_freedom.is_bounded()
                    && alive_and_pruned
                        .upper
                        .is_some_and(|hi| act.min == i128::from(hi));
                if forced_max || forced_min {
                    let mut all_fixed = true;
                    for &(c_u32, a) in &alive_and_pruned.entries {
                        let Some(col) = self.cols.get(c_u32 as usize).copied() else {
                            all_fixed = false;
                            continue;
                        };
                        let pick_upper = (forced_max && a > 0) || (forced_min && a < 0);
                        let target = if pick_upper { col.upper } else { col.lower };
                        if self.try_fix_var(c_u32, target, None) == super::FixOutcome::Skipped {
                            all_fixed = false;
                        }
                    }
                    if all_fixed {
                        self.eliminate_row(r_idx);
                        self.stats.rows.forcing_rows =
                            self.stats.rows.forcing_rows.saturating_add(1);
                    }
                }
            }
        }
        (working::WorkingStatus::Ready, scanned)
    }

    fn try_singleton_row(
        &mut self,
        r_idx: usize,
        col_idx: u32,
        coeff: i64,
        row: &working::RowState,
    ) -> working::SingletonOutcome {
        let a = i128::from(coeff);
        let div_exact = |side: i64| -> working::BoundUpdate<i64> {
            let v = i128::from(side);
            if v % a != 0 {
                return working::BoundUpdate::Rejected;
            }
            let q = v / a;
            if !column::Bounds::admits(q) {
                return working::BoundUpdate::Rejected;
            }
            match i64::try_from(q) {
                Ok(val) => working::BoundUpdate::Finite(val),
                Err(_) => working::BoundUpdate::Rejected,
            }
        };
        let (raw_lo, raw_hi) = if a > 0 {
            (row.lower, row.upper)
        } else {
            (row.upper, row.lower)
        };
        let cand_lo = match raw_lo {
            Some(side) => match div_exact(side) {
                working::BoundUpdate::Finite(q) => Some(q),
                working::BoundUpdate::Unbounded => None,
                working::BoundUpdate::Rejected => return working::SingletonOutcome::Kept,
            },
            None => None,
        };
        let cand_hi = match raw_hi {
            Some(side) => match div_exact(side) {
                working::BoundUpdate::Finite(q) => Some(q),
                working::BoundUpdate::Unbounded => None,
                working::BoundUpdate::Rejected => return working::SingletonOutcome::Kept,
            },
            None => None,
        };

        let Some(col) = self.cols.get_mut(col_idx as usize) else {
            return working::SingletonOutcome::Kept;
        };
        let mut updated = *col;
        if let Some(lo) = cand_lo {
            if updated.steering.lower.is_steering() {
                updated.steering.lower = column::SideRole::Owned;
                updated.lower = lo;
            } else {
                updated.lower = updated.lower.max(lo);
            }
        }
        if let Some(hi) = cand_hi {
            if updated.steering.upper.is_steering() {
                updated.steering.upper = column::SideRole::Owned;
                updated.upper = hi;
            } else {
                updated.upper = updated.upper.min(hi);
            }
        }
        if !updated.steering.lower.is_steering()
            && !updated.steering.upper.is_steering()
            && updated.lower > updated.upper
        {
            return working::SingletonOutcome::Infeasible;
        }
        if aggregate::keep_steered_strict(&mut updated) == working::StrictBounds::Infeasible {
            return working::SingletonOutcome::Kept;
        }
        *col = updated;

        let fixed_val = (!col.steering.lower.is_steering()
            && !col.steering.upper.is_steering()
            && col.lower == col.upper)
            .then_some(col.lower);
        self.eliminate_row(r_idx);
        self.stats.rows.singleton_rows = self.stats.rows.singleton_rows.saturating_add(1);
        if let Some(val) = fixed_val {
            let _ = self.try_fix_var(col_idx, val, None);
        }
        working::SingletonOutcome::Eliminated
    }

    pub(in crate::presolve) fn propagate_activity_bounds(
        &mut self,
        max_passes: u32,
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> working::WorkingStatus {
        let div_floor_i128 = |num: i128, den: i128| -> Option<i128> {
            let q = num.checked_div(den)?;
            let r = num.checked_rem(den)?;
            Some(if r < 0 { q.checked_sub(1)? } else { q })
        };
        let div_ceil_i128 = |num: i128, den: i128| -> Option<i128> {
            let q = num.checked_div(den)?;
            let r = num.checked_rem(den)?;
            Some(if r > 0 { q.checked_add(1)? } else { q })
        };

        for _pass in 0..max_passes {
            if working::cancel_state(cancel) == working::CancelState::Cancelled {
                return working::WorkingStatus::Cancelled;
            }
            if clock.is_frame_expired() {
                break;
            }
            let mut changed = false;
            let mut pass_scan = 0_u64;
            for r_idx in 0..self.rows.len() {
                let (row_lo, row_hi, entries) = {
                    let Some(row) = self.rows.get(r_idx) else {
                        continue;
                    };
                    if !row.status.is_alive()
                        || row.entries.is_empty()
                        || (row.lower.is_none() && row.upper.is_none())
                    {
                        continue;
                    }
                    (row.lower, row.upper, row.entries.clone())
                };
                pass_scan =
                    pass_scan.saturating_add(u64::try_from(entries.len()).unwrap_or(u64::MAX));

                let mut free_lo_count = 0_u32;
                let mut free_hi_count = 0_u32;
                let mut sum_lo = 0_i128;
                let mut sum_hi = 0_i128;
                let mut overflow_lo = false;
                let mut overflow_hi = false;

                for &(c_u32, a) in &entries {
                    let Some(col) = self.cols.get(c_u32 as usize).copied() else {
                        overflow_lo = true;
                        overflow_hi = true;
                        break;
                    };
                    if !col.status.is_alive() || a == 0 {
                        continue;
                    }
                    let a_i128 = i128::from(a);
                    let (lo_side, lo_val, hi_side, hi_val) = if a > 0 {
                        (
                            col.steering.lower.is_steering(),
                            col.lower,
                            col.steering.upper.is_steering(),
                            col.upper,
                        )
                    } else {
                        (
                            col.steering.upper.is_steering(),
                            col.upper,
                            col.steering.lower.is_steering(),
                            col.lower,
                        )
                    };
                    if lo_side {
                        free_lo_count = free_lo_count.saturating_add(1);
                    } else if !overflow_lo {
                        match a_i128
                            .checked_mul(i128::from(lo_val))
                            .and_then(|term| sum_lo.checked_add(term))
                        {
                            Some(next) => sum_lo = next,
                            None => overflow_lo = true,
                        }
                    }
                    if hi_side {
                        free_hi_count = free_hi_count.saturating_add(1);
                    } else if !overflow_hi {
                        match a_i128
                            .checked_mul(i128::from(hi_val))
                            .and_then(|term| sum_hi.checked_add(term))
                        {
                            Some(next) => sum_hi = next,
                            None => overflow_hi = true,
                        }
                    }
                }

                if row_lo.is_some() && !overflow_hi && free_hi_count <= 1 {
                    let lo_rhs = i128::from(row_lo.unwrap_or(0));
                    for &(c_u32, a) in &entries {
                        if a == 0 {
                            continue;
                        }
                        let Some(col) = self.cols.get(c_u32 as usize).copied() else {
                            continue;
                        };
                        if !col.status.is_alive() {
                            continue;
                        }
                        let is_free_hi = (a > 0 && col.steering.upper.is_steering())
                            || (a < 0 && col.steering.lower.is_steering());
                        if free_hi_count == 1 && !is_free_hi {
                            continue;
                        }
                        let rest_max = if is_free_hi {
                            sum_hi
                        } else {
                            let hi_val = if a > 0 { col.upper } else { col.lower };
                            let Some(contrib) = i128::from(a).checked_mul(i128::from(hi_val))
                            else {
                                continue;
                            };
                            let Some(rest) = sum_hi.checked_sub(contrib) else {
                                continue;
                            };
                            rest
                        };
                        let Some(rem) = lo_rhs.checked_sub(rest_max) else {
                            continue;
                        };
                        let mut updated = col;
                        let mut col_changed = false;
                        if a > 0 {
                            let a_i128 = i128::from(a);
                            if !col.steering.upper.is_steering()
                                && a_i128
                                    .checked_mul(i128::from(col.upper))
                                    .is_some_and(|max_term| rem > max_term)
                            {
                                clock.record(clock::CounterFamily::Scan, pass_scan);
                                return working::WorkingStatus::Infeasible;
                            }
                            if !col.steering.lower.is_steering()
                                && let Some(cand) = div_floor_i128(rem, a_i128)
                                && column::Bounds::admits(cand)
                                && let Ok(cand_i64) = i64::try_from(cand)
                                && cand_i64 > col.lower
                            {
                                updated.lower = cand_i64;
                                col_changed = true;
                            }
                        } else {
                            let Some(a_abs) = i128::from(a).checked_neg() else {
                                continue;
                            };
                            if !col.steering.lower.is_steering()
                                && i128::from(a)
                                    .checked_mul(i128::from(col.lower))
                                    .is_some_and(|max_term| rem > max_term)
                            {
                                clock.record(clock::CounterFamily::Scan, pass_scan);
                                return working::WorkingStatus::Infeasible;
                            }
                            if !col.steering.upper.is_steering()
                                && let Some(neg_rem) = rem.checked_neg()
                                && let Some(cand) = div_ceil_i128(neg_rem, a_abs)
                                && column::Bounds::admits(cand)
                                && let Ok(cand_i64) = i64::try_from(cand)
                                && cand_i64 < col.upper
                            {
                                updated.upper = cand_i64;
                                col_changed = true;
                            }
                        }
                        if col_changed {
                            if !updated.steering.lower.is_steering()
                                && !updated.steering.upper.is_steering()
                                && updated.lower > updated.upper
                            {
                                clock.record(clock::CounterFamily::Scan, pass_scan);
                                return working::WorkingStatus::Infeasible;
                            }
                            if aggregate::keep_steered_strict(&mut updated)
                                == working::StrictBounds::Infeasible
                            {
                                continue;
                            }
                            if let Some(slot) = self.cols.get_mut(c_u32 as usize) {
                                *slot = updated;
                            }
                            self.stats.rows.activity_tightenings =
                                self.stats.rows.activity_tightenings.saturating_add(1);
                            changed = true;
                            if !updated.steering.lower.is_steering()
                                && !updated.steering.upper.is_steering()
                                && updated.lower == updated.upper
                            {
                                let _ = self.try_fix_var(c_u32, updated.lower, None);
                            }
                        }
                    }
                }

                if row_hi.is_some() && !overflow_lo && free_lo_count <= 1 {
                    let hi_rhs = i128::from(row_hi.unwrap_or(0));
                    for &(c_u32, a) in &entries {
                        if a == 0 {
                            continue;
                        }
                        let Some(col) = self.cols.get(c_u32 as usize).copied() else {
                            continue;
                        };
                        if !col.status.is_alive() {
                            continue;
                        }
                        let is_free_lo = (a > 0 && col.steering.lower.is_steering())
                            || (a < 0 && col.steering.upper.is_steering());
                        if free_lo_count == 1 && !is_free_lo {
                            continue;
                        }
                        let rest_min = if is_free_lo {
                            sum_lo
                        } else {
                            let lo_val = if a > 0 { col.lower } else { col.upper };
                            let Some(contrib) = i128::from(a).checked_mul(i128::from(lo_val))
                            else {
                                continue;
                            };
                            let Some(rest) = sum_lo.checked_sub(contrib) else {
                                continue;
                            };
                            rest
                        };
                        let Some(rem) = hi_rhs.checked_sub(rest_min) else {
                            continue;
                        };
                        let mut updated = col;
                        let mut col_changed = false;
                        if a > 0 {
                            let a_i128 = i128::from(a);
                            if !col.steering.lower.is_steering()
                                && a_i128
                                    .checked_mul(i128::from(col.lower))
                                    .is_some_and(|min_term| rem < min_term)
                            {
                                clock.record(clock::CounterFamily::Scan, pass_scan);
                                return working::WorkingStatus::Infeasible;
                            }
                            if !col.steering.upper.is_steering()
                                && let Some(cand) = div_ceil_i128(rem, a_i128)
                                && column::Bounds::admits(cand)
                                && let Ok(cand_i64) = i64::try_from(cand)
                                && cand_i64 < col.upper
                            {
                                updated.upper = cand_i64;
                                col_changed = true;
                            }
                        } else {
                            let Some(a_abs) = i128::from(a).checked_neg() else {
                                continue;
                            };
                            if !col.steering.upper.is_steering()
                                && i128::from(a)
                                    .checked_mul(i128::from(col.upper))
                                    .is_some_and(|min_term| rem < min_term)
                            {
                                clock.record(clock::CounterFamily::Scan, pass_scan);
                                return working::WorkingStatus::Infeasible;
                            }
                            if !col.steering.lower.is_steering()
                                && let Some(neg_rem) = rem.checked_neg()
                                && let Some(cand) = div_floor_i128(neg_rem, a_abs)
                                && column::Bounds::admits(cand)
                                && let Ok(cand_i64) = i64::try_from(cand)
                                && cand_i64 > col.lower
                            {
                                updated.lower = cand_i64;
                                col_changed = true;
                            }
                        }
                        if col_changed {
                            if !updated.steering.lower.is_steering()
                                && !updated.steering.upper.is_steering()
                                && updated.lower > updated.upper
                            {
                                clock.record(clock::CounterFamily::Scan, pass_scan);
                                return working::WorkingStatus::Infeasible;
                            }
                            if aggregate::keep_steered_strict(&mut updated)
                                == working::StrictBounds::Infeasible
                            {
                                continue;
                            }
                            if let Some(slot) = self.cols.get_mut(c_u32 as usize) {
                                *slot = updated;
                            }
                            self.stats.rows.activity_tightenings =
                                self.stats.rows.activity_tightenings.saturating_add(1);
                            changed = true;
                            if !updated.steering.lower.is_steering()
                                && !updated.steering.upper.is_steering()
                                && updated.lower == updated.upper
                            {
                                let _ = self.try_fix_var(c_u32, updated.lower, None);
                            }
                        }
                    }
                }
            }
            if pass_scan > 0 {
                clock.record(clock::CounterFamily::Scan, pass_scan);
            }
            if !changed || clock.is_frame_expired() {
                break;
            }
        }
        working::WorkingStatus::Ready
    }
}
