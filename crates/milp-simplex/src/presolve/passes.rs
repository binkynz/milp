//! Exact integer GCD, fixing, singleton, activity, and parallel column presolve passes.

use std::num::NonZeroU64;

use milp_exact::integer;

use crate::presolve::{self, doubletons, working};
use crate::{coefficient, column};

#[derive(Clone, Copy, PartialEq, Eq)]
enum FixOutcome {
    Applied,
    Skipped,
}

#[derive(Clone, Copy)]
struct RowBoundShift {
    r_idx: usize,
    lower: Option<i64>,
    upper: Option<i64>,
}

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
struct NormalizedSig {
    terms: Vec<(u32, i64)>,
    sign: i8,
}

struct ParallelCandidate {
    sig: NormalizedSig,
    gcd: u64,
    col: u32,
}

impl working::Working {
    pub(super) fn reduce_row_gcds(&mut self) {
        for row in &mut self.rows {
            if !row.status.is_alive() || row.entries.is_empty() {
                continue;
            }
            let mut g = 0_u64;
            for &(_, coeff) in &row.entries {
                g = working::gcd_u64(g, coeff.unsigned_abs());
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
    }

    pub(super) fn reduce_objective_gcd(&mut self) {
        let mut g = 0_u128;
        for col in &self.cols {
            if col.status.is_alive() && col.cost != 0 {
                g = working::gcd_u128(g, col.cost.unsigned_abs());
                if g == 1 {
                    return;
                }
            }
        }
        if g <= 1 {
            return;
        }
        let Ok(g_i128) = i128::try_from(g) else {
            return;
        };
        let coeff_limit = i128::from(coefficient::Coefficient::LIMIT);
        let all_fit = self.cols.iter().all(|c| {
            !c.status.is_alive() || {
                let q = c.cost / g_i128;
                q.abs() <= coeff_limit
            }
        });
        if !all_fit {
            return;
        }
        for col in &mut self.cols {
            if col.status.is_alive() && col.cost != 0 {
                col.cost /= g_i128;
            }
        }
        self.obj_gcd = g_i128;
        self.stats.scaling.objective_gcd = g_i128;
    }

    pub(super) fn fix_initially_fixed_vars(&mut self) -> working::WorkingStatus {
        for c_slot in 0..self.cols.len() {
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
            let _ = self.try_fix_var(c_u32, col.lower, None);
        }
        working::WorkingStatus::Ready
    }

    fn try_fix_var(&mut self, c_slot: u32, val: i64, partner: Option<u32>) -> FixOutcome {
        let Some(col) = self.cols.get(c_slot as usize).copied() else {
            return FixOutcome::Skipped;
        };
        if !col.status.is_alive() {
            return FixOutcome::Skipped;
        }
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
        if let Some(slot) = self.cols.get_mut(c_slot as usize) {
            slot.status = working::EntityStatus::Eliminated;
            slot.cost = 0;
        }
        self.obj_offset = new_offset;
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

    pub(super) fn process_rows(&mut self) -> working::WorkingStatus {
        for r_idx in 0..self.rows.len() {
            let alive_and_pruned = {
                let Some(row) = self.rows.get_mut(r_idx) else {
                    continue;
                };
                if !row.status.is_alive() {
                    continue;
                }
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
                    return working::WorkingStatus::Infeasible;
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
                return working::WorkingStatus::Infeasible;
            }

            if alive_and_pruned.lower.is_none() && alive_and_pruned.upper.is_none() {
                if let Some(row) = self.rows.get_mut(r_idx) {
                    row.status = working::EntityStatus::Eliminated;
                }
                self.stats.rows.redundant_rows = self.stats.rows.redundant_rows.saturating_add(1);
                continue;
            }

            if alive_and_pruned.entries.len() == 1 {
                if let Some(&(col_idx, coeff)) = alive_and_pruned.entries.first()
                    && coeff != 0
                {
                    match self.try_singleton_row(r_idx, col_idx, coeff, &alive_and_pruned) {
                        working::SingletonOutcome::Infeasible => {
                            return working::WorkingStatus::Infeasible;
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
                    return working::WorkingStatus::Infeasible;
                }
                let lo_redundant = alive_and_pruned
                    .lower
                    .is_none_or(|lo| act.lower_freedom.is_bounded() && act.min >= i128::from(lo));
                let hi_redundant = alive_and_pruned
                    .upper
                    .is_none_or(|hi| act.upper_freedom.is_bounded() && act.max <= i128::from(hi));
                if lo_redundant && hi_redundant {
                    if let Some(row) = self.rows.get_mut(r_idx) {
                        row.status = working::EntityStatus::Eliminated;
                    }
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
                        if self.try_fix_var(c_u32, target, None) == FixOutcome::Skipped {
                            all_fixed = false;
                        }
                    }
                    if all_fixed {
                        if let Some(row) = self.rows.get_mut(r_idx) {
                            row.status = working::EntityStatus::Eliminated;
                        }
                        self.stats.rows.forcing_rows =
                            self.stats.rows.forcing_rows.saturating_add(1);
                    }
                }
            }
        }
        working::WorkingStatus::Ready
    }

    fn try_singleton_row(
        &mut self,
        r_idx: usize,
        col_idx: u32,
        coeff: i64,
        row: &working::RowState,
    ) -> working::SingletonOutcome {
        let a = i128::from(coeff);
        let div_exact = |side: i64| -> Option<Option<i64>> {
            let v = i128::from(side);
            if v % a != 0 {
                return None;
            }
            let q = v / a;
            if !column::Bounds::admits(q) {
                return None;
            }
            Some(i64::try_from(q).ok())
        };
        let (raw_lo, raw_hi) = if a > 0 {
            (row.lower, row.upper)
        } else {
            (row.upper, row.lower)
        };
        let cand_lo = match raw_lo {
            Some(side) => match div_exact(side) {
                Some(q) => q,
                None => return working::SingletonOutcome::Kept,
            },
            None => None,
        };
        let cand_hi = match raw_hi {
            Some(side) => match div_exact(side) {
                Some(q) => q,
                None => return working::SingletonOutcome::Kept,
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
        if doubletons::keep_steered_strict(&mut updated) == working::StrictBounds::Infeasible {
            return working::SingletonOutcome::Kept;
        }
        *col = updated;

        let fixed_val = (!col.steering.lower.is_steering()
            && !col.steering.upper.is_steering()
            && col.lower == col.upper)
            .then_some(col.lower);
        if let Some(row_mut) = self.rows.get_mut(r_idx) {
            row_mut.status = working::EntityStatus::Eliminated;
        }
        self.stats.rows.singleton_rows = self.stats.rows.singleton_rows.saturating_add(1);
        if let Some(val) = fixed_val {
            let _ = self.try_fix_var(col_idx, val, None);
        }
        working::SingletonOutcome::Eliminated
    }

    pub(super) fn eliminate_empty_cols(&mut self) {
        let mut live_deg = vec![0_u32; self.cols.len()];
        for row in &self.rows {
            if !row.status.is_alive() {
                continue;
            }
            for &(c, _) in &row.entries {
                if let Some(deg) = live_deg.get_mut(c as usize) {
                    *deg = deg.saturating_add(1);
                }
            }
        }
        for (c_idx, &deg) in live_deg.iter().enumerate() {
            if deg != 0 {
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
            let target = if col.cost > 0 && !col.steering.lower.is_steering() {
                Some(col.lower)
            } else if col.cost < 0 && !col.steering.upper.is_steering() {
                Some(col.upper)
            } else if col.cost == 0 {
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
    }

    pub(super) fn dual_fix_cols(&mut self) {
        for c_idx in 0..self.cols.len() {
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
    }

    pub(super) fn reduce_parallel_cols(&mut self) {
        let mut raw_sigs: Vec<Vec<(u32, i64)>> = vec![Vec::new(); self.cols.len()];
        for (r_idx, row) in self.rows.iter().enumerate() {
            if !row.status.is_alive() {
                continue;
            }
            let Ok(r_u32) = u32::try_from(r_idx) else {
                continue;
            };
            for &(c, coeff) in &row.entries {
                if coeff != 0
                    && self
                        .cols
                        .get(c as usize)
                        .is_some_and(|col| col.status.is_alive())
                    && let Some(sig) = raw_sigs.get_mut(c as usize)
                {
                    sig.push((r_u32, coeff));
                }
            }
        }

        let mut candidates: Vec<ParallelCandidate> = raw_sigs
            .into_iter()
            .enumerate()
            .filter_map(|(c_idx, sig)| {
                let first = sig.first()?.1;
                let g = sig.iter().fold(0_u64, |acc, &(_, v)| {
                    integer::gcd_u64(acc, v.unsigned_abs())
                });
                if g == 0 {
                    return None;
                }
                let sign: i64 = if first < 0 { -1 } else { 1 };
                let g_i128 = i128::from(g);
                let mut terms = Vec::with_capacity(sig.len());
                for (r, v) in sig {
                    let norm = (i128::from(v) / g_i128).checked_mul(i128::from(sign))?;
                    terms.push((r, i64::try_from(norm).ok()?));
                }
                let c_u32 = u32::try_from(c_idx).ok()?;
                Some(ParallelCandidate {
                    sig: NormalizedSig {
                        terms,
                        sign: if sign < 0 { -1 } else { 1 },
                    },
                    gcd: g,
                    col: c_u32,
                })
            })
            .collect();
        if candidates.len() < 2 {
            return;
        }
        let cols = &self.cols;
        candidates.sort_unstable_by(|left, right| {
            left.sig.cmp(&right.sig).then_with(|| {
                let a = cols.get(left.col as usize);
                let b = cols.get(right.col as usize);
                let rank = |c: Option<&working::ColState>| -> u8 {
                    match c {
                        Some(s)
                            if s.steering.lower.is_steering() && s.steering.upper.is_steering() =>
                        {
                            0
                        }
                        Some(s)
                            if s.steering.upper.is_steering() || s.steering.lower.is_steering() =>
                        {
                            1
                        }
                        _ => 2,
                    }
                };
                rank(a)
                    .cmp(&rank(b))
                    .then_with(|| left.gcd.cmp(&right.gcd))
                    .then_with(|| {
                        let ca = a.map_or(0, |s| s.cost);
                        let cb = b.map_or(0, |s| s.cost);
                        ca.cmp(&cb)
                    })
                    .then_with(|| left.col.cmp(&right.col))
            })
        });

        let mut start = 0_usize;
        while start < candidates.len() {
            let mut end = start + 1;
            let Some(head) = candidates.get(start) else {
                break;
            };
            let head_sig = &head.sig;
            let partner_gcd = head.gcd;
            let partner = head.col;
            while let Some(next) = candidates.get(end) {
                if &next.sig != head_sig {
                    break;
                }
                end += 1;
            }
            if end - start > 1 {
                for idx in (start + 1)..end {
                    let Some(cand) = candidates.get(idx) else {
                        continue;
                    };
                    if cand.gcd % partner_gcd != 0 {
                        continue;
                    }
                    let Some(scale) = NonZeroU64::new(cand.gcd / partner_gcd) else {
                        continue;
                    };
                    let kind = if scale.get() == 1 {
                        presolve::ParallelKind::Exact
                    } else {
                        presolve::ParallelKind::Scaled(scale)
                    };
                    self.try_parallel_pair(partner, cand.col, kind);
                }
            }
            start = end;
        }
    }

    fn try_parallel_pair(&mut self, partner: u32, col: u32, kind: presolve::ParallelKind) {
        let Some(p_state) = self.cols.get(partner as usize).copied() else {
            return;
        };
        let Some(c_state) = self.cols.get(col as usize).copied() else {
            return;
        };
        if !p_state.status.is_alive() || !c_state.status.is_alive() {
            return;
        }
        let scale = match kind {
            presolve::ParallelKind::Exact => 1_i128,
            presolve::ParallelKind::Scaled(s) => i128::from(s.get()),
        };
        let Some(scaled_p_cost) = p_state.cost.checked_mul(scale) else {
            return;
        };
        if p_state.steering.upper.is_steering()
            && !c_state.steering.lower.is_steering()
            && scaled_p_cost <= c_state.cost
        {
            let _ = self.try_fix_var(col, c_state.lower, Some(partner));
            return;
        }
        if p_state.steering.lower.is_steering()
            && !c_state.steering.upper.is_steering()
            && scaled_p_cost >= c_state.cost
        {
            let _ = self.try_fix_var(col, c_state.upper, Some(partner));
            return;
        }
        if !p_state.steering.any()
            && !c_state.steering.any()
            && scaled_p_cost == c_state.cost
            && let Some(scaled_c_lo) = i128::from(c_state.lower).checked_mul(scale)
            && let Some(scaled_c_hi) = i128::from(c_state.upper).checked_mul(scale)
            && let Some(new_lo) = i128::from(p_state.lower).checked_add(scaled_c_lo)
            && let Some(new_hi) = i128::from(p_state.upper).checked_add(scaled_c_hi)
            && column::Bounds::admits(new_lo)
            && column::Bounds::admits(new_hi)
            && let (Ok(lo), Ok(hi)) = (i64::try_from(new_lo), i64::try_from(new_hi))
            && let (Ok(partner_bounds), Ok(col_bounds)) = (
                column::Bounds::new(p_state.lower, p_state.upper),
                column::Bounds::new(c_state.lower, c_state.upper),
            )
        {
            if let Some(row_list) = self.col_rows.get(col as usize).cloned() {
                for r_u32 in row_list {
                    if let Some(row) = self.rows.get_mut(r_u32 as usize)
                        && row.status.is_alive()
                    {
                        row.entries.retain(|&(c, _)| c != col);
                    }
                }
            }
            if let Some(p_mut) = self.cols.get_mut(partner as usize) {
                p_mut.lower = lo;
                p_mut.upper = hi;
            }
            if let Some(c_mut) = self.cols.get_mut(col as usize) {
                c_mut.status = working::EntityStatus::Eliminated;
                c_mut.cost = 0;
            }
            match kind {
                presolve::ParallelKind::Exact => {
                    self.steps.push(presolve::Reduction::ParallelMerged {
                        col: column::Id::new(col),
                        partner: column::Id::new(partner),
                        partner_bounds,
                        col_bounds,
                    });
                }
                presolve::ParallelKind::Scaled(scale) => {
                    self.steps.push(presolve::Reduction::ParallelScaledMerged {
                        col: column::Id::new(col),
                        partner: column::Id::new(partner),
                        partner_bounds,
                        col_bounds,
                        scale,
                    });
                }
            }
            self.stats.columns.parallel_cols = self.stats.columns.parallel_cols.saturating_add(1);
        }
    }
}
