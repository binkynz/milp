//! Exact integer GCD, fixing, singleton, continuous activity propagation, and parallel column presolve passes.
//!
//! # References
//!
//! - Erling D. Andersen, Knud D. Andersen (1995). Presolving in linear programming. Mathematical Programming 71(2):221-245.
//! - Tobias Achterberg, Robert E. Bixby, Zonghao Gu, Edward Rothberg, Dieter Weninger (2020). Presolve reductions in mixed integer programming. INFORMS Journal on Computing 32(2):473-506.

use std::collections::BTreeMap;
use std::num::NonZeroU64;
use std::sync::atomic::AtomicBool;

use milp_core::clock;
use milp_exact::integer;

use crate::model::{column, row, term};
use crate::presolve::{self, doubletons, working};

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

struct ParallelRowEntry {
    gcd: u64,
    sign: i8,
    row_idx: u32,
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
                    g = working::gcd_u128(g, cost.unsigned_abs());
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

    fn try_fix_var(&mut self, c_slot: u32, val: i64, partner: Option<u32>) -> FixOutcome {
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

    pub(super) fn process_rows(&mut self) -> (working::WorkingStatus, u64) {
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
                        if self.try_fix_var(c_u32, target, None) == FixOutcome::Skipped {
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
        self.eliminate_row(r_idx);
        self.stats.rows.singleton_rows = self.stats.rows.singleton_rows.saturating_add(1);
        if let Some(val) = fixed_val {
            let _ = self.try_fix_var(col_idx, val, None);
        }
        working::SingletonOutcome::Eliminated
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

    pub(super) fn reduce_parallel_cols(&mut self) -> u64 {
        let mut scanned = 0_u64;
        let mut raw_sigs: Vec<Vec<(u32, i64)>> = vec![Vec::new(); self.cols.len()];
        for (r_idx, row) in self.rows.iter().enumerate() {
            if !row.status.is_alive() {
                continue;
            }
            scanned = scanned.saturating_add(u64::try_from(row.entries.len()).unwrap_or(u64::MAX));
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
            return scanned.saturating_add(u64::try_from(self.cols.len()).unwrap_or(u64::MAX));
        }
        scanned = scanned.saturating_add(u64::try_from(candidates.len()).unwrap_or(u64::MAX));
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
        scanned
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
            if let Some(deg) = self.col_deg.get_mut(col as usize) {
                *deg = 0;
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

    pub(super) fn reduce_parallel_rows(&mut self) -> (working::WorkingStatus, u64) {
        let mut scanned = 0_u64;
        let mut buckets: BTreeMap<Vec<(u32, i64)>, Vec<ParallelRowEntry>> = BTreeMap::new();

        for (r_idx, row) in self.rows.iter().enumerate() {
            if !row.status.is_alive() || row.entries.is_empty() {
                continue;
            }
            let Ok(r_u32) = u32::try_from(r_idx) else {
                continue;
            };
            scanned = scanned.saturating_add(u64::try_from(row.entries.len()).unwrap_or(u64::MAX));
            let mut terms: Vec<(u32, i64)> = row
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
            if terms.is_empty() {
                continue;
            }
            if !terms.is_sorted_by(|a, b| a.0 < b.0) {
                terms.sort_unstable_by_key(|&(c, _)| c);
            }
            let Some(&(_, first)) = terms.first() else {
                continue;
            };
            let g = terms.iter().fold(0_u64, |acc, &(_, v)| {
                working::gcd_u64(acc, v.unsigned_abs())
            });
            if g == 0 {
                continue;
            }
            let sigma: i8 = if first < 0 { -1 } else { 1 };
            let g_i128 = i128::from(g);
            let s_i128 = i128::from(sigma);
            let mut sig = Vec::with_capacity(terms.len());
            let mut ok = true;
            for (c, a) in terms {
                if let Some(norm) = (i128::from(a) / g_i128)
                    .checked_mul(s_i128)
                    .and_then(|v| i64::try_from(v).ok())
                {
                    sig.push((c, norm));
                } else {
                    ok = false;
                    break;
                }
            }
            if !ok {
                continue;
            }
            buckets.entry(sig).or_default().push(ParallelRowEntry {
                gcd: g,
                sign: sigma,
                row_idx: r_u32,
            });
        }

        for mut bucket in buckets.into_values() {
            if bucket.len() < 2 {
                continue;
            }
            bucket.sort_unstable_by_key(|entry| (entry.gcd, entry.row_idx));
            let Some(head) = bucket.first() else {
                continue;
            };
            let keeper_idx = head.row_idx as usize;
            let mut keeper_gcd = head.gcd;
            let sigma_1 = head.sign;

            for other in bucket.iter().skip(1) {
                let other_idx = other.row_idx as usize;
                let (Some(keeper), Some(other_row)) = (
                    self.rows.get(keeper_idx).cloned(),
                    self.rows.get(other_idx).cloned(),
                ) else {
                    continue;
                };
                if !keeper.status.is_alive() || !other_row.status.is_alive() {
                    continue;
                }
                let g = working::gcd_u64(keeper_gcd, other.gcd);
                if g == 0 {
                    continue;
                }
                let m_1 = other.gcd / g;
                let m_2 = keeper_gcd / g;

                let mut new_keeper_gcd = keeper_gcd;
                let mut scaled_keeper_entries = Vec::new();
                let (l1_p, u1_p, l2_p, u2_p) = if m_1 == 1 {
                    let Some(l2) = scale_row_bound(other_row.lower, 1, m_2) else {
                        continue;
                    };
                    let Some(u2) = scale_row_bound(other_row.upper, 1, m_2) else {
                        continue;
                    };
                    (keeper.lower, keeper.upper, l2, u2)
                } else if other_row
                    .lower
                    .is_none_or(|v| i128::from(v) % i128::from(m_1) == 0)
                    && other_row
                        .upper
                        .is_none_or(|v| i128::from(v) % i128::from(m_1) == 0)
                    && let Some(l2) = scale_row_bound(other_row.lower, m_1, m_2)
                    && let Some(u2) = scale_row_bound(other_row.upper, m_1, m_2)
                {
                    (keeper.lower, keeper.upper, l2, u2)
                } else {
                    let Some(next_gcd) = keeper_gcd.checked_mul(m_1) else {
                        continue;
                    };
                    let coeff_limit = i128::from(term::Coefficient::LIMIT);
                    let m1_i128 = i128::from(m_1);
                    let mut entries_ok = true;
                    scaled_keeper_entries.reserve(keeper.entries.len());
                    for &(c, a) in &keeper.entries {
                        let Some(scaled) = i128::from(a).checked_mul(m1_i128) else {
                            entries_ok = false;
                            break;
                        };
                        if scaled.abs() > coeff_limit {
                            entries_ok = false;
                            break;
                        }
                        if let Ok(q) = i64::try_from(scaled) {
                            scaled_keeper_entries.push((c, q));
                        } else {
                            entries_ok = false;
                            break;
                        }
                    }
                    if !entries_ok {
                        continue;
                    }
                    let Some(l1) = scale_row_bound(keeper.lower, 1, m_1) else {
                        continue;
                    };
                    let Some(u1) = scale_row_bound(keeper.upper, 1, m_1) else {
                        continue;
                    };
                    let Some(l2) = scale_row_bound(other_row.lower, 1, m_2) else {
                        continue;
                    };
                    let Some(u2) = scale_row_bound(other_row.upper, 1, m_2) else {
                        continue;
                    };
                    new_keeper_gcd = next_gcd;
                    (l1, u1, l2, u2)
                };

                let same_sign = sigma_1 == other.sign;
                let (l2_f, u2_f) = if same_sign {
                    (l2_p, u2_p)
                } else {
                    let Some(nl) = negate_row_bound(u2_p) else {
                        continue;
                    };
                    let Some(nu) = negate_row_bound(l2_p) else {
                        continue;
                    };
                    (nl, nu)
                };

                let new_lo = match (l1_p, l2_f) {
                    (None, b) => b,
                    (a, None) => a,
                    (Some(a), Some(b)) => Some(a.max(b)),
                };
                let new_hi = match (u1_p, u2_f) {
                    (None, b) => b,
                    (a, None) => a,
                    (Some(a), Some(b)) => Some(a.min(b)),
                };
                if let (Some(lo), Some(hi)) = (new_lo, new_hi)
                    && lo > hi
                {
                    return (working::WorkingStatus::Infeasible, scanned);
                }

                let keeper_owns_lower = !(l1_p.is_none() && l2_f.is_some()
                    || matches!((l1_p, l2_f), (Some(a), Some(b)) if b > a));
                let keeper_owns_upper = !(u1_p.is_none() && u2_f.is_some()
                    || matches!((u1_p, u2_f), (Some(a), Some(b)) if b < a));

                if let Some(keeper_mut) = self.rows.get_mut(keeper_idx) {
                    if new_keeper_gcd != keeper_gcd {
                        keeper_mut.entries = scaled_keeper_entries;
                        keeper_gcd = new_keeper_gcd;
                    }
                    keeper_mut.lower = new_lo;
                    keeper_mut.upper = new_hi;
                }
                self.eliminate_row(other_idx);
                self.stats.rows.parallel_rows = self.stats.rows.parallel_rows.saturating_add(1);
                if !keeper_owns_lower || !keeper_owns_upper {
                    self.steps.push(presolve::Reduction::ParallelRowMerged {
                        keeper: row::Id::new(head.row_idx),
                        absorbed: row::Id::new(other.row_idx),
                        same_sign,
                        keeper_owns_lower,
                        keeper_owns_upper,
                    });
                }
            }
        }

        (working::WorkingStatus::Ready, scanned)
    }

    pub(super) fn propagate_activity_bounds(
        &mut self,
        max_passes: u32,
        cancel: Option<&AtomicBool>,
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
                            if doubletons::keep_steered_strict(&mut updated)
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
                            if doubletons::keep_steered_strict(&mut updated)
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

fn scale_row_bound(side: Option<i64>, div: u64, mul: u64) -> Option<Option<i64>> {
    match side {
        None => Some(None),
        Some(v) => {
            let v_i128 = i128::from(v);
            let div_i128 = i128::from(div);
            if div_i128 == 0 || v_i128 % div_i128 != 0 {
                return None;
            }
            let scaled = (v_i128 / div_i128).checked_mul(i128::from(mul))?;
            if !column::Bounds::admits(scaled) {
                return None;
            }
            Some(Some(i64::try_from(scaled).ok()?))
        }
    }
}

fn negate_row_bound(side: Option<i64>) -> Option<Option<i64>> {
    match side {
        None => Some(None),
        Some(v) => {
            let neg = i128::from(v).checked_neg()?;
            if !column::Bounds::admits(neg) {
                return None;
            }
            Some(Some(i64::try_from(neg).ok()?))
        }
    }
}
