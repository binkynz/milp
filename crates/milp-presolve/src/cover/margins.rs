//! Exact `i128` activity-margin evaluation across cardinality-cover switch scenarios.

use milp_core::problem;

use super::margins_cached;
use crate::{record, working};

#[derive(Clone, Copy)]
pub(super) enum SideGoal {
    AtLeast(i128),
    AtMost(i128),
}

pub(super) struct CoverSwitchTable<'a> {
    pub(super) budget_k: usize,
    pub(super) active_switches: &'a [(usize, u32, i64)],
    pub(super) off_maps: &'a [super::SortedBounds],
    pub(super) on_maps: &'a [super::SortedBounds],
    pub(super) cover_source: Option<problem::constraint::Id>,
}

/// Sides of `row` that a covering group can violate, lower side first.
pub(super) fn row_goals(row: &working::WorkingRow) -> impl Iterator<Item = SideGoal> + use<> {
    let lower = row.lower.map(SideGoal::AtLeast);
    let upper = row.upper.map(SideGoal::AtMost);
    lower.into_iter().chain(upper)
}

/// Switches of one covering group feasible both ways, with the bounds each branch implies.
pub(super) struct ProbedSwitches {
    /// Literal index, column, and trigger value of each switch.
    pub(super) active: Vec<(usize, u32, i64)>,
    /// Bounds implied by turning a switch off, by literal index.
    pub(super) off_maps: Vec<super::SortedBounds>,
    /// Bounds implied by turning a switch on, by literal index.
    pub(super) on_maps: Vec<super::SortedBounds>,
    /// Switches that may still be on after those already forced on.
    pub(super) budget: usize,
}

impl ProbedSwitches {
    pub(super) fn new(group: &super::CoveringGroup) -> Self {
        let k = group.literals.len();
        Self {
            active: Vec::with_capacity(k),
            off_maps: vec![Vec::new(); k],
            on_maps: vec![Vec::new(); k],
            budget: group.budget_k as usize,
        }
    }

    pub(super) fn push(
        &mut self,
        switch: (usize, u32, i64),
        off: super::SortedBounds,
        on: super::SortedBounds,
    ) {
        if let Some(dst) = self.off_maps.get_mut(switch.0) {
            *dst = off;
        }
        if let Some(dst) = self.on_maps.get_mut(switch.0) {
            *dst = on;
        }
        self.active.push(switch);
    }

    /// Spends one budget unit on a switch forced on; `false` when none is left.
    pub(super) const fn spend(&mut self) -> bool {
        match self.budget.checked_sub(1) {
            Some(rest) => {
                self.budget = rest;
                true
            }
            None => false,
        }
    }

    /// Whether the remaining budget cannot cover every active switch.
    pub(super) const fn is_binding(&self) -> bool {
        self.budget > 0 && self.active.len() > self.budget
    }

    pub(super) fn table(&self, source: Option<problem::constraint::Id>) -> CoverSwitchTable<'_> {
        CoverSwitchTable {
            budget_k: self.budget,
            active_switches: &self.active,
            off_maps: &self.off_maps,
            on_maps: &self.on_maps,
            cover_source: source,
        }
    }
}

/// Position in `active` of each of `k` literal indices.
pub(super) fn switch_positions(k: usize, active: &[(usize, u32, i64)]) -> Vec<Option<usize>> {
    let mut positions = vec![None; k];
    for (pos, &(s_idx, _, _)) in active.iter().enumerate() {
        if let Some(slot) = positions.get_mut(s_idx) {
            *slot = Some(pos);
        }
    }
    positions
}

/// Optional pre-indexed column switch effects accelerating [`compute_cover_margins_into`].
#[derive(Clone, Copy)]
pub(super) struct IndexedSwitchEffects<'a> {
    pub(super) col_effects: &'a [(u32, Vec<margins_cached::ColSwitchEffect>)],
    pub(super) surviving_pos: &'a [Option<usize>],
}

/// Reusable scratch buffers for exact `i128` cover-margin evaluation.
#[derive(Default)]
pub(super) struct MarginScratch {
    pub(super) switch_deltas: Vec<i128>,
    pub(super) tight_off_list: Vec<(usize, i128, i128)>,
    pub(super) offs: Vec<i128>,
    pub(super) ranked: Vec<(i128, usize)>,
    pub(super) rank_of_pos: Vec<usize>,
}

impl MarginScratch {
    pub(super) fn prepare_deltas(&mut self, m: usize) {
        self.switch_deltas.clear();
        self.switch_deltas.resize(m, 0_i128);
    }

    pub(super) fn fill_rank_of_pos(&mut self, m: usize) {
        self.rank_of_pos.clear();
        self.rank_of_pos.resize(m, 0_usize);
        for (rk, &(_, pos)) in self.ranked.iter().enumerate() {
            if let Some(slot) = self.rank_of_pos.get_mut(pos) {
                *slot = rk;
            }
        }
    }

    /// Lists switch `pos` when turning it off strictly tightens `term`, given the column bounds its
    /// two branches imply; `None` on overflow.
    pub(super) fn offer_switch(
        &mut self,
        term: &SwitchedTerm,
        pos: usize,
        off_bounds: Option<(i64, i64)>,
        on_bounds: Option<(i64, i64)>,
    ) -> Option<()> {
        let off_val = term.within(off_bounds)?;
        let on_val = term.within(on_bounds)?;
        if strictly_tighter(off_val, term.extreme, term.goal) {
            self.tight_off_list.push((pos, off_val, on_val));
        }
        Some(())
    }

    /// Returns the extreme of `term` that holds with at most `budget_k` of the listed switches on,
    /// crediting a sole listed switch with the gain of turning it on; `None` on overflow.
    pub(super) fn settle_term(&mut self, term: &SwitchedTerm, budget_k: usize) -> Option<i128> {
        if let [(pos, off_val, on_val)] = *self.tight_off_list.as_slice() {
            let gain = beneficial_delta(off_val, on_val, term.goal)?;
            if let Some(delta) = self.switch_deltas.get_mut(pos) {
                *delta = delta.checked_add(gain)?;
            }
            return Some(off_val);
        }
        if self.tight_off_list.len() <= budget_k {
            return Some(term.extreme);
        }
        // Since AT MOST `K` switches equal `1`, AT LEAST `len - K >= 1` switches in
        // `tight_off_list` MUST be `0`. Sorting weakest-to-strongest, the adversary sets the
        // `K` strongest switches (`len - K .. len`) to `1`, so the `(len - K)`-th weakest
        // bound (index `len - 1 - K`) holds unconditionally!
        self.offs.clear();
        self.offs
            .extend(self.tight_off_list.iter().map(|&(_, off_v, _)| off_v));
        match term.goal {
            SideGoal::AtLeast(_) => self.offs.sort_unstable_by(|x, y| y.cmp(x)),
            SideGoal::AtMost(_) => self.offs.sort_unstable(),
        }
        let safe_idx = self.offs.len().saturating_sub(1).saturating_sub(budget_k);
        Some(self.offs.get(safe_idx).copied().unwrap_or(term.extreme))
    }
}

/// Row term `coeff * x` whose column bounds depend on the switches of a covering group.
pub(super) struct SwitchedTerm {
    coeff: i64,
    /// Column bounds holding whatever the switches do.
    bounds: (i64, i64),
    goal: SideGoal,
    /// Extreme contribution over `bounds` in the direction of `goal`.
    extreme: i128,
}

impl SwitchedTerm {
    pub(super) fn new(coeff: i64, bounds: (i64, i64), goal: SideGoal) -> Option<Self> {
        Some(Self {
            coeff,
            bounds,
            goal,
            extreme: term_bound(coeff, bounds, goal)?,
        })
    }

    pub(super) const fn extreme(&self) -> i128 {
        self.extreme
    }

    /// Extreme contribution once a branch also implies `bounds`.
    fn within(&self, bounds: Option<(i64, i64)>) -> Option<i128> {
        let clipped = bounds.map_or(self.bounds, |(lo, hi)| {
            (lo.max(self.bounds.0), hi.min(self.bounds.1))
        });
        term_bound(self.coeff, clipped, self.goal)
    }
}

/// Summary scalars produced alongside [`MarginScratch::switch_deltas`] and [`MarginScratch::ranked`].
#[derive(Clone, Copy)]
pub(super) struct MarginStats {
    pub(super) base_bound: i128,
    pub(super) top_k_sum: i128,
    pub(super) top_k_minus_1: i128,
    pub(super) k1th_delta: i128,
    pub(super) overall_reachable: i128,
}

impl MarginStats {
    pub(super) fn check_switch_forcing_bounds(
        self,
        scratch: &MarginScratch,
        pos: usize,
        budget_k: usize,
        goal: SideGoal,
    ) -> (bool, bool) {
        let my_delta = scratch.switch_deltas.get(pos).copied().unwrap_or(0).max(0);
        let my_rank = scratch.rank_of_pos.get(pos).copied().unwrap_or(usize::MAX);

        let max_without_t = if my_rank < budget_k {
            self.top_k_sum
                .checked_sub(my_delta)
                .and_then(|v| v.checked_add(self.k1th_delta))
        } else {
            Some(self.top_k_sum)
        };
        let force_on = max_without_t
            .and_then(|m| match goal {
                SideGoal::AtLeast(_) => self.base_bound.checked_add(m),
                SideGoal::AtMost(_) => self.base_bound.checked_sub(m),
            })
            .is_some_and(|reach_off| is_violated(reach_off, goal));

        let max_with_t = if my_rank < budget_k.saturating_sub(1) {
            Some(self.top_k_sum)
        } else {
            self.top_k_minus_1.checked_add(my_delta)
        };
        let force_off = max_with_t
            .and_then(|m| match goal {
                SideGoal::AtLeast(_) => self.base_bound.checked_add(m),
                SideGoal::AtMost(_) => self.base_bound.checked_sub(m),
            })
            .is_some_and(|reach_on| is_violated(reach_on, goal));

        (force_on, force_off)
    }
}

#[cfg(test)]
pub(super) struct CoverMarginSummary {
    pub(super) overall_reachable: i128,
}

#[cfg(test)]
pub(super) fn compute_cover_margins(
    ws: &working::Working,
    row: &working::WorkingRow,
    table: &CoverSwitchTable<'_>,
    overrides: Option<&[(u32, (i64, i64))]>,
    goal: SideGoal,
) -> Option<CoverMarginSummary> {
    let mut scratch = MarginScratch::default();
    let stats = compute_cover_margins_into(ws, row, table, None, overrides, goal, &mut scratch)?;
    Some(CoverMarginSummary {
        overall_reachable: stats.overall_reachable,
    })
}

pub(super) fn compute_cover_margins_into(
    ws: &working::Working,
    row: &working::WorkingRow,
    table: &CoverSwitchTable<'_>,
    indexed: Option<IndexedSwitchEffects<'_>>,
    overrides: Option<&[(u32, (i64, i64))]>,
    goal: SideGoal,
    scratch: &mut MarginScratch,
) -> Option<MarginStats> {
    let budget_k = table.budget_k;
    let active_switches = table.active_switches;
    let off_maps = table.off_maps;
    let on_maps = table.on_maps;
    let m = active_switches.len();
    let mut base_bound = 0_i128;
    scratch.prepare_deltas(m);

    for &(col, a) in &row.terms {
        if a == 0 {
            continue;
        }
        let idx = col as usize;
        let (Some(&b), Some(&o)) = (ws.cols.boxes.get(idx), ws.cols.opens.get(idx)) else {
            continue;
        };
        let ov_b = overrides.and_then(|mp| super::sorted_bounds_get(mp, col));
        let (eff_lo, eff_hi, lo_open, hi_open) = margins_cached::effective_col_box(b, o, ov_b);
        let is_open_side = match (goal, a > 0) {
            (SideGoal::AtLeast(_), true) | (SideGoal::AtMost(_), false) => hi_open,
            (SideGoal::AtLeast(_), false) | (SideGoal::AtMost(_), true) => lo_open,
        };
        if is_open_side {
            return None;
        }
        // Check how each active switch's `y_s == 0` (off) and `y_s == 1` (on) bounds column `col`:
        let term = SwitchedTerm::new(a, (eff_lo, eff_hi), goal)?;
        scratch.tight_off_list.clear();
        if let Some(idx_eff) = indexed {
            let effects = margins_cached::col_effects_get(idx_eff.col_effects, col);
            for eff in effects.unwrap_or_default() {
                let slot = idx_eff.surviving_pos.get(eff.switch_slot);
                if let Some(pos) = slot.copied().flatten() {
                    scratch.offer_switch(&term, pos, eff.off_bounds, eff.on_bounds)?;
                }
            }
        } else {
            let implied = |maps: &[super::SortedBounds], s_idx: usize| {
                super::sorted_bounds_get(maps.get(s_idx)?, col)
            };
            for (pos, &(s_idx, _, _)) in active_switches.iter().enumerate() {
                let (off, on) = (implied(off_maps, s_idx), implied(on_maps, s_idx));
                scratch.offer_switch(&term, pos, off, on)?;
            }
        }
        base_bound = base_bound.checked_add(scratch.settle_term(&term, budget_k)?)?;
    }

    summarize_cover_margins_into(base_bound, budget_k, goal, scratch)
}

pub(super) fn summarize_cover_margins_into(
    base_bound: i128,
    budget_k: usize,
    goal: SideGoal,
    scratch: &mut MarginScratch,
) -> Option<MarginStats> {
    scratch.ranked.clear();
    scratch.ranked.extend(
        scratch
            .switch_deltas
            .iter()
            .copied()
            .enumerate()
            .map(|(pos, d)| (d.max(0), pos)),
    );
    scratch
        .ranked
        .sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

    let top_k_sum = scratch
        .ranked
        .iter()
        .take(budget_k)
        .try_fold(0_i128, |acc, &(d, _)| acc.checked_add(d))?;
    let top_k_minus_1 = scratch
        .ranked
        .iter()
        .take(budget_k.saturating_sub(1))
        .try_fold(0_i128, |acc, &(d, _)| acc.checked_add(d))?;
    let k1th_delta = scratch.ranked.get(budget_k).map_or(0, |&(d, _)| d);

    let overall_reachable = match goal {
        SideGoal::AtLeast(_) => base_bound.checked_add(top_k_sum)?,
        SideGoal::AtMost(_) => base_bound.checked_sub(top_k_sum)?,
    };

    Some(MarginStats {
        base_bound,
        top_k_sum,
        top_k_minus_1,
        k1th_delta,
        overall_reachable,
    })
}

pub(super) fn evaluate_cover_side_indexed(
    ws: &mut working::Working,
    r_idx: usize,
    table: &CoverSwitchTable<'_>,
    indexed: IndexedSwitchEffects<'_>,
    goal: SideGoal,
    scratch: &mut MarginScratch,
) -> Result<bool, record::Contradiction> {
    let budget_k = table.budget_k;
    let active_switches = table.active_switches;
    let cover_source = table.cover_source;
    let m = active_switches.len();
    let (row_orig_id, stats_opt) = {
        let Some(row) = ws.form.rows.get(r_idx) else {
            return Ok(false);
        };
        let stats = compute_cover_margins_into(ws, row, table, Some(indexed), None, goal, scratch);
        (row.orig_id, stats)
    };
    let Some(stats) = stats_opt else {
        return Ok(false);
    };

    if is_violated(stats.overall_reachable, goal) {
        let Some(row) = row_orig_id.or(cover_source) else {
            return Ok(false);
        };
        return Err(ws.reject(record::Contradiction::DisjunctiveCover {
            row,
            budget_k: u32::try_from(budget_k).unwrap_or(u32::MAX),
            reachable_bound: stats.overall_reachable,
        }));
    }

    let mut progress = false;
    scratch.fill_rank_of_pos(m);

    // Check individual switch forcing (`y_t = 1` or `y_t = 0`) from sorted top-K margins!
    for (pos, &(_, col, trig)) in active_switches.iter().enumerate() {
        let value = match stats.check_switch_forcing_bounds(scratch, pos, budget_k, goal) {
            (true, _) => trig,
            (false, true) => 1 - trig,
            (false, false) => continue,
        };
        progress |= ws.try_fix_probed(col, value, row_orig_id.or(cover_source))?;
    }

    Ok(progress)
}

pub(super) fn term_bound(a: i64, bounds: (i64, i64), goal: SideGoal) -> Option<i128> {
    let pick_upper = match (goal, a > 0) {
        (SideGoal::AtLeast(_), true) | (SideGoal::AtMost(_), false) => true,
        (SideGoal::AtLeast(_), false) | (SideGoal::AtMost(_), true) => false,
    };
    let val = if pick_upper { bounds.1 } else { bounds.0 };

    i128::from(a).checked_mul(i128::from(val))
}

pub(super) const fn strictly_tighter(cand: i128, base: i128, goal: SideGoal) -> bool {
    match goal {
        SideGoal::AtLeast(_) => cand < base,
        SideGoal::AtMost(_) => cand > base,
    }
}

pub(super) const fn beneficial_delta(off_v: i128, on_v: i128, goal: SideGoal) -> Option<i128> {
    let d = match goal {
        SideGoal::AtLeast(_) => on_v.checked_sub(off_v),
        SideGoal::AtMost(_) => off_v.checked_sub(on_v),
    };
    match d {
        Some(v) if v > 0 => Some(v),
        Some(_) => Some(0),
        None => None,
    }
}

pub(super) const fn is_violated(bound: i128, goal: SideGoal) -> bool {
    match goal {
        SideGoal::AtLeast(lo) => bound < lo,
        SideGoal::AtMost(hi) => bound > hi,
    }
}
