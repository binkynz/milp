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

pub(super) struct CoverMarginSummary {
    pub(super) overall_reachable: i128,
}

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
        let (eff_lo, eff_hi, lo_open, hi_open) = match ov_b {
            Some((ol, oh)) => (
                if o.lower_open { ol } else { b.lower().max(ol) },
                if o.upper_open { oh } else { b.upper().min(oh) },
                false,
                false,
            ),
            None => (b.lower(), b.upper(), o.lower_open, o.upper_open),
        };
        let is_open_side = match (goal, a > 0) {
            (SideGoal::AtLeast(_), true) | (SideGoal::AtMost(_), false) => hi_open,
            (SideGoal::AtLeast(_), false) | (SideGoal::AtMost(_), true) => lo_open,
        };
        if is_open_side {
            return None;
        }
        let global_extreme = term_bound(a, (eff_lo, eff_hi), goal)?;

        // Check how each active switch's `y_s == 0` (off) and `y_s == 1` (on) bounds column `col`:
        scratch.tight_off_list.clear();
        if let Some(idx_eff) = indexed {
            if let Some(effects) = margins_cached::col_effects_get(idx_eff.col_effects, col) {
                for eff in effects {
                    let Some(pos) = idx_eff
                        .surviving_pos
                        .get(eff.switch_slot)
                        .copied()
                        .flatten()
                    else {
                        continue;
                    };
                    let off_b = eff
                        .off_bounds
                        .map(|(lo, hi)| (lo.max(eff_lo), hi.min(eff_hi)))
                        .unwrap_or((eff_lo, eff_hi));
                    let on_b = eff
                        .on_bounds
                        .map(|(lo, hi)| (lo.max(eff_lo), hi.min(eff_hi)))
                        .unwrap_or((eff_lo, eff_hi));
                    let off_val = term_bound(a, off_b, goal)?;
                    let on_val = term_bound(a, on_b, goal)?;
                    if strictly_tighter(off_val, global_extreme, goal) {
                        scratch.tight_off_list.push((pos, off_val, on_val));
                    }
                }
            }
        } else {
            for (pos, &(s_idx, _, _)) in active_switches.iter().enumerate() {
                let off_b = off_maps
                    .get(s_idx)
                    .and_then(|mp| super::sorted_bounds_get(mp, col))
                    .map(|(lo, hi)| (lo.max(eff_lo), hi.min(eff_hi)))
                    .unwrap_or((eff_lo, eff_hi));
                let on_b = on_maps
                    .get(s_idx)
                    .and_then(|mp| super::sorted_bounds_get(mp, col))
                    .map(|(lo, hi)| (lo.max(eff_lo), hi.min(eff_hi)))
                    .unwrap_or((eff_lo, eff_hi));

                let off_val = term_bound(a, off_b, goal)?;
                let on_val = term_bound(a, on_b, goal)?;
                if strictly_tighter(off_val, global_extreme, goal) {
                    scratch.tight_off_list.push((pos, off_val, on_val));
                }
            }
        }

        if scratch.tight_off_list.is_empty() {
            base_bound = base_bound.checked_add(global_extreme)?;
        } else if scratch.tight_off_list.len() == 1 {
            let (pos, off_val, on_val) =
                scratch.tight_off_list.first().copied().unwrap_or((0, 0, 0));
            base_bound = base_bound.checked_add(off_val)?;
            let gain = beneficial_delta(off_val, on_val, goal)?;
            if let Some(sd) = scratch.switch_deltas.get_mut(pos) {
                *sd = (*sd).checked_add(gain)?;
            }
        } else if scratch.tight_off_list.len() > budget_k {
            // Since AT MOST `K` switches equal `1`, AT LEAST `len - K >= 1` switches in
            // `tight_off_list` MUST be `0`. Sorting weakest-to-strongest, the adversary sets the
            // `K` strongest switches (`len - K .. len`) to `1`, so the `(len - K)`-th weakest
            // bound (index `len - 1 - K`) holds unconditionally!
            scratch.offs.clear();
            scratch
                .offs
                .extend(scratch.tight_off_list.iter().map(|&(_, off_v, _)| off_v));
            match goal {
                SideGoal::AtLeast(_) => scratch.offs.sort_unstable_by(|x, y| y.cmp(x)),
                SideGoal::AtMost(_) => scratch.offs.sort_unstable(),
            }
            let safe_idx = scratch
                .offs
                .len()
                .saturating_sub(1)
                .saturating_sub(budget_k);
            let kth_safe = scratch
                .offs
                .get(safe_idx)
                .copied()
                .unwrap_or(global_extreme);
            base_bound = base_bound.checked_add(kth_safe)?;
        } else {
            base_bound = base_bound.checked_add(global_extreme)?;
        }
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
        let c = record::Contradiction::DisjunctiveCover {
            row: row_orig_id
                .or(cover_source)
                .unwrap_or_else(|| problem::constraint::Id::new(0)),
            budget_k: u32::try_from(budget_k).unwrap_or(u32::MAX),
            reachable_bound: stats.overall_reachable,
        };
        ws.record_contradiction(c.clone());
        return Err(c);
    }

    let mut progress = false;
    scratch.fill_rank_of_pos(m);

    // Check individual switch forcing (`y_t = 1` or `y_t = 0`) from sorted top-K margins!
    for (pos, &(_, col, trig)) in active_switches.iter().enumerate() {
        let (force_on, force_off) = stats.check_switch_forcing_bounds(scratch, pos, budget_k, goal);
        if force_on {
            match ws.fix_column(
                col,
                trig,
                record::Fixing::Probed,
                row_orig_id.or(cover_source),
            ) {
                working::BoundUpdate::Infeasible => {
                    return Err(ws.log.contradiction.clone().unwrap_or(
                        record::Contradiction::Column {
                            column: problem::column::Id::new(col),
                            row: row_orig_id.or(cover_source),
                        },
                    ));
                }
                working::BoundUpdate::Updated => {
                    ws.log.counts.probing_fixings = ws.log.counts.probing_fixings.saturating_add(1);
                    progress = true;
                }
                working::BoundUpdate::Unchanged => {}
            }
            continue;
        }

        if force_off {
            let off_val = 1 - trig;
            match ws.fix_column(
                col,
                off_val,
                record::Fixing::Probed,
                row_orig_id.or(cover_source),
            ) {
                working::BoundUpdate::Infeasible => {
                    return Err(ws.log.contradiction.clone().unwrap_or(
                        record::Contradiction::Column {
                            column: problem::column::Id::new(col),
                            row: row_orig_id.or(cover_source),
                        },
                    ));
                }
                working::BoundUpdate::Updated => {
                    ws.log.counts.probing_fixings = ws.log.counts.probing_fixings.saturating_add(1);
                    progress = true;
                }
                working::BoundUpdate::Unchanged => {}
            }
        }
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
