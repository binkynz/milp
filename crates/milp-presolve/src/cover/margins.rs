//! Exact `i128` activity-margin evaluation across cardinality-cover switch scenarios.

use std::collections::BTreeMap;

use milp_core::problem;

use crate::{record, working};

#[derive(Clone, Copy)]
pub(super) enum SideGoal {
    AtLeast(i128),
    AtMost(i128),
}

pub(super) struct CoverSwitchTable<'a> {
    pub(super) budget_k: usize,
    pub(super) active_switches: &'a [(usize, u32, i64)],
    pub(super) off_maps: &'a [BTreeMap<u32, (i64, i64)>],
    pub(super) on_maps: &'a [BTreeMap<u32, (i64, i64)>],
    pub(super) cover_source: Option<problem::constraint::Id>,
}

pub(super) struct CoverMarginSummary {
    pub(super) base_bound: i128,
    pub(super) switch_deltas: Vec<i128>,
    pub(super) ranked: Vec<(i128, usize)>,
    pub(super) top_k_sum: i128,
    pub(super) top_k_minus_1: i128,
    pub(super) k1th_delta: i128,
    pub(super) overall_reachable: i128,
}

pub(super) fn compute_cover_margins(
    ws: &working::Working,
    row: &working::WorkingRow,
    table: &CoverSwitchTable<'_>,
    overrides: Option<&BTreeMap<u32, (i64, i64)>>,
    goal: SideGoal,
) -> Option<CoverMarginSummary> {
    let budget_k = table.budget_k;
    let active_switches = table.active_switches;
    let off_maps = table.off_maps;
    let on_maps = table.on_maps;
    let m = active_switches.len();
    let mut base_bound = 0_i128;
    let mut switch_deltas = vec![0_i128; m];

    for &(col, a) in &row.terms {
        if a == 0 {
            continue;
        }
        let idx = col as usize;
        let (Some(&b), Some(&o)) = (ws.cols.boxes.get(idx), ws.cols.opens.get(idx)) else {
            continue;
        };
        let ov_b = overrides.and_then(|mp| mp.get(&col)).copied();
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
        let global_extreme = term_bound(a, (eff_lo, eff_hi), goal);

        // Check how each active switch's `y_s == 0` (off) and `y_s == 1` (on) bounds column `col`:
        let mut tight_off_list: Vec<(usize, i128, i128)> = Vec::new();
        for (pos, &(s_idx, _, _)) in active_switches.iter().enumerate() {
            let off_b = off_maps
                .get(s_idx)
                .and_then(|mp| mp.get(&col))
                .copied()
                .map(|(lo, hi)| (lo.max(eff_lo), hi.min(eff_hi)))
                .unwrap_or((eff_lo, eff_hi));
            let on_b = on_maps
                .get(s_idx)
                .and_then(|mp| mp.get(&col))
                .copied()
                .map(|(lo, hi)| (lo.max(eff_lo), hi.min(eff_hi)))
                .unwrap_or((eff_lo, eff_hi));

            let off_val = term_bound(a, off_b, goal);
            let on_val = term_bound(a, on_b, goal);
            if strictly_tighter(off_val, global_extreme, goal) {
                tight_off_list.push((pos, off_val, on_val));
            }
        }

        if tight_off_list.is_empty() {
            base_bound = base_bound.saturating_add(global_extreme);
        } else if tight_off_list.len() == 1 {
            let (pos, off_val, on_val) = tight_off_list.first().copied().unwrap_or((0, 0, 0));
            base_bound = base_bound.saturating_add(off_val);
            let gain = beneficial_delta(off_val, on_val, goal);
            if let Some(sd) = switch_deltas.get_mut(pos) {
                *sd = (*sd).saturating_add(gain);
            }
        } else if tight_off_list.len() > budget_k {
            // Since AT MOST `K` switches equal `1`, AT LEAST `len - K >= 1` switches in
            // `tight_off_list` MUST be `0`. Sorting weakest-to-strongest, the adversary sets the
            // `K` strongest switches (`len - K .. len`) to `1`, so the `(len - K)`-th weakest
            // bound (index `len - 1 - K`) holds unconditionally!
            let mut offs: Vec<i128> = tight_off_list.iter().map(|&(_, off_v, _)| off_v).collect();
            match goal {
                SideGoal::AtLeast(_) => offs.sort_unstable_by(|x, y| y.cmp(x)),
                SideGoal::AtMost(_) => offs.sort_unstable(),
            }
            let safe_idx = offs.len().saturating_sub(1).saturating_sub(budget_k);
            let kth_safe = offs.get(safe_idx).copied().unwrap_or(global_extreme);
            base_bound = base_bound.saturating_add(kth_safe);
        } else {
            base_bound = base_bound.saturating_add(global_extreme);
        }
    }

    Some(summarize_cover_margins(
        base_bound,
        switch_deltas,
        budget_k,
        goal,
    ))
}

pub(super) fn summarize_cover_margins(
    base_bound: i128,
    switch_deltas: Vec<i128>,
    budget_k: usize,
    goal: SideGoal,
) -> CoverMarginSummary {
    let mut ranked: Vec<(i128, usize)> = switch_deltas
        .iter()
        .copied()
        .enumerate()
        .map(|(pos, d)| (d.max(0), pos))
        .collect();
    ranked.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

    let top_k_sum: i128 = ranked.iter().take(budget_k).map(|&(d, _)| d).sum();
    let top_k_minus_1: i128 = ranked
        .iter()
        .take(budget_k.saturating_sub(1))
        .map(|&(d, _)| d)
        .sum();
    let k1th_delta = ranked.get(budget_k).map_or(0, |&(d, _)| d);

    let overall_reachable = match goal {
        SideGoal::AtLeast(_) => base_bound.saturating_add(top_k_sum),
        SideGoal::AtMost(_) => base_bound.saturating_sub(top_k_sum),
    };

    CoverMarginSummary {
        base_bound,
        switch_deltas,
        ranked,
        top_k_sum,
        top_k_minus_1,
        k1th_delta,
        overall_reachable,
    }
}

pub(super) fn build_rank_of_pos(ranked: &[(i128, usize)], m: usize) -> Vec<usize> {
    let mut rank_of_pos = vec![0_usize; m];
    for (rk, &(_, pos)) in ranked.iter().enumerate() {
        if let Some(slot) = rank_of_pos.get_mut(pos) {
            *slot = rk;
        }
    }

    rank_of_pos
}

pub(super) fn check_switch_forcing_bounds(
    summary: &CoverMarginSummary,
    pos: usize,
    rank_of_pos: &[usize],
    budget_k: usize,
    goal: SideGoal,
) -> (bool, bool) {
    let my_delta = summary.switch_deltas.get(pos).copied().unwrap_or(0).max(0);
    let my_rank = rank_of_pos.get(pos).copied().unwrap_or(usize::MAX);

    let max_without_t = if my_rank < budget_k {
        summary
            .top_k_sum
            .saturating_sub(my_delta)
            .saturating_add(summary.k1th_delta)
    } else {
        summary.top_k_sum
    };
    let reach_off = match goal {
        SideGoal::AtLeast(_) => summary.base_bound.saturating_add(max_without_t),
        SideGoal::AtMost(_) => summary.base_bound.saturating_sub(max_without_t),
    };

    let max_with_t = if my_rank < budget_k.saturating_sub(1) {
        summary.top_k_sum
    } else {
        summary.top_k_minus_1.saturating_add(my_delta)
    };
    let reach_on = match goal {
        SideGoal::AtLeast(_) => summary.base_bound.saturating_add(max_with_t),
        SideGoal::AtMost(_) => summary.base_bound.saturating_sub(max_with_t),
    };

    (is_violated(reach_off, goal), is_violated(reach_on, goal))
}

pub(super) fn merge_override(
    map: &mut BTreeMap<u32, (i64, i64)>,
    col: u32,
    lo: i64,
    hi: i64,
) -> bool {
    if lo > hi {
        return false;
    }
    match map.get_mut(&col) {
        Some((cur_lo, cur_hi)) => {
            *cur_lo = (*cur_lo).max(lo);
            *cur_hi = (*cur_hi).min(hi);
            *cur_lo <= *cur_hi
        }
        None => {
            map.insert(col, (lo, hi));
            true
        }
    }
}

pub(super) fn evaluate_cover_side(
    ws: &mut working::Working,
    row: &working::WorkingRow,
    table: &CoverSwitchTable<'_>,
    goal: SideGoal,
) -> Result<bool, record::Contradiction> {
    let budget_k = table.budget_k;
    let active_switches = table.active_switches;
    let cover_source = table.cover_source;
    let m = active_switches.len();
    let Some(summary) = compute_cover_margins(ws, row, table, None, goal) else {
        return Ok(false);
    };

    if is_violated(summary.overall_reachable, goal) {
        let c = record::Contradiction::DisjunctiveCover {
            row: row
                .orig_id
                .or(cover_source)
                .unwrap_or_else(|| problem::constraint::Id::new(0)),
            budget_k: u32::try_from(budget_k).unwrap_or(u32::MAX),
            reachable_bound: summary.overall_reachable,
        };
        ws.record_contradiction(c.clone());
        return Err(c);
    }

    let mut progress = false;
    let rank_of_pos = build_rank_of_pos(&summary.ranked, m);

    // Check individual switch forcing (`y_t = 1` or `y_t = 0`) from sorted top-K margins!
    for (pos, &(_, col, trig)) in active_switches.iter().enumerate() {
        let (force_on, force_off) =
            check_switch_forcing_bounds(&summary, pos, &rank_of_pos, budget_k, goal);
        if force_on {
            match ws.fix_column(
                col,
                trig,
                record::Fixing::Probed,
                row.orig_id.or(cover_source),
            ) {
                working::BoundUpdate::Infeasible => {
                    return Err(ws.log.contradiction.clone().unwrap_or(
                        record::Contradiction::Column {
                            column: problem::column::Id::new(col),
                            row: row.orig_id.or(cover_source),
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
                row.orig_id.or(cover_source),
            ) {
                working::BoundUpdate::Infeasible => {
                    return Err(ws.log.contradiction.clone().unwrap_or(
                        record::Contradiction::Column {
                            column: problem::column::Id::new(col),
                            row: row.orig_id.or(cover_source),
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

pub(super) fn term_bound(a: i64, bounds: (i64, i64), goal: SideGoal) -> i128 {
    let pick_upper = match (goal, a > 0) {
        (SideGoal::AtLeast(_), true) | (SideGoal::AtMost(_), false) => true,
        (SideGoal::AtLeast(_), false) | (SideGoal::AtMost(_), true) => false,
    };
    let val = if pick_upper { bounds.1 } else { bounds.0 };

    i128::from(a).saturating_mul(i128::from(val))
}

pub(super) const fn strictly_tighter(cand: i128, base: i128, goal: SideGoal) -> bool {
    match goal {
        SideGoal::AtLeast(_) => cand < base,
        SideGoal::AtMost(_) => cand > base,
    }
}

pub(super) const fn beneficial_delta(off_v: i128, on_v: i128, goal: SideGoal) -> i128 {
    let d = match goal {
        SideGoal::AtLeast(_) => on_v.saturating_sub(off_v),
        SideGoal::AtMost(_) => off_v.saturating_sub(on_v),
    };
    if d > 0 { d } else { 0 }
}

pub(super) const fn is_violated(bound: i128, goal: SideGoal) -> bool {
    match goal {
        SideGoal::AtLeast(lo) => bound < lo,
        SideGoal::AtMost(hi) => bound > hi,
    }
}
