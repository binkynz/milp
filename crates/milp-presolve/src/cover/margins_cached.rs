//! Cached per-column switch effects and incremental row spans for cover-margin checks.

use std::collections::BTreeMap;

use super::margins::{self, merge_override};
use crate::{disjunctive_eval, math, working};

#[derive(Clone, Copy)]
pub(super) struct ColSwitchEffect {
    pub(super) switch_slot: usize,
    pub(super) off_bounds: Option<(i64, i64)>,
    pub(super) on_bounds: Option<(i64, i64)>,
}

pub(super) struct CachedCoverRow {
    pub(super) span: math::Span,
    pub(super) affected_terms: Vec<(u32, i64)>,
    pub(super) dirty: bool,
}

pub(super) struct CachedMarginCtx<'a> {
    pub(super) col_effects: &'a BTreeMap<u32, Vec<ColSwitchEffect>>,
    pub(super) surviving_pos: &'a [Option<usize>],
    pub(super) surviving_len: usize,
    pub(super) budget_k: usize,
    pub(super) overrides: &'a BTreeMap<u32, (i64, i64)>,
}

pub(super) type SwitchBoundOverride = Option<(i64, i64)>;

pub(super) fn build_col_switch_effects(
    ws: &working::Working,
    active_switches: &[(usize, u32, i64)],
    off_maps: &[BTreeMap<u32, (i64, i64)>],
    on_maps: &[BTreeMap<u32, (i64, i64)>],
) -> (BTreeMap<u32, Vec<ColSwitchEffect>>, Vec<usize>, usize) {
    let mut per_col_switch: BTreeMap<(u32, usize), (SwitchBoundOverride, SwitchBoundOverride)> =
        BTreeMap::new();
    let mut ops = 0_usize;

    for &(s_idx, _, _) in active_switches {
        if let Some(off_m) = off_maps.get(s_idx) {
            for (&col, &bounds) in off_m {
                ops = ops.saturating_add(1);
                per_col_switch.entry((col, s_idx)).or_insert((None, None)).0 = Some(bounds);
            }
        }
        if let Some(on_m) = on_maps.get(s_idx) {
            for (&col, &bounds) in on_m {
                ops = ops.saturating_add(1);
                per_col_switch.entry((col, s_idx)).or_insert((None, None)).1 = Some(bounds);
            }
        }
    }

    let mut col_effects: BTreeMap<u32, Vec<ColSwitchEffect>> = BTreeMap::new();
    let mut candidate_rows = Vec::new();
    for ((col, switch_slot), (off_bounds, on_bounds)) in per_col_switch {
        col_effects.entry(col).or_default().push(ColSwitchEffect {
            switch_slot,
            off_bounds,
            on_bounds,
        });
    }
    for &col in col_effects.keys() {
        if let Some(r_inc) = ws.inc.row_inc.get(col as usize) {
            ops = ops.saturating_add(r_inc.len());
            candidate_rows.extend_from_slice(r_inc);
        }
    }
    candidate_rows.sort_unstable();
    candidate_rows.dedup();

    (col_effects, candidate_rows, ops)
}

pub(super) fn build_cached_cover_row(
    ws: &working::Working,
    row: &working::WorkingRow,
    col_effects: &BTreeMap<u32, Vec<ColSwitchEffect>>,
    overrides: &BTreeMap<u32, (i64, i64)>,
) -> Option<CachedCoverRow> {
    let mut least = 0_i128;
    let mut most = 0_i128;
    let mut open_least = 0_usize;
    let mut open_most = 0_usize;
    let mut affected_terms = Vec::new();

    for &(col, a) in &row.terms {
        if a == 0 {
            continue;
        }
        let idx = col as usize;
        let (Some(&b), Some(&o)) = (ws.cols.boxes.get(idx), ws.cols.opens.get(idx)) else {
            continue;
        };
        let (eff_lo, eff_hi, lo_open, hi_open) =
            effective_col_box(b, o, overrides.get(&col).copied());
        let coeff = i128::from(a);
        if a > 0 {
            if lo_open {
                open_least = open_least.saturating_add(1);
            } else {
                least = least.checked_add(coeff.checked_mul(i128::from(eff_lo))?)?;
            }
            if hi_open {
                open_most = open_most.saturating_add(1);
            } else {
                most = most.checked_add(coeff.checked_mul(i128::from(eff_hi))?)?;
            }
        } else {
            if hi_open {
                open_least = open_least.saturating_add(1);
            } else {
                least = least.checked_add(coeff.checked_mul(i128::from(eff_hi))?)?;
            }
            if lo_open {
                open_most = open_most.saturating_add(1);
            } else {
                most = most.checked_add(coeff.checked_mul(i128::from(eff_lo))?)?;
            }
        }
        if col_effects.contains_key(&col) {
            affected_terms.push((col, a));
        }
    }

    Some(CachedCoverRow {
        span: math::Span {
            least,
            most,
            open_least,
            open_most,
        },
        affected_terms,
        dirty: false,
    })
}

pub(super) fn effective_col_box(
    b: milp_core::domain::Bounds,
    o: super::math::Open,
    ov: Option<(i64, i64)>,
) -> (i64, i64, bool, bool) {
    match ov {
        Some((ol, oh)) => (
            if o.lower_open { ol } else { b.lower().max(ol) },
            if o.upper_open { oh } else { b.upper().min(oh) },
            false,
            false,
        ),
        None => (b.lower(), b.upper(), o.lower_open, o.upper_open),
    }
}

pub(super) const fn span_always_satisfies(span: math::Span, goal: margins::SideGoal) -> bool {
    match goal {
        margins::SideGoal::AtLeast(lo) => span.open_least == 0 && span.least >= lo,
        margins::SideGoal::AtMost(hi) => span.open_most == 0 && span.most <= hi,
    }
}

pub(super) const fn span_is_violated(span: math::Span, goal: margins::SideGoal) -> bool {
    match goal {
        margins::SideGoal::AtLeast(lo) => span.open_most == 0 && span.most < lo,
        margins::SideGoal::AtMost(hi) => span.open_least == 0 && span.least > hi,
    }
}

pub(super) fn compute_cover_margins_cached(
    ws: &working::Working,
    cached: &CachedCoverRow,
    ctx: &CachedMarginCtx<'_>,
    goal: margins::SideGoal,
) -> (Option<margins::CoverMarginSummary>, usize) {
    let is_open_side = match goal {
        margins::SideGoal::AtLeast(_) => cached.span.open_most > 0,
        margins::SideGoal::AtMost(_) => cached.span.open_least > 0,
    };
    if is_open_side {
        return (None, 1);
    }

    let mut base_bound = match goal {
        margins::SideGoal::AtLeast(_) => cached.span.most,
        margins::SideGoal::AtMost(_) => cached.span.least,
    };
    let mut switch_deltas = vec![0_i128; ctx.surviving_len];
    let mut ops = cached.affected_terms.len();
    let mut tight_off_list: Vec<(usize, i128, i128)> = Vec::new();

    for &(col, a) in &cached.affected_terms {
        let idx = col as usize;
        let (Some(&b), Some(&o)) = (ws.cols.boxes.get(idx), ws.cols.opens.get(idx)) else {
            continue;
        };
        let (eff_lo, eff_hi, _, _) = effective_col_box(b, o, ctx.overrides.get(&col).copied());
        let global_extreme = margins::term_bound(a, (eff_lo, eff_hi), goal);

        let Some(effects) = ctx.col_effects.get(&col) else {
            continue;
        };
        tight_off_list.clear();
        for eff in effects {
            let Some(pos) = ctx.surviving_pos.get(eff.switch_slot).copied().flatten() else {
                continue;
            };
            ops = ops.saturating_add(1);
            let off_b = eff
                .off_bounds
                .map(|(lo, hi)| (lo.max(eff_lo), hi.min(eff_hi)))
                .unwrap_or((eff_lo, eff_hi));
            let on_b = eff
                .on_bounds
                .map(|(lo, hi)| (lo.max(eff_lo), hi.min(eff_hi)))
                .unwrap_or((eff_lo, eff_hi));
            let off_val = margins::term_bound(a, off_b, goal);
            let on_val = margins::term_bound(a, on_b, goal);
            if margins::strictly_tighter(off_val, global_extreme, goal) {
                tight_off_list.push((pos, off_val, on_val));
            }
        }

        if tight_off_list.is_empty() {
            continue;
        }
        if tight_off_list.len() == 1 {
            let (pos, off_val, on_val) = tight_off_list.first().copied().unwrap_or((0, 0, 0));
            base_bound = base_bound
                .saturating_sub(global_extreme)
                .saturating_add(off_val);
            let gain = margins::beneficial_delta(off_val, on_val, goal);
            if let Some(sd) = switch_deltas.get_mut(pos) {
                *sd = (*sd).saturating_add(gain);
            }
        } else if tight_off_list.len() > ctx.budget_k {
            let mut offs: Vec<i128> = tight_off_list.iter().map(|&(_, off_v, _)| off_v).collect();
            match goal {
                margins::SideGoal::AtLeast(_) => offs.sort_unstable_by(|x, y| y.cmp(x)),
                margins::SideGoal::AtMost(_) => offs.sort_unstable(),
            }
            let safe_idx = offs.len().saturating_sub(1).saturating_sub(ctx.budget_k);
            let kth_safe = offs.get(safe_idx).copied().unwrap_or(global_extreme);
            base_bound = base_bound
                .saturating_sub(global_extreme)
                .saturating_add(kth_safe);
        }
    }

    (
        Some(margins::summarize_cover_margins(
            base_bound,
            switch_deltas,
            ctx.budget_k,
            goal,
        )),
        ops,
    )
}

pub(super) fn merge_override_and_touch(
    ws: &working::Working,
    map: &mut BTreeMap<u32, (i64, i64)>,
    row_cache: &mut BTreeMap<usize, CachedCoverRow>,
    pending_rows: &mut Vec<usize>,
    (col, lo, hi): (u32, i64, i64),
) -> bool {
    let idx = col as usize;
    let (Some(&b), Some(&o)) = (ws.cols.boxes.get(idx), ws.cols.opens.get(idx)) else {
        return merge_override(map, col, lo, hi);
    };
    let prev_ov = map.get(&col).copied();
    let old_box = effective_col_box(b, o, prev_ov);
    if !merge_override(map, col, lo, hi) {
        return false;
    }
    let new_box = effective_col_box(b, o, map.get(&col).copied());
    if old_box == new_box {
        return true;
    }
    if let Some(r_inc) = ws.inc.row_inc.get(idx) {
        for &r_idx in r_inc {
            let Some(row) = ws.form.rows.get(r_idx) else {
                continue;
            };
            if !row.live {
                continue;
            }
            if let Some(cached) = row_cache.get_mut(&r_idx) {
                if let Some(coeff) = row
                    .terms
                    .binary_search_by_key(&col, |&(s, _)| s)
                    .ok()
                    .and_then(|pos| row.terms.get(pos))
                    .map(|&(_, a)| a)
                {
                    disjunctive_eval::apply_coeff_delta(&mut cached.span, coeff, old_box, new_box);
                    cached.dirty = true;
                }
            } else {
                pending_rows.push(r_idx);
            }
        }
    }

    true
}

pub(super) fn collect_candidate_rows(
    ws: &working::Working,
    active_switches: &[(usize, u32, i64)],
    off_maps: &[BTreeMap<u32, (i64, i64)>],
    on_maps: &[BTreeMap<u32, (i64, i64)>],
) -> Vec<usize> {
    let mut candidate_rows = Vec::new();
    for &(s_idx, _, _) in active_switches {
        if let Some(off_m) = off_maps.get(s_idx) {
            for &col in off_m.keys() {
                if let Some(r_inc) = ws.inc.row_inc.get(col as usize) {
                    candidate_rows.extend_from_slice(r_inc);
                }
            }
        }
        if let Some(on_m) = on_maps.get(s_idx) {
            for &col in on_m.keys() {
                if let Some(r_inc) = ws.inc.row_inc.get(col as usize) {
                    candidate_rows.extend_from_slice(r_inc);
                }
            }
        }
    }
    candidate_rows.sort_unstable();
    candidate_rows.dedup();
    candidate_rows
}
