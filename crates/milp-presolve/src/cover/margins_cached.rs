//! Cached per-column switch effects and incremental row spans for cover-margin checks.

use std::collections::BTreeMap;

use super::margins;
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

/// Strictly ascending `(col_slot, effects)` lookup table indexed by column slot.
pub(super) type ColSwitchEffects = Vec<(u32, Vec<ColSwitchEffect>)>;

pub(super) struct CachedMarginCtx<'a> {
    pub(super) col_effects: &'a [(u32, Vec<ColSwitchEffect>)],
    pub(super) surviving_pos: &'a [Option<usize>],
    pub(super) surviving_len: usize,
    pub(super) budget_k: usize,
    pub(super) overrides: &'a [(u32, (i64, i64))],
}

#[inline]
pub(super) fn col_effects_get(
    col_effects: &[(u32, Vec<ColSwitchEffect>)],
    col: u32,
) -> Option<&[ColSwitchEffect]> {
    let idx = col_effects.binary_search_by_key(&col, |e| e.0).ok()?;
    col_effects.get(idx).map(|(_, list)| list.as_slice())
}

pub(super) fn build_col_switch_effects(
    ws: &working::Working,
    active_switches: &[(usize, u32, i64)],
    off_maps: &[super::SortedBounds],
    on_maps: &[super::SortedBounds],
) -> (ColSwitchEffects, Vec<usize>, usize) {
    let mut raw: Vec<(u32, usize, bool, (i64, i64))> = Vec::new();
    let mut ops = 0_usize;

    for &(s_idx, _, _) in active_switches {
        if let Some(off_m) = off_maps.get(s_idx) {
            for &(col, bounds) in off_m {
                ops = ops.saturating_add(1);
                raw.push((col, s_idx, false, bounds));
            }
        }
        if let Some(on_m) = on_maps.get(s_idx) {
            for &(col, bounds) in on_m {
                ops = ops.saturating_add(1);
                raw.push((col, s_idx, true, bounds));
            }
        }
    }
    raw.sort_unstable_by_key(|&(col, s_idx, is_on, _)| (col, s_idx, is_on));

    let mut col_effects: ColSwitchEffects = Vec::new();
    for (col, switch_slot, is_on, bounds) in raw {
        let effects = match col_effects.last_mut() {
            Some((last_col, list)) if *last_col == col => list,
            _ => {
                col_effects.push((col, Vec::new()));
                match col_effects.last_mut() {
                    Some((_, list)) => list,
                    None => continue,
                }
            }
        };
        let entry = match effects.last_mut() {
            Some(last) if last.switch_slot == switch_slot => last,
            _ => {
                effects.push(ColSwitchEffect {
                    switch_slot,
                    off_bounds: None,
                    on_bounds: None,
                });
                match effects.last_mut() {
                    Some(last) => last,
                    None => continue,
                }
            }
        };
        if is_on {
            entry.on_bounds = Some(bounds);
        } else {
            entry.off_bounds = Some(bounds);
        }
    }

    let mut candidate_rows = Vec::new();
    for (col, _) in &col_effects {
        if let Some(r_inc) = ws.inc.row_inc.get(*col as usize) {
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
    col_effects: &[(u32, Vec<ColSwitchEffect>)],
    overrides: &[(u32, (i64, i64))],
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
            effective_col_box(b, o, super::sorted_bounds_get(overrides, col));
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
        if col_effects_get(col_effects, col).is_some() {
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
    scratch: &mut margins::MarginScratch,
) -> (Option<margins::MarginStats>, usize) {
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
    scratch.prepare_deltas(ctx.surviving_len);
    let mut ops = cached.affected_terms.len();

    for &(col, a) in &cached.affected_terms {
        let idx = col as usize;
        let (Some(&b), Some(&o)) = (ws.cols.boxes.get(idx), ws.cols.opens.get(idx)) else {
            continue;
        };
        let (eff_lo, eff_hi, _, _) =
            effective_col_box(b, o, super::sorted_bounds_get(ctx.overrides, col));
        let Some(global_extreme) = margins::term_bound(a, (eff_lo, eff_hi), goal) else {
            return (None, ops);
        };

        let Some(effects) = col_effects_get(ctx.col_effects, col) else {
            continue;
        };
        scratch.tight_off_list.clear();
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
            let (Some(off_val), Some(on_val)) = (
                margins::term_bound(a, off_b, goal),
                margins::term_bound(a, on_b, goal),
            ) else {
                return (None, ops);
            };
            if margins::strictly_tighter(off_val, global_extreme, goal) {
                scratch.tight_off_list.push((pos, off_val, on_val));
            }
        }

        if scratch.tight_off_list.is_empty() {
            continue;
        }
        if scratch.tight_off_list.len() == 1 {
            let (pos, off_val, on_val) =
                scratch.tight_off_list.first().copied().unwrap_or((0, 0, 0));
            let Some(next_base) = shift_bound(base_bound, global_extreme, off_val) else {
                return (None, ops);
            };
            base_bound = next_base;
            let Some(gain) = margins::beneficial_delta(off_val, on_val, goal) else {
                return (None, ops);
            };
            if let Some(sd) = scratch.switch_deltas.get_mut(pos) {
                let Some(next_sd) = (*sd).checked_add(gain) else {
                    return (None, ops);
                };
                *sd = next_sd;
            }
        } else if scratch.tight_off_list.len() > ctx.budget_k {
            scratch.offs.clear();
            scratch
                .offs
                .extend(scratch.tight_off_list.iter().map(|&(_, off_v, _)| off_v));
            match goal {
                margins::SideGoal::AtLeast(_) => scratch.offs.sort_unstable_by(|x, y| y.cmp(x)),
                margins::SideGoal::AtMost(_) => scratch.offs.sort_unstable(),
            }
            let safe_idx = scratch
                .offs
                .len()
                .saturating_sub(1)
                .saturating_sub(ctx.budget_k);
            let kth_safe = scratch
                .offs
                .get(safe_idx)
                .copied()
                .unwrap_or(global_extreme);
            let Some(next_base) = shift_bound(base_bound, global_extreme, kth_safe) else {
                return (None, ops);
            };
            base_bound = next_base;
        }
    }

    (
        margins::summarize_cover_margins_into(base_bound, ctx.budget_k, goal, scratch),
        ops,
    )
}

fn shift_bound(base: i128, old_term: i128, new_term: i128) -> Option<i128> {
    if let Some(delta) = new_term.checked_sub(old_term)
        && let Some(shifted) = base.checked_add(delta)
    {
        return Some(shifted);
    }
    base.checked_sub(old_term)?.checked_add(new_term)
}

fn merge_override(map: &mut BTreeMap<u32, (i64, i64)>, col: u32, lo: i64, hi: i64) -> bool {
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
                    match disjunctive_eval::apply_coeff_delta(
                        &mut cached.span,
                        coeff,
                        old_box,
                        new_box,
                    ) {
                        disjunctive_eval::DeltaOutcome::Unchanged => {}
                        disjunctive_eval::DeltaOutcome::Updated => {
                            cached.dirty = true;
                        }
                        disjunctive_eval::DeltaOutcome::Overflow => {
                            row_cache.remove(&r_idx);
                            pending_rows.push(r_idx);
                        }
                    }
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
    off_maps: &[super::SortedBounds],
    on_maps: &[super::SortedBounds],
) -> Vec<usize> {
    let mut candidate_rows = Vec::new();
    for &(s_idx, _, _) in active_switches {
        if let Some(off_m) = off_maps.get(s_idx) {
            for &(col, _) in off_m {
                if let Some(r_inc) = ws.inc.row_inc.get(col as usize) {
                    candidate_rows.extend_from_slice(r_inc);
                }
            }
        }
        if let Some(on_m) = on_maps.get(s_idx) {
            for &(col, _) in on_m {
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

#[cfg(test)]
mod tests {
    use milp_core::{clock, domain, problem};

    use super::super::margins;
    use crate::working;

    #[test]
    fn cached_cover_margin_avoids_intermediate_overflow_and_saturation() {
        let e37 = 10_000_000_000_000_000_000_000_000_000_000_000_000_i128;
        assert_eq!(
            super::shift_bound(16 * e37, -5 * e37, -6 * e37),
            Some(15 * e37)
        );
        assert_eq!(
            super::shift_bound(16 * e37, 15 * e37, -15 * e37),
            Some(-14 * e37)
        );
        assert_eq!(super::shift_bound(i128::MAX, 0, 1), None);

        // Build a minimal working state where a single switch tightens a term from -5e37 to -6e37
        // while cached.span.most = 1.6e38 (so 1.6e38 - (-5e37) would overflow i128).
        let tag = problem::constraint::Origin::Model(problem::constraint::Tag::new(0));
        let mut b = problem::builder::Builder::new();
        let x = b.add_integer(-6, -5).expect("x");
        b.add_linear_domain(vec![(x, 1)], domain::Range::AtMost(-5), tag)
            .expect("r");
        b.objective(vec![(x, 1)]).expect("obj");
        let prob = b.build().expect("prob");
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let ws = working::Working::from_problem(&prob, None, &mut clk).expect("ws");

        let coeff = 9_000_000_000_000_000_000_i64;
        let base = i128::MAX - 10;
        let cached = super::CachedCoverRow {
            span: crate::math::Span {
                least: base,
                most: base,
                open_least: 0,
                open_most: 0,
            },
            affected_terms: vec![(0, coeff)],
            dirty: false,
        };
        let eff = super::ColSwitchEffect {
            switch_slot: 0,
            off_bounds: Some((-6, -6)),
            on_bounds: Some((-5, -5)),
        };
        let col_effects = vec![(0_u32, vec![eff])];
        let surviving_pos = vec![Some(0)];
        let ctx = super::CachedMarginCtx {
            col_effects: &col_effects,
            surviving_pos: &surviving_pos,
            surviving_len: 1,
            budget_k: 1,
            overrides: &[],
        };
        let goal = margins::SideGoal::AtLeast(base - 20 * i128::from(coeff));
        let mut scratch = margins::MarginScratch::default();
        let (summary, _) =
            super::compute_cover_margins_cached(&ws, &cached, &ctx, goal, &mut scratch);
        let summary = summary.expect("exact delta update must not overflow");
        let expected_base = base - i128::from(coeff);
        assert_eq!(summary.base_bound, expected_base);
        assert_eq!(summary.overall_reachable, base);
        assert!(!margins::is_violated(summary.overall_reachable, goal));
    }
}
