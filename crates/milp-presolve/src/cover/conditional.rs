//! Conditional cardinality-cover refutation checks during probing.

use std::collections::BTreeMap;

use milp_core::{clock, problem};
use milp_model::kernel;

use super::extract;
use super::margins;
use super::margins_cached;
use super::prober;
use crate::{disjunctive, record, working};

/// Probe branch state inspected against conditional cardinality covering groups.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ProbeRefutationContext<'a> {
    /// Probed binary column slot.
    pub probe_col: u32,
    /// Fixed binary value tested in the probe branch (`0` or `1`).
    pub probe_val: i64,
    /// Bound tightenings discovered while probing `probe_col = probe_val`.
    pub changes: &'a [disjunctive::BranchChange],
}

/// Evaluates whether a feasible probe branch (`probe_ctx.probe_col = probe_ctx.probe_val`) refutes a
/// conditional covering group (`sum y_s <= K`, `K >= 1`) revealed by tightened bounds in `changes`.
///
/// Returns `Ok(Some(witness))` if refuted (never mutating `ws`), or `Ok(None)` otherwise.
pub(crate) fn check_conditional_covering_refutation(
    ws: &working::Working,
    engine: &mut disjunctive::SparseBranchEngine,
    implications: &kernel::structure::ImplicationTable,
    probe_ctx: ProbeRefutationContext<'_>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<Option<Option<problem::constraint::Id>>, record::Contradiction> {
    let mut prober_slot: Option<prober::SwitchProber> = None;
    check_conditional_covering_refutation_with_prober(
        ws,
        engine,
        implications,
        probe_ctx,
        &mut prober_slot,
        cancel,
        clock,
    )
}

pub(crate) fn check_conditional_covering_refutation_with_prober(
    ws: &working::Working,
    engine: &mut disjunctive::SparseBranchEngine,
    implications: &kernel::structure::ImplicationTable,
    probe_ctx: ProbeRefutationContext<'_>,
    prober: &mut Option<prober::SwitchProber>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<Option<Option<problem::constraint::Id>>, record::Contradiction> {
    let probe_col = probe_ctx.probe_col;
    let probe_val = probe_ctx.probe_val;
    let changes = probe_ctx.changes;
    let mut raw_overrides: Vec<(u32, (i64, i64))> = Vec::with_capacity(changes.len() + 1);
    raw_overrides.push((probe_col, (probe_val, probe_val)));
    let mut candidate_rows = Vec::new();

    for ch in changes {
        raw_overrides.push((ch.col, (ch.lower, ch.upper)));
        if ch.col == probe_col {
            continue;
        }
        let col_idx = ch.col as usize;
        let already_fixed = ws
            .cols
            .boxes
            .get(col_idx)
            .zip(ws.cols.opens.get(col_idx))
            .is_some_and(|(b, o)| o.both_bounded() && b.is_fixed());
        if !already_fixed
            && ch.lower == ch.upper
            && let Some(r_inc) = ws.inc.row_inc.get(col_idx)
        {
            candidate_rows.extend_from_slice(r_inc);
        }
    }
    if candidate_rows.is_empty() {
        return Ok(None);
    }
    candidate_rows.sort_unstable();
    candidate_rows.dedup();
    let overrides = super::sorted_bounds_from_iter(raw_overrides);

    let mut literals_buf: Vec<(u32, i64)> = Vec::new();
    let mut synced = false;

    for r_idx in candidate_rows {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            return Ok(None);
        }
        let Some(row) = ws.form.rows.get(r_idx) else {
            continue;
        };
        if extract::extract_linear_covering_group_with_buf(ws, row, None, &mut literals_buf)
            .is_some()
        {
            continue;
        }
        let Some(group) = extract::extract_linear_covering_group_with_buf(
            ws,
            row,
            Some(&overrides),
            &mut literals_buf,
        ) else {
            continue;
        };
        let sp = prober.get_or_insert_with(|| prober::SwitchProber::new(ws));
        if !synced {
            sp.sync_for_working(ws);
            synced = true;
        }
        let _ = engine;
        match evaluate_covering_group_conditional(
            ws,
            sp,
            implications,
            &group,
            &overrides,
            cancel,
            clock,
        ) {
            GroupEvalOutcome::Refuted(wit) => return Ok(Some(wit)),
            GroupEvalOutcome::NoRefutation => {}
        }
    }

    Ok(None)
}

pub(super) enum GroupEvalOutcome {
    Refuted(Option<problem::constraint::Id>),
    NoRefutation,
}

pub(super) fn evaluate_covering_group_conditional(
    ws: &working::Working,
    prober: &mut prober::SwitchProber,
    implications: &kernel::structure::ImplicationTable,
    group: &super::CoveringGroup,
    overrides: &[(u32, (i64, i64))],
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> GroupEvalOutcome {
    let k = group.literals.len();
    let mut budget = group.budget_k as usize;
    if k < 2 || budget == 0 || budget >= k {
        return GroupEvalOutcome::NoRefutation;
    }

    let mut off_maps: Vec<super::SortedBounds> = vec![Vec::new(); k];
    let mut on_maps: Vec<super::SortedBounds> = vec![Vec::new(); k];
    let mut active_switches = Vec::with_capacity(k);

    for (s_idx, &(col, trig)) in group.literals.iter().enumerate() {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            return GroupEvalOutcome::NoRefutation;
        }
        if !ws.is_binary(col) {
            continue;
        }
        let off_val = 1 - trig;
        let off_res = prober.probe_branch(ws, implications, col, off_val, cancel, clock);
        let on_res = prober.probe_branch(ws, implications, col, trig, cancel, clock);

        match (off_res, on_res) {
            (disjunctive::BranchOutcome::Interrupted, _)
            | (_, disjunctive::BranchOutcome::Interrupted) => {
                return GroupEvalOutcome::NoRefutation;
            }
            (
                disjunctive::BranchOutcome::Infeasible { witness },
                disjunctive::BranchOutcome::Infeasible { .. },
            ) => return GroupEvalOutcome::Refuted(witness.or(group.source)),
            (
                disjunctive::BranchOutcome::Infeasible { witness },
                disjunctive::BranchOutcome::Feasible { .. },
            ) => {
                if budget == 0 {
                    return GroupEvalOutcome::Refuted(witness.or(group.source));
                }
                budget -= 1;
            }
            (
                disjunctive::BranchOutcome::Feasible { .. },
                disjunctive::BranchOutcome::Infeasible { .. },
            ) => {}
            (
                disjunctive::BranchOutcome::Feasible { changes: c_off },
                disjunctive::BranchOutcome::Feasible { changes: c_on },
            ) => {
                let map_off = super::sorted_bounds_from_iter(
                    c_off.into_iter().map(|ch| (ch.col, (ch.lower, ch.upper))),
                );
                let map_on = super::sorted_bounds_from_iter(
                    c_on.into_iter().map(|ch| (ch.col, (ch.lower, ch.upper))),
                );
                if let Some(dst) = off_maps.get_mut(s_idx) {
                    *dst = map_off;
                }
                if let Some(dst) = on_maps.get_mut(s_idx) {
                    *dst = map_on;
                }
                active_switches.push((s_idx, col, trig));
            }
        }
    }

    if active_switches.is_empty() || active_switches.len() <= budget {
        return GroupEvalOutcome::NoRefutation;
    }

    let (col_effects, mut eval_rows, setup_ops) =
        margins_cached::build_col_switch_effects(ws, &active_switches, &off_maps, &on_maps);
    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(setup_ops.div_ceil(8).max(1)).unwrap_or(1),
    );

    let mut local_overrides: BTreeMap<u32, (i64, i64)> = overrides.iter().copied().collect();
    let mut frozen_overrides: super::SortedBounds = overrides.to_vec();
    let mut surviving = active_switches;
    let mut surviving_pos: Vec<Option<usize>> = vec![None; k];
    for (pos, &(s_idx, _, _)) in surviving.iter().enumerate() {
        if let Some(slot) = surviving_pos.get_mut(s_idx) {
            *slot = Some(pos);
        }
    }
    let mut budget_rem = budget;
    let mut row_cache: BTreeMap<usize, margins_cached::CachedCoverRow> = BTreeMap::new();
    let mut margin_scratch = margins::MarginScratch::default();
    let mut force_on = Vec::with_capacity(surviving.len());
    let mut force_off = Vec::with_capacity(surviving.len());

    loop {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            return GroupEvalOutcome::NoRefutation;
        }
        force_on.clear();
        force_on.resize(surviving.len(), false);
        force_off.clear();
        force_off.resize(surviving.len(), false);
        let switch_table = margins::CoverSwitchTable {
            budget_k: budget_rem,
            active_switches: &surviving,
            off_maps: &off_maps,
            on_maps: &on_maps,
            cover_source: group.source,
        };

        for &r_idx in &eval_rows {
            if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
                return GroupEvalOutcome::NoRefutation;
            }
            let Some(row) = ws.form.rows.get(r_idx) else {
                continue;
            };
            if !row.live {
                continue;
            }
            if let std::collections::btree_map::Entry::Vacant(entry) = row_cache.entry(r_idx) {
                clock.record(
                    clock::CounterFamily::Propagation,
                    u64::try_from(row.terms.len().div_ceil(8).max(1)).unwrap_or(1),
                );
                if let Some(built) =
                    margins_cached::build_cached_cover_row(ws, row, &col_effects, &frozen_overrides)
                {
                    entry.insert(built);
                }
            }

            if let Some(cached) = row_cache.get_mut(&r_idx) {
                cached.dirty = false;
            }

            for goal_opt in [
                row.lower.map(margins::SideGoal::AtLeast),
                row.upper.map(margins::SideGoal::AtMost),
            ] {
                let Some(goal) = goal_opt else {
                    continue;
                };
                let summary_opt = if let Some(cached) = row_cache.get(&r_idx) {
                    if margins_cached::span_always_satisfies(cached.span, goal) {
                        continue;
                    }
                    if margins_cached::span_is_violated(cached.span, goal) {
                        return GroupEvalOutcome::Refuted(row.orig_id.or(group.source));
                    }
                    if surviving.is_empty() || cached.affected_terms.is_empty() {
                        continue;
                    }
                    let (summary, ops) = margins_cached::compute_cover_margins_cached(
                        ws,
                        cached,
                        &margins_cached::CachedMarginCtx {
                            col_effects: &col_effects,
                            surviving_pos: &surviving_pos,
                            surviving_len: surviving.len(),
                            budget_k: budget_rem,
                            overrides: &frozen_overrides,
                        },
                        goal,
                        &mut margin_scratch,
                    );
                    clock.record(
                        clock::CounterFamily::Propagation,
                        u64::try_from(ops.div_ceil(8).max(1)).unwrap_or(1),
                    );
                    summary
                } else {
                    clock.record(
                        clock::CounterFamily::Propagation,
                        u64::try_from(
                            row.terms
                                .len()
                                .saturating_add(surviving.len())
                                .div_ceil(8)
                                .max(1),
                        )
                        .unwrap_or(1),
                    );
                    margins::compute_cover_margins_into(
                        ws,
                        row,
                        &switch_table,
                        None,
                        Some(&frozen_overrides),
                        goal,
                        &mut margin_scratch,
                    )
                };

                let Some(stats) = summary_opt else {
                    continue;
                };
                if margins::is_violated(stats.overall_reachable, goal) {
                    return GroupEvalOutcome::Refuted(row.orig_id.or(group.source));
                }
                margin_scratch.fill_rank_of_pos(surviving.len());
                for pos in 0..surviving.len() {
                    let (need_on, need_off) =
                        stats.check_switch_forcing_bounds(&margin_scratch, pos, budget_rem, goal);
                    if need_on && let Some(slot) = force_on.get_mut(pos) {
                        *slot = true;
                    }
                    if need_off && let Some(slot) = force_off.get_mut(pos) {
                        *slot = true;
                    }
                    if force_on.get(pos).copied().unwrap_or(false)
                        && force_off.get(pos).copied().unwrap_or(false)
                    {
                        return GroupEvalOutcome::Refuted(row.orig_id.or(group.source));
                    }
                }
            }
        }

        let any_forced = force_on.iter().any(|&b| b) || force_off.iter().any(|&b| b);
        if !any_forced {
            return GroupEvalOutcome::NoRefutation;
        }

        let prev_budget = budget_rem;
        let mut next_surviving = Vec::with_capacity(surviving.len());
        let mut pending_rows = Vec::new();
        for (pos, &(s_idx, col, trig)) in surviving.iter().enumerate() {
            let f_on = force_on.get(pos).copied().unwrap_or(false);
            let f_off = force_off.get(pos).copied().unwrap_or(false);
            if f_on && f_off {
                return GroupEvalOutcome::Refuted(group.source);
            }
            if f_on {
                if budget_rem == 0 {
                    return GroupEvalOutcome::Refuted(group.source);
                }
                budget_rem -= 1;
                if !margins_cached::merge_override_and_touch(
                    ws,
                    &mut local_overrides,
                    &mut row_cache,
                    &mut pending_rows,
                    (col, trig, trig),
                ) {
                    return GroupEvalOutcome::Refuted(group.source);
                }
                if let Some(mp) = on_maps.get(s_idx) {
                    for &(m_col, (m_lo, m_hi)) in mp {
                        if !margins_cached::merge_override_and_touch(
                            ws,
                            &mut local_overrides,
                            &mut row_cache,
                            &mut pending_rows,
                            (m_col, m_lo, m_hi),
                        ) {
                            return GroupEvalOutcome::Refuted(group.source);
                        }
                    }
                }
            } else if f_off {
                let off_val = 1 - trig;
                if !margins_cached::merge_override_and_touch(
                    ws,
                    &mut local_overrides,
                    &mut row_cache,
                    &mut pending_rows,
                    (col, off_val, off_val),
                ) {
                    return GroupEvalOutcome::Refuted(group.source);
                }
                if let Some(mp) = off_maps.get(s_idx) {
                    for &(m_col, (m_lo, m_hi)) in mp {
                        if !margins_cached::merge_override_and_touch(
                            ws,
                            &mut local_overrides,
                            &mut row_cache,
                            &mut pending_rows,
                            (m_col, m_lo, m_hi),
                        ) {
                            return GroupEvalOutcome::Refuted(group.source);
                        }
                    }
                }
            } else {
                next_surviving.push((s_idx, col, trig));
            }
        }

        frozen_overrides = local_overrides.iter().map(|(&c, &b)| (c, b)).collect();

        surviving_pos.fill(None);
        for (new_pos, &(s_idx, _, _)) in next_surviving.iter().enumerate() {
            if let Some(slot) = surviving_pos.get_mut(s_idx) {
                *slot = Some(new_pos);
            }
        }
        surviving = next_surviving;

        let budget_shrank = budget_rem < prev_budget;
        eval_rows.clear();
        eval_rows.extend(pending_rows);
        for (&r_idx, cached) in &row_cache {
            if cached.dirty
                || (!surviving.is_empty() && budget_shrank && !cached.affected_terms.is_empty())
            {
                eval_rows.push(r_idx);
            }
        }
        eval_rows.sort_unstable();
        eval_rows.dedup();
    }
}
