//! Generalized conditional cardinality-covering refutation and switch fixing pass.

use milp_core::{clock, domain, problem};
use milp_model::{kernel, policy};

use super::margins;
use super::margins_cached;
use super::prober;
use crate::{disjunctive, record, working};

/// Evaluates generalized conditional cardinality covering refutations (`sum y_s <= K`, `K >= 1`)
/// in exact `i128` `O(k log k)` across arbitrary row lengths!
///
/// For each covering group `(S, K)`, propagates both `y_s = 0` (inactive) and `y_s = 1`
/// (active) per switch, computes exact per-switch independent scenario deltas `delta_s`,
/// and checks top-`K` activity margins against EVERY linear row touching affected columns:
/// - If `base + top_K < L` (or `base - top_K > U`), returns exact `Contradiction::DisjunctiveCover`.
/// - If omitting `t` breaks feasibility, forces `y_t = 1`.
/// - If activating `t` (`delta_t` + top-`K-1` others) breaks feasibility, forces `y_t = 0`.
pub(crate) fn run_cardinality_covering_refutations(
    ws: &mut working::Working,
    implications: &kernel::structure::ImplicationTable,
    groups: &[super::CoveringGroup],
    cost: &mut super::ProbeCost,
    probing_roi: policy::Switch,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<bool, record::Contradiction> {
    if groups.is_empty() || clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
        return Ok(false);
    }

    const MIN_WARMUP_SWITCHES: u64 = 24;
    const MIN_WARMUP_WORK_UNITS: u64 = 1_024;
    const MIN_REDUCTIONS_PER_K_WU: u64 = 2;

    let mut progress = false;
    let mut prober = prober::SwitchProber::new(ws);
    let start_sub = clock.spent_sub_ticks();
    let start_fixings = ws.log.counts.probing_fixings;
    let mut switches_probed = 0_u64;

    for group in groups {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            return Ok(progress);
        }
        let spent_wu = clock::DetClock::sub_ticks_to_work_units(
            clock.spent_sub_ticks().saturating_sub(start_sub),
        );
        let reductions =
            u64::try_from(ws.log.counts.probing_fixings.saturating_sub(start_fixings)).unwrap_or(0);
        if probing_roi.is_on()
            && switches_probed >= MIN_WARMUP_SWITCHES
            && spent_wu >= MIN_WARMUP_WORK_UNITS
            && reductions.saturating_mul(1_000) < spent_wu.saturating_mul(MIN_REDUCTIONS_PER_K_WU)
        {
            break;
        }
        let k = group.literals.len();
        let mut budget = group.budget_k as usize;
        if k < 2 || budget == 0 || budget >= k || !cost.fits(k, clock) {
            continue;
        }

        // Probe inactive (`1 - trigger_val`) and active (`trigger_val`) branches for all switches.
        if group.sense == super::GroupSense::ExactlyOne {
            prober.begin_group(&group.literals);
        }
        let mut off_maps: Vec<super::SortedBounds> = vec![Vec::new(); k];
        let mut on_maps: Vec<super::SortedBounds> = vec![Vec::new(); k];
        let mut non_group_on_counts: Vec<usize> = vec![0; k];
        let mut active_switches = Vec::with_capacity(k);
        let mut complete = true;

        for (s_idx, &(col, trig)) in group.literals.iter().enumerate() {
            if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
                return Ok(progress);
            }
            if !ws.is_binary(col) {
                if group.sense == super::GroupSense::ExactlyOne {
                    match ws.fixed_value(col) {
                        Some(v) if v == trig => {
                            if budget == 0 {
                                let c = record::Contradiction::Column {
                                    column: problem::column::Id::new(col),
                                    row: group.source,
                                };
                                ws.record_contradiction(c.clone());
                                return Err(c);
                            }
                            budget -= 1;
                        }
                        Some(v) if v == 1 - trig => {}
                        _ => {
                            complete = false;
                        }
                    }
                }
                continue;
            }
            // The refutation needs every switch; abandon a group that cannot finish.
            if !cost.fits(k.saturating_sub(s_idx), clock) {
                complete = false;
                break;
            }
            switches_probed = switches_probed.saturating_add(1);
            let off_val = 1 - trig;
            let switch_start = clock.spent_sub_ticks();
            let off_res = prober.probe_branch(ws, implications, col, off_val, cancel, clock);
            let on_res = prober.probe_branch(ws, implications, col, trig, cancel, clock);
            if !matches!(off_res, disjunctive::BranchOutcome::Interrupted)
                && !matches!(on_res, disjunctive::BranchOutcome::Interrupted)
            {
                cost.record(clock.spent_sub_ticks().saturating_sub(switch_start));
            }

            match (off_res, on_res) {
                (disjunctive::BranchOutcome::Interrupted, _)
                | (_, disjunctive::BranchOutcome::Interrupted) => {
                    return Ok(progress);
                }
                (
                    disjunctive::BranchOutcome::Infeasible { witness },
                    disjunctive::BranchOutcome::Infeasible { .. },
                ) => {
                    let c = record::Contradiction::ProbeBothInfeasible {
                        column: problem::column::Id::new(col),
                        low_witness: witness,
                        high_witness: witness,
                    };
                    ws.record_contradiction(c.clone());
                    return Err(c);
                }
                (
                    disjunctive::BranchOutcome::Infeasible { witness },
                    disjunctive::BranchOutcome::Feasible { changes: c_on },
                ) => {
                    if budget == 0 {
                        let c = record::Contradiction::Column {
                            column: problem::column::Id::new(col),
                            row: witness.or(group.source),
                        };
                        ws.record_contradiction(c.clone());
                        return Err(c);
                    }
                    budget -= 1;
                    match ws.fix_column(col, trig, record::Fixing::Probed, witness) {
                        working::BoundUpdate::Infeasible => {
                            return Err(ws.log.contradiction.clone().unwrap_or(
                                record::Contradiction::Column {
                                    column: problem::column::Id::new(col),
                                    row: witness,
                                },
                            ));
                        }
                        working::BoundUpdate::Updated => {
                            ws.log.counts.probing_fixings =
                                ws.log.counts.probing_fixings.saturating_add(1);
                            progress = true;
                            prober.invalidate_base_spans(ws);
                        }
                        working::BoundUpdate::Unchanged => {}
                    }
                    if group.sense == super::GroupSense::ExactlyOne && !c_on.is_empty() {
                        clock.record(
                            clock::CounterFamily::Propagation,
                            u64::try_from(c_on.len().div_ceil(8).max(1)).unwrap_or(1),
                        );
                        let mut applied = false;
                        for ch in c_on {
                            if ch.col == col {
                                continue;
                            }
                            if tighten_column_interval(
                                ws,
                                ch.col,
                                ch.lower,
                                ch.upper,
                                witness.or(group.source),
                            )? {
                                progress = true;
                                applied = true;
                            }
                        }
                        if applied {
                            prober.invalidate_base_spans(ws);
                        }
                    }
                    continue;
                }
                (
                    disjunctive::BranchOutcome::Feasible { .. },
                    disjunctive::BranchOutcome::Infeasible { witness },
                ) => {
                    match ws.fix_column(col, off_val, record::Fixing::Probed, witness) {
                        working::BoundUpdate::Infeasible => {
                            return Err(ws.log.contradiction.clone().unwrap_or(
                                record::Contradiction::Column {
                                    column: problem::column::Id::new(col),
                                    row: witness,
                                },
                            ));
                        }
                        working::BoundUpdate::Updated => {
                            ws.log.counts.probing_fixings =
                                ws.log.counts.probing_fixings.saturating_add(1);
                            progress = true;
                            prober.invalidate_base_spans(ws);
                        }
                        working::BoundUpdate::Unchanged => {}
                    }
                    continue;
                }
                (
                    disjunctive::BranchOutcome::Feasible { changes: c_off },
                    disjunctive::BranchOutcome::Feasible { changes: c_on },
                ) => {
                    let map_off = super::sorted_bounds_from_iter(
                        c_off.into_iter().map(|ch| (ch.col, (ch.lower, ch.upper))),
                    );
                    let mut non_group_on = 0_usize;
                    if group.sense == super::GroupSense::ExactlyOne {
                        for ch in &c_on {
                            if !prober.is_group_col(ch.col) {
                                non_group_on = non_group_on.saturating_add(1);
                            }
                        }
                    }
                    let map_on = super::sorted_bounds_from_iter(
                        c_on.into_iter().map(|ch| (ch.col, (ch.lower, ch.upper))),
                    );
                    if let Some(dst) = off_maps.get_mut(s_idx) {
                        *dst = map_off;
                    }
                    if let Some(dst) = on_maps.get_mut(s_idx) {
                        *dst = map_on;
                    }
                    if let Some(cnt) = non_group_on_counts.get_mut(s_idx) {
                        *cnt = non_group_on;
                    }
                    active_switches.push((s_idx, col, trig));
                }
            }
        }

        if complete && group.sense == super::GroupSense::ExactlyOne && budget == 1 {
            if active_switches.is_empty() {
                let c = record::Contradiction::DisjunctiveCover {
                    row: group
                        .source
                        .unwrap_or_else(|| problem::constraint::Id::new(0)),
                    budget_k: 1,
                    reachable_bound: 0,
                };
                ws.record_contradiction(c.clone());
                return Err(c);
            }
            if let [(_, sole_col, sole_trig)] = active_switches.as_slice() {
                match ws.fix_column(*sole_col, *sole_trig, record::Fixing::Probed, group.source) {
                    working::BoundUpdate::Infeasible => {
                        return Err(ws.log.contradiction.clone().unwrap_or(
                            record::Contradiction::Column {
                                column: problem::column::Id::new(*sole_col),
                                row: group.source,
                            },
                        ));
                    }
                    working::BoundUpdate::Updated => {
                        ws.log.counts.probing_fixings =
                            ws.log.counts.probing_fixings.saturating_add(1);
                        progress = true;
                        prober.invalidate_base_spans(ws);
                    }
                    working::BoundUpdate::Unchanged => {}
                }
            }
            if harvest_exactly_one_bounds(
                ws,
                &prober,
                &active_switches,
                &on_maps,
                &non_group_on_counts,
                group.source,
                clock,
            )? {
                progress = true;
                prober.invalidate_base_spans(ws);
            }
        }

        if !complete || budget == 0 || active_switches.len() <= budget {
            continue;
        }

        // Collect all candidate linear rows touching ANY column affected by these switches.
        let candidate_rows =
            margins_cached::collect_candidate_rows(ws, &active_switches, &off_maps, &on_maps);

        let switch_table = margins::CoverSwitchTable {
            budget_k: budget,
            active_switches: &active_switches,
            off_maps: &off_maps,
            on_maps: &on_maps,
            cover_source: group.source,
        };
        let mut group_progress = false;
        // Evaluate every candidate linear row in exact `i128` `O(k log k)` (zero row-length cutoff!).
        for r_idx in candidate_rows {
            if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
                return Ok(progress);
            }
            let Some(row) = ws.form.rows.get(r_idx).cloned() else {
                continue;
            };
            if !row.live {
                continue;
            }
            clock.record(
                clock::CounterFamily::Propagation,
                u64::try_from(
                    row.terms
                        .len()
                        .saturating_add(active_switches.len())
                        .div_ceil(8)
                        .max(1),
                )
                .unwrap_or(1),
            );

            // Check `lower` side (`a^T x >= L` via maximizing contributions) and `upper` side (`<= U`).
            if let Some(lo_target) = row.lower {
                group_progress |= margins::evaluate_cover_side(
                    ws,
                    &row,
                    &switch_table,
                    margins::SideGoal::AtLeast(lo_target),
                )?;
            }
            if let Some(hi_target) = row.upper {
                group_progress |= margins::evaluate_cover_side(
                    ws,
                    &row,
                    &switch_table,
                    margins::SideGoal::AtMost(hi_target),
                )?;
            }
        }

        if group_progress {
            progress = true;
            prober.invalidate_base_spans(ws);
        }
    }

    Ok(progress)
}

fn harvest_exactly_one_bounds(
    ws: &mut working::Working,
    prober: &prober::SwitchProber,
    active_switches: &[(usize, u32, i64)],
    on_maps: &[super::SortedBounds],
    non_group_on_counts: &[usize],
    witness: Option<problem::constraint::Id>,
    clock: &mut clock::DetClock,
) -> Result<bool, record::Contradiction> {
    let Some((min_s_idx, min_non_group)) = active_switches
        .iter()
        .filter_map(|&(s_idx, _, _)| non_group_on_counts.get(s_idx).map(|&cnt| (s_idx, cnt)))
        .min_by_key(|&(_, cnt)| cnt)
    else {
        return Ok(false);
    };
    if min_non_group == 0 {
        return Ok(false);
    }
    let Some(base_map) = on_maps.get(min_s_idx) else {
        return Ok(false);
    };

    let mut progress = false;
    let mut ops = 0_usize;
    for &(col, (base_lo, base_hi)) in base_map {
        if prober.is_group_col(col) {
            continue;
        }
        let idx = col as usize;
        let (Some(&cur_box), Some(&cur_open)) = (ws.cols.boxes.get(idx), ws.cols.opens.get(idx))
        else {
            continue;
        };
        ops = ops.saturating_add(1);
        let mut common_lo = base_lo;
        let mut common_hi = base_hi;
        let mut present_in_all = true;
        for &(s_idx, _, _) in active_switches {
            if s_idx == min_s_idx {
                continue;
            }
            ops = ops.saturating_add(1);
            let Some((lo, hi)) = on_maps
                .get(s_idx)
                .and_then(|mp| super::sorted_bounds_get(mp, col))
            else {
                present_in_all = false;
                break;
            };
            common_lo = common_lo.min(lo);
            common_hi = common_hi.max(hi);
            if !cur_open.lower_open
                && common_lo <= cur_box.lower()
                && !cur_open.upper_open
                && common_hi >= cur_box.upper()
            {
                present_in_all = false;
                break;
            }
        }
        if !present_in_all {
            continue;
        }
        if tighten_column_interval(ws, col, common_lo, common_hi, witness)? {
            progress = true;
        }
    }
    if ops > 0 {
        clock.record(
            clock::CounterFamily::Propagation,
            u64::try_from(ops.div_ceil(8).max(1)).unwrap_or(1),
        );
    }

    Ok(progress)
}

pub(super) fn tighten_column_interval(
    ws: &mut working::Working,
    col: u32,
    lo: i64,
    hi: i64,
    witness: Option<problem::constraint::Id>,
) -> Result<bool, record::Contradiction> {
    let mut updated = false;
    for (side, val) in [(domain::Side::Lower, lo), (domain::Side::Upper, hi)] {
        match ws.tighten_bound(col, side, val, record::Fixing::Probed, witness) {
            working::BoundUpdate::Infeasible => {
                return Err(ws.log.contradiction.clone().unwrap_or(
                    record::Contradiction::Column {
                        column: problem::column::Id::new(col),
                        row: witness,
                    },
                ));
            }
            working::BoundUpdate::Updated => {
                ws.log.counts.probing_fixings = ws.log.counts.probing_fixings.saturating_add(1);
                updated = true;
            }
            working::BoundUpdate::Unchanged => {}
        }
    }

    Ok(updated)
}

fn card_directly_violated(ws: &working::Working, card: &working::WorkingCardinality) -> bool {
    let mut fixed_ones = 0_u32;
    let mut max_ones = 0_u32;
    for &s in &card.columns {
        match ws.fixed_value(s) {
            Some(1) => {
                fixed_ones = fixed_ones.saturating_add(1);
                max_ones = max_ones.saturating_add(1);
            }
            Some(0) => {}
            Some(_) => return true,
            None => max_ones = max_ones.saturating_add(1),
        }
    }
    match card.sense {
        problem::constraint::CardinalitySense::AtMost => fixed_ones > card.rhs,
        problem::constraint::CardinalitySense::AtLeast => max_ones < card.rhs,
        problem::constraint::CardinalitySense::Equal => {
            fixed_ones > card.rhs || max_ones < card.rhs
        }
    }
}

/// Independently re-verifies a [`record::Contradiction::DisjunctiveCover`] witness
/// against the live working state and implication table.
pub(crate) fn verify_disjunctive_cover(
    ws: &working::Working,
    implications: &kernel::structure::ImplicationTable,
    target_row: problem::constraint::Id,
    budget_k: u32,
    clock: &mut clock::DetClock,
) -> bool {
    if budget_k == 0 {
        return false;
    }
    if ws.form.cardinalities.iter().any(|card| {
        card.live && card.orig_id == Some(target_row) && card_directly_violated(ws, card)
    }) {
        return true;
    }
    if budget_k == 1
        && ws.form.rows.iter().any(|rw| {
            rw.live
                && rw.orig_id == Some(target_row)
                && rw.lower == Some(1)
                && rw.upper == Some(1)
                && super::math::Span::over(&rw.terms, &ws.cols.boxes, &ws.cols.opens)
                    .is_some_and(|sp| sp.is_infeasible(rw.lower, rw.upper))
        })
    {
        return true;
    }

    let groups = super::extract::extract_covering_groups(ws);
    if groups.is_empty() {
        return false;
    }
    let mut sp = prober::SwitchProber::new(ws);
    for group in groups {
        if clock.is_frame_expired() {
            return false;
        }
        if group.budget_k < budget_k {
            continue;
        }
        let k = group.literals.len();
        let mut budget = group.budget_k as usize;
        if k < 2 || budget == 0 || budget >= k {
            continue;
        }
        if group.sense == super::GroupSense::ExactlyOne {
            sp.begin_group(&group.literals);
        }
        let mut off_maps: Vec<super::SortedBounds> = vec![Vec::new(); k];
        let mut on_maps: Vec<super::SortedBounds> = vec![Vec::new(); k];
        let mut active_switches = Vec::with_capacity(k);
        let mut complete = true;

        for (s_idx, &(col, trig)) in group.literals.iter().enumerate() {
            if clock.is_frame_expired() {
                return false;
            }
            if !ws.is_binary(col) {
                if group.sense == super::GroupSense::ExactlyOne {
                    match ws.fixed_value(col) {
                        Some(v) if v == trig => {
                            if budget == 0 {
                                if group.source == Some(target_row) {
                                    return true;
                                }
                                complete = false;
                                break;
                            }
                            budget -= 1;
                        }
                        Some(v) if v == 1 - trig => {}
                        _ => {
                            complete = false;
                        }
                    }
                }
                continue;
            }
            let off_val = 1 - trig;
            let off_res = sp.probe_branch(ws, implications, col, off_val, None, clock);
            let on_res = sp.probe_branch(ws, implications, col, trig, None, clock);
            match (off_res, on_res) {
                (disjunctive::BranchOutcome::Interrupted, _)
                | (_, disjunctive::BranchOutcome::Interrupted) => return false,
                (
                    disjunctive::BranchOutcome::Infeasible { .. },
                    disjunctive::BranchOutcome::Infeasible { .. },
                ) => {
                    if group.source == Some(target_row) {
                        return true;
                    }
                    complete = false;
                    break;
                }
                (
                    disjunctive::BranchOutcome::Infeasible { .. },
                    disjunctive::BranchOutcome::Feasible { .. },
                ) => {
                    if budget == 0 {
                        if group.source == Some(target_row) {
                            return true;
                        }
                        complete = false;
                        break;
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

        if complete
            && group.sense == super::GroupSense::ExactlyOne
            && budget == 1
            && active_switches.is_empty()
            && group.source == Some(target_row)
        {
            return true;
        }
        if !complete
            || budget == 0
            || active_switches.len() <= budget
            || budget != budget_k as usize
        {
            continue;
        }
        let candidate_rows =
            margins_cached::collect_candidate_rows(ws, &active_switches, &off_maps, &on_maps);
        let switch_table = margins::CoverSwitchTable {
            budget_k: budget,
            active_switches: &active_switches,
            off_maps: &off_maps,
            on_maps: &on_maps,
            cover_source: group.source,
        };
        for r_idx in candidate_rows {
            if clock.is_frame_expired() {
                return false;
            }
            let Some(row) = ws.form.rows.get(r_idx) else {
                continue;
            };
            if !row.live || row.orig_id.or(group.source) != Some(target_row) {
                continue;
            }
            if let Some(lo_target) = row.lower
                && margins::compute_cover_margins(
                    ws,
                    row,
                    &switch_table,
                    None,
                    margins::SideGoal::AtLeast(lo_target),
                )
                .is_some_and(|s| {
                    margins::is_violated(s.overall_reachable, margins::SideGoal::AtLeast(lo_target))
                })
            {
                return true;
            }
            if let Some(hi_target) = row.upper
                && margins::compute_cover_margins(
                    ws,
                    row,
                    &switch_table,
                    None,
                    margins::SideGoal::AtMost(hi_target),
                )
                .is_some_and(|s| {
                    margins::is_violated(s.overall_reachable, margins::SideGoal::AtMost(hi_target))
                })
            {
                return true;
            }
        }
    }

    false
}
