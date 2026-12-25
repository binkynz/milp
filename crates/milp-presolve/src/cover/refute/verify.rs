//! Independent verification of disjunctive cardinality-covering contradiction witnesses.

use milp_core::{clock, problem};
use milp_model::kernel;

use super::super as cover;
use super::probe;
use crate::working;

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

/// Independently re-verifies a [`crate::record::Contradiction::DisjunctiveCover`] witness
/// against the live working state and implication table.
pub(super) fn verify_disjunctive_cover(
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
                && cover::math::Span::over(&rw.terms, &ws.cols.boxes, &ws.cols.opens)
                    .is_some_and(|sp| sp.is_infeasible(rw.lower, rw.upper))
        })
    {
        return true;
    }

    let groups = cover::extract::extract_covering_groups(ws, clock);
    if groups.is_empty() {
        return false;
    }
    let mut sp = cover::prober::SwitchProber::new(ws);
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
        if group.sense == cover::GroupSense::ExactlyOne {
            sp.begin_group(&group.literals);
        }
        let mut off_maps: Vec<cover::SortedBounds> = vec![Vec::new(); k];
        let mut on_maps: Vec<cover::SortedBounds> = vec![Vec::new(); k];
        let mut active_switches = Vec::with_capacity(k);
        let mut complete = true;

        for (s_idx, &(col, trig)) in group.literals.iter().enumerate() {
            if clock.is_frame_expired() {
                return false;
            }
            let target = probe::SwitchProbeTarget {
                col,
                trig,
                sense: group.sense,
                track_non_group: false,
            };
            let (outcome, _) =
                probe::probe_switch_entry(ws, implications, &mut sp, target, None, clock);
            match outcome {
                probe::SwitchOutcome::Interrupted => return false,
                probe::SwitchOutcome::Skip => {}
                probe::SwitchOutcome::Incomplete => {
                    complete = false;
                }
                probe::SwitchOutcome::NonBinaryActive { .. }
                | probe::SwitchOutcome::OffInfeasible { .. } => {
                    if budget == 0 {
                        if group.source == Some(target_row) {
                            return true;
                        }
                        complete = false;
                        break;
                    }
                    budget -= 1;
                }
                probe::SwitchOutcome::BothInfeasible { .. } => {
                    if group.source == Some(target_row) {
                        return true;
                    }
                    complete = false;
                    break;
                }
                probe::SwitchOutcome::OnInfeasible { .. } => {}
                probe::SwitchOutcome::BothFeasible {
                    map_off, map_on, ..
                } => {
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
            && group.sense == cover::GroupSense::ExactlyOne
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
        let candidate_rows = cover::margins_cached::collect_candidate_rows(
            ws,
            &active_switches,
            &off_maps,
            &on_maps,
        );
        let switch_table = cover::margins::CoverSwitchTable {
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
                && cover::margins::compute_cover_margins(
                    ws,
                    row,
                    &switch_table,
                    None,
                    cover::margins::SideGoal::AtLeast(lo_target),
                )
                .is_some_and(|s| {
                    cover::margins::is_violated(
                        s.overall_reachable,
                        cover::margins::SideGoal::AtLeast(lo_target),
                    )
                })
            {
                return true;
            }
            if let Some(hi_target) = row.upper
                && cover::margins::compute_cover_margins(
                    ws,
                    row,
                    &switch_table,
                    None,
                    cover::margins::SideGoal::AtMost(hi_target),
                )
                .is_some_and(|s| {
                    cover::margins::is_violated(
                        s.overall_reachable,
                        cover::margins::SideGoal::AtMost(hi_target),
                    )
                })
            {
                return true;
            }
        }
    }

    false
}
