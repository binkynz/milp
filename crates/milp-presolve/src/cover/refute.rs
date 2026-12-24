//! Generalized conditional cardinality-covering refutation and switch fixing pass.

mod probe;
mod verify;

use milp_core::{clock, domain, problem};
use milp_model::{kernel, policy};

use super::margins;
use super::margins_cached;
use super::prober;
use crate::{record, working};

/// Independently re-verifies a [`record::Contradiction::DisjunctiveCover`] witness
/// against the live working state and implication table.
pub(crate) fn verify_disjunctive_cover(
    ws: &working::Working,
    implications: &kernel::structure::ImplicationTable,
    target_row: problem::constraint::Id,
    budget_k: u32,
    clock: &mut clock::DetClock,
) -> bool {
    verify::verify_disjunctive_cover(ws, implications, target_row, budget_k, clock)
}

fn fix_probed_column(
    ws: &mut working::Working,
    col: u32,
    val: i64,
    witness: Option<problem::constraint::Id>,
) -> Result<bool, record::Contradiction> {
    match ws.fix_column(col, val, record::Fixing::Probed, witness) {
        working::BoundUpdate::Infeasible => {
            Err(ws
                .log
                .contradiction
                .clone()
                .unwrap_or(record::Contradiction::Column {
                    column: problem::column::Id::new(col),
                    row: witness,
                }))
        }
        working::BoundUpdate::Updated => {
            ws.log.counts.probing_fixings = ws.log.counts.probing_fixings.saturating_add(1);
            Ok(true)
        }
        working::BoundUpdate::Unchanged => Ok(false),
    }
}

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
    let mut margin_scratch = margins::MarginScratch::default();
    let start_sub = clock.spent_sub_ticks();
    let fruitless_allowance = super::fruitless_allowance(clock);
    let start_fixings = ws.log.counts.probing_fixings;
    let mut switches_probed = 0_u64;

    for group in groups {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            return Ok(progress);
        }
        let spent_sub = clock.spent_sub_ticks().saturating_sub(start_sub);
        let spent_wu = clock::DetClock::sub_ticks_to_work_units(spent_sub);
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
        let group_cap = if probing_roi.is_on() && reductions == 0 {
            fruitless_allowance.saturating_sub(spent_sub)
        } else {
            u64::MAX
        };
        let mut group_frame = clock.push_frame_sub_ticks(group_cap);
        let clock = group_frame.clock_mut();
        if clock.is_frame_expired() {
            break;
        }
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
            if ws.is_binary(col) {
                // The refutation needs every switch; abandon a group that cannot finish.
                if !cost.fits(k.saturating_sub(s_idx), clock) {
                    complete = false;
                    break;
                }
                switches_probed = switches_probed.saturating_add(1);
            }
            let target = probe::SwitchProbeTarget {
                col,
                trig,
                sense: group.sense,
                track_non_group: true,
            };
            let (outcome, elapsed) =
                probe::probe_switch_entry(ws, implications, &mut prober, target, cancel, clock);
            if let Some(sub_ticks) = elapsed {
                cost.record(sub_ticks);
            }

            match outcome {
                probe::SwitchOutcome::Interrupted => return Ok(progress),
                probe::SwitchOutcome::Skip => continue,
                probe::SwitchOutcome::Incomplete => {
                    complete = false;
                    continue;
                }
                probe::SwitchOutcome::NonBinaryActive { col } => {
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
                probe::SwitchOutcome::BothInfeasible { col, witness } => {
                    let c = record::Contradiction::ProbeBothInfeasible {
                        column: problem::column::Id::new(col),
                        low_witness: witness,
                        high_witness: witness,
                    };
                    ws.record_contradiction(c.clone());
                    return Err(c);
                }
                probe::SwitchOutcome::OffInfeasible {
                    col,
                    trig,
                    witness,
                    on_changes,
                } => {
                    if budget == 0 {
                        let c = record::Contradiction::Column {
                            column: problem::column::Id::new(col),
                            row: witness.or(group.source),
                        };
                        ws.record_contradiction(c.clone());
                        return Err(c);
                    }
                    budget -= 1;
                    if fix_probed_column(ws, col, trig, witness)? {
                        progress = true;
                        prober.invalidate_base_spans(ws);
                    }
                    if group.sense == super::GroupSense::ExactlyOne && !on_changes.is_empty() {
                        clock.record(
                            clock::CounterFamily::Propagation,
                            u64::try_from(on_changes.len().div_ceil(8).max(1)).unwrap_or(1),
                        );
                        let mut applied = false;
                        for ch in on_changes {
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
                }
                probe::SwitchOutcome::OnInfeasible {
                    col,
                    off_val,
                    witness,
                } => {
                    if fix_probed_column(ws, col, off_val, witness)? {
                        progress = true;
                        prober.invalidate_base_spans(ws);
                    }
                }
                probe::SwitchOutcome::BothFeasible {
                    map_off,
                    map_on,
                    non_group_on,
                } => {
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
            if let [(_, sole_col, sole_trig)] = active_switches.as_slice()
                && fix_probed_column(ws, *sole_col, *sole_trig, group.source)?
            {
                progress = true;
                prober.invalidate_base_spans(ws);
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

        // Collect all candidate linear rows and index per-column switch effects once per group.
        let (col_effects, candidate_rows, _) =
            margins_cached::build_col_switch_effects(ws, &active_switches, &off_maps, &on_maps);
        let mut surviving_pos: Vec<Option<usize>> = vec![None; k];
        for (pos, &(s_idx, _, _)) in active_switches.iter().enumerate() {
            if let Some(slot) = surviving_pos.get_mut(s_idx) {
                *slot = Some(pos);
            }
        }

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
                return Ok(progress || group_progress);
            }
            let (row_len, lo_opt, hi_opt) = {
                let Some(row) = ws.form.rows.get(r_idx) else {
                    continue;
                };
                if !row.live {
                    continue;
                }
                (row.terms.len(), row.lower, row.upper)
            };
            clock.record(
                clock::CounterFamily::Propagation,
                u64::try_from(
                    row_len
                        .saturating_add(active_switches.len())
                        .div_ceil(8)
                        .max(1),
                )
                .unwrap_or(1),
            );

            // Check `lower` side (`a^T x >= L` via maximizing contributions) and `upper` side (`<= U`).
            if let Some(lo_target) = lo_opt {
                group_progress |= margins::evaluate_cover_side_indexed(
                    ws,
                    r_idx,
                    &switch_table,
                    margins::IndexedSwitchEffects {
                        col_effects: &col_effects,
                        surviving_pos: &surviving_pos,
                    },
                    margins::SideGoal::AtLeast(lo_target),
                    &mut margin_scratch,
                )?;
            }
            if let Some(hi_target) = hi_opt {
                group_progress |= margins::evaluate_cover_side_indexed(
                    ws,
                    r_idx,
                    &switch_table,
                    margins::IndexedSwitchEffects {
                        col_effects: &col_effects,
                        surviving_pos: &surviving_pos,
                    },
                    margins::SideGoal::AtMost(hi_target),
                    &mut margin_scratch,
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
