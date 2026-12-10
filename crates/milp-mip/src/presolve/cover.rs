//! Generalized `O(k log k)` conditional cardinality covering refutation.
//!
//! Evaluates switch budgets `sum_{s in S} y_s <= K` (`K >= 1`) derived from both
//! native cardinality constraints (`AtMost`, `Equal`) and unit binary linear rows,
//! propagating each branch with [`disjunctive::SparseBranchEngine`] and checking exact
//! `i128` top-`K` activity margins across arbitrary linear row lengths.
//!
//! # References
//!
//! - M. W. P. Savelsbergh (1994). Preprocessing and probing techniques for mixed integer
//!   programming problems. ORSA Journal on Computing 6(4):445-454.
//! - Tobias Achterberg, Robert E. Bixby, Zonghao Gu, Edward Rothberg, and Dieter
//!   Weninger (2020). Presolve reductions in mixed integer programming. INFORMS
//!   Journal on Computing 32(2):473-506.

use std::collections::BTreeMap;

use milp_core::{clock, problem};

use super::{disjunctive, record, working};
use crate::kernel;

/// Cardinality covering group `sum_{i=0..k} literal_i <= budget_k` (`budget_k >= 1`).
#[derive(Clone, Debug)]
pub struct CoveringGroup {
    /// Pairs `(col_slot, trigger_value)` where `y_i = 1` iff `x[col] == trigger_value`.
    pub literals: Vec<(u32, i64)>,
    /// Maximum number of active switches allowed simultaneously (`K >= 1`).
    pub budget_k: u32,
    /// Optional witness constraint id.
    pub source: Option<problem::constraint::Id>,
}

/// Collects all cardinality switch budgets `sum_{i} y_i <= K` (`K >= 1`) from BOTH
/// native cardinalities (`AtMost`, `Equal`) and normalized linear binary rows.
#[must_use]
pub fn extract_covering_groups(ws: &working::Working) -> Vec<CoveringGroup> {
    let mut groups = Vec::new();

    for card in &ws.cardinalities {
        if !card.live || card.rhs == 0 || card.columns.len() < 2 {
            continue;
        }
        if !matches!(
            card.sense,
            problem::constraint::CardinalitySense::AtMost
                | problem::constraint::CardinalitySense::Equal
        ) {
            continue;
        }
        let literals: Vec<(u32, i64)> = card
            .columns
            .iter()
            .filter(|&&s| ws.is_binary(s))
            .map(|&s| (s, 1_i64))
            .collect();
        if literals.len() >= 2 && literals.len() > card.rhs as usize {
            groups.push(CoveringGroup {
                literals,
                budget_k: card.rhs,
                source: card.orig_id,
            });
        }
    }

    for row in &ws.rows {
        if !row.live || row.terms.len() < 2 || row.shadow_of_indicator.is_some() {
            continue;
        }
        if !row
            .terms
            .iter()
            .all(|&(s, a)| ws.is_binary(s) && a.unsigned_abs() == 1)
        {
            continue;
        }
        let Some(u) = row.upper else {
            continue;
        };
        let neg_count =
            i128::try_from(row.terms.iter().filter(|&&(_, a)| a < 0).count()).unwrap_or(i128::MAX);
        let Some(rhs_i128) = u.checked_add(neg_count) else {
            continue;
        };
        let Ok(budget_k) = u32::try_from(rhs_i128) else {
            continue;
        };
        if budget_k == 0 || row.terms.len() <= budget_k as usize {
            continue;
        }
        let literals: Vec<(u32, i64)> = row
            .terms
            .iter()
            .map(|&(s, a)| (s, if a > 0 { 1 } else { 0 }))
            .collect();
        groups.push(CoveringGroup {
            literals,
            budget_k,
            source: row.orig_id,
        });
    }

    groups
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
pub fn run_cardinality_covering_refutations(
    ws: &mut working::Working,
    engine: &mut disjunctive::SparseBranchEngine,
    implications: &kernel::structure::ImplicationTable,
    groups: &[CoveringGroup],
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<bool, record::Contradiction> {
    let mut progress = false;

    for group in groups {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            return Ok(progress);
        }
        let k = group.literals.len();
        let budget = group.budget_k as usize;
        if k < 2 || budget == 0 || budget >= k {
            continue;
        }

        // Probe inactive (`1 - trigger_val`) and active (`trigger_val`) branches for all switches.
        let mut off_maps: Vec<BTreeMap<u32, (i64, i64)>> = vec![BTreeMap::new(); k];
        let mut on_maps: Vec<BTreeMap<u32, (i64, i64)>> = vec![BTreeMap::new(); k];
        let mut active_switches = Vec::with_capacity(k);

        for (s_idx, &(col, trig)) in group.literals.iter().enumerate() {
            if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
                return Ok(progress);
            }
            if !ws.is_binary(col) {
                continue;
            }
            let off_val = 1 - trig;
            let off_res = engine.probe_branch(ws, implications, col, off_val, cancel, clock);
            let on_res = engine.probe_branch(ws, implications, col, trig, cancel, clock);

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
                    disjunctive::BranchOutcome::Feasible { .. },
                ) => {
                    match ws.fix_column(col, trig, record::Fixing::Probed, witness) {
                        working::BoundUpdate::Infeasible => {
                            return Err(ws.contradiction.clone().unwrap_or(
                                record::Contradiction::Column {
                                    column: problem::column::Id::new(col),
                                    row: witness,
                                },
                            ));
                        }
                        working::BoundUpdate::Updated => {
                            ws.counts.probing_fixings = ws.counts.probing_fixings.saturating_add(1);
                            progress = true;
                            engine.refresh_base(ws, clock);
                        }
                        working::BoundUpdate::Unchanged => {}
                    }
                    continue;
                }
                (
                    disjunctive::BranchOutcome::Feasible { .. },
                    disjunctive::BranchOutcome::Infeasible { witness },
                ) => {
                    match ws.fix_column(col, off_val, record::Fixing::Probed, witness) {
                        working::BoundUpdate::Infeasible => {
                            return Err(ws.contradiction.clone().unwrap_or(
                                record::Contradiction::Column {
                                    column: problem::column::Id::new(col),
                                    row: witness,
                                },
                            ));
                        }
                        working::BoundUpdate::Updated => {
                            ws.counts.probing_fixings = ws.counts.probing_fixings.saturating_add(1);
                            progress = true;
                            engine.refresh_base(ws, clock);
                        }
                        working::BoundUpdate::Unchanged => {}
                    }
                    continue;
                }
                (
                    disjunctive::BranchOutcome::Feasible { changes: c_off },
                    disjunctive::BranchOutcome::Feasible { changes: c_on },
                ) => {
                    let mut map_off = BTreeMap::new();
                    for ch in c_off {
                        map_off.insert(ch.col, (ch.lower, ch.upper));
                    }
                    let mut map_on = BTreeMap::new();
                    for ch in c_on {
                        map_on.insert(ch.col, (ch.lower, ch.upper));
                    }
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

        if active_switches.len() <= budget {
            continue;
        }

        // Collect all candidate linear rows touching ANY column affected by these switches.
        let mut candidate_rows = Vec::new();
        for &(s_idx, _, _) in &active_switches {
            if let Some(off_m) = off_maps.get(s_idx) {
                for &col in off_m.keys() {
                    if let Some(r_inc) = ws.row_inc.get(col as usize) {
                        candidate_rows.extend_from_slice(r_inc);
                    }
                }
            }
            if let Some(on_m) = on_maps.get(s_idx) {
                for &col in on_m.keys() {
                    if let Some(r_inc) = ws.row_inc.get(col as usize) {
                        candidate_rows.extend_from_slice(r_inc);
                    }
                }
            }
        }
        candidate_rows.sort_unstable();
        candidate_rows.dedup();

        let switch_table = CoverSwitchTable {
            budget_k: budget,
            active_switches: &active_switches,
            off_maps: &off_maps,
            on_maps: &on_maps,
            cover_source: group.source,
        };
        // Evaluate every candidate linear row in exact `i128` `O(k log k)` (zero row-length cutoff!).
        for r_idx in candidate_rows {
            if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
                return Ok(progress);
            }
            let Some(row) = ws.rows.get(r_idx).cloned() else {
                continue;
            };
            if !row.live {
                continue;
            }
            clock.record(
                clock::CounterFamily::Propagation,
                u64::try_from(row.terms.len().saturating_add(active_switches.len()))
                    .unwrap_or(u64::MAX),
            );

            // Check `lower` side (`a^T x >= L` via maximizing contributions) and `upper` side (`<= U`).
            if let Some(lo_target) = row.lower {
                progress |=
                    evaluate_cover_side(ws, &row, &switch_table, SideGoal::AtLeast(lo_target))?;
            }
            if let Some(hi_target) = row.upper {
                progress |=
                    evaluate_cover_side(ws, &row, &switch_table, SideGoal::AtMost(hi_target))?;
            }
        }

        if progress {
            engine.refresh_base(ws, clock);
        }
    }

    Ok(progress)
}

#[derive(Clone, Copy)]
enum SideGoal {
    AtLeast(i128),
    AtMost(i128),
}

struct CoverSwitchTable<'a> {
    budget_k: usize,
    active_switches: &'a [(usize, u32, i64)],
    off_maps: &'a [BTreeMap<u32, (i64, i64)>],
    on_maps: &'a [BTreeMap<u32, (i64, i64)>],
    cover_source: Option<problem::constraint::Id>,
}

fn evaluate_cover_side(
    ws: &mut working::Working,
    row: &working::WorkingRow,
    table: &CoverSwitchTable<'_>,
    goal: SideGoal,
) -> Result<bool, record::Contradiction> {
    let budget_k = table.budget_k;
    let active_switches = table.active_switches;
    let off_maps = table.off_maps;
    let on_maps = table.on_maps;
    let cover_source = table.cover_source;
    let m = active_switches.len();
    let mut base_bound = 0_i128;
    let mut open_terms = 0_usize;
    let mut switch_deltas = vec![0_i128; m];

    for &(col, a) in &row.terms {
        if a == 0 {
            continue;
        }
        let idx = col as usize;
        let (Some(&b), Some(&o)) = (ws.boxes.get(idx), ws.opens.get(idx)) else {
            continue;
        };
        let is_open_side = match (goal, a > 0) {
            (SideGoal::AtLeast(_), true) | (SideGoal::AtMost(_), false) => o.upper_open,
            (SideGoal::AtLeast(_), false) | (SideGoal::AtMost(_), true) => o.lower_open,
        };
        let global_extreme = if is_open_side {
            open_terms = open_terms.saturating_add(1);
            continue;
        } else {
            term_bound(a, (b.lower(), b.upper()), goal)
        };

        // Check how each active switch's `y_s == 0` (off) and `y_s == 1` (on) bounds column `col`:
        let mut tight_off_list: Vec<(usize, i128, i128)> = Vec::new();
        for (pos, &(s_idx, _, _)) in active_switches.iter().enumerate() {
            let off_b = off_maps
                .get(s_idx)
                .and_then(|mp| mp.get(&col))
                .copied()
                .unwrap_or((b.lower(), b.upper()));
            let on_b = on_maps
                .get(s_idx)
                .and_then(|mp| mp.get(&col))
                .copied()
                .unwrap_or((b.lower(), b.upper()));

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
            // `tight_off_list` MUST be `0`. Sorting weakest-to-strongest, the `(len - K)`-th
            // tightest (equivalently `(K + 1)`-th loosest) inactive bound holds unconditionally!
            let mut offs: Vec<i128> = tight_off_list.iter().map(|&(_, off_v, _)| off_v).collect();
            match goal {
                SideGoal::AtLeast(_) => offs.sort_unstable_by(|x, y| y.cmp(x)),
                SideGoal::AtMost(_) => offs.sort_unstable(),
            }
            let kth_safe = offs.get(budget_k).copied().unwrap_or(global_extreme);
            base_bound = base_bound.saturating_add(kth_safe);
        } else {
            base_bound = base_bound.saturating_add(global_extreme);
        }
    }

    if open_terms > 0 {
        return Ok(false);
    }

    // Sort `(delta_s, pos)` descending in `O(m log m)` (`m = |S|`).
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
    if is_violated(overall_reachable, goal) {
        let c = record::Contradiction::DisjunctiveCover {
            row: row
                .orig_id
                .or(cover_source)
                .unwrap_or_else(|| problem::constraint::Id::new(0)),
            budget_k: u32::try_from(budget_k).unwrap_or(u32::MAX),
            reachable_bound: overall_reachable,
        };
        ws.record_contradiction(c.clone());
        return Err(c);
    }

    let mut progress = false;
    let mut rank_of_pos = vec![0_usize; m];
    for (rk, &(_, pos)) in ranked.iter().enumerate() {
        if let Some(slot) = rank_of_pos.get_mut(pos) {
            *slot = rk;
        }
    }

    // Check individual switch forcing (`y_t = 1` or `y_t = 0`) from sorted top-K margins!
    for (pos, &(_, col, trig)) in active_switches.iter().enumerate() {
        let my_delta = switch_deltas.get(pos).copied().unwrap_or(0).max(0);
        let my_rank = rank_of_pos.get(pos).copied().unwrap_or(usize::MAX);

        // If `y_t = 0` is forced, max remaining gain among `S \ {t}`:
        let max_without_t = if my_rank < budget_k {
            top_k_sum
                .saturating_sub(my_delta)
                .saturating_add(k1th_delta)
        } else {
            top_k_sum
        };
        let reach_off = match goal {
            SideGoal::AtLeast(_) => base_bound.saturating_add(max_without_t),
            SideGoal::AtMost(_) => base_bound.saturating_sub(max_without_t),
        };
        if is_violated(reach_off, goal) {
            match ws.fix_column(
                col,
                trig,
                record::Fixing::Probed,
                row.orig_id.or(cover_source),
            ) {
                working::BoundUpdate::Infeasible => {
                    return Err(ws.contradiction.clone().unwrap_or(
                        record::Contradiction::Column {
                            column: problem::column::Id::new(col),
                            row: row.orig_id.or(cover_source),
                        },
                    ));
                }
                working::BoundUpdate::Updated => {
                    ws.counts.probing_fixings = ws.counts.probing_fixings.saturating_add(1);
                    progress = true;
                }
                working::BoundUpdate::Unchanged => {}
            }
            continue;
        }

        // If `y_t = 1` is forced, budget remaining for all other `S \ {t}` drops to `budget_k - 1`:
        let max_with_t = if my_rank < budget_k.saturating_sub(1) {
            top_k_sum
        } else {
            top_k_minus_1.saturating_add(my_delta)
        };
        let reach_on = match goal {
            SideGoal::AtLeast(_) => base_bound.saturating_add(max_with_t),
            SideGoal::AtMost(_) => base_bound.saturating_sub(max_with_t),
        };
        if is_violated(reach_on, goal) {
            let off_val = 1 - trig;
            match ws.fix_column(
                col,
                off_val,
                record::Fixing::Probed,
                row.orig_id.or(cover_source),
            ) {
                working::BoundUpdate::Infeasible => {
                    return Err(ws.contradiction.clone().unwrap_or(
                        record::Contradiction::Column {
                            column: problem::column::Id::new(col),
                            row: row.orig_id.or(cover_source),
                        },
                    ));
                }
                working::BoundUpdate::Updated => {
                    ws.counts.probing_fixings = ws.counts.probing_fixings.saturating_add(1);
                    progress = true;
                }
                working::BoundUpdate::Unchanged => {}
            }
        }
    }

    Ok(progress)
}

fn term_bound(a: i64, bounds: (i64, i64), goal: SideGoal) -> i128 {
    let pick_upper = match (goal, a > 0) {
        (SideGoal::AtLeast(_), true) | (SideGoal::AtMost(_), false) => true,
        (SideGoal::AtLeast(_), false) | (SideGoal::AtMost(_), true) => false,
    };
    let val = if pick_upper { bounds.1 } else { bounds.0 };

    i128::from(a).saturating_mul(i128::from(val))
}

const fn strictly_tighter(cand: i128, base: i128, goal: SideGoal) -> bool {
    match goal {
        SideGoal::AtLeast(_) => cand < base,
        SideGoal::AtMost(_) => cand > base,
    }
}

const fn beneficial_delta(off_v: i128, on_v: i128, goal: SideGoal) -> i128 {
    let d = match goal {
        SideGoal::AtLeast(_) => on_v.saturating_sub(off_v),
        SideGoal::AtMost(_) => off_v.saturating_sub(on_v),
    };
    if d > 0 { d } else { 0 }
}

const fn is_violated(bound: i128, goal: SideGoal) -> bool {
    match goal {
        SideGoal::AtLeast(lo) => bound < lo,
        SideGoal::AtMost(hi) => bound > hi,
    }
}
