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
        if literals.len() >= 3 && literals.len() > card.rhs as usize {
            groups.push(CoveringGroup {
                literals,
                budget_k: card.rhs,
                source: card.orig_id,
            });
        }
    }

    for row in &ws.rows {
        if let Some(group) = extract_linear_covering_group(ws, row, None)
            && group.literals.len() >= 3
        {
            groups.push(group);
        }
    }

    groups
}

/// Probe branch state inspected against conditional cardinality covering groups.
#[derive(Clone, Copy, Debug)]
pub struct ProbeRefutationContext<'a> {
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
pub fn check_conditional_covering_refutation(
    ws: &working::Working,
    engine: &mut disjunctive::SparseBranchEngine,
    implications: &kernel::structure::ImplicationTable,
    probe_ctx: ProbeRefutationContext<'_>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<Option<Option<problem::constraint::Id>>, record::Contradiction> {
    let probe_col = probe_ctx.probe_col;
    let probe_val = probe_ctx.probe_val;
    let changes = probe_ctx.changes;
    let mut overrides: BTreeMap<u32, (i64, i64)> = BTreeMap::new();
    overrides.insert(probe_col, (probe_val, probe_val));
    let mut candidate_rows = Vec::new();

    for ch in changes {
        overrides.insert(ch.col, (ch.lower, ch.upper));
        if ch.col == probe_col {
            continue;
        }
        let col_idx = ch.col as usize;
        let already_fixed = ws
            .boxes
            .get(col_idx)
            .zip(ws.opens.get(col_idx))
            .is_some_and(|(b, o)| o.both_bounded() && b.is_fixed());
        if !already_fixed
            && ch.lower == ch.upper
            && let Some(r_inc) = ws.row_inc.get(col_idx)
        {
            candidate_rows.extend_from_slice(r_inc);
        }
    }
    if candidate_rows.is_empty() {
        return Ok(None);
    }
    candidate_rows.sort_unstable();
    candidate_rows.dedup();

    for r_idx in candidate_rows {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            return Ok(None);
        }
        let Some(row) = ws.rows.get(r_idx) else {
            continue;
        };
        if extract_linear_covering_group(ws, row, None).is_some() {
            continue;
        }
        let Some(group) = extract_linear_covering_group(ws, row, Some(&overrides)) else {
            continue;
        };
        match evaluate_covering_group_conditional(
            ws,
            engine,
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

fn extract_linear_covering_group(
    ws: &working::Working,
    row: &working::WorkingRow,
    overrides: Option<&BTreeMap<u32, (i64, i64)>>,
) -> Option<CoveringGroup> {
    if !row.live || row.terms.len() < 2 || row.shadow_of_indicator.is_some() {
        return None;
    }
    let u = row.upper?;
    let mut rhs_adj = u;
    let mut neg_count = 0_i128;
    let mut literals = Vec::new();
    let mut has_new_fixing = overrides.is_none();

    for &(s, a) in &row.terms {
        if a == 0 {
            continue;
        }
        let idx = s as usize;
        let b = ws.boxes.get(idx)?;
        let o = ws.opens.get(idx)?;
        let ov_b = overrides.and_then(|mp| mp.get(&s)).copied();
        let (eff_lo, eff_hi, closed) = match ov_b {
            Some((ol, oh)) => {
                let lo = if o.lower_open { ol } else { b.lower().max(ol) };
                let hi = if o.upper_open { oh } else { b.upper().min(oh) };
                (lo, hi, true)
            }
            None => (b.lower(), b.upper(), o.both_bounded()),
        };
        if closed && eff_lo == eff_hi && overrides.is_some() {
            if !(o.both_bounded() && b.is_fixed()) {
                has_new_fixing = true;
            }
            rhs_adj = rhs_adj.checked_sub(i128::from(a).checked_mul(i128::from(eff_lo))?)?;
            continue;
        }
        if !ws.is_binary(s) || a.unsigned_abs() != 1 {
            return None;
        }
        if a < 0 {
            neg_count = neg_count.checked_add(1)?;
        }
        literals.push((s, if a > 0 { 1 } else { 0 }));
    }
    if !has_new_fixing {
        return None;
    }

    let rhs_i128 = rhs_adj.checked_add(neg_count)?;
    let budget_k = u32::try_from(rhs_i128).ok()?;
    if budget_k == 0 || literals.len() <= budget_k as usize {
        return None;
    }

    Some(CoveringGroup {
        literals,
        budget_k,
        source: row.orig_id,
    })
}

enum GroupEvalOutcome {
    Refuted(Option<problem::constraint::Id>),
    NoRefutation,
}

fn evaluate_covering_group_conditional(
    ws: &working::Working,
    engine: &mut disjunctive::SparseBranchEngine,
    implications: &kernel::structure::ImplicationTable,
    group: &CoveringGroup,
    overrides: &BTreeMap<u32, (i64, i64)>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> GroupEvalOutcome {
    let k = group.literals.len();
    let mut budget = group.budget_k as usize;
    if k < 2 || budget == 0 || budget >= k {
        return GroupEvalOutcome::NoRefutation;
    }

    let mut off_maps: Vec<BTreeMap<u32, (i64, i64)>> = vec![BTreeMap::new(); k];
    let mut on_maps: Vec<BTreeMap<u32, (i64, i64)>> = vec![BTreeMap::new(); k];
    let mut active_switches = Vec::with_capacity(k);

    for (s_idx, &(col, trig)) in group.literals.iter().enumerate() {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            return GroupEvalOutcome::NoRefutation;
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

    if active_switches.is_empty() || active_switches.len() <= budget {
        return GroupEvalOutcome::NoRefutation;
    }

    let mut local_overrides = overrides.clone();
    let mut surviving = active_switches;
    let mut budget_rem = budget;
    let mut candidate_rows = collect_candidate_rows(ws, &surviving, &off_maps, &on_maps);

    loop {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            return GroupEvalOutcome::NoRefutation;
        }
        let switch_table = CoverSwitchTable {
            budget_k: budget_rem,
            active_switches: &surviving,
            off_maps: &off_maps,
            on_maps: &on_maps,
            cover_source: group.source,
        };
        let mut force_on = vec![false; surviving.len()];
        let mut force_off = vec![false; surviving.len()];

        for &r_idx in &candidate_rows {
            if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
                return GroupEvalOutcome::NoRefutation;
            }
            let Some(row) = ws.rows.get(r_idx) else {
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
                        .saturating_add(surviving.len())
                        .div_ceil(8)
                        .max(1),
                )
                .unwrap_or(1),
            );
            for goal_opt in [
                row.lower.map(SideGoal::AtLeast),
                row.upper.map(SideGoal::AtMost),
            ] {
                let Some(goal) = goal_opt else {
                    continue;
                };
                let Some(summary) =
                    compute_cover_margins(ws, row, &switch_table, Some(&local_overrides), goal)
                else {
                    continue;
                };
                if is_violated(summary.overall_reachable, goal) {
                    return GroupEvalOutcome::Refuted(row.orig_id.or(group.source));
                }
                let rank_of_pos = build_rank_of_pos(&summary.ranked, surviving.len());
                for pos in 0..surviving.len() {
                    let (need_on, need_off) =
                        check_switch_forcing_bounds(&summary, pos, &rank_of_pos, budget_rem, goal);
                    if need_on && let Some(slot) = force_on.get_mut(pos) {
                        *slot = true;
                    }
                    if need_off && let Some(slot) = force_off.get_mut(pos) {
                        *slot = true;
                    }
                }
            }
        }

        let any_forced = force_on.iter().any(|&b| b) || force_off.iter().any(|&b| b);
        if !any_forced {
            return GroupEvalOutcome::NoRefutation;
        }

        let mut next_surviving = Vec::with_capacity(surviving.len());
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
                if !merge_override(&mut local_overrides, col, trig, trig) {
                    return GroupEvalOutcome::Refuted(group.source);
                }
                if let Some(mp) = on_maps.get(s_idx) {
                    for (&m_col, &(m_lo, m_hi)) in mp {
                        if !merge_override(&mut local_overrides, m_col, m_lo, m_hi) {
                            return GroupEvalOutcome::Refuted(group.source);
                        }
                        if let Some(r_inc) = ws.row_inc.get(m_col as usize) {
                            candidate_rows.extend_from_slice(r_inc);
                        }
                    }
                }
            } else if f_off {
                let off_val = 1 - trig;
                if !merge_override(&mut local_overrides, col, off_val, off_val) {
                    return GroupEvalOutcome::Refuted(group.source);
                }
                if let Some(mp) = off_maps.get(s_idx) {
                    for (&m_col, &(m_lo, m_hi)) in mp {
                        if !merge_override(&mut local_overrides, m_col, m_lo, m_hi) {
                            return GroupEvalOutcome::Refuted(group.source);
                        }
                        if let Some(r_inc) = ws.row_inc.get(m_col as usize) {
                            candidate_rows.extend_from_slice(r_inc);
                        }
                    }
                }
            } else {
                next_surviving.push((s_idx, col, trig));
            }
        }
        candidate_rows.sort_unstable();
        candidate_rows.dedup();
        surviving = next_surviving;
    }
}

fn collect_candidate_rows(
    ws: &working::Working,
    active_switches: &[(usize, u32, i64)],
    off_maps: &[BTreeMap<u32, (i64, i64)>],
    on_maps: &[BTreeMap<u32, (i64, i64)>],
) -> Vec<usize> {
    let mut candidate_rows = Vec::new();
    for &(s_idx, _, _) in active_switches {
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
    candidate_rows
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
        let mut budget = group.budget_k as usize;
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

        if budget == 0 || active_switches.len() <= budget {
            continue;
        }

        // Collect all candidate linear rows touching ANY column affected by these switches.
        let candidate_rows = collect_candidate_rows(ws, &active_switches, &off_maps, &on_maps);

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

struct CoverMarginSummary {
    base_bound: i128,
    switch_deltas: Vec<i128>,
    ranked: Vec<(i128, usize)>,
    top_k_sum: i128,
    top_k_minus_1: i128,
    k1th_delta: i128,
    overall_reachable: i128,
}

fn compute_cover_margins(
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
        let (Some(&b), Some(&o)) = (ws.boxes.get(idx), ws.opens.get(idx)) else {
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

    Some(CoverMarginSummary {
        base_bound,
        switch_deltas,
        ranked,
        top_k_sum,
        top_k_minus_1,
        k1th_delta,
        overall_reachable,
    })
}

fn build_rank_of_pos(ranked: &[(i128, usize)], m: usize) -> Vec<usize> {
    let mut rank_of_pos = vec![0_usize; m];
    for (rk, &(_, pos)) in ranked.iter().enumerate() {
        if let Some(slot) = rank_of_pos.get_mut(pos) {
            *slot = rk;
        }
    }

    rank_of_pos
}

fn check_switch_forcing_bounds(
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

fn evaluate_cover_side(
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

        if force_off {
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

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use milp_core::problem::{builder, constraint, objective};
    use milp_core::{clock, domain};

    use crate::presolve::{cover, working};

    #[test]
    fn compute_cover_margins_uses_weakest_len_minus_k_bound_not_kth() {
        // Reproduce the 4-switch K=3 case for `x_95 - x_43 <= -1` (SideGoal::AtMost(-1)):
        // When `y_s == 0`, switches 0..2 enforce (x_43 <= 17, x_95 >= 5) and switches 2..4 enforce
        // (x_43 <= 6, x_95 >= 10). Since at most K=3 switches equal 1, at least 1 switch MUST
        // equal 0; the adversary sets switches 1,2,3 to 1 and only switch 0 to 0, giving
        // min(x_95) = 5 and max(x_43) = 17 -> reachable min(x_95 - x_43) = -12 <= -1 (FEASIBLE).
        let mut mb = builder::Builder::new();
        let x43 = mb.add_integer(0, 17).unwrap();
        let x95 = mb.add_integer(0, 20).unwrap();
        let tag = constraint::Tag::new(0);
        mb.add_linear_domain(
            vec![(x43, -1), (x95, 1)],
            domain::Range::AtMost(-1),
            constraint::Origin::Model(tag),
        )
        .unwrap();
        mb.add_linear_domain(
            vec![(x43, 1), (x95, -1)],
            domain::Range::AtLeast(1),
            constraint::Origin::Model(tag),
        )
        .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x43, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let ws = working::Working::from_problem(&prob, None, &mut clk).unwrap();

        let active_switches = vec![(0, 10, 0), (1, 11, 0), (2, 12, 0), (3, 13, 0)];
        let make_map = |x43_hi: i64, x95_lo: i64| -> BTreeMap<u32, (i64, i64)> {
            let mut mp = BTreeMap::new();
            mp.insert(0, (0, x43_hi));
            mp.insert(1, (x95_lo, 20));
            mp
        };
        let off_maps = vec![
            make_map(17, 5),
            make_map(17, 5),
            make_map(6, 10),
            make_map(6, 10),
        ];
        let on_maps = vec![BTreeMap::new(); 4];
        let table = cover::CoverSwitchTable {
            budget_k: 3,
            active_switches: &active_switches,
            off_maps: &off_maps,
            on_maps: &on_maps,
            cover_source: None,
        };

        let at_most = cover::compute_cover_margins(
            &ws,
            ws.rows.first().unwrap(),
            &table,
            None,
            cover::SideGoal::AtMost(-1),
        )
        .expect("summary");
        assert_eq!(at_most.overall_reachable, -12);
        assert!(at_most.overall_reachable <= -1);

        // Symmetric AtLeast case: `-x_95 + x_43 >= 1`: adversary makes x_95 - x_43 >= -12 <=>
        // -x_95 + x_43 <= 12 >= 1 (also FEASIBLE, NOT refuted!).
        let at_least = cover::compute_cover_margins(
            &ws,
            ws.rows.get(1).unwrap(),
            &table,
            None,
            cover::SideGoal::AtLeast(1),
        )
        .expect("rev summary");
        assert_eq!(at_least.overall_reachable, 12);
        assert!(at_least.overall_reachable >= 1);
    }
}
