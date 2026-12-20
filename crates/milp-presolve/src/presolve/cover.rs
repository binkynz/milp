//! Generalized `O(k log k)` conditional cardinality covering refutation.
//!
//! Evaluates switch budgets `sum_{s in S} y_s <= K` (`K >= 1`) derived from both
//! native cardinality constraints (`AtMost`, `AtLeast`, `Equal`) and unit binary linear rows,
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

use milp_core::{clock, domain, problem};
use milp_model::kernel;
use milp_model::policy;

use super::{disjunctive, disjunctive_eval, math, record, working};

/// Cardinality sense of a [`CoveringGroup`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum GroupSense {
    /// At most `budget_k` switches can be active (`sum y_s <= K`).
    AtMost,
    /// Exactly one switch must be active (`sum y_s == 1`, `budget_k == 1`).
    ExactlyOne,
}

/// Cardinality covering group `sum_{i=0..k} literal_i <= budget_k` (`budget_k >= 1`).
#[derive(Clone, Debug)]
pub struct CoveringGroup {
    /// Pairs `(col_slot, trigger_value)` where `y_i = 1` iff `x[col] == trigger_value`.
    pub literals: Vec<(u32, i64)>,
    /// Maximum number of active switches allowed simultaneously (`K >= 1`).
    pub budget_k: u32,
    /// Cardinality sense (`AtMost` vs `ExactlyOne`).
    pub sense: GroupSense,
    /// Optional witness constraint id.
    pub source: Option<problem::constraint::Id>,
}

/// Measured work of completed two-branch probes within one probing call.
///
/// An interrupted probe or an unfinished covering group yields nothing, so before starting
/// one, its cost is projected from the average measured so far and the unit is declined
/// when that projection exceeds the frame's remaining budget.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ProbeCost {
    spent_sub_ticks: u64,
    probes: u64,
}

impl ProbeCost {
    /// Records one completed two-branch probe that cost `sub_ticks`.
    pub(crate) const fn record(&mut self, sub_ticks: u64) {
        self.spent_sub_ticks = self.spent_sub_ticks.saturating_add(sub_ticks);
        self.probes = self.probes.saturating_add(1);
    }

    /// Returns `true` unless `count` further probes at the measured average cost exceed the
    /// remaining frame budget; with nothing measured yet the unit is always tried.
    #[must_use]
    pub(crate) fn fits(self, count: usize, clock: &clock::DetClock) -> bool {
        let Some(avg) = self.spent_sub_ticks.checked_div(self.probes) else {
            return true;
        };
        let Some(remaining) = clock.frame_budget_remaining_sub_ticks() else {
            return true;
        };
        avg.saturating_mul(u64::try_from(count).unwrap_or(u64::MAX)) <= remaining
    }
}

/// Collects all cardinality switch budgets `sum_{i} y_i <= K` (`K >= 1`) from BOTH
/// native cardinalities (`AtMost`, `AtLeast`, `Equal`) and normalized linear binary rows.
#[must_use]
pub fn extract_covering_groups(ws: &working::Working) -> Vec<CoveringGroup> {
    let mut groups = Vec::new();

    for card in &ws.cardinalities {
        if !card.live || card.rhs == 0 || card.columns.len() < 2 {
            continue;
        }
        match card.sense {
            problem::constraint::CardinalitySense::AtMost
            | problem::constraint::CardinalitySense::Equal => {
                let Ok(rhs_usize) = usize::try_from(card.rhs) else {
                    continue;
                };
                let literals: Vec<(u32, i64)> = card
                    .columns
                    .iter()
                    .filter(|&&s| ws.is_binary(s))
                    .map(|&s| (s, 1_i64))
                    .collect();
                if literals.len() >= 3 && literals.len() > rhs_usize {
                    let sense =
                        if matches!(card.sense, problem::constraint::CardinalitySense::Equal)
                            && card.rhs == 1
                            && card
                                .columns
                                .iter()
                                .all(|&s| ws.is_binary(s) || ws.fixed_value(s) == Some(0))
                        {
                            GroupSense::ExactlyOne
                        } else {
                            GroupSense::AtMost
                        };
                    groups.push(CoveringGroup {
                        literals,
                        budget_k: card.rhs,
                        sense,
                        source: card.orig_id,
                    });
                }
            }
            problem::constraint::CardinalitySense::AtLeast => {
                let mut literals = Vec::new();
                let mut fixed_ones = 0_u32;
                let mut valid = true;
                for &s in &card.columns {
                    if ws.is_binary(s) {
                        literals.push((s, 0_i64));
                    } else if ws.fixed_value(s) == Some(1) {
                        fixed_ones = fixed_ones.saturating_add(1);
                    } else if ws.fixed_value(s) != Some(0) {
                        valid = false;
                        break;
                    }
                }
                let eff_rhs = card.rhs.saturating_sub(fixed_ones);
                if valid
                    && eff_rhs >= 1
                    && let Ok(rhs_usize) = usize::try_from(eff_rhs)
                    && literals.len() >= 3
                    && literals.len() > rhs_usize
                    && let Ok(budget_k) = u32::try_from(literals.len() - rhs_usize)
                {
                    groups.push(CoveringGroup {
                        literals,
                        budget_k,
                        sense: GroupSense::AtMost,
                        source: card.orig_id,
                    });
                }
            }
        }
    }

    for row in &ws.rows {
        if let Some(group) = extract_linear_covering_group(ws, row, None)
            && group.literals.len() >= 3
        {
            groups.push(group);
        }
    }

    groups.sort_by(|a, b| {
        a.budget_k
            .cmp(&b.budget_k)
            .then_with(|| a.literals.len().cmp(&b.literals.len()))
            .then_with(|| a.sense.cmp(&b.sense))
            .then_with(|| a.literals.cmp(&b.literals))
    });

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

    let mut prober: Option<SwitchProber> = None;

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
        let sp = prober.get_or_insert_with(|| SwitchProber::new(ws));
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

fn extract_linear_covering_group(
    ws: &working::Working,
    row: &working::WorkingRow,
    overrides: Option<&BTreeMap<u32, (i64, i64)>>,
) -> Option<CoveringGroup> {
    if !row.live || row.terms.len() < 2 || row.shadow_of_indicator.is_some() {
        return None;
    }

    extract_linear_covering_side(ws, row, overrides, domain::Side::Upper)
        .or_else(|| extract_linear_covering_side(ws, row, overrides, domain::Side::Lower))
}

fn extract_linear_covering_side(
    ws: &working::Working,
    row: &working::WorkingRow,
    overrides: Option<&BTreeMap<u32, (i64, i64)>>,
    side: domain::Side,
) -> Option<CoveringGroup> {
    let (raw_rhs, negate) = match side {
        domain::Side::Upper => (row.upper?, false),
        domain::Side::Lower => (row.lower?, true),
    };
    let mut rhs_adj = if negate {
        raw_rhs.checked_neg()?
    } else {
        raw_rhs
    };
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
        let eff_a = if negate {
            i128::from(a).checked_neg()?
        } else {
            i128::from(a)
        };
        if closed && eff_lo == eff_hi && overrides.is_some() {
            if !(o.both_bounded() && b.is_fixed()) {
                has_new_fixing = true;
            }
            rhs_adj = rhs_adj.checked_sub(eff_a.checked_mul(i128::from(eff_lo))?)?;
            continue;
        }
        if !ws.is_binary(s) || a.unsigned_abs() != 1 {
            return None;
        }
        if eff_a < 0 {
            neg_count = neg_count.checked_add(1)?;
        }
        let trig = if eff_a > 0 { 1 } else { 0 };
        literals.push((s, trig));
    }
    if !has_new_fixing {
        return None;
    }

    let rhs_i128 = rhs_adj.checked_add(neg_count)?;
    let budget_k = u32::try_from(rhs_i128).ok()?;
    let budget_usize = usize::try_from(budget_k).ok()?;
    if budget_k == 0 || literals.len() <= budget_usize {
        return None;
    }

    let sense = match side {
        domain::Side::Upper if budget_k == 1 && row.lower == Some(raw_rhs) => {
            GroupSense::ExactlyOne
        }
        domain::Side::Upper | domain::Side::Lower => GroupSense::AtMost,
    };

    Some(CoveringGroup {
        literals,
        budget_k,
        sense,
        source: row.orig_id,
    })
}

enum GroupEvalOutcome {
    Refuted(Option<problem::constraint::Id>),
    NoRefutation,
}

fn evaluate_covering_group_conditional(
    ws: &working::Working,
    prober: &mut SwitchProber,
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

    let (col_effects, mut eval_rows, setup_ops) =
        build_col_switch_effects(ws, &active_switches, &off_maps, &on_maps);
    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(setup_ops.div_ceil(8).max(1)).unwrap_or(1),
    );

    let mut local_overrides = overrides.clone();
    let mut surviving = active_switches;
    let mut surviving_pos: Vec<Option<usize>> = vec![None; k];
    for (pos, &(s_idx, _, _)) in surviving.iter().enumerate() {
        if let Some(slot) = surviving_pos.get_mut(s_idx) {
            *slot = Some(pos);
        }
    }
    let mut budget_rem = budget;
    let mut row_cache: BTreeMap<usize, CachedCoverRow> = BTreeMap::new();

    loop {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            return GroupEvalOutcome::NoRefutation;
        }
        let mut force_on = vec![false; surviving.len()];
        let mut force_off = vec![false; surviving.len()];
        let switch_table = CoverSwitchTable {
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
            let Some(row) = ws.rows.get(r_idx) else {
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
                if let Some(built) = build_cached_cover_row(ws, row, &col_effects, &local_overrides)
                {
                    entry.insert(built);
                }
            }

            if let Some(cached) = row_cache.get_mut(&r_idx) {
                cached.dirty = false;
            }

            for goal_opt in [
                row.lower.map(SideGoal::AtLeast),
                row.upper.map(SideGoal::AtMost),
            ] {
                let Some(goal) = goal_opt else {
                    continue;
                };
                let summary_opt = if let Some(cached) = row_cache.get(&r_idx) {
                    if span_always_satisfies(cached.span, goal) {
                        continue;
                    }
                    if span_is_violated(cached.span, goal) {
                        return GroupEvalOutcome::Refuted(row.orig_id.or(group.source));
                    }
                    if surviving.is_empty() || cached.affected_terms.is_empty() {
                        continue;
                    }
                    let (summary, ops) = compute_cover_margins_cached(
                        ws,
                        cached,
                        &CachedMarginCtx {
                            col_effects: &col_effects,
                            surviving_pos: &surviving_pos,
                            surviving_len: surviving.len(),
                            budget_k: budget_rem,
                            overrides: &local_overrides,
                        },
                        goal,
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
                    compute_cover_margins(ws, row, &switch_table, Some(&local_overrides), goal)
                };

                let Some(summary) = summary_opt else {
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
                if !merge_override_and_touch(
                    ws,
                    &mut local_overrides,
                    &mut row_cache,
                    &mut pending_rows,
                    (col, trig, trig),
                ) {
                    return GroupEvalOutcome::Refuted(group.source);
                }
                if let Some(mp) = on_maps.get(s_idx) {
                    for (&m_col, &(m_lo, m_hi)) in mp {
                        if !merge_override_and_touch(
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
                if !merge_override_and_touch(
                    ws,
                    &mut local_overrides,
                    &mut row_cache,
                    &mut pending_rows,
                    (col, off_val, off_val),
                ) {
                    return GroupEvalOutcome::Refuted(group.source);
                }
                if let Some(mp) = off_maps.get(s_idx) {
                    for (&m_col, &(m_lo, m_hi)) in mp {
                        if !merge_override_and_touch(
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

#[derive(Clone, Copy)]
struct ColSwitchEffect {
    switch_slot: usize,
    off_bounds: Option<(i64, i64)>,
    on_bounds: Option<(i64, i64)>,
}

struct CachedCoverRow {
    span: math::Span,
    affected_terms: Vec<(u32, i64)>,
    dirty: bool,
}

struct CachedMarginCtx<'a> {
    col_effects: &'a BTreeMap<u32, Vec<ColSwitchEffect>>,
    surviving_pos: &'a [Option<usize>],
    surviving_len: usize,
    budget_k: usize,
    overrides: &'a BTreeMap<u32, (i64, i64)>,
}

type SwitchBoundOverride = Option<(i64, i64)>;

fn build_col_switch_effects(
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
        if let Some(r_inc) = ws.row_inc.get(col as usize) {
            ops = ops.saturating_add(r_inc.len());
            candidate_rows.extend_from_slice(r_inc);
        }
    }
    candidate_rows.sort_unstable();
    candidate_rows.dedup();

    (col_effects, candidate_rows, ops)
}

fn build_cached_cover_row(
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
        let (Some(&b), Some(&o)) = (ws.boxes.get(idx), ws.opens.get(idx)) else {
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

fn effective_col_box(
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

const fn span_always_satisfies(span: math::Span, goal: SideGoal) -> bool {
    match goal {
        SideGoal::AtLeast(lo) => span.open_least == 0 && span.least >= lo,
        SideGoal::AtMost(hi) => span.open_most == 0 && span.most <= hi,
    }
}

const fn span_is_violated(span: math::Span, goal: SideGoal) -> bool {
    match goal {
        SideGoal::AtLeast(lo) => span.open_most == 0 && span.most < lo,
        SideGoal::AtMost(hi) => span.open_least == 0 && span.least > hi,
    }
}

fn compute_cover_margins_cached(
    ws: &working::Working,
    cached: &CachedCoverRow,
    ctx: &CachedMarginCtx<'_>,
    goal: SideGoal,
) -> (Option<CoverMarginSummary>, usize) {
    let is_open_side = match goal {
        SideGoal::AtLeast(_) => cached.span.open_most > 0,
        SideGoal::AtMost(_) => cached.span.open_least > 0,
    };
    if is_open_side {
        return (None, 1);
    }

    let mut base_bound = match goal {
        SideGoal::AtLeast(_) => cached.span.most,
        SideGoal::AtMost(_) => cached.span.least,
    };
    let mut switch_deltas = vec![0_i128; ctx.surviving_len];
    let mut ops = cached.affected_terms.len();
    let mut tight_off_list: Vec<(usize, i128, i128)> = Vec::new();

    for &(col, a) in &cached.affected_terms {
        let idx = col as usize;
        let (Some(&b), Some(&o)) = (ws.boxes.get(idx), ws.opens.get(idx)) else {
            continue;
        };
        let (eff_lo, eff_hi, _, _) = effective_col_box(b, o, ctx.overrides.get(&col).copied());
        let global_extreme = term_bound(a, (eff_lo, eff_hi), goal);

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
            let off_val = term_bound(a, off_b, goal);
            let on_val = term_bound(a, on_b, goal);
            if strictly_tighter(off_val, global_extreme, goal) {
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
            let gain = beneficial_delta(off_val, on_val, goal);
            if let Some(sd) = switch_deltas.get_mut(pos) {
                *sd = (*sd).saturating_add(gain);
            }
        } else if tight_off_list.len() > ctx.budget_k {
            let mut offs: Vec<i128> = tight_off_list.iter().map(|&(_, off_v, _)| off_v).collect();
            match goal {
                SideGoal::AtLeast(_) => offs.sort_unstable_by(|x, y| y.cmp(x)),
                SideGoal::AtMost(_) => offs.sort_unstable(),
            }
            let safe_idx = offs.len().saturating_sub(1).saturating_sub(ctx.budget_k);
            let kth_safe = offs.get(safe_idx).copied().unwrap_or(global_extreme);
            base_bound = base_bound
                .saturating_sub(global_extreme)
                .saturating_add(kth_safe);
        }
    }

    (
        Some(summarize_cover_margins(
            base_bound,
            switch_deltas,
            ctx.budget_k,
            goal,
        )),
        ops,
    )
}

fn merge_override_and_touch(
    ws: &working::Working,
    map: &mut BTreeMap<u32, (i64, i64)>,
    row_cache: &mut BTreeMap<usize, CachedCoverRow>,
    pending_rows: &mut Vec<usize>,
    (col, lo, hi): (u32, i64, i64),
) -> bool {
    let idx = col as usize;
    let (Some(&b), Some(&o)) = (ws.boxes.get(idx), ws.opens.get(idx)) else {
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
    if let Some(r_inc) = ws.row_inc.get(idx) {
        for &r_idx in r_inc {
            let Some(row) = ws.rows.get(r_idx) else {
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
pub(crate) fn run_cardinality_covering_refutations(
    ws: &mut working::Working,
    implications: &kernel::structure::ImplicationTable,
    groups: &[CoveringGroup],
    cost: &mut ProbeCost,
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
    let mut prober = SwitchProber::new(ws);
    let start_sub = clock.spent_sub_ticks();
    let start_fixings = ws.counts.probing_fixings;
    let mut switches_probed = 0_u64;

    for group in groups {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            return Ok(progress);
        }
        let spent_wu = clock::DetClock::sub_ticks_to_work_units(
            clock.spent_sub_ticks().saturating_sub(start_sub),
        );
        let reductions =
            u64::try_from(ws.counts.probing_fixings.saturating_sub(start_fixings)).unwrap_or(0);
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
        if group.sense == GroupSense::ExactlyOne {
            prober.begin_group(&group.literals);
        }
        let mut off_maps: Vec<BTreeMap<u32, (i64, i64)>> = vec![BTreeMap::new(); k];
        let mut on_maps: Vec<BTreeMap<u32, (i64, i64)>> = vec![BTreeMap::new(); k];
        let mut non_group_on_counts: Vec<usize> = vec![0; k];
        let mut active_switches = Vec::with_capacity(k);
        let mut complete = true;

        for (s_idx, &(col, trig)) in group.literals.iter().enumerate() {
            if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
                return Ok(progress);
            }
            if !ws.is_binary(col) {
                if group.sense == GroupSense::ExactlyOne {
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
                            prober.invalidate_base_spans(ws);
                        }
                        working::BoundUpdate::Unchanged => {}
                    }
                    if group.sense == GroupSense::ExactlyOne && !c_on.is_empty() {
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
                    let mut map_off = BTreeMap::new();
                    for ch in c_off {
                        map_off.insert(ch.col, (ch.lower, ch.upper));
                    }
                    let mut map_on = BTreeMap::new();
                    let mut non_group_on = 0_usize;
                    for ch in c_on {
                        if group.sense == GroupSense::ExactlyOne && !prober.is_group_col(ch.col) {
                            non_group_on = non_group_on.saturating_add(1);
                        }
                        map_on.insert(ch.col, (ch.lower, ch.upper));
                    }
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

        if complete && group.sense == GroupSense::ExactlyOne && budget == 1 {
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
                        return Err(ws.contradiction.clone().unwrap_or(
                            record::Contradiction::Column {
                                column: problem::column::Id::new(*sole_col),
                                row: group.source,
                            },
                        ));
                    }
                    working::BoundUpdate::Updated => {
                        ws.counts.probing_fixings = ws.counts.probing_fixings.saturating_add(1);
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
        let candidate_rows = collect_candidate_rows(ws, &active_switches, &off_maps, &on_maps);

        let switch_table = CoverSwitchTable {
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
                group_progress |=
                    evaluate_cover_side(ws, &row, &switch_table, SideGoal::AtLeast(lo_target))?;
            }
            if let Some(hi_target) = row.upper {
                group_progress |=
                    evaluate_cover_side(ws, &row, &switch_table, SideGoal::AtMost(hi_target))?;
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
    prober: &SwitchProber,
    active_switches: &[(usize, u32, i64)],
    on_maps: &[BTreeMap<u32, (i64, i64)>],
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
    for (&col, &(base_lo, base_hi)) in base_map {
        if prober.is_group_col(col) {
            continue;
        }
        let idx = col as usize;
        let (Some(&cur_box), Some(&cur_open)) = (ws.boxes.get(idx), ws.opens.get(idx)) else {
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
            let Some(&(lo, hi)) = on_maps.get(s_idx).and_then(|mp| mp.get(&col)) else {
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

fn tighten_column_interval(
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
                return Err(ws
                    .contradiction
                    .clone()
                    .unwrap_or(record::Contradiction::Column {
                        column: problem::column::Id::new(col),
                        row: witness,
                    }));
            }
            working::BoundUpdate::Updated => {
                ws.counts.probing_fixings = ws.counts.probing_fixings.saturating_add(1);
                updated = true;
            }
            working::BoundUpdate::Unchanged => {}
        }
    }

    Ok(updated)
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

    Some(summarize_cover_margins(
        base_bound,
        switch_deltas,
        budget_k,
        goal,
    ))
}

fn summarize_cover_margins(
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

struct SwitchProber {
    base_row_spans: Vec<Option<Option<math::Span>>>,
    col_stamp: Vec<u32>,
    cur_col_stamp: u32,
    lo_override: Vec<i64>,
    hi_override: Vec<i64>,
    lo_open_override: Vec<bool>,
    hi_open_override: Vec<bool>,
    touched_cols: Vec<u32>,
    queued: Vec<u32>,
    queue: Vec<u32>,
    row_stamp: Vec<u32>,
    cur_row_stamp: u32,
    row_least: Vec<i128>,
    row_most: Vec<i128>,
    row_open_lo: Vec<usize>,
    row_open_hi: Vec<usize>,
    wave_row_stamp: Vec<u32>,
    cur_wave_stamp: u32,
    wave_rows: Vec<usize>,
    flushed_lo: Vec<i64>,
    flushed_hi: Vec<i64>,
    flushed_lo_open: Vec<bool>,
    flushed_hi_open: Vec<bool>,
    implied_buf: Vec<(u32, domain::Side, i64)>,
    group_col_stamp: Vec<u32>,
    cur_group_stamp: u32,
}

impl SwitchProber {
    fn new(ws: &working::Working) -> Self {
        let num_cols = ws.boxes.len();
        let num_rows = ws.rows.len();

        Self {
            base_row_spans: vec![None; num_rows],
            col_stamp: vec![0; num_cols],
            cur_col_stamp: 0,
            lo_override: vec![0; num_cols],
            hi_override: vec![0; num_cols],
            lo_open_override: vec![false; num_cols],
            hi_open_override: vec![false; num_cols],
            touched_cols: Vec::new(),
            queued: vec![0; num_cols],
            queue: Vec::new(),
            row_stamp: vec![0; num_rows],
            cur_row_stamp: 0,
            row_least: vec![0; num_rows],
            row_most: vec![0; num_rows],
            row_open_lo: vec![0; num_rows],
            row_open_hi: vec![0; num_rows],
            wave_row_stamp: vec![0; num_rows],
            cur_wave_stamp: 0,
            wave_rows: Vec::new(),
            flushed_lo: vec![0; num_cols],
            flushed_hi: vec![0; num_cols],
            flushed_lo_open: vec![false; num_cols],
            flushed_hi_open: vec![false; num_cols],
            implied_buf: Vec::new(),
            group_col_stamp: vec![0; num_cols],
            cur_group_stamp: 0,
        }
    }

    fn begin_group(&mut self, literals: &[(u32, i64)]) {
        if self.cur_group_stamp >= u32::MAX - 2 {
            self.group_col_stamp.fill(0);
            self.cur_group_stamp = 0;
        }
        self.cur_group_stamp = self.cur_group_stamp.saturating_add(1);
        for &(col, _) in literals {
            if let Some(st) = self.group_col_stamp.get_mut(col as usize) {
                *st = self.cur_group_stamp;
            }
        }
    }

    fn is_group_col(&self, col: u32) -> bool {
        self.group_col_stamp.get(col as usize).copied() == Some(self.cur_group_stamp)
    }

    fn invalidate_base_spans(&mut self, ws: &working::Working) {
        if self.base_row_spans.len() < ws.rows.len() {
            self.base_row_spans.resize(ws.rows.len(), None);
        }
        self.base_row_spans.fill(None);
    }

    fn begin_branch(&mut self) {
        if self.cur_col_stamp >= u32::MAX - 2 {
            self.col_stamp.fill(0);
            self.queued.fill(0);
            self.cur_col_stamp = 0;
        }
        self.cur_col_stamp = self.cur_col_stamp.saturating_add(1);
        self.touched_cols.clear();
        self.queue.clear();

        if self.cur_row_stamp >= u32::MAX - 2 {
            self.row_stamp.fill(0);
            self.cur_row_stamp = 0;
        }
        self.cur_row_stamp = self.cur_row_stamp.saturating_add(1);
    }

    fn boxes_view<'a>(&'a self, ws: &'a working::Working) -> disjunctive_eval::BranchBoxes<'a> {
        disjunctive_eval::BranchBoxes {
            ws,
            col_stamp: &self.col_stamp,
            cur_col_stamp: self.cur_col_stamp,
            lo_override: &self.lo_override,
            hi_override: &self.hi_override,
            lo_open_override: &self.lo_open_override,
            hi_open_override: &self.hi_open_override,
        }
    }

    fn cur_box(&self, ws: &working::Working, slot: u32) -> Option<(i64, i64, bool, bool)> {
        self.boxes_view(ws).cur_box(slot)
    }

    fn tighten_branch_col(
        &mut self,
        ws: &working::Working,
        slot: u32,
        side: domain::Side,
        val: i64,
    ) -> Option<bool> {
        let idx = slot as usize;
        let (cur_lo, cur_hi, cur_lo_open, cur_hi_open) = self.cur_box(ws, slot)?;
        let (new_lo, new_lo_open) = match side {
            domain::Side::Lower => {
                if !cur_lo_open && val <= cur_lo {
                    (cur_lo, false)
                } else {
                    (val, false)
                }
            }
            domain::Side::Upper => (cur_lo, cur_lo_open),
        };
        let (new_hi, new_hi_open) = match side {
            domain::Side::Upper => {
                if !cur_hi_open && val >= cur_hi {
                    (cur_hi, false)
                } else {
                    (val, false)
                }
            }
            domain::Side::Lower => (cur_hi, cur_hi_open),
        };

        if !new_lo_open && !new_hi_open && new_lo > new_hi {
            return None;
        }
        let changed = (new_lo_open != cur_lo_open)
            || (new_hi_open != cur_hi_open)
            || (!new_lo_open && new_lo != cur_lo)
            || (!new_hi_open && new_hi != cur_hi);
        if !changed {
            return Some(false);
        }

        if self.col_stamp.get(idx).copied() != Some(self.cur_col_stamp) {
            if let Some(st) = self.col_stamp.get_mut(idx) {
                *st = self.cur_col_stamp;
            }
            if let Some(fl) = self.flushed_lo.get_mut(idx) {
                *fl = cur_lo;
            }
            if let Some(fh) = self.flushed_hi.get_mut(idx) {
                *fh = cur_hi;
            }
            if let Some(flo) = self.flushed_lo_open.get_mut(idx) {
                *flo = cur_lo_open;
            }
            if let Some(fho) = self.flushed_hi_open.get_mut(idx) {
                *fho = cur_hi_open;
            }
            self.touched_cols.push(slot);
        }

        if let Some(slot_lo) = self.lo_override.get_mut(idx) {
            *slot_lo = new_lo;
        }
        if let Some(slot_hi) = self.hi_override.get_mut(idx) {
            *slot_hi = new_hi;
        }
        if let Some(slot_lo_o) = self.lo_open_override.get_mut(idx) {
            *slot_lo_o = new_lo_open;
        }
        if let Some(slot_hi_o) = self.hi_open_override.get_mut(idx) {
            *slot_hi_o = new_hi_open;
        }

        if self.queued.get(idx).copied() != Some(self.cur_col_stamp) {
            if let Some(q) = self.queued.get_mut(idx) {
                *q = self.cur_col_stamp;
            }
            self.queue.push(slot);
        }

        Some(true)
    }

    fn ensure_row_span(
        &mut self,
        ws: &working::Working,
        r_idx: usize,
        clock: &mut clock::DetClock,
    ) -> Option<math::Span> {
        if self.row_stamp.get(r_idx).copied() == Some(self.cur_row_stamp) {
            return Some(math::Span {
                least: *self.row_least.get(r_idx)?,
                most: *self.row_most.get(r_idx)?,
                open_least: *self.row_open_lo.get(r_idx)?,
                open_most: *self.row_open_hi.get(r_idx)?,
            });
        }
        let cached = match self.base_row_spans.get(r_idx).copied()? {
            Some(span_opt) => span_opt?,
            None => {
                let row = ws.rows.get(r_idx)?;
                clock.record(
                    clock::CounterFamily::Scan,
                    u64::try_from(row.terms.len().div_ceil(8).max(1)).unwrap_or(1),
                );
                let computed = math::Span::over(&row.terms, &ws.boxes, &ws.opens);
                if let Some(slot) = self.base_row_spans.get_mut(r_idx) {
                    *slot = Some(computed);
                }
                computed?
            }
        };
        if let Some(st) = self.row_stamp.get_mut(r_idx) {
            *st = self.cur_row_stamp;
        }
        if let Some(rl) = self.row_least.get_mut(r_idx) {
            *rl = cached.least;
        }
        if let Some(rm) = self.row_most.get_mut(r_idx) {
            *rm = cached.most;
        }
        if let Some(ol) = self.row_open_lo.get_mut(r_idx) {
            *ol = cached.open_least;
        }
        if let Some(oh) = self.row_open_hi.get_mut(r_idx) {
            *oh = cached.open_most;
        }

        Some(cached)
    }

    fn propagate_row_bounds(
        &mut self,
        ws: &working::Working,
        row: disjunctive_eval::RowSpec<'_>,
        span: math::Span,
        clock: &mut clock::DetClock,
    ) -> bool {
        let mut implied = std::mem::take(&mut self.implied_buf);
        disjunctive_eval::collect_row_implied(self.boxes_view(ws), row, span, &mut implied, clock);
        let mut ok = true;
        for i in 0..implied.len() {
            let Some(&(col, side, val)) = implied.get(i) else {
                continue;
            };
            if self.tighten_branch_col(ws, col, side, val).is_none() {
                ok = false;
                break;
            }
        }
        self.implied_buf = implied;
        ok
    }

    fn probe_branch(
        &mut self,
        ws: &working::Working,
        implications: &kernel::structure::ImplicationTable,
        col: u32,
        val: i64,
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> disjunctive::BranchOutcome {
        self.begin_branch();
        if self
            .tighten_branch_col(ws, col, domain::Side::Lower, val)
            .is_none()
            || self
                .tighten_branch_col(ws, col, domain::Side::Upper, val)
                .is_none()
        {
            return disjunctive::BranchOutcome::Infeasible { witness: None };
        }

        let mut head = 0_usize;
        while head < self.queue.len() {
            let wave_end = self.queue.len();
            if self.cur_wave_stamp >= u32::MAX - 2 {
                self.wave_row_stamp.fill(0);
                self.cur_wave_stamp = 0;
            }
            self.cur_wave_stamp = self.cur_wave_stamp.saturating_add(1);
            self.wave_rows.clear();

            while head < wave_end {
                let Some(&c_slot) = self.queue.get(head) else {
                    break;
                };
                head = head.saturating_add(1);
                if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
                    return disjunctive::BranchOutcome::Interrupted;
                }
                let c_idx = c_slot as usize;
                if let Some(q) = self.queued.get_mut(c_idx) {
                    *q = 0;
                }
                let Some((new_lo, new_hi, new_lo_o, new_hi_o)) = self.cur_box(ws, c_slot) else {
                    continue;
                };
                let (Some(&old_lo), Some(&old_hi), Some(&old_lo_o), Some(&old_hi_o)) = (
                    self.flushed_lo.get(c_idx),
                    self.flushed_hi.get(c_idx),
                    self.flushed_lo_open.get(c_idx),
                    self.flushed_hi_open.get(c_idx),
                ) else {
                    continue;
                };
                if let Some(fl) = self.flushed_lo.get_mut(c_idx) {
                    *fl = new_lo;
                }
                if let Some(fh) = self.flushed_hi.get_mut(c_idx) {
                    *fh = new_hi;
                }
                if let Some(flo) = self.flushed_lo_open.get_mut(c_idx) {
                    *flo = new_lo_o;
                }
                if let Some(fho) = self.flushed_hi_open.get_mut(c_idx) {
                    *fho = new_hi_o;
                }

                if !new_lo_o && !new_hi_o && new_lo == new_hi {
                    let cid = problem::column::Id::new(c_slot);
                    for &edge_idx in implications.edges_of(cid) {
                        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
                            return disjunctive::BranchOutcome::Interrupted;
                        }
                        let Some(edge) = implications.edges().get(edge_idx) else {
                            continue;
                        };
                        if edge.trigger.value == new_lo {
                            clock.record(clock::CounterFamily::Propagation, 1);
                            if self
                                .tighten_branch_col(
                                    ws,
                                    edge.implied.column.get(),
                                    edge.implied.side,
                                    edge.implied.value,
                                )
                                .is_none()
                            {
                                return disjunctive::BranchOutcome::Infeasible {
                                    witness: edge.support,
                                };
                            }
                        }
                    }
                }

                if let Some(inc_rows) = ws.row_inc.get(c_idx) {
                    for &r_idx in inc_rows {
                        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
                            return disjunctive::BranchOutcome::Interrupted;
                        }
                        let Some(row) = ws.rows.get(r_idx) else {
                            continue;
                        };
                        if !row.live {
                            continue;
                        }
                        let Some(coeff) = row
                            .terms
                            .binary_search_by_key(&c_slot, |&(s, _)| s)
                            .ok()
                            .and_then(|pos| row.terms.get(pos))
                            .map(|&(_, a)| a)
                        else {
                            continue;
                        };
                        let Some(mut span) = self.ensure_row_span(ws, r_idx, clock) else {
                            continue;
                        };
                        if !disjunctive_eval::apply_coeff_delta(
                            &mut span,
                            coeff,
                            (old_lo, old_hi, old_lo_o, old_hi_o),
                            (new_lo, new_hi, new_lo_o, new_hi_o),
                        ) {
                            continue;
                        }
                        if let Some(rl) = self.row_least.get_mut(r_idx) {
                            *rl = span.least;
                        }
                        if let Some(rm) = self.row_most.get_mut(r_idx) {
                            *rm = span.most;
                        }
                        if let Some(ol) = self.row_open_lo.get_mut(r_idx) {
                            *ol = span.open_least;
                        }
                        if let Some(oh) = self.row_open_hi.get_mut(r_idx) {
                            *oh = span.open_most;
                        }
                        clock.record(clock::CounterFamily::Propagation, 1);
                        if span.is_infeasible(row.lower, row.upper) {
                            return disjunctive::BranchOutcome::Infeasible {
                                witness: row.orig_id,
                            };
                        }
                        if self.wave_row_stamp.get(r_idx).copied() != Some(self.cur_wave_stamp) {
                            if let Some(wst) = self.wave_row_stamp.get_mut(r_idx) {
                                *wst = self.cur_wave_stamp;
                            }
                            self.wave_rows.push(r_idx);
                        }
                    }
                }

                if !new_lo_o
                    && !new_hi_o
                    && new_lo == new_hi
                    && let Some(lit_inds) = ws.ind_lit_inc.get(c_idx)
                {
                    for &i_idx in lit_inds {
                        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
                            return disjunctive::BranchOutcome::Interrupted;
                        }
                        let Some(ind) = ws.indicators.get(i_idx) else {
                            continue;
                        };
                        if !ind.live {
                            continue;
                        }
                        let row_spec = disjunctive_eval::RowSpec {
                            terms: &ind.terms,
                            lower: ind.lower,
                            upper: ind.upper,
                        };
                        if ind.active_on.matches_i64(new_lo) && ind.mode.includes_if() {
                            if let Some(span) = self.boxes_view(ws).compute_branch_span(&ind.terms)
                            {
                                clock.record(
                                    clock::CounterFamily::Propagation,
                                    u64::try_from(ind.terms.len().div_ceil(8).max(1)).unwrap_or(1),
                                );
                                if span.is_infeasible(ind.lower, ind.upper)
                                    || !self.propagate_row_bounds(ws, row_spec, span, clock)
                                    || !disjunctive_eval::check_activated_indicator_against_rows(
                                        self.boxes_view(ws),
                                        row_spec,
                                        cancel,
                                        clock,
                                    )
                                {
                                    return disjunctive::BranchOutcome::Infeasible {
                                        witness: ind.orig_id,
                                    };
                                }
                            }
                        } else if !ind.active_on.matches_i64(new_lo)
                            && ind.mode.includes_only_if()
                            && let Some(span) = self.boxes_view(ws).compute_branch_span(&ind.terms)
                            && span.always_satisfied(ind.lower, ind.upper)
                        {
                            return disjunctive::BranchOutcome::Infeasible {
                                witness: ind.orig_id,
                            };
                        }
                    }
                }

                if let Some(pay_inds) = ws.ind_pay_inc.get(c_idx) {
                    for &i_idx in pay_inds {
                        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
                            return disjunctive::BranchOutcome::Interrupted;
                        }
                        let Some(ind) = ws.indicators.get(i_idx) else {
                            continue;
                        };
                        if !ind.live {
                            continue;
                        }
                        let row_spec = disjunctive_eval::RowSpec {
                            terms: &ind.terms,
                            lower: ind.lower,
                            upper: ind.upper,
                        };
                        let Some(span) = self.boxes_view(ws).compute_branch_span(&ind.terms) else {
                            continue;
                        };
                        clock.record(
                            clock::CounterFamily::Propagation,
                            u64::try_from(ind.terms.len().div_ceil(8).max(1)).unwrap_or(1),
                        );
                        if span.is_infeasible(ind.lower, ind.upper) && ind.mode.includes_if() {
                            let off = ind.active_on.other().value();
                            if self
                                .tighten_branch_col(ws, ind.literal, domain::Side::Lower, off)
                                .is_none()
                                || self
                                    .tighten_branch_col(ws, ind.literal, domain::Side::Upper, off)
                                    .is_none()
                            {
                                return disjunctive::BranchOutcome::Infeasible {
                                    witness: ind.orig_id,
                                };
                            }
                        } else if span.always_satisfied(ind.lower, ind.upper)
                            && ind.mode.includes_only_if()
                        {
                            let on = ind.active_on.value();
                            if self
                                .tighten_branch_col(ws, ind.literal, domain::Side::Lower, on)
                                .is_none()
                                || self
                                    .tighten_branch_col(ws, ind.literal, domain::Side::Upper, on)
                                    .is_none()
                            {
                                return disjunctive::BranchOutcome::Infeasible {
                                    witness: ind.orig_id,
                                };
                            }
                        } else if let Some((lit_lo, lit_hi, false, false)) =
                            self.cur_box(ws, ind.literal)
                            && lit_lo == lit_hi
                            && ind.active_on.matches_i64(lit_lo)
                            && ind.mode.includes_if()
                            && (span.is_infeasible(ind.lower, ind.upper)
                                || !self.propagate_row_bounds(ws, row_spec, span, clock)
                                || !disjunctive_eval::check_activated_indicator_against_rows(
                                    self.boxes_view(ws),
                                    row_spec,
                                    cancel,
                                    clock,
                                ))
                        {
                            return disjunctive::BranchOutcome::Infeasible {
                                witness: ind.orig_id,
                            };
                        }
                    }
                }

                if let Some(cards) = ws.card_inc.get(c_idx) {
                    for &k_idx in cards {
                        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
                            return disjunctive::BranchOutcome::Interrupted;
                        }
                        let Some(card) = ws.cardinalities.get(k_idx) else {
                            continue;
                        };
                        if !card.live {
                            continue;
                        }
                        clock.record(
                            clock::CounterFamily::Propagation,
                            u64::try_from(card.columns.len().div_ceil(8).max(1)).unwrap_or(1),
                        );
                        let mut ones = 0_u32;
                        let mut free_cols = Vec::new();
                        for &member in &card.columns {
                            if let Some((mlo, mhi, false, false)) = self.cur_box(ws, member) {
                                if mlo == 1 && mhi == 1 {
                                    ones = ones.saturating_add(1);
                                } else if mlo == 0 && mhi == 1 {
                                    free_cols.push(member);
                                }
                            }
                        }
                        let free_u32 = u32::try_from(free_cols.len()).unwrap_or(u32::MAX);
                        let (force_lo, force_hi) = match card.sense {
                            problem::constraint::CardinalitySense::AtMost => {
                                if ones > card.rhs {
                                    return disjunctive::BranchOutcome::Infeasible {
                                        witness: card.orig_id,
                                    };
                                }
                                (false, ones == card.rhs)
                            }
                            problem::constraint::CardinalitySense::AtLeast => {
                                if ones.saturating_add(free_u32) < card.rhs {
                                    return disjunctive::BranchOutcome::Infeasible {
                                        witness: card.orig_id,
                                    };
                                }
                                (ones.saturating_add(free_u32) == card.rhs, false)
                            }
                            problem::constraint::CardinalitySense::Equal => {
                                if ones > card.rhs || ones.saturating_add(free_u32) < card.rhs {
                                    return disjunctive::BranchOutcome::Infeasible {
                                        witness: card.orig_id,
                                    };
                                }
                                (ones.saturating_add(free_u32) == card.rhs, ones == card.rhs)
                            }
                        };
                        if (force_lo || force_hi) && !free_cols.is_empty() {
                            let side = if force_hi {
                                domain::Side::Upper
                            } else {
                                domain::Side::Lower
                            };
                            let val_to_set = i64::from(!force_hi);
                            for m in free_cols {
                                if self.tighten_branch_col(ws, m, side, val_to_set).is_none() {
                                    return disjunctive::BranchOutcome::Infeasible {
                                        witness: card.orig_id,
                                    };
                                }
                            }
                        }
                    }
                }
            }

            let wave_count = self.wave_rows.len();
            for wi in 0..wave_count {
                if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
                    return disjunctive::BranchOutcome::Interrupted;
                }
                let Some(&r_idx) = self.wave_rows.get(wi) else {
                    continue;
                };
                let Some(row) = ws.rows.get(r_idx) else {
                    continue;
                };
                let Some(span) = self.ensure_row_span(ws, r_idx, clock) else {
                    continue;
                };
                if span.is_infeasible(row.lower, row.upper) {
                    return disjunctive::BranchOutcome::Infeasible {
                        witness: row.orig_id,
                    };
                }
                let need_u = row
                    .upper
                    .is_some_and(|u| span.open_most > 0 || span.most > u)
                    && span.open_least <= 1;
                let need_l = row
                    .lower
                    .is_some_and(|l| span.open_least > 0 || span.least < l)
                    && span.open_most <= 1;
                if need_u || need_l {
                    let eff_spec = disjunctive_eval::RowSpec {
                        terms: row.terms.as_slice(),
                        lower: if need_l { row.lower } else { None },
                        upper: if need_u { row.upper } else { None },
                    };
                    if !self.propagate_row_bounds(ws, eff_spec, span, clock) {
                        return disjunctive::BranchOutcome::Infeasible {
                            witness: row.orig_id,
                        };
                    }
                }
            }
        }

        let changes: Vec<disjunctive::BranchChange> = self
            .touched_cols
            .iter()
            .filter_map(|&slot| {
                let (lo, hi, false, false) = self.cur_box(ws, slot)? else {
                    return None;
                };
                Some(disjunctive::BranchChange {
                    col: slot,
                    lower: lo,
                    upper: hi,
                })
            })
            .collect();

        disjunctive::BranchOutcome::Feasible { changes }
    }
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
    use milp_core::{check, clock, domain, space};
    use milp_exact::number;
    use milp_model::kernel;
    use milp_model::policy;

    use crate::presolve::{cover, emit, postsolve, record, replay, working};

    #[test]
    fn probe_cost_declines_units_projected_past_the_frame_budget() {
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let mut cost = cover::ProbeCost::default();
        assert!(cost.fits(1_000_000, &clk));
        cost.record(10);
        cost.record(30);
        // No budget frame open: nothing to project against.
        assert!(cost.fits(1_000_000, &clk));
        for remaining in [20_u64, 200, 2_000] {
            let mut frame = clk.push_frame_sub_ticks(remaining);
            let per_probe = 20_usize;
            let max_fit = usize::try_from(remaining).unwrap() / per_probe;
            assert!(cost.fits(max_fit, frame.clock_mut()));
            assert!(!cost.fits(max_fit + 1, frame.clock_mut()));
            let _ = frame.finish();
        }
    }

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

    #[test]
    fn exactly_one_disjunctive_bounds_parametric_and_replay_sound() {
        for k in [3_usize, 4, 5] {
            for use_linear_eq in [false, true] {
                for use_exactly_one in [true, false] {
                    if use_linear_eq && !use_exactly_one {
                        continue;
                    }
                    let mut mb = builder::Builder::new();
                    let tag = constraint::Tag::new(0);
                    let mut ys = Vec::with_capacity(k);
                    for _ in 0..k {
                        ys.push(mb.add_binary().unwrap());
                    }
                    let z = mb.add_integer(0, 100).unwrap();
                    let partial_z = mb.add_integer(0, 100).unwrap();

                    if use_linear_eq {
                        // `-y0 + y1 + ... + y_{k-1} == 0` -> `(1 - y0) + sum_{s>=1} y_s == 1`.
                        let terms: Vec<_> = ys
                            .iter()
                            .enumerate()
                            .map(|(i, &y)| (y, if i == 0 { -1_i64 } else { 1_i64 }))
                            .collect();
                        mb.add_linear_domain(
                            terms,
                            domain::Range::Equal(0),
                            constraint::Origin::Model(tag),
                        )
                        .unwrap();
                    } else {
                        let sense = if use_exactly_one {
                            constraint::CardinalitySense::Equal
                        } else {
                            constraint::CardinalitySense::AtMost
                        };
                        mb.add_cardinality(ys.clone(), sense, 1, constraint::Origin::Model(tag))
                            .unwrap();
                    }

                    // Each active branch constrains `z`:
                    // branch s: z >= 10 + s and z <= 80 - s -> global intersection [10, 80].
                    // `partial_z` is only tightened on switches 1..k, leaving switch 0 untightened.
                    for (s, &y) in ys.iter().enumerate() {
                        let lo_s = 10_i64 + i64::try_from(s).unwrap();
                        let hi_s = 80_i64 - i64::try_from(s).unwrap();
                        let trig_is_zero = use_linear_eq && s == 0;
                        if trig_is_zero {
                            // Active when y == 0: z + lo_s * y >= lo_s; z - (100 - hi_s) * y <= hi_s.
                            mb.add_linear_domain(
                                vec![(z, 1), (y, lo_s)],
                                domain::Range::AtLeast(lo_s),
                                constraint::Origin::Model(tag),
                            )
                            .unwrap();
                            mb.add_linear_domain(
                                vec![(z, 1), (y, -(100 - hi_s))],
                                domain::Range::AtMost(hi_s),
                                constraint::Origin::Model(tag),
                            )
                            .unwrap();
                        } else {
                            mb.add_linear_domain(
                                vec![(z, 1), (y, -lo_s)],
                                domain::Range::AtLeast(0),
                                constraint::Origin::Model(tag),
                            )
                            .unwrap();
                            mb.add_linear_domain(
                                vec![(z, 1), (y, 100 - hi_s)],
                                domain::Range::AtMost(100),
                                constraint::Origin::Model(tag),
                            )
                            .unwrap();
                            if s > 0 {
                                mb.add_linear_domain(
                                    vec![(partial_z, 1), (y, -25)],
                                    domain::Range::AtLeast(0),
                                    constraint::Origin::Model(tag),
                                )
                                .unwrap();
                            }
                        }
                    }

                    mb.add_level(
                        objective::Sense::Minimize,
                        vec![(z, 1), (partial_z, 1)],
                        0_i64,
                        objective::HoldRule::exact(),
                    )
                    .unwrap();
                    let prob = mb.build().unwrap();
                    let mut clk = clock::DetClock::new(
                        clock::WorkerId::MAIN,
                        clock::FamilyWeights::uniform(),
                    );
                    let mut ws = working::Working::from_problem(&prob, None, &mut clk).unwrap();
                    let imp = kernel::structure::ImplicationTable::new();
                    let groups = cover::extract_covering_groups(&ws);
                    assert_eq!(groups.len(), 1);
                    let expected_sense = if use_exactly_one {
                        cover::GroupSense::ExactlyOne
                    } else {
                        cover::GroupSense::AtMost
                    };
                    assert_eq!(groups.first().map(|g| g.sense), Some(expected_sense));

                    let mut cost = cover::ProbeCost::default();
                    let progressed = cover::run_cardinality_covering_refutations(
                        &mut ws,
                        &imp,
                        &groups,
                        &mut cost,
                        policy::Switch::On,
                        None,
                        &mut clk,
                    )
                    .unwrap();

                    let z_box = *ws.boxes.get(z.slot()).unwrap();
                    let p_box = *ws.boxes.get(partial_z.slot()).unwrap();
                    if use_exactly_one {
                        assert!(progressed, "k={k} linear={use_linear_eq}");
                        assert_eq!((z_box.lower(), z_box.upper()), (10, 80));
                        assert_eq!((p_box.lower(), p_box.upper()), (0, 100));
                        let mut rclk = clock::DetClock::new(
                            clock::WorkerId::MAIN,
                            clock::FamilyWeights::uniform(),
                        );
                        let rep = replay::verify_replay(&prob, &ws.records, None, &mut rclk)
                            .expect("replay verify");
                        assert_eq!(rep.records_checked, ws.records.len());
                    } else {
                        assert!(!progressed);
                        assert_eq!((z_box.lower(), z_box.upper()), (0, 100));
                    }
                }
            }
        }
    }

    #[test]
    fn exactly_one_sole_survivor_and_all_infeasible_parametric() {
        for k in [3_usize, 4, 5] {
            for survive_idx in [None, Some(0), Some(k - 1)] {
                let mut mb = builder::Builder::new();
                let tag = constraint::Tag::new(0);
                let mut ys = Vec::with_capacity(k);
                for _ in 0..k {
                    ys.push(mb.add_binary().unwrap());
                }
                let conflict_z = mb.add_integer(0, 10).unwrap();
                let payload_z = mb.add_integer(0, 100).unwrap();

                mb.add_cardinality(
                    ys.clone(),
                    constraint::CardinalitySense::Equal,
                    1,
                    constraint::Origin::Model(tag),
                )
                .unwrap();

                for (s, &y) in ys.iter().enumerate() {
                    if survive_idx == Some(s) {
                        // Sole survivor sets payload_z in [17, 42].
                        mb.add_linear_domain(
                            vec![(payload_z, 1), (y, -17)],
                            domain::Range::AtLeast(0),
                            constraint::Origin::Model(tag),
                        )
                        .unwrap();
                        mb.add_linear_domain(
                            vec![(payload_z, 1), (y, 58)],
                            domain::Range::AtMost(100),
                            constraint::Origin::Model(tag),
                        )
                        .unwrap();
                    } else {
                        // When y == 1: conflict_z >= 6 and conflict_z <= 3 -> infeasible.
                        mb.add_linear_domain(
                            vec![(conflict_z, 1), (y, -6)],
                            domain::Range::AtLeast(0),
                            constraint::Origin::Model(tag),
                        )
                        .unwrap();
                        mb.add_linear_domain(
                            vec![(conflict_z, 1), (y, 7)],
                            domain::Range::AtMost(10),
                            constraint::Origin::Model(tag),
                        )
                        .unwrap();
                    }
                }

                mb.add_level(
                    objective::Sense::Minimize,
                    vec![(payload_z, 1)],
                    0_i64,
                    objective::HoldRule::exact(),
                )
                .unwrap();
                let prob = mb.build().unwrap();
                let mut clk =
                    clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
                let mut ws = working::Working::from_problem(&prob, None, &mut clk).unwrap();
                let imp = kernel::structure::ImplicationTable::new();
                let groups = cover::extract_covering_groups(&ws);
                assert_eq!(groups.len(), 1);
                assert_eq!(
                    groups.first().map(|g| g.sense),
                    Some(cover::GroupSense::ExactlyOne)
                );

                let mut cost = cover::ProbeCost::default();
                let res = cover::run_cardinality_covering_refutations(
                    &mut ws,
                    &imp,
                    &groups,
                    &mut cost,
                    policy::Switch::On,
                    None,
                    &mut clk,
                );

                let mut rclk =
                    clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
                if let Some(winner) = survive_idx {
                    assert!(res.unwrap());
                    for (s, &y) in ys.iter().enumerate() {
                        assert_eq!(
                            ws.fixed_value(u32::try_from(y.slot()).unwrap()),
                            Some(i64::from(s == winner))
                        );
                    }
                    let pz = *ws.boxes.get(payload_z.slot()).unwrap();
                    assert_eq!((pz.lower(), pz.upper()), (17, 42));
                    let rep = replay::verify_replay(&prob, &ws.records, None, &mut rclk)
                        .expect("sole survivor replay");
                    assert_eq!(rep.records_checked, ws.records.len());
                } else {
                    let err = res.expect_err("all switches infeasible must refute ExactlyOne");
                    assert!(matches!(
                        err,
                        record::Contradiction::ProbeBothInfeasible { .. }
                            | record::Contradiction::DisjunctiveCover {
                                budget_k: 1,
                                reachable_bound: 0,
                                ..
                            }
                    ));
                    let rep = replay::verify_replay(&prob, &ws.records, Some(&err), &mut rclk)
                        .expect("all-infeasible replay");
                    assert!(rep.contradiction_confirmed);

                    // Also exercise the direct `active_switches.is_empty()` `DisjunctiveCover` branch.
                    let mut clk2 = clock::DetClock::new(
                        clock::WorkerId::MAIN,
                        clock::FamilyWeights::uniform(),
                    );
                    let mut ws2 = working::Working::from_problem(&prob, None, &mut clk2).unwrap();
                    let groups2 = cover::extract_covering_groups(&ws2);
                    for &y in &ys {
                        let _ = ws2.fix_column(
                            u32::try_from(y.slot()).unwrap(),
                            0,
                            record::Fixing::Probed,
                            None,
                        );
                    }
                    let mut cost2 = cover::ProbeCost::default();
                    let err2 = cover::run_cardinality_covering_refutations(
                        &mut ws2,
                        &imp,
                        &groups2,
                        &mut cost2,
                        policy::Switch::On,
                        None,
                        &mut clk2,
                    )
                    .expect_err("all switches fixed off must emit DisjunctiveCover");
                    assert!(matches!(
                        err2,
                        record::Contradiction::DisjunctiveCover {
                            budget_k: 1,
                            reachable_bound: 0,
                            ..
                        }
                    ));
                    let mut rclk2 = clock::DetClock::new(
                        clock::WorkerId::MAIN,
                        clock::FamilyWeights::uniform(),
                    );
                    let rep2 = replay::verify_replay(&prob, &ws2.records, Some(&err2), &mut rclk2)
                        .expect("direct DisjunctiveCover replay");
                    assert!(rep2.contradiction_confirmed);
                }
            }
        }
    }

    #[test]
    fn exactly_one_does_not_misclassify_prefixed_one_or_incomplete_budget() {
        // Case 1: y0 is forced to 1 (y0 = 0 infeasible), so remaining switches have budget 0
        // and must NOT be treated as an infeasible ExactlyOne when active_switches is empty.
        let mut mb = builder::Builder::new();
        let tag = constraint::Tag::new(0);
        let y0 = mb.add_binary().unwrap();
        let y1 = mb.add_binary().unwrap();
        let y2 = mb.add_binary().unwrap();
        let aux = mb.add_integer(0, 10).unwrap();
        mb.add_cardinality(
            [y0, y1, y2],
            constraint::CardinalitySense::Equal,
            1,
            constraint::Origin::Model(tag),
        )
        .unwrap();
        // Force y0 = 0 infeasible: aux >= 6 - 6*y0 and aux <= 3 + 7*y0.
        mb.add_linear_domain(
            vec![(aux, 1), (y0, 6)],
            domain::Range::AtLeast(6),
            constraint::Origin::Model(tag),
        )
        .unwrap();
        mb.add_linear_domain(
            vec![(aux, 1), (y0, -7)],
            domain::Range::AtMost(3),
            constraint::Origin::Model(tag),
        )
        .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(y0, 1), (y1, 1), (y2, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();

        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let mut ws = working::Working::from_problem(&prob, None, &mut clk).unwrap();
        let imp = kernel::structure::ImplicationTable::new();
        let groups = cover::extract_covering_groups(&ws);
        let mut cost = cover::ProbeCost::default();
        let progressed = cover::run_cardinality_covering_refutations(
            &mut ws,
            &imp,
            &groups,
            &mut cost,
            policy::Switch::On,
            None,
            &mut clk,
        )
        .expect("forced y0 = 1 must stay feasible");
        assert!(progressed);
        assert_eq!(ws.fixed_value(u32::try_from(y0.slot()).unwrap()), Some(1));
        assert_eq!(ws.fixed_value(u32::try_from(y1.slot()).unwrap()), Some(0));
        assert_eq!(ws.fixed_value(u32::try_from(y2.slot()).unwrap()), Some(0));

        // Case 2: tight budget abandons mid-group (`!complete`) -> must NOT falsely refute.
        let mut clk_tight =
            clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let mut ws_tight = working::Working::from_problem(&prob, None, &mut clk_tight).unwrap();
        let mut cost_tight = cover::ProbeCost::default();
        cost_tight.record(100);
        let mut frame = clk_tight.push_frame_sub_ticks(150);
        let res = cover::run_cardinality_covering_refutations(
            &mut ws_tight,
            &imp,
            &groups,
            &mut cost_tight,
            policy::Switch::On,
            None,
            frame.clock_mut(),
        )
        .expect("tight budget must skip cleanly");
        let _ = frame.finish();
        assert!(!res);
    }

    #[test]
    fn at_least_cardinality_and_linear_complemented_covering_parametric_and_replay_sound() {
        #[derive(Clone, Copy)]
        enum Variant {
            NativeCard,
            LinearAtLeast,
            LinearMixedSign,
            LinearRangedLooseUpper,
        }

        for k in [3_usize, 4, 5] {
            for variant in [
                Variant::NativeCard,
                Variant::LinearAtLeast,
                Variant::LinearMixedSign,
                Variant::LinearRangedLooseUpper,
            ] {
                let mut mb = builder::Builder::new();
                let tag = constraint::Tag::new(0);
                let n_vars = k + 1;
                let mut xs = Vec::with_capacity(n_vars);
                for _ in 0..n_vars {
                    xs.push(mb.add_binary().unwrap());
                }

                // `n_vars = k + 1` binaries with `rhs = k - 1` => complemented `budget_k = 2` (`<= 2`):
                // `sum_{s=0..n_vars} y_s <= 2` where `y_s == 1` iff `x_s == trig_s`.
                // With `budget_k = 2`, fixing any single switch never forces another switch in
                // `SwitchProber`, so forcing `y_0 == 1` exercises `evaluate_cover_side` directly.
                let mixed_flipped = matches!(variant, Variant::LinearMixedSign);
                match variant {
                    Variant::NativeCard => {
                        mb.add_cardinality(
                            xs.clone(),
                            constraint::CardinalitySense::AtLeast,
                            u32::try_from(k - 1).unwrap(),
                            constraint::Origin::Model(tag),
                        )
                        .unwrap();
                    }
                    Variant::LinearAtLeast => {
                        let terms: Vec<_> = xs.iter().map(|&x| (x, 1_i64)).collect();
                        mb.add_linear_domain(
                            terms,
                            domain::Range::AtLeast(i64::try_from(k - 1).unwrap()),
                            constraint::Origin::Model(tag),
                        )
                        .unwrap();
                    }
                    Variant::LinearMixedSign => {
                        let terms: Vec<_> = xs
                            .iter()
                            .enumerate()
                            .map(|(i, &x)| (x, if i == 1 { -1_i64 } else { 1_i64 }))
                            .collect();
                        mb.add_linear_domain(
                            terms,
                            domain::Range::AtLeast(i64::try_from(k - 2).unwrap()),
                            constraint::Origin::Model(tag),
                        )
                        .unwrap();
                    }
                    Variant::LinearRangedLooseUpper => {
                        let terms: Vec<_> = xs.iter().map(|&x| (x, 1_i64)).collect();
                        mb.add_linear_domain(
                            terms,
                            domain::Range::Between(
                                domain::Between::new(
                                    i64::try_from(k - 1).unwrap(),
                                    i64::try_from(n_vars + 2).unwrap(),
                                )
                                .unwrap(),
                            ),
                            constraint::Origin::Model(tag),
                        )
                        .unwrap();
                    }
                }

                // Couple `x_s` to `zs`:
                // `y_0 == 0` -> `z_0 >= 10` (`on`: `z_0 >= 0`, delta = 10);
                // `y_s == 0` (`s >= 1`) -> `z_s >= 10` (`on`: `z_s >= 4`, delta = 6).
                // With `sum zs <= 10*(k - 1) + 7`:
                // - If `y_0 == 0`, top-2 deltas among `s >= 1` give `6 + 6 = 12`, so min reachable
                //   sum is `10*(k + 1) - 12 = 10*(k - 1) + 8 > 10*(k - 1) + 7` -> forces `y_0 == 1`.
                // - With `y_0 == 1` and `y_1 == 1`, sum is `10*(k - 1) + 4 <= 10*(k - 1) + 7`.
                let mut zs = Vec::with_capacity(n_vars);
                let mut sum_terms = Vec::with_capacity(n_vars);
                for (s, &x) in xs.iter().enumerate() {
                    let zs_col = mb.add_integer(0, 10).unwrap();
                    zs.push(zs_col);
                    sum_terms.push((zs_col, 1_i64));
                    let off_is_one = !(mixed_flipped && s == 1);
                    let on_floor = if s == 0 { 0_i64 } else { 4_i64 };
                    if off_is_one {
                        mb.add_linear_domain(
                            vec![(zs_col, 1), (x, -(10 - on_floor))],
                            domain::Range::AtLeast(on_floor),
                            constraint::Origin::Model(tag),
                        )
                        .unwrap();
                    } else {
                        mb.add_linear_domain(
                            vec![(zs_col, 1), (x, 10 - on_floor)],
                            domain::Range::AtLeast(10),
                            constraint::Origin::Model(tag),
                        )
                        .unwrap();
                    }
                }
                mb.add_linear_domain(
                    sum_terms,
                    domain::Range::AtMost(i64::try_from(10 * (k - 1) + 7).unwrap()),
                    constraint::Origin::Model(tag),
                )
                .unwrap();

                let obj_terms: Vec<_> = xs.iter().map(|&x| (x, 1_i64)).collect();
                mb.add_level(
                    objective::Sense::Minimize,
                    obj_terms,
                    0_i64,
                    objective::HoldRule::exact(),
                )
                .unwrap();
                let prob = mb.build().unwrap();

                let mut clk =
                    clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
                let mut ws = working::Working::from_problem(&prob, None, &mut clk).unwrap();
                let imp = kernel::structure::ImplicationTable::new();
                let groups = cover::extract_covering_groups(&ws);
                assert_eq!(groups.len(), 1);
                let g = groups.first().unwrap();
                assert_eq!(g.budget_k, 2);
                assert_eq!(g.sense, cover::GroupSense::AtMost);
                for (i, &(_, trig)) in g.literals.iter().enumerate() {
                    let expected_trig = i64::from(mixed_flipped && i == 1);
                    assert_eq!(trig, expected_trig);
                }

                let mut cost = cover::ProbeCost::default();
                let progressed = cover::run_cardinality_covering_refutations(
                    &mut ws,
                    &imp,
                    &groups,
                    &mut cost,
                    policy::Switch::On,
                    None,
                    &mut clk,
                )
                .unwrap();
                let x0 = *xs.first().unwrap();
                assert!(progressed);
                assert_eq!(ws.fixed_value(u32::try_from(x0.slot()).unwrap()), Some(0));

                // Verify replay soundness and Postsolve emission/uncrushing.
                let mut rclk =
                    clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
                let rep = replay::verify_replay(&prob, &ws.records, None, &mut rclk)
                    .expect("replay verify");
                assert_eq!(rep.records_checked, ws.records.len());

                let mut eclk =
                    clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
                let emitted = emit::emit_reduced(&ws, &prob, None, &mut eclk).expect("emit");
                let fates = emitted.postsolve.column_fates().unwrap();
                let mut red_vals = vec![0_i64; emitted.problem.columns().len()];
                match fates.get(x0.slot()) {
                    Some(postsolve::Fate::Fixed { value: 0, .. }) => {}
                    Some(postsolve::Fate::Kept(rc)) => {
                        let col = emitted.problem.columns().get(*rc).unwrap();
                        assert_eq!((col.bounds().lower(), col.bounds().upper()), (0, 0));
                        if let Some(slot) = red_vals.get_mut(rc.slot()) {
                            *slot = 0;
                        }
                    }
                    other => panic!("unexpected fate for x0: {other:?}"),
                }
                for (s, (&x_s, &z_s)) in xs.iter().zip(zs.iter()).enumerate().skip(1) {
                    let off_val = i64::from(!(mixed_flipped && s == 1));
                    let on_val = 1 - off_val;
                    // Set `y_1 == 1` (`s == 1` active) and `y_s == 0` for `s >= 2` so `sum x >= k - 1`
                    // and `sum zs = 10*(k - 1) + 4 <= 10*(k - 1) + 7`.
                    let x_val = if s == 1 { on_val } else { off_val };
                    let z_val = if s == 1 { 4 } else { 10 };
                    if let Some(postsolve::Fate::Kept(rc)) = fates.get(x_s.slot())
                        && let Some(slot) = red_vals.get_mut(rc.slot())
                    {
                        *slot = x_val;
                    }
                    if let Some(postsolve::Fate::Kept(rc)) = fates.get(z_s.slot())
                        && let Some(slot) = red_vals.get_mut(rc.slot())
                    {
                        *slot = z_val;
                    }
                }
                if let Some(&z0) = zs.first()
                    && let Some(postsolve::Fate::Kept(rc)) = fates.get(z0.slot())
                    && let Some(slot) = red_vals.get_mut(rc.slot())
                {
                    *slot = 0;
                }
                let red_pt = space::Point::new(red_vals);
                let orig_pt = emitted.postsolve.try_uncrush(&red_pt).expect("uncrush");
                assert_eq!(orig_pt.values().get(x0.slot()).copied(), Some(0));
                let rats: Vec<number::Rational> = orig_pt
                    .values()
                    .iter()
                    .map(|&v| number::Rational::from(v))
                    .collect();
                check::check_problem(&prob, &rats, check::CheckMode::Integral).unwrap();
            }
        }
    }

    #[test]
    fn at_least_cardinality_accounts_for_prefixed_ones_and_complemented_budget_k_gt_1() {
        for k in [3_usize, 4, 5] {
            // `x0 + ... + x_{k} >= k - 1` with `x_{k}` pre-fixed to 1 reduces to
            // `x0 + ... + x_{k-1} >= k - 2` => `sum_{i=0..k} (1 - x_i) <= 2`.
            let mut mb = builder::Builder::new();
            let tag = constraint::Tag::new(0);
            let mut xs = Vec::with_capacity(k + 1);
            for _ in 0..=k {
                xs.push(mb.add_binary().unwrap());
            }
            mb.add_cardinality(
                xs.clone(),
                constraint::CardinalitySense::AtLeast,
                u32::try_from(k - 1).unwrap(),
                constraint::Origin::Model(tag),
            )
            .unwrap();
            let x0 = *xs.first().unwrap();
            let xk = *xs.last().unwrap();
            mb.add_level(
                objective::Sense::Minimize,
                vec![(x0, 1)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
            let prob = mb.build().unwrap();
            let mut clk =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
            let mut ws = working::Working::from_problem(&prob, None, &mut clk).unwrap();
            let _ = ws.fix_column(
                u32::try_from(xk.slot()).unwrap(),
                1,
                record::Fixing::Probed,
                None,
            );

            let groups = cover::extract_covering_groups(&ws);
            assert_eq!(groups.len(), 1);
            let g = groups.first().unwrap();
            assert_eq!(g.literals.len(), k);
            assert_eq!(g.budget_k, 2);
            assert_eq!(g.sense, cover::GroupSense::AtMost);
            assert!(g.literals.iter().all(|&(_, trig)| trig == 0));
        }
    }

    #[test]
    fn conditional_linear_at_least_and_ranged_covering_refutation_parametric() {
        for k in [3_usize, 4, 5] {
            for use_ranged in [false, true] {
                let mut mb = builder::Builder::new();
                let tag = constraint::Tag::new(0);
                let trigger = mb.add_binary().unwrap();
                let gate = mb.add_integer(0, 5).unwrap();
                let mut xs = Vec::with_capacity(k);
                let mut zs = Vec::with_capacity(k);
                for _ in 0..k {
                    xs.push(mb.add_binary().unwrap());
                    zs.push(mb.add_integer(0, 10).unwrap());
                }

                // When `trigger == 1`, `gate == 0` is implied; otherwise `gate in [0, 5]` keeps
                // the row non-binary so unconditional extraction returns `None`.
                mb.add_linear_domain(
                    vec![(gate, 1), (trigger, 5)],
                    domain::Range::AtMost(5),
                    constraint::Origin::Model(tag),
                )
                .unwrap();

                let mut row_terms: Vec<_> = xs.iter().map(|&x| (x, 1_i64)).collect();
                row_terms.push((gate, 1_i64));
                let range = if use_ranged {
                    domain::Range::Between(
                        domain::Between::new(
                            i64::try_from(k - 1).unwrap(),
                            i64::try_from(k + 5).unwrap(),
                        )
                        .unwrap(),
                    )
                } else {
                    domain::Range::AtLeast(i64::try_from(k - 1).unwrap())
                };
                mb.add_linear_domain(row_terms, range, constraint::Origin::Model(tag))
                    .unwrap();

                // Under `gate == 0`: `sum_{s=0..k} (1 - x_s) <= 1`, so at least `k - 1` of `x_s`
                // must equal `1`. Each `x_s == 1` forces `z_s >= 10`, contradicting `sum z_s <= 10*(k-1)-1`.
                let mut sum_terms = Vec::with_capacity(k);
                for (&x_s, &z_s) in xs.iter().zip(zs.iter()) {
                    mb.add_linear_domain(
                        vec![(z_s, 1), (x_s, -10)],
                        domain::Range::AtLeast(0),
                        constraint::Origin::Model(tag),
                    )
                    .unwrap();
                    sum_terms.push((z_s, 1_i64));
                }
                mb.add_linear_domain(
                    sum_terms,
                    domain::Range::AtMost(i64::try_from(10 * (k - 1) - 1).unwrap()),
                    constraint::Origin::Model(tag),
                )
                .unwrap();

                mb.add_level(
                    objective::Sense::Minimize,
                    vec![(trigger, 1)],
                    0_i64,
                    objective::HoldRule::exact(),
                )
                .unwrap();
                let prob = mb.build().unwrap();

                let mut clk =
                    clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
                let ws = working::Working::from_problem(&prob, None, &mut clk).unwrap();
                assert!(cover::extract_covering_groups(&ws).is_empty());

                let imp = kernel::structure::ImplicationTable::new();
                let mut eng = crate::presolve::disjunctive::SparseBranchEngine::new(&ws, &mut clk);
                let t_slot = u32::try_from(trigger.slot()).unwrap();
                let out = eng.probe_branch(&ws, &imp, t_slot, 1, None, &mut clk);
                let crate::presolve::disjunctive::BranchOutcome::Feasible { changes } = out else {
                    panic!("expected feasible probe before conditional covering refutation");
                };
                let ref_res = cover::check_conditional_covering_refutation(
                    &ws,
                    &mut eng,
                    &imp,
                    cover::ProbeRefutationContext {
                        probe_col: t_slot,
                        probe_val: 1,
                        changes: &changes,
                    },
                    None,
                    &mut clk,
                )
                .expect("cond cover ok");
                assert!(
                    ref_res.is_some(),
                    "expected conditional covering refutation for k={k} use_ranged={use_ranged}"
                );
            }
        }
    }
}
