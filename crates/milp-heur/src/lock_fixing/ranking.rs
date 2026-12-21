//! Column ordering metrics and partial-assignment repair helpers for lock fixing.

use milp_core::{clock, domain, problem};
use milp_model::kernel::{model, propagation, structure, trail};
use milp_model::policy;

use crate::{self as heur, verify};

pub(super) fn try_emit_partial_or_repaired(
    km: &model::Model,
    current_vals: &[i64],
    best_partial: Option<&[i64]>,
    lp_policy: &policy::LpBridgePolicy,
    target: verify::completion_stage::CompletionTarget,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<verify::completion_stage::RuleOutcome, heur::HeurError> {
    let first = verify::completion_stage::complete_or_defer_i64(
        km,
        current_vals,
        lp_policy,
        target,
        cancel,
        clock,
    )?;
    if !matches!(first, verify::completion_stage::RuleOutcome::None) {
        return Ok(first);
    }
    if let Some(partial_vals) = best_partial
        && partial_vals != current_vals
    {
        return verify::completion_stage::complete_or_defer_i64(
            km,
            partial_vals,
            lp_policy,
            target,
            cancel,
            clock,
        );
    }

    Ok(verify::completion_stage::RuleOutcome::None)
}

pub(super) fn compute_order_metrics(
    km: &model::Model,
    active_slot: usize,
    clock: &mut clock::DetClock,
) -> super::OrderMetrics {
    let ncols = km.num_cols();
    let obj_coeffs = verify::objective_coeffs_i64_at(km, active_slot);
    let mut unweighted_deg = vec![0_u64; ncols];
    let mut row_deg = vec![0_u64; ncols];
    let mut coupling_deg = vec![0_u64; ncols];
    let mut slack_score = vec![0_u64; ncols];
    let mut direct_cover_wt = vec![0_u64; ncols];
    let mut span_score = vec![0_u64; ncols];
    let mut pull = vec![0_i128; ncols];
    // Dense objective vector plus seven dense `ncols` metric tables.
    clock.record(
        clock::CounterFamily::Scan,
        verify::objective_coeffs_ops(km, active_slot)
            .saturating_add(u64::try_from(ncols.saturating_mul(7)).unwrap_or(u64::MAX)),
    );

    let mut has_nonzero_int_cost = false;
    let mut col_ops = 0_usize;
    for (c, spec) in km.columns().iter().enumerate() {
        if (c & 63) == 0 && clock.is_frame_expired() {
            break;
        }
        col_ops = col_ops.saturating_add(1);
        if col_ops >= 64 {
            clock.record(
                clock::CounterFamily::Scan,
                u64::try_from(col_ops).unwrap_or(u64::MAX),
            );
            col_ops = 0;
        }
        if spec.integrality == problem::column::Integrality::Integer
            && obj_coeffs.get(c).copied().unwrap_or(0) != 0
        {
            has_nonzero_int_cost = true;
        }
        let deg = km
            .col_linear_entries(spec.id)
            .len()
            .saturating_add(km.literal_indicator_slots(spec.id).len())
            .saturating_add(km.col_indicator_payload_entries(spec.id).len())
            .saturating_add(km.col_cardinality_slots(spec.id).len());
        if let Some(slot) = unweighted_deg.get_mut(c) {
            *slot = u64::try_from(deg).unwrap_or(u64::MAX);
        }
    }
    if col_ops > 0 {
        clock.record(
            clock::CounterFamily::Scan,
            u64::try_from(col_ops).unwrap_or(u64::MAX),
        );
    }

    let mut two_var_rows: Vec<(usize, usize)> = Vec::new();
    let mut row_ops = 0_usize;
    for (r_slot, row) in km.linear_rows().iter().enumerate() {
        if clock.is_frame_expired() {
            break;
        }
        let (lo_r, hi_r) = row.range.bounds();
        let tight_wt: u64 = match (lo_r, hi_r) {
            (Some(l), Some(u)) if u.saturating_sub(l) <= 1 => 4,
            _ => 1,
        };
        let dir: i128 = match (lo_r, hi_r) {
            (Some(_), None) => 1,
            (None, Some(_)) => -1,
            (Some(l), Some(_)) if l > 0 => 1,
            (Some(_), Some(u)) if u < 0 => -1,
            _ => 0,
        };
        let terms = km.linear_terms(r_slot);
        let slack_wt = u64::try_from(1_000_usize.checked_div(terms.len().max(1)).unwrap_or(1))
            .unwrap_or(1)
            .saturating_mul(tight_wt);
        row_ops = row_ops.saturating_add(terms.len().max(1));
        if row_ops >= 64 {
            clock.record(
                clock::CounterFamily::Scan,
                u64::try_from(row_ops.div_ceil(4).max(1)).unwrap_or(1),
            );
            row_ops = 0;
        }
        for term in terms {
            let slot_idx = term.column.slot();
            if let Some(cell) = row_deg.get_mut(slot_idx) {
                *cell = cell.saturating_add(tight_wt);
            }
            if let Some(scell) = slack_score.get_mut(slot_idx) {
                *scell = scell.saturating_add(slack_wt);
            }
            if dir != 0
                && let Some(pcell) = pull.get_mut(slot_idx)
            {
                *pcell = pcell.saturating_add(dir.saturating_mul(i128::from(term.coeff)));
            }
            if lo_r.is_some_and(|l| l > 0)
                && let Some(dcell) = direct_cover_wt.get_mut(slot_idx)
            {
                *dcell = dcell.saturating_add(slack_wt);
            }
        }
        if terms.len() == 2
            && let (Some(t0), Some(t1)) = (terms.first(), terms.get(1))
        {
            let s0 = t0.column.slot();
            let s1 = t1.column.slot();
            let d0 = unweighted_deg.get(s0).copied().unwrap_or(0);
            let d1 = unweighted_deg.get(s1).copied().unwrap_or(0);
            if let Some(c0) = coupling_deg.get_mut(s0) {
                *c0 = c0.saturating_add(d1.max(1));
            }
            if let Some(c1) = coupling_deg.get_mut(s1) {
                *c1 = c1.saturating_add(d0.max(1));
            }
            two_var_rows.push((s0, s1));
        }
    }
    if row_ops > 0 {
        clock.record(
            clock::CounterFamily::Scan,
            u64::try_from(row_ops.div_ceil(4).max(1)).unwrap_or(1),
        );
        row_ops = 0;
    }

    for (idx, &(s0, s1)) in two_var_rows.iter().enumerate() {
        if (idx & 63) == 0 && clock.is_frame_expired() {
            break;
        }
        row_ops = row_ops.saturating_add(1);
        if row_ops >= 64 {
            clock.record(
                clock::CounterFamily::Scan,
                u64::try_from(row_ops.div_ceil(4).max(1)).unwrap_or(1),
            );
            row_ops = 0;
        }
        let w0 = direct_cover_wt.get(s0).copied().unwrap_or(0);
        let w1 = direct_cover_wt.get(s1).copied().unwrap_or(0);
        if let Some(sp0) = span_score.get_mut(s0) {
            *sp0 = sp0.saturating_add(w1);
        }
        if let Some(sp1) = span_score.get_mut(s1) {
            *sp1 = sp1.saturating_add(w0);
        }
    }
    if row_ops > 0 {
        clock.record(
            clock::CounterFamily::Scan,
            u64::try_from(row_ops.div_ceil(4).max(1)).unwrap_or(1),
        );
        row_ops = 0;
    }

    for (c_slot, card) in km.cardinalities().iter().enumerate() {
        if clock.is_frame_expired() {
            break;
        }
        let dir: i128 = match card.sense {
            problem::constraint::CardinalitySense::AtLeast
            | problem::constraint::CardinalitySense::Equal => 1,
            problem::constraint::CardinalitySense::AtMost => -1,
        };
        let cols_slice = km.cardinality_columns(c_slot);
        row_ops = row_ops.saturating_add(cols_slice.len().max(1));
        if row_ops >= 64 {
            clock.record(
                clock::CounterFamily::Scan,
                u64::try_from(row_ops.div_ceil(4).max(1)).unwrap_or(1),
            );
            row_ops = 0;
        }
        let card_couple = u64::try_from(cols_slice.len().saturating_mul(4)).unwrap_or(u64::MAX);
        for &col in cols_slice {
            let slot_idx = col.slot();
            if let Some(cell) = row_deg.get_mut(slot_idx) {
                *cell = cell.saturating_add(4);
            }
            if let Some(ccell) = coupling_deg.get_mut(slot_idx) {
                *ccell = ccell.saturating_add(card_couple);
            }
            if let Some(scell) = slack_score.get_mut(slot_idx) {
                *scell = scell.saturating_add(2_000);
            }
            if let Some(pcell) = pull.get_mut(slot_idx) {
                *pcell = pcell.saturating_add(dir);
            }
        }
    }
    if row_ops > 0 {
        clock.record(
            clock::CounterFamily::Scan,
            u64::try_from(row_ops.div_ceil(4).max(1)).unwrap_or(1),
        );
        row_ops = 0;
    }

    for (ind_slot, ind) in km.indicators().iter().enumerate() {
        if clock.is_frame_expired() {
            break;
        }
        let terms = km.indicator_terms(ind_slot);
        row_ops = row_ops.saturating_add(terms.len().saturating_add(1));
        if row_ops >= 64 {
            clock.record(
                clock::CounterFamily::Scan,
                u64::try_from(row_ops.div_ceil(4).max(1)).unwrap_or(1),
            );
            row_ops = 0;
        }
        let ind_couple = u64::try_from(terms.len().saturating_mul(2).max(2)).unwrap_or(u64::MAX);
        if let Some(cell) = row_deg.get_mut(ind.literal.slot()) {
            *cell = cell.saturating_add(2);
        }
        if let Some(ccell) = coupling_deg.get_mut(ind.literal.slot()) {
            *ccell = ccell.saturating_add(ind_couple);
        }
        for term in terms {
            if let Some(cell) = row_deg.get_mut(term.column.slot()) {
                *cell = cell.saturating_add(1);
            }
            if let Some(ccell) = coupling_deg.get_mut(term.column.slot()) {
                *ccell = ccell.saturating_add(2);
            }
        }
    }
    if row_ops > 0 {
        clock.record(
            clock::CounterFamily::Scan,
            u64::try_from(row_ops.div_ceil(4).max(1)).unwrap_or(1),
        );
    }

    super::OrderMetrics {
        obj_coeffs,
        unweighted_deg,
        row_deg,
        coupling_deg,
        slack_score,
        span_score,
        pull,
        has_nonzero_int_cost,
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct RankKey {
    primary_inv: u64,
    span_inv: u64,
    coupling_inv: u64,
    slack_inv: u64,
    row_deg_inv: u64,
    locks_inv: u64,
    pull_abs_inv: u128,
    col_slot: usize,
}

pub(super) fn rank_free_integers(
    km: &model::Model,
    st: &structure::Structure,
    base_trail: &trail::Trail,
    metrics: &super::OrderMetrics,
    order: super::FixingOrder,
    clock: &mut clock::DetClock,
) -> Vec<usize> {
    let mut ranked = Vec::new();
    let mut ops = 0_usize;
    for (c, spec) in km.columns().iter().enumerate() {
        if (c & 63) == 0 && clock.is_frame_expired() {
            break;
        }
        ops = ops.saturating_add(1);
        if ops >= 64 {
            clock.record(
                clock::CounterFamily::Scan,
                u64::try_from(ops).unwrap_or(u64::MAX),
            );
            ops = 0;
        }
        if spec.integrality != problem::column::Integrality::Integer {
            continue;
        }
        if !base_trail
            .box_of(spec.id)
            .is_some_and(|cbox| cbox.fixed_value().is_none())
        {
            continue;
        }
        let locks = st.locks.get(spec.id);
        let total_locks = u64::from(locks.down).saturating_add(u64::from(locks.up));
        let coupling = metrics.coupling_deg.get(c).copied().unwrap_or(0);
        let slack = metrics.slack_score.get(c).copied().unwrap_or(0);
        let span = metrics.span_score.get(c).copied().unwrap_or(0);
        let rdeg = metrics.row_deg.get(c).copied().unwrap_or(0);
        let udeg = metrics.unweighted_deg.get(c).copied().unwrap_or(0);
        let pull_abs = metrics.pull.get(c).copied().unwrap_or(0).unsigned_abs();
        let primary = match order {
            super::FixingOrder::LockScore => total_locks
                .saturating_mul(4)
                .saturating_add(u64::from(locks.down.abs_diff(locks.up))),
            super::FixingOrder::CoupledSlack => coupling
                .saturating_mul(4)
                .saturating_add(slack)
                .saturating_add(rdeg),
            super::FixingOrder::DegreeFirst => udeg,
            super::FixingOrder::ObjectiveWeighted => metrics
                .obj_coeffs
                .get(c)
                .copied()
                .unwrap_or(0)
                .unsigned_abs(),
            super::FixingOrder::TightRowDegree => rdeg,
        };

        ranked.push(RankKey {
            primary_inv: u64::MAX.saturating_sub(primary),
            span_inv: u64::MAX.saturating_sub(span),
            coupling_inv: u64::MAX.saturating_sub(coupling),
            slack_inv: u64::MAX.saturating_sub(slack),
            row_deg_inv: u64::MAX.saturating_sub(rdeg),
            locks_inv: u64::MAX.saturating_sub(total_locks),
            pull_abs_inv: u128::MAX.saturating_sub(pull_abs),
            col_slot: c,
        });
    }
    if ops > 0 {
        clock.record(
            clock::CounterFamily::Scan,
            u64::try_from(ops).unwrap_or(u64::MAX),
        );
    }

    ranked.sort_unstable();
    // Comparison sort (`len * ceil(log2 len)` key compares) plus the slot projection.
    let ranked_len = u64::try_from(ranked.len()).unwrap_or(u64::MAX);
    clock.record(
        clock::CounterFamily::Scan,
        ranked_len
            .saturating_mul(u64::from(usize::BITS - ranked.len().leading_zeros()))
            .saturating_add(ranked_len),
    );
    ranked.into_iter().map(|k| k.col_slot).collect()
}

pub(super) fn choose_decision(
    cbox: &trail::ColBox,
    col_id: problem::column::Id,
    obj_c: i64,
    locks: structure::LockCounts,
    pull_v: i128,
    pref: super::PrefRule,
) -> (domain::Side, i64, Option<trail::Literal>, bool) {
    match (cbox.lower.finite(), cbox.upper.finite()) {
        (Some(lo), Some(hi)) => {
            let prefer_upper = match pref {
                super::PrefRule::CostEnd => {
                    obj_c < 0 || (obj_c == 0 && locks.up == 0 && locks.down > 0)
                }
                super::PrefRule::LocksThenCost => {
                    locks.up < locks.down || (locks.up == locks.down && obj_c < 0)
                }
                super::PrefRule::PullThenLocks => {
                    obj_c < 0
                        || (obj_c == 0 && (pull_v > 0 || (pull_v == 0 && locks.up < locks.down)))
                }
                super::PrefRule::LocksThenPull => {
                    locks.up < locks.down
                        || (locks.up == locks.down && (obj_c < 0 || (obj_c == 0 && pull_v > 0)))
                }
            };
            if prefer_upper {
                (domain::Side::Lower, hi, None, true)
            } else {
                (domain::Side::Upper, lo, None, true)
            }
        }
        (Some(lo), None) => {
            let target = if lo <= 0 && (obj_c >= 0 || locks.down <= locks.up) {
                0
            } else {
                lo
            };
            if target == lo {
                (domain::Side::Upper, lo, None, true)
            } else {
                (
                    domain::Side::Upper,
                    target,
                    Some(trail::Literal::lower(col_id, target)),
                    false,
                )
            }
        }
        (None, Some(hi)) => {
            let target = if hi >= 0 && (obj_c <= 0 || locks.up <= locks.down) {
                0
            } else {
                hi
            };
            if target == hi {
                (domain::Side::Lower, hi, None, true)
            } else {
                (
                    domain::Side::Lower,
                    target,
                    Some(trail::Literal::upper(col_id, target)),
                    false,
                )
            }
        }
        (None, None) => (
            domain::Side::Upper,
            0,
            Some(trail::Literal::lower(col_id, 0)),
            false,
        ),
    }
}

pub(super) fn complement_literal(
    col: problem::column::Id,
    tried_side: domain::Side,
    tried_val: i64,
) -> Option<trail::Literal> {
    match tried_side {
        domain::Side::Lower => tried_val
            .checked_sub(1)
            .map(|v| trail::Literal::upper(col, v)),
        domain::Side::Upper => tried_val
            .checked_add(1)
            .map(|v| trail::Literal::lower(col, v)),
    }
}

pub(super) struct PropStepCtx<'a> {
    pub(super) cur_trail: &'a mut trail::Trail,
    pub(super) prop: &'a mut propagation::Propagation,
    pub(super) st: &'a structure::Structure,
    pub(super) level_id: problem::objective::LevelId,
    pub(super) prop_budget_sub_ticks: u64,
    pub(super) prop_spent_sub_ticks: &'a mut u64,
    pub(super) clock: &'a mut clock::DetClock,
}

pub(super) fn try_push_and_propagate(
    ctx: &mut PropStepCtx<'_>,
    lit: trail::Literal,
    extra_lit: Option<trail::Literal>,
) -> super::PushOutcome {
    if ctx.cur_trail.push_decision(lit) == Ok(trail::TightenOutcome::Conflict) {
        return super::PushOutcome::Conflict;
    }
    if let Some(extra) = extra_lit
        && ctx.cur_trail.propagate(extra, trail::TrailReason::Decision)
            == Ok(trail::TightenOutcome::Conflict)
    {
        return super::PushOutcome::Conflict;
    }
    let rem_prop = ctx
        .prop_budget_sub_ticks
        .saturating_sub(*ctx.prop_spent_sub_ticks);
    if rem_prop == 0 {
        return super::PushOutcome::BudgetExpired;
    }
    let mut pframe = ctx.clock.push_frame_sub_ticks(rem_prop);
    let prop_out = ctx.prop.propagate(
        ctx.cur_trail,
        ctx.st,
        ctx.level_id,
        None,
        pframe.clock_mut(),
    );
    *ctx.prop_spent_sub_ticks = ctx.prop_spent_sub_ticks.saturating_add(pframe.finish());
    match prop_out {
        propagation::PropagateOutcome::Consistent { .. } => super::PushOutcome::Ok,
        propagation::PropagateOutcome::Conflict { .. } => super::PushOutcome::Conflict,
        propagation::PropagateOutcome::BudgetExpired { .. } => super::PushOutcome::BudgetExpired,
    }
}

/// Per-column stamps of the last [`count_new_fixes`] call that counted the column.
pub(super) struct FixCounter {
    pub(super) stamp: Vec<u64>,
    pub(super) generation: u64,
}

/// Counts the ranked columns fixed by trail entries from `from_len` on, charging one Scan op
/// per entry. A column tightened there was open before, so stamps only drop duplicates.
pub(super) fn count_new_fixes(
    cur_trail: &trail::Trail,
    from_len: usize,
    pos_of_col: &[usize],
    counter: &mut FixCounter,
    clock: &mut clock::DetClock,
) -> usize {
    counter.generation = counter.generation.saturating_add(1);
    let generation = counter.generation;
    let entries = cur_trail.entries().get(from_len..).unwrap_or(&[]);
    let mut fixed = 0_usize;
    for entry in entries {
        let slot = entry.column.slot();
        let ranked = pos_of_col.get(slot).is_some_and(|&p| p != usize::MAX);
        let Some(mark) = counter.stamp.get_mut(slot) else {
            continue;
        };
        if !ranked || *mark == generation {
            continue;
        }
        if cur_trail
            .box_of(entry.column)
            .is_some_and(|b| b.fixed_value().is_some())
        {
            *mark = generation;
            fixed = fixed.saturating_add(1);
        }
    }
    clock.record(clock::CounterFamily::Scan, usize_ops(entries.len()));

    fixed
}

/// Returns `true` when finishing the order at its observed cost per fixed integer cannot fit
/// `budget`: `spent * free > budget * fixed`, with `fixed` the deepest fixed count so far.
pub(super) fn projected_overrun(spent: u64, fixed: usize, free: usize, budget: u64) -> bool {
    u128::from(spent).saturating_mul(usize_u128(free))
        > u128::from(budget).saturating_mul(usize_u128(fixed))
}

pub(super) fn usize_ops(count: usize) -> u64 {
    u64::try_from(count).unwrap_or(u64::MAX)
}

pub(super) fn usize_u128(count: usize) -> u128 {
    u128::try_from(count).unwrap_or(u128::MAX)
}

/// Work budget of one fixing order: one priced pass, capped by the remaining job budget.
pub(super) fn order_budget_cap(order_rem: Option<u64>, pass_cost: u64) -> u64 {
    order_rem.map_or(pass_cost, |rem| rem.min(pass_cost)).max(1)
}
