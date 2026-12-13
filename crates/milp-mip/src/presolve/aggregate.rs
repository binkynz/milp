//! Dedicated Markowitz min-fill multi-term equality aggregator.
//!
//! Prioritizes zero-fill and negative-fill substitutions (implied-free pivots,
//! doubleton box projections, and degree-1 bound substitutions) before bounded
//! positive-fill Markowitz pivots, maintaining dynamic neighbor re-scoring in a
//! deterministic [`BTreeSet`] min-heap under cumulative net-fill, coefficient
//! dynamism, objective divisibility, and [`clock::DetClock`] budgets.
//!
//! # References
//!
//! - Tobias Achterberg, Robert E. Bixby, Zonghao Gu, Edward Rothberg, and Dieter
//!   Weninger (2020). Presolve reductions in mixed integer programming. INFORMS
//!   Journal on Computing 32(2):473-506.
//! - Harry M. Markowitz (1957). The elimination form of the inverse and its
//!   application to linear programming. Management Science 3(3):255-269.

use std::collections::BTreeSet;

use milp_core::{clock, domain, problem, space};

use super::{math, record, reduce, working};
use crate::policy;

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum AggregateTier {
    Implied = 0,
    Doubleton = 1,
    Singleton = 2,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct AggregateHeapKey {
    positive_fill: bool,
    tier: AggregateTier,
    net_fill: i128,
    scaled: bool,
    denom: i64,
    row_len: usize,
    row_idx: usize,
    col_slot: u32,
}

#[derive(Clone)]
struct AggregateEntry {
    key: AggregateHeapKey,
    formula: working::Formula,
}

/// Runs deterministic Markowitz min-fill multi-term equality aggregation over `ws`.
///
/// Honors `Acceptance::Refusing`, `Guard::Protected`, indicator/cardinality safety,
/// `fill_per_mille` cumulative net-fill limit, `max_dynamism` pivot stability cap,
/// exact objective divisibility, and continuous [`clock::DetClock`] metering.
pub fn substitute_equalities_min_fill(
    ws: &mut working::Working,
    acceptance: space::Acceptance,
    fill_per_mille: policy::PerMille,
    max_dynamism: policy::PositiveU64,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<bool, record::Contradiction> {
    if matches!(acceptance, space::Acceptance::Refusing) {
        return Ok(false);
    }
    if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
        return Ok(false);
    }

    let initial_nnz = i128::try_from(ws.total_live_nnz()).unwrap_or(i128::MAX);
    let max_cum_fill = initial_nnz.saturating_mul(i128::from(fill_per_mille.get())) / 1_000;

    let mut progress = false;
    let mut cum_net_fill = 0_i128;
    let mut degrees = reduce::LiveDegreeMemo::new(ws.boxes.len());
    let num_rows = ws.rows.len();
    let mut best_for_row: Vec<Option<AggregateHeapKey>> = vec![None; num_rows];
    let mut heap: BTreeSet<AggregateHeapKey> = BTreeSet::new();

    for r_idx in 0..num_rows {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            return Ok(progress);
        }
        if let Some(key) = score_equality_row(ws, r_idx, max_dynamism, &mut degrees, clock) {
            if let Some(slot) = best_for_row.get_mut(r_idx) {
                *slot = Some(key);
            }
            heap.insert(key);
        }
    }

    while let Some(key) = heap.pop_first() {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            return Ok(progress);
        }
        if best_for_row.get(key.row_idx).copied().flatten() != Some(key) {
            continue;
        }
        if let Some(slot) = best_for_row.get_mut(key.row_idx) {
            *slot = None;
        }
        if key.net_fill > 0 && cum_net_fill.saturating_add(key.net_fill) > max_cum_fill {
            continue;
        }

        let Some(row) = ws.rows.get(key.row_idx).cloned() else {
            continue;
        };
        if !row.live
            || row.guard == working::Guard::Protected
            || row.shadow_of_indicator.is_some()
            || row.terms.len() < 2
        {
            continue;
        }
        let (Some(lo), Some(hi)) = (row.lower, row.upper) else {
            continue;
        };
        if lo != hi {
            continue;
        }

        // Re-score this row lazily if its candidate may have gone stale since last touch.
        let Some(fresh) = score_equality_row(ws, key.row_idx, max_dynamism, &mut degrees, clock)
        else {
            continue;
        };
        if fresh != key {
            if let Some(slot) = best_for_row.get_mut(key.row_idx) {
                *slot = Some(fresh);
            }
            heap.insert(fresh);
            continue;
        }

        let Some(entry) =
            build_entry_for_row_pivot(ws, key.row_idx, &row.terms, lo, &fresh, max_dynamism)
        else {
            continue;
        };

        let nnz_before = i128::try_from(ws.total_live_nnz()).unwrap_or(0);
        let mut rewritten_rows = Vec::new();
        let applied = match entry.key.tier {
            AggregateTier::Implied => {
                if entry.key.net_fill > 0
                    && cum_net_fill.saturating_add(entry.key.net_fill) > max_cum_fill
                {
                    continue;
                }
                reduce::apply_formula_substitution_tracking(
                    ws,
                    key.row_idx,
                    row.orig_id,
                    entry.formula.clone(),
                    reduce::SubstitutionRecordKind::Equality,
                    &mut rewritten_rows,
                    clock,
                )?
            }
            AggregateTier::Doubleton => apply_doubleton_substitution(
                ws,
                key.row_idx,
                row.orig_id,
                &entry.formula,
                &mut rewritten_rows,
                clock,
            )?,
            AggregateTier::Singleton => {
                let pivot = entry.formula.column;
                let res = reduce::apply_singleton_bound_substitution(
                    ws,
                    key.row_idx,
                    row.orig_id,
                    &row.terms,
                    lo,
                    entry.formula.clone(),
                    clock,
                )?;
                if res {
                    rewritten_rows.push(key.row_idx);
                    if let Some(inc) = ws.row_inc.get(pivot as usize) {
                        rewritten_rows.extend(inc.iter().copied());
                    }
                }
                res
            }
        };

        if !applied {
            continue;
        }

        progress = true;
        degrees.invalidate();
        let nnz_after = i128::try_from(ws.total_live_nnz()).unwrap_or(0);
        cum_net_fill = cum_net_fill.saturating_add(nnz_after.saturating_sub(nnz_before));

        // Dynamically re-score rewritten rows and equality neighbors touching affected columns.
        let mut touched_rows: BTreeSet<usize> = BTreeSet::new();
        for r_idx in rewritten_rows {
            touched_rows.insert(r_idx);
        }
        for &(c_slot, _) in &entry.formula.terms {
            if let Some(inc) = ws.row_inc.get(c_slot as usize) {
                for &r_idx in inc {
                    touched_rows.insert(r_idx);
                }
            }
        }
        for r_idx in touched_rows {
            if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
                return Ok(progress);
            }
            if r_idx >= best_for_row.len() {
                best_for_row.resize(ws.rows.len(), None);
            }
            if let Some(old_key) = best_for_row.get_mut(r_idx).and_then(Option::take) {
                let _ = heap.remove(&old_key);
            }
            if let Some(new_key) = score_equality_row(ws, r_idx, max_dynamism, &mut degrees, clock)
            {
                if let Some(slot) = best_for_row.get_mut(r_idx) {
                    *slot = Some(new_key);
                }
                heap.insert(new_key);
            }
        }
    }

    if !clock::CancelToken::any_cancelled(cancel) && !clock.is_frame_expired() {
        progress |= reduce::fold_continuous_inequalities(ws, acceptance, cancel, clock)?;
    }

    Ok(progress)
}

fn score_equality_row(
    ws: &working::Working,
    r_idx: usize,
    max_dynamism: policy::PositiveU64,
    degrees: &mut reduce::LiveDegreeMemo,
    clock: &mut clock::DetClock,
) -> Option<AggregateHeapKey> {
    let row = ws.rows.get(r_idx)?;
    if !row.live
        || row.guard == working::Guard::Protected
        || row.shadow_of_indicator.is_some()
        || row.terms.len() < 2
    {
        return None;
    }
    let (Some(lo), Some(hi)) = (row.lower, row.upper) else {
        return None;
    };
    if lo != hi {
        return None;
    }
    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(row.terms.len().div_ceil(4).max(1)).unwrap_or(1),
    );

    let is_doubleton = row.terms.len() == 2;
    let mut best_key: Option<AggregateHeapKey> = None;

    for &(slot, a_k) in &row.terms {
        if clock.is_frame_expired() {
            break;
        }
        if a_k == 0 {
            continue;
        }
        let Ok(idx) = usize::try_from(slot) else {
            continue;
        };
        if ws.eliminated.get(idx).copied().unwrap_or(true)
            || ws.col_guards.get(idx).copied() == Some(working::Guard::Protected)
            || ws.level_cols.get(idx).copied().unwrap_or(false)
            || reduce::has_live_indicator_or_card(ws, idx)
        {
            continue;
        }
        let Some(kind) = ws.kinds.get(idx).copied() else {
            continue;
        };
        let is_int = matches!(kind, problem::column::Integrality::Integer);
        if !passes_dynamism_guard(&row.terms, slot, a_k, max_dynamism) {
            continue;
        }

        let inc_len = ws.row_inc.get(idx).map_or(0, Vec::len);
        clock.record(
            clock::CounterFamily::Detection,
            u64::try_from(inc_len.div_ceil(8).max(1)).unwrap_or(1),
        );
        let deg = degrees.degree(ws, idx, slot);
        if deg == 0 {
            continue;
        }

        let Some(formula) = reduce::build_formula(ws, slot, a_k, lo, &row.terms, is_int) else {
            continue;
        };
        if !objective_divisible(ws, slot, formula.denom) {
            continue;
        }

        let added = i128::try_from(
            row.terms
                .len()
                .saturating_sub(1)
                .saturating_mul(deg.saturating_sub(1)),
        )
        .unwrap_or(i128::MAX);
        let removed = i128::try_from(row.terms.len().saturating_add(deg.saturating_sub(1)))
            .unwrap_or(i128::MAX);
        let net_fill = added.saturating_sub(removed);

        clock.record(
            clock::CounterFamily::Detection,
            u64::try_from(inc_len.div_ceil(8).max(1)).unwrap_or(1),
        );
        let candidate_tier = if reduce::pivot_implied_free(ws, slot, a_k, lo, &row.terms, is_int)
            || reduce::is_implied_free_with_incident_witnesses(ws, r_idx, &formula, idx)
        {
            Some((AggregateTier::Implied, net_fill))
        } else if is_doubleton && doubleton_box_projection(ws, &formula).is_some() {
            Some((AggregateTier::Doubleton, net_fill))
        } else if deg == 1 && reduce::is_zero_cost(ws, slot) {
            Some((AggregateTier::Singleton, -1))
        } else {
            None
        };

        let Some((tier, eff_fill)) = candidate_tier else {
            continue;
        };

        let key = AggregateHeapKey {
            positive_fill: eff_fill > 0,
            tier,
            net_fill: eff_fill,
            scaled: formula.denom > 1,
            denom: formula.denom,
            row_len: row.terms.len(),
            row_idx: r_idx,
            col_slot: slot,
        };
        if best_key.is_none_or(|b| key < b) {
            best_key = Some(key);
        }
    }

    best_key
}

fn build_entry_for_row_pivot(
    ws: &working::Working,
    r_idx: usize,
    terms: &[(u32, i64)],
    rhs_eq: i128,
    key: &AggregateHeapKey,
    max_dynamism: policy::PositiveU64,
) -> Option<AggregateEntry> {
    let (_, a_k) = terms.iter().copied().find(|&(s, _)| s == key.col_slot)?;
    if a_k == 0 {
        return None;
    }
    let idx = usize::try_from(key.col_slot).ok()?;
    if ws.eliminated.get(idx).copied().unwrap_or(true)
        || ws.col_guards.get(idx).copied() == Some(working::Guard::Protected)
        || ws.level_cols.get(idx).copied().unwrap_or(false)
        || reduce::has_live_indicator_or_card(ws, idx)
        || !passes_dynamism_guard(terms, key.col_slot, a_k, max_dynamism)
    {
        return None;
    }
    let is_int = matches!(
        ws.kinds.get(idx).copied()?,
        problem::column::Integrality::Integer
    );
    let formula = reduce::build_formula(ws, key.col_slot, a_k, rhs_eq, terms, is_int)?;
    if !objective_divisible(ws, key.col_slot, formula.denom) {
        return None;
    }
    let valid = match key.tier {
        AggregateTier::Implied => {
            reduce::pivot_implied_free(ws, key.col_slot, a_k, rhs_eq, terms, is_int)
                || reduce::is_implied_free_with_incident_witnesses(ws, r_idx, &formula, idx)
        }
        AggregateTier::Doubleton => {
            terms.len() == 2 && doubleton_box_projection(ws, &formula).is_some()
        }
        AggregateTier::Singleton => reduce::is_zero_cost(ws, key.col_slot),
    };
    if !valid {
        return None;
    }

    Some(AggregateEntry { key: *key, formula })
}

fn passes_dynamism_guard(
    terms: &[(u32, i64)],
    pivot: u32,
    a_k: i64,
    max_dynamism: policy::PositiveU64,
) -> bool {
    let piv_abs = u128::from(a_k.unsigned_abs());
    if piv_abs == 0 {
        return false;
    }
    let limit = piv_abs.saturating_mul(u128::from(max_dynamism.get()));
    for &(s, c) in terms {
        if s != pivot && c != 0 && u128::from(c.unsigned_abs()) > limit {
            return false;
        }
    }

    true
}

fn objective_divisible(ws: &working::Working, slot: u32, denom: i64) -> bool {
    if denom <= 1 {
        return true;
    }
    let denom_i = i128::from(denom);
    ws.objectives.iter().all(|obj| {
        let c = obj.terms.get(&slot).copied().unwrap_or(0);
        c == 0 || c % denom_i == 0
    })
}

/// Projects box bounds `[l_p, u_p]` of doubleton pivot `x_p = (rhs + coeff_q * x_q) / denom`
/// cleanly onto exact bounds for surviving variable `x_q`.
fn doubleton_box_projection(
    ws: &working::Working,
    formula: &working::Formula,
) -> Option<(u32, Option<i64>, Option<i64>)> {
    if formula.terms.len() != 1 {
        return None;
    }
    let &(q_slot, coeff_q) = formula.terms.first()?;
    if coeff_q == 0 || q_slot == formula.column {
        return None;
    }
    let p_idx = usize::try_from(formula.column).ok()?;
    let q_idx = usize::try_from(q_slot).ok()?;
    let (&b_p, &o_p) = (ws.boxes.get(p_idx)?, ws.opens.get(p_idx)?);
    let q_kind = ws.kinds.get(q_idx).copied()?;
    let q_is_int = matches!(q_kind, problem::column::Integrality::Integer);

    let denom_i = i128::from(formula.denom);
    let coeff_q_i = i128::from(coeff_q);
    let rhs_i = formula.rhs;

    let mut q_lo: Option<i64> = None;
    let mut q_hi: Option<i64> = None;

    // From `denom * l_p <= rhs + coeff_q * x_q`:
    if !o_p.lower_open {
        let num = denom_i
            .checked_mul(i128::from(b_p.lower()))?
            .checked_sub(rhs_i)?;
        if !q_is_int && num % coeff_q_i != 0 {
            return None;
        }
        let side = if coeff_q > 0 {
            domain::Side::Lower
        } else {
            domain::Side::Upper
        };
        let projected = i64::try_from(math::RowMath::round_implied_div(
            num, coeff_q_i, q_kind, side,
        )?)
        .ok()?;
        match side {
            domain::Side::Lower => q_lo = Some(q_lo.map_or(projected, |cur| cur.max(projected))),
            domain::Side::Upper => q_hi = Some(q_hi.map_or(projected, |cur| cur.min(projected))),
        }
    }

    // From `denom * u_p >= rhs + coeff_q * x_q`:
    if !o_p.upper_open {
        let num = denom_i
            .checked_mul(i128::from(b_p.upper()))?
            .checked_sub(rhs_i)?;
        if !q_is_int && num % coeff_q_i != 0 {
            return None;
        }
        let side = if coeff_q > 0 {
            domain::Side::Upper
        } else {
            domain::Side::Lower
        };
        let projected = i64::try_from(math::RowMath::round_implied_div(
            num, coeff_q_i, q_kind, side,
        )?)
        .ok()?;
        match side {
            domain::Side::Lower => q_lo = Some(q_lo.map_or(projected, |cur| cur.max(projected))),
            domain::Side::Upper => q_hi = Some(q_hi.map_or(projected, |cur| cur.min(projected))),
        }
    }

    Some((q_slot, q_lo, q_hi))
}

fn apply_doubleton_substitution(
    ws: &mut working::Working,
    pivot_row_idx: usize,
    pivot_row_id: Option<problem::constraint::Id>,
    formula: &working::Formula,
    rewritten_rows: &mut Vec<usize>,
    clock: &mut clock::DetClock,
) -> Result<bool, record::Contradiction> {
    let Some((q_slot, q_lo, q_hi)) = doubleton_box_projection(ws, formula) else {
        return Ok(false);
    };

    if let Some(lo_val) = q_lo
        && matches!(
            ws.tighten_bound(
                q_slot,
                domain::Side::Lower,
                lo_val,
                record::Fixing::Activity,
                pivot_row_id,
            ),
            working::BoundUpdate::Infeasible
        )
    {
        return Err(ws
            .contradiction
            .clone()
            .unwrap_or(record::Contradiction::Column {
                column: problem::column::Id::new(q_slot),
                row: pivot_row_id,
            }));
    }
    if let Some(hi_val) = q_hi
        && matches!(
            ws.tighten_bound(
                q_slot,
                domain::Side::Upper,
                hi_val,
                record::Fixing::Activity,
                pivot_row_id,
            ),
            working::BoundUpdate::Infeasible
        )
    {
        return Err(ws
            .contradiction
            .clone()
            .unwrap_or(record::Contradiction::Column {
                column: problem::column::Id::new(q_slot),
                row: pivot_row_id,
            }));
    }

    reduce::apply_formula_substitution_tracking(
        ws,
        pivot_row_idx,
        pivot_row_id,
        formula.clone(),
        reduce::SubstitutionRecordKind::Equality,
        rewritten_rows,
        clock,
    )
}
