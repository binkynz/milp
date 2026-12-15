//! Equality pivot aggregation, doubleton box projection, and policy bounds.
//!
//! Provides Round-0 single-pass equality substitution (`substitute_equalities_with_policy`)
//! bounded by pivot dynamism, cumulative net-fill limits, and [`clock::DetClock`],
//! alongside exact doubleton box projection and re-exported Markowitz min-fill heap
//! aggregation (`substitute_equalities_min_fill`).
//!
//! # References
//!
//! - Tobias Achterberg, Robert E. Bixby, Zonghao Gu, Edward Rothberg, and Dieter
//!   Weninger (2020). Presolve reductions in mixed integer programming. INFORMS
//!   Journal on Computing 32(2):473-506.
//! - Harry M. Markowitz (1957). The elimination form of the inverse and its
//!   application to linear programming. Management Science 3(3):255-269.

use milp_core::{clock, domain, problem, space};

pub use super::aggregate_heap::substitute_equalities_min_fill;
use super::{math, record, reduce, working};
use crate::policy;

struct RoundSweepCtx<'a> {
    max_cum_fill: i128,
    cum_net_fill: i128,
    max_dynamism: policy::PositiveU64,
    degrees: &'a mut reduce::LiveDegreeMemo,
}

enum RoundPivotChoice {
    Implied(working::Formula, i128),
    SingletonBound(working::Formula),
    Doubleton(working::Formula),
}

/// Runs deterministic Round-0 single-pass equality substitution with dynamism and fill policy bounds.
pub fn substitute_equalities_with_policy(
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
    let initial_nnz = i128::try_from(ws.total_live_nnz()).unwrap_or(i128::MAX);
    let max_cum_fill = initial_nnz.saturating_mul(i128::from(fill_per_mille.get())) / 1_000;
    let mut progress = false;
    let mut degrees = reduce::LiveDegreeMemo::new(ws.boxes.len());
    let mut ctx = RoundSweepCtx {
        max_cum_fill,
        cum_net_fill: 0,
        max_dynamism,
        degrees: &mut degrees,
    };

    for r_idx in 0..ws.rows.len() {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            return Ok(progress);
        }
        let Some(row) = ws.rows.get(r_idx).cloned() else {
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
        clock.record(
            clock::CounterFamily::Scan,
            u64::try_from(row.terms.len()).unwrap_or(u64::MAX),
        );

        let Some(choice) =
            select_pivot_candidate_with_policy(ws, r_idx, &row.terms, lo, &mut ctx, clock)
        else {
            continue;
        };
        ctx.degrees.invalidate();
        let applied = match choice {
            RoundPivotChoice::Implied(formula, net_fill) => {
                let ok = reduce::apply_formula_substitution(
                    ws,
                    r_idx,
                    row.orig_id,
                    formula,
                    reduce::SubstitutionRecordKind::Equality,
                    clock,
                )?;
                if ok {
                    ctx.cum_net_fill = ctx.cum_net_fill.saturating_add(net_fill);
                }
                ok
            }
            RoundPivotChoice::SingletonBound(formula) => {
                reduce::apply_singleton_bound_substitution(
                    ws,
                    r_idx,
                    row.orig_id,
                    &row.terms,
                    lo,
                    formula,
                    clock,
                )?
            }
            RoundPivotChoice::Doubleton(formula) => {
                let mut ignored = Vec::new();
                let outcome = apply_doubleton_substitution(
                    ws,
                    r_idx,
                    row.orig_id,
                    &formula,
                    &mut ignored,
                    clock,
                )?;
                if outcome.bound_updated {
                    progress = true;
                }
                outcome.applied
            }
        };
        if applied {
            progress = true;
        }
    }

    if !clock::CancelToken::any_cancelled(cancel) && !clock.is_frame_expired() {
        progress |= reduce::fold_continuous_inequalities(ws, acceptance, cancel, clock)?;
    }

    Ok(progress)
}

fn passes_dynamism_terms(
    terms: &[(u32, i64)],
    a_k: i64,
    max_dynamism: policy::PositiveU64,
) -> bool {
    let piv_abs = u128::from(a_k.unsigned_abs());
    if piv_abs == 0 {
        return false;
    }
    let limit = piv_abs.saturating_mul(u128::from(max_dynamism.get()));
    let mut skipped_one = false;
    for &(_, c) in terms {
        if c == 0 {
            continue;
        }
        let abs_c = u128::from(c.unsigned_abs());
        if abs_c == piv_abs && !skipped_one {
            skipped_one = true;
            continue;
        }
        if abs_c > limit {
            return false;
        }
    }
    true
}

pub(super) fn pivot_net_fill(row_len: usize, deg: usize) -> i128 {
    let added = i128::try_from(
        row_len
            .saturating_sub(1)
            .saturating_mul(deg.saturating_sub(1)),
    )
    .unwrap_or(i128::MAX);
    let removed =
        i128::try_from(row_len.saturating_add(deg.saturating_sub(1))).unwrap_or(i128::MAX);
    added.saturating_sub(removed)
}

fn select_pivot_candidate_with_policy(
    ws: &working::Working,
    pivot_row_idx: usize,
    terms: &[(u32, i64)],
    rhs_eq: i128,
    ctx: &mut RoundSweepCtx<'_>,
    clock: &mut clock::DetClock,
) -> Option<RoundPivotChoice> {
    let mut best_implied: Option<(bool, i64, usize, i128, working::Formula)> = None;
    let mut best_singleton: Option<(bool, i64, working::Formula)> = None;
    let mut best_doubleton: Option<(bool, i64, usize, working::Formula)> = None;
    let is_doubleton_row = terms.len() == 2;

    for &(slot, a_k) in terms {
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
        if !passes_dynamism_terms(terms, a_k, ctx.max_dynamism) {
            continue;
        }
        let Some(kind) = ws.kinds.get(idx).copied() else {
            continue;
        };
        let is_int = matches!(kind, problem::column::Integrality::Integer);
        let inc_len = ws.row_inc.get(idx).map_or(0, Vec::len);
        clock.record(
            clock::CounterFamily::Detection,
            u64::try_from(inc_len.div_ceil(8).max(1)).unwrap_or(1),
        );
        let deg = ctx.degrees.degree(ws, idx, slot);
        if deg == 0 {
            continue;
        }

        let max_fill = if a_k.unsigned_abs() == 1 {
            reduce::MAX_SUBSTITUTE_FILL
        } else {
            reduce::MAX_SCALED_SUBSTITUTE_FILL
        };
        let net_fill = pivot_net_fill(terms.len(), deg);
        let fill_ok = net_fill <= 0
            || (ctx.max_cum_fill > 0
                && net_fill <= max_fill
                && ctx.cum_net_fill.saturating_add(net_fill) <= ctx.max_cum_fill);
        if fill_ok
            && let Some(formula) = reduce::build_formula(ws, slot, a_k, rhs_eq, terms, is_int)
        {
            clock.record(
                clock::CounterFamily::Detection,
                u64::try_from(inc_len.div_ceil(8).max(1)).unwrap_or(1),
            );
            if reduce::pivot_implied_free(ws, slot, a_k, rhs_eq, terms, is_int)
                || is_implied_free_with_incident_witnesses(ws, pivot_row_idx, &formula, idx)
            {
                let scaled = formula.denom > 1;
                let key = (scaled, formula.denom, deg, slot);
                if best_implied
                    .as_ref()
                    .is_none_or(|b| (b.0, b.1, b.2, b.4.column) > key)
                {
                    best_implied = Some((scaled, formula.denom, deg, net_fill, formula));
                }
                continue;
            }
            if best_implied.is_none()
                && best_singleton.is_none()
                && is_doubleton_row
                && doubleton_box_projection(ws, &formula).is_some()
            {
                let scaled = formula.denom > 1;
                let key = (scaled, formula.denom, deg, slot);
                if best_doubleton
                    .as_ref()
                    .is_none_or(|b| (b.0, b.1, b.2, b.3.column) > key)
                {
                    best_doubleton = Some((scaled, formula.denom, deg, formula));
                }
            }
        }

        if best_implied.is_none()
            && deg == 1
            && reduce::is_zero_cost(ws, slot)
            && let Some(formula) = reduce::build_formula(ws, slot, a_k, rhs_eq, terms, is_int)
        {
            let scaled = formula.denom > 1;
            let key = (scaled, formula.denom, slot);
            if best_singleton
                .as_ref()
                .is_none_or(|b| (b.0, b.1, b.2.column) > key)
            {
                best_singleton = Some((scaled, formula.denom, formula));
            }
        }
    }

    best_implied
        .map(|(_, _, _, fill, f)| RoundPivotChoice::Implied(f, fill))
        .or_else(|| best_singleton.map(|(_, _, f)| RoundPivotChoice::SingletonBound(f)))
        .or_else(|| best_doubleton.map(|(_, _, _, f)| RoundPivotChoice::Doubleton(f)))
}

fn is_implied_free_with_incident_witnesses(
    ws: &working::Working,
    pivot_row_idx: usize,
    formula: &working::Formula,
    col_idx: usize,
) -> bool {
    let (Some(&bounds), Some(&open)) = (ws.boxes.get(col_idx), ws.opens.get(col_idx)) else {
        return false;
    };
    if reduce::is_implied_free_with_witness(ws, formula, bounds, open, None) {
        return true;
    }

    ws.row_inc.get(col_idx).is_some_and(|inc| {
        inc.iter().any(|&w_idx| {
            w_idx != pivot_row_idx
                && ws.rows.get(w_idx).is_some_and(|row| {
                    reduce::is_implied_free_with_witness(ws, formula, bounds, open, Some(row))
                })
        })
    })
}

/// Projects box bounds `[l_p, u_p]` of doubleton pivot `x_p = (rhs + coeff_q * x_q) / denom`
/// cleanly onto exact bounds for surviving variable `x_q`.
pub(super) fn doubleton_box_projection(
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
    let bound_checks = [
        (!o_p.lower_open, b_p.lower(), coeff_q > 0),
        (!o_p.upper_open, b_p.upper(), coeff_q <= 0),
    ];
    for (bounded, p_bound, is_lower_for_q) in bound_checks {
        if !bounded {
            continue;
        }
        let num = denom_i
            .checked_mul(i128::from(p_bound))?
            .checked_sub(rhs_i)?;
        if !q_is_int && num % coeff_q_i != 0 {
            return None;
        }
        let side = if is_lower_for_q {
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

    Some((q_slot, q_lo, q_hi))
}

pub(super) struct DoubletonOutcome {
    pub(super) applied: bool,
    pub(super) bound_updated: bool,
    pub(super) q_slot: u32,
}

pub(super) fn apply_doubleton_substitution(
    ws: &mut working::Working,
    pivot_row_idx: usize,
    pivot_row_id: Option<problem::constraint::Id>,
    formula: &working::Formula,
    rewritten_rows: &mut Vec<usize>,
    clock: &mut clock::DetClock,
) -> Result<DoubletonOutcome, record::Contradiction> {
    let Some((q_slot, q_lo, q_hi)) = doubleton_box_projection(ws, formula) else {
        return Ok(DoubletonOutcome {
            applied: false,
            bound_updated: false,
            q_slot: 0,
        });
    };

    let mut bound_updated = false;
    for (side, val_opt) in [(domain::Side::Lower, q_lo), (domain::Side::Upper, q_hi)] {
        let Some(val) = val_opt else {
            continue;
        };
        match ws.tighten_bound(q_slot, side, val, record::Fixing::Activity, pivot_row_id) {
            working::BoundUpdate::Infeasible => {
                return Err(ws
                    .contradiction
                    .clone()
                    .unwrap_or(record::Contradiction::Column {
                        column: problem::column::Id::new(q_slot),
                        row: pivot_row_id,
                    }));
            }
            working::BoundUpdate::Updated => bound_updated = true,
            working::BoundUpdate::Unchanged => {}
        }
    }

    let applied = reduce::apply_formula_substitution_tracking(
        ws,
        pivot_row_idx,
        pivot_row_id,
        formula.clone(),
        reduce::SubstitutionRecordKind::Equality,
        rewritten_rows,
        clock,
    )?;

    Ok(DoubletonOutcome {
        applied,
        bound_updated,
        q_slot,
    })
}
