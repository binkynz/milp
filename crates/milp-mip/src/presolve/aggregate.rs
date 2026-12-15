//! Equality pivot aggregation, doubleton box projection, and policy bounds.
//!
//! Provides `PassGate`-gated multi-round net-fill equality substitution
//! (`substitute_equalities_with_policy`) bounded by pivot dynamism, cumulative
//! net-fill limits, objective divisibility, cached row summaries, and
//! [`clock::DetClock`], alongside exact doubleton box projection.
//!
//! # References
//!
//! - Tobias Achterberg, Robert E. Bixby, Zonghao Gu, Edward Rothberg, and Dieter
//!   Weninger (2020). Presolve reductions in mixed integer programming. INFORMS
//!   Journal on Computing 32(2):473-506.
//! - Harry M. Markowitz (1957). The elimination form of the inverse and its
//!   application to linear programming. Management Science 3(3):255-269.

use milp_core::{clock, domain, problem, space};

use super::{math, record, reduce, working};
use crate::policy;

struct RoundSweepCtx<'a> {
    max_cum_fill: i128,
    cum_net_fill: i128,
    max_dynamism: policy::PositiveU64,
    degrees: &'a mut reduce::LiveDegreeMemo,
    row_span_cache: &'a mut Vec<Option<Option<math::Span>>>,
}

enum RoundPivotChoice {
    Implied(working::Formula, i128),
    SingletonBound(working::Formula),
    Doubleton(working::Formula),
}

struct RowSummary {
    row_span: Option<math::Span>,
    max_abs1: u128,
    max_abs1_count: usize,
    max_abs2: u128,
    non_int_count: usize,
    first_non_int_slot: Option<u32>,
    prefix_gcd: Vec<u128>,
    suffix_gcd: Vec<u128>,
}

/// Runs deterministic `PassGate`-gated multi-round net-fill equality substitution with dynamism and fill policy bounds.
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
    let mut row_span_cache = vec![None; ws.rows.len()];
    let mut ctx = RoundSweepCtx {
        max_cum_fill,
        cum_net_fill: 0,
        max_dynamism,
        degrees: &mut degrees,
        row_span_cache: &mut row_span_cache,
    };

    for r_idx in 0..ws.rows.len() {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            return Ok(progress);
        }
        let Some(row_ref) = ws.rows.get(r_idx) else {
            continue;
        };
        if !row_ref.live
            || row_ref.guard == working::Guard::Protected
            || row_ref.shadow_of_indicator.is_some()
            || row_ref.terms.len() < 2
        {
            continue;
        }
        let (Some(lo), Some(hi)) = (row_ref.lower, row_ref.upper) else {
            continue;
        };
        if lo != hi {
            continue;
        }
        let terms = row_ref.terms.clone();
        let orig_id = row_ref.orig_id;
        clock.record(
            clock::CounterFamily::Scan,
            u64::try_from(terms.len()).unwrap_or(u64::MAX),
        );

        let Some(choice) =
            select_pivot_candidate_with_policy(ws, r_idx, &terms, lo, &mut ctx, cancel, clock)
        else {
            continue;
        };
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            return Ok(progress);
        }

        let mut rewritten_rows = Vec::new();
        let applied = match choice {
            RoundPivotChoice::Implied(formula, net_fill) => {
                let ok = reduce::apply_formula_substitution_tracking(
                    ws,
                    r_idx,
                    orig_id,
                    formula,
                    reduce::SubstitutionRecordKind::Equality,
                    &mut rewritten_rows,
                    clock,
                )?;
                if ok {
                    ctx.cum_net_fill = ctx.cum_net_fill.saturating_add(net_fill);
                }
                ok
            }
            RoundPivotChoice::SingletonBound(formula) => {
                let ok = reduce::apply_singleton_bound_substitution(
                    ws, r_idx, orig_id, &terms, lo, formula, clock,
                )?;
                if ok {
                    rewritten_rows.push(r_idx);
                }
                ok
            }
            RoundPivotChoice::Doubleton(formula) => {
                let outcome = apply_doubleton_substitution(
                    ws,
                    r_idx,
                    orig_id,
                    &formula,
                    &mut rewritten_rows,
                    clock,
                )?;
                if matches!(outcome.bound_projection, BoundProjectionStatus::Updated) {
                    progress = true;
                    if let Some(inc) = ws.row_inc.get(outcome.q_slot as usize) {
                        invalidate_span_cache(ctx.row_span_cache, inc);
                    }
                }
                matches!(outcome.substitution, SubstitutionStatus::Applied)
            }
        };
        if applied {
            progress = true;
            ctx.degrees.invalidate();
            if let Some(slot) = ctx.row_span_cache.get_mut(r_idx) {
                *slot = None;
            }
            invalidate_span_cache(ctx.row_span_cache, &rewritten_rows);
        }
    }

    if !clock::CancelToken::any_cancelled(cancel) && !clock.is_frame_expired() {
        progress |= reduce::fold_continuous_inequalities(ws, acceptance, cancel, clock)?;
    }

    Ok(progress)
}

fn invalidate_span_cache(cache: &mut [Option<Option<math::Span>>], rows: &[usize]) {
    for &r_idx in rows {
        if let Some(slot) = cache.get_mut(r_idx) {
            *slot = None;
        }
    }
}

fn summarize_row(ws: &working::Working, terms: &[(u32, i64)]) -> RowSummary {
    let len = terms.len();
    let row_span = math::Span::over(terms, &ws.boxes, &ws.opens);

    let mut max_abs1 = 0_u128;
    let mut max_abs1_count = 0_usize;
    let mut max_abs2 = 0_u128;
    let mut non_int_count = 0_usize;
    let mut first_non_int_slot: Option<u32> = None;

    let mut prefix_gcd = vec![0_u128; len];
    let mut acc_pre = 0_u128;
    for (pos, &(slot, c)) in terms.iter().enumerate() {
        if let Some(out) = prefix_gcd.get_mut(pos) {
            *out = acc_pre;
        }
        if c != 0 {
            let abs_c = u128::from(c.unsigned_abs());
            acc_pre = math::RowMath::gcd_u128(acc_pre, abs_c);
            if abs_c > max_abs1 {
                max_abs2 = max_abs1;
                max_abs1 = abs_c;
                max_abs1_count = 1;
            } else if abs_c == max_abs1 {
                max_abs1_count = max_abs1_count.saturating_add(1);
            } else if abs_c > max_abs2 {
                max_abs2 = abs_c;
            }
            if ws
                .kinds
                .get(slot as usize)
                .copied()
                .is_some_and(|k| !matches!(k, problem::column::Integrality::Integer))
            {
                non_int_count = non_int_count.saturating_add(1);
                if first_non_int_slot.is_none() {
                    first_non_int_slot = Some(slot);
                }
            }
        }
    }

    let mut suffix_gcd = vec![0_u128; len];
    let mut acc_suf = 0_u128;
    for (pos, &(_, c)) in terms.iter().enumerate().rev() {
        if let Some(out) = suffix_gcd.get_mut(pos) {
            *out = acc_suf;
        }
        if c != 0 {
            acc_suf = math::RowMath::gcd_u128(acc_suf, u128::from(c.unsigned_abs()));
        }
    }

    RowSummary {
        row_span,
        max_abs1,
        max_abs1_count,
        max_abs2,
        non_int_count,
        first_non_int_slot,
        prefix_gcd,
        suffix_gcd,
    }
}

fn passes_dynamism_fast(summary: &RowSummary, a_k: i64, max_dynamism: policy::PositiveU64) -> bool {
    let piv_abs = u128::from(a_k.unsigned_abs());
    if piv_abs == 0 {
        return false;
    }
    let max_other = if piv_abs == summary.max_abs1 && summary.max_abs1_count == 1 {
        summary.max_abs2
    } else {
        summary.max_abs1
    };
    max_other <= piv_abs.saturating_mul(u128::from(max_dynamism.get()))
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
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Option<RoundPivotChoice> {
    let summary = summarize_row(ws, terms);
    if ctx.row_span_cache.len() <= pivot_row_idx {
        ctx.row_span_cache.resize(ws.rows.len(), None);
    }
    if let Some(span_slot) = ctx.row_span_cache.get_mut(pivot_row_idx) {
        *span_slot = Some(summary.row_span);
    }

    let mut best_implied: Option<(bool, i64, usize, i128, working::Formula)> = None;
    let mut best_singleton: Option<(bool, i64, working::Formula)> = None;
    let mut best_doubleton: Option<(bool, i64, usize, working::Formula)> = None;
    let is_doubleton_row = terms.len() == 2;

    for (pos, &(slot, a_k)) in terms.iter().enumerate() {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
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
        let (Some(&bounds), Some(&open), Some(kind)) =
            (ws.boxes.get(idx), ws.opens.get(idx), ws.kinds.get(idx))
        else {
            continue;
        };
        let is_int = matches!(kind, problem::column::Integrality::Integer);
        let rest_all_int = summary.non_int_count == 0
            || (summary.non_int_count == 1 && summary.first_non_int_slot == Some(slot));
        if is_int && !rest_all_int {
            continue;
        }
        if !passes_dynamism_fast(&summary, a_k, ctx.max_dynamism) {
            continue;
        }

        let (Some(&pre_g), Some(&suf_g)) =
            (summary.prefix_gcd.get(pos), summary.suffix_gcd.get(pos))
        else {
            continue;
        };
        let denom_abs = u128::from(a_k.unsigned_abs());
        let Some(rhs_num) = (if a_k > 0 {
            Some(rhs_eq)
        } else {
            rhs_eq.checked_neg()
        }) else {
            continue;
        };
        let g = math::RowMath::gcd_u128(
            math::RowMath::gcd_u128(denom_abs, rhs_num.unsigned_abs()),
            math::RowMath::gcd_u128(pre_g, suf_g),
        );
        if g == 0 {
            continue;
        }
        let Ok(denom) = i64::try_from(denom_abs / g) else {
            continue;
        };
        if denom < 1 || (denom > 1 && (is_int || denom > reduce::MAX_PIVOT_DENOM)) {
            continue;
        }
        if !objective_divisible(ws, slot, denom) {
            continue;
        }

        let inc_len = ws.row_inc.get(idx).map_or(0, Vec::len);
        clock.record(
            clock::CounterFamily::Detection,
            u64::try_from(inc_len.div_ceil(8).max(1)).unwrap_or(1),
        );
        let deg = ctx.degrees.degree(ws, idx, slot);
        if deg == 0 {
            continue;
        }

        let scaled = denom > 1;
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

        let imp_key = (scaled, denom, deg, slot);
        if fill_ok
            && best_implied
                .as_ref()
                .is_none_or(|b| (b.0, b.1, b.2, b.4.column) > imp_key)
        {
            let (lo_piv, hi_piv) = summary
                .row_span
                .and_then(|sp| sp.without_term(a_k, bounds, open))
                .map_or((false, false), |rest_sp| {
                    reduce::pivot_implied_free_sides_from_rest_span(
                        bounds,
                        open,
                        a_k,
                        rhs_eq,
                        rest_sp,
                        if is_int && rest_all_int {
                            reduce::PivotRowIntegrality::AllInteger
                        } else {
                            reduce::PivotRowIntegrality::HasContinuous
                        },
                    )
                });
            if ((lo_piv && hi_piv)
                || reduce::has_incident_witnesses(
                    ws,
                    pivot_row_idx,
                    slot,
                    (lo_piv, hi_piv),
                    ctx.row_span_cache,
                    cancel,
                    clock,
                ))
                && let Some(formula) = reduce::build_formula(ws, slot, a_k, rhs_eq, terms, *kind)
            {
                best_implied = Some((scaled, formula.denom, deg, net_fill, formula));
                continue;
            }
        }

        if best_implied.is_none()
            && deg == 1
            && reduce::is_zero_cost(ws, slot)
            && best_singleton
                .as_ref()
                .is_none_or(|b| (b.0, b.1, b.2.column) > (scaled, denom, slot))
            && let Some(formula) = reduce::build_formula(ws, slot, a_k, rhs_eq, terms, *kind)
        {
            best_singleton = Some((scaled, formula.denom, formula));
            continue;
        }

        if best_implied.is_none()
            && best_singleton.is_none()
            && is_doubleton_row
            && fill_ok
            && best_doubleton
                .as_ref()
                .is_none_or(|b| (b.0, b.1, b.2, b.3.column) > (scaled, denom, deg, slot))
            && let Some(formula) = reduce::build_formula(ws, slot, a_k, rhs_eq, terms, *kind)
            && doubleton_box_projection(ws, &formula).is_some()
        {
            best_doubleton = Some((scaled, formula.denom, deg, formula));
        }
    }

    best_implied
        .map(|(_, _, _, fill, f)| RoundPivotChoice::Implied(f, fill))
        .or_else(|| best_singleton.map(|(_, _, f)| RoundPivotChoice::SingletonBound(f)))
        .or_else(|| best_doubleton.map(|(_, _, _, f)| RoundPivotChoice::Doubleton(f)))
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
        (
            !o_p.lower_open,
            b_p.lower(),
            if coeff_q > 0 {
                domain::Side::Lower
            } else {
                domain::Side::Upper
            },
        ),
        (
            !o_p.upper_open,
            b_p.upper(),
            if coeff_q > 0 {
                domain::Side::Upper
            } else {
                domain::Side::Lower
            },
        ),
    ];
    for (bounded, p_bound, side) in bound_checks {
        if !bounded {
            continue;
        }
        let num = denom_i
            .checked_mul(i128::from(p_bound))?
            .checked_sub(rhs_i)?;
        if !q_is_int && num % coeff_q_i != 0 {
            return None;
        }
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

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum SubstitutionStatus {
    NotApplied,
    Applied,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum BoundProjectionStatus {
    Unchanged,
    Updated,
}

pub(super) struct DoubletonOutcome {
    pub(super) substitution: SubstitutionStatus,
    pub(super) bound_projection: BoundProjectionStatus,
    pub(super) q_slot: u32,
}

fn projection_conflicts_with_box(
    ws: &working::Working,
    q_slot: u32,
    q_lo: Option<i64>,
    q_hi: Option<i64>,
) -> bool {
    if let (Some(lo), Some(hi)) = (q_lo, q_hi)
        && lo > hi
    {
        return true;
    }
    let q_idx = q_slot as usize;
    let (Some(&b_q), Some(&o_q)) = (ws.boxes.get(q_idx), ws.opens.get(q_idx)) else {
        return false;
    };
    if let Some(lo) = q_lo
        && !o_q.upper_open
        && lo > b_q.upper()
    {
        return true;
    }
    if let Some(hi) = q_hi
        && !o_q.lower_open
        && hi < b_q.lower()
    {
        return true;
    }
    false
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
            substitution: SubstitutionStatus::NotApplied,
            bound_projection: BoundProjectionStatus::Unchanged,
            q_slot: 0,
        });
    };

    // If the projected box immediately conflicts with the companion column's box,
    // fail before substituting the pivot row so the contradiction stays clean.
    let applied = if projection_conflicts_with_box(ws, q_slot, q_lo, q_hi) {
        false
    } else {
        // Substitute using the pre-tightening formula first so any companion fixing
        // appears after `Substituted`/`ScaledSubstituted` in the replay log.
        reduce::apply_formula_substitution_tracking(
            ws,
            pivot_row_idx,
            pivot_row_id,
            formula.clone(),
            reduce::SubstitutionRecordKind::Equality,
            rewritten_rows,
            clock,
        )?
    };

    let mut bound_projection = BoundProjectionStatus::Unchanged;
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
            working::BoundUpdate::Updated => bound_projection = BoundProjectionStatus::Updated,
            working::BoundUpdate::Unchanged => {}
        }
    }

    Ok(DoubletonOutcome {
        substitution: if applied {
            SubstitutionStatus::Applied
        } else {
            SubstitutionStatus::NotApplied
        },
        bound_projection,
        q_slot,
    })
}
