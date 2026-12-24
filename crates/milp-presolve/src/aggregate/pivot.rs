//! Equality row summarization and policy-bounded pivot candidate selection.

use milp_core::{clock, problem};
use milp_exact::integer;
use milp_model::policy;

use super::super::{math, reduce, working};
use super::doubleton;

struct RowSummary {
    row_span: Option<math::Span>,
    max_abs1: u128,
    max_abs1_count: usize,
    max_abs2: u128,
    non_int_count: usize,
    first_non_int_slot: Option<u32>,
}

fn summarize_row(
    ws: &working::Working,
    terms: &[(u32, i64)],
    prefix_gcd: &mut Vec<u128>,
    suffix_gcd: &mut Vec<u128>,
) -> RowSummary {
    let len = terms.len();
    let row_span = math::Span::over(terms, &ws.cols.boxes, &ws.cols.opens);

    let mut max_abs1 = 0_u128;
    let mut max_abs1_count = 0_usize;
    let mut max_abs2 = 0_u128;
    let mut non_int_count = 0_usize;
    let mut first_non_int_slot: Option<u32> = None;

    prefix_gcd.resize(len, 0);
    let mut acc_pre = 0_u128;
    for (pos, &(slot, c)) in terms.iter().enumerate() {
        if let Some(out) = prefix_gcd.get_mut(pos) {
            *out = acc_pre;
        }
        if c != 0 {
            let abs_c = u128::from(c.unsigned_abs());
            if acc_pre != 1 {
                acc_pre = if acc_pre == 0 {
                    abs_c
                } else {
                    integer::gcd_u128(acc_pre, abs_c)
                };
            }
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
                .cols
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

    suffix_gcd.resize(len, 0);
    let mut acc_suf = 0_u128;
    for (pos, &(_, c)) in terms.iter().enumerate().rev() {
        if let Some(out) = suffix_gcd.get_mut(pos) {
            *out = acc_suf;
        }
        if c != 0 && acc_suf != 1 {
            let abs_c = u128::from(c.unsigned_abs());
            acc_suf = if acc_suf == 0 {
                abs_c
            } else {
                integer::gcd_u128(acc_suf, abs_c)
            };
        }
    }

    RowSummary {
        row_span,
        max_abs1,
        max_abs1_count,
        max_abs2,
        non_int_count,
        first_non_int_slot,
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
    ws.form.objectives.iter().all(|obj| {
        let c = obj.terms.get(&slot).copied().unwrap_or(0);
        c == 0 || c % denom_i == 0
    })
}

pub(super) fn select_pivot_candidate_with_policy(
    ws: &working::Working,
    (pivot_row_idx, rhs_eq): (usize, i128),
    terms: &[(u32, i64)],
    ctx: &mut super::RoundSweepCtx<'_>,
    row_edits: &reduce::subst::edit::RowEdits,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Option<super::RoundPivotChoice> {
    let summary = summarize_row(ws, terms, ctx.prefix_gcd, ctx.suffix_gcd);
    ctx.row_spans.insert(pivot_row_idx, summary.row_span);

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
        if ws.cols.eliminated.get(idx).copied().unwrap_or(true)
            || ws.cols.col_guards.get(idx).copied() == Some(working::Guard::Protected)
            || ws.cols.level_cols.get(idx).copied().unwrap_or(false)
            || reduce::has_live_indicator_or_card(ws, idx)
        {
            continue;
        }
        let (Some(&bounds), Some(&open), Some(kind)) = (
            ws.cols.boxes.get(idx),
            ws.cols.opens.get(idx),
            ws.cols.kinds.get(idx),
        ) else {
            continue;
        };
        if open.both_bounded() && bounds.is_fixed() {
            continue;
        }
        let is_int = matches!(kind, problem::column::Integrality::Integer);
        let rest_all_int = summary.non_int_count == 0
            || (summary.non_int_count == 1 && summary.first_non_int_slot == Some(slot));
        if is_int && !rest_all_int {
            continue;
        }
        if !passes_dynamism_fast(&summary, a_k, ctx.max_dynamism) {
            continue;
        }

        let (Some(&pre_g), Some(&suf_g)) = (ctx.prefix_gcd.get(pos), ctx.suffix_gcd.get(pos))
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
        let g = if denom_abs == 1 {
            1
        } else {
            let rest_g = if pre_g == 1 || suf_g == 1 {
                1
            } else {
                integer::gcd_u128(pre_g, suf_g)
            };
            if rest_g == 1 {
                1
            } else {
                let d_rhs = integer::gcd_u128(denom_abs, rhs_num.unsigned_abs());
                if d_rhs == 1 {
                    1
                } else {
                    integer::gcd_u128(d_rhs, rest_g)
                }
            }
        };
        if g == 0 {
            continue;
        }
        let Ok(denom) = i64::try_from(denom_abs / g) else {
            continue;
        };
        if denom < 1 || (denom > 1 && (is_int || denom > reduce::subst::MAX_PIVOT_DENOM)) {
            continue;
        }
        if !objective_divisible(ws, slot, denom) {
            continue;
        }

        let inc_len = ws.inc.row_inc.get(idx).map_or(0, Vec::len);
        clock.record(
            clock::CounterFamily::Detection,
            u64::try_from(inc_len.div_ceil(8).max(1)).unwrap_or(1),
        );
        let deg = ctx.degrees.degree_with_edits(ws, row_edits, idx, slot);
        if deg == 0 {
            continue;
        }

        let scaled = denom > 1;
        let max_fill = if a_k.unsigned_abs() == 1 {
            reduce::subst::MAX_SUBSTITUTE_FILL
        } else {
            reduce::subst::MAX_SCALED_SUBSTITUTE_FILL
        };
        let net_fill = super::pivot_net_fill(terms.len(), deg);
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
                    reduce::witness::pivot_implied_free_sides_from_rest_span(
                        bounds,
                        open,
                        a_k,
                        rhs_eq,
                        rest_sp,
                        if is_int && rest_all_int {
                            reduce::witness::PivotRowIntegrality::AllInteger
                        } else {
                            reduce::witness::PivotRowIntegrality::HasContinuous
                        },
                    )
                });
            if ((lo_piv && hi_piv)
                || reduce::witness::has_incident_witnesses_with_edits(
                    &mut reduce::witness::WitnessView {
                        ws,
                        row_spans: ctx.row_spans,
                        row_edits,
                    },
                    pivot_row_idx,
                    slot,
                    (lo_piv, hi_piv),
                    cancel,
                    clock,
                ))
                && let Some(formula) =
                    reduce::subst::build_formula(ws, slot, a_k, rhs_eq, terms, *kind)
            {
                best_implied = Some((scaled, formula.denom, deg, net_fill, formula));
                continue;
            }
        }

        if best_implied.is_none()
            && deg == 1
            && reduce::subst::is_zero_cost(ws, slot)
            && best_singleton
                .as_ref()
                .is_none_or(|b| (b.0, b.1, b.2.column) > (scaled, denom, slot))
            && let Some(formula) = reduce::subst::build_formula(ws, slot, a_k, rhs_eq, terms, *kind)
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
            && let Some(formula) = reduce::subst::build_formula(ws, slot, a_k, rhs_eq, terms, *kind)
            && doubleton::doubleton_box_projection(ws, &formula).is_some()
        {
            best_doubleton = Some((scaled, formula.denom, deg, formula));
        }
    }

    best_implied
        .map(|(_, _, _, fill, f)| super::RoundPivotChoice::Implied(f, fill))
        .or_else(|| best_singleton.map(|(_, _, f)| super::RoundPivotChoice::SingletonBound(f)))
        .or_else(|| best_doubleton.map(|(_, _, _, f)| super::RoundPivotChoice::Doubleton(f)))
}
