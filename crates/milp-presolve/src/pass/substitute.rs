//! Implied-free equality substitution, inequality slack folding, and singleton bound substitution.
//!
//! # References
//!
//! - Tobias Achterberg, Robert E. Bixby, Zonghao Gu, Edward Rothberg, Dieter Weninger (2020).
//!   Presolve reductions in mixed integer programming. INFORMS Journal on Computing 32(2):473-506.

use std::sync::atomic::AtomicBool;

use milp_core::domain;
use milp_core::model::{column, row};
use milp_core::space::acceptor;

use crate::outcome;
use crate::postsolve::map;
use crate::protected;
use crate::record;
use crate::scheduler;
use crate::working;
use crate::working::{objective, row as working_row, strengthen, substitute};

const MAX_SUBSTITUTE_DEGREE: usize = 16;
const MAX_SUBSTITUTE_FILL: i64 = 12;
const MAX_SCALED_SUBSTITUTE_DEGREE: usize = 8;
const MAX_SCALED_SUBSTITUTE_FILL: i64 = 8;
const MAX_FOLD_DEGREE: usize = 2;

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct ImpliedPivotKey {
    scaled: bool,
    denom: i64,
    degree: usize,
    col_slot: u32,
}

#[derive(Clone, Copy)]
struct RowIncident {
    idx: usize,
    slot: u32,
    coeff: i64,
}

#[derive(Default)]
struct GcdScratch {
    prefix_g: Vec<u128>,
    suffix_g: Vec<u64>,
}

/// Substitutes implied-free equality pivots, degree-`<= 2` continuous inequality slacks,
/// and zero-cost column singletons out of the working matrix and objectives.
pub(crate) fn run(
    working: &mut working::Working,
    acceptance: acceptor::Acceptance,
    scheduler: &mut scheduler::PresolveScheduler<'_>,
    cancel: Option<&AtomicBool>,
) -> Result<bool, outcome::Contradiction> {
    let mut row_terms: Vec<(u32, i64)> = Vec::new();
    let mut gcd_scratch = GcdScratch::default();
    for row_idx in 0..working.matrix.rows.len() {
        if scheduler::PresolveScheduler::flag_cancelled(cancel)
            || !scheduler.record_work(1).is_running()
        {
            return Ok(false);
        }
        let Ok(row_slot) = u32::try_from(row_idx) else {
            break;
        };
        let Some(listed) = working.matrix.rows.get(row_idx) else {
            continue;
        };
        if listed.liveness() != working_row::Liveness::Live
            || listed.guard() != working_row::Guard::Open
        {
            continue;
        }
        let (Some(lo), Some(hi)) = (listed.lower(), listed.upper()) else {
            continue;
        };
        if lo != hi || listed.terms().len() < 2 {
            continue;
        }
        let row_id = row::Id::new(row_slot);
        row_terms.clear();
        row_terms.extend_from_slice(listed.terms());
        working.charge(u64::try_from(row_terms.len()).unwrap_or(u64::MAX));

        if let Some((col_slot, formula, is_singleton_bound)) =
            select_pivot(working, row_id, &row_terms, lo, &mut gcd_scratch)
        {
            let col_id = column::Id::new(col_slot);
            if is_singleton_bound {
                commit_singleton_bound(working, col_id, row_id, &row_terms, lo, formula, scheduler);
            } else {
                let (rec, max_deg, max_fill) = if formula.denom == 1 {
                    (
                        record::Record::Substituted {
                            column: col_id,
                            row: row_id,
                        },
                        MAX_SUBSTITUTE_DEGREE,
                        MAX_SUBSTITUTE_FILL,
                    )
                } else {
                    (
                        record::Record::ScaledSubstituted {
                            column: col_id,
                            row: row_id,
                            denom: formula.denom,
                        },
                        MAX_SCALED_SUBSTITUTE_DEGREE,
                        MAX_SCALED_SUBSTITUTE_FILL,
                    )
                };
                if working.commit_substitution(
                    col_id,
                    Some(row_id),
                    formula,
                    rec,
                    max_deg,
                    max_fill,
                ) {
                    scheduler.record_yield(scheduler::ReductionYield::Fix, 1);
                }
            }
        }
    }

    fold_continuous_inequalities(working, acceptance, scheduler, cancel)
}

fn select_pivot(
    working: &working::Working,
    row_id: row::Id,
    terms: &[(u32, i64)],
    rhs: i128,
    scratch: &mut GcdScratch,
) -> Option<(u32, substitute::Formula, bool)> {
    if terms.len() < 4 || !is_strictly_sorted_nonzero(terms, working.columns.kinds.len()) {
        return select_pivot_general(working, row_id, terms, rhs);
    }

    let n = terms.len();
    let coeff_limit = domain::Coefficient::LIMIT.unsigned_abs();
    let mut continuous_count = 0_usize;
    let mut max1_abs = 0_u64;
    let mut max1_idx = usize::MAX;
    let mut max2_abs = 0_u64;

    scratch.prefix_g.clear();
    scratch.prefix_g.resize(n, 0);
    let mut running_pre = rhs.unsigned_abs();
    for (idx, &(slot, a)) in terms.iter().enumerate() {
        if let Some(dst) = scratch.prefix_g.get_mut(idx) {
            *dst = running_pre;
        }
        if running_pre != 1 {
            running_pre = strengthen::RowMath::gcd_u128(running_pre, u128::from(a.unsigned_abs()));
        }
        if let Ok(col_idx) = usize::try_from(slot)
            && working.columns.kinds.get(col_idx).copied() != Some(column::Integrality::Integer)
        {
            continuous_count = continuous_count.saturating_add(1);
        }
        let abs_a = a.unsigned_abs();
        if abs_a >= max1_abs {
            max2_abs = max1_abs;
            max1_abs = abs_a;
            max1_idx = idx;
        } else if abs_a > max2_abs {
            max2_abs = abs_a;
        }
    }

    scratch.suffix_g.clear();
    scratch.suffix_g.resize(n, 0);
    let mut running_suf = 0_u64;
    for idx in (0..n).rev() {
        if let Some(dst) = scratch.suffix_g.get_mut(idx) {
            *dst = running_suf;
        }
        if running_suf != 1
            && let Some(&(_, a)) = terms.get(idx)
        {
            running_suf = strengthen::RowMath::gcd_u64(running_suf, a.unsigned_abs());
        }
    }

    let total_span = working_row::Span::over(terms, &working.columns.boxes, &working.columns.opens);
    let mut best_implied: Option<(ImpliedPivotKey, u32)> = None;
    let mut best_singleton: Option<((bool, i64, u32), u32)> = None;

    for (idx, &(col_slot, a_k)) in terms.iter().enumerate() {
        let Ok(col_idx) = usize::try_from(col_slot) else {
            continue;
        };
        if working.is_eliminated(col_slot)
            || working.is_merged_head(col_slot)
            || working.has_live_indicator_column(col_slot)
            || working.guards.protected.column(col_idx) != protected::Guard::Open
            || objective::touches_pinned(&working.matrix.objectives, column::Id::new(col_slot))
        {
            continue;
        }
        let (Some(&target_kind), Some(&bounds), Some(&open)) = (
            working.columns.kinds.get(col_idx),
            working.columns.boxes.get(col_idx),
            working.columns.opens.get(col_idx),
        ) else {
            continue;
        };
        let pre = scratch.prefix_g.get(idx).copied().unwrap_or(0);
        let suf = scratch.suffix_g.get(idx).copied().unwrap_or(0);
        let other_g = if pre == 1 || suf == 1 {
            1_u128
        } else if suf == 0 {
            pre
        } else {
            strengthen::RowMath::gcd_u128(pre, u128::from(suf))
        };
        let denom_raw = a_k.unsigned_abs();
        let g = if other_g == 1 {
            1_u128
        } else {
            strengthen::RowMath::gcd_u128(u128::from(denom_raw), other_g)
        };
        if g == 0 {
            continue;
        }
        let Ok(g_i128) = i128::try_from(g) else {
            continue;
        };
        let Ok(denom) = i64::try_from(u128::from(denom_raw) / g) else {
            continue;
        };
        if denom < 1 {
            continue;
        }
        if denom > 1
            && (target_kind != column::Integrality::Continuous
                || denom > substitute::MAX_PIVOT_DENOM)
        {
            continue;
        }
        if target_kind == column::Integrality::Integer && continuous_count > 0 {
            continue;
        }
        let rhs_num = if a_k > 0 {
            rhs
        } else {
            let Some(neg) = rhs.checked_neg() else {
                continue;
            };
            neg
        };
        let rhs_scaled = rhs_num / g_i128;
        if !strengthen::side_fits(rhs_scaled) {
            continue;
        }
        let max_other = if idx == max1_idx { max2_abs } else { max1_abs };
        let max_other_div = u128::from(max_other) / g;
        if i64::try_from(max_other_div).is_err() || max_other_div > u128::from(coeff_limit) {
            continue;
        }

        let degree = working.live_column_degree(col_slot);
        let can_be_implied = denom == 1 || degree <= MAX_SCALED_SUBSTITUTE_DEGREE;
        let cand_key = ImpliedPivotKey {
            scaled: denom > 1,
            denom,
            degree,
            col_slot,
        };
        if best_implied
            .as_ref()
            .is_some_and(|(k, _)| !can_be_implied || cand_key >= *k)
        {
            continue;
        }

        let span_ok = if can_be_implied {
            check_implied_free_slice(
                &ImpliedSliceCandidate {
                    terms,
                    target_idx: idx,
                    a_k,
                    denom,
                    rhs_scaled,
                    g: g_i128,
                    bounds,
                    open,
                    total_span,
                },
                working.column_view(),
            )
        } else {
            false
        };

        if can_be_implied && span_ok {
            best_implied = Some((cand_key, col_slot));
            continue;
        }

        if best_implied.is_some() || degree != 1 {
            continue;
        }
        let zero_cost = !working
            .matrix
            .objectives
            .iter()
            .any(|obj| obj.contains(col_slot));
        let singleton = zero_cost
            && working
                .matrix
                .by_column
                .get(col_idx)
                .is_some_and(|inc| inc.iter().any(|&(r, c)| r == row_id.get() && c != 0));
        if singleton {
            let key = (denom > 1, denom, col_slot);
            if best_singleton.as_ref().is_none_or(|(k, _)| key < *k) {
                best_singleton = Some((key, col_slot));
            }
        }
    }

    let (chosen_slot, is_singleton) = if let Some((_, col_slot)) = best_implied {
        (col_slot, false)
    } else if let Some((_, col_slot)) = best_singleton {
        (col_slot, true)
    } else {
        return None;
    };
    let formula = substitute::SubMath::extract_equality_formula(
        terms,
        Some(rhs),
        Some(rhs),
        chosen_slot,
        &working.columns.kinds,
        substitute::Limits::Enforced,
    )?;

    Some((chosen_slot, formula, is_singleton))
}

fn is_strictly_sorted_nonzero(terms: &[(u32, i64)], num_cols: usize) -> bool {
    let mut prev: Option<u32> = None;
    for &(slot, a) in terms {
        if a == 0 || usize::try_from(slot).ok().is_none_or(|idx| idx >= num_cols) {
            return false;
        }
        if prev.is_some_and(|p| p >= slot) {
            return false;
        }
        prev = Some(slot);
    }

    true
}

struct ImpliedSliceCandidate<'a> {
    terms: &'a [(u32, i64)],
    target_idx: usize,
    a_k: i64,
    denom: i64,
    rhs_scaled: i128,
    g: i128,
    bounds: domain::Bounds,
    open: working_row::Open,
    total_span: Option<working_row::Span>,
}

fn check_implied_free_slice(
    cand: &ImpliedSliceCandidate<'_>,
    view: working_row::ColumnView<'_>,
) -> bool {
    let mut lo_ok = cand.open.is_lower_open();
    let mut hi_ok = cand.open.is_upper_open();
    if lo_ok && hi_ok {
        return true;
    }

    let bounds_span = if cand.g == 1
        && let Some(mut rest) = cand.total_span
        && let Ok(zero_b) = domain::Bounds::fixed(0)
        && rest
            .update_term(
                cand.a_k,
                cand.bounds,
                cand.open,
                zero_b,
                working_row::Open::new(
                    working_row::SideFreedom::Bounded,
                    working_row::SideFreedom::Bounded,
                ),
            )
            .is_some()
    {
        if rest.open() != (0, 0) {
            None
        } else if cand.a_k > 0 {
            rest.most()
                .checked_neg()
                .zip(rest.least().checked_neg())
                .and_then(|(c_lo, c_hi)| {
                    Some((
                        cand.rhs_scaled.checked_add(c_lo)?,
                        cand.rhs_scaled.checked_add(c_hi)?,
                    ))
                })
        } else {
            cand.rhs_scaled
                .checked_add(rest.least())
                .zip(cand.rhs_scaled.checked_add(rest.most()))
        }
    } else {
        scaled_other_span(cand, view.boxes, view.opens)
    };

    if let Some((num_min, num_max)) = bounds_span {
        let denom_i128 = i128::from(cand.denom);
        if !lo_ok
            && i128::from(cand.bounds.lower())
                .checked_mul(denom_i128)
                .is_some_and(|scaled_lo| num_min >= scaled_lo)
        {
            lo_ok = true;
        }
        if !hi_ok
            && i128::from(cand.bounds.upper())
                .checked_mul(denom_i128)
                .is_some_and(|scaled_hi| num_max <= scaled_hi)
        {
            hi_ok = true;
        }
    }

    lo_ok && hi_ok
}

fn scaled_other_span(
    cand: &ImpliedSliceCandidate<'_>,
    boxes: &[domain::Bounds],
    opens: &[working_row::Open],
) -> Option<(i128, i128)> {
    let negate_others = cand.a_k > 0;
    let mut least = 0_i128;
    let mut most = 0_i128;
    for (idx, &(slot, a)) in cand.terms.iter().enumerate() {
        if idx == cand.target_idx || a == 0 {
            continue;
        }
        let col_idx = usize::try_from(slot).ok()?;
        let bounds = *boxes.get(col_idx)?;
        let open = *opens.get(col_idx)?;
        let a_num = if negate_others {
            i128::from(a).checked_neg()?
        } else {
            i128::from(a)
        };
        let c_j = a_num / cand.g;
        if c_j == 0 {
            continue;
        }
        if c_j > 0 {
            if open.is_lower_open() || open.is_upper_open() {
                return None;
            }
            least = least.checked_add(c_j.checked_mul(i128::from(bounds.lower()))?)?;
            most = most.checked_add(c_j.checked_mul(i128::from(bounds.upper()))?)?;
        } else {
            if open.is_upper_open() || open.is_lower_open() {
                return None;
            }
            least = least.checked_add(c_j.checked_mul(i128::from(bounds.upper()))?)?;
            most = most.checked_add(c_j.checked_mul(i128::from(bounds.lower()))?)?;
        }
    }

    Some((
        cand.rhs_scaled.checked_add(least)?,
        cand.rhs_scaled.checked_add(most)?,
    ))
}

fn select_pivot_general(
    working: &working::Working,
    row_id: row::Id,
    terms: &[(u32, i64)],
    rhs: i128,
) -> Option<(u32, substitute::Formula, bool)> {
    let mut best_implied: Option<(ImpliedPivotKey, substitute::Formula)> = None;
    let mut best_singleton: Option<((bool, i64, u32), substitute::Formula)> = None;
    for &(col_slot, a_k) in terms {
        if a_k == 0 {
            continue;
        }
        let Ok(col_idx) = usize::try_from(col_slot) else {
            continue;
        };
        if working.is_eliminated(col_slot)
            || working.is_merged_head(col_slot)
            || working.has_live_indicator_column(col_slot)
            || working.guards.protected.column(col_idx) != protected::Guard::Open
            || objective::touches_pinned(&working.matrix.objectives, column::Id::new(col_slot))
        {
            continue;
        }
        let Some(formula) = substitute::SubMath::extract_equality_formula(
            terms,
            Some(rhs),
            Some(rhs),
            col_slot,
            &working.columns.kinds,
            substitute::Limits::Enforced,
        ) else {
            continue;
        };
        let (Some(&bounds), Some(&open)) = (
            working.columns.boxes.get(col_idx),
            working.columns.opens.get(col_idx),
        ) else {
            continue;
        };
        let span_ok = substitute::SubMath::is_implied_free_with_witness(
            &formula,
            bounds,
            open,
            &working.columns.boxes,
            &working.columns.opens,
            std::iter::empty(),
        );
        let degree = working.live_column_degree(col_slot);
        if formula.denom > 1 && degree > MAX_SCALED_SUBSTITUTE_DEGREE {
            // Non-unit pivots exceeding degree limit can still qualify as singleton bound pivots.
        } else if span_ok {
            let key = ImpliedPivotKey {
                scaled: formula.denom > 1,
                denom: formula.denom,
                degree,
                col_slot,
            };
            if best_implied.as_ref().is_none_or(|(k, _)| key < *k) {
                best_implied = Some((key, formula));
            }
            continue;
        }
        let zero_cost = !working
            .matrix
            .objectives
            .iter()
            .any(|obj| obj.contains(col_slot));
        let singleton = degree == 1
            && working
                .matrix
                .by_column
                .get(col_idx)
                .is_some_and(|inc| inc.iter().any(|&(r, c)| r == row_id.get() && c != 0));
        if zero_cost && singleton {
            let key = (formula.denom > 1, formula.denom, col_slot);
            if best_singleton.as_ref().is_none_or(|(k, _)| key < *k) {
                best_singleton = Some((key, formula));
            }
        }
    }

    if let Some((key, formula)) = best_implied {
        return Some((key.col_slot, formula, false));
    }

    best_singleton.map(|((_, _, col_slot), formula)| (col_slot, formula, true))
}

fn fold_continuous_inequalities(
    working: &mut working::Working,
    acceptance: acceptor::Acceptance,
    scheduler: &mut scheduler::PresolveScheduler<'_>,
    cancel: Option<&AtomicBool>,
) -> Result<bool, outcome::Contradiction> {
    if acceptance != acceptor::Acceptance::Every {
        return Ok(true);
    }

    for col_idx in 0..working.columns.boxes.len() {
        if scheduler::PresolveScheduler::flag_cancelled(cancel)
            || !scheduler.record_work(1).is_running()
        {
            return Ok(false);
        }
        let Ok(col_slot) = u32::try_from(col_idx) else {
            break;
        };
        let (Some(&bounds), Some(&open), Some(&kind), Some(&cost)) = (
            working.columns.boxes.get(col_idx),
            working.columns.opens.get(col_idx),
            working.columns.kinds.get(col_idx),
            working.columns.costs.get(col_idx),
        ) else {
            continue;
        };
        if kind != column::Integrality::Continuous
            || working.is_eliminated(col_slot)
            || working.is_merged_head(col_slot)
            || working.has_live_indicator_column(col_slot)
            || working.guards.protected.column(col_idx) != protected::Guard::Open
            || (open.both_bounded() && bounds.is_fixed())
            || objective::touches_pinned(&working.matrix.objectives, column::Id::new(col_slot))
            || matches!(cost, objective::LexCostProfile::Mixed)
        {
            continue;
        }

        let Some(incidents) = collect_open_pair(working, col_idx) else {
            continue;
        };
        let candidate_pairs: [(RowIncident, Option<RowIncident>); 2] = match incidents.as_slice() {
            [first] => [(*first, None), (*first, None)],
            [first, second] => [(*first, Some(*second)), (*second, Some(*first))],
            _ => continue,
        };
        let try_count = if incidents.len() == 1 { 1 } else { 2 };
        for &(def_inc, other_inc) in candidate_pairs.iter().take(try_count) {
            if let Some((def_row_id, formula, max_fill)) =
                prepare_fold(working, col_slot, bounds, open, cost, def_inc, other_inc)
            {
                let rec = record::Record::SlackFolded {
                    column: column::Id::new(col_slot),
                    row: def_row_id,
                    denom: formula.denom,
                };
                if working.commit_substitution(
                    column::Id::new(col_slot),
                    Some(def_row_id),
                    formula,
                    rec,
                    MAX_FOLD_DEGREE,
                    max_fill,
                ) {
                    scheduler.record_yield(scheduler::ReductionYield::Fix, 1);
                    break;
                }
            }
        }
    }

    Ok(true)
}

fn collect_open_pair(working: &working::Working, col_idx: usize) -> Option<Vec<RowIncident>> {
    let entries = working.matrix.by_column.get(col_idx)?;
    let mut live = Vec::with_capacity(MAX_FOLD_DEGREE);
    for &(r_slot, coeff) in entries {
        if coeff == 0 {
            continue;
        }
        let r_idx = usize::try_from(r_slot).ok()?;
        let listed = working.matrix.rows.get(r_idx)?;
        if listed.liveness() != working_row::Liveness::Live {
            continue;
        }
        if listed.guard() != working_row::Guard::Open
            || working.guards.protected.row(r_idx) != protected::Guard::Open
            || live.iter().any(|prev: &RowIncident| prev.slot == r_slot)
            || live.len() >= MAX_FOLD_DEGREE
        {
            return None;
        }
        live.push(RowIncident {
            idx: r_idx,
            slot: r_slot,
            coeff,
        });
    }
    if live.is_empty() { None } else { Some(live) }
}

fn prepare_fold(
    working: &working::Working,
    col_slot: u32,
    bounds: domain::Bounds,
    open: working_row::Open,
    cost: objective::LexCostProfile,
    def_inc: RowIncident,
    other_inc: Option<RowIncident>,
) -> Option<(row::Id, substitute::Formula, i64)> {
    let def_row = working.matrix.rows.get(def_inc.idx)?;
    if def_row.terms().len() < 2 {
        return None;
    }
    let (rhs, dir) =
        substitute::SubMath::fold_direction(def_inc.coeff, def_row.lower(), def_row.upper())?;
    let cost_ok = match dir {
        substitute::FoldDirection::Increase => cost.is_nonpositive(),
        substitute::FoldDirection::Decrease => cost.is_nonnegative(),
    };
    if !cost_ok {
        return None;
    }

    let other_row = match other_inc {
        Some(other_entry) => {
            let other = working.matrix.rows.get(other_entry.idx)?;
            if substitute::SubMath::row_blocks_fold(other, other_entry.coeff, dir) {
                return None;
            }
            Some(other)
        }
        None => None,
    };

    let formula = substitute::SubMath::extract_equality_formula(
        def_row.terms(),
        Some(rhs),
        Some(rhs),
        col_slot,
        &working.columns.kinds,
        substitute::Limits::Enforced,
    )?;
    if !substitute::SubMath::is_implied_free_with_witness(
        &formula,
        bounds,
        open,
        &working.columns.boxes,
        &working.columns.opens,
        other_row,
    ) {
        return None;
    }
    let max_fill = if formula.denom == 1 {
        MAX_SUBSTITUTE_FILL
    } else {
        MAX_SCALED_SUBSTITUTE_FILL
    };

    Some((row::Id::new(def_inc.slot), formula, max_fill))
}

fn commit_singleton_bound(
    working: &mut working::Working,
    col_id: column::Id,
    row_id: row::Id,
    terms: &[(u32, i64)],
    rhs: i128,
    formula: substitute::Formula,
    scheduler: &mut scheduler::PresolveScheduler<'_>,
) {
    let Some(&bounds) = working.columns.boxes.get(col_id.slot()) else {
        return;
    };
    let Some(&open) = working.columns.opens.get(col_id.slot()) else {
        return;
    };
    let Some(a_k) = terms
        .iter()
        .find(|&&(slot, _)| slot == col_id.get())
        .map(|&(_, a)| i128::from(a))
    else {
        return;
    };
    // From `a_k x_k + sum a_j x_j = rhs` and `lo <= x_k <= hi`:
    // `rhs - a_k * hi <= sum a_j x_j <= rhs - a_k * lo` when `a_k > 0`, flipped for `a_k < 0`.
    let lo_term = (!open.is_lower_open())
        .then(|| a_k.checked_mul(i128::from(bounds.lower())))
        .flatten();
    let hi_term = (!open.is_upper_open())
        .then(|| a_k.checked_mul(i128::from(bounds.upper())))
        .flatten();
    let (new_lo, new_hi) = if a_k > 0 {
        (
            hi_term.and_then(|t| rhs.checked_sub(t)),
            lo_term.and_then(|t| rhs.checked_sub(t)),
        )
    } else {
        (
            lo_term.and_then(|t| rhs.checked_sub(t)),
            hi_term.and_then(|t| rhs.checked_sub(t)),
        )
    };
    if (!open.is_upper_open() && a_k > 0 && new_lo.is_none())
        || (!open.is_lower_open() && a_k > 0 && new_hi.is_none())
        || (!open.is_lower_open() && a_k < 0 && new_lo.is_none())
        || (!open.is_upper_open() && a_k < 0 && new_hi.is_none())
    {
        return;
    }
    if new_lo.is_some_and(|v| !strengthen::side_fits(v))
        || new_hi.is_some_and(|v| !strengthen::side_fits(v))
    {
        return;
    }
    if new_lo.is_none() && new_hi.is_none() {
        let rec = record::Record::BoundSubstituted {
            column: col_id,
            row: row_id,
        };
        if working.commit_substitution(col_id, Some(row_id), formula, rec, 1, 0) {
            scheduler.record_yield(scheduler::ReductionYield::Fix, 1);
        }
        return;
    }
    let sub_idx = working.matrix.substitutions.len();
    let remaining: Vec<(u32, i64)> = terms
        .iter()
        .copied()
        .filter(|&(slot, a)| slot != col_id.get() && a != 0)
        .collect();
    let _check_domain = domain::BOUND_LIMIT;
    working.rewrite_row(row_id, remaining, new_lo, new_hi);
    let sub_terms = working.expand_formula_terms(&formula.terms);
    working.matrix.substitutions.push(map::Substitution::new(
        col_id,
        formula.denom,
        formula.rhs,
        sub_terms,
    ));
    if let Some(meta) = working.columns.meta.get_mut(col_id.slot()) {
        meta.substituted = Some(sub_idx);
    }
    working
        .journal
        .log
        .records
        .push(record::Record::BoundSubstituted {
            column: col_id,
            row: row_id,
        });
    scheduler.record_yield(scheduler::ReductionYield::Fix, 1);
}

#[cfg(test)]
mod tests {
    use milp_core::clock;
    use milp_core::domain;
    use milp_core::model::{builder, column, row};
    use milp_core::space::acceptor;
    use milp_exact::number;

    use crate::emit;
    use crate::outcome;
    use crate::pass::substitute;
    use crate::primal;
    use crate::record;
    use crate::replay;
    use crate::scheduler;
    use crate::working;
    use crate::working::row as working_row;

    #[test]
    fn slack_folding_and_witness_substitution_preserve_postsolve_and_replay() {
        let tag = row::Tag::new(0);

        // Case 1: Degree-2 continuous slack folding with witness on lower bound & zero upper lock:
        // r0 (def): 2*c + x0 <= 4  (push c UP to (4 - x0)/2, so upper bound c<=3 is implied: [1, 2])
        // r1 (other): c + x1 >= 3  (zero lock when increasing c; c >= 0 implied since x1 <= 3)
        // obj: min -2*c + x0 + x1 (`c_target=-2` divisible by denom=2).
        let mut pb = builder::Builder::new();
        let c = pb
            .column_domain(
                domain::Bounds::new(0, 3).unwrap(),
                column::Integrality::Continuous,
            )
            .unwrap();
        let x0 = pb
            .column_domain(
                domain::Bounds::new(0, 2).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let x1 = pb
            .column_domain(
                domain::Bounds::new(0, 3).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let r_def = pb
            .row_domain(
                vec![(c, 2), (x0, 1)],
                domain::Range::AtMost(4),
                row::Origin::Model(tag),
            )
            .unwrap();
        let r_other = pb
            .row_domain(
                vec![(c, 1), (x1, 1)],
                domain::Range::AtLeast(3),
                row::Origin::Model(tag),
            )
            .unwrap();
        pb.objective(vec![(c, -2), (x0, 1), (x1, 1)]).unwrap();
        let mip = pb.build();

        let mut work = working::Working::from_problem(&mip, &primal::NoHold::new());
        let mut wc =
            clock::WorkClock::new(clock::WorkerId::new(0), clock::FamilyWeights::uniform());
        let mut sched = scheduler::PresolveScheduler::new(&mut wc, None);
        assert_eq!(
            substitute::run(&mut work, acceptor::Acceptance::Every, &mut sched, None),
            Ok(true)
        );
        assert!(work.is_eliminated(c.get()));
        assert_eq!(
            work.matrix
                .rows
                .get(r_def.slot())
                .map(working_row::Row::liveness),
            Some(working_row::Liveness::Removed)
        );
        assert!(work.journal.log.records.iter().any(|rec| matches!(
            rec,
            record::Record::SlackFolded { column, row, denom: 2 }
            if *column == c && *row == r_def
        )));
        let (_red, post) = emit::run(&work, &mip);
        assert!(!post.keeps_every_point());
        // With x0 = 1, x1 = 3: c = (4 - 1)/2 = 3/2 in [0, 3], satisfying r1 (3/2 + 3 = 9/2 >= 3).
        let uncrushed = post
            .uncrush_rational(&[number::Rational::from(1_i64), number::Rational::from(3_i64)])
            .unwrap();
        assert_eq!(
            uncrushed.get(c.slot()),
            Some(&number::Rational::new(3, 2).unwrap())
        );

        // Forged replay against blocked row direction (flip r1 to AtMost(3)) must fail replay!
        let mut pb_blk = builder::Builder::new();
        let cb = pb_blk
            .column_domain(
                domain::Bounds::new(0, 3).unwrap(),
                column::Integrality::Continuous,
            )
            .unwrap();
        let xb0 = pb_blk
            .column_domain(
                domain::Bounds::new(0, 2).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let xb1 = pb_blk
            .column_domain(
                domain::Bounds::new(0, 3).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let r_blk_def = pb_blk
            .row_domain(
                vec![(cb, 2), (xb0, 1)],
                domain::Range::AtMost(4),
                row::Origin::Model(tag),
            )
            .unwrap();
        pb_blk
            .row_domain(
                vec![(cb, 1), (xb1, 1)],
                domain::Range::AtMost(3),
                row::Origin::Model(tag),
            )
            .unwrap();
        pb_blk.objective(vec![(cb, -2), (xb0, 1)]).unwrap();
        let mip_blk = pb_blk.build();

        let mut work_blk = working::Working::from_problem(&mip_blk, &primal::NoHold::new());
        let mut wc_blk =
            clock::WorkClock::new(clock::WorkerId::new(0), clock::FamilyWeights::uniform());
        let mut sched_blk = scheduler::PresolveScheduler::new(&mut wc_blk, None);
        assert_eq!(
            substitute::run(
                &mut work_blk,
                acceptor::Acceptance::Every,
                &mut sched_blk,
                None,
            ),
            Ok(true)
        );
        assert!(!work_blk.is_eliminated(cb.get()));
        assert!(!replay::check(
            &mip_blk,
            &[record::Record::SlackFolded {
                column: cb,
                row: r_blk_def,
                denom: 2,
            }],
            &outcome::Contradiction::Row(r_blk_def),
        ));
        assert_eq!(r_other.get(), 1);

        // Positive replay of SlackFolded on infeasible downstream constraint.
        let mut pb_fold_inf = builder::Builder::new();
        let cf = pb_fold_inf
            .column_domain(
                domain::Bounds::new(0, 3).unwrap(),
                column::Integrality::Continuous,
            )
            .unwrap();
        let xf0 = pb_fold_inf
            .column_domain(
                domain::Bounds::new(0, 2).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let xf1 = pb_fold_inf
            .column_domain(
                domain::Bounds::new(0, 3).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let pf = pb_fold_inf
            .column_domain(
                domain::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let u2 = pb_fold_inf
            .column_domain(
                domain::Bounds::new(0, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let rf_def = pb_fold_inf
            .row_domain(
                vec![(cf, 2), (xf0, 1)],
                domain::Range::AtMost(4),
                row::Origin::Model(tag),
            )
            .unwrap();
        let rf_other = pb_fold_inf
            .row_domain(
                vec![(cf, 1), (xf1, 1)],
                domain::Range::AtLeast(3),
                row::Origin::Model(tag),
            )
            .unwrap();
        let rf_force = pb_fold_inf
            .row_domain(
                vec![(xf0, 1), (pf, 1)],
                domain::Range::AtLeast(3),
                row::Origin::Model(tag),
            )
            .unwrap();
        let rf_con = pb_fold_inf
            .row_domain(
                vec![(pf, 2), (u2, 2)],
                domain::Range::AtMost(1),
                row::Origin::Model(tag),
            )
            .unwrap();
        pb_fold_inf.objective(vec![(cf, -2)]).unwrap();
        let mip_fold_inf = pb_fold_inf.build();
        assert!(replay::check(
            &mip_fold_inf,
            &[
                record::Record::SlackFolded {
                    column: cf,
                    row: rf_def,
                    denom: 2,
                },
                record::Record::Tightened {
                    column: pf,
                    side: domain::Side::Lower,
                    value: 1,
                    row: rf_force,
                },
            ],
            &outcome::Contradiction::Row(rf_con),
        ));
        let _ = rf_other;
    }

    #[test]
    fn wide_row_pivot_selection_matches_general_oracle() {
        let tag = row::Tag::new(0);
        let mut pb = builder::Builder::new();
        let ints: Vec<_> = (0..12)
            .map(|_| {
                pb.column_domain(
                    domain::Bounds::new(0, 1).unwrap(),
                    column::Integrality::Integer,
                )
                .unwrap()
            })
            .collect();
        let cont = pb
            .column_domain(
                domain::Bounds::new(0, 100).unwrap(),
                column::Integrality::Continuous,
            )
            .unwrap();
        let mut terms: Vec<(column::Id, i64)> = ints.iter().map(|&c| (c, 6)).collect();
        terms.push((cont, 4));
        let eq_id = pb
            .row_domain(terms, domain::Range::Equal(40), row::Origin::Model(tag))
            .unwrap();
        pb.objective(vec![(*ints.first().unwrap(), 1)]).unwrap();
        let mip = pb.build();

        let working = working::Working::from_problem(&mip, &primal::NoHold::new());
        let row_ref = working.matrix.rows.get(eq_id.slot()).unwrap();
        let row_terms = row_ref.terms();
        let rhs = row_ref.lower().unwrap();
        let mut gcd_scratch = substitute::GcdScratch::default();
        let fast = substitute::select_pivot(&working, eq_id, row_terms, rhs, &mut gcd_scratch);
        let exact = substitute::select_pivot_general(&working, eq_id, row_terms, rhs);
        assert_eq!(fast, exact);
        assert_eq!(fast.map(|(col, _, _)| col), Some(cont.get()));
    }

    #[test]
    fn wide_row_pivot_gcd_includes_target_coefficient() {
        let tag = row::Tag::new(0);
        let mut pb = builder::Builder::new();
        let target = pb
            .column_domain(
                domain::Bounds::new(0, 100).unwrap(),
                column::Integrality::Continuous,
            )
            .unwrap();
        let ints: Vec<_> = (0..6)
            .map(|_| {
                pb.column_domain(
                    domain::Bounds::new(0, 1).unwrap(),
                    column::Integrality::Integer,
                )
                .unwrap()
            })
            .collect();
        let mut terms = vec![(target, 2)];
        terms.extend(ints.iter().map(|&c| (c, 6)));
        let eq_id = pb
            .row_domain(terms, domain::Range::Equal(18), row::Origin::Model(tag))
            .unwrap();
        pb.objective(vec![(*ints.first().unwrap(), 1)]).unwrap();
        let mip = pb.build();

        let working = working::Working::from_problem(&mip, &primal::NoHold::new());
        let row_ref = working.matrix.rows.get(eq_id.slot()).unwrap();
        let row_terms = row_ref.terms();
        let rhs = row_ref.lower().unwrap();
        let mut gcd_scratch = substitute::GcdScratch::default();
        let fast = substitute::select_pivot(&working, eq_id, row_terms, rhs, &mut gcd_scratch);
        let exact = substitute::select_pivot_general(&working, eq_id, row_terms, rhs);
        assert_eq!(fast, exact);
        assert_eq!(fast.map(|(col, _, _)| col), Some(target.get()));
    }
}
