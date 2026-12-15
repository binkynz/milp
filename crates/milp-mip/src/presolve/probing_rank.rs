//! Candidate ranking, Big-M switch scoring, and residual-activity probing coefficient lifting.
//!
//! # References
//!
//! - M. W. P. Savelsbergh (1994). Preprocessing and probing techniques for mixed integer
//!   programming problems. ORSA Journal on Computing 6(4):445-454.
//! - Tobias Achterberg, Robert E. Bixby, Zonghao Gu, Edward Rothberg, and Dieter
//!   Weninger (2020). Presolve reductions in mixed integer programming. INFORMS
//!   Journal on Computing 32(2):473-506.

use std::collections::BTreeMap;

use milp_core::{clock, domain, problem, space};

use super::{disjunctive, math, record, working};

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct ProbeCandidateKey {
    ind_impact_inv: usize,
    big_m_impact_inv: usize,
    total_impact_inv: usize,
    card_count_inv: usize,
    col_slot: u32,
}

pub(super) fn rank_binary_probe_candidates_metered(
    ws: &working::Working,
    cancel: Option<&clock::CancelToken>,
    mut clock: Option<&mut clock::DetClock>,
) -> (Vec<u32>, Vec<u32>) {
    let big_m_scores = detect_linear_big_m_switches(ws, cancel, clock.as_deref_mut());
    let num_cols = ws.boxes.len();
    let mut live_row_deg = vec![0_usize; num_cols];
    for slot in 0..num_cols {
        if clock::CancelToken::any_cancelled(cancel)
            || clock
                .as_deref()
                .is_some_and(clock::DetClock::is_frame_expired)
        {
            break;
        }
        if let Some(rs) = ws.row_inc.get(slot) {
            if let Some(clk) = clock.as_deref_mut()
                && !rs.is_empty()
            {
                let wu = u64::try_from(rs.len().div_ceil(8)).unwrap_or(1);
                clk.record(clock::CounterFamily::Propagation, wu);
            }
            let deg = rs
                .iter()
                .filter(|&&r| ws.rows.get(r).is_some_and(|rw| rw.live))
                .count();
            if let Some(dst) = live_row_deg.get_mut(slot) {
                *dst = deg;
            }
        }
    }

    let mut keyed = Vec::new();
    for slot in 0..num_cols {
        if clock::CancelToken::any_cancelled(cancel)
            || clock
                .as_deref()
                .is_some_and(clock::DetClock::is_frame_expired)
        {
            break;
        }
        let Ok(col_slot) = u32::try_from(slot) else {
            break;
        };
        if !ws.is_binary(col_slot) || ws.eliminated.get(slot).copied().unwrap_or(true) {
            continue;
        }
        if let Some(clk) = clock.as_deref_mut()
            && slot.is_multiple_of(8)
        {
            clk.record(clock::CounterFamily::Propagation, 1);
        }
        let mut ind_impact = 0_usize;
        if let Some(ind_list) = ws.ind_lit_inc.get(slot) {
            for &i_idx in ind_list {
                let Some(ind) = ws.indicators.get(i_idx) else {
                    continue;
                };
                if !ind.live {
                    continue;
                }
                if let Some(clk) = clock.as_deref_mut() {
                    let wu = u64::try_from(ind.terms.len().div_ceil(8).max(1)).unwrap_or(1);
                    clk.record(clock::CounterFamily::Propagation, wu);
                }
                let coupled_deg: usize = ind
                    .terms
                    .iter()
                    .map(|&(t_col, _)| live_row_deg.get(t_col as usize).copied().unwrap_or(0))
                    .sum();
                ind_impact = ind_impact.saturating_add(1).saturating_add(
                    ind.terms
                        .len()
                        .saturating_mul(1usize.saturating_add(coupled_deg)),
                );
            }
        }
        let big_m_impact = big_m_scores.get(slot).copied().unwrap_or(0);
        let card_cnt = ws.card_inc.get(slot).map_or(0, |v| {
            v.iter()
                .filter(|&&k| ws.cardinalities.get(k).is_some_and(|c| c.live))
                .count()
        });
        let row_cnt = live_row_deg.get(slot).copied().unwrap_or(0);
        let pay_cnt = ws.ind_pay_inc.get(slot).map_or(0, |v| {
            v.iter()
                .filter(|&&i| ws.indicators.get(i).is_some_and(|ind| ind.live))
                .count()
        });
        let total_impact = ind_impact
            .saturating_add(big_m_impact.saturating_mul(2))
            .saturating_add(card_cnt.saturating_mul(4))
            .saturating_add(row_cnt)
            .saturating_add(pay_cnt.saturating_mul(2));
        if total_impact == 0 {
            continue;
        }

        keyed.push(ProbeCandidateKey {
            ind_impact_inv: usize::MAX.saturating_sub(ind_impact),
            big_m_impact_inv: usize::MAX.saturating_sub(big_m_impact),
            total_impact_inv: usize::MAX.saturating_sub(total_impact),
            card_count_inv: usize::MAX.saturating_sub(card_cnt),
            col_slot,
        });
    }
    if let Some(clk) = clock
        && !keyed.is_empty()
    {
        let wu = u64::try_from(keyed.len().div_ceil(8)).unwrap_or(1);
        clk.record(clock::CounterFamily::Propagation, wu);
    }
    keyed.sort_unstable();
    let ind_triggers = keyed
        .iter()
        .filter(|k| k.ind_impact_inv < usize::MAX || k.big_m_impact_inv < usize::MAX)
        .map(|k| k.col_slot)
        .collect();
    let rest_candidates = keyed
        .into_iter()
        .filter(|k| k.ind_impact_inv == usize::MAX && k.big_m_impact_inv == usize::MAX)
        .map(|k| k.col_slot)
        .collect();

    (ind_triggers, rest_candidates)
}

fn detect_linear_big_m_switches(
    ws: &working::Working,
    cancel: Option<&clock::CancelToken>,
    mut clock: Option<&mut clock::DetClock>,
) -> Vec<usize> {
    let mut scores = vec![0_usize; ws.boxes.len()];
    for row in &ws.rows {
        if clock::CancelToken::any_cancelled(cancel)
            || clock
                .as_deref()
                .is_some_and(clock::DetClock::is_frame_expired)
        {
            break;
        }
        if !row.live || row.terms.len() < 2 || row.lower.is_some() == row.upper.is_some() {
            continue;
        }
        if let Some(clk) = clock.as_deref_mut() {
            let wu = u64::try_from(row.terms.len().div_ceil(8).max(1)).unwrap_or(1);
            clk.record(clock::CounterFamily::Propagation, wu);
        }
        let Some((cand_slot, weight)) = detect_row_big_m_switch(ws, row) else {
            continue;
        };
        if let Ok(idx) = usize::try_from(cand_slot)
            && let Some(dst) = scores.get_mut(idx)
        {
            *dst = dst.saturating_add(weight);
        }
    }

    scores
}

fn detect_row_big_m_switch(
    ws: &working::Working,
    row: &working::WorkingRow,
) -> Option<(u32, usize)> {
    let mut total_unfixed = 0_usize;
    let mut all_unit_span = true;
    let mut has_non_binary = false;
    let mut top1_bin_slot = 0_u32;
    let mut top1_bin_abs = 0_u128;
    let mut second_bin_abs = 0_u128;
    let mut pos_unit_count = 0_usize;
    let mut pos_unit_slot = 0_u32;
    let mut neg_unit_count = 0_usize;
    let mut neg_unit_slot = 0_u32;

    for &(slot, coeff) in &row.terms {
        if coeff == 0 {
            continue;
        }
        let idx = usize::try_from(slot).ok()?;
        let (&b, &o) = (ws.boxes.get(idx)?, ws.opens.get(idx)?);
        if o.both_bounded() && b.is_fixed() {
            continue;
        }
        if ws.eliminated.get(idx).copied().unwrap_or(true) {
            return None;
        }
        total_unfixed = total_unfixed.saturating_add(1);
        let is_unit = math::RowMath::is_unit_span_integer(idx, &ws.boxes, &ws.opens, &ws.kinds);
        if !is_unit {
            all_unit_span = false;
        }
        let is_bin = ws.is_binary(slot);
        if !is_bin {
            has_non_binary = true;
        }
        let mag = i128::from(coeff).unsigned_abs();
        if is_bin {
            if mag > top1_bin_abs {
                second_bin_abs = top1_bin_abs;
                top1_bin_abs = mag;
                top1_bin_slot = slot;
            } else if mag > second_bin_abs {
                second_bin_abs = mag;
            }
        }
        if is_unit {
            if coeff > 0 {
                pos_unit_count = pos_unit_count.saturating_add(1);
                pos_unit_slot = slot;
            } else {
                neg_unit_count = neg_unit_count.saturating_add(1);
                neg_unit_slot = slot;
            }
        }
    }

    if total_unfixed < 3 && !(total_unfixed == 2 && has_non_binary) {
        return None;
    }

    let unique_opposite_sign = all_unit_span
        && ((neg_unit_count == 1 && pos_unit_count >= 2 && ws.is_binary(neg_unit_slot))
            || (pos_unit_count == 1 && neg_unit_count >= 2 && ws.is_binary(pos_unit_slot)));
    let cand_slot = if top1_bin_abs > second_bin_abs {
        top1_bin_slot
    } else if all_unit_span
        && neg_unit_count == 1
        && pos_unit_count >= 2
        && ws.is_binary(neg_unit_slot)
    {
        neg_unit_slot
    } else if all_unit_span
        && pos_unit_count == 1
        && neg_unit_count >= 2
        && ws.is_binary(pos_unit_slot)
    {
        pos_unit_slot
    } else {
        return None;
    };

    let (rest_span, cand_coeff, cand_hits) =
        span_without_candidate(&row.terms, cand_slot, &ws.boxes, &ws.opens)?;
    if cand_hits != 1 {
        return None;
    }

    let span_0 = rest_span;
    let span_1 = math::Span {
        least: rest_span.least.checked_add(cand_coeff)?,
        most: rest_span.most.checked_add(cand_coeff)?,
        open_least: rest_span.open_least,
        open_most: rest_span.open_most,
    };
    let full_span = math::Span {
        least: rest_span.least.checked_add(cand_coeff.min(0))?,
        most: rest_span.most.checked_add(cand_coeff.max(0))?,
        open_least: rest_span.open_least,
        open_most: rest_span.open_most,
    };
    if full_span.always_satisfied(row.lower, row.upper) {
        return None;
    }

    let red_0 = span_0.always_satisfied(row.lower, row.upper);
    let red_1 = span_1.always_satisfied(row.lower, row.upper);
    if red_0 == red_1 {
        return None;
    }

    let active_val = if red_0 { 1_i128 } else { 0_i128 };
    let is_switch = has_non_binary
        || unique_opposite_sign
        || top1_bin_abs >= second_bin_abs.saturating_mul(2)
        || (all_unit_span
            && residual_unit_amo(
                ws, &row.terms, cand_slot, cand_coeff, active_val, row.lower, row.upper,
            ));
    if !is_switch {
        return None;
    }

    Some((cand_slot, total_unfixed))
}

fn span_without_candidate(
    terms: &[(u32, i64)],
    cand_slot: u32,
    boxes: &[domain::Bounds],
    opens: &[math::Open],
) -> Option<(math::Span, i128, usize)> {
    let mut least = 0_i128;
    let mut most = 0_i128;
    let mut open_least = 0_usize;
    let mut open_most = 0_usize;
    let mut cand_coeff = 0_i128;
    let mut cand_hits = 0_usize;

    for &(slot, a) in terms {
        if a == 0 {
            continue;
        }
        let coeff = i128::from(a);
        if slot == cand_slot {
            cand_coeff = cand_coeff.checked_add(coeff)?;
            cand_hits = cand_hits.saturating_add(1);
            continue;
        }
        let idx = usize::try_from(slot).ok()?;
        let bounds = *boxes.get(idx)?;
        let open = *opens.get(idx)?;
        if a > 0 {
            if open.lower_open {
                open_least = open_least.saturating_add(1);
            } else {
                least = least.checked_add(coeff.checked_mul(i128::from(bounds.lower()))?)?;
            }
            if open.upper_open {
                open_most = open_most.saturating_add(1);
            } else {
                most = most.checked_add(coeff.checked_mul(i128::from(bounds.upper()))?)?;
            }
        } else {
            if open.upper_open {
                open_least = open_least.saturating_add(1);
            } else {
                least = least.checked_add(coeff.checked_mul(i128::from(bounds.upper()))?)?;
            }
            if open.lower_open {
                open_most = open_most.saturating_add(1);
            } else {
                most = most.checked_add(coeff.checked_mul(i128::from(bounds.lower()))?)?;
            }
        }
    }

    Some((
        math::Span {
            least,
            most,
            open_least,
            open_most,
        },
        cand_coeff,
        cand_hits,
    ))
}

fn residual_unit_amo(
    ws: &working::Working,
    terms: &[(u32, i64)],
    cand_slot: u32,
    cand_coeff: i128,
    active_val: i128,
    lower: Option<i128>,
    upper: Option<i128>,
) -> bool {
    let cand_shift = cand_coeff.saturating_mul(active_val);
    let mut min_sum = 0_i128;
    let mut max_sum = 0_i128;
    let mut count = 0_usize;
    let mut min1 = u128::MAX;
    let mut min2 = u128::MAX;

    for &(slot, a) in terms {
        if a == 0 || slot == cand_slot {
            continue;
        }
        let Ok(idx) = usize::try_from(slot) else {
            return false;
        };
        let (Some(&b), Some(&o)) = (ws.boxes.get(idx), ws.opens.get(idx)) else {
            return false;
        };
        let coeff = i128::from(a);
        if o.both_bounded() && b.is_fixed() {
            let fixed = coeff.saturating_mul(i128::from(b.lower()));
            min_sum = min_sum.saturating_add(fixed);
            max_sum = max_sum.saturating_add(fixed);
            continue;
        }
        if !math::RowMath::is_unit_span_integer(idx, &ws.boxes, &ws.opens, &ws.kinds) {
            return false;
        }
        let (c_lo, c_hi) = if coeff > 0 {
            (
                coeff.saturating_mul(i128::from(b.lower())),
                coeff.saturating_mul(i128::from(b.upper())),
            )
        } else {
            (
                coeff.saturating_mul(i128::from(b.upper())),
                coeff.saturating_mul(i128::from(b.lower())),
            )
        };
        min_sum = min_sum.saturating_add(c_lo);
        max_sum = max_sum.saturating_add(c_hi);
        let mag = coeff.unsigned_abs();
        if mag < min1 {
            min2 = min1;
            min1 = mag;
        } else if mag < min2 {
            min2 = mag;
        }
        count = count.saturating_add(1);
    }

    if count < 2 {
        return false;
    }
    let min_pair = min1.saturating_add(min2);
    if let Some(hi) = upper
        && let Some(rhs) = hi.checked_sub(cand_shift)
        && let Some(slack) = rhs.checked_sub(min_sum)
        && slack >= 0
    {
        return min_pair > slack.unsigned_abs();
    }
    if let Some(lo) = lower
        && let Some(lhs) = lo.checked_sub(cand_shift)
        && let Some(slack) = max_sum.checked_sub(lhs)
        && slack >= 0
    {
        return min_pair > slack.unsigned_abs();
    }

    false
}

fn branch_rest_span(
    terms: &[(u32, i64)],
    probe_col: u32,
    ws: &working::Working,
    branch_map: &BTreeMap<u32, (i64, i64)>,
) -> Option<(i128, i128, u32, u32)> {
    let mut least = 0_i128;
    let mut most = 0_i128;
    let mut open_least = 0_u32;
    let mut open_most = 0_u32;

    for &(s, a) in terms {
        if a == 0 || s == probe_col {
            continue;
        }
        let idx = usize::try_from(s).ok()?;
        let (&b, &o) = (ws.boxes.get(idx)?, ws.opens.get(idx)?);
        let (lo, hi, lo_open, hi_open) = if let Some(&(blo, bhi)) = branch_map.get(&s) {
            (blo, bhi, false, false)
        } else {
            (b.lower(), b.upper(), o.lower_open, o.upper_open)
        };
        let a_i = i128::from(a);
        if a > 0 {
            if lo_open {
                open_least = open_least.saturating_add(1);
            } else {
                least = least.checked_add(a_i.checked_mul(i128::from(lo))?)?;
            }
            if hi_open {
                open_most = open_most.saturating_add(1);
            } else {
                most = most.checked_add(a_i.checked_mul(i128::from(hi))?)?;
            }
        } else {
            if hi_open {
                open_least = open_least.saturating_add(1);
            } else {
                least = least.checked_add(a_i.checked_mul(i128::from(hi))?)?;
            }
            if lo_open {
                open_most = open_most.saturating_add(1);
            } else {
                most = most.checked_add(a_i.checked_mul(i128::from(lo))?)?;
            }
        }
    }

    Some((least, most, open_least, open_most))
}

/// Savelsbergh residual-activity coefficient lifting on inequalities incident to `probe_col`.
pub(super) fn lift_probed_row_coefficients(
    ws: &mut working::Working,
    probe_col: u32,
    c0: &[disjunctive::BranchChange],
    c1: &[disjunctive::BranchChange],
    acceptance: space::Acceptance,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> bool {
    if matches!(acceptance, space::Acceptance::Refusing) {
        return false;
    }
    let Some(inc) = ws.row_inc.get(probe_col as usize).cloned() else {
        return false;
    };
    let mut map0: BTreeMap<u32, (i64, i64)> = BTreeMap::new();
    for ch in c0 {
        map0.insert(ch.col, (ch.lower, ch.upper));
    }
    let mut map1: BTreeMap<u32, (i64, i64)> = BTreeMap::new();
    for ch in c1 {
        map1.insert(ch.col, (ch.lower, ch.upper));
    }

    let mut progress = false;
    for r_idx in inc {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            break;
        }
        let Some(row) = ws.rows.get(r_idx).cloned() else {
            continue;
        };
        if !row.live || row.guard == working::Guard::Protected || row.shadow_of_indicator.is_some()
        {
            continue;
        }
        if row.lower.is_some() && row.upper.is_some() {
            continue;
        }
        // Restrict residual-activity lifting to all-integer rows so continuous/mixed VUB rows
        // retain their exact LP coupling and binary link coefficients.
        let all_integer = row.terms.iter().all(|&(s, _)| {
            ws.kinds
                .get(s as usize)
                .copied()
                .is_some_and(|k| matches!(k, problem::column::Integrality::Integer))
        });
        if !all_integer {
            continue;
        }
        let Some(&(_, a_y)) = row.terms.iter().find(|&&(s, _)| s == probe_col) else {
            continue;
        };
        if a_y == 0 {
            continue;
        }
        clock.record(
            clock::CounterFamily::Detection,
            u64::try_from(row.terms.len().div_ceil(8).max(1)).unwrap_or(1),
        );

        let a_y_i = i128::from(a_y);
        let abs_ay = a_y_i.abs();
        let mut new_a: Option<i64> = None;
        let mut new_lo = row.lower;
        let mut new_hi = row.upper;

        if let (None, Some(u)) = (row.lower, row.upper) {
            if a_y > 0
                && let Some((_, most0, _, open_most0)) =
                    branch_rest_span(&row.terms, probe_col, ws, &map0)
                && open_most0 == 0
                && let Some(slack) = u.checked_sub(most0)
                && slack > 0
            {
                let lift = slack.min(abs_ay);
                if let (Some(na), Some(nu)) = (a_y_i.checked_sub(lift), u.checked_sub(lift))
                    && math::side_fits(nu)
                    && let Ok(na64) = i64::try_from(na)
                    && (na64 == 0 || domain::Coefficient::admits(na))
                {
                    new_a = Some(na64);
                    new_hi = Some(nu);
                }
            } else if a_y < 0
                && let Some((_, most1, _, open_most1)) =
                    branch_rest_span(&row.terms, probe_col, ws, &map1)
                && open_most1 == 0
                && let Some(u_minus_ay) = u.checked_sub(a_y_i)
                && let Some(slack) = u_minus_ay.checked_sub(most1)
                && slack > 0
            {
                let lift = slack.min(abs_ay);
                if let Some(na) = a_y_i.checked_add(lift)
                    && let Ok(na64) = i64::try_from(na)
                    && (na64 == 0 || domain::Coefficient::admits(na))
                {
                    new_a = Some(na64);
                }
            }
        } else if let (Some(l), None) = (row.lower, row.upper) {
            if a_y < 0
                && let Some((least0, _, open_least0, _)) =
                    branch_rest_span(&row.terms, probe_col, ws, &map0)
                && open_least0 == 0
                && let Some(slack) = least0.checked_sub(l)
                && slack > 0
            {
                let lift = slack.min(abs_ay);
                if let (Some(na), Some(nl)) = (a_y_i.checked_add(lift), l.checked_add(lift))
                    && math::side_fits(nl)
                    && let Ok(na64) = i64::try_from(na)
                    && (na64 == 0 || domain::Coefficient::admits(na))
                {
                    new_a = Some(na64);
                    new_lo = Some(nl);
                }
            } else if a_y > 0
                && let Some((least1, _, open_least1, _)) =
                    branch_rest_span(&row.terms, probe_col, ws, &map1)
                && open_least1 == 0
                && let Some(l_minus_ay) = l.checked_sub(a_y_i)
                && let Some(slack) = least1.checked_sub(l_minus_ay)
                && slack > 0
            {
                let lift = slack.min(abs_ay);
                if let Some(na) = a_y_i.checked_sub(lift)
                    && let Ok(na64) = i64::try_from(na)
                    && (na64 == 0 || domain::Coefficient::admits(na))
                {
                    new_a = Some(na64);
                }
            }
        }

        let Some(na64) = new_a else {
            continue;
        };
        if na64 == a_y || na64 == 0 {
            continue;
        }
        let mut next_terms = Vec::with_capacity(row.terms.len());
        for &(s, c) in &row.terms {
            if s == probe_col {
                if na64 != 0 {
                    next_terms.push((s, na64));
                }
            } else {
                next_terms.push((s, c));
            }
        }
        if let Some(row_mut) = ws.rows.get_mut(r_idx) {
            row_mut.lower = new_lo;
            row_mut.upper = new_hi;
        }
        ws.replace_row_terms(r_idx, next_terms);
        ws.counts.coeffs_tightened = ws.counts.coeffs_tightened.saturating_add(1);
        if let Some(row_id) = row.orig_id {
            ws.records.push(record::Record::CoefficientTightened {
                row: row_id,
                column: problem::column::Id::new(probe_col),
                coeff: na64,
            });
        }
        progress = true;
    }

    progress
}
