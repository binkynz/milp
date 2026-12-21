//! Metered locking-row lookup and activity headroom proofs for column dominance.

use std::collections::BTreeMap;

use milp_core::{clock, domain, problem};

use super::super::super::{math, working};
use super::super::{self as reduce, witness};

pub(super) fn dominator_headroom_ok(
    ws: &working::Working,
    shift: super::DominanceShift,
    (col_i, col_j): (u32, u32),
    scope: super::DominanceScope,
    row_span_cache: &mut BTreeMap<usize, Option<math::Span>>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Option<bool> {
    let (c_i, c_j) = (col_i as usize, col_j as usize);
    let (Some(&b_i), Some(&k_i)) = (ws.cols.boxes.get(c_i), ws.cols.kinds.get(c_i)) else {
        return Some(false);
    };
    let (Some(&b_j), Some(&o_j), Some(&k_j)) = (
        ws.cols.boxes.get(c_j),
        ws.cols.opens.get(c_j),
        ws.cols.kinds.get(c_j),
    ) else {
        return Some(false);
    };
    let target_sum = match shift {
        super::DominanceShift::DecreaseFirst => {
            if o_j.upper_open {
                return Some(true);
            }
            if matches!(scope, super::DominanceScope::OpenOnly) {
                return Some(false);
            }
            i128::from(b_j.upper()).checked_add(i128::from(b_i.lower()))
        }
        super::DominanceShift::IncreaseFirst => {
            if o_j.lower_open {
                return Some(true);
            }
            if matches!(scope, super::DominanceScope::OpenOnly) {
                return Some(false);
            }
            i128::from(b_j.lower()).checked_add(i128::from(b_i.upper()))
        }
    };
    let Some(target_sum) = target_sum else {
        return Some(false);
    };
    let pair_integrality = if matches!(k_i, problem::column::Integrality::Integer)
        && matches!(k_j, problem::column::Integrality::Integer)
    {
        DominancePairIntegrality::BothInteger
    } else {
        DominancePairIntegrality::Mixed
    };

    let (Some(inc_i), Some(inc_j)) = (ws.inc.row_inc.get(c_i), ws.inc.row_inc.get(c_j)) else {
        return Some(false);
    };
    let shorter = if inc_i.len() <= inc_j.len() {
        inc_i
    } else {
        inc_j
    };
    let mut merge_work = 0_usize;
    for &r_idx in shorter {
        merge_work = merge_work.saturating_add(1);
        if merge_work >= 16 {
            super::flush_dom_cand_work(&mut merge_work, clock);
            if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
                return None;
            }
        }
        let Some(row) = ws.form.rows.get(r_idx) else {
            continue;
        };
        if !row.live {
            continue;
        }
        merge_work = merge_work.saturating_add(4);
        let a_i = reduce::row_coeff(&row.terms, col_i);
        let a_j = reduce::row_coeff(&row.terms, col_j);
        if a_i == 0 || a_j == 0 {
            continue;
        }
        let ok = headroom_row_proves(
            ws,
            &HeadroomRowCtx {
                shift,
                r_idx,
                col_i,
                a_i,
                col_j,
                a_j,
                pair_integrality,
                target_sum,
            },
            row_span_cache,
            clock,
        );
        if ok {
            super::flush_dom_cand_work(&mut merge_work, clock);
            return Some(true);
        }
    }
    super::flush_dom_cand_work(&mut merge_work, clock);

    Some(false)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DominancePairIntegrality {
    BothInteger,
    Mixed,
}

struct HeadroomRowCtx {
    shift: super::DominanceShift,
    r_idx: usize,
    col_i: u32,
    a_i: i64,
    col_j: u32,
    a_j: i64,
    pair_integrality: DominancePairIntegrality,
    target_sum: i128,
}

fn remainder_min_activity(
    ws: &working::Working,
    terms: &[(u32, i64)],
    span: math::Span,
    col_i: u32,
    adj_i: i64,
    col_j: u32,
    adj_j: i64,
) -> Option<i128> {
    let a_i = reduce::row_coeff(terms, col_i);
    let a_j = reduce::row_coeff(terms, col_j);
    let mut rem = span.least;
    let mut open_cnt = span.open_least;

    for &(s, old_a, new_a) in &[(col_i, a_i, adj_i), (col_j, a_j, adj_j)] {
        let idx = usize::try_from(s).ok()?;
        let (&b, &o) = (ws.cols.boxes.get(idx)?, ws.cols.opens.get(idx)?);
        let (old_open, old_val) = if old_a > 0 {
            (
                o.lower_open,
                i128::from(old_a).checked_mul(i128::from(b.lower())),
            )
        } else if old_a < 0 {
            (
                o.upper_open,
                i128::from(old_a).checked_mul(i128::from(b.upper())),
            )
        } else {
            (false, Some(0))
        };
        if old_open {
            open_cnt = open_cnt.checked_sub(1)?;
        } else {
            rem = rem.checked_sub(old_val?)?;
        }
        let (new_open, new_val) = if new_a > 0 {
            (
                o.lower_open,
                i128::from(new_a).checked_mul(i128::from(b.lower())),
            )
        } else if new_a < 0 {
            (
                o.upper_open,
                i128::from(new_a).checked_mul(i128::from(b.upper())),
            )
        } else {
            (false, Some(0))
        };
        if new_open {
            return None;
        }
        rem = rem.checked_add(new_val?)?;
    }

    (open_cnt == 0).then_some(rem)
}

fn remainder_max_activity(
    ws: &working::Working,
    terms: &[(u32, i64)],
    span: math::Span,
    col_i: u32,
    adj_i: i64,
    col_j: u32,
    adj_j: i64,
) -> Option<i128> {
    let a_i = reduce::row_coeff(terms, col_i);
    let a_j = reduce::row_coeff(terms, col_j);
    let mut rem = span.most;
    let mut open_cnt = span.open_most;

    for &(s, old_a, new_a) in &[(col_i, a_i, adj_i), (col_j, a_j, adj_j)] {
        let idx = usize::try_from(s).ok()?;
        let (&b, &o) = (ws.cols.boxes.get(idx)?, ws.cols.opens.get(idx)?);
        let (old_open, old_val) = if old_a > 0 {
            (
                o.upper_open,
                i128::from(old_a).checked_mul(i128::from(b.upper())),
            )
        } else if old_a < 0 {
            (
                o.lower_open,
                i128::from(old_a).checked_mul(i128::from(b.lower())),
            )
        } else {
            (false, Some(0))
        };
        if old_open {
            open_cnt = open_cnt.checked_sub(1)?;
        } else {
            rem = rem.checked_sub(old_val?)?;
        }
        let (new_open, new_val) = if new_a > 0 {
            (
                o.upper_open,
                i128::from(new_a).checked_mul(i128::from(b.upper())),
            )
        } else if new_a < 0 {
            (
                o.lower_open,
                i128::from(new_a).checked_mul(i128::from(b.lower())),
            )
        } else {
            (false, Some(0))
        };
        if new_open {
            return None;
        }
        rem = rem.checked_add(new_val?)?;
    }

    (open_cnt == 0).then_some(rem)
}

fn headroom_row_proves(
    ws: &working::Working,
    ctx: &HeadroomRowCtx,
    row_span_cache: &mut BTreeMap<usize, Option<math::Span>>,
    clock: &mut clock::DetClock,
) -> bool {
    let HeadroomRowCtx {
        shift,
        r_idx,
        col_i,
        a_i,
        col_j,
        a_j,
        pair_integrality,
        target_sum,
    } = *ctx;
    let Some(row) = ws.form.rows.get(r_idx) else {
        return false;
    };
    let check_bound = |rhs: i128, m_i: i128, side: domain::Side| -> bool {
        match (pair_integrality, side) {
            (DominancePairIntegrality::BothInteger, domain::Side::Upper) => {
                math::RowMath::floor_div(rhs, m_i).is_some_and(|bound| bound <= target_sum)
            }
            (DominancePairIntegrality::BothInteger, domain::Side::Lower) => {
                math::RowMath::ceil_div(rhs, m_i).is_some_and(|bound| bound >= target_sum)
            }
            (DominancePairIntegrality::Mixed, domain::Side::Upper) => {
                target_sum.checked_mul(m_i).is_some_and(|lim| rhs <= lim)
            }
            (DominancePairIntegrality::Mixed, domain::Side::Lower) => {
                target_sum.checked_mul(m_i).is_some_and(|lim| rhs >= lim)
            }
        }
    };

    match shift {
        super::DominanceShift::DecreaseFirst => {
            if a_i > 0
                && a_j > 0
                && let Some(u) = row.upper
                && let Some(span) = witness::cached_row_span(ws, r_idx, row_span_cache, clock)
            {
                let m = a_i.min(a_j);
                if let Some(rem_min) =
                    remainder_min_activity(ws, &row.terms, span, col_i, a_i - m, col_j, a_j - m)
                    && let Some(rhs) = u.checked_sub(rem_min)
                    && check_bound(rhs, i128::from(m), domain::Side::Upper)
                {
                    return true;
                }
            }
            if a_i < 0
                && a_j < 0
                && let Some(l) = row.lower
                && let Some(span) = witness::cached_row_span(ws, r_idx, row_span_cache, clock)
                && let Some(neg_i) = a_i.checked_neg()
                && let Some(neg_j) = a_j.checked_neg()
            {
                let m = neg_i.min(neg_j);
                if let Some(rem_max) =
                    remainder_max_activity(ws, &row.terms, span, col_i, a_i + m, col_j, a_j + m)
                    && let Some(rhs) = rem_max.checked_sub(l)
                    && check_bound(rhs, i128::from(m), domain::Side::Upper)
                {
                    return true;
                }
            }
        }
        super::DominanceShift::IncreaseFirst => {
            if a_i > 0
                && a_j > 0
                && let Some(l) = row.lower
                && let Some(span) = witness::cached_row_span(ws, r_idx, row_span_cache, clock)
            {
                let m = a_i.min(a_j);
                if let Some(rem_max) =
                    remainder_max_activity(ws, &row.terms, span, col_i, a_i - m, col_j, a_j - m)
                    && let Some(lhs) = l.checked_sub(rem_max)
                    && check_bound(lhs, i128::from(m), domain::Side::Lower)
                {
                    return true;
                }
            }
            if a_i < 0
                && a_j < 0
                && let Some(u) = row.upper
                && let Some(span) = witness::cached_row_span(ws, r_idx, row_span_cache, clock)
                && let Some(neg_i) = a_i.checked_neg()
                && let Some(neg_j) = a_j.checked_neg()
            {
                let m = neg_i.min(neg_j);
                if let Some(rem_min) =
                    remainder_min_activity(ws, &row.terms, span, col_i, a_i + m, col_j, a_j + m)
                    && let Some(lhs) = rem_min.checked_sub(u)
                    && check_bound(lhs, i128::from(m), domain::Side::Lower)
                {
                    return true;
                }
            }
        }
    }
    false
}

pub(super) struct LockingRows {
    pub(super) down: Option<(usize, i64)>,
    pub(super) up: Option<(usize, i64)>,
}

pub(super) fn find_shortest_locking_rows_metered(
    ws: &working::Working,
    c_i: usize,
    col_i: u32,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Option<LockingRows> {
    let mut best_down: Option<(usize, usize, i64)> = None;
    let mut best_up: Option<(usize, usize, i64)> = None;
    let mut best_any: Option<(usize, usize, i64)> = None;
    let Some(inc) = ws.inc.row_inc.get(c_i) else {
        return Some(LockingRows {
            down: None,
            up: None,
        });
    };

    let mut scan_work = 0_usize;
    for &r_idx in inc {
        scan_work = scan_work.saturating_add(1);
        if scan_work >= 16 {
            clock.record(
                clock::CounterFamily::Detection,
                u64::try_from(scan_work.div_ceil(4)).unwrap_or(1),
            );
            scan_work = 0;
            if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
                return None;
            }
        }
        let Some(row) = ws.form.rows.get(r_idx) else {
            continue;
        };
        if !row.live {
            continue;
        }
        scan_work = scan_work.saturating_add(2);
        let a_i = reduce::row_coeff(&row.terms, col_i);
        if a_i == 0 {
            continue;
        }
        let len = row.terms.len();
        if best_any.is_none_or(|(b_len, b_r, _)| (len, r_idx) < (b_len, b_r)) {
            best_any = Some((len, r_idx, a_i));
        }
        let is_eq_or_prot = (row.lower.is_some() && row.upper.is_some())
            || row.guard == working::Guard::Protected
            || row.shadow_of_indicator.is_some();
        let locks_down =
            is_eq_or_prot || (row.upper.is_some() && a_i < 0) || (row.lower.is_some() && a_i > 0);
        let locks_up =
            is_eq_or_prot || (row.upper.is_some() && a_i > 0) || (row.lower.is_some() && a_i < 0);

        if locks_down && best_down.is_none_or(|(b_len, b_r, _)| (len, r_idx) < (b_len, b_r)) {
            best_down = Some((len, r_idx, a_i));
        }
        if locks_up && best_up.is_none_or(|(b_len, b_r, _)| (len, r_idx) < (b_len, b_r)) {
            best_up = Some((len, r_idx, a_i));
        }
    }
    if scan_work > 0 {
        clock.record(
            clock::CounterFamily::Detection,
            u64::try_from(scan_work.div_ceil(4)).unwrap_or(1),
        );
    }

    Some(LockingRows {
        down: best_down.or(best_any).map(|(_, r, a)| (r, a)),
        up: best_up.or(best_any).map(|(_, r, a)| (r, a)),
    })
}
