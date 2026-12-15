//! Dominated column detection and fixing under ROI pacing and metered headroom proofs.
//!
//! # References
//!
//! - Tobias Achterberg, Robert E. Bixby, Zonghao Gu, Edward Rothberg, and Dieter
//!   Weninger (2020). Presolve reductions in mixed integer programming. INFORMS
//!   Journal on Computing 32(2):473-506.

use std::cmp::Ordering;

use milp_core::{clock, domain, problem, space};

use super::{math, record, reduce, reduce_witness, working};
use crate::policy;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DominanceScope {
    OpenOnly,
    OpenAndBounded,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DomStep {
    NoFix,
    Fixed,
    Stop,
}

struct DomPacing<'a> {
    eligible: &'a mut [Option<bool>],
    row_span_cache: &'a mut Vec<Option<Option<math::Span>>>,
    row_stamp: &'a mut Vec<u32>,
    cur_stamp: &'a mut u32,
    dom_base_wu: u64,
    dom_yield_credit: u64,
    last_yield_wu: u64,
    start_sub: u64,
    probing_roi: policy::Switch,
    scope: DominanceScope,
}

impl DomPacing<'_> {
    fn is_eligible(
        &mut self,
        ws: &working::Working,
        idx: usize,
        clock: &mut clock::DetClock,
    ) -> bool {
        if let Some(Some(flag)) = self.eligible.get(idx).copied() {
            return flag;
        }
        let inc_work = ws.ind_lit_inc.get(idx).map_or(0, Vec::len)
            + ws.ind_pay_inc.get(idx).map_or(0, Vec::len)
            + ws.card_inc.get(idx).map_or(0, Vec::len);
        clock.record(
            clock::CounterFamily::Detection,
            u64::try_from(inc_work.saturating_add(1).div_ceil(8)).unwrap_or(1),
        );
        let flag = is_col_eligible_for_dominance(ws, idx);
        if let Some(slot) = self.eligible.get_mut(idx) {
            *slot = Some(flag);
        }
        flag
    }
}

pub(crate) fn fix_dominated_cols_with_policy(
    ws: &mut working::Working,
    acceptance: space::Acceptance,
    probing_roi: policy::Switch,
    scope: DominanceScope,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<bool, record::Contradiction> {
    if matches!(acceptance, space::Acceptance::Refusing) {
        return Ok(false);
    }
    let num_cols = ws.boxes.len();
    let mut eligible = vec![None; num_cols];
    if matches!(scope, DominanceScope::OpenOnly) {
        let mut any_open_dom = false;
        let mut scan_work = 0_usize;
        for idx in 0..num_cols {
            if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
                if scan_work > 0 {
                    clock.record(
                        clock::CounterFamily::Detection,
                        u64::try_from(scan_work.div_ceil(8)).unwrap_or(1),
                    );
                }
                return Ok(false);
            }
            let open_any = ws
                .opens
                .get(idx)
                .is_some_and(|o| o.upper_open || o.lower_open);
            scan_work = scan_work.saturating_add(1);
            if open_any {
                let inc_work = ws.ind_lit_inc.get(idx).map_or(0, Vec::len)
                    + ws.ind_pay_inc.get(idx).map_or(0, Vec::len)
                    + ws.card_inc.get(idx).map_or(0, Vec::len);
                scan_work = scan_work.saturating_add(inc_work);
                let flag = is_col_eligible_for_dominance(ws, idx);
                if let Some(slot) = eligible.get_mut(idx) {
                    *slot = Some(flag);
                }
                if flag {
                    any_open_dom = true;
                    break;
                }
            }
            if scan_work >= 64 {
                clock.record(
                    clock::CounterFamily::Detection,
                    u64::try_from(scan_work.div_ceil(8)).unwrap_or(1),
                );
                scan_work = 0;
            }
        }
        if scan_work > 0 {
            clock.record(
                clock::CounterFamily::Detection,
                u64::try_from(scan_work.div_ceil(8)).unwrap_or(1),
            );
        }
        if !any_open_dom {
            return Ok(false);
        }
    }
    let dom_base_wu =
        1_024_u64.saturating_add(math::effective_presolve_nnz(ws.total_live_nnz()) / 32);
    let start_sub = clock.spent_sub_ticks();
    let mut progress = false;

    let mut row_stamp = vec![0_u32; ws.rows.len()];
    let mut cur_stamp = 0_u32;
    let mut row_span_cache: Vec<Option<Option<math::Span>>> = vec![None; ws.rows.len()];
    let mut pacing = DomPacing {
        eligible: &mut eligible,
        row_span_cache: &mut row_span_cache,
        row_stamp: &mut row_stamp,
        cur_stamp: &mut cur_stamp,
        dom_base_wu,
        dom_yield_credit: 0,
        last_yield_wu: 0,
        start_sub,
        probing_roi,
        scope,
    };

    for c_i in 0..num_cols {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            return Ok(progress);
        }
        let spent_wu = clock::DetClock::sub_ticks_to_work_units(
            clock.spent_sub_ticks().saturating_sub(pacing.start_sub),
        );
        if !math::roi_budget_allows(
            spent_wu,
            pacing.dom_base_wu,
            pacing.dom_yield_credit,
            pacing.last_yield_wu,
            pacing.probing_roi,
        ) {
            return Ok(progress);
        }
        let Ok(col_i) = u32::try_from(c_i) else {
            break;
        };
        if !pacing.is_eligible(ws, c_i, clock) {
            continue;
        }
        let (Some(&b_i), Some(&o_i), Some(&k_i)) =
            (ws.boxes.get(c_i), ws.opens.get(c_i), ws.kinds.get(c_i))
        else {
            continue;
        };
        if o_i.lower_open && o_i.upper_open {
            continue;
        }

        let Some(locking) = find_shortest_locking_rows_metered(ws, c_i, col_i, cancel, clock)
        else {
            return Ok(progress);
        };

        for (shift, target_opt, lock_opt) in [
            (
                DominanceShift::DecreaseFirst,
                (!o_i.lower_open).then_some(b_i.lower()),
                locking.down,
            ),
            (
                DominanceShift::IncreaseFirst,
                (!o_i.upper_open).then_some(b_i.upper()),
                locking.up,
            ),
        ] {
            let (Some(target), Some(lock)) = (target_opt, lock_opt) else {
                continue;
            };
            match try_dominate_direction(
                ws,
                (col_i, target, k_i),
                shift,
                lock,
                &mut pacing,
                cancel,
                clock,
            )? {
                DomStep::Fixed => {
                    progress = true;
                    break;
                }
                DomStep::Stop => return Ok(progress),
                DomStep::NoFix => {}
            }
        }
    }

    Ok(progress)
}

fn flush_dom_cand_work(cand_work: &mut usize, clock: &mut clock::DetClock) {
    if *cand_work > 0 {
        clock.record(
            clock::CounterFamily::Detection,
            u64::try_from(cand_work.div_ceil(8)).unwrap_or(1),
        );
        *cand_work = 0;
    }
}

fn try_dominate_direction(
    ws: &mut working::Working,
    col_info: (u32, i64, problem::column::Integrality),
    shift: DominanceShift,
    lock: (usize, i64),
    pacing: &mut DomPacing<'_>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<DomStep, record::Contradiction> {
    let (col_i, target, k_i) = col_info;
    let c_i = col_i as usize;
    let (lock_r, a_i) = lock;
    let Some(row_ref) = ws.rows.get(lock_r) else {
        return Ok(DomStep::NoFix);
    };
    let lock_terms = row_ref.terms.clone();
    let r_lo = row_ref.lower;
    let r_hi = row_ref.upper;
    let r_guard = row_guard(row_ref);
    clock.record(
        clock::CounterFamily::Detection,
        u64::try_from(lock_terms.len().div_ceil(8).max(1)).unwrap_or(1),
    );
    let obj_cost = ws.objectives.len().max(1);
    let mut cand_work = 0_usize;

    for (term_idx, &(col_j, a_j)) in lock_terms.iter().enumerate() {
        cand_work = cand_work.saturating_add(1);
        if term_idx.is_multiple_of(8) || cand_work >= 16 {
            flush_dom_cand_work(&mut cand_work, clock);
            if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
                return Ok(DomStep::Stop);
            }
            let spent_wu = clock::DetClock::sub_ticks_to_work_units(
                clock.spent_sub_ticks().saturating_sub(pacing.start_sub),
            );
            if !math::roi_budget_allows(
                spent_wu,
                pacing.dom_base_wu,
                pacing.dom_yield_credit,
                pacing.last_yield_wu,
                pacing.probing_roi,
            ) {
                return Ok(DomStep::Stop);
            }
        }
        if col_j == col_i || a_j == 0 {
            continue;
        }
        let c_j = col_j as usize;
        if !pacing.is_eligible(ws, c_j, clock) {
            continue;
        }
        let Some(&k_j) = ws.kinds.get(c_j) else {
            continue;
        };
        if matches!(k_i, problem::column::Integrality::Continuous)
            && matches!(k_j, problem::column::Integrality::Integer)
        {
            continue;
        }
        if !row_delta_compatible(r_lo, r_hi, r_guard, a_i, a_j, shift) {
            continue;
        }
        cand_work = cand_work.saturating_add(obj_cost);
        let obj_ok = match shift {
            DominanceShift::DecreaseFirst => dominates_all_objectives(ws, col_j, col_i),
            DominanceShift::IncreaseFirst => dominates_all_objectives(ws, col_i, col_j),
        };
        if !obj_ok {
            continue;
        }
        flush_dom_cand_work(&mut cand_work, clock);
        match dominator_headroom_ok(
            ws,
            shift,
            (col_i, col_j),
            pacing.scope,
            pacing.row_span_cache,
            cancel,
            clock,
        ) {
            None => return Ok(DomStep::Stop),
            Some(false) => continue,
            Some(true) => {}
        }
        let mut stamp_pair = (&mut *pacing.row_stamp, &mut *pacing.cur_stamp);
        match shift_dominates(ws, col_i, col_j, shift, &mut stamp_pair, cancel, clock) {
            None => return Ok(DomStep::Stop),
            Some(false) => continue,
            Some(true) => {}
        }

        match ws.fix_column(col_i, target, record::Fixing::Dual, None) {
            working::BoundUpdate::Infeasible => {
                return Err(ws
                    .contradiction
                    .clone()
                    .unwrap_or(record::Contradiction::Column {
                        column: problem::column::Id::new(col_i),
                        row: None,
                    }));
            }
            working::BoundUpdate::Updated => {
                invalidate_incident_row_spans(ws, c_i, pacing.row_span_cache);
                if let Some(flag) = pacing.eligible.get_mut(c_i) {
                    *flag = Some(false);
                }
                ws.dominated.push((col_i, target));
                ws.records.push(record::Record::ColumnDominated {
                    column: problem::column::Id::new(col_i),
                    value: target,
                });
                pacing.dom_yield_credit = pacing.dom_yield_credit.saturating_add(512);
                pacing.last_yield_wu = clock::DetClock::sub_ticks_to_work_units(
                    clock.spent_sub_ticks().saturating_sub(pacing.start_sub),
                );
                return Ok(DomStep::Fixed);
            }
            working::BoundUpdate::Unchanged => return Ok(DomStep::NoFix),
        }
    }
    flush_dom_cand_work(&mut cand_work, clock);

    Ok(DomStep::NoFix)
}

fn invalidate_incident_row_spans(
    ws: &working::Working,
    col_idx: usize,
    cache: &mut [Option<Option<math::Span>>],
) {
    if let Some(inc) = ws.row_inc.get(col_idx) {
        for &r_idx in inc {
            if let Some(slot) = cache.get_mut(r_idx) {
                *slot = None;
            }
        }
    }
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
        let (&b, &o) = (ws.boxes.get(idx)?, ws.opens.get(idx)?);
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
        let (&b, &o) = (ws.boxes.get(idx)?, ws.opens.get(idx)?);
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

fn dominator_headroom_ok(
    ws: &working::Working,
    shift: DominanceShift,
    (col_i, col_j): (u32, u32),
    scope: DominanceScope,
    row_span_cache: &mut Vec<Option<Option<math::Span>>>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Option<bool> {
    let (c_i, c_j) = (col_i as usize, col_j as usize);
    let (Some(&b_i), Some(&k_i)) = (ws.boxes.get(c_i), ws.kinds.get(c_i)) else {
        return Some(false);
    };
    let (Some(&b_j), Some(&o_j), Some(&k_j)) =
        (ws.boxes.get(c_j), ws.opens.get(c_j), ws.kinds.get(c_j))
    else {
        return Some(false);
    };
    let target_sum = match shift {
        DominanceShift::DecreaseFirst => {
            if o_j.upper_open {
                return Some(true);
            }
            if matches!(scope, DominanceScope::OpenOnly) {
                return Some(false);
            }
            i128::from(b_j.upper()).checked_add(i128::from(b_i.lower()))
        }
        DominanceShift::IncreaseFirst => {
            if o_j.lower_open {
                return Some(true);
            }
            if matches!(scope, DominanceScope::OpenOnly) {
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

    let (Some(inc_i), Some(inc_j)) = (ws.row_inc.get(c_i), ws.row_inc.get(c_j)) else {
        return Some(false);
    };
    let mut p_i = 0_usize;
    let mut p_j = 0_usize;
    let mut merge_work = 0_usize;
    while p_i < inc_i.len() && p_j < inc_j.len() {
        merge_work = merge_work.saturating_add(1);
        if merge_work >= 16 {
            flush_dom_cand_work(&mut merge_work, clock);
            if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
                return None;
            }
        }
        let (Some(&r_i), Some(&r_j)) = (inc_i.get(p_i), inc_j.get(p_j)) else {
            break;
        };
        match r_i.cmp(&r_j) {
            Ordering::Less => {
                p_i = p_i.saturating_add(1);
            }
            Ordering::Greater => {
                p_j = p_j.saturating_add(1);
            }
            Ordering::Equal => {
                p_i = p_i.saturating_add(1);
                p_j = p_j.saturating_add(1);
                let Some(row) = ws.rows.get(r_i) else {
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
                        r_idx: r_i,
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
                    flush_dom_cand_work(&mut merge_work, clock);
                    return Some(true);
                }
            }
        }
    }
    flush_dom_cand_work(&mut merge_work, clock);

    Some(false)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DominancePairIntegrality {
    BothInteger,
    Mixed,
}

struct HeadroomRowCtx {
    shift: DominanceShift,
    r_idx: usize,
    col_i: u32,
    a_i: i64,
    col_j: u32,
    a_j: i64,
    pair_integrality: DominancePairIntegrality,
    target_sum: i128,
}

fn headroom_row_proves(
    ws: &working::Working,
    ctx: &HeadroomRowCtx,
    row_span_cache: &mut Vec<Option<Option<math::Span>>>,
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
    let Some(row) = ws.rows.get(r_idx) else {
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
        DominanceShift::DecreaseFirst => {
            if a_i > 0
                && a_j > 0
                && let Some(u) = row.upper
                && let Some(span) =
                    reduce_witness::cached_row_span(ws, r_idx, row_span_cache, clock)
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
                && let Some(span) =
                    reduce_witness::cached_row_span(ws, r_idx, row_span_cache, clock)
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
        DominanceShift::IncreaseFirst => {
            if a_i > 0
                && a_j > 0
                && let Some(l) = row.lower
                && let Some(span) =
                    reduce_witness::cached_row_span(ws, r_idx, row_span_cache, clock)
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
                && let Some(span) =
                    reduce_witness::cached_row_span(ws, r_idx, row_span_cache, clock)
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DominanceShift {
    DecreaseFirst,
    IncreaseFirst,
}

fn is_col_eligible_for_dominance(ws: &working::Working, idx: usize) -> bool {
    if ws.eliminated.get(idx).copied().unwrap_or(true)
        || ws.col_guards.get(idx).copied() != Some(working::Guard::Open)
        || ws.level_cols.get(idx).copied().unwrap_or(false)
        || reduce::has_live_indicator_or_card(ws, idx)
    {
        return false;
    }
    let (Some(&b), Some(&o)) = (ws.boxes.get(idx), ws.opens.get(idx)) else {
        return false;
    };

    !(o.both_bounded() && b.is_fixed())
}

struct LockingRows {
    down: Option<(usize, i64)>,
    up: Option<(usize, i64)>,
}

fn find_shortest_locking_rows_metered(
    ws: &working::Working,
    c_i: usize,
    col_i: u32,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Option<LockingRows> {
    let mut best_down: Option<(usize, usize, i64)> = None;
    let mut best_up: Option<(usize, usize, i64)> = None;
    let mut best_any: Option<(usize, usize, i64)> = None;
    let Some(inc) = ws.row_inc.get(c_i) else {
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
        let Some(row) = ws.rows.get(r_idx) else {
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

fn dominates_all_objectives(ws: &working::Working, better_col: u32, worse_col: u32) -> bool {
    ws.objectives.iter().all(|obj| {
        let c_better = obj.terms.get(&better_col).copied().unwrap_or(0);
        let c_worse = obj.terms.get(&worse_col).copied().unwrap_or(0);
        c_better <= c_worse
    })
}

fn row_guard(row: &working::WorkingRow) -> working::Guard {
    if row.guard == working::Guard::Protected || row.shadow_of_indicator.is_some() {
        working::Guard::Protected
    } else {
        working::Guard::Open
    }
}

fn row_delta_compatible(
    lower: Option<i128>,
    upper: Option<i128>,
    guard: working::Guard,
    a_i: i64,
    a_j: i64,
    shift: DominanceShift,
) -> bool {
    let delta = match shift {
        DominanceShift::DecreaseFirst => i128::from(a_j).saturating_sub(i128::from(a_i)),
        DominanceShift::IncreaseFirst => i128::from(a_i).saturating_sub(i128::from(a_j)),
    };
    if matches!(guard, working::Guard::Protected) {
        return delta == 0;
    }
    match (lower, upper) {
        (Some(_), Some(_)) => delta == 0,
        (None, Some(_)) => delta <= 0,
        (Some(_), None) => delta >= 0,
        (None, None) => true,
    }
}

fn shift_dominates(
    ws: &working::Working,
    col_i: u32,
    col_j: u32,
    shift: DominanceShift,
    stamp_state: &mut (&mut Vec<u32>, &mut u32),
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Option<bool> {
    let (row_stamp, cur_stamp) = stamp_state;
    if row_stamp.len() < ws.rows.len() {
        row_stamp.resize(ws.rows.len(), 0);
    }
    if **cur_stamp >= u32::MAX - 2 {
        row_stamp.fill(0);
        **cur_stamp = 0;
    }
    **cur_stamp = cur_stamp.saturating_add(1);
    let stamp = **cur_stamp;

    let mut checked = 0_u64;
    let mut batch = 0_usize;
    for inc_col in [col_i as usize, col_j as usize] {
        let Some(inc) = ws.row_inc.get(inc_col) else {
            continue;
        };
        for &r_idx in inc {
            batch = batch.saturating_add(1);
            if batch >= 8 {
                clock.record(clock::CounterFamily::Detection, checked.max(1));
                checked = 0;
                batch = 0;
                if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
                    return None;
                }
            }
            let Some(st) = row_stamp.get_mut(r_idx) else {
                continue;
            };
            if *st == stamp {
                continue;
            }
            *st = stamp;
            let Some(row) = ws.rows.get(r_idx) else {
                continue;
            };
            if !row.live {
                continue;
            }
            let a_i = reduce::row_coeff(&row.terms, col_i);
            let a_j = reduce::row_coeff(&row.terms, col_j);
            if a_i == 0 && a_j == 0 {
                continue;
            }
            checked = checked.saturating_add(1);
            if !row_delta_compatible(row.lower, row.upper, row_guard(row), a_i, a_j, shift) {
                clock.record(clock::CounterFamily::Detection, checked.max(1));
                return Some(false);
            }
        }
    }
    if checked > 0 || batch > 0 {
        clock.record(clock::CounterFamily::Detection, checked.max(1));
    }

    Some(true)
}
