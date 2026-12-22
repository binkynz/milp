//! Dominated column detection and fixing under ROI pacing and metered headroom proofs.
//!
//! # References
//!
//! - Tobias Achterberg, Robert E. Bixby, Zonghao Gu, Edward Rothberg, and Dieter
//!   Weninger (2020). Presolve reductions in mixed integer programming. INFORMS
//!   Journal on Computing 32(2):473-506.

mod headroom;
mod shift;

use std::collections::BTreeMap;

use milp_core::{clock, problem, space};
use milp_model::policy;

use super::super::{math, record, working};
use super::{self as reduce};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DomStep {
    NoFix,
    Fixed,
    Stop,
}

struct DomPacing<'a> {
    eligible: &'a mut [Option<bool>],
    row_span_cache: &'a mut BTreeMap<usize, Option<math::Span>>,
    row_stamp: &'a mut Vec<u32>,
    cur_stamp: &'a mut u32,
    lock_terms: &'a mut Vec<(u32, i64)>,
    dom_base_wu: u64,
    dom_yield_credit: u64,
    last_yield_wu: u64,
    start_sub: u64,
    probing_roi: policy::Switch,
    open_only: bool,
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
        let inc_work = ws.inc.ind_lit_inc.get(idx).map_or(0, Vec::len)
            + ws.inc.ind_pay_inc.get(idx).map_or(0, Vec::len)
            + ws.inc.card_inc.get(idx).map_or(0, Vec::len);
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

/// Fixes columns dominated by another column under the supplied ROI pacing policy.
///
/// When `open_only` is `true`, only open-ended dominators are accepted; when `false`, bounded
/// dominators proved via activity headroom are also checked.
pub(crate) fn fix_dominated_cols_with_policy(
    ws: &mut working::Working,
    acceptance: space::Acceptance,
    probing_roi: policy::Switch,
    open_only: bool,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<bool, record::Contradiction> {
    if matches!(acceptance, space::Acceptance::Refusing) {
        return Ok(false);
    }
    let num_cols = ws.cols.boxes.len();
    let mut eligible = vec![None; num_cols];
    if open_only {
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
                .cols
                .opens
                .get(idx)
                .is_some_and(|o| o.upper_open || o.lower_open);
            scan_work = scan_work.saturating_add(1);
            if open_any {
                let inc_work = ws.inc.ind_lit_inc.get(idx).map_or(0, Vec::len)
                    + ws.inc.ind_pay_inc.get(idx).map_or(0, Vec::len)
                    + ws.inc.card_inc.get(idx).map_or(0, Vec::len);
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

    let mut row_stamp = vec![0_u32; ws.form.rows.len()];
    let mut cur_stamp = 0_u32;
    let mut lock_terms = Vec::new();
    let mut row_span_cache: BTreeMap<usize, Option<math::Span>> = BTreeMap::new();
    let mut pacing = DomPacing {
        eligible: &mut eligible,
        row_span_cache: &mut row_span_cache,
        row_stamp: &mut row_stamp,
        cur_stamp: &mut cur_stamp,
        lock_terms: &mut lock_terms,
        dom_base_wu,
        dom_yield_credit: 0,
        last_yield_wu: 0,
        start_sub,
        probing_roi,
        open_only,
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
        let (Some(&b_i), Some(&o_i), Some(&k_i)) = (
            ws.cols.boxes.get(c_i),
            ws.cols.opens.get(c_i),
            ws.cols.kinds.get(c_i),
        ) else {
            continue;
        };
        if o_i.lower_open && o_i.upper_open {
            continue;
        }

        let Some(locking) =
            headroom::find_shortest_locking_rows_metered(ws, c_i, col_i, cancel, clock)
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

pub(super) fn flush_dom_cand_work(cand_work: &mut usize, clock: &mut clock::DetClock) {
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
    let Some(row_ref) = ws.form.rows.get(lock_r) else {
        return Ok(DomStep::NoFix);
    };
    let mut lock_terms = std::mem::take(pacing.lock_terms);
    lock_terms.clear();
    lock_terms.extend_from_slice(&row_ref.terms);
    let r_lo = row_ref.lower;
    let r_hi = row_ref.upper;
    let r_guard = shift::row_guard(row_ref);
    clock.record(
        clock::CounterFamily::Detection,
        u64::try_from(lock_terms.len().div_ceil(8).max(1)).unwrap_or(1),
    );
    let obj_cost = ws.form.objectives.len().max(1);
    let mut cand_work = 0_usize;
    let mut outcome = DomStep::NoFix;

    for (term_idx, &(col_j, a_j)) in lock_terms.iter().enumerate() {
        cand_work = cand_work.saturating_add(1);
        if term_idx.is_multiple_of(8) || cand_work >= 16 {
            flush_dom_cand_work(&mut cand_work, clock);
            if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
                outcome = DomStep::Stop;
                break;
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
                outcome = DomStep::Stop;
                break;
            }
        }
        if col_j == col_i || a_j == 0 {
            continue;
        }
        let c_j = col_j as usize;
        if !pacing.is_eligible(ws, c_j, clock) {
            continue;
        }
        let Some(&k_j) = ws.cols.kinds.get(c_j) else {
            continue;
        };
        if matches!(k_i, problem::column::Integrality::Continuous)
            && matches!(k_j, problem::column::Integrality::Integer)
        {
            continue;
        }
        if !shift::row_delta_compatible(r_lo, r_hi, r_guard, a_i, a_j, shift) {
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
        match headroom::dominator_headroom_ok(
            ws,
            shift,
            (col_i, col_j),
            pacing.open_only,
            pacing.row_span_cache,
            cancel,
            clock,
        ) {
            None => {
                outcome = DomStep::Stop;
                break;
            }
            Some(false) => continue,
            Some(true) => {}
        }
        let mut stamp_pair = (&mut *pacing.row_stamp, &mut *pacing.cur_stamp);
        match shift::shift_dominates(ws, col_i, col_j, shift, &mut stamp_pair, cancel, clock) {
            None => {
                outcome = DomStep::Stop;
                break;
            }
            Some(false) => continue,
            Some(true) => {}
        }

        match ws.fix_column(col_i, target, record::Fixing::Dual, None) {
            working::BoundUpdate::Infeasible => {
                *pacing.lock_terms = lock_terms;
                return Err(ws.log.contradiction.clone().unwrap_or(
                    record::Contradiction::Column {
                        column: problem::column::Id::new(col_i),
                        row: None,
                    },
                ));
            }
            working::BoundUpdate::Updated => {
                invalidate_incident_row_spans(ws, c_i, pacing.row_span_cache);
                if let Some(flag) = pacing.eligible.get_mut(c_i) {
                    *flag = Some(false);
                }
                ws.xform.dominated.push((col_i, target));
                ws.log.records.push(record::Record::ColumnDominated {
                    column: problem::column::Id::new(col_i),
                    value: target,
                });
                pacing.dom_yield_credit = pacing.dom_yield_credit.saturating_add(512);
                pacing.last_yield_wu = clock::DetClock::sub_ticks_to_work_units(
                    clock.spent_sub_ticks().saturating_sub(pacing.start_sub),
                );
                outcome = DomStep::Fixed;
                break;
            }
            working::BoundUpdate::Unchanged => {
                outcome = DomStep::NoFix;
                break;
            }
        }
    }
    if !matches!(outcome, DomStep::Fixed | DomStep::Stop) {
        flush_dom_cand_work(&mut cand_work, clock);
    }
    *pacing.lock_terms = lock_terms;

    Ok(outcome)
}

fn invalidate_incident_row_spans(
    ws: &working::Working,
    col_idx: usize,
    cache: &mut BTreeMap<usize, Option<math::Span>>,
) {
    if let Some(inc) = ws.inc.row_inc.get(col_idx) {
        for &r_idx in inc {
            cache.remove(&r_idx);
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DominanceShift {
    DecreaseFirst,
    IncreaseFirst,
}

fn is_col_eligible_for_dominance(ws: &working::Working, idx: usize) -> bool {
    if ws.cols.eliminated.get(idx).copied().unwrap_or(true)
        || ws.cols.col_guards.get(idx).copied() != Some(working::Guard::Open)
        || ws.cols.level_cols.get(idx).copied().unwrap_or(false)
        || reduce::has_live_indicator_or_card(ws, idx)
    {
        return false;
    }
    let (Some(&b), Some(&o)) = (ws.cols.boxes.get(idx), ws.cols.opens.get(idx)) else {
        return false;
    };

    !(o.both_bounded() && b.is_fixed())
}

fn dominates_all_objectives(ws: &working::Working, better_col: u32, worse_col: u32) -> bool {
    ws.form.objectives.iter().all(|obj| {
        let c_better = obj.terms.get(&better_col).copied().unwrap_or(0);
        let c_worse = obj.terms.get(&worse_col).copied().unwrap_or(0);
        c_better <= c_worse
    })
}
