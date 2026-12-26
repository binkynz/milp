//! Dominated column detection and fixing under ROI pacing and metered headroom proofs.
//!
//! # References
//!
//! - Tobias Achterberg, Robert E. Bixby, Zonghao Gu, Edward Rothberg, and Dieter
//!   Weninger (2020). Presolve reductions in mixed integer programming. INFORMS
//!   Journal on Computing 32(2):473-506.

mod headroom;
mod shift;

use milp_core::{clock, problem, space};
use milp_model::policy;

use super::super::{math, pacer, record, working};
use super::{self as reduce};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DomStep {
    NoFix,
    Fixed,
    Stop,
}

struct DomPacing {
    eligible: Vec<Option<bool>>,
    row_spans: reduce::spans::SpanCache,
    row_stamp: Vec<u32>,
    cur_stamp: u32,
    lock_terms: Vec<(u32, i64)>,
    /// Candidate work not charged yet.
    cand_work: usize,
    base_wu: u64,
    yield_credit: u64,
    last_yield_wu: u64,
    start_sub: u64,
    probing_roi: policy::Switch,
    open_only: bool,
}

impl DomPacing {
    fn spent_wu(&self, clock: &clock::DetClock) -> u64 {
        clock::DetClock::sub_ticks_to_work_units(
            clock.spent_sub_ticks().saturating_sub(self.start_sub),
        )
    }

    /// Whether the work spent so far is still covered by the base budget and the yield.
    fn allows_more(&self, clock: &clock::DetClock) -> bool {
        math::roi_budget_allows(
            self.spent_wu(clock),
            self.base_wu,
            self.yield_credit,
            self.last_yield_wu,
            self.probing_roi,
        )
    }

    fn is_eligible(
        &mut self,
        ws: &working::Working,
        idx: usize,
        clock: &mut clock::DetClock,
    ) -> bool {
        if let Some(Some(flag)) = self.eligible.get(idx).copied() {
            return flag;
        }
        let inc_work = guard_incidence(ws, idx);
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

/// Constraints other than linear rows holding column `idx`.
fn guard_incidence(ws: &working::Working, idx: usize) -> usize {
    ws.inc.ind_lit_inc.get(idx).map_or(0, Vec::len)
        + ws.inc.ind_pay_inc.get(idx).map_or(0, Vec::len)
        + ws.inc.card_inc.get(idx).map_or(0, Vec::len)
}

/// Whether some eligible column is open on a side, caching the eligibility of the ones scanned.
/// An interrupted scan finds none.
fn any_open_dominator(
    ws: &working::Working,
    eligible: &mut [Option<bool>],
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> bool {
    let mut found = false;
    let mut scan_work = 0_usize;
    for (idx, cached) in eligible.iter_mut().enumerate() {
        if pacer::interrupted(cancel, clock) {
            break;
        }
        scan_work = scan_work.saturating_add(1);
        if ws
            .cols
            .opens
            .get(idx)
            .is_some_and(|o| o.upper_open || o.lower_open)
        {
            scan_work = scan_work.saturating_add(guard_incidence(ws, idx));
            found = is_col_eligible_for_dominance(ws, idx);
            *cached = Some(found);
            if found {
                break;
            }
        }
        if scan_work >= 64 {
            flush_dom_cand_work(&mut scan_work, clock);
        }
    }
    flush_dom_cand_work(&mut scan_work, clock);
    found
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
    if open_only && !any_open_dominator(ws, &mut eligible, cancel, clock) {
        return Ok(false);
    }
    let mut pacing = DomPacing {
        eligible,
        row_spans: reduce::spans::SpanCache::new(ws.form.rows.len()),
        row_stamp: vec![0; ws.form.rows.len()],
        cur_stamp: 0,
        lock_terms: Vec::new(),
        cand_work: 0,
        base_wu: 1_024_u64.saturating_add(math::effective_presolve_nnz(ws.total_live_nnz()) / 32),
        yield_credit: 0,
        last_yield_wu: 0,
        start_sub: clock.spent_sub_ticks(),
        probing_roi,
        open_only,
    };
    let mut progress = false;
    for c_i in 0..num_cols {
        if pacer::interrupted(cancel, clock) || !pacing.allows_more(clock) {
            break;
        }
        match dominate_column(ws, c_i, &mut pacing, cancel, clock)? {
            DomStep::Fixed => progress = true,
            DomStep::Stop => break,
            DomStep::NoFix => {}
        }
    }

    Ok(progress)
}

/// Tries to fix column `c_i` at either bound through its shortest locking rows.
fn dominate_column(
    ws: &mut working::Working,
    c_i: usize,
    pacing: &mut DomPacing,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<DomStep, record::Contradiction> {
    let Ok(col_i) = u32::try_from(c_i) else {
        return Ok(DomStep::Stop);
    };
    if !pacing.is_eligible(ws, c_i, clock) {
        return Ok(DomStep::NoFix);
    }
    let (Some(&b_i), Some(&o_i), Some(&k_i)) = (
        ws.cols.boxes.get(c_i),
        ws.cols.opens.get(c_i),
        ws.cols.kinds.get(c_i),
    ) else {
        return Ok(DomStep::NoFix);
    };
    if o_i.lower_open && o_i.upper_open {
        return Ok(DomStep::NoFix);
    }
    let Some(locking) = headroom::find_shortest_locking_rows_metered(ws, c_i, col_i, cancel, clock)
    else {
        return Ok(DomStep::Stop);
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
        let step =
            try_dominate_direction(ws, (col_i, target, k_i), shift, lock, pacing, cancel, clock)?;
        if step != DomStep::NoFix {
            return Ok(step);
        }
    }
    Ok(DomStep::NoFix)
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

/// Column that may be fixed at `target` once another one dominates it.
struct Dominated {
    col: u32,
    target: i64,
    kind: problem::column::Integrality,
    shift: DominanceShift,
    /// Coefficient of `col` in the locking row, whose sides and guard follow.
    coeff: i64,
    lower: Option<i128>,
    upper: Option<i128>,
    guard: working::Guard,
}

/// Tries the columns of locking row `lock_r` as dominators of `(column, target, kind)`.
fn try_dominate_direction(
    ws: &mut working::Working,
    (col, target, kind): (u32, i64, problem::column::Integrality),
    shift: DominanceShift,
    (lock_r, coeff): (usize, i64),
    pacing: &mut DomPacing,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<DomStep, record::Contradiction> {
    let Some(row) = ws.form.rows.get(lock_r) else {
        return Ok(DomStep::NoFix);
    };
    let mut lock_terms = std::mem::take(&mut pacing.lock_terms);
    lock_terms.clear();
    lock_terms.extend_from_slice(&row.terms);
    let dominated = Dominated {
        col,
        target,
        kind,
        shift,
        coeff,
        lower: row.lower,
        upper: row.upper,
        guard: shift::row_guard(row),
    };
    clock.record(
        clock::CounterFamily::Detection,
        u64::try_from(lock_terms.len().div_ceil(8).max(1)).unwrap_or(1),
    );
    let found = has_dominator(ws, &dominated, &lock_terms, pacing, cancel, clock);
    flush_dom_cand_work(&mut pacing.cand_work, clock);
    pacing.lock_terms = lock_terms;
    match found {
        None => Ok(DomStep::Stop),
        Some(false) => Ok(DomStep::NoFix),
        Some(true) => fix_dominated(ws, &dominated, pacing, clock),
    }
}

/// Whether some column of `lock_terms` dominates; `None` once interrupted or out of budget.
fn has_dominator(
    ws: &working::Working,
    dominated: &Dominated,
    lock_terms: &[(u32, i64)],
    pacing: &mut DomPacing,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Option<bool> {
    for (term_idx, &(col_j, a_j)) in lock_terms.iter().enumerate() {
        pacing.cand_work = pacing.cand_work.saturating_add(1);
        if term_idx.is_multiple_of(8) || pacing.cand_work >= 16 {
            flush_dom_cand_work(&mut pacing.cand_work, clock);
            if pacer::interrupted(cancel, clock) || !pacing.allows_more(clock) {
                return None;
            }
        }
        if col_j != dominated.col
            && a_j != 0
            && dominates(ws, dominated, (col_j, a_j), pacing, cancel, clock)?
        {
            return Some(true);
        }
    }
    Some(false)
}

/// Whether column `col_j`, with coefficient `a_j` in the locking row, dominates.
fn dominates(
    ws: &working::Working,
    dominated: &Dominated,
    (col_j, a_j): (u32, i64),
    pacing: &mut DomPacing,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Option<bool> {
    let (col_i, shift) = (dominated.col, dominated.shift);
    let c_j = col_j as usize;
    if !pacing.is_eligible(ws, c_j, clock) {
        return Some(false);
    }
    let Some(&k_j) = ws.cols.kinds.get(c_j) else {
        return Some(false);
    };
    if matches!(dominated.kind, problem::column::Integrality::Continuous)
        && matches!(k_j, problem::column::Integrality::Integer)
    {
        return Some(false);
    }
    let (lower, upper, guard) = (dominated.lower, dominated.upper, dominated.guard);
    if !shift::row_delta_compatible(lower, upper, guard, dominated.coeff, a_j, shift) {
        return Some(false);
    }
    let obj_cost = ws.form.objectives.len().max(1);
    pacing.cand_work = pacing.cand_work.saturating_add(obj_cost);
    let obj_ok = match shift {
        DominanceShift::DecreaseFirst => dominates_all_objectives(ws, col_j, col_i),
        DominanceShift::IncreaseFirst => dominates_all_objectives(ws, col_i, col_j),
    };
    if !obj_ok {
        return Some(false);
    }
    flush_dom_cand_work(&mut pacing.cand_work, clock);
    if !headroom::dominator_headroom_ok(
        ws,
        shift,
        (col_i, col_j),
        pacing.open_only,
        &mut pacing.row_spans,
        cancel,
        clock,
    )? {
        return Some(false);
    }
    let mut stamps = (&mut pacing.row_stamp, &mut pacing.cur_stamp);
    shift::shift_dominates(ws, col_i, col_j, shift, &mut stamps, cancel, clock)
}

/// Fixes a dominated column at its target and credits the yield.
fn fix_dominated(
    ws: &mut working::Working,
    &Dominated { col, target, .. }: &Dominated,
    pacing: &mut DomPacing,
    clock: &clock::DetClock,
) -> Result<DomStep, record::Contradiction> {
    if !ws.try_fix(col, target, record::Fixing::Dual, None)? {
        return Ok(DomStep::NoFix);
    }
    let c_i = col as usize;
    invalidate_incident_row_spans(ws, c_i, &mut pacing.row_spans);
    if let Some(flag) = pacing.eligible.get_mut(c_i) {
        *flag = Some(false);
    }
    ws.xform.dominated.push((col, target));
    ws.log.records.push(record::Record::ColumnDominated {
        column: problem::column::Id::new(col),
        value: target,
    });
    pacing.yield_credit = pacing.yield_credit.saturating_add(512);
    pacing.last_yield_wu = pacing.spent_wu(clock);
    Ok(DomStep::Fixed)
}

fn invalidate_incident_row_spans(
    ws: &working::Working,
    col_idx: usize,
    cache: &mut reduce::spans::SpanCache,
) {
    if let Some(inc) = ws.inc.row_inc.get(col_idx) {
        for &r_idx in inc {
            cache.forget(r_idx);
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
        || ws.cols.is_level_col(idx)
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
        let c_better = obj.coeff(better_col);
        let c_worse = obj.coeff(worse_col);
        c_better <= c_worse
    })
}
