//! Exact integer indicator resolution, big-M tightening, and complementary branch pairing.
//!
//! # References
//!
//! - P. Bonami, A. Lodi, A. Tramontani, S. Wiese (2015). On mathematical programming with
//!   indicator constraints. Mathematical Programming 151(1):191-223.
//! - Tobias Achterberg, Robert E. Bixby, Zonghao Gu, Edward Rothberg, Dieter Weninger (2020).
//!   Presolve reductions in mixed integer programming. INFORMS Journal on Computing 32(2):473-506.

use std::sync::atomic::AtomicBool;

use milp_core::domain;
use milp_core::model::{column, row};

use crate::working::{rewrite, row as working_row, strengthen};
use crate::{implied, outcome, record, scheduler, settings, working};

const MAX_PAIR_BUCKET_ROWS: usize = 16;

/// Exact implied bounds and feasibility for both branches (`0` and `1`) of a binary column.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PairBranches {
    pub(crate) branch0_feasible: bool,
    pub(crate) lo0: Option<i128>,
    pub(crate) hi0: Option<i128>,
    pub(crate) branch1_feasible: bool,
    pub(crate) lo1: Option<i128>,
    pub(crate) hi1: Option<i128>,
}

#[derive(Clone, Copy)]
struct ReducedPairRow {
    coeff_x: i64,
    coeff_b: i64,
    lower: Option<i128>,
    upper: Option<i128>,
}

/// Resolves fixed/redundant/contradictory native indicators, tightens oversized indicator big-M
/// coefficients, and derives global bounds or fixings from complementary binary branches.
pub(crate) fn run(
    working: &mut working::Working,
    strengthen: settings::StrengthenMode,
    scheduler: &mut scheduler::PresolveScheduler<'_>,
    cancel: Option<&AtomicBool>,
) -> Result<bool, outcome::Contradiction> {
    if !resolve_working_indicators(working, strengthen, scheduler, cancel)? {
        return Ok(false);
    }
    if strengthen == settings::StrengthenMode::On
        && working.journal.dirty.binary_dirty == working::BinaryDirty::Dirty
    {
        return pair_complementary_branches(working, scheduler, cancel);
    }

    Ok(true)
}

/// Candidate binary/partner pair and its two witnessing constraint rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ComplementarySpec {
    pub(crate) first: row::Id,
    pub(crate) second: row::Id,
    pub(crate) binary: column::Id,
    pub(crate) partner: column::Id,
}

/// Evaluates `x`'s exact implied `[lo, hi]` interval under `binary = 0` and `binary = 1` across
/// `(first, second)`, folding any fixed columns identically to `Clean`.
pub(crate) fn eval_pair_branches(
    rows: &[working_row::Row],
    spec: ComplementarySpec,
    columns: working_row::ColumnView<'_>,
) -> Option<PairBranches> {
    let ComplementarySpec {
        first,
        second,
        binary,
        partner,
    } = spec;
    if binary == partner {
        return None;
    }
    let bin_idx = binary.slot();
    let part_idx = partner.slot();
    if !strengthen::RowMath::is_unit_span_integer(
        bin_idx,
        columns.boxes,
        columns.opens,
        columns.kinds,
    ) {
        return None;
    }
    let bin_bounds = *columns.boxes.get(bin_idx)?;
    if bin_bounds.lower() != 0 || bin_bounds.upper() != 1 {
        return None;
    }
    let p_bounds = *columns.boxes.get(part_idx)?;
    let p_open = *columns.opens.get(part_idx)?;
    let p_kind = *columns.kinds.get(part_idx)?;

    let r1 = rows.get(first.slot())?;
    let r2 = rows.get(second.slot())?;
    if r1.liveness() != working_row::Liveness::Live
        || r1.guard() != working_row::Guard::Open
        || r2.liveness() != working_row::Liveness::Live
        || r2.guard() != working_row::Guard::Open
    {
        return None;
    }

    let p1 = extract_pair_row(
        r1,
        binary.get(),
        partner.get(),
        columns.boxes,
        columns.opens,
    )?;
    let p2 = if first == second {
        None
    } else {
        Some(extract_pair_row(
            r2,
            binary.get(),
            partner.get(),
            columns.boxes,
            columns.opens,
        )?)
    };

    let (branch0_feasible, lo0, hi0) = eval_one_branch(p1, p2, 0, p_bounds, p_open, p_kind)?;
    let (branch1_feasible, lo1, hi1) = eval_one_branch(p1, p2, 1, p_bounds, p_open, p_kind)?;

    Some(PairBranches {
        branch0_feasible,
        lo0,
        hi0,
        branch1_feasible,
        lo1,
        hi1,
    })
}

/// Checks whether `spec` on `binary` justifies tightening `partner` on `side` to `value`.
pub(crate) fn verify_complementary_tightened(
    rows: &[working_row::Row],
    spec: ComplementarySpec,
    side: domain::Side,
    value: i64,
    columns: working_row::ColumnView<'_>,
) -> bool {
    let Some(pb) = eval_pair_branches(rows, spec, columns) else {
        return false;
    };
    if !pb.branch0_feasible && !pb.branch1_feasible {
        return false;
    }
    let target = i128::from(value);
    match side {
        domain::Side::Lower => {
            let mut global_lo: Option<i128> = None;
            for (ok, lo) in [(pb.branch0_feasible, pb.lo0), (pb.branch1_feasible, pb.lo1)] {
                if !ok {
                    continue;
                }
                let Some(v) = lo else {
                    return false;
                };
                global_lo = Some(global_lo.map_or(v, |prev| prev.min(v)));
            }
            global_lo.is_some_and(|v| v >= target)
        }
        domain::Side::Upper => {
            let mut global_hi: Option<i128> = None;
            for (ok, hi) in [(pb.branch0_feasible, pb.hi0), (pb.branch1_feasible, pb.hi1)] {
                if !ok {
                    continue;
                }
                let Some(v) = hi else {
                    return false;
                };
                global_hi = Some(global_hi.map_or(v, |prev| prev.max(v)));
            }
            global_hi.is_some_and(|v| v <= target)
        }
    }
}

/// Checks whether `spec` leaves `surviving` as the sole feasible binary value.
pub(crate) fn verify_complementary_branch_eliminated(
    rows: &[working_row::Row],
    spec: ComplementarySpec,
    surviving: i64,
    columns: working_row::ColumnView<'_>,
) -> bool {
    let Some(pb) = eval_pair_branches(rows, spec, columns) else {
        return false;
    };
    match surviving {
        0 => pb.branch0_feasible && !pb.branch1_feasible,
        1 => !pb.branch0_feasible && pb.branch1_feasible,
        _ => false,
    }
}

/// Checks whether `spec` refutes both `0` and `1` branches of `binary` on `partner`.
pub(crate) fn verify_complementary_contradiction(
    rows: &[working_row::Row],
    spec: ComplementarySpec,
    columns: working_row::ColumnView<'_>,
) -> bool {
    eval_pair_branches(rows, spec, columns)
        .is_some_and(|pb| !pb.branch0_feasible && !pb.branch1_feasible)
}

/// Promotes `ind.forced <= 0` globally when `ind.literal` is fixed to `1`, returning whether
/// `ind.forced` narrowed.
pub(crate) fn promote_triggered_indicator_row(
    working: &mut working::Working,
    ind: working::WorkingIndicator,
    scheduler: &mut scheduler::PresolveScheduler<'_>,
) -> Result<bool, outcome::Contradiction> {
    if ind.liveness != working_row::Liveness::Live
        || working.is_eliminated(ind.literal)
        || working.is_eliminated(ind.forced)
    {
        return Ok(false);
    }
    let Ok(row_idx) = usize::try_from(ind.row) else {
        return Ok(false);
    };
    let Some(row_ref) = working.matrix.rows.get(row_idx) else {
        return Ok(false);
    };
    if row_ref.liveness() != working_row::Liveness::Live
        || row_ref.guard() != working_row::Guard::Open
    {
        return Ok(false);
    }
    let Ok(lit_idx) = usize::try_from(ind.literal) else {
        return Ok(false);
    };
    let is_lit_on = working
        .columns
        .opens
        .get(lit_idx)
        .is_some_and(|o| o.both_bounded())
        && working
            .columns
            .boxes
            .get(lit_idx)
            .is_some_and(|b| b.is_fixed() && b.lower() == 1);
    if !is_lit_on {
        return Ok(false);
    }
    let row_id = row::Id::new(ind.row);
    let Ok(f_idx) = usize::try_from(ind.forced) else {
        return Ok(false);
    };
    let (Some(&fb), Some(&fo)) = (
        working.columns.boxes.get(f_idx),
        working.columns.opens.get(f_idx),
    ) else {
        return Ok(false);
    };
    match rewrite::check_side_bound(fb, fo, domain::Side::Upper, 0) {
        rewrite::CheckedBound::Infeasible => {
            let c = outcome::Contradiction::Column {
                column: column::Id::new(ind.forced),
                row: row_id,
            };
            working.record_contradiction(c);
            Err(c)
        }
        rewrite::CheckedBound::Apply(val) => {
            let rec = record::Record::Tightened {
                column: column::Id::new(ind.forced),
                side: domain::Side::Upper,
                value: val,
                row: row_id,
            };
            match working.apply_bound(
                ind.forced,
                domain::Side::Upper,
                val,
                Some(rec),
                Some(row_id),
            ) {
                rewrite::BoundUpdate::Updated => {
                    scheduler.record_yield(scheduler::ReductionYield::Bound, 1);
                    Ok(true)
                }
                rewrite::BoundUpdate::Infeasible => Err(working
                    .journal
                    .log
                    .contradiction
                    .unwrap_or(outcome::Contradiction::Row(row_id))),
                rewrite::BoundUpdate::Unchanged => Ok(false),
            }
        }
        rewrite::CheckedBound::Skip => Ok(false),
    }
}

/// Promotes `forced <= 0` for every live indicator triggered by `lit_slot == 1`, returning
/// updated `forced` column slots.
pub(crate) fn promote_triggered_for_literal(
    working: &mut working::Working,
    lit_slot: u32,
    scheduler: &mut scheduler::PresolveScheduler<'_>,
) -> Result<Vec<u32>, outcome::Contradiction> {
    let mut updated = Vec::new();
    let count = working.matrix.indicators.len();
    for ind_idx in 0..count {
        let Some(ind) = working.matrix.indicators.get(ind_idx).copied() else {
            continue;
        };
        if ind.liveness == working_row::Liveness::Live
            && ind.literal == lit_slot
            && promote_triggered_indicator_row(working, ind, scheduler)?
        {
            updated.push(ind.forced);
        }
    }

    Ok(updated)
}

fn resolve_working_indicators(
    working: &mut working::Working,
    strengthen: settings::StrengthenMode,
    scheduler: &mut scheduler::PresolveScheduler<'_>,
    cancel: Option<&AtomicBool>,
) -> Result<bool, outcome::Contradiction> {
    let count = working.matrix.indicators.len();
    let mut terms: Vec<(u32, i64)> = Vec::new();
    for ind_idx in 0..count {
        if scheduler::PresolveScheduler::flag_cancelled(cancel)
            || !scheduler.record_work(1).is_running()
        {
            return Ok(false);
        }
        let Some(ind) = working.matrix.indicators.get(ind_idx).copied() else {
            continue;
        };
        if ind.liveness != working_row::Liveness::Live {
            continue;
        }
        let row_id = row::Id::new(ind.row);
        let Ok(row_idx) = usize::try_from(ind.row) else {
            working.retire_indicators_for_row(ind.row);
            continue;
        };
        if working.is_eliminated(ind.literal) || working.is_eliminated(ind.forced) {
            working.retire_indicators_for_row(ind.row);
            continue;
        }
        let Some(row_ref) = working.matrix.rows.get(row_idx) else {
            working.retire_indicators_for_row(ind.row);
            continue;
        };
        if row_ref.liveness() != working_row::Liveness::Live {
            working.retire_indicators_for_row(ind.row);
            continue;
        }
        if row_ref.guard() != working_row::Guard::Open {
            continue;
        }

        terms.clear();
        terms.extend_from_slice(row_ref.terms());
        let lower = row_ref.lower();
        let upper = row_ref.upper();
        working.charge(u64::try_from(terms.len()).unwrap_or(u64::MAX));

        if let Some(lit_idx) = usize::try_from(ind.literal).ok()
            && working
                .columns
                .opens
                .get(lit_idx)
                .is_some_and(|o| o.both_bounded())
            && let Some(&lit_b) = working.columns.boxes.get(lit_idx)
            && lit_b.is_fixed()
        {
            if lit_b.lower() == 0 {
                working.retire_indicators_for_row(ind.row);
                let _ =
                    check_row_sat_or_infeasible(working, row_id, &terms, lower, upper, scheduler)?;
                continue;
            }
            // Trigger is fixed ON (`lit == 1`): promote payload `forced <= 0` before linear cleanup.
            let _ = promote_triggered_indicator_row(working, ind, scheduler)?;
            if check_row_sat_or_infeasible(working, row_id, &terms, lower, upper, scheduler)? {
                continue;
            }
        }

        if check_row_sat_or_infeasible(working, row_id, &terms, lower, upper, scheduler)? {
            continue;
        }

        let mut any_bound_updated = false;
        for target_slot in [ind.forced, ind.literal] {
            let Some(&(_, coeff)) = terms.iter().find(|&&(c, _)| c == target_slot) else {
                continue;
            };
            if coeff == 0 {
                continue;
            }
            let Ok(col_idx) = usize::try_from(target_slot) else {
                continue;
            };
            let Some(span) =
                working_row::Span::over(&terms, &working.columns.boxes, &working.columns.opens)
            else {
                break;
            };
            let (Some(&cur_b), Some(&cur_o), Some(&cur_k)) = (
                working.columns.boxes.get(col_idx),
                working.columns.opens.get(col_idx),
                working.columns.kinds.get(col_idx),
            ) else {
                continue;
            };
            let ded = implied::Implied::of(&span, (lower, upper), coeff, (cur_b, cur_o), cur_k);
            for (side, val_i128) in ded.into_iter().flatten() {
                let (Some(&b_now), Some(&o_now)) = (
                    working.columns.boxes.get(col_idx),
                    working.columns.opens.get(col_idx),
                ) else {
                    continue;
                };
                let val = match rewrite::check_side_bound(b_now, o_now, side, val_i128) {
                    rewrite::CheckedBound::Infeasible => {
                        let c = outcome::Contradiction::Column {
                            column: column::Id::new(target_slot),
                            row: row_id,
                        };
                        working.record_contradiction(c);
                        return Err(c);
                    }
                    rewrite::CheckedBound::Skip => continue,
                    rewrite::CheckedBound::Apply(val) => val,
                };
                let rec = record::Record::Tightened {
                    column: column::Id::new(target_slot),
                    side,
                    value: val,
                    row: row_id,
                };
                match working.apply_bound(target_slot, side, val, Some(rec), Some(row_id)) {
                    rewrite::BoundUpdate::Updated => {
                        any_bound_updated = true;
                        scheduler.record_yield(scheduler::ReductionYield::Bound, 1);
                    }
                    rewrite::BoundUpdate::Infeasible => {
                        return Err(working
                            .journal
                            .log
                            .contradiction
                            .unwrap_or(outcome::Contradiction::Row(row_id)));
                    }
                    rewrite::BoundUpdate::Unchanged => {}
                }
            }
        }

        if any_bound_updated
            && check_row_sat_or_infeasible(working, row_id, &terms, lower, upper, scheduler)?
        {
            continue;
        }

        if strengthen == settings::StrengthenMode::On {
            tighten_indicator_big_m(working, row_idx, row_id, ind.literal, scheduler);
        }
    }

    Ok(true)
}

fn check_row_sat_or_infeasible(
    working: &mut working::Working,
    row_id: row::Id,
    terms: &[(u32, i64)],
    lower: Option<i128>,
    upper: Option<i128>,
    scheduler: &mut scheduler::PresolveScheduler<'_>,
) -> Result<bool, outcome::Contradiction> {
    let Some(span) = working_row::Span::over(terms, &working.columns.boxes, &working.columns.opens)
    else {
        return Ok(false);
    };
    let (open_lo, open_hi) = span.open();
    if lower.is_some_and(|lo| open_hi == 0 && span.most() < lo)
        || upper.is_some_and(|hi| open_lo == 0 && span.least() > hi)
    {
        let c = outcome::Contradiction::Row(row_id);
        working.record_contradiction(c);
        return Err(c);
    }
    let lo_sat = lower.is_none_or(|lo| open_lo == 0 && span.least() >= lo);
    let hi_sat = upper.is_none_or(|hi| open_hi == 0 && span.most() <= hi);
    if lo_sat && hi_sat {
        if working.remove_row(row_id, record::Record::RowRemoved { row: row_id }) {
            scheduler.record_yield(scheduler::ReductionYield::RowElim, 1);
        }
        return Ok(true);
    }

    Ok(false)
}

fn tighten_indicator_big_m(
    working: &mut working::Working,
    row_idx: usize,
    row_id: row::Id,
    lit_slot: u32,
    scheduler: &mut scheduler::PresolveScheduler<'_>,
) {
    let Some(listed) = working.matrix.rows.get(row_idx) else {
        return;
    };
    if listed.liveness() != working_row::Liveness::Live
        || listed.guard() != working_row::Guard::Open
    {
        return;
    }
    let (cur_lo, cur_hi) = (listed.lower(), listed.upper());
    if !matches!((cur_lo, cur_hi), (None, Some(_)) | (Some(_), None)) {
        return;
    }
    let Ok(lit_idx) = usize::try_from(lit_slot) else {
        return;
    };
    if !strengthen::RowMath::is_unit_span_integer(
        lit_idx,
        &working.columns.boxes,
        &working.columns.opens,
        &working.columns.kinds,
    ) {
        return;
    }
    let Some(lit_lower) = working.columns.boxes.get(lit_idx).map(|b| b.lower()) else {
        return;
    };
    let terms = listed.terms().to_vec();
    let Some((pos, a)) = terms
        .iter()
        .enumerate()
        .find(|&(_, &(c, _))| c == lit_slot)
        .map(|(i, &(_, a))| (i, a))
    else {
        return;
    };
    if a.unsigned_abs() <= 1 {
        return;
    }
    let Some(span) =
        working_row::Span::over(&terms, &working.columns.boxes, &working.columns.opens)
    else {
        return;
    };
    match (cur_lo, cur_hi) {
        (None, Some(_)) if span.open().1 == 0 => {}
        (Some(_), None) if span.open().0 == 0 => {}
        _ => return,
    }
    let Some(fixed_sum) =
        strengthen::RowMath::fixed_sum(&terms, &working.columns.boxes, &working.columns.opens)
    else {
        return;
    };
    let (m_slack, delta) = match (cur_lo, cur_hi) {
        (None, Some(u)) => {
            let Some(m) = strengthen::RowMath::global_slack_bound_at_most(span.most(), a) else {
                return;
            };
            let Some(d) = strengthen::RowMath::max_delta_from_slack_at_most(m, u, a) else {
                return;
            };
            (m, d)
        }
        (Some(l), None) => {
            let Some(m) = strengthen::RowMath::global_slack_bound_at_least(span.least(), a) else {
                return;
            };
            let Some(d) = strengthen::RowMath::max_delta_from_slack_at_least(m, l, a) else {
                return;
            };
            (m, d)
        }
        _ => return,
    };
    let Some(step) = strengthen::RowMath::step_unit_span_tighten(
        (cur_lo, cur_hi),
        (span.most(), span.least()),
        fixed_sum,
        lit_lower,
        a,
        delta,
        m_slack,
    ) else {
        return;
    };
    if let Some(row_mut) = working.matrix.rows.get_mut(row_idx) {
        row_mut.set_coeff_at(pos, step.new_a);
        row_mut.set_sides(step.next_lower, step.next_upper);
    }
    if let Some(inc) = working.matrix.by_column.get_mut(lit_idx)
        && let Ok(inc_pos) = inc.binary_search_by_key(&row_id.get(), |&(r, _)| r)
        && let Some(entry) = inc.get_mut(inc_pos)
    {
        entry.1 = step.new_a;
    }
    working
        .journal
        .log
        .records
        .push(record::Record::CoefficientTightened {
            row: row_id,
            column: column::Id::new(lit_slot),
            delta,
        });
    working.journal.dirty.push_row(row_id.get());
    scheduler.record_yield(scheduler::ReductionYield::Coefficient, 1);
}

fn pair_complementary_branches(
    working: &mut working::Working,
    scheduler: &mut scheduler::PresolveScheduler<'_>,
    cancel: Option<&AtomicBool>,
) -> Result<bool, outcome::Contradiction> {
    let mut pairs: Vec<(u32, u32, u32)> = Vec::new();
    let mut candidate_rows = 0_u64;
    for (row_idx, listed) in working.matrix.rows.iter().enumerate() {
        if row_idx & 31 == 0
            && (scheduler::PresolveScheduler::flag_cancelled(cancel)
                || !scheduler.record_work(1).is_running())
        {
            return Ok(false);
        }
        let Ok(row_slot) = u32::try_from(row_idx) else {
            break;
        };
        if listed.liveness() != working_row::Liveness::Live
            || listed.guard() != working_row::Guard::Open
            || listed.terms().len() < 2
        {
            continue;
        }
        let mut unfixed: [(u32, i64); 2] = [(0, 0); 2];
        let mut count = 0_usize;
        let mut overflow = false;
        for &(col_slot, coeff) in listed.terms() {
            if coeff == 0 {
                continue;
            }
            let Ok(col_idx) = usize::try_from(col_slot) else {
                overflow = true;
                break;
            };
            let (Some(&b), Some(&o)) = (
                working.columns.boxes.get(col_idx),
                working.columns.opens.get(col_idx),
            ) else {
                overflow = true;
                break;
            };
            if o.both_bounded() && b.is_fixed() {
                continue;
            }
            if count >= 2 {
                count = 3;
                break;
            }
            if let Some(slot) = unfixed.get_mut(count) {
                *slot = (col_slot, coeff);
            }
            count = count.saturating_add(1);
        }
        if overflow || count != 2 {
            continue;
        }
        let [(c0, _), (c1, _)] = unfixed;
        if c0 == c1 {
            continue;
        }
        let is_zero_one = |slot: u32| -> bool {
            usize::try_from(slot).ok().is_some_and(|ci| {
                strengthen::RowMath::is_unit_span_integer(
                    ci,
                    &working.columns.boxes,
                    &working.columns.opens,
                    &working.columns.kinds,
                ) && working
                    .columns
                    .boxes
                    .get(ci)
                    .is_some_and(|b| b.lower() == 0 && b.upper() == 1)
            })
        };
        if is_zero_one(c0) {
            pairs.push((c0, c1, row_slot));
            candidate_rows = candidate_rows.saturating_add(1);
        }
        if is_zero_one(c1) {
            pairs.push((c1, c0, row_slot));
            candidate_rows = candidate_rows.saturating_add(1);
        }
    }
    if pairs.is_empty() {
        return Ok(true);
    }
    pairs.sort_unstable();

    let mut start = 0_usize;
    let total = pairs.len();
    while start < total {
        let Some(&(b_slot, x_slot, _)) = pairs.get(start) else {
            break;
        };
        let mut end = start + 1;
        while end < total
            && pairs
                .get(end)
                .is_some_and(|&(b, x, _)| b == b_slot && x == x_slot)
        {
            end += 1;
        }
        let group_len = end - start;
        let single_two_sided_int = group_len == 1
            && usize::try_from(x_slot)
                .ok()
                .and_then(|xi| working.columns.kinds.get(xi).copied())
                == Some(column::Integrality::Integer)
            && pairs.get(start).is_some_and(|&(_, _, r)| {
                usize::try_from(r)
                    .ok()
                    .and_then(|ri| working.matrix.rows.get(ri))
                    .is_some_and(|row| row.lower().is_some() && row.upper().is_some())
            });
        if group_len < 2 && !single_two_sided_int {
            start = end;
            continue;
        }
        let (Ok(b_idx), Ok(x_idx)) = (usize::try_from(b_slot), usize::try_from(x_slot)) else {
            start = end;
            continue;
        };
        if scheduler::PresolveScheduler::flag_cancelled(cancel)
            || !scheduler.record_work(1).is_running()
        {
            return Ok(false);
        }
        let b_fixed = working
            .columns
            .opens
            .get(b_idx)
            .zip(working.columns.boxes.get(b_idx))
            .is_some_and(|(o, b)| o.both_bounded() && b.is_fixed());
        if b_fixed {
            start = end;
            continue;
        }
        working.charge(u64::try_from(group_len.min(MAX_PAIR_BUCKET_ROWS)).unwrap_or(u64::MAX));
        let binary_id = column::Id::new(b_slot);
        let partner_id = column::Id::new(x_slot);
        let capped_end = start.saturating_add(group_len.min(MAX_PAIR_BUCKET_ROWS));
        for i in start..capped_end {
            let Some(&(_, _, r_first_slot)) = pairs.get(i) else {
                continue;
            };
            let j_start = if single_two_sided_int { i } else { i + 1 };
            for j in j_start..capped_end {
                if scheduler::PresolveScheduler::flag_cancelled(cancel)
                    || !scheduler.record_work(1).is_running()
                {
                    return Ok(false);
                }
                let Some(&(_, _, r_second_slot)) = pairs.get(j) else {
                    continue;
                };
                let first = row::Id::new(r_first_slot);
                let second = row::Id::new(r_second_slot);
                let spec = ComplementarySpec {
                    first,
                    second,
                    binary: binary_id,
                    partner: partner_id,
                };
                let Some(pb) =
                    eval_pair_branches(&working.matrix.rows, spec, working.column_view())
                else {
                    break;
                };
                match (pb.branch0_feasible, pb.branch1_feasible) {
                    (false, false) => {
                        let c = outcome::Contradiction::ComplementaryPair {
                            binary: binary_id,
                            column: partner_id,
                            first,
                            second,
                        };
                        working.record_contradiction(c);
                        return Err(c);
                    }
                    (false, true) => {
                        let rec = record::Record::ComplementaryBranchEliminated {
                            binary: binary_id,
                            surviving: 1,
                            partner: partner_id,
                            first,
                            second,
                        };
                        match working.apply_bound(b_slot, domain::Side::Lower, 1, Some(rec), None) {
                            rewrite::BoundUpdate::Updated => {
                                scheduler.record_yield(scheduler::ReductionYield::Fix, 1);
                            }
                            rewrite::BoundUpdate::Infeasible => {
                                let c = outcome::Contradiction::ComplementaryPair {
                                    binary: binary_id,
                                    column: partner_id,
                                    first,
                                    second,
                                };
                                working.record_contradiction(c);
                                return Err(c);
                            }
                            rewrite::BoundUpdate::Unchanged => {}
                        }
                        break;
                    }
                    (true, false) => {
                        let rec = record::Record::ComplementaryBranchEliminated {
                            binary: binary_id,
                            surviving: 0,
                            partner: partner_id,
                            first,
                            second,
                        };
                        match working.apply_bound(b_slot, domain::Side::Upper, 0, Some(rec), None) {
                            rewrite::BoundUpdate::Updated => {
                                scheduler.record_yield(scheduler::ReductionYield::Fix, 1);
                            }
                            rewrite::BoundUpdate::Infeasible => {
                                let c = outcome::Contradiction::ComplementaryPair {
                                    binary: binary_id,
                                    column: partner_id,
                                    first,
                                    second,
                                };
                                working.record_contradiction(c);
                                return Err(c);
                            }
                            rewrite::BoundUpdate::Unchanged => {}
                        }
                        break;
                    }
                    (true, true) => {
                        apply_pair_global_bound(
                            working,
                            (x_slot, x_idx, binary_id, partner_id, first, second),
                            domain::Side::Lower,
                            pb.lo0.zip(pb.lo1).map(|(a, b)| a.min(b)),
                            scheduler,
                        )?;
                        apply_pair_global_bound(
                            working,
                            (x_slot, x_idx, binary_id, partner_id, first, second),
                            domain::Side::Upper,
                            pb.hi0.zip(pb.hi1).map(|(a, b)| a.max(b)),
                            scheduler,
                        )?;
                    }
                }
            }
            let b_now_fixed = working
                .columns
                .opens
                .get(b_idx)
                .zip(working.columns.boxes.get(b_idx))
                .is_some_and(|(o, b)| o.both_bounded() && b.is_fixed());
            if b_now_fixed {
                break;
            }
        }
        start = end;
    }

    let _ = candidate_rows;
    Ok(true)
}

fn apply_pair_global_bound(
    working: &mut working::Working,
    (x_slot, x_idx, binary, partner, first, second): (
        u32,
        usize,
        column::Id,
        column::Id,
        row::Id,
        row::Id,
    ),
    side: domain::Side,
    derived_opt: Option<i128>,
    scheduler: &mut scheduler::PresolveScheduler<'_>,
) -> Result<(), outcome::Contradiction> {
    let Some(derived) = derived_opt else {
        return Ok(());
    };
    let (Some(&cur_b), Some(&cur_o)) = (
        working.columns.boxes.get(x_idx),
        working.columns.opens.get(x_idx),
    ) else {
        return Ok(());
    };
    let val = match rewrite::check_side_bound(cur_b, cur_o, side, derived) {
        rewrite::CheckedBound::Infeasible => {
            let c = outcome::Contradiction::ComplementaryPair {
                binary,
                column: partner,
                first,
                second,
            };
            working.record_contradiction(c);
            return Err(c);
        }
        rewrite::CheckedBound::Skip => return Ok(()),
        rewrite::CheckedBound::Apply(v) => v,
    };
    let rec = record::Record::ComplementaryTightened {
        column: partner,
        side,
        value: val,
        binary,
        first,
        second,
    };
    match working.apply_bound(x_slot, side, val, Some(rec), None) {
        rewrite::BoundUpdate::Updated => {
            scheduler.record_yield(scheduler::ReductionYield::Bound, 1);
            Ok(())
        }
        rewrite::BoundUpdate::Infeasible => {
            let c = outcome::Contradiction::ComplementaryPair {
                binary,
                column: partner,
                first,
                second,
            };
            working.record_contradiction(c);
            Err(c)
        }
        rewrite::BoundUpdate::Unchanged => Ok(()),
    }
}

fn extract_pair_row(
    listed: &working_row::Row,
    b_slot: u32,
    x_slot: u32,
    boxes: &[domain::Bounds],
    opens: &[working_row::Open],
) -> Option<ReducedPairRow> {
    let mut fixed_sum = 0_i128;
    let mut coeff_x: Option<i64> = None;
    let mut coeff_b: Option<i64> = None;
    for &(slot, a) in listed.terms() {
        if a == 0 {
            continue;
        }
        if slot == x_slot {
            if coeff_x.is_some() {
                return None;
            }
            coeff_x = Some(a);
        } else if slot == b_slot {
            if coeff_b.is_some() {
                return None;
            }
            coeff_b = Some(a);
        } else {
            let idx = usize::try_from(slot).ok()?;
            let bounds = *boxes.get(idx)?;
            let open = *opens.get(idx)?;
            if !(open.both_bounded() && bounds.is_fixed()) {
                return None;
            }
            fixed_sum =
                fixed_sum.checked_add(i128::from(a).checked_mul(i128::from(bounds.lower()))?)?;
        }
    }
    let ax = coeff_x?;
    let ab = coeff_b?;
    if ax == 0 || ab == 0 {
        return None;
    }
    let lower = match listed.lower() {
        None => None,
        Some(l) => Some(l.checked_sub(fixed_sum)?),
    };
    let upper = match listed.upper() {
        None => None,
        Some(u) => Some(u.checked_sub(fixed_sum)?),
    };

    Some(ReducedPairRow {
        coeff_x: ax,
        coeff_b: ab,
        lower,
        upper,
    })
}

fn eval_one_branch(
    r1: ReducedPairRow,
    r2_opt: Option<ReducedPairRow>,
    b_val: i128,
    p_bounds: domain::Bounds,
    p_open: working_row::Open,
    p_kind: column::Integrality,
) -> Option<(bool, Option<i128>, Option<i128>)> {
    let mut lo = (!p_open.is_lower_open()).then(|| i128::from(p_bounds.lower()));
    let mut hi = (!p_open.is_upper_open()).then(|| i128::from(p_bounds.upper()));
    for row_data in std::iter::once(r1).chain(r2_opt) {
        let shift = i128::from(row_data.coeff_b).checked_mul(b_val)?;
        let adj_lo = match row_data.lower {
            None => None,
            Some(l) => Some(l.checked_sub(shift)?),
        };
        let adj_hi = match row_data.upper {
            None => None,
            Some(u) => Some(u.checked_sub(shift)?),
        };
        let ded = implied::Implied::from_rest(
            (Some(0), Some(0)),
            (adj_lo, adj_hi),
            row_data.coeff_x,
            p_kind,
        );
        for (side, val) in ded.into_iter().flatten() {
            match side {
                domain::Side::Lower => lo = Some(lo.map_or(val, |prev| prev.max(val))),
                domain::Side::Upper => hi = Some(hi.map_or(val, |prev| prev.min(val))),
            }
        }
    }
    let feasible = !matches!((lo, hi), (Some(l), Some(u)) if l > u);

    Some((feasible, lo, hi))
}
