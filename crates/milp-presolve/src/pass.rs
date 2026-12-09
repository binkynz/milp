//! Presolve reduction passes operating on exact working state under scheduler control.
//!
//! # References
//!
//! - A. L. Brearley, G. Mitra, H. P. Williams (1975). Analysis of mathematical programming
//!   problems prior to applying the simplex algorithm. Mathematical Programming 8(1):54-83.
//! - Tobias Achterberg, Robert E. Bixby, Zonghao Gu, Edward Rothberg, Dieter Weninger (2020).
//!   Presolve reductions in mixed integer programming. INFORMS Journal on Computing 32(2):473-506.
//! - Erling D. Andersen, Knud D. Andersen (1995). Presolving in linear programming. Mathematical
//!   Programming 71(2):221-245.

pub(crate) mod coefficient;
pub(crate) mod dominated;
pub(crate) mod dual_fix;
pub(crate) mod indicator;
pub(crate) mod parallel;
pub(crate) mod parallel_row;
pub(crate) mod probe;
pub(crate) mod substitute;

use std::sync::atomic::AtomicBool;

use milp_core::domain;
use milp_core::model::{column, row};
use milp_core::space::acceptor;

use crate::implied;
use crate::outcome;
use crate::protected;
use crate::record;
use crate::scheduler;
use crate::working;
use crate::working::{objective, rewrite, row as working_row, strengthen};

/// Whether live constraint rows remain in the working matrix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LiveRowPresence {
    None,
    Present,
}

/// Whether unfixed binary variables remain in the working matrix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BinaryPresence {
    None,
    Present,
}

/// Whether live equality constraints remain in the working matrix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum EqualityPresence {
    None,
    Present,
}

/// Structural presence flags telling presolve passes whether non-trivial work exists.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ScanTrigger {
    pub(crate) live_rows: LiveRowPresence,
    pub(crate) binaries: BinaryPresence,
    pub(crate) equalities: EqualityPresence,
}

impl ScanTrigger {
    pub(crate) fn scan(primal: &working::Primal<'_>) -> Self {
        let mut live_rows = LiveRowPresence::None;
        let mut binaries = BinaryPresence::None;
        let mut equalities = EqualityPresence::None;
        for listed in primal.rows() {
            if listed.liveness() != working_row::Liveness::Live {
                continue;
            }
            live_rows = LiveRowPresence::Present;
            if listed.lower().is_some() && listed.lower() == listed.upper() {
                equalities = EqualityPresence::Present;
            }
            if live_rows == LiveRowPresence::Present && equalities == EqualityPresence::Present {
                break;
            }
        }
        for (idx, &b) in primal.boxes().iter().enumerate() {
            if primal.opens().get(idx).is_some_and(|o| o.both_bounded())
                && b.lower().checked_add(1) == Some(b.upper())
            {
                binaries = BinaryPresence::Present;
                break;
            }
        }

        Self {
            live_rows,
            binaries,
            equalities,
        }
    }
}

/// Cleans fixed columns out of live rows, solves singleton rows, and removes empty rows.
pub(crate) struct Clean;

impl Clean {
    pub(crate) fn run(
        working: &mut working::Working,
        sorted_rows: &[u32],
        scheduler: &mut scheduler::PresolveScheduler<'_>,
        cancel: Option<&AtomicBool>,
    ) -> Result<bool, outcome::Contradiction> {
        let mut orig_terms: Vec<(u32, i64)> = Vec::new();
        let mut live_terms: Vec<(u32, i64)> = Vec::new();
        for &row_slot in sorted_rows {
            if scheduler::PresolveScheduler::flag_cancelled(cancel)
                || !scheduler.record_work(1).is_running()
            {
                return Ok(false);
            }
            let Ok(row_idx) = usize::try_from(row_slot) else {
                continue;
            };
            let Some(listed) = working.matrix.rows.get(row_idx) else {
                continue;
            };
            if listed.liveness() != working_row::Liveness::Live
                || listed.guard() == working_row::Guard::Protected
            {
                continue;
            }
            let row_id = row::Id::new(row_slot);
            let row_guard = listed.guard();
            orig_terms.clear();
            orig_terms.extend_from_slice(listed.terms());
            let orig_lower = listed.lower();
            let orig_upper = listed.upper();
            let term_work = u64::try_from(orig_terms.len() / 8 + 1).unwrap_or(1);
            working.charge(u64::try_from(orig_terms.len()).unwrap_or(u64::MAX));
            if !scheduler.record_work(term_work).is_running() {
                return Ok(false);
            }

            let mut fixed_sum = 0_i128;
            live_terms.clear();
            let mut any_fixed = false;
            for &(col_slot, a) in &orig_terms {
                if a == 0 {
                    any_fixed = true;
                    continue;
                }
                let Ok(col_idx) = usize::try_from(col_slot) else {
                    continue;
                };
                let (Some(&b), Some(&open)) = (
                    working.columns.boxes.get(col_idx),
                    working.columns.opens.get(col_idx),
                ) else {
                    continue;
                };
                if open.both_bounded()
                    && b.is_fixed()
                    && let Some(term) = i128::from(a).checked_mul(i128::from(b.lower()))
                    && let Some(next_sum) = fixed_sum.checked_add(term)
                {
                    fixed_sum = next_sum;
                    any_fixed = true;
                    continue;
                }
                live_terms.push((col_slot, a));
            }
            if live_terms.is_empty() {
                let lo_ok = orig_lower.is_none_or(|l| fixed_sum >= l);
                let hi_ok = orig_upper.is_none_or(|u| fixed_sum <= u);
                if !lo_ok || !hi_ok {
                    let c = outcome::Contradiction::Row(row_id);
                    working.record_contradiction(c);
                    return Err(c);
                }
                if row_guard == working_row::Guard::Open
                    && working.remove_row(row_id, record::Record::RowRemoved { row: row_id })
                {
                    scheduler.record_yield(scheduler::ReductionYield::RowElim, 1);
                }
                continue;
            }
            if row_guard != working_row::Guard::Open {
                continue;
            }
            if live_terms.len() == 1 {
                let Some(&(col_slot, a)) = live_terms.first() else {
                    continue;
                };
                if let Ok(col_idx) = usize::try_from(col_slot)
                    && let Some(&kind) = working.columns.kinds.get(col_idx)
                {
                    let adj_lo = orig_lower.and_then(|l| l.checked_sub(fixed_sum));
                    let adj_hi = orig_upper.and_then(|u| u.checked_sub(fixed_sum));
                    let lo_side_ok = orig_lower.is_none() || adj_lo.is_some();
                    let hi_side_ok = orig_upper.is_none() || adj_hi.is_some();
                    if lo_side_ok && hi_side_ok && (adj_lo.is_some() || adj_hi.is_some()) {
                        let ded = implied::Implied::from_rest(
                            (Some(0), Some(0)),
                            (adj_lo, adj_hi),
                            a,
                            kind,
                        );
                        for item in ded.into_iter().flatten() {
                            let (side, val_i128) = item;
                            let (Some(&cur_b), Some(&cur_o)) = (
                                working.columns.boxes.get(col_idx),
                                working.columns.opens.get(col_idx),
                            ) else {
                                continue;
                            };
                            let val = match rewrite::check_side_bound(cur_b, cur_o, side, val_i128)
                            {
                                rewrite::CheckedBound::Infeasible => {
                                    let c = outcome::Contradiction::Column {
                                        column: column::Id::new(col_slot),
                                        row: row_id,
                                    };
                                    working.record_contradiction(c);
                                    return Err(c);
                                }
                                rewrite::CheckedBound::Skip => continue,
                                rewrite::CheckedBound::Apply(val) => val,
                            };
                            let rec = record::Record::Tightened {
                                column: column::Id::new(col_slot),
                                side,
                                value: val,
                                row: row_id,
                            };
                            match working.apply_bound(col_slot, side, val, Some(rec), Some(row_id))
                            {
                                rewrite::BoundUpdate::Updated => {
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
                        // Re-verify singleton row feasibility & remove if satisfied.
                        let Some(&cur_b) = working.columns.boxes.get(col_idx) else {
                            continue;
                        };
                        let Some(&cur_o) = working.columns.opens.get(col_idx) else {
                            continue;
                        };
                        let (min_c, max_c) = working_row::Span::reach(a, cur_b, cur_o);
                        let lo_sat = adj_lo.is_none_or(|l| min_c.is_some_and(|v| v >= l));
                        let hi_sat = adj_hi.is_none_or(|u| max_c.is_some_and(|v| v <= u));
                        if lo_sat && hi_sat {
                            if working
                                .remove_row(row_id, record::Record::RowRemoved { row: row_id })
                            {
                                scheduler.record_yield(scheduler::ReductionYield::RowElim, 1);
                            }
                            continue;
                        }
                        if adj_lo.is_some_and(|l| max_c.is_some_and(|v| v < l))
                            || adj_hi.is_some_and(|u| min_c.is_some_and(|v| v > u))
                        {
                            let c = outcome::Contradiction::Row(row_id);
                            working.record_contradiction(c);
                            return Err(c);
                        }
                    }
                }
            }
            if any_fixed {
                let adj_lo = orig_lower.and_then(|l| l.checked_sub(fixed_sum));
                let adj_hi = orig_upper.and_then(|u| u.checked_sub(fixed_sum));
                let lo_ok = orig_lower.is_none() || adj_lo.is_some_and(strengthen::side_fits);
                let hi_ok = orig_upper.is_none() || adj_hi.is_some_and(strengthen::side_fits);
                if lo_ok && hi_ok {
                    working.rewrite_row(row_id, std::mem::take(&mut live_terms), adj_lo, adj_hi);
                }
            }
        }

        Ok(true)
    }
}

/// Propagates exact `i128` row activity bounds to remove redundant rows, drop redundant sides,
/// and tighten column bounds.
pub(crate) struct Activity;

impl Activity {
    pub(crate) fn run(
        working: &mut working::Working,
        sorted_rows: &[u32],
        scheduler: &mut scheduler::PresolveScheduler<'_>,
        cancel: Option<&AtomicBool>,
    ) -> Result<bool, outcome::Contradiction> {
        let mut terms: Vec<(u32, i64)> = Vec::new();
        for &row_slot in sorted_rows {
            if scheduler::PresolveScheduler::flag_cancelled(cancel)
                || !scheduler.record_work(1).is_running()
            {
                return Ok(false);
            }
            let Ok(row_idx) = usize::try_from(row_slot) else {
                continue;
            };
            let Some(listed) = working.matrix.rows.get(row_idx) else {
                continue;
            };
            if listed.liveness() != working_row::Liveness::Live
                || listed.guard() == working_row::Guard::Protected
            {
                continue;
            }
            let row_id = row::Id::new(row_slot);
            let row_guard = listed.guard();
            terms.clear();
            terms.extend_from_slice(listed.terms());
            let lower = listed.lower();
            let upper = listed.upper();
            let term_work = u64::try_from(terms.len() / 8 + 1).unwrap_or(1);
            working.charge(u64::try_from(terms.len()).unwrap_or(u64::MAX));
            if !scheduler.record_work(term_work).is_running() {
                return Ok(false);
            }

            let Some(span) =
                working_row::Span::over(&terms, &working.columns.boxes, &working.columns.opens)
            else {
                continue;
            };
            let (open_least, open_most) = span.open();
            if let Some(lo) = lower
                && open_most == 0
                && span.most() < lo
            {
                let c = outcome::Contradiction::Row(row_id);
                working.record_contradiction(c);
                return Err(c);
            }
            if let Some(hi) = upper
                && open_least == 0
                && span.least() > hi
            {
                let c = outcome::Contradiction::Row(row_id);
                working.record_contradiction(c);
                return Err(c);
            }
            if row_guard != working_row::Guard::Open {
                continue;
            }
            let lo_sat = lower.is_none_or(|lo| open_least == 0 && span.least() >= lo);
            let hi_sat = upper.is_none_or(|hi| open_most == 0 && span.most() <= hi);
            if lo_sat && hi_sat {
                if working.remove_row(row_id, record::Record::RowRemoved { row: row_id }) {
                    scheduler.record_yield(scheduler::ReductionYield::RowElim, 1);
                }
                continue;
            }
            if lo_sat && lower.is_some() && upper.is_some() {
                working.drop_row_side(
                    row_id,
                    domain::Side::Lower,
                    record::Record::SideDropped {
                        row: row_id,
                        side: domain::Side::Lower,
                    },
                );
            } else if hi_sat && lower.is_some() && upper.is_some() {
                working.drop_row_side(
                    row_id,
                    domain::Side::Upper,
                    record::Record::SideDropped {
                        row: row_id,
                        side: domain::Side::Upper,
                    },
                );
            }
            let Some(updated_row) = working.matrix.rows.get(row_idx) else {
                continue;
            };
            let cur_sides = (updated_row.lower(), updated_row.upper());
            let mut fresh_span = span;
            for &(col_slot, coeff) in &terms {
                if coeff == 0 {
                    continue;
                }
                let Ok(col_idx) = usize::try_from(col_slot) else {
                    continue;
                };
                let (Some(&col_bounds), Some(&col_open), Some(&col_kind)) = (
                    working.columns.boxes.get(col_idx),
                    working.columns.opens.get(col_idx),
                    working.columns.kinds.get(col_idx),
                ) else {
                    continue;
                };
                let ded = implied::Implied::of(
                    &fresh_span,
                    cur_sides,
                    coeff,
                    (col_bounds, col_open),
                    col_kind,
                );
                for item in ded.into_iter().flatten() {
                    let (side, bound_val) = item;
                    let Some(&prev_bounds) = working.columns.boxes.get(col_idx) else {
                        continue;
                    };
                    let Some(&prev_open) = working.columns.opens.get(col_idx) else {
                        continue;
                    };
                    let val =
                        match rewrite::check_side_bound(prev_bounds, prev_open, side, bound_val) {
                            rewrite::CheckedBound::Infeasible => {
                                let c = outcome::Contradiction::Column {
                                    column: column::Id::new(col_slot),
                                    row: row_id,
                                };
                                working.record_contradiction(c);
                                return Err(c);
                            }
                            rewrite::CheckedBound::Skip => continue,
                            rewrite::CheckedBound::Apply(val) => val,
                        };
                    let rec = record::Record::Tightened {
                        column: column::Id::new(col_slot),
                        side,
                        value: val,
                        row: row_id,
                    };
                    match working.apply_bound(col_slot, side, val, Some(rec), Some(row_id)) {
                        rewrite::BoundUpdate::Updated => {
                            scheduler.record_yield(scheduler::ReductionYield::Bound, 1);
                            if let (Some(&next_bounds), Some(&next_open)) = (
                                working.columns.boxes.get(col_idx),
                                working.columns.opens.get(col_idx),
                            ) && fresh_span
                                .update_term(coeff, prev_bounds, prev_open, next_bounds, next_open)
                                .is_none()
                            {
                                let Some(recomputed) = working_row::Span::over(
                                    &terms,
                                    &working.columns.boxes,
                                    &working.columns.opens,
                                ) else {
                                    break;
                                };
                                fresh_span = recomputed;
                            }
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
        }

        Ok(true)
    }
}

/// Fixes unprotected columns with zero live constraint occurrences at a bounded optimal extreme.
pub(crate) struct Empty;

impl Empty {
    pub(crate) fn run(
        working: &mut working::Working,
        acceptance: acceptor::Acceptance,
        scheduler: &mut scheduler::PresolveScheduler<'_>,
        cancel: Option<&AtomicBool>,
    ) -> Result<bool, outcome::Contradiction> {
        let dirty_cols = working.journal.dirty.take_cols_sorted();
        for col_slot in dirty_cols {
            if scheduler::PresolveScheduler::flag_cancelled(cancel)
                || !scheduler.record_work(1).is_running()
            {
                return Ok(false);
            }
            let Ok(col_idx) = usize::try_from(col_slot) else {
                continue;
            };
            if working.is_eliminated(col_slot)
                || working.guards.protected.column(col_idx) != protected::Guard::Open
                || working.live_column_degree(col_slot) != 0
                || objective::touches_pinned(&working.matrix.objectives, column::Id::new(col_slot))
            {
                continue;
            }
            let (Some(&bounds), Some(&open), Some(&cost)) = (
                working.columns.boxes.get(col_idx),
                working.columns.opens.get(col_idx),
                working.columns.costs.get(col_idx),
            ) else {
                continue;
            };
            let is_forced = open.both_bounded() && bounds.is_fixed();
            if !is_forced && acceptance == acceptor::Acceptance::Refusing {
                continue;
            }
            if working
                .guards
                .steered
                .get(col_idx)
                .copied()
                .is_some_and(|s| s == working::SteeringStatus::Steered)
                && (open.is_lower_open() || open.is_upper_open())
            {
                // Avoid guessing unbounded direction if mixed objective signs pull opposite ways.
                if matches!(cost, objective::LexCostProfile::Mixed) {
                    continue;
                }
            }
            let target = if cost.is_zero() {
                if !open.is_lower_open() {
                    bounds.lower()
                } else if !open.is_upper_open() {
                    bounds.upper()
                } else {
                    0
                }
            } else if cost.is_nonnegative() {
                if open.is_lower_open() {
                    continue;
                }
                bounds.lower()
            } else if cost.is_nonpositive() {
                if open.is_upper_open() {
                    continue;
                }
                bounds.upper()
            } else {
                continue;
            };
            let reason = if is_forced {
                record::Fixing::Forced
            } else {
                record::Fixing::Chosen
            };
            if working.fix_column(col_slot, target, reason, None) == rewrite::BoundUpdate::Updated {
                scheduler.record_yield(scheduler::ReductionYield::Fix, 1);
            }
        }

        Ok(true)
    }
}

/// Divides each live integer row (or exact mixed row) by `gcd(|a_j|) > 1`.
pub(crate) struct Gcd;

impl Gcd {
    pub(crate) fn run(
        working: &mut working::Working,
        prescreen_max_abs: i128,
        scheduler: &mut scheduler::PresolveScheduler<'_>,
        cancel: Option<&AtomicBool>,
    ) -> Result<bool, outcome::Contradiction> {
        let mut terms: Vec<(u32, i64)> = Vec::new();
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
            let row_id = row::Id::new(row_slot);
            let raw_terms = listed.terms();
            let lower = listed.lower();
            let upper = listed.upper();
            let term_work = u64::try_from(raw_terms.len() / 8 + 1).unwrap_or(1);
            let entries = u64::try_from(raw_terms.len()).unwrap_or(u64::MAX);
            // Fast zero-allocation pre-screen: skip rows with any unfixed |a| == 1 or gcd_u64 == 1.
            let mut g_screen = 0_u64;
            let mut unfixed_screen = 0_usize;
            for &(slot, coeff) in raw_terms {
                if coeff == 0 {
                    continue;
                }
                let Ok(ci) = usize::try_from(slot) else {
                    g_screen = 1;
                    break;
                };
                let (Some(&b), Some(&o)) =
                    (working.columns.boxes.get(ci), working.columns.opens.get(ci))
                else {
                    g_screen = 1;
                    break;
                };
                if o.both_bounded() && b.is_fixed() {
                    continue;
                }
                unfixed_screen = unfixed_screen.saturating_add(1);
                let abs_c = coeff.unsigned_abs();
                if abs_c == 1 {
                    g_screen = 1;
                    break;
                }
                g_screen = strengthen::RowMath::gcd_u64(g_screen, abs_c);
                if g_screen == 1 {
                    break;
                }
            }
            if unfixed_screen > 0 && g_screen <= 1 {
                working.charge(entries);
                if !scheduler.record_work(term_work).is_running() {
                    return Ok(false);
                }
                continue;
            }

            terms.clear();
            terms.extend_from_slice(raw_terms);
            working.charge(entries);
            if !scheduler.record_work(term_work).is_running() {
                return Ok(false);
            }
            match strengthen::RowMath::scale_row_prescreened(
                &terms,
                lower,
                upper,
                working.column_view(),
                prescreen_max_abs,
            ) {
                strengthen::ScaleResult::Unchanged | strengthen::ScaleResult::Invalid => {}
                strengthen::ScaleResult::Infeasible => {
                    let c = outcome::Contradiction::Row(row_id);
                    working.record_contradiction(c);
                    return Err(c);
                }
                strengthen::ScaleResult::Tautological => {
                    if working.remove_row(row_id, record::Record::RowRemoved { row: row_id }) {
                        scheduler.record_yield(scheduler::ReductionYield::RowElim, 1);
                    }
                }
                strengthen::ScaleResult::Scaled {
                    terms: scaled,
                    lower: new_lo,
                    upper: new_hi,
                } => {
                    let first_old = terms
                        .iter()
                        .find(|&&(slot, a)| {
                            a != 0
                                && usize::try_from(slot).ok().is_some_and(|ci| {
                                    working
                                        .columns
                                        .opens
                                        .get(ci)
                                        .zip(working.columns.boxes.get(ci))
                                        .is_some_and(|(o, b)| !(o.both_bounded() && b.is_fixed()))
                                })
                        })
                        .map(|&(slot, a)| (slot, a));
                    let divisor = first_old
                        .and_then(|(slot, old_a)| {
                            scaled
                                .iter()
                                .find(|&&(s, _)| s == slot)
                                .and_then(|&(_, new_a)| {
                                    u64::try_from((i128::from(old_a) / i128::from(new_a)).abs())
                                        .ok()
                                })
                        })
                        .unwrap_or(1);
                    if divisor > 1 {
                        working.rewrite_row(row_id, scaled, new_lo, new_hi);
                        working.journal.log.records.push(record::Record::RowScaled {
                            row: row_id,
                            divisor,
                        });
                        scheduler.record_yield(scheduler::ReductionYield::Bound, 1);
                    }
                }
            }
        }

        Ok(true)
    }
}

/// Upgrades a continuous column to implied-integer when an equality defines it as an integer
/// linear combination of integral columns and an integer right-hand side.
pub(crate) struct ImpliedInt;

impl ImpliedInt {
    pub(crate) fn run(
        working: &mut working::Working,
        prescreen_max_abs: i128,
        scheduler: &mut scheduler::PresolveScheduler<'_>,
        cancel: Option<&AtomicBool>,
    ) -> Result<bool, outcome::Contradiction> {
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
                || listed.guard() == working_row::Guard::Protected
            {
                continue;
            }
            let (Some(lo), Some(hi)) = (listed.lower(), listed.upper()) else {
                continue;
            };
            if lo != hi {
                continue;
            }
            let row_entries = listed.entries();
            let row_terms = listed.terms();
            let mut candidate: Option<(u32, i64)> = None;
            let mut multiple_continuous = false;
            for &(col_slot, a) in row_terms {
                if a == 0 {
                    continue;
                }
                let Ok(col_idx) = usize::try_from(col_slot) else {
                    multiple_continuous = true;
                    break;
                };
                let (Some(&b), Some(&open), Some(&kind)) = (
                    working.columns.boxes.get(col_idx),
                    working.columns.opens.get(col_idx),
                    working.columns.kinds.get(col_idx),
                ) else {
                    multiple_continuous = true;
                    break;
                };
                if open.both_bounded() && b.is_fixed() {
                    continue;
                }
                if kind == column::Integrality::Continuous {
                    if candidate.is_some() {
                        multiple_continuous = true;
                        break;
                    }
                    candidate = Some((col_slot, a));
                }
            }
            let Some((cont_slot, a_cont)) = candidate else {
                working.charge(row_entries);
                continue;
            };
            if multiple_continuous || a_cont == 0 {
                working.charge(row_entries);
                continue;
            }
            let a_abs = i128::from(a_cont).abs();
            let exact_div =
                strengthen::RowMath::prescreen_divides_i128(lo, a_abs, prescreen_max_abs)
                    && row_terms.iter().all(|&(col_slot, a)| {
                        if col_slot == cont_slot || a == 0 {
                            return true;
                        }
                        let Ok(ci) = usize::try_from(col_slot) else {
                            return false;
                        };
                        let fixed_int = working
                            .columns
                            .boxes
                            .get(ci)
                            .zip(working.columns.opens.get(ci))
                            .is_some_and(|(b, o)| o.both_bounded() && b.is_fixed());
                        if fixed_int {
                            let prod = i128::from(a).saturating_mul(i128::from(
                                working.columns.boxes.get(ci).map_or(0, |b| b.lower()),
                            ));
                            strengthen::RowMath::prescreen_divides_i128(
                                prod,
                                a_abs,
                                prescreen_max_abs,
                            )
                        } else {
                            strengthen::RowMath::prescreen_divides_i128(
                                i128::from(a),
                                a_abs,
                                prescreen_max_abs,
                            )
                        }
                    });
            working.charge(row_entries);
            if exact_div {
                let col_id = column::Id::new(cont_slot);
                let row_id = row::Id::new(row_slot);
                if working.upgrade_implied_integer(col_id, row_id) {
                    scheduler.record_yield(scheduler::ReductionYield::Bound, 1);
                }
            }
        }

        Ok(true)
    }
}
