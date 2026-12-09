//! Clique-driven dominance, subsumption, and probing presolve pass.
//!
//! # References
//!
//! - Tobias Achterberg, Robert E. Bixby, Zonghao Gu, Edward Rothberg, Dieter Weninger (2020).
//!   Presolve reductions in mixed integer programming. INFORMS Journal on Computing 32(2):473-506.
//! - M. W. P. Savelsbergh (1994). Preprocessing and probing techniques for mixed integer
//!   programming problems. ORSA Journal on Computing 6(4):445-454.

use std::cmp::Reverse;
use std::sync::atomic::AtomicBool;

use milp_core::domain;
use milp_core::model::{column, row};

use crate::clique;
use crate::clique::{bounds, graph};
use crate::implied;
use crate::outcome;
use crate::protected;
use crate::record;
use crate::scheduler;
use crate::working;
use crate::working::{probe, rewrite, row as working_row, strengthen, substitute};

const MAX_CLIQUE_TIGHTEN_LEN: usize = 256;
const MAX_CLIQUE_TIGHTEN_WORK: u64 = 128_000;
const MAX_SUBSUME_SCAN: usize = 64;

#[derive(Clone, Copy)]
struct TightenRowTarget {
    row_id: row::Id,
    max_sweeps: u32,
}

/// Applies clique-table subsumption removal, clique-partitioned bound/coefficient tightening, and
/// 2-SAT implication harvesting inside [`working::Working`].
pub(crate) struct CliquePass;

impl CliquePass {
    pub(crate) fn remove_subsumed(
        working: &mut working::Working,
        cliques: &clique::CliqueTable,
        scheduler: &mut scheduler::PresolveScheduler<'_>,
        cancel: Option<&AtomicBool>,
    ) -> Result<bool, outcome::Contradiction> {
        if cliques.cliques().is_empty() {
            for listed in &working.matrix.rows {
                if listed.liveness() == working_row::Liveness::Live
                    && listed.guard() == working_row::Guard::Open
                    && (scheduler::PresolveScheduler::flag_cancelled(cancel)
                        || !scheduler.record_work(1).is_running())
                {
                    return Ok(false);
                }
            }
            return Ok(true);
        }
        let mut candidates: Vec<(usize, u32)> = Vec::new();
        for (row_idx, listed) in working.matrix.rows.iter().enumerate() {
            if scheduler::PresolveScheduler::flag_cancelled(cancel) {
                return Ok(false);
            }
            if listed.liveness() != working_row::Liveness::Live
                || listed.guard() != working_row::Guard::Open
            {
                continue;
            }
            if let Ok(slot) = u32::try_from(row_idx) {
                candidates.push((listed.terms().len(), slot));
            }
        }
        candidates.sort_unstable();

        let mut retired_rows = vec![false; working.matrix.rows.len()];
        for (_, row_slot) in candidates {
            if scheduler::PresolveScheduler::flag_cancelled(cancel)
                || !scheduler.record_work(1).is_running()
            {
                return Ok(false);
            }
            let Ok(row_idx) = usize::try_from(row_slot) else {
                continue;
            };
            if retired_rows.get(row_idx).copied().unwrap_or(false) {
                continue;
            }
            let Some(listed) = working.matrix.rows.get(row_idx) else {
                continue;
            };
            if listed.liveness() != working_row::Liveness::Live
                || listed.guard() != working_row::Guard::Open
            {
                continue;
            }
            let slice = clique::RowSlice {
                id: row::Id::new(row_slot),
                terms: listed.terms(),
                lower: listed.lower(),
                upper: listed.upper(),
                placement: clique::RowPlacement::Active,
            };
            let Some(lits) = clique::pure_at_most_one_literals(slice, working.column_view()) else {
                continue;
            };
            // Find any non-retired witness row with strictly larger literal set (or smaller ID on tie).
            let witness = lits.first().and_then(|first| {
                cliques
                    .by_literal(*first)
                    .iter()
                    .take(MAX_SUBSUME_SCAN)
                    .filter_map(|&c_idx| cliques.get(c_idx))
                    .find(|c| {
                        c.row.get() != row_slot
                            && !retired_rows.get(c.row.slot()).copied().unwrap_or(false)
                            && (c.literals.len() > lits.len()
                                || (c.literals.len() == lits.len() && c.row.get() < row_slot))
                            && working
                                .matrix
                                .rows
                                .get(c.row.slot())
                                .is_some_and(|r| r.liveness() == working_row::Liveness::Live)
                            && lits.iter().all(|lit| c.literals.binary_search(lit).is_ok())
                    })
                    .map(|c| c.row)
            });
            if let Some(by) = witness {
                let target = row::Id::new(row_slot);
                if working.remove_row(
                    target,
                    record::Record::CliqueSubsumedRemoved { row: target, by },
                ) {
                    if let Some(slot) = retired_rows.get_mut(row_idx) {
                        *slot = true;
                    }
                    scheduler.record_yield(scheduler::ReductionYield::RowElim, 1);
                }
            }
        }

        Ok(true)
    }

    pub(crate) fn tighten_bounds(
        working: &mut working::Working,
        cliques: &clique::CliqueTable,
        coeff_tighten_sweeps: u32,
        scheduler: &mut scheduler::PresolveScheduler<'_>,
        cancel: Option<&AtomicBool>,
    ) -> Result<bool, outcome::Contradiction> {
        if cliques.cliques().is_empty() {
            return Ok(true);
        }
        let num_cols = working.columns.boxes.len();
        let in_clique: Vec<bool> = (0..num_cols)
            .map(|idx| {
                u32::try_from(idx)
                    .ok()
                    .is_some_and(|slot| cliques.has_column(slot))
            })
            .collect();
        let mut ordered_rows: Vec<(usize, Reverse<usize>, usize)> = (0..working.matrix.rows.len())
            .filter_map(|row_idx| {
                let listed = working.matrix.rows.get(row_idx)?;
                if listed.liveness() != working_row::Liveness::Live
                    || listed.guard() == working_row::Guard::Protected
                    || listed.terms().len() < 2
                    || listed.terms().len() > MAX_CLIQUE_TIGHTEN_LEN
                    || (listed.lower().is_none() && listed.upper().is_none())
                {
                    return None;
                }
                let count = listed
                    .terms()
                    .iter()
                    .filter(|&&(col, a)| {
                        a != 0
                            && usize::try_from(col)
                                .ok()
                                .is_some_and(|idx| in_clique.get(idx).copied().unwrap_or(false))
                    })
                    .count();
                (count >= 2).then_some((listed.terms().len(), Reverse(count), row_idx))
            })
            .collect();
        ordered_rows.sort_unstable();
        let mut clique_work = 0_u64;
        let mut workspace = bounds::RowCliqueWorkspace::new(cliques.cliques().len());
        let mut terms: Vec<(u32, i64)> = Vec::new();

        for (_, _, row_idx) in ordered_rows {
            if clique_work >= MAX_CLIQUE_TIGHTEN_WORK {
                break;
            }
            if scheduler::PresolveScheduler::flag_cancelled(cancel)
                || !scheduler.poll().is_continue()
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
            terms.clear();
            terms.extend_from_slice(listed.terms());
            let lower = listed.lower();
            let upper = listed.upper();
            let entries = listed.entries();
            let cache = bounds::RowCliqueCache::new_with_workspace(
                cliques,
                &terms,
                working.column_view(),
                &mut workspace,
            );
            let row_clique_cost = entries.saturating_mul(4).max(1);
            clique_work = clique_work.saturating_add(row_clique_cost);
            working.charge(entries);
            if !scheduler.record_work(row_clique_cost).is_running() {
                return Ok(false);
            }
            if !cache.has_candidates() {
                continue;
            }
            let row_id = row::Id::new(row_slot);
            let rows_ref = &working.matrix.rows;
            let allow_clique = |_c_idx: usize, witness_row: u32| -> bool {
                witness_row != row_slot
                    && usize::try_from(witness_row)
                        .ok()
                        .and_then(|idx| rows_ref.get(idx))
                        .is_some_and(|r| r.liveness() == working_row::Liveness::Live)
            };
            let (least, most, lo_wit, hi_wit) = cache.evaluate(
                cliques,
                &terms,
                working.column_view(),
                bounds::EvalColumnMode::All,
                bounds::NeedBound::Both,
                &allow_clique,
            );
            if let (Some(lo), Some(hi_act)) = (lower, most)
                && hi_act < lo
            {
                let contradiction = match hi_wit.single_row() {
                    Some(w) => outcome::Contradiction::CliqueRow {
                        row: row_id,
                        witness: Some(w),
                    },
                    None => outcome::Contradiction::Row(row_id),
                };
                working.record_contradiction(contradiction);
                return Err(contradiction);
            }
            if let (Some(hi), Some(lo_act)) = (upper, least)
                && lo_act > hi
            {
                let contradiction = match lo_wit.single_row() {
                    Some(w) => outcome::Contradiction::CliqueRow {
                        row: row_id,
                        witness: Some(w),
                    },
                    None => outcome::Contradiction::Row(row_id),
                };
                working.record_contradiction(contradiction);
                return Err(contradiction);
            }
            let lo_sat = match (lower, least) {
                (None, _) => true,
                (Some(lo), Some(act)) => act >= lo,
                (Some(_), None) => false,
            };
            let hi_sat = match (upper, most) {
                (None, _) => true,
                (Some(hi), Some(act)) => act <= hi,
                (Some(_), None) => false,
            };
            if lo_sat && hi_sat {
                if working.remove_row(row_id, record::Record::CliqueRowRemoved { row: row_id }) {
                    scheduler.record_yield(scheduler::ReductionYield::RowElim, 1);
                }
                continue;
            }
            if lo_sat && lower.is_some() && upper.is_some() {
                working.drop_row_side(
                    row_id,
                    domain::Side::Lower,
                    record::Record::CliqueSideDropped {
                        row: row_id,
                        side: domain::Side::Lower,
                    },
                );
            } else if hi_sat && lower.is_some() && upper.is_some() {
                working.drop_row_side(
                    row_id,
                    domain::Side::Upper,
                    record::Record::CliqueSideDropped {
                        row: row_id,
                        side: domain::Side::Upper,
                    },
                );
            }

            // Re-read current sides after optional side drop for per-term tightening and coeffs.
            let Some(cur_row) = working.matrix.rows.get(row_idx) else {
                continue;
            };
            let cur_lower = cur_row.lower();
            let cur_upper = cur_row.upper();
            let rest_need = match (cur_lower.is_some(), cur_upper.is_some()) {
                (true, true) => bounds::NeedBound::Both,
                (true, false) => bounds::NeedBound::MostOnly,
                (false, true) => bounds::NeedBound::LeastOnly,
                (false, false) => continue,
            };
            let term_cost = u64::try_from(terms.len()).unwrap_or(1).max(1);
            if terms.len() <= 64 && clique_work < MAX_CLIQUE_TIGHTEN_WORK {
                for &(col_slot, coeff) in &terms {
                    if clique_work >= MAX_CLIQUE_TIGHTEN_WORK
                        || scheduler::PresolveScheduler::flag_cancelled(cancel)
                    {
                        break;
                    }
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
                    if col_open.both_bounded() && col_bounds.is_fixed() {
                        continue;
                    }
                    clique_work = clique_work.saturating_add(term_cost);
                    if !scheduler.record_work(term_cost).is_running() {
                        return Ok(false);
                    }
                    let rows_ref = &working.matrix.rows;
                    let allow_c = |_c_idx: usize, witness_row: u32| -> bool {
                        witness_row != row_slot
                            && usize::try_from(witness_row)
                                .ok()
                                .and_then(|idx| rows_ref.get(idx))
                                .is_some_and(|r| r.liveness() == working_row::Liveness::Live)
                    };
                    let (rest_least, rest_most, r_lo_wit, r_hi_wit) = cache.evaluate(
                        cliques,
                        &terms,
                        working.column_view(),
                        bounds::EvalColumnMode::Excluding(col_slot),
                        rest_need,
                        &allow_c,
                    );
                    let ded = implied::Implied::from_rest(
                        (rest_least, rest_most),
                        (cur_lower, cur_upper),
                        coeff,
                        col_kind,
                    );
                    for (slot_idx, item) in ded.into_iter().enumerate() {
                        let Some((side, bound_val)) = item else {
                            continue;
                        };
                        let wit = if slot_idx == 0 { r_lo_wit } else { r_hi_wit };
                        let (Some(&cur_b), Some(&cur_o)) = (
                            working.columns.boxes.get(col_idx),
                            working.columns.opens.get(col_idx),
                        ) else {
                            continue;
                        };
                        let val = match rewrite::check_side_bound(cur_b, cur_o, side, bound_val) {
                            rewrite::CheckedBound::Infeasible => {
                                let contradiction = outcome::Contradiction::CliqueColumn {
                                    column: column::Id::new(col_slot),
                                    row: row_id,
                                    witness: wit.single_row(),
                                };
                                working.record_contradiction(contradiction);
                                return Err(contradiction);
                            }
                            rewrite::CheckedBound::Skip => continue,
                            rewrite::CheckedBound::Apply(val) => val,
                        };
                        let rec = record::Record::CliqueTightened {
                            column: column::Id::new(col_slot),
                            side,
                            value: val,
                            row: row_id,
                            witness: wit.single_row(),
                        };
                        match working.apply_bound(col_slot, side, val, Some(rec), Some(row_id)) {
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
                }
                if clique_work < MAX_CLIQUE_TIGHTEN_WORK {
                    Self::tighten_row_coefficients(
                        working,
                        cliques,
                        &cache,
                        TightenRowTarget {
                            row_id,
                            max_sweeps: coeff_tighten_sweeps,
                        },
                        &mut clique_work,
                        scheduler,
                        cancel,
                    );
                }
            }
        }

        Ok(true)
    }

    fn tighten_row_coefficients(
        working: &mut working::Working,
        cliques: &clique::CliqueTable,
        cache: &bounds::RowCliqueCache,
        target: TightenRowTarget,
        clique_work: &mut u64,
        scheduler: &mut scheduler::PresolveScheduler<'_>,
        cancel: Option<&AtomicBool>,
    ) {
        let TightenRowTarget { row_id, max_sweeps } = target;
        let mut terms: Vec<(u32, i64)> = Vec::new();
        for _sweep in 0..max_sweeps.max(1) {
            if *clique_work >= MAX_CLIQUE_TIGHTEN_WORK
                || scheduler::PresolveScheduler::flag_cancelled(cancel)
            {
                return;
            }
            let Some(cur) = working.matrix.rows.get(row_id.slot()) else {
                return;
            };
            if cur.liveness() != working_row::Liveness::Live
                || cur.guard() != working_row::Guard::Open
            {
                return;
            }
            let (mut cur_lo, mut cur_hi) = (cur.lower(), cur.upper());
            let coeff_need = match (cur_lo, cur_hi) {
                (None, Some(_)) => bounds::NeedBound::MostOnly,
                (Some(_), None) => bounds::NeedBound::LeastOnly,
                _ => return,
            };
            terms.clear();
            terms.extend_from_slice(cur.terms());
            let mut applied = false;
            let row_w = u64::try_from(terms.len()).unwrap_or(1).max(1);
            for pos in 0..terms.len() {
                let Some(&(col_slot, a)) = terms.get(pos) else {
                    continue;
                };
                if a.unsigned_abs() <= 1 {
                    continue;
                }
                if *clique_work >= MAX_CLIQUE_TIGHTEN_WORK {
                    return;
                }
                *clique_work = clique_work.saturating_add(row_w);
                if !scheduler.record_work(row_w).is_running() {
                    return;
                }
                let Some(slack_val) = strengthen::RowMath::unit_span_slack_value(
                    &terms,
                    cur_lo,
                    cur_hi,
                    working.column_view(),
                    col_slot,
                ) else {
                    continue;
                };
                let rows_ref = &working.matrix.rows;
                let allow_c = |_c_idx: usize, witness_row: u32| -> bool {
                    witness_row != row_id.get()
                        && usize::try_from(witness_row)
                            .ok()
                            .and_then(|idx| rows_ref.get(idx))
                            .is_some_and(|r| r.liveness() == working_row::Liveness::Live)
                };
                let (c_least, c_most, lo_wit, hi_wit) = cache.evaluate(
                    cliques,
                    &terms,
                    working.column_view(),
                    bounds::EvalColumnMode::Pinned {
                        column: col_slot,
                        value: slack_val,
                    },
                    coeff_need,
                    &allow_c,
                );
                let (m_slack, delta, wit) = match (cur_lo, cur_hi) {
                    (None, Some(u)) => {
                        let Some(m_s) = c_most else {
                            continue;
                        };
                        let Some(d) = strengthen::RowMath::max_delta_from_slack_at_most(m_s, u, a)
                        else {
                            continue;
                        };
                        (m_s, d, hi_wit)
                    }
                    (Some(lo), None) => {
                        let Some(m_s) = c_least else {
                            continue;
                        };
                        let Some(d) =
                            strengthen::RowMath::max_delta_from_slack_at_least(m_s, lo, a)
                        else {
                            continue;
                        };
                        (m_s, d, lo_wit)
                    }
                    _ => continue,
                };
                let Some(step) = strengthen::RowMath::apply_coefficient_tighten_with_bound(
                    &terms,
                    cur_lo,
                    cur_hi,
                    working.column_view(),
                    col_slot,
                    delta,
                    m_slack,
                ) else {
                    continue;
                };
                if let Some(term_mut) = terms.get_mut(step.pos) {
                    term_mut.1 = step.coeff;
                }
                cur_lo = step.lower;
                cur_hi = step.upper;
                if let Some(row_mut) = working.matrix.rows.get_mut(row_id.slot()) {
                    row_mut.set_coeff_at(step.pos, step.coeff);
                    row_mut.set_sides(cur_lo, cur_hi);
                }
                if let Ok(c_idx) = usize::try_from(col_slot)
                    && let Some(inc) = working.matrix.by_column.get_mut(c_idx)
                    && let Ok(inc_pos) = inc.binary_search_by_key(&row_id.get(), |&(r, _)| r)
                    && let Some(entry) = inc.get_mut(inc_pos)
                {
                    entry.1 = step.coeff;
                }
                working
                    .journal
                    .log
                    .records
                    .push(record::Record::CliqueCoefficientTightened {
                        row: row_id,
                        column: column::Id::new(col_slot),
                        delta,
                        witness: wit.single_row(),
                    });
                working.journal.dirty.push_row(row_id.get());
                scheduler.record_yield(scheduler::ReductionYield::Bound, 1);
                applied = true;
            }
            if !applied {
                break;
            }
        }
    }

    pub(crate) fn harvest_scc(
        working: &mut working::Working,
        implications: &graph::ImplicationGraph,
        scheduler: &mut scheduler::PresolveScheduler<'_>,
        cancel: Option<&AtomicBool>,
    ) -> Result<bool, outcome::Contradiction> {
        if implications.is_empty() {
            return Ok(true);
        }
        let can_sub = |col_slot: u32| -> bool {
            let Ok(idx) = usize::try_from(col_slot) else {
                return false;
            };
            if working.is_eliminated(col_slot)
                || working.is_merged_head(col_slot)
                || working.has_live_indicator_column(col_slot)
                || working.guards.protected.column(idx) != protected::Guard::Open
                || !strengthen::RowMath::is_unit_span_integer(
                    idx,
                    &working.columns.boxes,
                    &working.columns.opens,
                    &working.columns.kinds,
                )
            {
                return false;
            }
            let col_id = column::Id::new(col_slot);
            if crate::working::objective::touches_pinned(&working.matrix.objectives, col_id) {
                return false;
            }

            working.matrix.by_column.get(idx).is_some_and(|rows| {
                rows.iter().all(|&(r, _)| {
                    usize::try_from(r)
                        .ok()
                        .and_then(|r_idx| working.matrix.rows.get(r_idx))
                        .is_none_or(|listed| {
                            listed.liveness() == working_row::Liveness::Removed
                                || listed.guard() == working_row::Guard::Open
                        })
                })
            })
        };
        let Some(analysis) = implications.analyze(can_sub, cancel) else {
            return Ok(false);
        };
        if let Some(conflict_col) = analysis.conflict_col {
            if let Ok(idx) = usize::try_from(conflict_col)
                && let Some(&bounds) = working.columns.boxes.get(idx)
                && working
                    .columns
                    .opens
                    .get(idx)
                    .is_some_and(|o| o.both_bounded())
                && bounds.lower().checked_add(1) == Some(bounds.upper())
            {
                let engine = probe::ProbeEngine::new(
                    &working.matrix.rows,
                    &working.matrix.by_column,
                    &working.columns.boxes,
                    &working.columns.opens,
                    &working.columns.kinds,
                );
                let out0 =
                    engine.probe_branch(conflict_col, bounds.lower(), 1_024, scheduler, cancel);
                let out1 =
                    engine.probe_branch(conflict_col, bounds.upper(), 1_024, scheduler, cancel);
                match (out0, out1) {
                    (probe::BranchOutcome::Interrupted, _)
                    | (_, probe::BranchOutcome::Interrupted) => {
                        return Ok(false);
                    }
                    (
                        probe::BranchOutcome::Infeasible { witness_row },
                        probe::BranchOutcome::Infeasible { .. },
                    ) => {
                        let c = outcome::Contradiction::CliqueColumn {
                            column: column::Id::new(conflict_col),
                            row: witness_row.unwrap_or_else(|| row::Id::new(0)),
                            witness: None,
                        };
                        working.record_contradiction(c);
                        return Err(c);
                    }
                    (probe::BranchOutcome::Infeasible { witness_row }, _) => {
                        if working.fix_column(
                            conflict_col,
                            bounds.upper(),
                            record::Fixing::Probed,
                            witness_row,
                        ) == crate::working::rewrite::BoundUpdate::Infeasible
                        {
                            return Err(working.journal.log.contradiction.unwrap_or(
                                outcome::Contradiction::Column {
                                    column: column::Id::new(conflict_col),
                                    row: witness_row.unwrap_or_else(|| row::Id::new(0)),
                                },
                            ));
                        }
                        scheduler.record_yield(scheduler::ReductionYield::Fix, 1);
                    }
                    (_, probe::BranchOutcome::Infeasible { witness_row }) => {
                        if working.fix_column(
                            conflict_col,
                            bounds.lower(),
                            record::Fixing::Probed,
                            witness_row,
                        ) == crate::working::rewrite::BoundUpdate::Infeasible
                        {
                            return Err(working.journal.log.contradiction.unwrap_or(
                                outcome::Contradiction::Column {
                                    column: column::Id::new(conflict_col),
                                    row: witness_row.unwrap_or_else(|| row::Id::new(0)),
                                },
                            ));
                        }
                        scheduler.record_yield(scheduler::ReductionYield::Fix, 1);
                    }
                    _ => {}
                }
            }
            return Ok(true);
        }

        for (col_u32, pol) in analysis.forced {
            if scheduler::PresolveScheduler::flag_cancelled(cancel)
                || !scheduler.record_work(1).is_running()
            {
                return Ok(false);
            }
            let Ok(idx) = usize::try_from(col_u32) else {
                continue;
            };
            let Some(&bounds) = working.columns.boxes.get(idx) else {
                continue;
            };
            let forced_val = match pol {
                clique::Polarity::Positive => bounds.upper(),
                clique::Polarity::Negated => bounds.lower(),
            };
            match working.fix_column(col_u32, forced_val, record::Fixing::Probed, None) {
                crate::working::rewrite::BoundUpdate::Updated => {
                    scheduler.record_yield(scheduler::ReductionYield::Fix, 1);
                }
                crate::working::rewrite::BoundUpdate::Infeasible => {
                    return Err(working.journal.log.contradiction.unwrap_or(
                        outcome::Contradiction::Column {
                            column: column::Id::new(col_u32),
                            row: row::Id::new(0),
                        },
                    ));
                }
                crate::working::rewrite::BoundUpdate::Unchanged => {}
            }
        }

        for equiv in analysis.equivalences {
            let (col_u32, rep_u32, pol) = (equiv.column, equiv.representative, equiv.polarity);
            if scheduler::PresolveScheduler::flag_cancelled(cancel)
                || !scheduler.record_work(1).is_running()
            {
                return Ok(false);
            }
            let (Some(c_idx), Some(r_idx)) =
                (usize::try_from(col_u32).ok(), usize::try_from(rep_u32).ok())
            else {
                continue;
            };
            let (Some(&cb), Some(&rb)) = (
                working.columns.boxes.get(c_idx),
                working.columns.boxes.get(r_idx),
            ) else {
                continue;
            };
            if cb.is_fixed() || rb.is_fixed() {
                continue;
            }
            let Some((relation, rhs, coeff)) = (match pol {
                clique::Polarity::Positive => i128::from(cb.lower())
                    .checked_sub(i128::from(rb.lower()))
                    .map(|rhs| (record::Relation::Direct, rhs, 1_i64)),
                clique::Polarity::Negated => i128::from(cb.lower())
                    .checked_add(i128::from(rb.upper()))
                    .map(|rhs| (record::Relation::Complemented, rhs, -1_i64)),
            }) else {
                continue;
            };
            let _ = clique::unit_literal_value;
            let formula = substitute::Formula {
                column: col_u32,
                denom: 1,
                rhs,
                terms: vec![(rep_u32, coeff)],
            };
            let rec = record::Record::ProbedSubstituted {
                column: column::Id::new(col_u32),
                target: column::Id::new(rep_u32),
                relation,
            };
            if working.commit_substitution(column::Id::new(col_u32), None, formula, rec, 64, 64) {
                scheduler.record_yield(scheduler::ReductionYield::Fix, 1);
            }
        }

        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use milp_core::check;
    use milp_core::clock;
    use milp_core::domain;
    use milp_core::model::{builder, column, row};
    use milp_core::space::{acceptor, point};
    use milp_exact::number;

    use crate::clique;
    use crate::clique::{graph, pass as clique_pass};
    use crate::emit;
    use crate::pass::parallel;
    use crate::primal;
    use crate::scheduler;
    use crate::settings;
    use crate::working;
    use crate::working::rewrite;

    #[test]
    fn harvest_scc_never_substitutes_merged_head_or_breaks_emit() {
        // x0, x1 in [0, 1] are parallel -> merged into head x0 ([0, 2]).
        // Tighten x0 to [0, 1] and couple x0 <-> x2 (x2 in [0, 1]) in an equivalence SCC.
        // Without guarding `is_merged_head`, `harvest_scc` substitutes x0 out and `emit::run`
        // fails closed to `Postsolve::identity()`.
        let mut pb = builder::Builder::new();
        let unit = domain::Bounds::new(0, 1).unwrap();
        let x0 = pb
            .column_domain(unit, column::Integrality::Integer)
            .unwrap();
        let x1 = pb
            .column_domain(unit, column::Integrality::Integer)
            .unwrap();
        let x2 = pb
            .column_domain(unit, column::Integrality::Integer)
            .unwrap();
        let x3 = pb
            .column_domain(
                domain::Bounds::new(0, 2).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let tag = row::Tag::new(0);
        pb.row_domain(
            vec![(x0, 1), (x1, 1), (x3, 1)],
            domain::Range::AtLeast(1),
            row::Origin::Model(tag),
        )
        .unwrap();
        pb.objective(vec![(x0, 2), (x1, 2), (x2, 3), (x3, 1)])
            .unwrap();
        let mip = pb.build();

        let mut work = working::Working::from_problem(&mip, &primal::NoHold::new());
        let mut work_clock =
            clock::WorkClock::new(clock::WorkerId::new(0), clock::FamilyWeights::uniform());
        let mut sched = scheduler::PresolveScheduler::new(&mut work_clock, None);
        assert_eq!(
            parallel::run(
                &mut work,
                &mip,
                settings::ColumnStageMode::On(settings::ColumnReach::DEFAULT),
                acceptor::Acceptance::Every,
                &mut sched,
                None,
            ),
            Ok(true)
        );
        assert!(work.is_merged_head(x0.get()));
        assert_ne!(
            work.apply_bound(x0.get(), domain::Side::Upper, 1, None, None),
            rewrite::BoundUpdate::Infeasible
        );

        let mut impls = graph::ImplicationGraph::new(4);
        let l0 = clique::Literal::new(x0.get(), clique::Polarity::Positive).unwrap();
        let l2 = clique::Literal::new(x2.get(), clique::Polarity::Positive).unwrap();
        impls.add_implication(l0, l2, graph::Witness::Probing);
        impls.add_implication(l2, l0, graph::Witness::Probing);
        impls.normalize();

        assert_eq!(
            clique_pass::CliquePass::harvest_scc(&mut work, &impls, &mut sched, None),
            Ok(true)
        );
        // Merged head `x0` must remain uneliminated while `x2` is substituted into `x0`.
        assert!(!work.is_eliminated(x0.get()));
        assert!(work.is_eliminated(x2.get()));

        let (reduced, postsolve) = emit::run(&work, &mip);
        assert!(!postsolve.is_identity());
        assert_eq!(reduced.columns().len(), 2);

        // Verify uncrush restores a valid solution even when head=1 splits across run members.
        let red_pt = point::Point::new(vec![1, 0]);
        let orig_pt = postsolve.uncrush(&red_pt);
        let rat: Vec<number::Rational> = orig_pt
            .values()
            .iter()
            .copied()
            .map(number::Rational::from)
            .collect();
        assert!(check::check_problem(&mip, &rat, check::CheckMode::Integral).is_ok());
    }
}
