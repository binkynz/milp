//! Exact independent replay verification and minimal dependency-chain extraction for presolve
//! infeasibility proofs.
//!
//! # References
//!
//! - K. K. H. Cheung, A. Gleixner, D. E. Steffy (2017). Verifying integer programming results. In
//!   IPCO 2017, Lecture Notes in Computer Science 10328, Springer, pp. 148-160.

mod contradiction;
mod dependency;
pub(crate) mod probe;
mod substitutions;

use milp_core::model::{column, problem, row};
use milp_core::{clock, domain};

use crate::clique;
use crate::clique::bounds;
use crate::implied;
use crate::outcome;
use crate::record;
use crate::scheduler;
use crate::working::{canonical, probe as working_probe, row as working_row, strengthen};

/// Verifies that every step in `records` follows validly from `problem` and concludes with
/// `contradiction`.
#[must_use]
pub fn check(
    problem: &problem::MipProblem,
    records: &[record::Record],
    contradiction: &outcome::Contradiction,
) -> bool {
    let mut boxes: Vec<domain::Bounds> = problem
        .columns()
        .iter()
        .map(|(_, col)| col.domain_bounds())
        .collect();
    let mut opens: Vec<working_row::Open> = problem
        .columns()
        .iter()
        .map(|(_, col)| working_row::Open::from_column(col))
        .collect();
    let mut kinds: Vec<column::Integrality> = problem
        .columns()
        .iter()
        .map(|(_, col)| col.integrality())
        .collect();
    let mut rows: Vec<working_row::Row> = problem
        .rows()
        .iter()
        .map(|(_, r)| {
            let guard = match r.origin() {
                row::Origin::Level(_) => working_row::Guard::Protected,
                row::Origin::Model(_) => working_row::Guard::Open,
            };
            working_row::Row::from_model(r, guard)
        })
        .collect();
    for indicator in problem.indicators().records() {
        if let Some(model_row) = problem.rows().get(indicator.row())
            && let Some(listed) = rows.get_mut(indicator.row().slot())
        {
            *listed = working_row::Row::from_model(model_row, working_row::Guard::Protected);
        }
    }
    let mut by_column = contradiction::build_incidence(&rows, boxes.len());

    for &rec in records {
        if !step(
            &mut rows,
            &mut by_column,
            &mut boxes,
            &mut opens,
            &mut kinds,
            rec,
        ) {
            return false;
        }
    }

    contradiction::verify_contradiction(&rows, &by_column, &boxes, &opens, &kinds, contradiction)
}

/// Extracts a pruned dependency subsequence of `records` ending in `contradiction`.
#[must_use]
pub fn chain(
    problem: &problem::MipProblem,
    records: &[record::Record],
    contradiction: &outcome::Contradiction,
) -> Vec<record::Record> {
    dependency::extract(problem, records, contradiction)
}

fn step(
    rows: &mut [working_row::Row],
    by_column: &mut Vec<Vec<(u32, i64)>>,
    boxes: &mut [domain::Bounds],
    opens: &mut [working_row::Open],
    kinds: &mut [column::Integrality],
    rec: record::Record,
) -> bool {
    match rec {
        record::Record::Tightened {
            column,
            side,
            value,
            row,
        } => {
            let Some(listed) = rows.get(row.slot()) else {
                return false;
            };
            if listed.liveness() != working_row::Liveness::Live {
                return false;
            }
            let Some(span) = working_row::Span::over(listed.terms(), boxes, opens) else {
                return false;
            };
            let Some(coeff) = listed
                .terms()
                .iter()
                .find(|&&(c, _)| c == column.get())
                .map(|&(_, a)| a)
            else {
                return false;
            };
            let (Some(&b), Some(&o), Some(&k)) = (
                boxes.get(column.slot()),
                opens.get(column.slot()),
                kinds.get(column.slot()),
            ) else {
                return false;
            };
            let implied =
                implied::Implied::of(&span, (listed.lower(), listed.upper()), coeff, (b, o), k);
            let ok = implied.into_iter().flatten().any(|(s, v)| {
                s == side
                    && match side {
                        domain::Side::Lower => v >= i128::from(value),
                        domain::Side::Upper => v <= i128::from(value),
                    }
            });
            if !ok {
                return false;
            }
            contradiction::apply_box_update(boxes, opens, column.slot(), side, value)
        }
        record::Record::CliqueTightened {
            column,
            side,
            value,
            row,
            witness: _,
        } => {
            let Some(listed) = rows.get(row.slot()) else {
                return false;
            };
            if listed.liveness() != working_row::Liveness::Live {
                return false;
            }
            let Some(coeff) = listed
                .terms()
                .iter()
                .find(|&&(c, _)| c == column.get())
                .map(|&(_, a)| a)
            else {
                return false;
            };
            let Some(&k) = kinds.get(column.slot()) else {
                return false;
            };
            let col_view = working_row::ColumnView::new(boxes, opens, kinds);
            let Some(table) = clique::CliqueTable::extract(
                probe::live_row_slices(rows),
                col_view,
                contradiction::REPLAY_CLIQUE_CAP,
                None,
                None,
            ) else {
                return false;
            };
            let allow = |_: usize, w: u32| w != row.get();
            let (r_lo, r_hi, _, _) = bounds::row_clique_bounds_filtered(
                &table,
                listed.terms(),
                col_view,
                bounds::EvalColumnMode::Excluding(column.get()),
                &allow,
            );
            let ded = implied::Implied::from_rest(
                (r_lo, r_hi),
                (listed.lower(), listed.upper()),
                coeff,
                k,
            );
            let ok = ded.into_iter().flatten().any(|(s, v)| {
                s == side
                    && match side {
                        domain::Side::Lower => v >= i128::from(value),
                        domain::Side::Upper => v <= i128::from(value),
                    }
            });
            ok && contradiction::apply_box_update(boxes, opens, column.slot(), side, value)
        }
        record::Record::ProbedTightened {
            column,
            side,
            value,
            probe,
        } => probe::verify_probed_tightened(
            rows,
            by_column,
            boxes,
            opens,
            kinds,
            (column, side, value, probe),
        ),
        record::Record::RowRemoved { row } => {
            let Some(listed) = rows.get(row.slot()) else {
                return false;
            };
            if listed.liveness() != working_row::Liveness::Live
                || listed.guard() != working_row::Guard::Open
            {
                return false;
            }
            let Some(span) = working_row::Span::over(listed.terms(), boxes, opens) else {
                return false;
            };
            let (open_lo, open_hi) = span.open();
            let lo_sat = listed
                .lower()
                .is_none_or(|lo| open_lo == 0 && span.least() >= lo);
            let hi_sat = listed
                .upper()
                .is_none_or(|hi| open_hi == 0 && span.most() <= hi);
            if !(lo_sat && hi_sat) {
                return false;
            }
            if let Some(listed_mut) = rows.get_mut(row.slot()) {
                listed_mut.remove();
                *by_column = contradiction::build_incidence(rows, boxes.len());
                return true;
            }
            false
        }
        record::Record::CliqueSubsumedRemoved { row, by } => {
            if row == by {
                return false;
            }
            let (Some(target), Some(witness)) = (rows.get(row.slot()), rows.get(by.slot())) else {
                return false;
            };
            if target.liveness() != working_row::Liveness::Live
                || target.guard() != working_row::Guard::Open
                || witness.liveness() != working_row::Liveness::Live
            {
                return false;
            }
            let col_view = working_row::ColumnView::new(boxes, opens, kinds);
            let t_slice = clique::RowSlice {
                id: row,
                terms: target.terms(),
                lower: target.lower(),
                upper: target.upper(),
                placement: clique::RowPlacement::Active,
            };
            let w_slice = clique::RowSlice {
                id: by,
                terms: witness.terms(),
                lower: witness.lower(),
                upper: witness.upper(),
                placement: if witness.guard() == working_row::Guard::Protected {
                    clique::RowPlacement::Aside
                } else {
                    clique::RowPlacement::Active
                },
            };
            let (Some(t_lits), Some(w_lits)) = (
                clique::pure_at_most_one_literals(t_slice, col_view),
                clique::pure_at_most_one_literals(w_slice, col_view),
            ) else {
                return false;
            };
            if w_lits.len() < t_lits.len()
                || (w_lits.len() == t_lits.len() && by.get() >= row.get())
                || !t_lits.iter().all(|lit| w_lits.binary_search(lit).is_ok())
            {
                return false;
            }
            if let Some(target_mut) = rows.get_mut(row.slot()) {
                target_mut.remove();
                *by_column = contradiction::build_incidence(rows, boxes.len());
                return true;
            }
            false
        }
        record::Record::CliqueRowRemoved { row } => {
            let Some(listed) = rows.get(row.slot()) else {
                return false;
            };
            if listed.liveness() != working_row::Liveness::Live
                || listed.guard() != working_row::Guard::Open
            {
                return false;
            }
            let col_view = working_row::ColumnView::new(boxes, opens, kinds);
            let Some(table) = clique::CliqueTable::extract(
                probe::live_row_slices(rows),
                col_view,
                contradiction::REPLAY_CLIQUE_CAP,
                None,
                None,
            ) else {
                return false;
            };
            let rows_ref = &*rows;
            let allow = |_: usize, w: u32| {
                w != row.get()
                    && usize::try_from(w)
                        .ok()
                        .and_then(|idx| rows_ref.get(idx))
                        .is_some_and(|r| r.liveness() == working_row::Liveness::Live)
            };
            let (least, most, _, _) = bounds::row_clique_bounds_filtered(
                &table,
                listed.terms(),
                col_view,
                bounds::EvalColumnMode::All,
                &allow,
            );
            let lo_sat = listed
                .lower()
                .is_none_or(|lo| least.is_some_and(|act| act >= lo));
            let hi_sat = listed
                .upper()
                .is_none_or(|hi| most.is_some_and(|act| act <= hi));
            if !(lo_sat && hi_sat) {
                return false;
            }
            if let Some(listed_mut) = rows.get_mut(row.slot()) {
                listed_mut.remove();
                *by_column = contradiction::build_incidence(rows, boxes.len());
                return true;
            }
            false
        }
        record::Record::SideDropped { row, side } => {
            let Some(listed) = rows.get(row.slot()) else {
                return false;
            };
            if listed.liveness() != working_row::Liveness::Live
                || listed.guard() != working_row::Guard::Open
            {
                return false;
            }
            let (Some(lo), Some(hi)) = (listed.lower(), listed.upper()) else {
                return false;
            };
            if lo >= hi {
                return false;
            }
            let Some(span) = working_row::Span::over(listed.terms(), boxes, opens) else {
                return false;
            };
            let (open_lo, open_hi) = span.open();
            let ok = match side {
                domain::Side::Lower => open_lo == 0 && span.least() >= lo,
                domain::Side::Upper => open_hi == 0 && span.most() <= hi,
            };
            if !ok {
                return false;
            }
            if let Some(listed_mut) = rows.get_mut(row.slot()) {
                match side {
                    domain::Side::Lower => listed_mut.set_sides(None, Some(hi)),
                    domain::Side::Upper => listed_mut.set_sides(Some(lo), None),
                }
                return true;
            }
            false
        }
        record::Record::CliqueSideDropped { row, side } => {
            let Some(listed) = rows.get(row.slot()) else {
                return false;
            };
            if listed.liveness() != working_row::Liveness::Live
                || listed.guard() != working_row::Guard::Open
            {
                return false;
            }
            let (Some(lo), Some(hi)) = (listed.lower(), listed.upper()) else {
                return false;
            };
            if lo >= hi {
                return false;
            }
            let col_view = working_row::ColumnView::new(boxes, opens, kinds);
            let Some(table) = clique::CliqueTable::extract(
                probe::live_row_slices(rows),
                col_view,
                contradiction::REPLAY_CLIQUE_CAP,
                None,
                None,
            ) else {
                return false;
            };
            let rows_ref = &*rows;
            let allow = |_: usize, w: u32| {
                w != row.get()
                    && usize::try_from(w)
                        .ok()
                        .and_then(|idx| rows_ref.get(idx))
                        .is_some_and(|r| r.liveness() == working_row::Liveness::Live)
            };
            let (least, most, _, _) = bounds::row_clique_bounds_filtered(
                &table,
                listed.terms(),
                col_view,
                bounds::EvalColumnMode::All,
                &allow,
            );
            let ok = match side {
                domain::Side::Lower => least.is_some_and(|act| act >= lo),
                domain::Side::Upper => most.is_some_and(|act| act <= hi),
            };
            if !ok {
                return false;
            }
            if let Some(listed_mut) = rows.get_mut(row.slot()) {
                match side {
                    domain::Side::Lower => listed_mut.set_sides(None, Some(hi)),
                    domain::Side::Upper => listed_mut.set_sides(Some(lo), None),
                }
                return true;
            }
            false
        }
        record::Record::RowScaled { row, .. } => {
            let Some(listed) = rows.get(row.slot()) else {
                return false;
            };
            let col_view = working_row::ColumnView::new(boxes, opens, kinds);
            if let strengthen::ScaleResult::Scaled {
                terms,
                lower,
                upper,
            } = strengthen::RowMath::scale_row(
                listed.terms(),
                listed.lower(),
                listed.upper(),
                col_view,
            ) && let Some(r_mut) = rows.get_mut(row.slot())
            {
                r_mut.rewrite_sides(terms, lower, upper);
                *by_column = contradiction::build_incidence(rows, boxes.len());
                return true;
            }
            false
        }
        record::Record::CoefficientTightened { row, column, delta } => {
            let Some(listed) = rows.get(row.slot()) else {
                return false;
            };
            let col_view = working_row::ColumnView::new(boxes, opens, kinds);
            let Some(step) = strengthen::RowMath::apply_coefficient_tighten(
                listed.terms(),
                listed.lower(),
                listed.upper(),
                col_view,
                column.get(),
                delta,
            ) else {
                return false;
            };
            if let Some(r_mut) = rows.get_mut(row.slot()) {
                r_mut.set_coeff_at(step.pos, step.coeff);
                r_mut.set_sides(step.lower, step.upper);
                *by_column = contradiction::build_incidence(rows, boxes.len());
                return true;
            }
            false
        }
        record::Record::CliqueCoefficientTightened {
            row, column, delta, ..
        } => {
            let Some(listed) = rows.get(row.slot()) else {
                return false;
            };
            let col_view = working_row::ColumnView::new(boxes, opens, kinds);
            let Some(table) = clique::CliqueTable::extract(
                probe::live_row_slices(rows),
                col_view,
                contradiction::REPLAY_CLIQUE_CAP,
                None,
                None,
            ) else {
                return false;
            };
            let Some(slack_val) = strengthen::RowMath::unit_span_slack_value(
                listed.terms(),
                listed.lower(),
                listed.upper(),
                col_view,
                column.get(),
            ) else {
                return false;
            };
            let allow = |_: usize, w: u32| w != row.get();
            let (c_lo, c_hi, _, _) = bounds::row_clique_bounds_filtered(
                &table,
                listed.terms(),
                col_view,
                bounds::EvalColumnMode::Pinned {
                    column: column.get(),
                    value: slack_val,
                },
                &allow,
            );
            let m_slack = match (listed.lower(), listed.upper()) {
                (None, Some(_)) => c_hi,
                (Some(_), None) => c_lo,
                _ => None,
            };
            let Some(m_s) = m_slack else {
                return false;
            };
            let Some(step) = strengthen::RowMath::apply_coefficient_tighten_with_bound(
                listed.terms(),
                listed.lower(),
                listed.upper(),
                col_view,
                column.get(),
                delta,
                m_s,
            ) else {
                return false;
            };
            if let Some(r_mut) = rows.get_mut(row.slot()) {
                r_mut.set_coeff_at(step.pos, step.coeff);
                r_mut.set_sides(step.lower, step.upper);
                *by_column = contradiction::build_incidence(rows, boxes.len());
                return true;
            }
            false
        }
        record::Record::ProbedCoefficientTightened {
            row,
            column,
            delta,
            probe,
        } => {
            if delta <= 0 {
                return false;
            }
            let Some(listed) = rows.get(row.slot()) else {
                return false;
            };
            if listed.liveness() != working_row::Liveness::Live
                || listed.guard() != working_row::Guard::Open
            {
                return false;
            }
            if !matches!(
                (listed.lower(), listed.upper()),
                (None, Some(_)) | (Some(_), None)
            ) {
                return false;
            }
            if !strengthen::RowMath::is_unit_span_integer(column.slot(), boxes, opens, kinds)
                || !strengthen::RowMath::is_unit_span_integer(probe.slot(), boxes, opens, kinds)
            {
                return false;
            }
            let Some(&probe_bounds) = boxes.get(probe.slot()) else {
                return false;
            };
            let mut work_clock =
                clock::WorkClock::new(clock::WorkerId::new(0), clock::FamilyWeights::uniform());
            let mut dummy_sched = scheduler::PresolveScheduler::new(&mut work_clock, None);
            let engine = working_probe::ProbeEngine::new(rows, by_column, boxes, opens, kinds);
            let o0 = engine.probe_branch(
                probe.get(),
                probe_bounds.lower(),
                1_024,
                &mut dummy_sched,
                None,
            );
            let o1 = engine.probe_branch(
                probe.get(),
                probe_bounds.upper(),
                1_024,
                &mut dummy_sched,
                None,
            );
            if matches!(
                (o0, o1),
                (working_probe::BranchOutcome::Interrupted, _)
                    | (_, working_probe::BranchOutcome::Interrupted)
            ) {
                return false;
            }
            let col_view = working_row::ColumnView::new(boxes, opens, kinds);
            let Some(step) = strengthen::RowMath::apply_coefficient_tighten(
                listed.terms(),
                listed.lower(),
                listed.upper(),
                col_view,
                column.get(),
                delta,
            ) else {
                return false;
            };
            if let Some(r_mut) = rows.get_mut(row.slot()) {
                r_mut.set_coeff_at(step.pos, step.coeff);
                r_mut.set_sides(step.lower, step.upper);
                *by_column = contradiction::build_incidence(rows, boxes.len());
                return true;
            }
            false
        }
        record::Record::RowMerged { row, into } => {
            let (Some(r_drop), Some(r_keep)) = (rows.get(row.slot()), rows.get(into.slot())) else {
                return false;
            };
            let first = (r_keep.terms(), r_keep.lower(), r_keep.upper());
            let second = (r_drop.terms(), r_drop.lower(), r_drop.upper());
            match canonical::Canonical::merge_rows(first, second, boxes, opens, kinds) {
                canonical::MergeResult::Merged {
                    terms,
                    lower,
                    upper,
                } => {
                    if let Some(keep_mut) = rows.get_mut(into.slot()) {
                        keep_mut.rewrite_sides(terms, lower, upper);
                    }
                    if let Some(drop_mut) = rows.get_mut(row.slot()) {
                        drop_mut.remove();
                    }
                    *by_column = contradiction::build_incidence(rows, boxes.len());
                    true
                }
                canonical::MergeResult::Infeasible | canonical::MergeResult::Invalid => false,
            }
        }
        other @ (record::Record::ImpliedInteger { .. }
        | record::Record::Substituted { .. }
        | record::Record::ScaledSubstituted { .. }
        | record::Record::SlackFolded { .. }
        | record::Record::BoundSubstituted { .. }
        | record::Record::ProbedSubstituted { .. }
        | record::Record::Fixed { .. }) => {
            substitutions::step(rows, by_column, boxes, opens, kinds, other)
        }
        record::Record::Merged { .. } | record::Record::Joined { .. } => true,
    }
}
