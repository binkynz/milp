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

use crate::clique::{self, bounds};
use crate::implied;
use crate::outcome;
use crate::pass::{indicator as pass_indicator, probe as pass_probe};
use crate::record;
use crate::scheduler;
use crate::working;
use crate::working::{
    canonical, probe as working_probe, row as working_row, strengthen, substitute,
};

/// Verifies that every step in `records` follows validly from `problem` and concludes with
/// `contradiction`.
#[must_use]
pub fn check(
    problem: &problem::MipProblem,
    records: &[record::Record],
    contradiction: &outcome::Contradiction,
) -> bool {
    let boxes: Vec<domain::Bounds> = problem
        .columns()
        .iter()
        .map(|(_, col)| col.domain_bounds())
        .collect();
    let opens: Vec<working_row::Open> = problem
        .columns()
        .iter()
        .map(|(_, col)| working_row::Open::from_column(col))
        .collect();
    let kinds: Vec<column::Integrality> = problem
        .columns()
        .iter()
        .map(|(_, col)| col.integrality())
        .collect();
    let rows: Vec<working_row::Row> = problem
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
    let by_column = contradiction::build_incidence(&rows, boxes.len());
    let cliques = probe::ReplayCliqueIndex::new(rows.len());
    let indicators = working::build_indicators_from_problem(problem);
    let mut state = contradiction::ReplayState {
        rows,
        by_column,
        boxes,
        opens,
        kinds,
        cliques,
        indicators,
    };

    for &rec in records {
        if !step(&mut state, rec) {
            return false;
        }
    }

    contradiction::verify_contradiction(&mut state, contradiction)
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

fn step(state: &mut contradiction::ReplayState, rec: record::Record) -> bool {
    match rec {
        record::Record::Tightened {
            column,
            side,
            value,
            row,
        } => {
            let Some(listed) = state.rows.get(row.slot()) else {
                return false;
            };
            if listed.liveness() != working_row::Liveness::Live {
                return false;
            }
            let Some(span) = working_row::Span::over(listed.terms(), &state.boxes, &state.opens)
            else {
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
                state.boxes.get(column.slot()),
                state.opens.get(column.slot()),
                state.kinds.get(column.slot()),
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
            if contradiction::apply_box_update(
                &mut state.boxes,
                &mut state.opens,
                column.slot(),
                side,
                value,
            ) {
                state.cliques.mark_column(column.slot(), &state.by_column);
                true
            } else {
                false
            }
        }
        record::Record::CliqueTightened {
            column,
            side,
            value,
            row,
            witness: _,
        } => {
            let Some(listed) = state.rows.get(row.slot()) else {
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
            let Some(&k) = state.kinds.get(column.slot()) else {
                return false;
            };
            let terms = listed.terms();
            let row_lower = listed.lower();
            let row_upper = listed.upper();
            let col_view = working_row::ColumnView::new(&state.boxes, &state.opens, &state.kinds);
            let Some(table) = state.cliques.get_or_update(&state.rows, col_view) else {
                return false;
            };
            let allow = |_: usize, w: u32| w != row.get();
            let (r_lo, r_hi, _, _) = bounds::row_clique_bounds_filtered(
                table,
                terms,
                col_view,
                bounds::EvalColumnMode::Excluding(column.get()),
                &allow,
            );
            let ded = implied::Implied::from_rest((r_lo, r_hi), (row_lower, row_upper), coeff, k);
            let ok = ded.into_iter().flatten().any(|(s, v)| {
                s == side
                    && match side {
                        domain::Side::Lower => v >= i128::from(value),
                        domain::Side::Upper => v <= i128::from(value),
                    }
            });
            if ok
                && contradiction::apply_box_update(
                    &mut state.boxes,
                    &mut state.opens,
                    column.slot(),
                    side,
                    value,
                )
            {
                state.cliques.mark_column(column.slot(), &state.by_column);
                true
            } else {
                false
            }
        }
        record::Record::ProbedTightened {
            column,
            side,
            value,
            probe,
        } => {
            let ok = probe::verify_probed_tightened(
                &state.rows,
                &state.by_column,
                &mut state.boxes,
                &mut state.opens,
                &state.kinds,
                (column, side, value, probe),
            ) || pass_probe::replay_verify_probed_tightened(
                &state.rows,
                &state.by_column,
                (
                    &mut state.boxes,
                    &mut state.opens,
                    &state.kinds,
                    &state.indicators,
                ),
                &mut state.cliques,
                (column, side, value, probe),
            );
            if ok {
                state.cliques.mark_column(column.slot(), &state.by_column);
            }
            ok
        }
        record::Record::RowRemoved { row } => {
            let Some(listed) = state.rows.get(row.slot()) else {
                return false;
            };
            if listed.liveness() != working_row::Liveness::Live
                || listed.guard() != working_row::Guard::Open
            {
                return false;
            }
            let Some(span) = working_row::Span::over(listed.terms(), &state.boxes, &state.opens)
            else {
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
            let old_terms = listed.terms().to_vec();
            if let Some(listed_mut) = state.rows.get_mut(row.slot()) {
                listed_mut.remove();
                contradiction::remove_row_from_incidence(
                    &mut state.by_column,
                    row.get(),
                    &old_terms,
                );
                working::retire_indicators_for_row_in(&mut state.indicators, row.get());
                state.cliques.mark_row(row.get());
                return true;
            }
            false
        }
        record::Record::CliqueSubsumedRemoved { row, by } => {
            if row == by {
                return false;
            }
            let (Some(target), Some(witness)) =
                (state.rows.get(row.slot()), state.rows.get(by.slot()))
            else {
                return false;
            };
            if target.liveness() != working_row::Liveness::Live
                || target.guard() != working_row::Guard::Open
                || witness.liveness() != working_row::Liveness::Live
            {
                return false;
            }
            let col_view = working_row::ColumnView::new(&state.boxes, &state.opens, &state.kinds);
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
            let old_terms = target.terms().to_vec();
            if let Some(target_mut) = state.rows.get_mut(row.slot()) {
                target_mut.remove();
                contradiction::remove_row_from_incidence(
                    &mut state.by_column,
                    row.get(),
                    &old_terms,
                );
                working::retire_indicators_for_row_in(&mut state.indicators, row.get());
                state.cliques.mark_row(row.get());
                return true;
            }
            false
        }
        record::Record::CliqueRowRemoved { row } => {
            let Some(listed) = state.rows.get(row.slot()) else {
                return false;
            };
            if listed.liveness() != working_row::Liveness::Live
                || listed.guard() != working_row::Guard::Open
            {
                return false;
            }
            let terms = listed.terms();
            let row_lower = listed.lower();
            let row_upper = listed.upper();
            let col_view = working_row::ColumnView::new(&state.boxes, &state.opens, &state.kinds);
            let Some(table) = state.cliques.get_or_update(&state.rows, col_view) else {
                return false;
            };
            let rows_ref = &state.rows;
            let allow = |_: usize, w: u32| {
                w != row.get()
                    && usize::try_from(w)
                        .ok()
                        .and_then(|idx| rows_ref.get(idx))
                        .is_some_and(|r| r.liveness() == working_row::Liveness::Live)
            };
            let (least, most, _, _) = bounds::row_clique_bounds_filtered(
                table,
                terms,
                col_view,
                bounds::EvalColumnMode::All,
                &allow,
            );
            let lo_sat = row_lower.is_none_or(|lo| least.is_some_and(|act| act >= lo));
            let hi_sat = row_upper.is_none_or(|hi| most.is_some_and(|act| act <= hi));
            if !(lo_sat && hi_sat) {
                return false;
            }
            let old_terms = state
                .rows
                .get(row.slot())
                .map(|r| r.terms().to_vec())
                .unwrap_or_default();
            if let Some(listed_mut) = state.rows.get_mut(row.slot()) {
                listed_mut.remove();
                contradiction::remove_row_from_incidence(
                    &mut state.by_column,
                    row.get(),
                    &old_terms,
                );
                working::retire_indicators_for_row_in(&mut state.indicators, row.get());
                state.cliques.mark_row(row.get());
                return true;
            }
            false
        }
        record::Record::SideDropped { row, side } => {
            let Some(listed) = state.rows.get(row.slot()) else {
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
            let Some(span) = working_row::Span::over(listed.terms(), &state.boxes, &state.opens)
            else {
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
            if let Some(listed_mut) = state.rows.get_mut(row.slot()) {
                match side {
                    domain::Side::Lower => listed_mut.set_sides(None, Some(hi)),
                    domain::Side::Upper => listed_mut.set_sides(Some(lo), None),
                }
                working::sync_indicators_for_row_in(&mut state.indicators, &state.rows, row.get());
                state.cliques.mark_row(row.get());
                return true;
            }
            false
        }
        record::Record::CliqueSideDropped { row, side } => {
            let Some(listed) = state.rows.get(row.slot()) else {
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
            let terms = listed.terms();
            let col_view = working_row::ColumnView::new(&state.boxes, &state.opens, &state.kinds);
            let Some(table) = state.cliques.get_or_update(&state.rows, col_view) else {
                return false;
            };
            let rows_ref = &state.rows;
            let allow = |_: usize, w: u32| {
                w != row.get()
                    && usize::try_from(w)
                        .ok()
                        .and_then(|idx| rows_ref.get(idx))
                        .is_some_and(|r| r.liveness() == working_row::Liveness::Live)
            };
            let (least, most, _, _) = bounds::row_clique_bounds_filtered(
                table,
                terms,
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
            if let Some(listed_mut) = state.rows.get_mut(row.slot()) {
                match side {
                    domain::Side::Lower => listed_mut.set_sides(None, Some(hi)),
                    domain::Side::Upper => listed_mut.set_sides(Some(lo), None),
                }
                working::sync_indicators_for_row_in(&mut state.indicators, &state.rows, row.get());
                state.cliques.mark_row(row.get());
                return true;
            }
            false
        }
        record::Record::RowScaled { row, .. } => {
            let Some(listed) = state.rows.get(row.slot()) else {
                return false;
            };
            let col_view = working_row::ColumnView::new(&state.boxes, &state.opens, &state.kinds);
            if let strengthen::ScaleResult::Scaled {
                terms,
                lower,
                upper,
            } = strengthen::RowMath::scale_row(
                listed.terms(),
                listed.lower(),
                listed.upper(),
                col_view,
            ) {
                let old_terms = listed.terms().to_vec();
                contradiction::rewrite_row_incidence(
                    &mut state.by_column,
                    row.get(),
                    &old_terms,
                    &terms,
                );
                if let Some(r_mut) = state.rows.get_mut(row.slot()) {
                    r_mut.rewrite_sides(terms, lower, upper);
                    working::sync_indicators_for_row_in(
                        &mut state.indicators,
                        &state.rows,
                        row.get(),
                    );
                    state.cliques.mark_row(row.get());
                    return true;
                }
            }
            false
        }
        record::Record::CoefficientTightened { row, column, delta } => {
            let Some(listed) = state.rows.get(row.slot()) else {
                return false;
            };
            let col_view = working_row::ColumnView::new(&state.boxes, &state.opens, &state.kinds);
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
            if let Some(r_mut) = state.rows.get_mut(row.slot()) {
                r_mut.set_coeff_at(step.pos, step.coeff);
                r_mut.set_sides(step.lower, step.upper);
                contradiction::update_row_coeff_in_incidence(
                    &mut state.by_column,
                    row.get(),
                    column.get(),
                    step.coeff,
                );
                working::sync_indicators_for_row_in(&mut state.indicators, &state.rows, row.get());
                state.cliques.mark_row(row.get());
                return true;
            }
            false
        }
        record::Record::CliqueCoefficientTightened {
            row, column, delta, ..
        } => {
            let Some(listed) = state.rows.get(row.slot()) else {
                return false;
            };
            let terms = listed.terms().to_vec();
            let row_lower = listed.lower();
            let row_upper = listed.upper();
            let col_view = working_row::ColumnView::new(&state.boxes, &state.opens, &state.kinds);
            let Some(table) = state.cliques.get_or_update(&state.rows, col_view) else {
                return false;
            };
            let Some(slack_val) = strengthen::RowMath::unit_span_slack_value(
                &terms,
                row_lower,
                row_upper,
                col_view,
                column.get(),
            ) else {
                return false;
            };
            let allow = |_: usize, w: u32| w != row.get();
            let (c_lo, c_hi, _, _) = bounds::row_clique_bounds_filtered(
                table,
                &terms,
                col_view,
                bounds::EvalColumnMode::Pinned {
                    column: column.get(),
                    value: slack_val,
                },
                &allow,
            );
            let m_slack = match (row_lower, row_upper) {
                (None, Some(_)) => c_hi,
                (Some(_), None) => c_lo,
                _ => None,
            };
            let Some(m_s) = m_slack else {
                return false;
            };
            let Some(step) = strengthen::RowMath::apply_coefficient_tighten_with_bound(
                &terms,
                row_lower,
                row_upper,
                col_view,
                column.get(),
                delta,
                m_s,
            ) else {
                return false;
            };
            if let Some(r_mut) = state.rows.get_mut(row.slot()) {
                r_mut.set_coeff_at(step.pos, step.coeff);
                r_mut.set_sides(step.lower, step.upper);
                contradiction::update_row_coeff_in_incidence(
                    &mut state.by_column,
                    row.get(),
                    column.get(),
                    step.coeff,
                );
                working::sync_indicators_for_row_in(&mut state.indicators, &state.rows, row.get());
                state.cliques.mark_row(row.get());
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
            let Some(listed) = state.rows.get(row.slot()) else {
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
            if !strengthen::RowMath::is_unit_span_integer(
                column.slot(),
                &state.boxes,
                &state.opens,
                &state.kinds,
            ) || !strengthen::RowMath::is_unit_span_integer(
                probe.slot(),
                &state.boxes,
                &state.opens,
                &state.kinds,
            ) {
                return false;
            }
            let Some(&probe_bounds) = state.boxes.get(probe.slot()) else {
                return false;
            };
            let mut work_clock =
                clock::WorkClock::new(clock::WorkerId::new(0), clock::FamilyWeights::uniform());
            let mut dummy_sched = scheduler::PresolveScheduler::new(&mut work_clock, None);
            let engine = working_probe::ProbeEngine::new(
                &state.rows,
                &state.by_column,
                &state.boxes,
                &state.opens,
                &state.kinds,
            );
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
            let col_view = working_row::ColumnView::new(&state.boxes, &state.opens, &state.kinds);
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
            if let Some(r_mut) = state.rows.get_mut(row.slot()) {
                r_mut.set_coeff_at(step.pos, step.coeff);
                r_mut.set_sides(step.lower, step.upper);
                contradiction::update_row_coeff_in_incidence(
                    &mut state.by_column,
                    row.get(),
                    column.get(),
                    step.coeff,
                );
                working::sync_indicators_for_row_in(&mut state.indicators, &state.rows, row.get());
                state.cliques.mark_row(row.get());
                return true;
            }
            false
        }
        record::Record::RowMerged { row, into } => {
            let (Some(r_drop), Some(r_keep)) =
                (state.rows.get(row.slot()), state.rows.get(into.slot()))
            else {
                return false;
            };
            let first = (r_keep.terms(), r_keep.lower(), r_keep.upper());
            let second = (r_drop.terms(), r_drop.lower(), r_drop.upper());
            match canonical::Canonical::merge_rows(
                first,
                second,
                &state.boxes,
                &state.opens,
                &state.kinds,
            ) {
                canonical::MergeResult::Merged {
                    terms,
                    lower,
                    upper,
                } => {
                    let old_keep_terms = r_keep.terms().to_vec();
                    let old_drop_terms = r_drop.terms().to_vec();
                    contradiction::rewrite_row_incidence(
                        &mut state.by_column,
                        into.get(),
                        &old_keep_terms,
                        &terms,
                    );
                    contradiction::remove_row_from_incidence(
                        &mut state.by_column,
                        row.get(),
                        &old_drop_terms,
                    );
                    if let Some(keep_mut) = state.rows.get_mut(into.slot()) {
                        keep_mut.rewrite_sides(terms, lower, upper);
                    }
                    if let Some(drop_mut) = state.rows.get_mut(row.slot()) {
                        drop_mut.remove();
                    }
                    working::sync_indicators_for_row_in(
                        &mut state.indicators,
                        &state.rows,
                        into.get(),
                    );
                    working::retire_indicators_for_row_in(&mut state.indicators, row.get());
                    state.cliques.mark_row(into.get());
                    state.cliques.mark_row(row.get());
                    true
                }
                canonical::MergeResult::Infeasible | canonical::MergeResult::Invalid => false,
            }
        }
        record::Record::ComplementaryTightened {
            column,
            side,
            value,
            binary,
            first,
            second,
        } => {
            let col_view = working_row::ColumnView::new(&state.boxes, &state.opens, &state.kinds);
            if !pass_indicator::verify_complementary_tightened(
                &state.rows,
                pass_indicator::ComplementarySpec {
                    first,
                    second,
                    binary,
                    partner: column,
                },
                side,
                value,
                col_view,
            ) {
                return false;
            }
            if contradiction::apply_box_update(
                &mut state.boxes,
                &mut state.opens,
                column.slot(),
                side,
                value,
            ) {
                state.cliques.mark_column(column.slot(), &state.by_column);
                true
            } else {
                false
            }
        }
        record::Record::ComplementaryBranchEliminated {
            binary,
            surviving,
            partner,
            first,
            second,
        } => {
            let col_view = working_row::ColumnView::new(&state.boxes, &state.opens, &state.kinds);
            if !pass_indicator::verify_complementary_branch_eliminated(
                &state.rows,
                pass_indicator::ComplementarySpec {
                    first,
                    second,
                    binary,
                    partner,
                },
                surviving,
                col_view,
            ) {
                return false;
            }
            let side = match surviving {
                0 => domain::Side::Upper,
                1 => domain::Side::Lower,
                _ => return false,
            };
            if contradiction::apply_box_update(
                &mut state.boxes,
                &mut state.opens,
                binary.slot(),
                side,
                surviving,
            ) {
                state.cliques.mark_column(binary.slot(), &state.by_column);
                true
            } else {
                false
            }
        }
        record::Record::Fixed {
            column,
            value,
            fixing: record::Fixing::Probed,
        } => replay_fixed_probed(state, column, value),
        record::Record::ProbedSubstituted {
            column,
            target,
            relation,
        } => replay_probed_substituted(state, column, target, relation),
        other @ (record::Record::Substituted { column, row }
        | record::Record::ScaledSubstituted { column, row, .. }
        | record::Record::SlackFolded { column, row, .. }
        | record::Record::BoundSubstituted { column, row }) => {
            if !substitutions::step(state, other) {
                return false;
            }
            working::retire_indicators_for_column_in(&mut state.indicators, column.get());
            if state
                .rows
                .get(row.slot())
                .is_some_and(|r| r.liveness() == working_row::Liveness::Live)
            {
                working::sync_indicators_for_row_in(&mut state.indicators, &state.rows, row.get());
            } else {
                working::retire_indicators_for_row_in(&mut state.indicators, row.get());
            }
            true
        }
        other @ (record::Record::ImpliedInteger { .. } | record::Record::Fixed { .. }) => {
            substitutions::step(state, other)
        }
        record::Record::Merged { .. } | record::Record::Joined { .. } => true,
    }
}

fn replay_fixed_probed(
    state: &mut contradiction::ReplayState,
    column: column::Id,
    value: i64,
) -> bool {
    let rec = record::Record::Fixed {
        column,
        value,
        fixing: record::Fixing::Probed,
    };
    if substitutions::step(state, rec) {
        return true;
    }
    if !domain::Bounds::admits(i128::from(value)) {
        return false;
    }
    let (Some(&b), Some(&o)) = (
        state.boxes.get(column.slot()),
        state.opens.get(column.slot()),
    ) else {
        return false;
    };
    let in_bounds =
        (o.is_lower_open() || value >= b.lower()) && (o.is_upper_open() || value <= b.upper());
    if !in_bounds {
        return false;
    }
    let ok = pass_probe::replay_verify_probed_fix(
        pass_probe::ReplayView {
            rows: &state.rows,
            by_column: &state.by_column,
            boxes: &state.boxes,
            opens: &state.opens,
            kinds: &state.kinds,
            indicators: &state.indicators,
        },
        &mut state.cliques,
        (column, value),
    );
    if !ok {
        return false;
    }
    let Ok(fixed) = domain::Bounds::fixed(value) else {
        return false;
    };
    if let Some(slot) = state.boxes.get_mut(column.slot()) {
        *slot = fixed;
    }
    if let Some(slot) = state.opens.get_mut(column.slot()) {
        *slot = working_row::Open::new(
            working_row::SideFreedom::Bounded,
            working_row::SideFreedom::Bounded,
        );
    }
    state.cliques.mark_column(column.slot(), &state.by_column);
    true
}

fn replay_probed_substituted(
    state: &mut contradiction::ReplayState,
    column: column::Id,
    target: column::Id,
    relation: record::Relation,
) -> bool {
    let rec = record::Record::ProbedSubstituted {
        column,
        target,
        relation,
    };
    let pre_rows: Vec<u32> = state
        .by_column
        .get(column.slot())
        .map(|inc| {
            inc.iter()
                .filter_map(|&(r_slot, c)| (c != 0).then_some(r_slot))
                .collect()
        })
        .unwrap_or_default();
    if substitutions::step(state, rec) {
        working::retire_indicators_for_column_in(&mut state.indicators, column.get());
        for r_slot in pre_rows {
            if let Ok(r_idx) = usize::try_from(r_slot) {
                if state
                    .rows
                    .get(r_idx)
                    .is_some_and(|r| r.liveness() == working_row::Liveness::Live)
                {
                    working::sync_indicators_for_row_in(&mut state.indicators, &state.rows, r_slot);
                } else {
                    working::retire_indicators_for_row_in(&mut state.indicators, r_slot);
                }
            }
        }
        return true;
    }
    if !pass_probe::replay_verify_probed_substituted(
        pass_probe::ReplayView {
            rows: &state.rows,
            by_column: &state.by_column,
            boxes: &state.boxes,
            opens: &state.opens,
            kinds: &state.kinds,
            indicators: &state.indicators,
        },
        &mut state.cliques,
        (column, target, relation),
    ) {
        return false;
    }
    let (Some(&cb), Some(&rb)) = (
        state.boxes.get(column.slot()),
        state.boxes.get(target.slot()),
    ) else {
        return false;
    };
    let (rhs, coeff) = match relation {
        record::Relation::Direct => {
            let Some(r) = i128::from(cb.lower()).checked_sub(i128::from(rb.lower())) else {
                return false;
            };
            (r, 1_i64)
        }
        record::Relation::Complemented => {
            let Some(r) = i128::from(cb.lower()).checked_add(i128::from(rb.upper())) else {
                return false;
            };
            (r, -1_i64)
        }
    };
    let formula = substitute::Formula {
        column: column.get(),
        denom: 1,
        rhs,
        terms: vec![(target.get(), coeff)],
    };
    let mut seen_rows: Vec<usize> = state
        .by_column
        .get(column.slot())
        .map(|inc| {
            inc.iter()
                .filter_map(|&(r_slot, c)| (c != 0).then(|| usize::try_from(r_slot).ok()).flatten())
                .collect()
        })
        .unwrap_or_default();
    seen_rows.sort_unstable();
    seen_rows.dedup();
    let mut row_updates = Vec::new();
    for r_idx in seen_rows {
        let Some(r) = state.rows.get(r_idx) else {
            continue;
        };
        if r.liveness() != working_row::Liveness::Live {
            continue;
        }
        if r.guard() == working_row::Guard::Protected {
            return false;
        }
        let Some(rw) = substitute::SubMath::substitute_into_row(
            r.terms(),
            r.lower(),
            r.upper(),
            &state.boxes,
            &state.opens,
            &formula,
            substitute::Limits::Enforced,
        ) else {
            return false;
        };
        row_updates.push((r_idx, rw));
    }
    state.cliques.mark_column(column.slot(), &state.by_column);
    working::retire_indicators_for_column_in(&mut state.indicators, column.get());
    for (r_idx, rw) in row_updates {
        let Ok(r_slot) = u32::try_from(r_idx) else {
            return false;
        };
        if let Some(r_mut) = state.rows.get_mut(r_idx) {
            let old_terms = r_mut.terms().to_vec();
            contradiction::rewrite_row_incidence(
                &mut state.by_column,
                r_slot,
                &old_terms,
                &rw.terms,
            );
            r_mut.rewrite_sides(rw.terms, rw.lower, rw.upper);
            working::sync_indicators_for_row_in(&mut state.indicators, &state.rows, r_slot);
        }
    }
    true
}
