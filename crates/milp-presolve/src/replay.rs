//! Exact independent replay verification and minimal dependency-chain extraction for presolve
//! infeasibility proofs.
//!
//! # References
//!
//! - K. K. H. Cheung, A. Gleixner, D. E. Steffy (2017). Verifying integer programming results. In
//!   IPCO 2017, Lecture Notes in Computer Science 10328, Springer, pp. 148-160.

pub(crate) mod chain;
pub(crate) mod probe;

use milp_core::model::{column, problem, row};
use milp_core::{clock, domain};

use crate::clique;
use crate::clique::bounds;
use crate::implied;
use crate::outcome;
use crate::record;
use crate::scheduler;
use crate::working::{
    canonical, probe as working_probe, row as working_row, strengthen, substitute,
};

const REPLAY_CLIQUE_CAP: usize = 32_768;

/// Stateless exact verifier replaying [`record::Record`] logs against an original [`problem::MipProblem`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Replay;

impl Replay {
    /// Creates a [`Replay`] verifier.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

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
        let mut by_column = build_incidence(&rows, boxes.len());

        for &rec in records {
            if !Self::step(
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

        Self::verify_contradiction(&rows, &by_column, &boxes, &opens, &kinds, contradiction)
    }

    /// Extracts a pruned dependency subsequence of `records` ending in `contradiction`.
    #[must_use]
    pub fn chain(
        problem: &problem::MipProblem,
        records: &[record::Record],
        contradiction: &outcome::Contradiction,
    ) -> Vec<record::Record> {
        chain::Chain::extract(problem, records, contradiction)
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
                apply_box_update(boxes, opens, column.slot(), side, value)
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
                    REPLAY_CLIQUE_CAP,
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
                ok && apply_box_update(boxes, opens, column.slot(), side, value)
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
                    *by_column = build_incidence(rows, boxes.len());
                    return true;
                }
                false
            }
            record::Record::CliqueSubsumedRemoved { row, by } => {
                if row == by {
                    return false;
                }
                let (Some(target), Some(witness)) = (rows.get(row.slot()), rows.get(by.slot()))
                else {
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
                    aside: false,
                };
                let w_slice = clique::RowSlice {
                    id: by,
                    terms: witness.terms(),
                    lower: witness.lower(),
                    upper: witness.upper(),
                    aside: witness.guard() == working_row::Guard::Protected,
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
                    *by_column = build_incidence(rows, boxes.len());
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
                    REPLAY_CLIQUE_CAP,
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
                    *by_column = build_incidence(rows, boxes.len());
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
                    REPLAY_CLIQUE_CAP,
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
                    *by_column = build_incidence(rows, boxes.len());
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
                    *by_column = build_incidence(rows, boxes.len());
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
                    REPLAY_CLIQUE_CAP,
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
                    *by_column = build_incidence(rows, boxes.len());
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
                    *by_column = build_incidence(rows, boxes.len());
                    return true;
                }
                false
            }
            record::Record::RowMerged { row, into } => {
                let (Some(r_drop), Some(r_keep)) = (rows.get(row.slot()), rows.get(into.slot()))
                else {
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
                        *by_column = build_incidence(rows, boxes.len());
                        true
                    }
                    canonical::MergeResult::Infeasible | canonical::MergeResult::Invalid => false,
                }
            }
            record::Record::ImpliedInteger { column, row } => {
                if kinds.get(column.slot()) != Some(&column::Integrality::Continuous) {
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
                let (Some(lo), Some(hi)) = (listed.lower(), listed.upper()) else {
                    return false;
                };
                if lo != hi {
                    return false;
                }
                let mut candidate: Option<i64> = None;
                for &(col_slot, a) in listed.terms() {
                    if a == 0 {
                        continue;
                    }
                    let Ok(ci) = usize::try_from(col_slot) else {
                        return false;
                    };
                    let (Some(&b), Some(&o), Some(&k)) =
                        (boxes.get(ci), opens.get(ci), kinds.get(ci))
                    else {
                        return false;
                    };
                    if o.both_bounded() && b.is_fixed() {
                        continue;
                    }
                    if k == column::Integrality::Continuous {
                        if col_slot != column.get() || candidate.is_some() {
                            return false;
                        }
                        candidate = Some(a);
                    }
                }
                let Some(a_cont) = candidate else {
                    return false;
                };
                let a_abs = i128::from(a_cont).abs();
                let exact_div = a_abs > 0
                    && lo % a_abs == 0
                    && listed.terms().iter().all(|&(col_slot, a)| {
                        if col_slot == column.get() || a == 0 {
                            return true;
                        }
                        let Ok(ci) = usize::try_from(col_slot) else {
                            return false;
                        };
                        let fixed_int = boxes
                            .get(ci)
                            .zip(opens.get(ci))
                            .is_some_and(|(b, o)| o.both_bounded() && b.is_fixed());
                        if fixed_int {
                            i128::from(a).saturating_mul(i128::from(
                                boxes.get(ci).copied().map_or(0, domain::Bounds::lower),
                            )) % a_abs
                                == 0
                        } else {
                            i128::from(a) % a_abs == 0
                        }
                    });
                if !exact_div {
                    return false;
                }
                if let Some(k) = kinds.get_mut(column.slot()) {
                    *k = column::Integrality::Integer;
                    return true;
                }
                false
            }
            record::Record::Substituted { column, row } => {
                let Some(def) = rows.get(row.slot()) else {
                    return false;
                };
                if def.liveness() != working_row::Liveness::Live
                    || def.guard() != working_row::Guard::Open
                {
                    return false;
                }
                let Some(formula) = substitute::SubMath::extract_equality_formula(
                    def.terms(),
                    def.lower(),
                    def.upper(),
                    column.get(),
                    kinds,
                    substitute::Limits::Enforced,
                ) else {
                    return false;
                };
                for r in rows.iter_mut() {
                    if r.liveness() != working_row::Liveness::Live {
                        continue;
                    }
                    if let Some(rw) = substitute::SubMath::substitute_into_row(
                        r.terms(),
                        r.lower(),
                        r.upper(),
                        boxes,
                        opens,
                        &formula,
                        substitute::Limits::Enforced,
                    ) {
                        r.rewrite_sides(rw.terms, rw.lower, rw.upper);
                    }
                }
                if let Some(def_mut) = rows.get_mut(row.slot()) {
                    def_mut.remove();
                }
                *by_column = build_incidence(rows, boxes.len());
                true
            }
            record::Record::BoundSubstituted { column, row } => {
                let Some(def) = rows.get(row.slot()) else {
                    return false;
                };
                if def.liveness() != working_row::Liveness::Live
                    || def.guard() != working_row::Guard::Open
                {
                    return false;
                }
                for (r_idx, other) in rows.iter().enumerate() {
                    if r_idx == row.slot() || other.liveness() != working_row::Liveness::Live {
                        continue;
                    }
                    if other
                        .terms()
                        .iter()
                        .any(|&(c, a)| c == column.get() && a != 0)
                    {
                        return false;
                    }
                }
                let (Some(&bounds), Some(&open)) =
                    (boxes.get(column.slot()), opens.get(column.slot()))
                else {
                    return false;
                };
                let (Some(lo), Some(hi)) = (def.lower(), def.upper()) else {
                    return false;
                };
                if lo != hi {
                    return false;
                }
                let Some(a_k) = def
                    .terms()
                    .iter()
                    .find(|&&(slot, _)| slot == column.get())
                    .map(|&(_, a)| i128::from(a))
                else {
                    return false;
                };
                if a_k == 0 {
                    return false;
                }
                let Some(_) = substitute::SubMath::extract_equality_formula(
                    def.terms(),
                    Some(lo),
                    Some(hi),
                    column.get(),
                    kinds,
                    substitute::Limits::Enforced,
                ) else {
                    return false;
                };
                let lo_term = (!open.is_lower_open())
                    .then(|| a_k.checked_mul(i128::from(bounds.lower())))
                    .flatten();
                let hi_term = (!open.is_upper_open())
                    .then(|| a_k.checked_mul(i128::from(bounds.upper())))
                    .flatten();
                let (new_lo, new_hi) = if a_k > 0 {
                    (
                        hi_term.and_then(|t| lo.checked_sub(t)),
                        lo_term.and_then(|t| lo.checked_sub(t)),
                    )
                } else {
                    (
                        lo_term.and_then(|t| lo.checked_sub(t)),
                        hi_term.and_then(|t| lo.checked_sub(t)),
                    )
                };
                if (!open.is_upper_open() && a_k > 0 && new_lo.is_none())
                    || (!open.is_lower_open() && a_k > 0 && new_hi.is_none())
                    || (!open.is_lower_open() && a_k < 0 && new_lo.is_none())
                    || (!open.is_upper_open() && a_k < 0 && new_hi.is_none())
                {
                    return false;
                }
                if new_lo.is_some_and(|v| !strengthen::side_fits(v))
                    || new_hi.is_some_and(|v| !strengthen::side_fits(v))
                {
                    return false;
                }
                if new_lo.is_none() && new_hi.is_none() {
                    if let Some(def_mut) = rows.get_mut(row.slot()) {
                        def_mut.remove();
                    }
                } else {
                    let remaining: Vec<(u32, i64)> = def
                        .terms()
                        .iter()
                        .copied()
                        .filter(|&(slot, a)| slot != column.get() && a != 0)
                        .collect();
                    if let Some(def_mut) = rows.get_mut(row.slot()) {
                        def_mut.rewrite_sides(remaining, new_lo, new_hi);
                    }
                }
                *by_column = build_incidence(rows, boxes.len());
                true
            }
            record::Record::ProbedSubstituted {
                column,
                target,
                relation,
            } => {
                if !probe::verify_probed_substituted(
                    rows,
                    by_column,
                    working_row::ColumnView::new(boxes, opens, kinds),
                    (column, target, relation),
                ) {
                    return false;
                }
                let (Some(&cb), Some(&rb)) = (boxes.get(column.slot()), boxes.get(target.slot()))
                else {
                    return false;
                };
                let (rhs, coeff) = match relation {
                    record::Relation::Direct => {
                        let Some(r) = i128::from(cb.lower()).checked_sub(i128::from(rb.lower()))
                        else {
                            return false;
                        };
                        (r, 1_i64)
                    }
                    record::Relation::Complemented => {
                        let Some(r) = i128::from(cb.lower()).checked_add(i128::from(rb.upper()))
                        else {
                            return false;
                        };
                        (r, -1_i64)
                    }
                };
                let formula = substitute::Formula {
                    column: column.get(),
                    rhs,
                    terms: vec![(target.get(), coeff)],
                };
                let mut row_updates = Vec::new();
                for (r_idx, r) in rows.iter().enumerate() {
                    if r.liveness() != working_row::Liveness::Live {
                        continue;
                    }
                    if !r.terms().iter().any(|&(c, a)| c == column.get() && a != 0) {
                        continue;
                    }
                    if r.guard() == working_row::Guard::Protected {
                        return false;
                    }
                    let Some(rw) = substitute::SubMath::substitute_into_row(
                        r.terms(),
                        r.lower(),
                        r.upper(),
                        boxes,
                        opens,
                        &formula,
                        substitute::Limits::Enforced,
                    ) else {
                        return false;
                    };
                    row_updates.push((r_idx, rw));
                }
                for (r_idx, rw) in row_updates {
                    if let Some(r_mut) = rows.get_mut(r_idx) {
                        r_mut.rewrite_sides(rw.terms, rw.lower, rw.upper);
                    }
                }
                *by_column = build_incidence(rows, boxes.len());
                true
            }
            record::Record::Fixed {
                column,
                value,
                fixing,
            } => {
                if !domain::Bounds::admits(i128::from(value)) {
                    return false;
                }
                let (Some(&b), Some(&o)) = (boxes.get(column.slot()), opens.get(column.slot()))
                else {
                    return false;
                };
                let in_bounds = (o.is_lower_open() || value >= b.lower())
                    && (o.is_upper_open() || value <= b.upper());
                if !in_bounds {
                    return false;
                }
                let ok = match fixing {
                    record::Fixing::Probed => probe::verify_probed_fix(
                        rows, by_column, boxes, opens, kinds, column, value,
                    ),
                    record::Fixing::Forced => {
                        o.both_bounded() && b.lower() == value && b.upper() == value
                    }
                    record::Fixing::Chosen => by_column.get(column.slot()).is_none_or(|inc| {
                        inc.iter().all(|&(r, a)| {
                            a == 0
                                || usize::try_from(r)
                                    .ok()
                                    .and_then(|ri| rows.get(ri))
                                    .is_none_or(|listed| {
                                        listed.liveness() != working_row::Liveness::Live
                                    })
                        })
                    }),
                    record::Fixing::Dual => verify_dual_fix(rows, by_column, column, value, b, o),
                    record::Fixing::Dominated => false,
                };
                if !ok {
                    return false;
                }
                let Ok(fixed) = domain::Bounds::fixed(value) else {
                    return false;
                };
                if let Some(slot) = boxes.get_mut(column.slot()) {
                    *slot = fixed;
                }
                if let Some(slot) = opens.get_mut(column.slot()) {
                    *slot = working_row::Open::new(false, false);
                }
                true
            }
            record::Record::Merged { .. } | record::Record::Joined { .. } => true,
        }
    }

    fn verify_contradiction(
        rows: &[working_row::Row],
        by_column: &[Vec<(u32, i64)>],
        boxes: &[domain::Bounds],
        opens: &[working_row::Open],
        kinds: &[column::Integrality],
        contradiction: &outcome::Contradiction,
    ) -> bool {
        match contradiction {
            outcome::Contradiction::Row(row_id) => {
                let Some(listed) = rows.get(row_id.slot()) else {
                    return false;
                };
                let Some(span) = working_row::Span::over(listed.terms(), boxes, opens) else {
                    return false;
                };
                let (open_lo, open_hi) = span.open();
                listed
                    .lower()
                    .is_some_and(|l| open_hi == 0 && span.most() < l)
                    || listed
                        .upper()
                        .is_some_and(|u| open_lo == 0 && span.least() > u)
            }
            outcome::Contradiction::CliqueRow { row, witness: _ } => {
                let Some(listed) = rows.get(row.slot()) else {
                    return false;
                };
                let col_view = working_row::ColumnView::new(boxes, opens, kinds);
                let Some(table) = clique::CliqueTable::extract(
                    probe::live_row_slices(rows),
                    col_view,
                    REPLAY_CLIQUE_CAP,
                    None,
                    None,
                ) else {
                    return false;
                };
                let allow = |_: usize, w: u32| w != row.get();
                let (c_lo, c_hi, _, _) = bounds::row_clique_bounds_filtered(
                    &table,
                    listed.terms(),
                    col_view,
                    bounds::EvalColumnMode::All,
                    &allow,
                );
                listed.lower().is_some_and(|l| c_hi.is_some_and(|m| m < l))
                    || listed.upper().is_some_and(|u| c_lo.is_some_and(|m| m > u))
            }
            outcome::Contradiction::Column { column, row } => {
                let Some(listed) = rows.get(row.slot()) else {
                    return false;
                };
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
                let ded =
                    implied::Implied::of(&span, (listed.lower(), listed.upper()), coeff, (b, o), k);
                if ded.into_iter().flatten().any(|(side, val)| match side {
                    domain::Side::Lower => !o.is_upper_open() && val > i128::from(b.upper()),
                    domain::Side::Upper => !o.is_lower_open() && val < i128::from(b.lower()),
                }) {
                    return true;
                }
                if strengthen::RowMath::is_unit_span_integer(column.slot(), boxes, opens, kinds) {
                    let mut work_clock = clock::WorkClock::new(
                        clock::WorkerId::new(0),
                        clock::FamilyWeights::uniform(),
                    );
                    let mut dummy_sched = scheduler::PresolveScheduler::new(&mut work_clock, None);
                    let engine =
                        working_probe::ProbeEngine::new(rows, by_column, boxes, opens, kinds);
                    let o_lo =
                        engine.probe_branch(column.get(), b.lower(), 1_024, &mut dummy_sched, None);
                    let o_hi =
                        engine.probe_branch(column.get(), b.upper(), 1_024, &mut dummy_sched, None);
                    if matches!(
                        (o_lo, o_hi),
                        (
                            working_probe::BranchOutcome::Infeasible { .. },
                            working_probe::BranchOutcome::Infeasible { .. }
                        )
                    ) {
                        return true;
                    }
                }
                false
            }
            outcome::Contradiction::CliqueColumn {
                column,
                row,
                witness,
            } => {
                Self::verify_contradiction(
                    rows,
                    by_column,
                    boxes,
                    opens,
                    kinds,
                    &outcome::Contradiction::CliqueRow {
                        row: *row,
                        witness: *witness,
                    },
                ) || Self::verify_contradiction(
                    rows,
                    by_column,
                    boxes,
                    opens,
                    kinds,
                    &outcome::Contradiction::Column {
                        column: *column,
                        row: *row,
                    },
                )
            }
            outcome::Contradiction::RowDivisor { row, .. } => {
                let Some(listed) = rows.get(row.slot()) else {
                    return false;
                };
                let col_view = working_row::ColumnView::new(boxes, opens, kinds);
                matches!(
                    strengthen::RowMath::scale_row(
                        listed.terms(),
                        listed.lower(),
                        listed.upper(),
                        col_view,
                    ),
                    strengthen::ScaleResult::Infeasible
                )
            }
            outcome::Contradiction::ParallelRows { first, second } => {
                let (Some(r1), Some(r2)) = (rows.get(first.slot()), rows.get(second.slot())) else {
                    return false;
                };
                canonical::Canonical::parallel_conflict(
                    (r1.terms(), r1.lower(), r1.upper()),
                    (r2.terms(), r2.lower(), r2.upper()),
                    boxes,
                    opens,
                    kinds,
                )
            }
        }
    }
}

fn verify_dual_fix(
    rows: &[working_row::Row],
    by_column: &[Vec<(u32, i64)>],
    column: column::Id,
    value: i64,
    bounds: domain::Bounds,
    open: working_row::Open,
) -> bool {
    let mut locks = working_row::Locks::default();
    if let Some(inc) = by_column.get(column.slot()) {
        for &(r_slot, coeff) in inc {
            if let Ok(r_idx) = usize::try_from(r_slot)
                && let Some(listed) = rows.get(r_idx)
                && listed.liveness() == working_row::Liveness::Live
            {
                locks.add_term(coeff, listed.lower().is_some(), listed.upper().is_some());
            }
        }
    }
    (!open.is_lower_open() && value == bounds.lower() && locks.down() == 0)
        || (!open.is_upper_open() && value == bounds.upper() && locks.up() == 0)
}

fn apply_box_update(
    boxes: &mut [domain::Bounds],
    opens: &mut [working_row::Open],
    slot: usize,
    side: domain::Side,
    value: i64,
) -> bool {
    let (Some(&cur), Some(&open)) = (boxes.get(slot), opens.get(slot)) else {
        return false;
    };
    let (lo, hi, lo_open, hi_open) = match side {
        domain::Side::Lower => (
            if open.is_lower_open() {
                value
            } else {
                cur.lower().max(value)
            },
            cur.upper(),
            false,
            open.is_upper_open(),
        ),
        domain::Side::Upper => (
            cur.lower(),
            if open.is_upper_open() {
                value
            } else {
                cur.upper().min(value)
            },
            open.is_lower_open(),
            false,
        ),
    };
    let Ok(next) = domain::Bounds::new(lo, hi) else {
        return false;
    };
    if let Some(b) = boxes.get_mut(slot) {
        *b = next;
    }
    if let Some(o) = opens.get_mut(slot) {
        *o = working_row::Open::new(lo_open, hi_open);
    }

    true
}

fn build_incidence(rows: &[working_row::Row], num_cols: usize) -> Vec<Vec<(u32, i64)>> {
    let mut by_column = vec![Vec::new(); num_cols];
    for (r_idx, listed) in rows.iter().enumerate() {
        if listed.liveness() != working_row::Liveness::Live {
            continue;
        }
        let Ok(r_slot) = u32::try_from(r_idx) else {
            break;
        };
        for &(col_slot, coeff) in listed.terms() {
            if let Ok(c_idx) = usize::try_from(col_slot)
                && let Some(bucket) = by_column.get_mut(c_idx)
            {
                bucket.push((r_slot, coeff));
            }
        }
    }

    by_column
}
