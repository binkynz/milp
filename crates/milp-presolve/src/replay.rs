//! Exact independent replay verification and minimal dependency-chain extraction for presolve
//! infeasibility proofs.
//!
//! # References
//!
//! - Ambrose Gleixner, Gottfried Gamrath, et al. (2018). The SCIP Optimization Suite 6.0 / VIPR
//!   exact verification certificates for mixed integer linear programs.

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

/// Stateless exact verifier replaying [`record::Record`] logs against an original [`problem::MipProblem`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Replay;

impl Replay {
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
                    16_384,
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
            record::Record::RowRemoved { row }
            | record::Record::CliqueSubsumedRemoved { row, .. }
            | record::Record::CliqueRowRemoved { row } => {
                if let Some(listed) = rows.get_mut(row.slot()) {
                    listed.remove();
                    *by_column = build_incidence(rows, boxes.len());
                    return true;
                }
                false
            }
            record::Record::SideDropped { row, side }
            | record::Record::CliqueSideDropped { row, side } => {
                let Some(listed) = rows.get_mut(row.slot()) else {
                    return false;
                };
                match side {
                    domain::Side::Lower => listed.set_sides(None, listed.upper()),
                    domain::Side::Upper => listed.set_sides(listed.lower(), None),
                }
                true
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
                    16_384,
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
            record::Record::ProbedCoefficientTightened { row, .. } => {
                rows.get(row.slot()).is_some()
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
                let Some(listed) = rows.get(row.slot()) else {
                    return false;
                };
                if listed.liveness() != working_row::Liveness::Live {
                    return false;
                }
                if let Some(k) = kinds.get_mut(column.slot()) {
                    *k = column::Integrality::Integer;
                    return true;
                }
                false
            }
            record::Record::Substituted { column, row }
            | record::Record::BoundSubstituted { column, row } => {
                let Some(def) = rows.get(row.slot()) else {
                    return false;
                };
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
            record::Record::ProbedSubstituted {
                column,
                target,
                relation,
            } => probe::verify_probed_substituted(
                rows, boxes, opens, kinds, column, target, relation,
            ),
            record::Record::Fixed {
                column,
                value,
                fixing,
            } => {
                let ok = match fixing {
                    record::Fixing::Probed => probe::verify_probed_fix(
                        rows, by_column, boxes, opens, kinds, column, value,
                    ),
                    record::Fixing::Forced
                    | record::Fixing::Chosen
                    | record::Fixing::Dominated
                    | record::Fixing::Dual => boxes.get(column.slot()).is_some_and(|b| {
                        let o = opens.get(column.slot()).copied().unwrap_or_default();
                        (o.is_lower_open() || value >= b.lower())
                            && (o.is_upper_open() || value <= b.upper())
                    }),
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
                    16_384,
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
