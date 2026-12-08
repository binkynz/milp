//! Replay verification of terminal presolve contradictions and shared working-state helpers.

use milp_core::model::column;
use milp_core::{clock, domain};

use crate::clique::{self, bounds};
use crate::replay::probe;
use crate::working::{canonical, probe as working_probe, row as working_row, strengthen};
use crate::{implied, outcome, scheduler};

pub(super) const REPLAY_CLIQUE_CAP: usize = 32_768;

pub(super) fn verify_contradiction(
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
                let mut work_clock =
                    clock::WorkClock::new(clock::WorkerId::new(0), clock::FamilyWeights::uniform());
                let mut dummy_sched = scheduler::PresolveScheduler::new(&mut work_clock, None);
                let engine = working_probe::ProbeEngine::new(rows, by_column, boxes, opens, kinds);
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
            verify_contradiction(
                rows,
                by_column,
                boxes,
                opens,
                kinds,
                &outcome::Contradiction::CliqueRow {
                    row: *row,
                    witness: *witness,
                },
            ) || verify_contradiction(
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

pub(super) fn verify_dual_fix(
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
                locks.add_term(
                    coeff,
                    working_row::SideBound::from_present(listed.lower().is_some()),
                    working_row::SideBound::from_present(listed.upper().is_some()),
                );
            }
        }
    }
    (!open.is_lower_open() && value == bounds.lower() && locks.down() == 0)
        || (!open.is_upper_open() && value == bounds.upper() && locks.up() == 0)
}

pub(super) fn apply_box_update(
    boxes: &mut [domain::Bounds],
    opens: &mut [working_row::Open],
    slot: usize,
    side: domain::Side,
    value: i64,
) -> bool {
    let (Some(&cur), Some(&open)) = (boxes.get(slot), opens.get(slot)) else {
        return false;
    };
    let (mut lo, mut hi, lo_open, hi_open) = match side {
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
    if hi_open && lo > hi {
        hi = domain::Bounds::LIMIT;
    }
    if lo_open && lo > hi {
        lo = -domain::Bounds::LIMIT;
    }
    let Ok(next) = domain::Bounds::new(lo, hi) else {
        return false;
    };
    if let Some(b) = boxes.get_mut(slot) {
        *b = next;
    }
    if let Some(o) = opens.get_mut(slot) {
        *o = working_row::Open::new(
            working_row::SideFreedom::from_open(lo_open),
            working_row::SideFreedom::from_open(hi_open),
        );
    }

    true
}

pub(super) fn build_incidence(rows: &[working_row::Row], num_cols: usize) -> Vec<Vec<(u32, i64)>> {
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
