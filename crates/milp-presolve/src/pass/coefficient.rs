//! Binary/unit-span coefficient tightening using exact constraint spans.
//!
//! # References
//!
//! - M. W. P. Savelsbergh (1994). Preprocessing and probing techniques for mixed integer
//!   programming problems. ORSA Journal on Computing 6(4):445-454.
//! - Tobias Achterberg, Robert E. Bixby, Zonghao Gu, Edward Rothberg, Dieter Weninger (2020).
//!   Presolve reductions in mixed integer programming. INFORMS Journal on Computing 32(2):473-506.

use std::sync::atomic::AtomicBool;

use milp_core::model::{column, row};

use crate::outcome;
use crate::record;
use crate::scheduler;
use crate::working;
use crate::working::{row as working_row, strengthen};

/// Tightens binary/unit-span coefficients in strictly one-sided constraints using exact row spans.
pub(crate) fn run(
    working: &mut working::Working,
    max_sweeps: u32,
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
        let row_id = row::Id::new(row_slot);
        for _sweep in 0..max_sweeps.max(1) {
            if scheduler::PresolveScheduler::flag_cancelled(cancel) {
                return Ok(false);
            }
            let Some(listed) = working.matrix.rows.get(row_idx) else {
                break;
            };
            if listed.liveness() != working_row::Liveness::Live
                || listed.guard() != working_row::Guard::Open
            {
                break;
            }
            let (mut cur_lo, mut cur_hi) = (listed.lower(), listed.upper());
            if !matches!((cur_lo, cur_hi), (None, Some(_)) | (Some(_), None)) {
                break;
            }
            terms.clear();
            terms.extend_from_slice(listed.terms());
            working.charge(u64::try_from(terms.len()).unwrap_or(u64::MAX));
            let Some(span) =
                working_row::Span::over(&terms, &working.columns.boxes, &working.columns.opens)
            else {
                break;
            };
            match (cur_lo, cur_hi) {
                (None, Some(_)) if span.open().1 == 0 => {}
                (Some(_), None) if span.open().0 == 0 => {}
                _ => break,
            }
            let Some(fixed_sum) = strengthen::RowMath::fixed_sum(
                &terms,
                &working.columns.boxes,
                &working.columns.opens,
            ) else {
                break;
            };
            let mut cur_most = span.most();
            let mut cur_least = span.least();
            let mut tightened = false;
            for pos in 0..terms.len() {
                let Some(&(col_slot, a)) = terms.get(pos) else {
                    continue;
                };
                if a.unsigned_abs() <= 1 {
                    continue;
                }
                let Ok(col_idx) = usize::try_from(col_slot) else {
                    continue;
                };
                if !strengthen::RowMath::is_unit_span_integer(
                    col_idx,
                    &working.columns.boxes,
                    &working.columns.opens,
                    &working.columns.kinds,
                ) {
                    continue;
                }
                let Some(col_lower) = working.columns.boxes.get(col_idx).map(|b| b.lower()) else {
                    continue;
                };
                let (m_slack, delta) = match (cur_lo, cur_hi) {
                    (None, Some(u)) => {
                        let Some(m) = strengthen::RowMath::global_slack_bound_at_most(cur_most, a)
                        else {
                            continue;
                        };
                        let Some(d) = strengthen::RowMath::max_delta_from_slack_at_most(m, u, a)
                        else {
                            continue;
                        };
                        (m, d)
                    }
                    (Some(l), None) => {
                        let Some(m) =
                            strengthen::RowMath::global_slack_bound_at_least(cur_least, a)
                        else {
                            continue;
                        };
                        let Some(d) = strengthen::RowMath::max_delta_from_slack_at_least(m, l, a)
                        else {
                            continue;
                        };
                        (m, d)
                    }
                    _ => continue,
                };
                let Some(step) = strengthen::RowMath::step_unit_span_tighten(
                    (cur_lo, cur_hi),
                    (cur_most, cur_least),
                    fixed_sum,
                    col_lower,
                    a,
                    delta,
                    m_slack,
                ) else {
                    continue;
                };
                if let Some(term_mut) = terms.get_mut(pos) {
                    term_mut.1 = step.new_a;
                }
                cur_lo = step.next_lower;
                cur_hi = step.next_upper;
                cur_most = step.next_most;
                cur_least = step.next_least;
                if let Some(row_mut) = working.matrix.rows.get_mut(row_idx) {
                    row_mut.set_coeff_at(pos, step.new_a);
                    row_mut.set_sides(cur_lo, cur_hi);
                }
                if let Some(inc) = working.matrix.by_column.get_mut(col_idx)
                    && let Ok(inc_pos) = inc.binary_search_by_key(&row_slot, |&(r, _)| r)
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
                        column: column::Id::new(col_slot),
                        delta,
                    });
                working.journal.dirty.push_row(row_slot);
                scheduler.record_yield(scheduler::ReductionYield::Bound, 1);
                tightened = true;
            }
            if !tightened {
                break;
            }
        }
    }

    Ok(true)
}
