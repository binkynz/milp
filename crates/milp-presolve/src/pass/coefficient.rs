use std::sync::atomic::AtomicBool;

use milp_core::model::{column, row};

use crate::outcome;
use crate::record;
use crate::scheduler;
use crate::working;
use crate::working::{row as working_row, strengthen};

/// Tightens binary/unit-span coefficients in strictly one-sided constraints using exact row spans.
pub(crate) struct Coefficient;

impl Coefficient {
    pub(crate) fn run(
        working: &mut working::Working,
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
            let row_id = row::Id::new(row_slot);
            loop {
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
                let (cur_lo, cur_hi) = (listed.lower(), listed.upper());
                if !matches!((cur_lo, cur_hi), (None, Some(_)) | (Some(_), None)) {
                    break;
                }
                let terms = listed.terms().to_vec();
                working.charge(u64::try_from(terms.len()).unwrap_or(u64::MAX));
                let Some(span) =
                    working_row::Span::over(&terms, &working.columns.boxes, &working.columns.opens)
                else {
                    break;
                };
                let mut tightened = false;
                for &(col_slot, a) in &terms {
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
                    let delta = match (cur_lo, cur_hi) {
                        (None, Some(u)) if span.open().1 == 0 => {
                            strengthen::RowMath::max_delta_at_most(span.most(), u, a)
                        }
                        (Some(l), None) if span.open().0 == 0 => {
                            strengthen::RowMath::max_delta_at_least(span.least(), l, a)
                        }
                        _ => None,
                    };
                    let Some(delta_val) = delta else {
                        continue;
                    };
                    let Some(step) = strengthen::RowMath::apply_coefficient_tighten(
                        &terms,
                        cur_lo,
                        cur_hi,
                        working.column_view(),
                        col_slot,
                        delta_val,
                    ) else {
                        continue;
                    };
                    if let Some(row_mut) = working.matrix.rows.get_mut(row_idx) {
                        row_mut.set_coeff_at(step.pos, step.coeff);
                        row_mut.set_sides(step.lower, step.upper);
                    }
                    if let Some(inc) = working.matrix.by_column.get_mut(col_idx)
                        && let Ok(pos) = inc.binary_search_by_key(&row_slot, |&(r, _)| r)
                        && let Some(entry) = inc.get_mut(pos)
                    {
                        entry.1 = step.coeff;
                    }
                    working
                        .journal
                        .records
                        .push(record::Record::CoefficientTightened {
                            row: row_id,
                            column: column::Id::new(col_slot),
                            delta: delta_val,
                        });
                    working.journal.dirty_rows.insert(row_slot);
                    scheduler.record_yield(scheduler::ReductionYield::Bound, 1);
                    tightened = true;
                    break;
                }
                if !tightened {
                    break;
                }
            }
        }

        Ok(true)
    }
}
