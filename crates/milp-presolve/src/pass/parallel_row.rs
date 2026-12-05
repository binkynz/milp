use std::collections::BTreeMap;
use std::sync::atomic::AtomicBool;

use milp_core::model::row;

use crate::outcome;
use crate::record;
use crate::scheduler;
use crate::working;
use crate::working::{canonical, row as working_row};

/// Detects and merges rows whose normalized unfixed supports match up to positive/negative scaling.
pub(crate) struct ParallelRow;

impl ParallelRow {
    pub(crate) fn run(
        working: &mut working::Working,
        scheduler: &mut scheduler::PresolveScheduler<'_>,
        cancel: Option<&AtomicBool>,
    ) -> Result<bool, outcome::Contradiction> {
        let mut buckets: BTreeMap<u64, Vec<u32>> = BTreeMap::new();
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
            if listed.liveness() != working_row::Liveness::Live {
                continue;
            }
            let Some(norm) = canonical::Canonical::normalize(
                listed.terms(),
                listed.lower(),
                listed.upper(),
                &working.columns.boxes,
                &working.columns.opens,
                &working.columns.kinds,
            ) else {
                continue;
            };
            working.charge(listed.entries());
            let hash = canonical::Canonical::hash_key(&norm.key);
            buckets.entry(hash).or_default().push(row_slot);
        }

        for (_, group) in buckets {
            if group.len() < 2 {
                continue;
            }
            let mut survivors: Vec<u32> = Vec::new();
            for row_slot in group {
                if scheduler::PresolveScheduler::flag_cancelled(cancel)
                    || !scheduler.record_work(1).is_running()
                {
                    return Ok(false);
                }
                let Ok(r_idx) = usize::try_from(row_slot) else {
                    continue;
                };
                let mut merged_into_existing = false;
                for &surv_slot in &survivors {
                    let Ok(s_idx) = usize::try_from(surv_slot) else {
                        continue;
                    };
                    let (Some(surv_row), Some(cur_row)) = (
                        working.matrix.rows.get(s_idx),
                        working.matrix.rows.get(r_idx),
                    ) else {
                        continue;
                    };
                    if surv_row.liveness() != working_row::Liveness::Live
                        || cur_row.liveness() != working_row::Liveness::Live
                    {
                        continue;
                    }
                    if surv_row.guard() == working_row::Guard::Protected
                        && cur_row.guard() == working_row::Guard::Protected
                    {
                        continue;
                    }
                    let first = (surv_row.terms(), surv_row.lower(), surv_row.upper());
                    let second = (cur_row.terms(), cur_row.lower(), cur_row.upper());
                    match canonical::Canonical::merge_rows(
                        first,
                        second,
                        &working.columns.boxes,
                        &working.columns.opens,
                        &working.columns.kinds,
                    ) {
                        canonical::MergeResult::Infeasible => {
                            let c = outcome::Contradiction::ParallelRows {
                                first: row::Id::new(surv_slot),
                                second: row::Id::new(row_slot),
                            };
                            working.record_contradiction(c);
                            return Err(c);
                        }
                        canonical::MergeResult::Invalid => {}
                        canonical::MergeResult::Merged {
                            terms,
                            lower,
                            upper,
                        } => {
                            let (keep_slot, drop_slot) =
                                if cur_row.guard() == working_row::Guard::Protected {
                                    (row_slot, surv_slot)
                                } else {
                                    (surv_slot, row_slot)
                                };
                            let keep_id = row::Id::new(keep_slot);
                            let drop_id = row::Id::new(drop_slot);
                            if drop_slot == row_slot {
                                working.rewrite_row(keep_id, terms, lower, upper);
                                if working.remove_row(
                                    drop_id,
                                    record::Record::RowMerged {
                                        row: drop_id,
                                        into: keep_id,
                                    },
                                ) {
                                    scheduler.record_yield(scheduler::ReductionYield::RowElim, 1);
                                }
                                merged_into_existing = true;
                                break;
                            }
                        }
                    }
                }
                if !merged_into_existing {
                    survivors.push(row_slot);
                }
            }
        }

        Ok(true)
    }
}
