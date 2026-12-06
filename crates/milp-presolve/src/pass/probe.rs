//! Deterministic binary variable probing pass for fixings, implications, and equivalences.

use std::cmp::Reverse;
use std::sync::atomic::AtomicBool;

use milp_core::domain;
use milp_core::model::{column, row};

use crate::clique;
use crate::clique::graph;
use crate::outcome;
use crate::record;
use crate::scheduler;
use crate::working;
use crate::working::{probe as working_probe, rewrite, row as working_row, strengthen};

const MAX_PROBE_COLUMNS: usize = 512;
const PROBE_BRANCH_STEP_CAP: u64 = 512;
const MAX_PROBE_WORK: u64 = 128_000;

/// Outcome of probing a single binary branch value in [`ProbeObservation`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ProbeBranchVerdict {
    Feasible,
    Infeasible,
}

/// Single bound tightening implied by fixing a binary probe branch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ProbeImplication {
    pub(crate) column: u32,
    pub(crate) side: domain::Side,
    pub(crate) value: i64,
}

/// One learned branch deduction collected during probing for [`milp_lp::structure::Structure`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ProbeObservation {
    pub(crate) column: u32,
    pub(crate) value: i64,
    pub(crate) verdict: ProbeBranchVerdict,
    pub(crate) implied: Vec<ProbeImplication>,
}

/// Output summary from one probing sweep: learned implications and structured deductions.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct ProbeReport {
    pub(crate) observations: Vec<ProbeObservation>,
}

/// Performs binary probing over unit-span integer columns, fixing infeasible branches, tightening
/// common bounds, and populating the implication graph + structured probing log.
pub(crate) struct Probe;

impl Probe {
    pub(crate) fn run(
        working: &mut working::Working,
        implications: &mut graph::ImplicationGraph,
        report: &mut ProbeReport,
        scheduler: &mut scheduler::PresolveScheduler<'_>,
        cancel: Option<&AtomicBool>,
    ) -> Result<bool, outcome::Contradiction> {
        let mut candidates: Vec<(Reverse<usize>, u32)> = Vec::new();
        for col_idx in 0..working.columns.boxes.len() {
            if scheduler::PresolveScheduler::flag_cancelled(cancel) {
                return Ok(false);
            }
            let Ok(col_slot) = u32::try_from(col_idx) else {
                break;
            };
            if working.is_eliminated(col_slot)
                || !strengthen::RowMath::is_unit_span_integer(
                    col_idx,
                    &working.columns.boxes,
                    &working.columns.opens,
                    &working.columns.kinds,
                )
            {
                continue;
            }
            let deg = working.live_column_degree(col_slot);
            if deg >= 2 {
                candidates.push((Reverse(deg), col_slot));
            }
        }
        candidates.sort_unstable();
        candidates.truncate(MAX_PROBE_COLUMNS);
        let mut scratch =
            working_probe::ProbeScratch::from_base(&working.columns.boxes, &working.columns.opens);
        let probe_start_raw = scheduler.elapsed_raw();

        for (_, col_slot) in candidates {
            if scheduler::PresolveScheduler::flag_cancelled(cancel)
                || !scheduler.poll().is_continue()
            {
                return Ok(false);
            }
            if scheduler.elapsed_raw().saturating_sub(probe_start_raw) >= MAX_PROBE_WORK {
                break;
            }
            let Ok(col_idx) = usize::try_from(col_slot) else {
                continue;
            };
            if working.is_eliminated(col_slot)
                || !strengthen::RowMath::is_unit_span_integer(
                    col_idx,
                    &working.columns.boxes,
                    &working.columns.opens,
                    &working.columns.kinds,
                )
            {
                continue;
            }
            let Some(&bounds) = working.columns.boxes.get(col_idx) else {
                continue;
            };
            let lo_val = bounds.lower();
            let hi_val = bounds.upper();
            if lo_val.checked_add(1) != Some(hi_val) {
                continue;
            }

            let engine = working_probe::ProbeEngine::new(
                &working.matrix.rows,
                &working.matrix.by_column,
                &working.columns.boxes,
                &working.columns.opens,
                &working.columns.kinds,
            );
            let out_lo = engine.probe_branch_with_scratch(
                &mut scratch,
                col_slot,
                lo_val,
                PROBE_BRANCH_STEP_CAP,
                scheduler,
                cancel,
            );
            let out_hi = engine.probe_branch_with_scratch(
                &mut scratch,
                col_slot,
                hi_val,
                PROBE_BRANCH_STEP_CAP,
                scheduler,
                cancel,
            );
            match (out_lo, out_hi) {
                (working_probe::BranchOutcome::Interrupted, _)
                | (_, working_probe::BranchOutcome::Interrupted) => return Ok(false),
                (
                    working_probe::BranchOutcome::Infeasible { witness_row },
                    working_probe::BranchOutcome::Infeasible { .. },
                ) => {
                    let c = outcome::Contradiction::Column {
                        column: column::Id::new(col_slot),
                        row: witness_row.unwrap_or_else(|| row::Id::new(0)),
                    };
                    working.record_contradiction(c);
                    return Err(c);
                }
                (working_probe::BranchOutcome::Infeasible { witness_row }, _) => {
                    report.observations.push(ProbeObservation {
                        column: col_slot,
                        value: lo_val,
                        verdict: ProbeBranchVerdict::Infeasible,
                        implied: Vec::new(),
                    });
                    if working.fix_column(col_slot, hi_val, record::Fixing::Probed, witness_row)
                        == rewrite::BoundUpdate::Infeasible
                    {
                        return Err(working.journal.log.contradiction.unwrap_or(
                            outcome::Contradiction::Column {
                                column: column::Id::new(col_slot),
                                row: witness_row.unwrap_or_else(|| row::Id::new(0)),
                            },
                        ));
                    }
                    scheduler.record_yield(scheduler::ReductionYield::Fix, 1);
                    scratch.sync_column(col_slot, &working.columns.boxes, &working.columns.opens);
                }
                (_, working_probe::BranchOutcome::Infeasible { witness_row }) => {
                    report.observations.push(ProbeObservation {
                        column: col_slot,
                        value: hi_val,
                        verdict: ProbeBranchVerdict::Infeasible,
                        implied: Vec::new(),
                    });
                    if working.fix_column(col_slot, lo_val, record::Fixing::Probed, witness_row)
                        == rewrite::BoundUpdate::Infeasible
                    {
                        return Err(working.journal.log.contradiction.unwrap_or(
                            outcome::Contradiction::Column {
                                column: column::Id::new(col_slot),
                                row: witness_row.unwrap_or_else(|| row::Id::new(0)),
                            },
                        ));
                    }
                    scheduler.record_yield(scheduler::ReductionYield::Fix, 1);
                    scratch.sync_column(col_slot, &working.columns.boxes, &working.columns.opens);
                }
                (
                    working_probe::BranchOutcome::Feasible { changes: c_lo, .. },
                    working_probe::BranchOutcome::Feasible { changes: c_hi, .. },
                ) => {
                    Self::record_branch_learning(
                        working,
                        implications,
                        report,
                        (col_slot, lo_val, &c_lo),
                    );
                    Self::record_branch_learning(
                        working,
                        implications,
                        report,
                        (col_slot, hi_val, &c_hi),
                    );
                    let common = working_probe::common_branch_tightenings(
                        col_slot,
                        &c_lo,
                        &c_hi,
                        &working.columns.boxes,
                        &working.columns.opens,
                    );
                    let probe_id = column::Id::new(col_slot);
                    for (other_slot, new_bounds, new_open) in common {
                        let Ok(o_idx) = usize::try_from(other_slot) else {
                            continue;
                        };
                        let (Some(&old_b), Some(&old_o)) = (
                            working.columns.boxes.get(o_idx),
                            working.columns.opens.get(o_idx),
                        ) else {
                            continue;
                        };
                        if !new_open.is_lower_open()
                            && (old_o.is_lower_open() || new_bounds.lower() > old_b.lower())
                        {
                            let rec = record::Record::ProbedTightened {
                                column: column::Id::new(other_slot),
                                side: domain::Side::Lower,
                                value: new_bounds.lower(),
                                probe: probe_id,
                            };
                            if working.apply_bound(
                                other_slot,
                                domain::Side::Lower,
                                new_bounds.lower(),
                                Some(rec),
                                None,
                            ) == rewrite::BoundUpdate::Infeasible
                            {
                                return Err(working.journal.log.contradiction.unwrap_or(
                                    outcome::Contradiction::Column {
                                        column: column::Id::new(other_slot),
                                        row: row::Id::new(0),
                                    },
                                ));
                            }
                            scheduler.record_yield(scheduler::ReductionYield::Bound, 1);
                            scratch.sync_column(
                                other_slot,
                                &working.columns.boxes,
                                &working.columns.opens,
                            );
                        }
                        if !new_open.is_upper_open()
                            && (old_o.is_upper_open() || new_bounds.upper() < old_b.upper())
                        {
                            let rec = record::Record::ProbedTightened {
                                column: column::Id::new(other_slot),
                                side: domain::Side::Upper,
                                value: new_bounds.upper(),
                                probe: probe_id,
                            };
                            if working.apply_bound(
                                other_slot,
                                domain::Side::Upper,
                                new_bounds.upper(),
                                Some(rec),
                                None,
                            ) == rewrite::BoundUpdate::Infeasible
                            {
                                return Err(working.journal.log.contradiction.unwrap_or(
                                    outcome::Contradiction::Column {
                                        column: column::Id::new(other_slot),
                                        row: row::Id::new(0),
                                    },
                                ));
                            }
                            scheduler.record_yield(scheduler::ReductionYield::Bound, 1);
                            scratch.sync_column(
                                other_slot,
                                &working.columns.boxes,
                                &working.columns.opens,
                            );
                        }
                    }
                }
            }
        }
        implications.normalize();

        Ok(true)
    }

    fn record_branch_learning(
        working: &working::Working,
        implications: &mut graph::ImplicationGraph,
        report: &mut ProbeReport,
        (probe_slot, branch_val, changes): (u32, i64, &[(u32, domain::Bounds, working_row::Open)]),
    ) {
        let Some(from_pol) = clique::unit_polarity(working.column_view(), probe_slot, branch_val)
        else {
            return;
        };
        let Some(from_lit) = clique::Literal::new(probe_slot, from_pol) else {
            return;
        };
        let mut implied_list = Vec::new();
        for &(col_slot, new_b, new_o) in changes {
            if col_slot == probe_slot {
                continue;
            }
            let Ok(idx) = usize::try_from(col_slot) else {
                continue;
            };
            let (Some(&old_b), Some(&old_o)) = (
                working.columns.boxes.get(idx),
                working.columns.opens.get(idx),
            ) else {
                continue;
            };
            if new_o.both_bounded()
                && new_b.is_fixed()
                && strengthen::RowMath::is_unit_span_integer(
                    idx,
                    &working.columns.boxes,
                    &working.columns.opens,
                    &working.columns.kinds,
                )
                && let Some(to_pol) =
                    clique::unit_polarity(working.column_view(), col_slot, new_b.lower())
                && let Some(to_lit) = clique::Literal::new(col_slot, to_pol)
            {
                implications.add_implication(from_lit, to_lit, graph::Witness::Probing);
            }
            if !new_o.is_lower_open() && (old_o.is_lower_open() || new_b.lower() > old_b.lower()) {
                implications.add_implied_bound(
                    from_lit,
                    graph::ImpliedBound {
                        column: col_slot,
                        side: domain::Side::Lower,
                        value: new_b.lower(),
                        witness: graph::Witness::Probing,
                    },
                );
                implied_list.push(ProbeImplication {
                    column: col_slot,
                    side: domain::Side::Lower,
                    value: new_b.lower(),
                });
            }
            if !new_o.is_upper_open() && (old_o.is_upper_open() || new_b.upper() < old_b.upper()) {
                implications.add_implied_bound(
                    from_lit,
                    graph::ImpliedBound {
                        column: col_slot,
                        side: domain::Side::Upper,
                        value: new_b.upper(),
                        witness: graph::Witness::Probing,
                    },
                );
                implied_list.push(ProbeImplication {
                    column: col_slot,
                    side: domain::Side::Upper,
                    value: new_b.upper(),
                });
            }
        }
        if !implied_list.is_empty() {
            report.observations.push(ProbeObservation {
                column: probe_slot,
                value: branch_val,
                verdict: ProbeBranchVerdict::Feasible,
                implied: implied_list,
            });
        }
    }
}
