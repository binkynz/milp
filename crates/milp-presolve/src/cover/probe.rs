//! Single-switch binary probing helper shared by covering refutations and witness verification.

use milp_core::{clock, problem};
use milp_model::kernel;

use super as cover;
use crate::{disjunctive, working};

pub(super) struct SwitchProbeTarget {
    pub(super) col: u32,
    pub(super) trig: i64,
    pub(super) sense: cover::GroupSense,
    pub(super) track_non_group: bool,
}

pub(super) enum SwitchOutcome {
    Interrupted,
    Skip,
    Incomplete,
    NonBinaryActive {
        col: u32,
    },
    BothInfeasible {
        col: u32,
        witness: Option<problem::constraint::Id>,
    },
    OffInfeasible {
        col: u32,
        trig: i64,
        witness: Option<problem::constraint::Id>,
        on_changes: Vec<disjunctive::BranchChange>,
    },
    OnInfeasible {
        col: u32,
        off_val: i64,
        witness: Option<problem::constraint::Id>,
        off_changes: Vec<disjunctive::BranchChange>,
    },
    BothFeasible {
        map_off: cover::SortedBounds,
        map_on: cover::SortedBounds,
        non_group_on: usize,
    },
}

pub(super) fn probe_switch_entry(
    ws: &working::Working,
    implications: &kernel::structure::ImplicationTable,
    prober: &mut cover::prober::SwitchProber,
    target: SwitchProbeTarget,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> (SwitchOutcome, Option<u64>) {
    let SwitchProbeTarget {
        col,
        trig,
        sense,
        track_non_group,
    } = target;
    if !ws.is_binary(col) {
        if sense == cover::GroupSense::ExactlyOne {
            return match ws.fixed_value(col) {
                Some(v) if v == trig => (SwitchOutcome::NonBinaryActive { col }, None),
                Some(v) if v == 1 - trig => (SwitchOutcome::Skip, None),
                _ => (SwitchOutcome::Incomplete, None),
            };
        }
        return (SwitchOutcome::Skip, None);
    }
    let off_val = 1 - trig;
    let switch_start = clock.spent_sub_ticks();
    let off_res = prober.probe_branch(ws, implications, col, off_val, cancel, clock);
    let on_res = prober.probe_branch(ws, implications, col, trig, cancel, clock);
    let elapsed = (!matches!(off_res, disjunctive::BranchOutcome::Interrupted)
        && !matches!(on_res, disjunctive::BranchOutcome::Interrupted))
    .then(|| clock.spent_sub_ticks().saturating_sub(switch_start));

    let outcome = match (off_res, on_res) {
        (disjunctive::BranchOutcome::Interrupted, _)
        | (_, disjunctive::BranchOutcome::Interrupted) => SwitchOutcome::Interrupted,
        (
            disjunctive::BranchOutcome::Infeasible { witness },
            disjunctive::BranchOutcome::Infeasible { .. },
        ) => SwitchOutcome::BothInfeasible { col, witness },
        (
            disjunctive::BranchOutcome::Infeasible { witness },
            disjunctive::BranchOutcome::Feasible { changes: c_on },
        ) => SwitchOutcome::OffInfeasible {
            col,
            trig,
            witness,
            on_changes: c_on,
        },
        (
            disjunctive::BranchOutcome::Feasible { changes: c_off },
            disjunctive::BranchOutcome::Infeasible { witness },
        ) => SwitchOutcome::OnInfeasible {
            col,
            off_val,
            witness,
            off_changes: c_off,
        },
        (
            disjunctive::BranchOutcome::Feasible { changes: c_off },
            disjunctive::BranchOutcome::Feasible { changes: c_on },
        ) => {
            let map_off = cover::sorted_bounds_from_iter(
                c_off.into_iter().map(|ch| (ch.col, (ch.lower, ch.upper))),
            );
            let mut non_group_on = 0_usize;
            if track_non_group && sense == cover::GroupSense::ExactlyOne {
                for ch in &c_on {
                    if !prober.is_group_col(ch.col) {
                        non_group_on = non_group_on.saturating_add(1);
                    }
                }
            }
            let map_on = cover::sorted_bounds_from_iter(
                c_on.into_iter().map(|ch| (ch.col, (ch.lower, ch.upper))),
            );
            SwitchOutcome::BothFeasible {
                map_off,
                map_on,
                non_group_on,
            }
        }
    };
    (outcome, elapsed)
}
