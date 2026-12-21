//! Table-retention and root-init slice policy helpers shared by single-level orchestration.

use std::sync::Arc;

use milp_core::clock;
use milp_model::policy;
use milp_presolve::postsolve;

use crate::branch::{reduced_costs, state};
use crate::restart;

/// Whether the tree still searches the level's entry formulation or a restarted one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Formulation {
    Entry,
    Restarted,
}

impl Formulation {
    pub(super) fn of(
        ctx: &state::LevelContext,
        initial_postsolve: &Arc<postsolve::Postsolve>,
    ) -> Self {
        if Arc::ptr_eq(&ctx.problems.postsolve, initial_postsolve) {
            Self::Entry
        } else {
            Self::Restarted
        }
    }
}

/// The table that prices the entry formulation, the one the next level's optimal-face fixings
/// read through the entry postsolve. A restarted root's table prices the fixed formulation,
/// whose cutoff fixings exclude the optimal face, so the entry table outlives the restart.
pub(super) fn handoff_reduced_costs<T>(
    formulation: Formulation,
    current: Option<T>,
    entry: Option<T>,
) -> Option<T> {
    match formulation {
        Formulation::Entry => current,
        Formulation::Restarted => entry,
    }
}

/// Effect of restarting the root on the tree search loop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RestartStep {
    Continue,
    Infeasible,
    Unbounded,
    Stopped(clock::StopReason),
}

impl RestartStep {
    pub(super) const fn into_exit(self) -> Option<restart::finalize::TreeExit> {
        match self {
            Self::Continue => None,
            Self::Infeasible => Some(restart::finalize::TreeExit::Infeasible),
            Self::Unbounded => Some(restart::finalize::TreeExit::Unbounded),
            Self::Stopped(reason) => Some(restart::finalize::TreeExit::Stopped(reason)),
        }
    }
}

pub(super) fn retain_tables(
    retention: restart::finalize::TableRetention,
    ctx: &state::LevelContext,
    orig_fixings: &[reduced_costs::GlobalFixing],
) -> bool {
    match retention {
        restart::finalize::TableRetention::PreserveWorkingSpace => true,
        restart::finalize::TableRetention::OnlyWhenIdentity => {
            ctx.problems.postsolve.is_identity() && orig_fixings.is_empty()
        }
    }
}

pub(super) fn root_init_policy(mip_policy: &policy::MipPolicy) -> policy::MipPolicy {
    let mut p = *mip_policy;
    p.search.par_root.enabled = policy::Switch::Off;
    p.cuts.enabled = policy::Switch::Off;
    p.heur.submip.enabled = policy::Switch::Off;
    p.search.epoch.polish = policy::PolishPolicy::Off;
    p.heur.dive_and_pump.feasibility_pump_enabled = policy::Switch::Off;
    p.search.epoch.restart.max_restarts = policy::BoundCount::const_new(0);
    let stage_cap = policy::DetBudget::from_ticks(1);
    p.search.budgets.root_stage_cap =
        Some(p.search.budgets.root_stage_cap.map_or(stage_cap, |cur| {
            if cur.sub_ticks() < stage_cap.sub_ticks() {
                cur
            } else {
                stage_cap
            }
        }));

    p
}
