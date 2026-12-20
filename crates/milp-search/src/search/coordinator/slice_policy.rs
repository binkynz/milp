//! Table-retention and root-init slice policy helpers shared by single-level orchestration.

use std::sync::Arc;

use milp_model::policy;
use milp_presolve::presolve::postsolve;

use crate::branch::state;
use crate::search::restart;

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
}

impl RestartStep {
    pub(super) const fn into_exit(self) -> Option<restart::TreeExit> {
        match self {
            Self::Continue => None,
            Self::Infeasible => Some(restart::TreeExit::Infeasible),
            Self::Unbounded => Some(restart::TreeExit::Unbounded),
        }
    }
}

pub(super) fn retain_tables(retention: restart::TableRetention, ctx: &state::LevelContext) -> bool {
    match retention {
        restart::TableRetention::PreserveWorkingSpace => true,
        restart::TableRetention::OnlyWhenIdentity => ctx.problems.postsolve.is_identity(),
    }
}

pub(super) fn root_init_policy(mip_policy: &policy::MipPolicy) -> policy::MipPolicy {
    let mut p = *mip_policy;
    p.search.par_root.enabled = policy::Switch::Off;
    p.cuts.enabled = policy::Switch::Off;
    p.heur.submip.enabled = policy::Switch::Off;
    p.search.epoch.polish_mode = policy::PolishMode::Off;
    p.heur.dive_and_pump.feasibility_pump_enabled = policy::Switch::Off;
    p.search.epoch.restarts_max = policy::BoundCount::const_new(0);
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
