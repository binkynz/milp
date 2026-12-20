//! Table-retention and root-init slice policy helpers shared by single-level orchestration.

use milp_model::policy;

use crate::branch::state;
use crate::search::restart;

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
