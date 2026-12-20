//! Root-stage heuristic suite construction shared across Node 0 entry points.

use std::sync::Arc;

use milp_heur::{self as heur, suite};
use milp_model::lp_bridge::{basis, direct};
use milp_model::policy;

use crate as search;
use crate::branch::state;

pub(super) fn init_root_heur_suite(
    ctx: &state::LevelContext,
    mip_policy: &policy::MipPolicy,
    heur_scheduler: &heur::scheduler::HeurScheduler,
    lowered: &Arc<direct::LoweredModel>,
    root_basis: Option<&basis::BasisState>,
    root_point: Option<Vec<f64>>,
    best_incumbent: Option<&search::IncumbentRecord>,
) -> Box<suite::HeurSuite> {
    let mut sd = suite::HeurSuite::new_boxed(mip_policy.heur, mip_policy.lp_bridge);
    sd.set_ablation_overrides(heur_scheduler.ablation_overrides().clone());
    sd.set_shared_model(Some(Arc::clone(&ctx.problems.kernel_model)));
    sd.set_lowered_model(Some(Arc::clone(lowered)));
    sd.set_warm_basis(root_basis.cloned());
    sd.set_root_point(root_point);
    if let Some(inc) = best_incumbent
        && let Some(crushed) = super::super::commit::crush_incumbent_for_pool(ctx, inc)
    {
        sd.pool.insert(&ctx.problems.kernel_model, crushed);
    }
    sd
}
