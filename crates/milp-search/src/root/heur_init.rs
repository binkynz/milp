//! Root-stage heuristic suite construction shared across Node 0 entry points.

use std::sync::Arc;

use milp_heur::{self as heur, suite};
use milp_model::lp_bridge::{basis, direct};
use milp_model::policy;

use crate as search;
use crate::branch::state;

pub(super) struct RootHeurSeed<'a> {
    pub(super) lowered: &'a Arc<direct::LoweredModel>,
    pub(super) root_basis: Option<&'a basis::BasisState>,
    pub(super) root_point: Option<Vec<f64>>,
    pub(super) best_incumbent: Option<&'a search::IncumbentRecord>,
    pub(super) root_prop: Option<Arc<heur::RootPropagationSnapshot>>,
}

pub(super) fn init_root_heur_suite(
    ctx: &state::LevelContext,
    mip_policy: &policy::MipPolicy,
    heur_scheduler: &heur::scheduler::HeurScheduler,
    seed: RootHeurSeed<'_>,
) -> Box<suite::HeurSuite> {
    let mut sd = suite::HeurSuite::new_boxed(mip_policy.heur, mip_policy.lp_bridge);
    sd.set_ablation_overrides(heur_scheduler.ablation_overrides().clone());
    sd.set_shared_model(Some(Arc::clone(&ctx.problems.kernel_model)));
    sd.set_root_propagation(seed.root_prop);
    sd.set_lowered_model(Some(Arc::clone(seed.lowered)));
    sd.set_warm_basis(seed.root_basis.cloned());
    sd.set_root_point(seed.root_point);
    if let Some(inc) = seed.best_incumbent
        && let Some(crushed) = super::super::commit::crush_incumbent_for_pool(ctx, inc)
    {
        sd.pool.insert(&ctx.problems.kernel_model, crushed);
    }
    sd
}
