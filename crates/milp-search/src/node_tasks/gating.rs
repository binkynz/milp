//! Live-dive and local-box gating helpers separated from worker batch execution.

use milp_core::problem::objective;
use milp_exact::number;
use milp_heur as heur;
use milp_model::kernel::cert_policy;

use crate::epoch;

pub(super) fn global_dual_bound_for_live_dive(
    view: &super::EpochSharedView,
) -> Option<&number::Rational> {
    let allow_tie_improvement = view.ctx.objective.position == objective::Position::Earlier
        || view.ctx.objective.active_slot.saturating_add(1)
            < view.ctx.problems.problem.objectives().levels().count();
    if allow_tie_improvement {
        return None;
    }
    view.primals
        .frac_snapshot
        .as_ref()
        .filter(|s| s.depth == 0)
        .and_then(|s| s.lower_bound.as_ref())
}

/// Whether `rule` stays inside the node's boxes. The sub-MIPs that fix columns do not: branching
/// often excludes the incumbent, and with it most of their neighborhood.
const fn uses_node_boxes(rule: heur::RuleFamily) -> bool {
    !matches!(
        rule,
        heur::RuleFamily::Rens
            | heur::RuleFamily::Crossover
            | heur::RuleFamily::Rins
            | heur::RuleFamily::Dins
    )
}

pub(super) fn assignment_needs_local_boxes(
    view: &super::EpochSharedView,
    assignment: &epoch::WorkerEpochAssignment,
) -> bool {
    view.mip_policy.heur.enabled.is_on()
        && !cert_policy::CertificationPolicy::from_policy(view.mip_policy.cert)
            .emit_vipr_certificate
        && (assignment.heur_mode == epoch::TreeHeurMode::DeferredRoot
            || assignment.tree_heur.is_some_and(uses_node_boxes))
}
