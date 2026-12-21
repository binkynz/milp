//! Barrier-epoch state synchronization helpers on [`super::WorkerState`].

use milp_cuts::control::tree_policy;
use milp_exact::number;
use milp_model::ablation;
use milp_model::kernel::{conflict, metrics, regime};
use milp_model::policy;

use super::pseudocost;
use crate::branch::{explain, store};

pub(super) fn build_propagate_state<'a>(
    spec: &'a super::NodeRunSpec<'a>,
    node: &'a store::StoredNode,
    relaxation: &'a mut super::WorkerRelaxation,
    mip: policy::MipPolicy,
    pending: &'a mut super::PendingWorkerOutput,
    clauses: Option<&'a mut conflict::ConflictStore>,
) -> explain::PropagateNodeState<'a> {
    let nodes_explored = spec
        .metrics
        .map_or(0, metrics::Metrics::nodes_processed)
        .saturating_add(pending.metrics.nodes_processed);
    explain::PropagateNodeState {
        ctx: spec.ctx,
        node,
        bounds: explain::PropagateBounds {
            global_fixings: spec.global_fixings,
            incumbent_bound: spec.incumbent_bound,
            incumbent_rank: spec.incumbent_rank,
            mip,
            nodes_explored,
        },
        engine: explain::PropagateEngine {
            trail: &mut relaxation.trail,
            lp: &mut relaxation.lp,
            propagator: &mut relaxation.propagator,
            sym_prop: relaxation.sym_prop.as_mut(),
            clauses,
        },
        output: explain::PropagateOutput {
            metrics: &mut pending.metrics,
            pseudocosts: &mut pending.pseudocosts,
            learned_clauses: &mut pending.learned_clauses,
        },
    }
}

impl super::WorkerState {
    /// Synchronizes coordinator best global dual bound into worker-local tree cut controller.
    pub(crate) fn set_tree_cut_global_dual_bound(&mut self, bound: Option<&number::Rational>) {
        self.tree_cuts.set_global_dual_bound(bound);
    }

    /// Borrows the persistent per-family tree-cut feedback tracker.
    #[must_use]
    pub(crate) fn tree_family_tracker(&self) -> &tree_policy::TreeFamilyTracker {
        &self.tree_cuts.family_tracker
    }

    /// Replaces per-family ablation overrides applied during tree cut rounds.
    pub(crate) fn set_tree_cut_ablation_overrides(
        &mut self,
        overrides: ablation::AblationOverrides,
    ) {
        self.tree_cuts.ablation = overrides;
    }

    /// Synchronizes coordinator [`regime::SearchRegime`] snapshot into worker-local
    /// branching and tree-cut controllers.
    pub(crate) fn sync_regime(&mut self, search_regime: regime::SearchRegime) {
        self.tree_cuts.set_regime(search_regime);
        self.policies.branch_selector.sync_regime(search_regime);
    }

    /// Synchronizes worker-local normalized steering table from coordinator barrier state.
    pub(crate) fn sync_steering(&mut self, steering: &pseudocost::SteeringTable) {
        self.policies.branch_selector.sync_steering(steering);
    }

    /// Drains epoch-local steering updates accumulated since the last barrier sync.
    pub(crate) fn take_steering_delta(&mut self) -> pseudocost::SteeringDelta {
        self.sync_pending_conflicts_to_steering();

        self.policies.branch_selector.take_steering_delta()
    }
}
