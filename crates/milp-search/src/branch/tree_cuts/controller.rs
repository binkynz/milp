//! Small state/regime sync helpers on [`TreeCutController`].

use milp_cuts::control as scheduler;
use milp_exact::number;
use milp_model::kernel::regime;

use super::TreeCutController;

impl TreeCutController {
    pub(crate) fn sync_reset_if_cleared(&mut self, state: &scheduler::CutSchedulerState) {
        if self.nodes_observed > 0
            && state.rounds_completed() == 0
            && state.total_work_spent() == 0
            && state.zero_rounds() == 0
            && state.stagnant_rounds() == 0
            && state.cuts_active()
        {
            *self = Self::default();
        }
    }

    pub(crate) fn record_node_lp_work(&mut self, node_lp_sub: u64) {
        self.cum_node_lp_sub = self.cum_node_lp_sub.saturating_add(node_lp_sub);
    }

    /// Updates the coordinator-supplied global dual bound used for bound-distance gating.
    pub(crate) fn set_global_dual_bound(&mut self, bound: Option<&number::Rational>) {
        self.explicit_global_dual_bound = bound.cloned();
    }

    /// Updates the coordinator-supplied deterministic [`regime::SearchRegime`] snapshot.
    pub(crate) const fn set_regime(&mut self, search_regime: regime::SearchRegime) {
        self.search_regime = search_regime;
    }
}
