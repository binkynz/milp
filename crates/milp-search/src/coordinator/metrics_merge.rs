//! Metrics-merge helper shared across single-level coordinator slices.

use milp_model::kernel::metrics;

pub(crate) fn merge_into_metrics(dst: &mut metrics::Metrics, src: &metrics::Metrics) {
    let delta = metrics::MetricsDelta {
        phase_sub_ticks: *src.all_phase_sub_ticks(),
        heur_lp_sub_ticks: src.heur_lp_sub_ticks(),
        node_lp_sub_ticks: src.node_lp_sub_ticks(),
        nodes_processed: src.nodes_processed(),
        lp_solves: src.lp_solves(),
        simplex_pivots: src.simplex_pivots(),
        cuts_applied: src.cuts_applied(),
        clauses_learned: src.clauses_learned(),
        tightenings: src.tightenings(),
        restarts: src.restarts(),
    };
    dst.merge_delta(&delta);
    dst.merge_lp_cost(src.lp_cost());
    dst.record_tree_progress(src.tree_progress());
}
