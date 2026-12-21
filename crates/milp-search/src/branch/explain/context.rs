//! Borrowed state bundles backing [`super::PropagateNodeState`].

use milp_core::space;
use milp_exact::number;
use milp_model::kernel::{conflict, metrics, propagation};
use milp_model::lp_bridge::session;
use milp_model::policy;
use milp_sym::propagate as sym_prop;

use crate::branch::{learn, pseudocost, reduced_costs, trail};

/// Active bounds, fixings, policy, and node counter read during node propagation.
pub struct PropagateBounds<'a> {
    /// Shared active global domain fixings valid across workers.
    pub global_fixings: &'a [reduced_costs::GlobalFixing],
    /// Active verified incumbent objective bound, if available.
    pub incumbent_bound: Option<&'a number::Rational>,
    /// Active verified full lexicographic rank when available.
    pub incumbent_rank: Option<&'a space::Rank>,
    /// Active solver policy bundle.
    pub mip: policy::MipPolicy,
    /// Cumulative search nodes processed so far (for symmetry orbital gate checks).
    pub nodes_explored: u64,
}

/// Mutable trail, LP session, and propagators updated during node propagation.
pub struct PropagateEngine<'a> {
    /// Worker domain trail.
    pub trail: &'a mut trail::BranchTrail,
    /// Worker simplex session.
    pub lp: &'a mut session::LpSession,
    /// Kernel propagation engine.
    pub propagator: &'a mut propagation::Propagation,
    /// Worker-local symmetry propagator (if symmetry is enabled).
    pub sym_prop: Option<&'a mut sym_prop::SymmetryPropagator>,
    /// Conflict clause store (if enabled).
    pub clauses: Option<&'a mut conflict::ConflictStore>,
}

/// Mutable telemetry and learning sinks written during node propagation.
pub struct PropagateOutput<'a> {
    /// Accumulated worker metrics delta.
    pub metrics: &'a mut metrics::MetricsDelta,
    /// Accumulated pseudocost conflict bumps.
    pub pseudocosts: &'a mut pseudocost::PendingPseudocostUpdates,
    /// Epoch-barrier learned clause queue.
    pub learned_clauses: &'a mut Vec<learn::LearnedClauseRecord>,
}
