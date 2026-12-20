//! Request and target bundles entering [`super::run_root_cut_loop`].

use milp_core::clock;
use milp_cuts::cuts::pool;
use milp_exact::number;
use milp_model::kernel::metrics;
use milp_model::lp_bridge::session;
use milp_model::{ablation, policy};

use super::ResumableRootCutLoopState;
use crate::branch::{reduced_costs, state, store, trail};
use crate::search;

/// Bundled request parameters entering [`super::run_root_cut_loop`].
pub(crate) struct RootCutLoopRequest<'a> {
    pub(crate) ctx: &'a state::LevelContext,
    pub(crate) mip_policy: &'a policy::MipPolicy,
    pub(crate) initial_node: store::StoredNode,
    pub(crate) initial_primals: Option<Vec<f64>>,
    pub(crate) initial_incumbent: Option<&'a search::IncumbentRecord>,
    pub(crate) exact_held: &'a [number::Rational],
    pub(crate) root_lp_sub_ticks: u64,
    pub(crate) resumable: bool,
    pub(crate) resume_state: Option<Box<ResumableRootCutLoopState>>,
    pub(crate) ablation: &'a ablation::AblationOverrides,
    pub(crate) cancel: Option<&'a clock::CancelToken>,
}

/// Mutable targets updated during [`super::run_root_cut_loop`].
pub(crate) struct RootCutLoopTargets<'a> {
    pub(crate) lp: &'a mut session::LpSession,
    pub(crate) root_trail: &'a mut trail::BranchTrail,
    pub(crate) cut_pool: &'a mut pool::CutPool,
    pub(crate) fixings: &'a mut reduced_costs::GlobalFixingTable,
    pub(crate) global_clock: &'a mut clock::GlobalClock,
    pub(crate) det_clock: &'a mut clock::DetClock,
    pub(crate) delta: &'a mut metrics::MetricsDelta,
    pub(crate) node_allocator: &'a mut store::NodeAllocator,
    /// Receives the root bound after every round.
    pub(crate) observer: &'a mut dyn search::SearchObserver,
}
