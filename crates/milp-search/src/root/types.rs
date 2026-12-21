//! Cohesive state bundles backing [`super::RootReadyState`] and [`super::RootStageRequest`].

use std::sync::Arc;

use milp_core::{domain, problem, proof};
use milp_cuts::pool;
use milp_exact::number;
use milp_model::kernel::lp_cost;
use milp_model::lp_bridge::{basis, direct, session};
use milp_model::policy;

use super::{RootCutSchedule, SuspendedRootStage};
use crate as search;
use crate::branch::reduced_costs;

/// Lowered model, basis, primal point, and reduced costs prepared by Node 0.
pub(crate) struct RootModelState {
    pub(crate) lowered: Arc<direct::LoweredModel>,
    pub(crate) root_basis: Option<basis::BasisState>,
    pub(crate) root_primals: Option<Vec<f64>>,
    pub(crate) root_reduced_costs: Option<reduced_costs::SafeReducedCostTable>,
}

/// Dual bound, incumbents, and candidate ray captured at the end of Node 0.
pub(crate) struct RootPrimalDual {
    pub(crate) best_dual_bound: Option<number::Rational>,
    pub(crate) incumbent: Option<search::IncumbentRecord>,
    pub(crate) verified_incumbents: Vec<search::IncumbentRecord>,
    pub(crate) candidate_ray: Option<proof::Ray>,
}

/// Cut flags, root deltas, dynamic cuts, and warm worker-0 LP handed to tree search.
pub(crate) struct RootTreeHandoff {
    pub(crate) zero_root_flags: bool,
    pub(crate) root_deltas: Vec<(problem::column::Id, domain::Side, i64)>,
    pub(crate) root_cuts: Vec<(pool::StampedRowRef, milp_model::kernel::cut::Cut)>,
    pub(crate) initial_worker0_lp: Option<(Box<session::LpSession>, Vec<pool::WorkerCutRecord>)>,
}

/// Warm-start and cross-slice resume inputs carried into [`super::run_root_stage`].
pub(crate) struct RootStageResume<'a> {
    pub(crate) warm_basis: Option<&'a basis::BasisState>,
    pub(crate) resume: Option<Box<SuspendedRootStage>>,
    pub(crate) prior_root_lp_sub_ticks: u64,
    /// Cold root LP cost measured by earlier slices and epochs.
    pub(crate) prior_lp_cost: lp_cost::LpCostRecord,
}

/// Cut scheduling and outer pre-LP budget cap for [`super::run_root_stage`].
pub(crate) struct RootStageSchedule {
    pub(crate) cut_schedule: RootCutSchedule,
    /// Outer cap of the pre-LP gate: the caller's root stage cap, which a root-init slice's
    /// stage-4 sentinel cap must not replace, since a resumed slice never re-enters the gate.
    pub(crate) pre_lp_cap: Option<policy::DetBudget>,
}
