//! Cohesive state bundles backing [`super::RootReadyState`] and [`super::RootStageRequest`].

use std::sync::Arc;

use milp_core::{domain, problem, proof, row_origin};
use milp_cuts::pool;
use milp_exact::number;
use milp_model::kernel::lp_cost;
use milp_model::lp_bridge::{basis, direct, session, verify};
use milp_model::policy;

use crate::branch::{reduced_costs, store, trail};
use crate::{self as search, before_lp, root_cuts, warm};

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
    pub(crate) root_cuts: Vec<(row_origin::StampedPoolRef, milp_model::kernel::cut::Cut)>,
    pub(crate) initial_worker0_lp: Option<(Box<session::LpSession>, Vec<pool::WorkerCutRecord>)>,
}

/// Warm-start and cross-slice resume inputs carried into [`super::run_root_stage`].
pub(crate) struct RootStageResume<'a> {
    pub(crate) warm_basis: Option<warm::WarmBasis<'a>>,
    pub(crate) resume: Option<Box<super::SuspendedRootStage>>,
    pub(crate) prior_root_lp_sub_ticks: u64,
    /// Cold root LP cost measured by earlier slices and epochs.
    pub(crate) prior_lp_cost: lp_cost::LpCostRecord,
}

/// Cut scheduling and outer pre-LP budget cap for [`super::run_root_stage`].
pub(crate) struct RootStageSchedule {
    pub(crate) cut_schedule: super::RootCutSchedule,
    /// Outer cap of the pre-LP gate: the caller's root stage cap, which a root-init slice's
    /// stage-4 sentinel cap must not replace, since a resumed slice never re-enters the gate.
    pub(crate) pre_lp_cap: Option<policy::DetBudget>,
}

/// Persistent LP session, trail, and cut-loop state across `RootCuts` quantum slices.
pub(crate) struct ResumableRootCutSession {
    pub(crate) primary_lp: Box<session::LpSession>,
    pub(crate) root_trail: trail::BranchTrail,
    pub(crate) cut_loop_state: Option<Box<root_cuts::ResumableRootCutLoopState>>,
}

/// Sub-stage checkpoint captured when [`super::run_root_stage`] stops mid-Node 0.
pub(crate) enum RootResumePoint {
    /// Stopped after `BeforeLpGate` (or during `ParRoot`): skip `BeforeLpGate` and
    /// warm-start `ParRoot` from saved `lowered`, `root_basis`, and `root_lb`.
    ParRoot {
        before_lp_fixings: Vec<(problem::column::Id, domain::Side, i64)>,
        lowered: Option<Arc<direct::LoweredModel>>,
        root_basis: Option<basis::BasisState>,
        root_lb: Option<number::Rational>,
        root_heur_spent: u64,
        deferred_walk: Option<before_lp::DeferredWalkPlan>,
    },
    /// Stopped during `RootCuts`: skip `BeforeLpGate`, `ParRoot`, and pre-cut check;
    /// warm-start `RootCuts` from saved LP and cut-loop controller state.
    RootCuts {
        before_lp_fixings: Vec<(problem::column::Id, domain::Side, i64)>,
        lowered: Arc<direct::LoweredModel>,
        lp_primals: Option<Vec<f64>>,
        steering_primals: Option<Vec<f64>>,
        root_basis: Option<basis::BasisState>,
        root_lb: Option<number::Rational>,
        root_rc_raw: Option<verify::RawReducedCostBundle>,
        root_heur_spent: u64,
        cut_session: Option<Box<ResumableRootCutSession>>,
    },
    /// `RootCuts` completed; stopped entering or mid-way through Stage 4 heuristics.
    Stage4 {
        before_lp_fixings: Vec<(problem::column::Id, domain::Side, i64)>,
        lowered: Arc<direct::LoweredModel>,
        final_root_node: Box<store::StoredNode>,
        final_primals: Option<Vec<f64>>,
        root_basis: Option<basis::BasisState>,
        root_lb: Option<number::Rational>,
        root_rc_raw: Option<verify::RawReducedCostBundle>,
        zero_root_flags: bool,
        root_heur_spent: u64,
        stage4_completed_mask: u8,
        stage_used: u64,
        stage4_comp_used: u64,
        parallel_pass_done: bool,
        /// Root LP the stage-4 heuristics complete skeletons on.
        primary_lp: Option<Box<session::LpSession>>,
    },
}
