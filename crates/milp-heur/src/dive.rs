//! Eight-arm LP-guided diving heuristic with [`crate::scheduler::HeurScheduler`] arm scoring,
//! `SteeringOnly` relaxation solving, and backtrack propagation LP sync.
//!
//! Covers all eight canonical diving rules (`Fractional`, `Coefficient`,
//! `VectorLength`, `Linesearch`, `Guided`, `BasisRoom`, `Conflict`, `Pseudocost`),
//! keeping depth/pivot caps smooth with model dimension, fixing `BasisRoom`
//! headroom scoring, and feeding propagated implications into the incremental LP
//! relaxation along alternate backtrack branches.
//!
//! Follows Berthold (2006), *Primal Heuristics for Mixed Integer Programs*,
//! Diploma thesis, TU Berlin, and Hendel (2022), *Adaptive Large Neighborhood
//! Search for Mixed Integer Programming*, Mathematical Programming Computation.

use std::sync::Arc;

use milp_core::{clock, space};
use milp_model::kernel::{model, pseudocost, structure, trail};
use milp_model::lp_bridge::{basis, direct, session};
use milp_model::policy;

use crate as heur;
use crate::verify;

/// Fewest LP re-solves a dive plans for; also the tree scheduler's smallest useful dive.
pub(crate) const MIN_USEFUL_LP_STEPS: usize = 4;

/// Steps a dive plans its fixing batches over: `dive_max_depth`, or `64` when unset.
#[must_use]
pub fn planning_depth(heur_policy: &policy::HeurPolicy) -> usize {
    heur_policy
        .dive_and_pump
        .dive_max_depth
        .map_or(64_usize, policy::PositiveCount::as_usize)
}

/// LP steps of the smallest useful dive: `MIN_USEFUL_LP_STEPS` bounded by [`planning_depth`].
#[must_use]
pub fn min_useful_lp_steps(heur_policy: &policy::HeurPolicy) -> u64 {
    u64::try_from(MIN_USEFUL_LP_STEPS.min(planning_depth(heur_policy).max(1))).unwrap_or(1)
}

/// Tuning parameters controlling [`run_dive`] frame budget and LP cost hints.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DiveConfig {
    /// Optional local rule frame budget used to reserve continuous LP completion headroom.
    pub(crate) frame_budget_sub_ticks: Option<u64>,
    /// Optional reference LP solve cost in sub-ticks for scaling dive LP budgets.
    pub(crate) lp_cost_hint_sub_ticks: Option<u64>,
}

impl DiveConfig {
    #[must_use]
    pub(crate) const fn with_frame_budget(mut self, sub_ticks: Option<u64>) -> Self {
        self.frame_budget_sub_ticks = sub_ticks;
        self
    }

    #[must_use]
    pub(crate) const fn with_lp_cost_hint(mut self, sub_ticks: Option<u64>) -> Self {
        self.lp_cost_hint_sub_ticks = sub_ticks;
        self
    }
}

/// Optional root LP reference and pseudocost snapshot passed to [`run_dive_with_hints`].
#[non_exhaustive]
#[derive(Clone, Copy, Default)]
pub struct DiveHints<'a> {
    /// Optional root LP relaxation coordinates used to orient `DiveArm::Linesearch`.
    pub root_point: Option<&'a [f64]>,
    /// Optional shared branching pseudocost view seeding initial dive pseudocosts.
    pub pseudocosts: Option<&'a dyn pseudocost::PseudocostView>,
}

impl std::fmt::Debug for DiveHints<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DiveHints")
            .field("root_point", &self.root_point)
            .field("pseudocosts", &self.pseudocosts.is_some())
            .finish()
    }
}

impl<'a> DiveHints<'a> {
    /// Creates empty dive hints.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            root_point: None,
            pseudocosts: None,
        }
    }

    /// Attaches a root LP reference vector for `DiveArm::Linesearch`.
    #[must_use]
    pub const fn with_root_point(mut self, root_point: Option<&'a [f64]>) -> Self {
        self.root_point = root_point;
        self
    }

    /// Attaches a [`pseudocost::PseudocostView`] snapshot for initial dive pseudocosts.
    #[must_use]
    pub const fn with_pseudocosts(
        mut self,
        pseudocosts: Option<&'a dyn pseudocost::PseudocostView>,
    ) -> Self {
        self.pseudocosts = pseudocosts;
        self
    }
}

/// Bundled request parameters for [`run_dive`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug)]
pub struct DiveRequest<'a> {
    /// Target diving arm rule (`Fractional`, ..., `Pseudocost`).
    pub arm: milp_model::kernel::dive::DiveArm,
    /// Optional root/node LP relaxation vector in working column order.
    pub relaxation: Option<&'a space::Relaxed>,
    /// Optional best incumbent coordinate vector for `Linesearch` and `Guided` arms.
    pub incumbent_f64: Option<&'a [f64]>,
    /// Heuristic suite policy governing depth and LP bound exactness.
    pub heur_policy: &'a policy::HeurPolicy,
    /// LP bridge policy controlling simplex tolerances and budgets.
    pub lp_policy: &'a policy::LpBridgePolicy,
    /// Optional warm LP basis matching `km` to accelerate dive re-optimization.
    pub warm_basis: Option<&'a basis::BasisState>,
    /// Optional shared lowered LP model avoiding redundant simplex lowering.
    pub lowered: Option<&'a Arc<direct::LoweredModel>>,
    /// Backtrack and batch configuration.
    pub cfg: DiveConfig,
}

pub(crate) struct DiveSuiteOpts<'a> {
    pub(crate) shared_model: Option<&'a Arc<model::Model>>,
    pub(crate) root_prop: Option<&'a Arc<heur::RootPropagationSnapshot>>,
    pub(crate) hints: DiveHints<'a>,
    pub(crate) local_boxes: Option<&'a [trail::ColBox]>,
    pub(crate) defer_completion: bool,
    pub(crate) active_slot: usize,
}

/// Runs a single LP-guided dive under `req.arm`, bounded smoothly by
/// `req.heur_policy.dive_and_pump` and `clock`'s active frame budget.
pub fn run_dive(
    km: &model::Model,
    st_opt: Option<&structure::Structure>,
    req: DiveRequest<'_>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<Option<heur::PrimalCandidate>, heur::HeurError> {
    run_dive_with_hints(km, st_opt, req, DiveHints::default(), cancel, clock)
}

/// Runs a single LP-guided dive under `req.arm` with optional `root_point` and
/// [`pseudocost::PseudocostView`] hints, bounded smoothly by `req.heur_policy` and
/// `clock`'s active frame budget.
pub fn run_dive_with_hints(
    km: &model::Model,
    st_opt: Option<&structure::Structure>,
    req: DiveRequest<'_>,
    hints: DiveHints<'_>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<Option<heur::PrimalCandidate>, heur::HeurError> {
    let opts = DiveSuiteOpts {
        shared_model: None,
        root_prop: None,
        hints,
        local_boxes: None,
        defer_completion: false,
        active_slot: 0,
    };
    match run_dive_in_suite(km, st_opt, req, opts, cancel, clock)? {
        verify::completion_stage::RuleOutcome::Candidate(c) => Ok(Some(c)),
        verify::completion_stage::RuleOutcome::PendingSkeletons(_)
        | verify::completion_stage::RuleOutcome::None => Ok(None),
    }
}

/// Runs a single LP-guided dive reusing a caller-owned `Arc<model::Model>` without
/// cloning the working model for propagation.
pub fn run_dive_shared(
    km: &Arc<model::Model>,
    st_opt: Option<&structure::Structure>,
    req: DiveRequest<'_>,
    hints: DiveHints<'_>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<Option<heur::PrimalCandidate>, heur::HeurError> {
    let opts = DiveSuiteOpts {
        shared_model: Some(km),
        root_prop: None,
        hints,
        local_boxes: None,
        defer_completion: false,
        active_slot: 0,
    };
    match run_dive_in_suite(km, st_opt, req, opts, cancel, clock)? {
        verify::completion_stage::RuleOutcome::Candidate(c) => Ok(Some(c)),
        verify::completion_stage::RuleOutcome::PendingSkeletons(_)
        | verify::completion_stage::RuleOutcome::None => Ok(None),
    }
}

pub(crate) fn run_dive_in_suite(
    km: &model::Model,
    st_opt: Option<&structure::Structure>,
    req: DiveRequest<'_>,
    opts: DiveSuiteOpts<'_>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<verify::completion_stage::RuleOutcome, heur::HeurError> {
    run_dive_with_live_lp(km, st_opt, req, opts, None, cancel, clock)
}

pub(crate) fn run_dive_with_live_lp(
    km: &model::Model,
    st_opt: Option<&structure::Structure>,
    req: DiveRequest<'_>,
    opts: DiveSuiteOpts<'_>,
    live_lp: Option<&mut session::LpSession>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<verify::completion_stage::RuleOutcome, heur::HeurError> {
    if clock.is_frame_expired() || clock::CancelToken::any_cancelled(cancel) {
        return Ok(verify::completion_stage::RuleOutcome::None);
    }

    let Some(st) = verify::completion_stage::structure_or_extract(km, st_opt, clock) else {
        return Ok(verify::completion_stage::RuleOutcome::None);
    };
    if km.num_cols() == 0 {
        return Ok(verify::completion_stage::RuleOutcome::None);
    }

    if let Some(live) = live_lp {
        let live_mark = live.mark();
        let live_hold = live.hold();
        let res = session_loop::run_dive_with_session(
            km,
            &st,
            req,
            opts,
            session_loop::DiveLpHandle {
                session: live,
                ownership: session_loop::DiveLpOwnership::Live,
            },
            cancel,
            clock,
        );
        let (undo_res, resume_res) = (live.undo(live_mark), live.resume(&live_hold));
        return res.and_then(|out| undo_res.and(resume_res).map(|()| out).map_err(Into::into));
    }

    let mut owned = match req.lowered {
        Some(lowered) => session::LpSession::from_lowered(Arc::clone(lowered), *req.lp_policy),
        None => session::LpSession::from_kernel_model(km, *req.lp_policy)?,
    };
    session_loop::run_dive_with_session(
        km,
        &st,
        req,
        opts,
        session_loop::DiveLpHandle {
            session: &mut owned,
            ownership: session_loop::DiveLpOwnership::Owned,
        },
        cancel,
        clock,
    )
}

mod branch;
mod session_loop;
mod tail;

pub use self::branch::{DiveArmContext, DiveCandidateState, score_dive_arm};

#[cfg(test)]
mod tests;
