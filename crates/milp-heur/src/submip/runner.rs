//! Public request, outcome, reach, and delegation trait types for auxiliary sub-MIP execution.

use milp_core::{clock, problem};
use milp_model::kernel::model;
use milp_model::lp_bridge::{basis, direct};
use milp_model::policy;

use super::SubMipSpec;
use crate::{self as heur, sub_presolve};

/// Optional warm-start LP basis hint from the parent relaxation.
#[derive(Clone, Copy)]
pub struct WarmBasisHint<'a> {
    /// Parent simplex basis state.
    pub basis: &'a basis::BasisState,
    /// Optional lowered parent model matching `basis` column/row layout.
    pub parent_lowered: Option<&'a direct::LoweredModel>,
}

/// Node-ordering and branching objective priority for auxiliary sub-MIPs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SubMipSearchMode {
    /// Optimize the sub-MIP objective from the root using pseudocosts and strong branching.
    #[default]
    Optimality,
    /// Prioritize deepest, least-fractional nodes until the first sub-incumbent is found.
    FeasibilityFirst,
}

/// Auxiliary inputs supplied alongside [`SubMipSpec`] when running a sub-MIP.
#[derive(Clone, Copy, Default)]
pub struct SubMipExtraInput<'a> {
    /// Additional slack or distance columns appended after the base model columns.
    pub extra_cols: &'a [problem::column::Column],
    /// Optional parent LP basis hint.
    pub warm_basis: Option<WarmBasisHint<'a>>,
    /// Node selection emphasis (`Optimality` vs `FeasibilityFirst`).
    pub search_mode: SubMipSearchMode,
    /// Optional presolve hook run on the projected sub-problem.
    pub sub_presolver: Option<&'a dyn sub_presolve::SubPresolver>,
    /// Optional sequential inline sub-MIP runner executing the projected sub-problem.
    /// When `None`, [`super::run_submip_with_extras`] returns [`SubMipReach::NotRun`].
    pub sub_solver: Option<&'a dyn SubSolveRunner>,
}

impl<'a> SubMipExtraInput<'a> {
    /// Constructs inputs with optional warm basis, search mode, and presolver hook.
    pub const fn with_presolver(
        warm_basis: Option<WarmBasisHint<'a>>,
        search_mode: SubMipSearchMode,
        sub_presolver: Option<&'a dyn sub_presolve::SubPresolver>,
    ) -> Self {
        Self {
            extra_cols: &[],
            warm_basis,
            search_mode,
            sub_presolver,
            sub_solver: None,
        }
    }

    /// Attaches additional slack or distance columns appended after the base model columns.
    #[must_use]
    pub const fn with_extra_cols(mut self, extra_cols: &'a [problem::column::Column]) -> Self {
        self.extra_cols = extra_cols;
        self
    }

    /// Attaches a sequential inline [`SubSolveRunner`] executing the projected sub-problem.
    #[must_use]
    pub const fn with_sub_solver(mut self, sub_solver: Option<&'a dyn SubSolveRunner>) -> Self {
        self.sub_solver = sub_solver;
        self
    }
}

/// Outcome returned from one auxiliary sub-MIP execution.
#[derive(Clone, Debug, Default)]
pub struct SubMipOutcome {
    /// Best verified candidate in original model coordinates, if any.
    pub candidate: Option<heur::PrimalCandidate>,
    /// Number of LP relaxations solved during the sub-MIP.
    pub lp_solves: u64,
    /// True when pre-LP reduction, presolve, or root-node LP/probing proves the sub-MIP infeasible.
    pub presolve_infeasible: bool,
    /// How far the call got, measured for the scheduler's entry-cost estimate.
    pub reach: SubMipReach,
}

/// Bundled inputs passed to [`SubSolveRunner::solve_submip`].
#[derive(Clone, Copy)]
pub struct SubSolveRequest<'a> {
    /// Original kernel model to project and verify against.
    pub km: &'a model::Model,
    /// Auxiliary sub-MIP specification (fixings, extra rows, override objective, cutoff).
    pub spec: &'a SubMipSpec,
    /// Extra columns, warm basis, search mode, and optional presolver hook.
    pub extras: SubMipExtraInput<'a>,
    /// Active heuristic policy (including `submip_work_cap`).
    pub heur_policy: &'a policy::HeurPolicy,
    /// Active LP bridge policy.
    pub lp_policy: &'a policy::LpBridgePolicy,
}

/// Hook allowing `heur::submip` to delegate bounded auxiliary sub-MIP solving to a sequential
/// inline search runner without introducing a crate dependency cycle.
pub trait SubSolveRunner: Send + Sync {
    /// Solves the auxiliary sub-MIP described by `req` strictly sequentially and inline within
    /// `clock`'s active budget frame.
    fn solve_submip(
        &self,
        req: SubSolveRequest<'_>,
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> Result<SubMipOutcome, heur::HeurError>;
}

/// Progress of one sub-MIP call, in work measured on its frame.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SubMipReach {
    /// Stopped before a sub-root LP for a reason more work would not change.
    #[default]
    NotRun,
    /// Ran out of budget before the sub-root LP finished.
    ExpiredBeforeRoot,
    /// Solved the sub-root LP and searched on from it.
    RootSolved {
        /// Work after the sub-root LP.
        after_root_sub_ticks: u64,
        /// Work from the sub-root LP to the first sub-incumbent, if one was found.
        to_first_leaf_sub_ticks: Option<u64>,
        /// Whether the call stopped on its budget.
        expired: bool,
    },
}

impl SubMipOutcome {
    /// Splits off the candidate, storing the measured reach in `reach`.
    pub fn into_parts(self, reach: &mut SubMipReach) -> Option<heur::PrimalCandidate> {
        *reach = self.reach;
        self.candidate
    }
}
