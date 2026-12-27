//! Solve stop reasons, per-level summaries, deterministic phase metrics, and warm starts.

use crate::{exact, model};

/// Reason a solve halted or stopped early.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StopReason {
    /// Solve finished normally.
    Completed,
    /// Deterministic work budget reached.
    WorkLimit,
    /// Branch-and-bound node cap reached.
    NodeLimit,
    /// Incumbent solution limit reached.
    SolutionLimit,
    /// Wall-clock [`crate::options::TimeLimit`] fired.
    TimeLimit,
    /// Soft [`crate::options::ByteLimit`] tree memory cap reached.
    MemoryLimit,
    /// Cooperative [`crate::exec::CancelToken`] signaled cancellation.
    Cancelled,
    /// Dual analysis established that no finite optimum exists (either infeasible or unbounded)
    /// without a feasible primal point to disambiguate.
    InfeasibleOrUnbounded,
    /// An internal check halted progression cleanly without an invalid claim.
    Aborted,
}

/// Status of an individual lexicographic priority level.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LevelStatus {
    /// Level solved to proven optimality.
    Optimal,
    /// Level proved primal infeasible.
    Infeasible,
    /// Level proved unbounded.
    Unbounded,
    /// Level stopped early with a feasible incumbent.
    Feasible,
    /// Level stopped early without an incumbent, or ended `InfeasibleOrUnbounded`.
    Unknown,
}

/// Hold enforcement summary recorded after completing one lexicographic level.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LevelHold {
    /// No hold installed.
    None,
    /// Downstream levels are constrained by `bound` on this level's objective.
    Enforced(exact::Rational),
    /// Level ended unsettled and downstream hold enforcement was dropped per policy.
    DroppedUnsettled,
}

/// Result summary for one priority level within [`super::Outcome`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LevelOutcome {
    /// Lexicographic priority level identifier.
    pub level: model::LevelId,
    /// Terminal or stopped status of this level.
    pub status: LevelStatus,
    /// Exact primal objective in original units and sense, if an incumbent holds.
    pub objective: Option<exact::Rational>,
    /// Exact dual bound in original units and sense, if established.
    pub dual_bound: Option<exact::Rational>,
    /// Downstream lexicographic hold status.
    pub hold: LevelHold,
    /// Branch-and-bound nodes explored on this level.
    pub nodes: u64,
    /// Deterministic solver work units expended on this level (`1` work unit = `1,024` sub-ticks).
    pub work_units: u64,
}

/// Deterministic attribution of one verified incumbent: what produced it, in which search
/// stage, and at what cumulative deterministic work.
///
/// Pure telemetry copied from counters the solver already maintains; reading it never changes
/// the search path, work, or result.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct IncumbentAttribution {
    /// Producer label: `node_lp` (integral relaxation), `start` (warm start or carried point),
    /// `caller`, or the snake-case heuristic rule name (for example `feasibility_jump`,
    /// `dive_guided`, `rins`, `polish`).
    pub source: &'static str,
    /// Search stage label: `pre_lp`, `root_lp`, `root_cuts`, `root_heuristics`, `tree`, or
    /// `sub_mip`.
    pub stage: &'static str,
    /// Cumulative deterministic solve work units when the incumbent was verified.
    pub work_units: u64,
    /// Search node sequence when the incumbent was verified.
    pub node: u64,
}

/// Caller-supplied exact variable assignment seeded into search for feasibility checking.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WarmStart {
    values: Vec<exact::Rational>,
}

impl WarmStart {
    /// Wraps a dense exact rational vector in canonical variable order.
    #[must_use]
    pub fn from_vec(values: Vec<exact::Rational>) -> Self {
        Self { values }
    }

    /// Builds a [`WarmStart`] from an existing [`super::Solution`].
    #[must_use]
    pub fn from_solution(solution: &super::Solution) -> Self {
        Self {
            values: solution.values().to_vec(),
        }
    }

    /// Builds a [`WarmStart`] for `model` from `(Var, coeff)` assignments (omitted variables
    /// default to `0`).
    pub fn from_assignments(
        model: &model::BuiltModel,
        assignments: impl IntoIterator<Item = (model::Var, impl model::IntoCoeff)>,
    ) -> Result<Self, model::BuildError> {
        let num_orig = model.core_problem().rescale().map_or_else(
            || model.num_vars(),
            milp_core::scale::Rescale::num_original_columns,
        );
        let mut values = vec![exact::Rational::ZERO; num_orig];
        for (var, coeff) in assignments {
            let Some(slot) = values.get_mut(var.index()) else {
                return Err(model::BuildError::UnknownVar(var));
            };
            *slot = coeff.into_rational_coeff()?;
        }

        Ok(Self { values })
    }

    /// Returns the dense slice of warm-start variable values.
    #[must_use]
    pub fn values(&self) -> &[exact::Rational] {
        &self.values
    }
}

/// Root-stage deterministic work-unit breakdown reported on [`PhaseWork::root`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RootPhaseWork {
    /// Initial presolve reductions, probing, and structural analysis.
    pub presolve: u64,
    /// Root relaxation LP solving and held-row switching.
    pub root_lp: u64,
    /// Root cutting-plane separation, selection, and bound fixing.
    pub root_cuts: u64,
    /// Root-stage primal heuristics, pre-LP race, and feasibility pump.
    pub root_heuristics: u64,
}

/// Search-tree deterministic work-unit breakdown reported on [`PhaseWork::tree`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TreePhaseWork {
    /// Search-tree node LP relaxations and settlement solves.
    pub node_lp: u64,
    /// Strong-branching probes, pseudocost scoring, and candidate selection.
    pub strong_branching: u64,
    /// Tree-node cutting-plane separation and pool maintenance.
    pub tree_cuts: u64,
    /// Domain, symmetry, and conflict clause propagation.
    pub propagation_conflict: u64,
    /// Tree-stage primal heuristics.
    pub tree_heuristics: u64,
    /// Inline large-neighborhood search and polishing sub-MIP solves.
    pub sub_mip: u64,
    /// Search-tree restarts, delta sync, and lexicographic handoffs.
    pub restart_lex_handoff: u64,
    /// Worker work outside every other phase (path rewinds, basis captures, clause merges).
    pub node_overhead: u64,
}

/// LP work-unit attribution split between heuristics and relaxations reported on [`PhaseWork::lp`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LpWorkBreakdown {
    /// Deterministic work units spent inside heuristic LP solves.
    pub heur_lp_work_units: u64,
    /// Deterministic work units spent inside root and tree relaxation LP solves.
    pub node_lp_work_units: u64,
}

/// Per-phase deterministic work-unit breakdown reported on [`Stats::phases`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PhaseWork {
    /// Root-stage phase work-unit totals.
    pub root: RootPhaseWork,
    /// Search-tree phase work-unit totals.
    pub tree: TreePhaseWork,
    /// LP work-unit attribution split between heuristics and relaxations.
    pub lp: LpWorkBreakdown,
}

/// Estimated progress of the latest branch-and-bound tree reported on [`Stats::tree`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TreeProgress {
    /// Estimated progress of the latest branch-and-bound tree, in parts per million: its work
    /// so far over its forecast total work, exactly `1_000_000` only once the tree closed (`0`
    /// when no tree was searched).
    pub ppm: u32,
    /// Estimated work units the latest tree still needs, forecast from its tree weight, sum of
    /// subtree gaps, and leaf frequency; `None` until the tree has measured work.
    pub remaining_work_units: Option<u64>,
}

/// First and final incumbent attributions reported on [`Stats::incumbents`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IncumbentSummary {
    /// Attribution of the first verified incumbent of the solve, if any.
    pub first: Option<IncumbentAttribution>,
    /// Attribution of the final reported incumbent of the solve, if any.
    pub final_incumbent: Option<IncumbentAttribution>,
}

/// Aggregate deterministic search metrics reported on every [`super::Outcome`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    /// Total branch-and-bound nodes processed across levels.
    pub nodes: u64,
    /// Total dual simplex LP solves executed.
    pub lp_solves: u64,
    /// Total dual simplex pivots performed.
    pub simplex_pivots: u64,
    /// Total cutting planes applied.
    pub cuts_applied: u64,
    /// Total conflict clauses learned.
    pub clauses_learned: u64,
    /// Total domain tightenings propagated outside branching decisions.
    pub tightenings: u64,
    /// Total global search restarts performed.
    pub restarts: u64,
    /// Total deterministic work units expended (`1` work unit = `1,024` sub-ticks;
    /// `1,024` work units = `1` coarse tick).
    pub work_units: u64,
    /// Per-phase deterministic work-unit breakdown across all 12 canonical search phases.
    pub phases: PhaseWork,
    /// Estimated progress and remaining-work forecast for the latest branch-and-bound tree.
    pub tree: TreeProgress,
    /// Attribution of the first and final verified incumbents of the solve, if any.
    pub incumbents: IncumbentSummary,
}
