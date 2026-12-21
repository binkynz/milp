//! Solve stop reasons, per-level summaries, deterministic phase metrics, and warm starts.

use super::Solution;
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

    /// Builds a [`WarmStart`] from an existing [`Solution`].
    #[must_use]
    pub fn from_solution(solution: &Solution) -> Self {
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
        let mut values = vec![exact::Rational::ZERO; model.num_vars()];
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
