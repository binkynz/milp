//! Solve outcomes, strongly typed result payloads (`Optimal`, `Feasible`, `Infeasible`,
//! `Unbounded`, `Unknown`), exact [`Solution`], recession [`Ray`], [`WarmStart`], read-only
//! [`Observer`], deterministic [`Stats`], and [`SolveError`].

pub(crate) mod driver;
pub(crate) mod lazy;
pub(crate) mod pure_lp;
pub(crate) mod translate;

use std::fmt;
use std::ops::Index;

use thiserror::Error;

use milp_core::invariant as core_invariant;

use crate::{certificate, exact, exec, model};

/// Final result of a solve, carrying type-safe guarantees tailored to the terminal status.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Outcome {
    /// Optimal primal solution proven exactly alongside tight dual bound matching its objective.
    Optimal(Optimal),
    /// Stopped early with a verified feasible primal solution and exact incumbent objective.
    Feasible(Feasible),
    /// Proven primal infeasible across all bounds, linear rows, indicators, and callbacks.
    Infeasible(Infeasible),
    /// Proven dual infeasible with an exact improving recession ray (and optional base point).
    Unbounded(Unbounded),
    /// Terminated without finding a feasible solution or proving infeasibility/unboundedness.
    Unknown(Unknown),
}

impl Outcome {
    /// Returns the verified primal [`Solution`] if present (`Optimal`, `Feasible`, or
    /// `Unbounded` when a base feasible point is recorded).
    #[must_use]
    pub fn solution(&self) -> Option<&Solution> {
        match self {
            Self::Optimal(opt) => Some(opt.solution()),
            Self::Feasible(feas) => Some(feas.solution()),
            Self::Unbounded(unb) => unb.base_solution(),
            Self::Infeasible(_) | Self::Unknown(_) => None,
        }
    }

    /// Returns the primary objective value (`level 0`) when a primal solution is present.
    #[must_use]
    pub fn objective(&self) -> Option<&exact::Rational> {
        match self {
            Self::Optimal(opt) => Some(opt.objective()),
            Self::Feasible(feas) => Some(feas.objective()),
            Self::Infeasible(_) | Self::Unbounded(_) | Self::Unknown(_) => None,
        }
    }

    /// Returns the best proven dual bound (`level 0`) when established.
    #[must_use]
    pub fn dual_bound(&self) -> Option<&exact::Rational> {
        match self {
            Self::Optimal(opt) => Some(opt.objective()),
            Self::Feasible(feas) => feas.dual_bound(),
            Self::Unknown(unk) => unk.dual_bound(),
            Self::Infeasible(_) | Self::Unbounded(_) => None,
        }
    }

    /// Returns the exact recession ray when [`Outcome::Unbounded`], [`Outcome::Infeasible`] with a
    /// witness ray, or [`Outcome::Unknown`] with an `InfeasibleOrUnbounded` witness ray.
    #[must_use]
    pub fn ray(&self) -> Option<&Ray> {
        match self {
            Self::Unbounded(unb) => unb.ray(),
            Self::Infeasible(inf) => inf.ray(),
            Self::Unknown(unk) => unk.ray(),
            Self::Optimal(_) | Self::Feasible(_) => None,
        }
    }

    /// Returns per-level outcome records in lexicographic priority order.
    #[must_use]
    pub fn levels(&self) -> &[LevelOutcome] {
        match self {
            Self::Optimal(opt) => opt.levels(),
            Self::Feasible(feas) => feas.levels(),
            Self::Infeasible(inf) => inf.levels(),
            Self::Unbounded(unb) => unb.levels(),
            Self::Unknown(unk) => unk.levels(),
        }
    }

    /// Returns deterministic solve metrics and search statistics.
    #[must_use]
    pub const fn stats(&self) -> &Stats {
        match self {
            Self::Optimal(opt) => opt.stats(),
            Self::Feasible(feas) => feas.stats(),
            Self::Infeasible(inf) => inf.stats(),
            Self::Unbounded(unb) => unb.stats(),
            Self::Unknown(unk) => unk.stats(),
        }
    }

    /// Returns attached proof certification details when solved with `solve_certified`.
    #[must_use]
    pub fn certificate(&self) -> Option<&certificate::Certificate> {
        match self {
            Self::Optimal(opt) => opt.certificate(),
            Self::Feasible(feas) => feas.certificate(),
            Self::Infeasible(inf) => inf.certificate(),
            Self::Unbounded(unb) => unb.certificate(),
            Self::Unknown(unk) => unk.certificate(),
        }
    }

    /// Returns `true` iff this outcome is [`Outcome::Optimal`].
    #[must_use]
    pub const fn is_optimal(&self) -> bool {
        matches!(self, Self::Optimal(_))
    }

    /// Returns `true` iff this outcome is [`Outcome::Feasible`].
    #[must_use]
    pub const fn is_feasible(&self) -> bool {
        matches!(self, Self::Feasible(_))
    }

    /// Returns `true` iff this outcome is [`Outcome::Infeasible`].
    #[must_use]
    pub const fn is_infeasible(&self) -> bool {
        matches!(self, Self::Infeasible(_))
    }

    /// Returns `true` iff this outcome is [`Outcome::Unbounded`].
    #[must_use]
    pub const fn is_unbounded(&self) -> bool {
        matches!(self, Self::Unbounded(_))
    }

    /// Returns `true` iff this outcome is [`Outcome::Unknown`].
    #[must_use]
    pub const fn is_unknown(&self) -> bool {
        matches!(self, Self::Unknown(_))
    }

    /// Borrows [`Optimal`] if `self` is [`Outcome::Optimal`].
    #[must_use]
    pub const fn as_optimal(&self) -> Option<&Optimal> {
        match self {
            Self::Optimal(opt) => Some(opt),
            _ => None,
        }
    }

    /// Borrows [`Feasible`] if `self` is [`Outcome::Feasible`].
    #[must_use]
    pub const fn as_feasible(&self) -> Option<&Feasible> {
        match self {
            Self::Feasible(feas) => Some(feas),
            _ => None,
        }
    }

    /// Borrows [`Infeasible`] if `self` is [`Outcome::Infeasible`].
    #[must_use]
    pub const fn as_infeasible(&self) -> Option<&Infeasible> {
        match self {
            Self::Infeasible(inf) => Some(inf),
            _ => None,
        }
    }

    /// Borrows [`Unbounded`] if `self` is [`Outcome::Unbounded`].
    #[must_use]
    pub const fn as_unbounded(&self) -> Option<&Unbounded> {
        match self {
            Self::Unbounded(unb) => Some(unb),
            _ => None,
        }
    }

    /// Borrows [`Unknown`] if `self` is [`Outcome::Unknown`].
    #[must_use]
    pub const fn as_unknown(&self) -> Option<&Unknown> {
        match self {
            Self::Unknown(unk) => Some(unk),
            _ => None,
        }
    }
}

/// Exact verified primal solution vector indexed by [`model::Var`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Solution {
    values: Vec<exact::Rational>,
}

impl Solution {
    pub(crate) fn new(values: Vec<exact::Rational>) -> Self {
        Self { values }
    }

    /// Returns the exact value assigned to `var`, or `None` if `var` does not belong to the model.
    #[must_use]
    pub fn get(&self, var: model::Var) -> Option<&exact::Rational> {
        self.values.get(var.index())
    }

    /// Returns the exact integer value of `var` when it fits in `i128`.
    #[must_use]
    pub fn int_value(&self, var: model::Var) -> Option<i128> {
        self.get(var).and_then(exact::Rational::as_i128)
    }

    /// Returns the dense slice of exact rational values in canonical variable order.
    #[must_use]
    pub fn values(&self) -> &[exact::Rational] {
        &self.values
    }

    /// Iterates over `(Var, &exact::Rational)` in canonical variable index order.
    pub fn iter(&self) -> impl Iterator<Item = (model::Var, &exact::Rational)> + '_ {
        self.values.iter().enumerate().filter_map(|(idx, val)| {
            u32::try_from(idx)
                .ok()
                .map(|slot| (model::Var::from_slot(slot), val))
        })
    }
}

impl Index<model::Var> for Solution {
    type Output = exact::Rational;

    fn index(&self, var: model::Var) -> &Self::Output {
        self.values
            .get(var.index())
            .unwrap_or(&exact::ZERO_RATIONAL)
    }
}

/// Optimal solve payload returned inside [`Outcome::Optimal`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Optimal {
    objectives: Vec<exact::Rational>,
    solution: Solution,
    levels: Vec<LevelOutcome>,
    stats: Stats,
    certificate: Option<certificate::Certificate>,
}

impl Optimal {
    /// Returns the primary objective value (`level 0`).
    #[must_use]
    pub fn objective(&self) -> &exact::Rational {
        self.objectives.first().unwrap_or(&exact::ZERO_RATIONAL)
    }

    /// Returns the exact optimal value vector across all lexicographic objective levels.
    #[must_use]
    pub fn objectives(&self) -> &[exact::Rational] {
        &self.objectives
    }

    /// Borrows the verified exact optimal [`Solution`].
    #[must_use]
    pub const fn solution(&self) -> &Solution {
        &self.solution
    }

    /// Returns the dense optimal value slice in canonical variable order.
    #[must_use]
    pub fn values(&self) -> &[exact::Rational] {
        self.solution.values()
    }

    /// Returns the exact value of `var`, or `None` if `var` is foreign to the model.
    #[must_use]
    pub fn get(&self, var: model::Var) -> Option<&exact::Rational> {
        self.solution.get(var)
    }

    /// Returns per-level lexicographic outcome summaries.
    #[must_use]
    pub fn levels(&self) -> &[LevelOutcome] {
        &self.levels
    }

    /// Returns deterministic solve statistics.
    #[must_use]
    pub const fn stats(&self) -> &Stats {
        &self.stats
    }

    /// Returns optional VIPR proof certificate details when solved via `solve_certified`.
    #[must_use]
    pub const fn certificate(&self) -> Option<&certificate::Certificate> {
        self.certificate.as_ref()
    }
}

impl Index<model::Var> for Optimal {
    type Output = exact::Rational;

    fn index(&self, var: model::Var) -> &Self::Output {
        self.solution.get(var).unwrap_or(&exact::ZERO_RATIONAL)
    }
}

/// Feasible incumbent payload returned inside [`Outcome::Feasible`].
///
/// Guaranteed to always carry a verified [`Solution`] and exact objective value.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Feasible {
    reason: StopReason,
    objectives: Vec<exact::Rational>,
    dual_bound: Option<exact::Rational>,
    solution: Solution,
    levels: Vec<LevelOutcome>,
    stats: Stats,
    certificate: Option<certificate::Certificate>,
}

impl Feasible {
    /// Returns the deterministic stop reason that halted search before optimality proof.
    #[must_use]
    pub const fn reason(&self) -> StopReason {
        self.reason
    }

    /// Returns the primary objective value (`level 0`) of the verified incumbent.
    #[must_use]
    pub fn objective(&self) -> &exact::Rational {
        self.objectives.first().unwrap_or(&exact::ZERO_RATIONAL)
    }

    /// Returns incumbent objective values across all lexicographic priority levels.
    #[must_use]
    pub fn objectives(&self) -> &[exact::Rational] {
        &self.objectives
    }

    /// Returns the tightest proven dual bound at level 0, if established.
    #[must_use]
    pub const fn dual_bound(&self) -> Option<&exact::Rational> {
        self.dual_bound.as_ref()
    }

    /// Computes the exact absolute primal-dual optimality gap `|incumbent - dual_bound|`, or
    /// `None` if no finite dual bound was established.
    #[must_use]
    pub fn gap(&self) -> Option<exact::Rational> {
        let dual = self.dual_bound.as_ref()?;
        let diff = self.objective() - dual;

        Some(diff.abs())
    }

    /// Borrows the verified exact feasible [`Solution`].
    #[must_use]
    pub const fn solution(&self) -> &Solution {
        &self.solution
    }

    /// Returns the dense incumbent variable values in canonical variable order.
    #[must_use]
    pub fn values(&self) -> &[exact::Rational] {
        self.solution.values()
    }

    /// Returns the exact value of `var`, or `None` if `var` is foreign to the model.
    #[must_use]
    pub fn get(&self, var: model::Var) -> Option<&exact::Rational> {
        self.solution.get(var)
    }

    /// Returns per-level lexicographic outcome summaries.
    #[must_use]
    pub fn levels(&self) -> &[LevelOutcome] {
        &self.levels
    }

    /// Returns deterministic solve statistics.
    #[must_use]
    pub const fn stats(&self) -> &Stats {
        &self.stats
    }

    /// Returns optional proof certificate details when solved via `solve_certified`.
    #[must_use]
    pub const fn certificate(&self) -> Option<&certificate::Certificate> {
        self.certificate.as_ref()
    }
}

impl Index<model::Var> for Feasible {
    type Output = exact::Rational;

    fn index(&self, var: model::Var) -> &Self::Output {
        self.solution.get(var).unwrap_or(&exact::ZERO_RATIONAL)
    }
}

/// Proof-of-infeasibility payload returned inside [`Outcome::Infeasible`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Infeasible {
    level: Option<model::LevelId>,
    ray: Option<Ray>,
    levels: Vec<LevelOutcome>,
    stats: Stats,
    certificate: Option<certificate::Certificate>,
}

impl Infeasible {
    /// Returns the objective level where infeasibility was proven (taking held levels into account).
    #[must_use]
    pub const fn level(&self) -> Option<model::LevelId> {
        self.level
    }

    /// Returns an attached exact witness ray if available.
    #[must_use]
    pub const fn ray(&self) -> Option<&Ray> {
        self.ray.as_ref()
    }

    /// Returns per-level outcome summaries.
    #[must_use]
    pub fn levels(&self) -> &[LevelOutcome] {
        &self.levels
    }

    /// Returns deterministic solve statistics.
    #[must_use]
    pub const fn stats(&self) -> &Stats {
        &self.stats
    }

    /// Returns optional proof certificate details when solved via `solve_certified`.
    #[must_use]
    pub const fn certificate(&self) -> Option<&certificate::Certificate> {
        self.certificate.as_ref()
    }
}

/// Unboundedness payload returned inside [`Outcome::Unbounded`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Unbounded {
    level: Option<model::LevelId>,
    ray: Option<Ray>,
    base_solution: Option<Solution>,
    levels: Vec<LevelOutcome>,
    stats: Stats,
    certificate: Option<certificate::Certificate>,
}

impl Unbounded {
    /// Returns the objective level proven unbounded.
    #[must_use]
    pub const fn level(&self) -> Option<model::LevelId> {
        self.level
    }

    /// Returns the exact integer recession ray in original variable coordinates, when extracted.
    #[must_use]
    pub const fn ray(&self) -> Option<&Ray> {
        self.ray.as_ref()
    }

    /// Returns a feasible base point along which stepping along [`Unbounded::ray`] improves the
    /// objective indefinitely, if recorded.
    #[must_use]
    pub const fn base_solution(&self) -> Option<&Solution> {
        self.base_solution.as_ref()
    }

    /// Returns per-level outcome summaries.
    #[must_use]
    pub fn levels(&self) -> &[LevelOutcome] {
        &self.levels
    }

    /// Returns deterministic solve statistics.
    #[must_use]
    pub const fn stats(&self) -> &Stats {
        &self.stats
    }

    /// Returns optional proof certificate details when solved via `solve_certified`.
    #[must_use]
    pub const fn certificate(&self) -> Option<&certificate::Certificate> {
        self.certificate.as_ref()
    }
}

/// Unsettled/stopped payload returned inside [`Outcome::Unknown`] without any feasible solution.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Unknown {
    reason: StopReason,
    dual_bound: Option<exact::Rational>,
    ray: Option<Ray>,
    levels: Vec<LevelOutcome>,
    stats: Stats,
    certificate: Option<certificate::Certificate>,
}

impl Unknown {
    /// Returns the exact reason the solve stopped without a feasible point or terminal proof.
    #[must_use]
    pub const fn reason(&self) -> StopReason {
        self.reason
    }

    /// Returns `true` if dual analysis showed no finite optimum exists (either infeasible or unbounded).
    #[must_use]
    pub const fn is_infeasible_or_unbounded(&self) -> bool {
        matches!(self.reason, StopReason::InfeasibleOrUnbounded)
    }

    /// Returns the tightest proven dual bound at level 0, if established before stopping.
    #[must_use]
    pub const fn dual_bound(&self) -> Option<&exact::Rational> {
        self.dual_bound.as_ref()
    }

    /// Returns an exact recession ray if the solve terminated as `InfeasibleOrUnbounded`.
    #[must_use]
    pub const fn ray(&self) -> Option<&Ray> {
        self.ray.as_ref()
    }

    /// Returns per-level outcome summaries.
    #[must_use]
    pub fn levels(&self) -> &[LevelOutcome] {
        &self.levels
    }

    /// Returns deterministic solve statistics.
    #[must_use]
    pub const fn stats(&self) -> &Stats {
        &self.stats
    }

    /// Returns optional proof certificate details when solved via `solve_certified`.
    #[must_use]
    pub const fn certificate(&self) -> Option<&certificate::Certificate> {
        self.certificate.as_ref()
    }
}

/// Exact integer recession ray proving unboundedness on an objective level.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ray {
    level: model::LevelId,
    entries: Vec<(model::Var, i128)>,
}

impl Ray {
    pub(crate) fn new(level: model::LevelId, entries: Vec<(model::Var, i128)>) -> Self {
        Self { level, entries }
    }

    /// Objective level along which this ray strictly improves.
    #[must_use]
    pub const fn level(&self) -> model::LevelId {
        self.level
    }

    /// Non-zero `(Var, direction)` entries in ascending variable order.
    #[must_use]
    pub fn entries(&self) -> &[(model::Var, i128)] {
        &self.entries
    }

    /// Returns the step direction of `var` (`0` if stationary along this ray).
    #[must_use]
    pub fn step(&self, var: model::Var) -> i128 {
        self.entries
            .binary_search_by_key(&var, |(v, _)| *v)
            .ok()
            .and_then(|idx| self.entries.get(idx).map(|(_, s)| *s))
            .unwrap_or(0)
    }
}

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
    /// Cooperative [`exec::CancelToken`] signaled cancellation.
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

/// Result summary for one priority level within [`Outcome`].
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

/// Per-phase deterministic work-unit breakdown reported on [`Stats::phases`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PhaseWork {
    /// Initial presolve reductions, probing, and structural analysis.
    pub presolve: u64,
    /// Root relaxation LP solving and held-row switching.
    pub root_lp: u64,
    /// Root cutting-plane separation, selection, and bound fixing.
    pub root_cuts: u64,
    /// Root-stage primal heuristics, pre-LP race, and feasibility pump.
    pub root_heuristics: u64,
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
    /// Deterministic work units spent inside heuristic LP solves.
    pub heur_lp_work_units: u64,
    /// Deterministic work units spent inside root and tree relaxation LP solves.
    pub node_lp_work_units: u64,
}

/// Aggregate deterministic search metrics reported on every [`Outcome`].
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
    /// Estimated progress of the latest branch-and-bound tree, in parts per million: its work
    /// so far over its forecast total work, exactly `1_000_000` only once the tree closed (`0`
    /// when no tree was searched).
    pub tree_progress_ppm: u32,
    /// Estimated work units the latest tree still needs, forecast from its tree weight, sum of
    /// subtree gaps, and leaf frequency; `None` until the tree has measured work.
    pub tree_remaining_work_units: Option<u64>,
    /// Attribution of the first verified incumbent of the solve, if any.
    pub first_incumbent: Option<IncumbentAttribution>,
    /// Attribution of the final reported incumbent of the solve, if any.
    pub final_incumbent: Option<IncumbentAttribution>,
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

/// High-level search phase reported via [`ProgressEvent::StageEntered`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DriverStage {
    /// Presolve reduction and structural analysis.
    Presolve,
    /// Fast pre-LP implied bound propagation gate.
    BeforeLpGate,
    /// Coordinated root relaxation and cutting-plane passes.
    ParRoot,
    /// Barrier-synchronous branch-and-bound tree search.
    EpochTreeSearch,
    /// Solution polishing stage.
    Polish,
    /// Lexicographic hold installation between priority levels.
    LexHoldTransition,
}

/// Coarse deterministic search event delivered to [`Observer`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProgressEvent {
    /// Entered solver `stage` while optimizing `level`.
    StageEntered {
        /// Active solver stage.
        stage: DriverStage,
        /// Active lexicographic level.
        level: model::LevelId,
    },
    /// Accepted an improving verified incumbent on `level` in original units and sense.
    IncumbentAccepted {
        /// Priority level evaluated.
        level: model::LevelId,
        /// Exact objective value in original model coordinates.
        objective: exact::Rational,
        /// Cumulative deterministic work units spent when the incumbent was accepted.
        work_units: u64,
    },
    /// Improved the dual bound of `level` outside an epoch commit (root LP, root cut rounds, root
    /// proofs, root restarts). Bounds of a level strictly improve across this event and
    /// [`ProgressEvent::EpochCommitted`].
    DualBoundImproved {
        /// Priority level the bound applies to.
        level: model::LevelId,
        /// Exact dual bound in original model coordinates.
        dual_bound: exact::Rational,
        /// Cumulative deterministic work units spent when the bound was established.
        work_units: u64,
    },
    /// Committed one parallel or sequential tree barrier epoch.
    EpochCommitted {
        /// Priority level the epoch ran on.
        level: model::LevelId,
        /// One-based epoch ordinal.
        epoch: u64,
        /// Total nodes explored so far.
        nodes_explored: u64,
        /// Tightest exact dual bound established so far in original model coordinates, if any.
        dual_bound: Option<exact::Rational>,
        /// Cumulative deterministic work units spent at the commit.
        work_units: u64,
        /// Estimated tree progress after the commit, in parts per million (see
        /// [`Stats::tree_progress_ppm`]).
        tree_progress_ppm: u32,
        /// Estimated work units the tree still needs after the commit (see
        /// [`Stats::tree_remaining_work_units`]).
        tree_remaining_work_units: Option<u64>,
    },
    /// Completed a lexicographic objective level.
    LevelSettled {
        /// Completed level summary.
        outcome: LevelOutcome,
    },
}

/// Read-only observer receiving deterministic [`ProgressEvent`] updates during a solve.
pub trait Observer {
    /// Invoked whenever a coarse search milestone occurs.
    fn on_event(&mut self, event: &ProgressEvent);
}

/// Convenience [`Observer`] forwarding progress events to a caller closure.
pub struct FnObserver<F> {
    handler: F,
}

impl<F: FnMut(&ProgressEvent)> FnObserver<F> {
    /// Wraps closure `handler` as a [`Observer`].
    #[must_use]
    pub const fn new(handler: F) -> Self {
        Self { handler }
    }
}

impl<F: FnMut(&ProgressEvent)> Observer for FnObserver<F> {
    fn on_event(&mut self, event: &ProgressEvent) {
        (self.handler)(event);
    }
}

/// Structural invariant error detail attached to [`SolveError::Invariant`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InvariantError {
    at: &'static str,
}

impl InvariantError {
    pub(crate) fn from_core(err: core_invariant::Error) -> Self {
        Self { at: err.at() }
    }

    /// Returns the internal component tag where the invariant fault occurred.
    #[must_use]
    pub const fn at(self) -> &'static str {
        self.at
    }
}

impl fmt::Display for InvariantError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "solver internal invariant fault at {}", self.at)
    }
}

impl std::error::Error for InvariantError {}

/// Errors returned if a solve request cannot execute cleanly or encounters invalid inputs.
#[non_exhaustive]
#[derive(Debug, Error)]
pub enum SolveError {
    /// Option validation failed or option combination is incompatible with the model.
    #[error("invalid solver options: {detail}")]
    InvalidOptions {
        /// Plain explanation.
        detail: String,
    },
    /// An override entry named a [`model::LevelId`] that does not exist on the [`model::BuiltModel`].
    #[error("level override targets unknown objective level {}", .0.index())]
    UnknownLevel(model::LevelId),
    /// A warm-start vector length did not match [`model::BuiltModel::num_vars`].
    #[error("warm start length {actual} does not match model variable count {expected}")]
    InvalidWarmStart {
        /// Expected variable count.
        expected: usize,
        /// Supplied vector length.
        actual: usize,
    },
    /// A lazy callback returned an empty cut, non-violating cut from `check`, out-of-scope
    /// variable, or overflowing coefficient.
    #[error("lazy callback emitted invalid cut: {reason}")]
    InvalidLazyCut {
        /// Failure detail.
        reason: String,
    },
    /// Certified solving failed because the model contains lazy callbacks or unrepresentable
    /// scaling for standalone proof logging.
    #[error("certified solving unsupported for this model: {reason}")]
    UnsupportedForCertification {
        /// Reason certification is unsupported.
        reason: &'static str,
    },
    /// Parallel worker pool or barrier execution failed.
    #[error("execution backend failure: {0}")]
    Execution(#[from] exec::ExecError),
    /// Unrecoverable internal solver invariant fault.
    #[error(transparent)]
    Invariant(InvariantError),
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU64;

    use crate::{exact, model, options, outcome};

    #[test]
    #[expect(clippy::indexing_slicing, reason = "verifies Index<Var> API")]
    fn outcome_variants_and_observer_behave_cleanly() {
        let mut m = model::Model::new();
        let x = m.bin_var().expect("x");
        let y = m.bin_var().expect("y");
        m.constrain((x + y).le(1)).expect("c1");
        m.maximize(3 * x + 2 * y).expect("obj");
        let built = m.build().expect("builds");

        let mut events = 0_usize;
        let mut obs = outcome::FnObserver::new(|_| events = events.saturating_add(1));
        let ws = outcome::WarmStart::from_assignments(&built, [(y, 1)]).expect("ws");
        let out = built
            .solve_with(&options::Options::default(), &[ws], None, Some(&mut obs))
            .expect("solves");
        assert!(events >= 1);
        let outcome::Outcome::Optimal(opt) = out else {
            panic!("expected Optimal");
        };
        assert_eq!(opt.objective(), &exact::Rational::from(3));
        assert_eq!(opt[x], exact::Rational::ONE);

        let mut inf_m = model::Model::new();
        let b = inf_m.bin_var().expect("b");
        inf_m.constrain(b.le(0)).expect("c1");
        inf_m.constrain(b.ge(1)).expect("c2");
        inf_m.minimize(b).expect("obj");
        let inf_out = inf_m
            .build()
            .expect("builds")
            .solve(&options::Options::default())
            .expect("solves");
        assert!(inf_out.is_infeasible());

        let mut unb_m = model::Model::new();
        let r = unb_m.real_var(0.0..).expect("r");
        unb_m.maximize(r).expect("obj");
        let unb_out = unb_m
            .build()
            .expect("builds")
            .solve(&options::Options::default())
            .expect("solves");
        assert!(unb_out.is_unbounded());
        assert!(unb_out.ray().is_some());

        let budget_opts = options::Options::new()
            .with_limits(options::Limits::nodes(NonZeroU64::new(1).expect("1")));
        let _ = built.solve(&budget_opts).expect("node-limited solve runs");
    }
}
