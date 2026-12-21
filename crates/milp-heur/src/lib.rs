//! Primal heuristics, unified ROI scheduling, feasibility pump, and LNS
//! sub-MIP interfaces.
//!
//! Tracks per-rule work, EMA return on investment, exponential miss backoff,
//! and live-node diving adaptation via [`scheduler::HeurScheduler`] under
//! [`milp_model::policy::HeurPolicy`].
//!
//! # References
//!
//! - Timo Berthold (2006). Primal Heuristics for Mixed Integer Programs.
//!   Diploma thesis, Technische Universitat Berlin.
//! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis,
//!   Technische Universitat Berlin.
//! - Emilie Danna, Edward Rothberg, and Claude Le Pape (2005). Exploring
//!   relaxation induced neighborhoods to improve MIP solutions. Mathematical
//!   Programming 102(1):71-90.

pub(crate) mod account;
pub mod adapter;
pub(crate) mod adapter_budget;
pub(crate) mod dep_graph;
pub mod dive;
mod dive_hints;
pub(crate) mod interval_sweep;
pub(crate) mod lock_fixing;
pub mod manager;
pub(crate) mod neighborhood;
mod neighborhood_util;
pub mod polish;
pub mod pool;
pub(crate) mod pump;
pub(crate) mod pump_lp;
pub(crate) mod rapid_clique;
pub mod rounding;
pub(crate) mod row_eval;
pub mod scheduler;
pub(crate) mod set_cover;
pub(crate) mod shift;
pub mod sub_presolve;
pub mod submip;
pub mod suite;
mod suite_dispatch;
mod suite_pre_lp;
pub mod verify;
pub(crate) mod walk_sat;

use thiserror::Error;

use milp_core::{clock, invariant, space};
use milp_exact::number;
use milp_model::ablation;
use milp_model::kernel::{self, enum_table};
use milp_model::lp_bridge;
use milp_model::policy;

/// Errors returned by primal heuristics and exact verification gates.
#[non_exhaustive]
#[derive(Debug, Error)]
pub enum HeurError {
    /// Heuristic policy validation failed.
    #[error(transparent)]
    InvalidPolicy(#[from] policy::PolicyError),
    /// Exact candidate verification failed.
    #[error(transparent)]
    Verify(#[from] lp_bridge::verify::VerifyError),
    /// Incremental LP bridge session operation failed.
    #[error(transparent)]
    LpSession(#[from] lp_bridge::session::SessionError),
    /// Direct auxiliary LP bridge operation failed.
    #[error(transparent)]
    LpDirect(#[from] lp_bridge::direct::DirectError),
    /// Kernel model lookup or bound update failed.
    #[error(transparent)]
    Model(#[from] kernel::model::ModelError),
    /// Deterministic budget, memory, cancellation, or fault stop signaled mid-run.
    #[error("primal heuristic stopped: {reason:?}")]
    Stopped {
        /// Deterministic termination reason.
        reason: clock::StopReason,
    },
    /// Structural solver invariant violation.
    #[error(transparent)]
    Invariant(#[from] invariant::Error),
}

/// Solver lifecycle phase invoking primal heuristics.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ExecutionStage {
    /// Prior to solving the initial root LP relaxation.
    PreLp,
    /// Root node cutting-plane and diving loop (`Node 0`).
    Root,
    /// General branch-and-bound tree node exploration.
    Tree,
    /// Bounded end-of-search solution polishing pass.
    Polish,
}

use milp_model::kernel::dive::DiveArm;

/// Canonical solver primal heuristic rule family.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RuleFamily {
    /// Lock- and activity-guided LP solution rounding.
    Rounding,
    /// Multi-order lock/cost propagation fixing.
    LockFixing,
    /// Sparse multi-start shift-and-propagate constructor.
    Shift,
    /// Sparse binary implication and clique DAG constructor.
    DepGraph,
    /// Sparse partition/cover/packing implication DFS.
    RapidClique,
    /// Exact 1-opt coordinate interval sweep.
    IntervalSweep,
    /// Balas-Carrera Lagrangian set-covering surrogate heuristic.
    SetCover,
    /// Weighted-violation feasibility WalkSAT jump search.
    FeasibilityJump,
    /// Objective-aware cutoff WalkSAT jump search.
    CutoffJump,
    /// Two-stage linear feasibility pump.
    FeasibilityPump,
    /// Eight-arm LP-guided diving rule.
    Dive(DiveArm),
    /// Relaxation-enforced neighborhood search prior to incumbents.
    Rens,
    /// Relaxation-induced neighborhood search.
    Rins,
    /// Multi-incumbent crossover neighborhood search.
    Crossover,
    /// Distance-induced neighborhood search.
    Dins,
    /// Asymmetric Hamming local branching.
    LocalBranching,
    /// Proximity search minimizing Hamming distance subject to cutoff.
    Proximity,
    /// End-of-search bounded solution polishing sub-MIP.
    Polish,
}

impl RuleFamily {
    /// Total number of concrete primal heuristic rules.
    pub const COUNT: usize = 25;

    /// Canonical array of all 25 concrete heuristic rules indexed by [`Self::index`].
    pub const ALL: [Self; Self::COUNT] = [
        Self::Rounding,
        Self::LockFixing,
        Self::Shift,
        Self::DepGraph,
        Self::RapidClique,
        Self::IntervalSweep,
        Self::SetCover,
        Self::FeasibilityJump,
        Self::CutoffJump,
        Self::FeasibilityPump,
        Self::Dive(DiveArm::Fractional),
        Self::Dive(DiveArm::Coefficient),
        Self::Dive(DiveArm::VectorLength),
        Self::Dive(DiveArm::Linesearch),
        Self::Dive(DiveArm::Guided),
        Self::Dive(DiveArm::BasisRoom),
        Self::Dive(DiveArm::Conflict),
        Self::Dive(DiveArm::Pseudocost),
        Self::Rens,
        Self::Rins,
        Self::Crossover,
        Self::Dins,
        Self::LocalBranching,
        Self::Proximity,
        Self::Polish,
    ];

    /// Canonical dense `0..Self::COUNT` index matching [`Self::ALL`].
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::Rounding => 0,
            Self::LockFixing => 1,
            Self::Shift => 2,
            Self::DepGraph => 3,
            Self::RapidClique => 4,
            Self::IntervalSweep => 5,
            Self::SetCover => 6,
            Self::FeasibilityJump => 7,
            Self::CutoffJump => 8,
            Self::FeasibilityPump => 9,
            Self::Dive(arm) => 10 + arm.index(),
            Self::Rens => 18,
            Self::Rins => 19,
            Self::Crossover => 20,
            Self::Dins => 21,
            Self::LocalBranching => 22,
            Self::Proximity => 23,
            Self::Polish => 24,
        }
    }

    /// Stable snake-case rule identifier for diagnostics and telemetry.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Rounding => "rounding",
            Self::LockFixing => "lock_fixing",
            Self::Shift => "shift",
            Self::DepGraph => "dep_graph",
            Self::RapidClique => "rapid_clique",
            Self::IntervalSweep => "interval_sweep",
            Self::SetCover => "set_cover",
            Self::FeasibilityJump => "feasibility_jump",
            Self::CutoffJump => "cutoff_jump",
            Self::FeasibilityPump => "feasibility_pump",
            Self::Dive(arm) => arm.name(),
            Self::Rens => "rens",
            Self::Rins => "rins",
            Self::Crossover => "crossover",
            Self::Dins => "dins",
            Self::LocalBranching => "local_branching",
            Self::Proximity => "proximity",
            Self::Polish => "polish",
        }
    }

    /// Maps this rule uniformly to its [`CandidateSource`].
    #[must_use]
    pub const fn source(self) -> CandidateSource {
        match self {
            Self::Rounding
            | Self::LockFixing
            | Self::Shift
            | Self::DepGraph
            | Self::RapidClique
            | Self::IntervalSweep
            | Self::SetCover
            | Self::FeasibilityJump
            | Self::CutoffJump => CandidateSource::Rounding,
            Self::FeasibilityPump => CandidateSource::FeasibilityPump,
            Self::Dive(_) => CandidateSource::Diving,
            Self::Rens => CandidateSource::Rens,
            Self::Rins => CandidateSource::Rins,
            Self::Crossover => CandidateSource::Crossover,
            Self::Dins => CandidateSource::Dins,
            Self::LocalBranching | Self::Proximity => CandidateSource::LocalBranching,
            Self::Polish => CandidateSource::Polish,
        }
    }

    /// Maps every LNS family uniformly to [`LnsClass::Lns`].
    #[must_use]
    pub const fn lns_class(self) -> LnsClass {
        match self {
            Self::Rens
            | Self::Rins
            | Self::Crossover
            | Self::Dins
            | Self::LocalBranching
            | Self::Proximity
            | Self::Polish => LnsClass::Lns,
            Self::Rounding
            | Self::LockFixing
            | Self::Shift
            | Self::DepGraph
            | Self::RapidClique
            | Self::IntervalSweep
            | Self::SetCover
            | Self::FeasibilityJump
            | Self::CutoffJump
            | Self::FeasibilityPump
            | Self::Dive(_) => LnsClass::Standard,
        }
    }

    /// Converts this heuristic rule to its canonical [`ablation::HeurRuleId`].
    #[must_use]
    pub const fn to_ablation_id(self) -> ablation::HeurRuleId {
        match self {
            Self::Rounding => ablation::HeurRuleId::Rounding,
            Self::LockFixing => ablation::HeurRuleId::LockFixing,
            Self::Shift => ablation::HeurRuleId::Shift,
            Self::DepGraph => ablation::HeurRuleId::DepGraph,
            Self::RapidClique => ablation::HeurRuleId::RapidClique,
            Self::IntervalSweep => ablation::HeurRuleId::IntervalSweep,
            Self::SetCover => ablation::HeurRuleId::SetCover,
            Self::FeasibilityJump => ablation::HeurRuleId::FeasibilityJump,
            Self::CutoffJump => ablation::HeurRuleId::CutoffJump,
            Self::FeasibilityPump => ablation::HeurRuleId::FeasibilityPump,
            Self::Dive(arm) => ablation::HeurRuleId::Dive(arm),
            Self::Rens => ablation::HeurRuleId::Rens,
            Self::Rins => ablation::HeurRuleId::Rins,
            Self::Crossover => ablation::HeurRuleId::Crossover,
            Self::Dins => ablation::HeurRuleId::Dins,
            Self::LocalBranching => ablation::HeurRuleId::LocalBranching,
            Self::Proximity => ablation::HeurRuleId::Proximity,
            Self::Polish => ablation::HeurRuleId::Polish,
        }
    }

    /// Converts an [`ablation::HeurRuleId`] back to its canonical [`RuleFamily`].
    #[must_use]
    pub const fn from_ablation_id(id: ablation::HeurRuleId) -> Self {
        match id {
            ablation::HeurRuleId::Rounding => Self::Rounding,
            ablation::HeurRuleId::LockFixing => Self::LockFixing,
            ablation::HeurRuleId::Shift => Self::Shift,
            ablation::HeurRuleId::DepGraph => Self::DepGraph,
            ablation::HeurRuleId::RapidClique => Self::RapidClique,
            ablation::HeurRuleId::IntervalSweep => Self::IntervalSweep,
            ablation::HeurRuleId::SetCover => Self::SetCover,
            ablation::HeurRuleId::FeasibilityJump => Self::FeasibilityJump,
            ablation::HeurRuleId::CutoffJump => Self::CutoffJump,
            ablation::HeurRuleId::FeasibilityPump => Self::FeasibilityPump,
            ablation::HeurRuleId::Dive(arm) => Self::Dive(arm),
            ablation::HeurRuleId::Rens => Self::Rens,
            ablation::HeurRuleId::Rins => Self::Rins,
            ablation::HeurRuleId::Crossover => Self::Crossover,
            ablation::HeurRuleId::Dins => Self::Dins,
            ablation::HeurRuleId::LocalBranching => Self::LocalBranching,
            ablation::HeurRuleId::Proximity => Self::Proximity,
            ablation::HeurRuleId::Polish => Self::Polish,
        }
    }

    /// Returns the unified [`ablation::ComponentId`] identifying this heuristic rule.
    #[must_use]
    pub const fn component_id(self) -> ablation::ComponentId {
        ablation::ComponentId::Heur(self.to_ablation_id())
    }
}

impl enum_table::EnumIndex for RuleFamily {
    const COUNT: usize = Self::COUNT;

    fn index(self) -> usize {
        Self::index(self)
    }
}

impl From<RuleFamily> for ablation::HeurRuleId {
    fn from(rule: RuleFamily) -> Self {
        rule.to_ablation_id()
    }
}

impl From<ablation::HeurRuleId> for RuleFamily {
    fn from(id: ablation::HeurRuleId) -> Self {
        Self::from_ablation_id(id)
    }
}

/// Identifying heuristic family that generated a primal candidate.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CandidateSource {
    /// Pre-LP trivial rounding/propagation constructor.
    PreLpTrivial,
    /// Relaxation rounding (simple, locks, shifting, or propagation).
    Rounding,
    /// Guided LP diving rule selected by the scheduler.
    Diving,
    /// Linear/objective feasibility pump projection loop.
    FeasibilityPump,
    /// Relaxation-enforced neighborhood search prior to incumbents.
    Rens,
    /// Relaxation-induced neighborhood search.
    Rins,
    /// Multi-incumbent crossover neighborhood search.
    Crossover,
    /// Distance-induced neighborhood search.
    Dins,
    /// Local branching Hamming-ball search.
    LocalBranching,
    /// Post-search solution polishing sub-MIP.
    Polish,
}

impl CandidateSource {
    /// Stable snake-case source identifier for diagnostics and telemetry.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::PreLpTrivial => "pre_lp_trivial",
            Self::Rounding => "rounding",
            Self::Diving => "diving",
            Self::FeasibilityPump => "feasibility_pump",
            Self::Rens => "rens",
            Self::Rins => "rins",
            Self::Crossover => "crossover",
            Self::Dins => "dins",
            Self::LocalBranching => "local_branching",
            Self::Polish => "polish",
        }
    }
}

/// Distinguishes LNS sub-MIP heuristics from lightweight primal heuristics.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum LnsClass {
    /// Standard lightweight primal rule (rounding, diving, feasibility pump).
    Standard,
    /// Large-neighborhood sub-MIP rule (`RINS`, `Crossover`, `DINS`, `RENS`, local branching).
    Lns,
}

/// Exact rational candidate solution emitted by a primal heuristic.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrimalCandidate {
    /// Exact candidate coordinate vector in working model column order.
    pub values: Vec<number::Rational>,
    /// Exact candidate objective value under the current objective level.
    pub objective: number::Rational,
    /// Heuristic rule family that discovered the point.
    pub source: CandidateSource,
    /// Canonical heuristic rule associated with this candidate, if attributable.
    pub rule: Option<RuleFamily>,
}

/// Output produced by one invocation of a [`PrimalHeuristic`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HeurOutcome {
    /// Heuristic completed cleanly without discovering a candidate.
    NoCandidate,
    /// Heuristic produced a single candidate awaiting exact verification.
    Candidate(PrimalCandidate),
    /// Heuristic produced multiple candidate points (for example crossover pool variants).
    Multiple(Vec<PrimalCandidate>),
}

/// Immutable context bundle passed to [`PrimalHeuristic::run`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug)]
pub struct HeurRunInput<'a> {
    /// Solver stage invoking the heuristic.
    pub stage: ExecutionStage,
    /// Current working MIP model.
    pub model: &'a kernel::model::Model,
    /// Optional steering relaxation vector from the active node LP.
    pub relaxation: Option<&'a space::Relaxed>,
    /// Optional best-known primal vector in working column order.
    pub incumbent: Option<&'a [number::Rational]>,
    /// Validated heuristic configuration.
    pub policy: &'a policy::HeurPolicy,
    /// Deterministic sub-tick budget allocated for this invocation.
    pub budget: policy::DetBudget,
}

impl<'a> HeurRunInput<'a> {
    /// Constructs a [`HeurRunInput`] bundle for executing one primal heuristic invocation.
    #[must_use]
    pub const fn new(
        stage: ExecutionStage,
        model: &'a kernel::model::Model,
        relaxation: Option<&'a space::Relaxed>,
        incumbent: Option<&'a [number::Rational]>,
        policy: &'a policy::HeurPolicy,
        budget: policy::DetBudget,
    ) -> Self {
        Self {
            stage,
            model,
            relaxation,
            incumbent,
            policy,
            budget,
        }
    }
}

/// Result bundle emitted by [`PrimalHeuristic::execute`].
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct HeurExecResult {
    /// Primary candidate outcome emitted by the heuristic invocation.
    pub outcome: HeurOutcome,
    pub(crate) skeletons: Vec<verify::PendingSkeleton>,
    pub(crate) lock_fixing_partial: Option<adapter::LockFixingPartialFixing>,
    pub(crate) submip_reach: submip::SubMipReach,
}

impl HeurExecResult {
    /// Wraps a plain [`HeurOutcome`] with empty auxiliary stage metadata.
    #[must_use]
    pub const fn from_outcome(outcome: HeurOutcome) -> Self {
        Self {
            outcome,
            skeletons: Vec::new(),
            lock_fixing_partial: None,
            submip_reach: submip::SubMipReach::NotRun,
        }
    }
}

/// Execution context bundle passed to [`PrimalHeuristic::execute`].
#[non_exhaustive]
pub struct HeurContext<'a> {
    /// Core immutable heuristic invocation inputs.
    pub input: HeurRunInput<'a>,
    /// Current ranked candidate pool supplying incumbents and diversity partners.
    pub pool: &'a pool::CandidatePool,
    /// Pre-extracted structural model graph shared across rules in the stage.
    pub structure: &'a kernel::structure::Structure,
    pub(crate) artifacts: adapter::SharedLpArtifacts<'a>,
    pub(crate) ctrl: adapter::RunControl<'a>,
}

impl<'a> HeurContext<'a> {
    /// Constructs a standalone execution context without shared LP artifacts or cancel signals.
    #[must_use]
    pub fn new(
        input: HeurRunInput<'a>,
        pool: &'a pool::CandidatePool,
        structure: &'a kernel::structure::Structure,
    ) -> Self {
        Self {
            input,
            pool,
            structure,
            artifacts: adapter::SharedLpArtifacts {
                shared_model: None,
                warm_basis: None,
                lowered: None,
                root_point: None,
                pseudocosts: None,
                local_boxes: None,
                pre_lp_seed: None,
                live_lp: None,
                root_row_duals: None,
                lp_cost_hint_sub_ticks: None,
                defer_completion: false,
                active_slot: 0,
                incumbent_state: if input.incumbent.is_some() {
                    kernel::regime::IncumbentState::Present
                } else {
                    kernel::regime::IncumbentState::Absent
                },
            },
            ctrl: adapter::RunControl::default(),
        }
    }

    pub(crate) fn with_shared(
        input: HeurRunInput<'a>,
        pool: &'a pool::CandidatePool,
        structure: &'a kernel::structure::Structure,
        artifacts: adapter::SharedLpArtifacts<'a>,
        ctrl: adapter::RunControl<'a>,
    ) -> Self {
        Self {
            input,
            pool,
            structure,
            artifacts,
            ctrl,
        }
    }
}

/// Trait implemented by modular primal heuristic engines under `heur/`.
pub trait PrimalHeuristic {
    /// Returns the heuristic rule identity owned by this engine, if mapped in [`RuleFamily`].
    fn rule(&self) -> Option<RuleFamily>;

    /// Returns the heuristic family tag recorded on emitted candidates.
    fn source(&self) -> CandidateSource;

    /// Executes the heuristic within `input.budget` using `clock`.
    fn run(
        &mut self,
        input: HeurRunInput<'_>,
        clock: &mut clock::DetClock,
    ) -> Result<HeurOutcome, HeurError>;

    /// Executes the heuristic against shared stage context and optional LP artifacts.
    fn execute(
        &mut self,
        ctx: &mut HeurContext<'_>,
        clock: &mut clock::DetClock,
    ) -> Result<HeurExecResult, HeurError> {
        self.run(ctx.input, clock).map(HeurExecResult::from_outcome)
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn rule_family_and_dive_arm_indices_are_bijections() {
        for (idx, arm) in milp_model::kernel::dive::DiveArm::ALL.iter().enumerate() {
            assert_eq!(arm.index(), idx);
        }
        for (idx, rule) in super::RuleFamily::ALL.iter().enumerate() {
            assert_eq!(rule.index(), idx);
        }
        assert_eq!(super::RuleFamily::Rins.lns_class(), super::LnsClass::Lns);
        assert_eq!(
            super::RuleFamily::Dive(milp_model::kernel::dive::DiveArm::Fractional).lns_class(),
            super::LnsClass::Standard
        );
    }
}
