//! Deterministic execution dispatch, engine tags, solve outcome pairing, and immutable
//! problem views shared by single-threaded and concurrent engine runs.

use std::sync::Arc;

use milp_core::domain::Coeff;
use milp_core::exec::WorkerCount;

use crate::cert::LpOutcome;
use crate::lp::{BoundOverlay, ScaledLp, SharedLpCore, WorkingView};
use crate::policy::{Method, Policy};

/// Continuous matrix-work threshold (`nnz + rows + cols`) enabling automatic concurrent dispatch:
/// `W == 2` always pairs `(Dual, Barrier)` and `W >= 3` runs `(Dual, Primal, Barrier)`.
pub(crate) const AUTO_CONCURRENT_WORK: usize = 16_384;

/// Concrete algorithmic engine that produced the most recent solve outcome.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ExecutedEngine {
    /// Primal revised simplex method.
    Primal,
    /// Dual revised simplex method.
    Dual,
    /// Interior-point barrier method.
    Barrier,
}

/// Simplex engine variant scheduled by the engine dispatcher.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum SimplexEngine {
    /// Two-phase dual simplex.
    Dual,
    /// Two-phase primal simplex.
    Primal,
}

impl SimplexEngine {
    /// Returns the complementary simplex engine variant.
    #[must_use]
    pub(crate) const fn alternate(self) -> Self {
        match self {
            Self::Dual => Self::Primal,
            Self::Primal => Self::Dual,
        }
    }

    /// Maps this simplex engine variant to its public [`ExecutedEngine`] tag.
    #[must_use]
    pub(crate) const fn executed_tag(self) -> ExecutedEngine {
        match self {
            Self::Dual => ExecutedEngine::Dual,
            Self::Primal => ExecutedEngine::Primal,
        }
    }
}

/// Engine variant scheduled inside a concurrent race roster.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) enum EngineChoice {
    /// Two-phase dual simplex.
    Dual,
    /// Two-phase primal simplex.
    Primal,
    /// Interior-point barrier solver with crossover and simplex cleanup.
    Barrier,
}

/// Top-level execution plan chosen for one solve call.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum SolvePlan {
    /// Execute a single simplex engine on the caller's thread.
    Single(SimplexEngine),
    /// Execute the interior-point barrier method with crossover and simplex fallback.
    Barrier,
    /// Run a deterministic concurrent race across available workers.
    Concurrent,
}

/// Warm-start primal feasibility hint replacing raw `Option<bool>`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StartHint {
    /// Cold start (un-crashed logical basis).
    Cold,
    /// Warm basis whose loaded iterate is primal-feasible within tolerance.
    WarmPrimalFeasible,
    /// Warm basis that is either unfactored (restored/migrated) or primal-infeasible.
    WarmPrimalInfeasible,
}

/// Lightweight O(1) structural and warm-start summary consumed by [`SolvePlan::select`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct LpProfile {
    /// Active constraint row count.
    pub(super) rows: usize,
    /// Structural variable count.
    pub(super) cols: usize,
    /// Active nonzero coefficient count.
    pub(super) nnz: usize,
    /// Warm-start primal feasibility hint.
    pub(super) start_hint: StartHint,
    /// Whether active appended cut rows are present.
    pub(super) has_cuts: bool,
}

impl LpProfile {
    /// Combined matrix work measure (`nnz + rows + cols`) avoiding single-axis dimension cliffs.
    #[must_use]
    pub(super) const fn matrix_work(self) -> usize {
        self.nnz.saturating_add(self.rows).saturating_add(self.cols)
    }
}

impl SolvePlan {
    /// Selects a deterministic [`SolvePlan`] from `profile`, `policy`, and `workers`.
    #[must_use]
    pub(super) const fn select(profile: LpProfile, policy: &Policy, workers: WorkerCount) -> Self {
        match policy.method() {
            Method::Primal => return Self::Single(SimplexEngine::Primal),
            Method::Dual => return Self::Single(SimplexEngine::Dual),
            Method::Auto | Method::Barrier => {}
        }

        match profile.start_hint {
            StartHint::WarmPrimalFeasible => return Self::Single(SimplexEngine::Primal),
            StartHint::WarmPrimalInfeasible => return Self::Single(SimplexEngine::Dual),
            StartHint::Cold => {}
        }

        if matches!(policy.method(), Method::Barrier) {
            return Self::Barrier;
        }

        if workers.get() >= 2
            && !profile.has_cuts
            && matches!(policy.method(), Method::Auto)
            && profile.matrix_work() >= AUTO_CONCURRENT_WORK
        {
            return Self::Concurrent;
        }

        Self::Single(SimplexEngine::Dual)
    }
}

/// Outcome returned by rank-6 engine runs paired with the exact engine that produced it.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct SolveOutcome {
    /// Certified terminal or cooperatively stopped LP outcome.
    pub(crate) outcome: LpOutcome,
    /// Concrete engine that produced `outcome`.
    pub(crate) engine: ExecutedEngine,
}

impl SolveOutcome {
    #[must_use]
    pub(super) const fn new(outcome: LpOutcome, engine: ExecutedEngine) -> Self {
        Self { outcome, engine }
    }
}

/// Zero-copy borrowed active problem references used on single-threaded engine calls.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ActiveRefs<'a> {
    /// Active immutable core (base or extended with cuts).
    pub(crate) core: &'a SharedLpCore,
    /// Materialized scaled LP matching `view`.
    pub(crate) lp: &'a ScaledLp,
    /// Effective exact working view (applying any active bound/objective overrides).
    pub(crate) view: WorkingView<'a>,
    /// Whether dynamic cut rows are active.
    pub(crate) has_cuts: bool,
}

impl<'a> ActiveRefs<'a> {
    /// Creates borrowed references directly over an unmodified [`SharedLpCore`].
    #[must_use]
    pub(crate) fn from_core(core: &'a SharedLpCore) -> Self {
        Self {
            core,
            lp: core.scaled(),
            view: WorkingView::from_model(core.model()),
            has_cuts: false,
        }
    }

    #[must_use]
    pub(super) fn profile(self, start_hint: StartHint) -> LpProfile {
        let model = self.core.model();
        LpProfile {
            rows: model.row_count(),
            cols: model.var_count(),
            nnz: model.nnz(),
            start_hint,
            has_cuts: self.has_cuts,
        }
    }
}

/// Immutable, `Arc`-shared problem snapshot passed across concurrent worker threads with zero
/// `Session`, `SimplexWorkspace`, or `CutRows` cloning.
#[derive(Clone, Debug)]
pub(crate) struct FrozenProblem {
    core: Arc<SharedLpCore>,
    scaled: Arc<ScaledLp>,
    bounds: Option<Arc<BoundOverlay>>,
    obj_override: Option<Arc<[Coeff]>>,
    has_cuts: bool,
}

impl FrozenProblem {
    /// Wraps an unmodified [`SharedLpCore`] in O(1) with zero cloning.
    #[must_use]
    pub(crate) fn from_core(core: Arc<SharedLpCore>) -> Self {
        let scaled = core.scaled_arc();
        Self {
            core,
            scaled,
            bounds: None,
            obj_override: None,
            has_cuts: false,
        }
    }

    /// Constructs a frozen snapshot from materialized `Session` parts.
    #[must_use]
    pub(crate) const fn from_parts(
        core: Arc<SharedLpCore>,
        scaled: Arc<ScaledLp>,
        bounds: Option<Arc<BoundOverlay>>,
        obj_override: Option<Arc<[Coeff]>>,
        has_cuts: bool,
    ) -> Self {
        Self {
            core,
            scaled,
            bounds,
            obj_override,
            has_cuts,
        }
    }

    /// Borrows this snapshot as [`ActiveRefs`] for worker execution.
    #[must_use]
    pub(super) fn as_refs(&self) -> ActiveRefs<'_> {
        ActiveRefs {
            core: &self.core,
            lp: &self.scaled,
            view: WorkingView::from_parts(
                self.core.model(),
                self.bounds.as_deref(),
                self.obj_override.as_deref(),
            ),
            has_cuts: self.has_cuts,
        }
    }
}
