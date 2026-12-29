//! Pure O(1) LP dispatch plan selection from problem profile, policy, and worker count.

use milp_core::exec::WorkerCount;

use crate::engine::types::{EngineKind, Policy, SolveStrategy};

/// Continuous matrix-work threshold (`nnz + rows + cols`) enabling automatic concurrent dispatch:
/// `W == 2` always pairs `(Dual, Barrier)` and `W >= 3` runs `(Dual, Primal, Barrier)`.
pub(super) const AUTO_CONCURRENT_WORK: usize = 16_384;

/// Simplex engine variant scheduled by the session dispatcher.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) enum SimplexEngine {
    /// Two-phase dual simplex.
    Dual,
    /// Two-phase primal simplex.
    Primal,
}

impl SimplexEngine {
    /// Returns the complementary simplex engine variant.
    #[must_use]
    pub(super) const fn alternate(self) -> Self {
        match self {
            Self::Dual => Self::Primal,
            Self::Primal => Self::Dual,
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

/// Lightweight O(1) structural and warm-start summary consumed by [`plan`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct LpProfile {
    /// Active constraint row count.
    pub rows: usize,
    /// Structural variable count.
    pub cols: usize,
    /// Active nonzero coefficient count.
    pub nnz: usize,
    /// Warm-start primal feasibility status (`None` for cold starts).
    pub warm_primal_feasible: Option<bool>,
    /// Whether active appended cut rows are present.
    pub has_cuts: bool,
}

impl LpProfile {
    /// Combined matrix work measure (`nnz + rows + cols`) avoiding single-axis dimension cliffs.
    #[must_use]
    pub(super) const fn matrix_work(self) -> usize {
        self.nnz.saturating_add(self.rows).saturating_add(self.cols)
    }
}

/// Selects a deterministic [`SolvePlan`] from `profile`, `policy`, and `workers`.
#[must_use]
pub(super) const fn plan(profile: LpProfile, policy: &Policy, workers: WorkerCount) -> SolvePlan {
    match policy.engine() {
        EngineKind::Primal => return SolvePlan::Single(SimplexEngine::Primal),
        EngineKind::Dual => return SolvePlan::Single(SimplexEngine::Dual),
        EngineKind::Auto => {}
    }

    if let Some(primal_feasible) = profile.warm_primal_feasible {
        return if primal_feasible {
            SolvePlan::Single(SimplexEngine::Primal)
        } else {
            SolvePlan::Single(SimplexEngine::Dual)
        };
    }

    if matches!(policy.strategy(), SolveStrategy::Barrier) {
        return SolvePlan::Barrier;
    }

    if workers.get() >= 2
        && !profile.has_cuts
        && matches!(policy.strategy(), SolveStrategy::Auto)
        && profile.matrix_work() >= AUTO_CONCURRENT_WORK
    {
        return SolvePlan::Concurrent;
    }

    SolvePlan::Single(SimplexEngine::Dual)
}
