//! Public [`SearchRequest`] bundle accepted by [`search::SolveDriver::solve`].

use milp_core::{clock, exec, problem};
use milp_exact::number;
use milp_model::{ablation, policy};

/// Complete solve request bundling immutable problem definition, policy, execution backend,
/// optional cancel token, optional warm starts, and optional per-level policy overrides.
pub struct SearchRequest<'a> {
    /// Problem to optimize.
    pub problem: &'a problem::Problem,
    /// Validated complete MIP configuration policy.
    pub policy: &'a policy::MipPolicy,
    /// Deterministic single- or multi-worker execution topology.
    pub execution: exec::Execution,
    /// Optional cooperative cancellation token.
    pub cancel: Option<&'a clock::CancelToken>,
    /// Optional caller-supplied initial variable assignments to verify as warm incumbents.
    pub initial_starts: &'a [Vec<number::Rational>],
    /// Optional per-level policy overrides keyed by [`problem::objective::LevelId`].
    pub level_overrides: Vec<(problem::objective::LevelId, policy::MipPolicy)>,
    /// Optional per-component deterministic ablation overrides (default empty).
    pub ablation: ablation::AblationOverrides,
}

impl<'a> SearchRequest<'a> {
    /// Constructs a [`SearchRequest`] with default inline execution and no initial starts.
    #[must_use]
    pub const fn new(
        problem: &'a problem::Problem,
        policy: &'a policy::MipPolicy,
        execution: exec::Execution,
    ) -> Self {
        Self {
            problem,
            policy,
            execution,
            cancel: None,
            initial_starts: &[],
            level_overrides: Vec::new(),
            ablation: ablation::AblationOverrides::new(),
        }
    }

    /// Attaches a cooperative [`clock::CancelToken`].
    #[must_use]
    pub const fn with_cancel(mut self, cancel: Option<&'a clock::CancelToken>) -> Self {
        self.cancel = cancel;
        self
    }

    /// Attaches caller-supplied exact rational warm starts for exact verification.
    #[must_use]
    pub const fn with_initial_starts(mut self, starts: &'a [Vec<number::Rational>]) -> Self {
        self.initial_starts = starts;
        self
    }

    /// Attaches independent per-level [`policy::MipPolicy`] overrides keyed by [`problem::objective::LevelId`].
    #[must_use]
    pub fn with_level_overrides(
        mut self,
        overrides: Vec<(problem::objective::LevelId, policy::MipPolicy)>,
    ) -> Self {
        self.level_overrides = overrides;
        self
    }

    /// Attaches per-component deterministic [`ablation::AblationOverrides`].
    #[must_use]
    pub fn with_ablation(mut self, ablation: ablation::AblationOverrides) -> Self {
        self.ablation = ablation;
        self
    }
}
