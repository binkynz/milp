//! Solver options, composable resource limits, checked tolerances, per-level overrides,
//! certification settings, compile-time literal macros, and pure policy derivation.

#![deny(dead_code)]

mod derive;
mod limits;
#[cfg(test)]
mod tests;

use std::collections::BTreeMap;
use std::time::Duration;

use thiserror::Error;

pub(crate) use self::derive::derive_policies;
pub use self::limits::{
    AbsoluteTolerance, ByteLimit, Limits, ProofMemoryLimit, Seed, TimeLimit, ToleranceRatio,
    TreeMemoryLimit, WorkUnits,
};
use crate::{exec, model};

#[doc(inline)]
pub use crate::{proof_memory, time_limit, tolerance_ratio, tree_memory, work_units};

/// Errors returned when validating numeric limits or option combinations.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum OptionsError {
    /// Work-unit budget was zero or exceeded `WorkUnits::MAX`.
    #[error("work units {0} must lie in valid range")]
    InvalidWorkUnits(u64),
    /// Wall-clock duration fell outside `1 ms ..= 24 h`.
    #[error("time limit {0:?} must lie in 1 ms ..= 24 h")]
    InvalidTimeLimit(Duration),
    /// Tree or proof memory limit fell outside allowed byte bounds.
    #[error("memory limit {requested} bytes lies outside supported range {min}..={max}")]
    InvalidMemoryLimit {
        /// Requested bytes.
        requested: u64,
        /// Inclusive minimum bytes.
        min: u64,
        /// Inclusive maximum bytes.
        max: u64,
    },
    /// Hold tolerance ratio denominator was zero or ratio exceeded `1`.
    #[error("invalid tolerance: {reason}")]
    InvalidTolerance {
        /// Diagnostic message.
        reason: &'static str,
    },
    /// Derived engine policy failed internal consistency validation.
    #[error("derived solver policy rejected: {detail}")]
    InvalidPolicy {
        /// Diagnostic message.
        detail: String,
    },
}

/// Primal presolve intensity setting.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Presolve {
    /// Disable presolve reductions.
    Off,
    /// Run balanced multi-phase presolve reductions (default).
    #[default]
    Enabled,
}

/// Cutting-plane generation intensity setting.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Cuts {
    /// Disable cutting-plane separation.
    Off,
    /// Conservative cut filtering and pass limits.
    Conservative,
    /// Balanced canonical cut separation (default).
    #[default]
    Standard,
    /// Aggressive root and tree separation.
    Aggressive,
}

/// Primal heuristic pipeline intensity setting.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Heuristics {
    /// Disable all primal heuristics (pure exact branch-and-cut).
    Off,
    /// Lightweight rounding and diving heuristics only.
    Light,
    /// Balanced calibrated heuristic suite and ROI scheduler (default).
    #[default]
    Standard,
    /// Aggressive heuristic intensification and polishing.
    Aggressive,
}

/// High-level search emphasis regime mapping onto presolve, cuts, symmetry, branching, and
/// heuristics.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Emphasis {
    /// Calibrated balanced search effort (default).
    #[default]
    Balanced,
    /// Favor finding feasible incumbents quickly with conservative cuts and polishing.
    Feasibility,
    /// Favor closing the primal-dual gap cleanly with aggressive cuts and polishing.
    Optimality,
    /// Favor tightening the dual bound aggressively with lightweight heuristics.
    BestBound,
    /// Pure exact branch-and-cut with all primal heuristics disabled.
    SearchOnly,
    /// Light presolve and conservative cuts for fast exploratory runs.
    Fast,
    /// Aggressive presolve, cuts, strong-branching probes, and heuristics.
    Thorough,
    /// Minimal simplex-only relaxation effort (no presolve, cuts, symmetry, or heuristics).
    Minimal,
    /// Explicit custom combination of presolve, cuts, and heuristic regimes.
    Custom {
        /// Primal presolve setting.
        presolve: Presolve,
        /// Cutting-plane intensity.
        cuts: Cuts,
        /// Primal heuristic intensity.
        heuristics: Heuristics,
    },
}

impl Emphasis {
    /// Constructs [`Emphasis::Custom`] with explicit component settings.
    #[must_use]
    pub const fn custom(presolve: Presolve, cuts: Cuts, heuristics: Heuristics) -> Self {
        Self::Custom {
            presolve,
            cuts,
            heuristics,
        }
    }
}

/// Lexicographic progression rule when an earlier objective level ends unsettled (without proving
/// optimality or infeasibility).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum UnsettledPolicy {
    /// Halt remaining lower-priority levels immediately to preserve exact held guarantees (default).
    #[default]
    Stop,
    /// Drop remaining held bounds after an unsettled level so lower levels can continue and report
    /// downgraded non-exact status.
    DropHold,
}

/// Proof certification settings embedded on [`Options`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Certification {
    /// Maximum per-level proof buffer size retained in bytes.
    pub proof_memory: ByteLimit,
}

impl Certification {
    /// Creates default certification settings (`ByteLimit::DEFAULT_PROOF`).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            proof_memory: ByteLimit::DEFAULT_PROOF,
        }
    }

    /// Sets the per-level proof buffer [`ByteLimit`].
    #[must_use]
    pub const fn with_proof_memory(mut self, limit: ByteLimit) -> Self {
        self.proof_memory = limit;
        self
    }
}

impl Default for Certification {
    fn default() -> Self {
        Self::new()
    }
}

/// Per-level option overrides indexed by [`model::LevelId`].
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LevelOptions {
    /// Optional composable resource [`Limits`] override for this priority level.
    pub limits: Option<Limits>,
    /// Optional search [`Emphasis`] override.
    pub emphasis: Option<Emphasis>,
    /// Optional [`UnsettledPolicy`] override; `None` inherits [`Options::unsettled`].
    pub unsettled: Option<UnsettledPolicy>,
}

impl LevelOptions {
    /// Creates empty per-level overrides inheriting global [`Options`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the level-specific [`Limits`].
    #[must_use]
    pub const fn with_limits(mut self, limits: Limits) -> Self {
        self.limits = Some(limits);
        self
    }

    /// Sets the level-specific [`Emphasis`].
    #[must_use]
    pub const fn with_emphasis(mut self, emphasis: Emphasis) -> Self {
        self.emphasis = Some(emphasis);
        self
    }

    /// Overrides the global [`UnsettledPolicy`] for this level.
    #[must_use]
    pub const fn with_unsettled(mut self, unsettled: UnsettledPolicy) -> Self {
        self.unsettled = Some(unsettled);
        self
    }
}

/// Minimal user-intent configuration for solving models via [`model::BuiltModel::solve`] and
/// [`model::BuiltModel::solve_certified`].
#[non_exhaustive]
#[derive(Clone, Debug, Default)]
pub struct Options {
    /// Search intensification preset or custom component settings.
    pub emphasis: Emphasis,
    /// Composable deterministic and wall-clock resource limits.
    pub limits: Limits,
    /// Execution topology (`Inline`, `Dedicated`, or caller-owned `Pool`).
    pub execution: exec::Execution,
    /// Optional proof certification configuration.
    pub certification: Option<Certification>,
    /// Deterministic PRNG seed.
    pub seed: Seed,
    /// Global unsettled policy across lexicographic levels.
    pub unsettled: UnsettledPolicy,
    /// Optional per-level option overrides keyed by [`model::LevelId`].
    pub level_overrides: BTreeMap<model::LevelId, LevelOptions>,
    /// Optional cooperative cancellation signal.
    pub cancel: Option<exec::CancelToken>,
}

impl Options {
    /// Creates default calibrated solver options.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Preset running pure exact branch-and-cut with all primal heuristics disabled.
    #[must_use]
    pub fn search_only() -> Self {
        Self::default().with_emphasis(Emphasis::SearchOnly)
    }

    /// Sets the [`Emphasis`] preset or custom configuration.
    #[must_use]
    pub const fn with_emphasis(mut self, emphasis: Emphasis) -> Self {
        self.emphasis = emphasis;
        self
    }

    /// Sets the composable resource [`Limits`].
    #[must_use]
    pub const fn with_limits(mut self, limits: Limits) -> Self {
        self.limits = limits;
        self
    }

    /// Sets the worker [`exec::Execution`] topology.
    #[must_use]
    pub fn with_execution(mut self, execution: exec::Execution) -> Self {
        self.execution = execution;
        self
    }

    /// Enables proof certification with `certification`.
    #[must_use]
    pub const fn with_certification(mut self, certification: Certification) -> Self {
        self.certification = Some(certification);
        self
    }

    /// Sets the deterministic [`Seed`].
    #[must_use]
    pub fn with_seed(mut self, seed: impl Into<Seed>) -> Self {
        self.seed = seed.into();
        self
    }

    /// Sets the global [`UnsettledPolicy`] for lexicographic levels.
    #[must_use]
    pub const fn with_unsettled(mut self, unsettled: UnsettledPolicy) -> Self {
        self.unsettled = unsettled;
        self
    }

    /// Attaches a [`LevelOptions`] override for `level`.
    #[must_use]
    pub fn with_level_override(mut self, level: model::LevelId, opts: LevelOptions) -> Self {
        self.level_overrides.insert(level, opts);
        self
    }

    /// Attaches a cooperative [`exec::CancelToken`].
    #[must_use]
    pub fn with_cancel(mut self, token: exec::CancelToken) -> Self {
        self.cancel = Some(token);
        self
    }
}
