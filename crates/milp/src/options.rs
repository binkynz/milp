//! Solver configuration, checked value types, execution policies, cancellation tokens, presets,
//! and compile-time literal macros.
//!
//! Configuration structs expose transparent, checked public fields so every option is directly
//! inspectable and invalid ranges are rejected at construction time (or at compile time via the
//! literal macros).
//!
//! Use [`Options::default()`] for calibrated general-purpose solving, [`Options::search_only()`]
//! for pure branch-and-cut without heuristics, or [`CertifiedOptions::new`] /
//! [`Options::certified`] for independently checkable VIPR proof runs.

mod values;

use std::collections::BTreeMap;

use milp_core::clock;

pub use self::values::{
    MemoryLimitError, ProofMemoryLimit, TimeLimit, TimeLimitError, ToleranceError, ToleranceRatio,
    TreeMemoryLimit, WorkTicks, WorkTicksError,
};
use crate::{exec, model};

/// Cooperative thread-safe cancellation token shared across solver threads and callers.
///
/// Calling [`CancelToken::cancel`] signals the solver to halt promptly at the next deterministic
/// yield point without affecting any already-completed prefix.
#[derive(Clone, Debug, Default)]
pub struct CancelToken {
    inner: clock::CancelToken,
}

impl CancelToken {
    /// Creates a new unsignaled cancellation token.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Signals cooperative cancellation to any solve observing this token.
    pub fn cancel(&self) {
        self.inner.cancel();
    }

    /// Returns `true` if [`CancelToken::cancel`] has been called on this token or any clone.
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.inner.is_cancelled()
    }

    pub(crate) const fn as_core(&self) -> &clock::CancelToken {
        &self.inner
    }
}

/// Standard solver options with transparent, checked public fields.
///
/// Every setting is visible directly on this struct. Setting [`Options::time_limit`] adds a
/// wall-clock safety net that can make stopping points machine-dependent; with `time_limit: None`
/// and `cancel: None`, solving is strictly deterministic for a given `seed` and worker count.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct Options {
    /// Deterministic work budget for the solve.
    pub budget: Budget,
    /// Optional wall-clock safety-net limit (`None` preserves strict machine-independent determinism).
    pub time_limit: Option<TimeLimit>,
    /// Memory cap for branch-and-bound tree storage.
    pub tree_memory: TreeMemoryLimit,
    /// Exact primal presolve configuration.
    pub presolve: Presolve,
    /// Cutting-plane family configuration.
    pub cuts: Cuts,
    /// Primal heuristic pipeline configuration.
    pub heuristics: Heuristics,
    /// How caller-supplied warm starts are validated before search.
    pub warm_start_policy: WarmStartPolicy,
    /// Worker execution policy (`Inline`, `Dedicated`, or caller-owned `ThreadPool`).
    pub execution: exec::Execution,
    /// Deterministic pseudo-random steering seed.
    pub seed: u64,
    /// Optional cooperative cancellation token.
    pub cancel: Option<CancelToken>,
    /// Per-level option overrides keyed by [`model::LevelId`].
    ///
    /// Unknown keys fail fast with [`crate::solve::SolveError::UnknownLevelOverride`]. Overrides
    /// apply cleanly to both single-level and multi-level lexicographic models.
    pub level_overrides: BTreeMap<model::LevelId, LevelOptions>,
    /// Dispatch policy for pure-continuous single-level problems.
    pub pure_lp_dispatch: PureLpDispatch,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            budget: Budget::Unlimited,
            time_limit: None,
            tree_memory: TreeMemoryLimit::DEFAULT,
            presolve: Presolve::Enabled,
            cuts: Cuts::Standard,
            heuristics: Heuristics::Standard,
            warm_start_policy: WarmStartPolicy::Strict,
            execution: exec::Execution::Inline,
            seed: 0,
            cancel: None,
            level_overrides: BTreeMap::new(),
            pure_lp_dispatch: PureLpDispatch::Auto,
        }
    }
}

impl Options {
    /// Creates default solver options (equivalent to [`Options::default()`]).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Calibrated branch-and-cut preset with primal heuristics disabled.
    #[must_use]
    pub fn search_only() -> Self {
        Self {
            heuristics: Heuristics::Off,
            ..Self::default()
        }
    }

    /// Convenience constructor for a certified proof run via [`CertifiedOptions::new`].
    #[must_use]
    pub const fn certified(proof_memory: ProofMemoryLimit) -> CertifiedOptions {
        CertifiedOptions::new(proof_memory)
    }

    /// Returns these options with the deterministic work `budget` set.
    ///
    /// ```
    /// use milp::options;
    ///
    /// let opts = options::Options::default()
    ///     .with_budget(options::Budget::Ticks(options::work_ticks!(10_000)))
    ///     .with_cuts(options::Cuts::Aggressive)
    ///     .with_presolve(options::Presolve::Disabled);
    /// assert_eq!(opts.cuts, options::Cuts::Aggressive);
    /// assert_eq!(opts.presolve, options::Presolve::Disabled);
    /// ```
    #[must_use]
    pub const fn with_budget(mut self, budget: Budget) -> Self {
        self.budget = budget;
        self
    }

    /// Returns these options with a wall-clock safety-net `limit`.
    #[must_use]
    pub const fn with_time_limit(mut self, limit: TimeLimit) -> Self {
        self.time_limit = Some(limit);
        self
    }

    /// Returns these options with the wall-clock safety-net limit cleared.
    #[must_use]
    pub const fn without_time_limit(mut self) -> Self {
        self.time_limit = None;
        self
    }

    /// Returns these options with the branch-and-bound tree memory `limit` set.
    #[must_use]
    pub const fn with_tree_memory(mut self, limit: TreeMemoryLimit) -> Self {
        self.tree_memory = limit;
        self
    }

    /// Returns these options with the primal presolve mode set.
    #[must_use]
    pub const fn with_presolve(mut self, presolve: Presolve) -> Self {
        self.presolve = presolve;
        self
    }

    /// Returns these options with the cutting-plane mode set.
    #[must_use]
    pub const fn with_cuts(mut self, cuts: Cuts) -> Self {
        self.cuts = cuts;
        self
    }

    /// Returns these options with the primal heuristic pipeline mode set.
    #[must_use]
    pub const fn with_heuristics(mut self, heuristics: Heuristics) -> Self {
        self.heuristics = heuristics;
        self
    }

    /// Returns these options with the warm-start validation `policy` set.
    #[must_use]
    pub const fn with_warm_start_policy(mut self, policy: WarmStartPolicy) -> Self {
        self.warm_start_policy = policy;
        self
    }

    /// Returns these options with the worker `execution` policy set.
    #[must_use]
    pub fn with_execution(mut self, execution: exec::Execution) -> Self {
        self.execution = execution;
        self
    }

    /// Returns these options with the deterministic pseudo-random `seed` set.
    #[must_use]
    pub const fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Returns these options with a cooperative cancellation `token` attached.
    #[must_use]
    pub fn with_cancel(mut self, token: CancelToken) -> Self {
        self.cancel = Some(token);
        self
    }

    /// Returns these options with any cooperative cancellation token cleared.
    #[must_use]
    pub fn without_cancel(mut self) -> Self {
        self.cancel = None;
        self
    }

    /// Returns these options with per-level `overrides` inserted for `level`.
    #[must_use]
    pub fn with_level_override(mut self, level: model::LevelId, overrides: LevelOptions) -> Self {
        self.level_overrides.insert(level, overrides);
        self
    }

    /// Sets whether pure-continuous single-level models bypass branch-and-cut via dual simplex.
    #[must_use]
    pub const fn with_pure_lp_dispatch(mut self, dispatch: PureLpDispatch) -> Self {
        self.pure_lp_dispatch = dispatch;
        self
    }
}

/// Dispatch policy for pure-continuous single-level models.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum PureLpDispatch {
    /// Dispatch pure-continuous single-level models directly to exact dual simplex (default).
    #[default]
    Auto,
    /// Force execution through the full branch-and-cut executive even on pure LPs.
    Off,
}

/// Per-level overrides applied on top of [`Options`] for a specific lexicographic level.
///
/// Any unknown [`model::LevelId`] key in [`Options::level_overrides`] is rejected before search
/// starts with [`crate::solve::SolveError::UnknownLevelOverride`].
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LevelOptions {
    /// Optional work budget override for this level.
    pub budget: Option<Budget>,
    /// Optional presolve override for this level.
    pub presolve: Option<Presolve>,
    /// Optional cutting-plane override for this level.
    pub cuts: Option<Cuts>,
    /// Optional heuristic override for this level.
    pub heuristics: Option<Heuristics>,
}

impl LevelOptions {
    /// Creates an empty [`LevelOptions`] inheriting all base [`Options`] fields.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            budget: None,
            presolve: None,
            cuts: None,
            heuristics: None,
        }
    }

    /// Returns these per-level overrides with the work `budget` override set.
    #[must_use]
    pub const fn with_budget(mut self, budget: Budget) -> Self {
        self.budget = Some(budget);
        self
    }

    /// Returns these per-level overrides with the `presolve` override set.
    #[must_use]
    pub const fn with_presolve(mut self, presolve: Presolve) -> Self {
        self.presolve = Some(presolve);
        self
    }

    /// Returns these per-level overrides with the cutting-plane `cuts` override set.
    #[must_use]
    pub const fn with_cuts(mut self, cuts: Cuts) -> Self {
        self.cuts = Some(cuts);
        self
    }

    /// Returns these per-level overrides with the `heuristics` override set.
    #[must_use]
    pub const fn with_heuristics(mut self, heuristics: Heuristics) -> Self {
        self.heuristics = Some(heuristics);
        self
    }
}

/// Options for an independently checkable proof run (`Model::solve_certified`).
///
/// Supports both single-worker inline execution and deterministic parallel execution via
/// [`CertifiedOptions::execution`] (`Dedicated` or `Pool`). Algorithmic modes that cannot emit
/// checkable derivations (presolve, non-tableau cuts, and heuristics) are unrepresentable on this
/// type by construction.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct CertifiedOptions {
    /// Maximum memory/size budget per level for proof recording and writing.
    pub proof_memory: ProofMemoryLimit,
    /// Deterministic work budget for the certified solve.
    pub budget: Budget,
    /// Optional wall-clock safety-net limit.
    pub time_limit: Option<TimeLimit>,
    /// Memory cap for branch-and-bound tree storage.
    pub tree_memory: TreeMemoryLimit,
    /// Worker execution policy (`Inline`, `Dedicated`, or caller-owned `ThreadPool`).
    pub execution: exec::Execution,
    /// Deterministic pseudo-random steering seed.
    pub seed: u64,
    /// Optional cooperative cancellation token.
    pub cancel: Option<CancelToken>,
}

impl CertifiedOptions {
    /// Creates certified solve options with the given per-level proof memory cap and unlimited
    /// deterministic work budget.
    #[must_use]
    pub const fn new(proof_memory: ProofMemoryLimit) -> Self {
        Self {
            proof_memory,
            budget: Budget::Unlimited,
            time_limit: None,
            tree_memory: TreeMemoryLimit::DEFAULT,
            execution: exec::Execution::Inline,
            seed: 0,
            cancel: None,
        }
    }

    /// Returns these certified options with the deterministic work `budget` set.
    #[must_use]
    pub const fn with_budget(mut self, budget: Budget) -> Self {
        self.budget = budget;
        self
    }

    /// Returns these certified options with a wall-clock safety-net `limit`.
    #[must_use]
    pub const fn with_time_limit(mut self, limit: TimeLimit) -> Self {
        self.time_limit = Some(limit);
        self
    }

    /// Returns these certified options with the wall-clock safety-net limit cleared.
    #[must_use]
    pub const fn without_time_limit(mut self) -> Self {
        self.time_limit = None;
        self
    }

    /// Returns these certified options with the branch-and-bound tree memory `limit` set.
    #[must_use]
    pub const fn with_tree_memory(mut self, limit: TreeMemoryLimit) -> Self {
        self.tree_memory = limit;
        self
    }

    /// Returns these certified options with the worker `execution` policy set.
    #[must_use]
    pub fn with_execution(mut self, execution: exec::Execution) -> Self {
        self.execution = execution;
        self
    }

    /// Returns these certified options with the deterministic pseudo-random `seed` set.
    #[must_use]
    pub const fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Returns these certified options with a cooperative cancellation `token` attached.
    #[must_use]
    pub fn with_cancel(mut self, token: CancelToken) -> Self {
        self.cancel = Some(token);
        self
    }

    /// Returns these certified options with any cooperative cancellation token cleared.
    #[must_use]
    pub fn without_cancel(mut self) -> Self {
        self.cancel = None;
        self
    }
}

impl Default for CertifiedOptions {
    fn default() -> Self {
        Self::new(ProofMemoryLimit::DEFAULT)
    }
}

/// Deterministic work budget controlling how much work a solve may perform.
///
/// Identical budgets produce identical solve trajectories independent of CPU speed.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Budget {
    /// No deterministic work cap; solves until proven or another limit fires.
    #[default]
    Unlimited,
    /// Single deterministic work limit specified in checked [`WorkTicks`] (1:1 raw work units
    /// matching [`crate::solve::Stats::work_units`]).
    Ticks(WorkTicks),
}

/// Exact primal presolve mode.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Presolve {
    /// Run exact primal presolve before search.
    #[default]
    Enabled,
    /// Disable presolve and search on the original formulation.
    Disabled,
}

/// Cutting-plane separation mode.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Cuts {
    /// Disable all cutting planes.
    Off,
    /// Standard calibrated cutting planes (covers, MIR, cliques, `{0, 1/2}`, and stall-gated tableau cuts).
    #[default]
    Standard,
    /// Standard cutting planes plus implied-bound cuts.
    Aggressive,
}

/// Primal heuristic pipeline mode.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Heuristics {
    /// Disable primal heuristics and post-member heuristic passes.
    Off,
    /// Standard calibrated primal heuristic pipeline.
    #[default]
    Standard,
}

/// Policy for handling caller-supplied warm starts that violate constraints or bounds.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum WarmStartPolicy {
    /// Return [`crate::solve::SolveError::InvalidWarmStart`] if any warm start is malformed or infeasible.
    #[default]
    Strict,
    /// Skip infeasible warm starts cleanly while still rejecting unknown variables.
    IgnoreInvalid,
}

/// Compile-time checked [`WorkTicks`] literal.
///
/// Fails compilation if the tick count is zero or exceeds [`WorkTicks::MAX`].
///
/// ```
/// use milp::options;
///
/// const BUDGET: options::WorkTicks = options::work_ticks!(10_000);
/// assert_eq!(BUDGET.get(), 10_000);
/// ```
///
/// ```compile_fail
/// let _zero = milp::options::work_ticks!(0);
/// ```
#[macro_export]
macro_rules! work_ticks {
    ($ticks:expr) => {{
        const VALUE: $crate::options::WorkTicks = $crate::__private::work_ticks($ticks);
        VALUE
    }};
}

/// Compile-time checked [`TimeLimit`] literal (`ms`, `s`, `min`, or `h`).
///
/// Fails compilation if the duration lies outside `1 ms ..= 24 h`.
///
/// ```
/// use std::time::Duration;
/// use milp::options;
///
/// assert_eq!(options::time_limit!(500 ms).as_duration(), Duration::from_millis(500));
/// assert_eq!(options::time_limit!(10 s).as_duration(), Duration::from_secs(10));
/// assert_eq!(options::time_limit!(2 min).as_duration(), Duration::from_secs(120));
/// assert_eq!(options::time_limit!(24 h), options::TimeLimit::MAX);
/// ```
///
/// ```compile_fail
/// let _zero = milp::options::time_limit!(0 ms);
/// ```
///
/// ```compile_fail
/// let _too_long = milp::options::time_limit!(25 h);
/// ```
#[macro_export]
macro_rules! time_limit {
    ($ms:literal ms) => {{
        const VALUE: $crate::options::TimeLimit = $crate::__private::time_limit_millis($ms);
        VALUE
    }};
    ($secs:literal s) => {{
        const VALUE: $crate::options::TimeLimit = $crate::__private::time_limit_secs($secs);
        VALUE
    }};
    ($mins:literal min) => {{
        const VALUE: $crate::options::TimeLimit = $crate::__private::time_limit_mins($mins);
        VALUE
    }};
    ($hours:literal h) => {{
        const VALUE: $crate::options::TimeLimit = $crate::__private::time_limit_hours($hours);
        VALUE
    }};
}

/// Compile-time checked [`ProofMemoryLimit`] literal (`MiB` or `GiB`).
///
/// Fails compilation if the limit lies outside `1 MiB ..= 64 GiB`.
///
/// ```
/// use milp::options;
///
/// assert_eq!(options::memory_limit!(64 MiB).as_bytes(), 64 << 20);
/// assert_eq!(options::memory_limit!(1 GiB).as_bytes(), 1 << 30);
/// ```
///
/// ```compile_fail
/// let _zero = milp::options::memory_limit!(0 MiB);
/// ```
///
/// ```compile_fail
/// let _too_big = milp::options::memory_limit!(65 GiB);
/// ```
#[macro_export]
macro_rules! memory_limit {
    ($mib:literal MiB) => {{
        const VALUE: $crate::options::ProofMemoryLimit = $crate::__private::proof_memory_mib($mib);
        VALUE
    }};
    ($gib:literal GiB) => {{
        const VALUE: $crate::options::ProofMemoryLimit = $crate::__private::proof_memory_gib($gib);
        VALUE
    }};
}

/// Compile-time checked [`TreeMemoryLimit`] literal (`MiB` or `GiB`).
///
/// Fails compilation if the limit lies outside `16 MiB ..= 256 GiB`.
///
/// ```
/// use milp::options;
///
/// assert_eq!(options::tree_memory_limit!(64 MiB).as_bytes(), 64 << 20);
/// assert_eq!(options::tree_memory_limit!(4 GiB), options::TreeMemoryLimit::DEFAULT);
/// ```
///
/// ```compile_fail
/// let _too_small = milp::options::tree_memory_limit!(8 MiB);
/// ```
///
/// ```compile_fail
/// let _too_big = milp::options::tree_memory_limit!(257 GiB);
/// ```
#[macro_export]
macro_rules! tree_memory_limit {
    ($mib:literal MiB) => {{
        const VALUE: $crate::options::TreeMemoryLimit = $crate::__private::tree_memory_mib($mib);
        VALUE
    }};
    ($gib:literal GiB) => {{
        const VALUE: $crate::options::TreeMemoryLimit = $crate::__private::tree_memory_gib($gib);
        VALUE
    }};
}

/// Compile-time checked [`ToleranceRatio`] literal (`numerator / denominator`).
///
/// Fails compilation if `denominator == 0` or `numerator > denominator`.
///
/// ```
/// use milp::options;
///
/// assert_eq!(options::tolerance_ratio!(2 / 100), options::tolerance_ratio!(1 / 50));
/// ```
///
/// ```compile_fail
/// let _div_zero = milp::options::tolerance_ratio!(1 / 0);
/// ```
///
/// ```compile_fail
/// let _gt_one = milp::options::tolerance_ratio!(3 / 2);
/// ```
#[macro_export]
macro_rules! tolerance_ratio {
    ($num:literal / $den:literal) => {{
        const VALUE: $crate::options::ToleranceRatio =
            $crate::__private::tolerance_ratio($num, $den);
        VALUE
    }};
}

#[doc(inline)]
pub use crate::{memory_limit, time_limit, tolerance_ratio, tree_memory_limit, work_ticks};

#[cfg(test)]
mod tests {
    use crate::{exec, model, options};

    #[test]
    fn options_fluent_builders_update_every_field() {
        let budget = options::Budget::Ticks(options::work_ticks!(12_345));
        let limit = options::time_limit!(15 s);
        let tree_mem = options::tree_memory_limit!(64 MiB);
        let level0 = model::LevelId::from_slot(0);
        let lvl_opts = options::LevelOptions::default()
            .with_budget(budget)
            .with_presolve(options::Presolve::Disabled)
            .with_cuts(options::Cuts::Off)
            .with_heuristics(options::Heuristics::Off);
        let workers = exec::WorkerCount::new(2).unwrap();
        let token = options::CancelToken::new();

        let opts = options::Options::default()
            .with_budget(budget)
            .with_time_limit(limit)
            .with_tree_memory(tree_mem)
            .with_presolve(options::Presolve::Disabled)
            .with_cuts(options::Cuts::Aggressive)
            .with_heuristics(options::Heuristics::Off)
            .with_warm_start_policy(options::WarmStartPolicy::IgnoreInvalid)
            .with_execution(exec::Execution::Dedicated(workers))
            .with_seed(42)
            .with_cancel(token.clone())
            .with_level_override(level0, lvl_opts.clone());

        assert_eq!(opts.budget, budget);
        assert_eq!(opts.time_limit, Some(limit));
        assert_eq!(opts.tree_memory, tree_mem);
        assert_eq!(opts.presolve, options::Presolve::Disabled);
        assert_eq!(opts.cuts, options::Cuts::Aggressive);
        assert_eq!(opts.heuristics, options::Heuristics::Off);
        assert_eq!(
            opts.warm_start_policy,
            options::WarmStartPolicy::IgnoreInvalid
        );
        assert_eq!(opts.execution.workers(), workers);
        assert_eq!(opts.seed, 42);
        assert!(opts.cancel.is_some());
        assert_eq!(opts.level_overrides.get(&level0), Some(&lvl_opts));
        assert_eq!(opts.without_time_limit().time_limit, None);

        let cert = options::CertifiedOptions::new(options::memory_limit!(16 MiB))
            .with_budget(budget)
            .with_time_limit(limit)
            .with_tree_memory(tree_mem)
            .with_execution(exec::Execution::Dedicated(workers))
            .with_seed(7)
            .with_cancel(token);
        assert_eq!(cert.budget, budget);
        assert_eq!(cert.time_limit, Some(limit));
        assert_eq!(cert.tree_memory, tree_mem);
        assert_eq!(cert.execution.workers(), workers);
        assert_eq!(cert.seed, 7);
        assert!(cert.cancel.is_some());
        assert_eq!(cert.without_time_limit().time_limit, None);
    }
}
