//! Fluent builders and presets for [`options::Strategy`], [`options::Runtime`],
//! [`options::Options`], [`options::LevelOptions`], and [`options::CertifiedOptions`].

use crate::{exec, model, options};

impl options::Strategy {
    /// Creates calibrated default solver strategy settings.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            presolve: options::Presolve::Enabled,
            cuts: options::Cuts::Standard,
            heuristics: options::Heuristics::Standard,
            warm_start_policy: options::WarmStartPolicy::Strict,
            pure_lp_dispatch: options::PureLpDispatch::Auto,
        }
    }

    /// Returns this strategy with primal heuristics disabled (`Heuristics::Off`).
    #[must_use]
    pub const fn search_only() -> Self {
        Self {
            heuristics: options::Heuristics::Off,
            ..Self::new()
        }
    }

    /// Returns this strategy with the primal presolve mode set.
    #[must_use]
    pub const fn with_presolve(mut self, presolve: options::Presolve) -> Self {
        self.presolve = presolve;
        self
    }

    /// Returns this strategy with the cutting-plane mode set.
    #[must_use]
    pub const fn with_cuts(mut self, cuts: options::Cuts) -> Self {
        self.cuts = cuts;
        self
    }

    /// Returns this strategy with the primal heuristic pipeline mode set.
    #[must_use]
    pub const fn with_heuristics(mut self, heuristics: options::Heuristics) -> Self {
        self.heuristics = heuristics;
        self
    }

    /// Returns this strategy with the warm-start validation `policy` set.
    #[must_use]
    pub const fn with_warm_start_policy(mut self, policy: options::WarmStartPolicy) -> Self {
        self.warm_start_policy = policy;
        self
    }

    /// Sets whether pure-continuous single-level models bypass branch-and-cut via dual simplex.
    #[must_use]
    pub const fn with_pure_lp_dispatch(mut self, dispatch: options::PureLpDispatch) -> Self {
        self.pure_lp_dispatch = dispatch;
        self
    }
}

impl options::Runtime {
    /// Creates default inline runtime settings (`Execution::Inline`, `seed = 0`, `cancel = None`).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            execution: exec::Execution::Inline,
            seed: 0,
            cancel: None,
        }
    }

    /// Returns this runtime configuration with the worker `execution` policy set.
    #[must_use]
    pub fn with_execution(mut self, execution: exec::Execution) -> Self {
        self.execution = execution;
        self
    }

    /// Returns this runtime configuration with the deterministic pseudo-random `seed` set.
    #[must_use]
    pub const fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Returns this runtime configuration with a cooperative cancellation `token` attached.
    #[must_use]
    pub fn with_cancel(mut self, token: exec::CancelToken) -> Self {
        self.cancel = Some(token);
        self
    }

    /// Returns this runtime configuration with any cooperative cancellation token cleared.
    #[must_use]
    pub fn without_cancel(mut self) -> Self {
        self.cancel = None;
        self
    }
}

impl options::Options {
    /// Creates default solver options (equivalent to [`options::Options::default()`]).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Calibrated branch-and-cut preset with primal heuristics disabled.
    #[must_use]
    pub fn search_only() -> Self {
        Self {
            strategy: options::Strategy::search_only(),
            ..Self::default()
        }
    }

    /// Convenience constructor for a certified proof run via [`options::CertifiedOptions::new`].
    #[must_use]
    pub const fn certified(proof_memory: options::ProofMemoryLimit) -> options::CertifiedOptions {
        options::CertifiedOptions::new(proof_memory)
    }

    /// Returns these options with the deterministic work `budget` set.
    ///
    /// ```
    /// use milp::options;
    ///
    /// let opts = options::Options::default()
    ///     .with_budget(options::Budget::Units(options::work_units!(10_000)))
    ///     .with_cuts(options::Cuts::Aggressive)
    ///     .with_presolve(options::Presolve::Disabled);
    /// assert_eq!(opts.strategy.cuts, options::Cuts::Aggressive);
    /// assert_eq!(opts.strategy.presolve, options::Presolve::Disabled);
    /// ```
    #[must_use]
    pub const fn with_budget(mut self, budget: options::Budget) -> Self {
        self.limits.budget = budget;
        self
    }

    /// Returns these options with a wall-clock safety-net `limit`.
    #[must_use]
    pub const fn with_time_limit(mut self, limit: options::TimeLimit) -> Self {
        self.limits.time_limit = Some(limit);
        self
    }

    /// Returns these options with the wall-clock safety-net limit cleared.
    #[must_use]
    pub const fn without_time_limit(mut self) -> Self {
        self.limits.time_limit = None;
        self
    }

    /// Returns these options with the branch-and-bound tree memory `limit` set.
    #[must_use]
    pub const fn with_tree_memory(mut self, limit: options::TreeMemoryLimit) -> Self {
        self.limits.tree_memory = limit;
        self
    }

    /// Returns these options with the primal presolve mode set.
    #[must_use]
    pub const fn with_presolve(mut self, presolve: options::Presolve) -> Self {
        self.strategy.presolve = presolve;
        self
    }

    /// Returns these options with the cutting-plane mode set.
    #[must_use]
    pub const fn with_cuts(mut self, cuts: options::Cuts) -> Self {
        self.strategy.cuts = cuts;
        self
    }

    /// Returns these options with the primal heuristic pipeline mode set.
    #[must_use]
    pub const fn with_heuristics(mut self, heuristics: options::Heuristics) -> Self {
        self.strategy.heuristics = heuristics;
        self
    }

    /// Returns these options with the warm-start validation `policy` set.
    #[must_use]
    pub const fn with_warm_start_policy(mut self, policy: options::WarmStartPolicy) -> Self {
        self.strategy.warm_start_policy = policy;
        self
    }

    /// Returns these options with the worker `execution` policy set.
    #[must_use]
    pub fn with_execution(mut self, execution: exec::Execution) -> Self {
        self.runtime.execution = execution;
        self
    }

    /// Returns these options with the deterministic pseudo-random `seed` set.
    #[must_use]
    pub const fn with_seed(mut self, seed: u64) -> Self {
        self.runtime.seed = seed;
        self
    }

    /// Returns these options with a cooperative cancellation `token` attached.
    #[must_use]
    pub fn with_cancel(mut self, token: exec::CancelToken) -> Self {
        self.runtime.cancel = Some(token);
        self
    }

    /// Returns these options with any cooperative cancellation token cleared.
    #[must_use]
    pub fn without_cancel(mut self) -> Self {
        self.runtime.cancel = None;
        self
    }

    /// Returns these options with per-level `overrides` inserted for `level`.
    #[must_use]
    pub fn with_level_override(
        mut self,
        level: model::LevelId,
        overrides: options::LevelOptions,
    ) -> Self {
        self.level_overrides.insert(level, overrides);
        self
    }

    /// Sets whether pure-continuous single-level models bypass branch-and-cut via dual simplex.
    #[must_use]
    pub const fn with_pure_lp_dispatch(mut self, dispatch: options::PureLpDispatch) -> Self {
        self.strategy.pure_lp_dispatch = dispatch;
        self
    }
}

impl options::LevelOptions {
    /// Creates an empty [`options::LevelOptions`] inheriting all base [`options::Options`] fields.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            budget: None,
            presolve: None,
            cuts: None,
            heuristics: None,
            unsettled_exact: options::UnsettledExactPolicy::Stop,
        }
    }

    /// Returns these per-level overrides with the work `budget` override set.
    #[must_use]
    pub const fn with_budget(mut self, budget: options::Budget) -> Self {
        self.budget = Some(budget);
        self
    }

    /// Returns these per-level overrides with the `presolve` override set.
    #[must_use]
    pub const fn with_presolve(mut self, presolve: options::Presolve) -> Self {
        self.presolve = Some(presolve);
        self
    }

    /// Returns these per-level overrides with the cutting-plane `cuts` override set.
    #[must_use]
    pub const fn with_cuts(mut self, cuts: options::Cuts) -> Self {
        self.cuts = Some(cuts);
        self
    }

    /// Returns these per-level overrides with the `heuristics` override set.
    #[must_use]
    pub const fn with_heuristics(mut self, heuristics: options::Heuristics) -> Self {
        self.heuristics = Some(heuristics);
        self
    }

    /// Returns these per-level overrides with the [`options::UnsettledExactPolicy`] set.
    #[must_use]
    pub const fn with_unsettled_exact(mut self, policy: options::UnsettledExactPolicy) -> Self {
        self.unsettled_exact = policy;
        self
    }
}

impl options::CertifiedOptions {
    /// Creates certified solve options with the given per-level proof memory cap and unlimited
    /// deterministic work budget.
    #[must_use]
    pub const fn new(proof_memory: options::ProofMemoryLimit) -> Self {
        Self {
            proof_memory,
            budget: options::Budget::Unlimited,
            time_limit: None,
            tree_memory: options::TreeMemoryLimit::DEFAULT,
            execution: exec::Execution::Inline,
            seed: 0,
            cancel: None,
        }
    }

    /// Returns these certified options with the deterministic work `budget` set.
    #[must_use]
    pub const fn with_budget(mut self, budget: options::Budget) -> Self {
        self.budget = budget;
        self
    }

    /// Returns these certified options with a wall-clock safety-net `limit`.
    #[must_use]
    pub const fn with_time_limit(mut self, limit: options::TimeLimit) -> Self {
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
    pub const fn with_tree_memory(mut self, limit: options::TreeMemoryLimit) -> Self {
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
    pub fn with_cancel(mut self, token: exec::CancelToken) -> Self {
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

impl Default for options::CertifiedOptions {
    fn default() -> Self {
        Self::new(options::ProofMemoryLimit::DEFAULT)
    }
}
