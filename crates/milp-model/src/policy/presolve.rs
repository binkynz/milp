//! Primal presolve budget, aggregation, and indicator sub-policies.

/// Round-budget, effort-scaling, and diminishing-returns pacing for presolve.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct PresolveBudgetPolicy {
    /// Maximum reduction passes per presolve cycle.
    pub rounds: super::PositiveCount,
    /// Minimum completed presolve rounds before `least_removed_per_mille` stops further rounds.
    pub min_rounds_before_least: super::PositiveCount,
    /// Multiplicative effort budget relative to problem nonzeros.
    pub effort_factor: super::PositiveCount,
    /// Smooth per-round effort decay threshold controlling extra passes without
    /// hard matrix-dimension discontinuities.
    pub effort_decay_per_mille: super::PerMille,
    /// Minimum nonzero reduction per mille treated as substantial progress.
    pub least_removed_per_mille: super::PerMille,
}

impl Default for PresolveBudgetPolicy {
    fn default() -> Self {
        Self {
            rounds: super::PositiveCount::const_new(32),
            min_rounds_before_least: super::PositiveCount::const_new(2),
            effort_factor: super::PositiveCount::const_new(16),
            effort_decay_per_mille: super::PerMille::const_clamped(500),
            least_removed_per_mille: super::PerMille::const_clamped(100),
        }
    }
}

/// Fill and numerical dynamism limits governing equality aggregation.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct PresolveAggregatePolicy {
    /// Cumulative net nonzero fill budget in per-mille of initial live nonzeros for
    /// Markowitz multi-term equality aggregation (`200` = `+20%` net fill).
    pub fill_per_mille: super::PerMille,
    /// Maximum pivot-to-partner coefficient dynamism ratio permitted during equality aggregation.
    pub max_dynamism: super::PositiveU64,
}

impl Default for PresolveAggregatePolicy {
    fn default() -> Self {
        Self {
            fill_per_mille: super::PerMille::const_clamped(200),
            max_dynamism: super::PositiveU64::const_new(1_000_000),
        }
    }
}

/// Indicator constraint presolve strategy carrying parameters only for active modes.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum IndicatorPresolve {
    /// Leave indicator constraints untouched during presolve.
    Off,
    /// Normalize trivial fixed indicators only.
    Basic,
    /// Run full multi-phase implication compression, global lock accounting,
    /// residual activity tightening, and conditional Big-M dual shadowing.
    SixPhase {
        /// Numeric Big-M conditioning cap permitting optional linear shadow rows.
        big_m_numeric_limit: super::PositiveU64,
    },
}

impl IndicatorPresolve {
    /// Default numeric Big-M conditioning cap used in [`Self::SixPhase`].
    pub const DEFAULT_BIG_M_NUMERIC_LIMIT: super::PositiveU64 =
        super::PositiveU64::const_new(1_000_000);

    /// Returns the mode tag matching this configuration.
    #[must_use]
    pub const fn mode(self) -> super::IndicatorPresolveMode {
        match self {
            Self::Off => super::IndicatorPresolveMode::Off,
            Self::Basic => super::IndicatorPresolveMode::Basic,
            Self::SixPhase { .. } => super::IndicatorPresolveMode::SixPhase,
        }
    }

    /// Returns the configured Big-M conditioning cap when running [`Self::SixPhase`].
    #[must_use]
    pub const fn big_m_numeric_limit(self) -> Option<super::PositiveU64> {
        match self {
            Self::SixPhase {
                big_m_numeric_limit,
            } => Some(big_m_numeric_limit),
            Self::Off | Self::Basic => None,
        }
    }
}

impl Default for IndicatorPresolve {
    fn default() -> Self {
        Self::SixPhase {
            big_m_numeric_limit: Self::DEFAULT_BIG_M_NUMERIC_LIMIT,
        }
    }
}

/// Primal presolve and constraint-normalization policy.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct PresolvePolicy {
    /// Master switch for presolve execution prior to LP solving.
    pub enabled: super::Switch,
    /// Round-budget, effort-scaling, and diminishing-returns pacing parameters.
    pub budget: PresolveBudgetPolicy,
    /// Coefficient tightening and probing domain strengthening toggle.
    pub strengthen: super::Switch,
    /// Clique, GUB, and implication graph extraction toggle.
    pub structure: super::Switch,
    /// Indicator normalization and multi-phase tightening strategy.
    pub indicator: IndicatorPresolve,
    /// Markowitz equality aggregation fill and dynamism bounds.
    pub aggregate: PresolveAggregatePolicy,
    /// Adaptive return-on-investment work-budget scaling during binary probing and cover passes.
    pub probing_roi: super::Switch,
    /// Solve disconnected trivial component blocks directly in exact arithmetic during presolve.
    pub trivial_block_solve: super::Switch,
    /// Retain partial reductions cleanly without destructive rollbacks.
    pub partial_crush_no_rollback: super::Switch,
}
