//! Cutting-plane budget, tail-off, and numerical conditioning sub-policies.

/// Dual-progress tail-off and stagnation stopping parameters for cut rounds.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct CutTailOffPolicy {
    /// Scale-aware stopping strategy preventing root stalls without row cliffs.
    pub mode: super::CutTailOffMode,
    /// Minimum relative dual gap closure per pass (in PPM) before tail-off.
    pub rel_ppm: super::RatioPpm,
    /// Consecutive stagnant rounds escalating strategy or concluding cleanly.
    pub stagnation_rounds: super::PositiveCount,
}

impl Default for CutTailOffPolicy {
    fn default() -> Self {
        Self {
            mode: super::CutTailOffMode::ScaleAwareRelative,
            rel_ppm: super::RatioPpm::const_clamped(1_000),
            stagnation_rounds: super::PositiveCount::const_new(3),
        }
    }
}

/// Per-pass admission and deterministic work budget controls for cut separation.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct CutBudgetPolicy {
    /// Maximum cuts admitted per separation pass.
    pub cuts_cap: super::PositiveCount,
    /// Nonzero budget multiplier bounding cumulative cut density.
    pub nnz_mult: super::PositiveCount,
    /// Root LP work multiplier bounding cutting-plane deterministic budget.
    pub work_cap_multiple: super::PositiveCount,
    /// Minimum deterministic work floor granted to root cutting planes.
    pub work_cap_floor: super::DetBudget,
}

impl Default for CutBudgetPolicy {
    fn default() -> Self {
        Self {
            cuts_cap: super::PositiveCount::const_new(64),
            nnz_mult: super::PositiveCount::const_new(8),
            work_cap_multiple: super::PositiveCount::const_new(2),
            work_cap_floor: super::DetBudget::from_ticks(64),
        }
    }
}

/// Numerical conditioning thresholds protecting cut tightening and parallel roots.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct CutNumericPolicy {
    /// Numeric coefficient trigger for two-pass rational coefficient tightening.
    pub tighten_pass_trigger_coeff: super::PositiveU64,
    /// Numeric matrix dynamism threshold protecting parallel root solves.
    pub wide_dynamism_guard: super::PositiveU64,
}

impl Default for CutNumericPolicy {
    fn default() -> Self {
        Self {
            tighten_pass_trigger_coeff: super::PositiveU64::const_new(10_000),
            wide_dynamism_guard: super::PositiveU64::const_new(100_000),
        }
    }
}

/// Cutting-plane generation, orthogonality filtering, and smooth tail-off policy.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct CutsPolicy {
    /// Master switch enabling cutting-plane separation.
    pub enabled: super::Switch,
    /// Overall separation intensity mode.
    pub strategy: super::CutStrategy,
    /// Bitmask enabling active separator families across the canonical pipeline.
    pub family_bits: u32,
    /// Enable exact dual/reduced-cost fixing during root separation passes.
    pub root_fixing: super::Switch,
    /// Maximum root cutting-plane rounds.
    pub root_rounds: super::BoundCount,
    /// Maximum tree-node cutting-plane rounds at eligible nodes.
    pub node_rounds: super::BoundCount,
    /// Minimum cosine orthogonality threshold in per mille.
    pub min_ortho_per_mille: super::PerMille,
    /// Dual-progress tail-off and stagnation controls.
    pub tail_off: CutTailOffPolicy,
    /// Per-pass cut admission and deterministic work budget controls.
    pub budget: CutBudgetPolicy,
    /// Numerical tightening and dynamism conditioning thresholds.
    pub numeric: CutNumericPolicy,
    /// Maximum active and pooled inequalities retained simultaneously.
    pub pool_capacity: super::PositiveCount,
}

impl Default for CutsPolicy {
    fn default() -> Self {
        Self {
            enabled: super::Switch::On,
            strategy: super::CutStrategy::Balanced,
            family_bits: 0x0ff,
            root_fixing: super::Switch::On,
            root_rounds: super::BoundCount::const_new(24),
            node_rounds: super::BoundCount::const_new(1),
            min_ortho_per_mille: super::PerMille::const_clamped(100),
            tail_off: CutTailOffPolicy::default(),
            budget: CutBudgetPolicy::default(),
            numeric: CutNumericPolicy::default(),
            pool_capacity: super::PositiveCount::const_new(super::DEFAULT_POOL_CAPACITY),
        }
    }
}
