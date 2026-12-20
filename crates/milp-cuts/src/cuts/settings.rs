//! Cutting-plane separator parameters, pool controls, and smooth ROI stopping policy.
//!
//! Bridges validated [`milp_model::policy::CutsPolicy`] settings directly into per-family budgets,
//! orthogonality filters, two-pass numerical tightening triggers, and continuous work-normalized
//! dual-bound stopping rules.

use milp_core::clock;
use milp_core::problem::value;
use milp_model::kernel::cut;
use milp_model::policy;

/// Checked positive integer count used inside separator configuration fields.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PositiveCount(u32);

impl PositiveCount {
    /// Creates a validated positive count, clamping zero to `1`.
    #[must_use]
    pub const fn new(val: u32) -> Self {
        if val == 0 { Self(1) } else { Self(val) }
    }

    /// Returns the raw `u32` value.
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }

    /// Converts to `usize` safely.
    #[must_use]
    pub fn as_usize(self) -> usize {
        usize::try_from(self.0).unwrap_or(usize::MAX)
    }
}

/// Exact positive tolerance in parts-per-million (`val / 1_000_000`).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TolerancePpm(u32);

impl TolerancePpm {
    /// Creates a tolerance from parts per million (`>= 1`).
    #[must_use]
    pub const fn new(ppm: u32) -> Self {
        Self(if ppm == 0 { 1 } else { ppm })
    }

    /// Converts to approximate floating-point tolerance (`ppm * 1e-6`).
    #[must_use]
    pub fn approximate(self) -> f64 {
        f64::from(self.0) * 1e-6
    }
}

/// Bitmask enabling active separator families across [`cut::SeparatorSlot::ALL`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FamilyMask(u32);

impl FamilyMask {
    /// All nine canonical cutting-plane families enabled.
    pub const ALL: Self = Self(0x1ff);

    /// Wraps a raw `family_bits` mask restricted to the nine canonical family slots.
    #[must_use]
    pub const fn new(bits: u32) -> Self {
        Self(bits & Self::ALL.0)
    }

    /// Returns a copy with `slot` enabled cleanly.
    #[must_use]
    pub const fn with(self, slot: cut::SeparatorSlot) -> Self {
        Self(self.0 | (1_u32 << slot.bit()))
    }

    /// Returns a copy with `slot` disabled cleanly.
    #[must_use]
    pub const fn without(self, slot: cut::SeparatorSlot) -> Self {
        Self(self.0 & !(1_u32 << slot.bit()))
    }

    /// Returns `true` when `slot` is enabled in this mask.
    #[must_use]
    pub const fn contains(self, slot: cut::SeparatorSlot) -> bool {
        (self.0 & (1_u32 << slot.bit())) != 0
    }

    /// Returns the count of enabled families.
    #[must_use]
    pub const fn count(self) -> u32 {
        self.0.count_ones()
    }

    /// Returns raw bits.
    #[must_use]
    pub const fn bits(self) -> u32 {
        self.0
    }
}

/// Scope controlling tableau cut validity in Gomory separation.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum GomoryScope {
    /// Inherit global/level validity by consuming only global bounds and rows.
    Level,
    /// Permit branch-local bounds and cuts valid along the current subtree lineage.
    #[default]
    Node,
}

/// 0-1 knapsack cover separation parameters.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct KnapsackSettings {
    /// Enable variable upper/lower bound substitution prior to cover construction.
    pub bound_substitution: policy::Switch,
    /// LP proximity tolerance classifying variables fixed at zero/one (in ppm).
    pub fix_tol: TolerancePpm,
    /// Minimum cut efficacy required for acceptance.
    pub min_efficacy: value::Value,
    /// Maximum number of variables down-lifted from `F1`.
    pub max_f1: PositiveCount,
    /// Maximum minimal-cover size solved by exact dynamic programming.
    pub max_dp_cover: PositiveCount,
    /// Maximum dynamic-programming table RHS entries.
    pub max_dp_rhs: PositiveCount,
}

impl Default for KnapsackSettings {
    fn default() -> Self {
        Self {
            bound_substitution: policy::Switch::On,
            fix_tol: TolerancePpm::new(10),
            min_efficacy: value::Value::ratio(1, 1_000_000).unwrap_or(value::Value::ZERO),
            max_f1: PositiveCount::new(24),
            max_dp_cover: PositiveCount::new(64),
            max_dp_rhs: PositiveCount::new(256),
        }
    }
}

/// Complemented MIR and multi-row aggregation parameters.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MirSettings {
    /// Enable multi-row aggregation alongside single-row c-MIR.
    pub aggregation: policy::Switch,
    /// Minimum efficacy threshold.
    pub min_efficacy: value::Value,
    /// Maximum coefficient dynamism ratio admitted without repair.
    pub max_dynamism: u64,
}

impl Default for MirSettings {
    fn default() -> Self {
        Self {
            aggregation: policy::Switch::On,
            min_efficacy: value::Value::ratio(1, 10_000).unwrap_or(value::Value::ZERO),
            max_dynamism: 1_000_000,
        }
    }
}

/// Lifted generalized flow cover parameters.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FlowSettings {
    /// Maximum non-zeros on a base inequality considered for flow cover extraction.
    pub max_base_len: PositiveCount,
    /// Fractional binary tolerance (in ppm).
    pub fractional_tol: TolerancePpm,
    /// Minimum cut efficacy threshold.
    pub min_efficacy: value::Value,
    /// Maximum coefficient dynamism ratio admitted.
    pub max_dynamism: u64,
}

impl Default for FlowSettings {
    fn default() -> Self {
        Self {
            max_base_len: PositiveCount::new(256),
            fractional_tol: TolerancePpm::new(10),
            min_efficacy: value::Value::ratio(1, 10_000).unwrap_or(value::Value::ZERO),
            max_dynamism: 1_000_000,
        }
    }
}

/// Strong Chvátal-Gomory cut separation parameters.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct StrongCgSettings {
    /// Minimum cut efficacy threshold.
    pub min_efficacy: value::Value,
    /// Maximum coefficient dynamism ratio admitted.
    pub max_dynamism: u64,
}

impl Default for StrongCgSettings {
    fn default() -> Self {
        Self {
            min_efficacy: value::Value::ratio(1, 100).unwrap_or(value::Value::ZERO),
            max_dynamism: 1_000_000,
        }
    }
}

/// Clique, zero-half, strong-CG, and implied bound parameters.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct StructuralCutSettings {
    /// Minimum violation threshold for clique and implied cuts.
    pub min_violation: value::Value,
    /// Minimum efficacy threshold.
    pub min_efficacy: value::Value,
    /// Maximum base row support considered for zero-half and strong-CG passes.
    pub max_base_len: PositiveCount,
    /// Maximum Gaussian elimination matrix rows in zero-half separation.
    pub zerohalf_max_rows: PositiveCount,
}

impl Default for StructuralCutSettings {
    fn default() -> Self {
        Self {
            min_violation: value::Value::ratio(1, 10_000).unwrap_or(value::Value::ZERO),
            min_efficacy: value::Value::ratio(1, 10_000).unwrap_or(value::Value::ZERO),
            max_base_len: PositiveCount::new(512),
            zerohalf_max_rows: PositiveCount::new(256),
        }
    }
}

/// Gomory tableau fractionality, multiplier safety, and support parameters.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GomorySettings {
    /// Scope isolating node-local bounds vs. level-wide bounds.
    pub scope: GomoryScope,
    /// Minimum integer fractionality of basic variable (`ppm`).
    pub away: TolerancePpm,
    /// Minimum fractionality of normalized tableau RHS (`ppm`).
    pub away_rhs: TolerancePpm,
    /// Minimum multiplier share relative to peak multiplier (`ppm`).
    pub min_weight: TolerancePpm,
    /// Maximum number of fractional tableau rows probed per pass.
    pub candidates: PositiveCount,
    /// Target scaling bit depth for integer multiplier conversion.
    pub multiplier_bits: u32,
    /// Maximum multiplier ratio `max / min` permitted cleanly.
    pub weight_range: u64,
    /// Minimum cut efficacy threshold.
    pub min_efficacy: value::Value,
    /// Base non-zero support limit before smooth row-count bonus.
    pub max_support: PositiveCount,
    /// Maximum coefficient dynamism ratio admitted.
    pub max_range: u64,
}

impl Default for GomorySettings {
    fn default() -> Self {
        Self {
            scope: GomoryScope::Node,
            away: TolerancePpm::new(10_000),
            away_rhs: TolerancePpm::new(10_000),
            min_weight: TolerancePpm::new(100),
            candidates: PositiveCount::new(48),
            multiplier_bits: 20,
            weight_range: 10_000,
            min_efficacy: value::Value::ratio(1, 1_000_000).unwrap_or(value::Value::ZERO),
            max_support: PositiveCount::new(1_000),
            max_range: 1_000_000,
        }
    }
}

/// Localized lift-and-project disjunctive CGLP parameters.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CglpSettings {
    /// Maximum disjunctions solved per round.
    pub max_disjunctions: PositiveCount,
    /// Maximum pivots allotted per CGLP LP solve.
    pub max_pivots: PositiveCount,
    /// Maximum rows included in localized CGLP submatrix.
    pub max_rows: PositiveCount,
    /// Maximum columns included in localized CGLP submatrix.
    pub max_cols: PositiveCount,
    /// Minimum efficacy required to emit a CGLP cut.
    pub min_efficacy: value::Value,
    /// Maximum non-zero support permitted on emitted CGLP cut.
    pub max_support: PositiveCount,
    /// Maximum coefficient dynamism ratio admitted.
    pub max_dynamism: u64,
}

impl Default for CglpSettings {
    fn default() -> Self {
        Self {
            max_disjunctions: PositiveCount::new(8),
            max_pivots: PositiveCount::new(512),
            max_rows: PositiveCount::new(64),
            max_cols: PositiveCount::new(128),
            min_efficacy: value::Value::ratio(1, 1_000).unwrap_or(value::Value::ZERO),
            max_support: PositiveCount::new(128),
            max_dynamism: 1_000_000,
        }
    }
}

/// Adaptive tree-node cutting-plane policy settings derived from [`policy::CutsPolicy`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TreeCutSettings {
    /// Maximum normalized distance `(node_lb - best_bound) / norm` (in PPM) before separation
    /// smoothly shuts off.
    pub bound_distance_horizon_ppm: u32,
    /// Minimum continuous bound-proximity activation weight (in PPM) required to separate cuts.
    pub min_activation_weight_ppm: u32,
    /// Failure-streak backoff divisor (`stride = fail_streak / backoff_scale + 1`).
    pub backoff_scale: PositiveCount,
    /// Maximum node stride cap under per-family failure backoff.
    pub max_backoff_stride: PositiveCount,
    /// Efficacy exponential moving average smoothing factor (in PPM).
    pub ema_alpha_ppm: u32,
    /// Minimum smoothed efficacy EMA floor (in PPM) before applying extra backoff.
    pub min_ema_efficacy_ppm: u32,
    /// Target share of cumulative `NodeLp` work allotted to tree cuts (in PPM).
    pub work_share_ppm: u32,
    /// Baseline sub-tick work allowance floor before `NodeLp` work accumulates.
    pub work_share_floor_sub_ticks: u64,
    /// Row growth ratio relative to initial root LP (in per-mille, `2_000` = 2.0x) saturating bloat pressure.
    pub max_row_growth_milli: PositiveCount,
    /// Nonzero growth ratio relative to initial root LP (in per-mille, `2_500` = 2.5x) saturating bloat pressure.
    pub max_nnz_growth_milli: PositiveCount,
    /// Smooth average-row-nnz pivot governing intrinsic matrix density throttling.
    pub dense_row_nnz_pivot: PositiveCount,
}

impl Default for TreeCutSettings {
    fn default() -> Self {
        Self {
            bound_distance_horizon_ppm: 50_000,
            min_activation_weight_ppm: 50_000,
            backoff_scale: PositiveCount::new(2),
            max_backoff_stride: PositiveCount::new(64),
            ema_alpha_ppm: 250_000,
            min_ema_efficacy_ppm: 100,
            work_share_ppm: 62_500,
            work_share_floor_sub_ticks: clock::DetClock::work_units_to_sub_ticks(16_384),
            max_row_growth_milli: PositiveCount::new(1_400),
            max_nnz_growth_milli: PositiveCount::new(1_600),
            dense_row_nnz_pivot: PositiveCount::new(64),
        }
    }
}

/// Unified cutting-plane configuration constructed directly from [`policy::CutsPolicy`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CutSettings {
    /// Core solver cuts policy (strategy, ROI stopping, budgets, pool cap, tightening triggers).
    pub policy: policy::CutsPolicy,
    /// Decoded bitmask of enabled cutting-plane families.
    pub families: FamilyMask,
    /// Knapsack cover configuration.
    pub knapsack: KnapsackSettings,
    /// Complemented MIR configuration.
    pub mir: MirSettings,
    /// Generalized flow cover configuration.
    pub flow: FlowSettings,
    /// Strong Chvátal-Gomory configuration.
    pub strong_cg: StrongCgSettings,
    /// Clique, zero-half, strong-CG, and implied bound configuration.
    pub structural: StructuralCutSettings,
    /// Gomory tableau cut configuration.
    pub gomory: GomorySettings,
    /// Localized disjunctive CGLP configuration.
    pub cglp: CglpSettings,
    /// Adaptive tree-node cutting-plane settings.
    pub tree: TreeCutSettings,
}

impl Default for CutSettings {
    fn default() -> Self {
        Self::from_policy(policy::CutsPolicy::default())
    }
}

impl CutSettings {
    /// Derives full separator settings from [`policy::CutsPolicy`] obeying `strategy` intensity
    /// smoothly with zero discontinuous row-count blacklists.
    #[must_use]
    pub fn from_policy(policy: policy::CutsPolicy) -> Self {
        let mut tree = TreeCutSettings {
            work_share_floor_sub_ticks: (policy.work_cap_floor.sub_ticks() / 4)
                .max(clock::DetClock::work_units_to_sub_ticks(16_384)),
            ..TreeCutSettings::default()
        };
        let mut settings = Self {
            policy,
            families: FamilyMask::new(policy.family_bits),
            knapsack: KnapsackSettings::default(),
            mir: MirSettings::default(),
            flow: FlowSettings::default(),
            strong_cg: StrongCgSettings::default(),
            structural: StructuralCutSettings::default(),
            gomory: GomorySettings::default(),
            cglp: CglpSettings::default(),
            tree,
        };
        match policy.strategy {
            policy::CutStrategy::Conservative => {
                settings.gomory.candidates = PositiveCount::new(24);
                settings.cglp.max_disjunctions = PositiveCount::new(2);
                settings.knapsack.max_dp_cover = PositiveCount::new(16);
                tree.bound_distance_horizon_ppm = 25_000;
                tree.backoff_scale = PositiveCount::new(1);
                tree.work_share_ppm = 40_000;
            }
            policy::CutStrategy::Balanced => {}
            policy::CutStrategy::Aggressive => {
                settings.gomory.candidates = PositiveCount::new(128);
                settings.cglp.max_disjunctions = PositiveCount::new(16);
                settings.knapsack.max_dp_cover = PositiveCount::new(384);
                tree.bound_distance_horizon_ppm = 100_000;
                tree.backoff_scale = PositiveCount::new(3);
                tree.work_share_ppm = 125_000;
            }
            // `CutStrategy` is `#[non_exhaustive]`; retain balanced defaults outside debug builds.
            other => {
                debug_assert!(false, "unhandled CutStrategy variant: {other:?}");
            }
        }
        settings.tree = tree;

        settings
    }
}
