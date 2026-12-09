//! Cutting-plane separator enablement, numerical steering, selection, and pool purging settings.
//!
//! All configuration parameters affect separation effort, steering thresholds, and pool retention
//! only; cut validity rests strictly on exact integer and rational arithmetic.

use milp_core::model::ratio;

use crate::cut;

const STANDARD_COSINE: f64 = 0.90;
const ORTHOGONAL_COSINE: f64 = 0.75;
const PERMISSIVE_COSINE: f64 = 0.99;
const NEAR_BEST_SCORE_RATIO: f64 = 0.95;
const NEAR_BEST_COSINE_BONUS: f64 = 0.05;
const NEAR_BEST_COSINE_CAP: f64 = 0.98;
const MIN_COSINE_THRESHOLD: f64 = 0.1;
const MAX_COSINE_THRESHOLD: f64 = 0.99;

const fn const_ratio(numerator: u32, denominator: u32) -> ratio::Ratio {
    match ratio::Ratio::new(numerator, denominator) {
        Ok(r) => r,
        Err(_) => ratio::Ratio::ZERO,
    }
}

/// Bitmask selecting which of the nine [`cut::SeparatorSlot`] families are enabled.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FamilyMask {
    bits: u16,
}

impl Default for FamilyMask {
    fn default() -> Self {
        Self::standard()
    }
}

impl FamilyMask {
    /// Empty mask with all nine separator families disabled.
    #[must_use]
    pub const fn empty() -> Self {
        Self { bits: 0 }
    }

    /// Standard four row-based families (`Knapsack`, `Mir`, `Clique`, `ZeroHalf`).
    #[must_use]
    pub const fn standard() -> Self {
        Self::empty()
            .with(cut::SeparatorSlot::Knapsack)
            .with(cut::SeparatorSlot::Mir)
            .with(cut::SeparatorSlot::Clique)
            .with(cut::SeparatorSlot::ZeroHalf)
    }

    /// Full mask enabling all nine exact separator families including `Gomory` and `Cglp`.
    #[must_use]
    pub const fn all() -> Self {
        Self {
            bits: (1_u16 << cut::SEPARATOR_COUNT) - 1,
        }
    }

    /// Returns a copy with `slot` enabled.
    #[must_use]
    pub const fn with(self, slot: cut::SeparatorSlot) -> Self {
        Self {
            bits: self.bits | (1_u16 << slot.index()),
        }
    }

    /// Returns a copy with `slot` disabled.
    #[must_use]
    pub const fn without(self, slot: cut::SeparatorSlot) -> Self {
        Self {
            bits: self.bits & !(1_u16 << slot.index()),
        }
    }

    /// Returns `true` iff `slot` is enabled in this mask.
    #[must_use]
    pub const fn runs(self, slot: cut::SeparatorSlot) -> bool {
        (self.bits & (1_u16 << slot.index())) != 0
    }

    /// Returns `true` when no separator slot is enabled.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.bits == 0
    }
}

/// Checked positive integer count used for candidate caps, support limits, and round limits.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Count(u32);

impl Count {
    /// Minimum allowed count (`0`).
    pub const MIN: u32 = 0;
    /// Maximum allowed count (`u32::MAX`).
    pub const MAX: u32 = u32::MAX;

    /// Creates a [`Count`] from `value`.
    #[must_use]
    pub const fn new(value: u32) -> Self {
        Self(value)
    }

    /// Returns the underlying `u32` count.
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }

    /// Returns the count as `usize`.
    #[must_use]
    pub fn as_usize(self) -> usize {
        usize::try_from(self.0).unwrap_or(usize::MAX)
    }
}

/// Checked bit-width setting bounded to `[0, 126]` for safe `i128` shifts.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Bits(u32);

impl Bits {
    /// Minimum bit width (`0`).
    pub const MIN: u32 = 0;
    /// Maximum bit width (`126`) preserving signed `i128` powers of two.
    pub const MAX: u32 = 126;

    /// Creates a [`Bits`] clamped to `[MIN, MAX]`.
    #[must_use]
    pub const fn new(value: u32) -> Self {
        if value > Self::MAX {
            Self(Self::MAX)
        } else {
            Self(value)
        }
    }

    /// Returns the bit width.
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }

    /// Computes `2^bits` in `i128`.
    #[must_use]
    pub const fn power(self) -> i128 {
        1_i128 << self.0
    }
}

/// Positive integer ratio cap between largest and smallest coefficient magnitudes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Factor(u64);

impl Factor {
    /// Minimum factor (`1`).
    pub const MIN: u64 = 1;
    /// Maximum factor (`u64::MAX`).
    pub const MAX: u64 = u64::MAX;

    /// Creates a [`Factor`], clamping `0` up to `1`.
    #[must_use]
    pub const fn new(value: u64) -> Self {
        if value < Self::MIN {
            Self(Self::MIN)
        } else {
            Self(value)
        }
    }

    /// Returns the raw `u64` factor.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }

    /// Returns a floating-point approximation for steering checks.
    #[must_use]
    pub const fn approximate(self) -> f64 {
        self.0 as f64
    }
}

/// Age counter (in LP rounds or pool scans) for cut deactivation and retirement.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Age(u16);

impl Age {
    /// Minimum age (`0`).
    pub const MIN: u16 = 0;
    /// Maximum age (`u16::MAX`).
    pub const MAX: u16 = u16::MAX;

    /// Creates an [`Age`] initialized to `count`.
    #[must_use]
    pub const fn new(count: u16) -> Self {
        Self(count)
    }

    /// Returns the raw age count.
    #[must_use]
    pub const fn get(self) -> u16 {
        self.0
    }

    /// Returns the saturating incremented age.
    #[must_use]
    pub const fn older(self) -> Self {
        Self(self.0.saturating_add(1))
    }
}

/// Non-zero-denominator rational share `numerator / denominator`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Share {
    numerator: u32,
    denominator: u32,
}

impl Default for Share {
    fn default() -> Self {
        Self {
            numerator: 1,
            denominator: 10,
        }
    }
}

impl Share {
    /// Creates `numerator / denominator`, returning `None` when `denominator == 0`.
    #[must_use]
    pub const fn new(numerator: u32, denominator: u32) -> Option<Self> {
        if denominator == 0 {
            return None;
        }

        Some(Self {
            numerator,
            denominator,
        })
    }

    /// Creates `numerator / denominator`, clamping a zero denominator to `1`.
    #[must_use]
    pub const fn clamped(numerator: u32, denominator: u32) -> Self {
        Self {
            numerator,
            denominator: if denominator == 0 { 1 } else { denominator },
        }
    }

    /// Returns the numerator.
    #[must_use]
    pub const fn numerator(self) -> u32 {
        self.numerator
    }

    /// Returns the non-zero denominator.
    #[must_use]
    pub const fn denominator(self) -> u32 {
        self.denominator
    }

    /// Returns the floating-point ratio for steering.
    #[must_use]
    pub const fn as_f64(self) -> f64 {
        (self.numerator as f64) / (self.denominator as f64)
    }
}

/// Per-mille weights for multi-metric candidate cut scoring under [`ScoreRule::Weighted`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ScoreWeights {
    /// Weight on round-normalized Euclidean efficacy (per-mille, default `1_000`).
    pub efficacy_milli: u16,
    /// Weight on objective cosine parallelism `|c^T a| / (||c||_2 ||a||_2)` (per-mille, default `150`).
    pub obj_parallelism_milli: u16,
    /// Weight on integer-column support share (per-mille, default `150`).
    pub integral_support_milli: u16,
    /// Weight on non-bound-pinned movable support share (per-mille, default `100`).
    pub movable_support_milli: u16,
}

impl Default for ScoreWeights {
    fn default() -> Self {
        Self {
            efficacy_milli: 1_000,
            obj_parallelism_milli: 150,
            integral_support_milli: 150,
            movable_support_milli: 100,
        }
    }
}

impl ScoreWeights {
    /// Creates [`ScoreWeights`] with default multi-metric per-mille weights.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            efficacy_milli: 1_000,
            obj_parallelism_milli: 150,
            integral_support_milli: 150,
            movable_support_milli: 100,
        }
    }
}

/// Scoring rule used to rank candidate cuts before parallelism filtering.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ScoreRule {
    /// Euclidean violation divided by cut normal L2 norm.
    #[default]
    Efficacy,
    /// Euclidean efficacy weighted upward by integral-variable support share.
    Integral,
    /// Violation normalized only over coordinates strictly away from tightening bounds.
    Movable,
    /// Weighted linear combination of normalized efficacy, objective parallelism, integer support,
    /// and movable support.
    Weighted(ScoreWeights),
}

/// Parallelism filtering threshold policy between selected cuts.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ParallelPolicy {
    /// Keep cuts with cosine parallelism `<= 0.90` (or `<= 0.95` near the best score).
    #[default]
    Standard,
    /// Stricter orthogonality filter (`<= 0.75`).
    Orthogonal,
    /// Allow nearly parallel cuts unless identical (`<= 0.99`).
    Permissive,
}

impl ParallelPolicy {
    /// Returns the base cosine parallelism threshold in `(0.0, 1.0]`.
    #[must_use]
    pub const fn base_cosine(self) -> f64 {
        match self {
            Self::Standard => STANDARD_COSINE,
            Self::Orthogonal => ORTHOGONAL_COSINE,
            Self::Permissive => PERMISSIVE_COSINE,
        }
    }

    /// Returns `true` if `cosine` exceeds the scaled threshold for `(score, best)`.
    #[must_use]
    pub fn rejects(self, cosine: f64, score: f64, best: f64, max_cosine_scale: f64) -> bool {
        let base = if best > 0.0 && score >= NEAR_BEST_SCORE_RATIO * best {
            (self.base_cosine() + NEAR_BEST_COSINE_BONUS).min(NEAR_BEST_COSINE_CAP)
        } else {
            self.base_cosine()
        };
        let threshold = (base * max_cosine_scale).clamp(MIN_COSINE_THRESHOLD, MAX_COSINE_THRESHOLD);

        cosine > threshold
    }
}

/// Whether cut selection prefers one highest-scoring cut per fractional integer variable.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum PerColumnPolicy {
    /// Rank all distinct cuts globally by score and orthogonality.
    #[default]
    Off,
    /// Ensure at least one cut covers each distinct fractional integer column first.
    On,
}

/// Selection parameters controlling scoring, parallelism filtering, and round volume caps.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SelectionConfig {
    /// Candidate cut ranking rule.
    pub score: ScoreRule,
    /// Parallelism / orthogonality threshold policy.
    pub parallel: ParallelPolicy,
    /// Per-column coverage preference.
    pub per_column: PerColumnPolicy,
    /// Minimum Euclidean efficacy required for a cut to be considered.
    pub min_efficacy: ratio::Ratio,
    /// Maximum cuts selected per round (`0` disables selection).
    pub round_cap: Count,
    /// Maximum total active cuts kept in the pool (`0` means unbounded).
    pub pool_capacity: Count,
    /// Optional maximum coefficient dynamism (`max |a_j| / min |a_j|`) permitted for a candidate cut.
    pub max_dynamism: Option<Factor>,
    /// Optional minimum support-size floor applied to the problem-width cut support cap
    /// (`max(columns, min_support_cap)`). `None` disables support-cap filtering.
    pub min_support_cap: Option<Count>,
}

impl Default for SelectionConfig {
    fn default() -> Self {
        Self {
            score: ScoreRule::Integral,
            parallel: ParallelPolicy::Standard,
            per_column: PerColumnPolicy::Off,
            min_efficacy: const { const_ratio(1, 10_000) },
            round_cap: Count::new(64),
            pool_capacity: Count::new(4_096),
            max_dynamism: None,
            min_support_cap: None,
        }
    }
}

impl SelectionConfig {
    /// Creates a [`SelectionConfig`] with default parameters.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

/// Whether deactivated pool cuts are re-offered when violated at later LP optima.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ReofferMode {
    /// Do not re-offer deactivated cuts.
    Off,
    /// Re-offer violated deactivated cuts whose validity scope holds.
    #[default]
    On,
}

/// Whether newly appended cuts that are basic at their round's optimum are deactivated.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum CleanupMode {
    /// Keep newly appended basic cuts active.
    #[default]
    Off,
    /// Deactivate newly appended basic cuts before the next round.
    New,
}

/// Which pool scans increment a deactivated row's pool age.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum PoolAgeTrigger {
    /// Age only when the row is satisfied at the scanned LP point.
    #[default]
    NotViolated,
    /// Age whenever the row is not selected during a scan.
    NotSelected,
}

/// Aging, deactivation, re-offering, and retirement configuration for `CutPool`.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PurgeConfig {
    /// Whether newly appended basic cuts are cleaned up immediately.
    pub cleanup: CleanupMode,
    /// Optional consecutive-basic optimum count after which an active cut is parked.
    pub lp_age: Option<Age>,
    /// Whether parked/pooled cuts are re-offered when violated.
    pub reoffer: ReofferMode,
    /// Optional pool-scan age limit after which an unused pooled cut is retired/evicted.
    pub pool_age: Option<Age>,
    /// Initial pool age assigned when a cut is parked.
    pub start_age: Age,
    /// Which scans increment pool age.
    pub age_trigger: PoolAgeTrigger,
}

impl Default for PurgeConfig {
    fn default() -> Self {
        Self {
            cleanup: CleanupMode::Off,
            lp_age: Some(Age::new(4)),
            reoffer: ReofferMode::On,
            pool_age: Some(Age::new(8)),
            start_age: Age::new(0),
            age_trigger: PoolAgeTrigger::NotViolated,
        }
    }
}

impl PurgeConfig {
    /// Creates a [`PurgeConfig`] with standard aging and re-offering defaults.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

/// Which variable boxes a root Gomory pass complements from.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum GomoryScope {
    /// Measure from level-entry boxes so cuts remain valid across later levels.
    #[default]
    Level,
    /// Measure from active node boxes (local subtree validity if below root).
    Node,
}

/// Fractionality and candidate screening limits for Gomory mixed-integer cuts.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GomoryFractions {
    /// Minimum distance from integrality required for a basic integer variable.
    pub away: ratio::Ratio,
    /// Minimum fractional remainder distance required for a complemented RHS.
    pub away_rhs: ratio::Ratio,
    /// Maximum basic candidates attempted per tableau pass.
    pub candidates: Count,
    /// Box validity scope read by the Gomory separator.
    pub scope: GomoryScope,
}

/// Rationalization and dynamic-range limits on Gomory basis-inverse multipliers.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GomoryMultipliers {
    /// Minimum scaled row-multiplier share retained relative to the largest entry.
    pub min_weight: ratio::Ratio,
    /// Maximum ratio permitted between largest and smallest retained scaled multipliers.
    pub weight_range: Factor,
    /// Target bit width used when rationalizing basis-inverse multipliers.
    pub multiplier_bits: Bits,
    /// Maximum bound magnitude exponent (`2^bound_limit`) permitted when complementing.
    pub bound_limit: Bits,
}

/// Coefficient dynamism, support, and efficacy acceptance limits for emitted Gomory cuts.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GomoryCutLimits {
    /// Maximum dynamism (`max |a_j| / min |a_j|`) permitted on a derived cut.
    pub max_range: Factor,
    /// Maximum non-zero support permitted on a derived Gomory cut.
    pub max_support: Count,
    /// Minimum Euclidean efficacy required to keep a derived Gomory cut.
    pub min_efficacy: ratio::Ratio,
}

/// Numerical steering thresholds for Gomory mixed-integer tableau separation.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GomoryConfig {
    /// Fractionality, candidate cap, and validity scope rules.
    pub fractions: GomoryFractions,
    /// Multiplier rationalization weights and complementing bound limits.
    pub multipliers: GomoryMultipliers,
    /// Cut dynamism, support, and minimum efficacy filters.
    pub limits: GomoryCutLimits,
}

impl Default for GomoryConfig {
    fn default() -> Self {
        Self {
            fractions: GomoryFractions {
                away: const { const_ratio(1, 100) },
                away_rhs: const { const_ratio(1, 100) },
                candidates: Count::new(100),
                scope: GomoryScope::Level,
            },
            multipliers: GomoryMultipliers {
                min_weight: const { const_ratio(1, 10_000) },
                weight_range: Factor::new(10_000),
                multiplier_bits: Bits::new(20),
                bound_limit: Bits::new(30),
            },
            limits: GomoryCutLimits {
                max_range: Factor::new(1_000_000),
                max_support: Count::new(1_000),
                min_efficacy: const { const_ratio(1, 1_000_000) },
            },
        }
    }
}

impl GomoryConfig {
    /// Creates a [`GomoryConfig`] with default numerical tolerances.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

/// Selection mode for implied-bound cuts per column side.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ImpliedPerSide {
    /// Emit only the single tightest violated cut per column side.
    #[default]
    Tightest,
    /// Emit all violated implied-bound cuts per column side.
    All,
}

/// Configuration for implied-bound and variable-upper-bound cut separation.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ImpliedConfig {
    /// Number of violated cuts offered per column side.
    pub per_side: ImpliedPerSide,
    /// Minimum Euclidean efficacy required for an implied-bound cut.
    pub min_efficacy: ratio::Ratio,
    /// Maximum implied-bound cuts kept per round.
    pub per_round: Count,
}

impl Default for ImpliedConfig {
    fn default() -> Self {
        Self {
            per_side: ImpliedPerSide::Tightest,
            min_efficacy: const { const_ratio(1, 10_000) },
            per_round: Count::new(200),
        }
    }
}

impl ImpliedConfig {
    /// Creates an [`ImpliedConfig`] with default thresholds.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

/// Configuration for localized lift-and-project disjunctive (CGLP) separation.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CglpConfig {
    /// Maximum local submatrix rows per disjunction.
    pub max_rows: Count,
    /// Maximum local submatrix columns per disjunction.
    pub max_cols: Count,
    /// Deterministic dual simplex pivot limit per CGLP subproblem solve.
    pub max_pivots: Count,
    /// Consecutive zero-yield disjunctions before stopping the CGLP pass.
    pub stall_limit: Count,
    /// Maximum non-zero support permitted on an emitted CGLP cut.
    pub max_support: Count,
    /// Maximum coefficient dynamism permitted on an emitted CGLP cut.
    pub max_dynamism: Factor,
    /// Minimum fractionality distance from integer endpoints.
    pub min_frac: ratio::Ratio,
    /// Minimum Euclidean efficacy required for a CGLP cut.
    pub min_efficacy: ratio::Ratio,
}

impl Default for CglpConfig {
    fn default() -> Self {
        Self {
            max_rows: Count::new(64),
            max_cols: Count::new(160),
            max_pivots: Count::new(192),
            stall_limit: Count::new(6),
            max_support: Count::new(250),
            max_dynamism: Factor::new(1_000_000),
            min_frac: const { const_ratio(5, 100) },
            min_efficacy: const { const_ratio(1, 1_000) },
        }
    }
}

impl CglpConfig {
    /// Creates a [`CglpConfig`] with default submatrix and pivot limits.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

/// Configuration for lifted simple generalized flow cover separation.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FlowConfig {
    /// Maximum base inequality support length considered for flow extraction.
    pub max_base_len: Count,
    /// Minimum fractional distance from `{0, 1}` to treat a controlling binary as fractional.
    pub fractional_tol: ratio::Ratio,
    /// Maximum coefficient dynamism permitted on an emitted flow cover cut.
    pub max_dynamism: Factor,
    /// Minimum Euclidean efficacy required for an emitted flow cover cut.
    pub min_efficacy: ratio::Ratio,
}

impl Default for FlowConfig {
    fn default() -> Self {
        Self {
            max_base_len: Count::new(256),
            fractional_tol: const { const_ratio(1, 1_000_000) },
            max_dynamism: Factor::new(1_000_000),
            min_efficacy: const { const_ratio(1, 1_000) },
        }
    }
}

impl FlowConfig {
    /// Creates a [`FlowConfig`] with default thresholds.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

/// Controls variable upper/lower bound substitution into knapsack rows.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum BoundSubstitution {
    /// Substitute valid variable upper and lower bounds to expose linked binaries.
    #[default]
    Enabled,
    /// Only extract binary variables that appear directly in the base inequality.
    Disabled,
}

impl BoundSubstitution {
    /// Returns `true` when variable bound substitution is enabled.
    #[must_use]
    pub const fn is_enabled(self) -> bool {
        matches!(self, Self::Enabled)
    }
}

/// Configuration for lifted 0-1 knapsack cover separation.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct KnapsackConfig {
    /// Maximum minimal-cover cardinality handled by exact dynamic-programming lifting.
    pub max_dp_cover: Count,
    /// Maximum right-hand-side DP table length used when down-lifting fixed-at-one items.
    pub max_dp_rhs: Count,
    /// Maximum number of fixed-at-one variables down-lifted per candidate cover pass.
    pub max_f1: Count,
    /// Variable upper and lower bound substitution policy during knapsack extraction.
    pub bound_substitution: BoundSubstitution,
    /// Tolerance for classifying binary LP values near `0` or `1`.
    pub fix_tol: ratio::Ratio,
    /// Minimum Euclidean efficacy required for an emitted knapsack cover cut.
    pub min_efficacy: ratio::Ratio,
}

impl Default for KnapsackConfig {
    fn default() -> Self {
        Self {
            max_dp_cover: Count::new(256),
            max_dp_rhs: Count::new(1024),
            max_f1: Count::new(64),
            bound_substitution: BoundSubstitution::Enabled,
            fix_tol: const { const_ratio(1, 1_000_000) },
            min_efficacy: const { const_ratio(1, 1_000_000) },
        }
    }
}

impl KnapsackConfig {
    /// Creates a [`KnapsackConfig`] with default thresholds.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

/// Configuration for Letchford-Lodi strong Chvátal-Gomory separation.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct StrongCgConfig {
    /// Maximum distinct candidate divisors tested per reduced pure-integer row.
    pub max_divisors: Count,
    /// Maximum variable complementation flips tested per row.
    pub max_complements: Count,
    /// Minimum integer coefficient magnitude required to attempt strengthening.
    pub min_max_abs: Count,
    /// Minimum fractional remainder share from `{0, 1}` (`1 / remainder_denom`).
    pub remainder_denom: Count,
    /// Maximum coefficient dynamism permitted on an emitted strong-CG cut.
    pub max_dynamism: Factor,
    /// Minimum Euclidean efficacy required for an emitted strong-CG cut.
    pub min_efficacy: ratio::Ratio,
}

impl Default for StrongCgConfig {
    fn default() -> Self {
        Self {
            max_divisors: Count::new(25),
            max_complements: Count::new(8),
            min_max_abs: Count::new(3),
            remainder_denom: Count::new(20),
            max_dynamism: Factor::new(1_000_000),
            min_efficacy: const { const_ratio(1, 100) },
        }
    }
}

impl StrongCgConfig {
    /// Creates a [`StrongCgConfig`] with default thresholds.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

/// Complete cutting-plane separation, selection, and pool management configuration.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CutSettings {
    /// Enabled separator family bitmask.
    pub families: FamilyMask,
    /// Candidate selection and parallelism filtering parameters.
    pub selection: SelectionConfig,
    /// Pool aging, re-offering, and eviction parameters.
    pub purge: PurgeConfig,
    /// Gomory mixed-integer tableau settings.
    pub gomory: GomoryConfig,
    /// Implied-bound and VUB separator settings.
    pub implied: ImpliedConfig,
    /// Disjunctive lift-and-project (CGLP) separator settings.
    pub cglp: CglpConfig,
    /// Generalized flow cover separator settings.
    pub flow: FlowConfig,
    /// Strong Chvátal-Gomory separator settings.
    pub strong_cg: StrongCgConfig,
    /// Lifted 0-1 knapsack cover separator settings.
    pub knapsack: KnapsackConfig,
}

impl Default for CutSettings {
    fn default() -> Self {
        Self {
            families: FamilyMask::all(),
            selection: SelectionConfig::default(),
            purge: PurgeConfig::default(),
            gomory: GomoryConfig::default(),
            implied: ImpliedConfig::default(),
            cglp: CglpConfig::default(),
            flow: FlowConfig::default(),
            strong_cg: StrongCgConfig::default(),
            knapsack: KnapsackConfig::default(),
        }
    }
}

impl CutSettings {
    /// Creates default [`CutSettings`] with all nine exact separators enabled.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates [`CutSettings`] enabling only the four standard row-based families.
    #[must_use]
    pub fn standard() -> Self {
        Self {
            families: FamilyMask::standard(),
            ..Self::default()
        }
    }
}

#[cfg(test)]
mod tests {
    use milp_core::model::ratio;

    use crate::settings;

    #[test]
    fn default_ratios_match_exact_constructors() {
        let cfg = settings::CutSettings::default();

        assert_eq!(
            cfg.selection.min_efficacy,
            ratio::Ratio::new(1, 10_000).unwrap()
        );
        assert_eq!(
            cfg.gomory.fractions.away,
            ratio::Ratio::new(1, 100).unwrap()
        );
        assert_eq!(
            cfg.gomory.fractions.away_rhs,
            ratio::Ratio::new(1, 100).unwrap()
        );
        assert_eq!(
            cfg.gomory.multipliers.min_weight,
            ratio::Ratio::new(1, 10_000).unwrap()
        );
        assert_eq!(
            cfg.gomory.limits.min_efficacy,
            ratio::Ratio::new(1, 1_000_000).unwrap()
        );
        assert_eq!(
            cfg.implied.min_efficacy,
            ratio::Ratio::new(1, 10_000).unwrap()
        );
        assert_eq!(cfg.cglp.min_frac, ratio::Ratio::new(5, 100).unwrap());
        assert_eq!(cfg.cglp.min_efficacy, ratio::Ratio::new(1, 1_000).unwrap());
        assert_eq!(
            cfg.flow.fractional_tol,
            ratio::Ratio::new(1, 1_000_000).unwrap()
        );
        assert_eq!(cfg.flow.min_efficacy, ratio::Ratio::new(1, 1_000).unwrap());
        assert_eq!(
            cfg.strong_cg.min_efficacy,
            ratio::Ratio::new(1, 100).unwrap()
        );
        assert_eq!(
            cfg.knapsack.fix_tol,
            ratio::Ratio::new(1, 1_000_000).unwrap()
        );
        assert_eq!(
            cfg.knapsack.min_efficacy,
            ratio::Ratio::new(1, 1_000_000).unwrap()
        );
    }
}
