//! Presolve configuration, validated size-based work caps, and stage toggles.
//!
//! # References
//!
//! - Tobias Achterberg, Robert E. Bixby, Zonghao Gu, Edward Rothberg, Dieter Weninger (2020).
//!   Presolve reductions in mixed integer programming. INFORMS Journal on Computing 32(2):473-506.
//! - Erling D. Andersen, Knud D. Andersen (1995). Presolving in linear programming. Mathematical
//!   Programming 71(2):221-245.

use std::fmt;

use thiserror::Error;

use crate::scheduler;

/// Validated maximum round count for primal presolve.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Rounds(u32);

impl Rounds {
    /// Minimum permitted round cap (`1`).
    pub const MIN: u32 = 1;
    /// Maximum permitted round cap (`1_024`).
    pub const MAX: u32 = 1_024;
    /// Default primal presolve round cap (`32`).
    pub const DEFAULT: Self = Self(32);

    /// Constructs a validated round cap within `[MIN, MAX]`.
    pub const fn new(value: u32) -> Result<Self, SettingsError> {
        if value < Self::MIN || value > Self::MAX {
            return Err(SettingsError::RoundsOutOfRange { value });
        }

        Ok(Self(value))
    }

    /// Returns the underlying `u32` round count.
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }
}

impl Default for Rounds {
    fn default() -> Self {
        Self::DEFAULT
    }
}

impl fmt::Display for Rounds {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}", self.0)
    }
}

/// Validated nonzero-matrix pass multiplier bounding total primal presolve entries.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Effort(u32);

impl Effort {
    /// Minimum permitted pass multiplier (`1`).
    pub const MIN: u32 = 1;
    /// Maximum permitted pass multiplier (`1_024`).
    pub const MAX: u32 = 1_024;
    /// Default primal presolve pass multiplier (`24`).
    pub const DEFAULT: Self = Self(24);

    /// Constructs a validated effort multiplier within `[MIN, MAX]`.
    pub const fn new(value: u32) -> Result<Self, SettingsError> {
        if value < Self::MIN || value > Self::MAX {
            return Err(SettingsError::EffortOutOfRange { value });
        }

        Ok(Self(value))
    }

    /// Returns the underlying `u32` effort multiplier.
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }
}

impl Default for Effort {
    fn default() -> Self {
        Self::DEFAULT
    }
}

impl fmt::Display for Effort {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}", self.0)
    }
}

/// Validated minimum share of nonzeros removed (in thousandths) required to accept a plain
/// reduction.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LeastRemovedPerMille(u32);

impl LeastRemovedPerMille {
    /// Minimum threshold (`0` = accept any reduction).
    pub const MIN: u32 = 0;
    /// Maximum threshold (`1_000` = require 100% removal).
    pub const MAX: u32 = 1_000;
    /// Default threshold (`20` = 2.0% of nonzeros).
    pub const DEFAULT: Self = Self(20);

    /// Constructs a validated acceptance threshold within `[0, 1_000]`.
    pub const fn new(value: u32) -> Result<Self, SettingsError> {
        if value > Self::MAX {
            return Err(SettingsError::ThresholdOutOfRange { value });
        }

        Ok(Self(value))
    }

    /// Returns the underlying per-mille threshold.
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }
}

impl Default for LeastRemovedPerMille {
    fn default() -> Self {
        Self::DEFAULT
    }
}

impl fmt::Display for LeastRemovedPerMille {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}‰", self.0)
    }
}

/// Validated comparison multiplier bounding per-pass column comparisons in the column stage.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ColumnReach(u32);

impl ColumnReach {
    /// Minimum permitted reach multiplier (`1`).
    pub const MIN: u32 = 1;
    /// Maximum permitted reach multiplier (`256`).
    pub const MAX: u32 = 256;
    /// Default reach multiplier (`4`).
    pub const DEFAULT: Self = Self(4);

    /// Constructs a validated reach multiplier within `[MIN, MAX]`.
    pub const fn new(value: u32) -> Result<Self, SettingsError> {
        if value < Self::MIN || value > Self::MAX {
            return Err(SettingsError::ReachOutOfRange { value });
        }

        Ok(Self(value))
    }

    /// Returns the underlying `u32` reach multiplier.
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }
}

impl Default for ColumnReach {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Errors returned when constructing validated presolve settings.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum SettingsError {
    /// Round cap fell outside `[Rounds::MIN, Rounds::MAX]`.
    #[error("round cap {value} is outside [1, 1024]")]
    RoundsOutOfRange {
        /// Supplied value.
        value: u32,
    },
    /// Effort multiplier fell outside `[Effort::MIN, Effort::MAX]`.
    #[error("effort multiplier {value} is outside [1, 1024]")]
    EffortOutOfRange {
        /// Supplied value.
        value: u32,
    },
    /// Acceptance threshold exceeded `1_000` per-mille.
    #[error("removal threshold {value} exceeds 1000 per-mille")]
    ThresholdOutOfRange {
        /// Supplied value.
        value: u32,
    },
    /// Column comparison reach multiplier fell outside `[ColumnReach::MIN, ColumnReach::MAX]`.
    #[error("column reach {value} is outside [1, 256]")]
    ReachOutOfRange {
        /// Supplied value.
        value: u32,
    },
    /// Clique extraction table limit fell outside `[CliqueLimit::MIN, CliqueLimit::MAX]`.
    #[error("clique table limit {value} is outside [64, 1048576]")]
    CliqueLimitOutOfRange {
        /// Supplied value.
        value: usize,
    },
    /// Entry floor fell outside `[EntryFloor::MIN, EntryFloor::MAX]`.
    #[error("entry floor {value} is outside [1, 1048576]")]
    EntryFloorOutOfRange {
        /// Supplied value.
        value: u64,
    },
    /// Incremental sweep/rebuild cap fell outside `[IncrementalCap::MIN, IncrementalCap::MAX]`.
    #[error("incremental cap {value} is outside [1, 64]")]
    IncrementalCapOutOfRange {
        /// Supplied value.
        value: u32,
    },
    /// Floating-point prescreen bit bound fell outside `[PrescreenBits::MIN, PrescreenBits::MAX]`.
    #[error("prescreen bit bound {value} is outside [16, 52]")]
    PrescreenBitsOutOfRange {
        /// Supplied value.
        value: u32,
    },
}

/// Validated cap for bounded incremental presolve sweeps and clique-table rebuild rounds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct IncrementalCap(u32);

impl IncrementalCap {
    /// Minimum permitted incremental sweep/rebuild cap (`1`).
    pub const MIN: u32 = 1;
    /// Maximum permitted incremental sweep/rebuild cap (`64`).
    pub const MAX: u32 = 64;
    /// Default incremental sweep/rebuild cap (`2`).
    pub const DEFAULT: Self = Self(2);

    /// Constructs a validated incremental cap within `[MIN, MAX]`.
    pub const fn new(value: u32) -> Result<Self, SettingsError> {
        if value < Self::MIN || value > Self::MAX {
            return Err(SettingsError::IncrementalCapOutOfRange { value });
        }

        Ok(Self(value))
    }

    /// Returns the underlying `u32` cap.
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }
}

impl Default for IncrementalCap {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Validated bit-width limit for exact-safe `f64` divisibility pre-screening prior to `i128` `%`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PrescreenBits(u32);

impl PrescreenBits {
    /// Minimum permitted bit bound (`16`).
    pub const MIN: u32 = 16;
    /// Maximum permitted bit bound (`52`).
    pub const MAX: u32 = 52;
    /// Default bit bound (`40`, leaving >= 12 bits of ULP margin under IEEE 754 `f64`).
    pub const DEFAULT: Self = Self(40);

    /// Constructs a validated bit bound within `[MIN, MAX]`.
    pub const fn new(value: u32) -> Result<Self, SettingsError> {
        if value < Self::MIN || value > Self::MAX {
            return Err(SettingsError::PrescreenBitsOutOfRange { value });
        }

        Ok(Self(value))
    }

    /// Returns the maximum exact `i128` magnitude permitted in `f64` pre-screening (`2^bits`).
    #[must_use]
    pub const fn max_abs(self) -> i128 {
        1_i128 << self.0
    }
}

impl Default for PrescreenBits {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Typed limits controlling incremental presolve sweeps, clique rebuild frequency, and
/// arithmetic pre-screening.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct IncrementalSettings {
    /// Maximum coefficient-tightening sweeps per row (`1..=64`, default `2`).
    pub coeff_tighten_sweeps: IncrementalCap,
    /// Maximum rounds permitted to rebuild the round-local `CliqueTable`/`ImplicationGraph` (`1..=64`, default `2`).
    pub clique_rebuild_rounds: IncrementalCap,
    /// Bit bound for exact-safe `f64` divisibility pre-screening (`16..=52`, default `40`).
    pub prescreen_bits: PrescreenBits,
}

impl IncrementalSettings {
    /// Constructs [`IncrementalSettings`] from validated sweep, rebuild, and prescreen caps.
    #[must_use]
    pub const fn new(
        coeff_tighten_sweeps: IncrementalCap,
        clique_rebuild_rounds: IncrementalCap,
        prescreen_bits: PrescreenBits,
    ) -> Self {
        Self {
            coeff_tighten_sweeps,
            clique_rebuild_rounds,
            prescreen_bits,
        }
    }
}

/// Validated maximum number of cliques extracted per presolve round.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CliqueLimit(usize);

impl CliqueLimit {
    /// Minimum permitted clique extraction cap (`64`).
    pub const MIN: usize = 64;
    /// Maximum permitted clique extraction cap (`1_048_576`).
    pub const MAX: usize = 1_048_576;
    /// Default clique extraction cap (`32_768`).
    pub const DEFAULT: Self = Self(32_768);

    /// Constructs a validated clique extraction cap within `[MIN, MAX]`.
    pub const fn new(value: usize) -> Result<Self, SettingsError> {
        if value < Self::MIN || value > Self::MAX {
            return Err(SettingsError::CliqueLimitOutOfRange { value });
        }

        Ok(Self(value))
    }

    /// Returns the underlying `usize` cap.
    #[must_use]
    pub const fn get(self) -> usize {
        self.0
    }
}

impl Default for CliqueLimit {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Validated minimum matrix entry budget floor for primal presolve.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct EntryFloor(u64);

impl EntryFloor {
    /// Minimum permitted entry floor (`1`).
    pub const MIN: u64 = 1;
    /// Maximum permitted entry floor (`1_048_576`).
    pub const MAX: u64 = 1_048_576;
    /// Default entry floor (`2_048`).
    pub const DEFAULT: Self = Self(2_048);

    /// Constructs a validated entry floor within `[MIN, MAX]`.
    pub const fn new(value: u64) -> Result<Self, SettingsError> {
        if value < Self::MIN || value > Self::MAX {
            return Err(SettingsError::EntryFloorOutOfRange { value });
        }

        Ok(Self(value))
    }

    /// Returns the underlying `u64` floor.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }
}

impl Default for EntryFloor {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Enable/disable switch for per-pass yield throttling across rounds.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum YieldGateMode {
    /// Run passes without adaptive yield throttling (only hard round/entry caps apply).
    Off,
    /// Throttle unproductive passes via [`scheduler::YieldController`] and [`Caps::least`].
    #[default]
    On,
}

/// Typed throttling, yield, and work-floor settings for primal presolve passes.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct YieldSettings {
    /// Whether per-pass yield throttling and round-progress gating are active.
    pub gate: YieldGateMode,
    /// Minimum completed rounds before [`Caps::enough`] can stop further rounds (`2` runs rounds 0 and 1).
    pub min_rounds_before_least: Rounds,
    /// Maximum fixpoint clean/activity iterations per round.
    pub fixpoint_rounds: Rounds,
    /// Minimum matrix entry budget floor across all rounds.
    pub entry_floor: EntryFloor,
    /// Maximum cliques extracted per round.
    pub clique_limit: CliqueLimit,
    /// Effort specification for empty-column fixing.
    pub empty_columns: scheduler::EffortSpec,
    /// Effort specification for row GCD scaling.
    pub row_gcd: scheduler::EffortSpec,
    /// Effort specification for implied-integer detection.
    pub implied_integers: scheduler::EffortSpec,
    /// Effort specification for indicator constraint propagation and complementary pairing.
    pub indicators: scheduler::EffortSpec,
    /// Effort specification for binary coefficient strengthening.
    pub coefficient_strengthen: scheduler::EffortSpec,
    /// Effort specification for parallel-row merging.
    pub parallel_rows: scheduler::EffortSpec,
    /// Effort specification for clique extraction and clique bound tightening.
    pub clique_extract: scheduler::EffortSpec,
    /// Effort specification for implication graph population.
    pub implication_graph: scheduler::EffortSpec,
    /// Effort specification for binary variable probing.
    pub probe: scheduler::EffortSpec,
    /// Effort specification for SCC equivalence harvesting.
    pub scc: scheduler::EffortSpec,
    /// Effort specification for equality substitution.
    pub doubleton_substitute: scheduler::EffortSpec,
    /// Effort specification for column-stage reductions.
    pub column_stage: scheduler::EffortSpec,
}

impl Default for YieldSettings {
    fn default() -> Self {
        Self {
            gate: YieldGateMode::On,
            min_rounds_before_least: const {
                match Rounds::new(2) {
                    Ok(r) => r,
                    Err(_) => Rounds::DEFAULT,
                }
            },
            fixpoint_rounds: const {
                match Rounds::new(8) {
                    Ok(r) => r,
                    Err(_) => Rounds::DEFAULT,
                }
            },
            entry_floor: EntryFloor::DEFAULT,
            clique_limit: CliqueLimit::DEFAULT,
            empty_columns: scheduler::PassKind::EmptyColumns.default_spec(),
            row_gcd: scheduler::PassKind::RowGcd.default_spec(),
            implied_integers: scheduler::PassKind::ImpliedIntegers.default_spec(),
            indicators: scheduler::PassKind::Indicators.default_spec(),
            coefficient_strengthen: scheduler::PassKind::CoefficientStrengthen.default_spec(),
            parallel_rows: scheduler::PassKind::ParallelRows.default_spec(),
            clique_extract: scheduler::PassKind::CliqueExtract.default_spec(),
            implication_graph: scheduler::PassKind::ImplicationGraph.default_spec(),
            probe: scheduler::PassKind::Probe.default_spec(),
            scc: scheduler::PassKind::Scc.default_spec(),
            doubleton_substitute: scheduler::PassKind::DoubletonSubstitute.default_spec(),
            column_stage: scheduler::PassKind::ColumnStage.default_spec(),
        }
    }
}

impl YieldSettings {
    /// Returns the [`scheduler::EffortSpec`] configured for `kind`.
    #[must_use]
    pub const fn spec_for(self, kind: scheduler::PassKind) -> scheduler::EffortSpec {
        match kind {
            scheduler::PassKind::PrimalFixpoint => {
                scheduler::PassKind::PrimalFixpoint.default_spec()
            }
            scheduler::PassKind::EmptyColumns => self.empty_columns,
            scheduler::PassKind::RowGcd => self.row_gcd,
            scheduler::PassKind::ImpliedIntegers => self.implied_integers,
            scheduler::PassKind::Indicators => self.indicators,
            scheduler::PassKind::CoefficientStrengthen => self.coefficient_strengthen,
            scheduler::PassKind::ParallelRows => self.parallel_rows,
            scheduler::PassKind::CliqueExtract => self.clique_extract,
            scheduler::PassKind::ImplicationGraph => self.implication_graph,
            scheduler::PassKind::Probe => self.probe,
            scheduler::PassKind::Scc => self.scc,
            scheduler::PassKind::DoubletonSubstitute => self.doubleton_substitute,
            scheduler::PassKind::ColumnStage => self.column_stage,
        }
    }
}

/// Size-based work limits and acceptance threshold for primal presolve.
///
/// Caps depend strictly on problem size so every deterministic budget allowing presolve to
/// finish produces the exact same reduced problem.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Caps {
    /// Maximum number of presolve rounds.
    pub rounds: Rounds,
    /// Maximum number of nonzero-matrix readings permitted across all rounds.
    pub effort: Effort,
    /// Minimum share of nonzeros removed (in thousandths) required to accept a plain reduction.
    pub least: LeastRemovedPerMille,
}

impl Caps {
    /// Creates validated primal presolve caps.
    #[must_use]
    pub const fn new(rounds: Rounds, effort: Effort, least: LeastRemovedPerMille) -> Self {
        Self {
            rounds,
            effort,
            least,
        }
    }

    /// Returns whether removing `removed` of `nonzeros` meets the acceptance threshold.
    #[must_use]
    pub fn enough(&self, removed: u64, nonzeros: u64) -> bool {
        u128::from(removed) * 1_000 >= u128::from(nonzeros) * u128::from(self.least.get())
    }

    /// Returns the maximum entry reads and writes permitted on a problem with `nonzeros` entries.
    #[must_use]
    pub fn entries(&self, nonzeros: u64) -> u64 {
        nonzeros.max(1).saturating_mul(u64::from(self.effort.get()))
    }
}

/// Enable/disable switch for primal presolve.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PresolveMode {
    /// Leave every problem unchanged and read nothing.
    Off,
    /// Run primal presolve under the supplied size-based caps.
    On(Caps),
}

impl Default for PresolveMode {
    fn default() -> Self {
        Self::On(Caps::default())
    }
}

/// Enable/disable switch for exact primal row-strengthening passes (implied-integer detection,
/// row GCD scaling and integer RHS rounding, binary coefficient tightening, parallel row merging,
/// capped unit-pivot equality substitution, clique extraction/subsumption, and binary probing).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum StrengthenMode {
    /// Disable row-strengthening passes.
    Off,
    /// Enable exact row-strengthening passes inside the primal presolve loop.
    #[default]
    On,
}

/// Enable/disable switch for populating a [`milp_lp::structure::Structure`] alongside presolve.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum StructureMode {
    /// Do not populate a structural store during presolve.
    Off,
    /// Populate cliques, implications, VUBs, row classes, locks, and probing results.
    #[default]
    Populate,
}

/// Top-level configuration for primal presolve.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Settings {
    /// Whether primal presolve runs and, when enabled, its size-based caps.
    pub mode: PresolveMode,
    /// Whether exact row-strengthening passes run inside the presolve loop.
    pub strengthen: StrengthenMode,
    /// Whether a `milp_lp::structure::Structure` is populated for the reduced problem.
    pub structure: StructureMode,
    /// Per-pass yield throttling and round progress settings.
    pub yield_settings: YieldSettings,
    /// Incremental sweep, clique rebuild, and pre-screening thresholds.
    pub incremental: IncrementalSettings,
}

impl Settings {
    /// Constructs a [`Settings`] value from explicit mode, strengthening, and structure toggles.
    #[must_use]
    pub const fn new(
        mode: PresolveMode,
        strengthen: StrengthenMode,
        structure: StructureMode,
    ) -> Self {
        Self {
            mode,
            strengthen,
            structure,
            yield_settings: YieldSettings {
                gate: YieldGateMode::On,
                min_rounds_before_least: match Rounds::new(2) {
                    Ok(r) => r,
                    Err(_) => Rounds::DEFAULT,
                },
                fixpoint_rounds: match Rounds::new(8) {
                    Ok(r) => r,
                    Err(_) => Rounds::DEFAULT,
                },
                entry_floor: EntryFloor::DEFAULT,
                clique_limit: CliqueLimit::DEFAULT,
                empty_columns: scheduler::PassKind::EmptyColumns.default_spec(),
                row_gcd: scheduler::PassKind::RowGcd.default_spec(),
                implied_integers: scheduler::PassKind::ImpliedIntegers.default_spec(),
                indicators: scheduler::PassKind::Indicators.default_spec(),
                coefficient_strengthen: scheduler::PassKind::CoefficientStrengthen.default_spec(),
                parallel_rows: scheduler::PassKind::ParallelRows.default_spec(),
                clique_extract: scheduler::PassKind::CliqueExtract.default_spec(),
                implication_graph: scheduler::PassKind::ImplicationGraph.default_spec(),
                probe: scheduler::PassKind::Probe.default_spec(),
                scc: scheduler::PassKind::Scc.default_spec(),
                doubleton_substitute: scheduler::PassKind::DoubletonSubstitute.default_spec(),
                column_stage: scheduler::PassKind::ColumnStage.default_spec(),
            },
            incremental: IncrementalSettings::new(
                IncrementalCap::DEFAULT,
                IncrementalCap::DEFAULT,
                PrescreenBits::DEFAULT,
            ),
        }
    }

    /// Returns settings with primal presolve disabled.
    #[must_use]
    pub const fn off() -> Self {
        Self::new(PresolveMode::Off, StrengthenMode::Off, StructureMode::Off)
    }

    /// Returns settings with default primal presolve enabled and strengthening disabled.
    #[must_use]
    pub fn on() -> Self {
        Self::new(
            PresolveMode::On(Caps::default()),
            StrengthenMode::Off,
            StructureMode::Populate,
        )
    }

    /// Returns settings with default primal presolve, exact strengthening, and structure
    /// population enabled.
    #[must_use]
    pub fn strengthened() -> Self {
        Self::default()
    }

    /// Returns a copy with updated [`StructureMode`].
    #[must_use]
    pub const fn with_structure(self, structure: StructureMode) -> Self {
        Self { structure, ..self }
    }

    /// Returns a copy with updated [`YieldSettings`].
    #[must_use]
    pub const fn with_yield_settings(self, yield_settings: YieldSettings) -> Self {
        Self {
            yield_settings,
            ..self
        }
    }

    /// Returns a copy with updated [`IncrementalSettings`].
    #[must_use]
    pub const fn with_incremental(self, incremental: IncrementalSettings) -> Self {
        Self {
            incremental,
            ..self
        }
    }
}

/// Enable/disable switch and scan multiplier for the column reduction stage.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ColumnStageMode {
    /// Leave every problem unchanged and read nothing.
    Off,
    /// Run column passes, capping per-pass comparisons at `reach` times live nonzeros.
    On(ColumnReach),
}

impl Default for ColumnStageMode {
    fn default() -> Self {
        Self::On(ColumnReach::DEFAULT)
    }
}

impl ColumnStageMode {
    /// Returns the maximum comparisons one column pass may perform on `nonzeros` entries, or
    /// `None` when disabled.
    #[must_use]
    pub fn scans(&self, nonzeros: u64) -> Option<u64> {
        match self {
            Self::Off => None,
            Self::On(reach) => Some(nonzeros.max(1).saturating_mul(u64::from(reach.get()))),
        }
    }
}

/// Enable/disable switch for multi-round lock-based dual fixing inside the column stage.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum DualFixMode {
    /// Disable lock-based dual fixing.
    Off,
    /// Run lock-based dual fixing before the dominated and parallel column passes.
    #[default]
    On,
}

/// Configuration for the column-reduction presolve stage (lock-based dual fixing, dominated-column
/// fixing, and parallel-column merging).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct ColumnSettings {
    /// Whether column passes run and their comparison reach multiplier.
    pub mode: ColumnStageMode,
    /// Whether multi-round lock-based dual fixing runs.
    pub dual_fix: DualFixMode,
    /// Whether a `milp_lp::structure::Structure` is populated for the reduced problem.
    pub structure: StructureMode,
}

impl ColumnSettings {
    /// Constructs a [`ColumnSettings`] value from explicit stage toggles.
    #[must_use]
    pub const fn new(
        mode: ColumnStageMode,
        dual_fix: DualFixMode,
        structure: StructureMode,
    ) -> Self {
        Self {
            mode,
            dual_fix,
            structure,
        }
    }

    /// Returns column-stage settings with all passes disabled.
    #[must_use]
    pub const fn off() -> Self {
        Self {
            mode: ColumnStageMode::Off,
            dual_fix: DualFixMode::Off,
            structure: StructureMode::Off,
        }
    }

    /// Returns enabled column-stage settings with lock-based dual fixing disabled.
    #[must_use]
    pub fn on() -> Self {
        Self {
            mode: ColumnStageMode::On(ColumnReach::DEFAULT),
            dual_fix: DualFixMode::Off,
            structure: StructureMode::Populate,
        }
    }

    /// Returns a copy with updated [`DualFixMode`].
    #[must_use]
    pub const fn with_dual_fix(self, dual_fix: DualFixMode) -> Self {
        Self { dual_fix, ..self }
    }

    /// Returns a copy with updated [`StructureMode`].
    #[must_use]
    pub const fn with_structure(self, structure: StructureMode) -> Self {
        Self { structure, ..self }
    }
}
