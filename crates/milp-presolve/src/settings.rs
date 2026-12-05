//! Presolve configuration, validated size-based work caps, and stage toggles.
//!
//! # References
//!
//! - Tobias Achterberg, Robert E. Bixby, Zonghao Gu, Edward Rothberg, Dieter Weninger (2020).
//!   Presolve reductions in mixed integer programming. INFORMS Journal on Computing 32(2):473-506.

use std::fmt;

use thiserror::Error;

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
        }
    }

    /// Returns settings with primal presolve disabled.
    #[must_use]
    pub const fn off() -> Self {
        Self {
            mode: PresolveMode::Off,
            strengthen: StrengthenMode::Off,
            structure: StructureMode::Off,
        }
    }

    /// Returns settings with default primal presolve enabled and strengthening disabled.
    #[must_use]
    pub fn on() -> Self {
        Self {
            mode: PresolveMode::On(Caps::default()),
            strengthen: StrengthenMode::Off,
            structure: StructureMode::Populate,
        }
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
