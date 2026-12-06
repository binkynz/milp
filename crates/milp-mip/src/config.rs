//! Unified validated solver configuration ([`EngineConfig`]) covering presolve, cutting
//! planes, branching, diving, adaptive heuristics, restarts, deterministic tree memory limits,
//! work-unit pricing weights, execution policy, and exact proof certification.
//!
//! All numeric parameters use checked newtypes or bounded domain enums from [`crate::config::types`]
//! so invalid configurations are unrepresentable. Optional `serde` serialization is enabled via the
//! `serde` feature flag.

pub mod types;

use milp_core::{clock, model};
use milp_cuts::{cut, settings as cut_settings};
use milp_lp::solver as lp_solver;
use milp_presolve::settings as presolve_settings;

/// Presolve reduction and structural extraction configuration.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PresolveConfig {
    /// Whether primal presolve reductions run prior to root LP solving.
    pub enabled: types::FeatureSwitch,
    /// Maximum number of presolve rounds (`1..=1024`).
    pub rounds: types::PresolveRounds,
    /// Nonzero-matrix pass multiplier bounding presolve work (`1..=1024`).
    pub effort: types::PresolveEffort,
    /// Minimum per-mille nonzeros removed to accept plain reductions (default `100` = 10%).
    pub least_removed: types::PerMille,
    /// Whether coefficient tightening and binary probing strengthening run.
    pub strengthen: types::FeatureSwitch,
    /// Whether clique/implication/VUB structural extraction runs during presolve.
    pub structure: types::FeatureSwitch,
}

impl Default for PresolveConfig {
    fn default() -> Self {
        Self {
            enabled: types::FeatureSwitch::On,
            rounds: types::PresolveRounds::DEFAULT,
            effort: types::PresolveEffort::DEFAULT,
            least_removed: types::PerMille::new(100).unwrap_or_default(),
            strengthen: types::FeatureSwitch::On,
            structure: types::FeatureSwitch::On,
        }
    }
}

impl PresolveConfig {
    /// Creates default presolve settings.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns a configuration with presolve completely disabled.
    #[must_use]
    pub fn off() -> Self {
        Self {
            enabled: types::FeatureSwitch::Off,
            strengthen: types::FeatureSwitch::Off,
            structure: types::FeatureSwitch::Off,
            ..Self::default()
        }
    }

    /// Converts this configuration into [`milp_presolve::settings::Settings`].
    pub fn to_presolve_settings(self) -> Result<presolve_settings::Settings, types::ConfigError> {
        let rounds = presolve_settings::Rounds::new(self.rounds.get()).map_err(|_| {
            types::ConfigError::CountOutOfRange {
                field: "presolve_rounds",
                value: u64::from(self.rounds.get()),
                min: u64::from(presolve_settings::Rounds::MIN),
                max: u64::from(presolve_settings::Rounds::MAX),
            }
        })?;
        let effort = presolve_settings::Effort::new(self.effort.get()).map_err(|_| {
            types::ConfigError::CountOutOfRange {
                field: "presolve_effort",
                value: u64::from(self.effort.get()),
                min: u64::from(presolve_settings::Effort::MIN),
                max: u64::from(presolve_settings::Effort::MAX),
            }
        })?;
        let least = presolve_settings::LeastRemovedPerMille::new(self.least_removed.get())
            .map_err(|_| types::ConfigError::PerMilleOutOfRange {
                value: self.least_removed.get(),
            })?;
        let mode = match self.enabled {
            types::FeatureSwitch::Off => presolve_settings::PresolveMode::Off,
            types::FeatureSwitch::On => presolve_settings::PresolveMode::On(
                presolve_settings::Caps::new(rounds, effort, least),
            ),
        };
        let strengthen = match self.strengthen {
            types::FeatureSwitch::Off => presolve_settings::StrengthenMode::Off,
            types::FeatureSwitch::On => presolve_settings::StrengthenMode::On,
        };
        let structure = match self.structure {
            types::FeatureSwitch::Off => presolve_settings::StructureMode::Off,
            types::FeatureSwitch::On => presolve_settings::StructureMode::Populate,
        };

        Ok(presolve_settings::Settings::new(
            mode, strengthen, structure,
        ))
    }
}

/// Active cutting-plane family policy and root fixing toggles.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct CutPolicyConfig {
    /// Whether cutting-plane generation is enabled at all.
    pub enabled: types::FeatureSwitch,
    /// Bitmask over the nine separator families in [`milp_cuts::cut::SeparatorSlot::ALL`] order.
    pub family_bits: u16,
    /// Policy governing optional matrix-shape family augmentation (`StrongCg`/`Implied`).
    pub family_boost: types::CutFamilyBoost,
    /// Whether root reduced-cost / dual bound fixing runs during root cuts.
    pub root_fixing: types::FeatureSwitch,
}

impl Default for CutPolicyConfig {
    fn default() -> Self {
        let family_bits = (1_u16 << cut::SeparatorSlot::Knapsack.index())
            | (1_u16 << cut::SeparatorSlot::Mir.index())
            | (1_u16 << cut::SeparatorSlot::Clique.index())
            | (1_u16 << cut::SeparatorSlot::ZeroHalf.index())
            | (1_u16 << cut::SeparatorSlot::Gomory.index());

        Self {
            enabled: types::FeatureSwitch::On,
            family_bits,
            family_boost: types::CutFamilyBoost::default(),
            root_fixing: types::FeatureSwitch::On,
        }
    }
}

/// Cutting-plane round frequency and depth scheduling limits.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct CutScheduleConfig {
    /// Maximum root cutting-plane rounds.
    pub root_rounds: u32,
    /// Maximum tree-node cutting-plane rounds (typically `1` at selected shallow nodes).
    pub node_rounds: u32,
    /// Maximum search depth eligible for tree-node cutting-plane separation.
    pub node_max_depth: u32,
    /// Minimum processed nodes before tree-node cuts engage.
    pub node_min_processed: u64,
}

impl Default for CutScheduleConfig {
    fn default() -> Self {
        Self {
            root_rounds: 16,
            node_rounds: 1,
            node_max_depth: 8,
            node_min_processed: 8,
        }
    }
}

/// Cutting-plane work budgets and Gomory pass limits.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct CutLimitConfig {
    /// Root cutting-plane work cap multiple relative to root LP work.
    pub work_cap_multiple: u32,
    /// Minimum work floor (in raw units) granted to root cutting planes.
    pub work_cap_floor: u64,
    /// Maximum Gomory tableau candidate rows per round.
    pub gomory_candidates: u32,
    /// Maximum Gomory separation passes across a root solve.
    pub gomory_max_passes: u32,
}

impl Default for CutLimitConfig {
    fn default() -> Self {
        Self {
            work_cap_multiple: 2,
            work_cap_floor: 65_536,
            gomory_candidates: 48,
            gomory_max_passes: 3,
        }
    }
}

/// Cutting-plane selection and pool capacity settings.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct CutStorageConfig {
    /// Maximum cuts selected per round.
    pub round_cap: u32,
    /// Maximum active/pooled cuts retained in [`milp_cuts::pool::CutPool`].
    pub pool_capacity: u32,
    /// Maximum node-local cuts permitted at a single search node.
    pub node_local_cap: u32,
}

impl Default for CutStorageConfig {
    fn default() -> Self {
        Self {
            round_cap: 64,
            pool_capacity: 4_096,
            node_local_cap: 32,
        }
    }
}

/// Cutting-plane separation, round caps, and pool management configuration.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct CutConfig {
    /// Active family selection, dimension-adaptive policy, and root fixing toggle.
    pub policy: CutPolicyConfig,
    /// Root/node separation rounds and depth eligibility.
    pub schedule: CutScheduleConfig,
    /// Work-cap and Gomory pass budgets.
    pub limits: CutLimitConfig,
    /// Per-round selection and pool storage capacities.
    pub storage: CutStorageConfig,
}

impl CutConfig {
    /// Creates default cutting-plane settings.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns a configuration with all cutting planes and adaptive family overrides disabled.
    #[must_use]
    pub fn off() -> Self {
        Self {
            policy: CutPolicyConfig {
                enabled: types::FeatureSwitch::Off,
                family_bits: 0,
                family_boost: types::CutFamilyBoost::Fixed,
                root_fixing: types::FeatureSwitch::Off,
            },
            schedule: CutScheduleConfig {
                root_rounds: 0,
                node_rounds: 0,
                ..CutScheduleConfig::default()
            },
            ..Self::default()
        }
    }

    /// Creates a configuration enabling only the exact `family_bits` without adaptive overrides.
    #[must_use]
    pub fn with_families(family_bits: u16) -> Self {
        let mut cfg = Self::default();
        cfg.policy.family_bits = family_bits;
        cfg.policy.family_boost = types::CutFamilyBoost::Fixed;
        if family_bits == 0 {
            cfg.policy.enabled = types::FeatureSwitch::Off;
        }
        cfg
    }

    /// Converts this configuration into [`milp_cuts::settings::CutSettings`].
    #[must_use]
    pub fn to_cut_settings(self) -> cut_settings::CutSettings {
        self.to_cut_settings_with_families(self.policy.family_bits)
    }

    /// Converts this configuration into [`milp_cuts::settings::CutSettings`] using an explicit
    /// effective separator bitmask resolved by the policy scheduler.
    #[must_use]
    pub fn to_cut_settings_with_families(
        self,
        effective_family_bits: u16,
    ) -> cut_settings::CutSettings {
        let mut mask = cut_settings::FamilyMask::empty();
        if self.policy.enabled.is_on() {
            for slot in cut::SeparatorSlot::ALL {
                if (effective_family_bits & (1_u16 << slot.index())) != 0 {
                    mask = mask.with(slot);
                }
            }
        }
        let mut settings = cut_settings::CutSettings::new();
        settings.families = mask;
        settings.selection.score = cut_settings::ScoreRule::Integral;
        settings.selection.round_cap = cut_settings::Count::new(self.storage.round_cap);
        settings.selection.pool_capacity = cut_settings::Count::new(self.storage.pool_capacity);
        settings.gomory.candidates = cut_settings::Count::new(self.limits.gomory_candidates);

        settings
    }
}

/// Strong-branching lookahead limits and depth scheduling parameters.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct LookaheadConfig {
    /// Consecutive non-improving strong-branching probes before stopping (default `8`).
    pub cap: types::LookaheadCap,
    /// Depth schedule applied to `cap`.
    pub schedule: types::LookaheadSchedule,
    /// Maximum search depth (`depth < parallel_sb_depth`) eligible for batched parallel strong branching (default `4`).
    pub parallel_sb_depth: u32,
    /// Depth half-life for adaptive strong-branching scaling (default `8`).
    pub depth_half_life: u32,
}

impl Default for LookaheadConfig {
    fn default() -> Self {
        Self {
            cap: types::LookaheadCap::DEFAULT,
            schedule: types::LookaheadSchedule::DepthDecayed,
            parallel_sb_depth: 4,
            depth_half_life: 8,
        }
    }
}

/// Simplex pivot caps applied to strong-branching child probes.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct ProbePivotCaps {
    /// Base simplex pivot cap per strong-branching child probe (default `32`).
    pub base: types::PivotCap,
    /// Minimum adaptive strong-branching pivot cap (default `32`).
    pub min: types::PivotCap,
    /// Maximum adaptive strong-branching pivot cap (default `96`).
    pub max: types::PivotCap,
}

impl Default for ProbePivotCaps {
    fn default() -> Self {
        Self {
            base: const_pivot_cap(32),
            min: const_pivot_cap(32),
            max: const_pivot_cap(96),
        }
    }
}

/// Strong-branching probe work budget and per-node probe ceilings.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct ProbeBudgetConfig {
    /// Per-slice deterministic strong-branching probe work budget (default `4_096`).
    pub work: types::PositiveWork,
    /// Optional depth-scaled strong-branching ceiling per node.
    pub node_probe_cap: types::NodeProbeCapMode,
    /// Base probe count per node in adaptive mode (default `16`).
    pub base_node_probes: u32,
}

impl Default for ProbeBudgetConfig {
    fn default() -> Self {
        Self {
            work: const_positive_work(4_096),
            node_probe_cap: types::NodeProbeCapMode::Off,
            base_node_probes: 16,
        }
    }
}

/// Strong-branching probe pivot caps, probe work budget, and observation scaling.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct ProbeConfig {
    /// Simplex pivot bounds per strong-branching child probe.
    pub pivots: ProbePivotCaps,
    /// Probe work budget and node probe ceilings.
    pub budget: ProbeBudgetConfig,
    /// Target fraction (in PPM) of strong-branching probes resolving to an LP optimum (default `750_000`).
    pub observation_target_ppm: types::RatioPpm,
    /// Minimum strong-branching scale floor in PPM (default `250_000`).
    pub min_sb_scale_ppm: types::RatioPpm,
}

impl Default for ProbeConfig {
    fn default() -> Self {
        Self {
            pivots: ProbePivotCaps::default(),
            budget: ProbeBudgetConfig::default(),
            observation_target_ppm: types::RatioPpm::new(750_000).unwrap_or(types::RatioPpm::ONE),
            min_sb_scale_ppm: types::RatioPpm::new(250_000).unwrap_or(types::RatioPpm::ONE),
        }
    }
}

/// Branching, pseudocost, reliability, and strong-branching configuration.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct BranchConfig {
    /// Minimum observations on both child sides before a variable is deemed reliable (default `4`).
    pub reliability: types::ReliabilityThreshold,
    /// Hybrid pseudocost + conflict/closure/inference scoring mode.
    pub hybrid: types::HybridBranchMode,
    /// Strong-branching lookahead limits and depth schedule.
    pub lookahead: LookaheadConfig,
    /// Probe pivot limits, budgets, and observation-rate scaling.
    pub probing: ProbeConfig,
}

impl Default for BranchConfig {
    fn default() -> Self {
        Self {
            reliability: types::ReliabilityThreshold::DEFAULT,
            hybrid: types::HybridBranchMode::UnobservedOnly,
            lookahead: LookaheadConfig::default(),
            probing: ProbeConfig::default(),
        }
    }
}

impl BranchConfig {
    /// Creates default branching settings (`reliability=4`, `lookahead=8`, `strong_pivots=32`).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

/// Tree-diving frequency and batch sizing parameters.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct DiveCadenceConfig {
    /// Nominal node interval between tree LP dives (default `64`).
    pub period: u64,
    /// Early node interval while node count `< until` (default `8`).
    pub early: u64,
    /// Node count threshold after which `period` replaces `early` (default `64`).
    pub until: u64,
    /// Width-aware dive batch candidate cap policy.
    pub batch: types::DiveBatchPolicy,
}

impl Default for DiveCadenceConfig {
    fn default() -> Self {
        Self {
            period: 64,
            early: 8,
            until: 64,
            batch: types::DiveBatchPolicy::default(),
        }
    }
}

/// LP-guided diving cadence, budget, and simplex step settings.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct DivePassConfig {
    /// Cadence and width-aware candidate batch policy.
    pub cadence: DiveCadenceConfig,
    /// Base raw work budget per dive attempt (default `32_768`).
    pub budget: u64,
    /// Maximum grain multiplier per dive attempt (default `4`).
    pub grains: u64,
    /// Per-LP pivot cap during dive descent (default `64`).
    pub pivots: types::PivotCap,
}

impl Default for DivePassConfig {
    fn default() -> Self {
        Self {
            cadence: DiveCadenceConfig::default(),
            budget: 32_768,
            grains: 4,
            pivots: const_pivot_cap(64),
        }
    }
}

/// LP-free rapid starts and objective-guided jump settings.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct LpFreeDiveConfig {
    /// Whether LP-free shift-and-propagate rapid starts are enabled.
    pub rapid: types::FeatureSwitch,
    /// Initial seed strategy set used by shift-and-propagate.
    pub rapid_starts: types::RapidStartSet,
    /// Whether LP-guided feasibility/cutoff jump passes run.
    pub lp_jump: types::FeatureSwitch,
    /// Whether scaled relative gap checks allow jump polishing on mixed problems.
    pub scaled_polish: types::FeatureSwitch,
}

impl Default for LpFreeDiveConfig {
    fn default() -> Self {
        Self {
            rapid: types::FeatureSwitch::On,
            rapid_starts: types::RapidStartSet::Extended,
            lp_jump: types::FeatureSwitch::On,
            scaled_polish: types::FeatureSwitch::On,
        }
    }
}

/// Post-root sprint heuristic settings.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct RootSprintConfig {
    /// Whether post-root sprint cycles run when no incumbent is held.
    pub enabled: types::FeatureSwitch,
    /// Minimum work budget floor granted to root sprint (default `131_072`).
    pub base_work: u64,
    /// Multiplier over root LP ticks for root sprint budget (default `1`).
    pub work_factor: u64,
}

impl Default for RootSprintConfig {
    fn default() -> Self {
        Self {
            enabled: types::FeatureSwitch::On,
            base_work: 131_072,
            work_factor: 1,
        }
    }
}

/// Feasibility pump iteration and work limits.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct PumpBoundsConfig {
    /// Maximum projection rounds in binary pump stage (default `10_000`).
    pub binary_rounds: u32,
    /// Maximum projection rounds in general-integer pump stage (default `2_000`).
    pub integer_rounds: u32,
    /// Root LP work multiplier bounding feasibility pump effort (default `2`).
    pub work_factor: u64,
    /// Grain multiplier added to feasibility pump cap (default `8`).
    pub grains: u64,
}

impl Default for PumpBoundsConfig {
    fn default() -> Self {
        Self {
            binary_rounds: 10_000,
            integer_rounds: 2_000,
            work_factor: 2,
            grains: 8,
        }
    }
}

/// Minimum and maximum variable flips applied on feasibility pump cycle stalls.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct PumpFlipsConfig {
    /// Minimum column flips per perturbation (default `10`).
    pub min: u32,
    /// Maximum column flips per perturbation (default `30`).
    pub max: u32,
}

impl Default for PumpFlipsConfig {
    fn default() -> Self {
        Self { min: 10, max: 30 }
    }
}

/// Root feasibility pump mode, trigger stage, and perturbation limits.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct PumpConfig {
    /// Operating mode of the root feasibility pump.
    pub mode: types::PumpMode,
    /// Stage at which the root feasibility pump triggers.
    pub seat: types::PumpSeat,
    /// Projection round and work limits.
    pub bounds: PumpBoundsConfig,
    /// Cycle-stall random flip bounds.
    pub flips: PumpFlipsConfig,
}

impl Default for PumpConfig {
    fn default() -> Self {
        Self {
            mode: types::PumpMode::Objective,
            seat: types::PumpSeat::RootLp,
            bounds: PumpBoundsConfig::default(),
            flips: PumpFlipsConfig::default(),
        }
    }
}

/// LP-guided diving, rapid LP-free heuristics, root sprint, and root feasibility pump config.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct DiveConfig {
    /// LP-guided diving cadence, budget, and pivot settings.
    pub pass: DivePassConfig,
    /// LP-free rapid starts and objective jump switches.
    pub lp_free: LpFreeDiveConfig,
    /// Post-root sprint loop settings.
    pub sprint: RootSprintConfig,
    /// Root feasibility pump configuration.
    pub pump: PumpConfig,
}

impl DiveConfig {
    /// Creates default diving, root-sprint, and feasibility pump settings.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns a configuration with all diving, rapid, jump, sprint, and pump passes disabled.
    #[must_use]
    pub fn off() -> Self {
        Self {
            pass: DivePassConfig {
                budget: 0,
                ..DivePassConfig::default()
            },
            lp_free: LpFreeDiveConfig {
                rapid: types::FeatureSwitch::Off,
                lp_jump: types::FeatureSwitch::Off,
                scaled_polish: types::FeatureSwitch::Off,
                ..LpFreeDiveConfig::default()
            },
            sprint: RootSprintConfig {
                enabled: types::FeatureSwitch::Off,
                ..RootSprintConfig::default()
            },
            pump: PumpConfig {
                mode: types::PumpMode::Off,
                ..PumpConfig::default()
            },
        }
    }
}

/// Base LP-work cooldowns for primal constructive and diving heuristics.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct HeurCoreCooldowns {
    /// Base LP-work cooldown for first-point LP-free heuristics (default `16_384`).
    pub first_point: u64,
    /// Base LP-work cooldown for LP-guided diving (default `8_192`).
    pub dive: u64,
    /// Base LP-work cooldown for rapid shift-and-propagate (default `32_768`).
    pub rapid: u64,
    /// Base LP-work cooldown for LP-guided jump walks (default `32_768`).
    pub lp_jump: u64,
}

impl Default for HeurCoreCooldowns {
    fn default() -> Self {
        Self {
            first_point: 16_384,
            dive: 8_192,
            rapid: 32_768,
            lp_jump: 32_768,
        }
    }
}

/// Base LP-work cooldowns for neighborhood sub-MIPs, tail repair, and restarts.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct HeurNeighborhoodCooldowns {
    /// Base LP-work cooldown for RINS sub-MIP neighborhoods (default `65_536`).
    pub rins: u64,
    /// Base LP-work cooldown for tree RENS sub-MIP neighborhoods (default `16_384`).
    pub tree_rens: u64,
    /// Base LP-work cooldown for breakout/repair tail passes (default `8_192`).
    pub tail: u64,
    /// Base LP-work cooldown for search restarts (default `65_536`).
    pub restart: u64,
}

impl Default for HeurNeighborhoodCooldowns {
    fn default() -> Self {
        Self {
            rins: 65_536,
            tree_rens: 16_384,
            tail: 8_192,
            restart: 65_536,
        }
    }
}

/// Grouped LP-work cooldowns for all managed heuristic families.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct HeurCooldownConfig {
    /// Core constructive and diving cooldowns.
    pub root_tree: HeurCoreCooldowns,
    /// Large-neighborhood, tail-repair, and restart cooldowns.
    pub neighborhood: HeurNeighborhoodCooldowns,
}

/// Backoff pacing and LP-free tail repair settings.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct HeurPaceConfig {
    /// Maximum exponential miss-backoff shift (`1 << shift`, default `5` = 32x).
    pub backoff_cap_shift: u32,
    /// Minimum LP-work floor stabilizing early adaptive trigger checks (default `16_384`).
    pub lp_floor: u64,
    /// Whether Breakout violation repair is enabled.
    pub breakout_enabled: types::FeatureSwitch,
}

impl Default for HeurPaceConfig {
    fn default() -> Self {
        Self {
            backoff_cap_shift: 5,
            lp_floor: 16_384,
            breakout_enabled: types::FeatureSwitch::On,
        }
    }
}

/// Periodic tree-stage RENS execution limits.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct TreeRensConfig {
    /// Tree-node period between RENS attempts (default `8`).
    pub period: u64,
    /// Maximum tree RENS runs per level (default `8`).
    pub max_runs: u32,
}

impl Default for TreeRensConfig {
    fn default() -> Self {
        Self {
            period: 8,
            max_runs: 8,
        }
    }
}

/// RINS / Soft-RINS sub-MIP trigger policy.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct RinsPolicy {
    /// Whether RINS / Soft-RINS sub-MIP neighborhoods are enabled.
    pub enabled: types::FeatureSwitch,
    /// Minimum per-mille agreement floor for RINS/Soft-RINS (default `250` = 25%).
    pub floor_per_mille: types::PerMille,
}

impl Default for RinsPolicy {
    fn default() -> Self {
        Self {
            enabled: types::FeatureSwitch::On,
            floor_per_mille: types::PerMille::new(250).unwrap_or_default(),
        }
    }
}

/// Hamming-neighborhood LNS switches and radius limits.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct LocalSearchPolicy {
    /// Whether Local Branching neighborhood search is enabled.
    pub local_branching_enabled: types::FeatureSwitch,
    /// Initial Hamming-ball radius `k` for Local Branching (default `20`).
    pub local_branching_radius: u32,
    /// Whether Proximity Search is enabled.
    pub proximity_enabled: types::FeatureSwitch,
}

impl Default for LocalSearchPolicy {
    fn default() -> Self {
        Self {
            local_branching_enabled: types::FeatureSwitch::On,
            local_branching_radius: 20,
            proximity_enabled: types::FeatureSwitch::On,
        }
    }
}

/// Work share and chunk size bounds for sub-MIP execution.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct SubMipBudgetConfig {
    /// Sub-MIP work share relative to parent tree work in per-mille (default `250` = 25%).
    pub share_per_mille: types::PerMille,
    /// Maximum grain multiplier allocated to one sub-MIP invocation (default `128`).
    pub max_grains: u64,
    /// Deterministic work chunk size per epoch for sub-MIP execution (default `16_384`).
    pub chunk_work: u64,
}

impl Default for SubMipBudgetConfig {
    fn default() -> Self {
        Self {
            share_per_mille: types::PerMille::new(250).unwrap_or_default(),
            max_grains: 128,
            chunk_work: 16_384,
        }
    }
}

/// LNS sub-MIP family switches and budget caps.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct SubMipConfig {
    /// RINS / Soft-RINS activation and agreement floor.
    pub rins: RinsPolicy,
    /// Local Branching and Proximity Search settings.
    pub neighborhood: LocalSearchPolicy,
    /// Sub-MIP share and epoch-chunk budgets.
    pub budget: SubMipBudgetConfig,
}

/// Adaptive heuristic manager priors, cooldowns, and LNS sub-MIP parameters.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct HeurConfig {
    /// Per-family LP-work cooldowns.
    pub cooldowns: HeurCooldownConfig,
    /// Backoff shift, LP stabilization floor, and breakout toggle.
    pub pace: HeurPaceConfig,
    /// Tree-stage RENS cadence and cap.
    pub tree_rens: TreeRensConfig,
    /// LNS sub-MIP policies and work budgets.
    pub submip: SubMipConfig,
}

impl HeurConfig {
    /// Creates default adaptive heuristic settings.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns a configuration disabling all tree/root primal heuristics and sub-MIP neighborhoods.
    #[must_use]
    pub fn off() -> Self {
        Self {
            pace: HeurPaceConfig {
                breakout_enabled: types::FeatureSwitch::Off,
                ..HeurPaceConfig::default()
            },
            tree_rens: TreeRensConfig {
                max_runs: 0,
                ..TreeRensConfig::default()
            },
            submip: SubMipConfig {
                rins: RinsPolicy {
                    enabled: types::FeatureSwitch::Off,
                    ..RinsPolicy::default()
                },
                neighborhood: LocalSearchPolicy {
                    local_branching_enabled: types::FeatureSwitch::Off,
                    proximity_enabled: types::FeatureSwitch::Off,
                    ..LocalSearchPolicy::default()
                },
                ..SubMipConfig::default()
            },
            ..Self::default()
        }
    }
}

/// Search tree restart, plunging, and conflict-learning configuration.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct RestartConfig {
    /// Restart trigger condition on newly learned global fixings.
    pub rule: types::RestartRule,
    /// Action taken on open frontier nodes upon restart.
    pub scope: types::RestartScope,
    /// Minimum relative gap per-mille required to enter `PlungeUp` selection (default `20` = 2%).
    pub plunge_gap_per_mille: types::PerMille,
}

impl Default for RestartConfig {
    fn default() -> Self {
        Self {
            rule: types::RestartRule::default(),
            scope: types::RestartScope::CleanFrontier,
            plunge_gap_per_mille: types::PerMille::new(20).unwrap_or_default(),
        }
    }
}

impl RestartConfig {
    /// Creates default restart settings.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

/// Conflict-analysis feature switches.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct ConflictSwitches {
    /// Whether exact dual-proof conflict row extraction runs on infeasible/cutoff leaves.
    pub proofs: types::FeatureSwitch,
    /// Whether single-sweep objective-cutoff propagation runs.
    pub objective_prop: types::FeatureSwitch,
    /// Whether 1-UIP conflict clause learning and 2-watched-literal propagation run.
    pub clauses: types::FeatureSwitch,
}

impl Default for ConflictSwitches {
    fn default() -> Self {
        Self {
            proofs: types::FeatureSwitch::On,
            objective_prop: types::FeatureSwitch::On,
            clauses: types::FeatureSwitch::On,
        }
    }
}

/// Conflict clause database size and width bounds.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct ConflictLimits {
    /// Maximum stored learned clauses (default `4_096`).
    pub max_clauses: u32,
    /// Maximum literals allowed in a learned conflict clause (default `64`).
    pub max_width: u32,
    /// Maximum kept support size for extracted conflict rows (default `256`).
    pub support_cap: u32,
}

impl Default for ConflictLimits {
    fn default() -> Self {
        Self {
            max_clauses: 4_096,
            max_width: 64,
            support_cap: 256,
        }
    }
}

/// Deterministic work caps for conflict proof extraction and propagation sweeps.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct ConflictWorkCaps {
    /// Maximum nonzeros read per dual-proof extraction (default `262_144`).
    pub analysis_cap: u64,
    /// Maximum watched-literal steps per propagation sweep (default `65_536`).
    pub sweep_cap: u64,
}

impl Default for ConflictWorkCaps {
    fn default() -> Self {
        Self {
            analysis_cap: 262_144,
            sweep_cap: 65_536,
        }
    }
}

/// Conflict analysis, 1-UIP clause learning, and objective-cutoff propagation settings.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct ConflictConfig {
    /// Conflict extraction and propagation feature toggles.
    pub switches: ConflictSwitches,
    /// Stored clause and support size ceilings.
    pub limits: ConflictLimits,
    /// Deterministic conflict work caps.
    pub work: ConflictWorkCaps,
}

impl ConflictConfig {
    /// Creates default conflict analysis and clause learning settings.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

/// Deterministic tree memory cap and node-retention policy.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct MemoryConfig {
    /// Hard deterministic byte limit for open search tree records.
    pub limit: types::TreeMemoryLimit,
    /// Soft threshold as per-mille of `limit` triggering DFS switching (default `500` = 50%).
    pub soft_per_mille: types::PerMille,
    /// Depth-first switching policy when live tree bytes cross soft threshold.
    pub switch_policy: types::DfsSwitchPolicy,
    /// Warm-start basis snapshot retention policy for queued open nodes.
    pub warm_retention: types::WarmBasisPolicy,
}

impl Default for MemoryConfig {
    fn default() -> Self {
        Self {
            limit: types::TreeMemoryLimit::DEFAULT,
            soft_per_mille: types::PerMille::new(500).unwrap_or_default(),
            switch_policy: types::DfsSwitchPolicy::Hysteretic,
            warm_retention: types::WarmBasisPolicy::BelowSoft,
        }
    }
}

impl MemoryConfig {
    /// Creates default tree-memory limits (`256 MiB`, `50%` soft hysteretic switching).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Computes the deterministic soft byte threshold (`limit * soft_per_mille / 1_000`).
    #[must_use]
    pub fn soft_bytes(self) -> u64 {
        let num =
            u128::from(self.limit.bytes()).saturating_mul(u128::from(self.soft_per_mille.get()));

        u64::try_from(num / u128::from(types::PerMille::MAX)).unwrap_or(u64::MAX)
    }
}

/// Epoch work slice target and sub-action grain sizes in raw deterministic units.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct WorkSliceConfig {
    /// Epoch work slice target per worker in raw deterministic units (default `8_192`).
    pub epoch_slice: types::PositiveWork,
    /// Sub-action scheduling grain in raw deterministic units (default `8_192`).
    pub grain: types::PositiveWork,
}

impl Default for WorkSliceConfig {
    fn default() -> Self {
        Self {
            epoch_slice: const_positive_work(8_192),
            grain: const_positive_work(8_192),
        }
    }
}

/// Deterministic work pricing weights, epoch slice size, and global work limit.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct WorkConfig {
    /// Dense per-1024 weights indexed in [`milp_core::clock::CounterFamily::ALL`] order.
    pub per_1024_weights: [u32; clock::CounterFamily::COUNT],
    /// Epoch work slice and sub-action grain targets.
    pub slice: WorkSliceConfig,
    /// Optional global deterministic raw work-unit limit across all workers.
    pub work_limit: Option<u64>,
    /// Minimum model size policy before launching parallel worker execution.
    pub parallel_threshold: types::ParallelThreshold,
}

impl Default for WorkConfig {
    fn default() -> Self {
        Self {
            per_1024_weights: clock::FamilyWeights::default().per_1024(),
            slice: WorkSliceConfig::default(),
            work_limit: None,
            parallel_threshold: types::ParallelThreshold::default(),
        }
    }
}

impl WorkConfig {
    /// Creates default work-pricing weights and epoch slice sizes.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns [`milp_core::clock::FamilyWeights`] constructed from `per_1024_weights`.
    #[must_use]
    pub const fn family_weights(self) -> clock::FamilyWeights {
        clock::FamilyWeights::new(self.per_1024_weights)
    }
}

/// Simplex pivot factor, floor, and node pivot cap configuration.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct LpPivotConfig {
    /// Row-count multiplier bounding maximum simplex pivots (`factor * rows + floor`).
    pub factor: u32,
    /// Minimum simplex pivot floor per root LP call (default `25_000`).
    pub floor: u32,
    /// Optional explicit per-node simplex pivot cap (default `0` = derive from row factor).
    pub max_node_pivots: types::PivotCap,
}

impl Default for LpPivotConfig {
    fn default() -> Self {
        Self {
            factor: 10,
            floor: 200,
            max_node_pivots: const_pivot_cap(50_000),
        }
    }
}

/// Underlying dual simplex LP solver options (`milp-lp`).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct LpConfig {
    /// Whether equilibrated geometric/Ruiz LP scaling is enabled.
    pub equilibrated_scaling: types::FeatureSwitch,
    /// Simplex pivot multipliers and node limits.
    pub pivots: LpPivotConfig,
    /// Target number of pivot updates before LU basis refactorization.
    pub refactor_amortised_rows: usize,
    /// Whether dual simplex runs LP presolve at the root LP solve.
    pub simplex_presolve: types::FeatureSwitch,
}

impl Default for LpConfig {
    fn default() -> Self {
        Self {
            equilibrated_scaling: types::FeatureSwitch::On,
            pivots: LpPivotConfig::default(),
            refactor_amortised_rows: 10_000,
            simplex_presolve: types::FeatureSwitch::On,
        }
    }
}

impl LpConfig {
    /// Creates default LP relaxation solver settings.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Converts this configuration into [`milp_lp::solver::LpOptions`].
    #[must_use]
    pub fn to_lp_options(self) -> lp_solver::LpOptions {
        let scaling = match self.equilibrated_scaling {
            types::FeatureSwitch::On => lp_solver::ScalingMode::Equilibrated,
            types::FeatureSwitch::Off => lp_solver::ScalingMode::BoxRow,
        };
        let presolve = match self.simplex_presolve {
            types::FeatureSwitch::On => lp_solver::PresolveMode::Auto,
            types::FeatureSwitch::Off => lp_solver::PresolveMode::Off,
        };
        let mut opts = lp_solver::LpOptions::new()
            .with_scaling(scaling)
            .with_presolve(presolve)
            .with_pivot_limit(Some(lp_solver::PivotLimit::new(
                self.pivots.max_node_pivots.get(),
            )));
        opts.refactor_amortised_rows = self.refactor_amortised_rows;

        opts
    }
}

/// Top-level validated solver configuration passed to `milp-mip` solve entry points.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct EngineConfig {
    /// Primal presolve settings.
    pub presolve: PresolveConfig,
    /// Cutting-plane settings.
    pub cuts: CutConfig,
    /// Underlying LP relaxation solver settings.
    pub lp: LpConfig,
    /// Branching and strong-branching settings.
    pub branch: BranchConfig,
    /// Diving, rapid LP-free, root sprint, and feasibility pump settings.
    pub dive: DiveConfig,
    /// Adaptive heuristic cadence, trigger priors, and sub-MIP LNS settings.
    pub heur: HeurConfig,
    /// Conflict analysis and clause learning settings.
    pub conflict: ConflictConfig,
    /// Restart and frontier selection switching settings.
    pub restart: RestartConfig,
    /// Deterministic tree memory cap and retention settings.
    pub memory: MemoryConfig,
    /// Deterministic work weights, epoch slices, work limits, and parallel thresholds.
    pub work: WorkConfig,
    /// Deterministic pseudo-random seed (`SplitMix64`).
    pub seed: u64,
    /// Logical worker execution policy.
    pub execution: types::ExecutionMode,
    /// Exact proof certification / VIPR output policy.
    pub certified: types::CertifiedMode,
    /// Whether pure-continuous single-level models bypass branch-and-cut via direct dual simplex.
    pub pure_lp: types::FeatureSwitch,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            presolve: PresolveConfig::default(),
            cuts: CutConfig::default(),
            lp: LpConfig::default(),
            branch: BranchConfig::default(),
            dive: DiveConfig::default(),
            heur: HeurConfig::default(),
            conflict: ConflictConfig::default(),
            restart: RestartConfig::default(),
            memory: MemoryConfig::default(),
            work: WorkConfig::default(),
            seed: 0,
            execution: types::ExecutionMode::Inline,
            certified: types::CertifiedMode::Off,
            pure_lp: types::FeatureSwitch::On,
        }
    }
}

impl EngineConfig {
    /// Creates the default calibrated solver configuration.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a pure branch-and-cut configuration with all primal heuristics, diving,
    /// root-sprint, pump, and sub-MIP neighborhoods disabled.
    #[must_use]
    pub fn without_heuristics() -> Self {
        Self {
            dive: DiveConfig::off(),
            heur: HeurConfig::off(),
            branch: BranchConfig {
                hybrid: types::HybridBranchMode::UnobservedOnly,
                ..BranchConfig::default()
            },
            restart: RestartConfig {
                rule: types::RestartRule::Off,
                ..RestartConfig::default()
            },
            ..Self::default()
        }
    }

    /// Creates a certifiable configuration with VIPR proof tracking enabled at the default
    /// proof cap (`1 << 30`), disabling uncertified reductions, cuts, and heuristics.
    #[must_use]
    pub fn certified() -> Self {
        Self::certified_with_cap(types::CertifiedMode::DEFAULT_CAP)
    }

    /// Creates a certifiable configuration with an explicit proof emission cap.
    #[must_use]
    pub fn certified_with_cap(proof_cap: u64) -> Self {
        Self {
            presolve: PresolveConfig::off(),
            cuts: CutConfig::off(),
            branch: BranchConfig {
                lookahead: LookaheadConfig {
                    cap: types::LookaheadCap::new(0).unwrap_or_default(),
                    schedule: types::LookaheadSchedule::DepthDecayed,
                    ..LookaheadConfig::default()
                },
                probing: ProbeConfig {
                    budget: ProbeBudgetConfig {
                        node_probe_cap: types::NodeProbeCapMode::Off,
                        ..ProbeBudgetConfig::default()
                    },
                    ..ProbeConfig::default()
                },
                hybrid: types::HybridBranchMode::UnobservedOnly,
                ..BranchConfig::default()
            },
            dive: DiveConfig::off(),
            heur: HeurConfig::off(),
            conflict: ConflictConfig {
                switches: ConflictSwitches {
                    proofs: types::FeatureSwitch::On,
                    objective_prop: types::FeatureSwitch::Off,
                    clauses: types::FeatureSwitch::Off,
                },
                ..ConflictConfig::default()
            },
            restart: RestartConfig {
                rule: types::RestartRule::Off,
                ..RestartConfig::default()
            },
            certified: types::CertifiedMode::On { proof_cap },
            ..Self::default()
        }
    }

    /// Returns the deterministic random seed.
    #[must_use]
    pub const fn seed(&self) -> u64 {
        self.seed
    }

    /// Returns a copy with an updated random seed.
    #[must_use]
    pub const fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Returns a copy with an updated execution mode.
    #[must_use]
    pub const fn with_execution(mut self, execution: types::ExecutionMode) -> Self {
        self.execution = execution;
        self
    }

    /// Returns a copy with an updated deterministic tree memory limit.
    #[must_use]
    pub const fn with_tree_memory_limit(mut self, limit: types::TreeMemoryLimit) -> Self {
        self.memory.limit = limit;
        self
    }

    /// Returns a copy with an updated deterministic global work limit.
    #[must_use]
    pub const fn with_work_limit(mut self, work_limit: Option<u64>) -> Self {
        self.work.work_limit = work_limit;
        self
    }

    /// Returns a copy with an updated pure-LP direct dispatch policy.
    #[must_use]
    pub const fn with_pure_lp(mut self, pure_lp: types::FeatureSwitch) -> Self {
        self.pure_lp = pure_lp;
        self
    }

    /// Returns a ratio helper converting per-mille values into [`milp_core::model::ratio::Ratio`].
    pub fn per_mille_ratio(
        value: types::PerMille,
    ) -> Result<model::ratio::Ratio, types::ConfigError> {
        model::ratio::Ratio::new(value.get(), types::PerMille::MAX).map_err(|_| {
            types::ConfigError::InvalidRatio {
                numerator: value.get(),
                denominator: types::PerMille::MAX,
            }
        })
    }
}

const fn const_pivot_cap(value: u32) -> types::PivotCap {
    match types::PivotCap::new(value) {
        Ok(val) => val,
        Err(_) => const_pivot_cap(0),
    }
}

const fn const_positive_work(value: u64) -> types::PositiveWork {
    match types::PositiveWork::new(value) {
        Ok(val) => val,
        Err(_) => const_positive_work(1),
    }
}

#[cfg(test)]
mod tests {
    use crate::config;
    use crate::config::types;

    #[test]
    fn default_without_heuristics_and_certified_presets_are_valid() {
        let def = config::EngineConfig::default();
        assert_eq!(def.seed(), 0);
        assert!(def.presolve.enabled.is_on());
        assert!(def.cuts.policy.enabled.is_on());
        assert!(def.dive.lp_free.rapid.is_on());
        assert!(def.heur.submip.rins.enabled.is_on());
        assert!(!def.certified.is_on());
        assert!(def.presolve.to_presolve_settings().is_ok());
        assert!(!def.cuts.to_cut_settings().families.is_empty());

        let no_heur = config::EngineConfig::without_heuristics();
        assert!(no_heur.dive.lp_free.rapid.is_off());
        assert!(no_heur.dive.lp_free.lp_jump.is_off());
        assert!(no_heur.dive.sprint.enabled.is_off());
        assert!(no_heur.heur.submip.rins.enabled.is_off());
        assert!(no_heur.heur.pace.breakout_enabled.is_off());
        assert_eq!(no_heur.dive.pass.budget, 0);

        let cert = config::EngineConfig::certified();
        assert!(cert.certified.is_on());
        assert!(cert.presolve.enabled.is_off());
        assert!(cert.cuts.policy.enabled.is_off());
        assert_eq!(cert.cuts.policy.family_boost, types::CutFamilyBoost::Fixed);
        assert_eq!(cert.branch.lookahead.cap.get(), 0);
        assert!(cert.conflict.switches.proofs.is_on());
        assert!(cert.conflict.switches.clauses.is_off());
    }

    #[test]
    fn checked_newtypes_enforce_bounds_and_convert_cleanly() {
        assert!(types::WorkerCount::new(0).is_err());
        assert!(types::WorkerCount::new(1025).is_err());
        assert!(types::WorkerCount::new(4).is_ok());

        assert!(types::TreeMemoryLimit::new(512).is_err());
        assert!(types::TreeMemoryLimit::new(1024).is_ok());

        assert!(types::PerMille::new(1001).is_err());
        assert!(types::RatioPpm::new(1_000_001).is_err());
        assert!(types::ReliabilityThreshold::new(1001).is_err());
        assert!(types::LookaheadCap::new(1025).is_err());
        assert!(types::PresolveRounds::new(0).is_err());
        assert!(types::PresolveEffort::new(0).is_err());

        let cfg = config::EngineConfig::default()
            .with_seed(42)
            .with_execution(types::ExecutionMode::Dedicated(
                types::WorkerCount::new(4).unwrap(),
            ));
        assert_eq!(cfg.seed(), 42);
        assert!(cfg.execution.to_core_execution().is_ok());
    }

    #[cfg(feature = "serde")]
    #[test]
    fn engine_config_round_trips_through_serde_json() {
        let cfg = config::EngineConfig::default().with_seed(9876);
        let encoded = serde_json::to_string(&cfg).unwrap();
        let decoded: config::EngineConfig = serde_json::from_str(&encoded).unwrap();
        assert_eq!(cfg, decoded);
    }
}
