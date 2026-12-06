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

/// Cutting-plane separation, round caps, and pool management configuration.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CutConfig {
    /// Bitmask over the nine separator families in [`milp_cuts::cut::SeparatorSlot::ALL`] order.
    pub family_bits: u16,
    /// Maximum root cutting-plane rounds.
    pub root_rounds: u32,
    /// Maximum tree-node cutting-plane rounds (typically 1 at selected shallow nodes).
    pub node_rounds: u32,
    /// Maximum search depth eligible for tree-node cutting-plane separation.
    pub node_max_depth: u32,
    /// Minimum processed nodes before tree-node cuts engage.
    pub node_min_processed: u64,
    /// Root cutting-plane work cap multiple relative to root LP work.
    pub work_cap_multiple: u32,
    /// Minimum work floor (in raw units) granted to root cutting planes.
    pub work_cap_floor: u64,
    /// Maximum Gomory tableau candidate rows per round.
    pub gomory_candidates: u32,
    /// Maximum Gomory separation passes across a root solve.
    pub gomory_max_passes: u32,
    /// Maximum cuts selected per round.
    pub round_cap: u32,
    /// Maximum active/pooled cuts retained in [`milp_cuts::pool::CutPool`].
    pub pool_capacity: u32,
    /// Maximum node-local cuts permitted at a single search node.
    pub node_local_cap: u32,
    /// Whether root reduced-cost / dual bound fixing runs during root cuts.
    pub root_fixing: types::FeatureSwitch,
    /// Whether cutting-plane generation is enabled at all.
    pub enabled: types::FeatureSwitch,
}

impl Default for CutConfig {
    fn default() -> Self {
        let family_bits = (1_u16 << cut::SeparatorSlot::Knapsack.index())
            | (1_u16 << cut::SeparatorSlot::Mir.index())
            | (1_u16 << cut::SeparatorSlot::Clique.index())
            | (1_u16 << cut::SeparatorSlot::ZeroHalf.index())
            | (1_u16 << cut::SeparatorSlot::Gomory.index());
        Self {
            family_bits,
            root_rounds: 16,
            node_rounds: 1,
            node_max_depth: 8,
            node_min_processed: 8,
            work_cap_multiple: 2,
            work_cap_floor: 65_536,
            gomory_candidates: 48,
            gomory_max_passes: 3,
            round_cap: 64,
            pool_capacity: 4_096,
            node_local_cap: 32,
            root_fixing: types::FeatureSwitch::On,
            enabled: types::FeatureSwitch::On,
        }
    }
}

impl CutConfig {
    /// Creates default cutting-plane settings with all nine exact separator families enabled.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns a configuration with all cutting planes disabled.
    #[must_use]
    pub fn off() -> Self {
        Self {
            family_bits: 0,
            root_rounds: 0,
            node_rounds: 0,
            root_fixing: types::FeatureSwitch::Off,
            enabled: types::FeatureSwitch::Off,
            ..Self::default()
        }
    }

    /// Converts this configuration into [`milp_cuts::settings::CutSettings`].
    #[must_use]
    pub fn to_cut_settings(self) -> cut_settings::CutSettings {
        let mut mask = cut_settings::FamilyMask::empty();
        if self.enabled.is_on() {
            for slot in cut::SeparatorSlot::ALL {
                if (self.family_bits & (1_u16 << slot.index())) != 0 {
                    mask = mask.with(slot);
                }
            }
        }
        let mut settings = cut_settings::CutSettings::new();
        settings.families = mask;
        settings.selection.score = cut_settings::ScoreRule::Integral;
        settings.selection.round_cap = cut_settings::Count::new(self.round_cap);
        settings.selection.pool_capacity = cut_settings::Count::new(self.pool_capacity);
        settings.gomory.candidates = cut_settings::Count::new(self.gomory_candidates);

        settings
    }
}

/// Branching, pseudocost, reliability, and strong-branching configuration.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BranchConfig {
    /// Minimum observations on both child sides before a variable is deemed reliable (default `4`).
    pub reliability: types::ReliabilityThreshold,
    /// Consecutive non-improving strong-branching probes before stopping (default `8`).
    pub lookahead: types::LookaheadCap,
    /// Depth schedule applied to `lookahead`.
    pub lookahead_schedule: types::LookaheadSchedule,
    /// Base simplex pivot cap per strong-branching child probe (default `32`).
    pub strong_pivots: types::PivotCap,
    /// Minimum adaptive strong-branching pivot cap (default `32`).
    pub min_probe_pivots: types::PivotCap,
    /// Maximum adaptive strong-branching pivot cap (default `96`).
    pub max_probe_pivots: types::PivotCap,
    /// Per-slice deterministic strong-branching probe work budget (default `4_096`).
    pub probe_budget: types::PositiveWork,
    /// Optional depth-scaled strong-branching ceiling per node.
    pub node_probe_cap: types::NodeProbeCapMode,
    /// Hybrid pseudocost + conflict/closure/inference scoring mode.
    pub hybrid: types::HybridBranchMode,
    /// Target fraction (in PPM) of strong-branching probes resolving to an LP optimum (default `750_000`).
    pub observation_target_ppm: types::RatioPpm,
    /// Maximum search depth (`depth < parallel_sb_depth`) eligible for batched parallel strong branching (default `4`).
    pub parallel_sb_depth: u32,
    /// Minimum strong-branching scale floor in PPM (default `250_000`).
    pub min_sb_scale_ppm: types::RatioPpm,
    /// Depth half-life for adaptive strong-branching scaling (default `8`).
    pub depth_half_life: u32,
    /// Base probe count per node in adaptive mode (default `16`).
    pub base_node_probes: u32,
}

impl Default for BranchConfig {
    fn default() -> Self {
        Self {
            reliability: types::ReliabilityThreshold::DEFAULT,
            lookahead: types::LookaheadCap::DEFAULT,
            lookahead_schedule: types::LookaheadSchedule::DepthDecayed,
            strong_pivots: types::PivotCap::new(32)
                .unwrap_or(types::PivotCap::new(0).unwrap_or_else(|_| unreachable_pivot())),
            min_probe_pivots: types::PivotCap::new(32).unwrap_or_else(|_| unreachable_pivot()),
            max_probe_pivots: types::PivotCap::new(96).unwrap_or_else(|_| unreachable_pivot()),
            probe_budget: types::PositiveWork::new(4_096).unwrap_or(const_one_work()),
            node_probe_cap: types::NodeProbeCapMode::Off,
            hybrid: types::HybridBranchMode::UnobservedOnly,
            observation_target_ppm: types::RatioPpm::new(750_000).unwrap_or(types::RatioPpm::ONE),
            parallel_sb_depth: 4,
            min_sb_scale_ppm: types::RatioPpm::new(250_000).unwrap_or(types::RatioPpm::ONE),
            depth_half_life: 8,
            base_node_probes: 16,
        }
    }
}

const fn unreachable_pivot() -> types::PivotCap {
    match types::PivotCap::new(0) {
        Ok(val) => val,
        Err(_) => unreachable_pivot(),
    }
}

const fn const_one_work() -> types::PositiveWork {
    match types::PositiveWork::new(1) {
        Ok(val) => val,
        Err(_) => const_one_work(),
    }
}

impl BranchConfig {
    /// Creates default branching settings (`reliability=4`, `lookahead=8`, `strong_pivots=32`).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

/// LP-guided diving, root sprint, and root feasibility pump configuration.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DiveConfig {
    /// Nominal node interval between tree LP dives (default `64`).
    pub period: u64,
    /// Early node interval while node count `< until` (default `8`).
    pub early: u64,
    /// Node count threshold after which `period` replaces `early` (default `64`).
    pub until: u64,
    /// Per-LP pivot cap during dive descent (default `64`).
    pub pivots: types::PivotCap,
    /// Base raw work budget per dive attempt (default `32_768`).
    pub budget: u64,
    /// Maximum grain multiplier per dive attempt (default `4`).
    pub grains: u64,
    /// Whether LP-free shift-and-propagate rapid starts are enabled.
    pub rapid: types::FeatureSwitch,
    /// Initial seed strategy set used by shift-and-propagate.
    pub rapid_starts: types::RapidStartSet,
    /// Whether LP-guided feasibility/cutoff jump passes run.
    pub lp_jump: types::FeatureSwitch,
    /// Whether scaled relative gap checks allow jump polishing on mixed problems.
    pub scaled_polish: types::FeatureSwitch,
    /// Whether post-root sprint cycles run when no incumbent is held.
    pub root_sprint: types::FeatureSwitch,
    /// Minimum work budget floor granted to root sprint (default `131_072`).
    pub root_sprint_base: u64,
    /// Multiplier over root LP ticks for root sprint budget (default `1`).
    pub root_sprint_factor: u64,
    /// Operating mode of the root feasibility pump.
    pub pump_mode: types::PumpMode,
    /// Stage at which the root feasibility pump triggers.
    pub pump_seat: types::PumpSeat,
    /// Maximum projection rounds in binary pump stage (default `10_000`).
    pub pump_binary_rounds: u32,
    /// Maximum projection rounds in general-integer pump stage (default `2_000`).
    pub pump_integer_rounds: u32,
    /// Root LP work multiplier bounding feasibility pump effort (default `2`).
    pub pump_work_factor: u64,
    /// Grain multiplier added to feasibility pump cap (default `8`).
    pub pump_grains: u64,
    /// Minimum and maximum column flips `(min, max)` on feasibility pump cycle stall (default `(10, 30)`).
    pub pump_flips: (u32, u32),
}

impl Default for DiveConfig {
    fn default() -> Self {
        Self {
            period: 64,
            early: 8,
            until: 64,
            pivots: types::PivotCap::new(64).unwrap_or_else(|_| unreachable_pivot()),
            budget: 32_768,
            grains: 4,
            rapid: types::FeatureSwitch::On,
            rapid_starts: types::RapidStartSet::Extended,
            lp_jump: types::FeatureSwitch::On,
            scaled_polish: types::FeatureSwitch::On,
            root_sprint: types::FeatureSwitch::On,
            root_sprint_base: 131_072,
            root_sprint_factor: 1,
            pump_mode: types::PumpMode::Objective,
            pump_seat: types::PumpSeat::RootLp,
            pump_binary_rounds: 10_000,
            pump_integer_rounds: 2_000,
            pump_work_factor: 2,
            pump_grains: 8,
            pump_flips: (10, 30),
        }
    }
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
            budget: 0,
            rapid: types::FeatureSwitch::Off,
            lp_jump: types::FeatureSwitch::Off,
            scaled_polish: types::FeatureSwitch::Off,
            root_sprint: types::FeatureSwitch::Off,
            pump_mode: types::PumpMode::Off,
            ..Self::default()
        }
    }
}

/// Adaptive heuristic manager priors, cooldowns, and LNS sub-MIP parameters.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct HeurConfig {
    /// Base LP-work cooldown for first-point LP-free heuristics (default `16_384`).
    pub first_point_cooldown: u64,
    /// Base LP-work cooldown for LP-guided diving (default `8_192`).
    pub dive_cooldown: u64,
    /// Base LP-work cooldown for rapid shift-and-propagate (default `32_768`).
    pub rapid_cooldown: u64,
    /// Base LP-work cooldown for LP-guided jump walks (default `32_768`).
    pub lp_jump_cooldown: u64,
    /// Base LP-work cooldown for RINS sub-MIP neighborhoods (default `65_536`).
    pub rins_cooldown: u64,
    /// Base LP-work cooldown for tree RENS sub-MIP neighborhoods (default `16_384`).
    pub tree_rens_cooldown: u64,
    /// Base LP-work cooldown for breakout/repair tail passes (default `8_192`).
    pub tail_cooldown: u64,
    /// Base LP-work cooldown for search restarts (default `65_536`).
    pub restart_cooldown: u64,
    /// Maximum exponential miss-backoff shift (`1 << shift`, default `5` = 32x).
    pub backoff_cap_shift: u32,
    /// Minimum LP-work floor stabilizing early adaptive trigger checks (default `16_384`).
    pub lp_floor: u64,
    /// Whether RINS / Soft-RINS sub-MIP neighborhoods are enabled.
    pub rins_enabled: types::FeatureSwitch,
    /// Minimum per-mille agreement floor for RINS/Soft-RINS (default `250` = 25%).
    pub rins_floor_per_mille: types::PerMille,
    /// Tree-node period between RENS attempts (default `8`).
    pub tree_rens_period: u64,
    /// Maximum tree RENS runs per level (default `8`).
    pub tree_rens_max_runs: u32,
    /// Whether Local Branching neighborhood search is enabled.
    pub local_branching_enabled: types::FeatureSwitch,
    /// Initial Hamming-ball radius `k` for Local Branching (default `20`).
    pub local_branching_radius: u32,
    /// Whether Proximity Search is enabled.
    pub proximity_enabled: types::FeatureSwitch,
    /// Whether Breakout violation repair is enabled.
    pub breakout_enabled: types::FeatureSwitch,
    /// Sub-MIP work share relative to parent tree work in per-mille (default `500` = 50%).
    pub submip_share_per_mille: types::PerMille,
    /// Maximum grain multiplier allocated to one sub-MIP invocation (default `128`).
    pub submip_max_grains: u64,
    /// Deterministic work chunk size per epoch for sub-MIP execution (default `16_384`).
    pub submip_chunk_work: u64,
}

impl Default for HeurConfig {
    fn default() -> Self {
        Self {
            first_point_cooldown: 16_384,
            dive_cooldown: 8_192,
            rapid_cooldown: 32_768,
            lp_jump_cooldown: 32_768,
            rins_cooldown: 65_536,
            tree_rens_cooldown: 16_384,
            tail_cooldown: 8_192,
            restart_cooldown: 65_536,
            backoff_cap_shift: 5,
            lp_floor: 16_384,
            rins_enabled: types::FeatureSwitch::On,
            rins_floor_per_mille: types::PerMille::new(250).unwrap_or_default(),
            tree_rens_period: 8,
            tree_rens_max_runs: 8,
            local_branching_enabled: types::FeatureSwitch::On,
            local_branching_radius: 20,
            proximity_enabled: types::FeatureSwitch::On,
            breakout_enabled: types::FeatureSwitch::On,
            submip_share_per_mille: types::PerMille::new(250).unwrap_or_default(),
            submip_max_grains: 128,
            submip_chunk_work: 16_384,
        }
    }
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
            rins_enabled: types::FeatureSwitch::Off,
            tree_rens_max_runs: 0,
            local_branching_enabled: types::FeatureSwitch::Off,
            proximity_enabled: types::FeatureSwitch::Off,
            breakout_enabled: types::FeatureSwitch::Off,
            ..Self::default()
        }
    }
}

/// Search tree restart, plunging, and conflict-learning configuration.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RestartConfig {
    /// Restart trigger bounds (`Off` or `Bounded`).
    pub rule: types::RestartRule,
    /// How open nodes are handled on restart (`CleanFrontier` or `RestartRoot`).
    pub scope: types::RestartScope,
    /// Relative gap threshold for child plunging (`numerator / 1000`, default `250` = 25%).
    pub plunge_gap_per_mille: types::PerMille,
}

impl Default for RestartConfig {
    fn default() -> Self {
        Self {
            rule: types::RestartRule::default(),
            scope: types::RestartScope::CleanFrontier,
            plunge_gap_per_mille: types::PerMille::new(250).unwrap_or_default(),
        }
    }
}

impl RestartConfig {
    /// Creates default restart and plunging settings.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

/// Conflict analysis, 1-UIP clause learning, and objective-cutoff propagation settings.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ConflictConfig {
    /// Whether exact dual-proof conflict row extraction runs on infeasible/cutoff leaves.
    pub proofs: types::FeatureSwitch,
    /// Whether single-sweep objective-cutoff propagation runs.
    pub objective_prop: types::FeatureSwitch,
    /// Whether 1-UIP conflict clause learning and 2-watched-literal propagation run.
    pub clauses: types::FeatureSwitch,
    /// Maximum stored learned clauses (default `4_096`).
    pub max_clauses: u32,
    /// Maximum literals allowed in a learned conflict clause (default `64`).
    pub max_width: u32,
    /// Maximum nonzeros read per dual-proof extraction (default `262_144`).
    pub analysis_cap: u64,
    /// Maximum kept support size for extracted conflict rows (default `256`).
    pub support_cap: u32,
    /// Maximum watched-literal steps per propagation sweep (default `65_536`).
    pub sweep_cap: u64,
}

impl Default for ConflictConfig {
    fn default() -> Self {
        Self {
            proofs: types::FeatureSwitch::On,
            objective_prop: types::FeatureSwitch::On,
            clauses: types::FeatureSwitch::On,
            max_clauses: 4_096,
            max_width: 64,
            analysis_cap: 262_144,
            support_cap: 256,
            sweep_cap: 65_536,
        }
    }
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
    /// Creates default tree memory settings (`2 GiB` hard limit, 50% hysteretic DFS switch).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the soft memory threshold in declared bytes.
    #[must_use]
    pub fn soft_bytes(self) -> u64 {
        u128::from(self.limit.bytes())
            .saturating_mul(u128::from(self.soft_per_mille.get()))
            .checked_div(1_000)
            .and_then(|val| u64::try_from(val).ok())
            .unwrap_or(u64::MAX)
    }
}

/// Deterministic work pricing weights, epoch slice size, and global work limit.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct WorkConfig {
    /// Dense per-1024 weights indexed in [`milp_core::clock::CounterFamily::ALL`] order.
    pub per_1024_weights: [u32; clock::CounterFamily::COUNT],
    /// Epoch work slice target per worker in raw deterministic units (default `8_192`).
    pub epoch_slice: types::PositiveWork,
    /// Sub-action scheduling grain in raw deterministic units (default `8_192`).
    pub grain: types::PositiveWork,
    /// Optional global deterministic raw work-unit limit across all workers.
    pub work_limit: Option<u64>,
}

impl Default for WorkConfig {
    fn default() -> Self {
        Self {
            per_1024_weights: clock::FamilyWeights::default().per_1024(),
            epoch_slice: types::PositiveWork::new(8_192).unwrap_or(const_one_work()),
            grain: types::PositiveWork::new(8_192).unwrap_or(const_one_work()),
            work_limit: None,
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

/// Node LP relaxation scaling, pivot-limit, and held-row configuration.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LpConfig {
    /// Scaling policy (`Equilibrated` vs `BoxRow`).
    pub equilibrated_scaling: types::FeatureSwitch,
    /// Warm-start node pivot factor relative to mean node pivots (default `10`).
    pub pivot_factor: u32,
    /// Minimum node LP pivot budget floor (default `200`).
    pub pivot_floor: u32,
    /// Maximum node LP pivot cap per solve call (default `50_000`).
    pub max_node_pivots: types::PivotCap,
    /// Number of rows threshold triggering amortised refactorisation (default `10_000`).
    pub refactor_amortised_rows: usize,
    /// Whether primal/dual simplex presolve runs on fresh LP solves.
    pub simplex_presolve: types::FeatureSwitch,
}

impl Default for LpConfig {
    fn default() -> Self {
        Self {
            equilibrated_scaling: types::FeatureSwitch::On,
            pivot_factor: 10,
            pivot_floor: 200,
            max_node_pivots: types::PivotCap::new(50_000).unwrap_or_else(|_| unreachable_pivot()),
            refactor_amortised_rows: 10_000,
            simplex_presolve: types::FeatureSwitch::On,
        }
    }
}

impl LpConfig {
    /// Creates default LP relaxation options.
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
            .with_pivot_limit(Some(lp_solver::PivotLimit::new(self.max_node_pivots.get())));
        opts.refactor_amortised_rows = self.refactor_amortised_rows;

        opts
    }
}

/// Complete, validated solver configuration for `milp-mip`.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct EngineConfig {
    /// Presolve reduction settings.
    pub presolve: PresolveConfig,
    /// Cutting-plane separation and pool settings.
    pub cuts: CutConfig,
    /// Node LP relaxation settings.
    pub lp: LpConfig,
    /// Branching, pseudocost, and strong-branching settings.
    pub branch: BranchConfig,
    /// Diving, rapid shift-and-propagate, root sprint, and feasibility pump settings.
    pub dive: DiveConfig,
    /// Adaptive heuristic scheduling and sub-MIP neighborhood settings.
    pub heur: HeurConfig,
    /// Conflict analysis and 1-UIP clause learning settings.
    pub conflict: ConflictConfig,
    /// Search tree restart and plunging settings.
    pub restart: RestartConfig,
    /// Deterministic tree memory limit and DFS switching settings.
    pub memory: MemoryConfig,
    /// Deterministic work weights and epoch budgets.
    pub work: WorkConfig,
    /// Deterministic pseudo-random seed (`SplitMix64`).
    pub seed: u64,
    /// Logical worker execution policy.
    pub execution: types::ExecutionMode,
    /// Exact proof certification / VIPR output policy.
    pub certified: types::CertifiedMode,
    /// Whether pure-continuous single-level models bypass branch-and-cut via direct dual simplex.
    #[cfg_attr(feature = "serde", serde(default = "default_pure_lp_switch"))]
    pub pure_lp: types::FeatureSwitch,
}

#[cfg(feature = "serde")]
const fn default_pure_lp_switch() -> types::FeatureSwitch {
    types::FeatureSwitch::On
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
                lookahead: types::LookaheadCap::new(0).unwrap_or_default(),
                lookahead_schedule: types::LookaheadSchedule::DepthDecayed,
                node_probe_cap: types::NodeProbeCapMode::Off,
                hybrid: types::HybridBranchMode::UnobservedOnly,
                ..BranchConfig::default()
            },
            dive: DiveConfig::off(),
            heur: HeurConfig::off(),
            conflict: ConflictConfig {
                proofs: types::FeatureSwitch::On,
                objective_prop: types::FeatureSwitch::Off,
                clauses: types::FeatureSwitch::Off,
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

#[cfg(test)]
mod tests {
    use crate::config;
    use crate::config::types;

    #[test]
    fn default_without_heuristics_and_certified_presets_are_valid() {
        let def = config::EngineConfig::default();
        assert_eq!(def.seed(), 0);
        assert!(def.presolve.enabled.is_on());
        assert!(def.cuts.enabled.is_on());
        assert!(def.dive.rapid.is_on());
        assert!(def.heur.rins_enabled.is_on());
        assert!(!def.certified.is_on());
        assert!(def.presolve.to_presolve_settings().is_ok());
        assert!(!def.cuts.to_cut_settings().families.is_empty());

        let no_heur = config::EngineConfig::without_heuristics();
        assert!(no_heur.dive.rapid.is_off());
        assert!(no_heur.dive.lp_jump.is_off());
        assert!(no_heur.dive.root_sprint.is_off());
        assert!(no_heur.heur.rins_enabled.is_off());
        assert!(no_heur.heur.breakout_enabled.is_off());
        assert_eq!(no_heur.dive.budget, 0);

        let cert = config::EngineConfig::certified();
        assert!(cert.certified.is_on());
        assert!(cert.presolve.enabled.is_off());
        assert!(cert.cuts.enabled.is_off());
        assert_eq!(cert.branch.lookahead.get(), 0);
        assert!(cert.conflict.proofs.is_on());
        assert!(cert.conflict.clauses.is_off());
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
