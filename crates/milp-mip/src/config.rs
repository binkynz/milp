//! Unified validated solver configuration ([`EngineConfig`]) covering presolve, cutting
//! planes, branching, diving, adaptive heuristics, restarts, deterministic tree memory limits,
//! work-unit pricing weights, execution policy, and exact proof certification.
//!
//! All numeric parameters use checked newtypes or bounded domain enums from [`crate::config::types`]
//! so invalid configurations are unrepresentable. Optional `serde` serialization is enabled via the
//! `serde` feature flag.

pub mod types;

mod defaults;
mod presets;
#[cfg(test)]
mod tests;

use milp_core::clock;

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
    /// Policy governing optional matrix-shape root family augmentation (`StrongCg`/`Implied`/`Flow`).
    pub family_boost: types::CutFamilyBoost,
    /// Whether root reduced-cost / dual bound fixing runs during root cuts.
    pub root_fixing: types::FeatureSwitch,
}

/// Cutting-plane round frequency and depth scheduling limits.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct CutScheduleConfig {
    /// Maximum root cutting-plane rounds.
    pub root_rounds: types::RoundCap,
    /// Maximum tree-node cutting-plane rounds (typically `1` at selected shallow nodes).
    pub node_rounds: types::RoundCap,
    /// Maximum search depth eligible for tree-node cutting-plane separation.
    pub node_max_depth: types::DepthBound,
    /// Minimum processed nodes before tree-node cuts engage.
    pub node_min_processed: types::NodeCount,
    /// Maximum shallow depth receiving unconditional single-worker tree cuts (`0` disables, default `4`).
    pub node_shallow_depth: types::DepthBound,
    /// Maximum shallow depth receiving unconditional parallel tree cuts (`0` disables, default `4`).
    pub node_parallel_shallow_depth: types::DepthBound,
    /// Denominator bounding cumulative tree-cut work as `lp_ref / denom + floor` (default `8`).
    pub node_work_share_denom: types::PositiveCapacity,
    /// Minimum cumulative deterministic work floor (in raw units) granted to tree-node cutting
    /// planes before enforcing `node_work_share_denom` (default `16_384`).
    pub node_work_floor: types::WorkUnits,
}

/// Cutting-plane work budgets and Gomory pass limits.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct CutLimitConfig {
    /// Root cutting-plane work cap multiple relative to root LP work.
    pub work_cap_multiple: types::ScaleMultiple,
    /// Minimum work floor (in raw units) granted to root cutting planes.
    pub work_cap_floor: types::WorkUnits,
    /// Maximum Gomory tableau candidate rows per round.
    pub gomory_candidates: types::CapacityCount,
    /// Maximum Gomory separation passes across a root solve.
    pub gomory_max_passes: types::RoundCap,
}

/// Cutting-plane selection and pool capacity settings.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct CutStorageConfig {
    /// Maximum cuts selected per round.
    pub round_cap: types::CapacityCount,
    /// Maximum active/pooled cuts retained in [`milp_cuts::pool::CutPool`].
    pub pool_capacity: types::CapacityCount,
    /// Maximum node-local cuts permitted at a single search node.
    pub node_local_cap: types::CapacityCount,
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
    pub parallel_sb_depth: types::DepthBound,
    /// Depth half-life for adaptive strong-branching scaling (default `8`).
    pub depth_half_life: types::DepthHalfLife,
    /// Minimum search depth (`depth >= share_abort_min_depth`) eligible for adaptive SB share abort (default `2`).
    pub share_abort_min_depth: types::DepthBound,
    /// Absolute score improvement floor (in `1e-12` units) required to reset lookahead fails (default `100`, i.e. `1e-10`).
    pub score_improve_abs_picos: types::ScoreImprovementFloor,
    /// Relative score improvement floor (in PPM) required to reset lookahead fails (default `1`, i.e. `1e-6`).
    pub score_improve_rel_ppm: types::RatioPpm,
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

/// Strong-branching probe work budget and per-node probe ceilings.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct ProbeBudgetConfig {
    /// Per-node deterministic strong-branching probe work budget ceiling (default `4_096`).
    pub work: types::PositiveWork,
    /// Minimum per-node deterministic strong-branching probe work budget under scaling and backoff (default `2_048`).
    pub min_work: types::PositiveWork,
    /// Safety multiplier on `work_cap` bounding single-probe continuation before chunk stop (default `3`).
    pub hard_work_mult: types::ScaleMultiple,
    /// Optional depth-scaled strong-branching ceiling per node.
    pub node_probe_cap: types::NodeProbeCapMode,
    /// Base probe count per node in adaptive mode (default `16`).
    pub base_node_probes: types::ProbeCount,
    /// Probe-count multiplier used at shallow depths (`depth <= 1`, default `4`).
    pub shallow_probe_mult: types::ScaleMultiple,
    /// Strong-branching work share denominator (`sb_ticks * factor > lp_ticks` triggers abort, default `3`).
    pub share_abort_factor: types::ScaleMultiple,
}

/// Cross-node cooldown policy triggered when consecutive strong-branching rounds yield zero dual gain.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct StrongBranchBackoffConfig {
    /// Master switch for cross-node zero-gain strong-branching cooldown (default `On`).
    pub enabled: types::FeatureSwitch,
    /// Consecutive zero-gain rounds required before entering cooldown (`0` disables cooldown trigger, default `4`).
    pub trigger_rounds: types::RoundCap,
    /// Base number of processed nodes skipped in cooldown after triggering (default `4`).
    pub base_cooldown_nodes: types::NodeCount,
    /// Maximum exponential doubling shift applied to `base_cooldown_nodes` (default `5`).
    pub max_backoff_shift: types::ShiftCap,
    /// Absolute per-side LP objective gain floor (in `1e-12` units) below which a solved probe counts as zero-gain (default `1_000`, i.e. `1e-9`).
    pub zero_gain_abs_picos: types::ScoreImprovementFloor,
    /// Relative LP objective gain floor (in PPM of `|parent_obj|`) below which a solved probe counts as zero-gain (default `1`, i.e. `1e-6`).
    pub zero_gain_rel_ppm: types::RatioPpm,
}

/// Strong-branching probe pivot caps, probe work budget, observation scaling, and backoff.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct ProbeConfig {
    /// Simplex pivot bounds per strong-branching child probe.
    pub pivots: ProbePivotCaps,
    /// Probe work budget and node probe ceilings.
    pub budget: ProbeBudgetConfig,
    /// Cross-node zero-gain strong-branching cooldown parameters.
    pub backoff: StrongBranchBackoffConfig,
    /// Target fraction (in PPM) of strong-branching probes resolving to an LP optimum (default `750_000`).
    pub observation_target_ppm: types::RatioPpm,
    /// Minimum strong-branching scale floor in PPM (default `250_000`).
    pub min_sb_scale_ppm: types::RatioPpm,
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

/// Tree-diving frequency and batch sizing parameters.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct DiveCadenceConfig {
    /// Nominal node interval between tree LP dives (default `64`).
    pub period: types::NodeCount,
    /// Early node interval while node count `< until` (default `8`).
    pub early: types::NodeCount,
    /// Node count threshold after which `period` replaces `early` (default `64`).
    pub until: types::NodeCount,
    /// Width-aware dive batch candidate cap policy.
    pub batch: types::DiveBatchPolicy,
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
    pub budget: types::WorkUnits,
    /// Maximum grain multiplier per dive attempt (default `4`).
    pub grains: types::WorkFactor,
    /// Per-LP pivot cap during dive descent (default `64`).
    pub pivots: types::PivotCap,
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

/// Post-root sprint heuristic settings.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct RootSprintConfig {
    /// Whether post-root sprint cycles run when no incumbent is held.
    pub enabled: types::FeatureSwitch,
    /// Minimum work budget floor granted to root sprint (default `131_072`).
    pub base_work: types::WorkUnits,
    /// Multiplier over root LP ticks for root sprint budget (default `1`).
    pub work_factor: types::WorkFactor,
}

/// Feasibility pump iteration and work limits.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct PumpBoundsConfig {
    /// Maximum projection rounds in binary pump stage (default `10_000`).
    pub binary_rounds: types::RoundCap,
    /// Consecutive non-improving rounds tolerated in binary pump stage (default `24`).
    pub binary_stall: types::RoundCap,
    /// Maximum projection rounds in general-integer pump stage (default `2_000`).
    pub integer_rounds: types::RoundCap,
    /// Consecutive non-improving rounds tolerated in general-integer pump stage (default `64`).
    pub integer_stall: types::RoundCap,
    /// Root LP work multiplier bounding feasibility pump effort (default `2`).
    pub work_factor: types::WorkFactor,
    /// Grain multiplier added to feasibility pump cap (default `8`).
    pub grains: types::WorkFactor,
}

/// Objective-blending weight and decay schedule for the objective feasibility pump.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct PumpBlendConfig {
    /// Starting normalized objective weight in PPM (default `500_000`).
    pub initial_ppm: types::RatioPpm,
    /// Per-round multiplicative decay applied to objective weight in PPM (default `650_000`).
    pub decay_ppm: types::RatioPpm,
    /// Minimum positive objective weight in PPM before snapping to pure `0` feasibility (default `10_000`).
    pub min_ppm: types::RatioPpm,
    /// Consecutive distance-stall rounds before dropping objective blending to `0` (default `8`).
    pub stall_zero_rounds: types::RoundCap,
}

/// Simplex pivot limits for feasibility pump initial, projection, and continuous completion LPs.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct PumpPivotConfig {
    /// Pivot cap when solving the pump's fallback initial LP relaxation (default `5_000`).
    pub initial_lp: types::PivotCap,
    /// Base projection-LP pivot limit floor (default `2_000`).
    pub projection_min: types::PivotCap,
    /// Maximum row-scaled projection-LP pivot limit (default `8_192`).
    pub projection_max: types::PivotCap,
    /// Minimum continuous-completion LP pivot limit floor (default `1_000`).
    pub completion_min: types::PivotCap,
    /// Maximum row-scaled continuous-completion LP pivot limit (default `16_384`).
    pub completion_max: types::PivotCap,
}

/// Minimum and maximum variable flips applied on feasibility pump cycle stalls.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct PumpFlipsConfig {
    /// Minimum column flips per perturbation (default `10`).
    pub min: types::CapacityCount,
    /// Maximum column flips per perturbation (default `30`).
    pub max: types::CapacityCount,
}

/// Root feasibility pump mode and perturbation limits.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct PumpConfig {
    /// Operating mode of the root feasibility pump.
    pub mode: types::PumpMode,
    /// Projection round and work limits.
    pub bounds: PumpBoundsConfig,
    /// Objective blending weight and decay parameters.
    pub blend: PumpBlendConfig,
    /// Adaptive initial, projection, and continuous-completion LP pivot caps.
    pub pivots: PumpPivotConfig,
    /// Cycle-stall random flip bounds.
    pub flips: PumpFlipsConfig,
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

/// Base LP-work cooldowns for primal constructive and diving heuristics.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct HeurCoreCooldowns {
    /// Base LP-work cooldown for first-point LP-free heuristics (default `16_384`).
    pub first_point: types::WorkUnits,
    /// Base LP-work cooldown for LP-guided diving (default `8_192`).
    pub dive: types::WorkUnits,
    /// Base LP-work cooldown for rapid shift-and-propagate (default `32_768`).
    pub rapid: types::WorkUnits,
    /// Base LP-work cooldown for LP-guided jump walks (default `32_768`).
    pub lp_jump: types::WorkUnits,
}

/// Base LP-work cooldowns for neighborhood sub-MIPs, tail repair, and restarts.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct HeurNeighborhoodCooldowns {
    /// Base LP-work cooldown for RINS sub-MIP neighborhoods (default `65_536`).
    pub rins: types::WorkUnits,
    /// Base LP-work cooldown for tree RENS sub-MIP neighborhoods (default `16_384`).
    pub tree_rens: types::WorkUnits,
    /// Base LP-work cooldown for breakout/repair tail passes (default `8_192`).
    pub tail: types::WorkUnits,
    /// Base LP-work cooldown for search restarts (default `65_536`).
    pub restart: types::WorkUnits,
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

/// Backoff pacing, root/deferred heuristic phase caps, and LP-free tail repair settings.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct HeurPaceConfig {
    /// Maximum exponential miss-backoff shift (`1 << shift`, default `5` = 32x).
    pub backoff_cap_shift: types::ShiftCap,
    /// Minimum LP-work floor stabilizing early adaptive trigger checks (default `16_384`).
    pub lp_floor: types::PositiveWork,
    /// Whether Breakout violation repair is enabled.
    pub breakout_enabled: types::FeatureSwitch,
    /// Minimum root heuristic phase budget (and sequential role floor) with an incumbent (default `65_536`).
    pub root_inc_floor: types::WorkUnits,
    /// Minimum root heuristic phase budget without an incumbent (default `131_072`).
    pub root_no_inc_floor: types::WorkUnits,
    /// Maximum single-worker root heuristic phase budget (default `8_388_608`).
    pub root_phase_max: types::WorkUnits,
    /// Root LP work multiplier scaling root heuristic budget without an incumbent (default `4`).
    pub root_no_inc_lp_factor: types::WorkFactor,
    /// Maximum aggregate parallel root heuristic phase budget with an incumbent (default `4_194_304`).
    pub root_parallel_inc_max: types::WorkUnits,
    /// Minimum per-worker budget floor for parallel root heuristics with an incumbent (default `32_768`).
    pub root_parallel_worker_floor: types::WorkUnits,
    /// Minimum budget for deferred post-LP root pump and sprint heuristics (default `32_768`).
    pub deferred_root_floor: types::WorkUnits,
    /// Maximum budget for deferred post-LP root pump and sprint heuristics (default `8_388_608`).
    pub deferred_root_max: types::WorkUnits,
    /// Root LP work threshold at or above which deferred post-LP root heuristics skip (default `WorkUnits::MAX`).
    pub deferred_root_lp_cap: types::WorkUnits,
    /// Root LP work multiplier scaling deferred post-LP root heuristic budget (default `6`).
    pub deferred_root_lp_factor: types::WorkFactor,
}

/// Periodic tree-stage RENS execution limits.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct TreeRensConfig {
    /// Tree-node period between RENS attempts (default `8`).
    pub period: types::NodeCount,
    /// Maximum tree RENS runs per level (default `8`).
    pub max_runs: types::RoundCap,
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

/// Hamming-neighborhood LNS switches and radius limits.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct LocalSearchPolicy {
    /// Whether Local Branching neighborhood search is enabled.
    pub local_branching_enabled: types::FeatureSwitch,
    /// Initial Hamming-ball radius `k` for Local Branching (default `20`).
    pub local_branching_radius: types::CapacityCount,
    /// Whether Proximity Search is enabled.
    pub proximity_enabled: types::FeatureSwitch,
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
    pub max_grains: types::WorkFactor,
    /// Deterministic work chunk size per epoch for sub-MIP execution (default `16_384`).
    pub chunk_work: types::PositiveWork,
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

/// ROI-adaptive throttling and per-call tree/exploratory sub-MIP budget bounds.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct HeurRoiConfig {
    /// Maximum miss-streak shift multiplier (`1 << shift`) in failed-cost backoff (default `4` = 16x).
    pub miss_backoff_shift: types::ShiftCap,
    /// Upper cap on failed-cost proportional cooldown in raw work units (default `8_388_608`).
    pub fail_cooldown_cap: types::WorkUnits,
    /// Node-LP share per-mille tolerated for zero-success tree LP heuristics before extra ROI throttle (default `50` = 5%).
    pub lp_heavy_fail_share_per_mille: types::PerMille,
    /// Node-LP share per-mille tolerated for zero-success LP-free tree heuristics before extra ROI throttle (default `25` = 2.5%).
    pub lp_free_fail_share_per_mille: types::PerMille,
    /// Single-call work cap for in-tree LP diving passes (default `1_048_576`).
    pub tree_dive_cap: types::WorkUnits,
    /// Single-call work cap for in-tree feasibility-jump passes (default `524_288`).
    pub tree_jump_cap: types::WorkUnits,
    /// Work slice ceiling for zero-success exploratory neighborhood sub-MIPs (`LocalBranching`/`Proximity`, default `131_072`).
    pub exploratory_submip_cap: types::WorkUnits,
}

/// Adaptive heuristic manager priors, cooldowns, ROI throttling, and LNS sub-MIP parameters.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct HeurConfig {
    /// Per-family LP-work cooldowns.
    pub cooldowns: HeurCooldownConfig,
    /// Backoff shift, LP stabilization floor, and breakout toggle.
    pub pace: HeurPaceConfig,
    /// ROI-adaptive throttling shares and single-call tree/exploratory caps.
    pub roi: HeurRoiConfig,
    /// Tree-stage RENS cadence and cap.
    pub tree_rens: TreeRensConfig,
    /// LNS sub-MIP policies and work budgets.
    pub submip: SubMipConfig,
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

/// Conflict clause database size and width bounds.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct ConflictLimits {
    /// Maximum stored learned clauses (default `4_096`).
    pub max_clauses: types::CapacityCount,
    /// Maximum literals allowed in a learned conflict clause (default `64`).
    pub max_width: types::CapacityCount,
    /// Maximum literal count for a Farkas-derived conflict clause emitted into the shared store (default `16`).
    pub max_learned_clause_len: types::CapacityCount,
    /// Maximum kept support size for extracted conflict rows (default `256`).
    pub support_cap: types::CapacityCount,
}

/// Deterministic work caps for conflict proof extraction and propagation sweeps.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct ConflictWorkCaps {
    /// Maximum nonzeros read per dual-proof extraction (default `262_144`).
    pub analysis_cap: types::WorkUnits,
    /// Maximum watched-literal steps per propagation sweep (default `65_536`).
    pub sweep_cap: types::WorkUnits,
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

/// Simplex pivot factor, floor, and node pivot cap configuration.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct LpPivotConfig {
    /// Row-count multiplier bounding maximum simplex pivots (`factor * rows + floor`).
    pub factor: types::ScaleMultiple,
    /// Minimum simplex pivot floor per root LP call (default `200`).
    pub floor: types::PivotCap,
    /// Optional explicit per-node simplex pivot cap (default `50_000`).
    pub max_node_pivots: types::PivotCap,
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
    pub refactor_amortised_rows: types::PositiveCapacity,
    /// Whether dual simplex runs LP presolve at the root LP solve.
    pub simplex_presolve: types::FeatureSwitch,
}

/// Relaxation, presolve, cutting-plane, and LP solver settings for [`EngineConfig`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct RelaxationConfig {
    /// Primal presolve settings.
    pub presolve: PresolveConfig,
    /// Cutting-plane settings.
    pub cuts: CutConfig,
    /// Underlying LP relaxation solver settings.
    pub lp: LpConfig,
    /// Whether pure-continuous single-level models bypass branch-and-cut via direct dual simplex.
    pub pure_lp: types::FeatureSwitch,
}

/// Per-component zero-yield exponential cooldown policy for dynamic orbital propagation.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct SymmetryBackoffConfig {
    /// Master switch for per-component zero-yield orbital cooldown (default `On`).
    pub enabled: types::FeatureSwitch,
    /// Consecutive zero-yield orbital calls on a component before entering cooldown (`0` disables, default `8`).
    pub trigger_rounds: types::RoundCap,
    /// Base number of eligible orbital calls skipped in cooldown after triggering (default `2`).
    pub base_cooldown_calls: types::RoundCap,
    /// Maximum exponential doubling shift applied to `base_cooldown_calls` (default `4`).
    pub max_backoff_shift: types::ShiftCap,
}

/// Exact symmetry detection and per-component symmetry-breaking settings for [`SearchConfig`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct SymmetryConfig {
    /// Master switch enabling symmetry detection and propagation (default `On`, automatically
    /// skipped when `RuntimeConfig::certified` is enabled).
    pub enabled: types::FeatureSwitch,
    /// Deterministic trigger point for symmetry detection within a solve generation (default
    /// `FirstBranch`).
    pub detection_point: types::SymmetryDetectionPoint,
    /// Deterministic DFS work cap metered on [`milp_core::clock::CounterFamily::Detection`]
    /// (default `1_000_000`).
    pub detection_work_cap: types::WorkUnits,
    /// Deterministic DFS node cap for generator search (default `4_096`).
    pub detection_node_cap: types::NodeCount,
    /// Maximum generating automorphisms retained per generation (default `128`).
    pub max_generators: types::PositiveCapacity,
    /// Enable walk-consistent block `S_k` orbitopal fixing (default `On`).
    pub orbitopal: types::FeatureSwitch,
    /// Enable static `Omega`-lex propagation when orbitopal fixing does not apply (default `Off`).
    pub lex: types::FeatureSwitch,
    /// Enable dynamic orbital fixing on `tie-fixing` components where static lex is inactive
    /// (default `On`, governed by `orbital_gate` and `orbital_backoff`).
    pub orbital: types::FeatureSwitch,
    /// Activation gate controlling when dynamic orbital propagation runs (default
    /// `AnyOf { min_nodes: 16, min_depth: 4 }`).
    pub orbital_gate: types::SymmetryGateMode,
    /// Per-component zero-yield exponential cooldown policy for orbital propagation.
    pub orbital_backoff: SymmetryBackoffConfig,
}

/// Tree search, branching, diving, heuristic, and conflict-learning settings for [`EngineConfig`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct SearchConfig {
    /// Branching and strong-branching settings.
    pub branch: BranchConfig,
    /// Diving, rapid LP-free, root sprint, and feasibility pump settings.
    pub dive: DiveConfig,
    /// Adaptive heuristic cadence, trigger priors, and sub-MIP LNS settings.
    pub heur: HeurConfig,
    /// Conflict analysis and clause learning settings.
    pub conflict: ConflictConfig,
    /// Symmetry detection and component-separated breaking settings.
    pub symmetry: SymmetryConfig,
}

/// Deterministic control-loop settings covering restarts, memory caps, and work limits.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct ControlConfig {
    /// Restart and frontier selection switching settings.
    pub restart: RestartConfig,
    /// Deterministic tree memory cap and retention settings.
    pub memory: MemoryConfig,
    /// Deterministic work weights, epoch slices, work limits, and parallel thresholds.
    pub work: WorkConfig,
}

/// Execution policy, RNG seed, and exact proof certification settings for [`EngineConfig`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct RuntimeConfig {
    /// Deterministic pseudo-random seed (`SplitMix64`).
    pub seed: u64,
    /// Logical worker execution policy.
    pub execution: types::ExecutionMode,
    /// Exact proof certification / VIPR output policy.
    pub certified: types::CertifiedMode,
}

/// Top-level validated solver configuration passed to `milp-mip` solve entry points.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct EngineConfig {
    /// Presolve, cutting-plane, and LP relaxation settings.
    pub relaxation: RelaxationConfig,
    /// Tree branching, diving, heuristic, and conflict settings.
    pub search: SearchConfig,
    /// Restart, tree memory limit, and deterministic work control settings.
    pub control: ControlConfig,
    /// Worker execution, PRNG seed, and proof certification settings.
    pub runtime: RuntimeConfig,
}
