//! Default value implementations and component reset constructors for `milp-mip` configuration
//! structs.

use milp_core::clock;

use crate::config;
use crate::config::types;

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

macro_rules! const_checked {
    ($ty:path, $val:expr, $fallback:expr) => {
        match <$ty>::new($val) {
            Ok(v) => v,
            Err(_) => $fallback,
        }
    };
}

const fn const_work_units(value: u64) -> types::WorkUnits {
    const_checked!(types::WorkUnits, value, types::WorkUnits::ZERO)
}

const fn const_depth_bound(value: u32) -> types::DepthBound {
    match types::DepthBound::new(value) {
        Ok(v) => v,
        Err(_) => const_depth_bound(0),
    }
}

const fn const_depth_half_life(value: u32) -> types::DepthHalfLife {
    match types::DepthHalfLife::new(value) {
        Ok(v) => v,
        Err(_) => const_depth_half_life(1),
    }
}

const fn const_round_cap(value: u32) -> types::RoundCap {
    const_checked!(types::RoundCap, value, types::RoundCap::ZERO)
}

const fn const_probe_count(value: u32) -> types::ProbeCount {
    match types::ProbeCount::new(value) {
        Ok(v) => v,
        Err(_) => const_probe_count(1),
    }
}

const fn const_node_count(value: u64) -> types::NodeCount {
    match types::NodeCount::new(value) {
        Ok(v) => v,
        Err(_) => const_node_count(0),
    }
}

const fn const_work_factor(value: u64) -> types::WorkFactor {
    match types::WorkFactor::new(value) {
        Ok(v) => v,
        Err(_) => const_work_factor(0),
    }
}

const fn const_scale_multiple(value: u32) -> types::ScaleMultiple {
    match types::ScaleMultiple::new(value) {
        Ok(v) => v,
        Err(_) => const_scale_multiple(0),
    }
}

const fn const_capacity(value: u32) -> types::CapacityCount {
    match types::CapacityCount::new(value) {
        Ok(v) => v,
        Err(_) => const_capacity(0),
    }
}

const fn const_pos_capacity(value: u32) -> types::PositiveCapacity {
    match types::PositiveCapacity::new(value) {
        Ok(v) => v,
        Err(_) => const_pos_capacity(1),
    }
}

const fn const_shift_cap(value: u32) -> types::ShiftCap {
    match types::ShiftCap::new(value) {
        Ok(v) => v,
        Err(_) => const_shift_cap(0),
    }
}

impl Default for config::PresolveConfig {
    fn default() -> Self {
        Self {
            enabled: types::FeatureSwitch::On,
            rounds: types::PresolveRounds::DEFAULT,
            effort: types::PresolveEffort::DEFAULT,
            least_removed: const { types::PerMille::const_or_zero(100) },
            strengthen: types::FeatureSwitch::On,
            structure: types::FeatureSwitch::On,
        }
    }
}

impl Default for config::CutPolicyConfig {
    fn default() -> Self {
        let family_bits = (1_u16 << milp_cuts::cut::SeparatorSlot::Knapsack.index())
            | (1_u16 << milp_cuts::cut::SeparatorSlot::Mir.index())
            | (1_u16 << milp_cuts::cut::SeparatorSlot::Clique.index())
            | (1_u16 << milp_cuts::cut::SeparatorSlot::ZeroHalf.index())
            | (1_u16 << milp_cuts::cut::SeparatorSlot::Gomory.index());

        Self {
            enabled: types::FeatureSwitch::On,
            family_bits,
            family_boost: types::CutFamilyBoost::default(),
            root_fixing: types::FeatureSwitch::On,
        }
    }
}

impl Default for config::CutScheduleConfig {
    fn default() -> Self {
        Self {
            root_rounds: const_round_cap(16),
            node_rounds: const_round_cap(1),
            node_max_depth: const_depth_bound(4),
            node_min_processed: const_node_count(8),
            node_shallow_depth: const_depth_bound(4),
            node_parallel_shallow_depth: const_depth_bound(4),
            node_work_share_denom: const_pos_capacity(8),
            node_work_floor: const_work_units(16_384),
        }
    }
}

impl Default for config::CutLimitConfig {
    fn default() -> Self {
        Self {
            work_cap_multiple: const_scale_multiple(2),
            work_cap_floor: const_work_units(65_536),
            gomory_candidates: const_capacity(48),
            gomory_max_passes: const_round_cap(3),
        }
    }
}

impl Default for config::CutStorageConfig {
    fn default() -> Self {
        Self {
            round_cap: const_capacity(64),
            pool_capacity: const_capacity(4_096),
            node_local_cap: const_capacity(32),
        }
    }
}

impl Default for config::LookaheadConfig {
    fn default() -> Self {
        Self {
            cap: types::LookaheadCap::DEFAULT,
            schedule: types::LookaheadSchedule::DepthDecayed,
            parallel_sb_depth: const_depth_bound(4),
            depth_half_life: const_depth_half_life(8),
            share_abort_min_depth: const_depth_bound(2),
            score_improve_abs_picos: const_checked!(
                types::ScoreImprovementFloor,
                100,
                types::ScoreImprovementFloor::ZERO
            ),
            score_improve_rel_ppm: const { types::RatioPpm::const_or_one(1) },
        }
    }
}

impl Default for config::ProbePivotCaps {
    fn default() -> Self {
        Self {
            base: const_pivot_cap(32),
            min: const_pivot_cap(32),
            max: const_pivot_cap(96),
        }
    }
}

impl Default for config::ProbeBudgetConfig {
    fn default() -> Self {
        Self {
            work: const_positive_work(4_096),
            min_work: const_positive_work(2_048),
            hard_work_mult: const_scale_multiple(3),
            node_probe_cap: types::NodeProbeCapMode::Off,
            base_node_probes: const_probe_count(16),
            shallow_probe_mult: const_scale_multiple(4),
            share_abort_factor: const_scale_multiple(3),
        }
    }
}

impl Default for config::StrongBranchBackoffConfig {
    fn default() -> Self {
        Self {
            enabled: types::FeatureSwitch::On,
            trigger_rounds: const_round_cap(4),
            base_cooldown_nodes: const_node_count(4),
            max_backoff_shift: const_shift_cap(5),
            zero_gain_abs_picos: const_checked!(
                types::ScoreImprovementFloor,
                1_000,
                types::ScoreImprovementFloor::ZERO
            ),
            zero_gain_rel_ppm: const { types::RatioPpm::const_or_one(1) },
        }
    }
}

impl Default for config::ProbeConfig {
    fn default() -> Self {
        Self {
            pivots: config::ProbePivotCaps::default(),
            budget: config::ProbeBudgetConfig::default(),
            backoff: config::StrongBranchBackoffConfig::default(),
            observation_target_ppm: const { types::RatioPpm::const_or_one(750_000) },
            min_sb_scale_ppm: const { types::RatioPpm::const_or_one(250_000) },
        }
    }
}

impl Default for config::BranchConfig {
    fn default() -> Self {
        Self {
            reliability: types::ReliabilityThreshold::DEFAULT,
            hybrid: types::HybridBranchMode::UnobservedOnly,
            lookahead: config::LookaheadConfig::default(),
            probing: config::ProbeConfig::default(),
        }
    }
}

impl config::BranchConfig {
    /// Creates default branching settings (`reliability=4`, `lookahead=8`, `strong_pivots=32`).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl Default for config::DiveCadenceConfig {
    fn default() -> Self {
        Self {
            period: const_node_count(64),
            early: const_node_count(8),
            until: const_node_count(64),
            batch: types::DiveBatchPolicy::default(),
        }
    }
}

impl Default for config::DivePassConfig {
    fn default() -> Self {
        Self {
            cadence: config::DiveCadenceConfig::default(),
            budget: const_work_units(32_768),
            grains: const_work_factor(4),
            pivots: const_pivot_cap(64),
        }
    }
}

impl Default for config::LpFreeDiveConfig {
    fn default() -> Self {
        Self {
            rapid: types::FeatureSwitch::On,
            rapid_starts: types::RapidStartSet::Extended,
            lp_jump: types::FeatureSwitch::On,
            scaled_polish: types::FeatureSwitch::On,
        }
    }
}

impl Default for config::RootSprintConfig {
    fn default() -> Self {
        Self {
            enabled: types::FeatureSwitch::On,
            base_work: const_work_units(131_072),
            work_factor: const_work_factor(1),
        }
    }
}

impl Default for config::PumpBoundsConfig {
    fn default() -> Self {
        Self {
            binary_rounds: const_round_cap(10_000),
            binary_stall: const_round_cap(24),
            integer_rounds: const_round_cap(2_000),
            integer_stall: const_round_cap(64),
            work_factor: const_work_factor(2),
            grains: const_work_factor(8),
        }
    }
}

impl Default for config::PumpBlendConfig {
    fn default() -> Self {
        Self {
            initial_ppm: const { types::RatioPpm::const_or_one(500_000) },
            decay_ppm: const { types::RatioPpm::const_or_one(650_000) },
            min_ppm: const { types::RatioPpm::const_or_one(10_000) },
            stall_zero_rounds: const_round_cap(8),
        }
    }
}

impl Default for config::PumpPivotConfig {
    fn default() -> Self {
        Self {
            initial_lp: const_pivot_cap(5_000),
            projection_min: const_pivot_cap(2_000),
            projection_max: const_pivot_cap(8_192),
            completion_min: const_pivot_cap(1_000),
            completion_max: const_pivot_cap(16_384),
        }
    }
}

impl Default for config::PumpFlipsConfig {
    fn default() -> Self {
        Self {
            min: const_capacity(10),
            max: const_capacity(30),
        }
    }
}

impl Default for config::PumpConfig {
    fn default() -> Self {
        Self {
            mode: types::PumpMode::Objective,
            bounds: config::PumpBoundsConfig::default(),
            blend: config::PumpBlendConfig::default(),
            pivots: config::PumpPivotConfig::default(),
            flips: config::PumpFlipsConfig::default(),
        }
    }
}

impl Default for config::HeurCoreCooldowns {
    fn default() -> Self {
        Self {
            first_point: const_work_units(16_384),
            dive: const_work_units(8_192),
            rapid: const_work_units(32_768),
            lp_jump: const_work_units(32_768),
        }
    }
}

impl Default for config::HeurNeighborhoodCooldowns {
    fn default() -> Self {
        Self {
            rins: const_work_units(65_536),
            tree_rens: const_work_units(16_384),
            tail: const_work_units(8_192),
            restart: const_work_units(65_536),
        }
    }
}

impl Default for config::HeurPaceConfig {
    fn default() -> Self {
        Self {
            backoff_cap_shift: const_shift_cap(5),
            lp_floor: const_positive_work(16_384),
            breakout_enabled: types::FeatureSwitch::On,
            root_inc_floor: const_work_units(4_194_304),
            root_no_inc_floor: const_work_units(4_194_304),
            root_phase_max: const_work_units(8_388_608),
            root_no_inc_lp_factor: const_work_factor(6),
            root_parallel_inc_max: const_work_units(4_194_304),
            root_parallel_worker_floor: const_work_units(524_288),
            deferred_root_floor: const_work_units(4_194_304),
            deferred_root_max: const_work_units(8_388_608),
            deferred_root_lp_cap: const_work_units(types::WorkUnits::MAX),
            deferred_root_lp_factor: const_work_factor(6),
        }
    }
}

impl Default for config::HeurRoiConfig {
    fn default() -> Self {
        Self {
            miss_backoff_shift: const_shift_cap(4),
            fail_cooldown_cap: const_work_units(8_388_608),
            lp_heavy_fail_share_per_mille: const { types::PerMille::const_or_zero(50) },
            lp_free_fail_share_per_mille: const { types::PerMille::const_or_zero(25) },
            tree_dive_cap: const_work_units(1_048_576),
            tree_jump_cap: const_work_units(524_288),
            exploratory_submip_cap: const_work_units(131_072),
        }
    }
}

impl Default for config::TreeRensConfig {
    fn default() -> Self {
        Self {
            period: const_node_count(8),
            max_runs: const_round_cap(8),
        }
    }
}

impl Default for config::RinsPolicy {
    fn default() -> Self {
        Self {
            enabled: types::FeatureSwitch::On,
            floor_per_mille: const { types::PerMille::const_or_zero(250) },
        }
    }
}

impl Default for config::LocalSearchPolicy {
    fn default() -> Self {
        Self {
            local_branching_enabled: types::FeatureSwitch::On,
            local_branching_radius: const_capacity(20),
            proximity_enabled: types::FeatureSwitch::On,
        }
    }
}

impl Default for config::SubMipBudgetConfig {
    fn default() -> Self {
        Self {
            share_per_mille: const { types::PerMille::const_or_zero(250) },
            max_grains: const_work_factor(128),
            chunk_work: const_positive_work(16_384),
        }
    }
}

impl Default for config::RestartConfig {
    fn default() -> Self {
        Self {
            rule: types::RestartRule::default(),
            scope: types::RestartScope::CleanFrontier,
            plunge_gap_per_mille: const { types::PerMille::const_or_zero(20) },
        }
    }
}

impl config::RestartConfig {
    /// Creates default restart settings.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl Default for config::ConflictSwitches {
    fn default() -> Self {
        Self {
            proofs: types::FeatureSwitch::On,
            objective_prop: types::FeatureSwitch::On,
            clauses: types::FeatureSwitch::On,
        }
    }
}

impl Default for config::ConflictLimits {
    fn default() -> Self {
        Self {
            max_clauses: const_capacity(4_096),
            max_width: const_capacity(64),
            max_learned_clause_len: const_capacity(16),
            support_cap: const_capacity(256),
        }
    }
}

impl Default for config::ConflictWorkCaps {
    fn default() -> Self {
        Self {
            analysis_cap: const_work_units(262_144),
            sweep_cap: const_work_units(65_536),
        }
    }
}

impl Default for config::SymmetryBackoffConfig {
    fn default() -> Self {
        Self {
            enabled: types::FeatureSwitch::On,
            trigger_rounds: const_round_cap(8),
            base_cooldown_calls: const_round_cap(2),
            max_backoff_shift: const_shift_cap(4),
        }
    }
}

impl Default for config::SymmetryConfig {
    fn default() -> Self {
        Self {
            enabled: types::FeatureSwitch::On,
            detection_point: types::SymmetryDetectionPoint::FirstBranch,
            detection_work_cap: const_work_units(1_000_000),
            detection_node_cap: const_node_count(4_096),
            max_generators: const_pos_capacity(128),
            orbitopal: types::FeatureSwitch::On,
            lex: types::FeatureSwitch::Off,
            orbital: types::FeatureSwitch::On,
            orbital_gate: types::SymmetryGateMode::default(),
            orbital_backoff: config::SymmetryBackoffConfig::default(),
        }
    }
}

impl config::SymmetryConfig {
    /// Creates default symmetry detection and propagation settings.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl config::ConflictConfig {
    /// Creates default conflict analysis and clause learning settings.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl Default for config::MemoryConfig {
    fn default() -> Self {
        Self {
            limit: types::TreeMemoryLimit::DEFAULT,
            soft_per_mille: const { types::PerMille::const_or_zero(500) },
            switch_policy: types::DfsSwitchPolicy::Hysteretic,
            warm_retention: types::WarmBasisPolicy::BelowSoft,
        }
    }
}

impl Default for config::WorkSliceConfig {
    fn default() -> Self {
        Self {
            epoch_slice: const_positive_work(8_192),
            grain: const_positive_work(8_192),
        }
    }
}

impl Default for config::WorkConfig {
    fn default() -> Self {
        Self {
            per_1024_weights: clock::FamilyWeights::default().per_1024(),
            slice: config::WorkSliceConfig::default(),
            work_limit: None,
            parallel_threshold: types::ParallelThreshold::default(),
        }
    }
}

impl config::WorkConfig {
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

impl Default for config::LpPivotConfig {
    fn default() -> Self {
        Self {
            factor: const_scale_multiple(10),
            floor: const_pivot_cap(200),
            max_node_pivots: const_pivot_cap(50_000),
        }
    }
}

impl Default for config::LpConfig {
    fn default() -> Self {
        Self {
            equilibrated_scaling: types::FeatureSwitch::On,
            pivots: config::LpPivotConfig::default(),
            refactor_amortised_rows: const_pos_capacity(4_000),
            simplex_presolve: types::FeatureSwitch::On,
        }
    }
}
