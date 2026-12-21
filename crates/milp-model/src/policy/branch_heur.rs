//! Branching, node-selection, diving, feasibility-pump, and sub-MIP policies.

/// Strong-branching probe and lookahead relaxation policy.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct BranchProbePolicy {
    /// Exactness level requested during strong-branching probes (defaults to
    /// [`super::BoundEvalMode::Direct`]).
    pub bound_mode: super::BoundEvalMode,
    /// Baseline pivot budget allocated per strong-branching probe.
    pub base_pivots: super::PositiveCount,
    /// Maximum pivot budget allocated per strong-branching probe.
    pub max_pivots: super::PositiveCount,
    /// Maximum unimproved candidates examined during one strong-branching sweep.
    pub lookahead_cap: super::PositiveCount,
}

impl BranchProbePolicy {
    /// Validates pivot ordering invariants (`base_pivots <= max_pivots`).
    pub const fn validate(&self) -> Result<(), super::PolicyError> {
        if self.base_pivots.get() > self.max_pivots.get() {
            return Err(super::PolicyError::InconsistentRange {
                field: "branch.probe base_pivots..=max_pivots",
                min: self.base_pivots.get() as u64,
                max: self.max_pivots.get() as u64,
            });
        }

        Ok(())
    }
}

impl Default for BranchProbePolicy {
    fn default() -> Self {
        Self {
            bound_mode: super::BoundEvalMode::Direct,
            base_pivots: super::PositiveCount::const_new(32),
            max_pivots: super::PositiveCount::const_new(96),
            lookahead_cap: super::PositiveCount::const_new(8),
        }
    }
}

/// Cross-node zero-gain backoff policy for strong branching.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct SbBackoffPolicy {
    /// Enable exponential node-cooldown backoff after consecutive zero-gain rounds.
    pub enabled: super::Switch,
    /// Consecutive zero-gain strong-branching rounds before cooldown activates.
    pub zero_gain_trigger_rounds: super::PositiveCount,
    /// Initial cooldown duration in explored nodes.
    pub base_cooldown_nodes: super::PositiveCount,
    /// Maximum binary shift exponent capping exponential cooldown growth.
    pub max_shift: super::ShiftCap,
}

impl Default for SbBackoffPolicy {
    fn default() -> Self {
        Self {
            enabled: super::Switch::On,
            zero_gain_trigger_rounds: super::PositiveCount::const_new(4),
            base_cooldown_nodes: super::PositiveCount::const_new(4),
            max_shift: super::ShiftCap::const_clamped(5),
        }
    }
}

/// Linear hybrid variable-selection scoring policy.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct BranchScoringPolicy {
    /// Active branching scoring rule.
    pub mode: super::HybridBranchMode,
    /// Minimum observations per branch direction before pseudocost reliability triggers.
    pub reliability_threshold: super::PositiveCount,
    /// Linear weight placed on normalized conflict activity in hybrid scoring.
    pub conflict_weight_per_mille: super::PerMille,
    /// Linear weight placed on propagation inference gain in hybrid scoring.
    pub inference_weight_per_mille: super::PerMille,
    /// Honor model-supplied variable branching priority classes.
    pub honor_priority_orders: super::Switch,
}

impl Default for BranchScoringPolicy {
    fn default() -> Self {
        Self {
            mode: super::HybridBranchMode::ReliabilityConflictInference,
            reliability_threshold: super::PositiveCount::const_new(4),
            conflict_weight_per_mille: super::PerMille::const_clamped(250),
            inference_weight_per_mille: super::PerMille::const_clamped(150),
            honor_priority_orders: super::Switch::On,
        }
    }
}

/// Open-node queue selection and plunging policy.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct NodeSelectionPolicy {
    /// Global open-node ordering strategy.
    pub mode: super::NodeSelectionMode,
    /// Maximum consecutive depth-first plunge steps before an incumbent is found.
    pub pre_incumbent_plunge_limit: super::PositiveCount,
}

impl Default for NodeSelectionPolicy {
    fn default() -> Self {
        Self {
            mode: super::NodeSelectionMode::HybridPlungeEstimate,
            pre_incumbent_plunge_limit: super::PositiveCount::const_new(48),
        }
    }
}

/// Variable branching, strong-branching probe, and node-selection policy.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct BranchPolicy {
    /// Strong-branching probe and lookahead controls.
    pub probe: BranchProbePolicy,
    /// Zero-gain strong-branching cooldown controls.
    pub sb_backoff: SbBackoffPolicy,
    /// Hybrid scoring and priority-order controls.
    pub scoring: BranchScoringPolicy,
    /// Open-node queue and plunging controls.
    pub node_selection: NodeSelectionPolicy,
}

impl BranchPolicy {
    /// Validates cross-field branching policy invariants.
    pub const fn validate(&self) -> Result<(), super::PolicyError> {
        self.probe.validate()
    }
}

/// LP diving and feasibility pump heuristic controls.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct DiveAndPumpPolicy {
    /// Enable linear feasibility pump rounds at root and restarts.
    pub feasibility_pump_enabled: super::Switch,
    /// Maximum pump projection-and-rounding iterations per pass.
    pub feasibility_pump_rounds: super::PositiveCount,
    /// Optional maximum branching depth explored inside a single LP dive (`None` = clock-bounded).
    pub dive_max_depth: Option<super::PositiveCount>,
    /// Relaxation exactness used while steering internal dive steps (all candidate
    /// solutions still undergo full original-model exact checks before acceptance).
    pub dive_lp_bound_mode: super::BoundEvalMode,
}

impl Default for DiveAndPumpPolicy {
    fn default() -> Self {
        Self {
            feasibility_pump_enabled: super::Switch::On,
            feasibility_pump_rounds: super::PositiveCount::const_new(2_000),
            dive_max_depth: None,
            dive_lp_bound_mode: super::BoundEvalMode::SteeringOnly,
        }
    }
}

/// Large-neighborhood search and auxiliary sub-MIP heuristic controls.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct SubMipPolicy {
    /// Master enable switch for auxiliary sub-MIP heuristics.
    pub enabled: super::Switch,
    /// Enable relaxation-induced neighborhood search (RINS).
    pub rins_enabled: super::Switch,
    /// Enable incumbent-pool crossover neighborhood search.
    pub crossover_enabled: super::Switch,
    /// Enable distance-induced neighborhood search (DINS).
    pub dins_enabled: super::Switch,
    /// Enable local branching Hamming-neighborhood search.
    pub local_branching_enabled: super::Switch,
    /// Enable relaxation-enforced neighborhood search (RENS) prior to incumbent discovery.
    pub rens_enabled: super::Switch,
    /// Enable bounded shallow strong branching inside auxiliary sub-MIPs
    /// rather than relying solely on pseudocost branching.
    pub submip_strong_branching: super::Switch,
    /// Node ceiling per sub-MIP solve.
    pub submip_node_limit: super::PositiveCount,
    /// Deterministic work ceiling per sub-MIP solve.
    pub submip_work_cap: super::DetBudget,
    /// Minimum variable fixing fraction required to launch LNS sub-MIPs without column cliffs.
    pub min_fixing_ratio_per_mille: super::PerMille,
    /// Exempt LNS heuristics uniformly from global dual stagnation resets.
    pub lns_dual_reset_exempt: super::Switch,
}

impl SubMipPolicy {
    /// Validates auxiliary sub-MIP budget limits.
    pub const fn validate(&self) -> Result<(), super::PolicyError> {
        if self.enabled.is_on() && self.submip_work_cap.sub_ticks() == 0 {
            return Err(super::PolicyError::ZeroCount {
                field: "heur.submip.submip_work_cap",
            });
        }

        Ok(())
    }
}

impl Default for SubMipPolicy {
    fn default() -> Self {
        Self {
            enabled: super::Switch::On,
            rins_enabled: super::Switch::On,
            crossover_enabled: super::Switch::On,
            dins_enabled: super::Switch::On,
            local_branching_enabled: super::Switch::On,
            rens_enabled: super::Switch::On,
            submip_strong_branching: super::Switch::On,
            submip_node_limit: super::PositiveCount::const_new(500),
            // 1 tick = 1,024 WU, so 2,048 ticks = 2,097,152 WU.
            submip_work_cap: super::DetBudget::from_ticks(2_048),
            min_fixing_ratio_per_mille: super::PerMille::const_clamped(250),
            lns_dual_reset_exempt: super::Switch::On,
        }
    }
}

/// Primal heuristic suite, diving/pump, and LNS sub-MIP policy.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct HeurPolicy {
    /// Master enable switch for all primal heuristics.
    pub enabled: super::Switch,
    /// Diving and feasibility pump parameters.
    pub dive_and_pump: DiveAndPumpPolicy,
    /// LNS and sub-MIP parameters.
    pub submip: SubMipPolicy,
}

impl HeurPolicy {
    /// Validates primal heuristic sub-MIP limits.
    pub const fn validate(&self) -> Result<(), super::PolicyError> {
        self.submip.validate()
    }
}

impl Default for HeurPolicy {
    fn default() -> Self {
        Self {
            enabled: super::Switch::On,
            dive_and_pump: DiveAndPumpPolicy::default(),
            submip: SubMipPolicy::default(),
        }
    }
}
