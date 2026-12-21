//! Epoch coordinator restart and solution polishing sub-policies.

use super::{
    BoundCount, DetBudget, PerMille, PolicyError, PolishMode, PositiveCount, Switch,
    TreeMemoryBytes,
};

/// Mid-tree restart frequency, sensitivity, and presolve escalation policy.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct RestartPolicy {
    /// Maximum mid-tree restarts per objective level.
    pub max_restarts: BoundCount,
    /// Minimum dual-bound/fixing progress fraction needed before scheduling restarts.
    pub progress_per_mille: PerMille,
    /// Smooth square-root scaling factor for restart trigger spacing.
    pub sqrt_scale_per_mille: PerMille,
    /// Equality row ratio threshold modifying restart sensitivity.
    pub eq_ratio_per_mille: PerMille,
    /// Escalate presolve reductions across tree restarts.
    pub presolve_escalation: Switch,
}

impl Default for RestartPolicy {
    fn default() -> Self {
        Self {
            max_restarts: BoundCount::const_new(8),
            progress_per_mille: PerMille::const_clamped(300),
            sqrt_scale_per_mille: PerMille::const_clamped(150),
            eq_ratio_per_mille: PerMille::const_clamped(900),
            presolve_escalation: Switch::On,
        }
    }
}

/// Optional activation triggers governing automatic end-of-search polishing.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct PolishTriggers {
    /// Relative gap threshold triggering automatic polishing.
    pub rel_gap_per_mille: Option<PerMille>,
    /// Minimum incumbent solution count before automatic polishing activates.
    pub after_solutions: Option<PositiveCount>,
    /// Minimum processed tree nodes before automatic polishing activates.
    pub after_nodes: Option<PositiveCount>,
    /// Minimum cumulative deterministic work before automatic polishing activates.
    pub after_work: Option<DetBudget>,
}

impl PolishTriggers {
    /// Returns `true` when at least one trigger condition is configured.
    #[must_use]
    pub const fn any_configured(&self) -> bool {
        self.rel_gap_per_mille.is_some()
            || self.after_solutions.is_some()
            || self.after_nodes.is_some()
            || self.after_work.is_some()
    }

    /// Validates that any configured work threshold is strictly positive.
    pub const fn validate(&self) -> Result<(), PolicyError> {
        if let Some(work) = self.after_work
            && work.sub_ticks() == 0
        {
            return Err(PolicyError::ZeroCount {
                field: "search.epoch.polish.after_work",
            });
        }

        Ok(())
    }
}

impl Default for PolishTriggers {
    fn default() -> Self {
        Self {
            rel_gap_per_mille: None,
            after_solutions: None,
            after_nodes: None,
            after_work: Some(DetBudget::from_ticks(1_000)),
        }
    }
}

/// End-of-search solution polishing policy carrying parameters only when active.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum PolishPolicy {
    /// Disable solution polishing completely.
    Off,
    /// Activate polishing automatically once configured gap or work triggers fire.
    Auto {
        /// Activation conditions checked before launching polishing.
        triggers: PolishTriggers,
        /// Deterministic work ceiling for each solution polishing pass.
        budget: DetBudget,
    },
    /// Always reserve a bounded polish pass when an incumbent is present.
    On {
        /// Deterministic work ceiling for each solution polishing pass.
        budget: DetBudget,
    },
}

impl PolishPolicy {
    /// Default deterministic work ceiling for each solution polishing pass.
    pub const DEFAULT_BUDGET: DetBudget = DetBudget::from_ticks(256);

    /// Returns the mode tag matching this polishing policy.
    #[must_use]
    pub const fn mode(self) -> PolishMode {
        match self {
            Self::Off => PolishMode::Off,
            Self::Auto { .. } => PolishMode::Auto,
            Self::On { .. } => PolishMode::On,
        }
    }

    /// Returns `true` when polishing is disabled.
    #[must_use]
    pub const fn is_off(self) -> bool {
        matches!(self, Self::Off)
    }

    /// Returns the polishing pass budget when polishing is active.
    #[must_use]
    pub const fn budget(self) -> Option<DetBudget> {
        match self {
            Self::Off => None,
            Self::Auto { budget, .. } | Self::On { budget } => Some(budget),
        }
    }

    /// Validates active polishing budget and trigger invariants.
    pub const fn validate(&self) -> Result<(), PolicyError> {
        match self {
            Self::Off => Ok(()),
            Self::Auto { triggers, budget } => {
                if budget.sub_ticks() == 0 {
                    return Err(PolicyError::ZeroCount {
                        field: "search.epoch.polish.budget",
                    });
                }
                triggers.validate()
            }
            Self::On { budget } => {
                if budget.sub_ticks() == 0 {
                    return Err(PolicyError::ZeroCount {
                        field: "search.epoch.polish.budget",
                    });
                }
                Ok(())
            }
        }
    }
}

impl Default for PolishPolicy {
    fn default() -> Self {
        Self::Auto {
            triggers: PolishTriggers::default(),
            budget: Self::DEFAULT_BUDGET,
        }
    }
}

/// Parallel epoch coordinator, restart, delta-sync, and polishing policy.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct EpochCoordinatorPolicy {
    /// Decompose independent connected constraint components prior to tree search.
    pub component_decomposition: Switch,
    /// Tighten implied binary bounds cleanly during coordinator updates.
    pub binary_bound_clamp: Switch,
    /// Soft byte limit on stored tree nodes and active pool buffers.
    pub tree_memory_limit: TreeMemoryBytes,
    /// Target deterministic work budget per tree synchronization epoch.
    pub epoch_work_budget: DetBudget,
    /// Mid-tree restart frequency, sensitivity, and presolve escalation controls.
    pub restart: RestartPolicy,
    /// Publish valid global cuts and learned conflict clauses monotonically across epoch barriers.
    pub delta_sync_cuts_and_clauses: Switch,
    /// End-of-search solution polishing gate and pass budget.
    pub polish: PolishPolicy,
}

impl EpochCoordinatorPolicy {
    /// Validates epoch work slice and polishing budget invariants.
    pub const fn validate(&self) -> Result<(), PolicyError> {
        if self.epoch_work_budget.sub_ticks() == 0 {
            return Err(PolicyError::ZeroCount {
                field: "search.epoch.epoch_work_budget",
            });
        }

        self.polish.validate()
    }
}

impl Default for EpochCoordinatorPolicy {
    fn default() -> Self {
        Self {
            component_decomposition: Switch::On,
            binary_bound_clamp: Switch::On,
            tree_memory_limit: TreeMemoryBytes::DEFAULT_4_GIB,
            epoch_work_budget: DetBudget::from_ticks(8),
            restart: RestartPolicy::default(),
            delta_sync_cuts_and_clauses: Switch::On,
            polish: PolishPolicy::default(),
        }
    }
}
