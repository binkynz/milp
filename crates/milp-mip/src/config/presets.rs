//! Presets, fluent builders, and downstream settings conversions for [`config::EngineConfig`]
//! and component configs.

use milp_core::model;
use milp_cuts::{cut, settings as cut_settings};
use milp_lp::{solver as lp_solver, symmetry as lp_symmetry};
use milp_presolve::settings as presolve_settings;

use crate::config;
use crate::config::types;

impl config::PresolveConfig {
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

impl config::CutConfig {
    /// Creates default cutting-plane settings.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns a configuration with all cutting planes and adaptive family overrides disabled.
    #[must_use]
    pub fn off() -> Self {
        Self {
            policy: config::CutPolicyConfig {
                enabled: types::FeatureSwitch::Off,
                family_bits: 0,
                family_boost: types::CutFamilyBoost::Fixed,
                root_fixing: types::FeatureSwitch::Off,
            },
            schedule: config::CutScheduleConfig {
                root_rounds: types::RoundCap::ZERO,
                node_rounds: types::RoundCap::ZERO,
                ..config::CutScheduleConfig::default()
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
        settings.selection.round_cap = cut_settings::Count::new(self.storage.round_cap.get());
        settings.selection.pool_capacity =
            cut_settings::Count::new(self.storage.pool_capacity.get());
        settings.gomory.fractions.candidates =
            cut_settings::Count::new(self.limits.gomory_candidates.get());

        settings
    }
}

impl config::DiveConfig {
    /// Creates default diving, root-sprint, and feasibility pump settings.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns a configuration with all diving, rapid, jump, sprint, and pump passes disabled.
    #[must_use]
    pub fn off() -> Self {
        Self {
            pass: config::DivePassConfig {
                budget: types::WorkUnits::ZERO,
                ..config::DivePassConfig::default()
            },
            lp_free: config::LpFreeDiveConfig {
                rapid: types::FeatureSwitch::Off,
                lp_jump: types::FeatureSwitch::Off,
                scaled_polish: types::FeatureSwitch::Off,
                ..config::LpFreeDiveConfig::default()
            },
            sprint: config::RootSprintConfig {
                enabled: types::FeatureSwitch::Off,
                ..config::RootSprintConfig::default()
            },
            pump: config::PumpConfig {
                mode: types::PumpMode::Off,
                ..config::PumpConfig::default()
            },
        }
    }
}

impl config::HeurConfig {
    /// Creates default adaptive heuristic settings.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns a configuration disabling all tree/root primal heuristics and sub-MIP neighborhoods.
    #[must_use]
    pub fn off() -> Self {
        Self {
            pace: config::HeurPaceConfig {
                breakout_enabled: types::FeatureSwitch::Off,
                ..config::HeurPaceConfig::default()
            },
            tree_rens: config::TreeRensConfig {
                max_runs: types::RoundCap::ZERO,
                ..config::TreeRensConfig::default()
            },
            submip: config::SubMipConfig {
                rins: config::RinsPolicy {
                    enabled: types::FeatureSwitch::Off,
                    ..config::RinsPolicy::default()
                },
                neighborhood: config::LocalSearchPolicy {
                    local_branching_enabled: types::FeatureSwitch::Off,
                    proximity_enabled: types::FeatureSwitch::Off,
                    ..config::LocalSearchPolicy::default()
                },
                ..config::SubMipConfig::default()
            },
            ..Self::default()
        }
    }
}

impl config::MemoryConfig {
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

impl config::LpConfig {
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
        const DEFAULT_REFACTOR_AMORTISED_ROWS: usize = 4_000;
        opts.refactor_amortised_rows = usize::try_from(self.refactor_amortised_rows.get())
            .unwrap_or(DEFAULT_REFACTOR_AMORTISED_ROWS);

        opts
    }
}

impl Default for config::RelaxationConfig {
    fn default() -> Self {
        Self {
            presolve: config::PresolveConfig::default(),
            cuts: config::CutConfig::default(),
            lp: config::LpConfig::default(),
            pure_lp: types::FeatureSwitch::On,
        }
    }
}

impl Default for config::RuntimeConfig {
    fn default() -> Self {
        Self {
            seed: 0,
            execution: types::ExecutionMode::Inline,
            certified: types::CertifiedMode::Off,
        }
    }
}

impl config::SymmetryConfig {
    /// Returns a configuration with symmetry detection and propagation completely disabled.
    #[must_use]
    pub fn off() -> Self {
        Self {
            enabled: types::FeatureSwitch::Off,
            orbitopal: types::FeatureSwitch::Off,
            lex: types::FeatureSwitch::Off,
            orbital: types::FeatureSwitch::Off,
            orbital_gate: types::SymmetryGateMode::Off,
            ..Self::default()
        }
    }

    /// Converts this configuration into [`milp_lp::symmetry::SymmetryOptions`].
    #[must_use]
    pub fn to_symmetry_options(self) -> lp_symmetry::SymmetryOptions {
        let mut opts = lp_symmetry::SymmetryOptions::default();
        opts.work_limit = self.detection_work_cap.get();
        opts.node_limit = self.detection_node_cap.get();
        opts.max_generators = usize::try_from(self.max_generators.get()).unwrap_or(128);
        let mut factors = lp_symmetry::FactorOptions::default();
        factors.orbitopal = self.orbitopal.is_on();
        factors.lex = self.lex.is_on();
        factors.orbital = self.orbital.is_on();
        opts.factors = factors;

        opts
    }
}

impl config::EngineConfig {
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
            search: config::SearchConfig {
                dive: config::DiveConfig::off(),
                heur: config::HeurConfig::off(),
                branch: config::BranchConfig {
                    hybrid: types::HybridBranchMode::UnobservedOnly,
                    ..config::BranchConfig::default()
                },
                ..config::SearchConfig::default()
            },
            control: config::ControlConfig {
                restart: config::RestartConfig {
                    rule: types::RestartRule::Off,
                    ..config::RestartConfig::default()
                },
                ..config::ControlConfig::default()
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
            relaxation: config::RelaxationConfig {
                presolve: config::PresolveConfig::off(),
                cuts: config::CutConfig::off(),
                ..config::RelaxationConfig::default()
            },
            search: config::SearchConfig {
                branch: config::BranchConfig {
                    lookahead: config::LookaheadConfig {
                        cap: types::LookaheadCap::ZERO,
                        schedule: types::LookaheadSchedule::DepthDecayed,
                        ..config::LookaheadConfig::default()
                    },
                    probing: config::ProbeConfig {
                        budget: config::ProbeBudgetConfig {
                            node_probe_cap: types::NodeProbeCapMode::Off,
                            ..config::ProbeBudgetConfig::default()
                        },
                        ..config::ProbeConfig::default()
                    },
                    hybrid: types::HybridBranchMode::UnobservedOnly,
                    ..config::BranchConfig::default()
                },
                dive: config::DiveConfig::off(),
                heur: config::HeurConfig::off(),
                conflict: config::ConflictConfig {
                    switches: config::ConflictSwitches {
                        proofs: types::FeatureSwitch::On,
                        objective_prop: types::FeatureSwitch::Off,
                        clauses: types::FeatureSwitch::Off,
                    },
                    ..config::ConflictConfig::default()
                },
                symmetry: config::SymmetryConfig::off(),
            },
            control: config::ControlConfig {
                restart: config::RestartConfig {
                    rule: types::RestartRule::Off,
                    ..config::RestartConfig::default()
                },
                ..config::ControlConfig::default()
            },
            runtime: config::RuntimeConfig {
                certified: types::CertifiedMode::On { proof_cap },
                ..config::RuntimeConfig::default()
            },
        }
    }

    /// Returns the deterministic random seed.
    #[must_use]
    pub const fn seed(&self) -> u64 {
        self.runtime.seed
    }

    /// Returns a copy with an updated random seed.
    #[must_use]
    pub const fn with_seed(mut self, seed: u64) -> Self {
        self.runtime.seed = seed;
        self
    }

    /// Returns a copy with an updated execution mode.
    #[must_use]
    pub const fn with_execution(mut self, execution: types::ExecutionMode) -> Self {
        self.runtime.execution = execution;
        self
    }

    /// Returns a copy with an updated deterministic tree memory limit.
    #[must_use]
    pub const fn with_tree_memory_limit(mut self, limit: types::TreeMemoryLimit) -> Self {
        self.control.memory.limit = limit;
        self
    }

    /// Returns a copy with an updated deterministic global work limit.
    #[must_use]
    pub const fn with_work_limit(mut self, work_limit: Option<u64>) -> Self {
        self.control.work.work_limit = work_limit;
        self
    }

    /// Returns a copy with an updated pure-LP direct dispatch policy.
    #[must_use]
    pub const fn with_pure_lp(mut self, pure_lp: types::FeatureSwitch) -> Self {
        self.relaxation.pure_lp = pure_lp;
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
