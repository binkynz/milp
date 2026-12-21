//! Pre-LP gate, root role shares, cut loop, parallel root, and lexicographic hold policies.

use milp_core::clock;

/// Size-relative deterministic work limit of one pre-LP pipeline stage.
///
/// The limit is the affine function `base + per_nnz * nnz + per_integer * integers` in
/// deterministic work units, so a stage's effort grows smoothly with the model instead of
/// stopping at an absolute ceiling or a dimension cutoff.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PreLpStageLimit {
    /// Work units granted independent of size, covering each stage's fixed setup cost.
    pub base_work_units: super::BoundCount,
    /// Work units granted per structural nonzero.
    pub work_per_nnz: super::BoundCount,
    /// Work units granted per integer column.
    pub work_per_integer: super::BoundCount,
}

impl PreLpStageLimit {
    /// Builds a stage limit from its fixed, per-nonzero, and per-integer work terms.
    #[must_use]
    pub const fn new(base_work_units: u32, work_per_nnz: u32, work_per_integer: u32) -> Self {
        Self {
            base_work_units: super::BoundCount::const_new(base_work_units),
            work_per_nnz: super::BoundCount::const_new(work_per_nnz),
            work_per_integer: super::BoundCount::const_new(work_per_integer),
        }
    }

    /// Returns the stage limit in deterministic sub-ticks for a model with `nnz` structural
    /// nonzeros and `integers` integer columns.
    #[must_use]
    pub const fn sub_ticks(self, nnz: u64, integers: u64) -> u64 {
        let work_units = (self.base_work_units.get() as u64)
            .saturating_add((self.work_per_nnz.get() as u64).saturating_mul(nnz))
            .saturating_add((self.work_per_integer.get() as u64).saturating_mul(integers));

        clock::DetClock::work_units_to_sub_ticks(work_units)
    }

    const fn validate(self, field: &'static str) -> Result<(), super::PolicyError> {
        if self.base_work_units.get() == 0
            && self.work_per_nnz.get() == 0
            && self.work_per_integer.get() == 0
        {
            return Err(super::PolicyError::ZeroCount { field });
        }

        Ok(())
    }
}

/// Pre-LP primal pipeline run while no incumbent is known.
///
/// Stages run in a fixed canonical order (cheap box/lock rounding points with one-opt
/// repair, fix-and-propagate, rapid constructive search, then jump/walk repair) and the
/// sequential phase stops at the first verified incumbent. Every stage owns a size-relative
/// [`PreLpStageLimit`], and [`Self::total_work_cap`] bounds the combined pre-LP pipeline in
/// deterministic model-local units so large-nonzero models reserve Node 0 budget for the root
/// LP; global work limits are checked between stages.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct BeforeLpGatePolicy {
    /// Enable the pre-LP primal pipeline.
    pub enabled: super::Switch,
    /// Skip the pre-LP pipeline whenever a valid incumbent already exists.
    pub skip_when_incumbent_present: super::Switch,
    /// Maximum concurrent workers executing the jobs of one pre-LP stage.
    pub max_race_workers: super::WorkerCount,
    /// Model-local ceiling bounding the combined pre-LP pipeline (root propagation, primal
    /// stages, and continuous skeleton completions), defaulting to `5_632` ticks (`~5.77M`
    /// work units).
    ///
    /// When the unscaled early stages (root propagation, box repair, fix-and-propagate, and
    /// constructive search) exceed `66%` of this ceiling, `BeforeLpGate::decide` scales the
    /// early stages proportionally (without inflating any stage past its unclipped limit) to
    /// fit within that `66%` share while capping root propagation at `1/8` of the early share,
    /// and `BeforeLpGate::execute` reserves the remaining `34%` floor for `WalkRepair` (while
    /// letting unused early slack flow forward to `WalkRepair`). Total pre-LP spend never
    /// exceeds this ceiling so large-nonzero models retain ample root LP budget.
    pub total_work_cap: super::DetBudget,
    /// Limit of the initial root bound propagation that derives implied fixings.
    ///
    /// Every stage limit below is priced the same way: count the operations one pass of each
    /// of the stage's jobs charges per nonzero (rows and columns are bounded by the nonzeros
    /// of a model without empty rows or columns) under the default family weights, where a
    /// Propagation operation costs `0.1875` work units, a Polish operation `0.078`, and a Scan
    /// operation `0.031`. A stage splits its limit evenly across its jobs, so its per-nonzero
    /// term is the job count times the most expensive job's pass. Three building blocks recur:
    ///
    /// - setup: the propagator build plus the trail build, about `7` Scan operations per
    ///   nonzero (`0.22` work units);
    /// - root sweep: one fixpoint sweep from the full root queue, `rows + cols + 2 * nnz`
    ///   Propagation operations, at most `4` per nonzero (`0.75` work units);
    /// - repair: the incremental row-activity build and two interval sweep passes, one Scan
    ///   and four Polish operations per nonzero (`0.35` work units).
    ///
    /// This stage is one root sweep alone (`0.75` work units per nonzero; setup is charged
    /// before the stage frame opens), so `1` per nonzero covers it with margin.
    pub propagation: PreLpStageLimit,
    /// Limit of the box/lock rounding and one-opt repair stage.
    ///
    /// The default grants `6` work units per nonzero across two jobs (`3` each), `2` per
    /// integer column (`1` each), and a `2_048` base (`1_024` each), covering setup (`0.22`),
    /// the quarter-frame initial root sweep (`0.75`), box/lock rounding, and one-opt interval
    /// repair.
    pub box_repair: PreLpStageLimit,
    /// Limit of the fix-and-propagate stage (including its partial-fixing sub-MIP).
    ///
    /// `9` work units per nonzero across two jobs (`4.5` each), `4` per integer (`2` each),
    /// and a `16_384` base (`8_192` each): each lock-fixing pass pays for order metric scans,
    /// setup, initial root propagation, corners plus interval sweep, guard/clause cover setup
    /// and trail-sync `Scan` operations, one priced fixing order, and tail repair, while the
    /// sibling implication-graph pass shares the symmetric budget.
    pub fix_propagate: PreLpStageLimit,
    /// Limit of the rapid constructive search stage.
    ///
    /// The default grants `6` work units per nonzero for three jobs (`2` each: rapid clique
    /// search, set-cover construction, shift-and-propagate), `2` per integer, and an `8_192`
    /// base, covering clause/cover extraction, trail synchronization, root propagation,
    /// interval sweep repair, and skeleton completion headroom across pure and mixed models.
    pub constructive: PreLpStageLimit,
    /// Limit of the jump/walk repair stage.
    ///
    /// A walk step costs about twice the length of its column's rows, so a sweep (one step per
    /// movable column, or per row when rows are fewer) is not a fixed cost per nonzero. The
    /// walk's idle rule ends a pass after a few sweeps without progress; `36` work units per
    /// nonzero, `4` per integer, and a `12_288` base cover jump/walk local search while
    /// [`Self::total_work_cap`] bounds the combined pre-LP pipeline.
    pub walk_repair: PreLpStageLimit,
}

impl BeforeLpGatePolicy {
    /// Validates that every stage limit and the pipeline ceiling grant positive work.
    pub const fn validate(&self) -> Result<(), super::PolicyError> {
        if self.total_work_cap.sub_ticks() == 0 {
            return Err(super::PolicyError::ZeroCount {
                field: "search.before_lp_gate.total_work_cap",
            });
        }
        if let Err(err) = self
            .propagation
            .validate("search.before_lp_gate.propagation")
        {
            return Err(err);
        }
        if let Err(err) = self.box_repair.validate("search.before_lp_gate.box_repair") {
            return Err(err);
        }
        if let Err(err) = self
            .fix_propagate
            .validate("search.before_lp_gate.fix_propagate")
        {
            return Err(err);
        }
        if let Err(err) = self
            .constructive
            .validate("search.before_lp_gate.constructive")
        {
            return Err(err);
        }
        if let Err(err) = self
            .walk_repair
            .validate("search.before_lp_gate.walk_repair")
        {
            return Err(err);
        }

        Ok(())
    }
}

impl Default for BeforeLpGatePolicy {
    fn default() -> Self {
        Self {
            enabled: super::Switch::On,
            skip_when_incumbent_present: super::Switch::On,
            max_race_workers: super::WorkerCount::const_clamped(4),
            total_work_cap: super::DetBudget::from_ticks(5_632),
            propagation: PreLpStageLimit::new(1_024, 1, 0),
            box_repair: PreLpStageLimit::new(2_048, 6, 2),
            fix_propagate: PreLpStageLimit::new(16_384, 9, 4),
            constructive: PreLpStageLimit::new(8_192, 6, 2),
            walk_repair: PreLpStageLimit::new(12_288, 36, 4),
        }
    }
}

/// Share of the root heuristic phase anchor granted to one root heuristic role.
///
/// A role receives `phase_anchor * weight_per_mille / 1000`, bounded by the cap matching the
/// incumbent state. The same share is used whether the role runs on the main thread or on a
/// concurrent worker, so one and many threads give every role the same effort.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RootRoleShare {
    /// Fraction of the root heuristic phase anchor granted to the role.
    pub weight_per_mille: super::PerMille,
    /// Upper bound on the role's share while no incumbent is known.
    pub cap_without_incumbent: super::DetBudget,
    /// Upper bound on the role's share once an incumbent is known.
    pub cap_with_incumbent: super::DetBudget,
}

impl RootRoleShare {
    /// Builds a role share from a per-mille weight and incumbent-state caps in whole ticks.
    #[must_use]
    pub const fn new(weight_per_mille: u32, cap_without_ticks: u64, cap_with_ticks: u64) -> Self {
        Self {
            weight_per_mille: super::PerMille::const_clamped(weight_per_mille),
            cap_without_incumbent: super::DetBudget::from_ticks(cap_without_ticks),
            cap_with_incumbent: super::DetBudget::from_ticks(cap_with_ticks),
        }
    }

    /// Returns the role's share of `phase_anchor_sub_ticks` under the given incumbent state.
    #[must_use]
    pub const fn share_sub_ticks(self, phase_anchor_sub_ticks: u64, has_incumbent: bool) -> u64 {
        let weighted =
            phase_anchor_sub_ticks.saturating_mul(self.weight_per_mille.get() as u64) / 1_000;
        let cap = if has_incumbent {
            self.cap_with_incumbent.sub_ticks()
        } else {
            self.cap_without_incumbent.sub_ticks()
        };
        if weighted < cap { weighted } else { cap }
    }
}

/// Root (stage-4) primal heuristic roles run after the root LP.
///
/// Every role is sized from one anchor (the gap-scaled root heuristic phase budget), never
/// by dividing a phase budget across worker threads.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct RootRolePolicy {
    /// LP rounding plus constructive rules (including the fix-and-propagate and rapid
    /// constructive rules while no incumbent is known).
    pub constructive: RootRoleShare,
    /// Feasibility jump (no incumbent) or objective-cutoff jump (incumbent).
    pub jump: RootRoleShare,
    /// Fractional LP diving.
    pub dive_fractional: RootRoleShare,
    /// Feasibility pump.
    pub pump: RootRoleShare,
    /// Fraction of the anchor granted to the RENS/RINS/proximity sub-MIP role.
    pub lns_weight_per_mille: super::PerMille,
    /// Secondary LP diving (coefficient without incumbent, line search with incumbent).
    pub dive_secondary: RootRoleShare,
    /// Fraction of the anchor granted to the crossover/DINS sub-MIP role.
    pub crossover_weight_per_mille: super::PerMille,
}

impl Default for RootRolePolicy {
    fn default() -> Self {
        Self {
            constructive: RootRoleShare::new(220, 4_096, 320),
            jump: RootRoleShare::new(400, 16_384, 512),
            dive_fractional: RootRoleShare::new(180, 768, 768),
            pump: RootRoleShare::new(180, 3_072, 512),
            lns_weight_per_mille: super::PerMille::const_clamped(120),
            dive_secondary: RootRoleShare::new(60, 384, 384),
            crossover_weight_per_mille: super::PerMille::const_clamped(50),
        }
    }
}

/// Root cut-loop controller and Node-0-to-branching handoff policy.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct CutLoopPolicy {
    /// Baseline adaptive cut pass limit before considering deeper passes.
    pub adaptive_root_pass_base: super::PositiveCount,
    /// Equality row ratio threshold classifying equality-heavy constraint regimes.
    pub regime_eq_ratio_per_mille: super::PerMille,
    /// Integer variable ratio threshold classifying integer-rich regimes.
    pub regime_int_ratio_per_mille: super::PerMille,
    /// Multiplier for low-fractionality / sparse cut regimes.
    pub regime_nonfrac_mult: super::PositiveCount,
    /// Reset root tail-off flags upon entering tree branching so local cut control stays unbiased.
    pub zero_root_flags_on_branch_entry: super::Switch,
    /// Defer age-based cut pool purging until after the next LP re-optimization confirms activity.
    pub defer_purge_to_next_round: super::Switch,
    /// Safety cap on lazy-constraint separation rounds at root Node 0.
    pub lazy_cut_root_rounds_cap: super::PositiveCount,
    /// Pool size threshold engaging stricter orthogonality and efficacy filtering.
    pub oversize_pool_trigger: super::PositiveCount,
    /// Minimum pairwise orthogonality required under oversize pool filtering.
    pub oversize_min_ortho_per_mille: super::PerMille,
    /// Required efficacy multiplier above baseline cut violation threshold.
    pub oversize_efficacy_mult: super::PositiveCount,
}

impl Default for CutLoopPolicy {
    fn default() -> Self {
        Self {
            adaptive_root_pass_base: super::PositiveCount::const_new(24),
            regime_eq_ratio_per_mille: super::PerMille::const_clamped(900),
            regime_int_ratio_per_mille: super::PerMille::const_clamped(300),
            regime_nonfrac_mult: super::PositiveCount::const_new(1),
            zero_root_flags_on_branch_entry: super::Switch::On,
            defer_purge_to_next_round: super::Switch::On,
            lazy_cut_root_rounds_cap: super::PositiveCount::const_new(64),
            oversize_pool_trigger: super::PositiveCount::const_new(
                super::DEFAULT_OVERSIZE_POOL_TRIGGER,
            ),
            oversize_min_ortho_per_mille: super::PerMille::const_clamped(660),
            oversize_efficacy_mult: super::PositiveCount::const_new(50),
        }
    }
}

/// Deterministic parallel root search coordinator policy.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct ParRootPolicy {
    /// Enable parallel root cut/heuristic/aux-LP coordination when multiple workers are configured.
    pub enabled: super::Switch,
    /// Complete the initial root LP solve before fanning out root workers.
    pub initial_lp_before_spawn: super::Switch,
    /// Maximum synchronized parallel root rounds.
    pub max_rounds: super::PositiveCount,
    /// Maximum concurrent diving workers spawned during root search.
    pub dive_max_workers: super::WorkerCount,
    /// Enable parallel auxiliary primal/barrier LP relaxation lanes during root epochs.
    pub aux_lp_enabled: super::Switch,
    /// Merge parallel root worker deltas strictly in canonical worker-ordinal order.
    pub canonical_ordinal_merge: super::Switch,
    /// Primary global fixing fraction triggering root restart consideration.
    pub restart_fixing_ratio_per_mille: super::PerMille,
    /// Minor global fixing fraction combined with `restart_fixing_minor_offset`.
    pub restart_fixing_minor_per_mille: super::PerMille,
    /// Fixed minimum number of tightened global bounds paired with minor ratio trigger.
    pub restart_fixing_minor_offset: super::BoundCount,
    /// Guard parallel non-binary cut dissemination against excessive coefficient dynamism.
    pub nonbin_cut_guard: super::Switch,
    /// Maximum coefficient dynamism binary shift permitted for non-binary global cuts.
    pub nonbin_cut_max_shift: super::ShiftCap,
}

impl Default for ParRootPolicy {
    fn default() -> Self {
        Self {
            enabled: super::Switch::On,
            initial_lp_before_spawn: super::Switch::On,
            max_rounds: super::PositiveCount::const_new(10),
            dive_max_workers: super::WorkerCount::const_clamped(4),
            aux_lp_enabled: super::Switch::On,
            canonical_ordinal_merge: super::Switch::On,
            restart_fixing_ratio_per_mille: super::PerMille::const_clamped(250),
            restart_fixing_minor_per_mille: super::PerMille::const_clamped(10),
            restart_fixing_minor_offset: super::BoundCount::const_new(3),
            nonbin_cut_guard: super::Switch::On,
            nonbin_cut_max_shift: super::ShiftCap::const_clamped(20),
        }
    }
}

/// Multi-objective lexicographic hold and working-model persistence policy.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct LexHoldPolicy {
    /// Maintain a single persistent working model clone updated across settled levels.
    pub persistent_working_clone: super::Switch,
    /// Carry proven feasible solutions and MIP starts from level `k` into level `k + 1`.
    pub carry_incumbents_and_starts: super::Switch,
    /// Warm-start level `k + 1` root LP relaxations from the prior settled dual basis.
    pub carry_warm_basis: super::Switch,
    /// Retain exact global valid cuts and conflict clauses across objective transitions.
    pub carry_valid_cuts_and_clauses: super::Switch,
    /// Carry learned variable pseudocosts across objective levels.
    pub carry_pseudocosts: super::Switch,
    /// Behavior when a lexicographic level stops before exact optimality.
    pub unsettled_exact: super::UnsettledExactMode,
    /// Invalidate and clear downstream holds whenever an objective level drops or invalidates.
    pub cascade_drop_invalidates_after: super::Switch,
    /// Preserve the best verified feasible incumbent on cancel/abort during reassembly
    /// without declaring false optimality.
    pub fail_closed_cancel_reassembly: super::Switch,
    /// Resolve tie orders strictly over settled optimal faces without re-opening levels.
    pub optimal_face_tie_resolution: super::Switch,
    /// Maximum binary shift chunking used for super-increasing objective fusion.
    pub superincreasing_chunk_shift: super::ShiftCap,
    /// Suppress redundant verbose trace logging inside secondary lexicographic levels.
    pub quiet_sublevel_logs: super::Switch,
}

impl Default for LexHoldPolicy {
    fn default() -> Self {
        Self {
            persistent_working_clone: super::Switch::On,
            carry_incumbents_and_starts: super::Switch::On,
            carry_warm_basis: super::Switch::On,
            carry_valid_cuts_and_clauses: super::Switch::On,
            carry_pseudocosts: super::Switch::On,
            unsettled_exact: super::UnsettledExactMode::Stop,
            cascade_drop_invalidates_after: super::Switch::On,
            fail_closed_cancel_reassembly: super::Switch::On,
            optimal_face_tie_resolution: super::Switch::On,
            superincreasing_chunk_shift: super::ShiftCap::const_clamped(16),
            quiet_sublevel_logs: super::Switch::On,
        }
    }
}

/// Optional deterministic stage budgets governing full tree search execution.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct SearchBudgetPolicy {
    /// Optional per-objective-level deterministic [`clock::DetClock`] work cap.
    pub level_work_limit: Option<super::DetBudget>,
    /// Optional deterministic work cap covering the root processing stage (`Node 0`).
    pub root_stage_cap: Option<super::DetBudget>,
    /// Optional global node exploration ceiling per solve.
    pub node_limit: Option<super::PositiveU64>,
    /// Optional improving feasible solution stop threshold.
    pub solution_limit: Option<super::PositiveCount>,
}

impl SearchBudgetPolicy {
    /// Validates that explicitly provided deterministic work budgets are strictly positive.
    pub const fn validate(&self) -> Result<(), super::PolicyError> {
        if let Some(work) = self.level_work_limit
            && work.sub_ticks() == 0
        {
            return Err(super::PolicyError::ZeroCount {
                field: "search.budgets.level_work_limit",
            });
        }

        if let Some(work) = self.root_stage_cap
            && work.sub_ticks() == 0
        {
            return Err(super::PolicyError::ZeroCount {
                field: "search.budgets.root_stage_cap",
            });
        }

        Ok(())
    }
}

/// Search driver, parallel root, cut loop, epoch barrier, and lexicographic hold policy.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct SearchPolicy {
    /// Pre-LP no-incumbent primal pipeline settings.
    pub before_lp_gate: BeforeLpGatePolicy,
    /// Root primal heuristic role shares after the root LP.
    pub root_roles: RootRolePolicy,
    /// Root cut-loop and Node-0-to-tree handoff controls.
    pub cut_loop: CutLoopPolicy,
    /// Parallel root cut/dive/aux-LP coordination controls.
    pub par_root: ParRootPolicy,
    /// Deterministic tree epoch barrier, restart, and polishing controls.
    pub epoch: super::EpochCoordinatorPolicy,
    /// Lexicographic multi-objective working-clone and hold persistence controls.
    pub lex_hold: LexHoldPolicy,
    /// Optional stage deterministic work, node, and solution caps.
    pub budgets: SearchBudgetPolicy,
}

impl SearchPolicy {
    /// Validates all cross-field search orchestration invariants.
    pub const fn validate(&self) -> Result<(), super::PolicyError> {
        if let Err(err) = self.before_lp_gate.validate() {
            return Err(err);
        }

        if let Err(err) = self.epoch.validate() {
            return Err(err);
        }

        if let Err(err) = self.budgets.validate() {
            return Err(err);
        }

        Ok(())
    }
}
