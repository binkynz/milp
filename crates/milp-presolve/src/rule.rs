//! Composable [`PresolveRule`] trait, yield accounting, and [`milp_model::kernel::enum_table::EnumTable`]-backed registry.
//!
//! Dispatches every primal presolve pass through a single canonical trait keyed by
//! [`milp_model::ablation::PresolveRuleId`], honoring [`milp_model::ablation::AblationOverrides`] for both
//! per-rule enablement and deterministic integer effort scaling.

mod builtins;

use milp_core::{clock, problem, space};
use milp_model::ablation;
use milp_model::kernel::enum_table;
use milp_model::policy;

use super::clique;
use super::component;
use super::record;
use super::working;

/// Relative computational cost tier of a [`PresolveRule`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CostClass {
    /// Linear-time or localized cleanup and dual-bound passes.
    Cheap,
    /// Structural merges, indicator normalization, equality substitution, or tiny-block solving.
    Medium,
    /// Global graph extraction, GUB linking, probing, or implication SCC harvesting.
    Expensive,
}

/// Execution status returned by one [`PresolveRule`] invocation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RuleStatus {
    /// Pass finished normally within its deterministic frame.
    Completed {
        /// `true` when the rule reported forward progress.
        progressed: bool,
    },
    /// Pass halted early due to cancellation or deterministic frame expiration.
    Stopped,
    /// Pass proved exact primal infeasibility with a witness.
    Infeasible(record::Contradiction),
}

/// Delta accounting emitted by one [`PresolveRule`] execution.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReductionYield {
    /// Execution status (`Completed`, `Stopped`, or `Infeasible`).
    pub status: RuleStatus,
    /// Additional columns removed during this invocation.
    pub cols_removed: usize,
    /// Additional constraints retired or merged.
    pub rows_removed: usize,
    /// Additional non-fixing bound tightenings.
    pub bounds_tightened: usize,
    /// Additional coefficient tightenings.
    pub coeffs_tightened: usize,
    /// Additional native indicators simplified or retired.
    pub indicators_reduced: usize,
    /// Additional native cardinalities tightened or retired.
    pub cardinalities_reduced: usize,
    /// Additional probing fixings or covering refutations.
    pub probing_fixings: usize,
    /// Additional cliques extracted.
    pub cliques_extracted: usize,
    /// Additional disconnected trivial blocks solved directly.
    pub trivial_blocks_solved: usize,
    /// Additional reduction log records appended.
    pub records_added: usize,
}

impl ReductionYield {
    /// Creates an unchanged completed yield with zero deltas.
    #[must_use]
    pub const fn unchanged() -> Self {
        Self {
            status: RuleStatus::Completed { progressed: false },
            cols_removed: 0,
            rows_removed: 0,
            bounds_tightened: 0,
            coeffs_tightened: 0,
            indicators_reduced: 0,
            cardinalities_reduced: 0,
            probing_fixings: 0,
            cliques_extracted: 0,
            trivial_blocks_solved: 0,
            records_added: 0,
        }
    }

    /// Returns `true` if the rule reported progress or changed any reduction counter.
    #[must_use]
    pub const fn progressed(&self) -> bool {
        match self.status {
            RuleStatus::Completed { progressed } => {
                progressed
                    || self.cols_removed > 0
                    || self.rows_removed > 0
                    || self.bounds_tightened > 0
                    || self.coeffs_tightened > 0
                    || self.indicators_reduced > 0
                    || self.cardinalities_reduced > 0
                    || self.probing_fixings > 0
                    || self.cliques_extracted > 0
                    || self.trivial_blocks_solved > 0
                    || self.records_added > 0
            }
            RuleStatus::Stopped | RuleStatus::Infeasible(_) => false,
        }
    }
}

/// Borrowed execution context supplied to each [`PresolveRule`] invocation.
pub struct RuleContext<'a> {
    /// Original immutable problem reference.
    pub problem: &'a problem::Problem,
    /// Active presolve policy configuration.
    pub policy: policy::PresolvePolicy,
    /// Acceptance mode restricting dual/primal reductions.
    pub acceptance: space::Acceptance,
    /// Optional cooperative cancellation token.
    pub cancel: Option<&'a clock::CancelToken>,
    /// Shared clique, GUB, and implication state persisted across structural passes.
    pub clique_state: &'a mut Option<clique::CliqueAnalysis>,
    /// Optional precomputed connected-component decomposition for trivial block solving.
    pub decomposition: Option<&'a component::Decomposition>,
}

/// Canonical trait implemented by every primal presolve pass.
pub trait PresolveRule: Sync {
    /// Dense canonical identifier matching [`PresolveRuleRegistry`].
    fn id(&self) -> ablation::PresolveRuleId;

    /// Relative computational cost tier of this pass.
    fn cost_class(&self) -> CostClass;

    /// Executes the pass over `working` under `ctx` and deterministic `clock`.
    fn run(
        &self,
        working: &mut working::Working,
        ctx: &mut RuleContext<'_>,
        clock: &mut clock::DetClock,
    ) -> Result<ReductionYield, record::PresolveError>;
}

/// Total [`enum_table::EnumTable`]-backed registry mapping every [`ablation::PresolveRuleId`] to its live pass.
pub struct PresolveRuleRegistry {
    rules: enum_table::EnumTable<
        ablation::PresolveRuleId,
        &'static dyn PresolveRule,
        { ablation::PresolveRuleId::COUNT },
    >,
}

impl Default for PresolveRuleRegistry {
    fn default() -> Self {
        Self::standard()
    }
}

impl PresolveRuleRegistry {
    /// Returns the canonical registry in [`ablation::PresolveRuleId`] dense index order.
    #[must_use]
    pub const fn standard() -> Self {
        Self {
            rules: enum_table::EnumTable::new([
                &builtins::CLEAN_RULE,
                &builtins::INDICATOR_RULE,
                &builtins::TIGHTEN_COEFF_RULE,
                &builtins::PARALLEL_ROWS_RULE,
                &builtins::SUBST_EQ_RULE,
                &builtins::PARALLEL_COLS_RULE,
                &builtins::DUAL_FIX_RULE,
                &builtins::CLIQUE_RULE,
                &builtins::LINK_GUBS_RULE,
                &builtins::PROBING_RULE,
                &builtins::IMPLICATION_SCC_RULE,
                &builtins::TRIVIAL_COMPONENTS_RULE,
            ]),
        }
    }

    /// Looks up the live [`PresolveRule`] bound to `id`.
    pub fn get(
        &self,
        id: ablation::PresolveRuleId,
    ) -> Result<&'static dyn PresolveRule, record::PresolveError> {
        self.rules
            .get(id)
            .copied()
            .map_err(record::PresolveError::Invariant)
    }

    /// Iterates over all registered rules in canonical [`ablation::PresolveRuleId`] order.
    pub fn iter(&self) -> impl Iterator<Item = &'static dyn PresolveRule> + '_ {
        self.rules.iter().copied()
    }

    /// Dispatches rule `id` through its trait object while honoring `ablation`.
    ///
    /// Returns `Ok(None)` when `ablation` disables `id` (or scales its budget to zero).
    pub fn run_rule(
        &self,
        id: ablation::PresolveRuleId,
        working: &mut working::Working,
        ctx: &mut RuleContext<'_>,
        ablation: &ablation::AblationOverrides,
        base_sub_ticks: u64,
        clock: &mut clock::DetClock,
    ) -> Result<Option<ReductionYield>, record::PresolveError> {
        let component_id = ablation::ComponentId::Presolve(id);
        if !ablation.is_enabled(component_id) {
            return Ok(None);
        }
        let cap = ablation.apply_to_budget(component_id, base_sub_ticks);
        if cap == 0 {
            return Ok(None);
        }
        let rule = self.get(id)?;
        let mut frame = clock.push_frame_sub_ticks(cap);
        let outcome = rule.run(working, ctx, frame.clock_mut());
        let _elapsed = frame.finish();
        outcome.map(Some)
    }

    /// Runs `id` and extracts its [`RuleStatus`] for round orchestration.
    pub(super) fn run_step(
        &self,
        id: ablation::PresolveRuleId,
        working: &mut working::Working,
        ctx: &mut RuleContext<'_>,
        ablation: &ablation::AblationOverrides,
        base_sub_ticks: u64,
        clock: &mut clock::DetClock,
    ) -> Result<Option<RuleStatus>, record::PresolveError> {
        self.run_rule(id, working, ctx, ablation, base_sub_ticks, clock)
            .map(|opt| opt.map(|yld| yld.status))
    }
}

/// Runs the structural clique/GUB/probing/SCC sequence for one presolve round.
pub(super) fn run_structure_phase(
    registry: &PresolveRuleRegistry,
    ws: &mut working::Working,
    ctx: &mut RuleContext<'_>,
    ablation: &ablation::AblationOverrides,
    round_and_effort: (usize, u32),
    probing_gate: &mut super::PassGate,
    clock: &mut clock::DetClock,
) -> Result<(bool, Option<record::Contradiction>), record::PresolveError> {
    builtins::run_structure_phase(
        registry,
        ws,
        ctx,
        ablation,
        round_and_effort,
        probing_gate,
        clock,
    )
}

#[cfg(test)]
mod tests {
    use milp_model::ablation;

    #[test]
    fn registry_covers_every_presolve_rule_id_bijectively() {
        let registry = super::PresolveRuleRegistry::standard();
        let ids: Vec<_> = registry.iter().map(|rule| rule.id()).collect();
        assert_eq!(ids.as_slice(), ablation::PresolveRuleId::ALL.as_slice());
        for id in ablation::PresolveRuleId::ALL {
            let rule = registry.get(id).expect("rule registered");
            assert_eq!(rule.id(), id);
        }
        let mut ablation = ablation::AblationOverrides::default();
        ablation.disable(ablation::ComponentId::Presolve(
            ablation::PresolveRuleId::DualFix,
        ));
        assert!(!ablation.is_enabled(ablation::ComponentId::Presolve(
            ablation::PresolveRuleId::DualFix
        )));
    }
}
