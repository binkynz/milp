//! Built-in [`super::PresolveRule`] implementations for every canonical [`milp_model::ablation::PresolveRuleId`].

use milp_core::clock;
use milp_model::ablation;
use milp_model::kernel::structure;

use super::super::aggregate;
use super::super::clean;
use super::super::clique;
use super::super::component;
use super::super::indicator;
use super::super::probing;
use super::super::record;
use super::super::reduce;
use super::super::trivial;
use super::super::working;
use super::PresolveRule;

/// Bound-propagation, activity, GCD scaling, and cardinality fixpoint cleanup rule.
pub(super) struct CleanRule;

/// Multi-phase native indicator normalization and tightening rule.
pub(super) struct IndicatorRule;

/// Linear coefficient tightening rule.
pub(super) struct TightenCoeffRule;

/// Parallel linear row merging rule.
pub(super) struct ParallelRowsRule;

/// Net-fill equality substitution and Markowitz aggregation rule.
pub(super) struct SubstEqRule;

/// Parallel column detection and merging rule.
pub(super) struct ParallelColsRule;

/// Dual lock fixing and dominance reduction rule.
pub(super) struct DualFixRule;

/// Clique and implication graph extraction rule.
pub(super) struct CliqueRule;

/// Generalized upper-bound linking rule over extracted cliques.
pub(super) struct LinkGubsRule;

/// Ranked binary/switch probing and covering refutation rule.
pub(super) struct ProbingRule;

/// Strongly connected component equivalence harvesting rule over binary implications.
pub(super) struct ImplicationSccRule;

/// LP-free exact solver for trivial disconnected components.
pub(super) struct TrivialComponentsRule;

pub(super) static CLEAN_RULE: CleanRule = CleanRule;
pub(super) static INDICATOR_RULE: IndicatorRule = IndicatorRule;
pub(super) static TIGHTEN_COEFF_RULE: TightenCoeffRule = TightenCoeffRule;
pub(super) static PARALLEL_ROWS_RULE: ParallelRowsRule = ParallelRowsRule;
pub(super) static SUBST_EQ_RULE: SubstEqRule = SubstEqRule;
pub(super) static PARALLEL_COLS_RULE: ParallelColsRule = ParallelColsRule;
pub(super) static DUAL_FIX_RULE: DualFixRule = DualFixRule;
pub(super) static CLIQUE_RULE: CliqueRule = CliqueRule;
pub(super) static LINK_GUBS_RULE: LinkGubsRule = LinkGubsRule;
pub(super) static PROBING_RULE: ProbingRule = ProbingRule;
pub(super) static IMPLICATION_SCC_RULE: ImplicationSccRule = ImplicationSccRule;
pub(super) static TRIVIAL_COMPONENTS_RULE: TrivialComponentsRule = TrivialComponentsRule;

/// Everything a pass can read from the linear rows alone.
const LINEAR: working::InputMask = working::InputMask::ROWS.union(working::InputMask::COEFFS);

#[derive(Clone, Copy)]
struct WorkingSnapshot {
    counts: record::Counts,
    records_len: usize,
}

impl WorkingSnapshot {
    fn capture(ws: &working::Working) -> Self {
        Self {
            counts: ws.log.counts,
            records_len: ws.log.reductions(),
        }
    }
}

fn finish_yield(
    before: WorkingSnapshot,
    ws: &working::Working,
    status: super::RuleStatus,
) -> Result<super::ReductionYield, record::PresolveError> {
    Ok(super::ReductionYield {
        status,
        cols_removed: ws
            .log
            .counts
            .cols_removed
            .saturating_sub(before.counts.cols_removed),
        rows_removed: ws
            .log
            .counts
            .rows_removed
            .saturating_sub(before.counts.rows_removed),
        bounds_tightened: ws
            .log
            .counts
            .bounds_tightened
            .saturating_sub(before.counts.bounds_tightened),
        coeffs_tightened: ws
            .log
            .counts
            .coeffs_tightened
            .saturating_sub(before.counts.coeffs_tightened),
        indicators_reduced: ws
            .log
            .counts
            .special
            .indicators_reduced
            .saturating_sub(before.counts.special.indicators_reduced),
        cardinalities_reduced: ws
            .log
            .counts
            .special
            .cardinalities_reduced
            .saturating_sub(before.counts.special.cardinalities_reduced),
        probing_fixings: ws
            .log
            .counts
            .probing_fixings
            .saturating_sub(before.counts.probing_fixings),
        cliques_extracted: ws
            .log
            .counts
            .cliques_extracted
            .saturating_sub(before.counts.cliques_extracted),
        trivial_blocks_solved: ws
            .log
            .counts
            .trivial_blocks_solved
            .saturating_sub(before.counts.trivial_blocks_solved),
        records_added: ws.log.reductions().saturating_sub(before.records_len),
    })
}

fn map_progress(res: Result<bool, record::Contradiction>) -> super::RuleStatus {
    match res {
        Ok(progressed) => super::RuleStatus::Completed { progressed },
        Err(c) => super::RuleStatus::Infeasible(c),
    }
}

impl PresolveRule for CleanRule {
    fn id(&self) -> ablation::PresolveRuleId {
        ablation::PresolveRuleId::Clean
    }

    fn cost_class(&self) -> super::CostClass {
        super::CostClass::Cheap
    }

    fn input_mask(&self) -> working::InputMask {
        working::InputMask::MODEL
    }

    fn run(
        &self,
        working: &mut working::Working,
        ctx: &mut super::RuleContext<'_>,
        clock: &mut clock::DetClock,
    ) -> Result<super::ReductionYield, record::PresolveError> {
        let before = WorkingSnapshot::capture(working);
        let status = match clean::run(working, ctx.acceptance, ctx.cancel, clock) {
            Ok(true) => super::RuleStatus::Completed {
                progressed: working.log.reductions() > before.records_len
                    || working.log.counts.bounds_tightened > before.counts.bounds_tightened
                    || working.log.counts.rows_removed > before.counts.rows_removed
                    || working.log.counts.cols_removed > before.counts.cols_removed,
            },
            Ok(false) => super::RuleStatus::Stopped,
            Err(c) => super::RuleStatus::Infeasible(c),
        };
        finish_yield(before, working, status)
    }
}

impl PresolveRule for IndicatorRule {
    fn id(&self) -> ablation::PresolveRuleId {
        ablation::PresolveRuleId::Indicator
    }

    fn cost_class(&self) -> super::CostClass {
        super::CostClass::Medium
    }

    fn input_mask(&self) -> working::InputMask {
        working::InputMask::MODEL
    }

    fn run(
        &self,
        working: &mut working::Working,
        ctx: &mut super::RuleContext<'_>,
        clock: &mut clock::DetClock,
    ) -> Result<super::ReductionYield, record::PresolveError> {
        let before = WorkingSnapshot::capture(working);
        let status = map_progress(indicator::run(
            working,
            ctx.problem,
            ctx.policy.indicator.mode(),
            ctx.policy
                .indicator
                .big_m_numeric_limit()
                .map(milp_model::policy::PositiveU64::get),
            ctx.acceptance,
            ctx.cancel,
            clock,
        ));
        finish_yield(before, working, status)
    }
}

impl PresolveRule for TightenCoeffRule {
    fn id(&self) -> ablation::PresolveRuleId {
        ablation::PresolveRuleId::TightenCoeff
    }

    fn cost_class(&self) -> super::CostClass {
        super::CostClass::Cheap
    }

    fn input_mask(&self) -> working::InputMask {
        LINEAR
            .union(working::InputMask::BOUNDS)
            .union(working::InputMask::COLS)
    }

    fn run(
        &self,
        working: &mut working::Working,
        ctx: &mut super::RuleContext<'_>,
        clock: &mut clock::DetClock,
    ) -> Result<super::ReductionYield, record::PresolveError> {
        let before = WorkingSnapshot::capture(working);
        let status = map_progress(reduce::tighten_coefficients(working, ctx.cancel, clock));
        finish_yield(before, working, status)
    }
}

impl PresolveRule for ParallelRowsRule {
    fn id(&self) -> ablation::PresolveRuleId {
        ablation::PresolveRuleId::ParallelRows
    }

    fn cost_class(&self) -> super::CostClass {
        super::CostClass::Medium
    }

    fn input_mask(&self) -> working::InputMask {
        LINEAR
    }

    fn run(
        &self,
        working: &mut working::Working,
        ctx: &mut super::RuleContext<'_>,
        clock: &mut clock::DetClock,
    ) -> Result<super::ReductionYield, record::PresolveError> {
        let before = WorkingSnapshot::capture(working);
        let status = map_progress(reduce::parallel_rows::merge_parallel_rows(
            working, ctx.cancel, clock,
        ));
        finish_yield(before, working, status)
    }
}

impl PresolveRule for SubstEqRule {
    fn id(&self) -> ablation::PresolveRuleId {
        ablation::PresolveRuleId::SubstEq
    }

    fn cost_class(&self) -> super::CostClass {
        super::CostClass::Medium
    }

    fn input_mask(&self) -> working::InputMask {
        working::InputMask::MODEL
    }

    fn run(
        &self,
        working: &mut working::Working,
        ctx: &mut super::RuleContext<'_>,
        clock: &mut clock::DetClock,
    ) -> Result<super::ReductionYield, record::PresolveError> {
        let before = WorkingSnapshot::capture(working);
        let status = map_progress(aggregate::substitute_equalities_with_policy(
            working,
            ctx.acceptance,
            ctx.policy.aggregate.fill_per_mille,
            ctx.policy.aggregate.max_dynamism,
            ctx.cancel,
            clock,
        ));
        finish_yield(before, working, status)
    }
}

impl PresolveRule for ParallelColsRule {
    fn id(&self) -> ablation::PresolveRuleId {
        ablation::PresolveRuleId::ParallelCols
    }

    fn cost_class(&self) -> super::CostClass {
        super::CostClass::Medium
    }

    fn input_mask(&self) -> working::InputMask {
        // Liveness and coefficients, but never the sides of a row.
        working::InputMask::COEFFS
            .union(working::InputMask::COLS)
            .union(working::InputMask::BOUNDS)
            .union(working::InputMask::INDICATORS)
            .union(working::InputMask::CARDINALITIES)
            .union(working::InputMask::OBJECTIVE)
    }

    fn run(
        &self,
        working: &mut working::Working,
        ctx: &mut super::RuleContext<'_>,
        clock: &mut clock::DetClock,
    ) -> Result<super::ReductionYield, record::PresolveError> {
        let before = WorkingSnapshot::capture(working);
        let status = map_progress(reduce::parallel_cols::merge_parallel_cols(
            working,
            ctx.acceptance,
            ctx.cancel,
            clock,
        ));
        finish_yield(before, working, status)
    }
}

impl PresolveRule for DualFixRule {
    fn id(&self) -> ablation::PresolveRuleId {
        ablation::PresolveRuleId::DualFix
    }

    fn cost_class(&self) -> super::CostClass {
        super::CostClass::Cheap
    }

    fn input_mask(&self) -> working::InputMask {
        working::InputMask::MODEL
    }

    fn run(
        &self,
        working: &mut working::Working,
        ctx: &mut super::RuleContext<'_>,
        clock: &mut clock::DetClock,
    ) -> Result<super::ReductionYield, record::PresolveError> {
        let before = WorkingSnapshot::capture(working);
        let status = map_progress(reduce::dual::dual_fix_with_policy(
            working,
            ctx.problem,
            ctx.acceptance,
            ctx.policy.probing_roi,
            ctx.cancel,
            clock,
        ));
        finish_yield(before, working, status)
    }
}

impl PresolveRule for CliqueRule {
    fn id(&self) -> ablation::PresolveRuleId {
        ablation::PresolveRuleId::Clique
    }

    fn cost_class(&self) -> super::CostClass {
        super::CostClass::Expensive
    }

    fn input_mask(&self) -> working::InputMask {
        working::InputMask::ALL
    }

    fn run(
        &self,
        working: &mut working::Working,
        ctx: &mut super::RuleContext<'_>,
        clock: &mut clock::DetClock,
    ) -> Result<super::ReductionYield, record::PresolveError> {
        let before = WorkingSnapshot::capture(working);
        working
            .log
            .push_bookkeeping(record::Record::CliquePassStarted);
        let status = match clique::run(working, ctx.acceptance, ctx.cancel, clock) {
            Ok(analysis) => {
                let progressed = analysis.modified;
                *ctx.clique_state = Some(analysis);
                super::RuleStatus::Completed { progressed }
            }
            Err(c) => super::RuleStatus::Infeasible(c),
        };
        finish_yield(before, working, status)
    }
}

impl PresolveRule for LinkGubsRule {
    fn id(&self) -> ablation::PresolveRuleId {
        ablation::PresolveRuleId::LinkGubs
    }

    fn cost_class(&self) -> super::CostClass {
        super::CostClass::Expensive
    }

    fn input_mask(&self) -> working::InputMask {
        working::InputMask::ALL
    }

    fn run(
        &self,
        working: &mut working::Working,
        ctx: &mut super::RuleContext<'_>,
        clock: &mut clock::DetClock,
    ) -> Result<super::ReductionYield, record::PresolveError> {
        let Some(analysis) = ctx.clique_state.as_mut() else {
            return Ok(super::ReductionYield::unchanged());
        };
        let before = WorkingSnapshot::capture(working);
        let was_modified = analysis.modified;
        let status = match clique::link_gubs(working, analysis, ctx.cancel, clock) {
            Ok(()) => super::RuleStatus::Completed {
                progressed: (analysis.modified && !was_modified)
                    || working.log.reductions() > before.records_len,
            },
            Err(c) => super::RuleStatus::Infeasible(c),
        };
        finish_yield(before, working, status)
    }
}

impl PresolveRule for ProbingRule {
    fn id(&self) -> ablation::PresolveRuleId {
        ablation::PresolveRuleId::Probing
    }

    fn cost_class(&self) -> super::CostClass {
        super::CostClass::Expensive
    }

    fn input_mask(&self) -> working::InputMask {
        working::InputMask::MODEL
    }

    fn run(
        &self,
        working: &mut working::Working,
        ctx: &mut super::RuleContext<'_>,
        clock: &mut clock::DetClock,
    ) -> Result<super::ReductionYield, record::PresolveError> {
        let before = WorkingSnapshot::capture(working);
        let effort = u64::from(ctx.policy.budget.effort_factor.get());
        let mut fallback_implications = structure::ImplicationTable::new();
        let implications = match ctx.clique_state.as_mut() {
            Some(analysis) => &mut analysis.implications,
            None => &mut fallback_implications,
        };
        let status = map_progress(probing::run_with_policy(
            working,
            implications,
            ctx.acceptance,
            effort,
            ctx.policy.probing_roi,
            ctx.cancel,
            clock,
        ));
        finish_yield(before, working, status)
    }
}

impl PresolveRule for ImplicationSccRule {
    fn id(&self) -> ablation::PresolveRuleId {
        ablation::PresolveRuleId::ImplicationScc
    }

    fn cost_class(&self) -> super::CostClass {
        super::CostClass::Expensive
    }

    fn input_mask(&self) -> working::InputMask {
        working::InputMask::MODEL
    }

    fn run(
        &self,
        working: &mut working::Working,
        ctx: &mut super::RuleContext<'_>,
        clock: &mut clock::DetClock,
    ) -> Result<super::ReductionYield, record::PresolveError> {
        let Some(analysis) = ctx.clique_state.as_mut() else {
            return Ok(super::ReductionYield::unchanged());
        };
        let before = WorkingSnapshot::capture(working);
        let status = map_progress(clique::settle_scc(
            working,
            analysis,
            ctx.acceptance,
            ctx.cancel,
            clock,
        ));
        finish_yield(before, working, status)
    }
}

impl PresolveRule for TrivialComponentsRule {
    fn id(&self) -> ablation::PresolveRuleId {
        ablation::PresolveRuleId::TrivialComponents
    }

    fn cost_class(&self) -> super::CostClass {
        super::CostClass::Medium
    }

    fn input_mask(&self) -> working::InputMask {
        working::InputMask::MODEL
    }

    fn run(
        &self,
        working: &mut working::Working,
        ctx: &mut super::RuleContext<'_>,
        clock: &mut clock::DetClock,
    ) -> Result<super::ReductionYield, record::PresolveError> {
        let before = WorkingSnapshot::capture(working);
        let owned_decomp;
        let decomp = match ctx.decomposition {
            Some(existing) => existing,
            None => {
                owned_decomp = component::decompose(working, clock);
                &owned_decomp
            }
        };
        let status = match trivial::solve_trivial_components(
            working,
            ctx.problem,
            decomp,
            ctx.acceptance,
            ctx.cancel,
            clock,
        ) {
            Ok(report) => super::RuleStatus::Completed {
                progressed: report.solved_trivial > 0,
            },
            Err(c) => super::RuleStatus::Infeasible(c),
        };
        finish_yield(before, working, status)
    }
}

/// Runs the structural clique/GUB/probing/SCC sequence for one presolve round.
pub(super) fn run_structure_phase(
    registry: &super::PresolveRuleRegistry,
    ws: &mut working::Working,
    ctx: &mut super::RuleContext<'_>,
    ablation: &ablation::AblationOverrides,
    round_and_effort: (usize, u32),
    gates: &mut super::PassGates,
    clock: &mut clock::DetClock,
) -> Result<(bool, Option<record::Contradiction>), record::PresolveError> {
    let (round_idx, effort) = round_and_effort;
    ws.dirty.binary_dirty = false;
    let clique_nnz = ws.total_live_nnz().max(1);
    let clique_cap = super::super::presolve_pass_sub_ticks(clique_nnz, 2, effort);
    if let Some(super::RuleStatus::Infeasible(c)) = registry.run_step(
        ablation::PresolveRuleId::Clique,
        ws,
        ctx,
        ablation,
        clique_cap,
        clock,
    )? {
        return Ok((false, Some(c)));
    }
    if !clock::CancelToken::any_cancelled(ctx.cancel)
        && !clock.is_frame_expired()
        && let Some(super::RuleStatus::Infeasible(c)) = registry.run_step(
            ablation::PresolveRuleId::LinkGubs,
            ws,
            ctx,
            ablation,
            clique_cap,
            clock,
        )?
    {
        return Ok((false, Some(c)));
    }
    let mut rerun_fast = false;
    if ctx.policy.strengthen.is_on() && !clock.is_frame_expired() {
        let probe_cap = super::super::presolve_pass_sub_ticks(clique_nnz, 4, effort);
        let probe = super::GatedPass {
            ablation,
            round_idx,
            cap: probe_cap,
        };
        match registry.run_gated_step(
            ablation::PresolveRuleId::Probing,
            ws,
            ctx,
            gates,
            probe,
            clock,
        )? {
            Some(super::RuleStatus::Completed { progressed }) => rerun_fast |= progressed,
            Some(super::RuleStatus::Infeasible(c)) => return Ok((false, Some(c))),
            Some(super::RuleStatus::Stopped) | None => {}
        }
        if !clock::CancelToken::any_cancelled(ctx.cancel) && !clock.is_frame_expired() {
            let scc_cap = super::super::presolve_pass_sub_ticks(clique_nnz, 3, effort);
            if let Some(status) = registry.run_step(
                ablation::PresolveRuleId::ImplicationScc,
                ws,
                ctx,
                ablation,
                scc_cap,
                clock,
            )? {
                match status {
                    super::RuleStatus::Completed { progressed } => rerun_fast |= progressed,
                    super::RuleStatus::Stopped => {}
                    super::RuleStatus::Infeasible(c) => return Ok((false, Some(c))),
                }
            }
        }
    }
    Ok((rerun_fast, None))
}
